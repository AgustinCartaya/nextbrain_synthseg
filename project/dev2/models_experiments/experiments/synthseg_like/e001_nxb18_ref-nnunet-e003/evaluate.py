"""Full-image evaluation of a trained model on the validation images of its fold (as nnU-Net's final
validation): sliding-window inference with Gaussian weighting and mirroring TTA, then Dice per class.

    conda activate BrainST
    python evaluate.py                                    # models, checkpoint_final.pt
    python evaluate.py --output_dir models --checkpoint checkpoint_best.pt --max_cases 5

Writes <output_dir>/evaluation/<checkpoint name>/:
    predictions/<case>.nii.gz   label map in the space of the input image
    dice_per_case.csv           Dice per case and class (NaN if the class is absent in GT and prediction)
    summary.json                mean Dice per class, mean over the 18 classes
"""

import argparse
import itertools
import json
import os

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.inferers import sliding_window_inference
from torch.amp import autocast
from tqdm import tqdm

import data
from config import CONFIG
from network import build_network


def load_model(cfg, checkpoint_path, device):
    network = build_network(cfg)
    network.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=False)["network"])
    network.deep_supervision = False  # full-resolution output only
    return network.to(device).eval()


def predict_with_mirroring(model, x, mirroring):
    """Logits averaged over all combinations of flips of the 3 spatial axes (8 passes) if mirroring."""
    if not mirroring:
        return model(x).float()
    flips = [axes for n in range(4) for axes in itertools.combinations((2, 3, 4), n)]
    logits = 0
    for axes in flips:
        y = model(torch.flip(x, axes) if axes else x)
        logits = logits + (torch.flip(y, axes) if axes else y).float()
    return logits / len(flips)


@torch.no_grad()
def predict_image(model, image, cfg, device):
    """Label map (uint8, same shape as `image`) for one image, with the training preprocessing."""
    inf = cfg["inference"]
    bbox = data.crop_to_nonzero(image)
    x = torch.from_numpy(data.zscore(image[bbox].astype(np.float32)))[None, None].to(device)
    with autocast("cuda", enabled=cfg["amp"]):
        logits = sliding_window_inference(
            x, roi_size=cfg["patch_size"], sw_batch_size=inf["sw_batch_size"],
            predictor=lambda patch: predict_with_mirroring(model, patch, inf["mirroring"]),
            overlap=inf["overlap"], mode="gaussian", sigma_scale=inf["sigma_scale"],
        )
    seg = np.zeros(image.shape, dtype=np.uint8)
    seg[bbox] = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    return seg


def dice_per_class(pred, gt, num_classes):
    dice = []
    for c in range(1, num_classes):
        p, g = pred == c, gt == c
        denom = p.sum() + g.sum()
        dice.append(2.0 * np.logical_and(p, g).sum() / denom if denom > 0 else np.nan)
    return dice


def evaluate(cfg, checkpoint_name, max_cases=None):
    device = torch.device(cfg["device"])
    class_names = data.get_class_names(cfg)
    out_dir = os.path.join(cfg["output_dir"], "evaluation", os.path.splitext(checkpoint_name)[0])
    pred_dir = os.path.join(out_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    model = load_model(cfg, os.path.join(cfg["output_dir"], checkpoint_name), device)
    _, val_list = data.get_data_lists(cfg)
    val_list = val_list[:max_cases] if max_cases else val_list

    rows = []
    for item in tqdm(val_list, desc="Evaluating"):
        img_nii = nib.load(item["image"])
        seg = predict_image(model, img_nii.get_fdata(dtype=np.float32), cfg, device)
        nib.save(nib.Nifti1Image(seg, img_nii.affine), os.path.join(pred_dir, f"{item['name']}.nii.gz"))

        gt = np.asarray(nib.load(item["label"]).dataobj)
        rows.append({"case": item["name"], **dict(zip(class_names[1:], dice_per_class(seg, gt, cfg["num_classes"])))})
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "dice_per_case.csv"), index=False)

    df = pd.DataFrame(rows).set_index("case")
    per_class = df.mean(skipna=True)
    summary = {"checkpoint": checkpoint_name, "n_cases": len(df), "mean_dice": float(per_class.mean()),
               "dice_per_class": {k: float(v) for k, v in per_class.items()}}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=4)
    print(f"Mean Dice ({len(df)} cases, {len(per_class)} classes): {summary['mean_dice']:.4f}")
    print(per_class.round(4).to_string())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default=CONFIG["output_dir"], help="training output directory")
    parser.add_argument("--checkpoint", default="checkpoint_final.pt")
    parser.add_argument("--max_cases", type=int, default=None, help="evaluate only the first N cases")
    args = parser.parse_args()

    # use the configuration saved by the training run (falls back to config.py)
    cfg_path = os.path.join(args.output_dir, "training_config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else dict(CONFIG)
    cfg["output_dir"] = args.output_dir
    evaluate(cfg, args.checkpoint, args.max_cases)

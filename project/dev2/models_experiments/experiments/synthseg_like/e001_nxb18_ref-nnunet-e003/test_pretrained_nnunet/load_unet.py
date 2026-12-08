"""Segment synth_00000 with the U-Net trained by this experiment (../models/checkpoint_best.pt) and compare
it with the prediction of the pretrained nnU-Net e003 weights (predictions/synth_00000.nii.gz, made with
predict.py), both against the ground truth and against each other.

    conda activate BrainST
    python load_unet.py [--checkpoint ../models/checkpoint_best.pt] [--case synth_00000] [--device cuda:2]

Writes predictions/<case>_unet_<checkpoint name>.nii.gz.
"""

import argparse
import json
import os
import time

import nibabel as nib
import numpy as np
import torch

from load_nnunet import EXP_DIR  # also puts ../ on sys.path
import data  # noqa: E402  (../data.py)
import evaluate  # noqa: E402  (../evaluate.py)

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(EXP_DIR, "models")


def load_unet_model(checkpoint_path, cfg, device="cpu"):
    """ResEncUNet (eval mode, full-resolution output only) with the weights of a checkpoint of ../train.py."""
    return evaluate.load_model(cfg, checkpoint_path, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join(MODELS_DIR, "checkpoint_best.pt"))
    parser.add_argument("--case", default="synth_00000")
    parser.add_argument("--nnunet_pred", default=None, help="default: predictions/<case>.nii.gz")
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()

    # configuration saved by the training run
    cfg = json.load(open(os.path.join(os.path.dirname(args.checkpoint), "training_config.json")))
    device = torch.device(args.device)
    image_path = os.path.join(cfg["images_dir"], f"{args.case}.nii.gz")
    label_path = os.path.join(cfg["labels_dir"], f"{args.case}.nii.gz")
    nnunet_path = args.nnunet_pred or os.path.join(HERE, "predictions", f"{args.case}.nii.gz")
    ckpt_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    out_path = os.path.join(HERE, "predictions", f"{args.case}_unet_{ckpt_name}.nii.gz")

    epoch = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["epoch"]
    model = load_unet_model(args.checkpoint, cfg, device)
    print(f"Loaded {args.checkpoint} (epoch {epoch})")

    img_nii = nib.load(image_path)
    t0 = time.time()
    seg = evaluate.predict_image(model, img_nii.get_fdata(dtype=np.float32), cfg, device)
    print(f"Predicted {image_path} in {time.time() - t0:.1f} s")
    nib.save(nib.Nifti1Image(seg, img_nii.affine), out_path)
    print(f"Saved {out_path}")

    gt = np.asarray(nib.load(label_path).dataobj)
    nnunet = np.asarray(nib.load(nnunet_path).dataobj)
    n = cfg["num_classes"]
    dice_unet = evaluate.dice_per_class(seg, gt, n)
    dice_nnunet = evaluate.dice_per_class(nnunet, gt, n)
    dice_between = evaluate.dice_per_class(seg, nnunet, n)

    print(f"\nVoxels with the same label (U-Net vs nnU-Net): {100 * np.mean(seg == nnunet):.2f} %")
    print(f"\n  {'class':40s} {'U-Net':>8s} {'nnU-Net':>8s} {'diff':>8s} {'U-Net vs nnU-Net':>17s}")
    for name, du, dn, db in zip(data.get_class_names(cfg)[1:], dice_unet, dice_nnunet, dice_between):
        print(f"  {name:40s} {du:8.4f} {dn:8.4f} {du - dn:+8.4f} {db:17.4f}")
    mu, mn = np.nanmean(dice_unet), np.nanmean(dice_nnunet)
    print(f"  {'mean (18 classes)':40s} {mu:8.4f} {mn:8.4f} {mu - mn:+8.4f} {np.nanmean(dice_between):17.4f}")


if __name__ == "__main__":
    main()

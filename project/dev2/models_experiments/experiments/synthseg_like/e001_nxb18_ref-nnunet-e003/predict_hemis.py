"""Segment the MRIxFields hemisphere images (one image per hemisphere, made by
data/real/mrixfields/images/hemis/split_all.sh) with a model trained by train.py, as nnU-Net's
predict_hemis.sh does for experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM (predictions/mrixfields/hemis_fold0).

    data/real/mrixfields/images/hemis/<contrast>/<field>/<case>/<case>_0000.{left,right}.nii.gz
    -> <out_dir>/_work/split_preds/<contrast>/<field>/<case>_{left,right}.nii.gz   (labels 0..18)

The left / right predictions are merged afterwards with libraries/new_nextbrain_utils/merge_emis.py
(see predictions/mrixfields/hemis_fold0/run.sh).

Inference as nnU-Net's predictor (the test images are 0.5 mm, the training images 0.4 mm):
    crop to the non-zero box -> z-score -> resample to the training spacing (cubic spline, order 3,
    skimage, as nnU-Net) -> sliding window + Gaussian weighting + 8x mirroring -> softmax ->
    resample the probabilities back to the cropped grid (linear, as nnU-Net) -> argmax -> paste back.
No reorientation (as nnU-Net): the arrays are used in the orientation of the file.

    conda activate BrainST
    python predict_hemis.py --contrasts T1w,T2w,FLAIR --fields 3T --device cuda:0 --num_parts 4 --part_id 0
Already predicted hemispheres are skipped.
"""

import argparse
import glob
import json
import os
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from skimage.transform import resize
from torch.amp import autocast

import data
import evaluate

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
HEMIS_DIR = os.path.join(EXP_DIR, "..", "..", "..", "data", "real", "mrixfields", "images", "hemis")


@torch.no_grad()
def predict_image_resampled(model, image, zooms, cfg, device, target_spacing):
    """Label map (uint8, same shape as `image`) for an image of voxel size `zooms` (mm, per array axis)."""
    inf = cfg["inference"]
    bbox = data.crop_to_nonzero(image)
    crop = data.zscore(image[bbox].astype(np.float32))
    shape = crop.shape
    new_shape = [int(round(s * z / target_spacing)) for s, z in zip(shape, zooms)]  # nnU-Net compute_new_shape
    if list(new_shape) != list(shape):
        crop = resize(crop, new_shape, order=3, mode="edge", anti_aliasing=False).astype(np.float32)
    x = torch.from_numpy(crop)[None, None].to(device)
    with autocast("cuda", enabled=cfg["amp"]):
        logits = sliding_window_inference(
            x, roi_size=cfg["patch_size"], sw_batch_size=inf["sw_batch_size"],
            predictor=lambda patch: evaluate.predict_with_mirroring(model, patch, inf["mirroring"]),
            overlap=inf["overlap"], mode="gaussian", sigma_scale=inf["sigma_scale"],
        )
    probs = torch.softmax(logits.float(), 1)
    del logits
    if list(new_shape) != list(shape):
        probs = F.interpolate(probs, size=list(shape), mode="trilinear", align_corners=False)
    seg = np.zeros(image.shape, dtype=np.uint8)
    seg[bbox] = probs.argmax(1)[0].cpu().numpy().astype(np.uint8)
    return seg


def list_hemispheres(hemis_dir, contrasts, fields):
    """[(contrast, field, case, side, path)] for every case with both hemispheres."""
    items = []
    for contrast in contrasts:
        for field in fields:
            for case_dir in sorted(glob.glob(os.path.join(hemis_dir, contrast, field, "*"))):
                case = os.path.basename(case_dir)
                paths = {s: os.path.join(case_dir, f"{case}_0000.{s}.nii.gz") for s in ("left", "right")}
                if all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in paths.values()):
                    items += [(contrast, field, case, s, p) for s, p in paths.items()]
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join(EXP_DIR, "models", "checkpoint_final.pt"))
    parser.add_argument("--hemis_dir", default=os.path.normpath(HEMIS_DIR))
    parser.add_argument("--out_dir", default=os.path.join(EXP_DIR, "predictions", "mrixfields", "hemis_fold0"))
    parser.add_argument("--contrasts", default="T1w,T2w,FLAIR")
    parser.add_argument("--fields", default="3T")
    parser.add_argument("--target_spacing", type=float, default=0.4, help="training voxel size (mm)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_parts", type=int, default=1, help="split the work over several processes")
    parser.add_argument("--part_id", type=int, default=0)
    args = parser.parse_args()

    # configuration saved by the training run
    cfg = json.load(open(os.path.join(os.path.dirname(args.checkpoint), "training_config.json")))
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True

    items = list_hemispheres(args.hemis_dir, args.contrasts.split(","), args.fields.split(","))
    items = items[args.part_id::args.num_parts]
    out_root = os.path.join(args.out_dir, "_work", "split_preds")
    todo = [it for it in items
            if not os.path.isfile(os.path.join(out_root, it[0], it[1], f"{it[2]}_{it[3]}.nii.gz"))]
    print(f"checkpoint: {args.checkpoint}")
    print(f"part {args.part_id}/{args.num_parts}: {len(items)} hemispheres, {len(todo)} to do, device {device}",
          flush=True)

    model = evaluate.load_model(cfg, args.checkpoint, device)
    for k, (contrast, field, case, side, path) in enumerate(todo):
        t0 = time.time()
        img = nib.load(path)
        image = img.get_fdata(dtype=np.float32)
        zooms = [float(z) for z in img.header.get_zooms()[:3]]
        seg = predict_image_resampled(model, image, zooms, cfg, device, args.target_spacing)
        out = os.path.join(out_root, contrast, field, f"{case}_{side}.nii.gz")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        nib.save(nib.Nifti1Image(seg, img.affine), out + ".tmp.nii.gz")
        os.replace(out + ".tmp.nii.gz", out)  # a killed run never leaves a partial file
        print(f"[{k + 1}/{len(todo)}] {contrast}/{field}/{case}_{side} {image.shape} {time.time() - t0:.1f} s",
              flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

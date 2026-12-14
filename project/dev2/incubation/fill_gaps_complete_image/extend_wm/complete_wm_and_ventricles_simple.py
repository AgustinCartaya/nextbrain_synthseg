#!/usr/bin/env python
"""
complete_wm_and_ventricles_simple.py -- simple version of complete_wm_and_ventricles.py (TODO.txt, Algorithm 2).

The compressed hemisphere (04_create_full_brain step 3) has its medial edge at x = k (cut plane at k - 0.5;
x = plane normal, medial side at low x, y = posterior->anterior, z = inferior->superior).

For each coronal slice (fixed y), for each row (fixed z):
    going from the exterior of the brain to the middle (decreasing x), take the last label before only background
    remains (= the most medial tissue voxel) and its distance to the border (medial edge x = k, i.e. the number of
    background voxels between them). If the distance is less than 3 mm and the label is WM (7) or ventricle (50),
    fill the background voxels between it and the medial edge with that label.
No restriction to the corpus callosum rows (that is the difference with complete_wm_and_ventricles.py).

inputs   dev2/gt_labels_5_cases/04_create_full_brain/data/steps/case-N_03_compressed.nii.gz (+ case-N.json for k)
outputs  data/complete_wm_and_ventricles_simple/labels/case-N.nii.gz   filled labels (same grid / affine / dtype)
         data/complete_wm_and_ventricles_simple/masks/case-N.nii.gz    1 on the filled voxels, 0 elsewhere (uint8)

USED COMMAND:
    conda run -n nxb python complete_wm_and_ventricles_simple.py
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
DEV2 = HERE.parents[1]
IN_DIR = DEV2 / "gt_labels_5_cases/04_create_full_brain/data/steps"
OUT_DIR = HERE / "data/complete_wm_and_ventricles_simple"

WM, VENTRICLES, CORTEX = 7, 50, 3
FILL_LABELS = (WM, VENTRICLES)
FILL_LABELS = WM
MAX_DIST_MM = 2.0           # fill only gaps shorter than this


def fill(labels, k, max_dist_vox):
    """Fill the medial gaps in place. Returns the bool mask of the filled voxels."""
    W = labels.shape[0]
    half = labels[k:]                                            # view: medial edge at index 0
    tissue = half > 0
    has = tissue.any(0)
    first = tissue.argmax(0)                                     # (y, z) most medial tissue voxel
    last_label = np.take_along_axis(half, first[None], 0)[0]
    do = has & np.isin(last_label, FILL_LABELS) & (first > 0) & (first < max_dist_vox)
    x = np.arange(W - k)[:, None, None]
    mask_half = do[None] & (x < first[None])                    # background between the edge and the tissue
    half[mask_half] = np.broadcast_to(last_label[None], half.shape)[mask_half]
    mask = np.zeros(labels.shape, bool)
    mask[k:] = mask_half
    return mask


def run_case(case):
    img = nib.load(IN_DIR / f"case-{case}_03_compressed.nii.gz")
    labels = np.asarray(img.dataobj).copy()
    info = json.load(open(IN_DIR / f"case-{case}.json"))["plane"]
    k, vox = info["plane_layer_k"], info["voxel_mm"]

    mask = fill(labels, k, MAX_DIST_MM / vox)

    out = nib.Nifti1Image(labels, img.affine, img.header)
    out.set_data_dtype(img.get_data_dtype())
    nib.save(out, OUT_DIR / "labels" / f"case-{case}.nii.gz")
    m = nib.Nifti1Image(mask.astype(np.uint8), img.affine, img.header)
    m.set_data_dtype(np.uint8)
    nib.save(m, OUT_DIR / "masks" / f"case-{case}.nii.gz")

    n_wm = int((mask & (labels == WM)).sum())
    n_ven = int((mask & (labels == VENTRICLES)).sum())
    print(f"case-{case}: k={k}, filled WM {n_wm} vox ({n_wm * vox ** 3:.1f} mm3), "
          f"ventricles {n_ven} vox ({n_ven * vox ** 3:.1f} mm3)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    (OUT_DIR / "labels").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "masks").mkdir(parents=True, exist_ok=True)
    with Pool(len(args.cases)) as p:
        p.map(run_case, args.cases)


if __name__ == "__main__":
    main()

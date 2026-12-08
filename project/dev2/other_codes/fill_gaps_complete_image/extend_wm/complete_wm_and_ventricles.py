#!/usr/bin/env python
"""
complete_wm_and_ventricles.py -- fill the medial gap of the corpus callosum (WM) and the ventricles (see TODO.txt).

The compressed hemisphere (04_create_full_brain step 3) has the cut plane at the voxel edge k - 0.5 (x = plane normal,
medial side at low x, y = posterior->anterior, z = inferior->superior). Columns whose tissue did not cross the plane
were not pushed, so the corpus callosum and the ventricles can end a few voxels before the plane, leaving a background
gap on the midline. This script closes that gap.

Per coronal slice (fixed y):
    xc   = k + 3 mm                 reference column, 3 mm lateral of the medial edge
    CC   = WM voxels of column xc that belong to the corpus callosum: the largest connected WM component of the
           sagittal slice x = xc (after a small opening that cuts thin bridges to gyral WM)
    TC   = going top -> bottom, the last cortical voxel before the CC (nearest cortex above the CC)
    BC   = going bottom -> top, the last cortical voxel before the CC (nearest cortex below the CC)
           (no cortex above / below -> top / bottom of the column's tissue)
    for each row z strictly between BC and TC:
        going from the exterior of the brain to the middle (decreasing x), take the last label before only background
        remains (= the most medial tissue voxel). If it is WM (7) or ventricle (50), fill the background voxels between
        it and the medial edge (x = k) with that label.
Slices without CC in column xc are left unchanged.

Labels: cortex 3, WM 7, ventricles 50.

inputs   dev2/gt_labels_5_cases/04_create_full_brain/data/steps/case-N_03_compressed.nii.gz (+ case-N.json for k, voxel)
outputs  data/complete_wm_and_ventricles/case-N.nii.gz   same grid / affine / dtype as the input

USED COMMAND:
    conda run -n nxb python complete_wm_and_ventricles.py
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
DEV2 = HERE.parents[1]
IN_DIR = DEV2 / "gt_labels_5_cases/04_create_full_brain/data/steps"
OUT_DIR = HERE / "data/complete_wm_and_ventricles"

CORTEX, WM, VENTRICLES = 3, 7, 50
FILL_LABELS = (WM, VENTRICLES)
MARGIN_MM = 3.0
OPEN_ITERS = 2               # opening of the sagittal WM mask before picking the CC component (voxels)


def corpus_callosum_mask(sag):
    """2D (y, z) mask of the corpus callosum in a sagittal slice: largest WM component after a small opening."""
    wm = sag == WM
    opened = ndi.binary_opening(wm, iterations=OPEN_ITERS)
    lab, n = ndi.label(opened)
    if n == 0:
        return np.zeros_like(wm)
    sizes = ndi.sum(opened, lab, index=np.arange(1, n + 1))
    cc = lab == (np.argmax(sizes) + 1)
    # give back the voxels removed by the opening, as long as they touch the kept component
    return ndi.binary_propagation(cc, mask=wm)


def fill_slice(sl, k, xc, cc_col):
    """Fill one coronal slice sl (x, z) in place. cc_col: bool (z,) corpus callosum voxels of column xc.

    Returns (TC, BC, filled WM voxels, filled ventricle voxels) or None if the slice has no CC.
    """
    zc = np.nonzero(cc_col)[0]
    if zc.size == 0:
        return None
    col = sl[xc]
    z_lo, z_hi = zc[0], zc[-1]

    above = np.nonzero(col[z_hi + 1:] == CORTEX)[0]                  # top -> bottom: nearest cortex above the CC
    if above.size:
        tc = z_hi + 1 + above[0]
    else:
        tissue = np.nonzero(col > 0)[0]
        tc = tissue[-1] + 1
    below = np.nonzero(col[:z_lo] == CORTEX)[0]                      # bottom -> top: nearest cortex below the CC
    bc = below[-1] if below.size else np.nonzero(col > 0)[0][0] - 1

    n = {WM: 0, VENTRICLES: 0}
    for z in range(bc + 1, tc):
        row = sl[k:, z]
        t = np.nonzero(row > 0)[0]
        if t.size == 0 or t[0] == 0:                                 # empty row or no gap
            continue
        lab = row[t[0]]
        if lab in FILL_LABELS:
            row[:t[0]] = lab
            n[lab] += int(t[0])
    return tc, bc, n[WM], n[VENTRICLES]


def run_case(case):
    img = nib.load(IN_DIR / f"case-{case}_03_compressed.nii.gz")
    labels = np.asarray(img.dataobj).copy()
    info = json.load(open(IN_DIR / f"case-{case}.json"))["plane"]
    k, vox = info["plane_layer_k"], info["voxel_mm"]
    xc = k + int(round(MARGIN_MM / vox))

    cc = corpus_callosum_mask(labels[xc])                            # (y, z)
    n_slices = n_wm = n_ven = 0
    for y in range(labels.shape[1]):
        r = fill_slice(labels[:, y, :], k, xc, cc[y])
        if r is None:
            continue
        n_slices += 1
        n_wm += r[2]
        n_ven += r[3]

    out = nib.Nifti1Image(labels, img.affine, img.header)
    out.set_data_dtype(img.get_data_dtype())
    nib.save(out, OUT_DIR / f"case-{case}.nii.gz")
    print(f"case-{case}: k={k}, xc={xc}, slices with CC {n_slices}, filled WM {n_wm} vox "
          f"({n_wm * vox ** 3:.1f} mm3), ventricles {n_ven} vox ({n_ven * vox ** 3:.1f} mm3)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with Pool(len(args.cases)) as p:
        p.map(run_case, args.cases)


if __name__ == "__main__":
    main()

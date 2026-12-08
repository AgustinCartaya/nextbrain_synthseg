#!/usr/bin/env python
"""
run_all.py -- v5 brain compression on the 5 NextBrain cases (one process per case).

    conda run -n nxb python run_all.py                     # all cases, default parameters
    conda run -n nxb python run_all.py --cases 1 4         # some cases
    conda run -n nxb python run_all.py --sigma-mm 40       # other parameters (see collide.py)

Pipeline per case: rotate_and_mirror.rotate_and_mirror (steps 0-3) -> collide.collide (step 4) -> save (step 5).

inputs   dev2/gt_labels_5_cases/03_labels_cleaning/data/outputs/labels/case-N.nii.gz  (1-3 right, 4-5 left hemisphere)
outputs  data/labels/case-N.nii.gz                   whole brain, closest canonical orientation (RAS), uint16
         data/steps/case-N_02_SR_aligned.nii.gz      original hemisphere in the plane frame (step 2)
         data/steps/case-N_03_SL_mirrored.nii.gz     its mirror across the cut plane (step 3)
         data/steps/case-N_04_SR_deformed.nii.gz     original half after the compression (step 4)
         data/steps/case-N_04_SL_deformed.nii.gz     mirrored half after the compression (step 4)
         data/steps/case-N.json                      plane and compression parameters / numbers
All step images overlay the input in world space.

USED COMMAND:
    conda run -n nxb python run_all.py
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np

import collide as cl
import rotate_and_mirror as rm

HERE = Path(__file__).resolve().parent
IN_DIR = rm.DEV2 / "gt_labels_5_cases/03_labels_cleaning/data/outputs/labels"
OUT_LABELS = HERE / "data/labels"
OUT_STEPS = HERE / "data/steps"
HEMI = {1: "right", 2: "right", 3: "right", 4: "left", 5: "left"}


def run_case(case, params):
    img = nib.load(IN_DIR / f"case-{case}.nii.gz")
    labels = np.asarray(img.dataobj).astype(np.uint16)

    # steps 0-3
    halves = rm.rotate_and_mirror(labels, img.affine.copy(), HEMI[case], rm.label_classes())
    del labels
    pre = OUT_STEPS / f"case-{case}"
    rm.save(halves["SR"], halves["A_SR"], f"{pre}_02_SR_aligned.nii.gz")
    rm.save(halves["SL"], halves["A_SL"], f"{pre}_03_SL_mirrored.nii.gz")

    # step 4
    whole, affine, info, (SL_def, SR_def) = cl.collide(halves, **params)
    rm.save(SR_def, affine, f"{pre}_04_SR_deformed.nii.gz")
    rm.save(SL_def, affine, f"{pre}_04_SL_deformed.nii.gz")
    del SL_def, SR_def

    # step 5: whole brain in the closest canonical orientation (the plane rotation stays in the affine)
    out = nib.as_closest_canonical(nib.Nifti1Image(whole, affine))
    out.set_data_dtype(np.uint16)
    nib.save(out, OUT_LABELS / f"case-{case}.nii.gz")

    json.dump(dict(case=case, plane=halves["info"], compression=info), open(f"{pre}.json", "w"), indent=2)
    print(f"case-{case}: tilt {halves['info']['tilt_deg']:.1f} deg, contact columns {info['columns_in_contact']}, "
          f"max penetration {info['penetration_max_mm']:.1f} mm, fold-clipped columns {info['columns_fold_clipped']}"
          f" -> {OUT_LABELS / f'case-{case}.nii.gz'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=sorted(HEMI), choices=sorted(HEMI))
    ap.add_argument("--compression-mm", type=float, default=cl.COMPRESSION_MM)
    ap.add_argument("--sigma-mm", type=float, default=cl.SIGMA_MM)
    ap.add_argument("--stiffness-original", type=float, default=1.0)
    ap.add_argument("--stiffness-mirror", type=float, default=1.0)
    ap.add_argument("--reference", choices=["plane", "contact"], default=cl.REFERENCE)
    ap.add_argument("--workers", type=int, default=5, help="parallel cases (each needs ~15 GB of RAM)")
    a = ap.parse_args()
    params = dict(compression_mm=a.compression_mm, sigma_mm=a.sigma_mm, stiffness_original=a.stiffness_original,
                  stiffness_mirror=a.stiffness_mirror, reference=a.reference)
    OUT_LABELS.mkdir(parents=True, exist_ok=True)
    OUT_STEPS.mkdir(parents=True, exist_ok=True)
    with Pool(min(a.workers, len(a.cases))) as p:
        p.starmap(run_case, [(c, params) for c in a.cases])


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
run_all.py -- v6 brain compression (simplified) on the 5 NextBrain cases (one process per case).

    conda run -n nxb python run_all.py                     # all cases, default parameters
    conda run -n nxb python run_all.py --cases 1 4         # some cases
    conda run -n nxb python run_all.py --sigma-mm 40       # other parameters (see compress_and_mirror.py)

Pipeline per case: rotate_to_plane (steps 0-2) -> compress (step 3) -> mirror (step 4) -> save.
Same result as ../v5_brain_compression with its default parameters, computed on one hemisphere only.

inputs   dev2/gt_labels_5_cases/03_labels_cleaning/data/outputs/labels/case-N.nii.gz  (1-3 right, 4-5 left hemisphere)
outputs  data/labels/case-N.nii.gz                whole brain, closest canonical orientation (RAS), uint16
         data/steps/case-N_02_aligned.nii.gz      hemisphere rotated to the cut plane, nothing clipped (step 2)
         data/steps/case-N_03_compressed.nii.gz   hemisphere with the tissue beyond the plane pushed back (step 3)
         data/steps/case-N.json                   plane and compression numbers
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

import compress_and_mirror as cm
import rotate_to_plane as rp

HERE = Path(__file__).resolve().parent
IN_DIR = rp.DEV2 / "gt_labels_5_cases/03_labels_cleaning/data/outputs/labels"
OUT_LABELS = HERE / "data/labels"
OUT_STEPS = HERE / "data/steps"
HEMI = {1: "right", 2: "right", 3: "right", 4: "left", 5: "left"}


def run_case(case, compression_mm, sigma_mm):
    img = nib.load(IN_DIR / f"case-{case}.nii.gz")
    labels = np.asarray(img.dataobj).astype(np.uint16)
    pre = OUT_STEPS / f"case-{case}"

    aligned = rp.rotate_to_plane(labels, img.affine.copy(), HEMI[case], rp.label_classes())     # steps 0-2
    del labels
    rp.save(aligned["labels"], aligned["affine"], f"{pre}_02_aligned.nii.gz")

    compressed, info = cm.compress(aligned, compression_mm, sigma_mm)                            # step 3
    rp.save(compressed, aligned["affine"], f"{pre}_03_compressed.nii.gz")

    whole, affine = cm.mirror(compressed, aligned)                                               # step 4
    out = nib.as_closest_canonical(nib.Nifti1Image(whole, affine))
    out.set_data_dtype(np.uint16)
    nib.save(out, OUT_LABELS / f"case-{case}.nii.gz")

    json.dump(dict(case=case, plane=aligned["info"], compression=info), open(f"{pre}.json", "w"), indent=2)
    print(f"case-{case}: tilt {aligned['info']['tilt_deg']:.1f} deg, columns pushed {info['columns_pushed']}, "
          f"max push {info['push_max_mm']:.1f} mm, fold-clipped columns {info['columns_fold_clipped']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=sorted(HEMI), choices=sorted(HEMI))
    ap.add_argument("--compression-mm", type=float, default=cm.COMPRESSION_MM)
    ap.add_argument("--sigma-mm", type=float, default=cm.SIGMA_MM)
    ap.add_argument("--workers", type=int, default=5, help="parallel cases (each needs ~10 GB of RAM)")
    a = ap.parse_args()
    OUT_LABELS.mkdir(parents=True, exist_ok=True)
    OUT_STEPS.mkdir(parents=True, exist_ok=True)
    with Pool(min(a.workers, len(a.cases))) as p:
        p.starmap(run_case, [(c, a.compression_mm, a.sigma_mm) for c in a.cases])


if __name__ == "__main__":
    main()

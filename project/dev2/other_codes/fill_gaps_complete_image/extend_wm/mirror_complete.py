#!/usr/bin/env python
"""
mirror_complete.py -- whole brain from the filled hemispheres (step 4 of 04_create_full_brain, on the filled labels).

The hemisphere filled by complete_wm_and_ventricles_simple.py is flipped across the cut plane and the two halves are
merged with compress_and_mirror.mirror (the hemisphere wins where both have tissue), then saved like run_all.py does
(closest canonical orientation, RAS, uint16).

inputs   data/complete_wm_and_ventricles_simple/labels/case-N.nii.gz                  filled hemisphere
         dev2/gt_labels_5_cases/04_create_full_brain/data/steps/case-N.json            plane layer k
outputs  data/labels_complete/case-N.nii.gz                                         whole brain

Nothing is written outside this folder (compress_and_mirror is imported read-only, no __pycache__ there).

USED COMMAND:
    conda run -n nxb python mirror_complete.py
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
DEV2 = HERE.parents[1]
FULL_BRAIN = DEV2 / "gt_labels_5_cases/04_create_full_brain"
sys.dont_write_bytecode = True                             # do not write __pycache__ in 04_create_full_brain
sys.path.insert(0, str(FULL_BRAIN))
from compress_and_mirror import mirror  # noqa: E402

IN_DIR = HERE / "data/complete_wm_and_ventricles_simple/labels"
STEPS = FULL_BRAIN / "data/steps"
OUT_DIR = HERE / "data/labels_complete"


def run_case(case):
    img = nib.load(IN_DIR / f"case-{case}.nii.gz")
    hemi = np.asarray(img.dataobj).astype(np.uint16)
    k = json.load(open(STEPS / f"case-{case}.json"))["plane"]["plane_layer_k"]

    whole, affine = mirror(hemi, dict(k=k, affine=img.affine.copy()))
    out = nib.as_closest_canonical(nib.Nifti1Image(whole, affine))
    out.set_data_dtype(np.uint16)
    nib.save(out, OUT_DIR / f"case-{case}.nii.gz")
    print(f"case-{case}: k={k}, hemisphere {hemi.shape} -> whole {out.shape}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with Pool(len(args.cases)) as p:
        p.map(run_case, args.cases)


if __name__ == "__main__":
    main()

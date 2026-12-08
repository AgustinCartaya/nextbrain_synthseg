#!/usr/bin/env python
"""
run_all.py -- run mirror.py (mirror only, no seam fill) on the 5 NextBrain cases (one process per case).

    conda run -n nxb python run_all.py                  # all cases, final labels only
    conda run -n nxb python run_all.py --cases 1 4      # some cases
    conda run -n nxb python run_all.py --steps          # also save the intermediate steps

inputs   ../03_labels_cleaning/data/outputs/labels/case-N.nii.gz  (cases 1-3 right, 4-5 left hemisphere)
outputs  data/outputs/labels/case-N.nii.gz                         whole brain
         data/outputs/steps/case-N_NN_*.nii.gz                     intermediate steps (with --steps)


         USED COMMAND:
         conda run -n nxb python run_all.py --steps
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

from mirror import DEV2, run

HERE = Path(__file__).resolve().parent
IN_DIR = DEV2 / "gt_labels_5_cases/03_labels_cleaning/data/outputs/labels"
OUT_LABELS = HERE / "data/outputs/labels"
OUT_STEPS = HERE / "data/outputs/steps"

HEMI = {1: "right", 2: "right", 3: "right", 4: "left", 5: "left"}


def run_case(case, save_steps):
    out = OUT_LABELS / f"case-{case}.nii.gz"
    run(IN_DIR / f"case-{case}.nii.gz", out, HEMI[case], steps_dir=OUT_STEPS if save_steps else None)
    print(f"case-{case} -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=sorted(HEMI), choices=sorted(HEMI))
    ap.add_argument("--steps", action="store_true", help=f"also save the intermediate steps in {OUT_STEPS}")
    ap.add_argument("--workers", type=int, default=5, help="parallel cases (each needs a few GB of RAM)")
    args = ap.parse_args()
    with Pool(min(args.workers, len(args.cases))) as p:
        p.starmap(run_case, [(c, args.steps) for c in args.cases])


if __name__ == "__main__":
    main()

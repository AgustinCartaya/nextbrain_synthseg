#!/usr/bin/env python
"""
run_all.py -- run mirror_left_wins.py on the 5 NextBrain cases (one process per case).

    conda run -n nxb python run_all.py                  # all cases, final labels only
    conda run -n nxb python run_all.py --cases 1 4
    conda run -n nxb python run_all.py --steps          # also save the mirrored copy

inputs   dev2/gt_labels_5_cases/03_labels_cleaning/data/outputs/labels/case-N.nii.gz (1-3 right, 4-5 left)
outputs  data/outputs/labels/case-N.nii.gz            whole brain
         data/outputs/steps/case-N_03_mirrored_copy.nii.gz   (with --steps)
         data/outputs/steps/case-N_plane.json         plane parameters

USED COMMAND:
    conda run -n nxb python run_all.py --steps
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from mirror_left_wins import DEV2, run

HERE = Path(__file__).resolve().parent
IN_DIR = DEV2 / "gt_labels_5_cases/03_labels_cleaning/data/outputs/labels"
OUT_LABELS = HERE / "data/outputs/labels"
OUT_STEPS = HERE / "data/outputs/steps"
HEMI = {1: "right", 2: "right", 3: "right", 4: "left", 5: "left"}


def run_case(case, save_steps):
    out = OUT_LABELS / f"case-{case}.nii.gz"
    info = run(IN_DIR / f"case-{case}.nii.gz", out, HEMI[case], steps_dir=OUT_STEPS if save_steps else None)
    OUT_STEPS.mkdir(parents=True, exist_ok=True)
    (OUT_STEPS / f"case-{case}_plane.json").write_text(json.dumps(info, indent=2))
    print(f"case-{case} -> {out}  {info}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=sorted(HEMI), choices=sorted(HEMI))
    ap.add_argument("--steps", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    with Pool(min(args.workers, len(args.cases))) as p:
        p.starmap(run_case, [(c, args.steps) for c in args.cases])


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
run_all.py -- run mirror_sdf_mean.py on the 5 NextBrain cases (one case after the other; each case uses
--procs processes for the per-label distance maps).

    conda run -n nxb python run_all.py                  # all cases, final labels only
    conda run -n nxb python run_all.py --cases 1 4 --band-mm 3
    conda run -n nxb python run_all.py --steps          # also save the mirrored copy and the band mask

inputs   dev2/gt_labels_5_cases/03_labels_cleaning/data/outputs/labels/case-N.nii.gz (1-3 right, 4-5 left)
outputs  data/outputs/labels/case-N.nii.gz
         data/outputs/steps/case-N_03_mirrored_copy.nii.gz, case-N_04_band.nii.gz   (with --steps)
         data/outputs/steps/case-N_plane.json

USED COMMAND:
    conda run -n nxb python run_all.py --steps
"""
import argparse
import json
import time
from pathlib import Path

from mirror_sdf_mean import BAND_MM, DEV2, run

HERE = Path(__file__).resolve().parent
IN_DIR = DEV2 / "gt_labels_5_cases/03_labels_cleaning/data/outputs/labels"
OUT_LABELS = HERE / "data/outputs/labels"
OUT_STEPS = HERE / "data/outputs/steps"
HEMI = {1: "right", 2: "right", 3: "right", 4: "left", 5: "left"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=sorted(HEMI), choices=sorted(HEMI))
    ap.add_argument("--steps", action="store_true")
    ap.add_argument("--band-mm", type=float, default=BAND_MM)
    ap.add_argument("--sampler", default="nn", choices=["nn", "onehot"])
    ap.add_argument("--procs", type=int, default=48)
    a = ap.parse_args()
    OUT_STEPS.mkdir(parents=True, exist_ok=True)
    for c in a.cases:
        t = time.time()
        out = OUT_LABELS / f"case-{c}.nii.gz"
        info = run(IN_DIR / f"case-{c}.nii.gz", out, HEMI[c], steps_dir=OUT_STEPS if a.steps else None,
                   band_mm=a.band_mm, sampler=a.sampler, procs=a.procs)
        (OUT_STEPS / f"case-{c}_plane.json").write_text(json.dumps(info, indent=2))
        print(f"case-{c} -> {out}  ({time.time() - t:.0f} s)  {info}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
run_all.py -- fill_gaps on the 5 NextBrain whole-brain cases (one process per case, threads inside).

    conda run -n nxb python run_all.py                     # all cases, default parameters
    conda run -n nxb python run_all.py --cases 1 4         # some cases
    conda run -n nxb python run_all.py --gap-mm 0.8 --bs-mm 1.2   # other parameters (see fill_gaps.py)

inputs   dev2/gt_labels_5_cases/04_create_full_brain/data/labels/case-N.nii.gz
mapping  dev2/gt_labels_5_cases/src/mapping_seg7.yaml        (GM / WM / Brainstem label groups)
outputs  data/labels/case-N.nii.gz       filled labels (same grid, affine and dtype as the input)
         data/masks/case-N.nii.gz        uint8 bit mask of the filled voxels:
                                         1 = M1 enclosed hole, 2 = M2 GM-WM gap, 4 = M3 brainstem gap
         data/stats/case-N.json          statistics and timings per stage
         data/stats.json                 statistics of all the cases run

USED COMMAND:
    conda run -n nxb python run_all.py
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import fill_gaps as fg

HERE = Path(__file__).resolve().parent
IN_DIR = fg.DEV2 / "gt_labels_5_cases/04_create_full_brain/data/labels"
MAPPING = fg.DEV2 / "gt_labels_5_cases/src/mapping_seg7.yaml"
OUT = HERE / "data"
CASES = [1, 2, 3, 4, 5]


def run_case(case, gap_mm, bs_mm, threads):
    return fg.run(IN_DIR / f"case-{case}.nii.gz", OUT / f"labels/case-{case}.nii.gz", MAPPING,
                  mask_path=OUT / f"steps/case-{case}_gaps-mask.nii.gz", stats_path=OUT / f"steps/case-{case}_stats.json",
                  gap_mm=gap_mm, bs_mm=bs_mm, workers=threads)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=CASES, choices=CASES)
    ap.add_argument("--gap-mm", type=float, default=fg.GAP_MM, help=f"M2 radius (default {fg.GAP_MM} mm)")
    ap.add_argument("--bs-mm", type=float, default=fg.BS_MM, help=f"M3 brainstem closing radius (default {fg.BS_MM} mm)")
    ap.add_argument("--workers", type=int, default=5, help="parallel cases")
    ap.add_argument("--threads", type=int, default=fg.WORKERS, help=f"threads per case (default {fg.WORKERS})")
    a = ap.parse_args()
    with Pool(min(a.workers, len(a.cases))) as p:
        stats = p.starmap(run_case, [(c, a.gap_mm, a.bs_mm, a.threads) for c in a.cases])
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

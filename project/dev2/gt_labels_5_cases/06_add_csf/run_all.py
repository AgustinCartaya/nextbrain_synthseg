#!/usr/bin/env python
"""
run_all.py -- add the surrounding CSF (label 24) to the 5 complete-brain cases (one process per case).

    conda run -n nxb python run_all.py                    # all cases, default parameters
    conda run -n nxb python run_all.py --cases 1 4        # some cases
    conda run -n nxb python run_all.py --dilate-mm 1.5    # thicker CSF layer
    conda run -n nxb python run_all.py --no-fill-holes    # without step 5

inputs   dev2/gt_labels_5_cases/05_fill_gaps/data/labels/case-N.nii.gz
mapping  dev2/gt_labels_5_cases/src/mapping_seg7.yaml   (cortical label groups, see add_csf.CORTEX_GROUPS)
outputs  data/labels/case-N.nii.gz                      labels with the CSF (label 24)
         data/steps/case-N_cortex.nii.gz                step 1: cortical mask
         data/steps/case-N_cortex_dilated.nii.gz        step 2: dilated cortical mask
         data/steps/case-N_brain.nii.gz                 step 3: brain mask
         data/steps/case-N_csf_dilation.nii.gz          step 4: dilated cortex - brain
         data/steps/case-N_holes_filled.nii.gz          step 5: enclosed pockets added to the CSF
         data/steps/case-N_holes_rejected.nii.gz        step 5: enclosed pockets left as background
         data/steps/case-N_csf.nii.gz                   final CSF (step 4 + holes filled)
         data/stats.json                                statistics of the cases run
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import add_csf

HERE = Path(__file__).resolve().parent
IN_DIR = add_csf.DEV2 / "gt_labels_5_cases/05_fill_gaps/data/labels"
MAPPING = add_csf.DEV2 / "gt_labels_5_cases/src/mapping_seg7.yaml"
OUT_LABELS = HERE / "data/labels"
OUT_STEPS = HERE / "data/steps"
CASES = [1, 2, 3, 4, 5]


def run_case(case, dilate_mm, fill_holes, max_noncortical_boundary):
    return add_csf.run(IN_DIR / f"case-{case}.nii.gz", OUT_LABELS / f"case-{case}.nii.gz", MAPPING,
                       steps_dir=OUT_STEPS, dilate_mm=dilate_mm, do_fill_holes=fill_holes,
                       max_noncortical_boundary=max_noncortical_boundary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=CASES, choices=CASES)
    ap.add_argument("--dilate-mm", type=float, default=add_csf.DILATE_MM,
                    help=f"dilation of the cortical mask (default {add_csf.DILATE_MM} mm)")
    ap.add_argument("--fill-holes", action=argparse.BooleanOptionalAction, default=True,
                    help="step 5: enclosed background pockets become CSF (--no-fill-holes to disable)")
    ap.add_argument("--max-noncortical-boundary", type=float, default=add_csf.MAX_NONCORTICAL_BOUNDARY,
                    help="step 5: pockets with a larger fraction of non-cortical boundary are not filled "
                         f"(default {add_csf.MAX_NONCORTICAL_BOUNDARY})")
    ap.add_argument("--workers", type=int, default=5, help="parallel cases")
    a = ap.parse_args()
    with Pool(min(a.workers, len(a.cases))) as p:
        stats = p.starmap(run_case, [(c, a.dilate_mm, a.fill_holes, a.max_noncortical_boundary) for c in a.cases])
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

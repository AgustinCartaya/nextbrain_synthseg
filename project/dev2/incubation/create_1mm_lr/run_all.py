#!/usr/bin/env python
"""Run create_1mm_lr on every subject of nxb18 for the sizes in SIZES (or those given on the CLI).

Outputs : data/outputs/labels/<size>/<case>.nii.gz
Steps   : data/outputs/steps/<size>/<case>_*.nii.gz / .json
"""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from create_1mm_lr import create_1mm_lr  # noqa: E402

INPUT_DIR = "/home/agustin/phd/synthseg_nextbrain/project/dev2/gt_labels_5_cases/data/nxb18"
OUT_DIR = os.path.join(HERE, "data/outputs/labels")
STEPS_DIR = os.path.join(HERE, "data/outputs/steps")
SIZES = [(192, 192, 192), (160, 160, 160), (192, 192, 160)]


def _job(args):
    path, size = args
    tag = "x".join(map(str, size))
    name = os.path.basename(path)
    return create_1mm_lr(path, os.path.join(OUT_DIR, tag, name), size=size,
                         steps_dir=os.path.join(STEPS_DIR, tag))


def main():
    # optional CLI: sizes to run, e.g. `python run_all.py 192,192,160` (default: all SIZES)
    sizes = [tuple(int(v) for v in a.split(",")) for a in sys.argv[1:]] or SIZES
    cases = sorted(glob.glob(os.path.join(INPUT_DIR, "*.nii.gz")))
    jobs = [(c, s) for s in sizes for c in cases]
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        infos = list(ex.map(_job, jobs))
    for s in sizes:
        tag = "x".join(map(str, s))
        with open(os.path.join(STEPS_DIR, tag, "summary.json"), "w") as f:
            json.dump([i for i in infos if tuple(i["crop_size"]) == s], f, indent=2)


if __name__ == "__main__":
    main()

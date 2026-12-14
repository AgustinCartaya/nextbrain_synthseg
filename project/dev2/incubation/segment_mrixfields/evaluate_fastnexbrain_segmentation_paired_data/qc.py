#!/usr/bin/env python3
"""Registration QC of every pair (the pairs are assumed co-registered; some retrospective ones are not).

Usage:
    python qc.py --out-dir nxb16 --jobs 64

For each pair of pairs.csv (written by compute_pairs.py --list-only):
    brain_dice : Dice of the brain masks (native FastNextBrain label > 0) of A and B
    nmi        : normalised mutual information (H(A) + H(B)) / H(A, B) of the two raw images
                 (rawdata, 1 mm subsampling, 64 bins, voxels > 0 in either image). Independent of
                 the segmentations, but its level depends on the contrasts / scanner.
    qc_pass    : brain_dice >= --min-brain-dice (default 0.92 = the lowest brain_dice of any
                 prospective pair; the prospective pairs are known to be co-registered)
Output: qc.csv in --out-dir.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from common import image_path, seg_path


def qc_pair(r):
    a = np.asarray(nib.load(seg_path(r["subject"], r["field_a"], r["contrast_a"])).dataobj) > 0
    b = np.asarray(nib.load(seg_path(r["subject"], r["field_b"], r["contrast_b"])).dataobj) > 0
    brain_dice = 2.0 * (a & b).sum() / (a.sum() + b.sum())
    A = np.asarray(nib.load(image_path(r["subject"], r["field_a"], r["contrast_a"])).dataobj, np.float32)[::2, ::2, ::2]
    B = np.asarray(nib.load(image_path(r["subject"], r["field_b"], r["contrast_b"])).dataobj, np.float32)[::2, ::2, ::2]
    m = (A > 0) | (B > 0)
    x, y = A[m], B[m]
    x = np.clip(x / np.percentile(x[x > 0], 99.5), 0, 1)
    y = np.clip(y / np.percentile(y[y > 0], 99.5), 0, 1)
    h, _, _ = np.histogram2d(x, y, 64)
    p = h / h.sum()
    H = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    return brain_dice, (H(p.sum(1)) + H(p.sum(0))) / H(p.ravel())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--min-brain-dice", type=float, default=0.92)
    args = p.parse_args()
    out = Path(args.out_dir)
    pairs = pd.read_csv(out / "pairs.csv")
    with ProcessPoolExecutor(args.jobs) as ex:
        res = list(ex.map(qc_pair, pairs.to_dict("records"), chunksize=2))
    pairs["brain_dice"] = [r[0] for r in res]
    pairs["nmi"] = [r[1] for r in res]
    pairs["qc_pass"] = pairs.brain_dice >= args.min_brain_dice
    pairs.to_csv(out / "qc.csv", index=False, float_format="%.6g")
    print(pairs.groupby(["comparison", "cohort"], sort=False).agg(
        n=("qc_pass", "size"), qc_pass=("qc_pass", "sum"), brain_dice_min=("brain_dice", "min"),
        brain_dice_median=("brain_dice", "median")).to_string())


if __name__ == "__main__":
    main()

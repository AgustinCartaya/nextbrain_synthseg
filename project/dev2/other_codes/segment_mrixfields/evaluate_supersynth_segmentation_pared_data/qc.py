#!/usr/bin/env python3
"""Registration QC of every pair (the pairs are assumed co-registered; some retrospective ones are not).

Usage:
    python qc.py --out-dir . --jobs 64

For each pair of pairs.csv (written by compute_pairs.py --list-only):
    brain_dice : Dice of the brain masks (SuperSynth brain label > 0, non-brain labels excluded) of A and B
    brain_dice_nextbrain : the same with the FastNextBrain segmentations of the same images
                 (/home/Data/MRIXFIELDS/derivatives/nextbrain, read only). Its 0.5 mm cortical
                 border makes it a sharper registration proxy than the smoother SuperSynth mask: it
                 predicts the SuperSynth per-pair mean Dice of the retrospective pairs better (r = 0.88
                 vs 0.81 for the SuperSynth mask)
    nmi        : normalised mutual information (H(A) + H(B)) / H(A, B) of the two raw images
                 (rawdata, 1 mm subsampling, 64 bins, voxels > 0 in either image). Independent of
                 the segmentations, but its level depends on the contrasts / scanner.
    qc_pass    : brain_dice >= --min-brain-dice (default: the lowest brain_dice of any prospective
                 pair, computed here; the prospective pairs are known to be co-registered)
                 AND brain_dice_nextbrain >= --min-brain-dice-nextbrain (default 0.92, the threshold
                 of the FastNextBrain evaluation, so both evaluations use almost the same pairs)
Output: qc.csv in --out-dir.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from common import BIDS, image_path, load_seg


def qc_pair(r):
    a = load_seg(r["subject"], r["field_a"], r["contrast_a"])[0] > 0     # brain labels only
    b = load_seg(r["subject"], r["field_b"], r["contrast_b"])[0] > 0
    brain_dice = 2.0 * (a & b).sum() / (a.sum() + b.sum())
    nxb = lambda f, c: BIDS / "derivatives/nextbrain" / r["subject"] / f"ses-{f}" / "anat" / c / \
        f"{r['subject']}_ses-{f}_acq-{c}_desc-nextbrain_dseg.nii.gz"
    na = np.asarray(nib.load(nxb(r["field_a"], r["contrast_a"])).dataobj) > 0
    nb = np.asarray(nib.load(nxb(r["field_b"], r["contrast_b"])).dataobj) > 0
    brain_dice_nxb = 2.0 * (na & nb).sum() / (na.sum() + nb.sum())
    A = np.asarray(nib.load(image_path(r["subject"], r["field_a"], r["contrast_a"])).dataobj, np.float32)[::2, ::2, ::2]
    B = np.asarray(nib.load(image_path(r["subject"], r["field_b"], r["contrast_b"])).dataobj, np.float32)[::2, ::2, ::2]
    m = (A > 0) | (B > 0)
    x, y = A[m], B[m]
    x = np.clip(x / np.percentile(x[x > 0], 99.5), 0, 1)
    y = np.clip(y / np.percentile(y[y > 0], 99.5), 0, 1)
    h, _, _ = np.histogram2d(x, y, 64)
    p = h / h.sum()
    H = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    return brain_dice, (H(p.sum(1)) + H(p.sum(0))) / H(p.ravel()), brain_dice_nxb


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--min-brain-dice", type=float, default=None)
    p.add_argument("--min-brain-dice-nextbrain", type=float, default=0.92)
    args = p.parse_args()
    out = Path(args.out_dir)
    pairs = pd.read_csv(out / "pairs.csv")
    with ProcessPoolExecutor(args.jobs) as ex:
        res = list(ex.map(qc_pair, pairs.to_dict("records"), chunksize=2))
    pairs["brain_dice"] = [r[0] for r in res]
    pairs["nmi"] = [r[1] for r in res]
    pairs["brain_dice_nextbrain"] = [r[2] for r in res]
    thr = args.min_brain_dice if args.min_brain_dice is not None else pairs[pairs.cohort == "P"].brain_dice.min()
    print(f"QC threshold (brain-mask Dice) = {thr:.4f}")
    print(f"QC threshold (FastNextBrain brain-mask Dice) = {args.min_brain_dice_nextbrain:.4f}")
    pairs["qc_pass"] = (pairs.brain_dice >= thr) & (pairs.brain_dice_nextbrain >= args.min_brain_dice_nextbrain)
    pairs.to_csv(out / "qc.csv", index=False, float_format="%.6g")
    print(pairs.groupby(["comparison", "cohort"], sort=False).agg(
        n=("qc_pass", "size"), qc_pass=("qc_pass", "sum"), brain_dice_min=("brain_dice", "min"),
        brain_dice_median=("brain_dice", "median")).to_string())


if __name__ == "__main__":
    main()

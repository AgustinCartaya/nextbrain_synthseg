#!/usr/bin/env python3
"""Per-pair, per-structure Dice and volume differences between FastNextBrain segmentations of
the same subject (across contrasts at 3T / 7T, and across fields for each contrast).

Usage:
    python compute_pairs.py --labelset nxb16 --out-dir nxb16 --list-only   # only pairs.csv + counts
    python compute_pairs.py --labelset nxb16 --out-dir nxb16 --jobs 64

Outputs (--out-dir):
    pairs.csv                   the pairs found (comparison, cohort, subject, field/contrast A and B)
    pair_counts.csv             number of pairs per comparison and cohort
    per_pair_structure.csv      one row per pair x structure present in A or B:
                                dice, vol_a_ml, vol_b_ml, vol_diff_ml (B - A), abs_vol_diff_ml,
                                rel_vol_diff_pct = 100 |B - A| / mean(A, B)
    per_pair.csv                one row per pair: mean / median Dice over structures, mean
                                absolute and relative volume difference, number of structures
Structures are the non-background labels present in A or B (a structure present in only one of
the two segmentations gets Dice 0).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from common import LABELSETS, list_pairs, load_seg, pair_metrics, structure_names


def process_subject(args):
    subject, rows, labelset = args
    names = structure_names(labelset)
    labels = sorted(names)
    cache, out = {}, []
    for r in rows:
        for key in [(r["field_a"], r["contrast_a"]), (r["field_b"], r["contrast_b"])]:
            if key not in cache:
                cache[key] = load_seg(subject, *key, labelset)
        (a, vox), (b, _) = cache[(r["field_a"], r["contrast_a"])], cache[(r["field_b"], r["contrast_b"])]
        m = pair_metrics(a, b, vox, labels)
        for k in ["comparison", "type", "cohort", "subject", "field_a", "contrast_a", "field_b", "contrast_b"]:
            m[k] = r[k]
        m["structure"] = m["label"].map(names)
        out.append(m)
    return pd.concat(out, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labelset", required=True, choices=LABELSETS)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--list-only", action="store_true")
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pairs = list_pairs()
    pairs.to_csv(out / "pairs.csv", index=False)
    counts = (pairs.groupby(["comparison", "cohort"], sort=False).size().unstack(fill_value=0)
              .reindex(columns=["P", "R"], fill_value=0))
    counts["total"] = counts.sum(axis=1)
    counts.to_csv(out / "pair_counts.csv")
    print(counts.to_string())
    if args.list_only:
        return

    tasks = [(s, g.to_dict("records"), args.labelset) for s, g in pairs.groupby("subject")]
    with ProcessPoolExecutor(args.jobs) as ex:
        parts = []
        for i, df in enumerate(ex.map(process_subject, tasks), 1):
            parts.append(df)
            if i % 20 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} subjects", flush=True)
    cols = ["comparison", "type", "cohort", "subject", "field_a", "contrast_a", "field_b", "contrast_b",
            "label", "structure", "dice", "vol_a_ml", "vol_b_ml", "vol_diff_ml", "abs_vol_diff_ml",
            "rel_vol_diff_pct"]
    ps = pd.concat(parts, ignore_index=True)[cols]
    order = {c: i for i, c in enumerate(pairs["comparison"].unique())}
    ps = ps.sort_values(["comparison", "subject", "label"], key=lambda s: s.map(order) if s.name == "comparison" else s)
    ps.to_csv(out / "per_pair_structure.csv", index=False, float_format="%.6g")

    keys = ["comparison", "type", "cohort", "subject", "field_a", "contrast_a", "field_b", "contrast_b"]
    pp = ps.groupby(keys, sort=False).agg(
        n_structures=("dice", "size"), mean_dice=("dice", "mean"), median_dice=("dice", "median"),
        min_dice=("dice", "min"), mean_abs_vol_diff_ml=("abs_vol_diff_ml", "mean"),
        mean_rel_vol_diff_pct=("rel_vol_diff_pct", "mean")).reset_index()
    pp.to_csv(out / "per_pair.csv", index=False, float_format="%.6g")
    print(f"wrote {len(ps)} rows to per_pair_structure.csv and {len(pp)} rows to per_pair.csv")


if __name__ == "__main__":
    main()

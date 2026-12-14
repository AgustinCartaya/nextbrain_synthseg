"""Paired comparison of two evaluations of the same test set (same reference, same structures).

Reads the per-case.csv of a REFERENCE evaluation (--ref) and of a CANDIDATE evaluation (--cand),
pairs them per case and structure, and writes (in <out_dir>):

    <prefix>_per-case.csv               case x structure: dice and volume of both, differences
    <prefix>_contrast-field.csv         contrast x field x structure (+ label 0 'mean' = mean over the
                                        structures): mean Dice of each, mean/std of the paired difference
                                        (candidate - reference), % of cases improved, Wilcoxon p
    <prefix>_contrast-field_group.csv   same, split by subject group (P / R, 5th character of the subject)

Columns use the names given with --ref_name / --cand_name (dice_<name>, ...).
An evaluation is given as  <exp>/<variant>  (resolved to
<exp>/evaluation/<test_set>/<gt>/<variant>/results/per-case.csv) or as a path to a per-case.csv.

    python compare.py --gt nextbrain_nxb16 \\
        --ref e001_nxb16_synth-fixed-nxb16_resencM/complete_ens5 --ref_name whole \\
        --cand e001_nxb16_synth-fixed-nxb16_resencM/hemis_fold0 --cand_name hemis \\
        --out_dir ../../experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/_comparisons/hemis_fold0_vs_complete_ens5/results \\
        --prefix compare_nxb16

Before the reorganization (2026-11-26): models/nxb18/evaluation/mrixfields/nextbrain_nxb18/compare_nxb16.py
and models/nxb18/evaluation_emis/mrixfields/nextbrain_nxb18/compare.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import evalcommon as ec

KEYS = ["contrast", "field", "case", "subject", "label", "structure"]


def per_case_csv(spec, test_set, gt):
    p = Path(spec)
    if p.suffix == ".csv":
        return p
    exp, variant = spec.rsplit("/", 1)
    return ec.exp_dir(exp) / "evaluation" / test_set / gt / variant / "results" / "per-case.csv"


def paired(df, keys, a, b):
    """a = reference name, b = candidate name."""
    def agg(g):
        d = g.dice_diff.dropna()
        p = wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else np.nan
        return pd.Series({"n_cases": g.case.nunique(), f"dice_{a}": g[f"dice_{a}"].mean(),
                          f"dice_{b}": g[f"dice_{b}"].mean(), "dice_diff_mean": d.mean(),
                          "dice_diff_std": d.std(), "pct_cases_improved": 100 * (d > 0).mean(),
                          f"abs_rel_vol_err_{a}": g[f"abs_rel_vol_diff_pct_{a}"].median(),
                          f"abs_rel_vol_err_{b}": g[f"abs_rel_vol_diff_pct_{b}"].median(),
                          "wilcoxon_p": p})
    case_keys = list(dict.fromkeys(keys + ["contrast", "field", "case"]))
    mean = (df.groupby(case_keys, as_index=False)
              [[f"dice_{a}", f"dice_{b}", "dice_diff", f"abs_rel_vol_diff_pct_{a}",
                f"abs_rel_vol_diff_pct_{b}"]].mean().assign(label=0, structure="mean"))
    full = pd.concat([df, mean], ignore_index=True)
    out = full.groupby(keys + ["label", "structure"]).apply(agg, include_groups=False).reset_index()
    out["_o"] = out.label.replace(0, 99)
    return out.sort_values(keys + ["_o"]).drop(columns="_o").reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="<exp>/<variant> or per-case.csv")
    p.add_argument("--cand", required=True, help="<exp>/<variant> or per-case.csv")
    p.add_argument("--ref_name", required=True)
    p.add_argument("--cand_name", required=True)
    p.add_argument("--gt", default="nextbrain_nxb16", help="evaluation folder name (<gt_source>_<label_space>)")
    p.add_argument("--test_set", default="mrixfields")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--prefix", default="compare")
    args = p.parse_args()
    a, b = args.ref_name, args.cand_name
    ra, rb = per_case_csv(args.ref, args.test_set, args.gt), per_case_csv(args.cand, args.test_set, args.gt)

    cols = KEYS + ["dice", "vol_pred_ml", "abs_rel_vol_diff_pct"]
    da = pd.read_csv(ra)[cols]
    db = pd.read_csv(rb)[cols]
    df = da.merge(db, on=KEYS, suffixes=(f"_{a}", f"_{b}"))
    print(f"reference {a}: {ra}\ncandidate {b}: {rb}")
    print(f"paired rows: {len(df)} ({df.case.nunique()} cases); {a} only: "
          f"{len(da) - len(df)}, {b} only: {len(db) - len(df)}")
    df["dice_diff"] = df[f"dice_{b}"] - df[f"dice_{a}"]
    df["group"] = df.subject.str[4]
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.prefix}_per-case.csv", index=False)
    s = paired(df, ["contrast", "field"], a, b)
    s.to_csv(out / f"{args.prefix}_contrast-field.csv", index=False)
    paired(df, ["contrast", "field", "group"], a, b).to_csv(out / f"{args.prefix}_contrast-field_group.csv", index=False)
    ec.write_meta(out, comparison=f"{b} vs {a}", reference=ra, candidate=rb)
    print(f"\nmean Dice of the structures, {a} -> {b} (paired difference):")
    for r in s[s.label == 0].itertuples():
        print(f"  {r.contrast:6s} {r.field:4s} n={int(r.n_cases):4d}  {getattr(r, 'dice_' + a):.3f} -> "
              f"{getattr(r, 'dice_' + b):.3f}  ({r.dice_diff_mean:+.3f} +- {r.dice_diff_std:.3f}, "
              f"{r.pct_cases_improved:.0f}% improved, p={r.wilcoxon_p:.1e})")


if __name__ == "__main__":
    main()

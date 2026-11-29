"""nxb18 per-hemisphere (emis, fold 0) vs a reference net on MRIxFields: paired comparison of the
16 nxb16 structures against NextBrain. Same tables as ../../../evaluation/.../compare_nxb16.py.

Reads results/per_case.csv of this folder (evaluate.py on predictions_emis/fold_0/complete_images)
and the per_case.csv of the reference net (read-only):
    --ref nxb18 : models/nxb18/evaluation/mrixfields/nextbrain_nxb18/results/   (whole image, 5 folds)
    --ref nxb16 : fixed_tree_training/models/nxb16/evaluation/mrixfields/nextbrain_nxb16/results/
Writes (results/):
    compare_<ref>_per_case.csv            case x structure: dice and volume of both, differences
    compare_<ref>_contrast_field.csv      contrast x field x structure (+ label 0 'mean' = mean of the 16):
                                          mean Dice of each, paired difference (emis - ref),
                                          % of cases improved, Wilcoxon p
    compare_<ref>_contrast_field_group.csv  same, split by subject group (P / R)

    python compare.py --ref nxb18
    python compare.py --ref nxb16
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
NXB18_ROOT = HERE.parents[2]                    # models/nxb18
DEV2 = HERE.parents[6]                          # dev2
REFS = {
    "nxb18": NXB18_ROOT / "evaluation/mrixfields/nextbrain_nxb18/results/per_case.csv",
    "nxb16": (DEV2 / "models_training/fixed_tree_training/models/nxb16/evaluation/mrixfields/"
              "nextbrain_nxb16/results/per_case.csv"),
}
KEYS = ["contrast", "field", "case", "subject", "label", "structure"]


def paired(df, keys, ref):
    def agg(g):
        d = g.dice_diff.dropna()
        p = wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else np.nan
        return pd.Series({"n_cases": g.case.nunique(), f"dice_{ref}": g[f"dice_{ref}"].mean(),
                          "dice_emis": g.dice_emis.mean(), "dice_diff_mean": d.mean(),
                          "dice_diff_std": d.std(), "pct_cases_improved": 100 * (d > 0).mean(),
                          f"abs_rel_vol_err_{ref}": g[f"abs_rel_vol_diff_pct_{ref}"].median(),
                          "abs_rel_vol_err_emis": g.abs_rel_vol_diff_pct_emis.median(),
                          "wilcoxon_p": p})
    case_keys = list(dict.fromkeys(keys + ["contrast", "field", "case"]))
    mean = (df.groupby(case_keys, as_index=False)
              [[f"dice_{ref}", "dice_emis", "dice_diff", f"abs_rel_vol_diff_pct_{ref}",
                "abs_rel_vol_diff_pct_emis"]].mean().assign(label=0, structure="mean"))
    full = pd.concat([df, mean], ignore_index=True)
    out = full.groupby(keys + ["label", "structure"]).apply(agg, include_groups=False).reset_index()
    out["_o"] = out.label.replace(0, 99)
    return out.sort_values(keys + ["_o"]).drop(columns="_o").reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", choices=sorted(REFS), default="nxb18")
    ref = p.parse_args().ref
    cols = KEYS + ["dice", "vol_pred_ml", "abs_rel_vol_diff_pct"]
    a = pd.read_csv(REFS[ref])[cols]
    b = pd.read_csv(HERE / "results" / "per_case.csv")[cols]
    df = a.merge(b, on=KEYS, suffixes=(f"_{ref}", "_emis"))
    print(f"paired rows: {len(df)} ({df.case.nunique()} cases); {ref} only: "
          f"{len(a) - len(df)}, emis only: {len(b) - len(df)}")
    df["dice_diff"] = df.dice_emis - df[f"dice_{ref}"]
    df["group"] = df.subject.str[4]
    out = HERE / "results"
    df.to_csv(out / f"compare_{ref}_per_case.csv", index=False)
    s = paired(df, ["contrast", "field"], ref)
    s.to_csv(out / f"compare_{ref}_contrast_field.csv", index=False)
    paired(df, ["contrast", "field", "group"], ref).to_csv(out / f"compare_{ref}_contrast_field_group.csv", index=False)
    print(f"\nmean Dice of the 16 structures, {ref} -> emis (paired difference):")
    for r in s[s.label == 0].itertuples():
        print(f"  {r.contrast:6s} {r.field:4s} n={int(r.n_cases):4d}  {getattr(r, 'dice_' + ref):.3f} -> "
              f"{r.dice_emis:.3f}  ({r.dice_diff_mean:+.3f} +- {r.dice_diff_std:.3f}, "
              f"{r.pct_cases_improved:.0f}% improved, p={r.wilcoxon_p:.1e})")


if __name__ == "__main__":
    main()

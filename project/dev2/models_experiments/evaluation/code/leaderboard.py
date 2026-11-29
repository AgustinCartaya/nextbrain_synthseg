"""Leaderboard of every evaluation of a test set: one row per (experiment, variant, contrast, field).

Globs experiments/<family>/<exp>/evaluation/<test_set>/<gt>/<variant>/results/summary_contrast-field.csv
(never re-evaluates) and keeps the 'mean' rows (mean over the structures of that evaluation).
Writes evaluation/<test_set>/<label_space>/leaderboard_<gt>.csv, <label_space> = the space where the
structures are scored (nxb16 for every nextbrain_* evaluation, else the field of <gt> after the first
'_': supersynth_ventricles-csf -> ventricles-csf), plus the same table pooled over fields
(leaderboard_<gt>_by-contrast.csv), and leaderboard.csv / leaderboard_by-contrast.csv = all the
evaluations of that space together (column gt). Columns: family, exp, variant, label_space of the model,
contrast, field, n_cases, dice_mean, dice_std, dice_median, abs_rel_vol_diff_pct_median.

    python leaderboard.py                     # every gt of mrixfields
    python leaderboard.py --test_set mrixfields --gt nextbrain_nxb16
"""
import argparse

import pandas as pd
import yaml

import evalcommon as ec

COLS = ["n_cases", "dice_mean", "dice_std", "dice_median", "abs_rel_vol_diff_pct_median"]


def collect(test_set, gt, table):
    rows = []
    for f in sorted(ec.ME_ROOT.glob(f"experiments/*/*/evaluation/{test_set}/{gt}/*/results/{table}")):
        variant_dir = f.parents[1]                 # <exp>/evaluation/<test_set>/<gt>/<variant>
        exp = variant_dir.parents[3]
        cfg = yaml.safe_load((exp / "config.yaml").read_text()) if (exp / "config.yaml").exists() else {}
        s = pd.read_csv(f)
        s = s[s.structure == "mean"]
        s.insert(0, "label_space", cfg.get("label_space"))
        s.insert(0, "variant", variant_dir.name)
        s.insert(0, "exp", exp.name)
        s.insert(0, "family", exp.parent.name)
        rows.append(s)
    return pd.concat(rows, ignore_index=True) if rows else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test_set", default="mrixfields")
    p.add_argument("--gt", default=None, help="one evaluation folder name (default: all found)")
    args = p.parse_args()
    gts = [args.gt] if args.gt else sorted({d.name for d in ec.ME_ROOT.glob(
        f"experiments/*/*/evaluation/{args.test_set}/*") if d.is_dir()})
    for gt in gts:
        # space where the structures are scored: every NextBrain evaluation scores the 16 nxb16 structures
        space = "nxb16" if gt.startswith("nextbrain_") else (gt.split("_", 1)[1] if "_" in gt else gt)
        out = ec.ME_ROOT / "evaluation" / args.test_set / space
        out.mkdir(parents=True, exist_ok=True)
        for table, suffix, keys in (("summary_contrast-field.csv", "", ["contrast", "field"]),
                                    ("summary_contrast.csv", "_by-contrast", ["contrast"])):
            df = collect(args.test_set, gt, table)
            if df is None:
                continue
            df = df[["family", "exp", "variant", "label_space"] + keys + COLS]
            df = df.sort_values(keys + ["dice_mean"], ascending=[True] * len(keys) + [False])
            df.to_csv(out / f"leaderboard_{gt}{suffix}.csv", index=False)
            print(f"{out / f'leaderboard_{gt}{suffix}.csv'}: {len(df)} rows")
        df = collect(args.test_set, gt, "summary_contrast.csv")
        if df is not None:
            print(df.pivot_table(index=["exp", "variant"], columns="contrast", values="dice_mean").round(3).to_string())
            print()
    combine(args.test_set)


def combine(test_set):
    """leaderboard.csv / leaderboard_by-contrast.csv of each space folder: all its evaluations together."""
    for space in sorted(d for d in (ec.ME_ROOT / "evaluation" / test_set).iterdir() if d.is_dir()):
        for suffix, keys in (("", ["contrast", "field"]), ("_by-contrast", ["contrast"])):
            parts = [pd.read_csv(f).assign(gt=f.name[len("leaderboard_"):-len(f"{suffix}.csv")])
                     for f in sorted(space.glob(f"leaderboard_*{suffix}.csv"))
                     if (suffix or not f.name.endswith("_by-contrast.csv"))]
            if parts:
                df = pd.concat(parts, ignore_index=True)
                df = df[["gt"] + [c for c in df.columns if c != "gt"]]
                df.sort_values(keys + ["dice_mean"], ascending=[True] * len(keys) + [False]).to_csv(
                    space / f"leaderboard{suffix}.csv", index=False)


if __name__ == "__main__":
    main()

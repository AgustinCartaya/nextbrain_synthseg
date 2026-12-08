"""Paired comparison of e004 vs e005 hemis_fold0 on the 230 nxbsimplified structures (MRIxFields 7T, vs NextBrain
native simplified). Leaf script, written 2026-12-08.

Why not evaluation/code/compare.py directly: it pairs rows on (label, structure), and the two evaluations name labels
611 / 846 differently (e004: white_matter_of_hindbrain_611 / _846, e005: white_matter_of_brainstem /
white_matter_of_cerebellum; same values), so those two structures would be dropped. Here rows are paired on the label
value and the e005 names are used; the statistics are compare.py's own `paired` function (imported, unchanged).

Writes in <out_dir>:
    <prefix>_per-case.csv              case x structure: dice / volume of both, dice_diff (cand - ref), region, size group
    <prefix>_contrast-field.csv        compare.py table (label 0 = mean over the structures) + region, size group,
                                       vol_gt_ml (mean NextBrain volume), BH-FDR q of the Wilcoxon p (per contrast)
    <prefix>_contrast-field_group.csv  same, split by subject group (P / R)
    <prefix>_size-group.csv            per contrast x size group: per-case mean Dice over the group's structures of
                                       both (paired: Δ, % cases improved, Wilcoxon p) + per-structure counts
    <prefix>_region.csv                same per contrast x nxb18 region
Size groups as in evaluate_nxbsimplified.py (mean NextBrain volume over the evaluated cases: < 0.064, 0.064-0.64,
> 0.64 mL); region = nxb18 group of the label (libraries/nxb_mappings/mappings/nxbsimplified_to_nxb18.yaml).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ME = next(p for p in HERE.parents if (p / "registry").is_dir())            # models_experiments
sys.path.insert(0, str(ME / "evaluation/code"))
sys.path.insert(0, str(ME.parent / "libraries/nxb_mappings"))
import evalcommon as ec                      # noqa: E402
from compare import paired                   # noqa: E402
from nxb_label_mapping import load_groups    # noqa: E402

KEYS = ["contrast", "field", "case", "subject", "label"]
SIZE_GROUPS = [(0, 0.064, "<0.064mL"), (0.064, 0.64, "0.064-0.64mL"), (0.64, np.inf, ">0.64mL")]
NXB18_YAML = ME.parent / "libraries/nxb_mappings/mappings/nxbsimplified_to_nxb18.yaml"


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = ~np.isnan(p); n = ok.sum()
    if n:
        o = np.argsort(p[ok]); r = p[ok][o] * n / np.arange(1, n + 1)
        q_ok = np.empty(n); q_ok[o] = np.minimum(1, np.minimum.accumulate(r[::-1])[::-1]); q[ok] = q_ok
    return q


def grouped(df, by, a, b):
    """per contrast x <by>: per-case mean over the group's structures, paired"""
    rows = []
    for (c, f, g), q in df.groupby(["contrast", "field", by]):
        m = q.groupby("case")[[f"dice_{a}", f"dice_{b}"]].mean()
        d = (m[f"dice_{b}"] - m[f"dice_{a}"]).dropna()
        s = q.groupby("label").dice_diff.mean()
        rows.append({"contrast": c, "field": f, by: g, "n_structures": q.label.nunique(), "n_cases": len(m),
                     f"dice_{a}": m[f"dice_{a}"].mean(), f"dice_{b}": m[f"dice_{b}"].mean(),
                     "dice_diff_mean": d.mean(), "dice_diff_std": d.std(), "pct_cases_improved": 100 * (d > 0).mean(),
                     "wilcoxon_p": wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else np.nan,
                     "n_structures_better": int((s > 0).sum()), "n_structures_worse": int((s < 0).sum())})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", type=Path, required=True, help="per-case.csv of the reference evaluation")
    p.add_argument("--cand", type=Path, required=True, help="per-case.csv of the candidate evaluation")
    p.add_argument("--ref_name", required=True)
    p.add_argument("--cand_name", required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--prefix", default="compare_nxbsimplified")
    args = p.parse_args()
    a, b = args.ref_name, args.cand_name
    cols = KEYS + ["structure", "dice", "vol_gt_ml", "vol_pred_ml", "abs_rel_vol_diff_pct"]
    da, db = pd.read_csv(args.ref)[cols], pd.read_csv(args.cand)[cols]
    names = da.drop_duplicates("label").set_index("label").structure
    renamed = {l: (db[db.label == l].structure.iloc[0], n) for l, n in names.items()
               if (db[db.label == l].structure != n).any()}
    vgt = da.drop_duplicates(["case", "label"]).set_index(["case", "label"]).vol_gt_ml
    assert np.allclose(vgt, db.drop_duplicates(["case", "label"]).set_index(["case", "label"]).vol_gt_ml.loc[vgt.index]), \
        "the two evaluations do not use the same reference"
    df = da.drop(columns="vol_gt_ml").merge(db.drop(columns=["structure", "vol_gt_ml"]), on=KEYS, suffixes=(f"_{a}", f"_{b}"))
    df = df.merge(da[KEYS + ["vol_gt_ml"]], on=KEYS)
    print(f"reference {a}: {args.ref}\ncandidate {b}: {args.cand}")
    print(f"paired rows: {len(df)} ({df.case.nunique()} cases, {df.label.nunique()} structures); "
          f"{a} only: {len(da) - len(df)}, {b} only: {len(db) - len(df)}")
    print("labels named differently (cand name -> ref name used):", renamed)
    df["dice_diff"] = df[f"dice_{b}"] - df[f"dice_{a}"]
    df["group"] = df.subject.str[4]
    region = {int(l): g for g, labs in load_groups(str(NXB18_YAML)).items() for l in labs}
    mvol = df.groupby("label").vol_gt_ml.mean()
    size = {l: next(n for lo, hi, n in SIZE_GROUPS if lo <= v < hi) for l, v in mvol.items()}
    df["region"] = df.label.map(region); df["size_group"] = df.label.map(size)
    assert df.region.notna().all(), sorted(df[df.region.isna()].label.unique())
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.prefix}_per-case.csv", index=False)

    s = paired(df, ["contrast", "field"], a, b)
    s["region"] = s.label.map(region); s["size_group"] = s.label.map(size); s["vol_gt_ml"] = s.label.map(mvol)
    s["wilcoxon_q_bh"] = np.nan
    for c, idx in s[s.label > 0].groupby("contrast").groups.items():
        s.loc[idx, "wilcoxon_q_bh"] = bh(s.loc[idx, "wilcoxon_p"])
    s.to_csv(out / f"{args.prefix}_contrast-field.csv", index=False)
    paired(df, ["contrast", "field", "group"], a, b).to_csv(out / f"{args.prefix}_contrast-field_group.csv", index=False)
    sg = grouped(df, "size_group", a, b); sg.to_csv(out / f"{args.prefix}_size-group.csv", index=False)
    rg = grouped(df, "region", a, b); rg.to_csv(out / f"{args.prefix}_region.csv", index=False)
    ec.write_meta(out, comparison=f"{b} vs {a}", reference=args.ref, candidate=args.cand, renamed_labels=str(renamed))

    print(f"\nmean Dice of the {df.label.nunique()} structures, {a} -> {b} (paired difference):")
    for r in s[s.label == 0].itertuples():
        print(f"  {r.contrast:6s} {r.field:4s} n={int(r.n_cases):4d}  {getattr(r, 'dice_' + a):.3f} -> "
              f"{getattr(r, 'dice_' + b):.3f}  ({r.dice_diff_mean:+.3f} +- {r.dice_diff_std:.3f}, "
              f"{r.pct_cases_improved:.0f}% improved, p={r.wilcoxon_p:.1e})")
    print("\nby size group:")
    for r in sg.itertuples():
        print(f"  {r.contrast:6s} {r.size_group:13s} n_struct={r.n_structures:3d}  {getattr(r, 'dice_' + a):.3f} -> "
              f"{getattr(r, 'dice_' + b):.3f}  ({r.dice_diff_mean:+.3f}, {r.pct_cases_improved:.0f}% cases, "
              f"structures better / worse {r.n_structures_better} / {r.n_structures_worse})")
    t = s[s.label > 0]
    print("\nstructures with BH q < 0.05 (better / worse for the candidate):")
    for c, q in t.groupby("contrast"):
        sig = q[q.wilcoxon_q_bh < 0.05]
        print(f"  {c:6s} {(sig.dice_diff_mean > 0).sum()} / {(sig.dice_diff_mean < 0).sum()} of {len(q)}")


if __name__ == "__main__":
    main()

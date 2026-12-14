"""Paired comparison of e004 vs e005 fold0 on the 5 NextBrain ex vivo hemispheres (231 nxbsimplified structures vs
the manual labels). Leaf script, written 2026-12-10 from
evaluation/mrixfields/nxbsimplififed/e004_hemis_vs_e005_hemis/compare_nxbsimplified.py (same tables), changed for
5 cases:
- Rows are paired on the label value, as in the MRIxFields script (there the two evaluations named 611 / 846
  differently; here both use the label-space names of nxb-5subj-csf/nxbsimplified/v0, so nothing is renamed).
- With 5 cases a per-structure Wilcoxon over cases is not possible (compare.py's `paired` returns NaN for n <= 5):
  the per-structure Δ is reported as is (mean over the 5 cases + on the held-out case), and the tests are over
  STRUCTURES: Wilcoxon signed-rank of the per-structure mean Δ (all structures / per size group / per region).
- The group column is the fold-0 role instead of the subject prefix: `held-out` (case-1, template 0 = fold 0's
  validation template) vs `train-templates` (case-2 .. case-5, whose label maps were used to train fold 0).

Writes in <out_dir>:
    <prefix>_per-case.csv              case x structure: dice / volume of both, dice_diff = dice_<cand> - dice_<ref>
                                       (here e004 - e005: > 0 means e004 higher), region, size group
    <prefix>_contrast-field.csv        compare.py table (label 0 = mean over the structures) + region, size group,
                                       vol_gt_ml (mean reference volume), dice_diff_held_out_<cand>_minus_<ref>;
                                       dice_diff_mean = mean of dice_<cand> - dice_<ref>, pct_cases_improved = % of
                                       cases with dice_<cand> > dice_<ref> (compare.py's names)
    <prefix>_contrast-field_group.csv  same, split by group (held-out / train-templates)
    <prefix>_size-group.csv            per size group (and per group): per-case mean Dice of both, Δ (cand - ref),
                                       n_cases_<cand>_higher, n_structures_<cand>_higher / n_structures_<ref>_higher
                                       (by the structure's mean Δ), Wilcoxon p over the structures' mean Δ
    <prefix>_region.csv                same per nxb18 region
Size groups as in evaluate_nxbsimplified.py (mean reference volume: < 0.064, 0.064-0.64, > 0.64 mL); region = nxb18
group of the label (libraries/nxb_mappings/mappings/nxbsimplified_to_nxb18.yaml).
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


def wil(x):
    x = pd.Series(x).dropna()
    return wilcoxon(x).pvalue if len(x) > 5 and (x != 0).any() else np.nan


def grouped(df, by, a, b):
    """per <by> (x group): per-case mean over the group's structures + test over the structures' mean Δ"""
    rows = []
    for cases, q0 in (("all", df), ("held-out", df[df.held_out]), ("train-templates", df[~df.held_out])):
        for g, q in q0.groupby(by):
            m = q.groupby("case")[[f"dice_{a}", f"dice_{b}"]].mean()
            d = (m[f"dice_{b}"] - m[f"dice_{a}"]).dropna()
            s = q.groupby("label").dice_diff.mean()
            rows.append({"cases": cases, by: g, "n_structures": q.label.nunique(), "n_cases": len(m),
                         f"dice_{a}": m[f"dice_{a}"].mean(), f"dice_{b}": m[f"dice_{b}"].mean(),
                         f"dice_diff_mean_{b}_minus_{a}": d.mean(), f"n_cases_{b}_higher": int((d > 0).sum()),
                         f"n_structures_{b}_higher": int((s > 0).sum()), f"n_structures_{a}_higher": int((s < 0).sum()),
                         "structure_diff_median": s.median(), "wilcoxon_p_over_structures": wil(s)})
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
    cols = KEYS + ["held_out", "structure", "dice", "vol_gt_ml", "vol_pred_ml", "abs_rel_vol_diff_pct"]
    da, db = pd.read_csv(args.ref)[cols], pd.read_csv(args.cand)[cols]
    names = da.drop_duplicates("label").set_index("label").structure
    renamed = {l: (db[db.label == l].structure.iloc[0], n) for l, n in names.items()
               if (db[db.label == l].structure != n).any()}
    vgt = da.drop_duplicates(["case", "label"]).set_index(["case", "label"]).vol_gt_ml
    assert np.allclose(vgt, db.drop_duplicates(["case", "label"]).set_index(["case", "label"]).vol_gt_ml.loc[vgt.index]), \
        "the two evaluations do not use the same reference"
    df = da.drop(columns=["vol_gt_ml"]).merge(db.drop(columns=["structure", "vol_gt_ml", "held_out"]), on=KEYS,
                                              suffixes=(f"_{a}", f"_{b}"))
    df = df.merge(da[KEYS + ["vol_gt_ml"]], on=KEYS)
    print(f"reference {a}: {args.ref}\ncandidate {b}: {args.cand}")
    print(f"paired rows: {len(df)} ({df.case.nunique()} cases, {df.label.nunique()} structures); "
          f"{a} only: {len(da) - len(df)}, {b} only: {len(db) - len(df)}")
    print("labels named differently (cand name -> ref name used):", renamed)
    df["dice_diff"] = df[f"dice_{b}"] - df[f"dice_{a}"]
    df["group"] = np.where(df.held_out, "held-out", "train-templates")
    region = {int(l): g for g, labs in load_groups(str(NXB18_YAML)).items() for l in labs}
    mvol = df.groupby("label").vol_gt_ml.mean()
    size = {l: next(n for lo, hi, n in SIZE_GROUPS if lo <= v < hi) for l, v in mvol.items()}
    df["region"] = df.label.map(region); df["size_group"] = df.label.map(size)
    assert df.region.notna().all(), sorted(df[df.region.isna()].label.unique())
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.prefix}_per-case.csv", index=False)

    s = paired(df, ["contrast", "field"], a, b)
    s["region"] = s.label.map(region); s["size_group"] = s.label.map(size); s["vol_gt_ml"] = s.label.map(mvol)
    ho = df[df.held_out].groupby("label").dice_diff.mean()
    s[f"dice_diff_held_out_{b}_minus_{a}"] = s.label.map(ho)
    s.loc[s.label == 0, f"dice_diff_held_out_{b}_minus_{a}"] = df[df.held_out].groupby("case").dice_diff.mean().mean()
    s.to_csv(out / f"{args.prefix}_contrast-field.csv", index=False)
    paired(df, ["contrast", "field", "group"], a, b).to_csv(out / f"{args.prefix}_contrast-field_group.csv", index=False)
    sg = grouped(df, "size_group", a, b); sg.to_csv(out / f"{args.prefix}_size-group.csv", index=False)
    rg = grouped(df, "region", a, b); rg.to_csv(out / f"{args.prefix}_region.csv", index=False)
    ec.write_meta(out, comparison=f"{b} vs {a}", reference=args.ref, candidate=args.cand, renamed_labels=str(renamed))

    pc = df.groupby(["case", "held_out"])[[f"dice_{a}", f"dice_{b}", "dice_diff"]].mean()
    print(f"\nmean Dice of the {df.label.nunique()} structures per case, {a} -> {b} (in brackets {b} - {a}):")
    for (c, h), r in pc.iterrows():
        print(f"  {c} {'(held out)' if h else '          '}  {r[f'dice_{a}']:.3f} -> {r[f'dice_{b}']:.3f}  ({r.dice_diff:+.3f})")
    t = s[s.label > 0]
    print(f"  mean over cases: {pc[f'dice_{a}'].mean():.3f} -> {pc[f'dice_{b}'].mean():.3f} ({pc.dice_diff.mean():+.3f}); "
          f"structures with {b} higher / {a} higher: {(t.dice_diff_mean > 0).sum()} / {(t.dice_diff_mean < 0).sum()}, "
          f"Wilcoxon over structures p={wil(t.dice_diff_mean):.1e}")
    print(f"\nby size group (all cases), {a} -> {b}:")
    for r in sg[sg.cases == "all"].itertuples():
        print(f"  {r.size_group:13s} n_struct={r.n_structures:3d}  {getattr(r, 'dice_' + a):.3f} -> "
              f"{getattr(r, 'dice_' + b):.3f}  ({b} - {a} {getattr(r, f'dice_diff_mean_{b}_minus_{a}'):+.3f}, "
              f"{b} higher on {getattr(r, f'n_cases_{b}_higher')}/5 cases, structures {b} higher / {a} higher "
              f"{getattr(r, f'n_structures_{b}_higher')} / {getattr(r, f'n_structures_{a}_higher')}, p={r.wilcoxon_p_over_structures:.1e})")


if __name__ == "__main__":
    main()

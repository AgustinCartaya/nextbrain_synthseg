"""Paired comparison of e004 vs e005 fold0 on synthetic case-0 images of nxb-5subj-csf/nxb18/v0 (232
nxbsimplified-csf structures vs the synthetic GT). Leaf script, written 2026-12-11 from
../../nxbsimplified_synth-tree-nxbsimplififed/e004_hemis_vs_e005_hemis/compare_synthetic.py (same code and tables;
only this docstring changed), for the evaluations `evaluate_synthetic.py` of both experiments in
<exp>/evaluation/synthetic/synth-fixed-nxb18/nextbrain_nxbsimplified/fold0:
- Test images = the data e004 was trained on (nxb18 intensity tree, 19 intensity classes), template 0 = case-1, held
  out by fold 0 in both models. `contrast` = image SET (one: case-0_first-50 = the first 50 case-0 images),
  `field` = generator contrast (T1 / T2 / PD / FLAIR).
- 50 paired images, so compare.py's per-structure Wilcoxon over images works (`wilcoxon_p`, per set and per set x
  generator contrast). Size groups / regions: Wilcoxon over the images' per-case group means
  (`wilcoxon_p_over_cases`) and over the structures' mean Δ (`wilcoxon_p_over_structures`).
- Rows paired on (set, generator contrast, image, raw label value); both evaluations use the same label-space names.

Writes in <out_dir>:
    <prefix>_per-case.csv              image x structure: dice / volume of both, dice_diff = dice_<cand> - dice_<ref>
                                       (here e004 - e005: > 0 means e004 higher), region, size group, set
    <prefix>_set.csv                   compare.py table per set x structure (label 0 = mean over the structures)
                                       + region, size group, vol_gt_ml; dice_diff_mean = mean of dice_<cand> - dice_<ref>,
                                       pct_cases_improved = % of images with dice_<cand> > dice_<ref> (compare.py's names)
    <prefix>_set-field.csv             same per set x generator contrast
    <prefix>_size-group.csv            per set x size group: per-image mean Dice of both, Δ (cand - ref),
                                       n_cases_<cand>_higher, n_structures_<cand>_higher / n_structures_<ref>_higher
                                       (by the structure's mean Δ), Wilcoxon p over images and over structures
    <prefix>_region.csv                same per set x nxb18 region
Size groups as in evaluate_synthetic.py (mean reference volume per set: < 0.064, 0.064-0.64, > 0.64 mL); region =
nxb18 group of the label (libraries/nxb_mappings/mappings/nxbsimplified_to_nxb18.yaml).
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
    """per set x <by>: per-image mean over the group's structures + tests over images and over structures"""
    rows = []
    for (set_, g), q in df.groupby(["contrast", by]):
        m = q.groupby("case")[[f"dice_{a}", f"dice_{b}"]].mean()
        d = (m[f"dice_{b}"] - m[f"dice_{a}"]).dropna()
        s = q.groupby("label").dice_diff.mean()
        rows.append({"set": set_, by: g, "n_structures": q.label.nunique(), "n_cases": len(m),
                     f"dice_{a}": m[f"dice_{a}"].mean(), f"dice_{b}": m[f"dice_{b}"].mean(),
                     f"dice_diff_mean_{b}_minus_{a}": d.mean(), f"n_cases_{b}_higher": int((d > 0).sum()),
                     "wilcoxon_p_over_cases": wil(d),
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
    p.add_argument("--prefix", default="compare_synthetic")
    args = p.parse_args()
    a, b = args.ref_name, args.cand_name
    cols = KEYS + ["structure", "nb_visible_tissues", "resolution_mm", "dice", "vol_gt_ml", "vol_pred_ml",
                   "abs_rel_vol_diff_pct"]
    da, db = pd.read_csv(args.ref)[cols], pd.read_csv(args.cand)[cols]
    names = da.drop_duplicates("label").set_index("label").structure
    renamed = {l: (db[db.label == l].structure.iloc[0], n) for l, n in names.items()
               if (db[db.label == l].structure != n).any()}
    k2 = ["contrast", "case", "label"]
    vgt = da.drop_duplicates(k2).set_index(k2).vol_gt_ml
    assert np.allclose(vgt, db.drop_duplicates(k2).set_index(k2).vol_gt_ml.loc[vgt.index]), \
        "the two evaluations do not use the same reference"
    df = da.drop(columns=["vol_gt_ml"]).merge(
        db.drop(columns=["structure", "vol_gt_ml", "nb_visible_tissues", "resolution_mm"]), on=KEYS,
        suffixes=(f"_{a}", f"_{b}"))
    df = df.merge(da[KEYS + ["vol_gt_ml"]], on=KEYS)
    print(f"reference {a}: {args.ref}\ncandidate {b}: {args.cand}")
    print(f"paired rows: {len(df)} ({df.case.nunique()} images, {df.label.nunique()} structures); "
          f"{a} only: {len(da) - len(df)}, {b} only: {len(db) - len(df)}")
    print("labels named differently (cand name -> ref name used):", renamed)
    df["dice_diff"] = df[f"dice_{b}"] - df[f"dice_{a}"]
    region = {int(l): g for g, labs in load_groups(str(NXB18_YAML)).items() for l in labs}
    df["region"] = df.label.map(region)
    assert df.region.notna().all(), sorted(df[df.region.isna()].label.unique())
    mvol = df.groupby(["contrast", "label"]).vol_gt_ml.mean()
    size = {k: next(n for lo, hi, n in SIZE_GROUPS if lo <= v < hi) for k, v in mvol.items()}
    df["size_group"] = [size[k] for k in zip(df.contrast, df.label)]
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.prefix}_per-case.csv", index=False)

    s = paired(df, ["contrast"], a, b).rename(columns={"contrast": "set"})
    keyed = list(zip(s.set, s.label))
    s["region"] = s.label.map(region)
    s["size_group"] = [size.get(k) for k in keyed]
    s["vol_gt_ml"] = [mvol.get(k, np.nan) for k in keyed]
    s.to_csv(out / f"{args.prefix}_set.csv", index=False)
    paired(df, ["contrast", "field"], a, b).rename(columns={"contrast": "set"}).to_csv(
        out / f"{args.prefix}_set-field.csv", index=False)
    sg = grouped(df, "size_group", a, b); sg.to_csv(out / f"{args.prefix}_size-group.csv", index=False)
    rg = grouped(df, "region", a, b); rg.to_csv(out / f"{args.prefix}_region.csv", index=False)
    ec.write_meta(out, comparison=f"{b} vs {a}", reference=args.ref, candidate=args.cand, renamed_labels=str(renamed))

    for set_, q in df.groupby("contrast"):
        pc = q.groupby("case")[[f"dice_{a}", f"dice_{b}", "dice_diff"]].mean()
        t = s[(s.set == set_) & (s.label > 0)]
        print(f"\n{set_}: {len(pc)} images, mean Dice of the {q.label.nunique()} structures {a} {pc[f'dice_{a}'].mean():.3f}"
              f" -> {b} {pc[f'dice_{b}'].mean():.3f} ({b} - {a} {pc.dice_diff.mean():+.3f}); {b} higher on "
              f"{(pc.dice_diff > 0).sum()}/{len(pc)} images, Wilcoxon over images p={wil(pc.dice_diff):.1e}")
        print(f"  structures with {b} higher / {a} higher: {(t.dice_diff_mean > 0).sum()} / {(t.dice_diff_mean < 0).sum()}"
              f" (p<0.05 over images: {((t.dice_diff_mean > 0) & (t.wilcoxon_p < 0.05)).sum()} / "
              f"{((t.dice_diff_mean < 0) & (t.wilcoxon_p < 0.05)).sum()}), Wilcoxon over structures p={wil(t.dice_diff_mean):.1e}")
        for r in sg[sg.set == set_].itertuples():
            print(f"  {r.size_group:13s} n_struct={r.n_structures:3d}  {getattr(r, 'dice_' + a):.3f} -> "
                  f"{getattr(r, 'dice_' + b):.3f}  ({b} - {a} {getattr(r, f'dice_diff_mean_{b}_minus_{a}'):+.3f}, "
                  f"{b} higher on {getattr(r, f'n_cases_{b}_higher')}/{r.n_cases} images, structures {b} higher / {a} "
                  f"higher {getattr(r, f'n_structures_{b}_higher')} / {getattr(r, f'n_structures_{a}_higher')})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Summary tables from per_pair_structure.csv / per_pair.csv (written by compute_pairs.py).

Usage:
    python summarize.py --out-dir nxb16

Cohorts: P (prospective, sub-P), R (retrospective, sub-R), all (P + R), and R_qc / all_qc = the
same restricted to the pairs that pass the registration QC of qc.py (qc.csv, qc_pass). Some
retrospective images are not co-registered with the other contrasts of their subject, which
lowers Dice for reasons unrelated to FastNextBrain. The 3T vs 7T comparisons only have P
subjects. Per-pair QC values (brain_dice, nmi, qc_pass) are added to per_pair_qc.csv.

Outputs (--out-dir):
    summary_comparison.csv      comparison x cohort: number of pairs, per-pair mean Dice
                                (mean, sd, median, min, max over pairs), mean absolute / relative
                                volume difference, median ICC and Pearson r over structures
    summary_structure.csv       comparison x cohort x structure: Dice (mean, sd, median, min),
                                volume of A and B (mean), signed difference B - A (mean),
                                absolute (ml) and relative (%) difference (mean),
                                ICC(A,1) and Pearson r of the volumes across subjects
    summary_structure_wide.csv  structure x comparison mean Dice and ICC (cohort "all_qc"), plus the
                                mean over comparisons. Rows ranked by mean Dice, or in the fixed
                                anatomical order of common.STRUCTURE_ORDER for the SuperSynth label sets
    summary_tables.md           the same tables in Markdown (pasted into results-summary.md)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import comparisons, icc_a1, pearson, structure_order

COHORTS = ["P", "R", "R_qc", "all", "all_qc"]


def md_table(df, floatfmt=".3f", index=True):
    """Markdown table without the tabulate dependency."""
    df = df.reset_index() if index else df
    fmt = lambda v: "" if (isinstance(v, float) and pd.isna(v)) else (format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v))
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def with_all(df, qc):
    df = df.merge(qc[["comparison", "subject", "brain_dice", "nmi", "qc_pass"]], on=["comparison", "subject"])
    ok = df[df.qc_pass]
    return pd.concat([df, ok[ok.cohort == "R"].assign(cohort="R_qc"), df.assign(cohort="all"),
                      ok.assign(cohort="all_qc")], ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    out = Path(args.out_dir)
    qc = pd.read_csv(out / "qc.csv")
    ps = with_all(pd.read_csv(out / "per_pair_structure.csv"), qc)
    pp = with_all(pd.read_csv(out / "per_pair.csv"), qc)
    pp[pp.cohort.isin(["P", "R"])].to_csv(out / "per_pair_qc.csv", index=False, float_format="%.6g")
    comp_order = [c[0] for c in comparisons()]
    ckey = lambda s: s.map({c: i for i, c in enumerate(comp_order)}) if s.name == "comparison" else (
        s.map({c: i for i, c in enumerate(COHORTS)}) if s.name == "cohort" else s)

    # per structure
    rows = []
    for (comp, coh, lab, name), g in ps.groupby(["comparison", "cohort", "label", "structure"]):
        rows.append(dict(comparison=comp, cohort=coh, label=lab, structure=name, n_pairs=len(g),
                         dice_mean=g.dice.mean(), dice_sd=g.dice.std(), dice_median=g.dice.median(),
                         dice_min=g.dice.min(), vol_a_ml_mean=g.vol_a_ml.mean(), vol_b_ml_mean=g.vol_b_ml.mean(),
                         vol_diff_ml_mean=g.vol_diff_ml.mean(), abs_vol_diff_ml_mean=g.abs_vol_diff_ml.mean(),
                         rel_vol_diff_pct_mean=g.rel_vol_diff_pct.mean(),
                         rel_vol_diff_pct_median=g.rel_vol_diff_pct.median(),
                         icc=icc_a1(g.vol_a_ml, g.vol_b_ml), pearson_r=pearson(g.vol_a_ml, g.vol_b_ml)))
    st = pd.DataFrame(rows)
    order = structure_order(st.structure.unique())    # fixed anatomical order (SuperSynth sets), else None
    if order:
        st["_o"] = st.structure.map({n: i for i, n in enumerate(order)})
        st = st.sort_values(["comparison", "cohort", "_o"], key=ckey).drop(columns="_o")
    else:
        st = st.sort_values(["comparison", "cohort", "label"], key=ckey)
    st.to_csv(out / "summary_structure.csv", index=False, float_format="%.6g")

    # per comparison
    rows = []
    for (comp, coh), g in pp.groupby(["comparison", "cohort"]):
        s = st[(st.comparison == comp) & (st.cohort == coh)]
        rows.append(dict(comparison=comp, type=g.type.iloc[0], cohort=coh, n_pairs=len(g),
                         mean_dice_mean=g.mean_dice.mean(), mean_dice_sd=g.mean_dice.std(),
                         mean_dice_median=g.mean_dice.median(), mean_dice_min=g.mean_dice.min(),
                         mean_dice_max=g.mean_dice.max(), median_brain_dice=g.brain_dice.median(),
                         mean_abs_vol_diff_ml=g.mean_abs_vol_diff_ml.mean(),
                         mean_rel_vol_diff_pct=g.mean_rel_vol_diff_pct.mean(),
                         median_icc_over_structures=s.icc.median(),
                         median_pearson_r_over_structures=s.pearson_r.median()))
    sc = pd.DataFrame(rows).sort_values(["comparison", "cohort"], key=ckey)
    sc.to_csv(out / "summary_comparison.csv", index=False, float_format="%.6g")

    # wide structure x comparison (cohort all_qc: P + QC-passed R)
    a = st[st.cohort == "all_qc"]
    dice_w = a.pivot_table(index=["label", "structure"], columns="comparison", values="dice_mean")[comp_order]
    icc_w = a.pivot_table(index=["label", "structure"], columns="comparison", values="icc")[comp_order]
    rel_w = a.pivot_table(index=["label", "structure"], columns="comparison", values="rel_vol_diff_pct_mean")[comp_order]
    wide = pd.concat({"dice": dice_w, "icc": icc_w, "rel_vol_diff_pct": rel_w}, axis=1)
    wide.columns = [f"{m}|{c}" for m, c in wide.columns]
    wide["dice|mean_over_comparisons"] = dice_w.mean(axis=1)
    wide["dice|min_over_comparisons"] = dice_w.min(axis=1)
    wide["icc|mean_over_comparisons"] = icc_w.mean(axis=1)
    wide["rel_vol_diff_pct|mean_over_comparisons"] = rel_w.mean(axis=1)
    vol = ps[ps.cohort == "all_qc"].groupby(["label", "structure"])[["vol_a_ml", "vol_b_ml"]].mean().mean(axis=1)
    wide["mean_volume_ml"] = vol
    wide = wide.sort_values("dice|mean_over_comparisons", ascending=False)
    if order:   # same row order as the other SuperSynth-label evaluation
        wide = wide.iloc[np.argsort([order.index(s) for s in wide.index.get_level_values("structure")], kind="stable")]
    wide.to_csv(out / "summary_structure_wide.csv", float_format="%.6g")

    # markdown
    f2 = lambda x: "" if pd.isna(x) else f"{x:.3f}"
    md = ["## Pairs per comparison\n"]
    cnt = pd.read_csv(out / "pair_counts.csv", index_col=0).reindex(comp_order)
    cnt["R passing QC"] = qc[qc.cohort == "R"].groupby("comparison").qc_pass.sum().reindex(comp_order).fillna(0).astype(int)
    md.append(md_table(cnt))
    md.append("\n\n## Per comparison (per-pair mean Dice over structures; volumes)\n")
    t = sc.copy()
    t["Dice (mean ± sd)"] = [f"{m:.3f} ± {s:.3f}" if not pd.isna(s) else f"{m:.3f}" for m, s in zip(t.mean_dice_mean, t.mean_dice_sd)]
    t["Dice min"] = t.mean_dice_min.map(f2)
    t["|ΔV| ml"] = t.mean_abs_vol_diff_ml.map(lambda x: f"{x:.3f}")
    t["|ΔV| %"] = t.mean_rel_vol_diff_pct.map(lambda x: f"{x:.1f}")
    t["median ICC"] = t.median_icc_over_structures.map(f2)
    t["median r"] = t.median_pearson_r_over_structures.map(f2)
    md.append(md_table(t[["comparison", "cohort", "n_pairs", "Dice (mean ± sd)", "Dice min", "|ΔV| ml", "|ΔV| %",
                 "median ICC", "median r"]], index=False))
    md.append("\n\n## Per structure: mean Dice per comparison (cohort all_qc: P + QC-passed R)\n")
    d = dice_w.loc[wide.index].copy()
    d["mean"] = wide["dice|mean_over_comparisons"]
    d["vol ml"] = wide["mean_volume_ml"]
    d = d.reset_index().drop(columns="label")
    md.append(md_table(d, index=False))
    md.append("\n\n## Per structure: volume ICC(A,1) per comparison (cohort all_qc: P + QC-passed R)\n")
    i = icc_w.loc[wide.index].copy()
    i["mean"] = wide["icc|mean_over_comparisons"]
    md.append(md_table(i.reset_index().drop(columns="label"), index=False))
    md.append("\n\n## Per structure: mean relative volume difference % per comparison (cohort all_qc: P + QC-passed R)\n")
    r = rel_w.loc[wide.index].copy()
    r["mean"] = wide["rel_vol_diff_pct|mean_over_comparisons"]
    md.append(md_table(r.reset_index().drop(columns="label"), ".1f", index=False))
    (out / "summary_tables.md").write_text("\n".join(md) + "\n")
    print(t[["comparison", "cohort", "n_pairs", "Dice (mean ± sd)", "Dice min", "|ΔV| %", "median ICC"]].to_string(index=False))


if __name__ == "__main__":
    main()

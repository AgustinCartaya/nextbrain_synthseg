"""Rank N evaluations of the same test set against the same reference and structures (paired per case).

Each method is given as  NAME=<exp>/<gt>/<variant>  (resolved to
<exp>/evaluation/<test_set>/<gt>/<variant>/results/per-case.csv) or  NAME=<path to per-case.csv>.
Only the cases and structures present in every method are used. NAME is used in the column names
(dice_<NAME>, ...), so use letters, digits and "_".

Writes (in <out_dir>, prefix <prefix>):
    _per-case.csv          case x structure: dice and abs. relative volume error of every method
    _per-case_mean.csv     case: mean Dice of the structures per method, rank of each method in that case
                           (1 = best, ties averaged), best method of the case
    _contrast-field.csv    contrast x field x structure (label 0 = mean over the structures): mean Dice, 5th
                           percentile of the per-case Dice, median abs. relative volume error, mean rank, % of cases
                           where the method is the best (label 0 only for rank / best)
    _contrast-field_group.csv   same as above for label 0, split by subject group (P / R)
    _pairwise.csv          contrast x field x pair (label 0): mean paired difference (b - a), % of cases b > a,
                           Wilcoxon p and Holm-adjusted p (over the pairs of that contrast x field)
    _friedman.csv          contrast x field: Friedman test over the methods (are they different at all?)
    _ranking.csv           one row per method: mean of the six condition means (equal weight per condition),
                           mean rank over all cases, conditions won, worst condition, 5th percentile, structures won

    python rank.py --out_dir ../mrixfields/nxb16/e003_vs_e001/results --prefix rank_nxb16 \\
        --method e001_complete=e001_nxb16_synth-fixed-nxb16_resencM/nextbrain_nxb16/complete_ens5 \\
        --method e001_hemis=e001_nxb16_synth-fixed-nxb16_resencM/nextbrain_nxb16/hemis_fold0 \\
        --method e003_complete=e003_nxb18_synth-fixed-nxb18_resencM/nextbrain_nxb18/complete_ens5 \\
        --method e003_hemis=e003_nxb18_synth-fixed-nxb18_resencM/nextbrain_nxb18/hemis_fold0
Written 2026-11-27.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

import evalcommon as ec

KEYS = ["contrast", "field", "case", "subject", "label", "structure"]
CF = ["contrast", "field"]


def per_case_csv(spec, test_set):
    p = Path(spec)
    if p.suffix == ".csv":
        return p
    exp, gt, variant = spec.split("/")
    return ec.exp_dir(exp) / "evaluation" / test_set / gt / variant / "results" / "per-case.csv"


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1)
    out = np.empty(m); out[o] = adj
    return out


def stats(g, names):
    row = {"n_cases": g.case.nunique()}
    for n in names:
        row[f"dice_{n}"] = g[f"dice_{n}"].mean()
        row[f"dice_p5_{n}"] = g[f"dice_{n}"].quantile(0.05)
        row[f"abs_rel_vol_err_{n}"] = g[f"abs_rel_vol_diff_pct_{n}"].median()
        if f"rank_{n}" in g:
            row[f"rank_{n}"] = g[f"rank_{n}"].mean()
            row[f"pct_best_{n}"] = 100 * (g.best == n).mean()
    return pd.Series(row)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", action="append", required=True, help="NAME=<exp>/<gt>/<variant> or NAME=<per-case.csv>")
    p.add_argument("--test_set", default="mrixfields")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--prefix", default="rank")
    args = p.parse_args()
    specs = dict(m.split("=", 1) for m in args.method)
    names = list(specs)
    assert len(names) >= 2 and all(n.replace("_", "").isalnum() for n in names), names

    df = None
    for n in names:
        f = per_case_csv(specs[n], args.test_set)
        d = pd.read_csv(f)[KEYS + ["dice", "abs_rel_vol_diff_pct"]].rename(
            columns={"dice": f"dice_{n}", "abs_rel_vol_diff_pct": f"abs_rel_vol_diff_pct_{n}"})
        print(f"{n}: {f} ({d.case.nunique()} cases, {d.label.nunique()} structures)")
        df = d if df is None else df.merge(d, on=KEYS)
    df["group"] = df.subject.str[4]
    print(f"common: {df.case.nunique()} cases, {df.label.nunique()} structures")
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.prefix}_per-case.csv", index=False)

    dcols = [f"dice_{n}" for n in names]
    vcols = [f"abs_rel_vol_diff_pct_{n}" for n in names]
    m = df.groupby(CF + ["case", "subject", "group"], as_index=False)[dcols + vcols].mean()
    r = m[dcols].rank(axis=1, ascending=False)
    for n in names:
        m[f"rank_{n}"] = r[f"dice_{n}"]
    m["best"] = m[dcols].idxmax(axis=1).str[5:]
    m.to_csv(out / f"{args.prefix}_per-case_mean.csv", index=False)

    s16 = df.groupby(CF + ["label", "structure"]).apply(stats, names, include_groups=False).reset_index()
    s0 = m.groupby(CF).apply(stats, names, include_groups=False).reset_index().assign(label=0, structure="mean")
    pd.concat([s16, s0], ignore_index=True).sort_values(CF + ["label"]).to_csv(out / f"{args.prefix}_contrast-field.csv", index=False)
    m.groupby(CF + ["group"]).apply(stats, names, include_groups=False).reset_index().to_csv(
        out / f"{args.prefix}_contrast-field_group.csv", index=False)

    pw, fr = [], []
    for (c, f), g in m.groupby(CF):
        fr.append(dict(contrast=c, field=f, n_cases=len(g), friedman_p=friedmanchisquare(*[g[x] for x in dcols]).pvalue))
        rows = []
        for a, b in itertools.combinations(names, 2):
            d = g[f"dice_{b}"] - g[f"dice_{a}"]
            rows.append(dict(contrast=c, field=f, a=a, b=b, n_cases=len(g), dice_diff_mean=d.mean(), dice_diff_std=d.std(),
                             pct_b_better=100 * (d > 0).mean(), wilcoxon_p=wilcoxon(d).pvalue if (d != 0).any() else 1.0))
        for row, ph in zip(rows, holm([x["wilcoxon_p"] for x in rows])):
            row["p_holm"] = ph
        pw += rows
    pd.DataFrame(pw).to_csv(out / f"{args.prefix}_pairwise.csv", index=False)
    pd.DataFrame(fr).to_csv(out / f"{args.prefix}_friedman.csv", index=False)

    cond = m.groupby(CF)[dcols].mean()
    win16 = s16.set_index(CF + ["label"])[dcols].idxmax(axis=1).str[5:]
    rk = []
    for n in names:
        rk.append(dict(method=n, spec=specs[n], mean_dice_6cond=cond[f"dice_{n}"].mean(),
                       worst_condition_dice=cond[f"dice_{n}"].min(),
                       worst_condition=" ".join(cond[f"dice_{n}"].idxmin()),
                       dice_p5_all_cases=m[f"dice_{n}"].quantile(0.05),
                       mean_rank_all_cases=m[f"rank_{n}"].mean(),
                       pct_cases_best=100 * (m.best == n).mean(),
                       conditions_won=int((cond.idxmax(axis=1) == f"dice_{n}").sum()),
                       structure_conditions_won=int((win16 == n).sum())))
    rk = pd.DataFrame(rk).sort_values("mean_dice_6cond", ascending=False)
    rk.insert(0, "position", range(1, len(rk) + 1))
    rk.to_csv(out / f"{args.prefix}_ranking.csv", index=False)
    ec.write_meta(out, ranking=names, inputs={n: str(per_case_csv(specs[n], args.test_set)) for n in names})
    print("\n" + rk.drop(columns="spec").round(3).to_string(index=False))


if __name__ == "__main__":
    main()

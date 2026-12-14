"""Helpers shared by the evaluation scripts (case matching, metrics, summary tables, paths).

Every evaluation writes the same tables in its results/ folder:
    per-case.csv                    one row per case x structure: dice, volumes (mL), volume errors
    per-case_mean.csv               one row per case: mean over the structures
    summary_contrast-field.csv      per contrast x field x structure (+ "mean" = mean over structures)
    summary_contrast.csv            per contrast x structure (fields pooled)
    summary_field.csv               per field x structure (contrasts pooled)
    summary_overall.csv             per structure (everything pooled)
    missing.csv                     reference cases without a prediction (or vice versa), errors
Summaries give n_cases, mean/std/median of Dice, volumes and volume errors, and the Pearson r
between predicted and reference volumes. Dice is NaN when a structure is absent in both.

Before the reorganization (2026-11-26) this code was copied in every evaluation folder
(models/<net>/evaluation*/mrixfields/<gt>/evaluate.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
ME_ROOT = CODE.parents[1]                        # models_experiments
DEV2 = ME_ROOT.parent

METRICS = ["dice", "vol_gt_ml", "vol_pred_ml", "vol_diff_ml", "abs_vol_diff_ml",
           "rel_vol_diff_pct", "abs_rel_vol_diff_pct"]


# ------------------------------------------------------------------ paths
def exp_dir(exp):
    """experiment id (e001_nxb16_synth-fixed-nxb16_resencM) or folder -> folder (any family)."""
    p = Path(exp)
    if p.is_dir():
        return p.resolve()
    hits = sorted((ME_ROOT / "experiments").glob(f"*/{exp}"))
    if len(hits) != 1:
        sys.exit(f"experiment {exp}: found {hits}")
    return hits[0]


def leaf_paths(exp, test_set, gt, variant):
    """(pred_dir, out_dir) of one evaluation leaf:
    <exp>/predictions/<test_set>/<variant>  and  <exp>/evaluation/<test_set>/<gt>/<variant>/results"""
    e = exp_dir(exp)
    return (e / "predictions" / test_set / variant,
            e / "evaluation" / test_set / gt / variant / "results")


def gt_dir(test_set, source, space):
    """data/real/<test_set>/gt/<source>/<space>"""
    return ME_ROOT / "data" / "real" / test_set / "gt" / source / space


# ------------------------------------------------------------- case matching
def list_dirs(root):
    """{(contrast, field)} of every <root>/<contrast>/<field> folder that holds .nii.gz files."""
    return {(d.parent.name, d.name) for d in Path(root).glob("*/*")
            if d.is_dir() and not d.parent.name.startswith("_") and any(d.glob("*.nii.gz"))}


def parse_list(s):
    return None if s is None else [x.strip() for x in s.split(",") if x.strip()]


def collect_items(pred_dir, gt_dir, contrasts, fields, ref_name="reference"):
    """(items, missing): matched (contrast, field, case, pred, gt) and the unmatched cases.
    prediction <pred_dir>/<contrast>/<field>/<case>.nii.gz, reference <gt_dir>/<c>/<f>/<case>_0000.nii.gz"""
    pred_dir, gt_dir = Path(pred_dir), Path(gt_dir)
    pred_dirs, gt_dirs = list_dirs(pred_dir), list_dirs(gt_dir)
    common = pred_dirs & gt_dirs
    sel = sorted(d for d in common
                 if (contrasts is None or d[0] in contrasts) and (fields is None or d[1] in fields))
    for c in contrasts or []:
        if not any(d[0] == c for d in common):
            print(f"warning: contrast {c} not available in both trees", file=sys.stderr)
    for f in fields or []:
        if not any(d[1] == f for d in common):
            print(f"warning: field {f} not available in both trees", file=sys.stderr)
    if not sel:
        sys.exit(f"nothing to evaluate. predictions: {sorted(pred_dirs)}  {ref_name}: {sorted(gt_dirs)}")
    items, missing = [], []
    for contrast, field in sel:
        preds = {f.name[:-7]: f for f in (pred_dir / contrast / field).glob("*.nii.gz")}
        gts = {f.name[:-12]: f for f in (gt_dir / contrast / field).glob("*_0000.nii.gz")}
        for case in sorted(gts.keys() - preds.keys()):
            missing.append(dict(contrast=contrast, field=field, case=case, missing="prediction"))
        for case in sorted(preds.keys() - gts.keys()):
            missing.append(dict(contrast=contrast, field=field, case=case, missing=ref_name))
        for case in sorted(preds.keys() & gts.keys()):
            items.append((contrast, field, case, preds[case], gts[case]))
        print(f"{contrast}/{field}: {len(preds.keys() & gts.keys())} cases "
              f"({len(gts.keys() - preds.keys())} without prediction, "
              f"{len(preds.keys() - gts.keys())} without {ref_name})")
    if not items:
        sys.exit(f"no case has both a prediction and a {ref_name} segmentation")
    return items, missing


# ------------------------------------------------------------------- metrics
def structure_rows(conf, structures, voxel_ml, base, resampled, before=None, after=None):
    """Dice / volume rows from a confusion matrix (rows reference, cols prediction).
    structures: {label: name}; base: dict(contrast, field, case, subject).
    before(lab) / after(lab) -> dict of extra columns placed after 'label' / before 'gt_resampled'."""
    rows = []
    for lab, name in structures.items():
        tp = conf[lab, lab]
        v_gt, v_pred = conf[lab].sum(), conf[:, lab].sum()
        dice = 2.0 * tp / (v_gt + v_pred) if v_gt + v_pred > 0 else np.nan
        vg, vp = v_gt * voxel_ml, v_pred * voxel_ml
        r = dict(base, label=lab)
        r.update(before(lab) if before else {})
        r.update(structure=name, dice=dice,
                 vol_gt_ml=vg, vol_pred_ml=vp, vol_diff_ml=vp - vg, abs_vol_diff_ml=abs(vp - vg),
                 rel_vol_diff_pct=100.0 * (vp - vg) / vg if vg > 0 else np.nan,
                 abs_rel_vol_diff_pct=100.0 * abs(vp - vg) / vg if vg > 0 else np.nan)
        r.update(after(lab) if after else {})
        r["gt_resampled"] = resampled
        rows.append(r)
    return rows


def summarize(df, keys, metrics=METRICS, group_extra=()):
    """mean/std/median of every metric + Pearson r(vol_pred, vol_gt) per keys x structure,
    plus a 'mean' structure row (per-case mean over the structures, then summarized).
    group_extra: more per-structure columns to group by (e.g. raw_id)."""
    group_extra = list(group_extra)
    case_keys = list(dict.fromkeys(keys + ["contrast", "field", "case"]))
    per_case_mean = (df.groupby(case_keys, as_index=False)[metrics]
                     .mean().assign(label=0, **{c: 0 for c in group_extra}, structure="mean"))
    full = pd.concat([df, per_case_mean], ignore_index=True)
    g = full.groupby(keys + ["label"] + group_extra + ["structure"], sort=True)
    out = g[metrics].agg(["mean", "std", "median"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.insert(0, "n_cases", g["case"].nunique())
    out["vol_pearson_r"] = g[["vol_pred_ml", "vol_gt_ml"]].apply(
        lambda x: x["vol_pred_ml"].corr(x["vol_gt_ml"]) if len(x) > 1 else np.nan)
    out = out.reset_index()
    out["_o"] = out["label"].replace(0, 10 ** 6)          # 'mean' row last inside each group
    return out.sort_values(keys + ["_o"]).drop(columns="_o").reset_index(drop=True)


def write_tables(df, out, missing, errors, n_struct, group_extra=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per-case.csv", index=False)
    (df.groupby(["contrast", "field", "case", "subject"], as_index=False)[METRICS].mean()
       .to_csv(out / "per-case_mean.csv", index=False))
    summarize(df, ["contrast", "field"], group_extra=group_extra).to_csv(out / "summary_contrast-field.csv", index=False)
    summarize(df, ["contrast"], group_extra=group_extra).to_csv(out / "summary_contrast.csv", index=False)
    summarize(df, ["field"], group_extra=group_extra).to_csv(out / "summary_field.csv", index=False)
    summarize(df.assign(all="all"), ["all"], group_extra=group_extra).drop(columns="all").to_csv(
        out / "summary_overall.csv", index=False)
    pd.DataFrame(missing + [dict(contrast="", field="", case=e, missing="error") for e in errors],
                 columns=["contrast", "field", "case", "missing"]).to_csv(out / "missing.csv", index=False)
    s = summarize(df, ["contrast", "field"], group_extra=group_extra)
    s = s[s.structure == "mean"].set_index(["contrast", "field"])
    print(f"\nmean Dice over the {n_struct} structures (mean +- std over cases):")
    for (c, f), r in s.iterrows():
        print(f"  {c:6s} {f:4s} n={r.n_cases:4d}  Dice {r.dice_mean:.3f} +- {r.dice_std:.3f}   "
              f"|vol err| {r.abs_rel_vol_diff_pct_mean:.1f}%")


def run_pool(items, fn, workers, every=20):
    """imap over the cases (ordered), collects (rows, payload, error) results."""
    from multiprocessing import Pool
    results, errors = [], []
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap(fn, items, chunksize=1), 1):
            if res[-1]:
                errors.append(res[-1])
                print("ERROR", res[-1], file=sys.stderr)
            results.append(res)
            if i % every == 0 or i == len(items):
                print(f"  {i}/{len(items)}", flush=True)
    return results, errors


def write_meta(out_dir, **info):
    """results/../meta.json: command, date, inputs (one per run, overwritten)."""
    import datetime
    import getpass
    import os
    import subprocess
    meta = dict(command=" ".join([Path(sys.executable).name] + sys.argv),
                cwd=os.getcwd(), date=datetime.datetime.now().isoformat(timespec="seconds"),
                user=getpass.getuser(), conda_env=os.environ.get("CONDA_DEFAULT_ENV"))
    try:
        meta["git_commit"] = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"],
                                            capture_output=True, text=True).stdout.strip() or None
    except OSError:
        meta["git_commit"] = None
    meta.update({k: str(v) if isinstance(v, Path) else v for k, v in info.items()})
    Path(out_dir).parent.joinpath("meta.json").write_text(json.dumps(meta, indent=2))

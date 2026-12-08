"""Evaluate nxbsimplified-csf predictions against NextBrain on every nxbsimplified structure.

Prediction: raw nxbsimplified-csf values (233 labels incl. background; NextBrain ids + CSF 24 +
ventricles 50), <pred_dir>/<contrast>/<field>/<case>.nii.gz.
Reference: original NextBrain segmentation (data/real/mrixfields/gt/nextbrain/native/.../<case>_0000.nii.gz),
converted to nxbsimplified with nxb_label_mapping.simplify(seg, zooms): the labels of
libraries/nxb_mappings/mappings/labels_to_remove_for_nxbsimplififed.yaml
(labels_to_remove.yaml before 2026-12-02) are removed and filled (cortical parcels -> 3, the others ->
nearest kept region; the 50 -> 0 entry was commented out on 2026-12-03, no effect here: NextBrain has no label 50), i.e. the same simplification that made the training labels. Its labels are
then a subset of nxbsimplified-csf (checked per case: anything else is an error).

Scored: every nxbsimplified-csf label except background, CSF (24) and ventricles (50) = 230
structures (NextBrain has no CSF / ventricles: a predicted 24 / 50 counts as "not that structure";
per case how much of them lies on NextBrain tissue vs background goes to per-case_csf.csv).
Dice is NaN when a structure is absent from both. `label` = raw NextBrain id.

Tables (evalcommon.py) + confusion_<field>.npz (233 x 233 per contrast, rows reference, cols prediction,
order = label-space.json values) + summary_size-group.csv: mean Dice per contrast x field x size group
(structures grouped by their mean reference volume over the evaluated cases: < 0.064 mL, 0.064-0.64 mL,
> 0.64 mL = < 1k, 1k-10k, > 10k voxels at the 0.4 mm of the training data).

Leaf-specific because evaluation/code/evaluate_nextbrain.py only knows nxb16 / nxb18 (and that folder was
read-only for this task); candidate to become a --label_space of it.

    python evaluate_nxbsimplified.py --pred_dir <dir> --out_dir <dir>/results --fields 7T --workers 24   (env nxb)
"""
import argparse
import json
import sys
import warnings
from functools import partial
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to

ME = next(p for p in Path(__file__).resolve().parents if (p / "registry").is_dir())
sys.path.insert(0, str(ME / "evaluation" / "code"))
import evalcommon as ec  # noqa: E402

sys.path.insert(0, str(ec.DEV2 / "libraries" / "nxb_mappings"))   # was new_nextbrain_utils (moved 2026-12-02)
from nxb_label_mapping import is_simplified, simplify  # noqa: E402

SPACE = ME / "data/synthetic/nxb-5subj-csf/nxbsimplified/v0/label-spaces/nxbsimplified-csf.json"
EXTRA = {24: "csf", 50: "vent"}
SIZE_GROUPS = [(0, 0.064, "<0.064mL"), (0.064, 0.64, "0.064-0.64mL"), (0.64, np.inf, ">0.64mL")]


def load_space():
    s = json.loads(SPACE.read_text())
    values, names = s["values"], s["names"]
    lut = np.full(max(values) + 1, -1, np.int64)
    lut[values] = np.arange(len(values))
    return values, names, lut


VALUES, NAMES, LUT = load_space()
N = len(VALUES)
STRUCT_IDX = {i: NAMES[i] for i, v in enumerate(VALUES) if v != 0 and v not in EXTRA}   # index -> name


def to_index(seg, what):
    seg = np.asarray(seg, np.int64)
    if seg.min() < 0 or seg.max() >= len(LUT) or (LUT[seg] < 0).any():
        bad = sorted(set(np.unique(seg).tolist()) - set(VALUES))
        raise ValueError(f"{what}: labels outside nxbsimplified-csf: {bad[:20]}")
    return LUT[seg]


def evaluate_case(item):
    contrast, field, case, pred_path, gt_path = item
    try:
        pred_img = nib.load(pred_path)
        pred = to_index(np.rint(np.asanyarray(pred_img.dataobj)), "prediction")
        gt_img = nib.load(gt_path)
        gt = np.rint(np.asanyarray(gt_img.dataobj)).astype(np.int64)
        if not is_simplified(gt):
            gt = simplify(gt, gt_img.header.get_zooms()[:3])
        gt = to_index(gt, "reference after simplify")
        resampled = False
        if gt.shape != pred.shape or not np.allclose(gt_img.affine, pred_img.affine, atol=1e-3):
            gt = np.asanyarray(resample_from_to(nib.Nifti1Image(gt.astype(np.int16), gt_img.affine), pred_img,
                                                order=0).dataobj).astype(np.int64)
            resampled = True
        voxel_ml = float(np.prod(pred_img.header.get_zooms()[:3])) / 1000.0
        conf = np.bincount(gt.ravel() * N + pred.ravel(), minlength=N * N).reshape(N, N)
        base = dict(contrast=contrast, field=field, case=case, subject=case.split("_")[0])
        rows = ec.structure_rows(conf, STRUCT_IDX, voxel_ml, base, resampled)
        for r in rows:                     # label column = raw NextBrain id (not the index)
            r["label"] = VALUES[r["label"]]
        ext = dict(base)
        for raw, name in EXTRA.items():
            j = VALUES.index(raw)
            ext[f"{name}_pred_ml"] = conf[:, j].sum() * voxel_ml
            ext[f"{name}_on_nb_background_ml"] = conf[0, j] * voxel_ml
            ext[f"{name}_on_nb_tissue_ml"] = conf[1:, j].sum() * voxel_ml
        return rows, ext, conf, None
    except Exception as e:
        return [], None, None, f"{contrast}/{field}/{case}: {type(e).__name__}: {e}"


def size_groups(df):
    """Mean Dice per contrast x field x size group (mean over structures of the per-structure mean Dice)."""
    vol = df.groupby("label")["vol_gt_ml"].mean()
    grp = pd.cut(vol, [g[0] for g in SIZE_GROUPS] + [np.inf], labels=[g[2] for g in SIZE_GROUPS], right=False)
    d = df.assign(size_group=df["label"].map(grp))
    per_struct = d.groupby(["contrast", "field", "size_group", "label"], observed=True)["dice"].mean()
    out = per_struct.groupby(["contrast", "field", "size_group"], observed=True).agg(
        n_structures="size", dice_mean="mean", dice_median="median",
        n_structures_dice_below_0p1=lambda x: int((x < 0.1).sum()),
        n_structures_never_scored=lambda x: int(x.isna().sum()))
    return out.reset_index()


def main():
    warnings.filterwarnings("ignore", "invalid value encountered", RuntimeWarning)
    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred_dir", type=Path, required=True)
    p.add_argument("--gt_dir", type=Path, default=ec.gt_dir("mrixfields", "nextbrain", "native"))
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--contrasts")
    p.add_argument("--fields")
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()

    items, missing = ec.collect_items(a.pred_dir, a.gt_dir, ec.parse_list(a.contrasts), ec.parse_list(a.fields))
    results, errors = ec.run_pool(items, evaluate_case, a.workers)
    rows, ext_rows, conf = [], [], {}
    for (contrast, field, *_), (r, ext, m, err) in zip(items, results):
        rows += r
        if ext:
            ext_rows.append(ext)
        if m is not None:
            conf.setdefault(field, {}).setdefault(contrast, np.zeros((N, N), np.int64))
            conf[field][contrast] += m
    if not rows:
        sys.exit("every case failed")
    df = pd.DataFrame(rows).sort_values(["contrast", "field", "case", "label"]).reset_index(drop=True)
    out = a.out_dir
    ec.write_tables(df, out, missing, errors, len(STRUCT_IDX))
    pd.DataFrame(ext_rows).sort_values(["contrast", "field", "case"]).to_csv(out / "per-case_csf.csv", index=False)
    sg = size_groups(df)
    sg.to_csv(out / "summary_size-group.csv", index=False)
    print("\nmean Dice per size group (mean over structures of the per-structure mean):")
    print(sg.to_string(index=False))
    for field, m in conf.items():
        np.savez(out / f"confusion_{field}.npz", labels=np.array(VALUES), **m)
    ec.write_meta(out, evaluation="nextbrain_nxbsimplified", label_space="nxbsimplified-csf",
                  pred_dir=a.pred_dir, gt_dir=a.gt_dir, gt_conversion="nxb_label_mapping.simplify",
                  n_structures=len(STRUCT_IDX), n_cases=len(items), n_errors=len(errors))
    print(f"\nresults in {out}" + (f"  ({len(errors)} errors, see missing.csv)" if errors else ""))


if __name__ == "__main__":
    main()

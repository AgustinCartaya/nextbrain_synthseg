"""Evaluate nxbsimplified-csf predictions of the 5 NextBrain ex vivo hemispheres against their manual labels.

Written 2026-12-10 from ../../../mrixfields/nextbrain_nxbsimplified/hemis_fold0/evaluate_nxbsimplified.py (same
metrics and tables), changed for this test set:
- Layout is flat: <pred_dir>/<case>.nii.gz and <gt_dir>/<case>.nii.gz (case-1 .. case-5), one "contrast" (`exvivo`)
  and one "field" (`0.2mm`) so that evalcommon's tables keep their columns.
- Reference: data/real/nextbrain_5cases/gt/nextbrain_manual/nxbsimplififed = the NextBrain MANUAL segmentations
  already converted to nxbsimplified (labels removed + filled with libraries/nxb_mappings/nxb_label_filling.py, see
  the TODO.txt there). No simplification here: the labels must already be a subset of nxbsimplified-csf (checked).
  Unlike NextBrain on MRIxFields it has the ventricles (50), so they are scored: 231 structures = every
  nxbsimplified-csf label except background and CSF (24, absent from the reference; how much predicted CSF lies on
  labeled tissue goes to per-case_csf.csv).
- Prediction and reference are on the same 0.2 mm grid as the image (checked; resampled with nearest neighbour
  otherwise, flagged in gt_resampled).
- `held_out` column: the training label maps come from these same 5 subjects (data nxb-5subj-csf; fold k validates
  on template k, splits/5fold-by-template_templates.json: fold 0 = case-1). For fold 0 only case-1 is held out;
  the label maps of case-2 .. case-5 were seen in training (their real images were not).

Tables (evalcommon.py) + confusion.npz (233 x 233, key `exvivo`, rows reference, cols prediction, order =
label-space.json values) + summary_size-group.csv (structures grouped by their mean reference volume over the 5
cases: < 0.064 mL, 0.064-0.64 mL, > 0.64 mL, same mL limits as the MRIxFields evaluation).

    python evaluate_nxbsimplified.py --pred_dir <dir> --gt_dir <dir> --out_dir <dir>/results --workers 5   (env nxb)
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to

ME = next(p for p in Path(__file__).resolve().parents if (p / "registry").is_dir())
sys.path.insert(0, str(ME / "evaluation" / "code"))
import evalcommon as ec  # noqa: E402

SPACE = ME / "data/synthetic/nxb-5subj-csf/nxbsimplified/v0/label-spaces/nxbsimplified-csf.json"
TEMPLATES = ME / "data/synthetic/nxb-5subj-csf/nxbsimplified/v0/splits/5fold-by-template_templates.json"
FOLD = 0
CONTRAST, FIELD = "exvivo", "0.2mm"
EXTRA = {24: "csf"}
SIZE_GROUPS = [(0, 0.064, "<0.064mL"), (0.064, 0.64, "0.064-0.64mL"), (0.64, np.inf, ">0.64mL")]
HELD_OUT = json.loads(TEMPLATES.read_text())[str(FOLD)]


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
    case, pred_path, gt_path = item
    try:
        pred_img = nib.load(pred_path)
        pred = to_index(np.rint(np.asanyarray(pred_img.dataobj)), "prediction")
        gt_img = nib.load(gt_path)
        gt = to_index(np.rint(np.asanyarray(gt_img.dataobj)), "reference")
        resampled = False
        if gt.shape != pred.shape or not np.allclose(gt_img.affine, pred_img.affine, atol=1e-3):
            gt = np.asanyarray(resample_from_to(nib.Nifti1Image(gt.astype(np.int16), gt_img.affine), pred_img,
                                                order=0).dataobj).astype(np.int64)
            resampled = True
        voxel_ml = float(np.prod(pred_img.header.get_zooms()[:3])) / 1000.0
        conf = np.bincount((gt * N + pred).ravel(), minlength=N * N).reshape(N, N)
        del gt, pred
        base = dict(contrast=CONTRAST, field=FIELD, case=case, subject=case, held_out=case == HELD_OUT)
        rows = ec.structure_rows(conf, STRUCT_IDX, voxel_ml, base, resampled)
        for r in rows:                     # label column = raw NextBrain id (not the index)
            r["label"] = VALUES[r["label"]]
        ext = dict(base)
        for raw, name in EXTRA.items():
            j = VALUES.index(raw)
            ext[f"{name}_pred_ml"] = conf[:, j].sum() * voxel_ml
            ext[f"{name}_on_ref_background_ml"] = conf[0, j] * voxel_ml
            ext[f"{name}_on_ref_tissue_ml"] = conf[1:, j].sum() * voxel_ml
        ext["ref_labeled_ml"] = conf[1:].sum() * voxel_ml
        ext["pred_labeled_ml"] = conf[:, 1:].sum() * voxel_ml
        return rows, ext, conf, None
    except Exception as e:
        return [], None, None, f"{case}: {type(e).__name__}: {e}"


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
    p.add_argument("--gt_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()

    preds = {f.name[:-7]: f for f in a.pred_dir.glob("*.nii.gz")}
    gts = {f.name[:-7]: f for f in a.gt_dir.glob("*.nii.gz")}
    missing = ([dict(contrast=CONTRAST, field=FIELD, case=c, missing="prediction") for c in sorted(gts.keys() - preds.keys())]
               + [dict(contrast=CONTRAST, field=FIELD, case=c, missing="reference") for c in sorted(preds.keys() - gts.keys())])
    items = [(c, preds[c], gts[c]) for c in sorted(preds.keys() & gts.keys())]
    print(f"{len(items)} cases ({len(gts.keys() - preds.keys())} without prediction, "
          f"{len(preds.keys() - gts.keys())} without reference); held out by fold {FOLD}: {HELD_OUT}")
    if not items:
        sys.exit("nothing to evaluate")
    results, errors = ec.run_pool(items, evaluate_case, a.workers, every=1)
    rows, ext_rows, conf = [], [], np.zeros((N, N), np.int64)
    for r, ext, m, err in results:
        rows += r
        if ext:
            ext_rows.append(ext)
        if m is not None:
            conf += m
    if not rows:
        sys.exit("every case failed")
    df = pd.DataFrame(rows).sort_values(["contrast", "field", "case", "label"]).reset_index(drop=True)
    out = a.out_dir
    ec.write_tables(df, out, missing, errors, len(STRUCT_IDX))
    pd.DataFrame(ext_rows).sort_values("case").to_csv(out / "per-case_csf.csv", index=False)
    sg = size_groups(df)
    sg.to_csv(out / "summary_size-group.csv", index=False)
    # the same tables restricted to the held-out case / the training-template cases
    for name, sub in (("held-out", df[df.held_out]), ("train-templates", df[~df.held_out])):
        if len(sub):
            s = ec.summarize(sub, ["contrast", "field"]).assign(cases=name)
            s.to_csv(out / f"summary_{name}.csv", index=False)
            m = s[s.label == 0].iloc[0]
            print(f"  {name:16s} n={int(m.n_cases)}  Dice {m.dice_mean:.3f}")
    print("\nmean Dice per size group (mean over structures of the per-structure mean):")
    print(sg.to_string(index=False))
    np.savez(out / "confusion.npz", labels=np.array(VALUES), **{CONTRAST: conf})
    ec.write_meta(out, evaluation="nextbrain_5cases / nextbrain_nxbsimplified", label_space="nxbsimplified-csf",
                  pred_dir=a.pred_dir, gt_dir=a.gt_dir, gt_conversion="none (already nxbsimplified, manual)",
                  n_structures=len(STRUCT_IDX), n_cases=len(items), n_errors=len(errors),
                  held_out_case=HELD_OUT, fold=FOLD)
    print(f"\nresults in {out}" + (f"  ({len(errors)} errors, see missing.csv)" if errors else ""))


if __name__ == "__main__":
    main()

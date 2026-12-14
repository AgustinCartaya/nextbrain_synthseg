"""Evaluate fold-0 predictions of synthetic case-0 images (nxb-5subj-csf/nxb18/v0) against their GT.

Written 2026-12-11 from ../../../synth-tree-nxbsimplified/nextbrain_nxbsimplified/fold0/evaluate_synthetic.py (same
metrics, tables and checks); changed for the data e004 was trained on (nxb18 intensity tree, 19 intensity classes):
- DATA = data/synthetic/nxb-5subj-csf/nxb18/v0 (its label-spaces/nxbsimplified-csf.json has the same values as the
  nxbsimplified/v0 one; two names differ: white_matter_of_hindbrain_611 / _846).
- One CSV per image SET, named <csv_dir>/<set>.csv (columns image_id, nb_visible_tissues, img_path,
  gt_nxbsimplififed_path); set = case-0_first-50 (first 50 images of template 0). The set name goes into the
  `contrast` column of the tables; `field` = the generator contrast of the image (plan.acquisition.contrast).
  Predictions: <pred_dir>/<set>/<image_id>.nii.gz.
- Prediction AND reference are nnU-Net label INDICES of nxbsimplified-csf (nnU-Net validation export / predict output,
  and labels/nxbsimplified-csf of the data). The `label` column of the tables holds the RAW NextBrain value.
- The synthetic GT has CSF (24) and ventricles (50): scored like the others = 232 structures (everything but
  background). No per-case_csf.csv.
- Every case-0 image is generated from template 0 = case-1 = held out by fold 0 (checked from meta/plans).
- Extra per-image columns from meta/plans/<id>.json: nb_visible_tissues (= len(plan.tree.class_names)),
  resolution_mm (plan.tree.resolution_mm, largest acquisition spacing), gen_contrast.

Tables (evalcommon.py) + confusion.npz (233 x 233 per set, rows reference, cols prediction, order = label-space.json
values) + summary_size-group.csv (structures grouped by their mean reference volume per set: < 0.064 mL,
0.064-0.64 mL, > 0.64 mL, the mL limits of the real-data evaluations).

    python evaluate_synthetic.py --pred_dir <exp>/predictions/synthetic/synth-fixed-nxb18/fold0
        --csv_dir e004_.../predictions/synthetic/synth-fixed-nxb18 --sets case-0_first-50
        --out_dir <leaf>/results --workers 16      (env nxb)
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ME = next(p for p in Path(__file__).resolve().parents if (p / "registry").is_dir())
sys.path.insert(0, str(ME / "evaluation" / "code"))
import evalcommon as ec  # noqa: E402

DATA = ME / "data/synthetic/nxb-5subj-csf/nxb18/v0"
SPACE = DATA / "label-spaces/nxbsimplified-csf.json"
TEMPLATES = DATA / "splits/5fold-by-template_templates.json"
FOLD = 0
SIZE_GROUPS = [(0, 0.064, "<0.064mL"), (0.064, 0.64, "0.064-0.64mL"), (0.64, np.inf, ">0.64mL")]

_s = json.loads(SPACE.read_text())
VALUES, NAMES = _s["values"], _s["names"]
N = len(VALUES)
STRUCT_IDX = {i: NAMES[i] for i in range(1, N)}          # index -> name, every label but background


def check_index(seg, what):
    seg = np.asarray(seg, np.int64)
    if seg.min() < 0 or seg.max() >= N:
        raise ValueError(f"{what}: values outside the {N} nxbsimplified-csf indices: {seg.min()}..{seg.max()}")
    return seg


def evaluate_case(item):
    set_, case, pred_path, gt_path, info = item
    try:
        pred_img, gt_img = nib.load(pred_path), nib.load(gt_path)
        if gt_img.shape != pred_img.shape or not np.allclose(gt_img.affine, pred_img.affine, atol=1e-3):
            raise ValueError(f"grid differs: pred {pred_img.shape} vs gt {gt_img.shape}")
        pred = check_index(np.rint(np.asanyarray(pred_img.dataobj)), "prediction")
        gt = check_index(np.rint(np.asanyarray(gt_img.dataobj)), "reference")
        voxel_ml = float(np.prod(pred_img.header.get_zooms()[:3])) / 1000.0
        conf = np.bincount((gt * N + pred).ravel(), minlength=N * N).reshape(N, N)
        del gt, pred
        base = dict(contrast=set_, field=info["gen_contrast"], case=case, subject=case, **info)
        rows = ec.structure_rows(conf, STRUCT_IDX, voxel_ml, base, False)
        for r in rows:                     # label column = raw NextBrain id (not the index)
            r["label"] = VALUES[r["label"]]
        return rows, None, conf, None
    except Exception as e:
        return [], None, None, f"{set_}/{case}: {type(e).__name__}: {e}"


def size_groups(df):
    """Mean Dice per set x size group (mean over structures of the per-structure mean Dice)."""
    out = []
    for set_, d in df.groupby("contrast"):
        vol = d.groupby("label")["vol_gt_ml"].mean()
        grp = pd.cut(vol, [g[0] for g in SIZE_GROUPS] + [np.inf], labels=[g[2] for g in SIZE_GROUPS], right=False)
        per_struct = d.assign(size_group=d["label"].map(grp)).groupby(["size_group", "label"], observed=True)["dice"].mean()
        o = per_struct.groupby("size_group", observed=True).agg(
            n_structures="size", dice_mean="mean", dice_median="median",
            n_structures_dice_below_0p1=lambda x: int((x < 0.1).sum()),
            n_structures_never_scored=lambda x: int(x.isna().sum())).reset_index()
        out.append(o.assign(contrast=set_))
    out = pd.concat(out)
    return out[["contrast"] + [c for c in out.columns if c != "contrast"]]


def main():
    warnings.filterwarnings("ignore", "invalid value encountered", RuntimeWarning)
    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred_dir", type=Path, required=True, help="<pred_dir>/<set>/<image_id>.nii.gz")
    p.add_argument("--csv_dir", type=Path, required=True, help="folder with <set>.csv")
    p.add_argument("--sets", nargs="+", default=["case-0_first-50"])
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()

    held_out = json.loads(TEMPLATES.read_text())[str(FOLD)]
    items, missing = [], []
    for set_ in a.sets:
        csv = pd.read_csv(a.csv_dir / f"{set_}.csv")
        n_ok = 0
        for r in csv.itertuples(index=False):
            plan = json.loads((DATA / "meta/plans" / f"{r.image_id}.json").read_text())["plan"]
            if plan["template"] != FOLD:
                sys.exit(f"{r.image_id}: template {plan['template']}, not held out by fold {FOLD}")
            info = dict(nb_visible_tissues=int(r.nb_visible_tissues), resolution_mm=plan["tree"]["resolution_mm"],
                        gen_contrast=plan["acquisition"]["contrast"])
            assert info["nb_visible_tissues"] == len(plan["tree"]["class_names"]), r.image_id
            pred = a.pred_dir / set_ / f"{r.image_id}.nii.gz"
            gt = Path(r.gt_nxbsimplififed_path)
            assert gt.parent == DATA / "labels/nxbsimplified-csf", gt
            if not pred.exists():
                missing.append(dict(contrast=set_, field="", case=r.image_id, missing="prediction"))
            elif not gt.exists():
                missing.append(dict(contrast=set_, field="", case=r.image_id, missing="reference"))
            else:
                items.append((set_, r.image_id, pred, gt, info)); n_ok += 1
        print(f"{set_}: {n_ok} / {len(csv)} cases with prediction and reference")
    print(f"all images from template {FOLD} = {held_out}, held out by fold {FOLD}")
    if not items:
        sys.exit("nothing to evaluate")
    results, errors = ec.run_pool(items, evaluate_case, a.workers, every=10)
    rows, conf = [], {s: np.zeros((N, N), np.int64) for s in a.sets}
    for (set_, *_), (r, _, m, err) in zip(items, results):
        rows += r
        if m is not None:
            conf[set_] += m
    if not rows:
        sys.exit("every case failed")
    df = pd.DataFrame(rows).sort_values(["contrast", "field", "case", "label"]).reset_index(drop=True)
    out = a.out_dir
    ec.write_tables(df, out, missing, errors, len(STRUCT_IDX))
    # per-case_mean.csv with the per-image generator parameters
    info_cols = ["nb_visible_tissues", "resolution_mm"]
    pcm = pd.read_csv(out / "per-case_mean.csv")
    pcm = pcm.merge(df.groupby("case")[info_cols].first().reset_index(), on="case")
    pcm.to_csv(out / "per-case_mean.csv", index=False)
    sg = size_groups(df)
    sg.to_csv(out / "summary_size-group.csv", index=False)
    print("\nmean Dice per set (mean +- std over images), generator contrasts pooled:")
    s = ec.summarize(df, ["contrast"])
    for _, m in s[s.label == 0].iterrows():
        print(f"  {m.contrast:14s} n={int(m.n_cases):3d}  Dice {m.dice_mean:.3f} +- {m.dice_std:.3f}")
    print("\nmean Dice per size group (mean over structures of the per-structure mean):")
    print(sg.to_string(index=False))
    np.savez(out / "confusion.npz", labels=np.array(VALUES), **{k: v for k, v in conf.items()})
    ec.write_meta(out, evaluation="synthetic / nextbrain_nxbsimplified", label_space="nxbsimplified-csf",
                  pred_dir=a.pred_dir, csv_dir=a.csv_dir, sets=a.sets,
                  gt="data/synthetic/nxb-5subj-csf/nxb18/v0/labels/nxbsimplified-csf (indices)",
                  n_structures=len(STRUCT_IDX), n_cases=len(items), n_errors=len(errors),
                  held_out_case=held_out, fold=FOLD)
    print(f"\nresults in {out}" + (f"  ({len(errors)} errors, see missing.csv)" if errors else ""))


if __name__ == "__main__":
    main()

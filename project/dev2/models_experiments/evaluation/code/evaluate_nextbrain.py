"""Evaluate predictions against the NextBrain segmentations, on the 16 nxb16 structures.

The NextBrain segmentations (hundreds of labels) are mapped to the 16 nxb16 structures with
dev2/libraries/new_nextbrain_utils/nxb_label_mapping.map_segmentation(seg, "nxb16"); every
structure (labels 1..16, background excluded) is compared with Dice and volumes.

Prediction label spaces (--label_space):
    nxb16   labels 0..16 = the 16 structures
    nxb18   the 16 nxb16 structures + ventricles (17) + CSF (18). NextBrain has no ventricle / CSF
            labels (they are background), so a predicted 17/18 counts as "not that structure" and
            the scores are directly comparable with nxb16. Also writes per-case_csf.csv: per case,
            predicted ventricles / CSF (mL) and how much of them lies on NextBrain tissue (1..16)
            vs NextBrain background.

    prediction : <pred_dir>/<contrast>/<field>/<case>.nii.gz        (raw label values)
    reference  : <gt_dir>/<contrast>/<field>/<case>_0000.nii.gz
                 default data/real/mrixfields/gt/nextbrain/nxb16 = NextBrain ALREADY mapped to nxb16
                 (read as is); with --gt_native the reference is the original NextBrain
                 segmentation (data/real/mrixfields/gt/nextbrain/native), mapped on the fly
                 (~8 s and a few GB per case).

Results (<out_dir>, see evalcommon.py for the tables) + confusion_<field>.npz: one
17 x N_pred matrix per contrast (rows NextBrain 0..16, cols prediction labels; voxel counts summed
over the cases), + meta.json next to <out_dir>.

Usage (conda env nxb):
    python evaluate_nextbrain.py --exp e001_nxb16_synth-fixed-nxb16_resencM --variant complete_ens5 --workers 48
    python evaluate_nextbrain.py --exp e003_nxb18_synth-fixed-nxb18_resencM --variant hemis_fold0 --contrasts T1w --fields 7T
    python evaluate_nextbrain.py --label_space nxb18 --pred_dir <dir> --out_dir <dir>   # any folders

Before the reorganization (2026-11-26): models/nxb16/evaluation*/mrixfields/nextbrain_nxb16/evaluate.py
and models/nxb18/evaluation*/mrixfields/nextbrain_nxb18/evaluate.py (copies in each leaf's
meta/code-snapshot/).
"""
import argparse
import sys
import warnings
from functools import partial
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to

import evalcommon as ec

sys.path.insert(0, str(ec.DEV2 / "libraries" / "new_nextbrain_utils"))
from nxb_label_mapping import load_groups, map_segmentation  # noqa: E402

STRUCTURES = {i: name for i, name in enumerate(load_groups("nxb16")) if i > 0}   # 1..16
N_GT = len(STRUCTURES) + 1                                                      # 0..16
# prediction label spaces: number of labels, extra labels (not scored, reported in per-case_csf.csv)
SPACES = {"nxb16": (17, {}), "nxb18": (19, {17: "vent", 18: "csf"})}
GT_NAME = "nextbrain_nxb16"


def load_gt(gt_path, native):
    """NextBrain segmentation mapped to nxb16 (uint8 array) and its image."""
    img = nib.load(gt_path)
    if not native:
        seg = np.asanyarray(img.dataobj)
        assert seg.min() >= 0 and seg.max() < N_GT, f"{gt_path}: labels outside 0..16, use --gt_native"
        return seg.astype(np.uint8), img
    seg = map_segmentation(np.asanyarray(img.dataobj), "nxb16", zooms=img.header.get_zooms()[:3])
    return seg.astype(np.uint8), img


def evaluate_case(item, n_pred, extra, native):
    contrast, field, case, pred_path, gt_path = item
    try:
        pred_img = nib.load(pred_path)
        pred = np.rint(np.asanyarray(pred_img.dataobj)).astype(np.int64)
        gt, gt_img = load_gt(gt_path, native)
        resampled = False
        if gt.shape != pred.shape or not np.allclose(gt_img.affine, pred_img.affine, atol=1e-3):
            # different grids: nearest-neighbour resampling of the reference onto the prediction
            gt = np.asanyarray(resample_from_to(nib.Nifti1Image(gt, gt_img.affine), pred_img,
                                                order=0).dataobj).astype(np.int64)
            resampled = True
        voxel_ml = float(np.prod(pred_img.header.get_zooms()[:3])) / 1000.0
        if pred.min() < 0 or pred.max() >= n_pred or gt.max() >= N_GT:
            raise ValueError(f"labels out of range: pred {pred.min()}..{pred.max()}, gt max {gt.max()}")
        conf = np.bincount(gt.ravel().astype(np.int64) * n_pred + pred.ravel(),
                           minlength=N_GT * n_pred).reshape(N_GT, n_pred)     # rows gt, cols pred
        base = dict(contrast=contrast, field=field, case=case, subject=case.split("_")[0])
        rows = ec.structure_rows(conf, STRUCTURES, voxel_ml, base, resampled)
        ext = None
        if extra:
            ext = dict(base)
            for lab, name in extra.items():
                ext[f"{name}_pred_ml"] = conf[:, lab].sum() * voxel_ml
                ext[f"{name}_on_nb_background_ml"] = conf[0, lab] * voxel_ml
                ext[f"{name}_on_nb_tissue_ml"] = conf[1:, lab].sum() * voxel_ml
        return rows, ext, conf, None
    except Exception as e:  # keep going, report at the end
        return [], None, None, f"{contrast}/{field}/{case}: {type(e).__name__}: {e}"


def main():
    warnings.filterwarnings("ignore", "invalid value encountered", RuntimeWarning)   # Pearson r with constant volumes
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", help="experiment id or folder: sets --pred_dir / --out_dir from --variant")
    p.add_argument("--variant", help="prediction variant, e.g. complete_ens5, hemis_fold0")
    p.add_argument("--test_set", default="mrixfields")
    p.add_argument("--label_space", choices=sorted(SPACES),
                   help="prediction label space (default: label_space of <exp>/config.yaml)")
    p.add_argument("--pred_dir", type=Path)
    p.add_argument("--gt_dir", type=Path, help="default data/real/<test_set>/gt/nextbrain/nxb16 (or native)")
    p.add_argument("--gt_native", action="store_true", help="reference = original NextBrain labels, map them")
    p.add_argument("--out_dir", type=Path)
    p.add_argument("--contrasts", help="comma-separated, e.g. T1w,T2w,FLAIR (default: all available in both)")
    p.add_argument("--fields", help="comma-separated, e.g. 3T,7T (default: all available in both)")
    p.add_argument("--workers", type=int, default=16, help="parallel cases (default 16)")
    args = p.parse_args()

    if args.exp:
        if not args.variant:
            p.error("--exp needs --variant")
        pred, out = ec.leaf_paths(args.exp, args.test_set, GT_NAME, args.variant)
        args.pred_dir = args.pred_dir or pred
        args.out_dir = args.out_dir or out
        if args.label_space is None:
            import yaml
            args.label_space = yaml.safe_load((ec.exp_dir(args.exp) / "config.yaml").read_text())["label_space"]
    if not (args.pred_dir and args.out_dir and args.label_space):
        p.error("give --exp/--variant, or --pred_dir, --out_dir and --label_space")
    if args.gt_dir is None:
        args.gt_dir = ec.gt_dir(args.test_set, "nextbrain", "native" if args.gt_native else "nxb16")
    n_pred, extra = SPACES[args.label_space]

    items, missing = ec.collect_items(args.pred_dir, args.gt_dir, ec.parse_list(args.contrasts),
                                      ec.parse_list(args.fields))
    work = partial(evaluate_case, n_pred=n_pred, extra=extra, native=args.gt_native)
    results, errors = ec.run_pool(items, work, args.workers)
    rows, ext_rows, conf = [], [], {}
    for (contrast, field, *_), (r, ext, m, err) in zip(items, results):
        rows += r
        if ext:
            ext_rows.append(ext)
        if m is not None:
            cf = conf.setdefault(field, {}).setdefault(contrast, np.zeros((N_GT, n_pred), np.int64))
            cf += m
    if not rows:
        sys.exit("every case failed")

    df = pd.DataFrame(rows).sort_values(["contrast", "field", "case", "label"]).reset_index(drop=True)
    if df["gt_resampled"].any():
        print(f"note: {df.loc[df.gt_resampled, 'case'].nunique()} references were resampled to the prediction grid")
    out = args.out_dir
    ec.write_tables(df, out, missing, errors, len(STRUCTURES))
    if ext_rows:
        pd.DataFrame(ext_rows).sort_values(["contrast", "field", "case"]).to_csv(out / "per-case_csf.csv", index=False)
    for field, m in conf.items():
        np.savez(out / f"confusion_{field}.npz", **m)
    ec.write_meta(out, evaluation="nextbrain", label_space=args.label_space, pred_dir=args.pred_dir,
                  gt_dir=args.gt_dir, gt_native=args.gt_native, n_cases=len(items), n_errors=len(errors))
    print(f"\nresults in {out}" + (f"  ({len(errors)} errors, see missing.csv)" if errors else ""))


if __name__ == "__main__":
    main()

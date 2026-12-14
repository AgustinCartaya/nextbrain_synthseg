"""Evaluate predictions against the SuperSynth segmentations (FreeSurfer label ids).

Two protocols (--protocol), i.e. two ways of turning SuperSynth and the prediction into the same
structures:

  nxbsupersynth     predictions of a model with label space nxbsupersynth: 18 structures with the
                    SuperSynth ids of the RIGHT side for both hemispheres (label_space.json of the
                    experiment). SuperSynth is converted to that label set:
                        left id -> right id  (2->41, 3->42, 7->46, 8->47, 10->49, 11->50, 12->51,
                                              13->52, 17->53, 18->54, 26->58, 819->820, 821->822,
                                              843->844, 865->866, 869->870)
                        77 WM-hypointensities -> 41 Cerebral-White-Matter
                        ventricles (4, 5, 14, 15, 43, 44), CSF (24), 28/60 VentralDC,
                        extra-cerebral (9xx) and anything else -> 0 background
                          (the training labels come from NextBrain, where 0 = background + CSF + ventricles)
                    per-case.csv has a raw_id column (SuperSynth id of each structure).
  ventricles-csf    ventricles and CSF of a model with label space nxb18 (NextBrain has none):
                        ventricles: nxb18 17  <->  SuperSynth {4, 5, 14, 15, 43, 44}
                        csf:        nxb18 18  <->  SuperSynth {24}
                    Caveat: SuperSynth CSF (24) is all the extra-cerebral CSF of a whole-head scan,
                    while the training CSF of nxb18 is the rim built by the combined approach; the
                    CSF Dice measures agreement of definitions as much as accuracy. per-case.csv also
                    has pred_on_ss_other_ml / pred_on_ss_background_ml (where the predicted label
                    falls in SuperSynth).

    prediction : <pred_dir>/<contrast>/<field>/<case>.nii.gz        (raw label values)
    reference  : <gt_dir>/<contrast>/<field>/<case>_0000.nii.gz     (default data/real/<test_set>/gt/supersynth/native)

Results: tables of evalcommon.py (+ meta.json next to <out_dir>).

Usage (conda env nxb):
    python evaluate_supersynth.py --protocol nxbsupersynth --exp e002_nxbsupersynth_synth-fixed-nxb16_resencM --variant complete_ens5
    python evaluate_supersynth.py --protocol ventricles-csf --exp e003_nxb18_synth-fixed-nxb18_resencM --variant hemis_fold0 --workers 48

Before the reorganization (2026-11-26): models/nxbsupersynth/evaluation/mrixfields/supersynth_nxbsupersynth/evaluate.py
and models/nxb18/evaluation*/mrixfields/supersynth_ventricles_csf/evaluate.py (copies in each
leaf's meta/code-snapshot/).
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

import evalcommon as ec

GT_NAMES = {"nxbsupersynth": "supersynth_nxbsupersynth", "ventricles-csf": "supersynth_ventricles-csf"}

# ----------------------------------------------------------- nxbsupersynth
LEFT_TO_RIGHT = {2: 41, 3: 42, 7: 46, 8: 47, 10: 49, 11: 50, 12: 51, 13: 52, 17: 53, 18: 54,
                 26: 58, 819: 820, 821: 822, 843: 844, 865: 866, 869: 870, 77: 41}
LUT_SIZE = 4096


class SupersynthLabels:
    """structures 1..N of the nxbsupersynth label space and the raw id -> index LUTs."""

    def __init__(self, label_space_json):
        ls = json.loads(Path(label_space_json).read_text())
        self.values = [v for v in ls["values"] if v != ls["background"]]
        self.structures = {i + 1: n for i, n in enumerate(n for v, n in zip(ls["values"], ls["names"])
                                                           if v != ls["background"])}
        self.raw_id = {i + 1: v for i, v in enumerate(self.values)}
        self.n = len(self.structures)
        self.pred_lut = self._lut(unknown=self.n + 1)            # unexpected predicted values -> "other" bin
        self.gt_lut = self._lut(LEFT_TO_RIGHT, unknown=0)        # classes outside the label set -> background

    def _lut(self, extra=None, unknown=0):
        lut = np.full(LUT_SIZE, unknown, dtype=np.int64)
        lut[0] = 0
        for i, v in self.raw_id.items():
            lut[v] = i
        for src, dst in (extra or {}).items():
            lut[src] = lut[dst]
        return lut


def to_index(data, lut):
    a = np.rint(np.asanyarray(data)).astype(np.int64)
    return lut[np.clip(a, 0, LUT_SIZE - 1)]


def case_nxbsupersynth(item, L):
    contrast, field, case, pred_path, gt_path = item
    try:
        pred_img, gt_img = nib.load(pred_path), nib.load(gt_path)
        pred = to_index(pred_img.dataobj, L.pred_lut)
        gt = to_index(gt_img.dataobj, L.gt_lut)
        resampled = False
        if gt.shape != pred.shape or not np.allclose(gt_img.affine, pred_img.affine, atol=1e-3):
            gt = np.asanyarray(resample_from_to(nib.Nifti1Image(gt.astype(np.int16), gt_img.affine),
                                                pred_img, order=0).dataobj).astype(np.int64)
            resampled = True
        voxel_ml = float(np.prod(pred_img.header.get_zooms()[:3])) / 1000.0
        n = L.n + 1                                              # bins 0..N + "other"
        conf = np.bincount(gt.ravel() * (n + 1) + pred.ravel(),
                           minlength=(n + 1) ** 2).reshape(n + 1, n + 1)   # rows gt, cols pred
        base = dict(contrast=contrast, field=field, case=case, subject=case.split("_")[0])
        rows = ec.structure_rows(conf, L.structures, voxel_ml, base, resampled,
                                 before=lambda lab: dict(raw_id=L.raw_id[lab]))
        return rows, None
    except Exception as e:  # keep going, report at the end
        return [], f"{contrast}/{field}/{case}: {type(e).__name__}: {e}"


# ---------------------------------------------------------- ventricles-csf
VC_STRUCTURES = {1: "ventricles", 2: "csf"}
VC_PRED = {1: [17], 2: [18]}
VC_SS = {1: [4, 5, 14, 15, 43, 44], 2: [24]}


def to_classes(seg, groups):
    out = np.zeros(seg.shape, np.uint8)
    for k, labs in groups.items():
        out[np.isin(seg, labs)] = k
    return out


def case_ventricles_csf(item):
    contrast, field, case, pred_path, gt_path = item
    try:
        pred_img = nib.load(pred_path)
        pred = to_classes(np.rint(np.asanyarray(pred_img.dataobj)).astype(np.int64), VC_PRED)
        gt_img = nib.load(gt_path)
        gt = to_classes(np.rint(np.asanyarray(gt_img.dataobj)).astype(np.int64), VC_SS)
        resampled = False
        if gt.shape != pred.shape or not np.allclose(gt_img.affine, pred_img.affine, atol=1e-3):
            gt = np.asanyarray(resample_from_to(nib.Nifti1Image(gt, gt_img.affine), pred_img,
                                                order=0).dataobj).astype(np.uint8)
            resampled = True
        voxel_ml = float(np.prod(pred_img.header.get_zooms()[:3])) / 1000.0
        conf = np.bincount(gt.ravel().astype(np.int64) * 3 + pred.ravel(), minlength=9).reshape(3, 3)
        base = dict(contrast=contrast, field=field, case=case, subject=case.split("_")[0])
        rows = ec.structure_rows(conf, VC_STRUCTURES, voxel_ml, base, resampled,
                                 after=lambda lab: dict(pred_on_ss_other_ml=conf[3 - lab, lab] * voxel_ml,
                                                        pred_on_ss_background_ml=conf[0, lab] * voxel_ml))
        return rows, None
    except Exception as e:
        return [], f"{contrast}/{field}/{case}: {type(e).__name__}: {e}"


def main():
    warnings.filterwarnings("ignore", "invalid value encountered", RuntimeWarning)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", required=True, choices=sorted(GT_NAMES))
    p.add_argument("--exp", help="experiment id or folder: sets --pred_dir / --out_dir from --variant")
    p.add_argument("--variant", help="prediction variant, e.g. complete_ens5, hemis_fold0")
    p.add_argument("--test_set", default="mrixfields")
    p.add_argument("--label_space_json", type=Path,
                   help="nxbsupersynth: label_space.json of the model (default: from <exp>/train/nnUNet_raw)")
    p.add_argument("--pred_dir", type=Path)
    p.add_argument("--gt_dir", type=Path, help="default data/real/<test_set>/gt/supersynth/native")
    p.add_argument("--out_dir", type=Path)
    p.add_argument("--contrasts", help="comma-separated, e.g. T1w,T2w,FLAIR (default: all available in both)")
    p.add_argument("--fields", help="comma-separated, e.g. 3T,7T (default: all available in both)")
    p.add_argument("--workers", type=int, default=16, help="parallel cases (default 16)")
    args = p.parse_args()

    if args.exp:
        if not args.variant:
            p.error("--exp needs --variant")
        pred, out = ec.leaf_paths(args.exp, args.test_set, GT_NAMES[args.protocol], args.variant)
        args.pred_dir = args.pred_dir or pred
        args.out_dir = args.out_dir or out
        if args.protocol == "nxbsupersynth" and args.label_space_json is None:
            hits = sorted((ec.exp_dir(args.exp) / "train" / "nnUNet_raw").glob("Dataset*/label_space.json"))
            args.label_space_json = hits[0] if len(hits) == 1 else None
    if not (args.pred_dir and args.out_dir):
        p.error("give --exp/--variant, or --pred_dir and --out_dir")
    if args.protocol == "nxbsupersynth" and args.label_space_json is None:
        p.error("--label_space_json needed")
    args.gt_dir = args.gt_dir or ec.gt_dir(args.test_set, "supersynth", "native")

    items, missing = ec.collect_items(args.pred_dir, args.gt_dir, ec.parse_list(args.contrasts),
                                      ec.parse_list(args.fields), ref_name="supersynth")
    if args.protocol == "nxbsupersynth":
        L = SupersynthLabels(args.label_space_json)
        work, structures, group_extra = partial(case_nxbsupersynth, L=L), L.structures, ["raw_id"]
    else:
        work, structures, group_extra = case_ventricles_csf, VC_STRUCTURES, []
    results, errors = ec.run_pool(items, work, args.workers, every=50)
    rows = [r for res in results for r in res[0]]
    if not rows:
        sys.exit("every case failed")
    df = pd.DataFrame(rows).sort_values(["contrast", "field", "case", "label"]).reset_index(drop=True)
    if df["gt_resampled"].any():
        print(f"note: {df.loc[df.gt_resampled, 'case'].nunique()} references were resampled to the prediction grid")
    out = args.out_dir
    ec.write_tables(df, out, missing, errors, len(structures), group_extra=group_extra)
    if args.protocol == "ventricles-csf":
        s = ec.summarize(df, ["contrast", "field"])
        print("\nper structure (Dice mean, median volume difference %, Pearson r of volumes):")
        for r in s[s.label > 0].itertuples():
            print(f"  {r.contrast:6s} {r.field:4s} {r.structure:10s} Dice {r.dice_mean:.3f}  "
                  f"vol diff {r.rel_vol_diff_pct_median:+.0f}%  r {r.vol_pearson_r:.2f}")
    ec.write_meta(out, evaluation=f"supersynth/{args.protocol}", pred_dir=args.pred_dir,
                  gt_dir=args.gt_dir, label_space_json=args.label_space_json,
                  n_cases=len(items), n_errors=len(errors))
    print(f"\nresults in {out}" + (f"  ({len(errors)} errors, see missing.csv)" if errors else ""))


if __name__ == "__main__":
    main()

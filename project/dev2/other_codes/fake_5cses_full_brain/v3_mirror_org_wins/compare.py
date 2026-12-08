#!/usr/bin/env python
"""
compare.py -- quantify what v00 (rotate, clip and mirror) and v01 (mirror, original wins) keep / lose.

    conda run -n nxb python compare.py            (run after run_all.py; v00 outputs must exist)

Metrics, per case and per label
-------------------------------
kept_v00 / kept_v01   fraction of the INPUT voxels of a label that keep that label in the output, at the same
                      world position (input voxel centre -> output voxel by the affines, rounded).
                      = information of the real hemisphere preserved. v01 is 1 by construction.
ratio_v00 / ratio_v01 output voxel count / (2 x input count)   (~1 for a lateral structure; midline
                      structures crossing the plane can be < 1 or > 1)
dice_rr_nn / dice_rr_oh  Dice between the input and the input reflected TWICE across the plane (back to
                      itself) with nearest neighbour (nn) or one-hot trilinear (oh) sampling: how much a
                      sampler degrades a label per reflection (1 = no damage).

outputs  data/outputs/compare/per_label.csv, data/outputs/compare/summary.csv
"""
import json
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

import mirror_left_wins as M
from run_all import HEMI, IN_DIR, OUT_LABELS, OUT_STEPS

HERE = Path(__file__).resolve().parent
V00 = HERE.parent / "v00_rotate_clip_and_mirror/data/outputs/labels"
OUT = HERE / "data/outputs/compare"


def kept_fraction(d, A_in, out, A_out, chunk=20_000_000):
    """Per-label count of input voxels whose label is found at the same world position in `out`."""
    T = np.linalg.inv(A_out) @ A_in              # input index -> output index
    idx = np.flatnonzero(d)
    S = np.array(out.shape)
    good = np.zeros(int(d.max()) + 1, np.int64)
    for i in range(0, len(idx), chunk):
        ii = idx[i:i + chunk]
        u = np.c_[np.unravel_index(ii, d.shape)].astype(np.float64)
        v = np.rint(u @ T[:3, :3].T + T[:3, 3]).astype(np.int64)
        ok = np.all((v >= 0) & (v < S), axis=1)
        lab = d.ravel()[ii]
        same = np.zeros(len(ii), bool)
        same[ok] = out[v[ok, 0], v[ok, 1], v[ok, 2]] == lab[ok]
        good += np.bincount(lab[same], minlength=len(good))
    return good


def double_reflection(d, n, dd, sampler):
    shape, shift = M.output_grid(d, n, dd)
    mir = M.mirrored_copy(d, n, dd, shape, shift, sampler=sampler, side_only=False)
    back = M.mirrored_copy(mir, n, dd - n @ shift, d.shape, -shift, sampler=sampler, side_only=False)
    return back


def dice_per_label(a, b, nlab):
    inter = np.bincount(a[a == b], minlength=nlab)
    return 2 * inter / (np.bincount(a.ravel(), minlength=nlab) + np.bincount(b.ravel(), minlength=nlab))


def do_case(case):
    img = nib.load(IN_DIR / f"case-{case}.nii.gz")
    d = np.asarray(img.dataobj).astype(np.uint16)
    nlab = int(d.max()) + 1
    n_in = np.bincount(d.ravel(), minlength=nlab)

    res = {}
    for tag, path in (("v00", V00 / f"case-{case}.nii.gz"), ("v01", OUT_LABELS / f"case-{case}.nii.gz")):
        oi = nib.load(path)
        o = np.asarray(oi.dataobj).astype(np.uint16)
        res[f"kept_{tag}"] = kept_fraction(d, img.affine, o, oi.affine) / np.maximum(n_in, 1)
        res[f"ratio_{tag}"] = np.bincount(o.ravel(), minlength=nlab)[:nlab] / np.maximum(2 * n_in, 1)
        res[f"n_{tag}"] = np.bincount(o.ravel(), minlength=nlab)[:nlab]
        del o

    info = json.loads((OUT_STEPS / f"case-{case}_plane.json").read_text())
    n, dd = np.array(info["normal"]), info["offset_vox"]
    for tag, s in (("nn", M.nn_sample), ("oh", M.onehot_trilinear_sample)):
        res[f"dice_rr_{tag}"] = dice_per_label(d, double_reflection(d, n, dd, s), nlab)

    labs = np.flatnonzero(n_in[1:]) + 1
    df = pd.DataFrame({"case": case, "label": labs, "n_in": n_in[labs],
                       **{k: v[labs] for k, v in res.items()}})
    print(f"case-{case} done", flush=True)
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    groups = M.load_groups(M.DEFAULT_MAPPING)
    cls = {l: g for g, ls in groups.items() for l in ls}
    with Pool(5) as p:
        df = pd.concat(p.map(do_case, sorted(HEMI)))
    df["class"] = df.label.map(cls).fillna("?")
    df.to_csv(OUT / "per_label.csv", index=False)

    rows = []
    for case, g in df.groupby("case"):
        w = g.n_in / g.n_in.sum()
        rows.append(dict(
            case=case, labels_in=len(g),
            voxels_kept_v00=(g.kept_v00 * w).sum(), voxels_kept_v01=(g.kept_v01 * w).sum(),
            labels_missing_v00=int((g.n_v00 == 0).sum()), labels_missing_v01=int((g.n_v01 == 0).sum()),
            labels_kept_lt90_v00=int((g.kept_v00 < 0.9).sum()), labels_kept_lt90_v01=int((g.kept_v01 < 0.9).sum()),
            labels_kept_lt50_v00=int((g.kept_v00 < 0.5).sum()), labels_kept_lt50_v01=int((g.kept_v01 < 0.5).sum()),
            median_dice_rr_nn=g.dice_rr_nn.median(), median_dice_rr_oh=g.dice_rr_oh.median(),
            labels_dice_rr_lt80_nn=int((g.dice_rr_nn < 0.8).sum()),
            labels_dice_rr_lt80_oh=int((g.dice_rr_oh < 0.8).sum()),
        ))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.T.to_string())


if __name__ == "__main__":
    main()

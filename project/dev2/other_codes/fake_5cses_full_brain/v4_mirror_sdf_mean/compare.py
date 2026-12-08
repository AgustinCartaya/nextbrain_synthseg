#!/usr/bin/env python
"""
compare.py -- v3 (mirror, original wins) vs v4 (mirror, SDF mean in the band). Run after run_all.py.

    conda run -n nxb python compare.py

Per case
--------
kept_lateral / kept_band / kept_beyond   fraction of the input tissue voxels that keep their label at the same
                      world position, split by zone: lateral of the band (s >= B), inside the band, beyond it
                      (s <= -B, replaced by the mirror in v4)
sym_band              left-right symmetry near the midline: fraction of tissue voxels with |s| < B + 2 mm whose
                      label equals the label at the mirrored position (1 = perfectly symmetric)
labels_missing        input labels absent from the output
per-label volumes     data/outputs/compare/per_label.csv (v3, v4 voxel counts)
QC images             data/outputs/compare/qc/case-N.png: coronal slices through the diencephalon + one axial,
                      v3 (top) vs v4 (bottom), +-25 mm around the plane (white dashed line)
"""
import json
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mirror_sdf_mean as M  # noqa: E402
from run_all import HEMI, IN_DIR, OUT_LABELS, OUT_STEPS  # noqa: E402

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "v3_mirror_org_wins/data/outputs/labels"
OUT = HERE / "data/outputs/compare"
RNG_COLORS = np.random.default_rng(3).uniform(0.15, 1, (1024, 3))
RNG_COLORS[0] = 0


def kept_by_zone(d, A_in, out, A_out, s_in, band):
    T = np.linalg.inv(A_out) @ A_in
    idx = np.flatnonzero(d)
    res = {}
    lab = d.ravel()[idx]
    u = np.c_[np.unravel_index(idx, d.shape)].astype(np.float64)
    v = np.rint(u @ T[:3, :3].T + T[:3, 3]).astype(np.int64)
    ok = np.all((v >= 0) & (v < np.array(out.shape)), axis=1)
    same = np.zeros(len(idx), bool)
    same[ok] = out[v[ok, 0], v[ok, 1], v[ok, 2]] == lab[ok]
    s = s_in.ravel()[idx]
    for name, z in (("lateral", s >= band), ("band", np.abs(s) < band), ("beyond", s <= -band)):
        res[f"kept_{name}"] = same[z].mean() if z.any() else np.nan
        res[f"n_{name}_mm3"] = z.sum() * 0.008
    return res


def plane_s(shape, n, dd, shift, vox):
    ax = [np.arange(shape[i]) + shift[i] for i in range(3)]
    return ((ax[0][:, None, None] * n[0] + ax[1][None, :, None] * n[1] + ax[2][None, None, :] * n[2]) - dd
            ).astype(np.float32) * vox


def symmetry(X, n, dd_out, s_out, win):
    R = M.mirrored_copy(X, n, dd_out, X.shape, np.zeros(3), sampler=M.nn_sample)
    z = (np.abs(s_out) < win) & ((X > 0) | (R > 0))
    return (X[z] == R[z]).mean()


def qc_png(vols, names, n, dd_out, shift, dgm_mask, path, vox=0.2):
    """Coronal slices at the diencephalon (centroid -5, 0, +5 mm in y) and one axial, zoomed on the plane."""
    cy, cz = [int(np.mean(np.nonzero(dgm_mask.any(a))[0])) for a in ((0, 2), (0, 1))]
    half = int(25 / vox)
    cols = []
    for dy in (-5, 0, 5):
        y = cy + int(dy / vox)
        xc = int(round(dd_out - n[1] * y - n[2] * cz) / n[0])                   # plane x at (y, cz)
        cols.append((f"coronal y={dy:+d} mm", lambda V, y=y, xc=xc: V[xc - half:xc + half, y, cz - half:cz + half],
                     lambda Z, y=y, xc=xc: (dd_out - n[1] * y - n[2] * (Z + cz - half)) / n[0] - (xc - half)))
    xc = int(round(dd_out - n[1] * cy - n[2] * cz) / n[0])
    cols.append(("axial (diencephalon)", lambda V, xc=xc: V[xc - half:xc + half, cy - half:cy + half, cz],
                 lambda Y, xc=xc: (dd_out - n[1] * (Y + cy - half) - n[2] * cz) / n[0] - (xc - half)))
    fig, axs = plt.subplots(len(vols), len(cols), figsize=(4 * len(cols), 4 * len(vols)))
    for r, (V, nm) in enumerate(zip(vols, names)):
        for c, (title, take, line) in enumerate(cols):
            sl = take(V)
            axs[r, c].imshow(RNG_COLORS[sl % 1024].transpose(1, 0, 2), origin="lower", interpolation="nearest")
            t = np.arange(sl.shape[1])
            axs[r, c].plot(line(t), t, "w--", lw=0.8)
            axs[r, c].set_xlim(0, sl.shape[0])
            axs[r, c].set_title(f"{nm}  {title}", fontsize=9)
            axs[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def do_case(case):
    img = nib.load(IN_DIR / f"case-{case}.nii.gz")
    d = np.asarray(img.dataobj).astype(np.uint16)
    vox = float(img.header.get_zooms()[0])
    info = json.loads((OUT_STEPS / f"case-{case}_plane.json").read_text())
    n, dd, B = np.array(info["normal"]), info["offset_vox"], info["band_mm"]
    nlab = int(d.max()) + 1
    n_in = np.bincount(d.ravel(), minlength=nlab)
    s_in = plane_s(d.shape, n, dd, np.zeros(3), vox)

    g = M.load_groups(M.DEFAULT_MAPPING)
    row, vols, per = dict(case=case), [], {}
    for tag, path in (("v3", V3 / f"case-{case}.nii.gz"), ("v4", OUT_LABELS / f"case-{case}.nii.gz")):
        oi = nib.load(path)
        X = np.asarray(oi.dataobj).astype(np.uint16)
        shift = np.rint((np.linalg.inv(img.affine) @ oi.affine)[:3, 3])          # output index -> input index
        dd_out = dd - n @ shift
        s_out = plane_s(X.shape, n, dd, shift, vox)
        for k, v in kept_by_zone(d, img.affine, X, oi.affine, s_in, B).items():
            row[f"{k}_{tag}" if k.startswith("kept") else k] = v
        row[f"sym_band_{tag}"] = symmetry(X, n, dd_out, s_out, B + 2)
        cnt = np.bincount(X.ravel(), minlength=nlab)[:nlab]
        row[f"labels_missing_{tag}"] = int(((n_in > 0) & (cnt == 0))[1:].sum())
        per[f"n_{tag}"] = cnt
        vols.append(X)
        del s_out
    assert vols[0].shape == vols[1].shape, "v3 and v4 grids differ"
    dgm = np.isin(vols[1], g["Deep Gray Matter"])
    OUT.joinpath("qc").mkdir(parents=True, exist_ok=True)
    qc_png(vols, ["v3", "v4"], n, dd_out, shift, dgm, OUT / "qc" / f"case-{case}.png", vox)

    labs = np.flatnonzero(n_in[1:]) + 1
    df = pd.DataFrame({"case": case, "label": labs, "n_in": n_in[labs], **{k: v[labs] for k, v in per.items()}})
    print(f"case-{case} done", flush=True)
    return row, df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    groups = M.load_groups(M.DEFAULT_MAPPING)
    cls = {l: k for k, ls in groups.items() for l in ls}
    with Pool(5) as p:
        res = p.map(do_case, sorted(HEMI))
    s = pd.DataFrame([r for r, _ in res])
    df = pd.concat([x for _, x in res])
    df["class"] = df.label.map(cls).fillna("?")
    df["change_v4_vs_v3"] = (df.n_v4 - df.n_v3) / df.n_v3.clip(lower=1)
    df.to_csv(OUT / "per_label.csv", index=False)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.set_index("case").T.round(4).to_string())
    print("\nlabel volume change v4 vs v3 by class (median, 10%, 90%):")
    print(df.groupby("class").change_v4_vs_v3.describe(percentiles=[.1, .5, .9])[["10%", "50%", "90%"]]
          .round(4).to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
v0_mirror_and_fill.py — fake whole brain from one NextBrain hemisphere label map.

See PIPELINE.txt (same folder) for the description of every step.

    conda run -n nxb python v0_mirror_and_fill.py                 # all cases
    conda run -n nxb python v0_mirror_and_fill.py --cases 1 4     # some cases
    conda run -n nxb python v0_mirror_and_fill.py --no-steps      # only final labels
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
DEV2 = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
IN_DIR = os.path.join(DEV2, "atlas_subjects", "data", "outputs", "restored_adria", "recon_holes_0.2mm_improved")
MAPPING = os.path.join(DEV2, "atlas_subjects", "data", "inputs", "mapping_seg7.yaml")
LUT = os.path.join(DEV2, "..", "nextbrain_atlas_files", "3dAtlas", "lut.freeview.txt")
OUT_STEPS = os.path.join(HERE, "data", "outputs", "steps")
OUT_LABELS = os.path.join(HERE, "data", "outputs", "labels")

sys.path.insert(0, os.path.join(DEV2, "libraries", "new_nextbrain_utils"))
from nxb_label_mapping import load_groups  # noqa: E402

RIGHT_CASES = (1, 2, 3)          # the others are left hemispheres
RANSAC_THR_MM = 1.0              # plane inlier threshold
RANSAC_ITERS = 2000
SEAM_MM = 3.0                    # slab half-width around the plane where gaps can be filled
CLOSING_MM = 3.0                 # closing radius of the brain mask (step 5)
# the 3rd ventricle is not labelled in the inputs (background). Seam gaps whose nearest tissue is
# Deep Gray Matter (thalamus / hypothalamus = walls of the 3rd ventricle) are filled with CSF.
# 50 is the only CSF id known by the downstream mappings (nxb6, nxb16, seg7); 162 = third_ventricle in the LUT
THIRD_VENTRICLE_LABEL = 50


def log(case, msg):
    print(f"[{time.strftime('%H:%M:%S')}] case-{case}: {msg}", flush=True)


def label_classes():
    g = load_groups(MAPPING)
    ctx = np.array(sorted(set(g["Gray Matter"]) | set(g["Cerebellum Gray Matter"])))
    dgm = np.array(sorted(g["Deep Gray Matter"]))
    return ctx, dgm


def save(arr, affine, path, dtype=None):
    img = nib.Nifti1Image(arr if dtype is None else arr.astype(dtype), affine)
    img.set_qform(affine, 1)
    img.set_sform(affine, 1)
    nib.save(img, path)


# =============================================================================
# step 2: midsagittal (cut) plane
# =============================================================================
def fit_plane(d, ctx, thr_vox, iters, seed=0):
    """Fit x = a*y + b*z + c on the non-cortical medial-surface points (medial side at low x)."""
    m = d > 0
    any_ = m.any(0)
    xm = m.argmax(0)
    ys, zs = np.nonzero(any_)
    xs = xm[ys, zs]
    cut = ~np.isin(d[xs, ys, zs], ctx)
    P = np.c_[ys[cut], zs[cut], np.ones(cut.sum())].astype(float)
    X = xs[cut].astype(float)

    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        i = rng.choice(len(X), 3, replace=False)
        try:
            co = np.linalg.solve(P[i], X[i])
        except np.linalg.LinAlgError:
            continue
        n = (np.abs(P @ co - X) < thr_vox).sum()
        if n > best_n:
            best, best_n = co, n
    co = best
    for _ in range(5):
        inl = np.abs(P @ co - X) < thr_vox
        co = np.linalg.lstsq(P[inl], X[inl], rcond=None)[0]
    inl = np.abs(P @ co - X) < thr_vox
    pts = dict(cut=(xs[cut], ys[cut], zs[cut]), inl=(xs[cut][inl], ys[cut][inl], zs[cut][inl]))
    return co, pts, int(cut.sum()), int(inl.sum())


def plane_overlay(shape, co, pts, d):
    ov = np.zeros(shape, np.uint8)
    any_ = (d > 0).any(0)
    yy, zz = np.nonzero(any_)
    xp = np.rint(co[0] * yy + co[1] * zz + co[2]).astype(int)
    ok = (xp >= 0) & (xp < shape[0])
    ov[xp[ok], yy[ok], zz[ok]] = 3
    ov[pts["cut"]] = 1
    ov[pts["inl"]] = 2
    return ov


# =============================================================================
# step 3: plane-aligned frame
# =============================================================================
def plane_frame(co):
    """Rotation M (columns = new axes in voxel space) with first axis = plane normal (pointing lateral)."""
    a, b, c = co
    n = np.array([1.0, -a, -b])
    n /= np.linalg.norm(n)
    ey = np.array([0.0, 1.0, 0.0])
    e2 = ey - ey.dot(n) * n
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(n, e2)
    M = np.c_[n, e2, e3]
    p0 = np.array([c, 0.0, 0.0])
    return M, p0


def align_hemisphere(d, co, margin=3):
    M, p0 = plane_frame(co)
    m = d > 0
    lo = np.array([np.nonzero(m.any((1, 2)))[0][[0, -1]],
                   np.nonzero(m.any((0, 2)))[0][[0, -1]],
                   np.nonzero(m.any((0, 1)))[0][[0, -1]]])
    corners = np.array([[lo[0, i], lo[1, j], lo[2, k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    q = (corners - p0) @ M                       # rows: q = M^T (u - p0)
    qmax = np.ceil(q.max(0)) + margin
    qmin = np.floor(q.min(0)) - margin
    W = int(qmax[0])                               # only q_x > 0 (ipsilateral side) is kept
    shape = (W, int(qmax[1] - qmin[1]) + 1, int(qmax[2] - qmin[2]) + 1)
    s = np.array([0.5, qmin[1], qmin[2]])          # index i -> q = i + s ; plane at q_x = 0 between voxels
    offset = p0 + M @ s
    H = ndi.affine_transform(d, M, offset=offset, output_shape=shape, order=0,
                             mode="constant", cval=0, output=d.dtype)
    T = np.eye(4)
    T[:3, :3] = M
    T[:3, 3] = offset
    # clipped tissue = tissue on the contralateral side of the plane
    a, b, c = co
    nrm = np.sqrt(1 + a * a + b * b)
    yy = np.arange(d.shape[1])[None, :, None]
    zz = np.arange(d.shape[2])[None, None, :]
    clipped = 0
    for x0 in range(0, d.shape[0], 64):
        xx = np.arange(x0, min(x0 + 64, d.shape[0]))[:, None, None]
        clipped += int((m[x0:x0 + 64] & ((xx - a * yy - b * zz - c) / nrm < 0)).sum())
    return H, T, clipped, int(m.sum())


# =============================================================================
# steps 5-6: closing + seam fill
# =============================================================================
def seam_fill(full, W, ctx, dgm, seam_vox, close_vox):
    """Fill background gaps on the seam with the nearest NON-cortical label (deep GM walls -> 3rd ventricle CSF).
    Returns (filled labels, closed mask) in a crop around the seam."""
    L = int(seam_vox + close_vox + 2)
    L = min(L, W)
    pad = int(close_vox) + 2
    C = np.pad(full[W - L:W + L], ((0, 0), (pad, pad), (pad, pad)))
    mask = C > 0
    dil = ndi.distance_transform_edt(~mask) <= close_vox
    closed = (ndi.distance_transform_edt(dil) > close_vox) | mask
    qx = np.arange(2 * L) - L + 0.5
    slab = (np.abs(qx) <= seam_vox)[:, None, None]
    cand = closed & ~mask & slab
    _, inds = ndi.distance_transform_edt(~mask, return_indices=True)
    lbl = np.zeros_like(C)
    lbl[cand] = C[inds[0][cand], inds[1][cand], inds[2][cand]]
    del inds
    lbl[cand & np.isin(lbl, ctx)] = 0
    lbl[cand & np.isin(lbl, dgm)] = THIRD_VENTRICLE_LABEL
    # exact symmetry: keep the ipsilateral half and mirror it
    lbl[:L] = lbl[L:][::-1]
    closed[:L] = closed[L:][::-1]
    sl = (slice(None), slice(pad, -pad), slice(pad, -pad))
    return lbl[sl], closed[sl], L


# =============================================================================
# QC
# =============================================================================
def lut_colors():
    col = np.zeros((65536, 3), np.uint8)
    for line in open(LUT):
        p = line.split()
        if len(p) >= 5 and p[0].isdigit():
            col[int(p[0])] = np.clip([int(p[2]), int(p[3]), int(p[4])], 0, 255)
    return col


def qc_png(lab, seam, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = lut_colors()
    cx, cy, cz = [s // 2 for s in lab.shape]
    nz = np.nonzero(lab.any((0, 1)))[0]
    cz = (nz[0] + nz[-1]) // 2
    ny = np.nonzero(lab.any((0, 2)))[0]
    cy = (ny[0] + ny[-1]) // 2
    views = [("axial", lab[:, :, cz].T, seam[:, :, cz].T),
             ("coronal", lab[:, cy, :].T, seam[:, cy, :].T),
             ("axial +10mm", lab[:, :, min(cz + 50, lab.shape[2] - 1)].T, seam[:, :, min(cz + 50, lab.shape[2] - 1)].T),
             ("coronal -15mm", lab[:, max(cy - 75, 0), :].T, seam[:, max(cy - 75, 0), :].T)]
    fig, ax = plt.subplots(1, 4, figsize=(24, 7))
    for a, (name, im, sm) in zip(ax, views):
        rgb = col[im]
        rgb[sm == 1] = [255, 0, 255]          # seam filled with tissue: magenta
        rgb[sm == 2] = [0, 255, 255]          # seam filled with CSF (3rd ventricle): cyan
        a.imshow(rgb, origin="lower")
        a.set_title(name)
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# =============================================================================
# main
# =============================================================================
def run_case(case, save_steps=True):
    t0 = time.time()
    ctx, dgm = label_classes()
    img = nib.load(os.path.join(IN_DIR, f"case-{case}.nii.gz"))
    d = np.asarray(img.dataobj).astype(np.uint16)
    A = img.affine.copy()
    vox = float(np.mean(img.header.get_zooms()[:3]))
    right = case in RIGHT_CASES

    # step 0: medial side at low x for every case
    if not right:
        d = np.ascontiguousarray(d[::-1])
        F = np.eye(4)
        F[0, 0] = -1
        F[0, 3] = d.shape[0] - 1
        A = A @ F
    stp = lambda name: os.path.join(OUT_STEPS, f"case-{case}_{name}.nii.gz")  # noqa: E731

    # step 1
    if save_steps:
        save((d > 0), A, stp("01_hemi_mask"), np.uint8)
    log(case, f"loaded {d.shape}, {'right' if right else 'left'} hemisphere")

    # step 2
    co, pts, n_cut, n_inl = fit_plane(d, ctx, RANSAC_THR_MM / vox, RANSAC_ITERS)
    tilt = float(np.degrees(np.arctan(np.hypot(co[0], co[1]))))
    log(case, f"plane x = {co[0]:.4f}*y + {co[1]:.4f}*z + {co[2]:.2f}  tilt {tilt:.2f} deg, "
              f"inliers {n_inl}/{n_cut} ({n_inl / n_cut:.0%})")
    if save_steps:
        save(plane_overlay(d.shape, co, pts, d), A, stp("02_plane"), np.uint8)

    # step 3
    H, T, clipped, n_tissue = align_hemisphere(d, co)
    del d
    A_H = A @ T
    W = H.shape[0]
    log(case, f"aligned hemisphere {H.shape}, clipped {clipped} voxels ({100 * clipped / n_tissue:.3f} %)")
    if save_steps:
        save(H, A_H, stp("03_hemi_aligned"))

    # step 4
    full = np.concatenate([H[::-1], H], axis=0)
    del H
    Tf = np.eye(4)
    Tf[0, 3] = -W
    A_full = A_H @ Tf
    if save_steps:
        save(full, A_full, stp("04_mirrored"))
    log(case, f"mirrored {full.shape}")

    # steps 5-6
    lbl, closed, L = seam_fill(full, W, ctx, dgm, SEAM_MM / vox, CLOSING_MM / vox)
    n_v3 = int((lbl == THIRD_VENTRICLE_LABEL).sum())
    sl = slice(W - L, W + L)
    if save_steps:
        cm = (full > 0).astype(np.uint8)
        cm[sl] |= closed.astype(np.uint8)
        save(cm, A_full, stp("05_closed_mask"))
        del cm
        seam = np.zeros_like(full)
        seam[sl] = lbl
        save(seam, A_full, stp("06_seam_fill"))
    n_fill = int((lbl > 0).sum())
    full[sl][lbl > 0] = lbl[lbl > 0]
    log(case, f"seam fill: {n_fill} voxels ({n_fill * vox ** 3:.1f} mm3)")

    # step 7
    out = nib.as_closest_canonical(nib.Nifti1Image(full, A_full))
    out.set_data_dtype(np.uint16)
    nib.save(out, os.path.join(OUT_LABELS, f"case-{case}.nii.gz"))
    if save_steps:
        os.makedirs(os.path.join(OUT_STEPS, "qc"), exist_ok=True)
        seam_full = np.zeros(full.shape, np.uint8)
        seam_full[sl] = np.where(lbl == THIRD_VENTRICLE_LABEL, 2, (lbl > 0).astype(np.uint8))
        seam_c = np.asarray(nib.as_closest_canonical(nib.Nifti1Image(seam_full, A_full)).dataobj)
        qc_png(np.asarray(out.dataobj), seam_c, os.path.join(OUT_STEPS, "qc", f"case-{case}.png"),
               f"case-{case}  tilt {tilt:.1f} deg  clipped {100 * clipped / n_tissue:.2f}%  "
               f"seam fill {n_fill * vox ** 3:.0f} mm3 (tissue magenta, CSF cyan)")

    stats = dict(case=case, hemisphere="right" if right else "left",
                 plane_working_voxel_space=dict(a=co[0], b=co[1], c=co[2],
                                                note="x = a*y + b*z + c, x flipped for left hemispheres"),
                 tilt_deg=tilt, ransac_points=n_cut, ransac_inliers=n_inl,
                 tissue_voxels=n_tissue, clipped_voxels=clipped, clipped_pct=100 * clipped / n_tissue,
                 seam_filled_voxels=n_fill, seam_filled_mm3=n_fill * vox ** 3,
                 seam_filled_as_csf_mm3=n_v3 * vox ** 3,
                 aligned_hemi_shape=[W, *full.shape[1:]], full_shape=list(out.shape),
                 full_axcodes="".join(nib.aff2axcodes(out.affine)),
                 time_s=time.time() - t0)
    with open(os.path.join(OUT_STEPS, f"case-{case}_plane.json"), "w") as f:
        json.dump(stats, f, indent=2, default=float)
    log(case, f"done in {time.time() - t0:.0f} s -> labels/case-{case}.nii.gz")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--no-steps", action="store_true", help="do not save intermediate steps")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(OUT_STEPS, exist_ok=True)
    os.makedirs(OUT_LABELS, exist_ok=True)
    with Pool(min(args.workers, len(args.cases))) as p:
        res = p.starmap(run_case, [(c, not args.no_steps) for c in args.cases])
    for r in res:
        print(f"case-{r['case']}: tilt {r['tilt_deg']:.2f} deg, clipped {r['clipped_pct']:.2f} %, "
              f"seam fill {r['seam_filled_mm3']:.1f} mm3, shape {r['full_shape']}")


if __name__ == "__main__":
    main()

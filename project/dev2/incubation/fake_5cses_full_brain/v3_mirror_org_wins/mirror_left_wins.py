#!/usr/bin/env python
"""
mirror_left_wins.py -- fake whole brain from ONE hemisphere label map (NextBrain labels), v01.

Differences with v00 (rotate, clip and mirror):
  * the ORIGINAL hemisphere is never resampled nor clipped: it is copied voxel by voxel on a padded grid
    with the same voxel axes (same orientation, same voxel size). No label of the input can be lost.
  * the fitted midsagittal plane is only used as a MIRROR: the contralateral hemisphere is the reflection
    of the original across it.
  * the reflection is resampled with a ONE-HOT trilinear interpolation (= argmax of the linearly
    interpolated one-hot channels, background included), not nearest neighbour.
  * merge rule ("original wins"): on the lateral side of the plane only the original exists; on the
    contralateral side the original is kept where it has tissue (midline structures that cross the plane)
    and the mirrored copy fills the background.

Command line
------------
    conda run -n nxb python mirror_left_wins.py --i case-1.nii.gz --o case-1_full.nii.gz --hemi right
    conda run -n nxb python mirror_left_wins.py --i case-4.nii.gz --o case-4_full.nii.gz --hemi left --steps out/steps

Library
-------
    from mirror_left_wins import run
    run("case-1.nii.gz", "case-1_full.nii.gz", hemi="right", steps_dir="out/steps")

Input
-----
Integer label map (0 = background), ISOTROPIC voxels with orthogonal axes, voxel x axis going left -> right
(RAS-like, as the NextBrain cases). --hemi says which hemisphere it is.

Pipeline
--------
step 1  cut plane        as v00: for every (y, z) column the first tissue voxel from the medial side; the
                         non-cortical ones are the knife cut; x = a*y + b*z + c fitted with RANSAC + LSQ.
                         Expressed as n.u = d in input voxel coordinates (n unit normal, pointing lateral).
step 2  output grid      input grid padded so that the reflected tissue fits (same axes, integer shift).
step 3  reflection       every output voxel v (in input coords u) samples the input at R(u) = u - 2(n.u - d)n,
                         with a one-hot trilinear vote: the 8 neighbours vote for their label with their
                         trilinear weight, the label with the largest summed weight wins (background
                         included).                                 -> <name>_03_mirrored_copy (steps)
step 4  merge            original wins (see above), saved as uint16 with the padded input affine.

Every output overlays the input in world space (A_out = A_in @ shift).
Known limitations: assumes a symmetric brain; seam gaps where the cut surface is lateral to the plane are
not filled; on an oblique cut the midline is slightly asymmetric (the overhanging original tissue is real).
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
DEV2 = HERE.parents[2]                                  # .../project/dev2
sys.path.insert(0, str(DEV2 / "libraries/nxb_mappings"))
from nxb_label_mapping import load_groups  # noqa: E402

DEFAULT_MAPPING = DEV2 / "gt_labels_5_cases/src/mapping_seg7.yaml"
RANSAC_THR_MM = 1.0
RANSAC_ITERS = 2000
CHUNK = 2_000_000              # output voxels per chunk of the reflection


def label_classes(mapping=DEFAULT_MAPPING):
    """Cortical labels (GM + cerebellar GM): exposed on an intact medial surface, so NOT a cut."""
    g = load_groups(mapping)
    return np.array(sorted(set(g["Gray Matter"]) | set(g["Cerebellum Gray Matter"])))


def save(arr, affine, path):
    img = nib.Nifti1Image(arr, affine)
    img.set_qform(affine, 1)
    img.set_sform(affine, 1)
    img.set_data_dtype(arr.dtype)
    nib.save(img, path)


# =============================================================================
# step 1: cut plane (same estimator as v00)
# =============================================================================
def fit_plane_medial_low_x(d, ctx, thr_vox, iters, seed=0):
    """x = a*y + b*z + c on the non-cortical first-tissue voxels; medial side must be at low x."""
    m = d > 0
    xs_first = m.argmax(0)
    ys, zs = np.nonzero(m.any(0))
    xs = xs_first[ys, zs]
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
    return co, int(inl.sum()), len(X)


def fit_plane(d, hemi, ctx, thr_vox, iters):
    """Plane n.u = dd in voxel coords of d, n unit normal pointing to the LATERAL side."""
    if hemi == "right":                     # RAS: right hemisphere has its medial side at low x
        (a, b, c), n_in, n_pts = fit_plane_medial_low_x(d, ctx, thr_vox, iters)
        n = np.array([1.0, -a, -b])         # x - a y - b z = c ; lateral = +x
        dd = c
    else:                                   # left: flip x for the fit, then map back x = S-1-x'
        (a, b, c), n_in, n_pts = fit_plane_medial_low_x(d[::-1], ctx, thr_vox, iters)
        S1 = d.shape[0] - 1                 # S1 - x - a y - b z = c  ->  -x - a y - b z = c - S1
        n = np.array([-1.0, -a, -b])        # lateral = -x
        dd = c - S1
    k = np.linalg.norm(n)
    return n / k, dd / k, dict(inliers=n_in, cut_points=n_pts)


def reflect(u, n, dd):
    """Reflection of points u (..., 3) across n.u = dd."""
    return u - 2.0 * (u @ n - dd)[..., None] * n


# =============================================================================
# step 3: one-hot trilinear reflection
# =============================================================================
def onehot_trilinear_sample(d, coords):
    """Label at fractional coords (N, 3): argmax of the trilinearly interpolated one-hot channels.

    The 8 neighbours each carry a weight; a label's score is the sum of the weights of the neighbours
    with that label. Outside the volume = background.
    """
    f = np.floor(coords)
    t = coords - f
    f = f.astype(np.int64)
    S = np.array(d.shape)
    L = np.empty((len(coords), 8), d.dtype)
    W = np.empty((len(coords), 8), np.float32)
    k = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                idx = f + (dx, dy, dz)
                ok = np.all((idx >= 0) & (idx < S), axis=1)
                lab = np.zeros(len(coords), d.dtype)
                lab[ok] = d[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
                L[:, k] = lab
                W[:, k] = ((t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1])
                           * (t[:, 2] if dz else 1 - t[:, 2]))
                k += 1
    score = np.zeros_like(W)
    for j in range(8):                         # score_k = sum_j W_j [L_j == L_k]
        score += W[:, j:j + 1] * (L == L[:, j:j + 1])
    return L[np.arange(len(L)), score.argmax(1)]


def nn_sample(d, coords):
    """Nearest-neighbour version (only used for the comparison)."""
    idx = np.rint(coords).astype(np.int64)
    S = np.array(d.shape)
    ok = np.all((idx >= 0) & (idx < S), axis=1)
    out = np.zeros(len(coords), d.dtype)
    out[ok] = d[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
    return out


def mirrored_copy(d, n, dd, shape, shift, sampler=onehot_trilinear_sample, side_only=True, workers=None):
    """Reflection of d on the output grid (output index v <-> input coords u = v + shift).

    Only voxels whose reflected position falls in the tissue bounding box are computed; with side_only
    only the contralateral side of the plane (n.u < dd).
    """
    out = np.zeros(shape, d.dtype)
    m = d > 0
    bb = np.array([np.nonzero(m.any((1, 2)))[0][[0, -1]],
                   np.nonzero(m.any((0, 2)))[0][[0, -1]],
                   np.nonzero(m.any((0, 1)))[0][[0, -1]]])
    corners = np.array([[bb[0, i], bb[1, j], bb[2, k]]
                        for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    rc = reflect(corners, n, dd) - shift      # reflected tissue box, in output indices
    lo = np.maximum(np.floor(rc.min(0)).astype(int) - 1, 0)
    hi = np.minimum(np.ceil(rc.max(0)).astype(int) + 2, shape)

    xs = np.arange(lo[0], hi[0])
    yy, zz = np.meshgrid(np.arange(lo[1], hi[1]), np.arange(lo[2], hi[2]), indexing="ij")
    yz = np.c_[yy.ravel(), zz.ravel()].astype(np.float64)
    slab = max(1, CHUNK // len(yz))

    def do(x0):
        xb = xs[x0:x0 + slab]
        v = np.c_[np.repeat(xb, len(yz)), np.tile(yz, (len(xb), 1))].astype(np.float64)
        u = v + shift
        keep = (u @ n < dd) if side_only else np.ones(len(u), bool)
        if not keep.any():
            return
        lab = sampler(d, reflect(u[keep], n, dd))
        vi = v[keep].astype(np.int64)
        out[vi[:, 0], vi[:, 1], vi[:, 2]] = lab   # disjoint slabs -> thread safe

    with ThreadPoolExecutor(workers or min(16, os.cpu_count())) as ex:
        list(ex.map(do, range(0, len(xs), slab)))
    return out


# =============================================================================
# whole pipeline
# =============================================================================
def output_grid(d, n, dd):
    """Padded grid (same axes) holding the input and its reflection. Returns shape, shift (int)."""
    m = d > 0
    bb = np.array([np.nonzero(m.any((1, 2)))[0][[0, -1]],
                   np.nonzero(m.any((0, 2)))[0][[0, -1]],
                   np.nonzero(m.any((0, 1)))[0][[0, -1]]])
    corners = np.array([[bb[0, i], bb[1, j], bb[2, k]]
                        for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    rc = reflect(corners, n, dd)
    lo = np.minimum(np.floor(rc.min(0)).astype(int) - 2, 0)
    hi = np.maximum(np.ceil(rc.max(0)).astype(int) + 3, d.shape)
    return tuple(int(s) for s in hi - lo), lo.astype(float)


def mirror(d, A, hemi, ctx, ransac_thr_mm=RANSAC_THR_MM, ransac_iters=RANSAC_ITERS, steps_prefix=None,
           sampler=onehot_trilinear_sample):
    """Whole brain from one hemisphere (arrays in, arrays out). Returns (labels, affine, info)."""
    if hemi not in ("right", "left"):
        raise ValueError(f"hemi must be 'right' or 'left', got {hemi!r}")
    zooms = np.sqrt((A[:3, :3] ** 2).sum(0))
    if not np.allclose(zooms, zooms[0], rtol=1e-3):
        raise ValueError(f"voxels must be isotropic, got {zooms}")
    vox = float(zooms[0])
    d = np.ascontiguousarray(d)

    # step 1
    n, dd, info = fit_plane(d, hemi, ctx, ransac_thr_mm / vox, ransac_iters)
    info.update(normal=n.tolist(), offset_vox=float(dd),
                tilt_deg=float(np.degrees(np.arccos(abs(n[0])))))

    # step 2
    shape, shift = output_grid(d, n, dd)
    Tsh = np.eye(4)
    Tsh[:3, 3] = shift
    A_out = A @ Tsh

    # step 3
    mir = mirrored_copy(d, n, dd, shape, shift, sampler=sampler)
    if steps_prefix is not None:
        save(mir, A_out, f"{steps_prefix}_03_mirrored_copy.nii.gz")

    # step 4: original wins
    s = (-shift).astype(int)
    full = mir
    view = full[s[0]:s[0] + d.shape[0], s[1]:s[1] + d.shape[1], s[2]:s[2] + d.shape[2]]
    np.copyto(view, d, where=d > 0)
    return full, A_out, info


def run(input_path, output_path, hemi, mapping=DEFAULT_MAPPING, steps_dir=None,
        ransac_thr_mm=RANSAC_THR_MM, ransac_iters=RANSAC_ITERS):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps_prefix = None
    if steps_dir is not None:
        Path(steps_dir).mkdir(parents=True, exist_ok=True)
        steps_prefix = Path(steps_dir) / output_path.name.removesuffix(".gz").removesuffix(".nii")
    img = nib.load(input_path)
    d = np.asarray(img.dataobj).astype(np.uint16)
    full, A_out, info = mirror(d, img.affine.copy(), hemi, label_classes(mapping), ransac_thr_mm,
                               ransac_iters, steps_prefix)
    save(full, A_out, output_path)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--i", required=True, help="input hemisphere label map")
    ap.add_argument("--o", required=True, help="output whole-brain label map")
    ap.add_argument("--hemi", required=True, choices=["right", "left"])
    ap.add_argument("--steps", default=None, help="folder for the intermediate steps (default: none)")
    ap.add_argument("--mapping", default=str(DEFAULT_MAPPING))
    ap.add_argument("--ransac-thr-mm", type=float, default=RANSAC_THR_MM)
    ap.add_argument("--ransac-iters", type=int, default=RANSAC_ITERS)
    a = ap.parse_args()
    print(run(a.i, a.o, a.hemi, a.mapping, a.steps, a.ransac_thr_mm, a.ransac_iters))


if __name__ == "__main__":
    main()

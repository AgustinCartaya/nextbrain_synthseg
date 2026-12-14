#!/usr/bin/env python
"""
mirror_sdf_mean.py -- fake whole brain from ONE hemisphere label map (NextBrain labels), v4.

Like v3 (mirror, original wins) but the midline is a symmetric MEAN of the original and its mirror:

  * far from the plane nothing changes: lateral side = original (untouched), contralateral side = mirror.
  * in a band |s| < B around the plane (s = signed distance to the plane in mm, > 0 lateral) the label map is
    the weighted mean of the SHAPES of original O and mirror M:
        f_L(v) = w(s) * sdf_O,L(v) + (1 - w(s)) * sdf_M,L(v)       w(s) = clip(0.5 + s / 2B, 0, 1)
    sdf = signed distance to the label boundary (mm, < 0 inside). Tissue / background is decided with the
    same mean on the tissue mask; tissue voxels get the label with the smallest f_L.
    Because w(-s) = 1 - w(s), the result is symmetric across the plane (up to the voxel grid), so tissue that
    crosses the plane on one side (v3: one-sided bulge in the diencephalon) becomes a symmetric structure, and
    gaps (3rd ventricle) stay open.

Why: in v3 the original wins, so whatever crosses the plane is pasted on the other side without a counterpart.

Command line
------------
    conda run -n nxb python mirror_sdf_mean.py --i case-1.nii.gz --o case-1_full.nii.gz --hemi right
    conda run -n nxb python mirror_sdf_mean.py --i case-4.nii.gz --o out.nii.gz --hemi left --band-mm 3 --steps out/steps

Pipeline
--------
step 1  cut plane       as v2/v3: RANSAC + LSQ on the non-cortical first-tissue voxels of the medial side.
step 2  output grid     input grid padded so that the reflection fits (same axes, integer shift), as v3.
step 3  mirror          reflection of the input across the plane; nearest neighbour by default (v3 showed it
                        damages small labels less than one-hot for a pure reflection), --sampler onehot as v3.
                                                                -> <name>_03_mirrored_copy (steps)
step 4  blend           s >= B: original; s <= -B: mirror; |s| < B: SDF mean (above).
                                                                -> <name>_04_band (steps, 1 = blended band)
step 5  protection      the mean erases labels whose original and mirrored copies do not overlap (small nuclei
                        on one side of the plane, midline nuclei lying entirely beyond it). Any label that keeps
                        < 50% of its expected band volume is pasted back from BOTH copies (stays symmetric).
Outputs keep the input orientation (A_out = A_in @ shift), uint16.

Notes: original tissue further than B beyond the plane is replaced by the mirror (needed for the symmetry);
signed distances are truncated at B + 1 mm (only the band needs them).
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
DEV2 = HERE.parents[2]                                  # .../project/dev2
sys.path.insert(0, str(DEV2 / "libraries/nxb_mappings"))
from nxb_label_mapping import load_groups  # noqa: E402

DEFAULT_MAPPING = DEV2 / "gt_labels_5_cases/src/mapping_seg7.yaml"
RANSAC_THR_MM = 1.0
RANSAC_ITERS = 2000
BAND_MM = 3.0
PROTECT = 0.5                # labels keeping less than this fraction of their band volume are pasted back
CHUNK = 2_000_000


def label_classes(mapping=DEFAULT_MAPPING):
    g = load_groups(mapping)
    return np.array(sorted(set(g["Gray Matter"]) | set(g["Cerebellum Gray Matter"])))


def save(arr, affine, path):
    img = nib.Nifti1Image(arr, affine)
    img.set_qform(affine, 1)
    img.set_sform(affine, 1)
    img.set_data_dtype(arr.dtype)
    nib.save(img, path)


def tissue_bbox(m):
    return np.array([np.nonzero(m.any((1, 2)))[0][[0, -1]],
                     np.nonzero(m.any((0, 2)))[0][[0, -1]],
                     np.nonzero(m.any((0, 1)))[0][[0, -1]]])


def box_corners(bb):
    return np.array([[bb[0, i], bb[1, j], bb[2, k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)


# =============================================================================
# step 1: cut plane (as v2 / v3)
# =============================================================================
def fit_plane_medial_low_x(d, ctx, thr_vox, iters, seed=0):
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
    """Plane n.u = dd in voxel coords of d; unit normal n points to the LATERAL side."""
    if hemi == "right":
        (a, b, c), n_in, n_pts = fit_plane_medial_low_x(d, ctx, thr_vox, iters)
        n, dd = np.array([1.0, -a, -b]), c
    else:
        (a, b, c), n_in, n_pts = fit_plane_medial_low_x(d[::-1], ctx, thr_vox, iters)
        n, dd = np.array([-1.0, -a, -b]), c - (d.shape[0] - 1)
    k = np.linalg.norm(n)
    return n / k, dd / k, dict(inliers=n_in, cut_points=n_pts)


def reflect(u, n, dd):
    return u - 2.0 * (u @ n - dd)[..., None] * n


# =============================================================================
# step 3: reflection
# =============================================================================
def nn_sample(d, coords):
    idx = np.rint(coords).astype(np.int64)
    ok = np.all((idx >= 0) & (idx < np.array(d.shape)), axis=1)
    out = np.zeros(len(coords), d.dtype)
    out[ok] = d[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
    return out


def onehot_sample(d, coords):
    """argmax of the trilinearly interpolated one-hot channels (as v3)."""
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
    for j in range(8):
        score += W[:, j:j + 1] * (L == L[:, j:j + 1])
    return L[np.arange(len(L)), score.argmax(1)]


SAMPLERS = {"nn": nn_sample, "onehot": onehot_sample}


def mirrored_copy(d, n, dd, shape, shift, sampler=nn_sample, workers=None):
    """Reflection of d on the output grid (output index v <-> input coords u = v + shift)."""
    out = np.zeros(shape, d.dtype)
    rc = reflect(box_corners(tissue_bbox(d > 0)), n, dd) - shift
    lo = np.maximum(np.floor(rc.min(0)).astype(int) - 1, 0)
    hi = np.minimum(np.ceil(rc.max(0)).astype(int) + 2, shape)
    xs = np.arange(lo[0], hi[0])
    yy, zz = np.meshgrid(np.arange(lo[1], hi[1]), np.arange(lo[2], hi[2]), indexing="ij")
    yz = np.c_[yy.ravel(), zz.ravel()].astype(np.float64)
    slab = max(1, CHUNK // len(yz))

    def do(x0):
        xb = xs[x0:x0 + slab]
        v = np.c_[np.repeat(xb, len(yz)), np.tile(yz, (len(xb), 1))]
        lab = sampler(d, reflect(v + shift, n, dd))
        vi = v.astype(np.int64)
        out[vi[:, 0], vi[:, 1], vi[:, 2]] = lab

    with ThreadPoolExecutor(workers or min(16, os.cpu_count())) as ex:
        list(ex.map(do, range(0, len(xs), slab)))
    return out


def output_grid(d, n, dd):
    bb = tissue_bbox(d > 0)
    rc = reflect(box_corners(bb), n, dd)
    lo = np.minimum(np.floor(rc.min(0)).astype(int) - 2, 0)
    hi = np.maximum(np.ceil(rc.max(0)).astype(int) + 3, d.shape)
    return tuple(int(s) for s in hi - lo), lo.astype(float)


# =============================================================================
# step 4: SDF mean in the band
# =============================================================================
def sdf(mask, vox, trunc=None):
    """Signed distance (mm) to the boundary of mask, < 0 inside. Optionally clipped to [-trunc, trunc]."""
    if not mask.any():
        return np.full(mask.shape, np.inf if trunc is None else trunc, np.float32)
    if mask.all():
        return np.full(mask.shape, -np.inf if trunc is None else -trunc, np.float32)
    out = (ndi.distance_transform_edt(~mask, sampling=vox) - ndi.distance_transform_edt(mask, sampling=vox))
    out = out.astype(np.float32)
    if trunc is not None:
        np.clip(out, -trunc, trunc, out=out)
    return out


_G = {}                                   # crop arrays shared with the label workers (fork)


def _label_mean(args):
    L, sl = args
    O, Mi, w, vox, trunc = _G["O"], _G["M"], _G["w"], _G["vox"], _G["trunc"]
    ww = w[sl]
    f = ww * sdf(O[sl] == L, vox, trunc) + (1 - ww) * sdf(Mi[sl] == L, vox, trunc)
    return L, sl, f


def band_mean(O, Mi, s, band_mm, vox, procs):
    """Labels of the crop where |s| < band_mm, as the weighted SDF mean of O and Mi (all arrays = crop)."""
    trunc = band_mm + 1.0
    K = int(np.ceil(trunc / vox)) + 1
    w = np.clip(0.5 + s / (2 * band_mm), 0, 1).astype(np.float32)
    band = np.abs(s) < band_mm

    # tissue / background
    g = w * sdf(O > 0, vox) + (1 - w) * sdf(Mi > 0, vox)
    tissue = band & (g < 0)
    del g

    # labels competing in the band (present within band + K)
    near = np.abs(s) < band_mm + K * vox
    labs = np.union1d(np.unique(O[near]), np.unique(Mi[near]))
    labs = labs[labs > 0]
    jobs = []
    for L in labs:
        m = ((O == L) | (Mi == L)) & near
        bb = tissue_bbox(m)
        jobs.append((int(L), tuple(slice(max(b0 - K, 0), min(b1 + K + 1, S))
                                   for (b0, b1), S in zip(bb, O.shape))))
    jobs.sort(key=lambda j: -np.prod([x.stop - x.start for x in j[1]]))    # big ones first

    fbest = np.full(O.shape, np.inf, np.float32)
    lbest = np.zeros(O.shape, O.dtype)
    _G.update(O=O, M=Mi, w=w, vox=vox, trunc=trunc)
    with Pool(procs) as p:
        for L, sl, f in p.imap_unordered(_label_mean, jobs):
            fb = fbest[sl]
            upd = f < fb
            fb[upd] = f[upd]
            lbest[sl][upd] = L
    _G.clear()

    out = np.where(tissue, lbest, 0).astype(O.dtype)
    miss = tissue & (lbest == 0)                       # tissue but no label close enough (rare)
    if miss.any():
        src = np.where(w >= 0.5, O, Mi)
        _, ind = ndi.distance_transform_edt(src == 0, return_indices=True)
        out[miss] = src[tuple(i[miss] for i in ind)]

    # protection: the mean erases labels whose copies in O and Mi do not overlap (small nuclei lying on one side
    # of the plane, or entirely beyond it). A label that keeps < PROTECT of its expected band volume
    # (mean of O and Mi) is pasted back from BOTH copies (symmetric), smallest last.
    nl = int(max(O.max(), Mi.max())) + 1
    cO, cM = np.bincount(O[band], minlength=nl), np.bincount(Mi[band], minlength=nl)
    cOut = np.bincount(out[band], minlength=nl)
    exp = (cO + cM) / 2
    prot = [L for L in np.flatnonzero(exp)[1:] if cOut[L] < PROTECT * exp[L]] if nl > 1 else []
    if exp[0] > 0 and 0 in prot:
        prot.remove(0)
    for L in sorted(prot, key=lambda L: -exp[L]):
        out[band & ((O == L) | (Mi == L))] = L
    return out, band, dict(band_labels=len(labs), band_unlabelled_filled=int(miss.sum()),
                           protected_labels=[int(L) for L in prot])


# =============================================================================
# whole pipeline
# =============================================================================
def mirror(d, A, hemi, ctx, band_mm=BAND_MM, sampler="nn", ransac_thr_mm=RANSAC_THR_MM,
           ransac_iters=RANSAC_ITERS, steps_prefix=None, procs=32):
    """Whole brain from one hemisphere (arrays in, arrays out). Returns (labels, affine, info)."""
    if hemi not in ("right", "left"):
        raise ValueError(f"hemi must be 'right' or 'left', got {hemi!r}")
    zooms = np.sqrt((A[:3, :3] ** 2).sum(0))
    if not np.allclose(zooms, zooms[0], rtol=1e-3):
        raise ValueError(f"voxels must be isotropic, got {zooms}")
    vox = float(zooms[0])
    d = np.ascontiguousarray(d)

    n, dd, info = fit_plane(d, hemi, ctx, ransac_thr_mm / vox, ransac_iters)
    info.update(normal=n.tolist(), offset_vox=float(dd), tilt_deg=float(np.degrees(np.arccos(abs(n[0])))),
                band_mm=band_mm, sampler=sampler)

    shape, shift = output_grid(d, n, dd)
    Tsh = np.eye(4)
    Tsh[:3, 3] = shift
    A_out = A @ Tsh

    Mi = mirrored_copy(d, n, dd, shape, shift, sampler=SAMPLERS[sampler])
    if steps_prefix is not None:
        save(Mi, A_out, f"{steps_prefix}_03_mirrored_copy.nii.gz")
    O = np.zeros(shape, d.dtype)
    o = (-shift).astype(int)
    O[o[0]:o[0] + d.shape[0], o[1]:o[1] + d.shape[1], o[2]:o[2] + d.shape[2]] = d
    del d

    # signed distance to the plane (mm) for every output voxel: s = ((v + shift) . n - dd) * vox
    def plane_s(sl=(slice(None),) * 3):
        ax = [np.arange(shape[i])[sl[i]] + shift[i] for i in range(3)]
        return ((ax[0][:, None, None] * n[0] + ax[1][None, :, None] * n[1] + ax[2][None, None, :] * n[2])
                - dd).astype(np.float32) * vox

    s = plane_s()
    full = np.where(s >= 0, O, Mi)                    # outside the band: original lateral, mirror medial

    # crop: band (+ SDF margin) intersected with the tissue of O or Mi
    margin = band_mm + 2.0
    near = (np.abs(s) < margin) & ((O > 0) | (Mi > 0))
    del s
    bb = tissue_bbox(near)
    del near
    crop = tuple(slice(b0, b1 + 1) for b0, b1 in bb)
    blended, band, binfo = band_mean(O[crop], Mi[crop], plane_s(crop), band_mm, vox, procs)
    full[crop][band] = blended[band]
    info.update(binfo)

    if steps_prefix is not None:
        bm = np.zeros(shape, np.uint8)
        bm[crop][band] = 1
        save(bm, A_out, f"{steps_prefix}_04_band.nii.gz")
    return full, A_out, info


def run(input_path, output_path, hemi, mapping=DEFAULT_MAPPING, steps_dir=None, band_mm=BAND_MM,
        sampler="nn", ransac_thr_mm=RANSAC_THR_MM, ransac_iters=RANSAC_ITERS, procs=32):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps_prefix = None
    if steps_dir is not None:
        Path(steps_dir).mkdir(parents=True, exist_ok=True)
        steps_prefix = Path(steps_dir) / output_path.name.removesuffix(".gz").removesuffix(".nii")
    img = nib.load(input_path)
    d = np.asarray(img.dataobj).astype(np.uint16)
    full, A_out, info = mirror(d, img.affine.copy(), hemi, label_classes(mapping), band_mm, sampler,
                               ransac_thr_mm, ransac_iters, steps_prefix, procs)
    save(full, A_out, output_path)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--i", required=True, help="input hemisphere label map")
    ap.add_argument("--o", required=True, help="output whole-brain label map")
    ap.add_argument("--hemi", required=True, choices=["right", "left"])
    ap.add_argument("--steps", default=None, help="folder for the intermediate steps (default: none)")
    ap.add_argument("--band-mm", type=float, default=BAND_MM, help="half width of the blended band")
    ap.add_argument("--sampler", choices=sorted(SAMPLERS), default="nn", help="reflection sampler")
    ap.add_argument("--mapping", default=str(DEFAULT_MAPPING))
    ap.add_argument("--ransac-thr-mm", type=float, default=RANSAC_THR_MM)
    ap.add_argument("--ransac-iters", type=int, default=RANSAC_ITERS)
    ap.add_argument("--procs", type=int, default=32, help="processes for the per-label distance maps")
    a = ap.parse_args()
    print(run(a.i, a.o, a.hemi, a.mapping, a.steps, a.band_mm, a.sampler, a.ransac_thr_mm, a.ransac_iters,
              a.procs))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
v1_gpt_irregular_3D.py -- 3D version of tests/2D/v1_gpt_irregular.py::compress_segmentations, used to
"collide" a hemisphere (SR) with its mirror (SL) instead of choosing who wins in the overlap (v3) or
averaging signed distances (v4).

The idea (same as 2D, one 2D row -> one 3D (y, z) column along x = the plane normal)
--------------------------------------------------------------------------------------
1. contact surfaces: per column, the medial boundary of each half (SL: last tissue voxel, SR: first)
   and the opposite (lateral, "rigid") boundary.
2. initial placement: SR is shifted so that the two halves touch in ONE column (first contact), as in
   2D. NEW: start_shift lets the caller give another initial placement (e.g. the exact mirror position
   across the plane, where the overhanging midline tissue already overlaps).
3. both halves are moved towards each other by `intensity` (half each).
4. per column, the penetration p = max(surface_L - surface_R, 0) is resolved by pushing back each
   boundary: SL by -p*wL, SR by +p*wR, with wL = kR/(kL+kR), wR = kL/(kL+kR) (k = stiffness).
5. that boundary displacement c decays inside the tissue with a quadratic profile
        disp(x) = c * clip(1 - dist(x, surface) / reach, 0, 1)^2,   reach = min(sigma, column thickness)
   so it is maximal at the contact surface and exactly 0 at `reach` from it (the lateral side is rigid).
   Voxels beyond the contact surface (background on the medial side) move with the surface.
6. the labels are resampled with nearest neighbour (labels are preserved, no new label is created).
7. merge: where both deformed halves have tissue, `priority` wins (2D: left).

What changed for 3D
-------------------
* vectorized: the inverse of the forward map x -> x + t + disp(x) is solved analytically (the profile is
  quadratic, so it is the root of a 2nd degree polynomial) instead of np.interp row by row.
* fold_guard: the quadratic profile folds when |c| > reach/2. 2D ("global") reduces `intensity` for the
  whole image so that no column folds, i.e. the thinnest column at the contact decides for the whole
  brain (case-1, sigma 10 mm: 10.8 -> 9.8 mm from contact = 1 mm short of the plane placement).
  "column" (default) clips c only in the columns that would fold and leaves the rest of their
  penetration as an overlap, solved by `priority` (case-1, plane placement, sigma 10 mm: 127 columns,
  1 mm3 of overlap).
* smooth: optional Gaussian smoothing (in voxels, in the (y, z) plane) of the per-column boundary
  displacement. 0 = columns independent, exactly as the 2D rows. > 0 makes the deformation smoother
  across neighbouring columns, at the price of the surfaces not meeting exactly.
* intensity may be negative (pulls the halves apart from the initial placement).
* returns the geometry (x origin of the output in SR voxels) so the result can be saved with an affine.

Command line (runs steps 0-3 of rotate_and_mirror.py, then the compression, saves everything)
------------
    conda run -n nxb python v1_gpt_irregular_3D.py --case 1                                   # defaults
    conda run -n nxb python v1_gpt_irregular_3D.py --case 1 --reference plane --intensity-mm 0 --sigma-mm 10
    conda run -n nxb python v1_gpt_irregular_3D.py --case 1 --sweep                           # a grid of parameters

Outputs (in tests/3D/data/play_parameters, <tag> = the parameters):
    steps/case-N_03_SR / _03_SL / _03_naive_mirror_SR_wins.nii.gz, steps/case-N_plane.json   (steps 0-3)
    steps/case-N_<tag>_04_SL_deformed / _04_SR_deformed.nii.gz                               (step 4)
    labels/case-N_<tag>.nii.gz        compressed whole brain (aligned frame, affine places it in world)
    qc/case-N_<tag>.png               slices: naive mirror vs compressed + displacement maps
    steps/case-N_<tag>.json           parameters and stats
"""
import argparse
import itertools
import json
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import rotate_and_mirror as rm

CHUNK_Z = 16                          # z slices per thread chunk in the resampling


# =============================================================================
# 3D compress_segmentations
# =============================================================================
def _inverse_left(o, s, r, c, t):
    """x such that o = x + t + c * clip(1 - (s - x) / r, 0, 1)^2   (left half, c <= 0).

    All arguments broadcast. Monotonic map (|c| < r / 2), so the inverse is unique:
      o <= s - r + t      : x = o - t                (no displacement)
      o >= s + t + c      : x = o - t - c            (beyond the surface: moves with it)
      otherwise           : x = s - r + r u, with c u^2 + r u - e = 0, e = o - (s - r + t)
    The root u = 2e / (r + sqrt(r^2 + 4 c e)) is the stable form (also valid for c = 0).
    """
    e = o - (s - r + t)
    disc = np.maximum(r * r + 4.0 * c * e, 0.0)
    u = 2.0 * e / (r + np.sqrt(disc))
    x = s - r + r * u
    x = np.where(e <= 0, o - t, x)
    return np.where(o >= s + t + c, o - t - c, x)


def _inverse_right(o, s, r, c, t):
    """Same for the right half (distance = x - s, c >= 0): mirror x -> -x and use the left solution."""
    return -_inverse_left(-o, -s, r, -c, -t)


def _resample(seg, inv, workers):
    """out[o, y, z] = seg[round(inv(o, y, z)), y, z]   (nearest neighbour along x only; 0 outside).

    inv(z0, z1) returns the source x coordinates (float, shape (n_out, Y, z1 - z0)).
    """
    w, Y, Z = seg.shape
    out = [None] * ((Z + CHUNK_Z - 1) // CHUNK_Z)

    def do(i):
        z0, z1 = i * CHUNK_Z, min((i + 1) * CHUNK_Z, Z)
        x = inv(z0, z1)
        idx = np.floor(x + 0.5).astype(np.int64)
        ok = (idx >= 0) & (idx < w)
        lab = np.take_along_axis(seg[:, :, z0:z1], np.clip(idx, 0, w - 1), axis=0)
        lab[~ok] = 0
        out[i] = lab

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(do, range(len(out))))
    return np.concatenate(out, axis=2)


def _smooth_columns(c, valid, sigma):
    """Normalized Gaussian smoothing of a (Y, Z) map over the valid columns (0 elsewhere)."""
    if sigma <= 0:
        return c
    num = ndi.gaussian_filter(np.where(valid, c, 0.0), sigma)
    den = ndi.gaussian_filter(valid.astype(float), sigma)
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)


def compress_segmentations(SL, SR, intensity=20.0, sigma=60.0, stiffness_left=1.0, stiffness_right=1.0,
                           start_shift=None, fold_guard="column", smooth=0.0, priority="left", crop=True,
                           return_parts=False, workers=None):
    """Compress two 3D segmentations along their irregular contact surfaces (along axis 0 = x).

    Parameters (lengths in voxels)
    ----------
    SL, SR          3D label maps with the same (y, z) shape. SL: contact surface at high x;
                    SR: contact surface at low x.
    intensity       additional approach after the initial placement (negative = apart).
    sigma           maximum propagation distance of the deformation.
    stiffness_*     relative stiffness of each half (the softer one deforms more).
    start_shift     initial x position of SR index 0 with respect to SL index 0. None = first contact
                    (2D behaviour).
    fold_guard      "global": reduce intensity so that no column folds (2D behaviour);
                    "column": clip the displacement per column (default, see module doc).
    smooth          Gaussian sigma (voxels) on the per-column displacement in (y, z); 0 = independent.
    priority        "left" / "right": who wins if both deformed halves have tissue in a voxel.
    crop            remove empty x margins.
    return_parts    also return the two deformed halves (before the merge).

    Returns
    -------
    segmentation    combined label map (background 0, labels preserved)
    info            dict: x_origin_R = SR x coordinate of output index 0 (for the affine; valid in the
                    rigid lateral part of SR), translations, penetration / displacement maps and stats.
    (SL_def, SR_def) if return_parts.
    """
    SL = np.asarray(SL)
    SR = np.asarray(SR)
    if SL.ndim != 3 or SR.ndim != 3:
        raise ValueError("SL and SR must be 3D arrays.")
    if SL.shape[1:] != SR.shape[1:]:
        raise ValueError("SL and SR must have the same (y, z) shape.")
    if not np.any(SL) or not np.any(SR):
        raise ValueError("Both segmentations must contain labels.")
    if not np.all(np.isfinite([intensity, sigma, stiffness_left, stiffness_right, smooth])):
        raise ValueError("Parameters must be finite.")
    if sigma <= 0 or stiffness_left <= 0 or stiffness_right <= 0:
        raise ValueError("sigma > 0 and positive stiffness required.")
    if fold_guard not in ("global", "column") or priority not in ("left", "right"):
        raise ValueError("fold_guard in {global, column}, priority in {left, right}.")
    workers = workers or min(32, os.cpu_count())

    WL, WR = SL.shape[0], SR.shape[0]

    # ---- 1. contact surfaces (per (y, z) column) ---------------------------------------------------
    mask_L = SL != 0
    mask_R = SR != 0
    valid_L = mask_L.any(0)
    valid_R = mask_R.any(0)
    valid = valid_L & valid_R
    if not valid.any():
        raise ValueError("No column with both segmentations.")

    surface_L = (WL - 1 - mask_L[::-1].argmax(0)).astype(float) + 0.5     # medial boundary of SL
    surface_R = mask_R.argmax(0).astype(float) - 0.5                      # medial boundary of SR
    outer_L = mask_L.argmax(0).astype(float) - 0.5                        # rigid (lateral) boundaries
    outer_R = (WR - 1 - mask_R[::-1].argmax(0)).astype(float) + 0.5
    del mask_L, mask_R

    # ---- 2. initial placement ----------------------------------------------------------------------
    contact_shift = float(np.max(surface_L[valid] - surface_R[valid]))
    shift = contact_shift if start_shift is None else float(start_shift)
    gap = surface_R + shift - surface_L                                   # >0 gap, <0 overlap

    # ---- 3. deformation share and reach ------------------------------------------------------------
    weight_L = stiffness_right / (stiffness_left + stiffness_right)
    weight_R = stiffness_left / (stiffness_left + stiffness_right)
    reach_L = np.where(valid_L, np.minimum(sigma, surface_L - outer_L), 1.0)
    reach_R = np.where(valid_R, np.minimum(sigma, outer_R - surface_R), 1.0)
    max_penetration = np.minimum(0.49 * reach_L / weight_L, 0.49 * reach_R / weight_R)

    requested = float(intensity)
    if fold_guard == "global":
        max_intensity = float(np.min(gap[valid] + max_penetration[valid]))
        if intensity > max_intensity:
            warnings.warn(f"Compression reduced from {intensity:.2f} to {max_intensity:.2f} voxels "
                          "to avoid folding.")
            intensity = max_intensity

    translation_L = intensity / 2
    translation_R = shift - intensity / 2

    # ---- 4. collisions -----------------------------------------------------------------------------
    penetration = np.zeros(valid.shape)
    penetration[valid] = np.maximum((surface_L[valid] + translation_L) - (surface_R[valid] + translation_R),
                                    0.0)
    correction_L = -penetration * weight_L
    correction_R = penetration * weight_R
    if smooth > 0:
        correction_L = _smooth_columns(correction_L, valid, smooth)
        correction_R = _smooth_columns(correction_R, valid, smooth)
    # fold guard per column (always applied: after the global guard it changes nothing, and smoothing
    # can move displacement into thinner columns)
    lim_L, lim_R = 0.49 * reach_L, 0.49 * reach_R
    clipped = valid & ((-correction_L > lim_L + 1e-9) | (correction_R > lim_R + 1e-9))
    correction_L = np.maximum(correction_L, -lim_L) * valid_L
    correction_R = np.minimum(correction_R, lim_R) * valid_R

    # ---- 5./6. output grid and deformation -----------------------------------------------------------
    x_min = int(np.floor(min(translation_L, translation_R))) - 1
    x_max = int(np.ceil(max(WL + translation_L, WR + translation_R))) + 1
    o = np.arange(x_min, x_max, dtype=np.float64)[:, None, None]

    def inv_L(z0, z1):
        return _inverse_left(o, surface_L[None, :, z0:z1], reach_L[None, :, z0:z1],
                             correction_L[None, :, z0:z1], translation_L)

    def inv_R(z0, z1):
        return _inverse_right(o, surface_R[None, :, z0:z1], reach_R[None, :, z0:z1],
                              correction_R[None, :, z0:z1], translation_R)

    SL_def = _resample(SL, inv_L, workers)
    SR_def = _resample(SR, inv_R, workers)

    # ---- 7. merge ------------------------------------------------------------------------------------
    first, second = (SL_def, SR_def) if priority == "left" else (SR_def, SL_def)
    dtype = np.result_type(SL.dtype, SR.dtype)
    segmentation = first.astype(dtype, copy=True)
    both = (segmentation != 0) & (second != 0)
    fill = (segmentation == 0) & (second != 0)
    segmentation[fill] = second[fill]

    c0 = 0
    if crop:
        cols = np.nonzero((segmentation != 0).any((1, 2)))[0]
        if cols.size:
            c0, c1 = cols[0], cols[-1] + 1
            segmentation = segmentation[c0:c1]
            SL_def, SR_def, both = SL_def[c0:c1], SR_def[c0:c1], both[c0:c1]

    pv = penetration[valid]
    info = dict(
        x_origin_R=float(x_min + c0 - translation_R),
        contact_shift=contact_shift, start_shift=shift,
        intensity_requested=requested, intensity_used=float(intensity),
        translation_L=float(translation_L), translation_R=float(translation_R),
        columns_valid=int(valid.sum()), columns_in_contact=int((pv > 0).sum()),
        penetration_max=float(pv.max()), penetration_mean_in_contact=float(pv[pv > 0].mean()) if (pv > 0).any()
        else 0.0,
        columns_fold_clipped=int(clipped.sum()),
        overlap_voxels_after=int(both.sum()),
        maps=dict(penetration=penetration, correction_L=correction_L, correction_R=correction_R, valid=valid,
                  gap=np.where(valid, gap, np.nan)),
    )
    if return_parts:
        return segmentation, info, (SL_def, SR_def)
    return segmentation, info


# =============================================================================
# brain wrapper: parameters in mm, steps, qc
# =============================================================================
def compress_hemispheres(r, intensity_mm=0.0, sigma_mm=10.0, stiffness_original=1.0, stiffness_mirror=1.0,
                         reference="plane", fold_guard="column", smooth_mm=0.0, priority="right"):
    """Run compress_segmentations on the output r of rotate_and_mirror.rotate_and_mirror.

    reference  "plane":   initial placement = exact mirror position across the plane (the overhanging
                          midline tissue overlaps); intensity_mm = extra approach from there.
               "contact": initial placement = first contact (2D behaviour); intensity_mm from there.
    priority   "right" = SR = original hemisphere wins in a remaining overlap, "left" = the mirror.
    Returns labels, affine, info, (SL_def, SR_def).
    """
    vox = r["vox"]
    SR, SL, k = r["SR"], r["SL"], r["k"]
    W = SR.shape[0]
    start = (W - 2 * k) if reference == "plane" else None    # SL j -> j + k, SR i -> i + W - k (see naive)
    seg, info, parts = compress_segmentations(
        SL, SR, intensity=intensity_mm / vox, sigma=sigma_mm / vox, stiffness_left=stiffness_mirror,
        stiffness_right=stiffness_original, start_shift=start, fold_guard=fold_guard, smooth=smooth_mm / vox,
        priority=priority, return_parts=True)
    A = r["A_SR"] @ rm.shift_x(info["x_origin_R"])
    # the same intensity measured from the other reference, to compare runs
    plane_shift = W - 2 * k
    info["intensity_from_plane_mm"] = float((plane_shift - info["start_shift"] + info["intensity_used"]) * vox)
    info["intensity_from_contact_mm"] = float((info["contact_shift"] - info["start_shift"]
                                               + info["intensity_used"]) * vox)
    return seg, A, info, parts


def tag_of(p):
    return (f"{p['reference']}_i{p['intensity_mm']:g}_s{p['sigma_mm']:g}_k{p['stiffness_original']:g}-"
            f"{p['stiffness_mirror']:g}_sm{p['smooth_mm']:g}_{p['fold_guard']}")


# ---------------------------------------------------------------------------- qc figure
def _lut():
    lut = rm.DEV2.parent / "nextbrain_atlas_files/3dAtlas/lut.freeview.txt"
    col = np.zeros((65536, 3), np.uint8)
    if lut.exists():
        for line in open(lut):
            p = line.split()
            if len(p) >= 5 and p[0].isdigit():
                col[int(p[0])] = np.clip([int(p[2]), int(p[3]), int(p[4])], 0, 255)
    else:
        rng = np.random.default_rng(0)
        col[1:] = rng.integers(60, 255, (65535, 3))
    col[0] = 0
    return col


def _center(full):
    """y, z of the midline region with the most tissue on the two central x layers."""
    W = full.shape[0] // 2
    m = (full[W - 1] > 0) & (full[W] > 0)
    yz = np.argwhere(m) if m.any() else np.argwhere(full.any(0))
    return np.median(yz, 0).astype(int)


def qc_png(naive, comp, info, vox, path, title, mid_comp=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = _lut()
    y0, z0 = _center(naive)
    Wn = naive.shape[0] // 2
    Wc = comp.shape[0] // 2 if mid_comp is None else mid_comp
    h = int(45 / vox)

    def cor(a, xm):        # coronal (x, z) at y0, x cropped around the midline
        return a[max(xm - h, 0):xm + h, y0, :].T

    def axi(a, xm, dz=0):  # axial (x, y) at z0
        return a[max(xm - h, 0):xm + h, :, z0 + dz].T

    fig, ax = plt.subplots(2, 4, figsize=(20, 10))
    for row, (a, xm, name) in enumerate([(naive, Wn, "naive mirror (SR wins)"), (comp, Wc, "compressed")]):
        for c, (im, sub) in enumerate([(cor(a, xm), "coronal"), (axi(a, xm), "axial"),
                                        (axi(a, xm, int(8 / vox)), "axial +8 mm")]):
            ax[row, c].imshow(col[im], origin="lower", interpolation="nearest")
            ax[row, c].axvline(min(h, xm), color="w", lw=0.6, ls="--")
            ax[row, c].set_title(f"{name} - {sub}", loc="left")
            ax[row, c].axis("off")
    m = info["maps"]
    pen = np.where(m["valid"], m["penetration"] * vox, np.nan)
    im = ax[0, 3].imshow(pen.T, origin="lower", cmap="magma")
    ax[0, 3].set_title("penetration per column (mm)", loc="left")
    fig.colorbar(im, ax=ax[0, 3], shrink=0.7)
    disp = np.where(m["valid"], (m["correction_R"] - m["correction_L"]) * vox, np.nan)
    im = ax[1, 3].imshow(disp.T, origin="lower", cmap="viridis")
    ax[1, 3].set_title("boundary push SL + SR (mm)", loc="left")
    fig.colorbar(im, ax=ax[1, 3], shrink=0.7)
    for a in ax[:, 3]:
        a.axis("off")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------- run
PLAY_DIR = rm.OUT_DIR / "play_parameters"      # outputs of run() / the command line


def run(case, params, r=None, out=PLAY_DIR, save_parts=True, verbose=True):
    out = Path(out)
    for sub in ("steps", "labels", "qc"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if r is None:
        d, A, hemi = rm.load_case(case)
        r = rm.rotate_and_mirror(d, A, hemi)
        rm.save_steps(r, out / "steps" / f"case-{case}")
    t0 = time.time()
    seg, A, info, (SL_def, SR_def) = compress_hemispheres(r, **params)
    tag = tag_of(params)
    pre = f"case-{case}_{tag}"
    rm.save(seg, A, out / "labels" / f"{pre}.nii.gz")
    if save_parts:
        rm.save(SL_def, A, out / "steps" / f"{pre}_04_SL_deformed.nii.gz")
        rm.save(SR_def, A, out / "steps" / f"{pre}_04_SR_deformed.nii.gz")
    # interface in the output (for the qc crop): median over the columns of the moved SR medial surface,
    # output index = SR coordinate - x_origin_R
    m = info["maps"]
    naive, _ = rm.naive_mirror(r)
    surf_R = (r["SR"] > 0).argmax(0) - 0.5 + m["correction_R"]
    mid = int(round(np.median(surf_R[m["valid"]]) - info["x_origin_R"]))
    qc_png(naive, seg, info, r["vox"], out / "qc" / f"{pre}.png",
           f"case-{case}  {tag}  (intensity used {info['intensity_from_plane_mm']:.2f} mm from the plane, "
           f"{info['intensity_from_contact_mm']:.2f} mm from contact)", mid_comp=mid)
    stats = {k: v for k, v in info.items() if k != "maps"}
    vox3 = r["vox"] ** 3
    stats.update(params=params, seconds=round(time.time() - t0, 1),
                 tissue_mm3_SR=float((r["SR"] > 0).sum() * vox3),
                 tissue_mm3_output=float((seg > 0).sum() * vox3),
                 tissue_mm3_naive_mirror=float((naive > 0).sum() * vox3),
                 penetration_max_mm=info["penetration_max"] * r["vox"],
                 overlap_after_mm3=info["overlap_voxels_after"] * vox3,
                 labels_SR=int(len(np.unique(r["SR"])) - 1), labels_output=int(len(np.unique(seg)) - 1))
    json.dump(stats, open(out / "steps" / f"{pre}.json", "w"), indent=2)
    if verbose:
        print(pre, json.dumps({k: stats[k] for k in ("intensity_from_plane_mm", "intensity_from_contact_mm",
                                                       "columns_in_contact", "penetration_max_mm",
                                                       "columns_fold_clipped", "overlap_after_mm3",
                                                       "seconds")}), flush=True)
    return seg, A, stats


DEFAULTS = dict(intensity_mm=0.0, sigma_mm=10.0, stiffness_original=1.0, stiffness_mirror=1.0,
                reference="plane", fold_guard="column", smooth_mm=0.0, priority="right")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", type=int, default=1, choices=sorted(rm.HEMI))
    ap.add_argument("--intensity-mm", type=float, default=DEFAULTS["intensity_mm"])
    ap.add_argument("--sigma-mm", type=float, default=DEFAULTS["sigma_mm"])
    ap.add_argument("--stiffness-original", type=float, default=1.0)
    ap.add_argument("--stiffness-mirror", type=float, default=1.0)
    ap.add_argument("--reference", choices=["plane", "contact"], default=DEFAULTS["reference"])
    ap.add_argument("--fold-guard", choices=["column", "global"], default=DEFAULTS["fold_guard"])
    ap.add_argument("--smooth-mm", type=float, default=0.0)
    ap.add_argument("--priority", choices=["right", "left"], default="right")
    ap.add_argument("--sweep", action="store_true", help="run a small grid of intensity x sigma")
    a = ap.parse_args()

    d, A, hemi = rm.load_case(a.case)
    r = rm.rotate_and_mirror(d, A, hemi)
    rm.save_steps(r, PLAY_DIR / "steps" / f"case-{a.case}")
    print(json.dumps(r["info"], indent=2), flush=True)

    base = dict(intensity_mm=a.intensity_mm, sigma_mm=a.sigma_mm, stiffness_original=a.stiffness_original,
                stiffness_mirror=a.stiffness_mirror, reference=a.reference, fold_guard=a.fold_guard,
                smooth_mm=a.smooth_mm, priority=a.priority)
    grid = [base]
    if a.sweep:
        grid = [dict(base, intensity_mm=i, sigma_mm=s) for i, s in itertools.product([-2, 0, 2, 4], [5, 10, 20])]
    for p in grid:
        run(a.case, p, r=r, save_parts=not a.sweep)


if __name__ == "__main__":
    main()

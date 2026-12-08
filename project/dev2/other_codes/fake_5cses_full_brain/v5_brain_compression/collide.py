#!/usr/bin/env python
"""
collide.py -- v5 brain compression, step 4: push the hemisphere (SR) and its mirror (SL) against each other.

After rotate_and_mirror.py the two halves overlap near the midline: the tissue that crosses the cut plane exists in
both. Instead of choosing who wins in the overlap (v3) or averaging (v4), the two halves are COMPRESSED against each
other, like two soft bodies, so that every voxel of both is kept somewhere and nothing overlaps.

Idea (3D version of tests/2D/v1_gpt_irregular.py, every 2D row becomes a 3D column)
---------------------------------------------------------------------------------------
Everything happens along x = the plane normal; a "column" is one line of voxels along x at a fixed (y, z).
Each column is deformed independently.

1. contact surfaces   per column: the medial boundary of SL (last tissue voxel) and of SR (first tissue voxel), and
                      the opposite, lateral boundaries (they stay rigid).
2. placement          reference="plane": SL at the exact mirror position of SR across the cut plane (default).
                      reference="contact": SR shifted until the two halves touch in a single column (2D behaviour).
                      Then both move `compression` towards each other (half each; negative = apart).
3. collision          penetration p = max(surface_L - surface_R, 0) per column. Each boundary is pushed back:
                      SL by -p*wL, SR by +p*wR, wL = kR/(kL+kR), wR = kL/(kL+kR) (k = stiffness, 1:1 = half each).
4. deformation        the push c of a boundary decays inside its half with a quadratic profile
                          disp(x) = c * clip(1 - dist(x, surface) / reach, 0, 1)^2,  reach = min(sigma, column length)
                      maximal at the contact surface, exactly 0 at `reach` (the lateral boundary never moves).
                      Background voxels beyond the surface move with it. With sigma >= the thickest column (80 mm
                      covers all NextBrain cases, columns <= 73 mm) the push spreads over the whole column.
                      The profile folds when |c| > reach/2; where that would happen c is clipped and the rest of
                      the overlap is given to SR (the original).
5. resampling         nearest neighbour along x (labels preserved, no new label). The inverse of x -> x + disp(x)
                      is solved exactly (it is a 2nd degree polynomial).
6. merge              SR + SL; where both have tissue (only in clipped columns), SR wins.

Library
-------
    from rotate_and_mirror import label_classes, rotate_and_mirror
    from collide import collide
    halves = rotate_and_mirror(labels, affine, "right", label_classes())
    whole, whole_affine, info, (SL_deformed, SR_deformed) = collide(halves)          # defaults below
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rotate_and_mirror import shift_x

COMPRESSION_MM = 0.0         # extra approach after the placement (0 = exactly the mirror position)
SIGMA_MM = 80.0              # depth of the deformation (>= column length = whole column)
REFERENCE = "plane"
CHUNK_Z = 16                 # z slices per thread in the resampling


# =============================================================================
# 1D deformation along x (vectorized over all columns)
# =============================================================================
def _inverse_left(o, s, r, c, t):
    """Source x of output position o for the LEFT half (contact surface s at its high-x side, push c <= 0).

    Forward map: o = x + t + c * clip(1 - (s - x) / r, 0, 1)^2   (t = rigid translation, r = reach).
        o <= s - r + t   -> x = o - t              (deeper than reach: rigid)
        o >= s + t + c   -> x = o - t - c          (beyond the surface: moves with it)
        otherwise        -> x = s - r + r*u with c u^2 + r u - e = 0, e = o - (s - r + t),
                            u = 2e / (r + sqrt(r^2 + 4ce))   (stable root, also valid for c = 0)
    """
    e = o - (s - r + t)
    u = 2.0 * e / (r + np.sqrt(np.maximum(r * r + 4.0 * c * e, 0.0)))
    x = np.where(e <= 0, o - t, s - r + r * u)
    return np.where(o >= s + t + c, o - t - c, x)


def _inverse_right(o, s, r, c, t):
    """Same for the RIGHT half (contact surface at its low-x side, push c >= 0): mirror x -> -x."""
    return -_inverse_left(-o, -s, r, -c, -t)


def _resample(seg, inverse, workers):
    """out[o, y, z] = seg[round(inverse(o, y, z)), y, z] (nearest neighbour along x, 0 outside), in z chunks."""
    w, _, Z = seg.shape
    chunks = [(z0, min(z0 + CHUNK_Z, Z)) for z0 in range(0, Z, CHUNK_Z)]

    def do(zz):
        z0, z1 = zz
        idx = np.floor(inverse(z0, z1) + 0.5).astype(np.int64)
        lab = np.take_along_axis(seg[:, :, z0:z1], np.clip(idx, 0, w - 1), axis=0)
        lab[(idx < 0) | (idx >= w)] = 0
        return lab

    with ThreadPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(do, chunks)), axis=2)


# =============================================================================
# compression of two label maps (voxel units)
# =============================================================================
def compress_segmentations(SL, SR, compression=0.0, sigma=400.0, stiffness_left=1.0, stiffness_right=1.0,
                           start_shift=None, workers=None):
    """Compress two 3D label maps against each other along x (axis 0). Lengths in voxels.

    SL, SR          label maps with the same (y, z) shape; SL has its contact side at high x, SR at low x
    compression     approach after the initial placement (negative = apart)
    sigma           maximum depth of the deformation
    stiffness_*     relative stiffness (the softer half deforms more)
    start_shift     initial x position of SR index 0 relative to SL index 0; None = first contact

    Returns
        segmentation   merged labels, empty x margins removed
        info           x_origin_R (SR x coordinate of output index 0, for the affine) and statistics
        (SL_def, SR_def) the two deformed halves on the same grid as segmentation
    """
    if SL.ndim != 3 or SR.ndim != 3 or SL.shape[1:] != SR.shape[1:]:
        raise ValueError("SL and SR must be 3D with the same (y, z) shape.")
    if sigma <= 0 or stiffness_left <= 0 or stiffness_right <= 0:
        raise ValueError("sigma and stiffness must be positive.")
    workers = workers or min(32, os.cpu_count())
    WL, WR = SL.shape[0], SR.shape[0]

    # 1. contact (medial) and rigid (lateral) boundaries of every column, at voxel edges
    mask_L, mask_R = SL != 0, SR != 0
    has_L, has_R = mask_L.any(0), mask_R.any(0)
    both = has_L & has_R
    surface_L = WL - 1 - mask_L[::-1].argmax(0) + 0.5
    outer_L = mask_L.argmax(0) - 0.5
    surface_R = mask_R.argmax(0) - 0.5
    outer_R = WR - 1 - mask_R[::-1].argmax(0) + 0.5
    del mask_L, mask_R

    # 2. placement: SL moves +compression/2, SR moves (shift - compression/2)
    contact_shift = float(np.max(surface_L[both] - surface_R[both]))
    shift = contact_shift if start_shift is None else float(start_shift)
    t_L = compression / 2
    t_R = shift - compression / 2

    # 3. collision and push of each boundary
    penetration = np.where(both, np.maximum((surface_L + t_L) - (surface_R + t_R), 0.0), 0.0)
    w_L = stiffness_right / (stiffness_left + stiffness_right)
    w_R = stiffness_left / (stiffness_left + stiffness_right)
    reach_L = np.where(has_L, np.minimum(sigma, surface_L - outer_L), 1.0)
    reach_R = np.where(has_R, np.minimum(sigma, outer_R - surface_R), 1.0)
    push_L = -penetration * w_L
    push_R = penetration * w_R
    # fold guard: the quadratic profile is monotonic only if |push| < reach / 2
    clipped = (-push_L > 0.49 * reach_L) | (push_R > 0.49 * reach_R)
    push_L = np.maximum(push_L, -0.49 * reach_L)
    push_R = np.minimum(push_R, 0.49 * reach_R)

    # 4.-5. deform both halves on a common output grid
    x_min = int(np.floor(min(t_L, t_R))) - 1
    x_max = int(np.ceil(max(WL + t_L, WR + t_R))) + 1
    o = np.arange(x_min, x_max, dtype=np.float64)[:, None, None]
    SL_def = _resample(SL, lambda z0, z1: _inverse_left(o, surface_L[None, :, z0:z1], reach_L[None, :, z0:z1],
                                                        push_L[None, :, z0:z1], t_L), workers)
    SR_def = _resample(SR, lambda z0, z1: _inverse_right(o, surface_R[None, :, z0:z1], reach_R[None, :, z0:z1],
                                                         push_R[None, :, z0:z1], t_R), workers)

    # 6. merge (SR wins where both have tissue) and remove empty x margins
    seg = np.where(SR_def != 0, SR_def, SL_def)
    overlap = int(((SR_def != 0) & (SL_def != 0)).sum())
    cols = np.nonzero((seg != 0).any((1, 2)))[0]
    c0, c1 = cols[0], cols[-1] + 1
    info = dict(x_origin_R=float(x_min + c0 - t_R), contact_shift_vox=contact_shift, start_shift_vox=shift,
                columns_in_contact=int((penetration > 0).sum()), penetration_max_vox=float(penetration.max()),
                columns_fold_clipped=int((clipped & (penetration > 0)).sum()), overlap_voxels=overlap)
    return seg[c0:c1], info, (SL_def[c0:c1], SR_def[c0:c1])


# =============================================================================
# brain wrapper (mm)
# =============================================================================
def collide(halves, compression_mm=COMPRESSION_MM, sigma_mm=SIGMA_MM, stiffness_original=1.0, stiffness_mirror=1.0,
            reference=REFERENCE):
    """Compress the output of rotate_and_mirror.rotate_and_mirror into one whole brain.

    reference   "plane": start at the exact mirror position (compression_mm = 0 keeps the brain width of a plain
                mirror and only absorbs the tissue that crosses the plane); "contact": start at first contact.
    Returns labels, affine (plane frame, overlays the input in world space), info, (SL_deformed, SR_deformed).
    """
    if reference not in ("plane", "contact"):
        raise ValueError("reference must be 'plane' or 'contact'")
    SR, SL, k, vox = halves["SR"], halves["SL"], halves["k"], halves["vox"]
    W = SR.shape[0]
    # mirror position: SL index j at output j + k, SR index i at i + W - k (both planes between W-1 and W)
    start = W - 2 * k if reference == "plane" else None
    seg, info, parts = compress_segmentations(SL, SR, compression=compression_mm / vox, sigma=sigma_mm / vox,
                                              stiffness_left=stiffness_mirror, stiffness_right=stiffness_original,
                                              start_shift=start)
    affine = halves["A_SR"] @ shift_x(info["x_origin_R"])   # the rigid (lateral) part of SR stays in place
    info = dict(compression_mm=compression_mm, sigma_mm=sigma_mm, stiffness_original=stiffness_original,
                stiffness_mirror=stiffness_mirror, reference=reference,
                compression_from_contact_mm=float((info["contact_shift_vox"] - info["start_shift_vox"]) * vox
                                                  + compression_mm),
                columns_in_contact=info["columns_in_contact"],
                penetration_max_mm=info["penetration_max_vox"] * vox,
                columns_fold_clipped=info["columns_fold_clipped"],
                overlap_mm3=info["overlap_voxels"] * vox ** 3)
    return seg, affine, info, parts

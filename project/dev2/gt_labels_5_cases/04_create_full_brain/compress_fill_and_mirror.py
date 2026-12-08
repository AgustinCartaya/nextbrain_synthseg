#!/usr/bin/env python
"""
compress_fill_and_mirror.py -- v7 brain compression (simplified) with medial gap filling, steps 3-5.

step 3  compress   the tissue that crosses the cut plane is pushed back behind it, column by column, with a smooth
                   decay into the hemisphere (the lateral surface never moves).                   (same as v6)
step 4  fill       short background gaps between the medial edge and the white matter are filled with white matter
                   (closes the midline of the corpus callosum after mirroring).                    (new in v7)
step 5  mirror     the filled hemisphere is flipped across the plane and the two halves are merged.  (same as v6)

Why one hemisphere is enough (equivalence with v5)
--------------------------------------------------
v5 pushes the hemisphere and its mirror against each other. With the chosen parameters (start at the mirror position,
stiffness 1:1) and an exact mirror, every column is symmetric: the two halves overlap by twice the tissue that crosses
the plane (2 x overhang) and each half absorbs half of it. The hemisphere is therefore pushed back by exactly its own
overhang, its medial surface ends on the plane, and the deformed mirror is the flip of the deformed hemisphere.
So: compress once, flip, merge. The result is the same as v5 (checked voxel by voxel on the 5 cases).

The deformation (step 3), per column = one line of voxels along x (the plane normal) at a fixed (y, z)
------------------------------------------------------------------------------------------------------
    s        medial surface of the column (edge of its first tissue voxel); the plane is the edge k - 0.5
    push     = max(overhang + compression / 2, 0), overhang = (k - 0.5) - s  (tissue beyond the plane, voxels)
    reach    = min(sigma, column length)  (column length = from s to the lateral surface)
    new x    = x + push * clip(1 - (x - s) / reach, 0, 1)^2      for x >= s     (quadratic decay, 0 at reach)
             = x + push                                            for x <  s     (medial background moves along)
The labels are resampled with nearest neighbour along x (no new label). The inverse of the map is solved exactly
(2nd degree polynomial). The map folds if push > reach / 2: there the push is clipped to 0.49 reach and the
column keeps some tissue beyond the plane; in the merge the hemisphere wins over its mirror (as in v5).

The filling (step 4)
--------------------
Only the columns whose tissue crossed the plane are pushed in step 3, so their medial surface ends on the plane
(x = k). Columns whose tissue stopped short of the plane are not moved: when they are mirrored they leave a background
gap of twice their distance to the plane on the midline. Where that tissue is white matter (corpus callosum) the gap
is an artefact of the hemisphere cut, so it is closed. Per coronal slice (fixed y), for each row (fixed z):
    first    = most medial tissue voxel of the row (last label before only background remains, going from the
               exterior of the brain to the middle), d = first - k = number of background voxels before the edge
    if label(first) in fill_labels and 0 < d < max_dist:  label[k:first] = label(first)
Only background voxels change. With the defaults only white matter (7) is filled, and only gaps < 2 mm (so the
merged gap is < 4 mm): larger gaps are real medial surface (e.g. gyral WM exposed by a missing cortex) and are kept.
Labels: cortex 3, white matter 7, ventricles 50 (fill_labels=(7, 50) also closes the ventricles).

Parameters (see ../v5_brain_compression/collide_parameter_selection.txt and
            ../../fill_gaps_complete_image/ for the filling tests)
----------
    compression_mm = 0    extra approach of the two halves (0 = only the tissue crossing the plane is pushed back;
                          > 0 also pushes the medial surface past the plane, closing the fissure; < 0 pushes less)
    sigma_mm = 80         depth of the decay; 80 mm >= every column (<= 73 mm in the NextBrain cases), i.e. the
                          push spreads over the whole column
    fill_labels = (7,)    labels whose medial gap is filled (white matter)
    fill_max_dist_mm = 2  fill only gaps shorter than this (distance from the edge to the first tissue voxel)

Library
-------
    from rotate_to_plane import label_classes, rotate_to_plane
    from compress_fill_and_mirror import compress, fill_gaps, mirror
    aligned = rotate_to_plane(labels, affine, "right", label_classes())
    compressed, info = compress(aligned)
    filled, fill_mask, fill_info = fill_gaps(compressed, aligned)
    whole, whole_affine = mirror(filled, aligned)
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rotate_to_plane import shift_x

COMPRESSION_MM = 0.0
SIGMA_MM = 80.0
CHUNK_Z = 16                 # z slices per thread in the resampling


def _source_x(o, s, r, c):
    """Source x of output position o for the map x -> x + c * clip(1 - (x - s) / r, 0, 1)^2 (x >= s), x + c (x < s).

        o >= s + r      -> x = o                      (deeper than reach: untouched)
        o <= s + c      -> x = o - c                  (medial of the surface: moves with it)
        otherwise       -> x = s + r - r*u, with c u^2 - r u + e = 0, e = s + r - o, u in [0, 1]
                           u = 2e / (r + sqrt(r^2 - 4ce))   (stable root, also valid for c = 0)
    """
    e = s + r - o
    u = 2.0 * e / (r + np.sqrt(np.maximum(r * r - 4.0 * c * e, 0.0)))
    x = np.where(e <= 0, o, s + r - r * u)
    return np.where(o <= s + c, o - c, x)


# =============================================================================
# step 3: compress the hemisphere behind the plane
# =============================================================================
def compress(aligned, compression_mm=COMPRESSION_MM, sigma_mm=SIGMA_MM, workers=None):
    """Push the tissue beyond the cut plane back behind it. Returns (compressed labels, info).

    aligned: output of rotate_to_plane.rotate_to_plane. The compressed labels are on the same grid and affine.
    """
    H, k, vox = aligned["labels"], aligned["k"], aligned["vox"]
    W, _, Z = H.shape
    workers = workers or min(32, os.cpu_count())

    m = H > 0
    has = m.any(0)
    s = m.argmax(0) - 0.5                                   # medial surface (voxel edge)
    lateral = W - 1 - m[::-1].argmax(0) + 0.5               # lateral surface (fixed)
    del m
    overhang = (k - 0.5) - s
    push = np.where(has, np.maximum(overhang + compression_mm / vox / 2, 0.0), 0.0)
    reach = np.where(has, np.minimum(sigma_mm / vox, lateral - s), 1.0)
    clipped = push > 0.49 * reach                           # would fold: clip
    push = np.minimum(push, 0.49 * reach)

    o = np.arange(W, dtype=np.float64)[:, None, None]

    def do(z0):
        z1 = min(z0 + CHUNK_Z, Z)
        x = _source_x(o, s[None, :, z0:z1], reach[None, :, z0:z1], push[None, :, z0:z1])
        idx = np.floor(x + 0.5).astype(np.int64)
        lab = np.take_along_axis(H[:, :, z0:z1], np.clip(idx, 0, W - 1), axis=0)
        lab[(idx < 0) | (idx >= W)] = 0
        return lab

    with ThreadPoolExecutor(workers) as ex:
        out = np.concatenate(list(ex.map(do, range(0, Z, CHUNK_Z))), axis=2)

    info = dict(compression_mm=compression_mm, sigma_mm=sigma_mm,
                columns_pushed=int((push > 0).sum()), push_max_mm=float(push.max() * vox),
                columns_fold_clipped=int(clipped.sum()),
                beyond_plane_after_mm3=float((out[:k] > 0).sum() * vox ** 3))
    return out, info


# =============================================================================
# step 4: fill the medial gaps of the compressed hemisphere
# =============================================================================
WM, VENTRICLES, CORTEX = 7, 50, 3
FILL_LABELS = (WM,)           # (WM, VENTRICLES) also fills the ventricles
FILL_MAX_DIST_MM = 4.0        # fill only gaps shorter than this


def fill_gaps(compressed, aligned, fill_labels=FILL_LABELS, max_dist_mm=FILL_MAX_DIST_MM):
    """Fill the background between the medial edge (x = k) and the most medial tissue voxel of each row (y, z),
    when that voxel has a label in fill_labels and the gap is shorter than max_dist_mm. See the module doc.

    compressed: output of compress (not modified). Returns (filled labels, bool mask of the filled voxels, info).
    """
    k, vox = aligned["k"], aligned["vox"]
    filled = compressed.copy()
    half = filled[k:]                                            # view: medial edge at index 0
    tissue = half > 0
    has = tissue.any(0)
    first = tissue.argmax(0)                                     # (y, z) most medial tissue voxel = gap length
    del tissue
    label = np.take_along_axis(half, first[None], 0)[0]
    do = has & np.isin(label, fill_labels) & (first > 0) & (first < max_dist_mm / vox)
    x = np.arange(half.shape[0])[:, None, None]
    mask_half = do[None] & (x < first[None])                    # background between the edge and the tissue
    half[mask_half] = np.broadcast_to(label[None], half.shape)[mask_half]
    mask = np.zeros(filled.shape, bool)
    mask[k:] = mask_half

    info = dict(fill_labels=[int(v) for v in fill_labels], fill_max_dist_mm=max_dist_mm,
                rows_filled=int(do.sum()),
                filled_mm3={int(v): float((mask & (filled == v)).sum() * vox ** 3) for v in fill_labels})
    return filled, mask, info


# =============================================================================
# step 5: mirror and merge
# =============================================================================
def mirror(compressed, aligned):
    """Whole brain = compressed hemisphere + its flip across the plane (the hemisphere wins where both have tissue).

    Returns (labels, affine); empty x margins are removed, the affine keeps everything in world space.
    """
    k = aligned["k"]
    W = compressed.shape[0]
    # grid of width 2W with the plane between W-1 and W: hemisphere index i -> W - k + i; mirror = flip of that grid
    half = np.zeros((2 * W,) + compressed.shape[1:], compressed.dtype)
    half[W - k:2 * W - k] = compressed
    whole = np.where(half != 0, half, half[::-1])
    del half
    cols = np.nonzero((whole != 0).any((1, 2)))[0]
    c0, c1 = cols[0], cols[-1] + 1
    affine = aligned["affine"] @ shift_x(c0 - (W - k))
    return np.ascontiguousarray(whole[c0:c1]), affine

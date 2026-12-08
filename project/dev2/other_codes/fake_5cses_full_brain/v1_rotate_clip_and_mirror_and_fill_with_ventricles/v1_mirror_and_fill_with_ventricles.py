#!/usr/bin/env python
"""
v1_mirror_and_fill_with_ventricles.py — fake whole brain from one NextBrain hemisphere label map,
with the ventricles labelled BEFORE mirroring so they stay open.

    conda run -n nxb python v1_mirror_and_fill_with_ventricles.py                 # all cases
    conda run -n nxb python v1_mirror_and_fill_with_ventricles.py --cases 1 4     # some cases
    conda run -n nxb python v1_mirror_and_fill_with_ventricles.py --no-steps      # only final labels
    conda run -n nxb python v1_mirror_and_fill_with_ventricles.py --no-dgm-fallback  # without v0's deep-GM -> 50 rule

This is the full version (saves every intermediate step, QC figures and statistics). The same image
generation, without the extras, is in v1_mirror_and_fill_with_ventricles_explained.py (identical output).
PIPELINE.txt (same folder) describes the approach; this docstring and the comments describe how each step
is implemented.


WHY
===
The NextBrain cases are single hemispheres (cases 1-3 right, 4-5 left). To train a network that sees a whole
brain, we build one by mirroring each hemisphere across the midline. v0 (../v0_mirror_and_fill) did that, but
the inputs only label part of the ventricles (label 50 = anterior horn of the lateral ventricle); the rest of
the ventricular system is background, so the mirroring sealed it off and the seam fill closed part of it with
tissue. v1 adds the ventricles first.


INPUTS
======
- Hemisphere label maps   atlas_subjects/data/outputs/restored_adria/recon_holes_0.2mm_improved/case-N.nii.gz
                          uint16, ~300 NextBrain labels (not lateralized: left and right structures share ids),
                          0.2 mm isotropic, RAS.
- SuperSynth segmentations add_csf_to_labels/data/inputs/supersynth/case-N.nii.gz
                          FreeSurfer labels, 0.4 mm, same world space as the hemispheres.
- Tissue classes          atlas_subjects/data/inputs/mapping_seg7.yaml (groups of NextBrain labels; all 301 labels
                          of the inputs are mapped). Only used to decide "cortex / deep gray matter / other".


STEPS (all done per case, in run_case)
======================================

Step 00  Add the ventricles (in the original hemisphere grid)
         The ventricle part of add_csf_to_labels/combined_approach, imported as is:
         - SuperSynth labels 4/43 (lateral ventricles), 5/44 (inferior lateral), 14 (3rd), 15 (4th) -> one binary
           mask, resampled from 0.4 mm to the 0.2 mm grid (linear interpolation of the mask, threshold 0.5)
         - dilated 0.6 mm with a Euclidean distance transform
         - written as label 50 ONLY where the hemisphere is background, so no tissue label is ever overwritten.

Step 0   Same orientation for every case
         Left hemispheres are flipped along the voxel x axis, so that in every case the medial (cut) side is at
         low x. The affine gets the same flip, so the image keeps its world position.

Step 1   Hemisphere mask = labels > 0 (only saved, for QC).

Step 2   Midsagittal (cut) plane   x = a*y + b*z + c   (in voxel coordinates)
         Key observation: on an intact hemisphere only cortex is exposed on the medial surface. Non-cortical
         tissue on that surface (corpus callosum white matter, thalamus, brainstem, 3rd ventricle) is there
         only because the knife cut it, so it lies on the cutting plane.
         - medial surface: for every (y, z) column, the first tissue voxel along x
         - cut points: the medial-surface voxels whose label is not cortex
         - RANSAC: 2000 random planes through 3 cut points; keep the plane with most points within 1 mm
         - refinement: 5 least-squares fits on the points within 1 mm of the current plane.

Step 3   Straighten: rotate the hemisphere into a frame aligned with the plane
         A rotation whose first axis is the plane normal (pointing lateral). The hemisphere is resampled into
         that frame with nearest neighbour (labels are never interpolated). In the new grid the plane lies
         exactly between two voxel layers; only the lateral side is kept, so tissue that crossed the plane
         (medial cortex pushed over the midline by ex vivo deformation, 0.2-1.6 % of the voxels) is clipped.
         The affine includes the rotation, so the image stays at its true world position (oblique affine).

Step 4   Mirror
         whole brain = [mirror copy, hemisphere] along the plane normal. Because the plane lies between voxel
         layers, the mirror is a pure array flip (no resampling) and the two halves meet exactly on the plane.
         Structures cut by the plane (brainstem, vermis, corpus callosum, 3rd ventricle) become one structure.

Step 5   Closing of the brain mask around the seam
         The cut surface is not perfectly flat, so thin empty gaps remain between the two halves. In a slab
         around the plane, the tissue mask is closed (dilation then erosion, radius 3 mm, with distance
         transforms). Background voxels that become tissue after the closing are gap candidates.

Step 6   Fill the seam gaps with the closest label
         Only candidates within 3 mm of the plane. Each one gets the label of its closest tissue voxel (3D
         Euclidean distance transform with indices), with two exceptions:
         - closest label is cortex -> not filled: the gap is the interhemispheric fissure or a sulcus
         - closest label is deep gray matter -> ventricle (50) (--dgm-fallback, on by default): the thalamus and
           the hypothalamus are the walls of the 3rd ventricle, and the SuperSynth 3rd ventricle is thinner than
           the real gap (without this rule 324-705 mm3 of thalamus/hypothalamus labels per case were pushed into
           the 3rd ventricle).
         The fill of the lateral half is copied, mirrored, to the other half: the result is exactly symmetric.

Step 7   Save
         Reoriented to the closest canonical orientation (RAS, the rotation stays in the affine).


OUTPUTS
=======
data/outputs/labels/case-N.nii.gz                       final whole brain
data/outputs/steps/case-N_00_ventricles_added.nii.gz    voxels set to 50 by step 00 (original grid)
data/outputs/steps/case-N_00_labels_with_ventricles     hemisphere after step 00
data/outputs/steps/case-N_01_hemi_mask                  step 1 (after the flip for left hemispheres)
data/outputs/steps/case-N_02_plane                      1 = cut points, 2 = RANSAC inliers, 3 = fitted plane
data/outputs/steps/case-N_03_hemi_aligned               straightened, clipped hemisphere
data/outputs/steps/case-N_04_mirrored                   whole brain before the seam fill
data/outputs/steps/case-N_05_closed_mask                brain mask with the seam closing
data/outputs/steps/case-N_06_seam_fill                  labels added by step 6
data/outputs/steps/case-N_plane.json                    plane, tilt, clipped and filled volumes, ...
data/outputs/steps/qc/case-N.png                        slices of the result (seam fill: tissue magenta, ventricle cyan)
All step images have their own correct affine, so they overlay with the inputs in world space.


COORDINATES
===========
x, y, z are the voxel axes of the input (RAS: x left->right, y posterior->anterior, z inferior->superior).
The affine A maps voxel indices to world mm. Every geometric change of the array (flip, rotation, mirror) is
expressed as a 4x4 matrix T mapping NEW voxel indices to OLD voxel indices, and the affine is updated as
A_new = A_old @ T. This is why the outputs stay at the correct world position without any registration.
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

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DEV2 = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
IN_DIR = os.path.join(DEV2, "atlas_subjects", "data", "outputs", "restored_adria", "recon_holes_0.2mm_improved")
MAPPING = os.path.join(DEV2, "atlas_subjects", "data", "inputs", "mapping_seg7.yaml")   # tissue classes
LUT = os.path.join(DEV2, "..", "nextbrain_atlas_files", "3dAtlas", "lut.freeview.txt")  # colours, QC only
OUT_STEPS = os.path.join(HERE, "data", "outputs", "steps")
OUT_LABELS = os.path.join(HERE, "data", "outputs", "labels")

CSF_DIR = os.path.join(DEV2, "other_codes", "add_csf_to_labels")
SS_DIR = os.path.join(CSF_DIR, "data", "inputs", "supersynth")   # SuperSynth segs of the same cases (0.4 mm, same world space)

sys.path.insert(0, os.path.join(DEV2, "libraries", "new_nextbrain_utils"))
from nxb_label_mapping import load_groups  # noqa: E402

# ventricle step of the combined approach (it re-exports the supersynth helpers):
#   SS_VENTRICLE_LABELS = (4, 5, 43, 44, 14, 15)   FreeSurfer ventricle labels
#   VENTRICLE_LABEL     = 50                       NextBrain anterior_horn_of_lateral_ventricle, used for all ventricles
#   resample_mask       binary mask -> other grid (linear + 0.5 threshold)
#   dilate_mm_cropped   dilation in mm with a Euclidean distance transform (on a crop, to be fast)
sys.path.insert(0, os.path.join(CSF_DIR, "combined_approach"))
from add_csf_combined import (SS_VENTRICLE_LABELS, VENTRICLE_LABEL, resample_mask,  # noqa: E402
                              dilate_mm_cropped)

# -----------------------------------------------------------------------------
# Parameters
# -----------------------------------------------------------------------------
RIGHT_CASES = (1, 2, 3)          # the others are left hemispheres
RANSAC_THR_MM = 1.0              # plane inlier threshold
RANSAC_ITERS = 2000
SEAM_MM = 3.0                    # slab half-width around the plane where gaps can be filled
CLOSING_MM = 3.0                 # closing radius of the brain mask (step 5)
VENT_DILATE_MM = 0.6             # combined approach default
# v0 rule (default on, --no-dgm-fallback to disable): seam gaps whose nearest tissue is Deep Gray Matter are
# filled with ventricle. The SuperSynth 3rd ventricle is thinner than the real gap between the thalami: without
# this rule 324-705 mm3 of thalamus / hypothalamus labels were extruded into it.
THIRD_VENTRICLE_LABEL = VENTRICLE_LABEL  # 50


# =============================================================================
# step 00: ventricles
# =============================================================================
def add_ventricles(labels, affine, spacing, ss, ss_affine):
    """Ventricle part of add_csf_to_labels/combined_approach.

    labels     hemisphere label map (0.2 mm grid), `affine` its voxel -> world matrix
    ss         SuperSynth segmentation (0.4 mm grid), `ss_affine` its voxel -> world matrix

    1. binary mask of the SuperSynth ventricles (lateral, inferior lateral, 3rd, 4th)
    2. resample_mask: for every voxel of the 0.2 mm grid, find its position in the SuperSynth grid through the
       two affines (both images are in the same world space) and interpolate the mask linearly; >= 0.5 is
       ventricle
    3. dilate_mm_cropped: grow the mask by VENT_DILATE_MM (voxels whose Euclidean distance to the mask, in mm,
       is <= 0.6), to close the small space between the SuperSynth ventricle and the tissue labels
    4. keep only voxels that are background in `labels` (tissue always wins) and write them as 50

    Returns the new labels and the mask of the voxels that were set to 50.
    """
    spacing = tuple(float(s) for s in spacing)
    ss_vent = resample_mask(np.isin(ss, SS_VENTRICLE_LABELS), ss_affine, affine, labels.shape)
    vent = dilate_mm_cropped(ss_vent, VENT_DILATE_MM, spacing) & (labels == 0)
    new = labels.copy()
    new[vent] = VENTRICLE_LABEL
    return new, vent


def log(case, msg):
    print(f"[{time.strftime('%H:%M:%S')}] case-{case}: {msg}", flush=True)


def label_classes():
    """Label ids of the cortex (cerebral + cerebellar gray matter) and of the deep gray matter, from mapping_seg7.

    cortex:     used in step 2 (cortex on the medial surface is NOT a cut point) and in step 6 (gaps next to
                cortex are not filled)
    deep GM:    used in step 6 (gaps next to the thalamus / hypothalamus become ventricle)
    Everything else (white matter, brainstem, cerebellar WM, CSF) is "non-cortical tissue".
    """
    g = load_groups(MAPPING)
    ctx = np.array(sorted(set(g["Gray Matter"]) | set(g["Cerebellum Gray Matter"])))
    dgm = np.array(sorted(g["Deep Gray Matter"]))
    return ctx, dgm


def save(arr, affine, path, dtype=None):
    """Save an intermediate step as NIfTI (qform and sform both set to `affine`)."""
    img = nib.Nifti1Image(arr if dtype is None else arr.astype(dtype), affine)
    img.set_qform(affine, 1)
    img.set_sform(affine, 1)
    nib.save(img, path)


# =============================================================================
# step 2: midsagittal (cut) plane
# =============================================================================
def fit_plane(d, ctx, thr_vox, iters, seed=0):
    """Fit the cut plane  x = a*y + b*z + c  on the non-cortical medial-surface points.

    d        hemisphere labels with the medial side at low x (after step 0)
    ctx      cortical label ids
    thr_vox  inlier distance, in voxels (measured along x)
    iters    number of RANSAC trials

    How:
    1. Medial surface. m = tissue mask. For each (y, z) column, m.argmax(0) is the index of the first True
       value along x, i.e. the first tissue voxel seen from the medial side. Columns without tissue are skipped.
    2. Cut points. Keep the surface voxels whose label is not cortical (see module docstring for why).
    3. The plane is written as a linear system: for each point, [y z 1] @ [a b c] = x
       (P = matrix of [y z 1] rows, X = vector of x).
    4. RANSAC. Each trial picks 3 random points (fixed seed -> reproducible) and solves the 3x3 system exactly
       (skipped if the 3 points are collinear: LinAlgError). The trial plane scores the number of points with
       |x_predicted - x| < thr_vox. The best-scoring plane is kept. RANSAC is used because a plain least-squares
       fit would be pulled by outliers (non-cortical tissue on the surface far from the cut).
    5. Refinement. 5 times: least-squares fit on the current inliers, then recompute the inliers.

    Returns the plane (a, b, c), the cut points and inliers (for the QC overlay), and their counts.
    """
    m = d > 0
    any_ = m.any(0)                        # (y, z) columns that contain tissue
    xm = m.argmax(0)                       # first tissue voxel along x in each column
    ys, zs = np.nonzero(any_)
    xs = xm[ys, zs]                        # medial-surface points (xs, ys, zs)
    cut = ~np.isin(d[xs, ys, zs], ctx)     # non-cortical surface points = cut surface
    P = np.c_[ys[cut], zs[cut], np.ones(cut.sum())].astype(float)
    X = xs[cut].astype(float)

    # RANSAC
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        i = rng.choice(len(X), 3, replace=False)
        try:
            co = np.linalg.solve(P[i], X[i])
        except np.linalg.LinAlgError:      # collinear points: no unique plane
            continue
        n = (np.abs(P @ co - X) < thr_vox).sum()
        if n > best_n:
            best, best_n = co, n
    # least-squares refinement on the inliers
    co = best
    for _ in range(5):
        inl = np.abs(P @ co - X) < thr_vox
        co = np.linalg.lstsq(P[inl], X[inl], rcond=None)[0]
    inl = np.abs(P @ co - X) < thr_vox
    pts = dict(cut=(xs[cut], ys[cut], zs[cut]), inl=(xs[cut][inl], ys[cut][inl], zs[cut][inl]))
    return co, pts, int(cut.sum()), int(inl.sum())


def plane_overlay(shape, co, pts, d):
    """QC image of step 2: 3 = fitted plane (drawn over the tissue columns), 1 = cut points, 2 = RANSAC inliers."""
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
    """Orthonormal frame attached to the plane x = a*y + b*z + c.

    The plane can be written (x - a*y - b*z - c) = 0, so its normal is n = (1, -a, -b), normalized. Since the
    medial side is at low x, n points lateral (away from the midline).
    The second axis is the voxel y axis with its component along n removed (Gram-Schmidt), so it stays as close
    as possible to the original anterior-posterior direction. The third axis is n x e2 (right-handed frame).

    Returns M (3x3, columns = the new axes expressed in old voxel coordinates; a rotation since voxels are
    isotropic) and p0, a point of the plane (y = z = 0 -> x = c).
    A point with frame coordinates q is at old voxel position  u = p0 + M @ q, and q[0] is its signed distance
    to the plane in voxels (> 0 lateral, < 0 beyond the midline).
    """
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
    """Resample the hemisphere into the plane frame (nearest neighbour) and clip what crosses the plane.

    1. Size of the new grid: the 8 corners of the tissue bounding box are expressed in frame coordinates
       (q = M^T (u - p0)); their min / max (+ a margin of 3 voxels) give the extent. Along the normal the grid
       starts AT the plane and goes up to the most lateral tissue (W voxels): everything with q[0] < 0 (beyond
       the midline) is not in the grid, i.e. clipped.
    2. Index -> frame coordinate: new voxel (i, j, k) has q = (i + 0.5, j + qmin_y, k + qmin_z). The 0.5 puts the
       plane exactly between voxel layers: voxel 0 is half a voxel from the plane. This is what makes the mirror
       of step 4 a pure array flip.
    3. scipy.ndimage.affine_transform with order=0 (nearest neighbour): for each new voxel, take the label at old
       position  u = M @ (i, j, k) + offset,  with offset = p0 + M @ (0.5, qmin_y, qmin_z).
    4. T = [[M, offset], [0, 1]] maps new voxel indices to old ones; the caller updates the affine A @ T.
    5. For the statistics, count the tissue voxels with negative signed distance to the plane (the clipped ones),
       in chunks of 64 x-slices to keep the memory low.

    Returns the straightened hemisphere H, T, the number of clipped voxels and of tissue voxels.
    """
    M, p0 = plane_frame(co)
    m = d > 0
    # tissue bounding box (first / last index along each axis)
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
    # signed distance of voxel (x, y, z) to the plane = (x - a*y - b*z - c) / |(1, -a, -b)|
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
def seam_fill(full, W, ctx, dgm, seam_vox, close_vox, dgm_fallback=False):
    """Find the gaps between the two halves near the plane and fill them with the closest label.

    full      whole brain after step 4; the plane is between x = W-1 (mirror side) and x = W (original side)
    seam_vox  only gaps within this distance (voxels) of the plane are filled
    close_vox closing radius (voxels)

    How:
    1. Crop. Work on a slab of L voxels on each side of the plane, with L = seam_vox + close_vox + 2 (the closing
       needs some room beyond the fill slab). The crop is padded in y and z by close_vox + 2 voxels of background,
       so the closing is not affected by the array border.
    2. Closing with distance transforms (much faster than a 3D structuring element of radius 15 voxels):
         dilation  = voxels whose distance to the tissue is <= r
         erosion   = voxels of the dilation whose distance to the outside of the dilation is > r
         closing   = erosion | tissue
       Background voxels inside the closing are holes / gaps narrower than ~2r.
    3. Candidates = closing AND background AND distance to the plane <= seam_vox. In the crop, voxel x has
       signed distance x - L + 0.5 to the plane.
    4. Closest label. distance_transform_edt(~tissue, return_indices=True) gives, for every background voxel,
       the indices of its closest tissue voxel; the candidate takes that voxel's label. Then:
         - closest label is cortex  -> 0 (keep the interhemispheric fissure and the sulci open)
         - closest label is deep GM -> 50 if dgm_fallback (3rd ventricle walls, see module docstring)
    5. Symmetry. The brain is symmetric, but ties in the distance transform could be broken differently on the
       two sides; to keep the result exactly symmetric the fill of the original half (x >= L) is copied, flipped,
       to the mirror half.

    Returns the fill labels and the closed mask, both in the (unpadded) crop of x in [W-L, W+L), and L.
    """
    L = int(seam_vox + close_vox + 2)
    L = min(L, W)
    pad = int(close_vox) + 2
    C = np.pad(full[W - L:W + L], ((0, 0), (pad, pad), (pad, pad)))
    mask = C > 0
    # closing via distance transforms: dilate by r, then erode by r
    dil = ndi.distance_transform_edt(~mask) <= close_vox
    closed = (ndi.distance_transform_edt(dil) > close_vox) | mask
    # candidates: background voxels inside the closing, close enough to the plane
    qx = np.arange(2 * L) - L + 0.5
    slab = (np.abs(qx) <= seam_vox)[:, None, None]
    cand = closed & ~mask & slab
    # label of the closest tissue voxel
    _, inds = ndi.distance_transform_edt(~mask, return_indices=True)
    lbl = np.zeros_like(C)
    lbl[cand] = C[inds[0][cand], inds[1][cand], inds[2][cand]]
    del inds
    lbl[cand & np.isin(lbl, ctx)] = 0
    if dgm_fallback:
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
    """NextBrain colour table as a (65536, 3) uint8 array indexed by label id."""
    col = np.zeros((65536, 3), np.uint8)
    for line in open(LUT):
        p = line.split()
        if len(p) >= 5 and p[0].isdigit():
            col[int(p[0])] = np.clip([int(p[2]), int(p[3]), int(p[4])], 0, 255)
    return col


def qc_png(lab, seam, path, title):
    """4 slices of the final image (2 axial, 2 coronal, around the centre of the brain); seam fill highlighted:
    1 = filled with tissue (magenta), 2 = filled with ventricle (cyan)."""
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
        rgb[sm == 2] = [0, 255, 255]          # seam filled with ventricle (50): cyan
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
def run_case(case, save_steps=True, dgm_fallback=False):
    """Whole pipeline for one case. Variables:
    d       labels (array being transformed)          A       its affine (voxel -> world)
    H       straightened hemisphere                   A_H     its affine
    full    whole brain                               A_full  its affine
    """
    t0 = time.time()
    ctx, dgm = label_classes()
    img = nib.load(os.path.join(IN_DIR, f"case-{case}.nii.gz"))
    d = np.asarray(img.dataobj).astype(np.uint16)
    A = img.affine.copy()
    vox = float(np.mean(img.header.get_zooms()[:3]))     # voxel size in mm (isotropic), to convert mm -> voxels
    right = case in RIGHT_CASES
    stp = lambda name: os.path.join(OUT_STEPS, f"case-{case}_{name}.nii.gz")  # noqa: E731

    # ---- step 00: ventricles (combined approach, SuperSynth) BEFORE mirroring, in the original grid
    ss_img = nib.load(os.path.join(SS_DIR, f"case-{case}.nii.gz"))
    ss = np.rint(np.asarray(ss_img.dataobj)).astype(np.int32)
    n_vent_before = int((d == VENTRICLE_LABEL).sum())
    d, vent = add_ventricles(d, A, img.header.get_zooms()[:3], ss, ss_img.affine)
    n_vent_added = int(vent.sum())
    del ss
    log(case, f"ventricles: {n_vent_before * vox ** 3:.0f} mm3 already labelled (50), "
              f"+{n_vent_added * vox ** 3:.0f} mm3 added from SuperSynth")
    if save_steps:
        save(vent, A, stp("00_ventricles_added"), np.uint8)
        save(d, A, stp("00_labels_with_ventricles"))
    del vent

    # ---- step 0: medial side at low x for every case
    # flip of the x axis: new index i <-> old index (Nx-1-i), i.e. F = [[-1,0,0,Nx-1],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    if not right:
        d = np.ascontiguousarray(d[::-1])
        F = np.eye(4)
        F[0, 0] = -1
        F[0, 3] = d.shape[0] - 1
        A = A @ F

    # ---- step 1: hemisphere mask (QC only)
    if save_steps:
        save((d > 0), A, stp("01_hemi_mask"), np.uint8)
    log(case, f"loaded {d.shape}, {'right' if right else 'left'} hemisphere")

    # ---- step 2: cut plane x = a*y + b*z + c (thresholds converted from mm to voxels)
    co, pts, n_cut, n_inl = fit_plane(d, ctx, RANSAC_THR_MM / vox, RANSAC_ITERS)
    tilt = float(np.degrees(np.arctan(np.hypot(co[0], co[1]))))    # angle between the plane normal and the x axis
    log(case, f"plane x = {co[0]:.4f}*y + {co[1]:.4f}*z + {co[2]:.2f}  tilt {tilt:.2f} deg, "
              f"inliers {n_inl}/{n_cut} ({n_inl / n_cut:.0%})")
    if save_steps:
        save(plane_overlay(d.shape, co, pts, d), A, stp("02_plane"), np.uint8)

    # ---- step 3: straighten (rotate into the plane frame) + clip beyond the plane
    H, T, clipped, n_tissue = align_hemisphere(d, co)
    del d
    A_H = A @ T
    W = H.shape[0]                       # thickness of the hemisphere along the plane normal (voxels)
    log(case, f"aligned hemisphere {H.shape}, clipped {clipped} voxels ({100 * clipped / n_tissue:.3f} %)")
    if save_steps:
        save(H, A_H, stp("03_hemi_aligned"))

    # ---- step 4: mirror. full[0:W] = flipped copy, full[W:2W] = original; plane between W-1 and W.
    # full index k corresponds to H index k - W (for k >= W) -> Tf = translation by -W along x
    full = np.concatenate([H[::-1], H], axis=0)
    del H
    Tf = np.eye(4)
    Tf[0, 3] = -W
    A_full = A_H @ Tf
    if save_steps:
        save(full, A_full, stp("04_mirrored"))
    log(case, f"mirrored {full.shape}")

    # ---- steps 5-6: closing around the seam + fill of the gaps with the closest label
    lbl, closed, L = seam_fill(full, W, ctx, dgm, SEAM_MM / vox, CLOSING_MM / vox, dgm_fallback)
    n_v3 = int((lbl == THIRD_VENTRICLE_LABEL).sum())
    sl = slice(W - L, W + L)             # where the crop returned by seam_fill sits in `full`
    if save_steps:
        cm = (full > 0).astype(np.uint8)
        cm[sl] |= closed.astype(np.uint8)
        save(cm, A_full, stp("05_closed_mask"))
        del cm
        seam = np.zeros_like(full)
        seam[sl] = lbl
        save(seam, A_full, stp("06_seam_fill"))
    n_fill = int((lbl > 0).sum())
    full[sl][lbl > 0] = lbl[lbl > 0]     # full[sl] is a view: this writes into `full`
    log(case, f"seam fill: {n_fill} voxels ({n_fill * vox ** 3:.1f} mm3)")

    # ---- step 7: save in the closest canonical orientation (RAS); the rotation stays in the affine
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
               f"seam fill {n_fill * vox ** 3:.0f} mm3 (tissue magenta, ventricle cyan)")

    # ---- statistics
    stats = dict(case=case, hemisphere="right" if right else "left",
                 plane_working_voxel_space=dict(a=co[0], b=co[1], c=co[2],
                                                note="x = a*y + b*z + c, x flipped for left hemispheres"),
                 tilt_deg=tilt, ransac_points=n_cut, ransac_inliers=n_inl,
                 tissue_voxels=n_tissue, clipped_voxels=clipped, clipped_pct=100 * clipped / n_tissue,
                 seam_filled_voxels=n_fill, seam_filled_mm3=n_fill * vox ** 3,
                 seam_filled_as_ventricle_mm3=n_v3 * vox ** 3,
                 ventricle_already_labelled_mm3=n_vent_before * vox ** 3,
                 ventricle_added_supersynth_mm3=n_vent_added * vox ** 3,
                 dgm_fallback=dgm_fallback,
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
    ap.add_argument("--dgm-fallback", action=argparse.BooleanOptionalAction, default=True,
                    help="v0 rule: seam gaps whose nearest tissue is deep GM are filled with ventricle (50)")
    args = ap.parse_args()
    os.makedirs(OUT_STEPS, exist_ok=True)
    os.makedirs(OUT_LABELS, exist_ok=True)
    # one process per case (each case needs a few GB of RAM)
    with Pool(min(args.workers, len(args.cases))) as p:
        res = p.starmap(run_case, [(c, not args.no_steps, args.dgm_fallback) for c in args.cases])
    for r in res:
        print(f"case-{r['case']}: tilt {r['tilt_deg']:.2f} deg, clipped {r['clipped_pct']:.2f} %, "
              f"ventricles +{r['ventricle_added_supersynth_mm3']:.0f} mm3, seam fill {r['seam_filled_mm3']:.1f} mm3 "
              f"({r['seam_filled_as_ventricle_mm3']:.1f} as ventricle), shape {r['full_shape']}")


if __name__ == "__main__":
    main()

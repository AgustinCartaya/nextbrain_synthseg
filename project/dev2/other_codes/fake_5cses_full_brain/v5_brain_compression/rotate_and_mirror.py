#!/usr/bin/env python
"""
rotate_and_mirror.py -- v5 brain compression, steps 0-3.

From ONE hemisphere label map, build the two halves of a whole brain:
    SR = the original hemisphere, rotated so that its cut (midsagittal) plane is a voxel plane,
    SL = SR flipped across that plane (the fake contralateral hemisphere).
Nothing is clipped: the tissue that crosses the cut plane (midline structures) is kept in both halves, so SR and SL
overlap near the plane. collide.py resolves that overlap by compressing the two halves against each other.

Steps
-----
step 0  orientation   left hemispheres are flipped in x, so the medial (cut) side is always at low x.
                      The affine gets the same flip, so the image keeps its world position.
step 1  cut plane     for every (y, z) column take the first tissue voxel along x (= medial surface). On an intact
                      hemisphere only cortex is exposed medially, so the NON-cortical surface points (corpus callosum,
                      thalamus, brainstem...) are where the knife cut. A plane x = a*y + b*z + c is fitted on them
                      with RANSAC (2000 random 3-point planes, inliers within 1 mm) + 5 least-squares refits.
step 2  align         nearest-neighbour resampling in a frame whose first axis is the plane normal (pointing
                      lateral), so the plane lies exactly between two voxel layers: k-1 | k. The k layers medial of
                      the plane hold the tissue that crosses it.                                       -> SR
step 3  mirror        SL = SR[::-1] (a pure array flip along the normal = reflection across the plane).   -> SL

Coordinates
-----------
Every geometric change is a 4x4 matrix T mapping NEW voxel indices to OLD ones, and the affine is updated as
A_new = A_old @ T. SR and SL are saved with affines that place them where they belong in world space (SL is the
reflection of SR across the plane), so they overlay the input in any viewer. SR and SL share the y and z axes.

Input
-----
Integer label map (0 = background), isotropic voxels, voxel x axis going left -> right (RAS-like, as the NextBrain
cases), and which hemisphere it is ("right" or "left").

Library
-------
    from rotate_and_mirror import label_classes, rotate_and_mirror
    halves = rotate_and_mirror(labels, affine, "right", label_classes())
    halves["SR"], halves["SL"], halves["A_SR"], halves["A_SL"], halves["k"], halves["info"]
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
DEV2 = HERE.parents[2]                                     # .../project/dev2
sys.path.insert(0, str(DEV2 / "libraries/nxb_mappings"))
from nxb_label_mapping import load_groups  # noqa: E402

DEFAULT_MAPPING = DEV2 / "gt_labels_5_cases/src/mapping_seg7.yaml"   # label -> tissue class
RANSAC_THR_MM = 1.0          # a cut point is an inlier if it is within 1 mm (along x) of the plane
RANSAC_ITERS = 2000


# =============================================================================
# helpers
# =============================================================================
def label_classes(mapping=DEFAULT_MAPPING):
    """Cortical labels (Gray Matter + Cerebellum Gray Matter of a seg7-style yaml).

    Cortex is exposed on an intact medial surface, so a cortical surface voxel is NOT a cut point.
    """
    g = load_groups(mapping)
    return np.array(sorted(set(g["Gray Matter"]) | set(g["Cerebellum Gray Matter"])))


def save(arr, affine, path):
    """Save a label map as NIfTI with the given affine (qform = sform)."""
    img = nib.Nifti1Image(arr, affine)
    img.set_qform(affine, 1)
    img.set_sform(affine, 1)
    img.set_data_dtype(arr.dtype)
    nib.save(img, str(path))


def shift_x(t):
    """4x4 translation of t voxels along x."""
    T = np.eye(4)
    T[0, 3] = t
    return T


# =============================================================================
# step 1: cut plane
# =============================================================================
def fit_plane(d, ctx, thr_vox, iters=RANSAC_ITERS, seed=0):
    """Fit x = a*y + b*z + c (voxel units) to the non-cortical medial-surface points of d.

    The medial side must be at low x (step 0). Returns (a, b, c) and a dict with the number of points.
    """
    m = d > 0
    xs_first = m.argmax(0)                       # first tissue voxel along x = medial surface
    ys, zs = np.nonzero(m.any(0))                # (y, z) columns that contain tissue
    xs = xs_first[ys, zs]
    cut = ~np.isin(d[xs, ys, zs], ctx)           # non-cortical surface voxel = knife cut
    P = np.c_[ys[cut], zs[cut], np.ones(cut.sum())].astype(float)
    X = xs[cut].astype(float)

    # RANSAC: plane through 3 random cut points, keep the one with the most inliers (fixed seed = reproducible)
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        i = rng.choice(len(X), 3, replace=False)
        try:
            co = np.linalg.solve(P[i], X[i])
        except np.linalg.LinAlgError:            # collinear sample
            continue
        n = (np.abs(P @ co - X) < thr_vox).sum()
        if n > best_n:
            best, best_n = co, n

    # refinement: least squares on the inliers of the current plane, 5 times
    co = best
    for _ in range(5):
        inl = np.abs(P @ co - X) < thr_vox
        co = np.linalg.lstsq(P[inl], X[inl], rcond=None)[0]
    return co, dict(cut_points=int(len(X)), inliers=int(inl.sum()))


# =============================================================================
# step 2: plane-aligned frame (nothing clipped)
# =============================================================================
def plane_frame(co):
    """Rotation M (columns = new axes, in voxel space) and a point p0 of the plane x = a*y + b*z + c.

    New x = plane normal (1, -a, -b), pointing to the lateral side; new y = voxel y projected on the plane
    (stays close to anterior-posterior); new z = their cross product.
    """
    a, b, c = co
    n = np.array([1.0, -a, -b])
    n /= np.linalg.norm(n)
    ey = np.array([0.0, 1.0, 0.0])
    e2 = ey - ey.dot(n) * n
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(n, e2)
    return np.c_[n, e2, e3], np.array([c, 0.0, 0.0])


def align_hemisphere(d, co, margin=3):
    """Resample d (nearest neighbour) in the plane frame, keeping BOTH sides of the plane.

    Output index i -> plane coordinates q = i + s -> input voxel u = p0 + M q, with s_x = 0.5 - k, so the plane
    (q_x = 0) lies between output layers k-1 and k. Returns H, T (H index -> d index, 4x4) and k.
    """
    M, p0 = plane_frame(co)
    m = d > 0
    # bounding box of the tissue, expressed in plane coordinates -> output size
    bb = np.array([np.nonzero(m.any((1, 2)))[0][[0, -1]],
                   np.nonzero(m.any((0, 2)))[0][[0, -1]],
                   np.nonzero(m.any((0, 1)))[0][[0, -1]]])
    corners = np.array([[bb[0, i], bb[1, j], bb[2, k]]
                        for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    q = (corners - p0) @ M                       # q = M^T (u - p0)
    qmax = np.ceil(q.max(0)) + margin
    qmin = np.floor(q.min(0)) - margin
    k = int(max(-qmin[0], 0))                    # voxel layers medial of the plane
    shape = (k + int(qmax[0]), int(qmax[1] - qmin[1]) + 1, int(qmax[2] - qmin[2]) + 1)
    s = np.array([0.5 - k, qmin[1], qmin[2]])
    offset = p0 + M @ s
    H = ndi.affine_transform(d, M, offset=offset, output_shape=shape, order=0,
                             mode="constant", cval=0, output=d.dtype)
    T = np.eye(4)
    T[:3, :3] = M
    T[:3, 3] = offset
    return H, T, k


# =============================================================================
# steps 0-3
# =============================================================================
def rotate_and_mirror(d, A, hemi, ctx, ransac_thr_mm=RANSAC_THR_MM, ransac_iters=RANSAC_ITERS):
    """Steps 0-3 (arrays in, arrays out).

    d      hemisphere labels (3D integer array), A its 4x4 affine (isotropic voxels)
    hemi   "right" or "left"
    ctx    cortical label ids (see label_classes)

    Returns a dict:
        SR, A_SR   original hemisphere in the plane frame (cut plane between x layers k-1 and k) and its affine
        SL, A_SL   its mirror (SL = SR[::-1]) and the affine that puts it across the plane
        k          number of x layers of SR medial of the plane
        vox        voxel size (mm)
        info       plane parameters and a few numbers (json-friendly)
    """
    if hemi not in ("right", "left"):
        raise ValueError(f"hemi must be 'right' or 'left', got {hemi!r}")
    zooms = np.sqrt((A[:3, :3] ** 2).sum(0))
    if not np.allclose(zooms, zooms[0], rtol=1e-3):
        raise ValueError(f"voxels must be isotropic (the plane rotation assumes it), got {zooms}")
    vox = float(zooms[0])
    d = np.asarray(d)

    # step 0: medial side at low x (RAS input: a left hemisphere has it at high x)
    if hemi == "left":
        d = np.ascontiguousarray(d[::-1])
        F = np.eye(4)
        F[0, 0] = -1
        F[0, 3] = d.shape[0] - 1
        A = A @ F

    # step 1: cut plane
    co, info = fit_plane(d, ctx, ransac_thr_mm / vox, ransac_iters)
    a, b, c = co

    # step 2: align to the plane (nothing clipped)
    SR, T, k = align_hemisphere(d, co)
    A_SR = A @ T

    # step 3: mirror. SR index i has plane coordinate q = i + 0.5 - k; SL index j is SR index W-1-j reflected,
    # q = -(W-1-j + 0.5 - k) = j + (k - W + 0.5), i.e. SL index j sits at SR index j + (2k - W).
    W = SR.shape[0]
    SL = np.ascontiguousarray(SR[::-1])
    A_SL = A_SR @ shift_x(2 * k - W)

    m = SR > 0
    info.update(hemi=hemi, voxel_mm=vox, plane_voxel_space=dict(a=float(a), b=float(b), c=float(c)),
                tilt_deg=float(np.degrees(np.arctan(np.hypot(a, b)))), plane_layer_k=k,
                aligned_shape=list(SR.shape), beyond_plane_mm3=float(m[:k].sum() * vox ** 3))
    return dict(SR=SR, SL=SL, A_SR=A_SR, A_SL=A_SL, k=k, vox=vox, info=info)

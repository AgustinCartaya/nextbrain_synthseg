#!/usr/bin/env python
"""
rotate_and_mirror.py -- steps 0-3 of v5 (brain compression): from ONE hemisphere label map to the two
half brains SR (original) and SL (its mirror), both in the plane-aligned frame, NOTHING clipped.

Same steps as v2_rotate_clip_and_mirror/mirror.py, except step 2: the tissue beyond the cut plane
(midline structures that cross it) is KEPT, as in v3_mirror_org_wins. The two halves therefore overlap
near the plane; resolving that overlap is the job of v1_gpt_irregular_3D.compress_segmentations.

step 0  orientation      left hemispheres are flipped in x, so the medial (cut) side is always at low x.
                         The affine gets the same flip, so the image keeps its world position.
step 1  cut plane        for every (y, z) column take the first tissue voxel along x (= medial surface).
                         On an intact hemisphere only cortex is exposed medially, so the NON-cortical
                         surface points (corpus callosum, thalamus, brainstem...) are where the knife
                         cut. A plane x = a*y + b*z + c is fitted on them with RANSAC + least squares.
step 2  align            nearest-neighbour resampling in a frame whose first axis is the plane normal,
                         so the plane lies exactly between two voxel layers (k-1 | k). The whole
                         hemisphere is kept: the k layers medial of the plane hold the overhanging tissue.
step 3  mirror           SR = aligned hemisphere, SL = SR[::-1] (pure array flip along the normal).
                         SL is the reflection of SR across the plane; its affine places it there in world
                         space, so SR and SL overlay (and overlap at the midline) in any viewer.

Geometry
--------
Every geometric change is a 4x4 matrix T mapping NEW voxel indices to OLD ones, A_new = A_old @ T.
In the aligned frame, index i along x has plane coordinate q = i + sx (voxels, plane at q = 0,
sx = 0.5 - k). SL index j has q = j + sxL with sxL = -(W - 1 + sx), W = SR.shape[0].
SR and SL share the y and z axes (same (y, z) columns), which is what the compression needs.

Library
-------
    from rotate_and_mirror import load_case, rotate_and_mirror
    d, A, hemi = load_case(1)
    r = rotate_and_mirror(d, A, hemi)        # dict: SR, SL, A_SR, A_SL, k (plane index), plane info

Command line (saves the steps of one case)
------------
    conda run -n nxb python rotate_and_mirror.py --case 1
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
DEV2 = HERE.parents[4]                                     # .../project/dev2
sys.path.insert(0, str(DEV2 / "libraries/nxb_mappings"))
from nxb_label_mapping import load_groups  # noqa: E402

IN_DIR = DEV2 / "gt_labels_5_cases/03_labels_cleaning/data/outputs/labels"
DEFAULT_MAPPING = DEV2 / "gt_labels_5_cases/src/mapping_seg7.yaml"
OUT_DIR = HERE / "data"
HEMI = {1: "right", 2: "right", 3: "right", 4: "left", 5: "left"}

RANSAC_THR_MM = 1.0          # plane inlier threshold
RANSAC_ITERS = 2000


# =============================================================================
# io
# =============================================================================
def label_classes(mapping=DEFAULT_MAPPING):
    """Cortical labels (GM + cerebellar GM): exposed on an intact medial surface, so NOT a cut."""
    g = load_groups(mapping)
    return np.array(sorted(set(g["Gray Matter"]) | set(g["Cerebellum Gray Matter"])))


def save(arr, affine, path):
    img = nib.Nifti1Image(arr, affine)
    img.set_qform(affine, 1)
    img.set_sform(affine, 1)
    img.set_data_dtype(arr.dtype)
    nib.save(img, str(path))


def load_case(case):
    img = nib.load(IN_DIR / f"case-{case}.nii.gz")
    return np.asarray(img.dataobj).astype(np.uint16), img.affine.copy(), HEMI[case]


def shift_x(t):
    """4x4 translation along voxel x."""
    T = np.eye(4)
    T[0, 3] = t
    return T


# =============================================================================
# step 1: cut plane (same estimator as v2 / v3 / v4)
# =============================================================================
def fit_plane(d, ctx, thr_vox, iters, seed=0):
    """x = a*y + b*z + c (voxel units) on the non-cortical medial-surface points (medial side at low x)."""
    m = d > 0
    xs_first = m.argmax(0)                       # first tissue voxel along x = medial surface
    ys, zs = np.nonzero(m.any(0))
    xs = xs_first[ys, zs]
    cut = ~np.isin(d[xs, ys, zs], ctx)           # cortex = intact medial cortex, not the cut
    P = np.c_[ys[cut], zs[cut], np.ones(cut.sum())].astype(float)
    X = xs[cut].astype(float)

    rng = np.random.default_rng(seed)            # RANSAC: plane through 3 random points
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
    for _ in range(5):                           # least squares on the inliers
        inl = np.abs(P @ co - X) < thr_vox
        co = np.linalg.lstsq(P[inl], X[inl], rcond=None)[0]
    return co, dict(cut_points=int(len(X)), inliers=int(inl.sum()))


# =============================================================================
# step 2: plane-aligned frame, nothing clipped
# =============================================================================
def plane_frame(co):
    """Rotation M (columns = new axes in voxel space) and a point p0 of the plane.

    First axis = plane normal (1, -a, -b) (lateral = +x); second = voxel y projected on the plane;
    third = their cross product.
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
    """Resample d in the plane frame, keeping BOTH sides of the plane.

    Output index i -> plane coordinates q = i + s -> input voxel u = p0 + M q.
    s_x = 0.5 - k, so the plane (q_x = 0) lies between output index k-1 and k.
    Returns H, T (H index -> d index), k.
    """
    M, p0 = plane_frame(co)
    m = d > 0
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
def rotate_and_mirror(d, A, hemi, ctx=None, ransac_thr_mm=RANSAC_THR_MM, ransac_iters=RANSAC_ITERS):
    """Steps 0-3. Returns a dict with SR, SL (uint16, same shape), their affines and the plane info."""
    if hemi not in ("right", "left"):
        raise ValueError(f"hemi must be 'right' or 'left', got {hemi!r}")
    zooms = np.sqrt((A[:3, :3] ** 2).sum(0))
    if not np.allclose(zooms, zooms[0], rtol=1e-3):
        raise ValueError(f"voxels must be isotropic, got {zooms}")
    vox = float(zooms[0])
    ctx = label_classes() if ctx is None else ctx
    n_tissue_in = int((d > 0).sum())

    # step 0: medial side at low x
    if hemi == "left":
        d = np.ascontiguousarray(d[::-1])
        F = np.eye(4)
        F[0, 0] = -1
        F[0, 3] = d.shape[0] - 1
        A = A @ F

    # step 1: cut plane
    co, info = fit_plane(d, ctx, ransac_thr_mm / vox, ransac_iters)
    a, b, _ = co

    # step 2: align, nothing clipped
    SR, T, k = align_hemisphere(d, co)
    A_SR = A @ T
    W = SR.shape[0]

    # step 3: mirror. SL index j <-> SR index W-1-j reflected across the plane:
    # q_SL(j) = -(W-1-j + sx) = j + sxL  ->  SL index j sits at SR index j + (sxL - sx)
    SL = np.ascontiguousarray(SR[::-1])
    sx = 0.5 - k
    sxL = -(W - 1 + sx)
    A_SL = A_SR @ shift_x(sxL - sx)

    # how much tissue crosses the plane (overhang), from the medial surface of SR
    m = SR > 0
    has = m.any(0)
    first = m.argmax(0)[has]                     # first tissue index per (y, z) column
    over = np.maximum(k - first, 0) * vox        # mm of tissue medial of the plane, per column
    info.update(
        hemi=hemi, voxel_mm=vox, plane_working_voxel_space=dict(a=float(a), b=float(b), c=float(co[2])),
        tilt_deg=float(np.degrees(np.arctan(np.hypot(a, b)))),
        plane_index_k=k, shape=list(SR.shape),
        tissue_voxels_input=n_tissue_in, tissue_voxels_aligned=int(m.sum()),
        beyond_plane_voxels=int(m[:k].sum()), beyond_plane_mm3=float(m[:k].sum() * vox ** 3),
        max_overhang_mm=float(over.max()), p99_overhang_mm=float(np.percentile(over[over > 0], 99))
        if (over > 0).any() else 0.0,
    )
    return dict(SR=SR, SL=SL, A_SR=A_SR, A_SL=A_SL, k=k, sx=sx, sxL=sxL, vox=vox, info=info)


def naive_mirror(r):
    """Both halves pasted at their exact mirror position (plane placement), SR wins where they overlap.

    Only for visual reference (= what v3 does in the aligned frame). Returns (labels, affine).
    """
    SR, SL, k = r["SR"], r["SL"], r["k"]
    W = SR.shape[0]
    # output width 2W, plane between W-1 and W: SR index i -> output i + (W - k), SL index j -> j + k
    full = np.zeros((2 * W, *SR.shape[1:]), SR.dtype)
    full[k:k + W] = SL
    view = full[W - k:2 * W - k]
    np.copyto(view, SR, where=SR > 0)
    return full, r["A_SR"] @ shift_x(-(W - k))


def save_steps(r, prefix):
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    save(r["SR"], r["A_SR"], f"{prefix}_03_SR.nii.gz")
    save(r["SL"], r["A_SL"], f"{prefix}_03_SL.nii.gz")
    full, A = naive_mirror(r)
    save(full, A, f"{prefix}_03_naive_mirror_SR_wins.nii.gz")
    json.dump(r["info"], open(f"{prefix}_plane.json", "w"), indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", type=int, default=1, choices=sorted(HEMI))
    ap.add_argument("--out", default=str(OUT_DIR / "play_parameters" / "steps"))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    d, A, hemi = load_case(a.case)
    r = rotate_and_mirror(d, A, hemi)
    save_steps(r, Path(a.out) / f"case-{a.case}")
    print(json.dumps(r["info"], indent=2))


if __name__ == "__main__":
    main()

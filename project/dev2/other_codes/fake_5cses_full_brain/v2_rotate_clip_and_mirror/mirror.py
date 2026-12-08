#!/usr/bin/env python
"""
mirror.py -- build a fake whole brain from ONE hemisphere label map (NextBrain labels), mirror only.

Same as mirror_and_fill.py WITHOUT the closing / seam fill (steps 4-5): the hemisphere is mirrored
across its midsagittal cut plane and saved as is. Nothing is invented on the seam, so small gaps may
remain there. Works as a command line tool and as a library.

Command line
------------
    conda run -n nxb python mirror.py --i case-1.nii.gz --o case-1_full.nii.gz --hemi right
    conda run -n nxb python mirror.py --i case-4.nii.gz --o case-4_full.nii.gz --hemi left \\
        --steps out/steps                      # also save the intermediate steps in out/steps

Library
-------
    from mirror import run                               # file in, file out
    run("case-1.nii.gz", "case-1_full.nii.gz", hemi="right", steps_dir="out/steps")

    from mirror import label_classes, mirror             # arrays in, arrays out
    ctx = label_classes()
    full, full_affine = mirror(labels, affine, "right", ctx)

Input
-----
A single-hemisphere label map: integer labels (0 = background), ISOTROPIC voxels, RAS-like orientation
(voxel x axis going left -> right, as in the NextBrain cases). --hemi says which hemisphere it is.

Pipeline
--------
step 0  orientation      left hemispheres are flipped in x, so the medial (cut) side is always at low x.
                         The affine gets the same flip, so the image keeps its world position.
step 1  cut plane        for every (y, z) column take the first tissue voxel along x (= medial surface).
                         On an intact hemisphere only cortex is exposed medially, so the NON-cortical
                         surface points (corpus callosum, thalamus, brainstem...) are where the knife
                         cut. A plane x = a*y + b*z + c is fitted on them with RANSAC + least squares.
step 2  align            nearest-neighbour resampling in a frame whose first axis is the plane normal,
                         so the plane lies exactly between two voxel layers. Only the lateral side is
                         kept: tissue beyond the plane is clipped.  -> <name>_02_hemi_aligned
step 3  mirror           [flipped hemisphere | hemisphere] along the normal: a pure array flip.
                         (not saved as a step: it is the final output, up to the reorientation of step 4)
step 4  save             closest canonical orientation (RAS; the plane rotation stays in the affine), uint16.

The <name>_NN_* files are only written when a steps folder is given (<name> = output file name without
.nii/.nii.gz). Every geometric change (flip, rotation, mirror) is a 4x4 matrix T mapping NEW voxel indices
to OLD ones and the affine is updated as A_new = A_old @ T, so all outputs overlay with the input in world
space.

Known limitations: perfectly symmetric brain, the clipped medial tissue is lost, one rigid plane,
nearest-neighbour resampling of a rotated grid gives small staircase artefacts, gaps on the seam are
not filled.
"""
import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
DEV2 = HERE.parents[1]                                 # .../project/dev2
sys.path.insert(0, str(DEV2 / "libraries/nxb_mappings"))
from nxb_label_mapping import load_groups  # noqa: E402

# ---------------------------------------------------------------------------- defaults
DEFAULT_MAPPING = DEV2 / "gt_labels_5_cases/src/mapping_seg7.yaml"   # label -> tissue class
RANSAC_THR_MM = 1.0          # plane inlier threshold
RANSAC_ITERS = 2000


def label_classes(mapping=DEFAULT_MAPPING):
    """Cortical labels (GM + cerebellar GM), from a seg7-style mapping yaml."""
    g = load_groups(mapping)
    return np.array(sorted(set(g["Gray Matter"]) | set(g["Cerebellum Gray Matter"])))


def save(arr, affine, path):
    img = nib.Nifti1Image(arr, affine)
    img.set_qform(affine, 1)
    img.set_sform(affine, 1)
    nib.save(img, path)


# =============================================================================
# step 1: midsagittal (cut) plane
# =============================================================================
def fit_plane(d, ctx, thr_vox, iters, seed=0):
    """Fit x = a*y + b*z + c (voxel units) to the non-cortical medial-surface points.

    The medial side must be at low x (step 0). Returns the coefficients (a, b, c).
    """
    m = d > 0
    xs_first = m.argmax(0)                       # first tissue voxel along x = medial surface
    ys, zs = np.nonzero(m.any(0))                # (y, z) columns that contain tissue
    xs = xs_first[ys, zs]
    cut = ~np.isin(d[xs, ys, zs], ctx)           # cortex = intact medial cortex, not the cut
    P = np.c_[ys[cut], zs[cut], np.ones(cut.sum())].astype(float)
    X = xs[cut].astype(float)

    # RANSAC: plane through 3 random points, keep the one with the most inliers (fixed seed)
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

    # refinement: least squares on the inliers, a few times
    co = best
    for _ in range(5):
        inl = np.abs(P @ co - X) < thr_vox
        co = np.linalg.lstsq(P[inl], X[inl], rcond=None)[0]
    return co


# =============================================================================
# step 2: plane-aligned frame
# =============================================================================
def plane_frame(co):
    """Rotation M (columns = new axes, in voxel space) and a point p0 of the plane.

    First axis = plane normal (1, -a, -b), pointing to the lateral side (+x); second axis = voxel y
    projected on the plane (stays close to anterior-posterior); third = their cross product.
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
    """Resample `d` in the plane frame, keeping only the lateral side of the plane.

    Output index i maps to plane coordinates q = i + s, and to input voxels u = p0 + M q.
    The plane lies at q_x = 0, i.e. between output index -1 and 0 (s_x = 0.5).
    Returns the aligned volume H and the 4x4 transform T (H index -> d index).
    """
    M, p0 = plane_frame(co)
    m = d > 0

    # bounding box of the tissue, expressed in plane coordinates
    bb = np.array([np.nonzero(m.any((1, 2)))[0][[0, -1]],
                   np.nonzero(m.any((0, 2)))[0][[0, -1]],
                   np.nonzero(m.any((0, 1)))[0][[0, -1]]])
    corners = np.array([[bb[0, i], bb[1, j], bb[2, k]]
                        for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    q = (corners - p0) @ M                       # q = M^T (u - p0)
    qmax = np.ceil(q.max(0)) + margin
    qmin = np.floor(q.min(0)) - margin
    W = int(qmax[0])                             # only q_x > 0 (lateral side) is kept
    shape = (W, int(qmax[1] - qmin[1]) + 1, int(qmax[2] - qmin[2]) + 1)
    s = np.array([0.5, qmin[1], qmin[2]])
    offset = p0 + M @ s
    H = ndi.affine_transform(d, M, offset=offset, output_shape=shape, order=0,
                             mode="constant", cval=0, output=d.dtype)
    T = np.eye(4)
    T[:3, :3] = M
    T[:3, 3] = offset
    return H, T


# =============================================================================
# whole pipeline
# =============================================================================
def mirror(d, A, hemi, ctx, ransac_thr_mm=RANSAC_THR_MM, ransac_iters=RANSAC_ITERS, steps_prefix=None):
    """Whole brain from one hemisphere (arrays in, arrays out).

    d             hemisphere labels (3D int array), A its 4x4 affine (isotropic voxels)
    hemi          "right" or "left"
    ctx           cortical label ids (see label_classes)
    steps_prefix  if given (str/Path), the intermediate steps are saved as <steps_prefix>_NN_name.nii.gz
    Returns (full labels, full affine). The image is NOT yet in canonical orientation (run() does that).
    """
    if hemi not in ("right", "left"):
        raise ValueError(f"hemi must be 'right' or 'left', got {hemi!r}")
    zooms = np.sqrt((A[:3, :3] ** 2).sum(0))
    if not np.allclose(zooms, zooms[0], rtol=1e-3):
        raise ValueError(f"voxels must be isotropic (the plane rotation assumes it), got {zooms}")
    vox = float(zooms[0])
    d = np.asarray(d)

    def save_step(arr, affine, name):
        if steps_prefix is not None:
            save(arr, affine, f"{steps_prefix}_{name}.nii.gz")

    # step 0: medial side at low x (RAS input: a left hemisphere has it at high x)
    if hemi == "left":
        d = np.ascontiguousarray(d[::-1])
        F = np.eye(4)
        F[0, 0] = -1
        F[0, 3] = d.shape[0] - 1
        A = A @ F

    # step 1: cut plane
    co = fit_plane(d, ctx, ransac_thr_mm / vox, ransac_iters)

    # step 2: align to the plane
    H, T = align_hemisphere(d, co)
    del d
    A_H = A @ T
    W = H.shape[0]
    save_step(H, A_H, "02_hemi_aligned")

    # step 3: mirror; index j of `full` = index j - W of H for j >= W
    full = np.concatenate([H[::-1], H], axis=0)
    del H
    Tf = np.eye(4)
    Tf[0, 3] = -W
    A_full = A_H @ Tf
    return full, A_full


def run(input_path, output_path, hemi, mapping=DEFAULT_MAPPING, steps_dir=None,
        ransac_thr_mm=RANSAC_THR_MM, ransac_iters=RANSAC_ITERS):
    """File in, file out. Saves the whole brain (closest canonical orientation, uint16) at output_path.

    steps_dir: if given, the intermediate steps are also saved there as <name>_NN_*.nii.gz,
    with <name> = output file name without .nii/.nii.gz.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps_prefix = None
    if steps_dir is not None:
        Path(steps_dir).mkdir(parents=True, exist_ok=True)
        steps_prefix = Path(steps_dir) / output_path.name.removesuffix(".gz").removesuffix(".nii")

    ctx = label_classes(mapping)
    img = nib.load(input_path)
    d = np.asarray(img.dataobj).astype(np.uint16)
    full, A_full = mirror(d, img.affine.copy(), hemi, ctx, ransac_thr_mm=ransac_thr_mm,
                          ransac_iters=ransac_iters, steps_prefix=steps_prefix)

    # step 4: save in the closest canonical orientation
    out = nib.as_closest_canonical(nib.Nifti1Image(full, A_full))
    out.set_data_dtype(np.uint16)
    nib.save(out, output_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--i", required=True, help="input hemisphere label map (.nii / .nii.gz)")
    ap.add_argument("--o", required=True, help="output whole-brain label map (.nii / .nii.gz)")
    ap.add_argument("--hemi", required=True, choices=["right", "left"], help="hemisphere of the input")
    ap.add_argument("--steps", default=None, help="folder where the intermediate steps are saved (default: none)")
    ap.add_argument("--mapping", default=str(DEFAULT_MAPPING),
                    help="yaml with the 'Gray Matter' and 'Cerebellum Gray Matter' groups")
    ap.add_argument("--ransac-thr-mm", type=float, default=RANSAC_THR_MM, help="plane inlier threshold")
    ap.add_argument("--ransac-iters", type=int, default=RANSAC_ITERS)
    a = ap.parse_args()
    run(a.i, a.o, a.hemi, mapping=a.mapping, steps_dir=a.steps,
        ransac_thr_mm=a.ransac_thr_mm, ransac_iters=a.ransac_iters)


if __name__ == "__main__":
    main()

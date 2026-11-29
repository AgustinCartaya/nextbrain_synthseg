#!/usr/bin/env python
"""
Merge the left and right hemispheres produced by split_hemis.py back into one image,
and (optionally) compare the result with the original image.

Inspired by nextbrain_utils/combine_hemis.py (Yael Balbastre): the right image is mapped
into the voxel space of the left image through their affines, and both are pasted into a
common grid. Differences with combine_hemis:
  - works on intensity images (not only label maps): where both hemisphere masks are
    available (extras/mask.{left,right}.nii.gz) they decide which side owns each voxel,
    otherwise the non-zero voxels are used;
  - with --ref, the output grid is the reference (original) image grid instead of the
    union bounding box, so the merged image can be compared voxel-to-voxel.

Outputs (next to the split images):
  <name>.combined.nii.gz        merged image: in the grid of --ref if given (and compared with it),
                                otherwise in the union bounding box of both hemispheres
                                (with uncropped hemispheres this is already the original grid)
  <name>.sides.nii.gz           1 = left, 2 = right (same grid as the combined image)

Example:
  python merge_emis.py --d data/outputs/sub-P0001_ses-3T_T1w_0000 \
                       --ref data/inputs/sub-P0001_ses-3T_T1w_0000.nii.gz
"""

import os
import glob
import argparse
from itertools import product

import numpy as np
import nibabel as nb


def _vox_shift(src_affine, dst_affine, tol=1e-3):
    """Integer voxel offset of src's voxel (0,0,0) in dst voxel space.
    Raises if the two grids are not related by a pure integer translation."""
    src2dst = np.linalg.inv(dst_affine) @ src_affine
    if not np.allclose(src2dst[:3, :3], np.eye(3), atol=tol):
        raise ValueError('Grids differ by more than a translation (rotation/scaling); '
                         'resampling would be needed:\n' + str(src2dst))
    t = src2dst[:3, 3]
    if not np.allclose(t, np.round(t), atol=tol):
        raise ValueError('Grids are shifted by a non-integer number of voxels: ' + str(t))
    return np.round(t).astype(int)


def _bbox_in(img, dst_affine):
    """Min/max voxel corners of img in dst voxel space."""
    corners = np.asarray(list(product([0, 1], [0, 1], [0, 1]))) * (np.asarray(img.shape[:3]) - 1)
    m = np.linalg.inv(dst_affine) @ img.affine
    c = corners @ m[:3, :3].T + m[:3, 3]
    return np.round(c.min(0)).astype(int), np.round(c.max(0)).astype(int)


def _paste(dst, src, offset):
    """dst[offset:offset+src.shape] = src where the source is owned (handles out-of-bounds)."""
    sl_d, sl_s = [], []
    for o, n, N in zip(offset, src.shape, dst.shape):
        a, b = max(o, 0), min(o + n, N)
        sl_d.append(slice(a, b))
        sl_s.append(slice(a - o, b - o))
    return tuple(sl_d), tuple(sl_s)


def merge(left, right, mask_left=None, mask_right=None, ref=None):
    """Return (combined_img, sides_img). If ref is given, output lives in ref's grid,
    otherwise in the union bounding box of both hemispheres (left orientation)."""
    if ref is None:
        lmin, lmax = _bbox_in(left, left.affine)
        rmin, rmax = _bbox_in(right, left.affine)
        bmin = np.minimum(lmin, rmin)
        bmax = np.maximum(lmax, rmax)
        shape = tuple(bmax - bmin + 1)
        shift = np.eye(4)
        shift[:3, 3] = bmin
        affine = left.affine @ shift
        header = left.header.copy()
    else:
        shape = ref.shape[:3]
        affine = ref.affine
        header = ref.header.copy()

    dtype = np.result_type(left.get_data_dtype(), right.get_data_dtype())
    out = np.zeros(shape, dtype=dtype)
    sides = np.zeros(shape, dtype=np.uint8)

    for lab, img, msk in [(1, left, mask_left), (2, right, mask_right)]:
        data = np.asanyarray(img.dataobj).astype(dtype)
        own = (np.asanyarray(msk.dataobj) > 0) if msk is not None else (data != 0)
        d, s = _paste(out, data, _vox_shift(img.affine, affine))
        own = own[s] & (sides[d] == 0)           # first come (left) wins on overlap
        out[d][own] = data[s][own]
        sides[d][own] = lab

    header.set_data_dtype(dtype)
    out_img = nb.Nifti1Image(out, affine, header)
    out_img.header.set_slope_inter(1, 0)
    sh = header.copy()
    sh.set_data_dtype(np.uint8)
    sides_img = nb.Nifti1Image(sides, affine, sh)
    sides_img.header.set_slope_inter(1, 0)
    return out_img, sides_img


def compare(original, combined, sides=None):
    """Voxel-wise comparison of two images on the same grid. Returns a dict."""
    a = np.asanyarray(original.dataobj).astype(np.float64)
    b = np.asanyarray(combined.dataobj).astype(np.float64)
    res = dict(same_shape=a.shape == b.shape,
               same_affine=bool(np.allclose(original.affine, combined.affine, atol=1e-5)))
    if not res['same_shape']:
        return res
    diff = a != b
    res.update(equal=bool(not diff.any()),
               n_voxels=int(a.size),
               n_diff=int(diff.sum()),
               frac_diff=float(diff.mean()),
               n_diff_where_combined_is_zero=int((diff & (b == 0)).sum()))
    if sides is not None:
        inside = np.asanyarray(sides.dataobj) > 0
        res.update(n_inside_mask=int(inside.sum()),
                   n_diff_inside_mask=int((diff & inside).sum()),
                   n_nonzero_outside_mask=int(((a != 0) & ~inside).sum()))
    return res


def _find(d, pattern):
    hits = sorted(glob.glob(os.path.join(d, pattern)))
    return hits[0] if hits else None


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Merge split hemispheres and compare with the original.')
    p.add_argument('--d', required=True, help='Output directory of split_hemis.py for one image.')
    p.add_argument('--ref', default=None, help='Image whose grid the merged image is written in; it is also compared with the result.')
    p.add_argument('--no_masks', action='store_true', help='Ignore extras/mask.*.nii.gz and use non-zero voxels.')
    args = p.parse_args()

    lpath = _find(args.d, '*.left.nii.gz')
    rpath = _find(args.d, '*.right.nii.gz')
    if lpath is None or rpath is None:
        raise FileNotFoundError('No *.left.nii.gz / *.right.nii.gz in ' + args.d)
    name = os.path.basename(lpath)[:-len('.left.nii.gz')]
    L, R = nb.load(lpath), nb.load(rpath)
    mL = mR = None
    if not args.no_masks and os.path.exists(os.path.join(args.d, 'extras', 'mask.left.nii.gz')):
        mL = nb.load(os.path.join(args.d, 'extras', 'mask.left.nii.gz'))
        mR = nb.load(os.path.join(args.d, 'extras', 'mask.right.nii.gz'))

    ref = nb.load(args.ref) if args.ref else None
    comb, sides = merge(L, R, mL, mR, ref=ref)
    out_comb = os.path.join(args.d, name + '.combined.nii.gz')
    out_sides = os.path.join(args.d, name + '.sides.nii.gz')
    nb.save(comb, out_comb)
    nb.save(sides, out_sides)
    print('Saved', out_comb, '(grid of --ref)' if ref is not None else '(union bounding box)')
    print('Saved', out_sides)

    if ref is not None:
        res = compare(ref, comb, sides)
        for k, v in res.items():
            print(f'  {k}: {v}')

#!/usr/bin/env python
"""
Merge a left and a right hemisphere image (from split_hemis.py) into one image.

Both images must share voxel size and orientation; their grids may differ only by an
integer-voxel shift (e.g. when split with --crop). No interpolation is done. The output grid
is the union bounding box of both inputs, which for uncropped hemispheres is the original grid.
Each voxel takes the non-zero value of the hemisphere it comes from (left wins if both are non-zero,
which does not happen with split_hemis.py outputs because the hemisphere masks are disjoint).

Example:
  python merge_emis2.py --l T1.left.nii.gz --r T1.right.nii.gz --o T1.combined.nii.gz
"""

import argparse
from itertools import product

import numpy as np
import nibabel as nb


def _bbox(img, affine):
    """Min/max voxel corners of img in the voxel space of `affine`."""
    corners = np.asarray(list(product([0, 1], [0, 1], [0, 1]))) * (np.asarray(img.shape[:3]) - 1)
    m = np.linalg.inv(affine) @ img.affine
    c = corners @ m[:3, :3].T + m[:3, 3]
    return np.round(c.min(0)).astype(int), np.round(c.max(0)).astype(int)


def _offset(img, affine, tol=1e-3):
    """Integer voxel offset of img's voxel (0,0,0) in the voxel space of `affine`."""
    m = np.linalg.inv(affine) @ img.affine
    if not np.allclose(m[:3, :3], np.eye(3), atol=tol):
        raise ValueError('Left and right grids differ by a rotation/scaling; resampling would be needed.')
    t = m[:3, 3]
    if not np.allclose(t, np.round(t), atol=tol):
        raise ValueError(f'Left and right grids are shifted by a non-integer number of voxels: {t}')
    return np.round(t).astype(int)


def merge(left, right):
    lmin, lmax = _bbox(left, left.affine)
    rmin, rmax = _bbox(right, left.affine)
    bmin, bmax = np.minimum(lmin, rmin), np.maximum(lmax, rmax)
    shift = np.eye(4)
    shift[:3, 3] = bmin
    affine = left.affine @ shift

    dtype = np.result_type(left.get_data_dtype(), right.get_data_dtype())
    out = np.zeros(tuple(bmax - bmin + 1), dtype=dtype)
    for img in (left, right):
        data = np.asanyarray(img.dataobj).astype(dtype)
        o = _offset(img, affine)
        block = out[o[0]:o[0] + data.shape[0], o[1]:o[1] + data.shape[1], o[2]:o[2] + data.shape[2]]
        free = (block == 0) & (data != 0)
        block[free] = data[free]

    header = left.header.copy()
    header.set_data_dtype(dtype)
    img = nb.Nifti1Image(out, affine, header)
    img.header.set_slope_inter(1, 0)
    return img


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Merge left and right hemisphere images into one.')
    p.add_argument('--l', required=True, help='Left hemisphere image.')
    p.add_argument('--r', required=True, help='Right hemisphere image.')
    p.add_argument('--o', required=True, help='Output merged image.')
    args = p.parse_args()

    nb.save(merge(nb.load(args.l), nb.load(args.r)), args.o)
    print('Saved', args.o)

#!/usr/bin/env python
"""Create a centered 1 mm isotropic label map from a (high-res) segmentation.

Pipeline
--------
1. Resample the segmentation to 1 mm iso with one-hot resampling: every label
   is turned into a binary mask, box-filtered with the footprint of a target
   voxel (partial-volume average), linearly interpolated at the 1 mm voxel
   centres, and the label with the highest fraction wins (argmax).
   The 1 mm grid keeps the orientation of the input and covers its full FOV.
2. Compute the center of mass of the foreground (label > 0).
3. Crop (zero-pad where needed) a box of the requested size centred on it.

Usage
-----
CLI:
    python create_1mm_lr.py IN.nii.gz OUT.nii.gz [--size 192,192,192] [--steps-dir DIR]
Python:
    from create_1mm_lr import create_1mm_lr
    create_1mm_lr("in.nii.gz", "out.nii.gz", size=(160, 160, 160), steps_dir="steps/")
"""
import argparse
import json
import os

import nibabel as nib
import numpy as np
from scipy import ndimage

TARGET_RES = 1.0


def _parse_size(size):
    if size is None:
        return (192, 192, 192)
    if isinstance(size, str):
        vals = [int(v) for v in size.replace("x", ",").split(",") if v.strip()]
    elif np.isscalar(size):
        vals = [int(size)]
    else:
        vals = [int(v) for v in size]
    if len(vals) == 1:
        vals = vals * 3
    if len(vals) != 3:
        raise ValueError(f"size must have 1 or 3 values, got {size}")
    return tuple(vals)


def resample_onehot(labels, affine, target_res=TARGET_RES):
    """One-hot resampling of a label volume to an isotropic grid.

    Returns (labels_lr, affine_lr). The new grid shares the input orientation and
    its corner with the input FOV corner, so for integer resolution ratios the
    result is an exact block-wise partial-volume vote.
    """
    zooms = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    ratio = target_res / zooms                      # source voxels per target voxel
    out_shape = tuple(int(np.ceil(s / r)) for s, r in zip(labels.shape, ratio))

    # target voxel i centre in source voxel coordinates: -0.5 + (i + 0.5) * ratio
    offset = -0.5 + 0.5 * ratio
    grids = np.meshgrid(*[np.arange(n) * r + o for n, r, o in zip(out_shape, ratio, offset)],
                        indexing="ij")
    coords = np.stack([g.ravel() for g in grids])

    box = [max(1, int(round(r))) for r in ratio]
    best_val = np.full(out_shape, -1.0, dtype=np.float32)
    best_lab = np.zeros(out_shape, dtype=labels.dtype)
    for lab in np.unique(labels):
        mask = (labels == lab).astype(np.float32)
        if any(b > 1 for b in box):
            mask = ndimage.uniform_filter(mask, size=box, mode="constant")
        vals = ndimage.map_coordinates(mask, coords, order=1, mode="nearest").reshape(out_shape)
        del mask
        better = vals > best_val
        best_val[better] = vals[better]
        best_lab[better] = lab

    scale = np.diag(list(ratio) + [1.0])
    scale[:3, 3] = offset
    affine_lr = affine @ scale
    return best_lab, affine_lr


def center_of_mass(labels):
    """Center of mass (voxel coordinates) of the foreground (label > 0)."""
    fg = labels > 0
    if not fg.any():
        return np.array([(s - 1) / 2 for s in labels.shape], dtype=float)
    return np.array(ndimage.center_of_mass(fg))


def crop_centered(labels, affine, center, size):
    """Crop/zero-pad a `size` box centred on `center` (voxel coords).

    Returns (cropped, affine_cropped, start) where `start` is the index of the
    box origin in the input grid (may be negative when padding).
    """
    size = np.asarray(size)
    start = np.round(np.asarray(center) - (size - 1) / 2).astype(int)
    out = np.zeros(tuple(size), dtype=labels.dtype)
    src_lo = np.maximum(start, 0)
    src_hi = np.minimum(start + size, labels.shape)
    dst_lo = src_lo - start
    dst_hi = dst_lo + (src_hi - src_lo)
    if np.all(src_hi > src_lo):
        out[tuple(slice(a, b) for a, b in zip(dst_lo, dst_hi))] = \
            labels[tuple(slice(a, b) for a, b in zip(src_lo, src_hi))]
    shift = np.eye(4)
    shift[:3, 3] = start
    return out, affine @ shift, start


def _save(data, affine, header, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img = nib.Nifti1Image(data, affine, header)
    img.set_data_dtype(data.dtype)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    nib.save(img, path)


def create_1mm_lr(input_path, output_path, size=None, steps_dir=None, verbose=True):
    size = _parse_size(size)
    img = nib.load(input_path)
    labels = np.asanyarray(img.dataobj)
    if not np.issubdtype(labels.dtype, np.integer):
        labels = np.round(labels).astype(np.int32)
    header = img.header.copy()
    name = os.path.basename(input_path).replace(".nii.gz", "").replace(".nii", "")

    # 1. one-hot resampling to 1 mm iso
    lr, aff_lr = resample_onehot(labels, img.affine)
    # 2. center of mass
    com = center_of_mass(lr)
    # 3. crop
    crop, aff_crop, start = crop_centered(lr, aff_lr, com, size)
    _save(crop, aff_crop, header, output_path)

    fg_total = int((lr > 0).sum())
    fg_kept = int((crop > 0).sum())
    info = {
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(output_path),
        "input_shape": list(labels.shape),
        "input_zooms": [float(z) for z in img.header.get_zooms()[:3]],
        "resampled_shape": list(lr.shape),
        "center_of_mass_vox_1mm": [float(c) for c in com],
        "center_of_mass_ras": [float(c) for c in (aff_lr @ np.append(com, 1))[:3]],
        "crop_size": list(size),
        "crop_start_vox_1mm": [int(s) for s in start],
        "foreground_voxels_1mm": fg_total,
        "foreground_voxels_kept": fg_kept,
        "foreground_fraction_kept": fg_kept / fg_total if fg_total else 1.0,
        "labels_input": [int(v) for v in np.unique(labels)],
        "labels_output": [int(v) for v in np.unique(crop)],
    }

    if steps_dir is not None:
        os.makedirs(steps_dir, exist_ok=True)
        tag = "x".join(map(str, size))
        _save(lr, aff_lr, header, os.path.join(steps_dir, f"{name}_01_resampled_1mm.nii.gz"))
        com_mask = np.zeros(lr.shape, dtype=np.uint8)
        c = np.clip(np.round(com).astype(int), 0, np.array(lr.shape) - 1)
        com_mask[tuple(slice(max(ci - 2, 0), ci + 3) for ci in c)] = 1  # 5x5x5 marker
        _save(com_mask, aff_lr, header, os.path.join(steps_dir, f"{name}_02_center_of_mass.nii.gz"))
        _save(crop, aff_crop, header, os.path.join(steps_dir, f"{name}_03_crop_{tag}.nii.gz"))
        with open(os.path.join(steps_dir, f"{name}_info_{tag}.json"), "w") as f:
            json.dump(info, f, indent=2)

    if verbose:
        print(f"[{name}] {labels.shape} -> {lr.shape} -> {tuple(size)} | "
              f"COM {np.round(com, 1).tolist()} | fg kept {info['foreground_fraction_kept']:.4f}")
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="input segmentation (.nii/.nii.gz)")
    p.add_argument("output", help="output path (.nii.gz)")
    p.add_argument("--size", default="192,192,192", help="output size, e.g. 192,192,192 or 160 (default 192,192,192)")
    p.add_argument("--steps-dir", default=None, help="folder to save intermediate steps")
    a = p.parse_args()
    create_1mm_lr(a.input, a.output, a.size, a.steps_dir)


if __name__ == "__main__":
    main()

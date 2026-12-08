#!/usr/bin/env python3
"""
Step 3 (TODO.txt): add the SuperSynth ventricles to the simplified NextBrain labels.

Same method as the ventricles part of other_codes/add_csf_to_labels/combined_approach
(self-contained here, no dependency on that code):
    1. SuperSynth ventricle labels (4/43, 5/44, 14, 15) -> binary mask, resampled to the label
       grid (linear interpolation + 0.5 threshold).
    2. optionally dilated (--vent-dilate-mm, default 0 mm = no dilation).
    3. pasted on the labels only on background voxels -> label 50.
       If the labels already contain label 50 the case fails, unless --merge-existing is passed:
       then the ventricle mask is the union of the existing label 50 and the SuperSynth mask.

Inputs
------
  03_labels_simplification/data/outputs/<case>.nii.gz       simplified NextBrain labels
  segment_real_mri/data/outputs/<case>/SuperSynth/segmentation_resampled.nii.gz   SuperSynth segmentation

Outputs
-------
  data/outputs/steps/04_ventricles/<case>/{ss_ventricles,ventricles}.nii.gz   intermediate masks
  data/outputs/labels/<case>.nii.gz                                          final labels
  data/outputs/labels/summary.json

Usage
-----
    conda run -n nxb python step3_add_ventricles.py [--jobs 5] [--vent-dilate-mm 0] [--merge-existing]


    ---------- USED COMMAND ----------
    conda run -n nxb python step3_add_ventricles.py --jobs 5 --vent-dilate-mm 0 --merge-existing
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
DEV2 = HERE.parents[1]

SEG_DIR = DEV2 / 'gt_labels_5_cases/01_labels_creation_from_histology/data/outputs/adria/recon_holes_0.2mm_improved'
SS_DIR = HERE / 'segment_real_mri/data/outputs'  # <case>/SuperSynth/segmentation_resampled.nii.gz
STEP_DIR = HERE / 'data/outputs/steps/02_ventricles'
OUT_DIR = HERE / 'data/outputs/labels'
VENTRICLE_LABEL = 50        # NextBrainLabels.yaml: anterior_horn_of_lateral_ventricle
# FreeSurfer: Left/Right-Lateral-Ventricle, Left/Right-Inf-Lat-Vent, 3rd, 4th
SS_VENTRICLE_LABELS = (4, 5, 43, 44, 14, 15)


def resample_mask(mask, src_affine, dst_affine, dst_shape):
    """Resample a binary mask onto another grid (linear + 0.5 threshold)."""
    if not mask.any():
        return np.zeros(dst_shape, bool)
    m = np.linalg.inv(src_affine) @ dst_affine  # dst voxel -> src voxel
    out = ndi.affine_transform(mask.astype(np.float32), m[:3, :3], m[:3, 3],
                               output_shape=dst_shape, order=1, mode='constant', cval=0.0)
    return out >= 0.5


def dilate_mm(mask, r, spacing):
    """Dilate a binary mask by r mm (EDT on a crop around the mask)."""
    if r <= 0 or not mask.any():
        return mask.copy()
    pad = int(np.ceil(r / min(spacing))) + 2
    idx = np.nonzero(mask)
    sl = tuple(slice(max(int(i.min()) - pad, 0), min(int(i.max()) + pad + 1, s))
               for i, s in zip(idx, mask.shape))
    out = np.zeros_like(mask)
    out[sl] = ndi.distance_transform_edt(~mask[sl], sampling=spacing) <= r
    return out


def process_case(seg_path, vent_dilate_mm, merge_existing=False):
    name = seg_path.name
    img = nib.load(seg_path)
    labels = np.asanyarray(img.dataobj)
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    existing = labels == VENTRICLE_LABEL
    if existing.any() and not merge_existing:
        raise ValueError(f'{name}: label {VENTRICLE_LABEL} already present (use --merge-existing to merge)')
    ss_img = nib.load(SS_DIR / name.replace('.nii.gz', '') / 'SuperSynth/segmentation_resampled.nii.gz')
    ss = np.rint(np.asanyarray(ss_img.dataobj)).astype(np.int32)

    ss_vent = resample_mask(np.isin(ss, SS_VENTRICLE_LABELS), ss_img.affine, img.affine, labels.shape)
    vent = (dilate_mm(ss_vent, vent_dilate_mm, spacing) & (labels == 0)) | existing

    new = labels.copy()
    new[vent] = VENTRICLE_LABEL
    nib.save(nib.Nifti1Image(new, img.affine, img.header), OUT_DIR / name)

    sdir = STEP_DIR / name.replace('.nii.gz', '')
    sdir.mkdir(parents=True, exist_ok=True)
    h = img.header.copy()
    h.set_data_dtype(np.uint8)
    for k, m in {'ss_ventricles': ss_vent, 'ventricles': vent}.items():
        nib.save(nib.Nifti1Image(m.astype(np.uint8), img.affine, h), sdir / f'{k}.nii.gz')

    vox = float(np.prod(spacing)) / 1000  # cm3
    return {'case': name.replace('.nii.gz', ''),
            'ss_ventricle_labels_found': sorted(set(np.unique(ss).tolist()) & set(SS_VENTRICLE_LABELS)),
            'ss_ventricle_cm3': float(ss_vent.sum() * vox),
            'existing_ventricle_cm3': float(existing.sum() * vox),
            'ss_ventricle_on_tissue_cm3': float((ss_vent & (labels > 0) & ~existing).sum() * vox),
            'ventricle_cm3': float(vent.sum() * vox)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--jobs', type=int, default=5)
    p.add_argument('--vent-dilate-mm', type=float, default=0.0)
    p.add_argument('--merge-existing', action='store_true',
                   help=f'if label {VENTRICLE_LABEL} is already present, merge it with the SuperSynth ventricles '
                        'instead of failing')
    a = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(SEG_DIR.glob('*.nii.gz'))
    if not files:
        sys.exit(f'no *.nii.gz found in {SEG_DIR}')
    with ProcessPoolExecutor(a.jobs) as ex:
        summary = list(ex.map(process_case, files, [a.vent_dilate_mm] * len(files),
                              [a.merge_existing] * len(files)))
    for s in summary:
        print(f"{s['case']}: ventricles {s['ventricle_cm3']:.2f} cm3 (existing {s['existing_ventricle_cm3']:.2f}, "
              f"SuperSynth {s['ss_ventricle_cm3']:.2f}, "
              f"{s['ss_ventricle_on_tissue_cm3']:.2f} on tissue removed), labels {s['ss_ventricle_labels_found']}")
    with open(OUT_DIR / 'summary.json', 'w') as f:
        json.dump({'vent_dilate_mm': a.vent_dilate_mm, 'merge_existing': a.merge_existing, 'cases': summary}, f, indent=2)


if __name__ == '__main__':
    main()

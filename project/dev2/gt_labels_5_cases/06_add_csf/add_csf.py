#!/usr/bin/env python
"""
add_csf.py -- add the surrounding CSF (label 24) to a complete-brain NextBrain label map.

Steps
    1. cortical mask   voxels of the labels of the CORTEX_GROUPS of the seg7 mapping yaml
                       (dev2/gt_labels_5_cases/src/mapping_seg7.yaml), e.g. ("Gray Matter",
                       "Cerebellum Gray Matter") for the cortex and the cerebellar cortex.
                       CORTEX_GROUPS = None: every non-zero label is cortical, i.e. the CSF is
                       added around the whole brain (current default)
    2. dilate          the cortical mask is dilated by `dilate_mm` (Euclidean distance, in mm)
    3. subtract        the brain mask (every non-zero label, ventricles included) is removed
                       from the dilated cortical mask
    4. CSF             the remaining voxels are the CSF: they get label 24
    5. fill holes      (optional, fill_holes=True by default) background pockets fully enclosed by
                       brain + CSF become CSF, unless more than `max_noncortical_boundary` of their
                       boundary is non-cortical tissue (WM, deep GM, brainstem, ...; the ventricles,
                       label 50, are not counted as non-cortical). Pockets inside WM / deep GM stay
                       background, so the CSF does not touch the WM / deep GM directly.

Only background voxels become CSF, the tissue labels are never changed.

Library
    from add_csf import cortical_labels, add_csf, run
    cortex_labels = cortical_labels(MAPPING)
    new_labels, steps = add_csf(labels, zooms, cortex_labels, dilate_mm=1.0, do_fill_holes=True)
    run("in.nii.gz", "out.nii.gz", MAPPING, steps_dir="steps/")
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

DEV2 = Path(__file__).resolve().parents[2]  # .../project/dev2
sys.path.insert(0, str(DEV2 / "libraries/nxb_mappings"))
from nxb_label_mapping import load_groups  # noqa: E402

CSF_LABEL = 24
DILATE_MM = 1.0  # thickness of the CSF layer around the cortex
MAX_NONCORTICAL_BOUNDARY = 0.5  # step 5: pockets with a larger non-cortical boundary fraction are not filled
VENTRICLE_LABEL = 50
# CORTEX_GROUPS = ("Gray Matter", "Cerebellum Gray Matter")
CORTEX_GROUPS = None  # None: all labels are cortical, the CSF is added around the whole brain, not just the cortex


def cortical_labels(mapping, groups=CORTEX_GROUPS):
    """
    NextBrain labels of the groups `groups` of a seg7-style mapping yaml (the cortical mask).
    groups = None -> returns None, meaning that every non-zero label is cortical.
    """
    if groups is None:
        return None
    g = load_groups(mapping)
    return sorted({lab for k in groups for lab in g[k]})


def fill_holes(brain, csf, noncortical, max_noncortical_boundary=MAX_NONCORTICAL_BOUNDARY):
    """
    Step 5. Background pockets fully enclosed by brain + CSF. Returns (kept, rejected):
    kept      pockets whose boundary is at most `max_noncortical_boundary` non-cortical tissue (-> CSF)
    rejected  the other pockets (stay background)
    """
    holes = ndi.binary_fill_holes(brain | csf) & ~brain & ~csf
    hc, n = ndi.label(holes)
    if n == 0:
        return holes, holes.copy()
    # boundary of each pocket: voxels just outside it, assigned to the pocket they touch
    ring_lab = ndi.grey_dilation(hc, size=(3, 3, 3))
    ring = (hc == 0) & (ring_lab > 0)
    total = np.bincount(ring_lab[ring], minlength=n + 1)
    bad = np.bincount(ring_lab[ring], weights=noncortical[ring], minlength=n + 1)
    frac = bad / np.maximum(total, 1)
    ok = frac <= max_noncortical_boundary
    ok[0] = False
    kept = ok[hc]
    return kept, holes & ~kept


def add_csf(labels, zooms, cortex_labels, dilate_mm=DILATE_MM, do_fill_holes=True,
            max_noncortical_boundary=MAX_NONCORTICAL_BOUNDARY, csf_label=CSF_LABEL,
            ventricle_label=VENTRICLE_LABEL):
    """
    labels         3D integer array (NextBrain labels)
    zooms          voxel size in mm, e.g. img.header.get_zooms()[:3]
    cortex_labels  labels of the cortical mask (see `cortical_labels`); None = every non-zero label
    dilate_mm      dilation radius of the cortical mask, in mm
    do_fill_holes  step 5 on / off
    max_noncortical_boundary  step 5: max fraction of non-cortical tissue on the boundary of a pocket

    Returns (new_labels, steps): steps is a dict of boolean masks with the shape of `labels`:
    "cortex", "cortex_dilated", "brain", "csf_dilation" (step 4), "holes_filled",
    "holes_rejected" (step 5), "csf" (final CSF = csf_dilation + holes_filled).
    """
    # work on the bounding box of the brain, padded so that the dilation never reaches the border
    pad = int(np.ceil(dilate_mm / min(zooms))) + 2
    idx = np.nonzero(labels)
    box = tuple(slice(max(int(i.min()) - pad, 0), min(int(i.max()) + pad + 1, s))
                for i, s in zip(idx, labels.shape))
    lab = labels[box]

    # 1. cortical mask
    cortex = lab > 0 if cortex_labels is None else np.isin(lab, cortex_labels)
    # 2. dilation: voxels closer than dilate_mm to the cortex
    cortex_dilated = ndi.distance_transform_edt(~cortex, sampling=zooms) <= dilate_mm
    # 3. brain mask
    brain = lab > 0
    # 4. CSF = dilated cortex - brain
    csf_dilation = cortex_dilated & ~brain
    # 5. enclosed background pockets -> CSF (unless mostly surrounded by non-cortical tissue)
    if do_fill_holes:
        noncortical = brain & ~cortex & (lab != ventricle_label)
        holes_filled, holes_rejected = fill_holes(brain, csf_dilation, noncortical, max_noncortical_boundary)
    else:
        holes_filled = holes_rejected = np.zeros_like(brain)
    csf = csf_dilation | holes_filled

    new_labels = labels.copy()
    new_labels[box][csf] = csf_label

    steps = {}
    for name, m in [("cortex", cortex), ("cortex_dilated", cortex_dilated), ("brain", brain),
                    ("csf_dilation", csf_dilation), ("holes_filled", holes_filled),
                    ("holes_rejected", holes_rejected), ("csf", csf)]:
        full = np.zeros(labels.shape, dtype=bool)
        full[box] = m
        steps[name] = full
    return new_labels, steps


def run(in_path, out_path, mapping, steps_dir=None, dilate_mm=DILATE_MM, do_fill_holes=True,
        max_noncortical_boundary=MAX_NONCORTICAL_BOUNDARY, csf_label=CSF_LABEL):
    """
    Add the CSF to the label file `in_path` and save it to `out_path` (same grid, affine and dtype).
    If `steps_dir` is given, the step masks are saved there as uint8 <name>_<step>.nii.gz.
    Returns a dict of statistics.
    """
    img = nib.load(str(in_path))
    labels = np.asarray(img.dataobj)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])

    new_labels, steps = add_csf(labels, zooms, cortical_labels(mapping), dilate_mm, do_fill_holes,
                                max_noncortical_boundary, csf_label)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(new_labels, img.affine, img.header), str(out_path))

    name = Path(out_path).name.replace(".nii.gz", "")
    if steps_dir is not None:
        Path(steps_dir).mkdir(parents=True, exist_ok=True)
        for k, m in steps.items():
            h = img.header.copy()
            h.set_data_dtype(np.uint8)
            nib.save(nib.Nifti1Image(m.astype(np.uint8), img.affine, h), str(Path(steps_dir) / f"{name}_{k}.nii.gz"))

    voxel_cm3 = float(np.prod(zooms)) / 1000
    stats = {"case": name, "dilate_mm": dilate_mm, "fill_holes": do_fill_holes,
             "max_noncortical_boundary": max_noncortical_boundary,
             "brain_cm3": round(float(steps["brain"].sum()) * voxel_cm3, 2),
             "cortex_cm3": round(float(steps["cortex"].sum()) * voxel_cm3, 2),
             "csf_dilation_cm3": round(float(steps["csf_dilation"].sum()) * voxel_cm3, 2),
             "holes_filled_cm3": round(float(steps["holes_filled"].sum()) * voxel_cm3, 2),
             "holes_rejected_cm3": round(float(steps["holes_rejected"].sum()) * voxel_cm3, 2),
             "csf_cm3": round(float(steps["csf"].sum()) * voxel_cm3, 2)}
    print(stats, flush=True)
    return stats

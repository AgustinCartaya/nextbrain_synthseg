"""Metrics / plotting helpers for compare_v0_v1.ipynb (fake whole brains: v0 vs v1).

All metrics are computed in the pre-canonical frame of the steps (04_mirrored / 06_seam_fill), where the
midsagittal plane lies exactly between x = W-1 and x = W (full shape x = 2W).
"""
import json
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.path.dirname(HERE)
DEV2 = os.path.abspath(os.path.join(FAKE, "..", ".."))
VERSIONS = {
    "v0": os.path.join(FAKE, "v0_mirror_and_fill", "data", "outputs"),
    "v1": os.path.join(HERE, "data", "outputs"),
}
MAPPING = os.path.join(DEV2, "atlas_subjects", "data", "inputs", "mapping_seg7.yaml")
LUT = os.path.join(DEV2, "..", "nextbrain_atlas_files", "3dAtlas", "lut.freeview.txt")
VENT = 50
SLAB_MM = 3.0

sys.path.insert(0, os.path.join(DEV2, "libraries", "new_nextbrain_utils"))
from nxb_label_mapping import load_groups  # noqa: E402


def classes():
    """label -> class name (seg7 groups; unmapped -> 'Other')."""
    g = load_groups(MAPPING)
    m = {}
    for k, v in g.items():
        for lab in v:
            m.setdefault(int(lab), k)
    return m


def load_step(version, case, step):
    img = nib.load(os.path.join(VERSIONS[version], "steps", f"case-{case}_{step}.nii.gz"))
    return np.asarray(img.dataobj), img.affine


def final_precanonical(version, case):
    """Final labels in the pre-canonical frame = 04_mirrored + 06_seam_fill."""
    full, aff = load_step(version, case, "04_mirrored")
    seam, _ = load_step(version, case, "06_seam_fill")
    full = full.copy()
    full[seam > 0] = seam[seam > 0]
    return full, seam, aff


def case_metrics(version, case, cls=None):
    cls = cls or classes()
    full, seam, aff = final_precanonical(version, case)
    vox = float(np.abs(np.linalg.det(aff[:3, :3])))          # mm3
    vx = float(np.cbrt(vox))
    W = full.shape[0] // 2
    k = int(round(SLAB_MM / vx))
    slab = slice(W - k, W + k)
    st = json.load(open(os.path.join(VERSIONS[version], "steps", f"case-{case}_plane.json")))

    r = dict(version=version, case=case, tilt_deg=st["tilt_deg"], clipped_pct=st["clipped_pct"])
    r["ventricle_total_cm3"] = (full == VENT).sum() * vox / 1000
    r["ventricle_midline_slab_mm3"] = (full[slab] == VENT).sum() * vox
    # seam fill by class
    s = seam[slab]
    labs, n = np.unique(s[s > 0], return_counts=True)
    by = {}
    for lab, c in zip(labs, n):
        name = "Ventricle (50)" if lab == VENT else cls.get(int(lab), "Other")
        by[name] = by.get(name, 0) + c * vox
    r["seam_fill_mm3"] = float(sum(by.values()))
    for name, v in by.items():
        r[f"seam_fill_{name}_mm3"] = float(v)
    # enclosed background (sealed cavities = unlabelled spaces closed off by the mirroring/fill)
    bg = full == 0
    outside = ndi.label(bg)[0]
    border = np.unique(np.concatenate([outside[0].ravel(), outside[-1].ravel(), outside[:, 0].ravel(),
                                       outside[:, -1].ravel(), outside[:, :, 0].ravel(), outside[:, :, -1].ravel()]))
    enclosed = bg & ~np.isin(outside, border[border > 0])
    r["enclosed_bg_total_mm3"] = float(enclosed.sum() * vox)
    r["enclosed_bg_midline_slab_mm3"] = float(enclosed[slab].sum() * vox)
    # ventricular system crossing the midline: 50-voxels touching the plane on both sides
    r["ventricle_on_plane_mm2"] = float(((full[W - 1] == VENT) & (full[W] == VENT)).sum() * vx * vx)
    return r


# ----------------------------------------------------------------------------- plotting
def lut_colors(vent_color=(0, 160, 255)):
    col = np.zeros((65536, 3), np.uint8)
    for line in open(LUT):
        p = line.split()
        if len(p) >= 5 and p[0].isdigit():
            col[int(p[0])] = np.clip([int(p[2]), int(p[3]), int(p[4])], 0, 255)
    col[VENT] = vent_color          # ventricles in blue (the LUT colour is almost black)
    return col


def world_slice(full, aff, world, axis, half_mm=None):
    """2D slice of `full` through world point `world` along `axis` (0 sagittal, 1 coronal, 2 axial)."""
    ijk = np.rint(np.linalg.inv(aff) @ np.r_[world, 1])[:3].astype(int)
    ijk = np.clip(ijk, 0, np.array(full.shape) - 1)
    sl = [slice(None)] * 3
    sl[axis] = ijk[axis]
    im = full[tuple(sl)]
    if half_mm is not None:
        vx = float(np.cbrt(abs(np.linalg.det(aff[:3, :3]))))
        h = int(half_mm / vx)
        other = [a for a in range(3) if a != axis]
        c = [ijk[a] for a in other]
        im = im[max(c[0] - h, 0):c[0] + h, max(c[1] - h, 0):c[1] + h]
    return im.T

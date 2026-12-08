"""
eval_utils.py -- compare the fake whole brains of v2, v3, v4 and v5 (used by evaluate_versions.ipynb).

All versions start from the same hemisphere label maps (gt_labels_5_cases/03_labels_cleaning) but their outputs live
on different grids (v2/v5: rotated plane frame, saved in closest-canonical orientation; v3/v4: padded input grid).
Everything here is therefore done in WORLD space:

label volumes      ratio = volume of the label in the whole brain / (2 x volume in the input hemisphere).
                   1 = the label exists twice with its full volume (original + mirror).
original in place  kept = fraction of the input voxels of a label whose world position has the same label in the
                   output (nearest voxel). 1 = the original hemisphere is untouched.
views              2D slices sampled (nearest neighbour) on a frame aligned with the cut plane of each case
                   (plane from v3, the same RANSAC fit as v2/v4/v5): horizontal axis = plane normal, so the
                   midline is the vertical line x = 0 and the ORIGINAL hemisphere is always on the right of the
                   image (+x = lateral side of the original), the mirror on the left. Slice positions are given in
                   mm from the centroid of the deep gray matter projected on the plane.
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
FAKE = HERE.parent                                            # .../fake_5cses_full_brain
DEV2 = FAKE.parents[1]                                        # .../project/dev2
sys.path.insert(0, str(DEV2 / "libraries/nxb_mappings"))
from nxb_label_mapping import load_groups  # noqa: E402

IN_DIR = DEV2 / "gt_labels_5_cases/03_labels_cleaning/data/outputs/labels"
MAPPING = DEV2 / "gt_labels_5_cases/src/mapping_seg7.yaml"
LUT = DEV2.parent / "nextbrain_atlas_files/3dAtlas/lut.freeview.txt"
PLANES = FAKE / "v3_mirror_org_wins/data/outputs/steps"       # case-N_plane.json (normal, offset in input voxels)
VERSIONS = {
    "v2 clip": FAKE / "v2_rotate_clip_and_mirror/data/outputs/labels",
    "v3 original wins": FAKE / "v3_mirror_org_wins/data/outputs/labels",
    "v4 SDF mean": FAKE / "v4_mirror_sdf_mean/data/outputs/labels",
    "v5 compression": FAKE / "v5_brain_compression/data/labels",
}
CASES = [1, 2, 3, 4, 5]
CHUNK = 10_000_000

# views: name -> (normal axis, offset mm, horizontal axis, h range, vertical axis, v range); axes 0 = plane normal
# (x), 1 = anterior (y), 2 = superior (z), all in mm from the centre
VIEWS = {
    "coronal thalamus": (1, 0, 0, (-60, 60), 2, (-50, 75)),
    "coronal frontal +35 mm": (1, 35, 0, (-60, 60), 2, (-50, 75)),
    "coronal posterior -40 mm": (1, -40, 0, (-60, 60), 2, (-60, 65)),
    "axial thalamus": (2, 0, 0, (-60, 60), 1, (-95, 85)),
    "axial +20 mm": (2, 20, 0, (-60, 60), 1, (-95, 85)),
    "sagittal 1 mm mirror side": (0, -1, 1, (-95, 85), 2, (-60, 75)),
}
ZOOMS = {
    "coronal thalamus": (1, 0, 0, (-20, 20), 2, (-25, 20)),
    "coronal -8 mm (midbrain)": (1, -8, 0, (-20, 20), 2, (-35, 10)),
    "axial thalamus": (2, 0, 0, (-20, 20), 1, (-25, 25)),
    "axial -8 mm": (2, -8, 0, (-20, 20), 1, (-30, 20)),
    "sagittal 1 mm mirror side": (0, -1, 1, (-35, 35), 2, (-40, 30)),
}


# =============================================================================
# labels
# =============================================================================
def label_info():
    """label -> (name, seg7 class)."""
    names = {}
    for line in open(LUT):
        p = line.split()
        if len(p) >= 2 and p[0].isdigit():
            names[int(p[0])] = p[1]
    cls = {}
    for k, v in load_groups(MAPPING).items():
        for lab in v:
            cls.setdefault(int(lab), k)
    return names, cls


def lut_colors():
    col = np.zeros((65536, 3), np.uint8)
    for line in open(LUT):
        p = line.split()
        if len(p) >= 5 and p[0].isdigit():
            col[int(p[0])] = np.clip([int(p[2]), int(p[3]), int(p[4])], 0, 255)
    col[0] = 0
    return col


# =============================================================================
# geometry
# =============================================================================
def load(path):
    img = nib.load(path)
    return np.asarray(img.dataobj), img.affine


def sample(vol, aff, pts):
    """Nearest-neighbour labels of vol at world points pts (..., 3); 0 outside."""
    shp = pts.shape[:-1]
    p = pts.reshape(-1, 3)
    ijk = np.rint(p @ np.linalg.inv(aff)[:3, :3].T + np.linalg.inv(aff)[:3, 3]).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < vol.shape), axis=1)
    out = np.zeros(len(p), vol.dtype)
    out[ok] = vol[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    return out.reshape(shp)


def case_frame(case, d, A, dgm_labels):
    """World frame of the case: centre c on the cut plane and axes E = [normal (lateral of the original),
    anterior, superior]."""
    pl = json.load(open(PLANES / f"case-{case}_plane.json"))
    n = np.asarray(pl["normal"], float)
    n /= np.linalg.norm(n)
    R = A[:3, :3]
    nw = R @ n
    nw /= np.linalg.norm(nw)
    p0 = (A @ np.r_[pl["offset_vox"] * n, 1])[:3]          # a point of the plane n.u = offset
    idx = np.argwhere(np.isin(d, dgm_labels))
    cw = (A @ np.r_[idx.mean(0), 1])[:3]
    c = cw - ((cw - p0) @ nw) * nw
    ea = np.array([0.0, 1.0, 0.0]) - nw[1] * nw
    ea /= np.linalg.norm(ea)
    es = np.cross(nw, ea)
    if es[2] < 0:
        es = -es
    return c, np.stack([nw, ea, es])


def view_points(c, E, view, vox=0.2):
    ax, off, hax, (h0, h1), vax, (v0, v1) = view
    h = np.arange(h0, h1, vox)
    v = np.arange(v0, v1, vox)
    H, V = np.meshgrid(h, v)                                 # image rows = v (vertical), cols = h
    return c + off * E[ax] + H[..., None] * E[hax] + V[..., None] * E[vax]


# =============================================================================
# per case: metrics + slices
# =============================================================================
def evaluate_case(case):
    """Per-label volume ratios, original-in-place fractions and slices for one case (all versions)."""
    names, cls = label_info()
    dgm = np.array([k for k, v in cls.items() if v == "Deep Gray Matter"])
    d, A = load(IN_DIR / f"case-{case}.nii.gz")
    vox3 = abs(np.linalg.det(A[:3, :3]))
    n_in = np.bincount(d.ravel(), minlength=65536).astype(np.int64)
    labels = np.nonzero(n_in[1:])[0] + 1
    c, E = case_frame(case, d, A, dgm)

    # world coordinates of the input tissue voxels (for "original in place")
    idx = np.argwhere(d > 0).astype(np.int32)
    lab_in = d[idx[:, 0], idx[:, 1], idx[:, 2]]

    rows = {"label": labels, "name": [names.get(int(l), "?") for l in labels],
            "class": [cls.get(int(l), "Other") for l in labels], "input_mm3": n_in[labels] * vox3}
    slices = {"input hemisphere": {nm: sample(d, A, view_points(c, E, v)) for nm, v in {**VIEWS, **ZOOMS}.items()}}
    summary = []
    for ver, folder in VERSIONS.items():
        vol, Av = load(folder / f"case-{case}.nii.gz")
        n_out = np.bincount(vol.ravel(), minlength=65536).astype(np.int64)
        same = np.zeros(65536, np.int64)
        for i in range(0, len(idx), CHUNK):
            w = idx[i:i + CHUNK] @ A[:3, :3].T + A[:3, 3]
            s = sample(vol, Av, w)
            li = lab_in[i:i + CHUNK]
            same += np.bincount(li[s == li], minlength=65536)
        ratio = n_out[labels] / (2 * n_in[labels])
        kept = same[labels] / n_in[labels]
        rows[f"ratio {ver}"] = ratio
        rows[f"kept {ver}"] = kept
        summary.append(dict(case=case, version=ver, labels_input=len(labels), labels_lost=int((n_out[labels] == 0).sum()),
                            labels_below_90=int((ratio < 0.9).sum()), labels_below_75=int((ratio < 0.75).sum()),
                            labels_below_50=int((ratio < 0.5).sum()), min_ratio=float(ratio.min()),
                            worst_label=int(labels[ratio.argmin()]),
                            tissue_ratio=float(n_out[1:].sum() / (2 * n_in[1:].sum())),
                            original_kept_pct=float(100 * same.sum() / len(idx)),
                            labels_kept_below_90=int((kept < 0.9).sum())))
        slices[ver] = {nm: sample(vol, Av, view_points(c, E, v)) for nm, v in {**VIEWS, **ZOOMS}.items()}
        del vol
    import pandas as pd
    per_label = pd.DataFrame(rows)
    per_label.insert(0, "case", case)
    return per_label, pd.DataFrame(summary), slices

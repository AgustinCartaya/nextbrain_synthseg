"""Shared helpers: find the paired FastNextBrain segmentations, load + relabel them, metrics.

Label sets
----------
  nxb16         : map_segmentation(seg, "nxb16")  (simplify first, then 16 groups + background)
  nxbsimplified : simplify(seg)  (labels of labels_to_remove.yaml filled with the nearest kept
                  region); every remaining NextBrain label is a structure.
  nxbsupersynth : map_segmentation(seg, "nxbsupersynth")  (simplify first, then SuperSynth ids of the
                  right side for all voxels, claustrum merged into Cerebral-White-Matter); names and
                  colours from SuperSynthWholeLUT.txt without the "Right-" prefix.
Background (label 0) is never a structure.
"""
import glob
import sys
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

LIB = Path("/home/agustin/phd/synthseg_nextbrain/project/dev2/libraries/new_nextbrain_utils")
sys.path.insert(0, str(LIB))
from nxb_label_mapping import is_simplified, load_groups, map_segmentation, simplify  # noqa: E402

BIDS = Path("/home/Data/MRIXFIELDS")
NXB = BIDS / "derivatives/nextbrain"
LUT_TSV = NXB / "desc-nextbrain_dseg.tsv"
LUT_CASE = NXB / "sub-P0001/ses-3T/anat/T1w/source_data/lut.txt"   # same indices in every case
FIELDS = ["3T", "7T"]
CONTRASTS = ["T1w", "T2w", "FLAIR"]
LABELSETS = ["nxb16", "nxbsimplified", "nxbsupersynth"]
SS_LUT = Path("/home/agustin/phd/synthseg_nextbrain/project/dev2/libraries/nextbrain-utils/nextbrain_utils/lut/SuperSynthWholeLUT.txt")


def read_ss_lut():
    """{label: (name without Left-/Right-, '#rrggbb')} of SuperSynthWholeLUT.txt."""
    import re
    lut = {}
    for line in open(SS_LUT):
        f = line.split()
        if len(f) >= 5 and f[0].isdigit():
            lut[int(f[0])] = (re.sub(r"^(Left|Right)-", "", f[1]), "#%02x%02x%02x" % tuple(int(x) for x in f[2:5]))
    return lut


def seg_path(sub, field, contrast):
    return NXB / sub / f"ses-{field}" / "anat" / contrast / f"{sub}_ses-{field}_acq-{contrast}_desc-nextbrain_dseg.nii.gz"


def image_path(sub, field, contrast):
    return BIDS / "rawdata" / sub / f"ses-{field}" / "anat" / f"{sub}_ses-{field}_{contrast}.nii.gz"


def comparisons():
    """[(comparison, type, (field_a, contrast_a), (field_b, contrast_b))] in report order."""
    out = []
    for f in FIELDS:
        for a, b in combinations(CONTRASTS, 2):
            out.append((f"{f} {a} vs {b}", "across_contrast", (f, a), (f, b)))
    for c in CONTRASTS:
        out.append((f"{c} 3T vs 7T", "across_field", ("3T", c), ("7T", c)))
    return out


def list_pairs():
    """DataFrame with one row per available pair (both segmentations exist)."""
    available = set()
    for p in glob.glob(str(NXB / "sub-*/ses-*/anat/*/sub-*_desc-nextbrain_dseg.nii.gz")):
        parts = Path(p).parts
        available.add((parts[-5], parts[-4][4:], parts[-2]))
    subs = sorted({s for s, _, _ in available})
    rows = []
    for comp, ctype, A, B in comparisons():
        for s in subs:
            if (s, *A) in available and (s, *B) in available:
                rows.append(dict(comparison=comp, type=ctype, cohort="P" if s.startswith("sub-P") else "R",
                                 subject=s, field_a=A[0], contrast_a=A[1], field_b=B[0], contrast_b=B[1]))
    return pd.DataFrame(rows)


def structure_names(labelset):
    """{label: name} of the structures (background excluded)."""
    if labelset == "nxb16":
        return {i: n for i, n in enumerate(load_groups("nxb16")) if i > 0}
    if labelset == "nxbsupersynth":    # labels the mapping can produce (right-side ids, no claustrum)
        lut = read_ss_lut()
        names = set(load_groups("nxbsupersynth")) - {"Claustrum"}
        ids = {}
        for l, (n, _) in sorted(lut.items()):
            if n in names and (n not in ids or l >= 40):   # right-side id when the class has two
                ids[n] = l
        return {l: n for n, l in sorted(ids.items(), key=lambda x: x[1])}
    # names: per-case lut.txt (FastNextBrain output) first, desc-nextbrain_dseg.tsv for the rest.
    # The TSV has wrong names for some labels (e.g. 846 = white_matter_of_the_cerebellum in lut.txt,
    # "white_matter_of_hindbrain" in the TSV). Label 3 is the whole cerebral cortex (FastNextBrain does
    # not parcellate it; the TSV calls it "frontal_pole"). Duplicated names get their label id appended.
    lut = pd.read_csv(LUT_TSV, sep="\t")
    names = {int(i): n for i, n in zip(lut["index"], lut["name"]) if i > 0}
    for line in open(LUT_CASE):
        f = line.split()
        if len(f) >= 2 and f[0].isdigit() and int(f[0]) > 0:
            names[int(f[0])] = f[1]
    names[3] = "cerebral_cortex"
    dup = pd.Series(names).duplicated(keep=False)
    return {l: (f"{n} ({l})" if dup[l] else n) for l, n in names.items()}


def structure_colors(labelset):
    """{label: '#rrggbb'} for plotting."""
    if labelset == "nxbsupersynth":
        return {l: c for l, (_, c) in read_ss_lut().items()}
    if labelset == "nxbsimplified":
        lut = pd.read_csv(LUT_TSV, sep="\t")
        import matplotlib.colors as mcolors   # a few LUT entries are malformed (e.g. '#28140b4'): grey
        return {int(i): (c if mcolors.is_color_like(c) else "#808080") for i, c in zip(lut["index"], lut["color"])}
    import matplotlib
    cmap = matplotlib.colormaps["tab20"]
    return {i: matplotlib.colors.to_hex(cmap(i % 20)) for i in range(17)}


def load_seg(sub, field, contrast, labelset):
    """Load a FastNextBrain segmentation and relabel it. Returns (int32 array, voxel volume mm3)."""
    img = nib.load(seg_path(sub, field, contrast))
    seg = np.rint(np.asarray(img.dataobj)).astype(np.int64)
    zooms = img.header.get_zooms()[:3]
    if labelset == "nxb16":
        out = map_segmentation(seg, "nxb16", unknown="error", zooms=zooms)
    elif labelset == "nxbsupersynth":
        out = map_segmentation(seg, "nxbsupersynth", unknown="error", zooms=zooms)
    elif labelset == "nxbsimplified":
        out = seg if is_simplified(seg) else simplify(seg, zooms)
    else:
        raise ValueError(labelset)
    return np.asarray(out, dtype=np.int32), float(np.prod(zooms))


# Fixed anatomical order of the SuperSynth structures, shared by
# evaluate_fastnexbrain_segmentation_paired_data (nxbsupersynth) and evaluate_supersynth_segmentation_pared_data
# so their tables line up row by row: first the 18 structures both evaluate, then the SuperSynth-only ones.
# summarize.py uses it only when every structure of a table is in this list (not for nxb16 / nxbsimplified,
# which stay ranked by mean Dice).
STRUCTURE_ORDER = [
    "Cerebral-White-Matter", "Cerebral-Cortex", "Cerebellum-White-Matter", "Cerebellum-Cortex", "Thalamus",
    "Caudate", "Putamen", "Pallidum", "Brain-Stem", "Hippocampus", "Amygdala", "Accumbens-area",
    "Optic-Chiasm", "HypoThal-noMB", "Fornix", "MammillaryBody", "Basal-Forebrain", "SeptalNuc",
    # SuperSynth only (no nxbsupersynth class)
    "Lateral-Ventricle", "Inf-Lat-Vent", "3rd-Ventricle", "4th-Ventricle", "CSF", "WM-hypointensities", "Lesion",
]


def structure_order(names):
    """STRUCTURE_ORDER restricted to `names` if all of them are in it, else None (= rank by Dice)."""
    names = set(names)
    return [n for n in STRUCTURE_ORDER if n in names] if names <= set(STRUCTURE_ORDER) else None


def pair_metrics(a, b, voxel_mm3, labels):
    """Per-structure Dice and volumes (ml) between two label maps on the same grid.

    Returns a DataFrame with one row per label in `labels` that is present in a or b.
    """
    K = int(max(a.max(), b.max(), max(labels))) + 1
    va = np.bincount(a.ravel(), minlength=K)
    vb = np.bincount(b.ravel(), minlength=K)
    same = a == b
    inter = np.bincount(a[same], minlength=K)
    rows = []
    for l in labels:
        if va[l] == 0 and vb[l] == 0:
            continue
        vol_a = va[l] * voxel_mm3 / 1000.0
        vol_b = vb[l] * voxel_mm3 / 1000.0
        rows.append(dict(label=l, dice=2.0 * inter[l] / (va[l] + vb[l]),
                         vol_a_ml=vol_a, vol_b_ml=vol_b, vol_diff_ml=vol_b - vol_a,
                         abs_vol_diff_ml=abs(vol_b - vol_a),
                         rel_vol_diff_pct=100.0 * abs(vol_b - vol_a) / ((vol_a + vol_b) / 2.0)))
    return pd.DataFrame(rows)


def icc_a1(x, y):
    """ICC(A,1) (= Shrout & Fleiss ICC(2,1)): two-way random, absolute agreement, single rater.

    x, y: measurements of the same n subjects by the two 'raters' (segmentations A and B).
    """
    Y = np.column_stack([x, y]).astype(float)
    Y = Y[~np.isnan(Y).any(axis=1)]
    n, k = Y.shape
    if n < 3:
        return np.nan
    gm = Y.mean()
    ssr = k * ((Y.mean(axis=1) - gm) ** 2).sum()
    ssc = n * ((Y.mean(axis=0) - gm) ** 2).sum()
    sse = ((Y - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return (msr - mse) / den if den > 0 else np.nan


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or x[ok].std() == 0 or y[ok].std() == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])

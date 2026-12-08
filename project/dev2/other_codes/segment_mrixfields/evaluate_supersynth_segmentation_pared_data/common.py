"""Shared helpers: find the paired SuperSynth segmentations, load + relabel them, metrics.

Label set
---------
  supersynth : SuperSynth segmentation on the 0.5 mm release grid (acq-<C>_desc-supersynth_dseg),
               hemispheres combined with SuperSynthWholeLUT.txt: "Left-X" and "Right-X" become one
               structure "X" (its label = the smaller of the two ids, e.g. Thalamus = 10 + 49 -> 10).
               Only brain labels are evaluated: the non-brain SAMSEG-CHARM labels (>= 900: artery,
               vein, bone, skin, ...) are set to background. Labels without a side (3rd-Ventricle,
               Brain-Stem, CSF, ...) are kept as they are. A label missing from the LUT raises an error.
Background (label 0) is never a structure.
"""
import glob
import re
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

BIDS = Path("/home/Data/MRIXFIELDS")
SS = BIDS / "derivatives/supersynth"
LUT_FILE = Path("/home/agustin/phd/synthseg_nextbrain/project/dev2/libraries/nextbrain-utils/nextbrain_utils/lut/SuperSynthWholeLUT.txt")
NON_BRAIN_MIN = 900          # SAMSEG-CHARM non-brain labels start at 901
FIELDS = ["3T", "7T"]
CONTRASTS = ["T1w", "T2w", "FLAIR"]
LABELSETS = ["supersynth"]


def seg_path(sub, field, contrast):
    return SS / sub / f"ses-{field}" / "anat" / f"{sub}_ses-{field}_acq-{contrast}_desc-supersynth_dseg.nii.gz"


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
    pat = re.compile(r"(sub-[^_]+)_ses-([^_]+)_acq-([^_]+)_desc-supersynth_dseg\.nii\.gz$")
    for p in glob.glob(str(SS / "sub-*/ses-*/anat/sub-*_acq-*_desc-supersynth_dseg.nii.gz")):
        m = pat.search(Path(p).name)
        if m:
            available.add(m.groups())
    subs = sorted({s for s, _, _ in available})
    rows = []
    for comp, ctype, A, B in comparisons():
        for s in subs:
            if (s, *A) in available and (s, *B) in available:
                rows.append(dict(comparison=comp, type=ctype, cohort="P" if s.startswith("sub-P") else "R",
                                 subject=s, field_a=A[0], contrast_a=A[1], field_b=B[0], contrast_b=B[1]))
    return pd.DataFrame(rows)


@lru_cache(None)
def read_lut():
    """{label: (name, '#rrggbb')} of SuperSynthWholeLUT.txt."""
    lut = {}
    for line in open(LUT_FILE):
        f = line.split()
        if len(f) >= 5 and f[0].isdigit():
            lut[int(f[0])] = (f[1], "#%02x%02x%02x" % tuple(int(x) for x in f[2:5]))
    return lut


@lru_cache(None)
def hemisphere_merge():
    """(lut array original label -> combined label, {combined label: name}).

    Left-X / Right-X -> X with label min(id_left, id_right); non-brain labels (>= 900) -> 0.
    """
    lut = read_lut()
    groups = {}
    for l, (name, _) in lut.items():
        if l == 0 or l >= NON_BRAIN_MIN:
            continue
        groups.setdefault(re.sub(r"^(Left|Right)-", "", name), []).append(l)
    table = np.full(max(lut) + 1, -1, dtype=np.int32)      # -1 = not in the LUT
    table[0] = 0
    table[[l for l in lut if l >= NON_BRAIN_MIN]] = 0
    names = {}
    for name, ls in groups.items():
        table[ls] = min(ls)
        names[min(ls)] = name
    return table, dict(sorted(names.items()))


def structure_names(labelset="supersynth"):
    """{label: name} of the structures (background excluded)."""
    return hemisphere_merge()[1]


def structure_colors(labelset="supersynth"):
    """{label: '#rrggbb'} for plotting (colour of the combined label in the LUT)."""
    return {l: c for l, (_, c) in read_lut().items()}


def load_seg(sub, field, contrast, labelset="supersynth"):
    """Load a SuperSynth segmentation and combine the hemispheres. Returns (int32 array, voxel volume mm3)."""
    img = nib.load(seg_path(sub, field, contrast))
    seg = np.rint(np.asarray(img.dataobj)).astype(np.int64)
    table = hemisphere_merge()[0]
    if seg.max() >= len(table) or (table[np.unique(seg)] < 0).any():
        bad = [int(l) for l in np.unique(seg) if l >= len(table) or table[l] < 0]
        raise ValueError(f"{seg_path(sub, field, contrast)}: labels not in {LUT_FILE.name}: {bad}")
    return table[seg].astype(np.int32), float(np.prod(img.header.get_zooms()[:3]))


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

import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results_visual.ipynb"     # models/nxb16/evaluation_emis/mrixfields/nextbrain_nxb16
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# nxb16 per hemisphere vs NextBrain on MRIxFields 3T and 7T: visual check of `results_summary.md`

Same notebook as `models/nxb16/evaluation/mrixfields/nextbrain_nxb16/results_visual.ipynb` (the
**reference evaluation**: whole image, ensemble of the 5 folds), but for the **hemisphere pipeline**: every
image split into left/right hemispheres (`data_shared/test/mrixfields/images_emis/split_all.sh`), each half
predicted with nxb16 **fold 0** (`predictions_emis/fold_0/predict_hemis.sh`), and the halves merged back
(`merge_hemis.sh` → `predictions_emis/fold_0/complete_images/`). Here "nxb16 prediction" means this merged
prediction. Section 10 compares it with the reference evaluation case by case.

Each section shows one finding of `results_summary.md`, first as numbers (from `results/*.csv`), then on
real images: **image | NextBrain (mapped to nxb16) | nxb16 prediction | disagreement**.

- NextBrain segmentations: the mapped copies in `data_shared/test/mrixfields/segmentations/nextbrain_nxb16/`
  (written by the reference evaluation with `--cache_gt`, identical to `map_segmentation(seg, "nxb16")`); the original NextBrain labels are read from
  `data_shared/test/mrixfields/segmentations/nextbrain/` to name the structures involved.
- Sections 1–2 (numbers, confusion matrices) cover **3T and 7T**. The image sections 3–8 use **3T**; section 9
  shows the same checks on **7T** images.
- Kernel: conda env `nxb`.
""")

code(r'''
import sys, re
from pathlib import Path
from functools import partial
from multiprocessing import Pool
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.patches import Patch
from IPython.display import display

HERE = Path.cwd()                      # models/nxb16/evaluation_emis/mrixfields/nextbrain_nxb16
TRAIN = HERE.parents[4]                # fixed_tree_training
RES = HERE / "results"
CACHE = TRAIN / "data_shared/test/mrixfields/segmentations/nextbrain_nxb16"
PRED = TRAIN / "models/nxb16/predictions_emis/fold_0/complete_images"          # merged hemisphere predictions
PRED_WHOLE = TRAIN / "models/nxb16/predictions/mrixfields"                     # reference: whole image, 5 folds
RES_WHOLE = TRAIN / "models/nxb16/evaluation/mrixfields/nextbrain_nxb16/results"
IMG = TRAIN / "data_shared/test/mrixfields/images"
NBRAW = TRAIN / "data_shared/test/mrixfields/segmentations/nextbrain"
NB_LUT = TRAIN.parents[1] / "libraries/nextbrain-utils/nextbrain_utils/lut/NextBrainLUT.txt"
FIELD = "3T"
CONTRASTS = ["T1w", "FLAIR", "T2w"]
CCOL = {"T1w": "#2a78d6", "FLAIR": "#eb6834", "T2w": "#1baf7a"}   # fixed identity colors
assert PRED.exists() and CACHE.exists(), "run from evaluation_emis/mrixfields/nextbrain_nxb16"

FIELDS = ["3T", "7T"]
per_case_all = pd.read_csv(RES / "per_case.csv")
per_case_mean_all = pd.read_csv(RES / "per_case_mean.csv").assign(group=lambda x: x.subject.str[4])
summ_all = pd.read_csv(RES / "summary_contrast_field.csv")
# FIELD-only views used by the 3T image sections
per_case = per_case_all[per_case_all.field == FIELD]; per_case_mean = per_case_mean_all; summ = summ_all
per_case_mean = per_case_mean[per_case_mean.field == FIELD]; per_case_mean = per_case_mean[per_case_mean.field == FIELD]
summ = summ[summ.field == FIELD]
STRUCT = per_case.drop_duplicates("label").set_index("label").structure.sort_index()   # 1..16
SHORT = {1: "WM", 2: "GM", 3: "Cb WM", 4: "Cb GM", 5: "Caudate+Acc", 6: "Putamen", 7: "Thal white",
         8: "Thal gray", 9: "Pallidum", 10: "SN/STN/RN", 11: "BS gray nuc", 12: "BS white nuc",
         13: "Hypoth gray", 14: "Hypoth white", 15: "Cb other", 16: "Hippo WM"}

# NextBrain LUT: id -> name
NB_NAMES = {}
for line in NB_LUT.read_text().splitlines():
    p = line.split()
    if len(p) >= 2 and p[0].isdigit():
        NB_NAMES[int(p[0])] = p[1]

# 17-label colormap (0 transparent)
LAB_COLORS = ["#000000", "#f5f5f5", "#c0603a", "#dcf8a4", "#e6a33c", "#7abadc", "#ec0db0", "#00a050",
              "#00d8ff", "#0c30ff", "#ffd700", "#a020f0", "#ffb6c1", "#ff4500", "#7fff00", "#556b2f", "#40e0d0"]
LAB_CMAP = ListedColormap(LAB_COLORS); LAB_NORM = BoundaryNorm(np.arange(-0.5, 17.5), 17)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "font.size": 9})
display(per_case_mean_all.groupby(["field", "contrast"]).size().unstack().rename_axis(None, axis=1))
''')

code(r'''
# ---------- loading and plotting helpers ----------
def canon(img):
    return nib.as_closest_canonical(img)          # RAS: x=L->R, y=P->A, z=I->S

def load_case(contrast, case, raw=False, field=None):
    """image (float), NextBrain nxb16 (uint8), prediction (uint8)[, original NextBrain labels]"""
    FIELD = field or case.split("_ses-")[1].split("_")[0]
    im = canon(nib.load(IMG / contrast / FIELD / f"{case}_0000.nii.gz"))
    d = dict(contrast=contrast, case=case, zooms=im.header.get_zooms()[:3],
             img=np.asanyarray(im.dataobj).astype(np.float32),
             gt=np.asanyarray(canon(nib.load(CACHE / contrast / FIELD / f"{case}_0000.nii.gz")).dataobj).astype(np.uint8),
             pred=np.asanyarray(canon(nib.load(PRED / contrast / FIELD / f"{case}.nii.gz")).dataobj).astype(np.uint8))
    if raw:
        d["raw"] = np.asanyarray(canon(nib.load(NBRAW / contrast / FIELD / f"{case}_0000.nii.gz")).dataobj).astype(np.int32)
    m = d["gt"] > 0
    d["lo"], d["hi"] = np.percentile(d["img"][m], [1, 99.5]) if m.any() else np.percentile(d["img"], [1, 99.5])
    return d

def take(vol, axis, idx):
    s = np.take(vol, idx, axis=axis)
    return np.rot90(s)                            # anterior/superior up

def centroid(mask):
    return [int(round(c)) for c in np.argwhere(mask).mean(0)]

def crop_box(mask, axis, margin_mm=15, zooms=(0.5,) * 3):
    """bounding box (in the rotated 2D slice) of `mask` projected along `axis`, with a margin"""
    proj = np.rot90(mask.any(axis=axis))
    r, c = np.where(proj)
    other = [a for a in range(3) if a != axis]
    mr, mc = int(margin_mm / zooms[other[1]]), int(margin_mm / zooms[other[0]])
    return (max(r.min() - mr, 0), r.max() + mr, max(c.min() - mc, 0), c.max() + mc)

def show_row(axs, d, axis, idx, box=None, err="labels", title=True):
    """image | NextBrain | nxb16 | disagreement (err='labels': gt != pred, 'tissue': extra/missing brain)"""
    im, gt, pr = (take(d[k], axis, idx) for k in ("img", "gt", "pred"))
    if box: sl = (slice(box[0], box[1]), slice(box[2], box[3])); im, gt, pr = im[sl], gt[sl], pr[sl]
    for a in axs:
        a.imshow(im, cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none"); a.set_xticks([]); a.set_yticks([])
    for a, s in ((axs[1], gt), (axs[2], pr)):
        a.imshow(np.ma.masked_equal(s, 0), cmap=LAB_CMAP, norm=LAB_NORM, alpha=0.55, interpolation="none")
    if err == "labels":
        e = np.ma.masked_where(gt == pr, np.ones_like(gt))
        axs[3].imshow(e, cmap=ListedColormap(["#e0115f"]), alpha=0.7, interpolation="none")
        t3 = "disagreement (any label)"
    else:
        e = np.zeros(gt.shape); e[(pr > 0) & (gt == 0)] = 1; e[(pr == 0) & (gt > 0)] = 2
        axs[3].imshow(np.ma.masked_equal(e, 0), cmap=ListedColormap(["#e0115f", "#1c5cab"]),
                      vmin=1, vmax=2, alpha=0.75, interpolation="none")
        t3 = "red: tissue only in nxb16\nblue: tissue only in NextBrain"
    if title:
        for a, t in zip(axs, (f"{d['contrast']}  {d['case']}", "NextBrain → nxb16", "nxb16 prediction", t3)):
            a.set_title(t, fontsize=8)

def label_legend(fig, labels, **kw):
    fig.legend(handles=[Patch(color=LAB_COLORS[l], label=f"{l} {SHORT[l]}") for l in labels],
               loc="lower center", ncol=min(len(labels), 8), frameon=False, fontsize=8, **kw)

def raw_breakdown(d, mask, top=8):
    """original NextBrain labels inside `mask`: share of voxels and mL"""
    v = d["raw"][mask]; ids, n = np.unique(v, return_counts=True); o = np.argsort(-n)[:top]
    ml = np.prod(d["zooms"]) / 1000
    return pd.DataFrame({"nextbrain_label": ids[o], "name": [NB_NAMES.get(int(i), "?") for i in ids[o]],
                         "mL": (n[o] * ml).round(2), "share_%": (100 * n[o] / n.sum()).round(1)})
''')

md("""
## 1. Overall Dice per contrast and field

Per-case Dice averaged over the 16 structures. Subjects `sub-P*` and `sub-R*` are plotted separately.
The `R` subjects are different people at 3T and 7T. Only the 20 `P` subjects were scanned at both field strengths
(paired plot below).
""")

code(r'''
pcm = per_case_mean.assign(group=per_case_mean.subject.str[4])
fig, axes = plt.subplots(1, 2, figsize=(14, 3.6), sharey=True)
rng = np.random.default_rng(0)
for ax, fld in zip(axes, FIELDS):
  q = per_case_mean_all[per_case_mean_all.field == fld]
  for i, c in enumerate(CONTRASTS):
    for j, (g, mk) in enumerate((("R", "o"), ("P", "D"))):
        v = q[(q.contrast == c) & (q.group == g)].dice.values
        x = i + (j - 0.5) * 0.36 + rng.uniform(-0.1, 0.1, len(v))
        ax.scatter(x, v, s=12 if g == "R" else 22, marker=mk, color=CCOL[c], alpha=0.55 if g == "R" else 0.95,
                   edgecolor="white", linewidth=0.5)
        ax.plot([i + (j - 0.5) * 0.36 - 0.15, i + (j - 0.5) * 0.36 + 0.15], [np.median(v)] * 2, color="#333", lw=2)
        ax.text(i + (j - 0.5) * 0.36, 0.08, f"{g}\nn={len(v)}\nmed {np.median(v):.3f}", ha="center", fontsize=7.5, color="#444")
  ax.set_xticks(range(3)); ax.set_xticklabels(CONTRASTS); ax.set_ylim(0, 0.75)
  ax.set_title(f"{fld}: per-case Dice; left = sub-R*, right = sub-P*; bar = median")
  ax.grid(axis="y", color="#ddd", lw=0.6)
axes[0].set_ylabel("Dice, mean of 16 structures"); plt.tight_layout(); plt.show()
display(per_case_mean_all.groupby(["field", "contrast", "group"]).dice.describe()[["count", "mean", "std", "min", "50%", "max"]].round(3).unstack(0))
''')

md("""
**What we see.** T1w and FLAIR are tight (most cases 0.58–0.68) and `R`/`P` behave the same. T2w is still the
lowest and most variable contrast, but less than with the whole-image prediction: the `sub-R*` T2w median is
0.553 at 3T (0.494 whole), and the worst case is 0.255 (0.152 whole). The 20 `sub-P*` T2w cases are
close to their T1w (median 0.619 at 3T). The worst cases are shown in section 7.
""")

code(r'''
# same subject at 3T and 7T (sub-P* only)
w = per_case_mean_all[per_case_mean_all.group == "P"].pivot_table(index=["subject", "contrast"], columns="field", values="dice").dropna()
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for a, c in zip(axs, CONTRASTS):
    t = w.xs(c, level="contrast")
    for _, r in t.iterrows():
        a.plot([0, 1], [r["3T"], r["7T"]], color=CCOL[c], alpha=0.5, lw=1, marker="o", ms=4)
    dd = t["7T"] - t["3T"]
    a.set_title(f"{c}: 7T − 3T = {dd.mean():+.3f} ± {dd.std():.3f}  ({(dd > 0).sum()}/{len(dd)} up)")
    a.set_xticks([0, 1]); a.set_xticklabels(["3T", "7T"]); a.set_xlim(-0.3, 1.3); a.grid(axis="y", color="#ddd", lw=0.6)
axs[0].set_ylabel("Dice, mean of 16 structures"); plt.tight_layout(); plt.show()
''')

md("""
**What we see (7T).** T1w 7T is again the best and tightest condition. For the same 20 `P` subjects, 7T is slightly
better than 3T on T1w (+0.016, 18/20 up) and FLAIR (+0.015, 17/20 up) and **lower on T2w for every one of the 20
subjects** (−0.028), as in the reference evaluation.
""")

md("""
## 2. Per-structure Dice and volume bias

Columns: contrast × field. Left: mean Dice (darker = better). Right: median relative volume difference
(prediction − NextBrain) / NextBrain; red = nxb16 larger, blue = nxb16 smaller (clipped at ±100 %).
""")

code(r'''
COLS = [(c, f) for c in CONTRASTS for f in FIELDS]
sa = summ_all[summ_all.label > 0]
dice = sa.pivot(index="label", columns=["contrast", "field"], values="dice_mean")[COLS]
vol = sa.pivot(index="label", columns=["contrast", "field"], values="rel_vol_diff_pct_median")[COLS]
ylab = [f"{l} {SHORT[l]}" for l in dice.index]
fig, axs = plt.subplots(1, 2, figsize=(14, 6.2))
im0 = axs[0].imshow(dice.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
im1 = axs[1].imshow(vol.values.clip(-100, 100), cmap="RdBu_r", norm=TwoSlopeNorm(0, -100, 100), aspect="auto")
for a, M, fmt in ((axs[0], dice.values, "{:.2f}"), (axs[1], vol.values, "{:+.0f}%")):
    a.set_xticks(range(len(COLS))); a.set_xticklabels([f"{c}\n{f}" for c, f in COLS]); a.set_yticks(range(16)); a.set_yticklabels(ylab)
    for k in (1.5, 3.5): a.axvline(k, color="white", lw=3)
    for (r, c), v in np.ndenumerate(M):
        dark = (a is axs[0] and v > 0.6) or (a is axs[1] and abs(v) > 60)
        a.text(c, r, fmt.format(v), ha="center", va="center", fontsize=7.5, color="white" if dark else "#222")
axs[1].set_yticklabels([])
axs[0].set_title("mean Dice"); axs[1].set_title("median volume difference vs NextBrain")
fig.colorbar(im0, ax=axs[0], shrink=0.6); fig.colorbar(im1, ax=axs[1], shrink=0.6, label="%")
plt.tight_layout(); plt.show()
''')

md("""
### Where does each NextBrain structure go? (confusion matrices over all cases, 3T and 7T)

Row = NextBrain label, column = nxb16 label, each row normalized to 100 % (the diagonal is the
fraction of that NextBrain structure that nxb16 labels the same). Computed once from the
predictions and the cached mapped NextBrain segmentations, then saved to `results/confusion_<field>.npz`.
""")

code(r'''
def conf_case(item):
    c, f, case = item
    gt = np.asanyarray(nib.load(CACHE / c / f / f"{case}_0000.nii.gz").dataobj).astype(np.int64)
    pr = np.asanyarray(nib.load(PRED / c / f / f"{case}.nii.gz").dataobj).astype(np.int64)
    return c, np.bincount(gt.ravel() * 17 + pr.ravel(), minlength=289).reshape(17, 17)

CONF_ALL = {}
for fld in FIELDS:
    conf_file = RES / f"confusion_{fld}.npz"
    if conf_file.exists():
        CONF_ALL[fld] = dict(np.load(conf_file)); continue
    q = per_case_mean_all[per_case_mean_all.field == fld]
    conf = {c: np.zeros((17, 17), np.int64) for c in CONTRASTS}
    with Pool(48) as pool:
        for c, m in pool.imap_unordered(conf_case, [(r.contrast, fld, r.case) for r in q.itertuples()], chunksize=2):
            conf[c] += m
    np.savez(conf_file, **conf); CONF_ALL[fld] = conf
CONF = CONF_ALL[FIELD]

fig, axes = plt.subplots(2, 3, figsize=(16, 11.2))
for (fld, c), a in zip([(f, c) for f in FIELDS for c in CONTRASTS], axes.ravel()):
    M = CONF_ALL[fld][c].astype(float); M = 100 * M / M.sum(1, keepdims=True)
    a.imshow(M, cmap="Blues", vmin=0, vmax=100)
    for (r, k), v in np.ndenumerate(M):
        if v >= 3: a.text(k, r, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="white" if v > 55 else "#222")
    names = ["0 bg"] + [f"{l} {SHORT[l]}" for l in range(1, 17)]
    a.set_xticks(range(17)); a.set_xticklabels(range(17), fontsize=7); a.set_yticks(range(17))
    a.set_yticklabels(names if c == CONTRASTS[0] else range(17), fontsize=7)
    a.set_xlabel("nxb16 label"); a.set_title(f"{c} {fld}: NextBrain row → nxb16 column (% of row)")
    if c == CONTRASTS[0]: a.set_ylabel("NextBrain label")
plt.tight_layout(); plt.show()
''')

md("""
**What we see** (each row says where the NextBrain structure ends up in nxb16; percentages quoted for 3T, with
the reference evaluation's value in parentheses where it changed):
- Large structures are mostly on the diagonal (WM, GM, cerebellum 82–95 % on T1w/FLAIR), as in the reference.
- **Column 1 (WM)** still takes 8–25 % of the deep gray structures, a bit less than before for SN/STN/RN
  (25 % vs 30 % on T1w) and gray hypothalamus.
- **Thalamus:** 25 % (30 %) of NextBrain *gray* thalamus becomes nxb16 *white* thalamus on T1w, 36 % (41 %) on FLAIR.
- **Brainstem:** gray and white brainstem nuclei are still exchanged in about a third of the voxels (section 5).
- **White hypothalamus → WM** drops to 22 % (45 %) on T1w and 36 % (74 %) on T2w: the hemisphere pipeline
  finds more of the white hypothalamus, which sits at the midline. Cerebellar other → cerebellum WM (70–89 %) and
  hippocampal WM → GM (46–72 %) do not change.
- **T2w:** 20 % (28 %) of NextBrain WM becomes GM, and the WM diagonal rises to 76 % (65 %).
- **Row 0 → column 5:** on T1w and FLAIR nxb16 now puts ~6–7 mL of NextBrain background into the caudate in
  every case (2–3 mL before). These are the lateral ventricles (section 6).
""")

md("""
## 3. Representative subject (median Dice) in the three contrasts

A `sub-P*` subject with all three contrasts whose per-case Dice is closest to each contrast's median.
Mid-axial, mid-coronal and mid-sagittal slices through the center of the brain.
""")

code(r'''
wide = pcm.pivot_table(index="subject", columns="contrast", values="dice").dropna()
med = pcm.groupby("contrast").dice.median()
score = ((wide[CONTRASTS] - med[CONTRASTS]).abs()).sum(axis=1)
REP = score[score.index.str.startswith("sub-P")].idxmin()
print("representative subject:", REP, wide.loc[REP].round(3).to_dict(), " medians:", med.round(3).to_dict())
REP_CASES = {c: load_case(c, f"{REP}_ses-{FIELD}_{c}", raw=True) for c in CONTRASTS}
''')

code(r'''
for c in CONTRASTS:
    d = REP_CASES[c]; cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(3, 4, figsize=(13, 10.5))
    for row, axis in enumerate((2, 1, 0)):              # axial, coronal, sagittal
        show_row(axs[row], d, axis, cen[axis], box=crop_box(d["gt"] > 0, axis, 5, d["zooms"]), title=(row == 0))
    label_legend(fig, range(1, 17)); plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.show()
''')

md("""
**What we see.** On T1w/FLAIR the two segmentations look alike apart from the pial surface, the brainstem, the
small structures and **the frontal horns of the lateral ventricles, which nxb16 now fills with caudate**
(new compared with the whole-image prediction, section 6). On T2w the lateral ventricles are filled with
tissue labels, as in the reference evaluation. No seam or gap is visible at the midline where the two
hemispheres were joined.
""")

md("""
## 4. Finding: the nxb16 brain is larger than NextBrain's (mostly gray matter)

Disagreement column: **red** = labeled as tissue by nxb16 but background by NextBrain, **blue** = the opposite.
The table says which *original* NextBrain labels sit under the red voxels (label 0 = outside the brain
in NextBrain; ventricle labels map to background in nxb16).
""")

code(r'''
rows = []
for c in CONTRASTS:
    t = per_case[per_case.contrast == c].groupby("case")[["vol_gt_ml", "vol_pred_ml"]].sum()
    rows.append(dict(contrast=c, nextbrain_mL=t.vol_gt_ml.mean(), nxb16_mL=t.vol_pred_ml.mean(),
                     diff_pct_mean=(100 * (t.vol_pred_ml - t.vol_gt_ml) / t.vol_gt_ml).mean(),
                     diff_pct_std=(100 * (t.vol_pred_ml - t.vol_gt_ml) / t.vol_gt_ml).std()))
print("Sum of the 16 structures (whole labeled brain), mean over 3T cases:")
display(pd.DataFrame(rows).round(1))

for c in CONTRASTS:
    d = REP_CASES[c]; cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.8))
    for row, axis in enumerate((2, 1)):
        show_row(axs[row], d, axis, cen[axis], box=crop_box(d["gt"] > 0, axis, 5, d["zooms"]), err="tissue", title=(row == 0))
    plt.tight_layout(); plt.show()
    extra = (d["pred"] > 0) & (d["gt"] == 0)
    print(f"{c}: {extra.sum() * np.prod(d['zooms']) / 1000:.0f} mL tissue only in nxb16; original NextBrain labels there:")
    display(raw_breakdown(d, extra, top=6))
    print("...and the nxb16 labels it gets:",
          {SHORT[l]: f"{100 * n / extra.sum():.0f}%" for l, n in zip(*np.unique(d["pred"][extra], return_counts=True)) if n / extra.sum() > 0.02})
''')

md("""
**What we see.**
- As in the reference evaluation, 100 % of the extra tissue sits on NextBrain label **0 (Unknown)**: NextBrain
  gives CSF no label, so "extra tissue" = voxels NextBrain considers CSF/outside. The labeled brain is about as large
  as with the whole-image prediction (mean over cases: T1w +15 %, FLAIR +11 %, T2w +25 % vs NextBrain, within 1 % of the
  reference evaluation).
- **T1w / FLAIR:** a thin rim along the pial surface and in sulci (mostly GM), **plus the frontal horns of the
  lateral ventricles**, labeled caudate. With the whole-image prediction the ventricles were empty on T1w/FLAIR.
- **T2w:** the same rim plus the lateral ventricles filled with tissue labels (mostly GM and caudate), as before.
""")

md("""
## 5. Finding: gray vs white brainstem nuclei (and thalamus) split differently

Crops centered on the brainstem (labels 11 + 12) and on the thalamus (7 + 8) of the representative subject.
The first table lists the original NextBrain labels of the voxels that NextBrain maps to *white
brainstem nuclei* (12) but nxb16 calls *gray brainstem nuclei* (11).
""")

code(r'''
def zoom_fig(d, labels, title, margin=12):
    m = np.isin(d["gt"], labels) | np.isin(d["pred"], labels); cen = centroid(np.isin(d["gt"], labels))
    fig, axs = plt.subplots(3, 4, figsize=(12, 9.5))
    for row, axis in enumerate((0, 1, 2)):          # sagittal, coronal, axial
        show_row(axs[row], d, axis, cen[axis], box=crop_box(m, axis, margin, d["zooms"]), title=(row == 0))
    fig.suptitle(title, y=1.0); label_legend(fig, sorted(set(labels) | {1, 2, 3, 4, 10, 13, 14})); plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.show()

for c in CONTRASTS:
    d = REP_CASES[c]
    zoom_fig(d, [11, 12], f"{c}: brainstem (11 gray nuclei, 12 white nuclei)")
    sel = (d["gt"] == 12) & (d["pred"] == 11)
    print(f"{c}: NextBrain 12 → nxb16 11: {sel.sum() * np.prod(d['zooms']) / 1000:.2f} mL; original NextBrain labels:")
    display(raw_breakdown(d, sel, top=8))
''')

code(r'''
for c in ["T1w", "T2w"]:
    zoom_fig(REP_CASES[c], [7, 8], f"{c}: thalamus (7 white, 8 gray)")
''')

md("""
**What we see.** Same as in the reference evaluation: the disagreement is the **ventral pons (basis pontis)**.
NextBrain labels it mostly `pons` (580, mapped to *white* brainstem nuclei); nxb16 labels it *gray* brainstem nuclei.
About 5–6.5 mL of NextBrain `pons` / hindbrain white matter per subject goes to gray in every contrast. This depends
on how the pons is defined, not on the hemisphere split. The brainstem *as a whole* is found as well as or better
than with the whole-image prediction (section 10).

Thalamus: the gray/white border still differs, but gray thalamus is under-segmented less than before
(median −6 to −24 % vs −22 to −50 %), and its Dice improves in every contrast.
""")

md("""
## 6. Finding: caudate + accumbens over-segmented on T2w (+125 %)

Same subject, T1w vs T2w, crop around the caudate (label 5). On T2w the ventricles are bright; the
table lists the original NextBrain labels of voxels that nxb16 calls caudate but NextBrain does not.
For contrast, the next cell shows a T2w case with a large caudate over-segmentation.
""")

code(r'''
for c in ["T1w", "T2w"]:
    d = REP_CASES[c]
    zoom_fig(d, [5], f"{c}: caudate + accumbens (5)", margin=15)
    sel = (d["pred"] == 5) & (d["gt"] != 5)
    print(f"{c}: nxb16 caudate outside NextBrain caudate: {sel.sum() * np.prod(d['zooms']) / 1000:.2f} mL; original NextBrain labels:")
    display(raw_breakdown(d, sel, top=6))
''')

code(r'''
cau = per_case[(per_case.contrast == "T2w") & (per_case.label == 5)].sort_values("rel_vol_diff_pct")
CAU_CASE = cau.iloc[int(0.9 * len(cau))].case          # 90th percentile of over-segmentation
print(cau.set_index("case").loc[CAU_CASE, ["dice", "vol_gt_ml", "vol_pred_ml", "rel_vol_diff_pct"]].round(2).to_dict())
d = load_case("T2w", CAU_CASE, raw=True)
zoom_fig(d, [5], f"T2w {CAU_CASE}: caudate + accumbens", margin=15)
display(raw_breakdown(d, (d["pred"] == 5) & (d["gt"] != 5), top=6))
''')

md("""
**What we see.** **This is the main regression of the hemisphere pipeline.** On T1w the nxb16 caudate now extends
into the **frontal horn of the lateral ventricle** (9.3 mL outside NextBrain caudate, 95 % of it NextBrain label 0;
~1 mL with the whole-image prediction). Over all cases the caudate Dice drops from 0.79 to 0.67 on T1w and from
0.73 to 0.62 on FLAIR, and its median volume error goes from +6 % to +46 % (T1w). On T2w the ventricles were already
filled before (~18 mL extra, 96 % label 0), and the caudate Dice even improves slightly (0.37 → 0.42).
A possible cause, not verified: in a hemisphere image the lateral ventricle is right next to the cut, and the network
was trained on whole brains where a dark ventricle is always surrounded by tissue.
""")

md("""
## 7. Finding: the worst T2w cases (`sub-R*`)

The three worst T2w cases next to the same subject's T1w, mid-axial and mid-coronal. Compare the
image appearance (contrast, resolution, field of view) with the representative `sub-P*` T2w above.
""")

code(r'''
worst = pcm[pcm.contrast == "T2w"].nsmallest(3, "dice")
display(worst[["case", "dice", "abs_rel_vol_diff_pct"]].round(3))
for case in worst.case:
    sub = case.split("_")[0]
    for c in ["T2w", "T1w"]:
        cc = f"{sub}_ses-{FIELD}_{c}"
        if not (PRED / c / FIELD / f"{cc}.nii.gz").exists(): continue
        d = load_case(c, cc); cen = centroid(d["gt"] > 0)
        dc = pcm[(pcm.contrast == c) & (pcm.case == cc)].dice.iloc[0]
        fig, axs = plt.subplots(2, 4, figsize=(13, 6.8))
        for row, axis in enumerate((2, 1)):
            show_row(axs[row], d, axis, cen[axis], box=crop_box(d["gt"] > 0, axis, 5, d["zooms"]), title=(row == 0))
        fig.suptitle(f"{cc}   mean Dice {dc:.3f}", y=1.0); plt.tight_layout(); plt.show()
        print(c, "voxel size", np.round(d["zooms"], 2), "shape", d["img"].shape)
''')

md("""
**What we see.** The worst T2w cases are the same subjects as in the reference evaluation (`sub-R0411`, `sub-R0370`,
`sub-R0345`), all with **large ventricles** and bright CSF / white-matter hyperintensity, but every one of them
improves (0.152 → 0.255, 0.268 → 0.319, 0.235 → 0.384). The ventricles are still filled with tissue labels; deep gray
structures such as the thalamus are found more often. The same subjects on T1w are segmented normally.
""")

md("""
## 8. Finding: very small structures (hypothalamus, cerebellar other, hippocampal WM)

Dice vs NextBrain volume per case and structure: below ~2 mL the Dice values spread out and drop,
regardless of contrast.
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for c in CONTRASTS:
    t = per_case[per_case.contrast == c]
    axs[0].scatter(t.vol_gt_ml, t.dice, s=5, alpha=0.35, color=CCOL[c], label=c, edgecolor="none")
axs[0].set_xscale("log"); axs[0].set_xlabel("NextBrain volume (mL, log)"); axs[0].set_ylabel("Dice")
axs[0].legend(frameon=False, markerscale=3); axs[0].set_title("Dice vs structure size (all structures, all cases)")
axs[0].grid(color="#eee", lw=0.6)
r = summ[summ.label > 0].pivot(index="label", columns="contrast", values="vol_pearson_r")[CONTRASTS]
x = np.arange(16); w = 0.27
for i, c in enumerate(CONTRASTS):
    axs[1].bar(x + (i - 1) * w, r[c].values, w * 0.9, color=CCOL[c], label=c)
axs[1].set_xticks(x); axs[1].set_xticklabels([SHORT[l] for l in r.index], rotation=60, ha="right", fontsize=7.5)
axs[1].axhline(0, color="#999", lw=0.8); axs[1].set_ylabel("Pearson r (nxb16 vs NextBrain volume)")
axs[1].set_title("Do volumes track NextBrain across subjects?"); axs[1].legend(frameon=False)
axs[1].grid(axis="y", color="#eee", lw=0.6)
plt.tight_layout(); plt.show()
''')

code(r'''
d = REP_CASES["T1w"]
zoom_fig(d, [13, 14], "T1w: hypothalamus (13 gray, 14 white)", margin=10)
zoom_fig(d, [16], "T1w: hippocampal white matter (16)", margin=10)
zoom_fig(d, [15], "T1w: cerebellar other (15)", margin=10)
''')

md("""
**What we see.** As before, below ~2 mL Dice spreads widely (5–95 % range 0.09–0.71, median 0.41) and per-subject
volumes barely track NextBrain (Pearson r ≤ 0.7; cerebellar other r ≈ 0). Two of them improve with the hemisphere
pipeline: **white hypothalamus** (Dice +0.10 to +0.28 in every contrast/field) and **cerebellar other** on T1w
(+0.08). Hippocampal WM does not change. These structures still mostly reflect how each method defines them.
""")

md("""
## 9. 7T: are the same patterns there?

A `sub-P*` subject at 7T (closest to the 7T medians in the three contrasts), with the extra/missing
tissue map, the brainstem and the caudate, and then the worst 7T T2w cases.
""")

code(r'''
q7 = per_case_mean_all[per_case_mean_all.field == "7T"]
wide7 = q7.pivot_table(index="subject", columns="contrast", values="dice").dropna()
med7 = q7.groupby("contrast").dice.median()
score7 = (wide7[CONTRASTS] - med7[CONTRASTS]).abs().sum(axis=1)
REP7 = score7[score7.index.str.startswith("sub-P")].idxmin()
print("7T representative subject:", REP7, wide7.loc[REP7].round(3).to_dict(), " medians:", med7.round(3).to_dict())
REP7_CASES = {c: load_case(c, f"{REP7}_ses-7T_{c}", raw=True) for c in CONTRASTS}
for c in CONTRASTS:
    d = REP7_CASES[c]; cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.8))
    for row, axis in enumerate((2, 1)):
        show_row(axs[row], d, axis, cen[axis], box=crop_box(d["gt"] > 0, axis, 5, d["zooms"]), err="tissue", title=(row == 0))
    plt.tight_layout(); plt.show()
    extra = (d["pred"] > 0) & (d["gt"] == 0)
    print(f"{c} 7T: {extra.sum() * np.prod(d['zooms']) / 1000:.0f} mL tissue only in nxb16; original NextBrain labels there:")
    display(raw_breakdown(d, extra, top=4))
''')

code(r'''
for c in ["T1w", "T2w"]:
    d = REP7_CASES[c]
    zoom_fig(d, [11, 12], f"{c} 7T: brainstem (11 gray nuclei, 12 white nuclei)")
    sel = (d["gt"] == 12) & (d["pred"] == 11)
    print(f"{c} 7T: NextBrain 12 → nxb16 11: {sel.sum() * np.prod(d['zooms']) / 1000:.2f} mL")
    display(raw_breakdown(d, sel, top=4))
    zoom_fig(d, [5], f"{c} 7T: caudate + accumbens (5)", margin=15)
    sel = (d["pred"] == 5) & (d["gt"] != 5)
    print(f"{c} 7T: nxb16 caudate outside NextBrain caudate: {sel.sum() * np.prod(d['zooms']) / 1000:.2f} mL")
    display(raw_breakdown(d, sel, top=4))
''')

code(r'''
worst7 = q7[q7.contrast == "T2w"].nsmallest(3, "dice")
display(worst7[["case", "dice", "abs_rel_vol_diff_pct"]].round(3))
for case in worst7.case:
    sub = case.split("_")[0]
    for c in ["T2w", "T1w"]:
        cc = f"{sub}_ses-7T_{c}"
        if not (PRED / c / "7T" / f"{cc}.nii.gz").exists(): continue
        d = load_case(c, cc); cen = centroid(d["gt"] > 0)
        dc = q7[(q7.contrast == c) & (q7.case == cc)].dice.iloc[0]
        fig, axs = plt.subplots(2, 4, figsize=(13, 6.8))
        for row, axis in enumerate((2, 1)):
            show_row(axs[row], d, axis, cen[axis], box=crop_box(d["gt"] > 0, axis, 5, d["zooms"]), title=(row == 0))
        fig.suptitle(f"{cc}   mean Dice {dc:.3f}", y=1.0); plt.tight_layout(); plt.show()
''')

md("""
**What we see (7T).** The same patterns as at 3T, on the same subject (`sub-P0018`):
- All extra tissue is NextBrain label 0: pial rim, plus the lateral ventricles (T2w) and the frontal horns as caudate
  (T1w, ~6 mL caudate outside NextBrain caudate; T2w ~19 mL).
- Brainstem: ~6 mL of NextBrain `pons` / hindbrain white matter → nxb16 gray brainstem nuclei, same as at 3T.
- Worst 7T T2w cases: `sub-R0821` (0.418, 0.289 whole) still has the image-quality problem (dark, uneven lower
  half, 7T B1 inhomogeneity), but the brainstem and thalamus are now found. `sub-R0757` (enlarged ventricles) and
  `sub-R0755` follow.
""")

md("""
## 10. Hemisphere pipeline vs whole-image prediction (reference evaluation)

Same cases, same NextBrain reference. "whole" = the reference evaluation (`models/nxb16/predictions/mrixfields`,
whole image, ensemble of folds 0–4); "hemis" = this evaluation (halves predicted with fold 0, merged).
Δ = hemis − whole. ⚠ The two differ in **two** things: the split into hemispheres *and* fold 0 vs the 5-fold
ensemble, so part of Δ can come from the ensemble.
""")

code(r'''
whole_case = pd.read_csv(RES_WHOLE / "per_case.csv")
whole_mean = pd.read_csv(RES_WHOLE / "per_case_mean.csv")
k = ["contrast", "field", "case"]
pm = per_case_mean_all.merge(whole_mean, on=k + ["subject"], suffixes=("_hemis", "_whole"))
pm["d_dice"] = pm.dice_hemis - pm.dice_whole
print(f"{len(pm)} paired cases")
display(pm.groupby(["contrast", "field"]).agg(
    n=("case", "size"), whole=("dice_whole", "mean"), hemis=("dice_hemis", "mean"),
    delta_mean=("d_dice", "mean"), delta_std=("d_dice", "std"),
    hemis_better=("d_dice", lambda x: f"{(x > 0).sum()}/{len(x)}")).round(4))

fig, axs = plt.subplots(1, 2, figsize=(14, 5))
for c in CONTRASTS:
    for fld, mk in (("3T", "o"), ("7T", "^")):
        q = pm[(pm.contrast == c) & (pm.field == fld)]
        axs[0].scatter(q.dice_whole, q.dice_hemis, s=10, marker=mk, color=CCOL[c], alpha=0.6, edgecolor="none", label=f"{c} {fld}")
lo = min(pm.dice_whole.min(), pm.dice_hemis.min()) - 0.02
hi = max(pm.dice_whole.max(), pm.dice_hemis.max()) + 0.02
axs[0].plot([lo, hi], [lo, hi], color="#999", lw=0.8); axs[0].set_xlim(lo, hi); axs[0].set_ylim(lo, hi)
axs[0].set_xlabel("whole (reference), mean Dice"); axs[0].set_ylabel("hemis, mean Dice")
axs[0].legend(frameon=False, fontsize=7, ncol=2); axs[0].set_title("per case, mean of 16 structures (above the line = hemis better)")
axs[0].grid(color="#eee", lw=0.6)

pc = per_case_all.merge(whole_case, on=k + ["subject", "label", "structure"], suffixes=("_hemis", "_whole"))
pc["d_dice"] = pc.dice_hemis - pc.dice_whole
COLS = [(c, f) for c in CONTRASTS for f in FIELDS]
D = pc.groupby(["label", "contrast", "field"]).d_dice.mean().unstack(["contrast", "field"])[COLS]
im = axs[1].imshow(D.values, cmap="RdBu", norm=TwoSlopeNorm(0, -0.15, 0.15), aspect="auto")
for (r, cc), v in np.ndenumerate(D.values):
    axs[1].text(cc, r, f"{v:+.3f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.1 else "#222")
axs[1].set_xticks(range(len(COLS))); axs[1].set_xticklabels([f"{c}\n{f}" for c, f in COLS], fontsize=8)
axs[1].set_yticks(range(16)); axs[1].set_yticklabels([f"{l} {SHORT[l]}" for l in D.index], fontsize=8)
axs[1].set_title("mean Δ Dice per structure (blue = hemis better)"); fig.colorbar(im, ax=axs[1], shrink=0.7)
plt.tight_layout(); plt.show()
''')

md("""
### Brainstem as a whole (labels 11 + 12 together)

The hemisphere split changes what the network sees at the midline, so the structures crossing it (brainstem,
hypothalamus, thalamus) are the ones to check. Dice of the union 11 + 12 ignores gray/white swaps inside the
brainstem (section 5) and only measures where the brainstem is. Saved to `results/brainstem_union_hemis_vs_whole.csv`.
""")

code(r'''
def bs_dice(item):
    c, f, case = item
    gt = np.isin(np.asanyarray(nib.load(CACHE / c / f / f"{case}_0000.nii.gz").dataobj), [11, 12])
    out = dict(contrast=c, field=f, case=case)
    for name, root in (("hemis", PRED), ("whole", PRED_WHOLE)):
        pr = np.isin(np.asanyarray(nib.load(root / c / f / f"{case}.nii.gz").dataobj), [11, 12])
        out[f"bs_dice_{name}"] = 2 * (gt & pr).sum() / max(gt.sum() + pr.sum(), 1)
    return out

bs_file = RES / "brainstem_union_hemis_vs_whole.csv"
if bs_file.exists():
    BS = pd.read_csv(bs_file)
else:
    with Pool(48) as pool:
        BS = pd.DataFrame(pool.map(bs_dice, [tuple(r) for r in pm[k].itertuples(index=False)], chunksize=2))
    BS.to_csv(bs_file, index=False)
BS["d"] = BS.bs_dice_hemis - BS.bs_dice_whole
display(BS.groupby(["contrast", "field"]).agg(
    n=("case", "size"), whole=("bs_dice_whole", "mean"), hemis=("bs_dice_hemis", "mean"),
    delta=("d", "mean"), hemis_better=("d", lambda x: f"{(x > 0).sum()}/{len(x)}")).round(3))
''')

code(r'''
def load_both(contrast, case):
    d = load_case(contrast, case)
    fld = case.split("_ses-")[1].split("_")[0]
    d["whole"] = np.asanyarray(canon(nib.load(PRED_WHOLE / contrast / fld / f"{case}.nii.gz")).dataobj).astype(np.uint8)
    return d

def show_cmp(d, title):
    """image | NextBrain | whole | hemis: axial, coronal, sagittal through the brain center"""
    cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(3, 4, figsize=(13, 10))
    for row, axis in enumerate((2, 1, 0)):
        box = crop_box(d["gt"] > 0, axis, 5, d["zooms"])
        sl = (slice(box[0], box[1]), slice(box[2], box[3]))
        im = take(d["img"], axis, cen[axis])[sl]
        for a, (key, t) in zip(axs[row], ((None, d["case"]), ("gt", "NextBrain → nxb16"),
                                          ("whole", "whole (reference)"), ("pred", "hemis (this evaluation)"))):
            a.imshow(im, cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none"); a.set_xticks([]); a.set_yticks([])
            if key:
                a.imshow(np.ma.masked_equal(take(d[key], axis, cen[axis])[sl], 0), cmap=LAB_CMAP, norm=LAB_NORM,
                         alpha=0.55, interpolation="none")
            if row == 0: a.set_title(t, fontsize=8)
    fig.suptitle(title, y=1.0); label_legend(fig, range(1, 17)); plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.show()

# largest gain and largest loss of the mean Dice (any contrast / field)
for what, row in (("gain", pm.nlargest(1, "d_dice").iloc[0]), ("loss", pm.nsmallest(1, "d_dice").iloc[0])):
    show_cmp(load_both(row.contrast, row.case),
             f"largest {what}: {row.case}   whole {row.dice_whole:.3f} → hemis {row.dice_hemis:.3f}")
''')

md("""
**What we see.**
- **T2w improves in every case** (162/162 at 3T, 101/101 at 7T; mean Dice +0.043 / +0.044). The gain is largest in the
  worst cases (up to +0.15) and comes from WM, thalamus, SN/STN/RN, brainstem and hypothalamus; GM and the cerebellum
  get slightly worse.
- **FLAIR improves** (+0.008 at 3T, +0.019 at 7T; 99/104 cases better at 7T).
- **T1w does not change on average** (−0.001 at 3T, +0.004 at 7T): the gains at the midline (hypothalamus, thalamus,
  SN/STN/RN, cerebellar other) are cancelled by the **caudate loss** (−0.12 to −0.14), the lateral ventricle filled with
  caudate (largest loss: `sub-R0393` T1w, enlarged ventricles).
- **Brainstem as a whole (11 + 12):** no change on T1w (0.82–0.83) and FLAIR 3T; better on FLAIR 7T (0.73 → 0.77) and
  T2w (0.79 → 0.81 at 3T, 0.76 → 0.82 at 7T). nxb16 did not have the nxb18 midline brainstem problem, so there was less to gain.
- ⚠ Fold 0 vs 5-fold ensemble: part of these differences may come from the ensemble, not from the split.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)", "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

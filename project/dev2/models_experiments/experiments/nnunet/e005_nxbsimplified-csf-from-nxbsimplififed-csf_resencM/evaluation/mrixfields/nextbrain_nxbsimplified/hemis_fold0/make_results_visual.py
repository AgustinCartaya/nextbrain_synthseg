"""Write results-visual.ipynb (next to this file): e005 (raw nxbsimplified-csf) vs NextBrain native simplified,
on the 230 nxbsimplified structures, MRIxFields 7T. Visual check of results-summary.md.

Written 2026-12-03 for this leaf (no sibling to copy: first evaluation on the full nxbsimplified space).
Each fine structure is also placed in its nxb18 region (libraries/nxb_mappings/mappings/nxb_to_nxb18.yaml)
to tell errors *inside* a region (wrong fine nucleus, right region) from errors *across* regions.
The "What we see" texts come from what-we-see.md (sections "## <k>") in this folder.

Needs: results/ of evaluate_nxbsimplified.py (per-case*.csv, summary_*.csv, confusion_7T.npz).

    python make_results_visual.py
    jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb   (env nxb, from this folder)
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE / "results-visual.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

WS = {}
WS_FILE = HERE / "what-we-see.md"
if WS_FILE.exists():
    for block in WS_FILE.read_text().split("\n## ")[1:]:
        k, txt = block.split("\n", 1)
        WS[k.strip()] = txt.strip()
ws = lambda k: md("**What we see.**\n" + WS.get(k, "(to be filled)"))

md("""
# e005 (hemis_fold0) vs NextBrain on the 230 nxbsimplified structures, MRIxFields 7T: visual check of `results-summary.md`

**hemis_fold0** = e005 (nnU-Net ResEnc M trained on the 233-label nxbsimplified-csf space, images from the nxbsimplified intensity tree) fold 0, run on each
hemisphere image separately and merged; raw NextBrain label values (`predictions/mrixfields/hemis_fold0`).

- Reference: the original NextBrain segmentation (`data/real/mrixfields/gt/nextbrain/native/`) simplified with
  `nxb_label_mapping.simplify` (the same simplification that produced the training labels). NextBrain is automatic,
  run per contrast: "better" = "agrees more with NextBrain". It has no CSF / ventricles: a predicted 24 / 50 counts as
  "not that structure".
- Scored: 230 structures (all nxbsimplified-csf labels except background, CSF and ventricles).
- **Region** = the nxb18 group a fine structure belongs to (e.g. the thalamic nuclei → white / gray thalamus).
- 7T only (FLAIR 104, T1w 255, T2w 101). Not here: the 16-structure evaluation after merging to nxb18
  (`../../nextbrain_nxb18/hemis_fold0/`).
- Kernel: conda env `nxb`.
""")

code(r'''
import sys
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from IPython.display import display

HERE = Path.cwd()                      # <exp>/evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0
ME = HERE.parents[6]                   # models_experiments
EXP = HERE.parents[3]
TEST = ME / "data/real/mrixfields"
RES = HERE / "results"
PRED = EXP / "predictions/mrixfields" / HERE.name
IMG = TEST / "images/complete"
NBRAW = TEST / "gt/nextbrain/native"
LIB = ME.parent / "libraries/nxb_mappings"
sys.path.insert(0, str(LIB))
from nxb_label_mapping import load_groups, simplify, is_simplified
NB_LUT = ME.parent / "libraries/nextbrain-utils/nextbrain_utils/lut/NextBrainLUT.txt"
FIELD, CONTRASTS = "7T", ["T1w", "FLAIR", "T2w"]
CCOL = {"T1w": "#2a78d6", "FLAIR": "#eb6834", "T2w": "#1baf7a"}
assert PRED.exists() and NBRAW.exists()

pc = pd.read_csv(RES / "per-case.csv")
pcm = pd.read_csv(RES / "per-case_mean.csv").assign(group=lambda x: x.subject.str[4])
summ = pd.read_csv(RES / "summary_contrast-field.csv")
sg = pd.read_csv(RES / "summary_size-group.csv")
csf = pd.read_csv(RES / "per-case_csf.csv")
Z = np.load(RES / "confusion_7T.npz"); VALUES = Z["labels"].tolist(); CONF = {c: Z[c] for c in CONTRASTS}
IDX = {v: i for i, v in enumerate(VALUES)}

# nxb18 region of each raw label
REGION = {}
for k, (name, labs) in enumerate(load_groups(str(LIB / "mappings/nxb_to_nxb18.yaml")).items()):
    for l in labs:
        REGION[int(l)] = name
STRUCT = summ[summ.label > 0].label.unique()
missing_region = [l for l in STRUCT if l not in REGION]
print("structures:", len(STRUCT), " without nxb18 region:", missing_region)

# NextBrain names and colors (index space 0..232); ventricles firebrick, CSF navy
NAMES, RGB = {}, {}
for line in NB_LUT.read_text().splitlines():
    p = line.split()
    if len(p) >= 5 and p[0].isdigit():
        NAMES[int(p[0])] = p[1]; RGB[int(p[0])] = tuple(int(x) / 255 for x in p[2:5])
# names from the label space (24 = csf, 50 = ventricles there, unlike NextBrainLUT); the LUT only gives colors
import json
_sp = json.loads((ME / "data/synthetic/nxb-5subj-csf/nxbsimplified/v0/label-spaces/nxbsimplified-csf.json").read_text())
assert _sp["values"] == VALUES
NAMES = dict(zip(_sp["values"], _sp["names"]))
cols = [RGB.get(v, (0.5, 0.5, 0.5)) for v in VALUES]
cols[IDX[50]] = (0.698, 0.133, 0.133); cols[IDX[24]] = (0, 0, 0.5)
LAB_CMAP = ListedColormap(cols); LAB_NORM = BoundaryNorm(np.arange(-0.5, len(VALUES) + 0.5), len(VALUES))
LUT = np.zeros(max(VALUES) + 1, np.int64); LUT[VALUES] = np.arange(len(VALUES))

# per-structure table: mean Dice and mean NextBrain volume per contrast, region
st = summ[summ.label > 0].pivot_table(index=["label", "structure"], columns="contrast", values="dice_mean")[CONTRASTS]
vol = summ[summ.label > 0].groupby("label").vol_gt_ml_mean.mean()
st = st.reset_index().assign(vol_ml=lambda x: x.label.map(vol), region=lambda x: x.label.map(REGION))
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
display(pcm.groupby("contrast").size().rename("cases").to_frame().T)
''')

md("""
## 1. Overall: mean Dice over the 230 structures, per case

Each case's Dice averaged over the structures present (in NextBrain or the prediction). Most structures are very
small, so this number is much lower than the 16-structure Dice; section 2 splits it by size.
""")

code(r'''
fig, ax = plt.subplots(figsize=(8, 3.4))
rng = np.random.default_rng(0)
for i, c in enumerate(CONTRASTS):
    for j, (g, mk) in enumerate((("R", "o"), ("P", "D"))):
        v = pcm[(pcm.contrast == c) & (pcm.group == g)].dice.values
        x = i + (j - 0.5) * 0.36 + rng.uniform(-0.1, 0.1, len(v))
        ax.scatter(x, v, s=12 if g == "R" else 22, marker=mk, color=CCOL[c], alpha=0.6, edgecolor="white", lw=0.5)
        ax.plot([i + (j - 0.5) * 0.36 - 0.15, i + (j - 0.5) * 0.36 + 0.15], [np.median(v)] * 2, color="#333", lw=2)
        ax.text(i + (j - 0.5) * 0.36, 0.02, f"{g} n={len(v)}\nmed {np.median(v):.3f}", ha="center", fontsize=7.5)
ax.set_xticks(range(3)); ax.set_xticklabels(CONTRASTS); ax.set_ylim(0, 0.35); ax.grid(axis="y", color="#ddd", lw=0.6)
ax.set_ylabel("Dice, mean of 230 structures"); ax.set_title("7T per-case Dice; left = sub-R*, right = sub-P*")
plt.tight_layout(); plt.show()
display(pcm.groupby("contrast").dice.describe()[["count", "mean", "std", "min", "50%", "max"]].loc[CONTRASTS].round(3))
''')
ws("1")

md("""
## 2. Dice vs structure size

Per-structure mean Dice (over cases) vs mean NextBrain volume. Size groups (mean NextBrain volume):
< 0.064 mL, 0.064–0.64 mL, > 0.64 mL (≈ < 1k, 1k–10k, > 10k voxels at the 0.4 mm of the training labels).
""")

code(r'''
fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a, c in zip(axs, CONTRASTS):
    a.scatter(st.vol_ml, st[c], s=10, color=CCOL[c], alpha=0.7, edgecolor="none")
    for x in (0.064, 0.64): a.axvline(x, color="#999", lw=0.8, ls="--")
    a.set_xscale("log"); a.set_xlabel("mean NextBrain volume (mL, log)"); a.set_title(c); a.grid(color="#eee", lw=0.6)
axs[0].set_ylabel("mean Dice"); plt.tight_layout(); plt.show()
display(sg.set_index(["contrast", "size_group"]).drop(columns="field").loc[CONTRASTS].round(3))
r = {c: np.corrcoef(np.log(st.vol_ml.clip(1e-4)), st[c])[0, 1] for c in CONTRASTS}
print("Pearson r between log volume and mean Dice:", {k: round(v, 2) for k, v in r.items()})
''')
ws("2")

md("""
## 3. Which structures? Best and worst, and per nxb18 region

Best and worst 15 structures by mean Dice over the three contrasts (only structures > 0.064 mL for the worst list,
so it is not just the tiniest ones), then the mean Dice of the fine structures of each nxb18 region.
""")

code(r'''
st["dice_mean3"] = st[CONTRASTS].mean(axis=1)
show = ["label", "structure", "region", "vol_ml"] + CONTRASTS
print("best 15:"); display(st.nlargest(15, "dice_mean3")[show].round(3))
print("worst 15 among structures > 0.064 mL:"); display(st[st.vol_ml > 0.064].nsmallest(15, "dice_mean3")[show].round(3))
reg = st.groupby("region").agg(n_structures=("label", "size"), total_ml=("vol_ml", "sum"),
                               **{c: (c, "mean") for c in CONTRASTS}).sort_values("T1w", ascending=False)
print("mean Dice of the fine structures in each nxb18 region:"); display(reg.round(3))
''')
ws("3")

md("""
## 4. Where do the errors go: inside the region or across regions?

For each NextBrain structure (confusion matrix over all 7T cases of a contrast), its voxels split into:
**same label**; **another structure of the same nxb18 region** (right region, wrong fine label); **another
region**; **background**; **CSF / ventricles**. Averaged over the structures of each region (each structure weighted
equally), and in total weighted by volume.
""")

code(r'''
def split_rows(M):
    rows = []
    for l in STRUCT:
        i = IDX[l]; row = M[i].astype(float); n = row.sum()
        if n == 0: continue
        same_reg = [IDX[k] for k in STRUCT if REGION.get(k) == REGION.get(l) and k != l]
        other = [IDX[k] for k in STRUCT if REGION.get(k) != REGION.get(l)]
        rows.append(dict(label=l, region=REGION.get(l), n=n, same=row[i] / n, same_region=row[same_reg].sum() / n,
                         other_region=row[other].sum() / n, background=row[0] / n,
                         csf_vent=(row[IDX[24]] + row[IDX[50]]) / n))
    return pd.DataFrame(rows)

K = ["same", "same_region", "other_region", "background", "csf_vent"]
SPLIT = {c: split_rows(CONF[c]) for c in CONTRASTS}
tot = pd.DataFrame({c: (SPLIT[c][K].mul(SPLIT[c].n, axis=0).sum() / SPLIT[c].n.sum()) for c in CONTRASTS})
eq = pd.DataFrame({c: SPLIT[c][K].mean() for c in CONTRASTS})
print("% of NextBrain voxels, volume-weighted over the 230 structures:"); display((100 * tot).round(1))
print("% per structure, each structure weighted equally:"); display((100 * eq).round(1))
t = SPLIT["T1w"].groupby("region")[K].mean().mul(100).round(1)
t = t.assign(n_structures=SPLIT["T1w"].groupby("region").size()).sort_values("same", ascending=False)
print("T1w, by region (mean over its structures):"); display(t)
fig, ax = plt.subplots(figsize=(10, 4.8))
left = np.zeros(len(t)); colors = ["#2a78d6", "#8fb8ea", "#eb6834", "#bbbbbb", "#000080"]
for k, col in zip(K, colors):
    ax.barh(range(len(t)), t[k], left=left, color=col, label=k); left += t[k].values
ax.set_yticks(range(len(t))); ax.set_yticklabels([f"{r} ({n})" for r, n in zip(t.index, t.n_structures)])
ax.invert_yaxis(); ax.set_xlabel("% of NextBrain voxels (mean over the region's structures)")
ax.legend(ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0)); plt.tight_layout(); plt.show()
''')

code(r'''
# where do some large or notable structures go? (top 4 predicted labels, % of the NextBrain structure)
def dest(l, c, k=4):
    i = IDX[l]; row = CONF[c][i] / CONF[c][i].sum(); o = np.argsort(-row)[:k]
    return ", ".join(f"{VALUES[j]} {NAMES.get(VALUES[j], '?')} {100 * row[j]:.0f}%" for j in o)
SHOW = [580, 611, 414, 384, 595, 597, 721, 846, 352, 310, 218, 354]
with pd.option_context("display.max_colwidth", None):
    display(pd.DataFrame({c: {f"{l} {NAMES.get(l)}": dest(l, c) for l in SHOW} for c in ["T1w", "FLAIR"]}))
''')
ws("4")

md("""
## 5. Representative subject on the fine labels

The `sub-P*` subject with all three contrasts closest to each contrast's median per-case Dice.
**image | NextBrain simplified | e005 | disagreement** (any label difference), NextBrain LUT colors
(ventricles firebrick, CSF navy). Whole-brain mid-axial / mid-coronal slices, then zooms on the thalamus, the
brainstem and the hippocampus (selected by name: CA / dentate / subiculum / alveus / fimbria).
""")

code(r'''
canon = nib.as_closest_canonical
def load_case(contrast, case):
    im = canon(nib.load(IMG / contrast / FIELD / f"{case}_0000.nii.gz"))
    gimg = canon(nib.load(NBRAW / contrast / FIELD / f"{case}_0000.nii.gz"))
    gt = np.rint(np.asanyarray(gimg.dataobj)).astype(np.int64)
    if not is_simplified(gt): gt = simplify(gt, gimg.header.get_zooms()[:3])
    pr = np.rint(np.asanyarray(canon(nib.load(PRED / contrast / FIELD / f"{case}.nii.gz")).dataobj)).astype(np.int64)
    assert gt.shape == pr.shape == im.shape[:3], (gt.shape, pr.shape, im.shape)
    d = dict(contrast=contrast, case=case, img=np.asanyarray(im.dataobj).astype(np.float32), gt=LUT[gt], pred=LUT[pr],
             zooms=im.header.get_zooms()[:3])
    d["lo"], d["hi"] = np.percentile(d["img"][d["gt"] > 0], [1, 99.5])
    return d

take = lambda v, axis, i: np.rot90(np.take(v, i, axis=axis))
centroid = lambda m: [int(round(c)) for c in np.argwhere(m).mean(0)]
def crop(mask, axis, margin):
    r, c = np.where(np.rot90(mask.any(axis=axis)))
    return slice(max(r.min() - margin, 0), r.max() + margin), slice(max(c.min() - margin, 0), c.max() + margin)

def row(axs, d, axis, idx, box, title):
    im, gt, pr = (take(d[k], axis, idx)[box] for k in ("img", "gt", "pred"))
    for a in axs:
        a.imshow(im, cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none"); a.set_xticks([]); a.set_yticks([])
    for a, s in ((axs[1], gt), (axs[2], pr)):
        a.imshow(np.ma.masked_equal(s, 0), cmap=LAB_CMAP, norm=LAB_NORM, alpha=0.75, interpolation="none")
    axs[3].imshow(np.ma.masked_where(gt == pr, np.ones_like(gt)), cmap=ListedColormap(["#e0115f"]), alpha=0.7,
                  interpolation="none")
    if title:
        for a, t in zip(axs, (f"{d['contrast']} {d['case']}", "NextBrain simplified", "e005", "disagreement")):
            a.set_title(t, fontsize=8)

def views(d, axes=(2, 1), suptitle=None):
    cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(len(axes), 4, figsize=(13, 3.4 * len(axes)), squeeze=False)
    for k, ax_ in enumerate(axes):
        row(axs[k], d, ax_, cen[ax_], crop(d["gt"] > 0, ax_, 5), k == 0)
    if suptitle: fig.suptitle(suptitle, y=1.0)
    plt.tight_layout(); plt.show()

def zoom(d, region_names, title, margin=12, labels=None, one_side=False):
    sel = labels if labels is not None else [l for l in STRUCT if REGION.get(l) in region_names]
    labs = [IDX[l] for l in sel]
    m = np.isin(d["gt"], labs)
    if one_side:   # keep the left half (RAS: x index below the brain centre), else the centroid is on the midline
        m[centroid(d["gt"] > 0)[0]:] = False
    cen = centroid(m)
    fig, axs = plt.subplots(3, 4, figsize=(12, 9.5))
    for k, ax_ in enumerate((0, 1, 2)):
        row(axs[k], d, ax_, cen[ax_], crop(m, ax_, margin), k == 0)
    fig.suptitle(title, y=1.0); plt.tight_layout(); plt.show()
    g, p = d["gt"][m], d["pred"][m]
    dice = {}
    for i in np.unique(g):
        a, b = d["gt"] == i, d["pred"] == i
        dice[VALUES[i]] = 2 * (a & b).sum() / (a.sum() + b.sum())
    s = pd.Series(dice); n = pd.Series({VALUES[i]: (g == i).sum() * np.prod(d["zooms"]) / 1000 for i in np.unique(g)})
    out = pd.DataFrame({"name": [NAMES.get(l, "?") for l in s.index], "NextBrain_mL": n.round(3), "dice": s.round(3)})
    print(f"{title}: {len(out)} structures, {100 * (g == p).mean():.0f} % of the region's NextBrain voxels get the same "
          f"fine label, {100 * np.isin(p, labs).mean():.0f} % stay in the region")
    display(out.sort_values("NextBrain_mL", ascending=False).head(12))

wide = pcm.pivot_table(index="subject", columns="contrast", values="dice").dropna()
med = pcm.groupby("contrast").dice.median()
REP = (wide[CONTRASTS] - med[CONTRASTS]).abs().sum(axis=1).loc[lambda s: s.index.str.startswith("sub-P")].idxmin()
print("representative subject:", REP, wide.loc[REP].round(3).to_dict(), " medians:", med.round(3).to_dict())
REP_CASES = {c: load_case(c, f"{REP}_ses-{FIELD}_{c}") for c in CONTRASTS}
for c in CONTRASTS:
    views(REP_CASES[c])
''')

code(r'''
d = REP_CASES["T1w"]
zoom(d, ["White Thalamus", "Gray Thalamus"], "T1w: thalamus (nuclei)")
zoom(d, ["Gray Brainstem nuclei", "White Brainstem nuclei", "Substantia Nigra and STN and Red Nucleus"],
     "T1w: brainstem", margin=8)
''')

code(r'''
import re
# hippocampal structures by name (in nxb18 the CA / dentate subfields are in "Gray Matter"; alveus, fimbria and the
# strata lacunosum-moleculare are in "Hippocampal White Matter")
HIP = [l for l in STRUCT if re.search(r"_ca[1-4]|dentate_gyrus|subicul|alveus|fimbria|hippocamp", NAMES.get(l, ""))]
print(len(HIP), "hippocampal structures")
zoom(REP_CASES["T1w"], None, "T1w: left hippocampus (subfields)", labels=HIP, one_side=True)
''')
ws("5")

md("""
## 6. CSF and ventricles against NextBrain

`results/per-case_csf.csv`: predicted ventricle (raw 50) and CSF (raw 24) volumes and how much of them lies on
NextBrain tissue (medians over cases).
""")

code(r'''
c2 = csf.copy()
for n in ("vent", "csf"):
    c2[f"{n}_on_tissue_pct"] = 100 * c2[f"{n}_on_nb_tissue_ml"] / c2[f"{n}_pred_ml"]
display(c2.groupby("contrast")[["vent_pred_ml", "vent_on_tissue_pct", "csf_pred_ml", "csf_on_tissue_pct"]].median()
        .loc[CONTRASTS].round(1))
''')
ws("6")

md("""
## 7. The worst cases

The three lowest per-case Dice (230 structures) of each contrast, and the worst one per contrast on the images.
""")

code(r'''
for c in CONTRASTS:
    w = pcm[pcm.contrast == c].nsmallest(3, "dice")
    display(w[["case", "dice", "abs_rel_vol_diff_pct"]].round(3))
    r = w.iloc[0]
    views(load_case(c, r.case), suptitle=f"{r.case}   mean Dice (230 structures) {r.dice:.3f}")
''')
ws("7")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)",
                                                                "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

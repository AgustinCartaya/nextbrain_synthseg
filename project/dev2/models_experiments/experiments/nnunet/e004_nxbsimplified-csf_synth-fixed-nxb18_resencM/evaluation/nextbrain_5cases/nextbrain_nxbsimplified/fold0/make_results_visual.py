"""Write results-visual.ipynb (next to this file): this experiment's fold 0 (raw nxbsimplified-csf) on the 5 NextBrain
ex vivo hemispheres vs their manual labels (nxbsimplified), 231 structures. Visual check of results-summary.md.

Written 2026-12-10 from ../../../mrixfields/nextbrain_nxbsimplified/hemis_fold0/make_results_visual.py (same
sections), changed for this test set: one image type (ex vivo, 0.2 mm), 5 cases instead of 460, the reference is
manual and has the ventricles (scored), case-1 is the only case held out by fold 0 (section 7), and every case is
shown on the images. The experiment name is read from the folder path, so the file is identical in e004 and e005.
Each fine structure is also placed in its nxb18 region (libraries/nxb_mappings/mappings/nxbsimplified_to_nxb18.yaml).
The "What we see" texts come from what-we-see.md (sections "## <k>") in this folder.

Needs: results/ of evaluate_nxbsimplified.py (per-case*.csv, summary_*.csv, confusion.npz).

    python make_results_visual.py
    jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb   (env nxb, from this folder)
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
EXP_NAME = HERE.parents[3].name
MODEL = EXP_NAME[:4]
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

md(f"""
# {MODEL} (fold0) on the 5 NextBrain ex vivo hemispheres vs the manual labels, 231 nxbsimplified structures: visual check of `results-summary.md`

**fold0** = `{EXP_NAME}` fold 0 (nnU-Net ResEnc M, 233-label nxbsimplified-csf space), run on each ex vivo hemisphere
image (`data/real/nextbrain_5cases/images`, 0.2 mm; resampled to the 0.4 mm training spacing for the network and the
labels brought back to 0.2 mm by nearest neighbour); raw NextBrain label values (`predictions/nextbrain_5cases/fold0`).

- Reference: the NextBrain **manual** segmentations converted to nxbsimplified
  (`data/real/nextbrain_5cases/gt/nextbrain_manual/nxbsimplififed`). It has the ventricles, not the CSF.
- Scored: 231 structures (all nxbsimplified-csf labels except background and CSF 24). A predicted CSF voxel counts
  as "not that structure".
- **The training label maps come from these 5 subjects.** Fold 0 held out template 0 = **case-1**; the label maps of
  case-2 … case-5 were used in training (through synthetic images; the real images were never seen).
- **Region** = the nxb18 group a fine structure belongs to (e.g. the thalamic nuclei → white / gray thalamus).
- Kernel: conda env `nxb`.
""")

code(r'''
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from IPython.display import display

HERE = Path.cwd()                      # <exp>/evaluation/nextbrain_5cases/nextbrain_nxbsimplified/fold0
ME = HERE.parents[6]                   # models_experiments
EXP = HERE.parents[3]
MODEL = EXP.name[:4]
TEST = ME / "data/real/nextbrain_5cases"
RES = HERE / "results"
PRED = EXP / "predictions/nextbrain_5cases" / HERE.name
IMG = TEST / "images"
GT = TEST / "gt/nextbrain_manual/nxbsimplififed"
LIB = ME.parent / "libraries/nxb_mappings"
sys.path.insert(0, str(LIB))
from nxb_label_mapping import load_groups
NB_LUT = ME.parent / "libraries/nextbrain-utils/nextbrain_utils/lut/NextBrainLUT.txt"
HELD_OUT = json.loads((ME / "data/synthetic/nxb-5subj-csf/nxbsimplified/v0/splits/5fold-by-template_templates.json")
                      .read_text())["0"]
assert PRED.exists() and GT.exists()

pc = pd.read_csv(RES / "per-case.csv")
pcm = pd.read_csv(RES / "per-case_mean.csv")
summ = pd.read_csv(RES / "summary_contrast-field.csv")
sg = pd.read_csv(RES / "summary_size-group.csv")
csf = pd.read_csv(RES / "per-case_csf.csv")
Z = np.load(RES / "confusion.npz"); VALUES = Z["labels"].tolist(); CONF = Z["exvivo"]
IDX = {v: i for i, v in enumerate(VALUES)}
CASES = sorted(pcm.case)
CCOL = {c: ("#e0115f" if c == HELD_OUT else "#2a78d6") for c in CASES}

# nxb18 region of each raw label
REGION = {}
for name, labs in load_groups(str(LIB / "mappings/nxbsimplified_to_nxb18.yaml")).items():
    for l in labs:
        REGION[int(l)] = name
STRUCT = summ[summ.label > 0].label.unique()
print("structures:", len(STRUCT), " without nxb18 region:", [l for l in STRUCT if l not in REGION])

# names from the label space; the NextBrain LUT only gives colors (ventricles firebrick, CSF navy)
RGB = {}
for line in NB_LUT.read_text().splitlines():
    p = line.split()
    if len(p) >= 5 and p[0].isdigit():
        RGB[int(p[0])] = tuple(int(x) / 255 for x in p[2:5])
_sp = json.loads((ME / "data/synthetic/nxb-5subj-csf/nxbsimplified/v0/label-spaces/nxbsimplified-csf.json").read_text())
assert _sp["values"] == VALUES
NAMES = dict(zip(_sp["values"], _sp["names"]))
cols = [RGB.get(v, (0.5, 0.5, 0.5)) for v in VALUES]
cols[IDX[50]] = (0.698, 0.133, 0.133); cols[IDX[24]] = (0, 0, 0.5)
LAB_CMAP = ListedColormap(cols); LAB_NORM = BoundaryNorm(np.arange(-0.5, len(VALUES) + 0.5), len(VALUES))
LUT = np.zeros(max(VALUES) + 1, np.int16); LUT[VALUES] = np.arange(len(VALUES))

# per-structure table: mean Dice over the 5 cases, Dice of the held-out case, mean of the 4 others, volume, region
w = pc.pivot_table(index="label", columns="case", values="dice")
st = (summ[summ.label > 0][["label", "structure", "dice_mean", "vol_gt_ml_mean"]]
      .rename(columns={"dice_mean": "dice", "vol_gt_ml_mean": "vol_ml"}).set_index("label"))
st["dice_held_out"] = w[HELD_OUT]; st["dice_train_templates"] = w.drop(columns=HELD_OUT).mean(axis=1)
st = st.reset_index().assign(region=lambda x: x.label.map(REGION))
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
display(pcm.set_index("case")[["dice", "abs_rel_vol_diff_pct"]].round(3).T)
''')

md("""
## 1. Overall: mean Dice over the 231 structures, per case

Each case's Dice averaged over the structures present (in the reference or the prediction). Red = the held-out case.
""")

code(r'''
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.bar(CASES, pcm.set_index("case").loc[CASES].dice, color=[CCOL[c] for c in CASES])
for i, c in enumerate(CASES):
    ax.text(i, pcm.set_index("case").dice[c] + 0.005, f"{pcm.set_index('case').dice[c]:.3f}", ha="center", fontsize=8)
ax.set_ylabel("Dice, mean of 231 structures"); ax.set_title(f"{MODEL} fold0 (red: {HELD_OUT}, held out by fold 0)")
ax.grid(axis="y", color="#ddd", lw=0.6); plt.tight_layout(); plt.show()
for f in ("held-out", "train-templates"):
    s = pd.read_csv(RES / f"summary_{f}.csv"); m = s[s.label == 0].iloc[0]
    print(f"{f:16s} n={int(m.n_cases)}  mean Dice {m.dice_mean:.3f}")
''')
ws("1")

md("""
## 2. Dice vs structure size

Per-structure mean Dice (over the 5 cases) vs mean reference volume. Size groups (mean reference volume):
< 0.064 mL, 0.064–0.64 mL, > 0.64 mL (the mL limits of the MRIxFields evaluation).
""")

code(r'''
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.scatter(st.vol_ml, st.dice, s=12, color="#2a78d6", alpha=0.7, edgecolor="none", label="mean of 5 cases")
ax.scatter(st.vol_ml, st.dice_held_out, s=8, color="#e0115f", alpha=0.5, edgecolor="none", label=HELD_OUT)
for x in (0.064, 0.64): ax.axvline(x, color="#999", lw=0.8, ls="--")
ax.set_xscale("log"); ax.set_xlabel("mean reference volume (mL, log)"); ax.set_ylabel("Dice"); ax.legend(frameon=False)
ax.grid(color="#eee", lw=0.6); plt.tight_layout(); plt.show()
display(sg.drop(columns=["contrast", "field"]).round(3))
print("Pearson r between log volume and mean Dice:", round(np.corrcoef(np.log(st.vol_ml.clip(1e-4)), st.dice)[0, 1], 2))
''')
ws("2")

md("""
## 3. Which structures? Best and worst, and per nxb18 region

Best and worst 15 structures by mean Dice over the 5 cases (only structures > 0.064 mL for the worst list), then the
mean Dice of the fine structures of each nxb18 region.
""")

code(r'''
show = ["label", "structure", "region", "vol_ml", "dice", "dice_held_out", "dice_train_templates"]
print("best 15:"); display(st.nlargest(15, "dice")[show].round(3))
print("worst 15 among structures > 0.064 mL:"); display(st[st.vol_ml > 0.064].nsmallest(15, "dice")[show].round(3))
reg = st.groupby("region").agg(n_structures=("label", "size"), total_ml=("vol_ml", "sum"), dice=("dice", "mean"),
                               dice_held_out=("dice_held_out", "mean")).sort_values("dice", ascending=False)
print("mean Dice of the fine structures in each nxb18 region:"); display(reg.round(3))
''')
ws("3")

md("""
## 4. Where do the errors go: inside the region or across regions?

For each reference structure (confusion matrix summed over the 5 cases), its voxels split into: **same label**;
**another structure of the same nxb18 region** (right region, wrong fine label); **another region**; **background**;
**CSF**. Averaged over the structures of each region (each structure weighted equally), and in total weighted by
volume.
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
                         other_region=row[other].sum() / n, background=row[0] / n, csf=row[IDX[24]] / n))
    return pd.DataFrame(rows)

K = ["same", "same_region", "other_region", "background", "csf"]
SPLIT = split_rows(CONF)
tot = SPLIT[K].mul(SPLIT.n, axis=0).sum() / SPLIT.n.sum()
eq = SPLIT[K].mean()
display((100 * pd.DataFrame({"volume-weighted": tot, "each structure equally": eq})).round(1).T)
t = SPLIT.groupby("region")[K].mean().mul(100).round(1)
t = t.assign(n_structures=SPLIT.groupby("region").size()).sort_values("same", ascending=False)
print("by region (mean over its structures):"); display(t)
fig, ax = plt.subplots(figsize=(10, 4.8))
left = np.zeros(len(t)); colors = ["#2a78d6", "#8fb8ea", "#eb6834", "#bbbbbb", "#000080"]
for k, col in zip(K, colors):
    ax.barh(range(len(t)), t[k], left=left, color=col, label=k); left += t[k].values
ax.set_yticks(range(len(t))); ax.set_yticklabels([f"{r} ({n})" for r, n in zip(t.index, t.n_structures)])
ax.invert_yaxis(); ax.set_xlabel("% of reference voxels (mean over the region's structures)")
ax.legend(ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0)); plt.tight_layout(); plt.show()
''')

code(r'''
# where do some large or notable structures go? (top 4 predicted labels, % of the reference structure, 5 cases)
def dest(l, k=4):
    i = IDX[l]; row = CONF[i] / CONF[i].sum(); o = np.argsort(-row)[:k]
    return ", ".join(f"{VALUES[j]} {NAMES.get(VALUES[j], '?')} {100 * row[j]:.0f}%" for j in o)
SHOW = [580, 611, 414, 384, 595, 597, 721, 846, 352, 310, 218, 354, 50]
with pd.option_context("display.max_colwidth", None):
    display(pd.DataFrame({"reference volume (mL, mean)": {f"{l} {NAMES.get(l)}": round(st.set_index('label').vol_ml.get(l, np.nan), 2) for l in SHOW},
                          "goes to": {f"{l} {NAMES.get(l)}": dest(l) for l in SHOW}}))
''')
ws("4")

md(f"""
## 5. Every case on the images

**image | manual reference | {MODEL} | disagreement** (any label difference), NextBrain LUT colors (ventricles
firebrick, CSF navy). Sagittal, coronal and axial slices through the centre of the labeled hemisphere. Then zooms on
the held-out case: thalamus, brainstem and hippocampus (selected by name: CA / dentate / subiculum / alveus / fimbria).
""")

code(r'''
canon = nib.as_closest_canonical
def load_case(case):
    im = canon(nib.load(IMG / f"{case}.nii.gz"))
    gt = np.asanyarray(canon(nib.load(GT / f"{case}.nii.gz")).dataobj).astype(np.int64)
    pr = np.asanyarray(canon(nib.load(PRED / f"{case}.nii.gz")).dataobj).astype(np.int64)
    assert gt.shape == pr.shape == im.shape[:3], (gt.shape, pr.shape, im.shape)
    d = dict(case=case, img=np.asanyarray(im.dataobj).astype(np.float32), gt=LUT[gt], pred=LUT[pr],
             zooms=im.header.get_zooms()[:3])
    d["lo"], d["hi"] = np.percentile(d["img"][d["gt"] > 0][::50], [1, 99.5])
    return d

take = lambda v, axis, i: np.rot90(np.take(v, i, axis=axis))
centroid = lambda m: [int(round(c)) for c in np.argwhere(m[::2, ::2, ::2]).mean(0) * 2]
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
        held = " (held out)" if d["case"] == HELD_OUT else ""
        for a, t in zip(axs, (f"{d['case']}{held}", "manual reference", MODEL, "disagreement")):
            a.set_title(t, fontsize=8)

def views(d, axes=(0, 1, 2), suptitle=None):
    cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(len(axes), 4, figsize=(13, 3.6 * len(axes)), squeeze=False)
    for k, ax_ in enumerate(axes):
        row(axs[k], d, ax_, cen[ax_], crop(d["gt"] > 0, ax_, 10), k == 0)
    if suptitle: fig.suptitle(suptitle, y=1.0)
    plt.tight_layout(); plt.show()

def zoom(d, region_names, title, margin=25, labels=None):
    sel = labels if labels is not None else [l for l in STRUCT if REGION.get(l) in region_names]
    labs = [IDX[l] for l in sel]
    m = np.isin(d["gt"], labs)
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
    out = pd.DataFrame({"name": [NAMES.get(l, "?") for l in s.index], "reference_mL": n.round(3), "dice": s.round(3)})
    print(f"{title}: {len(out)} structures, {100 * (g == p).mean():.0f} % of the region's reference voxels get the same "
          f"fine label, {100 * np.isin(p, labs).mean():.0f} % stay in the region")
    display(out.sort_values("reference_mL", ascending=False).head(12))

for c in CASES:
    d = load_case(c)
    views(d, suptitle=f"{c}   mean Dice (231 structures) {pcm.set_index('case').dice[c]:.3f}")
    if c == HELD_OUT:
        HO = d
    else:
        del d
''')

code(r'''
zoom(HO, ["White Thalamus", "Gray Thalamus"], f"{HELD_OUT}: thalamus (nuclei)")
zoom(HO, ["Gray Brainstem nuclei", "White Brainstem nuclei", "Substantia Nigra and STN and Red Nucleus"],
     f"{HELD_OUT}: brainstem", margin=20)
HIP = [l for l in STRUCT if re.search(r"_ca[1-4]|dentate_gyrus|subicul|alveus|fimbria|hippocamp", NAMES.get(l, ""))]
print(len(HIP), "hippocampal structures")
zoom(HO, None, f"{HELD_OUT}: hippocampus (subfields)", labels=HIP)
''')
ws("5")

md("""
## 6. Ventricles and CSF

The reference has the ventricles (scored as a structure) but no CSF: `results/per-case_csf.csv` gives the predicted
CSF volume and how much of it lies on labeled reference tissue; the total labeled volume of both.
""")

code(r'''
c2 = csf.set_index("case")
c2["csf_on_tissue_pct"] = 100 * c2.csf_on_ref_tissue_ml / c2.csf_pred_ml
c2["labeled_diff_pct"] = 100 * (c2.pred_labeled_ml - c2.ref_labeled_ml) / c2.ref_labeled_ml
v = pc[pc.label == 50].set_index("case")[["dice", "vol_gt_ml", "vol_pred_ml"]].add_prefix("ventricles_")
display(pd.concat([v, c2[["csf_pred_ml", "csf_on_tissue_pct", "ref_labeled_ml", "pred_labeled_ml", "labeled_diff_pct"]]],
                  axis=1).round(3))
print("reference label under the predicted CSF (% of the predicted CSF voxels, 5 cases):")
col = CONF[:, IDX[24]]; o = np.argsort(-col)[:6]
print(", ".join(f"{VALUES[j]} {NAMES.get(VALUES[j])} {100 * col[j] / col.sum():.0f}%" for j in o))
''')
ws("6")

md(f"""
## 7. Held-out case vs training-template cases

Per-structure Dice of {{HELD_OUT}} (its label map was not used to train fold 0) vs the mean of the 4 other cases (their
label maps were in the training set), and the size groups split the same way.
""".replace("{{HELD_OUT}}", "case-1"))

code(r'''
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(st.dice_train_templates, st.dice_held_out, s=10, c=np.log10(st.vol_ml.clip(1e-4)), cmap="viridis")
ax.plot([0, 1], [0, 1], color="#999", lw=0.8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel("mean Dice, 4 training-template cases"); ax.set_ylabel(f"Dice, {HELD_OUT} (held out)")
ax.set_title("each point = a structure (color = log10 volume)"); plt.tight_layout(); plt.show()
bins = [0, 0.064, 0.64, np.inf]; names = ["<0.064mL", "0.064-0.64mL", ">0.64mL"]
g = st.assign(size_group=pd.cut(st.vol_ml, bins, labels=names, right=False))
display(g.groupby("size_group", observed=True)[["dice_held_out", "dice_train_templates"]].mean().round(3))
d = (st.dice_held_out - st.dice_train_templates)
print(f"Dice({HELD_OUT}) minus mean Dice(4 training templates), over structures: mean {d.mean():+.3f}, median {d.median():+.3f}; "
      f"{(d < 0).sum()} of {d.notna().sum()} structures have a lower Dice on {HELD_OUT} than on the training templates")
''')
ws("7")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)",
                                                                "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

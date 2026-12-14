"""Write results-visual.ipynb (next to this file): this experiment's fold 0 on synthetic case-0 images of
nxb-5subj-csf/nxbsimplified/v0 vs their GT (nxbsimplified-csf), 232 structures. Visual check of results-summary.md.

Written 2026-12-10 from ../../../../nextbrain_5cases/nextbrain_nxbsimplified/fold0/make_results_visual.py (same
sections where they apply), changed for synthetic data: two image SETS (all_gaussians: > 200 intensity classes,
20l_gaussians: < 20) in the `contrast` column, the generator contrast (T1 / T2 / PD / FLAIR) in `field`; every image is
from template 0 (= case-1, held out by fold 0); prediction and GT are label INDICES (tables give raw values); CSF and
ventricles are in the GT and scored. Section 7 compares the two sets instead of held-out vs training templates.
The experiment name is read from the folder path, so the file is identical in e004 and e005.
The "What we see" texts come from what-we-see.md (sections "## <k>") in this folder.

Needs: results/ of evaluate_synthetic.py (per-case*.csv, summary_*.csv, confusion.npz).

    python make_results_visual.py
    jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb   (env nxb, from this folder)
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
EXP_NAME = HERE.parents[4].name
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
# {MODEL} (fold0) on synthetic case-0 images vs their GT, 232 nxbsimplified-csf structures: visual check of `results-summary.md`

**fold0** = `{EXP_NAME}` fold 0 (nnU-Net ResEnc M, 233-label nxbsimplified-csf space), on synthetic images of
`data/synthetic/nxb-5subj-csf/nxbsimplified/v0` generated from **template 0 = case-1** (held out by fold 0;
`predictions/synthetic/synth-tree-nxbsimplified/fold0/<set>/`, nnU-Net label indices, 0.4 mm).

- Two sets (CSVs `predictions/synthetic/synth-tree-nxbsimplified/case-0_<set>.csv`): **all_gaussians** = images with > 200 intensity classes
  (`len(plan.tree.class_names)`, high resolution: almost every structure has its own Gaussian), **20l_gaussians** =
  < 20 classes (low resolution: structures merged into few intensity classes).
- Reference: `labels/nxbsimplified-csf` of the data (has CSF and ventricles). Scored: 232 structures (every label but
  background).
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

HERE = Path.cwd()                      # <exp>/evaluation/synthetic/<synth>/nextbrain_nxbsimplified/fold0
ME = HERE.parents[7]                   # models_experiments
EXP = HERE.parents[4]
MODEL = EXP.name[:4]
DATA = ME / "data/synthetic/nxb-5subj-csf/nxbsimplified/v0"
RES = HERE / "results"
PRED = EXP / "predictions/synthetic" / HERE.parents[1].name / HERE.name
LIB = ME.parent / "libraries/nxb_mappings"
sys.path.insert(0, str(LIB))
from nxb_label_mapping import load_groups
NB_LUT = ME.parent / "libraries/nextbrain-utils/nextbrain_utils/lut/NextBrainLUT.txt"
SETS = ["all_gaussians", "20l_gaussians"]
SCOL = {"all_gaussians": "#2a78d6", "20l_gaussians": "#eb6834"}
assert PRED.exists()

pc = pd.read_csv(RES / "per-case.csv")
pcm = pd.read_csv(RES / "per-case_mean.csv")
summ = pd.read_csv(RES / "summary_contrast.csv")          # per set x structure (generator contrasts pooled)
sg = pd.read_csv(RES / "summary_size-group.csv")
Z = np.load(RES / "confusion.npz"); VALUES = Z["labels"].tolist(); CONF = {s: Z[s] for s in SETS}
IDX = {v: i for i, v in enumerate(VALUES)}

REGION = {}
for name, labs in load_groups(str(LIB / "mappings/nxbsimplified_to_nxb18.yaml")).items():
    for l in labs:
        REGION[int(l)] = name
STRUCT = summ[summ.label > 0].label.unique()
print("structures:", len(STRUCT), " without nxb18 region:", [l for l in STRUCT if l not in REGION])

RGB = {}
for line in NB_LUT.read_text().splitlines():
    p = line.split()
    if len(p) >= 5 and p[0].isdigit():
        RGB[int(p[0])] = tuple(int(x) / 255 for x in p[2:5])
_sp = json.loads((DATA / "label-spaces/nxbsimplified-csf.json").read_text())
assert _sp["values"] == VALUES
NAMES = dict(zip(_sp["values"], _sp["names"]))
cols = [RGB.get(v, (0.5, 0.5, 0.5)) for v in VALUES]
cols[IDX[50]] = (0.698, 0.133, 0.133); cols[IDX[24]] = (0, 0, 0.5)
LAB_CMAP = ListedColormap(cols); LAB_NORM = BoundaryNorm(np.arange(-0.5, len(VALUES) + 0.5), len(VALUES))

# per-structure table, one column per set: mean Dice over the images of the set, mean reference volume
st = (summ[summ.label > 0].pivot_table(index=["label", "structure"], columns="contrast", values="dice_mean")
      .rename(columns=lambda s: f"dice_{s}").reset_index())
st["vol_ml"] = st.label.map(summ[summ.label > 0].groupby("label").vol_gt_ml_mean.mean())
st["region"] = st.label.map(REGION)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
display(pcm.groupby("contrast")[["dice", "abs_rel_vol_diff_pct", "nb_visible_tissues", "resolution_mm"]]
        .agg(["mean", "std", "min", "max"]).round(3).T)
''')

md("""
## 1. Overall: mean Dice over the 232 structures, per image

Each image's Dice averaged over the structures present (in the reference or the prediction), per set and per generator
contrast, and against the acquisition resolution of the image (`plan.tree.resolution_mm`, largest spacing).
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
ax = axs[0]
for k, s in enumerate(SETS):
    d = pcm[pcm.contrast == s]
    for j, f in enumerate(sorted(pcm.field.unique())):
        v = d[d.field == f].dice
        ax.scatter(np.full(len(v), j + 0.18 * (2 * k - 1)) + np.random.default_rng(0).uniform(-0.05, 0.05, len(v)), v,
                   s=14, color=SCOL[s], label=s if j == 0 else None)
ax.set_xticks(range(pcm.field.nunique())); ax.set_xticklabels(sorted(pcm.field.unique()))
ax.set_xlabel("generator contrast"); ax.set_ylabel("Dice, mean of 232 structures"); ax.legend(frameon=False)
ax.grid(axis="y", color="#ddd", lw=0.6)
ax = axs[1]
for s in SETS:
    d = pcm[pcm.contrast == s]; ax.scatter(d.resolution_mm, d.dice, s=14, color=SCOL[s], label=s)
ax.set_xlabel("acquisition resolution (mm, largest spacing)"); ax.set_ylabel("Dice"); ax.grid(color="#eee", lw=0.6)
fig.suptitle(f"{MODEL} fold0, synthetic case-0 images"); plt.tight_layout(); plt.show()
display(pcm.groupby(["contrast", "field"]).dice.agg(["size", "mean", "std", "min", "max"]).round(3))
''')
ws("1")

md("""
## 2. Dice vs structure size

Per-structure mean Dice (over the images of a set) vs mean reference volume. Size groups (mean reference volume):
< 0.064 mL, 0.064–0.64 mL, > 0.64 mL (the mL limits of the real-data evaluations).
""")

code(r'''
fig, ax = plt.subplots(figsize=(6.5, 4))
for s in SETS:
    ax.scatter(st.vol_ml, st[f"dice_{s}"], s=10, color=SCOL[s], alpha=0.6, edgecolor="none", label=s)
for x in (0.064, 0.64): ax.axvline(x, color="#999", lw=0.8, ls="--")
ax.set_xscale("log"); ax.set_xlabel("mean reference volume (mL, log)"); ax.set_ylabel("Dice"); ax.legend(frameon=False)
ax.grid(color="#eee", lw=0.6); plt.tight_layout(); plt.show()
display(sg.round(3))
for s in SETS:
    print(s, "Pearson r between log volume and mean Dice:",
          round(np.corrcoef(np.log(st.vol_ml.clip(1e-4)), st[f"dice_{s}"])[0, 1], 2))
''')
ws("2")

md("""
## 3. Which structures? Best and worst, and per nxb18 region

Best and worst 15 structures by mean Dice on all_gaussians (worst: only structures > 0.064 mL), then the mean Dice of
the fine structures of each nxb18 region, per set.
""")

code(r'''
show = ["label", "structure", "region", "vol_ml", "dice_all_gaussians", "dice_20l_gaussians"]
print("best 15 (all_gaussians):"); display(st.nlargest(15, "dice_all_gaussians")[show].round(3))
print("worst 15 among structures > 0.064 mL (all_gaussians):")
display(st[st.vol_ml > 0.064].nsmallest(15, "dice_all_gaussians")[show].round(3))
reg = st.groupby("region").agg(n_structures=("label", "size"), total_ml=("vol_ml", "sum"),
                               dice_all_gaussians=("dice_all_gaussians", "mean"),
                               dice_20l_gaussians=("dice_20l_gaussians", "mean")).sort_values("dice_all_gaussians", ascending=False)
print("mean Dice of the fine structures in each nxb18 region:"); display(reg.round(3))
''')
ws("3")

md("""
## 4. Where do the errors go: inside the region or across regions?

For each reference structure (confusion matrix summed over the images of a set), its voxels split into: **same
label**; **another structure of the same nxb18 region**; **another region**; **background**. Averaged over the
structures of each region (each structure weighted equally), and in total weighted by volume.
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
                         other_region=row[other].sum() / n, background=row[0] / n))
    return pd.DataFrame(rows)

K = ["same", "same_region", "other_region", "background"]
SPLIT = {s: split_rows(CONF[s]) for s in SETS}
tab = {}
for s in SETS:
    S = SPLIT[s]
    tab[(s, "volume-weighted")] = S[K].mul(S.n, axis=0).sum() / S.n.sum()
    tab[(s, "each structure equally")] = S[K].mean()
display((100 * pd.DataFrame(tab).T).round(1))
fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
order = SPLIT["all_gaussians"].groupby("region")["same"].mean().sort_values(ascending=False).index
for ax, s in zip(axs, SETS):
    t = SPLIT[s].groupby("region")[K].mean().mul(100).reindex(order)
    left = np.zeros(len(t))
    for k, col in zip(K, ["#2a78d6", "#8fb8ea", "#eb6834", "#bbbbbb"]):
        ax.barh(range(len(t)), t[k], left=left, color=col, label=k); left += t[k].values
    ax.set_yticks(range(len(t))); ax.set_yticklabels(t.index); ax.invert_yaxis(); ax.set_title(s)
    ax.set_xlabel("% of reference voxels (mean over the region's structures)")
axs[0].legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(1.0, 1.06)); plt.tight_layout(); plt.show()
''')

code(r'''
# where do some large or notable structures go? (top 4 predicted labels, % of the reference structure, per set)
def dest(M, l, k=4):
    i = IDX[l]; row = M[i] / M[i].sum(); o = np.argsort(-row)[:k]
    return ", ".join(f"{VALUES[j]} {NAMES.get(VALUES[j], '?')} {100 * row[j]:.0f}%" for j in o)
SHOW = [580, 611, 414, 384, 595, 597, 721, 846, 352, 310, 218, 354, 50, 24]
with pd.option_context("display.max_colwidth", None):
    display(pd.DataFrame({f"goes to ({s})": {f"{l} {NAMES.get(l)}": dest(CONF[s], l) for l in SHOW} for s in SETS}))
''')
ws("4")

md(f"""
## 5. Images

**image | reference | {MODEL} | disagreement** (any label difference), NextBrain LUT colors (ventricles firebrick,
CSF navy), for the image with the median Dice of each set: sagittal, coronal and axial slices through the centre of the
labeled volume. Then zooms on the all_gaussians image: thalamus, brainstem and hippocampus.
""")

code(r'''
canon = nib.as_closest_canonical
def load_case(set_, case):
    im = canon(nib.load(DATA / "images" / f"{case}.nii.gz"))
    gt = np.asanyarray(canon(nib.load(DATA / "labels/nxbsimplified-csf" / f"{case}.nii.gz")).dataobj).astype(np.int64)
    pr = np.asanyarray(canon(nib.load(PRED / set_ / f"{case}.nii.gz")).dataobj).astype(np.int64)
    assert gt.shape == pr.shape == im.shape[:3], (gt.shape, pr.shape, im.shape)
    d = dict(case=case, set=set_, img=np.asanyarray(im.dataobj).astype(np.float32), gt=gt, pred=pr,
             zooms=im.header.get_zooms()[:3])
    d["lo"], d["hi"] = np.percentile(d["img"][d["gt"] > 0][::20], [1, 99.5])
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
        for a, t in zip(axs, (f"{d['case']} ({d['set']})", "reference", MODEL, "disagreement")):
            a.set_title(t, fontsize=8)

def views(d, suptitle=None):
    cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(3, 4, figsize=(13, 10.8), squeeze=False)
    for k, ax_ in enumerate((0, 1, 2)):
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

SHOWN = {}
for s in SETS:
    d_ = pcm[pcm.contrast == s].sort_values("dice").reset_index(drop=True)
    r = d_.iloc[len(d_) // 2]
    SHOWN[s] = r.case
    d = load_case(s, r.case)
    views(d, suptitle=f"{s}: {r.case} ({r.field}, {r.nb_visible_tissues} intensity classes, resolution "
                      f"{r.resolution_mm:.2f} mm)   mean Dice {r.dice:.3f}")
    if s == "all_gaussians":
        HO = d
    else:
        del d
''')

code(r'''
zoom(HO, ["White Thalamus", "Gray Thalamus"], f"{HO['case']}: thalamus (nuclei)")
zoom(HO, ["Gray Brainstem nuclei", "White Brainstem nuclei", "Substantia Nigra and STN and Red Nucleus"],
     f"{HO['case']}: brainstem", margin=20)
HIP = [l for l in STRUCT if re.search(r"_ca[1-4]|dentate_gyrus|subicul|alveus|fimbria|hippocamp", NAMES.get(l, ""))]
print(len(HIP), "hippocampal structures")
zoom(HO, None, f"{HO['case']}: hippocampus (subfields)", labels=HIP)
''')
ws("5")

md("""
## 6. Ventricles and CSF

Both are in the synthetic reference and scored like the other structures: Dice and volumes per image.
""")

code(r'''
v = pc[pc.label.isin([24, 50])].pivot_table(index=["contrast", "case"], columns="structure",
                                            values=["dice", "vol_gt_ml", "vol_pred_ml"])
display(v.groupby("contrast").agg(["mean", "min", "max"]).round(3).T)
for s in SETS:
    col = CONF[s][:, IDX[24]]; o = np.argsort(-col)[:6]
    print(f"{s}: reference label under the predicted CSF:",
          ", ".join(f"{VALUES[j]} {NAMES.get(VALUES[j])} {100 * col[j] / col.sum():.0f}%" for j in o))
''')
ws("6")

md("""
## 7. all_gaussians vs 20l_gaussians

Per-structure mean Dice on the images with almost one Gaussian per structure (all_gaussians) vs the images with < 20
intensity classes (20l_gaussians), and the size groups split the same way. Both sets come from the same label map
(template 0), with different random deformations.
""")

code(r'''
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(st.dice_all_gaussians, st.dice_20l_gaussians, s=10, c=np.log10(st.vol_ml.clip(1e-4)), cmap="viridis")
ax.plot([0, 1], [0, 1], color="#999", lw=0.8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel("mean Dice, all_gaussians"); ax.set_ylabel("mean Dice, 20l_gaussians")
ax.set_title("each point = a structure (color = log10 volume)"); plt.tight_layout(); plt.show()
d = st.dice_all_gaussians - st.dice_20l_gaussians
print(f"Dice(all_gaussians) minus Dice(20l_gaussians), over structures: mean {d.mean():+.3f}, median {d.median():+.3f}; "
      f"{(d > 0).sum()} of {d.notna().sum()} structures have a higher Dice on all_gaussians")
reg7 = st.assign(diff=d).groupby("region")["diff"].mean().sort_values()
print("by nxb18 region, mean of Dice(all_gaussians) - Dice(20l_gaussians):"); display(reg7.round(3).to_frame())
print("structures with the largest difference:")
display(st.assign(diff=d).sort_values("diff")[["label", "structure", "region", "vol_ml", "dice_all_gaussians",
                                                 "dice_20l_gaussians", "diff"]].iloc[np.r_[0:8, -8:0]].round(3))
''')
ws("7")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)",
                                                                "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

"""Write results-visual.ipynb (next to this file): e004 fold0 ("e004") vs e005 fold0 ("e005") on synthetic case-0 images
of nxb-5subj-csf/nxb18/v0 (the training data of e004), 232 nxbsimplified-csf structures vs the synthetic GT. Visual
check of results-summary.md.

Written 2026-12-11 from ../../nxbsimplified_synth-tree-nxbsimplififed/e004_hemis_vs_e005_hemis/make_results_visual.py
(same sections), changed for this data: DATA = nxb-5subj-csf/nxb18/v0, one image set (case-0_first-50, 50 paired
images, 19 intensity classes each); results and predictions in .../synthetic/synth-fixed-nxb18/; section 7 shows the
image where e005 is most above e004 AND the one where e004 is most above e005.
Image rows: image | reference | e005 | e004 | where e004 and e005 differ.
Needs: results/ of compare_synthetic.py (run.sh), the results/ of both evaluations (confusion.npz), both predictions
(predictions/synthetic/synth-fixed-nxb18/fold0/<set>) and libraries/nxb_mappings (nxb18 regions).
The "What we see" texts come from what-we-see.md (sections "## <k>") in this folder.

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
if (HERE / "what-we-see.md").exists():
    for block in (HERE / "what-we-see.md").read_text().split("\n## ")[1:]:
        k, txt = block.split("\n", 1)
        WS[k.strip()] = txt.strip()
ws = lambda k: md("**What we see.**\n" + WS.get(k, "(to be filled)"))

md("""
# e004 vs e005 on the 232 nxbsimplified-csf structures, on synthetic case-0 images (nxb18 intensity tree)

Both models are nnU-Net ResEnc M fold 0 trained on the same synthetic label maps (`nxb-5subj-csf`) and the same
233-label space **nxbsimplified-csf**; only the synthetic training images differ:
**e004** = `e004_nxbsimplified-csf_synth-fixed-nxb18_resencM`, images from the **nxb18** intensity tree;
**e005** = `e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM`, images from the **nxbsimplified** intensity tree.
Test images: `data/synthetic/nxb-5subj-csf/nxb18/v0` (= **e004's training data / generator**) from **template 0 =
case-1**, held out by fold 0 in both models; reference = their synthetic GT (`labels/nxbsimplified-csf`, has CSF and
ventricles). Scored: 232 structures (every label but background).

- **case-0_first-50**: the first 50 case-0 images by id (19 intensity classes each, 0.40–2.88 mm). CSV:
  `experiments/nnunet/e004_*/predictions/synthetic/synth-fixed-nxb18/case-0_first-50.csv`. e004's predictions are its
  nnU-Net fold-0 validation export (links); e005's come from `nnUNetv2_predict`
  (`e005_*/predictions/synthetic/synth-fixed-nxb18/run.sh`).
- **Sign convention: Δ = Dice(e004) − Dice(e005).** Δ < 0 means e005 has the higher Dice, Δ > 0 means e004 has it.
  "e004 higher" / "e005 higher" always name the model with the higher Dice.
- Each model alone: `experiments/nnunet/e00{4,5}_*/evaluation/synthetic/synth-fixed-nxb18/nextbrain_nxbsimplified/fold0/`.
  The mirror comparison on e005's generator: `evaluation/synthetic/nxbsimplified_synth-tree-nxbsimplififed/e004_hemis_vs_e005_hemis/`.
- Kernel: conda env `nxb`.
""")


code(r'''
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from IPython.display import display

HERE = Path.cwd()                      # models_experiments/evaluation/synthetic/<space>/<name>
ME = HERE.parents[3]                   # models_experiments
EXPD = ME / "experiments/nnunet"
DATA = ME / "data/synthetic/nxb-5subj-csf/nxb18/v0"
CMP = HERE / "results"
V = ("e005", "e004")                   # reference, candidate
SETS = ["case-0_first-50"]
SET0 = SETS[0]
SCOL = {SET0: "#2a78d6"}
E4 = EXPD / "e004_nxbsimplified-csf_synth-fixed-nxb18_resencM"
E5 = EXPD / "e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM"
L = "evaluation/synthetic/synth-fixed-nxb18/nextbrain_nxbsimplified/fold0/results"
RES = {"e004": E4 / L, "e005": E5 / L}
PRED = {"e004": E4 / "predictions/synthetic/synth-fixed-nxb18/fold0", "e005": E5 / "predictions/synthetic/synth-fixed-nxb18/fold0"}
TITLE = {"e005": "e005 (nxbsimplified-tree images)", "e004": "e004 (nxb18-tree images)"}
LIB = ME.parent / "libraries/nxb_mappings"
sys.path.insert(0, str(LIB))
from nxb_label_mapping import load_groups
NB_LUT = ME.parent / "libraries/nextbrain-utils/nextbrain_utils/lut/NextBrainLUT.txt"
SIZES = ["<0.064mL", "0.064-0.64mL", ">0.64mL"]
assert ME.joinpath("registry").is_dir() and all(p.exists() for p in PRED.values()), "run from this folder"

cmp_s = pd.read_csv(CMP / "compare_synthetic_set.csv")
cmp_pc = pd.read_csv(CMP / "compare_synthetic_per-case.csv")
cmp_sg = pd.read_csv(CMP / "compare_synthetic_size-group.csv")
cmp_rg = pd.read_csv(CMP / "compare_synthetic_region.csv")
cmp_sf = pd.read_csv(CMP / "compare_synthetic_set-field.csv")
pm = (cmp_pc.groupby(["contrast", "field", "case"])[["dice_e005", "dice_e004", "dice_diff"]].mean()
      .reset_index().rename(columns={"contrast": "set", "dice_diff": "delta_e004_minus_e005"}))
CONF = {(v, s): np.load(RES[v] / "confusion.npz")[s] for v in V for s in SETS}
VALUES = np.load(RES["e004"] / "confusion.npz")["labels"].tolist(); IDX = {l: i for i, l in enumerate(VALUES)}
REGION = {int(l): g for g, labs in load_groups(str(LIB / "mappings/nxbsimplified_to_nxb18.yaml")).items() for l in labs}
_sp = json.loads((DATA / "label-spaces/nxbsimplified-csf.json").read_text())
assert _sp["values"] == VALUES
NAMES = dict(zip(_sp["values"], _sp["names"]))
RGB = {}
for line in NB_LUT.read_text().splitlines():
    p = line.split()
    if len(p) >= 5 and p[0].isdigit():
        RGB[int(p[0])] = tuple(int(x) / 255 for x in p[2:5])
cols = [RGB.get(v, (0.5, 0.5, 0.5)) for v in VALUES]
cols[IDX[50]] = (0.698, 0.133, 0.133); cols[IDX[24]] = (0, 0, 0.5)
LAB_CMAP = ListedColormap(cols); LAB_NORM = BoundaryNorm(np.arange(-0.5, len(VALUES) + 0.5), len(VALUES))
S = cmp_s[cmp_s.label > 0].rename(columns={"dice_diff_mean": "delta_e004_minus_e005"}).copy()
STRUCT = sorted(S.label.unique())
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "font.size": 9})
print(f"{len(pm)} paired images, {len(STRUCT)} structures")
''')

md("""
## 1. Overall: mean Dice of the 232 structures, paired per image

`results/compare_synthetic_set.csv` (label 0 = per-image mean over the structures). Left: each line goes from e005's
Dice to e004's Dice for one image (going down = e005 higher). Right: per structure and set, the mean Δ = Dice(e004) −
Dice(e005) over the images (left of 0 = e005 higher).
""")

code(r'''
t = cmp_s[cmp_s.label == 0].set_index("set")[["n_cases", "dice_e005", "dice_e004", "dice_diff_mean", "pct_cases_improved", "wilcoxon_p"]]
display(t.rename(columns={"dice_diff_mean": "delta_e004_minus_e005", "pct_cases_improved": "pct_images_e004_higher"}).round(4))
display(cmp_sf[cmp_sf.label == 0].set_index(["set", "field"])[["n_cases", "dice_e005", "dice_e004", "dice_diff_mean", "wilcoxon_p"]]
        .rename(columns={"dice_diff_mean": "delta_e004_minus_e005"}).round(4))
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
ax = axs[0]
for k, s in enumerate(SETS):
    for r in pm[pm.set == s].itertuples():
        ax.plot([2 * k, 2 * k + 1], [r.dice_e005, r.dice_e004], "-o", ms=3, lw=0.7, color=SCOL[s], alpha=0.7)
ax.set_xticks(range(2 * len(SETS))); ax.set_xticklabels(["e005", "e004"] * len(SETS)); ax.set_xlim(-0.4, 2 * len(SETS) - 0.6)
for k, s in enumerate(SETS): ax.text(2 * k + 0.5, ax.get_ylim()[1], s, ha="center", va="bottom", color=SCOL[s])
ax.set_ylabel("mean Dice (232 structures)"); ax.grid(axis="y", color="#eee")
ax = axs[1]
for s in SETS:
    ax.hist(S[S.set == s].delta_e004_minus_e005, bins=40, color=SCOL[s], alpha=0.5, label=s)
ax.axvline(0, color="#333", lw=0.8); ax.legend(frameon=False)
ax.set_xlabel("per-structure mean Δ = Dice(e004) − Dice(e005)\n(< 0: e005 higher, > 0: e004 higher)"); ax.set_ylabel("structures")
plt.tight_layout(); plt.show()
for s in SETS:
    q = S[S.set == s]; sig = q.wilcoxon_p < 0.05
    print(f"{s}: structures with e004 higher {(q.delta_e004_minus_e005 > 0).sum()} ({(sig & (q.delta_e004_minus_e005 > 0)).sum()} with p<0.05 over images), "
          f"with e005 higher {(q.delta_e004_minus_e005 < 0).sum()} ({(sig & (q.delta_e004_minus_e005 < 0)).sum()} with p<0.05)")
''')
ws("1")

md("""
## 2. By structure size

Per-image mean Dice over the structures of each size group, paired (`results/compare_synthetic_size-group.csv`;
p over images = Wilcoxon of the per-image group means, p over structures = Wilcoxon of the structures' mean Δ).
Then the per-structure mean Δ = Dice(e004) − Dice(e005) vs mean reference volume (below 0 = e005 higher); filled =
p < 0.05 over the images of the set.
""")

code(r'''
display(cmp_sg.set_index(["set", "size_group"])[["n_structures", "n_cases", "dice_e005", "dice_e004", "dice_diff_mean_e004_minus_e005",
    "n_cases_e004_higher", "wilcoxon_p_over_cases", "n_structures_e004_higher", "n_structures_e005_higher", "wilcoxon_p_over_structures"]].round(4))
fig, axs = plt.subplots(1, len(SETS), figsize=(6.5 * len(SETS), 4), sharey=True, squeeze=False); axs = axs[0]
for ax, s in zip(axs, SETS):
    q = S[S.set == s]; sig = q.wilcoxon_p < 0.05
    ax.scatter(q.vol_gt_ml[~sig], q.delta_e004_minus_e005[~sig], s=12, facecolor="none", edgecolor=SCOL[s], lw=0.7)
    ax.scatter(q.vol_gt_ml[sig], q.delta_e004_minus_e005[sig], s=12, color=SCOL[s])
    for x in (0.064, 0.64): ax.axvline(x, color="#999", lw=0.8, ls="--")
    ax.axhline(0, color="#333", lw=0.8); ax.set_xscale("log"); ax.grid(color="#eee", lw=0.6)
    ax.set_xlabel("mean reference volume (mL, log)"); ax.set_title(f"{s} (filled: p < 0.05 over images)")
axs[0].set_ylabel("mean Δ = Dice(e004) − Dice(e005)\n(< 0: e005 higher)")
plt.tight_layout(); plt.show()
''')
ws("2")

md("""
## 3. By nxb18 region

Per-image mean Dice over the fine structures of each nxb18 region, paired (`results/compare_synthetic_region.csv`);
cell = Δ = Dice(e004) − Dice(e005) (blue / > 0: e004 higher, red / < 0: e005 higher); in brackets the number of the
region's structures with e004 higher / with e005 higher (by the structure's mean Δ).
""")

code(r'''
R = cmp_rg.pivot(index="region", columns="set", values="dice_diff_mean_e004_minus_e005")[SETS]
nb = cmp_rg.pivot(index="region", columns="set", values="n_structures_e004_higher")[SETS]
nw = cmp_rg.pivot(index="region", columns="set", values="n_structures_e005_higher")[SETS]
ns = cmp_rg.groupby("region").n_structures.first()
order = R[SET0].sort_values(ascending=False).index; R, nb, nw = R.loc[order], nb.loc[order], nw.loc[order]
fig, ax = plt.subplots(figsize=(3 + 2 * len(SETS), 7))
im = ax.imshow(R.values, cmap="RdBu", norm=TwoSlopeNorm(0, -0.15, 0.15), aspect="auto")
for (r, cc), v in np.ndenumerate(R.values):
    ax.text(cc, r, f"{v:+.3f}\n({nb.values[r, cc]}/{nw.values[r, cc]})", ha="center", va="center", fontsize=6.5,
            color="white" if abs(v) > 0.1 else "#222")
ax.set_xticks(range(len(SETS))); ax.set_xticklabels(SETS)
ax.set_yticks(range(len(R))); ax.set_yticklabels([f"{r} ({ns[r]})" for r in R.index], fontsize=8)
ax.set_title("Δ = Dice(e004) − Dice(e005), mean of the region's fine structures\nblue: e004 higher, red: e005 higher; (n structures e004 higher / e005 higher)")
fig.colorbar(im, ax=ax, shrink=0.6); plt.tight_layout(); plt.show()
display(cmp_rg.set_index(["region", "set"]).loc[order][["n_structures", "dice_e005", "dice_e004",
        "dice_diff_mean_e004_minus_e005", "n_cases_e004_higher", "wilcoxon_p_over_cases"]].round(3))
''')
ws("3")

md("""
## 4. Which structures change most?

Structures > 0.064 mL ranked by the mean Δ = Dice(e004) − Dice(e005) over the images: first where e004 is most above
e005, then where e005 is most above e004; with the per-structure Wilcoxon p over the images.
""")

code(r'''
w = S.pivot_table(index=["label", "structure", "region"], columns="set",
                  values=["vol_gt_ml", "dice_e005", "dice_e004", "delta_e004_minus_e005", "pct_cases_improved", "wilcoxon_p"])
w.columns = [f"{m}_{s}" for m, s in w.columns]
w = w.reset_index()
cols = ["label", "structure", "region", f"vol_gt_ml_{SET0}"] + [f"{m}_{s}" for s in SETS for m in
        ("dice_e005", "dice_e004", "delta_e004_minus_e005", "pct_cases_improved", "wilcoxon_p")]
big = w[w[f"vol_gt_ml_{SET0}"] > 0.064]
with pd.option_context("display.max_colwidth", 40):
    print("e004 higher than e005, largest differences (structures > 0.064 mL):")
    display(big.nlargest(15, f"delta_e004_minus_e005_{SET0}")[cols].round(3))
    print("e005 higher than e004, largest differences (structures > 0.064 mL):")
    display(big.nsmallest(15, f"delta_e004_minus_e005_{SET0}")[cols].round(3))
sig = {s: S[(S.set == s) & (S.wilcoxon_p < 0.05)] for s in SETS}
display(pd.DataFrame({**{f"e004_higher_p<0.05_{s}": sig[s][sig[s].delta_e004_minus_e005 > 0].region.value_counts() for s in SETS},
                      **{f"e005_higher_p<0.05_{s}": sig[s][sig[s].delta_e004_minus_e005 < 0].region.value_counts() for s in SETS},
                      "n_structures": S[S.set == SETS[0]].region.value_counts()}).fillna(0).astype(int)
        .sort_values("n_structures", ascending=False))
''')
ws("4")

md("""
## 5. Where do the errors go: inside the region or across regions?

From the confusion matrices of both evaluations (images of a set summed): each reference structure's voxels split
into **same label**, **another structure of the same nxb18 region**, **another region**, **background**; mean over
structures (each weighted equally) and volume-weighted. Then where some notable structures go.
""")

code(r'''
K = ["same", "same_region", "other_region", "background"]
def split_rows(M):
    rows = []
    for l in STRUCT:
        i = IDX[l]; row = M[i].astype(float); n = row.sum()
        if n == 0: continue
        same_reg = [IDX[x] for x in STRUCT if REGION.get(x) == REGION.get(l) and x != l]
        other = [IDX[x] for x in STRUCT if REGION.get(x) != REGION.get(l)]
        rows.append(dict(label=l, region=REGION.get(l), n=n, same=row[i] / n, same_region=row[same_reg].sum() / n,
                         other_region=row[other].sum() / n, background=row[0] / n))
    return pd.DataFrame(rows)
SPLIT = {k: split_rows(M) for k, M in CONF.items()}
eq = pd.DataFrame({f"{v} {s}": 100 * SPLIT[(v, s)][K].mean() for s in SETS for v in V})
vw = pd.DataFrame({f"{v} {s}": 100 * SPLIT[(v, s)][K].mul(SPLIT[(v, s)].n, axis=0).sum() / SPLIT[(v, s)].n.sum() for s in SETS for v in V})
print("% of reference voxels, mean over structures (each weighted equally):"); display(eq.round(1).T)
print("% of reference voxels, volume-weighted:"); display(vw.round(1).T)
byreg = pd.concat({f"{v} {s}": SPLIT[(v, s)].groupby("region")["same"].mean().mul(100) for s in SETS for v in V}, axis=1)
for s in SETS:
    byreg[f"e004 − e005 {s}"] = byreg[f"e004 {s}"] - byreg[f"e005 {s}"]
print("same-label % by region (mean over its structures):")
display(byreg.sort_values(f"e004 − e005 {SET0}", ascending=False).round(1))

def dest(M, l, k=3):
    row = M[IDX[l]] / M[IDX[l]].sum(); o = np.argsort(-row)[:k]
    return ", ".join(f"{VALUES[j]} {NAMES.get(VALUES[j], '?')[:22]} {100 * row[j]:.0f}%" for j in o)
SHOW = [580, 611, 414, 597, 721, 352, 310, 384, 354, 50, 24]
with pd.option_context("display.max_colwidth", None):
    print(f"{SET0}:")
    display(pd.DataFrame({v: {f"{l} {NAMES.get(l)}": dest(CONF[(v, SET0)], l) for l in SHOW} for v in V}))
''')
ws("5")

md("""
## 6. Images: the median-Δ image

**image | reference | e005 | e004 | e004 ≠ e005** (NextBrain LUT colors; ventricles firebrick, CSF navy).
Sagittal / coronal / axial slices of the image with the median Δ of each set, then zooms on the thalamus, the
brainstem and the hippocampus of that image with, per model, the % of the region's reference voxels that
get the same fine label / stay in the region.
""")

code(r'''
canon = nib.as_closest_canonical
def load_case(set_, case):
    im = canon(nib.load(DATA / "images" / f"{case}.nii.gz"))
    gt = np.asanyarray(canon(nib.load(DATA / "labels/nxbsimplified-csf" / f"{case}.nii.gz")).dataobj).astype(np.int64)
    d = dict(case=case, set=set_, img=np.asanyarray(im.dataobj).astype(np.float32), gt=gt, zooms=im.header.get_zooms()[:3])
    for v in V:
        pr = np.asanyarray(canon(nib.load(PRED[v] / set_ / f"{case}.nii.gz")).dataobj).astype(np.int64)
        assert pr.shape == gt.shape == im.shape[:3]; d[v] = pr
    d["lo"], d["hi"] = np.percentile(d["img"][d["gt"] > 0][::20], [1, 99.5])
    return d

take = lambda vol, axis, i: np.rot90(np.take(vol, i, axis=axis))
centroid = lambda m: [int(round(c)) for c in np.argwhere(m[::2, ::2, ::2]).mean(0) * 2]
def crop(mask, axis, margin):
    r, c = np.where(np.rot90(mask.any(axis=axis)))
    return slice(max(r.min() - margin, 0), r.max() + margin), slice(max(c.min() - margin, 0), c.max() + margin)

def row(axs, d, axis, idx, box, title):
    im = take(d["img"], axis, idx)[box]; segs = {k: take(d[k], axis, idx)[box] for k in ("gt",) + V}
    for a in axs:
        a.imshow(im, cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none"); a.set_xticks([]); a.set_yticks([])
    for a, key in zip(axs[1:4], ("gt",) + V):
        a.imshow(np.ma.masked_equal(segs[key], 0), cmap=LAB_CMAP, norm=LAB_NORM, alpha=0.75, interpolation="none")
    diff = segs["e004"] != segs["e005"]
    axs[4].imshow(np.ma.masked_where(~diff, np.ones_like(diff, float)), cmap=ListedColormap(["#e0115f"]), alpha=0.7,
                  interpolation="none")
    if title:
        for a, t in zip(axs, (f"{d['case']} ({d['set']})", "reference", TITLE["e005"], TITLE["e004"], "e004 ≠ e005")):
            a.set_title(t, fontsize=8)

def views(d, axes=(0, 1, 2), suptitle=None):
    cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(len(axes), 5, figsize=(16, 3.9 * len(axes)), squeeze=False)
    for i, ax_ in enumerate(axes):
        row(axs[i], d, ax_, cen[ax_], crop(d["gt"] > 0, ax_, 10), i == 0)
    if suptitle: fig.suptitle(suptitle, y=1.0)
    plt.tight_layout(); plt.show()

def zoom(d, regions, title, margin=25, labels=None):
    sel = labels if labels is not None else [l for l in STRUCT if REGION.get(l) in regions]
    labs = [IDX[l] for l in sel]; m = np.isin(d["gt"], labs)
    cen = centroid(m)
    fig, axs = plt.subplots(3, 5, figsize=(15, 9.5))
    for i, ax_ in enumerate((0, 1, 2)):
        row(axs[i], d, ax_, cen[ax_], crop(m, ax_, margin), i == 0)
    fig.suptitle(title, y=1.0); plt.tight_layout(); plt.show()
    g = d["gt"][m]; stats = {}
    for v in V:
        p = d[v][m]; stats[v] = {"same fine label %": 100 * (g == p).mean(), "stays in region %": 100 * np.isin(p, labs).mean()}
    tab = {}
    for i in np.unique(g):
        a = d["gt"] == i
        tab[VALUES[i]] = {"name": NAMES.get(VALUES[i], "?"), "reference_mL": (g == i).sum() * np.prod(d["zooms"]) / 1000,
                          **{f"dice_{v}": 2 * (a & (d[v] == i)).sum() / (a.sum() + (d[v] == i).sum()) for v in V}}
    print(title, {v: {kk: round(x, 1) for kk, x in s.items()} for v, s in stats.items()})
    out = pd.DataFrame(tab).T; out["reference_mL"] = out.reference_mL.astype(float)
    display(out.sort_values("reference_mL", ascending=False).head(12).round(3))

for s in SETS:
    q = pm[pm.set == s].sort_values("delta_e004_minus_e005").reset_index(drop=True); r = q.iloc[len(q) // 2]
    d = load_case(s, r.case)
    views(d, suptitle=f"{s}: {r.case} ({r.field}), median Δ   Dice e005 {r.dice_e005:.3f} → e004 {r.dice_e004:.3f}")
    if s == SET0:
        zoom(d, ["White Thalamus", "Gray Thalamus"], f"{r.case}: thalamus (nuclei)")
        zoom(d, ["Gray Brainstem nuclei", "White Brainstem nuclei", "Substantia Nigra and STN and Red Nucleus"],
             f"{r.case}: brainstem", margin=20)
        HIP = [l for l in STRUCT if re.search(r"_ca[1-4]|dentate_gyrus|subicul|alveus|fimbria|hippocamp", NAMES.get(l, ""))]
        zoom(d, None, f"{r.case}: hippocampus ({len(HIP)} subfield / layer labels)", labels=HIP)
    del d
''')
ws("6")

md("""
## 7. The images where e005 is most above e004, and where e004 is most above e005

The images with the most negative and the most positive Δ = Dice(e004) − Dice(e005) (per-image mean over the 232
structures): slices and the structures with the largest differences in each (first those where e005 is higher, then
those where e004 is higher).
""")

code(r'''
for idx, what in ((pm.delta_e004_minus_e005.idxmin(), "e005 most above e004 (lowest Δ)"),
                  (pm.delta_e004_minus_e005.idxmax(), "e004 most above e005 (highest Δ)")):
    r = pm.loc[idx]
    views(load_case(r.set, r.case), suptitle=f"{r.case} ({r.set}, {r.field}): {what}   Dice e005 {r.dice_e005:.3f}, e004 {r.dice_e004:.3f}")
    q = cmp_pc[(cmp_pc.case == r.case) & (cmp_pc.vol_gt_ml > 0.064)].sort_values("dice_diff")
    print(f"{r.case}: largest |Δ| (reference volume > 0.064 mL); dice_diff = Dice(e004) − Dice(e005), first e005 higher, then e004 higher:")
    display(pd.concat([q.head(6), q.tail(6)])[["label", "structure", "region", "vol_gt_ml", "dice_e005", "dice_e004", "dice_diff"]].round(3))
''')
ws("7")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)", "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

"""Write results-visual.ipynb (next to this file): e004 hemis_fold0 ("e004") vs e005 hemis_fold0 ("e005") on the 230
nxbsimplified structures (raw predictions vs NextBrain native simplified), MRIxFields 7T only. Visual check of
results-summary.md.

Written 2026-12-08. Sections follow ../../nxb16/e004_hemis_vs_e005_hemis/ (overall, per structure, regions, images,
largest gain / loss) with the fine-label views of the single-model leaves
experiments/nnunet/e00{4,5}_*/evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0/ (size groups, nxb18 regions,
inside- vs across-region errors from confusion_7T.npz, zooms on thalamus / brainstem / hippocampus).
Image rows: image | NextBrain simplified | e005 | e004 | where e004 and e005 differ.
Needs: results/ of compare_nxbsimplified.py (run.sh), the results/ of both evaluations, the raw predictions
(predictions/mrixfields/hemis_fold0) of both, and libraries/nxb_mappings (simplify, nxb18 regions).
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
# e004 hemis vs e005 hemis on the 230 nxbsimplified structures, against NextBrain on MRIxFields 7T

Both models are nnU-Net ResEnc M fold 0 trained on the same synthetic label maps (`nxb-5subj-csf`) and the same
233-label space **nxbsimplified-csf**; only the synthetic images differ:
**e004** = `e004_nxbsimplified-csf_synth-fixed-nxb18_resencM`, images from the **nxb18** intensity tree;
**e005** = `e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM`, images from the **nxbsimplified** intensity tree
(every base structure its own intensity). Both run per hemisphere and merged; raw label values
(`predictions/mrixfields/hemis_fold0`).
Reference: NextBrain native simplified (same step as the training labels). Scored: 230 structures (all labels except
background, CSF 24, ventricles 50). Same 460 cases (7T only). Δ = e004 − e005.
**Region** = the nxb18 group of a fine structure. **Size group** = mean NextBrain volume < 0.064 / 0.064–0.64 / > 0.64 mL.

- Each variant alone: `experiments/nnunet/e004_nxbsimplified-csf_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0/`,
  `experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM/evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0/`.
- The same pair merged to nxb18 (16 structures): `evaluation/mrixfields/nxb16/e004_hemis_vs_e005_hemis/`.
- Kernel: conda env `nxb`.
""")

code(r'''
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from IPython.display import display

HERE = Path.cwd()                      # models_experiments/evaluation/mrixfields/nxbsimplififed/<name>
ME = HERE.parents[3]                   # models_experiments
EXPD = ME / "experiments/nnunet"
TEST = ME / "data/real/mrixfields"
CMP = HERE / "results"
V = ("e005", "e004")                   # reference, candidate
E4 = EXPD / "e004_nxbsimplified-csf_synth-fixed-nxb18_resencM"
E5 = EXPD / "e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM"
RES = {"e004": E4 / "evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0/results",
       "e005": E5 / "evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0/results"}
PRED = {"e004": E4 / "predictions/mrixfields/hemis_fold0", "e005": E5 / "predictions/mrixfields/hemis_fold0"}
TITLE = {"e005": "e005 (nxbsimplified-tree images)", "e004": "e004 (nxb18-tree images)"}
IMG = TEST / "images/complete"
NBRAW = TEST / "gt/nextbrain/native"
LIB = ME.parent / "libraries/nxb_mappings"
sys.path.insert(0, str(LIB))
from nxb_label_mapping import load_groups, simplify, is_simplified
NB_LUT = ME.parent / "libraries/nextbrain-utils/nextbrain_utils/lut/NextBrainLUT.txt"
FIELD, CONTRASTS = "7T", ["T1w", "FLAIR", "T2w"]
CCOL = {"T1w": "#2a78d6", "FLAIR": "#eb6834", "T2w": "#1baf7a"}
SIZES = ["<0.064mL", "0.064-0.64mL", ">0.64mL"]
assert ME.joinpath("registry").is_dir() and all(p.exists() for p in PRED.values()), "run from this folder"

cmp_cf = pd.read_csv(CMP / "compare_nxbsimplified_contrast-field.csv")
cmp_pc = pd.read_csv(CMP / "compare_nxbsimplified_per-case.csv")
cmp_g = pd.read_csv(CMP / "compare_nxbsimplified_contrast-field_group.csv")
cmp_sg = pd.read_csv(CMP / "compare_nxbsimplified_size-group.csv")
cmp_rg = pd.read_csv(CMP / "compare_nxbsimplified_region.csv")
pcm = {v: pd.read_csv(RES[v] / "per-case_mean.csv") for v in V}
k = ["contrast", "field", "case", "subject"]
pm = pcm["e004"].merge(pcm["e005"], on=k, suffixes=("_e004", "_e005"))
pm["d_dice"] = pm.dice_e004 - pm.dice_e005
CONF = {}
for v in V:
    Z = np.load(RES[v] / "confusion_7T.npz"); CONF[v] = {c: Z[c] for c in CONTRASTS}
VALUES = Z["labels"].tolist(); IDX = {l: i for i, l in enumerate(VALUES)}
REGION = {int(l): g for g, labs in load_groups(str(LIB / "mappings/nxbsimplified_to_nxb18.yaml")).items() for l in labs}
_sp = json.loads((ME / "data/synthetic/nxb-5subj-csf/nxbsimplified/v0/label-spaces/nxbsimplified-csf.json").read_text())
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
LUT = np.zeros(max(VALUES) + 1, np.int64); LUT[VALUES] = np.arange(len(VALUES))
S = cmp_cf[cmp_cf.label > 0].copy()
STRUCT = sorted(S.label.unique())
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "font.size": 9})
print(f"{len(pm)} paired cases, {len(STRUCT)} structures")
''')

md("""
## 1. Overall: mean Dice of the 230 structures, paired per case

`results/compare_nxbsimplified_contrast-field.csv` (label 0 = per-case mean over the structures; Wilcoxon signed-rank p).
For comparison, the same pair merged to nxb18 (16 structures) gave Δ +0.019 (T1w), +0.014 (FLAIR), +0.012 (T2w).
""")

code(r'''
t = cmp_cf[cmp_cf.label == 0].set_index("contrast")[
    ["n_cases", "dice_e005", "dice_e004", "dice_diff_mean", "dice_diff_std", "pct_cases_improved", "wilcoxon_p"]]
display(t.loc[CONTRASTS].round(4))
n16 = ME / "evaluation/mrixfields/nxb16/e004_hemis_vs_e005_hemis/results/compare_nxb16_per-case.csv"
fig, axs = plt.subplots(1, 2 if n16.exists() else 1, figsize=(12, 5.2), squeeze=False); ax = axs[0, 0]
for c in CONTRASTS:
    for grp, mk in (("P", "o"), ("R", "^")):
        q = pm[(pm.contrast == c) & (pm.subject.str[4] == grp)]
        ax.scatter(q.dice_e005, q.dice_e004, s=10, marker=mk, color=CCOL[c], alpha=0.6, edgecolor="none", label=f"{c} sub-{grp}*")
lo = min(pm.dice_e005.min(), pm.dice_e004.min()) - 0.005; hi = max(pm.dice_e005.max(), pm.dice_e004.max()) + 0.005
ax.plot([lo, hi], [lo, hi], color="#999", lw=0.8); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("e005, mean Dice (230 structures)"); ax.set_ylabel("e004, mean Dice (230 structures)")
ax.grid(color="#eee", lw=0.6); ax.legend(frameon=False, fontsize=7, ncol=2); ax.set_title("per case (above the line = e004 better)")
if n16.exists():   # Δ per case on the 230 fine structures vs on the 16 merged structures
    d16 = pd.read_csv(n16).groupby("case").dice_diff.mean().rename("d16")
    j = pm.set_index("case").join(d16); ax = axs[0, 1]
    for c in CONTRASTS:
        q = j[j.contrast == c]; ax.scatter(q.d16, q.d_dice, s=10, color=CCOL[c], alpha=0.6, edgecolor="none", label=c)
    ax.axhline(0, color="#999", lw=0.8); ax.axvline(0, color="#999", lw=0.8); ax.grid(color="#eee", lw=0.6)
    ax.set_xlabel("Δ Dice, 16 nxb16 structures (merged)"); ax.set_ylabel("Δ Dice, 230 fine structures")
    ax.legend(frameon=False, fontsize=7); ax.set_title("per case: Δ on fine labels vs Δ after merging")
    print("Pearson r per contrast (Δ fine vs Δ merged):", {c: round(j[j.contrast == c][["d16", "d_dice"]].corr().iloc[0, 1], 2) for c in CONTRASTS})
plt.tight_layout(); plt.show()
display(cmp_g[cmp_g.label == 0].pivot_table(index="contrast", columns="group",
                                            values=["dice_e005", "dice_e004", "dice_diff_mean"]).loc[CONTRASTS].round(3))
''')
ws("1")

md("""
## 2. By structure size

Left: per-case mean Dice over the structures of each size group, paired (`results/compare_nxbsimplified_size-group.csv`).
Right: per-structure mean Δ vs mean NextBrain volume; filled = Benjamini–Hochberg q < 0.05 (per contrast, 230 tests).
""")

code(r'''
display(cmp_sg.set_index(["contrast", "size_group"]).loc[[(c, s) for c in CONTRASTS for s in SIZES]][
    ["n_structures", "dice_e005", "dice_e004", "dice_diff_mean", "pct_cases_improved", "wilcoxon_p",
     "n_structures_better", "n_structures_worse"]].round(4))
fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a, c in zip(axs, CONTRASTS):
    q = S[S.contrast == c]; sig = q.wilcoxon_q_bh < 0.05
    a.scatter(q.vol_gt_ml[~sig], q.dice_diff_mean[~sig], s=12, facecolor="none", edgecolor=CCOL[c], lw=0.7)
    a.scatter(q.vol_gt_ml[sig], q.dice_diff_mean[sig], s=12, color=CCOL[c])
    for x in (0.064, 0.64): a.axvline(x, color="#999", lw=0.8, ls="--")
    a.axhline(0, color="#333", lw=0.8); a.set_xscale("log"); a.grid(color="#eee", lw=0.6)
    a.set_xlabel("mean NextBrain volume (mL, log)")
    a.set_title(f"{c}: q<0.05 better {((q.dice_diff_mean > 0) & sig).sum()}, worse {((q.dice_diff_mean < 0) & sig).sum()}")
axs[0].set_ylabel("mean Δ Dice per structure (e004 − e005)"); plt.tight_layout(); plt.show()
''')
ws("2")

md("""
## 3. By nxb18 region

Per-case mean Dice over the fine structures of each nxb18 region, paired (`results/compare_nxbsimplified_region.csv`);
cell = Δ, in brackets the number of its structures better / worse with e004 (by mean Δ).
""")

code(r'''
R = cmp_rg.pivot(index="region", columns="contrast", values="dice_diff_mean")[CONTRASTS]
nb = cmp_rg.pivot(index="region", columns="contrast", values="n_structures_better")[CONTRASTS]
nw = cmp_rg.pivot(index="region", columns="contrast", values="n_structures_worse")[CONTRASTS]
ns = cmp_rg.groupby("region").n_structures.first()
order = R.mean(axis=1).sort_values(ascending=False).index; R, nb, nw = R.loc[order], nb.loc[order], nw.loc[order]
fig, ax = plt.subplots(figsize=(7, 7))
im = ax.imshow(R.values, cmap="RdBu", norm=TwoSlopeNorm(0, -0.06, 0.06), aspect="auto")
for (r, cc), v in np.ndenumerate(R.values):
    ax.text(cc, r, f"{v:+.3f}\n({nb.values[r, cc]}/{nw.values[r, cc]})", ha="center", va="center", fontsize=6.5,
            color="white" if abs(v) > 0.045 else "#222")
ax.set_xticks(range(3)); ax.set_xticklabels(CONTRASTS)
ax.set_yticks(range(len(R))); ax.set_yticklabels([f"{r} ({ns[r]})" for r in R.index], fontsize=8)
ax.set_title("Δ mean Dice of the region's fine structures (e004 − e005)\n(structures better / worse)")
fig.colorbar(im, ax=ax, shrink=0.6); plt.tight_layout(); plt.show()
display(cmp_rg.pivot(index="region", columns="contrast", values=["dice_e005", "dice_e004"]).loc[order].round(3))
''')
ws("3")

md("""
## 4. Which structures change most?

Structures > 0.064 mL ranked by the mean Δ over the three contrasts; per contrast Δ and BH q. Then the structures
that change in the same direction with q < 0.05 in all three contrasts.
""")

code(r'''
W = S.pivot(index="label", columns="contrast", values="dice_diff_mean")[CONTRASTS]
Q = S.pivot(index="label", columns="contrast", values="wilcoxon_q_bh")[CONTRASTS]
D5 = S.pivot(index="label", columns="contrast", values="dice_e005")[CONTRASTS]
info = S.drop_duplicates("label").set_index("label")[["structure", "region", "vol_gt_ml"]]
T = info.join(W.add_prefix("d_")).join(D5.add_prefix("e005_")).join(Q.add_prefix("q_"))
T["d_mean3"] = W.mean(axis=1)
big = T[T.vol_gt_ml > 0.064]
cols = ["structure", "region", "vol_gt_ml"] + [f"e005_{c}" for c in CONTRASTS] + [f"d_{c}" for c in CONTRASTS] + ["d_mean3"]
with pd.option_context("display.max_colwidth", 40):
    print("largest gains with e004 (structures > 0.064 mL):"); display(big.nlargest(15, "d_mean3")[cols].round(3))
    print("largest losses with e004 (structures > 0.064 mL):"); display(big.nsmallest(15, "d_mean3")[cols].round(3))
sig3 = (Q < 0.05).all(axis=1)
up, down = T[sig3 & (W > 0).all(axis=1)], T[sig3 & (W < 0).all(axis=1)]
print(f"q < 0.05 and same sign in all 3 contrasts: better {len(up)}, worse {len(down)} (of {len(T)})")
print("by region (better / worse in all 3):")
display(pd.DataFrame({"better_all3": up.region.value_counts(), "worse_all3": down.region.value_counts(),
                      "n_structures": T.region.value_counts()}).fillna(0).astype(int).sort_values("n_structures", ascending=False))
''')
ws("4")

md("""
## 5. Where do the errors go: inside the region or across regions?

From the confusion matrices of both evaluations (all 7T cases of a contrast): each NextBrain structure's voxels split
into **same label**, **another structure of the same nxb18 region**, **another region**, **background**,
**CSF / ventricles**; mean over structures (each weighted equally) and volume-weighted. Then the definition
mismatches of the training labels (where NextBrain `pons`, granular layer, dentate nucleus, SN compact go).
""")

code(r'''
K = ["same", "same_region", "other_region", "background", "csf_vent"]
def split_rows(M):
    rows = []
    for l in STRUCT:
        i = IDX[l]; row = M[i].astype(float); n = row.sum()
        if n == 0: continue
        same_reg = [IDX[x] for x in STRUCT if REGION.get(x) == REGION.get(l) and x != l]
        other = [IDX[x] for x in STRUCT if REGION.get(x) != REGION.get(l)]
        rows.append(dict(label=l, region=REGION.get(l), n=n, same=row[i] / n, same_region=row[same_reg].sum() / n,
                         other_region=row[other].sum() / n, background=row[0] / n,
                         csf_vent=(row[IDX[24]] + row[IDX[50]]) / n))
    return pd.DataFrame(rows)
SPLIT = {(v, c): split_rows(CONF[v][c]) for v in V for c in CONTRASTS}
eq = pd.DataFrame({f"{c} {v}": 100 * SPLIT[v, c][K].mean() for c in CONTRASTS for v in V})
vw = pd.DataFrame({f"{c} {v}": 100 * SPLIT[v, c][K].mul(SPLIT[v, c].n, axis=0).sum() / SPLIT[v, c].n.sum()
                   for c in CONTRASTS for v in V})
print("% of NextBrain voxels, mean over structures (each weighted equally):"); display(eq.round(1))
print("% of NextBrain voxels, volume-weighted:"); display(vw.round(1))
byreg = pd.concat({v: SPLIT[v, "T1w"].groupby("region")[["same", "same_region", "other_region"]].mean().mul(100) for v in V}, axis=1)
byreg[("Δ", "same")] = byreg[("e004", "same")] - byreg[("e005", "same")]
byreg[("Δ", "other_region")] = byreg[("e004", "other_region")] - byreg[("e005", "other_region")]
print("T1w, by region (mean over its structures, %):"); display(byreg.sort_values(("Δ", "same"), ascending=False).round(1))

def dest(v, l, c, k=3):
    row = CONF[v][c][IDX[l]] / CONF[v][c][IDX[l]].sum(); o = np.argsort(-row)[:k]
    return ", ".join(f"{VALUES[j]} {NAMES.get(VALUES[j], '?')[:22]} {100 * row[j]:.0f}%" for j in o)
SHOW = [580, 352, 310, 595]   # pons, granular layer, dentate nucleus, SN compact (as in the single-model leaves)
SHOW = [l for l in SHOW if l in IDX] + [l for l in (611, 846) if l in IDX]
with pd.option_context("display.max_colwidth", None):
    for c in ("T1w", "FLAIR"):
        print(c); display(pd.DataFrame({v: {f"{l} {NAMES.get(l)}": dest(v, l, c) for l in SHOW} for v in V}))
''')
ws("5")

md("""
## 6. Representative subject on the fine labels

The `sub-P*` subject closest to e004's median per-case Dice in the three contrasts.
**image | NextBrain simplified | e005 | e004 | e004 ≠ e005** (NextBrain LUT colors; ventricles firebrick, CSF navy).
Whole-brain slices on T1w, then zooms on the thalamus, the brainstem and the left hippocampus with, per model, the % of
the region's NextBrain voxels that get the same fine label / stay in the region.
""")

code(r'''
canon = nib.as_closest_canonical
def load_case(contrast, case):
    im = canon(nib.load(IMG / contrast / FIELD / f"{case}_0000.nii.gz"))
    gimg = canon(nib.load(NBRAW / contrast / FIELD / f"{case}_0000.nii.gz"))
    gt = np.rint(np.asanyarray(gimg.dataobj)).astype(np.int64)
    if not is_simplified(gt): gt = simplify(gt, gimg.header.get_zooms()[:3])
    d = dict(contrast=contrast, case=case, img=np.asanyarray(im.dataobj).astype(np.float32), gt=LUT[gt],
             zooms=im.header.get_zooms()[:3])
    for v in V:
        pr = np.rint(np.asanyarray(canon(nib.load(PRED[v] / contrast / FIELD / f"{case}.nii.gz")).dataobj)).astype(np.int64)
        assert pr.shape == gt.shape == im.shape[:3]; d[v] = LUT[pr]
    d["lo"], d["hi"] = np.percentile(d["img"][d["gt"] > 0], [1, 99.5])
    return d

take = lambda vol, axis, i: np.rot90(np.take(vol, i, axis=axis))
centroid = lambda m: [int(round(c)) for c in np.argwhere(m).mean(0)]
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
        for a, t in zip(axs, (f"{d['contrast']} {d['case']}", "NextBrain simplified", TITLE["e005"], TITLE["e004"],
                              "e004 ≠ e005")):
            a.set_title(t, fontsize=8)

def views(d, axes=(2, 1), suptitle=None):
    cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(len(axes), 5, figsize=(16, 3.4 * len(axes)), squeeze=False)
    for i, ax_ in enumerate(axes):
        row(axs[i], d, ax_, cen[ax_], crop(d["gt"] > 0, ax_, 5), i == 0)
    if suptitle: fig.suptitle(suptitle, y=1.0)
    plt.tight_layout(); plt.show()

def zoom(d, regions, title, margin=12, labels=None, one_side=False):
    sel = labels if labels is not None else [l for l in STRUCT if REGION.get(l) in regions]
    labs = [IDX[l] for l in sel]; m = np.isin(d["gt"], labs)
    if one_side: m[centroid(d["gt"] > 0)[0]:] = False     # left half (RAS)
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
        tab[VALUES[i]] = {"name": NAMES.get(VALUES[i], "?"), "NextBrain_mL": (g == i).sum() * np.prod(d["zooms"]) / 1000,
                          **{f"dice_{v}": 2 * (a & (d[v] == i)).sum() / (a.sum() + (d[v] == i).sum()) for v in V}}
    print(title, {v: {kk: round(x, 1) for kk, x in s.items()} for v, s in stats.items()})
    out = pd.DataFrame(tab).T; out["NextBrain_mL"] = out.NextBrain_mL.astype(float)
    display(out.sort_values("NextBrain_mL", ascending=False).head(12).round(3))

h = pcm["e004"]; wide = h.pivot_table(index="subject", columns="contrast", values="dice").dropna()
med = h.groupby("contrast").dice.median()
REP = (wide[CONTRASTS] - med[CONTRASTS]).abs().sum(axis=1).loc[lambda s: s.index.str.startswith("sub-P")].idxmin()
print("representative subject:", REP, "e004", wide.loc[REP].round(3).to_dict(),
      "e005", pcm["e005"][pcm["e005"].subject == REP].set_index("contrast").dice.round(3).to_dict())
d = load_case("T1w", f"{REP}_ses-{FIELD}_T1w")
views(d)
zoom(d, ["White Thalamus", "Gray Thalamus"], "T1w: thalamus (nuclei)")
zoom(d, ["Gray Brainstem nuclei", "White Brainstem nuclei", "Substantia Nigra and STN and Red Nucleus"],
     "T1w: brainstem", margin=8)
HIP = [l for l in STRUCT if re.search(r"_ca[1-4]|dentate_gyrus|subicul|alveus|fimbria|hippocamp", NAMES.get(l, ""))]
zoom(d, None, f"T1w: left hippocampus ({len(HIP)} subfield / layer labels)", labels=HIP, one_side=True)
''')
ws("6")

md("""
## 7. Largest gain and largest loss

Per-case mean Dice over the 230 structures; whole brain, axial / coronal.
""")

code(r'''
for what, r in (("gain", pm.nlargest(1, "d_dice").iloc[0]), ("loss", pm.nsmallest(1, "d_dice").iloc[0])):
    views(load_case(r.contrast, r.case), suptitle=f"largest {what}: {r.case}   e005 {r.dice_e005:.3f} → e004 {r.dice_e004:.3f}")
    q = cmp_pc[cmp_pc.case == r.case].sort_values("dice_diff")
    print("structures with the largest |Δ| in this case (NextBrain volume > 0.064 mL):")
    q = q[q.vol_gt_ml > 0.064]
    display(pd.concat([q.head(5), q.tail(5)])[["label", "structure", "region", "vol_gt_ml", "dice_e005", "dice_e004", "dice_diff"]].round(3))
display(pm.groupby("contrast").apply(lambda g: pd.Series({"worse with e004": (g.d_dice < 0).sum(), "n": len(g)}), include_groups=False))
''')
ws("7")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)", "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

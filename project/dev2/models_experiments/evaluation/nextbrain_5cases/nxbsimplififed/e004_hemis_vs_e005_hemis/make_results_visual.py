"""Write results-visual.ipynb (next to this file): e004 fold0 ("e004") vs e005 fold0 ("e005") on the 5 NextBrain ex vivo
hemispheres, 231 nxbsimplified structures vs the manual labels. Visual check of results-summary.md.

Written 2026-12-10 from evaluation/mrixfields/nxbsimplififed/e004_hemis_vs_e005_hemis/make_results_visual.py (same
sections: overall, size, regions, structures, error split, images, largest change), changed for 5 cases of one
image type: no per-structure tests over cases (5 cases): tests are over structures; the held-out case (case-1, fold 0)
is shown apart; the images show the held-out case.
Image rows: image | manual reference | e005 | e004 | where e004 and e005 differ.
Needs: results/ of compare_nxbsimplified.py (run.sh), the results/ of both evaluations (confusion.npz), both
predictions (predictions/nextbrain_5cases/fold0) and libraries/nxb_mappings (nxb18 regions).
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
# e004 vs e005 on the 231 nxbsimplified structures, against the NextBrain manual labels of the 5 ex vivo hemispheres

Both models are nnU-Net ResEnc M fold 0 trained on the same synthetic label maps (`nxb-5subj-csf`) and the same
233-label space **nxbsimplified-csf**; only the synthetic images differ:
**e004** = `e004_nxbsimplified-csf_synth-fixed-nxb18_resencM`, images from the **nxb18** intensity tree;
**e005** = `e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM`, images from the **nxbsimplified** intensity tree
(every base structure its own intensity). Predictions on the ex vivo hemisphere images (0.2 mm; network at 0.4 mm,
labels back to 0.2 mm by nearest neighbour), raw label values (`predictions/nextbrain_5cases/fold0`).
Reference: the NextBrain **manual** labels converted to nxbsimplified (`data/real/nextbrain_5cases/gt/nextbrain_manual/nxbsimplififed`).
Scored: 231 structures (all labels except background and CSF 24; the ventricles are in the reference).

**Sign convention: Δ = Dice(e004) − Dice(e005).** Δ < 0 means e005 has the higher Dice, Δ > 0 means e004 has the
higher Dice. "e004 higher" / "e005 higher" always name the model with the higher Dice.

- **The training label maps come from these 5 subjects.** Fold 0 held out **case-1** (template 0); case-2 … case-5
  were training templates (their label maps, not their real images).
- 5 cases: no per-structure test over cases; the tests are over structures (Wilcoxon of the per-structure mean
  Δ = Dice(e004) − Dice(e005)).
- Each model alone: `experiments/nnunet/e00{4,5}_*/evaluation/nextbrain_5cases/nextbrain_nxbsimplified/fold0/`.
  The same pair on MRIxFields 7T: `evaluation/mrixfields/nxbsimplififed/e004_hemis_vs_e005_hemis/`.
- Kernel: conda env `nxb`.
""")

code(r'''
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from IPython.display import display

HERE = Path.cwd()                      # models_experiments/evaluation/nextbrain_5cases/nxbsimplififed/<name>
ME = HERE.parents[3]                   # models_experiments
EXPD = ME / "experiments/nnunet"
TEST = ME / "data/real/nextbrain_5cases"
CMP = HERE / "results"
V = ("e005", "e004")                   # reference, candidate
E4 = EXPD / "e004_nxbsimplified-csf_synth-fixed-nxb18_resencM"
E5 = EXPD / "e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM"
L = "evaluation/nextbrain_5cases/nextbrain_nxbsimplified/fold0/results"
RES = {"e004": E4 / L, "e005": E5 / L}
PRED = {"e004": E4 / "predictions/nextbrain_5cases/fold0", "e005": E5 / "predictions/nextbrain_5cases/fold0"}
TITLE = {"e005": "e005 (nxbsimplified-tree images)", "e004": "e004 (nxb18-tree images)"}
IMG = TEST / "images"
GT = TEST / "gt/nextbrain_manual/nxbsimplififed"
LIB = ME.parent / "libraries/nxb_mappings"
sys.path.insert(0, str(LIB))
from nxb_label_mapping import load_groups
NB_LUT = ME.parent / "libraries/nextbrain-utils/nextbrain_utils/lut/NextBrainLUT.txt"
SIZES = ["<0.064mL", "0.064-0.64mL", ">0.64mL"]
HELD_OUT = "case-1"
assert ME.joinpath("registry").is_dir() and all(p.exists() for p in PRED.values()), "run from this folder"

cmp_cf = pd.read_csv(CMP / "compare_nxbsimplified_contrast-field.csv")
cmp_pc = pd.read_csv(CMP / "compare_nxbsimplified_per-case.csv")
cmp_sg = pd.read_csv(CMP / "compare_nxbsimplified_size-group.csv")
cmp_rg = pd.read_csv(CMP / "compare_nxbsimplified_region.csv")
assert set(cmp_pc[cmp_pc.held_out].case) == {HELD_OUT}
pm = cmp_pc.groupby("case")[["dice_e005", "dice_e004", "dice_diff"]].mean()
CONF = {v: np.load(RES[v] / "confusion.npz")["exvivo"] for v in V}
VALUES = np.load(RES["e004"] / "confusion.npz")["labels"].tolist(); IDX = {l: i for i, l in enumerate(VALUES)}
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
LUT = np.zeros(max(VALUES) + 1, np.int16); LUT[VALUES] = np.arange(len(VALUES))
S = cmp_cf[cmp_cf.label > 0].copy()
STRUCT = sorted(S.label.unique())
# per structure: Δ = Dice(e004) − Dice(e005) in each case; n cases with e004 higher (Δ > 0) / e005 higher (Δ < 0)
W = cmp_pc.pivot_table(index="label", columns="case", values="dice_diff")
S = S.set_index("label").assign(n_cases_e004_higher=(W > 0).sum(axis=1), n_cases_e005_higher=(W < 0).sum(axis=1)).reset_index()
S = S.rename(columns={"dice_diff_mean": "delta_e004_minus_e005", "dice_diff_held_out_e004_minus_e005": "delta_held_out_e004_minus_e005"})
pm = pm.rename(columns={"dice_diff": "delta_e004_minus_e005"})
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "font.size": 9})
print(f"{len(pm)} paired cases, {len(STRUCT)} structures")
''')

md("""
## 1. Overall: mean Dice of the 231 structures, paired per case

`results/compare_nxbsimplified_contrast-field.csv` (label 0 = per-case mean over the structures). Red = held-out case.
Left: each line goes from e005's Dice to e004's Dice for one case (a line going down = e005 higher). Right: per
structure, Δ = Dice(e004) − Dice(e005) (left of 0 = e005 higher).
""")

code(r'''
display(pm.assign(held_out=lambda x: x.index == HELD_OUT).round(4))
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
ax = axs[0]
for c, r in pm.iterrows():
    col = "#e0115f" if c == HELD_OUT else "#2a78d6"
    ax.plot([0, 1], [r.dice_e005, r.dice_e004], "-o", color=col); ax.text(1.03, r.dice_e004, c, va="center", fontsize=8)
ax.set_xticks([0, 1]); ax.set_xticklabels(["e005", "e004"]); ax.set_xlim(-0.2, 1.3)
ax.set_ylabel("mean Dice (231 structures)"); ax.grid(axis="y", color="#eee"); ax.set_title("per case")
ax = axs[1]
ax.hist(S.delta_e004_minus_e005, bins=40, color="#888"); ax.axvline(0, color="#333", lw=0.8)
ax.set_xlabel("per-structure mean Δ = Dice(e004) − Dice(e005), 5 cases\n(< 0: e005 higher, > 0: e004 higher)"); ax.set_ylabel("structures")
ax.set_title(f"structures with e004 higher: {(S.delta_e004_minus_e005 > 0).sum()}, with e005 higher: {(S.delta_e004_minus_e005 < 0).sum()}")
plt.tight_layout(); plt.show()
print("structures with e005 higher in all 5 cases:", (S.n_cases_e005_higher == 5).sum(), "; with e004 higher in all 5 cases:", (S.n_cases_e004_higher == 5).sum())
''')
ws("1")

md("""
## 2. By structure size

Per-case mean Dice over the structures of each size group, paired, for all cases / the held-out case / the 4
training-template cases (`results/compare_nxbsimplified_size-group.csv`; columns named by the model with the higher
Dice; p = Wilcoxon over the structures' mean Δ). Then the per-structure mean Δ = Dice(e004) − Dice(e005) vs mean
reference volume (below 0 = e005 higher); filled = the same model is higher in all 5 cases.
""")

code(r'''
display(cmp_sg.set_index(["cases", "size_group"])[["n_structures", "dice_e005", "dice_e004", "dice_diff_mean_e004_minus_e005",
    "n_cases_e004_higher", "n_structures_e004_higher", "n_structures_e005_higher", "wilcoxon_p_over_structures"]].round(4))
fig, ax = plt.subplots(figsize=(7, 4))
cons = (S.n_cases_e004_higher == 5) | (S.n_cases_e005_higher == 5)
ax.scatter(S.vol_gt_ml[~cons], S.delta_e004_minus_e005[~cons], s=12, facecolor="none", edgecolor="#2a78d6", lw=0.7)
ax.scatter(S.vol_gt_ml[cons], S.delta_e004_minus_e005[cons], s=12, color="#2a78d6")
for x in (0.064, 0.64): ax.axvline(x, color="#999", lw=0.8, ls="--")
ax.axhline(0, color="#333", lw=0.8); ax.set_xscale("log"); ax.grid(color="#eee", lw=0.6)
ax.set_xlabel("mean reference volume (mL, log)"); ax.set_ylabel("mean Δ = Dice(e004) − Dice(e005)\n(< 0: e005 higher)")
ax.set_title(f"same model higher in all 5 cases: e004 {(S.n_cases_e004_higher == 5).sum()}, e005 {(S.n_cases_e005_higher == 5).sum()} structures")
plt.tight_layout(); plt.show()
''')
ws("2")

md("""
## 3. By nxb18 region

Per-case mean Dice over the fine structures of each nxb18 region, paired (`results/compare_nxbsimplified_region.csv`);
cell = Δ = Dice(e004) − Dice(e005) (blue / > 0: e004 higher, red / < 0: e005 higher); in brackets the number of the
region's structures with e004 higher / with e005 higher (by the structure's mean Δ).
""")

code(r'''
C3 = ["all", "held-out", "train-templates"]
R = cmp_rg.pivot(index="region", columns="cases", values="dice_diff_mean_e004_minus_e005")[C3]
nb = cmp_rg.pivot(index="region", columns="cases", values="n_structures_e004_higher")[C3]
nw = cmp_rg.pivot(index="region", columns="cases", values="n_structures_e005_higher")[C3]
ns = cmp_rg.groupby("region").n_structures.first()
order = R["all"].sort_values(ascending=False).index; R, nb, nw = R.loc[order], nb.loc[order], nw.loc[order]
fig, ax = plt.subplots(figsize=(7, 7))
im = ax.imshow(R.values, cmap="RdBu", norm=TwoSlopeNorm(0, -0.08, 0.08), aspect="auto")
for (r, cc), v in np.ndenumerate(R.values):
    ax.text(cc, r, f"{v:+.3f}\n({nb.values[r, cc]}/{nw.values[r, cc]})", ha="center", va="center", fontsize=6.5,
            color="white" if abs(v) > 0.06 else "#222")
ax.set_xticks(range(3)); ax.set_xticklabels(["all 5 cases", "held out (case-1)", "4 training templates"])
ax.set_yticks(range(len(R))); ax.set_yticklabels([f"{r} ({ns[r]})" for r in R.index], fontsize=8)
ax.set_title("Δ = Dice(e004) − Dice(e005), mean of the region's fine structures\nblue: e004 higher, red: e005 higher; (n structures e004 higher / e005 higher)")
fig.colorbar(im, ax=ax, shrink=0.6); plt.tight_layout(); plt.show()
display(cmp_rg[cmp_rg.cases == "all"].set_index("region").loc[order][["n_structures", "dice_e005", "dice_e004",
        "dice_diff_mean_e004_minus_e005", "wilcoxon_p_over_structures"]].round(3))
''')
ws("3")

md("""
## 4. Which structures change most?

Structures > 0.064 mL ranked by the mean Δ = Dice(e004) − Dice(e005) over the 5 cases: first the structures where e004
is most above e005, then those where e005 is most above e004; with Δ on the held-out case and the number of cases
(of 5) where e004 / e005 has the higher Dice.
""")

code(r'''
cols = ["structure", "region", "vol_gt_ml", "dice_e005", "dice_e004", "delta_e004_minus_e005", "delta_held_out_e004_minus_e005",
        "n_cases_e004_higher", "n_cases_e005_higher"]
big = S[S.vol_gt_ml > 0.064].set_index("label")
with pd.option_context("display.max_colwidth", 40):
    print("e004 higher than e005, largest differences (structures > 0.064 mL):"); display(big.nlargest(15, "delta_e004_minus_e005")[cols].round(3))
    print("e005 higher than e004, largest differences (structures > 0.064 mL):"); display(big.nsmallest(15, "delta_e004_minus_e005")[cols].round(3))
up, down = S[S.n_cases_e004_higher == 5], S[S.n_cases_e005_higher == 5]
print(f"same model higher in all 5 cases: e004 higher {len(up)}, e005 higher {len(down)} (of {len(S)} structures)")
display(pd.DataFrame({"e004_higher_all5": up.region.value_counts(), "e005_higher_all5": down.region.value_counts(),
                      "n_structures": S.region.value_counts()}).fillna(0).astype(int).sort_values("n_structures", ascending=False))
''')
ws("4")

md("""
## 5. Where do the errors go: inside the region or across regions?

From the confusion matrices of both evaluations (5 cases summed): each reference structure's voxels split into
**same label**, **another structure of the same nxb18 region**, **another region**, **background**, **CSF**; mean over
structures (each weighted equally) and volume-weighted. Then where some notable structures go.
""")

code(r'''
K = ["same", "same_region", "other_region", "background", "csf"]
def split_rows(M):
    rows = []
    for l in STRUCT:
        i = IDX[l]; row = M[i].astype(float); n = row.sum()
        if n == 0: continue
        same_reg = [IDX[x] for x in STRUCT if REGION.get(x) == REGION.get(l) and x != l]
        other = [IDX[x] for x in STRUCT if REGION.get(x) != REGION.get(l)]
        rows.append(dict(label=l, region=REGION.get(l), n=n, same=row[i] / n, same_region=row[same_reg].sum() / n,
                         other_region=row[other].sum() / n, background=row[0] / n, csf=row[IDX[24]] / n))
    return pd.DataFrame(rows)
SPLIT = {v: split_rows(CONF[v]) for v in V}
eq = pd.DataFrame({v: 100 * SPLIT[v][K].mean() for v in V})
vw = pd.DataFrame({v: 100 * SPLIT[v][K].mul(SPLIT[v].n, axis=0).sum() / SPLIT[v].n.sum() for v in V})
print("% of reference voxels, mean over structures (each weighted equally):"); display(eq.round(1).T)
print("% of reference voxels, volume-weighted:"); display(vw.round(1).T)
byreg = pd.concat({v: SPLIT[v].groupby("region")[["same", "same_region", "other_region", "csf"]].mean().mul(100) for v in V}, axis=1)
byreg[("e004 − e005", "same")] = byreg[("e004", "same")] - byreg[("e005", "same")]
print("by region (mean over its structures, %; last column: same-label % of e004 minus that of e005):")
display(byreg.sort_values(("e004 − e005", "same"), ascending=False).round(1))
print("predicted CSF (mL, sum of the 5 cases):", {v: round(CONF[v][:, IDX[24]].sum() * 0.008 / 1000, 1) for v in V})

def dest(v, l, k=3):
    row = CONF[v][IDX[l]] / CONF[v][IDX[l]].sum(); o = np.argsort(-row)[:k]
    return ", ".join(f"{VALUES[j]} {NAMES.get(VALUES[j], '?')[:22]} {100 * row[j]:.0f}%" for j in o)
SHOW = [580, 611, 597, 721, 352, 310, 465, 384, 50]
with pd.option_context("display.max_colwidth", None):
    display(pd.DataFrame({v: {f"{l} {NAMES.get(l)}": dest(v, l) for l in SHOW} for v in V}))
''')
ws("5")

md("""
## 6. The held-out case on the fine labels

**image | manual reference | e005 | e004 | e004 ≠ e005** (NextBrain LUT colors; ventricles firebrick, CSF navy).
Sagittal / coronal / axial slices of case-1, then zooms on the thalamus, the brainstem and the hippocampus with, per
model, the % of the region's reference voxels that get the same fine label / stay in the region.
""")

code(r'''
canon = nib.as_closest_canonical
def load_case(case):
    im = canon(nib.load(IMG / f"{case}.nii.gz"))
    gt = np.asanyarray(canon(nib.load(GT / f"{case}.nii.gz")).dataobj).astype(np.int64)
    d = dict(case=case, img=np.asanyarray(im.dataobj).astype(np.float32), gt=LUT[gt], zooms=im.header.get_zooms()[:3])
    for v in V:
        pr = np.asanyarray(canon(nib.load(PRED[v] / f"{case}.nii.gz")).dataobj).astype(np.int64)
        assert pr.shape == gt.shape == im.shape[:3]; d[v] = LUT[pr]
    d["lo"], d["hi"] = np.percentile(d["img"][d["gt"] > 0][::50], [1, 99.5])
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
        held = " (held out)" if d["case"] == HELD_OUT else ""
        for a, t in zip(axs, (f"{d['case']}{held}", "manual reference", TITLE["e005"], TITLE["e004"], "e004 ≠ e005")):
            a.set_title(t, fontsize=8)

def views(d, axes=(0, 1, 2), suptitle=None):
    cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(len(axes), 5, figsize=(16, 3.6 * len(axes)), squeeze=False)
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

d = load_case(HELD_OUT)
views(d, suptitle=f"{HELD_OUT} (held out)   e005 {pm.dice_e005[HELD_OUT]:.3f} → e004 {pm.dice_e004[HELD_OUT]:.3f}")
zoom(d, ["White Thalamus", "Gray Thalamus"], f"{HELD_OUT}: thalamus (nuclei)")
zoom(d, ["Gray Brainstem nuclei", "White Brainstem nuclei", "Substantia Nigra and STN and Red Nucleus"],
     f"{HELD_OUT}: brainstem", margin=20)
HIP = [l for l in STRUCT if re.search(r"_ca[1-4]|dentate_gyrus|subicul|alveus|fimbria|hippocamp", NAMES.get(l, ""))]
zoom(d, None, f"{HELD_OUT}: hippocampus ({len(HIP)} subfield / layer labels)", labels=HIP)
del d
''')
ws("6")

md("""
## 7. The case where e005 is most above e004

The case with the most negative Δ = Dice(e004) − Dice(e005) (per-case mean over the 231 structures), slices and the
structures with the largest differences in it (first those where e005 is higher, then those where e004 is higher).
""")

code(r'''
c = pm.delta_e004_minus_e005.idxmin(); r = pm.loc[c]
views(load_case(c), suptitle=f"{c}: e005 most above e004   Dice e005 {r.dice_e005:.3f}, e004 {r.dice_e004:.3f}")
q = cmp_pc[(cmp_pc.case == c) & (cmp_pc.vol_gt_ml > 0.064)].sort_values("dice_diff")
print("largest |Δ| in this case (reference volume > 0.064 mL); dice_diff = Dice(e004) − Dice(e005), first e005 higher, then e004 higher:")
display(pd.concat([q.head(6), q.tail(6)])[["label", "structure", "region", "vol_gt_ml", "dice_e005", "dice_e004", "dice_diff"]].round(3))
''')
ws("7")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)", "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

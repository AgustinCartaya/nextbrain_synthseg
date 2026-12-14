"""Write results-visual.ipynb (next to this file): e003 nxb18 hemis_fold0 ("e003") vs e001 nxb16 hemis_fold0 ("e001"),
both against NextBrain mapped to the 16 nxb16 structures. Visual check of results-summary.md.

Same sections as experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/_comparisons/
hemis_fold0_vs_complete_ens5/ (written 2026-11-29 from its make_results_visual.py).
Rows of the image figures: image | NextBrain | e001 hemis (nxb16) | e003 hemis (nxb18; 17 ventricles, 18 CSF).
Needs: results/ of compare.py (run.sh) + results/brainstem_union-e003_vs_e001.csv and
results/caudate_on-background_e003_vs_e001.csv (computed by the notebook if missing), and the results/ and predictions
of both evaluations. The "What we see" texts come from what-we-see.md (sections "## <k>") in this folder.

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
# e003 nxb18 hemis vs e001 nxb16 hemis, against NextBrain on MRIxFields 3T and 7T

**e001** = `e001_nxb16_synth-fixed-nxb16_resencM/hemis_fold0`: nxb16 fold 0 run on each hemisphere image (SuperSynth midsagittal cut)
and merged. **e003** = `e003_nxb18_synth-fixed-nxb18_resencM/hemis_fold0`: nxb18 (nxb16 + 17 ventricles + 18 CSF) fold 0, same
per-hemisphere procedure (non-brain tissue removed, brainstem / ventricles / CSF kept on both sides).
Same cases, same NextBrain reference mapped to the 16 nxb16 structures (a predicted 17 / 18 counts as "not that
structure"). Δ = e003 − e001.
Each section shows numbers (`results/*.csv` and the two evaluations) then real images:
**image | NextBrain (mapped to nxb16) | e001 hemis | e003 hemis**.

- Each variant alone: `experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/hemis_fold0/`,
  `experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/`.
- Both are fold 0 on hemisphere images: the difference is the model (training labels with ventricles / CSF, and
  whatever else changed between e001 and e003 training). The two hemisphere pipelines also differ slightly (e003
  removes non-brain tissue).
- Kernel: conda env `nxb`.
""")

code(r'''
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.patches import Patch
from IPython.display import display

HERE = Path.cwd()                      # models_experiments/evaluation/mrixfields/nxb16/<name>
ME = HERE.parents[3]                   # models_experiments
EXPD = ME / "experiments/nnunet"
TEST = ME / "data/real/mrixfields"
CMP = HERE / "results"
V = ("e001", "e003")
RES = {"e001": EXPD / "e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/hemis_fold0/results",
       "e003": EXPD / "e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/results"}
PRED = {"e001": EXPD / "e001_nxb16_synth-fixed-nxb16_resencM/predictions/mrixfields/hemis_fold0",
        "e003": EXPD / "e003_nxb18_synth-fixed-nxb18_resencM/predictions/mrixfields/hemis_fold0"}
CACHE = TEST / "gt/nextbrain/nxb16"    # NextBrain mapped to nxb16 (<case>_0000.nii.gz)
IMG = TEST / "images/complete"
CONTRASTS = ["T1w", "FLAIR", "T2w"]; FIELDS = ["3T", "7T"]
COLS = [(c, f) for c in CONTRASTS for f in FIELDS]
CCOL = {"T1w": "#2a78d6", "FLAIR": "#eb6834", "T2w": "#1baf7a"}
assert ME.joinpath("registry").is_dir() and all(p.exists() for p in PRED.values()), "run from this folder"

cmp_cf = pd.read_csv(CMP / "compare_nxb16_contrast-field.csv")
cmp_pc = pd.read_csv(CMP / "compare_nxb16_per-case.csv")
pc = {v: pd.read_csv(RES[v] / "per-case.csv") for v in V}
pcm = {v: pd.read_csv(RES[v] / "per-case_mean.csv") for v in V}
summ = {v: pd.read_csv(RES[v] / "summary_contrast-field.csv") for v in V}
k = ["contrast", "field", "case", "subject"]
pm = pcm["e003"].merge(pcm["e001"], on=k, suffixes=("_e003", "_e001"))
pm["d_dice"] = pm.dice_e003 - pm.dice_e001
SHORT = {1: "WM", 2: "GM", 3: "Cb WM", 4: "Cb GM", 5: "Caudate+Acc", 6: "Putamen", 7: "Thal white",
         8: "Thal gray", 9: "Pallidum", 10: "SN/STN/RN", 11: "BS gray nuc", 12: "BS white nuc",
         13: "Hypoth gray", 14: "Hypoth white", 15: "Cb other", 16: "Hippo WM", 17: "Ventricles", 18: "CSF"}
# 19-label colormap as in the e003 notebooks (17 ventricles = firebrick, 18 CSF = navy)
LAB_COLORS = ["#000000", "#f5f5f5", "#c0603a", "#dcf8a4", "#e6a33c", "#7abadc", "#ec0db0", "#00a050",
              "#00d8ff", "#0c30ff", "#ffd700", "#a020f0", "#ffb6c1", "#ff4500", "#7fff00", "#556b2f", "#40e0d0",
              "#b22222", "#000080"]
LAB_CMAP = ListedColormap(LAB_COLORS); LAB_NORM = BoundaryNorm(np.arange(-0.5, 19.5), 19)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "font.size": 9})
print(f"{len(pm)} paired cases")
''')

code(r'''
# ---------- loading and plotting helpers ----------
canon = nib.as_closest_canonical
def take(vol, axis, idx): return np.rot90(np.take(vol, idx, axis=axis))
def centroid(mask): return [int(round(c)) for c in np.argwhere(mask).mean(0)]
def crop_box(mask, axis, margin_mm=15, zooms=(0.5,) * 3):
    proj = np.rot90(mask.any(axis=axis)); r, c = np.where(proj)
    other = [a for a in range(3) if a != axis]
    mr, mc = int(margin_mm / zooms[other[1]]), int(margin_mm / zooms[other[0]])
    return (max(r.min() - mr, 0), r.max() + mr, max(c.min() - mc, 0), c.max() + mc)

def load_both(contrast, case):
    fld = case.split("_ses-")[1].split("_")[0]
    im = canon(nib.load(IMG / contrast / fld / f"{case}_0000.nii.gz"))
    d = dict(contrast=contrast, case=case, zooms=im.header.get_zooms()[:3], img=np.asanyarray(im.dataobj).astype(np.float32),
             gt=np.asanyarray(canon(nib.load(CACHE / contrast / fld / f"{case}_0000.nii.gz")).dataobj).astype(np.uint8))
    for v in V:
        d[v] = np.asanyarray(canon(nib.load(PRED[v] / contrast / fld / f"{case}.nii.gz")).dataobj).astype(np.uint8)
    d["lo"], d["hi"] = np.percentile(d["img"][d["gt"] > 0], [1, 99.5])
    return d

def label_legend(fig, labels):
    fig.legend(handles=[Patch(color=LAB_COLORS[l], label=f"{l} {SHORT[l]}") for l in labels],
               loc="lower center", ncol=min(len(labels), 9), frameon=False, fontsize=8)

def show_cmp(d, title, labels=None, margin=5, axes=(2, 1, 0)):
    """image | NextBrain | e001 | e003; whole brain (labels=None) or a crop around `labels`"""
    m = d["gt"] > 0 if labels is None else (np.isin(d["gt"], labels) | np.isin(d["e001"], labels) | np.isin(d["e003"], labels))
    cen = centroid(d["gt"] > 0 if labels is None else np.isin(d["gt"], labels))
    fig, axs = plt.subplots(len(axes), 4, figsize=(13, 3.4 * len(axes)), squeeze=False)
    for row, axis in enumerate(axes):
        b = crop_box(m, axis, margin, d["zooms"]); sl = (slice(b[0], b[1]), slice(b[2], b[3]))
        im = take(d["img"], axis, cen[axis])[sl]
        for a, (key, t) in zip(axs[row], ((None, f"{d['contrast']}  {d['case']}"), ("gt", "NextBrain → nxb16"),
                                          ("e001", "e001 nxb16 hemis (fold 0)"), ("e003", "e003 nxb18 hemis (fold 0)"))):
            a.imshow(im, cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none"); a.set_xticks([]); a.set_yticks([])
            if key:
                a.imshow(np.ma.masked_equal(take(d[key], axis, cen[axis])[sl], 0), cmap=LAB_CMAP, norm=LAB_NORM,
                         alpha=0.55, interpolation="none")
            if row == 0: a.set_title(t, fontsize=8)
    fig.suptitle(title, y=1.0)
    label_legend(fig, range(1, 19) if labels is None else sorted(set(labels) | {1, 2, 17, 18}))
    plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.show()
''')

md("""
## 1. Overall: mean Dice of the 16 structures, paired per case

`results/compare_nxb16_contrast-field.csv` (label 0 = mean over the 16 structures; Wilcoxon signed-rank p).
""")

code(r'''
t = cmp_cf[cmp_cf.label == 0].set_index(["contrast", "field"])[
    ["n_cases", "dice_e001", "dice_e003", "dice_diff_mean", "dice_diff_std", "pct_cases_improved", "wilcoxon_p"]]
display(t.round(4))

fig, ax = plt.subplots(figsize=(6.5, 5.5))
for c in CONTRASTS:
    for fld, mk in (("3T", "o"), ("7T", "^")):
        q = pm[(pm.contrast == c) & (pm.field == fld)]
        ax.scatter(q.dice_e001, q.dice_e003, s=10, marker=mk, color=CCOL[c], alpha=0.6, edgecolor="none", label=f"{c} {fld}")
lo = min(pm.dice_e001.min(), pm.dice_e003.min()) - 0.02; hi = max(pm.dice_e001.max(), pm.dice_e003.max()) + 0.02
ax.plot([lo, hi], [lo, hi], color="#999", lw=0.8); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("e001 hemis, mean Dice"); ax.set_ylabel("e003 hemis, mean Dice"); ax.grid(color="#eee", lw=0.6)
ax.legend(frameon=False, fontsize=7, ncol=2); ax.set_title("per case (above the line = e003 better)")
plt.tight_layout(); plt.show()

g = pd.read_csv(CMP / "compare_nxb16_contrast-field_group.csv")
display(g[g.label == 0].pivot_table(index=["contrast", "field"], columns="group",
                                    values=["dice_e001", "dice_e003", "dice_diff_mean"]).round(3))
''')
ws("1")

md("""
## 2. Per structure: Δ Dice and volume error

Left: mean paired Δ Dice (blue = e003 better). Right: median relative volume difference vs NextBrain of each
variant (`summary_contrast-field.csv` of both evaluations), shown as e001 → e003.
""")

code(r'''
c16 = cmp_cf[cmp_cf.label > 0]
D = c16.pivot(index="label", columns=["contrast", "field"], values="dice_diff_mean")[COLS]
fig, ax = plt.subplots(figsize=(8, 6.2))
im = ax.imshow(D.values, cmap="RdBu", norm=TwoSlopeNorm(0, -0.15, 0.15), aspect="auto")
for (r, cc), v in np.ndenumerate(D.values):
    ax.text(cc, r, f"{v:+.3f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.1 else "#222")
ax.set_xticks(range(len(COLS))); ax.set_xticklabels([f"{c}\n{f}" for c, f in COLS], fontsize=8)
ax.set_yticks(range(16)); ax.set_yticklabels([f"{l} {SHORT[l]}" for l in D.index], fontsize=8)
for x in (1.5, 3.5): ax.axvline(x, color="white", lw=3)
ax.set_title("mean Δ Dice per structure (e003 − e001)"); fig.colorbar(im, ax=ax, shrink=0.7)
plt.tight_layout(); plt.show()

vol = {v: summ[v][summ[v].label > 0].pivot(index="label", columns=["contrast", "field"],
                                             values="rel_vol_diff_pct_median")[COLS] for v in V}
dice = {v: summ[v][summ[v].label > 0].pivot(index="label", columns=["contrast", "field"], values="dice_mean")[COLS] for v in V}
fmt = lambda a, b, f: pd.DataFrame({cf: [f.format(x) + " → " + f.format(y) for x, y in zip(a[cf], b[cf])] for cf in COLS},
                                   index=[f"{l} {SHORT[l]}" for l in a.index])
print("mean Dice, e001 → e003"); display(fmt(dice["e001"], dice["e003"], "{:.2f}"))
print("median volume difference vs NextBrain (%), e001 → e003"); display(fmt(vol["e001"], vol["e003"], "{:+.0f}"))
''')
ws("2")

md("""
## 3. Caudate and the lateral ventricles

With e001 hemis the frontal horn of the lateral ventricle is labeled caudate on T1w / FLAIR (and the ventricles are
filled on T2w). e003 has a ventricle label (17). Table: caudate Dice and median volume error of both variants; per
case, the mL of NextBrain background (label 0) labeled caudate (5) by each, and labeled ventricles (17) / CSF (18) by
e003 (median over cases). Images: the case closest to the median caudate Δ on T1w 3T, crop around the caudate.
""")

code(r'''
def bg_caudate(item):
    """mL of NextBrain background (0) labeled caudate (5) by each variant, and 17 / 18 by e003"""
    c, f, case = item
    g = nib.load(CACHE / c / f / f"{case}_0000.nii.gz"); bg = np.asanyarray(g.dataobj) == 0
    vml = np.prod(g.header.get_zooms()[:3]) / 1000
    out = dict(contrast=c, field=f, case=case)
    for name in V:
        p = np.asanyarray(nib.load(PRED[name] / c / f / f"{case}.nii.gz").dataobj)
        out[f"bg_caudate_mL_{name}"] = (bg & (p == 5)).sum() * vml
        if name == "e003":
            out["bg_ventricles_mL_e003"] = (bg & (p == 17)).sum() * vml
            out["bg_csf_mL_e003"] = (bg & (p == 18)).sum() * vml
    return out

cb_file = CMP / "caudate_on-background_e003_vs_e001.csv"
if cb_file.exists():
    CB = pd.read_csv(cb_file)
else:
    with Pool(48) as pool:
        CB = pd.DataFrame(pool.map(bg_caudate, [tuple(r) for r in pm[["contrast", "field", "case"]].itertuples(index=False)], chunksize=2))
    CB.to_csv(cb_file, index=False)
cau = c16[c16.label == 5].set_index(["contrast", "field"])[["dice_e001", "dice_e003", "dice_diff_mean", "pct_cases_improved"]]
cau["vol_med_e001_%"] = vol["e001"].loc[5]; cau["vol_med_e003_%"] = vol["e003"].loc[5]
cau = cau.join(CB.groupby(["contrast", "field"])[["bg_caudate_mL_e001", "bg_caudate_mL_e003", "bg_ventricles_mL_e003",
                                                  "bg_csf_mL_e003"]].median().rename(columns=lambda s: "median_" + s))
display(cau.loc[COLS].round(3))

q = cmp_pc[(cmp_pc.label == 5) & (cmp_pc.contrast == "T1w") & (cmp_pc.field == "3T")].copy()
q["dd"] = q.dice_e003 - q.dice_e001
CAU = q.iloc[(q.dd - q.dd.median()).abs().argsort().iloc[0]]
print(f"median caudate case: {CAU.case}  caudate Dice e001 {CAU.dice_e001:.3f} → e003 {CAU.dice_e003:.3f}")
for c in ("T1w", "FLAIR", "T2w"):
    case = CAU.case.replace("_T1w", f"_{c}")
    if all((PRED[v] / c / "3T" / f"{case}.nii.gz").exists() for v in V):
        show_cmp(load_both(c, case), f"{c} {case}: caudate + accumbens (5)", labels=[5], margin=15)
''')
ws("3")

md("""
## 4. Midline structures and the brainstem as a whole

Structures crossing the midline (thalamus, hypothalamus, brainstem). Dice of the union 11 + 12 ignores gray/white
swaps inside the brainstem and only measures where the brainstem is; computed once and saved to
`results/brainstem_union-e003_vs_e001.csv`.
""")

code(r'''
def bs_dice(item):
    c, f, case = item
    gt = np.isin(np.asanyarray(nib.load(CACHE / c / f / f"{case}_0000.nii.gz").dataobj), [11, 12])
    out = dict(contrast=c, field=f, case=case)
    for name in V:
        pr = np.isin(np.asanyarray(nib.load(PRED[name] / c / f / f"{case}.nii.gz").dataobj), [11, 12])
        out[f"bs_dice_{name}"] = 2 * (gt & pr).sum() / max(gt.sum() + pr.sum(), 1)
    return out

bs_file = CMP / "brainstem_union-e003_vs_e001.csv"
if bs_file.exists():
    BS = pd.read_csv(bs_file)
else:
    with Pool(48) as pool:
        BS = pd.DataFrame(pool.map(bs_dice, [tuple(r) for r in pm[["contrast", "field", "case"]].itertuples(index=False)], chunksize=2))
    BS.to_csv(bs_file, index=False)
BS["d"] = BS.bs_dice_e003 - BS.bs_dice_e001
display(BS.groupby(["contrast", "field"]).agg(
    n=("case", "size"), e001=("bs_dice_e001", "mean"), e003=("bs_dice_e003", "mean"),
    delta=("d", "mean"), e003_better=("d", lambda x: f"{(x > 0).sum()}/{len(x)}")).round(3))

# representative sub-P subject (closest to the e003 medians in the 3 contrasts at 3T)
h3 = pcm["e003"][pcm["e003"].field == "3T"]
wide = h3.pivot_table(index="subject", columns="contrast", values="dice").dropna()
score = (wide[CONTRASTS] - h3.groupby("contrast").dice.median()[CONTRASTS]).abs().sum(axis=1)
REP = score[score.index.str.startswith("sub-P")].idxmin(); print("representative subject:", REP)
for c in ("T1w", "T2w"):
    d = load_both(c, f"{REP}_ses-3T_{c}")
    show_cmp(d, f"{c}: thalamus (7, 8) and hypothalamus (13, 14)", labels=[7, 8, 13, 14], margin=10)
show_cmp(load_both("FLAIR", f"{REP}_ses-7T_FLAIR") if (PRED["e003"] / "FLAIR/7T" / f"{REP}_ses-7T_FLAIR.nii.gz").exists()
         else load_both("FLAIR", f"{REP}_ses-3T_FLAIR"), "FLAIR: brainstem (11, 12)", labels=[11, 12], margin=12)
''')
ws("4")

md("""
## 5. Largest gain, largest loss and the worst T2w cases

Whole brain, axial / coronal / sagittal through the brain center. The worst T2w cases are the three lowest mean Dice
of **e001** at 3T and at 7T.
""")

code(r'''
for what, row in (("gain", pm.nlargest(1, "d_dice").iloc[0]), ("loss", pm.nsmallest(1, "d_dice").iloc[0])):
    show_cmp(load_both(row.contrast, row.case), f"largest {what}: {row.case}   e001 {row.dice_e001:.3f} → e003 {row.dice_e003:.3f}")
worst = pd.concat([pm[(pm.contrast == "T2w") & (pm.field == f)].nsmallest(3, "dice_e001") for f in FIELDS])
display(worst[["case", "dice_e001", "dice_e003", "d_dice"]].round(3))
for row in worst.itertuples():
    show_cmp(load_both("T2w", row.case), f"{row.case}   e001 {row.dice_e001:.3f} → e003 {row.dice_e003:.3f}", axes=(2, 1))
''')
ws("5")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)", "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

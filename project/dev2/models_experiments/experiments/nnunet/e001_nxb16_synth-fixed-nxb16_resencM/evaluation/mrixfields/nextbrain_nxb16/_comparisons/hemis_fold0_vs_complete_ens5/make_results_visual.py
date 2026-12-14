"""Write results-visual.ipynb (next to this file): e001 hemis_fold0 ("hemis") vs complete_ens5 ("whole"), both
against NextBrain (nxb16). Visual check of results-summary.md.

Rows of the image figures: image | NextBrain | nxb16 whole (5 folds) | nxb16 hemis (fold 0).
Needs: results/ of compare.py (run.sh) + results/brainstem_union-hemis_vs_whole.csv (computed by the notebook if
missing), and the results/ of both evaluations (../../complete_ens5/results/, ../../hemis_fold0/results/).
The "What we see" texts come from what-we-see.md (sections "## <k>") in this folder.

    python make_results_visual.py
    jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb   (env nxb, from this folder)
Before 2026-11-26 this was section 10 (and the "(whole ...)" remarks) of the notebook of ../../hemis_fold0/
(old copy deleted; rules: ORGANIZATION.md).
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
# e001 nxb16: per hemisphere (hemis) vs whole image, against NextBrain on MRIxFields 3T and 7T

**hemis** = `hemis_fold0`: nxb16 **fold 0 only**, run on each hemisphere image separately (SuperSynth-based
midsagittal cut) and merged. **whole** = `complete_ens5`: nxb16 on the whole image, 5-fold ensemble.
Same cases, same NextBrain reference (16 structures). Δ = hemis − whole.
Each section shows numbers (`results/*.csv` and the two evaluations) then real images:
**image | NextBrain (mapped to nxb16) | nxb16 whole | nxb16 hemis**.

- Each variant alone: `../../complete_ens5/`, `../../hemis_fold0/`.
- ⚠ Two things change at once (hemisphere input **and** fold 0 instead of the 5-fold ensemble), so part of Δ can
  come from the ensemble.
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

HERE = Path.cwd()                      # <exp>/evaluation/mrixfields/nextbrain_nxb16/_comparisons/<name>
ME = HERE.parents[7]                   # models_experiments
EXP = HERE.parents[4]                  # experiments/nnunet/<exp>
TEST = ME / "data/real/mrixfields"
CMP = HERE / "results"
V = ("whole", "hemis")
RES = {"whole": HERE.parents[1] / "complete_ens5/results", "hemis": HERE.parents[1] / "hemis_fold0/results"}
PRED = {"whole": EXP / "predictions/mrixfields/complete_ens5", "hemis": EXP / "predictions/mrixfields/hemis_fold0"}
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
pm = pcm["hemis"].merge(pcm["whole"], on=k, suffixes=("_hemis", "_whole"))
pm["d_dice"] = pm.dice_hemis - pm.dice_whole
SHORT = {1: "WM", 2: "GM", 3: "Cb WM", 4: "Cb GM", 5: "Caudate+Acc", 6: "Putamen", 7: "Thal white",
         8: "Thal gray", 9: "Pallidum", 10: "SN/STN/RN", 11: "BS gray nuc", 12: "BS white nuc",
         13: "Hypoth gray", 14: "Hypoth white", 15: "Cb other", 16: "Hippo WM"}
LAB_COLORS = ["#000000", "#f5f5f5", "#c0603a", "#dcf8a4", "#e6a33c", "#7abadc", "#ec0db0", "#00a050",
              "#00d8ff", "#0c30ff", "#ffd700", "#a020f0", "#ffb6c1", "#ff4500", "#7fff00", "#556b2f", "#40e0d0"]
LAB_CMAP = ListedColormap(LAB_COLORS); LAB_NORM = BoundaryNorm(np.arange(-0.5, 17.5), 17)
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
               loc="lower center", ncol=min(len(labels), 8), frameon=False, fontsize=8)

def show_cmp(d, title, labels=None, margin=5, axes=(2, 1, 0)):
    """image | NextBrain | whole | hemis; whole brain (labels=None) or a crop around `labels`"""
    m = d["gt"] > 0 if labels is None else (np.isin(d["gt"], labels) | np.isin(d["whole"], labels) | np.isin(d["hemis"], labels))
    cen = centroid(d["gt"] > 0 if labels is None else np.isin(d["gt"], labels))
    fig, axs = plt.subplots(len(axes), 4, figsize=(13, 3.4 * len(axes)), squeeze=False)
    for row, axis in enumerate(axes):
        b = crop_box(m, axis, margin, d["zooms"]); sl = (slice(b[0], b[1]), slice(b[2], b[3]))
        im = take(d["img"], axis, cen[axis])[sl]
        for a, (key, t) in zip(axs[row], ((None, f"{d['contrast']}  {d['case']}"), ("gt", "NextBrain → nxb16"),
                                          ("whole", "nxb16 whole (5 folds)"), ("hemis", "nxb16 hemis (fold 0)"))):
            a.imshow(im, cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none"); a.set_xticks([]); a.set_yticks([])
            if key:
                a.imshow(np.ma.masked_equal(take(d[key], axis, cen[axis])[sl], 0), cmap=LAB_CMAP, norm=LAB_NORM,
                         alpha=0.55, interpolation="none")
            if row == 0: a.set_title(t, fontsize=8)
    fig.suptitle(title, y=1.0); label_legend(fig, range(1, 17) if labels is None else sorted(set(labels) | {1, 2}))
    plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.show()
''')

md("""
## 1. Overall: mean Dice of the 16 structures, paired per case

`results/compare_nxb16_contrast-field.csv` (label 0 = mean over the 16 structures; Wilcoxon signed-rank p).
""")

code(r'''
t = cmp_cf[cmp_cf.label == 0].set_index(["contrast", "field"])[
    ["n_cases", "dice_whole", "dice_hemis", "dice_diff_mean", "dice_diff_std", "pct_cases_improved", "wilcoxon_p"]]
display(t.round(4))

fig, ax = plt.subplots(figsize=(6.5, 5.5))
for c in CONTRASTS:
    for fld, mk in (("3T", "o"), ("7T", "^")):
        q = pm[(pm.contrast == c) & (pm.field == fld)]
        ax.scatter(q.dice_whole, q.dice_hemis, s=10, marker=mk, color=CCOL[c], alpha=0.6, edgecolor="none", label=f"{c} {fld}")
lo = min(pm.dice_whole.min(), pm.dice_hemis.min()) - 0.02; hi = max(pm.dice_whole.max(), pm.dice_hemis.max()) + 0.02
ax.plot([lo, hi], [lo, hi], color="#999", lw=0.8); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("whole, mean Dice"); ax.set_ylabel("hemis, mean Dice"); ax.grid(color="#eee", lw=0.6)
ax.legend(frameon=False, fontsize=7, ncol=2); ax.set_title("per case (above the line = hemis better)")
plt.tight_layout(); plt.show()

g = pd.read_csv(CMP / "compare_nxb16_contrast-field_group.csv")
display(g[g.label == 0].pivot_table(index=["contrast", "field"], columns="group",
                                    values=["dice_whole", "dice_hemis", "dice_diff_mean"]).round(3))
''')
ws("1")

md("""
## 2. Per structure: Δ Dice and volume error

Left: mean paired Δ Dice (blue = hemis better). Right: median relative volume difference vs NextBrain of each
variant (`summary_contrast-field.csv` of both evaluations), shown as whole → hemis.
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
ax.set_title("mean Δ Dice per structure (hemis − whole)"); fig.colorbar(im, ax=ax, shrink=0.7)
plt.tight_layout(); plt.show()

vol = {v: summ[v][summ[v].label > 0].pivot(index="label", columns=["contrast", "field"],
                                             values="rel_vol_diff_pct_median")[COLS] for v in V}
dice = {v: summ[v][summ[v].label > 0].pivot(index="label", columns=["contrast", "field"], values="dice_mean")[COLS] for v in V}
fmt = lambda a, b, f: pd.DataFrame({cf: [f.format(x) + " → " + f.format(y) for x, y in zip(a[cf], b[cf])] for cf in COLS},
                                   index=[f"{l} {SHORT[l]}" for l in a.index])
print("mean Dice, whole → hemis"); display(fmt(dice["whole"], dice["hemis"], "{:.2f}"))
print("median volume difference vs NextBrain (%), whole → hemis"); display(fmt(vol["whole"], vol["hemis"], "{:+.0f}"))
''')
ws("2")

md("""
## 3. Caudate on T1w / FLAIR: the frontal horn of the lateral ventricle

The caudate is the one structure that gets clearly worse with hemis on T1w / FLAIR. Table: caudate Dice and median
volume error of both variants; the mL of NextBrain background (row 0) labeled caudate (column 5), per case, from the
confusion matrices of both evaluations. Images: the case closest to the median caudate Δ on T1w 3T, crop around the
caudate.
""")

code(r'''
def bg_caudate(item):
    """mL of NextBrain background (0) labeled caudate (5) by each variant"""
    c, f, case = item
    g = nib.load(CACHE / c / f / f"{case}_0000.nii.gz"); bg = np.asanyarray(g.dataobj) == 0
    vml = np.prod(g.header.get_zooms()[:3]) / 1000
    out = dict(contrast=c, field=f, case=case)
    for name in V:
        out[f"bg_caudate_mL_{name}"] = (bg & (np.asanyarray(nib.load(PRED[name] / c / f / f"{case}.nii.gz").dataobj) == 5)).sum() * vml
    return out

cb_file = CMP / "caudate_on-background_hemis_vs_whole.csv"
if cb_file.exists():
    CB = pd.read_csv(cb_file)
else:
    with Pool(48) as pool:
        CB = pd.DataFrame(pool.map(bg_caudate, [tuple(r) for r in pm[["contrast", "field", "case"]].itertuples(index=False)], chunksize=2))
    CB.to_csv(cb_file, index=False)
cau = c16[c16.label == 5].set_index(["contrast", "field"])[["dice_whole", "dice_hemis", "dice_diff_mean", "pct_cases_improved"]]
cau["vol_med_whole_%"] = vol["whole"].loc[5]; cau["vol_med_hemis_%"] = vol["hemis"].loc[5]
cau = cau.join(CB.groupby(["contrast", "field"])[["bg_caudate_mL_whole", "bg_caudate_mL_hemis"]].median()
               .rename(columns=lambda s: s.replace("bg_caudate_mL", "median_mL_bg→caudate")))
display(cau.loc[COLS].round(3))

q = cmp_pc[(cmp_pc.label == 5) & (cmp_pc.contrast == "T1w") & (cmp_pc.field == "3T")].copy()
q["dd"] = q.dice_hemis - q.dice_whole
CAU = q.iloc[(q.dd - q.dd.median()).abs().argsort().iloc[0]]
print(f"median caudate case: {CAU.case}  caudate Dice whole {CAU.dice_whole:.3f} → hemis {CAU.dice_hemis:.3f}")
for c in ("T1w", "FLAIR"):
    case = CAU.case.replace("_T1w", f"_{c}")
    if (PRED["hemis"] / c / "3T" / f"{case}.nii.gz").exists():
        show_cmp(load_both(c, case), f"{c} {case}: caudate + accumbens (5)", labels=[5], margin=15)
''')
ws("3")

md("""
## 4. Midline structures and the brainstem as a whole

The hemisphere split changes what the network sees at the midline, so the structures crossing it (thalamus,
hypothalamus, brainstem) are the ones to check. Dice of the union 11 + 12 ignores gray/white swaps inside the
brainstem and only measures where the brainstem is; computed once and saved to
`results/brainstem_union-hemis_vs_whole.csv`.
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

bs_file = CMP / "brainstem_union-hemis_vs_whole.csv"
if bs_file.exists():
    BS = pd.read_csv(bs_file)
else:
    with Pool(48) as pool:
        BS = pd.DataFrame(pool.map(bs_dice, [tuple(r) for r in pm[["contrast", "field", "case"]].itertuples(index=False)], chunksize=2))
    BS.to_csv(bs_file, index=False)
BS["d"] = BS.bs_dice_hemis - BS.bs_dice_whole
display(BS.groupby(["contrast", "field"]).agg(
    n=("case", "size"), whole=("bs_dice_whole", "mean"), hemis=("bs_dice_hemis", "mean"),
    delta=("d", "mean"), hemis_better=("d", lambda x: f"{(x > 0).sum()}/{len(x)}")).round(3))

# representative sub-P subject (closest to the hemis medians in the 3 contrasts at 3T)
h3 = pcm["hemis"][pcm["hemis"].field == "3T"]
wide = h3.pivot_table(index="subject", columns="contrast", values="dice").dropna()
score = (wide[CONTRASTS] - h3.groupby("contrast").dice.median()[CONTRASTS]).abs().sum(axis=1)
REP = score[score.index.str.startswith("sub-P")].idxmin(); print("representative subject:", REP)
for c in ("T1w", "T2w"):
    d = load_both(c, f"{REP}_ses-3T_{c}")
    show_cmp(d, f"{c}: thalamus (7, 8) and hypothalamus (13, 14)", labels=[7, 8, 13, 14], margin=10)
show_cmp(load_both("FLAIR", f"{REP}_ses-7T_FLAIR") if (PRED["hemis"] / "FLAIR/7T" / f"{REP}_ses-7T_FLAIR.nii.gz").exists()
         else load_both("FLAIR", f"{REP}_ses-3T_FLAIR"), "FLAIR: brainstem (11, 12)", labels=[11, 12], margin=12)
''')
ws("4")

md("""
## 5. Largest gain, largest loss and the worst T2w cases

Whole brain, axial / coronal / sagittal through the brain center. The worst T2w cases are the three lowest mean Dice
of **whole** at 3T and at 7T.
""")

code(r'''
for what, row in (("gain", pm.nlargest(1, "d_dice").iloc[0]), ("loss", pm.nsmallest(1, "d_dice").iloc[0])):
    show_cmp(load_both(row.contrast, row.case), f"largest {what}: {row.case}   whole {row.dice_whole:.3f} → hemis {row.dice_hemis:.3f}")
worst = pd.concat([pm[(pm.contrast == "T2w") & (pm.field == f)].nsmallest(3, "dice_whole") for f in FIELDS])
display(worst[["case", "dice_whole", "dice_hemis", "d_dice"]].round(3))
for row in worst.itertuples():
    show_cmp(load_both("T2w", row.case), f"{row.case}   whole {row.dice_whole:.3f} → hemis {row.dice_hemis:.3f}", axes=(2, 1))
''')
ws("5")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)", "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

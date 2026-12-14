"""Write results-visual.ipynb (next to this file): e006 complete_fold0 ("e006") vs e003 hemis_fold0 ("e003"), both
nxb18 models (16 nxb16 structures + ventricles 17 + CSF 18), against NextBrain mapped to the 16 nxb16 structures,
MRIxFields 7T only. Visual check of results-summary.md.

Written 2026-12-08 from ../e004_hemis_vs_e005_hemis/make_results_visual.py (same sections). Differences: e006 runs on
the whole image (no hemisphere split, non-brain tissue kept), so section 3 also counts the labels e006 / e003 put on
NextBrain background, and how far from the NextBrain brain they are.
Rows of the image figures: image | NextBrain | e003 hemis | e006 complete.
Needs: results/ of compare.py (run.sh) + results/brainstem_union-e006_vs_e003.csv and
results/caudate_on-background_e006_vs_e003.csv (computed by the notebook if missing), and the results/ and predictions
(e003 hemis_fold0, e006 complete_fold0) of both evaluations. The "What we see" texts come from what-we-see.md
(sections "## <k>").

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
# e006 complete vs e003 hemis (both nxb18), against NextBrain on MRIxFields 7T

Both models are nnU-Net ResEnc M fold 0 with the same recipe, label space **nxb18** (16 nxb16 structures + ventricles
17 + CSF 18) and intensity tree nxb18; the training label maps and the way the test images are predicted differ:
**e006** = `e006_nxb18_synth-fixed-nxb18-wb_resencM`, trained on the **whole-brain** label maps of the new `gt_labels_5_cases` pipeline
(`nxb-5subj-wb`), predicted on the **whole image** (`predictions/mrixfields/complete_fold0`);
**e003** = `e003_nxb18_synth-fixed-nxb18_resencM`, trained on `nxb-5subj-csf` (hemisphere label maps), run on each hemisphere image
(SuperSynth midsagittal cut, non-brain tissue removed) and merged (`predictions/mrixfields/hemis_fold0`).
So a difference mixes two causes (training data, whole image vs hemispheres) that this comparison cannot separate.
Same 460 cases (7T only), same NextBrain reference mapped to the 16 nxb16 structures (a predicted 17 / 18 counts as
"not that structure"). Δ = e006 − e003.
Each section shows numbers (`results/*.csv` and the two evaluations) then real images:
**image | NextBrain (mapped to nxb16) | e003 hemis | e006 complete**.

- Each model alone: `experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/`,
  `experiments/nnunet/e006_nxb18_synth-fixed-nxb18-wb_resencM/evaluation/mrixfields/nextbrain_nxb18/complete_fold0/`.
- Kernel: conda env `nxb`.
""")


code(r'''
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.patches import Patch
from scipy.ndimage import distance_transform_edt
from IPython.display import display

HERE = Path.cwd()                      # models_experiments/evaluation/mrixfields/nxb16/<name>
ME = HERE.parents[3]                   # models_experiments
EXPD = ME / "experiments/nnunet"
TEST = ME / "data/real/mrixfields"
CMP = HERE / "results"
V = ("e003", "e006")                   # reference, candidate
E6 = EXPD / "e006_nxb18_synth-fixed-nxb18-wb_resencM"
E3 = EXPD / "e003_nxb18_synth-fixed-nxb18_resencM"
RES = {"e006": E6 / "evaluation/mrixfields/nextbrain_nxb18/complete_fold0/results",
       "e003": E3 / "evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/results"}
PRED = {"e006": E6 / "predictions/mrixfields/complete_fold0",
        "e003": E3 / "predictions/mrixfields/hemis_fold0"}
TITLE = {"e003": "e003 hemis (nxb-5subj-csf)", "e006": "e006 complete (nxb-5subj-wb)"}
CACHE = TEST / "gt/nextbrain/nxb16"    # NextBrain mapped to nxb16 (<case>_0000.nii.gz)
IMG = TEST / "images/complete"
CONTRASTS = ["T1w", "FLAIR", "T2w"]; FIELDS = ["7T"]
COLS = [(c, f) for c in CONTRASTS for f in FIELDS]
CCOL = {"T1w": "#2a78d6", "FLAIR": "#eb6834", "T2w": "#1baf7a"}
assert ME.joinpath("registry").is_dir() and all(p.exists() for p in PRED.values()), "run from this folder"

cmp_cf = pd.read_csv(CMP / "compare_nxb16_contrast-field.csv")
cmp_pc = pd.read_csv(CMP / "compare_nxb16_per-case.csv")
pc = {v: pd.read_csv(RES[v] / "per-case.csv") for v in V}
pcm = {v: (lambda x: x[x.field == "7T"])(pd.read_csv(RES[v] / "per-case_mean.csv")) for v in V}
summ = {v: (lambda x: x[x.field == "7T"])(pd.read_csv(RES[v] / "summary_contrast-field.csv")) for v in V}
k = ["contrast", "field", "case", "subject"]
pm = pcm["e006"].merge(pcm["e003"], on=k, suffixes=("_e006", "_e003"))
pm["d_dice"] = pm.dice_e006 - pm.dice_e003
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
    """image | NextBrain | e003 | e006; whole brain (labels=None; crop around the union of the three label maps, so
    labels outside NextBrain's brain stay visible) or a crop around `labels`"""
    m = ((d["gt"] > 0) | (d["e003"] > 0) | (d["e006"] > 0)) if labels is None else (np.isin(d["gt"], labels) | np.isin(d["e003"], labels) | np.isin(d["e006"], labels))
    cen = centroid(d["gt"] > 0 if labels is None else np.isin(d["gt"], labels))
    fig, axs = plt.subplots(len(axes), 4, figsize=(13, 3.4 * len(axes)), squeeze=False)
    for row, axis in enumerate(axes):
        b = crop_box(m, axis, margin, d["zooms"]); sl = (slice(b[0], b[1]), slice(b[2], b[3]))
        im = take(d["img"], axis, cen[axis])[sl]
        for a, (key, t) in zip(axs[row], ((None, f"{d['contrast']}  {d['case']}"), ("gt", "NextBrain → nxb16"),
                                          ("e003", TITLE["e003"]), ("e006", TITLE["e006"]))):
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
    ["n_cases", "dice_e003", "dice_e006", "dice_diff_mean", "dice_diff_std", "pct_cases_improved", "wilcoxon_p"]]
display(t.round(4))

fig, ax = plt.subplots(figsize=(6.5, 5.5))
for c in CONTRASTS:
    for grp, mk in (("P", "o"), ("R", "^")):
        q = pm[(pm.contrast == c) & (pm.subject.str[4] == grp)]
        ax.scatter(q.dice_e003, q.dice_e006, s=10, marker=mk, color=CCOL[c], alpha=0.6, edgecolor="none", label=f"{c} sub-{grp}*")
lo = min(pm.dice_e003.min(), pm.dice_e006.min()) - 0.01; hi = max(pm.dice_e003.max(), pm.dice_e006.max()) + 0.01
ax.plot([lo, hi], [lo, hi], color="#999", lw=0.8); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("e003 hemis, mean Dice"); ax.set_ylabel("e006 complete, mean Dice"); ax.grid(color="#eee", lw=0.6)
ax.legend(frameon=False, fontsize=7, ncol=2); ax.set_title("per case, 7T (above the line = e006 better)")
plt.tight_layout(); plt.show()

g = pd.read_csv(CMP / "compare_nxb16_contrast-field_group.csv")
display(g[g.label == 0].pivot_table(index=["contrast", "field"], columns="group",
                                    values=["dice_e003", "dice_e006", "dice_diff_mean"]).round(3))
''')
ws("1")

md("""
## 2. Per structure: Δ Dice and volume error

Left: mean paired Δ Dice (blue = e006 better). Then: mean Dice and median relative volume difference vs NextBrain of
each variant (`summary_contrast-field.csv` of both evaluations), shown as e003 → e006.
""")

code(r'''
c16 = cmp_cf[cmp_cf.label > 0]
D = c16.pivot(index="label", columns=["contrast", "field"], values="dice_diff_mean")[COLS]
P = c16.pivot(index="label", columns=["contrast", "field"], values="pct_cases_improved")[COLS]
fig, ax = plt.subplots(figsize=(6, 6.2))
im = ax.imshow(D.values, cmap="RdBu", norm=TwoSlopeNorm(0, -0.08, 0.08), aspect="auto")
for (r, cc), v in np.ndenumerate(D.values):
    ax.text(cc, r, f"{v:+.3f}\n({P.values[r, cc]:.0f}%)", ha="center", va="center", fontsize=6.5,
            color="white" if abs(v) > 0.055 else "#222")
ax.set_xticks(range(len(COLS))); ax.set_xticklabels([f"{c}\n{f}" for c, f in COLS], fontsize=8)
ax.set_yticks(range(16)); ax.set_yticklabels([f"{l} {SHORT[l]}" for l in D.index], fontsize=8)
ax.set_title("mean Δ Dice per structure (e006 − e003)\n(% of cases e006 better)"); fig.colorbar(im, ax=ax, shrink=0.7)
plt.tight_layout(); plt.show()

vol = {v: summ[v][summ[v].label > 0].pivot(index="label", columns=["contrast", "field"],
                                             values="rel_vol_diff_pct_median")[COLS] for v in V}
dice = {v: summ[v][summ[v].label > 0].pivot(index="label", columns=["contrast", "field"], values="dice_mean")[COLS] for v in V}
fmt = lambda a, b, f: pd.DataFrame({cf: [f.format(x) + " → " + f.format(y) for x, y in zip(a[cf], b[cf])] for cf in COLS},
                                   index=[f"{l} {SHORT[l]}" for l in a.index])
print("mean Dice, e003 → e006"); display(fmt(dice["e003"], dice["e006"], "{:.3f}"))
print("median volume difference vs NextBrain (%), e003 → e006"); display(fmt(vol["e003"], vol["e006"], "{:+.0f}"))
''')
ws("2")

md("""
## 3. Labels outside NextBrain's brain, caudate, ventricles and CSF

e006 sees the whole image (skull, neck, non-brain tissue) while e003 only sees skull-stripped hemispheres. First table
(median over cases, mL): NextBrain background (label 0) labeled as one of the 16 structures, split into within 5 mm of
NextBrain's brain and farther than 5 mm (stray labels), and NextBrain background labeled caudate (5), ventricles (17),
CSF (18); NextBrain tissue (labels 1–16) labeled ventricles / CSF. Then caudate Dice and median volume error of both. Images: the case closest to the median caudate Δ in
the contrast where the caudate Δ is largest, crop around the caudate, in the three contrasts of that subject.
""")

code(r'''
def bg_caudate(item):
    """mL of NextBrain background (0) labeled 5 / 17 / 18, and of NextBrain tissue labeled 17 / 18, by each variant"""
    c, f, case = item
    g = nib.load(CACHE / c / f / f"{case}_0000.nii.gz"); gt = np.asanyarray(g.dataobj); bg = gt == 0; ti = ~bg
    vml = np.prod(g.header.get_zooms()[:3]) / 1000
    far = distance_transform_edt(bg, sampling=g.header.get_zooms()[:3]) > 5   # > 5 mm from NextBrain's brain
    out = dict(contrast=c, field=f, case=case)
    for name in V:
        p = np.asanyarray(nib.load(PRED[name] / c / f / f"{case}.nii.gz").dataobj)
        s16 = (p >= 1) & (p <= 16)
        out[f"bg_near_mL_{name}"] = (bg & ~far & s16).sum() * vml
        out[f"bg_far_mL_{name}"] = (far & s16).sum() * vml
        out[f"bg_far_any_mL_{name}"] = (far & (p > 0)).sum() * vml
        out[f"bg_caudate_mL_{name}"] = (bg & (p == 5)).sum() * vml
        out[f"bg_ventricles_mL_{name}"] = (bg & (p == 17)).sum() * vml
        out[f"bg_csf_mL_{name}"] = (bg & (p == 18)).sum() * vml
        out[f"tissue_ventricles_mL_{name}"] = (ti & (p == 17)).sum() * vml
        out[f"tissue_csf_mL_{name}"] = (ti & (p == 18)).sum() * vml
    return out

cb_file = CMP / "caudate_on-background_e006_vs_e003.csv"
if cb_file.exists():
    CB = pd.read_csv(cb_file)
else:
    with Pool(48) as pool:
        CB = pd.DataFrame(pool.map(bg_caudate, [tuple(r) for r in pm[["contrast", "field", "case"]].itertuples(index=False)], chunksize=2))
    CB.to_csv(cb_file, index=False)
mcols = [f"{q}_mL_{v}" for q in ("bg_near", "bg_far", "bg_far_any", "bg_caudate", "bg_ventricles", "bg_csf",
                                  "tissue_ventricles", "tissue_csf") for v in V]
print("median mL per case (bg = NextBrain background, tissue = NextBrain labels 1-16; far = > 5 mm from NextBrain's"
      " brain; bg_far_any includes ventricles / CSF)")
display(CB.groupby(["contrast", "field"])[mcols].median().loc[COLS].T.round(1))
print("cases with > 1 mL of stray labels (bg_far, labels 1-16):")
display(CB.groupby(["contrast", "field"])[[f"bg_far_mL_{v}" for v in V]].agg(lambda x: f"{(x > 1).sum()}/{len(x)}").loc[COLS])
cau = c16[c16.label == 5].set_index(["contrast", "field"])[["dice_e003", "dice_e006", "dice_diff_mean", "pct_cases_improved"]]
cau["vol_med_e003_%"] = vol["e003"].loc[5]; cau["vol_med_e006_%"] = vol["e006"].loc[5]
display(cau.loc[COLS].round(3))

CC = cau.dice_diff_mean.abs().idxmax()[0]
q = cmp_pc[(cmp_pc.label == 5) & (cmp_pc.contrast == CC) & (cmp_pc.field == "7T")].copy()
q["dd"] = q.dice_e006 - q.dice_e003
CAU = q.iloc[(q.dd - q.dd.median()).abs().argsort().iloc[0]]
print(f"contrast with the largest caudate Δ: {CC}; median case: {CAU.case}  caudate Dice e003 {CAU.dice_e003:.3f} → e006 {CAU.dice_e006:.3f}")
for c in CONTRASTS:
    case = CAU.case.replace(f"_{CC}", f"_{c}")
    if all((PRED[v] / c / "7T" / f"{case}.nii.gz").exists() for v in V):
        show_cmp(load_both(c, case), f"{c} {case}: caudate + accumbens (5)", labels=[5], margin=15)

# case with the most stray labels of e006 (labels 1-16 > 5 mm from NextBrain's brain)
ST = CB.loc[CB.bg_far_mL_e006.idxmax()]
print(f"most stray labels of e006: {ST.case}  e006 {ST.bg_far_mL_e006:.1f} mL, e003 {ST.bg_far_mL_e003:.1f} mL")
d = load_both(ST.contrast, ST.case)
far = distance_transform_edt(d["gt"] == 0, sampling=d["zooms"]) > 5
cen_st = centroid(far & (d["e006"] >= 1) & (d["e006"] <= 16))
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for a, axis in zip(axs, (2, 1, 0)):
    a.imshow(take(d["img"], axis, cen_st[axis]), cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none")
    a.imshow(np.ma.masked_equal(take(d["e006"], axis, cen_st[axis]), 0), cmap=LAB_CMAP, norm=LAB_NORM, alpha=0.55, interpolation="none")
    a.contour(take(d["gt"] > 0, axis, cen_st[axis]), levels=[0.5], colors="yellow", linewidths=0.6)
    a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"{ST.case}: e006 labels, through the centre of its stray labels (yellow = NextBrain brain outline)")
plt.tight_layout(); plt.show()
''')
ws("3")

md("""
## 4. Midline structures and the brainstem as a whole

Structures crossing the midline (thalamus, hypothalamus, brainstem). Dice of the union 11 + 12 ignores gray/white
swaps inside the brainstem and only measures where the brainstem is; computed once and saved to
`results/brainstem_union-e006_vs_e003.csv`.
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

bs_file = CMP / "brainstem_union-e006_vs_e003.csv"
if bs_file.exists():
    BS = pd.read_csv(bs_file)
else:
    with Pool(48) as pool:
        BS = pd.DataFrame(pool.map(bs_dice, [tuple(r) for r in pm[["contrast", "field", "case"]].itertuples(index=False)], chunksize=2))
    BS.to_csv(bs_file, index=False)
BS["d"] = BS.bs_dice_e006 - BS.bs_dice_e003
display(BS.groupby(["contrast", "field"]).agg(
    n=("case", "size"), e003=("bs_dice_e003", "mean"), e006=("bs_dice_e006", "mean"),
    delta=("d", "mean"), e006_better=("d", lambda x: f"{(x > 0).sum()}/{len(x)}")).round(3))

# representative sub-P subject (closest to the e006 medians in the 3 contrasts at 7T)
h7 = pcm["e006"][pcm["e006"].field == "7T"]
wide = h7.pivot_table(index="subject", columns="contrast", values="dice").dropna()
score = (wide[CONTRASTS] - h7.groupby("contrast").dice.median()[CONTRASTS]).abs().sum(axis=1)
REP = score[score.index.str.startswith("sub-P")].idxmin(); print("representative subject:", REP)
for c in ("T1w", "T2w"):
    d = load_both(c, f"{REP}_ses-7T_{c}")
    show_cmp(d, f"{c}: thalamus (7, 8) and hypothalamus (13, 14)", labels=[7, 8, 13, 14], margin=10)
show_cmp(load_both("FLAIR", f"{REP}_ses-7T_FLAIR"), "FLAIR: brainstem (11, 12)", labels=[11, 12], margin=12)
''')
ws("4")

md("""
## 5. Largest gain, largest loss and the worst cases of e003

Whole brain, axial / coronal / sagittal through the brain center. The worst cases are the two lowest mean Dice of
**e003** in each contrast.
""")

code(r'''
for what, row in (("gain", pm.nlargest(1, "d_dice").iloc[0]), ("loss", pm.nsmallest(1, "d_dice").iloc[0])):
    show_cmp(load_both(row.contrast, row.case), f"largest {what}: {row.case}   e003 {row.dice_e003:.3f} → e006 {row.dice_e006:.3f}")
worst = pd.concat([pm[pm.contrast == c].nsmallest(2, "dice_e003") for c in CONTRASTS])
display(worst[["case", "dice_e003", "dice_e006", "d_dice"]].round(3))
for row in worst.itertuples():
    show_cmp(load_both(row.contrast, row.case), f"{row.case}   e003 {row.dice_e003:.3f} → e006 {row.dice_e006:.3f}", axes=(2, 1))
''')
ws("5")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)", "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

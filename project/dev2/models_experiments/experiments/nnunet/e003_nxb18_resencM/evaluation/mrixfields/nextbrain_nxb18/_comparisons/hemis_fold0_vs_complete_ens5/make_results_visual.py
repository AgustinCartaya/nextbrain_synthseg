"""Write results-visual.ipynb (next to this file): e003 hemis_fold0 ("emis") vs complete_ens5 ("whole"), both
against NextBrain (nxb16 mapping). Visual check of results-summary.md.

Rows of the image figures: image | NextBrain | nxb18 whole (5 folds) | nxb18 emis (fold 0).
Needs: results/ of compare.py (run.sh), and the results/ of both evaluations
(../../complete_ens5/results/, ../../hemis_fold0/results/: per-case*.csv, summary, confusion_<field>.npz).
The "What we see" texts come from what-we-see.md (sections "## <k>") in this folder.
Not here: nxb16 (models_experiments/evaluation/mrixfields/nxb16/), SuperSynth (../../../supersynth_ventricles-csf/).

    python make_results_visual.py
    jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb   (env nxb, from this folder)
Before 2026-11-26 this was the notebook of ../../hemis_fold0/ (old copy deleted; rules: ORGANIZATION.md).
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
# e003 nxb18: per hemisphere (emis) vs whole image, against NextBrain on MRIxFields 3T and 7T

**emis** = `hemis_fold0`: nxb18 **fold 0 only**, run on each hemisphere image separately (SuperSynth-based
midsagittal cut, non-brain tissue removed, brainstem / ventricles / CSF kept on both sides) and merged (non-zero
label wins, left wins on overlap). **whole** = `complete_ens5`: nxb18 on the whole image, 5-fold ensemble.
Each section shows numbers (`results/*.csv` and the two evaluations) then real images:
**image | NextBrain (mapped to nxb16) | nxb18 whole | nxb18 emis**.

- Reference: NextBrain only (16 structures). Each variant alone: `../../complete_ens5/`, `../../hemis_fold0/`.
- Two things change at once (hemisphere input **and** 1 fold instead of 5; the hemisphere images are also
  skull-stripped), so the gain cannot be attributed to the split alone.
- Kernel: conda env `nxb`.
""")

code(r'''
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.patches import Patch
from IPython.display import display

HERE = Path.cwd()                      # <exp>/evaluation/mrixfields/nextbrain_nxb18/_comparisons/<name>
ME = HERE.parents[7]                   # models_experiments
EXP = HERE.parents[4]                  # experiments/nnunet/<exp>
TEST = ME / "data/real/mrixfields"
CMP = HERE / "results"
RES = {"whole": HERE.parents[1] / "complete_ens5/results", "emis": HERE.parents[1] / "hemis_fold0/results"}
PRED = {"whole": EXP / "predictions/mrixfields/complete_ens5", "emis": EXP / "predictions/mrixfields/hemis_fold0"}
CACHE = TEST / "gt/nextbrain/nxb16"    # NextBrain mapped to nxb16 (<case>_0000.nii.gz)
IMG = TEST / "images/complete"
NBRAW = TEST / "gt/nextbrain/native"
NB_LUT = ME.parent / "libraries/nextbrain-utils/nextbrain_utils/lut/NextBrainLUT.txt"
FIELDS, CONTRASTS = ["3T", "7T"], ["T1w", "FLAIR", "T2w"]
COLS = [(c, f) for c in CONTRASTS for f in FIELDS]
CCOL = {"T1w": "#2a78d6", "FLAIR": "#eb6834", "T2w": "#1baf7a"}
assert all(p.exists() for p in list(RES.values()) + list(PRED.values()) + [CMP])

ren = lambda c: c.replace("nxb18", "whole")             # compare.py named the reference "nxb18"
cmp_case = pd.read_csv(CMP / "compare_nxb18_per-case.csv").rename(columns=ren)
cmp = pd.read_csv(CMP / "compare_nxb18_contrast-field.csv").rename(columns=ren)
grp = pd.read_csv(CMP / "compare_nxb18_contrast-field_group.csv").rename(columns=ren)
pcm = {k: pd.read_csv(v / "per-case_mean.csv") for k, v in RES.items()}
per_case = {k: pd.read_csv(v / "per-case.csv") for k, v in RES.items()}
summ = {k: pd.read_csv(v / "summary_contrast-field.csv") for k, v in RES.items()}
csf = {k: pd.read_csv(v / "per-case_csf.csv") for k, v in RES.items()}
SHORT = {1: "WM", 2: "GM", 3: "Cb WM", 4: "Cb GM", 5: "Caudate+Acc", 6: "Putamen", 7: "Thal white",
         8: "Thal gray", 9: "Pallidum", 10: "SN/STN/RN", 11: "BS gray nuc", 12: "BS white nuc",
         13: "Hypoth gray", 14: "Hypoth white", 15: "Cb other", 16: "Hippo WM", 17: "Ventricles", 18: "CSF"}
NB_NAMES = {}
for line in NB_LUT.read_text().splitlines():
    p = line.split()
    if len(p) >= 2 and p[0].isdigit():
        NB_NAMES[int(p[0])] = p[1]
LAB_COLORS = ["#000000", "#f5f5f5", "#c0603a", "#dcf8a4", "#e6a33c", "#7abadc", "#ec0db0", "#00a050",
              "#00d8ff", "#0c30ff", "#ffd700", "#a020f0", "#ffb6c1", "#ff4500", "#7fff00", "#556b2f", "#40e0d0",
              "#b22222", "#000080"]
LAB_CMAP = ListedColormap(LAB_COLORS); LAB_NORM = BoundaryNorm(np.arange(-0.5, 19.5), 19)
VC_CMAP = ListedColormap(["#ff3b30", "#1e90ff"])     # 1 ventricles, 2 CSF
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "font.size": 9})
display(cmp_case.drop_duplicates("case").groupby(["field", "contrast"]).size().unstack().rename_axis(None, axis=1))
''')

code(r'''
# ---------- loading and plotting helpers ----------
canon = nib.as_closest_canonical                    # RAS: x=L->R, y=P->A, z=I->S
def _load(p, dtype=np.uint8):
    return np.asanyarray(canon(nib.load(p)).dataobj).astype(dtype)

def load_case(contrast, case, raw=False):
    """image, NextBrain->nxb16 (gt), nxb18 whole, nxb18 emis[, original NextBrain labels]"""
    f = case.split("_ses-")[1].split("_")[0]
    im = canon(nib.load(IMG / contrast / f / f"{case}_0000.nii.gz"))
    d = dict(contrast=contrast, case=case, field=f, zooms=im.header.get_zooms()[:3],
             img=np.asanyarray(im.dataobj).astype(np.float32),
             gt=_load(CACHE / contrast / f / f"{case}_0000.nii.gz"),
             whole=_load(PRED["whole"] / contrast / f / f"{case}.nii.gz"),
             emis=_load(PRED["emis"] / contrast / f / f"{case}.nii.gz"))
    if raw:
        d["raw"] = _load(NBRAW / contrast / f / f"{case}_0000.nii.gz", np.int32)
    m = d["gt"] > 0
    d["lo"], d["hi"] = np.percentile(d["img"][m], [1, 99.5]) if m.any() else np.percentile(d["img"], [1, 99.5])
    d["ml"] = np.prod(d["zooms"]) / 1000
    return d

def take(vol, axis, idx):
    return np.rot90(np.take(vol, idx, axis=axis))  # anterior/superior up

def centroid(mask):
    return [int(round(c)) for c in np.argwhere(mask).mean(0)]

def crop_box(mask, axis, margin_mm=15, zooms=(0.5,) * 3):
    proj = np.rot90(mask.any(axis=axis)); r, c = np.where(proj)
    other = [a for a in range(3) if a != axis]
    mr, mc = int(margin_mm / zooms[other[1]]), int(margin_mm / zooms[other[0]])
    return (max(r.min() - mr, 0), r.max() + mr, max(c.min() - mc, 0), c.max() + mc)

def show_row(axs, d, axis, idx, box=None, title=True, vc=False):
    """image | NextBrain | whole | emis (all labels; vc=True: only ventricles red / CSF blue)"""
    sl = (slice(box[0], box[1]), slice(box[2], box[3])) if box else (slice(None),) * 2
    im, gt, pw, pe = (take(d[k], axis, idx)[sl] for k in ("img", "gt", "whole", "emis"))
    for a in axs:
        a.imshow(im, cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none"); a.set_xticks([]); a.set_yticks([])
    if vc:
        tov = lambda p: np.where(p == 17, 1, np.where(p == 18, 2, 0))
        for a, s in ((axs[2], tov(pw)), (axs[3], tov(pe))):
            a.imshow(np.ma.masked_equal(s, 0), cmap=VC_CMAP, vmin=1, vmax=2, alpha=0.6, interpolation="none")
        axs[1].imshow(np.ma.masked_equal(gt, 0), cmap=LAB_CMAP, norm=LAB_NORM, alpha=0.55, interpolation="none")
    else:
        for a, s in ((axs[1], gt), (axs[2], pw), (axs[3], pe)):
            a.imshow(np.ma.masked_equal(s, 0), cmap=LAB_CMAP, norm=LAB_NORM, alpha=0.55, interpolation="none")
    if title:
        sfx = "  red vent / blue CSF" if vc else ""
        for a, t in zip(axs, (f"{d['contrast']}  {d['case']}", "NextBrain → nxb16", "nxb18 whole (5 folds)" + sfx,
                              "nxb18 emis (fold 0)" + sfx)):
            a.set_title(t, fontsize=8)

def label_legend(fig, labels, **kw):
    fig.legend(handles=[Patch(color=LAB_COLORS[l], label=f"{l} {SHORT[l]}") for l in labels],
               loc="lower center", ncol=min(len(labels), 10), frameon=False, fontsize=8, **kw)

def four_views(d, axes=(2, 1), suptitle=None, vc=False):
    cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(len(axes), 4, figsize=(13, 3.4 * len(axes)), squeeze=False)
    for row, axis in enumerate(axes):
        show_row(axs[row], d, axis, cen[axis], box=crop_box(d["gt"] > 0, axis, 5, d["zooms"]), title=(row == 0), vc=vc)
    if suptitle: fig.suptitle(suptitle, y=1.0)
    if not vc:
        label_legend(fig, range(1, 19)); plt.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        plt.tight_layout()
    plt.show()
''')

md("""
## 1. Overall: emis vs whole, mean Dice of the 16 structures against NextBrain

One dot per case (x = whole, y = emis; above the diagonal = emis better). Tables: paired difference
(`results/compare_nxb18_contrast-field.csv`) and the same by subject group (P / R).
""")

code(r'''
m = cmp_case.groupby(["contrast", "field", "case", "group"], as_index=False)[["dice_whole", "dice_emis"]].mean()
fig, axs = plt.subplots(2, 3, figsize=(13, 8.4), sharex=True, sharey=True)
for i, f in enumerate(FIELDS):
    for j, c in enumerate(CONTRASTS):
        a = axs[i, j]; q = m[(m.contrast == c) & (m.field == f)]
        for g, mk in (("R", "o"), ("P", "D")):
            t = q[q.group == g]
            a.scatter(t.dice_whole, t.dice_emis, s=12 if g == "R" else 22, marker=mk, color=CCOL[c],
                      alpha=0.55 if g == "R" else 0.95, edgecolor="white", lw=0.5, label=f"sub-{g}*")
        a.plot([0, 1], [0, 1], color="#999", lw=0.8); a.set_xlim(0.3, 0.75); a.set_ylim(0.3, 0.75)
        dd = q.dice_emis - q.dice_whole
        a.set_title(f"{c} {f}: {q.dice_whole.mean():.3f} → {q.dice_emis.mean():.3f} ({dd.mean():+.3f}, "
                    f"{(dd > 0).mean() * 100:.0f}% up)", fontsize=8.5)
        a.grid(color="#eee", lw=0.6)
        if i == 1: a.set_xlabel("whole Dice (mean of 16)")
        if j == 0: a.set_ylabel("emis Dice (mean of 16)")
axs[0, 0].legend(frameon=False, fontsize=8); plt.tight_layout(); plt.show()
display(cmp[cmp.label == 0][["contrast", "field", "n_cases", "dice_whole", "dice_emis", "dice_diff_mean",
                             "dice_diff_std", "pct_cases_improved", "wilcoxon_p"]].round(4))
display(grp[grp.label == 0][["contrast", "field", "group", "n_cases", "dice_whole", "dice_emis", "dice_diff_mean",
                             "pct_cases_improved"]].round(3))
''')
ws("1")

md("""
## 2. Per-structure change (emis − whole) and volume error

Left: mean paired Dice difference per structure (green = emis better). Right: emis median |relative volume
difference| vs NextBrain, with whole's in parentheses (colour = emis − whole). Table: signed median volume difference.
""")

code(r'''
s = cmp[cmp.label > 0]
dd = s.pivot(index="label", columns=["contrast", "field"], values="dice_diff_mean")[COLS]
ve = s.pivot(index="label", columns=["contrast", "field"], values="abs_rel_vol_err_emis")[COLS]
vw = s.pivot(index="label", columns=["contrast", "field"], values="abs_rel_vol_err_whole")[COLS]
ylab = [f"{l} {SHORT[l]}" for l in dd.index]
fig, axs = plt.subplots(1, 2, figsize=(15, 6.4))
im0 = axs[0].imshow(dd.values, cmap="PRGn", norm=TwoSlopeNorm(0, -0.15, 0.15), aspect="auto")
im1 = axs[1].imshow((ve.values - vw.values).clip(-50, 50), cmap="RdBu_r", norm=TwoSlopeNorm(0, -50, 50), aspect="auto")
for (r, c), v in np.ndenumerate(dd.values):
    axs[0].text(c, r, f"{v:+.3f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 0.1 else "#222")
for (r, c), v in np.ndenumerate(ve.values):
    axs[1].text(c, r, f"{v:.0f}% ({vw.values[r, c]:.0f})", ha="center", va="center", fontsize=7,
                color="white" if abs(v - vw.values[r, c]) > 35 else "#222")
for a in axs:
    a.set_xticks(range(len(COLS))); a.set_xticklabels([f"{c}\n{f}" for c, f in COLS]); a.set_yticks(range(16))
    for k in (1.5, 3.5): a.axvline(k, color="white", lw=3)
axs[0].set_yticklabels(ylab); axs[1].set_yticklabels([])
axs[0].set_title("Dice emis − whole (mean over cases)")
axs[1].set_title("median |vol err| emis (whole); colour = emis − whole")
fig.colorbar(im0, ax=axs[0], shrink=0.6); fig.colorbar(im1, ax=axs[1], shrink=0.6, label="% points")
plt.tight_layout(); plt.show()
v = {k: summ[k][summ[k].label > 0].pivot(index="label", columns=["contrast", "field"], values="rel_vol_diff_pct_median")[COLS]
     for k in ("emis", "whole")}
print("signed median volume difference vs NextBrain (%), emis / whole:")
display(pd.concat(v, axis=1).rename(index=SHORT).round(0))
''')
ws("2")

md("""
## 3. Where does each NextBrain structure go? (confusion, emis − whole)

Row = NextBrain label, column = predicted label 0..18, row-normalized (%). Shown: emis − whole in percentage points
(green = emis puts more of the row there). Only the cells with |difference| ≥ 2 points are written.
""")

code(r'''
CONF = {k: {f: dict(np.load(RES[k] / f"confusion_{f}.npz")) for f in FIELDS} for k in RES}
norm = lambda M: 100 * M.astype(float) / M.sum(1, keepdims=True)
fig, axes = plt.subplots(2, 3, figsize=(17, 11.6))
for i, f in enumerate(FIELDS):
    for j, c in enumerate(CONTRASTS):
        a = axes[i, j]; D = norm(CONF["emis"][f][c]) - norm(CONF["whole"][f][c])
        a.imshow(D, cmap="PRGn", norm=TwoSlopeNorm(0, -15, 15), aspect="auto")
        for (r, k), v in np.ndenumerate(D):
            if abs(v) >= 2: a.text(k, r, f"{v:+.0f}", ha="center", va="center", fontsize=6.3)
        a.set_xticks(range(19)); a.set_xticklabels(range(19), fontsize=7); a.set_yticks(range(17))
        a.set_yticklabels(["0 bg"] + [f"{l} {SHORT[l]}" for l in range(1, 17)] if j == 0 else range(17), fontsize=7)
        a.axvline(16.5, color="#e0115f", lw=1)
        a.set_xlabel("predicted label"); a.set_title(f"{c} {f}: emis − whole (% points of the NextBrain row)")
plt.tight_layout(); plt.show()
''')
ws("3")

md("""
## 4. Midline structures and brainstem (where the gain is)

Representative subject (closest to the 3T medians of emis among `sub-P*`, as in `../../hemis_fold0/`): coronal and axial crops through the
thalamus / hypothalamus, and sagittal / coronal crops of the brainstem. FLAIR 3T `sub-P*` (thick-slice scans) is
the group where whole is lowest (`../../complete_ens5/`, section 1).
""")

code(r'''
p3 = pcm["emis"][pcm["emis"].field == "3T"]
REP = p3.pivot_table(index="subject", columns="contrast", values="dice").dropna()
med = p3.groupby("contrast").dice.median()
REP = (REP[CONTRASTS] - med[CONTRASTS]).abs().sum(axis=1)
REP = REP[REP.index.str.startswith("sub-P")].idxmin()
print("representative subject:", REP)
REP_CASES = {c: load_case(c, f"{REP}_ses-3T_{c}", raw=True) for c in CONTRASTS}
mc = cmp_case.groupby(["case"]).agg(whole=("dice_whole", "mean"), emis=("dice_emis", "mean"))
for c in CONTRASTS:
    d = REP_CASES[c]
    for name, labs, axes_ in (("thalamus / hypothalamus", [7, 8, 13, 14], (1, 2)), ("brainstem", [10, 11, 12], (0, 1))):
        msk = np.isin(d["gt"], labs); cen = centroid(msk)
        fig, axs = plt.subplots(2, 4, figsize=(13, 7))
        for row, axis in enumerate(axes_):
            show_row(axs[row], d, axis, cen[axis], box=crop_box(msk, axis, 15, d["zooms"]), title=(row == 0))
        fig.suptitle(f"{c} {d['case']} ({name}): whole {mc.whole[d['case']]:.3f} → emis {mc.emis[d['case']]:.3f}", y=1.0)
        label_legend(fig, [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18]); plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.show()
''')
ws("4")

md("""
## 5. Merge seam and the cases with the smallest gain

The two hemisphere predictions are pasted together at the midsagittal cut. Below: an axial slice of the
representative T1w case at full field of view (to see the seam), then for each contrast the 3T case where emis
gains least vs whole.
""")

code(r'''
d = REP_CASES["T1w"]; cen = centroid(np.isin(d["gt"], [7, 8, 13, 14]))
fig, axs = plt.subplots(1, 4, figsize=(13, 3.8)); show_row(axs, d, 2, cen[2]); plt.tight_layout(); plt.show()
md_ = (mc.emis - mc.whole).rename("diff").reset_index()
md_["contrast"] = md_.case.str.split("_").str[-1]; md_["field"] = md_.case.str.split("_ses-").str[1].str[:2]
for c in CONTRASTS:
    z = md_[(md_.contrast == c) & (md_.field == "3T")].nsmallest(1, "diff").iloc[0]
    four_views(load_case(c, z.case), suptitle=f"{c} {z.case}: smallest gain ({z['diff']:+.3f}; whole "
               f"{mc.whole[z.case]:.3f} → emis {mc.emis[z.case]:.3f})")
''')
ws("5")

md("""
## 6. Enlarged ventricles on T2w

Caudate + accumbens median volume (mL): NextBrain, whole, emis; then the worst T2w case of whole (`sub-R0411` 3T),
all labels and ventricles / CSF only.
""")

code(r'''
key = ["contrast", "field", "case"]
q = per_case["emis"][per_case["emis"].label == 5][key + ["vol_gt_ml", "vol_pred_ml"]].rename(
    columns={"vol_gt_ml": "nextbrain_ml", "vol_pred_ml": "emis_ml"})
o = per_case["whole"]; o = o[o.label == 5][key + ["vol_pred_ml"]].rename(columns={"vol_pred_ml": "whole_ml"})
q = q.merge(o, on=key)
display(q.groupby(["contrast", "field"])[["nextbrain_ml", "whole_ml", "emis_ml"]].median().round(1).loc[CONTRASTS])
d = load_case("T2w", "sub-R0411_ses-3T_T2w")
four_views(d, suptitle=f"T2w sub-R0411 3T: whole {mc.whole[d['case']]:.3f} → emis {mc.emis[d['case']]:.3f}")
four_views(d, axes=(1,), vc=True)
''')
ws("6")

md("""
## 7. Ventricles and CSF against NextBrain tissue

`per-case_csf.csv` of both evaluations: predicted ventricle / CSF volume and the share of it on NextBrain tissue
(labels 1–16); then the representative subject, ventricles (red) / CSF (blue) only.
""")

code(r'''
rows = {}
for name, c2 in csf.items():
    c2 = c2.copy()
    for n in ("vent", "csf"):
        c2[f"{n}_on_tissue_pct"] = 100 * c2[f"{n}_on_nb_tissue_ml"] / c2[f"{n}_pred_ml"]
    rows[name] = c2.groupby(["contrast", "field"])[["vent_pred_ml", "vent_on_tissue_pct", "csf_pred_ml", "csf_on_tissue_pct"]].median()
print("median over cases:"); display(pd.concat(rows, axis=1).round(1).loc[CONTRASTS])
k = ["contrast", "field", "case"]
j = csf["emis"].merge(csf["whole"], on=k, suffixes=("_emis", "_whole"))
j["csf_ratio"] = j.csf_pred_ml_emis / j.csf_pred_ml_whole; j["vent_ratio"] = j.vent_pred_ml_emis / j.vent_pred_ml_whole
print("emis / whole volume ratio, median over cases:")
display(j.groupby(["contrast", "field"])[["vent_ratio", "csf_ratio"]].median().round(3).loc[CONTRASTS])
for c in CONTRASTS:
    four_views(REP_CASES[c], vc=True, suptitle=f"{c} {REP_CASES[c]['case']}: ventricles / CSF")
''')
ws("7")

md("""
## 8. Representative subject, all labels (3T)
""")

code(r'''
for c in CONTRASTS:
    four_views(REP_CASES[c], axes=(2, 1, 0))
''')
ws("8")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)",
                                                                "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

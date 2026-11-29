"""Write results_visual.ipynb (next to this file): visual check of results_summary.md for nxb18 predicted
per hemisphere (predictions_emis/fold_0/complete_images, "emis").

Adapted from ../../../evaluation/mrixfields/nextbrain_nxb18/make_results_visual.py: rows are
image | NextBrain | nxb18 whole image (5 folds) | nxb18 emis (fold 0), plus ventricles / CSF vs SuperSynth.
Needs: results/ of evaluate.py and compare.py (--ref nxb18 and --ref nxb16), ../supersynth_ventricles_csf/results/,
and the results of the whole-image evaluation (../../../evaluation/mrixfields/, read-only).

    python make_results_visual.py
    jupyter nbconvert --to notebook --execute --inplace results_visual.ipynb   (env nxb, from this folder)
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "results_visual.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# nxb18 per hemisphere (emis) vs whole image on MRIxFields 3T and 7T: visual check of `results_summary.md`

**emis** = nxb18 **fold 0 only**, run on each hemisphere image separately (`images_emis/`: SuperSynth-based
midsagittal cut, non-brain tissue removed, brainstem / ventricles / CSF kept on both sides) and merged
(`merge_emis.py`: non-zero label wins, left wins on overlap). **whole** = nxb18 on the whole image, 5-fold
ensemble (`../../../evaluation/`). Each section shows numbers (`results/*.csv`) then real images:
**image | NextBrain (mapped to nxb16) | nxb18 whole | nxb18 emis**.

- NextBrain references: the mapped copies of the nxb16 evaluation (`gt_nxb16_cache/`, read-only); original
  NextBrain labels from `data_shared/test/mrixfields/segmentations/nextbrain/` to name structures.
- NextBrain has no ventricle / CSF labels (both are 0), so ventricles and CSF are compared with **SuperSynth**
  (`segmentations/supersynth/`, ventricles = {4, 5, 14, 15, 43, 44}, CSF = 24).
- Whole-image nxb18 predictions / results: `models/nxb18/predictions/mrixfields/`, `models/nxb18/evaluation/` (read-only).
- Two things change at once (hemisphere input **and** 1 fold instead of 5; the hemisphere images are also
  skull-stripped), so the gain cannot be attributed to the split alone.
- Kernel: conda env `nxb`.
""")

code(r'''
import os
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.patches import Patch
from IPython.display import display

HERE = Path.cwd()                                   # .../models/nxb18/evaluation_emis/mrixfields/nextbrain_nxb18
TRAIN = HERE.parents[4]                             # fixed_tree_training_csf
NXB16_TRAIN = TRAIN.parent / "fixed_tree_training"
RES = Path(os.environ.get("NXB18_RES", HERE / "results"))
SS_RES = Path(os.environ.get("NXB18_SS_RES", HERE.parent / "supersynth_ventricles_csf" / "results"))
PRED = TRAIN / "models/nxb18/predictions_emis/fold_0/complete_images"     # emis
PRED16 = TRAIN / "models/nxb18/predictions/mrixfields"                    # whole (kept the old variable name)
WHOLE_RES = TRAIN / "models/nxb18/evaluation/mrixfields/nextbrain_nxb18/results"
WHOLE_SS_RES = TRAIN / "models/nxb18/evaluation/mrixfields/supersynth_ventricles_csf/results"
CACHE = NXB16_TRAIN / "models/nxb16/evaluation/mrixfields/nextbrain_nxb16/gt_nxb16_cache"
IMG = TRAIN / "data_shared/test/mrixfields/images"
NBRAW = TRAIN / "data_shared/test/mrixfields/segmentations/nextbrain"
SSDIR = TRAIN / "data_shared/test/mrixfields/segmentations/supersynth"
NB_LUT = TRAIN.parents[1] / "libraries/nextbrain-utils/nextbrain_utils/lut/NextBrainLUT.txt"
SS_VENT, SS_CSF = [4, 5, 14, 15, 43, 44], [24]
FIELDS, CONTRASTS = ["3T", "7T"], ["T1w", "FLAIR", "T2w"]
CCOL = {"T1w": "#2a78d6", "FLAIR": "#eb6834", "T2w": "#1baf7a"}
NETCOL = {"whole": "#8a8a8a", "emis": "#6a3d9a"}

per_case = pd.read_csv(RES / "per_case.csv")
pcm = pd.read_csv(RES / "per_case_mean.csv").assign(group=lambda x: x.subject.str[4])
summ = pd.read_csv(RES / "summary_contrast_field.csv")
cmp_case = pd.read_csv(RES / "compare_nxb18_per_case.csv").rename(columns=lambda c: c.replace("nxb18", "whole"))
cmp = pd.read_csv(RES / "compare_nxb18_contrast_field.csv").rename(columns=lambda c: c.replace("nxb18", "whole"))
cmp16 = pd.read_csv(RES / "compare_nxb16_contrast_field.csv")
csf = pd.read_csv(RES / "per_case_csf.csv")
ss_case = pd.read_csv(SS_RES / "per_case.csv")
ss_summ = pd.read_csv(SS_RES / "summary_contrast_field.csv")
SHORT = {1: "WM", 2: "GM", 3: "Cb WM", 4: "Cb GM", 5: "Caudate+Acc", 6: "Putamen", 7: "Thal white",
         8: "Thal gray", 9: "Pallidum", 10: "SN/STN/RN", 11: "BS gray nuc", 12: "BS white nuc",
         13: "Hypoth gray", 14: "Hypoth white", 15: "Cb other", 16: "Hippo WM", 17: "Ventricles", 18: "CSF"}
NB_NAMES = {}
for line in NB_LUT.read_text().splitlines():
    p = line.split()
    if len(p) >= 2 and p[0].isdigit():
        NB_NAMES[int(p[0])] = p[1]
# 19-label colormap (0 transparent); 17 ventricles = firebrick, 18 CSF = navy
LAB_COLORS = ["#000000", "#f5f5f5", "#c0603a", "#dcf8a4", "#e6a33c", "#7abadc", "#ec0db0", "#00a050",
              "#00d8ff", "#0c30ff", "#ffd700", "#a020f0", "#ffb6c1", "#ff4500", "#7fff00", "#556b2f", "#40e0d0",
              "#b22222", "#000080"]
LAB_CMAP = ListedColormap(LAB_COLORS); LAB_NORM = BoundaryNorm(np.arange(-0.5, 19.5), 19)
VC_CMAP = ListedColormap(["#ff3b30", "#1e90ff"])     # 1 ventricles, 2 CSF
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "font.size": 9})
display(pcm.groupby(["field", "contrast"]).size().unstack().rename_axis(None, axis=1))
''')

code(r'''
# ---------- loading and plotting helpers ----------
canon = nib.as_closest_canonical                    # RAS: x=L->R, y=P->A, z=I->S
def _load(p, dtype=np.uint8):
    return np.asanyarray(canon(nib.load(p)).dataobj).astype(dtype)

def load_case(contrast, case, raw=False):
    """image, NextBrain->nxb16 (gt), nxb18 whole (p16), nxb18 emis (p18), SuperSynth classes (ss: 1 vent, 2 CSF)"""
    f = case.split("_ses-")[1].split("_")[0]
    im = canon(nib.load(IMG / contrast / f / f"{case}_0000.nii.gz"))
    d = dict(contrast=contrast, case=case, field=f, zooms=im.header.get_zooms()[:3],
             img=np.asanyarray(im.dataobj).astype(np.float32),
             gt=_load(CACHE / contrast / f / f"{case}.nii.gz"),
             p16=_load(PRED16 / contrast / f / f"{case}.nii.gz"),
             p18=_load(PRED / contrast / f / f"{case}.nii.gz"))
    ss = _load(SSDIR / contrast / f / f"{case}_0000.nii.gz", np.int32)
    d["ss"] = np.where(np.isin(ss, SS_VENT), 1, np.where(np.isin(ss, SS_CSF), 2, 0)).astype(np.uint8)
    d["ss_brain"] = ss > 0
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

def _bg(axs, im, d):
    for a in axs:
        a.imshow(im, cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none"); a.set_xticks([]); a.set_yticks([])

def show_row(axs, d, axis, idx, box=None, title=True):
    """image | NextBrain | whole | emis (all labels)"""
    sl = (slice(box[0], box[1]), slice(box[2], box[3])) if box else (slice(None),) * 2
    im, gt, p16, p18 = (take(d[k], axis, idx)[sl] for k in ("img", "gt", "p16", "p18"))
    _bg(axs, im, d)
    for a, s in ((axs[1], gt), (axs[2], p16), (axs[3], p18)):
        a.imshow(np.ma.masked_equal(s, 0), cmap=LAB_CMAP, norm=LAB_NORM, alpha=0.55, interpolation="none")
    if title:
        for a, t in zip(axs, (f"{d['contrast']}  {d['case']}", "NextBrain → nxb16", "nxb18 whole (5 folds)", "nxb18 emis (fold 0)")):
            a.set_title(t, fontsize=8)

def show_vc(axs, d, axis, idx, box=None, title=True):
    """image | SuperSynth vent/CSF | whole vent/CSF | emis vent/CSF"""
    sl = (slice(box[0], box[1]), slice(box[2], box[3])) if box else (slice(None),) * 2
    im, ss, p16, p18 = (take(d[k], axis, idx)[sl] for k in ("img", "ss", "p16", "p18"))
    vc = lambda p: np.where(p == 17, 1, np.where(p == 18, 2, 0))
    _bg(axs, im, d)
    for a, s in ((axs[1], ss), (axs[2], vc(p16)), (axs[3], vc(p18))):
        a.imshow(np.ma.masked_equal(s, 0), cmap=VC_CMAP, vmin=1, vmax=2, alpha=0.6, interpolation="none")
    if title:
        for a, t in zip(axs, (f"{d['contrast']}  {d['case']}", "SuperSynth  red vent / blue CSF",
                              "whole  red vent / blue CSF", "emis  red vent / blue CSF")):
            a.set_title(t, fontsize=8)

def label_legend(fig, labels, **kw):
    fig.legend(handles=[Patch(color=LAB_COLORS[l], label=f"{l} {SHORT[l]}") for l in labels],
               loc="lower center", ncol=min(len(labels), 10), frameon=False, fontsize=8, **kw)

def raw_breakdown(d, mask, top=8):
    v = d["raw"][mask]; ids, n = np.unique(v, return_counts=True); o = np.argsort(-n)[:top]
    return pd.DataFrame({"nextbrain_label": ids[o], "name": [NB_NAMES.get(int(i), "?") for i in ids[o]],
                         "mL": (n[o] * d["ml"]).round(2), "share_%": (100 * n[o] / max(n.sum(), 1)).round(1)})

def four_views(d, axes=(2, 1), fn=show_row, suptitle=None, legend=True):
    cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(len(axes), 4, figsize=(13, 3.4 * len(axes)), squeeze=False)
    for row, axis in enumerate(axes):
        fn(axs[row], d, axis, cen[axis], box=crop_box(d["gt"] > 0, axis, 5, d["zooms"]), title=(row == 0))
    if suptitle: fig.suptitle(suptitle, y=1.0)
    if legend and fn is show_row:
        label_legend(fig, range(1, 19)); plt.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        plt.tight_layout()
    plt.show()
''')

# What-we-see texts (filled after looking at the executed notebook); WS[k] is shown after section k
WS = {k: "**What we see.** (to be filled)" for k in ("1", "2", "3", "4", "5", "6", "7", "8")}
WS_FILE = Path(__file__).resolve().parent / "what_we_see.md"
if WS_FILE.exists():                                  # sections "## <k>" of what_we_see.md
    for block in WS_FILE.read_text().split("\n## ")[1:]:
        k, txt = block.split("\n", 1)
        WS[k.strip()] = "**What we see.**\n" + txt.strip()

md("""
## 1. Overall: emis vs whole image, mean Dice of the 16 structures against NextBrain

One dot per case (x = whole, y = emis; above the diagonal = emis better). Tables: paired difference vs whole
(`results/compare_nxb18_contrast_field.csv`) and vs nxb16 (`results/compare_nxb16_contrast_field.csv`), and split by
subject group (P / R).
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
t = cmp[cmp.label == 0][["contrast", "field", "n_cases", "dice_whole", "dice_emis", "dice_diff_mean",
                         "pct_cases_improved", "wilcoxon_p"]].merge(
    cmp16[cmp16.label == 0][["contrast", "field", "dice_nxb16", "dice_diff_mean", "pct_cases_improved"]]
    .rename(columns={"dice_diff_mean": "diff_vs_nxb16", "pct_cases_improved": "pct_improved_vs_nxb16"}),
    on=["contrast", "field"])
display(t.round(4))
grp = pd.read_csv(RES / "compare_nxb18_contrast_field_group.csv")
display(grp[grp.label == 0][["contrast", "field", "group", "n_cases", "dice_nxb18", "dice_emis", "dice_diff_mean",
                             "pct_cases_improved"]].rename(columns={"dice_nxb18": "dice_whole"}).round(3))
''')
md(WS["1"])

md("""
## 2. Per-structure change (emis − whole) and volume error

Left: mean paired Dice difference per structure (green = emis better). Right: emis median |relative volume
difference| vs NextBrain, with whole's in parentheses.
""")

code(r'''
COLS = [(c, f) for c in CONTRASTS for f in FIELDS]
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
v18 = summ[summ.label > 0].pivot(index="label", columns=["contrast", "field"], values="rel_vol_diff_pct_median")[COLS]
vw18 = pd.read_csv(WHOLE_RES / "summary_contrast_field.csv")
vw18 = vw18[vw18.label > 0].pivot(index="label", columns=["contrast", "field"], values="rel_vol_diff_pct_median")[COLS]
print("signed median volume difference vs NextBrain (%), emis / whole:")
display(pd.concat({"emis": v18, "whole": vw18}, axis=1).rename(index=SHORT).round(0))
''')
md(WS["2"])

md("""
## 3. Where does each NextBrain structure go? (confusion, emis − whole)

Row = NextBrain label, column = predicted label 0..18, row-normalized (%). Shown: emis − whole in percentage points
(green = emis puts more of the row there). Only the cells with |difference| ≥ 2 points are written.
""")

code(r'''
CONF = {f: dict(np.load(RES / f"confusion_{f}.npz")) for f in FIELDS if (RES / f"confusion_{f}.npz").exists()}
CONFW = {f: dict(np.load(WHOLE_RES / f"confusion_{f}.npz")) for f in FIELDS}
fig, axes = plt.subplots(len(CONF), 3, figsize=(17, 5.8 * len(CONF)), squeeze=False)
for i, f in enumerate(CONF):
    for j, c in enumerate(CONTRASTS):
        a = axes[i, j]
        norm = lambda M: 100 * M.astype(float) / M.sum(1, keepdims=True)
        D = norm(CONF[f][c]) - norm(CONFW[f][c])
        a.imshow(D, cmap="PRGn", norm=TwoSlopeNorm(0, -15, 15), aspect="auto")
        for (r, k), v in np.ndenumerate(D):
            if abs(v) >= 2: a.text(k, r, f"{v:+.0f}", ha="center", va="center", fontsize=6.3)
        a.set_xticks(range(19)); a.set_xticklabels(range(19), fontsize=7); a.set_yticks(range(17))
        a.set_yticklabels(["0 bg"] + [f"{l} {SHORT[l]}" for l in range(1, 17)] if j == 0 else range(17), fontsize=7)
        a.axvline(16.5, color="#e0115f", lw=1)
        a.set_xlabel("predicted label"); a.set_title(f"{c} {f}: emis − whole (% points of the NextBrain row)")
plt.tight_layout(); plt.show()
''')
md(WS["3"])

md("""
## 4. Midline structures and brainstem (where the gain is)

Representative subject (closest to the 3T medians among `sub-P*`, as in the whole-image notebook): coronal and axial
crops through the thalamus / hypothalamus, and sagittal / coronal crops of the brainstem. FLAIR 3T `sub-P*` was the
group where whole nxb18 was worse than nxb16 in every case.
""")

code(r'''
REP = pcm[(pcm.field == "3T")].pivot_table(index="subject", columns="contrast", values="dice").dropna()
med = pcm[pcm.field == "3T"].groupby("contrast").dice.median()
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
md(WS["4"])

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
md(WS["5"])

md("""
## 6. T2w ventricle filling: still fixed?

Caudate + accumbens median volume (mL): NextBrain, nxb16, whole, emis; then the worst nxb16 T2w case.
""")

code(r'''
key = ["contrast", "field", "case"]
q = per_case[per_case.label == 5][key + ["vol_gt_ml", "vol_pred_ml"]].rename(columns={"vol_gt_ml": "nextbrain_ml", "vol_pred_ml": "emis_ml"})
for name, path in (("nxb16", NXB16_TRAIN / "models/nxb16/evaluation/mrixfields/nextbrain_nxb16/results/per_case.csv"),
                   ("whole", WHOLE_RES / "per_case.csv")):
    o = pd.read_csv(path); o = o[o.label == 5][key + ["vol_pred_ml"]].rename(columns={"vol_pred_ml": f"{name}_ml"})
    q = q.merge(o, on=key)
display(q.groupby(["contrast", "field"])[["nextbrain_ml", "nxb16_ml", "whole_ml", "emis_ml"]].median().round(1).loc[CONTRASTS])
d = load_case("T2w", "sub-R0411_ses-3T_T2w")
four_views(d, suptitle=f"T2w sub-R0411 3T: whole {mc.whole[d['case']]:.3f} → emis {mc.emis[d['case']]:.3f}")
four_views(d, axes=(1,), fn=show_vc)
''')
md(WS["6"])

md("""
## 7. Ventricles and CSF: against SuperSynth and against NextBrain tissue

`../supersynth_ventricles_csf/results/` (emis) next to the whole-image results; and `results/per_case_csf.csv`
(how much of the predicted ventricles / CSF lies on NextBrain tissue).
""")

code(r'''
ws = pd.read_csv(WHOLE_SS_RES / "summary_contrast_field.csv")
k = ["contrast", "field", "structure"]
t = ss_summ[ss_summ.label > 0][k + ["dice_mean", "rel_vol_diff_pct_median", "vol_pearson_r"]].merge(
    ws[ws.label > 0][k + ["dice_mean", "rel_vol_diff_pct_median", "vol_pearson_r"]], on=k, suffixes=("_emis", "_whole"))
display(t.round(3))
cw = pd.read_csv(WHOLE_RES / "per_case_csf.csv")
rows = {}
for name, c2 in (("emis", csf), ("whole", cw)):
    c2 = c2.copy()
    for n in ("vent", "csf"):
        c2[f"{n}_on_tissue_pct"] = 100 * c2[f"{n}_on_nb_tissue_ml"] / c2[f"{n}_pred_ml"]
    rows[name] = c2.groupby(["contrast", "field"])[["vent_pred_ml", "vent_on_tissue_pct", "csf_pred_ml", "csf_on_tissue_pct"]].median()
print("median over cases:"); display(pd.concat(rows, axis=1).round(1).loc[CONTRASTS])
v = ss_case[ss_case.label == 1]
for c in CONTRASTS:
    z = v[(v.contrast == c) & (v.field == "3T")].sort_values("dice")
    case = z.case.iloc[len(z) // 2]
    four_views(load_case(c, case), axes=(2, 1), fn=show_vc, suptitle=f"{c} {case}: median emis ventricle Dice {z.set_index('case').dice[case]:.3f}")
''')
md(WS["7"])

md("""
## 8. Representative subject, all labels (3T)
""")

code(r'''
for c in CONTRASTS:
    four_views(REP_CASES[c], axes=(2, 1, 0))
''')
md(WS["8"])

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)",
                                                                "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

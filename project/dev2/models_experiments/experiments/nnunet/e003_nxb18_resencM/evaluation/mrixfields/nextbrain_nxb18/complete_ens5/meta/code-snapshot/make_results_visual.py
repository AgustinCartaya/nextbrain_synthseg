"""Write results_visual.ipynb (next to this file): visual check of results_summary.md for nxb18.

Same style as fixed_tree_training/models/nxb16/evaluation/mrixfields/nextbrain_nxb16/make_results_visual.py
(image | NextBrain | nxb16 | nxb18), plus the ventricles / CSF against SuperSynth.
Needs: results/ of evaluate.py and compare_nxb16.py, ../supersynth_ventricles_csf/results/.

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
# nxb18 vs NextBrain (and nxb16, SuperSynth) on MRIxFields 3T and 7T: visual check of `results_summary.md`

nxb18 = the 16 nxb16 structures + **ventricles (17)** + **CSF (18)**. Each section shows one finding of
`results_summary.md`, first as numbers (from `results/*.csv`), then on real images:
**image | NextBrain (mapped to nxb16) | nxb16 prediction | nxb18 prediction**.

- NextBrain references: the mapped copies of the nxb16 evaluation (`gt_nxb16_cache/`, read-only); original
  NextBrain labels from `data_shared/test/mrixfields/segmentations/nextbrain/` to name structures.
- NextBrain has no ventricle / CSF labels (both are 0), so ventricles and CSF are compared with **SuperSynth**
  (`segmentations/supersynth/`, ventricles = {4, 5, 14, 15, 43, 44}, CSF = 24).
- nxb16 predictions: `fixed_tree_training/models/nxb16/predictions/mrixfields/` (read-only).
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

HERE = Path.cwd()                                   # .../models/nxb18/evaluation/mrixfields/nextbrain_nxb18
TRAIN = HERE.parents[4]                             # fixed_tree_training_csf
NXB16_TRAIN = TRAIN.parent / "fixed_tree_training"
RES = Path(os.environ.get("NXB18_RES", HERE / "results"))
SS_RES = Path(os.environ.get("NXB18_SS_RES", HERE.parent / "supersynth_ventricles_csf" / "results"))
PRED = Path(os.environ.get("NXB18_PRED", TRAIN / "models/nxb18/predictions/mrixfields"))
PRED16 = NXB16_TRAIN / "models/nxb16/predictions/mrixfields"
CACHE = NXB16_TRAIN / "models/nxb16/evaluation/mrixfields/nextbrain_nxb16/gt_nxb16_cache"
IMG = TRAIN / "data_shared/test/mrixfields/images"
NBRAW = TRAIN / "data_shared/test/mrixfields/segmentations/nextbrain"
SSDIR = TRAIN / "data_shared/test/mrixfields/segmentations/supersynth"
NB_LUT = TRAIN.parents[1] / "libraries/nextbrain-utils/nextbrain_utils/lut/NextBrainLUT.txt"
SS_VENT, SS_CSF = [4, 5, 14, 15, 43, 44], [24]
FIELDS, CONTRASTS = ["3T", "7T"], ["T1w", "FLAIR", "T2w"]
CCOL = {"T1w": "#2a78d6", "FLAIR": "#eb6834", "T2w": "#1baf7a"}
NETCOL = {"nxb16": "#8a8a8a", "nxb18": "#6a3d9a"}

per_case = pd.read_csv(RES / "per_case.csv")
pcm = pd.read_csv(RES / "per_case_mean.csv").assign(group=lambda x: x.subject.str[4])
summ = pd.read_csv(RES / "summary_contrast_field.csv")
cmp_case = pd.read_csv(RES / "compare_nxb16_per_case.csv")
cmp = pd.read_csv(RES / "compare_nxb16_contrast_field.csv")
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
    """image, NextBrain->nxb16 (gt), nxb16 (p16), nxb18 (p18), SuperSynth classes (ss: 1 vent, 2 CSF)"""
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
    """image | NextBrain | nxb16 | nxb18 (all labels)"""
    sl = (slice(box[0], box[1]), slice(box[2], box[3])) if box else (slice(None),) * 2
    im, gt, p16, p18 = (take(d[k], axis, idx)[sl] for k in ("img", "gt", "p16", "p18"))
    _bg(axs, im, d)
    for a, s in ((axs[1], gt), (axs[2], p16), (axs[3], p18)):
        a.imshow(np.ma.masked_equal(s, 0), cmap=LAB_CMAP, norm=LAB_NORM, alpha=0.55, interpolation="none")
    if title:
        for a, t in zip(axs, (f"{d['contrast']}  {d['case']}", "NextBrain → nxb16", "nxb16", "nxb18")):
            a.set_title(t, fontsize=8)

def show_vc(axs, d, axis, idx, box=None, title=True):
    """image | SuperSynth vent/CSF | nxb18 vent/CSF | nxb18 vent/CSF on NextBrain tissue"""
    sl = (slice(box[0], box[1]), slice(box[2], box[3])) if box else (slice(None),) * 2
    im, ss, p18, gt = (take(d[k], axis, idx)[sl] for k in ("img", "ss", "p18", "gt"))
    pv = np.where(p18 == 17, 1, np.where(p18 == 18, 2, 0))
    _bg(axs, im, d)
    for a, s in ((axs[1], ss), (axs[2], pv), (axs[3], np.where(gt > 0, pv, 0))):
        a.imshow(np.ma.masked_equal(s, 0), cmap=VC_CMAP, vmin=1, vmax=2, alpha=0.6, interpolation="none")
    if title:
        for a, t in zip(axs, (f"{d['contrast']}  {d['case']}", "SuperSynth  red vent / blue CSF",
                              "nxb18  red vent / blue CSF", "nxb18 vent/CSF on NextBrain tissue")):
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

md("""
## 1. Overall: nxb18 vs nxb16, mean Dice of the 16 shared structures against NextBrain

One dot per case (x = nxb16, y = nxb18; above the diagonal = nxb18 better). Table: paired difference,
% of cases improved, Wilcoxon p (`results/compare_nxb16_contrast_field.csv`).
""")

code(r'''
m = cmp_case.groupby(["contrast", "field", "case", "group"], as_index=False)[["dice_nxb16", "dice_nxb18"]].mean()
fig, axs = plt.subplots(2, 3, figsize=(13, 8.4), sharex=True, sharey=True)
for i, f in enumerate(FIELDS):
    for j, c in enumerate(CONTRASTS):
        a = axs[i, j]; q = m[(m.contrast == c) & (m.field == f)]
        for g, mk in (("R", "o"), ("P", "D")):
            t = q[q.group == g]
            a.scatter(t.dice_nxb16, t.dice_nxb18, s=12 if g == "R" else 22, marker=mk, color=CCOL[c],
                      alpha=0.55 if g == "R" else 0.95, edgecolor="white", lw=0.5, label=f"sub-{g}*")
        a.plot([0, 1], [0, 1], color="#999", lw=0.8); a.set_xlim(0.1, 0.75); a.set_ylim(0.1, 0.75)
        dd = q.dice_nxb18 - q.dice_nxb16
        a.set_title(f"{c} {f}: {q.dice_nxb16.mean():.3f} → {q.dice_nxb18.mean():.3f} ({dd.mean():+.3f}, "
                    f"{(dd > 0).mean() * 100:.0f}% up)", fontsize=8.5)
        a.grid(color="#eee", lw=0.6)
        if i == 1: a.set_xlabel("nxb16 Dice (mean of 16)")
        if j == 0: a.set_ylabel("nxb18 Dice (mean of 16)")
axs[0, 0].legend(frameon=False, fontsize=8); plt.tight_layout(); plt.show()
t = cmp[cmp.label == 0][["contrast", "field", "n_cases", "dice_nxb16", "dice_nxb18", "dice_diff_mean",
                         "dice_diff_std", "pct_cases_improved", "wilcoxon_p"]]
display(t.round(4))
''')

md("""
**What we see.** **T2w is fixed**: +0.097 (3T) and +0.082 (7T), **every one of the 263 T2w cases improves**, and the T2w
cloud moves from 0.15–0.64 to 0.34–0.69. T1w improves slightly (+0.013 at 3T, 91 % of cases), FLAIR 7T and
T1w 7T by < 0.01, and FLAIR 3T is unchanged on average (−0.004, p = 0.13). FLAIR 3T is the only condition
where nxb18 is not better: the 20 `sub-P*` FLAIR 3T scans all get worse (−0.038, section 5b) while the
`sub-R*` are unchanged.
""")

md("""
## 2. Per-structure change (nxb18 − nxb16) and nxb18 volume bias

Left: mean paired Dice difference per structure (green = nxb18 better). Right: nxb18 median relative volume
difference vs NextBrain (red = larger), next to nxb16's (in parentheses).
""")

code(r'''
COLS = [(c, f) for c in CONTRASTS for f in FIELDS]
s = cmp[cmp.label > 0]
dd = s.pivot(index="label", columns=["contrast", "field"], values="dice_diff_mean")[COLS]
v18 = summ[summ.label > 0].pivot(index="label", columns=["contrast", "field"], values="rel_vol_diff_pct_median")[COLS]
s16 = pd.read_csv(NXB16_TRAIN / "models/nxb16/evaluation/mrixfields/nextbrain_nxb16/results/summary_contrast_field.csv")
v16 = s16[s16.label > 0].pivot(index="label", columns=["contrast", "field"], values="rel_vol_diff_pct_median")[COLS]
ylab = [f"{l} {SHORT[l]}" for l in dd.index]
fig, axs = plt.subplots(1, 2, figsize=(15, 6.4))
im0 = axs[0].imshow(dd.values, cmap="PRGn", norm=TwoSlopeNorm(0, -0.15, 0.15), aspect="auto")
im1 = axs[1].imshow(v18.values.clip(-100, 100), cmap="RdBu_r", norm=TwoSlopeNorm(0, -100, 100), aspect="auto")
for (r, c), v in np.ndenumerate(dd.values):
    axs[0].text(c, r, f"{v:+.3f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 0.1 else "#222")
for (r, c), v in np.ndenumerate(v18.values):
    axs[1].text(c, r, f"{v:+.0f}% ({v16.values[r, c]:+.0f})", ha="center", va="center", fontsize=7,
                color="white" if abs(v) > 60 else "#222")
for a in axs:
    a.set_xticks(range(len(COLS))); a.set_xticklabels([f"{c}\n{f}" for c, f in COLS]); a.set_yticks(range(16))
    for k in (1.5, 3.5): a.axvline(k, color="white", lw=3)
axs[0].set_yticklabels(ylab); axs[1].set_yticklabels([])
axs[0].set_title("Dice nxb18 − nxb16 (mean over cases)"); axs[1].set_title("nxb18 median volume diff vs NextBrain (nxb16)")
fig.colorbar(im0, ax=axs[0], shrink=0.6); fig.colorbar(im1, ax=axs[1], shrink=0.6, label="%")
plt.tight_layout(); plt.show()
''')

md("""
**What we see.**
- **T2w:** the large gains are the structures that touch the ventricles: caudate +0.41/+0.42 (3T/7T), gray
  thalamus +0.17, WM +0.19/+0.07, GM +0.11/+0.09, both hypothalamus parts +0.14–0.19, white thalamus +0.06–0.10.
  The T2w caudate volume error drops from +125 % / +97 % (nxb16) to −1 % / +10 %, and GM from +54 % to +10 %.
- **T1w / FLAIR:** GM gains +0.01–0.04 (nxb16's rim of extra cortex is now CSF: T1w GM volume +12 % instead of
  +24 %), caudate +0.03–0.09.
- **Losses** are small and in the brainstem: gray brainstem nuclei −0.03 to −0.04 on T1w/FLAIR, SN/STN/RN −0.07
  on FLAIR 3T, hippocampal WM −0.01 to −0.04. The brainstem / pons definition problem of nxb16 is unchanged.
""")

md("""
## 3. Where does each NextBrain structure go in nxb18? (confusion, all cases)

Row = NextBrain label (0 = background, which includes NextBrain's unlabeled ventricles and sulcal CSF),
column = nxb18 label 0..18, each row normalized to 100 %. Columns 17 (ventricles) and 18 (CSF) show how much
NextBrain *tissue* nxb18 calls ventricle or CSF.
""")

code(r'''
CONF = {f: dict(np.load(RES / f"confusion_{f}.npz")) for f in FIELDS if (RES / f"confusion_{f}.npz").exists()}
fig, axes = plt.subplots(len(CONF), 3, figsize=(17, 5.8 * len(CONF)), squeeze=False)
for i, f in enumerate(CONF):
    for j, c in enumerate(CONTRASTS):
        a = axes[i, j]
        if c not in CONF[f]: a.axis("off"); continue
        M = CONF[f][c].astype(float); M = 100 * M / M.sum(1, keepdims=True)
        a.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (r, k), v in np.ndenumerate(M):
            if v >= 3: a.text(k, r, f"{v:.0f}", ha="center", va="center", fontsize=6.3, color="white" if v > 55 else "#222")
        a.set_xticks(range(19)); a.set_xticklabels(range(19), fontsize=7); a.set_yticks(range(17))
        a.set_yticklabels(["0 bg"] + [f"{l} {SHORT[l]}" for l in range(1, 17)] if j == 0 else range(17), fontsize=7)
        a.axvline(16.5, color="#e0115f", lw=1)
        a.set_xlabel("nxb18 label"); a.set_title(f"{c} {f}: NextBrain row → nxb18 column (% of row)")
plt.tight_layout(); plt.show()
''')

md("""
**What we see.** The matrices look like nxb16's for the 16 structures. Row 0 now ends mostly in columns 17/18: NextBrain
"background" inside the head is where nxb18 puts CSF and ventricles. In the tissue rows, columns 17–18 take
only a few %: CSF eats into GM (cortical surface) and cerebellum GM, ventricles into WM (periventricular).
""")

md("""
## 4. Does nxb18 fix the T2w ventricle filling of nxb16?

nxb16 painted the lateral ventricles with tissue labels on T2w (caudate +125 %, worst cases `sub-R0411`,
`sub-R0345`, `sub-R0370`). Below: caudate volume error and **tissue predicted on NextBrain background**
(NextBrain label 0 inside the brain = ventricles and sulci) for both nets, then the worst nxb16 T2w cases.
""")

code(r'''
q =per_case[per_case.label == 5][["contrast", "field", "case", "vol_gt_ml", "vol_pred_ml"]]
p16 = pd.read_csv(NXB16_TRAIN / "models/nxb16/evaluation/mrixfields/nextbrain_nxb16/results/per_case.csv")
p16 = p16[p16.label == 5][["contrast", "field", "case", "vol_pred_ml"]].rename(columns={"vol_pred_ml": "nxb16_ml"})
q = q.merge(p16, on=["contrast", "field", "case"]).rename(columns={"vol_pred_ml": "nxb18_ml", "vol_gt_ml": "nextbrain_ml"})
t = q.groupby(["contrast", "field"])[["nextbrain_ml", "nxb16_ml", "nxb18_ml"]].median().round(1)
print("caudate + accumbens, median volume (mL):"); display(t.loc[CONTRASTS])
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, f in zip(axs, FIELDS):
    for i, c in enumerate(CONTRASTS):
        z = q[(q.contrast == c) & (q.field == f)]
        for k, (net, col) in enumerate((("nxb16", NETCOL["nxb16"]), ("nxb18", NETCOL["nxb18"]))):
            r = 100 * (z[f"{net}_ml"] - z.nextbrain_ml) / z.nextbrain_ml
            a.boxplot(r, positions=[i + (k - 0.5) * 0.35], widths=0.3, patch_artist=True, showfliers=False,
                      boxprops=dict(facecolor=col, alpha=0.6), medianprops=dict(color="black"))
    a.axhline(0, color="#999", lw=0.8); a.set_xticks(range(3)); a.set_xticklabels(CONTRASTS)
    a.set_title(f"{f}: caudate volume vs NextBrain (grey nxb16, purple nxb18)"); a.grid(axis="y", color="#eee")
axs[0].set_ylabel("%"); plt.tight_layout(); plt.show()
''')

code(r'''
WORST = ["sub-R0411", "sub-R0345", "sub-R0370"]
m = cmp_case.groupby(["contrast", "field", "case", "subject"], as_index=False)[["dice_nxb16", "dice_nxb18"]].mean()
display(m[m.subject.isin(WORST) & (m.field == "3T")].round(3))
for sub in WORST:
    cc = f"{sub}_ses-3T_T2w"
    if not (PRED / "T2w/3T" / f"{cc}.nii.gz").exists(): print("missing", cc); continue
    d = load_case("T2w", cc)
    four_views(d, suptitle=f"{cc}: nxb16 {m[m.case == cc].dice_nxb16.iloc[0]:.3f} → nxb18 {m[m.case == cc].dice_nxb18.iloc[0]:.3f}")
    four_views(d, axes=(1,), fn=show_vc)
    gt_bg = (d["gt"] == 0) & d["ss_brain"]
    print(f"{cc}: tissue (1..16) on NextBrain background inside the SuperSynth brain: "
          f"nxb16 {((d['p16'] > 0) & gt_bg).sum() * d['ml']:.0f} mL, "
          f"nxb18 {(((d['p18'] > 0) & (d['p18'] < 17)) & gt_bg).sum() * d['ml']:.0f} mL; "
          f"nxb18 ventricles {(d['p18'] == 17).sum() * d['ml']:.0f} mL vs SuperSynth {(d['ss'] == 1).sum() * d['ml']:.0f} mL")
''')

md("""
**What we see.** **Yes, the ventricle filling is fixed.** The T2w median caudate volume is back to NextBrain's (9.2 vs 9.3 mL at 3T;
nxb16 20.6 mL), at 3T and 7T. In the three worst nxb16 cases the Dice goes 0.15 → 0.34 (`sub-R0411`), 0.23 → 0.44
(`sub-R0345`), 0.27 → 0.45 (`sub-R0370`); tissue predicted on NextBrain background inside the brain drops from
360–550 mL to 140–180 mL (most of what is left is the CSF rim being counted as tissue by NextBrain's mask, plus
some tissue labels in the middle of the very large ventricles). The enlarged ventricles are labeled as ventricles,
though smaller than SuperSynth's (59 vs 88 mL, 65 vs 148 mL). These are still the worst T2w cases (they have large
ventricles and strong white-matter hyperintensities), but no longer outliers.
""")

md("""
## 5. Where does nxb18 put ventricles and CSF? (against NextBrain)

`results/per_case_csf.csv`: volume of predicted ventricles / CSF and how much of it lies on NextBrain
**tissue** (labels 1–16, i.e. nxb18 calls CSF what NextBrain calls tissue) vs NextBrain background.
""")

code(r'''
c2 = csf.copy()
for n in ("vent", "csf"):
    c2[f"{n}_on_tissue_pct"] = 100 * c2[f"{n}_on_nb_tissue_ml"] / c2[f"{n}_pred_ml"]
t = c2.groupby(["contrast", "field"])[["vent_pred_ml", "vent_on_nb_tissue_ml", "vent_on_tissue_pct",
                                      "csf_pred_ml", "csf_on_nb_tissue_ml", "csf_on_tissue_pct"]].median().round(1)
print("median over cases:"); display(t.loc[CONTRASTS])
# which NextBrain structures receive the predicted ventricles / CSF (share of the predicted voxels on tissue)
rows = []
for f in CONF:
    for c in CONTRASTS:
        if c not in CONF[f]: continue
        M = CONF[f][c]
        for lab, n in ((17, "ventricles"), (18, "csf")):
            col = M[1:, lab]
            for s_, v in zip(range(1, 17), col):
                rows.append(dict(field=f, contrast=c, pred=n, structure=SHORT[s_], pct_of_pred=100 * v / M[:, lab].sum()))
w = pd.DataFrame(rows).pivot_table(index=["pred", "structure"], columns=["contrast", "field"], values="pct_of_pred")
w = w[[k for k in COLS if k in w.columns]]
print("% of the predicted ventricles / CSF voxels lying on each NextBrain structure (top 5 each):")
display(pd.concat([w.loc[p].sort_values(w.columns[0], ascending=False).head(5).assign(pred=p) for p in ("ventricles", "csf")]).round(1))
''')

code(r'''
c2["sub"] = c2.case.str.split("_").str[0]
REP = pcm[(pcm.field == "3T")].pivot_table(index="subject", columns="contrast", values="dice").dropna()
med = pcm[pcm.field == "3T"].groupby("contrast").dice.median()
REP = (REP[CONTRASTS] - med[CONTRASTS]).abs().sum(axis=1)
REP = REP[REP.index.str.startswith("sub-P")].idxmin()
print("representative subject (closest to the 3T medians):", REP)
REP_CASES = {c: load_case(c, f"{REP}_ses-3T_{c}", raw=True) for c in CONTRASTS}
for c in CONTRASTS:
    d = REP_CASES[c]
    four_views(d, axes=(2, 1), fn=show_vc, suptitle=f"{c} {d['case']}: ventricles / CSF")
    sel = (d["p18"] == 18) & (d["gt"] > 0)
    print(f"{c}: nxb18 CSF on NextBrain tissue {sel.sum() * d['ml']:.1f} mL; original NextBrain labels there:")
    display(raw_breakdown(d, sel, top=6))
''')

md("""
### 5b. FLAIR 3T `sub-P*`: CSF on the brainstem?

On FLAIR 3T the 20 `sub-P*` subjects are the only group where nxb18 is worse than nxb16 in every case
(brainstem and SN/STN/RN shrink). Crop around the brainstem of the representative subject, all labels,
and the original NextBrain labels under nxb18 CSF inside the brainstem box.
""")

code(r'''
grp = cmp_case.assign(g=cmp_case.subject.str[4]).groupby(["contrast", "field", "g", "label"]).dice_diff.mean().unstack([0, 1, 2]).round(3)
display(grp.loc[:, [("FLAIR", "3T", "P"), ("FLAIR", "3T", "R"), ("T1w", "3T", "P"), ("T2w", "3T", "P")]].rename(index=SHORT))
for c in ["FLAIR", "T1w"]:
    d = REP_CASES[c]
    bs = np.isin(d["gt"], [10, 11, 12]); cen = centroid(bs)
    fig, axs = plt.subplots(2, 4, figsize=(13, 7))
    for row, axis in enumerate((0, 1)):                  # sagittal, coronal
        show_row(axs[row], d, axis, cen[axis], box=crop_box(bs, axis, 15, d["zooms"]), title=(row == 0))
    fig.suptitle(f"{c} {d['case']}: brainstem", y=1.0); label_legend(fig, [1, 2, 3, 4, 7, 8, 10, 11, 12, 13, 17, 18])
    plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.show()
    lo = np.argwhere(bs).min(0); hi = np.argwhere(bs).max(0) + 1
    box3 = np.zeros_like(bs); box3[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    sel = box3 & (d["p18"] == 18) & (d["gt"] > 0)
    print(f"{c}: nxb18 CSF on NextBrain tissue inside the brainstem box: {sel.sum() * d['ml']:.2f} mL")
    display(raw_breakdown(d, sel, top=6))
''')

md("""
**What we see.**
- nxb18 predicts ~21–26 mL of ventricles and ~160–210 mL of CSF per case (median). 83–96 % of the predicted
  ventricles and 80–92 % of the CSF lie on NextBrain background, i.e. where NextBrain also has no tissue.
- **CSF on tissue** (8–12 % of the CSF, 12–25 mL; FLAIR 7T 20 %, 34 mL) is a thin layer on the **cortical surface
  and the cerebellar cortex** (NextBrain `ctx-*`, molecular / granular layer of the cerebellum): a border shift
  between CSF and cortex, not CSF inside tissue. Inside the brainstem box nxb18 puts only ~1 mL of CSF.
- **Ventricles on tissue** (4–17 %, 1–4 mL) are on periventricular WM, mostly on FLAIR (ventricles are dark on
  FLAIR, as dark as the CSF-suppressed background, so their wall is less clear). No ventricles inside deep gray nuclei.
- **5b (FLAIR 3T `sub-P*`):** these scans are thick-slice (blocky in the coronal / sagittal views). nxb18 does not put CSF
  in the brainstem; it **assigns part of the NextBrain white brainstem to GM (12 %) and cerebellum GM (11 %)**
  instead of brainstem (nxb16: < 4 % each), and SN/STN/RN loses 24 points to WM/GM. The same subjects on T1w
  are fine. This is a resolution / contrast-specific degradation, not a ventricle/CSF effect.
""")

md("""
## 6. Ventricles and CSF against SuperSynth

`../supersynth_ventricles_csf/results/`: Dice and volume of nxb18 ventricles (17) vs SuperSynth
{4, 5, 14, 15, 43, 44} and nxb18 CSF (18) vs SuperSynth 24. SuperSynth CSF is all extra-cerebral CSF of the
scan, while the nxb18 training CSF is a rim around the brain, so the CSF Dice also measures a definition mismatch.
""")

code(r'''
t = ss_summ[ss_summ.label > 0][["contrast", "field", "structure", "n_cases", "dice_mean", "dice_std", "dice_median",
                                "rel_vol_diff_pct_median", "vol_pearson_r"]]
display(t.round(3))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for a, (lab, n) in zip(axs, ((1, "ventricles"), (2, "csf"))):
    for c in CONTRASTS:
        for f, mk in (("3T", "o"), ("7T", "^")):
            z = ss_case[(ss_case.label == lab) & (ss_case.contrast == c) & (ss_case.field == f)]
            a.scatter(z.vol_gt_ml, z.vol_pred_ml, s=10, marker=mk, color=CCOL[c], alpha=0.6, label=f"{c} {f}")
    lim = [0, max(a.get_xlim()[1], a.get_ylim()[1])]; a.plot(lim, lim, color="#999", lw=0.8)
    a.set_xlabel("SuperSynth (mL)"); a.set_ylabel("nxb18 (mL)"); a.set_title(f"{n}: volume per case"); a.grid(color="#eee")
axs[0].legend(frameon=False, fontsize=7, ncol=2); plt.tight_layout(); plt.show()
''')

code(r'''
v = ss_case[ss_case.label == 1]
for c in CONTRASTS:
    z = v[(v.contrast == c) & (v.field == "3T")].sort_values("dice")
    for case in (z.case.iloc[0], z.case.iloc[len(z) // 2]):     # worst and median ventricle Dice
        d = load_case(c, case)
        four_views(d, axes=(2, 1), fn=show_vc, suptitle=f"{c} {case}: ventricle Dice {z.set_index('case').dice[case]:.3f}")
''')

md("""
**What we see.**
- **Ventricles agree well with SuperSynth**: Dice 0.87 (T1w), 0.81–0.83 (T2w), 0.74–0.80 (FLAIR); volumes
  correlate across subjects (r = 0.93–0.99) with nxb18 0–16 % smaller. The worst ventricle cases are FLAIR, where
  nxb18 labels only part of the dark ventricles and some periventricular WM.
- **CSF**: Dice 0.63–0.71, nxb18 volume 16–37 % below SuperSynth with r = 0.86–0.97. As expected from the
  definitions: SuperSynth CSF fills all sulci and the space down to the skull, nxb18 CSF is a rim around the
  brain plus the larger sulci (it was trained on that rim).
""")

md("""
## 7. Representative subject, all labels (3T)
""")

code(r'''
for c in CONTRASTS:
    four_views(REP_CASES[c], axes=(2, 1, 0))
''')

md("""
**What we see.** The representative subject looks like nxb16 for the deep structures; the cortex is thinner (CSF rim and sulcal CSF
in navy) and the ventricles are red instead of empty or filled with tissue labels on T2w.
""")

md("""
## 8. 7T: the worst nxb16 T2w cases
""")

code(r'''
m7 = cmp_case[cmp_case.field == "7T"].groupby(["contrast", "case"], as_index=False)[["dice_nxb16", "dice_nxb18"]].mean()
w7 = m7[m7.contrast == "T2w"].nsmallest(3, "dice_nxb16")
display(w7.round(3))
for case in w7.case:
    d = load_case("T2w", case)
    four_views(d, suptitle=f"{case}: nxb16 {w7.set_index('case').dice_nxb16[case]:.3f} → nxb18 {w7.set_index('case').dice_nxb18[case]:.3f}")
''')

md("""
**What we see.** Same picture at 7T: the T2w enlarged ventricles are labeled as ventricles (`sub-R0757` 0.36 → 0.49, `sub-R0789`
0.39 → 0.53) and the thalamus / basal ganglia are back in place. `sub-R0821` (B1-inhomogeneity, dark lower half)
improves 0.29 → 0.46 in the upper half, but the brainstem / cerebellum in the dark region are still wrong.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)",
                                                                "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

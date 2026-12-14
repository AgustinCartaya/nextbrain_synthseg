"""Write results-visual.ipynb (next to this file): e001_nxb18_ref-nnunet-e003 (MONAI re-implementation of nnU-Net
e003, hemis_fold0) vs NextBrain on MRIxFields 3T, plus a comparison with nnU-Net e003 hemis_fold0.

Adapted from experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/
make_results_visual.py (same sections and figures; 3T only, so the 7T parts are removed; new section 1b
compares with nnU-Net e003 on the same cases). The "What we see" texts come from what-we-see.md (sections "## <k>").

Needs: results/ of evaluate_nextbrain.py (run.sh), and the nnU-Net e003 hemis_fold0 predictions / results (read only).

    python make_results_visual.py
    jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb   (env nxb, from this folder)
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
VARIANT = HERE.name
OUT = HERE / "results-visual.ipynb"
DESCR = {
    "hemis_fold0": "e001 (`models/checkpoint_final.pt`, fold 0, MONAI re-implementation of nnU-Net e003) run on each hemisphere image separately (SuperSynth midsagittal cut, non-brain "
                   "tissue removed, brainstem / ventricles / CSF kept on both sides) and merged (non-zero label wins, "
                   "left wins on overlap)",
}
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
# e001_nxb18_ref-nnunet-e003 ({VARIANT}) vs NextBrain on MRIxFields 3T: visual check of `results-summary.md`

**{VARIANT}** = {DESCR.get(VARIANT, VARIANT)}. nxb18 = the 16 nxb16 structures + **ventricles (17)** + **CSF (18)**.

Each section shows one finding of `results-summary.md`, first as numbers (from `results/*.csv`), then on
real images: **image | NextBrain (mapped to nxb16) | nxb18 prediction (this model) | disagreement**.
Section 1b compares with the nnU-Net e003 `hemis_fold0` predictions on the same cases.

- Reference: NextBrain only, mapped to the 16 nxb16 structures (`data/real/mrixfields/gt/nextbrain/nxb16/`);
  the original NextBrain labels (`gt/nextbrain/native/`) name the structures involved. NextBrain has no
  ventricle / CSF label (both are 0), so a predicted 17 / 18 counts as "not that structure" in the Dice of the
  16 structures, and section 5 measures how much of them lies on NextBrain tissue.
- Only **3T** (T1w, FLAIR, T2w) was predicted for this model.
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

HERE = Path.cwd()                      # <exp>/evaluation/mrixfields/nextbrain_nxb18/<variant>
ME = HERE.parents[6]                   # models_experiments
EXP = HERE.parents[3]                  # experiments/synthseg_like/<exp>
TEST = ME / "data/real/mrixfields"
RES = HERE / "results"
CACHE = TEST / "gt/nextbrain/nxb16"    # NextBrain mapped to nxb16 (<case>_0000.nii.gz)
PRED = EXP / "predictions/mrixfields" / HERE.name
IMG = TEST / "images/complete"
NBRAW = TEST / "gt/nextbrain/native"
NB_LUT = ME.parent / "libraries/nextbrain-utils/nextbrain_utils/lut/NextBrainLUT.txt"
FIELD = "3T"
FIELDS, CONTRASTS = ["3T"], ["T1w", "FLAIR", "T2w"]
NNU = ME / "experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM"                     # nnU-Net e003 (read only)
NNU_PRED = NNU / "predictions/mrixfields" / HERE.name
NNU_RES = NNU / "evaluation/mrixfields/nextbrain_nxb18" / HERE.name / "results"
CCOL = {"T1w": "#2a78d6", "FLAIR": "#eb6834", "T2w": "#1baf7a"}   # fixed identity colors
assert PRED.exists() and CACHE.exists(), "run from <exp>/evaluation/mrixfields/nextbrain_nxb18/<variant>"

per_case_all = pd.read_csv(RES / "per-case.csv")
pcm_all = pd.read_csv(RES / "per-case_mean.csv").assign(group=lambda x: x.subject.str[4])
summ_all = pd.read_csv(RES / "summary_contrast-field.csv")
csf = pd.read_csv(RES / "per-case_csf.csv")
per_case = per_case_all[per_case_all.field == FIELD]
pcm = pcm_all[pcm_all.field == FIELD]
summ = summ_all[summ_all.field == FIELD]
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
display(pcm_all.groupby(["field", "contrast"]).size().unstack().rename_axis(None, axis=1))
''')

code(r'''
# ---------- loading and plotting helpers ----------
canon = nib.as_closest_canonical                    # RAS: x=L->R, y=P->A, z=I->S
def _load(p, dtype=np.uint8):
    return np.asanyarray(canon(nib.load(p)).dataobj).astype(dtype)

def load_case(contrast, case, raw=False):
    """image (float), NextBrain nxb16 (gt), nxb18 prediction (pred)[, original NextBrain labels (raw)]"""
    f = case.split("_ses-")[1].split("_")[0]
    im = canon(nib.load(IMG / contrast / f / f"{case}_0000.nii.gz"))
    d = dict(contrast=contrast, case=case, field=f, zooms=im.header.get_zooms()[:3],
             img=np.asanyarray(im.dataobj).astype(np.float32),
             gt=_load(CACHE / contrast / f / f"{case}_0000.nii.gz"),
             pred=_load(PRED / contrast / f / f"{case}.nii.gz"))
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
    """bounding box (in the rotated 2D slice) of `mask` projected along `axis`, with a margin"""
    proj = np.rot90(mask.any(axis=axis)); r, c = np.where(proj)
    other = [a for a in range(3) if a != axis]
    mr, mc = int(margin_mm / zooms[other[1]]), int(margin_mm / zooms[other[0]])
    return (max(r.min() - mr, 0), r.max() + mr, max(c.min() - mc, 0), c.max() + mc)

def show_row(axs, d, axis, idx, box=None, err="labels", title=True):
    """image | NextBrain | nxb18 | disagreement
    err='labels': gt != pred on the 16 structures (17/18 count as background)
    err='tissue': red = tissue (1-16) only in nxb18, blue = tissue only in NextBrain
    err='vc':     nxb18 ventricles (red) / CSF (blue) where NextBrain has tissue"""
    sl = (slice(box[0], box[1]), slice(box[2], box[3])) if box else (slice(None),) * 2
    im, gt, pr = (take(d[k], axis, idx)[sl] for k in ("img", "gt", "pred"))
    for a in axs:
        a.imshow(im, cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none"); a.set_xticks([]); a.set_yticks([])
    for a, s in ((axs[1], gt), (axs[2], pr)):
        a.imshow(np.ma.masked_equal(s, 0), cmap=LAB_CMAP, norm=LAB_NORM, alpha=0.55, interpolation="none")
    tis = np.where(pr >= 17, 0, pr)
    if err == "labels":
        e = np.ma.masked_where(gt == tis, np.ones_like(gt))
        axs[3].imshow(e, cmap=ListedColormap(["#e0115f"]), alpha=0.7, interpolation="none")
        t3 = "disagreement (16 structures)"
    elif err == "tissue":
        e = np.zeros(gt.shape); e[(tis > 0) & (gt == 0)] = 1; e[(tis == 0) & (gt > 0)] = 2
        axs[3].imshow(np.ma.masked_equal(e, 0), cmap=ListedColormap(["#e0115f", "#1c5cab"]),
                      vmin=1, vmax=2, alpha=0.75, interpolation="none")
        t3 = "red: tissue only in nxb18\nblue: tissue only in NextBrain"
    else:
        e = np.where(gt > 0, np.where(pr == 17, 1, np.where(pr == 18, 2, 0)), 0)
        axs[3].imshow(np.ma.masked_equal(e, 0), cmap=VC_CMAP, vmin=1, vmax=2, alpha=0.8, interpolation="none")
        t3 = "nxb18 vent (red) / CSF (blue)\non NextBrain tissue"
    if title:
        for a, t in zip(axs, (f"{d['contrast']}  {d['case']}", "NextBrain → nxb16", "nxb18 prediction", t3)):
            a.set_title(t, fontsize=8)

def label_legend(fig, labels, **kw):
    fig.legend(handles=[Patch(color=LAB_COLORS[l], label=f"{l} {SHORT[l]}") for l in labels],
               loc="lower center", ncol=min(len(labels), 10), frameon=False, fontsize=8, **kw)

def raw_breakdown(d, mask, top=8):
    """original NextBrain labels inside `mask`: share of voxels and mL"""
    v = d["raw"][mask]; ids, n = np.unique(v, return_counts=True); o = np.argsort(-n)[:top]
    return pd.DataFrame({"nextbrain_label": ids[o], "name": [NB_NAMES.get(int(i), "?") for i in ids[o]],
                         "mL": (n[o] * d["ml"]).round(2), "share_%": (100 * n[o] / max(n.sum(), 1)).round(1)})

def views(d, axes=(2, 1), err="labels", suptitle=None, legend=True):
    """rows = slice orientations through the brain center, cropped to the NextBrain brain"""
    cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(len(axes), 4, figsize=(13, 3.4 * len(axes)), squeeze=False)
    for row, axis in enumerate(axes):
        show_row(axs[row], d, axis, cen[axis], box=crop_box(d["gt"] > 0, axis, 5, d["zooms"]), err=err, title=(row == 0))
    if suptitle: fig.suptitle(suptitle, y=1.0)
    if legend:
        label_legend(fig, range(1, 19)); plt.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        plt.tight_layout()
    plt.show()

def zoom_fig(d, labels, title, margin=12, err="labels"):
    m = np.isin(d["gt"], labels) | np.isin(d["pred"], labels); cen = centroid(np.isin(d["gt"], labels))
    fig, axs = plt.subplots(3, 4, figsize=(12, 9.5))
    for row, axis in enumerate((0, 1, 2)):          # sagittal, coronal, axial
        show_row(axs[row], d, axis, cen[axis], box=crop_box(m, axis, margin, d["zooms"]), err=err, title=(row == 0))
    fig.suptitle(title, y=1.0); label_legend(fig, sorted(set(labels) | {1, 2, 3, 4, 10, 13, 14, 17, 18}))
    plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.show()
''')

md("""
## 1. Overall Dice per contrast and field

Per-case Dice averaged over the 16 structures. Subjects `sub-P*` and `sub-R*` are plotted separately.

""")

code(r'''
fig, axes = plt.subplots(1, len(FIELDS), figsize=(7 * len(FIELDS), 3.6), sharey=True, squeeze=False); axes = axes[0]
rng = np.random.default_rng(0)
for ax, fld in zip(axes, FIELDS):
    q = pcm_all[pcm_all.field == fld]
    for i, c in enumerate(CONTRASTS):
        for j, (g, mk) in enumerate((("R", "o"), ("P", "D"))):
            v = q[(q.contrast == c) & (q.group == g)].dice.values
            x = i + (j - 0.5) * 0.36 + rng.uniform(-0.1, 0.1, len(v))
            ax.scatter(x, v, s=12 if g == "R" else 22, marker=mk, color=CCOL[c], alpha=0.55 if g == "R" else 0.95,
                       edgecolor="white", linewidth=0.5)
            ax.plot([i + (j - 0.5) * 0.36 - 0.15, i + (j - 0.5) * 0.36 + 0.15], [np.median(v)] * 2, color="#333", lw=2)
            ax.text(i + (j - 0.5) * 0.36, 0.08, f"{g}\nn={len(v)}\nmed {np.median(v):.3f}", ha="center", fontsize=7.5, color="#444")
    ax.set_xticks(range(3)); ax.set_xticklabels(CONTRASTS); ax.set_ylim(0, 0.8)
    ax.set_title(f"{fld}: per-case Dice; left = sub-R*, right = sub-P*; bar = median")
    ax.grid(axis="y", color="#ddd", lw=0.6)
axes[0].set_ylabel("Dice, mean of 16 structures"); plt.tight_layout(); plt.show()
display(pcm_all.groupby(["field", "contrast", "group"]).dice.describe()[["count", "mean", "std", "min", "50%", "max"]].round(3).unstack(0))
''')

ws("1")

md("""
## 1b. Comparison with nnU-Net e003 (same cases, same hemisphere pipeline)

Left: per-case mean Dice, this model vs nnU-Net e003 (above the diagonal = this model better). Right: per-structure
difference of the mean Dice (this model − nnU-Net). Then the representative T1w subject of section 3:
**image | NextBrain | nnU-Net e003 | this model | voxels where the two models differ**.
""")

code(r'''
nnu_pcm = pd.read_csv(NNU_RES / "per-case_mean.csv")
nnu_summ = pd.read_csv(NNU_RES / "summary_contrast-field.csv")
pair = pcm.merge(nnu_pcm[nnu_pcm.field == FIELD][["contrast", "case", "dice"]], on=["contrast", "case"], suffixes=("", "_nnu"))
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.3]})
for c in CONTRASTS:
    t = pair[pair.contrast == c]
    dd = t.dice - t.dice_nnu
    axs[0].scatter(t.dice_nnu, t.dice, s=10, alpha=0.6, color=CCOL[c], edgecolor="none",
                   label=f"{c}: {dd.mean():+.4f} ± {dd.std():.4f}  ({(dd > 0).sum()}/{len(dd)} better)")
lo, hi = pair[["dice", "dice_nnu"]].min().min() - 0.01, pair[["dice", "dice_nnu"]].max().max() + 0.01
axs[0].plot([lo, hi], [lo, hi], color="#999", lw=0.8); axs[0].set_xlim(lo, hi); axs[0].set_ylim(lo, hi)
axs[0].set_xlabel("nnU-Net e003 (mean Dice, 16 structures)"); axs[0].set_ylabel("this model")
axs[0].legend(frameon=False, fontsize=8); axs[0].grid(color="#eee", lw=0.6); axs[0].set_title("per case, 3T")
a = summ.pivot(index="label", columns="contrast", values="dice_mean")[CONTRASTS]
b = nnu_summ[nnu_summ.field == FIELD].pivot(index="label", columns="contrast", values="dice_mean")[CONTRASTS]
diff = (a - b).loc[list(range(1, 17)) + [0]]
im = axs[1].imshow(diff.values, cmap="RdBu", norm=TwoSlopeNorm(0, -0.05, 0.05), aspect="auto")
for (r, k), v in np.ndenumerate(diff.values):
    axs[1].text(k, r, f"{v:+.3f}", ha="center", va="center", fontsize=7.5)
axs[1].set_xticks(range(3)); axs[1].set_xticklabels(CONTRASTS); axs[1].set_yticks(range(17))
axs[1].set_yticklabels([f"{l} {SHORT[l]}" for l in range(1, 17)] + ["mean"])
axs[1].set_title("mean Dice: this model − nnU-Net e003 (blue = this model better)")
fig.colorbar(im, ax=axs[1], shrink=0.6); plt.tight_layout(); plt.show()
display(pd.DataFrame({"this model": a.loc[0], "nnU-Net e003": b.loc[0], "diff": a.loc[0] - b.loc[0]}).round(4))
''')

code(r'''
def agree_case(item):
    c, case = item
    u = np.asanyarray(nib.load(PRED / c / FIELD / f"{case}.nii.gz").dataobj)
    n = np.asanyarray(nib.load(NNU_PRED / c / FIELD / f"{case}.nii.gz").dataobj)
    fg = (u > 0) | (n > 0)
    return c, case, float((u[fg] == n[fg]).mean())
with Pool(48) as pool:
    agr = pd.DataFrame(pool.map(agree_case, [(r.contrast, r.case) for r in pcm.itertuples()]),
                       columns=["contrast", "case", "agreement"])
print("voxels with the same label in both models (inside the union of their foregrounds):")
display(agr.groupby("contrast").agreement.describe()[["mean", "std", "min", "50%", "max"]].loc[CONTRASTS].round(4))

wide = pcm.pivot_table(index="subject", columns="contrast", values="dice").dropna()
med = pcm.groupby("contrast").dice.median()
score = (wide[CONTRASTS] - med[CONTRASTS]).abs().sum(axis=1)
REP = score[score.index.str.startswith("sub-P")].idxmin()
for c in CONTRASTS:
    d = load_case(c, f"{REP}_ses-{FIELD}_{c}")
    nnu = _load(NNU_PRED / c / FIELD / f"{d['case']}.nii.gz")
    cen = centroid(d["gt"] > 0)
    fig, axs = plt.subplots(2, 5, figsize=(16, 7))
    for row, axis in enumerate((2, 1)):
        box = crop_box(d["gt"] > 0, axis, 5, d["zooms"]); sl = (slice(box[0], box[1]), slice(box[2], box[3]))
        im = take(d["img"], axis, cen[axis])[sl]
        segs = [None, take(d["gt"], axis, cen[axis])[sl], take(nnu, axis, cen[axis])[sl], take(d["pred"], axis, cen[axis])[sl]]
        for k, a in enumerate(axs[row]):
            a.imshow(im, cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none"); a.set_xticks([]); a.set_yticks([])
            if 1 <= k <= 3:
                a.imshow(np.ma.masked_equal(segs[k], 0), cmap=LAB_CMAP, norm=LAB_NORM, alpha=0.55, interpolation="none")
        dm = np.ma.masked_where(segs[2] == segs[3], np.ones_like(segs[2]))
        axs[row, 4].imshow(dm, cmap=ListedColormap(["#e0115f"]), alpha=0.8, interpolation="none")
        if row == 0:
            for a, t in zip(axs[0], (f"{c}  {d['case']}", "NextBrain → nxb16", "nnU-Net e003", "this model", "models differ")):
                a.set_title(t, fontsize=8)
    label_legend(fig, range(1, 19)); plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.show()
''')
ws("1b")

md("""
## 2. Per-structure Dice and volume bias

Columns: contrast × field. Left: mean Dice (darker = better). Right: median relative volume difference
(prediction − NextBrain) / NextBrain; red = nxb18 larger, blue = nxb18 smaller (clipped at ±100 %).
""")

code(r'''
COLS = [(c, f) for c in CONTRASTS for f in FIELDS]
sa = summ_all[summ_all.label > 0]
dice = sa.pivot(index="label", columns=["contrast", "field"], values="dice_mean")[COLS]
vol = sa.pivot(index="label", columns=["contrast", "field"], values="rel_vol_diff_pct_median")[COLS]
ylab = [f"{l} {SHORT[l]}" for l in dice.index]
fig, axs = plt.subplots(1, 2, figsize=(14, 6.2))
im0 = axs[0].imshow(dice.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
im1 = axs[1].imshow(vol.values.clip(-100, 100), cmap="RdBu_r", norm=TwoSlopeNorm(0, -100, 100), aspect="auto")
for a, M, fmt in ((axs[0], dice.values, "{:.2f}"), (axs[1], vol.values, "{:+.0f}%")):
    a.set_xticks(range(len(COLS))); a.set_xticklabels([f"{c}\n{f}" for c, f in COLS]); a.set_yticks(range(16)); a.set_yticklabels(ylab)
    for k in (1.5, 3.5): a.axvline(k, color="white", lw=3)
    for (r, c), v in np.ndenumerate(M):
        dark = (a is axs[0] and v > 0.6) or (a is axs[1] and abs(v) > 60)
        a.text(c, r, fmt.format(v), ha="center", va="center", fontsize=7.5, color="white" if dark else "#222")
axs[1].set_yticklabels([])
axs[0].set_title("mean Dice"); axs[1].set_title("median volume difference vs NextBrain")
fig.colorbar(im0, ax=axs[0], shrink=0.6); fig.colorbar(im1, ax=axs[1], shrink=0.6, label="%")
plt.tight_layout(); plt.show()
''')

md("""
### Where does each NextBrain structure go? (confusion matrices over all cases, 3T)

Row = NextBrain label (0 = background, which includes NextBrain's unlabeled ventricles and sulcal CSF),
column = nxb18 label 0..18, each row normalized to 100 % (the diagonal is the fraction of that NextBrain
structure that nxb18 labels the same). Columns 17 (ventricles) and 18 (CSF), right of the red line, show how
much NextBrain *tissue* nxb18 calls ventricle or CSF. Read from `results/confusion_<field>.npz` (computed here
if missing).
""")

code(r'''
def conf_case(item):
    c, f, case = item
    gt = np.asanyarray(nib.load(CACHE / c / f / f"{case}_0000.nii.gz").dataobj).astype(np.int64)
    pr = np.asanyarray(nib.load(PRED / c / f / f"{case}.nii.gz").dataobj).astype(np.int64)
    return c, np.bincount(gt.ravel() * 19 + pr.ravel(), minlength=17 * 19).reshape(17, 19)

CONF = {}
for fld in FIELDS:
    conf_file = RES / f"confusion_{fld}.npz"
    if conf_file.exists():
        CONF[fld] = dict(np.load(conf_file)); continue
    q = pcm_all[pcm_all.field == fld]
    conf = {c: np.zeros((17, 19), np.int64) for c in CONTRASTS}
    with Pool(48) as pool:
        for c, m in pool.imap_unordered(conf_case, [(r.contrast, fld, r.case) for r in q.itertuples()], chunksize=2):
            conf[c] += m
    np.savez(conf_file, **conf); CONF[fld] = conf

fig, axes = plt.subplots(len(FIELDS), 3, figsize=(17, 5.8 * len(FIELDS)), squeeze=False)
for (fld, c), a in zip([(f, c) for f in FIELDS for c in CONTRASTS], axes.ravel()):
    M = CONF[fld][c].astype(float); M = 100 * M / M.sum(1, keepdims=True)
    a.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (r, k), v in np.ndenumerate(M):
        if v >= 3: a.text(k, r, f"{v:.0f}", ha="center", va="center", fontsize=6.3, color="white" if v > 55 else "#222")
    a.set_xticks(range(19)); a.set_xticklabels(range(19), fontsize=7); a.set_yticks(range(17))
    a.set_yticklabels(["0 bg"] + [f"{l} {SHORT[l]}" for l in range(1, 17)] if c == CONTRASTS[0] else range(17), fontsize=7)
    a.axvline(16.5, color="#e0115f", lw=1)
    a.set_xlabel("nxb18 label"); a.set_title(f"{c} {fld}: NextBrain row → nxb18 column (% of row)")
    if c == CONTRASTS[0]: a.set_ylabel("NextBrain label")
plt.tight_layout(); plt.show()
''')
ws("2")

md("""
## 3. Representative subject (median Dice) in the three contrasts

A `sub-P*` subject with all three contrasts whose 3T per-case Dice is closest to each contrast's median.
Mid-axial, mid-coronal and mid-sagittal slices through the center of the brain.
""")

code(r'''
wide = pcm.pivot_table(index="subject", columns="contrast", values="dice").dropna()
med = pcm.groupby("contrast").dice.median()
score = (wide[CONTRASTS] - med[CONTRASTS]).abs().sum(axis=1)
REP = score[score.index.str.startswith("sub-P")].idxmin()
print("representative subject:", REP, wide.loc[REP].round(3).to_dict(), " medians:", med.round(3).to_dict())
REP_CASES = {c: load_case(c, f"{REP}_ses-{FIELD}_{c}", raw=True) for c in CONTRASTS}
for c in CONTRASTS:
    views(REP_CASES[c], axes=(2, 1, 0))
''')
ws("3")

md("""
## 4. Labeled brain: nxb18 tissue (1–16) vs NextBrain tissue

Disagreement column: **red** = tissue (labels 1–16) in nxb18 but background in NextBrain, **blue** = the opposite.
nxb18 ventricles / CSF count as background here (section 5 looks at them). The table under each figure lists the
*original* NextBrain labels under the red voxels (label 0 = outside the brain in NextBrain, including ventricles
and sulci).
""")

code(r'''
rows = []
for (c, f), t in per_case_all.groupby(["contrast", "field"]):
    t = t.groupby("case")[["vol_gt_ml", "vol_pred_ml"]].sum(); r = 100 * (t.vol_pred_ml - t.vol_gt_ml) / t.vol_gt_ml
    rows.append(dict(contrast=c, field=f, nextbrain_mL=t.vol_gt_ml.mean(), nxb18_mL=t.vol_pred_ml.mean(),
                     diff_pct_mean=r.mean(), diff_pct_std=r.std()))
print("Sum of the 16 structures (labeled brain without ventricles / CSF), mean over cases:")
display(pd.DataFrame(rows).set_index(["contrast", "field"]).loc[CONTRASTS].round(1))
for c in CONTRASTS:
    d = REP_CASES[c]
    views(d, err="tissue", legend=False)
    extra = (d["pred"] > 0) & (d["pred"] < 17) & (d["gt"] == 0)
    print(f"{c}: {extra.sum() * d['ml']:.0f} mL tissue only in nxb18; original NextBrain labels there:")
    display(raw_breakdown(d, extra, top=4))
    print("...and the nxb18 labels it gets:",
          {SHORT[l]: f"{100 * n / extra.sum():.0f}%" for l, n in zip(*np.unique(d["pred"][extra], return_counts=True)) if n / extra.sum() > 0.02})
''')
ws("4")

md("""
## 5. Where does nxb18 put ventricles and CSF? (against NextBrain)

`results/per-case_csf.csv`: volume of predicted ventricles / CSF and how much of it lies on NextBrain
**tissue** (labels 1–16, i.e. nxb18 calls ventricle / CSF what NextBrain calls tissue) rather than on NextBrain
background. Then which NextBrain structures receive them (from the confusion matrices), and the
representative subject: **image | NextBrain | nxb18 | nxb18 ventricles (red) / CSF (blue) on NextBrain tissue**.
""")

code(r'''
c2 = csf.copy()
for n in ("vent", "csf"):
    c2[f"{n}_on_tissue_pct"] = 100 * c2[f"{n}_on_nb_tissue_ml"] / c2[f"{n}_pred_ml"]
t = c2.groupby(["contrast", "field"])[["vent_pred_ml", "vent_on_nb_tissue_ml", "vent_on_tissue_pct",
                                      "csf_pred_ml", "csf_on_nb_tissue_ml", "csf_on_tissue_pct"]].median().round(1)
print("median over cases:"); display(t.loc[CONTRASTS])
rows = []
for f in CONF:
    for c in CONTRASTS:
        M = CONF[f][c]
        for lab, n in ((17, "ventricles"), (18, "csf")):
            for s_, v in zip(range(1, 17), M[1:, lab]):
                rows.append(dict(field=f, contrast=c, pred=n, structure=SHORT[s_], pct_of_pred=100 * v / M[:, lab].sum()))
w = pd.DataFrame(rows).pivot_table(index=["pred", "structure"], columns=["contrast", "field"], values="pct_of_pred")
w = w[[k for k in COLS if k in w.columns]]
print("% of the predicted ventricles / CSF voxels lying on each NextBrain structure (top 5 each):")
display(pd.concat([w.loc[p].sort_values(w.columns[0], ascending=False).head(5).assign(pred=p) for p in ("ventricles", "csf")]).round(1))
''')

code(r'''
for c in CONTRASTS:
    d = REP_CASES[c]
    views(d, err="vc", suptitle=f"{c} {d['case']}: ventricles / CSF")
    for lab, n in ((18, "CSF"), (17, "ventricles")):
        sel = (d["pred"] == lab) & (d["gt"] > 0)
        print(f"{c}: nxb18 {n} on NextBrain tissue {sel.sum() * d['ml']:.1f} mL; original NextBrain labels there:")
        display(raw_breakdown(d, sel, top=5))
''')
ws("5")

md("""
## 6. Brainstem (gray vs white nuclei) and thalamus

Crops centered on the brainstem (labels 11 + 12) and on the thalamus (7 + 8) of the representative subject.
The table lists the original NextBrain labels of the voxels that NextBrain maps to *white brainstem nuclei* (12)
but nxb18 calls *gray brainstem nuclei* (11).
""")

code(r'''
for c in CONTRASTS:
    d = REP_CASES[c]
    zoom_fig(d, [11, 12], f"{c}: brainstem (11 gray nuclei, 12 white nuclei)")
    sel = (d["gt"] == 12) & (d["pred"] == 11)
    print(f"{c}: NextBrain 12 → nxb18 11: {sel.sum() * d['ml']:.2f} mL; original NextBrain labels:")
    display(raw_breakdown(d, sel, top=6))
    sel = (d["gt"] == 12) & ~np.isin(d["pred"], [11, 12])
    print(f"{c}: NextBrain 12 → nxb18 neither 11 nor 12: {sel.sum() * d['ml']:.2f} mL; nxb18 labels there:",
          {SHORT.get(l, l): f"{100 * n / max(sel.sum(), 1):.0f}%" for l, n in zip(*np.unique(d["pred"][sel], return_counts=True)) if n / max(sel.sum(), 1) > 0.05})
''')

code(r'''
for c in ["T1w", "T2w"]:
    zoom_fig(REP_CASES[c], [7, 8], f"{c}: thalamus (7 white, 8 gray)")
''')
ws("6")

md("""
## 7. Caudate + accumbens and the ventricles (T1w vs T2w)

Same subject, T1w vs T2w, crop around the caudate (label 5); the table lists the original NextBrain labels of
voxels that nxb18 calls caudate but NextBrain does not. Then the T2w case at the 90th percentile of caudate
over-segmentation.
""")

code(r'''
q = per_case_all[per_case_all.label == 5]
print("caudate + accumbens, median volume (mL) and median relative difference (%):")
display(q.groupby(["contrast", "field"])[["vol_gt_ml", "vol_pred_ml", "rel_vol_diff_pct", "dice"]].median().loc[CONTRASTS].round(2))
for c in ["T1w", "T2w"]:
    d = REP_CASES[c]
    zoom_fig(d, [5], f"{c}: caudate + accumbens (5)", margin=15)
    sel = (d["pred"] == 5) & (d["gt"] != 5)
    print(f"{c}: nxb18 caudate outside NextBrain caudate: {sel.sum() * d['ml']:.2f} mL; original NextBrain labels:")
    display(raw_breakdown(d, sel, top=6))
cau = per_case[(per_case.contrast == "T2w") & (per_case.label == 5)].sort_values("rel_vol_diff_pct")
CAU_CASE = cau.iloc[int(0.9 * len(cau))].case
print(CAU_CASE, cau.set_index("case").loc[CAU_CASE, ["dice", "vol_gt_ml", "vol_pred_ml", "rel_vol_diff_pct"]].round(2).to_dict())
d = load_case("T2w", CAU_CASE, raw=True)
zoom_fig(d, [5], f"T2w {CAU_CASE}: caudate + accumbens", margin=15)
display(raw_breakdown(d, (d["pred"] == 5) & (d["gt"] != 5), top=6))
''')
ws("7")

md("""
## 8. The worst cases (3T)

The three worst 3T cases of each contrast (mean Dice of the 16 structures), mid-axial and mid-coronal.
""")

code(r'''
for c in CONTRASTS:
    worst = pcm[pcm.contrast == c].nsmallest(3, "dice")
    display(worst[["case", "dice", "abs_rel_vol_diff_pct"]].round(3))
    for r in worst.itertuples():
        d = load_case(c, r.case)
        views(d, suptitle=f"{r.case}   mean Dice {r.dice:.3f}   voxel size {np.round(d['zooms'], 2)}")
''')
ws("8")

md("""
## 9. Very small structures (hypothalamus, cerebellar other, hippocampal WM)

Dice vs NextBrain volume per case and structure, and whether the per-subject volumes track NextBrain.
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for c in CONTRASTS:
    t = per_case[per_case.contrast == c]
    axs[0].scatter(t.vol_gt_ml, t.dice, s=5, alpha=0.35, color=CCOL[c], label=c, edgecolor="none")
axs[0].set_xscale("log"); axs[0].set_xlabel("NextBrain volume (mL, log)"); axs[0].set_ylabel("Dice")
axs[0].legend(frameon=False, markerscale=3); axs[0].set_title("Dice vs structure size (3T, all structures and cases)")
axs[0].grid(color="#eee", lw=0.6)
r = summ[summ.label > 0].pivot(index="label", columns="contrast", values="vol_pearson_r")[CONTRASTS]
x = np.arange(16); wd = 0.27
for i, c in enumerate(CONTRASTS):
    axs[1].bar(x + (i - 1) * wd, r[c].values, wd * 0.9, color=CCOL[c], label=c)
axs[1].set_xticks(x); axs[1].set_xticklabels([SHORT[l] for l in r.index], rotation=60, ha="right", fontsize=7.5)
axs[1].axhline(0, color="#999", lw=0.8); axs[1].set_ylabel("Pearson r (nxb18 vs NextBrain volume)")
axs[1].set_title("3T: do volumes track NextBrain across subjects?"); axs[1].legend(frameon=False)
axs[1].grid(axis="y", color="#eee", lw=0.6)
plt.tight_layout(); plt.show()
d = REP_CASES["T1w"]
zoom_fig(d, [13, 14], "T1w: hypothalamus (13 gray, 14 white)", margin=10)
zoom_fig(d, [16], "T1w: hippocampal white matter (16)", margin=10)
zoom_fig(d, [15], "T1w: cerebellar other (15)", margin=10)
''')
ws("9")


nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)",
                                                                "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

#!/usr/bin/env python3
"""Write results-visual.ipynb for one label set (execute it afterwards with nbconvert).

Usage:
    python make_notebook.py --labelset supersynth --out-dir .
    jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent

SETUP = '''\
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.colors as mcolors
from IPython.display import display, Markdown
sys.path.insert(0, "{root}")
from common import comparisons, structure_colors, load_seg, image_path, pearson
import nibabel as nib

LABELSET = "{labelset}"
COMP = [c[0] for c in comparisons()]
pairs = pd.read_csv("pairs.csv")
pp = pd.read_csv("per_pair_qc.csv")          # per_pair.csv + registration QC (brain_dice, nmi, qc_pass)
ps = pd.read_csv("per_pair_structure.csv").merge(pp[["comparison", "subject", "qc_pass"]], on=["comparison", "subject"])
psq = ps[ps.qc_pass]                          # pairs passing the registration QC
sc = pd.read_csv("summary_comparison.csv")
st = pd.read_csv("summary_structure.csv")
wide = pd.read_csv("summary_structure_wide.csv")
pd.set_option("display.max_rows", 400, "display.width", 250, "display.precision", 3)
plt.rcParams.update({{"figure.dpi": 90, "font.size": 9}})
print(LABELSET, len(pp), "pairs,", ps.structure.nunique(), "structures")
'''

COUNTS = '''\
display(pd.read_csv("pair_counts.csv", index_col=0).reindex(COMP))
'''

SUMMARY = '''\
cols = ["comparison", "cohort", "n_pairs", "median_brain_dice", "mean_dice_mean", "mean_dice_sd", "mean_dice_min",
        "mean_abs_vol_diff_ml", "mean_rel_vol_diff_pct", "median_icc_over_structures", "median_pearson_r_over_structures"]
display(sc[cols])
'''

BOX = '''\
fig, ax = plt.subplots(figsize=(13, 4))
pos, ticks = 0, []
for c in COMP:
    for coh, col in [("P", "tab:blue"), ("R", "tab:orange"), ("R_qc", "tab:green")]:
        g = pp[(pp.comparison == c) & (pp.cohort == coh[0])]
        v = (g[g.qc_pass] if coh == "R_qc" else g).mean_dice.values
        if len(v):
            ax.boxplot(v, positions=[pos], widths=0.6, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=col, alpha=.4), medianprops=dict(color="k"))
            ax.scatter(np.full(len(v), pos) + np.random.uniform(-.2, .2, len(v)), v, s=6, c=col, zorder=3)
        pos += 1
    ticks.append((pos - 2, c)); pos += 1
ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks], rotation=20)
ax.set_ylabel("per-pair mean Dice over structures"); ax.set_title(f"{LABELSET}: self-consistency per comparison (blue P, orange R all, green R passing QC)")
ax.grid(axis="y", alpha=.3); plt.tight_layout(); plt.show()
'''

HEAT = '''\
def heat(metric, title, vmin, vmax, cmap, rows=None):
    w = wide.set_index("structure")
    m = w[[f"{metric}|{c}" for c in COMP]]
    m.columns = COMP
    if rows is not None:
        m = m.loc[rows]
    fig, ax = plt.subplots(figsize=(11, 0.28 * len(m) + 1.5))
    im = ax.imshow(m.values, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(len(COMP)), COMP, rotation=30, ha="right"); ax.set_yticks(range(len(m)), m.index)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}" if metric != "rel_vol_diff_pct" else f"{v:.0f}", ha="center", va="center", fontsize=7)
    plt.colorbar(im, ax=ax, fraction=.03); ax.set_title(title); plt.tight_layout(); plt.show()

if len(wide) > 40:   # many structures: best and worst 30 by mean Dice
    order = wide.sort_values("dice|mean_over_comparisons", ascending=False).structure
    sel = list(order[:30]) + list(order[-30:])
    note = " (30 best + 30 worst by mean Dice; full table in summary_structure_wide.csv)"
else:
    sel, note = None, ""
heat("dice", f"Mean Dice per structure and comparison{note}", 0.3, 1, "viridis", sel)
heat("icc", f"Volume ICC(A,1) per structure and comparison{note}", 0, 1, "viridis", sel)
heat("rel_vol_diff_pct", f"Mean relative volume difference (%){note}", 0, 50, "magma_r", sel)
'''

DICE_VS_VOL = '''\
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
w = wide
axs[0].scatter(w.mean_volume_ml, w["dice|mean_over_comparisons"], s=12)
axs[0].set_xscale("log"); axs[0].set_xlabel("mean structure volume (ml, log)"); axs[0].set_ylabel("mean Dice over comparisons")
axs[0].set_title("Dice vs structure size"); axs[0].grid(alpha=.3)
axs[1].scatter(w.mean_volume_ml, w["icc|mean_over_comparisons"], s=12, c="tab:green")
axs[1].set_xscale("log"); axs[1].set_xlabel("mean structure volume (ml, log)"); axs[1].set_ylabel("mean volume ICC over comparisons")
axs[1].set_title("Volume ICC vs structure size"); axs[1].grid(alpha=.3)
if len(w) <= 40:
    for _, r in w.iterrows():
        axs[0].annotate(r.structure, (r.mean_volume_ml, r["dice|mean_over_comparisons"]), fontsize=7)
plt.tight_layout(); plt.show()
'''

RANK = '''\
cols = ["structure", "mean_volume_ml", "dice|mean_over_comparisons", "dice|min_over_comparisons",
        "icc|mean_over_comparisons", "rel_vol_diff_pct|mean_over_comparisons"]
n = 25 if len(wide) > 40 else len(wide)
ranked = wide.sort_values("dice|mean_over_comparisons", ascending=False)
display(Markdown(f"**Most consistent {n} structures**")); display(ranked[cols].head(n))
if len(wide) > 40:
    display(Markdown(f"**Least consistent {n} structures**")); display(ranked[cols].tail(n))
'''

DICE_BOX = '''\
# per-structure Dice distributions per comparison (cohort all)
if len(wide) > 40:
    order = wide.sort_values("dice|mean_over_comparisons", ascending=False).structure
    sel = list(order[:12]) + list(order[-12:])
else:
    sel = list(wide.sort_values("dice|mean_over_comparisons", ascending=False).structure)
fig, ax = plt.subplots(figsize=(14, 5))
cmap = plt.get_cmap("tab10")
k = len(COMP)
for j, c in enumerate(COMP):
    data = [psq[(psq.comparison == c) & (psq.structure == s)].dice.values for s in sel]
    pos = np.arange(len(sel)) * (k + 2) + j
    ax.boxplot(data, positions=pos, widths=.8, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor=cmap(j), alpha=.6), medianprops=dict(color="k"))
ax.set_xticks(np.arange(len(sel)) * (k + 2) + k / 2, sel, rotation=60, ha="right")
ax.legend([plt.Rectangle((0, 0), 1, 1, fc=cmap(j), alpha=.6) for j in range(k)], COMP, ncol=3, fontsize=7)
ax.set_ylabel("Dice"); ax.grid(axis="y", alpha=.3); ax.set_title("Per-structure Dice per comparison")
plt.tight_layout(); plt.show()
'''

VOL_SCATTER = '''\
# volume agreement across subjects: A vs B, coloured by comparison
if len(wide) > 40:
    big = wide[wide.mean_volume_ml > 0.1].sort_values("icc|mean_over_comparisons", ascending=False).structure
    sel = list(big[:8]) + list(big[-8:])
else:
    sel = list(wide.structure)   # table order
nc = 4; nr = int(np.ceil(len(sel) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(14, 3.2 * nr))
cmap = plt.get_cmap("tab10")
for ax, s in zip(axs.ravel(), sel):
    d = psq[psq.structure == s]
    for j, c in enumerate(COMP):
        e = d[d.comparison == c]
        ax.scatter(e.vol_a_ml, e.vol_b_ml, s=5, color=cmap(j), alpha=.6, label=c)
    lo, hi = d[["vol_a_ml", "vol_b_ml"]].min().min(), d[["vol_a_ml", "vol_b_ml"]].max().max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=.8)
    ic = wide.set_index("structure").loc[s, "icc|mean_over_comparisons"]
    ax.set_title(f"{s[:38]}\\nmean ICC {ic:.2f}", fontsize=8); ax.tick_params(labelsize=7)
for ax in axs.ravel()[len(sel):]:
    ax.axis("off")
axs.ravel()[0].legend(fontsize=6, markerscale=2)
fig.supxlabel("volume A (ml)"); fig.supylabel("volume B (ml)"); plt.tight_layout(); plt.show()
'''

BIAS = '''\
# systematic volume bias (B - A) for the across-field comparisons, relative to mean volume (cohort P)
af = st[(st.cohort == "P") & st.comparison.str.contains("3T vs 7T")].copy()
af["bias_pct"] = 100 * af.vol_diff_ml_mean / ((af.vol_a_ml_mean + af.vol_b_ml_mean) / 2)
b = af.pivot_table(index="structure", columns="comparison", values="bias_pct")
b = b.reindex([s for s in wide.structure if s in b.index]) if len(b) <= 40 else b.loc[b.abs().mean(axis=1).sort_values(ascending=False).index]
if len(b) > 40:
    b = b.head(30)
display(Markdown("**Signed volume difference 7T - 3T (% of mean volume)**"))
display(b.round(1))
'''

QC = '''\
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
for coh, col in [("P", "tab:blue"), ("R", "tab:orange")]:
    g = pp[pp.cohort == coh]
    axs[0].scatter(g.brain_dice, g.mean_dice, s=8, c=col, label=coh)
    axs[1].scatter(g.nmi, g.brain_dice, s=8, c=col, label=coh)
thr = pp[pp.cohort == "P"].brain_dice.min()
for ax in axs[:1]:
    ax.axvline(thr, ls="--", c="k", lw=.8)
axs[1].axhline(thr, ls="--", c="k", lw=.8)
axs[0].set_xlabel("brain-mask Dice (registration proxy)"); axs[0].set_ylabel("per-pair mean Dice")
axs[1].set_xlabel("image NMI (independent of the segmentations)"); axs[1].set_ylabel("brain-mask Dice")
axs[0].set_title(f"r = {np.corrcoef(pp.brain_dice, pp.mean_dice)[0, 1]:.2f}; lowest P brain Dice = {thr:.3f}")
for ax in axs: ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()
q = pp.groupby(["comparison", "cohort"], sort=False).agg(n=("qc_pass", "size"), qc_pass=("qc_pass", "sum"),
                                                     brain_dice_min=("brain_dice", "min"), brain_dice_median=("brain_dice", "median"))
display(q)
'''

EXAMPLES_FUNC = '''\
def slices(task):
    """Load image + both relabelled segs of a pair and return 3 orthogonal slices of each."""
    r, mode = task
    a, _ = load_seg(r["subject"], r["field_a"], r["contrast_a"], LABELSET)
    b, _ = load_seg(r["subject"], r["field_b"], r["contrast_b"], LABELSET)
    img = np.asarray(nib.load(image_path(r["subject"], r["field_a"], r["contrast_a"])).dataobj, dtype=np.float32)
    dis = (a != b) & ((a > 0) | (b > 0))
    if mode == "worst" and dis.any():   # slice with the most disagreement along each axis
        idx = [int(np.argmax(dis.sum(axis=tuple(k for k in range(3) if k != ax)))) for ax in range(3)]
    else:                               # centre of the brain
        idx = [int(round(v)) for v in np.argwhere(a > 0).mean(axis=0)]
    fg = img[a > 0]
    lo, hi = np.percentile(fg, [1, 99.5]) if fg.size else (img.min(), img.max())
    out = []
    for ax, k in enumerate(idx):
        sl = lambda v: np.rot90(np.take(v, k, axis=ax))
        out.append((ax, k, sl(img), sl(a), sl(b), sl(dis)))
    return r, mode, (lo, hi), out

col = structure_colors(LABELSET)
K = max(int(ps.label.max()), max(col)) + 1
lut = np.zeros((K, 4)); lut[:, 3] = 1
for l, h in col.items():
    if l < K: lut[l, :3] = mcolors.to_rgb(h)
lut[0] = (0, 0, 0, 1)

def show(res):
    r, mode, (lo, hi), out = res
    fig, axs = plt.subplots(3, 4, figsize=(12, 9.5))
    for row, (ax_i, k, im, a, b, dis) in enumerate(out):
        axs[row, 0].imshow(im, cmap="gray", vmin=lo, vmax=hi)
        axs[row, 1].imshow(lut[np.clip(a, 0, K - 1)], interpolation="nearest")
        axs[row, 2].imshow(lut[np.clip(b, 0, K - 1)], interpolation="nearest")
        axs[row, 3].imshow(im, cmap="gray", vmin=lo, vmax=hi)
        axs[row, 3].imshow(np.ma.masked_where(~dis, dis), cmap=mcolors.ListedColormap(["red"]), alpha=.8, interpolation="nearest")
        axs[row, 0].set_ylabel(["sagittal", "coronal", "axial"][ax_i] + f" {k}")
    for j, t in enumerate([f"image {r['field_a']} {r['contrast_a']}", f"seg A {r['field_a']} {r['contrast_a']}",
                           f"seg B {r['field_b']} {r['contrast_b']}", "disagreement (A ≠ B)"]):
        axs[0, j].set_title(t)
    for a_ in axs.ravel():
        a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle(f"{r['comparison']} | {mode} pair | brain-mask Dice {r['brain_dice']:.3f} | {r['subject']} ({r['cohort']}) | mean Dice {r['mean_dice']:.3f}", fontsize=12)
    plt.tight_layout(); plt.show()

# typical = per-pair mean Dice closest to the median of the comparison; worst = lowest
tasks = []
for c in COMP:
    g = pp[(pp.comparison == c) & pp.qc_pass]
    typ = g.iloc[(g.mean_dice - g.mean_dice.median()).abs().argmin()]
    worst = g.loc[g.mean_dice.idxmin()]
    tasks += [(typ.to_dict(), "typical"), (worst.to_dict(), "worst")]
bad = pp.loc[pp.brain_dice.idxmin()]          # worst registration: what a QC failure looks like
tasks.append(({**bad.to_dict(), "comparison": "QC failure"}, "worst"))
with ProcessPoolExecutor(len(tasks)) as ex:
    results = list(ex.map(slices, tasks))
display(pd.DataFrame([dict(comparison=t[0]["comparison"], mode=t[1], subject=t[0]["subject"], cohort=t[0]["cohort"],
                           mean_dice=t[0]["mean_dice"]) for t in tasks]))
'''


def build(labelset):
    nb = nbf.v4.new_notebook()
    C = nbf.v4.new_code_cell
    M = nbf.v4.new_markdown_cell
    nice = "all SuperSynth brain structures (hemispheres combined)"
    cells = [
        M(f"# SuperSynth self-consistency on MRIxFields: {nice}\n\n"
          "Same-subject pairs of SuperSynth segmentations (0.5 mm release grid, hemispheres combined, non-brain labels excluded): across contrasts at "
          "3T and 7T, and across fields (3T vs 7T) for each contrast. Cohorts: **P** = prospective (sub-P, 20 subjects), "
          "**R** = retrospective (sub-R, single session, only across contrasts). Tables come from `compute_pairs.py` / "
          "`summarize.py` (see `run.sh`). Mean Dice = unweighted mean over the structures present in A or B. "
          "ICC = ICC(A,1), absolute agreement of the volumes across subjects."),
        C(SETUP.format(root=ROOT, labelset=labelset)),
        M("## Pairs per comparison"), C(COUNTS),
        M("## Registration QC\n\nThe pairs are assumed co-registered, but some retrospective images are not aligned with the "
          "other contrasts of their subject (see the *QC failure* example at the end). The brain-mask Dice between A and B "
          "tracks the per-pair mean Dice closely, and an image-based NMI (independent of the segmentations) agrees with it for "
          "the gross failures. A pair passes QC if (1) its SuperSynth brain-mask Dice is >= the lowest value of any "
          "prospective (known co-registered) pair (dashed line) and (2) the FastNextBrain brain-mask Dice of the same "
          "images is >= 0.92 (as in the FastNextBrain evaluation; the sharper 0.5 mm FastNextBrain mask catches "
          "misregistrations the smoother SuperSynth mask misses). **R_qc** = retrospective pairs passing QC; structure-level plots use P + R_qc."), C(QC),
        M("## Summary per comparison and cohort"), C(SUMMARY),
        M("## Per-pair mean Dice"), C(BOX),
        M("## Per-structure consistency"), C(HEAT), C(DICE_VS_VOL), C(RANK), C(DICE_BOX),
        M("## Volume agreement across subjects"), C(VOL_SCATTER), C(BIAS),
        M("## Visual examples\n\nFor every comparison: the *typical* pair (per-pair mean Dice closest to the median) at the "
          "centre of the brain, and the *worst* pair at the slices with most disagreement. Columns: image A | seg A | seg B | "
          "voxels where the labels differ (red). Last: the pair with the worst registration (QC failure), for reference."),
        C(EXAMPLES_FUNC),
    ]
    for c in [c[0] for c in __import__("common").comparisons()] + ["QC failure"]:
        cells.append(M(f"### {c}"))
        cells.append(C(f'for res in results:\n    if res[0]["comparison"] == "{c}":\n        show(res)'))
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labelset", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    path = Path(args.out_dir) / "results-visual.ipynb"
    nbf.write(build(args.labelset), path)
    print("wrote", path)


if __name__ == "__main__":
    main()

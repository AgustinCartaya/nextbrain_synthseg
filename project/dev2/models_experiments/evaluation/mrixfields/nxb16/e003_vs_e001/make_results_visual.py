"""Write results-visual.ipynb (next to this file): the four methods in the nxb16 space against NextBrain, side by side,
and their ranking. Visual check of results-summary.md.

Methods: e001 nxb16 and e003 nxb18, each as complete_ens5 (whole image, 5-fold ensemble) and hemis_fold0 (fold 0 per
hemisphere, merged). All four scored on the same 16 nxb16 structures against NextBrain (948 cases).
Needs: results/ of rank.py (run.sh) and the predictions of the four methods.
Image rows: image | NextBrain | e001 complete | e001 hemis | e003 complete | e003 hemis
(e003 also predicts 17 ventricles / 18 CSF; they are shown, and count as "not that structure" in the scores).
The "What we see" texts come from what-we-see.md (sections "## <k>") in this folder.

    python make_results_visual.py
    jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb   (env nxb, from this folder)
Written 2026-11-27.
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
# e001 (nxb16) vs e003 (nxb18), whole image vs per hemisphere: four methods against NextBrain on MRIxFields

| method | model | input | folds |
|---|---|---|---|
| `e001_complete` | e001 nxb16 | whole image | ensemble of 5 |
| `e001_hemis` | e001 nxb16 | each hemisphere, merged | fold 0 |
| `e003_complete` | e003 nxb18 (nxb16 + ventricles + CSF) | whole image | ensemble of 5 |
| `e003_hemis` | e003 nxb18 | each hemisphere (skull-stripped), merged | fold 0 |

All four are scored on the **same 16 nxb16 structures** against NextBrain, paired per case (948 cases: 3T and 7T,
T1w / FLAIR / T2w). Numbers: `results/rank_nxb16_*.csv` (`run.sh`, `evaluation/code/rank.py`). Each evaluation alone:
`experiments/nnunet/<exp>/evaluation/mrixfields/nextbrain_<space>/<variant>/`; variant vs variant in more detail:
`experiments/nnunet/<exp>/evaluation/mrixfields/nextbrain_<space>/_comparisons/`.

- "Conditions" = the six contrast × field combinations; the ranking gives each condition the same weight.
- Rank per case: 1 = highest mean Dice of the 16 structures among the four methods in that case.
- ⚠ NextBrain is an automatic reference; "better" means "agrees more with NextBrain".
- Kernel: conda env `nxb`.
""")

code(r'''
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.patches import Patch
from IPython.display import display

HERE = Path.cwd()                      # models_experiments/evaluation/mrixfields/nxb16/e003_vs_e001
ME = HERE.parents[3]                   # models_experiments
RES = HERE / "results"; P = "rank_nxb16_"
TEST = ME / "data/real/mrixfields"
CACHE = TEST / "gt/nextbrain/nxb16"; IMG = TEST / "images/complete"
EXPD = ME / "experiments/nnunet"
M = ["e001_complete", "e001_hemis", "e003_complete", "e003_hemis"]
PRED = {"e001_complete": EXPD / "e001_nxb16_synth-fixed-nxb16_resencM/predictions/mrixfields/complete_ens5",
        "e001_hemis": EXPD / "e001_nxb16_synth-fixed-nxb16_resencM/predictions/mrixfields/hemis_fold0",
        "e003_complete": EXPD / "e003_nxb18_synth-fixed-nxb18_resencM/predictions/mrixfields/complete_ens5",
        "e003_hemis": EXPD / "e003_nxb18_synth-fixed-nxb18_resencM/predictions/mrixfields/hemis_fold0"}
MCOL = {"e001_complete": "#9db4d6", "e001_hemis": "#2a5ea8", "e003_complete": "#f2b48a", "e003_hemis": "#c4481a"}
CONTRASTS = ["T1w", "FLAIR", "T2w"]; FIELDS = ["3T", "7T"]
COLS = [(c, f) for c in CONTRASTS for f in FIELDS]
assert (ME / "registry").is_dir() and all(p.exists() for p in PRED.values()), "run from this folder"

rank = pd.read_csv(RES / f"{P}ranking.csv")
cf = pd.read_csv(RES / f"{P}contrast-field.csv")
cfg = pd.read_csv(RES / f"{P}contrast-field_group.csv")
pw = pd.read_csv(RES / f"{P}pairwise.csv")
fr = pd.read_csv(RES / f"{P}friedman.csv")
pcm = pd.read_csv(RES / f"{P}per-case_mean.csv")
pc = pd.read_csv(RES / f"{P}per-case.csv")
cf0 = cf[cf.label == 0].set_index(["contrast", "field"]).loc[COLS]
cf16 = cf[cf.label > 0]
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
print(pcm.groupby(["field", "contrast"]).size().unstack())
''')

code(r'''
# ---------- image helpers ----------
canon = nib.as_closest_canonical
def take(vol, axis, idx): return np.rot90(np.take(vol, idx, axis=axis))
def centroid(mask): return [int(round(c)) for c in np.argwhere(mask).mean(0)]
def crop_box(mask, axis, margin_mm=5, zooms=(0.5,) * 3):
    proj = np.rot90(mask.any(axis=axis)); r, c = np.where(proj)
    other = [a for a in range(3) if a != axis]
    mr, mc = int(margin_mm / zooms[other[1]]), int(margin_mm / zooms[other[0]])
    return (max(r.min() - mr, 0), r.max() + mr, max(c.min() - mc, 0), c.max() + mc)

def load_all(case):
    contrast = case.rsplit("_", 1)[1]; fld = case.split("_ses-")[1].split("_")[0]
    im = canon(nib.load(IMG / contrast / fld / f"{case}_0000.nii.gz"))
    d = dict(contrast=contrast, case=case, zooms=im.header.get_zooms()[:3], img=np.asanyarray(im.dataobj).astype(np.float32),
             gt=np.asanyarray(canon(nib.load(CACHE / contrast / fld / f"{case}_0000.nii.gz")).dataobj).astype(np.uint8))
    for m in M:
        d[m] = np.asanyarray(canon(nib.load(PRED[m] / contrast / fld / f"{case}.nii.gz")).dataobj).astype(np.uint8)
    d["lo"], d["hi"] = np.percentile(d["img"][d["gt"] > 0], [1, 99.5])
    return d

def show_all(d, title="", labels=None, margin=5, axes=(2, 1, 0)):
    """image | NextBrain | the four methods (mean Dice of the case in the titles); whole brain or crop around `labels`"""
    q = pcm.set_index("case").loc[d["case"]]
    m = d["gt"] > 0 if labels is None else np.isin(d["gt"], labels)
    cen = centroid(m)
    fig, axs = plt.subplots(len(axes), 6, figsize=(19, 3.3 * len(axes)), squeeze=False)
    for row, axis in enumerate(axes):
        b = crop_box(m, axis, margin, d["zooms"]); sl = (slice(b[0], b[1]), slice(b[2], b[3]))
        im = take(d["img"], axis, cen[axis])[sl]
        for a, key in zip(axs[row], [None, "gt"] + M):
            a.imshow(im, cmap="gray", vmin=d["lo"], vmax=d["hi"], interpolation="none"); a.set_xticks([]); a.set_yticks([])
            if key:
                a.imshow(np.ma.masked_equal(take(d[key], axis, cen[axis])[sl], 0), cmap=LAB_CMAP, norm=LAB_NORM,
                         alpha=0.55, interpolation="none")
            if row == 0:
                a.set_title(d["case"] if key is None else "NextBrain → nxb16" if key == "gt"
                            else f"{key}  {q[f'dice_{key}']:.3f}", fontsize=8.5,
                            color="#222" if key in (None, "gt") else MCOL[key], fontweight="bold" if key in M else None)
    fig.suptitle(title, y=1.0)
    fig.legend(handles=[Patch(color=LAB_COLORS[l], label=f"{l} {SHORT[l]}") for l in range(1, 19)],
               loc="lower center", ncol=9, frameon=False, fontsize=7.5)
    plt.tight_layout(rect=(0, 0.06 if len(axes) > 1 else 0.12, 1, 1)); plt.show()
''')

md("""
## 1. Ranking

`results/rank_nxb16_ranking.csv`: mean of the six condition means (equal weight per condition), the worst condition,
the 5th percentile of the per-case Dice over all cases, the mean rank per case, how many cases / conditions /
structure × condition cells each method wins.
""")

code(r'''
display(rank.drop(columns="spec").set_index("position").round(3))
fig, axs = plt.subplots(1, 2, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
x = np.arange(len(COLS)); w = 0.2
for i, m in enumerate(M):
    axs[0].bar(x + (i - 1.5) * w, cf0[f"dice_{m}"], w * 0.92, color=MCOL[m], label=m)
    axs[0].errorbar(x + (i - 1.5) * w, cf0[f"dice_p5_{m}"], fmt="_", color="#333", ms=9, mew=1.4)
axs[0].set_xticks(x); axs[0].set_xticklabels([f"{c}\n{f}" for c, f in COLS]); axs[0].set_ylim(0.35, 0.7)
axs[0].set_ylabel("mean Dice of 16 structures"); axs[0].legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
axs[0].set_title("bar = mean over cases, dash = 5th percentile of the cases"); axs[0].grid(axis="y", color="#eee")
R = pcm[[f"rank_{m}" for m in M]].round().astype(int)
bottom = np.zeros(len(M))
for k, col in zip(range(1, 5), ["#1a7f37", "#8ccf7e", "#f3c26b", "#d9534f"]):
    v = np.array([(R[f"rank_{m}"] == k).mean() * 100 for m in M])
    axs[1].barh(M, v, left=bottom, color=col, label=f"rank {k}"); bottom += v
axs[1].invert_yaxis(); axs[1].set_xlabel("% of the 948 cases"); axs[1].legend(frameon=False, fontsize=7.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.35))
axs[1].set_title("rank of each method per case (1 = best of the four)")
plt.tight_layout(); plt.show()
''')
ws("1")

md("""
## 2. Per-case distributions and pairwise tests

Left: per-case mean Dice of each method, per condition. Right: paired difference (row − column) of the mean Dice per
condition; ✱ = Holm-adjusted Wilcoxon p < 0.01 (six pairs per condition). Friedman p (are the four different at all)
in the table.
""")

code(r'''
display(fr.set_index(["contrast", "field"]).loc[COLS].assign(friedman_p=lambda t: t.friedman_p.map("{:.0e}".format)))
fig, ax = plt.subplots(figsize=(15, 4.2)); rng = np.random.default_rng(0)
for j, (c, f) in enumerate(COLS):
    q = pcm[(pcm.contrast == c) & (pcm.field == f)]
    for i, m in enumerate(M):
        xx = j + (i - 1.5) * 0.2
        ax.scatter(xx + rng.uniform(-0.06, 0.06, len(q)), q[f"dice_{m}"], s=5, color=MCOL[m], alpha=0.5, edgecolor="none")
        ax.plot([xx - 0.08, xx + 0.08], [q[f"dice_{m}"].median()] * 2, color="#222", lw=1.8)
ax.set_xticks(range(len(COLS))); ax.set_xticklabels([f"{c} {f}" for c, f in COLS]); ax.set_ylabel("per-case mean Dice")
ax.legend(handles=[Patch(color=MCOL[m], label=m) for m in M], frameon=False, ncol=4, fontsize=8, loc="lower left")
ax.grid(axis="y", color="#eee"); ax.set_title("per case; bar = median"); plt.tight_layout(); plt.show()

fig, axs = plt.subplots(1, 6, figsize=(19, 3.4))
for a, (c, f) in zip(axs, COLS):
    D = np.zeros((4, 4)); S = np.zeros((4, 4), bool)
    for r in pw[(pw.contrast == c) & (pw.field == f)].itertuples():
        i, j = M.index(r.a), M.index(r.b)
        D[j, i], D[i, j] = r.dice_diff_mean, -r.dice_diff_mean; S[i, j] = S[j, i] = r.p_holm < 0.01
    a.imshow(D, cmap="RdBu", norm=TwoSlopeNorm(0, -0.12, 0.12))
    for (i, j), v in np.ndenumerate(D):
        if i != j: a.text(j, i, f"{v:+.3f}{'✱' if S[i, j] else ''}", ha="center", va="center", fontsize=6.8)
    a.set_xticks(range(4)); a.set_xticklabels([m.replace("_", "\n") for m in M], fontsize=7)
    a.set_yticks(range(4)); a.set_yticklabels(M if a is axs[0] else [], fontsize=7); a.set_title(f"{c} {f}")
fig.suptitle("mean paired Δ Dice, row − column (blue = row better)"); plt.tight_layout(); plt.show()
''')
ws("2")

md("""
## 3. Per structure

Left: which method has the highest mean Dice for each structure and condition (cell color = method, text = its Dice
and its margin over the second best). Right: Δ Dice of each method vs `e001_complete` (the starting point), per
structure, mean over the six conditions.
""")

code(r'''
W = cf16.set_index(["label", "contrast", "field"])
best = W[[f"dice_{m}" for m in M]].idxmax(axis=1).str[5:].unstack(["contrast", "field"])[COLS]
top2 = W[[f"dice_{m}" for m in M]].apply(lambda r: np.sort(r.values)[::-1][:2], axis=1)
fig, axs = plt.subplots(1, 2, figsize=(17, 6.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
grid = best.apply(lambda s: s.map(M.index)).values
axs[0].imshow(grid, cmap=ListedColormap([MCOL[m] for m in M]), vmin=-0.5, vmax=3.5, aspect="auto")
for (r, cc), _ in np.ndenumerate(grid):
    lab = best.index[r]; c, f = COLS[cc]; t = top2.loc[(lab, c, f)]
    axs[0].text(cc, r, f"{t[0]:.2f} (+{t[0] - t[1]:.2f})", ha="center", va="center", fontsize=7)
axs[0].set_xticks(range(6)); axs[0].set_xticklabels([f"{c}\n{f}" for c, f in COLS])
axs[0].set_yticks(range(16)); axs[0].set_yticklabels([f"{l} {SHORT[l]}" for l in best.index])
axs[0].set_title("best method per structure (Dice of the best, + margin over the 2nd)")
axs[0].legend(handles=[Patch(color=MCOL[m], label=m) for m in M], frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.07))
Dm = pd.DataFrame({m: (W[f"dice_{m}"] - W["dice_e001_complete"]).groupby("label").mean() for m in M[1:]})
im = axs[1].imshow(Dm.values, cmap="RdBu", norm=TwoSlopeNorm(0, -0.2, 0.2), aspect="auto")
for (r, cc), v in np.ndenumerate(Dm.values):
    axs[1].text(cc, r, f"{v:+.3f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 0.13 else "#222")
axs[1].set_xticks(range(3)); axs[1].set_xticklabels(Dm.columns); axs[1].set_yticks(range(16)); axs[1].set_yticklabels([])
axs[1].set_title("Δ Dice vs e001_complete (mean of 6 conditions)"); fig.colorbar(im, ax=axs[1], shrink=0.6)
plt.tight_layout(); plt.show()
print("cells won per method:", best.stack(["contrast", "field"]).value_counts().to_dict())
''')
ws("3")

md("""
## 4. Volumes

Median over cases of the absolute relative volume error vs NextBrain, mean over the 16 structures (left, per
condition), and per structure (right, mean of the six conditions). Dice and volume can rank the methods differently.
""")

code(r'''
fig, axs = plt.subplots(1, 2, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
for i, m in enumerate(M):
    axs[0].bar(np.arange(6) + (i - 1.5) * 0.2, cf0[f"abs_rel_vol_err_{m}"], 0.18, color=MCOL[m], label=m)
axs[0].set_xticks(range(6)); axs[0].set_xticklabels([f"{c}\n{f}" for c, f in COLS]); axs[0].set_ylabel("%")
axs[0].set_title("|relative volume error|, mean of the per-structure medians (lower = better)"); axs[0].legend(frameon=False, fontsize=8, ncol=2)
axs[0].grid(axis="y", color="#eee")
V = pd.DataFrame({m: W[f"abs_rel_vol_err_{m}"].groupby("label").mean() for m in M})
im = axs[1].imshow(V.values.clip(0, 150), cmap="Reds", aspect="auto")
for (r, cc), v in np.ndenumerate(V.values):
    axs[1].text(cc, r, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 100 else "#222")
axs[1].set_xticks(range(4)); axs[1].set_xticklabels(M, fontsize=8); axs[1].set_yticks(range(16))
axs[1].set_yticklabels([f"{l} {SHORT[l]}" for l in V.index], fontsize=8); axs[1].set_title("median |rel. vol. error| % per structure")
plt.tight_layout(); plt.show()
display(cf0[[f"abs_rel_vol_err_{m}" for m in M]].round(1))
''')
ws("4")

md("""
## 5. Subgroups and hard cases

Mean Dice per subject group (`sub-P*` = 20 subjects scanned at 3T and 7T, `sub-R*` = the others), the FLAIR 3T
cases where `e003_hemis` is not the best, and the hardest cases (the 10 % lowest of `e001_complete` per condition).
""")

code(r'''
display(cfg.set_index(["contrast", "field", "group"])[[f"dice_{m}" for m in M] + ["n_cases"]].round(3))
nb = pcm[pcm.best != "e003_hemis"]
print(f"cases where e003_hemis is not the best: {len(nb)}"); display(nb.groupby(["contrast", "field", "group", "best"]).size().rename("n"))
hard = pcm[pcm.dice_e001_complete <= pcm.groupby(["contrast", "field"]).dice_e001_complete.transform(lambda s: s.quantile(0.1))]
display(hard.groupby(["contrast", "field"])[[f"dice_{m}" for m in M]].mean().loc[COLS].round(3).assign(n=hard.groupby(["contrast", "field"]).size()))
''')
ws("5")

md("""
## 6. Images: the same subject with the four methods

A `sub-P*` subject close to the `e003_hemis` medians in the three 3T contrasts; whole brain (axial, coronal,
sagittal) and then a crop around the deep gray matter and brainstem (labels 5–14).
""")

code(r'''
h3 = pcm[pcm.field == "3T"]
wide = h3.pivot_table(index="subject", columns="contrast", values="dice_e003_hemis").dropna()
score = (wide[CONTRASTS] - h3.groupby("contrast").dice_e003_hemis.median()[CONTRASTS]).abs().sum(axis=1)
REP = score[score.index.str.startswith("sub-P")].idxmin(); print("representative subject:", REP)
for c in CONTRASTS:
    d = load_all(f"{REP}_ses-3T_{c}")
    show_all(d, f"{c} 3T: whole brain")
    show_all(d, f"{c} 3T: deep gray matter and brainstem", labels=list(range(5, 15)), margin=8, axes=(2, 1))
''')
ws("6")

md("""
## 7. Images: where the methods differ most

(a) the hardest T2w case at 3T and at 7T (lowest `e001_complete`); (b) the FLAIR 3T `sub-P*` case closest to the median
drop of `e003_complete` (the thick-slice brainstem problem); (c) the case where `e003_hemis` loses most against the best
other method; (d) a 7T T1w case close to the 7T medians.
""")

code(r'''
sel = []
for f in FIELDS:
    q = pcm[(pcm.contrast == "T2w") & (pcm.field == f)]; sel.append((q.nsmallest(1, "dice_e001_complete").case.iloc[0], f"(a) hardest T2w {f}"))
q = pcm[(pcm.contrast == "FLAIR") & (pcm.field == "3T") & (pcm.group == "P")].copy()
q["dd"] = q.dice_e003_complete - q.dice_e001_complete
sel.append((q.iloc[(q.dd - q.dd.median()).abs().argsort().iloc[0]].case, "(b) FLAIR 3T sub-P: e003_complete drop"))
o = pcm.copy(); o["loss"] = o[[f"dice_{m}" for m in M[:3]]].max(axis=1) - o.dice_e003_hemis
sel.append((o.nlargest(1, "loss").case.iloc[0], "(c) largest loss of e003_hemis"))
q = pcm[(pcm.contrast == "T1w") & (pcm.field == "7T")]
sel.append((q.iloc[(q.dice_e003_hemis - q.dice_e003_hemis.median()).abs().argsort().iloc[0]].case, "(d) T1w 7T, median"))
for case, t in sel:
    show_all(load_all(case), f"{t}: {case}")
''')
ws("7")

md("""
## 8. Potential: what is left on the table

If one could pick the best of the four methods for every case (oracle, not usable in practice), or the best method
per contrast, how much would the mean Dice go up compared with always using `e003_hemis`?
""")

code(r'''
D = pcm[[f"dice_{m}" for m in M]]
pot = pcm.assign(oracle=D.max(axis=1)).groupby(["contrast", "field"])[["dice_e003_hemis", "oracle"]].mean().loc[COLS]
pot["oracle_gain"] = pot.oracle - pot.dice_e003_hemis
bpc = cf0[[f"dice_{m}" for m in M]].idxmax(axis=1).str[5:]
pot["best_per_condition"] = bpc
# per structure: take, for each structure and condition, the method with the best mean Dice (a label-wise fusion
# would be needed in practice; this is only an upper bound of what fusing the methods per structure could give)
sb = W[[f"dice_{m}" for m in M]].max(axis=1).groupby(["contrast", "field"]).mean()
pot["best_per_structure"] = sb.reindex(pot.index)
pot["structure_gain"] = pot.best_per_structure - pot.dice_e003_hemis
display(pot.round(4))
''')
ws("8")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3 (nxb)", "language": "python"}})
nbf.write(nb, OUT)
print("written", OUT)

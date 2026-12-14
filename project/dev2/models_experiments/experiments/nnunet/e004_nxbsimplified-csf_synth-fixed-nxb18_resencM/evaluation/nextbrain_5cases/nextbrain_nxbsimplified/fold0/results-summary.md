# e004 (fold0) on the 5 NextBrain ex vivo hemispheres vs the manual labels, 231 nxbsimplified structures — evaluation summary

2026-12-10. **Prediction:** e004 (nnU-Net ResEnc M trained on the 233-label nxbsimplified-csf space, images from the
nxb18 intensity tree) fold 0, `predictions/nextbrain_5cases/fold0`: the 5 ex vivo hemisphere images
(`data/real/nextbrain_5cases/images`, 0.2 mm, already hemispheres: no split / merge) resampled to the 0.4 mm training
spacing (cubic), predicted, and the labels brought back to the 0.2 mm image grid by nearest neighbour (resampling outside
nnU-Net: its own export would hold the 233 probabilities at 0.2 mm, up to ~370 GB per case; the down / up round trip
of a mask gives Dice 0.99). Raw label values. 5 / 5 cases, none missing.

**Reference:** the NextBrain **manual** segmentations converted to nxbsimplified
(`data/real/nextbrain_5cases/gt/nextbrain_manual/nxbsimplififed`, same 0.2 mm grid). It has the ventricles but no CSF.
Scored: 231 structures (every nxbsimplified-csf label except background and CSF 24); a predicted CSF voxel counts as
"not that structure".

**Not an independent test set for 4 of the 5 cases.** The training label maps (`nxb-5subj-csf`) were built from these
5 subjects; fold 0 held out template 0 = **case-1** (`splits/5fold-by-template_templates.json`). The label maps of
case-2 … case-5 were used to train fold 0 (through synthetic images; their real images were never seen).

Commands: `run.sh` → leaf script `evaluate_nxbsimplified.py` (flat layout, manual reference, ventricles scored) →
`results/` (evalcommon tables, `summary_held-out.csv`, `summary_train-templates.csv`, `summary_size-group.csv`,
`per-case_csf.csv`, `confusion.npz`), `eval.log`, `meta.json`. Figures: `python make_results_visual.py`, then
execute `results-visual.ipynb` (env `nxb`). Code used: `meta/code-snapshot/` (incl. the prediction `run.sh` /
`resample.py`). Comparison with e005: `evaluation/nextbrain_5cases/nxbsimplififed/e004_hemis_vs_e005_hemis/`.

## 1. Mean Dice over the 231 structures

| case | case-1 (held out) | case-2 | case-3 | case-4 | case-5 | mean ± std | 4 training templates |
|---|---|---|---|---|---|---|---|
| Dice | **0.246** | 0.320 | 0.312 | 0.267 | 0.253 | 0.279 ± 0.034 | 0.288 |

Mean absolute relative volume error 90 % (dominated by the small structures).

## 2. By structure size (`summary_size-group.csv`; mean over structures of the per-structure mean Dice)

| Size (mean reference volume) | n structures | Dice (5 cases) | Dice < 0.1 | case-1 | 4 training templates |
|---|---|---|---|---|---|
| < 0.064 mL | 129 | 0.153 | 53 | 0.117 | 0.162 |
| 0.064–0.64 mL | 84 | 0.400 | 4 | 0.367 | 0.408 |
| > 0.64 mL | 18 | 0.621 | 0 | 0.609 | 0.624 |

Dice follows size (r between log volume and Dice 0.79). Every structure is predicted in at least one case.

## 3. Structures and regions

- Best: putamen 0.895, forebrain WM 0.876, head of caudate 0.795, external pallidum 0.794, cortex 0.782, amygdala
  lateral nucleus 0.766, internal pallidum 0.746, cerebellar WM 0.736, pontine nucleus 0.730, ventricles 0.724.
- Worst (> 0.064 mL): septum pellucidum 0.000, optic nerve 0.001, stratum oriens of rostral CA1 0.057, optic chiasm
  0.072, anterior olfactory nucleus 0.151, fornix 0.152.
- nxb18 regions: pallidum 0.770, cerebellum WM 0.736, ventricles 0.724 … gray thalamus / gray brainstem nuclei 0.230,
  hippocampal WM 0.220, white hypothalamus 0.166, gray hypothalamus 0.133.

## 4. Where the errors go (`confusion.npz`, 5 cases)

| % of reference voxels | same label | same nxb18 region | other region | background | CSF |
|---|---|---|---|---|---|
| volume-weighted | 72.4 | 3.7 | 9.9 | 4.0 | 10.0 |
| mean over structures | 28.2 | 25.7 | 30.5 | 13.5 | 2.0 |

- The definition mismatches seen against automatic NextBrain on MRIxFields mostly disappear: `pons` right on 51 %
  (2–6 % on MRIxFields), dentate nucleus right on 53 %.
- What stays: the reference cerebellar cortex is a salt-and-pepper granular / molecular mix (22.8 / 26.6 mL); the
  model predicts a smooth, molecular-dominated cortex (granular → molecular 61 %). SN compact right on 17 %.
- About a third of the WM-region, hypothalamus and brainstem-nuclei voxels go to background (cut surfaces of the
  hemisphere left unlabeled).

## 5. Ventricles and CSF (`per-case_csf.csv`, `per-case.csv` label 50)

- Ventricles Dice 0.68–0.78; predicted volume larger than the reference in every case (13.1–19.3 vs 9.3–14.8 mL).
- Predicted CSF 54–80 mL per case, 72–91 % of it on labeled reference tissue, mostly cortex (72 % of the CSF voxels):
  CSF in the (partly collapsed) sulci and along the pial surface, where the reference has cortex.

## 6. Images (held-out case-1)

Thalamus: 39 % of the voxels get the same nucleus, 81 % stay in the thalamus. Brainstem: 47 % / 79 %. Hippocampus:
26 % / 73 %; rostral subiculum and CA1 pyramidal layer 0.50, the thin strata and uncal CA2 / CA3 poor.

## Caveats

- 5 cases, fold 0 only; only case-1 is held out. Numbers on case-2 … case-5 are optimistic (their label maps were in
  the training set); the per-structure std over cases is not meaningful with n = 5.
- One image type (ex vivo MRI, 0.2 mm), different from the in vivo MRIxFields images; no per-contrast analysis.
- The reference was converted to nxbsimplified with `libraries/nxb_mappings/nxb_label_filling.py` (labels removed and
  filled), so some borders of the filled labels are not manual.
- Resampling to 0.4 mm and back: thin structures (< 2 voxels at 0.4 mm) are limited by the network resolution.

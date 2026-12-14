# e005 (fold0) on the 5 NextBrain ex vivo hemispheres vs the manual labels, 231 nxbsimplified structures — evaluation summary

2026-12-10. **Prediction:** e005 (nnU-Net ResEnc M trained on the 233-label nxbsimplified-csf space, images from the
nxbsimplified intensity tree) fold 0, `predictions/nextbrain_5cases/fold0`: the 5 ex vivo hemisphere images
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

Commands: `run.sh` → leaf script `evaluate_nxbsimplified.py` (same file as e004's) → `results/` (evalcommon tables,
`summary_held-out.csv`, `summary_train-templates.csv`, `summary_size-group.csv`, `per-case_csf.csv`, `confusion.npz`),
`eval.log`, `meta.json`. Figures: `python make_results_visual.py`, then execute `results-visual.ipynb` (env `nxb`).
Code used: `meta/code-snapshot/` (incl. the prediction `run.sh` / `resample.py`).
Comparison with e004: `evaluation/nextbrain_5cases/nxbsimplififed/e004_hemis_vs_e005_hemis/`.

## 1. Mean Dice over the 231 structures

| case | case-1 (held out) | case-2 | case-3 | case-4 | case-5 | mean ± std | 4 training templates |
|---|---|---|---|---|---|---|---|
| Dice | **0.262** | 0.358 | 0.349 | 0.294 | 0.278 | 0.308 ± 0.043 | 0.320 |

Mean absolute relative volume error 79.5 % (dominated by the small structures). e004: 0.246 on case-1, 0.279 mean.

## 2. By structure size (`summary_size-group.csv`; mean over structures of the per-structure mean Dice)

| Size (mean reference volume) | n structures | Dice (5 cases) | Dice < 0.1 | case-1 | 4 training templates |
|---|---|---|---|---|---|
| < 0.064 mL | 129 | 0.184 | 40 | 0.129 | 0.197 |
| 0.064–0.64 mL | 84 | 0.429 | 3 | 0.390 | 0.439 |
| > 0.64 mL | 18 | 0.637 | 0 | 0.618 | 0.642 |

Dice follows size (r between log volume and Dice 0.78). Every structure is predicted in at least one case.

## 3. Structures and regions

- Best: putamen 0.901, forebrain WM 0.873, cortex 0.822, head of caudate 0.816, external pallidum 0.792, amygdala
  lateral nucleus 0.779, internal pallidum 0.767, pontine nucleus 0.756, accumbens core 0.739, cerebellar WM 0.734.
- Worst (> 0.064 mL): optic nerve 0.000, septum pellucidum 0.008, optic chiasm 0.064, stria medullaris 0.156, stratum
  oriens of rostral CA1 0.177, fornix 0.181; granular layer of the cerebellar cortex 0.207 (22.8 mL).
- nxb18 regions: pallidum 0.780, cerebellum WM 0.734, ventricles 0.708, putamen 0.631, caudate + accumbens 0.597,
  SN + STN + red nucleus 0.474 … white hypothalamus 0.203, gray hypothalamus 0.153.

## 4. Where the errors go (`confusion.npz`, 5 cases)

| % of reference voxels | same label | same nxb18 region | other region | background | CSF |
|---|---|---|---|---|---|
| volume-weighted | 75.7 | 3.7 | 10.1 | 3.9 | 6.6 |
| mean over structures | 31.4 | 26.1 | 28.0 | 13.3 | 1.2 |

- No pons / pontine-nucleus swap here (`pons` right on 55 %), unlike against automatic NextBrain on MRIxFields.
- Cerebellar granular layer → molecular layer 64 % (salt-and-pepper reference, smooth prediction); dentate nucleus →
  cerebellar WM 78 %; SN compact right on 27 %.
- About a third of the WM-region, hypothalamus and brainstem-nuclei voxels go to background (cut surfaces left
  unlabeled).

## 5. Ventricles and CSF (`per-case_csf.csv`, `per-case.csv` label 50)

- Ventricles Dice 0.68–0.76; predicted volume larger than the reference in every case (13.7–22.9 vs 9.3–14.8 mL).
- Predicted CSF 31–64 mL per case (e004 54–80 mL), 67–87 % of it on labeled reference tissue, mostly cortex (66 %).

## 6. Images (held-out case-1)

Thalamus: 41 % of the voxels get the same nucleus, 82 % stay in the thalamus. Brainstem: 48 % / 79 %. Hippocampus:
29 % / 77 %; rostral subiculum 0.56, CA1 pyramidal layer 0.54, uncal CA2 / CA3 and the thin strata poor.

## Caveats

- 5 cases, fold 0 only; only case-1 is held out. Numbers on case-2 … case-5 are optimistic (their label maps were in
  the training set); the per-structure std over cases is not meaningful with n = 5.
- One image type (ex vivo MRI, 0.2 mm), different from the in vivo MRIxFields images.
- The reference was converted to nxbsimplified with `libraries/nxb_mappings/nxb_label_filling.py` (labels removed and
  filled; see the TODO.txt of the reference folder), so some borders of the filled labels are not manual.
- Resampling to 0.4 mm and back: thin structures (< 2 voxels at 0.4 mm) are limited by the network resolution.

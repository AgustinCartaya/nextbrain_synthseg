# e004 (fold0) on synthetic case-0 images of nxb18/v0 vs their GT, 232 nxbsimplified-csf structures — evaluation summary

2026-12-11. **Prediction:** e004 fold 0 on synthetic images of `data/synthetic/nxb-5subj-csf/nxb18/v0` (**e004's own
training data / generator**: nxb18 intensity tree, 19 intensity classes) generated from **template 0 = case-1**,
which fold 0 holds out. `predictions/synthetic/synth-fixed-nxb18/fold0/case-0_first-50/` = links to e004's nnU-Net
fold-0 `validation/` export (made by `predictions/synthetic/synth-fixed-nxb18/make_csv_and_links.py`), label
indices, 0.4 mm.

**Set** (CSV `predictions/synthetic/synth-fixed-nxb18/case-0_first-50.csv`, also used for e005):

| set | images | intensity classes | resolution (mm, largest spacing) | generator contrasts |
|---|---|---|---|---|
| case-0_first-50 | 50 (first 50 case-0 ids, synth_00000–synth_00245) | 19 | 0.40–2.88 | T2 16, PD 13, FLAIR 13, T1 8 |

**Reference:** `labels/nxbsimplified-csf/<id>.nii.gz` (indices, same grid). Scored: 232 structures = every label but
background, including CSF (24) and ventricles (50).

Commands: `run.sh` → leaf script `evaluate_synthetic.py` (same file in e005; from
`../../../synth-tree-nxbsimplified/nextbrain_nxbsimplified/fold0/evaluate_synthetic.py`, changed for the nxb18/v0 data
and the CSV name) → `results/`, `eval.log`, `meta.json`. Figures: `python make_results_visual.py`, then execute
`results-visual.ipynb` (env `nxb`). Code used: `meta/code-snapshot/` (incl. the CSV and `make_csv_and_links.py`).
Same images, e005: `e005_.../evaluation/synthetic/synth-fixed-nxb18/nextbrain_nxbsimplified/fold0`; paired
comparison: `evaluation/synthetic/nxbsimplified_synth-fixed-nxb18/e004_hemis_vs_e005_hemis/`.

## 1. Mean Dice over the 232 structures

| set | Dice (mean ± std over images) | min–max | e005, same images |
|---|---|---|---|
| case-0_first-50 | **0.338** ± 0.035 | 0.268–0.391 | 0.296 |

e004's Dice is higher than e005's (+0.043, on all 50 images). Generator contrast: T1 0.352, T2 0.345, FLAIR 0.341,
PD 0.320. Coarser images have a lower Dice (r −0.46 with the resolution; < 1 mm 0.364, ≥ 1 mm 0.327).

## 2. By structure size (`summary_size-group.csv`)

| Size (mean reference volume) | n / Dice / Dice < 0.1 | e005 Dice |
|---|---|---|
| < 0.064 mL | 138 / 0.210 / 51 | 0.175 |
| 0.064–0.64 mL | 76 / 0.485 / 0 | 0.425 |
| > 0.64 mL | 18 / 0.704 / 0 | 0.673 |

## 3. Structures and regions

- Best: cortex 0.931, forebrain WM 0.923, putamen 0.923, ventricles 0.878, head of caudate 0.877, pontine nucleus
  0.850, internal pallidum 0.833.
- Worst (> 0.064 mL): rostral CA1 oriens 0.150, inferior pulvinar 0.151, uncal CA2 / CA3 0.17–0.20, cerebellar
  granular layer 0.249, fornix 0.272, alveus 0.283.
- nxb18 regions: ventricles 0.878, pallidum 0.815, cerebellum WM 0.780, CSF 0.723 … gray matter 0.252, hippocampal
  WM 0.225.

## 4. Where the errors go (`confusion.npz`)

| % of reference voxels | same label | same nxb18 region | other region | background |
|---|---|---|---|---|
| volume-weighted | 86.7 | 3.6 | 8.9 | 0.9 |
| mean over structures | 37.1 | 34.2 | 26.5 | 2.1 |

- Pons → pontine nucleus 9 % (pons right 61 %), brainstem WM → pontine nucleus 21 % (right 70 %): much less than
  e004 on the nxbsimplified-tree images (37 % / 41 %), so that confusion comes from the unfamiliar intensities.
- Cerebellar granular → molecular layer 68 %; dentate → cerebellar WM 26 %.

## 5. Ventricles and CSF

| | Dice mean (min–max) | volume pred / ref (mL) | e005 |
|---|---|---|---|
| ventricles | 0.878 (0.52–0.93) | 9.41 / 9.24 | 0.874 |
| CSF | 0.723 (0.10–0.94) | 65.5 / 74.6 | 0.716 |

## Caveats

- One template (case-1) only, fold 0 only; the std over images is not a between-subject spread.
- These images come from e004's training generator: the comparison with e005 favours e004 by construction (mirror of
  the nxbsimplified-tree evaluation, which favours e005).
- The 50 images are the first 50 case-0 ids, not a random draw (ids are not ordered by any generator parameter).
- e004's predictions are its nnU-Net validation export; e005's come from `nnUNetv2_predict` (both checkpoint_final,
  mirroring on).
- Mean absolute relative volume error (~157 %) is driven by structures of a few voxels; not reported as a result.

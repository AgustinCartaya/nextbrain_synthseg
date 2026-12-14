# e004 (fold0) on synthetic case-0 images vs their GT, 232 nxbsimplified-csf structures — evaluation summary

2026-12-10. **Prediction:** e004 fold 0 on synthetic images of `data/synthetic/nxb-5subj-csf/nxbsimplified/v0`
generated from **template 0 = case-1**, which fold 0 holds out. e004 was trained on `nxb-5subj-csf/nxb18/v0`: same 5
label maps and same 233-label space, but images from the **nxb18 intensity tree** (19 intensity classes), so these
images (up to 233 classes) are outside its training intensity distribution.
`predictions/synthetic/synth-tree-nxbsimplified/fold0/<set>/` = `nnUNetv2_predict` of `predictions/synthetic/synth-tree-nxbsimplified/run.sh` (checkpoint_final,
mirroring), label indices (e004 and e005 `label_space.json` have the same index ↔ value table), 0.4 mm.

**Sets** (CSVs `predictions/synthetic/synth-tree-nxbsimplified/case-0_<set>.csv`, identical to e005's):

| set | images | intensity classes | resolution (mm, largest spacing) | generator contrasts |
|---|---|---|---|---|
| all_gaussians | 31 | 201–233 | 0.40–0.56 | T1 11, T2 12, PD 4, FLAIR 4 |
| 20l_gaussians | 35 | 12–14 | 2.24–2.98 | T1 8, T2 9, PD 9, FLAIR 9 |

**Reference:** `labels/nxbsimplified-csf/<id>.nii.gz` (indices, same grid). Scored: 232 structures = every label but
background, including CSF (24) and ventricles (50).

Commands: `run.sh` → leaf script `evaluate_synthetic.py` (same file in e005) → `results/`, `eval.log`, `meta.json`.
Figures: `python make_results_visual.py`, then execute `results-visual.ipynb` (env `nxb`). Code used:
`meta/code-snapshot/` (incl. the prediction `run.sh` and the two CSVs).
Same images, e005: `e005_.../evaluation/synthetic/synth-tree-nxbsimplified/nextbrain_nxbsimplified/fold0`.

## 1. Mean Dice over the 232 structures

| set | Dice (mean ± std over images) | min–max | e005, same images |
|---|---|---|---|
| all_gaussians | **0.297** ± 0.019 | 0.258–0.338 | 0.338 |
| 20l_gaussians | **0.276** ± 0.018 | 0.229–0.310 | 0.313 |

The all_gaussians images have the higher Dice (+0.021). e005's Dice is higher than e004's on both sets (+0.041 /
+0.037). Generator contrast: all_gaussians 0.292–0.302; 20l_gaussians T1 0.264, the others 0.278–0.280.

## 2. By structure size (`summary_size-group.csv`)

| Size (mean reference volume) | all_gaussians: n / Dice / Dice < 0.1 | 20l_gaussians: n / Dice / Dice < 0.1 | e005 all / 20l |
|---|---|---|---|
| < 0.064 mL | 143 / 0.179 / 59 | 141 / 0.160 / 66 | 0.213 / 0.187 |
| 0.064–0.64 mL | 71 / 0.438 / 2 | 72 / 0.404 / 2 | 0.491 / 0.457 |
| > 0.64 mL | 18 / 0.681 / 0 | 19 / 0.649 / 0 | 0.728 / 0.694 |

## 3. Structures and regions (all_gaussians)

- Best: cortex 0.948, forebrain WM 0.943, putamen 0.936, head of caudate 0.880, internal pallidum 0.843, ventricles
  0.841, external pallidum 0.811, CSF 0.810, cerebellar WM 0.801, pontine nucleus 0.783.
- Worst (> 0.064 mL): thin hippocampal strata (rostral CA1 oriens 0.060, radiatum 0.100, uncal CA2 0.11–0.15),
  inferior pulvinar 0.146, stria terminalis 0.205, alveus 0.235.
- nxb18 regions: ventricles 0.841, pallidum 0.827, CSF 0.810, cerebellum WM 0.801 … white brainstem nuclei 0.366
  (e005 0.530), gray matter (fine) 0.221, hippocampal WM 0.123.

## 4. Where the errors go (`confusion.npz`)

| % of reference voxels | same label | same nxb18 region | other region | background |
|---|---|---|---|---|
| all_gaussians, volume-weighted | 88.6 | 3.5 | 7.3 | 0.6 |
| all_gaussians, mean over structures | 31.8 | 31.7 | 33.2 | 3.3 |
| 20l_gaussians, volume-weighted | 84.6 | 3.7 | 10.9 | 0.9 |
| 20l_gaussians, mean over structures | 29.6 | 31.5 | 35.4 | 3.5 |

- pons → pontine nucleus 37 % (pons right 39 %), brainstem WM → pontine nucleus 41 % (right 49 %): the same
  confusion as on MRIxFields; e005 has it much less (17 % / 18 %). It is a learned bias of e004, not a difference
  between NextBrain and the training labels.
- Alveus → forebrain WM 34 % (right 24 %); cerebellar granular → molecular layer 66 %; dentate → cerebellar WM 27 %.

## 5. Ventricles and CSF

| | all_gaussians | 20l_gaussians | e005 all / 20l |
|---|---|---|---|
| ventricles Dice | 0.841 (0.34–0.96) | 0.732 (0.21–0.93) | 0.881 / 0.806 |
| CSF Dice | 0.810 (0.53–0.95) | 0.680 (0.34–0.86) | 0.794 / 0.658 |

## 6. all_gaussians vs 20l_gaussians

170 / 232 structures have a higher Dice on all_gaussians (mean +0.022). Largest gaps: deep cerebellar nuclei
(cerebellar other) +0.143, CSF +0.130, ventricles +0.109, pallidum +0.078, putamen +0.073; thalamus unchanged.

## Caveats

- One template (case-1) only, fold 0 only; the std over images is not a between-subject spread.
- These images come from e005's generator setting, not e004's: the comparison with e005 favours e005 by
  construction (e005 sees this intensity model in training). It measures how e004 transfers to many-class images.
- The two sets differ in resolution as well as in the number of intensity classes.
- Mean absolute relative volume error (~165 %) is driven by structures of a few voxels; not reported as a result.

# e005 (fold0) on synthetic case-0 images of nxb18/v0 vs their GT, 232 nxbsimplified-csf structures — evaluation summary

2026-12-11. **Prediction:** e005 fold 0 on synthetic images of `data/synthetic/nxb-5subj-csf/nxb18/v0` generated
from **template 0 = case-1**, which fold 0 holds out. e005 was trained on `nxb-5subj-csf/nxbsimplified/v0`: same 5
label maps and same 233-label space, but images from the **nxbsimplified intensity tree** (up to 233 intensity
classes), so these images (nxb18 tree, 19 classes = e004's training data) are outside its training intensity
distribution. `predictions/synthetic/synth-fixed-nxb18/fold0/case-0_first-50/` = `nnUNetv2_predict` of
`predictions/synthetic/synth-fixed-nxb18/run.sh` (checkpoint_final, mirroring), label indices (e004 and e005
`label_space.json` have the same index ↔ value table), 0.4 mm.

**Set** (CSV `e004_.../predictions/synthetic/synth-fixed-nxb18/case-0_first-50.csv`, same images as e004):

| set | images | intensity classes | resolution (mm, largest spacing) | generator contrasts |
|---|---|---|---|---|
| case-0_first-50 | 50 (first 50 case-0 ids, synth_00000–synth_00245) | 19 | 0.40–2.88 | T2 16, PD 13, FLAIR 13, T1 8 |

**Reference:** `labels/nxbsimplified-csf/<id>.nii.gz` (indices, same grid). Scored: 232 structures = every label but
background, including CSF (24) and ventricles (50).

Commands: `run.sh` → leaf script `evaluate_synthetic.py` (same file in e004) → `results/`, `eval.log`, `meta.json`.
Figures: `python make_results_visual.py`, then execute `results-visual.ipynb` (env `nxb`). Code used:
`meta/code-snapshot/` (incl. the prediction `run.sh` and the CSV).
Same images, e004: `e004_.../evaluation/synthetic/synth-fixed-nxb18/nextbrain_nxbsimplified/fold0`; paired
comparison: `evaluation/synthetic/nxbsimplified_synth-fixed-nxb18/e004_hemis_vs_e005_hemis/`.

## 1. Mean Dice over the 232 structures

| set | Dice (mean ± std over images) | min–max | e004, same images |
|---|---|---|---|
| case-0_first-50 | **0.296** ± 0.020 | 0.228–0.325 | 0.338 |

e004's Dice is higher than e005's (+0.043, on all 50 images). Generator contrast: T1 0.301, T2 0.300, FLAIR 0.298,
PD 0.285. Coarser images have a lower Dice (r −0.32 with the resolution; < 1 mm 0.305, ≥ 1 mm 0.292).

## 2. By structure size (`summary_size-group.csv`)

| Size (mean reference volume) | n / Dice / Dice < 0.1 | e004 Dice |
|---|---|---|
| < 0.064 mL | 138 / 0.175 / 58 | 0.210 |
| 0.064–0.64 mL | 76 / 0.425 / 0 | 0.485 |
| > 0.64 mL | 18 / 0.673 / 0 | 0.704 |

## 3. Structures and regions

- Best: cortex 0.931, forebrain WM 0.923, putamen 0.919, head of caudate 0.882, ventricles 0.874, internal pallidum
  0.799, pontine nucleus 0.784.
- Worst (> 0.064 mL): rostral CA1 radiatum 0.110 / oriens 0.133, diagonal band 0.135, uncal CA2 0.144,
  mammillothalamic tract 0.150, stria terminalis 0.174, alveus 0.187, inferior cerebellar peduncle 0.190.
- nxb18 regions: ventricles 0.874, pallidum 0.782, cerebellum WM 0.776, CSF 0.716 … gray matter 0.229, hippocampal
  WM 0.156; brainstem nuclei gray 0.332 / white 0.370 (e004 0.450 / 0.482).

## 4. Where the errors go (`confusion.npz`)

| % of reference voxels | same label | same nxb18 region | other region | background |
|---|---|---|---|---|
| volume-weighted | 86.3 | 3.6 | 9.1 | 1.0 |
| mean over structures | 32.6 | 33.4 | 31.8 | 2.2 |

- Pons right 48 % (→ superior cerebellar peduncle 18 %, → pontine nucleus 10 %); brainstem WM → pontine nucleus 23 %.
- SN compact right 17 % only (→ brainstem WM 31 %, → midbrain 25 %); dentate → cerebellar WM 41 %.

## 5. Ventricles and CSF

| | Dice mean (min–max) | volume pred / ref (mL) | e004 |
|---|---|---|---|
| ventricles | 0.874 (0.40–0.93) | 9.27 / 9.24 | 0.878 |
| CSF | 0.716 (0.12–0.93) | 64.1 / 74.6 | 0.723 |

## Caveats

- One template (case-1) only, fold 0 only; the std over images is not a between-subject spread.
- These images come from e004's generator setting, not e005's: the comparison with e004 favours e004 by construction
  (e004 sees this intensity model in training). It measures how e005 transfers to few-class (19) images.
- The 50 images are the first 50 case-0 ids, not a random draw.
- Mean absolute relative volume error (~178 %) is driven by structures of a few voxels; not reported as a result.

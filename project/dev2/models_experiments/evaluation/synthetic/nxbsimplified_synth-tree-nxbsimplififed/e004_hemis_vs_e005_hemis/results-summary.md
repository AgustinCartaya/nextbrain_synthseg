# e004 fold0 vs e005 fold0 on the 232 nxbsimplified-csf structures, on synthetic case-0 images (nxbsimplified intensity tree)

**e004** = `e004_nxbsimplified-csf_synth-fixed-nxb18_resencM`, **e005** = `e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM`.
Both are nnU-Net ResEnc M fold 0 trained on the same synthetic label maps (`nxb-5subj-csf`) and the same 233-label
space nxbsimplified-csf; only the training images differ: e004's from the **nxb18** intensity tree (19 classes),
e005's from the **nxbsimplified** tree (every base structure its own intensity).
Test images: `data/synthetic/nxb-5subj-csf/nxbsimplified/v0` from **template 0 = case-1**, held out by fold 0 in both
models (e005's own fold-0 validation images; for e004 a different intensity model than in training).
Reference: their synthetic GT (`labels/nxbsimplified-csf`); scored: 232 structures (every label but background,
incl. CSF and ventricles). Paired image by image. Written 2026-12-10.
The folder name follows the real-data comparisons (`../../../nextbrain_5cases/nxbsimplififed/e004_hemis_vs_e005_hemis/`,
`../../../mrixfields/nxbsimplififed/e004_hemis_vs_e005_hemis/`); here the images are whole synthetic volumes.

| set | images | intensity classes | resolution (mm) | generator contrasts |
|---|---|---|---|---|
| all_gaussians | 31 | 201–233 | 0.40–0.56 | T1 11, T2 12, PD 4, FLAIR 4 |
| 20l_gaussians | 35 | 12–14 | 2.24–2.98 | T1 8, T2 9, PD 9, FLAIR 9 |

**Sign convention: Δ = Dice(e004) − Dice(e005).** Δ < 0 means e005 has the higher Dice, Δ > 0 means e004 has it.
In the text, "e005 higher" / "e004 higher" always names the model with the higher Dice. CSV columns: `dice_diff`,
`dice_diff_mean` = Dice(e004) − Dice(e005); `pct_cases_improved` = % of images with e004 higher;
`n_structures_e004_higher` / `n_structures_e005_higher`, `n_cases_e004_higher` as named.

Inputs: `experiments/nnunet/e00{4,5}_*/evaluation/synthetic/nextbrain_nxbsimplified/fold0/results/` (`per-case.csv`,
`confusion.npz`). Commands: `run.sh` → leaf script `compare_synthetic.py` (from the nextbrain_5cases one; with 31 / 35
images, compare.py's per-structure Wilcoxon over images; group = image set) → `results/compare_synthetic_*.csv` (per
image, per set x structure, per set x generator contrast, per size group, per nxb18 region), `compare.log`,
`meta.json`. Figures: `python make_results_visual.py`, then execute `results-visual.ipynb` (env `nxb`).
Code used: `meta/code-snapshot/`.

## Mean Dice of the 232 structures (paired)

| set | Dice e005 | Dice e004 | Δ = e004 − e005 | images with e005 higher | Wilcoxon p (images) | higher Dice |
|---|---|---|---|---|---|---|
| all_gaussians | 0.338 | 0.297 | −0.041 | 31 / 31 | 9e-10 | e005 |
| 20l_gaussians | 0.313 | 0.276 | −0.037 | 35 / 35 | 6e-11 | e005 |

Per structure: e005 higher on 172 (all_gaussians; 135 with p < 0.05 over images) and 175 (20l_gaussians; 122) of 232
structures; e004 higher on 54 (27) and 51 (26). e005 higher for every generator contrast (Δ −0.034 to −0.047).

## By structure size (per-image mean over the group's structures)

| Size group | all_gaussians: Dice e005 vs e004 (Δ) | structures e005 / e004 higher | 20l_gaussians: Dice e005 vs e004 (Δ) | structures e005 / e004 higher |
|---|---|---|---|---|
| < 0.064 mL | 0.213 vs 0.179 (−0.034) | 97 / 40 | 0.187 vs 0.160 (−0.027) | 96 / 39 |
| 0.064–0.64 mL | 0.491 vs 0.438 (−0.054) | 61 / 10 | 0.457 vs 0.403 (−0.054) | 63 / 9 |
| > 0.64 mL | 0.728 vs 0.681 (−0.048) | 14 / 4 | 0.694 vs 0.649 (−0.045) | 16 / 3 |

e005 has the higher Dice in every size group, on every image but one (20l_gaussians, < 0.064 mL).

## By nxb18 region (Δ = Dice(e004) − Dice(e005); all_gaussians / 20l_gaussians)

| Region (n structures) | Δ | higher Dice | | Region | Δ | higher Dice |
|---|---|---|---|---|---|---|
| White Brainstem nuclei (8) | −0.164 / −0.161 | e005 | | Gray Matter (66) | −0.035 / −0.037 | e005 |
| Hippocampal WM (11) | −0.073 / −0.068 | e005 | | White Matter (9) | −0.035 / −0.029 | e005 |
| SN + STN + RN (6) | −0.070 / −0.083 | e005 | | Pallidum, putamen, hypothalamus | −0.011 to −0.043 | e005 |
| White Thalamus (37) | −0.060 / −0.036 | e005 | | Gray Thalamus (29) | −0.016 / −0.003 | e005 / ≈ equal |
| Gray Brainstem nuclei (14) | −0.045 / −0.060 | e005 | | Cerebellum GM (2), WM (1) | −0.002 to −0.020 | ≈ equal / e005 |
| Caudate + Accumbens (5) | −0.049 / −0.041 | e005 | | CSF (1) | +0.016 / +0.021 | e004 |
| Ventricles (1) | −0.040 / −0.074 | e005 | | Cerebellar Other (4) | +0.027 / −0.027 | e004 / e005 (p > 0.1) |

## Structures with the largest differences (> 0.064 mL, all_gaussians; Dice e005 vs e004)

- **e005 higher:** superior cerebellar peduncle 0.778 vs 0.462, inferior cerebellar peduncle 0.665 vs 0.385, inferior
  olive 0.566 vs 0.300, brainstem WM 0.700 vs 0.460, pons 0.630 vs 0.416, red nucleus 0.644 vs 0.482, CA1 pyramidale
  0.568 vs 0.428, zona incerta 0.541 vs 0.406 (same top list on 20l_gaussians, all p < 0.001).
- **e004 higher:** optic nerve 0.737 vs 0.648, SN compact 0.460 vs 0.405, amygdaloid complex 0.462 vs 0.411, anterior
  pulvinar 0.314 vs 0.264, posterior thalamic nucleus 0.350 vs 0.304 (differences ≤ 0.09).

## Where the errors go (`confusion.npz` of both, all_gaussians)

| % of reference voxels | e005 | e004 |
|---|---|---|
| same label, mean over structures | 37.2 | 31.8 |
| another structure of the same nxb18 region | 31.2 | 31.7 |
| another nxb18 region | 29.6 | 33.2 |
| background | 2.1 | 3.3 |
| same label, volume-weighted | 88.6 | 88.6 |

- pons → pontine nucleus: e004 37 % (pons right 39 %), e005 17 % (right 59 %); brainstem WM → pontine nucleus: e004
  41 %, e005 18 %. Alveus → forebrain WM: e004 34 % (alveus right 24 %), e005 17 % (right 39 %).
- In the image where e005 is most above e004 (synth_00390, Δ −0.074), e004 nearly loses the brainstem white
  structures (superior / inferior cerebellar peduncles 0.07 / 0.04, brainstem WM 0.16, inferior olive 0.05; e005
  0.65–0.79).

## Findings

1. **On synthetic images from e005's intensity model, e005 has the higher Dice than e004 on every one of the 66
   images** (Δ −0.041 on all_gaussians, −0.037 on 20l_gaussians), in every size group and in 16 of 18 regions.
   This is about 1.4 times e005's advantage on the 5 ex vivo hemispheres (−0.029; −0.015 on the held-out case-1),
   and the opposite direction of MRIxFields 7T, where e004 had the higher Dice.
2. **e005's advantage over e004 does not depend on the number of intensity classes:** about the same on
   low-resolution 12–14-class images as on high-resolution 200+-class images. e004 is not helped by the images
   being closer to its own 19-class training intensities (20l_gaussians).
3. **Largest gap: white brainstem structures** (cerebellar peduncles, brainstem WM, pons, inferior olive; Δ ≈ −0.16
   for the region), where e004 often assigns the pons / brainstem WM to the pontine nucleus. On the ex vivo manual
   labels e004 did not do this (pons right on 51 %), so the confusion depends on the image intensities.
4. **e004 has the higher Dice only on CSF** (+0.02) and on a few small structures (optic nerve, SN compact,
   amygdaloid complex, some pulvinar nuclei; ≤ 0.09).
5. Volume-weighted the two models are equal (88.6 % right): the whole difference is in the small and medium
   structures.

## Caveats
- The test images come from e005's generator: e005 has seen this intensity model in training (on other templates),
  e004 has not. The comparison favours e005 by construction and says how e004 transfers to many-class images.
- One template (case-1) and fold 0 only. The images share one label map, so the image-level Wilcoxon tests the
  effect of the random generation (deformation, contrast, resolution, noise), not of subjects; run-to-run training
  variation of each model is also in Δ.
- The two sets differ in resolution as well as in the number of intensity classes.

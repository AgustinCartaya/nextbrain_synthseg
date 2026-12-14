# e004 fold0 vs e005 fold0 on the 232 nxbsimplified-csf structures, on synthetic case-0 images (nxb18 intensity tree)

**e004** = `e004_nxbsimplified-csf_synth-fixed-nxb18_resencM`, **e005** = `e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM`.
Both are nnU-Net ResEnc M fold 0 trained on the same synthetic label maps (`nxb-5subj-csf`) and the same 233-label
space nxbsimplified-csf; only the training images differ: e004's from the **nxb18** intensity tree (19 classes),
e005's from the **nxbsimplified** tree (every base structure its own intensity).
Test images: `data/synthetic/nxb-5subj-csf/nxb18/v0` from **template 0 = case-1**, held out by fold 0 in both models
(e004's own fold-0 validation images; for e005 a different intensity model than in training).
Reference: their synthetic GT (`labels/nxbsimplified-csf`); scored: 232 structures (every label but background,
incl. CSF and ventricles). Paired image by image. Written 2026-12-11.
Mirror of `../../nxbsimplified_synth-tree-nxbsimplififed/e004_hemis_vs_e005_hemis/` (images of e005's generator).
The folder name follows the real-data comparisons; the images are whole synthetic volumes.

| set | images | intensity classes | resolution (mm) | generator contrasts |
|---|---|---|---|---|
| case-0_first-50 | 50 (first 50 case-0 ids) | 19 | 0.40–2.88 | T2 16, PD 13, FLAIR 13, T1 8 |

**Sign convention: Δ = Dice(e004) − Dice(e005).** Δ < 0 means e005 has the higher Dice, Δ > 0 means e004 has it.
In the text, "e005 higher" / "e004 higher" always names the model with the higher Dice. CSV columns: `dice_diff`,
`dice_diff_mean` = Dice(e004) − Dice(e005); `pct_cases_improved` = % of images with e004 higher;
`n_structures_e004_higher` / `n_structures_e005_higher`, `n_cases_e004_higher` as named.

Inputs: `experiments/nnunet/e00{4,5}_*/evaluation/synthetic/synth-fixed-nxb18/nextbrain_nxbsimplified/fold0/results/`
(`per-case.csv`, `confusion.npz`). Commands: `run.sh` → leaf script `compare_synthetic.py` (code identical to the
mirror's; docstring changed) → `results/compare_synthetic_*.csv` (per image, per set x structure, per set x generator
contrast, per size group, per nxb18 region), `compare.log`, `meta.json`. Figures: `python make_results_visual.py`,
then execute `results-visual.ipynb` (env `nxb`). Code used: `meta/code-snapshot/`.

## Mean Dice of the 232 structures (paired)

| set | Dice e005 | Dice e004 | Δ = e004 − e005 | images with e004 higher | Wilcoxon p (images) | higher Dice |
|---|---|---|---|---|---|---|
| case-0_first-50 | 0.296 | 0.338 | +0.043 | 50 / 50 | 2e-15 | e004 |

Per structure: e004 higher on 187 of 232 (140 with p < 0.05 over images), e005 higher on 40 (16). e004 higher for
every generator contrast (Δ +0.035 PD to +0.050 T1). Per-image Δ +0.003 to +0.088.

## By structure size (per-image mean over the group's structures)

| Size group | Dice e005 vs e004 (Δ) | images with e004 higher | structures e004 / e005 higher |
|---|---|---|---|
| < 0.064 mL | 0.175 vs 0.210 (+0.035) | 48 / 50 | 104 / 29 |
| 0.064–0.64 mL | 0.425 vs 0.485 (+0.060) | 50 / 50 | 68 / 8 |
| > 0.64 mL | 0.673 vs 0.704 (+0.030) | 44 / 50 | 15 / 3 |

## By nxb18 region (Δ = Dice(e004) − Dice(e005))

| Region (n structures) | Δ | higher Dice | | Region | Δ | higher Dice |
|---|---|---|---|---|---|---|
| Gray Brainstem nuclei (14) | +0.117 | e004 | | Putamen (4) | +0.050 | e004 |
| Cerebellar Other (4) | +0.112 | e004 | | White Matter (9), White Thalamus (37) | +0.042 / +0.041 | e004 |
| White Brainstem nuclei (8) | +0.112 | e004 | | Caudate + Acc. (5), Gray Thalamus (29), Pallidum (2) | +0.033 to +0.036 | e004 |
| SN + STN + RN (6) | +0.104 | e004 | | Gray Matter (66) | +0.024 | e004 |
| Hippocampal WM (11) | +0.069 | e004 | | Gray hypothalamus (25), CSF | +0.009 / +0.007 | e004 (small) |
| White hypothalamus (7) | +0.067 | e004 | | Ventricles, Cerebellum WM / GM | +0.004 / +0.004 / −0.004 | ≈ equal |

## Structures with the largest differences (> 0.064 mL; Dice e005 vs e004)

- **e004 higher:** inferior cerebellar peduncle 0.190 vs 0.623, inferior olive 0.317 vs 0.661, SN compact 0.229 vs
  0.500, facial nucleus 0.489 vs 0.743, diagonal band 0.135 vs 0.308, mammillothalamic tract 0.150 vs 0.302, pons
  0.466 vs 0.602 (all p < 0.001).
- **e005 higher:** inferior pulvinar 0.227 vs 0.151 (Δ −0.075, p < 0.001); every other structure within 0.02.

## Where the errors go (`confusion.npz` of both)

| % of reference voxels | e005 | e004 |
|---|---|---|
| same label, mean over structures | 32.6 | 37.1 |
| another structure of the same nxb18 region | 33.4 | 34.2 |
| another nxb18 region | 31.8 | 26.5 |
| background | 2.2 | 2.1 |
| same label, volume-weighted | 86.3 | 86.7 |

- Pons right: e004 61 %, e005 48 % (e005 → superior cerebellar peduncle 18 %). SN compact right: e004 50 %, e005
  17 %. Dentate → cerebellar WM: e004 26 %, e005 41 %.
- In the image where e004 is most above e005 (synth_00040, Δ +0.088), e005 loses small brainstem structures
  (inferior olive and solitary tract 0.000, inferior cerebellar peduncle 0.029; e004 0.60–0.70).

## Findings

1. **On synthetic images from e004's intensity model, e004 has the higher Dice than e005 on every one of the 50
   images** (Δ +0.043), in every size group and in 17 of 18 regions (cerebellum GM about equal).
2. **The two synthetic comparisons are mirror images:** each model has the higher Dice by about 0.04 on images of its
   own generator (here e004 +0.043; on the nxbsimplified-tree images e005 +0.041 / +0.037). On synthetic data, then,
   neither training intensity model transfers better than the other. The synthetic results do not rank e004 vs e005
   for real data; the real-data comparisons (ex vivo: e005 higher; MRIxFields 7T: e004 higher) are what count.
3. **Largest gap again in the brainstem and deep cerebellar nuclei** (Δ ≈ +0.11 for gray / white brainstem nuclei,
   SN / STN / RN, cerebellar other), the same regions where e005 had its largest advantage on the nxbsimplified-tree
   images. These small structures depend most on the training intensity model.
4. **CSF, ventricles and the cerebellum are about equal** (|Δ| < 0.01).
5. Volume-weighted the two models are about equal (86.7 % vs 86.3 % right): the difference is in the small and medium
   structures.

## Caveats
- The test images come from e004's generator: e004 has seen this intensity model in training (on other templates),
  e005 has not. The comparison favours e004 by construction and says how e005 transfers to few-class images.
- One template (case-1) and fold 0 only. The images share one label map, so the image-level Wilcoxon tests the
  effect of the random generation (deformation, contrast, resolution, noise), not of subjects; run-to-run training
  variation of each model is also in Δ.
- 50 images = the first 50 case-0 ids, not a random draw. e004's predictions are its nnU-Net validation export, e005's
  come from `nnUNetv2_predict` (both checkpoint_final, mirroring on).

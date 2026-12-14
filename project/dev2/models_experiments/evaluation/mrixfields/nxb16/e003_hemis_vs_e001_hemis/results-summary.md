# e003 nxb18 hemis_fold0 (e003) vs e001 nxb16 hemis_fold0 (e001), against NextBrain

**e001** = nxb16 fold 0 run on each hemisphere image (SuperSynth midsagittal cut) and merged. **e003** = nxb18
(nxb16 + 17 ventricles + 18 CSF) fold 0, same per-hemisphere procedure (non-brain tissue removed, brainstem / ventricles
/ CSF kept on both sides). Both scored on the 16 nxb16 structures against NextBrain mapped to nxb16 (a predicted 17 / 18
counts as "not that structure"), paired case by case (948 cases). Written 2026-11-29, with the same sections as
`experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/_comparisons/hemis_fold0_vs_complete_ens5/`.

Inputs: `experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/hemis_fold0/results/per-case.csv`
and `experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/results/per-case.csv`.
Commands: `run.sh` (`compare.py` → `results/compare_nxb16_*.csv`); figures: `python make_results_visual.py` then
execute `results-visual.ipynb` (env `nxb`). The notebook also writes `results/brainstem_union-e003_vs_e001.csv` (Dice
of labels 11 + 12 together) and `results/caudate_on-background_e003_vs_e001.csv` (mL of NextBrain background labeled
caudate by each, and ventricles / CSF by e003, per case). Four-way ranking with the complete_ens5 variants:
`../e003_vs_e001/`.

## Mean Dice of the 16 structures vs NextBrain (paired)

| Contrast | Field | n | e001 | e003 | Δ mean ± std | e003 better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| FLAIR | 3T | 163 | 0.618 | 0.637 | +0.019 ± 0.015 | 89 % | 2e-23 |
| FLAIR | 7T | 104 | 0.613 | 0.636 | +0.023 ± 0.012 | 100 % | 8e-19 |
| T1w | 3T | 163 | 0.627 | 0.664 | +0.036 ± 0.013 | 100 % | 2e-28 |
| T1w | 7T | 255 | 0.644 | 0.668 | +0.023 ± 0.009 | 100 % | 1e-43 |
| T2w | 3T | 162 | 0.548 | 0.629 | **+0.081 ± 0.031** | **100 %** | 3e-28 |
| T2w | 7T | 101 | 0.552 | 0.620 | **+0.068 ± 0.020** | **100 %** | 3e-18 |

FLAIR 3T `P` / `R`: Δ −0.009 / +0.022 (the 18 cases where e003 is worse are all FLAIR 3T `sub-P*`).
T2w 3T `R` / `P`: 0.539 / 0.617 (e001) → 0.625 / 0.663 (e003).

## Per structure, 3T (mean Dice, e001 → e003)

| # | Structure | FLAIR | T1w | T2w |
|---|---|---|---|---|
| 1 | White Matter | 0.856 → 0.856 | 0.919 → 0.920 | 0.735 → **0.861** |
| 2 | Gray Matter | 0.817 → 0.837 | 0.818 → 0.856 | 0.697 → **0.826** |
| 3 | Cerebellum WM | 0.791 → 0.802 | 0.810 → 0.807 | 0.713 → 0.769 |
| 4 | Cerebellum GM | 0.900 → 0.909 | 0.864 → 0.884 | 0.803 → 0.840 |
| 5 | Caudate + Accumbens | **0.623 → 0.787** | **0.622 → 0.851** | **0.413 → 0.777** |
| 6 | Putamen | 0.813 → 0.832 | 0.851 → 0.860 | 0.773 → 0.831 |
| 7 | White Thalamus | 0.700 → 0.718 | 0.765 → 0.776 | 0.669 → 0.736 |
| 8 | Gray Thalamus | 0.691 → 0.749 | 0.738 → 0.785 | 0.569 → **0.720** |
| 9 | Pallidum | 0.854 → 0.849 | 0.804 → 0.819 | 0.788 → 0.770 |
| 10 | SN + STN + Red Nucleus | 0.690 → 0.664 | 0.561 → 0.571 | 0.642 → 0.658 |
| 11 | Gray Brainstem nuclei | 0.252 → 0.247 | 0.265 → 0.268 | 0.209 → 0.230 |
| 12 | White Brainstem nuclei | 0.560 → 0.545 | 0.582 → 0.562 | 0.608 → 0.565 |
| 13 | Gray Hypothalamus | 0.623 → 0.619 | 0.513 → 0.620 | 0.430 → **0.610** |
| 14 | White Hypothalamus | 0.296 → 0.370 | 0.399 → 0.455 | 0.245 → 0.405 |
| 15 | Cerebellar Other | 0.210 → 0.205 | 0.158 → 0.179 | 0.221 → 0.231 |
| 16 | Hippocampal WM | 0.218 → 0.204 | 0.367 → 0.403 | 0.257 → 0.243 |

Median volume difference vs NextBrain, 3T, e001 → e003 (FLAIR, T1w, T2w): caudate +42 → +0, +60 → +2, +110 → −1 %;
GM +12 → +4, +22 → +11, +43 → +8 %; gray hypothalamus +40 → +44, +94 → +39, +65 → +33 %; white brainstem nuclei
−13 → −29, −22 → −30, −14 → −27 %; gray brainstem nuclei +218 → +260, +238 → +255, +210 → +270 %.
7T: `results-visual.ipynb` section 2.

## Caudate and ventricles (median per case)

| Contrast | Field | caudate Dice e001 → e003 | NextBrain bg labeled caudate, mL, e001 → e003 | bg labeled ventricles by e003, mL |
|---|---|---|---|---|
| T1w | 3T | 0.622 → 0.851 | 5.9 → 0.5 | 25 |
| T1w | 7T | 0.696 → 0.850 | 4.2 → 0.5 | 23 |
| FLAIR | 3T | 0.623 → 0.787 | 4.7 → 0.5 | 22 |
| FLAIR | 7T | 0.622 → 0.753 | 3.6 → 0.4 | 19 |
| T2w | 3T | 0.413 → 0.777 | 13.0 → 0.4 | 25 |
| T2w | 7T | 0.427 → 0.806 | 11.3 → 0.2 | 20 |

## Brainstem as a whole (Dice of labels 11 + 12, ignores gray / white swaps)

| Contrast | 3T e001 → e003 | 7T e001 → e003 |
|---|---|---|
| T1w | 0.826 → 0.835 | 0.825 → 0.836 |
| FLAIR | 0.801 → 0.826 | 0.769 → 0.789 |
| T2w | 0.814 → 0.834 | 0.815 → 0.831 |

## Findings

1. **e003 hemis is better than e001 hemis in every condition and in 930 / 948 cases** (+0.02 to +0.04 on T1w / FLAIR,
   +0.07 / +0.08 on T2w).
2. **The ventricle label fixes the e001 hemis failure**: the frontal horns are no longer labeled caudate (NextBrain
   background as caudate 3.6–13 mL → < 0.6 mL per case), caudate Dice +0.13 to +0.38, caudate volume error ~0 %.
3. **T2w gains everywhere** (WM, GM, cerebellum, deep gray, hypothalamus): e001 filled the (often enlarged) ventricles
   and CSF spaces with tissue labels; e003 labels them 17 / 18. The worst T2w cases of e001 gain +0.10 to +0.19
   (largest gain `sub-R0411` T2w 3T 0.255 → 0.445).
4. **One consistent loss: the brainstem gray / white split.** White brainstem nuclei −0.015 to −0.044 in every
   condition and the gray brainstem nuclei get even larger (already +180–238 % with e001, now +225–270 %); the brainstem
   outline (11 + 12) is slightly better. Smaller losses: SN/STN/RN on FLAIR 3T, pallidum on T2w 3T, hippocampal WM.
5. **FLAIR 3T `sub-P*`** is the only group that gets worse (−0.009; all 18 losing cases): gray hypothalamus −0.11, white
   brainstem nuclei and SN/STN/RN −0.04, WM −0.02. Largest loss `sub-P0005` FLAIR 3T 0.654 → 0.631 (thick-slice FLAIR).

## Caveats
- Besides the label set, the two hemisphere pipelines differ (e003 removes non-brain tissue before prediction), and
  everything else that differs between the e001 and e003 trainings is also in Δ.
- The reference has no ventricle / CSF label: e003's 17 / 18 count as background here, so their own accuracy is not
  measured (vs SuperSynth: `experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/supersynth_ventricles-csf/hemis_fold0/`).
- Both are fold 0 only (no ensemble).

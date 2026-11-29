# nxb18 on MRIxFields: evaluation summary (3T and 7T)

Date: 2026-11-25. nxb18 = the 16 nxb16 structures + ventricles (17) + CSF (18), 5-fold ensemble, no
postprocessing (as nxb16). 948 cases (FLAIR 163 + 104, T1w 163 + 255, T2w 162 + 101); every case has its
prediction and its references, same grid, no resampling, no errors.

Commands (env `nxb`, logs next to each script):
```
python evaluate.py --workers 48                          # -> results/, eval_3T_7T.log
python compare_nxb16.py                                  # -> results/compare_nxb16_*.csv, compare_nxb16.log
python ../supersynth_ventricles_csf/evaluate.py --workers 32   # -> ../supersynth_ventricles_csf/results/
python make_results_visual.py; jupyter nbconvert --to notebook --execute --inplace results_visual.ipynb
```
**Figures:** `results_visual.ipynb` shows every point below on real images (image | NextBrain | nxb16 | nxb18,
and image | SuperSynth vent/CSF | nxb18 vent/CSF).

**References.** NextBrain (automatic, run per contrast) has no ventricle / CSF labels, so the 16 shared
structures are scored against NextBrain mapped to nxb16 (exactly as for nxb16; a predicted 17/18 counts as
"not that structure"), and ventricles / CSF against SuperSynth (ventricles = {4, 5, 14, 15, 43, 44},
CSF = 24). nxb16 numbers: `fixed_tree_training/models/nxb16/evaluation/mrixfields/nextbrain_nxb16/`.

## Answers in short

1. **Better than nxb16?** Yes on T2w (+0.08 to +0.10 mean Dice, *every* T2w case improves), slightly on
   T1w (+0.013 at 3T, +0.002 at 7T) and FLAIR 7T (+0.007). FLAIR 3T unchanged on average (−0.004, p = 0.13),
   but the 20 `sub-P*` FLAIR 3T scans are all worse (−0.038, brainstem; point 4).
2. **T2w ventricle filling fixed?** Yes. T2w caudate volume back to NextBrain's (median 9.2 vs 9.3 mL; nxb16
   20.6 mL), caudate Dice +0.41; worst nxb16 cases `sub-R0411` 0.15 → 0.34, `sub-R0345` 0.23 → 0.44,
   `sub-R0370` 0.27 → 0.45. The enlarged ventricles are labeled as ventricles.
3. **Where does the CSF go?** Mostly where NextBrain has no tissue (80–92 % of the predicted CSF, 83–96 % of the
   ventricles). The part on NextBrain tissue is a thin layer on the cortical and cerebellar surface (border
   shift), and ventricles on periventricular WM (mostly FLAIR). No CSF / ventricles inside deep nuclei; ~1 mL
   of CSF in the brainstem box.

## 1. Mean Dice over the 16 shared structures, paired with nxb16

| Contrast | Field | n | nxb16 | **nxb18** | diff (paired) | cases improved | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| FLAIR | 3T | 163 | 0.611 | **0.606** | −0.004 ± 0.017 | 50 % | 1e-01 |
| FLAIR | 7T | 104 | 0.594 | **0.602** | +0.007 ± 0.013 | 71 % | 5e-07 |
| T1w | 3T | 163 | 0.628 | **0.641** | +0.013 ± 0.011 | 91 % | 2e-23 |
| T1w | 7T | 255 | 0.641 | **0.643** | +0.002 ± 0.009 | 64 % | 3e-06 |
| T2w | 3T | 162 | 0.505 | **0.602** | +0.097 ± 0.035 | 100 % | 2e-28 |
| T2w | 7T | 101 | 0.508 | **0.589** | +0.082 ± 0.024 | 100 % | 3e-18 |

With nxb18 the three contrasts are close (0.59–0.64); with nxb16 T2w was 0.12 below T1w. T2w range over
cases: 0.15–0.64 (nxb16) → 0.34–0.69. By group (`compare_nxb16_contrast_field_group.csv`): T2w improves
for both `R` (+0.10 / +0.09) and `P` (+0.06 / +0.06), so the T2w `R`/`P` gap of nxb16 (0.494 vs 0.585 at 3T)
shrinks to 0.596 vs 0.647.

## 2. Per structure: nxb18 Dice (paired difference to nxb16)

| # | Structure | T1w 3T | T1w 7T | FLAIR 3T | FLAIR 7T | T2w 3T | T2w 7T |
|---|---|---|---|---|---|---|---|
| 1 | White Matter | 0.919 (+0.001) | 0.927 (+0.001) | 0.854 (+0.001) | 0.849 (−0.001) | 0.857 (+0.185) | 0.836 (+0.066) |
| 2 | Gray Matter | 0.856 (+0.042) | 0.854 (+0.013) | 0.839 (+0.025) | 0.806 (+0.019) | 0.828 (+0.111) | 0.798 (+0.085) |
| 3 | Cerebellum WM | 0.820 (+0.005) | 0.802 (−0.012) | 0.804 (+0.002) | 0.716 (−0.006) | 0.769 (+0.028) | 0.746 (+0.019) |
| 4 | Cerebellum GM | 0.889 (+0.027) | 0.870 (+0.004) | 0.913 (+0.011) | 0.859 (+0.003) | 0.859 (+0.029) | 0.858 (+0.045) |
| 5 | Caudate + Accumbens | 0.851 (+0.085) | 0.854 (+0.041) | 0.778 (+0.040) | 0.740 (+0.033) | 0.772 (+0.406) | 0.797 (+0.422) |
| 6 | Putamen | 0.866 (+0.008) | 0.859 (+0.004) | 0.834 (+0.013) | 0.807 (+0.011) | 0.836 (+0.082) | 0.822 (+0.076) |
| 7 | White Thalamus | 0.748 (−0.001) | 0.788 (−0.000) | 0.681 (−0.008) | 0.697 (+0.006) | 0.707 (+0.100) | 0.720 (+0.058) |
| 8 | Gray Thalamus | 0.714 (−0.009) | 0.733 (+0.004) | 0.638 (−0.017) | 0.565 (+0.021) | 0.617 (+0.165) | 0.609 (+0.164) |
| 9 | Pallidum | 0.819 (+0.015) | 0.822 (+0.006) | 0.868 (+0.024) | 0.903 (+0.008) | 0.800 (+0.042) | 0.871 (+0.023) |
| 10 | SN + STN + Red Nucleus | 0.525 (−0.003) | 0.536 (−0.000) | 0.586 (−0.067) | 0.635 (−0.022) | 0.587 (+0.045) | 0.653 (+0.026) |
| 11 | Gray Brainstem nuclei | 0.225 (−0.044) | 0.239 (−0.040) | 0.186 (−0.041) | 0.183 (−0.032) | 0.165 (−0.010) | 0.173 (−0.035) |
| 12 | White Brainstem nuclei | 0.614 (+0.018) | 0.590 (−0.003) | 0.532 (−0.012) | 0.474 (−0.010) | 0.578 (+0.021) | 0.521 (+0.036) |
| 13 | Gray Hypothalamus | 0.606 (+0.017) | 0.612 (+0.036) | 0.583 (−0.006) | 0.547 (+0.014) | 0.561 (+0.142) | 0.532 (+0.187) |
| 14 | White Hypothalamus | 0.315 (+0.028) | 0.267 (−0.001) | 0.217 (+0.006) | 0.163 (+0.102) | 0.244 (+0.191) | 0.159 (+0.143) |
| 15 | Cerebellar Other | 0.092 (+0.008) | 0.169 (−0.017) | 0.193 (−0.008) | 0.402 (−0.016) | 0.219 (+0.047) | 0.062 (+0.021) |
| 16 | Hippocampal WM | 0.398 (+0.011) | 0.369 (−0.001) | 0.197 (−0.032) | 0.277 (−0.014) | 0.229 (−0.038) | 0.273 (−0.028) |

- **T2w:** everything next to the ventricles recovers: caudate, gray thalamus, hypothalamus, WM, GM.
  Median volume error vs NextBrain on T2w 3T: caudate +125 % → −1 %, GM +54 % → +10 %.
- **T1w / FLAIR:** GM +0.01 to +0.04. nxb16's extra rim of cortex is now CSF (T1w 3T GM volume +24 % → +12 %).
- **Losses** (small): gray brainstem nuclei −0.03 to −0.04, SN/STN/RN −0.07 on FLAIR 3T, hippocampal WM
  −0.01 to −0.04. The poorly matched structures of nxb16 stay poor (gray brainstem nuclei, white
  hypothalamus, cerebellar other, hippocampal WM < 0.4); the pons / basis-pontis definition difference
  (NextBrain `pons` → nxb gray brainstem nuclei, volume +114 to +179 %) is unchanged.

## 3. Ventricles and CSF against SuperSynth

| Contrast | Field | n | ventricles Dice | vent. vol diff (median) | vent. r | CSF Dice | CSF vol diff | CSF r |
|---|---|---|---|---|---|---|---|---|
| T1w | 3T | 163 | 0.871 ± 0.036 | −12 % | 0.98 | 0.708 ± 0.029 | −28 % | 0.93 |
| T1w | 7T | 255 | 0.864 ± 0.035 | −12 % | 0.99 | 0.685 ± 0.041 | −29 % | 0.91 |
| FLAIR | 3T | 163 | 0.797 ± 0.100 | −16 % | 0.93 | 0.689 ± 0.055 | −28 % | 0.88 |
| FLAIR | 7T | 104 | 0.744 ± 0.104 | −7 % | 0.96 | 0.632 ± 0.075 | −16 % | 0.86 |
| T2w | 3T | 162 | 0.827 ± 0.051 | −6 % | 0.94 | 0.706 ± 0.056 | −27 % | 0.97 |
| T2w | 7T | 101 | 0.813 ± 0.078 | −0 % | 0.98 | 0.669 ± 0.051 | −37 % | 0.95 |

- **Ventricles:** good agreement, volumes track SuperSynth across subjects (r ≥ 0.93), nxb18 0–16 % smaller.
  Best on T1w, worst on FLAIR (ventricles are dark on FLAIR like the suppressed background; nxb18 labels part
  of them and some periventricular WM). In very enlarged T2w ventricles nxb18 still leaves tissue labels in
  the middle (`sub-R0370`: 65 vs 148 mL).
- **Enlarged ventricles** (top 10 % SuperSynth ventricle volume per contrast/field, ≥ 41–56 mL, almost all
  `sub-R*`): Dice 0.82–0.89, as good as the other cases (0.73–0.87), nxb18 volume 11–21 % below SuperSynth
  (e.g. T2w 3T median 55 vs 65 mL). Within the `R` subjects r = 0.92–0.99.
- **CSF:** Dice 0.63–0.71, 16–37 % below SuperSynth. Mostly a definition difference: SuperSynth CSF is all the
  sulcal and extra-cerebral CSF down to the skull; the nxb18 training CSF is a rim around the brain.

## 4. Where nxb18 puts ventricles and CSF (vs NextBrain), and the FLAIR 3T `sub-P*` drop

`results/per_case_csf.csv`, medians over cases: ventricles 21–26 mL, CSF 157–208 mL per case.

| | T1w 3T | T1w 7T | FLAIR 3T | FLAIR 7T | T2w 3T | T2w 7T |
|---|---|---|---|---|---|---|
| ventricles on NextBrain tissue | 1.0 mL (4 %) | 1.0 mL (5 %) | 1.6 mL (6 %) | 3.8 mL (17 %) | 2.3 mL (10 %) | 2.6 mL (13 %) |
| CSF on NextBrain tissue | 15.9 mL (8 %) | 16.9 mL (9 %) | 13.0 mL (8 %) | 33.6 mL (20 %) | 25.0 mL (12 %) | 11.8 mL (8 %) |

- CSF on tissue lies on NextBrain cortex (`ctx-*`) and cerebellar cortex (molecular / granular layer): the
  CSF/cortex border is one or two voxels inside NextBrain's. Ventricles on tissue lie on periventricular WM.
  Neither appears inside deep gray nuclei; inside the brainstem box ~1 mL of CSF (representative subject).
- **FLAIR 3T `sub-P*` (20 cases, all worse, −0.038):** thick-slice FLAIR (blocky in coronal / sagittal).
  It is not CSF: NextBrain white brainstem goes to GM (12 %) and cerebellum GM (11 %) in nxb18 (< 4 % in
  nxb16), SN/STN/RN loses 24 points (to WM/GM); white brainstem volume 13.3 → 8.6 mL. Same subjects on T1w /
  T2w are fine, and FLAIR 3T `sub-R*` are unchanged. (Also being looked at in `../../../../../../nxb18_brainstem_problem/`.)

## 5. 7T

Same as 3T. T2w 7T worst nxb16 cases: `sub-R0821` 0.29 → 0.46, `sub-R0757` 0.36 → 0.49, `sub-R0789`
0.39 → 0.53 (enlarged ventricles now labeled). `sub-R0821` keeps its B1-inhomogeneity failure in the dark lower
part of the image (brainstem / cerebellum).

## Caveats

- NextBrain is an automatic reference run independently per contrast; low Dice means "disagrees with NextBrain".
- CSF scores (both references) mix accuracy and definition: NextBrain has no CSF label, SuperSynth has a broader one.
- The synthetic CV Dice of nxb18 on the 16 shared labels is 0.819 vs 0.829 for nxb16 (different synthetic
  images), but on real T2w nxb18 is much better: adding the ventricle / CSF labels matters more on real data
  than the CV suggests.

# nxb18 (hemis_fold0) ventricles and CSF vs SuperSynth — evaluation summary (3T and 7T)

nxb18 ventricles (17) vs SuperSynth {4, 5, 14, 15, 43, 44} and nxb18 CSF (18) vs SuperSynth 24, 948 cases;
hemis_fold0 = fold 0 per hemisphere (skull-stripped with the SuperSynth mask), merged.
Command: `run.sh` (`evaluate_supersynth.py --protocol ventricles-csf` → `results/`, `eval_3T_7T.log`).
Written 2026-11-26 from `results/summary_contrast-field.csv` (before, these numbers were in the hemis_fold0
NextBrain summary, next to complete_ens5's).

| Contrast | Field | n | ventricles Dice | vent. vol diff (median) | vent. r | CSF Dice | CSF vol diff | CSF r |
|---|---|---|---|---|---|---|---|---|
| T1w | 3T | 163 | 0.886 ± 0.038 | −8 % | 1.00 | 0.694 ± 0.032 | −33 % | 0.91 |
| T1w | 7T | 255 | 0.885 ± 0.033 | −6 % | 1.00 | 0.655 ± 0.045 | −36 % | 0.91 |
| FLAIR | 3T | 163 | 0.821 ± 0.090 | −14 % | 0.99 | 0.633 ± 0.076 | −39 % | 0.84 |
| FLAIR | 7T | 104 | 0.789 ± 0.103 | +5 % | 0.97 | 0.561 ± 0.089 | −27 % | 0.77 |
| T2w | 3T | 162 | 0.838 ± 0.049 | −3 % | 0.98 | 0.690 ± 0.058 | −30 % | 0.97 |
| T2w | 7T | 101 | 0.820 ± 0.085 | +5 % | 0.99 | 0.650 ± 0.056 | −42 % | 0.95 |

- **Ventricles:** Dice 0.79–0.89, volumes within −14 to +5 % of SuperSynth and r ≥ 0.97. Best on T1w, worst on FLAIR.
- **CSF:** Dice 0.56–0.69, 27–42 % below SuperSynth. Part of it is the definition difference (SuperSynth CSF reaches
  the skull, nxb18 CSF is a rim around the brain); part may come from the skull stripping of the hemisphere images,
  which removes some outer CSF before prediction (not checked).

Caveat: SuperSynth is an automatic reference too, with a broader CSF definition.

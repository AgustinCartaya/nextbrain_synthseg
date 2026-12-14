# nxb18 (complete_ens5) ventricles and CSF vs SuperSynth — evaluation summary (3T and 7T)

nxb18 ventricles (17) vs SuperSynth {4, 5, 14, 15, 43, 44} and nxb18 CSF (18) vs SuperSynth 24, 948 cases.
Command: `run.sh` (`evaluate_supersynth.py --protocol ventricles-csf` → `results/`, `eval_3T_7T.log`).
Moved here on 2026-11-26 from `../../nextbrain_nxb18/complete_ens5/results-summary.md` (the NextBrain evaluation
now covers NextBrain only). The figures of this section (volume scatter, worst / median ventricle cases) are in the
pre-split notebook: section 6 of the old nextbrain_nxb18/complete_ens5 notebook (deleted; rules and procedures: `ORGANIZATION.md`).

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

Caveat: SuperSynth is an automatic reference too, with a broader CSF definition.

# e006 nxb18 (complete_fold0) ventricles and CSF vs SuperSynth — evaluation summary (7T)

nxb18 ventricles (17) vs SuperSynth {4, 5, 14, 15, 43, 44} and nxb18 CSF (18) vs SuperSynth 24. **complete_fold0** =
e006 fold 0 on the whole image, no postprocessing. **7T only** (3T not predicted, user request): 460 cases (FLAIR 104,
T1w 255, T2w 101), `missing.csv` empty. Evaluated 2026-12-08.
Command: `run.sh` (`evaluate_supersynth.py --protocol ventricles-csf --fields 7T` → `results/`, `eval_7T.log`).
The 16 structures vs NextBrain: `../../nextbrain_nxb18/complete_fold0/`.

| Contrast | n | ventricles Dice | vent. vol (SuperSynth → nxb18, median mL) | vent. vol diff (median) | vent. r | CSF Dice | CSF vol (median mL) | CSF vol diff | CSF r |
|---|---|---|---|---|---|---|---|---|---|
| T1w | 255 | **0.878 ± 0.029** | 25.6 → 23.5 | −8 % | 1.00 | **0.684 ± 0.040** | 260 → 192 | −27 % | 0.92 |
| FLAIR | 104 | 0.807 ± 0.070 | 22.5 → 23.8 | +3 % | 0.98 | 0.562 ± 0.091 | 199 → 176 | −13 % | 0.78 |
| T2w | 101 | 0.832 ± 0.060 | 21.3 → 22.4 | +0 % | 0.99 | 0.663 ± 0.055 | 248 → 157 | −36 % | 0.96 |

- **Ventricles:** good agreement, volumes track SuperSynth across subjects (r 0.98–1.00), median volume within
  −8 to +3 %. Best on T1w, lowest and most variable on FLAIR.
- **CSF:** Dice 0.56–0.68, nxb18 13–36 % smaller. Mostly a definition difference: SuperSynth CSF is all the sulcal and
  extra-cerebral CSF; the nxb18 training CSF is a rim around the brain. FLAIR is the weakest (Dice 0.56, r 0.78).

Caveat: SuperSynth is an automatic reference too, with a broader CSF definition. Single fold (fold 0), no ensemble.

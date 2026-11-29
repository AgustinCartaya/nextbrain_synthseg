# nxb18 (hemis_fold0) on MRIxFields vs NextBrain — evaluation summary (3T and 7T)

**hemis_fold0**: nxb18 fold 0 run on each hemisphere image separately (SuperSynth midsagittal cut, non-brain tissue
removed, brainstem / ventricles / CSF kept on both sides) and merged (non-zero label wins, left wins on overlap).
948 cases, same evaluation as complete_ens5. This summary was rewritten on 2026-11-26 to cover NextBrain only (the
previous version compared with complete_ens5, nxb16 and SuperSynth: deleted; rules and procedures: `ORGANIZATION.md`).

Commands: `run.sh` (→ `results/`, `eval_3T_7T.log`); figures: `python make_results_visual.py` then execute
`results-visual.ipynb` (env `nxb`; image | NextBrain | nxb18 | disagreement).

**Reference.** NextBrain mapped to the 16 nxb16 structures (no ventricle / CSF label; a predicted 17 / 18 counts as
"not that structure"). See `../complete_ens5/results-summary.md` for the reference caveats.

Elsewhere: ventricles / CSF vs SuperSynth → `../../supersynth_ventricles-csf/hemis_fold0/`; vs complete_ens5 →
`../_comparisons/hemis_fold0_vs_complete_ens5/`; vs nxb16 (e001) →
`models_experiments/evaluation/mrixfields/nxb16/e003_vs_e001/` (four-way ranking with the e001 methods).

## 1. Mean Dice over the 16 structures

| Contrast | Field | n | Dice mean ± std | median | min | `sub-P*` mean | `sub-R*` mean |
|---|---|---|---|---|---|---|---|
| T1w | 3T | 163 | **0.664 ± 0.018** | 0.667 | 0.578 | 0.669 | 0.663 |
| T1w | 7T | 255 | **0.668 ± 0.012** | 0.669 | 0.619 | 0.669 | 0.668 |
| FLAIR | 3T | 163 | 0.637 ± 0.022 | 0.640 | 0.562 | 0.620 | 0.639 |
| FLAIR | 7T | 104 | 0.636 ± 0.025 | 0.636 | 0.571 | 0.661 | 0.630 |
| T2w | 3T | 162 | 0.629 ± 0.035 | 0.636 | 0.445 | 0.663 | 0.625 |
| T2w | 7T | 101 | 0.620 ± 0.022 | 0.623 | 0.531 | 0.636 | 0.616 |

- T1w is the best and tightest; the three contrasts are within 0.05. FLAIR 3T `sub-P*` is slightly below `sub-R*`.
- Same 20 `P` subjects at 3T and 7T: FLAIR +0.041 at 7T (20 / 20), T1w −0.000, **T2w lower at 7T in 19 / 20 (−0.028)**.

## 2. Per structure: Dice (median relative volume difference vs NextBrain)

| # | Structure | T1w 3T | T1w 7T | FLAIR 3T | FLAIR 7T | T2w 3T | T2w 7T |
|---|---|---|---|---|---|---|---|
| 1 | White Matter | 0.920 (+4 %) | 0.927 (+3 %) | 0.856 (+8 %) | 0.852 (+1 %) | 0.861 (+4 %) | 0.837 (+7 %) |
| 2 | Gray Matter | 0.856 (+11 %) | 0.855 (+10 %) | 0.837 (+4 %) | 0.799 (−2 %) | 0.826 (+8 %) | 0.795 (+8 %) |
| 3 | Cerebellum WM | 0.807 (−10 %) | 0.800 (−1 %) | 0.802 (−3 %) | 0.724 (−16 %) | 0.769 (−19 %) | 0.745 (−13 %) |
| 4 | Cerebellum GM | 0.884 (−2 %) | 0.862 (+4 %) | 0.909 (−3 %) | 0.851 (+4 %) | 0.840 (−3 %) | 0.849 (+7 %) |
| 5 | Caudate + Accumbens | 0.851 (+2 %) | 0.850 (−1 %) | 0.787 (+0 %) | 0.753 (+16 %) | 0.777 (−1 %) | 0.806 (+8 %) |
| 6 | Putamen | 0.860 (+1 %) | 0.857 (−4 %) | 0.832 (−4 %) | 0.799 (+3 %) | 0.831 (−1 %) | 0.815 (−6 %) |
| 7 | White Thalamus | 0.776 (−4 %) | 0.804 (−4 %) | 0.718 (+18 %) | 0.716 (+4 %) | 0.736 (+10 %) | 0.747 (+8 %) |
| 8 | Gray Thalamus | 0.785 (−8 %) | 0.789 (−4 %) | 0.749 (−17 %) | 0.684 (+1 %) | 0.720 (−10 %) | 0.701 (−8 %) |
| 9 | Pallidum | 0.819 (−16 %) | 0.822 (−15 %) | 0.849 (−10 %) | 0.897 (−13 %) | 0.770 (−22 %) | 0.859 (−13 %) |
| 10 | SN + STN + Red Nucleus | 0.571 (+45 %) | 0.575 (+57 %) | 0.664 (+39 %) | 0.671 (+27 %) | 0.658 (+33 %) | 0.670 (+25 %) |
| 11 | Gray Brainstem nuclei | 0.268 (+255 %) | 0.286 (+259 %) | 0.247 (+260 %) | 0.249 (+225 %) | 0.230 (+270 %) | 0.250 (+245 %) |
| 12 | White Brainstem nuclei | 0.562 (−30 %) | 0.548 (−36 %) | 0.545 (−29 %) | 0.506 (−20 %) | 0.565 (−27 %) | 0.543 (−26 %) |
| 13 | Gray Hypothalamus | 0.620 (+39 %) | 0.634 (+37 %) | 0.619 (+44 %) | 0.557 (+84 %) | 0.610 (+33 %) | 0.555 (+66 %) |
| 14 | White Hypothalamus | 0.455 (+66 %) | 0.411 (+82 %) | 0.370 (+40 %) | 0.380 (+40 %) | 0.405 (+27 %) | 0.360 (+53 %) |
| 15 | Cerebellar Other | 0.179 (−66 %) | 0.282 (−28 %) | 0.205 (+100 %) | 0.444 (−34 %) | 0.231 (+2 %) | 0.099 (−59 %) |
| 16 | Hippocampal WM | 0.403 (+27 %) | 0.385 (+22 %) | 0.204 (+7 %) | 0.294 (+36 %) | 0.243 (+12 %) | 0.290 (−1 %) |

- Large structures and the thalamus agree well (≥ 0.68); GM is 8–11 % larger on T1w / T2w (CSF / cortex border).
- **Brainstem:** 7.2–7.8 mL of NextBrain white brainstem per subject (mostly `pons`, also hindbrain WM and midbrain) is
  labeled *gray* brainstem nuclei, so the gray nuclei are 3.3–3.7 times NextBrain's volume (+225 to +270 %).
- **Hypothalamus** too large (gray +33 to +84 %, white +27 to +82 %); SN/STN/RN +25 to +57 %.
- Small structures stay poor (cerebellar other 0.10–0.44, hippocampal WM 0.20–0.40).

## 3. Ventricles and CSF against NextBrain (`results/per-case_csf.csv`)

Medians over cases: ventricles 23–27 mL, CSF 143–200 mL per case.

| | T1w 3T | T1w 7T | FLAIR 3T | FLAIR 7T | T2w 3T | T2w 7T |
|---|---|---|---|---|---|---|
| ventricles on NextBrain tissue | 4 % | 5 % | 6 % | 19 % | 9 % | 13 % |
| CSF on NextBrain tissue | 10 % | 11 % | 9 % | 25 % | 13 % | 9 % |

- CSF on tissue lies on the cortex and cerebellar cortex; ventricles on tissue on periventricular WM / caudate border.
- The labeled brain (16 structures) is 4–7 % larger than NextBrain's (FLAIR 7T +0.5 %), all on NextBrain label 0.
- **No ventricle filling on T2w**: caudate + accumbens median 9.1 vs 9.3 mL (3T).

## 4. Worst cases

3T: `sub-R0370` (T1w 0.58, T2w 0.47), `sub-R0393` (T1w 0.60, FLAIR 0.56), `sub-R0411` (FLAIR 0.57, T2w 0.45),
`sub-R0459`, `sub-R0342`, `sub-R0345`: enlarged ventricles, partly filled with tissue labels. 7T T2w: `sub-R0757` (0.53),
`sub-R0821` (0.54, dark lower half from B1 inhomogeneity), `sub-R0755` (0.58).

## Caveats

- Fold 0 only, and the hemisphere images are skull-stripped (SuperSynth mask); the split needs SuperSynth for every image.
- Same reference limits as complete_ens5: NextBrain is automatic and has no ventricles / CSF.

# nxb18 (complete_ens5) on MRIxFields vs NextBrain — evaluation summary (3T and 7T)

nxb18 = the 16 nxb16 structures + ventricles (17) + CSF (18); **complete_ens5** = whole image, 5-fold ensemble, no
postprocessing. 948 cases (FLAIR 163 + 104, T1w 163 + 255, T2w 162 + 101); every case has its prediction and its
reference, same grid, no resampling, no errors. Evaluated 2026-11-25; this summary was rewritten on 2026-11-26 to
cover NextBrain only (the previous version, with nxb16 and SuperSynth, was deleted; rules and procedures: `ORGANIZATION.md`).

Commands: `run.sh` (→ `results/`, `eval_3T_7T.log`); figures: `python make_results_visual.py` then execute
`results-visual.ipynb` (env `nxb`). The notebook shows every point below on real images
(image | NextBrain | nxb18 | disagreement).

**Reference.** NextBrain (automatic, run separately per contrast), mapped to the 16 nxb16 structures. NextBrain has
no ventricle / CSF label (both are 0), so the 16 structures are scored exactly as for nxb16 (a predicted 17 / 18 counts
as "not that structure"), and ventricles / CSF are only checked for how much of them lies on NextBrain tissue.
Low Dice means "disagrees with NextBrain", not necessarily "wrong".

Elsewhere: ventricles / CSF vs SuperSynth → `../../supersynth_ventricles-csf/complete_ens5/`; vs hemis_fold0 →
`../_comparisons/hemis_fold0_vs_complete_ens5/`; vs nxb16 (e001) →
`models_experiments/evaluation/mrixfields/nxb16/e003_vs_e001/` (four-way ranking with the e001 methods).

## 1. Mean Dice over the 16 structures

| Contrast | Field | n | Dice mean ± std | median | min | `sub-P*` mean | `sub-R*` mean |
|---|---|---|---|---|---|---|---|
| T1w | 3T | 163 | **0.641 ± 0.028** | 0.649 | 0.509 | 0.659 | 0.638 |
| T1w | 7T | 255 | **0.643 ± 0.020** | 0.646 | 0.562 | 0.653 | 0.642 |
| FLAIR | 3T | 163 | 0.606 ± 0.036 | 0.615 | 0.444 | 0.568 | 0.612 |
| FLAIR | 7T | 104 | 0.602 ± 0.034 | 0.607 | 0.500 | 0.623 | 0.596 |
| T2w | 3T | 162 | 0.602 ± 0.046 | 0.611 | 0.337 | 0.647 | 0.596 |
| T2w | 7T | 101 | 0.589 ± 0.035 | 0.597 | 0.461 | 0.611 | 0.584 |

- The three contrasts are within 0.05; T1w is the best and tightest.
- **FLAIR 3T `sub-P*` (20 thick-slice scans) is the lowest group** (0.568, all ≤ 0.61); its brainstem is the problem
  (point 3).
- Same 20 `P` subjects at 3T and 7T: FLAIR +0.055 at 7T (19 / 20), T1w −0.006, **T2w lower at 7T in all 20 (−0.035)**.
- The worst cases are a few `sub-R*` subjects with enlarged ventricles (point 5).

## 2. Per structure: Dice (median relative volume difference vs NextBrain)

| # | Structure | T1w 3T | T1w 7T | FLAIR 3T | FLAIR 7T | T2w 3T | T2w 7T |
|---|---|---|---|---|---|---|---|
| 1 | White Matter | 0.919 (+4 %) | 0.927 (+4 %) | 0.854 (+7 %) | 0.849 (+0 %) | 0.857 (+2 %) | 0.836 (+5 %) |
| 2 | Gray Matter | 0.856 (+12 %) | 0.854 (+11 %) | 0.839 (+5 %) | 0.806 (+1 %) | 0.828 (+10 %) | 0.798 (+10 %) |
| 3 | Cerebellum WM | 0.820 (−4 %) | 0.802 (+6 %) | 0.804 (−6 %) | 0.716 (−16 %) | 0.769 (−20 %) | 0.746 (−16 %) |
| 4 | Cerebellum GM | 0.889 (−1 %) | 0.870 (+5 %) | 0.913 (−1 %) | 0.859 (+7 %) | 0.859 (+0 %) | 0.858 (+13 %) |
| 5 | Caudate + Accumbens | 0.851 (+3 %) | 0.854 (−1 %) | 0.778 (+4 %) | 0.740 (+21 %) | 0.772 (−1 %) | 0.797 (+10 %) |
| 6 | Putamen | 0.866 (−3 %) | 0.859 (−7 %) | 0.834 (−6 %) | 0.807 (+2 %) | 0.836 (−5 %) | 0.822 (−7 %) |
| 7 | White Thalamus | 0.748 (+11 %) | 0.788 (+10 %) | 0.681 (+40 %) | 0.697 (+27 %) | 0.707 (+30 %) | 0.720 (+26 %) |
| 8 | Gray Thalamus | 0.714 (−29 %) | 0.733 (−25 %) | 0.638 (−39 %) | 0.565 (−36 %) | 0.617 (−39 %) | 0.609 (−34 %) |
| 9 | Pallidum | 0.819 (−14 %) | 0.822 (−12 %) | 0.868 (−3 %) | 0.903 (−11 %) | 0.800 (−16 %) | 0.871 (−8 %) |
| 10 | SN + STN + Red Nucleus | 0.525 (+36 %) | 0.536 (+46 %) | 0.586 (+35 %) | 0.635 (+12 %) | 0.587 (+54 %) | 0.653 (+22 %) |
| 11 | Gray Brainstem nuclei | 0.225 (+139 %) | 0.239 (+157 %) | 0.186 (+167 %) | 0.183 (+114 %) | 0.165 (+179 %) | 0.173 (+136 %) |
| 12 | White Brainstem nuclei | 0.614 (−29 %) | 0.590 (−29 %) | 0.532 (−35 %) | 0.474 (−35 %) | 0.578 (−27 %) | 0.521 (−33 %) |
| 13 | Gray Hypothalamus | 0.606 (+32 %) | 0.612 (+34 %) | 0.583 (+35 %) | 0.547 (+64 %) | 0.561 (+56 %) | 0.532 (+67 %) |
| 14 | White Hypothalamus | 0.315 (+10 %) | 0.267 (−3 %) | 0.217 (−42 %) | 0.163 (−69 %) | 0.244 (−29 %) | 0.159 (−13 %) |
| 15 | Cerebellar Other | 0.092 (−83 %) | 0.169 (−65 %) | 0.193 (+71 %) | 0.402 (−46 %) | 0.219 (−6 %) | 0.062 (−82 %) |
| 16 | Hippocampal WM | 0.398 (+16 %) | 0.369 (+12 %) | 0.197 (+2 %) | 0.277 (+25 %) | 0.229 (+5 %) | 0.273 (−10 %) |

- Large structures agree well (WM, GM, cerebellum GM, caudate, putamen, pallidum ≥ 0.74). GM is 10–12 % larger on
  T1w / T2w: the CSF / cortex border is one or two voxels outside NextBrain's (NextBrain has no CSF label).
- **Thalamus:** 29–44 % of NextBrain gray thalamus is labeled white thalamus (gray −25 to −39 %, white +10 to +40 %).
- **Brainstem:** see point 3.
- **Small structures** (white hypothalamus, cerebellar other, hippocampal WM < 0.4): cerebellar other → cerebellum WM
  (64–94 %), hippocampal WM → GM (46–76 %), white hypothalamus → WM / gray hypothalamus. Their per-subject volumes
  barely track NextBrain (Pearson r ≤ 0.3 for white hypothalamus and cerebellar other). Dice there mostly reflects
  definitions; report them separately.

## 3. Brainstem

- The **ventral pons (basis pontis)**: NextBrain labels it `pons` (580, mapped to *white* brainstem nuclei); nxb18
  labels it *gray* brainstem nuclei (3.9–7.2 mL per subject, 76–89 % NextBrain `pons`). So the gray nuclei are 2–3 times
  NextBrain's volume (+114 to +179 %) and the white ones 27–35 % smaller, in every contrast: a definition difference.
- FLAIR 3T `sub-P*` (thick-slice): another ~6 mL of NextBrain white brainstem goes to WM / GM in the representative
  subject; this is why that group is the lowest.

## 4. Ventricles and CSF against NextBrain (`results/per-case_csf.csv`)

Medians over cases: ventricles 21–26 mL, CSF 157–208 mL per case.

| | T1w 3T | T1w 7T | FLAIR 3T | FLAIR 7T | T2w 3T | T2w 7T |
|---|---|---|---|---|---|---|
| ventricles on NextBrain tissue | 1.0 mL (4 %) | 1.0 mL (5 %) | 1.6 mL (6 %) | 3.8 mL (17 %) | 2.3 mL (10 %) | 2.6 mL (13 %) |
| CSF on NextBrain tissue | 15.9 mL (8 %) | 16.9 mL (9 %) | 13.0 mL (8 %) | 33.6 mL (20 %) | 25.0 mL (12 %) | 11.8 mL (8 %) |

- The rest lies on NextBrain background, where NextBrain has no tissue either.
- CSF on tissue lies on the cortex (`ctx-*`) and the cerebellar cortex (molecular / granular layer): a border shift.
  Ventricles on tissue lie on periventricular WM, most on FLAIR. Neither appears inside the deep gray nuclei.
- The labeled brain without ventricles / CSF (16 structures) is 4–7 % larger than NextBrain's (FLAIR 7T +1 %); all the
  extra is NextBrain label 0, mostly GM along the pial surface.
- **No ventricle filling on T2w**: caudate + accumbens median 9.2 vs 9.3 mL (3T), Dice 0.77–0.80.

## 5. Worst cases

3T: `sub-R0370`, `sub-R0393`, `sub-R0459` (T1w 0.51–0.57, FLAIR 0.44–0.51) and `sub-R0411` (T2w 0.34), `sub-R0345`
(0.44), `sub-R0370` (0.45). All have enlarged ventricles; nxb18 labels most of them as ventricles but leaves tissue labels
in parts of them, and mislabels the brainstem below. 7T T2w: `sub-R0821` (0.46, dark lower half from B1 inhomogeneity),
`sub-R0757` (0.49, enlarged ventricles), `sub-R0755` (0.50).

## Caveats

- NextBrain is an automatic reference run independently per contrast.
- CSF has no NextBrain label, so the CSF / cortex border cannot be scored here (see SuperSynth).
- The synthetic CV Dice of nxb18 on the 16 shared labels is 0.819.

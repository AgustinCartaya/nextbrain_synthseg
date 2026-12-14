# e001 nxb16: hemis_fold0 (hemis) vs complete_ens5 (whole), against NextBrain

**hemis** = nxb16 fold 0 run on each hemisphere image (SuperSynth midsagittal cut) and merged. **whole** = nxb16
5-fold ensemble on the whole image. Both scored on the 16 nxb16 structures against NextBrain, paired case by case
(948 cases). Moved here on 2026-11-26 from `../../hemis_fold0/` (its section 6 and notebook section 10, and the
"(whole ...)" values of its tables; old copy deleted; rules and procedures: `ORGANIZATION.md`).

Commands: `run.sh` (`compare.py` → `results/compare_nxb16_*.csv`); figures: `python make_results_visual.py` then
execute `results-visual.ipynb` (env `nxb`). The notebook also writes `results/brainstem_union-hemis_vs_whole.csv`
(Dice of labels 11 + 12 together; computed on 2026-11-25) and `results/caudate_on-background_hemis_vs_whole.csv`
(mL of NextBrain background labeled caudate, per case).

## Mean Dice of the 16 structures vs NextBrain (paired)

| Contrast | Field | n | whole | hemis | Δ mean ± std | hemis better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| FLAIR | 3T | 163 | 0.611 | 0.618 | +0.008 ± 0.013 | 72 % | 5e-12 |
| FLAIR | 7T | 104 | 0.594 | 0.613 | +0.019 ± 0.014 | 95 % | 2e-18 |
| T1w | 3T | 163 | 0.628 | 0.627 | −0.001 ± 0.010 | 42 % | 0.12 |
| T1w | 7T | 255 | 0.641 | 0.645 | +0.004 ± 0.010 | 66 % | 3e-09 |
| T2w | 3T | 162 | 0.505 | 0.548 | **+0.043 ± 0.023** | **100 %** | 3e-28 |
| T2w | 7T | 101 | 0.508 | 0.552 | **+0.044 ± 0.021** | **100 %** | 3e-18 |

T2w `R` / `P` at 3T: 0.494 / 0.585 (whole) → 0.539 / 0.617 (hemis).

## Per structure, 3T (mean Dice, whole → hemis)

| # | Structure | FLAIR | T1w | T2w |
|---|---|---|---|---|
| 1 | White Matter | 0.853 → 0.856 | 0.918 → 0.919 | 0.672 → 0.735 |
| 2 | Gray Matter | 0.814 → 0.817 | 0.814 → 0.818 | 0.716 → 0.697 |
| 3 | Cerebellum WM | 0.802 → 0.791 | 0.815 → 0.810 | 0.741 → 0.713 |
| 4 | Cerebellum GM | 0.901 → 0.900 | 0.862 → 0.864 | 0.830 → 0.803 |
| 5 | Caudate + Accumbens | **0.738 → 0.623** | **0.766 → 0.622** | 0.366 → 0.413 |
| 6 | Putamen | 0.821 → 0.813 | 0.858 → 0.851 | 0.754 → 0.773 |
| 7 | White Thalamus | 0.689 → 0.700 | 0.749 → 0.765 | 0.606 → 0.669 |
| 8 | Gray Thalamus | 0.655 → 0.691 | 0.724 → 0.738 | 0.452 → 0.569 |
| 9 | Pallidum | 0.844 → 0.854 | 0.805 → 0.804 | 0.758 → 0.788 |
| 10 | SN + STN + Red Nucleus | 0.652 → 0.690 | 0.528 → 0.561 | 0.542 → 0.642 |
| 11 | Gray Brainstem nuclei | 0.227 → 0.252 | 0.269 → 0.265 | 0.175 → 0.209 |
| 12 | White Brainstem nuclei | 0.544 → 0.560 | 0.596 → 0.582 | 0.557 → 0.608 |
| 13 | Gray Hypothalamus | 0.588 → 0.623 | 0.589 → 0.513 | 0.419 → 0.430 |
| 14 | White Hypothalamus | 0.211 → 0.296 | 0.287 → 0.399 | 0.053 → 0.245 |
| 15 | Cerebellar Other | 0.201 → 0.210 | 0.084 → 0.158 | 0.172 → 0.221 |
| 16 | Hippocampal WM | 0.229 → 0.218 | 0.387 → 0.367 | 0.267 → 0.257 |

Median volume difference vs NextBrain, 3T, whole → hemis: caudate FLAIR +4 → +42 %, T1w +10 → +60 %, T2w +125 →
+110 %; gray thalamus −35 → −26, −25 → −12, −52 → −5 %; gray brainstem nuclei +201 → +218, +189 → +238, +189 →
+210 %; white brainstem nuclei −29 → −13, −23 → −22, −28 → −14 %; cerebellum GM +11 → +8, +19 → +16, +18 → +6 %.
7T: `results-visual.ipynb` section 2.

## Brainstem as a whole (Dice of labels 11 + 12, ignores gray / white swaps)

| Contrast | 3T whole → hemis | 7T whole → hemis |
|---|---|---|
| T1w | 0.823 → 0.826 | 0.828 → 0.825 |
| FLAIR | 0.804 → 0.801 | 0.727 → **0.769** |
| T2w | 0.792 → **0.814** | 0.756 → **0.815** |

## Findings

1. **hemis helps T2w clearly (+0.04, every case) and FLAIR a little; on T1w it is neutral.** The gain is at the
   midline: thalamus, SN/STN/RN, white hypothalamus, brainstem on FLAIR 7T / T2w, and on T2w also WM, putamen,
   pallidum. Gray thalamus is much less under-segmented (median −20 to −52 % → −5 to −26 %).
2. **One new failure: the frontal horn of the lateral ventricle is labeled caudate on T1w / FLAIR** (caudate Dice
   −0.09 to −0.14, worse in 93–100 % of the cases; volume +4–20 % → +38–60 %; NextBrain background labeled caudate
   0.9–1.4 → 3.6–5.9 mL per case, median). This cancels the midline gains on T1w. Largest loss: `sub-R0393` T1w 3T,
   0.558 → 0.523 (enlarged ventricles filled with caudate / white thalamus). On T2w the ventricles are filled in both.
   A possible cause, not verified: in a hemisphere image the lateral ventricle lies right next to the cut, and nxb16
   was trained on whole brains, where a ventricle is always surrounded by tissue.
3. **Other losses:** gray hypothalamus on T1w (−0.08 at 3T, volume +43 → +94 %), GM and cerebellum on T2w (−0.02 to
   −0.03). The hypothalamus and gray brainstem nuclei get larger with hemis.
4. **The worst T2w cases of whole all improve** (enlarged ventricles): 3T `sub-R0411` 0.152 → 0.255, `sub-R0345`
   0.235 → 0.384 (largest gain: deep gray structures found), `sub-R0370` 0.268 → 0.319; 7T `sub-R0821` 0.289 → 0.418,
   `sub-R0757` 0.358 → 0.436, `sub-R0789` 0.386 → 0.491. The ventricles stay filled with tissue labels.
5. Unchanged: pial rim (brain +11 / +15 / +25 % vs NextBrain on FLAIR / T1w / T2w for both), the ventral pons labeled
   gray brainstem nuclei, the gray / white thalamus border, hippocampal WM. No merge seam at the midline.

## Caveats
- **Two things change at once**: hemisphere input **and** fold 0 instead of a 5-fold ensemble. To separate them,
  predict the whole images with fold 0 only and compare with these results.
- A ventricle / CSF class in training would address both the T1w / FLAIR caudate problem here and the T2w ventricle
  filling (done in e003 nxb18; see `experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/_comparisons/`
  for hemis vs whole in nxb18).

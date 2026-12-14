# e004 hemis_fold0 (e004) vs e005 hemis_fold0 (e005), against NextBrain, MRIxFields 7T

**e004** = `e004_nxbsimplified-csf_synth-fixed-nxb18_resencM`, **e005** = `e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM`. Both
are nnU-Net ResEnc M fold 0 trained on the same synthetic label maps (`nxb-5subj-csf`) and the same 233-label space
nxbsimplified-csf; only the synthetic images differ: e004's come from the **nxb18** intensity tree (one intensity per
nxb18 region), e005's from the **nxbsimplified** tree (every base structure its own intensity). Both run per hemisphere
(SuperSynth midsagittal cut, non-brain tissue removed), merged, then mapped to nxb18 (`hemis_fold0_nxb18`). Scored on
the 16 nxb16 structures against NextBrain mapped to nxb16 (a predicted 17 / 18 counts as "not that structure"),
paired case by case (460 cases, **7T only**: both evaluations are 7T only). Δ = e004 − e005. Written 2026-12-08, with
the same sections as `../e003_hemis_vs_e001_hemis/`.

Inputs: `experiments/nnunet/e004_nxbsimplified-csf_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/results/per-case.csv`
and `experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/results/per-case.csv`.
Commands: `run.sh` (`compare.py` → `results/compare_nxb16_*.csv`); figures: `python make_results_visual.py` then
execute `results-visual.ipynb` (env `nxb`). The notebook also writes `results/brainstem_union-e004_vs_e005.csv` (Dice
of labels 11 + 12 together) and `results/caudate_on-background_e004_vs_e005.csv` (mL of NextBrain background labeled
caudate / ventricles / CSF, and of NextBrain tissue labeled ventricles / CSF, by each, per case).
Code used: `meta/code-snapshot/compare.py`.

## Mean Dice of the 16 structures vs NextBrain (paired)

| Contrast | Field | n | e005 | e004 | Δ mean ± std | e004 better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| T1w | 7T | 255 | 0.618 | 0.637 | **+0.019 ± 0.006** | **100 %** (254 / 255) | 1e-43 |
| FLAIR | 7T | 104 | 0.591 | 0.605 | +0.014 ± 0.009 | 94 % | 2e-17 |
| T2w | 7T | 101 | 0.592 | 0.604 | +0.012 ± 0.009 | 95 % | 2e-16 |

`P` / `R` Δ: T1w +0.019 / +0.019, FLAIR +0.012 / +0.014, T2w +0.017 / +0.011. 12 cases are worse with e004 (FLAIR 6,
T2w 5, T1w 1; largest loss −0.014).

## Per structure, 7T (mean Dice, e005 → e004; Δ with % of cases e004 better)

| # | Structure | T1w | FLAIR | T2w |
|---|---|---|---|---|
| 1 | White Matter | 0.922 → 0.926 | 0.841 → 0.851 | 0.831 → 0.833 |
| 2 | Gray Matter | 0.846 → 0.854 | 0.784 → 0.779 | 0.795 → 0.792 |
| 3 | Cerebellum WM | 0.764 → 0.759 | 0.690 → 0.663 (−0.027, 8 %) | 0.733 → 0.712 (−0.021, 11 %) |
| 4 | Cerebellum GM | 0.818 → 0.823 | 0.789 → 0.804 | 0.815 → 0.823 |
| 5 | Caudate + Accumbens | 0.860 → 0.849 (−0.010, 20 %) | 0.723 → 0.748 (+0.025, 88 %) | 0.788 → 0.798 |
| 6 | Putamen | 0.859 → 0.847 (−0.012, 0 %) | 0.772 → 0.789 | 0.802 → 0.802 |
| 7 | White Thalamus | 0.704 → 0.730 (+0.026, 98 %) | 0.664 → 0.658 | 0.677 → 0.679 |
| 8 | Gray Thalamus | 0.691 → 0.727 (+0.036, 97 %) | 0.644 → 0.641 | 0.675 → 0.676 |
| 9 | Pallidum | 0.768 → 0.784 | 0.828 → **0.872** (+0.045, 99 %) | 0.818 → 0.817 |
| 10 | SN + STN + Red Nucleus | 0.535 → 0.545 | 0.606 → 0.651 (+0.045, 93 %) | 0.630 → 0.653 |
| 11 | Gray Brainstem nuclei | 0.239 → **0.287** (+0.048, 100 %) | 0.205 → **0.258** (+0.052, 97 %) | 0.214 → **0.272** (+0.057, 97 %) |
| 12 | White Brainstem nuclei | 0.561 → 0.566 | 0.478 → 0.516 (+0.038, 90 %) | 0.502 → 0.554 (+0.052, 97 %) |
| 13 | Gray Hypothalamus | 0.587 → **0.636** (+0.050, 98 %) | 0.543 → **0.595** (+0.052, 85 %) | 0.554 → 0.593 (+0.039, 90 %) |
| 14 | White Hypothalamus | 0.368 → 0.380 | 0.286 → 0.328 (+0.041, 79 %) | 0.295 → 0.316 |
| 15 | Cerebellar Other | 0.083 → 0.126 (+0.043) | 0.344 → **0.247 (−0.097, 17 %)** | 0.072 → 0.077 |
| 16 | Hippocampal WM | 0.288 → 0.351 (+0.063, 98 %) | 0.255 → 0.279 | 0.274 → 0.274 |

Median volume difference vs NextBrain, e005 → e004 (T1w, FLAIR, T2w): gray hypothalamus +38 → +18, +46 → +15,
+39 → +19 %; caudate +3 → −2, +31 → +14, +18 → +9 %; hippocampal WM +21 → +3, +26 → +12, −14 → −17 %; SN/STN/RN +46 → +33,
+19 → +17, +27 → +14 %; cerebellum WM +30 → +23, +10 → −6, −4 → −11 %; gray brainstem nuclei +213 → +237, +229 → +210,
+247 → +226 % (too large in both).

## Caudate, ventricles and CSF (median per case)

| Contrast | caudate Dice e005 → e004 | caudate vol. e005 → e004 | bg as ventricles, mL (e005 / e004) | bg as CSF, mL | tissue as ventricles, mL | tissue as CSF, mL |
|---|---|---|---|---|---|---|
| T1w | 0.860 → 0.849 | +3 → −2 % | 22.6 / 22.5 | 147 / 156 | 2.3 / 2.2 | 21 / 23 |
| FLAIR | 0.723 → 0.748 | +31 → +14 % | 19.5 / 19.8 | 107 / 102 | 8.4 / 6.3 | 56 / 64 |
| T2w | 0.788 → 0.798 | +18 → +9 % | 20.1 / 19.7 | 142 / 138 | 5.3 / 5.1 | 20 / 19 |

NextBrain background labeled caudate: < 0.5 mL with both (bg = NextBrain label 0, tissue = NextBrain labels 1–16).

## Brainstem as a whole (Dice of labels 11 + 12, ignores gray / white swaps)

| Contrast | e005 → e004 | e004 better |
|---|---|---|
| T1w | 0.822 → 0.840 | 255 / 255 |
| FLAIR | 0.780 → 0.800 | 104 / 104 |
| T2w | 0.823 → 0.841 | 101 / 101 |

## Findings

1. **e004 hemis is better than e005 hemis in every contrast and in 448 / 460 cases** (+0.012 to +0.019). Images from
   the nxb18 intensity tree work better on MRIxFields than images from the full nxbsimplified tree, with the same
   training label maps and label space.
2. **The gain is in the small deep structures**: gray brainstem nuclei +0.05 to +0.06, gray hypothalamus +0.04 to
   +0.05 (volume error +38–46 % → +15–19 %), white hypothalamus, SN/STN/RN; on T1w also thalamus (+0.03 / +0.04) and
   hippocampal WM (+0.06); on FLAIR pallidum (+0.045) and caudate (+0.025).
3. **The brainstem is placed better (11 + 12: +0.02, 460 / 460) and split better**, but the main brainstem error is
   unchanged in both: the pons is mostly labeled gray nuclei (~3.2 times NextBrain's gray volume), a definition
   mismatch of the training labels (see the e004 / e005 notes).
4. **Losses with e004:** cerebellar other on FLAIR (−0.097; e005 predicts more of it there), cerebellum WM on FLAIR /
   T2w (−0.02 / −0.03), caudate and putamen on T1w (−0.01). Large structures, ventricles and CSF are nearly the same.
5. **The worst cases are the same for both** (enlarged ventricles, B1 inhomogeneity in `sub-R0821` T2w). Largest gain
   `sub-R0797` FLAIR 0.558 → 0.596 (small structures); largest loss `sub-R0757` T2w 0.553 → 0.539 (e004 labels part of
   an enlarged frontal horn caudate).

## Caveats
- Fold 0 only, 7T only (no 3T predictions for either). Training differences other than the images (e.g. random
  seed / nnU-Net run-to-run variation) are also in Δ; the Δ are small (0.01–0.02), so a second fold or seed would
  tell how much is the image tree.
- These are the predictions merged to nxb18: errors between fine structures inside the same nxb18 region do not count
  here (fine-label comparison: the `nextbrain_nxbsimplified/hemis_fold0` leaves of each experiment; there e004 is also
  ahead, 0.252 / 0.210 / 0.216 vs 0.236 / 0.207 / 0.210).
- NextBrain is automatic and has no ventricle / CSF label: 17 / 18 count as background, their own accuracy is not
  measured.

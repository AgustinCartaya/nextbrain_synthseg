# e006 complete_fold0 (e006) vs e003 hemis_fold0 (e003), against NextBrain, MRIxFields 7T

**e006** = `e006_nxb18_synth-fixed-nxb18-wb_resencM`, **e003** = `e003_nxb18_synth-fixed-nxb18_resencM`. Both are nnU-Net ResEnc M fold 0 with the same
recipe, label space nxb18 (16 nxb16 structures + ventricles 17 + CSF 18) and intensity tree nxb18. Two things differ:
- **Training label maps:** e006 uses the whole-brain maps of the new `gt_labels_5_cases` pipeline (`nxb-5subj-wb`);
  e003 uses the hemisphere maps of `nxb-5subj-csf`.
- **How the test images are predicted:** e006 runs on the **whole image** (`complete_fold0`); e003 runs on each
  hemisphere (SuperSynth midsagittal cut, non-brain tissue removed) and merges them (`hemis_fold0`).

This comparison cannot separate the two causes. Both are scored on the 16 nxb16 structures against NextBrain mapped to
nxb16 (a predicted 17 / 18 counts as "not that structure"), paired case by case (460 cases, **7T only**: e006 has
only 7T). Δ = e006 − e003. Written 2026-12-08, with the same sections as `../e004_hemis_vs_e005_hemis/`.

Inputs: `experiments/nnunet/e006_nxb18_synth-fixed-nxb18-wb_resencM/evaluation/mrixfields/nextbrain_nxb18/complete_fold0/results/per-case.csv`
and `experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/results/per-case.csv`
(its 3T rows are not paired).
Commands: `run.sh` (`compare.py` → `results/compare_nxb16_*.csv`); figures: `python make_results_visual.py` then
execute `results-visual.ipynb` (env `nxb`). The notebook also writes:
- `results/brainstem_union-e006_vs_e003.csv`: Dice of labels 11 + 12 together.
- `results/caudate_on-background_e006_vs_e003.csv`, per case, by each model: mL of NextBrain background labeled as one
  of the 16 structures within / beyond 5 mm of NextBrain's brain, mL of background labeled caudate / ventricles / CSF,
  and mL of NextBrain tissue labeled ventricles / CSF.

Code used: `meta/code-snapshot/compare.py`.

## Mean Dice of the 16 structures vs NextBrain (paired)

| Contrast | Field | n | e003 | e006 | Δ mean ± std | e006 better | Wilcoxon p | Δ without cerebellar other |
|---|---|---|---|---|---|---|---|---|
| T1w | 7T | 255 | 0.668 | 0.663 | −0.005 ± 0.006 | 18 % | 5e-28 | −0.0005 (46 %) |
| FLAIR | 7T | 104 | 0.636 | 0.631 | −0.005 ± 0.009 | 31 % | 8e-07 | +0.003 (60 %) |
| T2w | 7T | 101 | 0.620 | 0.632 | **+0.012 ± 0.007** | **98 %** | 5e-18 | +0.014 (100 %) |

- Δ for `sub-P*` / `sub-R*`: T1w −0.003 / −0.005, FLAIR −0.007 / −0.005, T2w +0.008 / +0.013.
- Cases worse with e006: T1w 210, FLAIR 72, T2w 2.
- Range of Δ per case: −0.028 to +0.037.

## Per structure, 7T (mean Dice, e003 → e006; Δ with % of cases e006 better)

| # | Structure | T1w | FLAIR | T2w |
|---|---|---|---|---|
| 1 | White Matter | 0.927 → 0.927 | 0.852 → 0.855 | 0.837 → 0.840 |
| 2 | Gray Matter | 0.855 → 0.857 | 0.799 → 0.794 | 0.795 → 0.799 |
| 3 | Cerebellum WM | 0.800 → 0.805 | 0.724 → 0.708 (−0.016, 15 %) | 0.745 → 0.727 (−0.019, 13 %) |
| 4 | Cerebellum GM | 0.862 → 0.866 | 0.851 → 0.847 | 0.849 → 0.860 (+0.011, 93 %) |
| 5 | Caudate + Accumbens | 0.850 → 0.866 (+0.016, 98 %) | 0.753 → 0.752 | 0.806 → 0.805 |
| 6 | Putamen | 0.857 → 0.862 | 0.799 → 0.810 (+0.011, 85 %) | 0.815 → 0.817 |
| 7 | White Thalamus | 0.804 → 0.789 (−0.015, 6 %) | 0.716 → 0.710 | 0.747 → 0.736 (−0.011, 27 %) |
| 8 | Gray Thalamus | 0.789 → 0.778 (−0.011, 18 %) | 0.684 → 0.673 (−0.012, 27 %) | 0.701 → 0.708 |
| 9 | Pallidum | 0.822 → 0.803 (−0.019, 32 %) | 0.897 → 0.887 (−0.011, 17 %) | 0.859 → 0.850 |
| 10 | SN + STN + Red Nucleus | 0.575 → 0.581 | 0.671 → 0.648 (−0.023, 20 %) | 0.670 → 0.683 (+0.013, 67 %) |
| 11 | Gray Brainstem nuclei | 0.286 → 0.289 | 0.249 → 0.277 (+0.028, 96 %) | 0.250 → 0.269 (+0.019, 83 %) |
| 12 | White Brainstem nuclei | 0.548 → 0.565 (+0.017, 76 %) | 0.506 → 0.498 | 0.543 → 0.554 (+0.011, 66 %) |
| 13 | Gray Hypothalamus | 0.634 → 0.641 | 0.557 → **0.628 (+0.071, 96 %)** | 0.555 → **0.677 (+0.122, 100 %)** |
| 14 | White Hypothalamus | 0.411 → 0.413 | 0.380 → 0.385 | 0.360 → 0.416 (+0.056, 87 %) |
| 15 | Cerebellar Other | 0.282 → **0.205 (−0.077, 3 %)** | 0.444 → **0.325 (−0.119, 15 %)** | 0.099 → 0.089 |
| 16 | Hippocampal WM | 0.385 → 0.356 (−0.029, 0 %) | 0.294 → 0.300 | 0.290 → 0.288 |

Median volume difference vs NextBrain, e003 → e006 (T1w, FLAIR, T2w):

| Structure | T1w | FLAIR | T2w |
|---|---|---|---|
| Gray hypothalamus | +37 → +22 % | +84 → +59 % | +66 → +23 % |
| White hypothalamus | +82 → +56 % | +40 → +11 % | +53 → +36 % |
| Cerebellar other | −28 → −59 % | −34 → −63 % | −59 → −70 % |
| Cerebellum WM | −1 → −1 % | −16 → −24 % | −13 → −23 % |
| Hippocampal WM | +22 → −3 % | +36 → +7 % | −1 → −12 % |
| Gray thalamus | −4 → −10 % | +1 → −7 % | −8 → −15 % |
| Gray brainstem nuclei (too large in both) | +259 → +238 % | +225 → +206 % | +245 → +198 % |

## Labels outside the brain, caudate, ventricles and CSF (median per case)

| Contrast | bg as 1–16, ≤ 5 mm, mL (e003 / e006) | bg as 1–16, > 5 mm, mL | cases > 1 mL beyond 5 mm | bg as CSF, mL | tissue as CSF, mL | bg as ventricles, mL | caudate Dice e003 → e006 |
|---|---|---|---|---|---|---|---|
| T1w | 82 / 78 | 0.5 / 0.6 | 13 / 41 of 255 | 149 / 170 | 19 / 21 | 22.9 / 22.0 | 0.850 → 0.866 |
| FLAIR | 54 / 37 | 0.6 / 0.5 | 8 / 2 of 104 | 106 / 118 | 37 / 56 | 19.2 / 19.2 | 0.753 → 0.752 |
| T2w | 88 / 84 | 0.4 / 0.3 | 3 / 2 of 101 | 132 / 143 | 12 / 13 | 19.9 / 18.7 | 0.806 → 0.805 |

bg = NextBrain label 0, tissue = NextBrain labels 1–16. The largest stray volume of e006 is 3.6 mL (`sub-P0009` T1w):
cortex just outside NextBrain's outline.

## Brainstem as a whole (Dice of labels 11 + 12, ignores gray / white swaps)

| Contrast | e003 → e006 | e006 better |
|---|---|---|
| T1w | 0.836 → 0.852 | 251 / 255 |
| FLAIR | 0.789 → 0.818 | 104 / 104 |
| T2w | 0.831 → 0.849 | 93 / 101 |

## Findings

1. **One fold of e006 on the whole image matches e003 on hemispheres.** Without cerebellar other the two are equal
   on T1w (−0.0005) and FLAIR (+0.003); T2w is better with e006 (+0.012 overall, 99 / 101 cases).
   - With all 16 structures, T1w and FLAIR are −0.005, and that loss is all cerebellar other (−0.08 / −0.12).
   - So the hemisphere split (the SuperSynth cut, skull stripping, two runs and a merge) is no longer needed to reach
     e003's agreement with NextBrain.
2. **Predicting the whole image does not add stray labels.** Labels more than 5 mm outside NextBrain's brain are
   below 1 mL per case for both models; e006 has none in the skull or neck.
3. **Gains are at the midline: hypothalamus and brainstem.**
   - Gray hypothalamus improves by +0.07 on FLAIR and +0.12 on T2w, and is less oversized.
   - The brainstem is placed better (union 11 + 12: +0.016 to +0.029, 448 / 460 cases).
   - e003's hemisphere seam is gone: e006 labels the fissure and the third ventricle as CSF.
4. **Losses:**
   - Cerebellar other: e006 labels even more of it as cerebellum WM (85 % on T1w).
   - Cerebellum WM on FLAIR and T2w (−0.02).
   - Thalamus and pallidum (−0.01 to −0.02).
   - Hippocampal WM on T1w (−0.03).
   - More CSF on NextBrain tissue on FLAIR (+18 mL, dark sulci), and some midline tissue (6–8 % of gray brainstem
     nuclei) labeled CSF.
5. **The definition mismatches with NextBrain stay in both models:**
   - The pons is labeled gray nuclei (2–2.6 times NextBrain's volume).
   - Cerebellar other is labeled cerebellum WM.
   - About half of hippocampal WM is labeled GM.
   The worst cases are the same for both models.

## Caveats
- **Two changes at once** (training label maps and whole image vs hemispheres). Predicting e003 on whole images
  (`complete_ens5` exists, but it is a 5-fold ensemble: T1w 0.643, FLAIR 0.602, T2w 0.589, see e006 `NOTES.md`) or e006
  on hemispheres would separate them. The best match would be e003 `complete_fold0`, which does not exist yet.
- Fold 0 only, 7T only. The Δ are 0.005–0.012, the size of run-to-run variation, except the hypothalamus, cerebellar
  other and brainstem-union changes.
- NextBrain is automatic and has no ventricle / CSF label. 17 / 18 count as background and their own accuracy is not
  measured here: `supersynth_ventricles-csf` leaves of both experiments.

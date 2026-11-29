# e003 nxb18: hemis_fold0 (emis) vs complete_ens5 (whole), against NextBrain

**emis** = nxb18 fold 0 run on each hemisphere image (SuperSynth midsagittal cut, non-brain removed) and merged.
**whole** = nxb18 5-fold ensemble on the whole image. Both scored on the 16 nxb16 structures against NextBrain,
paired case by case (948 cases). Moved here on 2026-11-26 from `../../hemis_fold0/results-summary.md` (nxb16 and
SuperSynth parts are now in `models_experiments/evaluation/mrixfields/nxb16/` and `../../../supersynth_ventricles-csf/`).

Commands: `run.sh` (`compare.py` → `results/compare_nxb18_*.csv`, "nxb18" = whole); figures:
`python make_results_visual.py` then execute `results-visual.ipynb` (env `nxb`).

## Mean Dice of the 16 structures vs NextBrain (paired)

| | T1w 3T | T1w 7T | FLAIR 3T | FLAIR 7T | T2w 3T | T2w 7T |
|---|---|---|---|---|---|---|
| whole | 0.641 | 0.643 | 0.606 | 0.602 | 0.602 | 0.589 |
| **emis** | **0.664** | **0.668** | **0.637** | **0.636** | **0.629** | **0.620** |
| emis − whole | +0.023 | +0.025 | +0.031 | +0.034 | +0.028 | +0.031 |
| cases improved | 99 % | 100 % | 100 % | 100 % | 100 % | 100 % |

All Wilcoxon p < 1e-17. 947 / 948 cases improve (exception: `sub-P0013` T1w 3T, −0.003).

## Findings
1. **The FLAIR 3T `sub-P*` brainstem drop of whole is fixed**: 0.568 → 0.620. Whole labelled the brainstem of these
   thick-slice scans as cerebellum GM / GM; emis labels it as brainstem.
2. **Where the gain comes from**: midline and brainstem structures. White hypothalamus +0.14 to +0.22, gray thalamus
   +0.06 to +0.12 (volume error −29…−39 % → −4…−17 %), gray brainstem nuclei +0.04 to +0.08, SN/STN/RN +0.02 to
   +0.08, cerebellar other +0.09 / +0.11 (T1w). Cortex, WM, basal ganglia: ±0.01.
3. **Side effects**: the gray brainstem nuclei are over-segmented even more (median volume +225–270 % vs
   +114–179 % for whole); white brainstem nuclei −0.04 / −0.05 on T1w; pallidum −0.02 / −0.03 on FLAIR 3T / T2w 3T;
   white hypothalamus too large on T1w (+66 / +82 %).
4. **No ventricle filling in either** (T2w caudate 9.1 / 9.3 mL emis, 9.2 / 9.4 whole, NextBrain 9.3 / 8.5). Very
   enlarged ventricles are labelled better by emis (`sub-R0411` 0.337 → 0.445).
5. **Ventricles / CSF**: emis predicts 3–13 % more ventricle and 4–16 % less CSF (median per-case ratio); the share on
   NextBrain tissue is about the same. Against SuperSynth (not part of this comparison; numbers from
   `../../../supersynth_ventricles-csf/{complete_ens5,hemis_fold0}/`): ventricle Dice slightly higher for emis in every
   condition (e.g. T1w 3T 0.886 vs 0.871, FLAIR 7T 0.789 vs 0.744), CSF Dice slightly lower (0.56–0.69 vs 0.63–0.71).
6. **No merge seam** visible at the midsagittal cut.

## Caveats
- **Two things change at once**: hemisphere input **and** one fold instead of a 5-fold ensemble. The hemisphere images
  are also skull-stripped (SuperSynth mask). Because emis uses fewer folds, the hemisphere effect is probably
  larger than measured here, but how much of the gain comes from the split and how much from skull stripping is
  not separated. To separate them, predict the whole images with fold 0 only, and the skull-stripped whole images.
- The split needs SuperSynth for every image (extra cost at inference).

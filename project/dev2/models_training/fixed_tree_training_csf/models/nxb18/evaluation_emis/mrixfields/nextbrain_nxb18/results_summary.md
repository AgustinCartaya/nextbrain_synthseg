# nxb18 per hemisphere (emis, fold 0) on MRIxFields: results

**emis**: nxb18 fold 0 run on each hemisphere image (`images_emis/`, SuperSynth midsagittal cut, non-brain removed)
and merged (`predictions_emis/fold_0/complete_images/`, 948 cases). **whole**: nxb18 5-fold ensemble on the whole
image (`../../../evaluation/`). Same evaluation as for whole: 16 nxb16 structures vs NextBrain, ventricles / CSF vs
SuperSynth. Figures: `results_visual.ipynb`.

## Mean Dice of the 16 structures vs NextBrain (paired, 948 cases)

| | T1w 3T | T1w 7T | FLAIR 3T | FLAIR 7T | T2w 3T | T2w 7T |
|---|---|---|---|---|---|---|
| nxb16 | 0.628 | 0.641 | 0.611 | 0.594 | 0.505 | 0.508 |
| nxb18 whole | 0.641 | 0.643 | 0.606 | 0.602 | 0.602 | 0.589 |
| **nxb18 emis** | **0.664** | **0.668** | **0.637** | **0.636** | **0.629** | **0.620** |
| emis − whole | +0.023 | +0.025 | +0.031 | +0.034 | +0.028 | +0.031 |
| cases improved vs whole | 99 % | 100 % | 100 % | 100 % | 100 % | 100 % |

All Wilcoxon p < 1e-17. 947 / 948 cases improve (exception: `sub-P0013` T1w 3T, −0.003). Against nxb16: 99–100 % of
cases improve, +0.026 to +0.042 (T1w / FLAIR), +0.11 to +0.12 (T2w).

## Findings
1. **The FLAIR 3T `sub-P*` brainstem drop is fixed**: 0.568 (whole) → 0.620 (emis), above nxb16 (0.606). Whole nxb18
   labelled the brainstem of these thick-slice scans as cerebellum GM / GM; emis labels it as brainstem.
2. **Where the gain comes from**: midline and brainstem structures. White hypothalamus +0.14 to +0.22, gray thalamus
   +0.06 to +0.12 (volume error −29…−39 % → −4…−17 %), gray brainstem nuclei +0.04 to +0.08, SN/STN/RN +0.02 to
   +0.08, cerebellar other +0.09 / +0.11 (T1w). Cortex, WM, basal ganglia: ±0.01.
3. **Side effects**: the gray brainstem nuclei are over-segmented even more (median volume +225–270 % vs
   +114–179 % for whole); white brainstem nuclei −0.04 / −0.05 on T1w; pallidum −0.02 / −0.03 on FLAIR 3T / T2w 3T;
   white hypothalamus too large on T1w (+66 / +82 %).
4. **T2w ventricle fix kept** (caudate 9.1 / 9.3 mL vs NextBrain 9.3 / 8.5). Very enlarged ventricles are labelled better
   (`sub-R0411` 0.337 → 0.445).
5. **Ventricles vs SuperSynth** slightly better everywhere: Dice T1w 0.886 / 0.885, T2w 0.838 / 0.820, FLAIR 0.821 / 0.789
   (3T / 7T; whole 0.871 / 0.864, 0.827 / 0.813, 0.797 / 0.744).
   **CSF vs SuperSynth** slightly worse: Dice 0.56–0.69 (whole 0.63–0.71), and emis predicts 4–16 % less CSF.
   A possible cause is that the hemisphere images are skull-stripped; this was not checked.
6. **No merge seam** visible at the midsagittal cut.

## Caveats
- **Two things change at once**: hemisphere input **and** one fold instead of a 5-fold ensemble. The hemisphere images
  are also skull-stripped (SuperSynth mask). Because emis uses fewer folds, the hemisphere effect is probably
  larger than measured here, but how much of the gain comes from the split and how much from skull stripping is
  not separated. To separate them, predict the whole images with fold 0 only, and the skull-stripped whole images.
- The split needs SuperSynth for every image (extra cost at inference).
- Same reference limits as whole: NextBrain has no ventricles / CSF; SuperSynth CSF is defined differently.

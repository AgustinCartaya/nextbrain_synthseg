Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Moved here from
../../hemis_fold0/ on 2026-11-26 (nxb16 and SuperSynth parts removed: they are in
models_experiments/evaluation/mrixfields/nxb16/ and ../../../supersynth_ventricles-csf/).

## 1
- **emis is better than whole in every contrast and field**: +0.023 to +0.034 mean Dice of the 16 structures,
  and better in 947 of 948 cases (the one exception is `sub-P0013` T1w 3T, −0.003).
- **The FLAIR 3T `sub-P*` drop of whole is gone**: those 20 thick-slice scans go 0.568 (whole) → 0.620 (emis), +0.052,
  the largest gain of any group.

## 2
- The gain is in the **midline and brainstem structures**: white hypothalamus +0.14 to +0.22, gray thalamus
  +0.06 to +0.12, gray brainstem nuclei +0.04 to +0.08, SN/STN/RN +0.02 to +0.08, white thalamus +0.02 to +0.04,
  cerebellar other +0.09 / +0.11 on T1w. The large cortical / white-matter structures do not change (±0.01).
- Small losses: white brainstem nuclei −0.04 / −0.05 on T1w, pallidum −0.02 / −0.03 on FLAIR 3T / T2w 3T,
  cerebellum GM up to −0.02 on T2w 3T.
- Volumes: the gray thalamus is no longer too small (−29 % to −39 % → −4 % to −17 %), but the **gray brainstem
  nuclei get larger** (median +114–179 % → +225–270 %) and the white hypothalamus goes from too small to too
  large on T1w (+66 %, +82 %).

## 3
- **Thalamus:** 13–22 points of NextBrain gray thalamus move from white thalamus (7) to gray thalamus (8).
- **Hypothalamus:** 20–33 points of NextBrain white hypothalamus move from WM (1) to white hypothalamus (14).
- **Brainstem:** 22–27 points of the gray brainstem nuclei and 8–13 of the white ones go into the gray brainstem
  nuclei (11), taken from WM, GM and cerebellum GM. Whole nxb18 labelled the brainstem as WM / GM / cerebellum;
  emis labels it as brainstem, which also explains why the gray-nuclei volume grows.
- Ventricles / CSF columns and the cortex rows hardly change.

## 4
- In the thalamus / hypothalamus crops, emis fills the midline: whole leaves an unlabelled gap (third ventricle
  area) between the two thalami and puts white thalamus where NextBrain has gray thalamus. emis is closer to NextBrain.
- **FLAIR 3T `sub-P0006` brainstem (0.559 → 0.632):** whole labels most of the brainstem as cerebellum GM / GM
  (the drop of FLAIR 3T `sub-P*`); emis labels it as brainstem (white nuclei + gray nuclei). The gray nuclei
  (purple) are too large in emis, as the volumes in section 2 show.

## 5
- **No seam** is visible at the midsagittal cut (axial slice): the two hemisphere predictions join without a line
  of background or a label jump.
- The 3T cases with the smallest change (−0.003 to +0.003) look the same in whole and emis: emis never breaks a case
  that whole handled well.

## 6
- **No ventricle filling on T2w in either**: caudate median 9.1 / 9.3 mL for emis (3T / 7T), whole 9.2 / 9.4,
  NextBrain 9.3 / 8.5.
- The very enlarged ventricles of `sub-R0411` are labelled better: the whole-image prediction leaves the middle
  of the ventricles unlabelled or as CSF; emis labels them as ventricle (Dice of the 16 structures 0.337 → 0.445;
  `sub-R0345` 0.441 → 0.510, `sub-R0370` 0.445 → 0.474).

## 7
- emis predicts 3–13 % more ventricle and 4–16 % less CSF than whole (median ratio per case); the CSF rim around
  the brain is slightly thinner. A possible cause is that the hemisphere images are skull-stripped with the SuperSynth
  mask, so part of the outer CSF is cut away before prediction (not checked).
- CSF / ventricles on NextBrain tissue: about the same as whole (FLAIR 7T stays the highest, 19–25 %).

## 8
Overall look same as whole for cortex, WM and basal ganglia; the differences are in the thalamus, hypothalamus
and brainstem (sections 3–4) and a slightly thinner CSF rim.

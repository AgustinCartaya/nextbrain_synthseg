Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-11-26 from
section 10 and the "(whole ...)" remarks of ../../hemis_fold0/ (old copy deleted; rules: ORGANIZATION.md).

## 1
- **T2w improves in every case** (162/162 at 3T, 101/101 at 7T; mean Dice +0.043 / +0.044), for both `R` and `P`
  subjects. The `R` / `P` gap on T2w 3T shrinks from 0.494 / 0.585 to 0.539 / 0.617.
- **FLAIR improves** (+0.008 at 3T, +0.019 at 7T; 95 % of the 7T cases better). At 3T the gain is in the `P` subjects
  (+0.024; `R` +0.005).
- **T1w does not change on average** (−0.001 at 3T, p = 0.12; +0.004 at 7T).

## 2
- **Better with hemis:** the structures at or near the midline. White hypothalamus +0.09 to +0.28 in every condition,
  gray thalamus up to +0.12 (T2w 3T), SN/STN/RN +0.02 to +0.10, cerebellar other +0.08 on T1w. On T2w also cerebral WM,
  putamen, pallidum and white thalamus. Gray thalamus is much less under-segmented (median −20 to −52 % → −5 to −26 %).
- **Worse with hemis:** **caudate + accumbens on T1w / FLAIR** (−0.09 to −0.14; section 3), gray hypothalamus on T1w
  (−0.08 at 3T; its volume goes from +43 to +94 %), and on T2w GM and the cerebellum (−0.02 to −0.03).
- The hypothalamus and the gray brainstem nuclei get larger with hemis (white hypothalamus T2w 3T −70 % → +37 %, gray
  brainstem nuclei +129–201 % → +180–238 %).
- Unchanged: cerebral WM / GM and cerebellum on T1w / FLAIR, hippocampal WM.

## 3
- **hemis labels the frontal horn of the lateral ventricle as caudate on T1w and FLAIR.** In the median case
  (`sub-R0361` T1w 3T, caudate Dice 0.705 → 0.562) the lateral part of both frontal horns is caudate with hemis; with
  whole the ventricles are empty apart from a few GM spots.
- Over all cases: caudate Dice −0.14 / −0.12 on T1w 3T / 7T and −0.12 / −0.09 on FLAIR, worse in 93–100 % of the cases;
  median volume error +4–20 % → +38–60 %. NextBrain background labeled caudate: median 0.9–1.4 mL per case with whole,
  3.6–5.9 mL with hemis.
- On T2w the ventricles are filled in both (median 11–14 mL of background as caudate) and the caudate Dice even improves
  a little (0.37 → 0.41, 0.38 → 0.43).
- A possible cause, not verified: in a hemisphere image the lateral ventricle is right next to the cut, and nxb16 was
  trained on whole brains, where a ventricle is always surrounded by tissue.

## 4
- **Brainstem as a whole (11 + 12):** no change on T1w (0.82–0.83) and FLAIR 3T (0.80); better on FLAIR 7T
  (0.727 → 0.769) and T2w (0.792 → 0.814 at 3T, 0.756 → 0.815 at 7T). In `sub-P0018` FLAIR 7T, whole labels the
  lower brainstem partly as cerebellum; hemis gives the whole brainstem.
- The gray / white brainstem split (ventral pons labeled gray brainstem nuclei) is the same in both.
- **Thalamus:** in `sub-P0018` both find it with a similar outline; they differ at the gray / white border.
- **Hypothalamus:** at the midline whole labels most of the hypothalamus region as GM; hemis labels it hypothalamus, but
  as a gray-hypothalamus region larger than NextBrain's (the T1w gray-hypothalamus loss of section 2).

## 5
- **Largest gain:** `sub-R0345` T2w 3T, 0.235 → 0.384. Enlarged ventricles; whole gives patchy GM / caudate / putamen
  labels in the deep gray matter; hemis finds the thalamus and the brainstem. The ventricles stay filled in both.
- **Largest loss:** `sub-R0393` T1w 3T, 0.558 → 0.523. Enlarged lateral ventricles, which hemis fills with caudate and
  white thalamus (whole leaves them empty).
- **Worst T2w cases of whole all improve:** 3T `sub-R0411` 0.152 → 0.255, `sub-R0345` 0.235 → 0.384, `sub-R0370`
  0.268 → 0.319; 7T `sub-R0821` 0.289 → 0.418, `sub-R0757` 0.358 → 0.436, `sub-R0789` 0.386 → 0.491. All have enlarged
  ventricles (and `sub-R0821` the dark lower half of the 7T image); hemis finds more of the deep gray structures but
  still fills the ventricles.

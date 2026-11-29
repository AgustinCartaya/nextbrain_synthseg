Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-11-27.

## 1
- **Ranking: 1 `e003_hemis` (0.642), 2 `e003_complete` (0.614), 3 `e001_hemis` (0.601), 4 `e001_complete` (0.581)**
  (mean of the six condition means).
- `e003_hemis` is the best method in **all six conditions** and in **97.9 % of the cases** (928 / 948); its worst
  condition (T2w 7T, 0.620) is above the best condition of `e001_complete` on T2w by more than 0.1, and its 5th
  percentile over all cases (0.596) is higher than the mean of `e001_complete` on FLAIR 7T and T2w.
- Places 2 and 3 are close and depend on the contrast: `e003_complete` is 2nd in 62 % of the cases (mostly T1w 3T and T2w),
  `e001_hemis` is 2nd on FLAIR (section 2). `e001_complete` is last in 60 % of the cases.
- The gap between the methods is small on T1w / FLAIR (0.03–0.04 between best and worst) and large on T2w (0.11–0.12).

## 2
- The four methods differ in every condition (Friedman p < 1e-50).
- `e003_hemis` is better than each of the three others in every condition (Holm p < 0.01 for all 18 pairs), with
  98.8–100 % of the cases improved except vs `e001_hemis` on FLAIR 3T (89 %).
- **`e003_complete` vs `e001_hemis`:** `e003_complete` wins on T1w 3T (+0.014) and T2w (+0.054 / +0.037); `e001_hemis`
  wins on FLAIR (+0.012 / +0.012); T1w 7T is a tie (p = 0.13).
- **`e001_complete` vs `e003_complete` on FLAIR 3T** is a tie (p = 0.13): the `sub-P*` FLAIR 3T drop of `e003_complete`
  cancels its gain elsewhere.
- The per-case spread is tightest for `e003_hemis` on every contrast; the long lower tail of `e001_complete` on T2w
  (down to 0.15) is cut to ≥ 0.34 by `e003_complete` and ≥ 0.44 by `e003_hemis` (per-case std on T2w 3T: 0.076, 0.062,
  0.046, 0.035).

## 3
- `e003_hemis` has the highest Dice in 51 of the 96 structure × condition cells, `e003_complete` in 27, `e001_hemis` in
  12, `e001_complete` in 6. Most margins are small (≤ 0.02): the large structures are about equal in all four.
- **Where the method matters** (mean of the six conditions, vs `e001_complete`):
  - caudate + accumbens: +0.17 / +0.18 for both e003 methods (ventricles labeled as ventricles), −0.06 for `e001_hemis`
    (frontal horn labeled caudate);
  - gray thalamus: +0.15 for `e003_hemis` (+0.05 for the two others); white hypothalamus: +0.25 for `e003_hemis`,
    +0.16 `e001_hemis`, +0.08 `e003_complete`; gray hypothalamus +0.09 `e003_hemis`;
  - GM / WM: +0.04 to +0.05 for both e003 methods (mainly T2w), ≤ +0.02 for `e001_hemis`.
- **Where `e003_hemis` is not the best:** the brainstem nuclei and SN/STN/RN on FLAIR and partly T2w (`e001_hemis`), cerebellum WM / GM,
  putamen and pallidum (`e003_complete`, by ≤ 0.02), hippocampal WM (`e001_complete`, by ≤ 0.01). The gray brainstem
  nuclei stay at 0.23–0.29 for every method (pons definition).

## 4
- **By volume error, `e003_complete` is the best** in every condition (mean of the per-structure median |error| 29–34 %;
  `e003_hemis` 35–39 %, `e001_hemis` 36–50 %, `e001_complete` 33–50 %).
- This comes mostly from two small structures that `e003_hemis` over-segments: gray brainstem nuclei (median |error|
  252 % vs 149 %) and white hypothalamus (52 % vs 39 %). On most other structures `e003_hemis` is as good or better
  (caudate 7 %, GM 7 %, gray thalamus 10 %, white thalamus 9 %).
- `e001_hemis` has the largest caudate error (69 %: frontal horn) and `e001_complete` the largest GM error (26 %: pial
  rim and filled ventricles).

## 5
- **`sub-R*` vs `sub-P*`:** the ranking is the same in both groups except FLAIR 3T `sub-P*`, where `e001_hemis` (0.629)
  is ahead of `e003_hemis` (0.620) and `e003_complete` is last (0.568). These 20 thick-slice scans are 18 of the 20
  cases where `e003_hemis` is not the best (the other two: one FLAIR 3T `sub-R*`, best `e001_complete`, and one T1w 3T
  `sub-P*`, best `e003_complete`). There `e003_hemis` loses on gray hypothalamus (−0.11), white brainstem nuclei and
  SN/STN/RN (−0.04) and caudate (−0.03) vs `e001_hemis`.
- **Hard cases** (lowest 10 % of `e001_complete` per condition): `e003_hemis` gains most there vs `e001_complete`, +0.05 to
  +0.07 on T1w / FLAIR and +0.22 / +0.18 on T2w 3T / 7T; on T2w `e003_complete` (+0.17 / +0.12) is also much better than `e001_hemis`
  (+0.09 / +0.08).

## 6
- Representative subject `sub-P0006` (3T). On T1w / FLAIR the four look alike in the cortex and the large structures;
  the differences are inside and around the ventricles: e003 labels them as ventricles (17) and the sulcal CSF as CSF
  (18), `e001_hemis` labels the frontal horns as caudate, `e001_complete` leaves them empty.
- On T2w the e001 methods fill the lateral ventricles with caudate and GM; both e003 methods label them as ventricles.
- In the deep-gray crop the gray thalamus (cyan) of `e003_hemis` is closest to NextBrain; `e001_complete` and
  `e003_complete` label more of the thalamus as white thalamus.

## 7
- **(a) Hardest T2w cases** (`sub-R0411` 3T, `sub-R0821` 7T; enlarged ventricles): the e001 methods fill the ventricles
  with GM / caudate / putamen-like labels and lose the deep gray structures; `e003_complete` labels the ventricles but
  is patchy at the midline; `e003_hemis` finds thalamus, putamen and brainstem (0.152 → 0.255 → 0.337 → 0.445 at 3T).
- **(b) FLAIR 3T `sub-P0008`** (blocky thick-slice FLAIR): `e003_complete` loses the brainstem shape (0.553);
  `e003_hemis` recovers it (0.610); `e001_hemis` is best here (0.620).
- **(c) Largest loss of `e003_hemis`** (`sub-P0005` FLAIR 3T, 0.631 vs 0.654 for `e001_hemis`): same kind of scan; the
  difference is in the small midline structures (gray hypothalamus −0.19, white brainstem nuclei −0.07, SN/STN/RN
  −0.05), not in the cortex.
- **(d) T1w 7T:** the four are close; the visible differences are again the ventricles and the midline.

## 8
- **Choosing per case would add nothing**: the oracle (best of the four in each case) is equal to `e003_hemis` in
  five conditions and +0.001 on FLAIR 3T. `e003_hemis` is also the best method in every condition, so a per-contrast
  choice adds nothing either.
- **Fusing per structure** (taking each structure from its best method) would add at most +0.004 to +0.008 mean Dice:
  an upper bound that does not justify running four models.
- So the remaining headroom is not in combining these methods but in the model itself: the structures that stay low for
  every method (gray brainstem nuclei ~0.25, cerebellar other, hippocampal WM, white hypothalamus ≤ 0.46) are
  definition / size problems, and the confound of `e003_hemis` (fold 0 + skull stripping + hemispheres) is untested.

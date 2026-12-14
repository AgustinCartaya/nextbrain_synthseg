Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-03
from the executed notebook and checked against results/*.csv and confusion_7T.npz.

## 1
- Mean Dice over the 230 structures per case: T1w 0.252 ± 0.015 (min 0.182), FLAIR 0.210 ± 0.015 (min 0.167),
  T2w 0.216 ± 0.011 (min 0.190). T1w is best on every size group (section 2). The spread between cases is small: the
  low mean comes from the many tiny structures, not from failed cases.

## 2
- Dice follows size (Pearson r between log volume and mean Dice 0.73–0.76).
- Mean Dice per size group: < 0.064 mL (124 structures) 0.10–0.14; 0.064–0.64 mL (74) 0.27–0.32; > 0.64 mL (32)
  0.49–0.53 (T1w highest). Structures with mean Dice < 0.1: 69 (T1w), 84 (FLAIR), 87 (T2w), of which 59–77 are < 0.064 mL.
- Every structure is predicted somewhere in at least one case, except one on T2w.
- Large structures with low Dice (right side of the plots): granular layer of the cerebellar cortex (38 mL, 0.15–0.16),
  pons (6.4 mL, 0.03–0.08), hindbrain WM 611 (5.2 mL, 0.10–0.17), dentate nucleus (1.0 mL, 0.06–0.23). Section 4
  shows that these are definition differences, not random errors.

## 3
- Best: forebrain WM (0.83–0.93), putamen (0.84–0.88), head of caudate (0.78–0.86), cortex (0.78–0.86). Several fine
  nuclei come next: external / internal globus pallidus 0.73–0.82, `lateral_nucleus` (377) 0.67–0.76, accumbens
  core 0.67–0.71, parvocellular VA 0.59–0.68, basolateral amygdala 0.62–0.66, medial pulvinar 0.56–0.60.
- Worst among structures > 0.064 mL: brainstem nuclei (dorsal raphe 0.01–0.02, ventral tegmental area 0.06–0.09),
  `pons`, hippocampal strata of CA1–CA3 (0.01–0.15), small thalamic nuclei (inferior pulvinar, centromedian,
  paracentral 0.05–0.19) and the dentate nucleus.
- Mean over the fine structures of each nxb18 region (T1w): thalamus 0.22–0.23 (66 nuclei), hypothalamus 0.25–0.27,
  gray matter region 0.24 (66: cortex, amygdala, hippocampal subfields, claustrum…), gray brainstem nuclei 0.12.

## 4
- Volume-weighted, 84.5 % (T1w), 75.2 % (FLAIR), 77.8 % (T2w) of NextBrain's labeled voxels get the same label. Only
  about 4 % go to another structure of the same nxb18 region; 9–15 % go to another region and 2.5–6.7 % to
  CSF / ventricles.
- Per structure (each weighted equally) it is different: only 25–31 % same label, 27–29 % another structure of the
  same region, 34–40 % another region. For a typical fine structure, about as many voxels go to a neighbour in the
  same region as are right. That is the parcellation error the nxb18 merge hides.
- By region (T1w): within-region confusion dominates in the gray hypothalamus (29 % same / 44 % same region), the gray
  matter region (28 / 41) and cerebellum GM (41 / 37). Across-region errors dominate in cerebellar other (82 %), gray
  brainstem nuclei (61 %), hippocampal WM (52 %) and gray thalamus (45 %; the white / gray thalamus split is itself a region border).
- Destinations (T1w / FLAIR): NextBrain `pons` is predicted as `pontine_nucleus` (71 / 73 %). The dentate nucleus
  goes to cerebellar hindbrain WM 846 (93 / 79 %). The cerebellar granular layer goes to the molecular layer (66 %
  on T1w). Substantia nigra compact goes to reticular (48 %). The generic `thalamus` label is right on only 20 %.
- These follow the training labels rather than the images. In the training labels `pontine_nucleus` is 2.6–3.3 mL and
  `pons` 1.0–1.5 mL (5 label maps checked); in NextBrain on MRIxFields `pons` is 6.4 mL and `pontine_nucleus` 1.6 mL
  (T1w means; e004 predicts 2.9 / 7.9 mL). NextBrain's cerebellar cortex is a salt-and-pepper mix of granular /
  molecular voxels (granular 38 mL, molecular 40 mL), while e004 predicts a smooth molecular-dominated cortex
  (granular 7.6–9.0 mL, molecular ~63 mL).

## 5
- Representative subject `sub-P0016` (T1w 0.258, FLAIR 0.219, T2w 0.216; medians 0.254 / 0.210 / 0.216).
- Whole slices: the large structures match. The disagreement map lights up the internal borders of the thalamus and
  brainstem, the pial surface (CSF rim) and the ventricles (red, unlabeled in NextBrain).
- Thalamus (66 nuclei): 43 % of NextBrain's thalamic voxels get the same nucleus and 87 % stay in the thalamus. The
  nuclei are in the right places, with shifted borders. The largest reach 0.54–0.68 (VA parvocellular 0.65, medial
  pulvinar 0.64, lateral posterior 0.68), except the generic `thalamus` label (0.26) and the reticular nucleus (0.38).
- Brainstem: 30 % same label, 92 % stay in the brainstem. The basis pontis is one compact `pontine_nucleus` block in
  e004, but `pons` with scattered pontine-nucleus voxels in NextBrain (pons Dice 0.005 in this subject).
- Left hippocampus (55 subfield / layer labels): 41 % same label, 87 % stay hippocampal. The layered CA / dentate /
  subiculum pattern is reproduced (rostral subiculum 0.61, CA1 pyramidal layer 0.58, caudal subiculum 0.63). The thin
  strata (lacunosum-moleculare 0.2–0.3) and CA4 (0.14) are poor; the temporal horn is labeled ventricle.

## 6
- Same numbers as in the nxb18 evaluation (same voxels): ventricles 24.9–26.7 mL, 9 % (T1w), 21 % (T2w), 25 % (FLAIR)
  on NextBrain tissue; CSF 157–179 mL, 12–13 % (T1w, T2w) and 37 % (FLAIR) on NextBrain tissue.

## 7
- Worst cases: T1w `sub-R0996` 0.182, `sub-R0911` 0.199, `sub-R1001` 0.200; FLAIR `sub-R0790` 0.167, `sub-R0757` 0.167,
  `sub-R0752` 0.182; T2w `sub-R0757` 0.190, `sub-R0821` 0.191, `sub-P0019` 0.194.
- `sub-R0996` T1w and `sub-R0757` T2w have strongly enlarged ventricles: the deep nuclei are compressed and the small
  periventricular structures disagree. `sub-R0790` FLAIR is a noisy image; the e004 labels look plausible there, but
  NextBrain's deep nuclei differ.
- No case fails; the worst are only 0.03–0.07 below their contrast's median.

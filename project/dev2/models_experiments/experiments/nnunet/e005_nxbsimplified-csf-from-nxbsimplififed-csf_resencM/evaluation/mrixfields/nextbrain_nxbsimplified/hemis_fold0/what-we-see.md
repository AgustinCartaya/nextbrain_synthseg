Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-05
from the executed notebook and checked against results/*.csv and confusion_7T.npz. Comparisons with e004 (same label
space, images from the nxb18 tree) are for context only (its own leaf, same cases and reference).

## 1
- Mean Dice over the 230 structures per case: T1w 0.236 ± 0.013 (min 0.181), FLAIR 0.207 ± 0.014 (min 0.165),
  T2w 0.210 ± 0.010 (min 0.185). T1w is best on every size group (section 2). The spread between cases is small: the
  low mean comes from the many tiny structures, not from failed cases.
- e004: 0.252 / 0.210 / 0.216, so e005 is lower by 0.016 (T1w), 0.004 (FLAIR), 0.006 (T2w).

## 2
- Dice follows size (Pearson r between log volume and mean Dice 0.73–0.76).
- Mean Dice per size group: < 0.064 mL (124 structures) 0.09–0.12; 0.064–0.64 mL (74) 0.27–0.30; > 0.64 mL (32)
  0.48–0.52 (T1w highest). Structures with mean Dice < 0.1: 73 (T1w), 86 (FLAIR), 93 (T2w), of which 62–81 are < 0.064 mL.
  Every size group is 0.003–0.017 below e004 (the largest gap on T1w).
- Every structure is predicted somewhere in at least one case, except label 451 on FLAIR and 405 on T2w.
- Large structures with low Dice: granular layer of the cerebellar cortex (40 mL, 0.12–0.13), pons (6.4 mL, 0.02–0.05),
  white matter of brainstem 611 (5.2 mL, 0.11–0.15), dentate nucleus (1.0 mL, 0.04–0.34). Section 4: definition
  differences, as in e004.

## 3
- Best: forebrain WM (0.83–0.92), putamen (0.82–0.89), head of caudate (0.79–0.88), cortex (0.79–0.85). Then fine
  nuclei: external / internal globus pallidus 0.73–0.77, white matter of cerebellum 0.69–0.76, accumbens core 0.69–0.72,
  `lateral_nucleus` (377) 0.67–0.74, basolateral amygdala 0.63–0.68, parvocellular VA 0.60–0.65, medial pulvinar
  0.57–0.61.
- Worst among structures > 0.064 mL: brainstem nuclei (dorsal raphe 0.01–0.04, ventral tegmental area 0.04–0.06),
  `pons`, hippocampal strata of CA1–CA3 (0.02–0.14), small thalamic nuclei (inferior pulvinar, VPM, central lateral
  0.02–0.17) and 611.
- Mean over the fine structures of each nxb18 region (T1w): thalamus 0.21 (66 nuclei), hypothalamus 0.22–0.23, gray
  matter region 0.23 (66), gray brainstem nuclei 0.09.
- Vs e004 per structure (|Δ| > 0.02): T1w 31 better / 88 worse, FLAIR 49 / 66, T2w 40 / 60. Largest drops: periaqueductal
  gray (−0.26 / −0.20 T1w / FLAIR), ventral pallidum, midbrain (−0.13), alveus (−0.10). Largest gains are small
  structures (claustrum +0.08 T1w, dentate nucleus +0.11 FLAIR, some CA1 / CA2 strata +0.07 to +0.12).

## 4
- Volume-weighted, 84.3 % (T1w), 75.2 % (FLAIR), 77.7 % (T2w) of NextBrain's labeled voxels get the same label (e004
  84.5 / 75.2 / 77.8). About 4 % go to another structure of the same nxb18 region; 9–15 % to another region and
  2.3–5.9 % to CSF / ventricles.
- Per structure (each weighted equally): 25–30 % same label, 28–30 % another structure of the same region, 35–41 %
  another region. As in e004, for a typical fine structure about as many voxels go to a neighbour in the same region as
  are right.
- By region (T1w): within-region confusion dominates in the gray hypothalamus (27 % same / 47 % same region), the gray
  matter region (28.5 / 43) and cerebellum GM (40 / 36). Across-region errors dominate in cerebellar other (89 %), gray
  brainstem nuclei (73 %), hippocampal WM (55 %) and gray thalamus (44 %).
- Destinations (T1w / FLAIR): NextBrain `pons` → `pontine_nucleus` (64 / 71 %). Dentate nucleus → white matter of
  cerebellum 846 (96 % T1w). Cerebellar granular layer → molecular layer (66 % T1w). Substantia nigra compact →
  reticular (55 % T1w). The generic `thalamus` label is right on 23 % (T1w).
- Same definition differences as e004: e005 predicts `pons` 2.9 mL and `pontine_nucleus` 7.1 mL (NextBrain 6.4 / 1.6 mL),
  granular layer 6.3 mL and molecular layer 63.1 mL (NextBrain 39.9 / 40.8 mL; T1w means). The images synthesised
  from the full tree did not change them: they come from the training labels, which are the same as e004's.

## 5
- Representative subject `sub-P0005` (T1w 0.232, FLAIR 0.210, T2w 0.211; medians 0.237 / 0.205 / 0.210).
- Thalamus (66 nuclei): 34 % of NextBrain's thalamic voxels get the same nucleus, 88 % stay in the thalamus. Largest
  nuclei: VA parvocellular 0.60, medial pulvinar 0.56, anterior pulvinar 0.54, lateral posterior 0.50; the generic
  `thalamus` label 0.19, reticular nucleus 0.25.
- Brainstem: 25 % same label, 90 % stay in the brainstem; `pons` Dice 0.012 in this subject.
- Left hippocampus (55 subfield / layer labels): 32 % same label, 85 % stay hippocampal. Subiculum 0.53–0.57, CA1
  pyramidal layers 0.41–0.49; lacunosum-moleculare 0.19–0.25, CA4 0.21, alveus 0.19.

## 6
- Same numbers as in the nxb18 evaluation (same voxels): ventricles 24.9–28.9 mL, 9 % (T1w), 21 % (T2w), 28 % (FLAIR)
  on NextBrain tissue; CSF 162–169 mL, 12–13 % (T1w, T2w) and 32 % (FLAIR) on NextBrain tissue.

## 7
- Worst cases: T1w `sub-R0996` 0.181, `sub-R1001` 0.188, `sub-R0826` 0.195; FLAIR `sub-R0790` 0.165, `sub-R0768` 0.177,
  `sub-R0817` 0.185; T2w `sub-R0821` 0.185, `sub-R0757` 0.186, `sub-P0019` 0.190.
- `sub-R0996` T1w, `sub-R0790` FLAIR and `sub-R0757` T2w were also among e004's worst cases.
- No case fails; the worst are only 0.025–0.056 below their contrast's median.

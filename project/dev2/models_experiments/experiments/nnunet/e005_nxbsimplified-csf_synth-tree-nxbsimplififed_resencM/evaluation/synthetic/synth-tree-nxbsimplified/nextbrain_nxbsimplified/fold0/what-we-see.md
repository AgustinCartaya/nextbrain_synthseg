Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-10
from the executed notebook and checked against results/*.csv and confusion.npz. e005 fold 0 on synthetic case-0
images (template 0 = case-1, held out by fold 0): all_gaussians 31 images (> 200 intensity classes, resolution
0.40–0.56 mm), 20l_gaussians 35 images (12–14 classes, 2.24–2.98 mm). 232 structures, synthetic GT.
These images come from the same generator as e005's training data (nxbsimplified intensity tree).

## 1
- Mean Dice over the 232 structures: all_gaussians 0.338 ± 0.014 (0.306–0.363), 20l_gaussians 0.313 ± 0.018
  (0.276–0.347). The all_gaussians images have the higher Dice (+0.025).
- e005's Dice is higher than e004's on both sets (e004 on the same images: all_gaussians 0.297, 20l_gaussians 0.276;
  `e004_.../evaluation/synthetic/synth-tree-nxbsimplified/nextbrain_nxbsimplified/fold0`).
- Little effect of the generator contrast inside a set (all_gaussians: T1 0.342, T2 0.339, PD 0.336, FLAIR 0.328;
  20l_gaussians 0.308–0.316).
- The mean absolute relative volume error (~170 %) is dominated by the very small structures and is not informative.

## 2
- Dice follows size (Pearson r between log volume and mean Dice 0.78 all_gaussians, 0.79 20l_gaussians).
- all_gaussians: < 0.064 mL (143 structures) 0.213, 50 below 0.1; 0.064–0.64 mL (71) 0.491; > 0.64 mL (18) 0.728.
- 20l_gaussians: 0.187 (141, 53 below 0.1) / 0.457 (72) / 0.694 (19). Every structure is predicted in at least one image.

## 3
- Best (all_gaussians): forebrain WM 0.946, cortex 0.943, putamen 0.943, head of caudate 0.896, ventricles 0.881,
  internal pallidum 0.866, pontine nucleus 0.843, external pallidum 0.837, cerebellar WM 0.810, body of caudate 0.807,
  CSF 0.794.
- Worst among structures > 0.064 mL: thin hippocampal strata (uncal CA3 pyramidale 0.165, rostral CA1 radiatum 0.175 /
  oriens 0.193, uncal CA2 0.218–0.234, rostral CA4 0.225), small thalamic nuclei (pulvinar anterior / inferior 0.264,
  central lateral 0.262), and the large granular layer of the cerebellar cortex (18.3 mL, 0.272), fornix 0.278.
- By nxb18 region (all_gaussians): ventricles 0.881, pallidum 0.852, cerebellum WM 0.810, CSF 0.794 … gray matter
  0.256 (66 fine structures, mostly hippocampal / amygdalar), hippocampal WM 0.196.

## 4
- Volume-weighted, 88.6 % of the reference voxels get the same label on all_gaussians (84.8 % on 20l_gaussians),
  3.5 % another structure of the same nxb18 region, 7.4 % another region, 0.5 % background.
- Each structure weighted equally: 37.2 % same label, 31.2 % same region, 29.6 % another region (20l_gaussians 34.4 /
  31.1 / 31.8): the errors on small structures go to neighbours as often inside the region as across it.
- Cerebellar granular layer → molecular layer 67 % (only 22 % right), dentate nucleus → cerebellar WM 31 %,
  pons → pontine nucleus 17 %, SN compact right on 37 % (→ midbrain 27 %, red nucleus 17 %).

## 5
- Median-Dice images: all_gaussians synth_00650 (T2, 233 classes, 0.40 mm, Dice 0.338), 20l_gaussians synth_00960
  (T2, 14 classes, 2.24 mm, Dice 0.311). Large structures are clean; the
  disagreement concentrates on the borders between fine nuclei (thalamus, hippocampus, brainstem) and in the
  cerebellar cortex layers.
- synth_00650: thalamus 48 % of the voxels get the same nucleus, 96 % stay in the thalamus; brainstem 71 % / 94 %;
  hippocampus 33 % / 82 % (rostral subiculum 0.67, CA1 pyramidale 0.52, the thin strata 0.1–0.3).

## 6
- Ventricles Dice 0.881 all_gaussians (0.45–0.96), 0.806 20l_gaussians (0.41–0.94); CSF 0.794 (0.55–0.94) vs
  0.658 (0.32–0.86). Both volumes are slightly underestimated on average (CSF 72.8 vs 81.1 mL all_gaussians).
- Under the predicted CSF: 89 % reference CSF on all_gaussians (80 % on 20l_gaussians), the rest mostly cortex.

## 7
- 191 of the 232 structures have a higher Dice on all_gaussians than on 20l_gaussians (mean +0.026, median +0.020).
- The largest gaps are in CSF (+0.136), cerebellar other (+0.084), ventricles (+0.076), putamen (+0.065) and pallidum
  (+0.060): the structures whose contrast is lost when the image is low resolution. Cortex / hippocampus / thalamus
  change least (+0.01–0.03): they are hard in both sets.
- Few structures have a higher Dice on 20l_gaussians, all tiny (parasubthalamic nucleus, central amygdala
  subdivisions, < 0.06 mL; differences ≤ 0.09).

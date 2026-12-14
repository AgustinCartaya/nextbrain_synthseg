Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-10
from the executed notebook and checked against results/*.csv and confusion.npz. e004 fold 0 on synthetic case-0
images of nxb-5subj-csf/nxbsimplified/v0 (template 0 = case-1, held out by fold 0): all_gaussians 31 images
(> 200 intensity classes, resolution 0.40–0.56 mm), 20l_gaussians 35 images (12–14 classes, 2.24–2.98 mm).
232 structures, synthetic GT. **e004 was trained on images of another generator setting** (nxb18 intensity tree:
19 intensity classes), so these images are outside its training distribution; same label maps and label space.
Same images as e005's leaf `e005_.../evaluation/synthetic/synth-tree-nxbsimplified/nextbrain_nxbsimplified/fold0` (comparable numbers).

## 1
- Mean Dice over the 232 structures: all_gaussians 0.297 ± 0.019 (0.258–0.338), 20l_gaussians 0.276 ± 0.018
  (0.229–0.310). The all_gaussians images have the higher Dice (+0.021).
- e005's Dice is higher than e004's on both sets (e005: all_gaussians 0.338, 20l_gaussians 0.313).
- Little effect of the generator contrast inside a set (all_gaussians: T2 0.302, T1 0.295, FLAIR 0.293, PD 0.292;
  20l_gaussians: T1 lowest 0.264, others 0.278–0.280).

## 2
- Dice follows size (Pearson r between log volume and mean Dice 0.76 in both sets).
- all_gaussians: < 0.064 mL (143 structures) 0.179, 59 below 0.1; 0.064–0.64 mL (71) 0.438, 2 below 0.1;
  > 0.64 mL (18) 0.681.
- 20l_gaussians: 0.160 (141, 66 below 0.1) / 0.404 (72, 2 below 0.1) / 0.649 (19).
- e005's Dice is higher than e004's in every size group of both sets (e005 all_gaussians 0.213 / 0.491 / 0.728).

## 3
- Best (all_gaussians): cortex 0.948, forebrain WM 0.943, putamen 0.936, head of caudate 0.880, internal pallidum
  0.843, ventricles 0.841, external pallidum 0.811, CSF 0.810, cerebellar WM 0.801, pontine nucleus 0.783.
- Worst among structures > 0.064 mL: thin hippocampal strata (rostral CA1 oriens 0.060, radiatum 0.100, uncal CA2
  0.114–0.147, rostral CA4 0.138, uncal CA3 0.155), inferior pulvinar 0.146, stria terminalis 0.205, alveus 0.235.
- By nxb18 region (all_gaussians): ventricles 0.841, pallidum 0.827, CSF 0.810, cerebellum WM 0.801 … gray matter
  0.221, hippocampal WM 0.123. White brainstem nuclei 0.366 (e005 0.530).

## 4
- Volume-weighted, 88.6 % of the reference voxels get the same label on all_gaussians (84.6 % on 20l_gaussians),
  3.5 % another structure of the same region, 7.3 % another region, 0.6 % background.
- Each structure weighted equally: 31.8 % same label, 31.7 % same region, 33.2 % another region (20l_gaussians 29.6 /
  31.5 / 35.4); e005 gets more of them right (37.2 % on all_gaussians).
- The pons / pontine nucleus confusion seen on MRIxFields is here too: pons → pontine nucleus 37 % (pons right 39 %),
  brainstem WM → pontine nucleus 41 % (right 49 %); for e005 17 % and 18 %. Alveus → forebrain WM 34 % (right 24 %).
- Cerebellar granular layer → molecular layer 66 % (right 24 %), dentate nucleus → cerebellar WM 27 %, as for e005.

## 5
- Median-Dice images: all_gaussians synth_00580 (T1, 233 classes, 0.44 mm, Dice 0.299), 20l_gaussians synth_00660
  (FLAIR, 13 classes, 2.68 mm, Dice 0.275).
- synth_00580: thalamus 45 % of the voxels get the same nucleus, 91 % stay in the thalamus; brainstem 56 % / 90 %
  (brainstem WM 0.306, inferior olive 0.042); hippocampus 34 % / 79 %.

## 6
- Ventricles Dice 0.841 all_gaussians (0.34–0.96), 0.732 20l_gaussians (0.21–0.93); CSF 0.810 (0.53–0.95) vs
  0.680 (0.34–0.86). e004's CSF Dice is higher than e005's on both sets (e005 0.794 / 0.658); e005's ventricle
  Dice is higher than e004's on both (e005 0.881 / 0.806).
- Under the predicted CSF: 88 % reference CSF on all_gaussians (78 % on 20l_gaussians), the rest mostly cortex.

## 7
- 170 of the 232 structures have a higher Dice on all_gaussians than on 20l_gaussians (mean +0.022, median +0.014).
- The largest gaps are in cerebellar other (+0.143: the deep cerebellar nuclei), CSF (+0.130), ventricles (+0.109),
  pallidum (+0.078) and putamen (+0.073). Thalamus is the same in both sets (gray −0.002, white +0.004).
- The structures with a higher Dice on 20l_gaussians are small thalamic / basal forebrain nuclei (MD central part,
  diagonal band, anteromedial nucleus; differences ≤ 0.09).

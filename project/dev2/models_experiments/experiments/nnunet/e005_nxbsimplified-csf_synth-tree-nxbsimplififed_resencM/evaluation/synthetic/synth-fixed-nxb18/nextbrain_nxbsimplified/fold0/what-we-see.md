Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-11
from the executed notebook and checked against results/*.csv and confusion.npz. e005 fold 0 on synthetic case-0
images of nxb-5subj-csf/nxb18/v0 (template 0 = case-1, held out by fold 0): case-0_first-50 = 50 images, 19
intensity classes each, resolution 0.40–2.88 mm, generator contrasts T2 16, PD 13, FLAIR 13, T1 8.
232 structures, synthetic GT. **e005 was trained on images of another generator setting** (nxbsimplified intensity
tree: up to 233 intensity classes), so these images are outside its training distribution; same label maps and label
space. Same images as e004's leaf `e004_.../evaluation/synthetic/synth-fixed-nxb18/nextbrain_nxbsimplified/fold0`
(comparable numbers).

## 1
- Mean Dice over the 232 structures: 0.296 ± 0.020 (0.228–0.325) over the 50 images.
- e004's Dice is higher than e005's on these images (e004: 0.338).
- Generator contrast: T1 0.301, T2 0.300, FLAIR 0.298, PD 0.285 (PD lowest).
- The Dice goes down with coarser acquisition resolution (Pearson r −0.32): images < 1 mm 0.305, ≥ 1 mm 0.292.

## 2
- Dice follows size (Pearson r between log volume and mean Dice 0.77).
- < 0.064 mL (138 structures) 0.175, 58 below 0.1; 0.064–0.64 mL (76) 0.425, none below 0.1; > 0.64 mL (18) 0.673.
- e004's Dice is higher than e005's in every size group (e004 0.210 / 0.485 / 0.704).

## 3
- Best: cortex 0.931, forebrain WM 0.923, putamen 0.919, head of caudate 0.882, ventricles 0.874, internal pallidum
  0.799, pontine nucleus 0.784, cerebellar WM 0.776, external pallidum 0.764, body of caudate 0.737, CSF 0.716.
- Worst among structures > 0.064 mL: thin hippocampal strata (rostral CA1 radiatum 0.110, oriens 0.133, uncal CA2
  lacunosum-moleculare 0.144), diagonal band 0.135, mammillothalamic tract 0.150, stria terminalis 0.174, alveus
  0.187, inferior cerebellar peduncle 0.190, SN compact 0.229.
- By nxb18 region: ventricles 0.874, pallidum 0.782, cerebellum WM 0.776, CSF 0.716 … gray matter 0.229, hippocampal
  WM 0.156. Gray / white brainstem nuclei 0.332 / 0.370 (e004 0.450 / 0.482).

## 4
- Volume-weighted, 86.3 % of the reference voxels get the same label, 3.6 % another structure of the same region,
  9.1 % another region, 1.0 % background.
- Each structure weighted equally: 32.6 % same label, 33.4 % same region, 31.8 % another region (e004: 37.1 % same
  label, 26.5 % another region).
- Pons → superior cerebellar peduncle 18 %, → pontine nucleus 10 % (pons right 48 %); brainstem WM → pontine
  nucleus 23 % (right 65 %). SN compact goes mostly to brainstem WM (31 %) and midbrain (25 %), right 17 %.
- Cerebellar granular layer → molecular layer 68 % (right 22 %), dentate nucleus → cerebellar WM 41 % (right 58 %).

## 5
- Median-Dice image: synth_00160 (T1, 1.20 mm, Dice 0.300).
- synth_00160: thalamus 47 % of the voxels get the same nucleus, 94 % stay in the thalamus; brainstem 60 % / 93 %
  (inferior cerebellar peduncle 0.000, SN compact 0.148); hippocampus 30 % / 79 % (alveus 0.146).

## 6
- Ventricles Dice 0.874 (0.40–0.93); CSF 0.716 (0.12–0.93). Predicted CSF volume 64.1 mL vs 74.6 mL reference
  (under-segmented by 14 %).
- Under the predicted CSF: 86 % reference CSF, 7 % cortex.
- e004 and e005 are about equal on both (e004 ventricles 0.878, CSF 0.723; e004 higher by < 0.01).

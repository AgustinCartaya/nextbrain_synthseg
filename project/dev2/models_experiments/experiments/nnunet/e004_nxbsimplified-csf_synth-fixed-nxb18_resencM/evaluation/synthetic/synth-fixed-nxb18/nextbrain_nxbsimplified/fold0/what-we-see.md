Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-11
from the executed notebook and checked against results/*.csv and confusion.npz. e004 fold 0 on synthetic case-0
images of nxb-5subj-csf/nxb18/v0 (template 0 = case-1, held out by fold 0): case-0_first-50 = 50 images, 19
intensity classes each, resolution 0.40–2.88 mm, generator contrasts T2 16, PD 13, FLAIR 13, T1 8.
232 structures, synthetic GT. **These images come from e004's own generator setting** (nxb18 intensity tree), on a
template fold 0 did not train on. Same images as e005's leaf
`e005_.../evaluation/synthetic/synth-fixed-nxb18/nextbrain_nxbsimplified/fold0` (comparable numbers).

## 1
- Mean Dice over the 232 structures: 0.338 ± 0.035 (0.268–0.391) over the 50 images.
- e004's Dice is higher than e005's on these images (e005: 0.296).
- Generator contrast: T1 0.352, T2 0.345, FLAIR 0.341, PD 0.320 (PD lowest).
- The Dice goes down with coarser acquisition resolution (Pearson r −0.46): images < 1 mm 0.364, ≥ 1 mm 0.327.

## 2
- Dice follows size (Pearson r between log volume and mean Dice 0.77).
- < 0.064 mL (138 structures) 0.210, 51 below 0.1; 0.064–0.64 mL (76) 0.485, none below 0.1; > 0.64 mL (18) 0.704.
- e004's Dice is higher than e005's in every size group (e005 0.175 / 0.425 / 0.673).

## 3
- Best: cortex 0.931, forebrain WM 0.923, putamen 0.923, ventricles 0.878, head of caudate 0.877, pontine nucleus
  0.850, internal pallidum 0.833, external pallidum 0.798, cerebellar WM 0.780, facial nucleus 0.743, CSF 0.723.
- Worst among structures > 0.064 mL: thin hippocampal strata (rostral CA1 oriens 0.150, uncal CA2 lacunosum-
  moleculare 0.173, uncal CA3 pyramidale 0.176), inferior pulvinar 0.151, cerebellar granular layer 0.249 (18 mL),
  fornix 0.272, alveus 0.283.
- By nxb18 region: ventricles 0.878, pallidum 0.815, cerebellum WM 0.780, CSF 0.723 … gray matter 0.252, hippocampal
  WM 0.225.

## 4
- Volume-weighted, 86.7 % of the reference voxels get the same label, 3.6 % another structure of the same region,
  8.9 % another region, 0.9 % background.
- Each structure weighted equally: 37.1 % same label, 34.2 % same region, 26.5 % another region (e005: 32.6 % same
  label, 31.8 % another region).
- Pons → pontine nucleus 9 % only (pons right 61 %); brainstem WM → pontine nucleus 21 % (right 70 %). The large
  pons / pontine nucleus confusion of e004 on the nxbsimplified-tree images (37 % / 41 %) is mostly gone on its own
  images.
- Cerebellar granular layer → molecular layer 68 % (right 21 %), dentate nucleus → cerebellar WM 26 %.

## 5
- Median-Dice image: synth_00085 (T2, 1.71 mm, Dice 0.345).
- synth_00085: thalamus 51 % of the voxels get the same nucleus, 93 % stay in the thalamus; brainstem 70 % / 94 %
  (pontine nucleus 0.872, pons 0.622); hippocampus 37 % / 80 % (alveus 0.239).

## 6
- Ventricles Dice 0.878 (0.52–0.93); CSF 0.723 (0.10–0.94). Predicted CSF volume 65.5 mL vs 74.6 mL reference
  (under-segmented by 12 %).
- Under the predicted CSF: 85 % reference CSF, 7 % cortex.
- e004 and e005 are about equal on both (e005 ventricles 0.874, CSF 0.716; e004 higher by < 0.01).

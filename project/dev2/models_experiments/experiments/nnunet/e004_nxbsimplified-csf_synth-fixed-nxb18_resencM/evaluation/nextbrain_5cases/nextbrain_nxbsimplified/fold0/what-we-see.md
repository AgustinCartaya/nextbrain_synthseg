Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-10
from the executed notebook and checked against results/*.csv and confusion.npz. 5 ex vivo hemispheres, 231 structures,
manual reference. case-1 = held out by fold 0; case-2 … case-5 = training templates (label maps seen in training).

## 1
- Mean Dice over the 231 structures: 0.279 ± 0.034 (case-1 0.246, case-2 0.320, case-3 0.312, case-4 0.267,
  case-5 0.253). The held-out case-1 has the lowest Dice (case-1 0.246 vs 0.288 mean of the 4 training templates).
- e004's Dice here is higher than e004's Dice on MRIxFields 7T against automatic NextBrain (0.21–0.25, 230 structures), on a manual reference that
  uses the same definitions as the training labels, but 4 of the 5 label maps were seen in training.

## 2
- Dice follows size (Pearson r between log volume and mean Dice 0.79).
- Per size group: < 0.064 mL (129 structures) 0.153, 53 of them below 0.1; 0.064–0.64 mL (84) 0.400, 4 below 0.1;
  > 0.64 mL (18) 0.621, none below 0.1. Every structure is predicted in at least one case.

## 3
- Best: putamen 0.895, forebrain WM 0.876, head of caudate 0.795, external globus pallidus 0.794, cortex 0.782,
  amygdala `lateral_nucleus` 0.766, internal globus pallidus 0.746, cerebellar WM 0.736, pontine nucleus 0.730,
  ventricles 0.724.
- Worst among structures > 0.064 mL: septum pellucidum 0.000, optic nerve 0.001, stratum oriens of rostral CA1 0.057,
  optic chiasm 0.072, anterior olfactory nucleus 0.151, fornix 0.152, then small thalamic nuclei, thin hippocampal
  strata and SN compact (0.16–0.23).
- By nxb18 region (mean of its fine structures): pallidum 0.770, cerebellum WM 0.736, ventricles 0.724, putamen 0.621,
  caudate + accumbens 0.593; lowest gray hypothalamus 0.133, white hypothalamus 0.166, hippocampal WM 0.220, gray
  thalamus and gray brainstem nuclei 0.230.

## 4
- Volume-weighted, 72.4 % of the reference voxels get the same label, 3.7 % another structure of the same region,
  9.9 % another region, 4.0 % background and 10.0 % CSF. Per structure (each weighted equally): 28.2 / 25.7 / 30.5 /
  13.5 / 2.0 %: as on MRIxFields, a typical fine structure loses about as many voxels to neighbours of its own region
  as it keeps.
- Background takes about a third of the WM-region (34.6 %), gray hypothalamus (34.0 %), gray and white brainstem
  nuclei (31.7 / 29.3 %) voxels: structures on the cut surface of the hemisphere (midline, brainstem cut, optic
  structures) that the model leaves unlabeled.
- **The MRIxFields definition mismatches mostly disappear on this manual reference:** `pons` is right on 51 % (2–6 % on
  MRIxFields), `pontine_nucleus` on 74 %; the dentate nucleus is right on 53 % (45 % → cerebellar WM).
- **What stays:** the reference cerebellar cortex is a salt-and-pepper mix of granular and molecular layer (22.8 /
  26.6 mL); the model predicts a smooth, molecular-dominated cortex (granular layer → molecular 61 %, right 15 %).
  SN compact is right on only 17 % (→ midbrain 33 %, pontine nucleus 19 %).

## 5
- All cases: the large structures match. The main visible disagreement is CSF (navy): the model puts CSF in the sulci
  and along the pial surface where the reference labels cortex (the ex vivo sulci are partly collapsed), and the
  salt-and-pepper cerebellar cortex of the reference.
- Held-out case-1, thalamus (66 nuclei): 39 % of the reference thalamic voxels get the same nucleus, 81 % stay in
  the thalamus; medial pulvinar 0.68, VA parvocellular 0.59, lateral posterior 0.57; the generic `thalamus` label 0.25.
- Brainstem: 47 % same label, 79 % stay in the brainstem; pontine nucleus 0.63, superior cerebellar peduncle 0.62,
  medulla 0.56, pons 0.43.
- Hippocampus (55 labels): 26 % same label, 73 % stay hippocampal; rostral subiculum 0.50, CA1 pyramidal layer 0.50,
  thin strata and uncal CA2 / CA3 poor (0.02–0.17).

## 6
- Ventricles: Dice 0.68–0.78; predicted 13.1–19.3 mL vs 9.3–14.8 mL in the reference (larger in every case).
- CSF: 54–80 mL predicted per case, 72–91 % of it on labeled reference tissue; under the predicted CSF the reference
  has cortex (72 %), background (17 %) and cerebellar cortex (9 %).
- Total labeled volume (all labels incl. CSF) within −2.7 % to +4.4 % of the reference.

## 7
- e004's Dice on the held-out case-1 is lower than its mean Dice on the 4 training templates in every size group
  (case-1 vs training templates): < 0.064 mL 0.117 vs 0.162, 0.064–0.64 mL 0.367 vs 0.408, > 0.64 mL 0.609 vs 0.624.
  149 of 231 structures have a lower Dice on case-1 (mean difference case-1 minus training templates −0.042).
- The difference is largest for the small structures, where the training labels of the same subject help most. Only case-1
  is a fair test of fold 0 on this set.

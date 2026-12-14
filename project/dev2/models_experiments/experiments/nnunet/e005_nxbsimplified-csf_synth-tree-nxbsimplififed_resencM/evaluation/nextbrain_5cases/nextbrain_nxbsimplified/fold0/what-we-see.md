Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-10
from the executed notebook and checked against results/*.csv and confusion.npz. 5 ex vivo hemispheres, 231 structures,
manual reference. case-1 = held out by fold 0; case-2 … case-5 = training templates (label maps seen in training).

## 1
- Mean Dice over the 231 structures: 0.308 ± 0.043 (case-1 0.262, case-2 0.358, case-3 0.349, case-4 0.294,
  case-5 0.278). The held-out case-1 has the lowest Dice (case-1 0.262 vs 0.320 mean of the 4 training templates).
- e005's Dice is higher than e004's on every case (e004 0.246–0.320, e005 0.262–0.358; paired comparison in
  `evaluation/nextbrain_5cases/nxbsimplififed/e004_hemis_vs_e005_hemis/`). On MRIxFields 7T it was the opposite: e004's Dice
  was higher than e005's.

## 2
- Dice follows size (Pearson r between log volume and mean Dice 0.78).
- Per size group: < 0.064 mL (129 structures) 0.184, 40 of them below 0.1; 0.064–0.64 mL (84) 0.429, 3 below 0.1;
  > 0.64 mL (18) 0.637, none below 0.1. Every structure is predicted in at least one case.

## 3
- Best: putamen 0.901, forebrain WM 0.873, cortex 0.822, head of caudate 0.816, external globus pallidus 0.792,
  amygdala `lateral_nucleus` 0.779, internal globus pallidus 0.767, pontine nucleus 0.756, accumbens core 0.739,
  cerebellar WM 0.734.
- Worst among structures > 0.064 mL: optic nerve 0.000, septum pellucidum 0.008, optic chiasm 0.064, stria
  medullaris 0.156, stratum oriens of rostral CA1 0.177, fornix 0.181, and the large granular layer of the cerebellar
  cortex (22.8 mL, 0.207).
- By nxb18 region (mean of its fine structures): pallidum 0.780, cerebellum WM 0.734, ventricles 0.708, putamen 0.631,
  caudate + accumbens 0.597, SN + STN + red nucleus 0.474; lowest gray hypothalamus 0.153, white hypothalamus 0.203.

## 4
- Volume-weighted, 75.7 % of the reference voxels get the same label, 3.7 % another structure of the same region,
  10.1 % another region, 3.9 % background and 6.6 % CSF. Per structure (each weighted equally): 31.4 / 26.1 / 28.0 /
  13.3 / 1.2 %.
- Background takes about a third of the WM-region (34.1 %), gray hypothalamus (33.4 %) and brainstem-nuclei
  (29.5–32.2 %) voxels: structures on the cut surface of the hemisphere left unlabeled.
- `pons` right on 55 %, `pontine_nucleus` on 74 % (no pons / pontine-nucleus swap here, unlike MRIxFields).
- The cerebellar granular layer goes to the molecular layer (64 %, right 13 %): the reference cortex is a salt-and-
  pepper granular / molecular mix, the prediction a smooth molecular-dominated cortex. The dentate nucleus goes to
  cerebellar WM (78 %, right 21 %). SN compact right on 27 %.

## 5
- All cases: the large structures match. The main visible disagreement is CSF (navy) in the sulci and along the pial
  surface where the reference labels cortex, and the salt-and-pepper cerebellar cortex of the reference.
- Held-out case-1, thalamus (66 nuclei): 41 % same nucleus, 82 % stay in the thalamus; medial pulvinar 0.71, lateral
  posterior 0.61, VA parvocellular 0.59; the generic `thalamus` label 0.24.
- Brainstem: 48 % same label, 79 % stay in the brainstem; pontine nucleus 0.65, medulla 0.59, inferior olive 0.54,
  pons 0.44.
- Hippocampus (55 labels): 29 % same label, 77 % stay hippocampal; rostral subiculum 0.56, CA1 pyramidal layer 0.54,
  uncal CA2 / CA3 and the thin strata poor (0.10–0.20).

## 6
- Ventricles: Dice 0.68–0.76; predicted 13.7–22.9 mL vs 9.3–14.8 mL in the reference (larger in every case).
- CSF: 31–64 mL predicted per case, 67–87 % of it on labeled reference tissue; under the predicted CSF the reference
  has cortex (66 %), background (22 %) and cerebellar cortex (10 %).
- Total labeled volume (all labels incl. CSF) within −2.6 % to +4.2 % of the reference.

## 7
- e005's Dice on the held-out case-1 is lower than its mean Dice on the 4 training templates in every size group
  (case-1 vs training templates): < 0.064 mL 0.129 vs 0.197, 0.064–0.64 mL 0.390 vs 0.439, > 0.64 mL 0.618 vs 0.642.
  153 of 231 structures have a lower Dice on case-1 (mean difference case-1 minus training templates −0.058).
- Only case-1 is a fair test of fold 0 on this set.

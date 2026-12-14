Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-10 from the
executed notebook and checked against results/*.csv and both confusion.npz.
e004 = images from the nxb18 intensity tree; e005 = images from the nxbsimplified intensity tree (same label maps, same
233-label space). 5 ex vivo hemispheres, 231 structures, manual reference; case-1 held out by fold 0, case-2 … case-5
training templates. **Δ = Dice(e004) − Dice(e005): Δ < 0 means e005 has the higher Dice, Δ > 0 means e004 has it.**
Every comparison below names the model with the higher Dice.

## 1
- **e005 has the higher mean Dice on every case** (Dice e005 vs e004, Δ): case-1 (held out) 0.262 vs 0.246
  (−0.015), case-2 0.358 vs 0.320 (−0.039), case-3 0.349 vs 0.312 (−0.037), case-4 0.294 vs 0.267 (−0.027), case-5
  0.278 vs 0.253 (−0.024); mean 0.308 vs 0.279 (−0.029).
- Per structure (mean Δ over the 5 cases): e005 higher on 174 structures, e004 higher on 56 (Wilcoxon over the
  structures p 2e-19). The same model higher in all 5 cases: e005 on 30 structures, e004 on 5.
- **On MRIxFields 7T against automatic NextBrain it was the other way round:** there e004 had the higher Dice
  (e004 − e005 = +0.004 to +0.016 on the 230 structures). Here e005's advantage is smallest on the held-out case-1
  (0.015).

## 2
- e005 has the higher Dice in every size group and on each of the 5 cases (Dice e005 vs e004):
  < 0.064 mL 0.184 vs 0.153 (e005 higher on 93 structures, e004 on 35), 0.064–0.64 mL 0.429 vs 0.400 (e005 68,
  e004 16), > 0.64 mL 0.637 vs 0.621 (e005 13, e004 5).
- On the held-out case-1, e005's advantage is smaller: 0.012 / 0.023 / 0.009 per size group (Wilcoxon over
  structures p 0.06 / 0.007 / 0.23); on the 4 training templates it is 0.035 / 0.030 / 0.018 (p ≤ 0.002).

## 3
- **Regions where e005 has the higher Dice** (e005 minus e004): SN + STN + red nucleus 0.129 (all 6 structures
  higher with e005), hippocampal WM 0.086 (the strata lacunosum-moleculare), gray / white thalamus 0.044 / 0.040,
  white hypothalamus 0.037, gray brainstem nuclei 0.028, gray-matter region 0.023 (66 structures). Wilcoxon over
  structures p < 0.001 for the thalamus and gray matter.
- **Regions where e004 has the higher Dice** (e004 minus e005): cerebellar other 0.152 (the dentate nucleus; 0.298 on
  case-1), ventricles 0.016 (but e005 higher on case-1 by 0.014), WM region 0.010 (0.042 on case-1).
- Pallidum, putamen, caudate and cerebellum: the two models within 0.010 of each other.
- On the held-out case-1, e005 still has the higher Dice in the thalamus, SN and gray brainstem nuclei (by 0.019 to
  0.093) and in hippocampal WM (by 0.043, vs 0.096 on the training templates).

## 4
- **Structures where e004 has the higher Dice, largest differences (> 0.064 mL; Dice e005 vs e004):** dentate nucleus
  0.278 vs 0.514 (e004 higher on all 5 cases), stria terminalis 0.214 vs 0.399 (all 5), facial nucleus 0.260 vs 0.388
  (but e005 higher on case-1, by 0.203), bed nucleus of the stria terminalis 0.391 vs 0.471, anteroventral thalamic
  nucleus 0.437 vs 0.495.
- **Structures where e005 has the higher Dice, largest differences:** lateroventral STh 0.641 vs 0.465, ventral
  medial thalamic nucleus 0.378 vs 0.226, stratum oriens of rostral CA1 0.177 vs 0.057, stratum lacunosum-moleculare
  of uncal CA1 0.386 vs 0.266, SN reticular 0.442 vs 0.336, SN compact 0.299 vs 0.196, central nucleus of the
  inferior colliculus 0.536 vs 0.434, tail of caudate 0.505 vs 0.407; for most of them e005 is higher on every case.
- The 30 structures with e005 higher on all 5 cases are in gray matter (9), thalamus (9), SN / STN / RN (3) and
  caudate (3), among others; the 5 with e004 higher on all 5 cases include the dentate nucleus and the stria terminalis.

## 5
- e005 puts more reference voxels on the right label: mean over structures 31.4 % (e005) vs 28.2 % (e004),
  volume-weighted 75.7 % vs 72.4 %. e004 puts more voxels in another nxb18 region (30.5 % vs 28.0 % for e005) and in
  CSF (2.0 % vs 1.2 %; volume-weighted 10.0 % vs 6.6 %).
- e004 predicts more CSF than e005 (353 vs 248 mL over the 5 cases), mostly in sulci where the reference has cortex.
- By region, e005 keeps more voxels on the right label almost everywhere (e005 minus e004: SN / STN / RN 13 points,
  hippocampal WM 11, ventricles 7, gray thalamus 5). The exception is cerebellar other, where e004 is 18 points
  higher: the dentate nucleus is right on 53 % with e004 and on 21 % with e005 (e005 puts 78 % of it in cerebellar WM).
- Both models get `pons` right on about half its voxels (e004 51 %, e005 55 %): the pons / pontine-nucleus swap seen
  on MRIxFields is absent for both on this manual reference. Both turn the salt-and-pepper cerebellar granular layer
  into molecular layer (e004 61 %, e005 64 %).

## 6
- Held-out case-1: the two parcellations look alike; the "e004 ≠ e005" panel lights up internal borders of the deep
  nuclei, the cortex / CSF boundary in the sulci (e004 puts more CSF there) and the cerebellar folia.
- Thalamus: same nucleus e005 40.8 % vs e004 39.1 %, in the thalamus 82.0 % vs 81.3 %. Per nucleus it is mixed: e005
  higher on medial pulvinar, lateral posterior and MD; e004 higher on reticular, VPL and lateral dorsal.
- Brainstem: same label e005 47.7 % vs e004 47.3 %, in the brainstem 78.6 % for both. e004 higher on the superior
  cerebellar peduncle (e005 0.48, e004 0.62); e005 higher on the inferior olive (e005 0.54, e004 0.41) and SN
  (reticular e005 0.34, e004 0.25; compact e005 0.32, e004 0.22).
- Hippocampus: same label e005 28.7 % vs e004 25.6 %, in the hippocampus 77.3 % vs 72.7 %; e005 higher on the
  subiculum and CA1.

## 7
- The case where e005 is most above e004: case-2 (a training template), Dice e005 0.358 vs e004 0.320.
- In it, e005 is higher in the thalamus and the tectum: central nucleus of the inferior colliculus by 0.21, rostral
  VPL by 0.18, pretectal region by 0.15, VLc / rostral VL by 0.14, ventral medial nucleus by 0.14. e004 is higher on
  the facial nucleus by 0.46, the stria terminalis by 0.28 and the BNST by 0.16.

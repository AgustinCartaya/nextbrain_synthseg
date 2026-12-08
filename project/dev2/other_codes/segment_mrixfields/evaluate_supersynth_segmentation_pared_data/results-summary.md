# SuperSynth self-consistency on MRIxFields (all brain structures, hemispheres combined)

How consistent SuperSynth is with itself when the same subject is segmented from different contrasts
or field strengths. It gives the ceiling for any model evaluated against SuperSynth on these data.
Same design, metrics and code as the FastNextBrain evaluation
(`../evaluate_fastnexbrain_segmentation_paired_data`), so the two can be compared directly.
All commands are in `run.sh`; plots and visual examples are in `results-visual.ipynb`.

## Data and labels

- Segmentations: `/home/Data/MRIXFIELDS/derivatives/supersynth`, `acq-<C>_desc-supersynth_dseg`, i.e. the
  **0.5 mm release grid** (364x436x364, the same grid as FastNextBrain). SuperSynth itself runs at 1 mm
  (`res-1` files), so these maps are 1 mm segmentations resampled to 0.5 mm, with smoother boundaries than
  FastNextBrain's.
- **Hemispheres combined** with `SuperSynthWholeLUT.txt`: `Left-X` and `Right-X` become one structure `X`,
  whose label is the smaller id (e.g. Thalamus = 10 + 49 -> 10). Labels without a side (3rd/4th-Ventricle,
  Brain-Stem, CSF, WM-hypointensities, Optic-Chiasm) are kept as they are.
- **Brain labels only.** The non-brain SAMSEG-CHARM labels (>= 900: artery, vein, bone, ...) are set to
  background. This gives 25 brain structures in the LUT. 24 of them appear in the data: `Lesion` (99) is never
  segmented, so it does not enter any table.
- Fields: **3T and 7T only**, the same 9 comparisons as FastNextBrain. SuperSynth also has 0.1T, 1.5T and
  5T, which this evaluation does not use.

## Pairs and registration QC

The pairs are the same as for FastNextBrain:

| comparison | P | R | R passing QC |
|---|---|---|---|
| 3T T1w vs T2w   | 20 | 142 | 38 |
| 3T T1w vs FLAIR | 20 | 143 | 78 |
| 3T T2w vs FLAIR | 20 | 142 | 102 |
| 7T T1w vs T2w   | 20 | 0 | – |
| 7T T1w vs FLAIR | 20 | 0 | – |
| 7T T2w vs FLAIR | 20 | 81 | 29 |
| T1w 3T vs 7T    | 20 | 0 | – |
| T2w 3T vs 7T    | 20 | 0 | – |
| FLAIR 3T vs 7T  | 20 | 0 | – |

- **P**: prospective subjects (sub-P0001..P0020), 20 pairs for every comparison.
- **R**: retrospective subjects. They have one session each. At 7T, no R subject has a T1w together with a T2w/FLAIR.

Some retrospective images are not co-registered with the other contrasts of their subject (see the
FastNextBrain summary). On its own, the SuperSynth brain mask is a weak registration proxy. Its boundary
is smooth (1 mm), so brain-mask Dice stays high (>= 0.90) even for clearly misregistered pairs. With a
SuperSynth-only QC, the R pairs that passed still had a mean Dice well below P (e.g. 0.72 vs 0.85 for
3T T1w-T2w). The FastNextBrain mask of the same images predicts the SuperSynth per-pair Dice better
(r = 0.88 vs 0.81). `qc.py` therefore passes a pair only if both checks hold:

1. its SuperSynth brain-mask Dice is >= 0.966, the lowest value of any P pair;
2. its FastNextBrain brain-mask Dice is >= 0.92, the threshold of the FastNextBrain evaluation.

All P pairs pass. The retained R pairs are almost the same as in the FastNextBrain evaluation.
Tables report **R** (all) and **R_qc** (passing). The structure tables use **all_qc** = P + R_qc.

## Metrics: definitions and formulas

Notation, for one pair $p$ = (segmentation $A$, segmentation $B$) of the same subject on the same grid:

- $l$ is a structure label (background 0 is never a structure);
- $A_l$ and $B_l$ are the sets of voxels with label $l$ in $A$ and in $B$, and $|\cdot|$ counts voxels;
- $v$ is the volume of one voxel ($0.5^3 = 0.125$ mm³).

A structure enters the computation for pair $p$ only if it is present in at least one of the two
segmentations, $|A_l| + |B_l| > 0$. $S_p$ is the set of those structures. A structure missing in
both segmentations is skipped. A structure present in only one gets Dice 0 and counts as a full error.

### 1. Per pair and structure (`per_pair_structure.csv`)

**Dice** measures the voxel overlap. It is 1 when $A$ and $B$ label exactly the same voxels as $l$,
and 0 when they share none:

$$\mathrm{Dice}_l = \frac{2\,|A_l \cap B_l|}{|A_l| + |B_l|}$$

**Volume**, in ml:

$$V^A_l = \frac{|A_l|\, v}{1000}, \qquad V^B_l = \frac{|B_l|\, v}{1000}$$

**Signed volume difference** (`vol_diff_ml`). Positive means $B$ is larger. Its sign shows systematic
biases, such as one contrast always giving a larger structure:

$$\Delta V_l = V^B_l - V^A_l$$

**Absolute volume difference** (`abs_vol_diff_ml`): the size of the error in ml, whatever its sign:

$$|\Delta V_l| = |V^B_l - V^A_l|$$

**Relative volume difference** (`rel_vol_diff_pct`): the absolute difference as a percentage of the mean
volume of the two, so it is symmetric in $A$ and $B$ and comparable between large and small structures:

$$\mathrm{RVD}_l = 100\, \frac{|V^B_l - V^A_l|}{(V^A_l + V^B_l)/2}$$

### 2. Per pair (`per_pair.csv`)

**Mean Dice of a pair**: unweighted average over its structures, so every structure counts the same
whatever its size:

$$\overline{\mathrm{Dice}}_p = \frac{1}{|S_p|} \sum_{l \in S_p} \mathrm{Dice}_l$$

`mean_abs_vol_diff_ml` and `mean_rel_vol_diff_pct` are the same unweighted average applied to
$|\Delta V_l|$ and $\mathrm{RVD}_l$.

### 3. Per comparison (`summary_comparison.csv`)

For a comparison (e.g. 3T T1w vs T2w) and cohort with pairs $p = 1..N$:

- **Dice (mean ± sd)**: the mean and standard deviation over the $N$ pairs of $\overline{\mathrm{Dice}}_p$.
  **Dice min** is the worst pair.
- **|ΔV| ml** and **|ΔV| %**: the mean over pairs of the per-pair values in section 2.
- **median ICC** and **median r**: the median over structures of the per-structure ICC and $r$ (section 4).

### 4. Per structure (`summary_structure.csv`)

For one structure $l$, one comparison and one cohort, the subjects (pairs) are $i = 1..n$, where $n$
counts the pairs with $l$ present in $A$ or $B$:

- **Dice mean / sd / median / min**: statistics over the $n$ pairs of $\mathrm{Dice}_l$.
- **vol_a / vol_b**: the mean over pairs of $V^A_l$ and $V^B_l$.
- **vol_diff** (mean $\Delta V_l$), **abs_vol_diff** (mean $|\Delta V_l|$), **rel_vol_diff** (mean $\mathrm{RVD}_l$).

**Signed bias in %**, used in the conclusions (e.g. "SN/STN/RN +40% larger on T2w"). It is the average
signed difference relative to the average volume, so it shows systematic shifts that cancel out in the
absolute difference:

$$\mathrm{bias}_l = 100\, \frac{\frac{1}{n}\sum_i \Delta V_{l,i}}{\left(\bar V^A_l + \bar V^B_l\right)/2}$$

**Pearson correlation** of the volumes across subjects. It asks whether $A$ and $B$ rank subjects the
same way, and ignores constant offsets or scale differences:

$$r_l = \frac{\sum_i (V^A_i - \bar V^A)(V^B_i - \bar V^B)}{\sqrt{\sum_i (V^A_i - \bar V^A)^2}\,\sqrt{\sum_i (V^B_i - \bar V^B)^2}}$$

**ICC(A,1)**, the intraclass correlation (Shrout & Fleiss ICC(2,1)): two-way random effects, absolute
agreement, single measurement. Here the "raters" are the $k = 2$ segmentations and the "targets" are
the $n$ subjects. Put the volumes in an $n \times 2$ matrix $Y$, with $y_{i1} = V^A_i$ and
$y_{i2} = V^B_i$. Call $\bar y_{i\cdot}$ the mean of row $i$, $\bar y_{\cdot j}$ the mean of column
$j$ and $\bar y$ the grand mean. Then:

$$MS_R = \frac{k}{n-1}\sum_{i=1}^{n}(\bar y_{i\cdot} - \bar y)^2 \qquad \text{(between subjects)}$$

$$MS_C = \frac{n}{k-1}\sum_{j=1}^{k}(\bar y_{\cdot j} - \bar y)^2 \qquad \text{(between } A \text{ and } B\text{: systematic offset)}$$

$$MS_E = \frac{SS_T - (n-1)MS_R - (k-1)MS_C}{(n-1)(k-1)}, \qquad SS_T = \sum_{i,j}(y_{ij} - \bar y)^2 \qquad \text{(residual)}$$

$$\mathrm{ICC}(A,1) = \frac{MS_R - MS_E}{MS_R + (k-1)\,MS_E + \frac{k}{n}\,(MS_C - MS_E)}$$

How to read it: the numerator is the real variability between subjects. The denominator adds the two
ways $A$ and $B$ can disagree, random disagreement ($MS_E$) and a systematic offset ($MS_C$).
ICC = 1 means the two segmentations give identical volumes. ICC ≈ 0 means their disagreement is as
large as the differences between subjects. It can be negative when the disagreement is larger still.
Unlike $r$, a constant bias (e.g. $B$ always 20% larger) lowers the ICC. It is computed only when
$n \ge 3$. Rough guide: < 0.5 poor, 0.5–0.75 moderate, 0.75–0.9 good, > 0.9 excellent.

### 5. Across comparisons (`summary_structure_wide.csv`, cohort all_qc)

For each structure, **mean Dice** is the mean of the 9 per-comparison mean Dice values. **worst comparison**
is the lowest of them. The same averages are given for ICC and relative volume difference.
**vol ml** is the mean of $(V^A_l + V^B_l)/2$ over all pairs.

### 6. Registration QC (`qc.csv`)

**Brain-mask Dice**: the Dice formula of section 1 applied to the brain masks $M_A = \{A > 0\}$ and
$M_B = \{B > 0\}$. It is computed twice: on the SuperSynth segmentations (brain labels only, after
removing the non-brain labels), giving `brain_dice`, and on the FastNextBrain segmentations of the same
images, giving `brain_dice_nextbrain`:

$$\mathrm{Dice}_{brain} = \frac{2\,|M_A \cap M_B|}{|M_A| + |M_B|}$$

A pair passes QC if `brain_dice` $\ge 0.966$ (the lowest value of any prospective pair) **and**
`brain_dice_nextbrain` $\ge 0.92$ (the threshold of the FastNextBrain evaluation).

**Normalised mutual information** of the two raw images. It is independent of the segmentations. Both
images are subsampled to 1 mm and restricted to the voxels that are > 0 in either image. Each image is
divided by its 99.5th percentile and clipped to [0, 1], then a 64 × 64 joint histogram gives the
probabilities $p(a, b)$:

$$\mathrm{NMI} = \frac{H(A) + H(B)}{H(A, B)}, \qquad H(X) = -\sum_x p(x)\log p(x)$$

NMI is higher when the images are better aligned. It ranges from 1 (independent) to 2 (identical),
but its level depends on the contrasts and scanners, so it is only used as a cross-check, not as the QC
threshold.

## Main numbers (per-pair mean Dice over the 24 structures)

| comparison | P (n=20) | R_qc (n) | R all (n) | FastNextBrain nxb16, P |
|---|---|---|---|---|
| 3T T1w vs T2w   | 0.852 ± 0.045 | 0.773 (38)  | 0.688 (142) | 0.684 |
| 3T T1w vs FLAIR | 0.789 ± 0.020 | 0.782 (78)  | 0.727 (143) | 0.660 |
| 3T T2w vs FLAIR | 0.766 ± 0.027 | 0.802 (102) | 0.772 (142) | 0.651 |
| 7T T1w vs T2w   | 0.817 ± 0.037 | –           | –           | 0.648 |
| 7T T1w vs FLAIR | 0.766 ± 0.020 | –           | –           | 0.652 |
| 7T T2w vs FLAIR | 0.755 ± 0.023 | 0.762 (29)  | 0.696 (81)  | 0.664 |
| T1w 3T vs 7T    | 0.918 ± 0.017 | –           | –           | 0.743 |
| T2w 3T vs 7T    | 0.902 ± 0.011 | –           | –           | 0.712 |
| FLAIR 3T vs 7T  | 0.859 ± 0.011 | –           | –           | 0.724 |

Mean relative volume difference per pair (P): 8–19% across contrasts, 5–8% across fields. Median volume
ICC over structures: 0.71–0.92 across contrasts, 0.86–0.93 across fields.

## Conclusions

1. **SuperSynth is much more self-consistent than FastNextBrain.** Mean Dice is 0.76–0.85 across
   contrasts and 0.86–0.92 across fields (P), against 0.65–0.68 and 0.71–0.74 for FastNextBrain nxb16 on
   the same pairs. Part of the gap comes from the label sets (24 coarser SuperSynth structures vs 16 nxb16
   groups with different definitions, e.g. the thalamus is one label here and two in nxb16). Part comes from
   resolution: SuperSynth segments at 1 mm, and smoother boundaries resampled to 0.5 mm overlap more easily.
   It is also clear for the structures the two label sets roughly share (mean Dice over comparisons, all_qc):

   | structure | SuperSynth | FastNextBrain nxb16 |
   |---|---|---|
   | Cerebral white matter | 0.89 | 0.85 |
   | Cerebral cortex | 0.82 | 0.79 |
   | Putamen | 0.92 | 0.83 |
   | Pallidum | 0.90 | 0.84 |
   | Caudate (+ accumbens in nxb16) | 0.91 | 0.83 |
   | Cerebellum cortex / GM | 0.89 | 0.84 |
   | Cerebellum white matter | 0.81 | 0.68 |
   | Thalamus (nxb16: white / gray) | 0.94 | 0.75 / 0.74 |

2. **Changing the contrast hurts more than changing the field.** The same contrast at 3T vs 7T gives
   0.86–0.92. Different contrasts at the same field give 0.76–0.85. **FLAIR is the weakest contrast**:
   every comparison involving FLAIR is lower (0.76–0.79 across contrasts, 0.86 for FLAIR 3T vs 7T against
   0.90–0.92 for T1w and T2w). T1w vs T2w is the most consistent contrast pair at both fields.
3. **Retrospective data**: after registration QC, R_qc (0.76–0.80) matches P. Without QC, misregistered
   pairs pull the mean down to 0.69–0.77, with pairs as low as 0.27.
4. **The lowest P pairs** (sub-P0003, sub-P0017, mean Dice about 0.69–0.72) are well registered
   (brain-mask Dice > 0.97). Their low mean comes from the small and contrast-dependent structures
   (optic chiasm, inferior lateral ventricle, WM-hypointensities, CSF), not from the main structures.

### Structures SuperSynth segments consistently

Mean Dice over the 9 comparisons >= 0.85 (all_qc), worst comparison >= 0.78, volumes reproducible:

| structure | vol ml | Dice | worst comparison | volume ICC | mean rel. vol. diff |
|---|---|---|---|---|---|
| Cerebral-White-Matter | 451 | 0.89 | 0.84 | 0.84 | 6% |
| Cerebellum-Cortex | 97.9 | 0.89 | 0.85 | 0.86 | 4% |
| Thalamus | 15.2 | 0.94 | 0.92 | 0.90 | 4% |
| Caudate | 7.3 | 0.91 | 0.87 | 0.95 | 3% |
| Putamen | 11.0 | 0.92 | 0.90 | 0.88 | 5% |
| Pallidum | 3.4 | 0.90 | 0.86 | 0.80 | 6% |
| Brain-Stem | 19.8 | 0.93 | 0.91 | 0.92 | 3% |
| Hippocampus | 8.5 | 0.89 | 0.84 | 0.89 | 4% |
| Amygdala | 3.6 | 0.87 | 0.82 | 0.79 | 6% |
| Accumbens-area | 1.1 | 0.87 | 0.82 | 0.84 | 6% |
| Lateral-Ventricle | 21.8 | 0.91 | 0.85 | 0.99 | 7% |
| 3rd-Ventricle | 1.3 | 0.85 | 0.78 | 0.93 | 9% |

### Good

HypoThal-noMB (0.84), 4th-Ventricle (0.84), Cerebral-Cortex (0.82, with an excellent volume ICC of 0.95:
the overlap loss is the thin cortical ribbon, not its amount), Basal-Forebrain (0.81),
Cerebellum-White-Matter (0.81, volume ICC 0.68), SeptalNuc (0.78), MammillaryBody (0.77).

### Structures SuperSynth does NOT segment consistently

| structure | vol ml | Dice | worst comparison | volume ICC | mean rel. vol. diff |
|---|---|---|---|---|---|
| Optic-Chiasm | 0.17 | 0.66 | 0.46 | 0.50 | 18% |
| Fornix | 1.1 | 0.75 | 0.61 | 0.76 | 8% |
| Inf-Lat-Vent | 1.3 | 0.68 | 0.53 | 0.67 | 34% |
| CSF | 245 | 0.70 | 0.59 | 0.69 | 13% |
| WM-hypointensities | 6.1 | 0.51 | 0.20 | 0.50 | 78% |

These have strong **contrast-dependent biases** (signed difference B - A, % of the mean volume, P):

- **WM-hypointensities** are +145% to +178% larger on FLAIR than on T1w/T2w, at both fields. They are 44% (3T)
  and 74% (7T) smaller on T2w than on T1w. This label depends on what each contrast shows: it is not a
  stable anatomical target across contrasts.
- **CSF** is 18–26% smaller on FLAIR than on T1w/T2w. Across fields it is unbiased (< 1%).
- **Inf-Lat-Vent** is 54% (3T) and 85% (7T) smaller on T2w than on T1w, and 46–67% larger on FLAIR than on T2w.
- Fornix is about 10–15% larger on T2w/FLAIR than on T1w. Lateral ventricles are 11–21% larger on FLAIR than on T2w.

Across fields (same contrast) these biases are much smaller, except WM-hypointensities (+37% FLAIR 7T vs 3T)
and Inf-Lat-Vent (+25% T1w 7T vs 3T).

**Practical implication.** When evaluating against SuperSynth, report WM-hypointensities, Inf-Lat-Vent,
Optic-Chiasm and CSF separately, or drop them from cross-contrast evaluation. Their disagreement is a property
of SuperSynth, not of the evaluated model. For the remaining 20 structures the ceiling is high
(mean Dice 0.75–0.94), so the reference is reliable.

## Files

- `pairs.csv`, `pair_counts.csv`: pairs found per comparison and cohort
- `qc.csv`: registration QC per pair (brain_dice = SuperSynth mask, brain_dice_nextbrain = FastNextBrain
  mask, nmi, qc_pass)
- `per_pair_structure.csv`: Dice and volumes per pair and structure
- `per_pair.csv`, `per_pair_qc.csv`: per-pair means (+ QC columns)
- `summary_comparison.csv`: per comparison x cohort (P, R, R_qc, all, all_qc)
- `summary_structure.csv`: per comparison x cohort x structure (Dice, volumes, bias, ICC, r)
- `summary_structure_wide.csv`: structure x comparison (all_qc), ranked by mean Dice
- `results-visual.ipynb`: executed notebook (tables, plots, typical/worst examples, QC failure example)
- Code: `common.py` (paths, hemisphere merge, metrics), `compute_pairs.py`, `qc.py`, `summarize.py`,
  `make_notebook.py`, `run.sh`

---

# Full tables (generated by summarize.py, copied from summary_tables.md)

## Pairs per comparison

| comparison | P | R | total | R passing QC |
|---|---|---|---|---|
| 3T T1w vs T2w | 20 | 142 | 162 | 38 |
| 3T T1w vs FLAIR | 20 | 143 | 163 | 78 |
| 3T T2w vs FLAIR | 20 | 142 | 162 | 102 |
| 7T T1w vs T2w | 20 | 0 | 20 | 0 |
| 7T T1w vs FLAIR | 20 | 0 | 20 | 0 |
| 7T T2w vs FLAIR | 20 | 81 | 101 | 29 |
| T1w 3T vs 7T | 20 | 0 | 20 | 0 |
| T2w 3T vs 7T | 20 | 0 | 20 | 0 |
| FLAIR 3T vs 7T | 20 | 0 | 20 | 0 |


## Per comparison (per-pair mean Dice over structures; volumes)

| comparison | cohort | n_pairs | Dice (mean ± sd) | Dice min | |ΔV| ml | |ΔV| % | median ICC | median r |
|---|---|---|---|---|---|---|---|---|
| 3T T1w vs T2w | P | 20 | 0.852 ± 0.045 | 0.699 | 1.679 | 8.4 | 0.917 | 0.961 |
| 3T T1w vs T2w | R | 142 | 0.688 ± 0.098 | 0.273 | 2.866 | 8.8 | 0.872 | 0.959 |
| 3T T1w vs T2w | R_qc | 38 | 0.773 ± 0.032 | 0.721 | 2.695 | 8.7 | 0.837 | 0.963 |
| 3T T1w vs T2w | all | 162 | 0.709 ± 0.108 | 0.273 | 2.720 | 8.8 | 0.906 | 0.966 |
| 3T T1w vs T2w | all_qc | 58 | 0.801 ± 0.053 | 0.699 | 2.345 | 8.6 | 0.914 | 0.970 |
| 3T T1w vs FLAIR | P | 20 | 0.789 ± 0.020 | 0.733 | 4.908 | 13.5 | 0.838 | 0.931 |
| 3T T1w vs FLAIR | R | 143 | 0.727 ± 0.100 | 0.271 | 4.281 | 10.5 | 0.872 | 0.960 |
| 3T T1w vs FLAIR | R_qc | 78 | 0.782 ± 0.041 | 0.671 | 4.338 | 10.2 | 0.866 | 0.959 |
| 3T T1w vs FLAIR | all | 163 | 0.735 ± 0.096 | 0.271 | 4.358 | 10.9 | 0.870 | 0.949 |
| 3T T1w vs FLAIR | all_qc | 98 | 0.783 ± 0.038 | 0.671 | 4.454 | 10.9 | 0.869 | 0.942 |
| 3T T2w vs FLAIR | P | 20 | 0.766 ± 0.027 | 0.698 | 4.545 | 16.0 | 0.807 | 0.929 |
| 3T T2w vs FLAIR | R | 142 | 0.772 ± 0.087 | 0.322 | 5.281 | 12.3 | 0.886 | 0.956 |
| 3T T2w vs FLAIR | R_qc | 102 | 0.802 ± 0.037 | 0.681 | 5.354 | 12.5 | 0.850 | 0.944 |
| 3T T2w vs FLAIR | all | 162 | 0.771 ± 0.082 | 0.322 | 5.190 | 12.8 | 0.906 | 0.955 |
| 3T T2w vs FLAIR | all_qc | 122 | 0.796 ± 0.038 | 0.681 | 5.221 | 13.1 | 0.876 | 0.950 |
| 7T T1w vs T2w | P | 20 | 0.817 ± 0.037 | 0.692 | 3.365 | 14.0 | 0.803 | 0.909 |
| 7T T1w vs T2w | all | 20 | 0.817 ± 0.037 | 0.692 | 3.365 | 14.0 | 0.803 | 0.909 |
| 7T T1w vs T2w | all_qc | 20 | 0.817 ± 0.037 | 0.692 | 3.365 | 14.0 | 0.803 | 0.909 |
| 7T T1w vs FLAIR | P | 20 | 0.766 ± 0.020 | 0.732 | 5.030 | 17.2 | 0.713 | 0.871 |
| 7T T1w vs FLAIR | all | 20 | 0.766 ± 0.020 | 0.732 | 5.030 | 17.2 | 0.713 | 0.871 |
| 7T T1w vs FLAIR | all_qc | 20 | 0.766 ± 0.020 | 0.732 | 5.030 | 17.2 | 0.713 | 0.871 |
| 7T T2w vs FLAIR | P | 20 | 0.755 ± 0.023 | 0.711 | 5.757 | 19.1 | 0.747 | 0.875 |
| 7T T2w vs FLAIR | R | 81 | 0.696 ± 0.116 | 0.311 | 7.544 | 14.1 | 0.807 | 0.936 |
| 7T T2w vs FLAIR | R_qc | 29 | 0.762 ± 0.057 | 0.623 | 7.389 | 13.5 | 0.812 | 0.935 |
| 7T T2w vs FLAIR | all | 101 | 0.707 ± 0.107 | 0.311 | 7.190 | 15.1 | 0.819 | 0.907 |
| 7T T2w vs FLAIR | all_qc | 49 | 0.759 ± 0.046 | 0.623 | 6.723 | 15.8 | 0.827 | 0.889 |
| T1w 3T vs 7T | P | 20 | 0.918 ± 0.017 | 0.875 | 1.799 | 6.3 | 0.932 | 0.974 |
| T1w 3T vs 7T | all | 20 | 0.918 ± 0.017 | 0.875 | 1.799 | 6.3 | 0.932 | 0.974 |
| T1w 3T vs 7T | all_qc | 20 | 0.918 ± 0.017 | 0.875 | 1.799 | 6.3 | 0.932 | 0.974 |
| T2w 3T vs 7T | P | 20 | 0.902 ± 0.011 | 0.878 | 1.157 | 5.2 | 0.924 | 0.964 |
| T2w 3T vs 7T | all | 20 | 0.902 ± 0.011 | 0.878 | 1.157 | 5.2 | 0.924 | 0.964 |
| T2w 3T vs 7T | all_qc | 20 | 0.902 ± 0.011 | 0.878 | 1.157 | 5.2 | 0.924 | 0.964 |
| FLAIR 3T vs 7T | P | 20 | 0.859 ± 0.011 | 0.835 | 1.466 | 7.7 | 0.859 | 0.923 |
| FLAIR 3T vs 7T | all | 20 | 0.859 ± 0.011 | 0.835 | 1.466 | 7.7 | 0.859 | 0.923 |
| FLAIR 3T vs 7T | all_qc | 20 | 0.859 ± 0.011 | 0.835 | 1.466 | 7.7 | 0.859 | 0.923 |


## Per structure: mean Dice per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean | vol ml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Cerebral-White-Matter | 0.884 | 0.860 | 0.859 | 0.895 | 0.873 | 0.837 | 0.962 | 0.953 | 0.915 | 0.893 | 451.426 |
| Cerebral-Cortex | 0.788 | 0.751 | 0.765 | 0.804 | 0.785 | 0.738 | 0.914 | 0.927 | 0.885 | 0.817 | 470.306 |
| Cerebellum-White-Matter | 0.841 | 0.814 | 0.815 | 0.764 | 0.766 | 0.777 | 0.880 | 0.783 | 0.809 | 0.806 | 27.908 |
| Cerebellum-Cortex | 0.897 | 0.896 | 0.895 | 0.864 | 0.871 | 0.846 | 0.932 | 0.893 | 0.904 | 0.889 | 97.916 |
| Thalamus | 0.920 | 0.924 | 0.923 | 0.948 | 0.920 | 0.917 | 0.976 | 0.966 | 0.939 | 0.937 | 15.192 |
| Caudate | 0.894 | 0.872 | 0.871 | 0.927 | 0.890 | 0.878 | 0.974 | 0.965 | 0.920 | 0.910 | 7.333 |
| Putamen | 0.905 | 0.896 | 0.902 | 0.928 | 0.898 | 0.896 | 0.968 | 0.958 | 0.935 | 0.921 | 10.983 |
| Pallidum | 0.861 | 0.862 | 0.877 | 0.899 | 0.879 | 0.883 | 0.957 | 0.945 | 0.938 | 0.900 | 3.406 |
| Brain-Stem | 0.917 | 0.923 | 0.929 | 0.925 | 0.914 | 0.911 | 0.959 | 0.932 | 0.938 | 0.928 | 19.767 |
| Hippocampus | 0.866 | 0.844 | 0.865 | 0.889 | 0.867 | 0.850 | 0.951 | 0.946 | 0.911 | 0.888 | 8.513 |
| Amygdala | 0.842 | 0.827 | 0.863 | 0.866 | 0.817 | 0.855 | 0.895 | 0.927 | 0.913 | 0.867 | 3.627 |
| Accumbens-area | 0.849 | 0.818 | 0.833 | 0.889 | 0.843 | 0.817 | 0.938 | 0.949 | 0.909 | 0.872 | 1.115 |
| Optic-Chiasm | 0.523 | 0.459 | 0.641 | 0.663 | 0.615 | 0.652 | 0.783 | 0.827 | 0.745 | 0.656 | 0.172 |
| HypoThal-noMB | 0.810 | 0.801 | 0.817 | 0.857 | 0.807 | 0.793 | 0.926 | 0.898 | 0.873 | 0.842 | 0.917 |
| Fornix | 0.742 | 0.691 | 0.709 | 0.782 | 0.605 | 0.634 | 0.948 | 0.901 | 0.721 | 0.748 | 1.067 |
| MammillaryBody | 0.717 | 0.706 | 0.757 | 0.799 | 0.687 | 0.674 | 0.887 | 0.885 | 0.804 | 0.768 | 0.122 |
| Basal-Forebrain | 0.759 | 0.766 | 0.788 | 0.841 | 0.759 | 0.736 | 0.893 | 0.912 | 0.866 | 0.813 | 0.612 |
| SeptalNuc | 0.758 | 0.728 | 0.753 | 0.809 | 0.710 | 0.695 | 0.937 | 0.888 | 0.780 | 0.784 | 0.235 |
| Lateral-Ventricle | 0.912 | 0.897 | 0.897 | 0.899 | 0.846 | 0.857 | 0.975 | 0.954 | 0.910 | 0.905 | 21.786 |
| Inf-Lat-Vent | 0.604 | 0.658 | 0.647 | 0.528 | 0.647 | 0.553 | 0.837 | 0.843 | 0.790 | 0.679 | 1.310 |
| 3rd-Ventricle | 0.842 | 0.871 | 0.861 | 0.866 | 0.778 | 0.792 | 0.953 | 0.881 | 0.806 | 0.850 | 1.288 |
| 4th-Ventricle | 0.813 | 0.820 | 0.806 | 0.846 | 0.816 | 0.787 | 0.927 | 0.890 | 0.868 | 0.841 | 1.716 |
| CSF | 0.668 | 0.665 | 0.663 | 0.637 | 0.589 | 0.606 | 0.814 | 0.873 | 0.820 | 0.704 | 244.920 |
| WM-hypointensities | 0.602 | 0.443 | 0.360 | 0.476 | 0.197 | 0.226 | 0.835 | 0.749 | 0.713 | 0.511 | 6.050 |


## Per structure: volume ICC(A,1) per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Cerebral-White-Matter | 0.981 | 0.792 | 0.689 | 0.847 | 0.903 | 0.470 | 0.937 | 0.988 | 0.987 | 0.844 |
| Cerebral-Cortex | 0.926 | 0.963 | 0.958 | 0.942 | 0.898 | 0.890 | 0.988 | 0.982 | 0.964 | 0.946 |
| Cerebellum-White-Matter | 0.950 | 0.694 | 0.569 | 0.598 | 0.423 | 0.838 | 0.605 | 0.830 | 0.597 | 0.678 |
| Cerebellum-Cortex | 0.896 | 0.880 | 0.970 | 0.729 | 0.846 | 0.943 | 0.861 | 0.734 | 0.898 | 0.862 |
| Thalamus | 0.938 | 0.859 | 0.942 | 0.965 | 0.734 | 0.842 | 0.976 | 0.980 | 0.900 | 0.904 |
| Caudate | 0.976 | 0.956 | 0.970 | 0.984 | 0.917 | 0.970 | 0.983 | 0.989 | 0.840 | 0.954 |
| Putamen | 0.902 | 0.938 | 0.893 | 0.946 | 0.743 | 0.827 | 0.967 | 0.970 | 0.756 | 0.883 |
| Pallidum | 0.744 | 0.850 | 0.846 | 0.491 | 0.773 | 0.827 | 0.927 | 0.768 | 0.952 | 0.798 |
| Brain-Stem | 0.964 | 0.964 | 0.956 | 0.949 | 0.835 | 0.888 | 0.972 | 0.834 | 0.889 | 0.917 |
| Hippocampus | 0.856 | 0.969 | 0.761 | 0.852 | 0.898 | 0.815 | 0.977 | 0.942 | 0.960 | 0.892 |
| Amygdala | 0.930 | 0.901 | 0.920 | 0.523 | 0.616 | 0.878 | 0.552 | 0.849 | 0.903 | 0.786 |
| Accumbens-area | 0.951 | 0.923 | 0.887 | 0.843 | 0.433 | 0.830 | 0.875 | 0.933 | 0.878 | 0.839 |
| Optic-Chiasm | 0.512 | 0.315 | 0.391 | 0.344 | 0.418 | 0.561 | 0.556 | 0.815 | 0.542 | 0.495 |
| HypoThal-noMB | 0.849 | 0.838 | 0.873 | 0.829 | 0.613 | 0.667 | 0.936 | 0.720 | 0.727 | 0.783 |
| Fornix | 0.595 | 0.772 | 0.647 | 0.652 | 0.583 | 0.826 | 0.963 | 0.972 | 0.829 | 0.760 |
| MammillaryBody | 0.765 | 0.735 | 0.728 | 0.772 | 0.377 | 0.320 | 0.708 | 0.752 | 0.578 | 0.637 |
| Basal-Forebrain | 0.657 | 0.682 | 0.430 | 0.658 | 0.663 | 0.734 | 0.732 | 0.899 | 0.642 | 0.678 |
| SeptalNuc | 0.814 | 0.569 | 0.768 | 0.800 | 0.480 | 0.808 | 0.906 | 0.962 | 0.763 | 0.763 |
| Lateral-Ventricle | 0.998 | 0.996 | 0.997 | 0.977 | 0.963 | 0.971 | 0.998 | 0.994 | 0.988 | 0.987 |
| Inf-Lat-Vent | 0.655 | 0.957 | 0.879 | 0.111 | 0.692 | 0.416 | 0.612 | 0.903 | 0.834 | 0.673 |
| 3rd-Ventricle | 0.986 | 0.989 | 0.973 | 0.965 | 0.765 | 0.915 | 0.995 | 0.915 | 0.833 | 0.926 |
| 4th-Ventricle | 0.972 | 0.952 | 0.940 | 0.806 | 0.821 | 0.829 | 0.951 | 0.946 | 0.885 | 0.900 |
| CSF | 0.804 | 0.695 | 0.559 | 0.669 | 0.293 | 0.333 | 0.916 | 0.974 | 0.977 | 0.691 |
| WM-hypointensities | 0.969 | 0.803 | 0.394 | 0.192 | 0.016 | 0.063 | 0.713 | 0.865 | 0.479 | 0.499 |


## Per structure: mean relative volume difference % per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Cerebral-White-Matter | 1.6 | 8.5 | 8.9 | 6.2 | 4.4 | 14.6 | 3.7 | 1.4 | 1.3 | 5.6 |
| Cerebral-Cortex | 4.5 | 2.9 | 2.9 | 2.7 | 3.7 | 5.3 | 1.1 | 1.5 | 2.2 | 3.0 |
| Cerebellum-White-Matter | 2.8 | 11.1 | 11.9 | 9.0 | 12.5 | 9.8 | 9.3 | 3.7 | 10.0 | 8.9 |
| Cerebellum-Cortex | 4.1 | 4.6 | 1.6 | 4.0 | 3.2 | 4.7 | 3.8 | 3.9 | 2.7 | 3.6 |
| Thalamus | 4.3 | 6.2 | 2.9 | 2.2 | 7.7 | 6.0 | 2.1 | 1.6 | 4.1 | 4.1 |
| Caudate | 2.2 | 3.3 | 2.6 | 1.6 | 3.2 | 3.1 | 1.7 | 1.4 | 5.0 | 2.7 |
| Putamen | 4.7 | 3.7 | 4.5 | 2.9 | 6.6 | 7.6 | 2.3 | 2.0 | 6.3 | 4.5 |
| Pallidum | 6.4 | 5.5 | 5.3 | 11.4 | 5.4 | 6.1 | 3.1 | 6.7 | 3.3 | 5.9 |
| Brain-Stem | 2.2 | 2.6 | 2.6 | 2.4 | 4.9 | 4.3 | 1.9 | 6.0 | 4.2 | 3.5 |
| Hippocampus | 6.2 | 2.6 | 8.2 | 3.6 | 3.2 | 5.0 | 1.3 | 2.3 | 2.0 | 3.8 |
| Amygdala | 3.7 | 4.5 | 3.9 | 11.9 | 8.7 | 4.9 | 11.0 | 5.3 | 3.5 | 6.4 |
| Accumbens-area | 4.6 | 5.3 | 5.0 | 5.8 | 16.7 | 6.2 | 5.7 | 3.4 | 5.2 | 6.4 |
| Optic-Chiasm | 13.9 | 19.4 | 19.1 | 24.3 | 25.1 | 11.3 | 18.7 | 7.9 | 17.9 | 17.5 |
| HypoThal-noMB | 5.7 | 5.8 | 3.9 | 4.4 | 7.6 | 7.7 | 2.5 | 5.4 | 5.2 | 5.4 |
| Fornix | 11.6 | 5.8 | 9.1 | 14.5 | 14.3 | 5.5 | 3.5 | 2.3 | 6.6 | 8.1 |
| MammillaryBody | 6.5 | 8.4 | 8.3 | 8.1 | 20.6 | 16.1 | 6.6 | 8.7 | 11.3 | 10.5 |
| Basal-Forebrain | 6.5 | 8.7 | 11.5 | 8.6 | 6.6 | 6.3 | 8.8 | 3.2 | 7.1 | 7.5 |
| SeptalNuc | 5.6 | 10.9 | 6.3 | 8.1 | 17.0 | 6.4 | 5.5 | 3.0 | 5.6 | 7.6 |
| Lateral-Ventricle | 2.7 | 5.6 | 4.4 | 12.0 | 12.4 | 11.0 | 2.8 | 6.5 | 5.8 | 7.0 |
| Inf-Lat-Vent | 53.3 | 15.2 | 35.8 | 85.4 | 23.3 | 44.8 | 25.3 | 9.4 | 13.2 | 34.0 |
| 3rd-Ventricle | 4.3 | 5.7 | 7.8 | 6.6 | 16.9 | 11.3 | 2.8 | 11.0 | 13.8 | 8.9 |
| 4th-Ventricle | 4.6 | 8.0 | 8.0 | 14.1 | 10.6 | 11.0 | 6.3 | 6.2 | 7.7 | 8.5 |
| CSF | 7.4 | 16.1 | 22.0 | 10.6 | 25.9 | 23.2 | 4.6 | 2.1 | 1.9 | 12.7 |
| WM-hypointensities | 37.2 | 91.1 | 118.2 | 76.9 | 153.1 | 146.7 | 17.6 | 19.1 | 37.8 | 77.5 |

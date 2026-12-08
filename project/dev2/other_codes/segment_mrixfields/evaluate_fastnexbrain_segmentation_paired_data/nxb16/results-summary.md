# FastNextBrain self-consistency on MRIxFields: nxb16 (16 structures)

How consistent FastNextBrain is with itself when the same subject is segmented from different
contrasts or field strengths. It gives the ceiling for any model evaluated against FastNextBrain
on these data. Labels: native FastNextBrain segmentation -> `map_segmentation(seg, "nxb16")`
(simplified first), 16 structures + background. All commands are in `run.sh`; plots and
visual examples are in `results-visual.ipynb`.

## Data and pairs

- Segmentations: `/home/Data/MRIXFIELDS/derivatives/nextbrain`, all on the 0.5 mm MNI release grid,
  same subject = same grid, no resampling.
- **P** = prospective subjects (sub-P0001..P0020): 3T and 7T, T1w/T2w/FLAIR in both sessions, so 20 pairs for every comparison.
- **R** = retrospective subjects (sub-R####): one session each. 3T has all three contrasts. 7T has either T1w only
  (235 subjects) or T2w + FLAIR (81), never T1w together with T2w/FLAIR. R therefore only contributes
  3T contrast pairs and 7T T2w vs FLAIR. 3T vs 7T and 7T T1w vs T2w/FLAIR rely on the 20 P subjects only.
  This is how the dataset is (rawdata has the same images), not missing segmentations.

### Registration QC (important)

The pairs were assumed co-registered, but **some retrospective images are not aligned with the
other contrasts of their subject** (e.g. sub-R0462: its 3T T1w is tilted and at a different slice
level than its T2w/FLAIR, which are aligned with each other). Misregistration lowers Dice for reasons
that have nothing to do with FastNextBrain. Per-pair brain-mask Dice (A > 0 vs B > 0) correlates with
the per-pair mean Dice at r = 0.92, and an image-based NMI (independent of the segmentations) agrees
for the gross failures. `qc.py` flags a pair as passing when its brain-mask Dice is >= 0.92, the
lowest value of any prospective (known co-registered) pair. All P pairs pass. Only 43/142 (3T T1w-T2w),
78/143 (3T T1w-FLAIR), 102/142 (3T T2w-FLAIR) and 30/81 (7T T2w-FLAIR) R pairs pass. Tables report
**R** (all) and **R_qc** (passing). The structure tables use **all_qc** = P + R_qc. The threshold is a proxy
(brain-mask Dice also contains real segmentation disagreement at the brain border). The
prospective numbers do not depend on it.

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

**Volume-weighted mean Dice** (only quoted in the nxbsimplified summary, not in the CSVs). Each
structure is weighted by its size, so the value says what fraction of the labelled tissue is labelled
consistently rather than how many structures are:

$$\overline{\mathrm{Dice}}^{\,w}_p = \frac{\sum_{l \in S_p} (V^A_l + V^B_l)\, \mathrm{Dice}_l}{\sum_{l \in S_p} (V^A_l + V^B_l)}$$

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

**Brain-mask Dice**: the Dice formula of section 1 applied to the masks
$M_A = \{A > 0\}$ and $M_B = \{B > 0\}$ of the native segmentations:

$$\mathrm{Dice}_{brain} = \frac{2\,|M_A \cap M_B|}{|M_A| + |M_B|}$$

A pair passes QC if $\mathrm{Dice}_{brain} \ge 0.92$, the lowest value of any prospective pair.

**Normalised mutual information** of the two raw images. It is independent of the segmentations. Both
images are subsampled to 1 mm and restricted to the voxels that are > 0 in either image. Each image is
divided by its 99.5th percentile and clipped to [0, 1], then a 64 × 64 joint histogram gives the
probabilities $p(a, b)$:

$$\mathrm{NMI} = \frac{H(A) + H(B)}{H(A, B)}, \qquad H(X) = -\sum_x p(x)\log p(x)$$

NMI is higher when the images are better aligned. It ranges from 1 (independent) to 2 (identical),
but its level depends on the contrasts and scanners, so it is only used as a cross-check, not as the QC
threshold.

## Main numbers (per-pair mean Dice over the 16 structures)

| comparison | P (n=20) | R_qc (n) | R all (n) |
|---|---|---|---|
| 3T T1w vs T2w   | 0.684 ± 0.031 | 0.643 (43)  | 0.587 (142) |
| 3T T1w vs FLAIR | 0.660 ± 0.019 | 0.646 (78)  | 0.614 (143) |
| 3T T2w vs FLAIR | 0.651 ± 0.018 | 0.674 (102) | 0.652 (142) |
| 7T T1w vs T2w   | 0.648 ± 0.020 | –           | –           |
| 7T T1w vs FLAIR | 0.652 ± 0.017 | –           | –           |
| 7T T2w vs FLAIR | 0.664 ± 0.020 | 0.633 (30)  | 0.590 (81)  |
| T1w 3T vs 7T    | 0.743 ± 0.022 | –           | –           |
| T2w 3T vs 7T    | 0.712 ± 0.021 | –           | –           |
| FLAIR 3T vs 7T  | 0.724 ± 0.016 | –           | –           |

## Conclusions

1. **The ceiling is modest.** Over the 16 structures FastNextBrain agrees with itself at a mean Dice
   of about 0.65–0.68 across contrasts and 0.71–0.74 across fields (same contrast). A model evaluated against
   FastNextBrain on another contrast/field cannot be expected to exceed these values on average. A
   per-pair mean Dice around 0.65 against FastNextBrain is at the level of FastNextBrain itself.
2. **Changing the contrast hurts more than changing the field.** Same contrast at 3T vs 7T: 0.73 ± 0.02.
   Different contrast, same field: 0.66 ± 0.02 (P). The best pair is T1w 3T vs 7T (0.743). Every across-contrast
   comparison is similar (0.65–0.68), with T1w vs T2w at 3T slightly the best. 7T is not more
   self-consistent than 3T across contrasts.
3. **Disagreement is mostly at boundaries.** In the typical examples the red voxels form thin rims
   along the GM/WM border of the cortex and the cerebellar folia, plus diffuse disagreement inside the
   brainstem and thalamus where the internal subdivisions are decided with little image contrast.
4. **Volumes.** For large structures the volumes agree well (WM 5%, cortex GM 5%, cerebellar GM 5%,
   putamen/caudate 6–7% mean relative difference; ICC 0.77–0.88). Small and contrast-dependent
   structures have both larger relative errors and **systematic, contrast-dependent biases**. The
   signed differences (P, B - A) show this:
   - Substantia Nigra/STN/Red Nucleus is +40% larger on 3T T2w than on 3T T1w, +31% on 3T FLAIR than on 3T T1w, and +37% larger on 7T T1w than on 3T T1w.
   - Gray brainstem nuclei are about 25% smaller on 3T T2w/FLAIR than on 3T T1w, and 25% smaller on 7T T1w than on 3T T1w.
   - White hypothalamus swings by ±30–50% between contrasts. "Cerebellar Other" swings by up to ±90%.
   - Pallidum is about 20% larger on 7T T2w/FLAIR than on 7T T1w.
   So volume biases between contrasts/fields are expected even from the reference method.
5. **Retrospective data.** After registration QC the R pairs give the same picture as P (0.63–0.67).
   Without QC they look worse (down to 0.30) because of misregistered images. Any evaluation on R
   must check registration first.

### Structures FastNextBrain segments consistently (mean Dice over comparisons, all_qc)

| structure | Dice | worst comparison | volume ICC | mean rel. vol. diff |
|---|---|---|---|---|
| White Matter | 0.85 | 0.82 | 0.86 | 5% |
| Pallidum | 0.84 | 0.80 | 0.59 | 11% |
| Cerebellum Gray Matter | 0.84 | 0.79 | 0.77 | 5% |
| Putamen | 0.83 | 0.80 | 0.81 | 7% |
| Caudate and Accumbens | 0.83 | 0.78 | 0.81 | 6% |
| White Brainstem nuclei | 0.80 | 0.77 | 0.81 | 6% |
| Gray Matter (cortex) | 0.79 | 0.74 | 0.88 | 5% |

(Pallidum overlaps well, but its volume ICC is only 0.59 because of the contrast-dependent size bias.)

### Intermediate

White and Gray Thalamus (0.74–0.75), Gray hypothalamus (0.72), Cerebellum White Matter (0.68),
Substantia Nigra/STN/Red Nucleus (0.66; volume ICC 0.47, strong contrast bias).

### Structures FastNextBrain does NOT segment consistently

| structure | Dice | volume ICC | mean rel. vol. diff |
|---|---|---|---|
| White hypothalamus | 0.50 | 0.35 | 25% |
| Gray Brainstem nuclei | 0.41 | 0.50 | 15% |
| Hippocampal White Matter | 0.36 | 0.45 | 15% |
| Cerebellar Other | 0.24 | 0.09 | 54% |

Do not use these four as evaluation targets against FastNextBrain, or report them separately with this
ceiling in mind. Their disagreement is a property of the reference, not of the model being evaluated.

## Files

- `pairs.csv`, `pair_counts.csv`: pairs found per comparison and cohort
- `qc.csv`: registration QC per pair (brain_dice, nmi, qc_pass)
- `per_pair_structure.csv`: Dice and volumes per pair and structure
- `per_pair.csv`, `per_pair_qc.csv`: per-pair means (+ QC columns)
- `summary_comparison.csv`: per comparison x cohort (P, R, R_qc, all, all_qc)
- `summary_structure.csv`: per comparison x cohort x structure (Dice, volumes, bias, ICC, r)
- `summary_structure_wide.csv`: structure x comparison (all_qc), ranked by mean Dice
- `results-visual.ipynb`: executed notebook (tables, plots, typical/worst examples, QC failure example)

---

# Full tables (generated by summarize.py, copied from summary_tables.md)

## Pairs per comparison

| comparison | P | R | total | R passing QC |
|---|---|---|---|---|
| 3T T1w vs T2w | 20 | 142 | 162 | 43 |
| 3T T1w vs FLAIR | 20 | 143 | 163 | 78 |
| 3T T2w vs FLAIR | 20 | 142 | 162 | 102 |
| 7T T1w vs T2w | 20 | 0 | 20 | 0 |
| 7T T1w vs FLAIR | 20 | 0 | 20 | 0 |
| 7T T2w vs FLAIR | 20 | 81 | 101 | 30 |
| T1w 3T vs 7T | 20 | 0 | 20 | 0 |
| T2w 3T vs 7T | 20 | 0 | 20 | 0 |
| FLAIR 3T vs 7T | 20 | 0 | 20 | 0 |


## Per comparison (per-pair mean Dice over structures; volumes)

| comparison | cohort | n_pairs | Dice (mean ± sd) | Dice min | |ΔV| ml | |ΔV| % | median ICC | median r |
|---|---|---|---|---|---|---|---|---|
| 3T T1w vs T2w | P | 20 | 0.684 ± 0.031 | 0.602 | 4.937 | 14.2 | 0.657 | 0.824 |
| 3T T1w vs T2w | R | 142 | 0.587 ± 0.065 | 0.299 | 3.814 | 11.4 | 0.697 | 0.810 |
| 3T T1w vs T2w | R_qc | 43 | 0.643 ± 0.023 | 0.593 | 4.100 | 11.4 | 0.645 | 0.829 |
| 3T T1w vs T2w | all | 162 | 0.599 ± 0.069 | 0.299 | 3.953 | 11.7 | 0.675 | 0.827 |
| 3T T1w vs T2w | all_qc | 63 | 0.656 ± 0.032 | 0.593 | 4.366 | 12.3 | 0.722 | 0.840 |
| 3T T1w vs FLAIR | P | 20 | 0.660 ± 0.019 | 0.617 | 3.401 | 14.2 | 0.646 | 0.804 |
| 3T T1w vs FLAIR | R | 143 | 0.614 ± 0.060 | 0.301 | 4.866 | 15.4 | 0.569 | 0.865 |
| 3T T1w vs FLAIR | R_qc | 78 | 0.646 ± 0.022 | 0.591 | 5.033 | 15.5 | 0.530 | 0.880 |
| 3T T1w vs FLAIR | all | 163 | 0.619 ± 0.058 | 0.301 | 4.686 | 15.3 | 0.605 | 0.773 |
| 3T T1w vs FLAIR | all_qc | 98 | 0.649 ± 0.022 | 0.591 | 4.700 | 15.3 | 0.584 | 0.747 |
| 3T T2w vs FLAIR | P | 20 | 0.651 ± 0.018 | 0.607 | 4.623 | 13.3 | 0.566 | 0.832 |
| 3T T2w vs FLAIR | R | 142 | 0.652 ± 0.061 | 0.357 | 2.944 | 9.6 | 0.786 | 0.859 |
| 3T T2w vs FLAIR | R_qc | 102 | 0.674 ± 0.028 | 0.613 | 2.905 | 9.4 | 0.750 | 0.832 |
| 3T T2w vs FLAIR | all | 162 | 0.652 ± 0.057 | 0.357 | 3.152 | 10.0 | 0.757 | 0.819 |
| 3T T2w vs FLAIR | all_qc | 122 | 0.670 ± 0.028 | 0.607 | 3.186 | 10.1 | 0.720 | 0.806 |
| 7T T1w vs T2w | P | 20 | 0.648 ± 0.020 | 0.607 | 4.957 | 14.9 | 0.704 | 0.751 |
| 7T T1w vs T2w | all | 20 | 0.648 ± 0.020 | 0.607 | 4.957 | 14.9 | 0.704 | 0.751 |
| 7T T1w vs T2w | all_qc | 20 | 0.648 ± 0.020 | 0.607 | 4.957 | 14.9 | 0.704 | 0.751 |
| 7T T1w vs FLAIR | P | 20 | 0.652 ± 0.017 | 0.603 | 3.161 | 11.4 | 0.709 | 0.805 |
| 7T T1w vs FLAIR | all | 20 | 0.652 ± 0.017 | 0.603 | 3.161 | 11.4 | 0.709 | 0.805 |
| 7T T1w vs FLAIR | all_qc | 20 | 0.652 ± 0.017 | 0.603 | 3.161 | 11.4 | 0.709 | 0.805 |
| 7T T2w vs FLAIR | P | 20 | 0.664 ± 0.020 | 0.623 | 3.622 | 11.6 | 0.692 | 0.754 |
| 7T T2w vs FLAIR | R | 81 | 0.590 ± 0.073 | 0.353 | 5.828 | 16.5 | 0.616 | 0.788 |
| 7T T2w vs FLAIR | R_qc | 30 | 0.633 ± 0.038 | 0.555 | 5.707 | 15.7 | 0.582 | 0.861 |
| 7T T2w vs FLAIR | all | 101 | 0.604 ± 0.073 | 0.353 | 5.391 | 15.6 | 0.619 | 0.809 |
| 7T T2w vs FLAIR | all_qc | 50 | 0.646 ± 0.036 | 0.555 | 4.873 | 14.0 | 0.654 | 0.781 |
| T1w 3T vs 7T | P | 20 | 0.743 ± 0.022 | 0.697 | 3.093 | 13.9 | 0.736 | 0.886 |
| T1w 3T vs 7T | all | 20 | 0.743 ± 0.022 | 0.697 | 3.093 | 13.9 | 0.736 | 0.886 |
| T1w 3T vs 7T | all_qc | 20 | 0.743 ± 0.022 | 0.697 | 3.093 | 13.9 | 0.736 | 0.886 |
| T2w 3T vs 7T | P | 20 | 0.712 ± 0.021 | 0.664 | 2.917 | 12.3 | 0.590 | 0.775 |
| T2w 3T vs 7T | all | 20 | 0.712 ± 0.021 | 0.664 | 2.917 | 12.3 | 0.590 | 0.775 |
| T2w 3T vs 7T | all_qc | 20 | 0.712 ± 0.021 | 0.664 | 2.917 | 12.3 | 0.590 | 0.775 |
| FLAIR 3T vs 7T | P | 20 | 0.724 ± 0.016 | 0.693 | 2.252 | 12.4 | 0.776 | 0.848 |
| FLAIR 3T vs 7T | all | 20 | 0.724 ± 0.016 | 0.693 | 2.252 | 12.4 | 0.776 | 0.848 |
| FLAIR 3T vs 7T | all_qc | 20 | 0.724 ± 0.016 | 0.693 | 2.252 | 12.4 | 0.776 | 0.848 |


## Per structure: mean Dice per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean | vol ml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| White Matter | 0.845 | 0.828 | 0.839 | 0.835 | 0.815 | 0.820 | 0.923 | 0.876 | 0.870 | 0.850 | 420.525 |
| Pallidum | 0.812 | 0.800 | 0.814 | 0.803 | 0.803 | 0.851 | 0.899 | 0.851 | 0.902 | 0.837 | 3.733 |
| Cerebellum Gray Matter | 0.850 | 0.858 | 0.845 | 0.799 | 0.814 | 0.793 | 0.866 | 0.832 | 0.855 | 0.835 | 91.824 |
| Putamen | 0.816 | 0.805 | 0.829 | 0.825 | 0.822 | 0.800 | 0.889 | 0.856 | 0.869 | 0.834 | 12.549 |
| Caudate and Accumbens | 0.802 | 0.779 | 0.812 | 0.800 | 0.778 | 0.804 | 0.907 | 0.881 | 0.875 | 0.826 | 9.496 |
| White Brainstem nuclei | 0.792 | 0.800 | 0.826 | 0.781 | 0.782 | 0.766 | 0.825 | 0.815 | 0.834 | 0.802 | 18.761 |
| Gray Matter | 0.770 | 0.752 | 0.780 | 0.753 | 0.739 | 0.744 | 0.864 | 0.866 | 0.852 | 0.791 | 502.773 |
| White Thalamus | 0.733 | 0.699 | 0.688 | 0.755 | 0.739 | 0.737 | 0.794 | 0.785 | 0.778 | 0.745 | 9.028 |
| Gray Thalamus | 0.720 | 0.731 | 0.725 | 0.724 | 0.723 | 0.700 | 0.815 | 0.757 | 0.792 | 0.743 | 6.802 |
| Gray hypothalamus | 0.678 | 0.680 | 0.712 | 0.681 | 0.675 | 0.687 | 0.780 | 0.758 | 0.797 | 0.717 | 1.046 |
| Cerebellum White Matter | 0.728 | 0.696 | 0.689 | 0.644 | 0.661 | 0.645 | 0.754 | 0.640 | 0.695 | 0.684 | 29.716 |
| Substantia Nigra and STN and Red Nucleus | 0.601 | 0.622 | 0.712 | 0.619 | 0.624 | 0.655 | 0.598 | 0.760 | 0.784 | 0.664 | 1.508 |
| White hypothalamus | 0.497 | 0.418 | 0.489 | 0.483 | 0.446 | 0.427 | 0.607 | 0.614 | 0.516 | 0.500 | 0.149 |
| Gray Brainstem nuclei | 0.329 | 0.409 | 0.420 | 0.355 | 0.372 | 0.418 | 0.479 | 0.452 | 0.479 | 0.413 | 3.114 |
| Hippocampal White Matter | 0.268 | 0.318 | 0.323 | 0.309 | 0.292 | 0.328 | 0.504 | 0.411 | 0.478 | 0.359 | 2.409 |
| Cerebellar Other | 0.255 | 0.191 | 0.217 | 0.208 | 0.339 | 0.154 | 0.380 | 0.235 | 0.202 | 0.242 | 1.037 |


## Per structure: volume ICC(A,1) per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| White Matter | 0.877 | 0.959 | 0.891 | 0.754 | 0.913 | 0.564 | 0.884 | 0.914 | 0.954 | 0.857 |
| Pallidum | 0.665 | 0.610 | 0.804 | 0.193 | 0.295 | 0.684 | 0.932 | 0.318 | 0.839 | 0.593 |
| Cerebellum Gray Matter | 0.886 | 0.758 | 0.828 | 0.676 | 0.814 | 0.870 | 0.679 | 0.594 | 0.835 | 0.771 |
| Putamen | 0.784 | 0.841 | 0.878 | 0.866 | 0.641 | 0.625 | 0.955 | 0.869 | 0.784 | 0.805 |
| Caudate and Accumbens | 0.633 | 0.562 | 0.907 | 0.866 | 0.869 | 0.925 | 0.884 | 0.855 | 0.764 | 0.807 |
| White Brainstem nuclei | 0.806 | 0.852 | 0.941 | 0.757 | 0.763 | 0.815 | 0.834 | 0.765 | 0.769 | 0.811 |
| Gray Matter | 0.824 | 0.661 | 0.895 | 0.824 | 0.879 | 0.947 | 0.963 | 0.942 | 0.968 | 0.878 |
| White Thalamus | 0.780 | 0.822 | 0.699 | 0.787 | 0.695 | 0.683 | 0.824 | 0.735 | 0.814 | 0.760 |
| Gray Thalamus | 0.415 | 0.270 | 0.463 | 0.599 | 0.843 | 0.611 | 0.537 | 0.478 | 0.493 | 0.523 |
| Gray hypothalamus | 0.861 | 0.496 | 0.651 | 0.731 | 0.531 | 0.787 | 0.438 | 0.586 | 0.808 | 0.654 |
| Cerebellum White Matter | 0.802 | 0.607 | 0.265 | 0.766 | 0.494 | 0.825 | 0.508 | 0.784 | 0.643 | 0.633 |
| Substantia Nigra and STN and Red Nucleus | -0.001 | 0.217 | 0.741 | 0.439 | 0.722 | 0.515 | 0.242 | 0.510 | 0.827 | 0.468 |
| White hypothalamus | 0.525 | 0.495 | 0.512 | 0.052 | 0.166 | 0.331 | 0.127 | 0.199 | 0.740 | 0.350 |
| Gray Brainstem nuclei | 0.363 | 0.253 | 0.604 | 0.601 | 0.740 | 0.534 | 0.270 | 0.477 | 0.681 | 0.502 |
| Hippocampal White Matter | 0.496 | 0.395 | 0.599 | 0.119 | 0.511 | 0.313 | 0.792 | 0.277 | 0.556 | 0.451 |
| Cerebellar Other | -0.015 | 0.057 | 0.241 | -0.163 | 0.366 | 0.122 | 0.085 | 0.108 | 0.027 | 0.092 |


## Per structure: mean relative volume difference % per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| White Matter | 5.2 | 2.8 | 4.5 | 7.9 | 3.5 | 11.0 | 4.7 | 3.8 | 2.5 | 5.1 |
| Pallidum | 7.5 | 10.5 | 5.5 | 19.9 | 18.8 | 9.2 | 2.8 | 18.3 | 6.8 | 11.0 |
| Cerebellum Gray Matter | 4.4 | 7.0 | 4.6 | 4.9 | 3.2 | 7.1 | 6.1 | 6.0 | 4.3 | 5.3 |
| Putamen | 7.9 | 6.8 | 4.9 | 4.4 | 6.8 | 16.6 | 2.5 | 4.0 | 5.1 | 6.6 |
| Caudate and Accumbens | 9.7 | 11.4 | 4.1 | 5.7 | 5.3 | 4.4 | 4.9 | 5.7 | 7.3 | 6.5 |
| White Brainstem nuclei | 5.3 | 4.9 | 2.6 | 6.4 | 6.2 | 6.7 | 4.5 | 7.1 | 6.4 | 5.6 |
| Gray Matter | 7.5 | 9.7 | 3.6 | 5.8 | 4.2 | 2.8 | 2.5 | 2.8 | 2.0 | 4.6 |
| White Thalamus | 8.5 | 7.0 | 8.7 | 6.8 | 7.6 | 10.3 | 6.9 | 7.1 | 6.4 | 7.7 |
| Gray Thalamus | 12.7 | 22.7 | 12.9 | 7.3 | 4.8 | 10.1 | 10.7 | 9.2 | 13.1 | 11.5 |
| Gray hypothalamus | 5.3 | 11.4 | 7.6 | 6.2 | 8.5 | 5.5 | 13.2 | 9.8 | 5.5 | 8.1 |
| Cerebellum White Matter | 6.8 | 13.0 | 20.9 | 5.4 | 12.4 | 10.3 | 11.7 | 5.4 | 9.4 | 10.6 |
| Substantia Nigra and STN and Red Nucleus | 23.1 | 17.5 | 7.5 | 14.1 | 10.9 | 15.1 | 35.8 | 11.5 | 7.1 | 15.8 |
| White hypothalamus | 12.3 | 15.5 | 12.2 | 51.8 | 35.6 | 16.7 | 38.8 | 27.4 | 12.1 | 24.7 |
| Gray Brainstem nuclei | 14.7 | 15.0 | 12.5 | 13.2 | 11.1 | 13.7 | 27.2 | 14.0 | 10.8 | 14.7 |
| Hippocampal White Matter | 12.0 | 17.7 | 8.4 | 30.4 | 10.3 | 24.3 | 5.7 | 19.5 | 10.1 | 15.4 |
| Cerebellar Other | 53.7 | 71.4 | 40.4 | 48.6 | 33.4 | 60.6 | 44.9 | 45.4 | 89.4 | 54.2 |

# FastNextBrain self-consistency on MRIxFields: nxbsupersynth (18 SuperSynth structures)

Same analysis as `../nxb16` and `../nxbsimplified`, with FastNextBrain mapped to the SuperSynth label
set. Labels: native FastNextBrain segmentation -> `map_segmentation(seg, "nxbsupersynth")` of
`nxb_label_mapping.py`. It simplifies first, then gives every class the SuperSynth id of the right side
for all voxels (the hemispheres are not split), with the claustrum merged into Cerebral-White-Matter.
Names and colours come from `SuperSynthWholeLUT.txt` without the "Right-" prefix. This gives
**18 structures**. All commands are in `run.sh`; plots and visual examples are in `results-visual.ipynb`.

Because the labels have SuperSynth names, the results can be compared structure by structure with
SuperSynth's own self-consistency (`../../evaluate_supersynth_segmentation_pared_data`, same pairs and
same metrics; SuperSynth hemispheres combined).

### Notes on the nxbsupersynth mapping

These come from `mapping/nextbrain_to_nxbsupersynth.yaml`. I did not modify it.

- **Basal-Forebrain (866)** contains exactly the NextBrain labels of substantia nigra (compact and
  reticular), subthalamic nucleus (3 parts) and red nucleus. It is the same group as nxb16's
  "Substantia Nigra and STN and Red Nucleus", with the same results. It is not a basal forebrain, so its
  comparison with SuperSynth's Basal-Forebrain is not like for like.
- **Accumbens-area (58)** contains the nucleus accumbens core plus diagonal band, optic tract, fasciculus
  retroflexus, ventral tegmental area, midbrain (mesencephalon), peripeduncular nucleus and infundibular
  stalk. Its mean volume is 5.4 ml, against 1.1 ml for SuperSynth's accumbens.
- **Optic-Chiasm (85)** = optic chiasm + optic nerve, but FastNextBrain labels almost none of it
  (mean 0.05 ml, against 0.17 ml in SuperSynth).
- Ventricles, CSF and WM-hypointensities have no nxbsupersynth class, so they are not evaluated here.

## Data, pairs and registration QC

Identical to nxb16 (see `../nxb16/results-summary.md` for details):
- **P**: 20 prospective subjects, 20 pairs for every comparison.
- **R**: retrospective subjects, one session each. They contribute 3T contrast pairs (142–143) and 7T
  T2w vs FLAIR (81).
- **QC**: a pair passes if its FastNextBrain brain-mask Dice is >= 0.92. The same pairs pass as in nxb16:
  43/142, 78/143, 102/142 and 30/81 R pairs; all P pairs pass. Tables report **R** (all) and **R_qc**
  (passing). The structure tables use **all_qc** = P + R_qc.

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

## Main numbers (per-pair mean Dice over the 18 structures)

The last column is SuperSynth's own self-consistency on the same pairs, averaged over the same 18
structures (P). It is computed from `../../evaluate_supersynth_segmentation_pared_data/per_pair_structure.csv`.

| comparison | P (n=20) | R_qc (n) | R all (n) | SuperSynth, same 18 structures, P |
|---|---|---|---|---|
| 3T T1w vs T2w   | 0.753 ± 0.030 | 0.692 (43)  | 0.625 (142) | 0.878 |
| 3T T1w vs FLAIR | 0.712 ± 0.017 | 0.703 (78)  | 0.664 (143) | 0.829 |
| 3T T2w vs FLAIR | 0.705 ± 0.018 | 0.734 (102) | 0.709 (142) | 0.811 |
| 7T T1w vs T2w   | 0.716 ± 0.023 | –           | –           | 0.853 |
| 7T T1w vs FLAIR | 0.687 ± 0.014 | –           | –           | 0.806 |
| 7T T2w vs FLAIR | 0.703 ± 0.018 | 0.698 (30)  | 0.647 (81)  | 0.804 |
| T1w 3T vs 7T    | 0.807 ± 0.021 | –           | –           | 0.927 |
| T2w 3T vs 7T    | 0.783 ± 0.018 | –           | –           | 0.914 |
| FLAIR 3T vs 7T  | 0.767 ± 0.015 | –           | –           | 0.872 |

Mean relative volume difference per pair (P): 10–13% across contrasts, 9–10% across fields. Median
volume ICC over structures: 0.57–0.77 across contrasts, 0.79–0.83 across fields.

## Conclusions

1. **Ceiling with the SuperSynth label set.** FastNextBrain agrees with itself at a mean Dice of
   0.69–0.75 across contrasts and 0.77–0.81 across fields (P). That is higher than with nxb16
   (0.65–0.68 / 0.71–0.74), because the nxbsupersynth classes are coarser: e.g. one thalamus instead of
   white/gray thalamus, and no hippocampal white matter or "Cerebellar Other" class.
2. **SuperSynth is clearly more self-consistent than FastNextBrain on the same structures and pairs**:
   by 0.10–0.14 Dice in every comparison (0.80–0.88 across contrasts, 0.87–0.93 across fields).
   Every one of the 18 structures has a higher mean Dice with SuperSynth (table below). Part of this
   comes from SuperSynth's smoother 1 mm boundaries, but the gap is largest for the small structures,
   where FastNextBrain's 0.5 mm detail varies most with the contrast.
3. **Same ordering as the other label sets.** Across fields is better than across contrasts. T1w 3T vs 7T
   is the most consistent comparison (0.81). FLAIR comparisons are the least consistent.
4. **Retrospective data** after QC (0.69–0.73) agrees with P. Without QC it is lower (0.63–0.71)
   because of misregistered images.

### Per structure: FastNextBrain (nxbsupersynth) vs SuperSynth

Mean Dice and volume ICC over the 9 comparisons, all_qc:

| structure | label | vol ml | FNB Dice | FNB worst comp. | FNB ICC | FNB rel. vol. diff | SuperSynth Dice | SuperSynth ICC |
|---|---|---|---|---|---|---|---|---|
| Cerebral-White-Matter | 41 | 422 | 0.85 | 0.82 | 0.86 | 5% | 0.89 | 0.84 |
| Cerebral-Cortex | 42 | 493 | 0.79 | 0.74 | 0.88 | 5% | 0.82 | 0.95 |
| Cerebellum-White-Matter | 46 | 30.8 | 0.72 | 0.68 | 0.62 | 11% | 0.81 | 0.68 |
| Cerebellum-Cortex | 47 | 91.8 | 0.84 | 0.79 | 0.77 | 5% | 0.89 | 0.86 |
| Thalamus | 49 | 15.8 | 0.90 | 0.88 | 0.89 | 5% | 0.94 | 0.90 |
| Caudate | 50 | 8.5 | 0.83 | 0.78 | 0.78 | 7% | 0.91 | 0.95 |
| Putamen | 51 | 10.9 | 0.88 | 0.85 | 0.85 | 5% | 0.92 | 0.88 |
| Pallidum | 52 | 3.7 | 0.84 | 0.80 | 0.59 | 11% | 0.90 | 0.80 |
| Brain-Stem | 16 | 17.9 | 0.86 | 0.84 | 0.79 | 7% | 0.93 | 0.92 |
| Hippocampus | 53 | 7.9 | 0.84 | 0.80 | 0.79 | 7% | 0.89 | 0.89 |
| Amygdala | 54 | 3.5 | 0.83 | 0.79 | 0.82 | 6% | 0.87 | 0.79 |
| Accumbens-area* | 58 | 5.4 | 0.71 | 0.65 | 0.43 | 17% | 0.87 | 0.84 |
| Optic-Chiasm | 85 | 0.05 | 0.25 | 0.14 | 0.34 | 49% | 0.66 | 0.50 |
| HypoThal-noMB | 820 | 0.8 | 0.67 | 0.62 | 0.69 | 7% | 0.84 | 0.78 |
| Fornix | 822 | 0.4 | 0.54 | 0.43 | 0.69 | 12% | 0.75 | 0.76 |
| MammillaryBody | 844 | 0.4 | 0.64 | 0.56 | 0.57 | 11% | 0.77 | 0.64 |
| Basal-Forebrain* | 866 | 1.5 | 0.66 | 0.60 | 0.47 | 16% | 0.81 | 0.68 |
| SeptalNuc | 870 | 0.2 | 0.58 | 0.48 | 0.55 | 13% | 0.78 | 0.76 |

\* different definition from SuperSynth's class (see the notes on the mapping).

### Structures FastNextBrain segments consistently (Dice >= 0.83, all_qc)

Thalamus, putamen, brainstem, cerebral white matter, hippocampus, pallidum, cerebellar cortex,
amygdala and caudate (0.83–0.90). Their volumes are reproducible (ICC 0.77–0.89, relative difference
5–7%), except the **pallidum**: its overlap is good, but its volume ICC is only 0.59. It is about 20%
larger on 7T T2w/FLAIR than on 7T T1w, about 11% larger on 3T FLAIR than on 3T T1w/T2w, and 18% larger on
7T T2w than on 3T T2w. Cerebral cortex reaches 0.79 (thin ribbon) with a good volume ICC (0.88).

### Structures FastNextBrain does NOT segment consistently

- **Optic-Chiasm**: Dice 0.25, ICC 0.34, 49% volume difference. FastNextBrain barely labels it.
- **Fornix** (0.54) and **SeptalNuc** (0.58): small midline structures. The fornix is 14–23% smaller
  on 7T T2w/FLAIR than on 7T T1w.
- **MammillaryBody** (0.64), **HypoThal-noMB** (0.67).
- **Basal-Forebrain** (= SN/STN/RN, 0.66, ICC 0.47): 31–40% larger on 3T T2w/FLAIR than on 3T T1w, and 37%
  larger on 7T T1w than on 3T T1w.
- **Accumbens-area** (0.71, ICC 0.43, 17% volume difference): its broad definition (midbrain, VTA, optic
  tract ...) makes it inconsistent. It is 31–33% smaller on 7T T2w/FLAIR than on 7T T1w.
- **Cerebellum-White-Matter** (0.72, ICC 0.62): 9–15% smaller on FLAIR than on T1w/T2w at 3T and 7T,
  and about 11% larger on 7T than on 3T for T1w and FLAIR.

**Practical implication.** If FastNextBrain mapped to SuperSynth labels is used as the reference, the
ceiling is 0.69–0.81 mean Dice. It is about 0.12 lower than SuperSynth's own ceiling on the same
structures. For evaluation, the 9 large structures above are reliable. Optic-Chiasm, Fornix and
SeptalNuc are not, and the two re-defined classes (Basal-Forebrain, Accumbens-area) should not be
compared with SuperSynth's classes of the same name.

## Files

Same as nxb16: `pairs.csv`, `pair_counts.csv`, `qc.csv`, `per_pair_structure.csv`, `per_pair.csv`,
`per_pair_qc.csv`, `summary_comparison.csv`, `summary_structure.csv`, `summary_structure_wide.csv`
(all_qc, rows in the fixed anatomical order shared with the other SuperSynth-label evaluation), `results-visual.ipynb`.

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
| 3T T1w vs T2w | P | 20 | 0.753 ± 0.030 | 0.657 | 4.208 | 11.1 | 0.768 | 0.865 |
| 3T T1w vs T2w | R | 142 | 0.625 ± 0.076 | 0.302 | 3.365 | 10.7 | 0.706 | 0.871 |
| 3T T1w vs T2w | R_qc | 43 | 0.692 ± 0.026 | 0.636 | 3.619 | 11.0 | 0.658 | 0.920 |
| 3T T1w vs T2w | all | 162 | 0.641 ± 0.083 | 0.302 | 3.469 | 10.8 | 0.728 | 0.878 |
| 3T T1w vs T2w | all_qc | 63 | 0.711 ± 0.040 | 0.636 | 3.806 | 11.0 | 0.756 | 0.916 |
| 3T T1w vs FLAIR | P | 20 | 0.712 ± 0.017 | 0.678 | 2.950 | 13.0 | 0.660 | 0.829 |
| 3T T1w vs FLAIR | R | 143 | 0.664 ± 0.071 | 0.305 | 4.347 | 12.4 | 0.627 | 0.884 |
| 3T T1w vs FLAIR | R_qc | 78 | 0.703 ± 0.024 | 0.631 | 4.498 | 12.3 | 0.596 | 0.899 |
| 3T T1w vs FLAIR | all | 163 | 0.670 ± 0.068 | 0.305 | 4.175 | 12.5 | 0.658 | 0.879 |
| 3T T1w vs FLAIR | all_qc | 98 | 0.705 ± 0.023 | 0.631 | 4.182 | 12.5 | 0.661 | 0.852 |
| 3T T2w vs FLAIR | P | 20 | 0.705 ± 0.018 | 0.664 | 4.004 | 12.8 | 0.566 | 0.832 |
| 3T T2w vs FLAIR | R | 142 | 0.709 ± 0.069 | 0.384 | 2.654 | 10.1 | 0.817 | 0.883 |
| 3T T2w vs FLAIR | R_qc | 102 | 0.734 ± 0.032 | 0.663 | 2.622 | 10.0 | 0.794 | 0.883 |
| 3T T2w vs FLAIR | all | 162 | 0.708 ± 0.065 | 0.384 | 2.821 | 10.5 | 0.800 | 0.853 |
| 3T T2w vs FLAIR | all_qc | 122 | 0.729 ± 0.032 | 0.663 | 2.849 | 10.4 | 0.773 | 0.836 |
| 7T T1w vs T2w | P | 20 | 0.716 ± 0.023 | 0.647 | 4.388 | 12.8 | 0.707 | 0.828 |
| 7T T1w vs T2w | all | 20 | 0.716 ± 0.023 | 0.647 | 4.388 | 12.8 | 0.707 | 0.828 |
| 7T T1w vs T2w | all_qc | 20 | 0.716 ± 0.023 | 0.647 | 4.388 | 12.8 | 0.707 | 0.828 |
| 7T T1w vs FLAIR | P | 20 | 0.687 ± 0.014 | 0.662 | 2.885 | 13.4 | 0.696 | 0.804 |
| 7T T1w vs FLAIR | all | 20 | 0.687 ± 0.014 | 0.662 | 2.885 | 13.4 | 0.696 | 0.804 |
| 7T T1w vs FLAIR | all_qc | 20 | 0.687 ± 0.014 | 0.662 | 2.885 | 13.4 | 0.696 | 0.804 |
| 7T T2w vs FLAIR | P | 20 | 0.703 ± 0.018 | 0.664 | 3.084 | 10.0 | 0.733 | 0.817 |
| 7T T2w vs FLAIR | R | 81 | 0.647 ± 0.086 | 0.365 | 4.955 | 11.2 | 0.705 | 0.848 |
| 7T T2w vs FLAIR | R_qc | 30 | 0.698 ± 0.040 | 0.613 | 4.830 | 10.5 | 0.749 | 0.869 |
| 7T T2w vs FLAIR | all | 101 | 0.658 ± 0.081 | 0.365 | 4.585 | 11.0 | 0.768 | 0.833 |
| 7T T2w vs FLAIR | all_qc | 50 | 0.700 ± 0.033 | 0.613 | 4.132 | 10.3 | 0.770 | 0.856 |
| T1w 3T vs 7T | P | 20 | 0.807 ± 0.021 | 0.776 | 2.712 | 10.2 | 0.791 | 0.911 |
| T1w 3T vs 7T | all | 20 | 0.807 ± 0.021 | 0.776 | 2.712 | 10.2 | 0.791 | 0.911 |
| T1w 3T vs 7T | all_qc | 20 | 0.807 ± 0.021 | 0.776 | 2.712 | 10.2 | 0.791 | 0.911 |
| T2w 3T vs 7T | P | 20 | 0.783 ± 0.018 | 0.743 | 2.488 | 9.3 | 0.791 | 0.857 |
| T2w 3T vs 7T | all | 20 | 0.783 ± 0.018 | 0.743 | 2.488 | 9.3 | 0.791 | 0.857 |
| T2w 3T vs 7T | all_qc | 20 | 0.783 ± 0.018 | 0.743 | 2.488 | 9.3 | 0.791 | 0.857 |
| FLAIR 3T vs 7T | P | 20 | 0.767 ± 0.015 | 0.732 | 1.922 | 9.7 | 0.826 | 0.890 |
| FLAIR 3T vs 7T | all | 20 | 0.767 ± 0.015 | 0.732 | 1.922 | 9.7 | 0.826 | 0.890 |
| FLAIR 3T vs 7T | all_qc | 20 | 0.767 ± 0.015 | 0.732 | 1.922 | 9.7 | 0.826 | 0.890 |


## Per structure: mean Dice per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean | vol ml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Cerebral-White-Matter | 0.847 | 0.830 | 0.841 | 0.837 | 0.817 | 0.822 | 0.924 | 0.878 | 0.872 | 0.852 | 422.082 |
| Cerebral-Cortex | 0.770 | 0.752 | 0.780 | 0.753 | 0.738 | 0.743 | 0.864 | 0.867 | 0.852 | 0.791 | 492.870 |
| Cerebellum-White-Matter | 0.763 | 0.734 | 0.716 | 0.685 | 0.699 | 0.691 | 0.783 | 0.681 | 0.730 | 0.720 | 30.753 |
| Cerebellum-Cortex | 0.850 | 0.858 | 0.845 | 0.799 | 0.814 | 0.793 | 0.866 | 0.832 | 0.855 | 0.835 | 91.824 |
| Thalamus | 0.882 | 0.887 | 0.885 | 0.897 | 0.877 | 0.883 | 0.928 | 0.911 | 0.911 | 0.896 | 15.831 |
| Caudate | 0.800 | 0.775 | 0.810 | 0.805 | 0.786 | 0.804 | 0.918 | 0.881 | 0.876 | 0.828 | 8.504 |
| Putamen | 0.858 | 0.851 | 0.869 | 0.875 | 0.866 | 0.851 | 0.923 | 0.906 | 0.905 | 0.878 | 10.869 |
| Pallidum | 0.812 | 0.800 | 0.814 | 0.803 | 0.803 | 0.851 | 0.899 | 0.851 | 0.902 | 0.837 | 3.733 |
| Brain-Stem | 0.852 | 0.855 | 0.881 | 0.846 | 0.836 | 0.841 | 0.895 | 0.882 | 0.885 | 0.864 | 17.864 |
| Hippocampus | 0.812 | 0.811 | 0.819 | 0.822 | 0.819 | 0.803 | 0.912 | 0.869 | 0.880 | 0.839 | 7.902 |
| Amygdala | 0.810 | 0.807 | 0.828 | 0.814 | 0.789 | 0.822 | 0.852 | 0.877 | 0.884 | 0.831 | 3.464 |
| Accumbens-area | 0.645 | 0.681 | 0.715 | 0.649 | 0.649 | 0.690 | 0.767 | 0.767 | 0.781 | 0.705 | 5.402 |
| Optic-Chiasm | 0.202 | 0.137 | 0.246 | 0.302 | 0.141 | 0.220 | 0.427 | 0.416 | 0.146 | 0.249 | 0.053 |
| HypoThal-noMB | 0.624 | 0.631 | 0.665 | 0.635 | 0.634 | 0.640 | 0.741 | 0.718 | 0.757 | 0.672 | 0.815 |
| Fornix | 0.526 | 0.514 | 0.505 | 0.534 | 0.430 | 0.434 | 0.743 | 0.624 | 0.527 | 0.537 | 0.416 |
| MammillaryBody | 0.617 | 0.597 | 0.638 | 0.630 | 0.557 | 0.589 | 0.722 | 0.708 | 0.676 | 0.637 | 0.379 |
| Basal-Forebrain | 0.601 | 0.622 | 0.712 | 0.619 | 0.624 | 0.655 | 0.598 | 0.760 | 0.784 | 0.664 | 1.508 |
| SeptalNuc | 0.531 | 0.539 | 0.556 | 0.584 | 0.486 | 0.476 | 0.765 | 0.661 | 0.585 | 0.576 | 0.199 |


## Per structure: volume ICC(A,1) per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Cerebral-White-Matter | 0.880 | 0.959 | 0.893 | 0.761 | 0.912 | 0.578 | 0.884 | 0.912 | 0.954 | 0.859 |
| Cerebral-Cortex | 0.829 | 0.656 | 0.890 | 0.822 | 0.877 | 0.947 | 0.962 | 0.943 | 0.968 | 0.877 |
| Cerebellum-White-Matter | 0.852 | 0.542 | 0.265 | 0.798 | 0.536 | 0.831 | 0.530 | 0.725 | 0.530 | 0.623 |
| Cerebellum-Cortex | 0.886 | 0.758 | 0.828 | 0.676 | 0.814 | 0.870 | 0.679 | 0.594 | 0.835 | 0.771 |
| Thalamus | 0.930 | 0.802 | 0.892 | 0.871 | 0.846 | 0.800 | 0.964 | 0.942 | 0.934 | 0.887 |
| Caudate | 0.563 | 0.514 | 0.899 | 0.794 | 0.785 | 0.910 | 0.963 | 0.831 | 0.770 | 0.781 |
| Putamen | 0.806 | 0.886 | 0.889 | 0.878 | 0.752 | 0.773 | 0.947 | 0.925 | 0.754 | 0.846 |
| Pallidum | 0.665 | 0.610 | 0.804 | 0.193 | 0.295 | 0.684 | 0.932 | 0.318 | 0.839 | 0.593 |
| Brain-Stem | 0.745 | 0.687 | 0.913 | 0.738 | 0.669 | 0.864 | 0.757 | 0.849 | 0.902 | 0.792 |
| Hippocampus | 0.614 | 0.930 | 0.703 | 0.627 | 0.758 | 0.773 | 0.956 | 0.832 | 0.901 | 0.788 |
| Amygdala | 0.806 | 0.784 | 0.918 | 0.809 | 0.814 | 0.901 | 0.569 | 0.843 | 0.940 | 0.821 |
| Accumbens-area | 0.224 | 0.352 | 0.594 | 0.163 | 0.149 | 0.768 | 0.305 | 0.862 | 0.481 | 0.433 |
| Optic-Chiasm | 0.179 | 0.258 | 0.186 | 0.395 | 0.443 | 0.404 | 0.658 | 0.297 | 0.245 | 0.341 |
| HypoThal-noMB | 0.880 | 0.666 | 0.641 | 0.592 | 0.565 | 0.737 | 0.912 | 0.463 | 0.729 | 0.687 |
| Fornix | 0.663 | 0.867 | 0.619 | 0.638 | 0.428 | 0.604 | 0.826 | 0.752 | 0.796 | 0.688 |
| MammillaryBody | 0.767 | 0.565 | 0.686 | 0.497 | 0.264 | 0.640 | 0.210 | 0.684 | 0.825 | 0.571 |
| Basal-Forebrain | -0.001 | 0.217 | 0.741 | 0.439 | 0.722 | 0.515 | 0.242 | 0.510 | 0.827 | 0.468 |
| SeptalNuc | 0.567 | 0.383 | 0.558 | 0.776 | 0.396 | 0.586 | 0.638 | 0.652 | 0.401 | 0.551 |


## Per structure: mean relative volume difference % per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Cerebral-White-Matter | 5.0 | 2.8 | 4.4 | 7.7 | 3.6 | 10.7 | 4.7 | 3.9 | 2.5 | 5.0 |
| Cerebral-Cortex | 7.4 | 9.9 | 3.8 | 5.9 | 4.3 | 2.8 | 2.6 | 2.8 | 2.1 | 4.6 |
| Cerebellum-White-Matter | 5.4 | 15.0 | 21.2 | 4.5 | 10.9 | 10.1 | 11.6 | 6.2 | 11.6 | 10.7 |
| Cerebellum-Cortex | 4.4 | 7.0 | 4.6 | 4.9 | 3.2 | 7.1 | 6.1 | 6.0 | 4.3 | 5.3 |
| Thalamus | 4.4 | 7.4 | 4.2 | 4.9 | 4.8 | 6.7 | 2.3 | 2.6 | 3.3 | 4.5 |
| Caudate | 12.1 | 13.2 | 4.6 | 6.3 | 7.2 | 5.2 | 2.8 | 6.1 | 7.0 | 7.2 |
| Putamen | 7.5 | 5.6 | 4.7 | 4.3 | 4.8 | 10.4 | 2.6 | 2.9 | 5.7 | 5.4 |
| Pallidum | 7.5 | 10.5 | 5.5 | 19.9 | 18.8 | 9.2 | 2.8 | 18.3 | 6.8 | 11.0 |
| Brain-Stem | 8.6 | 9.6 | 3.4 | 7.2 | 8.1 | 5.4 | 6.5 | 6.4 | 4.2 | 6.6 |
| Hippocampus | 13.3 | 4.3 | 9.9 | 9.1 | 5.7 | 6.0 | 2.1 | 5.3 | 3.5 | 6.6 |
| Amygdala | 7.6 | 9.0 | 4.4 | 6.1 | 5.6 | 4.2 | 10.5 | 4.2 | 3.0 | 6.1 |
| Accumbens-area | 21.3 | 14.9 | 9.7 | 33.0 | 30.9 | 7.0 | 19.5 | 4.9 | 12.4 | 17.1 |
| Optic-Chiasm | 32.8 | 53.6 | 57.1 | 57.9 | 53.2 | 43.5 | 30.4 | 44.3 | 63.9 | 48.5 |
| HypoThal-noMB | 4.0 | 7.7 | 7.6 | 10.1 | 8.8 | 5.8 | 3.4 | 13.4 | 6.5 | 7.5 |
| Fornix | 13.0 | 7.9 | 13.9 | 14.4 | 23.4 | 11.8 | 8.7 | 8.5 | 10.4 | 12.4 |
| MammillaryBody | 8.1 | 12.6 | 7.9 | 11.8 | 17.8 | 10.3 | 19.9 | 8.5 | 6.4 | 11.5 |
| Basal-Forebrain | 23.1 | 17.5 | 7.5 | 14.1 | 10.9 | 15.1 | 35.8 | 11.5 | 7.1 | 15.8 |
| SeptalNuc | 12.6 | 16.0 | 13.3 | 8.8 | 18.7 | 14.8 | 10.8 | 12.4 | 13.9 | 13.5 |

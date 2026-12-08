# FastNextBrain self-consistency on MRIxFields: nxbsimplified (all structures)

Same analysis as `../nxb16`, but with every NextBrain structure of the simplified segmentation instead
of the 16 nxb16 groups. Labels: native FastNextBrain segmentation -> `simplify()` of
`nxb_label_mapping.py` (labels of `labels_to_remove.yaml` filled with the nearest kept region). Every
remaining non-background label is a structure: **230 structures** (bilateral, left and right share the
label). All commands are in `run.sh`; plots and visual examples are in `results-visual.ipynb`.

Structure names come from the per-case `lut.txt` (identical in all 948 cases), with the BIDS
`desc-nextbrain_dseg.tsv` as fallback. Two notes on names:
- Label 3 is the **whole cerebral cortex**: FastNextBrain in-vivo does not parcellate it, but the
  TSV calls it "frontal_pole". It is reported as `cerebral_cortex`.
- The TSV has wrong names for some labels. For example, 846 is `white_matter_of_the_cerebellum` in `lut.txt`
  but "white_matter_of_hindbrain" in the TSV.

The TSV also has one malformed colour (label 835, `#28140b4`), drawn in grey in the notebook. The TSV was not modified.

## Data, pairs and registration QC

Identical to nxb16 (see `../nxb16/results-summary.md` for details):
- **P**: 20 prospective subjects, 20 pairs for every comparison.
- **R**: retrospective subjects, one session each. They contribute 3T contrast pairs (142–143) and 7T
  T2w vs FLAIR (81). No R subject has a 7T T1w together with T2w/FLAIR.
- Some R images are not co-registered with the other contrasts of their subject. A pair passes QC
  (`qc.csv`) if its brain-mask Dice is >= 0.92, the lowest of any P pair. Tables report **R** (all) and
  **R_qc** (passing). The structure tables use **all_qc** = P + R_qc.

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

## Main numbers (per-pair mean Dice over structures)

| comparison | P (n=20), unweighted | R_qc (n) | R all (n) | P, structures >= 0.2 ml | P, volume-weighted |
|---|---|---|---|---|---|
| 3T T1w vs T2w   | 0.309 ± 0.037 | 0.243 (43)  | 0.195 (142) | 0.53 | 0.79 |
| 3T T1w vs FLAIR | 0.295 ± 0.027 | 0.262 (78)  | 0.230 (143) | 0.53 | 0.75 |
| 3T T2w vs FLAIR | 0.263 ± 0.027 | 0.288 (102) | 0.267 (142) | 0.49 | 0.75 |
| 7T T1w vs T2w   | 0.280 ± 0.026 | –           | –           | 0.50 | 0.74 |
| 7T T1w vs FLAIR | 0.269 ± 0.016 | –           | –           | 0.50 | 0.73 |
| 7T T2w vs FLAIR | 0.274 ± 0.028 | 0.262 (30)  | 0.223 (81)  | 0.52 | 0.75 |
| T1w 3T vs 7T    | 0.426 ± 0.034 | –           | –           | 0.64 | 0.84 |
| T2w 3T vs 7T    | 0.369 ± 0.026 | –           | –           | 0.58 | 0.81 |
| FLAIR 3T vs 7T  | 0.381 ± 0.020 | –           | –           | 0.62 | 0.81 |

## Conclusions

1. **At full NextBrain resolution FastNextBrain is not self-consistent for most structures.** The
   unweighted mean Dice over the 230 structures is 0.26–0.31 across contrasts and 0.37–0.43 across
   fields. Only 4 structures reach a mean Dice >= 0.8, 16 reach >= 0.7, 43 reach >= 0.5 and 107 reach >= 0.3.
   The other 123 structures are below 0.3. This is the ceiling for any model evaluated against
   FastNextBrain with the full label set.
2. **Consistency is driven by size** (Spearman rho = 0.84 between mean Dice and log volume):

   | mean volume | n structures | median Dice | median volume ICC |
   |---|---|---|---|
   | < 0.05 ml | 109 | 0.12 | 0.24 |
   | 0.05–0.2 ml | 52 | 0.31 | 0.30 |
   | 0.2–1 ml | 48 | 0.49 | 0.38 |
   | 1–5 ml | 12 | 0.71 | 0.46 |
   | > 5 ml | 9 | 0.72 | 0.76 |

   (At 0.5 mm, 0.05 ml = 400 voxels.) Half of the label set lies under 0.05 ml, where a shift of 1–2
   voxels destroys the overlap. Volume ICCs are low as well, so it is not only a boundary effect:
   the amount of each small structure changes with the contrast/field.
3. **Same ordering as nxb16.** Across fields (same contrast) is clearly better than across contrasts.
   T1w 3T vs 7T is the most consistent comparison. Weighted by volume the agreement is 0.73–0.79
   across contrasts and 0.81–0.84 across fields: most voxels are labelled consistently, while most
   *structures* are not.
4. **Retrospective data.** As in nxb16, the R pairs need the registration QC. The R_qc values
   (0.24–0.29) are close to P.
5. **Splitting nxb16 groups costs consistency.** The whole thalamus in nxb16 reaches 0.74, while
   most thalamic nuclei here are below 0.5 (median about 0.3). Hippocampal subfields, hypothalamic nuclei
   and brainstem nuclei/tracts are similarly much worse than the groups that contain them.

### Structures FastNextBrain segments consistently (mean Dice over comparisons >= 0.7, all_qc)

| structure | label | vol ml | Dice | worst comparison | volume ICC | mean rel. vol. diff |
|---|---|---|---|---|---|---|
| putamen | 79 | 10.8 | 0.88 | 0.85 | 0.85 | 5% |
| white_matter_of_forebrain | 7 | 419 | 0.85 | 0.82 | 0.86 | 5% |
| head_of_caudate | 48 | 6.0 | 0.84 | 0.80 | 0.73 | 9% |
| external_segment_of_globus_pallidus | 119 | 2.6 | 0.81 | 0.76 | 0.52 | 14% |
| cerebral_cortex | 3 | 493 | 0.79 | 0.74 | 0.88 | 5% |
| parvocellular_division_of_va (thalamus) | 222 | 1.3 | 0.75 | 0.69 | 0.43 | 18% |
| body_of_caudate | 118 | 2.2 | 0.75 | 0.67 | 0.47 | 16% |
| internal_segment_of_globus_pallidus | 206 | 1.1 | 0.74 | 0.66 | 0.51 | 12% |
| medial_nucleus_of_pulvinar | 508 | 1.5 | 0.73 | 0.67 | 0.48 | 17% |
| lateral_nucleus (amygdala) | 377 | 1.0 | 0.73 | 0.68 | 0.64 | 12% |
| ventral_division_of_basomedial_nucleus (amygdala) | 217 | 0.5 | 0.73 | 0.66 | 0.83 | 8% |
| core_of_nucleus_accumbens | 101 | 1.0 | 0.72 | 0.64 | 0.50 | 22% |
| myelencephalon (medulla oblongata) | 662 | 1.6 | 0.72 | 0.56 | 0.45 | 20% |
| pons | 580 | 7.6 | 0.72 | 0.67 | 0.43 | 17% |
| basolateral_nucleus (amygdala) | 216 | 0.9 | 0.72 | 0.67 | 0.67 | 11% |
| midbrain (mesencephalon) | 384 | 3.7 | 0.71 | 0.64 | 0.39 | 18% |

Only putamen, forebrain WM, cerebral cortex and head of caudate combine good overlap with good volume
agreement (ICC >= 0.7). The others overlap reasonably, but their volumes are not reproducible across
subjects (ICC 0.4–0.6), because the internal borders (pons/midbrain/medulla, caudate head/body, GPe/GPi)
move with the contrast.

### Structures FastNextBrain does NOT segment consistently

- **123/230 structures have mean Dice < 0.3**, almost all smaller than 0.2 ml.
- **Hippocampal subfields and layers** (CA1–CA4 strata, dentate gyrus granular/molecular layers):
  median Dice about 0.15.
- **Small thalamic nuclei**: e.g. central medial, central dorsal, suprageniculate, anterodorsal,
  rhomboid, centromedian, pulvinar (residual label), parataenial; all < 0.15.
- **Brainstem nuclei and tracts**: e.g. facial nucleus, inferior olive, central gray of medulla,
  solitary tract, interstitial nucleus of Cajal; < 0.05.
- **Hypothalamic/small nuclei**: e.g. supramammillary, arcuate, paraventricular, parasubthalamic;
  < 0.35.
- Dice of about 0 (no overlap at all between A and B): solitary tract, interstitial nucleus of Cajal,
  optic nerve, pineal body.

The full ranking is in `summary_structure_wide.csv` and in the tables below.

**Practical implication.** Evaluating a model against FastNextBrain at the full label set is only
meaningful for the 43 structures with Dice >= 0.5 (mostly >= 0.2 ml). Below that, disagreement with
FastNextBrain is at the level of FastNextBrain's own inconsistency. Report results per structure with
this ceiling next to them, or merge to a coarser label set (nxb16 or similar).

## Files

Same as nxb16: `pairs.csv`, `pair_counts.csv`, `qc.csv`, `per_pair_structure.csv`, `per_pair.csv`,
`per_pair_qc.csv`, `summary_comparison.csv`, `summary_structure.csv`, `summary_structure_wide.csv`
(ranked by mean Dice, all_qc), `results-visual.ipynb`. The notebook shows the 30 best and 30 worst
structures in the heatmaps.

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
| 3T T1w vs T2w | P | 20 | 0.309 ± 0.037 | 0.200 | 0.382 | 36.7 | 0.213 | 0.338 |
| 3T T1w vs T2w | R | 142 | 0.195 ± 0.051 | 0.038 | 0.302 | 37.0 | 0.290 | 0.483 |
| 3T T1w vs T2w | R_qc | 43 | 0.243 ± 0.028 | 0.197 | 0.323 | 36.6 | 0.249 | 0.464 |
| 3T T1w vs T2w | all | 162 | 0.209 ± 0.062 | 0.038 | 0.312 | 37.0 | 0.284 | 0.415 |
| 3T T1w vs T2w | all_qc | 63 | 0.264 ± 0.043 | 0.197 | 0.342 | 36.6 | 0.250 | 0.354 |
| 3T T1w vs FLAIR | P | 20 | 0.295 ± 0.027 | 0.233 | 0.276 | 39.5 | 0.232 | 0.413 |
| 3T T1w vs FLAIR | R | 143 | 0.230 ± 0.057 | 0.036 | 0.377 | 38.3 | 0.319 | 0.516 |
| 3T T1w vs FLAIR | R_qc | 78 | 0.262 ± 0.033 | 0.179 | 0.390 | 38.3 | 0.309 | 0.514 |
| 3T T1w vs FLAIR | all | 163 | 0.238 ± 0.058 | 0.036 | 0.365 | 38.5 | 0.312 | 0.492 |
| 3T T1w vs FLAIR | all_qc | 98 | 0.269 ± 0.034 | 0.179 | 0.366 | 38.6 | 0.311 | 0.483 |
| 3T T2w vs FLAIR | P | 20 | 0.263 ± 0.027 | 0.200 | 0.361 | 41.3 | 0.192 | 0.364 |
| 3T T2w vs FLAIR | R | 142 | 0.267 ± 0.056 | 0.064 | 0.238 | 34.8 | 0.399 | 0.530 |
| 3T T2w vs FLAIR | R_qc | 102 | 0.288 ± 0.036 | 0.211 | 0.236 | 34.4 | 0.374 | 0.522 |
| 3T T2w vs FLAIR | all | 162 | 0.267 ± 0.053 | 0.064 | 0.253 | 35.6 | 0.399 | 0.498 |
| 3T T2w vs FLAIR | all_qc | 122 | 0.284 ± 0.035 | 0.200 | 0.257 | 35.6 | 0.356 | 0.480 |
| 7T T1w vs T2w | P | 20 | 0.280 ± 0.026 | 0.206 | 0.397 | 45.3 | 0.167 | 0.370 |
| 7T T1w vs T2w | all | 20 | 0.280 ± 0.026 | 0.206 | 0.397 | 45.3 | 0.167 | 0.370 |
| 7T T1w vs T2w | all_qc | 20 | 0.280 ± 0.026 | 0.206 | 0.397 | 45.3 | 0.167 | 0.370 |
| 7T T1w vs FLAIR | P | 20 | 0.269 ± 0.016 | 0.238 | 0.268 | 41.3 | 0.201 | 0.365 |
| 7T T1w vs FLAIR | all | 20 | 0.269 ± 0.016 | 0.238 | 0.268 | 41.3 | 0.201 | 0.365 |
| 7T T1w vs FLAIR | all_qc | 20 | 0.269 ± 0.016 | 0.238 | 0.268 | 41.3 | 0.201 | 0.365 |
| 7T T2w vs FLAIR | P | 20 | 0.274 ± 0.028 | 0.221 | 0.284 | 40.0 | 0.304 | 0.448 |
| 7T T2w vs FLAIR | R | 81 | 0.223 ± 0.064 | 0.070 | 0.439 | 37.8 | 0.322 | 0.454 |
| 7T T2w vs FLAIR | R_qc | 30 | 0.262 ± 0.046 | 0.180 | 0.431 | 37.6 | 0.298 | 0.489 |
| 7T T2w vs FLAIR | all | 101 | 0.233 ± 0.062 | 0.070 | 0.408 | 38.3 | 0.312 | 0.436 |
| 7T T2w vs FLAIR | all_qc | 50 | 0.267 ± 0.040 | 0.180 | 0.372 | 38.5 | 0.312 | 0.404 |
| T1w 3T vs 7T | P | 20 | 0.426 ± 0.034 | 0.369 | 0.250 | 31.4 | 0.400 | 0.578 |
| T1w 3T vs 7T | all | 20 | 0.426 ± 0.034 | 0.369 | 0.250 | 31.4 | 0.400 | 0.578 |
| T1w 3T vs 7T | all_qc | 20 | 0.426 ± 0.034 | 0.369 | 0.250 | 31.4 | 0.400 | 0.578 |
| T2w 3T vs 7T | P | 20 | 0.369 ± 0.026 | 0.325 | 0.243 | 35.1 | 0.306 | 0.495 |
| T2w 3T vs 7T | all | 20 | 0.369 ± 0.026 | 0.325 | 0.243 | 35.1 | 0.306 | 0.495 |
| T2w 3T vs 7T | all_qc | 20 | 0.369 ± 0.026 | 0.325 | 0.243 | 35.1 | 0.306 | 0.495 |
| FLAIR 3T vs 7T | P | 20 | 0.381 ± 0.020 | 0.338 | 0.181 | 29.7 | 0.519 | 0.614 |
| FLAIR 3T vs 7T | all | 20 | 0.381 ± 0.020 | 0.338 | 0.181 | 29.7 | 0.519 | 0.614 |
| FLAIR 3T vs 7T | all_qc | 20 | 0.381 ± 0.020 | 0.338 | 0.181 | 29.7 | 0.519 | 0.614 |


## Per structure: mean Dice per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean | vol ml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| putamen | 0.861 | 0.854 | 0.871 | 0.878 | 0.868 | 0.853 | 0.924 | 0.909 | 0.906 | 0.880 | 10.791 |
| white_matter_of_forebrain | 0.846 | 0.828 | 0.840 | 0.835 | 0.815 | 0.820 | 0.923 | 0.877 | 0.871 | 0.850 | 419.401 |
| head_of_caudate | 0.819 | 0.806 | 0.830 | 0.800 | 0.799 | 0.837 | 0.928 | 0.886 | 0.891 | 0.844 | 6.045 |
| external_segment_of_globus_pallidus | 0.770 | 0.757 | 0.792 | 0.764 | 0.766 | 0.823 | 0.872 | 0.814 | 0.893 | 0.806 | 2.620 |
| cerebral_cortex | 0.770 | 0.752 | 0.780 | 0.753 | 0.739 | 0.743 | 0.864 | 0.867 | 0.852 | 0.791 | 492.587 |
| parvocellular_division_of_va | 0.729 | 0.723 | 0.691 | 0.795 | 0.750 | 0.728 | 0.821 | 0.778 | 0.717 | 0.748 | 1.335 |
| body_of_caudate | 0.703 | 0.681 | 0.735 | 0.739 | 0.674 | 0.694 | 0.885 | 0.806 | 0.784 | 0.745 | 2.187 |
| internal_segment_of_globus_pallidus | 0.682 | 0.659 | 0.715 | 0.710 | 0.716 | 0.772 | 0.859 | 0.783 | 0.798 | 0.744 | 1.113 |
| medial_nucleus_of_pulvinar | 0.674 | 0.757 | 0.723 | 0.687 | 0.708 | 0.688 | 0.847 | 0.704 | 0.766 | 0.728 | 1.468 |
| lateral_nucleus | 0.696 | 0.688 | 0.742 | 0.676 | 0.697 | 0.698 | 0.770 | 0.781 | 0.791 | 0.726 | 0.998 |
| ventral_division_of_basomedial_nucleus | 0.663 | 0.683 | 0.671 | 0.685 | 0.694 | 0.691 | 0.779 | 0.820 | 0.835 | 0.725 | 0.485 |
| core_of_nucleus_accumbens | 0.692 | 0.712 | 0.728 | 0.657 | 0.637 | 0.718 | 0.761 | 0.814 | 0.799 | 0.724 | 0.991 |
| myelencephalon_(medulla_oblongata) | 0.742 | 0.759 | 0.769 | 0.751 | 0.653 | 0.561 | 0.851 | 0.668 | 0.753 | 0.723 | 1.596 |
| pons | 0.701 | 0.712 | 0.796 | 0.696 | 0.695 | 0.679 | 0.671 | 0.755 | 0.784 | 0.721 | 7.619 |
| basolateral_nucleus_(basal_nucleus) | 0.681 | 0.667 | 0.705 | 0.684 | 0.669 | 0.694 | 0.745 | 0.819 | 0.790 | 0.717 | 0.947 |
| midbrain_(mesencephalon) | 0.636 | 0.686 | 0.721 | 0.649 | 0.665 | 0.696 | 0.767 | 0.749 | 0.783 | 0.706 | 3.721 |
| periaqueductal_gray_substance | 0.607 | 0.676 | 0.681 | 0.598 | 0.664 | 0.652 | 0.794 | 0.766 | 0.757 | 0.688 | 0.443 |
| white_matter_of_the_cerebellum | 0.728 | 0.696 | 0.689 | 0.644 | 0.661 | 0.645 | 0.754 | 0.640 | 0.695 | 0.684 | 29.716 |
| caudal_subiculum | 0.639 | 0.620 | 0.645 | 0.663 | 0.666 | 0.608 | 0.817 | 0.750 | 0.713 | 0.680 | 0.421 |
| red_nucleus | 0.585 | 0.652 | 0.709 | 0.593 | 0.611 | 0.626 | 0.717 | 0.766 | 0.758 | 0.669 | 0.378 |
| magnocellular_(medial)_division_of_md | 0.616 | 0.670 | 0.650 | 0.608 | 0.574 | 0.609 | 0.647 | 0.719 | 0.743 | 0.648 | 0.857 |
| bed_nucleus_of_stria_terminalis | 0.573 | 0.547 | 0.608 | 0.656 | 0.553 | 0.553 | 0.799 | 0.717 | 0.649 | 0.628 | 0.229 |
| rostral_subiculum | 0.567 | 0.547 | 0.584 | 0.619 | 0.579 | 0.542 | 0.762 | 0.684 | 0.700 | 0.620 | 1.361 |
| white_matter_of_hindbrain | 0.556 | 0.578 | 0.646 | 0.578 | 0.565 | 0.571 | 0.679 | 0.649 | 0.698 | 0.613 | 5.357 |
| posterior_hypothalamic_nucleus | 0.581 | 0.544 | 0.588 | 0.595 | 0.494 | 0.555 | 0.730 | 0.689 | 0.642 | 0.602 | 0.140 |
| lateral_posterior_nucleus_of_thalamus | 0.556 | 0.544 | 0.610 | 0.587 | 0.609 | 0.545 | 0.705 | 0.590 | 0.662 | 0.601 | 0.978 |
| parvocellular_(central)_division_of_md | 0.560 | 0.630 | 0.616 | 0.546 | 0.568 | 0.567 | 0.617 | 0.618 | 0.641 | 0.596 | 1.088 |
| anterior_nucleus_of_pulvinar | 0.531 | 0.591 | 0.573 | 0.484 | 0.580 | 0.505 | 0.698 | 0.559 | 0.722 | 0.583 | 0.537 |
| dorsal_subdivision_of_vlc | 0.575 | 0.562 | 0.484 | 0.604 | 0.532 | 0.522 | 0.675 | 0.622 | 0.666 | 0.582 | 0.364 |
| lateral_nucleus_of_pulvinar | 0.533 | 0.579 | 0.560 | 0.553 | 0.547 | 0.558 | 0.719 | 0.564 | 0.618 | 0.581 | 0.565 |
| medial_septal_nucleus | 0.531 | 0.539 | 0.556 | 0.584 | 0.486 | 0.476 | 0.765 | 0.661 | 0.585 | 0.576 | 0.199 |
| magnocellular_division_of_va | 0.550 | 0.538 | 0.571 | 0.573 | 0.569 | 0.603 | 0.540 | 0.621 | 0.596 | 0.573 | 0.666 |
| caudal_division_of_ventral_posterior_lateral_nucleus | 0.573 | 0.603 | 0.568 | 0.489 | 0.519 | 0.536 | 0.693 | 0.471 | 0.632 | 0.565 | 0.832 |
| supraoptic_region_of_hth | 0.445 | 0.479 | 0.480 | 0.522 | 0.531 | 0.487 | 0.656 | 0.611 | 0.674 | 0.543 | 0.141 |
| ventral_subdivision_of_vlc | 0.503 | 0.355 | 0.375 | 0.607 | 0.597 | 0.546 | 0.677 | 0.565 | 0.649 | 0.542 | 0.323 |
| optic_tract | 0.453 | 0.479 | 0.469 | 0.520 | 0.480 | 0.430 | 0.747 | 0.634 | 0.652 | 0.541 | 0.379 |
| anteroventral_nucleus_of_thalamus | 0.479 | 0.467 | 0.469 | 0.563 | 0.440 | 0.435 | 0.703 | 0.669 | 0.637 | 0.540 | 0.237 |
| fornix | 0.526 | 0.514 | 0.505 | 0.534 | 0.430 | 0.434 | 0.743 | 0.624 | 0.527 | 0.537 | 0.416 |
| amygdalocortical_(corticoamygdaloid)_transition_area | 0.459 | 0.492 | 0.468 | 0.494 | 0.456 | 0.495 | 0.618 | 0.645 | 0.703 | 0.537 | 0.326 |
| densocelllular_(paralamellar)_division_of_md | 0.483 | 0.459 | 0.405 | 0.593 | 0.509 | 0.424 | 0.704 | 0.577 | 0.574 | 0.525 | 0.214 |
| multiform_(lateral)_division_of_md | 0.493 | 0.540 | 0.516 | 0.450 | 0.539 | 0.474 | 0.660 | 0.537 | 0.493 | 0.522 | 0.573 |
| medial_part_of_medial_mammillary_nucleus | 0.481 | 0.434 | 0.477 | 0.520 | 0.488 | 0.424 | 0.665 | 0.631 | 0.569 | 0.521 | 0.032 |
| stratum_pyramidale_of_rostral_ca1 | 0.454 | 0.446 | 0.475 | 0.403 | 0.457 | 0.417 | 0.710 | 0.532 | 0.618 | 0.501 | 0.966 |
| stratum_pyramidale_of_uncal_ca1 | 0.416 | 0.401 | 0.444 | 0.425 | 0.481 | 0.472 | 0.637 | 0.564 | 0.642 | 0.498 | 0.322 |
| central_part_of_ventromedial_hypothalamic_nucleus | 0.362 | 0.341 | 0.431 | 0.502 | 0.489 | 0.407 | 0.678 | 0.584 | 0.649 | 0.493 | 0.031 |
| medial_preoptic_nucleus | 0.379 | 0.395 | 0.413 | 0.473 | 0.445 | 0.388 | 0.675 | 0.603 | 0.636 | 0.490 | 0.022 |
| amygdaloid_complex | 0.399 | 0.437 | 0.466 | 0.416 | 0.417 | 0.451 | 0.557 | 0.610 | 0.606 | 0.484 | 0.180 |
| lateroventral_portion_of_sth | 0.371 | 0.350 | 0.497 | 0.490 | 0.415 | 0.443 | 0.425 | 0.642 | 0.683 | 0.480 | 0.181 |
| anterior_amygdaloid_area | 0.381 | 0.377 | 0.477 | 0.463 | 0.431 | 0.487 | 0.573 | 0.544 | 0.553 | 0.476 | 0.290 |
| central_nucleus_of_inferior_colliculus | 0.282 | 0.443 | 0.357 | 0.433 | 0.462 | 0.405 | 0.652 | 0.610 | 0.633 | 0.475 | 0.132 |
| substantia_nigra__compact_part | 0.446 | 0.436 | 0.568 | 0.366 | 0.363 | 0.440 | 0.426 | 0.590 | 0.630 | 0.474 | 0.342 |
| lateral_dorsal_nucleus_of_thalamus | 0.438 | 0.431 | 0.385 | 0.533 | 0.333 | 0.340 | 0.704 | 0.593 | 0.488 | 0.472 | 0.213 |
| medial_division_of_centromedian_nucleus_of_thalamus | 0.401 | 0.445 | 0.503 | 0.431 | 0.358 | 0.529 | 0.417 | 0.522 | 0.633 | 0.471 | 0.252 |
| preoptic_region_of_hth | 0.387 | 0.415 | 0.416 | 0.450 | 0.418 | 0.389 | 0.642 | 0.556 | 0.559 | 0.470 | 0.060 |
| claustrum | 0.469 | 0.413 | 0.445 | 0.466 | 0.441 | 0.307 | 0.637 | 0.488 | 0.538 | 0.467 | 1.337 |
| tuberomammillary_nucleus | 0.401 | 0.327 | 0.432 | 0.496 | 0.454 | 0.404 | 0.597 | 0.573 | 0.518 | 0.467 | 0.062 |
| rostral_division_of_vl | 0.423 | 0.338 | 0.387 | 0.450 | 0.448 | 0.551 | 0.512 | 0.432 | 0.630 | 0.463 | 0.336 |
| anterior_commissure | 0.419 | 0.383 | 0.407 | 0.498 | 0.291 | 0.374 | 0.661 | 0.649 | 0.464 | 0.461 | 0.215 |
| substantia_nigra__reticular_part | 0.405 | 0.406 | 0.525 | 0.418 | 0.412 | 0.430 | 0.328 | 0.563 | 0.643 | 0.459 | 0.392 |
| molecular_layer_of_pva | 0.465 | 0.466 | 0.455 | 0.428 | 0.435 | 0.427 | 0.503 | 0.455 | 0.469 | 0.456 | 46.755 |
| lateral_hypothalamic_area__tuberal_part | 0.370 | 0.376 | 0.435 | 0.418 | 0.385 | 0.418 | 0.557 | 0.539 | 0.583 | 0.453 | 0.111 |
| dorsal_part_of_ventromedial_hypothalamic_nucleus | 0.374 | 0.350 | 0.358 | 0.421 | 0.435 | 0.365 | 0.619 | 0.497 | 0.605 | 0.447 | 0.023 |
| dorsal_lateral_geniculate_nucleus | 0.400 | 0.407 | 0.422 | 0.373 | 0.410 | 0.346 | 0.650 | 0.399 | 0.595 | 0.444 | 0.199 |
| lateral_preoptic_area | 0.350 | 0.360 | 0.439 | 0.379 | 0.378 | 0.344 | 0.608 | 0.532 | 0.595 | 0.443 | 0.057 |
| uncal_subiculum | 0.368 | 0.334 | 0.356 | 0.411 | 0.457 | 0.378 | 0.539 | 0.543 | 0.569 | 0.439 | 0.124 |
| stratum_pyramidale_of_caudal_ca1 | 0.370 | 0.311 | 0.394 | 0.418 | 0.389 | 0.362 | 0.641 | 0.572 | 0.485 | 0.438 | 0.263 |
| pyramidal_cells_of_caudal_ca4 | 0.288 | 0.333 | 0.344 | 0.414 | 0.425 | 0.321 | 0.665 | 0.568 | 0.535 | 0.433 | 0.049 |
| substantia_innominata | 0.387 | 0.342 | 0.429 | 0.403 | 0.223 | 0.379 | 0.537 | 0.619 | 0.527 | 0.427 | 0.478 |
| medial_subdivision_of_central_nucleus | 0.348 | 0.405 | 0.342 | 0.284 | 0.355 | 0.363 | 0.601 | 0.547 | 0.597 | 0.427 | 0.049 |
| superior_cerebellar_peduncle_(brachium_conjunctivum) | 0.308 | 0.369 | 0.434 | 0.337 | 0.401 | 0.361 | 0.543 | 0.509 | 0.575 | 0.426 | 0.355 |
| pallidohypothalamic_area | 0.367 | 0.381 | 0.452 | 0.371 | 0.270 | 0.355 | 0.491 | 0.500 | 0.614 | 0.422 | 0.133 |
| granular_cell_layer_of_pva | 0.420 | 0.430 | 0.417 | 0.390 | 0.400 | 0.383 | 0.457 | 0.421 | 0.435 | 0.417 | 45.068 |
| rostral_subdivision_of_medial_nucleus | 0.267 | 0.403 | 0.289 | 0.334 | 0.333 | 0.334 | 0.610 | 0.559 | 0.612 | 0.415 | 0.053 |
| paraventricular_nucleus | 0.361 | 0.383 | 0.347 | 0.414 | 0.334 | 0.307 | 0.633 | 0.522 | 0.390 | 0.410 | 0.131 |
| lateral_olfactory_area | 0.331 | 0.323 | 0.386 | 0.421 | 0.216 | 0.354 | 0.442 | 0.638 | 0.503 | 0.402 | 0.188 |
| posterior_nucleus_of_thalamus | 0.297 | 0.424 | 0.412 | 0.367 | 0.350 | 0.370 | 0.546 | 0.348 | 0.480 | 0.399 | 0.178 |
| ventral_tegmental_area | 0.325 | 0.371 | 0.411 | 0.350 | 0.334 | 0.281 | 0.542 | 0.486 | 0.439 | 0.393 | 0.233 |
| lateral__hypothalamic_area__posterior_part | 0.340 | 0.327 | 0.388 | 0.333 | 0.287 | 0.323 | 0.424 | 0.510 | 0.508 | 0.382 | 0.079 |
| laterodorsal_portion_of_sth | 0.264 | 0.221 | 0.365 | 0.341 | 0.349 | 0.449 | 0.350 | 0.438 | 0.617 | 0.377 | 0.153 |
| lateral_part_of_medial_mammillary_nucleus | 0.340 | 0.311 | 0.341 | 0.398 | 0.337 | 0.281 | 0.532 | 0.456 | 0.395 | 0.377 | 0.019 |
| ventral_part_of_ventromedial_hypothalamic_nucleus | 0.230 | 0.227 | 0.325 | 0.370 | 0.353 | 0.281 | 0.581 | 0.478 | 0.531 | 0.375 | 0.021 |
| stratum_lacunosum-moleculare_of_rostral_ca1 | 0.292 | 0.361 | 0.399 | 0.238 | 0.290 | 0.332 | 0.511 | 0.392 | 0.554 | 0.375 | 0.685 |
| temporal_claustrum | 0.334 | 0.293 | 0.422 | 0.335 | 0.369 | 0.306 | 0.438 | 0.400 | 0.447 | 0.372 | 0.343 |
| stratum_lacunosum-moleculare_of_uncal_ca1 | 0.247 | 0.326 | 0.340 | 0.314 | 0.307 | 0.360 | 0.465 | 0.463 | 0.515 | 0.371 | 0.291 |
| medial_subdivision_of_vlc_(area_x) | 0.382 | 0.143 | 0.175 | 0.458 | 0.529 | 0.365 | 0.541 | 0.433 | 0.310 | 0.371 | 0.217 |
| reuniens_nucleus_(medioventral_nucleus)_of_thalamus | 0.370 | 0.385 | 0.338 | 0.370 | 0.233 | 0.255 | 0.557 | 0.476 | 0.336 | 0.369 | 0.044 |
| rostral_division_of_ventral_posterior_lateral_nucleus | 0.340 | 0.159 | 0.247 | 0.378 | 0.406 | 0.380 | 0.454 | 0.352 | 0.458 | 0.353 | 0.369 |
| polyform_layer_of_rostral_dentate_gyrus | 0.306 | 0.308 | 0.324 | 0.276 | 0.316 | 0.308 | 0.474 | 0.382 | 0.437 | 0.348 | 0.292 |
| periventricular_nucleus__tuberal_portion | 0.297 | 0.350 | 0.290 | 0.214 | 0.353 | 0.211 | 0.562 | 0.313 | 0.542 | 0.348 | 0.013 |
| molecular_layer_of_caudal_dentate_gyrus | 0.269 | 0.269 | 0.256 | 0.330 | 0.310 | 0.265 | 0.556 | 0.462 | 0.384 | 0.345 | 0.132 |
| periventricular_area_of_thalamus | 0.291 | 0.365 | 0.350 | 0.279 | 0.221 | 0.301 | 0.502 | 0.451 | 0.342 | 0.344 | 0.075 |
| medial_portion_of_sth | 0.264 | 0.259 | 0.354 | 0.380 | 0.272 | 0.210 | 0.436 | 0.483 | 0.438 | 0.344 | 0.061 |
| central_part_of_medial_division_of_md | 0.404 | 0.347 | 0.295 | 0.526 | 0.223 | 0.271 | 0.348 | 0.564 | 0.116 | 0.344 | 0.081 |
| reticular_nucleus_of_thalamus | 0.320 | 0.329 | 0.334 | 0.330 | 0.305 | 0.304 | 0.392 | 0.364 | 0.388 | 0.341 | 0.732 |
| basal_division_of_medial_mammillary_nucleus | 0.303 | 0.282 | 0.323 | 0.299 | 0.297 | 0.249 | 0.536 | 0.415 | 0.362 | 0.341 | 0.018 |
| pontine_nucleus | 0.262 | 0.345 | 0.354 | 0.289 | 0.268 | 0.381 | 0.380 | 0.371 | 0.392 | 0.338 | 2.064 |
| pretectal_region | 0.200 | 0.282 | 0.305 | 0.266 | 0.366 | 0.232 | 0.474 | 0.401 | 0.464 | 0.332 | 0.091 |
| paraventricular_nucleus_of_hypothalamus | 0.282 | 0.307 | 0.244 | 0.291 | 0.276 | 0.254 | 0.521 | 0.401 | 0.403 | 0.331 | 0.023 |
| juxtaparaventricular_lateral_hypothalamic_area | 0.317 | 0.359 | 0.342 | 0.279 | 0.195 | 0.212 | 0.508 | 0.367 | 0.343 | 0.325 | 0.031 |
| fasciculosus_nucleus_of_thalamus | 0.351 | 0.363 | 0.306 | 0.334 | 0.133 | 0.189 | 0.491 | 0.422 | 0.318 | 0.323 | 0.035 |
| inferior_nucleus_of_pulvinar | 0.190 | 0.292 | 0.267 | 0.293 | 0.262 | 0.308 | 0.530 | 0.295 | 0.452 | 0.321 | 0.150 |
| mammillothalamic_tract | 0.282 | 0.291 | 0.298 | 0.370 | 0.221 | 0.257 | 0.381 | 0.404 | 0.343 | 0.316 | 0.066 |
| pyramidal_cells_of_rostral_ca4 | 0.280 | 0.265 | 0.300 | 0.167 | 0.259 | 0.250 | 0.493 | 0.364 | 0.432 | 0.312 | 0.209 |
| posteroventral_putamen | 0.271 | 0.225 | 0.339 | 0.161 | 0.266 | 0.242 | 0.579 | 0.223 | 0.419 | 0.303 | 0.079 |
| parafascicular_nucleus_of_thalamus | 0.222 | 0.294 | 0.341 | 0.229 | 0.189 | 0.334 | 0.277 | 0.416 | 0.419 | 0.302 | 0.093 |
| ventral_posterior_inferior_nucleus | 0.337 | 0.301 | 0.314 | 0.215 | 0.168 | 0.369 | 0.281 | 0.241 | 0.488 | 0.302 | 0.146 |
| layer_iii_of_piriform_cortex | 0.224 | 0.227 | 0.239 | 0.276 | 0.170 | 0.282 | 0.338 | 0.481 | 0.468 | 0.301 | 0.040 |
| anterior_hypothalamic_nucleus | 0.206 | 0.253 | 0.192 | 0.268 | 0.303 | 0.186 | 0.475 | 0.323 | 0.469 | 0.297 | 0.008 |
| zona_incerta | 0.289 | 0.227 | 0.296 | 0.213 | 0.257 | 0.322 | 0.362 | 0.294 | 0.406 | 0.296 | 0.284 |
| supraoptic_nucleus | 0.178 | 0.235 | 0.198 | 0.281 | 0.238 | 0.196 | 0.492 | 0.382 | 0.459 | 0.295 | 0.032 |
| periventricular_nucleus__supraoptic_portion | 0.252 | 0.268 | 0.231 | 0.234 | 0.278 | 0.181 | 0.487 | 0.274 | 0.435 | 0.293 | 0.011 |
| amygdalostriatal_transition_area | 0.220 | 0.190 | 0.293 | 0.188 | 0.228 | 0.293 | 0.418 | 0.362 | 0.444 | 0.293 | 0.052 |
| magnocellular_division_of_reticular_nucleus | 0.248 | 0.280 | 0.236 | 0.330 | 0.219 | 0.212 | 0.420 | 0.373 | 0.301 | 0.291 | 0.036 |
| inferior_thalamic_peduncle (246) | 0.309 | 0.291 | 0.328 | 0.271 | 0.150 | 0.175 | 0.413 | 0.372 | 0.290 | 0.289 | 0.020 |
| lenticular_fasciculus | 0.242 | 0.142 | 0.245 | 0.307 | 0.253 | 0.229 | 0.333 | 0.487 | 0.315 | 0.284 | 0.051 |
| ventral_pallidus | 0.177 | 0.188 | 0.225 | 0.319 | 0.208 | 0.206 | 0.359 | 0.474 | 0.333 | 0.276 | 0.048 |
| dorsal_raphe_nucleus | 0.232 | 0.280 | 0.280 | 0.223 | 0.244 | 0.212 | 0.447 | 0.330 | 0.237 | 0.276 | 0.080 |
| molecular_layer_of_rostral_dentate_gyrus | 0.246 | 0.225 | 0.246 | 0.177 | 0.241 | 0.233 | 0.419 | 0.307 | 0.387 | 0.276 | 0.466 |
| diagonal_band | 0.193 | 0.190 | 0.249 | 0.264 | 0.093 | 0.160 | 0.468 | 0.418 | 0.434 | 0.274 | 0.022 |
| ventral_subdivision_of_coa | 0.178 | 0.236 | 0.180 | 0.179 | 0.170 | 0.200 | 0.448 | 0.434 | 0.438 | 0.274 | 0.033 |
| thalamus | 0.227 | 0.225 | 0.258 | 0.238 | 0.197 | 0.251 | 0.335 | 0.320 | 0.363 | 0.268 | 1.117 |
| alveus | 0.180 | 0.188 | 0.185 | 0.257 | 0.223 | 0.208 | 0.470 | 0.341 | 0.360 | 0.268 | 0.944 |
| amygdalohippocampal_area | 0.170 | 0.226 | 0.168 | 0.252 | 0.288 | 0.210 | 0.286 | 0.335 | 0.472 | 0.267 | 0.026 |
| mammillary_peduncle | 0.214 | 0.161 | 0.242 | 0.263 | 0.200 | 0.197 | 0.473 | 0.386 | 0.253 | 0.266 | 0.026 |
| lateral_habenular_nucleus | 0.171 | 0.254 | 0.191 | 0.314 | 0.196 | 0.205 | 0.570 | 0.326 | 0.159 | 0.265 | 0.026 |
| lateral_interpositus_(emboliform)_nucleus | 0.264 | 0.259 | 0.182 | 0.142 | 0.325 | 0.153 | 0.503 | 0.187 | 0.354 | 0.263 | 0.062 |
| stria_terminalis | 0.156 | 0.193 | 0.187 | 0.226 | 0.185 | 0.150 | 0.513 | 0.390 | 0.368 | 0.263 | 0.178 |
| stratum_lacunosum-moleculare_of_caudal_ca1 | 0.143 | 0.199 | 0.253 | 0.108 | 0.275 | 0.176 | 0.465 | 0.235 | 0.470 | 0.258 | 0.116 |
| anteromedial_nucleus_of_thalamus | 0.162 | 0.198 | 0.215 | 0.274 | 0.185 | 0.181 | 0.419 | 0.313 | 0.321 | 0.252 | 0.021 |
| stratum_pyramidale_of_uncal_ca2 | 0.106 | 0.208 | 0.098 | 0.154 | 0.277 | 0.147 | 0.518 | 0.327 | 0.412 | 0.250 | 0.066 |
| optic_chiasm | 0.202 | 0.137 | 0.247 | 0.305 | 0.141 | 0.221 | 0.430 | 0.417 | 0.147 | 0.249 | 0.052 |
| medial_interpositus_(globose)_nucleus | 0.224 | 0.270 | 0.206 | 0.145 | 0.269 | 0.131 | 0.473 | 0.207 | 0.314 | 0.249 | 0.031 |
| polyform_layer_of_caudal_dentate_gyrus | 0.170 | 0.191 | 0.174 | 0.216 | 0.214 | 0.160 | 0.443 | 0.330 | 0.318 | 0.246 | 0.053 |
| lateral_tuberal_nuclei | 0.152 | 0.086 | 0.207 | 0.281 | 0.236 | 0.185 | 0.426 | 0.360 | 0.253 | 0.243 | 0.011 |
| dorsomedial_hypothalamic_nucleus | 0.157 | 0.171 | 0.157 | 0.175 | 0.194 | 0.157 | 0.467 | 0.305 | 0.349 | 0.237 | 0.008 |
| fastigial_(medial)_nucleus | 0.295 | 0.250 | 0.217 | 0.181 | 0.179 | 0.154 | 0.466 | 0.280 | 0.104 | 0.236 | 0.013 |
| median_preoptic_nucleus | 0.169 | 0.200 | 0.190 | 0.166 | 0.201 | 0.181 | 0.430 | 0.266 | 0.314 | 0.235 | 0.005 |
| dentate_(lateral)_nucleus | 0.246 | 0.169 | 0.213 | 0.188 | 0.335 | 0.144 | 0.352 | 0.226 | 0.186 | 0.229 | 0.931 |
| stratum_lacunosum-moleculare_of_uncal_ca2 | 0.087 | 0.181 | 0.094 | 0.201 | 0.223 | 0.185 | 0.403 | 0.290 | 0.352 | 0.224 | 0.101 |
| stratum_pyramidale_of_uncal_ca3 | 0.107 | 0.182 | 0.121 | 0.105 | 0.245 | 0.111 | 0.414 | 0.234 | 0.396 | 0.213 | 0.046 |
| infundibular_stalk | 0.141 | 0.118 | 0.202 | 0.239 | 0.130 | 0.171 | 0.401 | 0.300 | 0.208 | 0.212 | 0.041 |
| stratum_pyramidale_of_caudal_ca3 | 0.124 | 0.124 | 0.164 | 0.186 | 0.166 | 0.146 | 0.410 | 0.325 | 0.255 | 0.211 | 0.022 |
| arcuate_nucleus_of_hypothalamus | 0.141 | 0.135 | 0.218 | 0.141 | 0.180 | 0.133 | 0.417 | 0.207 | 0.282 | 0.206 | 0.021 |
| inferior_cerebellar_peduncle | 0.182 | 0.162 | 0.259 | 0.195 | 0.209 | 0.105 | 0.386 | 0.204 | 0.145 | 0.205 | 0.113 |
| fimbria | 0.176 | 0.094 | 0.076 | 0.139 | 0.119 | 0.171 | 0.450 | 0.277 | 0.334 | 0.204 | 0.107 |
| limitans_nucleus | 0.072 | 0.098 | 0.224 | 0.205 | 0.187 | 0.182 | 0.358 | 0.286 | 0.195 | 0.201 | 0.048 |
| parvocellular_division_of_reticular_nucleus_(perireticular_nucleus) | 0.162 | 0.189 | 0.162 | 0.231 | 0.164 | 0.125 | 0.287 | 0.249 | 0.231 | 0.200 | 0.032 |
| lateral_division_of_centromedian_nucleus_of_thalamus | 0.159 | 0.134 | 0.191 | 0.179 | 0.120 | 0.246 | 0.186 | 0.220 | 0.334 | 0.197 | 0.081 |
| paracentral_nucleus_of_thalamus | 0.210 | 0.178 | 0.167 | 0.200 | 0.178 | 0.191 | 0.151 | 0.249 | 0.179 | 0.189 | 0.209 |
| ventral_medial_nucleus_of_thalamus | 0.186 | 0.108 | 0.220 | 0.080 | 0.076 | 0.298 | 0.168 | 0.268 | 0.299 | 0.189 | 0.084 |
| stratum_lacunosum-moleculare_of_caudal_ca2 | 0.109 | 0.122 | 0.105 | 0.135 | 0.192 | 0.106 | 0.426 | 0.198 | 0.305 | 0.189 | 0.013 |
| tail_of_caudate | 0.078 | 0.155 | 0.075 | 0.076 | 0.126 | 0.098 | 0.528 | 0.284 | 0.264 | 0.187 | 0.094 |
| amygdalohippocampal_transition_area | 0.111 | 0.171 | 0.117 | 0.103 | 0.250 | 0.093 | 0.269 | 0.157 | 0.400 | 0.186 | 0.014 |
| stria_medullaris_of_thalamus | 0.118 | 0.101 | 0.106 | 0.179 | 0.071 | 0.111 | 0.343 | 0.369 | 0.219 | 0.180 | 0.058 |
| lateral_division_of_central_lateral_nucleus | 0.170 | 0.142 | 0.156 | 0.109 | 0.185 | 0.184 | 0.260 | 0.235 | 0.164 | 0.178 | 0.141 |
| stratum_pyramidale_of_rostral_ca3 | 0.115 | 0.120 | 0.127 | 0.085 | 0.131 | 0.143 | 0.327 | 0.234 | 0.259 | 0.171 | 0.076 |
| basal_nucleus_of_meynert | 0.114 | 0.090 | 0.126 | 0.207 | 0.013 | 0.101 | 0.330 | 0.285 | 0.218 | 0.165 | 0.017 |
| lateral_subdivision_of_central_nucleus | 0.143 | 0.118 | 0.144 | 0.076 | 0.105 | 0.133 | 0.270 | 0.212 | 0.256 | 0.162 | 0.012 |
| dorsal_medial_geniculate_nucleus | 0.107 | 0.095 | 0.150 | 0.105 | 0.106 | 0.231 | 0.255 | 0.167 | 0.235 | 0.161 | 0.035 |
| polyform_layer_of_uncal_dentate_gyrus | 0.076 | 0.121 | 0.072 | 0.113 | 0.158 | 0.090 | 0.330 | 0.179 | 0.304 | 0.160 | 0.021 |
| centromedian_nucleus_of_thalamus | 0.041 | 0.144 | 0.127 | 0.144 | 0.193 | 0.139 | 0.192 | 0.207 | 0.249 | 0.160 | 0.019 |
| stratum_lacunosum-moleculare_of_rostral_ca3 | 0.066 | 0.142 | 0.081 | 0.094 | 0.156 | 0.108 | 0.350 | 0.156 | 0.246 | 0.155 | 0.059 |
| stratum_lacunosum-moleculare_of_uncal_ca3 | 0.051 | 0.135 | 0.053 | 0.078 | 0.170 | 0.090 | 0.319 | 0.175 | 0.248 | 0.147 | 0.034 |
| ventral_posterior_medial_nucleus | 0.096 | 0.060 | 0.153 | 0.124 | 0.088 | 0.190 | 0.163 | 0.138 | 0.269 | 0.142 | 0.076 |
| pulvinar_of_thalamus | 0.071 | 0.047 | 0.062 | 0.131 | 0.104 | 0.081 | 0.392 | 0.219 | 0.157 | 0.141 | 0.040 |
| stratum_pyramidale_of_caudal_ca2 | 0.098 | 0.085 | 0.083 | 0.114 | 0.089 | 0.090 | 0.347 | 0.173 | 0.138 | 0.135 | 0.008 |
| stratum_oriens_of_uncal_ca3 | 0.070 | 0.144 | 0.079 | 0.053 | 0.124 | 0.061 | 0.279 | 0.126 | 0.262 | 0.133 | 0.023 |
| parvocellular_division_of_vpm | 0.099 | 0.084 | 0.203 | 0.022 | 0.013 | 0.248 | 0.063 | 0.103 | 0.314 | 0.128 | 0.038 |
| stratum_radiatum_of_caudal_ca1 | 0.088 | 0.072 | 0.094 | 0.101 | 0.086 | 0.094 | 0.286 | 0.193 | 0.129 | 0.127 | 0.036 |
| parataenial_nucleus_of_thalamus | 0.093 | 0.031 | 0.067 | 0.147 | 0.032 | 0.057 | 0.343 | 0.235 | 0.117 | 0.125 | 0.009 |
| molecular_layer_of_uncal_dentate_gyrus | 0.071 | 0.080 | 0.065 | 0.067 | 0.129 | 0.072 | 0.238 | 0.129 | 0.246 | 0.122 | 0.033 |
| pyramidal_cells_of_uncal_ca4 | 0.078 | 0.087 | 0.051 | 0.076 | 0.127 | 0.063 | 0.219 | 0.137 | 0.247 | 0.121 | 0.008 |
| stratum_lacunosum-moleculare_of_caudal_ca3 | 0.065 | 0.081 | 0.077 | 0.039 | 0.099 | 0.036 | 0.334 | 0.132 | 0.217 | 0.120 | 0.016 |
| anterior_olfactory_nucleus | 0.071 | 0.074 | 0.108 | 0.080 | 0.038 | 0.086 | 0.201 | 0.233 | 0.185 | 0.120 | 0.043 |
| stratum_lacunosum-moleculare_of_rostral_ca2 | 0.038 | 0.082 | 0.065 | 0.034 | 0.087 | 0.066 | 0.372 | 0.103 | 0.211 | 0.118 | 0.044 |
| stratum_oriens_of_rostral_ca3 | 0.071 | 0.085 | 0.091 | 0.052 | 0.074 | 0.100 | 0.213 | 0.175 | 0.190 | 0.117 | 0.051 |
| medial_habenular_nucleus | 0.047 | 0.166 | 0.078 | 0.094 | 0.026 | 0.068 | 0.374 | 0.073 | 0.051 | 0.109 | 0.003 |
| diffuse_pulvinar_nucleus | 0.036 | 0.068 | 0.075 | 0.045 | 0.113 | 0.061 | 0.234 | 0.165 | 0.174 | 0.108 | 0.009 |
| stratum_oriens_of_uncal_ca2 | 0.027 | 0.068 | 0.021 | 0.030 | 0.118 | 0.038 | 0.300 | 0.137 | 0.226 | 0.107 | 0.014 |
| intermediodorsal__nucleus_of_thalamus | 0.103 | 0.104 | 0.076 | 0.067 | 0.044 | 0.060 | 0.158 | 0.270 | 0.079 | 0.107 | 0.008 |
| stratum_radiatum_of_rostral_ca1 | 0.105 | 0.067 | 0.071 | 0.048 | 0.095 | 0.063 | 0.254 | 0.108 | 0.144 | 0.106 | 0.141 |
| rhomboid_(central)_nucleus_of_thalamus | 0.105 | 0.086 | 0.063 | 0.086 | 0.041 | 0.046 | 0.229 | 0.187 | 0.101 | 0.105 | 0.004 |
| paralaminar_nucleus | 0.069 | 0.083 | 0.111 | 0.067 | 0.058 | 0.098 | 0.085 | 0.217 | 0.149 | 0.104 | 0.013 |
| stratum_oriens_of_caudal_ca1 | 0.055 | 0.039 | 0.087 | 0.081 | 0.044 | 0.052 | 0.197 | 0.211 | 0.098 | 0.096 | 0.035 |
| peripeduncular_nucleus | 0.049 | 0.015 | 0.120 | 0.014 | 0.013 | 0.100 | 0.134 | 0.180 | 0.174 | 0.089 | 0.009 |
| anterodorsal_nucleus_of_thalamus | 0.057 | 0.016 | 0.016 | 0.078 | 0.037 | 0.027 | 0.294 | 0.179 | 0.087 | 0.088 | 0.012 |
| thalamic_fasciculus | 0.079 | 0.057 | 0.106 | 0.040 | 0.039 | 0.069 | 0.127 | 0.126 | 0.116 | 0.084 | 0.012 |
| septum_pellucidum | 0.035 | 0.084 | 0.038 | 0.048 | 0.013 | 0.053 | 0.258 | 0.044 | 0.158 | 0.081 | 0.004 |
| olfactory_tubercle | 0.035 | 0.006 | 0.041 | 0.030 | 0.022 | 0.037 | 0.046 | 0.168 | 0.344 | 0.081 | 0.008 |
| stratum_lucidum__of_caudal_ca3 | 0.038 | 0.031 | 0.065 | 0.068 | 0.031 | 0.046 | 0.190 | 0.172 | 0.075 | 0.079 | 0.005 |
| lateral_mammillary_nucleus | 0.070 | 0.042 | 0.049 | 0.090 | 0.010 | 0.041 | 0.205 | 0.201 | 0.000 | 0.079 | 0.002 |
| stratum_oriens_of_caudal_ca3 | 0.042 | 0.037 | 0.048 | 0.050 | 0.048 | 0.038 | 0.214 | 0.133 | 0.093 | 0.078 | 0.009 |
| stratum_oriens_of_rostral_ca1 | 0.036 | 0.036 | 0.093 | 0.041 | 0.039 | 0.055 | 0.134 | 0.165 | 0.102 | 0.078 | 0.103 |
| stratum_oriens_of_uncal_ca1 | 0.025 | 0.061 | 0.032 | 0.024 | 0.070 | 0.021 | 0.166 | 0.087 | 0.180 | 0.074 | 0.017 |
| stratum_radiatum_of_caudal_ca2 | 0.069 | 0.043 | 0.060 | 0.053 | 0.038 | 0.050 | 0.171 | 0.112 | 0.065 | 0.074 | 0.004 |
| medial_corticohypothalamic_tract | 0.093 | 0.058 | 0.081 | 0.008 | 0.022 | 0.034 | 0.133 | 0.150 | 0.055 | 0.070 | 0.001 |
| lateral_olfactory_stria | 0.026 | 0.039 | 0.057 | 0.048 | 0.034 | 0.051 | 0.105 | 0.135 | 0.116 | 0.068 | 0.011 |
| stratum_pyramidale_of_rostral_ca2 | 0.015 | 0.049 | 0.045 | 0.008 | 0.037 | 0.034 | 0.233 | 0.054 | 0.113 | 0.065 | 0.021 |
| stratum_radiatum_of_uncal_ca2 | 0.020 | 0.061 | 0.014 | 0.026 | 0.058 | 0.017 | 0.174 | 0.074 | 0.136 | 0.064 | 0.013 |
| fasciculus_retroflexus_(habenuno-interpeduncular_tract) | 0.028 | 0.028 | 0.047 | 0.023 | 0.039 | 0.046 | 0.132 | 0.098 | 0.112 | 0.062 | 0.007 |
| suprachiasmatic_nucleus | 0.035 | 0.016 | 0.036 | 0.033 | 0.011 | 0.038 | 0.112 | 0.138 | 0.098 | 0.057 | 0.000 |
| stratum_lucidum__of_uncal_ca3 | 0.017 | 0.039 | 0.016 | 0.011 | 0.049 | 0.016 | 0.152 | 0.034 | 0.156 | 0.054 | 0.006 |
| central_medial_nucleus_of_thalamus | 0.044 | 0.041 | 0.056 | 0.012 | 0.062 | 0.038 | 0.052 | 0.053 | 0.085 | 0.049 | 0.011 |
| stratum_lucidum__of_rostral_ca3 | 0.027 | 0.026 | 0.032 | 0.012 | 0.028 | 0.042 | 0.102 | 0.074 | 0.095 | 0.049 | 0.015 |
| stratum_radiatum_of_uncal_ca1 | 0.039 | 0.026 | 0.030 | 0.017 | 0.044 | 0.022 | 0.084 | 0.047 | 0.126 | 0.048 | 0.024 |
| subparafascicular_nucleus_of_thalamus | 0.041 | 0.048 | 0.055 | 0.009 | 0.015 | 0.056 | 0.031 | 0.042 | 0.110 | 0.045 | 0.016 |
| supramammillary_nucleus | 0.015 | 0.018 | 0.029 | 0.022 | 0.000 | 0.035 | 0.093 | 0.059 | 0.121 | 0.044 | 0.001 |
| superficial_pulvinar_nucleus | 0.017 | 0.021 | 0.012 | 0.022 | 0.033 | 0.015 | 0.148 | 0.078 | 0.033 | 0.042 | 0.005 |
| granular_layer_of_caudal_dentate_gyrus | 0.033 | 0.012 | 0.028 | 0.028 | 0.020 | 0.023 | 0.094 | 0.099 | 0.039 | 0.042 | 0.005 |
| suprageniculate_nucleus_of_thalamus | 0.036 | 0.007 | 0.020 | 0.016 | 0.000 | 0.023 | 0.068 | 0.096 | 0.051 | 0.035 | 0.002 |
| habenular_commissure | 0.007 | 0.034 | 0.029 | 0.018 | 0.006 | 0.013 | 0.188 | 0.009 | 0.000 | 0.034 | 0.002 |
| central_dorsal_nucleus_of_thalamus | 0.020 | 0.015 | 0.013 | 0.043 | 0.015 | 0.017 | 0.081 | 0.044 | 0.017 | 0.030 | 0.004 |
| dorsal_division_of_central_lateral_nucleus | 0.018 | 0.011 | 0.007 | 0.015 | 0.000 | 0.014 | 0.127 | 0.033 | 0.024 | 0.028 | 0.001 |
| nucleus_of_the_field_of_forel | 0.000 | 0.002 | 0.017 | 0.000 | 0.007 | 0.060 | 0.000 | 0.025 | 0.128 | 0.026 | 0.006 |
| basal_ventral_medial_nucleus | 0.012 | 0.007 | 0.014 | 0.008 | 0.003 | 0.024 | 0.031 | 0.027 | 0.066 | 0.021 | 0.002 |
| inferior_olive__principal_nucleus | 0.013 | 0.015 | 0.010 | 0.016 | 0.022 | 0.002 | 0.057 | 0.002 | 0.048 | 0.021 | 0.009 |
| supraoptic_dicussation | 0.014 | 0.007 | 0.014 | 0.000 | 0.007 | 0.009 | 0.052 | 0.024 | 0.054 | 0.020 | 0.002 |
| stratum_radiatum_of_rostral_ca2 | 0.003 | 0.011 | 0.016 | 0.000 | 0.004 | 0.010 | 0.065 | 0.025 | 0.044 | 0.020 | 0.006 |
| stratum_oriens_of_rostral_ca2 | 0.004 | 0.014 | 0.012 | 0.000 | 0.008 | 0.005 | 0.064 | 0.007 | 0.023 | 0.015 | 0.003 |
| facial_nucleus | 0.000 | 0.000 | 0.016 | 0.014 | 0.009 | 0.004 | 0.084 | 0.001 | 0.006 | 0.015 | 0.003 |
| magnocellular_(medial)_nucleus | 0.002 | 0.005 | 0.016 | 0.003 | 0.011 | 0.013 | 0.031 | 0.007 | 0.045 | 0.015 | 0.002 |
| stratum_oriens_of_caudal_ca2 | 0.011 | 0.021 | 0.011 | 0.012 | 0.004 | 0.000 | 0.028 | 0.035 | 0.005 | 0.014 | 0.001 |
| parasubthalamic_nucleus | 0.000 | 0.005 | 0.001 | 0.000 | 0.038 | 0.016 | 0.016 | 0.000 | 0.041 | 0.013 | 0.002 |
| granular_layer_of_rostral_dentate_gyrus | 0.008 | 0.007 | 0.010 | 0.008 | 0.005 | 0.009 | 0.020 | 0.015 | 0.028 | 0.012 | 0.009 |
| pineal_body | 0.000 | 0.005 | 0.000 | 0.000 | 0.000 | 0.000 | 0.093 | 0.000 | 0.000 | 0.011 | 0.000 |
| central_gray_of_medulla_oblongata | 0.012 | 0.004 | 0.004 | 0.004 | 0.002 | 0.000 | 0.049 | 0.005 | 0.008 | 0.010 | 0.002 |
| granular_layer_of_uncal_dentate_gyrus | 0.001 | 0.002 | 0.002 | 0.000 | 0.007 | 0.006 | 0.009 | 0.003 | 0.000 | 0.003 | 0.001 |
| optic_nerve | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 |
| interstitial_nucleus_of_cajal | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| solitary_tract | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |


## Per structure: volume ICC(A,1) per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| putamen | 0.806 | 0.888 | 0.889 | 0.875 | 0.757 | 0.771 | 0.949 | 0.929 | 0.754 | 0.846 |
| white_matter_of_forebrain | 0.878 | 0.958 | 0.891 | 0.756 | 0.914 | 0.563 | 0.883 | 0.912 | 0.953 | 0.857 |
| head_of_caudate | 0.558 | 0.618 | 0.878 | 0.451 | 0.537 | 0.912 | 0.955 | 0.747 | 0.893 | 0.728 |
| external_segment_of_globus_pallidus | 0.489 | 0.417 | 0.649 | 0.145 | 0.195 | 0.755 | 0.871 | 0.264 | 0.886 | 0.519 |
| cerebral_cortex | 0.829 | 0.655 | 0.890 | 0.822 | 0.877 | 0.947 | 0.962 | 0.943 | 0.968 | 0.877 |
| parvocellular_division_of_va | 0.414 | 0.389 | 0.313 | 0.619 | 0.667 | 0.235 | 0.578 | 0.331 | 0.315 | 0.429 |
| body_of_caudate | 0.277 | 0.217 | 0.734 | 0.463 | 0.360 | 0.633 | 0.789 | 0.387 | 0.353 | 0.468 |
| internal_segment_of_globus_pallidus | 0.580 | 0.483 | 0.507 | 0.248 | 0.504 | 0.488 | 0.815 | 0.213 | 0.741 | 0.509 |
| medial_nucleus_of_pulvinar | 0.357 | 0.732 | 0.715 | 0.121 | 0.241 | 0.653 | 0.812 | 0.175 | 0.528 | 0.482 |
| lateral_nucleus | 0.848 | 0.682 | 0.673 | 0.317 | 0.635 | 0.546 | 0.615 | 0.649 | 0.793 | 0.640 |
| ventral_division_of_basomedial_nucleus | 0.810 | 0.813 | 0.872 | 0.814 | 0.766 | 0.763 | 0.821 | 0.881 | 0.894 | 0.826 |
| core_of_nucleus_accumbens | 0.578 | 0.634 | 0.623 | 0.158 | 0.086 | 0.655 | 0.353 | 0.759 | 0.671 | 0.502 |
| myelencephalon_(medulla_oblongata) | 0.373 | 0.523 | 0.593 | 0.324 | 0.222 | 0.501 | 0.688 | 0.539 | 0.291 | 0.450 |
| pons | 0.182 | 0.212 | 0.759 | 0.250 | 0.244 | 0.643 | 0.454 | 0.316 | 0.765 | 0.425 |
| basolateral_nucleus_(basal_nucleus) | 0.636 | 0.928 | 0.652 | 0.622 | 0.422 | 0.579 | 0.545 | 0.828 | 0.824 | 0.671 |
| midbrain_(mesencephalon) | 0.208 | 0.247 | 0.579 | 0.202 | 0.207 | 0.574 | 0.320 | 0.719 | 0.485 | 0.394 |
| periaqueductal_gray_substance | 0.339 | 0.429 | 0.607 | 0.113 | 0.564 | 0.267 | 0.388 | 0.436 | 0.644 | 0.421 |
| white_matter_of_the_cerebellum | 0.802 | 0.607 | 0.265 | 0.766 | 0.494 | 0.825 | 0.508 | 0.784 | 0.643 | 0.633 |
| caudal_subiculum | 0.524 | 0.702 | 0.424 | 0.541 | 0.413 | 0.337 | 0.912 | 0.567 | 0.380 | 0.533 |
| red_nucleus | 0.052 | 0.144 | 0.496 | -0.100 | 0.019 | 0.513 | 0.198 | 0.385 | 0.546 | 0.250 |
| magnocellular_(medial)_division_of_md | 0.474 | 0.834 | 0.657 | 0.166 | 0.146 | 0.673 | 0.130 | 0.651 | 0.613 | 0.483 |
| bed_nucleus_of_stria_terminalis | 0.597 | 0.416 | 0.664 | 0.862 | 0.519 | 0.675 | 0.542 | 0.854 | 0.615 | 0.638 |
| rostral_subiculum | 0.650 | 0.816 | 0.728 | 0.886 | 0.607 | 0.686 | 0.939 | 0.533 | 0.811 | 0.739 |
| white_matter_of_hindbrain | 0.717 | 0.772 | 0.819 | 0.655 | 0.675 | 0.613 | 0.875 | 0.676 | 0.730 | 0.726 |
| posterior_hypothalamic_nucleus | 0.746 | 0.638 | 0.776 | 0.206 | 0.141 | 0.622 | 0.258 | 0.430 | 0.664 | 0.498 |
| lateral_posterior_nucleus_of_thalamus | 0.076 | 0.045 | 0.416 | 0.211 | 0.155 | 0.215 | 0.135 | 0.347 | 0.383 | 0.220 |
| parvocellular_(central)_division_of_md | 0.175 | 0.595 | 0.278 | 0.591 | 0.453 | 0.457 | 0.144 | 0.628 | 0.201 | 0.391 |
| anterior_nucleus_of_pulvinar | 0.561 | 0.151 | 0.213 | 0.163 | 0.162 | 0.070 | 0.643 | 0.138 | 0.194 | 0.255 |
| dorsal_subdivision_of_vlc | 0.360 | 0.584 | 0.401 | 0.665 | 0.357 | 0.333 | 0.625 | -0.139 | 0.490 | 0.408 |
| lateral_nucleus_of_pulvinar | 0.203 | 0.603 | 0.495 | 0.022 | 0.193 | 0.550 | 0.474 | 0.154 | 0.283 | 0.331 |
| medial_septal_nucleus | 0.567 | 0.383 | 0.558 | 0.776 | 0.396 | 0.586 | 0.638 | 0.652 | 0.401 | 0.551 |
| magnocellular_division_of_va | 0.358 | 0.503 | 0.534 | 0.675 | 0.635 | 0.580 | 0.274 | 0.571 | 0.400 | 0.503 |
| caudal_division_of_ventral_posterior_lateral_nucleus | 0.418 | 0.199 | 0.460 | -0.213 | -0.372 | 0.260 | 0.125 | 0.196 | 0.265 | 0.149 |
| supraoptic_region_of_hth | 0.397 | 0.606 | 0.266 | 0.335 | 0.600 | 0.467 | 0.749 | 0.758 | 0.431 | 0.512 |
| ventral_subdivision_of_vlc | 0.152 | 0.093 | 0.500 | 0.214 | 0.303 | 0.335 | 0.332 | -0.006 | 0.309 | 0.248 |
| optic_tract | 0.099 | 0.208 | 0.382 | 0.057 | 0.335 | 0.117 | 0.650 | 0.184 | 0.594 | 0.292 |
| anteroventral_nucleus_of_thalamus | 0.532 | 0.828 | 0.500 | 0.509 | 0.673 | 0.195 | 0.785 | 0.822 | 0.655 | 0.611 |
| fornix | 0.663 | 0.867 | 0.619 | 0.638 | 0.428 | 0.604 | 0.826 | 0.752 | 0.796 | 0.688 |
| amygdalocortical_(corticoamygdaloid)_transition_area | 0.906 | 0.916 | 0.803 | 0.438 | 0.631 | 0.750 | 0.643 | 0.692 | 0.857 | 0.737 |
| densocelllular_(paralamellar)_division_of_md | 0.532 | 0.804 | 0.530 | 0.093 | 0.350 | 0.490 | 0.745 | 0.098 | 0.373 | 0.446 |
| multiform_(lateral)_division_of_md | 0.215 | 0.227 | 0.168 | 0.189 | 0.261 | 0.288 | 0.539 | 0.478 | 0.026 | 0.266 |
| medial_part_of_medial_mammillary_nucleus | 0.552 | 0.355 | 0.393 | 0.272 | 0.541 | 0.413 | 0.703 | 0.433 | 0.599 | 0.473 |
| stratum_pyramidale_of_rostral_ca1 | 0.465 | 0.682 | 0.638 | 0.252 | 0.400 | 0.650 | 0.688 | 0.609 | 0.699 | 0.565 |
| stratum_pyramidale_of_uncal_ca1 | 0.267 | 0.787 | 0.243 | 0.378 | 0.389 | 0.509 | 0.734 | 0.180 | 0.666 | 0.462 |
| central_part_of_ventromedial_hypothalamic_nucleus | 0.571 | 0.636 | 0.580 | 0.536 | 0.184 | 0.007 | 0.817 | 0.418 | 0.581 | 0.481 |
| medial_preoptic_nucleus | 0.335 | 0.494 | 0.507 | 0.386 | 0.429 | 0.480 | 0.527 | 0.671 | 0.779 | 0.512 |
| amygdaloid_complex | 0.246 | 0.377 | 0.586 | 0.265 | 0.483 | 0.364 | 0.742 | 0.441 | 0.558 | 0.451 |
| lateroventral_portion_of_sth | -0.068 | 0.027 | 0.589 | 0.230 | 0.460 | 0.472 | 0.251 | 0.248 | 0.705 | 0.324 |
| anterior_amygdaloid_area | 0.488 | 0.293 | 0.485 | 0.282 | 0.455 | 0.476 | 0.297 | 0.152 | 0.618 | 0.394 |
| central_nucleus_of_inferior_colliculus | 0.036 | 0.344 | 0.187 | 0.080 | 0.138 | 0.490 | 0.245 | 0.904 | 0.844 | 0.363 |
| substantia_nigra__compact_part | 0.271 | 0.344 | 0.657 | 0.203 | 0.400 | 0.188 | 0.239 | 0.474 | 0.521 | 0.366 |
| lateral_dorsal_nucleus_of_thalamus | 0.559 | 0.489 | 0.354 | 0.477 | 0.186 | 0.194 | 0.559 | 0.432 | 0.590 | 0.427 |
| medial_division_of_centromedian_nucleus_of_thalamus | 0.061 | 0.123 | 0.292 | -0.002 | 0.118 | 0.344 | -0.027 | -0.025 | 0.434 | 0.146 |
| preoptic_region_of_hth | 0.616 | 0.552 | 0.507 | 0.457 | 0.286 | 0.453 | 0.565 | 0.361 | 0.562 | 0.484 |
| claustrum | 0.616 | 0.268 | 0.564 | 0.424 | 0.145 | 0.223 | 0.650 | 0.474 | 0.650 | 0.446 |
| tuberomammillary_nucleus | 0.571 | 0.413 | 0.572 | 0.496 | 0.357 | 0.484 | 0.421 | 0.366 | 0.501 | 0.464 |
| rostral_division_of_vl | 0.125 | 0.082 | 0.561 | 0.396 | 0.157 | 0.471 | 0.278 | 0.441 | 0.394 | 0.323 |
| anterior_commissure | 0.215 | 0.107 | 0.436 | 0.153 | 0.011 | 0.157 | 0.399 | 0.732 | 0.364 | 0.286 |
| substantia_nigra__reticular_part | 0.182 | 0.473 | 0.681 | 0.550 | 0.707 | 0.315 | 0.400 | 0.565 | 0.740 | 0.513 |
| molecular_layer_of_pva | 0.873 | 0.783 | 0.857 | 0.570 | 0.828 | 0.880 | 0.631 | 0.649 | 0.863 | 0.770 |
| lateral_hypothalamic_area__tuberal_part | 0.448 | 0.408 | 0.549 | 0.310 | 0.207 | 0.595 | 0.627 | 0.668 | 0.532 | 0.483 |
| dorsal_part_of_ventromedial_hypothalamic_nucleus | 0.537 | 0.560 | 0.577 | 0.321 | 0.300 | 0.141 | 0.682 | 0.308 | 0.658 | 0.454 |
| dorsal_lateral_geniculate_nucleus | -0.012 | 0.563 | 0.094 | -0.104 | -0.015 | 0.297 | 0.093 | -0.241 | 0.294 | 0.108 |
| lateral_preoptic_area | 0.081 | 0.214 | 0.466 | 0.060 | 0.164 | 0.386 | 0.365 | 0.237 | 0.232 | 0.245 |
| uncal_subiculum | 0.240 | 0.727 | 0.185 | 0.138 | 0.663 | 0.417 | 0.554 | 0.111 | 0.550 | 0.398 |
| stratum_pyramidale_of_caudal_ca1 | 0.557 | 0.779 | 0.527 | 0.725 | 0.380 | 0.630 | 0.811 | 0.770 | 0.591 | 0.641 |
| pyramidal_cells_of_caudal_ca4 | 0.606 | 0.715 | 0.678 | 0.541 | 0.414 | 0.741 | 0.852 | 0.840 | 0.775 | 0.685 |
| substantia_innominata | 0.098 | 0.153 | 0.404 | 0.014 | 0.000 | 0.146 | 0.064 | 0.326 | 0.102 | 0.145 |
| medial_subdivision_of_central_nucleus | 0.367 | 0.519 | 0.375 | 0.384 | 0.442 | 0.547 | 0.285 | 0.159 | 0.537 | 0.402 |
| superior_cerebellar_peduncle_(brachium_conjunctivum) | 0.345 | 0.465 | 0.550 | 0.285 | 0.224 | 0.159 | 0.166 | 0.169 | 0.519 | 0.320 |
| pallidohypothalamic_area | 0.328 | -0.021 | 0.455 | 0.166 | 0.269 | 0.237 | 0.199 | -0.034 | 0.275 | 0.208 |
| granular_cell_layer_of_pva | 0.893 | 0.727 | 0.773 | 0.761 | 0.790 | 0.852 | 0.720 | 0.534 | 0.798 | 0.761 |
| rostral_subdivision_of_medial_nucleus | 0.273 | 0.692 | 0.373 | 0.445 | 0.474 | 0.318 | 0.680 | 0.656 | 0.664 | 0.508 |
| paraventricular_nucleus | 0.691 | 0.600 | 0.649 | 0.284 | 0.161 | 0.586 | 0.670 | 0.642 | 0.679 | 0.551 |
| lateral_olfactory_area | 0.423 | 0.502 | 0.469 | 0.217 | 0.057 | 0.189 | 0.580 | 0.290 | 0.349 | 0.342 |
| posterior_nucleus_of_thalamus | 0.085 | 0.388 | 0.407 | 0.085 | 0.165 | 0.654 | 0.304 | 0.184 | 0.556 | 0.314 |
| ventral_tegmental_area | 0.081 | 0.282 | 0.496 | 0.398 | 0.139 | 0.538 | 0.018 | 0.285 | 0.285 | 0.280 |
| lateral__hypothalamic_area__posterior_part | 0.365 | 0.051 | 0.291 | 0.053 | 0.049 | 0.269 | 0.074 | 0.566 | 0.516 | 0.248 |
| laterodorsal_portion_of_sth | -0.155 | 0.046 | 0.477 | 0.133 | 0.169 | 0.610 | 0.260 | 0.108 | 0.563 | 0.246 |
| lateral_part_of_medial_mammillary_nucleus | 0.577 | 0.394 | 0.441 | 0.383 | 0.446 | 0.462 | 0.668 | 0.672 | 0.617 | 0.518 |
| ventral_part_of_ventromedial_hypothalamic_nucleus | 0.349 | 0.356 | 0.361 | 0.358 | 0.267 | 0.125 | 0.755 | 0.465 | 0.698 | 0.415 |
| stratum_lacunosum-moleculare_of_rostral_ca1 | 0.193 | 0.160 | 0.329 | 0.052 | 0.114 | 0.371 | 0.221 | 0.061 | 0.383 | 0.209 |
| temporal_claustrum | 0.389 | 0.305 | 0.576 | 0.116 | 0.136 | 0.349 | 0.150 | 0.071 | 0.311 | 0.267 |
| stratum_lacunosum-moleculare_of_uncal_ca1 | 0.470 | 0.191 | 0.300 | 0.041 | 0.086 | 0.166 | 0.502 | 0.128 | 0.149 | 0.226 |
| medial_subdivision_of_vlc_(area_x) | 0.390 | 0.152 | 0.318 | 0.144 | 0.309 | 0.428 | 0.380 | 0.005 | 0.236 | 0.262 |
| reuniens_nucleus_(medioventral_nucleus)_of_thalamus | 0.209 | 0.395 | 0.501 | 0.336 | 0.255 | 0.706 | 0.493 | 0.690 | 0.726 | 0.479 |
| rostral_division_of_ventral_posterior_lateral_nucleus | 0.497 | 0.333 | 0.633 | 0.008 | -0.187 | 0.406 | 0.255 | 0.292 | 0.335 | 0.286 |
| polyform_layer_of_rostral_dentate_gyrus | 0.432 | 0.720 | 0.417 | 0.423 | 0.221 | 0.535 | 0.839 | 0.709 | 0.519 | 0.535 |
| periventricular_nucleus__tuberal_portion | 0.210 | 0.311 | -0.060 | -0.027 | 0.196 | 0.073 | 0.139 | 0.230 | 0.331 | 0.156 |
| molecular_layer_of_caudal_dentate_gyrus | 0.425 | 0.200 | 0.524 | 0.552 | 0.083 | 0.481 | 0.671 | 0.699 | 0.588 | 0.469 |
| periventricular_area_of_thalamus | 0.445 | 0.580 | 0.268 | 0.456 | 0.229 | 0.348 | 0.256 | 0.549 | 0.159 | 0.366 |
| medial_portion_of_sth | -0.077 | -0.003 | 0.502 | 0.207 | 0.443 | 0.383 | 0.170 | 0.297 | 0.616 | 0.282 |
| central_part_of_medial_division_of_md | 0.124 | 0.261 | 0.117 | 0.432 | 0.041 | 0.114 | 0.106 | 0.628 | 0.449 | 0.253 |
| reticular_nucleus_of_thalamus | 0.266 | 0.281 | 0.403 | 0.183 | 0.220 | 0.103 | 0.271 | 0.061 | 0.525 | 0.257 |
| basal_division_of_medial_mammillary_nucleus | 0.634 | 0.470 | 0.368 | 0.063 | 0.494 | 0.107 | 0.557 | 0.233 | 0.778 | 0.412 |
| pontine_nucleus | 0.272 | 0.075 | 0.539 | 0.284 | 0.465 | 0.366 | 0.172 | 0.304 | 0.561 | 0.338 |
| pretectal_region | 0.082 | -0.009 | 0.159 | -0.039 | 0.208 | -0.074 | -0.019 | -0.024 | 0.049 | 0.037 |
| paraventricular_nucleus_of_hypothalamus | 0.144 | 0.115 | 0.152 | 0.052 | 0.184 | 0.083 | 0.151 | 0.178 | 0.541 | 0.178 |
| juxtaparaventricular_lateral_hypothalamic_area | 0.192 | 0.162 | 0.163 | -0.006 | -0.011 | 0.175 | 0.673 | 0.460 | 0.315 | 0.236 |
| fasciculosus_nucleus_of_thalamus | 0.400 | 0.397 | 0.679 | -0.013 | -0.030 | 0.614 | 0.604 | 0.182 | 0.377 | 0.357 |
| inferior_nucleus_of_pulvinar | 0.035 | 0.253 | 0.310 | -0.010 | 0.014 | 0.542 | 0.534 | 0.407 | 0.404 | 0.277 |
| mammillothalamic_tract | 0.517 | 0.438 | 0.408 | 0.398 | 0.401 | 0.402 | 0.503 | 0.424 | 0.739 | 0.470 |
| pyramidal_cells_of_rostral_ca4 | 0.270 | 0.492 | 0.402 | 0.225 | -0.136 | 0.414 | 0.776 | 0.276 | 0.526 | 0.360 |
| posteroventral_putamen | 0.265 | 0.194 | 0.492 | -0.462 | 0.034 | 0.602 | 0.247 | 0.282 | 0.273 | 0.214 |
| parafascicular_nucleus_of_thalamus | 0.326 | 0.452 | 0.295 | 0.170 | 0.267 | 0.300 | 0.155 | 0.356 | 0.622 | 0.327 |
| ventral_posterior_inferior_nucleus | 0.002 | 0.373 | 0.393 | 0.075 | 0.143 | 0.524 | 0.278 | 0.101 | 0.374 | 0.251 |
| layer_iii_of_piriform_cortex | 0.204 | 0.357 | 0.442 | 0.153 | 0.431 | 0.556 | 0.525 | 0.721 | 0.553 | 0.438 |
| anterior_hypothalamic_nucleus | 0.454 | 0.556 | 0.395 | 0.097 | 0.244 | 0.150 | 0.324 | 0.602 | 0.188 | 0.334 |
| zona_incerta | 0.190 | 0.279 | -0.063 | 0.073 | 0.100 | 0.328 | 0.248 | 0.064 | 0.743 | 0.218 |
| supraoptic_nucleus | 0.228 | 0.154 | 0.186 | 0.406 | 0.069 | 0.132 | 0.141 | 0.473 | 0.548 | 0.260 |
| periventricular_nucleus__supraoptic_portion | 0.184 | 0.113 | -0.181 | 0.183 | -0.005 | 0.198 | 0.425 | 0.129 | 0.333 | 0.153 |
| amygdalostriatal_transition_area | -0.187 | -0.024 | 0.343 | -0.007 | -0.006 | 0.603 | 0.170 | 0.101 | 0.433 | 0.159 |
| magnocellular_division_of_reticular_nucleus | 0.427 | 0.519 | 0.506 | 0.346 | 0.196 | 0.446 | 0.584 | 0.403 | 0.672 | 0.455 |
| inferior_thalamic_peduncle (246) | 0.285 | 0.020 | 0.591 | 0.259 | 0.351 | 0.213 | 0.529 | 0.478 | 0.582 | 0.368 |
| lenticular_fasciculus | -0.219 | 0.146 | 0.242 | 0.032 | 0.031 | 0.190 | 0.019 | 0.050 | 0.235 | 0.081 |
| ventral_pallidus | -0.269 | -0.031 | 0.428 | 0.163 | 0.157 | 0.550 | 0.038 | 0.139 | 0.450 | 0.180 |
| dorsal_raphe_nucleus | 0.105 | 0.338 | 0.392 | 0.031 | 0.049 | 0.444 | 0.188 | 0.504 | 0.676 | 0.303 |
| molecular_layer_of_rostral_dentate_gyrus | 0.331 | 0.797 | 0.250 | 0.422 | 0.268 | 0.388 | 0.850 | 0.406 | 0.612 | 0.481 |
| diagonal_band | 0.310 | 0.452 | 0.385 | 0.185 | 0.284 | 0.227 | 0.401 | 0.524 | 0.419 | 0.354 |
| ventral_subdivision_of_coa | 0.486 | 0.521 | 0.519 | 0.291 | 0.193 | 0.359 | 0.350 | 0.304 | 0.755 | 0.420 |
| thalamus | 0.547 | 0.709 | 0.397 | 0.341 | 0.399 | 0.476 | 0.428 | 0.239 | 0.879 | 0.491 |
| alveus | 0.544 | 0.436 | 0.603 | 0.202 | 0.618 | 0.367 | 0.537 | 0.402 | 0.739 | 0.494 |
| amygdalohippocampal_area | 0.547 | 0.672 | 0.720 | 0.102 | 0.096 | 0.263 | 0.458 | 0.199 | 0.562 | 0.402 |
| mammillary_peduncle | 0.470 | 0.423 | 0.315 | 0.070 | 0.230 | 0.110 | 0.477 | 0.266 | 0.647 | 0.334 |
| lateral_habenular_nucleus | 0.133 | 0.174 | 0.123 | 0.061 | 0.167 | 0.221 | 0.153 | 0.405 | 0.572 | 0.223 |
| lateral_interpositus_(emboliform)_nucleus | 0.087 | 0.080 | 0.332 | -0.136 | 0.006 | 0.432 | 0.007 | 0.307 | 0.100 | 0.135 |
| stria_terminalis | 0.130 | 0.053 | 0.574 | 0.346 | 0.238 | 0.391 | 0.474 | 0.480 | 0.799 | 0.387 |
| stratum_lacunosum-moleculare_of_caudal_ca1 | -0.144 | 0.027 | 0.088 | -0.120 | -0.220 | 0.037 | 0.304 | 0.352 | 0.350 | 0.075 |
| anteromedial_nucleus_of_thalamus | 0.345 | 0.410 | 0.267 | 0.440 | 0.270 | 0.287 | 0.690 | 0.510 | 0.719 | 0.437 |
| stratum_pyramidale_of_uncal_ca2 | 0.656 | 0.568 | 0.551 | 0.095 | 0.381 | 0.007 | 0.673 | 0.015 | 0.787 | 0.415 |
| optic_chiasm | 0.148 | 0.259 | 0.188 | 0.428 | 0.446 | 0.403 | 0.666 | 0.299 | 0.244 | 0.342 |
| medial_interpositus_(globose)_nucleus | -0.011 | 0.039 | 0.196 | 0.016 | -0.096 | 0.331 | 0.001 | 0.304 | 0.211 | 0.110 |
| polyform_layer_of_caudal_dentate_gyrus | 0.473 | 0.417 | 0.664 | 0.412 | 0.195 | 0.475 | 0.774 | 0.668 | 0.683 | 0.529 |
| lateral_tuberal_nuclei | 0.236 | 0.201 | 0.289 | 0.276 | -0.623 | 0.144 | 0.642 | 0.222 | 0.069 | 0.162 |
| dorsomedial_hypothalamic_nucleus | 0.261 | 0.456 | 0.331 | 0.303 | 0.435 | 0.197 | 0.709 | 0.484 | 0.719 | 0.433 |
| fastigial_(medial)_nucleus | 0.149 | 0.036 | 0.165 | 0.168 | -0.254 | 0.510 | 0.473 | 0.078 | 0.094 | 0.158 |
| median_preoptic_nucleus | 0.256 | 0.301 | 0.056 | 0.075 | 0.240 | 0.010 | 0.513 | 0.519 | 0.701 | 0.297 |
| dentate_(lateral)_nucleus | -0.005 | 0.059 | 0.237 | -0.124 | 0.301 | 0.100 | 0.090 | 0.093 | 0.027 | 0.086 |
| stratum_lacunosum-moleculare_of_uncal_ca2 | 0.216 | 0.173 | 0.102 | 0.083 | 0.330 | 0.168 | 0.289 | 0.271 | 0.619 | 0.250 |
| stratum_pyramidale_of_uncal_ca3 | 0.468 | 0.755 | 0.348 | 0.165 | 0.494 | 0.036 | 0.730 | 0.258 | 0.815 | 0.452 |
| infundibular_stalk | 0.041 | -0.057 | 0.264 | 0.180 | -0.015 | 0.010 | 0.100 | 0.486 | 0.340 | 0.150 |
| stratum_pyramidale_of_caudal_ca3 | 0.342 | 0.064 | 0.620 | 0.700 | 0.273 | 0.722 | 0.910 | 0.852 | 0.713 | 0.577 |
| arcuate_nucleus_of_hypothalamus | 0.254 | 0.413 | 0.336 | 0.249 | 0.294 | 0.425 | 0.670 | 0.229 | 0.625 | 0.388 |
| inferior_cerebellar_peduncle | 0.336 | 0.324 | 0.163 | -0.033 | 0.193 | 0.156 | 0.173 | 0.258 | 0.419 | 0.221 |
| fimbria | 0.339 | 0.193 | 0.070 | 0.008 | 0.060 | 0.494 | 0.767 | 0.159 | 0.563 | 0.295 |
| limitans_nucleus | -0.040 | 0.000 | 0.541 | 0.215 | 0.121 | 0.315 | 0.404 | 0.221 | 0.248 | 0.225 |
| parvocellular_division_of_reticular_nucleus_(perireticular_nucleus) | 0.219 | 0.088 | 0.165 | 0.227 | 0.178 | -0.117 | 0.346 | 0.574 | 0.393 | 0.230 |
| lateral_division_of_centromedian_nucleus_of_thalamus | 0.010 | 0.142 | 0.201 | 0.019 | 0.024 | 0.237 | 0.055 | 0.065 | 0.212 | 0.107 |
| paracentral_nucleus_of_thalamus | 0.652 | 0.403 | 0.354 | 0.309 | 0.227 | 0.562 | 0.350 | 0.457 | 0.482 | 0.422 |
| ventral_medial_nucleus_of_thalamus | 0.111 | 0.111 | 0.338 | 0.039 | 0.134 | 0.211 | 0.381 | 0.503 | 0.495 | 0.258 |
| stratum_lacunosum-moleculare_of_caudal_ca2 | 0.205 | 0.442 | 0.184 | 0.118 | 0.714 | 0.181 | 0.670 | 0.195 | 0.792 | 0.389 |
| tail_of_caudate | -0.009 | -0.210 | 0.362 | -0.144 | -0.011 | 0.113 | 0.150 | 0.276 | 0.615 | 0.127 |
| amygdalohippocampal_transition_area | 0.358 | 0.650 | 0.558 | -0.017 | 0.253 | 0.080 | 0.471 | 0.037 | 0.446 | 0.315 |
| stria_medullaris_of_thalamus | 0.212 | 0.062 | 0.123 | 0.165 | 0.071 | 0.163 | 0.600 | 0.676 | 0.634 | 0.301 |
| lateral_division_of_central_lateral_nucleus | 0.039 | 0.113 | 0.077 | 0.089 | 0.291 | 0.110 | 0.206 | 0.240 | 0.341 | 0.167 |
| stratum_pyramidale_of_rostral_ca3 | 0.343 | 0.451 | 0.331 | 0.332 | 0.137 | 0.237 | 0.815 | 0.140 | 0.667 | 0.384 |
| basal_nucleus_of_meynert | 0.243 | 0.211 | 0.503 | 0.138 | 0.200 | 0.109 | 0.278 | 0.216 | 0.076 | 0.219 |
| lateral_subdivision_of_central_nucleus | -0.052 | 0.169 | 0.379 | 0.164 | 0.287 | 0.543 | 0.134 | 0.007 | 0.294 | 0.214 |
| dorsal_medial_geniculate_nucleus | 0.046 | -0.004 | 0.230 | 0.002 | 0.061 | 0.054 | 0.053 | 0.057 | 0.153 | 0.073 |
| polyform_layer_of_uncal_dentate_gyrus | 0.382 | 0.615 | 0.345 | 0.139 | 0.278 | 0.128 | 0.583 | 0.042 | 0.740 | 0.361 |
| centromedian_nucleus_of_thalamus | -0.045 | 0.120 | 0.455 | 0.110 | 0.184 | 0.089 | -0.027 | 0.017 | 0.522 | 0.158 |
| stratum_lacunosum-moleculare_of_rostral_ca3 | 0.216 | 0.470 | 0.203 | 0.001 | 0.434 | 0.418 | 0.475 | 0.373 | 0.469 | 0.340 |
| stratum_lacunosum-moleculare_of_uncal_ca3 | 0.154 | 0.304 | 0.109 | -0.009 | 0.589 | 0.220 | 0.437 | 0.294 | 0.524 | 0.291 |
| ventral_posterior_medial_nucleus | 0.139 | -0.078 | 0.175 | 0.286 | 0.301 | 0.346 | 0.043 | 0.607 | 0.607 | 0.269 |
| pulvinar_of_thalamus | 0.087 | 0.077 | 0.076 | 0.008 | 0.033 | -0.188 | 0.501 | 0.120 | -0.142 | 0.064 |
| stratum_pyramidale_of_caudal_ca2 | 0.404 | 0.480 | 0.376 | 0.668 | 0.616 | 0.536 | 0.926 | 0.717 | 0.557 | 0.587 |
| stratum_oriens_of_uncal_ca3 | 0.127 | 0.616 | 0.123 | 0.120 | 0.469 | 0.072 | 0.754 | 0.262 | 0.820 | 0.374 |
| parvocellular_division_of_vpm | 0.028 | -0.006 | 0.402 | 0.019 | 0.024 | 0.282 | -0.012 | 0.186 | 0.765 | 0.188 |
| stratum_radiatum_of_caudal_ca1 | 0.503 | 0.229 | 0.357 | 0.283 | -0.136 | 0.244 | 0.402 | 0.488 | 0.493 | 0.318 |
| parataenial_nucleus_of_thalamus | 0.385 | 0.178 | 0.313 | 0.391 | 0.260 | 0.211 | 0.646 | 0.336 | 0.813 | 0.393 |
| molecular_layer_of_uncal_dentate_gyrus | 0.310 | 0.519 | 0.242 | 0.155 | 0.086 | 0.137 | 0.440 | 0.082 | 0.535 | 0.278 |
| pyramidal_cells_of_uncal_ca4 | 0.220 | 0.357 | 0.077 | 0.237 | 0.401 | 0.307 | 0.756 | 0.084 | 0.603 | 0.338 |
| stratum_lacunosum-moleculare_of_caudal_ca3 | 0.126 | 0.286 | 0.135 | 0.025 | 0.264 | 0.051 | 0.161 | -0.090 | 0.506 | 0.163 |
| anterior_olfactory_nucleus | 0.206 | 0.438 | 0.181 | 0.478 | 0.020 | 0.350 | 0.573 | 0.357 | 0.344 | 0.327 |
| stratum_lacunosum-moleculare_of_rostral_ca2 | 0.210 | 0.475 | 0.273 | 0.074 | 0.381 | 0.525 | 0.813 | 0.359 | 0.610 | 0.413 |
| stratum_oriens_of_rostral_ca3 | 0.055 | 0.196 | 0.307 | 0.112 | 0.036 | 0.309 | 0.641 | 0.229 | 0.626 | 0.279 |
| medial_habenular_nucleus | 0.131 | 0.370 | 0.040 | 0.054 | 0.122 | 0.389 | 0.257 | 0.093 | 0.059 | 0.168 |
| diffuse_pulvinar_nucleus | 0.156 | 0.693 | 0.483 | 0.204 | 0.728 | 0.425 | 0.779 | 0.675 | 0.513 | 0.517 |
| stratum_oriens_of_uncal_ca2 | 0.204 | 0.348 | 0.505 | 0.145 | 0.395 | -0.013 | 0.387 | 0.092 | 0.655 | 0.302 |
| intermediodorsal__nucleus_of_thalamus | 0.432 | 0.351 | 0.396 | -0.044 | -0.310 | 0.499 | 0.161 | 0.613 | 0.378 | 0.275 |
| stratum_radiatum_of_rostral_ca1 | 0.051 | 0.099 | 0.113 | 0.133 | 0.089 | 0.395 | 0.220 | 0.099 | 0.099 | 0.144 |
| rhomboid_(central)_nucleus_of_thalamus | 0.235 | 0.211 | 0.310 | 0.275 | -0.037 | 0.322 | 0.637 | 0.439 | 0.191 | 0.287 |
| paralaminar_nucleus | 0.155 | 0.535 | 0.417 | 0.484 | 0.437 | 0.447 | 0.228 | -0.176 | 0.395 | 0.325 |
| stratum_oriens_of_caudal_ca1 | 0.114 | 0.268 | 0.229 | 0.340 | 0.213 | 0.452 | 0.661 | 0.548 | 0.447 | 0.364 |
| peripeduncular_nucleus | 0.061 | 0.148 | 0.046 | -0.297 | -0.008 | 0.025 | -0.022 | 0.289 | -0.023 | 0.024 |
| anterodorsal_nucleus_of_thalamus | 0.199 | 0.073 | 0.026 | 0.418 | 0.100 | 0.027 | 0.703 | 0.626 | 0.438 | 0.290 |
| thalamic_fasciculus | 0.361 | 0.263 | 0.571 | 0.002 | 0.067 | 0.271 | 0.299 | 0.052 | 0.426 | 0.257 |
| septum_pellucidum | 0.107 | 0.365 | 0.096 | 0.287 | -0.094 | -0.030 | 0.691 | 0.474 | 0.474 | 0.263 |
| olfactory_tubercle | 0.161 | 0.037 | 0.047 | 0.583 | 0.033 | -0.036 | 0.315 | 0.647 | 0.785 | 0.286 |
| stratum_lucidum__of_caudal_ca3 | -0.012 | -0.134 | 0.391 | 0.291 | -0.165 | 0.372 | 0.465 | 0.539 | 0.652 | 0.267 |
| lateral_mammillary_nucleus | 0.112 | -0.090 | -0.167 | -0.136 | 0.024 | -0.068 | 0.355 | 0.256 | -0.339 | -0.006 |
| stratum_oriens_of_caudal_ca3 | 0.479 | 0.068 | 0.398 | 0.437 | 0.359 | 0.252 | 0.684 | 0.501 | 0.531 | 0.412 |
| stratum_oriens_of_rostral_ca1 | -0.019 | 0.016 | 0.356 | 0.044 | 0.092 | 0.290 | -0.029 | 0.545 | 0.452 | 0.194 |
| stratum_oriens_of_uncal_ca1 | -0.070 | 0.574 | 0.092 | 0.039 | 0.339 | 0.002 | 0.552 | 0.014 | 0.634 | 0.242 |
| stratum_radiatum_of_caudal_ca2 | 0.287 | -0.045 | 0.304 | 0.371 | -0.157 | 0.364 | 0.557 | 0.560 | 0.411 | 0.295 |
| medial_corticohypothalamic_tract | 0.473 | -0.146 | 0.111 | -0.062 | 0.203 | -0.007 | 0.006 | -0.057 | 0.222 | 0.083 |
| lateral_olfactory_stria | 0.115 | 0.339 | 0.110 | 0.450 | -0.040 | 0.250 | 0.323 | 0.556 | 0.308 | 0.268 |
| stratum_pyramidale_of_rostral_ca2 | 0.233 | 0.467 | 0.253 | 0.082 | 0.069 | 0.100 | 0.715 | 0.058 | 0.628 | 0.290 |
| stratum_radiatum_of_uncal_ca2 | 0.402 | 0.300 | 0.194 | -0.014 | 0.130 | 0.147 | 0.007 | -0.014 | 0.597 | 0.194 |
| fasciculus_retroflexus_(habenuno-interpeduncular_tract) | 0.247 | -0.044 | 0.064 | -0.517 | -0.071 | 0.110 | 0.046 | 0.186 | 0.159 | 0.020 |
| suprachiasmatic_nucleus | 0.177 | -0.143 | 0.090 | 0.310 | 0.103 | -0.043 | 0.377 | 0.279 | -0.367 | 0.087 |
| stratum_lucidum__of_uncal_ca3 | 0.236 | 0.329 | 0.144 | 0.016 | 0.152 | 0.001 | 0.180 | 0.115 | 0.476 | 0.183 |
| central_medial_nucleus_of_thalamus | 0.655 | 0.199 | 0.086 | 0.060 | 0.088 | 0.092 | 0.060 | 0.441 | 0.407 | 0.232 |
| stratum_lucidum__of_rostral_ca3 | 0.032 | 0.001 | 0.270 | -0.042 | 0.131 | 0.215 | 0.495 | 0.122 | 0.599 | 0.203 |
| stratum_radiatum_of_uncal_ca1 | 0.036 | 0.378 | 0.014 | -0.001 | 0.272 | 0.070 | 0.370 | -0.020 | 0.028 | 0.127 |
| subparafascicular_nucleus_of_thalamus | 0.252 | 0.291 | 0.435 | -0.287 | 0.276 | 0.324 | 0.180 | 0.064 | 0.540 | 0.231 |
| supramammillary_nucleus | 0.110 | 0.017 | -0.036 | -0.011 | -0.023 | 0.107 | 0.163 | -0.021 | 0.354 | 0.073 |
| superficial_pulvinar_nucleus | 0.418 | 0.168 | 0.070 | 0.192 | -0.022 | -0.001 | 0.064 | 0.515 | 0.209 | 0.179 |
| granular_layer_of_caudal_dentate_gyrus | 0.328 | 0.290 | 0.165 | 0.210 | -0.150 | 0.216 | 0.132 | 0.700 | 0.193 | 0.232 |
| suprageniculate_nucleus_of_thalamus | 0.295 | 0.073 | 0.338 | -0.026 | -0.190 | 0.013 | -0.078 | -0.003 | -0.078 | 0.038 |
| habenular_commissure | 0.122 | 0.320 | 0.143 | 0.057 | -0.080 | -0.051 | 0.309 | 0.456 | -0.132 | 0.127 |
| central_dorsal_nucleus_of_thalamus | 0.256 | 0.279 | 0.216 | -0.004 | -0.150 | 0.318 | 0.370 | 0.281 | 0.439 | 0.223 |
| dorsal_division_of_central_lateral_nucleus | 0.348 | 0.383 | 0.176 | 0.179 | 0.016 | 0.030 | 0.350 | 0.377 | -0.007 | 0.206 |
| nucleus_of_the_field_of_forel | -0.022 | -0.007 | 0.157 | -0.018 | 0.005 | -0.034 | 0.001 | 0.015 | 0.322 | 0.047 |
| basal_ventral_medial_nucleus | -0.173 | -0.002 | 0.299 | -0.112 | 0.040 | 0.555 | 0.003 | -0.106 | 0.555 | 0.118 |
| inferior_olive__principal_nucleus | 0.031 | 0.167 | 0.152 | 0.164 | -0.030 | 0.040 | 0.103 | -0.057 | -0.007 | 0.063 |
| supraoptic_dicussation | 0.085 | -0.046 | 0.038 | 0.057 | -0.112 | -0.121 | -0.181 | 0.098 | 0.219 | 0.004 |
| stratum_radiatum_of_rostral_ca2 | 0.015 | 0.011 | 0.093 | -0.135 | 0.056 | 0.128 | 0.308 | -0.011 | 0.232 | 0.078 |
| stratum_oriens_of_rostral_ca2 | 0.091 | 0.312 | 0.102 | 0.086 | 0.216 | 0.223 | 0.154 | -0.030 | 0.436 | 0.177 |
| facial_nucleus | 0.038 | 0.094 | 0.348 | -0.262 | 0.080 | 0.128 | 0.046 | -0.142 | 0.016 | 0.038 |
| magnocellular_(medial)_nucleus | 0.056 | -0.148 | -0.080 | -0.046 | -0.073 | -0.003 | 0.036 | 0.148 | 0.360 | 0.028 |
| stratum_oriens_of_caudal_ca2 | -0.138 | 0.500 | -0.076 | -0.152 | 0.438 | 0.168 | 0.393 | 0.321 | 0.414 | 0.208 |
| parasubthalamic_nucleus | -0.038 | 0.049 | -0.036 | 0.017 | 0.327 | -0.124 | -0.008 | 0.022 | 0.088 | 0.033 |
| granular_layer_of_rostral_dentate_gyrus | 0.279 | 0.735 | 0.407 | 0.363 | 0.266 | 0.268 | 0.386 | 0.374 | 0.724 | 0.422 |
| pineal_body | -0.028 | -0.104 | -0.115 | -0.092 | 0.155 | -0.462 | 0.283 | -0.400 | -0.668 | -0.159 |
| central_gray_of_medulla_oblongata | 0.224 | 0.006 | 0.040 | 0.033 | 0.222 | 0.003 | 0.326 | 0.015 | -0.104 | 0.085 |
| granular_layer_of_uncal_dentate_gyrus | -0.011 | 0.085 | 0.121 | 0.108 | -0.248 | -0.096 | 0.207 | 0.077 | 0.017 | 0.029 |
| optic_nerve | -0.024 | 0.121 | 0.056 | -0.007 | -0.016 | -0.324 | -0.039 | -0.084 | -0.346 | -0.074 |
| interstitial_nucleus_of_cajal | -0.186 | -0.028 | -0.178 | -0.800 | -2.000 | -0.405 | -0.030 | -0.280 |  | -0.488 |
| solitary_tract | -0.339 | -0.631 | -0.655 | -1.000 | -0.440 | -0.124 | -0.800 | -1.500 | 0.211 | -0.586 |


## Per structure: mean relative volume difference % per comparison (cohort all_qc: P + QC-passed R)

| structure | 3T T1w vs T2w | 3T T1w vs FLAIR | 3T T2w vs FLAIR | 7T T1w vs T2w | 7T T1w vs FLAIR | 7T T2w vs FLAIR | T1w 3T vs 7T | T2w 3T vs 7T | FLAIR 3T vs 7T | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| putamen | 7.5 | 5.6 | 4.8 | 4.3 | 4.8 | 10.4 | 2.5 | 2.9 | 5.7 | 5.4 |
| white_matter_of_forebrain | 5.1 | 2.8 | 4.5 | 7.8 | 3.5 | 11.0 | 4.8 | 3.8 | 2.5 | 5.1 |
| head_of_caudate | 13.0 | 11.7 | 6.0 | 12.5 | 12.0 | 6.1 | 3.7 | 9.4 | 5.2 | 8.9 |
| external_segment_of_globus_pallidus | 10.0 | 16.7 | 8.1 | 26.0 | 26.7 | 8.6 | 4.0 | 23.9 | 6.0 | 14.4 |
| cerebral_cortex | 7.4 | 9.9 | 3.8 | 5.9 | 4.3 | 2.8 | 2.6 | 2.8 | 2.1 | 4.6 |
| parvocellular_division_of_va | 14.7 | 20.4 | 20.3 | 13.2 | 11.4 | 23.8 | 15.1 | 17.8 | 29.5 | 18.5 |
| body_of_caudate | 20.1 | 28.2 | 11.6 | 14.5 | 13.8 | 14.4 | 4.7 | 17.9 | 21.0 | 16.3 |
| internal_segment_of_globus_pallidus | 9.8 | 15.1 | 15.1 | 13.9 | 10.0 | 13.9 | 5.3 | 14.4 | 10.7 | 12.0 |
| medial_nucleus_of_pulvinar | 18.2 | 11.4 | 12.3 | 23.6 | 16.9 | 18.7 | 8.7 | 25.6 | 15.8 | 16.8 |
| lateral_nucleus | 7.3 | 10.3 | 12.2 | 22.7 | 9.6 | 14.0 | 16.0 | 11.0 | 6.4 | 12.2 |
| ventral_division_of_basomedial_nucleus | 11.2 | 11.9 | 8.7 | 7.5 | 8.7 | 8.2 | 7.2 | 4.7 | 5.3 | 8.2 |
| core_of_nucleus_accumbens | 16.1 | 11.5 | 13.4 | 43.6 | 52.8 | 11.9 | 30.7 | 9.6 | 11.0 | 22.3 |
| myelencephalon_(medulla_oblongata) | 21.2 | 13.9 | 12.2 | 23.8 | 27.5 | 27.3 | 10.5 | 17.0 | 28.0 | 20.2 |
| pons | 31.4 | 27.4 | 6.7 | 17.1 | 19.2 | 12.1 | 13.6 | 20.6 | 8.0 | 17.3 |
| basolateral_nucleus_(basal_nucleus) | 17.3 | 6.8 | 16.0 | 7.4 | 15.4 | 13.1 | 12.4 | 5.7 | 6.7 | 11.2 |
| midbrain_(mesencephalon) | 24.7 | 19.8 | 10.8 | 29.5 | 26.2 | 12.6 | 18.6 | 7.5 | 12.9 | 18.1 |
| periaqueductal_gray_substance | 22.8 | 16.0 | 12.4 | 42.3 | 10.9 | 24.3 | 21.7 | 18.8 | 13.6 | 20.3 |
| white_matter_of_the_cerebellum | 6.8 | 13.0 | 20.9 | 5.4 | 12.4 | 10.3 | 11.7 | 5.4 | 9.4 | 10.6 |
| caudal_subiculum | 14.1 | 11.7 | 16.6 | 10.4 | 12.6 | 13.4 | 4.6 | 15.6 | 16.3 | 12.8 |
| red_nucleus | 26.0 | 19.0 | 15.9 | 30.1 | 30.0 | 14.1 | 38.4 | 20.4 | 10.7 | 22.7 |
| magnocellular_(medial)_division_of_md | 20.3 | 13.9 | 9.6 | 34.8 | 28.7 | 15.3 | 45.4 | 12.2 | 12.8 | 21.4 |
| bed_nucleus_of_stria_terminalis | 10.2 | 13.5 | 8.2 | 5.4 | 13.4 | 9.3 | 13.5 | 6.6 | 8.1 | 9.8 |
| rostral_subiculum | 13.6 | 7.9 | 10.4 | 5.5 | 11.8 | 10.9 | 4.7 | 11.5 | 6.7 | 9.2 |
| white_matter_of_hindbrain | 7.1 | 6.7 | 5.7 | 10.4 | 7.4 | 10.8 | 5.1 | 9.5 | 7.3 | 7.8 |
| posterior_hypothalamic_nucleus | 11.1 | 14.7 | 8.9 | 19.7 | 30.2 | 11.5 | 18.4 | 11.4 | 9.5 | 15.0 |
| lateral_posterior_nucleus_of_thalamus | 34.6 | 66.9 | 36.6 | 25.3 | 28.5 | 24.2 | 32.3 | 19.2 | 21.1 | 32.1 |
| parvocellular_(central)_division_of_md | 17.5 | 17.2 | 17.0 | 9.9 | 13.7 | 17.8 | 31.1 | 10.7 | 25.1 | 17.8 |
| anterior_nucleus_of_pulvinar | 16.3 | 43.1 | 31.5 | 18.7 | 14.6 | 31.3 | 11.8 | 21.3 | 23.5 | 23.6 |
| dorsal_subdivision_of_vlc | 15.7 | 12.6 | 20.3 | 16.6 | 27.5 | 28.5 | 17.0 | 28.6 | 18.6 | 20.6 |
| lateral_nucleus_of_pulvinar | 32.1 | 22.4 | 25.3 | 26.9 | 19.8 | 22.3 | 12.5 | 39.7 | 18.3 | 24.4 |
| medial_septal_nucleus | 12.6 | 16.0 | 13.3 | 8.8 | 18.7 | 14.8 | 10.8 | 12.4 | 13.9 | 13.5 |
| magnocellular_division_of_va | 23.6 | 18.9 | 17.2 | 12.8 | 14.9 | 21.3 | 34.9 | 15.9 | 21.9 | 20.2 |
| caudal_division_of_ventral_posterior_lateral_nucleus | 22.7 | 21.9 | 22.4 | 39.2 | 29.5 | 52.5 | 34.2 | 28.8 | 26.6 | 30.9 |
| supraoptic_region_of_hth | 15.8 | 9.8 | 14.4 | 15.0 | 8.0 | 10.8 | 6.8 | 5.6 | 16.1 | 11.4 |
| ventral_subdivision_of_vlc | 36.0 | 53.4 | 29.6 | 28.1 | 19.9 | 31.7 | 22.5 | 32.9 | 31.5 | 31.7 |
| optic_tract | 34.3 | 19.1 | 17.1 | 51.0 | 20.0 | 23.1 | 9.7 | 22.6 | 10.0 | 23.0 |
| anteroventral_nucleus_of_thalamus | 32.0 | 15.8 | 27.8 | 33.4 | 18.1 | 29.5 | 18.0 | 13.3 | 19.8 | 23.1 |
| fornix | 13.0 | 7.9 | 13.9 | 14.4 | 23.4 | 11.8 | 8.7 | 8.5 | 10.4 | 12.4 |
| amygdalocortical_(corticoamygdaloid)_transition_area | 9.5 | 7.5 | 12.4 | 17.1 | 12.2 | 11.4 | 12.8 | 10.1 | 6.7 | 11.1 |
| densocelllular_(paralamellar)_division_of_md | 25.0 | 19.0 | 26.0 | 20.8 | 18.4 | 23.5 | 13.2 | 19.8 | 15.9 | 20.2 |
| multiform_(lateral)_division_of_md | 18.6 | 32.3 | 32.6 | 31.2 | 22.9 | 19.2 | 10.7 | 14.9 | 39.6 | 24.7 |
| medial_part_of_medial_mammillary_nucleus | 13.5 | 28.1 | 21.6 | 29.8 | 16.7 | 23.1 | 10.1 | 27.9 | 16.3 | 20.8 |
| stratum_pyramidale_of_rostral_ca1 | 11.9 | 11.5 | 13.3 | 17.4 | 15.4 | 9.4 | 9.0 | 9.6 | 8.8 | 11.8 |
| stratum_pyramidale_of_uncal_ca1 | 35.2 | 14.0 | 43.0 | 18.2 | 15.0 | 18.1 | 10.8 | 29.8 | 9.4 | 21.5 |
| central_part_of_ventromedial_hypothalamic_nucleus | 12.2 | 9.2 | 10.6 | 13.4 | 22.6 | 18.9 | 7.2 | 17.7 | 11.6 | 13.7 |
| medial_preoptic_nucleus | 17.8 | 11.7 | 12.8 | 20.9 | 16.3 | 17.8 | 16.6 | 12.5 | 7.9 | 14.9 |
| amygdaloid_complex | 21.1 | 23.8 | 10.5 | 23.3 | 15.8 | 17.6 | 9.7 | 11.7 | 12.1 | 16.2 |
| lateroventral_portion_of_sth | 44.9 | 30.2 | 23.7 | 43.8 | 26.9 | 43.1 | 45.7 | 29.5 | 17.9 | 34.0 |
| anterior_amygdaloid_area | 16.8 | 31.4 | 22.3 | 33.8 | 15.7 | 16.8 | 26.2 | 44.0 | 10.3 | 24.1 |
| central_nucleus_of_inferior_colliculus | 68.7 | 28.0 | 48.7 | 70.7 | 53.6 | 19.7 | 36.3 | 9.6 | 11.6 | 38.6 |
| substantia_nigra__compact_part | 22.5 | 19.5 | 11.8 | 20.5 | 25.7 | 25.5 | 33.1 | 19.1 | 17.5 | 21.7 |
| lateral_dorsal_nucleus_of_thalamus | 13.5 | 16.8 | 20.4 | 20.7 | 40.6 | 25.1 | 14.0 | 19.7 | 14.8 | 20.6 |
| medial_division_of_centromedian_nucleus_of_thalamus | 45.6 | 49.0 | 22.4 | 52.5 | 44.9 | 28.4 | 21.9 | 32.1 | 23.5 | 35.6 |
| preoptic_region_of_hth | 9.3 | 10.7 | 10.8 | 14.9 | 17.1 | 13.4 | 11.3 | 18.6 | 12.6 | 13.2 |
| claustrum | 12.5 | 19.9 | 14.6 | 14.8 | 34.7 | 66.4 | 12.7 | 14.7 | 8.8 | 22.1 |
| tuberomammillary_nucleus | 10.7 | 12.7 | 11.1 | 9.0 | 11.1 | 10.7 | 15.2 | 12.1 | 12.5 | 11.7 |
| rostral_division_of_vl | 41.6 | 54.3 | 23.2 | 17.0 | 30.7 | 23.9 | 24.1 | 15.7 | 16.7 | 27.5 |
| anterior_commissure | 38.7 | 56.7 | 23.6 | 25.5 | 69.5 | 29.7 | 18.5 | 10.5 | 23.4 | 32.9 |
| substantia_nigra__reticular_part | 21.8 | 17.1 | 11.2 | 14.9 | 16.2 | 23.5 | 27.5 | 14.9 | 14.6 | 18.0 |
| molecular_layer_of_pva | 4.8 | 6.5 | 3.9 | 6.1 | 3.2 | 6.5 | 7.1 | 5.0 | 4.0 | 5.2 |
| lateral_hypothalamic_area__tuberal_part | 15.4 | 14.7 | 9.1 | 20.4 | 26.5 | 8.2 | 11.3 | 7.0 | 13.5 | 14.0 |
| dorsal_part_of_ventromedial_hypothalamic_nucleus | 15.4 | 14.4 | 13.8 | 17.4 | 20.6 | 21.2 | 11.4 | 15.7 | 11.8 | 15.7 |
| dorsal_lateral_geniculate_nucleus | 25.3 | 20.7 | 31.0 | 42.0 | 65.0 | 53.0 | 33.3 | 53.0 | 25.7 | 38.8 |
| lateral_preoptic_area | 39.3 | 22.7 | 17.7 | 64.4 | 33.6 | 21.6 | 15.6 | 35.5 | 26.7 | 30.8 |
| uncal_subiculum | 51.1 | 24.4 | 67.9 | 31.7 | 20.1 | 23.9 | 20.4 | 44.7 | 15.2 | 33.3 |
| stratum_pyramidale_of_caudal_ca1 | 14.9 | 8.0 | 13.5 | 10.6 | 13.8 | 11.9 | 7.7 | 11.6 | 12.5 | 11.6 |
| pyramidal_cells_of_caudal_ca4 | 17.2 | 13.5 | 15.2 | 26.2 | 22.3 | 14.3 | 9.6 | 15.6 | 10.0 | 16.0 |
| substantia_innominata | 29.9 | 21.6 | 15.2 | 64.4 | 20.6 | 52.4 | 49.0 | 15.1 | 39.1 | 34.1 |
| medial_subdivision_of_central_nucleus | 19.9 | 21.2 | 24.8 | 18.8 | 19.0 | 17.9 | 23.7 | 23.8 | 17.5 | 20.7 |
| superior_cerebellar_peduncle_(brachium_conjunctivum) | 15.2 | 13.4 | 11.8 | 22.8 | 18.4 | 31.0 | 12.6 | 30.1 | 11.8 | 18.6 |
| pallidohypothalamic_area | 20.7 | 37.8 | 19.6 | 22.8 | 17.0 | 21.7 | 31.3 | 21.7 | 15.3 | 23.1 |
| granular_cell_layer_of_pva | 4.1 | 7.6 | 5.9 | 4.1 | 3.4 | 8.0 | 5.1 | 7.3 | 4.7 | 5.6 |
| rostral_subdivision_of_medial_nucleus | 26.3 | 13.6 | 25.7 | 19.5 | 17.4 | 18.8 | 12.8 | 11.9 | 11.5 | 17.5 |
| paraventricular_nucleus | 22.0 | 20.0 | 21.8 | 18.8 | 25.3 | 19.2 | 11.2 | 14.5 | 11.4 | 18.2 |
| lateral_olfactory_area | 34.9 | 26.2 | 26.3 | 26.0 | 31.1 | 30.0 | 17.4 | 15.3 | 25.7 | 25.9 |
| posterior_nucleus_of_thalamus | 32.5 | 16.6 | 19.2 | 41.7 | 26.3 | 25.5 | 12.4 | 32.1 | 17.1 | 24.8 |
| ventral_tegmental_area | 22.1 | 17.6 | 11.7 | 15.8 | 18.4 | 15.4 | 16.5 | 29.1 | 24.2 | 19.0 |
| lateral__hypothalamic_area__posterior_part | 28.3 | 48.9 | 23.6 | 62.0 | 44.3 | 26.3 | 60.1 | 14.8 | 17.7 | 36.2 |
| laterodorsal_portion_of_sth | 65.2 | 66.5 | 26.2 | 41.6 | 47.2 | 27.3 | 47.9 | 45.0 | 19.3 | 42.9 |
| lateral_part_of_medial_mammillary_nucleus | 15.9 | 26.2 | 19.9 | 25.6 | 24.3 | 21.4 | 11.0 | 13.1 | 18.6 | 19.6 |
| ventral_part_of_ventromedial_hypothalamic_nucleus | 15.1 | 14.8 | 13.8 | 19.3 | 18.6 | 17.8 | 11.5 | 19.6 | 10.8 | 15.7 |
| stratum_lacunosum-moleculare_of_rostral_ca1 | 22.2 | 34.9 | 18.8 | 57.4 | 40.7 | 22.3 | 27.0 | 22.8 | 17.2 | 29.3 |
| temporal_claustrum | 27.4 | 37.2 | 22.5 | 40.4 | 23.5 | 75.2 | 38.3 | 45.2 | 20.8 | 36.7 |
| stratum_lacunosum-moleculare_of_uncal_ca1 | 20.1 | 39.9 | 28.8 | 80.6 | 29.5 | 64.3 | 14.9 | 56.6 | 29.4 | 40.5 |
| medial_subdivision_of_vlc_(area_x) | 39.4 | 82.7 | 48.8 | 24.4 | 18.5 | 34.2 | 27.1 | 33.6 | 38.9 | 38.6 |
| reuniens_nucleus_(medioventral_nucleus)_of_thalamus | 32.6 | 30.8 | 18.8 | 25.7 | 25.4 | 16.2 | 13.4 | 13.3 | 10.9 | 20.8 |
| rostral_division_of_ventral_posterior_lateral_nucleus | 35.3 | 57.3 | 28.0 | 30.9 | 23.7 | 31.8 | 33.8 | 27.3 | 19.0 | 31.9 |
| polyform_layer_of_rostral_dentate_gyrus | 25.8 | 11.9 | 24.6 | 18.2 | 13.2 | 15.6 | 10.5 | 16.2 | 12.4 | 16.5 |
| periventricular_nucleus__tuberal_portion | 27.4 | 21.3 | 34.2 | 57.7 | 35.4 | 57.1 | 25.7 | 59.7 | 36.9 | 39.5 |
| molecular_layer_of_caudal_dentate_gyrus | 22.2 | 36.9 | 18.0 | 20.0 | 39.5 | 15.9 | 9.4 | 16.8 | 15.5 | 21.6 |
| periventricular_area_of_thalamus | 19.2 | 13.6 | 25.7 | 14.7 | 20.7 | 21.0 | 19.6 | 12.1 | 19.1 | 18.4 |
| medial_portion_of_sth | 51.4 | 33.7 | 18.8 | 39.2 | 22.8 | 33.9 | 37.6 | 24.2 | 17.2 | 31.0 |
| central_part_of_medial_division_of_md | 39.9 | 66.2 | 77.6 | 24.0 | 122.3 | 77.9 | 82.3 | 17.5 | 60.0 | 63.1 |
| reticular_nucleus_of_thalamus | 25.9 | 22.4 | 21.1 | 24.7 | 22.6 | 20.9 | 31.3 | 29.2 | 13.4 | 23.5 |
| basal_division_of_medial_mammillary_nucleus | 20.2 | 24.8 | 26.2 | 64.4 | 33.0 | 44.6 | 17.2 | 57.9 | 31.3 | 35.5 |
| pontine_nucleus | 23.8 | 28.5 | 17.2 | 31.9 | 22.8 | 20.8 | 42.6 | 24.4 | 16.6 | 25.4 |
| pretectal_region | 21.3 | 22.5 | 17.9 | 51.1 | 17.4 | 33.0 | 38.8 | 37.5 | 19.6 | 28.8 |
| paraventricular_nucleus_of_hypothalamus | 35.3 | 29.5 | 28.6 | 34.8 | 29.6 | 31.5 | 28.9 | 27.0 | 20.4 | 29.5 |
| juxtaparaventricular_lateral_hypothalamic_area | 18.6 | 36.5 | 33.9 | 36.1 | 27.1 | 34.7 | 11.6 | 24.9 | 19.7 | 27.0 |
| fasciculosus_nucleus_of_thalamus | 25.6 | 24.3 | 19.8 | 46.6 | 46.8 | 27.7 | 19.0 | 24.4 | 20.3 | 28.3 |
| inferior_nucleus_of_pulvinar | 57.5 | 34.6 | 56.5 | 62.7 | 85.4 | 52.4 | 14.2 | 46.8 | 31.4 | 49.1 |
| mammillothalamic_tract | 18.7 | 17.0 | 20.7 | 18.9 | 25.2 | 17.7 | 21.4 | 21.1 | 11.3 | 19.1 |
| pyramidal_cells_of_rostral_ca4 | 41.2 | 23.4 | 24.5 | 26.8 | 26.7 | 23.7 | 13.3 | 31.7 | 16.3 | 25.3 |
| posteroventral_putamen | 26.1 | 32.5 | 26.3 | 34.4 | 32.0 | 29.8 | 26.6 | 29.9 | 25.5 | 29.2 |
| parafascicular_nucleus_of_thalamus | 25.3 | 18.0 | 26.2 | 22.4 | 22.8 | 29.3 | 27.3 | 25.7 | 17.2 | 23.8 |
| ventral_posterior_inferior_nucleus | 34.6 | 20.1 | 22.4 | 27.6 | 38.1 | 27.6 | 25.8 | 48.9 | 26.1 | 30.2 |
| layer_iii_of_piriform_cortex | 57.6 | 36.5 | 29.7 | 37.3 | 29.4 | 18.7 | 23.6 | 14.1 | 17.5 | 29.4 |
| anterior_hypothalamic_nucleus | 21.3 | 19.1 | 20.7 | 19.9 | 21.4 | 21.7 | 15.6 | 15.0 | 21.6 | 19.6 |
| zona_incerta | 34.8 | 29.2 | 24.9 | 54.7 | 67.0 | 24.5 | 31.7 | 58.6 | 11.0 | 37.4 |
| supraoptic_nucleus | 27.1 | 35.3 | 22.0 | 15.4 | 61.9 | 28.8 | 19.0 | 14.5 | 19.4 | 27.0 |
| periventricular_nucleus__supraoptic_portion | 26.6 | 28.5 | 37.4 | 50.2 | 41.5 | 39.6 | 24.4 | 45.8 | 45.5 | 37.7 |
| amygdalostriatal_transition_area | 49.0 | 63.7 | 29.2 | 52.4 | 51.1 | 18.5 | 48.1 | 33.6 | 21.8 | 40.8 |
| magnocellular_division_of_reticular_nucleus | 13.3 | 14.2 | 13.2 | 14.1 | 18.5 | 18.4 | 11.4 | 13.1 | 12.5 | 14.3 |
| inferior_thalamic_peduncle (246) | 28.9 | 34.1 | 19.2 | 28.0 | 29.8 | 45.6 | 16.0 | 20.8 | 18.8 | 26.8 |
| lenticular_fasciculus | 30.4 | 23.8 | 19.7 | 63.8 | 68.9 | 25.3 | 91.3 | 29.1 | 18.8 | 41.2 |
| ventral_pallidus | 37.1 | 35.5 | 18.7 | 24.6 | 37.9 | 35.2 | 59.7 | 23.1 | 19.2 | 32.3 |
| dorsal_raphe_nucleus | 24.7 | 18.4 | 12.7 | 48.7 | 45.7 | 15.8 | 31.6 | 10.2 | 9.7 | 24.2 |
| molecular_layer_of_rostral_dentate_gyrus | 26.1 | 14.2 | 37.0 | 16.9 | 10.6 | 18.4 | 6.4 | 23.6 | 8.1 | 17.9 |
| diagonal_band | 17.6 | 17.8 | 18.8 | 30.8 | 25.9 | 31.2 | 22.3 | 12.8 | 24.7 | 22.4 |
| ventral_subdivision_of_coa | 15.3 | 17.2 | 15.6 | 20.9 | 23.3 | 15.1 | 11.3 | 13.5 | 9.9 | 15.8 |
| thalamus | 11.2 | 7.7 | 12.3 | 21.3 | 20.5 | 10.0 | 14.4 | 29.8 | 6.4 | 14.8 |
| alveus | 10.6 | 18.9 | 16.3 | 22.1 | 9.7 | 22.8 | 11.5 | 18.6 | 8.1 | 15.4 |
| amygdalohippocampal_area | 22.5 | 18.9 | 17.1 | 51.8 | 28.8 | 29.8 | 13.8 | 37.5 | 12.6 | 25.9 |
| mammillary_peduncle | 18.2 | 17.9 | 20.6 | 60.5 | 34.6 | 31.9 | 13.6 | 35.9 | 28.1 | 29.0 |
| lateral_habenular_nucleus | 48.4 | 38.6 | 67.6 | 60.7 | 47.9 | 42.0 | 21.9 | 30.6 | 32.9 | 43.4 |
| lateral_interpositus_(emboliform)_nucleus | 52.8 | 76.3 | 42.9 | 50.0 | 40.0 | 48.4 | 39.3 | 42.6 | 52.2 | 49.4 |
| stria_terminalis | 17.8 | 21.4 | 14.4 | 23.2 | 37.0 | 22.3 | 12.4 | 19.8 | 12.2 | 20.1 |
| stratum_lacunosum-moleculare_of_caudal_ca1 | 41.0 | 72.1 | 51.6 | 82.5 | 35.9 | 65.0 | 22.4 | 56.9 | 23.2 | 50.1 |
| anteromedial_nucleus_of_thalamus | 40.2 | 28.7 | 49.0 | 24.0 | 33.6 | 46.9 | 19.2 | 26.5 | 18.0 | 31.8 |
| stratum_pyramidale_of_uncal_ca2 | 19.6 | 30.9 | 32.1 | 49.3 | 21.5 | 64.5 | 13.5 | 52.8 | 9.0 | 32.6 |
| optic_chiasm | 32.7 | 54.0 | 57.1 | 57.0 | 52.5 | 43.5 | 30.1 | 44.1 | 64.4 | 48.4 |
| medial_interpositus_(globose)_nucleus | 51.0 | 68.7 | 46.4 | 56.0 | 67.7 | 55.2 | 53.9 | 36.0 | 43.8 | 53.2 |
| polyform_layer_of_caudal_dentate_gyrus | 21.9 | 20.8 | 12.9 | 25.3 | 31.1 | 16.4 | 10.7 | 15.0 | 13.0 | 18.6 |
| lateral_tuberal_nuclei | 31.1 | 29.6 | 20.7 | 18.1 | 26.8 | 25.1 | 16.4 | 23.6 | 21.5 | 23.7 |
| dorsomedial_hypothalamic_nucleus | 26.8 | 21.0 | 28.3 | 37.1 | 24.6 | 31.2 | 14.9 | 28.4 | 11.8 | 24.9 |
| fastigial_(medial)_nucleus | 39.1 | 59.3 | 74.7 | 63.8 | 65.8 | 64.4 | 34.8 | 62.2 | 117.0 | 64.6 |
| median_preoptic_nucleus | 34.9 | 32.4 | 46.3 | 46.1 | 45.9 | 38.7 | 32.3 | 30.1 | 35.6 | 38.0 |
| dentate_(lateral)_nucleus | 55.4 | 72.0 | 40.9 | 51.2 | 37.9 | 64.9 | 46.3 | 48.0 | 92.6 | 56.6 |
| stratum_lacunosum-moleculare_of_uncal_ca2 | 33.0 | 52.3 | 35.9 | 39.0 | 35.6 | 46.0 | 30.3 | 32.3 | 20.9 | 36.1 |
| stratum_pyramidale_of_uncal_ca3 | 27.6 | 14.3 | 36.3 | 51.8 | 19.8 | 60.1 | 14.9 | 44.2 | 12.5 | 31.3 |
| infundibular_stalk | 43.0 | 47.0 | 38.0 | 56.1 | 95.0 | 57.5 | 44.5 | 45.4 | 68.8 | 55.0 |
| stratum_pyramidale_of_caudal_ca3 | 32.1 | 45.0 | 17.8 | 28.5 | 36.3 | 17.0 | 15.6 | 16.5 | 15.6 | 24.9 |
| arcuate_nucleus_of_hypothalamus | 28.4 | 36.7 | 25.8 | 58.9 | 41.2 | 30.0 | 18.3 | 59.5 | 43.9 | 38.1 |
| inferior_cerebellar_peduncle | 31.4 | 24.6 | 33.4 | 48.0 | 29.3 | 47.9 | 31.1 | 49.0 | 23.1 | 35.3 |
| fimbria | 25.8 | 74.9 | 93.0 | 40.9 | 51.6 | 26.8 | 9.7 | 48.8 | 25.1 | 44.1 |
| limitans_nucleus | 44.4 | 38.3 | 27.5 | 33.2 | 35.3 | 44.4 | 17.5 | 61.2 | 35.7 | 37.5 |
| parvocellular_division_of_reticular_nucleus_(perireticular_nucleus) | 22.1 | 26.6 | 27.6 | 21.5 | 29.3 | 36.1 | 20.1 | 16.2 | 21.0 | 24.5 |
| lateral_division_of_centromedian_nucleus_of_thalamus | 48.8 | 51.6 | 24.4 | 85.5 | 62.0 | 37.1 | 39.0 | 34.7 | 24.1 | 45.2 |
| paracentral_nucleus_of_thalamus | 17.9 | 34.1 | 33.1 | 23.0 | 42.6 | 21.8 | 34.1 | 13.3 | 25.4 | 27.2 |
| ventral_medial_nucleus_of_thalamus | 71.4 | 50.3 | 29.9 | 137.6 | 122.6 | 35.0 | 84.5 | 24.7 | 39.6 | 66.2 |
| stratum_lacunosum-moleculare_of_caudal_ca2 | 52.2 | 29.1 | 51.8 | 106.2 | 20.0 | 77.9 | 23.7 | 49.8 | 21.3 | 48.0 |
| tail_of_caudate | 55.6 | 46.6 | 29.1 | 37.7 | 70.0 | 41.3 | 26.2 | 46.7 | 29.1 | 42.5 |
| amygdalohippocampal_transition_area | 33.3 | 27.4 | 32.4 | 70.5 | 26.4 | 72.9 | 16.6 | 76.4 | 21.2 | 41.9 |
| stria_medullaris_of_thalamus | 49.7 | 88.9 | 46.7 | 64.1 | 82.2 | 40.8 | 23.3 | 20.9 | 21.8 | 48.7 |
| lateral_division_of_central_lateral_nucleus | 38.7 | 25.5 | 29.0 | 55.9 | 24.6 | 35.6 | 34.0 | 27.1 | 14.7 | 31.7 |
| stratum_pyramidale_of_rostral_ca3 | 29.3 | 20.0 | 21.7 | 17.8 | 23.3 | 24.7 | 9.6 | 28.2 | 14.4 | 21.0 |
| basal_nucleus_of_meynert | 20.4 | 21.8 | 13.7 | 33.3 | 28.2 | 37.0 | 25.7 | 12.4 | 34.7 | 25.2 |
| lateral_subdivision_of_central_nucleus | 41.4 | 52.9 | 29.0 | 33.7 | 37.0 | 21.7 | 43.8 | 26.6 | 23.0 | 34.3 |
| dorsal_medial_geniculate_nucleus | 66.7 | 50.3 | 51.7 | 135.6 | 98.5 | 39.9 | 78.3 | 40.3 | 102.0 | 73.7 |
| polyform_layer_of_uncal_dentate_gyrus | 26.4 | 23.1 | 34.8 | 34.9 | 26.7 | 40.7 | 18.9 | 47.0 | 12.2 | 29.4 |
| centromedian_nucleus_of_thalamus | 41.0 | 30.5 | 30.8 | 53.2 | 44.8 | 69.1 | 20.1 | 89.6 | 32.9 | 45.8 |
| stratum_lacunosum-moleculare_of_rostral_ca3 | 21.3 | 25.7 | 24.8 | 29.8 | 27.2 | 27.4 | 21.3 | 20.2 | 17.3 | 23.9 |
| stratum_lacunosum-moleculare_of_uncal_ca3 | 32.9 | 43.2 | 53.1 | 51.6 | 36.1 | 54.0 | 29.9 | 53.2 | 26.1 | 42.2 |
| ventral_posterior_medial_nucleus | 58.3 | 77.9 | 28.9 | 46.6 | 36.4 | 27.9 | 49.2 | 24.8 | 17.2 | 40.8 |
| pulvinar_of_thalamus | 35.5 | 116.8 | 105.4 | 55.3 | 77.8 | 41.2 | 17.4 | 27.1 | 34.2 | 56.8 |
| stratum_pyramidale_of_caudal_ca2 | 45.3 | 33.5 | 50.7 | 40.6 | 33.2 | 37.8 | 18.8 | 26.5 | 31.1 | 35.3 |
| stratum_oriens_of_uncal_ca3 | 43.5 | 19.1 | 55.6 | 53.3 | 20.5 | 66.6 | 15.1 | 43.8 | 15.1 | 37.0 |
| parvocellular_division_of_vpm | 88.1 | 97.9 | 23.7 | 153.6 | 140.5 | 39.4 | 107.0 | 39.4 | 17.9 | 78.6 |
| stratum_radiatum_of_caudal_ca1 | 18.2 | 40.4 | 31.9 | 32.4 | 33.0 | 32.2 | 17.2 | 24.8 | 33.0 | 29.2 |
| parataenial_nucleus_of_thalamus | 34.1 | 68.4 | 48.6 | 26.2 | 69.5 | 43.3 | 23.2 | 24.0 | 37.0 | 41.6 |
| molecular_layer_of_uncal_dentate_gyrus | 28.4 | 32.7 | 51.4 | 38.1 | 35.1 | 45.8 | 25.5 | 60.3 | 20.1 | 37.5 |
| pyramidal_cells_of_uncal_ca4 | 34.7 | 35.7 | 56.7 | 37.1 | 28.9 | 32.0 | 16.7 | 46.2 | 20.1 | 34.2 |
| stratum_lacunosum-moleculare_of_caudal_ca3 | 31.0 | 33.6 | 44.8 | 111.6 | 39.0 | 59.3 | 35.7 | 71.9 | 34.5 | 51.3 |
| anterior_olfactory_nucleus | 33.7 | 22.8 | 28.5 | 16.4 | 47.5 | 27.9 | 16.6 | 16.7 | 29.6 | 26.6 |
| stratum_lacunosum-moleculare_of_rostral_ca2 | 21.9 | 22.5 | 24.7 | 22.9 | 24.8 | 18.6 | 9.9 | 19.5 | 17.0 | 20.2 |
| stratum_oriens_of_rostral_ca3 | 35.8 | 36.3 | 19.6 | 32.5 | 33.6 | 20.5 | 12.7 | 24.2 | 16.5 | 25.8 |
| medial_habenular_nucleus | 94.9 | 40.5 | 103.5 | 103.3 | 95.6 | 67.0 | 44.0 | 89.0 | 81.6 | 79.9 |
| diffuse_pulvinar_nucleus | 55.3 | 29.1 | 33.8 | 45.1 | 30.9 | 38.0 | 26.7 | 28.0 | 40.4 | 36.4 |
| stratum_oriens_of_uncal_ca2 | 55.4 | 51.9 | 50.3 | 81.8 | 23.2 | 97.1 | 25.8 | 82.5 | 17.4 | 53.9 |
| intermediodorsal__nucleus_of_thalamus | 41.7 | 59.1 | 43.6 | 54.4 | 55.6 | 43.9 | 44.6 | 35.0 | 40.8 | 46.5 |
| stratum_radiatum_of_rostral_ca1 | 21.5 | 65.0 | 60.2 | 47.8 | 35.9 | 23.3 | 23.3 | 39.7 | 20.8 | 37.5 |
| rhomboid_(central)_nucleus_of_thalamus | 40.6 | 40.9 | 38.7 | 35.8 | 47.3 | 30.9 | 19.2 | 27.6 | 32.1 | 34.8 |
| paralaminar_nucleus | 31.1 | 24.1 | 23.3 | 21.9 | 20.2 | 20.4 | 27.9 | 22.2 | 17.9 | 23.2 |
| stratum_oriens_of_caudal_ca1 | 38.0 | 29.2 | 22.6 | 39.8 | 35.7 | 26.0 | 17.9 | 27.1 | 21.8 | 28.7 |
| peripeduncular_nucleus | 63.6 | 45.3 | 48.0 | 63.9 | 88.1 | 90.6 | 83.5 | 59.1 | 82.4 | 69.4 |
| anterodorsal_nucleus_of_thalamus | 42.7 | 121.0 | 136.3 | 29.8 | 82.2 | 72.9 | 19.2 | 22.0 | 51.4 | 64.2 |
| thalamic_fasciculus | 34.8 | 39.8 | 29.1 | 83.1 | 73.3 | 63.8 | 38.3 | 70.8 | 37.4 | 52.3 |
| septum_pellucidum | 87.0 | 59.3 | 90.9 | 61.1 | 67.5 | 63.4 | 33.2 | 96.7 | 47.6 | 67.4 |
| olfactory_tubercle | 121.9 | 174.5 | 95.1 | 71.4 | 140.5 | 76.7 | 103.1 | 50.1 | 19.5 | 94.8 |
| stratum_lucidum__of_caudal_ca3 | 80.0 | 83.7 | 29.4 | 62.4 | 55.9 | 31.1 | 41.6 | 40.7 | 29.9 | 50.5 |
| lateral_mammillary_nucleus | 41.7 | 82.3 | 70.3 | 37.8 | 170.0 | 97.1 | 27.0 | 30.7 | 170.9 | 80.9 |
| stratum_oriens_of_caudal_ca3 | 29.9 | 41.4 | 30.0 | 28.6 | 26.6 | 42.3 | 19.2 | 26.1 | 28.8 | 30.3 |
| stratum_oriens_of_rostral_ca1 | 63.5 | 52.8 | 21.4 | 59.7 | 32.4 | 29.1 | 24.3 | 17.0 | 21.1 | 35.7 |
| stratum_oriens_of_uncal_ca1 | 41.1 | 23.3 | 42.8 | 110.0 | 24.5 | 117.7 | 23.7 | 104.7 | 19.7 | 56.4 |
| stratum_radiatum_of_caudal_ca2 | 62.9 | 86.5 | 49.8 | 71.0 | 65.2 | 42.7 | 40.4 | 37.8 | 49.3 | 56.2 |
| medial_corticohypothalamic_tract | 57.1 | 79.1 | 67.0 | 143.7 | 123.4 | 70.4 | 135.8 | 49.6 | 107.6 | 92.6 |
| lateral_olfactory_stria | 35.0 | 29.7 | 41.7 | 19.3 | 51.4 | 35.6 | 19.3 | 20.2 | 61.5 | 34.8 |
| stratum_pyramidale_of_rostral_ca2 | 27.0 | 20.2 | 26.3 | 23.2 | 31.4 | 29.0 | 10.7 | 28.9 | 19.6 | 24.0 |
| stratum_radiatum_of_uncal_ca2 | 29.6 | 54.1 | 56.4 | 63.3 | 30.9 | 77.3 | 45.8 | 79.9 | 15.8 | 50.3 |
| fasciculus_retroflexus_(habenuno-interpeduncular_tract) | 47.8 | 61.9 | 57.3 | 98.5 | 62.1 | 67.3 | 87.6 | 59.7 | 54.6 | 66.3 |
| suprachiasmatic_nucleus | 79.1 | 98.3 | 83.6 | 82.7 | 102.1 | 81.2 | 84.8 | 62.2 | 126.0 | 88.9 |
| stratum_lucidum__of_uncal_ca3 | 43.3 | 36.6 | 49.5 | 61.6 | 30.3 | 64.2 | 30.1 | 60.9 | 25.8 | 44.7 |
| central_medial_nucleus_of_thalamus | 65.5 | 94.6 | 94.6 | 165.6 | 122.5 | 82.4 | 154.7 | 82.7 | 82.7 | 105.1 |
| stratum_lucidum__of_rostral_ca3 | 51.1 | 49.8 | 24.3 | 38.5 | 37.6 | 22.8 | 26.2 | 26.9 | 17.5 | 32.7 |
| stratum_radiatum_of_uncal_ca1 | 73.6 | 59.0 | 114.7 | 111.8 | 42.1 | 77.8 | 33.9 | 130.8 | 44.3 | 76.4 |
| subparafascicular_nucleus_of_thalamus | 26.8 | 23.6 | 26.8 | 33.4 | 31.7 | 26.7 | 26.9 | 32.4 | 17.9 | 27.4 |
| supramammillary_nucleus | 74.3 | 88.9 | 80.8 | 107.8 | 143.6 | 74.5 | 88.4 | 71.0 | 42.0 | 85.7 |
| superficial_pulvinar_nucleus | 28.8 | 70.9 | 73.5 | 47.5 | 74.5 | 54.2 | 29.5 | 20.6 | 45.3 | 49.4 |
| granular_layer_of_caudal_dentate_gyrus | 23.2 | 38.8 | 39.1 | 31.4 | 36.6 | 33.5 | 24.6 | 25.7 | 27.8 | 31.2 |
| suprageniculate_nucleus_of_thalamus | 139.2 | 156.7 | 104.9 | 161.7 | 149.3 | 127.6 | 162.2 | 129.0 | 161.5 | 143.6 |
| habenular_commissure | 107.5 | 69.5 | 121.0 | 125.1 | 105.4 | 118.6 | 75.8 | 127.2 | 88.5 | 104.3 |
| central_dorsal_nucleus_of_thalamus | 56.2 | 65.9 | 68.5 | 73.4 | 69.9 | 53.1 | 51.4 | 49.2 | 47.6 | 59.5 |
| dorsal_division_of_central_lateral_nucleus | 44.4 | 53.2 | 66.1 | 39.9 | 101.6 | 86.2 | 28.6 | 38.4 | 68.7 | 58.6 |
| nucleus_of_the_field_of_forel | 144.7 | 144.3 | 63.4 | 173.8 | 152.5 | 69.0 | 152.4 | 127.0 | 67.7 | 121.6 |
| basal_ventral_medial_nucleus | 62.7 | 72.6 | 61.5 | 50.1 | 67.4 | 71.5 | 67.5 | 68.1 | 42.5 | 62.7 |
| inferior_olive__principal_nucleus | 107.1 | 113.6 | 80.2 | 126.2 | 92.1 | 148.5 | 79.9 | 116.9 | 136.5 | 111.2 |
| supraoptic_dicussation | 91.9 | 85.6 | 73.0 | 148.0 | 83.5 | 120.4 | 109.7 | 135.8 | 40.6 | 98.7 |
| stratum_radiatum_of_rostral_ca2 | 33.4 | 55.9 | 52.7 | 50.5 | 35.8 | 36.6 | 22.8 | 45.5 | 28.0 | 40.1 |
| stratum_oriens_of_rostral_ca2 | 76.4 | 45.3 | 75.0 | 67.8 | 53.4 | 58.8 | 54.1 | 119.3 | 54.8 | 67.2 |
| facial_nucleus | 111.3 | 119.5 | 105.5 | 121.6 | 90.8 | 144.6 | 127.0 | 126.6 | 165.9 | 123.6 |
| magnocellular_(medial)_nucleus | 74.9 | 84.3 | 91.2 | 79.7 | 58.4 | 61.2 | 78.4 | 74.3 | 56.4 | 73.2 |
| stratum_oriens_of_caudal_ca2 | 118.6 | 54.7 | 120.7 | 97.8 | 60.8 | 83.7 | 70.1 | 78.4 | 56.9 | 82.4 |
| parasubthalamic_nucleus | 177.4 | 128.4 | 168.1 | 189.6 | 123.5 | 157.7 | 190.3 | 126.7 | 147.6 | 156.6 |
| granular_layer_of_rostral_dentate_gyrus | 29.2 | 17.1 | 26.3 | 19.7 | 20.7 | 23.9 | 17.4 | 20.0 | 7.8 | 20.2 |
| pineal_body | 177.2 | 141.2 | 186.8 | 172.5 | 131.4 | 180.2 | 124.6 | 181.0 | 172.5 | 163.1 |
| central_gray_of_medulla_oblongata | 83.3 | 101.8 | 124.0 | 163.4 | 141.9 | 124.4 | 55.9 | 144.9 | 131.5 | 119.0 |
| granular_layer_of_uncal_dentate_gyrus | 46.1 | 58.3 | 62.5 | 47.5 | 64.2 | 63.4 | 37.6 | 59.0 | 55.2 | 54.8 |
| optic_nerve | 182.9 | 184.0 | 193.8 | 192.9 | 165.3 | 172.5 | 167.4 | 183.3 | 157.6 | 177.7 |
| interstitial_nucleus_of_cajal | 197.4 | 200.0 | 200.0 | 200.0 | 200.0 | 200.0 | 191.8 | 200.0 | 200.0 | 198.8 |
| solitary_tract | 180.0 | 200.0 | 200.0 | 200.0 | 158.3 | 193.0 | 200.0 | 133.3 | 177.8 | 182.5 |

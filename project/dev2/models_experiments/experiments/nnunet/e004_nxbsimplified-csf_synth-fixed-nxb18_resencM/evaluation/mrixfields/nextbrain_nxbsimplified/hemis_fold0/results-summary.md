# e004 (hemis_fold0) on MRIxFields 7T vs NextBrain, 230 nxbsimplified structures — evaluation summary

2026-12-03. **Prediction:** e004 (nnU-Net ResEnc M trained on the 233-label nxbsimplified-csf space) fold 0. It was
run on each hemisphere image separately (SuperSynth midsagittal cut, non-brain tissue removed) and merged (left wins
on overlap); raw NextBrain label values (`predictions/mrixfields/hemis_fold0`). **7T only:** FLAIR 104, T1w 255,
T2w 101 = 460 cases, none missing (`results/missing.csv` empty), no resampling needed.

**Reference:** the original NextBrain segmentation (`data/real/mrixfields/gt/nextbrain/native`) simplified with
`nxb_label_mapping.simplify` (the same step that made the training labels). NextBrain is an automatic method run per
contrast, so "better" means "agrees more with NextBrain". Scored: the 230 nxbsimplified structures (all labels except
background, CSF 24 and ventricles 50, which NextBrain does not have).

Commands: `run.sh` → `evaluate_nxbsimplified.py` (leaf script: `evaluation/code/evaluate_nextbrain.py` only knows
nxb16 / nxb18) → `results/`, `eval_7T.log`, `meta.json`. Extra tables: `summary_size-group.csv`,
`confusion_7T.npz` (233 × 233 per contrast). Figures: `python make_results_visual.py`, then execute
`results-visual.ipynb` (env `nxb`). Code used: `meta/code-snapshot/`.
Elsewhere: the 16 nxb16 structures after merging to nxb18 → `../../nextbrain_nxb18/hemis_fold0/`.

## 1. Mean Dice over the 230 structures (per case)

| Contrast | n | Dice mean ± std | median | min | max |
|---|---|---|---|---|---|
| T1w | 255 | **0.252 ± 0.015** | 0.254 | 0.182 | 0.283 |
| FLAIR | 104 | 0.210 ± 0.015 | 0.210 | 0.167 | 0.252 |
| T2w | 101 | 0.216 ± 0.011 | 0.216 | 0.190 | 0.247 |

The low mean comes from the many tiny structures, not from failed cases: the worst case of each contrast is only
0.03–0.07 below the median.

## 2. By structure size (`summary_size-group.csv`; mean over structures of the per-structure mean Dice)

| Size (mean NextBrain volume) | n structures | T1w | FLAIR | T2w | structures with Dice < 0.1 (T1w / FLAIR / T2w) |
|---|---|---|---|---|---|
| < 0.064 mL | 124 | 0.138 | 0.102 | 0.095 | 59 / 75 / 77 |
| 0.064–0.64 mL | 74 | 0.319 | 0.269 | 0.288 | 9 / 8 / 8 |
| > 0.64 mL | 32 | 0.533 | 0.489 | 0.501 | 1 / 1 / 2 |

Dice follows size (r between log volume and mean Dice 0.73–0.76).

## 3. Region vs fine label (`confusion_7T.npz`)

| % of NextBrain voxels | T1w | FLAIR | T2w |
|---|---|---|---|
| same label, volume-weighted | 84.5 | 75.2 | 77.8 |
| same label, mean over structures | 30.8 | 25.3 | 25.4 |
| another structure of the same nxb18 region, mean over structures | 29.4 | 28.5 | 26.6 |
| another nxb18 region, mean over structures | 34.2 | 38.7 | 40.4 |

- For a typical fine structure, about as many voxels go to a neighbour inside the same nxb18 region as are labeled
  right. The nxb18 merge hides these errors.
- Best fine structures besides the large ones: globus pallidus external / internal 0.73–0.82, `lateral_nucleus` (377)
  0.67–0.76, accumbens core 0.67–0.71, VA parvocellular 0.59–0.68, basolateral nucleus 0.62–0.66, medial pulvinar
  0.56–0.60. Thalamic nuclei average 0.22–0.23 (T1w, 66 nuclei), gray brainstem nuclei 0.12.

## 4. Systematic differences with NextBrain (definitions, not noise)

| NextBrain structure (mean vol.) | Dice T1w / FLAIR / T2w | where e004 puts it (T1w) |
|---|---|---|
| `pons` (6.4 mL) | 0.026 / 0.076 / 0.053 | `pontine_nucleus` 71 %, hindbrain WM 611 25 % |
| granular layer of cerebellar cortex (38.0 mL) | 0.154 / 0.156 / 0.163 | molecular layer 66 % |
| dentate nucleus (1.0 mL) | 0.108 / 0.225 / 0.056 | cerebellar hindbrain WM 846 93 % |
| substantia nigra, compact part (0.3 mL) | 0.206 / 0.319 / 0.273 | reticular part 48 % |

- The model follows the training labels: there `pontine_nucleus` (2.6–3.3 mL) is larger than `pons` (1.0–1.5 mL; 5
  label maps checked), the opposite of NextBrain on MRIxFields (pons 6.4 mL, pontine nucleus 1.6 mL).
- NextBrain's cerebellar cortex is a salt-and-pepper mix of the granular and molecular layers. e004 predicts a smooth,
  molecular-dominated cortex (granular 7.6–9.0 mL, molecular ~63 mL vs 38 / 40 mL).
- These explain the gray-vs-white brainstem and "cerebellar other" errors in the nxb18 evaluation.

## 5. Images (representative subject `sub-P0016`, T1w)

Thalamus: 43 % of voxels get the same nucleus and 87 % stay in the thalamus. Brainstem: 30 % / 92 %. Left hippocampus:
41 % / 87 %. The layered CA / dentate / subiculum pattern is reproduced (subiculum 0.61–0.63, CA1 pyramidal layer 0.58);
the thin strata and CA4 are poor.

## Caveats

- Fold 0 only, 7T only. The hemisphere images are skull-stripped with the SuperSynth mask.
- NextBrain is automatic. For fine nuclei without image contrast, its labels are themselves uncertain (atlas
  registration), and its definitions can differ from the training labels (section 4).
- The per-case mean weighs every structure equally, so it is dominated by the 124 structures < 0.064 mL.
- CSF / ventricles against NextBrain: same voxels as in `../../nextbrain_nxb18/hemis_fold0/` (`results/per-case_csf.csv`).

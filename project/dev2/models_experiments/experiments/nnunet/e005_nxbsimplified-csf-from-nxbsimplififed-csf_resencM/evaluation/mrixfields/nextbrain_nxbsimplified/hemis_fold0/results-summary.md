# e005 (hemis_fold0) on MRIxFields 7T vs NextBrain, 230 nxbsimplified structures — evaluation summary

2026-12-05. **Prediction:** e005 (nnU-Net ResEnc M trained on the 233-label nxbsimplified-csf space, images synthesised
from the nxbsimplified intensity tree) fold 0. It was run on each hemisphere image separately (SuperSynth midsagittal
cut, non-brain tissue removed) and merged (left wins on overlap); raw NextBrain label values
(`predictions/mrixfields/hemis_fold0`). **7T only:** FLAIR 104, T1w 255, T2w 101 = 460 cases, none missing
(`results/missing.csv` empty), no resampling needed.

**Reference:** the original NextBrain segmentation (`data/real/mrixfields/gt/nextbrain/native`) simplified with
`nxb_label_mapping.simplify` (the same step that made the training labels). NextBrain is an automatic method run per
contrast, so "better" means "agrees more with NextBrain". Scored: the 230 nxbsimplified structures (all labels except
background, CSF 24 and ventricles 50, which NextBrain does not have). `labels_to_remove_for_nxbsimplififed.yaml` lost
its `50 -> 0` entry on 2026-12-03 (after e004's evaluation); NextBrain has no label 50, so the reference is the same
as e004's.

Commands: `run.sh` → `evaluate_nxbsimplified.py` (leaf script: `evaluation/code/evaluate_nextbrain.py` only knows
nxb16 / nxb18) → `results/`, `eval_7T.log`, `meta.json`. Extra tables: `summary_size-group.csv`,
`confusion_7T.npz` (233 × 233 per contrast). Figures: `python make_results_visual.py`, then execute
`results-visual.ipynb` (env `nxb`). Code used: `meta/code-snapshot/`. Names: this data version's
`label-spaces/nxbsimplified-csf.json` (611 / 846 = white matter of brainstem / cerebellum).
Elsewhere: the 16 nxb16 structures after merging to nxb18 → `../../nextbrain_nxb18/hemis_fold0/`.

## 1. Mean Dice over the 230 structures (per case)

| Contrast | n | Dice mean ± std | median | min | max | e004 mean (context) |
|---|---|---|---|---|---|---|
| T1w | 255 | **0.236 ± 0.013** | 0.237 | 0.181 | 0.269 | 0.252 |
| FLAIR | 104 | 0.207 ± 0.014 | 0.205 | 0.165 | 0.254 | 0.210 |
| T2w | 101 | 0.210 ± 0.010 | 0.210 | 0.185 | 0.236 | 0.216 |

The low mean comes from the many tiny structures, not from failed cases: the worst case of each contrast is only
0.025–0.056 below the median. e005 is below e004 on every contrast (paired per case: lower in 98 % of the T1w cases,
71 % FLAIR, 84 % T2w).

## 2. By structure size (`summary_size-group.csv`; mean over structures of the per-structure mean Dice)

| Size (mean NextBrain volume) | n structures | T1w | FLAIR | T2w | structures with Dice < 0.1 (T1w / FLAIR / T2w) | Δ vs e004 |
|---|---|---|---|---|---|---|
| < 0.064 mL | 124 | 0.123 | 0.098 | 0.090 | 62 / 76 / 81 | −0.015 / −0.004 / −0.005 |
| 0.064–0.64 mL | 74 | 0.302 | 0.266 | 0.282 | 9 / 9 / 10 | −0.017 / −0.003 / −0.007 |
| > 0.64 mL | 32 | 0.517 | 0.481 | 0.494 | 2 / 1 / 2 | −0.016 / −0.007 / −0.007 |

Dice follows size (r between log volume and mean Dice 0.73–0.76). The drop vs e004 is the same for all sizes, so the
full-tree images did not help the small structures in particular.

## 3. Region vs fine label (`confusion_7T.npz`)

| % of NextBrain voxels | T1w | FLAIR | T2w |
|---|---|---|---|
| same label, volume-weighted | 84.3 | 75.2 | 77.7 |
| same label, mean over structures | 29.7 | 25.4 | 25.5 |
| another structure of the same nxb18 region, mean over structures | 29.8 | 29.1 | 27.5 |
| another nxb18 region, mean over structures | 34.9 | 38.7 | 40.6 |

- As in e004 (30.8 / 29.4 / 34.2 on T1w), about as many voxels of a typical fine structure go to a neighbour inside the
  same nxb18 region as are labeled right.
- Best fine structures besides the large ones: globus pallidus external / internal 0.73–0.77, accumbens core 0.69–0.72,
  `lateral_nucleus` (377) 0.67–0.74, basolateral nucleus 0.63–0.68, VA parvocellular 0.60–0.65, medial pulvinar
  0.57–0.61. Thalamic nuclei average 0.21 (T1w, 66 nuclei), gray brainstem nuclei 0.09.
- Per structure vs e004 (|Δ| > 0.02): T1w 31 better / 88 worse, FLAIR 49 / 66, T2w 40 / 60. Largest drops:
  periaqueductal gray (−0.26 T1w), ventral pallidum, midbrain (−0.13), alveus (−0.10); gains are small structures
  (claustrum +0.08 T1w, dentate nucleus +0.11 FLAIR, some CA1 / CA2 strata).

## 4. Systematic differences with NextBrain (definitions, not noise) — unchanged from e004

| NextBrain structure (T1w mean vol.) | Dice T1w / FLAIR / T2w | where e005 puts it (T1w) | e005 / e004 predicted vol. |
|---|---|---|---|
| `pons` (6.4 mL) | 0.027 / 0.050 / 0.024 | `pontine_nucleus` 64 %, brainstem WM 611 31 % | 2.9 / 2.9 mL |
| `pontine_nucleus` (1.6 mL) | 0.244 / 0.210 / 0.221 | itself 66 %, 611 28 % | 7.1 / 7.9 mL |
| granular layer of cerebellar cortex (39.9 mL) | 0.131 / 0.130 / 0.122 | molecular layer 66 % | 6.3 / 7.6 mL |
| dentate nucleus (1.0 mL) | 0.074 / 0.336 / 0.044 | cerebellar WM 846 96 % | 0.15 / 0.20 mL |
| substantia nigra, compact part (0.3 mL) | 0.158 / 0.331 / 0.253 | reticular part 55 % | 0.36 / 0.40 mL |

- These follow the training labels (pontine nucleus larger than pons, smooth molecular-dominated cerebellar cortex),
  which are the same label maps as e004's. Changing the image synthesis to the full tree did not change them.

## 5. Images (representative subject `sub-P0005`, T1w)

Thalamus: 34 % of voxels get the same nucleus and 88 % stay in the thalamus. Brainstem: 25 % / 90 % (`pons` Dice 0.012).
Left hippocampus: 32 % / 85 %; subiculum 0.53–0.57, CA1 pyramidal layers 0.41–0.49, thin strata and CA4 ~0.2.

## Caveats

- Fold 0 only, 7T only. The hemisphere images are skull-stripped with the SuperSynth mask.
- NextBrain is automatic. For fine nuclei without image contrast its labels are themselves uncertain, and its
  definitions can differ from the training labels (section 4).
- The per-case mean weighs every structure equally, so it is dominated by the 124 structures < 0.064 mL.
- e004 numbers are from its own leaf; there is no paired comparison leaf. e004's representative subject was `sub-P0016`.
- CSF / ventricles against NextBrain: same voxels as in `../../nextbrain_nxb18/hemis_fold0/` (`results/per-case_csf.csv`).

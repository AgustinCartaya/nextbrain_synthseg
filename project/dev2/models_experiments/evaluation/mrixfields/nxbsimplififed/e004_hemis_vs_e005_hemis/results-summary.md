# e004 hemis_fold0 (e004) vs e005 hemis_fold0 (e005) on the 230 nxbsimplified structures, against NextBrain, MRIxFields 7T

**e004** = `e004_nxbsimplified-csf_synth-fixed-nxb18_resencM`, **e005** = `e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM`.
Both are nnU-Net ResEnc M fold 0 trained on the same synthetic label maps (`nxb-5subj-csf`) and the same 233-label
space nxbsimplified-csf; only the synthetic images differ: e004's from the **nxb18** intensity tree, e005's from the
**nxbsimplified** tree (every base structure its own intensity). Raw predictions (`predictions/mrixfields/hemis_fold0`)
against NextBrain native simplified (same step as the training labels), on the 230 structures (all labels except
background, CSF 24, ventricles 50), paired case by case (460 cases, **7T only**). Δ = e004 − e005. Written 2026-12-08;
the same pair merged to nxb18 (16 structures): `../../nxb16/e004_hemis_vs_e005_hemis/`.

Inputs: `experiments/nnunet/e004_nxbsimplified-csf_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0/results/`
and `experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM/evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0/results/`
(`per-case.csv`, `confusion_7T.npz`).
Commands: `run.sh` → leaf script `compare_nxbsimplified.py` → `results/compare_nxbsimplified_*.csv` (per case,
per structure with BH-FDR q, per P / R group, per size group, per nxb18 region), `compare.log`, `meta.json`. It uses
`evaluation/code/compare.py`'s `paired` function unchanged, but pairs rows on the label value: the two evaluations name
611 / 846 differently (e004 `white_matter_of_hindbrain_611` / `_846`, e005 `white_matter_of_brainstem` /
`white_matter_of_cerebellum`), and `compare.py` would drop them. Figures: `python make_results_visual.py`, then execute
`results-visual.ipynb` (env `nxb`). Code used: `meta/code-snapshot/`.

## Mean Dice of the 230 structures vs NextBrain (paired)

| Contrast | n | e005 | e004 | Δ mean ± std | e004 better | Wilcoxon p | Δ merged to nxb18 (16 structures) |
|---|---|---|---|---|---|---|---|
| T1w | 255 | 0.236 | 0.252 | **+0.016 ± 0.007** | **98 %** | 3e-43 | +0.019 |
| FLAIR | 104 | 0.207 | 0.210 | +0.004 ± 0.007 | 71 % | 8e-8 | +0.014 |
| T2w | 101 | 0.210 | 0.216 | +0.006 ± 0.007 | 83 % | 4e-12 | +0.012 |

Cases worse with e004: 51 (FLAIR 30, T2w 16, T1w 5); after merging to nxb18 only 12.

## By structure size (per-case mean over the group's structures)

| Size group (n structures) | T1w e005 → e004 | FLAIR | T2w | structures better / worse with e004 (T1w, FLAIR, T2w) |
|---|---|---|---|---|
| < 0.064 mL (124) | 0.123 → 0.139 | 0.099 → 0.103 | 0.092 → 0.096 | 80/40, 62/57, 65/52 |
| 0.064–0.64 mL (74) | 0.302 → 0.319 | 0.266 → 0.269 | 0.282 → 0.288 | 48/26, 38/36, 38/36 |
| > 0.64 mL (32) | 0.517 → 0.533 | 0.481 → 0.489 | 0.494 → 0.501 | 19/13, 16/16, 19/13 |

Structures with BH q < 0.05, better / worse with e004: T1w 128 / 67, FLAIR 89 / 83, T2w 87 / 69 (of 230). Same sign and
q < 0.05 in all three contrasts: 54 better, 33 worse.

## By nxb18 region (Δ of the per-case mean over the region's fine structures; T1w / FLAIR / T2w)

| Region (n structures) | Δ | | Region | Δ |
|---|---|---|---|---|
| White hypothalamus (7) | +0.049 / +0.036 / +0.028 | | Gray Thalamus (29) | +0.012 / −0.004 / +0.002 |
| White Brainstem nuclei (8) | +0.026 / +0.041 / +0.047 | | White Thalamus (37) | +0.016 / −0.014 / −0.005 |
| Gray Brainstem nuclei (14) | +0.027 / +0.023 / +0.029 | | Gray Matter (66) | +0.010 / +0.001 / +0.005 |
| White Matter (9) | +0.024 / +0.025 / +0.021 | | Hippocampal WM (11) | +0.008 / −0.018 / −0.019 |
| Gray hypothalamus (25) | +0.023 / +0.022 / +0.012 | | Caudate + Accumbens (5) | −0.013 / +0.007 / −0.015 |
| Pallidum (2) | +0.017 / +0.038 / +0.006 | | Putamen (4) | −0.023 / +0.009 / +0.005 |
| Cerebellum GM (2) | +0.009 / +0.011 / +0.016 | | Cerebellum WM (1) | −0.004 / −0.027 / −0.021 |
| Cerebellar Other (4) | +0.083 / −0.034 / −0.002 | | SN + STN + RN (6) | −0.003 / +0.008 / −0.008 |

## Structures that change most (> 0.064 mL, mean Δ over the 3 contrasts)

- **Gains:** periaqueductal gray +0.22 (0.30–0.33 → 0.50–0.59), midbrain +0.12, superior cerebellar peduncle +0.09,
  alveus +0.08, anterior commissure +0.07, uncal subiculum +0.07, posterior lateral hypothalamic area +0.07, central
  nucleus of the inferior colliculus +0.06, lateral dorsal thalamic nucleus +0.06, posterior hypothalamic nucleus +0.05.
- **Losses:** stratum lacunosum-moleculare of uncal CA1 −0.11 and of caudal CA1 −0.08, parafascicular and medial
  centromedian thalamic nuclei −0.05, periventricular thalamic area −0.04, claustrum −0.04 (−0.08 on T1w),
  anteroventral thalamic nucleus −0.04, amygdaloid complex −0.04; red nucleus −0.14 on T2w, dentate nucleus −0.11 on FLAIR.

## Where the errors go (`confusion_7T.npz` of both; mean over structures, T1w / FLAIR / T2w)

| % of NextBrain voxels | e005 | e004 |
|---|---|---|
| same label | 29.7 / 25.4 / 25.5 | 30.8 / 25.3 / 25.4 |
| another structure of the same nxb18 region | 29.8 / 29.1 / 27.5 | 29.4 / 28.5 / 26.6 |
| another nxb18 region | 34.9 / 38.7 / 40.6 | 34.2 / 38.7 / 40.4 |
| same label, volume-weighted | 84.3 / 75.2 / 77.7 | 84.5 / 75.2 / 77.8 |

The definition mismatches with NextBrain are the same in both (they come from the shared training label maps):
NextBrain `pons` → `pontine_nucleus` 64–73 %, SN compact → reticular 41–55 %.

## Findings

1. **e004 is better on the fine labels too, but clearly only on T1w** (+0.016, 98 % of the cases, every size group).
   On FLAIR / T2w the gain is +0.004 / +0.006 and 17–29 % of the cases are worse: most of the merged-nxb18 gain on
   those contrasts does not come from better fine parcellation.
2. **The models differ structure by structure much more than in the mean**: on each contrast 156–195 of the 230
   structures change significantly (q < 0.05), in both directions.
3. **Consistent e004 gains: the brainstem and the hypothalamus** (periaqueductal gray +0.22, midbrain +0.12, superior
   cerebellar peduncle, hypothalamic nuclei; 22 of the 54 consistently better structures, 3 of the 33 worse), plus the
   WM tracts (anterior commissure, alveus). These match the merged-nxb18 gains (gray brainstem nuclei, hypothalamus).
4. **Consistent e004 losses: thin hippocampal strata (lacunosum-moleculare), small medial thalamic nuclei,
   claustrum / amygdala, cerebellum WM, caudate / putamen on T1w.**
5. **Error structure and definition mismatches are unchanged** (same-label / same-region / other-region split within
   ~1 point; pons → pontine nucleus in both). The image tree changes which fine nuclei are found, not the kind of error.

## Caveats
- Fold 0 only, 7T only; run-to-run training variation is also in Δ (no second fold or seed).
- The per-case mean weighs every structure equally, so it is dominated by the 124 structures < 0.064 mL; NextBrain's
  own fine labels without image contrast are uncertain (atlas registration).
- NextBrain has no CSF / ventricles; the per-structure Dice of a structure absent in both NextBrain and a prediction
  is undefined and left out (as in the evaluations).
- The image figures simplify the NextBrain native segmentation on the fly with the current `libraries/nxb_mappings`
  (the evaluations used the version of 2026-12-03 / 05; the only change, the `50 -> 0` entry, has no effect: NextBrain
  has no label 50).

# e004 fold0 vs e005 fold0 on the 231 nxbsimplified structures, against the NextBrain manual labels of the 5 ex vivo hemispheres

**e004** = `e004_nxbsimplified-csf_synth-fixed-nxb18_resencM`, **e005** = `e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM`.
Both are nnU-Net ResEnc M fold 0 trained on the same synthetic label maps (`nxb-5subj-csf`) and the same 233-label
space nxbsimplified-csf; only the synthetic images differ: e004's from the **nxb18** intensity tree, e005's from the
**nxbsimplified** tree (every base structure its own intensity). Raw predictions on the 5 ex vivo hemisphere images
(`predictions/nextbrain_5cases/fold0`; 0.2 mm images, network at 0.4 mm, labels back to 0.2 mm by nearest neighbour)
against the NextBrain manual labels converted to nxbsimplified (`data/real/nextbrain_5cases/gt/nextbrain_manual/nxbsimplififed`),
on 231 structures (all labels except background and CSF 24; the ventricles are in the reference), paired case by case
(5 cases). Written 2026-12-10; the same pair on MRIxFields 7T: `../../../mrixfields/nxbsimplififed/e004_hemis_vs_e005_hemis/`.
The folder name follows that one; here the images are already hemispheres, so nothing was split or merged.

**Sign convention: Δ = Dice(e004) − Dice(e005).** Δ < 0 means e005 has the higher Dice, Δ > 0 means e004 has it.
In the text, "e005 higher" / "e004 higher" always names the model with the higher Dice. CSV columns:
`dice_diff`, `dice_diff_mean` = Dice(e004) − Dice(e005); `pct_cases_improved` = % of cases with e004 higher;
`n_structures_e004_higher` / `n_structures_e005_higher`, `n_cases_e004_higher` as named.

**The training label maps come from these 5 subjects:** fold 0 held out case-1 (template 0); the label maps of
case-2 … case-5 were in the training set of both models (their real images were not).

Inputs: `experiments/nnunet/e004_nxbsimplified-csf_synth-fixed-nxb18_resencM/evaluation/nextbrain_5cases/nextbrain_nxbsimplified/fold0/results/`
and `experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM/evaluation/nextbrain_5cases/nextbrain_nxbsimplified/fold0/results/`
(`per-case.csv`, `confusion.npz`).
Commands: `run.sh` → leaf script `compare_nxbsimplified.py` (from the MRIxFields one; tests over structures, since 5
cases are too few for compare.py's per-structure Wilcoxon over cases; group = held-out / training templates) →
`results/compare_nxbsimplified_*.csv` (per case, per structure, per group, per size group, per nxb18 region),
`compare.log`, `meta.json`. Figures: `python make_results_visual.py`, then execute `results-visual.ipynb` (env `nxb`).
Code used: `meta/code-snapshot/`.

## Mean Dice of the 231 structures vs the manual reference (paired)

| case | Dice e005 | Dice e004 | Δ = e004 − e005 | higher Dice |
|---|---|---|---|---|
| case-1 (held out) | 0.262 | 0.246 | −0.015 | e005 |
| case-2 | 0.358 | 0.320 | −0.039 | e005 |
| case-3 | 0.349 | 0.312 | −0.037 | e005 |
| case-4 | 0.294 | 0.267 | −0.027 | e005 |
| case-5 | 0.278 | 0.253 | −0.024 | e005 |
| mean | 0.308 | 0.279 | −0.029 | e005 |

e005 has the higher Dice on all 5 cases. Per structure (mean over the 5 cases): e005 higher on 174 structures, e004
higher on 56 (Wilcoxon over structures p 2e-19); the same model higher on all 5 cases: e005 on 30 structures, e004 on 5.
On MRIxFields 7T against automatic NextBrain the same pair went the other way (there e004 higher by 0.004 to 0.016).

## By structure size (per-case mean over the group's structures)

| Size group (n structures) | Dice e005 vs e004, all 5 cases | structures e005 higher / e004 higher | Δ held-out case | Δ 4 training templates |
|---|---|---|---|---|
| < 0.064 mL (129) | 0.184 vs 0.153 | 93 / 35 | −0.012 | −0.035 |
| 0.064–0.64 mL (84) | 0.429 vs 0.400 | 68 / 16 | −0.023 | −0.030 |
| > 0.64 mL (18) | 0.637 vs 0.621 | 13 / 5 | −0.009 | −0.018 |

e005 has the higher Dice in every size group, on every case; its advantage is smaller on the held-out case.

## By nxb18 region (Δ = Dice(e004) − Dice(e005) of the per-case mean over the region's fine structures; all cases / held-out case)

| Region (n structures) | Δ | higher Dice | | Region | Δ | higher Dice |
|---|---|---|---|---|---|---|
| Cerebellar Other (4) | +0.152 / +0.298 | e004 | | White hypothalamus (7) | −0.037 / −0.074 | e005 |
| Ventricles (1) | +0.016 / −0.014 | e004 (e005 on case-1) | | White Thalamus (37) | −0.040 / −0.019 | e005 |
| White Matter (9) | +0.010 / +0.042 | e004 | | Gray Thalamus (29) | −0.044 / −0.042 | e005 |
| Pallidum, putamen, caudate, cerebellum | −0.010 to +0.002 | ≈ equal | | Hippocampal WM (11) | −0.086 / −0.043 | e005 |
| Gray Matter (66) | −0.023 / −0.006 | e005 | | SN + STN + RN (6) | −0.129 / −0.093 | e005 |
| Gray Brainstem nuclei (14) | −0.028 / −0.033 | e005 | | Gray hypothalamus (25) | −0.020 / −0.029 | e005 |

## Structures with the largest differences (> 0.064 mL, mean over the 5 cases; Dice e005 vs e004)

- **e004 higher:** dentate nucleus 0.278 vs 0.514 (e005 puts 78 % of it in cerebellar WM), stria terminalis 0.214 vs
  0.399, facial nucleus 0.260 vs 0.388 (but e005 higher on case-1), bed nucleus of the stria terminalis 0.391 vs 0.471,
  anteroventral thalamic nucleus 0.437 vs 0.495.
- **e005 higher:** lateroventral STh 0.641 vs 0.465, ventral medial thalamic nucleus 0.378 vs 0.226, stratum oriens of
  rostral CA1 0.177 vs 0.057, stratum lacunosum-moleculare of uncal CA1 0.386 vs 0.266, SN reticular 0.442 vs 0.336,
  SN compact 0.299 vs 0.196, central nucleus of the inferior colliculus 0.536 vs 0.434, tail of caudate 0.505 vs 0.407.

## Where the errors go (`confusion.npz` of both)

| % of reference voxels | e005 | e004 |
|---|---|---|
| same label, mean over structures | 31.4 | 28.2 |
| another structure of the same nxb18 region | 26.1 | 25.7 |
| another nxb18 region | 28.0 | 30.5 |
| CSF, mean over structures / volume-weighted | 1.2 / 6.6 | 2.0 / 10.0 |
| same label, volume-weighted | 75.7 | 72.4 |

e004 predicts more CSF than e005 (353 vs 248 mL over the 5 cases), mostly in sulci the reference labels as cortex.

## Findings

1. **On the ex vivo images with manual labels, e005 (nxbsimplified-tree images) has a higher Dice than e004
   (nxb18-tree images)** on every case, in every size group and in most regions (e005 higher on 174 of 231
   structures). On MRIxFields 7T vs automatic NextBrain, e004 had the higher Dice.
2. **e005's advantage over e004 is about half as large on the held-out case-1** (0.015) as on the training templates
   (0.024 to 0.039). Those share their label maps with the training set, so part of e005's advantage there may be a
   closer fit to those exact label maps; on case-1 e005 is still higher in every size group (by 0.009 to 0.023).
3. **Where e005 is higher: the deep fine nuclei** (SN / STN / red nucleus, thalamic nuclei, hippocampal strata,
   hypothalamus, inferior colliculus). **Where e004 is higher:** the dentate nucleus (which e005 labels as cerebellar
   WM) and the stria terminalis.
4. **e004 predicts 43 % more CSF than e005** on the ex vivo images, at the expense of cortex.
5. Both models agree with this manual reference on the pons (right on 51 % with e004, 55 % with e005): the pons /
   pontine-nucleus swap seen on MRIxFields comes from automatic NextBrain there, not from the models.

## Caveats
- 5 cases, fold 0 only; only case-1 is a fair test. No test over cases is possible; the Wilcoxon p-values are over
  structures (not independent; they say the difference is consistent across structures, not across subjects).
- One image type (ex vivo MRI, 0.2 mm); the MRIxFields comparison is in vivo 7T. Run-to-run training variation is also in Δ.
- The reference was converted to nxbsimplified with `nxb_label_filling.py` (some filled borders are not manual).

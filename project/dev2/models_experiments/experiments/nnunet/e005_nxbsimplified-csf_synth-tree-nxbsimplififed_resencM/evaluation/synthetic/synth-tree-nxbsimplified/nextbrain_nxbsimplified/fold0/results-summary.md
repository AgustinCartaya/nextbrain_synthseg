# e005 (fold0) on synthetic case-0 images vs their GT, 232 nxbsimplified-csf structures — evaluation summary

2026-12-10. **Prediction:** e005 fold 0 on synthetic images of `data/synthetic/nxb-5subj-csf/nxbsimplified/v0`
(= e005's own training data) generated from **template 0 = case-1**, which fold 0 holds out: these images are part of
e005's fold-0 validation set. `predictions/synthetic/synth-tree-nxbsimplified/fold0/<set>/` = links to the nnU-Net validation export
(`train/nnUNet_results/.../fold_0/validation`, checkpoint_final, mirroring), label indices, 0.4 mm.

**Sets** (CSVs `predictions/synthetic/synth-tree-nxbsimplified/case-0_<set>.csv`, chosen by the number of intensity classes of the image,
`len(plan.tree.class_names)`, which falls with the acquisition resolution):

| set | images | intensity classes | resolution (mm, largest spacing) | generator contrasts |
|---|---|---|---|---|
| all_gaussians | 31 | 201–233 (almost one Gaussian per structure) | 0.40–0.56 | T1 11, T2 12, PD 4, FLAIR 4 |
| 20l_gaussians | 35 | 12–14 | 2.24–2.98 | T1 8, T2 9, PD 9, FLAIR 9 |

**Reference:** `labels/nxbsimplified-csf/<id>.nii.gz` of the data (indices, same grid). Scored: 232 structures =
every label but background, including CSF (24) and ventricles (50), which the synthetic GT has.
Check: the per-label Dice equals nnU-Net's `validation/summary.json` (max difference 1e-16 on 2 images).

Commands: `run.sh` → leaf script `evaluate_synthetic.py` (same file in e004) → `results/` (evalcommon tables with
`contrast` = set and `field` = generator contrast, `summary_size-group.csv`, `confusion.npz` per set), `eval.log`,
`meta.json`. Figures: `python make_results_visual.py`, then execute `results-visual.ipynb` (env `nxb`).
Code used: `meta/code-snapshot/` (incl. the two CSVs). Same images, e004: `e004_.../evaluation/synthetic/synth-tree-nxbsimplified/nextbrain_nxbsimplified/fold0`.

## 1. Mean Dice over the 232 structures

| set | Dice (mean ± std over images) | min–max | e004, same images |
|---|---|---|---|
| all_gaussians | **0.338** ± 0.014 | 0.306–0.363 | 0.297 |
| 20l_gaussians | **0.313** ± 0.018 | 0.276–0.347 | 0.276 |

The all_gaussians images have the higher Dice (+0.025); e005's Dice is higher than e004's on both sets. The generator
contrast matters little (all_gaussians 0.328–0.342, 20l_gaussians 0.308–0.316).

## 2. By structure size (`summary_size-group.csv`)

| Size (mean reference volume) | all_gaussians: n / Dice / Dice < 0.1 | 20l_gaussians: n / Dice / Dice < 0.1 |
|---|---|---|
| < 0.064 mL | 143 / 0.213 / 50 | 141 / 0.187 / 53 |
| 0.064–0.64 mL | 71 / 0.491 / 0 | 72 / 0.457 / 0 |
| > 0.64 mL | 18 / 0.728 / 0 | 19 / 0.694 / 0 |

Dice follows size (r between log volume and Dice 0.78 / 0.79).

## 3. Structures and regions (all_gaussians; 20l_gaussians in the notebook)

- Best: forebrain WM 0.946, cortex 0.943, putamen 0.943, head of caudate 0.896, ventricles 0.881, internal pallidum
  0.866, pontine nucleus 0.843, external pallidum 0.837, cerebellar WM 0.810, CSF 0.794.
- Worst (> 0.064 mL): thin hippocampal strata (0.17–0.23), small pulvinar / central lateral nuclei (0.26), granular
  layer of the cerebellar cortex 0.272 (18.3 mL), fornix 0.278.
- nxb18 regions: ventricles 0.881, pallidum 0.852, cerebellum WM 0.810, CSF 0.794 … gray matter (fine) 0.256,
  hippocampal WM 0.196.

## 4. Where the errors go (`confusion.npz`)

| % of reference voxels | same label | same nxb18 region | other region | background |
|---|---|---|---|---|
| all_gaussians, volume-weighted | 88.6 | 3.5 | 7.4 | 0.5 |
| all_gaussians, mean over structures | 37.2 | 31.2 | 29.6 | 2.1 |
| 20l_gaussians, volume-weighted | 84.8 | 3.6 | 10.6 | 1.0 |
| 20l_gaussians, mean over structures | 34.4 | 31.1 | 31.8 | 2.6 |

Cerebellar granular layer → molecular layer 67 %; dentate nucleus → cerebellar WM 31 %; pons → pontine nucleus 17 %.

## 5. Ventricles and CSF

| | all_gaussians | 20l_gaussians |
|---|---|---|
| ventricles Dice | 0.881 (0.45–0.96) | 0.806 (0.41–0.94) |
| CSF Dice | 0.794 (0.55–0.94) | 0.658 (0.32–0.86) |

## 6. all_gaussians vs 20l_gaussians

191 / 232 structures have a higher Dice on all_gaussians (mean +0.026). Largest gaps: CSF +0.136, deep cerebellar
nuclei (cerebellar other) +0.084, ventricles +0.076, putamen +0.065, pallidum +0.060. Cortex, hippocampus and thalamus
change least (+0.01–0.03).

## Caveats

- One template (case-1) only, fold 0 only; the images of a set share the label map and differ by deformation,
  contrast, resolution, bias and noise, so the std over images is not a between-subject spread.
- Synthetic images from e005's own generator: an upper bound, not a test on real data.
- The two sets differ in resolution as well as in the number of intensity classes (both come from the resolution in
  the generator), so their gap cannot be put on either alone.
- Mean absolute relative volume error (~170 %) is driven by structures of a few voxels; not reported as a result.

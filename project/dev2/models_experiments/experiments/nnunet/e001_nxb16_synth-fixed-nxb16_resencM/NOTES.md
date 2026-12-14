# e001_nxb16_synth-fixed-nxb16_resencM

nnU-Net ResEnc M, 16 nxb16 structures, 1000 synthetic images of `nxb-5subj/nxb16/v0`.

## Results
- Cross-validation (synthetic, held-out template): mean Dice **0.829** (folds 0.814 0.832 0.844 0.823 0.831);
  postprocessing (largest component of pallidum, gray hypothalamus) +0.00004, not used on MRIxFields.
- MRIxFields vs NextBrain (`evaluation/mrixfields/nextbrain_nxb16/complete_ens5/results-summary.md`):
  mean Dice of the 16 structures T1w 3T 0.628 / 7T 0.641, FLAIR 3T 0.611 / 7T 0.594, T2w 3T 0.505 / 7T 0.508.
- Hemispheres, fold 0 (`.../hemis_fold0/results-summary.md`): see there; caveat 1 fold vs 5.

## Predictions / evaluations
| variant | what |
|---|---|
| `predictions/mrixfields/complete_ens5` | whole images, 5-fold ensemble, no postprocessing |
| `predictions/mrixfields/hemis_fold0` | each hemisphere predicted with fold 0, merged (`_work/` = split predictions + input links) |

## History
Before 2026-11-26: `models_training/fixed_tree_training/models/nxb16`. Rules and procedures of this
folder: `../../../ORGANIZATION.md`.
2026-12-10: renamed `e001_nxb16_resencM` -> `e001_nxb16_synth-fixed-nxb16_resencM` (folder + `exp_id`; `synth-fixed-nxb16` = synthetic images from the fixed nxb16
intensity tree, as for e004 `synth-fixed-nxb18` / e005 `synth-tree-nxbsimplififed`). Old name replaced in every run script,
summary, notes file and registry row that used it (incl. `registry/experiments.csv`, README / ORGANIZATION tables, shared-code usage
examples, studies/ and synthseg_like/ paths); history files (logs, meta.json, meta/code-snapshot, nnU-Net outputs) keep
the old name. Symlinks are relative at the same depth: unaffected.

## Original notes (verbatim copies)
- `notes/claude_session_to_run_this_and_train.txt`
- `notes/evaluation_TODO.txt`
- `notes/evaluation_claude.txt`
- `notes/predictions_emis_TODO.txt`

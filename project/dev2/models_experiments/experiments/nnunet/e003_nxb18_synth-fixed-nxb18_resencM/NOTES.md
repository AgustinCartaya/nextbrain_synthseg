# e003_nxb18_synth-fixed-nxb18_resencM

nnU-Net ResEnc M, nxb18 = 16 nxb16 structures + ventricles (17) + CSF (18), 1000 synthetic images of
`nxb-5subj-csf/nxb18/v0` (label maps with ventricles and CSF). Parent: e001 (same recipe).

## Results
- Cross-validation: mean Dice 0.822 (18 labels; folds 0.809 0.826 0.838 0.816 0.820), 0.819 on the 16
  nxb16 labels; ventricles 0.926, CSF 0.766. Not the same images as e001's CV.
- MRIxFields vs NextBrain, 16 shared structures, paired with e001 (948 cases):

  | | T1w 3T | T1w 7T | FLAIR 3T | FLAIR 7T | T2w 3T | T2w 7T |
  |---|---|---|---|---|---|---|
  | e001 nxb16 | 0.628 | 0.641 | 0.611 | 0.594 | 0.505 | 0.508 |
  | **e003 nxb18** | **0.641** | **0.643** | **0.606** | **0.602** | **0.602** | **0.589** |
  | cases improved | 91 % | 64 % | 50 % | 71 % | 100 % | 100 % |

  (`../../../evaluation/mrixfields/nxb16/e003_vs_e001/`, the four e001 / e003 methods ranked)
- Ventricles / CSF vs SuperSynth: ventricles 0.86-0.87 (T1w), 0.81-0.83 (T2w), 0.74-0.80 (FLAIR); CSF
  0.63-0.71 (definition mismatch). Fixes the T2w ventricle filling of nxb16; FLAIR 3T `sub-P*` worse
  in the brainstem (study `../../../studies/2026-11_nxb18-brainstem-problem/`).
- Hemispheres fold 0 vs whole image 5 folds: +0.023 to +0.034 in every contrast/field, 947/948 cases
  better; FLAIR 3T sub-P* 0.568 -> 0.620. Caveat: 1 fold vs 5 and skull-stripped input
  (`evaluation/mrixfields/nextbrain_nxb18/_comparisons/hemis_fold0_vs_complete_ens5/`).

## History
Before 2026-11-26: `models_training/fixed_tree_training_csf/models/nxb18`. Rules and procedures of this
folder: `../../../ORGANIZATION.md`.
2026-12-10: renamed `e003_nxb18_resencM` -> `e003_nxb18_synth-fixed-nxb18_resencM` (folder + `exp_id`; `synth-fixed-nxb18` = synthetic images from the fixed nxb18
intensity tree, as for e004 `synth-fixed-nxb18` / e005 `synth-tree-nxbsimplififed`). Old name replaced in every run script,
summary, notes file and registry row that used it (incl. `registry/experiments.csv`, README / ORGANIZATION tables, shared-code usage
examples, studies/ and synthseg_like/ paths); history files (logs, meta.json, meta/code-snapshot, nnU-Net outputs) keep
the old name. Symlinks are relative at the same depth: unaffected.

## Original notes (verbatim copies)
- `notes/evaluation_TODO.txt`
- `notes/evaluation_emis_README.md`
- `notes/evaluation_emis_TODO.txt`

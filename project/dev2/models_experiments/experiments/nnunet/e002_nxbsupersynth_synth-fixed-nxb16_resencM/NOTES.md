# e002_nxbsupersynth_synth-fixed-nxb16_resencM

nnU-Net ResEnc M, 18 SuperSynth-like structures (right ids for both hemispheres), 1000 synthetic
images of `nxb-5subj/nxb16/v0`.

## Results
- MRIxFields vs SuperSynth (`evaluation/mrixfields/supersynth_nxbsupersynth/complete_ens5/results-summary.md`):
  mean Dice of the 18 structures T1w 3T 0.632 / 7T 0.632, FLAIR 3T 0.613 / 7T 0.587, T2w 3T 0.499.
  Low Dice means "disagrees with SuperSynth", not necessarily "wrong".

## History
Before 2026-11-26: `models_training/fixed_tree_training/models/nxbsupersynth`. Open point of the old
TODO: script to compare SuperSynth with the nxbsupersynth model.
2026-12-10: renamed `e002_nxbsupersynth_resencM` -> `e002_nxbsupersynth_synth-fixed-nxb16_resencM` (folder + `exp_id`; `synth-fixed-nxb16` = synthetic images from the fixed nxb16
intensity tree, as for e004 `synth-fixed-nxb18` / e005 `synth-tree-nxbsimplififed`). Old name replaced in every run script,
summary, notes file and registry row that used it (incl. `registry/experiments.csv`, README / ORGANIZATION tables, shared-code usage
examples, studies/ and synthseg_like/ paths); history files (logs, meta.json, meta/code-snapshot, nnU-Net outputs) keep
the old name. Symlinks are relative at the same depth: unaffected.

## Original notes (verbatim copies)
- `notes/claude.txt`

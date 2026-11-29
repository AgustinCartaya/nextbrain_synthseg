# e002_nxbsupersynth_resencM

nnU-Net ResEnc M, 18 SuperSynth-like structures (right ids for both hemispheres), 1000 synthetic
images of `nxb-5subj/nxb16/v0`.

## Results
- MRIxFields vs SuperSynth (`evaluation/mrixfields/supersynth_nxbsupersynth/complete_ens5/results-summary.md`):
  mean Dice of the 18 structures T1w 3T 0.632 / 7T 0.632, FLAIR 3T 0.613 / 7T 0.587, T2w 3T 0.499.
  Low Dice means "disagrees with SuperSynth", not necessarily "wrong".

## History
Before 2026-11-26: `models_training/fixed_tree_training/models/nxbsupersynth`. Open point of the old
TODO: script to compare SuperSynth with the nxbsupersynth model.

## Original notes (verbatim copies)
- `notes/claude.txt`

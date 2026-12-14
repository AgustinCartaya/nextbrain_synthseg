# e004_nxbsimplified-csf_synth-fixed-nxb18_resencM

nnU-Net ResEnc M on the same 1000 synthetic images as e003 (`nxb-5subj-csf/nxb18/v0`, intensity tree
nxb18), but trained on the full base label space **nxbsimplified-csf** (233 labels incl. background:
nxbsimplified + ventricles + CSF) instead of nxb18 (19). Parent: e003 (same recipe, only the GT changes).
Why: see whether the model can learn the fine NextBrain structures; the coarser spaces can be obtained
afterwards by merging (`simplified_trees_and_labels/nxbsimplified_csf_to_nxb18.py`).

Fold 0 only for now (`config.yaml: nnunet.folds`).

## How to run
Env `nnunet`: `bash run.sh [gpu]` (default GPU 2) = `code/01_preprocess.sh` (skipped if already done)
then `code/02_train.sh <this folder> 0 <gpu>`, detached; logs in `train/logs/`.
- nnU-Net dataset `Dataset002_nxbsimplified-csf` (data_id 002 of the data version, own nnU-Net roots in `train/`).
- Preprocessed images are links to `cache/nnunet-preprocessed/nxb-5subj-csf/nxb18/v0/nnUNetPlans_3d_fullres`
  (already filled by e003; preprocessing still writes them once in `train/` before `share_images.py` checks
  and replaces them by links). GT (`_seg.b2nd`) and `.pkl` are this experiment's own.

## Results (fold 0, 7T only, vs NextBrain = an automatic method; details in the evaluation leaves)
- Validation (synthetic, fold 0): mean foreground Dice 0.340 over the 232 labels (`train/.../fold_0/validation/summary.json`).
- `evaluation/mrixfields/nextbrain_nxb18/hemis_fold0` (merged to nxb18, 16 structures): Dice T1w 0.637, FLAIR 0.605,
  T2w 0.604. For context (not a paired comparison leaf), e003 hemis_fold0 at 7T: 0.668 / 0.636 / 0.620, so
  -0.031 / -0.031 / -0.016. The largest drops are cerebellar other (-0.16 / -0.20 / -0.02), the thalamus (-0.03 to -0.07),
  cerebellum WM / GM (-0.03 to -0.06) and white hypothalamus (-0.03 to -0.05); gray hypothalamus +0.04 on FLAIR / T2w.
- `evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0` (230 structures vs NextBrain native simplified): mean
  per-case Dice T1w 0.252, FLAIR 0.210, T2w 0.216. By size: < 0.064 mL 0.10-0.14, 0.064-0.64 mL 0.27-0.32,
  > 0.64 mL 0.49-0.53. Fine nuclei with contrast reach 0.6-0.8 (pallidum segments, accumbens core, amygdala
  nuclei, VA, pulvinar). About as many voxels go to a neighbour in the same nxb18 region as are right.
- Definition mismatches between the training labels and NextBrain on MRIxFields: `pons` vs `pontine_nucleus`
  (NextBrain pons -> pontine nucleus 71 %; the training labels have pontine > pons, NextBrain the reverse);
  cerebellar granular vs molecular layer (NextBrain salt-and-pepper, 38 / 40 mL; e004 8 / 63 mL); dentate nucleus
  -> cerebellar WM. These are the brainstem gray / white and cerebellar-other errors seen in nxb18 (also in e003).

## Things to watch
- 233 output channels: the planner's VRAM estimate counts them, so patch / batch size may be smaller
  than e003's (128x192x96, batch 2); check `train/nnUNet_preprocessed/.../nnUNetResEncUNetMPlans.json`.
  Epochs and the final validation export will be slower; no `--npz` (would be huge).
- No shared evaluation script handles nxbsimplified-csf (`evaluate_nextbrain.py` SPACES); E2 uses the leaf script
  `evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0/evaluate_nxbsimplified.py` (candidate for `evaluation/code/`).
- `evaluation/code/evaluate_nextbrain.py` still imports `libraries/new_nextbrain_utils` (moved to `libraries/nxb_mappings`
  on 2026-12-02); this experiment's E1 `run.sh` works around it with PYTHONPATH.

## To do outside this folder (not done: write access only here)
- Row in `registry/experiments.csv`: `e004_nxbsimplified-csf_synth-fixed-nxb18_resencM,nnunet,nxb-5subj-csf/nxb18/v0,5fold-by-template,nxbsimplified-csf,e003_nxb18_synth-fixed-nxb18_resencM,evaluated,,`
  (+ its `test_evaluations` column: `mrixfields/nextbrain_nxb18/hemis_fold0; mrixfields/nextbrain_nxbsimplified/hemis_fold0`).
- A paired e004-vs-e003 comparison leaf (`evaluation/mrixfields/nxb18/e004_vs_e003/`), if wanted.
- Row in the table of `experiments/nnunet/README.md` and in the inventory of `ORGANIZATION.md`.
- Name: renamed on 2026-12-10 (see History). Files written before that (logs, `meta.json`, `meta/code-snapshot/`,
  nnU-Net training logs / `debug.json`) still show the old name `e004_nxbsimplified_csf_resencM`.

## History
2026-11-30: folder, config, run.sh prepared (status planned).
2026-11-30: plan check (`train/logs/plan-check_*.log`): ResEnc M with 233 labels plans patch 112x144x80,
batch 2, 5 stages (e003: 128x192x96, batch 2, 6 stages); image fields identical, so the cache is shared.
2026-11-30 17:15: launched `nnUNet_def_n_proc=2 bash run.sh 2` (preprocess + fold 0 on GPU 2; 2 export
workers so the 233-class validation export does not exhaust RAM). Log `train/logs/run_2026-11-30_171526.log`.
2026-12-02: prepared (TODO.txt, clarified at its top) and queued to start after training + validation:
`predictions/mrixfields/hemis_fold0/run.sh` (7T, raw nxbsimplified-csf), `hemis_fold0_nxb18/run.sh`
(nxb18 preset + ventricles put back: the preset turns raw 50 into background, checked), evaluations
`evaluation/mrixfields/nextbrain_nxb18/hemis_fold0` (16 structures) and
`evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0` (230 structures vs NextBrain native simplified;
leaf script `evaluate_nxbsimplified.py`). Scripts tested on synthetic inputs (perfect prediction -> Dice 1).
2026-12-02 23:52: all 920 hemispheres predicted (GPU 2, NPP=3 NPS=4, ~10 h), but the merge failed:
`libraries/new_nextbrain_utils` was moved during the run (merge_emis.py -> `libraries/hemispheres/merge_hemis.py`,
identical; nxb_label_mapping.py -> `libraries/nxb_mappings/`, same YAML contents renamed, `nxb18` preset
commented out). Updated the paths in this experiment's scripts only: `map_nxb18.py` now gives
`mappings/nextbrain_to_nxb18.yaml` by path (no simplify step, so raw 50 -> 17 directly; re-checked on 2
training cases: 99.994 % equal to the official nxb18); E1 `run.sh` sets PYTHONPATH because the shared
`evaluation/code/evaluate_nextbrain.py` still imports from `new_nextbrain_utils` (needs fixing there).
Merge + mapping + P2/E1/E2 relaunched 23:59.
2026-12-03 00:08: 460 / 460 merged predictions, nxb18 mapping (460, all assertions passed), E1 and E2 done (no missing
cases). Leaves completed (summaries, what-we-see, executed notebooks, `meta/code-snapshot/`). Status -> evaluated.
Note: `hemis_fold0_nxb18/mapping.csv` column `ventricle_voxels_restored` is 0 everywhere since the YAML is now given by
path (no simplify step, nothing to restore).
2026-12-10: renamed `e004_nxbsimplified_csf_resencM` -> `e004_nxbsimplified-csf_synth-fixed-nxb18_resencM` (folder +
`exp_id`; `synth-fixed-nxb18` = synthetic images from the fixed nxb18 intensity tree, vs e005 `synth-tree-nxbsimplififed`).
Paths updated in the run scripts / texts of this folder, of the comparison folders `evaluation/{mrixfields/nxb16,
mrixfields/nxbsimplififed,nextbrain_5cases/nxbsimplififed}/e004_hemis_vs_e005_hemis`, of
`e006_nxb18_synth-fixed-nxb18-wb_resencM/.../complete_fold0/make_results_visual.py` and `registry/resume.txt`; history files (logs, meta.json,
meta/code-snapshot, nnU-Net outputs) left as written. All symlinks are relative at the same depth: unaffected.

# e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM

nnU-Net ResEnc M (same recipe as e003) on 1000 synthetic images made from the full base label maps
(`nxb-5subj-csf/nxbsimplified/v0`, intensity tree **nxbsimplified**: every base structure gets its own
intensity), learning the full label space **nxbsimplified-csf** (233 labels incl. background).
Parent: e003. Compared with e004 (same label space, images from the nxb18 intensity tree), only the
images change.

Fold 0 only for now (`config.yaml: nnunet.folds`).

## How to run
Env `nnunet`: `bash run.sh [gpu]` (default GPU 3) = `code/01_preprocess.sh` (skipped if already done)
then `code/02_train.sh <this folder> 0 <gpu>`, detached; logs in `train/logs/`.
- nnU-Net dataset `Dataset003_nxbsimplified-csf` (proposed data_id 003 = next free, own nnU-Net roots in `train/`).
- Data version: 1000 images, 1000 `labels/nxbsimplified-csf`, 1000 `meta/plans`, split
  `splits/5fold-by-template.json` (5 folds, 800 train / 200 val) all present (checked 2026-12-02).
- Preprocessed images: no store exists yet for this data version; `share_images.py` creates
  `cache/nnunet-preprocessed/nxb-5subj-csf/nxbsimplified/v0/nnUNetPlans_3d_fullres` and links the images back.
- `nnUNet_def_n_proc=2` by default (as e004 was launched) so the 233-class validation export fits in RAM.

## Results (fold 0, 7T only, vs NextBrain = an automatic method; details in the evaluation leaves)
- Validation (synthetic, fold 0): mean foreground Dice 0.323 over the 232 labels (e004: 0.340).
- `evaluation/mrixfields/nextbrain_nxb18/hemis_fold0` (merged to nxb18, 16 structures): Dice T1w 0.618, FLAIR 0.591,
  T2w 0.592. For context (not paired comparison leaves): e004 0.637 / 0.605 / 0.604, e003 hemis_fold0 at 7T
  0.668 / 0.636 / 0.620. Vs e004 the drops are in the small deep structures (gray brainstem nuclei −0.05 to −0.06,
  gray hypothalamus −0.04 to −0.05, hippocampal WM −0.06 on T1w, thalamus −0.03 / −0.04 on T1w); cerebellum WM
  +0.02 / +0.03 and cerebellar other +0.10 on FLAIR.
- `evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0` (230 structures vs NextBrain native simplified): mean
  per-case Dice T1w 0.236, FLAIR 0.207, T2w 0.210 (e004 0.252 / 0.210 / 0.216); every size group 0.003–0.017 below e004.
- The definition mismatches seen in e004 (pons vs pontine nucleus, cerebellar granular vs molecular layer, dentate ->
  cerebellar WM, SN compact -> reticular) are unchanged: they come from the training label maps, shared with e004.
- Conclusion for fold 0: synthesising the images from the full nxbsimplified tree (instead of the nxb18 tree) did not
  help on MRIxFields; it is slightly worse on both the fine and the merged labels, most on T1w.

## Things to watch
- 233 output channels: e004's plan with the same label space was patch 112x144x80, batch 2, 5 stages
  (e003: 128x192x96); check `train/nnUNet_preprocessed/.../nnUNetResEncUNetMPlans.json`.
- `label-spaces/nxbsimplified-csf.json` of this version has the same values as the one of
  `nxb18/v0` but different `names` (tree updated); predictions use values, so mapping is unaffected.
- No shared evaluation script handles nxbsimplified-csf (`evaluate_nextbrain.py` SPACES); E2 uses the leaf script
  `evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0/evaluate_nxbsimplified.py` (copied from e004).
- `evaluation/code/evaluate_nextbrain.py` still imports `libraries/new_nextbrain_utils` (moved to `libraries/nxb_mappings`);
  the E1 `run.sh` works around it with PYTHONPATH.
- `libraries/nxb_mappings/mappings/nextbrain_to_nxb18.yaml` was renamed `nxb_to_nxb18.yaml` (identical content, checked
  2026-12-05; remapping 2 e004 cases gives identical output). Scripts here use the new name.

## To do outside this folder (not done: write access only here and in cache/)
- **Required before `run.sh`** (env.sh checks it): row in `registry/datasets.csv`, e.g.
  `nxb-5subj-csf/nxbsimplified/v0,003,synthetic,nxb-5subj-csf,nxbsimplified,v0,nxbsimplified-csf,nxbsimplified-csf;nxb18,1000,generate-data/configs/nxb-5subj-csf_nxbsimplified_v0,done,"same label maps as nxb-5subj-csf/nxb18/v0, images synthesised from the full nxbsimplified-csf tree"`
- Data version `README.md` (`data/synthetic/nxb-5subj-csf/nxbsimplified/v0/`) is missing.
- Row in `registry/experiments.csv`: `e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM,nnunet,nxb-5subj-csf/nxbsimplified/v0,5fold-by-template,nxbsimplified-csf,e003_nxb18_synth-fixed-nxb18_resencM,evaluated,,`
  (+ `test_evaluations`: `mrixfields/nextbrain_nxb18/hemis_fold0; mrixfields/nextbrain_nxbsimplified/hemis_fold0`; e004 has no row either).
- Paired comparison leaves (e.g. `evaluation/mrixfields/nxb18/e005_vs_e004/`), if wanted.
- Row in the table of `experiments/nnunet/README.md` and in the inventory of `ORGANIZATION.md`.
- Name: renamed on 2026-12-10 (see History; `nxbsimplififed` typo kept as requested). Files written before that (logs,
  `meta.json`, `meta/code-snapshot/`, nnU-Net training logs / `debug.json`) still show the old name
  `e005_nxbsimplified-csf-from-nxbsimplififed-csf_resencM`.

## History
2026-12-02: folder, config, run.sh prepared (status planned).
2026-12-02 00:17: registry row of the data version added (data_id 003); launched `bash run.sh` (preprocess +
fold 0 on GPU 3, `nnUNet_def_n_proc=2`). Log `train/logs/run_2026-12-02_001712.log`.
2026-12-02 23:33: training + validation done (mean validation Dice 0.323 over the 232 labels; e004: 0.340).
2026-12-04 23:53: predictions and evaluations as for e004 (scripts copied from e004, paths changed; label names from
this data version's `label-spaces/nxbsimplified-csf.json`, which names 611 / 846 white matter of brainstem / cerebellum):
`predictions/mrixfields/hemis_fold0` (7T, raw values, GPU 3, NPP=3 NPS=4), `hemis_fold0_nxb18`, then evaluations
`evaluation/mrixfields/nextbrain_nxb18/hemis_fold0` (16 structures) and `.../nextbrain_nxbsimplified/hemis_fold0` (230).
2026-12-05 10:00: 920 hemispheres predicted (23:53 -> 09:50, GPU 3), 460 merged. The nxb18 mapping first failed: the
nxb18 YAML had been renamed (`nextbrain_to_nxb18.yaml` -> `nxb_to_nxb18.yaml`, identical); path updated, rerun. Also
`labels_to_remove_for_nxbsimplififed.yaml` lost its `50 -> 0` entry (2026-12-03); no effect on E2 (NextBrain has no 50,
checked). Mapping (460) and E1 / E2 done, no missing cases. Leaves completed (summaries, what-we-see, executed notebooks,
`meta/code-snapshot/`). Status -> evaluated.
2026-12-10: renamed `e005_nxbsimplified-csf-from-nxbsimplififed-csf_resencM` ->
`e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM` (folder + `exp_id`; `synth-tree-nxbsimplififed` = synthetic
images from the nxbsimplified intensity tree, vs e004 `synth-fixed-nxb18`). Paths updated in the run scripts / texts of
this folder, of the comparison folders `evaluation/{mrixfields/nxb16,mrixfields/nxbsimplififed,nextbrain_5cases/nxbsimplififed}/e004_hemis_vs_e005_hemis`
and `registry/resume.txt`; history files (logs, meta.json, meta/code-snapshot, nnU-Net outputs) left as written. All
symlinks are relative at the same depth: unaffected.

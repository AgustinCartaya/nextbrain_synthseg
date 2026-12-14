# e006_nxb18_synth-fixed-nxb18-wb_resencM

nnU-Net ResEnc M (same recipe as e003: 3d_fullres, label space **nxb18** = nxb16 + ventricles 17 + CSF 18)
on 1000 synthetic images made from the **whole-brain** label maps of the new `gt_labels_5_cases` pipeline
(`data/synthetic/nxb-5subj-wb/nxb18/v0`, data_id 004, intensity tree nxb18). Parent: e003; only the
training data changes (new label maps / trees in `ontology/`, merge with the `nxb_mappings` preset `nxb18`).

Fold 0 only for now (`config.yaml: nnunet.folds`). Task: `TODO.txt`.

## How to run
Env `nnunet`: `bash run.sh [gpu]` (default: GPU with the most free memory) = `code/01_preprocess.sh`
(skipped if already done) then `code/02_train.sh <this folder> 0 <gpu>`, detached; logs in `train/logs/`.
- nnU-Net dataset `Dataset004_nxb18` (own nnU-Net roots in `train/`).
- Data version: 1000 images, 1000 `labels/nxb18`, 1000 `meta/plans`, split `splits/5fold-by-template.json`
  (5 folds, 800 train / 200 val; fold 0 = case-1 held out), checked 2026-12-08.
- Test set: the training images are whole brain, so predict whole images (`predict_testset.sh`, variant
  `complete_fold0`), **no hemisphere variant**.
- Preprocessed images: first experiment on this data version; `share_images.py` creates
  `cache/nnunet-preprocessed/nxb-5subj-wb/nxb18/v0/nnUNetPlans_3d_fullres` and links the images back.

## Results
- Validation (synthetic, fold 0 = case-1 held out, 200 images): mean foreground Dice **0.806** (e003 fold 0: 0.809,
  on other synthetic images, so only indicative). Lowest: hippocampal WM 0.482, cerebellar other 0.651, white
  hypothalamus 0.672; ventricles 0.864, CSF 0.743.
- MRIxFields **7T only** (3T not predicted / evaluated, user request), `complete_fold0` (whole image, fold 0); details
  in the evaluation leaves. References are automatic methods.
  - `evaluation/mrixfields/nextbrain_nxb18/complete_fold0` (16 structures vs NextBrain): Dice T1w **0.663**, FLAIR
    **0.631**, T2w **0.632**.
  - `evaluation/mrixfields/supersynth_ventricles-csf/complete_fold0`: ventricles 0.878 / 0.807 / 0.832, CSF 0.684 /
    0.562 / 0.663 (T1w / FLAIR / T2w).
  - For context (same 7T cases and references, no paired comparison leaf): e003 complete_ens5 0.643 / 0.602 / 0.589,
    e003 hemis_fold0 0.668 / 0.636 / 0.620. So one fold of e006 on the **whole image** is +0.02 to +0.04 above e003's
    whole-image 5-fold ensemble and within −0.005 / +0.012 of e003 on hemispheres. Vs e003 complete_ens5 the gains are
    in the deep / small structures (white hypothalamus +0.15 to +0.26, gray thalamus +0.05 to +0.11, gray brainstem
    nuclei +0.05 to +0.10, gray hypothalamus +0.03 to +0.15). Vs e003 hemis_fold0: gray hypothalamus +0.07 / +0.12 on
    FLAIR / T2w, cerebellar other −0.08 / −0.12 on T1w / FLAIR.
  - Ventricles / CSF vs SuperSynth, context: e003 complete_ens5 ventricles 0.864 / 0.744 / 0.813, CSF 0.685 / 0.632 /
    0.669; e003 hemis_fold0 0.885 / 0.789 / 0.820, CSF 0.655 / 0.561 / 0.650.
  - Unchanged problems: gray brainstem nuclei 3x NextBrain's volume (pons labeled gray), cerebellar other labeled
    cerebellum WM, hippocampal WM half GM.

## Things to watch
- `evaluate_nextbrain.py --exp` writes to `evaluation/<test_set>/nextbrain_nxb16/` (fixed GT_NAME) even for nxb18; the
  leaf `run.sh` passes explicit folders (and PYTHONPATH for the moved mapping library, as in e005).
- Name: renamed on 2026-12-10 (see History); older files (logs, meta.json, meta/code-snapshot) keep `e006_nxb18-wb_resncM`.
- The data version calls its identity level `nxbsimplified` (run.json), but it has 233 labels (with ventricles
  and CSF, same values as `nxbsimplified-csf`), not the 231 of `nxbsimplified` in `registry/label-spaces.csv`.

## History
2026-12-08: tree path typo fixed in `generate-data/configs/nxb-5subj-wb_nxb18_v0/generator.json`
(`nexsymplified_tree.json` -> `nxbsimplified_tree.json`); data version registered (data_id 004) and generated;
folder, config, run.sh prepared. 19 min generation on 4 GPUs. 03:33 `bash run.sh` (GPU 3): preprocessing (13 min; plan patch 112x160x128, batch 2, 6 stages; e003 had 128x192x96)
+ fold 0 training from 03:46 (~37 s/epoch, ~10.5 h for 1000 epochs). Status running.
2026-12-08 14:21: fold 0 finished (1000 epochs), validation export 15:18. Status trained. 15:19 prediction
`complete_fold0` launched on GPUs 0-3 (`predictions/mrixfields/complete_fold0/run.sh`); stopped at 15:22 on user
request (only 7T wanted; 20 FLAIR/3T intermediate files in `_work/` deleted, log `predict_20261208_151910.log` kept)
and relaunched at 15:23 with `--fields 7T` (460 images). Evaluations (7T): `nextbrain_nxb18/complete_fold0`,
`supersynth_ventricles-csf/complete_fold0`.
16:18 prediction finished (460 / 460). 16:18–16:40 evaluations (7T) + notebook. Status evaluated.
2026-12-10: renamed `e006_nxb18-wb_resncM` -> `e006_nxb18_synth-fixed-nxb18-wb_resencM` (folder + `exp_id`; naming rule of ORGANIZATION.md 3.1: label space `nxb18`, images from the fixed nxb18 intensity tree on whole-brain label maps = `synth-fixed-nxb18-wb`, `resnc` typo -> `resencM`). Old name replaced in run scripts, notes, README, registry and the e006_vs_e003_hemis comparison; history files keep it. Symlinks relative at the same depth: unaffected.

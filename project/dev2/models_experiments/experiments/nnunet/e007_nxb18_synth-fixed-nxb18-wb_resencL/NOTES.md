# e007_nxb18_synth-fixed-nxb18-wb_resencL

nnU-Net **ResEnc L, 3d_fullres, patch = whole image**: same data as e006 (`data/synthetic/nxb-5subj-wb/nxb18/v0`,
data_id 004, 1000 images, label space **nxb18**, split 5fold-by-template), but no patch sampling. Training sees the whole
image (each one padded to the patch), and inference on images up to that size is one sliding-window tile.
Parent: e006 (ResEnc M, patch 112x160x128, batch 2). Fold 0 only for now (`config.yaml: nnunet.folds`).

## Status / decision before training (2026-12-08)
Plan and data are ready; **training not launched**. At this size a step takes 21.5 s, so the default schedule
(`nnUNetTrainer`, 1000 epochs x 250 iterations) needs ~62 days on one H200. Choose first, then `bash run.sh`:
- a shorter schedule: set `nnunet.trainer` in `config.yaml` to one of nnU-Net's `training_length` variants
  (`nnUNetTrainer_100epochs` ~6 days, `_250epochs` ~16 days, `_500epochs` ~31 days; also 5/10/20/50/750), or
- a lighter network (e.g. ResEnc M features at the same whole-image patch): change `code/make_plan.py`, run
  `code/prepare.sh` again, and measure with `code/memtest.py`.

## Why a custom planner
nnU-Net's planners never give a whole-image patch: the starting patch is the 256^3-voxel-volume box clipped to the
**median** image shape, then shrunk until the estimated memory fits the target (8 GB M / 24 GB L). That gave e006
112x160x128. Even with an unlimited memory target the patch would be at most the median (358x489x401), smaller than the
largest images. `make_plan.py` subclasses `nnUNetPlannerResEncL`, lets it write a normal plan, then replaces the
3d_fullres patch with the largest image shape and recomputes the topology with nnU-Net's own
`get_pool_and_conv_props` (same rule the planner uses). The plan loads in nnU-Net's `PlansManager` (checked).

## Plan (`code/make_plan.py`, plans `nnUNetResEncUNetLWholeImagePlans`)
- Largest image after crop (fingerprint, 1000 cases): 378x504x423 (min 311x466x378, median 358x489x401), 0.4 mm iso.
- Patch 384x512x448 (largest shape rounded up to a multiple of 64), **batch 1**, 7 stages, strides 1,2,2,2,2,2,2,
  features 32-64-128-256-320-320-320, blocks 1-3-4-6-6-6-6 (ResEnc L rule), bottleneck 6x8x7.
- Everything else as nnUNetPlannerResEncL writes it (spacing, z-score, resampling). The data identifier is
  `nnUNetPlans_3d_fullres` as in e006, so the data is **not preprocessed again**.
- No 2d / 3d_lowres / cascade in the plans file. `batch_dice` false (the planner sets it so without lowres; batch 1 anyway).
- Other patch: `MAKE_PLAN_ARGS="--margin 16"` or `--patch Z Y X` (rounded up to 64).

## How to run
Env `nnunet`: `bash run.sh [gpu]`. It runs `code/prepare.sh` if not done yet (it was done on 2026-12-08), then the
shared `../code/02_train.sh <this folder> 0 <gpu>`, detached. Logs are in `train/logs/`. The GPU needs >= 130000 MiB free
(`MIN_FREE_MIB`), so a whole H200.
`code/prepare.sh` writes only in `train/`:
1. `../code/make_raw.py`: raw dataset (hard links to the data images, labelsTr symlink).
2. `code/reuse_preprocessed.py --fingerprint`: e006's `dataset_fingerprint.json` (same raw data, checked).
3. `code/make_plan.py`: the whole-image plan.
4. `code/reuse_preprocessed.py`: images become symlinks to the shared store
   `cache/nnunet-preprocessed/nxb-5subj-wb/nxb18/v0/nnUNetPlans_3d_fullres` (only read; the image plan is checked
   against the store's `image_plan.json` and e006's plan). `_seg.b2nd`, `.pkl` and `gt_segmentations/` are copied from
   e006 (copies, not links, so e006 can be cleaned up), 17 GB.
5. `../code/copy_split.py`: `splits_final.json`.

`code/prepare.sh` took 17 s on 2026-12-08 (1000 cases; fold 0 = 800 train / 200 val, case-1 held out).
Not run through `../code/01_preprocess.sh`, which would plan with a standard planner and preprocess again.
Outside this folder nothing was written. Side effect: the hard links of step 1 raise the link count of the data
images (`data/synthetic/nxb-5subj-wb/nxb18/v0/images/`); their content is unchanged (same as e006).

## GPU memory / speed (measured 2026-12-08, H200 NVL 140 GiB, torch 2.13, nnunetv2 2.8.1)
`code/memtest.py`: one ResEnc L forward + backward + SGD step on a random 1x1x384x512x448 input, AMP (fp16), batch 1.

| run | loss | allocator | 1st iteration | next iterations | peak memory |
|---|---|---|---|---|---|
| GPU 0 | mean of outputs (no real loss) | default | 24 s | 21.5 s | 112.2 GiB |
| GPU 0 | Dice+CE + deep supervision, cudnn.benchmark | default | 482 s | 38 s, 197 s (OOM-and-retry each step) | 120.3 GiB |
| GPU 2 | Dice+CE + deep supervision, cudnn.benchmark | `expandable_segments:True` | 451 s | **21.5 s** (steady, 5 iterations) | **120.3 GiB** |

- It fits only on a whole H200 (120 of 140 GiB), not on a smaller GPU or a shared one. `run.sh` refuses a GPU with
  less than 130000 MiB free.
- Without `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` the allocator fragments, runs out and retries every step.
  `run.sh` sets it.
- The first iteration (~450 s) is the cudnn benchmark (once per training run).
- nnU-Net's planner estimate for this patch was ~142 GB (its scale is fitted on small patches; the measured 120 GiB counts).
- Duration, GPU only, steady 21.5 s/iteration, 250 iterations per epoch = **~90 min per epoch**:

| trainer | epochs | GPU time |
|---|---|---|
| nnUNetTrainer (default) | 1000 | ~62 days |
| nnUNetTrainer_500epochs | 500 | ~31 days |
| nnUNetTrainer_250epochs | 250 | ~16 days |
| nnUNetTrainer_100epochs | 100 | ~6 days |

  Validation at the end, and any data-loading slowdown (CPU augmentation of ~88 M-voxel volumes), come on top.
  For comparison e006 (ResEnc M, 112x160x128, batch 2): ~37 s per epoch, ~10.5 h for 1000 epochs.

## Things to watch
- Test images larger than 384x512x448 (after crop, at 0.4 mm) are still predicted, but with several tiles.
- Augmentation runs on the CPU over ~88 M-voxel volumes (rotation enlarges the sampled region first), so data loading
  may limit the speed (`nnUNet_n_proc_DA`, 12 by default in env.sh).
- The `../README.md` table and `registry` are not updated: e007 was prepared with write access to this folder only.

## History
2026-12-08: folder, config, plan, preprocessed data (reused from e006), run.sh prepared; GPU memory/speed
measured (`code/memtest.py`), `expandable_segments` added to run.sh. Not trained yet (status planned): epoch count to decide.
2026-12-10: renamed `e007_nxb18-wb_resncL` -> `e007_nxb18_synth-fixed-nxb18-wb_resencL` (folder + `exp_id`; naming rule of ORGANIZATION.md 3.1: label space `nxb18`, images from the fixed nxb18 intensity tree on whole-brain label maps = `synth-fixed-nxb18-wb`, `resnc` typo -> `resencL`). Old name replaced in run scripts, notes, README, registry and the e006_vs_e003_hemis comparison; history files keep it. Symlinks relative at the same depth: unaffected.

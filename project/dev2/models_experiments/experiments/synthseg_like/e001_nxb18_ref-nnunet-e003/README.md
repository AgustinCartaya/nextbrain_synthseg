# e001_nxb18_ref-nnunet-e003

Plain PyTorch + MONAI re-implementation of nnU-Net `experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM` (ResEnc U-Net M,
3d_fullres, nnUNetTrainer), trained on `data/synthetic/nxb-5subj-csf/nxb18/v0`, split
`5fold-by-template` fold 0 (800 train / 200 val), 18 classes + background. Baseline for future
segmentation models: architecture, training loop, validation, checkpoints and evaluation are explicit code.

## Run

```bash
conda activate BrainST          # torch 2.13, monai 1.6, tensorboard, tqdm (nnunet / nxb envs lack monai)
python train.py                 # all settings in config.py; resumes from models/checkpoint_latest.pt
python evaluate.py --checkpoint checkpoint_best.pt   # optional: train.py already evaluates checkpoint_final.pt
tensorboard --logdir models/tensorboard
```

| file | content |
|---|---|
| `config.py` | every hyper-parameter (data, network, sampling, augmentation, optimizer, loss, inference) |
| `network.py` | `ResEncUNet` (nnU-Net `ResidualEncoderUNet` rebuilt from MONAI `Convolution` blocks) |
| `data.py` | data lists from the split file, preprocessing + augmentation as MONAI transforms |
| `train.py` | training loop, patch validation (pseudo-Dice), checkpoints, logging |
| `evaluate.py` | full-image sliding-window inference + Dice per class on the validation images |
| `training_reference/` | script used as a model for the code structure |

Output in `models/`: `training_config.json`, `training_log.txt`, `progress.csv`, `progress.png`, `tensorboard/`,
`checkpoint_{latest,best,final}.pt`, `evaluation/<checkpoint>/{predictions/, dice_per_case.csv, summary.json}`.

## Correspondence with nnU-Net e003

| | nnU-Net e003 | here |
|---|---|---|
| network | ResidualEncoderUNet, 6 stages [32..320], blocks [1,3,4,6,6,6], InstanceNorm, LeakyReLU, deep supervision | same layers, **101,953,855 parameters (identical)**, same He init + zero-init of the last norm in residual blocks |
| preprocessing | crop to non-zero bbox, z-score, spacing 0.4 mm (no resampling) | same (`CropForegroundd`, `NormalizeIntensityd`) |
| patch / batch | [128,192,96] (z,y,x), batch 2, 1 of 2 samples foreground-centered | [96,192,128] (x,y,z: nibabel order), batch 2, `foreground_prob` 0.5 |
| augmentation | rot ±30° p .2, scale (0.7,1.4) p .2, noise p .1, blur p .1, brightness p .15, contrast p .15, low-res p .125, gamma inv p .1, gamma p .3, mirror | same transforms and probabilities in MONAI |
| loss | Dice (batch, no bg) + CE, DS weights [8,4,2,1,0]/15 | MONAI `DiceCELoss` + `DeepSupervisionLoss`, same weights |
| optimizer | SGD 0.01, momentum 0.99 Nesterov, wd 3e-5, poly 0.9 per epoch, grad clip 12, AMP | same |
| schedule | 1000 epochs × 250 iterations, 50 val iterations | same |
| checkpoint best | EMA (0.9) of validation pseudo-Dice | same |
| final validation | sliding window, step 0.5, Gaussian, 8× mirroring | same (MONAI `sliding_window_inference`) |
| reference result fold 0 | mean Dice 0.809 (18 classes, 200 val images) | to be measured |

Known differences (small, on purpose for simplicity):
- MONAI Dice loss is `1 - Dice` and nnU-Net's is `-Dice`: logged losses are **+1 higher** (same gradients).
- Rotation and scaling are two interpolations (`RandRotated`, `RandZoomd`) instead of one; scaling, gamma
  and contrast factors are sampled uniformly (nnU-Net samples below/above 1 with 50 % each).
- Random patches stay inside the (padded) image; nnU-Net lets them stick out by up to half a patch.
- No `torch.compile` by default (`compile: True` in config.py enables it), cuDNN not deterministic.

Data loading reads the `.nii.gz` files directly (no preprocessed cache): ~1–2 s per sample per worker,
24 workers by default. With the 1 TB of RAM, `cache_rate` > 0 keeps preprocessed images in memory.

Verified without training (2026-11-29): parameter count, output shapes, one forward/backward pass with
real batches (peak 7.6 GB), patch validation, full-image inference (≈13 s per image with mirroring).
Not yet added to `registry/experiments.csv` (outside this folder).

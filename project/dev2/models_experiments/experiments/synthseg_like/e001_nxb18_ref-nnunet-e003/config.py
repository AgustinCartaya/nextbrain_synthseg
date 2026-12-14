"""All hyper-parameters of the experiment, in one place.

Values reproduce nnU-Net e003_nxb18_synth-fixed-nxb18_resencM (nnUNetResEncUNetMPlans, 3d_fullres, nnUNetTrainer),
taken from its plans.json and debug.json:
    experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/train/nnUNet_preprocessed/Dataset002_nxb18/nnUNetResEncUNetMPlans.json
    experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/train/nnUNet_results/.../fold_0/debug.json

AXIS ORDER: nnU-Net reads images with SimpleITK, whose arrays are (z, y, x). Here images are read
with nibabel (MONAI), whose arrays are (x, y, z). Every per-axis value copied from nnU-Net is therefore
REVERSED below (patch size, strides, initial patch size). nnU-Net value given in the comments.

train.py copies this dict to <output_dir>/training_config.json; evaluate.py reads that copy.
"""

import os

_DATA_ROOT = "/home/agustin/phd/synthseg_nextbrain/project/dev2/models_experiments/data/synthetic/nxb-5subj-csf/nxb18/v0"
_EXP_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG = {
    # ------------------------------------------------------------------ data
    "images_dir": os.path.join(_DATA_ROOT, "images"),
    "labels_dir": os.path.join(_DATA_ROOT, "labels", "nxb18"),
    "split_file": os.path.join(_DATA_ROOT, "splits", "5fold-by-template.json"),
    "label_space_file": os.path.join(_DATA_ROOT, "label-spaces", "nxb18.json"),  # class names
    "fold": 0,                  # split 0 = template case-1 held out (800 train / 200 val)
    "num_classes": 19,          # background + 18 structures

    # ------------------------------------------------------------------ output
    "output_dir": os.path.join(_EXP_DIR, "models"),

    # ------------------------------------------------------------------ network (ResEnc U-Net M)
    "network": {
        "in_channels": 1,
        "features_per_stage": [32, 64, 128, 256, 320, 320],
        "strides": [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]],  # nnU-Net last: [2, 2, 1]
        "kernel_size": 3,
        "n_blocks_per_stage": [1, 3, 4, 6, 6, 6],   # residual blocks per encoder stage
        "n_conv_per_stage_decoder": [1, 1, 1, 1, 1],
        "deep_supervision": True,
    },

    # ------------------------------------------------------------------ patches / sampling
    "patch_size": [96, 192, 128],           # nnU-Net: [128, 192, 96]
    # Larger patch cropped before rotation/scaling and center-cropped to patch_size afterwards, so the
    # rotated patch has no empty corners. Value computed with nnU-Net's get_patch_size().
    "initial_patch_size": [173, 252, 243],  # nnU-Net: [243, 252, 173]
    # nnU-Net oversample_foreground_percent=0.33 with batch_size=2 forces the LAST round(2*0.33)=1 sample
    # of every batch to be centered on a foreground class -> 1 of 2 samples = 0.5.
    "foreground_prob": 0.5,

    # ------------------------------------------------------------------ augmentation (nnU-Net default DA)
    "augmentation": {
        "rotation_prob": 0.2, "rotation_range_rad": 0.5235987755982988,  # +-30 deg, every axis
        "scaling_prob": 0.2, "zoom_range": [1 / 1.4, 1 / 0.7],           # nnU-Net scale (0.7, 1.4), isotropic
        "noise_prob": 0.1, "noise_std_max": 0.1,
        "blur_prob": 0.1, "blur_sigma": [0.5, 1.0],                      # nnU-Net p=0.2 x p_per_channel=0.5
        "brightness_prob": 0.15, "brightness_factor": 0.25,              # x U(0.75, 1.25)
        "contrast_prob": 0.15, "contrast_factor": 0.25,                  # around the mean, range preserved
        "lowres_prob": 0.125, "lowres_zoom": [0.5, 1.0],                 # nnU-Net p=0.25 x p_per_channel=0.5
        "gamma_inverted_prob": 0.1, "gamma_prob": 0.3, "gamma_range": [0.7, 1.5],
        "mirror_prob": 0.5,                                              # per axis, all 3 axes
    },

    # ------------------------------------------------------------------ optimization (nnUNetTrainer)
    "batch_size": 2,
    "num_epochs": 1000,
    "num_iterations_per_epoch": 250,
    "num_val_iterations_per_epoch": 50,
    "initial_lr": 0.01,
    "momentum": 0.99,               # SGD, Nesterov
    "weight_decay": 3e-5,
    "poly_lr_power": 0.9,           # lr = initial_lr * (1 - epoch / num_epochs) ** 0.9, stepped per epoch
    "grad_clip_norm": 12.0,
    "amp": True,
    "compile": False,               # nnU-Net uses torch.compile; off here for simplicity / portability

    # ------------------------------------------------------------------ loss (Dice + CE, deep supervision)
    "loss": {
        "lambda_dice": 1.0,
        "lambda_ce": 1.0,
        "batch_dice": True,
        "include_background": False,  # in the Dice term
        "smooth": 1e-5,
        # nnU-Net: 1/2**i per decoder level, lowest-resolution level set to 0, normalized to sum 1
        "deep_supervision_weights": [1.0, 0.5, 0.25, 0.125, 0.0],
    },

    # ------------------------------------------------------------------ checkpoints / validation
    "save_every": 50,               # epochs between checkpoint_latest.pt (used to resume)
    "ema_dice_alpha": 0.9,          # checkpoint_best.pt tracks EMA of the validation pseudo-Dice
    "resume": True,                 # resume from <output_dir>/checkpoint_latest.pt if it exists

    # ------------------------------------------------------------------ evaluation (sliding window)
    "evaluate_at_end": True,        # run evaluate.py on the validation images after training
    "inference": {
        "overlap": 0.5,             # nnU-Net tile_step_size 0.5
        "sigma_scale": 0.125,       # Gaussian importance weighting, sigma = 1/8 of the patch
        "mirroring": True,          # test-time augmentation: average logits over the 8 axis flips
        "sw_batch_size": 4,
    },

    # ------------------------------------------------------------------ system
    "seed": 42,
    "device": "cuda:0",
    "num_workers": 24,              # data-loading processes (training); validation uses half
    "cache_rate": 0.0,              # fraction of train images kept in RAM after loading (~0.2 GB each)
}

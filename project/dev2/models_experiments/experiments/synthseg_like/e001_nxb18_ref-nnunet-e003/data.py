"""Data lists, preprocessing and augmentation (MONAI), reproducing nnU-Net 3d_fullres + nnUNetTrainer.

Preprocessing (nnU-Net DefaultPreprocessor; images are already 0.4 mm, the target spacing):
    crop to the bounding box of the non-zero image -> z-score normalization over the cropped image.

Patch sampling (nnUNetDataLoader): one patch per image; with probability `foreground_prob` it is centered
on a voxel of a random foreground class present in the image, otherwise its position is uniform.

Augmentation (nnUNetTrainer.get_training_transforms), same order and probabilities:
    rotation / scaling -> Gaussian noise -> Gaussian blur -> brightness -> contrast -> low resolution
    -> inverted gamma -> gamma -> mirroring.
"""

import json
import os

import numpy as np
from monai import transforms as T


def get_data_lists(cfg):
    """Return (train_list, val_list) of {"image", "label", "name"} dicts for cfg["fold"]."""
    with open(cfg["split_file"]) as f:
        split = json.load(f)[cfg["fold"]]

    def to_items(names):
        return [{"image": os.path.join(cfg["images_dir"], f"{n}.nii.gz"),
                 "label": os.path.join(cfg["labels_dir"], f"{n}.nii.gz"),
                 "name": n} for n in names]

    return to_items(split["train"]), to_items(split["val"])


def get_class_names(cfg):
    with open(cfg["label_space_file"]) as f:
        names = json.load(f)["names"]
    assert len(names) == cfg["num_classes"], (len(names), cfg["num_classes"])
    return names


def _load_and_preprocess():
    keys = ["image", "label"]
    return [
        T.LoadImaged("image", reader="NibabelReader", dtype=np.float32, image_only=True, ensure_channel_first=True),
        T.LoadImaged("label", reader="NibabelReader", dtype=np.uint8, image_only=True, ensure_channel_first=True),
        T.CropForegroundd(keys, source_key="image"),  # bounding box of image > 0
        T.NormalizeIntensityd("image"),               # z-score over the whole cropped image
    ]


def _sample_patch(cfg, size):
    """Random or foreground-centered crop of `size`. Both branches return a list with one sample so the
    output type is always the same (MONAI's DataLoader collate flattens the lists)."""
    keys = ["image", "label"]
    p = cfg["foreground_prob"]
    fg_ratios = [0] + [1] * (cfg["num_classes"] - 1)  # every foreground class equally likely
    return [
        T.SpatialPadd(keys, spatial_size=size),  # zero padding if the image is smaller than the patch
        T.OneOf([
            T.RandSpatialCropSamplesd(keys, roi_size=size, num_samples=1, random_size=False),
            T.RandCropByLabelClassesd(keys, label_key="label", spatial_size=size, ratios=fg_ratios,
                                      num_classes=cfg["num_classes"], num_samples=1, warn=False),
        ], weights=[1 - p, p]),
    ]


def get_train_transforms(cfg):
    keys = ["image", "label"]
    a = cfg["augmentation"]
    r = a["rotation_range_rad"]
    return T.Compose(_load_and_preprocess() + _sample_patch(cfg, cfg["initial_patch_size"]) + [
        # spatial: done on the larger initial patch, then center-cropped to patch_size
        T.RandRotated(keys, range_x=r, range_y=r, range_z=r, prob=a["rotation_prob"], keep_size=True,
                      mode=("bilinear", "nearest"), padding_mode="zeros"),
        T.RandZoomd(keys, prob=a["scaling_prob"], min_zoom=a["zoom_range"][0], max_zoom=a["zoom_range"][1],
                    mode=("trilinear", "nearest"), padding_mode="constant", keep_size=True),
        T.CenterSpatialCropd(keys, roi_size=cfg["patch_size"]),
        # intensity
        T.RandGaussianNoised("image", prob=a["noise_prob"], mean=0.0, std=a["noise_std_max"], sample_std=True),
        T.RandGaussianSmoothd("image", sigma_x=a["blur_sigma"], sigma_y=a["blur_sigma"], sigma_z=a["blur_sigma"],
                              prob=a["blur_prob"]),
        T.RandScaleIntensityd("image", factors=a["brightness_factor"], prob=a["brightness_prob"]),
        T.RandScaleIntensityFixedMeand("image", factors=a["contrast_factor"], fixed_mean=True,
                                       preserve_range=True, prob=a["contrast_prob"]),
        T.RandSimulateLowResolutiond("image", prob=a["lowres_prob"], zoom_range=a["lowres_zoom"],
                                     downsample_mode="nearest", upsample_mode="trilinear"),
        T.RandAdjustContrastd("image", prob=a["gamma_inverted_prob"], gamma=a["gamma_range"],
                              invert_image=True, retain_stats=True),
        T.RandAdjustContrastd("image", prob=a["gamma_prob"], gamma=a["gamma_range"],
                              invert_image=False, retain_stats=True),
        # mirroring
        T.RandFlipd(keys, spatial_axis=0, prob=a["mirror_prob"]),
        T.RandFlipd(keys, spatial_axis=1, prob=a["mirror_prob"]),
        T.RandFlipd(keys, spatial_axis=2, prob=a["mirror_prob"]),
        T.EnsureTyped(keys, track_meta=False),
    ])


def get_val_transforms(cfg):
    """Patches for the validation done during training (nnU-Net pseudo-Dice): same sampling, no augmentation."""
    keys = ["image", "label"]
    return T.Compose(_load_and_preprocess() + _sample_patch(cfg, cfg["patch_size"]) + [
        T.EnsureTyped(keys, track_meta=False),
    ])


def crop_to_nonzero(image):
    """Bounding box (tuple of slices) of image != 0, as used by CropForegroundd. For full-image inference."""
    coords = np.nonzero(image)
    return tuple(slice(int(c.min()), int(c.max()) + 1) for c in coords)


def zscore(image):
    return (image - image.mean()) / max(float(image.std()), 1e-8)

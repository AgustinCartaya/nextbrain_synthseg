"""Segment one .nii.gz image with the pretrained nnU-Net e003 weights, using the code of this experiment
(../network.py for the network, ../evaluate.py for preprocessing + sliding-window inference).

    conda activate BrainST
    python predict.py --input image.nii.gz --output seg.nii.gz [--gt labels.nii.gz] [--no_mirroring]

The input must be like the training images: one channel, 0.4 mm isotropic (no resampling is done).
If --gt is given, the Dice per class is printed.
"""

import argparse
import copy
import time

import nibabel as nib
import numpy as np
import torch

from load_nnunet import CONFIG, load_nnunet_model  # also puts ../ on sys.path
import data  # noqa: E402  (../data.py)
import evaluate  # noqa: E402  (../evaluate.py)

NNUNET_CHECKPOINT = ("/home/agustin/phd/synthseg_nextbrain/project/dev2/models_experiments/experiments/nnunet/"
                     "e003_nxb18_synth-fixed-nxb18_resencM/train/nnUNet_results/Dataset002_nxb18/"
                     "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres/fold_0/checkpoint_best.pth")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="image .nii.gz")
    parser.add_argument("--output", required=True, help="output label map .nii.gz")
    parser.add_argument("--checkpoint", default=NNUNET_CHECKPOINT, help="nnU-Net checkpoint (.pth)")
    parser.add_argument("--gt", default=None, help="optional ground-truth label map, to print Dice")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no_mirroring", action="store_true", help="disable the 8x flip test-time augmentation")
    args = parser.parse_args()

    cfg = copy.deepcopy(CONFIG)
    cfg["inference"]["mirroring"] = not args.no_mirroring
    device = torch.device(args.device)

    model = load_nnunet_model(args.checkpoint, cfg, device)
    img_nii = nib.load(args.input)
    image = img_nii.get_fdata(dtype=np.float32)

    t0 = time.time()
    seg = evaluate.predict_image(model, image, cfg, device)
    print(f"Predicted {args.input} {image.shape} in {time.time() - t0:.1f} s")
    nib.save(nib.Nifti1Image(seg, img_nii.affine), args.output)
    print(f"Saved {args.output}")

    if args.gt:
        gt = np.asarray(nib.load(args.gt).dataobj)
        dice = evaluate.dice_per_class(seg, gt, cfg["num_classes"])
        for name, d in zip(data.get_class_names(cfg)[1:], dice):
            print(f"  {name:45s} {d:.4f}")
        print(f"  {'mean (18 classes)':45s} {np.nanmean(dice):.4f}")


if __name__ == "__main__":
    main()

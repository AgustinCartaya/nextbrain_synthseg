# test_pretrained_nnunet

Runs the trained nnU-Net e003 (`experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM`, fold 0) with the code of this
experiment (`../network.py`, `../evaluate.py`) instead of nnU-Net.

```bash
conda activate BrainST
python predict.py --input image.nii.gz --output seg.nii.gz [--gt labels.nii.gz] [--checkpoint ...pth] [--device cuda:2]
```

- `load_nnunet.py`: renames the nnU-Net layers to the `../network.py` names and reverses the spatial axes
  of the conv kernels (nnU-Net works on (z,y,x) SimpleITK arrays, this code on (x,y,z) nibabel arrays).
- `predict.py`: one image -> label map (+ Dice per class if `--gt`). Default checkpoint: `checkpoint_best.pth`.
- `load_unet.py`: same for the U-Net trained by this experiment (`../models/checkpoint_best.pt`) on one case
  (default `synth_00000`), and comparison with `predictions/<case>.nii.gz` (nnU-Net weights): Dice per class
  of both vs GT and between them. `python load_unet.py [--checkpoint ...] [--case ...] [--device cuda:2]`

Checks (2026-11-29):
- Same network output as nnU-Net's own `ResidualEncoderUNet` on a random patch: max |logit difference|
  2e-4 (logits up to 63), argmax identical on 99.9999 % of voxels.
- `synth_00000` (validation, fold 0), `checkpoint_final.pth`: 99.42 % of voxels equal to nnU-Net's own
  prediction (`fold_0/validation/synth_00000.nii.gz`); the differences are on label boundaries (95 %) and
  symmetric (WM<->GM, cerebellum WM<->GM, CSF<->background). Mean Dice 0.7488 here vs 0.7499 nnU-Net.
  The network is identical (check above), so the gap most likely comes from inference details
  (sliding-window tile positions / Gaussian weights of MONAI vs nnU-Net); not investigated further.
- `predictions/synth_00000.nii.gz`: prediction with `checkpoint_best.pth`, mean Dice 0.7496.

U-Net of this experiment, `checkpoint_best.pt` at epoch 353/1000 (2026-11-30), `synth_00000`:
mean Dice 0.6704 vs 0.7496 nnU-Net, 86.4 % of voxels equal. Small structures are close (-0.01 to -0.03);
the gap is WM/GM/cerebellum/CSF: 4.2 M background voxels labelled GM/WM, 73 % of them in the outer border
(38/30/57 voxels per axis) that training patches never cover (crop of initial_patch_size, then center
crop to patch_size, all inside the image).

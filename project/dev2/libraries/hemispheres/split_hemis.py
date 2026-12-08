#!/usr/bin/env python
"""
Split a brain image into left and right hemispheres.

Runs SuperSynth on the input (skipped if its outputs already exist), then applies
the hemisphere-splitting logic of NextBrain's segment_fireants.py to each side.

Default behaviour (keeps every brain structure):
  - cut at the MNI midsagittal plane warped to the subject (SuperSynth deformation + affine);
    every structure, including midline ones, is split by this cut
  - remove opposite-hemisphere labels and non-brain tissues (labels 901-930: bone,
    skin, eyes, muscles, vessels, mucosa, air, spinal cord, optic nerve)
  - KEEP lateral, 3rd and 4th ventricles, CSF (24), label 99, and the whole brainstem
    (relabelled 161 left / 162 right in invivo/exvivo mode)
  - mask = all remaining labels, largest connected component
  - keep the original field of view (with --crop: crop to the hemisphere bounding box, 5-voxel margin)

With --nextbrain_strict, the original NextBrain behaviour is reproduced exactly:
3rd/4th ventricles, CSF and label 99 are removed, lateral ventricles are excluded
from the mask, and the brainstem is cropped below MNI z = -60.

No bias correction, intensity normalization, atlas, registration or NextBrain
segmentation is performed: output images keep the original intensities.

Output directory:
  <name>.left.nii.gz
  <name>.right.nii.gz
  extras/
      SuperSynth/                 (all SuperSynth outputs)
      mask.left.nii.gz, mask.right.nii.gz
      seg.left.nii.gz,  seg.right.nii.gz   (SuperSynth labels restricted to each hemisphere)

Requires FreeSurfer (FREESURFER_HOME set; mri_super_synth on the PATH).

Example:
  python split_hemispheres.py --i T1.nii.gz --o T1_hemis
"""

import os
import sys
import argparse
import numpy as np
import torch

if os.environ.get('FREESURFER_HOME') is None:
    raise Exception('FREESURFER_HOME is not set; please source FreeSurfer first')
BASE_PATH = os.path.join(os.environ.get('FREESURFER_HOME'), 'python/packages/ERC_bayesian_segmentation/')
sys.path.insert(0, BASE_PATH)
import ext.my_functions as my

########################################################

parser = argparse.ArgumentParser(description='Split an image into left and right hemispheres (SuperSynth + NextBrain logic).')
parser.add_argument("--i", required=True, help="Input image.")
parser.add_argument("--o", required=True, help="Output directory.")
parser.add_argument("--mode", default='invivo', choices=['invivo', 'exvivo', 'cerebrum'],
                    help="Type of input (default: invivo). Use 'cerebrum' if there is no cerebellum/brainstem.")
parser.add_argument("--nextbrain_strict", action="store_true",
                    help="Reproduce NextBrain exactly: remove ventricles, CSF and label 99, and crop the lower brainstem.")
parser.add_argument("--crop", action="store_true",
                    help="Crop each hemisphere to its bounding box (5-voxel margin). Default: keep the original field of view.")
parser.add_argument("--device", default='cpu', help="Device for SuperSynth and processing (cpu, cuda). Default: cpu.")
parser.add_argument("--threads", type=int, default=-1, help="CPU threads (default -1: all).")
args = parser.parse_args()

if args.threads < 0:
    args.threads = os.cpu_count()
torch.set_num_threads(args.threads)
torch.set_grad_enabled(False)
device = torch.device(args.device)
dtype = torch.float32
mode = args.mode

output_dir = args.o
extras_dir = os.path.join(output_dir, 'extras')
ss_dir = os.path.join(extras_dir, 'SuperSynth')
os.makedirs(extras_dir, exist_ok=True)

name = os.path.basename(args.i)
for ext in ['.nii.gz', '.nii', '.mgz', '.mgh']:
    if name.endswith(ext):
        name = name[:-len(ext)]
        break

########################################################
# Run SuperSynth (original lines 164-174)
if os.path.exists(os.path.join(ss_dir, 'segmentation.mgz')):
    print('SuperSynth outputs found; not running it again:')
    print('   ' + ss_dir)
else:
    print('Analyzing image with SuperSynth...')
    cmd = 'mri_super_synth --i ' + args.i + ' --o ' + ss_dir + '/ --mode ' + mode + \
          ' --threads ' + str(args.threads) + ' --device ' + args.device
    if os.system(cmd):
        raise Exception('Problem with SuperSynth; exiting...')

########################################################
# Read input image and SuperSynth outputs (original lines 178-192)
print('Reading input image and SuperSynth outputs')
Iim0, aff0 = my.MRIread(args.i)
Iim0 = np.squeeze(Iim0)
while len(Iim0.shape) > 3:
    Iim0 = np.mean(Iim0, axis=-1)
Iim0 = torch.tensor(Iim0, dtype=dtype, device=device)
_, imaff = my.MRIread(os.path.join(ss_dir, 'input_resampled.mgz'))
seg, _ = my.MRIread(os.path.join(ss_dir, 'segmentation.mgz'))
reg, _ = my.MRIread(os.path.join(ss_dir, 'mni_deformation.mgz'))
seg = torch.tensor(seg, dtype=torch.int, device=device)
reg = torch.tensor(reg, dtype=dtype, device=device)
reg[torch.isnan(reg)] = 0

########################################################
# Reslice segmentation and coordinate map to input space (original lines 195-207)
print('Reslicing segmentation and coordinate map to the space of the input image')
II, JJ, KK = torch.meshgrid(torch.arange(Iim0.shape[0], device=device),
                            torch.arange(Iim0.shape[1], device=device),
                            torch.arange(Iim0.shape[2], device=device), indexing='ij')
affine = np.linalg.inv(imaff) @ aff0
II2 = affine[0, 0] * II + affine[0, 1] * JJ + affine[0, 2] * KK + affine[0, 3]
JJ2 = affine[1, 0] * II + affine[1, 1] * JJ + affine[1, 2] * KK + affine[1, 3]
KK2 = affine[2, 0] * II + affine[2, 1] * JJ + affine[2, 2] * KK + affine[2, 3]
Sim0 = my.fast_3D_interp_torch(seg, II2, JJ2, KK2, 'nearest')
LRmap = my.fast_3D_interp_torch(reg[..., 0], II2, JJ2, KK2, 'linear')
ISmap = my.fast_3D_interp_torch(reg[..., 2], II2, JJ2, KK2, 'linear')
del II2, JJ2, KK2, reg, seg

########################################################
# Add affine component to coordinate map (original lines 210-221; AP map not needed)
print('Adding affine component to coordinate map')
with open(os.path.join(ss_dir, 'mni_affine.txt')) as f:
    matrix = np.array([list(map(float, line.split(','))) for line in f if line.strip()])
M = matrix @ aff0
LRmap += (M[0, 0] * II + M[0, 1] * JJ + M[0, 2] * KK + M[0, 3])
ISmap += (M[2, 0] * II + M[2, 1] * JJ + M[2, 2] * KK + M[2, 3])
del II, JJ, KK, M

########################################################
# Labels to kill for each side (original lines 225-233)
LABELS_TO_KILL = {
    'left':  [14, 15, 24, 99, 41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 820, 822, 844, 866, 870, 901, 902, 906, 907, 908, 909, 911, 912, 914, 915, 916, 930],
    'right': [14, 15, 24, 99,  2,  3,  4,  5,  7,  8, 10, 11, 12, 13, 17, 18, 26, 819, 821, 843, 865, 869, 901, 902, 906, 907, 908, 909, 911, 912, 914, 915, 916, 930],
}
# Labels NextBrain removes but that we keep by default (3rd/4th ventricle, CSF, 99)
MIDLINE_LABELS_KEPT_BY_DEFAULT = [14, 15, 24, 99]
LEFT = (LRmap < 0)


def extract_side(side):
    print('Extracting ' + side + ' hemisphere')
    Sim = Sim0.clone()
    Iim = Iim0.clone()
    aff = aff0.copy()

    # Midline cut + killing labels (original lines 228-237)
    if side == 'left':
        Sim[~LEFT] = 0
    else:
        Sim[LEFT] = 0
    lut = np.arange(3000)
    if args.nextbrain_strict:
        labels_to_kill = LABELS_TO_KILL[side]
    else:
        labels_to_kill = [l for l in LABELS_TO_KILL[side] if l not in MIDLINE_LABELS_KEPT_BY_DEFAULT]
    lut[labels_to_kill] = 0
    lut = torch.tensor(lut, dtype=torch.int, device=device)
    Sim = lut[Sim.long()]

    # Brainstem, optic chiasm, WM hypointensities (original lines 266-280)
    # (lower brainstem crop only in strict mode, so nothing is lost by default)
    if (mode == 'invivo') or (mode == 'exvivo'):
        if args.nextbrain_strict:
            Sim[(Sim == 16) & (ISmap < (-60))] = 0
        if side == 'left':
            Sim[(Sim == 16) & LEFT] = 161
            Sim[(Sim == 16)] = 0
            Sim[(Sim == 77) & (~LEFT)] = 0
            Sim[(Sim == 85) & (~LEFT)] = 0
        else:
            Sim[(Sim == 16) & (~LEFT)] = 162
            Sim[(Sim == 16)] = 0
            Sim[(Sim == 77) & LEFT] = 0
            Sim[(Sim == 85) & LEFT] = 0

    # Mask + largest connected component (original lines 291-298)
    M = (Sim > 0)
    if args.nextbrain_strict:
        M[Sim == 4] = 0
        M[Sim == 5] = 0
        M[Sim == 43] = 0
        M[Sim == 44] = 0
        M[Sim == 14] = 0
        M[Sim == 15] = 0
    M = torch.tensor(my.getLargestCC(M.detach().cpu().numpy()), device=device, dtype=torch.bool)

    # Crop (original lines 301-307)
    if not args.crop:
        Mim = M
    else:
        Mim, cropping = my.cropLabelVolTorch(M, margin=5)
        Sim = my.applyCropping(Sim, cropping)
        Iim = my.applyCropping(Iim, cropping)
        aff[:3, -1] = aff[:3, -1] + aff[:-1, :-1] @ np.array([cropping[0].detach().cpu().numpy(),
                                                              cropping[1].detach().cpu().numpy(),
                                                              cropping[2].detach().cpu().numpy()])
    Iim[Mim == 0] = 0
    Sim[Mim == 0] = 0

    # Write
    out_img = os.path.join(output_dir, name + '.' + side + '.nii.gz')
    my.MRIwrite(Iim.detach().cpu().numpy(), aff, out_img)
    my.MRIwrite(Mim.detach().cpu().numpy().astype(np.uint8), aff,
                os.path.join(extras_dir, 'mask.' + side + '.nii.gz'), dtype=np.uint8)
    my.MRIwrite(Sim.detach().cpu().numpy().astype(np.uint16), aff,
                os.path.join(extras_dir, 'seg.' + side + '.nii.gz'), dtype=np.uint16)
    print('  ' + out_img)


extract_side('left')
extract_side('right')

print('All done!')
print('You can check the result with:')
print('  freeview -v ' + args.i + ' ' + os.path.join(output_dir, name + '.left.nii.gz') + ':colormap=heat ' +
      os.path.join(output_dir, name + '.right.nii.gz') + ':colormap=jet')

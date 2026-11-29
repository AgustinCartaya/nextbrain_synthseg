"""Perturbed copies of a few MRIxFields FLAIR 3T images, to probe why nxb18 misses the brainstem.

Conditions (written to inputs/<cond>/<case>_0000.nii.gz):
  orig     unchanged image
  hemiL    only the voxels with x <= brainstem midline kept (other side set to 0): a single
           hemisphere with a half brainstem, like the synthetic training images
  hemiR    same, other side
  csfdark  voxels inside the brain mask that are NextBrain background (CSF, mostly) scaled by 0.6,
           so CSF/WM goes from ~0.6 (P site) to ~0.36 (R site). Uses the reference, only a probe.
The midline is the median x of the reference brainstem (labels 11+12).
"""
# Paths adapted to models_experiments/ by the reorganization of 2026-11-26.
from pathlib import Path
import numpy as np, nibabel as nib

ME = Path(__file__).resolve().parents[3]          # models_experiments
IMG = ME / 'data/real/mrixfields/images/complete/FLAIR/3T'
GT = ME / 'data/real/mrixfields/gt/nextbrain/nxb16/FLAIR/3T'          # NextBrain -> nxb16 labels
OUT = Path(__file__).resolve().parent / 'inputs'
CASES = ['sub-P0006_ses-3T_FLAIR', 'sub-P0004_ses-3T_FLAIR', 'sub-P0001_ses-3T_FLAIR',
         'sub-P0014_ses-3T_FLAIR', 'sub-R0408_ses-3T_FLAIR', 'sub-R0340_ses-3T_FLAIR']

for case in CASES:
    im = nib.load(IMG / f'{case}_0000.nii.gz'); I = np.asarray(im.dataobj).astype(np.float32)
    g = np.asarray(nib.load(GT / f'{case}_0000.nii.gz').dataobj)
    mid = int(np.median(np.argwhere(np.isin(g, [11, 12]))[:, 0]))
    x = np.arange(I.shape[0])[:, None, None]
    conds = {'orig': I,
             'hemiL': np.where(x <= mid, I, 0),
             'hemiR': np.where(x >= mid, I, 0),
             'csfdark': np.where((I > 0) & (g == 0), I * 0.6, I)}
    for c, a in conds.items():
        (OUT / c).mkdir(parents=True, exist_ok=True)
        hdr = im.header.copy(); hdr.set_data_dtype(np.float32)
        nib.save(nib.Nifti1Image(a.astype(np.float32), im.affine, hdr), OUT / c / f'{case}_0000.nii.gz')
    print(case, 'midline x =', mid)

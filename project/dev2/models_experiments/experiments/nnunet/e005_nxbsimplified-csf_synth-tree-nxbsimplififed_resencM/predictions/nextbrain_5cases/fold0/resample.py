"""Resampling for the nextbrain_5cases prediction (images at 0.2 mm, model trained at 0.4 mm).

nnU-Net would resample the 0.2 mm images to 0.4 mm itself, but it exports the 233 class probabilities back at
0.2 mm (up to 233 x 396 M voxels = ~370 GB float32 per case). So the resampling is done here instead:

    down:  images/<case>.nii.gz (0.2 mm)  ->  <out>/<case>_0000.nii.gz at 0.4 mm  (cubic, like nnU-Net's images;
           new shape = round(shape * 0.2 / 0.4); voxel-grid edges aligned, affine scaled to match)
    up:    label maps at 0.4 mm            ->  native grid of the matching image (nearest neighbour, via affines)

    python resample.py down --src <images dir> --out <dir> [--spacing 0.4]
    python resample.py up   --src <labels dir> --ref <images dir> --out <dir>
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.ndimage import zoom


def down(src, out, spacing):
    img = nib.load(src)
    data = np.asarray(img.dataobj, dtype=np.float32)
    old_sp = np.array(img.header.get_zooms()[:3], dtype=float)
    new_shape = np.maximum(np.round(np.array(data.shape) * old_sp / spacing).astype(int), 1)
    factors = new_shape / np.array(data.shape)
    res = zoom(data, factors, order=3, grid_mode=True, mode='grid-constant', prefilter=True)
    assert res.shape == tuple(new_shape), (res.shape, new_shape)
    # grid_mode: voxel j of the new grid covers old voxels [j/f, (j+1)/f) -> centre at (j + 0.5)/f - 0.5
    scale = 1.0 / factors
    vox = np.eye(4)
    vox[:3, :3] = np.diag(scale)
    vox[:3, 3] = 0.5 * scale - 0.5
    aff = img.affine @ vox
    o = nib.Nifti1Image(res.astype(np.float32), aff)
    o.set_qform(aff, 1); o.set_sform(aff, 1)
    nib.save(o, out)
    return f'{src.name}: {data.shape} {tuple(np.round(old_sp, 3))} -> {res.shape} {tuple(np.round(scale * old_sp, 4))}'


def up(src, ref, out):
    lab = nib.load(src)
    r = nib.load(ref)
    res = resample_from_to(lab, (r.shape[:3], r.affine), order=0, mode='constant', cval=0)
    data = np.asarray(res.dataobj).astype(lab.get_data_dtype())
    o = nib.Nifti1Image(data, r.affine)
    o.set_qform(r.affine, 1); o.set_sform(r.affine, 1)
    o.set_data_dtype(lab.get_data_dtype())
    nib.save(o, out)
    return f'{src.name}: {lab.shape} -> {data.shape}, {len(np.unique(data))} labels'


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('mode', choices=['down', 'up'])
    p.add_argument('--src', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--ref', help='up: folder of the native images (same case names)')
    p.add_argument('--spacing', type=float, default=0.4)
    p.add_argument('--workers', type=int, default=5)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.src).glob('*.nii.gz'))
    with ProcessPoolExecutor(a.workers) as ex:
        if a.mode == 'down':
            jobs = [ex.submit(down, f, out / f.name.replace('.nii.gz', '_0000.nii.gz'), a.spacing) for f in files]
        else:
            jobs = [ex.submit(up, f, Path(a.ref) / f.name, out / f.name) for f in files]
        for j in jobs:
            print(j.result(), flush=True)


if __name__ == '__main__':
    main()

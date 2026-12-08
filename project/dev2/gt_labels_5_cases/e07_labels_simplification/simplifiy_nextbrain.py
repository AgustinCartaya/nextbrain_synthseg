#!/usr/bin/env python3
"""
NextBrain -> NXB simplified: remove the labels listed in the mapping YAML from the label maps
and fill them (nearest kept region or constant value) with nxb_label_filling.fill_labels.
The tree is not modified.

Usage
-----
    python simplifiy_nextbrain.py [--jobs 5]

    or
    conda run -n nxb python simplifiy_nextbrain.py --jobs 5
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]  # dev2
sys.path.insert(0, str(PROJECT / 'libraries/nxb_mappings'))
from nxb_label_filling import fill_labels, load_groups  # noqa: E402

MAPPING = PROJECT / 'libraries/nxb_mappings/mappings/labels_to_remove_for_nxbsimplififed.yaml'
SEG_DIR = PROJECT / 'gt_labels_5_cases/06_add_csf/data/labels'
OUT_DIR = HERE / 'data/outputs'


def simplify_case(seg_path, groups):
    img = nib.load(seg_path)
    out, _ = fill_labels(np.asanyarray(img.dataobj), groups, img.header.get_zooms()[:3])
    nib.save(nib.Nifti1Image(out.astype(img.get_data_dtype()), img.affine, img.header),
             OUT_DIR / seg_path.name)
    return seg_path.name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--jobs', type=int, default=5, help='cases processed in parallel (default 5)')
    args = p.parse_args()

    groups = load_groups(MAPPING)
    files = sorted(SEG_DIR.glob('*.nii.gz'))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as ex:
        for name in ex.map(simplify_case, files, [groups] * len(files)):
            print(f'saved {OUT_DIR / name}', flush=True)


if __name__ == '__main__':
    main()

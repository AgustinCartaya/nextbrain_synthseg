#!/usr/bin/env python3
"""
NXB simplified -> nxbsupersynth: merge the simplified labels of e07_labels_simplification into nxbsupersynth-csf-vent
with nxb_label_mapping.py --mapping nxbsupersynth.

Usage
-----
    python merge_to_nxbsupersynth.py [--jobs 5]

    or
    conda run -n nxb python merge_to_nxbsupersynth.py --jobs 5
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]  # dev2
MAPPING_SCRIPT = PROJECT / 'libraries/nxb_mappings/nxb_label_mapping.py'
MAPPING = 'nxbsupersynth-csf-vent'
SEG_DIR = PROJECT / 'gt_labels_5_cases/e07_labels_simplification/data/outputs'
OUT_DIR = HERE / 'data/outputs'


def merge_case(seg_path):
    subprocess.run([sys.executable, str(MAPPING_SCRIPT), '-i', str(seg_path),
                    '-o', str(OUT_DIR / seg_path.name), '--mapping', MAPPING], check=True)
    return seg_path.name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--jobs', type=int, default=5, help='cases processed in parallel (default 5)')
    args = p.parse_args()

    files = sorted(SEG_DIR.glob('*.nii.gz'))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        for name in ex.map(merge_case, files):
            print(f'saved {OUT_DIR / name}', flush=True)


if __name__ == '__main__':
    main()

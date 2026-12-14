"""
Run the brain-mask creation (library `create_bmask.py`) on all the cases.

Input  : data/inputs/adria/recon_holes_0.2mm_improved/<case>.nii.gz
Outputs: data/outputs/bmasks/<case>.nii.gz   brain mask (uint8)
         data/outputs/labels/<case>.nii.gz   cleaned segmentation

Usage
-----
    python run_cases.py                      # default params, 1 case at a time
    python run_cases.py --n_jobs 5           # 5 cases in parallel (~5 GB RAM each)
    python run_cases.py --device cuda        # dilations / erosions on GPU
    python run_cases.py --max_tissue_loss 0.3 --open_radius_mm 0.2
"""

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

from create_bmask import add_param_args, params_from_args, process_file

HERE = os.path.dirname(os.path.abspath(__file__))
DEF_INPUT = os.path.join(HERE, "data/inputs/adria/recon_holes_0.2mm_improved")
DEF_OUT_LABELS = os.path.join(HERE, "data/outputs/labels")
DEF_OUT_BMASKS = os.path.join(HERE, "data/outputs/bmasks")


def _limit_torch_threads(n_threads):
    """With several cases in parallel, share the CPU cores between them."""
    try:
        import torch
        torch.set_num_threads(n_threads)
    except ImportError:
        pass


def run_one(path, out_bmasks, out_labels, params, verbose):
    name = os.path.basename(path)
    if verbose:
        print(f"[{name}]")
    process_file(path, os.path.join(out_bmasks, name),
                 os.path.join(out_labels, name), verbose=verbose, **params)
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--input_dir", default=DEF_INPUT)
    p.add_argument("--out_bmasks", default=DEF_OUT_BMASKS)
    p.add_argument("--out_labels", default=DEF_OUT_LABELS)
    p.add_argument("--n_jobs", type=int, default=1,
                   help="cases processed in parallel. Default: %(default)s")
    add_param_args(p)
    args = p.parse_args()
    params = params_from_args(args)

    files = sorted(glob.glob(os.path.join(args.input_dir, "*.nii*")))
    print(f"Found {len(files)} segmentations in {args.input_dir}")
    print(f"Parameters: {params}")

    if args.n_jobs <= 1:
        for f in files:
            run_one(f, args.out_bmasks, args.out_labels, params, True)
    else:
        # parallel: per-step prints would interleave, so only report finished
        n_threads = max(1, (os.cpu_count() or 1) // (2 * args.n_jobs))
        with ProcessPoolExecutor(args.n_jobs, initializer=_limit_torch_threads,
                                 initargs=(n_threads,)) as ex:
            futs = [ex.submit(run_one, f, args.out_bmasks, args.out_labels,
                              params, False) for f in files]
            for fu in futs:
                print(f"done: {fu.result()}")


if __name__ == "__main__":
    main()

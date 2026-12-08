"""
Is online generation fast enough for training?

Times the tree generator (generator_tree/nxgen) as it would run during training:
SyntheticStream + DataLoader, generation on the GPU, for several settings:

    patch size  x  batch size  x  scenario

Scenarios (changes on top of data/inputs/config.json):
    config    : the config as it is
    fast      : no motion, no low resolution (cheapest path)
    worst     : motion and low resolution in every image (slowest path)
    top_k=4   : partial volume keeps 4 labels per voxel instead of 8

    conda activate nxb
    python benchmark_online.py                       # cuda:0, 10 batches per setting
    python benchmark_online.py --device cuda:2 --n-batches 20

Outputs (data/outputs/)
    generation_times.csv   one row per setting
    generation_times.md    same table, readable

How to read it: `s/batch` is how long the training loop waits for one batch.
If it is clearly smaller than the time of one training step (forward +
backward) for the same batch, generation is not a bottleneck.
"""

import argparse
import csv
import glob
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'generator_tree'))       # dev2/generator/generator_tree

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from nxgen import Generator, load_config  # noqa: E402
from nxgen.training import SyntheticStream  # noqa: E402

CONFIG = HERE / 'data' / 'inputs' / 'config.json'
TEMPLATES = HERE / 'data' / 'inputs' / 'templates'
OUTPUTS = HERE / 'data' / 'outputs'

PATCH_SIZES = [96, 128, 160, 192, None]       # None = full volume
BATCH_SIZES = [1, 2, 4, 8]
SCENARIOS = {
    'config': {},
    'fast': {'motion': {'prob': 0.0}, 'acquisition': {'lowres_prob': 0.0}},
    'worst': {'motion': {'prob': 1.0}, 'acquisition': {'lowres_prob': 1.0}},
    'top_k=4': {'partial_volume': {'top_k': 4}},
}


def time_setting(gen, device, batch_size, n_batches):
    """Median seconds per batch and peak GPU memory (GB) over n_batches."""
    loader = DataLoader(SyntheticStream(gen, run_seed=0), batch_size=batch_size,
                        num_workers=0)                 # CUDA generation: num_workers=0
    it = iter(loader)
    next(it)                                           # warm-up batch (not timed)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(n_batches):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        image, seg = next(it)
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    return float(np.median(times)), float(np.max(times)), peak_gb, list(image.shape)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--n-batches', type=int, default=10)
    args = p.parse_args()
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    # Loading the templates takes ~1 min, so the Generator is built once and
    # only its config is swapped between settings (grid and labels never change).
    print('Loading templates...')
    templates = sorted(glob.glob(str(TEMPLATES / '*.nii*')))
    gen = Generator(templates, load_config(CONFIG), device=args.device)
    print(f'{len(templates)} templates, {len(gen.labels)} labels, '
          f'output voxel {gen.voxel_mm} mm, device {args.device}\n')

    rows = []
    for scenario, changes in SCENARIOS.items():
        for patch in PATCH_SIZES:
            for batch_size in BATCH_SIZES:
                if patch is None and batch_size > 1:   # full volumes differ in shape: no batching
                    continue
                size = None if patch is None else [patch] * 3
                gen.cfg = load_config(CONFIG, patch={'size': size}, **changes)
                med, worst, peak, shape = time_setting(
                    gen, args.device, batch_size, args.n_batches)
                row = dict(scenario=scenario,
                           patch='full' if patch is None else patch,
                           batch=batch_size,
                           s_per_batch=round(med, 3),
                           s_per_batch_max=round(worst, 3),
                           s_per_sample=round(med / batch_size, 3),
                           batches_per_s=round(1 / med, 2),
                           peak_gpu_gb=round(peak, 1),
                           batch_shape='x'.join(map(str, shape)))
                rows.append(row)
                print(f'{scenario:8s} patch {row["patch"]!s:>4} batch {batch_size}:'
                      f' {med:.3f} s/batch (max {worst:.3f}), {peak:.1f} GB')

    with open(OUTPUTS / 'generation_times.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = list(rows[0])
    with open(OUTPUTS / 'generation_times.md', 'w') as f:
        f.write(f'# Online generation time ({torch.cuda.get_device_name(args.device)})\n\n')
        f.write(f'Config: `data/inputs/config.json`, {len(templates)} templates, '
                f'{len(gen.labels)} labels, output voxel {gen.voxel_mm} mm. '
                f'Median over {args.n_batches} batches after 1 warm-up batch '
                f'(SyntheticStream + DataLoader, num_workers=0).\n\n')
        f.write('| ' + ' | '.join(cols) + ' |\n')
        f.write('|' + '---|' * len(cols) + '\n')
        for r in rows:
            f.write('| ' + ' | '.join(str(r[c]) for c in cols) + ' |\n')
    print(f'\nSaved {OUTPUTS / "generation_times.csv"} and generation_times.md')


if __name__ == '__main__':
    main()

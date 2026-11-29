"""
Generate one synthetic dataset version: images + one GT per label level.

    conda activate nxb
    python generate.py --dataset nxb-5subj_nxb16_v0            # every GPU
    python generate.py --dataset nxb-5subj_nxb16_v0 --gpus 0 2 # only GPUs 0 and 2
    python generate.py --dataset <name> -n 8 --out /tmp/try      # quick try somewhere else
    ./launch.sh --dataset <name>                                 # same, in the background, log in
                                                                 # <out>/logs/

A dataset is described by generate-data/configs/<name>/:
    generator.json   generator config (nxgen): trees, merging levels, principal level (= intensity
                     tree: the level whose tissues get distinct intensities), template, acquisition...
                     Relative paths are relative to this file.
    run.json         {"labels": label maps L (relative to dev2/),
                      "levels": {generator level: label space name, ...},
                      "out":    output version folder (relative to models_experiments/),
                      "n":      number of images}

The generator (generator_double_tree/nxgen) augments one fine label map per image (morphology with
MT, then spatial), merges the augmented labels into the levels of generator.json (nxb_all =
identity), gives each level its own partial volume (0.4 mm GT) and synthesises the image from the
principal level with its tree (IT). So every image has one GT per level, all agreeing voxel by
voxel.

Steps
-----
1. HR templates: the label maps of L (0.2 mm) re-cropped with a background margin of
   template.margin_mm (12 mm), so the anatomy stays inside the field of view after rotation /
   zoom / elastic. Built once, cached in <out>/meta/templates.
2. Images: one worker process per GPU. Image i uses seed image_seed(--seed, i) and template
   i % n_templates, so the result does not depend on the number of GPUs, and a run is resumed by
   running the same command (finished cases are skipped).

Output (<out> = data/synthetic/<origin>/<intensity_tree>/<version>)
------
    images/synth_<i>.nii.gz            image in [0, 1] (--dtype, uint8)
    labels/<space>/synth_<i>.nii.gz    GT of each level: label INDICES 0..N-1 (what nnU-Net needs)
    label-spaces/<space>.json          index <-> raw value and name of each level
    label-spaces/levels.json           generator level -> label space name
    meta/plans/synth_<i>.json          every random parameter of the image
    meta/templates/, meta/trees/       HR templates (+ build records), trees used
    config.json                        generator config used (absolute paths)
The nnU-Net raw dataset of an experiment is made from this folder by
experiments/nnunet/code/make_raw.py (hard links + symlink, no copy).

Before the reorganization (2026-11-26) there was one generate.py per training folder
(fixed_tree_training*/generate_data/), writing also the nnU-Net raw datasets; the copy that made
each data version is kept in <out>/meta/code-snapshot/.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # models_experiments/generate-data
ME_ROOT = HERE.parent                           # models_experiments
DEV2 = ME_ROOT.parent
NXGEN = DEV2 / 'generator' / 'generator_double_tree'
sys.path.insert(0, str(NXGEN))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, help='name of a folder of generate-data/configs/')
    p.add_argument('--labels', default=None, help='folder of label maps L (default: run.json)')
    p.add_argument('--out', default=None, help='output version folder (default: run.json)')
    p.add_argument('-n', type=int, default=None, help='number of images (default: run.json)')
    p.add_argument('--start', type=int, default=0, help='first image index')
    p.add_argument('--seed', type=int, default=0, help='run seed')
    p.add_argument('--gpus', nargs='+', default=None,
                   help='GPU indices, one worker each (default: every GPU)')
    p.add_argument('--dtype', default='uint8', choices=['uint8', 'uint16', 'float32'],
                   help='image storage; uint8 steps (1/255) are below the noise')
    p.add_argument('--overwrite', action='store_true', help='regenerate existing cases')
    p.add_argument('--finalize', action='store_true', help='only count the finished cases')
    # internal: one worker
    p.add_argument('--worker', type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument('--n-workers', type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument('--device', default=None, help=argparse.SUPPRESS)
    return p


def resolve(args):
    """Fill args from configs/<dataset>/run.json; args.config = generator.json, args.levels."""
    cdir = HERE / 'configs' / args.dataset
    run = json.loads((cdir / 'run.json').read_text())
    args.config = str(cdir / 'generator.json')
    args.levels = run['levels']                               # level -> label space
    args.labels = args.labels or str(DEV2 / run['labels'])
    args.out = args.out or str(ME_ROOT / run['out'])
    args.n = run['n'] if args.n is None else args.n
    return args


def label_dirs(args):
    """level -> <out>/labels/<space>"""
    return {lvl: Path(args.out) / 'labels' / net for lvl, net in args.levels.items()}


def space_files(args):
    """level -> <out>/label-spaces/<space>.json"""
    return {lvl: Path(args.out) / 'label-spaces' / f'{net}.json' for lvl, net in args.levels.items()}


def case_name(i):
    return f'synth_{i:05d}'


# ----------------------------------------------------------------- templates
def build_templates(args, cfg):
    from nxgen.core.tree import load_tree
    from nxgen.offline.template import build_template
    paths = sorted(glob.glob(os.path.join(args.labels, '*.nii*')))
    if not paths:
        sys.exit(f'No label maps in {args.labels}')
    tree = load_tree(cfg['labels']['tree'])
    allowed = list(tree.label_to_node) if cfg['labels']['unassigned'] == 'background' else None
    t = cfg['template']
    out = []
    for p in paths:
        path, rec = build_template(p, os.path.join(args.out, 'meta', 'templates'), t['hr_voxel_mm'],
                                   t['sigma_mm'], t['margin_mm'], allowed,
                                   cfg['labels']['background'], 'cpu')
        print(f'    {os.path.basename(path)}: {rec["shape"]} voxels'
              + (f', vanished {rec["vanished_labels"]}' if rec['vanished_labels'] else ''))
        out.append(path)
    return out


# -------------------------------------------------------------------- worker
def worker(args):
    import torch
    from nxgen import Generator, load_config
    from nxgen.core.io import save_image, save_json, save_labels
    from nxgen.core.label_space import LabelSpace
    from nxgen.core.rng import image_seed

    cfg = load_config(args.config)
    templates = sorted(glob.glob(os.path.join(args.out, 'meta', 'templates', '*.nii.gz')))
    gen = Generator(templates, cfg, device=args.device)
    levels = list(args.levels)
    if list(gen.levels) != [l for l in levels if l != gen.principal] + [gen.principal]:
        sys.exit(f'config levels {list(gen.levels)} != {levels}')
    out, ldirs = Path(args.out), label_dirs(args)
    tag = f'[worker {args.worker} {args.device}]'
    for l, f in space_files(args).items():        # indices must be those of label-spaces/<space>.json
        if LabelSpace.load(str(f)).to_dict() != gen.levels[l].labels.to_dict():
            sys.exit(f'{tag} level {l}: labels differ from {f}')

    todo = [i for i in range(args.start, args.start + args.n) if i % args.n_workers == args.worker]
    t_start, done = time.time(), 0
    for i in todo:
        case = case_name(i)
        image = out / 'images' / f'{case}.nii.gz'
        plan = out / 'meta' / 'plans' / f'{case}.json'
        segs = {l: d / f'{case}.nii.gz' for l, d in ldirs.items()}
        files = [image, plan, *segs.values()]
        if not args.overwrite and all(f.exists() for f in files):
            continue
        t0 = time.time()
        s = gen(image_seed(args.seed, i), template=i % len(gen.templates))
        # labels first, plan last: the plan marks a finished case
        for l, path in segs.items():
            save_labels(s.segs[l], s.affine, str(path))
        save_image(s.image, s.affine, str(image), args.dtype)
        save_json(dict(case=case, run_seed=args.seed, index=i,
                       template=templates[i % len(templates)], principal=gen.principal,
                       config_hash=gen.config_hash, plan=s.plan,
                       normalization=s.normalization), str(plan))
        done += 1
        acq = s.plan['acquisition']
        spacing = [round(x, 2) for x in acq['spacing_mm']] if acq else [gen.voxel_mm] * 3
        eta = (time.time() - t_start) / done * (len(todo) - todo.index(i) - 1)
        print(f'{tag} {case}: {list(s.seg.shape)}, {time.time() - t0:.1f} s, '
              f'{acq.get("contrast") if acq else "-"}, spacing {spacing} mm, '
              f'ETA {eta / 60:.0f} min', flush=True)
        del s
        torch.cuda.empty_cache()
    print(f'{tag} finished: {done} images in {(time.time() - t_start) / 60:.1f} min', flush=True)


# ------------------------------------------------------------------ datasets
def prepare(args, cfg):
    """Folders, label spaces, config copy. Errors if an existing version was made with other labels."""
    import numpy as np
    from nxgen.core.label_space import LabelSpace
    from nxgen.core.tree import load_tree
    from nxgen.core.merging import build_levels
    from nxgen.core.io import load_labels
    out = Path(args.out)
    for sub in ['images', 'meta/plans', 'meta/trees', 'label-spaces']:
        (out / sub).mkdir(parents=True, exist_ok=True)
    # label spaces exactly as the Generator builds them (templates' labels)
    tree = load_tree(cfg['labels']['tree'])
    values = set()
    for t in sorted(glob.glob(str(out / 'meta' / 'templates' / '*.nii.gz'))):
        values |= set(np.unique(load_labels(t)[0]).tolist())
    fine = LabelSpace.build(tree, values, cfg['labels']['background'],
                            cfg['labels']['output_labels'], cfg['labels']['unassigned'])
    levels, principal = build_levels(cfg, tree, fine)
    for lvl, d in label_dirs(args).items():
        d.mkdir(parents=True, exist_ok=True)
    for lvl, path in space_files(args).items():
        space = levels[lvl].labels
        if not path.exists():
            space.save(str(path))
        elif LabelSpace.load(str(path)).to_dict() != space.to_dict():
            sys.exit(f'{path}: the labels of level {lvl} changed (other mapping, tree or '
                     f'templates). Use another --out (a new version).')
    levels_file = out / 'label-spaces' / 'levels.json'
    if levels_file.exists():
        assert json.loads(levels_file.read_text()) == args.levels, f'{levels_file} != run.json levels'
    else:
        save_json_plain(args.levels, levels_file)
    save_json_plain(cfg, out / 'config.json')
    shutil.copy(cfg['labels']['tree'], out / 'meta' / 'trees' / 'tree_mt.json')
    for lvl, spec in cfg['merging']['levels'].items():
        if spec:
            shutil.copy(spec['tree'], out / 'meta' / 'trees' / f'tree_{lvl}.json')
    return levels, principal


def save_json_plain(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def finalize(args, cfg):
    out = Path(args.out)
    for lvl, d in label_dirs(args).items():
        cases = [p.name[:-len('.nii.gz')] for p in d.glob('*.nii.gz')]
        cases = [c for c in cases if (out / 'meta' / 'plans' / f'{c}.json').exists()
                 and (out / 'images' / f'{c}.nii.gz').exists()]
        print(f'    {d.name}: {len(cases)} finished cases (level {lvl})')


# ---------------------------------------------------------------------- main
def main():
    args = resolve(build_parser().parse_args())
    if args.worker is not None:
        return worker(args)

    from nxgen import load_config
    cfg = load_config(args.config)
    assert list(cfg['merging']['levels']) == list(args.levels), cfg['merging']['levels']
    if args.finalize:
        return finalize(args, cfg)

    print(f'0. dataset {args.dataset} -> {args.out}')
    print('1. HR templates')
    build_templates(args, cfg)
    levels, principal = prepare(args, cfg)
    for name, level in levels.items():
        tag = '  <- image synthesised from this level (IT)' if name == principal else ''
        print(f'    level {name:14s} {len(level.labels):4d} labels{tag}')

    import torch
    gpus = args.gpus or [str(i) for i in range(torch.cuda.device_count())]
    devices = [f'cuda:{g}' for g in gpus] or ['cpu']
    print(f'\n2. {args.n} images ({args.start}..{args.start + args.n - 1}) on {devices}')
    t0 = time.time()
    argv = [sys.executable, '-u', __file__, '--dataset', args.dataset, '--out', args.out,
            '--labels', args.labels, '-n', str(args.n), '--start', str(args.start),
            '--seed', str(args.seed), '--dtype', args.dtype,
            '--n-workers', str(len(devices))] + (['--overwrite'] if args.overwrite else [])
    procs = [subprocess.Popen(argv + ['--worker', str(w), '--device', dev])
             for w, dev in enumerate(devices)]
    codes = [p.wait() for p in procs]
    print(f'    done in {(time.time() - t0) / 60:.1f} min, worker exit codes {codes}')

    print('\n3. finished cases')
    finalize(args, cfg)
    if any(codes):
        sys.exit('some workers failed: run the same command again to finish the missing cases')


if __name__ == '__main__':
    main()

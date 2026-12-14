"""Build the nnU-Net raw dataset of one experiment from its synthetic data version.

    experiments/nnunet/<exp>/train/nnUNet_raw/Dataset<ID>_<name>/
        imagesTr/synth_<i>_0000.nii.gz  hard link to data/synthetic/<...>/images/synth_<i>.nii.gz (no extra disk)
        labelsTr -> data/synthetic/<...>/labels/<label_space>/   (relative symlink)
        label_space.json                copy of data/synthetic/<...>/label-spaces/<label_space>.json
                                        (index <-> raw value and name, to map predictions back)
        dataset.json                    nnU-Net description (same content the generator used to write)

The experiment is read from <exp>/config.yaml (train_data, label_space, nnunet.dataset_id/name).
Already existing links are kept, so it can be re-run (e.g. after more images were generated).
Was part of generate-data/generate.py before the reorganization (2026-11-26).

    python make_raw.py --exp e003_nxb18_synth-fixed-nxb18_resencM
    python make_raw.py --exp <folder> --out /tmp/check      # build it somewhere else (test)
"""
import argparse
import json
import os
from pathlib import Path

import yaml

ME_ROOT = Path(__file__).resolve().parents[3]          # models_experiments


def exp_dir(exp):
    p = Path(exp)
    return p.resolve() if p.is_dir() else ME_ROOT / 'experiments' / 'nnunet' / exp


def dataset_json(space, name, level, principal, n):
    """Same fields and label names as generate.py --finalize wrote them."""
    names, seen = [], set()
    for i, (nm, v) in enumerate(zip(space['names'], space['values'])):
        nm = 'background' if i == 0 else (nm if nm not in seen else f'{nm}_{v}')
        seen.add(nm)
        names.append(nm)
    return dict(
        channel_names={'0': 'synthetic'},
        labels={nm: i for i, nm in enumerate(names)},
        numTraining=n,
        file_ending='.nii.gz',
        name=name,
        description=f'Synthetic images (generator_double_tree), level {level}; image '
                    f'synthesised from level {principal}. Labels are indices; '
                    f'label_space.json maps them to raw values.',
        level=level,
        original_label_values=space['values'],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--exp', required=True, help='experiment id or folder')
    p.add_argument('--out', default=None, help='nnUNet_raw folder (default <exp>/train/nnUNet_raw)')
    args = p.parse_args()

    ed = exp_dir(args.exp)
    cfg = yaml.safe_load((ed / 'config.yaml').read_text())
    d, nn = cfg['train_data'], cfg['nnunet']
    data = ME_ROOT / 'data' / 'synthetic' / d['origin'] / d['intensity_tree'] / d['version']
    net = cfg['label_space']
    levels = json.loads((data / 'label-spaces' / 'levels.json').read_text())   # level -> label space
    level = {v: k for k, v in levels.items()}[net]
    principal = json.loads((data / 'config.json').read_text())['merging']['principal']

    raw = Path(args.out) if args.out else ed / 'train' / 'nnUNet_raw'
    ds = raw / nn['dataset_name']
    (ds / 'imagesTr').mkdir(parents=True, exist_ok=True)
    labels = data / 'labels' / net
    link = ds / 'labelsTr'
    if link.is_symlink() or link.exists():
        assert link.resolve() == labels.resolve(), f'{link} points to {link.resolve()}, expected {labels}'
    else:
        link.symlink_to(os.path.relpath(labels, ds))

    n_new = 0
    cases = []
    for lab in sorted(labels.glob('*.nii.gz')):
        case = lab.name[:-len('.nii.gz')]
        img = data / 'images' / f'{case}.nii.gz'
        if not (img.exists() and (data / 'meta' / 'plans' / f'{case}.json').exists()):
            continue                                    # case not finished by the generator
        dst = ds / 'imagesTr' / f'{case}_0000.nii.gz'
        if not dst.exists():
            os.link(img, dst)
            n_new += 1
        cases.append(case)

    space = json.loads((data / 'label-spaces' / f'{net}.json').read_text())
    (ds / 'label_space.json').write_text((data / 'label-spaces' / f'{net}.json').read_text())
    with open(ds / 'dataset.json', 'w') as f:
        json.dump(dataset_json(space, nn['dataset_name'], level, principal, len(cases)), f, indent=2)
    print(f'{ds}: {len(cases)} cases ({n_new} new hard links), labelsTr -> {labels}, '
          f'{len(space["values"])} labels (level {level})')


if __name__ == '__main__':
    main()

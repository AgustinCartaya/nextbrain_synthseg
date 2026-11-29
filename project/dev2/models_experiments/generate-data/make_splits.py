"""Write the leave-one-template-out split (one fold per template) of a synthetic data version.

The images of a data version come from a few label templates (nxb-5subj: case-1..case-5). A random
split would put images of the same anatomy in train and val, so there is one fold per template: fold k
validates on every image of template k and trains on the rest. The template of each image is read from
its own generator plan (meta/plans/synth_XXXXX.json, field "template"), never from its index, so the
images may be assigned to templates in any order (sequential i % n_templates today, random later).
Folds are ordered by template name; the split is called <n_templates>fold-by-template.

The split belongs to the data version, not to a model: every model trained on these images (any
label space, any family) uses the same file.

    data/synthetic/<origin>/<intensity_tree>/<version>/splits/
        <n>fold-by-template.json             [{"train": [...], "val": [...]}, ...]   (fold k = template k held out;
                                              nnU-Net splits_final.json format)
        <n>fold-by-template_templates.json   {"0": "case-1", ...}                    (template held out per fold)

Only finished cases are used (plan, image and every label map present). If the split already exists
it is not rewritten: it is recomputed and must be identical (a finished data version never changes,
rule 2); use --check to only compare.

    python make_splits.py --dataset nxb-5subj_nxb16_v0            # config name, as generate.py
    python make_splits.py --data_dir ../data/synthetic/nxb-5subj/nxb16/v0
    python make_splits.py --dataset nxb-5subj_nxb16_v0 --out /tmp/check   # write elsewhere (test)

Before 2026-11-26 the split was computed per nnU-Net dataset by experiments/nnunet/code/make_splits.py
(same algorithm, same output); the nnU-Net code now only copies this file (experiments/nnunet/code/copy_split.py).
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent          # models_experiments/generate-data
ME_ROOT = HERE.parent
def template_name(path):
    """Template file -> subject name: case-1_hr0.2mm.nii.gz -> case-1 (sub_01_hr0.2mm.nii.gz -> sub_01)."""
    name = re.sub(r'\.nii(\.gz)?$', '', Path(path).name)
    return re.sub(r'_hr[0-9.]+mm$', '', name)


def data_dir(args):
    if args.data_dir:
        return Path(args.data_dir).resolve()
    run = json.loads((HERE / 'configs' / args.dataset / 'run.json').read_text())
    return ME_ROOT / run['out']


def finished_cases(d):
    """Cases with a plan, an image and a label map in every labels/<space>/ (as generate.py --finalize)."""
    spaces = sorted(p for p in (d / 'labels').iterdir() if p.is_dir())
    assert spaces, f'no labels/<space>/ in {d}'
    cases = []
    for plan in sorted((d / 'meta' / 'plans').glob('*.json')):
        c = plan.stem
        if (d / 'images' / f'{c}.nii.gz').exists() and all((s / f'{c}.nii.gz').exists() for s in spaces):
            cases.append(c)
    return cases


def make_split(d, cases):
    by_template = defaultdict(list)
    for c in cases:
        plan = json.loads((d / 'meta' / 'plans' / f'{c}.json').read_text())
        assert plan['case'] == c, (plan['case'], c)
        by_template[template_name(plan['template'])].append(c)
    templates = sorted(by_template)
    splits = []
    for t in templates:
        val = set(by_template[t])
        splits.append({'train': [c for c in cases if c not in val], 'val': sorted(val)})
        print(f'fold {len(splits) - 1}: val = {t} ({len(val)} cases), train = {len(cases) - len(val)}')
    return splits, dict(enumerate(templates))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--dataset', help='config name in generate-data/configs/ (e.g. nxb-5subj_nxb16_v0)')
    g.add_argument('--data_dir', help='data version folder')
    p.add_argument('--out', help='write the split here instead of <data version>/splits (test)')
    p.add_argument('--check', action='store_true', help='only compare with the existing split')
    args = p.parse_args()

    d = data_dir(args)
    cases = finished_cases(d)
    print(f'{d}: {len(cases)} finished cases')
    splits, templates = make_split(d, cases)
    split = f'{len(templates)}fold-by-template'
    files = {f'{split}.json': json.dumps(splits, indent=2),
             f'{split}_templates.json': json.dumps({str(k): v for k, v in templates.items()}, indent=2)}

    out = Path(args.out) if args.out else d / 'splits'
    existing = {n: out / n for n in files if (out / n).exists()}
    if args.check or existing:
        bad = [n for n, text in files.items() if not (out / n).exists() or (out / n).read_text() != text]
        if bad:
            sys.exit(f'{out}: {bad} missing or different from the recomputed split. A finished data version '
                     f'is never changed: make a new version (or remove the files only if this version is '
                     f'not finished and no model used them).')
        print(f'{out}: split exists and is identical to the recomputed one')
        return
    out.mkdir(parents=True, exist_ok=True)
    for n, text in files.items():
        (out / n).write_text(text)
    print(f'Wrote {out / f"{split}.json"} ({len(splits)} folds)')


if __name__ == '__main__':
    main()

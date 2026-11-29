"""Give nnU-Net the split of the experiment's data version (run after planning, by 01_preprocess.sh).

    data/synthetic/<...>/splits/<split>.json            -> <exp>/train/nnUNet_preprocessed/<dataset>/splits_final.json
    data/synthetic/<...>/splits/<split>_templates.json  -> .../splits_templates.json
(byte copies; <split> = `split` of config.yaml, e.g. 5fold-by-template)

The split is made once per data version by generate-data/make_splits.py. This script only checks that
it covers exactly the training cases of the raw dataset (labelsTr, numTraining) and copies it.
Before 2026-11-26 the split was computed here (make_splits.py).

    source env.sh <exp> && python copy_split.py
"""
import json
import os
import shutil
import sys
from pathlib import Path


def main():
    data = Path(os.environ['DATA_DIR'])
    split = os.environ['SPLIT']
    name = os.environ['DATASET_NAME']
    raw = Path(os.environ['nnUNet_raw']) / name
    pre = Path(os.environ['nnUNet_preprocessed']) / name

    src = data / 'splits' / f'{split}.json'
    src_t = data / 'splits' / f'{split}_templates.json'
    if not src.exists():
        sys.exit(f'{src} does not exist: run generate-data/make_splits.py for this data version first')

    cases = sorted(f.name[:-len('.nii.gz')] for f in (raw / 'labelsTr').glob('*.nii.gz'))
    n_declared = json.loads((raw / 'dataset.json').read_text())['numTraining']
    assert len(cases) == n_declared, f'{len(cases)} labels but numTraining={n_declared}'
    folds = json.loads(src.read_text())
    for k, f in enumerate(folds):
        assert not set(f['train']) & set(f['val']), f'fold {k}: train and val overlap'
        assert sorted(set(f['train']) | set(f['val'])) == cases, \
            f'fold {k} of {src} does not cover exactly the {len(cases)} training cases of {raw}'

    pre.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, pre / 'splits_final.json')
    if src_t.exists():
        shutil.copyfile(src_t, pre / 'splits_templates.json')
    for k, f in enumerate(folds):
        print(f'fold {k}: val {len(f["val"])} cases, train {len(f["train"])}')
    print(f'Copied {src} -> {pre / "splits_final.json"}')


if __name__ == '__main__':
    main()

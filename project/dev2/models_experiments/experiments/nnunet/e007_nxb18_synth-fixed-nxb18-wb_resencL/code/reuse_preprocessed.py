"""Give e007 the preprocessed data of e006 without preprocessing again (same raw data, same image plan).

Preprocessing depends only on the data and on the plan fields that make the image (spacing,
normalization, resampling, transpose), not on the patch size or the network. e007's whole-image
plan has the same ones as e006's ResEnc M plan (data identifier nnUNetPlans_3d_fullres), so:

    <e007>/train/nnUNet_preprocessed/<dataset>/
        dataset_fingerprint.json           copied from e006 (--fingerprint, before make_plan.py)
        nnUNetPlans_3d_fullres/<case>.b2nd  relative symlink to the shared image store
                                           cache/nnunet-preprocessed/<data>/nnUNetPlans_3d_fullres/ (only read)
        nnUNetPlans_3d_fullres/<case>_seg.b2nd, <case>.pkl   copied from e006 (GT and properties)
        gt_segmentations/                  copied from e006

Nothing is written outside <e007>/train. Checks: the raw dataset.json matches e006's, the image plan of
e007 matches the store's image_plan.json (made by code/share_images.py) and e006's, every case of the
split is present. Copies (not hard links) so e006 can be cleaned up independently.

    source ../../code/env.sh <e007 folder>
    python reuse_preprocessed.py --fingerprint        # before make_plan.py
    python reuse_preprocessed.py                      # after make_plan.py
"""
import argparse
import json
import os
import shutil
from pathlib import Path

IMAGE_FIELDS = ['data_identifier', 'spacing', 'normalization_schemes', 'use_mask_for_norm',
                'resampling_fn_data', 'resampling_fn_data_kwargs']
SRC_EXP = 'e006_nxb18_synth-fixed-nxb18-wb_resencM'
SRC_PLANS = 'nnUNetResEncUNetMPlans'


def image_plan(plans_file, configuration='3d_fullres'):
    plans = json.loads(plans_file.read_text())
    cfg = plans['configurations'][configuration]
    return {'transpose_forward': plans['transpose_forward'], **{k: cfg[k] for k in IMAGE_FIELDS}}


def copy(src, dst):
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copyfile(src, dst)
        return 1
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--fingerprint', action='store_true', help='only copy the dataset fingerprint')
    p.add_argument('--src-exp', default=SRC_EXP)
    p.add_argument('--src-plans', default=SRC_PLANS)
    args = p.parse_args()

    name, plans_name = os.environ['DATASET_NAME'], os.environ['PLANS']
    me = Path(os.environ['ME_ROOT'])
    src_train = me / 'experiments' / 'nnunet' / args.src_exp / 'train'
    src_raw, src_pre = src_train / 'nnUNet_raw' / name, src_train / 'nnUNet_preprocessed' / name
    raw = Path(os.environ['nnUNet_raw']) / name
    pre = Path(os.environ['nnUNet_preprocessed']) / name
    store_root = Path(os.environ['SHARED_PREPROCESSED'])

    a, b = json.loads((raw / 'dataset.json').read_text()), json.loads((src_raw / 'dataset.json').read_text())
    assert a == b, f'{raw}/dataset.json differs from {src_raw}/dataset.json: not the same raw data'
    assert (raw / 'labelsTr').resolve() == (src_raw / 'labelsTr').resolve(), 'labelsTr point to different labels'

    pre.mkdir(parents=True, exist_ok=True)
    if args.fingerprint:
        shutil.copyfile(src_pre / 'dataset_fingerprint.json', pre / 'dataset_fingerprint.json')
        print(f'copied {src_pre / "dataset_fingerprint.json"} -> {pre}')
        return

    plan = image_plan(pre / f'{plans_name}.json')
    src_plan = image_plan(src_pre / f'{args.src_plans}.json')
    store = store_root / plan['data_identifier']
    store_plan = json.loads((store / 'image_plan.json').read_text())
    for ref, what in ((src_plan, args.src_exp), (store_plan, str(store))):
        diff = {k: (ref.get(k), plan[k]) for k in plan if ref.get(k) != plan[k]}
        assert not diff, f'image plan differs from {what} (theirs, ours): {diff}'

    src = src_pre / plan['data_identifier']
    dst = pre / plan['data_identifier']
    dst.mkdir(exist_ok=True)
    cases = sorted(f.name[:-len('.pkl')] for f in src.glob('*.pkl'))
    n_img = n_copied = 0
    for c in cases:
        shared = store / f'{c}.b2nd'
        assert shared.is_file(), f'{shared} missing in the shared store'
        link = dst / f'{c}.b2nd'
        if not link.is_symlink():
            assert not link.exists(), f'{link} exists and is not a link'
            link.symlink_to(os.path.relpath(shared, dst))
            n_img += 1
        n_copied += copy(src / f'{c}_seg.b2nd', dst / f'{c}_seg.b2nd') + copy(src / f'{c}.pkl', dst / f'{c}.pkl')

    gt_src, gt_dst = src_pre / 'gt_segmentations', pre / 'gt_segmentations'
    gt_dst.mkdir(exist_ok=True)
    n_gt = sum(copy(f, gt_dst / f.name) for f in sorted(gt_src.glob('*.nii.gz')))
    shutil.copyfile(raw / 'dataset.json', pre / 'dataset.json')

    raw_cases = sorted(f.name[:-len('.nii.gz')] for f in (raw / 'labelsTr').glob('*.nii.gz'))
    assert cases == raw_cases, f'{len(cases)} preprocessed cases in {src}, {len(raw_cases)} in labelsTr'
    assert len(list(gt_dst.glob('*.nii.gz'))) == len(cases), 'gt_segmentations incomplete'
    assert all(f.exists() for f in dst.glob('*.b2nd')), 'dangling symlink'
    print(f'{dst}: {len(cases)} cases ({n_img} new image links -> {store}, {n_copied} seg/pkl files copied); '
          f'{gt_dst}: {n_gt} files copied')


if __name__ == '__main__':
    main()

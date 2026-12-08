"""Write the nnU-Net plan of e007: ResEnc L, 3d_fullres, patch = the whole image (batch 1).

nnUNetPlannerResEncL caps the patch at the median image shape and then shrinks it until the
network fits in 24 GB (e006, ResEnc M: 112x160x128 patches of 358x489x401 images). Here the
3d_fullres patch is forced instead to the largest image of the dataset (shapes_after_crop of the
fingerprint, all cases), rounded up to what the network needs (divisible by 2**n_pool):
    max shape 378x504x423 -> patch 384x512x448, 7 stages (strides 1,2,2,2,2,2,2), batch 1
Every training image fits in one patch (nnU-Net pads it), so no random cropping, and inference
on images of that size is a single sliding-window tile. Everything else (spacing 0.4 mm, z-score,
resampling, ResEnc L features and blocks per stage) is what nnUNetPlannerResEncL would write,
so the preprocessed data (data identifier nnUNetPlans_3d_fullres) is the same as e006's.

Only 3d_fullres is kept in the plans file (no 2d, no lowres/cascade).
Measured (H200, AMP, ResEnc L, Dice+CE with deep supervision): see NOTES.md.

    source ../../code/env.sh <e007 folder> && python make_plan.py [--margin 0] [--patch 384 512 448]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from nnunetv2.experiment_planning.experiment_planners.network_topology import get_pool_and_conv_props
from nnunetv2.experiment_planning.experiment_planners.residual_unets.residual_encoder_unet_planners import \
    nnUNetPlannerResEncL
from nnunetv2.utilities.json_export import recursive_fix_for_json_export


class nnUNetPlannerResEncLWholeImage(nnUNetPlannerResEncL):
    """nnUNetPlannerResEncL whose 3d_fullres patch is a given (whole-image) shape, batch size 1."""

    def __init__(self, dataset_name_or_id, whole_patch, plans_name='nnUNetResEncUNetLWholeImagePlans'):
        super().__init__(dataset_name_or_id, plans_name=plans_name)
        self.whole_patch = [int(i) for i in whole_patch]
        self.vram_estimate_gb = None

    def get_plans_for_configuration(self, spacing, median_shape, data_identifier, approximate_n_voxels_dataset,
                                    _cache):
        plan = super().get_plans_for_configuration(spacing, median_shape, data_identifier,
                                                   approximate_n_voxels_dataset, _cache)
        if data_identifier != self.generate_data_identifier('3d_fullres'):
            return plan
        # same topology rule as the planner, but from the whole-image patch (it pads the patch up to 2**n_pool)
        _, strides, kernels, patch, _ = get_pool_and_conv_props(spacing, self.whole_patch,
                                                                 self.UNet_featuremap_min_edge_length, 999999)
        n = len(strides)
        a = plan['architecture']['arch_kwargs']
        a.update({
            'n_stages': n,
            'features_per_stage': tuple(min(self.UNet_max_features_3d, self.UNet_base_num_features * 2 ** i)
                                        for i in range(n)),
            'kernel_sizes': kernels,
            'strides': strides,
            'n_blocks_per_stage': self.UNet_blocks_per_stage_encoder[:n],
            'n_conv_per_stage_decoder': self.UNet_blocks_per_stage_decoder[:n - 1],
        })
        plan['patch_size'] = tuple(int(i) for i in patch)
        plan['batch_size'] = 1
        est = self.static_estimate_VRAM_usage(plan['patch_size'], 1, len(self.dataset_json['labels']),
                                              plan['architecture']['network_class_name'], a,
                                              plan['architecture']['_kw_requires_import'])
        # planner's own scale: UNet_reference_val_3d <-> 24 GB at batch 2 (rough, it was fitted on small patches)
        self.vram_estimate_gb = float(est / self.UNet_reference_val_3d * self.UNet_reference_val_corresp_GB
                                      * 1 / self.UNet_reference_val_corresp_bs_3d)
        return plan


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--dataset', default=os.environ.get('DATASET_NAME'))
    p.add_argument('--plans', default=os.environ.get('PLANS', 'nnUNetResEncUNetLWholeImagePlans'))
    p.add_argument('--margin', type=int, default=0,
                   help='voxels added to the largest image shape on every axis before rounding up')
    p.add_argument('--patch', type=int, nargs=3, default=None,
                   help='patch size to use instead of the largest image shape (still rounded up to 2**n_pool)')
    args = p.parse_args()

    pre = Path(os.environ['nnUNet_preprocessed']) / args.dataset
    fp = json.loads((pre / 'dataset_fingerprint.json').read_text())
    spacings = np.array(fp['spacings'])
    assert np.allclose(spacings, spacings[0]), 'images with different spacings: the shapes would change on resampling'
    shapes = np.array(fp['shapes_after_crop'])
    if args.patch:
        target = np.array(args.patch)
    else:
        target = shapes.max(0) + args.margin
    print(f'{len(shapes)} images, shape after crop min {shapes.min(0)} median {np.median(shapes, 0)} '
          f'max {shapes.max(0)}; target {target}')

    planner = nnUNetPlannerResEncLWholeImage(args.dataset, target, plans_name=args.plans)
    planner.whole_patch = list(np.array(target)[planner.determine_transpose()[0]])   # plans are in transposed axes
    plans = planner.plan_experiment()

    # keep only 3d_fullres (save_plans merges configurations of an existing file, so write the file directly)
    plans['configurations'] = {'3d_fullres': plans['configurations']['3d_fullres']}
    plans['experiment_planner_used'] = 'nnUNetPlannerResEncLWholeImage (e007/code/make_plan.py)'
    recursive_fix_for_json_export(plans)
    (pre / f'{args.plans}.json').write_text(json.dumps(plans, indent=4))

    c = plans['configurations']['3d_fullres']
    assert all(ps >= s for ps, s in zip(c['patch_size'], shapes.max(0)[plans['transpose_forward']])) or args.patch, \
        'patch smaller than the largest image'
    print(f'\n{pre / (args.plans + ".json")}: 3d_fullres patch {c["patch_size"]}, batch {c["batch_size"]}, '
          f'{c["architecture"]["arch_kwargs"]["n_stages"]} stages, strides {c["architecture"]["arch_kwargs"]["strides"]}, '
          f'data {c["data_identifier"]}; planner VRAM estimate ~{planner.vram_estimate_gb:.0f} GB (measured: NOTES.md)')


if __name__ == '__main__':
    main()

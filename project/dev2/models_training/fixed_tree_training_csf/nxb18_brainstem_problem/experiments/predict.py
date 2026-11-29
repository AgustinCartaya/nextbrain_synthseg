"""Predict the inputs/<cond>/ images with fold 0 of nxb16 and nxb18 -> preds/<net>/<cond>/<case>.nii.gz
Usage: python predict.py <gpu> <net> [conds...]   (env nnunet)"""
import sys, torch
from pathlib import Path
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
M = Path('/home/agustin/phd/synthseg_nextbrain/project/dev2/models_training')
RES = {'nxb16': M / 'fixed_tree_training/models/nxb16/nnUNet_results/Dataset102_nxb16/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres',
       'nxb18': M / 'fixed_tree_training_csf/models/nxb18/nnUNet_results/Dataset102_nxb18/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres'}
HERE = Path(__file__).resolve().parent
if __name__ == '__main__':
    gpu, net, *conds = sys.argv[1:]
    conds = conds or sorted(p.name for p in (HERE / 'inputs').iterdir())
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                        device=torch.device('cuda', int(gpu)), verbose=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(str(RES[net]), use_folds=(0,), checkpoint_name='checkpoint_final.pth')
    for c in conds:
        out = HERE / 'preds' / net / c; out.mkdir(parents=True, exist_ok=True)
        p.predict_from_files(str(HERE / 'inputs' / c), str(out), save_probabilities=False, overwrite=False,
                             num_processes_preprocessing=2, num_processes_segmentation_export=2)
        print(net, c, 'done', flush=True)

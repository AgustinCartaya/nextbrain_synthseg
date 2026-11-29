# nxb18 nnU-Net on synthetic images with ventricles and CSF (fixed tree)

Same pipeline as `../fixed_tree_training/` (nxb16), with two labels more: the 1000 synthetic
images of `generate_data/` are made from label maps with ventricles and CSF, and synthesised from
**nxb18** = the 16 nxb16 classes + ventricles (17) + CSF (18). One nnU-Net v2 (3d_fullres,
ResEnc M) is trained on nxb18. The generator also writes the GT of `nxbsimplified_csf`, which can
be trained later with the same scripts.

| net                 | dataset                          | labels | status |
|---------------------|----------------------------------|--------|--------|
| `nxb18`             | `Dataset102_nxb18`               | 19     | trained |
| `nxbsimplified_csf` | `Dataset101_nxbsimplified_csf`   | 233    | raw dataset only |

Progress, decisions and warnings of the run: `DONE.txt`. Plan: `TODO.txt`.

## Layout
```
fixed_tree_training_csf/
  env.sh                         paths of one net: source env.sh <net>
  01_preprocess.sh .. 06_predict.sh   the steps below, in order
  make_splits.py, share_images.py, map_labels.py   helpers called by the steps
  generate_data/                 generator script, config and logs (see generate_data/README.md)
  data_shared/
    generation/                  generator output, shared by the nets
      images/  labels/<net>/  plans/  templates/  trees/  config.json
    shared_preprocessed/nnUNetPlans_3d_fullres/   preprocessed images, once for all the nets
    test -> ../../fixed_tree_training/data_shared/test   MRIxFields test set (symlink, not copied)
  models/<net>/                  one folder per net = its nnU-Net roots
    nnUNet_raw/  nnUNet_preprocessed/  nnUNet_results/  logs/
    predictions/mrixfields/      predict.sh + predictions <contrast>/<field>/<case>.nii.gz
    evaluation/mrixfields/       nextbrain_nxb18/ (16 structures vs NextBrain),
                                 supersynth_ventricles_csf/ (ventricles, CSF vs SuperSynth)
```
`source env.sh <net>` points `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results` to
`models/<net>/`. Details of the shared images and the splits: see `../fixed_tree_training/README.md`
(identical mechanism).

## Run everything, step by step
From this folder, env `nnunet` for nnU-Net commands, `nxb` for the generator and the evaluation.

**0. Generate the images** (env `nxb`): `generate_data/launch.sh --gpus 1 2 3`.

**1. Check that the generator has finished:**
```bash
grep -H numTraining models/*/nnUNet_raw/*/dataset.json      # "numTraining": 1000
```
**2. Preprocess** (plan + preprocess + shared images + template split, a few hours):
```bash
nohup bash 01_preprocess.sh nxb18 > preprocess_nxb18.log 2>&1 &
```
**3. Check:** `grep -h "fold\|linked" models/nxb18/logs/preprocess_*.log` (5 folds of 200
validation cases), `ls data_shared/shared_preprocessed/nnUNetPlans_3d_fullres/*.b2nd | wc -l` (1000).

**4. Train the 5 folds** in the background (resume with `EXTRA="--c"`, same command):
```bash
export nnUNet_n_proc_DA=12
bash 03_launch_folds.sh nxb18 "1 2 3"
```
Follow: `tail -f models/nxb18/logs/train_*_fold0.log`. Stop: `pkill -f "nnUNetv2_train 102"`.

**5. Cross-validation, final network and cleanup:**
```bash
bash 04_crossval.sh nxb18
bash 05_cleanup.sh nxb18
```
**6. Segment new images:** `bash 06_predict.sh nxb18 <input_dir> <output_dir> [gpu] [folds]`
(input `<case>_0000.nii.gz`; output in raw label values 0..18). MRIxFields:
`bash models/nxb18/predictions/mrixfields/predict.sh "1 2 3"`.

**7. Evaluate on MRIxFields** (env `nxb`): see `models/nxb18/evaluation/mrixfields/*/`.

## Results
Cross-validation on synthetic images (step 5):

| net | CV Dice (mean over labels) | per fold (held-out template case-1..5) | postprocessing |
|---|---|---|---|
| `nxb18` (18 labels) | 0.822 (0.822 after pp) | 0.809 0.826 0.838 0.816 0.820 | largest component of WM, GM, pallidum, gray hypothalamus (+0.0001; not applied to MRIxFields) |
| `nxb18`, only the 16 nxb16 labels | 0.819 | 0.805 0.823 0.835 0.812 0.818 | |
| `nxb16` (reference, `../fixed_tree_training`) | 0.829 | 0.814 0.832 0.844 0.823 0.831 | largest component of pallidum and gray hypothalamus |

Per label (CV Dice, 1000 validation images): new labels **ventricles 0.926**, **CSF 0.766**. The 16
shared labels are 0.00–0.03 lower than in nxb16 (largest drops: hippocampal WM −0.030, cerebellum
GM −0.027, gray hypothalamus −0.024, cerebellar other −0.017; pallidum and white hypothalamus equal).
The two CVs are **not on the same images** (different generation, and the nxb18 label maps have CSF
and ventricles where nxb16 had background), so this compares the tasks, not only the nets.
Log: `models/nxb18/logs/crossval_stdout.log`; details: `models/nxb18/nnUNet_results/Dataset102_nxb18/inference_information.json`.

MRIxFields (step 7), mean Dice of the 16 shared structures vs NextBrain, paired with nxb16 (948 cases):

| | T1w 3T | T1w 7T | FLAIR 3T | FLAIR 7T | T2w 3T | T2w 7T |
|---|---|---|---|---|---|---|
| nxb16 | 0.628 | 0.641 | 0.611 | 0.594 | 0.505 | 0.508 |
| **nxb18** | **0.641** | **0.643** | **0.606** | **0.602** | **0.602** | **0.589** |
| cases improved | 91 % | 64 % | 50 % | 71 % | 100 % | 100 % |

Ventricles / CSF vs SuperSynth: ventricle Dice 0.86–0.87 (T1w), 0.81–0.83 (T2w), 0.74–0.80 (FLAIR);
CSF Dice 0.63–0.71 (definition mismatch, see the summary). nxb18 fixes the T2w ventricle filling of nxb16
(T2w caudate volume error +125 % → −1 %); the FLAIR 3T `sub-P*` scans get worse in the brainstem.
Details: `models/nxb18/evaluation/mrixfields/nextbrain_nxb18/results_summary.md` and `results_visual.ipynb`;
open points: `models/nxb18/evaluation/TODO.txt`.

## Disk use (2026-11-25)
| path | size |
|---|---|
| `data_shared/shared_preprocessed/` | 55 GB |
| `data_shared/generation/` | 4.7 GB |
| `models/nxb18/nnUNet_raw/` | 28 GB |
| `models/nxb18/nnUNet_preprocessed/` | 11 GB |
| `models/nxb18/nnUNet_results/` (5 folds, no validation probabilities) | 10 GB |
| `models/nxb18/predictions/mrixfields/` (948 segmentations; `_work/` deleted) | 1.9 GB |
| whole folder (without the `data_shared/test` symlink) | ~109 GB |

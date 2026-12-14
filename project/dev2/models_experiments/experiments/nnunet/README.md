# nnU-Net experiments

nnU-Net v2 (3d_fullres, ResEnc M by default) trained on a synthetic data version. One folder per
experiment (`<exp_id>/`), all run with the code in `code/` (one copy). Rules and the full procedure
(and how to add another family): `../../ORGANIZATION.md`.

| exp | data | label space | status | MRIxFields evaluations |
|---|---|---|---|---|
| e001_nxb16_synth-fixed-nxb16_resencM | nxb-5subj/nxb16/v0 | nxb16 (17) | evaluated | nextbrain_nxb16: complete_ens5, hemis_fold0 |
| e002_nxbsupersynth_synth-fixed-nxb16_resencM | nxb-5subj/nxb16/v0 | nxbsupersynth (19) | evaluated | supersynth_nxbsupersynth: complete_ens5 |
| e003_nxb18_synth-fixed-nxb18_resencM | nxb-5subj-csf/nxb18/v0 | nxb18 (19) | evaluated | nextbrain_nxb18, supersynth_ventricles-csf: complete_ens5, hemis_fold0 |
| e006_nxb18_synth-fixed-nxb18-wb_resencM | nxb-5subj-wb/nxb18/v0 | nxb18 (19) | evaluated (fold 0) | 7T: nextbrain_nxb18, supersynth_ventricles-csf: complete_fold0 |

## Layout of an experiment

```
<exp_id>/
  config.yaml          what it is: data version, split, label space, nnU-Net id/plans/trainer, parent
  NOTES.md             why, results in one line, history; notes/ = original notes (verbatim)
  train/               the nnU-Net roots of this experiment (source code/env.sh <exp> points nnU-Net here)
    nnUNet_raw/Dataset<ID>_<space>/
      imagesTr/        hard links to data/synthetic/<...>/images/  (0 extra disk)
      labelsTr ->      data/synthetic/<...>/labels/<space>/        (relative symlink)
      dataset.json, label_space.json                               (made by code/make_raw.py)
    nnUNet_preprocessed/Dataset<ID>_<space>/
      nnUNetPlans_3d_fullres/<case>.b2nd -> cache/nnunet-preprocessed/<data>/...  (shared images)
      <case>_seg.b2nd, <case>.pkl, plans, splits (this experiment's own)
    nnUNet_results/    checkpoints, validation, crossval_results_*, postprocessing.pkl
    logs/
  predictions/<test_set>/<variant>/<contrast>/<field>/<case>.nii.gz   + run.sh, logs/, meta/, _work/
  evaluation/<test_set>/<gt_source>_<label_space>/<variant>/          + run.sh, results/, meta/
```

## Run an experiment

All scripts take the experiment id (or its absolute folder) and are run from anywhere, env `nnunet`
(the evaluation: env `nxb`).

```bash
C=experiments/nnunet/code
# 0. folder + config.yaml (copy one; new exp_id, data, label_space, nnunet.dataset_id = data_id of the data version in registry/datasets.csv, dataset_name = Dataset<data_id>_<label_space>)
# 1. raw dataset (links to data/) + plan + preprocess + shared images + template split (hours)
nohup bash $C/01_preprocess.sh e00X-... > /tmp/pre.log 2>&1 &
# 2. train the 5 folds in the background (GPUs round-robin)
bash $C/03_launch_folds.sh e00X-... "0 1 2 3"        # or one fold in the foreground: 02_train.sh <exp> <fold> <gpu>
# 3. cross-validation summary + postprocessing, then free the .npz
bash $C/04_crossval.sh e00X-...; bash $C/05_cleanup.sh e00X-...
# 4. predict the test set: whole images, 5-fold ensemble -> predictions/mrixfields/complete_ens5
bash $C/predict_testset.sh e00X-... "0 1 2 3"
#    hemispheres, fold 0 -> predictions/mrixfields/hemis_fold0 (predict + merge)
bash $C/run_hemis.sh e00X-... "0 1 2 3"
# 5. evaluate (env nxb), see evaluation/README.md
```

| script | what |
|---|---|
| `env.sh <exp>` | reads `config.yaml`, exports nnUNet_raw/preprocessed/results (= `<exp>/train/...`), DATASET_ID/NAME, PLANS, TRAINER, SHARED_PREPROCESSED, PLANS_DIR |
| `make_raw.py --exp <exp>` | raw dataset from the data version (hard links + symlink + dataset.json) |
| `01_preprocess.sh` | make_raw (if needed) + `nnUNetv2_plan_and_preprocess` + `share_images.py` + `copy_split.py` |
| `02_train.sh`, `03_launch_folds.sh` | train one fold / launch several in the background |
| `04_crossval.sh`, `05_cleanup.sh` | CV summary + postprocessing; delete validation .npz |
| `06_predict.sh <exp> <in> <out>` | predict any folder (ensemble + postprocessing + raw label values) |
| `predict_testset.sh <exp>` | predict a whole test set tree on several GPUs (`IN`, `OUT`, `FOLDS` to change) |
| `predict_hemis.sh`, `merge_hemis.sh`, `run_hemis.sh` | hemisphere pipeline (fold `FOLD`, default 0) |
| `share_images.py` | keep the preprocessed images once in `cache/` for all experiments on the same data |
| `copy_split.py` | copies the data version's split (`data/.../splits/<split>.json`, made by `generate-data/make_splits.py`) to `splits_final.json` |
| `map_labels.py` | nnU-Net label indices -> raw label values (`label_space.json`) |

Before the reorganization (2026-11-26) these scripts were copied in `models_training/fixed_tree_training*/`
and took a net name (`nxb16`) instead of an experiment.

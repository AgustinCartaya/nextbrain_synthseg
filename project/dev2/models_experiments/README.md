# models_experiments

Data, models and evaluations of the synthseg_nextbrain project. Replaces `../models_training/`
(reorganized on 2026-11-26; full rules and step-by-step procedures in `ORGANIZATION.md`; the old folder was not
modified and can be deleted when this one has been used for a while).

```
models_experiments/
├── README.md                 this file: layout + rules (short)
├── ORGANIZATION.md           the long version: rules, procedures (data, training, prediction, evaluation, new family)
├── registry/                 small CSV tables, the single source of truth
│   ├── datasets.csv          every data version / test set
│   ├── experiments.csv       every trained model (status, data, label space, parent)
│   └── label-spaces.csv      label spaces, trees and merge scripts (in ../simplified_trees_and_labels)
├── data/
│   ├── synthetic/<origin>/<intensity_tree>/<version>/      TRAIN + VAL (immutable once finished)
│   │       images/  labels/<label_space>/  label-spaces/  splits/  meta/  logs/  config.json  README.md
│   └── real/<test_set>/                                    TEST only
│           images/<input_form>/  gt/<gt_source>/<label_space>/  README.md
├── generate-data/            code that makes data/synthetic (generate.py, launch.sh, configs/<dataset>/)
├── experiments/<family>/
│   ├── README.md             how to run an experiment of this family
│   ├── code/                 the family code (one copy for all its experiments)
│   └── <exp_id>/             one trained model
│           config.yaml  NOTES.md  notes/  train/  predictions/<test_set>/<variant>/
│           evaluation/<test_set>/<gt_source>_<label_space>/<variant>/  (+ _comparisons/)
├── evaluation/
│   ├── code/                 evaluate_nextbrain.py, evaluate_supersynth.py, compare.py, rank.py, leaderboard.py
│   └── <test_set>/<label_space>/   rankings / comparisons between experiments
│
│   An evaluation leaf (<gt_source>_<label_space>/<variant>/) scores ONE prediction against ONE reference:
│   its results, results-summary.md and results-visual.ipynb mention no other variant, model or reference.
│   Variant vs variant of the same experiment → <exp>/evaluation/<test_set>/<gt>/_comparisons/<a>_vs_<b>/;
│   experiment vs experiment → evaluation/<test_set>/<label_space>/<a>_vs_<b>/ (each with its own notebook).
├── studies/                  investigations that cross experiments (no new trained model)
└── cache/                    deletable, rebuilt by scripts (nnU-Net preprocessed images)
```

## Names

| what | pattern | example |
|---|---|---|
| synthetic data version | `<origin>/<intensity_tree>/v<N>` | `nxb-5subj/nxb16/v0` |
| generator config | `generate-data/configs/<origin>_<intensity_tree>_v<N>/` | `nxb-5subj_nxb16_v0` |
| label space | one field | `nxb16`, `nxbsimplified-csf` |
| split | one field | `5fold-by-template` |
| experiment | `e<NNN>_<label_space>_<short>` (number = order, unique) | `e003_nxb18_synth-fixed-nxb18_resencM` |
| nnU-Net dataset | `Dataset<data_id>_<label_space>` (rule 9) | `Dataset002_nxb18` |
| prediction variant | `<input_form>_<folds>` | `complete_ens5`, `hemis_fold0` |
| evaluation folder | `<gt_source>_<label_space>` | `nextbrain_nxb16`, `supersynth_ventricles-csf` |
| comparison | `<candidate>_vs_<reference>` | `hemis_fold0_vs_complete_ens5`, `e003_vs_e001` |
| study | `<YYYY-MM>_<description>` | `2026-11_nxb18-brainstem-problem` |
| result table / document | `<what>[_<grouping>]` | `per-case.csv`, `summary_contrast-field.csv`, `results-visual.ipynb` |

**Convention** (since 2026-11-26): `_` separates fields, `-` joins the words of one field or a date
(`2026-11-26_client-report_v2.pdf` = date, description, version). A field never contains `_`.
Exceptions:
- code files (`.py`, `.sh`) stay `snake_case` (Python cannot import a name with `-`); so do CSV
  columns and YAML / JSON keys (`exp_id`, `label_space`, `nxb_all`);
- a leading `_` marks an internal folder, not a field: `_work/`, `_comparisons/`;
- names set by tools keep their form: nnU-Net (`nnUNet_raw`, `Dataset002_nxb18`,
  `nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres`, `synth_00000_0000.nii.gz`), BIDS
  (`sub-P0001_ses-3T_T1w`), generator templates (`case-1_hr0.2mm.nii.gz`);
- names outside `models_experiments` are not changed (e.g. `simplified_trees_and_labels/data/outputs/
  nxbsimplified_csf/` is the source of the label space `nxbsimplified-csf`);
- records of past runs keep the names they were written with (logs, `notes/`, `meta/`).
`resencM` keeps its capital M (nnU-Net's "ResEnc M").

**intensity tree ≠ label space.** The intensity tree is a property of the images (which tissues get
distinct intensities); the label space is what a model learns to segment (a folder of `labels/`).
e.g. e002 learns nxbsupersynth on images whose intensity tree is nxb16.

## Rules

1. **Where does a change go?**
   - changes the images (label maps, intensity tree, generator parameters) → new data version
     `data/synthetic/<origin>/<intensity_tree>/v<N+1>` (new config in `generate-data/configs/`);
   - only a new GT of existing images (a new merge of the base labels) → new `labels/<space>/`
     (+ `label-spaces/<space>.json`) in the existing version; nothing existing is edited;
   - needs retraining (data, label space, loss, architecture, hyper-parameters, split) → **new
     experiment** with `parent:` in its `config.yaml`;
   - only changes inference (hemis / complete, folds, TTA, checkpoint, postprocessing) → new
     prediction variant in the same experiment;
   - only changes scoring (another GT, mapping, metric) → new evaluation folder / results;
   - the folds of a cross-validation are part of one experiment, not variants.
2. **Data is immutable**: a finished version is never regenerated or edited in place.
3. **Synthetic = train + val, real = test.** Never train or tune on `data/real/`. Validation = a split
   file in `splits/`, never a separate folder.
4. **One home per file.** Everything else links to it (hard link / symlink, made by a script) or
   refers to it by id. Large shared files: `imagesTr` = hard links to `data/.../images`, `labelsTr` =
   symlink to `data/.../labels/<space>`, preprocessed images = symlinks to `cache/`.
5. **Code lives next to what it produces**, one copy at the level where it is shared:
   `generate-data/` → data, `experiments/<family>/code/` → experiments of that family,
   `evaluation/code/` → evaluations and comparisons. Inside data / experiment folders: only
   `config.yaml`, `run.sh` (the exact command), `meta/` (automatic copies, never edited) and
   `make_results_visual.py` (leaf-specific notebook generator). Scripts take ids / folders as
   arguments; no path of this tree is written inside the code.
6. **Every run records itself**: logs next to the outputs, `meta.json` of evaluations (command, date,
   git commit, inputs).
7. **Fixed file names** in every evaluation leaf (`results/per-case.csv`, `summary_*.csv`,
   `missing.csv`), so rankings / comparisons are made by globbing (`evaluation/code/rank.py`, `leaderboard.py`).
8. **Label spaces are explicit** in every GT, model and evaluation name. Models with different label
   spaces are compared only in a common one (e.g. nxb16 for e001 vs e003), under
   `evaluation/<test_set>/<common_space>/`.
9. **nnU-Net dataset = data version + label space**: `Dataset<data_id>_<label_space>`, where `data_id`
   is the number of the training data version in `registry/datasets.csv` (nxb-5subj/nxb16/v0 = 001,
   nxb-5subj-csf/nxb18/v0 = 002). Models trained on the same images share the ID (e001/e002 =
   `Dataset001_nxb16` / `Dataset001_nxbsupersynth`); each experiment has its
   own nnU-Net roots, so equal names never meet. Set in `config.yaml`, checked by `code/env.sh`. A new data
   version takes the next `data_id`; data ids and experiment numbers are never reused (a deleted one keeps
   its registry line with status `deleted`; the only renumbering was on 2026-11-26).
   (Before 2026-11-26 the ids were 101-103; see `ORGANIZATION.md`.)
10. **Registry first**: add the row in `registry/` when a dataset / experiment is created, update its
    status (planned / preprocessed / running / trained / evaluated / abandoned / deleted). Abandoned experiments are not
    deleted: keep config, NOTES, logs, results; heavy files can go.
11. **`cache/` may be deleted at any time**; `/home/Data/MRIXFIELDS` is only linked, never written.
12. One `README.md` / `NOTES.md` per data version, test set, experiment: what it is (first line) and
    its history.

## Common tasks

```bash
# new synthetic data version
cp -r generate-data/configs/nxb-5subj_nxb16_v0 generate-data/configs/<origin>_<itree>_v<N>   # edit
generate-data/launch.sh --dataset <origin>_<itree>_v<N>                                         # env nxb
# new nnU-Net experiment: folder + config.yaml (copy one, change exp_id / data / label_space / new id)
bash experiments/nnunet/code/01_preprocess.sh <exp>       # builds the raw dataset (make_raw.py) first
bash experiments/nnunet/code/03_launch_folds.sh <exp> "0 1 2 3"
bash experiments/nnunet/code/04_crossval.sh <exp>; bash experiments/nnunet/code/05_cleanup.sh <exp>
bash experiments/nnunet/code/predict_testset.sh <exp>     # -> predictions/mrixfields/complete_ens5
# evaluate (env nxb)
cd evaluation/code && python evaluate_nextbrain.py --exp <exp> --variant complete_ens5 --workers 48
python leaderboard.py      # optional quick look; do not keep the csv
```

Details: `ORGANIZATION.md` (all procedures), `experiments/nnunet/README.md`, `generate-data/README.md`, `evaluation/README.md`.

# Reorganization of `models_training/` into `models_experiments/`

Proposal only (2026-11-26). Nothing has been moved. It applies the architecture and rules of
`models_experiments_structure_feedback.txt` (v3) to the files that exist today in
`dev2/models_training/`.

---

## 1. What exists today

| today | content | size |
|---|---|---|
| `fixed_tree_training/` | generation of 1000 images (5 subjects, intensity tree nxb16), 3 nnU-Nets (nxbsimplified, nxb16, nxbsupersynth), MRIxFields test set, pipeline scripts | 160 GB data_shared + ~66 GB models |
| `fixed_tree_training_csf/` | same with CSF (5 subjects + CSF, intensity tree nxb18), 1 nnU-Net trained (nxb18), nxbsimplified_csf raw only, brainstem investigation | 88 GB data_shared + 26 GB models |
| `evaluations_across_models/` | empty folders `mrixfields/nxb16_vs_nxb18/{all,complete,hemis}_predictions` | 0 |

Duplications found:

| file | difference between the two training folders |
|---|---|
| `04_crossval.sh`, `05_cleanup.sh`, `06_predict.sh`, `generate_data/launch.sh` | identical |
| `02_train.sh`, `03_launch_folds.sh`, `make_splits.py`, `map_labels.py`, `share_images.py`, `01_preprocess.sh` | only comments / net names (2-6 lines) |
| `generate_data/generate.py` | paths, LEVELS/NETS lists, label folder, nnU-Net IDs (37 lines), all configurable |
| `evaluate.py` | 7 copies (nxb16, nxb16 emis, nxbsupersynth, nxb18, nxb18 emis, 2x supersynth_ventricles_csf); the emis copies differ only in `PRED_DIR` |
| `make_results_visual.py`, `results_visual.ipynb` | 4 copies |

Other problems: nnU-Net IDs reused (101, 102), `data_shared/test` of the CSF folder is a symlink to
the other folder, nxb18's `evaluate.py` reads nxb16's GT cache, `compare_nxb16.py` lives inside
nxb18, notes spread as `TODO.txt` / `DONE.txt` / `claude*.txt`.

---

## 2. Target tree

```
dev2/models_experiments/
│
├── README.md                         rules (R1-R13) + how to add a dataset / experiment
│
├── registry/
│   ├── label_spaces.csv
│   ├── datasets.csv
│   ├── experiments.csv
│   └── nnunet_ids.csv
│
├── data/
│   ├── synthetic/                                       TRAIN + VAL
│   │   ├── nxb_5subj/
│   │   │   └── nxb16/                                   intensity tree
│   │   │       └── v0/
│   │   │           ├── README.md                        <- generate_data/README.md (output part)
│   │   │           ├── config.json                      <- data_shared/generation/config.json
│   │   │           ├── meta/code_snapshot/generate.py   <- generate_data/generate.py (as it ran)
│   │   │           ├── logs/                            <- generate_data/logs/
│   │   │           ├── images/                          <- data_shared/generation/images/
│   │   │           ├── labels/nxbsimplified/            <- data_shared/generation/labels/nxbsimplified/
│   │   │           ├── labels/nxb16/                    <- .../labels/nxb16/
│   │   │           ├── labels/nxbsupersynth/            <- .../labels/nxbsupersynth/
│   │   │           ├── meta/{plans,templates,trees}/    <- data_shared/generation/{plans,templates,trees}/
│   │   │           └── splits/5fold_by_template.json    <- from models/nxb16/nnUNet_preprocessed/.../splits_final.json
│   │   └── nxb_5subj_csf/
│   │       └── nxb18/
│   │           └── v0/                                  same layout, from fixed_tree_training_csf/
│   │               └── labels/{nxbsimplified_csf,nxb18}/
│   │
│   └── real/                                            TEST only
│       └── mrixfields/
│           ├── README.md                                (new) + claude_session_to_copy_files_here.txt → NOTES.md
│           ├── cases.csv                                (new) case, subject, group P/R, contrast, field
│           ├── images/
│           │   ├── complete/                            <- test/mrixfields/images/  (symlinks to /home/Data/MRIXFIELDS)
│           │   │   └── link_images.sh
│           │   └── hemis/                               <- test/mrixfields/images_emis/  (70 GB)
│           │       └── split_all.sh, logs/
│           └── gt/
│               ├── nextbrain/native/                    <- segmentations/nextbrain/ (symlinks) + link_nextbrain.sh
│               ├── nextbrain/nxb16/                     <- segmentations/nextbrain_nxb16/
│               └── supersynth/native/                   <- segmentations/supersynth/
│
├── generate_data/                                       code that makes data/synthetic/
│   ├── README.md                                        <- merged generate_data/README.md (how to run)
│   ├── generate.py                                      <- ONE generate.py, everything that differs
│   │                                                       today read from the config
│   ├── launch.sh                                        (identical in both today)
│   ├── configs/
│   │   ├── nxb_5subj__nxb16__v0.json                    <- fixed_tree_training/generate_data/config.json
│   │   └── nxb_5subj_csf__nxb18__v0.json                <- fixed_tree_training_csf/generate_data/config.json
│   └── visualize_generation.ipynb                       <- visualize_generation/ (one copy, takes the data version)
│
├── experiments/
│   └── nnunet/
│       ├── README.md                                    <- merged README.md of both trainings (steps 0-8)
│       ├── code/
│       │   ├── env.sh                                   <- env.sh: `source env.sh <exp_dir>`, reads config.yaml
│       │   ├── 01_preprocess.sh … 06_predict.sh         <- one copy (differences were comments only)
│       │   ├── make_splits.py  map_labels.py  share_images.py
│       │   ├── predict_hemis.sh  merge_hemis.sh          <- predictions_emis/fold_0/*.sh (generalised)
│       │   └── make_raw.py                              (new) builds train/nnUNet_raw/ from data/ + label space
│       │
│       ├── e001-nxbsimplified-resencM/
│       │   ├── config.yaml  NOTES.md
│       │   └── train/                                   <- models/nxbsimplified/{nnUNet_raw,nnUNet_preprocessed,nnUNet_results,logs}
│       │
│       ├── e002-nxb16-resencM/
│       │   ├── config.yaml
│       │   ├── NOTES.md                                 <- README "Results" part + TODO.txt + claude*.txt of nxb16
│       │   ├── train/                                   <- models/nxb16/{nnUNet_*,logs}
│       │   ├── predictions/mrixfields/
│       │   │   ├── complete-ens5/                       <- models/nxb16/predictions/mrixfields/  (+ predict.sh → run.sh)
│       │   │   └── hemis-fold0/                         <- models/nxb16/predictions_emis/fold_0/complete_images/
│       │   │       └── _work/hemis_split_preds/         <- predictions_emis/fold_0/splited_images/ (deletable)
│       │   └── evaluation/mrixfields/
│       │       └── nextbrain-nxb16/
│       │           ├── complete-ens5/                   <- evaluation/mrixfields/nextbrain_nxb16/  (results/, log, summary)
│       │           └── hemis-fold0/                     <- evaluation_emis/mrixfields/nextbrain_nxb16/
│       │
│       ├── e003-nxbsupersynth-resencM/
│       │   ├── config.yaml  NOTES.md
│       │   ├── train/
│       │   ├── predictions/mrixfields/complete-ens5/    <- models/nxbsupersynth/predictions/mrixfields/
│       │   └── evaluation/mrixfields/supersynth-nxbsupersynth/complete-ens5/
│       │                                                <- evaluation/mrixfields/supersynth_nxbsupersynth/
│       │
│       ├── e004-nxb18-resencM/
│       │   ├── config.yaml
│       │   ├── NOTES.md                                 <- DONE.txt + TODO.txt + README results of fixed_tree_training_csf
│       │   ├── train/                                   <- models/nxb18/{nnUNet_*,logs}
│       │   ├── predictions/mrixfields/
│       │   │   ├── complete-ens5/                       <- models/nxb18/predictions/mrixfields/
│       │   │   └── hemis-fold0/                         <- models/nxb18/predictions_emis/fold_0/complete_images/
│       │   └── evaluation/mrixfields/
│       │       ├── nextbrain-nxb18/
│       │       │   ├── complete-ens5/                   <- evaluation/mrixfields/nextbrain_nxb18/
│       │       │   ├── hemis-fold0/                     <- evaluation_emis/mrixfields/nextbrain_nxb18/ (+ what_we_see.md)
│       │       │   └── _comparisons/hemis-fold0__vs__complete-ens5/
│       │       │                                        <- evaluation_emis/.../compare.py --ref nxb18 (results + log)
│       │       └── supersynth-ventricles_csf/
│       │           ├── complete-ens5/                   <- evaluation/mrixfields/supersynth_ventricles_csf/
│       │           └── hemis-fold0/                     <- evaluation_emis/mrixfields/supersynth_ventricles_csf/
│       │
│       └── e005-nxbsimplified_csf-resencM/              status: planned
│           ├── config.yaml  NOTES.md
│           └── train/nnUNet_raw/                        <- models/nxbsimplified_csf/ (raw only, 23 KB)
│
├── evaluation/
│   ├── README.md
│   ├── code/
│   │   ├── evaluate.py                                  <- ONE evaluate.py (--exp --test --gt --variant)
│   │   ├── gt_configs/                                  label mapping per GT, the only part that differs today:
│   │   │   ├── nextbrain-nxb16.yaml                     (0..16 ref, pred → 16 structures)
│   │   │   ├── nextbrain-nxb18.yaml
│   │   │   ├── supersynth-nxbsupersynth.yaml
│   │   │   └── supersynth-ventricles_csf.yaml
│   │   ├── compare.py                                   <- compare.py + compare_nxb16.py (paired, any 2 leaves)
│   │   ├── make_results_visual.py                       <- one copy
│   │   ├── results_visual_template.ipynb
│   │   └── leaderboard.py                               (new) globs */evaluation/*/*/*/results/
│   └── mrixfields/
│       ├── nxb16/                                       common label space of e002 and e004
│       │   ├── leaderboard.csv
│       │   ├── e004-complete-ens5__vs__e002-complete-ens5/   <- nxb18/evaluation/.../compare_nxb16.{py,log}, results/compare_nxb16_*.csv
│       │   └── e004-hemis-fold0__vs__e002-hemis-fold0/        <- evaluation_emis/.../compare.py --ref nxb16
│       └── nxbsupersynth/leaderboard.csv
│
├── studies/                                             investigations that cross experiments
│   └── 2026-11_nxb18_brainstem_problem/                 <- fixed_tree_training_csf/nxb18_brainstem_problem/ (as is)
│       ├── README.md                                    (new: question, conclusion, link to e002/e004)
│       └── …                                            notebooks, experiments/, results/, TODO.txt, claude.txt
│
└── cache/                                               deletable, rebuilt by scripts
    ├── nnunet_preprocessed/nxb_5subj/nxb16/v0/nnUNetPlans_3d_fullres/
    │                                                    <- fixed_tree_training/data_shared/shared_preprocessed/
    ├── nnunet_preprocessed/nxb_5subj_csf/nxb18/v0/nnUNetPlans_3d_fullres/
    │                                                    <- fixed_tree_training_csf/data_shared/shared_preprocessed/
    └── gt_merged/mrixfields/nextbrain-nxb16/            <- models/nxb16/evaluation/.../gt_nxb16_cache
```

`evaluations_across_models/` (empty folders) disappears: its role is `evaluation/<test_set>/<label_space>/`.

---

## 3. Registry, initial content

`registry/datasets.csv`

```
dataset,                    kind,      origin,        intensity_tree, version, base_labels,       label_spaces,                          n,    status
nxb_5subj/nxb16/v0,         synthetic, nxb_5subj,     nxb16,          v0,      nxbsimplified,     nxbsimplified;nxb16;nxbsupersynth,     1000, done
nxb_5subj_csf/nxb18/v0,     synthetic, nxb_5subj_csf, nxb18,          v0,      nxbsimplified_csf, nxbsimplified_csf;nxb18,               1000, done
mrixfields,                 real,      MRIxFields,    -,              -,       -,                 nextbrain/native;nextbrain/nxb16;supersynth/native, 948 (3T+7T), done
```

`registry/experiments.csv`

```
exp_id,                          family, train_data,               split,              label_space,       nnunet_id, parent, status
e001-nxbsimplified-resencM,      nnunet, nxb_5subj/nxb16/v0,       5fold_by_template,  nxbsimplified,     101,       -,      trained
e002-nxb16-resencM,              nnunet, nxb_5subj/nxb16/v0,       5fold_by_template,  nxb16,             102,       -,      evaluated
e003-nxbsupersynth-resencM,      nnunet, nxb_5subj/nxb16/v0,       5fold_by_template,  nxbsupersynth,     103,       -,      evaluated
e004-nxb18-resencM,              nnunet, nxb_5subj_csf/nxb18/v0,   5fold_by_template,  nxb18,             104,       e002,   evaluated
e005-nxbsimplified_csf-resencM,  nnunet, nxb_5subj_csf/nxb18/v0,   5fold_by_template,  nxbsimplified_csf, 105,       e001,   planned
```

`registry/nnunet_ids.csv`: 101-105 as above. **104 and 105 are new**: today nxb18 is
`Dataset102_nxb18` and nxbsimplified_csf is `Dataset101_nxbsimplified_csf`.

`registry/label_spaces.csv`: points to the existing trees in `dev2/simplified_trees_and_labels/data/outputs/`
(nxbsimplified, nxbsimplified_csf, nxb16, nxb18, nxbsupersynth) and their scripts
(`nxbsimplified_to_nxb16.py`, `nxbsimplified_csf_to_nxb18.py`, …). They stay where they are.

Example `experiments/nnunet/e004-nxb18-resencM/config.yaml`:

```yaml
exp_id: e004-nxb18-resencM
family: nnunet
parent: e002-nxb16-resencM          # same recipe, images with CSF, 2 more labels
train_data:
  origin: nxb_5subj_csf
  intensity_tree: nxb18
  version: v0
split: 5fold_by_template
label_space: nxb18
nnunet:
  dataset_id: 104                   # was 102 before the reorganization
  planner: nnUNetPlannerResEncM
  plans: nnUNetResEncUNetMPlans
  configuration: 3d_fullres
  trainer: nnUNetTrainer
  folds: [0, 1, 2, 3, 4]
```

---

## 4. Decisions taken in this mapping

1. **Prediction variants are named `<input>-<folds>`**: `complete-ens5` (today `predictions/`, 5-fold
   ensemble) and `hemis-fold0` (today `predictions_emis/fold_0/complete_images`). This makes it
   visible that the hemis results are 1 fold, not 5 (and on skull-stripped input, see DONE.txt).
2. **Evaluation GT folders are `<gt_source>-<label_space>`**: `nextbrain_nxb16` → `nextbrain-nxb16`,
   `supersynth_ventricles_csf` → `supersynth-ventricles_csf`.
3. **Comparison scripts leave the experiment folders.** `compare_nxb16.py` (nxb18 vs nxb16) and
   `compare.py --ref nxb16` compare two experiments → `evaluation/mrixfields/nxb16/`.
   `compare.py --ref nxb18` compares two variants of the same model → `e004/.../_comparisons/`.
4. **Notes are merged per level into `NOTES.md`** (README results, `TODO.txt`, `DONE.txt`,
   `claude.txt`, `claude_session_*.txt`), keeping the original text with its date, so nothing is lost.
   The current READMEs (how to run) go to `experiments/nnunet/README.md` and `generate_data/README.md`.
5. **The brainstem investigation goes to `studies/`**: it is not an experiment (no new trained model)
   and it uses e002 and e004. It is moved as is (808 MB), with a README stating question and answer.
6. **Intermediate files**: `predictions_emis/fold_0/_inputs` and `splited_images` go under the
   variant's `_work/` (deletable once the merged predictions are checked).
7. **`hemis` test images (70 GB) stay in `data/real/`**, not in `cache/`: they are regenerable
   (`split_all.sh`) but take a long time on GPU. Mark them as regenerable in the README.
8. **`/home/Data/MRIXFIELDS` is not touched**: `images/complete` and `gt/*/native` stay symlinks
   to it (the nextbrain derivatives there are the only copy).

---

## 5. Code changes needed (one copy, parametrised)

| new file | from | change |
|---|---|---|
| `generate_data/generate.py` | 2 versions | LEVELS / NETS / labels folder / output folder read from the config; output goes to `data/synthetic/<origin>/<intensity_tree>/<version>/` (images + `labels/<space>/`), **no longer writes nnU-Net raw datasets nor chooses nnU-Net IDs** |
| `experiments/nnunet/code/make_raw.py` | part of today's `generate.py` | builds `train/nnUNet_raw/Dataset<id>_<space>/` of one experiment: hard links to `images/`, link to `labels/<label_space>/`, `dataset.json`, `label_space.json` |
| `experiments/nnunet/code/env.sh` | `env.sh` | `source env.sh <exp_dir>`; dataset id / name from `config.yaml` instead of the `case` list |
| `experiments/nnunet/code/01..06_*.sh`, `make_splits.py`, `share_images.py`, `map_labels.py` | 2 copies | net name → exp dir; `share_images.py` links to `cache/nnunet_preprocessed/<data>/`; `make_splits.py` reads `data/.../splits/` |
| `evaluation/code/evaluate.py` | 7 copies | `--exp --test --gt --variant`; paths from the registry; per-GT mapping in `gt_configs/`; GT cache in `cache/gt_merged/`; writes `meta.json` |
| `evaluation/code/compare.py` | `compare.py`, `compare_nxb16.py` | any two leaves (`--a e004/hemis-fold0 --b e002/hemis-fold0 --space nxb16`) |
| `dev2/libraries/…/paths.py` | `HERE.parents[6]` and similar | registry ID → path, used by all scripts |

---

## 6. Migration order

1. Write `models_experiments/README.md` + `registry/`. Create empty folders.
2. Write the parametrised code (section 5) and test it **on e005** (only a raw dataset, nothing to lose):
   build its raw dataset with ID 105 from `data/synthetic/nxb_5subj_csf/nxb18/v0` and check it matches
   today's `Dataset101_nxbsimplified_csf/dataset.json`.
3. Move data (same filesystem → `mv` keeps hard links; check `df` that it is the same device):
   `data_shared/generation` → `data/synthetic/...`, `shared_preprocessed` → `cache/`, `test/mrixfields` → `data/real/`.
   Recreate symlinks with the scripts, then `find models_experiments -xtype l` must print nothing.
4. Move experiments one by one (e002 first, it has most variants), renaming the nnU-Net dataset folders
   of e004 (102→104) and e005 (101→105) in raw / preprocessed / results (folder names + `dataset.json`
   name field). Re-run `evaluate.py` on one variant and compare its `per_case.csv` with the old one
   (must be identical).
5. Move evaluations, comparisons, studies, notes. Build the leaderboards.
6. Leave `models_training/MOVED.txt` (old path → new path table = section 2) and keep the old folders
   read-only for some weeks before deleting.

Not to forget: `.gitignore` (today `*/logs/`, `*.log` in fixed_tree_training) → one `.gitignore` at
`models_experiments/` that also ignores `data/`, `cache/`, `train/`, `predictions/` and keeps
`registry/`, configs, code, NOTES, results CSVs.

---

## 7. Open questions

- **Origin of the CSF data**: `nxb_5subj_csf` (proposed) or nxbsimplified_csf as the base from now on?
- **e004 parent**: is nxb18 a child of nxb16 (same recipe + CSF) or an independent line? Only affects `parent:`.
- **Keep nnU-Net ID 102 for nxb18** (no renaming, but IDs stay ambiguous) or renumber to 104 (proposed)?
- **`hemis` test images**: keep the 70 GB or regenerate when needed?

# ORGANIZATION of `models_experiments/`

code to resume claude: claude --resume c7886e4c-2c36-4e1d-b37d-ea444df5cf34

How this folder is organized, the rules every change must follow, and step-by-step procedures to
generate data, train nnU-Net models, predict, evaluate, compare, and add a new model family.
Written 2026-11-27 for people **and for future Claude agents**: read sections 0–3 before changing
anything, then jump to the procedure you need (section 5).

`README.md` is the short version (layout + rules); the folder READMEs have the details of each part:
`generate-data/README.md`, `experiments/nnunet/README.md`, `evaluation/README.md`,
`data/real/mrixfields/README.md`, `data/synthetic/<...>/README.md`.

---

## 0. Hard constraints (never break these)

| # | constraint | why |
|---|---|---|
| H1 | **Never write in `/home/Data/MRIXFIELDS`.** It is only linked (symlinks in `data/real/mrixfields/images/complete/` and `gt/*/native/`). | Its NextBrain / SuperSynth derivatives are the **only copy**. |
| H2 | **Never modify or delete `../models_training/` or `../models_training_new/`** (the old trees this folder was built from). Deleting them is the user's decision. | They are the original source. |
| H3 | **Data is immutable**: a finished `data/synthetic/<...>/v<N>/` is never regenerated or edited in place; make `v<N+1>`. | Every model trained on it must stay reproducible. |
| H4 | **Never train or tune on `data/real/`** (test only). Validation = a split file of the synthetic version. | Test set contamination. |
| H5 | **Only touch the files the task needs.** Do not "fix" other scripts, symlinks, notebooks or notes you happen to see; report them instead. | The user wants control over every change. |
| H6 | **Records of past runs keep their content and names**: `logs/`, `notes/`, `meta/` (incl. `meta/code-snapshot/`, `meta/original-*`), `train/logs/`. Never edit them. | They document what actually ran. |
| H7 | Before deleting / overwriting anything: look at it, keep a backup if it is not regenerable, and say so. | Many things here took GPU-days. |

Environments (conda): **`nnunet`** = nnU-Net preprocessing, training, prediction;
**`nxb`** = data generation, evaluation, notebooks (Jupyter, nbformat, nbclient, pandas, scipy, nibabel).
Machine: 4 GPUs (0–3), 128 CPU cores (keep `--workers` ≤ 48, `nnUNet_n_proc_DA` ≈ 12 when several trainings run).

---

## 1. What lives where

```
models_experiments/
├── README.md, ORGANIZATION.md     short and long documentation (this file)
├── .gitignore                     large / regenerable content is not in git (images, labels, nnU-Net roots, predictions, cache, *.nii.gz, *.log …)
├── registry/                      SINGLE SOURCE OF TRUTH (small CSVs, edit by hand)
│   ├── datasets.csv               every data version / test set; column data_id = nnU-Net dataset number
│   ├── experiments.csv            every model: exp_id, family, train_data, split, label_space, parent, status, test_evaluations
│   └── label-spaces.csv           every label space: n labels, merged_from, tree json, merge script
├── data/
│   ├── synthetic/<origin>/<intensity_tree>/v<N>/      TRAIN + VAL, immutable once finished
│   │     images/synth_<i>.nii.gz               uint8 [0,1], 0.4 mm
│   │     labels/<label_space>/                 GT of each label level, as label INDICES
│   │     label-spaces/<space>.json, levels.json  index <-> raw value <-> name; generator level -> space
│   │     splits/5fold-by-template.json (+ _templates.json)   the split every model on this version uses
│   │     meta/{plans,templates,trees,code-snapshot}/, logs/, config.json, README.md
│   └── real/<test_set>/                                TEST only (now: mrixfields)
│         images/complete/<contrast>/<field>/<case>_0000.nii.gz        symlinks to /home/Data (link_images.sh)
│         images/hemis/<contrast>/<field>/<case>/<case>_0000.{left,right}.nii.gz   hemisphere split (split_all.sh), regenerable
│         gt/<gt_source>/<label_space>/<contrast>/<field>/<case>_0000.nii.gz        e.g. gt/nextbrain/nxb16, gt/nextbrain/native, gt/supersynth/native
│         notes/, README.md
├── generate-data/                 code that makes data/synthetic (generate.py, launch.sh, make_splits.py, configs/<origin>_<itree>_v<N>/)
├── experiments/<family>/          one folder per model family (now: nnunet)
│   ├── README.md                  how to run an experiment of this family + table of its experiments
│   ├── code/                      the ONLY copy of the family code
│   └── <exp_id>/                  one trained model
│         config.yaml              what it is (data, split, label space, family-specific settings, parent, status)
│         NOTES.md                 why, results in a few lines, history; notes/ = original notes (verbatim)
│         train/                   family-specific training state (nnU-Net: nnUNet_raw/, nnUNet_preprocessed/, nnUNet_results/, logs/)
│         predictions/<test_set>/<variant>/<contrast>/<field>/<case>.nii.gz   + run.sh, logs/, meta/, _work/
│         evaluation/<test_set>/<gt_source>_<label_space>/<variant>/        one evaluation leaf (section 4)
│         evaluation/<test_set>/<gt_source>_<label_space>/_comparisons/<a>_vs_<b>/   variant vs variant
├── evaluation/
│   ├── code/                      the ONLY copy of the evaluation code (evaluate_nextbrain.py, evaluate_supersynth.py, compare.py, rank.py, leaderboard.py, evalcommon.py)
│   └── <test_set>/<label_space>/<a>_vs_<b>/   experiment vs experiment, in their common label space (now: mrixfields/nxb16/e003_vs_e001/)
├── studies/<YYYY-MM>_<description>/   investigations across experiments that train no new model (README.md states question, material, findings)
└── cache/nnunet-preprocessed/<origin>/<intensity_tree>/<version>/   deletable, rebuilt by scripts (preprocessed images shared by experiments on the same data)
```

Outside this folder (siblings in `dev2/`, read only from here):
- `generator/generator_double_tree/nxgen` — the synthetic image generator library.
- `simplified_trees_and_labels/` — label trees, base label maps and the **merge scripts** that define each label space
  (e.g. `nxbsimplified_to_nxb16.py`); paths are in `registry/label-spaces.csv`.
- `libraries/new_nextbrain_utils/` — `nxb_label_mapping.py` (NextBrain → nxb16), `split_hemis.py`, `merge_emis.py`.

---

## 2. Vocabulary

| term | meaning | examples |
|---|---|---|
| origin | the label maps the synthetic images are made from | `nxb-5subj` (5 NextBrain subjects), `nxb-5subj-csf` (same + ventricles / CSF) |
| intensity tree | which tissues get distinct intensities in the generated images (property of the IMAGES) | `nxb16`, `nxb18` |
| label space | what a model learns to segment (property of the GT / model); a folder `labels/<space>/` | `nxb16` (16 structures), `nxb18` (nxb16 + ventricles 17 + CSF 18), `nxbsupersynth` (18 SuperSynth-like structures) |
| data version | `<origin>/<intensity_tree>/v<N>` | `nxb-5subj/nxb16/v0` (data_id 001), `nxb-5subj-csf/nxb18/v0` (002) |
| experiment | one trained model (all its CV folds included) | `e001_nxb16_synth-fixed-nxb16_resencM` |
| variant | one way of running inference with an experiment: `<input_form>_<folds>` | `complete_ens5` (whole image, 5-fold ensemble), `hemis_fold0` (each hemisphere, fold 0, merged) |
| gt source | the reference used on the test set | `nextbrain`, `supersynth` |
| evaluation folder | `<gt_source>_<label_space>` (label space in which it is scored) | `nextbrain_nxb16`, `nextbrain_nxb18`, `supersynth_ventricles-csf` |
| condition | one contrast × field of the test set | T1w 3T, FLAIR 7T, … (6 in MRIxFields) |

**Intensity tree ≠ label space**: e002 learns nxbsupersynth on images whose intensity tree is nxb16.

Current inventory (check `registry/` for the live state):

| exp | family | data | label space | parent | predictions (mrixfields) | evaluations |
|---|---|---|---|---|---|---|
| e001_nxb16_synth-fixed-nxb16_resencM | nnunet | nxb-5subj/nxb16/v0 | nxb16 | – | complete_ens5, hemis_fold0 | nextbrain_nxb16 (+ _comparisons/hemis_fold0_vs_complete_ens5) |
| e002_nxbsupersynth_synth-fixed-nxb16_resencM | nnunet | nxb-5subj/nxb16/v0 | nxbsupersynth | – | complete_ens5 | supersynth_nxbsupersynth |
| e003_nxb18_synth-fixed-nxb18_resencM | nnunet | nxb-5subj-csf/nxb18/v0 | nxb18 | e001 | complete_ens5, hemis_fold0 | nextbrain_nxb18, supersynth_ventricles-csf (+ _comparisons) |

Cross-experiment: `evaluation/mrixfields/nxb16/e003_vs_e001/` ranks the four e001/e003 methods
(current best: e003 hemis_fold0). Study: `studies/2026-11_nxb18-brainstem-problem/`.

---

## 3. Rules

### 3.1 Naming

- **`_` separates fields, `-` joins the words of one field** (or a date). A field never contains `_`.
  `2026-11-26_client-report_v2.pdf` = date, description, version.
- Exceptions: code files (`.py`, `.sh`) are `snake_case`; so are CSV columns and YAML / JSON keys.
  A leading `_` marks an internal folder (`_work/`, `_comparisons/`). Names imposed by tools keep their
  form (nnU-Net `nnUNet_raw`, `Dataset002_nxb18`, `nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres`,
  `synth_00000_0000.nii.gz`; BIDS `sub-P0001_ses-3T_T1w`). Names outside `models_experiments` are not
  renamed. Records of past runs keep their names. `resencM` keeps its capital M.

| what | pattern | example |
|---|---|---|
| data version | `<origin>/<intensity_tree>/v<N>` | `nxb-5subj/nxb16/v0` |
| generator config | `generate-data/configs/<origin>_<intensity_tree>_v<N>/` | `nxb-5subj_nxb16_v0` |
| label space, split | one field | `nxb16`, `nxbsimplified-csf`, `5fold-by-template` |
| experiment | `e<NNN>_<label_space>_synth-<mode>-<intensity_tree>_<net>`; NNN = next free number, never reused; `<label_space>` = what the model predicts; `synth-<mode>-<intensity_tree>` = how its training images were synthesised (`<mode>`: `fixed` = one fixed intensity tree, the former `fixed_tree_training`, e001–e004; `tree` = e005; `<intensity_tree>` = the one in the data version, e.g. `nxb18`); `<net>` = network / plans (`resencM`, `resencL`). Rule set 2026-12-10; a data-origin suffix goes on the intensity tree (`synth-fixed-nxb18-wb` = whole-brain label maps, `nxb-5subj-wb`); synthseg_like e001 still has its older name | `e003_nxb18_synth-fixed-nxb18_resencM`, `e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM`, `e006_nxb18_synth-fixed-nxb18-wb_resencM` |
| nnU-Net dataset | `Dataset<data_id>_<label_space>` (data_id from `registry/datasets.csv`) | `Dataset002_nxb18` |
| prediction variant | `<input_form>_<folds>` | `complete_ens5`, `hemis_fold0`, `complete_fold0` |
| evaluation folder | `<gt_source>_<label_space>` | `nextbrain_nxb16` |
| comparison | `<candidate>_vs_<reference>` | `hemis_fold0_vs_complete_ens5`, `e003_vs_e001` |
| study | `<YYYY-MM>_<description>` | `2026-11_nxb18-brainstem-problem` |
| tables / docs | `<what>[_<grouping>]` | `per-case.csv`, `summary_contrast-field.csv`, `results-summary.md`, `results-visual.ipynb`, `what-we-see.md` |

### 3.2 Where does a change go? (decide this first)

| the change… | goes to |
|---|---|
| changes the images (label maps, intensity tree, generator parameters, number of images) | **new data version** `data/synthetic/<origin>/<itree>/v<N+1>` + new config in `generate-data/configs/` + new row (next `data_id`) in `registry/datasets.csv` |
| only a new GT for existing images (a new merge of the base labels) | new `labels/<space>/` + `label-spaces/<space>.json` in the existing version (adds, edits nothing) + row in `registry/label-spaces.csv` |
| needs retraining (data, label space, loss, architecture, plans, hyper-parameters, split, trainer) | **new experiment** `e<NNN>_…` with `parent:` in `config.yaml` + row in `registry/experiments.csv` |
| only inference (whole / hemispheres, folds, TTA, checkpoint, postprocessing) | **new prediction variant** in the same experiment: `predictions/<test_set>/<variant>/` |
| only scoring (another reference, mapping, metric) | new evaluation folder / leaf, or new columns produced by `evaluation/code/` |
| comparing two variants of one experiment | `<exp>/evaluation/<test_set>/<gt>/_comparisons/<a>_vs_<b>/` |
| comparing experiments | `evaluation/<test_set>/<common_label_space>/<a>_vs_<b>/` |
| an investigation without a new trained model | `studies/<YYYY-MM>_<description>/` |
| a new kind of model (not nnU-Net) | new family `experiments/<family>/` (section 5.8) |

The folds of a cross-validation are part of one experiment, never separate experiments or variants.

### 3.3 Structure rules

1. **One home per file.** Large shared files are linked, never copied: `imagesTr` = hard links to
   `data/.../images/`, `labelsTr` = relative symlink to `data/.../labels/<space>/`, preprocessed images =
   symlinks into `cache/`. Links are made by scripts (`make_raw.py`, `share_images.py`), not by hand.
2. **Code lives where it is shared, one copy**: `generate-data/` → data; `experiments/<family>/code/` →
   that family; `evaluation/code/` → evaluations, comparisons, rankings. Inside data / experiment /
   evaluation folders only: `config.yaml`, `run.sh` (the exact command that produced the folder),
   `meta/` (automatic copies, never edited) and the leaf-specific notebook generator
   `make_results_visual.py`. **Scripts take ids / folders as arguments; no absolute path of this tree
   is written in the code** (scripts find the root by walking up to the folder containing `registry/`,
   or via `Path(__file__).parents[k]`).
3. **Every run records itself**: logs next to its outputs; evaluations and comparisons write
   `meta.json` (command, cwd, date, user, conda env, git commit, inputs) via `evalcommon.write_meta`.
   (Leaves moved in from the old tree on 2026-11-26 have no `meta.json`; their `meta/code-snapshot/`
   holds the code that made them.)
4. **Fixed file names** in every evaluation leaf (`results/per-case.csv`, `per-case_mean.csv`,
   `summary_*.csv`, `missing.csv`), so comparisons and rankings work by path (`compare.py`, `rank.py`).
5. **Label spaces are explicit** in every GT, model and evaluation name. Models with different label
   spaces are compared only in a common space (nxb16 for e001 vs e003).
6. **nnU-Net dataset = data version + label space**: `Dataset<data_id>_<label_space>`. Experiments on the
   same images share the number (e001 `Dataset001_nxb16`, e002 `Dataset001_nxbsupersynth`); each
   experiment has its own nnU-Net roots, so names never clash. `experiments/nnunet/code/env.sh` refuses
   to run if `config.yaml` disagrees with the registry. (Before 2026-11-26 the nnU-Net ids were 101–103; they
   were renumbered once, on 2026-11-26, and never again.)
7. **Registry first**: add the row when a data version / label space / experiment is created; keep
   `status` current: `planned → preprocessed → running → trained → evaluated` (or `abandoned`,
   `deleted`). Numbers (data_id, eNNN) are never reused; a deleted item keeps its row with status
   `deleted`. Abandoned experiments keep config, NOTES, logs and results; heavy files may go.
8. **`cache/` may be deleted at any time** (rebuilt by `share_images.py` / preprocessing).
9. **One README.md / NOTES.md per data version, test set, experiment, study**: first line says what it
   is, then results in a few lines and history. Keep the family README table and `registry/` in sync.

### 3.4 Evaluation rules

- **An evaluation leaf compares ONE prediction with ONE reference.** Its results, `results-summary.md`
  and `results-visual.ipynb` mention no other variant, model or reference (at most a pointer line to
  where the comparison lives).
- Variant vs variant → `_comparisons/<a>_vs_<b>/` inside the experiment; experiment vs experiment →
  `evaluation/<test_set>/<label_space>/<a>_vs_<b>/`. Each comparison has its own `run.sh`, `results/`,
  `results-summary.md`, notebook.
- The references are **automatic methods** (NextBrain, SuperSynth), run independently per contrast:
  "better" means "agrees more with the reference". Say so in every summary.
- Rankings weight each condition (contrast × field) equally unless stated; report per condition too.
- Every number written in a `results-summary.md` / `what-we-see.md` must be checked against the CSVs
  (and figures against the executed notebook) before reporting it.

---

## 4. Anatomy of an evaluation / comparison leaf

```
<leaf>/
  run.sh                 exact command(s); runs from anywhere (finds models_experiments by walking up to registry/)
  results/               tables written by evaluation/code (fixed names, see evaluation/code/evalcommon.py)
  meta.json              written by the script (next to results/)
  <name>.log             stdout of the run
  results-summary.md     the findings in words + tables (date, command, n cases, caveats)
  make_results_visual.py generates results-visual.ipynb with nbformat (leaf-specific; HERE = its folder)
  what-we-see.md         the "What we see" text after each notebook section, as sections "## 1", "## 2", …
  results-visual.ipynb   executed notebook: figures on real images that show every finding of the summary
  meta/code-snapshot/    copy of the code that produced results/ (never edited)
```

Notebook workflow (env `nxb`, from the leaf folder):

```bash
python make_results_visual.py                      # writes results-visual.ipynb (reads what-we-see.md)
jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
```

Write the generator first with empty `what-we-see.md` → execute → look at the figures and tables →
write `what-we-see.md` (`## <k>` per section, verified numbers) → regenerate and execute again. A
finished notebook has no "(to be filled)" text and no error outputs. The usual figure layout is
image | reference | prediction(s) | disagreement, same slices for every method.

Evaluation tables (`evalcommon.py`): `per-case.csv` (case × structure: dice, vol_gt_ml, vol_pred_ml,
volume errors), `per-case_mean.csv`, `summary_contrast-field.csv` (label 0 / "mean" = mean over
structures), `summary_contrast.csv`, `summary_field.csv`, `summary_overall.csv`, `missing.csv`
(must be empty or explained). `evaluate_nextbrain.py` also writes `confusion_<field>.npz`
(and `per-case_csf.csv` for nxb18).

---

## 5. Procedures

Commands assume the cwd is `models_experiments/` unless stated. Long jobs run in the background
(the scripts detach themselves with `setsid nohup`) and log into the folder they produce.
To check whether a job is still running, use `pgrep -af '<pattern>'` and **exclude your own shell**
(`pgrep -f` also matches the command that contains the pattern).

### 5.1 New synthetic data version

1. Decide origin / intensity tree / version. The version number is the next free `v<N>` for that
   `<origin>/<intensity_tree>`.
2. Config: `cp -r generate-data/configs/<similar> generate-data/configs/<origin>_<itree>_v<N>`, then edit
   - `generator.json`: label tree, merging levels (each level = a label space, with its merge script
     and tree from `simplified_trees_and_labels/`), `"principal"` = the intensity tree, acquisition /
     morphology parameters. Relative paths are relative to this file.
   - `run.json`: `labels` (base label maps folder), `levels` (generator level → label space name),
     `out` = `data/synthetic/<origin>/<itree>/v<N>`, `n` (number of images, 1000 so far).
3. Registry: add a row to `registry/datasets.csv` with the **next free `data_id`** (it becomes the
   nnU-Net dataset number of every model on it), status `planned`. New label spaces → `registry/label-spaces.csv`.
4. Try small elsewhere: `conda activate nxb; cd generate-data; python generate.py --dataset <name> -n 8 --out /tmp/try`
   and look at it with `visualize-generation.ipynb`.
5. Generate: `./launch.sh --dataset <name>` (all GPUs, ~15 min for 1000 images on 4 GPUs;
   `--gpus 2 3` to restrict). Log in `<out>/logs/`.
6. Split: `python make_splits.py --dataset <name>` → `<out>/splits/5fold-by-template.json`
   (leave-one-template-out, fold k = template k held out; image i uses template i % 5).
7. Write `<out>/README.md` (what it is, date, config, folders) and set the registry status `done`.
   From now on the version is immutable.

New GT only (existing images): add `labels/<space>/` and `label-spaces/<space>.json` with the merge script
(same index convention as the other spaces), add the space to `registry/label-spaces.csv` and to the
`label_spaces` column of the version in `registry/datasets.csv`, note it in the version's README.

### 5.2 New nnU-Net experiment (train)

Env `nnunet`; scripts in `experiments/nnunet/code/`, they all take `<exp>` (id or folder) and run from anywhere.

1. Number: next free `e<NNN>` in `registry/experiments.csv`. Name `e<NNN>_<label_space>_synth-<mode>-<intensity_tree>_<net>` (table in 3.1).
2. Folder + config: `mkdir experiments/nnunet/<exp>`; copy a `config.yaml` and change `exp_id`,
   `status: planned`, `parent`, `description`, `train_data` (origin / intensity_tree / version),
   `split`, `label_space`, `nnunet.dataset_id` (= data_id) and `nnunet.dataset_name`
   (= `Dataset<data_id:03d>_<label_space>`), planner / plans / trainer / folds if they change. Drop
   `moved_from`. Write `NOTES.md` (what and why). Add the registry row.
3. Preprocess (hours): `nohup bash experiments/nnunet/code/01_preprocess.sh <exp> > /tmp/pre_<exp>.log 2>&1 &`
   → `make_raw.py` (raw dataset = links to the data version), `nnUNetv2_plan_and_preprocess`
   (3d_fullres only), `share_images.py` (images into `cache/`), `copy_split.py` (the version's split →
   `splits_final.json`). Status `preprocessed`.
   Other planner: `PLANNER=nnUNetPlannerResEncL PLANS=nnUNetResEncUNetLPlans bash 01_preprocess.sh <exp>`
   (and put them in `config.yaml`).
4. Train: `bash experiments/nnunet/code/03_launch_folds.sh <exp> "0 1 2 3"` (5 folds, GPUs round-robin,
   background) or one fold in the foreground `02_train.sh <exp> <fold> <gpu>`. Logs in `train/logs/`.
   Status `running`.
5. After all folds: `04_crossval.sh <exp>` (CV summary + postprocessing choice), then `05_cleanup.sh <exp>`
   (deletes validation .npz). Status `trained`; CV Dice into `NOTES.md`.

`env.sh <exp>` (sourced by every script) reads `config.yaml`, checks the dataset id / name against the
registry and exports `nnUNet_raw / nnUNet_preprocessed / nnUNet_results = <exp>/train/...`, `DATASET_ID`,
`PLANS`, `TRAINER`, `SHARED_PREPROCESSED`. To run any nnU-Net command by hand:
`source experiments/nnunet/code/env.sh <exp>` first.

### 5.3 Predict the test set (prediction variants)

Env `nnunet`. Output: `<exp>/predictions/mrixfields/<variant>/<contrast>/<field>/<case>.nii.gz`,
**raw label values** (not nnU-Net indices; `map_labels.py` / `label_space.json`). Each variant folder gets a
`run.sh` with the exact command and its `logs/`. Re-running the same command resumes (finished cases skipped).

- Whole image, 5-fold ensemble: `bash experiments/nnunet/code/predict_testset.sh <exp> ["0 1 2 3"]`
  → `complete_ens5`. Options: `--postprocessing`, `--fields 7T`, `--contrasts T1w,FLAIR`; single fold:
  `FOLDS="0" OUT=<exp>/predictions/mrixfields/complete_fold0 bash predict_testset.sh <exp>`.
- Hemispheres, one fold: `bash experiments/nnunet/code/run_hemis.sh <exp> ["0 1 2 3"]` (`FOLD=<k>`,
  default 0) → `hemis_fold<k>` = `predict_hemis.sh` (each hemisphere image of
  `data/real/mrixfields/images/hemis/`, inputs linked in `_work/inputs/`, raw outputs in `_work/split_preds/`)
  then `merge_hemis.sh`. The hemisphere images must already exist
  (`data/real/mrixfields/images/hemis/split_all.sh`, SuperSynth midsagittal cut, non-brain removed).
- Any folder: `06_predict.sh <exp> <in> <out>`.

### 5.4 Evaluate one variant (evaluation leaf)

Env `nxb`, from `evaluation/code/`:

```bash
# vs NextBrain on the 16 nxb16 structures (prediction label space nxb16 or nxb18)
python evaluate_nextbrain.py --exp <exp> --variant complete_ens5 --workers 48   # --label_space from the experiment, or explicit
# vs SuperSynth
python evaluate_supersynth.py --protocol nxbsupersynth  --exp <exp> --variant complete_ens5   # nxbsupersynth models
python evaluate_supersynth.py --protocol ventricles-csf  --exp <exp> --variant hemis_fold0     # nxb18 ventricles / CSF
```

`--exp/--variant` set `--pred_dir <exp>/predictions/<test_set>/<variant>` and
`--out_dir <exp>/evaluation/<test_set>/<gt>/<variant>/results`; `--contrasts`, `--fields` restrict.
Then complete the leaf (section 4): `run.sh` (copy one from a sibling leaf and change the ids),
`results-summary.md`, `make_results_visual.py` (copy the sibling of the same experiment / reference;
the e001 / e003 generators take the variant from the folder name), `what-we-see.md`, executed notebook.
Update `NOTES.md`, the `test_evaluations` column of the registry and the family README table; status `evaluated`.

A new reference or a new label mapping → a new evaluate script (or a new `--protocol`) in
`evaluation/code/` that writes the same tables through `evalcommon.py`, and a new evaluation folder
name `<gt_source>_<label_space>`. New reference data goes to `data/real/<test_set>/gt/<source>/<space>/`.

### 5.5 Compare two variants or two experiments (paired)

```bash
python compare.py --gt nextbrain_nxb16 \
    --ref  e001_nxb16_synth-fixed-nxb16_resencM/complete_ens5 --ref_name whole \
    --cand e001_nxb16_synth-fixed-nxb16_resencM/hemis_fold0   --cand_name hemis \
    --out_dir <leaf>/results --prefix compare_nxb16          # inputs: <exp>/<variant> or a per-case.csv path
```

Paired per case: Dice difference, % improved, Wilcoxon. Leaf location by rule 3.4
(`_comparisons/<a>_vs_<b>/` or `evaluation/<test_set>/<space>/<a>_vs_<b>/`). Models with different label
spaces: evaluate both in the common space first (e.g. e003 is scored on the 16 nxb16 structures by
`evaluate_nextbrain.py --label_space nxb18`).

### 5.6 Rank N methods

```bash
python rank.py --out_dir ../mrixfields/<space>/<name>/results --prefix rank_<space> \
    --method A=<exp>/<gt>/<variant> --method B=<exp>/<gt>/<variant> ...   # or NAME=<per-case.csv>
```

Uses only cases and structures common to all methods. Writes `_ranking.csv` (mean of the condition means,
worst condition, 5th percentile, mean rank per case, % of cases best, conditions / cells won),
`_contrast-field.csv`, `_pairwise.csv` (Wilcoxon + Holm), `_friedman.csv`, per-case tables, `meta.json`.
Example leaf: `evaluation/mrixfields/nxb16/e003_vs_e001/`.
`leaderboard.py` prints / writes a quick table of every evaluation; it is a look-up aid, its CSVs are not kept.

### 5.7 Study

`studies/<YYYY-MM>_<description>/` with `README.md` (question, material, findings, open points),
its scripts / notebooks, `results/`. Heavy intermediate files (`experiments/inputs`, `experiments/preds`)
are git-ignored. A study that turns into a training becomes a new experiment.

### 5.8 Add a new model family (e.g. SynthSeg, a MONAI net, a fine-tuned foundation model)

1. `experiments/<family>/` with `README.md` (what the family is, how to run, table of its experiments)
   and `code/` (the only copy of the family code; scripts take `<exp>` and read `<exp>/config.yaml`).
2. Each experiment `experiments/<family>/e<NNN>_<label_space>_synth-<mode>-<intensity_tree>_<net>/` — **numbers are global** across
   families (next free number in `registry/experiments.csv`, column `family`). `config.yaml` keeps the
   common keys (`exp_id`, `family`, `status`, `parent`, `description`, `train_data`, `split`,
   `label_space`) plus a family-specific block (like `nnunet:`). `train/` holds whatever the family needs
   (checkpoints, logs), still linking to `data/` instead of copying it, using the data version's split.
3. **Keep the shared interfaces** so nothing in `evaluation/` changes:
   - predictions in `<exp>/predictions/<test_set>/<variant>/<contrast>/<field>/<case>.nii.gz`, same grid
     as the input, **raw label values** of a label space in `registry/label-spaces.csv`;
   - variants named `<input_form>_<folds>` (or another clear `<input_form>_<how>`), with `run.sh`, `logs/`;
   - evaluation leaves made by `evaluation/code/` (`evalcommon.exp_dir` finds `experiments/*/<exp_id>`
     for any family).
4. If the family has a new label space: define it in `simplified_trees_and_labels/` (merge script + tree),
   register it, generate its labels in the data version (5.1, "new GT only"), and make sure the evaluation
   has a mapping to the reference (add it to `evaluate_*.py` if needed, e.g. `SPACES` in
   `evaluate_nextbrain.py`).
5. Pretrained external models with no training here: still an experiment folder (config with
   `train_data: none` and the source / version of the weights in `NOTES.md`), so predictions and
   evaluations follow the same layout.

---

## 6. Checklist after any change

- [ ] The change is in the place given by 3.2, with names following 3.1.
- [ ] `registry/*.csv` rows added / status updated; family README table and `NOTES.md` updated.
- [ ] Every produced folder has `run.sh` (exact command) and its log; evaluations have `meta.json`.
- [ ] Summaries and "What we see" texts checked against the CSVs; notebooks executed, no errors, no "(to be filled)".
- [ ] References to moved / removed folders updated (`grep -rn <old-name> --include=*.md --include=*.py --include=*.sh .`).
- [ ] Nothing written in `/home/Data/MRIXFIELDS`, `../models_training*`, `logs/`, `notes/`, `meta/`.
- [ ] Anything deleted was looked at first; non-regenerable content backed up (and the user told where).

## 7. Known pitfalls

- `data/synthetic/.../labels/` store label **indices**; predictions store **raw label values**; the
  mapping is `label-spaces/<space>.json` (copied to `nnUNet_raw/.../label_space.json`).
- nxb18 predictions contain 17 (ventricles) and 18 (CSF); NextBrain has neither, so on the 16 nxb16
  structures they count as "not that structure". Colors used in the notebooks: 17 `#b22222`, 18 `#000080`.
- NextBrain was run per contrast: the same subject has different references on T1w / FLAIR / T2w.
- MRIxFields: 948 cases (3T: FLAIR 163, T1w 163, T2w 162; 7T: FLAIR 104, T1w 255, T2w 101); subjects
  `sub-P*` (20, scanned at 3T and 7T; their FLAIR 3T is thick-slice) and `sub-R*`. Case id
  `sub-<id>_ses-<field>_<contrast>`.
- `hemis_*` variants differ from `complete_*` in more than the split (fold count, skull stripping):
  state these confounds when comparing.
- `_migration/` (how this folder was built from `models_training/` on 2026-11-26, with its checks and backups)
  and `experiments/nnunet/history/` were deleted; what mattered is in `NOTES.md`, `registry/`, the
  `meta/` folders and this file. Comments that say "old copy deleted" refer to those backups.

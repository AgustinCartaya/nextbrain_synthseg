# generate-data

Code that makes the synthetic data versions (`data/synthetic/<origin>/<intensity_tree>/<version>/`).
The generator library itself is `dev2/generator/generator_double_tree/nxgen`.

| file | what |
|---|---|
| `generate.py` | one data version: images + one GT per label level (see its docstring) |
| `launch.sh` | same in the background; log in `<out>/logs/` |
| `make_splits.py` | the version's leave-one-template-out 5-fold split -> `<out>/splits/5fold-by-template.json` (run once the version is finished; every model on it uses this file) |
| `configs/<origin>_<intensity_tree>_v<N>/generator.json` | generator config (trees, merging levels, principal level = intensity tree, acquisition, ...); relative paths are relative to this file |
| `configs/<...>/run.json` | label maps L, level -> label space names, output folder, number of images |
| `visualize-generation.ipynb` | visual check of a version (set `GEN`, `NET` in the first cell) |

```bash
conda activate nxb
./launch.sh --dataset nxb-5subj_nxb16_v0                 # every GPU, ~15 min on 4 GPUs for 1000 images
./launch.sh --dataset <name> --gpus 2 3
python generate.py --dataset <name> -n 8 --out /tmp/try     # quick try elsewhere
python make_splits.py --dataset <name>                      # after the generation: the split of the version
```

New version: copy a config folder, change it, set `"out"` to a new `v<N>`; add a row to
`registry/datasets.csv` with the next free `data_id` (it becomes the nnU-Net dataset ID of every
model trained on it). Never regenerate an existing version in place (rule 2).

The nnU-Net raw dataset of an experiment is not made here any more: `experiments/nnunet/code/make_raw.py`
(called by `01_preprocess.sh`) links it to the version. Before 2026-11-26 each training folder had its
own `generate-data/` (copies kept in `data/synthetic/<...>/meta/code-snapshot/`).

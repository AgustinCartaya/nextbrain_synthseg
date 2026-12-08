#!/usr/bin/env bash
# SuperSynth self-consistency on MRIxFIELDS paired data (3T/7T, 0.5 mm release grid, hemispheres combined,
# brain labels only). Exact commands used to produce every output of this folder (results-summary.md
# conclusions are written by hand from summary_tables.md). Run from anywhere: bash run.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=~/miniconda3/envs/nxb/bin/python
JUPYTER=~/miniconda3/envs/nxb/bin/jupyter

# 1. list the pairs per comparison (pairs.csv, pair_counts.csv)
$PY compute_pairs.py --labelset supersynth --out-dir . --list-only

# 2. per-pair x per-structure Dice and volumes (per_pair_structure.csv, per_pair.csv)
$PY compute_pairs.py --labelset supersynth --out-dir . --jobs 64 2>&1 | tee compute.log

# 3. registration QC (qc.csv), then summary tables (summary_comparison.csv, summary_structure.csv,
#    summary_structure_wide.csv, summary_tables.md)
$PY qc.py --out-dir . --jobs 64
$PY summarize.py --out-dir .

# 4. visual notebook, executed in place (fails the script if a cell errors)
$PY make_notebook.py --labelset supersynth --out-dir .
$JUPYTER nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 results-visual.ipynb

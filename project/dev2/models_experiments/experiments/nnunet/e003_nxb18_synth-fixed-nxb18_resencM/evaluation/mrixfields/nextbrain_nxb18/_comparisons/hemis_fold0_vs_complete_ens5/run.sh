#!/usr/bin/env bash
# hemis_fold0_vs_complete_ens5
# Written by the reorganization of 2026-11-26. Run from anywhere.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python compare.py --gt nextbrain_nxb18 --ref e003_nxb18_synth-fixed-nxb18_resencM/complete_ens5 --ref_name nxb18 \
    --cand e003_nxb18_synth-fixed-nxb18_resencM/hemis_fold0 --cand_name emis \
    --out_dir "$ME/experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/_comparisons/hemis_fold0_vs_complete_ens5/results" --prefix compare_nxb18 \
    > "$ME/experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/_comparisons/hemis_fold0_vs_complete_ens5/compare.log" 2>&1
# notebook (needs results/ above and the evaluations of both variants / models):
# cd "$ME/experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/_comparisons/hemis_fold0_vs_complete_ens5" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb

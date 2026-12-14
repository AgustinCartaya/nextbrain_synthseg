#!/usr/bin/env bash
# e005 hemis_fold0 mapped to nxb18 (predictions/mrixfields/hemis_fold0_nxb18, MRIxFields 7T) vs NextBrain nxb16,
# on the 16 nxb16 structures (17 ventricles / 18 CSF count as "not that structure"). Run from anywhere.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$HERE" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
EXP=$ME/experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
# evaluate_nextbrain.py still imports from libraries/new_nextbrain_utils, which moved to libraries/nxb_mappings
# on 2026-12-02 (same nxb16 groups); PYTHONPATH makes the import resolve without editing the shared script.
export PYTHONPATH="$ME/../libraries/nxb_mappings${PYTHONPATH:+:$PYTHONPATH}"
python evaluate_nextbrain.py --label_space nxb18 \
    --pred_dir "$EXP/predictions/mrixfields/hemis_fold0_nxb18" \
    --gt_dir "$ME/data/real/mrixfields/gt/nextbrain/nxb16" \
    --out_dir "$HERE/results" --fields 7T --workers ${WORKERS:-48} > "$HERE/eval_7T.log" 2>&1
# notebook: cd "$HERE" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb

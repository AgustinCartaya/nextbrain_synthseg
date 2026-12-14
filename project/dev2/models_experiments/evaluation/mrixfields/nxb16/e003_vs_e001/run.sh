#!/usr/bin/env bash
# e003_vs_e001: the four nxb16-space methods (e001 / e003 x complete_ens5 / hemis_fold0) vs NextBrain, ranked
# Written 2026-11-27. Run from anywhere.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python rank.py --out_dir "$ME/evaluation/mrixfields/nxb16/e003_vs_e001/results" --prefix rank_nxb16 \
    --method e001_complete=e001_nxb16_synth-fixed-nxb16_resencM/nextbrain_nxb16/complete_ens5 \
    --method e001_hemis=e001_nxb16_synth-fixed-nxb16_resencM/nextbrain_nxb16/hemis_fold0 \
    --method e003_complete=e003_nxb18_synth-fixed-nxb18_resencM/nextbrain_nxb18/complete_ens5 \
    --method e003_hemis=e003_nxb18_synth-fixed-nxb18_resencM/nextbrain_nxb18/hemis_fold0 \
    > "$ME/evaluation/mrixfields/nxb16/e003_vs_e001/rank.log" 2>&1
# notebook (needs results/ above and the predictions of the four methods):
# cd "$ME/evaluation/mrixfields/nxb16/e003_vs_e001" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb

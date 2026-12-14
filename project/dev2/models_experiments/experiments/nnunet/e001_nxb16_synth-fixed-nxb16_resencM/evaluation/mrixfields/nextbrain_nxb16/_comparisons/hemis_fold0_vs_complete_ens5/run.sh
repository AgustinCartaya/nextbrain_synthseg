#!/usr/bin/env bash
# hemis_fold0_vs_complete_ens5 (e001): paired comparison of the two variants, both vs NextBrain (nxb16)
# Written 2026-11-26 (before: section 10 of ../../hemis_fold0/results-visual.ipynb). Run from anywhere.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python compare.py --gt nextbrain_nxb16 --ref e001_nxb16_synth-fixed-nxb16_resencM/complete_ens5 --ref_name whole \
    --cand e001_nxb16_synth-fixed-nxb16_resencM/hemis_fold0 --cand_name hemis \
    --out_dir "$ME/experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/_comparisons/hemis_fold0_vs_complete_ens5/results" --prefix compare_nxb16 \
    > "$ME/experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/_comparisons/hemis_fold0_vs_complete_ens5/compare.log" 2>&1
# notebook (needs results/ above and the evaluations of both variants; computes results/brainstem_union-* and
# results/caudate_on-background_* if missing):
# cd "$ME/experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/_comparisons/hemis_fold0_vs_complete_ens5" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb

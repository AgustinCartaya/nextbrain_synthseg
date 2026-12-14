#!/usr/bin/env bash
# e006_vs_e003_hemis: paired comparison of e006 complete_fold0 ("e006") vs e003 hemis_fold0 ("e003"), both nxb18
# models (16 nxb16 structures + ventricles 17 + CSF 18), scored vs NextBrain mapped to the 16 nxb16 structures,
# MRIxFields 7T only. e006 = trained on the whole-brain label maps (nxb-5subj-wb), predicted on the whole image;
# e003 = trained on nxb-5subj-csf, predicted per hemisphere (non-brain removed) and merged. Same recipe and intensity
# tree (nxb18). Written 2026-12-08 from ../e004_hemis_vs_e005_hemis/run.sh. Run from anywhere.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python compare.py \
    --ref "$ME/experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/results/per-case.csv" --ref_name e003 \
    --cand "$ME/experiments/nnunet/e006_nxb18_synth-fixed-nxb18-wb_resencM/evaluation/mrixfields/nextbrain_nxb18/complete_fold0/results/per-case.csv" --cand_name e006 \
    --out_dir "$ME/evaluation/mrixfields/nxb16/e006_vs_e003_hemis/results" --prefix compare_nxb16 \
    > "$ME/evaluation/mrixfields/nxb16/e006_vs_e003_hemis/compare.log" 2>&1
# notebook (needs results/ above and the evaluations + predictions of both; computes results/brainstem_union-* and
# results/caudate_on-background_* if missing):
# cd "$ME/evaluation/mrixfields/nxb16/e006_vs_e003_hemis" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb

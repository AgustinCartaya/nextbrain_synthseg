#!/usr/bin/env bash
# e004_hemis_vs_e005_hemis (synthetic, nxb18 tree): paired comparison of e004 fold0 ("e004") vs e005 fold0 ("e005")
# on synthetic case-0 images of nxb-5subj-csf/nxb18/v0 (template 0 = case-1, held out by fold 0 in both),
# 232 nxbsimplified-csf structures vs the synthetic GT, one image set: case-0_first-50 (the first 50 case-0 images,
# 19 intensity classes each). Both models learn nxbsimplified-csf (233 labels) from the same label maps; e004 images
# from the nxb18 intensity tree (= the generator of these images), e005 from the nxbsimplified tree.
# Mirror of ../../nxbsimplified_synth-tree-nxbsimplififed/e004_hemis_vs_e005_hemis (images of e005's generator).
# Folder name as in the real-data comparisons; the images are whole synthetic volumes (no hemisphere split).
# Written 2026-12-11. Run from anywhere.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$HERE" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
L=evaluation/synthetic/synth-fixed-nxb18/nextbrain_nxbsimplified/fold0
E4=$ME/experiments/nnunet/e004_nxbsimplified-csf_synth-fixed-nxb18_resencM
E5=$ME/experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python "$HERE/compare_synthetic.py" \
    --ref "$E5/$L/results/per-case.csv" --ref_name e005 \
    --cand "$E4/$L/results/per-case.csv" --cand_name e004 \
    --out_dir "$HERE/results" --prefix compare_synthetic > "$HERE/compare.log" 2>&1
mkdir -p "$HERE/meta/code-snapshot"
cp "$HERE/run.sh" "$HERE/compare_synthetic.py" "$ME/evaluation/code/compare.py" "$ME/evaluation/code/evalcommon.py" \
   "$HERE/meta/code-snapshot/"
if [ -f "$HERE/make_results_visual.py" ]; then cp "$HERE/make_results_visual.py" "$HERE/meta/code-snapshot/"; fi
# notebook (needs results/ above, both evaluations' results/ incl. confusion.npz, and both predictions):
# cd "$HERE" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb

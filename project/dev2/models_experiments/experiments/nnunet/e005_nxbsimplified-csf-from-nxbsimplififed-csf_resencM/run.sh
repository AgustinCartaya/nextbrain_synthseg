#!/usr/bin/env bash
# e005: preprocess (if not done yet) and train fold 0, detached in the background.
# Usage (env nnunet, from anywhere):  bash run.sh [gpu]        (default GPU 3)
#   resume an interrupted training:   EXTRA="--c" bash run.sh [gpu]
# Follow: tail -f train/logs/run_*.log  (then train/logs/preprocess_*.log, train/logs/train_*_fold0.log)
# Stop:   pgrep -af "nnUNetv2_train 3 3d_fullres 0 "  then  pkill -f "nnUNetv2_train 3 3d_fullres 0 "
# Needs the row of nxb-5subj-csf/nxbsimplified/v0 (data_id 003) in registry/datasets.csv: env.sh refuses otherwise.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
C="$(cd "$HERE/../code" && pwd)"
GPU=${1:-3}
# few export workers: the final validation export with 233 classes is RAM-hungry (as in e004)
NDEF=${nnUNet_def_n_proc:-2}
command -v nnUNetv2_train >/dev/null || { echo "nnU-Net not found: conda activate nnunet" >&2; exit 1; }

# fail now (not in the background) if config.yaml disagrees with the registry
( source "$C/env.sh" "$HERE" >/dev/null )

LOG_DIR="$HERE/train/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run_$(date +%Y-%m-%d_%H%M%S).log"
SPLIT="$HERE/train/nnUNet_preprocessed/Dataset003_nxbsimplified-csf/splits_final.json"

# 01_preprocess.sh: make_raw.py (raw dataset = hard links to data/synthetic/nxb-5subj-csf/nxbsimplified/v0/images,
# labelsTr -> labels/nxbsimplified-csf) + nnUNetv2_plan_and_preprocess (3d_fullres, ResEnc M) + share_images.py
# (first dataset on this data version: moves the preprocessed images into
# cache/nnunet-preprocessed/nxb-5subj-csf/nxbsimplified/v0/nnUNetPlans_3d_fullres and links them back)
# + copy_split.py (splits/5fold-by-template.json -> splits_final.json). Skipped when splits_final.json exists.
setsid nohup bash -c "
    set -euo pipefail
    export nnUNet_def_n_proc=$NDEF
    echo \"\$(date '+%F %T') start (gpu $GPU, nnUNet_def_n_proc=$NDEF, EXTRA='${EXTRA:-}')\"
    if [ -f '$SPLIT' ]; then echo 'preprocessing already done, skipped'
    else bash '$C/01_preprocess.sh' '$HERE'; fi
    echo \"\$(date '+%F %T') training fold 0\"
    EXTRA='${EXTRA:-}' bash '$C/02_train.sh' '$HERE' 0 '$GPU'
    echo \"\$(date '+%F %T') done\"
" > "$LOG" 2>&1 < /dev/null &
echo "e005 fold 0 -> GPU $GPU (pid $!, log $LOG)"

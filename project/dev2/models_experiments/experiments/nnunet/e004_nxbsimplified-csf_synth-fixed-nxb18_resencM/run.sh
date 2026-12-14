#!/usr/bin/env bash
# e004_nxbsimplified-csf_synth-fixed-nxb18_resencM: preprocess (if not done yet) and train fold 0, detached in the background.
# Usage (env nnunet, from anywhere):  bash run.sh [gpu]        (default GPU 2)
#   resume an interrupted training:   EXTRA="--c" bash run.sh [gpu]
# Follow: tail -f train/logs/run_*.log  (then train/logs/preprocess_*.log, train/logs/train_*_fold0.log)
# Stop:   pkill -f "nnUNetv2_train 2 3d_fullres 0 .*nnUNetResEncUNetMPlans"   (check with pgrep -af first:
#         e003 uses the same dataset id 2)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
C="$(cd "$HERE/../code" && pwd)"
GPU=${1:-2}
command -v nnUNetv2_train >/dev/null || { echo "nnU-Net not found: conda activate nnunet" >&2; exit 1; }

# fail now (not in the background) if config.yaml disagrees with the registry
( source "$C/env.sh" "$HERE" >/dev/null )

LOG_DIR="$HERE/train/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run_$(date +%Y-%m-%d_%H%M%S).log"
SPLIT="$HERE/train/nnUNet_preprocessed/Dataset002_nxbsimplified-csf/splits_final.json"

# 01_preprocess.sh: make_raw.py (raw dataset = links to data/synthetic/nxb-5subj-csf/nxb18/v0, labelsTr ->
# labels/nxbsimplified-csf) + plan/preprocess + share_images.py (images replaced by links to the existing
# cache/nnunet-preprocessed/nxb-5subj-csf/nxb18/v0 store, after checking the image plan matches) + copy_split.py.
# Skipped when splits_final.json exists (its last step).
setsid nohup bash -c "
    set -euo pipefail
    echo \"\$(date '+%F %T') start (gpu $GPU, EXTRA='${EXTRA:-}')\"
    if [ -f '$SPLIT' ]; then echo 'preprocessing already done, skipped'
    else bash '$C/01_preprocess.sh' '$HERE'; fi
    echo \"\$(date '+%F %T') training fold 0\"
    EXTRA='${EXTRA:-}' bash '$C/02_train.sh' '$HERE' 0 '$GPU'
    echo \"\$(date '+%F %T') done\"
" > "$LOG" 2>&1 < /dev/null &
echo "e004 fold 0 -> GPU $GPU (pid $!, log $LOG)"

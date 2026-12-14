#!/usr/bin/env bash
# nextbrain_5cases / fold0: fold 0 of this experiment on the 5 NextBrain ex vivo hemisphere images
# (data/real/nextbrain_5cases/images, 0.2 mm, already hemispheres -> no split / merge), raw nxbsimplified-csf values.
#
#   images/<case>.nii.gz (0.2 mm)
#   -> _work/inputs/<case>_0000.nii.gz      resample.py down: 0.4 mm (training spacing), cubic
#   -> _work/pred_idx/<case>.nii.gz         nnUNetv2_predict, checkpoint_final, mirroring on (indices, 0.4 mm)
#   -> _work/pred_raw/<case>.nii.gz         code/map_labels.py: indices -> raw values
#   -> <case>.nii.gz                        resample.py up: nearest neighbour onto the native 0.2 mm image grid
# Resampling outside nnU-Net: otherwise it exports the 233 probabilities at 0.2 mm (~370 GB per case).
#
# Usage (from anywhere; detaches itself):  GPU=2 NPS=1 bash run.sh      Log: logs/run_*.log
set -euo pipefail
V=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$V" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
EXP=$ME/experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM
CODE=$ME/experiments/nnunet/code
IMG=$ME/data/real/nextbrain_5cases/images
FOLD=0
GPU=${GPU:-3}
NPP=${NPP:-2}
NPS=${NPS:-1}
W=$V/_work; LOGS=$V/logs
mkdir -p "$LOGS"

if [ -z "${_RUN_BG:-}" ]; then
    log="$LOGS/run_$(date +%Y%m%d_%H%M%S).log"
    _RUN_BG=1 GPU="$GPU" NPP="$NPP" NPS="$NPS" setsid nohup bash "$0" "$@" > "$log" 2>&1 < /dev/null &
    echo "PID $! -> $log"; exit 0
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nnunet
source "$CODE/env.sh" "$EXP"
LABEL_SPACE=$nnUNet_raw/$DATASET_NAME/label_space.json
CKPT=$nnUNet_results/$DATASET_NAME/${TRAINER}__${PLANS}__3d_fullres/fold_$FOLD/checkpoint_final.pth
[ -f "$CKPT" ] || { echo "no $CKPT" >&2; exit 1; }
echo "model: $CKPT"; echo "images: $IMG ($(ls "$IMG"/*.nii.gz | wc -l))"; echo "start: $(date)"

python "$V/resample.py" down --src "$IMG" --out "$W/inputs" --spacing 0.4
CUDA_VISIBLE_DEVICES=$GPU nnUNetv2_predict -i "$W/inputs" -o "$W/pred_idx" \
    -d "$DATASET_ID" -c 3d_fullres -p "$PLANS" -tr "$TRAINER" -f "$FOLD" -npp "$NPP" -nps "$NPS" --continue_prediction
python "$CODE/map_labels.py" --input "$W/pred_idx" --output "$W/pred_raw" --label_space "$LABEL_SPACE"
python "$V/resample.py" up --src "$W/pred_raw" --ref "$IMG" --out "$V"
echo "$(ls "$V"/*.nii.gz | wc -l) final predictions in $V"
echo "all done: $(date)"

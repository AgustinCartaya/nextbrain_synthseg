#!/usr/bin/env bash
# hemis_fold0: models/checkpoint_final.pt (fold 0) on each MRIxFields hemisphere image
# (data/real/mrixfields/images/hemis), then merge, then evaluation vs NextBrain. 3T only, T1w / T2w / FLAIR.
# Same pipeline as experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/predictions/mrixfields/hemis_fold0
# (predict_hemis.sh + merge_hemis.sh), with ../../../predict_hemis.py instead of nnUNetv2_predict.
#
#   bash run.sh                 # GPUs "0 3", 2 workers per GPU; runs in the background
#   PER_GPU=1 bash run.sh "1 2"
# Outputs: <contrast>/3T/<case>.nii.gz (merged, grid of the input image), _work/split_preds/ (hemispheres),
#          logs/. Resume: run again (finished hemispheres / merged cases are skipped).
set -uo pipefail
V=$(cd "$(dirname "$0")" && pwd)
EXP=$(cd "$V/../../.." && pwd)
ME=$(cd "$EXP/../../.." && pwd)                                   # models_experiments
MERGE=$(cd "$ME/.." && pwd)/libraries/new_nextbrain_utils/merge_emis.py
CONTRASTS=T1w,T2w,FLAIR
FIELDS=3T
mkdir -p "$V/logs"
if [ -z "${_RUN_BG:-}" ]; then
    log="$V/logs/run_$(date +%Y%m%d_%H%M%S).log"
    _RUN_BG=1 setsid nohup bash "$0" "$@" > "$log" 2>&1 < /dev/null &
    echo "PID $! -> $log"; exit 0
fi
read -ra GPUS <<< "${1:-0 3}"
PER_GPU=${PER_GPU:-2}
NW=$(( ${#GPUS[@]} * PER_GPU ))
source "$(conda info --base)/etc/profile.d/conda.sh"

# ---- 1. prediction of every hemisphere
conda activate BrainST
echo "$(date) prediction: $NW workers on GPUs ${GPUS[*]}"
for ((k = 0; k < NW; k++)); do
    g=${GPUS[$(( k % ${#GPUS[@]} ))]}
    OMP_NUM_THREADS=8 python "$EXP/predict_hemis.py" --out_dir "$V" --contrasts $CONTRASTS --fields $FIELDS \
        --device cuda:$g --num_parts $NW --part_id $k > "$V/logs/worker${k}_gpu${g}.log" 2>&1 &
done
wait
rm -rf "$EXP/__pycache__"
nh=0; for c in ${CONTRASTS//,/ }; do for f in ${FIELDS//,/ }; do
    nh=$((nh + $(find "$ME/data/real/mrixfields/images/hemis/$c/$f" -name '*_0000.left.nii.gz' | wc -l))); done; done
np_=$(find "$V/_work/split_preds" -name '*.nii.gz' ! -name '*.tmp.nii.gz' | wc -l)
echo "$(date) prediction done: $np_ hemispheres predicted / $((2 * nh)) expected"
[ "$np_" -eq $((2 * nh)) ] || { echo "missing hemispheres (see logs/worker*.log): run again"; exit 1; }

# ---- 2. merge left + right (as merge_hemis.sh)
conda activate nxb
IN=$V/_work/split_preds
echo "$(date) merge"
find "$IN" -name '*_left.nii.gz' | sort | while IFS= read -r l; do
    r=${l%_left.nii.gz}_right.nii.gz; rel=${l#$IN/}; o=$V/${rel%_left.nii.gz}.nii.gz
    [ -s "$o" ] && continue
    mkdir -p "$(dirname "$o")"
    printf '%s\0%s\0%s\0' "$l" "$r" "$o"
done | xargs -0 -n 3 -P 16 sh -c 'python "$0" --l "$1" --r "$2" --o "$3"' "$MERGE"
echo "$(date) merged: $(find "$V" -path "$V/_work" -prune -o -name '*.nii.gz' -print | wc -l) cases"

# ---- 3. evaluation vs NextBrain
echo "$(date) evaluation"
bash "$EXP/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/run.sh"
echo "$(date) all done"

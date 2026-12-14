#!/usr/bin/env bash
# synthetic / fold0: fold 0 of e004 on case-0 (template 0) images of nxb-5subj-csf/nxbsimplified/v0
# (the data of e005), to compare with e005's fold-0 validation predictions of the same images
# (e005/predictions/synthetic/synth-tree-nxbsimplified/fold0/<set>/ = links to its validation/).
#
#   case-0_<set>.csv (img_path)        sets: all_gaussians (> 200 intensity classes), 20l_gaussians (< 20)
#   -> _work/<set>/inputs/<id>_0000.nii.gz   symlink to img_path (0.4 mm = training spacing, no resampling)
#   -> fold0/<set>/<id>.nii.gz               nnUNetv2_predict, checkpoint_final, mirroring on
#
# Output = nnU-Net label INDICES of nxbsimplified-csf (not raw values), like e005's validation/ and the
# GT labels/nxbsimplified-csf/ of the CSVs. e004 (Dataset002) and e005 (Dataset003) label_space.json have
# the same index <-> raw value table (only two names differ), so indices are directly comparable.
#
# Usage (from anywhere; detaches itself):  bash run.sh      GPUS="2 3" NPP=2 NPS=2 SETS="all_gaussians 20l_gaussians"
# One set per GPU, in parallel. Re-running resumes (--continue_prediction). Log: logs/run_*.log (+ logs/<set>.log)
set -euo pipefail
V=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$V" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
EXP=$ME/experiments/nnunet/e004_nxbsimplified-csf_synth-fixed-nxb18_resencM
CODE=$ME/experiments/nnunet/code
FOLD=0
GPUS=${GPUS:-2 3}
NPP=${NPP:-2}
NPS=${NPS:-2}
SETS=${SETS:-all_gaussians 20l_gaussians}
W=$V/_work; LOGS=$V/logs
mkdir -p "$LOGS"

if [ -z "${_RUN_BG:-}" ]; then
    log="$LOGS/run_$(date +%Y%m%d_%H%M%S).log"
    _RUN_BG=1 GPUS="$GPUS" NPP="$NPP" NPS="$NPS" SETS="$SETS" setsid nohup bash "$0" "$@" > "$log" 2>&1 < /dev/null &
    echo "PID $! -> $log"; exit 0
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nnunet
source "$CODE/env.sh" "$EXP"
CKPT=$nnUNet_results/$DATASET_NAME/${TRAINER}__${PLANS}__3d_fullres/fold_$FOLD/checkpoint_final.pth
[ -f "$CKPT" ] || { echo "no $CKPT" >&2; exit 1; }
read -ra G <<< "$GPUS"; read -ra S <<< "$SETS"
echo "model: $CKPT"; echo "sets: ${S[*]}  GPUs: ${G[*]} (NPP=$NPP NPS=$NPS)"; echo "start: $(date)"

pids=()
for i in "${!S[@]}"; do
    set_=${S[$i]}; gpu=${G[$(( i % ${#G[@]} ))]}
    csv=$V/case-0_$set_.csv; in=$W/$set_/inputs; out=$V/fold$FOLD/$set_
    mkdir -p "$in" "$out"
    tail -n +2 "$csv" | while IFS=, read -r id n img gt; do ln -sfn "$img" "$in/${id}_0000.nii.gz"; done
    echo "$set_: $(ls "$in" | wc -l) inputs -> $out (GPU $gpu)"
    CUDA_VISIBLE_DEVICES=$gpu nnUNetv2_predict -i "$in" -o "$out" \
        -d "$DATASET_ID" -c 3d_fullres -p "$PLANS" -tr "$TRAINER" -f "$FOLD" -chk checkpoint_final.pth \
        -npp "$NPP" -nps "$NPS" --continue_prediction > "$LOGS/$set_.log" 2>&1 &
    pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
for set_ in "${S[@]}"; do
    echo "$set_: $(ls "$V/fold$FOLD/$set_"/*.nii.gz | wc -l) / $(( $(wc -l < "$V/case-0_$set_.csv") - 1 )) predictions"
done
echo "all done (rc=$rc): $(date)"; exit $rc

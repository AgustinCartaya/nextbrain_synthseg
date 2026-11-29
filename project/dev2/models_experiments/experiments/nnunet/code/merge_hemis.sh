#!/usr/bin/env bash
# Hemisphere pipeline, step 3: merge the left and right hemisphere predictions (predict_hemis.sh)
# into one segmentation with dev2/libraries/new_nextbrain_utils/merge_emis.py.
#
#   <V>/_work/split_preds/<contrast>/<field>/<case>_left.nii.gz + <case>_right.nii.gz
#   -> <V>/<contrast>/<field>/<case>.nii.gz      (same grid as the input image)
#   with <V> = <exp>/predictions/mrixfields/hemis_fold<FOLD>
#
# merge_emis.py: each voxel takes the non-zero label of its hemisphere; where both are non-zero the
# left one wins.
#
# Usage:  bash merge_hemis.sh <exp>            (env nxb; JOBS cases in parallel, default 16)
#         JOBS=32 FOLD=0 bash merge_hemis.sh <exp>
# Already merged cases are skipped (delete <V>/<contrast>/... to redo them). Log: <V>/logs/merge_*.log
# Before the reorganization (2026-11-26): models/<net>/predictions_emis/fold_0/merge_hemis.sh.
set -euo pipefail
CODE=$(cd "$(dirname "$0")" && pwd)
ME_ROOT=$(cd "$CODE/../../.." && pwd)
EXP_ARG=${1:?"usage: bash merge_hemis.sh <exp>"}
if [ -d "$EXP_ARG" ]; then EXP_DIR=$(cd "$EXP_ARG" && pwd); else EXP_DIR=$ME_ROOT/experiments/nnunet/$EXP_ARG; fi
FOLD=${FOLD:-0}
V=${V:-$EXP_DIR/predictions/mrixfields/hemis_fold$FOLD}
MERGE=$(cd "$ME_ROOT/.." && pwd)/libraries/new_nextbrain_utils/merge_emis.py
IN=$V/_work/split_preds
OUT=$V
LOGS=$V/logs
JOBS=${JOBS:-16}
mkdir -p "$LOGS"
log="$LOGS/merge_$(date +%Y%m%d_%H%M%S).log"

[ -d "$IN" ] || { echo "no $IN: run predict_hemis.sh first" >&2; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nxb

{
    echo "input:  $IN"; echo "output: $OUT"; echo "start:  $(date)"
    find "$IN" -name '*_left.nii.gz' | sort | while IFS= read -r l; do
        r=${l%_left.nii.gz}_right.nii.gz
        rel=${l#$IN/}; o=$OUT/${rel%_left.nii.gz}.nii.gz
        if [ ! -s "$r" ]; then echo "MISSING right hemisphere: $r" >&2; continue; fi
        [ -s "$o" ] && continue
        mkdir -p "$(dirname "$o")"
        printf '%s\0%s\0%s\0' "$l" "$r" "$o"
    done | xargs -0 -n 3 -P "$JOBS" sh -c 'python "$0" --l "$1" --r "$2" --o "$3"' "$MERGE"
    nl=$(find "$IN" -name '*_left.nii.gz' | wc -l); nm=$(find "$OUT" -path "$OUT/_work" -prune -o -name '*.nii.gz' -print 2>/dev/null | wc -l)
    echo "finished: $(date). $nm merged / $nl cases with a left prediction"
} 2>&1 | tee "$log"

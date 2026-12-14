#!/usr/bin/env bash
# Step 3: merge the left and right hemisphere predictions (predict_hemis.sh) into one segmentation
# with libraries/new_nextbrain_utils/merge_emis.py.
#
#   splited_images/<contrast>/<field>/<case>_left.nii.gz + <case>_right.nii.gz
#   -> complete_images/<contrast>/<field>/<case>.nii.gz      (same grid as the input image, labels 0..18)
#
# merge_emis.py: each voxel takes the non-zero label of its hemisphere; where both are non-zero the
# left one wins.
#
# Usage:  bash merge_hemis.sh            (env nxb; JOBS cases in parallel, default 16)
#         JOBS=32 bash merge_hemis.sh
# Already merged cases are skipped (delete complete_images/... to redo them). Log: logs/merge_*.log
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MERGE=/home/agustin/phd/synthseg_nextbrain/project/dev2/libraries/new_nextbrain_utils/merge_emis.py
IN=$HERE/splited_images
OUT=$HERE/complete_images
LOGS=$HERE/logs
JOBS=${JOBS:-16}
mkdir -p "$LOGS"
log="$LOGS/merge_$(date +%Y%m%d_%H%M%S).log"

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
    nl=$(find "$IN" -name '*_left.nii.gz' | wc -l); nm=$(find "$OUT" -name '*.nii.gz' 2>/dev/null | wc -l)
    echo "finished: $(date). $nm merged / $nl cases with a left prediction"
} 2>&1 | tee "$log"

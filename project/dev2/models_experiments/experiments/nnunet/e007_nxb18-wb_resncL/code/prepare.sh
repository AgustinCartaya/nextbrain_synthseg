#!/usr/bin/env bash
# e007: raw dataset + whole-image plan + preprocessed data reused from e006 (no nnUNetv2_preprocess).
# Usage (env nnunet):  bash code/prepare.sh            (writes only in <e007>/train)
#   another patch:     MAKE_PLAN_ARGS="--margin 16" bash code/prepare.sh
# Steps:
#   1. ../code/make_raw.py         raw dataset: hard links to data/synthetic/nxb-5subj-wb/nxb18/v0/images, labelsTr symlink
#   2. reuse_preprocessed.py --fingerprint   dataset_fingerprint.json copied from e006 (same raw data)
#   3. make_plan.py                nnUNetResEncUNetLWholeImagePlans.json (3d_fullres, patch = whole image, batch 1)
#   4. reuse_preprocessed.py       images -> symlinks to cache/nnunet-preprocessed/.../nnUNetPlans_3d_fullres,
#                                  seg/pkl/gt_segmentations copied from e006
#   5. ../code/copy_split.py       splits/5fold-by-template.json -> splits_final.json
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
C="$(cd "$HERE/../code" && pwd)"
source "$C/env.sh" "$HERE"
mkdir -p "$LOG_DIR"
{
    [ -f "$nnUNet_raw/$DATASET_NAME/dataset.json" ] || python "$C/make_raw.py" --exp "$HERE"
    python "$HERE/code/reuse_preprocessed.py" --fingerprint
    python "$HERE/code/make_plan.py" ${MAKE_PLAN_ARGS:-}
    python "$HERE/code/reuse_preprocessed.py"
    python "$C/copy_split.py"
} 2>&1 | tee "$LOG_DIR/prepare_${PLANS}.log"

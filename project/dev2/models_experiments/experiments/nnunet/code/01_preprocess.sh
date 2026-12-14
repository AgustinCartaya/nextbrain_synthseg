#!/usr/bin/env bash
# Plan + preprocess one dataset and give nnU-Net the split of its data version.
# Usage: bash 01_preprocess.sh <exp>            exp: experiment id (experiments/nnunet/<exp>) or folder
#        PLANNER=nnUNetPlannerResEncL PLANS=nnUNetResEncUNetLPlans bash 01_preprocess.sh e001_nxb16_synth-fixed-nxb16_resencM
# Run it once the data version is finished and has its split (generate-data/make_splits.py);
# copy_split.py checks that the split covers exactly labelsTr / numTraining.
# Builds the raw dataset with make_raw.py first if <exp>/train/nnUNet_raw/<dataset> does not exist.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh "${1:?exp required (id or folder)}"
NP=${NP:-16}

mkdir -p "$LOG_DIR"
# raw dataset = links to data/synthetic/<...> (made once per experiment)
[ -f "$nnUNet_raw/$DATASET_NAME/dataset.json" ] || python make_raw.py --exp "$EXP_DIR"
{
    # Only 3d_fullres: data is isotropic 0.4 mm
    nnUNetv2_plan_and_preprocess -d "$DATASET_ID" -c 3d_fullres -pl "$PLANNER" -np "$NP" -npfp "$NP" \
        --verify_dataset_integrity
    # Keep one copy of the images for every experiment on the same data (GT stays per experiment)
    python share_images.py
    # After planning, so the custom split is never overwritten
    python copy_split.py
} 2>&1 | tee "$LOG_DIR/preprocess_${PLANS}.log"

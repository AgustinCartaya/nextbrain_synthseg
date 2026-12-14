#!/usr/bin/env bash
# hemis_fold0
# Written by the reorganization of 2026-11-26. Run from anywhere.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
# fold 0 on each hemisphere (data/real/mrixfields/images/hemis), then merge (background job)
FOLD=0 bash "$ME/experiments/nnunet/code/run_hemis.sh" e003_nxb18_synth-fixed-nxb18_resencM "$@"

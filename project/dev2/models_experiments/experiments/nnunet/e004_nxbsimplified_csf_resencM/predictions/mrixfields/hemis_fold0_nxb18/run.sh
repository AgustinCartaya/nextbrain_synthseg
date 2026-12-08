#!/usr/bin/env bash
# hemis_fold0_nxb18: hemis_fold0 (raw nxbsimplified-csf) mapped to nxb18 (0..18), ventricles put back (map_nxb18.py).
# Run from anywhere after ../hemis_fold0 is finished.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
mkdir -p "$HERE/logs"
python "$HERE/map_nxb18.py" --workers ${WORKERS:-16} 2>&1 | tee "$HERE/logs/map_nxb18_$(date +%Y%m%d_%H%M%S).log"

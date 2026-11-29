#!/usr/bin/env bash
# Generate a dataset version in the background (survives closing the terminal).
#   ./launch.sh --dataset nxb-5subj_nxb16_v0                 every GPU
#   ./launch.sh --dataset nxb-5subj_nxb16_v0 --gpus 0 2      chosen GPUs (any option of generate.py)
# Log: <out>/logs/generate_*.log  (<out> = "out" of configs/<dataset>/run.json, or --out)
# Stop:  pkill -f generate-data/generate.py
# Resume after a stop or a crash: run the same command again (finished cases are skipped).
set -e
cd "$(dirname "$0")"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nxb
# output folder: --out if given, else run.json
OUT=$(python - "$@" <<'PYEOF'
import json, sys
from pathlib import Path
a = sys.argv[1:]
if "--out" in a:
    print(Path(a[a.index("--out") + 1]).resolve()); sys.exit()
ds = a[a.index("--dataset") + 1]
print((Path("..") / json.loads(Path(f"configs/{ds}/run.json").read_text())["out"]).resolve())
PYEOF
)
mkdir -p "$OUT/logs"
log="$OUT/logs/generate_$(date +%Y%m%d_%H%M%S).log"
nohup python -u generate.py "$@" > "$log" 2>&1 &
echo "PID $! -> $log"

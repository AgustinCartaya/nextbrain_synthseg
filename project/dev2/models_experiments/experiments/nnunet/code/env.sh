# Source before any nnU-Net command:  source env.sh <exp>
#   exp: experiment id (e001_nxb16_synth-fixed-nxb16_resencM) or path to experiments/nnunet/<exp_id>
# Reads <exp>/config.yaml and points nnU-Net to <exp>/train/. Every experiment has its own
# nnU-Net roots; its raw dataset only links to data/synthetic/<origin>/<intensity_tree>/<version>
# (imagesTr: hard links to images/, labelsTr: symlink to labels/<label_space>/, see make_raw.py).
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ME_ROOT="$(cd "$CODE_DIR/../../.." && pwd)"                   # models_experiments
_EXP=${1:?"usage: source env.sh <exp_id | experiment folder>"}
if [ -d "$_EXP" ]; then EXP_DIR="$(cd "$_EXP" && pwd)"; else EXP_DIR="$ME_ROOT/experiments/nnunet/$_EXP"; fi
[ -f "$EXP_DIR/config.yaml" ] || { echo "no config.yaml in $EXP_DIR" >&2; return 1 2>/dev/null || exit 1; }
export EXP_DIR ME_ROOT CODE_DIR

# config.yaml -> shell variables (python with pyyaml: envs nnunet and nxb have it)
_CFG_VARS="$(python - "$EXP_DIR/config.yaml" <<'EOF'
import shlex, sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
d, n = c["train_data"], c["nnunet"]
data = f'{d["origin"]}/{d["intensity_tree"]}/{d["version"]}'
# rule: nnU-Net dataset = Dataset<data_id of the training data, registry/datasets.csv>_<label_space>
# (models trained on the same images share the ID; e003 on nxb-5subj-csf/nxb18/v0 = 002 -> Dataset002_nxb18)
import csv, pathlib
reg = pathlib.Path(sys.argv[1]).resolve().parents[3] / "registry" / "datasets.csv"
num = {r["dataset"]: r["data_id"] for r in csv.DictReader(open(reg))}.get(data)
if not num:
    sys.exit(f'{reg}: no data_id for {data} (add the data version to the registry)')
num = int(num)
want = f'Dataset{num:03d}_{c["label_space"]}'
if int(n["dataset_id"]) != num or n["dataset_name"] != want:
    sys.exit(f'config.yaml: nnunet.dataset_id/dataset_name must be {num} / {want} '
             f'(got {n["dataset_id"]} / {n["dataset_name"]})')
for k, v in dict(EXP_ID=c["exp_id"], NET=c["label_space"], DATA_ID=data, SPLIT=c["split"],
                 DATASET_ID=n["dataset_id"], DATASET_NAME=n["dataset_name"],
                 CFG_PLANNER=n["planner"], CFG_PLANS=n["plans"], CFG_TRAINER=n["trainer"],
                 CFG_CONFIGURATION=n["configuration"]).items():
    print(f"export {k}={shlex.quote(str(v))}")
EOF
)" || { echo "cannot read $EXP_DIR/config.yaml" >&2; return 1 2>/dev/null || exit 1; }
eval "$_CFG_VARS"; unset _CFG_VARS

export DATA_DIR="$ME_ROOT/data/synthetic/$DATA_ID"
export MODEL_DIR="$EXP_DIR/train"
export nnUNet_raw="$MODEL_DIR/nnUNet_raw"
export nnUNet_preprocessed="$MODEL_DIR/nnUNet_preprocessed"
export nnUNet_results="$MODEL_DIR/nnUNet_results"
export LOG_DIR="$MODEL_DIR/logs"
# Preprocessed images shared by the experiments trained on the same data (see share_images.py)
export SHARED_PREPROCESSED="$ME_ROOT/cache/nnunet-preprocessed/$DATA_ID"
export PLANS_DIR="$DATA_DIR/meta/plans"      # per-image JSON of the generator, records the template used

# Planner and plans name must match (ResEnc M -> nnUNetResEncUNetMPlans,
# ResEnc L -> nnUNetResEncUNetLPlans, ExperimentPlanner -> nnUNetPlans).
# Defaults from config.yaml; an environment variable still overrides them.
export PLANNER=${PLANNER:-$CFG_PLANNER}
export PLANS=${PLANS:-$CFG_PLANS}
export TRAINER=${TRAINER:-$CFG_TRAINER}

# 128 cores shared by up to 15 trainings: keep data augmentation workers moderate
export nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-12}

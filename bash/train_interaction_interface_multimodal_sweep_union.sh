#!/bin/bash
#SBATCH --job-name=multimodal_union
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# Blackwell (rtx_pro_6000, sm_120) is unsupported by the conda PyTorch builds
#SBATCH --constraint="a100|h100|h200|l40s"
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --array=1-24%4
#SBATCH --output=/cluster/tufts/cowenlab/wlou01/D-SCRIPT/logs/%A_%a_multimodal_union.out
#SBATCH --error=/cluster/tufts/cowenlab/wlou01/D-SCRIPT/logs/%A_%a_multimodal_union.err
set -euo pipefail
export REPO_ROOT=${REPO_ROOT:-/cluster/tufts/cowenlab/wlou01/D-SCRIPT}
cd "$REPO_ROOT"
TASK_ID=${SLURM_ARRAY_TASK_ID:?Submit as an array or set SLURM_ARRAY_TASK_ID}
# pooled_dim:layers combos x learning rates x seeds 22/23
COMBOS=(64:2 64:4 64:6 128:2 128:4 128:6)
LRS=(0.00025 0.00015)
TOTAL=$((2 * ${#COMBOS[@]} * ${#LRS[@]}))
[[ "$TASK_ID" =~ ^[0-9]+$ ]] && (( TASK_ID >= 1 && TASK_ID <= TOTAL )) || {
    echo "Task ID must be 1-$TOTAL" >&2; exit 1;
}
INDEX=$((TASK_ID - 1))
export LR=${LRS[$((INDEX / (2 * ${#COMBOS[@]})))]}
IFS=: read -r POOLED_DIM INTERFACE_TRANSFORMER_LAYERS <<< "${COMBOS[$(((INDEX / 2) % ${#COMBOS[@]}))]}"
export POOLED_DIM INTERFACE_TRANSFORMER_LAYERS
export SEED=$((22 + INDEX % 2))
export TRAIN=${TRAIN:-$REPO_ROOT/data/union_direct_7015_train.tsv}
export TEST=${TEST:-$REPO_ROOT/data/union_direct_7015_validation.tsv}
export POOLED_CACHE=${POOLED_CACHE:-$REPO_ROOT/embeddings/milasol_union}
export OUTPUT_BASE=${OUTPUT_BASE:-$REPO_ROOT/results/interface_multimodal_union_sweep}
export INTERFACE_TRANSFORMER_MODE=negative_both_head
export WANDB_TAGS="union_direct_7015,train,bidirect,contact,interface_latent,transformer,traceable"
export WANDB_RUN_GROUP="interaction_interface_multimodal_union"
export RUN_NAME="multimodal_union_pd${POOLED_DIM}_layers${INTERFACE_TRANSFORMER_LAYERS}_lr${LR}_s${SEED}"
echo "Task $TASK_ID: POOLED_DIM=$POOLED_DIM LAYERS=$INTERFACE_TRANSFORMER_LAYERS LR=$LR SEED=$SEED"
echo "Output: $OUTPUT_BASE/$RUN_NAME"
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi
[[ ! -e "$OUTPUT_BASE/$RUN_NAME/results.log" ]] || {
    echo 'Output already exists; choose a new OUTPUT_BASE to preserve prior results' >&2; exit 1;
}
exec bash "$REPO_ROOT/bash/train_interaction_interface_multimodal_bernett.sh"

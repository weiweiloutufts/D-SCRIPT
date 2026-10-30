#!/bin/bash
#SBATCH --job-name=multimodal_sweep2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# Blackwell (rtx_pro_6000, sm_120) is unsupported by the conda PyTorch builds
#SBATCH --constraint="a100|h100|h200|l40s"
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --array=1-10%4
#SBATCH --output=/cluster/tufts/cowenlab/wlou01/D-SCRIPT/logs/%A_%a_multimodal_sweep2.out
#SBATCH --error=/cluster/tufts/cowenlab/wlou01/D-SCRIPT/logs/%A_%a_multimodal_sweep2.err
set -euo pipefail
export REPO_ROOT=${REPO_ROOT:-/cluster/tufts/cowenlab/wlou01/D-SCRIPT}
cd "$REPO_ROOT"
TASK_ID=${SLURM_ARRAY_TASK_ID:?Submit as an array or set SLURM_ARRAY_TASK_ID}
# pooled_dim:layers combos; pd64 layers6 lr0.00025 is covered by the first sweep
COMBOS=(64:2 64:4 128:2 128:4 128:6)
[[ "$TASK_ID" =~ ^[0-9]+$ ]] && (( TASK_ID >= 1 && TASK_ID <= 2 * ${#COMBOS[@]} )) || {
    echo "Task ID must be 1-$((2 * ${#COMBOS[@]}))" >&2; exit 1;
}
INDEX=$((TASK_ID - 1))
COMBO=${COMBOS[$((INDEX / 2))]}
export POOLED_DIM=${COMBO%%:*}
export INTERFACE_TRANSFORMER_LAYERS=${COMBO##*:}
export LR=0.00025
export SEED=$((22 + INDEX % 2))
export OUTPUT_BASE=${OUTPUT_BASE:-$REPO_ROOT/results/interface_multimodal_sweep}
export INTERFACE_TRANSFORMER_MODE=negative_both_head
export RUN_NAME="multimodal_pd${POOLED_DIM}_layers${INTERFACE_TRANSFORMER_LAYERS}_lr${LR}_s${SEED}"
echo "Task $TASK_ID: POOLED_DIM=$POOLED_DIM LAYERS=$INTERFACE_TRANSFORMER_LAYERS LR=$LR SEED=$SEED"
echo "Output: $OUTPUT_BASE/$RUN_NAME"
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi
[[ ! -e "$OUTPUT_BASE/$RUN_NAME/results.log" ]] || {
    echo 'Output already exists; choose a new OUTPUT_BASE to preserve prior results' >&2; exit 1;
}
exec bash "$REPO_ROOT/bash/train_interaction_interface_multimodal_bernett.sh"

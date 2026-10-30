#!/bin/bash
#SBATCH --job-name=multimodal_sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# Blackwell (rtx_pro_6000, sm_120) is unsupported by the conda PyTorch builds
#SBATCH --constraint="a100|h100|h200|l40s"
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --array=1-8%4
#SBATCH --output=/cluster/tufts/cowenlab/wlou01/D-SCRIPT/logs/%A_%a_multimodal_sweep.out
#SBATCH --error=/cluster/tufts/cowenlab/wlou01/D-SCRIPT/logs/%A_%a_multimodal_sweep.err
set -euo pipefail
export REPO_ROOT=${REPO_ROOT:-/cluster/tufts/cowenlab/wlou01/D-SCRIPT}
cd "$REPO_ROOT"
TASK_ID=${SLURM_ARRAY_TASK_ID:?Submit as an array or set SLURM_ARRAY_TASK_ID}
[[ "$TASK_ID" =~ ^[1-8]$ ]] || { echo 'Task ID must be 1-8' >&2; exit 1; }
INDEX=$((TASK_ID - 1))
# pd128 lr0.00025 (tasks 3-4) duplicates sweep2 tasks 9-10; submit with --array=1-2,5-8
DIMS=(128 64)
LRS=(0.0001 0.00025)
export POOLED_DIM=${DIMS[$((INDEX / 4))]}
export LR=${LRS[$(((INDEX / 2) % 2))]}
export SEED=$((22 + INDEX % 2))
export OUTPUT_BASE=${OUTPUT_BASE:-$REPO_ROOT/results/interface_multimodal_sweep}
export INTERFACE_TRANSFORMER_LAYERS=6
export INTERFACE_TRANSFORMER_MODE=negative_both_head
export RUN_NAME="multimodal_pd${POOLED_DIM}_layers6_lr${LR}_s${SEED}"
echo "Task $TASK_ID: POOLED_DIM=$POOLED_DIM LR=$LR SEED=$SEED"
echo "Output: $OUTPUT_BASE/$RUN_NAME"
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi
[[ ! -e "$OUTPUT_BASE/$RUN_NAME/results.log" ]] || {
    echo 'Output already exists; choose a new OUTPUT_BASE to preserve prior results' >&2; exit 1;
}
exec bash "$REPO_ROOT/bash/train_interaction_interface_multimodal_bernett.sh"

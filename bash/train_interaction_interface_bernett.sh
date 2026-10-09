#!/bin/bash
#SBATCH --job-name=bi_interface
#SBATCH -p singhlab-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --output=/hpc/home/wl324/D-SCRIPT/logs/%A_bernett_bidirect_interface.out
#SBATCH --error=/hpc/home/wl324/D-SCRIPT/logs/%A_bernett_bidirect_interface.err

set -euo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "${REPO_ROOT}"

CONDA_BASE=${CONDA_BASE:-/opt/apps/rhel9/Anaconda3-2024.02}
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-dscript}"

PY=${PY:-/hpc/home/wl324/projects/tt3d/data_archive/env/dscript/bin/python}
TRAIN=${TRAIN:-/hpc/home/wl324/projects/tt3d/data_archive/bernett_train.tsv}
TEST=${TEST:-/hpc/home/wl324/projects/tt3d/data_archive/bernett_validation.tsv}
EMBEDDING=${EMBEDDING:-/hpc/home/wl324/projects/tt3d/data_archive/esm2/bernett}
OUTPUT_BASE=${OUTPUT_BASE:-/hpc/home/wl324/projects/tt3d/data/results/bernett_interaction_interface}

DEVICE=${DEVICE:-0}
SEED=${SEED:-22}
LR=${LR:-0.00025}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0005}
DROPOUT=${DROPOUT:-0.5}
BATCH_SIZE=${BATCH_SIZE:-32}
EPOCHS=${EPOCHS:-10}
GRID_SIZE=${GRID_SIZE:-32}
CLASSIFIER_D_MODEL=${CLASSIFIER_D_MODEL:-32}
INTERFACE_D_MODEL=${INTERFACE_D_MODEL:-128}
NUM_INTERFACE_TOKENS=${NUM_INTERFACE_TOKENS:-8}
NUM_NEGATIVE_INTERFACE_TOKENS=${NUM_NEGATIVE_INTERFACE_TOKENS:-8}
INTERFACE_TRANSFORMER_MODE=${INTERFACE_TRANSFORMER_MODE:-negative_both_head}
INTERFACE_TRANSFORMER_LAYERS=${INTERFACE_TRANSFORMER_LAYERS:-6}
INTERFACE_TRANSFORMER_HEADS=${INTERFACE_TRANSFORMER_HEADS:-4}
INTERFACE_TRANSFORMER_DROPOUT=${INTERFACE_TRANSFORMER_DROPOUT:-0.1}
INTERFACE_LATENT_DIM=${INTERFACE_LATENT_DIM:-64}
INTERFACE_MAP_TOKEN_GRID=${INTERFACE_MAP_TOKEN_GRID:-4}
INTERFACE_DIVERSITY_LAMBDA=${INTERFACE_DIVERSITY_LAMBDA:-0.0}
INTERFACE_SEPARATION_LAMBDA=${INTERFACE_SEPARATION_LAMBDA:-0.0}
INTERFACE_LOGIT_LAMBDA=${INTERFACE_LOGIT_LAMBDA:-0.2}
INTERFACE_HARD_TOPK=${INTERFACE_HARD_TOPK:-2}
INTERFACE_ATTENTION_TEMPERATURE=${INTERFACE_ATTENTION_TEMPERATURE:-1.0}
MAP_NOISE_STD=${MAP_NOISE_STD:-0.05}
SYMMETRY_LAMBDA=${SYMMETRY_LAMBDA:-1.0}

# Do not let a broken GPU allocation silently turn this workload into CPU training.
"${PY}" - <<'PYEOF'
import sys
import torch

ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())
sys.exit(0 if ok else 1)
PYEOF

MODE_TAG=${INTERFACE_TRANSFORMER_MODE}
if [ "${MODE_TAG}" = "negative_both_head" ]; then
    MODE_TAG=neg_hybrid
elif [ "${MODE_TAG}" = "positive_both_head" ]; then
    MODE_TAG=pos_hybrid
fi
RUN_NAME=${RUN_NAME:-"bi_${MODE_TAG}_it${NUM_INTERFACE_TOKENS}_nit${NUM_NEGATIVE_INTERFACE_TOKENS}_hk${INTERFACE_HARD_TOPK}_t${INTERFACE_ATTENTION_TEMPERATURE}_lr${LR}_s${SEED}"}
OUTPUT_FOLDER=${OUTPUT_BASE}/${RUN_NAME}
mkdir -p "${OUTPUT_FOLDER}"

export WANDB_NAME=${RUN_NAME}
export WANDB_TAGS="bernett,train,bidirect,contact,interface_latent,transformer,traceable"
export WANDB_RUN_GROUP="interaction_interface"
export WANDB_JOB_TYPE="train"

"${PY}" -u -m dscript.commands.train_interaction_interface \
  --train "${TRAIN}" \
  --test "${TEST}" \
  --embedding "${EMBEDDING}" \
  --no-augment \
  --outfile "${OUTPUT_FOLDER}/results.log" \
  --save-prefix "${OUTPUT_FOLDER}/model" \
  --device "${DEVICE}" \
  --seed "${SEED}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --dropout-p "${DROPOUT}" \
  --batch-size "${BATCH_SIZE}" \
  --num-epochs "${EPOCHS}" \
  --input-dim 1280 \
  --projection-dim 100 \
  --hidden-dim 50 \
  --kernel-width 7 \
  --map-out-channels 8 \
  --grid-size "${GRID_SIZE}" \
  --classifier-d-model "${CLASSIFIER_D_MODEL}" \
  --contact-max-length 512 \
  --pool-width 9 \
  --symmetry-lambda "${SYMMETRY_LAMBDA}" \
  --interface-d-model "${INTERFACE_D_MODEL}" \
  --num-interface-tokens "${NUM_INTERFACE_TOKENS}" \
  --num-negative-interface-tokens "${NUM_NEGATIVE_INTERFACE_TOKENS}" \
  --interface-transformer-mode "${INTERFACE_TRANSFORMER_MODE}" \
  --interface-transformer-layers "${INTERFACE_TRANSFORMER_LAYERS}" \
  --interface-transformer-heads "${INTERFACE_TRANSFORMER_HEADS}" \
  --interface-transformer-dropout "${INTERFACE_TRANSFORMER_DROPOUT}" \
  --interface-latent-dim "${INTERFACE_LATENT_DIM}" \
  --interface-map-token-grid "${INTERFACE_MAP_TOKEN_GRID}" \
  --interface-diversity-lambda "${INTERFACE_DIVERSITY_LAMBDA}" \
  --interface-separation-lambda "${INTERFACE_SEPARATION_LAMBDA}" \
  --interface-logit-lambda "${INTERFACE_LOGIT_LAMBDA}" \
  --interface-hard-topk "${INTERFACE_HARD_TOPK}" \
  --interface-attention-temperature "${INTERFACE_ATTENTION_TEMPERATURE}" \
  --map-noise-std "${MAP_NOISE_STD}" \
  --interface-residue-position-encoding sinusoidal \
  --log_wandb \
  --wandb-entity bergerlab-mit \
  --wandb-project tt3d_backbone

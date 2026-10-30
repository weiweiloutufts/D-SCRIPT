#!/bin/bash
#SBATCH --job-name=test_interface_multimodal
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80G
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%j_test_interface_multimodal.out
#SBATCH --error=logs/%j_test_interface_multimodal.err
set -euo pipefail
REPO_ROOT=${REPO_ROOT:-/cluster/tufts/cowenlab/wlou01/D-SCRIPT}
cd "$REPO_ROOT"
PY=${PY:-/cluster/tufts/cowenlab/wlou01/condaenv/dscript/bin/python}
MODEL=${MODEL:-${REPO_ROOT}/results/interface_multimodal_sweep/multimodal_pd64_layers6_lr0.00025_s22/model_best_model.sav}
TEST=${TEST:-/cluster/tufts/cowenlab/tt3d+/data/gold_data/bernett_test.tsv}
EMBEDDINGS=${EMBEDDINGS:-/cluster/tufts/cowenlab/tt3d+/data/esm2/gold_combined}
POOLED_CACHE=${POOLED_CACHE:-$REPO_ROOT/embeddings/milasol_bernett}
OUTPUT_DIR=${OUTPUT_DIR:-$(dirname "$MODEL")/test_bernett}
OUTPUT_PREFIX=${OUTPUT_PREFIX:-$OUTPUT_DIR/bernett_test}
MAP_DIR=${MAP_DIR:-$OUTPUT_DIR/interface_maps_5_samples}
mkdir -p "$OUTPUT_DIR" "$MAP_DIR"
for required_file in "$MODEL" "$TEST" "$POOLED_CACHE/manifest.json"; do
    [[ -f "$required_file" ]] || { echo "Missing input: $required_file" >&2; exit 1; }
done
export PYTHONUNBUFFERED=1
"$PY" -u -m dscript.commands.evaluate_interaction_interface_multimodal \
    --model "$MODEL" --test "$TEST" --embedding "$EMBEDDINGS" \
    --pooled-cache "$POOLED_CACHE" --device "${DEVICE:-cuda:0}" \
    --output "$OUTPUT_PREFIX" --interface-map-dir "$MAP_DIR" \
    --interface-map-max-samples 5

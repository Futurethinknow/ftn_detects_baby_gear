#!/bin/bash
# Container entrypoint for the ftn_detects_baby_gear worker.
#
#   default                             → continuous worker against detections.baby_gear_work_queue
#   BABY_GEAR_POPULATE_QUEUE_ON_START=true → enqueue first # missing data
#   any arguments                       → passed straight to the ftn_detects_baby_gear CLI
set -euo pipefail

export WORKER_NAME="${WORKER_NAME:-od2-$(hostname)}"
export BABY_GEAR_WORKER_BATCH_SIZE="${BABY_GEAR_WORKER_BATCH_SIZE:-8}"
export BABY_GEAR_PIPELINE_VERSION="${BABY_GEAR_PIPELINE_VERSION:-qwen-baby-gear-v1}"
export BABY_GEAR_OUTPUT_DIR="${BABY_GEAR_OUTPUT_DIR:-/work/output}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-us-east-2}}"
export HF_HOME="${HF_HOME:-/opt/hf_cache}"
# Reduce CUDA allocator fragmentation; memory is shared with the host on unified-memory GPUs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export BABY_GEAR_SAM3_REPO="${BABY_GEAR_SAM3_REPO:-/opt/sam3}"
export BABY_GEAR_SAM3_CHECKPOINT="${BABY_GEAR_SAM3_CHECKPOINT:-/opt/models/sam3/sam3.pt}"
mkdir -p "$BABY_GEAR_OUTPUT_DIR" "$HF_HOME"

if [ "$#" -gt 0 ]; then
    exec ftn_detects_baby_gear "$@"
fi

echo "[entrypoint] ftn_detects_baby_gear worker"
echo "[entrypoint] WORKER_NAME=$WORKER_NAME"
echo "[entrypoint] BABY_GEAR_WORKER_BATCH_SIZE=$BABY_GEAR_WORKER_BATCH_SIZE"
echo "[entrypoint] BABY_GEAR_PIPELINE_VERSION=$BABY_GEAR_PIPELINE_VERSION"
echo "[entrypoint] BABY_GEAR_SAM3_CHECKPOINT=$BABY_GEAR_SAM3_CHECKPOINT"

if [ "${BABY_GEAR_POPULATE_QUEUE_ON_START:-false}" = "true" ]; then
    args=(--mode queue)
    [ -n "${QUEUE_LIMIT:-}" ]    && args+=(--limit "$QUEUE_LIMIT")
    echo "[entrypoint] Populating queue: ${args[*]}"
    ftn_detects_baby_gear "${args[@]}"
fi

exec ftn_detects_baby_gear --mode worker \
    --worker-name "$WORKER_NAME" \
    --batch-size "$BABY_GEAR_WORKER_BATCH_SIZE" \
    --continuous

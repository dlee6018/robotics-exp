#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

source "$SCRIPT_DIR/setup_config.sh"

DATASET_REPO_ID="${DATASET_REPO_ID:-lerobot/libero}"
LIBERO_TASK="${LIBERO_TASK:-libero_spatial}"
PRETRAINED_PATH="${PRETRAINED_PATH:-lerobot/smolvla_base}"
STEPS="${STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
EVAL_FREQ="${EVAL_FREQ:-5000}"
EVAL_EPISODES="${EVAL_EPISODES:-20}"
OUTPUT_DIR="${OUTPUT_DIR:-libero/outputs/train/libero_spatial_smolvla}"
JOB_NAME="${JOB_NAME:-libero_spatial_smolvla}"
POLICY_REPO_ID="${POLICY_REPO_ID:-local/libero_spatial_smolvla}"
TASK_IDS="${TASK_IDS:-}"

args=(
    uv run lerobot-train
    --dataset.repo_id="$DATASET_REPO_ID"
    --dataset.video_backend=pyav
    --dataset.use_imagenet_stats=false
    --policy.type=smolvla
    --policy.device=cuda
    --policy.use_amp=true
    --policy.repo_id="$POLICY_REPO_ID"
    --policy.push_to_hub=false
    --env.type=libero
    --env.task="$LIBERO_TASK"
    --output_dir="$OUTPUT_DIR"
    --job_name="$JOB_NAME"
    --steps="$STEPS"
    --batch_size="$BATCH_SIZE"
    --num_workers="$NUM_WORKERS"
    --save_freq="$SAVE_FREQ"
    --eval_freq="$EVAL_FREQ"
    --eval.n_episodes="$EVAL_EPISODES"
    --eval.batch_size=1
    --wandb.enable=false
)

if [[ -n "$PRETRAINED_PATH" ]]; then
    args+=(--policy.pretrained_path="$PRETRAINED_PATH")
fi

if [[ -n "$TASK_IDS" ]]; then
    args+=(--env.task_ids="$TASK_IDS")
fi

# Extra lerobot-train flags, e.g. EXTRA_ARGS="--policy.freeze_vision_encoder=false"
if [[ -n "${EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    args+=($EXTRA_ARGS)
fi

"${args[@]}"

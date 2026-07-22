#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

source "$SCRIPT_DIR/setup_config.sh"

POLICY_PATH="${POLICY_PATH:-}"
LIBERO_TASK="${LIBERO_TASK:-libero_spatial}"
EVAL_EPISODES="${EVAL_EPISODES:-20}"
OUTPUT_DIR="${OUTPUT_DIR:-libero/outputs/eval/libero_spatial}"
JOB_NAME="${JOB_NAME:-libero_eval}"
TASK_IDS="${TASK_IDS:-}"
# e.g. for lerobot/smolvla_libero (trained with camera1..3 feature names):
# RENAME_MAP='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
RENAME_MAP="${RENAME_MAP:-}"

if [[ -z "$POLICY_PATH" ]]; then
    echo "Set POLICY_PATH to a checkpoint directory or Hugging Face policy id." >&2
    exit 1
fi

args=(
    uv run lerobot-eval
    --policy.path="$POLICY_PATH"
    --policy.device=cuda
    --env.type=libero
    --env.task="$LIBERO_TASK"
    --eval.n_episodes="$EVAL_EPISODES"
    --eval.batch_size=1
    --output_dir="$OUTPUT_DIR"
    --job_name="$JOB_NAME"
)

if [[ -n "$TASK_IDS" ]]; then
    args+=(--env.task_ids="$TASK_IDS")
fi

if [[ -n "$RENAME_MAP" ]]; then
    args+=(--rename_map="$RENAME_MAP")
fi

echo "Saving eval outputs to: $OUTPUT_DIR"
echo "Videos will be in: $OUTPUT_DIR/videos"

"${args[@]}"

#!/usr/bin/env bash
# Evaluate an xsmolvla-format checkpoint with lerobot-eval.
#
# Uses --policy.type + --policy.pretrained_path (instead of --policy.path)
# because lerobot 0.5.1's --policy.path override handling conflicts with the
# --policy.discover_packages_path plugin flag.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

source "$SCRIPT_DIR/setup_config.sh"

POLICY_PATH="${POLICY_PATH:-}"
LIBERO_TASK="${LIBERO_TASK:-libero_spatial}"
EVAL_EPISODES="${EVAL_EPISODES:-20}"
OUTPUT_DIR="${OUTPUT_DIR:-libero/outputs/eval/libero_spatial_xsmolvla}"
JOB_NAME="${JOB_NAME:-libero_xsmolvla_eval}"
TASK_IDS="${TASK_IDS:-}"

if [[ -z "$POLICY_PATH" ]]; then
    echo "Set POLICY_PATH to an xsmolvla checkpoint directory (see scripts/convert_smolvla_checkpoint.py)." >&2
    exit 1
fi

args=(
    uv run lerobot-eval
    --policy.type=xsmolvla
    --policy.discover_packages_path=myvla
    --policy.pretrained_path="$POLICY_PATH"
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

echo "Saving eval outputs to: $OUTPUT_DIR"

"${args[@]}"

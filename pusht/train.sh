#!/usr/bin/env bash
set -euo pipefail

# Defaults target a 90%+ PushT success-rate attempt on the local Blackwell GPU.
STEPS="${STEPS:-200000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SAVE_FREQ="${SAVE_FREQ:-20000}"
EVAL_FREQ="${EVAL_FREQ:-20000}"
EVAL_EPISODES="${EVAL_EPISODES:-50}"
OUTPUT_DIR="${OUTPUT_DIR:-pusht/outputs/train/pusht_diffusion}"
JOB_NAME="${JOB_NAME:-pusht_diffusion}"
POLICY_REPO_ID="${POLICY_REPO_ID:-local/pusht_diffusion}"

uv run lerobot-train \
    --dataset.repo_id=lerobot/pusht \
    --dataset.video_backend=pyav \
    --policy.type=diffusion \
    --policy.device=cuda \
    --policy.repo_id="$POLICY_REPO_ID" \
    --policy.push_to_hub=false \
    --env.type=pusht \
    --output_dir="$OUTPUT_DIR" \
    --job_name="$JOB_NAME" \
    --steps="$STEPS" \
    --batch_size="$BATCH_SIZE" \
    --num_workers="$NUM_WORKERS" \
    --save_freq="$SAVE_FREQ" \
    --eval_freq="$EVAL_FREQ" \
    --eval.n_episodes="$EVAL_EPISODES" \
    --eval.batch_size=1 \
    --wandb.enable=false

# PushT — end-to-end

A minimal LeRobot loop: download the `lerobot/pusht` dataset, train a Diffusion
Policy, evaluate it in the `gym_pusht` sim, and roll it out to a video.

Run commands from the **repo root** unless noted.

## Setup

```bash
uv sync                 # installs lerobot + gym-pusht (pusht extra)
```

Verify the env loads (objc warnings about SDL2 are harmless on macOS):

```bash
uv run python -c "import gym_pusht, gymnasium as gym; \
    env = gym.make('gym_pusht/PushT-v0'); env.reset(seed=0); print('ok')"
```

## 1. Visualize the dataset

```bash
uv run lerobot-dataset-viz --repo-id lerobot/pusht --episode-index 0
```

Each frame: `observation.image` (96x96 top-down), `observation.state`
(pusher xy), `action` (next pusher xy target). ~200 episodes of human teleop.

## 2. Train a Diffusion Policy

CPU/MPS training is slow but works for a smoke test. Cap `--steps` low for a
first run; the published baseline uses 200k.

```bash
uv run lerobot-train \
    --dataset.repo_id=lerobot/pusht \
    --policy.type=diffusion \
    --env.type=pusht \
    --output_dir=pusht/outputs/train/pusht_diffusion \
    --job_name=pusht_diffusion \
    --steps=20000 \
    --batch_size=64 \
    --save_freq=5000 \
    --eval_freq=5000 \
    --eval.n_episodes=10 \
    --eval.batch_size=1
```

Checkpoints land in `pusht/outputs/train/pusht_diffusion/checkpoints/<step>/pretrained_model/`.
The `last/` symlink points at the most recent one.

## 3. Evaluate

```bash
uv run lerobot-eval \
    --policy.path=pusht/outputs/train/pusht_diffusion/checkpoints/last/pretrained_model \
    --env.type=pusht \
    --eval.n_episodes=50 \
    --eval.batch_size=1 \
    --output_dir=pusht/outputs/eval/pusht_diffusion
```

Reports success rate + saves rollout videos.

## 4. Custom rollout (`main.py`)

A tiny inference loop you can hack on:

```bash
uv run python pusht/main.py \
    --policy-path lerobot/diffusion_pusht \
    --episodes 3
```

Local checkpoint:

```bash
uv run python pusht/main.py \
    --policy-path pusht/outputs/train/pusht_diffusion/checkpoints/last/pretrained_model \
    --episodes 3
```

Writes `pusht/outputs/rollouts/rollout_*.mp4` by default.

## Concepts in 30 seconds

- **PushT**: 2D sim where a circular pusher shoves a T-block into a target.
- **lerobot/pusht**: ~200 human-teleop episodes on the Hub, used as training data.
- **Diffusion Policy**: predicts a chunk of future actions by iterative
  denoising — handles multimodal demos and produces smooth trajectories.
- **The training objective**: behavior cloning. Map `(image, state) → action`.
- **Other policies to try later**: `act`, `vqbet`, `tdmpc`, `smolvla`.

See also [`concepts.md`](concepts.md).

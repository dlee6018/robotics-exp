# LIBERO — VLA experiments

LIBERO is the next step after PushT: language-conditioned 3D manipulation with
multi-camera observations and 7-DoF Franka actions. Commands are run from the
repo root.

## Setup

```bash
uv sync
```

Verify the LIBERO package and LeRobot policies import:

```bash
source libero/setup_config.sh
uv run python -c "import libero; from lerobot.envs.libero import LiberoEnv; from lerobot.policies.pi0.configuration_pi0 import PI0Config; from lerobot.policies.pi05.configuration_pi05 import PI05Config; print('ok')"
```

The scripts source `libero/setup_config.sh` automatically. It creates an ignored
local LIBERO config at `libero/.libero/config.yaml` so `hf-libero` does not
prompt during non-interactive runs.

## 1. Visualize LIBERO

```bash
uv run lerobot-dataset-viz --repo-id lerobot/libero --episode-index 0
```

The default observation stream uses agent-view and wrist cameras plus robot
state. The action is a 7D end-effector/gripper command.

The training scripts pass `dataset.use_imagenet_stats=false` because the current
public `lerobot/libero` metadata does not include image stats entries.

## 2. Train the ACT baseline

```bash
./libero/train_act.sh
```

Useful smoke test:

```bash
STEPS=10 EVAL_FREQ=100000 SAVE_FREQ=100000 OUTPUT_DIR=/tmp/libero_act_smoke ./libero/train_act.sh
```

## 3. SmolVLA end to end

### 3.1 Smoke-test eval with the published LIBERO checkpoint (no training)

`lerobot/smolvla_libero` was trained with camera feature names `camera1..3`,
while the lerobot 0.5.1 LIBERO env emits `image`/`image2`, so a rename map is
required:

```bash
POLICY_PATH=lerobot/smolvla_libero TASK_IDS='[0]' EVAL_EPISODES=2 \
    RENAME_MAP='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
    ./libero/eval.sh
```

### 3.2 Fine-tune from smolvla_base

```bash
# smoke run first
STEPS=20 BATCH_SIZE=8 EVAL_FREQ=100000 SAVE_FREQ=100000 \
    OUTPUT_DIR=libero/outputs/train/smolvla_smoke ./libero/train_smolvla.sh

# full fine-tune (~6h on a 98GB Blackwell at batch 32; batch 64 OOMs with the
# vision encoder unfrozen)
PYTORCH_ALLOC_CONF=expandable_segments:True \
    STEPS=30000 BATCH_SIZE=32 NUM_WORKERS=8 SAVE_FREQ=5000 EVAL_FREQ=1000000 \
    EXTRA_ARGS="--policy.freeze_vision_encoder=false --policy.train_expert_only=false" \
    ./libero/train_smolvla.sh
```

In-loop eval (`EVAL_FREQ`) runs the whole suite per checkpoint and is very
slow; keep it disabled and evaluate separately with `eval.sh`.

### 3.3 Standalone rollout with videos

```bash
uv run python libero/rollout.py \
    --policy-path libero/outputs/train/libero_spatial_smolvla/checkpoints/last/pretrained_model \
    --suite libero_spatial --task-id 0 --episodes 3
```

Writes MP4s to `libero/outputs/rollouts/` and prints per-episode success.
Pass `--rename-map` as in 3.1 when using `lerobot/smolvla_libero`.

## 3b. From-scratch SmolVLA (`myvla` / xsmolvla)

`myvla/` is a from-scratch PyTorch reimplementation of SmolVLA (vision tower,
language model, action expert, flow matching) that loads lerobot checkpoints
via key remapping and is registered with lerobot as policy type `xsmolvla`.
`scripts/parity_check.py` verifies bit-exact fp32 parity against lerobot's
implementation, stage by stage through the whole network.

```bash
# numerical parity vs lerobot's SmolVLAPolicy (40 checks, bit-exact)
uv run python scripts/parity_check.py

# fast interface tests / full suite
uv run pytest tests/test_parity.py -m "not slow"
uv run pytest tests/test_parity.py

# convert any lerobot smolvla checkpoint into an xsmolvla checkpoint dir
uv run python scripts/convert_smolvla_checkpoint.py \
    --src lerobot/smolvla_libero --out libero/outputs/xsmolvla_libero

# evaluate / train / roll out the from-scratch policy
POLICY_PATH=libero/outputs/xsmolvla_libero TASK_IDS='[0]' EVAL_EPISODES=2 ./libero/eval_xsmolvla.sh
PRETRAINED_PATH=libero/outputs/xsmolvla_libero STEPS=10 BATCH_SIZE=4 ./libero/train_xsmolvla.sh
uv run python libero/rollout.py --policy-path libero/outputs/xsmolvla_libero \
    --suite libero_spatial --task-id 0 --episodes 2 \
    --rename-map '{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
```

`eval_xsmolvla.sh` uses `--policy.type` + `--policy.pretrained_path` because
lerobot 0.5.1's `--policy.path` argument filtering conflicts with the
`--policy.discover_packages_path` plugin flag.

## 4. Fine-tune Physical Intelligence models

```bash
./libero/train_pi0.sh
./libero/train_pi05.sh
```

Both scripts default to BF16 on CUDA. `train_pi05.sh` also enables gradient
checkpointing for the larger model.

If checkpoint ids move, set them explicitly:

```bash
PRETRAINED_PATH=lerobot/pi0_base ./libero/train_pi0.sh
PRETRAINED_PATH=lerobot/pi05_base ./libero/train_pi05.sh
```

## 5. Evaluate

```bash
POLICY_PATH=libero/outputs/train/libero_spatial_act/checkpoints/last/pretrained_model \
    ./libero/eval.sh
```

Evaluation videos and metrics are written under `libero/outputs/eval/`.

## Switching Suites

The scripts default to the public combined dataset `lerobot/libero` and evaluate
against `libero_spatial`. Override both when using a suite-specific dataset:

```bash
DATASET_REPO_ID=lerobot/libero LIBERO_TASK=libero_goal ./libero/train_act.sh
DATASET_REPO_ID=lerobot/libero LIBERO_TASK=libero_object ./libero/train_smolvla.sh
DATASET_REPO_ID=lerobot/libero LIBERO_TASK=libero_10 ./libero/train_pi05.sh
```

To restrict eval or training env rollouts to specific task ids, pass a draccus
list:

```bash
TASK_IDS='[0]' ./libero/train_act.sh
TASK_IDS='[0,1,2]' POLICY_PATH=... ./libero/eval.sh
```

"""Run ONE explicit inference step of SmolVLA/xsmolvla on LIBERO and dump
every input and output: raw camera frames, task string, robot state, the
full predicted action chunk, the single action actually sent to the env,
and the resulting next frame.

This intentionally bypasses the select_action queue (which normally hides
49 of every 50 model calls) by calling predict_action_chunk directly, so
you see one real forward pass end to end.

Example:
    uv run python scripts/explicit_inference.py \
        --policy-path libero/outputs/xsmolvla_libero \
        --rename-map '{"observation.images.image": "observation.images.camera1", \
                        "observation.images.image2": "observation.images.camera2"}'
"""

import argparse
import json
from pathlib import Path

import imageio
import numpy as np
import torch

try:
    import myvla  # noqa: F401  registers the xsmolvla policy type
except ImportError:
    pass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import add_envs_task, preprocess_observation
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.constants import ACTION


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-path", required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rename-map", default="{}")
    parser.add_argument(
        "--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "libero/outputs/explicit"
    )
    args = parser.parse_args()
    rename_map = json.loads(args.rename_map)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- build env + policy + processors, exactly like rollout.py ----
    cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    cfg.pretrained_path = args.policy_path
    cfg.device = args.device

    env_cfg = LiberoEnv(task=args.suite, task_ids=[args.task_id])
    envs = make_env(env_cfg, n_envs=1)
    env = envs[args.suite][args.task_id]

    policy = make_policy(cfg, env_cfg=env_cfg, rename_map=rename_map)
    policy.eval()

    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=args.policy_path,
        preprocessor_overrides={
            "device_processor": {"device": args.device},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)

    # ---- reset env, grab raw observation ----
    policy.reset()
    obs, _ = env.reset(seed=args.seed)

    def describe(prefix, v):
        if isinstance(v, np.ndarray):
            print(f"  {prefix}: shape={v.shape} dtype={v.dtype} range=[{v.min()}, {v.max()}]")
        elif isinstance(v, dict):
            for k2, v2 in v.items():
                describe(f"{prefix}.{k2}", v2)
        else:
            print(f"  {prefix}: {v}")

    print("=" * 70)
    print("RAW OBSERVATION FROM ENV (obs.keys(), shapes, dtypes)")
    print("=" * 70)
    for k, v in obs.items():
        describe(k, v)

    task_text = env.call("task_description")[0] if hasattr(env, "call") else None
    # LIBERO envs also expose the task string via env_cfg / info; fall back to env attr
    try:
        task_text = env.unwrapped.task_description
    except Exception:
        pass

    # Save the two raw camera frames as PNGs before any preprocessing.
    # LIBERO nests cameras under obs["pixels"] = {"image": ..., "image2": ...}.
    for cam_key, img in obs.get("pixels", {}).items():
        img = img[0] if img.ndim == 4 else img
        imageio.imwrite(args.out_dir / f"input_{cam_key}.png", img)
        print(f"saved raw camera frame '{cam_key}' -> {args.out_dir / f'input_{cam_key}.png'}")

    # ---- run the SAME preprocessing pipeline eval/rollout use ----
    observation = preprocess_observation(obs)
    observation = add_envs_task(env, observation)
    print("\nTASK STRING sent to the language tower:")
    print(f"  {observation.get('task')!r}")

    observation = env_pre(observation)
    observation = pre(observation)

    print("\n" + "=" * 70)
    print("PREPROCESSED POLICY INPUT (tensors fed into the network)")
    print("=" * 70)
    for k, v in observation.items():
        if torch.is_tensor(v):
            print(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype} device={v.device}")
        else:
            print(f"  {k}: {v}")

    # ---- explicit forward pass: full 50-step action CHUNK, not just one action ----
    with torch.inference_mode():
        torch.manual_seed(0)  # fix the flow-matching noise so runs are reproducible
        action_chunk = policy.predict_action_chunk(observation)  # [B, chunk_size, action_dim]

    print("\n" + "=" * 70)
    print(f"PREDICTED ACTION CHUNK: shape={tuple(action_chunk.shape)} (batch, chunk_size, action_dim)")
    print("=" * 70)
    print("First 5 of 50 actions in the chunk (still normalized model units):")
    print(action_chunk[0, :5])

    # ---- take just the first action of the chunk, the same one select_action would pop ----
    first_action = action_chunk[:, 0, :]
    first_action = post(first_action)
    env_action = env_post({ACTION: first_action})[ACTION]
    env_action_np = env_action.to("cpu").numpy()

    print("\nSINGLE ACTION ACTUALLY SENT TO THE ENV (unnormalized, env units):")
    print(f"  {env_action_np}")
    print("  (7 dims: dx, dy, dz, droll, dpitch, dyaw, gripper)")

    frame_before = env.call("render")[0]
    imageio.imwrite(args.out_dir / "frame_before.png", frame_before)

    obs2, reward, terminated, truncated, info = env.step(env_action_np)
    frame_after = env.call("render")[0]
    imageio.imwrite(args.out_dir / "frame_after.png", frame_after)

    print("\n" + "=" * 70)
    print("ENV STEP RESULT")
    print("=" * 70)
    print(f"  reward={reward}, terminated={terminated}, truncated={truncated}")
    print(f"  frame_before -> {args.out_dir / 'frame_before.png'}")
    print(f"  frame_after  -> {args.out_dir / 'frame_after.png'}")

    env.close()


if __name__ == "__main__":
    main()

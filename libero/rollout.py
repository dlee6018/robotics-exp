"""Roll out a trained LeRobot policy on a single LIBERO task and save videos.

Examples:
    # HuggingFace's LIBERO-finetuned SmolVLA
    uv run python libero/rollout.py --policy-path lerobot/smolvla_libero

    # your own local checkpoint
    uv run python libero/rollout.py \
        --policy-path libero/outputs/train/libero_spatial_smolvla/checkpoints/last/pretrained_model

Unlike pusht/main.py (which predates the processor pipeline and normalizes by
hand), this uses lerobot 0.5's processor pipelines end to end, the same way
lerobot-eval does: obs -> env_preprocessor -> preprocessor -> select_action
-> postprocessor -> env_postprocessor -> env.step.
"""

import argparse
import json
from pathlib import Path

import imageio
import numpy as np
import torch

try:  # allow rolling out the from-scratch xsmolvla reimplementation too
    import myvla  # noqa: F401  (registers the xsmolvla policy type)
except ImportError:
    pass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import add_envs_task, preprocess_observation
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.constants import ACTION


def run_episode(env, policy, env_pre, env_post, pre, post, seed):
    policy.reset()
    obs, _ = env.reset(seed=seed)
    frames = [env.call("render")[0]]
    max_steps = env.call("_max_episode_steps")[0]

    success = False
    step = 0
    done = False
    while not done and step < max_steps:
        observation = preprocess_observation(obs)
        observation = add_envs_task(env, observation)
        observation = env_pre(observation)
        observation = pre(observation)

        with torch.inference_mode():
            action = policy.select_action(observation)
        action = post(action)
        action = env_post({ACTION: action})[ACTION]
        action_np = action.to("cpu").numpy()

        obs, _reward, terminated, truncated, info = env.step(action_np)
        frames.append(env.call("render")[0])

        if "final_info" in info:
            success = bool(info["final_info"]["is_success"][0])
        done = bool(terminated[0] or truncated[0])
        step += 1

    return frames, step, success


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy-path",
        required=True,
        help="HF repo id (e.g. lerobot/smolvla_libero) or local checkpoint dir",
    )
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "rollouts",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--rename-map",
        default="{}",
        help='JSON map of env observation keys to policy feature keys, e.g. for '
        'lerobot/smolvla_libero: \'{"observation.images.image": "observation.images.camera1", '
        '"observation.images.image2": "observation.images.camera2"}\'',
    )
    args = parser.parse_args()
    rename_map = json.loads(args.rename_map)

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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    successes = 0
    for ep in range(args.episodes):
        frames, steps, success = run_episode(
            env, policy, env_pre, env_post, pre, post, seed=args.seed + ep
        )
        successes += int(success)
        out = args.out_dir / f"{args.suite}_task{args.task_id}_ep{ep:02d}.mp4"
        imageio.mimsave(out, np.stack(frames), fps=env_cfg.fps)
        print(f"ep {ep}: steps={steps} success={success} -> {out}")

    print(f"\nsuccess rate: {successes}/{args.episodes}")
    env.close()


if __name__ == "__main__":
    main()

"""Roll out a trained LeRobot policy in the PushT sim and save a video.

Examples:
    # use HuggingFace's pretrained Diffusion Policy on PushT
    uv run python pusht/main.py --policy-path lerobot/diffusion_pusht

    # use your own local checkpoint
    uv run python pusht/main.py --policy-path pusht/outputs/train/pusht_diffusion/checkpoints/last/pretrained_model

Note on the pretrained `lerobot/diffusion_pusht` checkpoint:
    It was trained with normalization layers baked into the model state_dict
    (`normalize_inputs.*`, `unnormalize_outputs.*`). lerobot 0.5+ moved those
    out of the model and into external processor JSONs that this old checkpoint
    doesn't have. So we load the stats from the safetensors ourselves and
    normalize/denormalize manually around `select_action`.
"""

import argparse
from pathlib import Path

import gym_pusht  # noqa: F401  (registers gym_pusht/PushT-v0)
import gymnasium as gym
import imageio
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

# Importing the policy module registers its config subclass with draccus.
import lerobot.policies.diffusion.configuration_diffusion  # noqa: F401

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import PushtEnv
from lerobot.policies.factory import make_policy


def load_legacy_norm_stats(policy_path: str, device: torch.device) -> dict[str, torch.Tensor]:
    """Read normalize_inputs/unnormalize_outputs buffers from the old checkpoint."""
    if Path(policy_path).is_dir():
        st_path = Path(policy_path) / "model.safetensors"
    else:
        st_path = hf_hub_download(policy_path, "model.safetensors")

    keys = {
        "img_mean":   "normalize_inputs.buffer_observation_image.mean",
        "img_std":    "normalize_inputs.buffer_observation_image.std",
        "state_min":  "normalize_inputs.buffer_observation_state.min",
        "state_max":  "normalize_inputs.buffer_observation_state.max",
        "action_min": "unnormalize_outputs.buffer_action.min",
        "action_max": "unnormalize_outputs.buffer_action.max",
    }
    stats: dict[str, torch.Tensor] = {}
    with safe_open(st_path, framework="pt") as f:
        avail = set(f.keys())
        for short, full in keys.items():
            if full not in avail:
                raise RuntimeError(f"missing legacy norm key: {full}")
            stats[short] = f.get_tensor(full).to(device)
    return stats


def run_episode(policy, env, device, stats, seed):
    obs, _ = env.reset(seed=seed)
    frames = [env.render()]
    total_reward = 0.0
    step = 0
    terminated = truncated = False

    while not (terminated or truncated):
        # raw observation -> normalized tensors
        img = (
            torch.from_numpy(obs["pixels"]).to(device)
            .permute(2, 0, 1).float().div(255.0)
        )
        img = (img - stats["img_mean"]) / stats["img_std"]

        state = torch.from_numpy(obs["agent_pos"]).float().to(device)
        # min-max -> [-1, 1]
        state = 2 * (state - stats["state_min"]) / (stats["state_max"] - stats["state_min"]) - 1

        batch = {
            "observation.image": img.unsqueeze(0),
            "observation.state": state.unsqueeze(0),
        }

        with torch.inference_mode():
            action = policy.select_action(batch)  # in [-1, 1]

        # unnormalize action from [-1, 1] back to env coordinates
        action = (action + 1) / 2 * (stats["action_max"] - stats["action_min"]) + stats["action_min"]
        action_np = action.squeeze(0).to("cpu").numpy()

        obs, reward, terminated, truncated, _ = env.step(action_np)
        frames.append(env.render())
        total_reward += float(reward)
        step += 1

    return frames, total_reward, step, bool(terminated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy-path",
        required=True,
        help="HF repo id (e.g. lerobot/diffusion_pusht) or local checkpoint dir",
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "rollouts",
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"device: {device}")
    
    # load policy config + weights + normalization stats

    cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    cfg.pretrained_path = args.policy_path
    policy = make_policy(cfg, env_cfg=PushtEnv()).to(device)
    policy.eval()

    stats = load_legacy_norm_stats(args.policy_path, device)

    # Create env for pusht
    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=300,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    successes = 0
    for ep in range(args.episodes):
        policy.reset()
        frames, reward, steps, terminated = run_episode(policy, env, device, stats, seed=ep)
        successes += int(terminated)
        out = args.out_dir / f"rollout_{ep:02d}.mp4"
        imageio.mimsave(out, np.stack(frames), fps=10)
        print(f"ep {ep}: steps={steps} reward={reward:.2f} success={terminated} -> {out}")

    print(f"\nsuccess rate: {successes}/{args.episodes}")


if __name__ == "__main__":
    main()

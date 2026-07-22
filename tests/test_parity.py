"""Tests for the from-scratch xsmolvla implementation.

Fast tests run on a shrunken config (2 VLM layers) with random weights and
check interface behavior. The full numerical parity suite against lerobot's
SmolVLAPolicy with real checkpoint weights lives in scripts/parity_check.py
and is wrapped here as a slow test:

    uv run pytest tests/test_parity.py -m "not slow"   # fast interface tests
    uv run pytest tests/test_parity.py                  # everything (~10 min, downloads checkpoints)
"""

import glob
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

from myvla.configuration_xsmolvla import XSmolVLAConfig
from myvla.modeling_xsmolvla import XSmolVLAPolicy

REPO_ROOT = Path(__file__).resolve().parents[1]


def tiny_config() -> XSmolVLAConfig:
    return XSmolVLAConfig(
        num_vlm_layers=2,
        num_expert_layers=2,
        chunk_size=5,
        n_action_steps=5,
        num_steps=2,
        input_features={
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,)),
        },
        output_features={
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(4,)),
        },
    )


def tiny_batch(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "observation.images.image": torch.rand((b, 3, 64, 64), generator=g),
        OBS_STATE: torch.randn((b, 4), generator=g),
        OBS_LANGUAGE_TOKENS: torch.randint(0, 49280, (b, 8), generator=g),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(b, 8, dtype=torch.bool),
        ACTION: torch.randn((b, 5, 4), generator=g),
    }


@pytest.fixture(scope="module")
def policy():
    torch.manual_seed(0)
    return XSmolVLAPolicy(tiny_config()).eval()


def test_select_action_queue(policy):
    """One model invocation fills the queue with n_action_steps actions."""
    policy.reset()
    batch = tiny_batch()
    calls = 0
    original = policy._get_action_chunk

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    policy._get_action_chunk = counting
    try:
        n = policy.config.n_action_steps
        actions = [policy.select_action(batch) for _ in range(n + 1)]
    finally:
        policy._get_action_chunk = original

    assert calls == 2  # once for the first n steps, once for step n+1
    assert all(a.shape == (2, 4) for a in actions)


def test_training_forward(policy):
    batch = tiny_batch()
    noise = torch.randn(2, 5, 32, generator=torch.Generator().manual_seed(1))
    time = torch.full((2,), 0.5)
    loss, loss_dict = policy.forward(batch, noise=noise, time=time)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert "loss" in loss_dict


def test_save_load_round_trip(policy, tmp_path):
    policy.reset()
    batch = tiny_batch()
    noise = torch.randn(2, 5, 32, generator=torch.Generator().manual_seed(2))
    before = policy.predict_action_chunk(batch, noise=noise)

    policy.save_pretrained(tmp_path)
    reloaded = XSmolVLAPolicy.from_pretrained(tmp_path, map_location="cpu").to("cpu")
    reloaded.eval()
    after = reloaded.predict_action_chunk(tiny_batch(), noise=noise)

    assert torch.allclose(before, after, atol=1e-6)


def test_remap_covers_real_checkpoint_keys():
    """Every key in a real lerobot smolvla checkpoint must remap (or be dropped)."""
    from safetensors import safe_open

    from myvla.weights import remap_key

    paths = glob.glob(
        str(Path.home() / ".cache/huggingface/hub/models--lerobot--smolvla_*/snapshots/*/model.safetensors")
    )
    if not paths:
        pytest.skip("no cached lerobot smolvla checkpoint")
    with safe_open(paths[0], framework="pt") as f:
        keys = list(f.keys())
    mapped = [remap_key(k) for k in keys]
    dropped = [k for k, m in zip(keys, mapped) if m is None]
    assert dropped == ["model.vlm_with_expert.vlm.lm_head.weight"]
    assert len(set(m for m in mapped if m)) == len(keys) - 1  # no collisions


@pytest.mark.slow
def test_full_numerical_parity():
    """Bit-level parity against lerobot's SmolVLAPolicy with real weights."""
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "parity_check.py")],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, f"parity_check failed:\n{result.stdout}\n{result.stderr}"

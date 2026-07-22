"""Load lerobot SmolVLA checkpoints into the from-scratch myvla modules.

The mapping is a pure key rename — no tensor is reshaped or transposed.
`lm_head.weight` is dropped (never used at inference; `embed_tokens` is not
tied to it in the smolvla forward path).
"""

import re
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

# (lerobot prefix, myvla prefix); order matters: first match wins.
_PREFIX_MAP = [
    ("model.vlm_with_expert.vlm.model.vision_model.encoder.layers.", "model.vision.blocks."),
    ("model.vlm_with_expert.vlm.model.vision_model.", "model.vision."),
    ("model.vlm_with_expert.vlm.model.connector.modality_projection.proj.", "model.connector.proj."),
    ("model.vlm_with_expert.vlm.model.text_model.layers.", "model.text.blocks."),
    ("model.vlm_with_expert.vlm.model.text_model.", "model.text."),
    ("model.vlm_with_expert.lm_expert.layers.", "model.expert.blocks."),
    ("model.vlm_with_expert.lm_expert.", "model.expert."),
]

_DROP = re.compile(r"^model\.vlm_with_expert\.vlm\.lm_head\.")

_HEAD_KEYS = re.compile(
    r"^model\.(state_proj|action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out)\."
)


def remap_key(key: str) -> str | None:
    """lerobot state-dict key -> myvla key, or None if the tensor is unused."""
    if _DROP.match(key):
        return None
    for src, dst in _PREFIX_MAP:
        if key.startswith(src):
            return dst + key[len(src):]
    if _HEAD_KEYS.match(key):
        return key
    raise KeyError(f"unrecognized lerobot smolvla key: {key}")


def load_lerobot_state_dict(path_or_repo: str) -> dict[str, torch.Tensor]:
    """Read a lerobot smolvla model.safetensors and return a remapped state dict."""
    p = Path(path_or_repo)
    if p.is_dir():
        st_path = p / "model.safetensors"
    else:
        st_path = hf_hub_download(path_or_repo, "model.safetensors")

    state_dict = {}
    with safe_open(st_path, framework="pt") as f:
        for key in f.keys():  # noqa: SIM118 (safe_open has no __contains__)
            new_key = remap_key(key)
            if new_key is not None:
                state_dict[new_key] = f.get_tensor(key)
    return state_dict


def load_from_lerobot_checkpoint(policy, path_or_repo: str):
    """Load a lerobot SmolVLA checkpoint (dir or hub repo id) into an XSmolVLAPolicy."""
    state_dict = load_lerobot_state_dict(path_or_repo)
    # assign=True adopts the checkpoint tensors (and their dtypes) directly,
    # so the loaded model matches the reference bit-for-bit.
    policy.load_state_dict(state_dict, strict=True, assign=True)
    return policy

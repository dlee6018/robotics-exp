"""Convert a lerobot SmolVLA checkpoint into a myvla xsmolvla checkpoint dir.

The output directory is a drop-in policy path for lerobot-eval / lerobot-train:
    uv run python scripts/convert_smolvla_checkpoint.py \
        --src libero/outputs/train/libero_spatial_smolvla/checkpoints/last/pretrained_model \
        --out libero/outputs/xsmolvla_libero_spatial

    uv run lerobot-eval --policy.path=libero/outputs/xsmolvla_libero_spatial \
        --policy.discover_packages_path=myvla --env.type=libero ...

It rewrites model.safetensors with myvla key names (dropping the unused
lm_head), saves config.json with type "xsmolvla", and copies the processor
pipeline files unchanged.
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

from lerobot.configs.policies import PreTrainedConfig

from myvla.modeling_xsmolvla import XSmolVLAPolicy
from myvla.weights import load_from_lerobot_checkpoint


def to_xconfig(cfg):
    import dataclasses

    from myvla.configuration_xsmolvla import XSmolVLAConfig

    kwargs = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg) if f.init}
    return XSmolVLAConfig(**kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="lerobot smolvla checkpoint dir or hub repo id")
    parser.add_argument("--out", required=True, help="output directory for the xsmolvla checkpoint")
    args = parser.parse_args()

    src = Path(args.src)
    if not src.is_dir():
        src = Path(snapshot_download(args.src))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = PreTrainedConfig.from_pretrained(src)
    if cfg.type == "xsmolvla":
        raise ValueError(f"{src} is already an xsmolvla checkpoint")

    policy = XSmolVLAPolicy(to_xconfig(cfg))
    load_from_lerobot_checkpoint(policy, str(src))
    policy.save_pretrained(out)

    for f in src.iterdir():
        if f.name.startswith(("policy_preprocessor", "policy_postprocessor")):
            shutil.copy2(f, out / f.name)

    print(f"Converted {args.src} -> {out}")
    print("Files:", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()

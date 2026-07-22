"""myvla: from-scratch reimplementation of SmolVLA, weight-compatible with lerobot.

Importing this package registers the "xsmolvla" policy type with lerobot, so
`lerobot-train`/`lerobot-eval` can use it via:
    --policy.type=xsmolvla --policy.discover_packages_path=myvla
"""

from myvla.configuration_xsmolvla import XSmolVLAConfig
from myvla.modeling_xsmolvla import XSmolVLAPolicy
from myvla.processor_xsmolvla import make_xsmolvla_pre_post_processors

__all__ = ["XSmolVLAConfig", "XSmolVLAPolicy", "make_xsmolvla_pre_post_processors"]

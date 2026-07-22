"""Config for the from-scratch SmolVLA reimplementation ("xsmolvla").

Inherits every field from lerobot's SmolVLAConfig so checkpoints, processors,
and CLI flags behave identically; only the registered type name differs.
"""

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


@PreTrainedConfig.register_subclass("xsmolvla")
@dataclass
class XSmolVLAConfig(SmolVLAConfig):
    pass

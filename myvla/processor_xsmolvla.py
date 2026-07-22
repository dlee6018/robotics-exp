"""Processor factory for xsmolvla.

Pre/post-processing (tokenization, normalization, device placement) is not
part of the from-scratch reimplementation goal, so this delegates to
lerobot's smolvla processor pipeline, which XSmolVLAConfig is compatible with.
"""

from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

from myvla.configuration_xsmolvla import XSmolVLAConfig


def make_xsmolvla_pre_post_processors(config: XSmolVLAConfig, dataset_stats=None):
    return make_smolvla_pre_post_processors(config=config, dataset_stats=dataset_stats)

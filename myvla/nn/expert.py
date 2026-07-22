"""Action expert: a narrower Llama stack that shares attention with the VLM.

Even-indexed layers do joint self-attention with the VLM prefix (their k/v
projections read the 720-dim expert stream). Odd-indexed layers cross-attend:
their k_proj/v_proj instead consume the VLM's cached 320-dim key/value states
(already RoPE-rotated), matching lerobot's SmolVLMWithExpertModel surgery.
"""

from torch import nn

from myvla.nn.common import RMSNorm
from myvla.nn.text import LlamaBlock


def expert_intermediate_size(hidden_dim: int, ffn_dim_multiplier: int = 4, multiple_of: int = 256) -> int:
    hidden_dim = int(2 * hidden_dim / 3)
    hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    return multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)


class ExpertModel(nn.Module):
    def __init__(
        self,
        hidden_size: int = 720,
        num_layers: int = 16,
        num_heads: int = 15,
        num_kv_heads: int = 5,
        head_dim: int = 64,
        rms_eps: float = 1e-5,
        self_attn_every_n_layers: int = 2,
    ):
        super().__init__()
        kv_width = num_kv_heads * head_dim  # 320
        intermediate = expert_intermediate_size(hidden_size)  # 2048 for width 720
        blocks = []
        for i in range(num_layers):
            is_self_attn = self_attn_every_n_layers > 0 and i % self_attn_every_n_layers == 0
            blocks.append(
                LlamaBlock(
                    hidden_size,
                    intermediate,
                    q_out=num_heads * head_dim,
                    kv_in=hidden_size if is_self_attn else kv_width,
                    kv_out=kv_width,
                    head_dim=head_dim,
                    rms_eps=rms_eps,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(hidden_size, eps=rms_eps)
        
        """
        no forward pass because it's layers never run in sequence on their own, layer i of the expert
        must execute with layer i of the VLM, sharing one attention operation.
        """

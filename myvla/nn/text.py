"""Llama-style decoder blocks shared by the VLM text model and the action expert.

The blocks only own parameters (projections, norms, MLP); the actual attention
is orchestrated across both models by `myvla/nn/joint.py`, which is why there
is no self-contained `forward` on the attention module.

Weight names match transformers' Llama layout leaf-for-leaf
(input_layernorm, self_attn.{q,k,v,o}_proj, post_attention_layernorm,
mlp.{gate,up,down}_proj, embed_tokens, norm).
"""

from torch import nn

from myvla.nn.common import RMSNorm, SwiGLUMLP


class LlamaAttentionParams(nn.Module):
    """Projection parameters for one (possibly asymmetric) GQA attention layer."""

    def __init__(self, hidden_size: int, q_out: int, kv_in: int, kv_out: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, q_out, bias=False)
        self.k_proj = nn.Linear(kv_in, kv_out, bias=False)
        self.v_proj = nn.Linear(kv_in, kv_out, bias=False)
        self.o_proj = nn.Linear(q_out, hidden_size, bias=False)


class LlamaBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        q_out: int,
        kv_in: int,
        kv_out: int,
        head_dim: int,
        rms_eps: float,
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_eps)
        self.self_attn = LlamaAttentionParams(hidden_size, q_out, kv_in, kv_out, head_dim)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_eps)
        self.mlp = SwiGLUMLP(hidden_size, intermediate_size)


class TextModel(nn.Module):
    """First-16-layers truncation of the SmolVLM2-500M language model."""

    def __init__(
        self,
        hidden_size: int = 960,
        num_layers: int = 16,
        num_heads: int = 15,
        num_kv_heads: int = 5,
        head_dim: int = 64,
        intermediate_size: int = 2560,
        vocab_size: int = 49280,
        rms_eps: float = 1e-5,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.blocks = nn.ModuleList(
            LlamaBlock(
                hidden_size,
                intermediate_size,
                q_out=num_heads * head_dim,
                kv_in=hidden_size,
                kv_out=num_kv_heads * head_dim,
                head_dim=head_dim,
                rms_eps=rms_eps,
            )
            for _ in range(num_layers)
        )
        self.norm = RMSNorm(hidden_size, eps=rms_eps)

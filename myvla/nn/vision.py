"""SigLIP-style vision tower + pixel-shuffle connector (SmolVLM2-500M geometry).

Weight names mirror the transformers SmolVLM layout leaf-for-leaf so the
checkpoint mapping in `myvla/weights.py` is a pure prefix rename:
  vision_model.encoder.layers.{i}.self_attn.{q,k,v,out}_proj -> blocks.{i}.self_attn...
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


class VisionEmbeddings(nn.Module):
    """Patch conv + learned position embeddings.

    Inputs are always resize_with_pad'ed to a square image_size x image_size,
    so position ids reduce to arange(num_patches) (the variable-resolution
    bucketing in transformers is an identity map in that case).
    """

    def __init__(self, hidden_size: int, image_size: int, patch_size: int, num_channels: int = 3):
        super().__init__()
        self.patch_size = patch_size
        self.image_size = image_size
        self.patch_embedding = nn.Conv2d(
            in_channels=num_channels,
            out_channels=hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
            padding="valid",
        )
        self.num_patches = (image_size // patch_size) ** 2
        self.position_embedding = nn.Embedding(self.num_patches, hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b, _, h, w = pixel_values.shape
        if h != self.image_size or w != self.image_size:
            raise ValueError(f"expected {self.image_size}x{self.image_size} input, got {h}x{w}")
        patch_embeds = self.patch_embedding(pixel_values)
        embeddings = patch_embeds.flatten(2).transpose(1, 2)  # (B, N, D)
        position_ids = torch.arange(self.num_patches, device=pixel_values.device)
        return embeddings + self.position_embedding(position_ids)


class VisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q = self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)  # full bidirectional, no mask
        out = out.transpose(1, 2).reshape(b, n, d)
        return self.out_proj(out)


class VisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class VisionBlock(nn.Module):
    """Pre-LN transformer encoder block."""

    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, eps: float):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=eps)
        self.self_attn = VisionAttention(hidden_size, num_heads)
        self.layer_norm2 = nn.LayerNorm(hidden_size, eps=eps)
        self.mlp = VisionMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        x = x + self.mlp(self.layer_norm2(x))
        return x


class VisionTower(nn.Module):
    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        intermediate_size: int = 3072,
        image_size: int = 512,
        patch_size: int = 16,
        layer_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.embeddings = VisionEmbeddings(hidden_size, image_size, patch_size)
        self.blocks = nn.ModuleList(
            VisionBlock(hidden_size, num_heads, intermediate_size, layer_norm_eps)
            for _ in range(num_layers)
        )
        self.post_layernorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    @property
    def dtype(self) -> torch.dtype:
        return self.post_layernorm.weight.dtype

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(pixel_values)
        for block in self.blocks:
            x = block(x)
        return self.post_layernorm(x)


class PixelShuffleConnector(nn.Module):
    """Pixel shuffle (space-to-depth) + linear projection into the LM width."""

    def __init__(self, vision_hidden: int = 768, scale_factor: int = 4, lm_hidden: int = 960):
        super().__init__()
        self.scale_factor = scale_factor
        self.proj = nn.Linear(vision_hidden * scale_factor**2, lm_hidden, bias=False)

    def pixel_shuffle(self, x: torch.Tensor) -> torch.Tensor:
        s = self.scale_factor
        bsz, seq, embed_dim = x.size()
        height = width = int(seq**0.5)
        x = x.view(bsz, height, width, embed_dim)
        x = x.view(bsz, height, width // s, embed_dim * s)
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(bsz, width // s, height // s, embed_dim * s**2)
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(bsz, seq // s**2, embed_dim * s**2)
        return x

    def forward(self, image_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pixel_shuffle(image_hidden_states))

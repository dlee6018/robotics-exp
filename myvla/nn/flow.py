"""Flow-matching VLA model: vision tower + text model + action expert + heads.

From-scratch port of lerobot's `VLAFlowMatching` (minus RTC and torch.compile).
Submodule names define the checkpoint key layout used by `myvla/weights.py`:
vision, connector, text, expert, state_proj, action_in_proj, action_out_proj,
action_time_mlp_in, action_time_mlp_out.
"""

import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from myvla.nn.common import (
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    pad_tensor,
)
from myvla.nn.expert import ExpertModel
from myvla.nn.joint import joint_forward
from myvla.nn.text import TextModel
from myvla.nn.vision import PixelShuffleConnector, VisionTower

VLM_HIDDEN = 960


class FlowMatchingVLA(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        if config.add_image_special_tokens:
            raise NotImplementedError("add_image_special_tokens is not supported in myvla")
        if "cross" not in config.attention_mode:
            raise NotImplementedError("only attention_mode='cross_attn' is supported in myvla")

        expert_hidden = int(VLM_HIDDEN * config.expert_width_multiplier)

        self.vision = VisionTower()
        self.connector = PixelShuffleConnector(lm_hidden=VLM_HIDDEN)
        self.text = TextModel(num_layers=config.num_vlm_layers)
        num_expert_layers = (
            config.num_expert_layers if config.num_expert_layers > 0 else config.num_vlm_layers
        )
        self.expert = ExpertModel(
            hidden_size=expert_hidden,
            num_layers=num_expert_layers,
            self_attn_every_n_layers=config.self_attn_every_n_layers,
        )

        self.state_proj = nn.Linear(config.max_state_dim, VLM_HIDDEN)
        self.action_in_proj = nn.Linear(config.max_action_dim, expert_hidden)
        self.action_out_proj = nn.Linear(expert_hidden, config.max_action_dim)
        self.action_time_mlp_in = nn.Linear(expert_hidden * 2, expert_hidden)
        self.action_time_mlp_out = nn.Linear(expert_hidden, expert_hidden)

        self.expert_hidden_size = expert_hidden
        self.prefix_length = config.prefix_length

        self._apply_reference_dtypes()
        self.set_requires_grad()

    def _apply_reference_dtypes(self):
        """Match lerobot's runtime dtypes: VLM side and expert in bf16, except
        the expert's cross-attn k/v projections and all flow heads in fp32
        (this is also exactly how the published checkpoints are stored)."""
        self.vision.to(torch.bfloat16)
        self.connector.to(torch.bfloat16)
        self.text.to(torch.bfloat16)
        self.expert.to(torch.bfloat16)
        n = self.config.self_attn_every_n_layers
        for i, block in enumerate(self.expert.blocks):
            if n > 0 and i % n == 0:
                continue  # self-attn layer: keep bf16
            block.self_attn.k_proj.to(torch.float32)
            block.self_attn.v_proj.to(torch.float32)

    def set_requires_grad(self):
        for params in self.state_proj.parameters():
            params.requires_grad = self.config.train_state_proj
        if self.config.freeze_vision_encoder:
            self.vision.eval()
            for params in self.vision.parameters():
                params.requires_grad = False
        if self.config.train_expert_only:
            for module in (self.vision, self.connector, self.text):
                module.eval()
                for params in module.parameters():
                    params.requires_grad = False
        else:
            # Freeze the last VLM layer(s) and final norm (unused by the
            # expert's outputs), mirroring the reference implementation.
            num_vlm = len(self.text.blocks)
            num_expert = len(self.expert.blocks)
            last_layers = [num_vlm - 1]
            if num_vlm != num_expert and num_expert > 0 and num_vlm % num_expert == 0:
                last_layers.append(num_vlm - 2)
            for i in last_layers:
                for params in self.text.blocks[i].parameters():
                    params.requires_grad = False
            for params in self.text.norm.parameters():
                params.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.freeze_vision_encoder:
            self.vision.eval()
        if self.config.train_expert_only:
            self.vision.eval()
            self.connector.eval()
            self.text.eval()
        return self

    def embed_image(self, image: torch.Tensor) -> torch.Tensor:
        hidden = self.vision(image.to(dtype=self.vision.dtype))
        return self.connector(hidden)

    def embed_language_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.text.embed_tokens(tokens)

    def sample_noise(self, shape, device):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, bsize, device):
        beta_dist = torch.distributions.Beta(concentration1=1.5, concentration0=1.0)
        time_beta = beta_dist.sample((bsize,)).to(device=device, dtype=torch.float32)
        return time_beta * 0.999 + 0.001

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state):
        embs = []
        pad_masks = []
        att_masks = []
        for img, img_mask in zip(images, img_masks, strict=False):
            img_emb = self.embed_image(img)
            img_emb = img_emb * torch.tensor(
                img_emb.shape[-1] ** 0.5, dtype=img_emb.dtype, device=img_emb.device
            )

            bsize, num_img_embs = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        lang_emb = self.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        state_emb = self.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        embs.append(state_emb)
        bsize, states_seq_len = state_emb.shape[:2]
        pad_masks.append(
            torch.ones(bsize, states_seq_len, dtype=torch.bool, device=state_emb.device)
        )
        # State starts a new attention block: images/language can't attend to it.
        att_masks += [1] * states_seq_len

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :]

        if pad_masks.shape[1] < self.prefix_length:
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)

        att_masks = att_masks.expand(bsize, -1)
        return embs, pad_masks, att_masks

    def embed_suffix(self, noisy_actions, timestep):
        action_emb = self.action_in_proj(noisy_actions)
        device = action_emb.device
        bsize = action_emb.shape[0]

        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=device,
        )
        time_emb = time_emb.type(dtype=action_emb.dtype)
        time_emb = time_emb[:, None, :].expand_as(action_emb)

        action_time_emb = torch.cat([action_emb, time_emb], dim=2)
        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        embs = action_time_emb
        pad_masks = torch.ones(bsize, embs.shape[1], dtype=torch.bool, device=device)
        # Each action token starts its own attention block (causal amongst actions).
        att_masks = torch.tensor(
            [1] * self.config.chunk_size, dtype=embs.dtype, device=embs.device
        )
        att_masks = att_masks[None, :].expand(bsize, -1)
        return embs, pad_masks, att_masks

    def _joint(self, **kwargs):
        return joint_forward(
            self.text,
            self.expert,
            self_attn_every_n_layers=self.config.self_attn_every_n_layers,
            attention_mode=self.config.attention_mode,
            **kwargs,
        )

    def forward(
        self, images, img_masks, lang_tokens, lang_masks, state, actions, noise=None, time=None
    ) -> torch.Tensor:
        """Training loss per (batch, chunk, motor): MSE between u_t and v_t."""
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, time)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        (_, suffix_out), _ = self._joint(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return F.mse_loss(u_t, v_t, reduction="none")

    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None):
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        _, past_key_values = self._joint(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
            fill_kv_cache=True,
        )

        num_steps = self.config.num_steps
        dt = -1.0 / num_steps

        x_t = noise
        for step in range(num_steps):
            time = 1.0 + step * dt
            time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)
            v_t = self.denoise_step(prefix_pad_masks, past_key_values, x_t, time_tensor)
            x_t = x_t + dt * v_t
        return x_t

    def denoise_step(self, prefix_pad_masks, past_key_values, x_t, timestep):
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = self._joint(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache,
            fill_kv_cache=False,
        )
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)

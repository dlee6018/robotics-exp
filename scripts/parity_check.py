"""Numerical parity between lerobot's SmolVLAPolicy and myvla's XSmolVLAPolicy.

Loads the same checkpoint into both implementations, casts both to fp32, and
compares stage by stage on a fixed synthetic batch:

  1. vision tower output
  2. image embedding (vision + connector)
  3. prefix embeddings / pad / att masks
  4. prefix joint pass final hidden + per-layer KV cache
  5. one denoise step v_t
  6. end-to-end predict_action_chunk (10 Euler steps, fixed noise)
  7. training loss (fixed noise + time)

Usage:
    uv run python scripts/parity_check.py [--checkpoint lerobot/smolvla_libero] [--device cpu]
"""

import argparse

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

from myvla.configuration_xsmolvla import XSmolVLAConfig
from myvla.modeling_xsmolvla import XSmolVLAPolicy
from myvla.weights import load_from_lerobot_checkpoint

RESULTS = []


def check(name, a, b, atol, rtol=0.0):
    a = a.detach().to(torch.float64)
    b = b.detach().to(torch.float64)
    max_abs = (a - b).abs().max().item()
    ok = torch.allclose(a, b, atol=atol, rtol=rtol)
    RESULTS.append((name, ok, max_abs, atol))
    print(f"{'PASS' if ok else 'FAIL'}  {name:45s} max_abs_diff={max_abs:.3e} (atol={atol:g})")
    return ok


def to_xconfig(cfg) -> XSmolVLAConfig:
    import dataclasses

    kwargs = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg) if f.init}
    return XSmolVLAConfig(**kwargs)


def build_batch(cfg, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    b = 2
    batch = {}
    for key, feat in cfg.input_features.items():
        if key.startswith("observation.images."):
            batch[key] = torch.rand((b, *feat.shape), generator=g)
        elif key == OBS_STATE:
            batch[key] = torch.randn((b, *feat.shape), generator=g)
    batch[OBS_LANGUAGE_TOKENS] = torch.randint(0, 49280, (b, 48), generator=g)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.ones(b, 48, dtype=torch.bool)
    action_dim = cfg.output_features[ACTION].shape[0]
    batch[ACTION] = torch.randn((b, cfg.chunk_size, action_dim), generator=g)
    return {k: v.to(device) for k, v in batch.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="lerobot/smolvla_libero")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    print(f"Loading reference SmolVLAPolicy from {args.checkpoint} ...")
    ref = SmolVLAPolicy.from_pretrained(args.checkpoint)
    ref.eval().to(device)

    print("Building XSmolVLAPolicy and loading remapped weights ...")
    cfg = PreTrainedConfig.from_pretrained(args.checkpoint)
    xcfg = to_xconfig(cfg)
    mine = XSmolVLAPolicy(xcfg)
    load_from_lerobot_checkpoint(mine, args.checkpoint)
    mine.eval().to(device)

    # Primary gate: pure fp32 on both sides.
    ref = ref.float()
    mine = mine.float()

    batch = build_batch(cfg, device)
    b = batch[OBS_STATE].shape[0]

    with torch.no_grad():
        # 1. vision tower
        images, img_masks = ref.prepare_images(dict(batch))
        pixel = images[0]
        ref_vis = (
            ref.model.vlm_with_expert.get_vlm_model()
            .vision_model(pixel_values=pixel.to(ref.model.vlm_with_expert.get_vlm_model().vision_model.dtype))
            .last_hidden_state
        )
        my_vis = mine.model.vision(pixel.to(mine.model.vision.dtype))
        check("vision tower last_hidden_state", ref_vis, my_vis, atol=1e-5)

        # 2. image embedding (vision + connector)
        ref_img = ref.model.vlm_with_expert.embed_image(pixel)
        my_img = mine.model.embed_image(pixel)
        check("embed_image (vision+connector)", ref_img, my_img, atol=1e-5)

        # 3. prefix embeddings
        state_r = ref.prepare_state(dict(batch))
        state_m = mine.prepare_state(dict(batch))
        check("prepared state", state_r, state_m, atol=0)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        ref_pe, ref_pm, ref_am = ref.model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state_r
        )
        my_images, my_img_masks = mine.prepare_images(dict(batch))
        my_pe, my_pm, my_am = mine.model.embed_prefix(
            my_images, my_img_masks, lang_tokens, lang_masks, state=state_m
        )
        check("prefix embeddings", ref_pe, my_pe, atol=1e-5)
        assert torch.equal(ref_pm, my_pm), "prefix pad masks differ"
        assert torch.equal(ref_am.bool(), my_am.bool()), "prefix att masks differ"

        # 4. prefix joint pass + KV cache
        from myvla.nn.common import make_att_2d_masks

        att2d = make_att_2d_masks(ref_pm, ref_am)
        pos_ids = torch.cumsum(ref_pm, dim=1) - 1
        (ref_out, _), ref_kv = ref.model.vlm_with_expert.forward(
            attention_mask=att2d, position_ids=pos_ids, past_key_values=None,
            inputs_embeds=[ref_pe, None], use_cache=True, fill_kv_cache=True,
        )
        (my_out, _), my_kv = mine.model._joint(
            attention_mask=att2d, position_ids=pos_ids, past_key_values=None,
            inputs_embeds=[my_pe, None], use_cache=True, fill_kv_cache=True,
        )
        check("prefix pass final hidden", ref_out, my_out, atol=1e-4)
        for i in sorted(ref_kv):
            check(f"kv cache layer {i:2d} keys", ref_kv[i]["key_states"], my_kv[i]["key_states"], atol=1e-4)
            check(f"kv cache layer {i:2d} values", ref_kv[i]["value_states"], my_kv[i]["value_states"], atol=1e-4)

        # 5. one denoise step
        noise = torch.randn(b, cfg.chunk_size, cfg.max_action_dim, generator=torch.Generator().manual_seed(1)).to(device)
        t = torch.full((b,), 0.7, device=device)
        ref_vt = ref.model.denoise_step(ref_pm, ref_kv, noise, t)
        my_vt = mine.model.denoise_step(my_pm, my_kv, noise, t)
        check("denoise step v_t", ref_vt, my_vt, atol=1e-4)

        # 6. end-to-end action chunk
        ref_actions = ref.predict_action_chunk(dict(batch), noise=noise)
        my_actions = mine.predict_action_chunk(dict(batch), noise=noise)
        check("predict_action_chunk", ref_actions, my_actions, atol=1e-3, rtol=1e-4)

        # 7. training loss
        time = torch.full((b,), 0.42, device=device)
        ref_loss, _ = ref.forward(dict(batch), noise=noise, time=time)
        my_loss, _ = mine.forward(dict(batch), noise=noise, time=time)
        check("training loss", ref_loss, my_loss, atol=1e-4, rtol=1e-4)

    n_fail = sum(1 for _, ok, _, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

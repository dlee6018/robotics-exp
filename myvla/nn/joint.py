"""Joint VLM + action-expert forward pass.

Port of lerobot's `SmolVLMWithExpertModel.forward` and its two layer kinds:

- prefix pass (`fill_kv_cache=True`): every layer runs self-attention over the
  prefix and caches its post-RoPE keys and raw values.
- even layers (self-attn): both streams project q/k/v, tokens are concatenated
  and attend jointly (suffix keys are appended to the cached prefix keys when
  denoising).
- odd layers (cross-attn): the expert's q attends over the VLM's cached
  keys/values re-projected through the expert's 320->320 k/v linears; expert
  positions are re-zeroed so RoPE restarts at 0.

`inputs_embeds` is a 2-list [prefix_embs | None, suffix_embs | None].
"""

import torch

from myvla.nn.common import apply_rope, eager_attention

NUM_ATT_HEADS = 15
NUM_KV_HEADS = 5
HEAD_DIM = 64


def _project_qkv(layer, hidden_states):
    hidden_states = layer.input_layernorm(hidden_states)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
    hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
    query = layer.self_attn.q_proj(hidden_states).view(hidden_shape)
    key = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
    value = layer.self_attn.v_proj(hidden_states).view(hidden_shape)
    return query, key, value


def forward_attn_layer(
    model_layers,
    inputs_embeds,
    layer_idx,
    position_ids,
    attention_mask,
    batch_size,
    use_cache,
    fill_kv_cache,
    past_key_values,
):
    query_states = []
    key_states = []
    value_states = []
    for i, hidden_states in enumerate(inputs_embeds):
        layer = model_layers[i][layer_idx]
        if hidden_states is None or layer is None:
            continue
        q, k, v = _project_qkv(layer, hidden_states)
        query_states.append(q)
        key_states.append(k)
        value_states.append(v)

    query_states = torch.cat(query_states, dim=1)
    key_states = torch.cat(key_states, dim=1)
    value_states = torch.cat(value_states, dim=1)

    seq_len = query_states.shape[1]
    if seq_len < position_ids.shape[1]:
        _position_ids = position_ids[:, :seq_len]
        _attention_mask = attention_mask[:, :seq_len, :seq_len]
    else:
        _position_ids = position_ids
        _attention_mask = attention_mask

    query_states = apply_rope(query_states, _position_ids)
    key_states = apply_rope(key_states, _position_ids)

    if use_cache and past_key_values is None:
        past_key_values = {}

    if use_cache:
        if fill_kv_cache:
            past_key_values[layer_idx] = {
                "key_states": key_states,
                "value_states": value_states,
            }
        else:
            key_states = torch.cat([past_key_values[layer_idx]["key_states"], key_states], dim=1)
            value_states = torch.cat([past_key_values[layer_idx]["value_states"], value_states], dim=1)

    att_output = eager_attention(
        _attention_mask, batch_size, HEAD_DIM, query_states, key_states, value_states,
        NUM_ATT_HEADS, NUM_KV_HEADS,
    )
    return [att_output], past_key_values


def forward_cross_attn_layer(
    model_layers,
    inputs_embeds,
    layer_idx,
    position_ids,
    attention_mask,
    batch_size,
    use_cache,
    fill_kv_cache,
    past_key_values,
):
    att_outputs = []
    assert len(inputs_embeds) == 2 or (use_cache and past_key_values is not None and not fill_kv_cache)

    if len(inputs_embeds) == 2 and not past_key_values:
        # Prefix self-attention computed inline (training path, no cache).
        seq_len = inputs_embeds[0].shape[1]
        position_id, expert_position_id = position_ids[:, :seq_len], position_ids[:, seq_len:]
        prefix_attention_mask = attention_mask[:, :seq_len, :seq_len]

        layer = model_layers[0][layer_idx]
        query_state, key_state, value_states = _project_qkv(layer, inputs_embeds[0])

        query_states = apply_rope(query_state, position_id)
        key_states = apply_rope(key_state, position_id)

        att_output = eager_attention(
            prefix_attention_mask, batch_size, HEAD_DIM, query_states, key_states, value_states,
            NUM_ATT_HEADS, NUM_KV_HEADS,
        )
        att_outputs.append(att_output)
    else:
        expert_position_id = position_ids

    if use_cache and past_key_values is None:
        past_key_values = {}

    if use_cache:
        if fill_kv_cache:
            past_key_values[layer_idx] = {
                "key_states": key_states,
                "value_states": value_states,
            }
        else:
            key_states = past_key_values[layer_idx]["key_states"]
            value_states = past_key_values[layer_idx]["value_states"]

    expert_layer = model_layers[1][layer_idx]
    if expert_layer is not None:
        expert_hidden_states = expert_layer.input_layernorm(inputs_embeds[1])
        expert_input_shape = expert_hidden_states.shape[:-1]
        expert_hidden_shape = (*expert_input_shape, -1, expert_layer.self_attn.head_dim)

        expert_hidden_states = expert_hidden_states.to(dtype=expert_layer.self_attn.q_proj.weight.dtype)
        expert_query_state = expert_layer.self_attn.q_proj(expert_hidden_states).view(expert_hidden_shape)

        # The expert re-projects the VLM's post-RoPE keys and raw values.
        _key_states = key_states.to(dtype=expert_layer.self_attn.k_proj.weight.dtype).view(
            *key_states.shape[:2], -1
        )
        expert_key_states = expert_layer.self_attn.k_proj(_key_states).view(
            *_key_states.shape[:-1], -1, expert_layer.self_attn.head_dim
        )

        _value_states = value_states.to(dtype=expert_layer.self_attn.v_proj.weight.dtype).view(
            *value_states.shape[:2], -1
        )
        expert_value_states = expert_layer.self_attn.v_proj(_value_states).view(
            *_value_states.shape[:-1], -1, expert_layer.self_attn.head_dim
        )

        expert_position_id = (
            expert_position_id - torch.min(expert_position_id, dim=1, keepdim=True).values
        )
        expert_attention_mask = attention_mask[
            :, -inputs_embeds[1].shape[1] :, : expert_key_states.shape[1] :
        ]

        expert_query_states = apply_rope(expert_query_state, expert_position_id)

        att_output = eager_attention(
            expert_attention_mask, batch_size, HEAD_DIM,
            expert_query_states, expert_key_states, expert_value_states,
            NUM_ATT_HEADS, NUM_KV_HEADS,
        )
        att_outputs.append(att_output)
    else:
        att_outputs.append(None)

    return att_outputs, past_key_values


def get_model_layers(text, expert):
    num_vlm_layers = len(text.blocks)
    num_expert_layers = len(expert.blocks)
    vlm_layers = []
    expert_layers = []
    multiple_of = num_vlm_layers // num_expert_layers
    for i in range(num_vlm_layers):
        if multiple_of > 0 and i > 0 and i % multiple_of != 0:
            expert_layer = None
        else:
            expert_layer_index = i // multiple_of if multiple_of > 0 else i
            expert_layer = expert.blocks[expert_layer_index]
        vlm_layers.append(text.blocks[i])
        expert_layers.append(expert_layer)
    return [vlm_layers, expert_layers]


def joint_forward(
    text,
    expert,
    attention_mask,
    position_ids,
    inputs_embeds,
    past_key_values=None,
    use_cache=None,
    fill_kv_cache=None,
    self_attn_every_n_layers: int = 2,
    attention_mode: str = "cross_attn",
):
    """Returns ([prefix_out | None, suffix_out | None], past_key_values)."""
    models = [text, expert]
    model_layers = get_model_layers(text, expert)

    batch_size = None
    for hidden_states in inputs_embeds:
        if hidden_states is None:
            continue
        batch_size = hidden_states.shape[0]

    num_layers = len(text.blocks)
    for layer_idx in range(num_layers):
        if (
            fill_kv_cache
            or "cross" not in attention_mode
            or (self_attn_every_n_layers > 0 and layer_idx % self_attn_every_n_layers == 0)
        ):
            att_outputs, past_key_values = forward_attn_layer(
                model_layers, inputs_embeds, layer_idx, position_ids, attention_mask,
                batch_size, use_cache, fill_kv_cache, past_key_values,
            )
        else:
            att_outputs, past_key_values = forward_cross_attn_layer(
                model_layers, inputs_embeds, layer_idx, position_ids, attention_mask,
                batch_size, use_cache, fill_kv_cache, past_key_values,
            )

        outputs_embeds = []
        start = 0
        for i, hidden_states in enumerate(inputs_embeds):
            layer = model_layers[i][layer_idx]
            att_output = att_outputs[i] if i < len(att_outputs) else att_outputs[0]
            if hidden_states is not None:
                if layer is None:
                    outputs_embeds.append(hidden_states)
                    continue
                end = start + hidden_states.shape[1]

                if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                    att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                att_out = att_output[:, start:end]
                out_emb = layer.self_attn.o_proj(att_out)

                # In-place adds intentionally keep out_emb's dtype (matching
                # the reference, where a bf16 += fp32 residual stays bf16).
                out_emb += hidden_states
                after_first_residual = out_emb.clone()

                out_emb = layer.post_attention_layernorm(out_emb)
                out_emb = layer.mlp(out_emb)

                out_emb += after_first_residual

                outputs_embeds.append(out_emb)

                start = end if len(att_outputs) == 1 else 0
            else:
                outputs_embeds.append(None)

        inputs_embeds = outputs_embeds

    outputs_embeds = []
    for i, hidden_states in enumerate(inputs_embeds):
        if hidden_states is not None:
            outputs_embeds.append(models[i].norm(hidden_states))
        else:
            outputs_embeds.append(None)
    return outputs_embeds, past_key_values

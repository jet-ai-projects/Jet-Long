# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache, StaticCache

from jetlm.kernels.jetlong_attention import jetlong_attention_forward
from jetlm.kernels.jetlong_context import commit_jetlong_context, prepare_jetlong_context, use_legacy_qwen3_prefill
from jetlm.modeling.jetlong import Qwen3JetLongForCausalLM
from jetlm.modeling.jetlong_fused import Qwen3JetLongFusedForCausalLM


@pytest.mark.parametrize("cuda_major", [9, 10])
@torch.inference_mode()
def test_legacy_prefill_only_accepts_the_canonical_checkpoint_geometry(monkeypatch, cuda_major):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (cuda_major, 0))
    config = SimpleNamespace(
        head_dim=128, num_attention_heads=16, num_key_value_heads=8, output_attentions=False,
        _attn_implementation="flash_attention_2" if cuda_major == 10 else "sdpa",
    )
    model = SimpleNamespace(config=config, has_sliding_layers=False, training=False)
    positions = torch.arange(24)
    states = SimpleNamespace(shape=(1, 24, 32), is_cuda=True, device=torch.device("cuda"), dtype=torch.bfloat16)
    cache = DynamicCache()
    context, _ = prepare_jetlong_context(
        positions[None], None, cache, batch_size=1, window=8, near_window=2,
        inv_freq=torch.ones(64), rope_type="default", attention_scaling=1.0, group=3,
    )

    assert use_legacy_qwen3_prefill(model, context, states, cache, positions, cuda_major, False)
    assert not use_legacy_qwen3_prefill(model, context, states, cache, positions + 1, cuda_major, False)
    assert not use_legacy_qwen3_prefill(model, context, states, cache, positions, cuda_major, True)
    for other in (
        replace(context, k_positions=context.k_positions + 1),
        replace(context, is_packed=True),
        replace(context, is_unpadded=False),
        replace(context, mask_override=torch.ones(1, 1, 1, 24, dtype=torch.bool)),
    ):
        assert not use_legacy_qwen3_prefill(model, other, states, cache, positions, cuda_major, False)

    states.shape = (1, 2, 32)
    assert not use_legacy_qwen3_prefill(model, context, states, cache, positions[-2:], cuda_major, False)

    states.shape = (1, 24, 32)
    config._attn_implementation = "sdpa"
    assert use_legacy_qwen3_prefill(model, context, states, cache, positions, cuda_major, False) == (cuda_major == 9)


@pytest.mark.parametrize("model_class", [Qwen3JetLongForCausalLM, Qwen3JetLongFusedForCausalLM])
@torch.inference_mode()
def test_native_entry_points_keep_short_attention_and_support_cached_blocks(model_class):
    torch.manual_seed(6)
    config = Qwen3Config(
        vocab_size=41,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        bos_token_id=1,
        pad_token_id=0,
        eos_token_id=40,
        attn_implementation="sdpa",
    )
    native = Qwen3ForCausalLM(config).eval()
    config.jetlong = {"w": 8, "w_0": 2}
    model = model_class(config).eval()
    model.load_state_dict(native.state_dict())
    ids = torch.tensor([[0, 0, 1, 6, 7, 8], [0, 1, 2, 3, 4, 5]])
    padding = ids.ne(0)
    positions = padding.cumsum(-1).sub(1).masked_fill(~padding, 1)

    short = native(ids, attention_mask=padding, position_ids=positions, use_cache=False)
    current = model(ids, attention_mask=padding, position_ids=positions, use_cache=True)
    torch.testing.assert_close(current.logits, short.logits, atol=0, rtol=0)

    reordered = current.past_key_values
    order = torch.tensor([1, 0])
    reordered.reorder_cache(order)
    reference = model(ids[order], attention_mask=padding[order], position_ids=positions[order], use_cache=True)
    append = torch.tensor([[9, 10, 11, 12], [32, 33, 34, 35]])
    full_mask = torch.cat((padding[order], append.ne(0)), dim=-1)
    positions = full_mask.cumsum(-1).sub(1)[..., -append.shape[-1]:]
    controls = dict(input_ids=append, attention_mask=full_mask, position_ids=positions, use_cache=True)
    dynamic_result = model(past_key_values=reordered, **controls)
    want = model(past_key_values=reference.past_key_values, **controls)
    torch.testing.assert_close(dynamic_result.logits, want.logits, atol=1e-6, rtol=1e-6)

    static = StaticCache(config=config, max_cache_len=16)
    prefix_mask = padding[order]
    model(
        ids[order],
        attention_mask=prefix_mask,
        position_ids=prefix_mask.cumsum(-1).sub(1).masked_fill(~prefix_mask, 1),
        past_key_values=static,
        use_cache=True,
    )
    static_result = model(past_key_values=static, **controls)
    torch.testing.assert_close(static_result.logits, want.logits, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("model_class", [Qwen3JetLongForCausalLM, Qwen3JetLongFusedForCausalLM])
@torch.inference_mode()
def test_native_cached_attention_preserves_flex_block_mask(model_class, monkeypatch):
    from torch.nn.attention.flex_attention import create_block_mask
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS

    config = Qwen3Config(
        vocab_size=41,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        attn_implementation="flex_attention",
        jetlong={"w": 8, "w_0": 2},
    )
    model = model_class(config).eval()
    ids = torch.arange(1, 5).unsqueeze(0)
    mask = create_block_mask(lambda b, h, q, k: q >= k, 1, 1, 4, 4, device="cpu")
    masks = []

    def observe_native_attention(module, query, key, value, attention_mask, **kwargs):
        masks.append(attention_mask)
        return query.transpose(1, 2), None

    monkeypatch.setattr(ALL_ATTENTION_FUNCTIONS, "get_interface", lambda *args: observe_native_attention)
    output = model(ids, attention_mask={"full_attention": mask}, use_cache=True)

    assert len(masks) == 1 and masks[0] is mask
    assert output.past_key_values.get_seq_length() == ids.shape[-1]


def test_portable_attention_matches_grouped_reference_for_cached_positions_and_visibility():
    generator = torch.Generator().manual_seed(4)
    dtype = torch.float64
    frequency = torch.tensor([1.0, 0.05], dtype=dtype)
    key_positions = torch.tensor([[4, 6, 7, 10, 14, 18, 21]])
    key = torch.randn(1, 2, 7, 4, generator=generator, dtype=dtype)
    query = torch.randn(1, 4, 2, 4, generator=generator, dtype=dtype)
    value = torch.randn(1, 2, 7, 3, generator=generator, dtype=dtype)
    causal = torch.arange(5, 7)[:, None] >= torch.arange(7)
    visible = causal & torch.tensor([[1, 0, 1, 0, 1, 1, 0], [1, 1, 0, 0, 1, 1, 1]], dtype=torch.bool)
    mask = visible[None, None]
    cache = DynamicCache()
    arguments = dict(batch_size=1, window=8, near_window=2, inv_freq=frequency, rope_type="default", attention_scaling=1.0)

    def rotate(tensor, positions):
        angle = positions[:, None, :, None] * frequency
        first, second = tensor.chunk(2, dim=-1)
        return torch.cat((first * angle.cos() - second * angle.sin(), second * angle.cos() + first * angle.sin()), dim=-1)

    _, history = prepare_jetlong_context(key_positions[:, :5], None, cache, group=2, **arguments)
    base_keys = rotate(key, key_positions)
    cache.update(base_keys[..., :5, :], value[..., :5, :], 0)
    commit_jetlong_context(cache, history)
    context, _ = prepare_jetlong_context(key_positions[:, -2:], mask, cache, group=3, **arguments)
    module = SimpleNamespace(training=False, config=SimpleNamespace(output_attentions=False))
    base_query = rotate(query, key_positions[:, -2:])
    actual, _ = jetlong_attention_forward(module, base_query, base_keys, value, mask, jetlong_context=context)

    local = (torch.arange(5, 7)[:, None] - torch.arange(7)).abs() <= 2
    near = base_query @ base_keys.repeat_interleave(2, dim=1).transpose(-1, -2)
    far_key = rotate(key, key_positions // 3).repeat_interleave(2, dim=1)
    far = rotate(query, key_positions[:, -2:] // 3) @ far_key.transpose(-1, -2)
    scores = (torch.where(local, near, far) * 0.5).masked_fill(~visible, -float("inf"))
    expected = (scores.softmax(-1) @ value.repeat_interleave(2, dim=1)).transpose(1, 2)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


@torch.inference_mode()
def test_model_dispatches_padded_batch_three_to_generic_decode(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((9, 0), (10, 0)):
        pytest.skip("Generic Jet-Long decode requires Hopper or Blackwell")
    pytest.importorskip("triton")
    from jetlm.kernels import jetlong_attention, jetlong_decode, jetlong_flash_attention

    torch.manual_seed(14)
    config = Qwen3Config(
        vocab_size=41,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=64,
        pad_token_id=0,
        attn_implementation="sdpa",
        jetlong={"w": 8, "w_0": 2},
    )
    model_class = (
        Qwen3JetLongFusedForCausalLM if torch.cuda.get_device_capability() == (9, 0) else Qwen3JetLongForCausalLM
    )
    model = model_class(config).cuda().to(torch.bfloat16).eval()
    tokens = torch.arange(1, 20, device="cuda").repeat(3, 1)
    tokens[1, :2] = 0
    tokens[2, :4] = 0
    padding = tokens.ne(0)
    positions = padding.cumsum(-1).sub(1).masked_fill(~padding, 1)
    prefill_inputs = dict(input_ids=tokens[:, :-1], attention_mask=padding[:, :-1], position_ids=positions[:, :-1])
    reference_cache = model(**prefill_inputs, use_cache=True).past_key_values
    candidate_cache = model(**prefill_inputs, use_cache=True).past_key_values
    decode_inputs = dict(input_ids=tokens[:, -1:], attention_mask=padding, position_ids=positions[:, -1:])

    with monkeypatch.context() as patch:
        patch.setattr(jetlong_attention, "_try_fast_attention", lambda *args, **kwargs: None)
        patch.setattr(jetlong_flash_attention, "jetlong_flash_attention", lambda *args, **kwargs: None)
        expected = model(**decode_inputs, past_key_values=reference_cache, use_cache=True).logits

    launches = []
    decode = jetlong_decode.jetlong_decode

    def track_decode(query, key, value, **kwargs):
        output = decode(query, key, value, **kwargs)
        if output is not None:
            launches.append((query.shape[0], query.shape[2], key.shape[2]))
        return output

    monkeypatch.setattr(jetlong_decode, "jetlong_decode", track_decode)
    actual = model(**decode_inputs, past_key_values=candidate_cache, use_cache=True).logits
    assert launches == [(3, 1, tokens.shape[-1])]
    torch.testing.assert_close(actual, expected, atol=3e-3, rtol=2e-2)

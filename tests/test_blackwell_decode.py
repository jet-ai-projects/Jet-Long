# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from transformers.cache_utils import DynamicCache


@pytest.mark.parametrize("batch_size", [2, 3])
@pytest.mark.parametrize("context_length,group_size", [(512, 2), (513, 3)])
@torch.inference_mode()
def test_blackwell_decode_matches_eager_key_rotation(
    context_length, group_size, batch_size
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("Blackwell decode test requires SM100")
    pytest.importorskip("triton")
    from jetlm.kernels.blackwell_decode import (
        prepare_decode_key_coefficients,
        try_rotate_distant_keys,
    )
    from jetlm.modeling.jetlong.modeling_qwen3_jetlong import (
        correction_rotate_per_sample,
    )

    rng = torch.Generator(device="cuda").manual_seed(42)
    position, near_window = context_length - 1, 32
    distant_length = position - near_window
    inv_freq = 1.0 / (
        1000000 ** (torch.arange(0, 128, 2, device="cuda", dtype=torch.float32) / 128)
    )
    keys = torch.randn(
        batch_size,
        context_length,
        8,
        128,
        device="cuda",
        dtype=torch.bfloat16,
        generator=rng,
    )
    distant_keys = keys[:, :distant_length].transpose(1, 2)

    coefficients = prepare_decode_key_coefficients(
        inv_freq,
        context_length=context_length,
        position=position,
        group_size=group_size,
        has_padding=False,
        window=256,
        near_window=near_window,
    )
    actual = try_rotate_distant_keys(distant_keys, coefficients)
    positions = torch.arange(distant_length, device="cuda", dtype=torch.float32)
    delta = (
        (torch.floor(positions / group_size) - positions)
        .unsqueeze(0)
        .expand(batch_size, -1)
    )
    expected = correction_rotate_per_sample(
        distant_keys, delta, inv_freq, distant_keys.dtype
    )
    assert actual is not None
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("batch_size", [2, 3])
@torch.inference_mode()
def test_probe_preserves_generic_fallback_and_requires_a_tracked_canonical_cache(
    monkeypatch, batch_size,
):
    from jetlm.kernels.jetlong_context import (
        commit_jetlong_context,
        prepare_jetlong_context,
        prepare_sm100_canonical_decode,
        use_legacy_sm100_batched_attention,
    )

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    freq = torch.logspace(0, -6, 64)
    rotary = SimpleNamespace(
        rope_type="default", jetlong_w=8, jetlong_w_0=2,
        inv_freq=freq, original_inv_freq=freq.clone(), attention_scaling=1.0,
    )
    config = SimpleNamespace(
        _attn_implementation="flash_attention_2",
        head_dim=128,
        num_attention_heads=16,
        num_key_value_heads=8,
        output_attentions=False,
    )
    model = SimpleNamespace(
        config=config, rotary_emb=rotary, training=False, has_sliding_layers=False
    )
    states = SimpleNamespace(
        is_cuda=True,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        shape=(batch_size, 24, 32),
    )
    options = dict(
        batch_size=batch_size,
        window=8,
        near_window=2,
        inv_freq=freq,
        rope_type="default",
        attention_scaling=1.0,
    )
    cache = DynamicCache()
    prefix = torch.arange(24)
    prefill, history = prepare_jetlong_context(
        prefix[None], None, cache, group=3, **options
    )
    assert use_legacy_sm100_batched_attention(
        model, prefill, states, cache, prefix, 3, False
    )
    states.shape = (1, 24, 32)
    assert not use_legacy_sm100_batched_attention(
        model, prefill, states, cache, prefix, 3, False
    )
    states.shape = (batch_size, 24, 32)
    assert not use_legacy_sm100_batched_attention(
        model, prefill, states, cache, prefix + 1, 3, False
    )
    assert not use_legacy_sm100_batched_attention(
        model, prefill, states, cache, prefix, 3, True
    )
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert not use_legacy_sm100_batched_attention(
            model, prefill, states, cache, prefix, 3, False
        )
    for other in (
        replace(prefill, k_positions=prefill.k_positions + 1),
        replace(prefill, is_packed=True),
        replace(prefill, is_unpadded=False),
        replace(prefill, mask_override=torch.ones(1, 1, 1, 24, dtype=torch.bool)),
    ):
        assert not use_legacy_sm100_batched_attention(
            model, other, states, cache, prefix, 3, False
        )

    keys = torch.zeros(batch_size, 8, 24, 128, dtype=torch.bfloat16)
    cache.update(keys, keys, 0)
    step = torch.tensor([24])
    states.shape = (batch_size, 1, 32)
    decode, _ = prepare_jetlong_context(step[None], None, cache, group=4, **options)
    assert not use_legacy_sm100_batched_attention(
        model, decode, states, cache, step, 4, False
    )
    commit_jetlong_context(cache, history, canonical=batch_size == 2)
    decode, _ = prepare_jetlong_context(step[None], None, cache, group=4, **options)
    assert (
        use_legacy_sm100_batched_attention(model, decode, states, cache, step, 4, False)
        == (batch_size == 3)
    )
    if batch_size == 2:
        compact, _ = prepare_sm100_canonical_decode(
            step[None], None, cache, batch_size, step, 24, rotary, 4,
            default_positions=False, default_cache_position=False,
        )
        assert compact is not None
        torch.testing.assert_close(compact.k_positions, decode.k_positions)
        torch.testing.assert_close(compact.group_size, decode.group_size)
    assert not use_legacy_sm100_batched_attention(
        model, decode, states, cache, step, 4, True
    )
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "current_device", lambda: 1)
        assert not use_legacy_sm100_batched_attention(
            model, decode, states, cache, step, 4, False
        )

    cached_block, _ = prepare_jetlong_context(
        torch.tensor([[24, 25]]), None, cache, group=4, **options
    )
    states.shape = (batch_size, 2, 32)
    assert not use_legacy_sm100_batched_attention(
        model, cached_block, states, cache, torch.tensor([24, 25]), 4, False
    )

    states.shape = (batch_size, 1, 32)
    for logical_length in (119_999, 120_000):
        past_length = logical_length - 1
        # Model the logical cache dimensions without allocating hundreds of MiB in this policy test.
        cache.layers[0].keys = torch.zeros(1, dtype=torch.bfloat16).expand(
            batch_size, 8, past_length, 128
        )
        cache.layers[0].values = cache.layers[0].keys
        prefix = torch.arange(past_length)[None].expand(batch_size, -1)
        commit_jetlong_context(
            cache, replace(history, positions=prefix, length=past_length)
        )
        step = torch.tensor([past_length])
        group = (logical_length + 7) // 8
        context, _ = prepare_jetlong_context(
            step[None], None, cache, group=group, **options
        )
        assert context.k_positions.shape[-1] == logical_length
        assert (
            use_legacy_sm100_batched_attention(
                model, context, states, cache, step, group, False
            )
            == (batch_size == 3 and logical_length == 119_999)
        )

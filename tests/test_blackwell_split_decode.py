# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch


@pytest.mark.parametrize("batch,heads,length", [(1, 16, 257), (2, 32, 777)])
@torch.inference_mode()
def test_split_decode_matches_dense_attention_with_strided_cache(batch, heads, length):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("Blackwell split decode requires SM100")
    pytest.importorskip("triton")
    from jetlm.kernels.blackwell_decode import prepare_decode_key_coefficients
    from jetlm.kernels.blackwell_split_decode import try_split_decode
    from jetlm.modeling.jetlong.modeling_qwen3_jetlong import correction_rotate_per_sample

    device, dtype = "cuda", torch.bfloat16
    rng = torch.Generator(device=device).manual_seed(123)
    window, near_window, width = 128, 63, 128
    position = length - 1
    group = math.ceil(length / window)
    boundary = position - near_window
    inv_freq = 1.0 / (1000000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))

    def states(shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=rng)

    query = states((batch, heads, 1, width))
    key_storage = states((batch, length + 17, 8, width))
    value_storage = states((batch, length + 29, 8, width))
    key_storage[:, length:].fill_(torch.nan)
    value_storage[:, length:].fill_(torch.nan)
    keys = key_storage[:, :length].transpose(1, 2)
    values = value_storage[:, :length].transpose(1, 2)
    coeff = prepare_decode_key_coefficients(
        inv_freq, context_length=length, position=position, group_size=group,
        has_padding=False, window=window, near_window=near_window,
    )
    scale = width ** -0.5
    actual = try_split_decode(query, keys, values, coeff, inv_freq, group_size=group, scale=scale)
    assert actual is not None

    positions = torch.arange(boundary, device=device, dtype=torch.float32)[None]
    grouped_k = correction_rotate_per_sample(keys[:, :, :boundary], positions // group - positions, inv_freq, dtype)
    delta_q = torch.tensor([[position // group - position]], device=device, dtype=torch.float32)
    grouped_q = correction_rotate_per_sample(query, delta_q, inv_freq, dtype)

    def scores(q, k):
        return torch.einsum("bhqd,bhkd->bhqk", q.float(), k.repeat_interleave(heads // 8, dim=1).float()) * scale

    logits = torch.cat((scores(grouped_q, grouped_k), scores(query, keys[:, :, boundary:])), dim=-1)
    vals = values.repeat_interleave(heads // 8, dim=1).float()
    expected = torch.einsum("bhqk,bhkd->bqhd", logits.softmax(dim=-1), vals)
    torch.testing.assert_close(actual.float(), expected, atol=0.006, rtol=0.025)

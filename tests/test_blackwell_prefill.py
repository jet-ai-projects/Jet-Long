# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.parametrize("q_len,k_len", [(31, 31), (39, 39), (7, 38), (7, 39), (7, 40), (7, 41)])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_blackwell_prefill_disjoint_masks(q_len, k_len, native, dtype, monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("Blackwell prefill test requires SM100")
    pytest.importorskip("flash_attn")
    from jetlm.kernels import blackwell_prefill

    if native:
        if blackwell_prefill._native_fa4() is None:
            pytest.skip("Native Blackwell test requires the blackwell-fa4 extra")
    else:
        monkeypatch.setattr(blackwell_prefill, "_native_fa4", lambda: None)

    rng = torch.Generator(device="cuda").manual_seed(42)

    def states(heads, length):
        return torch.randn(2, heads, length, 128, dtype=dtype, device="cuda", generator=rng).transpose(1, 2)

    q_base, q_group = states(8, q_len), states(8, q_len)
    k_base, k_group, value = states(4, k_len), states(4, k_len), states(4, k_len)
    w0, scale = 32, 128**-0.5
    actual = blackwell_prefill.prefill_blackwell_two_pass(q_base, q_group, k_base, k_group, value, w0=w0, softmax_scale=scale)

    def scores(q, k):
        return torch.einsum("bqhd,bkhd->bhqk", q.float(), k.repeat_interleave(2, dim=2).float()) * scale

    q_abs = torch.arange(k_len - q_len, k_len, device="cuda")[:, None]
    k_abs = torch.arange(k_len, device="cuda")
    logits = torch.where(k_abs >= q_abs - w0, scores(q_base, k_base), scores(q_group, k_group))
    probs = logits.masked_fill(k_abs > q_abs, -torch.inf).softmax(dim=-1)
    expected = torch.einsum("bhqk,bkhd->bqhd", probs, value.repeat_interleave(2, dim=2).float())
    torch.testing.assert_close(actual.float(), expected, atol=0.015, rtol=0.015)

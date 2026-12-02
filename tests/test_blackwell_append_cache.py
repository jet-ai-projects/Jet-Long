# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers.cache_utils import DynamicLayer


@torch.no_grad()
def test_append_cache_reuses_storage_and_preserves_a_cropped_snapshot():
    pytest.importorskip("triton")
    from jetlm.kernels.blackwell_cache import AppendOnlyLayer

    rng = torch.Generator().manual_seed(45)
    reference = DynamicLayer()
    candidate = AppendOnlyLayer(allow_cpu=True)

    def append(tokens):
        k = torch.randn(2, 8, tokens, 128, generator=rng, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        want_k, want_v = reference.update(k, v)
        got_k, got_v = candidate.update(k, v)
        torch.testing.assert_close(got_k, want_k, rtol=0, atol=0)
        torch.testing.assert_close(got_v, want_v, rtol=0, atol=0)

    append(40)
    address = candidate.keys.data_ptr()
    append(1)
    assert candidate.keys.data_ptr() == address
    keys, values = candidate.keys, candidate.values
    saved_keys, saved_values = keys.clone(), values.clone()

    reference.crop(-1)
    candidate.crop(-1)
    append(2)
    torch.testing.assert_close(keys, saved_keys, rtol=0, atol=0)
    torch.testing.assert_close(values, saved_values, rtol=0, atol=0)

    beam_order = torch.tensor([1, 0])
    reference.reorder_cache(beam_order)
    candidate.reorder_cache(beam_order)
    append(3)
    assert candidate.get_seq_length() == reference.get_seq_length()

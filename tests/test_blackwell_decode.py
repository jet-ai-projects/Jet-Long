# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.parametrize("context_length,group_size", [(512, 2), (513, 3)])
@torch.inference_mode()
def test_blackwell_decode_matches_eager_key_rotation(context_length, group_size):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("Blackwell decode test requires SM100")
    pytest.importorskip("triton")
    from jetlm.kernels.blackwell_decode import prepare_decode_key_coefficients, try_rotate_distant_keys
    from jetlm.modeling.jetlong.modeling_qwen3_jetlong import correction_rotate_per_sample

    rng = torch.Generator(device="cuda").manual_seed(42)
    position, near_window = context_length - 1, 32
    distant_length = position - near_window
    inv_freq = 1.0 / (1000000 ** (torch.arange(0, 128, 2, device="cuda", dtype=torch.float32) / 128))
    keys = torch.randn(2, context_length, 8, 128, device="cuda", dtype=torch.bfloat16, generator=rng)
    distant_keys = keys[:, :distant_length].transpose(1, 2)

    coefficients = prepare_decode_key_coefficients(
        inv_freq, context_length=context_length, position=position, group_size=group_size,
        has_padding=False, window=256, near_window=near_window,
    )
    actual = try_rotate_distant_keys(distant_keys, coefficients)
    positions = torch.arange(distant_length, device="cuda", dtype=torch.float32)
    delta = (torch.floor(positions / group_size) - positions).unsqueeze(0).expand(2, -1)
    expected = correction_rotate_per_sample(distant_keys, delta, inv_freq, distant_keys.dtype)
    assert actual is not None
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

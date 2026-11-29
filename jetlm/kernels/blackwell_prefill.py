# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from flash_attn.flash_attn_interface import _flash_attn_forward


def _causal_attention(q, k, v, scale, window=(-1, -1)):
    out, lse, _, _ = _flash_attn_forward(
        q, k, v,
        dropout_p=0.0, softmax_scale=scale, causal=True,
        window_size_left=window[0], window_size_right=window[1],
        softcap=0.0, alibi_slopes=None, return_softmax=False,
    )
    return out, lse


def prefill_fa2_two_pass(q_base, q_group, k_base, k_group, value, *, w0, softmax_scale):
    """Apply the two disjoint JetLong masks to dense BSHD tensors."""
    q_len, k_len = q_base.size(1), k_base.size(1)
    out_near, lse_near = _causal_attention(q_base, k_base, value, softmax_scale, (w0, 0))

    far_len = k_len - w0 - 1
    if far_len <= 0:
        return out_near

    # Bottom-right causal alignment against the trimmed K/V prefix keeps
    # k <= k_len - q_len + q - w0 - 1. Skip queries with no distant key.
    prefix = max(w0 + 1 - (k_len - q_len), 0)
    out_far, lse_far = _causal_attention(
        q_group[:, prefix:], k_group[:, :far_len], value[:, :far_len], softmax_scale,
    )

    lse_near = lse_near[..., prefix:]
    max_lse = torch.maximum(lse_near, lse_far)
    weight_near = torch.exp(lse_near - max_lse)
    weight_far = torch.exp(lse_far - max_lse)
    total = weight_near + weight_far
    weight_near.div_(total)
    weight_far.div_(total)

    suffix = out_near[:, prefix:]
    merged = suffix * weight_near.transpose(1, 2).unsqueeze(-1)
    merged.addcmul_(out_far, weight_far.transpose(1, 2).unsqueeze(-1))
    suffix.copy_(merged)
    return out_near

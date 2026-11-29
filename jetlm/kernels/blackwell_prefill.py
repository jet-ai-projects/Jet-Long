# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import cache
from importlib.metadata import PackageNotFoundError, version

from flash_attn.flash_attn_interface import _flash_attn_forward


def _causal_attention(q, k, v, scale, window=(-1, -1)):
    out, lse, _, _ = _flash_attn_forward(
        q, k, v,
        dropout_p=0.0, softmax_scale=scale, causal=True,
        window_size_left=window[0], window_size_right=window[1],
        softcap=0.0, alibi_slopes=None, return_softmax=False,
    )
    return out, lse


@cache
def _native_fa4():
    try:
        if version("flash-attn-4") != "4.0.0b19":
            return None
        from flash_attn.cute.interface import flash_attn_func
    except (PackageNotFoundError, ImportError, AttributeError):
        return None
    return flash_attn_func


def _fa4_causal_attention(q, k, v, scale, window=(-1, -1)):
    distant = window == (-1, -1)
    # Short cached chunks need more CTAs than a single distant split provides.
    num_splits = 0 if distant and q.size(1) <= 256 else 1
    return _native_fa4()(
        q, k, v, softmax_scale=scale, causal=True,
        window_size=(None, None) if distant else window, num_splits=num_splits, return_lse=True,
    )


def prefill_blackwell_two_pass(q_base, q_group, k_base, k_group, value, *, w0, softmax_scale):
    """Apply the disjoint JetLong masks and merge their outputs in one launch."""
    from jetlm.kernels.blackwell_prefill_merge import merge_contiguous

    attention = _fa4_causal_attention if _native_fa4() is not None else _causal_attention
    q_len, k_len = q_base.size(1), k_base.size(1)
    out_near, lse_near = attention(q_base, k_base, value, softmax_scale, (w0, 0))
    far_len = k_len - w0 - 1
    if far_len <= 0:
        return out_near.contiguous()

    # Bottom-right causal alignment against the trimmed K/V prefix keeps
    # k <= k_len - q_len + q - w0 - 1. Skip queries with no distant key.
    prefix = max(w0 + 1 - (k_len - q_len), 0)
    out_far, lse_far = attention(q_group[:, prefix:], k_group[:, :far_len], value[:, :far_len], softmax_scale)
    return merge_contiguous(out_near, lse_near, out_far, lse_far, prefix)

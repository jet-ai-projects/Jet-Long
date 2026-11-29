# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["length", "padded_length"])
def _pack_rotary_bshd(
    src, cos, sin, dst, length, padded_length, stride_b, stride_h, stride_s,
    value_src, value_dst, value_stride_b, value_stride_h, value_stride_s,
    HEADS: tl.constexpr, HALF: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    SHARED_COEFFS: tl.constexpr, PACK_VALUE: tl.constexpr,
):
    head = tl.program_id(0)
    batch = tl.program_id(2).to(tl.int64)
    pos = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
    dim = tl.arange(0, BLOCK_D)
    valid = (pos[:, None] < length) & (dim[None, :] < HALF)

    src_row = batch * stride_b + head.to(tl.int64) * stride_h + pos.to(tl.int64) * stride_s
    src_offset = src_row[:, None] + dim[None, :]
    lo = tl.load(src + src_offset, valid, other=0).to(tl.float32)
    hi = tl.load(src + src_offset + HALF, valid, other=0).to(tl.float32)
    coeff_batch_stride = 0 if SHARED_COEFFS else length
    coeff_offset = (batch * coeff_batch_stride + pos[:, None]) * HALF + dim[None, :]
    c = tl.load(cos + coeff_offset, valid, other=0).to(tl.float32)
    s = tl.load(sin + coeff_offset, valid, other=0).to(tl.float32)

    # Eager RoPE rounds each product to the input dtype before adding them.
    dtype: tl.constexpr = src.dtype.element_ty
    lo_cos = (lo * c).to(dtype).to(tl.float32)
    hi_cos = (hi * c).to(dtype).to(tl.float32)
    neg_hi_sin = (-hi * s).to(dtype).to(tl.float32)
    lo_sin = (lo * s).to(dtype).to(tl.float32)
    dst_offset = ((batch * padded_length + pos[:, None]) * HEADS + head) * (2 * HALF) + dim[None, :]
    store = (pos[:, None] < padded_length) & (dim[None, :] < HALF)
    tl.store(dst + dst_offset, (lo_cos + neg_hi_sin).to(dtype), store)
    tl.store(dst + dst_offset + HALF, (hi_cos + lo_sin).to(dtype), store)

    if PACK_VALUE:
        value_row = batch * value_stride_b + head.to(tl.int64) * value_stride_h + pos.to(tl.int64) * value_stride_s
        value_offset = value_row[:, None] + dim[None, :]
        value_lo = tl.load(value_src + value_offset, valid, other=0)
        value_hi = tl.load(value_src + value_offset + HALF, valid, other=0)
        tl.store(value_dst + dst_offset, value_lo, store)
        tl.store(value_dst + dst_offset + HALF, value_hi, store)


def pack_rotary_bshd(
    src: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, padded_length: int,
    *, value: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Rotate BHSD input into zero-padded BSHD with contiguous coefficients.

    Coefficients have shape (1, S, D/2) for shared positions or (B, S, D/2)
    for per-sample positions.
    An optional value with the same shape, device, and FP16 or BF16 dtype is
    copied bitwise into a second bucket. Both inputs have a unit last stride
    and may have independent strides along the other dimensions.
    """
    batch, heads, length, dim = src.shape
    shape = (batch, padded_length, heads, dim)
    result = src.new_empty(shape)
    value_result = None
    value_strides = (0, 0, 0)
    if value is not None:
        value_result = value.new_empty(shape)
        value_strides = value.stride()[:3]
    block_s = 16
    with torch.cuda.device(src.device):
        _pack_rotary_bshd[(heads, triton.cdiv(padded_length, block_s), batch)](
            src, cos, sin, result, length, padded_length, *src.stride()[:3],
            value, value_result, *value_strides,
            heads, dim // 2, block_s, triton.next_power_of_2(dim // 2),
            SHARED_COEFFS=cos.shape[0] == 1, PACK_VALUE=value is not None,
            enable_fp_fusion=False,
        )
    return result, value_result

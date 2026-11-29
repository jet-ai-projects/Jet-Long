# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-token JetLong attention over a BHSD base cache on SM90."""

import math

import torch
import triton
import triton.language as tl


def correction_tables(
    distant_length: int, group_size: int, inv_freq: torch.Tensor, dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """D1 coefficients for unpadded, zero-based positions, shared by all KV heads."""
    if distant_length < 1 or group_size < 1 or inv_freq.shape != (64,):
        raise ValueError("Expected positive lengths and groups and a 64-element inv_freq")
    pos = torch.arange(distant_length, device=inv_freq.device, dtype=torch.float32)
    delta = torch.floor(pos / group_size) - pos
    angles = delta[:, None] * inv_freq.float()[None, :]
    return angles.cos().to(dtype), angles.sin().to(dtype)


@triton.jit
def _correct_halves(lo, hi, cos, sin):
    dtype: tl.constexpr = lo.dtype
    lo = lo.to(tl.float32)
    hi = hi.to(tl.float32)
    cos = cos.to(tl.float32)
    sin = sin.to(tl.float32)
    # Match separate eager mul, mul and add kernels. The dot gets the rounded sum.
    lo_cos = (lo * cos).to(dtype).to(tl.float32)
    hi_cos = (hi * cos).to(dtype).to(tl.float32)
    neg_hi_sin = (-hi * sin).to(dtype).to(tl.float32)
    lo_sin = (lo * sin).to(dtype).to(tl.float32)
    return (lo_cos + neg_hi_sin).to(dtype), (hi_cos + lo_sin).to(dtype)


@triton.jit(do_not_specialize=["length", "boundary", "distant_splits", "splits",
                                "k_head_stride", "v_head_stride"])
def _direct_decode_partials(
    q_base, q_group, key, value, cos, sin, partial, maxima, normalizers,
    length, boundary, distant_splits, splits,
    k_head_stride, v_head_stride, k_seq_stride, v_seq_stride,
    k_batch_stride, v_batch_stride,
    BATCHED: tl.constexpr, GQA: tl.constexpr, SCALE_LOG2: tl.constexpr,
    SPLIT_TOKENS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    kv_head = tl.program_id(0)
    split = tl.program_id(1)
    is_distant = split < distant_splits
    start = tl.where(is_distant, split * SPLIT_TOKENS,
                     boundary + (split - distant_splits) * SPLIT_TOKENS)
    end = tl.minimum(start + SPLIT_TOKENS, tl.where(is_distant, boundary, length))

    heads = tl.arange(0, 16)
    channels = tl.arange(0, 128)
    half = tl.arange(0, 64)
    query_row = kv_head * GQA + heads
    if BATCHED:
        sample = tl.program_id(2)
        query_row += sample * (8 * GQA)
        key += sample.to(tl.int64) * k_batch_stride
        value += sample.to(tl.int64) * v_batch_stride
    q_pos = query_row[:, None] * 128 + half[None, :]
    q = q_group if is_distant else q_base
    q_lo = tl.load(q + q_pos, heads[:, None] < GQA, other=0)
    q_hi = tl.load(q + q_pos + 64, heads[:, None] < GQA, other=0)
    # Interleave both operands in the same order to reassemble halves in registers.
    q_tile = tl.interleave(q_lo, q_hi)

    m = tl.full((16,), -float("inf"), tl.float32)
    l = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((16, 128), 0.0, tl.float32)
    key = key + kv_head.to(tl.int64) * k_head_stride
    value = value + kv_head.to(tl.int64) * v_head_stride

    for tile_start in range(start, end, BLOCK_N):
        pos = tile_start + tl.arange(0, BLOCK_N)
        valid = pos[:, None] < end
        k_pos = pos[:, None].to(tl.int64) * k_seq_stride + half[None, :]
        k_lo = tl.load(key + k_pos, valid, other=0)
        k_hi = tl.load(key + k_pos + 64, valid, other=0)
        if is_distant:
            coeff_pos = pos[:, None] * 64 + half[None, :]
            c = tl.load(cos + coeff_pos, valid, other=0)
            s = tl.load(sin + coeff_pos, valid, other=0)
            k_lo, k_hi = _correct_halves(k_lo, k_hi, c, s)
        k_tile = tl.interleave(k_lo, k_hi)

        scores = tl.dot(q_tile, tl.trans(k_tile)) * SCALE_LOG2
        scores = tl.where(tl.trans(valid), scores, -float("inf"))
        next_m = tl.maximum(m, tl.max(scores, axis=1))
        rescale = tl.exp2(m - next_m)
        p = tl.exp2(scores - next_m[:, None])
        l = l * rescale + tl.sum(p, axis=1)

        v_pos = pos[:, None].to(tl.int64) * v_seq_stride + channels[None, :]
        v_tile = tl.load(value + v_pos, valid, other=0)
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc * rescale[:, None])
        m = next_m

    row = query_row * splits + split
    tl.store(maxima + row, m, heads < GQA)
    tl.store(normalizers + row, l, heads < GQA)
    tl.store(partial + row[:, None] * 128 + channels[None, :], acc, heads[:, None] < GQA)


@triton.jit(do_not_specialize=["splits"])
def _merge_direct_decode(
    partial, maxima, normalizers, out, lse, splits, BLOCK_SPLITS: tl.constexpr, BLOCK_D: tl.constexpr,
):
    query_row = tl.program_id(0)
    channel_block = tl.program_id(1)
    split = tl.arange(0, BLOCK_SPLITS)
    channels = channel_block * BLOCK_D + tl.arange(0, BLOCK_D)
    valid = split < splits
    row = query_row * splits + split
    m = tl.load(maxima + row, valid, other=-float("inf"))
    l = tl.load(normalizers + row, valid, other=0)
    global_m = tl.max(m, axis=0)
    weight = tl.exp2(m - global_m)
    total_l = tl.sum(l * weight, axis=0)
    acc = tl.load(partial + row[:, None] * 128 + channels[None, :], valid[:, None], other=0)
    result = tl.sum(acc * weight[:, None], axis=0) / total_l
    tl.store(out + query_row * 128 + channels, result)
    tl.store(lse + query_row, (global_m + tl.log2(total_l)) * 0.6931471805599453, channel_block == 0)


def direct_decode(
    query_base: torch.Tensor,
    query_group: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    boundary: int,
    split_tokens: int = 512,
    block_n: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SM90, unpadded B1 or B2, HKV8/GQA2 or 4/D128, finite BF16 or FP16 inputs.

    Q inputs are contiguous BSHD with S=1. K/V contain the current token and use
    logical BHSD with independent positive strides and contiguous channels.
    Cos/sin are contiguous (boundary, 64) tensors in Q's dtype, shared across
    samples. The caller supplies the model's partition boundary and grouped query.
    Returns (B, 1, Hq, 128) and natural-log LSE (B, Hq, 1).
    """
    if (query_base.ndim != 4 or query_base.shape[0] not in (1, 2)
            or query_base.shape[1:] not in ((1, 16, 128), (1, 32, 128))
            or query_group.shape != query_base.shape):
        raise ValueError("Expected B1 or B2/S1/D128 matching queries with 16 or 32 query heads")
    batch, _, heads, _ = query_base.shape
    if key.ndim != 4 or key.shape[:2] != (batch, 8) or key.shape[-1] != 128 or value.shape != key.shape:
        raise ValueError("Expected matching BHSD K/V with the query batch size and HKV8/D128")
    if (not query_base.is_cuda or query_base.dtype not in (torch.bfloat16, torch.float16)
            or any(t.device != query_base.device or t.dtype != query_base.dtype
                   for t in (query_group, key, value, cos, sin))):
        raise ValueError("Expected CUDA tensors with one device and a common BF16 or FP16 dtype")
    if not all(t.is_contiguous() for t in (query_base, query_group, cos, sin)):
        raise ValueError("Expected contiguous queries and correction tables")
    if any(t.is_neg() for t in (query_base, query_group, key, value, cos, sin)):
        raise ValueError("Expected tensors without PyTorch's lazy negative bit")
    first_stride = 0 if batch == 2 else 1
    if any(t.stride(-1) != 1 or min(t.stride()[first_stride:3]) < 1 for t in (key, value)):
        raise ValueError("Expected positive K/V strides and contiguous channels")

    length = key.shape[2]
    if not 0 < boundary < length or cos.shape != (boundary, 64) or sin.shape != cos.shape:
        raise ValueError("Expected two nonempty regions and (boundary, 64) correction tables")
    if block_n not in (32, 64) or split_tokens not in (256, 512, 1024, 2048):
        raise ValueError("Expected block_n in (32, 64) and split_tokens in (256, 512, 1024, 2048)")
    if length > 262144:
        raise ValueError("Direct JetLong decode supports at most 262144 cache positions")
    if torch.cuda.get_device_capability(query_base.device) != (9, 0):
        raise RuntimeError("Direct JetLong decode requires SM90")

    distant_splits = triton.cdiv(boundary, split_tokens)
    splits = distant_splits + triton.cdiv(length - boundary, split_tokens)
    batched = batch == 2
    grid = (8, splits, batch) if batched else (8, splits)
    rows = batch * heads
    partial = torch.empty((rows, splits, 128), device=query_base.device, dtype=torch.float32)
    maxima = partial.new_empty((rows, splits))
    normalizers = torch.empty_like(maxima)
    out = torch.empty_like(query_base)
    lse = partial.new_empty((batch, heads, 1))
    with torch.cuda.device(query_base.device):
        _direct_decode_partials[grid](
            query_base, query_group, key, value, cos, sin, partial, maxima, normalizers,
            length, boundary, distant_splits, splits,
            key.stride(1), value.stride(1), key.stride(2), value.stride(2),
            key.stride(0) if batched else None, value.stride(0) if batched else None,
            batched, heads // 8, math.log2(math.e) / math.sqrt(128), split_tokens, block_n,
            num_warps=4, num_stages=1, enable_fp_fusion=False,
        )
        # Channel tiles keep the largest split reductions within the register budget.
        merge_channels = 16 if splits > 512 else 32
        _merge_direct_decode[(rows, 128 // merge_channels)](
            partial, maxima, normalizers, out, lse, splits, triton.next_power_of_2(splits), merge_channels,
            num_warps=8 if splits > 128 else 4,
        )
    return out, lse

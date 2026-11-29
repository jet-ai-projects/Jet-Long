# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tile-local distant-key rotation and split-K Jet-Long decode on Blackwell."""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


_KV_HEADS = 8
_HEAD_DIM = 128
_HALF_DIM = 64
_PARTIAL_WIDTH = 132
_BLOCK_N = 64
_SPLIT_TOKENS = 512
_LOG2_E = math.log2(math.e)
_KV_RUNTIME = (
    "length", "boundary", "distant_splits", "splits", "scale_log2",
    "qb_batch", "qb_head", "qb_dim", "qg_batch", "qg_head", "qg_dim",
    "k_batch", "k_head", "k_seq", "v_batch", "v_head", "v_seq",
)


@triton.jit
def _round_bf16(x):
    return x.to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _rotate_halves(lo, hi, cos, sin):
    lo32 = lo.to(tl.float32)
    hi32 = hi.to(tl.float32)
    cos32 = cos.to(tl.float32)
    sin32 = sin.to(tl.float32)
    lo_cos = _round_bf16(lo32 * cos32).to(tl.float32)
    hi_cos = _round_bf16(hi32 * cos32).to(tl.float32)
    neg_hi_sin = _round_bf16(-hi32 * sin32).to(tl.float32)
    lo_sin = _round_bf16(lo32 * sin32).to(tl.float32)
    return _round_bf16(lo_cos + neg_hi_sin), _round_bf16(hi_cos + lo_sin)


@triton.jit(do_not_specialize=_KV_RUNTIME)
def _split_kv(
    QBase, QGroup, K, V, Cos, Sin, Partial,
    length, boundary, distant_splits, splits, scale_log2,
    qb_batch, qb_head, qb_dim, qg_batch, qg_head, qg_dim,
    k_batch, k_head, k_seq, v_batch, v_head, v_seq,
    GROUP: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT_TOKENS: tl.constexpr,
    PARTIAL_WIDTH: tl.constexpr,
):
    batch_head = tl.program_id(0)
    split = tl.program_id(1)
    batch = (batch_head // 8).to(tl.int64)
    kv_head = (batch_head % 8).to(tl.int64)
    head0 = kv_head * GROUP
    is_distant = split < distant_splits
    start = tl.where(is_distant, split * SPLIT_TOKENS, boundary + (split - distant_splits) * SPLIT_TOKENS)
    stop = tl.minimum(start + SPLIT_TOKENS, tl.where(is_distant, boundary, length))

    # M=16 is the minimum dot tile. Only GROUP rows enter the output.
    q_row = tl.arange(0, 16)
    d = tl.arange(0, 128).to(tl.int64)
    half_d = tl.arange(0, 64).to(tl.int64)
    if is_distant:
        q_rows = batch * qg_batch + (head0 + q_row) * qg_head
        q = tl.load(QGroup + q_rows[:, None] + d[None, :] * qg_dim, q_row[:, None] < GROUP, other=0)
    else:
        q_rows = batch * qb_batch + (head0 + q_row) * qb_head
        q = tl.load(QBase + q_rows[:, None] + d[None, :] * qb_dim, q_row[:, None] < GROUP, other=0)

    maximum = tl.full((16,), float("-inf"), tl.float32)
    mass = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((16, 128), 0.0, tl.float32)

    for tile in tl.range(start, stop, BLOCK_N):
        rows = tile + tl.arange(0, BLOCK_N)
        valid = rows < stop
        pos = rows.to(tl.int64)
        k_row = batch * k_batch + kv_head * k_head + pos * k_seq
        v_row = batch * v_batch + kv_head * v_head + pos * v_seq
        k_row = tl.multiple_of(k_row, 8)
        v_row = tl.multiple_of(v_row, 8)
        k_lo = half_d[None, :]
        k_hi = k_lo + 64
        v_d = d[None, :]

        lo = tl.load(K + k_row[:, None] + k_lo, valid[:, None], other=0)
        hi = tl.load(K + k_row[:, None] + k_hi, valid[:, None], other=0)
        if is_distant:
            coeff = pos[:, None] * 64 + half_d[None, :]
            cos = tl.load(Cos + coeff, valid[:, None], other=0)
            sin = tl.load(Sin + coeff, valid[:, None], other=0)
            lo, hi = _rotate_halves(lo, hi, cos, sin)
        key = tl.join(lo, hi).permute(0, 2, 1).reshape(BLOCK_N, 128)

        score = tl.dot(q, tl.trans(key)) * scale_log2
        score = tl.where(valid[None, :], score, float("-inf"))
        new_max = tl.maximum(maximum, tl.max(score, axis=1))
        keep = tl.exp2(maximum - new_max)
        prob = tl.exp2(score - new_max[:, None])
        mass = mass * keep + tl.sum(prob, axis=1)

        value = tl.load(V + v_row[:, None] + v_d, valid[:, None], other=0)
        acc = tl.dot(_round_bf16(prob), value, acc * keep[:, None])
        maximum = new_max

    q_head = head0 + q_row
    partial = Partial + ((batch * (8 * GROUP) + q_head) * splits + split) * PARTIAL_WIDTH
    live = q_row < GROUP
    tl.store(partial[:, None] + d[None, :], acc, live[:, None])
    tl.store(partial + 128, maximum, live)
    tl.store(partial + 129, mass, live)


@triton.jit(do_not_specialize=("delta", "query_batch", "query_head"))
def _rotate_query(
    query, frequency, output, delta,
    query_batch, query_head, heads: tl.constexpr,
):
    batch_head = tl.program_id(0)
    batch = batch_head // heads
    head = batch_head % heads
    d = tl.arange(0, 64)
    base_offset = batch * query_batch + head * query_head
    a = tl.load(query + base_offset + d)
    b = tl.load(query + base_offset + d + 64)
    angle = delta.to(tl.float32) * tl.load(frequency + d).to(tl.float32)
    cos = _round_bf16(libdevice.cos(angle))
    sin = _round_bf16(libdevice.sin(angle))
    lo, hi = _rotate_halves(a, b, cos, sin)
    out_offset = batch_head * 128
    tl.store(output + out_offset + d, lo)
    tl.store(output + out_offset + d + 64, hi)

@triton.jit(do_not_specialize=("splits",))
def _merge_splits(
    Partial, Out, splits,
    PARTIAL_WIDTH: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
    partial = Partial + head * splits * PARTIAL_WIDTH
    maximum = tl.full((), float("-inf"), tl.float32)
    mass = tl.full((), 0.0, tl.float32)
    acc = tl.full(d.shape, 0.0, tl.float32)
    for tile in tl.range(0, splits, BLOCK_S):
        split_ids = tile + tl.arange(0, BLOCK_S)
        valid = split_ids < splits
        row = partial + split_ids.to(tl.int64) * PARTIAL_WIDTH
        m = tl.load(row + 128, valid, other=float("-inf"))
        l = tl.load(row + 129, valid, other=0.0)
        a = tl.load(row[:, None] + d[None, :], valid[:, None], other=0.0)
        new_max = tl.maximum(maximum, tl.max(m, axis=0))
        weight = tl.exp2(m - new_max)
        keep = tl.exp2(maximum - new_max)
        mass = mass * keep + tl.sum(weight * l, axis=0)
        acc = acc * keep + tl.sum(weight[:, None] * a, axis=0)
        maximum = new_max
    out = _round_bf16(tl.div_rn(acc, mass))
    tl.store(Out + head * 128 + d, out)


def _aligned_cache(tensor):
    return (
        tensor.stride(-1) == 1
        and tensor.data_ptr() % 16 == 0
        and all(stride > 0 and stride % 8 == 0 for stride in tensor.stride()[:3])
    )


def try_split_decode(q, k, v, coefficients, inv_freq, *, group_size, scale):
    """Return [B,1,Hq,128] attention for canonical unpadded decode, or None."""
    if (
        q.ndim != 4 or q.shape[0] not in (1, 2) or q.shape[1] not in (16, 32)
        or q.shape[2:] != (1, _HEAD_DIM)
        or k.ndim != 4 or k.shape[:2] != (q.shape[0], _KV_HEADS)
        or k.shape[-1] != _HEAD_DIM or v.shape != k.shape
        or coefficients is None or group_size <= 1
        or q.dtype != torch.bfloat16 or q.device.type != "cuda"
        or torch.cuda.get_device_capability(q.device) != (10, 0)
        or inv_freq.shape != (_HALF_DIM,) or inv_freq.dtype not in (torch.float32, torch.bfloat16)
        or inv_freq.device != q.device or not inv_freq.is_contiguous()
        or inv_freq.requires_grad or torch.compiler.is_compiling()
    ):
        return None

    length = k.shape[2]
    boundary = coefficients.cos.shape[0]
    if not 0 < boundary < length:
        return None
    for tensor in (q, k, v, coefficients.cos, coefficients.sin):
        if (
            tensor.device != q.device or tensor.dtype != q.dtype
            or tensor.layout != torch.strided or tensor.requires_grad
        ):
            return None
    if (
        q.stride(-1) != 1 or not _aligned_cache(k) or not _aligned_cache(v)
        or any(
            t.shape != (boundary, _HALF_DIM) or not t.is_contiguous()
            for t in (coefficients.cos, coefficients.sin)
        )
    ):
        return None

    batch, q_heads = q.shape[:2]
    position = length - 1
    distant_splits = triton.cdiv(boundary, _SPLIT_TOKENS)
    splits = distant_splits + triton.cdiv(length - boundary, _SPLIT_TOKENS)
    with torch.cuda.device(q.device):
        grouped = torch.empty((batch, q_heads, _HEAD_DIM), device=q.device, dtype=q.dtype)
        _rotate_query[(batch * q_heads,)](
            q, inv_freq, grouped, position // group_size - position, q.stride(0), q.stride(1),
            heads=q_heads, num_warps=1, enable_fp_fusion=False,
        )
        partial = torch.empty((batch, q_heads, splits, _PARTIAL_WIDTH), device=q.device, dtype=torch.float32)
        output = torch.empty((batch, 1, q_heads, _HEAD_DIM), device=q.device, dtype=q.dtype)
        _split_kv[(batch * _KV_HEADS, splits)](
            q, grouped, k, v, coefficients.cos, coefficients.sin, partial,
            length, boundary, distant_splits, splits, scale * _LOG2_E,
            q.stride(0), q.stride(1), q.stride(3), *grouped.stride(), *k.stride()[:3], *v.stride()[:3],
            GROUP=q_heads // _KV_HEADS, BLOCK_N=_BLOCK_N, SPLIT_TOKENS=_SPLIT_TOKENS,
            PARTIAL_WIDTH=_PARTIAL_WIDTH, num_warps=2, num_stages=1, enable_fp_fusion=False,
        )
        _merge_splits[(4, batch * q_heads)](
            partial, output, splits,
            PARTIAL_WIDTH=_PARTIAL_WIDTH, BLOCK_S=16, BLOCK_D=32,
            num_warps=4, enable_fp_fusion=False,
        )
    return output

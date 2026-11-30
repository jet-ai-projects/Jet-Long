# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-launch FP32-weighted branch merge producing contiguous BSHD."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge(
    near, far, lse_near, lse_far, out,
    q_len, prefix,
    nb, ns, nh, fb, fs, fh,
    lnb, lnh, lns, lfb, lfh, lfs,
    heads: tl.constexpr, dim: tl.constexpr, rows: tl.constexpr, inplace: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    seq = row // heads
    if inplace:
        far_seq = seq
        seq += prefix
        has_far = seq < q_len
    else:
        far_seq = tl.maximum(seq - prefix, 0)
        has_far = (seq < q_len) & (seq >= prefix)
    head = row % heads
    feature = tl.arange(0, dim)
    valid = seq < q_len

    ln = tl.load(lse_near + batch * lnb + head * lnh + seq * lns, has_far, other=0)
    lf = tl.load(lse_far + batch * lfb + head * lfh + far_seq * lfs, has_far, other=0)
    n = tl.load(
        near + (batch * nb + seq * ns + head * nh)[:, None] + feature[None, :],
        valid[:, None], other=0,
    )
    f = tl.load(
        far + (batch * fb + far_seq * fs + head * fh)[:, None] + feature[None, :],
        has_far[:, None], other=0,
    ).to(tl.float32)

    # One exponential of a nonpositive difference, equivalent to subtracting max(LSE).
    near_is_larger = ln >= lf
    ratio = tl.exp(-tl.abs(ln - lf))
    inv = 1.0 / (1.0 + ratio)
    small = ratio * inv
    wn = tl.where(near_is_larger, inv, small)
    wf = tl.where(near_is_larger, small, inv)
    merged = tl.fma(wf[:, None], f, wn[:, None] * n.to(tl.float32)).to(n.dtype)
    if not inplace:
        merged = tl.where(has_far[:, None], merged, n)

    offset = ((batch * q_len + seq) * heads + head)[:, None] * dim
    tl.store(out + offset + feature[None, :], merged, valid[:, None])


def merge_contiguous(out_near, lse_near, out_far, lse_far, prefix):
    batch, q_len, heads, dim = out_near.shape
    inplace = out_near.is_contiguous()
    out = out_near if inplace else torch.empty(
        out_near.shape, dtype=out_near.dtype, device=out_near.device,
    )
    if out_near.stride(-1) != 1 or out_far.stride(-1) != 1:
        raise ValueError("branch output last strides must be one")
    rows = 8
    active = q_len - prefix if inplace else q_len
    with torch.cuda.device(out.device):
        _merge[(triton.cdiv(active * heads, rows), batch)](
            out_near, out_far, lse_near, lse_far, out, q_len, prefix,
            *out_near.stride()[:3], *out_far.stride()[:3], *lse_near.stride(), *lse_far.stride(),
            heads, dim, rows, inplace, num_warps=4, enable_fp_fusion=False,
        )
    return out

# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

import math

import torch

from jetlm.kernels.cute_decode_sm90 import (
    _SUPPORTED_CUTE_DTYPES,
    _ensure_fa4_importable,
    _get_device_arch,
    _require_contiguous,
)
from jetlm.kernels.merge_fused import merge2_bshd


_BLOCK_SPARSE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}


def _make_mask_mod(base_seqlen_q: int, base_seqlen_k: int, seqstart_q: int, window_size_left: int):
    base_seqlen_q = int(base_seqlen_q)
    base_seqlen_k = int(base_seqlen_k)
    seqstart_q = int(seqstart_q)
    window_size_left = int(window_size_left)

    def mask_mod(batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        del batch_idx, head_idx, seqlen_info, aux_tensors
        q_abs_local = q_idx + seqstart_q
        q_abs_dist = q_idx + seqstart_q - base_seqlen_q
        local_keep = (
            (q_idx < base_seqlen_q)
            & (kv_idx < base_seqlen_k)
            & (kv_idx <= q_abs_local)
            & (kv_idx >= q_abs_local - window_size_left)
        )
        dist_keep = (
            (q_idx >= base_seqlen_q)
            & (kv_idx >= base_seqlen_k)
            & (kv_idx - base_seqlen_k <= q_abs_dist)
            & (kv_idx - base_seqlen_k < q_abs_dist - window_size_left)
        )
        return local_keep | dist_keep

    mask_mod.use_fast_sampling = True
    return mask_mod


def _get_block_sparse_tensors(
    seqlen_q: int,
    seqlen_k: int,
    seqstart_q: int,
    window_size_left: int,
    tile_m: int,
    tile_n: int,
    device: torch.device,
):
    key = (
        int(seqlen_q),
        int(seqlen_k),
        int(seqstart_q),
        int(window_size_left),
        int(tile_m),
        int(tile_n),
        device.type,
        device.index,
    )
    cached = _BLOCK_SPARSE_CACHE.get(key)
    if cached is not None:
        return cached

    from flash_attn.cute.compute_block_sparsity import compute_block_sparsity

    mask_mod = _make_mask_mod(seqlen_q, seqlen_k, seqstart_q, window_size_left)
    # All rows in the batch use the same query offset and the mask ignores head.
    # FA4 broadcasts these dimensions and can use packed GQA with a singleton head.
    _, sparse_tensors = compute_block_sparsity(
        tile_m=tile_m,
        tile_n=tile_n,
        batch_size=1,
        num_heads=1,
        seqlen_q=2 * seqlen_q,
        seqlen_k=2 * seqlen_k,
        mask_mod=mask_mod,
        aux_tensors=None,
        device=device,
        compute_full_blocks=True,
        use_fast_sampling=True,
    )
    cached = (
        sparse_tensors.full_block_cnt,
        sparse_tensors.full_block_idx,
        sparse_tensors.mask_block_cnt,
        sparse_tensors.mask_block_idx,
    )
    _BLOCK_SPARSE_CACHE[key] = cached
    return cached


def _native_prefill(
    q_base: torch.Tensor,
    q_group: torch.Tensor,
    k_base: torch.Tensor,
    k_group: torch.Tensor,
    value: torch.Tensor,
    *,
    window_size_left: int,
    softmax_scale: float,
    deterministic: bool,
    heads_per_kv: int,
):
    from flash_attn.cute.interface import _flash_attn_fwd, flash_attn_func

    seqlen_q = q_base.shape[1]
    seqlen_k = k_base.shape[1]
    pack_gqa = heads_per_kv > 1
    out_near, lse_near = flash_attn_func(
        q_base, k_base, value,
        window_size=(min(window_size_left, seqlen_k - 1), 0),
        softmax_scale=softmax_scale,
        pack_gqa=pack_gqa,
        deterministic=deterministic,
        return_lse=True,
    )
    # With right alignment the strict distant bound is q_idx + distant_k - Q.
    distant_k = seqlen_k - window_size_left - 1
    if distant_k <= 0:
        return out_near, lse_near

    # FA4 b10 SM90 enters the dense mainloop even for a fully masked Q tile.
    # Omit complete empty tiles and preserve the causal diagonal by slicing Q.
    # Partially masked first tiles still have at least one valid K block.
    rows_per_tile = 128 // heads_per_kv
    empty_rows = max(0, seqlen_q - distant_k)
    skip = empty_rows // rows_per_tile * rows_per_tile
    k_distant = k_group[:, :distant_k]
    v_distant = value[:, :distant_k]
    if skip:
        out_dist = torch.empty_like(out_near)
        lse_dist = torch.empty_like(lse_near)
        out_dist[:, :skip].zero_()
        lse_dist[..., :skip].fill_(-math.inf)
        # Write the live suffix directly into the merge layout, including B2 strides.
        _flash_attn_fwd(
            q_group[:, skip:], k_distant, v_distant,
            causal=True, softmax_scale=softmax_scale, pack_gqa=pack_gqa, return_lse=True,
            out=out_dist[:, skip:], lse=lse_dist[..., skip:],
        )
    else:
        out_dist, lse_dist = flash_attn_func(
            q_group, k_distant, v_distant,
            causal=True, softmax_scale=softmax_scale, pack_gqa=pack_gqa,
            deterministic=deterministic, return_lse=True,
        )
    return merge2_bshd(out_near, lse_near, out_dist, lse_dist), torch.logaddexp(lse_near, lse_dist)


def fa4_cute_prefill_sm90_jetlong_fused(
    q_base: torch.Tensor,
    q_group: torch.Tensor,
    k_base: torch.Tensor,
    k_group: torch.Tensor,
    value: torch.Tensor,
    *,
    seqstart_q: torch.Tensor,
    seqstart_q_scalar: int | None = None,
    window_size_left: int,
    softmax_scale: float | None = None,
    tile_m: int = 128,
    tile_n: int = 128,
    seqused_q: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    inv_freq: torch.Tensor | None = None,
    group_size: int | None = None,
    num_stages: int | None = None,
    deterministic: bool = False,
):
    op = "fa4_cute_prefill_sm90_jetlong_fused"
    unsupported = {
        "seqused_q": seqused_q,
        "seqused_k": seqused_k,
        "inv_freq": inv_freq,
        "group_size": group_size,
        "num_stages": num_stages,
    }
    used_unsupported = [name for name, value in unsupported.items() if value is not None]
    if used_unsupported:
        raise ValueError(
            f"{op}: unsupported metadata arguments for dense CuTe prefill: {', '.join(used_unsupported)}"
        )
    if not all(t.is_cuda for t in (q_base, q_group, k_base, k_group, value, seqstart_q)):
        raise ValueError(f"{op} requires CUDA tensors")
    if _get_device_arch() != 90:
        raise RuntimeError(f"{op} requires SM90/H100")
    if not all(t.dim() == 4 for t in (q_base, q_group, k_base, k_group, value)):
        raise ValueError(f"{op} expects rank-4 BSHD tensors")
    if q_base.dtype not in _SUPPORTED_CUTE_DTYPES:
        raise ValueError(f"{op}: q_base must have dtype torch.float16 or torch.bfloat16, got {q_base.dtype}")
    if not all(t.dtype == q_base.dtype for t in (q_group, k_base, k_group, value)):
        raise ValueError(f"{op}: Q/K/V tensors must share dtype")
    if not all(t.device == q_base.device for t in (q_group, k_base, k_group, value, seqstart_q)):
        raise ValueError(f"{op}: all tensors must be on the same CUDA device")
    for name, tensor in (
        ("q_base", q_base),
        ("q_group", q_group),
        ("k_base", k_base),
        ("k_group", k_group),
        ("value", value),
    ):
        _require_contiguous(op, name, tensor)
    if q_base.shape != q_group.shape:
        raise ValueError(f"{op}: q_base and q_group must share shape")
    if k_base.shape != k_group.shape or k_base.shape != value.shape:
        raise ValueError(f"{op}: k_base, k_group, and value must share shape")
    if q_base.shape[0] != k_base.shape[0] or q_base.shape[3] != k_base.shape[3]:
        raise ValueError(f"{op}: Q/K batch and head-dim must match")
    if q_base.shape[2] % k_base.shape[2] != 0:
        raise ValueError(f"{op}: q heads must be divisible by kv heads")
    if seqstart_q.dtype != torch.int32 or seqstart_q.dim() != 1 or seqstart_q.shape[0] != q_base.shape[0]:
        raise ValueError(f"{op}: seqstart_q must be int32 with shape (batch,)")
    if tile_m <= 0 or tile_n <= 0:
        raise ValueError(f"{op}: tile_m and tile_n must be positive")

    _ensure_fa4_importable(None)
    from flash_attn.cute.interface import flash_attn_func

    seqlen_q = q_base.shape[1]
    seqlen_k = k_base.shape[1]
    if seqstart_q_scalar is None:
        seqstart_vals = tuple(int(x) for x in seqstart_q.detach().cpu().tolist())
        if len(set(seqstart_vals)) != 1:
            raise ValueError("prefill CuTe fastpath requires uniform seqstart_q across batch")
        seqstart_scalar = seqstart_vals[0]
    else:
        seqstart_scalar = int(seqstart_q_scalar)

    softmax_scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(q_base.shape[-1])
    window_size_left = int(window_size_left)
    heads_per_kv = q_base.shape[2] // k_base.shape[2]
    qkv = (q_base, q_group, k_base, k_group, value)
    if (
        (tile_m, tile_n) == (128, 128)
        and q_base.shape[-1] == 128
        and heads_per_kv in (1, 2, 4)
        and 0 < seqlen_q <= seqlen_k
        and seqstart_scalar == seqlen_k - seqlen_q
        and window_size_left >= 0
        and math.isfinite(softmax_scale)
        and softmax_scale > 0
        and all(t.data_ptr() % 16 == 0 for t in qkv)
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in qkv))
    ):
        return _native_prefill(
            *qkv,
            window_size_left=window_size_left,
            softmax_scale=softmax_scale,
            deterministic=deterministic,
            heads_per_kv=heads_per_kv,
        )

    q_packed = torch.cat((q_base, q_group), dim=1).contiguous()
    k_packed = torch.cat((k_base, k_group), dim=1).contiguous()
    v_packed = torch.cat((value, value), dim=1).contiguous()

    full_block_cnt, full_block_idx, mask_block_cnt, mask_block_idx = _get_block_sparse_tensors(
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        seqstart_q=seqstart_scalar,
        window_size_left=window_size_left,
        tile_m=tile_m,
        tile_n=tile_n,
        device=q_base.device,
    )
    out_packed, lse_packed = flash_attn_func(
        q_packed,
        k_packed,
        v_packed,
        softmax_scale=softmax_scale,
        causal=False,
        deterministic=deterministic,
        mask_mod=_make_mask_mod(seqlen_q, seqlen_k, seqstart_scalar, window_size_left),
        full_block_cnt=full_block_cnt,
        full_block_idx=full_block_idx,
        mask_block_cnt=mask_block_cnt,
        mask_block_idx=mask_block_idx,
        block_size=(tile_m, tile_n),
        return_lse=True,
    )
    out = merge2_bshd(
        out_packed[:, :seqlen_q],
        lse_packed[:, :, :seqlen_q],
        out_packed[:, seqlen_q:],
        lse_packed[:, :, seqlen_q:],
    )
    lse = torch.logaddexp(lse_packed[:, :, :seqlen_q], lse_packed[:, :, seqlen_q:])
    return out, lse

# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward-scoped distant-key correction for ordinary Jet-Long BF16 decode."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


_HALF_WIDTH = 64
_KV_HEADS = 8
_ROWS = 8
_STRIDE_UNIT = 8
_RUNTIME_SCALARS = (
    "num_keys", "key_batch", "key_head", "key_seq", "out_batch", "out_head", "out_seq",
)


@dataclass(frozen=True)
class DecodeKeyCoefficients:
    """Half-width BF16 tables shared by all layers of one decode forward."""

    cos: torch.Tensor
    sin: torch.Tensor


def _make_coefficients(
    inv_freq: torch.Tensor, num_keys: int, group_size: int,
) -> DecodeKeyCoefficients:
    positions = torch.arange(num_keys, device=inv_freq.device, dtype=torch.float32)
    delta = torch.floor(positions / group_size) - positions
    angles = delta[:, None] * inv_freq.float()[None, :]
    # The eager helper duplicates angles before taking cosine and sine.
    return DecodeKeyCoefficients(angles.cos().bfloat16(), angles.sin().bfloat16())


def prepare_decode_key_coefficients(
    inv_freq: torch.Tensor,
    *,
    context_length: int,
    position: int,
    group_size: int,
    has_padding: bool,
    window: int = 32768,
    near_window: int = 2048,
) -> DecodeKeyCoefficients | None:
    """Prepare one table for an unpadded, canonical, single-token decode forward.

    The caller establishes the decode mode and padding status from the model
    inputs and supplies the current scalar metadata. Keep the result local to
    this forward. A None result selects the model's existing correction path.
    """
    if (
        has_padding
        or window <= 0
        or near_window < 0
        or context_length <= window
        or position != context_length - 1
        or position <= near_window
        or group_size != (context_length + window - 1) // window
        or inv_freq.shape != (_HALF_WIDTH,)
        or inv_freq.dtype not in (torch.float32, torch.bfloat16)
        or inv_freq.requires_grad
        or inv_freq.device.type != "cuda"
        or torch.cuda.get_device_capability(inv_freq.device) != (10, 0)
    ):
        return None
    return _make_coefficients(inv_freq, position - near_window, group_size)


@triton.jit(do_not_specialize=_RUNTIME_SCALARS)
def _rotate_distant_keys_kernel(
    keys, cos, sin, output,
    num_keys, key_batch, key_head, key_seq, out_batch, out_head, out_seq,
    rows_per_block: tl.constexpr, half_width: tl.constexpr,
    kv_heads: tl.constexpr, stride_unit: tl.constexpr,
):
    rows = tl.program_id(0) * rows_per_block + tl.arange(0, rows_per_block)
    batch_head = tl.program_id(1)
    batch = (batch_head // kv_heads).to(tl.int64)
    head = (batch_head % kv_heads).to(tl.int64)
    channels = tl.arange(0, half_width)
    mask = rows[:, None] < num_keys

    # Strides are passed in groups of eight BF16 elements so channel loads and
    # stores stay vectorizable without specializing on the actual strides.
    key_rows = (batch * key_batch + head * key_head + rows.to(tl.int64) * key_seq) * stride_unit
    key_offsets = key_rows[:, None] + channels[None, :]
    coeff_offsets = rows.to(tl.int64)[:, None] * half_width + channels[None, :]
    lo = tl.load(keys + key_offsets, mask, other=0).to(tl.float32)
    hi = tl.load(keys + key_offsets + half_width, mask, other=0).to(tl.float32)
    c = tl.load(cos + coeff_offsets, mask, other=0).to(tl.float32)
    s = tl.load(sin + coeff_offsets, mask, other=0).to(tl.float32)

    lo_cos = (lo * c).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    hi_cos = (hi * c).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    neg_hi_sin = (-hi * s).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    lo_sin = (lo * s).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    out_lo = (lo_cos + neg_hi_sin).to(tl.bfloat16, fp_downcast_rounding="rtne")
    out_hi = (hi_cos + lo_sin).to(tl.bfloat16, fp_downcast_rounding="rtne")

    out_rows = (batch * out_batch + head * out_head + rows.to(tl.int64) * out_seq) * stride_unit
    out_offsets = out_rows[:, None] + channels[None, :]
    tl.store(output + out_offsets, out_lo, mask)
    tl.store(output + out_offsets + half_width, out_hi, mask)


def try_rotate_distant_keys(
    keys: torch.Tensor, coefficients: DecodeKeyCoefficients | None,
) -> torch.Tensor | None:
    """Rotate a [B,8,K,128] prefix view or request the original layer path."""
    if (
        coefficients is None
        or keys.ndim != 4
        or not 0 < keys.shape[0] * _KV_HEADS <= 65_535
        or keys.shape[1] != _KV_HEADS
        or keys.shape[2] != coefficients.cos.shape[0]
        or keys.shape[2] == 0
        or keys.shape[3] != 2 * _HALF_WIDTH
        or keys.dtype != torch.bfloat16
        or keys.device.type != "cuda"
        or keys.device != coefficients.cos.device
        or keys.layout != torch.strided
        or keys.requires_grad
        or keys.is_neg()
        or keys.stride(-1) != 1
        or keys.storage_offset() % _STRIDE_UNIT != 0
    ):
        return None
    key_strides = keys.stride()[:3]
    if any(stride <= 0 or stride % _STRIDE_UNIT != 0 for stride in key_strides):
        return None

    output = torch.empty_like(keys)
    num_keys = keys.shape[2]
    grid = (triton.cdiv(num_keys, _ROWS), keys.shape[0] * _KV_HEADS)
    with torch.cuda.device(keys.device):
        _rotate_distant_keys_kernel[grid](
            keys, coefficients.cos, coefficients.sin, output, num_keys,
            *(stride // _STRIDE_UNIT for stride in key_strides),
            *(stride // _STRIDE_UNIT for stride in output.stride()[:3]),
            rows_per_block=_ROWS, half_width=_HALF_WIDTH, kv_heads=_KV_HEADS,
            stride_unit=_STRIDE_UNIT, num_warps=4, enable_fp_fusion=False,
        )
    return output

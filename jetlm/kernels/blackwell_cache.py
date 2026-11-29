# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded time-major backing for full-attention Blackwell decode."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch
from transformers.cache_utils import DynamicLayer
import triton
import triton.language as tl


_HEADS = 8
_WIDTH = 128
_RESERVE = 32
_SEGMENT_BYTES = 2 * 1024**2
_cuda_device = ContextVar("append_cuda_device", default=None)


@lru_cache(maxsize=None)
def _is_sm100(device):
    return torch.cuda.get_device_capability(device) == (10, 0)


@contextmanager
def append_cuda(device):
    """Set the launch policy once for an eager, single-device model forward."""
    allowed = (
        device.type == "cuda"
        and torch.cuda.current_device() == device.index
        and not torch.cuda.is_current_stream_capturing()
        and _is_sm100(device)
    )
    token = _cuda_device.set(device if allowed else None)
    try:
        yield allowed
    finally:
        _cuda_device.reset(token)


def capacity_for(length, batch):
    rows_per_segment = _SEGMENT_BYTES // (batch * _HEADS * _WIDTH * 2)
    return triton.cdiv(length + _RESERVE, rows_per_segment) * rows_per_segment


@triton.jit(do_not_specialize=(
    "key_batch", "key_head", "value_batch", "value_head", "capacity", "position",
))
def _append_rows(
    keys, values, key_buffer, value_buffer,
    key_batch, key_head, value_batch, value_head, capacity, position,
    heads: tl.constexpr, width: tl.constexpr,
):
    head = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    channel = tl.arange(0, width)
    dst = ((batch * capacity + position) * heads + head) * width + channel
    if tl.program_id(2) == 0:
        row = tl.load(keys + batch * key_batch + head * key_head + channel)
        tl.store(key_buffer + dst, row)
    else:
        row = tl.load(values + batch * value_batch + head * value_head + channel)
        tl.store(value_buffer + dst, row)


def _copy_tail(keys, values, buffers, start, stop):
    if keys.is_cuda and stop == start + 1:
        kb, kh, _, kd = keys.stride()
        vb, vh, _, vd = values.stride()
        if kd == vd == 1 and not (keys.is_neg() or values.is_neg()):
            _append_rows[(_HEADS, keys.size(0), 2)](
                keys, values, *buffers, kb, kh, vb, vh, buffers[0].size(1), start,
                heads=_HEADS, width=_WIDTH, num_warps=1,
            )
            return
    for backing, states in zip(buffers, (keys, values)):
        backing.narrow(1, start, stop - start).copy_(states.transpose(1, 2))


def _logical(backing, stop):
    batch, capacity, heads, width = backing.shape
    row = heads * width
    prefix = backing.as_strided((batch, heads, stop, width), (capacity * row, width, row, 1))
    # Reset preserves the current public tensor objects. A detached view can
    # change storage without retaining the entire old backing via its base.
    return prefix if prefix._base is None else prefix.detach()


class AppendOnlyLayer(DynamicLayer):
    """Publish read-only BHSD prefixes and keep writable BSHD capacity private."""

    def __init__(self, *, allow_cpu=False):
        super().__init__()
        self._allow_cpu = allow_cpu
        self._offloaded = False
        self._buffers = None
        self._shared_prefix = False

    @property
    def capacity(self):
        return 0 if self._buffers is None else self._buffers[0].size(1)

    def _release_buffers(self):
        self._buffers = None
        self._shared_prefix = False

    def _can_append(self, keys, values):
        device, shape = keys.device, keys.shape
        if (
            self._offloaded
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or keys.requires_grad or values.requires_grad
            or len(shape) != 4 or shape[0] not in (1, 2)
            or shape[1] != _HEADS or shape[2] == 0 or shape[3] != _WIDTH
            or keys.dtype != torch.bfloat16 or values.dtype != keys.dtype
            or values.shape != shape or values.device != device
            or keys.layout != torch.strided or values.layout != torch.strided
        ):
            return False
        if device.type == "cuda":
            if device != _cuda_device.get():
                return False
        elif device.type != "cpu" or not self._allow_cpu:
            return False
        if not self.is_initialized:
            return True
        if self._buffers is not None:
            return self.keys.size(0) == shape[0] and self.keys.device == device
        return (
            self.keys.dtype == self.values.dtype == keys.dtype
            and self.keys.device == self.values.device == device
            and self.keys.layout == self.values.layout == torch.strided
            and self.keys.shape == self.values.shape
            and not (self.keys.requires_grad or self.values.requires_grad)
            and (self.keys.shape == (0,) or (
                self.keys.ndim == 4
                and self.keys.shape[:2] == shape[:2]
                and self.keys.shape[-1] == shape[-1]
            ))
        )

    def _stock_update(self, keys, values, cache_kwargs):
        previous = self.keys, self.values, self.is_initialized
        try:
            result = super().update(keys, values, cache_kwargs)
        except Exception:
            # DynamicLayer assigns K before attempting V.
            self.keys, self.values, self.is_initialized = previous
            raise
        self._release_buffers()
        return result

    def update(self, key_states, value_states, cache_kwargs=None):
        if not self._can_append(key_states, value_states):
            return self._stock_update(key_states, value_states, cache_kwargs)

        buffers = self._buffers
        start = self.get_seq_length() if buffers is None else self.keys.size(2)
        stop = start + key_states.size(2)
        if stop > self.capacity or (
            buffers[0].is_inference() and not torch.is_inference_mode_enabled()
        ):
            capacity = capacity_for(stop, key_states.size(0))
            shape = (key_states.size(0), capacity, _HEADS, _WIDTH)
            buffers = key_states.new_empty(shape), value_states.new_empty(shape)
            if start:
                buffers[0].narrow(1, 0, start).copy_(self.keys.transpose(1, 2))
                buffers[1].narrow(1, 0, start).copy_(self.values.transpose(1, 2))

        # A retry after an exception rewrites the unpublished tail. On CUDA,
        # writes and subsequent consumers are ordered on the caller's stream.
        _copy_tail(key_states, value_states, buffers, start, stop)
        keys, values = _logical(buffers[0], stop), _logical(buffers[1], stop)
        self.keys, self.values = keys, values
        self._buffers = buffers
        self._shared_prefix = True
        if not self.is_initialized:
            self.dtype, self.device = key_states.dtype, key_states.device
            self.is_initialized = True
        return keys, values

    def crop(self, max_length):
        previous = self.keys
        super().crop(max_length)
        if self.keys is not previous and self._shared_prefix:
            # Earlier outputs can still expose the discarded tail.
            self.keys, self.values = self.keys.detach(), self.values.detach()
            self._buffers = None

    def reorder_cache(self, beam_idx):
        previous = self.keys
        super().reorder_cache(beam_idx)
        if self.keys is not previous:
            self._release_buffers()

    def batch_select_indices(self, indices):
        previous = self.keys
        super().batch_select_indices(indices)
        if self.keys is not previous:
            self._release_buffers()

    def batch_repeat_interleave(self, repeats):
        previous = self.keys
        super().batch_repeat_interleave(repeats)
        if self.keys is not previous:
            self._release_buffers()

    def reset(self):
        if self._shared_prefix:
            # Keep HF's current tensor identities and length, and leave earlier
            # views on their original storage.
            with torch.inference_mode():
                keys, values = torch.zeros_like(self.keys), torch.zeros_like(self.values)
                self.keys.set_(keys)
                self.values.set_(values)
        else:
            super().reset()
        self._release_buffers()

    def offload(self):
        previous = self.keys
        super().offload()
        if self._shared_prefix and self.keys is previous:
            self.keys, self.values = self.keys.clone(), self.values.clone()
        self._release_buffers()
        self._offloaded = True


def use_append_only_layers(cache):
    """Upgrade standard full-attention layers on the same DynamicCache."""
    layers = cache.layers
    if layers and type(layers[0]) is AppendOnlyLayer:
        return
    if cache.layer_class_to_replicate not in (None, DynamicLayer):
        return
    if any(type(layer) is not DynamicLayer for layer in layers):
        return
    if cache.layer_class_to_replicate is DynamicLayer:
        cache.layer_class_to_replicate = AppendOnlyLayer
    for i, old in enumerate(layers):
        new = AppendOnlyLayer()
        if old.is_initialized:
            new.dtype, new.device = old.dtype, old.device
            new.keys, new.values = old.keys, old.values
            new.is_initialized = True
        layers[i] = new


@contextmanager
def append_model_forward(cache, device):
    with append_cuda(device) as allowed:
        if allowed:
            use_append_only_layers(cache)
        yield

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
from dataclasses import dataclass, field, fields, replace
from functools import cached_property

import torch

from transformers.cache_utils import Cache, DynamicCache, DynamicLayer, StaticCache


@dataclass(frozen=True)
class JetLongRotarySpan:
    end: int
    inv_freq: torch.Tensor
    attention_scaling: float


@dataclass(frozen=True)
class JetLongContext:
    """Per-forward metadata shared by the full-attention layers of a decoder.

    Positions hold native RoPE ids. Relative positions have the first valid position in each sequence subtracted
    before grouping. Ordinals count valid tokens for selecting the local window, independent of the RoPE ids and
    storage indices. Segment ids keep packed sequences isolated.
    """

    active: bool
    near_window: int
    q_positions: torch.Tensor
    k_positions: torch.Tensor
    q_relative_positions: torch.Tensor
    k_relative_positions: torch.Tensor
    q_ordinals: torch.Tensor
    k_ordinals: torch.Tensor
    q_segments: torch.Tensor
    k_segments: torch.Tensor
    q_valid: torch.Tensor
    k_valid: torch.Tensor
    group_size: torch.Tensor
    group_per_row: torch.Tensor | None
    varying_group_ids: tuple[int, ...]
    is_unpadded: bool
    is_packed: bool
    inv_freq: torch.Tensor
    rotary_layout: str
    mask_override: torch.Tensor | None
    axis_assignment: torch.Tensor | None
    attention_scaling: float
    _rotary_spans: tuple[JetLongRotarySpan, ...]
    static_capacity: int | None = None
    static_cursor: torch.Tensor | None = None
    per_query_groups: bool = False
    key_group_size: torch.Tensor | None = None
    paged_key_start: torch.Tensor | None = None
    paged_key_end: torch.Tensor | None = None
    paged_key_inv_freq: torch.Tensor | None = None
    paged_key_gain: torch.Tensor | None = None
    padding_input: torch.Tensor | None = None
    # Keep per-forward memoization local to this metadata and let Dynamo trace dictionary updates.
    _phase_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _device_copies: dict[torch.device, "JetLongContext"] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @property
    def key_rotary_spans(self) -> tuple[JetLongRotarySpan, ...]:
        """Rotary history is needed to correct keys only when the native basis changed."""
        return self._rotary_spans if len(self._rotary_spans) > 1 else ()

    @cached_property
    def valid_indices(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...] | None:
        """Physical indices of valid query and key tokens for each row of a padded batch."""
        if not self.active or self.is_unpadded or self.is_packed or self.mask_override is not None:
            return None
        return tuple(
            (query.nonzero(as_tuple=True)[0], key.nonzero(as_tuple=True)[0])
            for query, key in zip(self.q_valid, self.k_valid)
        )

    def to(self, device: torch.device) -> "JetLongContext":
        """Place the shared metadata on the attention layer's device."""
        if (
            self.q_positions.device == device
            and self.inv_freq.device == device
            and (self.mask_override is None or self.mask_override.device == device)
            and (self.axis_assignment is None or self.axis_assignment.device == device)
        ):
            return self
        if device in self._device_copies:
            return self._device_copies[device]
        moved = replace(
            self,
            _rotary_spans=tuple(replace(span, inv_freq=span.inv_freq.to(device)) for span in self._rotary_spans),
            **{
                field.name: tensor.to(device)
                for field in fields(self)
                if isinstance(tensor := getattr(self, field.name), torch.Tensor)
            },
        )
        if (valid_indices := self.__dict__.get("valid_indices")) is not None:
            moved.__dict__["valid_indices"] = tuple((query.to(device), key.to(device)) for query, key in valid_indices)
        self._device_copies[device] = moved
        return moved


@dataclass(frozen=True)
class _PositionHistory:
    positions: torch.Tensor
    validity: torch.Tensor | None
    rotary_spans: tuple[JetLongRotarySpan, ...]
    length: int
    storage_address: int | None = None
    canonical_origin: tuple[torch.device, int] | None = None


def _first_full_key(cache: Cache) -> torch.Tensor | None:
    for layer in cache.layers:
        if not layer.is_sliding and layer.is_initialized:
            return layer.keys
    return None


def _cache_address(cache: Cache) -> int | None:
    key = _first_full_key(cache)
    return key.untyped_storage().data_ptr() if key is not None else None


def jetlong_cache_length(cache: Cache | None):
    if cache is None:
        return 0
    if not isinstance(cache, StaticCache):
        return cache.get_seq_length()

    # Transformers 5.3 counts nonzero rows of the first key head. Padding may
    # have all-zero keys while still consuming a physical cache slot.
    full_layer = next((i for i, layer in enumerate(cache.layers) if not layer.is_sliding), 0)
    occupied = int(cache.get_seq_length(full_layer))
    history = getattr(cache, "_jetlong_position_history", None)
    if history is not None:
        layer = cache.layers[full_layer]
        if occupied or (layer.is_initialized and bool(layer.keys[..., :history.length, :].any())):
            return max(occupied, history.length)
    return occupied


def _reordered_positions(history, slots, ordinals, past_length):
    """Recover conventional positions after a native beam transform."""
    positions = history.positions[..., :past_length]
    previous_slots = torch.arange(positions.shape[-1], device=positions.device)
    validity = history.validity
    if validity is None:
        if bool((positions == previous_slots).all()):
            return slots[..., :past_length]
    else:
        validity = validity[..., :past_length]
        previous_ordinals = (validity.cumsum(dim=-1) - 1).clamp_min_(0)
        if bool(((positions == previous_ordinals) | ~validity).all()):
            return ordinals[..., :past_length]
        if bool(((positions == previous_slots) | ~validity).all()):
            return slots[..., :past_length]
    raise ValueError("Explicit nonconsecutive Jet-Long positions need the original cache row order.")


def _cached_rotary_spans(history, past_length, key_length, inv_freq, attention_scaling):
    if not past_length:
        return (JetLongRotarySpan(key_length, inv_freq.detach().clone(), attention_scaling),)
    if history is None or not history.rotary_spans or history.length < past_length:
        raise ValueError("Jet-Long needs the original rotary basis of cached keys. Start with a fresh cache.")
    spans = []
    for span in history.rotary_spans:
        spans.append(replace(span, end=min(span.end, past_length), inv_freq=span.inv_freq.to(inv_freq.device)))
        if span.end >= past_length:
            break
    if spans[-1].attention_scaling == attention_scaling and torch.equal(spans[-1].inv_freq, inv_freq):
        spans[-1] = replace(spans[-1], end=key_length)
    else:
        spans.append(JetLongRotarySpan(key_length, inv_freq.detach().clone(), attention_scaling))
    return tuple(spans)


def prepare_jetlong_context(
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache: Cache | None,
    *,
    batch_size: int,
    window: int,
    near_window: int,
    inv_freq: torch.Tensor,
    rope_type: str,
    attention_scaling: float,
    group: int,
    cache_position: torch.Tensor | None = None,
) -> tuple[JetLongContext | None, _PositionHistory | None]:
    """Prepare standalone Qwen3 metadata while preserving its original group schedule."""
    if group == 1 and cache is None:
        return None, None
    device = position_ids.device
    query_positions = position_ids.to(dtype=torch.long).expand(batch_size, -1)
    query_length = query_positions.shape[-1]
    past_length = (
        int(cache_position[0]) if cache_position is not None and isinstance(cache, StaticCache)
        else int(jetlong_cache_length(cache))
    )
    key_length = past_length + query_length
    static_capacity = None
    if isinstance(cache, StaticCache):
        full_layer = next((i for i, layer in enumerate(cache.layers) if not layer.is_sliding), 0)
        static_capacity = cache.get_max_cache_shape(full_layer)
    history = getattr(cache, "_jetlong_position_history", None) if past_length else None
    unpadded = attention_mask is None or attention_mask.ndim == 4
    lengths = (key_length, static_capacity)
    mask_override = None
    if attention_mask is not None:
        if attention_mask.shape[0] not in (1, batch_size) or attention_mask.shape[-1] not in (*lengths, 1):
            raise ValueError("Jet-Long expects an attention mask spanning the logical or static cache.")
        if attention_mask.ndim == 4:
            mask_override = attention_mask[..., :key_length]
        elif attention_mask.ndim != 2 or attention_mask.shape[-1] not in lengths:
            raise ValueError("Jet-Long expects a 2D padding mask or a 4D visibility mask.")

    # A 2D mask accompanies ordinary generation and describes the current row
    # order even after the native cache has been reordered or repeated.
    indices = torch.arange(key_length, device=device).expand(batch_size, -1)
    if attention_mask is not None and attention_mask.ndim == 2:
        valid = attention_mask[..., :key_length].to(device=device, dtype=torch.bool).expand(batch_size, -1)
        unpadded = bool(valid.all())
        ordinals = indices if unpadded else (valid.cumsum(dim=-1) - 1).clamp_min_(0)
    else:
        valid = torch.ones_like(indices, dtype=torch.bool)
        ordinals = indices
        if history is not None and history.validity is not None:
            prefix = history.validity.to(device)[..., :past_length]
            if prefix.shape[0] != batch_size or history.storage_address != _cache_address(cache):
                raise ValueError("Pass the full 2D padding mask when reordering a padded Jet-Long cache.")
            valid = torch.cat((prefix, valid[..., past_length:]), dim=-1)
            ordinals = (valid.cumsum(dim=-1) - 1).clamp_min_(0)
            unpadded = False
    query_valid = valid[..., past_length:]
    query_ordinals = ordinals[..., past_length:]

    if cache is not None or past_length:
        if history is not None:
            prefix = history.positions.to(device)[..., :past_length]
            if prefix.shape != (batch_size, past_length) or history.storage_address != _cache_address(cache):
                prefix = _reordered_positions(history, indices, ordinals, past_length)
        else:
            prefix = ordinals[..., :past_length]
        key_positions = torch.cat((prefix, query_positions), dim=-1) if past_length else query_positions
    else:
        key_positions = query_positions

    # Standalone variants use the maximum queried position across the batch.
    # Packed prefill retains independent group sizes for its separate sequences.
    segments = torch.zeros_like(indices)
    packed = False
    if cache is None and attention_mask is None and query_length > 1:
        first = torch.ones_like(valid[:, :1])
        starts = torch.cat((first, query_positions.diff(dim=-1) != 1), dim=-1)
        packed = starts[:, 1:].any().item()
        if packed:
            ends = torch.cat((starts[:, 1:], first), dim=-1)
            first_index = torch.where(starts, indices, 0).cummax(dim=-1).values
            last_index = torch.where(ends, indices, query_length - 1).flip(-1).cummin(dim=-1).values.flip(-1)
            segments = starts.cumsum(dim=-1) - 1
            ordinals = indices - first_index
            query_ordinals = ordinals
            group_size = (last_index - first_index) // window + 1
            group_per_row = None
            relative_positions = key_positions - key_positions.gather(-1, first_index)
    if not packed:
        group_per_row = torch.full((batch_size, 1), group, device=device, dtype=torch.long)
        group_size = group_per_row.expand_as(query_valid)
        relative_positions = key_positions

    rotary_spans = ()
    if rope_type == "longrope" or "dynamic" in rope_type:
        rotary_spans = _cached_rotary_spans(history, past_length, key_length, inv_freq, attention_scaling)
    new_history = None
    if cache is not None:
        new_history = _PositionHistory(
            key_positions if past_length else key_positions.clone(),
            valid.clone() if not unpadded else None,
            rotary_spans,
            key_length,
        )
    if group == 1:
        return None, new_history

    return JetLongContext(
        active=True,
        near_window=near_window,
        q_positions=query_positions,
        k_positions=key_positions,
        q_relative_positions=relative_positions[..., past_length:],
        k_relative_positions=relative_positions,
        q_ordinals=query_ordinals,
        k_ordinals=ordinals,
        q_segments=segments[..., past_length:],
        k_segments=segments,
        q_valid=query_valid,
        k_valid=valid,
        group_size=group_size,
        group_per_row=group_per_row,
        varying_group_ids=(),
        is_unpadded=unpadded and not packed,
        is_packed=packed,
        inv_freq=inv_freq,
        rotary_layout="half_split",
        mask_override=mask_override,
        axis_assignment=None,
        attention_scaling=attention_scaling,
        _rotary_spans=rotary_spans,
        static_capacity=static_capacity,
    ), new_history


def commit_jetlong_context(
    cache: Cache | None, history: _PositionHistory | None, *, canonical: bool = False
) -> None:
    if cache is not None and history is not None:
        key = _first_full_key(cache)
        address = key.untyped_storage().data_ptr() if key is not None else None
        origin = (key.device, key.data_ptr()) if canonical and key is not None else None
        cache._jetlong_position_history = replace(history, storage_address=address, canonical_origin=origin)


def prepare_sm100_canonical_decode(
    position_ids, attention_mask, cache, batch_size, cache_position, past_length, rotary,
    group, *, default_positions, default_cache_position,
):
    """Reuse proven zero-origin positions for an ordinary Blackwell DynamicCache append."""
    history = getattr(cache, "_jetlong_position_history", None)
    key = _first_full_key(cache)
    device = position_ids.device
    if (
        history is None or history.canonical_origin is None or history.validity is not None
        or history.rotary_spans or key is None or key.device != device
        or history.canonical_origin != (device, key.data_ptr())
        or history.storage_address != key.untyped_storage().data_ptr()
        or key.ndim != 4 or key.shape[0] != batch_size or key.shape[-2] != past_length
        or not 0 < past_length <= history.length
        or history.positions.device != device or history.positions.shape != (batch_size, history.length)
        or position_ids.shape not in ((1, 1), (batch_size, 1)) or position_ids.dtype != torch.long
        or cache_position.shape != (1,) or cache_position.dtype != torch.long or cache_position.device != device
    ):
        return None, None
    length = past_length + 1
    if attention_mask is not None and (
        attention_mask.shape not in ((1, length), (batch_size, length)) or attention_mask.device != device
    ):
        return None, None

    # A supplied mask can change earlier slots. Fold it and the small explicit
    # position checks into one host decision without a full Boolean mask copy.
    valid = None if default_positions else position_ids == past_length
    if not default_cache_position:
        current_slot = cache_position == past_length
        valid = current_slot if valid is None else valid & current_slot
    if attention_mask is not None:
        unpadded = attention_mask.all()
        valid = unpadded if valid is None else valid & unpadded
    if valid is not None and not bool(valid.all() if valid.ndim else valid):
        return None, None

    positions = torch.arange(length, device=device).expand(batch_size, -1)
    query = positions[..., -1:]
    segments = positions.new_zeros(()).expand_as(positions)
    validity = positions.new_ones((), dtype=torch.bool).expand_as(positions)
    groups = positions.new_full((batch_size, 1), group)
    context = JetLongContext(
        active=True, near_window=rotary.jetlong_w_0,
        q_positions=query, k_positions=positions,
        q_relative_positions=query, k_relative_positions=positions,
        q_ordinals=query, k_ordinals=positions,
        q_segments=segments[..., -1:], k_segments=segments,
        q_valid=validity[..., -1:], k_valid=validity,
        group_size=groups, group_per_row=groups, varying_group_ids=(),
        is_unpadded=True, is_packed=False,
        inv_freq=rotary.inv_freq, rotary_layout="half_split", mask_override=None,
        axis_assignment=None, attention_scaling=rotary.attention_scaling, _rotary_spans=(),
    )
    return context, _PositionHistory(positions, None, (), length)


def prepare_qwen3_jetlong_context(rotary, position_embeddings, position_ids, attention_mask, cache, batch_size, cache_position):
    if not rotary.jetlong_enabled or "full_attention" not in rotary.config.layer_types:
        return None, None
    if isinstance(attention_mask, dict):
        attention_mask = attention_mask.get("full_attention")
    group = position_embeddings[2] if len(position_embeddings) >= 4 else 1
    if group == 1 and attention_mask is not None and not isinstance(attention_mask, torch.Tensor):
        # Native attention consumes the opaque mask. The cache still needs the rotary positions.
        attention_mask = None
    return prepare_jetlong_context(
        position_ids,
        attention_mask,
        cache,
        batch_size=batch_size,
        window=rotary.jetlong_w,
        near_window=rotary.jetlong_w_0,
        inv_freq=rotary.inv_freq,
        rope_type=rotary.rope_type,
        attention_scaling=rotary.attention_scaling,
        group=group,
        cache_position=cache_position,
    )


def use_legacy_qwen3_prefill(model, context, hidden_states, cache, cache_position, cuda_major, output_attentions):
    """Preserve the established numerical path for the published Qwen3 checkpoints."""
    config = model.config
    return (
        context is not None
        and (cuda_major != 10 or config._attn_implementation == "flash_attention_2")
        and hidden_states.shape[0] == 1
        and 1 < hidden_states.shape[1] == context.k_positions.shape[-1]
        and hidden_states.is_cuda
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and torch.cuda.get_device_capability(hidden_states.device) == (cuda_major, 0)
        and config.head_dim == 128
        and config.num_attention_heads in (16, 32)
        and config.num_key_value_heads == 8
        and (cache is None or (type(cache) is DynamicCache and not cache.offloading))
        and not model.has_sliding_layers
        and context.is_unpadded
        and not context.is_packed
        and context.mask_override is None
        and not model.training
        and not (output_attentions or config.output_attentions)
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and torch.equal(context.k_positions, context.k_ordinals)
        and torch.equal(cache_position, context.q_ordinals[0])
    )


def use_legacy_sm100_batched_attention(model, context, hidden_states, cache, cache_position, group, output_attentions):
    """Preserve incumbent SM100 prefill for B >= 2 and short Q1 for B >= 3."""
    batch_size, query_length = hidden_states.shape[:2]
    if context is None or not context.active or batch_size < 2:
        return False

    config = model.config
    rotary = model.rotary_emb
    key_length = context.k_positions.shape[-1]
    window, near_window = rotary.jetlong_w, rotary.jetlong_w_0
    if (
        query_length not in (1, key_length)
        or (query_length == 1 and (batch_size == 2 or key_length >= 120_000))
        or not 0 <= near_window < window < key_length
        or group != (key_length + window - 1) // window
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or torch.version.hip is not None
        or config._attn_implementation != "flash_attention_2"
        or config.head_dim != 128
        or config.num_attention_heads not in (16, 32)
        or config.num_key_value_heads != 8
        or model.has_sliding_layers
        or model.training
        or output_attentions
        or config.output_attentions
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or type(cache) is not DynamicCache
        or cache.offloading
        or not context.is_unpadded
        or context.is_packed
        or context.mask_override is not None
        or rotary.rope_type != "default"
        or context.attention_scaling != 1.0
        or context.key_rotary_spans
        or context.inv_freq.shape != (64,)
        or context.inv_freq.device != hidden_states.device
        or context.inv_freq.dtype not in (torch.float32, torch.bfloat16)
        or context.inv_freq.requires_grad
        or torch.cuda.current_device() != hidden_states.device.index
        or torch.cuda.get_device_capability(hidden_states.device) != (10, 0)
        or torch.cuda.is_current_stream_capturing()
    ):
        return False

    if (
        cache.layer_class_to_replicate not in (None, DynamicLayer)
        or any(type(layer) is not DynamicLayer for layer in cache.layers)
    ):
        return False

    past_length = key_length - query_length
    if past_length:
        history = getattr(cache, "_jetlong_position_history", None)
        if (
            history is None
            or history.length != past_length
            or history.storage_address != _cache_address(cache)
            or any(layer.get_seq_length() != past_length for layer in cache.layers)
        ):
            return False
    return (
        torch.equal(context.inv_freq, rotary.original_inv_freq)
        and torch.equal(context.k_positions, context.k_ordinals)
        and torch.equal(cache_position, context.q_ordinals[0])
    )

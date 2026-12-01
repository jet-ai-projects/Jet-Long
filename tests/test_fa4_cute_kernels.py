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
from importlib.util import find_spec
from inspect import unwrap
from pathlib import Path

import pytest
import torch


def _require_fa4_sm90():
    if not torch.cuda.is_available():
        pytest.skip("FA4 CuTe kernel tests require CUDA")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("FA4 CuTe kernel tests require SM90/H100")
    for module_name in ("flash_attn.cute.interface", "cutlass.cute", "quack"):
        if find_spec(module_name) is None:
            pytest.skip(f"FA4 CuTe dependency is missing: {module_name}")


def _repeat_kv(x: torch.Tensor, nheads: int) -> torch.Tensor:
    return x if x.shape[2] == nheads else x.repeat_interleave(nheads // x.shape[2], dim=2)


def _attention_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None):
    k = _repeat_kv(k, q.shape[2])
    v = _repeat_kv(v, q.shape[2])
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * (q.shape[-1] ** -0.5)
    if mask is not None:
        scores = scores.masked_fill(~mask[:, None], -float("inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(torch.isfinite(lse).unsqueeze(-1), probs, torch.zeros_like(probs))
    out = torch.einsum("bhqk,bkhd->bqhd", probs, v.float()).to(q.dtype)
    return out, lse


def _merge_ref(out_a: torch.Tensor, lse_a: torch.Tensor, out_b: torch.Tensor, lse_b: torch.Tensor) -> torch.Tensor:
    max_lse = torch.maximum(lse_a, lse_b)
    weight_a = torch.exp(lse_a - max_lse)
    weight_b = torch.exp(lse_b - max_lse)
    denom = torch.clamp_min(weight_a + weight_b, 1e-20)
    return (
        out_a * (weight_a / denom).transpose(1, 2).unsqueeze(-1).to(out_a.dtype)
        + out_b * (weight_b / denom).transpose(1, 2).unsqueeze(-1).to(out_b.dtype)
    )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _correction_rotate_ref(x: torch.Tensor, delta: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    angles = delta.float().unsqueeze(-1) * inv_freq.float().view(1, 1, -1)
    emb = torch.cat((angles, angles), dim=-1)
    cos = emb.cos().to(x.dtype).unsqueeze(1)
    sin = emb.sin().to(x.dtype).unsqueeze(1)
    return x * cos + _rotate_half(x) * sin


def _assert_allclose(actual: torch.Tensor, expected: torch.Tensor, *, atol: float, rtol: float = 1e-2):
    diff = (actual.float() - expected.float()).abs().max().item()
    assert torch.allclose(actual.float(), expected.float(), atol=atol, rtol=rtol), f"max_diff={diff}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("length", "group", "position_rows"), [(17, 2, 1), (17, 2, 2), (32768, 2, 2), (32769, 3, 2), (129024, 5, 2)]
)
@torch.inference_mode()
def test_decode_distant_key_pack_matches_staged_rounding(monkeypatch, dtype, length, group, position_rows):
    _require_fa4_sm90()
    from jetlm.kernels.cute_jetlong_backend import prepare_decode_distant_key

    monkeypatch.delenv("JETLM_JETLONG_FUSED_DECODE", raising=False)
    batch, heads, dim = 2, 3, 128
    generator = torch.Generator(device="cuda").manual_seed(2026)
    storage = torch.randn(batch, length + 5, heads * 2, dim, generator=generator, device="cuda").to(dtype)
    key = storage[:, 2 : length + 2, ::2].transpose(1, 2)
    assert not key.is_contiguous()

    pos = torch.arange(length, device="cuda", dtype=torch.float32).unsqueeze(0)
    pos = pos + torch.arange(position_rows, device="cuda", dtype=torch.float32)[:, None] * group
    delta = torch.floor(pos / group) - pos
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, dim, 2, device="cuda", dtype=torch.float32) / dim))
    expected = _correction_rotate_ref(key, delta, inv_freq)

    # Check that the inputs distinguish eager staging from a single cast after the sum.
    sample = key[:, :, :17]
    angles = delta[:, :17, None] * inv_freq
    emb = torch.cat((angles, angles), dim=-1)
    cos, sin = (x.to(dtype).float().unsqueeze(1) for x in (emb.cos(), emb.sin()))
    one_cast = (sample.float() * cos + _rotate_half(sample.float()) * sin).to(dtype)
    assert not torch.equal(expected[:, :, :17], one_cast)

    packed = prepare_decode_distant_key(key, delta, inv_freq, dtype, has_any_pad=False, training=False)
    padded = ((length + 8191) // 8192) * 8192
    assert packed.shape == (batch, padded, heads, dim)
    assert packed.dtype == dtype and packed.device == key.device
    assert packed.is_contiguous()
    assert torch.equal(packed[:, :length].view(torch.int16), expected.transpose(1, 2).view(torch.int16))
    assert torch.count_nonzero(packed[:, length:].view(torch.int16)).item() == 0

    monkeypatch.setenv("JETLM_JETLONG_FUSED_DECODE", "ref")
    assert prepare_decode_distant_key(key, delta, inv_freq, dtype, has_any_pad=False, training=False) is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("length", [8192, 8193])
@pytest.mark.parametrize("position_rows", [1, 2], ids=["shared", "distinct"])
@torch.inference_mode()
def test_decode_distant_kv_pack_copies_sliced_values(monkeypatch, dtype, length, position_rows):
    _require_fa4_sm90()
    from jetlm.kernels.cute_jetlong_backend import _pad_seq, prepare_decode_distant_kv

    monkeypatch.delenv("JETLM_JETLONG_FUSED_DECODE", raising=False)
    batch, heads, dim, group = 2, 3, 128, 3
    generator = torch.Generator(device="cuda").manual_seed(2026)
    key = torch.randn(batch, heads, length + 5, dim, device="cuda", dtype=dtype, generator=generator)[:, :, 2:-3]
    value_bits = torch.randint(
        -32768, 32768, (batch, length + 3, heads * 2, dim), device="cuda", dtype=torch.int16, generator=generator,
    )
    value = value_bits.view(dtype)[:, 1 : length + 1, ::2].transpose(1, 2)
    assert not key.is_contiguous() and not value.is_contiguous()
    assert key.stride() != value.stride()

    pos = torch.arange(length, device="cuda", dtype=torch.float32).unsqueeze(0)
    pos = pos + torch.arange(position_rows, device="cuda", dtype=torch.float32)[:, None] * group
    delta = torch.floor(pos / group) - pos
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, dim, 2, device="cuda", dtype=torch.float32) / dim))
    padded = ((length + 8191) // 8192) * 8192
    packed_k, packed_v = prepare_decode_distant_kv(key, value, delta, inv_freq, dtype, has_any_pad=False, training=False)

    assert packed_k.is_contiguous() and packed_v.is_contiguous()
    expected_k = _pad_seq(_correction_rotate_ref(key, delta, inv_freq).transpose(1, 2), padded)
    expected_v = _pad_seq(value.transpose(1, 2), padded)
    assert torch.equal(packed_k.view(torch.int16), expected_k.view(torch.int16))
    assert torch.equal(packed_v.view(torch.int16), expected_v.view(torch.int16))

    if length == padded:
        contiguous_v = value.transpose(1, 2).contiguous().transpose(1, 2)
        strided_v = value.new_empty((*value.shape, 2))[..., 0]
        for fallback_v in (contiguous_v, strided_v):
            k_only, packed_v = prepare_decode_distant_kv(
                key, fallback_v, delta, inv_freq, dtype, has_any_pad=False, training=False,
            )
            assert packed_v is None
            assert torch.equal(k_only.view(torch.int16), expected_k.view(torch.int16))


def _tiny_jetlong_model():
    from transformers import Qwen3Config

    from jetlm.modeling.jetlong_fused import Qwen3JetLongFusedForCausalLM

    config_dir = Path(__file__).resolve().parents[1] / "model_configs" / "Qwen3-1.7B-Base-jetlong_fused"
    config = Qwen3Config.from_pretrained(config_dir, local_files_only=True)
    config.num_hidden_layers = 1
    config.vocab_size = 128
    if hasattr(config, "max_window_layers"):
        config.max_window_layers = min(config.max_window_layers, config.num_hidden_layers)
    config.torch_dtype = torch.bfloat16
    config.jetlong["w"] = 128
    config.jetlong["w_0"] = 32

    torch.manual_seed(123)
    model = Qwen3JetLongFusedForCausalLM(config)
    return model.cuda().to(dtype=torch.bfloat16).eval()


def _select_legacy_cute_path(monkeypatch, model):
    """Isolate tests that assert the legacy CuTe packing and launch geometry."""
    namespace = unwrap(model.model.forward).__globals__
    monkeypatch.setitem(namespace, "prepare_qwen3_jetlong_context", lambda *args: (None, None))


def _jetlong_layer_states(model, seq_len: int):
    layer = model.model.layers[0]
    attn = layer.self_attn
    input_ids = (torch.arange(seq_len, device="cuda", dtype=torch.long) % model.config.vocab_size).unsqueeze(0)
    hidden = model.model.embed_tokens(input_ids)
    hidden = layer.input_layernorm(hidden)
    position_ids = torch.arange(seq_len, device="cuda", dtype=torch.long).unsqueeze(0)
    position_embeddings = model.model.rotary_emb(hidden, position_ids)
    cache_position = torch.arange(seq_len, device="cuda", dtype=torch.long)

    input_shape = hidden.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    query_states = attn.q_norm(attn.q_proj(hidden).view(hidden_shape)).transpose(1, 2)
    key_states = attn.k_norm(attn.k_proj(hidden).view(hidden_shape)).transpose(1, 2)
    value_states = attn.v_proj(hidden).view(hidden_shape).transpose(1, 2)
    base_cos, base_sin, group_size, inv_freq, position_ids = position_embeddings
    query_base, key_base = attn.forward.__globals__["apply_rotary_pos_emb"](
        query_states, key_states, base_cos, base_sin
    )
    delta = torch.floor(position_ids.float() / group_size) - position_ids.float()
    query_group = attn.forward.__globals__["correction_rotate_per_sample"](
        query_base, delta, inv_freq, hidden.dtype
    )
    key_group = attn.forward.__globals__["correction_rotate_per_sample"](
        key_base, delta, inv_freq, hidden.dtype
    )
    return {
        "layer": layer,
        "attn": attn,
        "hidden": hidden,
        "position_embeddings": position_embeddings,
        "position_ids": position_ids,
        "cache_position": cache_position,
        "input_shape": input_shape,
        "query_base": query_base.transpose(1, 2).contiguous(),
        "query_group": query_group.transpose(1, 2).contiguous(),
        "key_base": key_base.transpose(1, 2).contiguous(),
        "key_group": key_group.transpose(1, 2).contiguous(),
        "value": value_states.transpose(1, 2).contiguous(),
    }


@torch.inference_mode()
def test_qwen3_jetlong_fused_backend_prefill_matches_torch_native():
    _require_fa4_sm90()
    model = _tiny_jetlong_model()
    states = _jetlong_layer_states(model, 256)
    attn = states["attn"]

    seq_len = states["query_base"].shape[1]
    q_idx = torch.arange(seq_len, device="cuda").view(1, seq_len, 1)
    k_idx = torch.arange(seq_len, device="cuda").view(1, 1, seq_len)
    local_mask = (k_idx <= q_idx) & (k_idx >= q_idx - model.config.jetlong["w_0"])
    distant_mask = k_idx < q_idx - model.config.jetlong["w_0"]
    local_out, local_lse = _attention_ref(states["query_base"], states["key_base"], states["value"], local_mask)
    distant_out, distant_lse = _attention_ref(
        states["query_group"], states["key_group"], states["value"], distant_mask
    )
    expected_attn = _merge_ref(local_out, local_lse, distant_out, distant_lse)
    expected = attn.o_proj(expected_attn.reshape(*states["input_shape"], -1).contiguous())

    actual, _ = attn(states["hidden"], states["position_embeddings"], None, cache_position=states["cache_position"])

    _assert_allclose(actual, expected, atol=1e-1)


@torch.inference_mode()
def test_qwen3_jetlong_fused_backend_decode_matches_torch_native():
    _require_fa4_sm90()
    from transformers.cache_utils import DynamicCache

    model = _tiny_jetlong_model()
    context_len = 256
    states = _jetlong_layer_states(model, context_len + 1)
    attn = states["attn"]

    boundary = context_len - model.config.jetlong["w_0"]
    near_out, near_lse = _attention_ref(
        states["query_base"][:, -1:].contiguous(),
        states["key_base"][:, boundary:].contiguous(),
        states["value"][:, boundary:].contiguous(),
    )
    distant_out, distant_lse = _attention_ref(
        states["query_group"][:, -1:].contiguous(),
        states["key_group"][:, :boundary].contiguous(),
        states["value"][:, :boundary].contiguous(),
    )
    expected_attn = _merge_ref(near_out, near_lse, distant_out, distant_lse)
    expected = attn.o_proj(expected_attn.reshape(1, 1, -1).contiguous())

    cache = DynamicCache(config=model.config)
    hidden_context = states["hidden"][:, :context_len]
    position_ids_context = states["position_ids"][:, :context_len]
    position_embeddings_context = model.model.rotary_emb(hidden_context, position_ids_context)
    attn(
        hidden_context,
        position_embeddings_context,
        None,
        past_key_values=cache,
        cache_position=torch.arange(context_len, device="cuda"),
    )

    hidden_decode = states["hidden"][:, context_len:]
    position_ids_decode = states["position_ids"][:, context_len:]
    position_embeddings_decode = model.model.rotary_emb(hidden_decode, position_ids_decode)
    actual, _ = attn(
        hidden_decode,
        position_embeddings_decode,
        None,
        past_key_values=cache,
        cache_position=torch.tensor([context_len], device="cuda"),
    )

    _assert_allclose(actual, expected, atol=1.2e-1)


@pytest.mark.parametrize("prompt_length", [127, 255])
@torch.inference_mode()
def test_qwen3_jetlong_decode_pack_matches_eager_cache_path(monkeypatch, prompt_length):
    _require_fa4_sm90()
    from jetlm.kernels import cute_jetlong_backend as backend

    monkeypatch.delenv("JETLM_JETLONG_FUSED_DECODE", raising=False)
    model = _tiny_jetlong_model()
    _select_legacy_cute_path(monkeypatch, model)
    tokens = torch.arange(2 * (prompt_length + 3), device="cuda").reshape(2, -1) % model.config.vocab_size
    pack = backend.prepare_decode_distant_kv
    packed_lengths = []

    def track_pack(key, value, delta_positions, *args, **kwargs):
        assert delta_positions.shape == (1, key.shape[2])
        out = pack(key, value, delta_positions, *args, **kwargs)
        assert all(tensor is not None for tensor in out)
        packed_lengths.append(key.shape[2])
        return out

    def forward_steps():
        out = model(input_ids=tokens[:, :prompt_length], use_cache=True, logits_to_keep=1)
        logits = [out.logits]
        cache = out.past_key_values
        for pos in range(prompt_length, tokens.shape[1]):
            keys, values = cache.layers[0].keys, cache.layers[0].values
            out = model(input_ids=tokens[:, pos : pos + 1], past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            assert cache.get_seq_length() == pos + 1
            assert torch.equal(cache.layers[0].keys[:, :, :pos], keys)
            assert torch.equal(cache.layers[0].values[:, :, :pos], values)
            logits.append(out.logits)
        return logits, cache.layers[0].keys, cache.layers[0].values

    monkeypatch.setattr(backend, "prepare_decode_distant_kv", track_pack)
    actual_logits, actual_k, actual_v = forward_steps()
    w, near = model.config.jetlong["w"], model.config.jetlong["w_0"]
    assert packed_lengths == [pos - near for pos in range(prompt_length, tokens.shape[1]) if pos >= w]

    monkeypatch.setattr(backend, "prepare_decode_distant_kv", lambda *args, **kwargs: (None, None))
    eager_logits, eager_k, eager_v = forward_steps()
    assert torch.equal(actual_k, eager_k)
    assert torch.equal(actual_v, eager_v)
    for actual, eager in zip(actual_logits, eager_logits, strict=True):
        torch.testing.assert_close(actual, eager, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("batch", "position_offsets"),
    [(1, None), (1, (2,)), (2, None), (2, (2, 0))],
    ids=["b1-shared", "b1-offset", "b2-shared", "b2-per-sample"],
)
@torch.inference_mode()
def test_qwen3_jetlong_decode_shares_logical_position(monkeypatch, batch, position_offsets):
    from transformers import Qwen3Config

    from jetlm.kernels import cute_jetlong_backend as backend
    from jetlm.modeling.jetlong_fused.modeling_qwen3_jetlong_fused import (
        Qwen3JetLongFusedAttention,
        Qwen3JetLongFusedForCausalLM,
    )

    config = Qwen3Config(
        vocab_size=32, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
    )
    window, near_window = 8, 3
    config.jetlong = {"w": window, "w_0": near_window}
    model = Qwen3JetLongFusedForCausalLM(config).eval()
    prompt_length = window - 1
    tokens = torch.arange(batch * (2 * window + 1)).reshape(batch, -1) % config.vocab_size

    monkeypatch.setenv("JETLM_JETLONG_FUSED_DECODE", "ref")
    attention_forward = Qwen3JetLongFusedAttention.forward
    decode = backend.fused_jetlong_decode

    def forward_steps(*, use_legacy_tuple):
        expected_max = None
        splits = []

        def check_attention(attn, *args, **kwargs):
            assert kwargs["max_q_pos_batch"] == expected_max
            if use_legacy_tuple:
                kwargs.pop("max_q_pos_batch")
            return attention_forward(attn, *args, **kwargs)

        def record_decode(q_base, q_group, k_near, v_near, k_distant, v_distant, **kwargs):
            splits.append((k_near.shape[1], v_distant.shape[1], kwargs["group_size"]))
            return decode(q_base, q_group, k_near, v_near, k_distant, v_distant, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Qwen3JetLongFusedAttention, "forward", check_attention)
            patch.setattr(backend, "fused_jetlong_decode", record_decode)
            out = model(input_ids=tokens[:, :prompt_length], use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            logits = [out.logits]

            for pos in range(prompt_length, tokens.shape[1]):
                position_ids = None if position_offsets is None else torch.tensor(position_offsets)[:, None] + pos
                logical_max = pos if position_offsets is None else pos + max(position_offsets)
                expected_max = logical_max if logical_max >= window else None
                previous_cache = [(layer.keys, layer.values) for layer in cache.layers]
                splits.clear()

                out = model(
                    input_ids=tokens[:, pos : pos + 1], position_ids=position_ids,
                    past_key_values=cache, use_cache=True, logits_to_keep=1,
                )
                cache = out.past_key_values
                logits.append(out.logits)

                if expected_max is None:
                    assert splits == []
                else:
                    distant = logical_max - near_window
                    group = logical_max // window + 1
                    assert splits == [(pos + 1 - distant, distant, group)] * config.num_hidden_layers
                for layer, (keys, values) in zip(cache.layers, previous_cache, strict=True):
                    assert layer.keys.shape[2] == layer.values.shape[2] == pos + 1
                    assert torch.equal(layer.keys[:, :, :pos], keys)
                    assert torch.equal(layer.values[:, :, :pos], values)

        return logits, [(layer.keys, layer.values) for layer in cache.layers]

    torch.testing.assert_close(
        forward_steps(use_legacy_tuple=False), forward_steps(use_legacy_tuple=True), rtol=0, atol=0,
    )


@torch.inference_mode()
def test_qwen3_jetlong_generate_matches_key_only_pack(monkeypatch):
    _require_fa4_sm90()
    from jetlm.kernels import cute_jetlong_backend as backend

    monkeypatch.delenv("JETLM_JETLONG_FUSED_DECODE", raising=False)
    model = _tiny_jetlong_model()
    _select_legacy_cute_path(monkeypatch, model)
    w, near = model.config.jetlong["w"], model.config.jetlong["w_0"]
    tokens = torch.arange(2 * (w - 1), device="cuda").reshape(2, -1) % model.config.vocab_size
    options = dict(
        attention_mask=torch.ones_like(tokens), max_new_tokens=4, do_sample=False,
        eos_token_id=None, pad_token_id=0, use_cache=True,
    )
    pack = backend.prepare_decode_distant_kv
    packed_lengths = []

    def track_pack(key, value, *args, **kwargs):
        out = pack(key, value, *args, **kwargs)
        assert all(tensor is not None for tensor in out)
        packed_lengths.append(key.shape[2])
        return out

    def pack_key_only(key, value, *args, **kwargs):
        return pack(key, None, *args, **kwargs)

    monkeypatch.setattr(backend, "prepare_decode_distant_kv", track_pack)
    actual = model.generate(tokens, **options)
    assert packed_lengths == [w - near, w + 1 - near]

    monkeypatch.setattr(backend, "prepare_decode_distant_kv", pack_key_only)
    expected = model.generate(tokens, **options)
    assert actual.shape == (2, w + 3)
    assert torch.equal(actual, expected)


@torch.inference_mode()
def test_fa4_cute_decode_matches_torch_native():
    _require_fa4_sm90()
    from jetlm.kernels.cute_decode_sm90 import fa4_cute_decode_sm90_jetlong_fused

    torch.manual_seed(2)
    batch, context, nheads, nheads_kv, head_dim = 1, 4609, 8, 4, 128
    jetlong_w, jetlong_w0 = 4096, 512
    group_size = math.ceil(context / jetlong_w)
    boundary = context - 1 - jetlong_w0
    q_base = torch.randn(batch, 1, nheads, head_dim, device="cuda", dtype=torch.bfloat16)
    key_base = torch.randn(batch, context, nheads_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn(batch, context, nheads_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    inv_freq = torch.rand(head_dim // 2, device="cuda", dtype=torch.float32)

    position_ids = torch.full((batch, 1), context - 1, device="cuda", dtype=torch.long)
    delta_q = torch.floor(position_ids.float() / group_size) - position_ids.float()
    q_group = _correction_rotate_ref(q_base.transpose(1, 2), delta_q, inv_freq).transpose(1, 2).contiguous()
    idx = torch.arange(boundary, device="cuda", dtype=torch.float32)
    delta_k = torch.floor(idx.unsqueeze(0) / group_size) - idx.unsqueeze(0)
    key_distant = key_base[:, :boundary].contiguous()
    key_distant_grouped = _correction_rotate_ref(key_distant.transpose(1, 2), delta_k, inv_freq).transpose(1, 2).contiguous()

    near_out, near_lse = _attention_ref(q_base, key_base[:, boundary:].contiguous(), value[:, boundary:].contiguous())
    dist_out, dist_lse = _attention_ref(q_group, key_distant_grouped, value[:, :boundary].contiguous())
    expected = _merge_ref(near_out, near_lse, dist_out, dist_lse)

    expected_lse = torch.logaddexp(near_lse, dist_lse)

    actual, actual_lse = fa4_cute_decode_sm90_jetlong_fused(
        q_base,
        q_group,
        key_base[:, boundary:].contiguous(),
        value[:, boundary:].contiguous(),
        key_distant_grouped,
        value[:, :boundary].contiguous(),
        seqused_near=torch.full((batch,), context - boundary, device="cuda", dtype=torch.int32),
        seqused_distant=torch.full((batch,), boundary, device="cuda", dtype=torch.int32),
        inv_freq=inv_freq,
        group_size=group_size,
        lse=torch.empty(batch, nheads, 1, device="cuda", dtype=torch.float32),
        tile_m=64,
        tile_n=96,
        pack_gqa=True,
        k_mode="consumer_near_offset",
        num_splits=4,
        distant_k_grouped=True,
    )
    _assert_allclose(actual, expected, atol=7e-2)
    _assert_allclose(actual_lse, expected_lse, atol=7e-2)


@torch.inference_mode()
def test_fa4_cute_decode_includes_near_when_distant_larger():
    """Regression: the fused decode must include the near region even when the distant
    region is larger than it. The other decode tests are distant-dominant (near weight
    negligible), so a kernel that dropped the near region still matched the reference.
    Here the near keys are aligned to the query (high near scores) while the distant
    region is bigger, so dropping near changes the result substantially. The original
    bug read the near tensor offset by seqlen_distant -> out of bounds whenever
    seqlen_distant >= seqlen_near -> near silently dropped."""
    _require_fa4_sm90()
    from jetlm.kernels.cute_decode_sm90 import fa4_cute_decode_sm90_jetlong_fused

    torch.manual_seed(7)
    batch, nheads, nheads_kv, head_dim = 1, 8, 4, 128
    near, distant = 512, 8192  # distant > near -> triggers the (former) out-of-bounds near read

    q_base = torch.randn(batch, 1, nheads, head_dim, device="cuda", dtype=torch.bfloat16)
    q_group = torch.randn(batch, 1, nheads, head_dim, device="cuda", dtype=torch.bfloat16)
    # near keys aligned to the query's kv-direction -> high near scores -> near dominates
    qkv = q_base.view(batch, 1, nheads_kv, nheads // nheads_kv, head_dim).mean(3)
    key_near = (
        qkv.expand(batch, near, nheads_kv, head_dim)
        + 0.1 * torch.randn(batch, near, nheads_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    ).contiguous()
    value_near = torch.randn(batch, near, nheads_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    key_distant = (0.3 * torch.randn(batch, distant, nheads_kv, head_dim, device="cuda", dtype=torch.bfloat16)).contiguous()
    value_distant = torch.randn(batch, distant, nheads_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    inv_freq = torch.rand(head_dim // 2, device="cuda", dtype=torch.float32)

    near_out, near_lse = _attention_ref(q_base, key_near, value_near)
    dist_out, dist_lse = _attention_ref(q_group, key_distant, value_distant)
    expected = _merge_ref(near_out, near_lse, dist_out, dist_lse)
    # the test is only meaningful if near carries real weight (else dropping it is invisible)
    near_frac = (near_lse - torch.logaddexp(near_lse, dist_lse)).exp().mean().item()
    assert near_frac > 0.3, f"near weight {near_frac} too small to detect a near-drop regression"

    actual, _ = fa4_cute_decode_sm90_jetlong_fused(
        q_base,
        q_group,
        key_near,
        value_near,
        key_distant,
        value_distant,
        seqused_near=torch.full((batch,), near, device="cuda", dtype=torch.int32),
        seqused_distant=torch.full((batch,), distant, device="cuda", dtype=torch.int32),
        inv_freq=inv_freq,
        group_size=2,
        lse=torch.empty(batch, nheads, 1, device="cuda", dtype=torch.float32),
        tile_m=64,
        tile_n=96,
        pack_gqa=True,
        k_mode="consumer_near_offset",
        num_splits=4,
        distant_k_grouped=True,
    )
    _assert_allclose(actual, expected, atol=7e-2)


@torch.inference_mode()
def test_fa4_cute_decode_rejects_noncontiguous_output():
    _require_fa4_sm90()
    from jetlm.kernels.cute_decode_sm90 import fa4_cute_decode_sm90_jetlong_fused

    batch, context, nheads, nheads_kv, head_dim = 1, 16, 4, 2, 64
    q_base = torch.randn(batch, 1, nheads, head_dim, device="cuda", dtype=torch.bfloat16)
    q_group = torch.randn_like(q_base)
    key_near = torch.randn(batch, 4, nheads_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    value_near = torch.randn_like(key_near)
    key_distant = torch.randn(batch, context - 4, nheads_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    value_distant = torch.randn_like(key_distant)
    out_storage = torch.empty(batch, 1, nheads, head_dim * 2, device="cuda", dtype=torch.bfloat16)
    out = out_storage[..., ::2]
    assert not out.is_contiguous()

    with pytest.raises(ValueError, match="out must be contiguous"):
        fa4_cute_decode_sm90_jetlong_fused(
            q_base,
            q_group,
            key_near,
            value_near,
            key_distant,
            value_distant,
            seqused_near=torch.full((batch,), key_near.shape[1], device="cuda", dtype=torch.int32),
            seqused_distant=torch.full((batch,), key_distant.shape[1], device="cuda", dtype=torch.int32),
            inv_freq=torch.rand(head_dim // 2, device="cuda", dtype=torch.float32),
            group_size=4,
            out=out,
        )


@torch.inference_mode()
def test_fa4_cute_decode_rejects_bad_metadata():
    _require_fa4_sm90()
    from jetlm.kernels.cute_decode_sm90 import fa4_cute_decode_sm90_jetlong_fused

    batch, context, nheads, nheads_kv, head_dim = 1, 16, 4, 2, 64
    q_base = torch.randn(batch, 1, nheads, head_dim, device="cuda", dtype=torch.bfloat16)
    q_group = torch.randn_like(q_base)
    key_near = torch.randn(batch, 4, nheads_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    value_near = torch.randn_like(key_near)
    key_distant = torch.randn(batch, context - 4, nheads_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    value_distant = torch.randn_like(key_distant)

    with pytest.raises(ValueError, match="active_splits must have dtype torch.int32"):
        fa4_cute_decode_sm90_jetlong_fused(
            q_base,
            q_group,
            key_near,
            value_near,
            key_distant,
            value_distant,
            seqused_near=torch.full((batch,), key_near.shape[1], device="cuda", dtype=torch.int32),
            seqused_distant=torch.full((batch,), key_distant.shape[1], device="cuda", dtype=torch.int32),
            inv_freq=torch.rand(head_dim // 2, device="cuda", dtype=torch.float32),
            group_size=4,
            active_splits=torch.ones(batch, device="cuda", dtype=torch.int64),
        )


@pytest.mark.parametrize(
    "batch,q_len,k_len,nheads,nheads_kv,w0,dtype",
    [
        (1, 256, 256, 8, 4, 64, torch.bfloat16),         # Complete and partial empty tiles.
        (2, 257, 257, 16, 8, 64, torch.bfloat16),       # Odd fresh prefill with a partial tile.
        (2, 257, 257, 16, 8, 127, torch.bfloat16),      # Exact empty-tile boundary.
        (2, 130, 130, 32, 8, 128, torch.float16),       # One distant key and one live row.
        (2, 256, 512, 32, 8, 128, torch.bfloat16),      # Aligned chunk with distinct batch rows.
        (2, 129, 450, 32, 8, 128, torch.float16),       # Odd chunk and strided K/V crop.
        (1, 128, 384, 16, 8, 256, torch.bfloat16),      # Chunk with one empty row, no skip.
        (2, 17, 17, 8, 8, 16, torch.float16),           # Empty distant prefix.
        (1, 65, 65, 16, 8, 0, torch.bfloat16),         # A zero-width left window keeps self.
    ],
)
@torch.inference_mode()
def test_fa4_cute_prefill_matches_torch_native(monkeypatch, batch, q_len, k_len, nheads, nheads_kv, w0, dtype):
    _require_fa4_sm90()
    from jetlm.kernels import cute_prefill_sm90 as prefill

    merge = prefill.merge2_bshd

    def check_distant_rows(out_near, lse_near, out_dist, lse_dist):
        assert torch.equal(lse_dist.isneginf(), distant_lse.isneginf())
        empty_rows = max(0, q_len - (k_len - w0 - 1))
        assert torch.count_nonzero(out_dist[:, :empty_rows]).item() == 0
        _assert_allclose(lse_dist[..., empty_rows:], distant_lse[..., empty_rows:], atol=1e-1)
        return merge(out_near, lse_near, out_dist, lse_dist)

    def unexpected_merge(*args):
        pytest.fail("the empty distant prefix needs no merge")

    torch.manual_seed(3)
    seqstart = k_len - q_len
    q_base = torch.randn(batch, q_len, nheads, 128, device="cuda", dtype=dtype)
    q_group = torch.randn_like(q_base)
    k_base = torch.randn(batch, k_len, nheads_kv, 128, device="cuda", dtype=dtype)
    k_group = torch.randn_like(k_base)
    value = torch.randn_like(k_base)
    q_idx = torch.arange(q_len, device="cuda").view(1, q_len, 1)
    k_idx = torch.arange(k_len, device="cuda").view(1, 1, k_len)
    local_mask = (k_idx <= q_idx + seqstart) & (k_idx >= q_idx + seqstart - w0)
    distant_mask = k_idx < q_idx + seqstart - w0

    local_out, local_lse = _attention_ref(q_base, k_base, value, local_mask.expand(batch, -1, -1))
    distant_out, distant_lse = _attention_ref(q_group, k_group, value, distant_mask.expand(batch, -1, -1))
    expected = _merge_ref(local_out, local_lse, distant_out, distant_lse)

    expected_lse = torch.logaddexp(local_lse, distant_lse)

    monkeypatch.setattr(prefill, "merge2_bshd", check_distant_rows if k_len > w0 + 1 else unexpected_merge)

    def unexpected_sparse(*args, **kwargs):
        pytest.fail("the standard offset and geometry should use native FA4 masks")

    monkeypatch.setattr(prefill, "_get_block_sparse_tensors", unexpected_sparse)
    actual, actual_lse = prefill.fa4_cute_prefill_sm90_jetlong_fused(
        q_base,
        q_group,
        k_base,
        k_group,
        value,
        seqstart_q=torch.full((batch,), seqstart, device="cuda", dtype=torch.int32),
        seqstart_q_scalar=seqstart,
        window_size_left=w0,
        tile_m=128,
        tile_n=128,
    )
    _assert_allclose(actual, expected, atol=1e-1)
    assert actual_lse.shape == expected_lse.shape
    assert actual_lse.dtype == torch.float32
    _assert_allclose(actual_lse, expected_lse, atol=1e-1)


@pytest.mark.parametrize("seqstart,tile_m", [(0, 128), (128, 256)])
@torch.inference_mode()
def test_fa4_cute_prefill_keeps_sparse_fallback(monkeypatch, seqstart, tile_m):
    _require_fa4_sm90()
    from jetlm.kernels import cute_prefill_sm90 as prefill

    def unexpected_native(*args, **kwargs):
        pytest.fail("nonstandard offset or sparse tile should use packed FA4")

    monkeypatch.setattr(prefill, "_native_prefill", unexpected_native)
    torch.manual_seed(7)
    q_base = torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16)
    q_group = torch.randn_like(q_base)
    k_base = torch.randn(1, 384, 4, 128, device="cuda", dtype=torch.bfloat16)
    k_group = torch.randn_like(k_base)
    value = torch.randn_like(k_base)
    q_abs = torch.arange(256, device="cuda").view(1, -1, 1) + seqstart
    keys = torch.arange(384, device="cuda").view(1, 1, -1)
    out_near, lse_near = _attention_ref(q_base, k_base, value, (keys <= q_abs) & (keys >= q_abs - 128))
    out_dist, lse_dist = _attention_ref(q_group, k_group, value, keys < q_abs - 128)

    out, lse = prefill.fa4_cute_prefill_sm90_jetlong_fused(
        q_base, q_group, k_base, k_group, value,
        seqstart_q=torch.tensor([seqstart], device="cuda", dtype=torch.int32),
        window_size_left=128, tile_m=tile_m,
    )
    _assert_allclose(out, _merge_ref(out_near, lse_near, out_dist, lse_dist), atol=1e-1)
    _assert_allclose(lse, torch.logaddexp(lse_near, lse_dist), atol=1e-1)


@torch.inference_mode()
def test_fa4_cute_prefill_rejects_unsupported_metadata():
    _require_fa4_sm90()
    from jetlm.kernels.cute_prefill_sm90 import fa4_cute_prefill_sm90_jetlong_fused

    batch, seqlen, nheads, nheads_kv, head_dim = 1, 16, 4, 2, 64
    q_base = torch.randn(batch, seqlen, nheads, head_dim, device="cuda", dtype=torch.bfloat16)
    q_group = torch.randn_like(q_base)
    k_base = torch.randn(batch, seqlen, nheads_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    k_group = torch.randn_like(k_base)
    value = torch.randn_like(k_base)

    with pytest.raises(ValueError, match="unsupported metadata arguments.*seqused_q"):
        fa4_cute_prefill_sm90_jetlong_fused(
            q_base,
            q_group,
            k_base,
            k_group,
            value,
            seqstart_q=torch.zeros(batch, device="cuda", dtype=torch.int32),
            window_size_left=4,
            seqused_q=torch.full((batch,), seqlen, device="cuda", dtype=torch.int32),
        )


@pytest.mark.parametrize(
    ("dtype", "num_heads", "prompt_length", "window", "position_offsets", "steps", "direct_calls", "packed_lengths"),
    [
        # Base attention, short extended, direct, then an explicit mask.
        (torch.bfloat16, 16, 32766, 32767, (0,), 4, [(32769, 30720, 2)], [30719, 30721]),
        # Custom position IDs advance the split and rotary group ahead of the cache index.
        (torch.float16, 32, 65534, 32768, (1,), 2, [(65535, 63487, 2), (65536, 63488, 3)], []),
        (torch.bfloat16, 16, 32766, 32767, (0, 0), 4, [(32769, 30720, 2)], [30719, 30721]),
        # Distinct logical queries, then a physical cache-position mismatch.
        (torch.float16, 32, 65533, 32768, (1, 2), 3, [(65534, 63487, 2), (65535, 63488, 3)], [63489]),
    ],
    ids=["b1-default", "b1-custom", "b2-default", "b2-custom"],
)
@torch.inference_mode()
def test_qwen3_jetlong_direct_decode_dispatch_and_parity(
    monkeypatch, dtype, num_heads, prompt_length, window, position_offsets, steps, direct_calls, packed_lengths
):
    _require_fa4_sm90()
    from transformers import Qwen3Config
    from transformers.cache_utils import DynamicCache

    from jetlm.kernels import cute_jetlong_backend as backend
    from jetlm.kernels import direct_decode_sm90 as direct
    from jetlm.modeling.jetlong_fused.modeling_qwen3_jetlong_fused import Qwen3JetLongFusedForCausalLM

    monkeypatch.delenv("JETLM_JETLONG_FUSED_DECODE", raising=False)
    config = Qwen3Config(
        hidden_size=256, intermediate_size=512, vocab_size=128, num_hidden_layers=1,
        num_attention_heads=num_heads, num_key_value_heads=8, head_dim=128, attn_implementation="sdpa",
    )
    config.jetlong = {"w": window, "w_0": 2048}
    torch.manual_seed(123)
    model = Qwen3JetLongFusedForCausalLM(config).to(device="cuda", dtype=dtype).eval()
    _select_legacy_cute_path(monkeypatch, model)
    g = torch.Generator(device="cuda").manual_seed(2026)
    batch = len(position_offsets)
    shape = (batch, 8, prompt_length, 128)
    past_k = torch.randn(shape, generator=g, device="cuda", dtype=dtype)
    past_v = torch.randn(shape, generator=g, device="cuda", dtype=dtype)
    tokens = torch.arange(batch * steps, device="cuda").view(batch, steps)
    packed, launches, table_args = [], [], []
    cache = None
    packed_decode = backend.fused_jetlong_decode
    correction_tables = direct.correction_tables
    direct_decode = direct.direct_decode

    def track_packed(q_base, q_group, k_near, v_near, k_distant, v_distant, **kwargs):
        assert kwargs["distant_k_is_bucketed"]
        packed.append(v_distant.shape[1])
        return packed_decode(q_base, q_group, k_near, v_near, k_distant, v_distant, **kwargs)

    def track_tables(boundary, group_size, *args):
        table_args.append((boundary, group_size))
        return correction_tables(boundary, group_size, *args)

    def track_direct(q_base, q_group, key, value, *args, **kwargs):
        assert key is cache.layers[0].keys and value is cache.layers[0].values
        launches.append((key.shape[2], kwargs["boundary"], kwargs["split_tokens"], kwargs["block_n"]))
        return direct_decode(q_base, q_group, key, value, *args, **kwargs)

    def forward_steps():
        nonlocal cache
        cache = DynamicCache(config=model.config)
        cache.update(past_k, past_v, 0)
        logits = []
        for step in range(steps):
            pos = prompt_length + step
            inputs = {}
            if any(position_offsets):
                inputs["position_ids"] = torch.tensor([[pos + offset] for offset in position_offsets], device="cuda")
                if batch == 2:
                    physical_pos = pos + int(step == steps - 1)
                    inputs["cache_position"] = torch.tensor([physical_pos], device="cuda")
            if num_heads == 16 and step == steps - 1:
                inputs["attention_mask"] = torch.ones(batch, pos + 1, device="cuda", dtype=torch.long)
                inputs["attention_mask"][:, 0] = 0
            keys, values = cache.layers[0].keys, cache.layers[0].values
            out = model(
                input_ids=tokens[:, step : step + 1], past_key_values=cache, use_cache=True,
                logits_to_keep=1, **inputs,
            )
            assert out.past_key_values is cache and cache.get_seq_length() == pos + 1
            assert torch.equal(cache.layers[0].keys[:, :, :pos], keys)
            assert torch.equal(cache.layers[0].values[:, :, :pos], values)
            logits.append(out.logits)
        return logits, cache.layers[0].keys, cache.layers[0].values

    monkeypatch.setattr(backend, "fused_jetlong_decode", track_packed)
    monkeypatch.setattr(direct, "correction_tables", track_tables)
    monkeypatch.setattr(direct, "direct_decode", track_direct)
    actual_logits, actual_k, actual_v = forward_steps()
    geometry = (512, 32) if num_heads == 16 else (1024, 64)
    assert launches == [(length, boundary, *geometry) for length, boundary, _ in direct_calls]
    assert table_args == [(boundary, group_size) for _, boundary, group_size in direct_calls]
    assert packed == packed_lengths

    monkeypatch.setattr(backend, "try_direct_jetlong_decode", lambda *args, **kwargs: None)
    packed_logits, packed_k, packed_v = forward_steps()
    assert torch.equal(actual_k, packed_k) and torch.equal(actual_v, packed_v)
    direct_lengths = {length for length, _, _ in direct_calls}
    for step, (actual, expected) in enumerate(zip(actual_logits, packed_logits, strict=True)):
        atol = 0.07 if prompt_length + step + 1 in direct_lengths else 0.0
        torch.testing.assert_close(actual, expected, atol=atol, rtol=0)


@pytest.mark.parametrize(("dtype", "heads", "split_tokens", "block_n"), [
    (torch.bfloat16, 16, 512, 32),
    (torch.float16, 32, 1024, 64),
])
@torch.inference_mode()
def test_direct_decode_batch_rows_with_independent_cache_strides(dtype, heads, split_tokens, block_n):
    _require_fa4_sm90()
    from jetlm.kernels.direct_decode_sm90 import correction_tables, direct_decode

    length, boundary, group = 1107, 1025, 3
    torch.manual_seed(12)
    q_base = torch.randn(2, 1, heads, 128, device="cuda", dtype=dtype)
    inv_freq = torch.rand(64, device="cuda", dtype=torch.float32)
    q_pos = torch.tensor([[length - 1], [length + 5]], device="cuda", dtype=torch.float32)
    delta_q = torch.floor(q_pos / group) - q_pos
    q_group = _correction_rotate_ref(q_base.transpose(1, 2), delta_q, inv_freq).transpose(1, 2).contiguous()
    key = torch.randn(4, 8, 2 * length, 128, device="cuda", dtype=dtype)[::2, :, ::2, :]
    value = torch.randn(length, 4, 8, 128, device="cuda", dtype=dtype)[:, 1::2].permute(1, 2, 0, 3)
    cos, sin = correction_tables(boundary, group, inv_freq, dtype)
    options = dict(boundary=boundary, split_tokens=split_tokens, block_n=block_n)

    out, lse = direct_decode(q_base, q_group, key, value, cos, sin, **options)
    for sample in (slice(0, 1), slice(1, 2)):
        expected, expected_lse = direct_decode(
            q_base[sample], q_group[sample], key[sample], value[sample], cos, sin, **options,
        )
        _assert_allclose(out[sample], expected, atol=2e-3)
        _assert_allclose(lse[sample], expected_lse, atol=2e-5, rtol=1e-5)

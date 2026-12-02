# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from jetlm.modeling import load_jetlong, loader
from jetlm.modeling.jetlong import Qwen3JetLongForCausalLM
from jetlm.modeling.jetlong_fused import Qwen3JetLongFusedForCausalLM


def set_cuda(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    get_capability = Mock(return_value=capability)
    monkeypatch.setattr(torch.cuda, "get_device_capability", get_capability)
    return get_capability


def make_variant(tmp_path, method):
    base = tmp_path / "Qwen3-1.7B-Base"
    variant = tmp_path / f"{base.name}-{method}"
    base.mkdir()
    variant.mkdir()
    (variant / "config.json").write_text(json.dumps({"model_type": "qwen3", "jetlong": {"w": 80, "w_0": 16}}))
    return base, variant


@pytest.mark.parametrize(
    "capability,method,attention,package,flash_version,flash_module,model_class",
    [
        (
            (9, 0), "jetlong_fused", "sdpa", "flash-attn-4", "4.0.0b10",
            "flash_attn.cute.interface", Qwen3JetLongFusedForCausalLM,
        ),
        (
            (10, 0), "jetlong", "flash_attention_2", "flash-attn", "2.8.3+cu130",
            "flash_attn.flash_attn_interface", Qwen3JetLongForCausalLM,
        ),
    ],
)
def test_load_jetlong_selects_variant(
    tmp_path, monkeypatch, capability, method, attention, package, flash_version, flash_module, model_class
):
    get_capability = set_cuda(monkeypatch, capability)
    base, variant = make_variant(tmp_path, method)
    flash_import = Mock()
    monkeypatch.setattr(loader, "import_module", flash_import)
    version_lookup = Mock(return_value=flash_version)
    monkeypatch.setattr(loader, "version", version_lookup)
    model_load = Mock()
    monkeypatch.setattr(model_class, "from_pretrained", model_load)
    tokenizer = SimpleNamespace(pad_token=None, eos_token="<eos>")
    tokenizer_load = Mock(return_value=tokenizer)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_load)

    assert load_jetlong(base) == (model_load.return_value, tokenizer)

    device = torch.device("cuda:2")
    get_capability.assert_called_once_with(device)
    flash_import.assert_called_once_with(flash_module)
    version_lookup.assert_called_once_with(package)
    tokenizer_load.assert_called_once_with(variant, local_files_only=True)
    assert tokenizer.pad_token == tokenizer.eos_token
    config = model_load.call_args.kwargs["config"]
    assert config.jetlong == {"w": 80, "w_0": 16}
    model_load.assert_called_once_with(
        variant, config=config, attn_implementation=attention,
        device_map={"": device}, dtype=torch.bfloat16, local_files_only=True,
    )


@pytest.mark.parametrize(
    "capability,flash_version", [((8, 0), None), ((9, 0), None), ((10, 0), None), ((9, 0), "4.0.0b19")]
)
def test_load_jetlong_uses_sdpa_without_compatible_extra(tmp_path, monkeypatch, capability, flash_version):
    get_capability = set_cuda(monkeypatch, capability)
    base = tmp_path / "checkpoint"
    Qwen3Config(max_position_embeddings=32768).save_pretrained(base)
    flash_import = Mock()
    monkeypatch.setattr(loader, "import_module", flash_import)
    version_lookup = (
        Mock(side_effect=loader.PackageNotFoundError) if flash_version is None else Mock(return_value=flash_version)
    )
    monkeypatch.setattr(loader, "version", version_lookup)
    model_load = Mock()
    monkeypatch.setattr(Qwen3JetLongForCausalLM, "from_pretrained", model_load)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", Mock(return_value=SimpleNamespace(pad_token="[PAD]")))

    load_jetlong(base, device="cuda:3")

    get_capability.assert_called_once_with(torch.device("cuda:3"))
    flash_import.assert_not_called()
    args, kwargs = model_load.call_args
    assert args == (base,)
    assert kwargs["attn_implementation"] == "sdpa"
    assert kwargs["config"].jetlong == {"w": 32768, "w_0": 2048, "yarn_alpha": 1, "yarn_beta": 32}
    assert kwargs["config"].max_position_embeddings == 131072


def test_load_jetlong_forwards_hub_id(monkeypatch):
    checkpoint = "org/test-qwen3"
    config_load = Mock(return_value=Qwen3Config())
    tokenizer_load = Mock(return_value=SimpleNamespace(pad_token="[PAD]"))
    model_load = Mock()
    monkeypatch.setattr(AutoConfig, "from_pretrained", config_load)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_load)
    monkeypatch.setattr(Qwen3JetLongForCausalLM, "from_pretrained", model_load)

    load_jetlong(checkpoint, device="cpu", local_files_only=True)

    config_load.assert_called_once_with(checkpoint, local_files_only=True, trust_remote_code=False)
    tokenizer_load.assert_called_once_with(checkpoint, local_files_only=True)
    assert model_load.call_args.args == (checkpoint,)
    assert model_load.call_args.kwargs["local_files_only"] is True


def test_load_jetlong_reports_broken_hopper_install(tmp_path, monkeypatch):
    set_cuda(monkeypatch, (9, 0))
    base, _ = make_variant(tmp_path, "jetlong_fused")
    monkeypatch.setattr(loader, "version", Mock(return_value="4.0.0b10"))
    monkeypatch.setattr(loader, "import_module", Mock(side_effect=OSError("incompatible CUDA library")))
    with pytest.raises(ImportError, match=r"jet-long\[hopper\]"):
        load_jetlong(base)


def test_load_stock_checkpoint_and_generate_on_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    checkpoint = tmp_path / "stock-qwen3"
    config = Qwen3Config(
        vocab_size=8,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        eos_token_id=1,
    )
    stock = Qwen3ForCausalLM(config).eval()
    stock.save_pretrained(checkpoint)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1}, unk_token="[UNK]")),
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    tokenizer.save_pretrained(checkpoint)

    model, tokenizer = load_jetlong(checkpoint, dtype=torch.float32)
    assert isinstance(model, Qwen3JetLongForCausalLM)
    assert model.device.type == "cpu"
    assert model.model.rotary_emb.jetlong_w == 32768
    assert tokenizer.pad_token == tokenizer.eos_token
    short = torch.tensor([[2, 3, 4]])
    with torch.inference_mode():
        torch.testing.assert_close(model(short).logits, stock(short).logits)
        generated = model.generate(
            short, attention_mask=torch.ones_like(short), pad_token_id=1,
            eos_token_id=None, max_new_tokens=2, do_sample=False,
        )
    assert generated.shape == (1, 5)

    # Force a transition into extended attention with a tiny checkpoint.
    config.jetlong = {"w": 4, "w_0": 2}
    config.save_pretrained(checkpoint)
    model, _ = load_jetlong(checkpoint, dtype=torch.float32)
    tokens = torch.tensor([[2, 3, 4, 5, 6, 7, 2, 3]])
    with torch.inference_mode():
        prefill = model(tokens, use_cache=True)
        cached = model(tokens[:, :3], use_cache=True).past_key_values
        model(tokens[:, 3:-1], past_key_values=cached, use_cache=True)
        decode = model(tokens[:, -1:], past_key_values=cached, use_cache=True)
    assert model.model.rotary_emb.jetlong_w == 4
    assert decode.past_key_values.get_seq_length() == tokens.shape[1]
    torch.testing.assert_close(decode.logits[:, -1], prefill.logits[:, -1], atol=1e-5, rtol=1e-5)

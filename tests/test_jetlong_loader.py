# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoTokenizer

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
    "capability,method,attention,flash_module,model_class",
    [
        ((9, 0), "jetlong_fused", "sdpa", "flash_attn.cute.interface", Qwen3JetLongFusedForCausalLM),
        ((10, 0), "jetlong", "flash_attention_2", "flash_attn.flash_attn_interface", Qwen3JetLongForCausalLM),
    ],
)
def test_load_jetlong_selects_variant(tmp_path, monkeypatch, capability, method, attention, flash_module, model_class):
    get_capability = set_cuda(monkeypatch, capability)
    base, variant = make_variant(tmp_path, method)
    flash_import = Mock()
    monkeypatch.setattr(loader, "import_module", flash_import)
    flash_version = Mock(return_value="4.0.0b10")
    monkeypatch.setattr(loader, "version", flash_version)
    model_load = Mock()
    monkeypatch.setattr(model_class, "from_pretrained", model_load)
    tokenizer = SimpleNamespace(pad_token=None, eos_token="<eos>")
    tokenizer_load = Mock(return_value=tokenizer)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_load)

    assert load_jetlong(base) == (model_load.return_value, tokenizer)

    device = torch.device("cuda:2")
    get_capability.assert_called_once_with(device)
    flash_import.assert_called_once_with(flash_module)
    if capability == (9, 0):
        flash_version.assert_called_once_with("flash-attn-4")
    else:
        flash_version.assert_not_called()
    tokenizer_load.assert_called_once_with(variant, local_files_only=True)
    assert tokenizer.pad_token == tokenizer.eos_token
    config = model_load.call_args.kwargs["config"]
    assert config.jetlong == {"w": 80, "w_0": 16}
    model_load.assert_called_once_with(
        variant, config=config, attn_implementation=attention,
        device_map={"": device}, dtype=torch.bfloat16, local_files_only=True,
    )


def test_load_jetlong_requires_supported_cuda_device(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        load_jetlong(tmp_path)

    set_cuda(monkeypatch, (8, 0))
    with pytest.raises(RuntimeError, match="capability 8.0"):
        load_jetlong(tmp_path)


def test_load_jetlong_reports_missing_variant(tmp_path, monkeypatch):
    set_cuda(monkeypatch, (10, 0))
    with pytest.raises(FileNotFoundError, match="setup_model_variants.sh"):
        load_jetlong(tmp_path / "Qwen3-1.7B-Base")


def test_load_jetlong_reports_wrong_hopper_environment(tmp_path, monkeypatch):
    set_cuda(monkeypatch, (9, 0))
    base, _ = make_variant(tmp_path, "jetlong_fused")
    monkeypatch.setattr(loader, "version", lambda name: "4.0.0b19")
    with pytest.raises(ImportError, match="Hopper environment.*4.0.0b10"):
        load_jetlong(base)

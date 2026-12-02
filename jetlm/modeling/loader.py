# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load a Qwen3 checkpoint with Jet-Long attention."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from .jetlong import Qwen3JetLongForCausalLM


_DEFAULT_JETLONG_CONFIG = {"w": 32768, "w_0": 2048, "yarn_alpha": 1, "yarn_beta": 32}


def _has_flash_attention(package: str, expected_version: str, module: str, extra: str) -> bool:
    try:
        installed = version(package)
    except PackageNotFoundError:
        return False
    if installed.partition("+")[0] != expected_version:
        return False

    try:
        import_module(module)
    except (ImportError, OSError) as exc:
        raise ImportError(f"Could not import {package}=={expected_version}. Check the jet-long[{extra}] setup.") from exc
    return True


def load_jetlong(
    base_model_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
    local_files_only: bool = False,
):
    """Load a local Qwen3 checkpoint or a Hub model ID and return (model, tokenizer).

    Use the current CUDA device when available, or CPU otherwise. Compatible
    Hopper and Blackwell installations select their optimized model paths.
    A local checkpoint can supply its own ``jetlong`` config, including through
    a sibling variant created by the repository's model setup script.
    """
    from transformers import AutoConfig, AutoTokenizer, Qwen3Config

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    method, attention, model_class = "jetlong", "sdpa", Qwen3JetLongForCausalLM
    if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
        capability = torch.cuda.get_device_capability(device)
        if capability == (9, 0) and _has_flash_attention("flash-attn-4", "4.0.0b10", "flash_attn.cute.interface", "hopper"):
            from .jetlong_fused import Qwen3JetLongFusedForCausalLM

            method, model_class = "jetlong_fused", Qwen3JetLongFusedForCausalLM
        elif capability == (10, 0) and _has_flash_attention(
            "flash-attn", "2.8.3", "flash_attn.flash_attn_interface", "blackwell"
        ):
            attention = "flash_attention_2"

    base = Path(base_model_dir).expanduser()
    variant = base.parent / f"{base.name}-{method}"
    prepared = (variant / "config.json").is_file()
    checkpoint = base_model_dir
    if prepared or isinstance(base_model_dir, Path) or base.is_absolute() or base.is_dir():
        checkpoint = variant if prepared else base
        local_files_only = True

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=local_files_only, trust_remote_code=False)
    if not isinstance(config, Qwen3Config):
        raise ValueError(f"Jet-Long requires a Qwen3 checkpoint, got {config.model_type!r}")
    if getattr(config, "jetlong", None) is None and not prepared:
        config.jetlong = _DEFAULT_JETLONG_CONFIG.copy()
        config.max_position_embeddings = max(config.max_position_embeddings, 131072)
    jetlong_config = getattr(config, "jetlong", None)
    if not isinstance(jetlong_config, dict) or not {"w", "w_0"} <= jetlong_config.keys():
        raise ValueError(f"Expected a Jet-Long configuration with w and w_0 in {checkpoint}")

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = model_class.from_pretrained(
        checkpoint,
        config=config,
        attn_implementation=attention,
        device_map={"": device},
        dtype=dtype,
        local_files_only=local_files_only,
    )
    return model, tokenizer

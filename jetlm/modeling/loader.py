# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the Jet-Long variant for the current CUDA device."""

from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import torch


def load_jetlong(base_model_dir: str | Path, *, dtype: torch.dtype = torch.bfloat16):
    """Load a materialized Jet-Long model and tokenizer on the current CUDA device.

    Pass the base checkpoint directory, such as ``model_cache/Qwen3-1.7B-Base``.
    The sibling variant directories are created by ``scripts/model/setup_model_variants.sh``.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("Automatic Jet-Long loading requires a CUDA device")

    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    if capability == (9, 0):
        from .jetlong_fused import Qwen3JetLongFusedForCausalLM as model_class

        method, attention = "jetlong_fused", "sdpa"
        flash_module = "flash_attn.cute.interface"
        dependency = 'the Hopper environment (the "fused" extra and flash-attn-4==4.0.0b10)'
    elif capability == (10, 0):
        from .jetlong import Qwen3JetLongForCausalLM as model_class

        method, attention = "jetlong", "flash_attention_2"
        flash_module = "flash_attn.flash_attn_interface"
        dependency = "the Blackwell environment with flash-attn==2.8.3"
    else:
        raise RuntimeError(
            "Automatic Jet-Long loading supports Hopper SM90 and Blackwell SM100. "
            f"{device} has CUDA capability {capability[0]}.{capability[1]}."
        )

    base = Path(base_model_dir).expanduser()
    variant = base.parent / f"{base.name}-{method}"
    if not (variant / "config.json").is_file():
        raise FileNotFoundError(
            f"Jet-Long config missing at {variant / 'config.json'}. "
            "Run scripts/model/setup_model_variants.sh and pass the base checkpoint directory."
        )

    try:
        if method == "jetlong_fused" and version("flash-attn-4") != "4.0.0b10":
            raise ImportError("Unexpected Hopper FlashAttention-4 version")
        import_module(flash_module)
    except (ImportError, OSError) as exc:
        raise ImportError(f"Loading {method} requires {dependency}. See the Jet-Long README.") from exc

    from transformers import AutoTokenizer, Qwen3Config

    config = Qwen3Config.from_pretrained(variant, local_files_only=True)
    if not getattr(config, "jetlong", None):
        raise ValueError(f"Expected a Jet-Long configuration in {variant / 'config.json'}")

    tokenizer = AutoTokenizer.from_pretrained(variant, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = model_class.from_pretrained(
        variant, config=config, attn_implementation=attention,
        device_map={"": device}, dtype=dtype, local_files_only=True,
    )
    return model, tokenizer

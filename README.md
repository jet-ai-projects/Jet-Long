



# [NeurIPS 2026] Jet-Long: Efficient Long-Context Extension with Dynamic Bifocal RoPE
<div align="center">
  <a href="https://arxiv.org/abs/2607.07740"><img src="https://img.shields.io/static/v1?label=arXiv&message=Jet-Long&color=red&logo=arxiv" alt="arXiv Paper"></a> &ensp;
  <a href="https://huggingface.co/papers/2607.07740"><img src="https://img.shields.io/static/v1?label=Hugging%20Face&message=Paper&color=yellow&logo=huggingface" alt="Hugging Face Paper"></a> &ensp;
  <a href="https://jet-ai-projects.github.io/Jet-Long/"><img src="https://img.shields.io/static/v1?label=Project&message=Page&color=green" alt="Project Page"></a>
</div>

## 1. 💡 Introduction

https://github.com/user-attachments/assets/52d59246-f648-4fda-91b5-aa007cc2c30a

### News

- \[2026.11.22\] We released the Jet-Long[project page](https://jet-ai-projects.github.io/Jet-Long/).
- \[2026.09.28\] Jet-Long was accepted by NeurIPS 2026.
- \[2026.05.21\] We released Jet-Long.

### Contents

+ [2. Installation](#2-installation)
+ [3. Quick Evaluation (Qwen3-1.7B-Base)](#3-quick-evaluation-qwen3-17b-base)
+ [4. Shipped methods](#4-shipped-methods)
+ [5. How a method is composed on top of a Qwen3 Base](#5-how-a-method-is-composed-on-top-of-a-qwen3-base)
+ [6. Hardware Requirements](#6-hardware-requirements)
+ [7. Project Structure](#7-project-structure)
+ [8. Acknowledgements](#8-acknowledgements)
+ [9. Contact](#9-contact)
+ [10. Contributing](#10-contributing)
+ [11. License](#11-license)
+ [12. BibTeX](#12-bibtex)

## 2. Installation

```bash
git clone https://github.com/jet-ai-projects/jet-long.git
cd jet-long
```

Install the Python runtime with Python 3.10 or later.

```bash
python -m pip install .
```

With Git installed, you can also install directly from GitHub.

```bash
python -m pip install 'jet-long @ git+https://github.com/jet-ai-projects/Jet-Long.git@jetlong-generic-kernels'
```

To select a GPU extra, replace `jet-long` in that command with
`jet-long[hopper]`, `jet-long[blackwell]`, or `jet-long[blackwell,blackwell-fa4]`
and follow the GPU setup below.

To build a wheel for another environment, run `python -m pip wheel --no-deps .`
and install the resulting wheel with pip. The distribution is named
`jet-long` and the Python import is `jetlm`.

Load a base Qwen3 checkpoint from a local directory or the Hugging Face Hub.

```python
from jetlm.modeling import load_jetlong

model, tokenizer = load_jetlong("Qwen/Qwen3-1.7B-Base")
inputs = tokenizer("Explain how flash attention works.", return_tensors="pt").to(model.device)
tokens = model.generate(**inputs, max_new_tokens=64)
print(tokenizer.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

The loader defaults to BF16 on the current CUDA device or CPU. Pass
`device="cpu"`, `device="cuda:1"` or a different `dtype` to override it.
Use `local_files_only=True` for an offline Hub cache lookup. The base install
supports Jet-Long with PyTorch attention and the shared kernels available on
the device. It requires no FlashAttention, CuTe, or evaluation packages.
For a CPU-only environment, install PyTorch from its CPU wheel index before
installing Jet-Long.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

### Optional GPU fast paths

The GPU configurations use Python 3.12 and PyTorch 2.9.1 built for CUDA 13.
Create a separate Python environment for each configuration.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
```

| GPU | pip extra | Fast paths |
|---|---|---|
| Hopper SM90 (H100) | `hopper` | FA4 b10 and CuTe prefill and decode |
| Blackwell SM100 (B200, GB200) | `blackwell` | FA2 2.8.3 and the Blackwell prefill and decode kernels |
| Blackwell SM100 (B200, GB200) | `blackwell,blackwell-fa4` | Adds native FA4 b19 prefill |

On Hopper, install the extra and make the CUDA 13 toolkit and a C++ compiler
available. The fused prefill merge compiles on first use and uses the PyTorch
extension cache. Set `JETLM_TORCH_EXTENSIONS_DIR` to choose another cache.

```bash
python -m pip install '.[hopper]'
```

On Blackwell, first install a matching
[FlashAttention 2.8.3 wheel](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3)
for your PyTorch, Python and machine architecture. To build FA2 from source,
make the CUDA toolkit and a C++ compiler available and run these commands
after installing the CUDA PyTorch wheel.

```bash
python -m pip install packaging psutil ninja setuptools wheel
FLASH_ATTENTION_FORCE_BUILD=TRUE python -m pip install --no-build-isolation 'flash-attn==2.8.3'
python -m pip install '.[blackwell]'
```

To add native FlashAttention-4 prefill in that Blackwell environment, run
`python -m pip install '.[blackwell,blackwell-fa4]'`. The Hopper and
Blackwell FA4 extras pin different versions of FlashAttention and CuTe DSL.

The loader detects the GPU and installed FlashAttention stack when it loads
the model. The Blackwell kernels support grouped-query attention and padded
batches. Dense BF16 single-token decode retains its SM100 specialization for
batch sizes 1 and 2 with 16 or 32 query heads, 8 KV heads, and head dimension 128.
Dense batch-two decode adopts a bounded KV buffer on the first extended step
with at least 128K cached tokens. Set `JETLM_JETLONG_BLACKWELL=0` in the FA2
environment to select the original FA2 implementation.

The `fused` extra remains available for existing environments that install
FA4 b10 separately. For direct loading of a prepared `jetlong_fused` variant,
use `attn_implementation="sdpa"`.

### Benchmarking fused throughput

Measure prefill throughput and CUDA-graphed decode-kernel latency. The
`jetlong_fused` commands run in the fused env; the FA2 baselines run in the default
env (the two environments are mutually exclusive), so each comparison is two
processes:

```bash
# Prefill throughput (full-forward tok/s) — fused vs FA2 baseline, across lengths:
python scripts/throughput/bench_prefill_throughput.py --model_path model_cache/Qwen3-8B-Base-jetlong_fused --attn sdpa            # fused env
python scripts/throughput/bench_prefill_throughput.py --model_path model_cache/Qwen3-8B-Base --attn flash_attention_2            # default env

# Generation throughput (decode-kernel latency, CUDA-graphed) — fused vs single-FA2-decode baseline:
python scripts/throughput/bench_cute_decode_sm90_jetlong.py --cuda-graph --nheads 32 --nheads-kv 8 --head-dim 128                # fused env
python scripts/throughput/bench_fa2_decode_baseline.py --cuda-graph --nheads 32 --nheads-kv 8 --head-dim 128                     # default env
```

Prefill should get ~1.24–1.31× FA2 speedup past 32K.

> **Generation throughput shows no loss vs FA2 at the attention-kernel level** — the
> fused decode measures at parity with or faster than a single FA2 decode (6–15%
> faster across 32K–131K on H100), and attention is a very small portion of the per-token cost, so end-to-end is ≈1.0× FA2 (note that measuring *full* end-to-end generation throughput directly requires manually capturing a full CUDA graph of the decode loop).

## 3. Quick Evaluation (Qwen3-1.7B-Base)

Below is the complete from-scratch evaluation of the Qwen3-1.7B + jetlong row on all three benchmarks. All commands are run from the repo root with the python env activated.

Install the evaluation dependencies from the repository after installing the
Blackwell extra. This also installs the Jet-Long fork of the evaluation harness.

```bash
python -m pip install -r requirements-eval.txt
```

### Step 1: Materialize the model_cache

```bash
bash scripts/model/setup_model_variants.sh
```

### Step 2: Fetch eval data

RULER-500 and PG-19-subsample are hosted on the HF Hub and downloaded into
`processed_data/` via a single dispatcher:

| Dataset | HF repo | Local path |
|---|---|---|
| `ruler` | [`jet-ai/RULER-500`](https://huggingface.co/datasets/jet-ai/RULER-500) | `processed_data/RULER-data/` |
| `pg19sub` | [`jet-ai/pg19-subsample`](https://huggingface.co/datasets/jet-ai/pg19-subsample) | `processed_data/PG-19-subsample/` |

```bash
bash scripts/data/download_data.sh
```

### Step 3: Run RULER

```bash
# One launcher per (size, method) under scripts/eval/ruler/
bash scripts/eval/ruler/qwen1d7B_base_jetlong.sh
```

### Step 4: Run PG-19 perplexity (anchored growing window, 1k → 131k)

```bash
MODEL_PATH=model_cache/Qwen3-1.7B-Base-jetlong bash scripts/eval/ppl/pg19_ppl_local.sh
```

### Step 5: Run HELMET-RAG (8 GPUs, 4 RAG sub-tasks × 5 lengths)

First clone the upstream HELMET repo + data:

```bash
bash scripts/eval/helmet/set_up_helmet.sh
bash scripts/eval/helmet/run_helmet.sh Qwen3-1.7B-Base-jetlong
```

### Evaluating `jetlong_fused`

`jetlong_fused` reuses the `model_cache` and data from Steps 1–2, but runs RULER
from the fused conda env (`jtl-fused`, see [Section 2](#2-installation)) because
the kernel needs `flash_attn.cute`:

```bash
conda activate jtl-fused
bash scripts/eval/ruler/qwen1d7B_base_jetlong_fused.sh
```

The loader selects `attn_implementation="sdpa"` for the fused Hopper model.
The launcher uses `--eval_batch_size 8` to evaluate contexts of 32K and above
one sequence at a time. `--prefill_chunk_size 16384` keeps the 128K prefill
within one H100. The shared attention path also supports left-padded batches.
Eligible dense workloads use the Hopper CuTe specializations.

## 4. Shipped methods

| Method | Mechanism | Config knobs |
|---|---|---|
| `yarn` | YaRN NTK-by-parts via stock HF `rope_scaling` | `factor=4`, `original_max_position_embeddings=32768` |
| `dntk` | Dynamic NTK via stock HF `rope_scaling` | `factor=4`, dynamic |
| `selfext` | SelfExtend bi-level attention (Jin et al., ICML 2024) | `window_size=1024`, `group_size=8` |
| `dca` | Dual Chunk Attention (An et al., ICML 2024) | `chunk_size=20480`, `local_window=4096` |
| `jetlong` | Jet-Long with position grouping `G=⌈L/w⌉` | `w=32768`, `w_0=2048` |
| `jetlong_freq` | JetLongFreq — frequency-domain variant: Dynamic Squeeze + YaRN softmax temperature | `w=32768`, `w_0=2048` |
| `jetlong_fused` | Jet-Long with the optional Hopper CuTe specialization | `w=32768`, `w_0=2048` |

`jetlong` and `jetlong_fused` split prefill into nearby and distant attention
regions and merge their softmax normalization in FP32. `jetlong_freq` uses
YaRN frequency interpolation for distant tokens and keeps its three-pass
FlashAttention prefill.
See [`jetlm/modeling/jetlong/modeling_qwen3_jetlong.py`](jetlm/modeling/jetlong/modeling_qwen3_jetlong.py)
and [`jetlm/modeling/jetlong_freq/modeling_qwen3_jetlong_freq.py`](jetlm/modeling/jetlong_freq/modeling_qwen3_jetlong_freq.py)
for details.

## 5. How a method is composed on top of a Qwen3 Base

Every variant is a standard HuggingFace model directory at
`model_cache/<variant>/`. The trick is that we never copy a 4 B / 8 B
checkpoint: each variant is *materialized as a directory of symlinks* by
`scripts/model/setup_model_variants.sh`, which sources three things:

| File in `model_cache/<variant>/` | Symlink target | What it changes |
|---|---|---|
| `model-*.safetensors`, `*.safetensors.index.json`, `tokenizer*`, `merges.txt`, `vocab.json`, `generation_config.json`, `LICENSE`, `README.md` | `model_cache/<base>/` (the bare Qwen3 checkpoint from HF) | nothing — these are shared verbatim across every variant of a given size |
| `config.json` | `model_configs/<variant>/config.json` | per-(size, method) overrides: method-specific knobs, `architectures`, `auto_map`, optional `rope_scaling` |
| `modeling_qwen3_<method>.py` (only when the method ships custom code) | `jetlm/modeling/<method>/modeling_qwen3_<method>.py` | one canonical modeling implementation per method, shared across all sizes that use it |

The split keeps the per-method implementation in one place
(`jetlm/modeling/<method>/`) while letting each (size, method) pair carry its
own small `config.json` for the architecture dimensions and method knobs that
differ per size.

### Two flavors of `config.json`

**Config-only methods** (`yarn`, `dntk`) use HF's stock `rope_scaling` field
and the unmodified `Qwen3ForCausalLM` class — no custom modeling code:
```jsonc
{
  "architectures": ["Qwen3ForCausalLM"],
  "rope_scaling": {"rope_type": "yarn", "factor": 4.0,
                   "original_max_position_embeddings": 32768},
  "rope_theta": 1000000, "max_position_embeddings": 131072,
  // ...base dims unchanged...
}
```

**Methods with custom modeling code** (`selfext`, `dca`, `jetlong`,
`jetlong_freq`) add `auto_map` so HF's `from_pretrained(...,
trust_remote_code=True)` picks up the sibling modeling file at load time, plus
a method-specific knob block:
```jsonc
{
  "architectures": ["Qwen3JetLongForCausalLM"],
  "auto_map": {
    "AutoModelForCausalLM": "modeling_qwen3_jetlong.Qwen3JetLongForCausalLM"
  },
  "jetlong": {"w": 32768, "w_0": 2048, "yarn_alpha": 1, "yarn_beta": 32},
  "rope_scaling": null,
  // ...base dims unchanged...
}
```

The string `"modeling_qwen3_jetlong.Qwen3JetLongForCausalLM"` is a bare file
name plus class name — not a Python import path. HF expects the file
*adjacent to* `config.json` at load time, which is exactly what the modeling
symlink provides.

### Load from Python

`load_jetlong()` accepts a standard Qwen3 Base checkpoint and attaches the
default Jet-Long window settings. If a matching local sibling variant exists,
it uses that variant's configuration and weights. A local checkpoint can also
carry its own `jetlong` config.

```python
from jetlm.modeling import load_jetlong

model, tokenizer = load_jetlong("model_cache/Qwen3-1.7B-Base")
```

### What a materialized variant looks like

After `bash scripts/model/setup_model_variants.sh`, a variant like
`Qwen3-1.7B-Base-jetlong` becomes a flat directory of symlinks:
```
model_cache/Qwen3-1.7B-Base-jetlong/
├── config.json                → ../../model_configs/Qwen3-1.7B-Base-jetlong/config.json
├── modeling_qwen3_jetlong.py  → ../../jetlm/modeling/jetlong/modeling_qwen3_jetlong.py
├── model.safetensors          → ../Qwen3-1.7B-Base/model.safetensors
├── tokenizer.json             → ../Qwen3-1.7B-Base/tokenizer.json
└── ... (other tokenizer + generation_config + LICENSE files)
```

From any caller — our eval scripts, the upstream HELMET driver, or a plain
Python REPL — loading is just:
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained(
    "model_cache/Qwen3-1.7B-Base-jetlong",
    trust_remote_code=True,
    attn_implementation="flash_attention_2",
    torch_dtype="bfloat16",
)
tokenizer = AutoTokenizer.from_pretrained("model_cache/Qwen3-1.7B-Base-jetlong")
```
HF reads `config.json`, sees `auto_map`, copies the sibling
`modeling_qwen3_jetlong.py` into its trust-remote-code module cache, imports
`Qwen3JetLongForCausalLM`, and loads the base weights into it. Because we
only overrode rotary embedding + attention forward and kept every other
module verbatim, the pretrained safetensors load cleanly with no key
mismatches.

### Inside the modeling subpackage

Each `jetlm/modeling/<method>/` subpackage subclasses HF's vanilla Qwen3
modules and overrides only what the method needs. For example
[`jetlm/modeling/jetlong/modeling_qwen3_jetlong.py`](jetlm/modeling/jetlong/modeling_qwen3_jetlong.py)
exports 5 classes (`Qwen3JetLongAttention`, `Qwen3JetLongDecoderLayer`,
`Qwen3JetLongForCausalLM`, `Qwen3JetLongModel`,
`Qwen3JetLongRotaryEmbedding`) — every other building block (`Qwen3MLP`,
`Qwen3RMSNorm`, etc.) is imported unchanged from
`transformers.models.qwen3.modeling_qwen3`. That's why every method is
*training-free*: the weight shapes are byte-identical to the upstream base
checkpoint.

## 6. Hardware Requirements

Jet-Long is inference-only (no fine-tuning), and we run all evaluation on
NVIDIA H100 GPUs. The default experiments in this repo are launched on a
single 8×H100 node for fast iteration; the launchers under `scripts/eval/`
discover the visible GPU count via `nvidia-smi` (or `CUDA_VISIBLE_DEVICES`)
and shard across whatever is present, so the same scripts work on smaller
node counts at the cost of wallclock time.

## 7. Project Structure

```
jetlm/
  constant.py               # repo-wide version-string + W&B result-log suffix
  evaluation/
    meta_eval.py            # entry for RULER + lm-eval-harness configs
    ruler/                  # RULER evaluator (custom)
    ppl/                    # PG-19 anchored growing-window PPL
    helmet/                 # HELMET sharded driver + result aggregator + compat patches
    lm_eval_harness/        # wrapper around lm-eval harness
    configs/                # per-task YAMLs (ruler.yaml + pg19_ppl.yaml)
  kernels/                  # fused FA4 / CuTe SM90 kernels for jetlong_fused (+ csrc/ JIT-built merge)
  modeling/
    wrapper.py              # thin HFModel generate wrapper
    {dca,selfext,jetlong,jetlong_freq,jetlong_fused}/  # one subpackage per method with custom modeling
  utils/                    # distributed, atomic I/O, complete-markers
model_configs/              # per-(size, method) config.json (no modeling code)
scripts/
  data/                     # PG-19 + RULER data prep (download_data.{py,sh}, upload_*_hf.py, subsample/generate)
  model/                    # variant setup + base-model download
  eval/
    ruler/                  # per-(size, method) RULER launcher
    ppl/                    # PG-19 PPL launchers
    helmet/                 # HELMET launcher, GPT-4 judges, set_up_helmet.sh
  throughput/               # fused-vs-FA2 throughput benches + parity check (prefill, decode-kernel latency, CuTe-vs-ref parity)
tests/                      # FA4 CuTe kernel parity tests (test_fa4_cute_kernels.py)
```

## 8. Acknowledgements

We thank the authors of [RULER](https://github.com/NVIDIA/RULER),
[PG-19](https://github.com/google-deepmind/pg19), and
[HELMET](https://github.com/princeton-nlp/HELMET) for the long-context
benchmarks Jet-Long is evaluated on, and the
[Qwen3](https://github.com/QwenLM/Qwen3) team for the open-weights base
models we extend.

## 9. Contact

+ [Han Cai](https://han-cai.github.io/)
+ [Haozhan Tang](https://haozhantang.com/)
+ [Song Han](https://hanlab.mit.edu/songhan)

## 10. Contributing

Please see [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and
Developer Certificate of Origin (DCO) sign-off requirements.

## 11. License

This codebase is released under the [Apache License 2.0](LICENSE).
Third-party dependency notices are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## 12. BibTeX

If you find Jet-Long useful, please cite:

```bibtex
@misc{jetlong2026,
  title={Jet-Long: Efficient Long-Context Extension with Dynamic Bifocal RoPE},
  author={Haozhan Tang and Zerui Wang and Yuxian Gu and Song Han and Han Cai},
  year={2026},
  eprint={2607.07740},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2607.07740},
}
```

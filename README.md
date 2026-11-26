# Ridgeline Estimator

**LLM serving performance analyzer based on the Roofline Model.**  
Point it at a model and GPU — get operator-level memory/compute breakdown, theoretical step time, VRAM footprint, and speculative decoding ROI before you run a single benchmark.

---

## Overview

Modern LLM inference is almost always memory-bandwidth-bound at low batch sizes. Ridgeline Estimator makes this concrete: it computes Arithmetic Intensity (AI = FLOPs / bytes) for every operator in a decode step, plots each one on the roofline curve, and tells you exactly what is limiting throughput and by how much.

```
Attainable Performance = min(AI × BW_peak, F_peak)
```

**What you get per analysis:**

| Output | Description |
|---|---|
| Per-operator AI & bound | Memory-bound vs compute-bound classification for each op |
| Step time (theoretical) | Decode latency floor given hardware peak numbers |
| T\* crossover | Batch size where linear layers flip from memory- to compute-bound |
| VRAM estimate | Weights + KV cache lower bound across TP shards |
| SD speedup | Expected tokens/step and wall-clock speedup for speculative decoding |

**Two interfaces — same math:**
- **Web UI** (`index.html`) — single file, no build step, runs entirely in the browser
- **CLI** (`roofline_cli.py`) — reads vLLM YAML, docker-compose, or Kubernetes manifests directly; outputs a rich terminal table, ASCII roofline chart, or full-screen TUI

---

## Installation

### Web UI

No installation required. Open the file in any modern browser:

```bash
open index.html          # macOS
xdg-open index.html      # Linux
```

Or double-click `index.html` in your file explorer. Chart.js is loaded via CDN — an internet connection is required on first open.

### CLI

**Requirements:** Python 3.8+, no CUDA needed.

```bash
git clone https://github.com/codeboyz12/Ridgeline-estimator.git
cd Ridgeline-estimator

pip install -r requirements.txt
```

**`requirements.txt`**
```
rich>=13.0    # terminal tables, TUI
pyyaml>=6.0  # docker-compose / k8s YAML parsing
```

Verify the install:

```bash
python roofline_cli.py --list-gpus
```

---

## Quick Start

```bash
# Analyze a model directly from HuggingFace
python roofline_cli.py --model Qwen/Qwen3-8B --gpu H100_SXM5

# Full-screen TUI — press Ctrl+C to exit
python roofline_cli.py --model Qwen/Qwen3-8B --gpu H100_SXM5 --tui

# From a running vLLM config
python roofline_cli.py vllm_config.yaml --gpu H100_SXM5 --batch 64

# From a docker-compose file
python roofline_cli.py docker-compose.yml --gpu A100_SXM4

# FP8 weights, FP8 KV cache, tensor parallel across 2 GPUs
python roofline_cli.py --model meta-llama/Llama-3.1-70B \
  --gpu H100_SXM5 --dtype fp8 --kv-dtype fp8 --tp 2

# Speculative decoding with geometric acceptance decay
python roofline_cli.py --model deepseek-ai/DeepSeek-V3 \
  --gpu H200_SXM --sd-method mtp --sd-k 4 \
  --alpha 0.85 --alpha-model geo --beta 0.9
```

---

## CLI Reference

```
positional:
  yaml_file            vLLM config / docker-compose.yml / k8s manifest

hardware:
  --gpu GPU            GPU preset  (default: H100_SXM5)
  --tp N               tensor parallel size  (overrides YAML)

workload:
  --batch N            concurrent decode requests  (default: 32)
  --ctx N              context length in tokens  (default: from YAML or 4096)
  --pref N             chunked-prefill tokens injected per step  (default: 0)

model source:
  --model REPO         HuggingFace repo ID — fetches config.json automatically
  --config PATH        local config.json path — skips network fetch

precision:
  --dtype DTYPE        weight dtype  (fp8 | fp16 | bf16 | int8 | int4)
  --kv-dtype DTYPE     KV cache dtype  (fp16 | fp8 | int8)

speculative decoding:
  --sd-method METHOD   dspark | mtp | draft | eagle | ngram
  --sd-k N             draft length k  (default: 7)
  --alpha F            base acceptance rate α₁  (default: 0.7)
  --alpha-model MODEL  const | geo | linear  (default: const)
  --beta F             geometric decay factor β  (default: 0.9)
  --delta F            linear decay δ per position  (default: 0.05)

calibration:
  --mfu F              model FLOP utilization  (default: 0.5)
  --mbu F              memory bandwidth utilization  (default: 0.8)
  --fixed-ms F         fixed per-step overhead ms  (default: 2.0)

output:
  --tui                full-screen TUI mode — Ctrl+C to exit
  --no-chart           suppress ASCII roofline chart
  --no-color           plain text output
  --list-gpus          print available GPU presets and exit
```

**YAML formats supported:**

| Format | Detection |
|---|---|
| Flat vLLM config | Top-level `model:` key |
| Docker Compose | `services.*.command` containing `--model` |
| Kubernetes | `spec.containers.*.args` list |

**Flag priority:** `--cli flag` > YAML value > built-in default.  
Source of each resolved value is shown inline (`[cli]` / `[yaml]` / `[default]`).

---

## Web UI

### Loading a model

**From HuggingFace** — enter the repo ID and click Fetch:
```
Qwen/Qwen3-8B
meta-llama/Llama-3.1-70B
deepseek-ai/DeepSeek-V3
```

**Manual** — download `config.json` from the HuggingFace Files tab, then paste or upload it.

### Auto-fill from a vLLM command

Paste any vLLM launch command into the vLLM Command field and click **Auto-fill**:

```bash
docker run --gpus all vllm/vllm-openai:latest \
  --model Qwen/Qwen3-8B \
  --dtype fp8 \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 2 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 8192
```

Parsed flags: `--dtype`, `--quantization`, `--kv-cache-dtype`, `--tensor-parallel-size`, `--max-num-seqs`, `--max-num-batched-tokens`, `--max-model-len`, `--speculative-config`.

### Key parameters and their effect

| Parameter | Effect |
|---|---|
| Batch size B | Linear layer AI = 2B / b_w — increasing B improves throughput up to T\* |
| Context length | VRAM KV ∝ B × ctx; prefill TTFT ∝ ctx² |
| Tensor parallel TP | Divides weight bytes and KV heads by TP per GPU |
| FP8 weights | b_w = 1 — halves VRAM, doubles linear layer AI vs FP16 |
| FP8 KV cache | b_kv = 1 — doubles decode attention AI = 2×GQA / b_kv |

---

## Supported Model Architectures

| Feature | Detected from |
|---|---|
| Dense Transformer | all models |
| GQA (Grouped-Query Attention) | `num_key_value_heads` |
| MoE (Mixture of Experts) | `num_experts`, `num_local_experts`, `n_routed_experts` |
| Shared Expert (MoE) | `shared_expert_intermediate_size` |
| MLA — DeepSeek | `kv_lora_rank` *(approximate)* |
| SWA — Sliding Window Attention | `sliding_window` *(flagged, not fully modeled)* |

---

## GPU Presets

| Key | GPU | FP8 TFLOPS | BW (GB/s) | VRAM |
|---|---|---|---|---|
| `GB300` | GB300 (Blackwell) | 4500 | 8000 | 288 GB |
| `H200_SXM` | H200 SXM | 3958 | 4800 | 141 GB |
| `H100_SXM5` | H100 SXM5 | 3958 | 3350 | 80 GB |
| `H100_PCIe` | H100 PCIe | 3026 | 2000 | 80 GB |
| `A100_SXM4` | A100 SXM4 80GB | — | 2000 | 80 GB |
| `A100_PCIe` | A100 PCIe 80GB | — | 1935 | 80 GB |
| `A10G` | A10G | — | 600 | 24 GB |

---

## Math Reference

### Operators modeled per decode step

| Operator | FLOPs | Bytes |
|---|---|---|
| Attn Linear (QKV + O) | `2T(H(n_h+2n_kv)hd + n_h·hd·H)L / TP` | `same / b_w` |
| Decode Attention | `4T·n_h·hd·ctx·L` | `T·ctx·n_kv·hd·2·b_kv·L / TP` |
| Dense FFN (SwiGLU) | `2T·ffn_sz·H·3·L / TP` | `same / b_w` |
| MoE FFN | `2T·top_k·ffn_sz·H·3·L` | `E_act·ffn_sz·H·3·b_w·L` |

### VRAM lower bound

```
VRAM = weights + KV cache
     = total_params × b_w / TP
     + B × ctx × n_kv × hd × 2 × b_kv × L
```

> Not included: activation memory, CUDA context overhead, vLLM KV pool pre-allocation.

### Speculative decoding

```
E[accepted tokens/req] = 1 + α₁ + α₁α₂ + α₁α₂α₃ + ...   (exact product sum)

α per position:
  Constant:          α_i = α
  Geometric decay:   α_i = α₁ × β^(i−1)
  Linear decay:      α_i = max(0, α₁ − δ × (i−1))

Speedup = E[accepted] × baseline_step_ms / sd_step_ms
```

---

## Known Limitations

- TP all-reduce latency and MoE all-to-all communication are not modeled
- MLA (DeepSeek Multi-head Latent Attention) is approximated, not exact
- VRAM is a lower bound — activation memory, CUDA context, and KV pool headroom are excluded
- Prefill attention uses a linear approximation; actual cost is O(ctx²)
- All numbers are theoretical roofline ceilings, not measured wall-clock throughput

---

## References

- Williams et al., 2009 — [Roofline: An Insightful Visual Performance Model](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)
- [vLLM Documentation](https://docs.vllm.ai)
- Dao, 2023 — [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [Llama 3 Model Card](https://github.com/meta-llama/llama3)

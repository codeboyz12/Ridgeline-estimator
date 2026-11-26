# Ridgeline Estimator

> LLM Roofline Analyzer — วิเคราะห์ว่า LLM serving ของคุณถูก bottleneck ด้วย memory bandwidth หรือ compute

ใส่ hardware spec + model config → ได้ทันทีว่าแต่ละ operator อยู่ที่ไหนบน roofline curve, step time ทางทฤษฎี, VRAM ที่ต้องใช้, และ speculative decoding คุ้มหรือเปล่า

**สองรูปแบบ:**
- **Web UI** — `index.html` ไฟล์เดียว ไม่มี build step, เปิด browser แล้วใช้ได้เลย
- **CLI** — `roofline_cli.py` อ่าน vLLM YAML / docker-compose / k8s manifest โดยตรง

---

## Installation

### Web UI

ไม่ต้อง install อะไร — เปิดไฟล์ใน browser:

```bash
open index.html          # macOS
xdg-open index.html      # Linux
# หรือ double-click ไฟล์ใน file explorer
```

### CLI

```bash
# clone
git clone https://github.com/YOUR_USERNAME/ridgeline-estimator
cd ridgeline-estimator

# install dependencies
pip install -r requirements.txt

# ทดสอบ
python roofline_cli.py --model Qwen/Qwen3-8B --gpu H100_SXM5
```

**Dependencies** (`requirements.txt`):
```
rich>=13.0    # pretty terminal output + TUI
pyyaml>=6.0  # YAML parsing (docker-compose, k8s)
```

> Python 3.8+ · ไม่มี CUDA dependency · ทำงานบนเครื่อง dev ได้เลย

---

---

## Roofline Model คืออะไร

Roofline Model เป็นเครื่องมือวิเคราะห์ว่า kernel/operator แต่ละตัวถูกจำกัดด้วยอะไร — **memory bandwidth** หรือ **compute (FLOPS)**

```
Attainable Performance = min(AI × BW_peak, F_peak)
```

- **Arithmetic Intensity (AI)** = FLOPs ÷ bytes transferred from memory (ops/byte)
- **Ridge Point** = F_peak ÷ BW_peak — จุดแบ่ง memory-bound vs compute-bound
- Operator ที่ AI < ridge → **Memory-Bound** (รอ DRAM)
- Operator ที่ AI > ridge → **Compute-Bound** (รอ tensor core)

### ทำไม LLM decode ถึง memory-bound เกือบตลอด

ระหว่าง decode step (batch ต่ำ):

| Operator | FLOPs | Bytes | AI |
|---|---|---|---|
| Linear (QKV, FFN) | `2 × T × P` | `P × b_w` | `2T / b_w` |
| Decode Attention | `4 × T × n_h × hd × ctx` | `T × ctx × n_kv × hd × 2 × b_kv` | `2 × gqa / b_kv` |

- Linear AI ∝ batch `T` → เพิ่ม batch ช่วยได้, จน crossover `T* = ridge × b_w / 2`
- Decode Attention AI = `2 × gqa / b_kv` **คงที่** ไม่ขึ้นกับ batch → memory-bound เสมอ

---

## สิ่งที่ tool นี้คำนวณ

### Operators ต่อ decode step

```
Attn Linear (QKV+O)   — 2T × (H(n_h+2n_kv)hd + n_h·hd·H) × L / TP
Decode Attention      — FLOPs: 4T·n_h·hd·ctx·L  |  Bytes: T·ctx·n_kv·hd·2·b_kv·L / TP
Dense FFN (SwiGLU)    — 2T × ffn_sz × H × 3 × L / TP   (up + gate + down)
MoE FFN               — FLOPs: 2T·top_k·ffn_sz·H·3·L  |  Bytes: E_act·ffn_sz·H·3·b_w·L
Shared Expert FFN     — เหมือน Dense FFN สำหรับ expert ที่ activate ทุก token
Chunked Prefill       — Linear + Attention FLOPs สำหรับ prefill tokens ที่ inject เข้า step
Draft Overhead (SD)   — ต้นทุน draft model/heads ต่อ step
```

### VRAM Estimate (lower bound)

```
VRAM = weights + KV cache
     = total_params × b_w / TP  +  B × ctx × n_kv × hd × 2 × b_kv × L
```

> ยังไม่นับ: activation memory, CUDA context, vLLM KV pool pre-allocation

### Speculative Decoding

```
verify pass ประมวล T × (k+1) tokens ต่อ step แทน T tokens

E[accepted tokens/req] = 1 + α₁ + α₁α₂ + α₁α₂α₃ + ... (product sum)

Constant α:         α_i = α
Geometric decay:    α_i = α₁ × β^(i−1)
Linear decay:       α_i = max(0, α₁ − δ × (i−1))

SD Speedup = sdAcc × baseline_step_time / sd_step_time
```

---

## CLI

```bash
pip install rich pyyaml   # one-time setup
```

```bash
# จาก vLLM flat config
python roofline_cli.py vllm_config.yaml --gpu H100_SXM5

# จาก docker-compose.yml
python roofline_cli.py docker-compose.yml --gpu A100_SXM4 --batch 64

# ระบุ model + hardware โดยตรง
python roofline_cli.py --model Qwen/Qwen3-8B --gpu H100_SXM5 --dtype fp8 --tp 2

# วิเคราะห์ speculative decoding พร้อม geometric decay
python roofline_cli.py --model deepseek-ai/DeepSeek-V3 --gpu H200_SXM \
  --sd-method mtp --sd-k 4 --alpha-model geo --alpha 0.85 --beta 0.9

# Full-screen TUI (Ctrl+C เพื่อออก)
python roofline_cli.py --model Qwen/Qwen3-8B --gpu H100_SXM5 --tui

# ดู GPU presets ทั้งหมด
python roofline_cli.py --list-gpus
```

**YAML formats ที่รองรับ:**

| Format | ตัวอย่าง |
|---|---|
| Flat vLLM config | `model: Qwen/Qwen3-8B`, `dtype: fp8`, ... |
| Docker Compose | `services.NAME.command: --model ...` |
| Kubernetes | `spec.containers.*.args: [--model, ...]` |

**CLI flags ทั้งหมด:**
```
positional:
  yaml_file            path to vLLM / docker-compose / k8s YAML

hardware:
  --gpu GPU            GPU preset (default: H100_SXM5)
  --tp TP              tensor parallel size (overrides YAML)

workload:
  --batch N            concurrent decode requests (default: 32)
  --ctx N              context length tokens (default: from YAML)
  --pref N             chunked-prefill tokens per step (default: 0)

model source:
  --model REPO         HuggingFace repo ID
  --config PATH        local config.json path (skips HF fetch)

precision:
  --dtype DTYPE        weight dtype override (fp8 fp16 bf16 int8 int4)
  --kv-dtype DTYPE     KV cache dtype override (fp16 fp8 int8)

speculative decoding:
  --sd-method METHOD   dspark | mtp | draft | eagle | ngram
  --sd-k N             draft length k (default: 7)
  --alpha F            base acceptance rate α₁ (default: 0.7)
  --alpha-model MODEL  const | geo | linear (default: const)
  --beta F             geometric decay factor β (default: 0.9)
  --delta F            linear decay step δ (default: 0.05)

calibration:
  --mfu F              Model FLOP Utilization (default: 0.5)
  --mbu F              Memory BW Utilization (default: 0.8)
  --fixed-ms F         fixed overhead per step ms (default: 2.0)

output:
  --tui                full-screen TUI mode — Ctrl+C to exit
  --no-chart           skip ASCII roofline chart
  --no-color           plain text output (no rich formatting)
```

---

## Web UI — วิธีใช้

### 1. โหลด Model Architecture (Web)

**ผ่าน HuggingFace** — กรอก repo ID แล้วกด Fetch:
```
Qwen/Qwen3-8B
meta-llama/Llama-3.1-70B
deepseek-ai/DeepSeek-V3
```

**Manual** — ดาวน์โหลด `config.json` จาก HuggingFace แล้ว Paste หรือ Upload

### 2. Auto-fill จาก vLLM Command

วาง command ที่ใช้รัน vLLM ลงในช่อง vLLM Command แล้วกด **Auto-fill**:

```bash
docker run --gpus all vllm/vllm-openai:latest \
  --model Qwen/Qwen3-8B \
  --dtype fp8 \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 2 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 8192
```

รองรับ: `--dtype`, `--quantization`, `--kv-cache-dtype`, `--tensor-parallel-size`,
`--max-num-seqs`, `--max-num-batched-tokens`, `--max-model-len`, `--speculative-config`

### 3. ปรับ Workload และอ่านผล

| Parameter | ผลกระทบ |
|---|---|
| Batch size B | AI ของ linear layers = 2B/b_w, เพิ่ม B ช่วย throughput ถึง T* |
| Context length | VRAM KV ∝ B × ctx, Prefill TTFT ∝ ctx² |
| TP | หาร weight bytes ด้วย TP, หาร KV heads ด้วย TP |
| FP8 vs FP16 | FP8: b_w=1 ลด VRAM ครึ่ง, เพิ่ม AI × 2 ของ linear |
| KV FP8 | b_kv=1 → AI ของ decode attention = 2×gqa/b_kv เพิ่ม 2× |

---

## GPU Presets

| GPU | FP8 TFLOPS | BW (GB/s) | VRAM |
|---|---|---|---|
| GB300 (Blackwell) | 4500 | 8000 | 288 GB |
| H200 SXM | 3958 | 4800 | 141 GB |
| H100 SXM5 | 3958 | 3350 | 80 GB |
| H100 PCIe | 3026 | 2000 | 80 GB |
| A100 SXM4 | — (no FP8) | 2000 | 80 GB |
| A10G | — | 600 | 24 GB |

---

## Model Architectures ที่รองรับ

| Feature | ตรวจจับจาก config.json |
|---|---|
| Dense Transformer | ทุก model |
| GQA | `num_key_value_heads` |
| MoE | `num_experts`, `num_local_experts`, `n_routed_experts` |
| Shared Expert | `shared_expert_intermediate_size` |
| MLA (DeepSeek) | `kv_lora_rank` (approximate) |
| SWA ⚠ | `sliding_window` (flag เตือน, ยังไม่ model เต็ม) |

---

## Limitations ที่รู้อยู่

- ไม่นับ TP all-reduce latency และ MoE all-to-all overhead
- MLA (Multi-head Latent Attention) ประมาณค่าเท่านั้น ไม่ตรงกับ implementation จริง
- VRAM เป็น lower bound — activation + CUDA context + KV pool ยังขาด
- Prefill attention เป็น O(ctx²) แต่ tool ใช้ approximation แบบ linear
- ตัวเลขออกมาเป็น theoretical roofline ไม่ใช่ measured throughput

---

## สิ่งที่เรียนรู้จากโปรเจคนี้

- Decode attention ถูกจำกัดโดย KV bandwidth เสมอ ไม่ว่า batch จะใหญ่แค่ไหน
- SwiGLU FFN มี 3 weight matrices (up, gate, down) ไม่ใช่ 2 — undercount 33% ถ้านับผิด
- GQA ลด memory bytes ของ KV และทำให้ AI ของ decode attention สูงขึ้น แต่ไม่เปลี่ยน bound
- T* = ridge × b_w / 2 คือ batch size ที่ linear layers เปลี่ยนจาก memory-bound เป็น compute-bound
- Speculative decoding คุ้มค่าเมื่อ model memory-bound + α สูง + k ไม่ยาวเกินไป
- MoE model ที่ batch ต่ำ: verify pass ต้องโหลด k+1 ชุด expert → SD อาจไม่คุ้มที่ B=1–4

---

## References

- [Roofline: An Insightful Visual Performance Model](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf) — Williams et al., 2009
- [vLLM Documentation](https://docs.vllm.ai)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691) — Dao, 2023
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [Llama 3 Model Card](https://github.com/meta-llama/llama3)

#!/usr/bin/env python3
"""
LLM Roofline Analyzer — CLI
Single-file companion to index.html.
Reads vLLM YAML / docker-compose / k8s manifest → prints roofline analysis.

Usage:
  python roofline_cli.py vllm_config.yaml --gpu H100_SXM5
  python roofline_cli.py docker-compose.yml --gpu A100_SXM4 --batch 64 --ctx 8192
  python roofline_cli.py --model Qwen/Qwen3-8B --gpu H100_SXM5 --dtype fp8 --tp 2
  python roofline_cli.py --model deepseek-ai/DeepSeek-V3 --gpu H200_SXM --sd-method mtp --sd-k 4
  python roofline_cli.py --list-gpus

Requires: pip install rich pyyaml
  rich   — pretty terminal tables (required for fancy output)
  pyyaml — YAML parsing (required for nested YAML like docker-compose)
"""

import argparse
import json
import math
import re
import sys
import urllib.request
from pathlib import Path
from typing import Optional

# ── Optional deps ──────────────────────────────────────────────────────────────
try:
    import yaml as _yaml
    def load_yaml(text: str):
        return _yaml.safe_load(text)
    HAS_YAML = True
except ImportError:
    HAS_YAML = False
    def load_yaml(text: str):
        """Minimal flat-YAML parser (no nested support). Install pyyaml for full support."""
        result = {}
        for line in text.splitlines():
            line = line.strip()
            if line and not line.startswith('#') and ':' in line:
                k, _, v = line.partition(':')
                result[k.strip()] = v.strip().strip('"\'')
        return result

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    from rich.columns import Columns
    from rich.markup import escape as rescape
    from rich import box as rbox
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

# ── Constants ──────────────────────────────────────────────────────────────────
GPUS = {
    'GB300':     {'name': 'GB300 (Blackwell)',  'fp8': 4500,  'fp16': 2250, 'bf16': 2250, 'int8': 4500,  'int4': 9000,  'bw': 8000, 'vram': 288},
    'H200_SXM':  {'name': 'H200 SXM',           'fp8': 3958,  'fp16': 1979, 'bf16': 1979, 'int8': 3958,  'int4': 7916,  'bw': 4800, 'vram': 141},
    'H100_SXM5': {'name': 'H100 SXM5',          'fp8': 3958,  'fp16': 1979, 'bf16': 1979, 'int8': 3958,  'int4': 7916,  'bw': 3350, 'vram': 80},
    'H100_PCIe': {'name': 'H100 PCIe',          'fp8': 3026,  'fp16': 1513, 'bf16': 1513, 'int8': 3026,  'int4': 6052,  'bw': 2000, 'vram': 80},
    'A100_SXM4': {'name': 'A100 SXM4 80GB',     'fp8': None,  'fp16': 312,  'bf16': 312,  'int8': 624,   'int4': 1248,  'bw': 2000, 'vram': 80},
    'A100_PCIe': {'name': 'A100 PCIe 80GB',     'fp8': None,  'fp16': 312,  'bf16': 312,  'int8': 624,   'int4': 1248,  'bw': 1935, 'vram': 80},
    'A10G':      {'name': 'A10G',               'fp8': None,  'fp16': 31.2, 'bf16': 31.2, 'int8': 62.5,  'int4': 125,   'bw': 600,  'vram': 24},
}

BYTES_PER = {'fp32': 4, 'fp16': 2, 'bf16': 2, 'fp8': 1, 'int8': 1, 'int4': 0.5}

SD_LABELS = {'dspark': 'DSpark', 'mtp': 'MTP', 'draft': 'Draft Model', 'eagle': 'EAGLE', 'ngram': 'NGram'}

DTYPE_MAP = {
    'auto': 'bf16', 'float16': 'fp16', 'fp16': 'fp16', 'bfloat16': 'bf16', 'bf16': 'bf16',
    'float8': 'fp8', 'fp8': 'fp8', 'fp8_e4m3fn': 'fp8', 'fp8_e4m3': 'fp8', 'fp8_e5m2': 'fp8',
    'int8': 'int8', 'awq': 'int4', 'gptq': 'int4', 'gguf': 'int4', 'marlin': 'int4',
    'bitsandbytes': 'int8', 'squeezellm': 'int8',
}

KV_MAP = {'auto': 'fp16', 'fp16': 'fp16', 'fp8': 'fp8', 'fp8_e4m3fn': 'fp8', 'fp8_e4m3': 'fp8', 'int8': 'int8'}

OP_STYLES = {
    'blue': 'bold cyan', 'yellow': 'bold yellow', 'green': 'bold green',
    'magenta': 'bold magenta', 'purple': 'bold bright_magenta',
    'red': 'bold red', 'orange': 'bold yellow', 'dim': 'dim white',
}

BARS = ' ▏▎▍▌▋▊▉█'


# ── YAML / Command Parsing ─────────────────────────────────────────────────────
def parse_vllm_flags(text: str) -> dict:
    """Extract --flag value pairs from a vLLM command string."""
    text = re.sub(r'\\\s*\n\s*', ' ', text)
    text = re.sub(r'\n\s*', ' ', text)
    flags = {}
    for m in re.finditer(r"--([a-z][a-z0-9-]*)(?:=|\s+)(?:'([^']*)'|\"([^\"]*)\"|(\S+))", text):
        flags[m.group(1)] = m.group(2) or m.group(3) or m.group(4) or ''
    return flags


VLLM_FLAT_KEYS = {
    'model', 'dtype', 'quantization', 'kv-cache-dtype', 'tensor-parallel-size',
    'max-num-seqs', 'max-num-batched-tokens', 'max-model-len', 'gpu-memory-utilization',
    'speculative-config', 'speculative-model', 'num-speculative-tokens', 'enable-chunked-prefill',
}


def extract_flags_from_yaml(data) -> dict:
    """
    Detect YAML format and extract vLLM flags. Supports:
    1. Flat vLLM config   (model: ..., dtype: ..., tensor-parallel-size: ...)
    2. Docker Compose     (services.NAME.command / services.NAME.args)
    3. Kubernetes         (spec.containers.*.args  or  spec.template.spec.containers.*.args)
    4. Any dict with a 'command' string key containing vLLM flags
    """
    if not isinstance(data, dict):
        return {}

    # Format 1 — flat vLLM config file
    if any(k in data for k in VLLM_FLAT_KEYS):
        return {k: str(v) for k, v in data.items() if k in VLLM_FLAT_KEYS}

    # Format 2 — docker-compose
    services = data.get('services', {})
    if isinstance(services, dict):
        for svc in services.values():
            if not isinstance(svc, dict):
                continue
            # command key (string or list)
            cmd = svc.get('command') or svc.get('entrypoint') or ''
            if isinstance(cmd, list):
                cmd = ' '.join(str(c) for c in cmd)
            if cmd and ('--model' in cmd or 'vllm' in cmd.lower()):
                return parse_vllm_flags(cmd)
            # args list
            args = svc.get('args', [])
            if isinstance(args, list) and any('--model' in str(a) for a in args):
                return parse_vllm_flags(' '.join(str(a) for a in args))

    # Format 3 — kubernetes deployment / pod
    def find_containers(d):
        if isinstance(d, dict):
            if 'containers' in d:
                return d['containers']
            for v in d.values():
                found = find_containers(v)
                if found:
                    return found
        return []

    for c in find_containers(data):
        if not isinstance(c, dict):
            continue
        args = c.get('args', [])
        if isinstance(args, list) and args:
            return parse_vllm_flags(' '.join(str(a) for a in args))

    # Format 4 — loose 'command' key
    cmd = data.get('command', '')
    if isinstance(cmd, str) and '--' in cmd:
        return parse_vllm_flags(cmd)

    return {}


# ── HuggingFace Fetch ──────────────────────────────────────────────────────────
def fetch_hf_config(repo: str) -> Optional[dict]:
    urls = [
        f'https://huggingface.co/{repo}/resolve/main/config.json',
        f'https://raw.githubusercontent.com/{repo}/main/config.json',
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'roofline-cli/1.0'})
            with urllib.request.urlopen(req, timeout=12) as r:
                return json.loads(r.read())
        except Exception:
            continue
    return None


# ── Model Architecture Parsing ─────────────────────────────────────────────────
def parse_model(c: dict) -> dict:
    H     = int(c.get('hidden_size') or c.get('d_model') or 4096)
    L     = int(c.get('num_hidden_layers') or c.get('n_layer') or 32)
    n_h   = int(c.get('num_attention_heads') or c.get('n_head') or 32)
    n_kv  = int(c.get('num_key_value_heads') or n_h)
    hd    = int(c.get('head_dim') or (H // n_h))
    vocab = int(c.get('vocab_size') or 32000)
    arch  = (c.get('architectures') or ['Unknown'])[0]

    is_moe  = bool(c.get('num_experts') or c.get('num_local_experts')
                   or c.get('n_routed_experts') or c.get('moe_intermediate_size'))
    n_exp   = int(c.get('num_experts') or c.get('num_local_experts') or c.get('n_routed_experts') or 1)
    top_k   = int(c.get('num_experts_per_tok') or c.get('top_k') or 1)
    f_dense = int(c.get('first_k_dense_replace') or 0)
    ffn_sz  = int(c.get('intermediate_size') or int(H * 8 / 3))
    if is_moe and c.get('moe_intermediate_size'):
        ffn_sz = int(c['moe_intermediate_size'])
    sh_ffn  = int(c.get('shared_expert_intermediate_size') or 0)
    is_mla  = bool(c.get('kv_lora_rank'))
    has_swa = bool(c.get('sliding_window') or c.get('use_sliding_window'))

    ap_layer = H * (n_h + 2 * n_kv) * hd + n_h * hd * H
    fp_layer = (n_exp * ffn_sz * H * 3 + sh_ffn * H * 3) if is_moe else (ffn_sz * H * 3)
    total_p  = L * (ap_layer + fp_layer) + vocab * H * 2

    return dict(arch=arch, H=H, L=L, n_h=n_h, n_kv=n_kv, hd=hd, vocab=vocab,
                ffn_sz=ffn_sz, is_moe=is_moe, n_exp=n_exp, top_k=top_k,
                f_dense=f_dense, sh_ffn=sh_ffn, is_mla=is_mla, has_swa=has_swa,
                ap_layer=ap_layer, fp_layer=fp_layer, total_p=total_p,
                gqa=max(1, n_h // n_kv))


# ── Roofline Math ──────────────────────────────────────────────────────────────
def mk_op(name, T, fl, by, color, F, BW):
    AI = fl / by if by > 0 else float('inf')
    tc = fl / F * 1000
    tm = by / BW * 1000
    return dict(name=name, T=T, fl=fl, by=by, AI=AI, tc=tc, tm=tm,
                t=max(tc, tm), color=color, is_draft=False)


def get_alpha_per_pos(k, alpha, model, beta=0.9, delta=0.05):
    out = []
    for i in range(1, k + 1):
        if model == 'geo':
            out.append(max(0.0, min(1.0, alpha * beta ** (i - 1))))
        elif model == 'linear':
            out.append(max(0.0, min(1.0, alpha - delta * (i - 1))))
        else:
            out.append(alpha)
    return out


def calc_exp_tokens(alphas):
    acc, prod = 1.0, 1.0
    for a in alphas:
        prod *= a
        acc += prod
    return acc


def draft_overhead_ms(p, m, F, BW, bw):
    if not p['sd_on']:
        return 0.0
    T = min(p['B'], p['max_seqs'])
    method = p['sd_method']
    if method == 'dspark':
        return float(p.get('draft_ms', 1.0))
    if method == 'mtp':
        head_p = p.get('mtp_h', 1) * m['H'] * m['H'] * 2
        return max(2 * T * head_p / F, head_p * bw / BW) * 1000
    if method == 'draft':
        dp = p.get('draft_p', 0.5) * 1e9
        return p['k'] * max(2 * T * dp / F, dp * bw / BW) * 1000
    if method == 'eagle':
        ep = p.get('eagle_p', 0.3) * 1e9
        return max(2 * T * ep / F, ep * bw / BW) * 1000
    if method == 'ngram':
        return 0.05
    return 1.0


def calc_step(m, p, gpu):
    bw  = BYTES_PER.get(p['w_dtype'], 2)
    bkv = BYTES_PER.get(p['kv_dtype'], 2)
    F_T  = gpu.get(p['w_dtype']) or gpu.get('fp16') or 100
    BW_G = gpu['bw']
    F    = F_T * 1e12 * p['mfu']
    BW   = BW_G * 1e9 * p['mbu']

    ridge_ai = F_T / BW_G * 1000
    t_star   = ridge_ai * bw / 2

    B, ctx, pref     = p['B'], p['ctx'], p['pref']
    max_seqs, max_batch = p['max_seqs'], p['max_batch']
    tp, sd_on, k     = p['tp'], p['sd_on'], p['k']

    T_dec = min(B, max_seqs)
    T_sd  = T_dec * (k + 1) if sd_on else T_dec
    T_cap = min(T_sd + pref, max_batch)
    T_eff = min(T_sd, T_cap)

    null_res = dict(ridge_ai=ridge_ai, t_star=t_star, ops=[], op_time=0, step=p['fixed_ms'],
                    tps=0, tps_r=0, sd_acc=1.0, T_dec=T_dec, T_eff=T_eff,
                    speedup=None, wGB=0, kvGB=0, vram_used=0, F_T=F_T, BW_G=BW_G)
    if not m:
        return null_res

    H, L, n_h, n_kv, hd  = m['H'], m['L'], m['n_h'], m['n_kv'], m['hd']
    ffn_sz                = m['ffn_sz']
    is_moe, n_exp, top_k  = m['is_moe'], m['n_exp'], m['top_k']
    f_dense, sh_ffn       = m['f_dense'], m['sh_ffn']
    L_moe = max(L - f_dense, 0)
    L_dns = f_dense

    ops = []

    # 1. Attention linear projections
    p_attn = (H * (n_h + 2 * n_kv) * hd + n_h * hd * H) * L / tp
    ops.append(mk_op('Attn Linear (QKV+O)', T_eff,
                     2 * T_eff * p_attn, p_attn * bw, 'blue', F, BW))

    # 2. Decode attention (KV reads)
    fl_da = 4 * T_eff * n_h * hd * ctx * L
    by_da = T_dec * ctx * n_kv * hd * 2 * bkv * L / tp
    ops.append(mk_op('Decode Attention', T_eff, fl_da, by_da, 'yellow', F, BW))

    # 3. FFN / MoE
    if is_moe:
        if L_moe > 0:
            E_act = n_exp * (1 - (1 - top_k / n_exp) ** max(T_eff, 1))
            fl_moe = 2 * T_eff * top_k * ffn_sz * H * 3 * L_moe / tp
            by_moe = E_act * ffn_sz * H * 3 * bw * L_moe / tp
            ops.append(mk_op(f'MoE FFN  E≈{E_act:.0f}/{n_exp}', T_eff, fl_moe, by_moe, 'magenta', F, BW))
            if sh_ffn > 0:
                ops.append(mk_op('Shared Expert FFN', T_eff,
                                  2 * T_eff * sh_ffn * H * 3 * L_moe / tp,
                                  sh_ffn * H * 3 * bw * L_moe / tp, 'purple', F, BW))
        if L_dns > 0:
            pf = ffn_sz * H * 3 * L_dns / tp
            ops.append(mk_op('Dense FFN (first layers)', T_eff, 2 * T_eff * pf, pf * bw, 'green', F, BW))
    else:
        pf = ffn_sz * H * 3 * L / tp
        ops.append(mk_op('Dense FFN (SwiGLU)', T_eff, 2 * T_eff * pf, pf * bw, 'green', F, BW))

    # 4. Chunked prefill
    if pref > 0:
        P = max(0, min(pref, T_cap - T_eff))
        if P > 0:
            p_pl = m['ap_layer'] * L / tp + (top_k * ffn_sz * H * 3 * L_moe / tp
                                              if is_moe else ffn_sz * H * 3 * L / tp)
            ops.append(mk_op(f'Prefill Linear  {P}t', P, 2 * P * p_pl, p_pl * bw, 'red', F, BW))
            ops.append(mk_op(f'Prefill Attn  {P}t', P,
                             2 * P * P * n_h * hd * L, 3 * P * n_h * hd * L * 2, 'orange', F, BW))

    # 5. Draft overhead
    dm = draft_overhead_ms(p, m, F, BW, bw)
    if sd_on and dm > 0:
        ops.append(dict(name=f'Draft  ({SD_LABELS.get(p["sd_method"], "??")})',
                        T=T_dec, fl=0, by=0, AI=0, tc=0, tm=0, t=dm,
                        color='dim', is_draft=True))

    op_time  = sum(o['t'] for o in ops)
    step     = op_time + p['fixed_ms']
    alphas   = get_alpha_per_pos(k, p['alpha'], p['alpha_model'], p['beta'], p['delta'])
    sd_acc   = calc_exp_tokens(alphas) if sd_on else 1.0
    tok_step = T_dec * sd_acc if sd_on else T_dec
    tps      = tok_step / (step / 1000) if step > 0 else 0
    tps_r    = tps / T_dec if T_dec > 0 else 0

    speedup = None
    if sd_on:
        base = calc_step(m, {**p, 'sd_on': False}, gpu)
        if base['step'] > 0:
            speedup = sd_acc * base['step'] / step

    wGB  = m['total_p'] * bw / tp / 1e9
    kvGB = T_dec * ctx * n_kv * hd * 2 * bkv * L / 1e9

    return dict(ridge_ai=ridge_ai, t_star=t_star, ops=ops, op_time=op_time, step=step,
                tps=tps, tps_r=tps_r, sd_acc=sd_acc, tok_step=tok_step,
                T_dec=T_dec, T_eff=T_eff, speedup=speedup,
                wGB=wGB, kvGB=kvGB, vram_used=wGB + kvGB, F_T=F_T, BW_G=BW_G)


# ── Formatting helpers ─────────────────────────────────────────────────────────
def fmt(n: float) -> str:
    if not math.isfinite(n) or n <= 0:
        return '—'
    if n >= 1e6:
        return f'{n/1e6:.2f}M'
    if n >= 1000:
        return f'{n/1000:.1f}k'
    if n >= 1:
        return f'{n:.2f}'
    return f'{n:.2e}'


def sparkbar(fraction: float, width: int = 8) -> str:
    """Unicode block-character bar."""
    fraction = max(0.0, min(1.0, fraction))
    filled = fraction * width
    full = int(filled)
    partial = int((filled - full) * 8)
    bar = '█' * full + (BARS[partial] if partial else '') + ' ' * (width - full - (1 if partial else 0))
    return bar[:width]


# ── Roofline ASCII Chart ───────────────────────────────────────────────────────
_MARKERS    = '●◆▲■◉◈'
_DOT_STYLES = {
    'blue':    'bold cyan',   'yellow': 'bold yellow',
    'green':   'bold green',  'magenta': 'bold magenta',
    'purple':  'bold bright_magenta',
    'red':     'bold red',    'orange': 'bold yellow',
}


def _build_chart(res, gpu_name: str, W: int = 64, H: int = 14, show_title: bool = True):
    """Return (chart_lines, legend_lines) as lists of rich Text objects."""
    from rich.text import Text

    F_T, BW_G = res['F_T'], res['BW_G']
    ridge = res['ridge_ai']
    ops   = [o for o in res['ops']
             if not o.get('is_draft') and o['AI'] > 0 and math.isfinite(o['AI'])]

    YLW = 7   # characters reserved for y-axis label + "│"

    # Log10 axis extents
    x_lo, x_hi = -0.3, 4.3           # AI:  0.5 … 20 000
    y_hi = math.log10(F_T) + 0.35
    y_lo = y_hi - 4.0                 # always show 4 decades

    def ai_to_col(ai):
        return (math.log10(max(ai, 1e-9)) - x_lo) / (x_hi - x_lo) * (W - 1)

    def perf_to_row(perf):
        frac = (math.log10(max(perf, 10 ** y_lo * 0.5)) - y_lo) / (y_hi - y_lo)
        return max(0, min(H - 1, round((1.0 - frac) * (H - 1))))

    # Allocate grid
    grid  = [[' '] * W for _ in range(H)]
    gstyl = [[''  ] * W for _ in range(H)]

    ridge_col = int(round(ai_to_col(ridge)))

    # -- Roofline curve (column-by-column) --
    roof_rows = []
    for c in range(W):
        ai   = 10 ** (x_lo + c / (W - 1) * (x_hi - x_lo))
        perf = min(ai * BW_G / 1000, F_T)
        r    = perf_to_row(perf)
        roof_rows.append(r)
        char = '─' if ai >= ridge * 0.98 else '╱'
        grid[r][c]  = char
        gstyl[r][c] = 'cyan'

    # Fill vertical gaps in steep diagonal part
    for c in range(1, W):
        r0, r1 = roof_rows[c - 1], roof_rows[c]
        if abs(r0 - r1) > 1:
            for r in range(min(r0, r1) + 1, max(r0, r1)):
                if grid[r][c] == ' ':
                    grid[r][c]  = '│'
                    gstyl[r][c] = 'dim cyan'

    # -- Ridge vertical dashed line --
    if 0 <= ridge_col < W:
        for r in range(H):
            if grid[r][ridge_col] == ' ':
                grid[r][ridge_col]  = '┊'
                gstyl[r][ridge_col] = 'green'
        # Roofline-ridge junction
        jr = perf_to_row(F_T)
        if 0 <= jr < H:
            grid[jr][ridge_col]  = '╋'
            gstyl[jr][ridge_col] = 'bold green'

    # -- Operator dots --
    placed = set()
    for idx, op in enumerate(ops):
        c = max(0, min(W - 1, int(round(ai_to_col(op['AI'])))))
        r = perf_to_row(min(op['AI'] * BW_G / 1000, F_T))
        for dr in (0, -1, 1, -2, 2, -3, 3):
            rr = max(0, min(H - 1, r + dr))
            if (rr, c) not in placed:
                r = rr
                break
        placed.add((r, c))
        grid[r][c]  = _MARKERS[idx % len(_MARKERS)]
        gstyl[r][c] = _DOT_STYLES.get(op['color'], 'bold white')

    # -- Y-axis ticks --
    y_ticks = {}   # row → label
    for exp in range(int(y_lo) - 1, int(y_hi) + 2):
        v = 10 ** exp
        if y_lo <= math.log10(v) <= y_hi:
            lbl = f'{int(v // 1000)}k' if v >= 1000 else str(int(v))
            y_ticks[perf_to_row(v)] = lbl
    y_ticks[perf_to_row(F_T)] = f'{int(F_T)}'  # always label the peak

    # == Build chart_lines ==
    chart_lines = []

    # Title bar (optional — suppressed in TUI mode where header already shows this)
    if show_title:
        chart_lines.append(Text(
            f'  Roofline  {gpu_name}  │  {F_T:.0f} TFLOPS  {BW_G} GB/s  │  Ridge: {ridge:.0f} ops/byte',
            style='bold white'
        ))
        chart_lines.append(Text(''))

    # Chart rows
    for r in range(H):
        lbl = y_ticks.get(r, '')
        t = Text(f'{lbl:>{YLW - 2}} │', style='dim')
        for c in range(W):
            ch = grid[r][c]
            st = gstyl[r][c]
            if ch == ' ':
                # Subtle dot shading in memory-bound region
                ch = '·' if c < ridge_col else ' '
                st = 'color(237)' if c < ridge_col else ''
            t.append(ch, style=st)
        chart_lines.append(t)

    # X axis baseline
    chart_lines.append(Text(f'{"":>{YLW - 1}}└{"─" * W}─ AI (ops/byte)', style='dim'))

    # X tick labels
    tick_line = [' '] * (W + YLW + 2)
    for v in [1, 10, 100, 1000, 10000]:
        if not (x_lo < math.log10(v) < x_hi):
            continue
        c    = int(round(ai_to_col(v))) + YLW
        lbl  = f'{int(v // 1000)}k' if v >= 1000 else str(v)
        start = c - len(lbl) // 2
        for j, ch in enumerate(lbl):
            pos = start + j
            if 0 <= pos < len(tick_line):
                tick_line[pos] = ch
    chart_lines.append(Text('  ' + ''.join(tick_line), style='dim'))

    # Ridge annotation: "◀ MEM  1181  COMP ▶"
    ann_col = ridge_col + YLW
    mem_lbl, comp_lbl = '◀ MEM ', ' COMP ▶'
    r_lbl   = f'{int(ridge)}'
    start   = ann_col - len(mem_lbl) - len(r_lbl) // 2
    ann = Text(' ' * max(0, start))
    ann.append(mem_lbl,  style='yellow')
    ann.append(r_lbl,    style='bold green')
    ann.append(comp_lbl, style='cyan')
    chart_lines.append(ann)

    # == Build legend_lines ==
    legend_lines = [Text('')]
    max_t = max((o['t'] for o in ops), default=1e-9)
    for idx, op in enumerate(ops):
        is_mem = op['tm'] >= op['tc']
        t = Text(f'  {_MARKERS[idx % len(_MARKERS)]} ', style=_DOT_STYLES.get(op["color"], "bold white"))
        t.append(f'{op["name"]:<26}', style='white')
        t.append(f'  AI {op["AI"]:>8.1f}  ', style='dim')
        t.append('◀ MEM' if is_mem else 'COMP ▶', style='bold yellow' if is_mem else 'bold cyan')
        t.append(f'  {sparkbar(op["t"] / max_t, 8)}  {op["t"]:.3f} ms', style='dim')
        legend_lines.append(t)

    return chart_lines, legend_lines


# ── Full-screen TUI ────────────────────────────────────────────────────────────
def run_tui(m, p, gpu, res, gpu_key, repo, src):
    """Full-screen roofline TUI.  Scales to terminal size.  Ctrl+C to exit."""
    import shutil
    import time
    from rich.live import Live
    from rich.console import Group
    from rich.text import Text
    from rich.rule import Rule

    console = Console()

    def build_view(tw: int, th: int) -> Group:
        lines: list = []

        # ── Header row 1: model ─────────────────────────────────────
        h1 = Text()
        if repo:
            h1.append(f' {repo}', style='bold white')
            h1.append('  ', style='')
        if m:
            total_b = m['total_p'] / 1e9
            h1.append(m['arch'], style='dim')
            h1.append(f'  ≈{total_b:.1f}B params', style='bold white')
            if m['is_moe']:
                h1.append(f'  MoE {m["n_exp"]}E top{m["top_k"]}', style='bold magenta')
            if m['gqa'] > 1:
                h1.append(f'  GQA×{m["gqa"]}', style='bold green')
            if m['is_mla']:
                h1.append('  MLA', style='bold yellow')
        else:
            h1.append(' (no model — hardware only)', style='dim yellow')
        lines.append(h1)

        # ── Header row 2: hardware + workload (right-aligned step time) ──
        h2 = Text()
        h2.append(f' {gpu["name"]}', style='bold cyan')
        flops_val = gpu.get(p['w_dtype']) or gpu.get('fp16') or '?'
        h2.append(f'  {p["w_dtype"].upper()} {flops_val}T  {gpu["bw"]} GB/s', style='dim')
        h2.append(f'  │  B={p["B"]}  ctx={p["ctx"]}', style='white')
        if p['tp'] > 1:
            h2.append(f'  TP={p["tp"]}', style='white')
        ridge = res['ridge_ai']
        h2.append(f'  │  Ridge {ridge:.0f} ops/byte', style='dim green')
        step_s = f'{res["step"]:.2f} ms  {res["tps"]/1000:.2f}k tok/s '
        pad = tw - len(h2.plain) - len(step_s)
        if pad > 0:
            h2.append(' ' * pad)
        h2.append(step_s, style='bold yellow')
        lines.append(h2)

        lines.append(Rule(style='dim'))

        # ── Roofline chart scaled to terminal ───────────────────────
        n_ops = len([o for o in res['ops'] if not o.get('is_draft') and o['AI'] > 0])
        # Fixed rows: 2 header + 1 rule + 2 x-axis+ticks + 1 annotation
        #           + 1 blank + n_ops legend + 1 blank + 1 metrics
        #           + 1 SD (maybe) + 1 rule + 1 footer = ~13-14 + n_ops
        fixed = 14 + n_ops + (1 if p['sd_on'] else 0)
        chart_h = max(7, th - fixed)
        chart_w = max(40, tw - 10)   # _build_chart adds YLW=7 internally

        chart_lines, legend_lines = _build_chart(
            res, gpu['name'], W=chart_w, H=chart_h, show_title=False
        )
        lines.extend(chart_lines)
        lines.extend(legend_lines)
        lines.append(Text(''))

        # ── Metrics row ─────────────────────────────────────────────
        vram_t = gpu['vram'] * p['tp']
        vram_p = res['vram_used'] / vram_t * 100
        vs = 'red' if res['vram_used'] > vram_t else 'yellow' if vram_p > 90 else 'green'
        real_ops = [o for o in res['ops'] if not o['is_draft'] and o['AI'] > 0]
        bot = max(real_ops, key=lambda o: o['t'], default=None)
        bot_s   = bot['name'] if bot else '—'
        is_mem  = bot and bot['tm'] >= bot['tc']
        bot_sty = 'bold yellow' if is_mem else 'bold cyan'
        bot_lbl = '◀ MEM' if is_mem else 'COMP ▶'

        mx = Text()
        mx.append(' Step ', style='dim')
        mx.append(f'{res["step"]:.2f} ms', style='bold white')
        mx.append('  Thpt ', style='dim')
        tps_s = f'{res["tps"]/1000:.2f}k' if res['tps'] >= 1000 else f'{res["tps"]:.0f}'
        mx.append(f'{tps_s} tok/s', style='bold cyan')
        mx.append('  VRAM ', style='dim')
        mx.append(f'{res["vram_used"]:.1f}/{vram_t} GB ({vram_p:.0f}%)', style=vs)
        mx.append('  Bot ', style='dim')
        mx.append(bot_s, style='white')
        mx.append('  ')
        mx.append(bot_lbl, style=bot_sty)
        lines.append(mx)

        # ── Speculative decoding row ─────────────────────────────────
        if p['sd_on']:
            sd = Text()
            sd.append(' SD ', style='dim')
            sd.append(SD_LABELS.get(p['sd_method'], '??'), style='bold green')
            sd.append(f'  k={p["k"]}', style='white')
            sd.append(f'  E[acc]={res["sd_acc"]:.2f}', style='cyan')
            if res['speedup'] is not None:
                sp = res['speedup']
                sp_s = 'green' if sp >= 1.3 else 'yellow' if sp >= 1 else 'red'
                sd.append('  Speedup ', style='dim')
                sd.append(f'{sp:.2f}×', style=sp_s)
            if p['alpha_model'] != 'const':
                alphas = get_alpha_per_pos(p['k'], p['alpha'], p['alpha_model'], p['beta'], p['delta'])
                sd.append('  α ', style='dim')
                for i, a in enumerate(alphas, 1):
                    h_bar = int(a * 8)
                    bar_chr = BARS[h_bar] if h_bar < len(BARS) else '█'
                    sd.append(f'{bar_chr}', style='green')
            lines.append(sd)

        # ── Footer ──────────────────────────────────────────────────
        lines.append(Rule(style='dim'))
        footer = Text()
        footer.append(' Ctrl+C ', style='reverse bold white')
        footer.append(' exit', style='dim')
        # Warn about overflows / key notes compactly
        if res['vram_used'] > vram_t:
            footer.append(f'   ✗ VRAM overflow {res["vram_used"]:.0f}/{vram_t} GB', style='bold red')
        elif m and m['has_swa']:
            footer.append('   ⚠ SWA approx', style='yellow')
        if m and m['is_mla']:
            footer.append('   ⚠ MLA approx', style='yellow')
        lines.append(footer)

        return Group(*lines)

    # Initial render
    tw0, th0 = shutil.get_terminal_size((80, 24))
    _last = [tw0, th0]

    with Live(build_view(tw0, th0), screen=True, console=console,
              refresh_per_second=8) as live:
        try:
            while True:
                time.sleep(0.15)
                tw2, th2 = shutil.get_terminal_size((80, 24))
                if [tw2, th2] != _last:
                    _last[:] = [tw2, th2]
                    live.update(build_view(tw2, th2))
        except KeyboardInterrupt:
            pass


# ── Rich Output ────────────────────────────────────────────────────────────────
def _src_tag(label: str) -> str:
    """Render a small source badge: yaml=cyan, cli=green, default=dim."""
    colors = {'yaml': 'cyan', 'cli': 'green', 'default': 'dim', 'off': 'dim'}
    color = colors.get(label, 'dim')
    return f'[{color}]{rescape(f"[{label}]")}[/]'


def print_rich(m, p, gpu, res, gpu_key, repo, src, no_chart=False):
    console = Console()

    # ── Header ──
    console.print()
    console.rule('[bold green]LLM Roofline Analyzer[/]  [dim]CLI[/]', style='dim green')

    # ── Config summary ──
    if m:
        badges = []
        if m['is_moe']:
            badges.append(f'[bold magenta]MoE {m["n_exp"]}E top{m["top_k"]}[/]')
        if m['gqa'] > 1:
            badges.append(f'[bold green]GQA ×{m["gqa"]}[/]')
        if m['is_mla']:
            badges.append('[bold yellow]MLA (approx)[/]')
        if m['has_swa']:
            badges.append('[bold yellow]SWA ⚠[/]')
        total_b = m['total_p'] / 1e9
        badge_str = '  ' + '  '.join(badges) if badges else ''
        repo_str = f'[bold white]{repo}[/]  ' if repo else ''
        console.print(
            f'\n  [dim]Model    [/] {repo_str}[dim]{m["arch"]}[/]{badge_str}\n'
            f'  [dim]         [/] [dim]H={m["H"]}  L={m["L"]}  h={m["n_h"]}/kv={m["n_kv"]}  '
            f'hd={m["hd"]}  FFN={m["ffn_sz"]}  ≈[bold white]{total_b:.1f}B[/] params[/]'
        )
    else:
        console.print('\n  [dim]Model    [/] [yellow](no model — hardware analysis only)[/]')

    tp_str = f' ×{p["tp"]} TP {_src_tag(src["tp"])}' if p['tp'] > 1 else ''
    flops_val = gpu.get(p['w_dtype']) or gpu.get('fp16') or '?'
    console.print(
        f'  [dim]Hardware [/] [bold white]{gpu["name"]}[/]{tp_str}  '
        f'[cyan]{p["w_dtype"].upper()} {flops_val} TFLOPS[/]  '
        f'[cyan]{gpu["bw"]} GB/s[/]  '
        f'[dim]{gpu["vram"]} GB VRAM[/]'
        + (f' × {p["tp"]} = {gpu["vram"] * p["tp"]} GB' if p['tp'] > 1 else '')
    )
    console.print(
        f'  [dim]Precision [/] '
        f'Weight [bold]{p["w_dtype"].upper()}[/] {_src_tag(src["dtype"])}  ·  '
        f'KV [bold]{p["kv_dtype"].upper()}[/] {_src_tag(src["kv"])}'
    )
    console.print(
        f'  [dim]Workload  [/] '
        f'B=[bold white]{p["B"]}[/] [dim][workload][/]  '
        f'ctx=[bold white]{p["ctx"]}[/] {_src_tag(src["ctx"])}  '
        f'max-seqs=[dim]{p["max_seqs"]}[/] {_src_tag(src["max_seqs"])}  '
        f'max-batch=[dim]{p["max_batch"]}[/] {_src_tag(src["max_batch"])}'
        + (f'  pref=[dim]{p["pref"]}[/]' if p['pref'] > 0 else '')
    )

    # ── Ridge / T* ──
    ridge = res['ridge_ai']
    tstar = res['t_star']
    b_vs_tstar = p['B'] < tstar
    tstar_note = (
        f'[yellow]B={p["B"]} < T*={tstar:.0f} — linear layers MEMORY-BOUND[/]'
        if b_vs_tstar else
        f'[green]B={p["B"]} ≥ T*={tstar:.0f} — linear layers COMPUTE-BOUND[/]'
    )
    console.print(
        f'\n  [dim]Ridge[/]  [bold green]{ridge:.0f}[/] ops/byte    '
        f'[dim]T* crossover[/]  [bold white]{tstar:.0f}[/] tokens    {tstar_note}'
    )

    # ── Operator table ──
    console.print()
    tbl = Table(box=rbox.SIMPLE_HEAD, show_footer=True, padding=(0, 1),
                header_style='dim', border_style='dim')
    tbl.add_column('Operator', style='white', min_width=28, footer='[dim]Total[/]')
    tbl.add_column('T', justify='right', style='dim', footer='')
    tbl.add_column('AI  ops/B', justify='right', footer='')
    tbl.add_column('Time  ms', justify='right',
                   footer=f'[bold white]{res["op_time"]:.3f}[/] + {p["fixed_ms"]:.1f} fix')
    tbl.add_column('Bar', no_wrap=True, footer='')
    tbl.add_column('%', justify='right', footer='')
    tbl.add_column('Bound', justify='center', footer='')

    total_t = res['op_time'] or 1e-9
    max_t   = max((o['t'] for o in res['ops']), default=1e-9)

    for op in res['ops']:
        pct  = op['t'] / total_t * 100
        style = OP_STYLES.get(op['color'], 'white')
        ai_s = '—' if op['is_draft'] or op['AI'] == 0 else fmt(op['AI'])
        bar  = sparkbar(op['t'] / max_t, 10)
        if op['is_draft']:
            bound_s = Text('overhead', style='dim')
        elif op['tm'] >= op['tc']:
            bound_s = Text('◀ MEM', style='bold yellow')
        else:
            bound_s = Text('COMP ▶', style='bold cyan')

        t_str = str(op['T']) if not op['is_draft'] else '—'
        tbl.add_row(
            Text(op['name'], style=style),
            t_str, ai_s,
            f'{op["t"]:.3f}',
            f'[dim]{bar}[/]',
            f'{pct:.1f}%' if not op['is_draft'] else '—',
            bound_s,
        )

    console.print(tbl)

    # ── Roofline chart ──
    if not no_chart:
        chart_lines, legend_lines = _build_chart(res, gpu['name'])
        for line in chart_lines:
            console.print(line)
        for line in legend_lines:
            console.print(line)
        console.print()

    # ── Key metrics ──
    step_s = f'{res["step"]:.2f} ms'
    tps_s  = f'{res["tps"]/1000:.2f}k' if res['tps'] >= 1000 else f'{res["tps"]:.0f}'
    vram_t = gpu['vram'] * p['tp']
    vram_p = res['vram_used'] / vram_t * 100
    vram_s = f'{res["vram_used"]:.1f} / {vram_t} GB  ({vram_p:.0f}%)'
    vram_style = 'red' if res['vram_used'] > vram_t else 'yellow' if vram_p > 90 else 'green'

    real_ops = [o for o in res['ops'] if not o['is_draft'] and o['AI'] > 0]
    bot = max(real_ops, key=lambda o: o['t'], default=None)
    bot_s = bot['name'] if bot else '—'
    bot_bound = '[bold yellow]MEMORY-BOUND[/]' if (bot and bot['tm'] >= bot['tc']) else '[bold cyan]COMPUTE-BOUND[/]'

    console.print(
        f'  [dim]Step Time   [/] [bold white]{step_s}[/]      '
        f'[dim]Decode Thpt  [/] [bold cyan]{tps_s} tok/s[/]      '
        f'[dim]Per Request  [/] [bold white]{res["tps_r"]:.1f} tok/s[/]\n'
        f'  [dim]Bottleneck  [/] [white]{bot_s}[/]  {bot_bound}\n'
        f'  [dim]VRAM Est.   [/] [{vram_style}]{vram_s}[/]'
        + ('  [dim](weights {:.1f} + KV {:.1f} GB)[/]'.format(res['wGB'], res['kvGB']) if m else '')
    )

    # ── Speculative Decoding ──
    if p['sd_on']:
        decay_desc = {
            'const': f'α={p["alpha"]:.2f} (constant)',
            'geo':   f'α₁={p["alpha"]:.2f}  β={p["beta"]:.3f} (geo decay)',
            'linear': f'α₁={p["alpha"]:.2f}  δ={p["delta"]:.3f} (linear decay)',
        }[p['alpha_model']]
        speedup_s = ''
        if res['speedup'] is not None:
            sp = res['speedup']
            sp_style = 'green' if sp >= 1.3 else 'yellow' if sp >= 1 else 'red'
            speedup_s = f'    [dim]Speedup[/] [{sp_style}]{sp:.2f}×[/]'
        console.print(
            f'\n  [bold green]Speculative Decoding[/]  '
            f'[white]{SD_LABELS.get(p["sd_method"], "??")}[/]  k={p["k"]}  [dim]{decay_desc}[/]\n'
            f'  [dim]E[accepted] [/] [bold cyan]{res["sd_acc"]:.2f} tok/req[/]{speedup_s}'
        )

        # α per-position bar chart
        if p['alpha_model'] != 'const':
            alphas = get_alpha_per_pos(p['k'], p['alpha'], p['alpha_model'], p['beta'], p['delta'])
            bars_line = '  [dim]α per pos   [/] '
            for i, a in enumerate(alphas, 1):
                h = int(a * 8)
                bar_chr = BARS[h] if h < len(BARS) else '█'
                bars_line += f'[dim]{i}:[/][green]{bar_chr}[/][dim]{a:.2f} [/] '
            console.print(bars_line)
    else:
        console.print('\n  [dim]Speculative Decoding  OFF[/]  '
                      '[dim]— enable with --sd-method dspark --sd-k 7[/]')

    # ── Warnings ──
    warnings = []
    if m and m['has_swa']:
        warnings.append('[yellow]⚠  Sliding Window Attention detected — KV analysis is approximate[/]')
    if m and m['is_mla']:
        warnings.append('[yellow]⚠  MLA (DeepSeek) detected — KV calculation is approximate[/]')
    if gpu.get(p['w_dtype']) is None:
        warnings.append(f'[yellow]⚠  {gpu["name"]} does not support {p["w_dtype"].upper()} natively[/]')
    if res['vram_used'] > vram_t:
        warnings.append(f'[red]✗  VRAM overflow: {res["vram_used"]:.1f} GB > {vram_t} GB available[/]')
    elif vram_p > 90:
        warnings.append(f'[yellow]⚠  VRAM at {vram_p:.0f}% — leaves little room for activation + KV pool headroom[/]')
    if b_vs_tstar and p['B'] < tstar * 0.3:
        warnings.append(f'[yellow]⚠  B={p["B"]} is far below T*={tstar:.0f} — increasing batch gives near-linear throughput gain[/]')
    if p['sd_on'] and m and m['is_moe'] and p['B'] <= 4:
        warnings.append('[yellow]⚠  SD on MoE at low batch: verify pass loads more experts — may not be faster than baseline[/]')
    if p['tp'] > 1 and m and m['n_kv'] < p['tp']:
        warnings.append(f'[red]✗  n_kv_heads={m["n_kv"]} < TP={p["tp"]} — cannot shard KV heads across all GPUs[/]')

    if warnings:
        console.print()
        for w in warnings:
            console.print(f'  {w}')

    console.print()


# ── Plain (no rich) Output ─────────────────────────────────────────────────────
def print_plain(m, p, gpu, res, gpu_key, repo, src):
    W = 70
    sep = '─' * W

    def row(label, value):
        print(f'  {label:<14}{value}')

    print('\n' + '═' * W)
    print('  LLM Roofline Analyzer — CLI')
    print('═' * W)

    if m:
        total_b = m['total_p'] / 1e9
        repo_str = f'{repo}  ' if repo else ''
        print(f'  Model     {repo_str}{m["arch"]}  ≈{total_b:.1f}B params')
        print(f'            H={m["H"]} L={m["L"]} h={m["n_h"]}/kv={m["n_kv"]} hd={m["hd"]} FFN={m["ffn_sz"]}')
    def s(label): return f'[{label}]'
    tp_str = f' ×{p["tp"]} TP {s(src["tp"])}' if p['tp'] > 1 else ''
    flops_val = gpu.get(p['w_dtype']) or gpu.get('fp16') or '?'
    print(f'  Hardware  {gpu["name"]}{tp_str}  {p["w_dtype"].upper()} {s(src["dtype"])} {flops_val} TFLOPS  {gpu["bw"]} GB/s')
    print(f'  Workload  B={p["B"]} [workload]  ctx={p["ctx"]} {s(src["ctx"])}  '
          f'max-seqs={p["max_seqs"]} {s(src["max_seqs"])}  max-batch={p["max_batch"]} {s(src["max_batch"])}')
    print(f'\n  Ridge  {res["ridge_ai"]:.0f} ops/byte    T*  {res["t_star"]:.0f} tokens')
    print(sep)

    total_t = res['op_time'] or 1e-9
    hdr = f'  {"Operator":<30} {"T":>5} {"AI":>8} {"ms":>8} {"Pct":>6}  Bound'
    print(hdr)
    print('  ' + '─' * (len(hdr) - 2))
    for op in res['ops']:
        pct   = op['t'] / total_t * 100
        ai_s  = '—' if op['is_draft'] or op['AI'] == 0 else fmt(op['AI'])
        bound = 'overhead' if op['is_draft'] else ('MEM' if op['tm'] >= op['tc'] else 'COMP')
        t_str = str(op['T']) if not op['is_draft'] else '—'
        pct_s = f'{pct:.1f}%' if not op['is_draft'] else '—'
        print(f'  {op["name"]:<30} {t_str:>5} {ai_s:>8} {op["t"]:>8.3f} {pct_s:>6}  {bound}')

    print(sep)
    tps_s = f'{res["tps"]/1000:.2f}k' if res['tps'] >= 1000 else f'{res["tps"]:.0f}'
    vram_t = gpu['vram'] * p['tp']
    vram_p = res['vram_used'] / vram_t * 100
    print(f'  Step      {res["step"]:.2f} ms')
    print(f'  Thpt      {tps_s} tok/s   |  {res["tps_r"]:.1f} tok/s/req')
    print(f'  VRAM      {res["vram_used"]:.1f} / {vram_t} GB  ({vram_p:.0f}%)')
    if p['sd_on']:
        print(f'  SD        {SD_LABELS.get(p["sd_method"], "??")}  k={p["k"]}  '
              f'E[acc]={res["sd_acc"]:.2f} tok/req')
        if res['speedup'] is not None:
            print(f'  Speedup   {res["speedup"]:.2f}×')
    print()


# ── Argument Parsing ───────────────────────────────────────────────────────────
def build_parser():
    p = argparse.ArgumentParser(
        prog='roofline',
        description='LLM Roofline Analyzer — read vLLM YAML, print serving performance analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
YAML formats supported:
  flat vLLM config   model: Qwen/Qwen3-8B \\n dtype: fp8 \\n ...
  docker-compose     services.NAME.command / args
  kubernetes         spec.containers.*.args / spec.template.spec.containers.*.args

GPU presets: GB300  H200_SXM  H100_SXM5  H100_PCIe  A100_SXM4  A100_PCIe  A10G

Examples:
  python roofline_cli.py vllm_config.yaml --gpu H100_SXM5
  python roofline_cli.py docker-compose.yml --gpu A100_SXM4 --tp 4 --batch 64
  python roofline_cli.py --model Qwen/Qwen3-8B --gpu H100_SXM5 --dtype fp8 --tp 2
  python roofline_cli.py --model deepseek-ai/DeepSeek-V3 --gpu H200_SXM \\
      --sd-method mtp --sd-k 4 --alpha-model geo --alpha 0.85 --beta 0.9
  python roofline_cli.py --list-gpus
        """,
    )
    p.add_argument('yaml_file', nargs='?',
                   help='path to vLLM config / docker-compose.yml / k8s YAML')
    p.add_argument('--gpu', default='H100_SXM5', choices=list(GPUS),
                   metavar='GPU', help=f'GPU preset  [{"|".join(GPUS)}]')
    p.add_argument('--tp', type=int, help='tensor parallel size  [overrides YAML tensor-parallel-size]')
    p.add_argument('--batch', type=int, default=32,
                   help='concurrent decode requests  (default: 32)  [workload param, not in vLLM YAML]')
    p.add_argument('--ctx', type=int, default=None,
                   help='context length tokens  (default: 4096)  [workload param — not max-model-len]')
    p.add_argument('--max-seqs', type=int, dest='max_seqs',
                   help='max-num-seqs override  [overrides YAML max-num-seqs]')
    p.add_argument('--max-batch', type=int, dest='max_batch',
                   help='max-num-batched-tokens override  [overrides YAML max-num-batched-tokens]')
    p.add_argument('--pref', type=int, default=0,
                   help='chunked-prefill tokens per step  (default: 0)  [workload param, not in vLLM YAML]')
    # Model source
    p.add_argument('--model', metavar='REPO',
                   help='HuggingFace repo ID — overrides YAML model field')
    p.add_argument('--config', type=Path, metavar='PATH',
                   help='local config.json path (skips HF fetch)')
    # Precision overrides
    p.add_argument('--dtype', help='weight dtype override  (fp8 fp16 bf16 int8 int4)')
    p.add_argument('--kv-dtype', dest='kv_dtype',
                   help='KV cache dtype override  (fp16 fp8 int8)')
    # Calibration
    p.add_argument('--mfu', type=float, default=0.5,
                   help='Model FLOP Utilization  (default: 0.5)')
    p.add_argument('--mbu', type=float, default=0.8,
                   help='Memory BW Utilization  (default: 0.8)')
    p.add_argument('--fixed-ms', type=float, default=2.0, dest='fixed_ms',
                   help='fixed overhead per step ms  (default: 2.0)')
    # Speculative decoding
    p.add_argument('--sd-method', dest='sd_method', choices=list(SD_LABELS),
                   metavar='METHOD',
                   help=f'SD method  [{"|".join(SD_LABELS)}]  [overrides YAML speculative-config]')
    p.add_argument('--sd-k', type=int, default=None, dest='sd_k',
                   help='draft length k  (default: 7 or from YAML num-speculative-tokens)')
    p.add_argument('--alpha', type=float, default=0.7,
                   help='base acceptance rate α₁  (default: 0.7)')
    p.add_argument('--alpha-model', choices=['const', 'geo', 'linear'], default='const',
                   dest='alpha_model',
                   help='α decay model  const|geo|linear  (default: const)')
    p.add_argument('--beta', type=float, default=0.9,
                   help='geometric decay factor β  (default: 0.9)')
    p.add_argument('--delta', type=float, default=0.05,
                   help='linear decay step δ  (default: 0.05)')
    # Misc
    p.add_argument('--list-gpus', action='store_true', dest='list_gpus',
                   help='print GPU presets and exit')
    p.add_argument('--no-color', action='store_true', dest='no_color',
                   help='plain text output (no rich formatting)')
    p.add_argument('--no-chart', action='store_true', dest='no_chart',
                   help='skip the ASCII roofline chart')
    p.add_argument('--tui', action='store_true',
                   help='full-screen TUI mode (press Ctrl+C to exit)')
    return p


def main():
    parser = build_parser()
    args   = parser.parse_args()

    # ── --list-gpus ──
    if args.list_gpus:
        if HAS_RICH and not args.no_color:
            console = Console()
            tbl = Table(title='GPU Presets', box=rbox.SIMPLE_HEAD, header_style='dim')
            tbl.add_column('Key',         style='bold cyan')
            tbl.add_column('Name')
            tbl.add_column('FP8 TFLOPS',  justify='right')
            tbl.add_column('FP16 TFLOPS', justify='right')
            tbl.add_column('BW GB/s',     justify='right')
            tbl.add_column('VRAM GB',     justify='right')
            for key, g in GPUS.items():
                tbl.add_row(key, g['name'],
                            str(g['fp8']) if g['fp8'] else '[dim]—[/]',
                            str(g['fp16']), str(g['bw']), str(g['vram']))
            console.print(tbl)
        else:
            print(f'  {"Key":<14} {"FP8":>8} {"FP16":>8} {"BW":>8} {"VRAM":>6}')
            for key, g in GPUS.items():
                fp8 = str(g['fp8']) if g['fp8'] else '—'
                print(f'  {key:<14} {fp8:>8} {str(g["fp16"]):>8} {str(g["bw"]):>8} {str(g["vram"]):>6}')
        return

    # ── Parse YAML ──
    flags = {}
    if args.yaml_file:
        path = Path(args.yaml_file)
        if not path.exists():
            print(f'Error: file not found: {args.yaml_file}', file=sys.stderr)
            sys.exit(1)
        text = path.read_text()
        if not HAS_YAML and ('services:' in text or 'containers:' in text):
            print('Warning: pyyaml not installed — nested YAML (docker-compose/k8s) may not parse correctly.\n'
                  '  Install with: pip install pyyaml', file=sys.stderr)
        data = load_yaml(text)
        flags = extract_flags_from_yaml(data) if isinstance(data, dict) else {}
        if not flags:
            # Last resort: treat the whole file as a vLLM command string
            flags = parse_vllm_flags(text)

    # ── Resolve each parameter: CLI arg → YAML flag → hardcoded default ──
    # src tracks where each key came from, shown in the config summary.
    def resolve(cli_val, yaml_key, default, cast=str):
        """Return (value, source_label) preferring CLI > YAML > default."""
        if cli_val is not None:
            return cast(cli_val), 'cli'
        raw = flags.get(yaml_key)
        if raw is not None:
            return cast(raw), 'yaml'
        return default, 'default'

    gpu_key = args.gpu
    gpu     = GPUS[gpu_key]

    tp,       tp_src       = resolve(args.tp,       'tensor-parallel-size',    1,     int)
    ctx,      ctx_src      = resolve(args.ctx,       None,                   4096,    int)
    max_seqs, ms_src       = resolve(args.max_seqs,  'max-num-seqs',          256,    int)
    max_batch,mb_src       = resolve(args.max_batch, 'max-num-batched-tokens', 8192,  int)

    # ctx gets special treatment: warn if max-model-len in YAML differs greatly
    yaml_max_len = int(flags.get('max-model-len', 0))
    if yaml_max_len and ctx_src == 'default' and yaml_max_len != ctx:
        print(f'Note: YAML max-model-len={yaml_max_len} — using --ctx {ctx} for workload analysis. '
              f'Pass --ctx {yaml_max_len} to analyze worst-case.', file=sys.stderr)

    # dtype: check both --dtype and --quantization in YAML
    raw_dtype = args.dtype or flags.get('dtype') or flags.get('quantization')
    if raw_dtype:
        dtype_src = 'cli' if args.dtype else 'yaml'
    else:
        raw_dtype, dtype_src = 'bf16', 'default'
    w_dtype = DTYPE_MAP.get(raw_dtype.lower(), 'bf16')

    raw_kv = args.kv_dtype or flags.get('kv-cache-dtype')
    if raw_kv:
        kv_src = 'cli' if args.kv_dtype else 'yaml'
    else:
        raw_kv, kv_src = 'fp16', 'default'
    kv_dtype = KV_MAP.get(raw_kv.lower(), 'fp16')

    if gpu.get(w_dtype) is None:
        print(f'Warning: {gpu["name"]} has no native {w_dtype.upper()} support — '
              f'calculations use fp16 TFLOPS.', file=sys.stderr)

    # ── Speculative Decoding — CLI always wins over YAML ──
    # Priority: --sd-method (cli) > speculative-config (yaml) > off
    sd_method_src = 'off'
    sd_on     = False
    sd_method = 'dspark'
    sd_k      = 7

    if args.sd_method is not None:
        # Explicit CLI flag — ignore YAML speculative config entirely
        sd_on, sd_method, sd_method_src = True, args.sd_method, 'cli'
        sd_k = args.sd_k if args.sd_k is not None else int(flags.get('num-speculative-tokens', 7))
    elif 'speculative-config' in flags or 'speculative-model' in flags:
        sd_on, sd_method_src = True, 'yaml'
        cfg_raw = flags.get('speculative-config', '')
        try:
            cfg = json.loads(cfg_raw)
            method_map = {'ngram': 'ngram', 'prompt_lookup': 'ngram', 'draft_model': 'draft',
                          'eagle': 'eagle', 'medusa': 'eagle', 'deepseek_mtp': 'mtp'}
            sd_method = method_map.get(cfg.get('method', ''), 'dspark')
            sd_k = int(cfg.get('num_speculative_tokens', flags.get('num-speculative-tokens', 7)))
        except (json.JSONDecodeError, TypeError):
            sd_method = 'draft' if flags.get('speculative-model') else 'dspark'
            sd_k = int(flags.get('num-speculative-tokens', 7))
    elif 'num-speculative-tokens' in flags:
        sd_on, sd_method_src = True, 'yaml'
        sd_k = int(flags['num-speculative-tokens'])

    # --sd-k without --sd-method: override k even when SD came from YAML
    if args.sd_k is not None and args.sd_method is None and sd_on:
        sd_k = args.sd_k

    src = dict(tp=tp_src, ctx=ctx_src, max_seqs=ms_src, max_batch=mb_src,
               dtype=dtype_src, kv=kv_src, sd=sd_method_src)

    # ── Build params ──
    p = dict(
        B=args.batch, ctx=ctx, pref=args.pref,
        max_seqs=max_seqs, max_batch=max_batch,
        w_dtype=w_dtype, kv_dtype=kv_dtype, tp=tp,
        mfu=args.mfu, mbu=args.mbu, fixed_ms=args.fixed_ms,
        sd_on=sd_on, sd_method=sd_method, k=sd_k,
        alpha=args.alpha, alpha_model=args.alpha_model,
        beta=args.beta, delta=args.delta,
        draft_ms=1.0, mtp_h=1, draft_p=0.5, eagle_p=0.3,
    )

    # ── Load model ──
    repo     = args.model or flags.get('model')
    model_cfg = None

    if args.config:
        try:
            model_cfg = json.loads(args.config.read_text())
        except Exception as e:
            print(f'Error reading {args.config}: {e}', file=sys.stderr)
            sys.exit(1)
    elif repo:
        print(f'Fetching config.json from HuggingFace: {repo} ...', end='', flush=True, file=sys.stderr)
        model_cfg = fetch_hf_config(repo)
        print(' ✓' if model_cfg else ' ✗  (CORS/network — use --config path/to/config.json)', file=sys.stderr)

    m   = parse_model(model_cfg) if model_cfg else None
    res = calc_step(m, p, gpu)

    # ── Print ──
    use_rich = HAS_RICH and not args.no_color
    if use_rich and args.tui:
        run_tui(m, p, gpu, res, gpu_key, repo, src)
    elif use_rich:
        print_rich(m, p, gpu, res, gpu_key, repo, src, no_chart=args.no_chart)
    else:
        print_plain(m, p, gpu, res, gpu_key, repo, src)

    if not use_rich and not HAS_RICH:
        print('  tip: pip install rich  for a nicer output', file=sys.stderr)


if __name__ == '__main__':
    main()

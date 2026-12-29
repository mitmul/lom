# LOM — LLMs Optimized for Metal

**English** | [日本語](README.ja.md)

**LOM (LLMs Optimized for Metal)** is a collection of **hand-crafted, hardware-limit custom Metal inference engines** engineered from scratch for Apple Silicon unified memory, unified behind a **zero-overhead multi-model C backend API (`engine/common/lom_api.h`)** and paired with a **100% native macOS AppKit chat & coding-agent app (`LOM.app`)** supporting **full 1M (`1,048,576`) dynamic context** and orthogonal pairing with **Claude Code**, **OpenAI Codex**, and **Hermes Agent**.

---

## Supported Models

| Model Family | Arch ID | Engine Directory | Official Max Context | Capabilities | M1 Max Peak Decode |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (Hybrid GatedDeltaNet + QSA + 257-Expert MoE + 27L ViT) | `qwen4` | [`engine/qwen4/`](engine/qwen4/README.md) | **1,048,576 (1M)** (dynamic 16K→1M KV, Q64 RoPE, 262K-group QSA) | Q4_g64 GEMV/GEMM, Native 27L Metal Vision (Image & PDF), 3D M-RoPE, Lossless MTP, XML Tool Calling, Reasoning Effort (`off`/`low`/`high`/`xhigh`), 4-slot State Snapshots | **126.4–129.6 tok/s** (Pure M=1) / **139.3–148.2 tok/s** (Lossless MTP-1) |
| **Muse-Glimmer-1.5-30B** & **CHiPS-Abliterated** (52L Dense Hybrid SWA/NoPE + 50L ViT-G/14) | `muse_glimmer` | [`engine/muse_glimmer/`](engine/muse_glimmer/README.md) | **1,048,576 (1M)** (dynamic 16K→1M KV, Q64 RoPE, 128-split Split-KV) | Ultra-Fast `Q4_g64_span` (17.6 GB) & Lossless `Q8_sym_g64` (30.0 GB) GEMV/HMMA, Direct HF Safetensors & GGUF Conversion, Native 50L Metal ViT-G/14 Vision (Image & PDF), GQA-16 Split-KV + Short-Ctx Fast Path, Lossless PLD Speculative, ATEM Tool Calling, Reasoning Strength (`low`/`medium`/`high`/`xhigh`), 4-slot State Snapshots | **22.30–22.43 tok/s** (`Q4_g64`, `332.6 GB/s`, **93.4% ceiling**) / **12.41–12.53 tok/s** (`Q8_sym_g64`, `339.4–342.6 GB/s`, **95.3–96.2% ceiling**) |

> LOM is designed from the ground up to host multiple model-specific, hardware-limit Metal implementations under `engine/<arch>/` (and optional tuning pipelines under `training/<arch>/`), all pluggable into `liblom.dylib` and `LOM.app` via `LomBackendOps` with **0% dispatch overhead inside the GPU decode loop**.

---

## Hardware-Limit Performance: `qwen4` Backend (Apple M1 Max 64 GB)

Model: `Qwen4-35B-A3B-metal` (`qwen4_core.bin` 20.97 GB + `qwen4_ple_q4.bin` 10.56 GB, GPU allocated ~32.5 GB / 64.42 GB at launch, Context up to **1,048,576 (1M)** with dynamic on-demand KV growth; optional `qwen4_vision.bin` 894 MB lazy-loaded on first image/PDF)  
M1 Max raw DRAM read bandwidth ceiling: **356–362 GB/s** (theoretical bus 409.6 GB/s / 2.031 GB active traffic per decoded token / 2.2–3.3 µs Metal barrier drain)

### End-to-End Decode Throughput (Pure M=1 & Lossless MTP-1)

| Configuration | Wall (tok/s) | GPU (tok/s) | Host+UI Overhead | Effective BW / Notes |
|---|---:|---:|---:|---|
| 1. Original Engine (Sequential CB, CPU Sample, Unoptimized) | 87.27 | — | — | 177.2 GB/s (baseline) |
| 2. Previous 2-Deep Pipeline (Pre-optimization) | 105.80 | 106.34 | 0.51% | 214.9 GB/s |
| 3. **Pure M=1 Pipeline (Greedy, 128-tok peak)** | **126.44** | **129.09** | **0.56%** | **256.8 GB/s (72.1% of 356 GB/s ceiling)** |
| 4. **Pure M=1 Pipeline (Top-K/P `T=0.7`, 128-tok peak)** | **125.01** | **129.62** | **0.53%** | **253.9 GB/s (`cpu_fallbacks = 0`)** |
| 5. **Pure M=1 Live Chat (Japanese Tech, `T=0.7`, 200 tok)** | **126.00** | **127.20** | **0.95%** | **+44.4% faster than baseline** |
| 6. **Lossless MTP-1 (Japanese Tech, `T=0.7`, acc 64.5%)** | **121.13** | **128.56** | — | Exact distribution (strict rejection sampling) |
| 7. **Lossless MTP-1 (C++17 Code Gen, `T=0.7`, acc 92.3%)** | **139.32** | **148.18** | — | **Breaks the M=1 DRAM wall (+59.6% vs baseline)** |

### Per-Component DRAM Bandwidth Efficiency (Pure M=1 / Apple M1 Max)

| Component | Traffic | Measured Time | Effective BW | % of Physical Ceiling (incl. barriers) |
|---|---:|---:|---:|---:|
| `1x lm_head [248320×2048]` (`gemv_q4_g64_fm64_nr4`) | 286.1 MB | **0.755 ms** | **378.9 GB/s** | **100%** (exceeds raw copy) |
| `30x Lin in_ab_sk4 \|\| in_qkvz NR4` | 432.6 MB | **1.255 ms** | **344.8 GB/s** | **99.2%** |
| `10x Full Attn qkv_idx` + `attn_o_hc` | 160.7 MB | **0.503 ms** | **319.5 GB/s** | **95%+** |
| `30x Lin out_proj_hc` (`out_proj_sk2_nr2_fm64_hc_inject`) | 141.6 MB | **0.496 ms** | **285.6 GB/s** | **91.5%** |
| `40x MoE ALL` (`rtr_sk4 + topk\|\|sh + pure_gu + dn_3SG`) | 679.1 MB | **2.456 ms** | **276.6 GB/s** | **92%+** |
| `30x Fused 1-TG/head DeltaNet` (`uint4` 8×BF16, 30b) | 70.0 MB | **0.300 ms** | **233.1 GB/s** | **86%+** |
| `81x Hyper-Connection` (`norm + sk8_down + interl_up`) | 196.0 MB | **1.469 ms** | **133.5 GB/s** | 243-barrier latency bound |

- **+44.4% faster in Pure M=1 (`87.27` → `126.0–129.6 tok/s`) and up to +59.6% with Lossless MTP-1 (`139.3 tok/s Wall` / `148.2 tok/s GPU`)**
- **0.5–1.3% Host + UI overhead during live GUI streaming** (indistinguishable from headless peak GPU throughput)
- **100% Multi-Turn KV / DeltaNet Prefix Cache Hits** across text, image, and PDF conversations (0 ms reuse of prior turns)
- **Exact Numerical & Tokenizer Parity**: Bit-exact / `cos_sim = 1.000000` match against the reference text engine, **`cos_sim = 0.999995`** (`mean_diff = 0.00011`) on the 27-layer Metal Vision Encoder vs BF16/FP32 reference, and 100% bit-exact match with the official `Qwen4FastTokenizer` (tiktoken + `encoding_qwen4.py`) across all four Reasoning Effort levels (`off` / `low` / `high` / `xhigh`).

---

## Hardware-Limit Performance: `muse_glimmer` Backend (Apple M1 Max 64 GB)

- **Supported Models**: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (HF BF16 safetensors) and [`Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF`](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF) (direct GGUF → Metal conversion with automatic interleaved-RoPE Q/K unpermutation & pre-centered norm detection). Both support **Ultra-Fast `Q4_g64_span` (17.61 GB, 14.917 GB/tok)** and **Lossless `Q8_sym_g64` (30.03 GB, 27.343 GB/tok)** transparently from `manifest.json`, sharing the 50-layer ViT-G/14 Vision Encoder (`muse_glimmer_vision.bin`, 3.85 GB) and full **1,048,576 (1M)** dynamic context.
- **Pre-Converted Weights (Hugging Face, ready to run with `LOM.app`)**: [`mitmul/Muse-Glimmer-1.5-30B-Metal-Q8`](https://huggingface.co/mitmul/Muse-Glimmer-1.5-30B-Metal-Q8) (self-contained `muse_glimmer_core.bin` 30.03 GB `Q8_sym_g64` + `muse_glimmer_vision.bin` 3.85 GB FP16 50-layer ViT-G/14 + tokenizer + `manifest.json`)

M1 Max raw DRAM read ceiling: **356.23 GB/s**.

### Precision & End-to-End Performance (`Q4_g64_span` Ultra-Fast vs `Q8_sym_g64` Lossless)

| Metric / Configuration | `Q4_g64_span` Ultra-Fast (17.6 GB, `14.917 GB/tok`) | `Q8_sym_g64` Lossless (30.0 GB, `27.343 GB/tok`) |
|---|---|---|
| **52-Layer Text Parity vs Exact BF16 Reference** | **CosSim = `0.9983555`**, **KL = `0.000001`** (Top-1 exact) | **CosSim = `0.9999908–0.9999926`**, **KL = `0.000000`** (Top-5 exact) |
| **State Snapshot Save/Restore Parity** | **`max\|diff\| = 0.00000000`** (bit-exact) | **`max\|diff\| = 0.00000000`** (bit-exact) |
| **Live 2-Deep Pipeline (`T=1.0, top_p=0.95, top_k=64`)** | **22.30 tok/s wall** / **22.36 tok/s GPU** (`332.6 GB/s`, **93.4%**, `fb=0`) | **12.45–12.50 tok/s wall** / **12.46–12.51 tok/s GPU** (`340.4–341.8 GB/s`, **95.6–95.9%**, `fb=0`) |
| **Quick Bench (Sync M=1 / 2-Deep GPU Peak)** | **22.18 tok/s wall** / **22.43 tok/s GPU** (`44.59 ms`) | **12.50–12.53 tok/s wall** / **12.59–12.61 tok/s GPU** (`79.44 ms`) |
| **Prefill 512 tokens / 16.38K Needle-in-a-Haystack** | `122.1 tok/s` (512) / **`91.7 tok/s`** (16.38K, `19.31 tok/s` decode, `"749281"` recalled) | `121.3–124.6 tok/s` (512) / `85.4 tok/s` (16.35K, `11.76 tok/s` decode, `"749281"` recalled) |
| **Lossless PLD Speculative Decode (Greedy)** | Same tokens as M=1 in 5 of 6 prompts (the other parts at a near tie, 0.004 in the logits) | **1.04–1.06×** (`11.83–12.92 tok/s`), same tokens as M=1 in 6 of 6 prompts |
| **Live `LOM.app` GUI Direct Chat (Multi-Turn)** | **21.61–21.64 tok/s** (`0.11–0.13%` UI overhead, `408 tok` KV hit) | **12.50 tok/s** (`0.06–0.08%` UI overhead, `449–830 tok` KV hit) |
| **Live `LOM.app` × Hermes Agent (2 Live Tools)** | **20.14 tok/s** (`300.4 GB/s`, `5,473 tok` KV hit) | **11.67–12.18 tok/s** (`319.0–333.1 GB/s`, `5,635–5,720 tok` KV hit) |
| **50-Layer Vision Parity (`use_ij_pos_encoding=true`)** | **Shared 50L ViT-G/14** (`1,239 ms` / 216 vis tok) | **CosSim vs FP32 = `0.99998`** (336×336) / **`0.99993`** (336×504) |

### Speculative Decoding with the DFlash-2 Draft Model (`muse_glimmer`)

With the official draft model ([`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant), 5 layers) next to the target weights, LOM drafts 7 tokens per round, verifies a tree of 8 rows in one pass over the weights, and accepts on the GPU. Greedy decoding follows the target's argmax, and sampling uses rejection sampling, so the output distribution stays that of the target model.

Measured with `bench_spec.py` on an M1 Max 64 GB (6 prompts × 200 tokens, all tokens / all seconds, M=1 and DFlash-2 interleaved, `T=1` with 16 seeds at Q8 and 4 at Q4). The GPU was idle at the start, and each row kept it busy for 2 to 44 minutes. Other programs used the CPU during all runs (mean load average 13 to 22), so M=1 is up to 9% slower than in the tables above:

| | M=1 | DFlash-2 | Speed-up |
|---|---:|---:|---:|
| **`Q8_sym_g64`, greedy** | 11.56 tok/s | **38.72 tok/s** | **3.35×** |
| **`Q8_sym_g64`, `T=1.0, top_p=0.95, top_k=64`** | 11.41 tok/s | **34.72 tok/s** | **3.04×** |
| `Q4_g64_span`, greedy | 20.45 tok/s | **39.75 tok/s** | **1.94×** |
| `Q4_g64_span`, `T=1.0, top_p=0.95, top_k=64` | 20.30 tok/s | **38.57 tok/s** | **1.90×** |

The gain depends on the text: at Q8 it ranges from 2.3× for a Japanese explanation to 4.8× for mathematics (greedy), and from 2.2× to 4.8× at `T=1`, where the 16 seeds gave 2.86× to 3.29× (95% interval of the total: 2.98× to 3.11×). Q4 gains less because its verification pass is limited by GPU arithmetic instead of memory bandwidth. For the same reason Q4 slows down under sustained load, when macOS lowers the GPU clock (from 1296 MHz at 45 W to a mix of 1296, 972 and lower steps at about 30 W): a round takes about 80 ms in the first 10 seconds and 91 to 123 ms after a minute. The best greedy runs measured so far were 40.60 tok/s (3.42×, 256 tokens per prompt) at Q8 and 45.78 tok/s (2.14×) at Q4.

- Convert the draft model once (`convert_dflash.py`, 1.94 GB), then run `calibrate_head.py` once (about 10 minutes, adds 0.22 GB). It adds a rank-1024 `lm_head` that ranks the draft candidates. The engine computes exact logits for the best 128 only, which shortens the draft step from 10.6 to 7.5 ms at Q8. Without this step, or with `LOM_DFLASH_HEAD=full`, drafting uses the full `lm_head`. The engine finds `Muse-Glimmer-1.5-30B-assistant-metal` next to the target model folder, or the folder in `LOM_DFLASH_DIR` (`off` disables it). It also works with the CHiPS-Abliterated weights.
- `LOM.app` and the local API use it automatically (**Speculative Decode → Auto**), and the KV prefix cache keeps working.
- Poems and fiction at `T=1` are hard to draft and gain less. In 18 such runs of up to 700 tokens, Q8 always ran at 1.16× the M=1 speed or better. At Q4 a round takes as long as about 2.0 plain steps, so some texts would run slower than M=1. When drafting falls 12 tokens behind, the engine therefore takes 64 to 512 plain steps before it drafts again. In 24 Q4 runs on mostly hard text this gave 1.15× on average (0.92× at worst). `LOM_DFLASH_FALLBACK` sets the number of tokens (`0` = never switch).
- Extra memory: the draft model plus re-ordered copies of the scales, about 3.0 GB (Q8) or 4.0 GB (Q4). It is allocated whenever the draft model is found, also with **Speculative Decode → Off**. To free it, move the draft model folder away or set `LOM_DFLASH_DIR=off`.
- The passes run on the GPU only. Prototypes that gave part of every FFN to the CPU (1 to 13%) or to the Neural Engine (3 to 13%) made the Q8 verification pass slower: 88.7 ms at best with the CPU and 87.1 ms with the Neural Engine, against 84 to 85 ms on the GPU alone. Handing data over twice per layer costs 4 to 6 ms per pass. The CPU prepares the commands of the next round while the GPU runs.
- At `T=0` a result can differ from M=1 where the top two tokens nearly tie: splitting the same tokens into different passes moves the logits by up to about 0.1. Plain M=1 decoding has the same property (a turn continued from the KV cache versus one computed from the start). In `bench_spec.py`, 11 of 12 greedy runs matched M=1 token for token.

### Per-Component DRAM Bandwidth Efficiency (`muse_glimmer` M=1 / Apple M1 Max)

| Component (52 Layers + Untied LM Head) | `Q4_g64_span` Traffic / Time / BW | `Q8_sym_g64` Traffic / Time / BW |
|---|---:|---:|
| `52x attn_qkvg  [8704×6656]` (`q4_4lpg_nr4` / `q8_4lpg_nr2`) | 1,694.6 MB / **5.005 ms** / **338.6 GB/s** | 3,106.7 MB / **8.940–9.005 ms** / **345.0–347.5 GB/s** |
| `52x attn_o     [6656×4096]` (`q4_sk2_4lpg_nr2` / `q8_sk2_nr2`) | 797.4 MB / **2.437 ms** / **327.2 GB/s** | 1,462.0 MB / **4.095–4.283 ms** / **341.3–357.0 GB/s** |
| `52x mlp_gu+act [39936×6656]` (`q4_4lpg_swiglu` / `q8_sk2_swiglu`) | 7,775.1 MB / **21.557 ms** / **360.7 GB/s** | 14,254.3 MB / **39.247–40.357 ms** / **353.2–363.2 GB/s** |
| `52x mlp_down   [6656×19968]` (`q4_sk2_4lpg_nr2` / `q8_sk2_nr2`) | 3,887.5 MB / **11.506 ms** / **337.9 GB/s** | 7,127.1 MB / **20.056–20.646 ms** / **345.2–355.4 GB/s** |
| `1x  lm_head    [202048×6656]` (`q4_4lpg_lm_head` / `q8_sk2_lm_head`) | 756.5 MB / **2.070–2.215 ms** / **341.5–365.4 GB/s** | 1,386.9 MB / **3.794–3.854 ms** / **359.8–365.5 GB/s** |
| **Total Weight GEMVs** | **14,911.1 MB / 42.720 ms / 349.0 GB/s (98.0%)** | **27,337.0 MB / 76.197 ms / 358.8 GB/s (100%)** |

---

## Full 1M (`1,048,576`) Dynamic Context Window (`qwen4` & `muse_glimmer`)

Both **Qwen4-35B-A3B** and **Muse-Glimmer-1.5-30B** support their full official native **`max_position_embeddings = 1,048,576` (1M tokens)** with **zero idle Unified Memory bloat**, **zero short-context speed regression**, and **FP64-grade numerical precision up to `pos = 1,048,575`**:

- **Per-Layer Dynamic On-Demand KV Growth**: Both engines replace monolithic multi-GB KV allocations with per-layer `MTLBuffer` arrays (`buf_kv_k/v/idx_k_comp[10]` for Qwen4; `buf_global_k/v[13]` for Muse-Glimmer 1.5). Initial KV capacity starts at `min(max_seq, 16,384)` (~342 MB Qwen4 / ~218 MB Muse-Glimmer) and doubles transparently via high-speed GPU `MTLBlitCommandEncoder` copies (+ `MTLResidencySet` updates) up to `1,048,576` — even mid-stream inside the 2-deep GPU-pipelined decode loop.
- **Exact 64-Bit Fixed-Point (`Q64`) RoPE**: Replaces naive FP32 `float(pos) * inv_freq` trig calls (which accumulate `0.024–0.039 rad` phase drift at `pos = 1,048,575` under `MTLMathModeFast`) with exact 64-bit unsigned integer modular turn multiplication (`(ulong)pos * turn_q64`), achieving **`2.81e-7`** (Qwen4) and **`1.84e-6`** (Muse-Glimmer) max `cos`/`sin` error vs FP64.
- **Full-1M Qwen4 QSA Sparse Top-512 Indexer & Memory Reductions**: Replaces the 4,096-group (`16K`) ceiling with a 2-pass device-buffer Metal indexer (`qsa_indexer_score_long` + 1024-bin histogram `qsa_indexer_select_long` + 9-stage Bitonic Sort) across all **`262,144` groups**, converts `idx_k_raw` into a fixed 1,024-slot ring buffer (**5.12 MB** vs **5.37 GB** at 1M; snapshot raw keys shrink to **20 KB**), lazily allocates MTP KV (0 bytes when MTP is off), and eliminates multi-GB `prefill_H_all` CPU buffers via zero-copy interleaved MTP prefill.
- **Muse-Glimmer Long-Context Split-KV**: Scales Global Full-Attention Split-KV up to `128` splits (`256` threadgroups across all Apple Silicon GPU cores) while preserving `<= 32` splits on local 2,048-window SWA layers.

### Verified 1M Long-Context Results (`./build/test_long_context` & Live `LOM.app`)

| Verification Test | Measured Result |
|---|---|
| **Qwen4 Q64 RoPE + 1024-Ring (`pos = 1,048,575`)** | `max_q_err = 2.808e-07` (FP32), `max_comp_err = 9.761e-04` (FP16) vs FP64 |
| **Qwen4 Full-1M QSA Top-512 (`262,144` groups)** | **512/512 exact sorted recall** (normal + extreme-outlier fallback + causal edge), **`1.973 ms/layer`** (`score 0.461 + select 1.512 ms`) |
| **Muse-Glimmer Q64 RoPE (`pos = 1,048,575`)** | `max_q_err = 1.839e-06` (FP32), `max_k_err = 8.536e-04` (FP16) vs FP64 |
| **Live Qwen4-35B-A3B @ `max_seq = 1,048,576`** | Initial GPU **`32.42 GB`** → prefill `16,380` tok (`400.6 tok/s`) → mid-stream `16,384 → 32,768` growth (`33.13 GB`, `82.97 tok/s`), **24/24 bit-exact greedy parity**, Save/Restore `max_logit_diff = 0.000000` (`cos_sim = 1.00000000`) |
| **Live Muse-Glimmer-1.5-30B (`Q8`) @ `max_seq = 1,048,576`** | Initial GPU **`30.52 GB`** → prefill `16,350`-tok Needle-in-a-Haystack (`85.4 tok/s`) → mid-stream `16,384 → 32,768` growth (`30.96 GB`, `11.76 tok/s`), **exact passkey `"749281"` recalled from >16.3K tokens back**, Save/Restore `max_logit_diff = 0.000000` |
| **Live Muse-Glimmer-1.5-30B-CHiPS-Abliterated (`Q4`) @ `max_seq = 1,048,576`** | Initial GPU **`18.10 GB`** → prefill `16,376`-tok Needle-in-a-Haystack (`91.7 tok/s`) → mid-stream `16,384 → 32,768` growth (`18.53 GB`, `19.31 tok/s`), **exact passkey `"749281"` recalled from >16.3K tokens back**, Save/Restore `max_logit_diff = 0.000000` |
| **Live `LOM.app` GUI @ `1,048,576` Context (`Q4` / `Q8`)** | **`21.61–21.64 tok/s`** (`0.11–0.13%` overhead, `18.1 GB` GPU, `Q4`) / **`12.50 tok/s`** (`0.07%` overhead, **`341.7 GB/s` = 95.9%**, `30.5 GB` GPU, `Q8`) |

---

## Agent Harnesses: Claude Code, OpenAI Codex & Hermes Agent × Any Local Model

`LOM.app` decouples **Model** and **Agent Harness** orthogonally in the toolbar — any local Metal model (`Qwen4-35B-A3B`, `Muse-Glimmer-1.5-30B`, `Muse-Glimmer-1.5-30B-CHiPS-Abliterated` Q4/Q8, etc.) can be freely paired with any harness against any local workspace folder:

| Harness | Upstream CLI | Protocol Served In-Process by LOM | Key Controls |
|---|---|---|---|
| **Direct Chat** | Built-in (`LomSessionRunner`) | Zero-copy native C++ / Metal | Multimodal Images & PDFs, Reasoning Effort, 4-slot Prefix Cache |
| **Claude Code** | [`claude`](https://github.com/anthropics/claude-code) | Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`) | Workspace folder, Permission Mode (`Accept Edits` / `Plan` / `Bypass`), multi-turn session resume |
| **OpenAI Codex** | [`codex`](https://github.com/openai/codex) | OpenAI Responses API (`/v1/responses`) + SSE streaming | Workspace folder, Sandbox Mode (`Workspace Write` / `Read Only` / `Full Access`), thread resume |
| **Hermes Agent** | [`hermes`](https://github.com/NousResearch/hermes-agent) | OpenAI Chat Completions (`/v1/chat/completions`, `/v1/models`) | Workspace folder, Toolset Preset (`Compact Coding` / `Standard CLI` / `Full Hermes`), session resume |

- **In-Process Loopback API Server (`LomLocalAPIServer.swift`)**: Starts lazily on `127.0.0.1` only when an agent harness runs, serving all three wire protocols directly from the already-pinned in-memory Metal GPU engine (no duplicate model loading, no external proxy), with a **3-slot API KV Prefix Cache** (Slot 0 System+Tools, Slot 1 Pre-Delta, Slot 2 Pre-Assistant) and automatic context compaction.
- **Bit-Exact Native Tool Templates & Parser (`LomTokenizer.mm`, `LomToolCallParser.swift`)**: Formats tools using each model's exact official protocol — verified **841/841 exact token parity** against Hugging Face `AutoTokenizer` for Muse-Glimmer ATEM (`<|start|>assistant to=ToolName<|message|>...<|eom|>`) and official `encoding_qwen4.py` XML (`<tool_call>...</tool_call>`) for Qwen4 — and streams live thinking plus collapsible **Tool Activity Cards** (`ToolActivityCardView`) into the native AppKit chat timeline.
- **Live End-to-End Verification inside `LOM.app`**:
  - **`Muse-Glimmer-1.5-30B-CHiPS-Abliterated (Q4 Ultra-Fast)` × Hermes Agent**: 2 live tools (`terminal` + `read_file`), **`20.14 tok/s`** (`300.4 GB/s`), `5,473 tok` KV prefix cache hit.
  - **`Muse-Glimmer-1.5-30B (Q8 Lossless)` × Claude Code**: 2 live `Bash` tool calls, **`12.22–12.35 tok/s`** (`334–338 GB/s`), `1,545–1,965 tok` KV prefix cache hit.
  - **`Muse-Glimmer-1.5-30B (Q8 Lossless)` × OpenAI Codex**: 2 live `Shell` tool calls, **`11.93 tok/s`** (`326.2 GB/s`), `6,275 tok` Slot-2 KV prefix cache hit.
  - **`Muse-Glimmer-1.5-30B / CHiPS-Abliterated (Q8 Lossless)` × Hermes Agent**: 2 live tools (`terminal` / `read_file`), **`11.67–12.18 tok/s`** (`319.0–333.1 GB/s`), `5,635–5,720 tok` KV prefix cache hit.

---

## Native Multimodal Vision: Images & PDFs (Metal ViT + PDFKit)

No Python runtime, no external OCR tools, and zero impact on text-only speed. For vision-capable backends (`qwen4` and `muse_glimmer`), `LOM.app` runs each model's native Vision Tower directly on Apple Silicon Metal:

- **`qwen4` Zero-Copy 27-Layer Metal ViT + 2×2 Spatial Merger (`engine/qwen4/qwen4_vision.mm`)**: Executes the full vision encoder (`MPSMatrixMultiplication` FP16 GEMMs + custom Metal LayerNorm, 2D Vision RoPE, tiled bidirectional SDPA, GELU, and bilinear `pos_embed`) inside a single Metal command buffer (`qwen4_vision.bin`, 894 MB, lazy-loaded on first image/PDF), paired with exact `mrope_section = [11, 11, 10]` 3D M-RoPE and multi-turn KV reuse (**111–119 tok/s** on follow-ups).
- **`muse_glimmer` Zero-Copy 50-Layer Metal ViT-G/14 + Adapter (`engine/muse_glimmer/muse_glimmer_vision.mm`)**: Executes the full 50-layer ViT-G/14 (`patch=14`, 32×32 window/full variable-length SDPA, `use_ij_pos_encoding=true` bilinear interpolation, 2D axial RoPE, FP32 residual stream, 2×2 `pixel_shuffle`, 2-layer GELU adapter, linear projection, and scaleless `perception_emb_norm`) in one command buffer (`muse_glimmer_vision.bin`, 3.85 GB, lazy-loaded on first image/PDF) with **0.99993–0.99998** FP32 parity and 0 ms image re-encoding on follow-up turns.
- **Native Apple `PDFKit` & `CoreGraphics` Pipeline (`AttachmentProcessor.swift`)**:
  - **Supported Formats**: PNG, JPEG, WebP, HEIC, TIFF, GIF, BMP, and PDF.
  - **Smart PDF Handling**: Rasterizes up to 8 PDF pages directly onto the active model's native ViT pixel grid (sharp vector text, charts, tables, and scanned documents with zero resize blur), and automatically appends selectable text extracted via `PDFPage.string` for overflow pages `9..N`.
  - **Three Ways to Attach**: Click the `+` button in the composer (or press `⌘O`), **Drag & Drop** files anywhere onto the chat window, or **Paste (`⌘V`)** screenshots, copied images, or Finder files directly into the composer.

---

## Architecture Highlights

### 1. Multi-Model Engine Core & Registry (`engine/common/`)
- **Zero-Overhead Unified C API (`lom_api.h`, `lom_registry.mm`)**: Each model family implements `LomBackendOps` once under `engine/<arch>/` and registers with the LOM registry. Architecture auto-detection reads `manifest.json` (`"arch"` or backend probing for legacy manifests), exposing capabilities (`LOM_CAP_VISION`, `LOM_CAP_REASONING_EFFORT`, `LOM_CAP_MTP`, `LOM_CAP_STATE_SNAPSHOT`, `LOM_CAP_BENCHMARK`) and per-token active memory traffic (`active_bytes_per_tok_gb`) for accurate live bandwidth telemetry.
- **Shared Apple Silicon Microbenchmarks (`bench_bw.mm`, `tune_kernels.mm`)**: Measure raw DRAM read bandwidth ceilings and tune Q4/FP16 Metal kernel variants across Apple Silicon GPUs.

### 2. Model-Specific Metal Backends (`engine/<arch>/`)
- **`engine/qwen4/` (Qwen4-35B-A3B)**:
  - **Zero-Loop Shiftless Q4_g64 GEMV (`dot64_q4_fm`, `gemv_q4_g64_fm64_nr4`)**: IEEE-754 bit-mask dequantization evaluates 64 weights/lane (1 group/lane) per iteration, reaching **378.9 GB/s** on `lm_head` and **344.8 GB/s** on `lin_qkvz`.
  - **In-TG Split-K=2 Out-Proj & Split-3SG MoE Down (`out_proj_sk2_nr2_fm64_hc_inject`, `moe_down_reduce_hc_m1`)**: Fuses threadgroup-internal parallel reduction and Hyper-Connection residual injection with zero atomics and zero scratch write-backs, cutting 40-layer MoE Down from `0.979 ms` to **`0.741 ms`**.
  - **Fused 1-TG/Head 16-Byte `uint4` DeltaNet (`dn_conv_step_fused_1tg_m1_pipe`, `dn_conv_step_fused_1tg_m2_snap`)**: Fuses Conv1D + SiLU + L2Norm + BF16 recurrent state update (`uint4` coalesced 8×BF16 transfers) + RMSNormGated into a single dispatch.
  - **UNPACK-ONCE M=2/M=3 & GPU-Filtered Lossless MTP (`dot32_q4_m2_uonce`, `gpu_mtp_filter_*`)**: Shares Q4 dequantization across 2–3 tokens with zero register spills (`M=2 lm_head` **348.9 GB/s**, `M=2 30x lin_qkvz` **301 GB/s**), shrinking inter-round CPU rejection sampling to **`0.001–0.003 ms`**.
  - **2-Deep Zero-Bubble GPU Pipeline & Early-Exit GPU Sampler (`gpu_sample_finalize`)**: Keeps stochastic decoding (`T=0.7`) at full greedy speed (**126–129.6 tok/s**, `cpu_fallbacks = 0`).
  - **100% On-GPU Q4 PLE Lookup (`ple_ngram_lookup_q4`) & `MTLResidencySet`**: Pre-pins all 32.54 GB of weights/states in the GPU IOMMU to eliminate first-token stalls and ARC retain/release overhead.
  - **Dynamic 1M Context & Exact QSA/RoPE (`qsa_indexer_score_long`, `qsa_indexer_select_long`, `qwen4_rope_sincos`)**: Per-layer on-demand KV growth (`16K`→`1M`), Q64 fixed-point RoPE (`2.81e-7` err at `pos=1,048,575`), deterministic 262,144-group Top-512 indexer with Bitonic Sort, 1,024-slot `idx_k_raw` ring buffer, and lazy dynamic MTP KV.
  - **GPU-Visible Atomic Cancellation**: Pressing Stop or `Esc` safely aborts in-flight GPU work immediately while preserving 100% KV / DeltaNet state integrity.
- **`engine/muse_glimmer/` (Muse-Glimmer-1.5-30B & CHiPS-Abliterated)**:
  - **Hardware-Limit `Q4_g64_span` (17.6 GB) & Lossless `Q8_sym_g64` (30.0 GB) GEMV / HMMA**: Auto-dispatches per tensor from `manifest.json` with zero overhead. `Q4_g64_span` stores raw FP16 `span` & `bias` (`1/15` pre-folded into shift-free IEEE-754 `kS` to eliminate FP16 subnormal rounding), reaching **349.0 GB/s aggregate GEMV (98.0% DRAM ceiling)** and **22.30–22.43 tok/s** (`mlp_gu+SwiGLU` **360.7 GB/s**, `lm_head` **365.4 GB/s**); `Q8_sym_g64` stores raw FP16 `amax` scales (`1/127` folded in FP32 epilogue), reaching **358.8 GB/s aggregate GEMV** and **12.50–12.53 tok/s**.
  - **Exact Muse-Glimmer-1.5 Architecture & Fast Non-GEMV Kernels**: 52 layers (3:1 hybrid `sliding_attention` W=2048 NEOX RoPE `θ=500000` with Q64 fixed-point precision + `full_attention` NoPE), scaleless embed RMSNorm, 1024-thread (32-SG) fused `mg_post_norm_res_prenorm` (`0.607 ms` for 104 calls/tok — 4.5× faster), 32-TG short-context `mg_gqa_decode_short` (`0.455 ms` for 52 layers at `kv_len <= 96` — 2.6× faster), weightless QK-Norm (`Q *= 3.87`), per-element sigmoid output gate, fused SwiGLU, and `20 * tanh(x * 0.196116 / 20)` softcap.
  - **Direct HF Safetensors & GGUF Conversion (`convert_weights.py`)**: Reads BF16 safetensors or GGUF (`BF16`/`F16`/`F32`/`Q8_0`) directly, automatically unpermuting GGUF interleaved-RoPE Q/K weights to HF NEOX (`0.00e+00` diff), preserving GGUF pre-centered `(1+w)` norms, emitting `--quant q4|q8|q4_q8head`, and symlinking compatible tokenizer & 50L vision binaries.
  - **GQA-16 Shared-KV Split-KV Decode Attention & Dynamic 1M Global KV (`mg_gqa_decode_splitkv`)**: Loads each FP16 K/V tile once into threadgroup memory for all 16 query heads (16× less KV DRAM traffic), scales up to `128` splits on long global layers with per-layer on-demand `16K`→`1M` GPU blit KV growth, and keeps a 4,096-slot SWA ring buffer (`& 4095`) for lossless rollback headroom.
  - **2-Deep Pipelined Decode, Exact On-GPU Top-K/P (`T=1.0, top_p=0.95, top_k=64`), & Lossless PLD Speculative Decode**: Achieves **22.30 tok/s (Q4, 93.4%)** / **12.50 tok/s (Q8, 95.9%)** with `cpu_fallbacks = 0` plus n-gram Prompt Lookup Decoding that follows the target's argmax, verified in few-row passes (`mg_fewrow_*`).

### 3. 100% Native C++ Multi-Model Tokenizer, Session Runner & Local Agent API (`app/Sources/Core/`)
- **Unified Native C++ Tokenizer (`LomTokenizer.h/.mm`)**: Architecture-dispatched native tokenizer supporting both **Qwen4** (`tiktoken.model` + `encoding_qwen4.py`, ~45 ms load, including XML tool calling) and **Muse-Glimmer-1.5** (custom streaming JSON parser for 28 MB `tokenizer.json`, 202,048 vocab + 439,802 explicit BPE merges, exact `chat_template.jinja` + ATEM tool-calling parity in ~168 ms) with a stateful streaming UTF-8 decoder (`LomUTF8Stream`) that never corrupts split CJK/emoji sequences.
- **Model-Agnostic Dedicated P-Core Worker + Lock-Free SPSC Ring (`LomSessionRunner.h/.mm`)**: Runs inference via `lom_api.h` on a `QOS_CLASS_USER_INTERACTIVE` pthread with `.latencyCritical` activity assertions, handling both `<think>...</think>` (Qwen4) and `to=self`/`to=user`/tool-call framing (Muse-Glimmer-1.5) with zero control-token leaks. Per-token callbacks do a ~5 ns atomic write into a 16K ring buffer with zero locks, allocations, or ObjC calls.
- **In-Process Agent Harness Bridge (`LomLocalAPIServer.swift`, `LomToolCallParser.swift`, `AgentHarnessRunner.swift`)**: Exposes Anthropic Messages, OpenAI Responses, and OpenAI Chat Completions on loopback `127.0.0.1` backed by `LomSessionRunner` with 3-slot API KV prefix caching, launching and streaming `claude`, `codex`, and `hermes` CLI processes seamlessly inside the native timeline.
- **Automatic Multi-Turn Prefix & Vision Embedding Caching**: Tracks exact raw token histories, image cache keys, and 4 engine state snapshots (including Slot-0 system-prompt caching) to completely skip redundant prefill and vision encoding on follow-ups and regeneration.

### 4. Zero-Overhead Native AppKit UI (`app/Sources/UI/`)
- **AppKit + 30 Hz Coalesced Rendering (`LOM.app`)**: Drains the SPSC ring at 30 Hz (configurable to 15 Hz / 60 Hz) and appends `O(|delta|)` text into `NSTextStorage`. Timers stop completely when idle (**0.0% idle CPU**).
- **Multi-Model × Harness Toolbar**: Reads `manifest.json` (`model_name`, `quant_scheme`, `arch`) to auto-discover all converted LOM models under `~/Models/` (`Muse-Glimmer-1.5-30B CHiPS-Abliterated (Q4)` / `(Q8)`, `Muse-Glimmer-1.5-30B (Q8 Lossless)`, `Qwen4-35B-A3B`, etc.), pairs any model with `Direct Chat` / `Claude Code` / `Codex` / `Hermes Agent`, dynamically adapts toolbar controls (`Off/Low/High/XHigh` vs `Low/Med/High/XHigh` reasoning effort, 4K–1M dynamic context, workspace selector, recommended per-architecture sampling defaults), and switches models seamlessly.
- **Rich Multimodal & Agent UX, Full IME Support & Live Hardware Telemetry**: Drag-and-drop / clipboard paste for images & PDFs, collapsible Thinking blocks & Tool Activity cards, `hasMarkedText()` CJK IME guard, syntax-highlighted code cards with copy buttons, live Wall/GPU tok/s & DRAM bandwidth telemetry, and a one-click 100-token hardware benchmark.

---

## Repository Layout

```text
lom/
├── Makefile                            # One-command build (engines + LOM.app), tests, and run
├── README.md                           # English README (this file)
├── README.ja.md                        # Japanese README
├── engine/
│   ├── Makefile                        # Builds engine/liblom.dylib, model dylibs, & microbenchmarks
│   ├── common/                         # Shared multi-model C API, registry & Metal microbenchmarks
│   │   ├── lom_api.h                   # Unified C API & LomBackendOps vtable
│   │   ├── lom_registry.mm             # Backend registry & manifest.json arch auto-detection
│   │   ├── bench_bw.mm                 # Apple Silicon raw DRAM & Q4 GEMV microbenchmark
│   │   └── tune_kernels.mm             # Metal Q4 GEMV kernel tuner
│   ├── qwen4/                          # Qwen4-35B-A3B optimized Metal backend
│   │   ├── Makefile                    # Standalone libqwen4_metal.dylib build
│   │   ├── README.md                   # Qwen4 engine technical notes
│   │   ├── qwen4_api.h                 # Direct Qwen4 C API + lom_qwen4_backend()
│   │   ├── qwen4_engine.mm             # Metal pipeline, MTLResidencySet, 3D M-RoPE & LOM adapter
│   │   ├── qwen4_vision.h/.mm          # Native 27-layer Metal ViT + 2×2 Spatial Merger
│   │   ├── qwen4_kernels.metal         # Q4_g64 GEMV / DeltaNet / QSA / M-RoPE / Vision kernels
│   │   ├── convert_weights.py          # BF16 safetensors → zero-copy qwen4_core.bin + manifest.json
│   │   ├── convert_vision.py           # BF16 safetensors → zero-copy qwen4_vision.bin
│   │   └── ...                         # Repacking, verification & profiling scripts
│   └── muse_glimmer/                   # Muse-Glimmer-1.5-30B & CHiPS-Abliterated Q4/Q8 Metal backend
│       ├── Makefile                    # Standalone libmuse_glimmer_metal.dylib build
│       ├── README.md                   # Muse-Glimmer engine technical notes & benchmarks
│       ├── muse_glimmer_api.h          # Direct Muse-Glimmer C API + lom_muse_glimmer_backend()
│       ├── muse_glimmer_engine.mm      # Metal pipeline, Q4/Q8 auto-dispatch, MTLResidencySet, PLD & LOM adapter
│       ├── muse_glimmer_vision.h/.mm   # Native 50-layer Metal ViT-G/14 + Adapter + Projection
│       ├── muse_glimmer_kernels.metal  # Q4_g64_span & Q8_sym_g64 GEMV/HMMA, GQA-16 Split-KV, Sampler & ViT kernels
│       ├── convert_weights.py          # HF safetensors / GGUF → zero-copy Q4 (17.6 GB) or Q8 (30.0 GB) Metal weights
│       ├── convert_vision.py           # BF16 safetensors → zero-copy 3.85 GB FP16 muse_glimmer_vision.bin
│       ├── verify_and_bench.py         # Full 52L BF16 (HF/GGUF) + 50L Vision parity, breakdown & PLD benchmark
│       ├── bench_q4.mm                 # DRAM-streaming Q4_g64_span GEMV / HMMA kernel microbenchmark suite
│       └── bench_q8.mm                 # Q8_sym_g64 GEMV / HMMA kernel microbenchmark suite
├── app/                                # LOM.app — Native macOS AppKit Multi-Model Chat & Agent App
│   ├── Resources/                      # Info.plist, LOM AppIcon.icns generator
│   ├── Sources/
│   │   ├── Core/                       # LomBridge.h, LomTokenizer (C++), LomSessionRunner (P-core + SPSC),
│   │   │                               # LomLocalAPIServer (Anthropic/Responses/Chat), LomToolCallParser, AgentHarnessRunner
│   │   ├── Models/                     # AttachmentProcessor (PDFKit/CG), ModelDiscovery, harness/app settings
│   │   ├── Rendering/                  # Markdown + syntax highlighting
│   │   └── UI/                         # Pure AppKit UI (SplitView, Model×Harness Toolbar, DropView, Tool Cards)
│   └── Tests/
│       ├── test_lom_registry.mm        # Multi-model registry, 1M metadata, arch detection & vision grid unit test
│       ├── test_tokenizer_parity.mm    # Exact tokenizer & chat template parity test
│       ├── test_tool_templates.mm      # Bit-exact Muse-Glimmer ATEM (841/841) & Qwen4 XML tool template test
│       ├── test_engine_accuracy.mm     # Bit-exact, multi-turn, cancel & GPU sampler accuracy test
│       ├── test_long_context.mm        # 1M GPU kernel (Q64 RoPE + 262K QSA Top-512) & live dynamic KV growth test
│       └── bench_zero_overhead.mm      # Sync vs Pipelined vs LomSessionRunner benchmark
└── training/
    └── qwen4/                          # Qwen4-35B-A3B 40-layer MLX QLoRA + BF16 Model Soup suite
        ├── fast_gdn_autograd.py        # 3.8x faster 8-SG Metal GatedDeltaNet VJP kernel
        ├── train_qwen4_qlora.py        # 40-layer MLX QLoRA trainer with exact_sft_loss
        ├── merge_lora_to_metal.py      # Zero-overhead BF16 Model Soup → single-pass Q4_g64 patcher
        ├── check_pfgen.py              # Official pfgen-bench evaluation runner
        ├── run_jfbench_metal.py        # Official pfnet/jfbench-verified evaluation runner
        ├── reproduce_v4_soup.sh        # One-command reproduction script
        └── data_generation/            # Zero-leakage SFT dataset generation scripts
```

---

## Adding a New Model Backend to LOM

1. Create `engine/<arch>/` containing your optimized Metal shaders (`<arch>_kernels.metal`), Objective-C++ runtime, weight converter (emitting `manifest.json` with `"arch": "<arch>"`), and a `const LomBackendOps* lom_<arch>_backend(void)` entry point.
2. Register `lom_<arch>_backend()` inside `engine/common/lom_registry.mm`.
3. Add the tokenizer & chat template adapter for `<arch>` in `app/Sources/Core/LomTokenizer.mm` (and tokenizer discovery rules in `app/Sources/Models/ChatModels.swift`).
4. Add your backend object files and `.metal` shader to `ENGINE_OBJ_FILES` / `SHADER_FILES` in the root `Makefile` and `engine/Makefile`. `LOM.app` will automatically bundle the shader, discover converted models, and adapt the UI to your backend's capabilities.

---

## Zero-Overhead 40-Layer QLoRA Tuning (`training/qwen4/`)

[`training/qwen4/`](training/qwen4/README.md) contains the full reproducible training, BF16 Model Soup merging, and evaluation pipeline for Qwen4-35B-A3B that boosts Japanese instruction-following and 100-char QA quality with **0% inference overhead** (identical `Q4_g64` kernel layout and decode speed):

- **Published Model Weights**: [`mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen`](https://huggingface.co/mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen) (`v4`)
- **Published SFT Dataset**: [`mitmul/Qwen4-35B-A3B-JFBench-SFT`](https://huggingface.co/datasets/mitmul/Qwen4-35B-A3B-JFBench-SFT) (verified zero-leakage)

| Model | JFBench-Verified `n=1` (200 items, Judge: `gemma-4-31b-it`) | Rule-135 | LLM-65 | `pfgen-bench` (10-trial) | Decode Speed (`wall / gpu tok/s`) |
|---|---:|---:|---:|---:|---:|
| Base Q4 (`Qwen4-35B-A3B-metal`) | `118/200` (59.00%) | `65/135` (48.15%) | `53/65` (81.54%) | `0.5334` (1t) | `111.0 / 112.8` (`fb=0`) |
| `v4-r1` (`r=16, s=32, 1600 iters`) | `137/200` (68.50%) | `81/135` (60.00%) | `56/65` (86.15%) | `0.9979` (2t) | `112.7 / 114.7` (`fb=0`) |
| `v4-r4-1800` (`r=32, s=16, 1800 iters`) | `135/200` (67.50%) | `78/135` (57.78%) | `57/65` (87.69%) | `1.0160` (2t) | `108.0 / 109.8` (`fb=0`) |
| **Final `v4-soup` (`0.70*r1 + 0.60*r4`, `lm_head×1.20`)** | **`140/200` (70.00%)** | **`83/135` (61.48%)** | **`57/65` (87.69%)** | **`1.0282 ± 0.0140`** (500/500) | **Core `112.1 / 114.3`** (`fb=0`) |

See [`training/qwen4/README.md`](training/qwen4/README.md) for full reproduction details.

---

## Building & Running

### Requirements
- Apple Silicon Mac (unified memory sized to target model: **24–32 GB+** for `Q4_g64` 30B (~18.1 GB GPU at 1M dynamic KV), **48–64 GB** recommended for `Q8` 30B or `Qwen4-35B`)
- macOS 15+, Xcode Command Line Tools
- Converted LOM model weights under `~/Models/` (e.g. `~/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4/`, `~/Models/Muse-Glimmer-1.5-30B-Metal-Q8/`, `~/Models/Qwen4-35B-A3B-metal/`) and tokenizer files. All converted LOM models under `~/Models/` are auto-discovered and switchable from the toolbar.
- Optional Agent Harness CLIs (only required when using that harness mode): `claude` (Claude Code), `codex` (OpenAI Codex), and/or `hermes` (Nous Research Hermes Agent).

```bash
# Option A (Recommended): Download ready-to-run Muse-Glimmer-1.5-30B Metal weights directly from Hugging Face
hf download mitmul/Muse-Glimmer-1.5-30B-Metal-Q8 \
  --local-dir ~/Models/Muse-Glimmer-1.5-30B-Metal-Q8

# Option B: Convert from original HF BF16 safetensors or GGUF locally
# Qwen4-35B-A3B BF16 vision weights -> zero-copy 894 MB Metal binary
python3 engine/qwen4/convert_vision.py \
  --src-dir /path/to/Qwen--Qwen4-35B-A3B \
  --out-path /path/to/Qwen4-35B-A3B-metal/qwen4_vision.bin

# Muse-Glimmer-1.5-30B BF16 safetensors -> lossless 30.0 GB Q8 (or --quant q4 for 17.6 GB) + 3.85 GB 50L Vision binaries
python3 engine/muse_glimmer/convert_weights.py \
  --src-dir /path/to/meta-models--Muse-Glimmer-1.5-30B \
  --out-dir ~/Models/Muse-Glimmer-1.5-30B-metal
python3 engine/muse_glimmer/convert_vision.py \
  --src-dir /path/to/meta-models--Muse-Glimmer-1.5-30B \
  --out-path ~/Models/Muse-Glimmer-1.5-30B-metal/muse_glimmer_vision.bin

# Muse-Glimmer-1.5-30B-CHiPS-Abliterated GGUF -> Ultra-Fast 17.6 GB Q4 (use --quant q8 for 30.0 GB Lossless)
hf download Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF \
  Muse-Glimmer-1.5-30B-CHiPS-Abliterated-BF16.gguf \
  --local-dir ~/Models/Kujirachan--Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF
python3 engine/muse_glimmer/convert_weights.py \
  --src-dir ~/Models/Kujirachan--Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF \
  --out-dir ~/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4 \
  --quant q4 --model-name Muse-Glimmer-1.5-30B-CHiPS-Abliterated \
  --tokenizer-dir /path/to/meta-models--Muse-Glimmer-1.5-30B \
  --vision-bin ~/Models/Muse-Glimmer-1.5-30B-metal/muse_glimmer_vision.bin

# Optional: draft model for speculative decoding (about 3x at Q8)
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir ~/Models/meta-models--Muse-Glimmer-1.5-30B-assistant
python3 engine/muse_glimmer/convert_dflash.py \
  --src ~/Models/meta-models--Muse-Glimmer-1.5-30B-assistant \
  --dst ~/Models/Muse-Glimmer-1.5-30B-assistant-metal
# Optional: faster drafting (about 10 minutes). Needs mlx, transformers, the built engine and the original target
# checkpoint (tokenizer and the safetensors shard with lm_head.weight; a converted model folder does not work)
python3 engine/muse_glimmer/calibrate_head.py \
  --metal-dir ~/Models/Muse-Glimmer-1.5-30B-metal \
  --drafter ~/Models/Muse-Glimmer-1.5-30B-assistant-metal \
  --tok-dir /path/to/meta-models--Muse-Glimmer-1.5-30B
```

### Build & Launch

```bash
# Build unified engine (engine/liblom.dylib + model dylibs) and native app (build/LOM.app)
make all

# Launch the app (or double-click build/LOM.app in Finder)
make run
```

### Tests & Benchmarks

```bash
# Build all verification tests and benchmarks
make tests

# 1. Multi-model backend registry, 1M metadata, manifest auto-detection & vision grid test (no weights required)
./build/test_lom_registry

# 2. Native C++ tokenizer, chat template & bit-exact tool-calling template parity (Qwen4 & Muse-Glimmer-1.5)
./build/test_tokenizer_parity
./build/test_tool_templates

# 3. 1M (1,048,576) GPU kernel test (Q64 RoPE + 262,144-group QSA Top-512) & live dynamic KV growth test
./build/test_long_context
./build/test_long_context --muse ~/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4
./build/test_long_context --muse ~/Models/Muse-Glimmer-1.5-30B-Metal-Q8
./build/test_long_context --qwen4 ~/Models/Qwen4-35B-A3B-metal

# 4. Engine numerical parity, multi-turn snapshots, cancellation & GPU sampling
./build/test_engine_accuracy
python3 engine/muse_glimmer/verify_and_bench.py
python3 engine/muse_glimmer/verify_and_bench.py \
  --metal-dir ~/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4 \
  --ref-src ~/Models/Kujirachan--Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF

# 5. Head-to-head Sync vs Pipelined GPU vs LomSessionRunner benchmark
./build/bench_zero_overhead

# 6. Live GUI end-to-end self-test (any model × Direct Chat / Claude Code / Codex / Hermes Agent, text / image / PDF)
./build/LOM.app/Contents/MacOS/LOM --self-test-ui --harness direct --effort off
./build/LOM.app/Contents/MacOS/LOM --self-test-ui --harness direct --model ~/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4 --effort low --screenshot /tmp/ui_mg_q4.png
./build/LOM.app/Contents/MacOS/LOM --self-test-ui --model ~/Models/Muse-Glimmer-1.5-30B-Metal-Q8 --harness claude --workspace . --self-test-prompt "List files in this directory"
```

---

## Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Return` | Send message (commits IME composition safely while composing) |
| `Shift + Return` | Insert newline |
| `⌘O` | Attach image or PDF file(s) |
| `⌘V` | Paste text, screenshots, copied images, or Finder image/PDF files |
| `Esc` / `⌘.` | Immediately stop generation |
| `⌘N` | New chat |
| `⌘K` | Clear current conversation |
| `⌘T` | Toggle hardware telemetry popover |
| `⌘B` | Run built-in 100-token hardware benchmark |
| `⌘,` | Open inference & sampling settings |
| `⌘\` | Toggle sidebar |

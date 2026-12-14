# Qwen4 Metal — Zero-Overhead Native macOS Chat App & Custom Metal Engine

**English** | [日本語](README.ja.md)

A **custom Metal inference engine for Qwen4-35B-A3B** engineered from scratch for Apple Silicon—complete with a **native 27-layer Metal Vision Encoder & 3D Interleaved M-RoPE**—paired with a **100% native macOS AppKit chat app (`Qwen4Metal.app`)** that eliminates all Python, IPC, HTTP, WebView, and SwiftUI diffing overhead. Process text, images, and PDFs entirely locally at hardware DRAM bandwidth limits.

---

## Hardware-Limit Performance (Apple M1 Max 64 GB)

Model: `Qwen4-35B-A3B-metal` (`qwen4_core.bin` 20.97 GB + `qwen4_ple_q4.bin` 10.56 GB, GPU allocated 32.54 GB / 64.42 GB, Context 16,384; optional `qwen4_vision.bin` 894 MB lazy-loaded on first image/PDF)  
M1 Max raw DRAM read bandwidth ceiling: **356–362 GB/s** (theoretical bus 409.6 GB/s / 2.031 GB active traffic per decoded token / 2.2–3.3 µs Metal barrier drain)

### End-to-End Decode Throughput (Pure M=1 & Lossless MTP-1)

| Configuration | Wall (tok/s) | GPU (tok/s) | Host+UI Overhead | Effective BW / Notes |
|---|---:|---:|---:|---|
| 1. Original Engine (Sequential CB, CPU Sample, Unoptimized) | 87.27 | — | — | 177.2 GB/s (baseline) |
| 2. Previous 2-Deep Pipeline (Pre-optimization) | 105.80 | 106.34 | 0.51% | 214.9 GB/s |
| 3. **New Pure M=1 Pipeline (Greedy, 128-tok peak)** | **126.44** | **129.09** | **0.56%** | **256.8 GB/s (72.1% of 356 GB/s ceiling)** |
| 4. **New Pure M=1 Pipeline (Top-K/P `T=0.7`, 128-tok peak)** | **125.01** | **129.62** | **0.53%** | **253.9 GB/s (`cpu_fallbacks = 0`)** |
| 5. **New Pure M=1 Live Chat (Japanese Tech, `T=0.7`, 200 tok)** | **126.00** | **127.20** | **0.95%** | **+44.4% faster than baseline** |
| 6. **New Lossless MTP-1 (Japanese Tech, `T=0.7`, acc 64.5%)** | **121.13** | **128.56** | — | Exact distribution (strict rejection sampling) |
| 7. **New Lossless MTP-1 (C++17 Code Gen, `T=0.7`, acc 92.3%)** | **139.32** | **148.18** | — | **Breaks the M=1 DRAM wall (+59.6% vs baseline)** |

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

## Native Multimodal Vision: Images & PDFs (Metal ViT + PDFKit)

No Python runtime, no external OCR tools, and zero impact on text-only speed. The app runs `Qwen4-35B-A3B`'s own 27-layer Vision Tower (`model.visual.*`) natively on Apple Silicon Metal:

- **Zero-Copy 27-Layer Metal ViT + 2×2 Spatial Merger (`engine/qwen4_vision.mm`)**: Executes the full vision encoder (`MPSMatrixMultiplication` FP16 GEMMs + custom Metal LayerNorm, 2D Vision RoPE, tiled Flash-style bidirectional SDPA, GELU, and bilinear `pos_embed` interpolation) inside a single Metal command buffer. Vision weights (`qwen4_vision.bin`, 894 MB) are **lazy-loaded only on the first image/PDF**, preserving 0 ms startup and 0% decode overhead for text-only chats.
- **Exact 3D Interleaved M-RoPE & Multi-Turn KV Reuse**: Implements Qwen4's exact `mrope_section = [11, 11, 10]` 3D positional encoding and scalar `mrope_delta` offset for subsequent decode steps, paired with worker-side image embedding caching and image-key-aware prefix matching. Follow-up turns over attached images or PDFs achieve **0 ms vision re-encoding**, **100% KV cache hit**, and **111–119 tok/s** decode speed.
- **Native Apple `PDFKit` & `CoreGraphics` Pipeline (`AttachmentProcessor.swift`)**:
  - **Supported Formats**: PNG, JPEG, WebP, HEIC, TIFF, GIF, BMP, and PDF.
  - **Smart PDF Handling**: Rasterizes up to 8 PDF pages directly onto the exact native ViT pixel grid (sharp vector text, charts, tables, and scanned documents with zero resize blur), and automatically appends selectable text extracted via `PDFPage.string` for overflow pages `9..N`.
  - **Three Ways to Attach**: Click the `+` button in the composer (or press `⌘O`), **Drag & Drop** files anywhere onto the chat window, or **Paste (`⌘V`)** screenshots, copied images, or Finder files directly into the composer.

---

## Architecture Highlights

### 1. Custom Metal Inference Engine (`engine/`)
- **Zero-Loop Shiftless Q4_g64 GEMV (`dot64_q4_fm`, `gemv_q4_g64_fm64_nr4`)**: IEEE-754 bit-mask dequantization evaluates 64 weights/lane (1 group/lane) per iteration, reaching **378.9 GB/s** on `lm_head` and **344.8 GB/s** on `lin_qkvz`.
- **In-TG Split-K=2 Out-Proj & Split-3SG MoE Down (`out_proj_sk2_nr2_fm64_hc_inject`, `moe_down_reduce_hc_m1`)**: Fuses threadgroup-internal parallel reduction and Hyper-Connection residual injection with zero atomics and zero scratch write-backs, cutting 40-layer MoE Down from `0.979 ms` to **`0.741 ms`**.
- **Fused 1-TG/Head 16-Byte `uint4` DeltaNet (`dn_conv_step_fused_1tg_m1_pipe`, `dn_conv_step_fused_1tg_m2_snap`)**: Fuses Conv1D + SiLU + L2Norm + BF16 recurrent state update (`uint4` coalesced 8×BF16 transfers) + RMSNormGated into a single dispatch, eliminating 30 barriers in M=1 and 60 barriers + 50% snapshot bandwidth in M=2.
- **UNPACK-ONCE M=2/M=3 & GPU-Filtered Lossless MTP (`dot32_q4_m2_uonce`, `gpu_mtp_filter_*`)**: Shares Q4 dequantization across 2–3 tokens with zero register spills (`M=2 lm_head` **348.9 GB/s**, `M=2 30x lin_qkvz` **301 GB/s**). GPU-side argmax/candidate filtering shrinks inter-round CPU rejection sampling to **`0.001–0.003 ms`**.
- **2-Deep Zero-Bubble GPU Pipeline & Early-Exit GPU Sampler (`gpu_sample_finalize`)**: Per-TG compaction and parallel early-exit Top-K/Top-P sampling keep stochastic decoding (`T=0.7`) at full greedy speed (**126–129.6 tok/s**, `cpu_fallbacks = 0`).
- **100% On-GPU Q4 PLE Lookup (`ple_ngram_lookup_q4`) & `MTLResidencySet`**: Pre-pins the 10.56 GB `qwen4_ple_q4.bin` table and all 32.54 GB of weights/states in the GPU IOMMU to eliminate first-token stalls and ARC retain/release overhead.
- **GPU-Visible Atomic Cancellation**: Pressing Stop or `Esc` safely aborts in-flight GPU work immediately while preserving 100% KV / DeltaNet state integrity.

### 2. 100% Native C++ Tokenizer & Inference Runner (`app/Sources/Core/`)
- **Pure C++ Tiktoken BPE & Official Qwen4 Multimodal Chat Encoder (`Qwen4Tokenizer.mm`)**: Loads `tiktoken.model` (248,044 base tokens) and `tokenizer_config.json` (276 special tokens) in ~45 ms with zero Python dependencies, including exact `<|vision_start|>` / `<|image_pad|>` / `<|vision_end|>` emission and a stateful streaming UTF-8 decoder that never corrupts split CJK/emoji sequences.
- **Dedicated P-Core Worker + Lock-Free SPSC Ring Buffer (`Qwen4SessionRunner.mm`)**: Runs inference on a `QOS_CLASS_USER_INTERACTIVE` pthread with `.latencyCritical` activity assertions to prevent App Nap or E-core demotion. Per-token callbacks do a ~5 ns atomic write into a 16K ring buffer with zero locks, allocations, or ObjC calls.
- **Automatic Multi-Turn Prefix & Vision Embedding Caching**: Tracks exact raw token histories, image cache keys, and 4 engine state snapshots to completely skip redundant prefill and vision encoding on follow-ups and regeneration.

### 3. Zero-Overhead Native AppKit UI (`app/Sources/UI/`)
- **AppKit + 30 Hz Coalesced Rendering**: Avoids per-token SwiftUI layout diffing by draining the SPSC ring at 30 Hz (configurable to 15 Hz / 60 Hz) and appending `O(|delta|)` text into `NSTextStorage`. Timers stop completely when idle (**0.0% idle CPU**).
- **Rich Multimodal UX**: Composer attachment strip with live thumbnails & page counts, full-window drag-and-drop overlay, clipboard image/file paste, and clickable image/PDF cards in sent messages.
- **Full IME Support & Rich Markdown**: Guards `Return` with `hasMarkedText()` for Japanese/CJK IMEs; renders syntax-highlighted code blocks with copy buttons and collapsible Thinking blocks upon completion.
- **Live Hardware Telemetry & Built-In Benchmark**: Inspect live Wall/GPU tok/s, host overhead %, effective memory bandwidth, and KV usage from the toolbar pill, or run a built-in 100-token hardware benchmark in one click.

---

## Repository Layout

```text
qwen4-metal/
├── Makefile                        # One-command build, test, and run
├── README.md                       # English README (this file)
├── README.ja.md                    # Japanese README
├── engine/                         # Custom Metal LLM + 27-layer Vision Engine
│   ├── qwen4_api.h                 # C API (text + multimodal vision extensions)
│   ├── qwen4_engine.mm             # Metal pipeline, MTLResidencySet, 3D M-RoPE
│   ├── qwen4_vision.h/.mm          # Native 27-layer Metal ViT + 2×2 Spatial Merger
│   ├── qwen4_kernels.metal         # Q4_g64 GEMV / DeltaNet / QSA / M-RoPE / Vision kernels
│   ├── convert_vision.py           # BF16 safetensors → zero-copy qwen4_vision.bin converter
│   ├── Makefile                    # Standalone libqwen4_metal.dylib build
│   └── ...                         # Weight conversion & verification scripts
├── app/
│   ├── Resources/                  # Info.plist, AppIcon.icns generator
│   ├── Sources/
│   │   ├── Core/                   # Qwen4Tokenizer (C++), Qwen4SessionRunner (P-core + SPSC)
│   │   ├── Models/                 # AttachmentProcessor (PDFKit/CG), model discovery, persistence
│   │   ├── Rendering/              # Markdown + syntax highlighting
│   │   └── UI/                     # Pure AppKit UI (SplitView, Toolbar, DropView, Cards)
│   └── Tests/
│       ├── test_tokenizer_parity.mm # Exact tiktoken & chat template parity test
│       ├── test_engine_accuracy.mm  # Bit-exact, multi-turn, cancel & GPU sampler accuracy test
│       └── bench_zero_overhead.mm   # Baseline vs Pipelined vs SessionRunner benchmark
└── training/                       # Reproducible 40-layer MLX QLoRA + BF16 Model Soup suite
    ├── fast_gdn_autograd.py        # 3.8x faster 8-SG Metal GatedDeltaNet VJP kernel
    ├── train_qwen4_qlora.py        # 40-layer MLX QLoRA trainer with exact_sft_loss
    ├── merge_lora_to_metal.py      # Zero-overhead BF16 Model Soup → single-pass Q4_g64 patcher
    ├── check_pfgen.py              # Official pfgen-bench evaluation runner
    ├── run_jfbench_metal.py        # Official pfnet/jfbench-verified evaluation runner
    ├── reproduce_v4_soup.sh        # One-command reproduction script
    └── data_generation/            # Zero-leakage SFT dataset generation scripts
```

---

## Zero-Overhead 40-Layer QLoRA Tuning (JFBench & `pfgen-bench`)

[`training/`](training/README.md) contains the full reproducible training, BF16 Model Soup merging, and evaluation pipeline that boosts Japanese instruction-following and 100-char QA quality with **0% inference overhead** (identical `Q4_g64` kernel layout and decode speed):

- **Published Model Weights**: [`mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen`](https://huggingface.co/mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen) (`v4`)
- **Published SFT Dataset**: [`mitmul/Qwen4-35B-A3B-JFBench-SFT`](https://huggingface.co/datasets/mitmul/Qwen4-35B-A3B-JFBench-SFT) (verified zero-leakage)

| Model | JFBench-Verified `n=1` (200 items, Judge: `gemma-4-31b-it`) | Rule-135 | LLM-65 | `pfgen-bench` (10-trial) | Decode Speed (`wall / gpu tok/s`) |
|---|---:|---:|---:|---:|---:|
| Base Q4 (`Qwen4-35B-A3B-metal`) | `118/200` (59.00%) | `65/135` (48.15%) | `53/65` (81.54%) | `0.5334` (1t) | `111.0 / 112.8` (`fb=0`) |
| `v4-r1` (`r=16, s=32, 1600 iters`) | `137/200` (68.50%) | `81/135` (60.00%) | `56/65` (86.15%) | `0.9979` (2t) | `112.7 / 114.7` (`fb=0`) |
| `v4-r4-1800` (`r=32, s=16, 1800 iters`) | `135/200` (67.50%) | `78/135` (57.78%) | `57/65` (87.69%) | `1.0160` (2t) | `108.0 / 109.8` (`fb=0`) |
| **Final `v4-soup` (`0.70*r1 + 0.60*r4`, `lm_head×1.20`)** | **`140/200` (70.00%)** | **`83/135` (61.48%)** | **`57/65` (87.69%)** | **`1.0282 ± 0.0140`** (500/500) | **Core `112.1 / 114.3`** (`fb=0`) |

See [`training/README.md`](training/README.md) for full reproduction details.

---

## Building & Running

### Requirements
- Apple Silicon Mac (48 GB+ unified memory recommended; 64 GB ideal)
- macOS 15+, Xcode Command Line Tools
- Converted Qwen4 Metal weights (e.g. `/Users/shunta/Models/Qwen4-35B-A3B-metal/`) and tokenizer files (`tiktoken.model`, `tokenizer_config.json`). Additional converted models (such as `Qwen4-35B-A3B-metal-tuned-v4`) are auto-discovered and switchable from the toolbar.
- For native Image & PDF vision support, convert the vision tower once (~0.6 s) and place `qwen4_vision.bin` inside your model directory (or shared sibling `Qwen4-35B-A3B-metal/`):

```bash
# Convert Qwen4-35B-A3B BF16 vision weights -> zero-copy 894 MB Metal binary
python3 engine/convert_vision.py \
  --src-dir /path/to/Qwen--Qwen4-35B-A3B \
  --out-path /path/to/Qwen4-35B-A3B-metal/qwen4_vision.bin
```

### Build & Launch

```bash
# Build custom Metal dylib (engine/libqwen4_metal.dylib) and native app (build/Qwen4Metal.app)
make all

# Launch the app (or double-click build/Qwen4Metal.app in Finder)
make run
```

### Tests & Benchmarks

```bash
# Build all verification tests and benchmarks
make tests

# 1. Native C++ tokenizer & chat template parity
./build/test_tokenizer_parity

# 2. Engine numerical parity, multi-turn snapshots, cancellation & GPU sampling
./build/test_engine_accuracy

# 3. Head-to-head Baseline vs Pipelined GPU vs SessionRunner benchmark
./build/bench_zero_overhead

# 4. Live GUI end-to-end self-test (text, image, or PDF + Retina screenshot capture)
./build/Qwen4Metal.app/Contents/MacOS/Qwen4Metal --self-test-ui --effort off
./build/Qwen4Metal.app/Contents/MacOS/Qwen4Metal --self-test-ui --effort off --self-test-attach /path/to/sample.pdf --screenshot /tmp/ui_pdf.png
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

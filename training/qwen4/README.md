# LOM (`qwen4`) — Reproducible 40-Layer MLX QLoRA & Orthogonal Model Soup Pipeline

This directory (`training/qwen4/`) contains the complete, reproducible training, zero-overhead BF16→Q4 merging, and evaluation pipeline used to produce **[`mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen`](https://huggingface.co/mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen)** (v4) from `Qwen/Qwen4-35B-A3B` for LOM's `qwen4` Metal backend.

- **Trained Model (Hugging Face)**: [`mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen`](https://huggingface.co/mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen)
- **Verified Zero-Leakage SFT Dataset (Hugging Face)**: [`mitmul/Qwen4-35B-A3B-JFBench-SFT`](https://huggingface.co/datasets/mitmul/Qwen4-35B-A3B-JFBench-SFT)

---

## Verified Benchmark Summary (Apple M1 Max 64 GB)

| Model | JFBench-Verified `n=1` (200) | Rule-135 | LLM-65 (`gemma-4-31b-it`) | Core-161 | IFBench-39 | `pfgen-bench` | Decode (`wall / gpu tok/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Q4 (`Qwen4-35B-A3B-metal`) | `118/200` (59.00%) | `65/135` (48.15%) | `53/65` (81.54%) | `108/161` (67.08%) | `10/39` (25.64%) | `0.5334` (1t) | `111.0 / 112.8` (`fb=0`) |
| `v4-r1` (`r=16, s=32, 1600 iters`) | `137/200` (68.50%) | `81/135` (60.00%) | `56/65` (86.15%) | `125/161` (77.64%) | `12/39` (30.77%) | `0.9979` (2t, `α=1.15`) | `112.7 / 114.7` (`fb=0`) |
| `v4-r4-1800` (`r=32, s=16, 1800 iters`) | `135/200` (67.50%) | `78/135` (57.78%) | `57/65` (87.69%) | `122/161` (75.78%) | `13/39` (33.33%) | `1.0160` (2t, `α=1.25`) | `108.0 / 109.8` (`fb=0`) |
| **Final `v4-soup` (`0.70*r1 + 0.60*r4`, `α=1.20`)** | **`140/200` (70.00%)** | **`83/135` (61.48%)** | **`57/65` (87.69%)** | **`127/161` (78.88%)** | **`13/39` (33.33%)** | **`1.0282 ± 0.0140`** (10t, 500/500) | **Core `112.1 / 114.3`** / All `107.0 / 109.2` (`fb=0`) |

---

## Directory Layout

```text
training/qwen4/
├── README.md                       # This guide
├── reproduce_v4_soup.sh            # End-to-end reproduction script (train -> soup merge -> eval)
├── fast_gdn_autograd.py            # 3.8x faster 8-simdgroup GatedDeltaNet Metal VJP kernel for MLX
├── train_qwen4_qlora.py            # 40-layer MLX QLoRA trainer with exact_sft_loss & disjoint pfgen perms
├── merge_lora_to_metal.py          # Zero-overhead BF16 Model Soup -> single Q4_g64_affine Metal patcher
├── check_pfgen.py                  # Official pfgen-bench runner on libqwen4_metal.dylib
├── run_jfbench_metal.py            # Official pfnet/jfbench-verified runner on libqwen4_metal.dylib
└── data_generation/                # Optional scripts to regenerate the zero-leakage SFT data from scratch
    ├── build_jfbench_sft.py        # Core verified ja_stackoverflow_train x train constraints
    ├── build_hard_boost_sft.py     # Targeted hard rule-constraint boost
    ├── build_ultra_hard_sft.py     # Sparse hard constraint boost
    ├── build_ood_style_sft.py      # Style & linguistic boost (verified with gemma-4-31b-it)
    ├── build_local_ling_sft.py     # Local Metal ($0) linguistic/rule booster
    └── build_r4_mega_native_sft.py # Cost-capped native-<think> IFBench + weak rule booster
```

---

## Prerequisites

1. **Hardware**: Apple Silicon Mac with 64 GB Unified Memory (tested on Apple M1 Max 32-core GPU).
2. **Built Metal Engine**: Run `make engine` (or `make all`) in the repo root so `engine/qwen4/libqwen4_metal.dylib` is up to date.
3. **Base Models**:
   - BF16 base weights & tokenizer: `Qwen/Qwen4-35B-A3B` (`QWEN4_RAW_MODEL_DIR`)
   - Converted base Metal Q4 weights: `Qwen4-35B-A3B-metal` (`QWEN4_BASE_METAL_DIR`, generated via `engine/qwen4/convert_weights.py`)
   - 4-bit MLX model for QLoRA training (`QWEN4_MLX_MODEL_DIR`):
     ```bash
     mlx_lm.convert --hf-path "${QWEN4_RAW_MODEL_DIR}" \
       --mlx-path "${QWEN4_MLX_MODEL_DIR}" -q --q-bits 4 --q-group-size 64
     ```
4. **Python Environments**:
   - Training / `pfgen-bench`: `mlx`, `mlx-lm` (with `qwen4_exp` support), `numpy`, `huggingface_hub`, `tiktoken`, plus a checkout of [`pfnet-research/pfgen-bench`](https://github.com/pfnet-research/pfgen-bench) (`PFGEN_BENCH_DIR`).
   - JFBench evaluation & data generation: [`pfnet-research/jfbench`](https://github.com/pfnet-research/jfbench) (`uv sync`) + `OPENROUTER_API_KEY` for official `google/gemma-4-31b-it` LLM-judge constraints.

---

## Quick Reproduction (Using the Uploaded HF Dataset)

```bash
export QWEN4_RAW_MODEL_DIR=/path/to/Qwen--Qwen4-35B-A3B
export QWEN4_MLX_MODEL_DIR=/path/to/Qwen4-35B-A3B-mlx-4bit
export QWEN4_BASE_METAL_DIR=/path/to/Qwen4-35B-A3B-metal
export PFGEN_BENCH_DIR=/path/to/pfgen-bench
export OUT_METAL_DIR=/path/to/Qwen4-35B-A3B-metal-tuned-v4
export OPENROUTER_API_KEY="<your-openrouter-api-key>"   # optional; omit for deterministic Rule-135 only

bash training/qwen4/reproduce_v4_soup.sh
```

### Step-by-Step Overview

1. **Download Dataset (`mitmul/Qwen4-35B-A3B-JFBench-SFT`)**:
   - `data/r1_base.jsonl` (1,309 rows) & `data/r1_boost.jsonl` (176 rows) for Adapter 1 (`v4-r1`).
   - `data/r4_base.jsonl` (1,295 rows) & `data/r4_boost.jsonl` (421 rows) for Adapter 2 (`v4-r4`).
2. **Train Two Orthogonal 40-Layer MLX QLoRA Adapters** (`train_qwen4_qlora.py`):
   - `fast_gdn_autograd.py` patches `mlx_lm`'s `gated_delta_update` with an 8-simdgroup TG parallel-reduction Metal VJP kernel (**3.8× faster**: `192.7 → 51.3 ms/layer` at `T=2048 bf16`, `bf16 cos_sim ≥ 0.99998`).
   - `exact_sft_loss` fixes `mlx_lm.tuner.trainer.default_loss`'s off-by-one pad-token bug (`steps <= lengths[:, 1:]` → `steps < lengths[:, 1:]`).
   - Adapts all **250 always-active projections** across all 40 layers (30 DeltaNet `in_proj_qkv`/`in_proj_z`/`out_proj`, 10 QSA `q`/`k`/`v`/`o`, 40 MoE Shared Expert `#256` `gate`/`up`/`down`).
   - `v4-r1`: `rank=16, scale=32.0, lr=5e-5, iters=1600, bs=1, ga=8, pfgen_repeats=7, seed=42`.
   - `v4-r4`: `rank=32, scale=16.0, lr=5e-5, iters=2400, bs=1, ga=8, pfgen_repeats=9, seed=777` (best checkpoint: `0001800_adapters.safetensors`).
3. **Zero-Overhead BF16 Orthogonal Model Soup + `lm_head.sb` Calibration** (`merge_lora_to_metal.py`):
   - Across all 250 adapted tensors, `ΔW_r1` and `ΔW_r4` are nearly orthogonal (`mean cos = 0.0160`).
   - Computes `W_bf16 + 0.70 * ΔW_r1 + 0.60 * ΔW_r4` directly in FP32/BF16, quantizes **once** to exact `Q4_g64_affine`, scales `lm_head.sb × 1.20` (0 extra FLOPs, eliminates 248K-vocab fat-tail leaks under `pfgen-bench`'s `T=1.0, top_p=0.98, top_k=0`), and patches into `qwen4_core.bin` via APFS CoW in ~9 seconds.
4. **Evaluate**:
   - `check_pfgen.py --api stream --num-trials 10` → **`1.0282 ± 0.0140`** (`500/500` valid, `Length 99.9 ± 2.0 chars`).
   - `run_jfbench_metal.py --n-constraints 1 --effort low --temperature 0.6 --max-tokens 8192` → **`140/200 = 70.00%`** (`Rule 83/135`, `LLM 57/65`, `Core 127/161`, `IFBench 13/39`, `cpu_fallbacks = 0`).

---

## Optional: Regenerating the SFT Dataset From Scratch

If you prefer regenerating the zero-leakage SFT trajectories yourself rather than downloading `mitmul/Qwen4-35B-A3B-JFBench-SFT`, run the scripts under `training/qwen4/data_generation/` inside the `jfbench` environment with `OPENROUTER_API_KEY` set. Every script strictly samples from `ja_stackoverflow_train` and asserts zero overlap against `pfnet/jfbench-verified`.

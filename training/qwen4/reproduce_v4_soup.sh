#!/usr/bin/env bash
# End-to-end reproduction of mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen (v4 Orthogonal Model Soup)
# Achieves JFBench-verified (n=1) 70.00% (140/200) + pfgen-bench 1.0282 ± 0.0140 with ZERO runtime overhead.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Configurable paths (override via environment variables)
MLX_PYTHON="${MLX_PYTHON:-python3}"
JFBENCH_PYTHON="${JFBENCH_PYTHON:-python3}"
RAW_MODEL_DIR="${QWEN4_RAW_MODEL_DIR:-${HOME}/Models/Qwen--Qwen4-35B-A3B}"
MLX_MODEL_DIR="${QWEN4_MLX_MODEL_DIR:-${HOME}/Models/Qwen4-35B-A3B-mlx-4bit}"
BASE_METAL_DIR="${QWEN4_BASE_METAL_DIR:-${HOME}/Models/Qwen4-35B-A3B-metal}"
PFGEN_DIR="${PFGEN_BENCH_DIR:-${REPO_ROOT}/../pfgen-bench}"
SFT_DATA_DIR="${SFT_DATA_DIR:-${REPO_ROOT}/work/jfbench_sft_data}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/work}"
OUT_METAL_DIR="${OUT_METAL_DIR:-${HOME}/Models/Qwen4-35B-A3B-metal-tuned-v4}"

mkdir -p "${WORK_DIR}"

echo "=== [Step 1/6] Download verified zero-leakage SFT dataset from Hugging Face ==="
if [ ! -f "${SFT_DATA_DIR}/data/r1_base.jsonl" ]; then
  hf download mitmul/Qwen4-35B-A3B-JFBench-SFT \
    --repo-type dataset \
    --local-dir "${SFT_DATA_DIR}"
fi

echo "=== [Step 2/6] Verify custom GatedDeltaNet Metal VJP kernel & Q4_g64 merge parity ==="
"${MLX_PYTHON}" "${SCRIPT_DIR}/fast_gdn_autograd.py"
"${MLX_PYTHON}" "${SCRIPT_DIR}/merge_lora_to_metal.py" \
  --selftest \
  --bf16-dir "${RAW_MODEL_DIR}" \
  --base-metal-dir "${BASE_METAL_DIR}"

echo "=== [Step 3/6] Train Adapter 1: v4-r1 (40-layer QLoRA, r=16, scale=32, 1600 iters, seed=42) ==="
"${MLX_PYTHON}" "${SCRIPT_DIR}/train_qwen4_qlora.py" \
  --mlx-model-dir "${MLX_MODEL_DIR}" \
  --raw-model-dir "${RAW_MODEL_DIR}" \
  --pfgen-dir "${PFGEN_DIR}" \
  --sft-jsonl "${SFT_DATA_DIR}/data/r1_base.jsonl" \
  --boost-jsonl "${SFT_DATA_DIR}/data/r1_boost.jsonl" \
  --adapter-dir "${WORK_DIR}/qlora_v4_r1" \
  --rank 16 --scale 32.0 --dropout 0.05 --lr 5e-5 \
  --iters 1600 --batch-size 1 --grad-accum 8 --max-seq-len 2304 \
  --pfgen-repeats 7 --steps-per-save 400 --steps-per-eval 200 --seed 42

echo "=== [Step 4/6] Train Adapter 2: v4-r4 (40-layer QLoRA, r=32, scale=16, 2400 iters, seed=777) ==="
"${MLX_PYTHON}" "${SCRIPT_DIR}/train_qwen4_qlora.py" \
  --mlx-model-dir "${MLX_MODEL_DIR}" \
  --raw-model-dir "${RAW_MODEL_DIR}" \
  --pfgen-dir "${PFGEN_DIR}" \
  --sft-jsonl "${SFT_DATA_DIR}/data/r4_base.jsonl" \
  --boost-jsonl "${SFT_DATA_DIR}/data/r4_boost.jsonl" \
  --adapter-dir "${WORK_DIR}/qlora_v4_r4" \
  --rank 32 --scale 16.0 --dropout 0.05 --lr 5e-5 \
  --iters 2400 --batch-size 1 --grad-accum 8 --max-seq-len 2304 \
  --pfgen-repeats 9 --steps-per-save 600 --steps-per-eval 200 --seed 777

echo "=== [Step 5/6] Orthogonal BF16 Model Soup (0.70*r1 + 0.60*r4@1800, lm_head*1.20) -> Single Q4_g64 ==="
"${MLX_PYTHON}" "${SCRIPT_DIR}/merge_lora_to_metal.py" \
  --bf16-dir "${RAW_MODEL_DIR}" \
  --base-metal-dir "${BASE_METAL_DIR}" \
  --adapter-dir "${WORK_DIR}/qlora_v4_r1" \
  --adapter-file adapters.safetensors \
  --extra-scale 0.70 \
  --blend-adapter-dir "${WORK_DIR}/qlora_v4_r4" \
  --blend-adapter-file 0001800_adapters.safetensors \
  --blend-scale 0.60 \
  --lm-head-scale 1.20 \
  --dst-dir "${OUT_METAL_DIR}"

echo "=== [Step 6/6] Official Benchmarks (pfgen-bench 10-trial & JFBench-verified 200 prompts) ==="
"${MLX_PYTHON}" "${SCRIPT_DIR}/check_pfgen.py" \
  --model-dir "${OUT_METAL_DIR}" \
  --raw-model-dir "${RAW_MODEL_DIR}" \
  --pfgen-dir "${PFGEN_DIR}" \
  --model-name "qwen4-35b-a3b-metal/v4-soup-repro" \
  --api stream --num-trials 10

if [ -n "${OPENROUTER_API_KEY:-}" ]; then
  "${JFBENCH_PYTHON}" "${SCRIPT_DIR}/run_jfbench_metal.py" \
    --model-dir "${OUT_METAL_DIR}" \
    --raw-model-dir "${RAW_MODEL_DIR}" \
    --dataset-path pfnet/jfbench-verified \
    --n-constraints 1 --effort low --temperature 0.6 --max-tokens 8192 \
    --judge-model google/gemma-4-31b-it \
    --output-jsonl "${WORK_DIR}/jfbench_v4_soup_200.jsonl"
else
  echo "[Info] OPENROUTER_API_KEY not set; running JFBench deterministic Rule-135 evaluation only."
  "${JFBENCH_PYTHON}" "${SCRIPT_DIR}/run_jfbench_metal.py" \
    --model-dir "${OUT_METAL_DIR}" \
    --raw-model-dir "${RAW_MODEL_DIR}" \
    --dataset-path pfnet/jfbench-verified \
    --n-constraints 1 --effort low --temperature 0.6 --max-tokens 8192 \
    --no-llm-eval \
    --output-jsonl "${WORK_DIR}/jfbench_v4_soup_200.jsonl"
fi

echo "=== Reproduction complete! Output model: ${OUT_METAL_DIR} ==="

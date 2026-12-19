#!/usr/bin/env python3
"""
40-Layer MLX QLoRA Joint Fine-Tuning for Qwen4-35B-A3B (qwen4_exp).
Trains Attention (QSA) + DeltaNet + MoE Shared Expert across all 40 layers on a
unified zero-leakage dataset:
  1. Verified JFBench train trajectories (e.g. mitmul/Qwen4-35B-A3B-JFBench-SFT)
  2. pfgen-bench 20-shot completion + chat trajectories (disjoint train permutations)
  3. General Japanese/English off-mode anchor trajectories

Saves adapters.safetensors + adapter_config.json for exact BF16-base merging
into qwen4_core.bin via merge_lora_to_metal.py (ZERO runtime speed overhead!).
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
from mlx.utils import tree_flatten
import numpy as np

# Register qwen4_moe -> qwen4_exp BEFORE importing load
from mlx_lm.models import MODEL_REMAPPING
MODEL_REMAPPING["qwen4_moe"] = "qwen4_exp"

from mlx_lm import load as mlx_load
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_lm.tuner.utils import build_schedule, linear_to_lora_layers

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
DEFAULT_ENGINE_DIR = str(REPO_ROOT / "engine" / "qwen4")

sys.path.insert(0, str(THIS_DIR))
from fast_gdn_autograd import patch_mlx_lm_recurrent
patch_mlx_lm_recurrent()

LORA_KEYS = [
    # 30 DeltaNet layers
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    # 10 Full Attention (QSA) layers
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    # All 40 MoE shared experts (always active)
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
]

GENERAL_ANCHORS_OFF = [
    ("Explain how TCP three-way handshake works in two concise sentences.",
     "The TCP three-way handshake establishes a reliable connection using SYN, SYN-ACK, and ACK packets between client and server. This exchange synchronizes initial sequence numbers and confirms that both sides are ready to transmit data."),
    ("What is the time complexity of merge sort and why?",
     "Merge sort has O(n log n) time complexity in the best, average, and worst cases because it recursively divides the array into log n levels and performs O(n) merging work at each level."),
    ("Write a Python function to compute the nth Fibonacci number iteratively.",
     "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a"),
    ("日本の首都はどこですか？簡潔に教えてください。",
     "日本の首都は東京です。政治、経済、文化の中心地として多くの機関や企業が集まっています。"),
    ("光合成の仕組みを簡単に説明してください。",
     "光合成は、植物が太陽の光エネルギーを使って二酸化炭素と水からブドウ糖などの有機物と酸素を作り出す働きです。葉緑体の中で行われ、地球上の生命を支える重要な仕組みです。"),
    ("機械学習における過学習とは何ですか？",
     "過学習とは、モデルが訓練データのノイズや細部にまで過剰に適合してしまい、未知のテストデータに対する汎化性能が低下する現象です。正則化やドロップアウトなどで防ぎます。"),
    ("HTTPとHTTPSの違いを簡潔に教えてください。",
     "HTTPは平文で通信を行うプロトコルであるのに対し、HTTPSはTLS/SSLを用いて通信内容を暗号化し、盗聴や改ざんを防ぐ安全なプロトコルです。"),
    ("1から100までの整数の和はいくつですか？",
     "1から100までの整数の和は5050です。等差数列の和の公式 100×101÷2 で計算できます。"),
]


class PreTokenizedDataset:
    """Dataset of exact (token_ids, prompt_offset) pairs for mlx_lm.tuner.trainer."""

    def __init__(self, items: list[tuple[list[int], int]]):
        self._items = items

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx: int):
        return self._items[idx]

    def process(self, item):
        return item


def build_datasets(
    sft_jsonls: list[str],
    boost_jsonls: list[str],
    tok,
    pfgen_mod,
    max_seq_len: int,
    pfgen_repeats: int,
    seed: int = 42,
):
    rng = random.Random(seed)
    jf_items = []
    skipped_long = 0

    def load_jsonl(path: str, is_boost: bool):
        nonlocal skipped_long
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"SFT JSONL not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                effort = rec.get("effort", "low")
                msgs = [
                    {"role": "user", "content": rec["prompt"]},
                    {"role": "assistant", "content": rec["response"]},
                ]
                if effort != "off":
                    msgs[-1]["reasoning_content"] = rec.get("reasoning", "")
                ids, labels = tok.chat_encoder.render_tokens_and_labels(msgs, reasoning_effort=effort)
                # Strip trailing '\n' after <|im_end|> so EOS is <|im_end|>
                while ids and ids[-1] != tok.eos_id and len(ids) > 2:
                    if ids[-2] == tok.eos_id:
                        ids.pop()
                        labels.pop()
                    break
                offset = next((i for i, l in enumerate(labels) if l != -100), len(ids))
                if len(ids) > max_seq_len or offset >= len(ids) - 1:
                    skipped_long += 1
                    continue
                jf_items.append(((ids, offset), is_boost))

    for path in sft_jsonls:
        load_jsonl(path, is_boost=False)
    for path in boost_jsonls:
        load_jsonl(path, is_boost=True)

    rng.shuffle(jf_items)
    n_val = max(20, min(80, len(jf_items) // 15))
    val_items = [item for item, _ in jf_items[:n_val]]
    train_jf = []
    for item, is_boost in jf_items[n_val:]:
        train_jf.append(item)
        if is_boost:
            train_jf.append(item)

    # Build pfgen disjoint train permutations (NEVER touches eval seed=""!)
    pf_items = []
    if pfgen_mod is not None and pfgen_repeats > 0:
        questions = pfgen_mod.get_questions()
        perm_seeds = [f"qlora_pfgen_perm_{k}" for k in range(pfgen_repeats)]
        for s_str in perm_seeds:
            for q_info in questions:
                task = pfgen_mod.generate_task(q_info, "completion", trial=1, num_examples=20, seed=s_str)
                pids = tok.encode(task["prompt"])
                aids = tok.encode(" " + q_info["answer"] + "\n\n")
                full = pids + aids
                if len(full) <= max_seq_len:
                    pf_items.append((full, len(pids)))
        # Also 1 chat-mode pfgen seed
        for q_info in questions:
            task = pfgen_mod.generate_task(q_info, "chat", trial=1, num_examples=20, seed="qlora_pfgen_chat_0")
            msgs = [
                {"role": "system", "content": task["system_prompt"]},
                {"role": "user", "content": task["user_prompt"]},
                {"role": "assistant", "content": q_info["answer"]},
            ]
            ids, labels = tok.chat_encoder.render_tokens_and_labels(msgs, reasoning_effort="off")
            offset = next((i for i, l in enumerate(labels) if l != -100), len(ids))
            if len(ids) <= max_seq_len and offset < len(ids) - 1:
                pf_items.append((ids, offset))

    # General off-mode anchor items (repeated x3 for mild stability)
    anc_items = []
    for _ in range(3):
        for q_txt, a_txt in GENERAL_ANCHORS_OFF:
            msgs = [{"role": "user", "content": q_txt}, {"role": "assistant", "content": a_txt}]
            ids, labels = tok.chat_encoder.render_tokens_and_labels(msgs, reasoning_effort="off")
            offset = next((i for i, l in enumerate(labels) if l != -100), len(ids))
            if len(ids) <= max_seq_len:
                anc_items.append((ids, offset))

    train_all = train_jf + pf_items + anc_items
    rng.shuffle(train_all)
    avg_len = sum(len(x[0]) for x in train_all) / max(1, len(train_all))
    print(
        f"[Data] train_jf={len(train_jf)} (skipped_long={skipped_long}), "
        f"train_pfgen={len(pf_items)}, train_anchor={len(anc_items)} -> total_train={len(train_all)} "
        f"(avg_len={avg_len:.0f} toks), val={len(val_items)}",
        flush=True,
    )
    return CacheDataset(PreTokenizedDataset(train_all)), CacheDataset(PreTokenizedDataset(val_items))


def exact_sft_loss(model, batch, lengths):
    """Exact assistant-only CE loss (fixes mlx_lm's off-by-one `steps <= lengths[:, 1:]` pad token bug)."""
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    logits = model(inputs)
    steps = mx.arange(1, targets.shape[1] + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
    ce = nn.losses.cross_entropy(logits, targets) * mask
    ntoks = mask.sum()
    ce = ce.astype(mx.float32).sum() / mx.maximum(ntoks, 1)
    return ce, ntoks


def main():
    ap = argparse.ArgumentParser(description="40-Layer MLX QLoRA trainer for Qwen4-35B-A3B")
    ap.add_argument("--mlx-model-dir", default=os.environ.get("QWEN4_MLX_MODEL_DIR", "./Qwen4-35B-A3B-mlx-4bit"),
                    help="4-bit MLX Qwen4-35B-A3B model directory (created via `mlx_lm.convert -q --q-bits 4`)")
    ap.add_argument("--raw-model-dir", default=os.environ.get("QWEN4_RAW_MODEL_DIR", "./Qwen--Qwen4-35B-A3B"),
                    help="Directory containing Qwen4 tokenizer files (tiktoken.model, tokenizer_config.json)")
    ap.add_argument("--pfgen-dir", default=os.environ.get("PFGEN_BENCH_DIR", "./pfgen-bench"),
                    help="Checkout directory of pfnet-research/pfgen-bench (optional if --pfgen-repeats 0)")
    ap.add_argument("--engine-dir", default=DEFAULT_ENGINE_DIR, help="Path to lom/engine/qwen4")
    ap.add_argument("--sft-jsonl", action="append", required=True, help="1x-weighted SFT JSONL file(s)")
    ap.add_argument("--boost-jsonl", action="append", default=[], help="2x train-only boosted SFT JSONL file(s)")
    ap.add_argument("--adapter-dir", required=True, help="Output directory for LoRA adapters")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=32.0, help="mlx_lm LoRA scale (= alpha / r)")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--iters", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=2304)
    ap.add_argument("--pfgen-repeats", type=int, default=7)
    ap.add_argument("--steps-per-save", type=int, default=400)
    ap.add_argument("--steps-per-eval", type=int, default=200)
    ap.add_argument("--num-layers", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sys.path.insert(0, args.engine_dir)
    from qwen4_tokenizer import Qwen4FastTokenizer

    pfgen_mod = None
    if args.pfgen_repeats > 0:
        sys.path.insert(0, args.pfgen_dir)
        import pfgen as pfgen_mod  # noqa: N813

    np.random.seed(args.seed)
    mx.random.seed(args.seed)

    tok = Qwen4FastTokenizer(args.raw_model_dir)
    train_ds, val_ds = build_datasets(
        args.sft_jsonl, args.boost_jsonl, tok, pfgen_mod, args.max_seq_len, args.pfgen_repeats, args.seed
    )

    t0 = time.perf_counter()
    print(f"[Model] Loading {args.mlx_model_dir} via mlx_lm (qwen4_moe -> qwen4_exp)...", flush=True)
    model, _ = mlx_load(args.mlx_model_dir)
    model.freeze()

    lora_cfg = {
        "rank": args.rank,
        "scale": args.scale,
        "dropout": args.dropout,
        "keys": LORA_KEYS,
    }
    linear_to_lora_layers(model, num_layers=args.num_layers, config=lora_cfg)

    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(
        f"[Model] Ready in {time.perf_counter()-t0:.1f}s | trainable LoRA params={n_train/1e6:.2f}M "
        f"(rank={args.rank}, scale={args.scale}, layers={args.num_layers})",
        flush=True,
    )

    out_dir = Path(args.adapter_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_cfg = {
        "fine_tune_type": "lora",
        "num_layers": args.num_layers,
        "lora_parameters": lora_cfg,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")

    # Cosine decay with linear warmup (step count = optimizer updates = iters // grad_accum)
    total_opt_steps = max(1, args.iters // max(1, args.grad_accum))
    warmup = max(2, min(20, total_opt_steps // 10))
    lr_sched = build_schedule({
        "name": "cosine_decay",
        "arguments": [args.lr, max(1, total_opt_steps - warmup), args.lr * 0.1],
        "warmup": warmup,
        "warmup_init": 1e-7,
    })
    optimizer = opt.AdamW(learning_rate=lr_sched, weight_decay=0.01)

    targs = TrainingArgs(
        batch_size=args.batch_size,
        iters=args.iters,
        val_batches=min(16, len(val_ds)),
        steps_per_report=min(25, args.iters),
        steps_per_eval=args.steps_per_eval,
        steps_per_save=args.steps_per_save,
        max_seq_length=args.max_seq_len,
        adapter_file=str(out_dir / "adapters.safetensors"),
        grad_checkpoint=True,
        grad_accumulation_steps=args.grad_accum,
        clear_cache_threshold=1024 * 1024 * 1024,
    )

    model.train()
    train(
        model=model,
        optimizer=optimizer,
        train_dataset=train_ds,
        val_dataset=val_ds,
        args=targs,
        loss=exact_sft_loss,
    )
    print(f"[Train] Complete! Adapters saved to {out_dir / 'adapters.safetensors'}", flush=True)


if __name__ == "__main__":
    main()

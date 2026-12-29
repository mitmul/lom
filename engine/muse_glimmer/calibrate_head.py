#!/usr/bin/env python3
"""
Adds a low-rank lm_head to a converted DFlash-2 drafter (one-off, about 220 MB and 10 minutes).

A draft needs only the few best tokens of each position, but the full lm_head reads 1.35 GB (Q8) for them. The final
hidden states of the drafter are close to a subspace, so `lm_head @ V @ V^T h` with rank 1024 already finds the best
tokens. The engine ranks all tokens with it and then computes the exact logits of a shortlist from the target's own
lm_head. A token the shortlist misses is only not drafted. The output distribution does not depend on it.

The script lets the engine write some text, collects the drafter's hidden states, takes the leading eigenvectors V of
their second moment and appends both matrices to the drafter's .bin file. Run it with no LOM process using the drafter.

--tok-dir needs the original target checkpoint (safetensors), which holds the unquantized lm_head. Of its weights only
the shard with lm_head.weight is read.

  python engine/muse_glimmer/calibrate_head.py --metal-dir ~/Models/Muse-Glimmer-1.5-30B-metal \
      --drafter ~/Models/Muse-Glimmer-1.5-30B-assistant-metal
"""
import argparse
import ctypes
import json
import os
import tempfile
import time

import mlx.core as mx
import numpy as np
from transformers import AutoTokenizer

from bench_spec import HERE, MODELS, SHADER_PATH, TOK_CB, LomStreamStats, load_lib
from convert_weights import BinWriter
from verify_dflash import H, V, target_tensor

# None of them is a benchmark prompt.
PROMPTS = [
    "Design a SQL schema for a library with loans and reservations, then write five useful queries with short explanations.",
    "Write a small Rust command line tool that counts words per file in a directory tree, with error handling.",
    "取引先に納期の遅れをお詫びするメールを、丁寧な日本語で書いてください。理由と新しい日程も入れてください。",
    "鶏むね肉を使った夕食の献立を三日分、材料と手順つきで提案してください。",
    "海辺の町を舞台にした短編小説を書いてください。比喩を多めに、登場人物は三人。",
    "Write a short story about a lighthouse keeper who receives letters from the future.",
    "Prove that the square root of 2 is irrational, then generalize the proof to all primes.",
    "Derive the period of a simple pendulum for small angles and estimate the first correction for larger angles.",
    "Compare PostgreSQL and SQLite for a small web application. Use a table and give a recommendation.",
    "Summarize the causes and consequences of the 2008 financial crisis in ten bullet points.",
    "Write a debounce and a throttle function in TypeScript with tests, and explain the difference.",
    "Pythonで簡単なToDo管理のコマンドラインツールを書いてください。JSONファイルに保存し、使い方も説明してください。",
    'Translate into Japanese and explain the grammar: "Had the committee known about the delay, it would not have approved the budget."',
    "I feel tired every afternoon at work. What could be the reasons and what can I try?",
    "请解释什么是量子纠缠，并举一个通俗的例子。",
    "Write a docker-compose file for a web app with Postgres and Redis, then explain each section.",
]


def collect(args, path):
    """Generate from every prompt at T = 1 and T = 0; the engine appends its hidden states to `path`."""
    env = {"LOM_DFLASH_DIR": args.drafter, "LOM_DFLASH_HEAD": "full", "LOM_DFLASH_FALLBACK": "0", "LOM_DFLASH_HIDDEN": path}
    os.environ.update(env)
    tok = AutoTokenizer.from_pretrained(args.tok_dir)
    lib = load_lib(args.dylib)
    eng = lib.muse_glimmer_create_ex(args.metal_dir.encode(), args.shader.encode(), 4096, b"/tmp/lom_cache_bench", 1, None, None)
    assert eng, "engine creation failed"
    if not lib.muse_glimmer_has_drafter(eng):
        raise SystemExit(f"{args.drafter} holds no usable converted drafter (convert_dflash.py)")
    stops = (ctypes.c_int * 2)(200008, 200001)
    for t in (1.0, 0.0):
        for i, text in enumerate(PROMPTS):
            ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                                     reasoning_effort=("low", "medium", "high")[i % 3]), add_special_tokens=False)
            st = LomStreamStats()
            lib.muse_glimmer_reset(eng)
            lib.muse_glimmer_generate_stream_mm(eng, (ctypes.c_int * len(ids))(*ids), len(ids), None, 0, args.max_new, t,
                                                0.95 if t else 1.0, 64 if t else 0, 100 + i, 8, stops, 2, None,
                                                TOK_CB(lambda *a: None), None, ctypes.byref(st))
            print(f"  T={t:g} prompt {i + 1:2d}/{len(PROMPTS)}: {st.mtp_rounds} rounds", flush=True)
    lib.muse_glimmer_destroy(eng)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal-dir", default=os.path.join(MODELS, "Muse-Glimmer-1.5-30B-metal"), help="converted target that writes the text")
    ap.add_argument("--drafter", default=os.path.join(MODELS, "Muse-Glimmer-1.5-30B-assistant-metal"), help="converted drafter to extend")
    ap.add_argument("--tok-dir", default=os.path.join(MODELS, "meta-models--Muse-Glimmer-1.5-30B"), help="original target: tokenizer and lm_head")
    ap.add_argument("--dylib", default=os.path.join(HERE, "libmuse_glimmer_metal.dylib"))
    ap.add_argument("--shader", default=SHADER_PATH)
    ap.add_argument("--rank", type=int, default=1024, help="multiple of 256")
    ap.add_argument("--max-new", type=int, default=400)
    args = ap.parse_args()
    assert args.rank % 256 == 0 and 256 <= args.rank <= H
    for k in ("metal_dir", "drafter", "tok_dir"):
        setattr(args, k, os.path.expanduser(getattr(args, k)))

    index = os.path.join(args.tok_dir, "model.safetensors.index.json")
    shard = json.load(open(index))["weight_map"].get("lm_head.weight") if os.path.exists(index) else None
    if not shard or not os.path.exists(os.path.join(args.tok_dir, shard)):
        raise SystemExit(f"--tok-dir {args.tok_dir}: need the original target checkpoint with lm_head.weight, not a converted one")

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "hidden.bin")
        collect(args, path)
        h = np.fromfile(path, np.float16).reshape(-1, H)
    assert len(h) >= 4 * args.rank, f"only {len(h)} hidden states"
    m = mx.zeros((H, H))
    for i in range(0, len(h), 4096):
        x = mx.array(h[i:i + 4096]).astype(mx.float32)
        m = m + x.T @ x
        mx.eval(m)
    ev, vec = np.linalg.eigh(np.array(m).astype(np.float64) / len(h))
    basis = mx.array(vec[:, ::-1][:, :args.rank].astype(np.float32))
    print(f"[DFlashHead] {len(h)} hidden states, rank {args.rank} holds {ev[::-1][:args.rank].sum() / ev.sum():.4%} of their energy", flush=True)

    low = target_tensor(args.tok_dir, "lm_head.weight", (V, H)) @ basis
    mx.eval(low)

    mpath = os.path.join(args.drafter, "dflash_manifest.json")
    man = json.load(open(mpath))
    base = man.setdefault("nbytes_without_head", man["nbytes"])

    def save():
        with open(mpath + ".tmp", "w") as f:
            json.dump(man, f, indent=2)
        os.replace(mpath + ".tmp", mpath)

    # Forget an older head before its bytes go away: the drafter stays usable if this script stops halfway.
    man["tensors"] = {k: v for k, v in man["tensors"].items() if not k.startswith("head_")}
    man["nbytes"] = base
    save()
    w = BinWriter(os.path.join(args.drafter, man["bin_file"]), append_at=base)
    w.write_q8("head_basis", basis.T)
    w.write_q8("head_low", low)
    man["nbytes"] = w.finish()
    man["tensors"].update(w.entries)
    save()
    print(f"[DFlashHead] {args.drafter}: +{(man['nbytes'] - base) / 1e6:.0f} MB in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()

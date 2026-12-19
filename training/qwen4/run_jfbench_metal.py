#!/usr/bin/env python3
"""
Official pfnet/jfbench-verified runner & diagnostic analyzer for LOM (engine/qwen4).
Uses this repo's engine/qwen4/libqwen4_metal.dylib + engine/qwen4/qwen4_kernels.metal (qwen4_generate_stream),
evaluates Rule-based constraints locally and LLM-based constraints via OpenRouter (google/gemma-4-31b-it).
"""
import argparse
import asyncio
import ctypes
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
DEFAULT_ENGINE_DIR = str(REPO_ROOT / "engine" / "qwen4")


def sha256_short(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


class Qwen4StreamStats(ctypes.Structure):
    _fields_ = [
        ("prefill_sec", ctypes.c_double),
        ("decode_sec", ctypes.c_double),
        ("decode_gpu_sec", ctypes.c_double),
        ("ttft_sec", ctypes.c_double),
        ("prefill_tokens", ctypes.c_int),
        ("decode_tokens", ctypes.c_int),
        ("mtp_rounds", ctypes.c_int),
        ("mtp_drafted", ctypes.c_int),
        ("mtp_accepted", ctypes.c_int),
        ("cpu_fallbacks", ctypes.c_int),
        ("stopped_by_cancel", ctypes.c_int),
    ]


TOKEN_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_void_p)


def load_lib(engine_dir: str):
    lib_path = os.path.join(engine_dir, "libqwen4_metal.dylib")
    shader_path = os.path.join(engine_dir, "qwen4_kernels.metal")
    print(f"[Verify] LIB_PATH   = {lib_path} (sha256={sha256_short(lib_path)})", file=sys.stderr)
    print(f"[Verify] SHADER_PATH= {shader_path} (sha256={sha256_short(shader_path)})", file=sys.stderr)
    lib = ctypes.CDLL(lib_path)
    lib.qwen4_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.qwen4_create.restype = ctypes.c_void_p
    lib.qwen4_destroy.argtypes = [ctypes.c_void_p]
    lib.qwen4_reset.argtypes = [ctypes.c_void_p]
    lib.qwen4_generate_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_void_p,
        TOKEN_CB_TYPE,
        ctypes.c_void_p,
        ctypes.POINTER(Qwen4StreamStats),
    ]
    lib.qwen4_generate_stream.restype = ctypes.c_int
    return lib, shader_path


def split_reasoning_and_answer(gen_ids: list[int], tok, effort: str):
    stop_set = {tok.eos_id, tok.eot_id}
    ids = list(gen_ids)
    while ids and ids[-1] in stop_set:
        ids.pop()

    if effort == "off":
        if tok.think_end_id in ids:
            idx = ids.index(tok.think_end_id)
            r_ids = [t for t in ids[:idx] if t != tok.think_start_id]
            a_ids = ids[idx + 1:]
            return (
                tok.decode(r_ids, skip_special_tokens=True).strip(),
                tok.decode(a_ids, skip_special_tokens=True).strip(),
                len(r_ids),
                len(a_ids),
                False,
            )
        return ("", tok.decode(ids, skip_special_tokens=True).strip(), 0, len(ids), False)
    else:
        if tok.think_end_id in ids:
            idx = ids.index(tok.think_end_id)
            r_ids = ids[:idx]
            a_ids = ids[idx + 1:]
            return (
                tok.decode(r_ids, skip_special_tokens=True).strip(),
                tok.decode(a_ids, skip_special_tokens=True).strip(),
                len(r_ids),
                len(a_ids),
                False,
            )
        else:
            return (
                tok.decode(ids, skip_special_tokens=True).strip(),
                "",
                len(ids),
                0,
                True,
            )


def load_verified_rows(dataset_path: str, n_constraints: int, limit: int | None):
    from datasets import load_dataset, load_from_disk
    from jfbench.constraints._group import ConstraintGroupMixin

    if os.path.exists(dataset_path):
        ds = load_from_disk(dataset_path)["test"]
    else:
        ds = load_dataset(dataset_path, split="test")
    rows = []
    for row in ds:
        cs = [
            ConstraintGroupMixin.from_json(c) if isinstance(c, str) else ConstraintGroupMixin.from_serializable_dict(c)
            for c in row["constraints"]
        ]
        if len(cs) != n_constraints:
            continue
        rows.append((len(rows), row, cs))
    if limit is not None:
        rows = rows[:limit]
    return rows


async def eval_all_records(records: list[dict], rows_by_idx: dict, judge_model: str, judge_concurrency: int, eval_llm: bool):
    from jfbench.benchmark.eval import _contains_llm_client, _replace_llm_clients
    from jfbench.llm import LLMClient

    judge_client = None
    is_free = ":free" in judge_model
    llm_lock = asyncio.Lock()
    last_llm_ts = 0.0
    if eval_llm:
        judge_client = LLMClient(
            provider="openrouter",
            model=judge_model,
            extra_body={"temperature": 0.1, "max_tokens": 4096},
            max_concurrency=1 if is_free else judge_concurrency,
            max_retries=8 if is_free else 5,
            retry_base_seconds=6.0 if is_free else 1.0,
        )

    async def eval_one(rec: dict):
        nonlocal last_llm_ts
        pidx = rec["prompt_index"]
        row, cs = rows_by_idx[pidx]
        resp = rec["response"]
        res_map = {}
        reason_map = {}
        has_llm = False
        for ci, c in enumerate(cs):
            cname = c.__class__.__name__
            key = f"{cname}" if cname not in res_map else f"{cname}#{ci}"
            is_llm = _contains_llm_client(c)
            if is_llm:
                has_llm = True
                if not eval_llm:
                    continue
                if is_free:
                    async with llm_lock:
                        wait = 3.6 - (time.perf_counter() - last_llm_ts)
                        if wait > 0:
                            await asyncio.sleep(wait)
                        last_llm_ts = time.perf_counter()
                        c_eval = _replace_llm_clients(c, judge_client)
                        ev = await c_eval.evaluate(resp)
                else:
                    c_eval = _replace_llm_clients(c, judge_client)
                    ev = await c_eval.evaluate(resp)
            else:
                ev = c.evaluate(resp)
                if asyncio.iscoroutine(ev):
                    ev = await ev
            if isinstance(ev, tuple):
                ok, why = bool(ev[0]), ev[1]
            else:
                ok, why = bool(ev), None
            res_map[key] = ok
            if not ok and why:
                reason_map[key] = str(why)[:200]
        rec["results"] = res_map
        rec["failure_reasons"] = reason_map
        rec["has_llm_constraint"] = has_llm
        return rec

    tasks = [eval_one(r) for r in records]
    done = []
    t0 = time.perf_counter()
    for fut in asyncio.as_completed(tasks):
        done.append(await fut)
        if len(done) % 40 == 0 or len(done) == len(tasks):
            print(f"[Eval] {len(done)}/{len(tasks)} evaluated ({time.perf_counter() - t0:.1f}s)", file=sys.stderr, flush=True)
    done.sort(key=lambda r: r["prompt_index"])
    return done


def print_summary(records: list[dict], rows_by_idx: dict, tag: str):
    total = len(records)
    passed = 0
    rule_tot = rule_pass = 0
    llm_tot = llm_pass = 0
    trunc_cnt = 0
    by_group = defaultdict(lambda: [0, 0])
    failed_types = Counter()
    r_toks = []
    a_toks = []

    for rec in records:
        res = rec.get("results") or {}
        if not res:
            continue
        ok = all(bool(v) for v in res.values())
        if ok:
            passed += 1
        if rec.get("truncated_in_think"):
            trunc_cnt += 1
        r_toks.append(rec.get("reasoning_tokens", 0))
        a_toks.append(rec.get("answer_tokens", 0))
        _, cs = rows_by_idx[rec["prompt_index"]]
        grp = cs[0].group if len(cs) == 1 else "multi"
        by_group[grp][1] += 1
        if ok:
            by_group[grp][0] += 1
        if rec.get("has_llm_constraint"):
            llm_tot += 1
            if ok:
                llm_pass += 1
        else:
            rule_tot += 1
            if ok:
                rule_pass += 1
        if not ok:
            for k, v in res.items():
                if not v:
                    failed_types[k] += 1

    print("\n" + "=" * 78)
    print(f"JFBENCH-VERIFIED RESULT: {tag}")
    print(f"  Overall Pass Rate : {passed}/{total} = {100.0 * passed / max(total, 1):.2f}%")
    if rule_tot:
        print(f"  Rule-based        : {rule_pass}/{rule_tot} = {100.0 * rule_pass / rule_tot:.2f}%")
    if llm_tot:
        print(f"  LLM-judge         : {llm_pass}/{llm_tot} = {100.0 * llm_pass / llm_tot:.2f}%")
    print(f"  Truncated in think: {trunc_cnt}/{total}")
    if r_toks:
        print(f"  Avg tokens        : reasoning={np.mean(r_toks):.1f} (max={max(r_toks)}), answer={np.mean(a_toks):.1f}")
    print("  By constraint group:")
    for g, (gp, gt) in sorted(by_group.items(), key=lambda kv: kv[1][0] / max(kv[1][1], 1)):
        print(f"    {g:18s}: {gp:3d}/{gt:3d} ({100.0 * gp / gt:5.1f}%)")
    print("  Top failed constraints:")
    for k, cnt in failed_types.most_common(20):
        print(f"    {k:45s}: {cnt}")
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(description="Official pfnet/jfbench-verified evaluator for LOM (Qwen4)")
    parser.add_argument("--dataset-path", default="pfnet/jfbench-verified",
                        help="Local save_to_disk path or Hugging Face Hub dataset id (default: pfnet/jfbench-verified)")
    parser.add_argument("--model-dir", default=os.environ.get("QWEN4_METAL_DIR", "./Qwen4-35B-A3B-metal-tuned-v4"),
                        help="Metal model directory containing qwen4_core.bin, qwen4_ple_q4.bin, manifest.json")
    parser.add_argument("--raw-model-dir", default=os.environ.get("QWEN4_RAW_MODEL_DIR", ""),
                        help="Tokenizer directory (defaults to --model-dir if tokenizer files are present there)")
    parser.add_argument("--engine-dir", default=DEFAULT_ENGINE_DIR, help="Path to lom/engine/qwen4")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--n-constraints", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--effort", choices=["off", "low", "high", "xhigh"], default="low")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-seq", type=int, default=16384)
    parser.add_argument("--mtp-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--judge-model", default="google/gemma-4-31b-it")
    parser.add_argument("--judge-concurrency", type=int, default=32)
    parser.add_argument("--key-file", default="", help="Optional file path containing OpenRouter API key (otherwise uses OPENROUTER_API_KEY env)")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--no-llm-eval", action="store_true")
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()

    sys.path.insert(0, args.engine_dir)
    from qwen4_tokenizer import Qwen4FastTokenizer

    if not args.no_llm_eval:
        if args.key_file:
            os.environ["OPENROUTER_API_KEY"] = Path(args.key_file).read_text().strip()
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError("Set OPENROUTER_API_KEY environment variable (or pass --key-file) for LLM judge evaluation.")

    raw_model_dir = args.raw_model_dir or args.model_dir
    rows = load_verified_rows(args.dataset_path, args.n_constraints, args.limit)
    if args.start_index > 0:
        rows = [(idx, row, cs) for idx, row, cs in rows if idx >= args.start_index]
    rows_by_idx = {idx: (row, cs) for idx, row, cs in rows}
    print(f"[Data] Loaded {len(rows)} rows (n_constraints={args.n_constraints}) from {args.dataset_path}", file=sys.stderr)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["prompt_index"]] = rec

    if not args.eval_only:
        pending = [(idx, row, cs) for idx, row, cs in rows if idx not in existing]
        print(f"[Gen] Pending {len(pending)}/{len(rows)} prompts (existing={len(existing)})", file=sys.stderr)
        if pending:
            lib, shader_path = load_lib(args.engine_dir)
            tok = Qwen4FastTokenizer(raw_model_dir)
            t_load = time.perf_counter()
            eng = lib.qwen4_create(args.model_dir.encode(), shader_path.encode(), args.max_seq)
            if not eng:
                raise RuntimeError("qwen4_create failed")
            print(f"[Metal] Engine ready in {time.perf_counter() - t_load:.2f}s (model={args.model_dir}, max_seq={args.max_seq}, effort={args.effort}, mtp_k={args.mtp_k})", file=sys.stderr, flush=True)

            stop_arr = np.array([tok.eos_id, tok.eot_id], dtype=np.int32)
            stream_stats = Qwen4StreamStats()

            tot_prefill_toks = 0
            tot_prefill_sec = 0.0
            tot_decode_toks = 0
            tot_decode_sec = 0.0
            tot_decode_gpu_sec = 0.0
            tot_cpu_fb = 0
            tot_mtp_draft = 0
            tot_mtp_acc = 0
            t_gen0 = time.perf_counter()

            try:
                for step_i, (idx, row, cs) in enumerate(pending):
                    msgs = []
                    if args.system_prompt:
                        msgs.append({"role": "system", "content": args.system_prompt})
                    msgs.append({"role": "user", "content": row["prompt"]})
                    pids = tok.apply_chat_template(msgs, add_generation_prompt=True, reasoning_effort=args.effort)
                    p_arr = np.array(pids, dtype=np.int32)
                    max_new = min(args.max_tokens, args.max_seq - len(pids) - 2)
                    if max_new < 16:
                        max_new = 16

                    toks = []

                    @TOKEN_CB_TYPE
                    def on_tok(tid, elapsed, is_first, ctx):
                        toks.append(int(tid))

                    lib.qwen4_reset(eng)
                    lib.qwen4_generate_stream(
                        eng,
                        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                        len(p_arr),
                        max_new,
                        args.temperature,
                        args.top_p,
                        args.top_k,
                        args.seed + idx * 1000003,
                        args.mtp_k,
                        stop_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                        len(stop_arr),
                        None,
                        on_tok,
                        None,
                        ctypes.byref(stream_stats),
                    )
                    tot_prefill_toks += stream_stats.prefill_tokens
                    tot_prefill_sec += stream_stats.prefill_sec
                    tot_decode_toks += max(0, stream_stats.decode_tokens - 1)
                    tot_decode_sec += stream_stats.decode_sec
                    tot_decode_gpu_sec += stream_stats.decode_gpu_sec
                    tot_cpu_fb += stream_stats.cpu_fallbacks
                    tot_mtp_draft += stream_stats.mtp_drafted
                    tot_mtp_acc += stream_stats.mtp_accepted

                    reasoning, answer, r_len, a_len, trunc = split_reasoning_and_answer(toks, tok, args.effort)
                    rec = {
                        "prompt_index": idx,
                        "data_id": row["data_id"],
                        "prompt_source": row["prompt_source"],
                        "n_constraints": len(cs),
                        "constraint_types": [c.__class__.__name__ for c in cs],
                        "prompt": row["prompt"],
                        "reasoning_content": reasoning,
                        "response": answer,
                        "reasoning_tokens": r_len,
                        "answer_tokens": a_len,
                        "truncated_in_think": trunc,
                        "results": None,
                    }
                    existing[idx] = rec

                    if (step_i + 1) % 10 == 0 or (step_i + 1) == len(pending):
                        wall = time.perf_counter() - t_gen0
                        d_tps = tot_decode_toks / max(tot_decode_sec, 1e-6)
                        g_tps = tot_decode_toks / max(tot_decode_gpu_sec, 1e-6) if tot_decode_gpu_sec > 0 else 0.0
                        mtp_s = f" mtp_acc={100.0*tot_mtp_acc/tot_mtp_draft:.1f}%" if tot_mtp_draft else ""
                        print(
                            f"[Gen] {step_i+1}/{len(pending)} wall={wall:.1f}s decode={tot_decode_toks}toks "
                            f"({d_tps:.1f} wall / {g_tps:.1f} gpu tok/s){mtp_s} fb={tot_cpu_fb}",
                            file=sys.stderr, flush=True,
                        )
                        ordered = [existing[i] for i in sorted(existing.keys())]
                        out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n", encoding="utf-8")
            finally:
                lib.qwen4_destroy(eng)

    records = [existing[idx] for idx, _, _ in rows if idx in existing]
    evaluated = asyncio.run(
        eval_all_records(records, rows_by_idx, args.judge_model, args.judge_concurrency, not args.no_llm_eval)
    )
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in evaluated) + "\n", encoding="utf-8")
    tag = f"{Path(args.model_dir).name} effort={args.effort} T={args.temperature} mtp={args.mtp_k} judge={args.judge_model}"
    print_summary(evaluated, rows_by_idx, tag)


if __name__ == "__main__":
    main()

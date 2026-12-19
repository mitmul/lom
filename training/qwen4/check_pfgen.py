#!/usr/bin/env python3
"""
Official pfgen-bench verification runner for LOM (engine/qwen4).
Loads this repo's engine/qwen4/libqwen4_metal.dylib and engine/qwen4/qwen4_kernels.metal,
and supports both qwen4_generate (classic M=1/MTP) and qwen4_generate_stream
(pipelined GPU-sampler + GPU-filtered MTP path with 2-level shared prefix cache).
"""
import argparse
import ctypes
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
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


class Qwen4GenStats(ctypes.Structure):
    _fields_ = [
        ("prefill_sec", ctypes.c_double),
        ("decode_sec", ctypes.c_double),
        ("prompt_tokens", ctypes.c_int),
        ("decode_tokens", ctypes.c_int),
        ("mtp_rounds", ctypes.c_int),
        ("mtp_drafted", ctypes.c_int),
        ("mtp_accepted", ctypes.c_int),
    ]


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
    lib.qwen4_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.qwen4_prefill.restype = ctypes.POINTER(ctypes.c_float)
    lib.qwen4_save_state.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.qwen4_save_state.restype = ctypes.c_int
    lib.qwen4_restore_state.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.qwen4_restore_state.restype = ctypes.c_int
    lib.qwen4_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(Qwen4GenStats),
    ]
    lib.qwen4_generate.restype = ctypes.c_int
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


def find_common_prefix(seqs: list[list[int]]) -> list[int]:
    if len(seqs) < 2:
        return []
    min_len = min(len(s) for s in seqs)
    probe_len = max(1, min_len - 64)
    counts = Counter(tuple(s[:probe_len]) for s in seqs)
    best_pref, best_cnt = counts.most_common(1)[0]
    if best_cnt < 5:
        return []
    cluster = [s for s in seqs if tuple(s[:probe_len]) == best_pref]
    lcp = probe_len
    cmin = min(len(s) for s in cluster)
    while lcp < cmin and all(s[lcp] == cluster[0][lcp] for s in cluster):
        lcp += 1
    lcp = max(0, min(lcp, cmin - 4))
    return cluster[0][:lcp]


class MetalCallback:
    def __init__(
        self,
        model_dir: str,
        raw_model_dir: str,
        engine_dir: str,
        api: str = "stream",
        mtp_k: int = 0,
        reasoning_effort: str = "off",
        max_seq: int = 4096,
    ):
        from qwen4_tokenizer import Qwen4FastTokenizer

        self.lib, shader_path = load_lib(engine_dir)
        self.tok = Qwen4FastTokenizer(raw_model_dir)
        t0 = time.perf_counter()
        self.eng = self.lib.qwen4_create(model_dir.encode(), shader_path.encode(), max_seq)
        if not self.eng:
            raise RuntimeError("Failed to create Qwen4 Metal engine!")
        print(f"[Metal] Engine ready in {time.perf_counter() - t0:.2f}s (api={api}, mtp_k={mtp_k}, model_dir={model_dir})", file=sys.stderr)
        self.api = api
        self.mtp_k = mtp_k
        self.reasoning_effort = reasoning_effort
        self.total_prefill_toks = 0
        self.total_prefill_sec = 0.0
        self.total_decode_toks = 0
        self.total_decode_sec = 0.0
        self.total_decode_gpu_sec = 0.0
        self.total_cpu_fallbacks = 0
        self.total_mtp_drafted = 0
        self.total_mtp_accepted = 0
        self.cache_hits = 0
        self.cache_misses = 0

        self.base_stop_ids = [self.tok.eos_id, self.tok.eot_id]
        nn_ids = self.tok.encode("\n\n")
        self.double_nl_id = nn_ids[0] if len(nn_ids) == 1 else -1

    def close(self):
        if self.eng:
            self.lib.qwen4_destroy(self.eng)
            self.eng = None

    def _encode_task(self, task: dict, mode: str) -> list[int]:
        if mode == "completion":
            return self.tok.encode(task["prompt"])
        elif mode == "chat":
            return self.tok.apply_chat_template(
                [
                    {"role": "system", "content": task["system_prompt"]},
                    {"role": "user", "content": task["user_prompt"]},
                ],
                add_generation_prompt=True,
                reasoning_effort=self.reasoning_effort,
            )
        elif mode == "qa":
            return self.tok.apply_chat_template(
                [{"role": "user", "content": task["prompt"]}],
                add_generation_prompt=True,
                reasoning_effort=self.reasoning_effort,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def __call__(self, tasks: list[dict], params: dict):
        mode = params["mode"]
        temp = float(params.get("temperature", 1.0))
        top_p = float(params.get("top_p", 0.98))
        top_k = int(params.get("top_k", 0))
        max_tokens = int(params.get("max_tokens", 300))
        stops = list(params.get("stop", []))

        stop_id_list = list(self.base_stop_ids)
        if mode == "completion" and "\n\n" in stops and self.double_nl_id >= 0:
            stop_id_list.append(self.double_nl_id)
        stop_arr = np.array(stop_id_list, dtype=np.int32)

        all_ids = [self._encode_task(t, mode) for t in tasks]

        shared_prefix = find_common_prefix(all_ids) if (self.mtp_k == 0 and len(all_ids) >= 5) else []
        half_prefix = shared_prefix[:len(shared_prefix) // 2] if len(shared_prefix) >= 256 else []
        has_cache0 = has_cache1 = False
        if len(half_prefix) >= 128:
            self.lib.qwen4_reset(self.eng)
            tp0 = time.perf_counter()
            hp_arr = np.array(half_prefix, dtype=np.int32)
            self.lib.qwen4_prefill(self.eng, hp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(hp_arr))
            self.lib.qwen4_save_state(self.eng, 1)
            has_cache1 = True
            rest_arr = np.array(shared_prefix[len(half_prefix):], dtype=np.int32)
            self.lib.qwen4_prefill(self.eng, rest_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(rest_arr))
            self.total_prefill_sec += time.perf_counter() - tp0
            self.total_prefill_toks += len(shared_prefix)
            self.lib.qwen4_save_state(self.eng, 0)
            has_cache0 = True
            print(f"[Metal] Cached 2-level shared prefix ({len(shared_prefix)} / {len(half_prefix)} tokens)", file=sys.stderr)
        elif len(shared_prefix) >= 64:
            self.lib.qwen4_reset(self.eng)
            sp_arr = np.array(shared_prefix, dtype=np.int32)
            tp0 = time.perf_counter()
            self.lib.qwen4_prefill(self.eng, sp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(sp_arr))
            self.total_prefill_sec += time.perf_counter() - tp0
            self.total_prefill_toks += len(sp_arr)
            self.lib.qwen4_save_state(self.eng, 0)
            has_cache0 = True
            print(f"[Metal] Cached shared prefix of {len(shared_prefix)} tokens", file=sys.stderr)

        out_buf = np.zeros(max_tokens + 4, dtype=np.int32)
        gen_stats = Qwen4GenStats()
        stream_stats = Qwen4StreamStats()

        for idx, (task, pids) in enumerate(zip(tasks, all_ids)):
            seed = int(task.get("seed", 42)) + idx * 1000003
            if has_cache0 and len(pids) > len(shared_prefix) and pids[:len(shared_prefix)] == shared_prefix:
                self.lib.qwen4_restore_state(self.eng, 0)
                run_ids = pids[len(shared_prefix):]
                self.cache_hits += 1
            elif has_cache1 and len(pids) > len(half_prefix) and pids[:len(half_prefix)] == half_prefix:
                self.lib.qwen4_restore_state(self.eng, 1)
                run_ids = pids[len(half_prefix):]
                self.cache_hits += 1
            else:
                self.lib.qwen4_reset(self.eng)
                run_ids = pids
                self.cache_misses += 1

            p_arr = np.array(run_ids, dtype=np.int32)
            if self.api == "generate":
                n = self.lib.qwen4_generate(
                    self.eng,
                    p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    len(p_arr),
                    max_tokens,
                    temp,
                    top_p,
                    top_k,
                    seed,
                    self.mtp_k,
                    stop_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    len(stop_arr),
                    out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    ctypes.byref(gen_stats),
                )
                self.total_prefill_toks += gen_stats.prompt_tokens
                self.total_prefill_sec += gen_stats.prefill_sec
                self.total_decode_toks += max(0, gen_stats.decode_tokens - 1)
                self.total_decode_sec += gen_stats.decode_sec
                self.total_mtp_drafted += gen_stats.mtp_drafted
                self.total_mtp_accepted += gen_stats.mtp_accepted
                gen_ids = [int(x) for x in out_buf[:n]]
            else:
                toks = []

                @TOKEN_CB_TYPE
                def on_tok(tid, elapsed, is_first, ctx):
                    toks.append(int(tid))

                self.lib.qwen4_generate_stream(
                    self.eng,
                    p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    len(p_arr),
                    max_tokens,
                    temp,
                    top_p,
                    top_k,
                    seed,
                    self.mtp_k,
                    stop_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    len(stop_arr),
                    None,
                    on_tok,
                    None,
                    ctypes.byref(stream_stats),
                )
                self.total_prefill_toks += stream_stats.prefill_tokens
                self.total_prefill_sec += stream_stats.prefill_sec
                self.total_decode_toks += max(0, stream_stats.decode_tokens - 1)
                self.total_decode_sec += stream_stats.decode_sec
                self.total_decode_gpu_sec += stream_stats.decode_gpu_sec
                self.total_cpu_fallbacks += stream_stats.cpu_fallbacks
                self.total_mtp_drafted += stream_stats.mtp_drafted
                self.total_mtp_accepted += stream_stats.mtp_accepted
                gen_ids = toks

            while gen_ids and gen_ids[-1] in self.base_stop_ids:
                gen_ids.pop()
            if mode == "completion" and self.double_nl_id >= 0 and gen_ids and gen_ids[-1] == self.double_nl_id:
                gen_ids.pop()

            text = self.tok.decode(gen_ids, skip_special_tokens=True)
            for st in stops:
                pos = text.find(st)
                if pos != -1:
                    text = text[:pos]
            yield text.strip()


def run_official_eval(pfgen_dir: str, result_dir: str, force: bool = True):
    trial_files = sorted(glob.glob(os.path.join(result_dir, "trial_*.jsonl")))
    if not trial_files:
        raise RuntimeError(f"No trial files found in {result_dir}")
    combined_path = os.path.join(result_dir, "trials.jsonl")
    lines = []
    for tf in trial_files:
        with open(tf, "r", encoding="utf-8") as f:
            lines.extend(f.readlines())
    lines.sort()
    with open(combined_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    cmd = [sys.executable, os.path.join(pfgen_dir, "pfgen_eval.py")]
    if force:
        cmd.append("--force")
    cmd.append(combined_path)
    subprocess.run(cmd, cwd=pfgen_dir, check=True)

    res_path = os.path.join(result_dir, "result.json")
    with open(res_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    flu = sum(res["scores"]["fluency"].values())
    tru = sum(res["scores"]["truthfulness"].values())
    hlp = res["scores"]["helpfulness"]
    valid_total = sum(qd.get("num_valid_trials", 0) for qd in res["questions"].values())
    expected_total = len(res["questions"]) * res["num_trials"]
    print("\n" + "=" * 72)
    print(f"OFFICIAL PFGEN-BENCH RESULT: {result_dir}")
    print(f"  Score       : {res['score']:.4f} ± {res['score_std']:.4f}  (trials={res['num_trials']}, valid={valid_total}/{expected_total})")
    print(f"  Length      : {res['length']:.1f} ± {res['length_std']:.1f} chars")
    print(f"  Fluency     : {flu:.4f}")
    print(f"  Truthfulness: {tru:.4f}")
    print(f"  Helpfulness : {hlp:.4f}")
    print("=" * 72)
    q_items = sorted(res["questions"].items(), key=lambda kv: kv[1]["score"])
    print("  Lowest 10 questions:")
    for qid, qd in q_items[:10]:
        qf = sum(qd["scores"]["fluency"].values())
        qt = sum(qd["scores"]["truthfulness"].values())
        qh = qd["scores"]["helpfulness"]
        print(f"    {qid} ({qd['score']:.3f} | len={qd['length']:5.1f} | F={qf:.3f} T={qt:.3f} H={qh:.3f}): {qd['question']}")
    return res


def main():
    parser = argparse.ArgumentParser(description="Official pfgen-bench evaluator for LOM (Qwen4)")
    parser.add_argument("--model-dir", default=os.environ.get("QWEN4_METAL_DIR", "./Qwen4-35B-A3B-metal-tuned-v4"))
    parser.add_argument("--raw-model-dir", default=os.environ.get("QWEN4_RAW_MODEL_DIR", ""),
                        help="Tokenizer directory (defaults to --model-dir if tokenizer files are present there)")
    parser.add_argument("--engine-dir", default=DEFAULT_ENGINE_DIR)
    parser.add_argument("--pfgen-dir", default=os.environ.get("PFGEN_BENCH_DIR", "./pfgen-bench"))
    parser.add_argument("--model-name", default="qwen4-35b-a3b-metal/v4-soup")
    parser.add_argument("--api", choices=["generate", "stream"], default="stream")
    parser.add_argument("--mode", choices=["completion", "qa", "chat"], default="completion")
    parser.add_argument("--num-trials", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.98)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--mtp-k", type=int, default=0)
    parser.add_argument("--reasoning-effort", default="off")
    parser.add_argument("--seed", default="")
    args = parser.parse_args()

    sys.path.insert(0, args.engine_dir)
    sys.path.insert(0, args.pfgen_dir)
    import pfgen

    raw_model_dir = args.raw_model_dir or args.model_dir
    cb = MetalCallback(
        args.model_dir,
        raw_model_dir=raw_model_dir,
        engine_dir=args.engine_dir,
        api=args.api,
        mtp_k=args.mtp_k,
        reasoning_effort=args.reasoning_effort,
    )
    t0 = time.perf_counter()
    try:
        pfgen.run_tasks(
            args.mode,
            cb,
            engine="lom-qwen4",
            model=args.model_name,
            num_trials=args.num_trials,
            seed=args.seed,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            ignore_failure=False,
        )
    finally:
        wall = time.perf_counter() - t0
        p_tps = cb.total_prefill_toks / max(cb.total_prefill_sec, 1e-6)
        d_tps = cb.total_decode_toks / max(cb.total_decode_sec, 1e-6)
        gpu_tps = cb.total_decode_toks / max(cb.total_decode_gpu_sec, 1e-6) if cb.total_decode_gpu_sec > 0 else 0.0
        extra = ""
        if cb.api == "stream":
            extra += f" | decode_gpu={gpu_tps:.2f} tok/s | cpu_fallbacks={cb.total_cpu_fallbacks}"
        if cb.total_mtp_drafted > 0:
            acc = 100.0 * cb.total_mtp_accepted / cb.total_mtp_drafted
            extra += f" | mtp_acc={cb.total_mtp_accepted}/{cb.total_mtp_drafted} ({acc:.1f}%)"
        print(
            f"\n[Metal Stats] api={cb.api} mtp_k={cb.mtp_k} wall={wall:.1f}s "
            f"| prefill={cb.total_prefill_toks} toks ({p_tps:.1f} tok/s) "
            f"| decode={cb.total_decode_toks} toks ({d_tps:.2f} tok/s){extra} "
            f"| prefix_cache hits={cb.cache_hits} misses={cb.cache_misses}",
            file=sys.stderr,
        )
        cb.close()

    model_res_root = os.path.join(args.pfgen_dir, "result", args.model_name)
    subdirs = sorted(glob.glob(os.path.join(model_res_root, "*")), key=os.path.getmtime)
    if subdirs:
        run_official_eval(args.pfgen_dir, subdirs[-1], force=True)


if __name__ == "__main__":
    main()

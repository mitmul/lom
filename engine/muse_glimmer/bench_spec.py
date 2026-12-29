#!/usr/bin/env python3
"""
End-to-end decode benchmark for LOM's `muse_glimmer` backend: M=1 pipelined decode vs speculative decode.

Every prompt runs once per mode, back to back, so slow drift in machine load (other GPU/CPU users) hits all
modes alike. Reports tokens/s, tokens per pass over the target and, for greedy runs, whether the speculative
output is token-identical to M=1.

  python engine/muse_glimmer/bench_spec.py --metal-dir ~/Models/Muse-Glimmer-1.5-30B-metal \
      --modes m1,pld,dflash --temps 0,1 --max-new 256 --json /tmp/out.json
"""
import argparse
import ctypes
import json
import os
import statistics
import subprocess
import time

from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
SHADER_PATH = os.path.join(HERE, "muse_glimmer_kernels.metal")
MODELS = os.path.expanduser("~/Models")

PROMPTS = {
    "code": ("low", "Write a Python module that implements an LRU cache with O(1) get/put, thread safety, "
                    "per-entry TTL, and a small pytest suite."),
    "code_edit": ("low", "Rewrite this function so that it streams the file instead of loading it, keep the behaviour "
                         "identical, and return the full code:\n```python\ndef top_words(path, n):\n    text = open(path).read()\n"
                         "    counts = {}\n    for w in text.lower().split():\n        w = w.strip('.,!?;:\"()')\n"
                         "        if not w:\n            continue\n        counts[w] = counts.get(w, 0) + 1\n"
                         "    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n    return items[:n]\n```"),
    "math": ("high", "A rectangle has perimeter 46 and its diagonal is 17. Find its area, then find all rectangles with "
                     "integer sides whose perimeter equals their area. Show the derivation."),
    "ja_explain": ("low", "Transformerの自己注意機構を、行列の形を示しながら日本語で丁寧に説明してください。"
                          "最後に計算量とKVキャッシュの役割もまとめてください。"),
    "en_essay": ("low", "Explain why the Roman Republic turned into an empire. Cover economic, military and "
                        "institutional causes in about 400 words."),
    "json_agent": ("low", "You are given a repository with files a.py, b.py and tests/test_a.py. Produce a JSON plan "
                          "(array of steps with fields id, tool, args, reason) to find why tests/test_a.py fails, fix it, "
                          "and verify. Use tools: read_file, grep, edit_file, run_tests. Return only JSON."),
}


class LomStreamStats(ctypes.Structure):
    _fields_ = [
        ("prefill_sec", ctypes.c_double), ("decode_sec", ctypes.c_double), ("decode_gpu_sec", ctypes.c_double),
        ("ttft_sec", ctypes.c_double), ("prefill_tokens", ctypes.c_int), ("decode_tokens", ctypes.c_int),
        ("mtp_rounds", ctypes.c_int), ("mtp_drafted", ctypes.c_int), ("mtp_accepted", ctypes.c_int),
        ("cpu_fallbacks", ctypes.c_int), ("stopped_by_cancel", ctypes.c_int),
    ]


TOK_CB = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_void_p)
MODE_K = {"m1": 0, "pld": -3, "dflash": 8}


def load_lib(path):
    lib = ctypes.CDLL(path)
    lib.muse_glimmer_create_ex.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p,
                                           ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.muse_glimmer_create_ex.restype = ctypes.c_void_p
    lib.muse_glimmer_destroy.argtypes = [ctypes.c_void_p]
    lib.muse_glimmer_reset.argtypes = [ctypes.c_void_p]
    lib.muse_glimmer_generate_stream_mm.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p, TOK_CB, ctypes.c_void_p,
        ctypes.POINTER(LomStreamStats)]
    lib.muse_glimmer_generate_stream_mm.restype = ctypes.c_int
    lib.muse_glimmer_profile_spec.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.muse_glimmer_has_drafter.argtypes = [ctypes.c_void_p]
    return lib


def machine_state():
    load = os.getloadavg()[0]
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    return {"load1": round(load, 2), "swap": swap}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal-dir", default=os.path.join(MODELS, "Muse-Glimmer-1.5-30B-metal"))
    ap.add_argument("--tok-dir", default=os.path.join(MODELS, "meta-models--Muse-Glimmer-1.5-30B"))
    ap.add_argument("--dylib", default=os.path.join(HERE, "libmuse_glimmer_metal.dylib"))
    ap.add_argument("--shader", default=SHADER_PATH)
    ap.add_argument("--modes", default="m1,dflash")
    ap.add_argument("--temps", default="0,1")
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--json", default="")
    ap.add_argument("--show", action="store_true", help="print generated text")
    ap.add_argument("--profile", type=int, default=0, metavar="N", help="only print pass costs, best and mean of N")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tok_dir)
    lib = load_lib(args.dylib)
    print(f"machine: {machine_state()}")
    t0 = time.perf_counter()
    eng = lib.muse_glimmer_create_ex(args.metal_dir.encode(), args.shader.encode(), args.ctx,
                                     b"/tmp/lom_cache_bench", 1, None, None)
    assert eng, "engine creation failed"
    print(f"engine ready in {time.perf_counter() - t0:.1f}s: {args.metal_dir}")

    if args.profile:
        lib.muse_glimmer_profile_spec(eng, args.profile)
        lib.muse_glimmer_destroy(eng)
        return

    stops = (ctypes.c_int * 2)(200008, 200001)
    modes = args.modes.split(",")
    if "dflash" in modes and not lib.muse_glimmer_has_drafter(eng):
        raise SystemExit("no draft model loaded: convert it with convert_dflash.py or check LOM_DFLASH_DIR")
    rows, mismatches = [], 0
    for temp in [float(t) for t in args.temps.split(",")]:
        for name in args.prompts.split(","):
            effort, text = PROMPTS[name]
            s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                        add_generation_prompt=True, reasoning_effort=effort,
                                        current_date="2026-12-23")  # the template inserts today's date by default
            ids = tok.encode(s, add_special_tokens=False)
            arr = (ctypes.c_int * len(ids))(*ids)
            for rep in range(args.repeats):
                ref = None
                for mode in modes:
                    out = []
                    cb = TOK_CB(lambda tid, el, first, ctx: out.append(tid))
                    st = LomStreamStats()
                    lib.muse_glimmer_reset(eng)
                    lib.muse_glimmer_generate_stream_mm(
                        eng, arr, len(ids), None, 0, args.max_new, temp, 0.95 if temp > 0 else 1.0,
                        64 if temp > 0 else 0, 42 + rep, MODE_K[mode], stops, 2, None, cb, None, ctypes.byref(st))
                    tps = (st.decode_tokens - 1) / st.decode_sec if st.decode_sec > 0 else 0.0
                    # target passes: speculative rounds plus the plain steps taken while drafting did not pay off
                    passes = max(st.decode_tokens - 1 - st.mtp_accepted, st.mtp_rounds, 1)
                    plain = passes - st.mtp_rounds if st.mtp_rounds else 0
                    tpp = (st.decode_tokens - 1) / passes
                    same = None
                    if temp == 0:
                        if ref is None:
                            ref = list(out)
                        else:
                            same = out == ref
                            mismatches += not same
                    rows.append(dict(mode=mode, temp=temp, prompt=name, rep=rep, n=st.decode_tokens, tps=tps,
                                     tok_per_pass=tpp, rounds=st.mtp_rounds, plain=plain, drafted=st.mtp_drafted,
                                     accepted=st.mtp_accepted, prefill_ms=st.prefill_sec * 1e3,
                                     gpu_frac=st.decode_gpu_sec / max(st.decode_sec, 1e-9), same_as_m1=same,
                                     load1=os.getloadavg()[0]))
                    r = rows[-1]
                    print(f"T={temp:g} {name:10s} {mode:7s} {tps:7.2f} tok/s  n={r['n']:4d}  tok/pass={tpp:5.2f}  plain={plain:3d}  "
                          f"acc={r['accepted']}/{r['drafted']}  same={same}  load={r['load1']:.1f}", flush=True)
                    if args.show:
                        print(tok.decode(out)[:600])

    print("\nsummary (median over prompts; total = all tokens / all seconds)")
    for temp in sorted({r["temp"] for r in rows}):
        base = None
        for mode in modes:
            sel = [r for r in rows if r["temp"] == temp and r["mode"] == mode]
            med = statistics.median(r["tps"] for r in sel)
            total = sum(r["n"] - 1 for r in sel) / sum((r["n"] - 1) / r["tps"] for r in sel if r["tps"] > 0)
            base = base or total
            print(f"  T={temp:g} {mode:7s} median={med:7.2f}  total={total:7.2f} tok/s  speedup={total / base:5.2f}x")
    print(f"greedy mismatches vs m1: {mismatches}")
    print(f"machine: {machine_state()}")
    if args.json:
        json.dump(rows, open(args.json, "w"), indent=1)
    lib.muse_glimmer_destroy(eng)


if __name__ == "__main__":
    main()

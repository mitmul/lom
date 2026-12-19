import ctypes
import os
import time
import numpy as np
from qwen4_tokenizer import Qwen4FastTokenizer

DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = "/Users/shunta/Models/Qwen4-35B-A3B-metal"
SHADER_PATH = os.path.join(DIR, "qwen4_kernels.metal")
LIB_PATH = os.path.join(DIR, "libqwen4_metal.dylib")


class Qwen4GenStats(ctypes.Structure):
    _fields_ = [
        ("prefill_sec", ctypes.c_double),
        ("decode_sec", ctypes.c_double),
        ("prefill_tokens", ctypes.c_int),
        ("decode_tokens", ctypes.c_int),
        ("mtp_rounds", ctypes.c_int),
        ("mtp_drafted", ctypes.c_int),
        ("mtp_accepted", ctypes.c_int),
    ]


def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    lib.qwen4_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.qwen4_create.restype = ctypes.c_void_p
    lib.qwen4_destroy.argtypes = [ctypes.c_void_p]
    lib.qwen4_reset.argtypes = [ctypes.c_void_p]
    lib.qwen4_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.qwen4_prefill.restype = ctypes.POINTER(ctypes.c_float)
    lib.qwen4_decode_one.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.qwen4_decode_one.restype = ctypes.POINTER(ctypes.c_float)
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
    lib.qwen4_debug_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.qwen4_debug_mtp.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    lib.qwen4_debug_mtp.restype = ctypes.POINTER(ctypes.c_float)
    lib.qwen4_benchmark_decode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.qwen4_profile_breakdown.argtypes = [ctypes.c_void_p, ctypes.c_int]
    return lib


def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    lib = load_lib()
    t0 = time.time()
    eng = lib.qwen4_create(MODEL_DIR.encode(), SHADER_PATH.encode(), 4096)
    assert eng, "Failed to create Qwen4Engine"
    print(f"Engine created in {time.time() - t0:.2f}s (zero-copy mmap + Metal shader compile!)")

    tok = Qwen4FastTokenizer()
    ref = np.load("/tmp/qwen4_ref.npz")
    prompt_ids = ref["prompt_ids"].astype(np.int32)
    next_tok = int(ref["next_tok"][0])

    # 1. Layer-by-layer verification on prefill!
    l0 = np.zeros(8192, dtype=np.float32)
    l1 = np.zeros(8192, dtype=np.float32)
    l3 = np.zeros(8192, dtype=np.float32)
    l39 = np.zeros(8192, dtype=np.float32)
    fh = np.zeros(2048, dtype=np.float32)
    logits = np.zeros(248320, dtype=np.float32)

    lib.qwen4_reset(eng)
    lib.qwen4_debug_step(
        eng,
        prompt_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        len(prompt_ids),
        l0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        l1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        l3.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        l39.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    print("\n=== PREFILL VERIFICATION vs EXACT BF16/FP32 REFERENCE ===")
    print(f"  Layer 0  cos_sim: {cos_sim(l0, ref['prefill_l0'][-1]):.6f}")
    print(f"  Layer 1  cos_sim: {cos_sim(l1, ref['prefill_l1'][-1]):.6f}  (includes PLE n-gram!)")
    print(f"  Layer 3  cos_sim: {cos_sim(l3, ref['prefill_l3'][-1]):.6f}  (includes QSA full attn!)")
    print(f"  Layer 39 cos_sim: {cos_sim(l39, ref['prefill_l39'][-1]):.6f}")
    print(f"  Final H  cos_sim: {cos_sim(fh, ref['prefill_final_h'][-1]):.6f}")
    print(f"  Logits   cos_sim: {cos_sim(logits, ref['prefill_logits']):.6f}")
    top5 = np.argsort(-logits)[:5]
    print("  Metal Top-5:", [(int(t), round(float(logits[t]), 3), tok.decode([int(t)])) for t in top5])
    ref_top5 = np.argsort(-ref["prefill_logits"])[:5]
    print("  Ref   Top-5:", [(int(t), round(float(ref['prefill_logits'][t]), 3), tok.decode([int(t)])) for t in ref_top5])

    # 2. MTP verification!
    mtp_ids = np.array(list(prompt_ids[1:]) + [next_tok], dtype=np.int32)
    mtp_ptr = lib.qwen4_debug_mtp(
        eng,
        mtp_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        len(mtp_ids),
        1,
    )
    mtp_logits = np.ctypeslib.as_array(mtp_ptr, shape=(248320,)).copy()
    print(f"\n  MTP Logits cos_sim: {cos_sim(mtp_logits, ref['mtp_logits']):.6f}")
    mtop5 = np.argsort(-mtp_logits)[:5]
    print("  Metal MTP Top-5:", [(int(t), round(float(mtp_logits[t]), 3), tok.decode([int(t)])) for t in mtop5])

    # 3. Cached decode step 1 verification!
    nt_arr = np.array([next_tok], dtype=np.int32)
    lib.qwen4_debug_step(
        eng,
        nt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        1,
        l0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        l1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        l3.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        l39.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    print("\n=== DECODE STEP 1 VERIFICATION vs EXACT BF16/FP32 REFERENCE ===")
    print(f"  Layer 0  cos_sim: {cos_sim(l0, ref['dec1_l0'][-1]):.6f}")
    print(f"  Layer 1  cos_sim: {cos_sim(l1, ref['dec1_l1'][-1]):.6f}")
    print(f"  Layer 3  cos_sim: {cos_sim(l3, ref['dec1_l3'][-1]):.6f}")
    print(f"  Layer 39 cos_sim: {cos_sim(l39, ref['dec1_l39'][-1]):.6f}")
    print(f"  Final H  cos_sim: {cos_sim(fh, ref['dec1_final_h'][-1]):.6f}")
    print(f"  Logits   cos_sim: {cos_sim(logits, ref['dec1_logits']):.6f}")
    top5 = np.argsort(-logits)[:5]
    print("  Metal Top-5:", [(int(t), round(float(logits[t]), 3), tok.decode([int(t)])) for t in top5])
    ref_top5 = np.argsort(-ref["dec1_logits"])[:5]
    print("  Ref   Top-5:", [(int(t), round(float(ref['dec1_logits'][t]), 3), tok.decode([int(t)])) for t in ref_top5])

    # 4. End-to-end greedy generation test (MTP=0 vs MTP=3/4 exact match!)
    print("\n=== END-TO-END GENERATION & SPEED BENCHMARK ===")
    chat_prompt = tok.apply_chat_template(
        [{"role": "user", "content": "時計の長針と短針が1日に重なる回数は？100字程度で簡潔に答えてください。"}],
        reasoning_effort="off",
    )
    p_arr = np.array(chat_prompt, dtype=np.int32)
    stop_ids = np.array([tok.eos_id, tok.eot_id], dtype=np.int32)

    out_ref = None
    for mtp_k in [0, 1, 2, 3]:
        lib.qwen4_reset(eng)
        out = np.zeros(128, dtype=np.int32)
        stats = Qwen4GenStats()
        n = lib.qwen4_generate(
            eng,
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(p_arr),
            128,
            0.0, 1.0, 0, 42,
            mtp_k,
            stop_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(stop_ids),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ctypes.byref(stats),
        )
        gen_ids = out[:n].tolist()
        if out_ref is None:
            out_ref = gen_ids
            match_str = "(baseline)"
        else:
            match_str = "EXACT MATCH!" if gen_ids == out_ref else f"DIFF (len {len(gen_ids)} vs {len(out_ref)})"
        acc_str = f"acc={stats.mtp_accepted}/{stats.mtp_drafted} ({100*stats.mtp_accepted/max(stats.mtp_drafted,1):.1f}%), {(stats.decode_tokens-1)/max(stats.mtp_rounds,1):.2f} tok/rnd" if mtp_k > 0 else ""
        dec_tps = (stats.decode_tokens - 1) / max(stats.decode_sec, 1e-6)
        pre_tps = stats.prefill_tokens / max(stats.prefill_sec, 1e-6)
        print(f"  mtp_k={mtp_k}: {n} toks | prefill={pre_tps:.1f} tok/s | decode={dec_tps:.2f} tok/s | {match_str} {acc_str}")
        if mtp_k in (0, 2):
            print(f"  Output (mtp_k={mtp_k}):", tok.decode(gen_ids, skip_special_tokens=True))

    # 5. Pure single-token decode benchmark & 1024-token prefill benchmark
    print("\n=== RAW HARDWARE SPEED BENCHMARKS ===")
    lib.qwen4_benchmark_decode(eng, 20, 100)
    lib.qwen4_profile_breakdown(eng, 30)

    # 1024-token prefill
    p1024 = np.tile(p_arr, (1024 // len(p_arr)) + 1)[:1024].astype(np.int32)
    lib.qwen4_reset(eng)
    t0 = time.time()
    lib.qwen4_prefill(eng, p1024.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), 1024)
    dt = time.time() - t0
    print(f"Prefill 1024 tokens: {dt*1e3:.1f} ms -> {1024.0/dt:.1f} tok/s")

    lib.qwen4_destroy(eng)


if __name__ == "__main__":
    main()

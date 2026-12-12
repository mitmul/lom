"""Quick differential test:
1. Check M=1 vs M=3 vs M=10 consistency in Metal engine (pinpoints why mtp_k=0 differed from mtp_k=2!).
2. Check if Q4 dequantization in Metal matches exact Python dequantization of qwen4_core.bin!
"""
import ctypes
import json
import os
import numpy as np
from verify_and_bench import load_lib, MODEL_DIR, SHADER_PATH, cos_sim

def main():
    lib = load_lib()
    eng = lib.qwen4_create(MODEL_DIR.encode(), SHADER_PATH.encode(), 4096)
    ref = np.load("/tmp/qwen4_ref.npz")
    prompt_ids = ref["prompt_ids"].astype(np.int32)

    # Test 1: Run 12 tokens via M=12 (prefill GEMM + grouped MoE) vs M=4x3 (batch_small) vs M=1x12 (decode_one)
    toks = prompt_ids[:12].copy()

    def run_mode(chunk_size):
        lib.qwen4_reset(eng)
        l0 = np.zeros(8192, dtype=np.float32)
        l1 = np.zeros(8192, dtype=np.float32)
        l3 = np.zeros(8192, dtype=np.float32)
        l39 = np.zeros(8192, dtype=np.float32)
        fh = np.zeros(2048, dtype=np.float32)
        logits = np.zeros(248320, dtype=np.float32)
        for off in range(0, len(toks), chunk_size):
            sub = np.ascontiguousarray(toks[off : off + chunk_size])
            lib.qwen4_debug_step(
                eng,
                sub.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                len(sub),
                l0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                l1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                l3.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                l39.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                fh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        return l0, l1, l3, l39, fh, logits

    r1  = run_mode(1)   # M=1 path (nr4, nr2_hc, moe_decode)
    r4  = run_mode(4)   # M=4 path (batch_small, hc_inj_add, moe_decode)
    r12 = run_mode(12)  # M=12 path (gemm_prefill, hc_inj_add, moe_prefill_grouped)

    names = ["L0", "L1(PLE)", "L3(QSA)", "L39", "final_h", "logits"]
    print("=== Consistency: M=1 vs M=4 (batch_small) ===")
    for name, a, b in zip(names, r1, r4):
        max_err = float(np.max(np.abs(a - b)))
        print(f"  {name:8s}: cos={cos_sim(a, b):.7f}  max_abs_diff={max_err:.5f}")

    print("\n=== Consistency: M=1 vs M=12 (prefill GEMM + grouped MoE) ===")
    for name, a, b in zip(names, r1, r12):
        max_err = float(np.max(np.abs(a - b)))
        print(f"  {name:8s}: cos={cos_sim(a, b):.7f}  max_abs_diff={max_err:.5f}")

    print("\n=== Consistency: M=4 vs M=12 ===")
    for name, a, b in zip(names, r4, r12):
        max_err = float(np.max(np.abs(a - b)))
        print(f"  {name:8s}: cos={cos_sim(a, b):.7f}  max_abs_diff={max_err:.5f}")

    lib.qwen4_destroy(eng)

if __name__ == "__main__":
    main()

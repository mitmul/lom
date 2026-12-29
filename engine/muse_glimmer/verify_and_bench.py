#!/usr/bin/env python3
"""
Comprehensive Numerical Parity & Apple M1 Max Hardware-Limit Benchmark
for LOM's `muse_glimmer` Metal Engine (Muse-Glimmer-1.5-30B, Q8_sym_g64 amax).

Tests:
  1. Exact Text Logits Parity vs BF16 Reference (CosSim, KL, Top-5)
  2. Prefill vs Token-by-Token M=1 Decode Consistency (verifies HMMA GEMM == Q8 GEMV & Prefill Attn == GQA-16 Decode Attn)
  3. Split-KV (>256) & Sliding Window (>2048) Attention Correctness
  4. State Snapshot Save/Restore Bit-Exactness
  5. 50-Layer Metal Vision Encoder Parity vs BF16 Reference (incl. multi-window 32x32 + use_ij_pos_encoding!)
  6. Per-Component M1 Max DRAM Bandwidth Breakdown + Sync vs Pipelined + Prefill + Lossless PLD Benchmarks
  7. Live Coherent Reasoning & Coding Generation Sanity Check
"""
import argparse
import ctypes
import json
import math
import os
import struct
import time
import numpy as np
import mlx.core as mx
from transformers import AutoTokenizer
from convert_weights import resolve_input_source

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DYLIB_PATH = os.path.join(REPO_ROOT, "engine/muse_glimmer/libmuse_glimmer_metal.dylib")
SHADER_PATH = os.path.join(REPO_ROOT, "engine/muse_glimmer/muse_glimmer_kernels.metal")
SRC_BF16 = "/Users/shunta/Models/meta-models--Muse-Glimmer-1.5-30B"
METAL_DIR = "/Users/shunta/Models/Muse-Glimmer-1.5-30B-metal"
VOCAB = 202048
HIDDEN = 6656


class LomStreamStats(ctypes.Structure):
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


class LomBenchResult(ctypes.Structure):
    _fields_ = [
        ("wall_ms_per_tok", ctypes.c_double),
        ("gpu_ms_per_tok", ctypes.c_double),
        ("wall_tps", ctypes.c_double),
        ("gpu_tps", ctypes.c_double),
        ("eff_bw_gbs", ctypes.c_double),
        ("pct_of_ceiling", ctypes.c_double),
        ("pipelined_wall_tps", ctypes.c_double),
        ("pipelined_gpu_tps", ctypes.c_double),
        ("pipelined_bw_gbs", ctypes.c_double),
    ]


class LomImageInput(ctypes.Structure):
    _fields_ = [
        ("rgb_data", ctypes.POINTER(ctypes.c_uint8)),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("max_pixels", ctypes.c_int),
    ]


TOK_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_void_p)


def load_lib():
    lib = ctypes.CDLL(DYLIB_PATH)
    lib.muse_glimmer_create_ex.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib.muse_glimmer_create_ex.restype = ctypes.c_void_p
    lib.muse_glimmer_destroy.argtypes = [ctypes.c_void_p]
    lib.muse_glimmer_reset.argtypes = [ctypes.c_void_p]
    lib.muse_glimmer_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.muse_glimmer_prefill.restype = ctypes.POINTER(ctypes.c_float)
    lib.muse_glimmer_decode_one.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.muse_glimmer_decode_one.restype = ctypes.POINTER(ctypes.c_float)
    lib.muse_glimmer_save_state.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.muse_glimmer_restore_state.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.muse_glimmer_generate_stream_mm.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p,
        TOK_CB_TYPE, ctypes.c_void_p, ctypes.POINTER(LomStreamStats)
    ]
    lib.muse_glimmer_generate_stream_mm.restype = ctypes.c_int
    lib.muse_glimmer_run_quick_bench.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(LomBenchResult)]
    lib.muse_glimmer_profile_breakdown.argtypes = [ctypes.c_void_p]
    lib.muse_glimmer_get_gpu_allocated_bytes.argtypes = [ctypes.c_void_p]
    lib.muse_glimmer_get_gpu_allocated_bytes.restype = ctypes.c_uint64
    lib.muse_glimmer_get_gpu_recommended_max_bytes.argtypes = [ctypes.c_void_p]
    lib.muse_glimmer_get_gpu_recommended_max_bytes.restype = ctypes.c_uint64
    lib.muse_glimmer_load_vision.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.muse_glimmer_load_vision.restype = ctypes.c_int
    lib.muse_glimmer_vision_calc_grid.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
    ]
    lib.muse_glimmer_encode_image.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(LomImageInput),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int
    ]
    lib.muse_glimmer_encode_image.restype = ctypes.c_int
    return lib


class Bf16Reader:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.wm = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
        self.hdrs = {}

    def load_f32_mx(self, name):
        fn = self.wm[name]
        p = f"{self.model_dir}/{fn}"
        if p not in self.hdrs:
            with open(p, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                self.hdrs[p] = (8 + hl, json.loads(f.read(hl)))
        base, h = self.hdrs[p]
        info = h[name]
        s, e = info["data_offsets"]
        with open(p, "rb") as f:
            f.seek(base + s)
            raw = f.read(e - s)
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(info["shape"])
        return (mx.array(u16).astype(mx.uint32) << 16).view(mx.float32)


def compute_bf16_ref_last_logits(ids, ref_src=SRC_BF16):
    reader = resolve_input_source(ref_src)
    cfg = reader.config
    S = len(ids)

    def rms_norm(x, w=None, eps=1e-5):
        xf = x.astype(mx.float32)
        y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
        if w is not None:
            y = y * w.astype(mx.float32)
        return y

    inv_freq = 1.0 / (500000.0 ** (mx.arange(0, 128, 2, dtype=mx.float32) / 128.0))
    pos = mx.arange(S, dtype=mx.float32)
    emb_f = mx.concatenate([pos[:, None] * inv_freq[None, :], pos[:, None] * inv_freq[None, :]], axis=-1)
    cos, sin = mx.cos(emb_f)[None, :, :], mx.sin(emb_f)[None, :, :]

    def apply_rope(x):
        return x * cos + mx.concatenate([-x[..., 64:], x[..., :64]], axis=-1) * sin

    causal = mx.triu(mx.full((S, S), -1e9, dtype=mx.float32), k=1)

    emb_w = reader.load_embed()
    x = rms_norm(emb_w[mx.array(ids)], None, 1e-5)
    mx.eval(x)
    del emb_w

    for l in range(52):
        w_in, w_pa, w_pf, w_pff = reader.load_layer_norms_centered(l)
        lw = reader.load_layer_weights(l)
        w_q, w_k, w_v, w_g, w_o = lw["q"], lw["k"], lw["v"], lw["g"], lw["o"]
        w_mg, w_mu, w_md = lw["mg"], lw["mu"], lw["md"]

        res = x
        hn = rms_norm(x, w_in, 1e-5)
        q = (hn @ w_q.T).reshape(S, 32, 128).transpose(1, 0, 2)
        k = (hn @ w_k.T).reshape(S, 2, 128).transpose(1, 0, 2)
        v = (hn @ w_v.T).reshape(S, 2, 128).transpose(1, 0, 2)
        gate = hn @ w_g.T
        q = rms_norm(q, None, 1e-5) * 3.87
        k = rms_norm(k, None, 1e-5)
        if cfg["layer_rope_theta"][l] != 0:
            q, k = apply_rope(q), apply_rope(k)
        kr, vr = mx.repeat(k, 16, axis=0), mx.repeat(v, 16, axis=0)
        ao = (mx.softmax((q @ kr.transpose(0, 2, 1)) * (128.0 ** -0.5) + causal, axis=-1) @ vr).transpose(1, 0, 2).reshape(S, 4096)
        ao = (ao * mx.sigmoid(gate)) @ w_o.T
        x = res + rms_norm(ao, w_pa, 1e-8)

        res = x
        hn2 = rms_norm(x, w_pf, 1e-5)
        ga = hn2 @ w_mg.T
        ua = hn2 @ w_mu.T
        mo = ((ga * mx.sigmoid(ga)) * ua) @ w_md.T
        x = (res + rms_norm(mo, w_pff, 1e-8)).astype(mx.bfloat16).astype(mx.float32)
        mx.eval(x)
        del lw, w_q, w_k, w_v, w_g, w_o, w_mg, w_mu, w_md
        mx.clear_cache()

    w_fn = reader.load_final_norm()
    w_lm = reader.load_lm_head()
    last_h = rms_norm(x[-1:], w_fn, 1e-5)
    lg = (last_h @ w_lm.T)[0]
    lg = 20.0 * mx.tanh(lg * (0.19611613513818404 / 20.0))
    mx.eval(lg)
    return np.array(lg, dtype=np.float32)


def compute_bf16_ref_vision(rgb_u8: np.ndarray):
    """Exact BF16/FP32 MLX reference of Muse-Glimmer-1.5 50-layer ViT-G/14 + Adapter + Projection."""
    reader = Bf16Reader(SRC_BF16)
    cfg = json.load(open(f"{SRC_BF16}/config.json"))
    vcfg = cfg["vision_config"]
    H, W, _ = rgb_u8.shape
    assert H % 28 == 0 and W % 28 == 0
    gh, gw = H // 14, W // 14
    N = gh * gw

    # Normalize (x/255 - 0.5)/0.5
    img = (rgb_u8.astype(np.float32) * (2.0 / 255.0) - 1.0)  # [H, W, 3]
    # Patchify: [gh, gw, T=2, C=3, 14, 14]
    img_chw = img.transpose(2, 0, 1).reshape(3, gh, 14, gw, 14).transpose(1, 3, 0, 2, 4)  # [gh, gw, 3, 14, 14]
    patches = np.broadcast_to(img_chw[:, :, None, :, :, :], (gh, gw, 2, 3, 14, 14)).reshape(N, 1176)
    x = mx.array(patches)

    # Patch embed
    pw = reader.load_f32_mx("model.vision_tower.patch_embedder.patch_embedding.weight")
    x = x @ pw.T  # [N, 1536]

    # Bilinear pos_embed with use_ij_pos_encoding=True, align_corners=False, padding="zeros"
    pos_tbl = np.array(reader.load_f32_mx("model.vision_tower.patch_embedder.position_embedding_table.weight")).reshape(32, 32, 1536)
    pos_out = np.zeros((N, 1536), dtype=np.float32)
    for r in range(gh):
        hc = (r + 0.5) * (32.0 / gh) - 0.5
        h0 = int(math.floor(hc)); h1 = h0 + 1; dh = hc - h0
        for c in range(gw):
            wc = (c + 0.5) * (32.0 / gw) - 0.5
            w0 = int(math.floor(wc)); w1 = w0 + 1; dw = wc - w0
            acc = np.zeros(1536, dtype=np.float32)
            for hh, wh in ((h0, 1.0 - dh), (h1, dh)):
                if 0 <= hh < 32:
                    for ww, w_w in ((w0, 1.0 - dw), (w1, dw)):
                        if 0 <= ww < 32:
                            acc += (wh * w_w) * pos_tbl[hh, ww]
            pos_out[r * gw + c] = acc
    x = x + mx.array(pos_out)

    def layer_norm(t, w, b, eps=1e-5):
        m = mx.mean(t, axis=-1, keepdims=True)
        v = mx.mean((t - m) ** 2, axis=-1, keepdims=True)
        return (t - m) * mx.rsqrt(v + eps) * w + b

    def gelu_exact(t):
        return 0.5 * t * (1.0 + mx.erf(t * (1.0 / math.sqrt(2.0))))

    x = layer_norm(x, reader.load_f32_mx("model.vision_tower.ln_pre.weight"), reader.load_f32_mx("model.vision_tower.ln_pre.bias"))

    # Window reorder (32x32)
    win_idx = []
    segs = []
    for wh in range(0, gh, 32):
        for ww in range(0, gw, 32):
            s0 = len(win_idx)
            for r in range(wh, min(gh, wh + 32)):
                for c in range(ww, min(gw, ww + 32)):
                    win_idx.append(r * gw + c)
            segs.append((s0, len(win_idx)))
    win_idx_np = np.array(win_idx, dtype=np.int32)
    rev_idx_np = np.argsort(win_idx_np).astype(np.int32)

    # 2D axial RoPE: (col+1, row+1)
    inv_f = 1.0 / (10000.0 ** (np.arange(0, 48, 2, dtype=np.float32) / 48.0))
    rows_w = (win_idx_np // gw).astype(np.float32) + 1.0
    cols_w = (win_idx_np % gw).astype(np.float32) + 1.0
    freqs = np.concatenate([np.outer(cols_w, inv_f), np.outer(rows_w, inv_f)], axis=-1)  # [N, 48]
    freqs = np.concatenate([freqs, freqs], axis=-1)  # [N, 96]
    cos_v = mx.array(np.cos(freqs))[:, None, :]  # [N, 1, 96]
    sin_v = mx.array(np.sin(freqs))[:, None, :]

    x = x[mx.array(win_idx_np)]
    for l in range(50):
        p = f"model.vision_tower.layers.{l}"
        h = layer_norm(x, reader.load_f32_mx(f"{p}.norm1.weight"), reader.load_f32_mx(f"{p}.norm1.bias"))
        q = (h @ reader.load_f32_mx(f"{p}.attn.q_proj.weight").T + reader.load_f32_mx(f"{p}.attn.q_proj.bias")).reshape(N, 16, 96)
        k = (h @ reader.load_f32_mx(f"{p}.attn.k_proj.weight").T + reader.load_f32_mx(f"{p}.attn.k_proj.bias")).reshape(N, 16, 96)
        v = (h @ reader.load_f32_mx(f"{p}.attn.v_proj.weight").T + reader.load_f32_mx(f"{p}.attn.v_proj.bias")).reshape(N, 16, 96)
        q = q * cos_v + mx.concatenate([-q[..., 48:], q[..., :48]], axis=-1) * sin_v
        k = k * cos_v + mx.concatenate([-k[..., 48:], k[..., :48]], axis=-1) * sin_v
        q, k, v = q.transpose(1, 0, 2), k.transpose(1, 0, 2), v.transpose(1, 0, 2)
        if vcfg["layer_types"][l] == "full_attention":
            ao = (mx.softmax((q @ k.transpose(0, 2, 1)) * (96.0 ** -0.5), axis=-1) @ v).transpose(1, 0, 2).reshape(N, 1536)
        else:
            outs = []
            for s0, s1 in segs:
                qs, ks, vs = q[:, s0:s1, :], k[:, s0:s1, :], v[:, s0:s1, :]
                outs.append((mx.softmax((qs @ ks.transpose(0, 2, 1)) * (96.0 ** -0.5), axis=-1) @ vs).transpose(1, 0, 2).reshape(s1 - s0, 1536))
            ao = mx.concatenate(outs, axis=0)
        x = x + (ao @ reader.load_f32_mx(f"{p}.attn.proj.weight").T + reader.load_f32_mx(f"{p}.attn.proj.bias"))
        h2 = layer_norm(x, reader.load_f32_mx(f"{p}.norm2.weight"), reader.load_f32_mx(f"{p}.norm2.bias"))
        m1 = gelu_exact(h2 @ reader.load_f32_mx(f"{p}.mlp.fc1.weight").T + reader.load_f32_mx(f"{p}.mlp.fc1.bias"))
        x = x + (m1 @ reader.load_f32_mx(f"{p}.mlp.fc2.weight").T + reader.load_f32_mx(f"{p}.mlp.fc2.bias"))
        mx.eval(x)
        mx.clear_cache()

    x = x[mx.array(rev_idx_np)]
    x = layer_norm(x, reader.load_f32_mx("model.vision_tower.ln_post.weight"), reader.load_f32_mx("model.vision_tower.ln_post.bias"))
    # Pixel shuffle: [gh//2, 2, gw//2, 2, 1536] -> permute(0,2,1,3,4) -> [N/4, 4, 1536] -> permute(0,2,1) -> [N/4, 6144]
    x = x.reshape(gh // 2, 2, gw // 2, 2, 1536).transpose(0, 2, 1, 3, 4).reshape(-1, 4, 1536).transpose(0, 2, 1).reshape(-1, 6144)
    x = gelu_exact(x @ reader.load_f32_mx("model.vision_adapter.fc1.weight").T)
    x = gelu_exact(x @ reader.load_f32_mx("model.vision_adapter.fc2.weight").T)
    x = x @ reader.load_f32_mx("model.vision_projection.weight").T
    x = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5)
    mx.eval(x)
    return np.array(x, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal-dir", default=METAL_DIR)
    ap.add_argument("--ref-src", default=SRC_BF16)
    ap.add_argument("--tok-dir", default=SRC_BF16)
    ap.add_argument("--skip-vision", action="store_true")
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(args.metal_dir, "manifest.json")))
    model_name = manifest.get("model_name", "Muse-Glimmer-1.5-30B")
    quant_scheme = manifest.get("quant_scheme", "q8_sym_g64_amax")
    active_gb = manifest.get("active_bytes_per_tok", 27.343e9) / 1e9
    is_q4 = "q4" in quant_scheme.lower()

    tok = AutoTokenizer.from_pretrained(args.tok_dir)
    lib = load_lib()

    print(f"1. Initializing {model_name} ({quant_scheme}) Metal Engine from {args.metal_dir}...")
    t0 = time.perf_counter()
    eng = lib.muse_glimmer_create_ex(args.metal_dir.encode(), SHADER_PATH.encode(), 16384, b"/tmp/lom_cache_test", 1, None, None)
    assert eng, "Failed to create MuseGlimmerEngine!"
    load_s = time.perf_counter() - t0
    alloc_gb = lib.muse_glimmer_get_gpu_allocated_bytes(eng) / 1e9
    max_gb = lib.muse_glimmer_get_gpu_recommended_max_bytes(eng) / 1e9
    print(f"   Engine ready in {load_s:.2f}s | GPU Allocated: {alloc_gb:.2f} / {max_gb:.2f} GB")

    # Test 1: Exact Text Parity vs BF16 Reference
    print("\n2. Text Numerical Parity vs Exact 52-Layer BF16 Reference...")
    msgs = [{"role": "user", "content": "Write a Python function to compute the nth Fibonacci number."}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
    ids = tok.encode(prompt, add_special_tokens=False)
    arr = (ctypes.c_int * len(ids))(*ids)

    lib.muse_glimmer_reset(eng)
    ptr_prefill = lib.muse_glimmer_prefill(eng, arr, len(ids))
    logits_prefill = np.ctypeslib.as_array(ptr_prefill, shape=(VOCAB,)).copy()

    # Compare Prefill vs Split Prefill + M=1 Decode (verifies HMMA == GEMV & Prefill Attn == GQA-16 Decode Attn!)
    lib.muse_glimmer_reset(eng)
    lib.muse_glimmer_prefill(eng, arr, len(ids) - 5)
    for k in range(len(ids) - 5, len(ids)):
        ptr_dec = lib.muse_glimmer_decode_one(eng, ids[k])
    logits_dec = np.ctypeslib.as_array(ptr_dec, shape=(VOCAB,)).copy()
    cos_pd = float(np.dot(logits_prefill, logits_dec) / (np.linalg.norm(logits_prefill) * np.linalg.norm(logits_dec)))
    max_pd = float(np.max(np.abs(logits_prefill - logits_dec)))
    print(f"   Prefill vs M=1 Decode Consistency: cos_sim={cos_pd:.7f}, max|diff|={max_pd:.5f}, top1={np.argmax(logits_prefill)} vs {np.argmax(logits_dec)}")
    assert cos_pd > 0.99998 and np.argmax(logits_prefill) == np.argmax(logits_dec), "Prefill vs Decode mismatch!"

    # Test State Snapshot bit-exactness
    lib.muse_glimmer_reset(eng)
    lib.muse_glimmer_prefill(eng, arr, len(ids) - 3)
    lib.muse_glimmer_save_state(eng, 0)
    for k in range(len(ids) - 3, len(ids)):
        p1 = lib.muse_glimmer_decode_one(eng, ids[k])
    lg_a = np.ctypeslib.as_array(p1, shape=(VOCAB,)).copy()
    lib.muse_glimmer_decode_one(eng, 328)
    lib.muse_glimmer_restore_state(eng, 0)
    for k in range(len(ids) - 3, len(ids)):
        p2 = lib.muse_glimmer_decode_one(eng, ids[k])
    lg_b = np.ctypeslib.as_array(p2, shape=(VOCAB,)).copy()
    snap_diff = float(np.max(np.abs(lg_a - lg_b)))
    print(f"   State Snapshot Save/Restore max|diff| = {snap_diff:.8f} (0.0 = bit-exact!)")
    assert snap_diff == 0.0, "State snapshot mismatch!"

    # Compare against exact BF16 reference!
    ref_lg = compute_bf16_ref_last_logits(ids, ref_src=args.ref_src)
    cos_bf16 = float(np.dot(ref_lg, logits_prefill) / (np.linalg.norm(ref_lg) * np.linalg.norm(logits_prefill)))
    rp = np.exp(ref_lg - ref_lg.max()); rp /= rp.sum()
    qp = np.exp(logits_prefill - logits_prefill.max()); qp /= qp.sum()
    kl = float(np.sum(rp * (np.log(rp + 1e-30) - np.log(qp + 1e-30))))
    ref_top5 = np.argsort(ref_lg)[::-1][:5]
    met_top5 = np.argsort(logits_prefill)[::-1][:5]
    print(f"   Metal {quant_scheme} vs Exact BF16 Reference:")
    print(f"     CosSim = {cos_bf16:.7f} | KL = {kl:.6f} | Max|dL| = {np.max(np.abs(ref_lg - logits_prefill)):.4f}")
    print(f"     BF16  Top-5: {[(int(i), round(float(ref_lg[i]), 3), tok.decode([int(i)])) for i in ref_top5]}")
    print(f"     Metal Top-5: {[(int(i), round(float(logits_prefill[i]), 3), tok.decode([int(i)])) for i in met_top5]}")
    min_cos = 0.996 if is_q4 else 0.99995
    assert cos_bf16 > min_cos and int(ref_top5[0]) == int(met_top5[0]), f"BF16 parity check failed (cos={cos_bf16})!"

    # Test 2: Live Generation Quality Check (Reasoning + Code!)
    print("\n3. Live Coherent Generation Check (T=1.0, top_p=0.95, top_k=64, 2-deep GPU pipeline)...")
    lib.muse_glimmer_reset(eng)
    gen_ids = []
    @TOK_CB_TYPE
    def cb(tid, elapsed, is_first, ctx):
        gen_ids.append(tid)
    stops = (ctypes.c_int * 2)(200008, 200001)
    st = LomStreamStats()
    lib.muse_glimmer_generate_stream_mm(
        eng, arr, len(ids), None, 0, 160,
        1.0, 0.95, 64, 42, 0, stops, 2, None, cb, None, ctypes.byref(st)
    )
    wtps = (st.decode_tokens - 1) / st.decode_sec if st.decode_sec > 0 else 0
    gtps = (st.decode_tokens - 1) / st.decode_gpu_sec if st.decode_gpu_sec > 0 else 0
    print(f"   Generated {st.decode_tokens} tok | prefill={st.prefill_tokens/st.prefill_sec:.1f} tok/s | wall={wtps:.2f} tok/s | gpu={gtps:.2f} tok/s | cpu_fb={st.cpu_fallbacks}")
    print(f"   Output:\n{tok.decode(gen_ids, skip_special_tokens=False)[:500]}")

    # Test 3: 50-Layer Metal Vision Encoder Parity vs Exact BF16 Reference!
    if not args.skip_vision:
        print("\n4. 50-Layer Metal Vision Encoder Parity Check (multi-window 32x32 + use_ij_pos_encoding)...")
        assert lib.muse_glimmer_load_vision(eng, None) == 0, "Failed to load muse_glimmer_vision.bin"
        # Use 504 x 336 (grid_h=24, grid_w=36 -> exercises >32 width multi-window attention AND non-square aspect ratio!)
        H, W = 336, 504
        yy, xx = np.meshgrid(np.linspace(0, 255, H), np.linspace(0, 255, W), indexing="ij")
        rgb = np.stack([
            (xx * 0.8 + yy * 0.2),
            (127 + 120 * np.sin(xx * 0.05) * np.cos(yy * 0.05)),
            (255 - yy)
        ], axis=-1).clip(0, 255).astype(np.uint8)
        rgb = np.ascontiguousarray(rgb)

        gh, gw, nt = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
        lib.muse_glimmer_vision_calc_grid(W, H, 1024 * 784, ctypes.byref(gh), ctypes.byref(gw), ctypes.byref(nt))
        assert gh.value == 24 and gw.value == 36 and nt.value == 216, f"Unexpected grid {gh.value}x{gw.value}->{nt.value}"

        out_vis = np.empty((nt.value, HIDDEN), dtype=np.float32)
        img_in = LomImageInput(rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), W, H, 1024 * 784)
        tv0 = time.perf_counter()
        got = lib.muse_glimmer_encode_image(eng, ctypes.byref(img_in), ctypes.byref(gh), ctypes.byref(gw),
                                            out_vis.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nt.value)
        vis_ms = (time.perf_counter() - tv0) * 1e3
        assert got == nt.value
        ref_vis = compute_bf16_ref_vision(rgb)
        vis_cos = float(np.dot(ref_vis.ravel(), out_vis.ravel()) / (np.linalg.norm(ref_vis) * np.linalg.norm(out_vis)))
        vis_mae = float(np.mean(np.abs(ref_vis - out_vis)))
        print(f"   50L Vision ({W}x{H} -> {gh.value}x{gw.value} -> {nt.value} tokens): {vis_ms:.1f} ms | cos_sim vs BF16={vis_cos:.6f} | mean_abs_diff={vis_mae:.5f}")
        assert vis_cos > 0.995, f"Vision parity vs BF16 too low: {vis_cos}"

    # Test 4: Hardware-Limit Per-Component Breakdown & Quick Bench
    print("\n5. Apple M1 Max Hardware-Limit Performance Benchmark...")
    lib.muse_glimmer_profile_breakdown(eng)

    # Prefill 512 tokens benchmark
    lib.muse_glimmer_reset(eng)
    p512 = (ctypes.c_int * 512)(*([100 + (i % 500) for i in range(512)]))
    tp0 = time.perf_counter()
    lib.muse_glimmer_prefill(eng, p512, 512)
    tp_s = time.perf_counter() - tp0
    print(f"\n  Prefill 512 tokens: {tp_s*1e3:.1f} ms ({512.0/tp_s:.1f} tok/s)")

    # Long context SWA (>2048) + Split-KV sanity check
    lib.muse_glimmer_reset(eng)
    for c in range(5):
        lib.muse_glimmer_prefill(eng, p512, 512)
    lg_2560 = np.ctypeslib.as_array(lib.muse_glimmer_decode_one(eng, 328), shape=(VOCAB,)).copy()
    assert np.all(np.isfinite(lg_2560)), "NaN/Inf at seq_pos=2560!"
    print(f"  Long-context SWA+SplitKV sanity (seq_pos=2561): OK (finite, max={lg_2560.max():.3f})")

    br = LomBenchResult()
    lib.muse_glimmer_run_quick_bench(eng, 3, 25, ctypes.byref(br))
    print(f"\n=== END-TO-END APPLE M1 MAX DECODE BENCHMARK ({active_gb:.3f} GB active/tok) ===")
    print(f"  Sync M=1 Baseline : {br.wall_tps:6.2f} tok/s wall ({br.wall_ms_per_tok:.2f} ms) | {br.gpu_tps:6.2f} tok/s GPU ({br.gpu_ms_per_tok:.2f} ms) | {br.eff_bw_gbs:.1f} GB/s")
    print(f"  2-Deep Pipelined  : {br.pipelined_wall_tps:6.2f} tok/s wall | {br.pipelined_gpu_tps:6.2f} tok/s GPU | {br.pipelined_bw_gbs:.1f} GB/s ({br.pct_of_ceiling:.1f}% of 356.2 GB/s ceiling)")

    # Test 5: Lossless PLD Speculative Decoding Speedup on Code Editing Prompt (mtp_k < 0: n-gram drafts even with a draft model)
    code_prompt = tok.apply_chat_template([{
        "role": "user",
        "content": (
            "Repeat the following Python class verbatim and add docstrings:\n"
            "```python\n"
            "class MatrixMultiplier:\n"
            "    def __init__(self, rows, cols):\n"
            "        self.rows = rows\n"
            "        self.cols = cols\n"
            "        self.data = [[0.0] * cols for _ in range(rows)]\n"
            "    def multiply(self, other):\n"
            "        result = MatrixMultiplier(self.rows, other.cols)\n"
            "        for i in range(self.rows):\n"
            "            for j in range(other.cols):\n"
            "                total = 0.0\n"
            "                for k in range(self.cols):\n"
            "                    total += self.data[i][k] * other.data[k][j]\n"
            "                result.data[i][j] = total\n"
            "        return result\n"
            "```\n"
        )
    }], tokenize=False, add_generation_prompt=True, reasoning_effort="low")
    cids = tok.encode(code_prompt, add_special_tokens=False)
    carr = (ctypes.c_int * len(cids))(*cids)

    lib.muse_glimmer_reset(eng)
    st_m1 = LomStreamStats()
    out_m1 = []
    @TOK_CB_TYPE
    def cb_m1(tid, el, first, ctx): out_m1.append(tid)
    lib.muse_glimmer_generate_stream_mm(eng, carr, len(cids), None, 0, 120, 0.0, 1.0, 0, 1, 0, stops, 2, None, cb_m1, None, ctypes.byref(st_m1))

    lib.muse_glimmer_reset(eng)
    st_pld = LomStreamStats()
    out_pld = []
    @TOK_CB_TYPE
    def cb_pld(tid, el, first, ctx): out_pld.append(tid)
    lib.muse_glimmer_generate_stream_mm(eng, carr, len(cids), None, 0, 120, 0.0, 1.0, 0, 1, -3, stops, 2, None, cb_pld, None, ctypes.byref(st_pld))

    assert out_m1 == out_pld, f"Lossless PLD mismatch! len {len(out_m1)} vs {len(out_pld)}"
    tps_m1 = (st_m1.decode_tokens - 1) / st_m1.decode_sec
    tps_pld = (st_pld.decode_tokens - 1) / st_pld.decode_sec
    print(f"\n=== LOSSLESS PLD SPECULATIVE VERIFICATION (Code Task, Greedy BIT-EXACT!) ===")
    print(f"  Pure M=1 Pipelined : {tps_m1:.2f} tok/s ({len(out_m1)} tok)")
    print(f"  Lossless PLD (k=3) : {tps_pld:.2f} tok/s (acc={st_pld.mtp_accepted}/{st_pld.mtp_drafted}, BIT-EXACT={out_m1 == out_pld}, speedup={tps_pld/tps_m1:.2f}x!)")

    lib.muse_glimmer_destroy(eng)
    print("\nALL MUSE-GLIMMER-1.5-30B METAL VERIFICATION & BENCHMARK CHECKS PASSED!")


if __name__ == "__main__":
    main()

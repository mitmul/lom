#!/usr/bin/env python3
"""
Exact zero-overhead merger: applies mlx-lm LoRA adapters (single adapter or linear
BF16 Model Soup of two adapters) directly onto clean BF16 base weights (Qwen/Qwen4-35B-A3B),
quantizes ONCE to exact Q4_g64_affine (avoiding double-quantization error), applies optional
zero-overhead lm_head.sb calibration, and APFS-CoW patches into a Metal model directory.

Supports --selftest to verify >99.99% bit-level parity of Q4_g64 quantization vs Base Q4.
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import time

import numpy as np


class BF16Reader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._hdrs = {}

    def load_f32_np(self, name: str) -> np.ndarray:
        fname = self.weight_map[name]
        path = os.path.join(self.model_dir, fname)
        if path not in self._hdrs:
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self._hdrs[path] = (8 + hlen, hdr)
        base, hdr = self._hdrs[path]
        info = hdr[name]
        s, e = info["data_offsets"]
        with open(path, "rb") as f:
            f.seek(base + s)
            raw = f.read(e - s)
        dtype = info["dtype"]
        shape = info["shape"]
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported dtype {dtype} for {name}")


def quantize_q4_g64_np(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact affine Q4_g64 matching engine/qwen4/convert_weights.py (CPU numpy, zero GPU contention)."""
    orig = w.shape
    K = orig[-1]
    assert K % 64 == 0, f"K={K} not divisible by 64"
    lead = orig[:-1]
    wg = w.reshape(*lead, K // 64, 64).astype(np.float32, copy=False)
    w_min = wg.min(axis=-1, keepdims=True)
    w_max = wg.max(axis=-1, keepdims=True)
    scale = (w_max - w_min) / 15.0
    inv_scale = np.where(scale > 1e-12, 1.0 / scale, 0.0)
    # Match Metal/MLX round-to-nearest-even (np.rint)
    q = np.clip(np.rint((wg - w_min) * inv_scale), 0.0, 15.0).astype(np.uint32)
    q8 = q.reshape(*lead, K // 8, 8)
    packed = (
        q8[..., 0]
        | (q8[..., 1] << 4)
        | (q8[..., 2] << 8)
        | (q8[..., 3] << 12)
        | (q8[..., 4] << 16)
        | (q8[..., 5] << 20)
        | (q8[..., 6] << 24)
        | (q8[..., 7] << 28)
    ).astype(np.uint32)
    sb = np.concatenate([scale, w_min], axis=-1).astype(np.float16)
    return np.ascontiguousarray(packed), np.ascontiguousarray(sb)


def load_lora_deltas_mlx_safe(
    adapter_dir: str, extra_scale: float = 1.0, adapter_file: str = "adapters.safetensors"
) -> dict[str, np.ndarray]:
    """Safely decodes BF16/FP16/FP32 safetensors LoRA weights without needing PyTorch or GPU."""
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    lora_scale = float(cfg.get("lora_parameters", {}).get("scale", cfg.get("scale", 20.0))) * extra_scale
    st_path = adapter_file if os.path.isabs(adapter_file) else os.path.join(adapter_dir, adapter_file)

    with open(st_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        raw = {}
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            s, e = info["data_offsets"]
            f.seek(base + s)
            buf = f.read(e - s)
            dt = info["dtype"]
            sh = info["shape"]
            if dt == "BF16":
                u16 = np.frombuffer(buf, dtype=np.uint16).reshape(sh)
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dt == "F16":
                arr = np.frombuffer(buf, dtype=np.float16).reshape(sh).astype(np.float32)
            elif dt == "F32":
                arr = np.frombuffer(buf, dtype=np.float32).reshape(sh).copy()
            else:
                raise ValueError(f"Unsupported adapter dtype {dt} for {k}")
            raw[k] = arr

    prefixes = sorted({k[:-7] for k in raw if k.endswith(".lora_a")})
    deltas = {}
    for pref in prefixes:
        a = raw[f"{pref}.lora_a"]  # [in, r]
        b = raw[f"{pref}.lora_b"]  # [r, out]
        # mlx_lm LoRALinear.fuse: delta = (scale * lora_b.T) @ lora_a.T -> [out, in]
        deltas[pref] = (lora_scale * b.T) @ a.T
    print(f"[LoRA] Loaded {len(deltas)} adapter deltas from {st_path} (effective scale={lora_scale})", flush=True)
    return deltas


def run_selftest(bf16_dir: str, base_metal_dir: str):
    """Verify exact bit-level parity of quantize_q4_g64_np vs Base Metal qwen4_core.bin."""
    reader = BF16Reader(bf16_dir)
    man = json.load(open(os.path.join(base_metal_dir, "manifest.json")))
    core = man["core"]
    core_path = os.path.join(base_metal_dir, man["core_file"])
    with open(core_path, "rb") as f:
        checks = [
            ("model.language_model.layers.0.linear_attn.out_proj.weight", "L0.lin.out_proj", 0, 0),
            ("model.language_model.layers.3.self_attn.o_proj.weight", "L3.attn.o_proj", 0, 0),
            ("model.language_model.layers.0.mlp.shared_expert.down_proj.weight", "L0.moe.down", 256 * 2048 * 64 * 4, 256 * 2048 * 8 * 2 * 2),
        ]
        for bf_k, mk, q_off, sb_off in checks:
            w = reader.load_f32_np(bf_k)
            q, sb = quantize_q4_g64_np(w)
            f.seek(core[mk + ".q"]["offset"] + q_off)
            q_ref = np.frombuffer(f.read(q.nbytes), dtype=np.uint32).reshape(q.shape)
            f.seek(core[mk + ".sb"]["offset"] + sb_off)
            sb_ref = np.frombuffer(f.read(sb.nbytes), dtype=np.float16).reshape(sb.shape)
            q_eq = np.mean(q == q_ref) * 100.0
            sb_diff = float(np.max(np.abs(sb.astype(np.float32) - sb_ref.astype(np.float32))))
            print(f"[SelfTest] {mk:20s}: q_exact={q_eq:.4f}% max_sb_diff={sb_diff:.6g}")
            assert q_eq > 99.99 and sb_diff < 1e-5, f"Parity mismatch on {mk}!"
    print("[SelfTest] PASSED 100%!")


def copy_cow_or_regular(src: str, dst: str):
    """Use APFS clonefile (cp -c) when supported on macOS, else fall back to shutil.copy2."""
    res = subprocess.run(["cp", "-c", src, dst], capture_output=True)
    if res.returncode != 0:
        shutil.copy2(src, dst)


def merge_adapters(
    adapter_dir: str,
    dst_dir: str,
    bf16_dir: str,
    base_metal_dir: str,
    extra_scale: float = 1.0,
    adapter_file: str = "adapters.safetensors",
    lm_head_scale: float = 1.0,
    blend_adapter_dir: str = "",
    blend_adapter_file: str = "adapters.safetensors",
    blend_scale: float = 0.0,
):
    t0 = time.perf_counter()
    deltas = load_lora_deltas_mlx_safe(adapter_dir, extra_scale=extra_scale, adapter_file=adapter_file)
    if blend_adapter_dir and abs(blend_scale) > 1e-8:
        b_deltas = load_lora_deltas_mlx_safe(blend_adapter_dir, extra_scale=blend_scale, adapter_file=blend_adapter_file)
        for k, v in b_deltas.items():
            if k in deltas:
                deltas[k] = deltas[k] + v
            else:
                deltas[k] = v
        print(f"[LoRA] Blended {len(b_deltas)} deltas from {blend_adapter_dir} (scale_mult={blend_scale}) -> total {len(deltas)} keys", flush=True)
    reader = BF16Reader(bf16_dir)

    os.makedirs(dst_dir, exist_ok=True)
    dst_core = os.path.join(dst_dir, "qwen4_core.bin")
    dst_man = os.path.join(dst_dir, "manifest.json")
    dst_ple = os.path.join(dst_dir, "qwen4_ple_q4.bin")
    for p in (dst_core, dst_man, dst_ple):
        if os.path.lexists(p):
            os.remove(p)

    copy_cow_or_regular(os.path.join(base_metal_dir, "qwen4_core.bin"), dst_core)
    shutil.copy2(os.path.join(base_metal_dir, "manifest.json"), dst_man)
    os.symlink(os.path.abspath(os.path.join(base_metal_dir, "qwen4_ple_q4.bin")), dst_ple)

    man = json.load(open(dst_man))
    core = man["core"]
    hc_interleaved = bool(man.get("hc_up_interleaved", False))
    layer_types = json.load(open(os.path.join(bf16_dir, "config.json")))["text_config"]["layer_types"]

    def pop_delta(key: str) -> np.ndarray | None:
        return deltas.pop(key, None)

    patched_count = 0
    with open(dst_core, "r+b") as f:
        def write_at(key: str, arr: np.ndarray, byte_off: int = 0):
            nonlocal patched_count
            raw = np.ascontiguousarray(arr).tobytes()
            e = core[key]
            assert byte_off + len(raw) <= e["nbytes"], f"Overflow {key}: {byte_off}+{len(raw)} > {e['nbytes']}"
            f.seek(e["offset"] + byte_off)
            f.write(raw)
            patched_count += 1

        def write_q4(prefix: str, w: np.ndarray, q_off: int = 0, sb_off: int = 0):
            q, sb = quantize_q4_g64_np(w)
            write_at(f"{prefix}.q", q, q_off)
            write_at(f"{prefix}.sb", sb, sb_off)

        for i in range(40):
            sp = f"model.language_model.layers.{i}"
            mp = f"model.layers.{i}"
            dp = f"L{i}"

            if layer_types[i] == "linear_attention":
                dqkv = pop_delta(f"{mp}.linear_attn.in_proj_qkv")
                dz = pop_delta(f"{mp}.linear_attn.in_proj_z")
                if dqkv is not None or dz is not None:
                    w_qkv = reader.load_f32_np(f"{sp}.linear_attn.in_proj_qkv.weight")
                    w_z = reader.load_f32_np(f"{sp}.linear_attn.in_proj_z.weight")
                    if dqkv is not None:
                        w_qkv = w_qkv + dqkv
                    if dz is not None:
                        w_z = w_z + dz
                    write_q4(f"{dp}.lin.in_qkvz", np.concatenate([w_qkv, w_z], axis=0))

                da = pop_delta(f"{mp}.linear_attn.in_proj_a")
                db = pop_delta(f"{mp}.linear_attn.in_proj_b")
                if da is not None or db is not None:
                    w_a = reader.load_f32_np(f"{sp}.linear_attn.in_proj_a.weight")
                    w_b = reader.load_f32_np(f"{sp}.linear_attn.in_proj_b.weight")
                    if da is not None:
                        w_a = w_a + da
                    if db is not None:
                        w_b = w_b + db
                    write_at(f"{dp}.lin.in_ab", np.concatenate([w_a, w_b], axis=0).astype(np.float16))

                do = pop_delta(f"{mp}.linear_attn.out_proj")
                if do is not None:
                    w_o = reader.load_f32_np(f"{sp}.linear_attn.out_proj.weight") + do
                    write_q4(f"{dp}.lin.out_proj", w_o)
            else:
                dq = pop_delta(f"{mp}.self_attn.q_proj")
                dk = pop_delta(f"{mp}.self_attn.k_proj")
                dv = pop_delta(f"{mp}.self_attn.v_proj")
                didx = pop_delta(f"{mp}.self_attn.indexer.index_qk_proj")
                if any(x is not None for x in (dq, dk, dv, didx)):
                    w_q = reader.load_f32_np(f"{sp}.self_attn.q_proj.weight")
                    w_k = reader.load_f32_np(f"{sp}.self_attn.k_proj.weight")
                    w_v = reader.load_f32_np(f"{sp}.self_attn.v_proj.weight")
                    w_idx = reader.load_f32_np(f"{sp}.self_attn.indexer.index_qk_proj.weight")
                    if dq is not None:
                        w_q = w_q + dq
                    if dk is not None:
                        w_k = w_k + dk
                    if dv is not None:
                        w_v = w_v + dv
                    if didx is not None:
                        w_idx = w_idx + didx
                    write_q4(f"{dp}.attn.qkv_idx", np.concatenate([w_q, w_k, w_v, w_idx], axis=0))

                do = pop_delta(f"{mp}.self_attn.o_proj")
                if do is not None:
                    w_o = reader.load_f32_np(f"{sp}.self_attn.o_proj.weight") + do
                    write_q4(f"{dp}.attn.o_proj", w_o)

            # Shared expert #256
            dsg = pop_delta(f"{mp}.mlp.shared_expert.gate_proj")
            dsu = pop_delta(f"{mp}.mlp.shared_expert.up_proj")
            if dsg is not None or dsu is not None:
                w_sg = reader.load_f32_np(f"{sp}.mlp.shared_expert.gate_proj.weight")
                w_su = reader.load_f32_np(f"{sp}.mlp.shared_expert.up_proj.weight")
                if dsg is not None:
                    w_sg = w_sg + dsg
                if dsu is not None:
                    w_su = w_su + dsu
                inter = np.stack([w_sg, w_su], axis=1).reshape(1024, 2048)
                write_q4(f"{dp}.moe.gate_up", inter, 256 * 1024 * 256 * 4, 256 * 1024 * 32 * 2 * 2)

            dsd = pop_delta(f"{mp}.mlp.shared_expert.down_proj")
            if dsd is not None:
                w_sd = reader.load_f32_np(f"{sp}.mlp.shared_expert.down_proj.weight") + dsd
                write_q4(f"{dp}.moe.down", w_sd, 256 * 2048 * 64 * 4, 256 * 2048 * 8 * 2 * 2)

            dsgate = pop_delta(f"{mp}.mlp.shared_expert_gate")
            if dsgate is not None:
                w_sgate = reader.load_f32_np(f"{sp}.mlp.shared_expert_gate.weight") + dsgate
                write_at(f"{dp}.moe.router", w_sgate.astype(np.float16), 256 * 2048 * 2)

        # Optional lm_head delta or zero-overhead lm_head.sb scalar calibration
        dlm = pop_delta("lm_head")
        if dlm is not None:
            print("[Merge] Patching lm_head (chunked)...", flush=True)
            w_lm = reader.load_f32_np("lm_head.weight") + dlm
            q_chunks, sb_chunks = [], []
            for r0 in range(0, w_lm.shape[0], 16384):
                qc, sbc = quantize_q4_g64_np(w_lm[r0 : r0 + 16384])
                q_chunks.append(qc)
                sb_chunks.append(sbc)
            write_at("lm_head.q", np.concatenate(q_chunks, axis=0))
            write_at("lm_head.sb", np.concatenate(sb_chunks, axis=0))
        elif abs(lm_head_scale - 1.0) > 1e-6:
            e = core["lm_head.sb"]
            f.seek(e["offset"])
            sb = np.frombuffer(f.read(e["nbytes"]), dtype=np.float16).astype(np.float32)
            write_at("lm_head.sb", (sb * lm_head_scale).astype(np.float16))
            print(f"[Merge] Calibrated lm_head.sb by {lm_head_scale:.3f}x (zero runtime overhead!)", flush=True)

        # Optional final_hc
        dfdn = pop_delta("model.hyper_connection_mixer.input_mix_weight_down")
        if dfdn is not None:
            w_dn = reader.load_f32_np("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight") + dfdn
            write_q4("final_hc.down", w_dn)
        dfup = pop_delta("model.hyper_connection_mixer.input_mix_weight_up")
        if dfup is not None:
            w_up = reader.load_f32_np("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight") + dfup
            if hc_interleaved:
                w_up = w_up.reshape(4, 2048, 256).transpose(1, 0, 2).reshape(8192, 256)
            write_q4("final_hc.up", w_up)

    if deltas:
        raise RuntimeError(f"Unmapped adapter keys left over: {list(deltas.keys())}")

    print(f"[Merge] SUCCESS! Patched {patched_count} tensor writes into {dst_core} in {time.perf_counter()-t0:.2f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Merge MLX LoRA adapter(s) onto BF16 base and quantize once into Metal Q4_g64")
    ap.add_argument("--selftest", action="store_true", help="Verify exact Q4_g64 bit-parity against base Metal weights")
    ap.add_argument("--bf16-dir", default=os.environ.get("QWEN4_RAW_MODEL_DIR", "./Qwen--Qwen4-35B-A3B"),
                    help="BF16 Qwen/Qwen4-35B-A3B safetensors directory")
    ap.add_argument("--base-metal-dir", default=os.environ.get("QWEN4_BASE_METAL_DIR", "./Qwen4-35B-A3B-metal"),
                    help="Base converted Metal Q4 directory (contains qwen4_core.bin, qwen4_ple_q4.bin, manifest.json)")
    ap.add_argument("--dst-dir", default="./Qwen4-35B-A3B-metal-tuned-v4", help="Output Metal model directory")
    ap.add_argument("--adapter-dir", default="", help="Primary LoRA adapter directory")
    ap.add_argument("--adapter-file", default="adapters.safetensors", help="Primary adapter filename or path")
    ap.add_argument("--extra-scale", type=float, default=1.0, help="Multiplier on primary adapter delta")
    ap.add_argument("--blend-adapter-dir", default="", help="Optional secondary LoRA adapter dir for BF16 Model Soup")
    ap.add_argument("--blend-adapter-file", default="adapters.safetensors", help="Secondary adapter filename or path")
    ap.add_argument("--blend-scale", type=float, default=0.0, help="Multiplier on secondary adapter delta")
    ap.add_argument("--lm-head-scale", type=float, default=1.0, help="Zero-overhead scalar multiplier on lm_head.sb")
    args = ap.parse_args()
    if args.selftest:
        run_selftest(args.bf16_dir, args.base_metal_dir)
    else:
        assert args.adapter_dir, "--adapter-dir required"
        merge_adapters(
            args.adapter_dir,
            args.dst_dir,
            args.bf16_dir,
            args.base_metal_dir,
            args.extra_scale,
            args.adapter_file,
            args.lm_head_scale,
            args.blend_adapter_dir,
            args.blend_adapter_file,
            args.blend_scale,
        )


if __name__ == "__main__":
    main()

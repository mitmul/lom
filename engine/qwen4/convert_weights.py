"""
Fast GPU-accelerated converter from /Users/shunta/Models/Qwen--Qwen4-35B-A3B (BF16 safetensors)
to page-aligned zero-copy Metal binary format:
  - qwen4_core.bin  (~21.5 GB): all 40 layers + embed + lm_head + MTP
  - qwen4_ple.bin   (~20.8 GB): 160M x 128 PLE n-gram table (Q8_sym per 128-dim row)
  - manifest.json             : exact byte offsets, shapes, dtypes
"""
import argparse
import json
import os
import struct
import time
import numpy as np
import mlx.core as mx

SRC_DIR = "/Users/shunta/Models/Qwen--Qwen4-35B-A3B"
DST_DIR = "/Users/shunta/Models/Qwen4-35B-A3B-metal"
ALIGN = 256  # Metal buffer offset alignment requirement on Apple Silicon (256 bytes)


class RawSafetensorReader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._headers = {}

    def _get_hdr(self, path: str):
        if path not in self._headers:
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self._headers[path] = (8 + hlen, hdr)
        return self._headers[path]

    def load_f32_mlx(self, name: str) -> mx.array:
        fname = self.weight_map[name]
        path = os.path.join(self.model_dir, fname)
        base, hdr = self._get_hdr(path)
        info = hdr[name]
        dtype = info["dtype"]
        shape = info["shape"]
        s, e = info["data_offsets"]
        with open(path, "rb") as f:
            f.seek(base + s)
            raw = f.read(e - s)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            # Load as bfloat16 on GPU via mlx view or convert on CPU/GPU
            # Fast GPU bf16->f32 via uint16 -> uint32 shift in mlx!
            arr = mx.array(u16)
            f32 = (arr.astype(mx.uint32) << 16).view(mx.float32)
            return f32
        elif dtype == "I64":
            return mx.array(np.frombuffer(raw, dtype=np.int64).reshape(shape))
        elif dtype == "F32":
            return mx.array(np.frombuffer(raw, dtype=np.float32).reshape(shape))
        else:
            raise ValueError(f"Unsupported dtype {dtype} for {name}")

    def load_raw_u16_np(self, name: str) -> tuple[np.ndarray, list[int]]:
        fname = self.weight_map[name]
        path = os.path.join(self.model_dir, fname)
        base, hdr = self._get_hdr(path)
        info = hdr[name]
        s, e = info["data_offsets"]
        with open(path, "rb") as f:
            f.seek(base + s)
            raw = f.read(e - s)
        return np.frombuffer(raw, dtype=np.uint16).reshape(info["shape"]), info["shape"]


def quantize_q4_g64_affine(w: mx.array) -> tuple[np.ndarray, np.ndarray]:
    """
    w: [..., K] float32 (K divisible by 64).
    Returns:
      q_u32: [..., K // 8] uint32 (8 packed 4-bit unsigned nibbles per uint32, little-endian)
      sb_f16: [..., K // 64, 2] float16  (scale, bias) such that w ≈ q * scale + bias
    """
    orig_shape = w.shape
    K = orig_shape[-1]
    assert K % 64 == 0, f"K={K} not divisible by 64"
    lead = orig_shape[:-1]
    wg = w.reshape(*lead, K // 64, 64)
    w_min = mx.min(wg, axis=-1, keepdims=True)
    w_max = mx.max(wg, axis=-1, keepdims=True)
    scale = (w_max - w_min) / 15.0
    inv_scale = mx.where(scale > 1e-12, 1.0 / scale, 0.0)
    q = mx.clip(mx.round((wg - w_min) * inv_scale), 0.0, 15.0).astype(mx.uint32)  # [..., K//64, 64]
    # Pack 8 consecutive 4-bit nibbles into uint32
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
    )
    sb = mx.concatenate([scale, w_min], axis=-1).astype(mx.float16)  # [..., K//64, 2]
    mx.eval(packed, sb)
    return np.array(packed, copy=False), np.array(sb, copy=False)


def quantize_q8_g64_affine(w: mx.array) -> tuple[np.ndarray, np.ndarray]:
    """
    w: [..., K] float32 (K divisible by 64).
    Returns:
      q_u8: [..., K] uint8
      sb_f16: [..., K // 64, 2] float16 (scale, bias)
    """
    orig_shape = w.shape
    K = orig_shape[-1]
    lead = orig_shape[:-1]
    wg = w.reshape(*lead, K // 64, 64)
    w_min = mx.min(wg, axis=-1, keepdims=True)
    w_max = mx.max(wg, axis=-1, keepdims=True)
    scale = (w_max - w_min) / 255.0
    inv_scale = mx.where(scale > 1e-12, 1.0 / scale, 0.0)
    q = mx.clip(mx.round((wg - w_min) * inv_scale), 0.0, 255.0).astype(mx.uint8).reshape(*lead, K)
    sb = mx.concatenate([scale, w_min], axis=-1).astype(mx.float16)
    mx.eval(q, sb)
    return np.array(q, copy=False), np.array(sb, copy=False)


class BinWriter:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "wb")
        self.offset = 0
        self.entries = {}

    def _align(self, align: int = ALIGN):
        rem = self.offset % align
        if rem != 0:
            pad = align - rem
            self.f.write(b"\x00" * pad)
            self.offset += pad

    def write_array(self, name: str, arr: np.ndarray, dtype_tag: str, logical_shape: list[int] | None = None):
        arr = np.ascontiguousarray(arr)
        self._align(ALIGN)
        off = self.offset
        raw = memoryview(arr).cast("B")
        self.f.write(raw)
        nbytes = len(raw)
        self.offset += nbytes
        self.entries[name] = {
            "offset": off,
            "nbytes": nbytes,
            "dtype": dtype_tag,
            "shape": logical_shape if logical_shape is not None else list(arr.shape),
        }

    def write_q4(self, name: str, w: mx.array):
        shape = list(w.shape)
        # Process large 3D tensors in chunks along dim 0 to keep peak GPU RAM tiny
        if w.ndim == 3 and w.shape[0] > 64:
            chunks_q = []
            chunks_sb = []
            step = 32
            for i in range(0, w.shape[0], step):
                q, sb = quantize_q4_g64_affine(w[i : i + step])
                chunks_q.append(q)
                chunks_sb.append(sb)
            q_all = np.concatenate(chunks_q, axis=0)
            sb_all = np.concatenate(chunks_sb, axis=0)
        else:
            q_all, sb_all = quantize_q4_g64_affine(w)
        self.write_array(f"{name}.q", q_all, "q4_u32", shape)
        self.write_array(f"{name}.sb", sb_all, "f16_sb", shape)

    def write_q8(self, name: str, w: mx.array):
        shape = list(w.shape)
        q_all, sb_all = quantize_q8_g64_affine(w)
        self.write_array(f"{name}.q", q_all, "q8_u8", shape)
        self.write_array(f"{name}.sb", sb_all, "f16_sb", shape)

    def write_f16(self, name: str, w: mx.array):
        a = w.astype(mx.float16)
        mx.eval(a)
        self.write_array(name, np.array(a, copy=False), "f16", list(w.shape))

    def write_f32(self, name: str, w: mx.array):
        a = w.astype(mx.float32)
        mx.eval(a)
        self.write_array(name, np.array(a, copy=False), "f32", list(w.shape))

    def finish(self):
        # Pad file size to 16KB page boundary for mmap + newBufferWithBytesNoCopy!
        self._align(16384)
        self.f.close()
        return self.offset


def write_hc(writer: BinWriter, reader: RawSafetensorReader, src_prefix: str, dst_prefix: str, use_combine: bool = True, hc_bits: int = 4):
    w_norm = 1.0 + reader.load_f32_mlx(f"{src_prefix}.hc_norm.weight")
    writer.write_f32(f"{dst_prefix}.norm", w_norm)
    w_down = reader.load_f32_mlx(f"{src_prefix}.input_mix_weight_down.weight")
    w_up = reader.load_f32_mlx(f"{src_prefix}.input_mix_weight_up.weight")
    if hc_bits == 8:
        writer.write_q8(f"{dst_prefix}.down", w_down)
        writer.write_q8(f"{dst_prefix}.up", w_up)
    else:
        writer.write_q4(f"{dst_prefix}.down", w_down)
        writer.write_q4(f"{dst_prefix}.up", w_up)
    if use_combine:
        w_inj = reader.load_f32_mlx(f"{src_prefix}.block_inject_weight.weight")
        writer.write_f16(f"{dst_prefix}.inject", w_inj)


def write_moe(writer: BinWriter, reader: RawSafetensorReader, src_prefix: str, dst_prefix: str):
    # Router + shared_expert_gate -> [257, 2048] FP16
    w_g = reader.load_f32_mlx(f"{src_prefix}.gate.weight")
    w_sgate = reader.load_f32_mlx(f"{src_prefix}.shared_expert_gate.weight")
    writer.write_f16(f"{dst_prefix}.router", mx.concatenate([w_g, w_sgate], axis=0))

    # Gate+Up interleaved: [257, 512, 2, 2048] -> [257, 1024, 2048]
    # Original experts.gate_up_proj is [256, 1024, 2048] where [:512] is gate, [512:] is up.
    w_gu = reader.load_f32_mlx(f"{src_prefix}.experts.gate_up_proj")
    w_s_g = reader.load_f32_mlx(f"{src_prefix}.shared_expert.gate_proj.weight")  # [512, 2048]
    w_s_u = reader.load_f32_mlx(f"{src_prefix}.shared_expert.up_proj.weight")    # [512, 2048]
    w_s_gu = mx.concatenate([w_s_g, w_s_u], axis=0)[None, :, :]                  # [1, 1024, 2048]
    all_gu = mx.concatenate([w_gu, w_s_gu], axis=0)                              # [257, 1024, 2048]
    # Interleave gate[r], up[r] -> [257, 512, 2, 2048] -> [257, 1024, 2048]
    g_part = all_gu[:, :512, :]
    u_part = all_gu[:, 512:, :]
    interleaved = mx.stack([g_part, u_part], axis=2).reshape(257, 1024, 2048)
    writer.write_q4(f"{dst_prefix}.gate_up", interleaved)
    del w_gu, all_gu, g_part, u_part, interleaved

    # Down proj: [257, 2048, 512]
    w_dn = reader.load_f32_mlx(f"{src_prefix}.experts.down_proj")
    w_s_d = reader.load_f32_mlx(f"{src_prefix}.shared_expert.down_proj.weight")[None, :, :]
    all_dn = mx.concatenate([w_dn, w_s_d], axis=0)
    writer.write_q4(f"{dst_prefix}.down", all_dn)
    del w_dn, all_dn


def write_full_attn(writer: BinWriter, reader: RawSafetensorReader, src_prefix: str, dst_prefix: str):
    w_q = reader.load_f32_mlx(f"{src_prefix}.q_proj.weight")
    w_k = reader.load_f32_mlx(f"{src_prefix}.k_proj.weight")
    w_v = reader.load_f32_mlx(f"{src_prefix}.v_proj.weight")
    w_idx = reader.load_f32_mlx(f"{src_prefix}.indexer.index_qk_proj.weight")
    fused = mx.concatenate([w_q, w_k, w_v, w_idx], axis=0)  # [9856, 2048]
    writer.write_q4(f"{dst_prefix}.qkv_idx", fused)
    writer.write_f32(f"{dst_prefix}.q_norm", 1.0 + reader.load_f32_mlx(f"{src_prefix}.q_norm.weight"))
    writer.write_f32(f"{dst_prefix}.k_norm", 1.0 + reader.load_f32_mlx(f"{src_prefix}.k_norm.weight"))
    writer.write_f32(f"{dst_prefix}.idx_q_norm", 1.0 + reader.load_f32_mlx(f"{src_prefix}.indexer.q_layernorm.weight"))
    writer.write_f32(f"{dst_prefix}.idx_k_norm", 1.0 + reader.load_f32_mlx(f"{src_prefix}.indexer.k_layernorm.weight"))
    writer.write_q4(f"{dst_prefix}.o_proj", reader.load_f32_mlx(f"{src_prefix}.o_proj.weight"))


def write_linear_attn(writer: BinWriter, reader: RawSafetensorReader, src_prefix: str, dst_prefix: str):
    w_qkv = reader.load_f32_mlx(f"{src_prefix}.in_proj_qkv.weight")
    w_z = reader.load_f32_mlx(f"{src_prefix}.in_proj_z.weight")
    writer.write_q4(f"{dst_prefix}.in_qkvz", mx.concatenate([w_qkv, w_z], axis=0))  # [12288, 2048]
    w_a = reader.load_f32_mlx(f"{src_prefix}.in_proj_a.weight")
    w_b = reader.load_f32_mlx(f"{src_prefix}.in_proj_b.weight")
    writer.write_f16(f"{dst_prefix}.in_ab", mx.concatenate([w_a, w_b], axis=0))     # [64, 2048]
    w_conv = reader.load_f32_mlx(f"{src_prefix}.conv1d.weight")[:, 0, :]            # [8192, 4]
    writer.write_f32(f"{dst_prefix}.conv1d", w_conv)
    a_log = reader.load_f32_mlx(f"{src_prefix}.A_log")
    writer.write_f32(f"{dst_prefix}.neg_exp_A", -mx.exp(a_log))
    writer.write_f32(f"{dst_prefix}.dt_bias", reader.load_f32_mlx(f"{src_prefix}.dt_bias"))
    # NOTE: linear_attn.norm is Qwen4MoeTextRMSNormGated -> PLAIN weight (NO +1!)
    writer.write_f32(f"{dst_prefix}.norm", reader.load_f32_mlx(f"{src_prefix}.norm.weight"))
    writer.write_q4(f"{dst_prefix}.out_proj", reader.load_f32_mlx(f"{src_prefix}.out_proj.weight"))


def convert_core(reader: RawSafetensorReader, dst_dir: str, lm_head_bits: int = 4, hc_bits: int = 4):
    t0 = time.time()
    with open(os.path.join(SRC_DIR, "config.json")) as f:
        cfg = json.load(f)["text_config"]
    layer_types = cfg["layer_types"]

    core_path = os.path.join(dst_dir, "qwen4_core.bin")
    w = BinWriter(core_path)

    print("Converting embed_tokens (FP16)...")
    emb = reader.load_f32_mlx("model.language_model.embed_tokens.weight")
    w.write_f16("embed_tokens", emb)
    del emb

    print(f"Converting lm_head (Q{lm_head_bits}_g64)...")
    lm = reader.load_f32_mlx("lm_head.weight")
    if lm_head_bits == 8:
        w.write_q8("lm_head", lm)
    else:
        w.write_q4("lm_head", lm)
    del lm

    print("Converting final hyper_connection_mixer...")
    write_hc(w, reader, "model.language_model.hyper_connection_mixer", "final_hc", use_combine=False, hc_bits=hc_bits)

    # Layer 1 PLE dense weights & metadata
    print("Converting Layer 1 PLE metadata & dense projections...")
    ple_p = "model.language_model.layers.1.ple"
    for k, dst_k in [
        ("ple_embedding.layer_multipliers", "ple.multipliers"),
        ("ple_embedding.ngram_heads_offsets", "ple.offsets"),
        ("ple_embedding.ngram_heads_vocab_sizes", "ple.vocab_sizes"),
    ]:
        arr = np.array(reader.load_f32_mlx(f"{ple_p}.{k}"), dtype=np.int64)
        w.write_array(dst_k, arr, "i64")
    w.write_q4("ple.key_proj", reader.load_f32_mlx(f"{ple_p}.key_proj.weight"))
    w.write_q4("ple.value_proj", reader.load_f32_mlx(f"{ple_p}.value_proj.weight"))
    w.write_f32("ple.norm_key", 1.0 + reader.load_f32_mlx(f"{ple_p}.norm_key.weight"))
    w.write_f32("ple.norm_query", 1.0 + reader.load_f32_mlx(f"{ple_p}.norm_query.weight"))
    w.write_f32("ple.norm_conv", 1.0 + reader.load_f32_mlx(f"{ple_p}.norm_conv.weight"))
    w.write_f32("ple.conv1d", reader.load_f32_mlx(f"{ple_p}.conv1d.weight")[:, 0, :])

    # 40 Transformer layers
    for i in range(40):
        lt0 = time.time()
        sp = f"model.language_model.layers.{i}"
        dp = f"L{i}"
        write_hc(w, reader, f"{sp}.attn_hyper_connection", f"{dp}.attn_hc", use_combine=True, hc_bits=hc_bits)
        if layer_types[i] == "linear_attention":
            write_linear_attn(w, reader, f"{sp}.linear_attn", f"{dp}.lin")
        else:
            write_full_attn(w, reader, f"{sp}.self_attn", f"{dp}.attn")
        write_hc(w, reader, f"{sp}.mlp_hyper_connection", f"{dp}.mlp_hc", use_combine=True, hc_bits=hc_bits)
        write_moe(w, reader, f"{sp}.mlp", f"{dp}.moe")
        mx.clear_cache()
        print(f"  Layer {i:2d}/39 ({layer_types[i]:16s}) done in {time.time()-lt0:.2f}s  [core size={w.offset/1e9:.2f} GB]")

    # MTP Layer
    print("Converting MTP layer...")
    w.write_f32("mtp.enorm", 1.0 + reader.load_f32_mlx("mtp.pre_fc_norm_embedding.weight"))
    w.write_f32("mtp.hnorm", 1.0 + reader.load_f32_mlx("mtp.pre_fc_norm_hidden.weight"))
    w.write_q4("mtp.e_proj", reader.load_f32_mlx("mtp.fc_embedding.weight"))
    w.write_q4("mtp.h_proj", reader.load_f32_mlx("mtp.fc_hidden.weight"))
    write_hc(w, reader, "mtp.layers.0.attn_hyper_connection", "mtp.attn_hc", use_combine=True, hc_bits=hc_bits)
    write_full_attn(w, reader, "mtp.layers.0.self_attn", "mtp.attn")
    write_hc(w, reader, "mtp.layers.0.mlp_hyper_connection", "mtp.mlp_hc", use_combine=True, hc_bits=hc_bits)
    write_moe(w, reader, "mtp.layers.0.mlp", "mtp.moe")
    write_hc(w, reader, "mtp.hyper_connection_mixer", "mtp.final_hc", use_combine=False, hc_bits=hc_bits)

    total_bytes = w.finish()
    print(f"Core weights written: {core_path} ({total_bytes / 1e9:.3f} GB) in {time.time() - t0:.1f}s")
    return w.entries, total_bytes


def convert_ple(reader: RawSafetensorReader, dst_dir: str):
    """
    Convert 128 PLE shards ([1250028, 128] each -> 160,003,584 rows total) to
    Q8 symmetric per 128-dim row:
      qwen4_ple.bin layout:
        [0 .. 160003584*128)                : int8[160003584, 128]  (20.48 GB)
        [aligned .. +160003584*2)           : f16[160003584]        (0.32 GB)
    """
    t0 = time.time()
    TOTAL_ROWS = 128 * 1250028
    DIM = 128
    ple_path = os.path.join(dst_dir, "qwen4_ple.bin")
    scales_all = np.empty(TOTAL_ROWS, dtype=np.float16)

    with open(ple_path, "wb") as f:
        for s_idx in range(128):
            tname = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            u16, shape = reader.load_raw_u16_np(tname)
            assert shape == [1250028, 128]
            # Quantize in chunks of 250k rows on GPU via MLX
            row_start = s_idx * 1250028
            step = 250000
            for r0 in range(0, 1250028, step):
                r1 = min(r0 + step, 1250028)
                arr = mx.array(u16[r0:r1])
                f32 = (arr.astype(mx.uint32) << 16).view(mx.float32)
                amax = mx.max(mx.abs(f32), axis=-1, keepdims=True)
                sc = amax / 127.0
                inv_sc = mx.where(sc > 1e-12, 1.0 / sc, 0.0)
                q = mx.clip(mx.round(f32 * inv_sc), -127.0, 127.0).astype(mx.int8)
                sc16 = sc[:, 0].astype(mx.float16)
                mx.eval(q, sc16)
                f.write(memoryview(np.array(q, copy=False)).cast("B"))
                scales_all[row_start + r0 : row_start + r1] = np.array(sc16, copy=False)
            if (s_idx + 1) % 16 == 0:
                mx.clear_cache()
                print(f"  PLE shard {s_idx+1:3d}/128 done ({time.time()-t0:.1f}s)")

        q_nbytes = f.tell()
        assert q_nbytes == TOTAL_ROWS * DIM
        rem = q_nbytes % ALIGN
        if rem:
            f.write(b"\x00" * (ALIGN - rem))
        s_off = f.tell()
        f.write(memoryview(scales_all).cast("B"))
        cur = f.tell()
        pad16k = (16384 - (cur % 16384)) % 16384
        if pad16k:
            f.write(b"\x00" * pad16k)
        total_bytes = f.tell()

    print(f"PLE weights written: {ple_path} ({total_bytes / 1e9:.3f} GB) in {time.time() - t0:.1f}s")
    return {
        "ple_q": {"offset": 0, "nbytes": TOTAL_ROWS * DIM, "dtype": "i8", "shape": [TOTAL_ROWS, DIM]},
        "ple_s": {"offset": s_off, "nbytes": TOTAL_ROWS * 2, "dtype": "f16", "shape": [TOTAL_ROWS]},
    }, total_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default=DST_DIR)
    ap.add_argument("--lm-head-bits", type=int, default=4, choices=[4, 8])
    ap.add_argument("--hc-bits", type=int, default=4, choices=[4, 8])
    ap.add_argument("--skip-ple", action="store_true")
    ap.add_argument("--only-ple", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    reader = RawSafetensorReader(SRC_DIR)
    manifest_path = os.path.join(args.dst, "manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}

    if not args.only_ple:
        core_entries, core_bytes = convert_core(reader, args.dst, lm_head_bits=args.lm_head_bits, hc_bits=args.hc_bits)
        manifest["arch"] = "qwen4"
        manifest["core_file"] = "qwen4_core.bin"
        manifest["core_nbytes"] = core_bytes
        manifest["lm_head_bits"] = args.lm_head_bits
        manifest["hc_bits"] = args.hc_bits
        manifest["core"] = core_entries
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    if not args.skip_ple:
        ple_entries, ple_bytes = convert_ple(reader, args.dst)
        manifest["ple_file"] = "qwen4_ple.bin"
        manifest["ple_nbytes"] = ple_bytes
        manifest["ple"] = ple_entries
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    print("Manifest saved to", manifest_path)


if __name__ == "__main__":
    main()

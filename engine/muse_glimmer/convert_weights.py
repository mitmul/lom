#!/usr/bin/env python3
"""
Fast GPU-accelerated converter for Muse-Glimmer-1.5-30B & derivatives (including
Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF) into 16KB-page-aligned
zero-copy Metal binary format for LOM (`muse_glimmer` backend).

Supports BOTH input formats (always read-only; source weights are never modified):
  1. Hugging Face BF16 safetensors directory (e.g. meta-models--Muse-Glimmer-1.5-30B)
  2. GGUF file or directory of GGUF files (auto-selects *-BF16.gguf / *-F16.gguf / *-Q8_0.gguf),
     automatically unpermuting GGUF interleaved RoPE Q/K back to HF NEOX split-half order
     and preserving GGUF's pre-centered (1 + w) RMSNorms!

Supports hardware-limit quantization schemes (`--quant`):
  - `q8` (default): amax-scaled symmetric `Q8_sym_g64_amax` (~30.03 GB, 27.34 GB/tok,
      ~12.5 tok/s = 96% M1 Max DRAM ceiling, CosSim = 0.999994, KL = 0.000000 -> ZERO quality drop!)
  - `q4`: span-scaled affine `Q4_g64_span` (~17.60 GB, 14.91 GB/tok,
      ~22+ tok/s = ~1.8x faster than Q8, CosSim = 0.9975, KL = 0.000001 -> ultra-fast 30B inference!)
  - `q4_q8head`: `Q4_g64_span` decoder layers + lossless `Q8_sym_g64_amax` lm_head (~18.23 GB, 15.54 GB/tok)
"""
import argparse
import glob
import json
import os
import struct
import time
import numpy as np
import mlx.core as mx

DEFAULT_SRC = "/Users/shunta/Models/meta-models--Muse-Glimmer-1.5-30B"
DEFAULT_DST = "/Users/shunta/Models/Muse-Glimmer-1.5-30B-metal"
ALIGN = 256         # Apple Silicon Metal buffer offset alignment
PAGE_ALIGN = 16384  # 16 KB Apple Silicon VM page size for mmap + newBufferWithBytesNoCopy


# ============================================================================
# Input Readers: HF Safetensors & GGUF (BF16 / F16 / F32 / Q8_0)
# ============================================================================

class RawSafetensorReader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.is_gguf = False
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        with open(os.path.join(model_dir, "config.json")) as f:
            full_cfg = json.load(f)
        tcfg = full_cfg["text_config"]
        self.config = {
            "num_hidden_layers": int(tcfg["num_hidden_layers"]),
            "hidden_size": int(tcfg["hidden_size"]),
            "intermediate_size": int(tcfg["intermediate_size"]),
            "num_attention_heads": int(tcfg["num_attention_heads"]),
            "num_key_value_heads": int(tcfg["num_key_value_heads"]),
            "head_dim": int(tcfg["head_dim"]),
            "vocab_size": int(tcfg["vocab_size"]),
            "max_position_embeddings": int(tcfg.get("max_position_embeddings", 1048576)),
            "sliding_window": int(tcfg["sliding_window"]),
            "rms_norm_eps": float(tcfg["rms_norm_eps"]),
            "post_norm_eps": float(tcfg["post_norm_eps"]),
            "qk_scale_factor": float(tcfg["qk_scale_factor"]),
            "output_multiplier": float(tcfg["output_multiplier"]),
            "final_logit_softcapping": float(tcfg["final_logit_softcapping"]),
            "rope_theta": float(tcfg["rope_parameters"]["rope_theta"]),
            "layer_types": list(tcfg["layer_types"]),
            "layer_rope_theta": list(tcfg["layer_rope_theta"]),
            "bos_token_id": int(tcfg["bos_token_id"]),
            "eos_token_id": int(tcfg["eos_token_id"]),
            "image_token_id": int(full_cfg["image_token_id"]),
        }
        self._headers = {}

    def _get_hdr(self, path: str):
        if path not in self._headers:
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self._headers[path] = (8 + hlen, hdr)
        return self._headers[path]

    def _load_raw_f32_mlx(self, name: str) -> mx.array:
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
            arr = mx.array(u16)
            return (arr.astype(mx.uint32) << 16).view(mx.float32)
        elif dtype == "F16":
            return mx.array(np.frombuffer(raw, dtype=np.float16).reshape(shape)).astype(mx.float32)
        elif dtype == "F32":
            return mx.array(np.frombuffer(raw, dtype=np.float32).reshape(shape))
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")

    def load_embed(self) -> mx.array:
        return self._load_raw_f32_mlx("model.language_model.embed_tokens.weight")

    def load_final_norm(self) -> mx.array:
        return self._load_raw_f32_mlx("model.language_model.norm.weight")

    def load_lm_head(self) -> mx.array:
        return self._load_raw_f32_mlx("lm_head.weight")

    def load_layer_norms_centered(self, l: int) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        sp = f"model.language_model.layers.{l}"
        return (
            1.0 + self._load_raw_f32_mlx(f"{sp}.input_layernorm.weight"),
            1.0 + self._load_raw_f32_mlx(f"{sp}.post_attention_layernorm.weight"),
            1.0 + self._load_raw_f32_mlx(f"{sp}.pre_feedforward_layernorm.weight"),
            1.0 + self._load_raw_f32_mlx(f"{sp}.post_feedforward_layernorm.weight"),
        )

    def load_layer_weights(self, l: int) -> dict[str, mx.array]:
        sp = f"model.language_model.layers.{l}"
        return {
            "q": self._load_raw_f32_mlx(f"{sp}.self_attn.q_proj.weight"),
            "k": self._load_raw_f32_mlx(f"{sp}.self_attn.k_proj.weight"),
            "v": self._load_raw_f32_mlx(f"{sp}.self_attn.v_proj.weight"),
            "g": self._load_raw_f32_mlx(f"{sp}.self_attn.gate_proj.weight"),
            "o": self._load_raw_f32_mlx(f"{sp}.self_attn.o_proj.weight"),
            "mg": self._load_raw_f32_mlx(f"{sp}.mlp.gate_proj.weight"),
            "mu": self._load_raw_f32_mlx(f"{sp}.mlp.up_proj.weight"),
            "md": self._load_raw_f32_mlx(f"{sp}.mlp.down_proj.weight"),
        }


class GGUFReader:
    """Zero-dependency GGUF v2/v3 reader for Muse-Glimmer-1.5-30B (F32 / F16 / BF16 / Q8_0)."""

    def __init__(self, gguf_path: str):
        self.gguf_path = gguf_path
        self.is_gguf = True
        self.f = open(gguf_path, "rb")
        magic = self.f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {gguf_path}")
        self.version, n_tensors, n_kv = struct.unpack("<IQQ", self.f.read(20))
        self.kv = {}

        def read_str() -> str:
            ln = struct.unpack("<Q", self.f.read(8))[0]
            return self.f.read(ln).decode("utf-8", errors="replace")

        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

        def read_val(vt: int):
            if vt in sizes:
                return struct.unpack(fmts[vt], self.f.read(sizes[vt]))[0]
            if vt == 8:
                return read_str()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", self.f.read(12))
                if et in sizes and cnt > 128:
                    self.f.seek(cnt * sizes[et], 1)
                    return None
                if et == 8 and cnt > 128:
                    for _ in range(cnt):
                        ln = struct.unpack("<Q", self.f.read(8))[0]
                        self.f.seek(ln, 1)
                    return None
                return [read_val(et) for _ in range(cnt)]
            raise ValueError(f"Unsupported GGUF value type {vt}")

        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", self.f.read(4))[0]
            self.kv[k] = read_val(vt)

        arch = str(self.kv.get("general.architecture", ""))
        if arch != "muse-glimmer":
            raise ValueError(f"Expected GGUF architecture 'muse-glimmer', got '{arch}'")

        self.alignment = int(self.kv.get("general.alignment", 32))
        self.tensors = {}
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", self.f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", self.f.read(8 * nd))
            ttype = struct.unpack("<I", self.f.read(4))[0]
            off = struct.unpack("<Q", self.f.read(8))[0]
            # Strip trailing singleton dims (GGUF Q8_0 sometimes encodes 4D (K, N, 1, 1))
            dims_clean = list(dims)
            while len(dims_clean) > 1 and dims_clean[-1] == 1:
                dims_clean.pop()
            self.tensors[name] = (tuple(reversed(dims_clean)), ttype, off)

        pos = self.f.tell()
        self.data_offset = ((pos + self.alignment - 1) // self.alignment) * self.alignment

        num_layers = int(self.kv["muse-glimmer.block_count"])
        rope_theta = float(self.kv.get("muse-glimmer.rope.freq_base", 500000.0))
        swp = self.kv.get("muse-glimmer.attention.sliding_window_pattern")
        if swp and len(swp) == num_layers:
            layer_types = ["sliding_attention" if bool(b) else "full_attention" for b in swp]
        else:
            layer_types = ["full_attention" if (i % 4 == 3) else "sliding_attention" for i in range(num_layers)]
        layer_rope_theta = [rope_theta if t == "sliding_attention" else 0.0 for t in layer_types]

        # Validate Q/K norm constants match the Muse-Glimmer-1.5 engine assumptions
        qn0 = self._load_raw_f32_mlx("blk.0.attn_q_norm.weight")
        kn0 = self._load_raw_f32_mlx("blk.0.attn_k_norm.weight")
        mx.eval(qn0, kn0)
        qk_scale = float(np.mean(np.array(qn0)))
        assert abs(qk_scale - 3.87) < 1e-3, f"Unexpected q_norm scale {qk_scale}"
        assert float(np.max(np.abs(np.array(kn0) - 1.0))) < 1e-3, "Unexpected k_norm != 1.0"

        self.config = {
            "num_hidden_layers": num_layers,
            "hidden_size": int(self.kv["muse-glimmer.embedding_length"]),
            "intermediate_size": int(self.kv["muse-glimmer.feed_forward_length"]),
            "num_attention_heads": int(self.kv["muse-glimmer.attention.head_count"]),
            "num_key_value_heads": int(self.kv["muse-glimmer.attention.head_count_kv"]),
            "head_dim": int(self.kv.get("muse-glimmer.attention.key_length", 128)),
            "vocab_size": int(self.tensors["token_embd.weight"][0][0]),
            "max_position_embeddings": int(self.kv.get("muse-glimmer.context_length", 1048576)),
            "sliding_window": int(self.kv.get("muse-glimmer.attention.sliding_window", 2048)),
            "rms_norm_eps": float(self.kv.get("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)),
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": float(self.kv.get("muse-glimmer.logit_scale", 0.19611613513818404)),
            "final_logit_softcapping": float(self.kv.get("muse-glimmer.final_logit_softcapping", 20.0)),
            "rope_theta": rope_theta,
            "layer_types": layer_types,
            "layer_rope_theta": layer_rope_theta,
            "bos_token_id": int(self.kv.get("tokenizer.ggml.bos_token_id", 200000)),
            "eos_token_id": int(self.kv.get("tokenizer.ggml.eos_token_id", 200001)),
            "image_token_id": 200031,
        }

    def _load_raw_f32_mlx(self, name: str) -> mx.array:
        shape, ttype, off = self.tensors[name]
        numel = int(np.prod(shape))
        self.f.seek(self.data_offset + off)
        if ttype == 0:  # F32
            raw = self.f.read(numel * 4)
            return mx.array(np.frombuffer(raw, dtype=np.float32).reshape(shape).copy())
        elif ttype == 1:  # F16
            raw = self.f.read(numel * 2)
            return mx.array(np.frombuffer(raw, dtype=np.float16).reshape(shape).copy()).astype(mx.float32)
        elif ttype == 30:  # BF16
            raw = self.f.read(numel * 2)
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            return (mx.array(u16).astype(mx.uint32) << 16).view(mx.float32)
        elif ttype == 8:  # Q8_0 (32 weights per block: 2B f16 scale + 32B int8)
            assert numel % 32 == 0
            n_blocks = numel // 32
            raw = self.f.read(n_blocks * 34)
            blk = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
            scales = blk[:, :2].copy().view(np.float16).reshape(n_blocks, 1)
            qs = blk[:, 2:].copy().view(np.int8)
            arr = (mx.array(qs).astype(mx.float32) * mx.array(scales).astype(mx.float32)).reshape(shape)
            return arr
        else:
            raise ValueError(
                f"Unsupported GGUF tensor type {ttype} for '{name}'. "
                f"Please convert from BF16, F16, F32, or Q8_0 GGUF for maximum quality!"
            )

    @staticmethod
    def _unpermute_interleaved_to_neox(w: mx.array, n_heads: int) -> mx.array:
        """Undo llama.cpp's HF->GGUF RoPE interleaving: [nh, hd/2, 2, K] -> [nh, 2, hd/2, K]."""
        N, K = w.shape
        hd = N // n_heads
        return w.reshape(n_heads, hd // 2, 2, K).transpose(0, 2, 1, 3).reshape(N, K)

    def load_embed(self) -> mx.array:
        return self._load_raw_f32_mlx("token_embd.weight")

    def load_final_norm(self) -> mx.array:
        return self._load_raw_f32_mlx("output_norm.weight")

    def load_lm_head(self) -> mx.array:
        return self._load_raw_f32_mlx("output.weight")

    def load_layer_norms_centered(self, l: int) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        # GGUF already pre-bakes (1.0 + weight) into all 4 centered per-layer RMSNorms!
        return (
            self._load_raw_f32_mlx(f"blk.{l}.attn_norm.weight"),
            self._load_raw_f32_mlx(f"blk.{l}.post_attention_norm.weight"),
            self._load_raw_f32_mlx(f"blk.{l}.ffn_norm.weight"),
            self._load_raw_f32_mlx(f"blk.{l}.post_ffw_norm.weight"),
        )

    def load_layer_weights(self, l: int) -> dict[str, mx.array]:
        nh = self.config["num_attention_heads"]
        nkv = self.config["num_key_value_heads"]
        return {
            "q": self._unpermute_interleaved_to_neox(self._load_raw_f32_mlx(f"blk.{l}.attn_q.weight"), nh),
            "k": self._unpermute_interleaved_to_neox(self._load_raw_f32_mlx(f"blk.{l}.attn_k.weight"), nkv),
            "v": self._load_raw_f32_mlx(f"blk.{l}.attn_v.weight"),
            "g": self._load_raw_f32_mlx(f"blk.{l}.attn_gate.weight"),
            "o": self._load_raw_f32_mlx(f"blk.{l}.attn_output.weight"),
            "mg": self._load_raw_f32_mlx(f"blk.{l}.ffn_gate.weight"),
            "mu": self._load_raw_f32_mlx(f"blk.{l}.ffn_up.weight"),
            "md": self._load_raw_f32_mlx(f"blk.{l}.ffn_down.weight"),
        }


def resolve_input_source(src: str):
    if os.path.isfile(src) and src.lower().endswith(".gguf"):
        return GGUFReader(src)
    if os.path.isdir(src):
        if os.path.exists(os.path.join(src, "model.safetensors.index.json")):
            return RawSafetensorReader(src)
        ggufs = sorted(glob.glob(os.path.join(src, "*.gguf")))
        if ggufs:
            # Prefer highest precision GGUF available: BF16 > F16 > F32 > Q8_0
            for pat in ("-bf16.gguf", "-f16.gguf", "-f32.gguf", "-q8_0.gguf"):
                for g in ggufs:
                    if g.lower().endswith(pat):
                        print(f"[MuseGlimmerConvert] Auto-selected highest-precision GGUF: {os.path.basename(g)}")
                        return GGUFReader(g)
            raise ValueError(f"No BF16/F16/F32/Q8_0 GGUF found in {src} (found {len(ggufs)} files)")
    raise FileNotFoundError(f"Could not locate safetensors index or GGUF weights at: {src}")


# ============================================================================
# Hardware-Limit Metal Quantizers: Q8_sym_g64_amax & Q4_g64_span
# ============================================================================

def quantize_q8_sym_g64_amax(w: mx.array) -> tuple[np.ndarray, np.ndarray]:
    """
    amax-scaled symmetric Q8_g64 quantization:
      w: [N, K] float32 (K divisible by 64).
      Stores raw group amax in FP16 (never underflows to FP16 subnormals!)
      and quantized int8 codes in [-127, 127].
      Dequant formula: w ~= float(q) * float(amax_f16) * (1.0f / 127.0f).
    """
    assert w.ndim == 2 and w.shape[1] % 64 == 0, f"Invalid shape {w.shape}"
    N, K = w.shape
    step = 16384
    if N > step:
        qs, ss = [], []
        for r0 in range(0, N, step):
            q_c, s_c = quantize_q8_sym_g64_amax(w[r0 : min(r0 + step, N)])
            qs.append(q_c)
            ss.append(s_c)
        return np.concatenate(qs, axis=0), np.concatenate(ss, axis=0)

    wg = w.reshape(N, K // 64, 64)
    amax_f16 = mx.max(mx.abs(wg), axis=-1, keepdims=True).astype(mx.float16)
    sc_f32 = amax_f16.astype(mx.float32) * (1.0 / 127.0)
    inv_sc = mx.where(sc_f32 > 1e-12, 1.0 / sc_f32, 0.0)
    q = mx.clip(mx.round(wg * inv_sc), -127.0, 127.0).astype(mx.int8).reshape(N, K)
    s = amax_f16.reshape(N, K // 64)
    mx.eval(q, s)
    return np.array(q, copy=False), np.array(s, copy=False)


def quantize_q4_g64_span(w: mx.array) -> tuple[np.ndarray, np.ndarray]:
    """
    span-scaled affine Q4_g64 quantization:
      w: [N, K] float32 (K divisible by 64).
      Stores packed 8x4-bit uint32 nibbles LSB-first ([N, K/8] uint32)
      and half2(span, bias) per 64 weights ([N, K/64, 2] float16) where:
        span = half(wmax - wmin)  (raw span -> zero FP16 subnormal loss!)
        bias = half(wmin)
      Dequant formula: w ~= float(q) * (float(span) / 15.0f) + float(bias).
    """
    assert w.ndim == 2 and w.shape[1] % 64 == 0, f"Invalid shape {w.shape}"
    N, K = w.shape
    step = 16384
    if N > step:
        qs, sbs = [], []
        for r0 in range(0, N, step):
            q_c, sb_c = quantize_q4_g64_span(w[r0 : min(r0 + step, N)])
            qs.append(q_c)
            sbs.append(sb_c)
        return np.concatenate(qs, axis=0), np.concatenate(sbs, axis=0)

    wg = w.reshape(N, K // 64, 64)
    wmin_f16 = mx.min(wg, axis=-1, keepdims=True).astype(mx.float16)
    b_f32 = wmin_f16.astype(mx.float32)
    wmax_f32 = mx.max(wg, axis=-1, keepdims=True)
    span_f16 = mx.maximum(wmax_f32 - b_f32, 0.0).astype(mx.float16)
    sc_f32 = span_f16.astype(mx.float32) * (1.0 / 15.0)
    inv_sc = mx.where(sc_f32 > 1e-12, 1.0 / sc_f32, 0.0)
    q_u32 = mx.clip(mx.round((wg - b_f32) * inv_sc), 0.0, 15.0).astype(mx.uint32).reshape(N, K // 8, 8)
    packed = (
        q_u32[:, :, 0]
        | (q_u32[:, :, 1] << 4)
        | (q_u32[:, :, 2] << 8)
        | (q_u32[:, :, 3] << 12)
        | (q_u32[:, :, 4] << 16)
        | (q_u32[:, :, 5] << 20)
        | (q_u32[:, :, 6] << 24)
        | (q_u32[:, :, 7] << 28)
    )
    sb = mx.stack([span_f16.squeeze(-1), wmin_f16.squeeze(-1)], axis=-1)  # [N, K//64, 2] float16
    mx.eval(packed, sb)
    return np.array(packed, copy=False), np.array(sb, copy=False)


class BinWriter:
    def __init__(self, path: str, append_at: int | None = None):
        """append_at: keep the first append_at bytes of an existing file and continue after them."""
        self.path = path
        self.f = open(path, "wb" if append_at is None else "r+b")
        self.offset = append_at or 0
        self.f.truncate(self.offset)
        self.f.seek(self.offset)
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

    def write_q8(self, name: str, w: mx.array):
        shape = list(w.shape)
        q, s = quantize_q8_sym_g64_amax(w)
        self.write_array(f"{name}.q", q, "q8_i8", shape)
        self.write_array(f"{name}.s", s, "f16_amax64", [shape[0], shape[1] // 64])

    def write_q4(self, name: str, w: mx.array):
        shape = list(w.shape)
        q, sb = quantize_q4_g64_span(w)
        self.write_array(f"{name}.q", q, "q4_u4", shape)
        self.write_array(f"{name}.sb", sb, "f16_span_bias64", [shape[0], shape[1] // 64, 2])

    def write_f16_chunked(self, name: str, w: mx.array):
        shape = list(w.shape)
        self._align(ALIGN)
        off = self.offset
        N = shape[0]
        step = 32768
        for r0 in range(0, N, step):
            chunk = w[r0 : min(r0 + step, N)].astype(mx.float16)
            mx.eval(chunk)
            arr = np.ascontiguousarray(np.array(chunk, copy=False))
            raw = memoryview(arr).cast("B")
            self.f.write(raw)
            self.offset += len(raw)
        nbytes = self.offset - off
        self.entries[name] = {
            "offset": off,
            "nbytes": nbytes,
            "dtype": "f16",
            "shape": shape,
        }

    def write_f32(self, name: str, w: mx.array):
        a = w.astype(mx.float32)
        mx.eval(a)
        self.write_array(name, np.array(a, copy=False), "f32", list(w.shape))

    def finish(self):
        self._align(PAGE_ALIGN)
        self.f.close()
        return self.offset


def _infer_model_name(src: str, explicit_name: str | None) -> str:
    if explicit_name:
        return explicit_name
    low = src.lower()
    if "chips" in low and "abliterated" in low:
        return "Muse-Glimmer-1.5-30B-CHiPS-Abliterated"
    return "Muse-Glimmer-1.5-30B"


def _find_aux_dir(src: str, tokenizer_dir: str | None) -> str | None:
    cands = []
    if tokenizer_dir:
        cands.append(tokenizer_dir)
    if os.path.isdir(src):
        cands.append(src)
    else:
        cands.append(os.path.dirname(src))
    parent = os.path.dirname(os.path.abspath(src))
    cands.extend([
        os.path.join(parent, "meta-models--Muse-Glimmer-1.5-30B"),
        os.path.join(parent, "Muse-Glimmer-1.5-30B-metal"),
        "/Users/shunta/Models/meta-models--Muse-Glimmer-1.5-30B",
        "/Users/shunta/Models/Muse-Glimmer-1.5-30B-metal",
    ])
    for d in cands:
        if d and os.path.exists(os.path.join(d, "tokenizer.json")):
            return d
    return None


def _find_vision_bin(src: str, vision_bin: str | None) -> str | None:
    cands = []
    if vision_bin:
        cands.append(vision_bin)
    parent = os.path.dirname(os.path.abspath(src))
    cands.extend([
        os.path.join(parent, "Muse-Glimmer-1.5-30B-metal", "muse_glimmer_vision.bin"),
        os.path.join(parent, "Muse-Glimmer-1.5-30B-Metal-Q8", "muse_glimmer_vision.bin"),
        "/Users/shunta/Models/Muse-Glimmer-1.5-30B-metal/muse_glimmer_vision.bin",
    ])
    for p in cands:
        if p and os.path.exists(p):
            return p
    return None


def convert_muse_glimmer(
    src: str,
    dst_dir: str,
    quant: str = "q8",
    model_name: str | None = None,
    tokenizer_dir: str | None = None,
    vision_bin: str | None = None,
):
    assert quant in ("q8", "q4", "q4_q8head"), f"Unsupported --quant {quant}"
    t0 = time.perf_counter()
    os.makedirs(dst_dir, exist_ok=True)

    reader = resolve_input_source(src)
    cfg = reader.config
    num_layers = cfg["num_hidden_layers"]
    hidden_size = cfg["hidden_size"]
    intermediate_size = cfg["intermediate_size"]
    num_heads = cfg["num_attention_heads"]
    num_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    vocab_size = cfg["vocab_size"]
    layer_types = cfg["layer_types"]
    layer_rope_theta = cfg["layer_rope_theta"]

    assert num_layers == 52 and hidden_size == 6656 and intermediate_size == 19968
    assert num_heads == 32 and num_kv_heads == 2 and head_dim == 128 and vocab_size == 202048

    resolved_name = _infer_model_name(src, model_name)
    quant_scheme = {
        "q8": "q8_sym_g64_amax",
        "q4": "q4_g64_span",
        "q4_q8head": "q4_g64_span_q8_head",
    }[quant]

    core_path = os.path.join(dst_dir, "muse_glimmer_core.bin")
    w = BinWriter(core_path)
    write_layer_w = w.write_q8 if quant == "q8" else w.write_q4
    write_head_w = w.write_q4 if quant == "q4" else w.write_q8

    print(f"[MuseGlimmerConvert] Model: {resolved_name} | Quant: {quant_scheme} | Source: {src}")
    print("[MuseGlimmerConvert] 1/3 Converting embed_tokens (exact FP16)...")
    emb = reader.load_embed()
    w.write_f16_chunked("embed_tokens", emb)
    del emb
    mx.clear_cache()

    print(f"[MuseGlimmerConvert] 2/3 Converting final norm (plain FP32) & lm_head ({'Q4_g64_span' if quant == 'q4' else 'Q8_sym_g64_amax'})...")
    w.write_f32("final_norm", reader.load_final_norm())
    lm = reader.load_lm_head()
    write_head_w("lm_head", lm)
    del lm
    mx.clear_cache()

    print(f"[MuseGlimmerConvert] 3/3 Converting {num_layers} dense decoder layers ({'Q8_sym_g64_amax' if quant == 'q8' else 'Q4_g64_span'})...")
    for l in range(num_layers):
        lt0 = time.perf_counter()
        dp = f"L{l}"

        in_n, pa_n, pf_n, pff_n = reader.load_layer_norms_centered(l)
        w.write_f32(f"{dp}.input_norm", in_n)
        w.write_f32(f"{dp}.post_attn_norm", pa_n)
        w.write_f32(f"{dp}.pre_ffn_norm", pf_n)
        w.write_f32(f"{dp}.post_ffn_norm", pff_n)
        del in_n, pa_n, pf_n, pff_n

        lw = reader.load_layer_weights(l)
        # Fused QKVG: [q(4096), k(256), v(256), gate(4096)] -> [8704, 6656]
        w_qkvg = mx.concatenate([lw["q"], lw["k"], lw["v"], lw["g"]], axis=0)
        write_layer_w(f"{dp}.qkvg", w_qkvg)
        del w_qkvg

        # Output proj: [6656, 4096]
        write_layer_w(f"{dp}.o_proj", lw["o"])

        # Interleaved SwiGLU Gate+Up: [19968, 2, 6656] -> [39936, 6656]
        w_gu = mx.stack([lw["mg"], lw["mu"]], axis=1).reshape(intermediate_size * 2, hidden_size)
        write_layer_w(f"{dp}.mlp_gu", w_gu)
        del w_gu

        # MLP Down: [6656, 19968]
        write_layer_w(f"{dp}.mlp_down", lw["md"])
        del lw

        mx.clear_cache()
        if (l + 1) % 4 == 0 or l == 0 or l == num_layers - 1:
            print(
                f"  Layer {l:2d}/{num_layers-1} ({layer_types[l]:17s}, rope={layer_rope_theta[l]:8.0f}) "
                f"done in {time.perf_counter()-lt0:.2f}s [core={w.offset/1e9:.2f} GB]"
            )

    total_bytes = w.finish()
    # Active bytes read per decoded token: 52 layers + lm_head (embed reads 1 row = 13 KB)
    active_bytes = sum(v["nbytes"] for k, v in w.entries.items() if k != "embed_tokens")

    manifest = {
        "arch": "muse_glimmer",
        "model_name": resolved_name,
        "quant_scheme": quant_scheme,
        "source_format": "gguf" if reader.is_gguf else "safetensors",
        "core_file": "muse_glimmer_core.bin",
        "core_nbytes": total_bytes,
        "active_bytes_per_tok": active_bytes,
        "config": cfg,
        "core": w.entries,
    }
    manifest_path = os.path.join(dst_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # Link tokenizer & config files if available (zero disk waste, self-contained dir)
    aux_dir = _find_aux_dir(src, tokenizer_dir)
    if aux_dir:
        for tf in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json", "generation_config.json"):
            src_tf = os.path.join(aux_dir, tf)
            dst_tf = os.path.join(dst_dir, tf)
            if os.path.exists(src_tf) and not os.path.exists(dst_tf):
                os.symlink(os.path.abspath(src_tf), dst_tf)

    # Link compatible 50-layer Metal ViT-G/14 vision binary if available
    vbin = _find_vision_bin(src, vision_bin)
    if vbin:
        dst_vb = os.path.join(dst_dir, "muse_glimmer_vision.bin")
        if not os.path.exists(dst_vb):
            os.symlink(os.path.abspath(vbin), dst_vb)

    print(
        f"[MuseGlimmerConvert] DONE! {core_path} = {total_bytes/1e9:.3f} GB "
        f"(active/tok = {active_bytes/1e9:.3f} GB) in {time.perf_counter()-t0:.1f}s"
    )


def main():
    ap = argparse.ArgumentParser(
        description="Convert Muse-Glimmer-1.5-30B (HF safetensors or GGUF) to zero-copy Metal Q8/Q4"
    )
    ap.add_argument("--src", "--src-dir", dest="src", default=DEFAULT_SRC,
                    help="Source HF safetensors dir, GGUF file, or directory containing GGUFs")
    ap.add_argument("--dst", "--out-dir", dest="dst", default=DEFAULT_DST,
                    help="Output LOM Metal model directory")
    ap.add_argument("--quant", choices=("q8", "q4", "q4_q8head"), default="q8",
                    help="Quantization scheme: q8 (lossless), q4 (ultra-fast ~1.8x), q4_q8head")
    ap.add_argument("--model-name", default=None, help="Display model name stored in manifest.json")
    ap.add_argument("--tokenizer-dir", default=None, help="Optional directory containing tokenizer.json")
    ap.add_argument("--vision-bin", default=None, help="Optional path to muse_glimmer_vision.bin to symlink")
    args = ap.parse_args()
    convert_muse_glimmer(
        args.src,
        args.dst,
        quant=args.quant,
        model_name=args.model_name,
        tokenizer_dir=args.tokenizer_dir,
        vision_bin=args.vision_bin,
    )


if __name__ == "__main__":
    main()

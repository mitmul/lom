#!/usr/bin/env python3
"""
Convert Muse-Glimmer-1.5-30B Perception Encoder (50-layer ViT-G/14 + vision_adapter + vision_projection)
from BF16 safetensors into a single 16KB-page-aligned zero-copy Metal binary (`muse_glimmer_vision.bin`, ~3.84 GB).
Lazy-loaded by LOM only when an image or PDF is attached (0 MB RAM & 0 ms startup for text-only chats).

Format (little-endian):
  Bytes [0..131072): Header (128 KB, room for up to ~1200 tensors)
    - magic[8] = b"MG15VIS1"
    - 14 x uint32: version, depth(50), hidden_size(1536), num_heads(16), intermediate_size(8960),
                   out_hidden_size(6144), projector_hidden_size(4096), llm_hidden_size(6656),
                   patch_size(14), patch_temporal(2), merge_size(2), pos_emb_side(32),
                   use_ij_pos_encoding(1), num_tensors
    - layer_is_full[64]: uint8 (1 if full_attention, 0 if window_attention)
    - num_tensors x TensorEntry (104 bytes each):
        name[64], uint64 offset, uint64 nbytes, uint32 dtype (0=FP32, 1=FP16), uint32 ndim, uint32 shape[4]
  Bytes [131072..): 256B-aligned tensor payloads, padded to 16384B page boundary for Metal NoCopy mmap.
"""
import argparse
import json
import os
import struct
import time
from pathlib import Path
import numpy as np

DEFAULT_SRC = "/Users/shunta/Models/meta-models--Muse-Glimmer-1.5-30B"
DEFAULT_OUT = "/Users/shunta/Models/Muse-Glimmer-1.5-30B-metal/muse_glimmer_vision.bin"

HEADER_BYTES = 131072
TENSOR_ALIGN = 256
PAGE_ALIGN = 16384


class SafetensorsReader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._hdrs = {}

    def load_f32(self, name: str) -> np.ndarray:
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
        dt = info["dtype"]
        sh = info["shape"]
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(sh)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(sh).astype(np.float32)
        elif dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
        else:
            raise ValueError(f"Unsupported dtype {dt} for {name}")


def align_up(v: int, a: int) -> int:
    return (v + a - 1) // a * a


def convert_vision(src_dir: str, out_path: str):
    t0 = time.perf_counter()
    cfg = json.load(open(os.path.join(src_dir, "config.json")))
    vcfg = cfg["vision_config"]
    tcfg = cfg["text_config"]

    depth = int(vcfg["num_hidden_layers"])
    hidden_size = int(vcfg["hidden_size"])
    num_heads = int(vcfg["num_attention_heads"])
    intermediate_size = int(vcfg["intermediate_size"])
    out_hidden_size = int(cfg["out_hidden_size"])
    proj_hidden_size = int(cfg["projector_hidden_size"])
    llm_hidden_size = int(tcfg["hidden_size"])
    patch_size = int(vcfg["patch_size"])
    patch_temporal = int(vcfg["patch_temporal"])
    merge_size = int(vcfg["merge_size"])
    pos_emb_side = int(vcfg["pos_emb_height"])
    use_ij = 1 if vcfg.get("use_ij_pos_encoding", False) else 0
    layer_types = list(vcfg["layer_types"])
    assert len(layer_types) == depth and depth == 50

    reader = SafetensorsReader(src_dir)
    entries = []
    payload_chunks = []
    cur_off = HEADER_BYTES

    def add_tensor(short_name: str, arr: np.ndarray, as_f16: bool):
        nonlocal cur_off
        if as_f16:
            buf = np.ascontiguousarray(arr.astype(np.float16))
            dt = 1
        else:
            buf = np.ascontiguousarray(arr.astype(np.float32))
            dt = 0
        raw = buf.tobytes()
        cur_off = align_up(cur_off, TENSOR_ALIGN)
        entries.append((short_name, cur_off, len(raw), dt, buf.shape))
        payload_chunks.append((cur_off, raw))
        cur_off += len(raw)

    print(f"[MuseVisionConvert] Converting 50-layer ViT-G/14 + Adapter + Projection from {src_dir}...")
    add_tensor("patch_embedding.weight", reader.load_f32("model.vision_tower.patch_embedder.patch_embedding.weight"), True)
    add_tensor("position_embedding.weight", reader.load_f32("model.vision_tower.patch_embedder.position_embedding_table.weight"), True)
    add_tensor("ln_pre.weight", reader.load_f32("model.vision_tower.ln_pre.weight"), False)
    add_tensor("ln_pre.bias", reader.load_f32("model.vision_tower.ln_pre.bias"), False)

    for l in range(depth):
        p = f"model.vision_tower.layers.{l}"
        dp = f"L{l}"
        add_tensor(f"{dp}.norm1.weight", reader.load_f32(f"{p}.norm1.weight"), False)
        add_tensor(f"{dp}.norm1.bias", reader.load_f32(f"{p}.norm1.bias"), False)
        # Fuse q_proj, k_proj, v_proj -> single [4608, 1536] FP16 GEMM + [4608] FP32 bias!
        wq = reader.load_f32(f"{p}.attn.q_proj.weight")
        wk = reader.load_f32(f"{p}.attn.k_proj.weight")
        wv = reader.load_f32(f"{p}.attn.v_proj.weight")
        add_tensor(f"{dp}.qkv.weight", np.concatenate([wq, wk, wv], axis=0), True)
        bq = reader.load_f32(f"{p}.attn.q_proj.bias")
        bk = reader.load_f32(f"{p}.attn.k_proj.bias")
        bv = reader.load_f32(f"{p}.attn.v_proj.bias")
        add_tensor(f"{dp}.qkv.bias", np.concatenate([bq, bk, bv], axis=0), False)
        add_tensor(f"{dp}.proj.weight", reader.load_f32(f"{p}.attn.proj.weight"), True)
        add_tensor(f"{dp}.proj.bias", reader.load_f32(f"{p}.attn.proj.bias"), False)
        add_tensor(f"{dp}.norm2.weight", reader.load_f32(f"{p}.norm2.weight"), False)
        add_tensor(f"{dp}.norm2.bias", reader.load_f32(f"{p}.norm2.bias"), False)
        add_tensor(f"{dp}.fc1.weight", reader.load_f32(f"{p}.mlp.fc1.weight"), True)
        add_tensor(f"{dp}.fc1.bias", reader.load_f32(f"{p}.mlp.fc1.bias"), False)
        add_tensor(f"{dp}.fc2.weight", reader.load_f32(f"{p}.mlp.fc2.weight"), True)
        add_tensor(f"{dp}.fc2.bias", reader.load_f32(f"{p}.mlp.fc2.bias"), False)

    add_tensor("ln_post.weight", reader.load_f32("model.vision_tower.ln_post.weight"), False)
    add_tensor("ln_post.bias", reader.load_f32("model.vision_tower.ln_post.bias"), False)
    add_tensor("adapter.fc1.weight", reader.load_f32("model.vision_adapter.fc1.weight"), True)
    add_tensor("adapter.fc2.weight", reader.load_f32("model.vision_adapter.fc2.weight"), True)
    add_tensor("projection.weight", reader.load_f32("model.vision_projection.weight"), True)

    entry_fmt = "<64sQQ6I"
    entry_size = struct.calcsize(entry_fmt)
    assert entry_size == 104
    hdr_prefix_size = 8 + 14 * 4 + 64  # 128 bytes
    header_needed = hdr_prefix_size + len(entries) * entry_size
    assert header_needed <= HEADER_BYTES, f"Header overflow: {header_needed} > {HEADER_BYTES}"
    total_size = align_up(cur_off, PAGE_ALIGN)

    layer_flags = bytearray(64)
    for i, lt in enumerate(layer_types):
        layer_flags[i] = 1 if lt == "full_attention" else 0

    hdr = bytearray(HEADER_BYTES)
    struct.pack_into(
        "<8s14I",
        hdr,
        0,
        b"MG15VIS1",
        1,
        depth,
        hidden_size,
        num_heads,
        intermediate_size,
        out_hidden_size,
        proj_hidden_size,
        llm_hidden_size,
        patch_size,
        patch_temporal,
        merge_size,
        pos_emb_side,
        use_ij,
        len(entries),
    )
    hdr[64:128] = layer_flags
    pos = hdr_prefix_size
    for name, off, nb, dt, sh in entries:
        nb_name = name.encode("utf-8")
        assert len(nb_name) < 64, f"Tensor name too long: {name}"
        sh4 = list(sh) + [0] * (4 - len(sh))
        struct.pack_into(entry_fmt, hdr, pos, nb_name, off, nb, dt, len(sh), sh4[0], sh4[1], sh4[2], sh4[3])
        pos += entry_size

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        cur = HEADER_BYTES
        for off, raw in payload_chunks:
            if off > cur:
                f.write(b"\x00" * (off - cur))
            f.write(raw)
            cur = off + len(raw)
        if total_size > cur:
            f.write(b"\x00" * (total_size - cur))

    print(
        f"[MuseVisionConvert] Wrote {out_path} ({total_size/1e9:.3f} GB, {len(entries)} tensors) "
        f"in {time.perf_counter()-t0:.2f}s!"
    )


def main():
    ap = argparse.ArgumentParser(description="Convert Muse-Glimmer-1.5-30B vision encoder to muse_glimmer_vision.bin")
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    convert_vision(args.src, args.out)


if __name__ == "__main__":
    main()

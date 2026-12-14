#!/usr/bin/env python3
"""
Convert Qwen4-35B-A3B vision encoder weights (model.visual.*) from BF16 safetensors
into a single 16KB-page-aligned zero-copy Metal binary (`qwen4_vision.bin`, ~884 MB).

Format (little-endian):
  Bytes [0..65536): Header
    - magic[8] = b"QW4VIS01"
    - 12 x uint32: version, depth, hidden_size, num_heads, intermediate_size,
                   out_hidden_size, patch_size, temporal_patch_size,
                   spatial_merge_size, num_pos_embeds, num_tensors, reserved
    - num_tensors x TensorEntry (104 bytes each):
        name[64] (null-terminated UTF-8, stripped of "model.visual." prefix)
        uint64 offset (256-byte aligned, >= 65536)
        uint64 nbytes
        uint32 dtype (0 = FP32, 1 = FP16)
        uint32 ndim
        uint32 shape[4]
  Bytes [65536..): Tensor payloads, padded to 16384-byte page boundary for Metal NoCopy mmap.
"""
import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np

HEADER_BYTES = 65536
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
    depth = int(vcfg["depth"])
    hidden_size = int(vcfg["hidden_size"])
    num_heads = int(vcfg["num_heads"])
    intermediate_size = int(vcfg["intermediate_size"])
    out_hidden_size = int(vcfg["out_hidden_size"])
    patch_size = int(vcfg["patch_size"])
    temporal_patch_size = int(vcfg["temporal_patch_size"])
    spatial_merge_size = int(vcfg["spatial_merge_size"])
    num_pos_embeds = int(vcfg["num_position_embeddings"])

    reader = SafetensorsReader(src_dir)
    vis_keys = sorted(k for k in reader.weight_map if k.startswith("model.visual."))
    assert vis_keys, f"No model.visual.* weights found in {src_dir}"
    print(f"[VisionConvert] Found {len(vis_keys)} tensors in {src_dir} (depth={depth}, d={hidden_size}, out={out_hidden_size})")

    entries = []
    payload_chunks = []
    cur_off = HEADER_BYTES

    for full_k in vis_keys:
        short_k = full_k[len("model.visual."):]
        arr = reader.load_f32(full_k)

        # Reshape Conv3d [out, C, T, Ph, Pw] -> 2D [out, C*T*Ph*Pw] for direct GEMM
        if short_k == "patch_embed.proj.weight":
            assert arr.shape == (hidden_size, 3, temporal_patch_size, patch_size, patch_size), f"Unexpected patch_embed shape {arr.shape}"
            arr = arr.reshape(hidden_size, -1)

        # Keep 2D matrix weights as FP16, keep 1D norms & biases as FP32
        is_matrix = (arr.ndim == 2)
        if is_matrix:
            buf_arr = np.ascontiguousarray(arr.astype(np.float16))
            dtype_code = 1
        else:
            buf_arr = np.ascontiguousarray(arr.astype(np.float32))
            dtype_code = 0

        raw = buf_arr.tobytes()
        cur_off = align_up(cur_off, TENSOR_ALIGN)
        entries.append((short_k, cur_off, len(raw), dtype_code, buf_arr.shape))
        payload_chunks.append((cur_off, raw))
        cur_off += len(raw)

    entry_fmt = "<64sQQ6I"
    entry_size = struct.calcsize(entry_fmt)
    assert entry_size == 104
    total_size = align_up(cur_off, PAGE_ALIGN)
    header_needed = 8 + 12 * 4 + len(entries) * entry_size
    assert header_needed <= HEADER_BYTES, f"Header overflow: {header_needed} > {HEADER_BYTES}"

    hdr = bytearray(HEADER_BYTES)
    struct.pack_into(
        "<8s12I",
        hdr,
        0,
        b"QW4VIS01",
        1,
        depth,
        hidden_size,
        num_heads,
        intermediate_size,
        out_hidden_size,
        patch_size,
        temporal_patch_size,
        spatial_merge_size,
        num_pos_embeds,
        len(entries),
        0,
    )
    pos = 8 + 12 * 4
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
        f"[VisionConvert] Wrote {out_path} ({total_size / 1e6:.2f} MB, {len(entries)} tensors) "
        f"in {time.perf_counter() - t0:.2f}s!"
    )


def main():
    ap = argparse.ArgumentParser(description="Convert Qwen4-35B-A3B vision tower weights to qwen4_vision.bin")
    ap.add_argument("--src-dir", required=True, help="BF16 Qwen/Qwen4-35B-A3B directory")
    ap.add_argument("--out-path", required=True, help="Output qwen4_vision.bin path")
    args = ap.parse_args()
    convert_vision(args.src_dir, args.out_path)


if __name__ == "__main__":
    main()

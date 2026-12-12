#!/usr/bin/env python3
"""
Convert 20.80 GB Q8 qwen4_ple.bin -> 10.56 GB symmetric Q4_0 qwen4_ple_q4.bin:
  - ple_q: uint8[N_rows, 64] (two 4-bit unsigned nibbles [0..15] per byte, centered at 7.5 -> val = (nibble - 7.5) * scale)
  - ple_s: float16[N_rows]   (scale = max_abs / 7.5)
Halves PLE memory footprint (20.8 GB -> 10.56 GB) so core (20.97 GB) + PLE (10.56 GB) = 31.53 GB
fits 100% resident in 64 GB Unified Memory with ZERO NVMe SSD page faults!
"""
import json, os, sys, time
import numpy as np

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else "/Users/shunta/Models/Qwen4-35B-A3B-metal"
mpath = os.path.join(MODEL_DIR, "manifest.json")
with open(mpath, "r") as f:
    manifest = json.load(f)

src_file = os.path.join(MODEL_DIR, "qwen4_ple.bin")
dst_file = os.path.join(MODEL_DIR, "qwen4_ple_q4.bin")
if not os.path.exists(src_file):
    raise FileNotFoundError(src_file)

ple_meta = manifest["ple"]
n_rows = ple_meta["ple_q"]["shape"][0]
assert ple_meta["ple_q"]["shape"] == [n_rows, 128]
q_off = ple_meta["ple_q"]["offset"]
s_off = ple_meta["ple_s"]["offset"]

ALIGN = 16384
def align_up(x):
    return (x + ALIGN - 1) & ~(ALIGN - 1)

out_q_bytes = n_rows * 64
out_s_off = align_up(out_q_bytes)
out_s_bytes = n_rows * 2
total_bytes = align_up(out_s_off + out_s_bytes)

print(f"Converting {n_rows:,} PLE rows from Q8 (20.80 GB) -> Q4_0 ({total_bytes/1e9:.2f} GB)...")
t0 = time.perf_counter()

src_q = np.memmap(src_file, dtype=np.int8, mode="r", offset=q_off, shape=(n_rows, 128))
src_s = np.memmap(src_file, dtype=np.float16, mode="r", offset=s_off, shape=(n_rows,))

# Pre-allocate output file
with open(dst_file, "wb") as f:
    f.truncate(total_bytes)

dst_q = np.memmap(dst_file, dtype=np.uint8, mode="r+", offset=0, shape=(n_rows, 64))
dst_s = np.memmap(dst_file, dtype=np.float16, mode="r+", offset=out_s_off, shape=(n_rows,))

CHUNK = 2_000_000
for i0 in range(0, n_rows, CHUNK):
    i1 = min(i0 + CHUNK, n_rows)
    # In Q8, src_q is in [-127..127] and true value is src_q * src_s.
    # Re-quantizing directly from [-127..127] int8 to [-7.5..+7.5] (16 levels, 0..15):
    # q_norm = src_q / 127.0 in [-1, 1]; level = clip(round(q_norm * 7.5 + 7.5), 0, 15)
    # Wait: even more accurate: compute per-row max_abs of src_q!
    q8 = src_q[i0:i1]  # int8 [B, 128]
    s8 = src_s[i0:i1].astype(np.float32)  # [B]
    max_q = np.max(np.abs(q8.astype(np.int16)), axis=1).astype(np.float32)  # [B], in [0..127]
    # new_scale = (max_q * s8) / 7.5
    new_s = (max_q * s8) / 7.5
    inv_max = np.where(max_q > 0, 7.5 / max_q, 0.0)[:, None]  # [B, 1]
    q4 = np.clip(np.rint(q8.astype(np.float32) * inv_max + 7.5), 0, 15).astype(np.uint8)
    # Pack pairs (even in low nibble, odd in high nibble)
    packed = q4[:, 0::2] | (q4[:, 1::2] << 4)
    dst_q[i0:i1] = packed
    dst_s[i0:i1] = new_s.astype(np.float16)
    if ((i0 // CHUNK) % 10) == 0 or i1 == n_rows:
        dt = time.perf_counter() - t0
        print(f"  {i1:>11,}/{n_rows:,} ({100*i1/n_rows:5.1f}%)  {dt:5.1f}s", flush=True)

dst_q.flush()
dst_s.flush()
del dst_q, dst_s, src_q, src_s

manifest["ple_q4_file"] = "qwen4_ple_q4.bin"
manifest["ple_q4"] = {
    "ple_q": {"offset": 0, "nbytes": out_q_bytes, "dtype": "q4_sym_u8", "shape": [n_rows, 64]},
    "ple_s": {"offset": out_s_off, "nbytes": out_s_bytes, "dtype": "f16", "shape": [n_rows]},
}
with open(mpath, "w") as f:
    json.dump(manifest, f, indent=2)

print(f"Done in {time.perf_counter() - t0:.1f}s! Wrote {dst_file} ({total_bytes/1e9:.2f} GB).")

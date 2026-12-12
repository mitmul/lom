#!/usr/bin/env python3
"""
In-place lossless permutation of all 84 HC up-projection weights in qwen4_core.bin:
  [4_streams, 2048_dim, 256_lowrank] -> [2048_dim, 4_streams, 256_lowrank]
Eliminates 4-way 256 KB strided DRAM reads in hc_up_mix kernels (~2x faster HC up!).
Idempotent via manifest["hc_up_interleaved"].
"""
import json, os, sys
import numpy as np

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else "/Users/shunta/Models/Qwen4-35B-A3B-metal"
mpath = os.path.join(MODEL_DIR, "manifest.json")
with open(mpath, "r") as f:
    manifest = json.load(f)

if manifest.get("hc_up_interleaved", False):
    print("Already interleaved (hc_up_interleaved=True). Nothing to do.")
    sys.exit(0)

core_path = os.path.join(MODEL_DIR, manifest["core_file"])
core = manifest["core"]
up_keys = [k[:-2] for k in core if k.endswith(".up.q")]
print(f"Interleaving {len(up_keys)} HC up tensors in {core_path}...")

with open(core_path, "r+b") as f:
    for prefix in up_keys:
        q_info = core[prefix + ".q"]
        sb_info = core[prefix + ".sb"]
        assert q_info["nbytes"] == 8192 * 128, f"Unexpected q size for {prefix}: {q_info}"
        assert sb_info["nbytes"] == 8192 * 16, f"Unexpected sb size for {prefix}: {sb_info}"

        f.seek(q_info["offset"])
        q_raw = np.frombuffer(f.read(q_info["nbytes"]), dtype=np.uint32).reshape(4, 2048, 32)
        q_new = np.ascontiguousarray(q_raw.transpose(1, 0, 2))
        f.seek(q_info["offset"])
        f.write(q_new.tobytes())

        f.seek(sb_info["offset"])
        sb_raw = np.frombuffer(f.read(sb_info["nbytes"]), dtype=np.uint16).reshape(4, 2048, 8)
        sb_new = np.ascontiguousarray(sb_raw.transpose(1, 0, 2))
        f.seek(sb_info["offset"])
        f.write(sb_new.tobytes())

manifest["hc_up_interleaved"] = True
with open(mpath, "w") as f:
    json.dump(manifest, f, indent=2)

print(f"Done! All {len(up_keys)} HC up tensors pre-interleaved losslessly.")

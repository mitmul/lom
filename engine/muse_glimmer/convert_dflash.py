#!/usr/bin/env python3
"""
Converter for the official DFlash-2 drafter of Muse-Glimmer-1.5-30B (`DFlash2DraftModel`, BF16 safetensors)
into LOM's page-aligned zero-copy Metal format. The source checkpoint is only read, never modified.

The drafter has no embedding table or lm_head: it shares both with the target model, so one converted drafter
serves every quantization of the target.

Converting again replaces an existing drafter once the new one is complete. It then has no low-rank lm_head: run
calibrate_head.py again.

  python engine/muse_glimmer/convert_dflash.py \
      --src ~/Models/meta-models--Muse-Glimmer-1.5-30B-assistant \
      --dst ~/Models/Muse-Glimmer-1.5-30B-assistant-metal --quant q4

Fused tensors:
  ctx_kv   [5*2048, 6656]  per layer k(1024) | v(1024), applied to fc(target features)
  D*.qkv   [6144, 6656]    q(4096) | k(1024) | v(1024), applied to the noise block
  D*.gu    [39936, 6656]   interleaved SwiGLU gate / up rows
"""
import argparse
import json
import os
import struct
import time

import mlx.core as mx
import numpy as np

from convert_weights import BinWriter

HIDDEN, INTERM, LAYERS, VOCAB = 6656, 19968, 5, 202048


class SingleFileReader:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def __call__(self, name, shape):
        e = self.hdr[name]
        assert e["shape"] == list(shape), f"{name}: {e['shape']} != {shape}"
        s, t = e["data_offsets"]
        self.f.seek(self.base + s)
        raw = self.f.read(t - s)
        if e["dtype"] == "BF16":
            return (mx.array(np.frombuffer(raw, np.uint16).reshape(shape)).astype(mx.uint32) << 16).view(mx.float32)
        if e["dtype"] == "F16":
            return mx.array(np.frombuffer(raw, np.float16).reshape(shape)).astype(mx.float32)
        assert e["dtype"] == "F32", e["dtype"]
        return mx.array(np.frombuffer(raw, np.float32).reshape(shape))


def main():
    models = os.path.expanduser("~/Models")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join(models, "meta-models--Muse-Glimmer-1.5-30B-assistant"))
    ap.add_argument("--dst", default=os.path.join(models, "Muse-Glimmer-1.5-30B-assistant-metal"))
    ap.add_argument("--quant", choices=("q4", "q8"), default="q4",
                    help="precision of the attention and MLP matrices; the small conv, selector and context "
                         "projections are always q8")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.src, "config.json")))
    d = cfg["dflash_config"]
    assert cfg["hidden_size"] == HIDDEN and cfg["num_hidden_layers"] == LAYERS and cfg["vocab_size"] == VOCAB
    assert d["conv_kernel_size"] == 2 and d["conv_group_size"] == 16
    assert d["selector_rank"] == 256 and d["selector_top_k"] == 16 and d["block_size"] == 16
    assert len(d["target_layer_ids"]) == 5

    t0 = time.perf_counter()
    os.makedirs(args.dst, exist_ok=True)
    r = SingleFileReader(os.path.join(args.src, "model.safetensors"))
    bin_path, man_path = (os.path.join(args.dst, n) for n in ("muse_glimmer_dflash.bin", "dflash_manifest.json"))
    w = BinWriter(bin_path + ".tmp")  # an older drafter stays intact, also for a running LOM, until this one is complete
    big = w.write_q4 if args.quant == "q4" else w.write_q8

    w.write_q8("fc", r("fc.weight", (HIDDEN, 5 * HIDDEN)))
    w.write_f32("hidden_norm", r("hidden_norm.weight", (HIDDEN,)))
    w.write_f32("norm", r("norm.weight", (HIDDEN,)))
    w.write_q8("hproj", r("candidate_selector.hidden_projection.weight", (256, HIDDEN)))
    w.write_f16_chunked("pred_cb", r("candidate_selector.predecessor_codebook", (VOCAB, 256)))
    w.write_f16_chunked("succ_cb", r("candidate_selector.successor_codebook", (VOCAB, 256)))

    ctx = []
    for i in range(LAYERS):
        ctx += [r(f"layers.{i}.self_attn.k_proj.weight", (1024, HIDDEN)),
                r(f"layers.{i}.self_attn.v_proj.weight", (1024, HIDDEN))]
    w.write_q8("ctx_kv", mx.concatenate(ctx, axis=0))

    for i in range(LAYERS):
        p, o = f"layers.{i}", f"D{i}"
        w.write_f32(f"{o}.input_norm", r(f"{p}.input_layernorm.weight", (HIDDEN,)))
        w.write_f32(f"{o}.post_norm", r(f"{p}.post_attention_layernorm.weight", (HIDDEN,)))
        w.write_f32(f"{o}.q_norm", r(f"{p}.self_attn.q_norm.weight", (128,)))
        w.write_f32(f"{o}.k_norm", r(f"{p}.self_attn.k_norm.weight", (128,)))
        for c in ("attention_conv", "mlp_conv"):
            w.write_f32(f"{o}.{c}.base", r(f"{p}.{c}.base_kernel", (2, 2, HIDDEN)))
            w.write_q8(f"{o}.{c}.proj", r(f"{p}.{c}.kernel_projection.weight", (1664, HIDDEN)))
        big(f"{o}.qkv", mx.concatenate([r(f"{p}.self_attn.q_proj.weight", (4096, HIDDEN)), ctx[2 * i], ctx[2 * i + 1]]))
        big(f"{o}.o_proj", r(f"{p}.self_attn.o_proj.weight", (HIDDEN, 4096)))
        big(f"{o}.gu", mx.stack([r(f"{p}.mlp.gate_proj.weight", (INTERM, HIDDEN)),
                                 r(f"{p}.mlp.up_proj.weight", (INTERM, HIDDEN))], axis=1).reshape(2 * INTERM, HIDDEN))
        big(f"{o}.down", r(f"{p}.mlp.down_proj.weight", (HIDDEN, INTERM)))
        mx.clear_cache()
        print(f"  layer {i}: {w.offset / 1e9:.2f} GB", flush=True)

    total = w.finish()
    with open(man_path + ".tmp", "w") as f:
        json.dump({
            "arch": "muse_glimmer_dflash2",
            "bin_file": "muse_glimmer_dflash.bin",
            "nbytes": total,
            "quant": args.quant,
            "block_size": d["block_size"],
            "mask_token_id": d["mask_token_id"],
            "target_layer_ids": d["target_layer_ids"],
            "rope_theta": cfg.get("rope_theta") or cfg["rope_parameters"]["rope_theta"],
            "sliding_window": cfg["sliding_window"],
            "tensors": w.entries,
        }, f, indent=2)
    os.replace(bin_path + ".tmp", bin_path)
    os.replace(man_path + ".tmp", man_path)
    print(f"[DFlash2Convert] {args.dst}: {total / 1e9:.3f} GB in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

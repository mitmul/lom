#!/usr/bin/env python3
"""
Numerical parity of the Metal DFlash-2 drafter against an FP32 MLX implementation that reads the original BF16
checkpoints. The Metal engine supplies the target features (taps); everything after them is computed twice.

  python engine/muse_glimmer/verify_dflash.py --metal-dir ~/Models/Muse-Glimmer-1.5-30B-metal
"""
import argparse
import ctypes
import json
import os
import struct

import mlx.core as mx
import numpy as np
from transformers import AutoTokenizer

from bench_spec import HERE, MODELS, PROMPTS, load_lib
from convert_dflash import SingleFileReader

H, V = 6656, 202048


def target_tensor(src, name, shape):
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    hit = [k for k in idx if k.endswith(name) and "vision" not in k]
    assert len(hit) == 1, (name, hit)
    return SingleFileReader(os.path.join(src, idx[hit[0]]))(hit[0], shape)


def rms(x, w):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5) * w


def rope(x, pos):
    inv = 1.0 / (500000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128))
    a = np.asarray(pos, np.float64)[:, None] * inv[None]
    c = mx.array(np.concatenate([np.cos(a)] * 2, -1).astype(np.float32))[None]
    s = mx.array(np.concatenate([np.sin(a)] * 2, -1).astype(np.float32))[None]
    return x * c + mx.concatenate([-x[..., 64:], x[..., :64]], -1) * s


def reference(r, embed, head, taps, anchor, mask, B):
    """taps [n, 5 * H] FP32. Returns candidate ids / raw logits [B-1, 16], projected hidden, greedy draft, stats."""
    n = taps.shape[0]
    ctx = rms(taps @ r("fc.weight", (H, 5 * H)).T, r("hidden_norm.weight", (H,)))
    h = embed[mx.array([anchor] + [mask] * (B - 1))]
    peak = {}

    def conv(x, coeff, base, side):
        d = mx.repeat(coeff[:, side], 16, axis=-1)
        prev = mx.concatenate([mx.zeros((1, H)), x[:-1]])
        return (base[side, 0] + d[:, 0]) * x + (base[side, 1] + d[:, 1]) * prev

    for i in range(5):
        p = f"layers.{i}."
        g = lambda k, s: r(p + k, s)
        qn, kn = g("self_attn.q_norm.weight", (128,)), g("self_attn.k_norm.weight", (128,))
        kp, vp = g("self_attn.k_proj.weight", (1024, H)), g("self_attn.v_proj.weight", (1024, H))
        x = rms(h, g("input_layernorm.weight", (H,)))
        co = (x @ g("attention_conv.kernel_projection.weight", (1664, H)).T).reshape(B, 2, 2, 416)
        base = g("attention_conv.base_kernel", (2, 2, H))
        x = conv(x, co, base, 0)
        split = lambda a, k: a.reshape(-1, k, 128).transpose(1, 0, 2)
        q = rope(rms(split(x @ g("self_attn.q_proj.weight", (4096, H)).T, 32), qn), range(n, n + B))
        k = mx.concatenate([rope(rms(split(ctx @ kp.T, 8), kn), range(n)),
                            rope(rms(split(x @ kp.T, 8), kn), range(n, n + B))], 1)
        v = mx.concatenate([split(ctx @ vp.T, 8), split(x @ vp.T, 8)], 1)
        k, v = mx.repeat(k, 4, axis=0), mx.repeat(v, 4, axis=0)
        a = mx.softmax((q @ k.transpose(0, 2, 1)) / np.sqrt(128.0), axis=-1) @ v
        a = a.transpose(1, 0, 2).reshape(B, 4096) @ g("self_attn.o_proj.weight", (H, 4096)).T
        h = h + conv(a, co, base, 1)
        x = rms(h, g("post_attention_layernorm.weight", (H,)))
        co = (x @ g("mlp_conv.kernel_projection.weight", (1664, H)).T).reshape(B, 2, 2, 416)
        base = g("mlp_conv.base_kernel", (2, 2, H))
        x = conv(x, co, base, 0)
        gate = x @ g("mlp.gate_proj.weight", (19968, H)).T
        act = gate * mx.sigmoid(gate) * (x @ g("mlp.up_proj.weight", (19968, H)).T)
        h = h + conv(act @ g("mlp.down_proj.weight", (H, 19968)).T, co, base, 1)
        peak[i] = [mx.abs(t).max().item() for t in (x, v, act, h)]
        mx.eval(h)
    x = rms(h, r("norm.weight", (H,)))
    logits = np.array(x[1:] @ head.T)
    hp = np.array(x @ r("candidate_selector.hidden_projection.weight", (256, H)).T)
    pred = np.array(r("candidate_selector.predecessor_codebook", (V, 256)))
    succ = np.array(r("candidate_selector.successor_codebook", (V, 256)))
    ids = np.argsort(-logits, axis=-1, kind="stable")[:, :16]
    draft, prev = [], anchor
    for j in range(B - 1):
        sc = logits[j, ids[j]] + succ[ids[j]] @ (pred[prev] * hp[j + 1])
        prev = int(ids[j, sc.argmax()])
        draft.append(prev)
    return ids, np.take_along_axis(logits, ids, -1), hp, draft, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal-dir", default=os.path.join(MODELS, "Muse-Glimmer-1.5-30B-metal"))
    ap.add_argument("--target-src", default=os.path.join(MODELS, "meta-models--Muse-Glimmer-1.5-30B"))
    ap.add_argument("--drafter-src", default=os.path.join(MODELS, "meta-models--Muse-Glimmer-1.5-30B-assistant"))
    ap.add_argument("--block", type=int, default=8)
    args = ap.parse_args()
    lib = load_lib(os.path.join(HERE, "libmuse_glimmer_metal.dylib"))
    lib.muse_glimmer_dflash_probe.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
    tok = AutoTokenizer.from_pretrained(args.target_src)
    eng = lib.muse_glimmer_create_ex(args.metal_dir.encode(), os.path.join(HERE, "muse_glimmer_kernels.metal").encode(),
                                     4096, b"/tmp/lom_cache_bench", 1, None, None)
    assert eng
    B, runs = args.block, []
    for name in PROMPTS:
        effort, text = PROMPTS[name]
        s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                    reasoning_effort=effort)
        ids = np.array(tok.encode(s, add_special_tokens=False)[:512], np.int32)
        n = len(ids) - 1
        out = dict(taps=np.zeros((n, 5, H), np.float16), cid=np.zeros((B - 1, 16), np.int32), cval=np.zeros((B - 1, 16), np.float32),
                   hp=np.zeros((B, 256), np.float32), draft=np.zeros(B - 1, np.int32), conf=np.zeros(B - 1, np.float32))
        rc = lib.muse_glimmer_dflash_probe(eng, ids.ctypes.data, n, int(ids[n]), B, *[a.ctypes.data for a in out.values()])
        assert rc == 0, rc
        runs.append((name, int(ids[n]), out))
    lib.muse_glimmer_destroy(eng)

    embed = target_tensor(args.target_src, "embed_tokens.weight", (V, H))
    head = target_tensor(args.target_src, "lm_head.weight", (V, H))
    r = SingleFileReader(os.path.join(args.drafter_src, "model.safetensors"))
    same = total = 0
    for name, anchor, o in runs:
        rid, rval, rhp, rdraft, peak = reference(r, embed, head, mx.array(o["taps"].reshape(-1, 5 * H)).astype(mx.float32), anchor, 201818, B)
        overlap = np.mean([len(set(a) & set(b)) / 16 for a, b in zip(rid, o["cid"])])
        cos = float((rhp[1:] * o["hp"][1:]).sum() / np.linalg.norm(rhp[1:]) / np.linalg.norm(o["hp"][1:]))
        d = o["draft"].tolist()
        same += sum(a == b for a, b in zip(d, rdraft)); total += B - 1
        print(f"{name:10s} top1 |dlogit|={np.abs(rval[:, 0] - o['cval'][:, 0]).max():.3f}  top16 overlap={overlap:.3f}  hproj cos={cos:.5f}  "
              f"draft {'==' if d == rdraft else '!='} ref  |taps|max={np.abs(o['taps']).max():.0f}  "
              f"|x,v,act,h|max={np.max(list(peak.values()), axis=0).round(1).tolist()}")
        print(f"   metal {tok.decode(d)!r}\n   ref   {tok.decode(rdraft)!r}", flush=True)
    print(f"draft tokens equal to the FP32 reference: {same}/{total}")


if __name__ == "__main__":
    main()

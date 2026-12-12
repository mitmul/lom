"""
Streaming exact FP32/BF16 reference forward pass for Qwen4-35B-A3B.
Follows huggingface/transformers modeling_qwen4_moe.py and MtpLayerHC line-by-line,
loading 1 layer at a time so it uses <4 GB RAM while running exact unquantized weights!
Saves reference activations, logits, 1-step cached decode, and MTP logits to /tmp/qwen4_ref.npz.
"""
import json
import math
import os
import time
import numpy as np
import mlx.core as mx
from safetensors import safe_open
from qwen4_tokenizer import Qwen4FastTokenizer

MODEL_DIR = "/Users/shunta/Models/Qwen--Qwen4-35B-A3B"


class SafetensorsLoader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._handles = {}

    def _get_handle(self, filename: str):
        if filename not in self._handles:
            # Keep cache tiny to avoid excessive open files
            if len(self._handles) > 6:
                self._handles.clear()
            self._handles[filename] = safe_open(
                os.path.join(self.model_dir, filename), framework="numpy"
            )
        return self._handles[filename]

    def load_raw_bf16_as_f32(self, name: str) -> mx.array:
        # safetensors numpy doesn't support bf16 directly; use mlx.core.load on shard or raw bytes!
        fname = self.weight_map[name]
        path = os.path.join(self.model_dir, fname)
        # Read header once per file and slice bytes directly for ultra-fast single-tensor load!
        return self._load_tensor_mlx(path, name)

    def _load_tensor_mlx(self, path: str, name: str) -> mx.array:
        if not hasattr(self, "_headers"):
            self._headers = {}
        if path not in self._headers:
            import struct
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self._headers[path] = (8 + hlen, hdr)
        base, hdr = self._headers[path]
        info = hdr[name]
        dtype = info["dtype"]
        shape = info["shape"]
        s, e = info["data_offsets"]
        with open(path, "rb") as f:
            f.seek(base + s)
            raw = f.read(e - s)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32)
            return mx.array(arr)
        elif dtype == "I64":
            return mx.array(np.frombuffer(raw, dtype=np.int64).reshape(shape))
        elif dtype == "F32":
            return mx.array(np.frombuffer(raw, dtype=np.float32).reshape(shape))
        else:
            raise ValueError(f"Unsupported dtype {dtype} for {name}")

    def load_expert_slice_f32(self, name: str, expert_idx: int) -> mx.array:
        fname = self.weight_map[name]
        path = os.path.join(self.model_dir, fname)
        if not hasattr(self, "_headers"):
            self._headers = {}
        if path not in self._headers:
            import struct
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self._headers[path] = (8 + hlen, hdr)
        base, hdr = self._headers[path]
        info = hdr[name]
        shape = info["shape"]  # [256, out, in]
        s, _ = info["data_offsets"]
        elems_per_expert = shape[1] * shape[2]
        byte_off = base + s + expert_idx * elems_per_expert * 2
        with open(path, "rb") as f:
            f.seek(byte_off)
            raw = f.read(elems_per_expert * 2)
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape[1], shape[2])
        return mx.array((u16.astype(np.uint32) << 16).view(np.float32))

    def load_ple_rows_f32(self, global_indices: np.ndarray) -> np.ndarray:
        """Load specific rows from the 128 sharded PLE n-gram embedding tables directly from disk."""
        SHARD_ROWS = 1250028
        DIM = 128
        out = np.empty((*global_indices.shape, DIM), dtype=np.float32)
        flat_idx = global_indices.reshape(-1)
        flat_out = out.reshape(-1, DIM)
        for pos, gidx in enumerate(flat_idx):
            shard_id = int(gidx // SHARD_ROWS)
            row_in_shard = int(gidx % SHARD_ROWS)
            tname = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard_id}.weight"
            fname = self.weight_map[tname]
            path = os.path.join(self.model_dir, fname)
            if not hasattr(self, "_headers"):
                self._headers = {}
            if path not in self._headers:
                import struct
                with open(path, "rb") as f:
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hlen))
                self._headers[path] = (8 + hlen, hdr)
            base, hdr = self._headers[path]
            s, _ = hdr[tname]["data_offsets"]
            byte_off = base + s + row_in_shard * DIM * 2
            with open(path, "rb") as f:
                f.seek(byte_off)
                raw = f.read(DIM * 2)
            u16 = np.frombuffer(raw, dtype=np.uint16)
            flat_out[pos] = (u16.astype(np.uint32) << 16).view(np.float32)
        return out


def rms_norm_plus1(x: mx.array, w: mx.array, group_size: int | None = None, eps: float = 1e-6) -> mx.array:
    orig_shape = x.shape
    if group_size is not None:
        x_g = x.reshape(*orig_shape[:-1], -1, group_size)
        out = x_g * mx.rsqrt(mx.mean(x_g * x_g, axis=-1, keepdims=True) + eps)
        out = out.reshape(orig_shape)
    else:
        out = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
    return out * (1.0 + w)


def rms_norm_gated_sigmoid(x: mx.array, gate: mx.array, w: mx.array, eps: float = 1e-6) -> mx.array:
    # Qwen4MoeTextRMSNormGated: plain w (NO +1), sigmoid(gate)
    out = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
    out = out * w * mx.sigmoid(gate)
    return out


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def softplus(x: mx.array) -> mx.array:
    return mx.where(x > 20.0, x, mx.log(1.0 + mx.exp(x)))


def compute_rope(positions: np.ndarray, dim: int = 64, theta: float = 10000000.0):
    inv_freq = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    freqs = positions[:, None].astype(np.float64) * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return mx.array(np.cos(emb).astype(np.float32)), mx.array(np.sin(emb).astype(np.float32))


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    # x: [T, H, D], cos/sin: [T, 64]
    rot_dim = cos.shape[-1]
    x_rope = x[..., :rot_dim]
    x_nope = x[..., rot_dim:]
    half = rot_dim // 2
    x1, x2 = x_rope[..., :half], x_rope[..., half:]
    rot_half = mx.concatenate([-x2, x1], axis=-1)
    c = cos[:, None, :]
    s = sin[:, None, :]
    out_rope = x_rope * c + rot_half * s
    return mx.concatenate([out_rope, x_nope], axis=-1)


def hc_forward(x: mx.array, loader: SafetensorsLoader, prefix: str, use_combine: bool = True):
    # x: [T, 8192]
    w_norm = loader.load_raw_bf16_as_f32(f"{prefix}.hc_norm.weight")
    w_down = loader.load_raw_bf16_as_f32(f"{prefix}.input_mix_weight_down.weight")
    w_up = loader.load_raw_bf16_as_f32(f"{prefix}.input_mix_weight_up.weight")
    x_norm = rms_norm_plus1(x, w_norm, group_size=2048)
    mix = silu((x_norm @ w_down.T) / 4.0)
    mix = mx.sigmoid(mix @ w_up.T)
    mix = mix.reshape(-1, 4, 2048)
    x_norm_4 = x_norm.reshape(-1, 4, 2048)
    mixed = mx.mean(mix * x_norm_4, axis=-2)  # [T, 2048]
    if not use_combine:
        return mixed
    w_inj = loader.load_raw_bf16_as_f32(f"{prefix}.block_inject_weight.weight")
    inj = 2.0 * mx.sigmoid((x_norm @ w_inj.T) / 4.0)  # [T, 4]
    return mixed, inj


def ple_ngram_ids(token_ids: list[int], multipliers: np.ndarray, offsets: np.ndarray, vocab_sizes: np.ndarray, eos_id: int = 248044):
    # Exact match to Qwen4MoeTextNGramEmbedding.forward
    # Prefix with context_len=2 eos tokens
    hist = [eos_id, eos_id] + list(token_ids)
    L = len(hist)
    # Build shifted arrays with ignore_eos
    shifted = []
    for shift in range(3):
        arr = np.full(L, eos_id, dtype=np.int64)
        seg_start = 0
        for p in range(L):
            if p > 0 and hist[p - 1] == eos_id:
                seg_start = p
            pos_in_seg = p - seg_start
            if shift == 0:
                arr[p] = hist[p]
            elif pos_in_seg >= shift and p - shift >= 0:
                arr[p] = hist[p - shift]
            else:
                arr[p] = eos_id
        shifted.append(arr)

    T = len(token_ids)
    out_ids = np.zeros((T, 16), dtype=np.int64)
    for ngram in (2, 3):
        start_idx = (ngram - 2) * 8
        # Match torch int64 signed multiplication and bitwise_xor
        mixed = shifted[0][2:] * multipliers[0]
        for pos in range(1, ngram):
            mixed = np.bitwise_xor(mixed, shifted[pos][2:] * multipliers[pos])
        for h in range(8):
            vs = vocab_sizes[start_idx + h]
            off = offsets[start_idx + h]
            # Python/PyTorch remainder is always non-negative when vs > 0
            rem = np.remainder(mixed, vs)
            out_ids[:, start_idx + h] = rem + off
    return out_ids


def causal_conv1d_ref(x: np.ndarray, w: np.ndarray, dilation: int = 1, state_in: np.ndarray | None = None):
    """x: [T, C], w: [C, K]. Returns (out [T, C], new_state [S, C]) where S = (K-1)*dilation."""
    T, C = x.shape
    K = w.shape[1]
    S = (K - 1) * dilation
    if state_in is None:
        buf = np.zeros((S + T, C), dtype=np.float32)
    else:
        buf = np.concatenate([state_in, np.zeros((T, C), dtype=np.float32)], axis=0)
    buf[S:] = x
    out = np.zeros((T, C), dtype=np.float32)
    for k in range(K):
        # tap k multiplies position t - (K - 1 - k) * dilation
        offset = k * dilation
        out += buf[offset : offset + T] * w[:, k][None, :]
    new_state = buf[-S:].copy() if S > 0 else np.zeros((0, C), dtype=np.float32)
    return out, new_state


def linear_attn_forward(x: mx.array, loader: SafetensorsLoader, prefix: str, state_dict: dict):
    # x: [T, 2048]
    T = x.shape[0]
    w_qkv = loader.load_raw_bf16_as_f32(f"{prefix}.in_proj_qkv.weight")
    w_z = loader.load_raw_bf16_as_f32(f"{prefix}.in_proj_z.weight")
    w_b = loader.load_raw_bf16_as_f32(f"{prefix}.in_proj_b.weight")
    w_a = loader.load_raw_bf16_as_f32(f"{prefix}.in_proj_a.weight")
    w_conv = np.array(loader.load_raw_bf16_as_f32(f"{prefix}.conv1d.weight"))[:, 0, :]  # [8192, 4]
    A_log = np.array(loader.load_raw_bf16_as_f32(f"{prefix}.A_log"))  # [32]
    dt_bias = np.array(loader.load_raw_bf16_as_f32(f"{prefix}.dt_bias"))  # [32]
    w_norm = loader.load_raw_bf16_as_f32(f"{prefix}.norm.weight")  # [128]
    w_out = loader.load_raw_bf16_as_f32(f"{prefix}.out_proj.weight")

    qkv = np.array(x @ w_qkv.T)  # [T, 8192]
    z = (x @ w_z.T).reshape(T, 32, 128)
    b = np.array(x @ w_b.T)  # [T, 32]
    a = np.array(x @ w_a.T)  # [T, 32]

    conv_out, new_conv = causal_conv1d_ref(qkv, w_conv, dilation=1, state_in=state_dict.get("conv"))
    state_dict["conv"] = new_conv
    # SiLU
    conv_out = conv_out / (1.0 + np.exp(-conv_out))

    q = conv_out[:, :2048].reshape(T, 16, 128)
    k = conv_out[:, 2048:4096].reshape(T, 16, 128)
    v = conv_out[:, 4096:].reshape(T, 32, 128)

    # L2 norm q, k (eps=1e-6) and scale q by 1/sqrt(128)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    q = q / math.sqrt(128.0)

    # Repeat interleave 2 for 16 -> 32 heads
    q = np.repeat(q, 2, axis=1)
    k = np.repeat(k, 2, axis=1)

    beta = 1.0 / (1.0 + np.exp(-b))
    sp = np.where(a + dt_bias > 20.0, a + dt_bias, np.log1p(np.exp(a + dt_bias)))
    g = -np.exp(A_log)[None, :] * sp  # [T, 32]

    S = state_dict.get("S")
    if S is None:
        S = np.zeros((32, 128, 128), dtype=np.float32)
    else:
        S = S.copy()

    out = np.zeros((T, 32, 128), dtype=np.float32)
    for t in range(T):
        decay = np.exp(g[t])[:, None, None]  # [32, 1, 1]
        S = S * decay
        k_t = k[t]  # [32, 128]
        v_t = v[t]  # [32, 128]
        q_t = q[t]  # [32, 128]
        kv_mem = np.einsum("hij,hi->hj", S, k_t)
        delta = (v_t - kv_mem) * beta[t][:, None]
        S = S + k_t[:, :, None] * delta[:, None, :]
        out[t] = np.einsum("hij,hi->hj", S, q_t)

    state_dict["S"] = S
    core = rms_norm_gated_sigmoid(mx.array(out), z, w_norm)
    core = core.reshape(T, 4096)
    return core @ w_out.T


def full_attn_forward(x: mx.array, cos: mx.array, sin: mx.array, loader: SafetensorsLoader, prefix: str, state_dict: dict):
    # Exact for total_len <= 2048 (all causal tokens selected by QSA indexer)
    T = x.shape[0]
    w_q = loader.load_raw_bf16_as_f32(f"{prefix}.q_proj.weight")
    w_k = loader.load_raw_bf16_as_f32(f"{prefix}.k_proj.weight")
    w_v = loader.load_raw_bf16_as_f32(f"{prefix}.v_proj.weight")
    w_o = loader.load_raw_bf16_as_f32(f"{prefix}.o_proj.weight")
    w_qn = loader.load_raw_bf16_as_f32(f"{prefix}.q_norm.weight")
    w_kn = loader.load_raw_bf16_as_f32(f"{prefix}.k_norm.weight")

    qg = (x @ w_q.T).reshape(T, 16, 512)
    q = qg[..., :256]
    gate = qg[..., 256:].reshape(T, 4096)
    k = (x @ w_k.T).reshape(T, 2, 256)
    v = (x @ w_v.T).reshape(T, 2, 256)

    q = rms_norm_plus1(q, w_qn)
    k = rms_norm_plus1(k, w_kn)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    if "k" in state_dict:
        k_all = mx.concatenate([state_dict["k"], k], axis=0)
        v_all = mx.concatenate([state_dict["v"], v], axis=0)
    else:
        k_all, v_all = k, v
    state_dict["k"] = k_all
    state_dict["v"] = v_all
    S_len = k_all.shape[0]
    past = S_len - T

    # Repeat KV 8 times (2 -> 16 heads)
    k_rep = mx.repeat(k_all, 8, axis=1)  # [S, 16, 256]
    v_rep = mx.repeat(v_all, 8, axis=1)

    # [16, T, 256] @ [16, 256, S]
    qt = mx.transpose(q, (1, 0, 2))
    kt = mx.transpose(k_rep, (1, 2, 0))
    vt = mx.transpose(v_rep, (1, 0, 2))
    scores = (qt @ kt) * (256.0 ** -0.5)
    # Causal mask
    q_pos = np.arange(past, S_len)[:, None]
    k_pos = np.arange(S_len)[None, :]
    mask = mx.array(np.where(k_pos <= q_pos, 0.0, -1e9).astype(np.float32))[None, :, :]
    probs = mx.softmax(scores + mask, axis=-1)
    attn_out = mx.transpose(probs @ vt, (1, 0, 2)).reshape(T, 4096)
    attn_out = attn_out * mx.sigmoid(gate)
    return attn_out @ w_o.T


def moe_forward(x: mx.array, loader: SafetensorsLoader, prefix: str):
    # x: [T, 2048]
    T = x.shape[0]
    w_gate = loader.load_raw_bf16_as_f32(f"{prefix}.gate.weight")  # [256, 2048]
    w_sgate = loader.load_raw_bf16_as_f32(f"{prefix}.shared_expert_gate.weight")  # [1, 2048]
    w_sg = loader.load_raw_bf16_as_f32(f"{prefix}.shared_expert.gate_proj.weight")
    w_su = loader.load_raw_bf16_as_f32(f"{prefix}.shared_expert.up_proj.weight")
    w_sd = loader.load_raw_bf16_as_f32(f"{prefix}.shared_expert.down_proj.weight")

    # Shared expert
    shared = (silu(x @ w_sg.T) * (x @ w_su.T)) @ w_sd.T
    shared = mx.sigmoid(x @ w_sgate.T) * shared

    # Router
    r_logits = x @ w_gate.T
    r_probs = np.array(mx.softmax(r_logits, axis=-1))  # [T, 256]
    top_idx = np.argpartition(-r_probs, 8, axis=-1)[:, :8]
    top_w = np.take_along_axis(r_probs, top_idx, axis=-1)
    order = np.argsort(-top_w, axis=-1)
    top_idx = np.take_along_axis(top_idx, order, axis=-1)
    top_w = np.take_along_axis(top_w, order, axis=-1)
    top_w = top_w / np.sum(top_w, axis=-1, keepdims=True)  # norm_topk_prob=True

    # Load only hit experts directly from safetensors!
    unique_experts = sorted(set(int(e) for e in top_idx.reshape(-1)))
    gu_cache = {e: loader.load_expert_slice_f32(f"{prefix}.experts.gate_up_proj", e) for e in unique_experts}
    dn_cache = {e: loader.load_expert_slice_f32(f"{prefix}.experts.down_proj", e) for e in unique_experts}
    x_np = np.array(x)
    out = np.zeros_like(x_np)
    for t in range(T):
        xt = mx.array(x_np[t : t + 1])
        acc = mx.zeros((1, 2048))
        for k in range(8):
            e = int(top_idx[t, k])
            gu = xt @ gu_cache[e].T  # [1, 1024]
            act = silu(gu[:, :512]) * gu[:, 512:]
            eo = act @ dn_cache[e].T
            acc = acc + eo * float(top_w[t, k])
        mx.eval(acc)
        out[t] = np.array(acc)[0]
    res = mx.array(out) + shared
    mx.eval(res)
    return res, top_idx, top_w


def run_step(token_ids: list[int], past_len: int, loader: SafetensorsLoader, caches: dict, all_history_ids: list[int], record_layers=False):
    with open(os.path.join(MODEL_DIR, "config.json")) as f:
        cfg = json.load(f)["text_config"]
    layer_types = cfg["layer_types"]
    T = len(token_ids)

    # 1. Embed
    embed_w = loader.load_raw_bf16_as_f32("model.language_model.embed_tokens.weight")
    emb = embed_w[mx.array(token_ids, dtype=mx.int32)]  # [T, 2048]
    mx.eval(emb)
    del embed_w

    h = mx.tile(emb, (1, 4))  # [T, 8192]
    positions = np.arange(past_len, past_len + T)
    cos, sin = compute_rope(positions)

    saved = {}
    if record_layers:
        saved["embed"] = np.array(emb)

    for i in range(40):
        lp = f"model.language_model.layers.{i}"
        # Layer 1 PLE
        if i == 1:
            mult = np.array(loader.load_raw_bf16_as_f32(f"{lp}.ple.ple_embedding.layer_multipliers"))
            offs = np.array(loader.load_raw_bf16_as_f32(f"{lp}.ple.ple_embedding.ngram_heads_offsets"))
            vs = np.array(loader.load_raw_bf16_as_f32(f"{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"))
            # Compute ngram ids over full history up to current step and slice last T
            all_nids = ple_ngram_ids(all_history_ids, mult, offs, vs, eos_id=248044)
            nids = all_nids[-T:]  # [T, 16]
            ple_emb = mx.array(loader.load_ple_rows_f32(nids).reshape(T, 2048))
            w_kp = loader.load_raw_bf16_as_f32(f"{lp}.ple.key_proj.weight")
            w_vp = loader.load_raw_bf16_as_f32(f"{lp}.ple.value_proj.weight")
            w_nk = loader.load_raw_bf16_as_f32(f"{lp}.ple.norm_key.weight")
            w_nq = loader.load_raw_bf16_as_f32(f"{lp}.ple.norm_query.weight")
            w_nc = loader.load_raw_bf16_as_f32(f"{lp}.ple.norm_conv.weight")
            w_pc = np.array(loader.load_raw_bf16_as_f32(f"{lp}.ple.conv1d.weight"))[:, 0, :]

            k_n = rms_norm_plus1(ple_emb @ w_kp.T, w_nk, group_size=2048).reshape(T, 4, 2048)
            val = ple_emb @ w_vp.T  # [T, 2048]
            q_n = rms_norm_plus1(h, w_nq, group_size=2048).reshape(T, 4, 2048)
            gate = mx.sum(k_n * q_n, axis=-1, keepdims=True) / math.sqrt(2048.0)
            gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
            gv = mx.sigmoid(gate) * val[:, None, :]  # [T, 4, 2048]
            gv_flat = gv.reshape(T, 8192)
            gv_norm = np.array(rms_norm_plus1(gv_flat, w_nc, group_size=2048))
            conv_out, new_pconv = causal_conv1d_ref(gv_norm, w_pc, dilation=3, state_in=caches.get("ple_conv"))
            caches["ple_conv"] = new_pconv
            conv_out = conv_out / (1.0 + np.exp(-conv_out))  # silu
            h = h + gv_flat + mx.array(conv_out)
            mx.eval(h)
            if record_layers:
                saved["ple_ids"] = nids
                saved["ple_h"] = np.array(h)

        # Attn HC
        mixed, inj = hc_forward(h, loader, f"{lp}.attn_hyper_connection", use_combine=True)
        if i not in caches:
            caches[i] = {}
        if layer_types[i] == "linear_attention":
            attn_out = linear_attn_forward(mixed, loader, f"{lp}.linear_attn", caches[i])
        else:
            attn_out = full_attn_forward(mixed, cos, sin, loader, f"{lp}.self_attn", caches[i])
        h = h + (attn_out[:, None, :] * inj[:, :, None]).reshape(T, 8192)

        # MLP HC
        mixed, inj = hc_forward(h, loader, f"{lp}.mlp_hyper_connection", use_combine=True)
        mlp_out, top_idx, top_w = moe_forward(mixed, loader, f"{lp}.mlp")
        h = h + (mlp_out[:, None, :] * inj[:, :, None]).reshape(T, 8192)
        mx.eval(h)

        if record_layers and i in (0, 1, 2, 3, 39):
            saved[f"layer_{i}_h"] = np.array(h)
            saved[f"layer_{i}_top_idx"] = top_idx
            saved[f"layer_{i}_top_w"] = top_w

    pre_mixer_h = h  # [T, 8192] — input to MTP!
    final_h = hc_forward(h, loader, "model.language_model.hyper_connection_mixer", use_combine=False)
    w_lm = loader.load_raw_bf16_as_f32("lm_head.weight")
    logits = final_h[-1:] @ w_lm.T  # [1, 248320]
    mx.eval(logits, final_h, pre_mixer_h)
    saved["pre_mixer_h"] = np.array(pre_mixer_h)
    saved["final_h"] = np.array(final_h)
    saved["logits"] = np.array(logits)[0]
    return saved


def run_mtp_step(token_ids: list[int], prev_h: np.ndarray, pos_start: int, loader: SafetensorsLoader, mtp_cache: dict):
    # MtpLayerHC exact forward!
    T = len(token_ids)
    embed_w = loader.load_raw_bf16_as_f32("model.language_model.embed_tokens.weight")
    emb = embed_w[mx.array(token_ids, dtype=mx.int32)]
    del embed_w
    w_enorm = loader.load_raw_bf16_as_f32("mtp.pre_fc_norm_embedding.weight")
    w_hnorm = loader.load_raw_bf16_as_f32("mtp.pre_fc_norm_hidden.weight")
    w_eproj = loader.load_raw_bf16_as_f32("mtp.fc_embedding.weight")
    w_hproj = loader.load_raw_bf16_as_f32("mtp.fc_hidden.weight")

    e = rms_norm_plus1(emb, w_enorm) @ w_eproj.T  # [T, 2048]
    hn = rms_norm_plus1(mx.array(prev_h), w_hnorm, group_size=2048).reshape(T, 4, 2048)
    h = (hn @ w_hproj.T + e[:, None, :]).reshape(T, 8192)

    positions = np.arange(pos_start, pos_start + T)
    cos, sin = compute_rope(positions)

    lp = "mtp.layers.0"
    mixed, inj = hc_forward(h, loader, f"{lp}.attn_hyper_connection", use_combine=True)
    attn_out = full_attn_forward(mixed, cos, sin, loader, f"{lp}.self_attn", mtp_cache)
    h = h + (attn_out[:, None, :] * inj[:, :, None]).reshape(T, 8192)

    mixed, inj = hc_forward(h, loader, f"{lp}.mlp_hyper_connection", use_combine=True)
    mlp_out, _, _ = moe_forward(mixed, loader, f"{lp}.mlp")
    h = h + (mlp_out[:, None, :] * inj[:, :, None]).reshape(T, 8192)

    final_h = hc_forward(h, loader, "mtp.hyper_connection_mixer", use_combine=False)
    w_lm = loader.load_raw_bf16_as_f32("lm_head.weight")
    logits = final_h[-1:] @ w_lm.T
    mx.eval(logits, h, final_h)
    return np.array(logits)[0], np.array(h)


def main():
    t0 = time.time()
    tok = Qwen4FastTokenizer(MODEL_DIR)
    prompt = "Q: 時計の長針と短針が1日に重なる回数は？\nA:"
    ids = tok.encode(prompt)
    print(f"Prompt ({len(ids)} tokens): {ids}")

    loader = SafetensorsLoader(MODEL_DIR)
    caches = {}
    print("Running exact BF16/FP32 streaming prefill (40 layers)...")
    prefill = run_step(ids, 0, loader, caches, list(ids), record_layers=True)
    logits0 = prefill["logits"]
    top5 = np.argsort(-logits0)[:10]
    print(f"Prefill done in {time.time() - t0:.1f}s! Top-10 next tokens:")
    for tid in top5:
        print(f"  id={tid:6d} logit={logits0[tid]:8.4f} text={tok.decode([int(tid)])!r}")

    next_tok = int(top5[0])
    # Run 1 cached decode step
    t1 = time.time()
    print(f"\nRunning 1-step cached decode with token {next_tok} ({tok.decode([next_tok])!r})...")
    dec1 = run_step([next_tok], len(ids), loader, caches, list(ids) + [next_tok], record_layers=True)
    logits1 = dec1["logits"]
    top5_1 = np.argsort(-logits1)[:10]
    print(f"Decode step 1 done in {time.time() - t1:.1f}s! Top-10 next tokens:")
    for tid in top5_1:
        print(f"  id={tid:6d} logit={logits1[tid]:8.4f} text={tok.decode([int(tid)])!r}")

    # Test MTP prediction of token after next_tok (should match top5_1[0]!)
    mtp_cache = {}
    mtp_ids = list(ids[1:]) + [next_tok]
    mtp_logits, _ = run_mtp_step(mtp_ids, prefill["pre_mixer_h"], 1, loader, mtp_cache)
    mtp_top5 = np.argsort(-mtp_logits)[:10]
    print("\nMTP step 1 prediction (predicting same position as decode step 1):")
    for tid in mtp_top5:
        print(f"  id={tid:6d} logit={mtp_logits[tid]:8.4f} text={tok.decode([int(tid)])!r}")

    np.savez(
        "/tmp/qwen4_ref.npz",
        prompt_ids=np.array(ids, dtype=np.int32),
        next_tok=np.array([next_tok], dtype=np.int32),
        prefill_embed=prefill["embed"],
        prefill_ple_ids=prefill["ple_ids"],
        prefill_ple_h=prefill["ple_h"],
        prefill_l0=prefill["layer_0_h"],
        prefill_l1=prefill["layer_1_h"],
        prefill_l2=prefill["layer_2_h"],
        prefill_l3=prefill["layer_3_h"],
        prefill_l39=prefill["layer_39_h"],
        prefill_final_h=prefill["final_h"],
        prefill_logits=logits0,
        dec1_ple_h=dec1["ple_h"],
        dec1_l0=dec1["layer_0_h"],
        dec1_l1=dec1["layer_1_h"],
        dec1_l3=dec1["layer_3_h"],
        dec1_l39=dec1["layer_39_h"],
        dec1_final_h=dec1["final_h"],
        dec1_logits=logits1,
        mtp_logits=mtp_logits,
    )
    print("\nSaved /tmp/qwen4_ref.npz successfully!")


if __name__ == "__main__":
    main()

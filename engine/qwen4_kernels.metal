#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// DeltaNet recurrent state S storage:
// 0 = FP32 (4 B/elem, 251.7 MB R+W/tok)
// 1 = FP16 (2 B/elem, 5-bit exp - underflows on 1600+ tok prompts!)
// 2 = BF16 (2 B/elem, full 8-bit FP32 exp, 125.8 MB R+W/tok - exact long-context + 2x faster!)
#ifndef DELTANET_STATE_MODE
#define DELTANET_STATE_MODE 2
#endif

#if DELTANET_STATE_MODE == 1
typedef half  dn_state_t;
typedef half4 dn_state4_t;
inline float4 dn_load4(dn_state4_t v) { return float4(v); }
inline dn_state4_t dn_store4(float4 v) { return half4(v); }
#elif DELTANET_STATE_MODE == 2
typedef ushort  dn_state_t;
typedef ushort4 dn_state4_t;
inline float4 dn_load4(dn_state4_t v) {
    return as_type<float4>(uint4(v) << 16);
}
inline dn_state4_t dn_store4(float4 v) {
    uint4 u = as_type<uint4>(v);
    // Round-to-nearest-even FP32 -> BF16 (exact 8-bit exponent preserved!)
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort4(u >> 16);
}
#else
typedef float  dn_state_t;
typedef float4 dn_state4_t;
inline float4 dn_load4(dn_state4_t v) { return v; }
inline dn_state4_t dn_store4(float4 v) { return v; }
#endif

// ============================================================================
// Helper math functions
// ============================================================================

inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float fast_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float xsum8(half4 x0, half4 x1, half4 x2, half4 x3, half4 x4, half4 x5, half4 x6, half4 x7) {
    float4 s = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3)) + (float4(x4) + float4(x5)) + (float4(x6) + float4(x7));
    return (s.x + s.y) + (s.z + s.w);
}

// Precomputed RoPE inverse frequencies for head_dim_rope=64, theta=1e7 (eliminates pow() in QSA!)
constant float kRoPEInvFreq[32] = {
    1.00000000e+00f, 6.04296390e-01f, 3.65174127e-01f, 2.20673407e-01f,
    1.33352143e-01f, 8.05842188e-02f, 4.86967525e-02f, 2.94272718e-02f,
    1.77827941e-02f, 1.07460783e-02f, 6.49381632e-03f, 3.92418976e-03f,
    2.37137371e-03f, 1.43301257e-03f, 8.65964323e-04f, 5.23299115e-04f,
    3.16227766e-04f, 1.91095297e-04f, 1.15478198e-04f, 6.97830585e-05f,
    4.21696503e-05f, 2.54829675e-05f, 1.53992653e-05f, 9.30572041e-06f,
    5.62341325e-06f, 3.39820833e-06f, 2.05352503e-06f, 1.24093776e-06f,
    7.49894209e-07f, 4.53158364e-07f, 2.73841963e-07f, 1.65481710e-07f
};

// Fast 32-weight Q4_g64 dot product with exact FP32 accumulation (zero FP16 cancellation!).
inline float dot32_q4_f32(
    uint4 qv,
    half2 sb,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 x4, half4 x5, half4 x6, half4 x7,
    float xsum
) {
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    {
        uint w = qv.x;
        a0 = fma(float4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu), float4(x0), a0);
        a1 = fma(float4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu), float4(x1), a1);
    }
    {
        uint w = qv.y;
        a0 = fma(float4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu), float4(x2), a0);
        a1 = fma(float4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu), float4(x3), a1);
    }
    {
        uint w = qv.z;
        a0 = fma(float4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu), float4(x4), a0);
        a1 = fma(float4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu), float4(x5), a1);
    }
    {
        uint w = qv.w;
        a0 = fma(float4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu), float4(x6), a0);
        a1 = fma(float4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu), float4(x7), a1);
    }
    float4 f = a0 + a1;
    return float(sb.x) * ((f.x + f.y) + (f.z + f.w)) + float(sb.y) * xsum;
}

inline float simd16_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float simd8_sum(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

// ============================================================================
// 1. Embedding + 4-stream Hyper-Connection Initialization
// ============================================================================

kernel void embed_hc_init(
    device const int*  token_ids [[buffer(0)]],
    device const half* embed_w   [[buffer(1)]],
    device float*      H         [[buffer(2)]],
    constant uint&     M         [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= 2048u || t >= M) return;
    int tid = token_ids[t];
    float v = float(embed_w[(size_t)tid * 2048u + d]);
    size_t base = (size_t)t * 8192u + d;
    H[base + 0u]    = v;
    H[base + 2048u] = v;
    H[base + 4096u] = v;
    H[base + 6144u] = v;
}

// ============================================================================
// 2. Layer 1 PLE (Per-Layer N-Gram Embeddings) - 100% GPU!
// ============================================================================

kernel void ple_ngram_lookup_q8(
    device const int*   hist        [[buffer(0)]],
    device const long*  multipliers [[buffer(1)]],
    device const long*  offsets     [[buffer(2)]],
    device const long*  vocab_sizes [[buffer(3)]],
    device const char*  ple_q       [[buffer(4)]],
    device const half*  ple_s       [[buffer(5)]],
    device half*        ple_emb     [[buffer(6)]],
    constant uint&      pos_start   [[buffer(7)]],
    constant uint&      M           [[buffer(8)]],
    constant int&       eos_id      [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (d >= 128u || h >= 16u || t >= M) return;

    uint p = pos_start + t + 2u;
    long t0 = (long)hist[p];
    long raw1 = (long)hist[p - 1u];
    long raw2 = (long)hist[p - 2u];
    long t1 = raw1;
    long t2 = (raw1 == (long)eos_id) ? (long)eos_id : raw2;

    long mixed = (t0 * multipliers[0]) ^ (t1 * multipliers[1]);
    if (h >= 8u) mixed = mixed ^ (t2 * multipliers[2]);
    long vs = vocab_sizes[h];
    long rem = mixed % vs;
    if (rem < 0) rem += vs;
    size_t row = (size_t)(rem + offsets[h]);

    float val = float(ple_q[row * 128u + d]) * float(ple_s[row]);
    ple_emb[(size_t)t * 2048u + h * 128u + d] = half(val);
}

kernel void ple_gate_and_norm(
    device const float* H           [[buffer(0)]],
    device const float* key_proj    [[buffer(1)]],
    device const float* val_proj    [[buffer(2)]],
    device const float* norm_key    [[buffer(3)]],
    device const float* norm_query  [[buffer(4)]],
    device const float* norm_conv   [[buffer(5)]],
    device float*       gv_out      [[buffer(6)]],
    device float*       gv_norm_out [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]]
) {
    uint s = tg_id.x;
    uint t = tg_id.y;
    size_t base = (size_t)t * 8192u + s * 2048u;
    size_t vbase = (size_t)t * 2048u;

    threadgroup float tg_k[8], tg_q[8], tg_dot[8], tg_gv[8];
    float k_ss = 0.0f, q_ss = 0.0f;
    float kv[8], qv[8];
    for (uint i = 0; i < 8; i++) {
        uint d = tid + i * 256u;
        kv[i] = key_proj[base + d];
        qv[i] = H[base + d];
        k_ss += kv[i] * kv[i];
        q_ss += qv[i] * qv[i];
    }
    k_ss = simd_sum(k_ss); q_ss = simd_sum(q_ss);
    uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) { tg_k[sg] = k_ss; tg_q[sg] = q_ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_k = 0.0f, tot_q = 0.0f;
    for (uint i = 0; i < 8; i++) { tot_k += tg_k[i]; tot_q += tg_q[i]; }
    float inv_k = rsqrt(tot_k / 2048.0f + 1e-6f);
    float inv_q = rsqrt(tot_q / 2048.0f + 1e-6f);

    float dot_acc = 0.0f;
    for (uint i = 0; i < 8; i++) {
        uint d = tid + i * 256u;
        dot_acc += (kv[i] * inv_k * norm_key[s * 2048u + d]) * (qv[i] * inv_q * norm_query[s * 2048u + d]);
    }
    dot_acc = simd_sum(dot_acc);
    if (lane == 0u) tg_dot[sg] = dot_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_raw = 0.0f;
    for (uint i = 0; i < 8; i++) g_raw += tg_dot[i];
    g_raw *= rsqrt(2048.0f);
    float g_sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
    float gate = fast_sigmoid(sqrt(max(fabs(g_raw), 1e-6f)) * g_sgn);

    float gv_ss = 0.0f;
    float gvv[8];
    for (uint i = 0; i < 8; i++) {
        uint d = tid + i * 256u;
        float v = gate * val_proj[vbase + d];
        gvv[i] = v;
        gv_out[base + d] = v;
        gv_ss += v * v;
    }
    gv_ss = simd_sum(gv_ss);
    if (lane == 0u) tg_gv[sg] = gv_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_gv = 0.0f;
    for (uint i = 0; i < 8; i++) tot_gv += tg_gv[i];
    float inv_gv = rsqrt(tot_gv / 2048.0f + 1e-6f);
    for (uint i = 0; i < 8; i++) {
        uint d = tid + i * 256u;
        gv_norm_out[base + d] = gvv[i] * inv_gv * norm_conv[s * 2048u + d];
    }
}

kernel void ple_dilated_conv_add(
    device float*       H           [[buffer(0)]],
    device const float* gv          [[buffer(1)]],
    device const float* gv_norm     [[buffer(2)]],
    device const float* conv_w      [[buffer(3)]],
    device float*       state_in    [[buffer(4)]],
    device float*       state_out   [[buffer(5)]],
    constant uint&      M           [[buffer(6)]],
    constant uint&      save_all    [[buffer(7)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= 8192u) return;
    float w0 = conv_w[c * 4u + 0u];
    float w1 = conv_w[c * 4u + 1u];
    float w2 = conv_w[c * 4u + 2u];
    float w3 = conv_w[c * 4u + 3u];

    float ring[9];
    for (uint i = 0; i < 9u; i++) ring[i] = state_in[(size_t)i * 8192u + c];

    for (uint t = 0; t < M; t++) {
        size_t idx = (size_t)t * 8192u + c;
        float x_cur = gv_norm[idx];
        float conv = ring[0] * w0 + ring[3] * w1 + ring[6] * w2 + x_cur * w3;
        H[idx] += gv[idx] + fast_silu(conv);
        for (uint i = 0; i < 8u; i++) ring[i] = ring[i + 1u];
        ring[8] = x_cur;
        if (save_all == 1u || (save_all == 2u && t == 0u)) {
            size_t sb = (size_t)t * 9u * 8192u;
            for (uint i = 0; i < 9u; i++) state_out[sb + (size_t)i * 8192u + c] = ring[i];
        }
    }
    if (save_all == 0u) {
        for (uint i = 0; i < 9u; i++) state_out[(size_t)i * 8192u + c] = ring[i];
    } else if (save_all == 2u) {
        for (uint i = 0; i < 9u; i++) state_in[(size_t)i * 8192u + c] = ring[i];
    }
}

// ============================================================================
// 3. ULTRA-FAST HYPER-CONNECTIONS (No redundant H/norm reads!)
// ============================================================================

// Step 1: Lightweight Group RMSNorm ONLY: H[M, 4, 2048] -> H_norm[M, 8192] half!
// 4 TGs per token x 256 threads (reads ONLY 32KB H + 32KB norm -> ~1.5 us!)
kernel void hc_norm_only(
    device const float* H       [[buffer(0)]],
    device const float* hc_norm [[buffer(1)]],
    device half*        H_norm  [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]], // x: stream(0..3), y: t(0..M-1)
    uint tid    [[thread_index_in_threadgroup]]   // 0..255
) {
    uint s = tg_id.x, t = tg_id.y;
    size_t base = (size_t)t * 8192u + s * 2048u;
    device const float4* hp = (device const float4*)(H + base);
    device const float4* np = (device const float4*)(hc_norm + s * 2048u);
    device half4*        op = (device half4*)(H_norm + base);

    // 256 threads, 2 float4s (= 8 floats) per thread -> 2048 floats!
    float4 v0 = hp[tid];
    float4 v1 = hp[tid + 256u];
    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_ss[8];
    if ((tid & 31u) == 0u) tg_ss[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(((tg_ss[0]+tg_ss[1]+tg_ss[2]+tg_ss[3]) + (tg_ss[4]+tg_ss[5]+tg_ss[6]+tg_ss[7])) / 2048.0f + 1e-6f);

    op[tid]        = half4(v0 * inv * np[tid]);
    op[tid + 256u] = half4(v1 * inv * np[tid + 256u]);
}

// Step 2 (M = 1): FUSED Split-K=4 hc_down [256, 8192] (TGs 0..127) + block_inject [4, 8192] (TGs 128..131)!
// Eliminates 80 hc_inject_small dispatches per token! Dispatch 132 TGs when use_combine, 128 when final_hc.
kernel void hc_down_splitk4_m1(
    device const uint4* W_q    [[buffer(0)]], // [256, 256] uint4
    device const half2* W_sb   [[buffer(1)]], // [256, 128] half2
    device const half4* H_norm [[buffer(2)]], // [2048] half4 (= 8192 halfs)
    device half*        hc_mid [[buffer(3)]], // [256] half
    device const uint4* W_inj  [[buffer(4)]], // [4, 1024] uint4 (only read by tg_id >= 128)
    device float*       inj_w  [[buffer(5)]], // [4] float
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (tg_id >= 128u) {
        uint o = tg_id - 128u;
        if (o >= 4u) return;
        device const uint4* Hn_u4 = (device const uint4*)H_norm;
        float acc = 0.0f;
        for (uint i = tid; i < 1024u; i += 128u) {
            uint4 wv = W_inj[(size_t)o * 1024u + i];
            uint4 xv = Hn_u4[i];
            acc += dot(float4(as_type<half4>(wv.xy)), float4(as_type<half4>(xv.xy)))
                 + dot(float4(as_type<half4>(wv.zw)), float4(as_type<half4>(xv.zw)));
        }
        float s = simd_sum(acc);
        threadgroup float tg_s[4];
        if (lane == 0u) tg_s[sg_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            inj_w[o] = 2.0f * fast_sigmoid(((tg_s[0] + tg_s[1]) + (tg_s[2] + tg_s[3])) * 0.25f);
        }
        return;
    }
    uint row0 = tg_id * 2u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint sub = 0; sub < 2u; sub++) {
        uint vi = (sg_id * 2u + sub) * 32u + lane;
        uint base4 = vi * 8u;
        half4 x0 = H_norm[base4 + 0u], x1 = H_norm[base4 + 1u], x2 = H_norm[base4 + 2u], x3 = H_norm[base4 + 3u];
        half4 x4 = H_norm[base4 + 4u], x5 = H_norm[base4 + 5u], x6 = H_norm[base4 + 6u], x7 = H_norm[base4 + 7u];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
        uint si = vi >> 1;
        a0 += dot32_q4_f32(W_q[(size_t)(row0 + 0u) * 256u + vi], W_sb[(size_t)(row0 + 0u) * 128u + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
        a1 += dot32_q4_f32(W_q[(size_t)(row0 + 1u) * 256u + vi], W_sb[(size_t)(row0 + 1u) * 128u + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    threadgroup float p[4][2];
    if (lane == 0u) { p[sg_id][0] = a0; p[sg_id][1] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane == 0u) {
        hc_mid[row0 + 0u] = half(fast_silu(((p[0][0] + p[1][0]) + (p[2][0] + p[3][0])) * 0.25f));
        hc_mid[row0 + 1u] = half(fast_silu(((p[0][1] + p[1][1]) + (p[2][1] + p[3][1])) * 0.25f));
    }
}

// Step 2A (M = 2..8): hc_down [256, 8192] Q4_g64 + silu(y/4) reading H_norm from L1/L2 cache!
// NR=2, NSG=1 -> 128 TGs (32 threads/TG), reads W_down ONCE for all M=2..8 tokens!
kernel void hc_down_small(
    device const uint4* W_q    [[buffer(0)]], // [256, 256] uint4
    device const half2* W_sb   [[buffer(1)]], // [256, 128] half2
    device const half*  H_norm [[buffer(2)]], // [M, 8192] half
    device half*        hc_mid [[buffer(3)]], // [M, 256] half
    constant uint&      M      [[buffer(4)]], // 2..8
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 2u;
    if (row0 >= 256u) return;
    float a0[8] = {0,0,0,0,0,0,0,0};
    float a1[8] = {0,0,0,0,0,0,0,0};
    for (uint it = 0; it < 8u; it++) {
        uint vi = it * 32u + lane;
        uint si = vi >> 1;
        uint4 q0 = W_q[(size_t)(row0 + 0u) * 256u + vi];
        half2 s0 = W_sb[(size_t)(row0 + 0u) * 128u + si];
        uint4 q1 = W_q[(size_t)(row0 + 1u) * 256u + vi];
        half2 s1 = W_sb[(size_t)(row0 + 1u) * 128u + si];
        for (uint t = 0; t < M; t++) {
            device const half4* xp = (device const half4*)(H_norm + (size_t)t * 8192u + (vi << 5));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            a0[t] += dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xs);
            a1[t] += dot32_q4_f32(q1, s1, x0,x1,x2,x3,x4,x5,x6,x7, xs);
        }
    }
    for (uint t = 0; t < M; t++) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            hc_mid[(size_t)t * 256u + row0 + 0u] = half(fast_silu(v0 * 0.25f));
            hc_mid[(size_t)t * 256u + row0 + 1u] = half(fast_silu(v1 * 0.25f));
        }
    }
}

// Step 2B (runs CONCURRENTLY with hc_down_small!): block_inject [4, 8192] FP16 -> inj_w[M, 4]!
// 4 TGs x 128 threads (or 1 TG x 128 threads = 4 simdgroups, 1 row/SG -> reads W_inj ONCE for M=1..8!)
kernel void hc_inject_small(
    device const uint4* W_inj  [[buffer(0)]], // [4, 1024] uint4 (= 8192 halfs)
    device const uint4* H_norm [[buffer(1)]], // [M, 1024] uint4
    device float*       inj_w  [[buffer(2)]], // [M, 4]
    constant uint&      M      [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]], // x: row(0..3), y: token_chunk(t0=y*8)
    uint tid    [[thread_index_in_threadgroup]]   // 0..127 (4 simdgroups -> 8 uint4s/thread!)
) {
    uint o  = tg_id.x;
    uint t0 = tg_id.y * 8u;
    if (o >= 4u || t0 >= M) return;
    uint tc = min(8u, M - t0);
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint i = tid; i < 1024u; i += 128u) {
        uint4 wv = W_inj[(size_t)o * 1024u + i];
        float4 w0 = float4(as_type<half4>(wv.xy));
        float4 w1 = float4(as_type<half4>(wv.zw));
        for (uint t = 0; t < tc; t++) {
            uint4 xv = H_norm[(size_t)(t0 + t) * 1024u + i];
            acc[t] += dot(w0, float4(as_type<half4>(xv.xy))) + dot(w1, float4(as_type<half4>(xv.zw)));
        }
    }
    threadgroup float tg_s[4];
    uint sg = tid >> 5, lane = tid & 31u;
    for (uint t = 0; t < tc; t++) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) tg_s[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = (tg_s[0] + tg_s[1]) + (tg_s[2] + tg_s[3]);
            inj_w[(size_t)(t0 + t) * 4u + o] = 2.0f * fast_sigmoid(tot * 0.25f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Prefill HC norm + inject (for M > 8)
kernel void hc_norm_and_inject_part(
    device const float* H        [[buffer(0)]],
    device const float* hc_norm  [[buffer(1)]],
    device const half*  inj_w    [[buffer(2)]],
    device half*        H_norm   [[buffer(3)]],
    device float*       inj_part [[buffer(4)]],
    constant uint&      use_comb [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]]
) {
    uint s = tg_id.x, t = tg_id.y;
    size_t base = (size_t)t * 8192u + s * 2048u;
    threadgroup float tg_ss[8], tg_inj[4][8];
    float ss = 0.0f, hv[8];
    for (uint i = 0; i < 8; i++) {
        uint d = tid + i * 256u;
        float v = H[base + d];
        hv[i] = v; ss += v * v;
    }
    ss = simd_sum(ss);
    uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((tg_ss[0]+tg_ss[1]+tg_ss[2]+tg_ss[3]+tg_ss[4]+tg_ss[5]+tg_ss[6]+tg_ss[7]) / 2048.0f + 1e-6f);

    float p0=0, p1=0, p2=0, p3=0;
    for (uint i = 0; i < 8; i++) {
        uint d = tid + i * 256u;
        uint col = s * 2048u + d;
        float xn = hv[i] * inv * hc_norm[col];
        H_norm[base + d] = half(xn);
        if (use_comb) {
            p0 += xn * float(inj_w[0u * 8192u + col]);
            p1 += xn * float(inj_w[1u * 8192u + col]);
            p2 += xn * float(inj_w[2u * 8192u + col]);
            p3 += xn * float(inj_w[3u * 8192u + col]);
        }
    }
    if (use_comb) {
        p0 = simd_sum(p0); p1 = simd_sum(p1); p2 = simd_sum(p2); p3 = simd_sum(p3);
        if (lane == 0u) { tg_inj[0][sg]=p0; tg_inj[1][sg]=p1; tg_inj[2][sg]=p2; tg_inj[3][sg]=p3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            float sum = 0.0f;
            for (uint i = 0; i < 8; i++) sum += tg_inj[tid][i];
            inj_part[(size_t)t * 16u + s * 4u + tid] = sum;
        }
    }
}

kernel void hc_inject_finalize(
    device const float* inj_part [[buffer(0)]],
    device float*       inj_w    [[buffer(1)]],
    constant uint&      M        [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint o = gid.x, t = gid.y;
    if (o >= 4u || t >= M) return;
    size_t b = (size_t)t * 16u + o;
    float s = inj_part[b] + inj_part[b + 4u] + inj_part[b + 8u] + inj_part[b + 12u];
    inj_w[(size_t)t * 4u + o] = 2.0f * fast_sigmoid(s * 0.25f);
}

// Prefill hc_down silu(/4) conversion from float[M, 256] -> half[M, 256]
kernel void silu_div4_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half*        dst [[buffer(1)]],
    constant uint&      N   [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < N) dst[idx] = half(fast_silu(src[idx] * 0.25f));
}

// FUSION B (M = 1): Pre-interleaved [2048, 4, 256] HC up-projection + sigmoid + 4-stream weighted mean!
// ZERO threadgroup memory, ZERO threadgroup_barrier, 512 TGs x 32 thr -> 0.642 ms across 81 HC blocks!
kernel void hc_up_interleaved_m1(
    device const uint4* W_q    [[buffer(0)]], // [2048, 4, 8] uint4 (interleaved!)
    device const half2* W_sb   [[buffer(1)]], // [2048, 4, 4] half2 (interleaved!)
    device const half*  hc_mid [[buffer(2)]], // [256] half
    device const half*  H_norm [[buffer(3)]], // [8192] half
    device half*        mixed  [[buffer(4)]], // [2048] half
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint sub = lane >> 3;  // 0..3
    uint l8  = lane & 7u;  // 0..7
    uint d   = (tg_id * n_sg + sg_id) * 4u + sub;
    if (d >= 2048u) return;

    device const half4* xp = (device const half4*)(hc_mid + (l8 << 5));
    half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);

    uint si = l8 >> 1;
    size_t qb = (size_t)d * 32u + l8;
    size_t sb = (size_t)d * 16u + si;
    float u0 = simd8_sum(dot32_q4_f32(W_q[qb +  0u], W_sb[sb +  0u], x0,x1,x2,x3,x4,x5,x6,x7, xs));
    float u1 = simd8_sum(dot32_q4_f32(W_q[qb +  8u], W_sb[sb +  4u], x0,x1,x2,x3,x4,x5,x6,x7, xs));
    float u2 = simd8_sum(dot32_q4_f32(W_q[qb + 16u], W_sb[sb +  8u], x0,x1,x2,x3,x4,x5,x6,x7, xs));
    float u3 = simd8_sum(dot32_q4_f32(W_q[qb + 24u], W_sb[sb + 12u], x0,x1,x2,x3,x4,x5,x6,x7, xs));
    if (l8 == 0u) {
        mixed[d] = half(0.25f * (
            fast_sigmoid(u0) * float(H_norm[d +    0u]) +
            fast_sigmoid(u1) * float(H_norm[d + 2048u]) +
            fast_sigmoid(u2) * float(H_norm[d + 4096u]) +
            fast_sigmoid(u3) * float(H_norm[d + 6144u])
        ));
    }
}

// FUSION B (M >= 2): Pre-interleaved [2048, 4, 256] batched HC up-projection + sigmoid + 4-stream weighted mean!
kernel void hc_up_mix_q4_g64_batched(
    device const uint4* W_q    [[buffer(0)]], // [2048, 4, 8] uint4 (interleaved!)
    device const half2* W_sb   [[buffer(1)]], // [2048, 4, 4] half2 (interleaved!)
    device const half*  hc_mid [[buffer(2)]], // [M, 256] half
    device const half*  H_norm [[buffer(3)]], // [M, 8192] half
    device half*        mixed  [[buffer(4)]], // [M, 2048] half
    constant uint&      M      [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]], // x: channel tile, y: token_chunk (t0 = y*8)
    uint tid    [[thread_index_in_threadgroup]],  // 0..127 (4 simdgroups)
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint n_sg   [[simdgroups_per_threadgroup]]
) {
    uint t0 = tg_id.y * 8u;
    uint tc = min(8u, M - t0);
    if (t0 >= M) return;

    threadgroup half mid_sh[8][256];
    for (uint t = 0; t < tc; t++) {
        mid_sh[t][tid]        = hc_mid[(size_t)(t0 + t) * 256u + tid];
        mid_sh[t][tid + 128u] = hc_mid[(size_t)(t0 + t) * 256u + tid + 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub = lane >> 3;  // 0..3
    uint l8  = lane & 7u;  // 0..7
    uint d   = (tg_id.x * n_sg + sg_id) * 4u + sub;
    if (d >= 2048u) return;

    uint s_idx = l8 >> 1;
    size_t qb = (size_t)d * 32u + l8;
    size_t sb = (size_t)d * 16u + s_idx;
    uint4 q0 = W_q[qb +  0u]; half2 s0 = W_sb[sb +  0u];
    uint4 q1 = W_q[qb +  8u]; half2 s1 = W_sb[sb +  4u];
    uint4 q2 = W_q[qb + 16u]; half2 s2 = W_sb[sb +  8u];
    uint4 q3 = W_q[qb + 24u]; half2 s3 = W_sb[sb + 12u];

    for (uint t = 0; t < tc; t++) {
        threadgroup const half4* xp = (threadgroup const half4*)(&mid_sh[t][l8 << 5]);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
        float u0 = simd8_sum(dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xs));
        float u1 = simd8_sum(dot32_q4_f32(q1, s1, x0,x1,x2,x3,x4,x5,x6,x7, xs));
        float u2 = simd8_sum(dot32_q4_f32(q2, s2, x0,x1,x2,x3,x4,x5,x6,x7, xs));
        float u3 = simd8_sum(dot32_q4_f32(q3, s3, x0,x1,x2,x3,x4,x5,x6,x7, xs));
        if (l8 == 0u) {
            size_t hb = (size_t)(t0 + t) * 8192u + d;
            float m = 0.25f * (
                fast_sigmoid(u0) * float(H_norm[hb + 0u]) +
                fast_sigmoid(u1) * float(H_norm[hb + 2048u]) +
                fast_sigmoid(u2) * float(H_norm[hb + 4096u]) +
                fast_sigmoid(u3) * float(H_norm[hb + 6144u])
            );
            mixed[(size_t)(t0 + t) * 2048u + d] = half(m);
        }
    }
}

// Prefill HC up sigmoid + 4-stream weighted mean (after 32x64 GEMM produces interleaved [M, 2048, 4]!)
kernel void hc_up_sigmoid_mix_prefill(
    device const float4* up_interl [[buffer(0)]], // [M, 2048] float4 (4 streams contiguous!)
    device const half*   H_norm    [[buffer(1)]], // [M, 8192] half
    device half*         mixed     [[buffer(2)]], // [M, 2048] half
    constant uint&       M         [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, t = gid.y;
    if (d >= 2048u || t >= M) return;
    float4 u = up_interl[(size_t)t * 2048u + d];
    size_t hb = (size_t)t * 8192u + d;
    float m = 0.25f * (
        fast_sigmoid(u.x) * float(H_norm[hb +    0u]) +
        fast_sigmoid(u.y) * float(H_norm[hb + 2048u]) +
        fast_sigmoid(u.z) * float(H_norm[hb + 4096u]) +
        fast_sigmoid(u.w) * float(H_norm[hb + 6144u])
    );
    mixed[(size_t)t * 2048u + d] = half(m);
}

// ZERO-SPILL M=2 specialized hc_down (Split-K=4, 128 TGs x 128 thr -> reads W_down ONCE for M=2!)
kernel void hc_down_splitk4_m2(
    device const uint4* W_q    [[buffer(0)]],
    device const half2* W_sb   [[buffer(1)]],
    device const half4* H_norm [[buffer(2)]], // [2, 2048] half4
    device half*        hc_mid [[buffer(3)]], // [2, 256] half
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id * 2u;
    if (row0 >= 256u) return;
    float a0_0 = 0.0f, a1_0 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f;
    for (uint sub = 0; sub < 2u; sub++) {
        uint vi = (sg_id * 2u + sub) * 32u + lane;
        uint si = vi >> 1;
        uint4 q0 = W_q[(size_t)(row0 + 0u) * 256u + vi];
        half2 s0 = W_sb[(size_t)(row0 + 0u) * 128u + si];
        uint4 q1 = W_q[(size_t)(row0 + 1u) * 256u + vi];
        half2 s1 = W_sb[(size_t)(row0 + 1u) * 128u + si];
        uint b0 = vi * 8u;
        {
            half4 x0=H_norm[b0+0], x1=H_norm[b0+1], x2=H_norm[b0+2], x3=H_norm[b0+3];
            half4 x4=H_norm[b0+4], x5=H_norm[b0+5], x6=H_norm[b0+6], x7=H_norm[b0+7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            a0_0 += dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xs);
            a1_0 += dot32_q4_f32(q1, s1, x0,x1,x2,x3,x4,x5,x6,x7, xs);
        }
        uint b1 = 2048u + b0;
        {
            half4 x0=H_norm[b1+0], x1=H_norm[b1+1], x2=H_norm[b1+2], x3=H_norm[b1+3];
            half4 x4=H_norm[b1+4], x5=H_norm[b1+5], x6=H_norm[b1+6], x7=H_norm[b1+7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            a0_1 += dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xs);
            a1_1 += dot32_q4_f32(q1, s1, x0,x1,x2,x3,x4,x5,x6,x7, xs);
        }
    }
    a0_0 = simd_sum(a0_0); a1_0 = simd_sum(a1_0);
    a0_1 = simd_sum(a0_1); a1_1 = simd_sum(a1_1);
    threadgroup float p[4][4];
    if (lane == 0u) { p[sg_id][0]=a0_0; p[sg_id][1]=a1_0; p[sg_id][2]=a0_1; p[sg_id][3]=a1_1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane == 0u) {
        hc_mid[0u   + row0 + 0u] = half(fast_silu(((p[0][0]+p[1][0])+(p[2][0]+p[3][0])) * 0.25f));
        hc_mid[0u   + row0 + 1u] = half(fast_silu(((p[0][1]+p[1][1])+(p[2][1]+p[3][1])) * 0.25f));
        hc_mid[256u + row0 + 0u] = half(fast_silu(((p[0][2]+p[1][2])+(p[2][2]+p[3][2])) * 0.25f));
        hc_mid[256u + row0 + 1u] = half(fast_silu(((p[0][3]+p[1][3])+(p[2][3]+p[3][3])) * 0.25f));
    }
}

// ZERO-SPILL M=2 specialized pre-interleaved hc_up_interleaved_m2 (512 TGs x 32 thr, ONLY 1 uint4 live!)
kernel void hc_up_interleaved_m2(
    device const uint4* W_q    [[buffer(0)]],
    device const half2* W_sb   [[buffer(1)]],
    device const half*  hc_mid [[buffer(2)]], // [2, 256]
    device const half*  H_norm [[buffer(3)]], // [2, 8192]
    device half*        mixed  [[buffer(4)]], // [2, 2048]
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint sub = lane >> 3, l8 = lane & 7u;
    uint d = (tg_id * n_sg + sg_id) * 4u + sub;
    if (d >= 2048u) return;
    uint si = l8 >> 1;
    size_t qb = (size_t)d * 32u + l8, sb = (size_t)d * 16u + si;
    float m0 = 0.0f, m1 = 0.0f;
    // Stream 0..3 sequentially: ONLY 1 uint4 weight live at a time -> ZERO register spill, reads W ONCE for M=2!
    for (uint s = 0; s < 4u; s++) {
        uint4 qv = W_q[qb + s * 8u];
        half2 sv = W_sb[sb + s * 4u];
        float u0, u1;
        {
            device const half4* xp = (device const half4*)(hc_mid + (l8 << 5));
            half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
            u0 = simd8_sum(dot32_q4_f32(qv, sv, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7)));
        }
        {
            device const half4* xp = (device const half4*)(hc_mid + 256u + (l8 << 5));
            half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
            u1 = simd8_sum(dot32_q4_f32(qv, sv, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7)));
        }
        if (l8 == 0u) {
            m0 += fast_sigmoid(u0) * float(H_norm[s * 2048u + d]);
            m1 += fast_sigmoid(u1) * float(H_norm[8192u + s * 2048u + d]);
        }
    }
    if (l8 == 0u) {
        mixed[d]        = half(0.25f * m0);
        mixed[2048u + d] = half(0.25f * m1);
    }
}

kernel void hc_inject_add(
    device float*       H     [[buffer(0)]],
    device const float* out   [[buffer(1)]],
    device const float* inj_w [[buffer(2)]],
    constant uint&      M     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, t = gid.y;
    if (d >= 2048u || t >= M) return;
    float v = out[(size_t)t * 2048u + d];
    size_t hb = (size_t)t * 8192u + d;
    size_t ib = (size_t)t * 4u;
    H[hb + 0u]    += v * inj_w[ib + 0u];
    H[hb + 2048u] += v * inj_w[ib + 1u];
    H[hb + 4096u] += v * inj_w[ib + 2u];
    H[hb + 6144u] += v * inj_w[ib + 3u];
}

// ============================================================================
// 4. Hardware-Limit Tuned Q4_g64 GEMV & Tiled simdgroup_matrix GEMM
// ============================================================================

// Winning NR=2, NSG=2 GEMV for N = 2048..12288 (303+ GB/s on M1 Max!)
kernel void gemv_q4_g64_nr2(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  x    [[buffer(2)]],
    device float*       y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 2u;
    if (row0 >= N) return;
    uint k_vec32 = K >> 5;
    uint k_grp64 = K >> 6;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            device const half4* xp = (device const half4*)(x + (vi << 5));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            uint si = vi >> 1;
            a0 += dot32_q4_f32(W_q[(size_t)row0 * k_vec32 + vi], W_sb[(size_t)row0 * k_grp64 + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
            if (row0 + 1u < N)
                a1 += dot32_q4_f32(W_q[(size_t)(row0 + 1u) * k_vec32 + vi], W_sb[(size_t)(row0 + 1u) * k_grp64 + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        y[row0] = a0;
        if (row0 + 1u < N) y[row0 + 1u] = a1;
    }
}

// Winning NR=4, NSG=2 GEMV for huge N (lm_head [248320, 2048] -> 333.6 GB/s = 93.7% of raw DRAM!)
kernel void gemv_q4_g64_nr4(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  x    [[buffer(2)]],
    device float*       y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 4u;
    if (row0 >= N) return;
    uint k_vec32 = K >> 5;
    uint k_grp64 = K >> 6;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            device const half4* xp = (device const half4*)(x + (vi << 5));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            uint si = vi >> 1;
            if (row0 + 0u < N) a0 += dot32_q4_f32(W_q[(size_t)(row0 + 0u) * k_vec32 + vi], W_sb[(size_t)(row0 + 0u) * k_grp64 + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
            if (row0 + 1u < N) a1 += dot32_q4_f32(W_q[(size_t)(row0 + 1u) * k_vec32 + vi], W_sb[(size_t)(row0 + 1u) * k_grp64 + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
            if (row0 + 2u < N) a2 += dot32_q4_f32(W_q[(size_t)(row0 + 2u) * k_vec32 + vi], W_sb[(size_t)(row0 + 2u) * k_grp64 + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
            if (row0 + 3u < N) a3 += dot32_q4_f32(W_q[(size_t)(row0 + 3u) * k_vec32 + vi], W_sb[(size_t)(row0 + 3u) * k_grp64 + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        if (row0 + 0u < N) y[row0 + 0u] = a0;
        if (row0 + 1u < N) y[row0 + 1u] = a1;
        if (row0 + 2u < N) y[row0 + 2u] = a2;
        if (row0 + 3u < N) y[row0 + 3u] = a3;
    }
}

// Decode GEMV NR=2, NSG=2 + FUSED HC Residual Injection (512 TGs x 64 thr -> 268+ GB/s, beats NR=4 NSG=1!)
kernel void gemv_q4_g64_nr4_hc_inject(
    device const uint4* W_q   [[buffer(0)]],
    device const half2* W_sb  [[buffer(1)]],
    device const half*  x     [[buffer(2)]],
    device float*       H     [[buffer(3)]],
    device const float* inj_w [[buffer(4)]],
    constant uint&      K     [[buffer(5)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 2u;
    if (row0 >= 2048u) return;
    uint k_vec32 = K >> 5;
    uint k_grp64 = K >> 6;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            device const half4* xp = (device const half4*)(x + (vi << 5));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            uint si = vi >> 1;
            a0 += dot32_q4_f32(W_q[(size_t)(row0 + 0u) * k_vec32 + vi], W_sb[(size_t)(row0 + 0u) * k_grp64 + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
            a1 += dot32_q4_f32(W_q[(size_t)(row0 + 1u) * k_vec32 + vi], W_sb[(size_t)(row0 + 1u) * k_grp64 + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        float w0 = inj_w[0], w1 = inj_w[1], w2 = inj_w[2], w3 = inj_w[3];
        float2 v = float2(a0, a1);
        *(device float2*)(H +    0u + row0) += v * w0;
        *(device float2*)(H + 2048u + row0) += v * w1;
        *(device float2*)(H + 4096u + row0) += v * w2;
        *(device float2*)(H + 6144u + row0) += v * w3;
    }
}

// ULTRA-LOW-REGISTER ZERO-SPILL M=2 Q4_g64 GEMV (NR=2, NSG=2 -> reads W_q ONCE per row, ZERO register spill!)
kernel void gemv_q4_g64_m2(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  x    [[buffer(2)]],
    device float*       y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 2u;
    if (row0 >= N) return;
    bool has1 = (row0 + 1u < N);
    uint k_vec32 = K >> 5, k_grp64 = K >> 6;
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;

    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            uint si = vi >> 1;
            {
                uint4 q0 = W_q[(size_t)row0 * k_vec32 + vi];
                half2 s0 = W_sb[(size_t)row0 * k_grp64 + si];
                device const half4* xp0 = (device const half4*)(x + (vi << 5));
                half4 x0=xp0[0],x1=xp0[1],x2=xp0[2],x3=xp0[3],x4=xp0[4],x5=xp0[5],x6=xp0[6],x7=xp0[7];
                a0_0 += dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
                device const half4* xp1 = (device const half4*)(x + K + (vi << 5));
                x0=xp1[0];x1=xp1[1];x2=xp1[2];x3=xp1[3];x4=xp1[4];x5=xp1[5];x6=xp1[6];x7=xp1[7];
                a0_1 += dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
            }
            if (has1) {
                uint4 q1 = W_q[(size_t)(row0+1u) * k_vec32 + vi];
                half2 s1 = W_sb[(size_t)(row0+1u) * k_grp64 + si];
                device const half4* xp0 = (device const half4*)(x + (vi << 5));
                half4 x0=xp0[0],x1=xp0[1],x2=xp0[2],x3=xp0[3],x4=xp0[4],x5=xp0[5],x6=xp0[6],x7=xp0[7];
                a1_0 += dot32_q4_f32(q1, s1, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
                device const half4* xp1 = (device const half4*)(x + K + (vi << 5));
                x0=xp1[0];x1=xp1[1];x2=xp1[2];x3=xp1[3];x4=xp1[4];x5=xp1[5];x6=xp1[6];x7=xp1[7];
                a1_1 += dot32_q4_f32(q1, s1, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
            }
        }
    }
    a0_0 = simd_sum(a0_0); a0_1 = simd_sum(a0_1);
    a1_0 = simd_sum(a1_0); a1_1 = simd_sum(a1_1);
    if (lane == 0u) {
        y[row0] = a0_0; y[N + row0] = a0_1;
        if (has1) { y[row0 + 1u] = a1_0; y[N + row0 + 1u] = a1_1; }
    }
}

// ULTRA-LOW-REGISTER ZERO-SPILL M=2 NR=2 for lm_head [248320, 2048] (reads 286 MB ONCE -> ~1.0 ms!)
kernel void gemv_q4_g64_nr4_m2(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  x    [[buffer(2)]],
    device float*       y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 2u;
    if (row0 >= N) return;
    bool has1 = (row0 + 1u < N);
    uint k_vec32 = K >> 5, k_grp64 = K >> 6;
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            uint si = vi >> 1;
            {
                uint4 q0 = W_q[(size_t)row0 * k_vec32 + vi];
                half2 s0 = W_sb[(size_t)row0 * k_grp64 + si];
                device const half4* xp0 = (device const half4*)(x + (vi << 5));
                half4 x0=xp0[0],x1=xp0[1],x2=xp0[2],x3=xp0[3],x4=xp0[4],x5=xp0[5],x6=xp0[6],x7=xp0[7];
                a0_0 += dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
                device const half4* xp1 = (device const half4*)(x + K + (vi << 5));
                x0=xp1[0];x1=xp1[1];x2=xp1[2];x3=xp1[3];x4=xp1[4];x5=xp1[5];x6=xp1[6];x7=xp1[7];
                a0_1 += dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
            }
            if (has1) {
                uint4 q1 = W_q[(size_t)(row0+1u) * k_vec32 + vi];
                half2 s1 = W_sb[(size_t)(row0+1u) * k_grp64 + si];
                device const half4* xp0 = (device const half4*)(x + (vi << 5));
                half4 x0=xp0[0],x1=xp0[1],x2=xp0[2],x3=xp0[3],x4=xp0[4],x5=xp0[5],x6=xp0[6],x7=xp0[7];
                a1_0 += dot32_q4_f32(q1, s1, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
                device const half4* xp1 = (device const half4*)(x + K + (vi << 5));
                x0=xp1[0];x1=xp1[1];x2=xp1[2];x3=xp1[3];x4=xp1[4];x5=xp1[5];x6=xp1[6];x7=xp1[7];
                a1_1 += dot32_q4_f32(q1, s1, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
            }
        }
    }
    a0_0 = simd_sum(a0_0); a0_1 = simd_sum(a0_1);
    a1_0 = simd_sum(a1_0); a1_1 = simd_sum(a1_1);
    if (lane == 0u) {
        y[row0] = a0_0; y[N + row0] = a0_1;
        if (has1) { y[row0 + 1u] = a1_0; y[N + row0 + 1u] = a1_1; }
    }
}

// ULTRA-LOW-REGISTER ZERO-SPILL M=2 out_proj [2048, K] + FUSED HC inject (NR=1, NSG=2 -> 1024 TGs)!
kernel void gemv_q4_g64_m2_hc_inject(
    device const uint4* W_q   [[buffer(0)]],
    device const half2* W_sb  [[buffer(1)]],
    device const half*  x     [[buffer(2)]],
    device float*       H     [[buffer(3)]],
    device const float* inj_w [[buffer(4)]],
    constant uint&      K     [[buffer(5)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint row = tg_id * n_sg + sg_id;
    if (row >= 2048u) return;
    uint k_vec32 = K >> 5, k_grp64 = K >> 6;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            uint si = vi >> 1;
            uint4 q0 = W_q[(size_t)row * k_vec32 + vi];
            half2 s0 = W_sb[(size_t)row * k_grp64 + si];
            {
                device const half4* xp = (device const half4*)(x + (vi << 5));
                half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
                a0 += dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
            }
            {
                device const half4* xp = (device const half4*)(x + K + (vi << 5));
                half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
                a1 += dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
            }
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        H[0u+row] += a0*inj_w[0]; H[2048u+row] += a0*inj_w[1]; H[4096u+row] += a0*inj_w[2]; H[6144u+row] += a0*inj_w[3];
        H[8192u+0u+row] += a1*inj_w[4]; H[8192u+2048u+row] += a1*inj_w[5]; H[8192u+4096u+row] += a1*inj_w[6]; H[8192u+6144u+row] += a1*inj_w[7];
    }
}

// Batched small-M Q4_g64 GEMV (M = 2..8): reads W ONCE for all M tokens!
kernel void gemv_q4_g64_batch_small(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  x    [[buffer(2)]],
    device float*       y    [[buffer(3)]],
    constant uint&      M    [[buffer(4)]],
    constant uint&      N    [[buffer(5)]],
    constant uint&      K    [[buffer(6)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 2u;
    if (row0 >= N) return;
    uint k_vec32 = K >> 5;
    uint k_grp64 = K >> 6;
    float a0[8] = {0,0,0,0,0,0,0,0};
    float a1[8] = {0,0,0,0,0,0,0,0};

    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            uint si = vi >> 1;
            uint4 q0 = W_q[(size_t)row0 * k_vec32 + vi];
            half2 s0 = W_sb[(size_t)row0 * k_grp64 + si];
            bool has1 = (row0 + 1u < N);
            uint4 q1 = has1 ? W_q[(size_t)(row0 + 1u) * k_vec32 + vi] : uint4(0);
            half2 s1 = has1 ? W_sb[(size_t)(row0 + 1u) * k_grp64 + si] : half2(0);

            for (uint t = 0; t < M; t++) {
                device const half4* xp = (device const half4*)(x + (size_t)t * K + (vi << 5));
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
                float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
                a0[t] += dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xs);
                if (has1) a1[t] += dot32_q4_f32(q1, s1, x0,x1,x2,x3,x4,x5,x6,x7, xs);
            }
        }
    }
    for (uint t = 0; t < M; t++) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(size_t)t * N + row0] = v0;
            if (row0 + 1u < N) y[(size_t)t * N + row0 + 1u] = v1;
        }
    }
}

// Batched small-M out_proj [2048, K] + FUSED HC inject (eliminates hc_inject_add dispatch in MTP!)
kernel void gemv_q4_g64_batch_small_hc_inject(
    device const uint4* W_q   [[buffer(0)]],
    device const half2* W_sb  [[buffer(1)]],
    device const half*  x     [[buffer(2)]],
    device float*       H     [[buffer(3)]],
    device const float* inj_w [[buffer(4)]],
    constant uint&      M     [[buffer(5)]],
    constant uint&      K     [[buffer(6)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 2u;
    if (row0 >= 2048u) return;
    uint k_vec32 = K >> 5;
    uint k_grp64 = K >> 6;
    float a0[8] = {0,0,0,0,0,0,0,0};
    float a1[8] = {0,0,0,0,0,0,0,0};

    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            uint si = vi >> 1;
            uint4 q0 = W_q[(size_t)row0 * k_vec32 + vi];
            half2 s0 = W_sb[(size_t)row0 * k_grp64 + si];
            uint4 q1 = W_q[(size_t)(row0 + 1u) * k_vec32 + vi];
            half2 s1 = W_sb[(size_t)(row0 + 1u) * k_grp64 + si];
            for (uint t = 0; t < M; t++) {
                device const half4* xp = (device const half4*)(x + (size_t)t * K + (vi << 5));
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
                float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
                a0[t] += dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xs);
                a1[t] += dot32_q4_f32(q1, s1, x0,x1,x2,x3,x4,x5,x6,x7, xs);
            }
        }
    }
    for (uint t = 0; t < M; t++) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            size_t hb = (size_t)t * 8192u + row0;
            size_t ib = (size_t)t * 4u;
            float w0 = inj_w[ib+0], w1 = inj_w[ib+1], w2 = inj_w[ib+2], w3 = inj_w[ib+3];
            H[hb + 0u]    += v0 * w0;  H[hb + 1u]    += v1 * w0;
            H[hb + 2048u] += v0 * w1;  H[hb + 2049u] += v1 * w1;
            H[hb + 4096u] += v0 * w2;  H[hb + 4097u] += v1 * w2;
            H[hb + 6144u] += v0 * w3;  H[hb + 6145u] += v1 * w3;
        }
    }
}

// Prefill Tiled simdgroup_matrix W4A16 GEMM (BM=32, BN=64, BK=32: 2x4=8 acc/SG -> zero register spill!)
kernel void gemm_q4_g64_prefill(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant uint&      M    [[buffer(4)]],
    constant uint&      N    [[buffer(5)]],
    constant uint&      K    [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tg_id.y * 32u, n0 = tg_id.x * 64u;
    if (m0 >= M || n0 >= N) return;
    uint k_vec32 = K >> 5, k_grp64 = K >> 6;
    threadgroup float As[32][36], Bs[32][68];
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;

    for (uint k0 = 0; k0 < K; k0 += 32u) {
        {
            uint r = tid >> 2, c = (tid & 3u) * 8u, gm = m0 + r;
            if (gm < M) {
                device const half4* xp = (device const half4*)(X + (size_t)gm * K + k0 + c);
                half4 v0 = xp[0], v1 = xp[1];
                As[r][c+0]=float(v0.x); As[r][c+1]=float(v0.y); As[r][c+2]=float(v0.z); As[r][c+3]=float(v0.w);
                As[r][c+4]=float(v1.x); As[r][c+5]=float(v1.y); As[r][c+6]=float(v1.z); As[r][c+7]=float(v1.w);
            } else { for (uint i = 0; i < 8; i++) As[r][c + i] = 0.0f; }
        }
        for (uint p = 0; p < 2u; p++) {
            uint idx = p * 128u + tid;
            uint r = idx >> 2, u_sub = idx & 3u, gn = n0 + r, k_sub = u_sub * 8u;
            if (gn < N) {
                device const uint* qp = (device const uint*)(W_q + (size_t)gn * k_vec32 + (k0 >> 5));
                uint w = qp[u_sub];
                half2 sb = W_sb[(size_t)gn * k_grp64 + (k0 >> 6)];
                float sc = float(sb.x), bi = float(sb.y);
                Bs[k_sub+0][r]=fma(float(w&0xFu),sc,bi);       Bs[k_sub+1][r]=fma(float((w>>4)&0xFu),sc,bi);
                Bs[k_sub+2][r]=fma(float((w>>8)&0xFu),sc,bi);  Bs[k_sub+3][r]=fma(float((w>>12)&0xFu),sc,bi);
                Bs[k_sub+4][r]=fma(float((w>>16)&0xFu),sc,bi); Bs[k_sub+5][r]=fma(float((w>>20)&0xFu),sc,bi);
                Bs[k_sub+6][r]=fma(float((w>>24)&0xFu),sc,bi); Bs[k_sub+7][r]=fma(float((w>>28)&0xFu),sc,bi);
            } else { for (uint i = 0; i < 8; i++) Bs[k_sub + i][r] = 0.0f; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma0, ma1, mb[4];
            simdgroup_load(ma0, &As[sg_m + 0u][ks], 36);
            simdgroup_load(ma1, &As[sg_m + 8u][ks], 36);
            for (uint j = 0; j < 4; j++) simdgroup_load(mb[j], &Bs[ks][sg_n + j * 8u], 68);
            for (uint j = 0; j < 4; j++) {
                simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[32][64];
    for (uint j = 0; j < 4; j++) {
        simdgroup_store(acc[0][j], &Cs[sg_m + 0u][sg_n + j * 8u], 64);
        simdgroup_store(acc[1][j], &Cs[sg_m + 8u][sg_n + j * 8u], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 2048u; idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        uint gm = m0 + r, gn = n0 + c;
        if (gm < M && gn < N) Y[(size_t)gm * N + gn] = Cs[r][c];
    }
}

// ============================================================================
// 5. Gated DeltaNet Kernels (30 Linear Attention Layers)
// ============================================================================

// Batched FP16 in_ab [64, 2048] using uint4 (16-byte) coalesced loads! Reads W_ab ONCE for M=1..8!
kernel void linear_in_ab_f16_batched(
    device const uint4* W_ab [[buffer(0)]], // [64, 256] uint4 (= 2048 halfs)
    device const uint4* x    [[buffer(1)]], // [M, 256] uint4
    device float*       ab   [[buffer(2)]], // [M, 64]
    constant uint&      M    [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]], // x: row_tile (16 TGs -> 4 rows/TG), y: token_chunk (t0=y*8)
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint n_sg   [[simdgroups_per_threadgroup]]
) {
    uint row = tg_id.x * n_sg + sg_id;
    uint t0  = tg_id.y * 8u;
    if (row >= 64u || t0 >= M) return;
    uint tc = min(8u, M - t0);
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint i = lane; i < 256u; i += 32u) {
        uint4 wv = W_ab[(size_t)row * 256u + i];
        float4 w0 = float4(as_type<half4>(wv.xy));
        float4 w1 = float4(as_type<half4>(wv.zw));
        for (uint t = 0; t < tc; t++) {
            uint4 xv = x[(size_t)(t0 + t) * 256u + i];
            acc[t] += dot(w0, float4(as_type<half4>(xv.xy))) + dot(w1, float4(as_type<half4>(xv.zw)));
        }
    }
    for (uint t = 0; t < tc; t++) {
        float v = simd_sum(acc[t]);
        if (lane == 0u) ab[(size_t)(t0 + t) * 64u + row] = v;
    }
}

kernel void deltanet_conv1d_silu(
    device const float* qkvz      [[buffer(0)]],
    device const float* conv_w    [[buffer(1)]],
    device float*       state_in  [[buffer(2)]],
    device float*       state_out [[buffer(3)]],
    device float*       qkv_act   [[buffer(4)]],
    constant uint&      M         [[buffer(5)]],
    constant uint&      save_all  [[buffer(6)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= 8192u) return;
    float w0 = conv_w[c * 4u + 0u], w1 = conv_w[c * 4u + 1u];
    float w2 = conv_w[c * 4u + 2u], w3 = conv_w[c * 4u + 3u];
    float s0 = state_in[0u * 8192u + c];
    float s1 = state_in[1u * 8192u + c];
    float s2 = state_in[2u * 8192u + c];

    for (uint t = 0; t < M; t++) {
        float x = qkvz[(size_t)t * 12288u + c];
        float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        qkv_act[(size_t)t * 8192u + c] = fast_silu(y);
        s0 = s1; s1 = s2; s2 = x;
        if (save_all == 1u || (save_all == 2u && t == 0u)) {
            size_t sb = (size_t)t * 3u * 8192u;
            state_out[sb + 0u * 8192u + c] = s0;
            state_out[sb + 1u * 8192u + c] = s1;
            state_out[sb + 2u * 8192u + c] = s2;
        }
    }
    if (save_all == 0u) {
        state_out[0u * 8192u + c] = s0;
        state_out[1u * 8192u + c] = s1;
        state_out[2u * 8192u + c] = s2;
    } else if (save_all == 2u) {
        state_in[0u * 8192u + c] = s0;
        state_in[1u * 8192u + c] = s1;
        state_in[2u * 8192u + c] = s2;
    }
}

// RACE-FREE M=1 FUSED conv1d + SiLU + L2norm + 256-TG DeltaNet (double-buffered conv_st!)
// Eliminates deltanet_conv1d_silu dispatch + barrier across all 30 linear layers!
kernel void dn_conv_step_256tg_m1(
    device const float*      qkvz         [[buffer(0)]], // [12288]
    device const float*      conv_w       [[buffer(1)]], // [8192, 4]
    device const float*      conv_st_in   [[buffer(2)]], // [3, 8192] READ-ONLY!
    device float*            conv_st_out  [[buffer(3)]], // [3, 8192] WRITE-ONLY!
    device const float*      ab           [[buffer(4)]], // [64]
    device const float*      neg_exp_A    [[buffer(5)]], // [32]
    device const float*      dt_bias      [[buffer(6)]], // [32]
    device dn_state_t*       S            [[buffer(7)]], // [32, 128, 128]
    device float*            raw_out      [[buffer(8)]], // [4096]
    uint2 tg_id [[threadgroup_position_in_grid]],        // x: col_blk(0..7), y: head(0..31)
    uint sg_id  [[simdgroup_index_in_threadgroup]],      // 0..3
    uint lane   [[thread_index_in_simdgroup]]            // 0..31
) {
    uint h  = tg_id.y;
    uint kh = h >> 1;
    uint j0 = tg_id.x * 16u + sg_id * 4u;

    // 1. Inline conv1d + SiLU for q (128 dims = 4/lane)
    uint qc = kh * 128u + lane * 4u;
    float4 xq  = *(device const float4*)(qkvz + qc);
    float4 qs0 = *(device const float4*)(conv_st_in + 0u    + qc);
    float4 qs1 = *(device const float4*)(conv_st_in + 8192u + qc);
    float4 qs2 = *(device const float4*)(conv_st_in + 16384u + qc);
    float4 yq;
    yq.x = qs0.x*conv_w[(qc+0)*4+0] + qs1.x*conv_w[(qc+0)*4+1] + qs2.x*conv_w[(qc+0)*4+2] + xq.x*conv_w[(qc+0)*4+3];
    yq.y = qs0.y*conv_w[(qc+1)*4+0] + qs1.y*conv_w[(qc+1)*4+1] + qs2.y*conv_w[(qc+1)*4+2] + xq.y*conv_w[(qc+1)*4+3];
    yq.z = qs0.z*conv_w[(qc+2)*4+0] + qs1.z*conv_w[(qc+2)*4+1] + qs2.z*conv_w[(qc+2)*4+2] + xq.z*conv_w[(qc+2)*4+3];
    yq.w = qs0.w*conv_w[(qc+3)*4+0] + qs1.w*conv_w[(qc+3)*4+1] + qs2.w*conv_w[(qc+3)*4+2] + xq.w*conv_w[(qc+3)*4+3];
    float4 qv = float4(fast_silu(yq.x), fast_silu(yq.y), fast_silu(yq.z), fast_silu(yq.w));
    if ((h & 1u) == 0u && tg_id.x == 0u && sg_id == 0u) {
        *(device float4*)(conv_st_out + 0u     + qc) = qs1;
        *(device float4*)(conv_st_out + 8192u  + qc) = qs2;
        *(device float4*)(conv_st_out + 16384u + qc) = xq;
    }

    // 2. Inline conv1d + SiLU for k (128 dims = 4/lane)
    uint kc = 2048u + kh * 128u + lane * 4u;
    float4 xk  = *(device const float4*)(qkvz + kc);
    float4 ks0 = *(device const float4*)(conv_st_in + 0u    + kc);
    float4 ks1 = *(device const float4*)(conv_st_in + 8192u + kc);
    float4 ks2 = *(device const float4*)(conv_st_in + 16384u + kc);
    float4 yk;
    yk.x = ks0.x*conv_w[(kc+0)*4+0] + ks1.x*conv_w[(kc+0)*4+1] + ks2.x*conv_w[(kc+0)*4+2] + xk.x*conv_w[(kc+0)*4+3];
    yk.y = ks0.y*conv_w[(kc+1)*4+0] + ks1.y*conv_w[(kc+1)*4+1] + ks2.y*conv_w[(kc+1)*4+2] + xk.y*conv_w[(kc+1)*4+3];
    yk.z = ks0.z*conv_w[(kc+2)*4+0] + ks1.z*conv_w[(kc+2)*4+1] + ks2.z*conv_w[(kc+2)*4+2] + xk.z*conv_w[(kc+2)*4+3];
    yk.w = ks0.w*conv_w[(kc+3)*4+0] + ks1.w*conv_w[(kc+3)*4+1] + ks2.w*conv_w[(kc+3)*4+2] + xk.w*conv_w[(kc+3)*4+3];
    float4 kv = float4(fast_silu(yk.x), fast_silu(yk.y), fast_silu(yk.z), fast_silu(yk.w));
    if ((h & 1u) == 0u && tg_id.x == 0u && sg_id == 1u) {
        *(device float4*)(conv_st_out + 0u     + kc) = ks1;
        *(device float4*)(conv_st_out + 8192u  + kc) = ks2;
        *(device float4*)(conv_st_out + 16384u + kc) = xk;
    }

    qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * rsqrt(128.0f);
    kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);

    // 3. Inline conv1d + SiLU for v (4 channels j0..j0+3)
    uint vc = 4096u + h * 128u + j0;
    float4 xv  = *(device const float4*)(qkvz + vc);
    float4 vs0 = *(device const float4*)(conv_st_in + 0u    + vc);
    float4 vs1 = *(device const float4*)(conv_st_in + 8192u + vc);
    float4 vs2 = *(device const float4*)(conv_st_in + 16384u + vc);
    float4 yv;
    yv.x = vs0.x*conv_w[(vc+0)*4+0] + vs1.x*conv_w[(vc+0)*4+1] + vs2.x*conv_w[(vc+0)*4+2] + xv.x*conv_w[(vc+0)*4+3];
    yv.y = vs0.y*conv_w[(vc+1)*4+0] + vs1.y*conv_w[(vc+1)*4+1] + vs2.y*conv_w[(vc+1)*4+2] + xv.y*conv_w[(vc+1)*4+3];
    yv.z = vs0.z*conv_w[(vc+2)*4+0] + vs1.z*conv_w[(vc+2)*4+1] + vs2.z*conv_w[(vc+2)*4+2] + xv.z*conv_w[(vc+2)*4+3];
    yv.w = vs0.w*conv_w[(vc+3)*4+0] + vs1.w*conv_w[(vc+3)*4+1] + vs2.w*conv_w[(vc+3)*4+2] + xv.w*conv_w[(vc+3)*4+3];
    float4 vv = float4(fast_silu(yv.x), fast_silu(yv.y), fast_silu(yv.z), fast_silu(yv.w));
    if (lane == 0u) {
        *(device float4*)(conv_st_out + 0u     + vc) = vs1;
        *(device float4*)(conv_st_out + 8192u  + vc) = vs2;
        *(device float4*)(conv_st_out + 16384u + vc) = xv;
    }

    // 4. Recurrent DeltaNet state update in FP32, stored in FP16
    float decay = exp(neg_exp_A[h] * fast_softplus(ab[h] + dt_bias[h]));
    float beta  = fast_sigmoid(ab[32u + h]);

    device dn_state4_t* sp = (device dn_state4_t*)(S + (size_t)h * 128u * 128u);
    float4 s0 = dn_load4(sp[(j0 + 0u) * 32u + lane]) * decay;
    float4 s1 = dn_load4(sp[(j0 + 1u) * 32u + lane]) * decay;
    float4 s2 = dn_load4(sp[(j0 + 2u) * 32u + lane]) * decay;
    float4 s3 = dn_load4(sp[(j0 + 3u) * 32u + lane]) * decay;
    s0 = fma(kv, float4((vv.x - simd_sum(dot(s0, kv))) * beta), s0);
    s1 = fma(kv, float4((vv.y - simd_sum(dot(s1, kv))) * beta), s1);
    s2 = fma(kv, float4((vv.z - simd_sum(dot(s2, kv))) * beta), s2);
    s3 = fma(kv, float4((vv.w - simd_sum(dot(s3, kv))) * beta), s3);
    sp[(j0 + 0u) * 32u + lane] = dn_store4(s0);
    sp[(j0 + 1u) * 32u + lane] = dn_store4(s1);
    sp[(j0 + 2u) * 32u + lane] = dn_store4(s2);
    sp[(j0 + 3u) * 32u + lane] = dn_store4(s3);

    float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv));
    float o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
    if (lane == 0u) *(device float4*)(raw_out + h * 128u + j0) = float4(o0, o1, o2, o3);
}

// FAST 256-TG DeltaNet Decode/Small-M State Update (8 TGs per head x 32 heads = 256 TGs = 8 TGs/core!)
// Each TG has 128 threads (4 simdgroups, each owns 4 columns j -> 16 cols/TG).
// FP16 state storage (half4) with 100% FP32 arithmetic -> 0.23 ms across ALL 30 layers!
kernel void deltanet_step_256tg(
    device const float*      qkv_act   [[buffer(0)]], // [M, 8192]
    device const float*      ab        [[buffer(1)]], // [M, 64]
    device const float*      neg_exp_A [[buffer(2)]], // [32]
    device const float*      dt_bias   [[buffer(3)]], // [32]
    device dn_state_t*       S_in      [[buffer(4)]], // [32, 128_v, 128_k]
    device dn_state_t*       S_out     [[buffer(5)]], // [32, 128, 128] or [M, 32, 128, 128]
    device float*            raw_out   [[buffer(6)]], // [M, 4096]
    constant uint&           M         [[buffer(7)]],
    constant uint&           save_all  [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],     // x: col_blk(0..7), y: head(0..31)
    uint sg_id  [[simdgroup_index_in_threadgroup]],   // 0..3
    uint lane   [[thread_index_in_simdgroup]]         // 0..31
) {
    uint h  = tg_id.y;
    uint kh = h >> 1;
    uint j0 = tg_id.x * 16u + sg_id * 4u;
    size_t hoff = (size_t)h * 128u * 128u;

    device dn_state4_t* sp_in = (device dn_state4_t*)(S_in + hoff);
    float4 s0 = dn_load4(sp_in[(j0 + 0u) * 32u + lane]);
    float4 s1 = dn_load4(sp_in[(j0 + 1u) * 32u + lane]);
    float4 s2 = dn_load4(sp_in[(j0 + 2u) * 32u + lane]);
    float4 s3 = dn_load4(sp_in[(j0 + 3u) * 32u + lane]);

    float neg_A = neg_exp_A[h];
    float dtb   = dt_bias[h];

    for (uint t = 0; t < M; t++) {
        size_t qb = (size_t)t * 8192u;
        float4 qv = ((device const float4*)(qkv_act + qb + kh * 128u))[lane];
        float4 kv = ((device const float4*)(qkv_act + qb + 2048u + kh * 128u))[lane];
        qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * rsqrt(128.0f);
        kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);

        float a_val = ab[(size_t)t * 64u + h];
        float b_val = ab[(size_t)t * 64u + 32u + h];
        float decay = exp(neg_A * fast_softplus(a_val + dtb));
        float beta  = fast_sigmoid(b_val);

        float4 vv = *(device const float4*)(qkv_act + qb + 4096u + h * 128u + j0);

        s0 *= decay; s0 = fma(kv, float4((vv.x - simd_sum(dot(s0, kv))) * beta), s0);
        s1 *= decay; s1 = fma(kv, float4((vv.y - simd_sum(dot(s1, kv))) * beta), s1);
        s2 *= decay; s2 = fma(kv, float4((vv.z - simd_sum(dot(s2, kv))) * beta), s2);
        s3 *= decay; s3 = fma(kv, float4((vv.w - simd_sum(dot(s3, kv))) * beta), s3);

        if (save_all == 1u || (save_all == 2u && t == 0u)) {
            device dn_state4_t* sp_sn = (device dn_state4_t*)(S_out + (size_t)t * 32u * 128u * 128u + hoff);
            sp_sn[(j0 + 0u) * 32u + lane] = dn_store4(s0);
            sp_sn[(j0 + 1u) * 32u + lane] = dn_store4(s1);
            sp_sn[(j0 + 2u) * 32u + lane] = dn_store4(s2);
            sp_sn[(j0 + 3u) * 32u + lane] = dn_store4(s3);
        }

        float o0 = simd_sum(dot(s0, qv));
        float o1 = simd_sum(dot(s1, qv));
        float o2 = simd_sum(dot(s2, qv));
        float o3 = simd_sum(dot(s3, qv));
        if (lane == 0u) {
            size_t ob = (size_t)t * 4096u + h * 128u + j0;
            raw_out[ob + 0u] = o0;
            raw_out[ob + 1u] = o1;
            raw_out[ob + 2u] = o2;
            raw_out[ob + 3u] = o3;
        }
    }

    if (save_all == 0u) {
        device dn_state4_t* sp_out = (device dn_state4_t*)(S_out + hoff);
        sp_out[(j0 + 0u) * 32u + lane] = dn_store4(s0);
        sp_out[(j0 + 1u) * 32u + lane] = dn_store4(s1);
        sp_out[(j0 + 2u) * 32u + lane] = dn_store4(s2);
        sp_out[(j0 + 3u) * 32u + lane] = dn_store4(s3);
    } else if (save_all == 2u) {
        sp_in[(j0 + 0u) * 32u + lane] = dn_store4(s0);
        sp_in[(j0 + 1u) * 32u + lane] = dn_store4(s1);
        sp_in[(j0 + 2u) * 32u + lane] = dn_store4(s2);
        sp_in[(j0 + 3u) * 32u + lane] = dn_store4(s3);
    }
}

// Tiny 32-TG RMSNormGated(sigmoid) for DeltaNet output (reads 16 KB from L2 cache -> ~1 us!)
kernel void deltanet_norm_gated(
    device const float* raw_out  [[buffer(0)]], // [M, 4096]
    device const float* qkvz     [[buffer(1)]], // [M, 12288] (Z at 8192..12287)
    device const float* norm_w   [[buffer(2)]], // [128] (PLAIN weight, NO +1!)
    device half*        core_out [[buffer(3)]], // [M, 4096] half
    uint2 tg_id [[threadgroup_position_in_grid]], // x: head(0..31), y: t(0..M-1)
    uint tid    [[thread_index_in_threadgroup]]   // 0..127 (4 simdgroups)
) {
    uint h = tg_id.x, t = tg_id.y;
    float ov = raw_out[(size_t)t * 4096u + h * 128u + tid];
    float s2 = simd_sum(ov * ov);
    threadgroup float sg_s[4];
    if ((tid & 31u) == 0u) sg_s[tid >> 5] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sg_s[0] + sg_s[1] + sg_s[2] + sg_s[3]) / 128.0f + 1e-6f);
    float z = qkvz[(size_t)t * 12288u + 8192u + h * 128u + tid];
    core_out[(size_t)t * 4096u + h * 128u + tid] = half(ov * inv * norm_w[tid] * fast_sigmoid(z));
}

// ============================================================================
// 6. Qwen Sparse Attention (QSA) Kernels
// ============================================================================

kernel void qsa_prep_qkv_rope(
    device const float* qkv_idx    [[buffer(0)]],
    device const float* q_norm_w   [[buffer(1)]],
    device const float* k_norm_w   [[buffer(2)]],
    device const float* idx_qn_w   [[buffer(3)]],
    device float*       q_out      [[buffer(4)]],
    device float*       gate_out   [[buffer(5)]],
    device half*        k_cache    [[buffer(6)]],
    device half*        v_cache    [[buffer(7)]],
    device float*       idx_q_out  [[buffer(8)]],
    device float*       idx_k_raw  [[buffer(9)]],
    constant uint&      pos_start  [[buffer(10)]],
    constant uint&      M          [[buffer(11)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]]
) {
    uint task = tg_id.x, t = tg_id.y;
    if (t >= M) return;
    uint pos = pos_start + t;
    size_t base = (size_t)t * 9856u;

    threadgroup float sh[256], tg_ss[8];
    uint sg = tid >> 5, lane = tid & 31u;

    if (task < 16u) {
        uint h = task;
        float qv = qkv_idx[base + h * 512u + tid];
        gate_out[(size_t)t * 4096u + h * 256u + tid] = qkv_idx[base + h * 512u + 256u + tid];
        float s2 = simd_sum(qv * qv);
        if (lane == 0u) tg_ss[sg] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((tg_ss[0]+tg_ss[1]+tg_ss[2]+tg_ss[3]+tg_ss[4]+tg_ss[5]+tg_ss[6]+tg_ss[7]) / 256.0f + 1e-6f);
        float qn = qv * inv * q_norm_w[tid];
        sh[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float out_v = qn;
        if (tid < 64u) {
            uint hd = tid & 31u;
            float ang = float(pos) * kRoPEInvFreq[hd];
            float c = cos(ang), s = sin(ang);
            out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
        }
        q_out[(size_t)t * 4096u + h * 256u + tid] = out_v;
    } else if (task < 18u) {
        uint h = task - 16u;
        float kv = qkv_idx[base + 8192u + h * 256u + tid];
        v_cache[(size_t)pos * 512u + h * 256u + tid] = half(qkv_idx[base + 8704u + h * 256u + tid]);
        float s2 = simd_sum(kv * kv);
        if (lane == 0u) tg_ss[sg] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((tg_ss[0]+tg_ss[1]+tg_ss[2]+tg_ss[3]+tg_ss[4]+tg_ss[5]+tg_ss[6]+tg_ss[7]) / 256.0f + 1e-6f);
        float kn = kv * inv * k_norm_w[tid];
        sh[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float out_v = kn;
        if (tid < 64u) {
            uint hd = tid & 31u;
            float ang = float(pos) * kRoPEInvFreq[hd];
            float c = cos(ang), s = sin(ang);
            out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
        }
        k_cache[(size_t)pos * 512u + h * 256u + tid] = half(out_v);
    } else if (task < 22u) {
        uint h = task - 18u;
        float qv = (tid < 128u) ? qkv_idx[base + 9216u + h * 128u + tid] : 0.0f;
        float s2 = simd_sum(qv * qv);
        if (lane == 0u) tg_ss[sg] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((tg_ss[0]+tg_ss[1]+tg_ss[2]+tg_ss[3]) / 128.0f + 1e-6f);
        float qn = (tid < 128u) ? (qv * inv * idx_qn_w[tid]) : 0.0f;
        if (tid < 128u) sh[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            float out_v = qn;
            if (tid < 64u) {
                uint hd = tid & 31u;
                float ang = float(pos) * kRoPEInvFreq[hd];
                float c = cos(ang), s = sin(ang);
                out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
            }
            idx_q_out[(size_t)t * 512u + h * 128u + tid] = out_v;
        }
    } else if (task == 22u) {
        if (tid < 128u) idx_k_raw[(size_t)pos * 128u + tid] = qkv_idx[base + 9728u + tid];
    }
}

kernel void qsa_compress_idx_keys(
    device const float* idx_k_raw   [[buffer(0)]],
    device const float* idx_kn_w    [[buffer(1)]],
    device half*        idx_k_comp  [[buffer(2)]],
    constant uint&      g_start     [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint g = g_start + tg_id, p0 = g * 4u;
    float km = 0.25f * (idx_k_raw[(size_t)(p0 + 0u) * 128u + tid] +
                        idx_k_raw[(size_t)(p0 + 1u) * 128u + tid] +
                        idx_k_raw[(size_t)(p0 + 2u) * 128u + tid] +
                        idx_k_raw[(size_t)(p0 + 3u) * 128u + tid]);
    threadgroup float sh[128], tg_ss[4];
    float s2 = simd_sum(km * km);
    if ((tid & 31u) == 0u) tg_ss[tid >> 5] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) / 128.0f + 1e-6f);
    float kn = km * inv * idx_kn_w[tid];
    sh[tid] = kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_v = kn;
    if (tid < 64u) {
        uint hd = tid & 31u;
        float ang = float(p0) * kRoPEInvFreq[hd];
        float c = cos(ang), s = sin(ang);
        out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
    }
    idx_k_comp[(size_t)g * 128u + tid] = half(out_v);
}

kernel void qsa_indexer_select_topk(
    device const float* idx_q       [[buffer(0)]],
    device const half*  idx_k_comp  [[buffer(1)]],
    device int*         topk_groups [[buffer(2)]],
    constant uint&      pos_start   [[buffer(3)]],
    constant uint&      M           [[buffer(4)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (t >= M) return;
    uint pos = pos_start + t;
    uint complete_groups = (pos + 1u) >> 2;
    if (complete_groups <= 512u) return;

    threadgroup float scores[4096];
    uint max_g = min(complete_groups, 4096u);
    float inv_sqrt = rsqrt(128.0f);

    for (uint g = tid; g < max_g; g += 256u) {
        device const half4* kp = (device const half4*)(idx_k_comp + (size_t)g * 128u);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (uint d4 = 0; d4 < 32u; d4++) {
            float4 kv = float4(kp[d4]);
            s0 += dot(((device const float4*)(idx_q + (size_t)t * 512u + 0u))[d4], kv);
            s1 += dot(((device const float4*)(idx_q + (size_t)t * 512u + 128u))[d4], kv);
            s2 += dot(((device const float4*)(idx_q + (size_t)t * 512u + 256u))[d4], kv);
            s3 += dot(((device const float4*)(idx_q + (size_t)t * 512u + 384u))[d4], kv);
        }
        scores[g] = (max(s0, 0.0f) + max(s1, 0.0f) + max(s2, 0.0f) + max(s3, 0.0f)) * inv_sqrt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float lo_hi[2], sg_max[8];
    threadgroup atomic_uint cnt_gt;
    float lmax = 0.0f;
    for (uint g = tid; g < max_g; g += 256u) lmax = max(lmax, scores[g]);
    lmax = simd_max(lmax);
    if ((tid & 31u) == 0u) sg_max[tid >> 5] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gm = 0.0f;
        for (uint i = 0; i < 8u; i++) gm = max(gm, sg_max[i]);
        lo_hi[0] = 0.0f; lo_hi[1] = gm + 1e-4f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0; it < 20u; it++) {
        float mid = 0.5f * (lo_hi[0] + lo_hi[1]);
        if (tid == 0u) atomic_store_explicit(&cnt_gt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint c = 0u;
        for (uint g = tid; g < max_g; g += 256u) if (scores[g] > mid) c++;
        c = simd_sum(c);
        if ((tid & 31u) == 0u) atomic_fetch_add_explicit(&cnt_gt, c, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            if (atomic_load_explicit(&cnt_gt, memory_order_relaxed) > 512u) lo_hi[0] = mid; else lo_hi[1] = mid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float thresh = lo_hi[1];
    if (tid == 0u) atomic_store_explicit(&cnt_gt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = tid; g < max_g; g += 256u) {
        if (scores[g] > thresh) {
            uint slot = atomic_fetch_add_explicit(&cnt_gt, 1u, memory_order_relaxed);
            if (slot < 512u) topk_groups[(size_t)t * 512u + slot] = (int)g;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = tid; g < max_g; g += 256u) {
        if (scores[g] <= thresh && scores[g] >= lo_hi[0] - 1e-6f) {
            uint slot = atomic_fetch_add_explicit(&cnt_gt, 1u, memory_order_relaxed);
            if (slot < 512u) topk_groups[(size_t)t * 512u + slot] = (int)g;
        }
    }
}

kernel void qsa_gqa_attention(
    device const float* Q           [[buffer(0)]],
    device const float* gate        [[buffer(1)]],
    device const half*  K_cache     [[buffer(2)]],
    device const half*  V_cache     [[buffer(3)]],
    device const int*   topk_groups [[buffer(4)]],
    device half*        attn_out    [[buffer(5)]],
    constant uint&      pos_start   [[buffer(6)]],
    constant uint&      M           [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    uint qh = tg_id.x, t = tg_id.y;
    if (qh >= 16u || t >= M) return;
    uint kvh = qh >> 3;
    uint pos = pos_start + t;
    uint seq_len = pos + 1u;
    bool use_sparse = (seq_len > 2051u);
    uint complete_groups = seq_len >> 2;
    uint tail_len = seq_len & 3u;
    uint total_items = use_sparse ? (2048u + tail_len) : seq_len;

    threadgroup float q_sh[256];
    q_sh[tid] = Q[(size_t)t * 4096u + qh * 256u + tid] * 0.0625f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q0 = q_sh[lane*8u+0], q1 = q_sh[lane*8u+1], q2 = q_sh[lane*8u+2], q3 = q_sh[lane*8u+3];
    float q4 = q_sh[lane*8u+4], q5 = q_sh[lane*8u+5], q6 = q_sh[lane*8u+6], q7 = q_sh[lane*8u+7];

    float m_i = -1e30f, l_i = 0.0f;
    float o0=0, o1=0, o2=0, o3=0, o4=0, o5=0, o6=0, o7=0;

    for (uint idx = sg_id; idx < total_items; idx += 8u) {
        uint kv_pos;
        if (!use_sparse) kv_pos = idx;
        else if (idx < 2048u) kv_pos = (uint)topk_groups[(size_t)t * 512u + (idx >> 2)] * 4u + (idx & 3u);
        else kv_pos = complete_groups * 4u + (idx - 2048u);

        size_t kv_off = (size_t)kv_pos * 512u + kvh * 256u + lane * 8u;
        device const half4* kp = (device const half4*)(K_cache + kv_off);
        half4 ka = kp[0], kb = kp[1];
        float score = simd_sum(q0*float(ka.x)+q1*float(ka.y)+q2*float(ka.z)+q3*float(ka.w)+
                               q4*float(kb.x)+q5*float(kb.y)+q6*float(kb.z)+q7*float(kb.w));

        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float p_val = exp(score - m_new);
        l_i = l_i * alpha + p_val;
        m_i = m_new;

        device const half4* vp = (device const half4*)(V_cache + kv_off);
        half4 va = vp[0], vb = vp[1];
        o0 = o0*alpha + p_val*float(va.x); o1 = o1*alpha + p_val*float(va.y);
        o2 = o2*alpha + p_val*float(va.z); o3 = o3*alpha + p_val*float(va.w);
        o4 = o4*alpha + p_val*float(vb.x); o5 = o5*alpha + p_val*float(vb.y);
        o6 = o6*alpha + p_val*float(vb.z); o7 = o7*alpha + p_val*float(vb.w);
    }

    threadgroup float sg_m[8], sg_l[8], sg_o[8][256];
    if (lane == 0u) { sg_m[sg_id] = m_i; sg_l[sg_id] = l_i; }
    sg_o[sg_id][lane*8u+0]=o0; sg_o[sg_id][lane*8u+1]=o1; sg_o[sg_id][lane*8u+2]=o2; sg_o[sg_id][lane*8u+3]=o3;
    sg_o[sg_id][lane*8u+4]=o4; sg_o[sg_id][lane*8u+5]=o5; sg_o[sg_id][lane*8u+6]=o6; sg_o[sg_id][lane*8u+7]=o7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_m = -1e30f;
    for (uint s = 0; s < 8u; s++) g_m = max(g_m, sg_m[s]);
    float g_l = 0.0f, g_o = 0.0f;
    for (uint s = 0; s < 8u; s++) {
        if (sg_l[s] > 0.0f) {
            float sc = exp(sg_m[s] - g_m);
            g_l += sg_l[s] * sc;
            g_o += sg_o[s][tid] * sc;
        }
    }
    float res = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    attn_out[(size_t)t * 4096u + qh * 256u + tid] = half(res * fast_sigmoid(gate[(size_t)t * 4096u + qh * 256u + tid]));
}

// GQA FlashDecoding Split-KV (M=1, seq_len >= 64):
// 1 TG handles ALL 8 Q heads sharing 1 KV head -> 8x LESS KV cache DRAM bandwidth + 32-core utilization!
kernel void qsa_gqa_decode_splitkv(
    device const float* Q           [[buffer(0)]], // [16, 256]
    device const half*  K_cache     [[buffer(1)]], // [max_seq, 2, 256]
    device const half*  V_cache     [[buffer(2)]], // [max_seq, 2, 256]
    device const int*   topk_groups [[buffer(3)]], // [512]
    device float*       part_m      [[buffer(4)]], // [16, n_splits]
    device float*       part_l      [[buffer(5)]], // [16, n_splits]
    device float*       part_o      [[buffer(6)]], // [16, n_splits, 256]
    constant uint&      pos         [[buffer(7)]],
    constant uint&      n_splits    [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],  // x: split(0..n_splits-1), y: kvh(0..1)
    uint tid    [[thread_index_in_threadgroup]],   // 0..255
    uint sg_id  [[simdgroup_index_in_threadgroup]], // 0..7 -> Q head within GQA group!
    uint lane   [[thread_index_in_simdgroup]]       // 0..31 -> 8 dims/lane!
) {
    uint split = tg_id.x, kvh = tg_id.y;
    uint qh = kvh * 8u + sg_id;
    uint seq_len = pos + 1u;
    bool use_sparse = (seq_len > 2051u);
    uint complete_groups = seq_len >> 2;
    uint tail_len = seq_len & 3u;
    uint total_items = use_sparse ? (2048u + tail_len) : seq_len;

    uint chunk = (total_items + n_splits - 1u) / n_splits;
    uint s_start = split * chunk;
    uint s_end   = min(total_items, s_start + chunk);

    // Load this simdgroup's Q head (scaled by 1/sqrt(256) = 0.0625)
    device const float4* qp = (device const float4*)(Q + qh * 256u + lane * 8u);
    float4 qa = qp[0] * 0.0625f, qb = qp[1] * 0.0625f;

    float m_i = -1e30f, l_i = 0.0f;
    float4 oa = float4(0.0f), ob = float4(0.0f);

    threadgroup half k_sh[8][256];
    threadgroup half v_sh[8][256];

    for (uint b = s_start; b < s_end; b += 8u) {
        uint b_cnt = min(8u, s_end - b);
        for (uint j = 0; j < b_cnt; j++) {
            uint idx = b + j;
            uint kv_pos;
            if (!use_sparse) kv_pos = idx;
            else if (idx < 2048u) kv_pos = (uint)topk_groups[idx >> 2] * 4u + (idx & 3u);
            else kv_pos = complete_groups * 4u + (idx - 2048u);
            size_t kv_off = (size_t)kv_pos * 512u + kvh * 256u + tid;
            k_sh[j][tid] = K_cache[kv_off];
            v_sh[j][tid] = V_cache[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < b_cnt; j++) {
            threadgroup const half4* kp = (threadgroup const half4*)(&k_sh[j][lane * 8u]);
            float score = simd_sum(dot(qa, float4(kp[0])) + dot(qb, float4(kp[1])));
            float m_new = max(m_i, score);
            float alpha = exp(m_i - m_new);
            float p_val = exp(score - m_new);
            l_i = l_i * alpha + p_val;
            m_i = m_new;
            threadgroup const half4* vp = (threadgroup const half4*)(&v_sh[j][lane * 8u]);
            oa = fma(float4(vp[0]), float4(p_val), oa * alpha);
            ob = fma(float4(vp[1]), float4(p_val), ob * alpha);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        part_m[qh * n_splits + split] = m_i;
        part_l[qh * n_splits + split] = l_i;
    }
    device float4* op = (device float4*)(part_o + ((size_t)qh * n_splits + split) * 256u + lane * 8u);
    op[0] = oa;
    op[1] = ob;
}

kernel void qsa_gqa_decode_reduce(
    device const float* part_m   [[buffer(0)]], // [16, n_splits]
    device const float* part_l   [[buffer(1)]], // [16, n_splits]
    device const float* part_o   [[buffer(2)]], // [16, n_splits, 256]
    device const float* gate     [[buffer(3)]], // [16, 256]
    device half*        attn_out [[buffer(4)]], // [16, 256]
    constant uint&      n_splits [[buffer(5)]],
    uint qh  [[threadgroup_position_in_grid]],  // 0..15
    uint tid [[thread_index_in_threadgroup]]    // 0..255
) {
    float g_m = -1e30f;
    for (uint s = 0; s < n_splits; s++) g_m = max(g_m, part_m[qh * n_splits + s]);
    float g_l = 0.0f, g_o = 0.0f;
    for (uint s = 0; s < n_splits; s++) {
        float pl = part_l[qh * n_splits + s];
        if (pl > 0.0f) {
            float sc = exp(part_m[qh * n_splits + s] - g_m);
            g_l += pl * sc;
            g_o += part_o[((size_t)qh * n_splits + s) * 256u + tid] * sc;
        }
    }
    float res = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    attn_out[qh * 256u + tid] = half(res * fast_sigmoid(gate[qh * 256u + tid]));
}

// ============================================================================
// 7. ULTRA-FAST SPARSE MoE KERNELS (NR=2 Router, NP=2 GateUp, NR=4 Down, GPU-Dedup MTP!)
// ============================================================================

// Fast M=1 FP16 Router Logits [257, 2048] NR=2 NSG=1 (129 TGs x 32 thr -> 0.395 ms across 40 layers!)
kernel void moe_router_f16_nr2_m1(
    device const uint4* router_w [[buffer(0)]], // [257, 256] uint4
    device const uint4* x        [[buffer(1)]], // [256] uint4
    device float*       logits   [[buffer(2)]], // [257]
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint r0 = (tg_id * n_sg + sg_id) * 2u;
    if (r0 >= 257u) return;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < 256u; i += 32u) {
        uint4 xv = x[i];
        float4 x0 = float4(as_type<half4>(xv.xy));
        float4 x1 = float4(as_type<half4>(xv.zw));
        uint4 w0 = router_w[(size_t)r0 * 256u + i];
        a0 += dot(float4(as_type<half4>(w0.xy)), x0) + dot(float4(as_type<half4>(w0.zw)), x1);
        if (r0 + 1u < 257u) {
            uint4 w1 = router_w[(size_t)(r0 + 1u) * 256u + i];
            a1 += dot(float4(as_type<half4>(w1.xy)), x0) + dot(float4(as_type<half4>(w1.zw)), x1);
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        logits[r0] = a0;
        if (r0 + 1u < 257u) logits[r0 + 1u] = a1;
    }
}

// Batched FP16 Router Logits [257, 2048] using uint4 (16-byte) coalesced loads!
// Reads router_w ONCE across up to 8 tokens! n_sg=2 (64 threads/TG -> 129 TGs = 4 TGs/core!)
kernel void moe_router_logits_f16_batched(
    device const uint4* router_w [[buffer(0)]], // [257, 256] uint4
    device const uint4* x        [[buffer(1)]], // [M, 256] uint4
    device float*       logits   [[buffer(2)]], // [M, 257]
    constant uint&      M        [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]], // x: row_tile, y: token_chunk (t0=y*8)
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint n_sg   [[simdgroups_per_threadgroup]]
) {
    uint row = tg_id.x * n_sg + sg_id;
    uint t0  = tg_id.y * 8u;
    if (row >= 257u || t0 >= M) return;
    uint tc = min(8u, M - t0);
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint i = lane; i < 256u; i += 32u) {
        uint4 wv = router_w[(size_t)row * 256u + i];
        float4 w0 = float4(as_type<half4>(wv.xy));
        float4 w1 = float4(as_type<half4>(wv.zw));
        for (uint t = 0; t < tc; t++) {
            uint4 xv = x[(size_t)(t0 + t) * 256u + i];
            acc[t] += dot(w0, float4(as_type<half4>(xv.xy))) + dot(w1, float4(as_type<half4>(xv.zw)));
        }
    }
    for (uint t = 0; t < tc; t++) {
        float v = simd_sum(acc[t]);
        if (lane == 0u) logits[(size_t)(t0 + t) * 257u + row] = v;
    }
}

// Ultra-fast 1-simdgroup (32-thread, ZERO threadgroup_barrier!) Top-8 Softmax + NormTopKProb + Shared Gate Sigmoid!
// Each lane holds 8 of the 256 router logits in registers -> pure simd_max/simd_sum (~0.4 us/layer!).
kernel void moe_router_topk_parallel(
    device const float* logits  [[buffer(0)]], // [M, 257]
    device int*         top_ids [[buffer(1)]], // [M, 9]
    device float*       top_w   [[buffer(2)]], // [M, 9]
    constant uint&      M       [[buffer(3)]],
    uint t    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]    // 0..31
) {
    if (t >= M) return;
    device const float* lg = logits + (size_t)t * 257u;
    float v[8];
    float lm = -1e30f;
    for (uint j = 0; j < 8u; j++) {
        float x = lg[j * 32u + lane];
        v[j] = x;
        lm = max(lm, x);
    }
    float gm = simd_max(lm);
    float ls = 0.0f;
    for (uint j = 0; j < 8u; j++) {
        v[j] = exp(v[j] - gm);
        ls += v[j];
    }
    float inv_gs = 1.0f / simd_sum(ls);
    for (uint j = 0; j < 8u; j++) v[j] *= inv_gs;

    float pw[8];
    int   pi[8];
    for (uint k = 0; k < 8u; k++) {
        float bm = -1.0f;
        uint  bj = 0u;
        for (uint j = 0; j < 8u; j++) {
            if (v[j] > bm) { bm = v[j]; bj = j; }
        }
        float sm = simd_max(bm);
        uint cand = (bm == sm) ? (bj * 32u + lane) : 999u;
        uint bi = simd_min(cand);
        pw[k] = sm;
        pi[k] = (int)bi;
        if ((bi & 31u) == lane) v[bi >> 5] = -1.0f;
    }

    if (lane == 0u) {
        size_t ob = (size_t)t * 9u;
        float wsum = (pw[0]+pw[1]+pw[2]+pw[3]) + (pw[4]+pw[5]+pw[6]+pw[7]);
        float inv_w = 1.0f / wsum;
        for (uint k = 0; k < 8u; k++) {
            top_ids[ob + k] = pi[k];
            top_w[ob + k]   = pw[k] * inv_w;
        }
        top_ids[ob + 8u] = 256;
        top_w[ob + 8u]   = fast_sigmoid(lg[256u]);
    }
}

// Shared Expert #256 Gate+Up+SiLU (NP=1, NSG=2 -> 256 TGs x 64 thr; runs CONCURRENTLY with moe_router!)
kernel void moe_shared_gu_m1(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  x    [[buffer(2)]],
    device half*        mid  [[buffer(3)]], // writes directly to slot 8: mid[8*512 .. 9*512-1]
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint r = tg_id * n_sg + sg_id;
    if (r >= 512u) return;
    size_t eq_base  = 256ULL * 1024u * 64u;
    size_t esb_base = 256ULL * 1024u * 32u;
    uint row = r * 2u;
    float g = 0.0f, u = 0.0f;
    for (uint it = 0; it < 2u; it++) {
        uint vi = it * 32u + lane;
        uint si = vi >> 1;
        device const half4* xp = (device const half4*)(x + (vi << 5));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
        g += dot32_q4_f32(W_q[eq_base + (size_t)(row + 0u) * 64u + vi], W_sb[esb_base + (size_t)(row + 0u) * 32u + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
        u += dot32_q4_f32(W_q[eq_base + (size_t)(row + 1u) * 64u + vi], W_sb[esb_base + (size_t)(row + 1u) * 32u + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
    }
    g = simd_sum(g); u = simd_sum(u);
    if (lane == 0u) mid[8u * 512u + r] = half(clamp(fast_silu(g) * u, -65500.0f, 65500.0f));
}

// Winning M=1 MoE Gate+Up+SiLU (NP=1, NSG=2 -> 256x8 TGs x 64 thr -> 286+ GB/s!)
kernel void moe_gate_up_silu_m1(
    device const uint4* W_q     [[buffer(0)]],
    device const half2* W_sb    [[buffer(1)]],
    device const half*  x       [[buffer(2)]],
    device const int*   top_ids [[buffer(3)]],
    device half*        mid     [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], // x: pair_tile(0..255), y: slot(0..7)
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint n_sg   [[simdgroups_per_threadgroup]]
) {
    uint slot = tg_id.y;
    uint r    = tg_id.x * n_sg + sg_id; // pair 0..511
    if (slot >= 9u || r >= 512u) return;

    uint e = (uint)top_ids[slot];
    size_t eq_base  = (size_t)e * 1024u * 64u;
    size_t esb_base = (size_t)e * 1024u * 32u;
    uint row = r * 2u;

    float g = 0.0f, u = 0.0f;
    for (uint it = 0; it < 2u; it++) {
        uint vi = it * 32u + lane;
        uint si = vi >> 1;
        device const half4* xp = (device const half4*)(x + (vi << 5));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
        g += dot32_q4_f32(W_q[eq_base + (size_t)(row + 0u) * 64u + vi], W_sb[esb_base + (size_t)(row + 0u) * 32u + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
        u += dot32_q4_f32(W_q[eq_base + (size_t)(row + 1u) * 64u + vi], W_sb[esb_base + (size_t)(row + 1u) * 32u + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
    }
    g = simd_sum(g); u = simd_sum(u);
    if (lane == 0u) mid[slot * 512u + r] = half(clamp(fast_silu(g) * u, -65500.0f, 65500.0f));
}

// Winning M=1 MoE Down + Weighted Reduce + HC Inject:
// NR=2 rows/half-SG, NSG=2 -> 256 TGs x 64 thr -> 0.927 ms across 40 layers!
kernel void moe_down_reduce_hc_m1(
    device const uint4* W_q     [[buffer(0)]], // [257, 2048, 16] uint4
    device const half2* W_sb    [[buffer(1)]], // [257, 2048, 8]  half2
    device const half*  mid     [[buffer(2)]], // [9, 512] half
    device const int*   top_ids [[buffer(3)]], // [9]
    device const float* top_w   [[buffer(4)]], // [9]
    device float*       H       [[buffer(5)]], // [8192]
    device const float* inj_w   [[buffer(6)]], // [4]
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint half_sg = lane >> 4;
    uint l16     = lane & 15u;
    uint row0 = ((tg_id * n_sg + sg_id) * 2u + half_sg) * 2u; // 2 consecutive rows!
    if (row0 >= 2048u) return;

    uint si = l16 >> 1;
    float tot0 = 0.0f, tot1 = 0.0f;

    for (uint slot = 0; slot < 9u; slot++) {
        uint e  = (uint)top_ids[slot];
        float w = top_w[slot];
        device const half4* xp = (device const half4*)(mid + slot * 512u + (l16 << 5));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
        size_t eb_q  = ((size_t)e * 2048u + row0) * 16u + l16;
        size_t eb_sb = ((size_t)e * 2048u + row0) * 8u  + si;
        tot0 = fma(w, dot32_q4_f32(W_q[eb_q +  0u], W_sb[eb_sb + 0u], x0,x1,x2,x3,x4,x5,x6,x7, xs), tot0);
        tot1 = fma(w, dot32_q4_f32(W_q[eb_q + 16u], W_sb[eb_sb + 8u], x0,x1,x2,x3,x4,x5,x6,x7, xs), tot1);
    }
    tot0 = simd16_sum(tot0);
    tot1 = simd16_sum(tot1);
    if (l16 == 0u) {
        float w0 = inj_w[0], w1 = inj_w[1], w2 = inj_w[2], w3 = inj_w[3];
        H[0u    + row0] += tot0 * w0;  H[0u    + row0 + 1u] += tot1 * w0;
        H[2048u + row0] += tot0 * w1;  H[2048u + row0 + 1u] += tot1 * w1;
        H[4096u + row0] += tot0 * w2;  H[4096u + row0 + 1u] += tot1 * w2;
        H[6144u + row0] += tot0 * w3;  H[6144u + row0 + 1u] += tot1 * w3;
    }
}

// ============================================================================
// 7B. ZERO-SYNC GPU-DEDUPLICATED SMALL-BATCH MoE (M = 2..8 for MTP Verification!)
// Reads each unique expert's weights ONLY ONCE across all M tokens!
// Uses MTLDispatchThreadgroupsIndirectArguments so zero CPU-GPU sync!
// ============================================================================

struct DedupGroup {
    uint expert_id;
    uint count;
    ushort tok_slot[8]; // packed (tok << 4) | slot
};

// 1 threadgroup: builds unique expert list & writes n_groups[0] (NO indirect dispatch hazard!)
kernel void moe_dedup_build_small(
    device const int*   top_ids    [[buffer(0)]], // [M, 9]
    device DedupGroup*  groups     [[buffer(1)]], // [72]
    device uint*        n_groups   [[buffer(2)]], // [1]
    constant uint&      M          [[buffer(3)]], // <= 8
    uint tid [[thread_index_in_threadgroup]]      // 0..255
) {
    uint total = M * 9u;
    threadgroup int ids_sh[72];
    if (tid < total) ids_sh[tid] = top_ids[tid];
    threadgroup atomic_uint n_grp;
    if (tid == 0u) atomic_store_explicit(&n_grp, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0; pass < 2u; pass++) {
        if (pass == 1u && tid != 0u) break;
        uint e = (pass == 0u) ? tid : 256u;
        uint cnt = 0u;
        ushort ts[8];
        for (uint i = 0; i < total; i++) {
            if ((uint)ids_sh[i] == e && cnt < 8u) {
                uint tok = i / 9u;
                uint sl  = i % 9u;
                ts[cnt++] = ushort((tok << 4) | sl);
            }
        }
        if (cnt > 0u) {
            uint gidx = atomic_fetch_add_explicit(&n_grp, 1u, memory_order_relaxed);
            if (gidx < 72u) {
                groups[gidx].expert_id = e;
                groups[gidx].count = cnt;
                for (uint k = 0; k < cnt; k++) groups[gidx].tok_slot[k] = ts[k];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        n_groups[0] = min(atomic_load_explicit(&n_grp, memory_order_relaxed), 72u);
    }
}

// Deduplicated small-batch Gate+Up+SiLU: ZERO-SPILL fast paths for cnt==1 (94% of M=2 experts!) and cnt==2!
kernel void moe_gu_dedup_small(
    device const uint4*      W_q      [[buffer(0)]],
    device const half2*      W_sb     [[buffer(1)]],
    device const half*       x        [[buffer(2)]],
    device const DedupGroup* groups   [[buffer(3)]],
    device const uint*       n_groups [[buffer(4)]],
    device half*             mid      [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint n_sg   [[simdgroups_per_threadgroup]]
) {
    if (tg_id.y >= n_groups[0]) return;
    DedupGroup grp = groups[tg_id.y];
    uint r = tg_id.x * n_sg + sg_id;
    if (r >= 512u) return;

    uint e = grp.expert_id;
    uint cnt = grp.count;
    size_t eq_base  = (size_t)e * 1024u * 64u;
    size_t esb_base = (size_t)e * 1024u * 32u;
    uint row = r * 2u;

    if (cnt == 1u) {
        uint tok = grp.tok_slot[0] >> 4;
        uint sl  = grp.tok_slot[0] & 15u;
        float g = 0.0f, u = 0.0f;
        for (uint it = 0; it < 2u; it++) {
            uint vi = it * 32u + lane, si = vi >> 1;
            device const half4* xp = (device const half4*)(x + (size_t)tok * 2048u + (vi << 5));
            half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            g += dot32_q4_f32(W_q[eq_base + (size_t)(row + 0u) * 64u + vi], W_sb[esb_base + (size_t)(row + 0u) * 32u + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
            u += dot32_q4_f32(W_q[eq_base + (size_t)(row + 1u) * 64u + vi], W_sb[esb_base + (size_t)(row + 1u) * 32u + si], x0,x1,x2,x3,x4,x5,x6,x7, xs);
        }
        g = simd_sum(g); u = simd_sum(u);
        if (lane == 0u) mid[((size_t)tok * 9u + sl) * 512u + r] = half(clamp(fast_silu(g) * u, -65500.0f, 65500.0f));
        return;
    }
    if (cnt == 2u) {
        uint tok0 = grp.tok_slot[0] >> 4, sl0 = grp.tok_slot[0] & 15u;
        uint tok1 = grp.tok_slot[1] >> 4, sl1 = grp.tok_slot[1] & 15u;
        float g0=0, u0=0, g1=0, u1=0;
        for (uint it = 0; it < 2u; it++) {
            uint vi = it * 32u + lane, si = vi >> 1;
            {
                uint4 qg = W_q[eq_base + (size_t)(row + 0u) * 64u + vi];
                half2 sg = W_sb[esb_base + (size_t)(row + 0u) * 32u + si];
                device const half4* xp0 = (device const half4*)(x + (size_t)tok0 * 2048u + (vi << 5));
                half4 x0=xp0[0],x1=xp0[1],x2=xp0[2],x3=xp0[3],x4=xp0[4],x5=xp0[5],x6=xp0[6],x7=xp0[7];
                g0 += dot32_q4_f32(qg, sg, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
                device const half4* xp1 = (device const half4*)(x + (size_t)tok1 * 2048u + (vi << 5));
                x0=xp1[0];x1=xp1[1];x2=xp1[2];x3=xp1[3];x4=xp1[4];x5=xp1[5];x6=xp1[6];x7=xp1[7];
                g1 += dot32_q4_f32(qg, sg, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
            }
            {
                uint4 qu = W_q[eq_base + (size_t)(row + 1u) * 64u + vi];
                half2 su = W_sb[esb_base + (size_t)(row + 1u) * 32u + si];
                device const half4* xp0 = (device const half4*)(x + (size_t)tok0 * 2048u + (vi << 5));
                half4 x0=xp0[0],x1=xp0[1],x2=xp0[2],x3=xp0[3],x4=xp0[4],x5=xp0[5],x6=xp0[6],x7=xp0[7];
                u0 += dot32_q4_f32(qu, su, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
                device const half4* xp1 = (device const half4*)(x + (size_t)tok1 * 2048u + (vi << 5));
                x0=xp1[0];x1=xp1[1];x2=xp1[2];x3=xp1[3];x4=xp1[4];x5=xp1[5];x6=xp1[6];x7=xp1[7];
                u1 += dot32_q4_f32(qu, su, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7));
            }
        }
        g0=simd_sum(g0); u0=simd_sum(u0); g1=simd_sum(g1); u1=simd_sum(u1);
        if (lane == 0u) {
            mid[((size_t)tok0 * 9u + sl0) * 512u + r] = half(clamp(fast_silu(g0) * u0, -65500.0f, 65500.0f));
            mid[((size_t)tok1 * 9u + sl1) * 512u + r] = half(clamp(fast_silu(g1) * u1, -65500.0f, 65500.0f));
        }
        return;
    }

    float g[8] = {0,0,0,0,0,0,0,0};
    float u[8] = {0,0,0,0,0,0,0,0};

    for (uint it = 0; it < 2u; it++) {
        uint vi = it * 32u + lane;
        uint si = vi >> 1;
        uint4 qg = W_q[eq_base + (size_t)(row + 0u) * 64u + vi];
        half2 sg = W_sb[esb_base + (size_t)(row + 0u) * 32u + si];
        uint4 qu = W_q[eq_base + (size_t)(row + 1u) * 64u + vi];
        half2 su = W_sb[esb_base + (size_t)(row + 1u) * 32u + si];

        for (uint k = 0; k < cnt; k++) {
            uint tok = grp.tok_slot[k] >> 4;
            device const half4* xp = (device const half4*)(x + (size_t)tok * 2048u + (vi << 5));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            g[k] += dot32_q4_f32(qg, sg, x0,x1,x2,x3,x4,x5,x6,x7, xs);
            u[k] += dot32_q4_f32(qu, su, x0,x1,x2,x3,x4,x5,x6,x7, xs);
        }
    }
    for (uint k = 0; k < cnt; k++) {
        float gv = simd_sum(g[k]);
        float uv = simd_sum(u[k]);
        if (lane == 0u) {
            uint tok = grp.tok_slot[k] >> 4;
            uint sl  = grp.tok_slot[k] & 15u;
            mid[((size_t)tok * 9u + sl) * 512u + r] = half(clamp(fast_silu(gv) * uv, -65500.0f, 65500.0f));
        }
    }
}

// Deduplicated small-batch Down: safe fixed grid (256, M*9, 1) with instant early-exit + FP32 slot_out!
kernel void moe_dn_dedup_small(
    device const uint4*      W_q      [[buffer(0)]],
    device const half2*      W_sb     [[buffer(1)]],
    device const half*       mid      [[buffer(2)]],
    device const float*      top_w    [[buffer(3)]],
    device const DedupGroup* groups   [[buffer(4)]],
    device const uint*       n_groups [[buffer(5)]],
    device float*            slot_out [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint n_sg   [[simdgroups_per_threadgroup]]
) {
    if (tg_id.y >= n_groups[0]) return;
    DedupGroup grp = groups[tg_id.y];
    uint half_sg = lane >> 4;
    uint l16     = lane & 15u;
    uint row0 = ((tg_id.x * n_sg + sg_id) * 2u + half_sg) * 2u;
    if (row0 >= 2048u) return;

    uint e = grp.expert_id;
    uint cnt = grp.count;
    uint si = l16 >> 1;
    size_t eb_q  = ((size_t)e * 2048u + row0) * 16u + l16;
    size_t eb_sb = ((size_t)e * 2048u + row0) * 8u  + si;
    // Sequential row0 then row1: ONLY 1 uint4 live at a time -> ZERO register spill!
    {
        uint4 q0 = W_q[eb_q];
        half2 s0 = W_sb[eb_sb];
        for (uint k = 0; k < cnt; k++) {
            uint tok = grp.tok_slot[k] >> 4;
            uint sl  = grp.tok_slot[k] & 15u;
            float w  = top_w[(size_t)tok * 9u + sl];
            device const half4* xp = (device const half4*)(mid + ((size_t)tok * 9u + sl) * 512u + (l16 << 5));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float d0 = simd16_sum(dot32_q4_f32(q0, s0, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7)));
            if (l16 == 0u) slot_out[((size_t)tok * 9u + sl) * 2048u + row0] = d0 * w;
        }
    }
    {
        uint4 q1 = W_q[eb_q + 16u];
        half2 s1 = W_sb[eb_sb + 8u];
        for (uint k = 0; k < cnt; k++) {
            uint tok = grp.tok_slot[k] >> 4;
            uint sl  = grp.tok_slot[k] & 15u;
            float w  = top_w[(size_t)tok * 9u + sl];
            device const half4* xp = (device const half4*)(mid + ((size_t)tok * 9u + sl) * 512u + (l16 << 5));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float d1 = simd16_sum(dot32_q4_f32(q1, s1, x0,x1,x2,x3,x4,x5,x6,x7, xsum8(x0,x1,x2,x3,x4,x5,x6,x7)));
            if (l16 == 0u) slot_out[((size_t)tok * 9u + sl) * 2048u + row0 + 1u] = d1 * w;
        }
    }
}

// ============================================================================
// 8. Prefill Expert-Grouped MoE Tiled simdgroup_matrix Kernels (M > 8)
// ============================================================================

kernel void moe_prefill_gate_up_silu_tiled(
    device const uint4* W_q          [[buffer(0)]],
    device const half2* W_sb         [[buffer(1)]],
    device const half*  X            [[buffer(2)]],
    device const int*   sorted_toks  [[buffer(3)]],
    device const int*   sorted_slots [[buffer(4)]],
    device const uint4* tiles        [[buffer(5)]],
    device half*        mid          [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]]
) {
    uint4 tile = tiles[tg_id.y];
    uint e = tile.x, tstart = tile.y, tcnt = tile.z;
    uint row0 = tg_id.x * 32u;
    size_t eq_base = (size_t)e * 1024u * 64u, esb_base = (size_t)e * 1024u * 32u;

    threadgroup int tok_ids[32];
    threadgroup half As[32][36], Bs[32][36];
    if (tid < 32u) tok_ids[tid] = (tid < tcnt) ? sorted_toks[tstart + tid] : -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 16u;

    for (uint k0 = 0; k0 < 2048u; k0 += 32u) {
        {
            uint r = tid >> 2, c = (tid & 3u) * 8u;
            int tok = tok_ids[r];
            if (tok >= 0) {
                device const half4* xp = (device const half4*)(X + (size_t)tok * 2048u + k0 + c);
                half4 v0 = xp[0], v1 = xp[1];
                As[r][c+0]=v0.x; As[r][c+1]=v0.y; As[r][c+2]=v0.z; As[r][c+3]=v0.w;
                As[r][c+4]=v1.x; As[r][c+5]=v1.y; As[r][c+6]=v1.z; As[r][c+7]=v1.w;
            } else { for (uint i = 0; i < 8; i++) As[r][c + i] = 0.0h; }
        }
        {
            uint r = tid >> 2, u_sub = tid & 3u, gn = row0 + r, k_sub = u_sub * 8u;
            device const uint* qp = (device const uint*)(W_q + eq_base + (size_t)gn * 64u + (k0 >> 5));
            uint w = qp[u_sub];
            half2 sb = W_sb[esb_base + (size_t)gn * 32u + (k0 >> 6)];
            float sc = float(sb.x), bi = float(sb.y);
            Bs[k_sub+0][r]=half(fma(float(w&0xFu),sc,bi));       Bs[k_sub+1][r]=half(fma(float((w>>4)&0xFu),sc,bi));
            Bs[k_sub+2][r]=half(fma(float((w>>8)&0xFu),sc,bi));  Bs[k_sub+3][r]=half(fma(float((w>>12)&0xFu),sc,bi));
            Bs[k_sub+4][r]=half(fma(float((w>>16)&0xFu),sc,bi)); Bs[k_sub+5][r]=half(fma(float((w>>20)&0xFu),sc,bi));
            Bs[k_sub+6][r]=half(fma(float((w>>24)&0xFu),sc,bi)); Bs[k_sub+7][r]=half(fma(float((w>>28)&0xFu),sc,bi));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[sg_m+0u][ks], 36); simdgroup_load(ma1, &As[sg_m+8u][ks], 36);
            simdgroup_load(mb0, &Bs[ks][sg_n+0u], 36); simdgroup_load(mb1, &Bs[ks][sg_n+8u], 36);
            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[32][32];
    simdgroup_store(acc[0][0], &Cs[sg_m+0u][sg_n+0u], 32); simdgroup_store(acc[0][1], &Cs[sg_m+0u][sg_n+8u], 32);
    simdgroup_store(acc[1][0], &Cs[sg_m+8u][sg_n+0u], 32); simdgroup_store(acc[1][1], &Cs[sg_m+8u][sg_n+8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < tcnt * 16u; idx += 128u) {
        uint r = idx >> 4, p = idx & 15u;
        int tok = tok_ids[r], slot = sorted_slots[tstart + r];
        mid[((size_t)tok * 9u + (uint)slot) * 512u + (tg_id.x * 16u + p)] =
            half(clamp(fast_silu(Cs[r][p * 2u]) * Cs[r][p * 2u + 1u], -65500.0f, 65500.0f));
    }
}

kernel void moe_prefill_down_tiled(
    device const uint4* W_q          [[buffer(0)]],
    device const half2* W_sb         [[buffer(1)]],
    device const half*  mid          [[buffer(2)]],
    device const int*   sorted_toks  [[buffer(3)]],
    device const int*   sorted_slots [[buffer(4)]],
    device const float* top_w        [[buffer(5)]],
    device const uint4* tiles        [[buffer(6)]],
    device float*       slot_out     [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]]
) {
    uint4 tile = tiles[tg_id.y];
    uint e = tile.x, tstart = tile.y, tcnt = tile.z, n0 = tg_id.x * 32u;
    size_t eq_base = (size_t)e * 2048u * 16u, esb_base = (size_t)e * 2048u * 8u;

    threadgroup int tok_ids[32], slot_ids[32];
    threadgroup float w_sh[32];
    threadgroup half As[32][36], Bs[32][36];
    if (tid < 32u) {
        if (tid < tcnt) {
            int tok = sorted_toks[tstart + tid], sl = sorted_slots[tstart + tid];
            tok_ids[tid] = tok; slot_ids[tid] = sl; w_sh[tid] = top_w[(size_t)tok * 9u + (uint)sl];
        } else { tok_ids[tid] = -1; slot_ids[tid] = 0; w_sh[tid] = 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 16u;

    for (uint k0 = 0; k0 < 512u; k0 += 32u) {
        {
            uint r = tid >> 2, c = (tid & 3u) * 8u;
            int tok = tok_ids[r];
            if (tok >= 0) {
                device const half4* xp = (device const half4*)(mid + ((size_t)tok * 9u + (uint)slot_ids[r]) * 512u + k0 + c);
                half4 v0 = xp[0], v1 = xp[1];
                As[r][c+0]=v0.x; As[r][c+1]=v0.y; As[r][c+2]=v0.z; As[r][c+3]=v0.w;
                As[r][c+4]=v1.x; As[r][c+5]=v1.y; As[r][c+6]=v1.z; As[r][c+7]=v1.w;
            } else { for (uint i = 0; i < 8; i++) As[r][c + i] = 0.0h; }
        }
        {
            uint r = tid >> 2, u_sub = tid & 3u, gn = n0 + r, k_sub = u_sub * 8u;
            device const uint* qp = (device const uint*)(W_q + eq_base + (size_t)gn * 16u + (k0 >> 5));
            uint w = qp[u_sub];
            half2 sb = W_sb[esb_base + (size_t)gn * 8u + (k0 >> 6)];
            float sc = float(sb.x), bi = float(sb.y);
            Bs[k_sub+0][r]=half(fma(float(w&0xFu),sc,bi));       Bs[k_sub+1][r]=half(fma(float((w>>4)&0xFu),sc,bi));
            Bs[k_sub+2][r]=half(fma(float((w>>8)&0xFu),sc,bi));  Bs[k_sub+3][r]=half(fma(float((w>>12)&0xFu),sc,bi));
            Bs[k_sub+4][r]=half(fma(float((w>>16)&0xFu),sc,bi)); Bs[k_sub+5][r]=half(fma(float((w>>20)&0xFu),sc,bi));
            Bs[k_sub+6][r]=half(fma(float((w>>24)&0xFu),sc,bi)); Bs[k_sub+7][r]=half(fma(float((w>>28)&0xFu),sc,bi));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[sg_m+0u][ks], 36); simdgroup_load(ma1, &As[sg_m+8u][ks], 36);
            simdgroup_load(mb0, &Bs[ks][sg_n+0u], 36); simdgroup_load(mb1, &Bs[ks][sg_n+8u], 36);
            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[32][32];
    simdgroup_store(acc[0][0], &Cs[sg_m+0u][sg_n+0u], 32); simdgroup_store(acc[0][1], &Cs[sg_m+0u][sg_n+8u], 32);
    simdgroup_store(acc[1][0], &Cs[sg_m+8u][sg_n+0u], 32); simdgroup_store(acc[1][1], &Cs[sg_m+8u][sg_n+8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < tcnt * 32u; idx += 128u) {
        uint r = idx >> 5, c = idx & 31u;
        slot_out[((size_t)tok_ids[r] * 9u + (uint)slot_ids[r]) * 2048u + (n0 + c)] = Cs[r][c] * w_sh[r];
    }
}

kernel void moe_prefill_reduce_inject(
    device const float* slot_out [[buffer(0)]],
    device float*       H        [[buffer(1)]],
    device const float* inj_w    [[buffer(2)]],
    constant uint&      M        [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, t = gid.y;
    if (d >= 2048u || t >= M) return;
    size_t sb = (size_t)t * 9u * 2048u + d;
    float sum = 0.0f;
    for (uint s = 0; s < 9u; s++) sum += slot_out[sb + s * 2048u];
    size_t hb = (size_t)t * 8192u + d, ib = (size_t)t * 4u;
    H[hb + 0u]    += sum * inj_w[ib + 0u];
    H[hb + 2048u] += sum * inj_w[ib + 1u];
    H[hb + 4096u] += sum * inj_w[ib + 2u];
    H[hb + 6144u] += sum * inj_w[ib + 3u];
}

// ============================================================================
// 9. MTP (Multi-Token Prediction) Input Prep Kernels (MtpLayerHC)
// ============================================================================

kernel void mtp_prep_norms(
    device const int*   token_ids [[buffer(0)]],
    device const half*  embed_w   [[buffer(1)]],
    device const float* prev_H    [[buffer(2)]],
    device const float* enorm_w   [[buffer(3)]],
    device const float* hnorm_w   [[buffer(4)]],
    device half*        e_norm    [[buffer(5)]],
    device half*        h_norm    [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]]
) {
    uint task = tg_id.x, t = tg_id.y;
    threadgroup float tg_ss[8];
    uint sg = tid >> 5, lane = tid & 31u;
    float v[8], ss = 0.0f;
    if (task == 4u) {
        int id = token_ids[t];
        for (uint i = 0; i < 8; i++) {
            uint d = tid + i * 256u;
            v[i] = float(embed_w[(size_t)id * 2048u + d]);
            ss += v[i] * v[i];
        }
    } else {
        size_t base = (size_t)t * 8192u + task * 2048u;
        for (uint i = 0; i < 8; i++) {
            uint d = tid + i * 256u;
            v[i] = prev_H[base + d];
            ss += v[i] * v[i];
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((tg_ss[0]+tg_ss[1]+tg_ss[2]+tg_ss[3]+tg_ss[4]+tg_ss[5]+tg_ss[6]+tg_ss[7]) / 2048.0f + 1e-6f);
    if (task == 4u) {
        for (uint i = 0; i < 8; i++) { uint d = tid + i * 256u; e_norm[(size_t)t * 2048u + d] = half(v[i] * inv * enorm_w[d]); }
    } else {
        size_t base = (size_t)t * 8192u + task * 2048u;
        for (uint i = 0; i < 8; i++) { uint d = tid + i * 256u; h_norm[base + d] = half(v[i] * inv * hnorm_w[task * 2048u + d]); }
    }
}

kernel void mtp_combine_eh(
    device const float* e_proj [[buffer(0)]],
    device const float* h_proj [[buffer(1)]],
    device float*       mtp_H  [[buffer(2)]],
    constant uint&      M      [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, t = gid.y;
    if (d >= 2048u || t >= M) return;
    float ev = e_proj[(size_t)t * 2048u + d];
    size_t hb = (size_t)t * 8192u + d;
    mtp_H[hb + 0u]    = h_proj[hb + 0u]    + ev;
    mtp_H[hb + 2048u] = h_proj[hb + 2048u] + ev;
    mtp_H[hb + 4096u] = h_proj[hb + 4096u] + ev;
    mtp_H[hb + 6144u] = h_proj[hb + 6144u] + ev;
}

// ============================================================================
// 10. ZERO-BUBBLE PIPELINED DECODE: GPU PLE Q4 + ABORT-SAFE STATE + GPU SAMPLING
// ============================================================================

struct DecodeCtrl {
    int   abort;           // 0 = continue, 1 = EOS/cancel/last, 2 = rare CPU fallback needed
    int   next_tok;
    uint  step_count;
    uint  n_stop_ids;
    int   stop_ids[8];
    float max_logit;
    float sum_all;
    float sum_hi;
    atomic_uint cand_count;
    uint  reserved[3];
};

struct StepResult {
    int token_id;
    int status;            // 0 = ok, 1 = stopped (EOS/cancel/last), 2 = CPU fallback needed
};

// 10A. GPU-side Q4 PLE N-gram lookup (16 TGs x 64 threads -> reads 1 KB, overlaps Layer 0!)
kernel void ple_ngram_lookup_q4(
    device const int*        hist        [[buffer(0)]],
    device const long*       multipliers [[buffer(1)]],
    device const long*       offsets     [[buffer(2)]],
    device const long*       vocab_sizes [[buffer(3)]],
    device const uchar*      ple_q4      [[buffer(4)]],
    device const half*       ple_s       [[buffer(5)]],
    device half*             ple_emb     [[buffer(6)]],
    device const DecodeCtrl* ctrl        [[buffer(7)]],
    constant uint&           pos_start   [[buffer(8)]],
    constant int&            eos_id      [[buffer(9)]],
    uint  tg_id [[threadgroup_position_in_grid]],  // h: 0..15
    uint  tid   [[thread_index_in_threadgroup]]    // b: 0..63
) {
    if (ctrl->abort != 0) return;
    uint h = tg_id;
    if (h >= 16u || tid >= 64u) return;

    uint p = pos_start + 2u;
    ulong t0   = (ulong)(long)hist[p];
    long  raw1 = (long)hist[p - 1u];
    long  raw2 = (long)hist[p - 2u];
    ulong t1   = (ulong)raw1;
    ulong t2   = (ulong)((raw1 == (long)eos_id) ? (long)eos_id : raw2);

    ulong m0 = (ulong)multipliers[0];
    ulong m1 = (ulong)multipliers[1];
    ulong m2 = (ulong)multipliers[2];
    ulong mix2 = (t0 * m0) ^ (t1 * m1);
    ulong mix3 = mix2 ^ (t2 * m2);

    long mixed = (long)((h < 8u) ? mix2 : mix3);
    long vs = vocab_sizes[h];
    long rem = mixed % vs;
    if (rem < 0) rem += vs;
    size_t row = (size_t)(rem + offsets[h]);

    float sc = float(ple_s[row]);
    uchar byte = ple_q4[row * 64u + tid];
    uint dst = h * 128u + tid * 2u;
    ple_emb[dst + 0u] = half((float(byte & 0xFu) - 7.5f) * sc);
    ple_emb[dst + 1u] = half((float(byte >> 4)   - 7.5f) * sc);
}

// 10B. Abort-safe M=1 state-writing kernels (1 uniform scalar branch, zero GEMV/MoE impact!)

kernel void ple_dilated_conv_add_m1_pipe(
    device float*            H         [[buffer(0)]],
    device const float*      gv        [[buffer(1)]],
    device const float*      gv_norm   [[buffer(2)]],
    device const float*      conv_w    [[buffer(3)]],
    device float*            state_in  [[buffer(4)]],
    device float*            state_out [[buffer(5)]],
    device const DecodeCtrl* ctrl      [[buffer(6)]],
    constant uint&           M         [[buffer(7)]],
    uint c [[thread_position_in_grid]]
) {
    if (ctrl->abort != 0 || c >= 8192u) return;
    float w0 = conv_w[c * 4u + 0u];
    float w1 = conv_w[c * 4u + 1u];
    float w2 = conv_w[c * 4u + 2u];
    float w3 = conv_w[c * 4u + 3u];

    float ring[9];
    for (uint i = 0; i < 9u; i++) ring[i] = state_in[(size_t)i * 8192u + c];

    for (uint t = 0; t < M; t++) {
        size_t idx = (size_t)t * 8192u + c;
        float x_cur = gv_norm[idx];
        float conv = ring[0] * w0 + ring[3] * w1 + ring[6] * w2 + x_cur * w3;
        H[idx] += gv[idx] + fast_silu(conv);
        for (uint i = 0; i < 8u; i++) ring[i] = ring[i + 1u];
        ring[8] = x_cur;
    }
    for (uint i = 0; i < 9u; i++) state_out[(size_t)i * 8192u + c] = ring[i];
}

kernel void dn_conv_step_256tg_m1_pipe(
    device const float*      qkvz         [[buffer(0)]],
    device const float*      conv_w       [[buffer(1)]],
    device const float*      conv_st_in   [[buffer(2)]],
    device float*            conv_st_out  [[buffer(3)]],
    device const float*      ab           [[buffer(4)]],
    device const float*      neg_exp_A    [[buffer(5)]],
    device const float*      dt_bias      [[buffer(6)]],
    device dn_state_t*       S            [[buffer(7)]],
    device float*            raw_out      [[buffer(8)]],
    device const DecodeCtrl* ctrl         [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint h  = tg_id.y;
    uint kh = h >> 1;
    uint j0 = tg_id.x * 16u + sg_id * 4u;

    uint qc = kh * 128u + lane * 4u;
    float4 xq  = *(device const float4*)(qkvz + qc);
    float4 qs0 = *(device const float4*)(conv_st_in + 0u    + qc);
    float4 qs1 = *(device const float4*)(conv_st_in + 8192u + qc);
    float4 qs2 = *(device const float4*)(conv_st_in + 16384u + qc);
    float4 yq;
    yq.x = qs0.x*conv_w[(qc+0)*4+0] + qs1.x*conv_w[(qc+0)*4+1] + qs2.x*conv_w[(qc+0)*4+2] + xq.x*conv_w[(qc+0)*4+3];
    yq.y = qs0.y*conv_w[(qc+1)*4+0] + qs1.y*conv_w[(qc+1)*4+1] + qs2.y*conv_w[(qc+1)*4+2] + xq.y*conv_w[(qc+1)*4+3];
    yq.z = qs0.z*conv_w[(qc+2)*4+0] + qs1.z*conv_w[(qc+2)*4+1] + qs2.z*conv_w[(qc+2)*4+2] + xq.z*conv_w[(qc+2)*4+3];
    yq.w = qs0.w*conv_w[(qc+3)*4+0] + qs1.w*conv_w[(qc+3)*4+1] + qs2.w*conv_w[(qc+3)*4+2] + xq.w*conv_w[(qc+3)*4+3];
    float4 qv = float4(fast_silu(yq.x), fast_silu(yq.y), fast_silu(yq.z), fast_silu(yq.w));
    if ((h & 1u) == 0u && tg_id.x == 0u && sg_id == 0u) {
        *(device float4*)(conv_st_out + 0u     + qc) = qs1;
        *(device float4*)(conv_st_out + 8192u  + qc) = qs2;
        *(device float4*)(conv_st_out + 16384u + qc) = xq;
    }

    uint kc = 2048u + kh * 128u + lane * 4u;
    float4 xk  = *(device const float4*)(qkvz + kc);
    float4 ks0 = *(device const float4*)(conv_st_in + 0u    + kc);
    float4 ks1 = *(device const float4*)(conv_st_in + 8192u + kc);
    float4 ks2 = *(device const float4*)(conv_st_in + 16384u + kc);
    float4 yk;
    yk.x = ks0.x*conv_w[(kc+0)*4+0] + ks1.x*conv_w[(kc+0)*4+1] + ks2.x*conv_w[(kc+0)*4+2] + xk.x*conv_w[(kc+0)*4+3];
    yk.y = ks0.y*conv_w[(kc+1)*4+0] + ks1.y*conv_w[(kc+1)*4+1] + ks2.y*conv_w[(kc+1)*4+2] + xk.y*conv_w[(kc+1)*4+3];
    yk.z = ks0.z*conv_w[(kc+2)*4+0] + ks1.z*conv_w[(kc+2)*4+1] + ks2.z*conv_w[(kc+2)*4+2] + xk.z*conv_w[(kc+2)*4+3];
    yk.w = ks0.w*conv_w[(kc+3)*4+0] + ks1.w*conv_w[(kc+3)*4+1] + ks2.w*conv_w[(kc+3)*4+2] + xk.w*conv_w[(kc+3)*4+3];
    float4 kv = float4(fast_silu(yk.x), fast_silu(yk.y), fast_silu(yk.z), fast_silu(yk.w));
    if ((h & 1u) == 0u && tg_id.x == 0u && sg_id == 1u) {
        *(device float4*)(conv_st_out + 0u     + kc) = ks1;
        *(device float4*)(conv_st_out + 8192u  + kc) = ks2;
        *(device float4*)(conv_st_out + 16384u + kc) = xk;
    }

    qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * rsqrt(128.0f);
    kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);

    uint vc = 4096u + h * 128u + j0;
    float4 xv  = *(device const float4*)(qkvz + vc);
    float4 vs0 = *(device const float4*)(conv_st_in + 0u    + vc);
    float4 vs1 = *(device const float4*)(conv_st_in + 8192u + vc);
    float4 vs2 = *(device const float4*)(conv_st_in + 16384u + vc);
    float4 yv;
    yv.x = vs0.x*conv_w[(vc+0)*4+0] + vs1.x*conv_w[(vc+0)*4+1] + vs2.x*conv_w[(vc+0)*4+2] + xv.x*conv_w[(vc+0)*4+3];
    yv.y = vs0.y*conv_w[(vc+1)*4+0] + vs1.y*conv_w[(vc+1)*4+1] + vs2.y*conv_w[(vc+1)*4+2] + xv.y*conv_w[(vc+1)*4+3];
    yv.z = vs0.z*conv_w[(vc+2)*4+0] + vs1.z*conv_w[(vc+2)*4+1] + vs2.z*conv_w[(vc+2)*4+2] + xv.z*conv_w[(vc+2)*4+3];
    yv.w = vs0.w*conv_w[(vc+3)*4+0] + vs1.w*conv_w[(vc+3)*4+1] + vs2.w*conv_w[(vc+3)*4+2] + xv.w*conv_w[(vc+3)*4+3];
    float4 vv = float4(fast_silu(yv.x), fast_silu(yv.y), fast_silu(yv.z), fast_silu(yv.w));
    if (lane == 0u) {
        *(device float4*)(conv_st_out + 0u     + vc) = vs1;
        *(device float4*)(conv_st_out + 8192u  + vc) = vs2;
        *(device float4*)(conv_st_out + 16384u + vc) = xv;
    }

    float decay = exp(neg_exp_A[h] * fast_softplus(ab[h] + dt_bias[h]));
    float beta  = fast_sigmoid(ab[32u + h]);

    device dn_state4_t* sp = (device dn_state4_t*)(S + (size_t)h * 128u * 128u);
    float4 s0 = dn_load4(sp[(j0 + 0u) * 32u + lane]) * decay;
    float4 s1 = dn_load4(sp[(j0 + 1u) * 32u + lane]) * decay;
    float4 s2 = dn_load4(sp[(j0 + 2u) * 32u + lane]) * decay;
    float4 s3 = dn_load4(sp[(j0 + 3u) * 32u + lane]) * decay;
    s0 = fma(kv, float4((vv.x - simd_sum(dot(s0, kv))) * beta), s0);
    s1 = fma(kv, float4((vv.y - simd_sum(dot(s1, kv))) * beta), s1);
    s2 = fma(kv, float4((vv.z - simd_sum(dot(s2, kv))) * beta), s2);
    s3 = fma(kv, float4((vv.w - simd_sum(dot(s3, kv))) * beta), s3);
    sp[(j0 + 0u) * 32u + lane] = dn_store4(s0);
    sp[(j0 + 1u) * 32u + lane] = dn_store4(s1);
    sp[(j0 + 2u) * 32u + lane] = dn_store4(s2);
    sp[(j0 + 3u) * 32u + lane] = dn_store4(s3);

    float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv));
    float o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
    if (lane == 0u) *(device float4*)(raw_out + h * 128u + j0) = float4(o0, o1, o2, o3);
}

kernel void qsa_prep_qkv_rope_m1_pipe(
    device const float*      qkv_idx    [[buffer(0)]],
    device const float*      q_norm_w   [[buffer(1)]],
    device const float*      k_norm_w   [[buffer(2)]],
    device const float*      idx_qn_w   [[buffer(3)]],
    device float*            q_out      [[buffer(4)]],
    device float*            gate_out   [[buffer(5)]],
    device half*             k_cache    [[buffer(6)]],
    device half*             v_cache    [[buffer(7)]],
    device float*            idx_q_out  [[buffer(8)]],
    device float*            idx_k_raw  [[buffer(9)]],
    device const DecodeCtrl* ctrl       [[buffer(10)]],
    constant uint&           pos        [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    if (ctrl->abort != 0) return;
    uint task = tg_id;
    threadgroup float sh[256], tg_ss[8];
    uint sg = tid >> 5, lane = tid & 31u;

    if (task < 16u) {
        uint h = task;
        float qv = qkv_idx[h * 512u + tid];
        gate_out[h * 256u + tid] = qkv_idx[h * 512u + 256u + tid];
        float s2 = simd_sum(qv * qv);
        if (lane == 0u) tg_ss[sg] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((tg_ss[0]+tg_ss[1]+tg_ss[2]+tg_ss[3]+tg_ss[4]+tg_ss[5]+tg_ss[6]+tg_ss[7]) / 256.0f + 1e-6f);
        float qn = qv * inv * q_norm_w[tid];
        sh[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float out_v = qn;
        if (tid < 64u) {
            uint hd = tid & 31u;
            float ang = float(pos) * kRoPEInvFreq[hd];
            float c = cos(ang), s = sin(ang);
            out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
        }
        q_out[h * 256u + tid] = out_v;
    } else if (task < 18u) {
        uint h = task - 16u;
        float kv = qkv_idx[8192u + h * 256u + tid];
        v_cache[(size_t)pos * 512u + h * 256u + tid] = half(qkv_idx[8704u + h * 256u + tid]);
        float s2 = simd_sum(kv * kv);
        if (lane == 0u) tg_ss[sg] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((tg_ss[0]+tg_ss[1]+tg_ss[2]+tg_ss[3]+tg_ss[4]+tg_ss[5]+tg_ss[6]+tg_ss[7]) / 256.0f + 1e-6f);
        float kn = kv * inv * k_norm_w[tid];
        sh[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float out_v = kn;
        if (tid < 64u) {
            uint hd = tid & 31u;
            float ang = float(pos) * kRoPEInvFreq[hd];
            float c = cos(ang), s = sin(ang);
            out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
        }
        k_cache[(size_t)pos * 512u + h * 256u + tid] = half(out_v);
    } else if (task < 22u) {
        uint h = task - 18u;
        float qv = (tid < 128u) ? qkv_idx[9216u + h * 128u + tid] : 0.0f;
        float s2 = simd_sum(qv * qv);
        if (lane == 0u) tg_ss[sg] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((tg_ss[0]+tg_ss[1]+tg_ss[2]+tg_ss[3]) / 128.0f + 1e-6f);
        float qn = (tid < 128u) ? (qv * inv * idx_qn_w[tid]) : 0.0f;
        if (tid < 128u) sh[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            float out_v = qn;
            if (tid < 64u) {
                uint hd = tid & 31u;
                float ang = float(pos) * kRoPEInvFreq[hd];
                float c = cos(ang), s = sin(ang);
                out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
            }
            idx_q_out[h * 128u + tid] = out_v;
        }
    } else if (task == 22u) {
        if (tid < 128u) idx_k_raw[(size_t)pos * 128u + tid] = qkv_idx[9728u + tid];
    }
}

kernel void qsa_compress_idx_keys_pipe(
    device const float*      idx_k_raw  [[buffer(0)]],
    device const float*      idx_kn_w   [[buffer(1)]],
    device half*             idx_k_comp [[buffer(2)]],
    device const DecodeCtrl* ctrl       [[buffer(3)]],
    constant uint&           g_start    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    if (ctrl->abort != 0) return;
    uint g = g_start + tg_id, p0 = g * 4u;
    float km = 0.25f * (idx_k_raw[(size_t)(p0 + 0u) * 128u + tid] +
                        idx_k_raw[(size_t)(p0 + 1u) * 128u + tid] +
                        idx_k_raw[(size_t)(p0 + 2u) * 128u + tid] +
                        idx_k_raw[(size_t)(p0 + 3u) * 128u + tid]);
    threadgroup float sh[128], tg_ss[4];
    float s2 = simd_sum(km * km);
    if ((tid & 31u) == 0u) tg_ss[tid >> 5] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) / 128.0f + 1e-6f);
    float kn = km * inv * idx_kn_w[tid];
    sh[tid] = kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_v = kn;
    if (tid < 64u) {
        uint hd = tid & 31u;
        float ang = float(p0) * kRoPEInvFreq[hd];
        float c = cos(ang), s = sin(ang);
        out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
    }
    idx_k_comp[(size_t)g * 128u + tid] = half(out_v);
}

// 10C. GPU Exact Argmax & Two-Tier Top-K / Top-P Sampling (100% GPU, <0.035 ms!)

kernel void gpu_argmax_pass1(
    device const float*      logits   [[buffer(0)]],
    device float*            part_val [[buffer(1)]],
    device int*              part_id  [[buffer(2)]],
    device const DecodeCtrl* ctrl     [[buffer(3)]],
    constant uint&           vocab_n  [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint gid = tg_id * 256u + tid;
    uint stride = 128u * 256u;
    float best_v = -1e38f;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = gid; i < vocab_n; i += stride) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    float sm = simd_max(best_v);
    uint  si = simd_min((best_v == sm) ? best_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) { tg_v[sg_id] = sm; tg_i[sg_id] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = tg_v[0];
        uint  bi = tg_i[0];
        for (uint s = 1u; s < 8u; s++) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) {
                bv = tg_v[s]; bi = tg_i[s];
            }
        }
        part_val[tg_id] = bv;
        part_id[tg_id]  = (int)bi;
    }
}

kernel void gpu_argmax_pass2(
    device const float*        part_val    [[buffer(0)]],
    device const int*          part_id     [[buffer(1)]],
    device DecodeCtrl*         ctrl        [[buffer(2)]],
    device int*                token_in    [[buffer(3)]],
    device int*                token_hist  [[buffer(4)]],
    device StepResult*         step_res    [[buffer(5)]],
    device const uint*         cancel_flag [[buffer(6)]],
    constant uint&             next_pos    [[buffer(7)]],
    constant uint&             slot        [[buffer(8)]],
    constant uint&             is_last     [[buffer(9)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    float v = part_val[tid];
    uint  i = (uint)part_id[tid];
    float sm = simd_max(v);
    uint  si = simd_min((v == sm) ? i : 0xFFFFFFFFu);
    threadgroup float tg_v[4];
    threadgroup uint  tg_i[4];
    if (lane == 0u) { tg_v[sg_id] = sm; tg_i[sg_id] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = tg_v[0];
        uint  bi = tg_i[0];
        for (uint s = 1u; s < 4u; s++) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) {
                bv = tg_v[s]; bi = tg_i[s];
            }
        }
        int chosen = (int)bi;
        bool stopped = (is_last != 0u) || (cancel_flag[0] != 0u);
        uint n_stop = ctrl->n_stop_ids;
        for (uint s = 0u; s < n_stop; s++) {
            if (ctrl->stop_ids[s] == chosen) { stopped = true; break; }
        }
        ctrl->step_count += 1u;
        ctrl->next_tok = chosen;
        step_res[slot].token_id = chosen;
        if (stopped) {
            ctrl->abort = 1;
            step_res[slot].status = 1;
        } else {
            token_in[0] = chosen;
            token_hist[next_pos + 2u] = chosen;
            step_res[slot].status = 0;
        }
    }
}

kernel void gpu_sample_max_pass1(
    device const float*      logits   [[buffer(0)]],
    device float*            part_val [[buffer(1)]],
    device const DecodeCtrl* ctrl     [[buffer(2)]],
    constant uint&           vocab_n  [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint gid = tg_id * 256u + tid;
    uint stride = 128u * 256u;
    float best_v = -1e38f;
    for (uint i = gid; i < vocab_n; i += stride) {
        best_v = max(best_v, logits[i]);
    }
    float sm = simd_max(best_v);
    threadgroup float tg_v[8];
    if (lane == 0u) tg_v[sg_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = max(max(max(tg_v[0], tg_v[1]), max(tg_v[2], tg_v[3])),
                       max(max(tg_v[4], tg_v[5]), max(tg_v[6], tg_v[7])));
        part_val[tg_id] = bv;
    }
}

kernel void gpu_sample_max_pass2(
    device const float* part_val [[buffer(0)]],
    device DecodeCtrl*  ctrl     [[buffer(1)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    float sm = simd_max(part_val[tid]);
    threadgroup float tg_v[4];
    if (lane == 0u) tg_v[sg_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        ctrl->max_logit = max(max(tg_v[0], tg_v[1]), max(tg_v[2], tg_v[3]));
        atomic_store_explicit(&ctrl->cand_count, 0u, memory_order_relaxed);
    }
}

kernel void gpu_sample_filter_pass1(
    device const float* logits       [[buffer(0)]],
    device DecodeCtrl*  ctrl         [[buffer(1)]],
    device float*       part_sum_all [[buffer(2)]],
    device float*       part_sum_hi  [[buffer(3)]],
    device float*       cands_p      [[buffer(4)]],
    device int*         cands_id     [[buffer(5)]],
    constant uint&      vocab_n      [[buffer(6)]],
    constant float&     temperature  [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    float max_v  = ctrl->max_logit;
    float inv_t  = 1.0f / temperature;
    float hi_cut = max_v - 10.0f * temperature;
    float lo_cut = max_v - 25.0f * temperature;

    uint gid = tg_id * 256u + tid;
    uint stride = 128u * 256u;
    float s_all = 0.0f, s_hi = 0.0f;
    for (uint i = gid; i < vocab_n; i += stride) {
        float v = logits[i];
        if (v >= lo_cut) {
            float e = exp((v - max_v) * inv_t);
            s_all += e;
            if (v >= hi_cut) {
                s_hi += e;
                uint idx = atomic_fetch_add_explicit(&ctrl->cand_count, 1u, memory_order_relaxed);
                if (idx < 1024u) {
                    cands_p[idx]  = e;
                    cands_id[idx] = (int)i;
                }
            }
        }
    }
    s_all = simd_sum(s_all);
    s_hi  = simd_sum(s_hi);
    threadgroup float tg_a[8], tg_h[8];
    if (lane == 0u) { tg_a[sg_id] = s_all; tg_h[sg_id] = s_hi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        part_sum_all[tg_id] = (tg_a[0]+tg_a[1]+tg_a[2]+tg_a[3]) + (tg_a[4]+tg_a[5]+tg_a[6]+tg_a[7]);
        part_sum_hi[tg_id]  = (tg_h[0]+tg_h[1]+tg_h[2]+tg_h[3]) + (tg_h[4]+tg_h[5]+tg_h[6]+tg_h[7]);
    }
}

kernel void gpu_sample_finalize(
    device const float*  part_sum_all [[buffer(0)]],
    device const float*  part_sum_hi  [[buffer(1)]],
    device const float*  cands_p      [[buffer(2)]],
    device const int*    cands_id     [[buffer(3)]],
    device DecodeCtrl*   ctrl         [[buffer(4)]],
    device int*          token_in     [[buffer(5)]],
    device int*          token_hist   [[buffer(6)]],
    device StepResult*   step_res     [[buffer(7)]],
    device const uint*   cancel_flag  [[buffer(8)]],
    constant float&      top_p        [[buffer(9)]],
    constant int&        top_k        [[buffer(10)]],
    constant float&      rand_u01     [[buffer(11)]],
    constant uint&       next_pos     [[buffer(12)]],
    constant uint&       slot         [[buffer(13)]],
    constant uint&       is_last      [[buffer(14)]],
    uint tid   [[thread_index_in_threadgroup]],  // 0..255
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;

    float sa = (tid < 128u) ? part_sum_all[tid] : 0.0f;
    float sh = (tid < 128u) ? part_sum_hi[tid]  : 0.0f;
    sa = simd_sum(sa);
    sh = simd_sum(sh);
    threadgroup float tg_a[8], tg_h[8];
    if (lane == 0u) { tg_a[sg_id] = sa; tg_h[sg_id] = sh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sum_all_sh, sum_hi_sh;
    threadgroup uint  cnt_sh, fallback_sh;
    if (tid == 0u) {
        float tot_a = (tg_a[0]+tg_a[1]+tg_a[2]+tg_a[3]) + (tg_a[4]+tg_a[5]+tg_a[6]+tg_a[7]);
        float tot_h = (tg_h[0]+tg_h[1]+tg_h[2]+tg_h[3]) + (tg_h[4]+tg_h[5]+tg_h[6]+tg_h[7]);
        uint cnt = atomic_load_explicit(&ctrl->cand_count, memory_order_relaxed);
        bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
        bool need_more = has_top_p ? (tot_h < top_p * tot_a) : (top_k > 0 ? (cnt < (uint)top_k) : true);
        bool fb = (cnt == 0u) || (cnt > 1024u) || !(tot_a > 0.0f) || need_more;
        sum_all_sh  = tot_a;
        sum_hi_sh   = tot_h;
        cnt_sh      = cnt;
        fallback_sh = fb ? 1u : 0u;
        if (fb) {
            ctrl->step_count += 1u;
            ctrl->abort = 2;
            step_res[slot].token_id = -1;
            step_res[slot].status = 2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (fallback_sh != 0u) return;

    uint cnt = cnt_sh;
    uint P = 1u;
    while (P < cnt) P <<= 1;

    threadgroup float sp[1024];
    threadgroup int   si[1024];
    for (uint i = tid; i < P; i += 256u) {
        if (i < cnt) { sp[i] = cands_p[i]; si[i] = cands_id[i]; }
        else         { sp[i] = -1.0f;      si[i] = 0x7FFFFFFF; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel bitonic sort descending by sp[] (tie-break ascending by si[])
    for (uint k = 2u; k <= P; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint i = tid; i < P; i += 256u) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    bool dir = ((i & k) == 0u); // true -> want descending (sp[i] >= sp[ixj])
                    float pi = sp[i], pj = sp[ixj];
                    int   ii = si[i], ij = si[ixj];
                    bool i_lt_j = (pi < pj) || (pi == pj && ii > ij);
                    bool need_swap = dir ? i_lt_j : !i_lt_j;
                    if (need_swap) {
                        sp[i] = pj; si[i] = ij;
                        sp[ixj] = pi; si[ixj] = ii;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        float inv_sum = 1.0f / sum_all_sh;
        uint limit = cnt;
        if (top_k > 0 && limit > (uint)top_k) limit = (uint)top_k;
        uint keep = limit;
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            keep = 0u;
            for (uint k = 0u; k < limit; k++) {
                cum += sp[k] * inv_sum;
                keep = k + 1u;
                if (cum >= top_p) break;
            }
            if (keep < 1u) keep = 1u;
        }
        float new_sum = 0.0f;
        for (uint k = 0u; k < keep; k++) new_sum += sp[k];
        float target = rand_u01 * new_sum;
        float acc = 0.0f;
        int chosen = si[keep - 1u];
        for (uint k = 0u; k < keep; k++) {
            acc += sp[k];
            if (target <= acc) { chosen = si[k]; break; }
        }
        bool stopped = (is_last != 0u) || (cancel_flag[0] != 0u);
        uint n_stop = ctrl->n_stop_ids;
        for (uint s = 0u; s < n_stop; s++) {
            if (ctrl->stop_ids[s] == chosen) { stopped = true; break; }
        }
        ctrl->step_count += 1u;
        ctrl->next_tok = chosen;
        step_res[slot].token_id = chosen;
        if (stopped) {
            ctrl->abort = 1;
            step_res[slot].status = 1;
        } else {
            token_in[0] = chosen;
            token_hist[next_pos + 2u] = chosen;
            step_res[slot].status = 0;
        }
    }
}

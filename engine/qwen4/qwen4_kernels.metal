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

// Exact 64-bit unsigned fixed-point turns/position = round((inv_freq / (2*pi)) * 2^64).
// Eliminates FP32 trig phase drift at 1M context (max cos/sin err = 2.5e-7 vs 0.024 naive FP32),
// 100% immune to MTLMathModeFast reassociation!
constant ulong kRoPETurnQ64[32] = {
    0x28be60db9391054aUL, 0x189f0a3c85e17ff7UL, 0x0ee0e780ee2a8099UL, 0x08fdb50634ad64e9UL,
    0x056ee9ce86c0d77bUL, 0x0348861db6ff0ba2UL, 0x01fbecf10dbdd0deUL, 0x0132f00521ab21dbUL,
    0x00b97b348cbc83bdUL, 0x007015edf6892b10UL, 0x0043bba356e4aa55UL, 0x0028ee47da8a4b27UL,
    0x0018bbfcb87996fdUL, 0x000ef265a1ea1cbfUL, 0x00090847242ea910UL, 0x0005754d1a81587fUL,
    0x00034c6251ecf9e5UL, 0x0001fe421c14f77cUL, 0x00013458e2f59024UL, 0x0000ba55468e04e5UL,
    0x00007099b56a9540UL, 0x0000440b458d556aUL, 0x0000291e672b1bc5UL, 0x000018d9113ceeedUL,
    0x00000f03f853d5b6UL, 0x00000912e5afbd9cUL, 0x0000057bb7e91a43UL, 0x00000350430ff7cbUL,
    0x000002009a05335dUL, 0x00000135c3690ec6UL, 0x000000bb3058f1f0UL, 0x000000711e17cd67UL
};

constant uint kIdxRawRingMask = 1023u; // 1024-slot ring buffer for raw uncompressed QSA indexer keys (512 KB/layer vs 5.37 GB @ 1M!)

inline void qwen4_rope_sincos(uint pos, uint hd, thread float& c, thread float& s) {
    ulong frac_q64 = (ulong)pos * kRoPETurnQ64[hd];
    float ang = float((int)(frac_q64 >> 32)) * 1.4629180792671596e-9f; // 2*pi / 2^32 -> [-pi, pi)
    c = precise::cos(ang);
    s = precise::sin(ang);
}

inline uint qsa_score_bin(float s, float inv_gm) {
    float x = s * inv_gm;
    if (x <= 0.0f) return 0u;
    if (x >= 1023.0f) return 1023u;
    return (uint)x;
}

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

// Shift-free exact IEEE-754 Q4_g64 dot32 using pre-scaled float4 x * (1, 1/16, 1/256, 1/4096).
// Eliminates 24 of 28 bit-shifts AND hoists half4->float4 conversions outside NR row loops!
inline float dot32_q4_fm(
    uint4 qv, half2 sb,
    float4 s0, float4 s1, float4 s2, float4 s3,
    float4 s4, float4 s5, float4 s6, float4 s7,
    float xsum
) {
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    #define Q4_FM_STEP(W, SA, SB) { \
        ushort lo = ushort(W); \
        ushort hi = ushort((W) >> 16); \
        a0 = fma(float4(lo & 0x000Fu, lo & 0x00F0u, lo & 0x0F00u, lo & 0xF000u), SA, a0); \
        a1 = fma(float4(hi & 0x000Fu, hi & 0x00F0u, hi & 0x0F00u, hi & 0xF000u), SB, a1); \
    }
    Q4_FM_STEP(qv.x, s0, s1)
    Q4_FM_STEP(qv.y, s2, s3)
    Q4_FM_STEP(qv.z, s4, s5)
    Q4_FM_STEP(qv.w, s6, s7)
    #undef Q4_FM_STEP
    float4 f = a0 + a1;
    return float(sb.x) * ((f.x + f.y) + (f.z + f.w)) + float(sb.y) * xsum;
}

// 64-weight (1 full Q4_g64 group!) dot product — loads q0 & q1 back-to-back (32B/lane = 1KB/SG)
// and reads W_sb ONCE per 64 weights (hits 379 GB/s on lm_head, 340 GB/s on lin_qkvz, 329 GB/s on MoE GU!).
inline float dot64_q4_fm(
    uint4 q0, uint4 q1, half2 sb,
    float4 s0, float4 s1, float4 s2, float4 s3,
    float4 s4, float4 s5, float4 s6, float4 s7,
    float4 s8, float4 s9, float4 sa, float4 sb_,
    float4 sc, float4 sd, float4 se, float4 sf,
    float xsum
) {
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    #define Q4_FM64_STEP(W, SA, SB) { \
        ushort lo = ushort(W); \
        ushort hi = ushort((W) >> 16); \
        a0 = fma(float4(lo & 0x000Fu, lo & 0x00F0u, lo & 0x0F00u, lo & 0xF000u), SA, a0); \
        a1 = fma(float4(hi & 0x000Fu, hi & 0x00F0u, hi & 0x0F00u, hi & 0xF000u), SB, a1); \
    }
    Q4_FM64_STEP(q0.x, s0, s1)
    Q4_FM64_STEP(q0.y, s2, s3)
    Q4_FM64_STEP(q0.z, s4, s5)
    Q4_FM64_STEP(q0.w, s6, s7)
    Q4_FM64_STEP(q1.x, s8, s9)
    Q4_FM64_STEP(q1.y, sa, sb_)
    Q4_FM64_STEP(q1.z, sc, sd)
    Q4_FM64_STEP(q1.w, se, sf)
    #undef Q4_FM64_STEP
    float4 f = a0 + a1;
    return float(sb.x) * ((f.x + f.y) + (f.z + f.w)) + float(sb.y) * xsum;
}

// Low-register 64-weight dot product keeping x in half4 (ideal for NR=1 8-lane MoE Down!)
inline float dot64_q4_halfx_fm(
    uint4 q0, uint4 q1, half2 sb,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 x4, half4 x5, half4 x6, half4 x7,
    half4 x8, half4 x9, half4 xa, half4 xb,
    half4 xc, half4 xd, half4 xe, half4 xf,
    float xsum
) {
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    #define Q4_HX_STEP(W, XA, XB) { \
        ushort lo = ushort(W); \
        ushort hi = ushort((W) >> 16); \
        a0 = fma(float4(lo & 0x000Fu, lo & 0x00F0u, lo & 0x0F00u, lo & 0xF000u), float4(XA) * kS, a0); \
        a1 = fma(float4(hi & 0x000Fu, hi & 0x00F0u, hi & 0x0F00u, hi & 0xF000u), float4(XB) * kS, a1); \
    }
    Q4_HX_STEP(q0.x, x0, x1) Q4_HX_STEP(q0.y, x2, x3) Q4_HX_STEP(q0.z, x4, x5) Q4_HX_STEP(q0.w, x6, x7)
    Q4_HX_STEP(q1.x, x8, x9) Q4_HX_STEP(q1.y, xa, xb) Q4_HX_STEP(q1.z, xc, xd) Q4_HX_STEP(q1.w, xe, xf)
    #undef Q4_HX_STEP
    float4 f = a0 + a1;
    return float(sb.x) * ((f.x + f.y) + (f.z + f.w)) + float(sb.y) * xsum;
}

inline float dot32_q4_halfx_fm(
    uint4 qv, half2 sb,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 x4, half4 x5, half4 x6, half4 x7,
    float xsum
) {
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    #define Q4_HX32_STEP(W, XA, XB) { \
        ushort lo = ushort(W); \
        ushort hi = ushort((W) >> 16); \
        a0 = fma(float4(lo & 0x000Fu, lo & 0x00F0u, lo & 0x0F00u, lo & 0xF000u), float4(XA) * kS, a0); \
        a1 = fma(float4(hi & 0x000Fu, hi & 0x00F0u, hi & 0x0F00u, hi & 0xF000u), float4(XB) * kS, a1); \
    }
    Q4_HX32_STEP(qv.x, x0, x1) Q4_HX32_STEP(qv.y, x2, x3) Q4_HX32_STEP(qv.z, x4, x5) Q4_HX32_STEP(qv.w, x6, x7)
    #undef Q4_HX32_STEP
    float4 f = a0 + a1;
    return float(sb.x) * ((f.x + f.y) + (f.z + f.w)) + float(sb.y) * xsum;
}

// UNPACK-ONCE streaming M=2 Q4_g64 dot32: unpacks Q4 weights ONCE for BOTH tokens!
// Zero x-register pressure -> maxThreads=512-640, ZERO spill, 346 GB/s on lm_head M=2!
inline float2 dot32_q4_m2_uonce(
    uint4 qv, half2 sb,
    device const half4* xp0,
    device const half4* xp1
) {
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    half4  s0 = half4(0.0h),  s1 = half4(0.0h);
    #define Q4_U2_STEP(W, I) { \
        ushort lo = ushort(W), hi = ushort((W) >> 16); \
        float4 qa = float4(lo & 0x000Fu, lo & 0x00F0u, lo & 0x0F00u, lo & 0xF000u) * kS; \
        float4 qb = float4(hi & 0x000Fu, hi & 0x00F0u, hi & 0x0F00u, hi & 0xF000u) * kS; \
        half4 x0a = xp0[I], x0b = xp0[(I)+1]; s0 += x0a + x0b; a0 = fma(qa, float4(x0a), a0); a0 = fma(qb, float4(x0b), a0); \
        half4 x1a = xp1[I], x1b = xp1[(I)+1]; s1 += x1a + x1b; a1 = fma(qa, float4(x1a), a1); a1 = fma(qb, float4(x1b), a1); \
    }
    Q4_U2_STEP(qv.x, 0) Q4_U2_STEP(qv.y, 2) Q4_U2_STEP(qv.z, 4) Q4_U2_STEP(qv.w, 6)
    #undef Q4_U2_STEP
    float sc = float(sb.x), bi = float(sb.y);
    return float2(
        sc * ((a0.x + a0.y) + (a0.z + a0.w)) + bi * ((float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w))),
        sc * ((a1.x + a1.y) + (a1.z + a1.w)) + bi * ((float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)))
    );
}

// UNPACK-ONCE streaming M=3 Q4_g64 dot32: unpacks Q4 weights ONCE for ALL 3 tokens!
inline float3 dot32_q4_m3_uonce(
    uint4 qv, half2 sb,
    device const half4* xp0,
    device const half4* xp1,
    device const half4* xp2
) {
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f);
    half4  s0 = half4(0.0h),  s1 = half4(0.0h),  s2 = half4(0.0h);
    #define Q4_U3_STEP(W, I) { \
        ushort lo = ushort(W), hi = ushort((W) >> 16); \
        float4 qa = float4(lo & 0x000Fu, lo & 0x00F0u, lo & 0x0F00u, lo & 0xF000u) * kS; \
        float4 qb = float4(hi & 0x000Fu, hi & 0x00F0u, hi & 0x0F00u, hi & 0xF000u) * kS; \
        half4 x0a = xp0[I], x0b = xp0[(I)+1]; s0 += x0a + x0b; a0 = fma(qa, float4(x0a), a0); a0 = fma(qb, float4(x0b), a0); \
        half4 x1a = xp1[I], x1b = xp1[(I)+1]; s1 += x1a + x1b; a1 = fma(qa, float4(x1a), a1); a1 = fma(qb, float4(x1b), a1); \
        half4 x2a = xp2[I], x2b = xp2[(I)+1]; s2 += x2a + x2b; a2 = fma(qa, float4(x2a), a2); a2 = fma(qb, float4(x2b), a2); \
    }
    Q4_U3_STEP(qv.x, 0) Q4_U3_STEP(qv.y, 2) Q4_U3_STEP(qv.z, 4) Q4_U3_STEP(qv.w, 6)
    #undef Q4_U3_STEP
    float sc = float(sb.x), bi = float(sb.y);
    return float3(
        sc * ((a0.x + a0.y) + (a0.z + a0.w)) + bi * ((float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w))),
        sc * ((a1.x + a1.y) + (a1.z + a1.w)) + bi * ((float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w))),
        sc * ((a2.x + a2.y) + (a2.z + a2.w)) + bi * ((float(s2.x) + float(s2.y)) + (float(s2.z) + float(s2.w)))
    );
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

// Step 2 (M = 1): FUSED Split-K=8 hc_down [256, 8192] (ZERO loop, 256 thr/TG, dot32_q4_fm) + block_inject [4, 8192] in Wave 0!
// Dispatch 132 TGs x 256 thr when use_comb=1 (TGs 0..3 = W_inj in Wave 0, TGs 4..131 = hc_down), or 128 TGs x 256 thr when use_comb=0!
kernel void hc_down_splitk4_m1(
    device const uint4* W_q      [[buffer(0)]], // [256, 256] uint4
    device const half2* W_sb     [[buffer(1)]], // [256, 128] half2
    device const half4* H_norm   [[buffer(2)]], // [2048] half4 (= 8192 halfs)
    device half*        hc_mid   [[buffer(3)]], // [256] half
    device const uint4* W_inj    [[buffer(4)]], // [4, 1024] uint4 (read by tg_id < 4 when use_comb != 0)
    device float*       inj_w    [[buffer(5)]], // [4] float
    constant uint&      use_comb [[buffer(6)]], // 1 = attn/mlp HC (132 TGs), 0 = final HC (128 TGs)
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]], // 0..255 (8 simdgroups)
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (use_comb != 0u && tg_id < 4u) {
        uint o = tg_id;
        device const uint4* Hn_u4 = (device const uint4*)H_norm;
        float acc = 0.0f;
        for (uint i = tid; i < 1024u; i += 256u) {
            uint4 wv = W_inj[(size_t)o * 1024u + i];
            uint4 xv = Hn_u4[i];
            acc += dot(float4(as_type<half4>(wv.xy)), float4(as_type<half4>(xv.xy)))
                 + dot(float4(as_type<half4>(wv.zw)), float4(as_type<half4>(xv.zw)));
        }
        float s = simd_sum(acc);
        threadgroup float tg_s[8];
        if (lane == 0u) tg_s[sg_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = ((tg_s[0] + tg_s[1]) + (tg_s[2] + tg_s[3])) + ((tg_s[4] + tg_s[5]) + (tg_s[6] + tg_s[7]));
            inj_w[o] = 2.0f * fast_sigmoid(tot * 0.25f);
        }
        return;
    }
    uint row0 = (use_comb != 0u ? (tg_id - 4u) : tg_id) * 2u;
    if (row0 >= 256u) return;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    uint vi = tid;        // 0..255 -> 256 * 32 = 8192 in ONE step (ZERO loop!)
    uint si = vi >> 1;    // 0..127
    uint base4 = vi * 8u;
    half4 x0 = H_norm[base4 + 0u], x1 = H_norm[base4 + 1u], x2 = H_norm[base4 + 2u], x3 = H_norm[base4 + 3u];
    half4 x4 = H_norm[base4 + 4u], x5 = H_norm[base4 + 5u], x6 = H_norm[base4 + 6u], x7 = H_norm[base4 + 7u];
    float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
    float4 s0 = float4(x0)*kS, s1 = float4(x1)*kS, s2 = float4(x2)*kS, s3 = float4(x3)*kS;
    float4 s4 = float4(x4)*kS, s5 = float4(x5)*kS, s6 = float4(x6)*kS, s7 = float4(x7)*kS;
    float a0 = simd_sum(dot32_q4_fm(W_q[(size_t)(row0 + 0u) * 256u + vi], W_sb[(size_t)(row0 + 0u) * 128u + si], s0,s1,s2,s3,s4,s5,s6,s7, xs));
    float a1 = simd_sum(dot32_q4_fm(W_q[(size_t)(row0 + 1u) * 256u + vi], W_sb[(size_t)(row0 + 1u) * 128u + si], s0,s1,s2,s3,s4,s5,s6,s7, xs));
    threadgroup float p[8][2];
    if (lane == 0u) { p[sg_id][0] = a0; p[sg_id][1] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sum0 = ((p[0][0] + p[1][0]) + (p[2][0] + p[3][0])) + ((p[4][0] + p[5][0]) + (p[6][0] + p[7][0]));
        float sum1 = ((p[0][1] + p[1][1]) + (p[2][1] + p[3][1])) + ((p[4][1] + p[5][1]) + (p[6][1] + p[7][1]));
        hc_mid[row0 + 0u] = half(fast_silu(sum0 * 0.25f));
        hc_mid[row0 + 1u] = half(fast_silu(sum1 * 0.25f));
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

    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    device const half4* xp = (device const half4*)(hc_mid + (l8 << 5));
    half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
    float4 s0 = float4(x0)*kS, s1 = float4(x1)*kS, s2 = float4(x2)*kS, s3 = float4(x3)*kS;
    float4 s4 = float4(x4)*kS, s5 = float4(x5)*kS, s6 = float4(x6)*kS, s7 = float4(x7)*kS;

    uint si = l8 >> 1;
    size_t qb = (size_t)d * 32u + l8;
    size_t sb = (size_t)d * 16u + si;
    float u0 = simd8_sum(dot32_q4_fm(W_q[qb +  0u], W_sb[sb +  0u], s0,s1,s2,s3,s4,s5,s6,s7, xs));
    float u1 = simd8_sum(dot32_q4_fm(W_q[qb +  8u], W_sb[sb +  4u], s0,s1,s2,s3,s4,s5,s6,s7, xs));
    float u2 = simd8_sum(dot32_q4_fm(W_q[qb + 16u], W_sb[sb +  8u], s0,s1,s2,s3,s4,s5,s6,s7, xs));
    float u3 = simd8_sum(dot32_q4_fm(W_q[qb + 24u], W_sb[sb + 12u], s0,s1,s2,s3,s4,s5,s6,s7, xs));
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

// ULTRA-FAST ZERO-LOOP Split-K=8 M=2 hc_down (132 TGs x 256 thr) + FUSED Wave-0 W_inj (eliminates 80 hc_inject_small dispatches!)
kernel void hc_down_splitk4_m2(
    device const uint4* W_q      [[buffer(0)]],
    device const half2* W_sb     [[buffer(1)]],
    device const half4* H_norm   [[buffer(2)]], // [2, 2048] half4
    device half*        hc_mid   [[buffer(3)]], // [2, 256] half
    device const uint4* W_inj    [[buffer(4)]], // [4, 1024] uint4
    device float*       inj_w    [[buffer(5)]], // [2, 4] float
    constant uint&      use_comb [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]], // 0..255 (8 simdgroups)
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (use_comb != 0u && tg_id < 4u) {
        uint o = tg_id;
        device const uint4* Hn_u4 = (device const uint4*)H_norm;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint i = tid; i < 1024u; i += 256u) {
            uint4 wv = W_inj[(size_t)o * 1024u + i];
            float4 w0 = float4(as_type<half4>(wv.xy));
            float4 w1 = float4(as_type<half4>(wv.zw));
            uint4 xv0 = Hn_u4[i];
            acc0 += dot(w0, float4(as_type<half4>(xv0.xy))) + dot(w1, float4(as_type<half4>(xv0.zw)));
            uint4 xv1 = Hn_u4[1024u + i];
            acc1 += dot(w0, float4(as_type<half4>(xv1.xy))) + dot(w1, float4(as_type<half4>(xv1.zw)));
        }
        float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
        threadgroup float tg_s[8][2];
        if (lane == 0u) { tg_s[sg_id][0] = s0; tg_s[sg_id][1] = s1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t0 = ((tg_s[0][0]+tg_s[1][0])+(tg_s[2][0]+tg_s[3][0])) + ((tg_s[4][0]+tg_s[5][0])+(tg_s[6][0]+tg_s[7][0]));
            float t1 = ((tg_s[0][1]+tg_s[1][1])+(tg_s[2][1]+tg_s[3][1])) + ((tg_s[4][1]+tg_s[5][1])+(tg_s[6][1]+tg_s[7][1]));
            inj_w[0u + o] = 2.0f * fast_sigmoid(t0 * 0.25f);
            inj_w[4u + o] = 2.0f * fast_sigmoid(t1 * 0.25f);
        }
        return;
    }
    uint row0 = (use_comb != 0u ? (tg_id - 4u) : tg_id) * 2u;
    if (row0 >= 256u) return;
    uint vi = tid;
    uint si = vi >> 1;
    device const half4* xp0 = H_norm + vi * 8u;
    device const half4* xp1 = H_norm + 2048u + vi * 8u;

    float2 r0 = dot32_q4_m2_uonce(W_q[(size_t)(row0 + 0u) * 256u + vi], W_sb[(size_t)(row0 + 0u) * 128u + si], xp0, xp1);
    float2 r1 = dot32_q4_m2_uonce(W_q[(size_t)(row0 + 1u) * 256u + vi], W_sb[(size_t)(row0 + 1u) * 128u + si], xp0, xp1);
    float a0_0 = simd_sum(r0.x), a0_1 = simd_sum(r0.y);
    float a1_0 = simd_sum(r1.x), a1_1 = simd_sum(r1.y);

    threadgroup float p[8][4];
    if (lane == 0u) { p[sg_id][0]=a0_0; p[sg_id][1]=a1_0; p[sg_id][2]=a0_1; p[sg_id][3]=a1_1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float v0_0 = ((p[0][0]+p[1][0])+(p[2][0]+p[3][0])) + ((p[4][0]+p[5][0])+(p[6][0]+p[7][0]));
        float v1_0 = ((p[0][1]+p[1][1])+(p[2][1]+p[3][1])) + ((p[4][1]+p[5][1])+(p[6][1]+p[7][1]));
        float v0_1 = ((p[0][2]+p[1][2])+(p[2][2]+p[3][2])) + ((p[4][2]+p[5][2])+(p[6][2]+p[7][2]));
        float v1_1 = ((p[0][3]+p[1][3])+(p[2][3]+p[3][3])) + ((p[4][3]+p[5][3])+(p[6][3]+p[7][3]));
        hc_mid[0u   + row0 + 0u] = half(fast_silu(v0_0 * 0.25f));
        hc_mid[0u   + row0 + 1u] = half(fast_silu(v1_0 * 0.25f));
        hc_mid[256u + row0 + 0u] = half(fast_silu(v0_1 * 0.25f));
        hc_mid[256u + row0 + 1u] = half(fast_silu(v1_1 * 0.25f));
    }
}

// FAST ZERO-SPILL UNPACK-ONCE M=2 pre-interleaved hc_up_interleaved_m2 (128 TGs x 128 thr NSG=4!)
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
    device const half4* xp0 = (device const half4*)(hc_mid + (l8 << 5));
    device const half4* xp1 = (device const half4*)(hc_mid + 256u + (l8 << 5));

    uint si = l8 >> 1;
    size_t qb = (size_t)d * 32u + l8, sb = (size_t)d * 16u + si;
    float m0 = 0.0f, m1 = 0.0f;
    for (uint s = 0; s < 4u; s++) {
        float2 r = dot32_q4_m2_uonce(W_q[qb + s * 8u], W_sb[sb + s * 4u], xp0, xp1);
        float u0 = simd8_sum(r.x);
        float u1 = simd8_sum(r.y);
        if (l8 == 0u) {
            m0 += fast_sigmoid(u0) * float(H_norm[s * 2048u + d]);
            m1 += fast_sigmoid(u1) * float(H_norm[8192u + s * 2048u + d]);
        }
    }
    if (l8 == 0u) {
        mixed[d]         = half(0.25f * m0);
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

// Ultra-fast 64-weight/lane (1 full Q4_g64 group/lane!) ZERO-LOOP GEMV NR=4 NSG=2 for K=2048, N%4==0!
// Amortizes x load + float4*kS across 4 rows -> 372+ GB/s on lm_head, 330+ GB/s on lin_qkvz!
kernel void gemv_q4_g64_fm64_nr4(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  x    [[buffer(2)]],
    device float*       y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 4u;
    if (row0 >= N) return;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    device const half4* xp = (device const half4*)(x + (lane << 6));
    half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    half4 x8 = xp[8], x9 = xp[9], xa = xp[10], xb = xp[11];
    half4 xc = xp[12], xd = xp[13], xe = xp[14], xf = xp[15];
    float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7) + xsum8(x8,x9,xa,xb,xc,xd,xe,xf);
    float4 s0 = float4(x0)*kS, s1 = float4(x1)*kS, s2 = float4(x2)*kS, s3 = float4(x3)*kS;
    float4 s4 = float4(x4)*kS, s5 = float4(x5)*kS, s6 = float4(x6)*kS, s7 = float4(x7)*kS;
    float4 s8 = float4(x8)*kS, s9 = float4(x9)*kS, sa = float4(xa)*kS, sb_ = float4(xb)*kS;
    float4 sc = float4(xc)*kS, sd = float4(xd)*kS, se = float4(xe)*kS, sf = float4(xf)*kS;
    size_t qb = (size_t)row0 * 64u + lane * 2u;
    size_t sb = (size_t)row0 * 32u + lane;
    float a0 = simd_sum(dot64_q4_fm(W_q[qb +   0u], W_q[qb +   1u], W_sb[sb +  0u], s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    float a1 = simd_sum(dot64_q4_fm(W_q[qb +  64u], W_q[qb +  65u], W_sb[sb + 32u], s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    float a2 = simd_sum(dot64_q4_fm(W_q[qb + 128u], W_q[qb + 129u], W_sb[sb + 64u], s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    float a3 = simd_sum(dot64_q4_fm(W_q[qb + 192u], W_q[qb + 193u], W_sb[sb + 96u], s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    if (lane == 0u) *(device float4*)(y + row0) = float4(a0, a1, a2, a3);
}

// Ultra-fast 64-weight/lane (1 full Q4_g64 group/lane!) GEMV NR=2 NSG=2 for K=2048 shapes!
kernel void gemv_q4_g64_fm64_nr2(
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
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    float a0 = 0.0f, a1 = 0.0f;

    for (uint g = 0; g < k_grp64; g += 32u) {
        uint gi = g + lane;
        if (gi < k_grp64) {
            uint vi0 = gi * 2u;
            device const half4* xp = (device const half4*)(x + (gi << 6));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 x8 = xp[8], x9 = xp[9], xa = xp[10], xb = xp[11];
            half4 xc = xp[12], xd = xp[13], xe = xp[14], xf = xp[15];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7) + xsum8(x8,x9,xa,xb,xc,xd,xe,xf);
            float4 s0 = float4(x0)*kS, s1 = float4(x1)*kS, s2 = float4(x2)*kS, s3 = float4(x3)*kS;
            float4 s4 = float4(x4)*kS, s5 = float4(x5)*kS, s6 = float4(x6)*kS, s7 = float4(x7)*kS;
            float4 s8 = float4(x8)*kS, s9 = float4(x9)*kS, sa = float4(xa)*kS, sb_ = float4(xb)*kS;
            float4 sc = float4(xc)*kS, sd = float4(xd)*kS, se = float4(xe)*kS, sf = float4(xf)*kS;
            size_t qb0 = (size_t)row0 * k_vec32 + vi0;
            a0 += dot64_q4_fm(W_q[qb0], W_q[qb0 + 1u], W_sb[(size_t)row0 * k_grp64 + gi],
                              s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs);
            if (row0 + 1u < N) {
                size_t qb1 = (size_t)(row0 + 1u) * k_vec32 + vi0;
                a1 += dot64_q4_fm(W_q[qb1], W_q[qb1 + 1u], W_sb[(size_t)(row0 + 1u) * k_grp64 + gi],
                                  s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs);
            }
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        y[row0] = a0;
        if (row0 + 1u < N) y[row0 + 1u] = a1;
    }
}

// Winning NR=2, NSG=2 GEMV for general K with shift-free fastmask!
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
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    float a0 = 0.0f, a1 = 0.0f;

    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            device const half4* xp = (device const half4*)(x + (vi << 5));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            float4 s0 = float4(x0)*kS, s1 = float4(x1)*kS, s2 = float4(x2)*kS, s3 = float4(x3)*kS;
            float4 s4 = float4(x4)*kS, s5 = float4(x5)*kS, s6 = float4(x6)*kS, s7 = float4(x7)*kS;
            uint si = vi >> 1;
            a0 += dot32_q4_fm(W_q[(size_t)row0 * k_vec32 + vi], W_sb[(size_t)row0 * k_grp64 + si], s0,s1,s2,s3,s4,s5,s6,s7, xs);
            if (row0 + 1u < N)
                a1 += dot32_q4_fm(W_q[(size_t)(row0 + 1u) * k_vec32 + vi], W_sb[(size_t)(row0 + 1u) * k_grp64 + si], s0,s1,s2,s3,s4,s5,s6,s7, xs);
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        y[row0] = a0;
        if (row0 + 1u < N) y[row0 + 1u] = a1;
    }
}

// Winning NR=4, NSG=2 GEMV with shift-free fastmask!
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
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            device const half4* xp = (device const half4*)(x + (vi << 5));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            float4 s0 = float4(x0)*kS, s1 = float4(x1)*kS, s2 = float4(x2)*kS, s3 = float4(x3)*kS;
            float4 s4 = float4(x4)*kS, s5 = float4(x5)*kS, s6 = float4(x6)*kS, s7 = float4(x7)*kS;
            uint si = vi >> 1;
            if (row0 + 0u < N) a0 += dot32_q4_fm(W_q[(size_t)(row0 + 0u) * k_vec32 + vi], W_sb[(size_t)(row0 + 0u) * k_grp64 + si], s0,s1,s2,s3,s4,s5,s6,s7, xs);
            if (row0 + 1u < N) a1 += dot32_q4_fm(W_q[(size_t)(row0 + 1u) * k_vec32 + vi], W_sb[(size_t)(row0 + 1u) * k_grp64 + si], s0,s1,s2,s3,s4,s5,s6,s7, xs);
            if (row0 + 2u < N) a2 += dot32_q4_fm(W_q[(size_t)(row0 + 2u) * k_vec32 + vi], W_sb[(size_t)(row0 + 2u) * k_grp64 + si], s0,s1,s2,s3,s4,s5,s6,s7, xs);
            if (row0 + 3u < N) a3 += dot32_q4_fm(W_q[(size_t)(row0 + 3u) * k_vec32 + vi], W_sb[(size_t)(row0 + 3u) * k_grp64 + si], s0,s1,s2,s3,s4,s5,s6,s7, xs);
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

// Ultra-fast ZERO-LOOP Split-K=2 in-TG out_proj [2048, 4096] + FUSED HC inject (1024 TGs x 64 thr, dot64_q4_fm!)
// Beats old fm32 NR2 NSG2 (512x64) by 1.76x on cold DRAM!
kernel void out_proj_sk2_nr2_fm64_hc_inject(
    device const uint4* W_q   [[buffer(0)]],
    device const half2* W_sb  [[buffer(1)]],
    device const half*  x     [[buffer(2)]],
    device float*       H     [[buffer(3)]],
    device const float* inj_w [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],   // 0..1023
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..1
    uint lane  [[thread_index_in_simdgroup]],      // 0..31
    uint tid   [[thread_index_in_threadgroup]]     // 0..63 -> 64 groups of 64 = 4096!
) {
    uint row0 = tg_id * 2u;
    uint gi   = tid;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    device const half4* xp = (device const half4*)(x + (gi << 6));
    half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    half4 x8 = xp[8], x9 = xp[9], xa = xp[10], xb = xp[11];
    half4 xc = xp[12], xd = xp[13], xe = xp[14], xf = xp[15];
    float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7) + xsum8(x8,x9,xa,xb,xc,xd,xe,xf);
    float4 s0 = float4(x0)*kS, s1 = float4(x1)*kS, s2 = float4(x2)*kS, s3 = float4(x3)*kS;
    float4 s4 = float4(x4)*kS, s5 = float4(x5)*kS, s6 = float4(x6)*kS, s7 = float4(x7)*kS;
    float4 s8 = float4(x8)*kS, s9 = float4(x9)*kS, sa = float4(xa)*kS, sb_ = float4(xb)*kS;
    float4 sc = float4(xc)*kS, sd = float4(xd)*kS, se = float4(xe)*kS, sf = float4(xf)*kS;
    size_t qb0 = (size_t)(row0 + 0u) * 128u + gi * 2u;
    size_t qb1 = (size_t)(row0 + 1u) * 128u + gi * 2u;
    float a0 = simd_sum(dot64_q4_fm(W_q[qb0], W_q[qb0 + 1u], W_sb[(size_t)(row0 + 0u) * 64u + gi], s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    float a1 = simd_sum(dot64_q4_fm(W_q[qb1], W_q[qb1 + 1u], W_sb[(size_t)(row0 + 1u) * 64u + gi], s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    threadgroup float p[2][2];
    if (lane == 0u) { p[sg_id][0] = a0; p[sg_id][1] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 v = float2(p[0][0] + p[1][0], p[0][1] + p[1][1]);
        *(device float2*)(H +    0u + row0) += v * inj_w[0];
        *(device float2*)(H + 2048u + row0) += v * inj_w[1];
        *(device float2*)(H + 4096u + row0) += v * inj_w[2];
        *(device float2*)(H + 6144u + row0) += v * inj_w[3];
    }
}

// Decode GEMV NR=2 + FUSED HC Residual Injection with shift-free fastmask (general K fallback)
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
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    float a0 = 0.0f, a1 = 0.0f;

    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            device const half4* xp = (device const half4*)(x + (vi << 5));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            float4 s0 = float4(x0)*kS, s1 = float4(x1)*kS, s2 = float4(x2)*kS, s3 = float4(x3)*kS;
            float4 s4 = float4(x4)*kS, s5 = float4(x5)*kS, s6 = float4(x6)*kS, s7 = float4(x7)*kS;
            uint si = vi >> 1;
            a0 += dot32_q4_fm(W_q[(size_t)(row0 + 0u) * k_vec32 + vi], W_sb[(size_t)(row0 + 0u) * k_grp64 + si], s0,s1,s2,s3,s4,s5,s6,s7, xs);
            a1 += dot32_q4_fm(W_q[(size_t)(row0 + 1u) * k_vec32 + vi], W_sb[(size_t)(row0 + 1u) * k_grp64 + si], s0,s1,s2,s3,s4,s5,s6,s7, xs);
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

// HARDWARE-LIMIT UNPACK-ONCE M=2 GEMV NR=4 NSG=2 (runtime K -> ZERO spill, 345.9 GB/s lm_head, 311 GB/s lin_qkvz!)
kernel void gemv_q4_g64_uonce_nr4_m2(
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
    uint kv = K >> 5, kg = K >> 6;
    float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f), a3 = float2(0.0f);
    for (uint g = 0; g < kv; g += 32u) {
        uint vi = g + lane;
        if (vi < kv) {
            uint si = vi >> 1;
            device const half4* xp0 = (device const half4*)(x +     (vi << 5));
            device const half4* xp1 = (device const half4*)(x + K + (vi << 5));
            a0 += dot32_q4_m2_uonce(W_q[(size_t)(row0 + 0u) * kv + vi], W_sb[(size_t)(row0 + 0u) * kg + si], xp0, xp1);
            a1 += dot32_q4_m2_uonce(W_q[(size_t)(row0 + 1u) * kv + vi], W_sb[(size_t)(row0 + 1u) * kg + si], xp0, xp1);
            a2 += dot32_q4_m2_uonce(W_q[(size_t)(row0 + 2u) * kv + vi], W_sb[(size_t)(row0 + 2u) * kg + si], xp0, xp1);
            a3 += dot32_q4_m2_uonce(W_q[(size_t)(row0 + 3u) * kv + vi], W_sb[(size_t)(row0 + 3u) * kg + si], xp0, xp1);
        }
    }
    float4 c0 = float4(simd_sum(a0.x), simd_sum(a1.x), simd_sum(a2.x), simd_sum(a3.x));
    float4 c1 = float4(simd_sum(a0.y), simd_sum(a1.y), simd_sum(a2.y), simd_sum(a3.y));
    if (lane == 0u) {
        *(device float4*)(y + row0)     = c0;
        *(device float4*)(y + N + row0) = c1;
    }
}

// UNPACK-ONCE M=3 GEMV NR=2 NSG=2 (runtime K -> ZERO spill, 1.52 ms lm_head M=3, 2.39 ms 30x lin_qkvz M=3!)
kernel void gemv_q4_g64_uonce_nr2_m3(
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
    uint kv = K >> 5, kg = K >> 6;
    float3 a0 = float3(0.0f), a1 = float3(0.0f);
    for (uint g = 0; g < kv; g += 32u) {
        uint vi = g + lane;
        if (vi < kv) {
            uint si = vi >> 1;
            device const half4* xp0 = (device const half4*)(x +          (vi << 5));
            device const half4* xp1 = (device const half4*)(x +      K + (vi << 5));
            device const half4* xp2 = (device const half4*)(x + 2u * K + (vi << 5));
            a0 += dot32_q4_m3_uonce(W_q[(size_t)(row0 + 0u) * kv + vi], W_sb[(size_t)(row0 + 0u) * kg + si], xp0, xp1, xp2);
            if (has1) a1 += dot32_q4_m3_uonce(W_q[(size_t)(row0 + 1u) * kv + vi], W_sb[(size_t)(row0 + 1u) * kg + si], xp0, xp1, xp2);
        }
    }
    float r00 = simd_sum(a0.x), r01 = simd_sum(a0.y), r02 = simd_sum(a0.z);
    float r10 = simd_sum(a1.x), r11 = simd_sum(a1.y), r12 = simd_sum(a1.z);
    if (lane == 0u) {
        y[row0] = r00; y[N + row0] = r01; y[2u * N + row0] = r02;
        if (has1) { y[row0 + 1u] = r10; y[N + row0 + 1u] = r11; y[2u * N + row0 + 1u] = r12; }
    }
}

// HARDWARE-LIMIT UNPACK-ONCE Split-K=4 in-TG M=2 out_proj [2048, 4096] + FUSED HC inject (512 TGs x 128 thr -> 0.789 ms for 40L!)
kernel void out_proj_sk4_nr4_m2_hc_inject(
    device const uint4* W_q   [[buffer(0)]],
    device const half2* W_sb  [[buffer(1)]],
    device const half*  x     [[buffer(2)]], // [2, 4096]
    device float*       H     [[buffer(3)]], // [2, 8192]
    device const float* inj_w [[buffer(4)]], // [2, 4]
    uint tg_id [[threadgroup_position_in_grid]],   // 0..511
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..3
    uint lane  [[thread_index_in_simdgroup]],      // 0..31
    uint tid   [[thread_index_in_threadgroup]]     // 0..127 -> 128 x 32 = 4096!
) {
    uint row0 = tg_id * 4u;
    uint si = tid >> 1;
    device const half4* xp0 = (device const half4*)(x +         (tid << 5));
    device const half4* xp1 = (device const half4*)(x + 4096u + (tid << 5));
    float2 a0 = dot32_q4_m2_uonce(W_q[(size_t)(row0 + 0u) * 128u + tid], W_sb[(size_t)(row0 + 0u) * 64u + si], xp0, xp1);
    float2 a1 = dot32_q4_m2_uonce(W_q[(size_t)(row0 + 1u) * 128u + tid], W_sb[(size_t)(row0 + 1u) * 64u + si], xp0, xp1);
    float2 a2 = dot32_q4_m2_uonce(W_q[(size_t)(row0 + 2u) * 128u + tid], W_sb[(size_t)(row0 + 2u) * 64u + si], xp0, xp1);
    float2 a3 = dot32_q4_m2_uonce(W_q[(size_t)(row0 + 3u) * 128u + tid], W_sb[(size_t)(row0 + 3u) * 64u + si], xp0, xp1);
    threadgroup float p[4][8];
    float s00 = simd_sum(a0.x), s01 = simd_sum(a0.y), s10 = simd_sum(a1.x), s11 = simd_sum(a1.y);
    float s20 = simd_sum(a2.x), s21 = simd_sum(a2.y), s30 = simd_sum(a3.x), s31 = simd_sum(a3.y);
    if (lane == 0u) {
        p[sg_id][0] = s00; p[sg_id][1] = s10; p[sg_id][2] = s20; p[sg_id][3] = s30;
        p[sg_id][4] = s01; p[sg_id][5] = s11; p[sg_id][6] = s21; p[sg_id][7] = s31;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float4 v0 = float4((p[0][0]+p[1][0])+(p[2][0]+p[3][0]), (p[0][1]+p[1][1])+(p[2][1]+p[3][1]),
                           (p[0][2]+p[1][2])+(p[2][2]+p[3][2]), (p[0][3]+p[1][3])+(p[2][3]+p[3][3]));
        float4 v1 = float4((p[0][4]+p[1][4])+(p[2][4]+p[3][4]), (p[0][5]+p[1][5])+(p[2][5]+p[3][5]),
                           (p[0][6]+p[1][6])+(p[2][6]+p[3][6]), (p[0][7]+p[1][7])+(p[2][7]+p[3][7]));
        *(device float4*)(H +         0u + row0) += v0 * inj_w[0];
        *(device float4*)(H +      2048u + row0) += v0 * inj_w[1];
        *(device float4*)(H +      4096u + row0) += v0 * inj_w[2];
        *(device float4*)(H +      6144u + row0) += v0 * inj_w[3];
        *(device float4*)(H + 8192u + 0u + row0) += v1 * inj_w[4];
        *(device float4*)(H + 8192u+2048u+ row0) += v1 * inj_w[5];
        *(device float4*)(H + 8192u+4096u+ row0) += v1 * inj_w[6];
        *(device float4*)(H + 8192u+6144u+ row0) += v1 * inj_w[7];
    }
}

// UNPACK-ONCE Split-K=4 in-TG M=3 out_proj [2048, 4096] + FUSED HC inject (1024 TGs x 128 thr -> 1.20 ms for 40L!)
kernel void out_proj_sk4_nr2_m3_hc_inject(
    device const uint4* W_q   [[buffer(0)]],
    device const half2* W_sb  [[buffer(1)]],
    device const half*  x     [[buffer(2)]], // [3, 4096]
    device float*       H     [[buffer(3)]], // [3, 8192]
    device const float* inj_w [[buffer(4)]], // [3, 4]
    uint tg_id [[threadgroup_position_in_grid]],   // 0..1023
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..3
    uint lane  [[thread_index_in_simdgroup]],      // 0..31
    uint tid   [[thread_index_in_threadgroup]]     // 0..127
) {
    uint row0 = tg_id * 2u;
    uint si = tid >> 1;
    device const half4* xp0 = (device const half4*)(x +         (tid << 5));
    device const half4* xp1 = (device const half4*)(x + 4096u + (tid << 5));
    device const half4* xp2 = (device const half4*)(x + 8192u + (tid << 5));
    float3 a0 = dot32_q4_m3_uonce(W_q[(size_t)(row0 + 0u) * 128u + tid], W_sb[(size_t)(row0 + 0u) * 64u + si], xp0, xp1, xp2);
    float3 a1 = dot32_q4_m3_uonce(W_q[(size_t)(row0 + 1u) * 128u + tid], W_sb[(size_t)(row0 + 1u) * 64u + si], xp0, xp1, xp2);
    threadgroup float p[4][6];
    float s00 = simd_sum(a0.x), s01 = simd_sum(a0.y), s02 = simd_sum(a0.z);
    float s10 = simd_sum(a1.x), s11 = simd_sum(a1.y), s12 = simd_sum(a1.z);
    if (lane == 0u) {
        p[sg_id][0] = s00; p[sg_id][1] = s10;
        p[sg_id][2] = s01; p[sg_id][3] = s11;
        p[sg_id][4] = s02; p[sg_id][5] = s12;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint t = 0; t < 3u; t++) {
            float2 v = float2((p[0][t*2]+p[1][t*2])+(p[2][t*2]+p[3][t*2]),
                              (p[0][t*2+1]+p[1][t*2+1])+(p[2][t*2+1]+p[3][t*2+1]));
            size_t hb = (size_t)t * 8192u + row0, ib = (size_t)t * 4u;
            *(device float2*)(H + hb +    0u) += v * inj_w[ib + 0u];
            *(device float2*)(H + hb + 2048u) += v * inj_w[ib + 1u];
            *(device float2*)(H + hb + 4096u) += v * inj_w[ib + 2u];
            *(device float2*)(H + hb + 6144u) += v * inj_w[ib + 3u];
        }
    }
}

// ULTRA-LOW-REGISTER ZERO-SPILL M=2 Q4_g64 GEMV (NR=2, NSG=2 -> general K fallback)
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

// Ultra-fast M=1 Split-K=4 in-TG FP16 in_ab [64, 2048] (64 TGs x 128 thr, dispatched in Wave 0 BEFORE lin_qkvz!)
kernel void linear_in_ab_f16_m1_sk4(
    device const uint4* W_ab [[buffer(0)]], // [64, 256] uint4
    device const uint4* x    [[buffer(1)]], // [256] uint4
    device float*       ab   [[buffer(2)]], // [64]
    uint row   [[threadgroup_position_in_grid]],   // 0..63
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..3
    uint lane  [[thread_index_in_simdgroup]],      // 0..31
    uint tid   [[thread_index_in_threadgroup]]     // 0..127
) {
    uint i0 = sg_id * 64u + lane;
    uint i1 = i0 + 32u;
    uint4 wa = W_ab[(size_t)row * 256u + i0], wb = W_ab[(size_t)row * 256u + i1];
    uint4 xa = x[i0], xb = x[i1];
    float a = simd_sum(dot(float4(as_type<half4>(wa.xy)), float4(as_type<half4>(xa.xy)))
                     + dot(float4(as_type<half4>(wa.zw)), float4(as_type<half4>(xa.zw)))
                     + dot(float4(as_type<half4>(wb.xy)), float4(as_type<half4>(xb.xy)))
                     + dot(float4(as_type<half4>(wb.zw)), float4(as_type<half4>(xb.zw))));
    threadgroup float p[4];
    if (lane == 0u) p[sg_id] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) ab[row] = (p[0] + p[1]) + (p[2] + p[3]);
}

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
            float c, s;
            qwen4_rope_sincos(pos, hd, c, s);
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
            float c, s;
            qwen4_rope_sincos(pos, hd, c, s);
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
                float c, s;
                qwen4_rope_sincos(pos, hd, c, s);
                out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
            }
            idx_q_out[(size_t)t * 512u + h * 128u + tid] = out_v;
        }
    } else if (task == 22u) {
        if (tid < 128u) idx_k_raw[(size_t)(pos & kIdxRawRingMask) * 128u + tid] = qkv_idx[base + 9728u + tid];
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
    float km = 0.25f * (idx_k_raw[(size_t)((p0 + 0u) & kIdxRawRingMask) * 128u + tid] +
                        idx_k_raw[(size_t)((p0 + 1u) & kIdxRawRingMask) * 128u + tid] +
                        idx_k_raw[(size_t)((p0 + 2u) & kIdxRawRingMask) * 128u + tid] +
                        idx_k_raw[(size_t)((p0 + 3u) & kIdxRawRingMask) * 128u + tid]);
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
        float c, s;
        qwen4_rope_sincos(p0, hd, c, s);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint filled = atomic_load_explicit(&cnt_gt, memory_order_relaxed);
    if (filled < 512u) {
        for (uint k = filled + tid; k < 512u; k += 256u) {
            topk_groups[(size_t)t * 512u + k] = (int)(max_g - 1u - (k - filled));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 9-stage Bitonic Sort (reuses scores[0..511] -> 0 extra TG mem, ~1.5 us):
    // Eliminates atomic-order jitter for 100% deterministic attention + ascending KV locality!
    threadgroup uint* tk = (threadgroup uint*)scores;
    tk[tid]        = (uint)topk_groups[(size_t)t * 512u + tid];
    tk[tid + 256u] = (uint)topk_groups[(size_t)t * 512u + tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2u; k <= 512u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint low_mask = j - 1u;
            uint idx0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
            uint idx1 = idx0 | j;
            uint a = tk[idx0];
            uint b = tk[idx1];
            bool asc = ((idx0 & k) == 0u);
            if (asc ? (a > b) : (a < b)) {
                tk[idx0] = b;
                tk[idx1] = a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    topk_groups[(size_t)t * 512u + tid]        = (int)tk[tid];
    topk_groups[(size_t)t * 512u + tid + 256u] = (int)tk[tid + 256u];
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
    for (uint j = 0; j < 8u; j++) ls += exp(v[j] - gm);
    float inv_gs = 1.0f / simd_sum(ls);

    float pw[8];
    int   pi[8];
    for (uint k = 0; k < 8u; k++) {
        float bm = -1e38f;
        uint  bj = 0u;
        for (uint j = 0; j < 8u; j++) {
            if (v[j] > bm) { bm = v[j]; bj = j; }
        }
        float sm = simd_max(bm);
        uint cand = (bm == sm) ? (bj * 32u + lane) : 999u;
        uint bi = simd_min(cand);
        pw[k] = exp(sm - gm) * inv_gs;
        pi[k] = (int)bi;
        if ((bi & 31u) == lane) v[bi >> 5] = -1e38f;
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

// High-occupancy M=1 MoE Router (257 TGs x 128 thr, NR=1, Split-K=4 in-TG, 100% deterministic, runs CONCURRENTLY with moe_shared_gu_m1!)
kernel void moe_router_sk4_m1(
    device const uint4* router_w [[buffer(0)]], // [257, 256] uint4
    device const uint4* x        [[buffer(1)]], // [256] uint4
    device float*       logits   [[buffer(2)]], // [257]
    uint r0    [[threadgroup_position_in_grid]],   // 0..256
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..3
    uint lane  [[thread_index_in_simdgroup]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    if (r0 >= 257u) return;
    uint i0 = sg_id * 64u + lane;
    uint i1 = i0 + 32u;
    uint4 xa = x[i0], xb = x[i1];
    size_t b0 = (size_t)r0 * 256u;
    uint4 wa = router_w[b0 + i0], wb = router_w[b0 + i1];
    float a0 = simd_sum(dot(float4(as_type<half4>(wa.xy)), float4(as_type<half4>(xa.xy)))
                      + dot(float4(as_type<half4>(wa.zw)), float4(as_type<half4>(xa.zw)))
                      + dot(float4(as_type<half4>(wb.xy)), float4(as_type<half4>(xb.xy)))
                      + dot(float4(as_type<half4>(wb.zw)), float4(as_type<half4>(xb.zw))));
    threadgroup float p[4];
    if (lane == 0u) p[sg_id] = a0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) logits[r0] = (p[0] + p[1]) + (p[2] + p[3]);
}

// High-occupancy M=2 MoE Router (257 TGs x 128 thr, NR=1, Split-K=4 in-TG, reads router_w ONCE for both tokens!)
kernel void moe_router_sk4_m2(
    device const uint4* router_w [[buffer(0)]], // [257, 256] uint4
    device const uint4* x        [[buffer(1)]], // [2, 256] uint4
    device float*       logits   [[buffer(2)]], // [2, 257]
    uint r0    [[threadgroup_position_in_grid]],   // 0..256
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..3
    uint lane  [[thread_index_in_simdgroup]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    if (r0 >= 257u) return;
    uint i0 = sg_id * 64u + lane;
    uint i1 = i0 + 32u;
    size_t b0 = (size_t)r0 * 256u;
    uint4 wa = router_w[b0 + i0], wb = router_w[b0 + i1];
    float4 w0 = float4(as_type<half4>(wa.xy)), w1 = float4(as_type<half4>(wa.zw));
    float4 w2 = float4(as_type<half4>(wb.xy)), w3 = float4(as_type<half4>(wb.zw));
    uint4 xa0 = x[i0], xb0 = x[i1];
    float a0 = simd_sum(dot(w0, float4(as_type<half4>(xa0.xy))) + dot(w1, float4(as_type<half4>(xa0.zw)))
                      + dot(w2, float4(as_type<half4>(xb0.xy))) + dot(w3, float4(as_type<half4>(xb0.zw))));
    uint4 xa1 = x[256u + i0], xb1 = x[256u + i1];
    float a1 = simd_sum(dot(w0, float4(as_type<half4>(xa1.xy))) + dot(w1, float4(as_type<half4>(xa1.zw)))
                      + dot(w2, float4(as_type<half4>(xb1.xy))) + dot(w3, float4(as_type<half4>(xb1.zw))));
    threadgroup float p[4][2];
    if (lane == 0u) { p[sg_id][0] = a0; p[sg_id][1] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        logits[0u   + r0] = (p[0][0] + p[1][0]) + (p[2][0] + p[3][0]);
        logits[257u + r0] = (p[0][1] + p[1][1]) + (p[2][1] + p[3][1]);
    }
}

// Shared Expert #256 Gate+Up+SiLU 64w/lane NP=1 (256 TGs x 64 thr -> runs CONCURRENTLY with moe_router_sk4_m1!)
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
    uint gi  = lane;
    uint vi0 = gi * 2u;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    device const half4* xp = (device const half4*)(x + (gi << 6));
    half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    half4 x8 = xp[8], x9 = xp[9], xa = xp[10], xb = xp[11];
    half4 xc = xp[12], xd = xp[13], xe = xp[14], xf = xp[15];
    float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7) + xsum8(x8,x9,xa,xb,xc,xd,xe,xf);
    float4 s0 = float4(x0)*kS, s1 = float4(x1)*kS, s2 = float4(x2)*kS, s3 = float4(x3)*kS;
    float4 s4 = float4(x4)*kS, s5 = float4(x5)*kS, s6 = float4(x6)*kS, s7 = float4(x7)*kS;
    float4 s8 = float4(x8)*kS, s9 = float4(x9)*kS, sa = float4(xa)*kS, sb_ = float4(xb)*kS;
    float4 sc = float4(xc)*kS, sd = float4(xd)*kS, se = float4(xe)*kS, sf = float4(xf)*kS;
    size_t qg = eq_base + (size_t)(row + 0u) * 64u + vi0;
    size_t qu = eq_base + (size_t)(row + 1u) * 64u + vi0;
    float g = simd_sum(dot64_q4_fm(W_q[qg], W_q[qg + 1u], W_sb[esb_base + (size_t)(row + 0u) * 32u + gi],
                                   s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    float u = simd_sum(dot64_q4_fm(W_q[qu], W_q[qu + 1u], W_sb[esb_base + (size_t)(row + 1u) * 32u + gi],
                                   s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    if (lane == 0u) mid[8u * 512u + r] = half(clamp(fast_silu(g) * u, -65500.0f, 65500.0f));
}

// PURE ZERO-TG-MEM M=1 MoE Gate+Up+SiLU 64w/lane (NP=1, NSG=2 -> 256x8 TGs x 64 thr!)
kernel void moe_gate_up_silu_m1(
    device const uint4* W_q     [[buffer(0)]],
    device const half2* W_sb    [[buffer(1)]],
    device const half*  x       [[buffer(2)]],
    device const int*   top_ids [[buffer(3)]],
    device half*        mid     [[buffer(4)]], // [9, 512]
    uint2 tg_id [[threadgroup_position_in_grid]], // x: pair_tile(0..255), y: slot(0..7)
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint n_sg   [[simdgroups_per_threadgroup]]
) {
    uint slot = tg_id.y;
    uint r    = tg_id.x * n_sg + sg_id; // pair 0..511
    if (slot >= 8u || r >= 512u) return;

    uint e = (uint)top_ids[slot];
    size_t eq_base  = (size_t)e * 1024u * 64u;
    size_t esb_base = (size_t)e * 1024u * 32u;
    uint row = r * 2u;
    uint gi  = lane;
    uint vi0 = gi * 2u;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    device const half4* xp = (device const half4*)(x + (gi << 6));
    half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    half4 x8 = xp[8], x9 = xp[9], xa = xp[10], xb = xp[11];
    half4 xc = xp[12], xd = xp[13], xe = xp[14], xf = xp[15];
    float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7) + xsum8(x8,x9,xa,xb,xc,xd,xe,xf);
    float4 s0 = float4(x0)*kS, s1 = float4(x1)*kS, s2 = float4(x2)*kS, s3 = float4(x3)*kS;
    float4 s4 = float4(x4)*kS, s5 = float4(x5)*kS, s6 = float4(x6)*kS, s7 = float4(x7)*kS;
    float4 s8 = float4(x8)*kS, s9 = float4(x9)*kS, sa = float4(xa)*kS, sb_ = float4(xb)*kS;
    float4 sc = float4(xc)*kS, sd = float4(xd)*kS, se = float4(xe)*kS, sf = float4(xf)*kS;
    size_t qg = eq_base + (size_t)(row + 0u) * 64u + vi0;
    size_t qu = eq_base + (size_t)(row + 1u) * 64u + vi0;
    float g = simd_sum(dot64_q4_fm(W_q[qg], W_q[qg + 1u], W_sb[esb_base + (size_t)(row + 0u) * 32u + gi],
                                   s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    float u = simd_sum(dot64_q4_fm(W_q[qu], W_q[qu + 1u], W_sb[esb_base + (size_t)(row + 1u) * 32u + gi],
                                   s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    if (lane == 0u) mid[slot * 512u + r] = half(clamp(fast_silu(g) * u, -65500.0f, 65500.0f));
}

// PURE ZERO-TG-MEM NP=2 (4 rows/SG!) M=1 MoE Gate+Up+SiLU 64w/lane (128x8 TGs x 64 thr -> 340+ GB/s!)
kernel void moe_gate_up_silu_np2_m1(
    device const uint4* W_q     [[buffer(0)]],
    device const half2* W_sb    [[buffer(1)]],
    device const half*  x       [[buffer(2)]],
    device const int*   top_ids [[buffer(3)]],
    device half*        mid     [[buffer(4)]], // [9, 512]
    uint2 tg_id [[threadgroup_position_in_grid]], // x: pair_tile(0..127), y: slot(0..7)
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint n_sg   [[simdgroups_per_threadgroup]]
) {
    uint slot = tg_id.y;
    uint r0   = (tg_id.x * n_sg + sg_id) * 2u; // 2 pairs: r0, r0+1
    if (slot >= 8u || r0 >= 512u) return;

    uint e = (uint)top_ids[slot];
    size_t eq_base  = (size_t)e * 1024u * 64u;
    size_t esb_base = (size_t)e * 1024u * 32u;
    uint row = r0 * 2u;
    uint gi  = lane;
    uint vi0 = gi * 2u;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    device const half4* xp = (device const half4*)(x + (gi << 6));
    half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    half4 x8 = xp[8], x9 = xp[9], xa = xp[10], xb = xp[11];
    half4 xc = xp[12], xd = xp[13], xe = xp[14], xf = xp[15];
    float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7) + xsum8(x8,x9,xa,xb,xc,xd,xe,xf);
    float4 s0 = float4(x0)*kS, s1 = float4(x1)*kS, s2 = float4(x2)*kS, s3 = float4(x3)*kS;
    float4 s4 = float4(x4)*kS, s5 = float4(x5)*kS, s6 = float4(x6)*kS, s7 = float4(x7)*kS;
    float4 s8 = float4(x8)*kS, s9 = float4(x9)*kS, sa = float4(xa)*kS, sb_ = float4(xb)*kS;
    float4 sc = float4(xc)*kS, sd = float4(xd)*kS, se = float4(xe)*kS, sf = float4(xf)*kS;
    size_t qg = eq_base + (size_t)row * 64u + vi0;
    size_t sb = esb_base + (size_t)row * 32u + gi;
    float g0 = simd_sum(dot64_q4_fm(W_q[qg +   0u], W_q[qg +   1u], W_sb[sb +  0u], s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    float u0 = simd_sum(dot64_q4_fm(W_q[qg +  64u], W_q[qg +  65u], W_sb[sb + 32u], s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    float g1 = simd_sum(dot64_q4_fm(W_q[qg + 128u], W_q[qg + 129u], W_sb[sb + 64u], s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    float u1 = simd_sum(dot64_q4_fm(W_q[qg + 192u], W_q[qg + 193u], W_sb[sb + 96u], s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,sa,sb_,sc,sd,se,sf, xs));
    if (lane == 0u) {
        mid[slot * 512u + r0 + 0u] = half(clamp(fast_silu(g0) * u0, -65500.0f, 65500.0f));
        mid[slot * 512u + r0 + 1u] = half(clamp(fast_silu(g1) * u1, -65500.0f, 65500.0f));
    }
}

// Winning M=1 MoE Down + Weighted Reduce + HC Inject:
// IN-TG SPLIT-3SG 8-lane 64w/lane (512 TGs x 96 thr -> 3 SGs process 3 experts each in parallel! ZERO atomics, ZERO scratch!)
kernel void moe_down_reduce_hc_m1(
    device const uint4* W_q     [[buffer(0)]], // [257, 2048, 16] uint4
    device const half2* W_sb    [[buffer(1)]], // [257, 2048, 8]  half2
    device const half*  mid     [[buffer(2)]], // [9, 512] half
    device const int*   top_ids [[buffer(3)]], // [9]
    device const float* top_w   [[buffer(4)]], // [9]
    device float*       H       [[buffer(5)]], // [8192]
    device const float* inj_w   [[buffer(6)]], // [4]
    uint tg_id [[threadgroup_position_in_grid]],   // 0..511
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..2 (3 experts per SG!)
    uint lane  [[thread_index_in_simdgroup]]       // 0..31
) {
    uint sub = lane >> 3;  // 0..3
    uint l8  = lane & 7u;  // 0..7 (8 groups of 64 = 512!)
    uint row = tg_id * 4u + sub;
    if (row >= 2048u) return;

    uint vi0 = l8 * 2u;
    float tot = 0.0f;
    uint s0 = sg_id * 3u;

    for (uint k = 0; k < 3u; k++) {
        uint slot = s0 + k;
        uint e  = (uint)top_ids[slot];
        float w = top_w[slot];
        device const half4* xp = (device const half4*)(mid + slot * 512u + (l8 << 6));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 x8 = xp[8], x9 = xp[9], xa = xp[10], xb = xp[11];
        half4 xc = xp[12], xd = xp[13], xe = xp[14], xf = xp[15];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7) + xsum8(x8,x9,xa,xb,xc,xd,xe,xf);
        size_t eb_q  = ((size_t)e * 2048u + row) * 16u + vi0;
        size_t eb_sb = ((size_t)e * 2048u + row) * 8u  + l8;
        tot = fma(w, dot64_q4_halfx_fm(W_q[eb_q], W_q[eb_q + 1u], W_sb[eb_sb],
                                       x0,x1,x2,x3,x4,x5,x6,x7,x8,x9,xa,xb,xc,xd,xe,xf, xs), tot);
    }
    tot = simd8_sum(tot);
    threadgroup float p[3][4];
    if (l8 == 0u) p[sg_id][sub] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && l8 == 0u) {
        float sum = (p[0][sub] + p[1][sub]) + p[2][sub];
        H[0u    + row] += sum * inj_w[0];
        H[2048u + row] += sum * inj_w[1];
        H[4096u + row] += sum * inj_w[2];
        H[6144u + row] += sum * inj_w[3];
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

// FUSED 1-TG (256 thr = 8 SGs): Top-8 Softmax + DedupGroup builder for M=2..8!
// Eliminates 40 moe_router_topk dispatches + 40 Metal barriers per MTP verify step!
kernel void moe_router_topk_dedup_small(
    device const float* logits   [[buffer(0)]], // [M, 257]
    device int*         top_ids  [[buffer(1)]], // [M, 9]
    device float*       top_w    [[buffer(2)]], // [M, 9]
    device DedupGroup*  groups   [[buffer(3)]], // [72]
    device uint*        n_groups [[buffer(4)]], // [1]
    constant uint&      M        [[buffer(5)]], // 2..8
    uint tid   [[thread_index_in_threadgroup]], // 0..255
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..7
    uint lane  [[thread_index_in_simdgroup]]       // 0..31
) {
    threadgroup int ids_sh[72];
    threadgroup atomic_uint n_grp;
    if (tid == 0u) atomic_store_explicit(&n_grp, 0u, memory_order_relaxed);

    if (sg_id < M) {
        device const float* lg = logits + (size_t)sg_id * 257u;
        float v[8];
        float lm = -1e38f;
        for (uint j = 0; j < 8u; j++) {
            float x = lg[j * 32u + lane];
            v[j] = x;
            lm = max(lm, x);
        }
        float gm = simd_max(lm);
        float ls = 0.0f;
        for (uint j = 0; j < 8u; j++) ls += exp(v[j] - gm);
        float inv_gs = 1.0f / simd_sum(ls);
        float pw[8];
        int   pi[8];
        for (uint k = 0; k < 8u; k++) {
            float bm = -1e38f; uint bj = 0u;
            for (uint j = 0; j < 8u; j++) if (v[j] > bm) { bm = v[j]; bj = j; }
            float sm = simd_max(bm);
            uint bi = simd_min((bm == sm) ? (bj * 32u + lane) : 999u);
            pw[k] = exp(sm - gm) * inv_gs;
            pi[k] = (int)bi;
            if ((bi & 31u) == lane) v[bi >> 5] = -1e38f;
        }
        if (lane == 0u) {
            size_t ob = (size_t)sg_id * 9u;
            float inv_w = 1.0f / ((pw[0]+pw[1]+pw[2]+pw[3]) + (pw[4]+pw[5]+pw[6]+pw[7]));
            for (uint k = 0; k < 8u; k++) {
                top_ids[ob + k] = pi[k];
                top_w[ob + k]   = pw[k] * inv_w;
                ids_sh[ob + k]  = pi[k];
            }
            top_ids[ob + 8u] = 256;
            top_w[ob + 8u]   = fast_sigmoid(lg[256u]);
            ids_sh[ob + 8u]  = 256;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = M * 9u;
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
    if (tid == 0u) n_groups[0] = min(atomic_load_explicit(&n_grp, memory_order_relaxed), 72u);
}

// ULTRA-FAST ZERO-SPILL ZERO-LOOP 64w/lane Deduplicated small-batch Gate+Up+SiLU!
// Single low-register dot64_q4_halfx_fm path (~35 regs total -> ZERO register spill, reads W_q & W_sb ONCE!)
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
    uint gi  = lane;
    uint vi0 = gi * 2u;
    size_t qg_off = eq_base + (size_t)(row + 0u) * 64u + vi0;
    size_t qu_off = eq_base + (size_t)(row + 1u) * 64u + vi0;
    size_t sg_off = esb_base + (size_t)(row + 0u) * 32u + gi;
    size_t su_off = esb_base + (size_t)(row + 1u) * 32u + gi;

    uint4 qga = W_q[qg_off], qgb = W_q[qg_off + 1u]; half2 sg = W_sb[sg_off];
    uint4 qua = W_q[qu_off], qub = W_q[qu_off + 1u]; half2 su = W_sb[su_off];
    for (uint k = 0; k < cnt; k++) {
        uint tok = grp.tok_slot[k] >> 4;
        uint sl  = grp.tok_slot[k] & 15u;
        device const half4* xp = (device const half4*)(x + (size_t)tok * 2048u + (gi << 6));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 x8=xp[8],x9=xp[9],xa=xp[10],xb=xp[11],xc=xp[12],xd=xp[13],xe=xp[14],xf=xp[15];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7) + xsum8(x8,x9,xa,xb,xc,xd,xe,xf);
        float gv = simd_sum(dot64_q4_halfx_fm(qga, qgb, sg, x0,x1,x2,x3,x4,x5,x6,x7,x8,x9,xa,xb,xc,xd,xe,xf, xs));
        float uv = simd_sum(dot64_q4_halfx_fm(qua, qub, su, x0,x1,x2,x3,x4,x5,x6,x7,x8,x9,xa,xb,xc,xd,xe,xf, xs));
        if (lane == 0u) mid[((size_t)tok * 9u + sl) * 512u + r] = half(clamp(fast_silu(gv) * uv, -65500.0f, 65500.0f));
    }
}

// ULTRA-FAST 8-lane 64w/lane Deduplicated small-batch Down (256 x M*9 TGs x 64 thr -> reads W_q & W_sb ONCE!)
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
    uint sub = lane >> 3;  // 0..3
    uint l8  = lane & 7u;  // 0..7 (8 groups of 64 = 512!)
    uint row = (tg_id.x * n_sg + sg_id) * 4u + sub;
    if (row >= 2048u) return;

    uint e = grp.expert_id;
    uint cnt = grp.count;
    size_t eb_q  = ((size_t)e * 2048u + row) * 16u + l8 * 2u;
    size_t eb_sb = ((size_t)e * 2048u + row) * 8u  + l8;
    uint4 q0 = W_q[eb_q], q1 = W_q[eb_q + 1u];
    half2 sb = W_sb[eb_sb];

    for (uint k = 0; k < cnt; k++) {
        uint tok = grp.tok_slot[k] >> 4;
        uint sl  = grp.tok_slot[k] & 15u;
        float w  = top_w[(size_t)tok * 9u + sl];
        device const half4* xp = (device const half4*)(mid + ((size_t)tok * 9u + sl) * 512u + (l8 << 6));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 x8=xp[8],x9=xp[9],xa=xp[10],xb=xp[11],xc=xp[12],xd=xp[13],xe=xp[14],xf=xp[15];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7) + xsum8(x8,x9,xa,xb,xc,xd,xe,xf);
        float d = simd8_sum(dot64_q4_halfx_fm(q0, q1, sb, x0,x1,x2,x3,x4,x5,x6,x7,x8,x9,xa,xb,xc,xd,xe,xf, xs));
        if (l8 == 0u) slot_out[((size_t)tok * 9u + sl) * 2048u + row] = d * w;
    }
}

// Shared Expert #256 M=2 Gate+Up+SiLU (128 TGs x 64 thr, UNPACK-ONCE dot32_q4_m2_uonce!)
// Runs CONCURRENTLY with moe_router_topk_dedup_small -> hides 40 topk+dedup barriers 100% FREE!
kernel void moe_shared_gu_m2(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  x    [[buffer(2)]], // [2, 2048]
    device half*        mid  [[buffer(3)]], // writes [0, 8, 512] and [1, 8, 512]
    constant uint&      K    [[buffer(4)]], // 2048 (runtime -> zero unroll spill!)
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint r0 = (tg_id * n_sg + sg_id) * 2u;
    if (r0 >= 512u) return;
    uint kv = K >> 5, kg = K >> 6;
    size_t eq_base  = 256ULL * 1024u * kv;
    size_t esb_base = 256ULL * 1024u * kg;
    uint row = r0 * 2u;
    float2 g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint g = 0; g < kv; g += 32u) {
        uint vi = g + lane, si = vi >> 1;
        device const half4* xp0 = (device const half4*)(x +     (vi << 5));
        device const half4* xp1 = (device const half4*)(x + K + (vi << 5));
        size_t qb = eq_base + (size_t)row * kv + vi;
        size_t sb = esb_base + (size_t)row * kg + si;
        g0 += dot32_q4_m2_uonce(W_q[qb + 0u * kv], W_sb[sb + 0u * kg], xp0, xp1);
        u0 += dot32_q4_m2_uonce(W_q[qb + 1u * kv], W_sb[sb + 1u * kg], xp0, xp1);
        g1 += dot32_q4_m2_uonce(W_q[qb + 2u * kv], W_sb[sb + 2u * kg], xp0, xp1);
        u1 += dot32_q4_m2_uonce(W_q[qb + 3u * kv], W_sb[sb + 3u * kg], xp0, xp1);
    }
    float g00=simd_sum(g0.x),u00=simd_sum(u0.x),g10=simd_sum(g1.x),u10=simd_sum(u1.x);
    float g01=simd_sum(g0.y),u01=simd_sum(u0.y),g11=simd_sum(g1.y),u11=simd_sum(u1.y);
    if (lane == 0u) {
        mid[(0u * 9u + 8u) * 512u + r0 + 0u] = half(clamp(fast_silu(g00) * u00, -65500.0f, 65500.0f));
        mid[(0u * 9u + 8u) * 512u + r0 + 1u] = half(clamp(fast_silu(g10) * u10, -65500.0f, 65500.0f));
        mid[(1u * 9u + 8u) * 512u + r0 + 0u] = half(clamp(fast_silu(g01) * u01, -65500.0f, 65500.0f));
        mid[(1u * 9u + 8u) * 512u + r0 + 1u] = half(clamp(fast_silu(g11) * u11, -65500.0f, 65500.0f));
    }
}

// HARDWARE-LIMIT M=2 Deduplicated Gate+Up+SiLU (NP=2 -> 128 x max_g TGs x 64 thr, runtime-K dot32!)
// cnt==1 shares float4*kS across 4 rows (g0,u0,g1,u1); cnt==2 unpacks W_q ONCE for BOTH tokens!
// Skips e==256 (already computed concurrently with topk+dedup by moe_shared_gu_m2!)
kernel void moe_gu_dedup_m2(
    device const uint4*      W_q      [[buffer(0)]],
    device const half2*      W_sb     [[buffer(1)]],
    device const half*       x        [[buffer(2)]],
    device const DedupGroup* groups   [[buffer(3)]],
    device const uint*       n_groups [[buffer(4)]],
    device half*             mid      [[buffer(5)]],
    constant uint&           K        [[buffer(6)]], // 2048 (runtime -> prevents LLVM unroll spill!)
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint n_sg   [[simdgroups_per_threadgroup]]
) {
    if (tg_id.y >= n_groups[0]) return;
    DedupGroup grp = groups[tg_id.y];
    uint e = grp.expert_id;
    if (e == 256u) return; // Already computed concurrently by moe_shared_gu_m2!
    uint r0 = (tg_id.x * n_sg + sg_id) * 2u; // 2 pairs: r0, r0+1 (4 rows: g0,u0,g1,u1)
    if (r0 >= 512u) return;

    uint cnt = grp.count;
    uint kv = K >> 5, kg = K >> 6;
    size_t eq_base  = (size_t)e * 1024u * kv;
    size_t esb_base = (size_t)e * 1024u * kg;
    uint row = r0 * 2u;

    if (cnt == 1u) {
        uint tok = grp.tok_slot[0] >> 4;
        uint sl  = grp.tok_slot[0] & 15u;
        const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (uint g = 0; g < kv; g += 32u) {
            uint vi = g + lane;
            uint si = vi >> 1;
            device const half4* xp = (device const half4*)(x + (size_t)tok * K + (vi << 5));
            half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            float4 s0=float4(x0)*kS,s1=float4(x1)*kS,s2=float4(x2)*kS,s3=float4(x3)*kS;
            float4 s4=float4(x4)*kS,s5=float4(x5)*kS,s6=float4(x6)*kS,s7=float4(x7)*kS;
            size_t qb = eq_base + (size_t)row * kv + vi;
            size_t sb = esb_base + (size_t)row * kg + si;
            g0 += dot32_q4_fm(W_q[qb + 0u * kv], W_sb[sb + 0u * kg], s0,s1,s2,s3,s4,s5,s6,s7, xs);
            u0 += dot32_q4_fm(W_q[qb + 1u * kv], W_sb[sb + 1u * kg], s0,s1,s2,s3,s4,s5,s6,s7, xs);
            g1 += dot32_q4_fm(W_q[qb + 2u * kv], W_sb[sb + 2u * kg], s0,s1,s2,s3,s4,s5,s6,s7, xs);
            u1 += dot32_q4_fm(W_q[qb + 3u * kv], W_sb[sb + 3u * kg], s0,s1,s2,s3,s4,s5,s6,s7, xs);
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0u) {
            size_t ob = ((size_t)tok * 9u + sl) * 512u + r0;
            mid[ob + 0u] = half(clamp(fast_silu(g0) * u0, -65500.0f, 65500.0f));
            mid[ob + 1u] = half(clamp(fast_silu(g1) * u1, -65500.0f, 65500.0f));
        }
    } else {
        uint tok0 = grp.tok_slot[0] >> 4, sl0 = grp.tok_slot[0] & 15u;
        uint tok1 = grp.tok_slot[1] >> 4, sl1 = grp.tok_slot[1] & 15u;
        float2 g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (uint g = 0; g < kv; g += 32u) {
            uint vi = g + lane;
            uint si = vi >> 1;
            device const half4* xp0 = (device const half4*)(x + (size_t)tok0 * K + (vi << 5));
            device const half4* xp1 = (device const half4*)(x + (size_t)tok1 * K + (vi << 5));
            size_t qb = eq_base + (size_t)row * kv + vi;
            size_t sb = esb_base + (size_t)row * kg + si;
            g0 += dot32_q4_m2_uonce(W_q[qb + 0u * kv], W_sb[sb + 0u * kg], xp0, xp1);
            u0 += dot32_q4_m2_uonce(W_q[qb + 1u * kv], W_sb[sb + 1u * kg], xp0, xp1);
            g1 += dot32_q4_m2_uonce(W_q[qb + 2u * kv], W_sb[sb + 2u * kg], xp0, xp1);
            u1 += dot32_q4_m2_uonce(W_q[qb + 3u * kv], W_sb[sb + 3u * kg], xp0, xp1);
        }
        float g00=simd_sum(g0.x),u00=simd_sum(u0.x),g10=simd_sum(g1.x),u10=simd_sum(u1.x);
        float g01=simd_sum(g0.y),u01=simd_sum(u0.y),g11=simd_sum(g1.y),u11=simd_sum(u1.y);
        if (lane == 0u) {
            size_t ob0 = ((size_t)tok0 * 9u + sl0) * 512u + r0;
            size_t ob1 = ((size_t)tok1 * 9u + sl1) * 512u + r0;
            mid[ob0 + 0u] = half(clamp(fast_silu(g00) * u00, -65500.0f, 65500.0f));
            mid[ob0 + 1u] = half(clamp(fast_silu(g10) * u10, -65500.0f, 65500.0f));
            mid[ob1 + 0u] = half(clamp(fast_silu(g01) * u01, -65500.0f, 65500.0f));
            mid[ob1 + 1u] = half(clamp(fast_silu(g11) * u11, -65500.0f, 65500.0f));
        }
    }
}

// HARDWARE-LIMIT ZERO-LOOP 16-lane M=2 Deduplicated Down (256 x max_g TGs x 64 thr -> NR=2 per half-SG!)
// 16 lanes x 32 weights = 512 -> ZERO loop! cnt==1 shares float4*kS across 2 rows; cnt==2 unpacks W_q ONCE!
kernel void moe_dn_dedup_m2(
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
    uint sub  = lane >> 4;  // 0..1
    uint l16  = lane & 15u; // 0..15 (16 x 32 = 512!)
    uint row0 = ((tg_id.x * n_sg + sg_id) * 2u + sub) * 2u; // 2 rows per half-SG -> 8 rows/TG!
    if (row0 >= 2048u) return;

    uint e = grp.expert_id;
    uint cnt = grp.count;
    size_t qb0 = ((size_t)e * 2048u + row0) * 16u + l16;
    size_t sb0 = ((size_t)e * 2048u + row0) * 8u  + (l16 >> 1);

    if (cnt == 1u) {
        uint tok = grp.tok_slot[0] >> 4;
        uint sl  = grp.tok_slot[0] & 15u;
        float w  = top_w[(size_t)tok * 9u + sl];
        const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
        device const half4* xp = (device const half4*)(mid + ((size_t)tok * 9u + sl) * 512u + (l16 << 5));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
        float4 s0=float4(x0)*kS,s1=float4(x1)*kS,s2=float4(x2)*kS,s3=float4(x3)*kS;
        float4 s4=float4(x4)*kS,s5=float4(x5)*kS,s6=float4(x6)*kS,s7=float4(x7)*kS;
        float d0 = simd16_sum(dot32_q4_fm(W_q[qb0 +  0u], W_sb[sb0 + 0u], s0,s1,s2,s3,s4,s5,s6,s7, xs));
        float d1 = simd16_sum(dot32_q4_fm(W_q[qb0 + 16u], W_sb[sb0 + 8u], s0,s1,s2,s3,s4,s5,s6,s7, xs));
        if (l16 == 0u) {
            size_t ob = ((size_t)tok * 9u + sl) * 2048u + row0;
            slot_out[ob + 0u] = d0 * w;
            slot_out[ob + 1u] = d1 * w;
        }
    } else {
        uint tok0 = grp.tok_slot[0] >> 4, sl0 = grp.tok_slot[0] & 15u;
        uint tok1 = grp.tok_slot[1] >> 4, sl1 = grp.tok_slot[1] & 15u;
        float w0  = top_w[(size_t)tok0 * 9u + sl0];
        float w1  = top_w[(size_t)tok1 * 9u + sl1];
        device const half4* xp0 = (device const half4*)(mid + ((size_t)tok0 * 9u + sl0) * 512u + (l16 << 5));
        device const half4* xp1 = (device const half4*)(mid + ((size_t)tok1 * 9u + sl1) * 512u + (l16 << 5));
        float2 r0 = dot32_q4_m2_uonce(W_q[qb0 +  0u], W_sb[sb0 + 0u], xp0, xp1);
        float2 r1 = dot32_q4_m2_uonce(W_q[qb0 + 16u], W_sb[sb0 + 8u], xp0, xp1);
        float d00 = simd16_sum(r0.x), d01 = simd16_sum(r0.y);
        float d10 = simd16_sum(r1.x), d11 = simd16_sum(r1.y);
        if (l16 == 0u) {
            size_t ob0 = ((size_t)tok0 * 9u + sl0) * 2048u + row0;
            size_t ob1 = ((size_t)tok1 * 9u + sl1) * 2048u + row0;
            slot_out[ob0 + 0u] = d00 * w0; slot_out[ob0 + 1u] = d10 * w0;
            slot_out[ob1 + 0u] = d01 * w1; slot_out[ob1 + 1u] = d11 * w1;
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

// 10A. GPU-side Q4 PLE N-gram lookup (16 x M TGs x 64 threads -> reads 1 KB/tok, overlaps embed_hc_init!)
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
    uint2 tg_id [[threadgroup_position_in_grid]],  // x: h(0..15), y: t(0..M-1)
    uint  tid   [[thread_index_in_threadgroup]]    // b: 0..63
) {
    if (ctrl->abort != 0) return;
    uint h = tg_id.x;
    uint t = tg_id.y;
    if (h >= 16u || tid >= 64u) return;

    uint p = pos_start + t + 2u;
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
    size_t dst = (size_t)t * 2048u + h * 128u + tid * 2u;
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

// FUSED 1-TG-per-head M=1 DeltaNet (Conv1D + SiLU + L2Norm + BF16 State Update + RMSNormGated)
// 32 TGs x 1024 threads (32 SGs/TG -> 1 SG per 4 state rows, ZERO loop, ZERO deltanet_norm_gated dispatch, ZERO 30 barriers!)
kernel void dn_conv_step_fused_1tg_m1_pipe(
    device const float*      qkvz         [[buffer(0)]],
    device const float*      conv_w       [[buffer(1)]],
    device const float*      conv_st_in   [[buffer(2)]],
    device float*            conv_st_out  [[buffer(3)]],
    device const float*      ab           [[buffer(4)]],
    device const float*      neg_exp_A    [[buffer(5)]],
    device const float*      dt_bias      [[buffer(6)]],
    device dn_state_t*       S            [[buffer(7)]],
    device const float*      norm_w       [[buffer(8)]],
    device half*             core_out     [[buffer(9)]],
    device const DecodeCtrl* ctrl         [[buffer(10)]],
    uint h     [[threadgroup_position_in_grid]], // 0..31 (32 heads)
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..31
    uint lane  [[thread_index_in_simdgroup]], // 0..31
    uint tid   [[thread_index_in_threadgroup]], // 0..1023
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    if (ctrl->abort != 0) return;
    uint kh = h >> 1;
    threadgroup float4 tg_q[32];
    threadgroup float4 tg_k[32];
    threadgroup float  tg_v[128];
    threadgroup float  tg_out[128];

    if (sg_id == 0u) {
        uint qc = kh * 128u + lane * 4u;
        float4 xq  = *(device const float4*)(qkvz + qc);
        float4 qs0 = *(device const float4*)(conv_st_in + 0u     + qc);
        float4 qs1 = *(device const float4*)(conv_st_in + 8192u  + qc);
        float4 qs2 = *(device const float4*)(conv_st_in + 16384u + qc);
        float4 yq;
        yq.x = qs0.x*conv_w[(qc+0)*4+0] + qs1.x*conv_w[(qc+0)*4+1] + qs2.x*conv_w[(qc+0)*4+2] + xq.x*conv_w[(qc+0)*4+3];
        yq.y = qs0.y*conv_w[(qc+1)*4+0] + qs1.y*conv_w[(qc+1)*4+1] + qs2.y*conv_w[(qc+1)*4+2] + xq.y*conv_w[(qc+1)*4+3];
        yq.z = qs0.z*conv_w[(qc+2)*4+0] + qs1.z*conv_w[(qc+2)*4+1] + qs2.z*conv_w[(qc+2)*4+2] + xq.z*conv_w[(qc+2)*4+3];
        yq.w = qs0.w*conv_w[(qc+3)*4+0] + qs1.w*conv_w[(qc+3)*4+1] + qs2.w*conv_w[(qc+3)*4+2] + xq.w*conv_w[(qc+3)*4+3];
        float4 qv = float4(fast_silu(yq.x), fast_silu(yq.y), fast_silu(yq.z), fast_silu(yq.w));
        if ((h & 1u) == 0u) {
            *(device float4*)(conv_st_out + 0u     + qc) = qs1;
            *(device float4*)(conv_st_out + 8192u  + qc) = qs2;
            *(device float4*)(conv_st_out + 16384u + qc) = xq;
        }
        tg_q[lane] = qv * (rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * rsqrt(128.0f));
    } else if (sg_id == 1u) {
        uint kc = 2048u + kh * 128u + lane * 4u;
        float4 xk  = *(device const float4*)(qkvz + kc);
        float4 ks0 = *(device const float4*)(conv_st_in + 0u     + kc);
        float4 ks1 = *(device const float4*)(conv_st_in + 8192u  + kc);
        float4 ks2 = *(device const float4*)(conv_st_in + 16384u + kc);
        float4 yk;
        yk.x = ks0.x*conv_w[(kc+0)*4+0] + ks1.x*conv_w[(kc+0)*4+1] + ks2.x*conv_w[(kc+0)*4+2] + xk.x*conv_w[(kc+0)*4+3];
        yk.y = ks0.y*conv_w[(kc+1)*4+0] + ks1.y*conv_w[(kc+1)*4+1] + ks2.y*conv_w[(kc+1)*4+2] + xk.y*conv_w[(kc+1)*4+3];
        yk.z = ks0.z*conv_w[(kc+2)*4+0] + ks1.z*conv_w[(kc+2)*4+1] + ks2.z*conv_w[(kc+2)*4+2] + xk.z*conv_w[(kc+2)*4+3];
        yk.w = ks0.w*conv_w[(kc+3)*4+0] + ks1.w*conv_w[(kc+3)*4+1] + ks2.w*conv_w[(kc+3)*4+2] + xk.w*conv_w[(kc+3)*4+3];
        float4 kv = float4(fast_silu(yk.x), fast_silu(yk.y), fast_silu(yk.z), fast_silu(yk.w));
        if ((h & 1u) == 0u) {
            *(device float4*)(conv_st_out + 0u     + kc) = ks1;
            *(device float4*)(conv_st_out + 8192u  + kc) = ks2;
            *(device float4*)(conv_st_out + 16384u + kc) = xk;
        }
        tg_k[lane] = kv * rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
    } else if (sg_id == 2u) {
        uint vc = 4096u + h * 128u + lane * 4u;
        float4 xv  = *(device const float4*)(qkvz + vc);
        float4 vs0 = *(device const float4*)(conv_st_in + 0u     + vc);
        float4 vs1 = *(device const float4*)(conv_st_in + 8192u  + vc);
        float4 vs2 = *(device const float4*)(conv_st_in + 16384u + vc);
        float4 yv;
        yv.x = vs0.x*conv_w[(vc+0)*4+0] + vs1.x*conv_w[(vc+0)*4+1] + vs2.x*conv_w[(vc+0)*4+2] + xv.x*conv_w[(vc+0)*4+3];
        yv.y = vs0.y*conv_w[(vc+1)*4+0] + vs1.y*conv_w[(vc+1)*4+1] + vs2.y*conv_w[(vc+1)*4+2] + xv.y*conv_w[(vc+1)*4+3];
        yv.z = vs0.z*conv_w[(vc+2)*4+0] + vs1.z*conv_w[(vc+2)*4+1] + vs2.z*conv_w[(vc+2)*4+2] + xv.z*conv_w[(vc+2)*4+3];
        yv.w = vs0.w*conv_w[(vc+3)*4+0] + vs1.w*conv_w[(vc+3)*4+1] + vs2.w*conv_w[(vc+3)*4+2] + xv.w*conv_w[(vc+3)*4+3];
        *(threadgroup float4*)(tg_v + lane * 4u) = float4(fast_silu(yv.x), fast_silu(yv.y), fast_silu(yv.z), fast_silu(yv.w));
        *(device float4*)(conv_st_out + 0u     + vc) = vs1;
        *(device float4*)(conv_st_out + 8192u  + vc) = vs2;
        *(device float4*)(conv_st_out + 16384u + vc) = xv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float decay = exp(neg_exp_A[h] * fast_softplus(ab[h] + dt_bias[h]));
    float beta  = fast_sigmoid(ab[32u + h]);

#if DELTANET_STATE_MODE == 2
    // 16-byte coalesced uint4 (8x BF16) loads/stores: 16 lanes/row -> 2 rows/SG, half register pressure!
    uint half_sg = lane >> 4;
    uint l16     = lane & 15u;
    float4 q0 = tg_q[l16 * 2u], q1 = tg_q[l16 * 2u + 1u];
    float4 k0 = tg_k[l16 * 2u], k1 = tg_k[l16 * 2u + 1u];
    device uint4* sp = (device uint4*)(S + (size_t)h * 128u * 128u);
    for (uint j = sg_id * 2u + half_sg; j < 128u; j += n_sg * 2u) {
        uint4 raw = sp[j * 16u + l16];
        float4 sa = dn_load4(as_type<ushort4>(raw.xy)) * decay;
        float4 sb = dn_load4(as_type<ushort4>(raw.zw)) * decay;
        float d = simd16_sum(dot(sa, k0) + dot(sb, k1));
        float scale = (tg_v[j] - d) * beta;
        sa = fma(k0, float4(scale), sa);
        sb = fma(k1, float4(scale), sb);
        sp[j * 16u + l16] = uint4(as_type<uint2>(dn_store4(sa)), as_type<uint2>(dn_store4(sb)));
        float o = simd16_sum(dot(sa, q0) + dot(sb, q1));
        if (l16 == 0u) tg_out[j] = o;
    }
#else
    float4 qv = tg_q[lane];
    float4 kv = tg_k[lane];
    device dn_state4_t* sp = (device dn_state4_t*)(S + (size_t)h * 128u * 128u);
    for (uint j0 = sg_id * 4u; j0 < 128u; j0 += n_sg * 4u) {
        float4 vv = *(threadgroup float4*)(tg_v + j0);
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
        if (lane == 0u) *(threadgroup float4*)(tg_out + j0) = float4(o0, o1, o2, o3);
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sg_s[4];
    float ov = 0.0f;
    if (tid < 128u) {
        ov = tg_out[tid];
        float s2 = simd_sum(ov * ov);
        if (lane == 0u) sg_s[sg_id] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        float inv = rsqrt((sg_s[0] + sg_s[1] + sg_s[2] + sg_s[3]) / 128.0f + 1e-6f);
        float z = qkvz[8192u + h * 128u + tid];
        core_out[h * 128u + tid] = half(ov * inv * norm_w[tid] * fast_sigmoid(z));
    }
}

// FUSED 1-TG-per-head M=2 DeltaNet (Conv1D + SiLU + L2Norm + 2-Step uint4 BF16 State Update + Snap0 + RMSNormGated)
// Reads 2 MB S ONCE from DRAM -> steps tok 0 (saves snap[0] if save_snap!=0) -> steps tok 1 in registers -> writes S!
// Eliminates 60 dispatches + 60 barriers + 50% snapshot writes -> 3.5x faster M=2 DeltaNet + 100% BF16 parity with M=1!
kernel void dn_conv_step_fused_1tg_m2_snap(
    device const float*  qkvz          [[buffer(0)]], // [2, 12288]
    device const float*  conv_w        [[buffer(1)]], // [8192, 4]
    device const float*  conv_st_in    [[buffer(2)]], // [3, 8192]
    device float*        conv_st_out   [[buffer(3)]], // [3, 8192] (alt buffer -> swapped!)
    device float*        conv_st_snap0 [[buffer(4)]], // [3, 8192] (slot 0 snapshot after tok 0!)
    device const float*  ab            [[buffer(5)]], // [2, 64]
    device const float*  neg_exp_A     [[buffer(6)]], // [32]
    device const float*  dt_bias       [[buffer(7)]], // [32]
    device dn_state_t*   S             [[buffer(8)]], // [32, 128, 128]
    device dn_state_t*   S_snap0       [[buffer(9)]], // [32, 128, 128] (slot 0 snapshot after tok 0!)
    device const float*  norm_w        [[buffer(10)]], // [128]
    device half*         core_out      [[buffer(11)]], // [2, 4096]
    constant uint&       save_snap     [[buffer(12)]], // 1 -> write snap0, 0 -> skip snap0
    uint h     [[threadgroup_position_in_grid]],   // 0..31
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..31
    uint lane  [[thread_index_in_simdgroup]],      // 0..31
    uint tid   [[thread_index_in_threadgroup]],    // 0..1023
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint kh = h >> 1;
    threadgroup float4 tg_q[2][32];
    threadgroup float4 tg_k[2][32];
    threadgroup float  tg_v[2][128];
    threadgroup float  tg_out[2][128];

    if (sg_id == 0u) {
        uint qc = kh * 128u + lane * 4u;
        float4 xq0 = *(device const float4*)(qkvz +          qc);
        float4 xq1 = *(device const float4*)(qkvz + 12288u + qc);
        float4 qs0 = *(device const float4*)(conv_st_in + 0u     + qc);
        float4 qs1 = *(device const float4*)(conv_st_in + 8192u  + qc);
        float4 qs2 = *(device const float4*)(conv_st_in + 16384u + qc);
        float4 w0 = float4(conv_w[(qc+0)*4+0], conv_w[(qc+1)*4+0], conv_w[(qc+2)*4+0], conv_w[(qc+3)*4+0]);
        float4 w1 = float4(conv_w[(qc+0)*4+1], conv_w[(qc+1)*4+1], conv_w[(qc+2)*4+1], conv_w[(qc+3)*4+1]);
        float4 w2 = float4(conv_w[(qc+0)*4+2], conv_w[(qc+1)*4+2], conv_w[(qc+2)*4+2], conv_w[(qc+3)*4+2]);
        float4 w3 = float4(conv_w[(qc+0)*4+3], conv_w[(qc+1)*4+3], conv_w[(qc+2)*4+3], conv_w[(qc+3)*4+3]);
        float4 y0 = qs0 * w0 + qs1 * w1 + qs2 * w2 + xq0 * w3;
        float4 y1 = qs1 * w0 + qs2 * w1 + xq0 * w2 + xq1 * w3;
        float4 qv0 = float4(fast_silu(y0.x), fast_silu(y0.y), fast_silu(y0.z), fast_silu(y0.w));
        float4 qv1 = float4(fast_silu(y1.x), fast_silu(y1.y), fast_silu(y1.z), fast_silu(y1.w));
        if ((h & 1u) == 0u) {
            if (save_snap != 0u) {
                *(device float4*)(conv_st_snap0 + 0u     + qc) = qs1;
                *(device float4*)(conv_st_snap0 + 8192u  + qc) = qs2;
                *(device float4*)(conv_st_snap0 + 16384u + qc) = xq0;
            }
            *(device float4*)(conv_st_out + 0u     + qc) = qs2;
            *(device float4*)(conv_st_out + 8192u  + qc) = xq0;
            *(device float4*)(conv_st_out + 16384u + qc) = xq1;
        }
        tg_q[0][lane] = qv0 * (rsqrt(simd_sum(dot(qv0, qv0)) + 1e-6f) * rsqrt(128.0f));
        tg_q[1][lane] = qv1 * (rsqrt(simd_sum(dot(qv1, qv1)) + 1e-6f) * rsqrt(128.0f));
    } else if (sg_id == 1u) {
        uint kc = 2048u + kh * 128u + lane * 4u;
        float4 xk0 = *(device const float4*)(qkvz +          kc);
        float4 xk1 = *(device const float4*)(qkvz + 12288u + kc);
        float4 ks0 = *(device const float4*)(conv_st_in + 0u     + kc);
        float4 ks1 = *(device const float4*)(conv_st_in + 8192u  + kc);
        float4 ks2 = *(device const float4*)(conv_st_in + 16384u + kc);
        float4 w0 = float4(conv_w[(kc+0)*4+0], conv_w[(kc+1)*4+0], conv_w[(kc+2)*4+0], conv_w[(kc+3)*4+0]);
        float4 w1 = float4(conv_w[(kc+0)*4+1], conv_w[(kc+1)*4+1], conv_w[(kc+2)*4+1], conv_w[(kc+3)*4+1]);
        float4 w2 = float4(conv_w[(kc+0)*4+2], conv_w[(kc+1)*4+2], conv_w[(kc+2)*4+2], conv_w[(kc+3)*4+2]);
        float4 w3 = float4(conv_w[(kc+0)*4+3], conv_w[(kc+1)*4+3], conv_w[(kc+2)*4+3], conv_w[(kc+3)*4+3]);
        float4 y0 = ks0 * w0 + ks1 * w1 + ks2 * w2 + xk0 * w3;
        float4 y1 = ks1 * w0 + ks2 * w1 + xk0 * w2 + xk1 * w3;
        float4 kv0 = float4(fast_silu(y0.x), fast_silu(y0.y), fast_silu(y0.z), fast_silu(y0.w));
        float4 kv1 = float4(fast_silu(y1.x), fast_silu(y1.y), fast_silu(y1.z), fast_silu(y1.w));
        if ((h & 1u) == 0u) {
            if (save_snap != 0u) {
                *(device float4*)(conv_st_snap0 + 0u     + kc) = ks1;
                *(device float4*)(conv_st_snap0 + 8192u  + kc) = ks2;
                *(device float4*)(conv_st_snap0 + 16384u + kc) = xk0;
            }
            *(device float4*)(conv_st_out + 0u     + kc) = ks2;
            *(device float4*)(conv_st_out + 8192u  + kc) = xk0;
            *(device float4*)(conv_st_out + 16384u + kc) = xk1;
        }
        tg_k[0][lane] = kv0 * rsqrt(simd_sum(dot(kv0, kv0)) + 1e-6f);
        tg_k[1][lane] = kv1 * rsqrt(simd_sum(dot(kv1, kv1)) + 1e-6f);
    } else if (sg_id == 2u) {
        uint vc = 4096u + h * 128u + lane * 4u;
        float4 xv0 = *(device const float4*)(qkvz +          vc);
        float4 xv1 = *(device const float4*)(qkvz + 12288u + vc);
        float4 vs0 = *(device const float4*)(conv_st_in + 0u     + vc);
        float4 vs1 = *(device const float4*)(conv_st_in + 8192u  + vc);
        float4 vs2 = *(device const float4*)(conv_st_in + 16384u + vc);
        float4 w0 = float4(conv_w[(vc+0)*4+0], conv_w[(vc+1)*4+0], conv_w[(vc+2)*4+0], conv_w[(vc+3)*4+0]);
        float4 w1 = float4(conv_w[(vc+0)*4+1], conv_w[(vc+1)*4+1], conv_w[(vc+2)*4+1], conv_w[(vc+3)*4+1]);
        float4 w2 = float4(conv_w[(vc+0)*4+2], conv_w[(vc+1)*4+2], conv_w[(vc+2)*4+2], conv_w[(vc+3)*4+2]);
        float4 w3 = float4(conv_w[(vc+0)*4+3], conv_w[(vc+1)*4+3], conv_w[(vc+2)*4+3], conv_w[(vc+3)*4+3]);
        float4 y0 = vs0 * w0 + vs1 * w1 + vs2 * w2 + xv0 * w3;
        float4 y1 = vs1 * w0 + vs2 * w1 + xv0 * w2 + xv1 * w3;
        *(threadgroup float4*)(tg_v[0] + lane * 4u) = float4(fast_silu(y0.x), fast_silu(y0.y), fast_silu(y0.z), fast_silu(y0.w));
        *(threadgroup float4*)(tg_v[1] + lane * 4u) = float4(fast_silu(y1.x), fast_silu(y1.y), fast_silu(y1.z), fast_silu(y1.w));
        if (save_snap != 0u) {
            *(device float4*)(conv_st_snap0 + 0u     + vc) = vs1;
            *(device float4*)(conv_st_snap0 + 8192u  + vc) = vs2;
            *(device float4*)(conv_st_snap0 + 16384u + vc) = xv0;
        }
        *(device float4*)(conv_st_out + 0u     + vc) = vs2;
        *(device float4*)(conv_st_out + 8192u  + vc) = xv0;
        *(device float4*)(conv_st_out + 16384u + vc) = xv1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float negA = neg_exp_A[h], dtb = dt_bias[h];
    float decay0 = exp(negA * fast_softplus(ab[0u  + h] + dtb));
    float beta0  = fast_sigmoid(ab[32u + h]);
    float decay1 = exp(negA * fast_softplus(ab[64u + h] + dtb));
    float beta1  = fast_sigmoid(ab[96u + h]);

#if DELTANET_STATE_MODE == 2
    uint half_sg = lane >> 4;
    uint l16     = lane & 15u;
    device uint4* sp     = (device uint4*)(S       + (size_t)h * 128u * 128u);
    device uint4* sp_sn0 = (device uint4*)(S_snap0 + (size_t)h * 128u * 128u);
    for (uint j = sg_id * 2u + half_sg; j < 128u; j += n_sg * 2u) {
        uint4 raw = sp[j * 16u + l16];
        ushort4 pa0, pb0;
        {
            float4 q0a = tg_q[0][l16 * 2u], q0b = tg_q[0][l16 * 2u + 1u];
            float4 k0a = tg_k[0][l16 * 2u], k0b = tg_k[0][l16 * 2u + 1u];
            float4 sa = dn_load4(as_type<ushort4>(raw.xy)) * decay0;
            float4 sb = dn_load4(as_type<ushort4>(raw.zw)) * decay0;
            float d0 = simd16_sum(dot(sa, k0a) + dot(sb, k0b));
            float sc0 = (tg_v[0][j] - d0) * beta0;
            sa = fma(k0a, float4(sc0), sa);
            sb = fma(k0b, float4(sc0), sb);
            pa0 = dn_store4(sa); pb0 = dn_store4(sb);
            if (save_snap != 0u) sp_sn0[j * 16u + l16] = uint4(as_type<uint2>(pa0), as_type<uint2>(pb0));
            float o0 = simd16_sum(dot(sa, q0a) + dot(sb, q0b));
            if (l16 == 0u) tg_out[0][j] = o0;
        }
        {
            float4 q1a = tg_q[1][l16 * 2u], q1b = tg_q[1][l16 * 2u + 1u];
            float4 k1a = tg_k[1][l16 * 2u], k1b = tg_k[1][l16 * 2u + 1u];
            float4 sa = dn_load4(pa0) * decay1;
            float4 sb = dn_load4(pb0) * decay1;
            float d1 = simd16_sum(dot(sa, k1a) + dot(sb, k1b));
            float sc1 = (tg_v[1][j] - d1) * beta1;
            sa = fma(k1a, float4(sc1), sa);
            sb = fma(k1b, float4(sc1), sb);
            sp[j * 16u + l16] = uint4(as_type<uint2>(dn_store4(sa)), as_type<uint2>(dn_store4(sb)));
            float o1 = simd16_sum(dot(sa, q1a) + dot(sb, q1b));
            if (l16 == 0u) tg_out[1][j] = o1;
        }
    }
#else
    float4 qv0 = tg_q[0][lane], kv0 = tg_k[0][lane];
    float4 qv1 = tg_q[1][lane], kv1 = tg_k[1][lane];
    device dn_state4_t* sp     = (device dn_state4_t*)(S       + (size_t)h * 128u * 128u);
    device dn_state4_t* sp_sn0 = (device dn_state4_t*)(S_snap0 + (size_t)h * 128u * 128u);
    for (uint j0 = sg_id * 4u; j0 < 128u; j0 += n_sg * 4u) {
        float4 vv0 = *(threadgroup float4*)(tg_v[0] + j0);
        float4 vv1 = *(threadgroup float4*)(tg_v[1] + j0);
        float4 s0 = dn_load4(sp[(j0+0u)*32u+lane]) * decay0;
        float4 s1 = dn_load4(sp[(j0+1u)*32u+lane]) * decay0;
        float4 s2 = dn_load4(sp[(j0+2u)*32u+lane]) * decay0;
        float4 s3 = dn_load4(sp[(j0+3u)*32u+lane]) * decay0;
        s0 = fma(kv0, float4((vv0.x - simd_sum(dot(s0, kv0))) * beta0), s0);
        s1 = fma(kv0, float4((vv0.y - simd_sum(dot(s1, kv0))) * beta0), s1);
        s2 = fma(kv0, float4((vv0.z - simd_sum(dot(s2, kv0))) * beta0), s2);
        s3 = fma(kv0, float4((vv0.w - simd_sum(dot(s3, kv0))) * beta0), s3);
        if (save_snap != 0u) {
            sp_sn0[(j0+0u)*32u+lane] = dn_store4(s0); sp_sn0[(j0+1u)*32u+lane] = dn_store4(s1);
            sp_sn0[(j0+2u)*32u+lane] = dn_store4(s2); sp_sn0[(j0+3u)*32u+lane] = dn_store4(s3);
        }
        float o00=simd_sum(dot(s0,qv0)), o01=simd_sum(dot(s1,qv0)), o02=simd_sum(dot(s2,qv0)), o03=simd_sum(dot(s3,qv0));
        if (lane == 0u) *(threadgroup float4*)(tg_out[0] + j0) = float4(o00, o01, o02, o03);

        s0 *= decay1; s0 = fma(kv1, float4((vv1.x - simd_sum(dot(s0, kv1))) * beta1), s0);
        s1 *= decay1; s1 = fma(kv1, float4((vv1.y - simd_sum(dot(s1, kv1))) * beta1), s1);
        s2 *= decay1; s2 = fma(kv1, float4((vv1.z - simd_sum(dot(s2, kv1))) * beta1), s2);
        s3 *= decay1; s3 = fma(kv1, float4((vv1.w - simd_sum(dot(s3, kv1))) * beta1), s3);
        sp[(j0+0u)*32u+lane] = dn_store4(s0); sp[(j0+1u)*32u+lane] = dn_store4(s1);
        sp[(j0+2u)*32u+lane] = dn_store4(s2); sp[(j0+3u)*32u+lane] = dn_store4(s3);
        float o10=simd_sum(dot(s0,qv1)), o11=simd_sum(dot(s1,qv1)), o12=simd_sum(dot(s2,qv1)), o13=simd_sum(dot(s3,qv1));
        if (lane == 0u) *(threadgroup float4*)(tg_out[1] + j0) = float4(o10, o11, o12, o13);
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Normalize BOTH tokens in parallel: tid 0..127 = tok 0 (sg 0..3), tid 128..255 = tok 1 (sg 4..7)!
    threadgroup float sg_s[8];
    float ov = 0.0f;
    if (tid < 256u) {
        uint t = tid >> 7;
        uint d = tid & 127u;
        ov = tg_out[t][d];
        float s2 = simd_sum(ov * ov);
        if (lane == 0u) sg_s[sg_id] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        uint t = tid >> 7;
        uint d = tid & 127u;
        uint b = t * 4u;
        float inv = rsqrt((sg_s[b+0u] + sg_s[b+1u] + sg_s[b+2u] + sg_s[b+3u]) / 128.0f + 1e-6f);
        float z = qkvz[(size_t)t * 12288u + 8192u + h * 128u + d];
        core_out[(size_t)t * 4096u + h * 128u + d] = half(ov * inv * norm_w[d] * fast_sigmoid(z));
    }
}

kernel void qsa_prep_qkv_rope_m1_pipe(
    device const float*      qkv_idx    [[buffer(0)]],
    device const float*      q_norm_w   [[buffer(1)]],
    device const float*      k_norm_w   [[buffer(2)]],
    device const float*      idx_qn_w   [[buffer(3)]],
    device const float*      idx_kn_w   [[buffer(4)]],
    device float*            q_out      [[buffer(5)]],
    device float*            gate_out   [[buffer(6)]],
    device half*             k_cache    [[buffer(7)]],
    device half*             v_cache    [[buffer(8)]],
    device float*            idx_q_out  [[buffer(9)]],
    device float*            idx_k_raw  [[buffer(10)]],
    device half*             idx_k_comp [[buffer(11)]],
    device const DecodeCtrl* ctrl       [[buffer(12)]],
    constant uint&           pos        [[buffer(13)]],
    constant int&            rope_delta [[buffer(14)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    if (ctrl->abort != 0) return;
    uint task = tg_id;
    uint rope_pos = (uint)((int)pos + rope_delta);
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
            float c, s;
            qwen4_rope_sincos(rope_pos, hd, c, s);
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
            float c, s;
            qwen4_rope_sincos(rope_pos, hd, c, s);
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
                float c, s;
                qwen4_rope_sincos(rope_pos, hd, c, s);
                out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
            }
            idx_q_out[h * 128u + tid] = out_v;
        }
    } else if (task == 22u) {
        float cur = (tid < 128u) ? qkv_idx[9728u + tid] : 0.0f;
        if (tid < 128u) idx_k_raw[(size_t)(pos & kIdxRawRingMask) * 128u + tid] = cur;
        // Fused qsa_compress_idx_keys on every 4th token (eliminates separate dispatch + barrier!)
        if ((pos & 3u) == 3u) {
            uint g = pos >> 2;
            uint p0 = g * 4u;
            uint rope_p0 = (uint)((int)p0 + rope_delta);
            float km = (tid < 128u) ? (0.25f * (idx_k_raw[(size_t)((p0 + 0u) & kIdxRawRingMask) * 128u + tid] +
                                                idx_k_raw[(size_t)((p0 + 1u) & kIdxRawRingMask) * 128u + tid] +
                                                idx_k_raw[(size_t)((p0 + 2u) & kIdxRawRingMask) * 128u + tid] + cur)) : 0.0f;
            float s2 = simd_sum(km * km);
            if (lane == 0u) tg_ss[sg] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = rsqrt((tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) / 128.0f + 1e-6f);
            float kn = (tid < 128u) ? (km * inv * idx_kn_w[tid]) : 0.0f;
            if (tid < 128u) sh[tid] = kn;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                float out_v = kn;
                if (tid < 64u) {
                    uint hd = tid & 31u;
                    float c, s;
                    qwen4_rope_sincos(rope_p0, hd, c, s);
                    out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
                }
                idx_k_comp[(size_t)g * 128u + tid] = half(out_v);
            }
        }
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
    float km = 0.25f * (idx_k_raw[(size_t)((p0 + 0u) & kIdxRawRingMask) * 128u + tid] +
                        idx_k_raw[(size_t)((p0 + 1u) & kIdxRawRingMask) * 128u + tid] +
                        idx_k_raw[(size_t)((p0 + 2u) & kIdxRawRingMask) * 128u + tid] +
                        idx_k_raw[(size_t)((p0 + 3u) & kIdxRawRingMask) * 128u + tid]);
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
        float c, s;
        qwen4_rope_sincos(p0, hd, c, s);
        out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
    }
    idx_k_comp[(size_t)g * 128u + tid] = half(out_v);
}

// ============================================================================
// 10B2. Exact Full-1M QSA Sparse Indexer (> 4,096 groups / > 16K tokens, up to 262,144 groups!)
// Pass 1 (qsa_indexer_score_long): Coalesced 1-SG-per-group scoring into bounded device buffer
//   Grid: (ceil(stride_g / 8), ceil(sub_M / 4), 1) x 256 threads (8 SGs x 32 lanes)
//   Reuses each idx_k_comp[g] across up to 4 query tokens -> 4x less DRAM BW during prefill!
// Pass 2 (qsa_indexer_select_long): 1024-bin histogram + in-TG exact Top-512 selection (3 device reads!)
//   Grid: (sub_M, 1, 1) x 256 threads
// ============================================================================
kernel void qsa_indexer_score_long(
    device const float*      idx_q      [[buffer(0)]], // [M, 512]
    device const half*       idx_k_comp [[buffer(1)]], // [kv_cap/4, 128]
    device float*            scores     [[buffer(2)]], // [sub_M, stride_g]
    device const DecodeCtrl* ctrl       [[buffer(3)]],
    constant uint&           pos_start  [[buffer(4)]],
    constant uint&           t_offset   [[buffer(5)]],
    constant uint&           sub_M      [[buffer(6)]],
    constant uint&           stride_g   [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]], // 0..7 -> 8 groups per TG
    uint  lane  [[thread_index_in_simdgroup]]       // 0..31 -> 4 dims per lane (128 dims total)
) {
    if (ctrl->abort != 0) return;
    uint g = tg_id.x * 8u + sg_id;
    uint st0 = tg_id.y * 4u;
    if (g >= stride_g || st0 >= sub_M) return;

    uint n_t = min(4u, sub_M - st0);
    // Coalesced 256-byte load of idx_k_comp[g, 0..127] across 32 lanes!
    float4 kv = float4(((device const half4*)(idx_k_comp + (size_t)g * 128u))[lane]);
    float inv_sqrt = rsqrt(128.0f);

    for (uint k = 0u; k < n_t; k++) {
        uint st = st0 + k;
        uint t  = t_offset + st;
        uint complete_groups = (pos_start + t + 1u) >> 2;
        if (g >= complete_groups) continue;

        device const float4* qp = (device const float4*)(idx_q + (size_t)t * 512u);
        float s0 = simd_sum(dot(qp[0u  + lane], kv));
        float s1 = simd_sum(dot(qp[32u + lane], kv));
        float s2 = simd_sum(dot(qp[64u + lane], kv));
        float s3 = simd_sum(dot(qp[96u + lane], kv));
        if (lane == 0u) {
            scores[(size_t)st * (size_t)stride_g + g] =
                (max(s0, 0.0f) + max(s1, 0.0f) + max(s2, 0.0f) + max(s3, 0.0f)) * inv_sqrt;
        }
    }
}

kernel void qsa_indexer_select_long(
    device const float*      scores      [[buffer(0)]], // [sub_M, stride_g]
    device int*              topk_groups [[buffer(1)]], // [M, 512]
    device const DecodeCtrl* ctrl        [[buffer(2)]],
    constant uint&           pos_start   [[buffer(3)]],
    constant uint&           t_offset    [[buffer(4)]],
    constant uint&           sub_M       [[buffer(5)]],
    constant uint&           stride_g    [[buffer(6)]],
    uint st    [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0 || st >= sub_M) return;
    uint t = t_offset + st;
    uint pos = pos_start + t;
    uint complete_groups = (pos + 1u) >> 2;
    if (complete_groups <= 512u) return;

    device const float* sc = scores + (size_t)st * (size_t)stride_g;

    threadgroup float       sg_max[8];
    threadgroup float       lo_hi[2];
    threadgroup float       gm_sh;
    threadgroup float       inv_gm_sh;
    threadgroup uint        b_cut_sh;
    threadgroup uint        bin_cnt_sh;
    threadgroup atomic_uint cnt_out;
    threadgroup atomic_uint cnt_cand;
    threadgroup atomic_uint cnt_gt;
    threadgroup atomic_uint hist[1024];
    threadgroup uint        cand_g[2048];
    threadgroup float       cand_s[2048];

    // Pass 1: Global max across all complete_groups (up to 262,144)
    float lmax = 0.0f;
    for (uint g = tid; g < complete_groups; g += 256u) {
        lmax = max(lmax, sc[g]);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sg_max[sg_id] = lmax;
    for (uint b = tid; b < 1024u; b += 256u) {
        atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gm = 0.0f;
        for (uint i = 0u; i < 8u; i++) gm = max(gm, sg_max[i]);
        gm_sh = gm;
        inv_gm_sh = (gm > 1e-12f) ? (1023.0f / gm) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: 1024-bin histogram (narrows threshold by 1024x in ONE pass!)
    float igm = inv_gm_sh;
    for (uint g = tid; g < complete_groups; g += 256u) {
        uint b = qsa_score_bin(sc[g], igm);
        atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, bc = 0u, bh = 0u;
        for (int b = 1023; b >= 0; b--) {
            uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + h >= 512u) {
                bc = (uint)b;
                bh = h;
                break;
            }
            acc += h;
        }
        b_cut_sh   = bc;
        bin_cnt_sh = bh;
        atomic_store_explicit(&cnt_out, 0u, memory_order_relaxed);
        atomic_store_explicit(&cnt_cand, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint bc = b_cut_sh;
    if (bin_cnt_sh <= 2048u && gm_sh > 1e-12f) {
        // Fast path (99.99% of tokens): 3rd & final device read!
        // Directly emit all groups with bin > bc, collect bin == bc into 16 KB threadgroup buffer.
        for (uint g = tid; g < complete_groups; g += 256u) {
            float s = sc[g];
            uint b = qsa_score_bin(s, igm);
            if (b > bc) {
                uint slot = atomic_fetch_add_explicit(&cnt_out, 1u, memory_order_relaxed);
                if (slot < 512u) topk_groups[(size_t)t * 512u + slot] = (int)g;
            } else if (b == bc) {
                uint ci = atomic_fetch_add_explicit(&cnt_cand, 1u, memory_order_relaxed);
                if (ci < 2048u) { cand_g[ci] = g; cand_s[ci] = s; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n_strict = min(atomic_load_explicit(&cnt_out, memory_order_relaxed), 512u);
        uint n_cand   = min(atomic_load_explicit(&cnt_cand, memory_order_relaxed), 2048u);
        uint need     = 512u - n_strict;

        if (need > 0u && n_cand > 0u) {
            if (n_cand <= need) {
                for (uint i = tid; i < n_cand; i += 256u) {
                    uint slot = atomic_fetch_add_explicit(&cnt_out, 1u, memory_order_relaxed);
                    if (slot < 512u) topk_groups[(size_t)t * 512u + slot] = (int)cand_g[i];
                }
            } else {
                // Exact 20-iter binary search strictly in threadgroup memory (ZERO device reads!)
                float cmin = 1e30f, cmax = -1e30f;
                for (uint i = tid; i < n_cand; i += 256u) {
                    float v = cand_s[i];
                    cmin = min(cmin, v);
                    cmax = max(cmax, v);
                }
                cmin = simd_min(cmin);
                cmax = simd_max(cmax);
                if (lane == 0u) sg_max[sg_id] = cmax;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float g_cmax = sg_max[0];
                for (uint i = 1u; i < 8u; i++) g_cmax = max(g_cmax, sg_max[i]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0u) sg_max[sg_id] = cmin;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float g_cmin = sg_max[0];
                    for (uint i = 1u; i < 8u; i++) g_cmin = min(g_cmin, sg_max[i]);
                    lo_hi[0] = g_cmin;
                    lo_hi[1] = g_cmax + 1e-6f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint it = 0u; it < 20u; it++) {
                    float mid = 0.5f * (lo_hi[0] + lo_hi[1]);
                    if (tid == 0u) atomic_store_explicit(&cnt_gt, 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint c = 0u;
                    for (uint i = tid; i < n_cand; i += 256u) if (cand_s[i] > mid) c++;
                    c = simd_sum(c);
                    if (lane == 0u) atomic_fetch_add_explicit(&cnt_gt, c, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        if (atomic_load_explicit(&cnt_gt, memory_order_relaxed) > need) lo_hi[0] = mid; else lo_hi[1] = mid;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float thresh = lo_hi[1];
                for (uint i = tid; i < n_cand; i += 256u) {
                    if (cand_s[i] > thresh) {
                        uint slot = atomic_fetch_add_explicit(&cnt_out, 1u, memory_order_relaxed);
                        if (slot < 512u) topk_groups[(size_t)t * 512u + slot] = (int)cand_g[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < n_cand; i += 256u) {
                    if (cand_s[i] <= thresh && cand_s[i] >= lo_hi[0] - 1e-6f) {
                        uint slot = atomic_fetch_add_explicit(&cnt_out, 1u, memory_order_relaxed);
                        if (slot < 512u) topk_groups[(size_t)t * 512u + slot] = (int)cand_g[i];
                    }
                }
            }
        }
    } else {
        // Fallback path for extreme outliers / massive ties (> 2048 items in cutoff bin)
        if (tid == 0u) {
            if (gm_sh <= 1e-12f) {
                lo_hi[0] = -1e-6f;
                lo_hi[1] = 1e-4f;
            } else {
                lo_hi[0] = (bc == 0u) ? -1e-6f : (max(0.0f, float(bc) - 0.5f) / igm);
                lo_hi[1] = (bc >= 1023u) ? (gm_sh + 1e-4f) : ((float(bc + 1u) + 0.5f) / igm);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint it = 0u; it < 22u; it++) {
            float mid = 0.5f * (lo_hi[0] + lo_hi[1]);
            if (tid == 0u) atomic_store_explicit(&cnt_gt, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint c = 0u;
            for (uint g = tid; g < complete_groups; g += 256u) if (sc[g] > mid) c++;
            c = simd_sum(c);
            if (lane == 0u) atomic_fetch_add_explicit(&cnt_gt, c, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                if (atomic_load_explicit(&cnt_gt, memory_order_relaxed) > 512u) lo_hi[0] = mid; else lo_hi[1] = mid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float thresh = lo_hi[1];
        for (uint g = tid; g < complete_groups; g += 256u) {
            if (sc[g] > thresh) {
                uint slot = atomic_fetch_add_explicit(&cnt_out, 1u, memory_order_relaxed);
                if (slot < 512u) topk_groups[(size_t)t * 512u + slot] = (int)g;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = tid; g < complete_groups; g += 256u) {
            if (atomic_load_explicit(&cnt_out, memory_order_relaxed) >= 512u) break;
            if (sc[g] <= thresh && sc[g] >= lo_hi[0] - 1e-5f) {
                uint slot = atomic_fetch_add_explicit(&cnt_out, 1u, memory_order_relaxed);
                if (slot < 512u) topk_groups[(size_t)t * 512u + slot] = (int)g;
            }
        }
    }

    // Defensive fill: guarantee all 512 slots hold valid indices even on degenerate inputs
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint filled = atomic_load_explicit(&cnt_out, memory_order_relaxed);
    if (filled < 512u) {
        for (uint k = filled + tid; k < 512u; k += 256u) {
            topk_groups[(size_t)t * 512u + k] = (int)(complete_groups - 1u - (k - filled));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 9-stage in-TG Bitonic Sort on the 512 selected group indices (reuses cand_g[0..511], ~1.5 us):
    // 1) Eliminates atomic-order permutation -> 100% bit-exact deterministic QSA attention!
    // 2) Strictly ascending KV cache reads -> optimal DRAM row-buffer & prefetcher locality!
    cand_g[tid]        = (uint)topk_groups[(size_t)t * 512u + tid];
    cand_g[tid + 256u] = (uint)topk_groups[(size_t)t * 512u + tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2u; k <= 512u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint low_mask = j - 1u;
            uint idx0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
            uint idx1 = idx0 | j;
            uint a = cand_g[idx0];
            uint b = cand_g[idx1];
            bool asc = ((idx0 & k) == 0u);
            if (asc ? (a > b) : (a < b)) {
                cand_g[idx0] = b;
                cand_g[idx1] = a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    topk_groups[(size_t)t * 512u + tid]        = (int)cand_g[tid];
    topk_groups[(size_t)t * 512u + tid + 256u] = (int)cand_g[tid + 256u];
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

    // Per-TG local compaction -> at most 1 global atomic per TG (eliminates 1,500-thread atomic contention!)
    threadgroup atomic_uint tg_cnt;
    threadgroup uint  tg_base;
    threadgroup float tg_cp[256];
    threadgroup int   tg_ci[256];
    if (tid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
                uint li = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                if (li < 256u) {
                    tg_cp[li] = e;
                    tg_ci[li] = (int)i;
                } else {
                    uint idx = atomic_fetch_add_explicit(&ctrl->cand_count, 1u, memory_order_relaxed);
                    if (idx < 2048u) { cands_p[idx] = e; cands_id[idx] = (int)i; }
                }
            }
        }
    }
    s_all = simd_sum(s_all);
    s_hi  = simd_sum(s_hi);
    threadgroup float tg_a[8], tg_h[8];
    if (lane == 0u) { tg_a[sg_id] = s_all; tg_h[sg_id] = s_hi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint local_n = min(atomic_load_explicit(&tg_cnt, memory_order_relaxed), 256u);
    if (tid == 0u) {
        part_sum_all[tg_id] = (tg_a[0]+tg_a[1]+tg_a[2]+tg_a[3]) + (tg_a[4]+tg_a[5]+tg_a[6]+tg_a[7]);
        part_sum_hi[tg_id]  = (tg_h[0]+tg_h[1]+tg_h[2]+tg_h[3]) + (tg_h[4]+tg_h[5]+tg_h[6]+tg_h[7]);
        tg_base = (local_n > 0u) ? atomic_fetch_add_explicit(&ctrl->cand_count, local_n, memory_order_relaxed) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < local_n) {
        uint g_idx = tg_base + tid;
        if (g_idx < 2048u) {
            cands_p[g_idx]  = tg_cp[tid];
            cands_id[g_idx] = tg_ci[tid];
        }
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

    threadgroup float sum_all_sh;
    threadgroup uint  cnt_sh, fallback_sh;
    if (tid == 0u) {
        float tot_a = (tg_a[0]+tg_a[1]+tg_a[2]+tg_a[3]) + (tg_a[4]+tg_a[5]+tg_a[6]+tg_a[7]);
        float tot_h = (tg_h[0]+tg_h[1]+tg_h[2]+tg_h[3]) + (tg_h[4]+tg_h[5]+tg_h[6]+tg_h[7]);
        uint cnt = atomic_load_explicit(&ctrl->cand_count, memory_order_relaxed);
        bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
        bool need_more = has_top_p ? (tot_h < top_p * tot_a) : (top_k > 0 ? (cnt < (uint)top_k) : true);
        bool fb = (cnt == 0u) || (cnt > 2048u) || !(tot_a > 0.0f) || need_more;
        sum_all_sh  = tot_a;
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
    threadgroup float sp[2048];
    threadgroup int   si[2048];

    // FAST PARALLEL EARLY-EXIT TOP-K/TOP-P EXTRACTION (3 us instead of 450 us bitonic sort on 2048 items!)
    // Extracts descending max (exact ascending-ID tie-break) and exits immediately once cum >= top_p or k == limit!
    threadgroup float sel_p[64];
    threadgroup int   sel_i[64];
    threadgroup uint  fast_done_sh, fast_keep_sh;
    threadgroup float sg_bp[8];
    threadgroup int   sg_bi[8];
    threadgroup uint  sg_bidx[8];

    if (tid == 0u) { fast_done_sh = 0u; fast_keep_sh = 0u; }
    for (uint i = tid; i < cnt; i += 256u) {
        sp[i] = cands_p[i];
        si[i] = cands_id[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint limit = (top_k > 0 && (uint)top_k < cnt) ? (uint)top_k : cnt;
    uint max_fast = min(limit, 64u);
    float inv_sum = 1.0f / sum_all_sh;
    float cum_local = 0.0f;
    bool has_top_p = (top_p > 0.0f && top_p < 1.0f);

    if (cnt > 64u) {
        for (uint k = 0u; k < max_fast; k++) {
            float bp = -1.0f;
            int   bi = 0x7FFFFFFF;
            uint  bidx = 0xFFFFFFFFu;
            for (uint i = tid; i < cnt; i += 256u) {
                float p = sp[i];
                int   id = si[i];
                if (p > bp || (p == bp && id < bi)) { bp = p; bi = id; bidx = i; }
            }
            float sm = simd_max(bp);
            uint  win_id = simd_min((bp == sm) ? (uint)bi : 0xFFFFFFFFu);
            if (bp == sm && (uint)bi == win_id) {
                sg_bp[sg_id]   = bp;
                sg_bi[sg_id]   = bi;
                sg_bidx[sg_id] = bidx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float gp = sg_bp[0]; int gi = sg_bi[0]; uint gidx = sg_bidx[0];
                for (uint s = 1u; s < 8u; s++) {
                    if (sg_bp[s] > gp || (sg_bp[s] == gp && sg_bi[s] < gi)) {
                        gp = sg_bp[s]; gi = sg_bi[s]; gidx = sg_bidx[s];
                    }
                }
                sp[gidx] = -2.0f;
                sel_p[k] = gp;
                sel_i[k] = gi;
                cum_local += gp * inv_sum;
                fast_keep_sh = k + 1u;
                if ((has_top_p && cum_local >= top_p) || (k + 1u == limit)) {
                    fast_done_sh = 1u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (fast_done_sh != 0u) break;
        }
    }

    if (fast_done_sh == 0u) {
        // Rare fallback (cnt <= 64 OR top_k==0 & top_p needed >64 tokens): exact bitonic sort!
        uint P = 1u;
        while (P < cnt) P <<= 1;
        for (uint i = tid; i < P; i += 256u) {
            if (i < cnt) { sp[i] = cands_p[i]; si[i] = cands_id[i]; }
            else         { sp[i] = -1.0f;      si[i] = 0x7FFFFFFF; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 2u; k <= P; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                for (uint i = tid; i < P; i += 256u) {
                    uint ixj = i ^ j;
                    if (ixj > i) {
                        bool dir = ((i & k) == 0u);
                        float pi = sp[i], pj = sp[ixj];
                        int   ii = si[i], ij = si[ixj];
                        bool i_lt_j = (pi < pj) || (pi == pj && ii > ij);
                        if (dir ? i_lt_j : !i_lt_j) {
                            sp[i] = pj; si[i] = ij;
                            sp[ixj] = pi; si[ixj] = ii;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (tid == 0u) {
        uint keep = 0u;
        float new_sum = 0.0f;
        int chosen = 0;
        if (fast_done_sh != 0u) {
            keep = max(fast_keep_sh, 1u);
            for (uint k = 0u; k < keep; k++) new_sum += sel_p[k];
            float target = rand_u01 * new_sum;
            float acc = 0.0f;
            chosen = sel_i[keep - 1u];
            for (uint k = 0u; k < keep; k++) {
                acc += sel_p[k];
                if (target <= acc) { chosen = sel_i[k]; break; }
            }
        } else {
            keep = limit;
            if (has_top_p) {
                float cum = 0.0f;
                keep = 0u;
                for (uint k = 0u; k < limit; k++) {
                    cum += sp[k] * inv_sum;
                    keep = k + 1u;
                    if (cum >= top_p) break;
                }
                if (keep < 1u) keep = 1u;
            }
            for (uint k = 0u; k < keep; k++) new_sum += sp[k];
            float target = rand_u01 * new_sum;
            float acc = 0.0f;
            chosen = si[keep - 1u];
            for (uint k = 0u; k < keep; k++) {
                acc += sp[k];
                if (target <= acc) { chosen = si[k]; break; }
            }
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

// ============================================================================
// 11. GPU MULTI-TOKEN ARGMAX & CANDIDATE FILTER FOR ZERO-CPU-OVERHEAD MTP!
// Eliminates 2-3 MB CPU logit scans between MTP rounds -> keeps AGX at 1296 MHz!
// ============================================================================

struct MtpFilterMeta {
    int         argmax_id;
    float       max_logit;
    float       sum_all;
    float       sum_hi;
    atomic_uint cand_cnt;
    uint        pad0;
    uint        pad1;
    uint        pad2;
};

kernel void gpu_mtp_argmax_p1(
    device const float* logits  [[buffer(0)]], // [M, vocab_n]
    device float*       part_v  [[buffer(1)]], // [M, 128]
    device int*         part_i  [[buffer(2)]], // [M, 128]
    constant uint&      vocab_n [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]], // x: 0..127, y: t(0..M-1)
    uint  tid   [[thread_index_in_threadgroup]],  // 0..255
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    uint t = tg_id.y;
    device const float* lg = logits + (size_t)t * vocab_n;
    uint gid = tg_id.x * 256u + tid;
    uint stride = 128u * 256u;
    float bv = -1e38f;
    int   bi = 0x7FFFFFFF;
    for (uint i = gid; i < vocab_n; i += stride) {
        float v = lg[i];
        if (v > bv) { bv = v; bi = (int)i; }
    }
    float sm = simd_max(bv);
    uint win = simd_min((bv == sm) ? (uint)bi : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup int   tg_i[8];
    if (bv == sm && (uint)bi == win) { tg_v[sg_id] = bv; tg_i[sg_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = tg_v[0]; int gi = tg_i[0];
        for (uint s = 1u; s < 8u; s++) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
        }
        part_v[t * 128u + tg_id.x] = gv;
        part_i[t * 128u + tg_id.x] = gi;
    }
}

kernel void gpu_mtp_argmax_p2(
    device const float* part_v [[buffer(0)]], // [M, 128]
    device const int*   part_i [[buffer(1)]], // [M, 128]
    device MtpFilterMeta* meta [[buffer(2)]], // [M]
    uint2 tg_id [[threadgroup_position_in_grid]], // x: 0, y: t(0..M-1)
    uint  tid   [[thread_index_in_threadgroup]],  // 0..127
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    uint t = tg_id.y;
    float bv = part_v[t * 128u + tid];
    int   bi = part_i[t * 128u + tid];
    float sm = simd_max(bv);
    uint win = simd_min((bv == sm) ? (uint)bi : 0xFFFFFFFFu);
    threadgroup float tg_v[4];
    threadgroup int   tg_i[4];
    if (bv == sm && (uint)bi == win) { tg_v[sg_id] = bv; tg_i[sg_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = tg_v[0]; int gi = tg_i[0];
        for (uint s = 1u; s < 4u; s++) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
        }
        meta[t].argmax_id = gi;
        meta[t].max_logit = gv;
        meta[t].sum_all   = 0.0f;
        meta[t].sum_hi    = 0.0f;
        atomic_store_explicit(&meta[t].cand_cnt, 0u, memory_order_relaxed);
    }
}

kernel void gpu_mtp_filter_p1(
    device const float*   logits   [[buffer(0)]], // [M, vocab_n]
    device MtpFilterMeta* meta     [[buffer(1)]], // [M]
    device float*         part_all [[buffer(2)]], // [M, 128]
    device float*         part_hi  [[buffer(3)]], // [M, 128]
    device float*         cands_p  [[buffer(4)]], // [M, 2048]
    device int*           cands_i  [[buffer(5)]], // [M, 2048]
    constant uint&        vocab_n  [[buffer(6)]],
    constant float&       temp     [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]], // x: 0..127, y: t(0..M-1)
    uint  tid   [[thread_index_in_threadgroup]],  // 0..255
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    uint t = tg_id.y;
    device const float* lg = logits + (size_t)t * vocab_n;
    float max_v  = meta[t].max_logit;
    float inv_t  = 1.0f / temp;
    float hi_cut = max_v - 10.0f * temp;
    float lo_cut = max_v - 25.0f * temp;

    threadgroup atomic_uint tg_cnt;
    threadgroup uint  tg_base;
    threadgroup float tg_cp[256];
    threadgroup int   tg_ci[256];
    if (tid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gid = tg_id.x * 256u + tid;
    uint stride = 128u * 256u;
    float s_all = 0.0f, s_hi = 0.0f;
    size_t cbase = (size_t)t * 2048u;
    for (uint i = gid; i < vocab_n; i += stride) {
        float v = lg[i];
        if (v >= lo_cut) {
            float e = exp((v - max_v) * inv_t);
            s_all += e;
            if (v >= hi_cut) {
                s_hi += e;
                uint li = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                if (li < 256u) {
                    tg_cp[li] = e;
                    tg_ci[li] = (int)i;
                } else {
                    uint idx = atomic_fetch_add_explicit(&meta[t].cand_cnt, 1u, memory_order_relaxed);
                    if (idx < 2048u) { cands_p[cbase + idx] = e; cands_i[cbase + idx] = (int)i; }
                }
            }
        }
    }
    s_all = simd_sum(s_all);
    s_hi  = simd_sum(s_hi);
    threadgroup float tg_a[8], tg_h[8];
    if (lane == 0u) { tg_a[sg_id] = s_all; tg_h[sg_id] = s_hi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint local_n = min(atomic_load_explicit(&tg_cnt, memory_order_relaxed), 256u);
    if (tid == 0u) {
        part_all[t * 128u + tg_id.x] = (tg_a[0]+tg_a[1]+tg_a[2]+tg_a[3]) + (tg_a[4]+tg_a[5]+tg_a[6]+tg_a[7]);
        part_hi[t * 128u + tg_id.x]  = (tg_h[0]+tg_h[1]+tg_h[2]+tg_h[3]) + (tg_h[4]+tg_h[5]+tg_h[6]+tg_h[7]);
        tg_base = (local_n > 0u) ? atomic_fetch_add_explicit(&meta[t].cand_cnt, local_n, memory_order_relaxed) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < local_n) {
        uint g_idx = tg_base + tid;
        if (g_idx < 2048u) {
            cands_p[cbase + g_idx] = tg_cp[tid];
            cands_i[cbase + g_idx] = tg_ci[tid];
        }
    }
}

kernel void gpu_mtp_filter_p2(
    device const float*   part_all [[buffer(0)]], // [M, 128]
    device const float*   part_hi  [[buffer(1)]], // [M, 128]
    device MtpFilterMeta* meta     [[buffer(2)]], // [M]
    uint2 tg_id [[threadgroup_position_in_grid]], // x: 0, y: t(0..M-1)
    uint  tid   [[thread_index_in_threadgroup]],  // 0..127
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    uint t = tg_id.y;
    float sa = simd_sum(part_all[t * 128u + tid]);
    float sh = simd_sum(part_hi[t * 128u + tid]);
    threadgroup float tg_a[4], tg_h[4];
    if (lane == 0u) { tg_a[sg_id] = sa; tg_h[sg_id] = sh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        meta[t].sum_all = (tg_a[0] + tg_a[1]) + (tg_a[2] + tg_a[3]);
        meta[t].sum_hi  = (tg_h[0] + tg_h[1]) + (tg_h[2] + tg_h[3]);
    }
}

// ============================================================================
// 12. Multimodal Embedding, 3D Interleaved M-RoPE, and Native Vision Kernels
// ============================================================================

kernel void embed_hc_init_mm(
    device const int*     token_ids  [[buffer(0)]],
    device const half*    embed_w    [[buffer(1)]],
    device const float*   vis_embeds [[buffer(2)]], // [M, 2048] FP32
    device const uchar*   vis_mask   [[buffer(3)]], // [M] 1 => use vis_embeds[t]
    device float*         H          [[buffer(4)]],
    constant uint&        M          [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= 2048u || t >= M) return;
    float v = (vis_mask[t] != 0u)
        ? vis_embeds[(size_t)t * 2048u + d]
        : float(embed_w[(size_t)token_ids[t] * 2048u + d]);
    size_t base = (size_t)t * 8192u + d;
    H[base + 0u]    = v;
    H[base + 2048u] = v;
    H[base + 4096u] = v;
    H[base + 6144u] = v;
}

inline uint mrope_select_pos(uint4 p3, uint hd) {
    // Qwen4 interleaved M-RoPE section [11, 11, 10] across hd in 0..31:
    //   hd % 3 == 1 (1,4,7,...,31 => 11 freqs): H (p3.y)
    //   hd % 3 == 2 (2,5,8,...,29 => 10 freqs): W (p3.z)
    //   hd % 3 == 0 (0,3,6,...,30 => 11 freqs): T (p3.x)
    uint r = hd % 3u;
    return (r == 1u) ? p3.y : ((r == 2u) ? p3.z : p3.x);
}

kernel void qsa_prep_qkv_rope_mrope(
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
    device const uint4* pos_thw    [[buffer(10)]],
    constant uint&      pos_start  [[buffer(11)]],
    constant uint&      M          [[buffer(12)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]]
) {
    uint task = tg_id.x, t = tg_id.y;
    if (t >= M) return;
    uint pos = pos_start + t;
    uint4 p3 = pos_thw[pos];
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
            float c, s;
            qwen4_rope_sincos(mrope_select_pos(p3, hd), hd, c, s);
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
            float c, s;
            qwen4_rope_sincos(mrope_select_pos(p3, hd), hd, c, s);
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
                float c, s;
                qwen4_rope_sincos(mrope_select_pos(p3, hd), hd, c, s);
                out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
            }
            idx_q_out[(size_t)t * 512u + h * 128u + tid] = out_v;
        }
    } else if (task == 22u) {
        if (tid < 128u) idx_k_raw[(size_t)(pos & kIdxRawRingMask) * 128u + tid] = qkv_idx[base + 9728u + tid];
    }
}

kernel void qsa_compress_idx_keys_mrope(
    device const float* idx_k_raw   [[buffer(0)]],
    device const float* idx_kn_w    [[buffer(1)]],
    device half*        idx_k_comp  [[buffer(2)]],
    device const uint4* pos_thw     [[buffer(3)]],
    constant uint&      g_start     [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint g = g_start + tg_id, p0 = g * 4u;
    uint4 p3 = pos_thw[p0];
    float km = 0.25f * (idx_k_raw[(size_t)((p0 + 0u) & kIdxRawRingMask) * 128u + tid] +
                        idx_k_raw[(size_t)((p0 + 1u) & kIdxRawRingMask) * 128u + tid] +
                        idx_k_raw[(size_t)((p0 + 2u) & kIdxRawRingMask) * 128u + tid] +
                        idx_k_raw[(size_t)((p0 + 3u) & kIdxRawRingMask) * 128u + tid]);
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
        float c, s;
        qwen4_rope_sincos(mrope_select_pos(p3, hd), hd, c, s);
        out_v = (tid < 32u) ? (sh[hd] * c - sh[hd + 32u] * s) : (sh[hd + 32u] * c + sh[hd] * s);
    }
    idx_k_comp[(size_t)g * 128u + tid] = half(out_v);
}

// --- Qwen4 Vision Encoder (27-layer ViT + 2x2 Merger) Metal Kernels ---

kernel void vis_add_bias_pos(
    device half*         x          [[buffer(0)]], // [N, 1152] in-place
    device const float*  bias       [[buffer(1)]], // [1152]
    device const half*   pos_embed  [[buffer(2)]], // [2304, 1152]
    device const uint4*  interp_idx [[buffer(3)]], // [N] 4 bilinear indices
    device const float4* interp_w   [[buffer(4)]], // [N] 4 bilinear weights
    constant uint&       N          [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]          // x: d(0..1151), y: p(0..N-1)
) {
    uint d = gid.x, p = gid.y;
    if (d >= 1152u || p >= N) return;
    uint4 idx = interp_idx[p];
    float4 w  = interp_w[p];
    float pe  = w.x * float(pos_embed[(size_t)idx.x * 1152u + d])
              + w.y * float(pos_embed[(size_t)idx.y * 1152u + d])
              + w.z * float(pos_embed[(size_t)idx.z * 1152u + d])
              + w.w * float(pos_embed[(size_t)idx.w * 1152u + d]);
    size_t off = (size_t)p * 1152u + d;
    x[off] = half(float(x[off]) + bias[d] + pe);
}

kernel void vis_layernorm(
    device const half*  x   [[buffer(0)]], // [N, D]
    device const float* w   [[buffer(1)]], // [D]
    device const float* b   [[buffer(2)]], // [D]
    device half*        y   [[buffer(3)]], // [N, D]
    constant uint&      D   [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]] // 256 threads
) {
    device const half* xr = x + (size_t)tg_id * D;
    device half*       yr = y + (size_t)tg_id * D;
    threadgroup float tg_m[8];
    threadgroup float tg_v[8];
    uint sg = tid >> 5, lane = tid & 31u;

    float sum = 0.0f;
    for (uint d = tid; d < D; d += 256u) sum += float(xr[d]);
    sum = simd_sum(sum);
    if (lane == 0u) tg_m[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = ((tg_m[0]+tg_m[1]+tg_m[2]+tg_m[3]) + (tg_m[4]+tg_m[5]+tg_m[6]+tg_m[7])) / float(D);

    float var_sum = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float diff = float(xr[d]) - mean;
        var_sum += diff * diff;
    }
    var_sum = simd_sum(var_sum);
    if (lane == 0u) tg_v[sg] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = ((tg_v[0]+tg_v[1]+tg_v[2]+tg_v[3]) + (tg_v[4]+tg_v[5]+tg_v[6]+tg_v[7])) / float(D);
    float inv = rsqrt(var + 1e-6f);

    for (uint d = tid; d < D; d += 256u) {
        yr[d] = half(clamp((float(xr[d]) - mean) * inv * w[d] + b[d], -65500.0f, 65500.0f));
    }
}

kernel void vis_qkv_rope(
    device const half*  qkv      [[buffer(0)]], // [N, 3456] -> [N, 3, 16, 72]
    device const float* qkv_bias [[buffer(1)]], // [3456]
    device const float* rope_cos [[buffer(2)]], // [N, 36]
    device const float* rope_sin [[buffer(3)]], // [N, 36]
    device half*        Q_out    [[buffer(4)]], // [16, N, 72]
    device half*        K_out    [[buffer(5)]], // [16, N, 72]
    device half*        V_out    [[buffer(6)]], // [16, N, 72]
    constant uint&      N        [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]       // x: j(0..35), y: h(0..15), z: p(0..N-1)
) {
    uint j = gid.x, h = gid.y, p = gid.z;
    if (j >= 36u || h >= 16u || p >= N) return;
    size_t row = (size_t)p * 3456u;
    uint q0_i = 0u    + h * 72u + j;
    uint k0_i = 1152u + h * 72u + j;
    uint v0_i = 2304u + h * 72u + j;

    float q0 = float(qkv[row + q0_i])       + qkv_bias[q0_i];
    float q1 = float(qkv[row + q0_i + 36u]) + qkv_bias[q0_i + 36u];
    float k0 = float(qkv[row + k0_i])       + qkv_bias[k0_i];
    float k1 = float(qkv[row + k0_i + 36u]) + qkv_bias[k0_i + 36u];
    float v0 = float(qkv[row + v0_i])       + qkv_bias[v0_i];
    float v1 = float(qkv[row + v0_i + 36u]) + qkv_bias[v0_i + 36u];

    float c = rope_cos[(size_t)p * 36u + j];
    float s = rope_sin[(size_t)p * 36u + j];

    size_t out_off = ((size_t)h * N + p) * 72u + j;
    Q_out[out_off]       = half(q0 * c - q1 * s);
    Q_out[out_off + 36u] = half(q1 * c + q0 * s);
    K_out[out_off]       = half(k0 * c - k1 * s);
    K_out[out_off + 36u] = half(k1 * c + k0 * s);
    V_out[out_off]       = half(v0);
    V_out[out_off + 36u] = half(v1);
}

// Flash-style tiled online-softmax bidirectional SDPA (head_dim=72, 4 query rows / TG, BK=32)
kernel void vis_sdpa(
    device const half* Q   [[buffer(0)]], // [16, N, 72]
    device const half* K   [[buffer(1)]], // [16, N, 72]
    device const half* V   [[buffer(2)]], // [16, N, 72]
    device half*       out [[buffer(3)]], // [N, 1152]
    constant uint&     N   [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], // x: (N+3)/4, y: h(0..15)
    uint  tid   [[thread_index_in_threadgroup]]   // 128 threads = 4 simdgroups
) {
    uint sg = tid >> 5, lane = tid & 31u;
    uint h = tg_id.y;
    uint q_row = tg_id.x * 4u + sg;
    bool valid_q = (q_row < N);

    size_t h_base = (size_t)h * N * 72u;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (valid_q) {
        size_t qo = h_base + (size_t)q_row * 72u;
        q0 = float(Q[qo + lane]);
        q1 = float(Q[qo + lane + 32u]);
        q2 = (lane < 8u) ? float(Q[qo + lane + 64u]) : 0.0f;
    }

    const float scale = rsqrt(72.0f);
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    threadgroup half sh_K[32 * 72];
    threadgroup half sh_V[32 * 72];

    for (uint k0 = 0u; k0 < N; k0 += 32u) {
        uint tile_n = min(32u, N - k0);
        // Cooperatively load [tile_n, 72] of K and V into threadgroup SRAM
        uint total_elems = tile_n * 72u;
        for (uint idx = tid; idx < total_elems; idx += 128u) {
            uint kr = idx / 72u;
            uint kd = idx - kr * 72u;
            size_t go = h_base + (size_t)(k0 + kr) * 72u + kd;
            sh_K[idx] = K[go];
            sh_V[idx] = V[go];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q) {
            for (uint kr = 0u; kr < tile_n; kr++) {
                uint kb = kr * 72u;
                float dot_p = q0 * float(sh_K[kb + lane])
                            + q1 * float(sh_K[kb + lane + 32u])
                            + ((lane < 8u) ? (q2 * float(sh_K[kb + lane + 64u])) : 0.0f);
                float sc = simd_sum(dot_p) * scale;
                float m_new = (k0 == 0u && kr == 0u) ? sc : max(m_i, sc);
                float alpha = (k0 == 0u && kr == 0u) ? 0.0f : exp(m_i - m_new);
                float p_w = exp(sc - m_new);
                l_i = l_i * alpha + p_w;
                o0 = o0 * alpha + p_w * float(sh_V[kb + lane]);
                o1 = o1 * alpha + p_w * float(sh_V[kb + lane + 32u]);
                if (lane < 8u) o2 = o2 * alpha + p_w * float(sh_V[kb + lane + 64u]);
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        size_t oo = (size_t)q_row * 1152u + h * 72u;
        out[oo + lane]       = half(o0 * inv_l);
        out[oo + lane + 32u] = half(o1 * inv_l);
        if (lane < 8u) out[oo + lane + 64u] = half(o2 * inv_l);
    }
}

kernel void vis_residual_add_bias(
    device half*        x     [[buffer(0)]],
    device const half*  delta [[buffer(1)]],
    device const float* bias  [[buffer(2)]],
    constant uint&      N     [[buffer(3)]],
    constant uint&      D     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, r = gid.y;
    if (d >= D || r >= N) return;
    size_t idx = (size_t)r * D + d;
    x[idx] = half(float(x[idx]) + float(delta[idx]) + bias[d]);
}

kernel void vis_gelu_tanh_bias(
    device half*        x    [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint&      N    [[buffer(2)]],
    constant uint&      D    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, r = gid.y;
    if (d >= D || r >= N) return;
    size_t idx = (size_t)r * D + d;
    float v = float(x[idx]) + bias[d];
    float inner = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
    x[idx] = half(clamp(0.5f * v * (1.0f + tanh(inner)), -65500.0f, 65500.0f));
}

inline float vis_fast_erff(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}

kernel void vis_gelu_exact_bias(
    device half*        x    [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint&      N    [[buffer(2)]],
    constant uint&      D    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, r = gid.y;
    if (d >= D || r >= N) return;
    size_t idx = (size_t)r * D + d;
    float v = float(x[idx]) + bias[d];
    x[idx] = half(0.5f * v * (1.0f + vis_fast_erff(v * 0.7071067811865475f)));
}

kernel void vis_add_bias_to_f32(
    device const half*  x_f16   [[buffer(0)]],
    device const float* bias    [[buffer(1)]],
    device float*       out_f32 [[buffer(2)]],
    constant uint&      N       [[buffer(3)]],
    constant uint&      D       [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, r = gid.y;
    if (d >= D || r >= N) return;
    size_t idx = (size_t)r * D + d;
    out_f32[idx] = float(x_f16[idx]) + bias[d];
}

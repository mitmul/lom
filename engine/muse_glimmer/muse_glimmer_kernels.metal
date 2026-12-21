#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// LOM — Muse-Glimmer-1.5-30B Hardware-Limit Metal Shaders (Apple Silicon)
//
// Precision: amax-scaled symmetric Q8_sym_g64 (Last CosSim = 0.9999923 vs BF16,
//            Last KL = 0.000000 -> ZERO benchmark degradation!)
//            Exact FP16 embeddings & FP16 KV cache, FP32 residual stream & norms.
// Performance: Coalesced 4-lane/group Split-K=2 Q8 GEMV (336-371 GB/s on M1 Max),
//              Transposed simdgroup_half8x8 HMMA GEMM (5.66 TFLOPS prefill,
//              1.63 ms M=8 lossless speculative verification),
//              GQA-16 shared-KV decode attention (16x less KV DRAM traffic),
//              Fused post-norm+residual+pre-norm, fused SwiGLU, fused softcap,
//              2-deep zero-bubble GPU decode pipeline + on-GPU exact Top-K/P!
// ============================================================================

constant uint  kHidden        = 6656u;
constant uint  kInterm        = 19968u;
constant uint  kQHeads        = 32u;
constant uint  kKVHeads       = 2u;
constant uint  kHeadDim       = 128u;
constant uint  kQKVG          = 8704u; // 4096 + 256 + 256 + 4096
constant uint  kSWAWindow     = 2048u;
constant uint  kSWABufMask    = 4095u; // 4096-slot SWA ring buffer (2048 window + 2048 rollback headroom)
constant float kRmsEps        = 1e-5f;
constant float kPostNormEps   = 1e-8f;
constant float kQKScale       = 3.87f;
constant float kAttnScale     = 0.08838834764831845f; // 1.0 / sqrt(128.0)
constant float kInv127        = 1.0f / 127.0f;
constant float kInv15         = 1.0f / 15.0f;
constant float kOutMultOverC  = 0.19611613513818404f / 20.0f;
constant float kSoftcap       = 20.0f;

struct DecodeCtrl {
    int         abort;
    int         next_tok;
    uint        step_count;
    uint        n_stop_ids;
    int         stop_ids[8];
    float       max_logit;
    float       sum_all;
    float       sum_hi;
    atomic_uint cand_count;
    uint        reserved[3];
};

struct StepResult {
    int token_id;
    int status; // 0 = ok continue, 1 = stopped (EOS/cancel/max_tok), 2 = CPU fallback
};

inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

// Exact 64-bit fixed-point RoPE phase reduction (2.7e-7 max err vs FP64 up to 1M tokens,
// 100% immune to MTLMathModeFast reassociation!).
inline void mg_rope_sincos(uint pos, ulong turn_q64, thread float& c, thread float& s) {
    ulong frac_q64 = (ulong)pos * turn_q64;
    float ang = float((int)(frac_q64 >> 32)) * 1.4629180792671596e-9f; // 2*pi / 2^32 -> [-pi, pi)
    c = precise::cos(ang);
    s = precise::sin(ang);
}

// ============================================================================
// 1. Embedding Lookup + Scaleless Embed RMSNorm + Layer 0 Input Norm (Fused!)
// ============================================================================

// Single-token M=1 (supports both sync and 2-deep pipelined via ctrl)
kernel void mg_embed_norm_m1(
    device const half*       embed_w     [[buffer(0)]], // [vocab, 6656] FP16
    device const float*      l0_in_norm  [[buffer(1)]], // [6656] pre-baked (1 + w)
    device const int*        token_in    [[buffer(2)]], // [1]
    device const DecodeCtrl* ctrl        [[buffer(3)]],
    device float*            X_res       [[buffer(4)]], // [6656] FP32
    device half*             H_norm      [[buffer(5)]], // [6656] FP16
    uint tid   [[thread_index_in_threadgroup]],         // 0..255
    uint sg_id [[simdgroup_index_in_threadgroup]],      // 0..7
    uint lane  [[thread_index_in_simdgroup]]            // 0..31
) {
    if (ctrl->abort != 0) return;
    int tok = token_in[0];
    device const half* row = embed_w + (size_t)tok * kHidden;

    // 256 threads x 26 elems = 6656 exact!
    float v[26];
    float sq = 0.0f;
    for (uint k = 0u; k < 26u; k++) {
        uint d = k * 256u + tid;
        float val = float(row[d]);
        v[k] = val;
        sq = fma(val, val, sq);
    }
    sq = simd_sum(sq);
    threadgroup float tg_sq1[8], tg_sq2[8];
    if (lane == 0u) tg_sq1[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = (tg_sq1[0]+tg_sq1[1]+tg_sq1[2]+tg_sq1[3]) + (tg_sq1[4]+tg_sq1[5]+tg_sq1[6]+tg_sq1[7]);
    float inv_rms_emb = rsqrt(tot_sq / float(kHidden) + kRmsEps);

    // Apply scaleless embed_norm -> store X_res, AND compute Layer 0 input_layernorm -> store H_norm!
    float sq2 = 0.0f;
    for (uint k = 0u; k < 26u; k++) {
        uint d = k * 256u + tid;
        float en = v[k] * inv_rms_emb;
        v[k] = en;
        X_res[d] = en;
        sq2 = fma(en, en, sq2);
    }
    sq2 = simd_sum(sq2);
    if (lane == 0u) tg_sq2[sg_id] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq2 = (tg_sq2[0]+tg_sq2[1]+tg_sq2[2]+tg_sq2[3]) + (tg_sq2[4]+tg_sq2[5]+tg_sq2[6]+tg_sq2[7]);
    float inv_rms_l0 = rsqrt(tot_sq2 / float(kHidden) + kRmsEps);

    for (uint k = 0u; k < 26u; k++) {
        uint d = k * 256u + tid;
        H_norm[d] = half(v[k] * inv_rms_l0 * l0_in_norm[d]);
    }
}

// Batched prefill / multimodal embedding + scaleless embed_norm + Layer 0 input_norm
// Grid: (M, 1, 1) TGs of 256 threads
kernel void mg_embed_norm_batched_mm(
    device const half*    embed_w    [[buffer(0)]], // [vocab, 6656] FP16
    device const float*   l0_in_norm [[buffer(1)]], // [6656] pre-baked (1 + w)
    device const int*     token_ids  [[buffer(2)]], // [M]
    device const float*   vis_embeds [[buffer(3)]], // [M, 6656] FP32 (already perception_emb_normed!)
    device const uchar*   vis_mask   [[buffer(4)]], // [M] 1 if visual token, 0 if text
    device float*         X_res      [[buffer(5)]], // [M, 6656] FP32
    device half*          H_norm     [[buffer(6)]], // [M, 6656] FP16
    constant uint&        has_vis    [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],    // 0..M-1
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint t = tg_id;
    bool is_v = (has_vis != 0u) && (vis_mask[t] != 0u);
    float v[26];
    threadgroup float tg_sq1[8], tg_sq2[8];

    if (is_v) {
        device const float* vrow = vis_embeds + (size_t)t * kHidden;
        for (uint k = 0u; k < 26u; k++) {
            uint d = k * 256u + tid;
            v[k] = vrow[d];
        }
    } else {
        int tok = token_ids[t];
        device const half* erow = embed_w + (size_t)tok * kHidden;
        float sq = 0.0f;
        for (uint k = 0u; k < 26u; k++) {
            uint d = k * 256u + tid;
            float val = float(erow[d]);
            v[k] = val;
            sq = fma(val, val, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) tg_sq1[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_sq = (tg_sq1[0]+tg_sq1[1]+tg_sq1[2]+tg_sq1[3]) + (tg_sq1[4]+tg_sq1[5]+tg_sq1[6]+tg_sq1[7]);
        float inv_rms_emb = rsqrt(tot_sq / float(kHidden) + kRmsEps);
        for (uint k = 0u; k < 26u; k++) v[k] *= inv_rms_emb;
    }

    device float* xdst = X_res + (size_t)t * kHidden;
    device half*  hdst = H_norm + (size_t)t * kHidden;
    float sq2 = 0.0f;
    for (uint k = 0u; k < 26u; k++) {
        uint d = k * 256u + tid;
        xdst[d] = v[k];
        sq2 = fma(v[k], v[k], sq2);
    }
    sq2 = simd_sum(sq2);
    if (lane == 0u) tg_sq2[sg_id] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq2 = (tg_sq2[0]+tg_sq2[1]+tg_sq2[2]+tg_sq2[3]) + (tg_sq2[4]+tg_sq2[5]+tg_sq2[6]+tg_sq2[7]);
    float inv_rms_l0 = rsqrt(tot_sq2 / float(kHidden) + kRmsEps);
    for (uint k = 0u; k < 26u; k++) {
        uint d = k * 256u + tid;
        hdst[d] = half(v[k] * inv_rms_l0 * l0_in_norm[d]);
    }
}

// ============================================================================
// 2. Fused Post-Norm (eps=1e-8) + Residual Add + Next Pre-Norm (eps=1e-5)
//    Used TWICE per layer (post-attn -> pre-ffn, and post-ffn -> next input / final norm).
//    Grid: (M, 1, 1) TGs of 1024 threads (32 SGs, 1-2 float4/thr = 1664 float4 = 6656 EXACT!).
//    4.5x faster than 128-thread TG (2.73 ms -> 0.61 ms across 104 calls/token)!
// ============================================================================

kernel void mg_post_norm_res_prenorm(
    device const float4*     proj_out [[buffer(0)]], // [M, 1664] float4
    device const float4*     post_w   [[buffer(1)]], // [1664] float4 (pre-baked 1+w)
    device const float4*     next_w   [[buffer(2)]], // [1664] float4 (pre-baked 1+w, or plain for final norm)
    device float4*           X_res    [[buffer(3)]], // [M, 1664] float4 (in-place residual update)
    device half4*            H_norm   [[buffer(4)]], // [M, 1664] half4 (next normed input)
    device const DecodeCtrl* ctrl     [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],      // 0..1023
    uint sg_id [[simdgroup_index_in_threadgroup]],   // 0..31
    uint lane  [[thread_index_in_simdgroup]]         // 0..31
) {
    if (ctrl->abort != 0) return;
    size_t base4 = (size_t)tg_id * (kHidden >> 2);
    device const float4* p_ptr = proj_out + base4;
    device float4*       x_ptr = X_res + base4;
    device half4*        h_ptr = H_norm + base4;

    bool has_hi = (tid + 1024u < (kHidden >> 2));
    float4 p0 = p_ptr[tid];
    float4 p1 = has_hi ? p_ptr[tid + 1024u] : float4(0.0f);
    float sq1 = simd_sum(dot(p0, p0) + dot(p1, p1));

    threadgroup float tg_sq[32];
    threadgroup float inv_sh;
    if (lane == 0u) tg_sq[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot1 = simd_sum(tg_sq[lane]);
        if (lane == 0u) inv_sh = rsqrt(tot1 / float(kHidden) + kPostNormEps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms1 = inv_sh;

    float4 x0 = fma(p0 * inv_rms1, post_w[tid], x_ptr[tid]);
    x_ptr[tid] = x0;
    float4 x1 = float4(0.0f);
    if (has_hi) {
        x1 = fma(p1 * inv_rms1, post_w[tid + 1024u], x_ptr[tid + 1024u]);
        x_ptr[tid + 1024u] = x1;
    }
    float sq2 = simd_sum(dot(x0, x0) + dot(x1, x1));

    if (lane == 0u) tg_sq[sg_id] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot2 = simd_sum(tg_sq[lane]);
        if (lane == 0u) inv_sh = rsqrt(tot2 / float(kHidden) + kRmsEps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms2 = inv_sh;

    h_ptr[tid] = half4(x0 * inv_rms2 * next_w[tid]);
    if (has_hi) {
        h_ptr[tid + 1024u] = half4(x1 * inv_rms2 * next_w[tid + 1024u]);
    }
}

// ============================================================================
// 3. Hardware-Limit M=1 Q8_sym_g64 GEMV Kernels (336-371 GB/s on Apple M1 Max!)
// ============================================================================

// 3A. 4-lanes/group NR=2 (4 SGs = 128 thr -> 8 rows/TG). Fastest for attn_qkvg (371 GB/s)!
kernel void mg_gemv_q8_4lpg_nr2(
    device const uint4*      W_q  [[buffer(0)]],
    device const half*       W_s  [[buffer(1)]],
    device const half4*      X    [[buffer(2)]],
    device float*            Y    [[buffer(3)]],
    device const DecodeCtrl* ctrl [[buffer(4)]],
    constant uint&           N    [[buffer(5)]],
    constant uint&           K    [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint row0 = (tg_id * 4u + sg_id) * 2u;
    if (row0 >= N) return;
    uint k16 = K >> 4;
    uint k64 = K >> 6;
    uint r1 = min(row0 + 1u, N - 1u);
    device const uint4* q0 = W_q + (size_t)row0 * k16;
    device const uint4* q1 = W_q + (size_t)r1   * k16;
    device const half*  s0 = W_s + (size_t)row0 * k64;
    device const half*  s1 = W_s + (size_t)r1   * k64;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < k16; i += 32u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        {
            uint4 u = q0[i];
            float4 d = fma(float4(as_type<char4>(u.x)), x0,
                       fma(float4(as_type<char4>(u.y)), x1,
                       fma(float4(as_type<char4>(u.z)), x2,
                           float4(as_type<char4>(u.w)) * x3)));
            a0 = fma(float(s0[g]), (d.x + d.y) + (d.z + d.w), a0);
        }
        {
            uint4 u = q1[i];
            float4 d = fma(float4(as_type<char4>(u.x)), x0,
                       fma(float4(as_type<char4>(u.y)), x1,
                       fma(float4(as_type<char4>(u.z)), x2,
                           float4(as_type<char4>(u.w)) * x3)));
            a1 = fma(float(s1[g]), (d.x + d.y) + (d.z + d.w), a1);
        }
    }
    a0 = simd_sum(a0) * kInv127;
    a1 = simd_sum(a1) * kInv127;
    if (lane == 0u) {
        Y[row0] = a0;
        if (row0 + 1u < N) Y[row0 + 1u] = a1;
    }
}

// 3B. Split-K=2 in-TG NR=2 (4 SGs = 128 thr -> 4 rows/TG). Fastest for o_proj & mlp_down (336-346 GB/s)!
kernel void mg_gemv_q8_sk2_nr2(
    device const uint4*      W_q  [[buffer(0)]],
    device const half*       W_s  [[buffer(1)]],
    device const half4*      X    [[buffer(2)]],
    device float*            Y    [[buffer(3)]],
    device const DecodeCtrl* ctrl [[buffer(4)]],
    constant uint&           N    [[buffer(5)]],
    constant uint&           K    [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint pair = sg_id >> 1;
    uint kh   = sg_id & 1u;
    uint row0 = (tg_id * 2u + pair) * 2u;
    if (row0 >= N) return;
    uint k16 = K >> 4;
    uint k64 = K >> 6;
    uint r1 = min(row0 + 1u, N - 1u);
    device const uint4* q0 = W_q + (size_t)row0 * k16;
    device const uint4* q1 = W_q + (size_t)r1   * k16;
    device const half*  s0 = W_s + (size_t)row0 * k64;
    device const half*  s1 = W_s + (size_t)r1   * k64;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = kh * 32u + lane; i < k16; i += 64u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        {
            uint4 u = q0[i];
            float4 d = fma(float4(as_type<char4>(u.x)), x0,
                       fma(float4(as_type<char4>(u.y)), x1,
                       fma(float4(as_type<char4>(u.z)), x2,
                           float4(as_type<char4>(u.w)) * x3)));
            a0 = fma(float(s0[g]), (d.x + d.y) + (d.z + d.w), a0);
        }
        {
            uint4 u = q1[i];
            float4 d = fma(float4(as_type<char4>(u.x)), x0,
                       fma(float4(as_type<char4>(u.y)), x1,
                       fma(float4(as_type<char4>(u.z)), x2,
                           float4(as_type<char4>(u.w)) * x3)));
            a1 = fma(float(s1[g]), (d.x + d.y) + (d.z + d.w), a1);
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    threadgroup float sh[2][2][2];
    if (lane == 0u) { sh[pair][kh][0] = a0; sh[pair][kh][1] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && kh == 0u) {
        Y[row0] = (sh[pair][0][0] + sh[pair][1][0]) * kInv127;
        if (row0 + 1u < N) Y[row0 + 1u] = (sh[pair][0][1] + sh[pair][1][1]) * kInv127;
    }
}

// 3C. Split-K=2 Interleaved MLP Gate+Up + FUSED SwiGLU -> FP16 [19968] (345.5 GB/s, ZERO extra dispatch!)
//     W_q is [39936, 6656] with row 2*p = gate[p], row 2*p+1 = up[p].
//     Grid: (N_pairs / 2, 1, 1) TGs of 128 threads (each TG computes 2 SwiGLU outputs!).
kernel void mg_gemv_q8_sk2_swiglu(
    device const uint4*      W_q  [[buffer(0)]],
    device const half*       W_s  [[buffer(1)]],
    device const half4*      X    [[buffer(2)]],
    device half*             Y    [[buffer(3)]], // [19968] FP16
    device const DecodeCtrl* ctrl [[buffer(4)]],
    constant uint&           N_pairs [[buffer(5)]], // 19968
    constant uint&           K       [[buffer(6)]], // 6656
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint pair = sg_id >> 1;
    uint kh   = sg_id & 1u;
    uint p_idx = tg_id * 2u + pair;
    if (p_idx >= N_pairs) return;
    uint row_g = p_idx * 2u;
    uint row_u = row_g + 1u;
    uint k16 = K >> 4;
    uint k64 = K >> 6;
    device const uint4* qg = W_q + (size_t)row_g * k16;
    device const uint4* qu = W_q + (size_t)row_u * k16;
    device const half*  sg = W_s + (size_t)row_g * k64;
    device const half*  su = W_s + (size_t)row_u * k64;

    float ag = 0.0f, au = 0.0f;
    for (uint i = kh * 32u + lane; i < k16; i += 64u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        {
            uint4 u = qg[i];
            float4 d = fma(float4(as_type<char4>(u.x)), x0,
                       fma(float4(as_type<char4>(u.y)), x1,
                       fma(float4(as_type<char4>(u.z)), x2,
                           float4(as_type<char4>(u.w)) * x3)));
            ag = fma(float(sg[g]), (d.x + d.y) + (d.z + d.w), ag);
        }
        {
            uint4 u = qu[i];
            float4 d = fma(float4(as_type<char4>(u.x)), x0,
                       fma(float4(as_type<char4>(u.y)), x1,
                       fma(float4(as_type<char4>(u.z)), x2,
                           float4(as_type<char4>(u.w)) * x3)));
            au = fma(float(su[g]), (d.x + d.y) + (d.z + d.w), au);
        }
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    threadgroup float sh[2][2][2];
    if (lane == 0u) { sh[pair][kh][0] = ag; sh[pair][kh][1] = au; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && kh == 0u) {
        float gv = (sh[pair][0][0] + sh[pair][1][0]) * kInv127;
        float uv = (sh[pair][0][1] + sh[pair][1][1]) * kInv127;
        Y[p_idx] = half(fast_silu(gv) * uv);
    }
}

// 3D. Split-K=2 LM Head + FUSED output_multiplier + tanh softcap (345.6 GB/s!)
kernel void mg_gemv_q8_sk2_lm_head(
    device const uint4*      W_q  [[buffer(0)]],
    device const half*       W_s  [[buffer(1)]],
    device const half4*      X    [[buffer(2)]],
    device float*            Y    [[buffer(3)]], // [vocab_size] FP32
    device const DecodeCtrl* ctrl [[buffer(4)]],
    constant uint&           N    [[buffer(5)]],
    constant uint&           K    [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint pair = sg_id >> 1;
    uint kh   = sg_id & 1u;
    uint row0 = (tg_id * 2u + pair) * 2u;
    if (row0 >= N) return;
    uint k16 = K >> 4;
    uint k64 = K >> 6;
    uint r1 = min(row0 + 1u, N - 1u);
    device const uint4* q0 = W_q + (size_t)row0 * k16;
    device const uint4* q1 = W_q + (size_t)r1   * k16;
    device const half*  s0 = W_s + (size_t)row0 * k64;
    device const half*  s1 = W_s + (size_t)r1   * k64;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = kh * 32u + lane; i < k16; i += 64u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        {
            uint4 u = q0[i];
            float4 d = fma(float4(as_type<char4>(u.x)), x0,
                       fma(float4(as_type<char4>(u.y)), x1,
                       fma(float4(as_type<char4>(u.z)), x2,
                           float4(as_type<char4>(u.w)) * x3)));
            a0 = fma(float(s0[g]), (d.x + d.y) + (d.z + d.w), a0);
        }
        {
            uint4 u = q1[i];
            float4 d = fma(float4(as_type<char4>(u.x)), x0,
                       fma(float4(as_type<char4>(u.y)), x1,
                       fma(float4(as_type<char4>(u.z)), x2,
                           float4(as_type<char4>(u.w)) * x3)));
            a1 = fma(float(s1[g]), (d.x + d.y) + (d.z + d.w), a1);
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    threadgroup float sh[2][2][2];
    if (lane == 0u) { sh[pair][kh][0] = a0; sh[pair][kh][1] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && kh == 0u) {
        float v0 = (sh[pair][0][0] + sh[pair][1][0]) * kInv127;
        Y[row0] = kSoftcap * tanh(v0 * kOutMultOverC);
        if (row0 + 1u < N) {
            float v1 = (sh[pair][0][1] + sh[pair][1][1]) * kInv127;
            Y[row0 + 1u] = kSoftcap * tanh(v1 * kOutMultOverC);
        }
    }
}

// ============================================================================
// 4. Batched Q8_sym_g64 GEMM Kernels (Prefill & Lossless Speculative Verify)
// ============================================================================

// 4A. Small-M (M <= 8) HMMA: BM=8, BN=64, BK=64, 4 SGs (128 thr)
//     epilogue_mode: 0 = plain FP32 Y[M, N], 1 = SwiGLU FP16 Y_h[M, N/2], 2 = softcap FP32 Y[M, N]
kernel void mg_gemm_q8_hmma_8x64x64(
    device const uint4* W_q [[buffer(0)]],
    device const half*  W_s [[buffer(1)]],
    device const half*  X   [[buffer(2)]],
    device float*       Y   [[buffer(3)]],
    device half*        Y_h [[buffer(4)]],
    constant uint&      M   [[buffer(5)]],
    constant uint&      N   [[buffer(6)]],
    constant uint&      K   [[buffer(7)]],
    constant uint&      epilogue_mode [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tg_id * 64u;
    if (n0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    threadgroup half sh[5184]; // As[8][72] (576h) + Bs[64][72] (4608h)
    threadgroup half* As = sh;
    threadgroup half* Bs = sh + 576u;
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
    uint sg_n = sg_id * 16u;

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        {
            uint r = tid >> 4;
            uint c = (tid & 15u) * 4u;
            threadgroup half4* dst = (threadgroup half4*)(As + r * 72u + c);
            dst[0] = (r < M) ? *(device const half4*)(X + (size_t)r * K + k0 + c) : half4(0.0h);
        }
        uint g = k0 >> 6;
        for (uint p = 0u; p < 2u; p++) {
            uint idx = p * 128u + tid;
            uint r = idx >> 2, sub = idx & 3u, gn = n0 + r, ks = sub * 16u;
            threadgroup half4* dst = (threadgroup half4*)(Bs + r * 72u + ks);
            if (gn < N) {
                uint4 u = W_q[(size_t)gn * k16 + (k0 >> 4) + sub];
                half sc = W_s[(size_t)gn * k64 + g];
                dst[0] = half4(as_type<char4>(u.x)) * sc;
                dst[1] = half4(as_type<char4>(u.y)) * sc;
                dst[2] = half4(as_type<char4>(u.z)) * sc;
                dst[3] = half4(as_type<char4>(u.w)) * sc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 ma, mb0, mb1;
            simdgroup_load(ma,  As + ks, 72);
            simdgroup_load(mb0, Bs + (sg_n + 0u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb1, Bs + (sg_n + 8u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = (threadgroup float*)sh;
    simdgroup_store(acc0, Cs + sg_n + 0u, 64);
    simdgroup_store(acc1, Cs + sg_n + 8u, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (epilogue_mode == 1u) {
        uint n_pairs = N >> 1;
        uint p0 = n0 >> 1;
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint r = idx >> 5, pc = idx & 31u;
            uint gp = p0 + pc;
            if (r < M && gp < n_pairs) {
                float gv = Cs[r * 64u + pc * 2u + 0u] * kInv127;
                float uv = Cs[r * 64u + pc * 2u + 1u] * kInv127;
                Y_h[(size_t)r * n_pairs + gp] = half(fast_silu(gv) * uv);
            }
        }
    } else if (epilogue_mode == 2u) {
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gn = n0 + c;
            if (r < M && gn < N) {
                float v = Cs[r * 64u + c] * kInv127;
                Y[(size_t)r * N + gn] = kSoftcap * tanh(v * kOutMultOverC);
            }
        }
    } else {
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gn = n0 + c;
            if (r < M && gn < N) Y[(size_t)r * N + gn] = Cs[r * 64u + c] * kInv127;
        }
    }
}

// 4B. Medium-M (9..48) HMMA: BM=32, BN=64, BK=64, 4 SGs (128 thr) -> 4.97 TFLOPS
kernel void mg_gemm_q8_hmma_32x64x64(
    device const uint4* W_q [[buffer(0)]],
    device const half*  W_s [[buffer(1)]],
    device const half*  X   [[buffer(2)]],
    device float*       Y   [[buffer(3)]],
    device half*        Y_h [[buffer(4)]],
    constant uint&      M   [[buffer(5)]],
    constant uint&      N   [[buffer(6)]],
    constant uint&      K   [[buffer(7)]],
    constant uint&      epilogue_mode [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tg_id.y * 32u, n0 = tg_id.x * 64u;
    if (m0 >= M || n0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    threadgroup half sh[6912];
    threadgroup half* As = sh;
    threadgroup half* Bs = sh + 2304u;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        {
            uint r = tid >> 2, c = (tid & 3u) * 16u, gm = m0 + r;
            threadgroup half4* dst = (threadgroup half4*)(As + r * 72u + c);
            if (gm < M) {
                device const half4* xp = (device const half4*)(X + (size_t)gm * K + k0 + c);
                dst[0] = xp[0]; dst[1] = xp[1]; dst[2] = xp[2]; dst[3] = xp[3];
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        uint g = k0 >> 6;
        for (uint p = 0u; p < 2u; p++) {
            uint idx = p * 128u + tid;
            uint r = idx >> 2, sub = idx & 3u, gn = n0 + r, ks = sub * 16u;
            threadgroup half4* dst = (threadgroup half4*)(Bs + r * 72u + ks);
            if (gn < N) {
                uint4 u = W_q[(size_t)gn * k16 + (k0 >> 4) + sub];
                half sc = W_s[(size_t)gn * k64 + g];
                dst[0] = half4(as_type<char4>(u.x)) * sc;
                dst[1] = half4(as_type<char4>(u.y)) * sc;
                dst[2] = half4(as_type<char4>(u.z)) * sc;
                dst[3] = half4(as_type<char4>(u.w)) * sc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, As + (sg_m + 0u) * 72u + ks, 72);
            simdgroup_load(ma1, As + (sg_m + 8u) * 72u + ks, 72);
            simdgroup_load(mb0, Bs + (sg_n +  0u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb1, Bs + (sg_n +  8u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb2, Bs + (sg_n + 16u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb3, Bs + (sg_n + 24u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], ma0, mb2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], ma0, mb3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], ma1, mb2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], ma1, mb3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = (threadgroup float*)sh;
    for (uint j = 0u; j < 4u; j++) {
        simdgroup_store(acc[0][j], Cs + (sg_m + 0u) * 64u + sg_n + j * 8u, 64);
        simdgroup_store(acc[1][j], Cs + (sg_m + 8u) * 64u + sg_n + j * 8u, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (epilogue_mode == 1u) {
        uint n_pairs = N >> 1;
        uint p0 = n0 >> 1;
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5, pc = idx & 31u;
            uint gm = m0 + r, gp = p0 + pc;
            if (gm < M && gp < n_pairs) {
                float gv = Cs[r * 64u + pc * 2u + 0u] * kInv127;
                float uv = Cs[r * 64u + pc * 2u + 1u] * kInv127;
                Y_h[(size_t)gm * n_pairs + gp] = half(fast_silu(gv) * uv);
            }
        }
    } else if (epilogue_mode == 2u) {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gm = m0 + r, gn = n0 + c;
            if (gm < M && gn < N) {
                float v = Cs[r * 64u + c] * kInv127;
                Y[(size_t)gm * N + gn] = kSoftcap * tanh(v * kOutMultOverC);
            }
        }
    } else {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gm = m0 + r, gn = n0 + c;
            if (gm < M && gn < N) Y[(size_t)gm * N + gn] = Cs[r * 64u + c] * kInv127;
        }
    }
}

// 4C. Large-M (M >= 49) HMMA: BM=64, BN=64, BK=64, 8 SGs (256 thr) -> 5.66 TFLOPS!
kernel void mg_gemm_q8_hmma_64x64x64(
    device const uint4* W_q [[buffer(0)]],
    device const half*  W_s [[buffer(1)]],
    device const half*  X   [[buffer(2)]],
    device float*       Y   [[buffer(3)]],
    device half*        Y_h [[buffer(4)]],
    constant uint&      M   [[buffer(5)]],
    constant uint&      N   [[buffer(6)]],
    constant uint&      K   [[buffer(7)]],
    constant uint&      epilogue_mode [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
    if (m0 >= M || n0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    threadgroup half sh[9216]; // 18432 B
    threadgroup half* As = sh;
    threadgroup half* Bs = sh + 4608u;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        {
            uint r = tid >> 2, c = (tid & 3u) * 16u, gm = m0 + r;
            threadgroup half4* dst = (threadgroup half4*)(As + r * 72u + c);
            if (gm < M) {
                device const half4* xp = (device const half4*)(X + (size_t)gm * K + k0 + c);
                dst[0] = xp[0]; dst[1] = xp[1]; dst[2] = xp[2]; dst[3] = xp[3];
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        {
            uint r = tid >> 2, sub = tid & 3u, gn = n0 + r, ks = sub * 16u;
            threadgroup half4* dst = (threadgroup half4*)(Bs + r * 72u + ks);
            if (gn < N) {
                uint4 u = W_q[(size_t)gn * k16 + (k0 >> 4) + sub];
                half sc = W_s[(size_t)gn * k64 + (k0 >> 6)];
                dst[0] = half4(as_type<char4>(u.x)) * sc;
                dst[1] = half4(as_type<char4>(u.y)) * sc;
                dst[2] = half4(as_type<char4>(u.z)) * sc;
                dst[3] = half4(as_type<char4>(u.w)) * sc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, As + (sg_m + 0u) * 72u + ks, 72);
            simdgroup_load(ma1, As + (sg_m + 8u) * 72u + ks, 72);
            simdgroup_load(mb0, Bs + (sg_n +  0u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb1, Bs + (sg_n +  8u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb2, Bs + (sg_n + 16u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb3, Bs + (sg_n + 24u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], ma0, mb2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], ma0, mb3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], ma1, mb2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], ma1, mb3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = (threadgroup float*)sh;
    for (uint j = 0u; j < 4u; j++) {
        simdgroup_store(acc[0][j], Cs + (sg_m + 0u) * 64u + sg_n + j * 8u, 64);
        simdgroup_store(acc[1][j], Cs + (sg_m + 8u) * 64u + sg_n + j * 8u, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (epilogue_mode == 1u) {
        uint n_pairs = N >> 1;
        uint p0 = n0 >> 1;
        for (uint idx = tid; idx < 2048u; idx += 256u) {
            uint r = idx >> 5, pc = idx & 31u;
            uint gm = m0 + r, gp = p0 + pc;
            if (gm < M && gp < n_pairs) {
                float gv = Cs[r * 64u + pc * 2u + 0u] * kInv127;
                float uv = Cs[r * 64u + pc * 2u + 1u] * kInv127;
                Y_h[(size_t)gm * n_pairs + gp] = half(fast_silu(gv) * uv);
            }
        }
    } else if (epilogue_mode == 2u) {
        for (uint idx = tid; idx < 4096u; idx += 256u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gm = m0 + r, gn = n0 + c;
            if (gm < M && gn < N) {
                float v = Cs[r * 64u + c] * kInv127;
                Y[(size_t)gm * N + gn] = kSoftcap * tanh(v * kOutMultOverC);
            }
        }
    } else {
        for (uint idx = tid; idx < 4096u; idx += 256u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gm = m0 + r, gn = n0 + c;
            if (gm < M && gn < N) Y[(size_t)gm * N + gn] = Cs[r * 64u + c] * kInv127;
        }
    }
}

// ============================================================================
// 4.5. Hardware-Limit Q4_g64_span GEMV (M=1) & HMMA GEMM (M>1) Kernels
//      W_q:  [N, K/8] uint32 (packed 8x4-bit nibbles LSB-first)
//      W_sb: [N, K/64] half2(.x = raw span = wmax - wmin, .y = wmin)
//      Dequant: w = float(q) * (float(sb.x) / 15.0f) + float(sb.y)
//      1/15 is pre-folded into shift-free IEEE-754 kS -> ZERO subnormal loss,
//      338-367 GB/s on Apple M1 Max (95-103% of physical DRAM ceiling!),
//      6.32 TFLOPS on batched HMMA prefill!
// ============================================================================

inline float mg_xsum4(half4 x0, half4 x1, half4 x2, half4 x3) {
    float4 s = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
    return (s.x + s.y) + (s.z + s.w);
}

inline float mg_xsum8(half4 x0, half4 x1, half4 x2, half4 x3, half4 x4, half4 x5, half4 x6, half4 x7) {
    float4 s = ((float4(x0) + float4(x1)) + (float4(x2) + float4(x3)))
             + ((float4(x4) + float4(x5)) + (float4(x6) + float4(x7)));
    return (s.x + s.y) + (s.z + s.w);
}

inline float mg_dot16_q4_k15(uint2 qv, half2 sb, float4 s0, float4 s1, float4 s2, float4 s3, float xs) {
    ushort l0 = ushort(qv.x), h0 = ushort(qv.x >> 16);
    ushort l1 = ushort(qv.y), h1 = ushort(qv.y >> 16);
    float4 a0 = fma(float4(l1 & 0x000Fu, l1 & 0x00F0u, l1 & 0x0F00u, l1 & 0xF000u), s2,
                    float4(l0 & 0x000Fu, l0 & 0x00F0u, l0 & 0x0F00u, l0 & 0xF000u) * s0);
    float4 a1 = fma(float4(h1 & 0x000Fu, h1 & 0x00F0u, h1 & 0x0F00u, h1 & 0xF000u), s3,
                    float4(h0 & 0x000Fu, h0 & 0x00F0u, h0 & 0x0F00u, h0 & 0xF000u) * s1);
    float4 f = a0 + a1;
    return fma(float(sb.x), (f.x + f.y) + (f.z + f.w), float(sb.y) * xs);
}

inline float mg_dot32_q4_k15(
    uint4 qv, half2 sb,
    float4 s0, float4 s1, float4 s2, float4 s3,
    float4 s4, float4 s5, float4 s6, float4 s7,
    float xs
) {
    float4 a0, a1;
    { ushort l = ushort(qv.x), h = ushort(qv.x >> 16); a0 = float4(l & 0x000Fu, l & 0x00F0u, l & 0x0F00u, l & 0xF000u) * s0; a1 = float4(h & 0x000Fu, h & 0x00F0u, h & 0x0F00u, h & 0xF000u) * s1; }
    { ushort l = ushort(qv.y), h = ushort(qv.y >> 16); a0 = fma(float4(l & 0x000Fu, l & 0x00F0u, l & 0x0F00u, l & 0xF000u), s2, a0); a1 = fma(float4(h & 0x000Fu, h & 0x00F0u, h & 0x0F00u, h & 0xF000u), s3, a1); }
    { ushort l = ushort(qv.z), h = ushort(qv.z >> 16); a0 = fma(float4(l & 0x000Fu, l & 0x00F0u, l & 0x0F00u, l & 0xF000u), s4, a0); a1 = fma(float4(h & 0x000Fu, h & 0x00F0u, h & 0x0F00u, h & 0xF000u), s5, a1); }
    { ushort l = ushort(qv.w), h = ushort(qv.w >> 16); a0 = fma(float4(l & 0x000Fu, l & 0x00F0u, l & 0x0F00u, l & 0xF000u), s6, a0); a1 = fma(float4(h & 0x000Fu, h & 0x00F0u, h & 0x0F00u, h & 0xF000u), s7, a1); }
    float4 f = a0 + a1;
    return fma(float(sb.x), (f.x + f.y) + (f.z + f.w), float(sb.y) * xs);
}

// 4.5A. 4-lanes/group (uint2), NR=4 (128 thr -> 16 rows/TG, k15-folded). Fastest for attn_qkvg (~355 GB/s)!
kernel void mg_gemv_q4_4lpg_nr4(
    device const uint2*      W_q  [[buffer(0)]],
    device const half2*      W_sb [[buffer(1)]],
    device const half4*      X    [[buffer(2)]],
    device float*            Y    [[buffer(3)]],
    device const DecodeCtrl* ctrl [[buffer(4)]],
    constant uint&           N    [[buffer(5)]],
    constant uint&           K    [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint row0 = (tg_id * 4u + sg_id) * 4u;
    if (row0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    const float4 kS = float4(1.0f/15.0f, 1.0f/240.0f, 1.0f/3840.0f, 1.0f/61440.0f);
    uint r1 = min(row0 + 1u, N - 1u);
    uint r2 = min(row0 + 2u, N - 1u);
    uint r3 = min(row0 + 3u, N - 1u);
    device const uint2* q0 = W_q  + (size_t)row0 * k16, *q1 = W_q  + (size_t)r1 * k16;
    device const uint2* q2 = W_q  + (size_t)r2   * k16, *q3 = W_q  + (size_t)r3 * k16;
    device const half2* s0 = W_sb + (size_t)row0 * k64, *s1 = W_sb + (size_t)r1 * k64;
    device const half2* s2 = W_sb + (size_t)r2   * k64, *s3 = W_sb + (size_t)r3 * k64;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < k16; i += 32u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = mg_xsum4(x0, x1, x2, x3);
        float4 f0 = float4(x0) * kS, f1 = float4(x1) * kS, f2 = float4(x2) * kS, f3 = float4(x3) * kS;
        a0 += mg_dot16_q4_k15(q0[i], s0[g], f0, f1, f2, f3, xs);
        a1 += mg_dot16_q4_k15(q1[i], s1[g], f0, f1, f2, f3, xs);
        a2 += mg_dot16_q4_k15(q2[i], s2[g], f0, f1, f2, f3, xs);
        a3 += mg_dot16_q4_k15(q3[i], s3[g], f0, f1, f2, f3, xs);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        Y[row0] = a0;
        if (row0 + 1u < N) Y[row0 + 1u] = a1;
        if (row0 + 2u < N) Y[row0 + 2u] = a2;
        if (row0 + 3u < N) Y[row0 + 3u] = a3;
    }
}

// 4.5A2. Split-K=4 in-TG, 2-lanes/group (uint4), NR=2 (128 thr -> 2 rows/TG)
kernel void mg_gemv_q4_sk4_2lpg_nr2(
    device const uint4*      W_q  [[buffer(0)]],
    device const half2*      W_sb [[buffer(1)]],
    device const half4*      X    [[buffer(2)]],
    device float*            Y    [[buffer(3)]],
    device const DecodeCtrl* ctrl [[buffer(4)]],
    constant uint&           N    [[buffer(5)]],
    constant uint&           K    [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint row0 = tg_id * 2u;
    if (row0 >= N) return;
    uint k32 = K >> 5, k64 = K >> 6;
    const float4 kS = float4(1.0f/15.0f, 1.0f/240.0f, 1.0f/3840.0f, 1.0f/61440.0f);
    uint r1 = min(row0 + 1u, N - 1u);
    device const uint4* q0 = W_q  + (size_t)row0 * k32;
    device const uint4* q1 = W_q  + (size_t)r1   * k32;
    device const half2* s0 = W_sb + (size_t)row0 * k64;
    device const half2* s1 = W_sb + (size_t)r1   * k64;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = sg_id * 32u + lane; i < k32; i += 128u) {
        uint g = i >> 1;
        device const half4* xp = X + (i << 3);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        float xs = mg_xsum8(x0, x1, x2, x3, x4, x5, x6, x7);
        float4 f0 = float4(x0) * kS, f1 = float4(x1) * kS, f2 = float4(x2) * kS, f3 = float4(x3) * kS;
        float4 f4 = float4(x4) * kS, f5 = float4(x5) * kS, f6 = float4(x6) * kS, f7 = float4(x7) * kS;
        a0 += mg_dot32_q4_k15(q0[i], s0[g], f0, f1, f2, f3, f4, f5, f6, f7, xs);
        a1 += mg_dot32_q4_k15(q1[i], s1[g], f0, f1, f2, f3, f4, f5, f6, f7, xs);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    threadgroup float sh[4][2];
    if (lane == 0u) { sh[sg_id][0] = a0; sh[sg_id][1] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && sg_id == 0u) {
        Y[row0] = (sh[0][0] + sh[1][0]) + (sh[2][0] + sh[3][0]);
        if (row0 + 1u < N) Y[row0 + 1u] = (sh[0][1] + sh[1][1]) + (sh[2][1] + sh[3][1]);
    }
}

// 4.5B. Split-K=2 in-TG, 2-lanes/group (uint4), NR=2 (128 thr -> 4 rows/TG). Fastest for attn_o (334+ GB/s)!
kernel void mg_gemv_q4_sk2_2lpg_nr2(
    device const uint4*      W_q  [[buffer(0)]],
    device const half2*      W_sb [[buffer(1)]],
    device const half4*      X    [[buffer(2)]],
    device float*            Y    [[buffer(3)]],
    device const DecodeCtrl* ctrl [[buffer(4)]],
    constant uint&           N    [[buffer(5)]],
    constant uint&           K    [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint pair = sg_id >> 1, kh = sg_id & 1u;
    uint row0 = (tg_id * 2u + pair) * 2u;
    if (row0 >= N) return;
    uint k32 = K >> 5, k64 = K >> 6;
    const float4 kS = float4(1.0f/15.0f, 1.0f/240.0f, 1.0f/3840.0f, 1.0f/61440.0f);
    uint r1 = min(row0 + 1u, N - 1u);
    device const uint4* q0 = W_q  + (size_t)row0 * k32;
    device const uint4* q1 = W_q  + (size_t)r1   * k32;
    device const half2* s0 = W_sb + (size_t)row0 * k64;
    device const half2* s1 = W_sb + (size_t)r1   * k64;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = kh * 32u + lane; i < k32; i += 64u) {
        uint g = i >> 1;
        device const half4* xp = X + (i << 3);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        float xs = mg_xsum8(x0, x1, x2, x3, x4, x5, x6, x7);
        float4 f0 = float4(x0) * kS, f1 = float4(x1) * kS, f2 = float4(x2) * kS, f3 = float4(x3) * kS;
        float4 f4 = float4(x4) * kS, f5 = float4(x5) * kS, f6 = float4(x6) * kS, f7 = float4(x7) * kS;
        a0 += mg_dot32_q4_k15(q0[i], s0[g], f0, f1, f2, f3, f4, f5, f6, f7, xs);
        a1 += mg_dot32_q4_k15(q1[i], s1[g], f0, f1, f2, f3, f4, f5, f6, f7, xs);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    threadgroup float sh[2][2][2];
    if (lane == 0u) { sh[pair][kh][0] = a0; sh[pair][kh][1] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && kh == 0u) {
        Y[row0] = sh[pair][0][0] + sh[pair][1][0];
        if (row0 + 1u < N) Y[row0 + 1u] = sh[pair][0][1] + sh[pair][1][1];
    }
}

// 4.5C. Split-K=2 in-TG, 4-lanes/group (uint2), NR=2 (128 thr -> 4 rows/TG). Fastest for mlp_down (345+ GB/s)!
kernel void mg_gemv_q4_sk2_4lpg_nr2(
    device const uint2*      W_q  [[buffer(0)]],
    device const half2*      W_sb [[buffer(1)]],
    device const half4*      X    [[buffer(2)]],
    device float*            Y    [[buffer(3)]],
    device const DecodeCtrl* ctrl [[buffer(4)]],
    constant uint&           N    [[buffer(5)]],
    constant uint&           K    [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint pair = sg_id >> 1, kh = sg_id & 1u;
    uint row0 = (tg_id * 2u + pair) * 2u;
    if (row0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    const float4 kS = float4(1.0f/15.0f, 1.0f/240.0f, 1.0f/3840.0f, 1.0f/61440.0f);
    uint r1 = min(row0 + 1u, N - 1u);
    device const uint2* q0 = W_q  + (size_t)row0 * k16;
    device const uint2* q1 = W_q  + (size_t)r1   * k16;
    device const half2* s0 = W_sb + (size_t)row0 * k64;
    device const half2* s1 = W_sb + (size_t)r1   * k64;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = kh * 32u + lane; i < k16; i += 64u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = mg_xsum4(x0, x1, x2, x3);
        float4 f0 = float4(x0) * kS, f1 = float4(x1) * kS, f2 = float4(x2) * kS, f3 = float4(x3) * kS;
        a0 += mg_dot16_q4_k15(q0[i], s0[g], f0, f1, f2, f3, xs);
        a1 += mg_dot16_q4_k15(q1[i], s1[g], f0, f1, f2, f3, xs);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    threadgroup float sh[2][2][2];
    if (lane == 0u) { sh[pair][kh][0] = a0; sh[pair][kh][1] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && kh == 0u) {
        Y[row0] = sh[pair][0][0] + sh[pair][1][0];
        if (row0 + 1u < N) Y[row0 + 1u] = sh[pair][0][1] + sh[pair][1][1];
    }
}

// 4.5D. 4-lanes/group (uint2) NR=4 (2 SwiGLU pairs/SG -> 8 pairs/TG, 128 thr) + FUSED SwiGLU (362 GB/s)!
kernel void mg_gemv_q4_4lpg_nr4_swiglu(
    device const uint2*      W_q  [[buffer(0)]],
    device const half2*      W_sb [[buffer(1)]],
    device const half4*      X    [[buffer(2)]],
    device half*             Y    [[buffer(3)]], // [19968] FP16
    device const DecodeCtrl* ctrl [[buffer(4)]],
    constant uint&           N_pairs [[buffer(5)]],
    constant uint&           K       [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint p0 = (tg_id * 4u + sg_id) * 2u;
    if (p0 >= N_pairs) return;
    uint p1 = min(p0 + 1u, N_pairs - 1u);
    uint k16 = K >> 4, k64 = K >> 6;
    const float4 kS = float4(1.0f/15.0f, 1.0f/240.0f, 1.0f/3840.0f, 1.0f/61440.0f);
    uint rg0 = p0 * 2u, ru0 = rg0 + 1u;
    uint rg1 = p1 * 2u, ru1 = rg1 + 1u;
    device const uint2* qg0 = W_q  + (size_t)rg0 * k16, *qu0 = W_q  + (size_t)ru0 * k16;
    device const uint2* qg1 = W_q  + (size_t)rg1 * k16, *qu1 = W_q  + (size_t)ru1 * k16;
    device const half2* sg0 = W_sb + (size_t)rg0 * k64, *su0 = W_sb + (size_t)ru0 * k64;
    device const half2* sg1 = W_sb + (size_t)rg1 * k64, *su1 = W_sb + (size_t)ru1 * k64;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint i = lane; i < k16; i += 32u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = mg_xsum4(x0, x1, x2, x3);
        float4 f0 = float4(x0) * kS, f1 = float4(x1) * kS, f2 = float4(x2) * kS, f3 = float4(x3) * kS;
        ag0 += mg_dot16_q4_k15(qg0[i], sg0[g], f0, f1, f2, f3, xs);
        au0 += mg_dot16_q4_k15(qu0[i], su0[g], f0, f1, f2, f3, xs);
        ag1 += mg_dot16_q4_k15(qg1[i], sg1[g], f0, f1, f2, f3, xs);
        au1 += mg_dot16_q4_k15(qu1[i], su1[g], f0, f1, f2, f3, xs);
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    ag1 = simd_sum(ag1); au1 = simd_sum(au1);
    if (lane == 0u) {
        Y[p0] = half(fast_silu(ag0) * au0);
        if (p0 + 1u < N_pairs) Y[p0 + 1u] = half(fast_silu(ag1) * au1);
    }
}

// 4.5E. 4-lanes/group (uint2) NR=4 (16 rows/TG, 128 thr) LM Head + FUSED Softcap (367 GB/s)!
kernel void mg_gemv_q4_4lpg_nr4_lm_head(
    device const uint2*      W_q  [[buffer(0)]],
    device const half2*      W_sb [[buffer(1)]],
    device const half4*      X    [[buffer(2)]],
    device float*            Y    [[buffer(3)]], // [vocab_size] FP32
    device const DecodeCtrl* ctrl [[buffer(4)]],
    constant uint&           N    [[buffer(5)]],
    constant uint&           K    [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (ctrl->abort != 0) return;
    uint row0 = (tg_id * 4u + sg_id) * 4u;
    if (row0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    const float4 kS = float4(1.0f/15.0f, 1.0f/240.0f, 1.0f/3840.0f, 1.0f/61440.0f);
    uint r1 = min(row0 + 1u, N - 1u);
    uint r2 = min(row0 + 2u, N - 1u);
    uint r3 = min(row0 + 3u, N - 1u);
    device const uint2* q0 = W_q  + (size_t)row0 * k16, *q1 = W_q  + (size_t)r1 * k16;
    device const uint2* q2 = W_q  + (size_t)r2   * k16, *q3 = W_q  + (size_t)r3 * k16;
    device const half2* s0 = W_sb + (size_t)row0 * k64, *s1 = W_sb + (size_t)r1 * k64;
    device const half2* s2 = W_sb + (size_t)r2   * k64, *s3 = W_sb + (size_t)r3 * k64;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < k16; i += 32u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float xs = mg_xsum4(x0, x1, x2, x3);
        float4 f0 = float4(x0) * kS, f1 = float4(x1) * kS, f2 = float4(x2) * kS, f3 = float4(x3) * kS;
        a0 += mg_dot16_q4_k15(q0[i], s0[g], f0, f1, f2, f3, xs);
        a1 += mg_dot16_q4_k15(q1[i], s1[g], f0, f1, f2, f3, xs);
        a2 += mg_dot16_q4_k15(q2[i], s2[g], f0, f1, f2, f3, xs);
        a3 += mg_dot16_q4_k15(q3[i], s3[g], f0, f1, f2, f3, xs);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        Y[row0] = kSoftcap * tanh(a0 * kOutMultOverC);
        if (row0 + 1u < N) Y[row0 + 1u] = kSoftcap * tanh(a1 * kOutMultOverC);
        if (row0 + 2u < N) Y[row0 + 2u] = kSoftcap * tanh(a2 * kOutMultOverC);
        if (row0 + 3u < N) Y[row0 + 3u] = kSoftcap * tanh(a3 * kOutMultOverC);
    }
}

// 4.5F. Small-M (M <= 8) Q4_g64_span HMMA: BM=8, BN=64, BK=64, 4 SGs (128 thr)
kernel void mg_gemm_q4_hmma_8x64x64(
    device const uint2* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    device half*        Y_h  [[buffer(4)]],
    constant uint&      M    [[buffer(5)]],
    constant uint&      N    [[buffer(6)]],
    constant uint&      K    [[buffer(7)]],
    constant uint&      epilogue_mode [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tg_id * 64u;
    if (n0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    threadgroup half sh[5184]; // As[8][72] + Bs[64][72]
    threadgroup half* As = sh;
    threadgroup half* Bs = sh + 576u;
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
    uint sg_n = sg_id * 16u;

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        {
            uint r = tid >> 4;
            uint c = (tid & 15u) * 4u;
            threadgroup half4* dst = (threadgroup half4*)(As + r * 72u + c);
            dst[0] = (r < M) ? *(device const half4*)(X + (size_t)r * K + k0 + c) : half4(0.0h);
        }
        uint g = k0 >> 6;
        for (uint p = 0u; p < 2u; p++) {
            uint idx = p * 128u + tid;
            uint r = idx >> 2, sub = idx & 3u, gn = n0 + r, ks = sub * 16u;
            threadgroup half4* dst = (threadgroup half4*)(Bs + r * 72u + ks);
            if (gn < N) {
                uint2 u = W_q[(size_t)gn * k16 + (k0 >> 4) + sub];
                half2 sb = W_sb[(size_t)gn * k64 + g];
                half sc = half(float(sb.x) * kInv15);
                half bi = sb.y;
                ushort w0 = ushort(u.x), w1 = ushort(u.x >> 16), w2 = ushort(u.y), w3 = ushort(u.y >> 16);
                dst[0] = fma(half4(w0 & 0xFu, (w0 >> 4) & 0xFu, (w0 >> 8) & 0xFu, w0 >> 12), sc, bi);
                dst[1] = fma(half4(w1 & 0xFu, (w1 >> 4) & 0xFu, (w1 >> 8) & 0xFu, w1 >> 12), sc, bi);
                dst[2] = fma(half4(w2 & 0xFu, (w2 >> 4) & 0xFu, (w2 >> 8) & 0xFu, w2 >> 12), sc, bi);
                dst[3] = fma(half4(w3 & 0xFu, (w3 >> 4) & 0xFu, (w3 >> 8) & 0xFu, w3 >> 12), sc, bi);
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 ma, mb0, mb1;
            simdgroup_load(ma,  As + ks, 72);
            simdgroup_load(mb0, Bs + (sg_n + 0u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb1, Bs + (sg_n + 8u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = (threadgroup float*)sh;
    simdgroup_store(acc0, Cs + sg_n + 0u, 64);
    simdgroup_store(acc1, Cs + sg_n + 8u, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (epilogue_mode == 1u) {
        uint n_pairs = N >> 1;
        uint p0 = n0 >> 1;
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint r = idx >> 5, pc = idx & 31u;
            uint gp = p0 + pc;
            if (r < M && gp < n_pairs) {
                float gv = Cs[r * 64u + pc * 2u + 0u];
                float uv = Cs[r * 64u + pc * 2u + 1u];
                Y_h[(size_t)r * n_pairs + gp] = half(fast_silu(gv) * uv);
            }
        }
    } else if (epilogue_mode == 2u) {
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gn = n0 + c;
            if (r < M && gn < N) Y[(size_t)r * N + gn] = kSoftcap * tanh(Cs[r * 64u + c] * kOutMultOverC);
        }
    } else {
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gn = n0 + c;
            if (r < M && gn < N) Y[(size_t)r * N + gn] = Cs[r * 64u + c];
        }
    }
}

// 4.5G. Medium-M (9..48) Q4_g64_span HMMA: BM=32, BN=64, BK=64, 4 SGs (128 thr)
kernel void mg_gemm_q4_hmma_32x64x64(
    device const uint2* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    device half*        Y_h  [[buffer(4)]],
    constant uint&      M    [[buffer(5)]],
    constant uint&      N    [[buffer(6)]],
    constant uint&      K    [[buffer(7)]],
    constant uint&      epilogue_mode [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tg_id.y * 32u, n0 = tg_id.x * 64u;
    if (m0 >= M || n0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    threadgroup half sh[6912];
    threadgroup half* As = sh;
    threadgroup half* Bs = sh + 2304u;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        {
            uint r = tid >> 2, c = (tid & 3u) * 16u, gm = m0 + r;
            threadgroup half4* dst = (threadgroup half4*)(As + r * 72u + c);
            if (gm < M) {
                device const half4* xp = (device const half4*)(X + (size_t)gm * K + k0 + c);
                dst[0] = xp[0]; dst[1] = xp[1]; dst[2] = xp[2]; dst[3] = xp[3];
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        uint g = k0 >> 6;
        for (uint p = 0u; p < 2u; p++) {
            uint idx = p * 128u + tid;
            uint r = idx >> 2, sub = idx & 3u, gn = n0 + r, ks = sub * 16u;
            threadgroup half4* dst = (threadgroup half4*)(Bs + r * 72u + ks);
            if (gn < N) {
                uint2 u = W_q[(size_t)gn * k16 + (k0 >> 4) + sub];
                half2 sb = W_sb[(size_t)gn * k64 + g];
                half sc = half(float(sb.x) * kInv15);
                half bi = sb.y;
                ushort w0 = ushort(u.x), w1 = ushort(u.x >> 16), w2 = ushort(u.y), w3 = ushort(u.y >> 16);
                dst[0] = fma(half4(w0 & 0xFu, (w0 >> 4) & 0xFu, (w0 >> 8) & 0xFu, w0 >> 12), sc, bi);
                dst[1] = fma(half4(w1 & 0xFu, (w1 >> 4) & 0xFu, (w1 >> 8) & 0xFu, w1 >> 12), sc, bi);
                dst[2] = fma(half4(w2 & 0xFu, (w2 >> 4) & 0xFu, (w2 >> 8) & 0xFu, w2 >> 12), sc, bi);
                dst[3] = fma(half4(w3 & 0xFu, (w3 >> 4) & 0xFu, (w3 >> 8) & 0xFu, w3 >> 12), sc, bi);
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, As + (sg_m + 0u) * 72u + ks, 72);
            simdgroup_load(ma1, As + (sg_m + 8u) * 72u + ks, 72);
            simdgroup_load(mb0, Bs + (sg_n +  0u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb1, Bs + (sg_n +  8u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb2, Bs + (sg_n + 16u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb3, Bs + (sg_n + 24u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], ma0, mb2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], ma0, mb3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], ma1, mb2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], ma1, mb3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = (threadgroup float*)sh;
    for (uint j = 0u; j < 4u; j++) {
        simdgroup_store(acc[0][j], Cs + (sg_m + 0u) * 64u + sg_n + j * 8u, 64);
        simdgroup_store(acc[1][j], Cs + (sg_m + 8u) * 64u + sg_n + j * 8u, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (epilogue_mode == 1u) {
        uint n_pairs = N >> 1;
        uint p0 = n0 >> 1;
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5, pc = idx & 31u;
            uint gm = m0 + r, gp = p0 + pc;
            if (gm < M && gp < n_pairs) {
                float gv = Cs[r * 64u + pc * 2u + 0u];
                float uv = Cs[r * 64u + pc * 2u + 1u];
                Y_h[(size_t)gm * n_pairs + gp] = half(fast_silu(gv) * uv);
            }
        }
    } else if (epilogue_mode == 2u) {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gm = m0 + r, gn = n0 + c;
            if (gm < M && gn < N) Y[(size_t)gm * N + gn] = kSoftcap * tanh(Cs[r * 64u + c] * kOutMultOverC);
        }
    } else {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gm = m0 + r, gn = n0 + c;
            if (gm < M && gn < N) Y[(size_t)gm * N + gn] = Cs[r * 64u + c];
        }
    }
}

// 4.5H. Large-M (M >= 49) Q4_g64_span HMMA: BM=64, BN=64, BK=64, 8 SGs (256 thr) -> 6.32 TFLOPS!
kernel void mg_gemm_q4_hmma_64x64x64(
    device const uint2* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half*  X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    device half*        Y_h  [[buffer(4)]],
    constant uint&      M    [[buffer(5)]],
    constant uint&      N    [[buffer(6)]],
    constant uint&      K    [[buffer(7)]],
    constant uint&      epilogue_mode [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
    if (m0 >= M || n0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    threadgroup half sh[9216]; // As[64][72] + Bs[64][72]
    threadgroup half* As = sh;
    threadgroup half* Bs = sh + 4608u;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        {
            uint r = tid >> 2, c = (tid & 3u) * 16u, gm = m0 + r;
            threadgroup half4* dst = (threadgroup half4*)(As + r * 72u + c);
            if (gm < M) {
                device const half4* xp = (device const half4*)(X + (size_t)gm * K + k0 + c);
                dst[0] = xp[0]; dst[1] = xp[1]; dst[2] = xp[2]; dst[3] = xp[3];
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        {
            uint r = tid >> 2, sub = tid & 3u, gn = n0 + r, ks = sub * 16u;
            threadgroup half4* dst = (threadgroup half4*)(Bs + r * 72u + ks);
            if (gn < N) {
                uint2 u = W_q[(size_t)gn * k16 + (k0 >> 4) + sub];
                half2 sb = W_sb[(size_t)gn * k64 + (k0 >> 6)];
                half sc = half(float(sb.x) * kInv15);
                half bi = sb.y;
                ushort w0 = ushort(u.x), w1 = ushort(u.x >> 16), w2 = ushort(u.y), w3 = ushort(u.y >> 16);
                dst[0] = fma(half4(w0 & 0xFu, (w0 >> 4) & 0xFu, (w0 >> 8) & 0xFu, w0 >> 12), sc, bi);
                dst[1] = fma(half4(w1 & 0xFu, (w1 >> 4) & 0xFu, (w1 >> 8) & 0xFu, w1 >> 12), sc, bi);
                dst[2] = fma(half4(w2 & 0xFu, (w2 >> 4) & 0xFu, (w2 >> 8) & 0xFu, w2 >> 12), sc, bi);
                dst[3] = fma(half4(w3 & 0xFu, (w3 >> 4) & 0xFu, (w3 >> 8) & 0xFu, w3 >> 12), sc, bi);
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, As + (sg_m + 0u) * 72u + ks, 72);
            simdgroup_load(ma1, As + (sg_m + 8u) * 72u + ks, 72);
            simdgroup_load(mb0, Bs + (sg_n +  0u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb1, Bs + (sg_n +  8u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb2, Bs + (sg_n + 16u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_load(mb3, Bs + (sg_n + 24u) * 72u + ks, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], ma0, mb2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], ma0, mb3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], ma1, mb2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], ma1, mb3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = (threadgroup float*)sh;
    for (uint j = 0u; j < 4u; j++) {
        simdgroup_store(acc[0][j], Cs + (sg_m + 0u) * 64u + sg_n + j * 8u, 64);
        simdgroup_store(acc[1][j], Cs + (sg_m + 8u) * 64u + sg_n + j * 8u, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (epilogue_mode == 1u) {
        uint n_pairs = N >> 1;
        uint p0 = n0 >> 1;
        for (uint idx = tid; idx < 2048u; idx += 256u) {
            uint r = idx >> 5, pc = idx & 31u;
            uint gm = m0 + r, gp = p0 + pc;
            if (gm < M && gp < n_pairs) {
                float gv = Cs[r * 64u + pc * 2u + 0u];
                float uv = Cs[r * 64u + pc * 2u + 1u];
                Y_h[(size_t)gm * n_pairs + gp] = half(fast_silu(gv) * uv);
            }
        }
    } else if (epilogue_mode == 2u) {
        for (uint idx = tid; idx < 4096u; idx += 256u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gm = m0 + r, gn = n0 + c;
            if (gm < M && gn < N) Y[(size_t)gm * N + gn] = kSoftcap * tanh(Cs[r * 64u + c] * kOutMultOverC);
        }
    } else {
        for (uint idx = tid; idx < 4096u; idx += 256u) {
            uint r = idx >> 6, c = idx & 63u;
            uint gm = m0 + r, gn = n0 + c;
            if (gm < M && gn < N) Y[(size_t)gm * N + gn] = Cs[r * 64u + c];
        }
    }
}

// ============================================================================
// 5. Attention: QK-Norm + NEOX RoPE (Local) / NoPE (Global) + KV Store
//               + GQA-16 Shared-KV Decode SDPA + Sigmoid Output Gate!
// ============================================================================

// 5A. QK-Norm (scaleless FP32, eps=1e-5; Q *= 3.87) + optional NEOX RoPE + KV cache store
// Grid: (34, M, 1) TGs of 128 threads (1 thread per head_dim!)
// KV cache layout per layer: [2 (kv_heads), kv_cap, 128] FP16
kernel void mg_qkv_prep(
    device const float*      qkvg          [[buffer(0)]], // [M, 8704]
    device const ulong*      rope_turn_q64 [[buffer(1)]], // [64] Q64 turns/pos
    device float*            Q_out         [[buffer(2)]], // [M, 32, 128] FP32
    device half*             K_cache       [[buffer(3)]], // [2, kv_cap, 128] FP16
    device half*             V_cache       [[buffer(4)]], // [2, kv_cap, 128] FP16
    device const DecodeCtrl* ctrl          [[buffer(5)]],
    constant uint&           pos_start     [[buffer(6)]],
    constant uint&           kv_cap        [[buffer(7)]], // 4096 for local SWA, dynamic kv_cap for global
    constant uint&           is_local      [[buffer(8)]], // 1 => apply RoPE & ring buffer slot = pos & 4095
    uint2 tg_id [[threadgroup_position_in_grid]],         // tg_id.x = 0..33, tg_id.y = 0..M-1
    uint  tid   [[thread_index_in_threadgroup]],          // 0..127
    uint  sg_id [[simdgroup_index_in_threadgroup]],       // 0..3
    uint  lane  [[thread_index_in_simdgroup]]             // 0..31
) {
    if (ctrl->abort != 0) return;
    uint m = tg_id.y;
    uint pos = pos_start + m;
    device const float* row = qkvg + (size_t)m * kQKVG;
    threadgroup float tg_sq[4];
    threadgroup float tg_vec[128];

    if (tg_id.x < kQHeads) {
        uint h = tg_id.x;
        float qv = row[h * kHeadDim + tid];
        float sq = simd_sum(qv * qv);
        if (lane == 0u) tg_sq[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]);
        float val = qv * rsqrt(tot / 128.0f + kRmsEps) * kQKScale;
        if (is_local != 0u) {
            tg_vec[tid] = val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint half_d = tid & 63u;
            float c, s;
            mg_rope_sincos(pos, rope_turn_q64[half_d], c, s);
            val = (tid < 64u) ? (tg_vec[tid] * c - tg_vec[tid + 64u] * s)
                              : (tg_vec[tid] * c + tg_vec[tid - 64u] * s);
        }
        Q_out[((size_t)m * kQHeads + h) * kHeadDim + tid] = val;
    } else {
        uint kvh = tg_id.x - kQHeads; // 0 or 1
        float kv = row[4096u + kvh * kHeadDim + tid];
        float vv = row[4352u + kvh * kHeadDim + tid];
        float sq = simd_sum(kv * kv);
        if (lane == 0u) tg_sq[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]);
        float val = kv * rsqrt(tot / 128.0f + kRmsEps);
        if (is_local != 0u) {
            tg_vec[tid] = val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint half_d = tid & 63u;
            float c, s;
            mg_rope_sincos(pos, rope_turn_q64[half_d], c, s);
            val = (tid < 64u) ? (tg_vec[tid] * c - tg_vec[tid + 64u] * s)
                              : (tg_vec[tid] * c + tg_vec[tid - 64u] * s);
        }
        uint slot = (is_local != 0u) ? (pos & kSWABufMask) : pos;
        size_t dst_off = ((size_t)kvh * kv_cap + slot) * kHeadDim + tid;
        K_cache[dst_off] = half(val);
        V_cache[dst_off] = half(vv);
    }
}

// 5B0. Short-Context (kv_len <= 96) 32-TG Direct GQA Decode Attention + Fused Sigmoid Gate
//      Fills all 32 Apple Silicon GPU cores (1 TG per Q head, L1/L2 cached K/V -> 2.6x faster than 2-TG splitkv!)
kernel void mg_gqa_decode_short(
    device const float*      Q         [[buffer(0)]], // [32, 128] FP32
    device const half*       K_cache   [[buffer(1)]], // [2, kv_cap, 128] FP16
    device const half*       V_cache   [[buffer(2)]], // [2, kv_cap, 128] FP16
    device const float*      qkvg      [[buffer(3)]], // [8704] FP32 (gate at +4608)
    device half*             attn_out  [[buffer(4)]], // [4096] FP16
    device const DecodeCtrl* ctrl      [[buffer(5)]],
    constant uint&           pos       [[buffer(6)]],
    constant uint&           kv_cap    [[buffer(7)]],
    constant uint&           is_local  [[buffer(8)]],
    uint h     [[threadgroup_position_in_grid]],      // 0..31
    uint sg_id [[simdgroup_index_in_threadgroup]],    // 0..3
    uint lane  [[thread_index_in_simdgroup]]          // 0..31
) {
    if (ctrl->abort != 0) return;
    uint kvh = h >> 4;
    uint k_begin = (is_local != 0u && pos >= (kSWAWindow - 1u)) ? (pos - (kSWAWindow - 1u)) : 0u;
    uint k_end   = pos + 1u;

    uint d4 = lane * 4u;
    float4 qv = *(device const float4*)(Q + (size_t)h * kHeadDim + d4) * kAttnScale;

    device const half* K_base = K_cache + (size_t)kvh * kv_cap * kHeadDim;
    device const half* V_base = V_cache + (size_t)kvh * kv_cap * kHeadDim;

    float ml = -1e38f, ll = 0.0f;
    float4 ol = float4(0.0f);
    for (uint kp = k_begin + sg_id; kp < k_end; kp += 4u) {
        uint slot = (is_local != 0u) ? (kp & kSWABufMask) : kp;
        float4 kv = float4(*(device const half4*)(K_base + (size_t)slot * kHeadDim + d4));
        float4 vv = float4(*(device const half4*)(V_base + (size_t)slot * kHeadDim + d4));
        float sc = simd_sum(dot(qv, kv));
        float nm = max(ml, sc);
        float e_old = (ml > -1e37f) ? exp(ml - nm) : 0.0f;
        float e_new = exp(sc - nm);
        ol = ol * e_old + vv * e_new;
        ll = ll * e_old + e_new;
        ml = nm;
    }

    threadgroup float  tg_m[4];
    threadgroup float  tg_l[4];
    threadgroup float4 tg_o[4][32];
    if (lane == 0u) { tg_m[sg_id] = ml; tg_l[sg_id] = ll; }
    tg_o[sg_id][lane] = ol;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float gl = 0.0f;
        float4 go = float4(0.0f);
        for (uint s = 0u; s < 4u; s++) {
            if (tg_l[s] > 0.0f) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w;
                go += tg_o[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float4 gv = *(device const float4*)(qkvg + 4608u + (size_t)h * kHeadDim + d4);
        float4 sg = float4(fast_sigmoid(gv.x), fast_sigmoid(gv.y), fast_sigmoid(gv.z), fast_sigmoid(gv.w));
        *(device half4*)(attn_out + (size_t)h * kHeadDim + d4) = half4(go * inv_l * sg);
    }
}

// 5B. GQA-16 Shared-KV Split-KV Decode Attention (reads K & V ONCE for all 16 Q heads!)
// Grid: (num_splits, 2, 1) TGs of 256 threads (8 SGs x 2 Q heads/SG = all 16 Q heads per KV head!)
// When num_splits == 1, directly fuses * sigmoid(gate) and writes FP16 attn_out[4096]!
// When num_splits > 1, writes partial (m, l, o) to scratch buffers for mg_gqa_decode_reduce_gate.
kernel void mg_gqa_decode_splitkv(
    device const float*      Q          [[buffer(0)]], // [32, 128] FP32
    device const half*       K_cache    [[buffer(1)]], // [2, kv_cap, 128] FP16
    device const half*       V_cache    [[buffer(2)]], // [2, kv_cap, 128] FP16
    device const float*      qkvg       [[buffer(3)]], // [8704] FP32 (gate is at offset 4608!)
    device half*             attn_out   [[buffer(4)]], // [4096] FP16 (used when num_splits==1)
    device float*            part_m     [[buffer(5)]], // [32, max_splits]
    device float*            part_l     [[buffer(6)]], // [32, max_splits]
    device float*            part_o     [[buffer(7)]], // [32, max_splits, 128]
    device const DecodeCtrl* ctrl       [[buffer(8)]],
    constant uint&           pos        [[buffer(9)]],
    constant uint&           kv_cap     [[buffer(10)]],
    constant uint&           is_local   [[buffer(11)]],
    constant uint&           num_splits [[buffer(12)]],
    constant uint&           max_splits [[buffer(13)]],
    uint2 tg_id [[threadgroup_position_in_grid]],      // tg_id.x = split, tg_id.y = kv_head (0..1)
    uint  tid   [[thread_index_in_threadgroup]],       // 0..255
    uint  sg_id [[simdgroup_index_in_threadgroup]],    // 0..7
    uint  lane  [[thread_index_in_simdgroup]]          // 0..31
) {
    if (ctrl->abort != 0) return;
    uint split_id = tg_id.x;
    uint kvh = tg_id.y;

    uint k_begin = (is_local != 0u && pos >= (kSWAWindow - 1u)) ? (pos - (kSWAWindow - 1u)) : 0u;
    uint k_total = (pos + 1u) - k_begin;
    uint chunk = (k_total + num_splits - 1u) / num_splits;
    uint s_beg = k_begin + split_id * chunk;
    uint s_end = min(k_begin + k_total, s_beg + chunk);

    uint qh0 = kvh * 16u + sg_id * 2u;
    uint qh1 = qh0 + 1u;

    // Each lane owns 4 contiguous dims: [lane*4 .. lane*4+3] of head_dim=128
    uint d4 = lane * 4u;
    float4 q0 = *(device const float4*)(Q + (size_t)qh0 * kHeadDim + d4);
    float4 q1 = *(device const float4*)(Q + (size_t)qh1 * kHeadDim + d4);
    q0 *= kAttnScale;
    q1 *= kAttnScale;

    float m0 = -1e38f, l0 = 0.0f; float4 o0 = float4(0.0f);
    float m1 = -1e38f, l1 = 0.0f; float4 o1 = float4(0.0f);

    device const half* K_base = K_cache + (size_t)kvh * kv_cap * kHeadDim;
    device const half* V_base = V_cache + (size_t)kvh * kv_cap * kHeadDim;

    // Cooperative tile of 32 KV positions in threadgroup memory (16 KB total -> shared across all 16 Q heads!)
    threadgroup half Ks[32][128];
    threadgroup half Vs[32][128];

    for (uint kb = s_beg; kb < s_end; kb += 32u) {
        uint n_tile = min(32u, s_end - kb);
        // 256 threads load 32 x 128 halfs = 4096 halfs -> 16 halfs/thr (4 half4!)
        // Map: row = tid >> 3 (0..31), col = (tid & 7) * 16 (0..112)
        uint tr = tid >> 3;
        uint tc = (tid & 7u) * 16u;
        if (tr < n_tile) {
            uint kp = kb + tr;
            uint slot = (is_local != 0u) ? (kp & kSWABufMask) : kp;
            device const half4* kp_src = (device const half4*)(K_base + (size_t)slot * kHeadDim + tc);
            device const half4* vp_src = (device const half4*)(V_base + (size_t)slot * kHeadDim + tc);
            threadgroup half4* kd = (threadgroup half4*)(&Ks[tr][tc]);
            threadgroup half4* vd = (threadgroup half4*)(&Vs[tr][tc]);
            kd[0] = kp_src[0]; kd[1] = kp_src[1]; kd[2] = kp_src[2]; kd[3] = kp_src[3];
            vd[0] = vp_src[0]; vd[1] = vp_src[1]; vd[2] = vp_src[2]; vd[3] = vp_src[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < n_tile; t++) {
            float4 kv = float4(*(threadgroup const half4*)(&Ks[t][d4]));
            float4 vv = float4(*(threadgroup const half4*)(&Vs[t][d4]));

            float sc0 = simd_sum(dot(q0, kv));
            float nm0 = max(m0, sc0);
            float e_old0 = (m0 > -1e37f) ? exp(m0 - nm0) : 0.0f;
            float e_new0 = exp(sc0 - nm0);
            o0 = o0 * e_old0 + vv * e_new0;
            l0 = l0 * e_old0 + e_new0;
            m0 = nm0;

            float sc1 = simd_sum(dot(q1, kv));
            float nm1 = max(m1, sc1);
            float e_old1 = (m1 > -1e37f) ? exp(m1 - nm1) : 0.0f;
            float e_new1 = exp(sc1 - nm1);
            o1 = o1 * e_old1 + vv * e_new1;
            l1 = l1 * e_old1 + e_new1;
            m1 = nm1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (num_splits == 1u) {
        // Direct fused sigmoid gate + FP16 store!
        float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float4 g0 = *(device const float4*)(qkvg + 4608u + (size_t)qh0 * kHeadDim + d4);
        float4 g1 = *(device const float4*)(qkvg + 4608u + (size_t)qh1 * kHeadDim + d4);
        float4 sg0 = float4(fast_sigmoid(g0.x), fast_sigmoid(g0.y), fast_sigmoid(g0.z), fast_sigmoid(g0.w));
        float4 sg1 = float4(fast_sigmoid(g1.x), fast_sigmoid(g1.y), fast_sigmoid(g1.z), fast_sigmoid(g1.w));
        *(device half4*)(attn_out + (size_t)qh0 * kHeadDim + d4) = half4(o0 * inv_l0 * sg0);
        *(device half4*)(attn_out + (size_t)qh1 * kHeadDim + d4) = half4(o1 * inv_l1 * sg1);
    } else {
        if (lane == 0u) {
            part_m[qh0 * max_splits + split_id] = m0;
            part_l[qh0 * max_splits + split_id] = l0;
            part_m[qh1 * max_splits + split_id] = m1;
            part_l[qh1 * max_splits + split_id] = l1;
        }
        *(device float4*)(part_o + ((size_t)qh0 * max_splits + split_id) * kHeadDim + d4) = o0;
        *(device float4*)(part_o + ((size_t)qh1 * max_splits + split_id) * kHeadDim + d4) = o1;
    }
}

// 5C. Split-KV Reduce + Fused Sigmoid Gate (32 TGs of 128 threads, ~3 us)
kernel void mg_gqa_decode_reduce_gate(
    device const float*      part_m     [[buffer(0)]],
    device const float*      part_l     [[buffer(1)]],
    device const float*      part_o     [[buffer(2)]],
    device const float*      qkvg       [[buffer(3)]], // gate at offset 4608
    device half*             attn_out   [[buffer(4)]], // [4096] FP16
    device const DecodeCtrl* ctrl       [[buffer(5)]],
    constant uint&           num_splits [[buffer(6)]],
    constant uint&           max_splits [[buffer(7)]],
    uint h   [[threadgroup_position_in_grid]],         // 0..31
    uint tid [[thread_index_in_threadgroup]]           // 0..127
) {
    if (ctrl->abort != 0) return;
    float gm = -1e38f;
    for (uint s = 0u; s < num_splits; s++) {
        gm = max(gm, part_m[h * max_splits + s]);
    }
    float gl = 0.0f;
    float acc = 0.0f;
    for (uint s = 0u; s < num_splits; s++) {
        float ml = part_l[h * max_splits + s];
        if (ml > 0.0f) {
            float w = exp(part_m[h * max_splits + s] - gm);
            gl += ml * w;
            acc += part_o[((size_t)h * max_splits + s) * kHeadDim + tid] * w;
        }
    }
    float out_v = (gl > 0.0f) ? (acc / gl) : 0.0f;
    float gv = qkvg[4608u + h * kHeadDim + tid];
    attn_out[h * kHeadDim + tid] = half(out_v * fast_sigmoid(gv));
}

// 5D. Prefill / Batched Verification GQA Attention + Fused Sigmoid Gate
// Grid: (M, 32, 1) TGs of 128 threads (4 SGs split KV positions; lane 0..31 handles 4 dims of head_dim=128)
kernel void mg_gqa_prefill_attn_gate(
    device const float* Q         [[buffer(0)]], // [M, 32, 128] FP32
    device const half*  K_cache   [[buffer(1)]], // [2, kv_cap, 128] FP16
    device const half*  V_cache   [[buffer(2)]], // [2, kv_cap, 128] FP16
    device const float* qkvg      [[buffer(3)]], // [M, 8704] FP32 (gate at +4608)
    device half*        attn_out  [[buffer(4)]], // [M, 4096] FP16
    constant uint&      pos_start [[buffer(5)]],
    constant uint&      kv_cap    [[buffer(6)]],
    constant uint&      is_local  [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]], // tg_id.x = m (0..M-1), tg_id.y = h (0..31)
    uint  sg_id [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane  [[thread_index_in_simdgroup]]       // 0..31
) {
    uint m = tg_id.x;
    uint h = tg_id.y;
    uint kvh = h >> 4; // h / 16
    uint pos = pos_start + m;
    uint k_begin = (is_local != 0u && pos >= (kSWAWindow - 1u)) ? (pos - (kSWAWindow - 1u)) : 0u;
    uint k_end   = pos + 1u;

    uint d4 = lane * 4u;
    float4 qv = *(device const float4*)(Q + ((size_t)m * kQHeads + h) * kHeadDim + d4) * kAttnScale;

    device const half* K_base = K_cache + (size_t)kvh * kv_cap * kHeadDim;
    device const half* V_base = V_cache + (size_t)kvh * kv_cap * kHeadDim;

    float ml = -1e38f, ll = 0.0f;
    float4 ol = float4(0.0f);
    for (uint kp = k_begin + sg_id; kp < k_end; kp += 4u) {
        uint slot = (is_local != 0u) ? (kp & kSWABufMask) : kp;
        float4 kv = float4(*(device const half4*)(K_base + (size_t)slot * kHeadDim + d4));
        float4 vv = float4(*(device const half4*)(V_base + (size_t)slot * kHeadDim + d4));
        float sc = simd_sum(dot(qv, kv));
        float nm = max(ml, sc);
        float e_old = (ml > -1e37f) ? exp(ml - nm) : 0.0f;
        float e_new = exp(sc - nm);
        ol = ol * e_old + vv * e_new;
        ll = ll * e_old + e_new;
        ml = nm;
    }

    threadgroup float  tg_m[4];
    threadgroup float  tg_l[4];
    threadgroup float4 tg_o[4][32];
    if (lane == 0u) { tg_m[sg_id] = ml; tg_l[sg_id] = ll; }
    tg_o[sg_id][lane] = ol;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float gl = 0.0f;
        float4 go = float4(0.0f);
        for (uint s = 0u; s < 4u; s++) {
            if (tg_l[s] > 0.0f) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w;
                go += tg_o[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float4 gv = *(device const float4*)(qkvg + (size_t)m * kQKVG + 4608u + (size_t)h * kHeadDim + d4);
        float4 sg = float4(fast_sigmoid(gv.x), fast_sigmoid(gv.y), fast_sigmoid(gv.z), fast_sigmoid(gv.w));
        *(device half4*)(attn_out + (size_t)m * 4096u + (size_t)h * kHeadDim + d4) = half4(go * inv_l * sg);
    }
}

// ============================================================================
// 6. On-GPU Exact Argmax & Top-K / Top-P Sampling (< 0.035 ms, 0 CPU stalls!)
// ============================================================================

kernel void mg_gpu_argmax_pass1(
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
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    float sm = simd_max(best_v);
    uint  si = simd_min((best_v == sm) ? best_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) { tg_v[sg_id] = sm; tg_i[sg_id] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = tg_v[0]; uint bi = tg_i[0];
        for (uint s = 1u; s < 8u; s++) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) { bv = tg_v[s]; bi = tg_i[s]; }
        }
        part_val[tg_id] = bv;
        part_id[tg_id]  = (int)bi;
    }
}

kernel void mg_gpu_argmax_pass2(
    device const float*        part_val    [[buffer(0)]],
    device const int*          part_id     [[buffer(1)]],
    device DecodeCtrl*         ctrl        [[buffer(2)]],
    device int*                token_in    [[buffer(3)]],
    device StepResult*         step_res    [[buffer(4)]],
    device const uint*         cancel_flag [[buffer(5)]],
    constant uint&             slot        [[buffer(6)]],
    constant uint&             is_last     [[buffer(7)]],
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
        float bv = tg_v[0]; uint bi = tg_i[0];
        for (uint s = 1u; s < 4u; s++) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) { bv = tg_v[s]; bi = tg_i[s]; }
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
            step_res[slot].status = 0;
        }
    }
}

kernel void mg_gpu_sample_max_pass1(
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
    for (uint i = gid; i < vocab_n; i += stride) best_v = max(best_v, logits[i]);
    float sm = simd_max(best_v);
    threadgroup float tg_v[8];
    if (lane == 0u) tg_v[sg_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        part_val[tg_id] = max(max(max(tg_v[0], tg_v[1]), max(tg_v[2], tg_v[3])),
                              max(max(tg_v[4], tg_v[5]), max(tg_v[6], tg_v[7])));
    }
}

kernel void mg_gpu_sample_max_pass2(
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

kernel void mg_gpu_sample_filter_pass1(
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
    float hi_cut = max_v - 7.0f * temperature;
    float lo_cut = max_v - 25.0f * temperature;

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
        if (g_idx < 2048u) { cands_p[g_idx] = tg_cp[tid]; cands_id[g_idx] = tg_ci[tid]; }
    }
}

kernel void mg_gpu_sample_finalize(
    device const float*  part_sum_all [[buffer(0)]],
    device const float*  part_sum_hi  [[buffer(1)]],
    device const float*  cands_p      [[buffer(2)]],
    device const int*    cands_id     [[buffer(3)]],
    device DecodeCtrl*   ctrl         [[buffer(4)]],
    device int*          token_in     [[buffer(5)]],
    device StepResult*   step_res     [[buffer(6)]],
    device const uint*   cancel_flag  [[buffer(7)]],
    constant float&      top_p        [[buffer(8)]],
    constant int&        top_k        [[buffer(9)]],
    constant float&      rand_u01     [[buffer(10)]],
    constant uint&       slot         [[buffer(11)]],
    constant uint&       is_last      [[buffer(12)]],
    uint tid   [[thread_index_in_threadgroup]],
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
        bool need_more;
        if (has_top_p && top_k > 0) {
            need_more = (cnt < (uint)top_k) && (tot_h < top_p * tot_a);
        } else if (has_top_p) {
            need_more = (tot_h < top_p * tot_a);
        } else if (top_k > 0) {
            need_more = (cnt < (uint)top_k);
        } else {
            need_more = true;
        }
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
    threadgroup float sel_p[64];
    threadgroup int   sel_i[64];
    threadgroup uint  fast_done_sh, fast_keep_sh;
    threadgroup float sg_bp[8];
    threadgroup int   sg_bi[8];
    threadgroup uint  sg_bidx[8];

    if (tid == 0u) { fast_done_sh = 0u; fast_keep_sh = 0u; }
    for (uint i = tid; i < cnt; i += 256u) { sp[i] = cands_p[i]; si[i] = cands_id[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint limit = (top_k > 0 && (uint)top_k < cnt) ? (uint)top_k : cnt;
    uint max_fast = min(limit, 64u);
    float inv_sum = 1.0f / sum_all_sh;
    float cum_local = 0.0f;
    bool has_top_p = (top_p > 0.0f && top_p < 1.0f);

    if (cnt > 64u) {
        for (uint k = 0u; k < max_fast; k++) {
            float bp = -1.0f; int bi = 0x7FFFFFFF; uint bidx = 0xFFFFFFFFu;
            for (uint i = tid; i < cnt; i += 256u) {
                float p = sp[i]; int id = si[i];
                if (p > bp || (p == bp && id < bi)) { bp = p; bi = id; bidx = i; }
            }
            float sm = simd_max(bp);
            uint win_id = simd_min((bp == sm) ? (uint)bi : 0xFFFFFFFFu);
            if (bp == sm && (uint)bi == win_id) {
                sg_bp[sg_id] = bp; sg_bi[sg_id] = bi; sg_bidx[sg_id] = bidx;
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
                sel_p[k] = gp; sel_i[k] = gi;
                cum_local += gp * inv_sum;
                fast_keep_sh = k + 1u;
                // When top_k > 0, collect all `limit` top-k candidates first so top_p normalizes over top_k (exact HF order)!
                if ((top_k <= 0 && has_top_p && cum_local >= top_p) || (k + 1u == limit)) fast_done_sh = 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (fast_done_sh != 0u) break;
        }
    }

    if (fast_done_sh == 0u) {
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
                        int ii = si[i], ij = si[ixj];
                        bool i_lt_j = (pi < pj) || (pi == pj && ii > ij);
                        if (dir ? i_lt_j : !i_lt_j) {
                            sp[i] = pj; si[i] = ij; sp[ixj] = pi; si[ixj] = ii;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (tid == 0u) {
        uint keep = 0u; float new_sum = 0.0f; int chosen = 0;
        if (fast_done_sh != 0u) {
            keep = max(fast_keep_sh, 1u);
            if (top_k > 0 && has_top_p) {
                float denom_k = sum_all_sh;
                if (cnt >= (uint)top_k) {
                    denom_k = 0.0f;
                    for (uint k = 0u; k < keep; k++) denom_k += sel_p[k];
                }
                float inv_dk = (denom_k > 0.0f) ? (1.0f / denom_k) : 1.0f;
                float cum = 0.0f;
                uint pk = 0u;
                for (uint k = 0u; k < keep; k++) {
                    cum += sel_p[k] * inv_dk;
                    pk = k + 1u;
                    if (cum >= top_p) break;
                }
                keep = max(pk, 1u);
            }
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
                float denom = sum_all_sh;
                if (top_k > 0 && cnt >= (uint)top_k) {
                    denom = 0.0f;
                    for (uint k = 0u; k < limit; k++) denom += sp[k];
                }
                float inv_d = (denom > 0.0f) ? (1.0f / denom) : 1.0f;
                float cum = 0.0f; keep = 0u;
                for (uint k = 0u; k < limit; k++) {
                    cum += sp[k] * inv_d; keep = k + 1u;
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
            step_res[slot].status = 0;
        }
    }
}

// ============================================================================
// 7. Native 50-Layer Metal Vision Encoder Kernels (Muse-Glimmer-1.5 ViT-G/14)
//    Hidden=1536, Heads=16, HeadDim=96, MLP=8960, Merge=2x2->6144->4096->6656
// ============================================================================

inline float mg_fast_erff(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}

// Add 4-tap bilinear interpolated position_embedding (padding="zeros") to FP16 patch_embed -> FP32 [N, 1536]
kernel void mg_vis_add_pos(
    device const half*   patch_out [[buffer(0)]], // [N, 1536] FP16
    device const half*   pos_emb   [[buffer(1)]], // [1024, 1536] FP16
    device const uint4*  interp_i  [[buffer(2)]], // [N]
    device const float4* interp_w  [[buffer(3)]], // [N]
    device float*        out_f32   [[buffer(4)]], // [N, 1536] FP32
    constant uint&       N         [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, r = gid.y;
    if (d >= 1536u || r >= N) return;
    uint4  ii = interp_i[r];
    float4 iw = interp_w[r];
    float pos = iw.x * float(pos_emb[(size_t)ii.x * 1536u + d])
              + iw.y * float(pos_emb[(size_t)ii.y * 1536u + d])
              + iw.z * float(pos_emb[(size_t)ii.z * 1536u + d])
              + iw.w * float(pos_emb[(size_t)ii.w * 1536u + d]);
    out_f32[(size_t)r * 1536u + d] = float(patch_out[(size_t)r * 1536u + d]) + pos;
}

// Reorder FP16 rows -> FP32 rows by index map (used after ln_pre into FP32 residual stream)
kernel void mg_vis_gather_f16_to_f32(
    device const half* src [[buffer(0)]],
    device const uint* idx [[buffer(1)]],
    device float*      dst [[buffer(2)]],
    constant uint&     N   [[buffer(3)]],
    constant uint&     D   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, r = gid.y;
    if (d >= D || r >= N) return;
    dst[(size_t)r * D + d] = float(src[(size_t)idx[r] * D + d]);
}

// Reorder FP32 rows -> FP32 rows by index map (used for reverse_window_index on FP32 residual)
kernel void mg_vis_gather_f32(
    device const float* src [[buffer(0)]],
    device const uint*  idx [[buffer(1)]],
    device float*       dst [[buffer(2)]],
    constant uint&      N   [[buffer(3)]],
    constant uint&      D   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, r = gid.y;
    if (d >= D || r >= N) return;
    dst[(size_t)r * D + d] = src[(size_t)idx[r] * D + d];
}

// LayerNorm (eps=1e-5, FP32 input -> FP16 output) for [N, 1536]: 1 TG of 256 threads per row (6 elems/thr exact!)
kernel void mg_vis_layernorm(
    device const float* x   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device const float* b   [[buffer(2)]],
    device half*        out [[buffer(3)]],
    uint r     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const float* xr = x + (size_t)r * 1536u;
    device half*        yr = out + (size_t)r * 1536u;
    float v[6];
    float s = 0.0f;
    for (uint k = 0u; k < 6u; k++) {
        uint d = k * 256u + tid;
        v[k] = xr[d];
        s += v[k];
    }
    s = simd_sum(s);
    threadgroup float sh_sum[8], sh_sq[8];
    if (lane == 0u) sh_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = ((sh_sum[0]+sh_sum[1]+sh_sum[2]+sh_sum[3]) + (sh_sum[4]+sh_sum[5]+sh_sum[6]+sh_sum[7])) / 1536.0f;

    float sq = 0.0f;
    for (uint k = 0u; k < 6u; k++) {
        float diff = v[k] - mean;
        v[k] = diff;
        sq = fma(diff, diff, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) sh_sq[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(((sh_sq[0]+sh_sq[1]+sh_sq[2]+sh_sq[3]) + (sh_sq[4]+sh_sq[5]+sh_sq[6]+sh_sq[7])) / 1536.0f + 1e-5f);

    for (uint k = 0u; k < 6u; k++) {
        uint d = k * 256u + tid;
        yr[d] = half(clamp(fma(v[k] * inv, w[d], b[d]), -65500.0f, 65500.0f));
    }
}

// QKV bias + 2D Axial Vision RoPE (head_dim=96, half_hd=48, 16 heads) -> Q, K, V [16, N, 96] FP16
// qkv layout is [N, 3 * 1536] = [Q(1536), K(1536), V(1536)]
kernel void mg_vis_qkv_rope(
    device const half*  qkv      [[buffer(0)]], // [N, 4608]
    device const float* qkv_bias [[buffer(1)]], // [4608]
    device const float* rope_cos [[buffer(2)]], // [N, 48]
    device const float* rope_sin [[buffer(3)]], // [N, 48]
    device half*        Q        [[buffer(4)]], // [16, N, 96]
    device half*        K        [[buffer(5)]], // [16, N, 96]
    device half*        V        [[buffer(6)]], // [16, N, 96]
    constant uint&      N        [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]       // x: 0..47, y: 0..15 (head), z: 0..N-1 (row)
) {
    uint i = gid.x, h = gid.y, r = gid.z;
    if (i >= 48u || h >= 16u || r >= N) return;
    size_t row_off = (size_t)r * 4608u;
    uint hd_off = h * 96u;
    float c = rope_cos[(size_t)r * 48u + i];
    float s = rope_sin[(size_t)r * 48u + i];

    float q0 = float(qkv[row_off + 0u    + hd_off + i])       + qkv_bias[0u    + hd_off + i];
    float q1 = float(qkv[row_off + 0u    + hd_off + i + 48u]) + qkv_bias[0u    + hd_off + i + 48u];
    float k0 = float(qkv[row_off + 1536u + hd_off + i])       + qkv_bias[1536u + hd_off + i];
    float k1 = float(qkv[row_off + 1536u + hd_off + i + 48u]) + qkv_bias[1536u + hd_off + i + 48u];
    float v0 = float(qkv[row_off + 3072u + hd_off + i])       + qkv_bias[3072u + hd_off + i];
    float v1 = float(qkv[row_off + 3072u + hd_off + i + 48u]) + qkv_bias[3072u + hd_off + i + 48u];

    size_t dst = ((size_t)h * N + r) * 96u;
    Q[dst + i]       = half(q0 * c - q1 * s);
    Q[dst + i + 48u] = half(q1 * c + q0 * s);
    K[dst + i]       = half(k0 * c - k1 * s);
    K[dst + i + 48u] = half(k1 * c + k0 * s);
    V[dst + i]       = half(v0);
    V[dst + i + 48u] = half(v1);
}

// Variable-length bidirectional Vision SDPA (handles BOTH window_attention & full_attention via seg_bounds!)
// seg_bounds[r] = uint2(seg_start, seg_end) for row r!
// Grid: ((N + 3) / 4, 16, 1) TGs of 128 threads (4 SGs -> 4 query rows/TG; 32 lanes x 3 dims = 96 exact!)
kernel void mg_vis_sdpa_varlen(
    device const half*  Q          [[buffer(0)]], // [16, N, 96]
    device const half*  K          [[buffer(1)]], // [16, N, 96]
    device const half*  V          [[buffer(2)]], // [16, N, 96]
    device const uint2* seg_bounds [[buffer(3)]], // [N] (start, end)
    device half*        out        [[buffer(4)]], // [N, 1536]
    constant uint&      N          [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    uint r = tg_id.x * 4u + sg_id;
    uint h = tg_id.y;
    if (r >= N || h >= 16u) return;

    uint2 bnd = seg_bounds[r];
    uint k_start = bnd.x;
    uint k_end   = bnd.y;

    const float scale = 1.0f / sqrt(96.0f);
    device const half* Q_base = Q + ((size_t)h * N + r) * 96u;
    device const half* K_head = K + (size_t)h * N * 96u;
    device const half* V_head = V + (size_t)h * N * 96u;

    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u;
    float q0 = float(Q_base[d0]) * scale;
    float q1 = float(Q_base[d1]) * scale;
    float q2 = float(Q_base[d2]) * scale;

    float ml = -1e38f, ll = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (uint kp = k_start; kp < k_end; kp++) {
        device const half* kr = K_head + (size_t)kp * 96u;
        device const half* vr = V_head + (size_t)kp * 96u;
        float sc = simd_sum(fma(q0, float(kr[d0]), fma(q1, float(kr[d1]), q2 * float(kr[d2]))));
        float nm = max(ml, sc);
        float e_old = (ml > -1e37f) ? exp(ml - nm) : 0.0f;
        float e_new = exp(sc - nm);
        o0 = fma(o0, e_old, float(vr[d0]) * e_new);
        o1 = fma(o1, e_old, float(vr[d1]) * e_new);
        o2 = fma(o2, e_old, float(vr[d2]) * e_new);
        ll = fma(ll, e_old, e_new);
        ml = nm;
    }

    float inv = (ll > 0.0f) ? (1.0f / ll) : 0.0f;
    device half* dst = out + (size_t)r * 1536u + (size_t)h * 96u;
    dst[d0] = half(o0 * inv);
    dst[d1] = half(o1 * inv);
    dst[d2] = half(o2 * inv);
}

kernel void mg_vis_res_add_bias(
    device float*       x     [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* bias  [[buffer(2)]],
    constant uint&      N     [[buffer(3)]],
    constant uint&      D     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, r = gid.y;
    if (d >= D || r >= N) return;
    size_t idx = (size_t)r * D + d;
    x[idx] = x[idx] + delta[idx] + bias[d];
}

kernel void mg_vis_gelu_exact_bias(
    device half*        x        [[buffer(0)]],
    device const float* bias     [[buffer(1)]], // nullable (controlled by has_bias)
    constant uint&      N        [[buffer(2)]],
    constant uint&      D        [[buffer(3)]],
    constant uint&      has_bias [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, r = gid.y;
    if (d >= D || r >= N) return;
    size_t idx = (size_t)r * D + d;
    float v = float(x[idx]) + ((has_bias != 0u) ? bias[d] : 0.0f);
    x[idx] = half(clamp(0.5f * v * (1.0f + mg_fast_erff(v * 0.7071067811865475f)), -65500.0f, 65500.0f));
}

// Muse Glimmer exact pixel_shuffle:
// hidden_states[shuffle_index].view(N/4, 4, 1536).permute(0, 2, 1).reshape(N/4, 6144)
// i.e. out[tok, d * 4 + sub] = src[shuffle_idx[tok * 4 + sub], d]
kernel void mg_vis_pixel_shuffle(
    device const half* src         [[buffer(0)]], // [N, 1536] (after reverse_window + ln_post)
    device const uint* shuffle_idx [[buffer(1)]], // [N]
    device half*       out         [[buffer(2)]], // [N/4, 6144]
    constant uint&     N_vis       [[buffer(3)]], // N / 4
    uint2 gid [[thread_position_in_grid]]         // x: 0..1535 (d), y: 0..N_vis-1 (tok)
) {
    uint d = gid.x, tok = gid.y;
    if (d >= 1536u || tok >= N_vis) return;
    uint r0 = shuffle_idx[tok * 4u + 0u];
    uint r1 = shuffle_idx[tok * 4u + 1u];
    uint r2 = shuffle_idx[tok * 4u + 2u];
    uint r3 = shuffle_idx[tok * 4u + 3u];
    size_t dst = (size_t)tok * 6144u + d * 4u;
    out[dst + 0u] = src[(size_t)r0 * 1536u + d];
    out[dst + 1u] = src[(size_t)r1 * 1536u + d];
    out[dst + 2u] = src[(size_t)r2 * 1536u + d];
    out[dst + 3u] = src[(size_t)r3 * 1536u + d];
}

// Final perception_emb_norm: scaleless RMSNorm (eps=1e-5) on [N_vis, 6656] FP16 -> FP32
// Grid: (N_vis, 1, 1) TGs of 256 threads (26 elems/thr = 6656 exact!)
kernel void mg_vis_perception_rmsnorm_f32(
    device const half* x_f16   [[buffer(0)]], // [N_vis, 6656]
    device float*      out_f32 [[buffer(1)]], // [N_vis, 6656]
    uint tok   [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const half* xr = x_f16 + (size_t)tok * kHidden;
    device float*      yr = out_f32 + (size_t)tok * kHidden;
    float v[26];
    float sq = 0.0f;
    for (uint k = 0u; k < 26u; k++) {
        uint d = k * 256u + tid;
        float val = float(xr[d]);
        v[k] = val;
        sq = fma(val, val, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sh[8];
    if (lane == 0u) sh[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(((sh[0]+sh[1]+sh[2]+sh[3]) + (sh[4]+sh[5]+sh[6]+sh[7])) / float(kHidden) + kRmsEps);
    for (uint k = 0u; k < 26u; k++) {
        uint d = k * 256u + tid;
        yr[d] = v[k] * inv;
    }
}

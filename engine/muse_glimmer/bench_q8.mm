// Microbenchmark for Apple M1 Max Q8_sym_g64 GEMV (M=1) and simdgroup_matrix GEMM (M>1)
// across exact Muse-Glimmer-1.5-30B matrix dimensions.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <mach/mach_time.h>

static double now_sec() {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

static NSString* kShaderSrc = @R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Layout:
//   W_q: [N, K] int8  (accessed as char4 or uint4 = 16 int8)
//   W_s: [N, K/64] half  (amax per group of 64; actual scale = float(W_s) * (1.0f/127.0f))
//   X:   [M, K] half  (pre-scaled by 1/127 OR we multiply by 1/127 in epilogue/scale)

// Variant A: 4 lanes per 64-weight group (16 bytes/lane = 512 bytes/SG coalesced!), NR=4 rows/SG, 4 SGs/TG (128 thr)
kernel void gemv_q8_4lpg_nr4(
    device const uint4* W_q [[buffer(0)]], // [N, K/16] uint4 (each uint4 = 16 int8)
    device const half*  W_s [[buffer(1)]], // [N, K/64] half
    device const half4* X   [[buffer(2)]], // [K/4] half4
    device float*       Y   [[buffer(3)]], // [N]
    constant uint&      N   [[buffer(4)]],
    constant uint&      K   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * 4u + sg_id) * 4u;
    if (row0 >= N) return;
    uint k16 = K >> 4;
    uint k64 = K >> 6;
    uint r1 = min(row0 + 1u, N - 1u);
    uint r2 = min(row0 + 2u, N - 1u);
    uint r3 = min(row0 + 3u, N - 1u);
    device const uint4* q0 = W_q + (size_t)row0 * k16;
    device const uint4* q1 = W_q + (size_t)r1   * k16;
    device const uint4* q2 = W_q + (size_t)r2   * k16;
    device const uint4* q3 = W_q + (size_t)r3   * k16;
    device const half*  s0 = W_s + (size_t)row0 * k64;
    device const half*  s1 = W_s + (size_t)r1   * k64;
    device const half*  s2 = W_s + (size_t)r2   * k64;
    device const half*  s3 = W_s + (size_t)r3   * k64;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < k16; i += 32u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);

        #define ACC_ROW(QP, SP, ACC) { \
            uint4 u = QP[i]; \
            float4 d = fma(float4(as_type<char4>(u.x)), x0, \
                       fma(float4(as_type<char4>(u.y)), x1, \
                       fma(float4(as_type<char4>(u.z)), x2, \
                           float4(as_type<char4>(u.w)) * x3))); \
            ACC = fma(float(SP[g]), (d.x + d.y) + (d.z + d.w), ACC); \
        }
        ACC_ROW(q0, s0, a0)
        ACC_ROW(q1, s1, a1)
        ACC_ROW(q2, s2, a2)
        ACC_ROW(q3, s3, a3)
        #undef ACC_ROW
    }
    a0 = simd_sum(a0) * (1.0f / 127.0f);
    a1 = simd_sum(a1) * (1.0f / 127.0f);
    a2 = simd_sum(a2) * (1.0f / 127.0f);
    a3 = simd_sum(a3) * (1.0f / 127.0f);
    if (lane == 0u) {
        Y[row0] = a0;
        if (row0 + 1u < N) Y[row0 + 1u] = a1;
        if (row0 + 2u < N) Y[row0 + 2u] = a2;
        if (row0 + 3u < N) Y[row0 + 3u] = a3;
    }
}

// Variant B: 4 lanes/group, NR=2 rows/SG, 4 SGs/TG (128 thr) - higher parallelism for N=6656!
kernel void gemv_q8_4lpg_nr2(
    device const uint4* W_q [[buffer(0)]],
    device const half*  W_s [[buffer(1)]],
    device const half4* X   [[buffer(2)]],
    device float*       Y   [[buffer(3)]],
    constant uint&      N   [[buffer(4)]],
    constant uint&      K   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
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
    a0 = simd_sum(a0) * (1.0f / 127.0f);
    a1 = simd_sum(a1) * (1.0f / 127.0f);
    if (lane == 0u) {
        Y[row0] = a0;
        if (row0 + 1u < N) Y[row0 + 1u] = a1;
    }
}

// Variant C: 4 lanes/group, NR=4, half4 dot + float scale accumulation (2x ALU throughput on Apple Silicon!)
kernel void gemv_q8_4lpg_nr4_hf(
    device const uint4* W_q [[buffer(0)]],
    device const half*  W_s [[buffer(1)]],
    device const half4* X   [[buffer(2)]],
    device float*       Y   [[buffer(3)]],
    constant uint&      N   [[buffer(4)]],
    constant uint&      K   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * 4u + sg_id) * 4u;
    if (row0 >= N) return;
    uint k16 = K >> 4;
    uint k64 = K >> 6;
    uint r1 = min(row0 + 1u, N - 1u);
    uint r2 = min(row0 + 2u, N - 1u);
    uint r3 = min(row0 + 3u, N - 1u);
    device const uint4* q0 = W_q + (size_t)row0 * k16;
    device const uint4* q1 = W_q + (size_t)r1   * k16;
    device const uint4* q2 = W_q + (size_t)r2   * k16;
    device const uint4* q3 = W_q + (size_t)r3   * k16;
    device const half*  s0 = W_s + (size_t)row0 * k64;
    device const half*  s1 = W_s + (size_t)r1   * k64;
    device const half*  s2 = W_s + (size_t)r2   * k64;
    device const half*  s3 = W_s + (size_t)r3   * k64;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < k16; i += 32u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

        #define ACC_ROW_H(QP, SP, ACC) { \
            uint4 u = QP[i]; \
            half4 d = fma(half4(as_type<char4>(u.x)), x0, \
                      fma(half4(as_type<char4>(u.y)), x1, \
                      fma(half4(as_type<char4>(u.z)), x2, \
                          half4(as_type<char4>(u.w)) * x3))); \
            float4 df = float4(d); \
            ACC = fma(float(SP[g]), (df.x + df.y) + (df.z + df.w), ACC); \
        }
        ACC_ROW_H(q0, s0, a0)
        ACC_ROW_H(q1, s1, a1)
        ACC_ROW_H(q2, s2, a2)
        ACC_ROW_H(q3, s3, a3)
        #undef ACC_ROW_H
    }
    a0 = simd_sum(a0) * (1.0f / 127.0f);
    a1 = simd_sum(a1) * (1.0f / 127.0f);
    a2 = simd_sum(a2) * (1.0f / 127.0f);
    a3 = simd_sum(a3) * (1.0f / 127.0f);
    if (lane == 0u) {
        Y[row0] = a0;
        if (row0 + 1u < N) Y[row0 + 1u] = a1;
        if (row0 + 2u < N) Y[row0 + 2u] = a2;
        if (row0 + 3u < N) Y[row0 + 3u] = a3;
    }
}

// Variant D: 4 lanes/group, Split-K=2 in-TG, NR=2 per TG (2 SGs split K, 2 rows/SG -> 4 SGs/TG)
kernel void gemv_q8_sk2_nr2(
    device const uint4* W_q [[buffer(0)]],
    device const half*  W_s [[buffer(1)]],
    device const half4* X   [[buffer(2)]],
    device float*       Y   [[buffer(3)]],
    constant uint&      N   [[buffer(4)]],
    constant uint&      K   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..3: (sg_id>>1) = row pair, (sg_id&1) = k-half
    uint lane  [[thread_index_in_simdgroup]]
) {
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
    threadgroup float sh[2][2][2]; // [pair][kh][row]
    if (lane == 0u) { sh[pair][kh][0] = a0; sh[pair][kh][1] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && kh == 0u) {
        Y[row0] = (sh[pair][0][0] + sh[pair][1][0]) * (1.0f / 127.0f);
        if (row0 + 1u < N) Y[row0 + 1u] = (sh[pair][0][1] + sh[pair][1][1]) * (1.0f / 127.0f);
    }
}

// Variant E: 4 lanes/group, 8 SGs/TG (256 thr), NR=2 per SG (16 rows/TG)
kernel void gemv_q8_8sg_nr2(
    device const uint4* W_q [[buffer(0)]],
    device const half*  W_s [[buffer(1)]],
    device const half4* X   [[buffer(2)]],
    device float*       Y   [[buffer(3)]],
    constant uint&      N   [[buffer(4)]],
    constant uint&      K   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * 8u + sg_id) * 2u;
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
    a0 = simd_sum(a0) * (1.0f / 127.0f);
    a1 = simd_sum(a1) * (1.0f / 127.0f);
    if (lane == 0u) {
        Y[row0] = a0;
        if (row0 + 1u < N) Y[row0 + 1u] = a1;
    }
}

// Variant F: 1-group-per-lane (64 bytes/lane = 4 x uint4, reads W_s ONCE per 64 weights!), NR=2/SG, 4 SGs/TG
kernel void gemv_q8_1gpl_nr2(
    device const uint4* W_q [[buffer(0)]],
    device const half*  W_s [[buffer(1)]],
    device const half4* X   [[buffer(2)]],
    device float*       Y   [[buffer(3)]],
    constant uint&      N   [[buffer(4)]],
    constant uint&      K   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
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
    for (uint g = lane; g < k64; g += 32u) {
        uint base = g << 2;
        device const half4* xp = X + (g << 4);
        float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
        for (uint sub = 0u; sub < 4u; sub++) {
            float4 x0 = float4(xp[sub*4+0]), x1 = float4(xp[sub*4+1]), x2 = float4(xp[sub*4+2]), x3 = float4(xp[sub*4+3]);
            uint4 u0 = q0[base + sub];
            acc0 = fma(float4(as_type<char4>(u0.x)), x0, fma(float4(as_type<char4>(u0.y)), x1, fma(float4(as_type<char4>(u0.z)), x2, fma(float4(as_type<char4>(u0.w)), x3, acc0))));
            uint4 u1 = q1[base + sub];
            acc1 = fma(float4(as_type<char4>(u1.x)), x0, fma(float4(as_type<char4>(u1.y)), x1, fma(float4(as_type<char4>(u1.z)), x2, fma(float4(as_type<char4>(u1.w)), x3, acc1))));
        }
        a0 = fma(float(s0[g]), (acc0.x + acc0.y) + (acc0.z + acc0.w), a0);
        a1 = fma(float(s1[g]), (acc1.x + acc1.y) + (acc1.z + acc1.w), a1);
    }
    a0 = simd_sum(a0) * (1.0f / 127.0f);
    a1 = simd_sum(a1) * (1.0f / 127.0f);
    if (lane == 0u) {
        Y[row0] = a0;
        if (row0 + 1u < N) Y[row0 + 1u] = a1;
    }
}

// Variant G: Batched GEMM with simdgroup_half8x8 -> simdgroup_float8x8 (BM=32, BN=64, BK=64, 4 SGs = 128 thr)
kernel void gemm_q8_hmma_32x64x64(
    device const uint4* W_q [[buffer(0)]], // [N, K/16]
    device const half*  W_s [[buffer(1)]], // [N, K/64]
    device const half*  X   [[buffer(2)]], // [M, K]
    device float*       Y   [[buffer(3)]], // [M, N]
    constant uint&      M   [[buffer(4)]],
    constant uint&      N   [[buffer(5)]],
    constant uint&      K   [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tg_id.y * 32u, n0 = tg_id.x * 64u;
    if (m0 >= M || n0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    threadgroup half As[32][72]; // +8 pad for bank conflicts
    threadgroup half Bs[64][72]; // Bs[k][n]
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;

    for (uint k0 = 0; k0 < K; k0 += 64u) {
        // Load A [32, 64] half: 128 thr -> 16 halfs/thr = 2 iter x 8 halfs
        for (uint p = 0; p < 2u; p++) {
            uint idx = p * 128u + tid;
            uint r = idx >> 3;        // 0..31
            uint c = (idx & 7u) * 8u; // 0,8,..,56
            uint gm = m0 + r;
            if (gm < M) {
                device const half4* xp = (device const half4*)(X + (size_t)gm * K + k0 + c);
                half4 v0 = xp[0], v1 = xp[1];
                As[r][c+0]=v0.x; As[r][c+1]=v0.y; As[r][c+2]=v0.z; As[r][c+3]=v0.w;
                As[r][c+4]=v1.x; As[r][c+5]=v1.y; As[r][c+6]=v1.z; As[r][c+7]=v1.w;
            } else {
                for (uint i = 0; i < 8; i++) As[r][c+i] = half(0.0h);
            }
        }
        // Load B [64(N), 64(K)] -> Bs[k][n]: 128 thr -> 2 iter x 16 weights/thr (1 uint4!)
        uint g = k0 >> 6;
        for (uint p = 0; p < 2u; p++) {
            uint idx = p * 128u + tid;
            uint r = idx >> 2;         // 0..63 (n offset)
            uint sub = idx & 3u;       // 0..3  (k offset / 16)
            uint gn = n0 + r;
            uint ks = sub * 16u;
            if (gn < N) {
                uint4 u = W_q[(size_t)gn * k16 + (k0 >> 4) + sub];
                half sc = half(float(W_s[(size_t)gn * k64 + g]) * (1.0f / 127.0f));
                half4 h0 = half4(as_type<char4>(u.x)) * sc;
                half4 h1 = half4(as_type<char4>(u.y)) * sc;
                half4 h2 = half4(as_type<char4>(u.z)) * sc;
                half4 h3 = half4(as_type<char4>(u.w)) * sc;
                Bs[ks+0][r]=h0.x; Bs[ks+1][r]=h0.y; Bs[ks+2][r]=h0.z; Bs[ks+3][r]=h0.w;
                Bs[ks+4][r]=h1.x; Bs[ks+5][r]=h1.y; Bs[ks+6][r]=h1.z; Bs[ks+7][r]=h1.w;
                Bs[ks+8][r]=h2.x; Bs[ks+9][r]=h2.y; Bs[ks+10][r]=h2.z; Bs[ks+11][r]=h2.w;
                Bs[ks+12][r]=h3.x; Bs[ks+13][r]=h3.y; Bs[ks+14][r]=h3.z; Bs[ks+15][r]=h3.w;
            } else {
                for (uint i = 0; i < 16; i++) Bs[ks+i][r] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb[4];
            simdgroup_load(ma0, &As[sg_m + 0u][ks], 72);
            simdgroup_load(ma1, &As[sg_m + 8u][ks], 72);
            for (uint j = 0; j < 4; j++) simdgroup_load(mb[j], &Bs[ks][sg_n + j * 8u], 72);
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

// Variant H: Small-M (M=1..8) multi-token Q8_sym_g64 GEMV (reads W ONCE for all M tokens!)
kernel void gemv_q8_small_m(
    device const uint4* W_q [[buffer(0)]],
    device const half*  W_s [[buffer(1)]],
    device const half4* X   [[buffer(2)]], // [M, K/4]
    device float*       Y   [[buffer(3)]], // [M, N]
    constant uint&      M   [[buffer(4)]], // <= 8
    constant uint&      N   [[buffer(5)]],
    constant uint&      K   [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4u + sg_id;
    if (row >= N) return;
    uint k16 = K >> 4;
    uint k64 = K >> 6;
    uint k4  = K >> 2;
    device const uint4* qp = W_q + (size_t)row * k16;
    device const half*  sp = W_s + (size_t)row * k64;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint i = lane; i < k16; i += 32u) {
        uint g = i >> 2;
        float sc = float(sp[g]);
        uint4 u = qp[i];
        float4 w0 = float4(as_type<char4>(u.x)) * sc;
        float4 w1 = float4(as_type<char4>(u.y)) * sc;
        float4 w2 = float4(as_type<char4>(u.z)) * sc;
        float4 w3 = float4(as_type<char4>(u.w)) * sc;
        uint xoff = i << 2;
        for (uint m = 0u; m < M; m++) {
            device const half4* xp = X + (size_t)m * k4 + xoff;
            float4 d = fma(w0, float4(xp[0]), fma(w1, float4(xp[1]), fma(w2, float4(xp[2]), w3 * float4(xp[3]))));
            acc[m] += (d.x + d.y) + (d.z + d.w);
        }
    }
    for (uint m = 0u; m < M; m++) {
        float v = simd_sum(acc[m]) * (1.0f / 127.0f);
        if (lane == 0u) Y[(size_t)m * N + row] = v;
    }
}
)";

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kShaderSrc options:opts error:&err];
        if (!lib) { fprintf(stderr, "Compile error: %s\n", err.localizedDescription.UTF8String); return 1; }

        auto mkPso = [&](NSString* name) {
            id<MTLFunction> f = [lib newFunctionWithName:name];
            NSError* e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
            if (!p) fprintf(stderr, "PSO err %s: %s\n", name.UTF8String, e.localizedDescription.UTF8String);
            return p;
        };

        auto p_4l_nr4 = mkPso(@"gemv_q8_4lpg_nr4");
        auto p_4l_nr2 = mkPso(@"gemv_q8_4lpg_nr2");
        auto p_4l_hf  = mkPso(@"gemv_q8_4lpg_nr4_hf");
        auto p_sk2    = mkPso(@"gemv_q8_sk2_nr2");
        auto p_8sg    = mkPso(@"gemv_q8_8sg_nr2");
        auto p_1gpl   = mkPso(@"gemv_q8_1gpl_nr2");
        auto p_hmma   = mkPso(@"gemm_q8_hmma_32x64x64");
        auto p_smallm = mkPso(@"gemv_q8_small_m");

        printf("Device: %s (maxWorkSet=%.2f GB, maxBuf=%.2f GB)\n",
               dev.name.UTF8String, dev.recommendedMaxWorkingSetSize / 1e9, dev.maxBufferLength / 1e9);

        struct Shape { const char* name; uint32_t N; uint32_t K; };
        Shape shapes[] = {
            {"lm_head     ", 202048,  6656},
            {"mlp_gate_up ",  39936,  6656},
            {"mlp_down    ",   6656, 19968},
            {"attn_qkvg   ",   8704,  6656},
            {"attn_o      ",   6656,  4096},
        };

        // Allocate max-sized buffers (lm_head: 202048 * 6656 = 1.345 GB + 42 MB scales)
        size_t max_q = (size_t)202048 * 6656;
        size_t max_s = (size_t)202048 * (6656 / 64) * 2;
        id<MTLBuffer> buf_q = [dev newBufferWithLength:max_q options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_s = [dev newBufferWithLength:max_s options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x = [dev newBufferWithLength:(size_t)512 * 19968 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [dev newBufferWithLength:(size_t)512 * 202048 * 4 options:MTLResourceStorageModeShared];
        memset(buf_q.contents, 3, max_q);
        __fp16* sp = (__fp16*)buf_s.contents;
        for (size_t i = 0; i < max_s / 2; i++) sp[i] = (__fp16)0.5f;
        __fp16* xp = (__fp16*)buf_x.contents;
        for (size_t i = 0; i < 512 * 19968; i++) xp[i] = (__fp16)0.1f;

        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
            rd.initialCapacity = 8;
            id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rd error:nil];
            [rs addAllocation:buf_q]; [rs addAllocation:buf_s]; [rs addAllocation:buf_x]; [rs addAllocation:buf_y];
            [rs commit]; [rs requestResidency]; [q addResidencySet:rs];
        }

        auto bench_gemv = [&](const char* vname, id<MTLComputePipelineState> pso, uint32_t N, uint32_t K,
                              uint32_t tgs, uint32_t tptg, int reps) {
            double bytes = (double)N * (double)K * (1.0 + 2.0 / 64.0);
            // Warmup
            for (int w = 0; w < 3; w++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_q offset:0 atIndex:0];
                [enc setBuffer:buf_s offset:0 atIndex:1];
                [enc setBuffer:buf_x offset:0 atIndex:2];
                [enc setBuffer:buf_y offset:0 atIndex:3];
                [enc setBytes:&N length:4 atIndex:4];
                [enc setBytes:&K length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_q offset:0 atIndex:0];
            [enc setBuffer:buf_s offset:0 atIndex:1];
            [enc setBuffer:buf_x offset:0 atIndex:2];
            [enc setBuffer:buf_y offset:0 atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            for (int r = 0; r < reps; r++) {
                [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double g_dt = (cb.GPUEndTime - cb.GPUStartTime) / reps;
            double bw = (bytes / 1e9) / g_dt;
            printf("    %-14s: %6.3f ms | %6.1f GB/s\n", vname, g_dt * 1e3, bw);
            return g_dt;
        };

        printf("\n=== M=1 Q8_sym_g64 GEMV Benchmark ===\n");
        for (auto& sh : shapes) {
            int reps = (sh.N > 50000) ? 5 : 20;
            printf("  %s [%6u x %5u] (%.1f MB):\n", sh.name, sh.N, sh.K, (double)sh.N * sh.K * 1.03125 / 1e6);
            bench_gemv("4lpg_nr4",    p_4l_nr4, sh.N, sh.K, (sh.N + 15) / 16, 128, reps);
            bench_gemv("4lpg_nr2",    p_4l_nr2, sh.N, sh.K, (sh.N + 7) / 8,   128, reps);
            bench_gemv("4lpg_nr4_hf", p_4l_hf,  sh.N, sh.K, (sh.N + 15) / 16, 128, reps);
            bench_gemv("sk2_nr2",     p_sk2,    sh.N, sh.K, (sh.N + 3) / 4,   128, reps);
            bench_gemv("8sg_nr2",     p_8sg,    sh.N, sh.K, (sh.N + 15) / 16, 256, reps);
            bench_gemv("1gpl_nr2",    p_1gpl,   sh.N, sh.K, (sh.N + 7) / 8,   128, reps);
        }

        printf("\n=== Small-M & Prefill Q8_sym_g64 GEMM (mlp_gate_up [39936 x 6656]) ===\n");
        uint32_t N = 39936, K = 6656;
        double bytes = (double)N * K * 1.03125;
        for (uint32_t M : {1u, 2u, 4u, 8u, 16u, 32u, 128u, 512u}) {
            if (M <= 8) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_smallm];
                [enc setBuffer:buf_q offset:0 atIndex:0]; [enc setBuffer:buf_s offset:0 atIndex:1];
                [enc setBuffer:buf_x offset:0 atIndex:2]; [enc setBuffer:buf_y offset:0 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4]; [enc setBytes:&N length:4 atIndex:5]; [enc setBytes:&K length:4 atIndex:6];
                for (int r = 0; r < 10; r++) {
                    [enc dispatchThreadgroups:MTLSizeMake((N + 3)/4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double dt = (cb.GPUEndTime - cb.GPUStartTime) / 10.0;
                double tflops = (2.0 * M * N * K / 1e12) / dt;
                printf("  small_m M=%3u: %6.3f ms | %6.1f GB/s | %5.2f TFLOPS\n", M, dt * 1e3, (bytes/1e9)/dt, tflops);
            }
            if (M >= 4) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_hmma];
                [enc setBuffer:buf_q offset:0 atIndex:0]; [enc setBuffer:buf_s offset:0 atIndex:1];
                [enc setBuffer:buf_x offset:0 atIndex:2]; [enc setBuffer:buf_y offset:0 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4]; [enc setBytes:&N length:4 atIndex:5]; [enc setBytes:&K length:4 atIndex:6];
                int reps = (M >= 128) ? 3 : 10;
                for (int r = 0; r < reps; r++) {
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63)/64, (M + 31)/32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double dt = (cb.GPUEndTime - cb.GPUStartTime) / reps;
                double tflops = (2.0 * M * N * K / 1e12) / dt;
                printf("  hmma    M=%3u: %6.3f ms | %6.1f GB/s | %5.2f TFLOPS\n", M, dt * 1e3, (bytes/1e9)/dt, tflops);
            }
        }
    }
    return 0;
}

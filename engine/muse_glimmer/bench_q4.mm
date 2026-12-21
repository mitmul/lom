// Realistic DRAM-streaming Microbenchmark for Apple M1 Max Q4_g64_span GEMV & HMMA GEMM
// Streams across multiple distinct layer slices (>256 MB total) to eliminate M1 Max 48 MB SLC bias!
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

static NSString* kShaderSrc = @R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant float kInv15 = 1.0f / 15.0f;

inline float fast_silu(float x) { return x / (1.0f + exp(-x)); }

inline float xsum4(half4 x0, half4 x1, half4 x2, half4 x3) {
    float4 s = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
    return (s.x + s.y) + (s.z + s.w);
}
inline float xsum8(half4 x0, half4 x1, half4 x2, half4 x3, half4 x4, half4 x5, half4 x6, half4 x7) {
    float4 s = ((float4(x0) + float4(x1)) + (float4(x2) + float4(x3)))
             + ((float4(x4) + float4(x5)) + (float4(x6) + float4(x7)));
    return (s.x + s.y) + (s.z + s.w);
}

inline void acc16_q4_fm(
    uint2 qv, half2 sb,
    float4 s0, float4 s1, float4 s2, float4 s3,
    float xs, thread float& aq, thread float& ab
) {
    float4 a0, a1;
    ushort lo0 = ushort(qv.x), hi0 = ushort(qv.x >> 16);
    a0 = float4(lo0 & 0x000Fu, lo0 & 0x00F0u, lo0 & 0x0F00u, lo0 & 0xF000u) * s0;
    a1 = float4(hi0 & 0x000Fu, hi0 & 0x00F0u, hi0 & 0x0F00u, hi0 & 0xF000u) * s1;
    ushort lo1 = ushort(qv.y), hi1 = ushort(qv.y >> 16);
    a0 = fma(float4(lo1 & 0x000Fu, lo1 & 0x00F0u, lo1 & 0x0F00u, lo1 & 0xF000u), s2, a0);
    a1 = fma(float4(hi1 & 0x000Fu, hi1 & 0x00F0u, hi1 & 0x0F00u, hi1 & 0xF000u), s3, a1);
    float4 f = a0 + a1;
    aq = fma(float(sb.x), (f.x + f.y) + (f.z + f.w), aq);
    ab = fma(float(sb.y), xs, ab);
}

inline void acc32_q4_fm(
    uint4 qv, half2 sb,
    float4 s0, float4 s1, float4 s2, float4 s3,
    float4 s4, float4 s5, float4 s6, float4 s7,
    float xs, thread float& aq, thread float& ab
) {
    float4 a0, a1;
    { ushort l=ushort(qv.x), h=ushort(qv.x>>16); a0=float4(l&0xFu,l&0xF0u,l&0xF00u,l&0xF000u)*s0; a1=float4(h&0xFu,h&0xF0u,h&0xF00u,h&0xF000u)*s1; }
    { ushort l=ushort(qv.y), h=ushort(qv.y>>16); a0=fma(float4(l&0xFu,l&0xF0u,l&0xF00u,l&0xF000u),s2,a0); a1=fma(float4(h&0xFu,h&0xF0u,h&0xF00u,h&0xF000u),s3,a1); }
    { ushort l=ushort(qv.z), h=ushort(qv.z>>16); a0=fma(float4(l&0xFu,l&0xF0u,l&0xF00u,l&0xF000u),s4,a0); a1=fma(float4(h&0xFu,h&0xF0u,h&0xF00u,h&0xF000u),s5,a1); }
    { ushort l=ushort(qv.w), h=ushort(qv.w>>16); a0=fma(float4(l&0xFu,l&0xF0u,l&0xF00u,l&0xF000u),s6,a0); a1=fma(float4(h&0xFu,h&0xF0u,h&0xF00u,h&0xF000u),s7,a1); }
    float4 f = a0 + a1;
    aq = fma(float(sb.x), (f.x + f.y) + (f.z + f.w), aq);
    ab = fma(float(sb.y), xs, ab);
}

inline void acc32_q4_hx(
    uint4 qv, half2 sb, device const half4* xp,
    thread float& aq, thread float& ab
) {
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    half4 x0=xp[0], x1=xp[1], x2=xp[2], x3=xp[3], x4=xp[4], x5=xp[5], x6=xp[6], x7=xp[7];
    float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
    float4 a0, a1;
    { ushort l=ushort(qv.x), h=ushort(qv.x>>16); a0=float4(l&0xFu,l&0xF0u,l&0xF00u,l&0xF000u)*(float4(x0)*kS); a1=float4(h&0xFu,h&0xF0u,h&0xF00u,h&0xF000u)*(float4(x1)*kS); }
    { ushort l=ushort(qv.y), h=ushort(qv.y>>16); a0=fma(float4(l&0xFu,l&0xF0u,l&0xF00u,l&0xF000u),float4(x2)*kS,a0); a1=fma(float4(h&0xFu,h&0xF0u,h&0xF00u,h&0xF000u),float4(x3)*kS,a1); }
    { ushort l=ushort(qv.z), h=ushort(qv.z>>16); a0=fma(float4(l&0xFu,l&0xF0u,l&0xF00u,l&0xF000u),float4(x4)*kS,a0); a1=fma(float4(h&0xFu,h&0xF0u,h&0xF00u,h&0xF000u),float4(x5)*kS,a1); }
    { ushort l=ushort(qv.w), h=ushort(qv.w>>16); a0=fma(float4(l&0xFu,l&0xF0u,l&0xF00u,l&0xF000u),float4(x6)*kS,a0); a1=fma(float4(h&0xFu,h&0xF0u,h&0xF00u,h&0xF000u),float4(x7)*kS,a1); }
    float4 f = a0 + a1;
    aq = fma(float(sb.x), (f.x + f.y) + (f.z + f.w), aq);
    ab = fma(float(sb.y), xs, ab);
}

// 1) 4lpg (uint2), NR=2, n_sg dynamic (2 or 4)
kernel void q4_4lpg_nr2(
    device const uint2* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half4* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 2u;
    if (row0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    uint r1 = min(row0 + 1u, N - 1u);
    device const uint2* q0 = W_q + (size_t)row0 * k16;
    device const uint2* q1 = W_q + (size_t)r1   * k16;
    device const half2* s0 = W_sb + (size_t)row0 * k64;
    device const half2* s1 = W_sb + (size_t)r1   * k64;
    float aq0=0, ab0=0, aq1=0, ab1=0;
    for (uint i = lane; i < k16; i += 32u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        half4 x0=xp[0], x1=xp[1], x2=xp[2], x3=xp[3];
        float xs = xsum4(x0,x1,x2,x3);
        float4 f0=float4(x0)*kS, f1=float4(x1)*kS, f2=float4(x2)*kS, f3=float4(x3)*kS;
        acc16_q4_fm(q0[i], s0[g], f0,f1,f2,f3, xs, aq0, ab0);
        acc16_q4_fm(q1[i], s1[g], f0,f1,f2,f3, xs, aq1, ab1);
    }
    float y0 = fma(simd_sum(aq0), kInv15, simd_sum(ab0));
    float y1 = fma(simd_sum(aq1), kInv15, simd_sum(ab1));
    if (lane == 0u) { Y[row0] = y0; if (row0 + 1u < N) Y[row0 + 1u] = y1; }
}

// 2) 4lpg (uint2), NR=4, n_sg dynamic
kernel void q4_4lpg_nr4(
    device const uint2* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half4* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 4u;
    if (row0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    uint r1 = min(row0+1u, N-1u), r2 = min(row0+2u, N-1u), r3 = min(row0+3u, N-1u);
    device const uint2* q0 = W_q + (size_t)row0*k16, *q1 = W_q + (size_t)r1*k16, *q2 = W_q + (size_t)r2*k16, *q3 = W_q + (size_t)r3*k16;
    device const half2* s0 = W_sb + (size_t)row0*k64, *s1 = W_sb + (size_t)r1*k64, *s2 = W_sb + (size_t)r2*k64, *s3 = W_sb + (size_t)r3*k64;
    float aq0=0,ab0=0,aq1=0,ab1=0,aq2=0,ab2=0,aq3=0,ab3=0;
    for (uint i = lane; i < k16; i += 32u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        half4 x0=xp[0], x1=xp[1], x2=xp[2], x3=xp[3];
        float xs = xsum4(x0,x1,x2,x3);
        float4 f0=float4(x0)*kS, f1=float4(x1)*kS, f2=float4(x2)*kS, f3=float4(x3)*kS;
        acc16_q4_fm(q0[i], s0[g], f0,f1,f2,f3, xs, aq0, ab0);
        acc16_q4_fm(q1[i], s1[g], f0,f1,f2,f3, xs, aq1, ab1);
        acc16_q4_fm(q2[i], s2[g], f0,f1,f2,f3, xs, aq2, ab2);
        acc16_q4_fm(q3[i], s3[g], f0,f1,f2,f3, xs, aq3, ab3);
    }
    float y0=fma(simd_sum(aq0),kInv15,simd_sum(ab0)), y1=fma(simd_sum(aq1),kInv15,simd_sum(ab1));
    float y2=fma(simd_sum(aq2),kInv15,simd_sum(ab2)), y3=fma(simd_sum(aq3),kInv15,simd_sum(ab3));
    if (lane == 0u) {
        Y[row0] = y0;
        if (row0+1u < N) Y[row0+1u] = y1;
        if (row0+2u < N) Y[row0+2u] = y2;
        if (row0+3u < N) Y[row0+3u] = y3;
    }
}

// 3) 2lpg (uint4), NR=2, n_sg dynamic
kernel void q4_2lpg_nr2(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half4* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 2u;
    if (row0 >= N) return;
    uint k32 = K >> 5, k64 = K >> 6;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    uint r1 = min(row0+1u, N-1u);
    device const uint4* q0 = W_q + (size_t)row0*k32, *q1 = W_q + (size_t)r1*k32;
    device const half2* s0 = W_sb + (size_t)row0*k64, *s1 = W_sb + (size_t)r1*k64;
    float aq0=0, ab0=0, aq1=0, ab1=0;
    for (uint i = lane; i < k32; i += 32u) {
        uint g = i >> 1;
        device const half4* xp = X + (i << 3);
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
        float4 f0=float4(x0)*kS,f1=float4(x1)*kS,f2=float4(x2)*kS,f3=float4(x3)*kS;
        float4 f4=float4(x4)*kS,f5=float4(x5)*kS,f6=float4(x6)*kS,f7=float4(x7)*kS;
        acc32_q4_fm(q0[i], s0[g], f0,f1,f2,f3,f4,f5,f6,f7, xs, aq0, ab0);
        acc32_q4_fm(q1[i], s1[g], f0,f1,f2,f3,f4,f5,f6,f7, xs, aq1, ab1);
    }
    float y0=fma(simd_sum(aq0),kInv15,simd_sum(ab0)), y1=fma(simd_sum(aq1),kInv15,simd_sum(ab1));
    if (lane == 0u) { Y[row0] = y0; if (row0+1u < N) Y[row0+1u] = y1; }
}

// 4) 2lpg (uint4), NR=4, n_sg dynamic
kernel void q4_2lpg_nr4(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half4* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * n_sg + sg_id) * 4u;
    if (row0 >= N) return;
    uint k32 = K >> 5, k64 = K >> 6;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    uint r1=min(row0+1u,N-1u), r2=min(row0+2u,N-1u), r3=min(row0+3u,N-1u);
    device const uint4* q0=W_q+(size_t)row0*k32, *q1=W_q+(size_t)r1*k32, *q2=W_q+(size_t)r2*k32, *q3=W_q+(size_t)r3*k32;
    device const half2* s0=W_sb+(size_t)row0*k64, *s1=W_sb+(size_t)r1*k64, *s2=W_sb+(size_t)r2*k64, *s3=W_sb+(size_t)r3*k64;
    float aq0=0,ab0=0,aq1=0,ab1=0,aq2=0,ab2=0,aq3=0,ab3=0;
    for (uint i = lane; i < k32; i += 32u) {
        uint g = i >> 1;
        device const half4* xp = X + (i << 3);
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
        float4 f0=float4(x0)*kS,f1=float4(x1)*kS,f2=float4(x2)*kS,f3=float4(x3)*kS;
        float4 f4=float4(x4)*kS,f5=float4(x5)*kS,f6=float4(x6)*kS,f7=float4(x7)*kS;
        acc32_q4_fm(q0[i], s0[g], f0,f1,f2,f3,f4,f5,f6,f7, xs, aq0, ab0);
        acc32_q4_fm(q1[i], s1[g], f0,f1,f2,f3,f4,f5,f6,f7, xs, aq1, ab1);
        acc32_q4_fm(q2[i], s2[g], f0,f1,f2,f3,f4,f5,f6,f7, xs, aq2, ab2);
        acc32_q4_fm(q3[i], s3[g], f0,f1,f2,f3,f4,f5,f6,f7, xs, aq3, ab3);
    }
    float y0=fma(simd_sum(aq0),kInv15,simd_sum(ab0)), y1=fma(simd_sum(aq1),kInv15,simd_sum(ab1));
    float y2=fma(simd_sum(aq2),kInv15,simd_sum(ab2)), y3=fma(simd_sum(aq3),kInv15,simd_sum(ab3));
    if (lane == 0u) {
        Y[row0] = y0;
        if (row0+1u < N) Y[row0+1u] = y1;
        if (row0+2u < N) Y[row0+2u] = y2;
        if (row0+3u < N) Y[row0+3u] = y3;
    }
}

// 5) Split-K=2, 2lpg (uint4), NR=2, 4 SGs (128 thr -> 4 rows/TG)
kernel void q4_sk2_2lpg_nr2(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half4* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint pair = sg_id >> 1, kh = sg_id & 1u;
    uint row0 = (tg_id * 2u + pair) * 2u;
    if (row0 >= N) return;
    uint k32 = K >> 5, k64 = K >> 6;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    uint r1 = min(row0+1u, N-1u);
    device const uint4* q0=W_q+(size_t)row0*k32, *q1=W_q+(size_t)r1*k32;
    device const half2* s0=W_sb+(size_t)row0*k64, *s1=W_sb+(size_t)r1*k64;
    float aq0=0,ab0=0,aq1=0,ab1=0;
    for (uint i = kh * 32u + lane; i < k32; i += 64u) {
        uint g = i >> 1;
        device const half4* xp = X + (i << 3);
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
        float4 f0=float4(x0)*kS,f1=float4(x1)*kS,f2=float4(x2)*kS,f3=float4(x3)*kS;
        float4 f4=float4(x4)*kS,f5=float4(x5)*kS,f6=float4(x6)*kS,f7=float4(x7)*kS;
        acc32_q4_fm(q0[i], s0[g], f0,f1,f2,f3,f4,f5,f6,f7, xs, aq0, ab0);
        acc32_q4_fm(q1[i], s1[g], f0,f1,f2,f3,f4,f5,f6,f7, xs, aq1, ab1);
    }
    float v0=fma(simd_sum(aq0),kInv15,simd_sum(ab0)), v1=fma(simd_sum(aq1),kInv15,simd_sum(ab1));
    threadgroup float sh[2][2][2];
    if (lane == 0u) { sh[pair][kh][0]=v0; sh[pair][kh][1]=v1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && kh == 0u) {
        Y[row0] = sh[pair][0][0] + sh[pair][1][0];
        if (row0+1u < N) Y[row0+1u] = sh[pair][0][1] + sh[pair][1][1];
    }
}

// 6) Split-K=4, 2lpg (uint4), NR=2, 4 SGs (128 thr -> 2 rows/TG — max parallelism for mlp_down N=6656, K=19968!)
kernel void q4_sk4_2lpg_nr2(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half4* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id * 2u;
    if (row0 >= N) return;
    uint k32 = K >> 5, k64 = K >> 6;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    uint r1 = min(row0+1u, N-1u);
    device const uint4* q0=W_q+(size_t)row0*k32, *q1=W_q+(size_t)r1*k32;
    device const half2* s0=W_sb+(size_t)row0*k64, *s1=W_sb+(size_t)r1*k64;
    float aq0=0,ab0=0,aq1=0,ab1=0;
    for (uint i = sg_id * 32u + lane; i < k32; i += 128u) {
        uint g = i >> 1;
        device const half4* xp = X + (i << 3);
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
        float4 f0=float4(x0)*kS,f1=float4(x1)*kS,f2=float4(x2)*kS,f3=float4(x3)*kS;
        float4 f4=float4(x4)*kS,f5=float4(x5)*kS,f6=float4(x6)*kS,f7=float4(x7)*kS;
        acc32_q4_fm(q0[i], s0[g], f0,f1,f2,f3,f4,f5,f6,f7, xs, aq0, ab0);
        acc32_q4_fm(q1[i], s1[g], f0,f1,f2,f3,f4,f5,f6,f7, xs, aq1, ab1);
    }
    float v0=fma(simd_sum(aq0),kInv15,simd_sum(ab0)), v1=fma(simd_sum(aq1),kInv15,simd_sum(ab1));
    threadgroup float sh[4][2];
    if (lane == 0u) { sh[sg_id][0]=v0; sh[sg_id][1]=v1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && sg_id == 0u) {
        Y[row0] = (sh[0][0]+sh[1][0])+(sh[2][0]+sh[3][0]);
        if (row0+1u < N) Y[row0+1u] = (sh[0][1]+sh[1][1])+(sh[2][1]+sh[3][1]);
    }
}

// 7) Split-K=4, 2lpg (uint4), NR=1 (low reg pressure halfx!), 4 SGs -> 1 row/TG!
kernel void q4_sk4_2lpg_nr1_hx(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half4* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id;
    if (row0 >= N) return;
    uint k32 = K >> 5, k64 = K >> 6;
    device const uint4* q0=W_q+(size_t)row0*k32;
    device const half2* s0=W_sb+(size_t)row0*k64;
    float aq0=0,ab0=0;
    for (uint i = sg_id * 32u + lane; i < k32; i += 128u) {
        acc32_q4_hx(q0[i], s0[i >> 1], X + (i << 3), aq0, ab0);
    }
    float v0=fma(simd_sum(aq0),kInv15,simd_sum(ab0));
    threadgroup float sh[4];
    if (lane == 0u) sh[sg_id] = v0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && sg_id == 0u) Y[row0] = (sh[0]+sh[1])+(sh[2]+sh[3]);
}

// 8) Split-K=2, 4lpg (uint2), NR=2, 4 SGs -> 4 rows/TG!
kernel void q4_sk2_4lpg_nr2(
    device const uint2* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half4* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint pair = sg_id >> 1, kh = sg_id & 1u;
    uint row0 = (tg_id * 2u + pair) * 2u;
    if (row0 >= N) return;
    uint k16 = K >> 4, k64 = K >> 6;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    uint r1 = min(row0+1u, N-1u);
    device const uint2* q0=W_q+(size_t)row0*k16, *q1=W_q+(size_t)r1*k16;
    device const half2* s0=W_sb+(size_t)row0*k64, *s1=W_sb+(size_t)r1*k64;
    float aq0=0,ab0=0,aq1=0,ab1=0;
    for (uint i = kh * 32u + lane; i < k16; i += 64u) {
        uint g = i >> 2;
        device const half4* xp = X + (i << 2);
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3];
        float xs = xsum4(x0,x1,x2,x3);
        float4 f0=float4(x0)*kS,f1=float4(x1)*kS,f2=float4(x2)*kS,f3=float4(x3)*kS;
        acc16_q4_fm(q0[i], s0[g], f0,f1,f2,f3, xs, aq0, ab0);
        acc16_q4_fm(q1[i], s1[g], f0,f1,f2,f3, xs, aq1, ab1);
    }
    float v0=fma(simd_sum(aq0),kInv15,simd_sum(ab0)), v1=fma(simd_sum(aq1),kInv15,simd_sum(ab1));
    threadgroup float sh[2][2][2];
    if (lane == 0u) { sh[pair][kh][0]=v0; sh[pair][kh][1]=v1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && kh == 0u) {
        Y[row0] = sh[pair][0][0] + sh[pair][1][0];
        if (row0+1u < N) Y[row0+1u] = sh[pair][0][1] + sh[pair][1][1];
    }
}

// 9) Split-K=2, 1lpg (64w/lane = 32B/lane = 1KB/SG!), NR=2, 4 SGs -> 4 rows/TG!
kernel void q4_sk2_1lpg_nr2(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half4* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint pair = sg_id >> 1, kh = sg_id & 1u;
    uint row0 = (tg_id * 2u + pair) * 2u;
    if (row0 >= N) return;
    uint k32 = K >> 5, k64 = K >> 6;
    const float4 kS = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    uint r1 = min(row0+1u, N-1u);
    device const uint4* q0=W_q+(size_t)row0*k32, *q1=W_q+(size_t)r1*k32;
    device const half2* s0=W_sb+(size_t)row0*k64, *s1=W_sb+(size_t)r1*k64;
    float aq0=0,ab0=0,aq1=0,ab1=0;
    for (uint g = kh * 32u + lane; g < k64; g += 64u) {
        uint v0 = g * 2u;
        device const half4* xp = X + (g << 4);
        half2 sb0 = s0[g], sb1 = s1[g];
        {
            half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            float4 f0=float4(x0)*kS,f1=float4(x1)*kS,f2=float4(x2)*kS,f3=float4(x3)*kS;
            float4 f4=float4(x4)*kS,f5=float4(x5)*kS,f6=float4(x6)*kS,f7=float4(x7)*kS;
            acc32_q4_fm(q0[v0], sb0, f0,f1,f2,f3,f4,f5,f6,f7, xs, aq0, ab0);
            acc32_q4_fm(q1[v0], sb1, f0,f1,f2,f3,f4,f5,f6,f7, xs, aq1, ab1);
        }
        {
            half4 x0=xp[8],x1=xp[9],x2=xp[10],x3=xp[11],x4=xp[12],x5=xp[13],x6=xp[14],x7=xp[15];
            float xs = xsum8(x0,x1,x2,x3,x4,x5,x6,x7);
            float4 f0=float4(x0)*kS,f1=float4(x1)*kS,f2=float4(x2)*kS,f3=float4(x3)*kS;
            float4 f4=float4(x4)*kS,f5=float4(x5)*kS,f6=float4(x6)*kS,f7=float4(x7)*kS;
            acc32_q4_fm(q0[v0+1u], sb0, f0,f1,f2,f3,f4,f5,f6,f7, xs, aq0, ab0);
            acc32_q4_fm(q1[v0+1u], sb1, f0,f1,f2,f3,f4,f5,f6,f7, xs, aq1, ab1);
        }
    }
    float v0=fma(simd_sum(aq0),kInv15,simd_sum(ab0)), v1=fma(simd_sum(aq1),kInv15,simd_sum(ab1));
    threadgroup float sh[2][2][2];
    if (lane == 0u) { sh[pair][kh][0]=v0; sh[pair][kh][1]=v1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && kh == 0u) {
        Y[row0] = sh[pair][0][0] + sh[pair][1][0];
        if (row0+1u < N) Y[row0+1u] = sh[pair][0][1] + sh[pair][1][1];
    }
}

// 10) Split-K=2, 2lpg (uint4), NR=1 halfx, 2 SGs (64 thr -> 1 row/TG!)
kernel void q4_sk2_2lpg_nr1_nsg2(
    device const uint4* W_q  [[buffer(0)]],
    device const half2* W_sb [[buffer(1)]],
    device const half4* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant uint&      N    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id;
    if (row0 >= N) return;
    uint k32 = K >> 5, k64 = K >> 6;
    device const uint4* q0=W_q+(size_t)row0*k32;
    device const half2* s0=W_sb+(size_t)row0*k64;
    float aq0=0,ab0=0;
    for (uint i = sg_id * 32u + lane; i < k32; i += 64u) {
        acc32_q4_hx(q0[i], s0[i >> 1], X + (i << 3), aq0, ab0);
    }
    float v0=fma(simd_sum(aq0),kInv15,simd_sum(ab0));
    threadgroup float sh[2];
    if (lane == 0u) sh[sg_id] = v0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && sg_id == 0u) Y[row0] = sh[0] + sh[1];
}
)";

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kShaderSrc options:opts error:&err];
        if (!lib) { fprintf(stderr, "Compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        auto mk = [&](NSString* name) {
            NSError* e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e];
            if (!p) { fprintf(stderr, "PSO %s: %s\n", name.UTF8String, e.localizedDescription.UTF8String); exit(1); }
            return p;
        };

        struct Var { const char* name; id<MTLComputePipelineState> pso; uint32_t rows_per_tg; uint32_t tptg; };
        std::vector<Var> vars = {
            {"4lpg_nr2_nsg2 (64t,4r)",  mk(@"q4_4lpg_nr2"),       4,  64},
            {"4lpg_nr2_nsg4 (128t,8r)", mk(@"q4_4lpg_nr2"),       8, 128},
            {"4lpg_nr4_nsg2 (64t,8r)",  mk(@"q4_4lpg_nr4"),       8,  64},
            {"4lpg_nr4_nsg4 (128t,16r)",mk(@"q4_4lpg_nr4"),      16, 128},
            {"2lpg_nr2_nsg2 (64t,4r)",  mk(@"q4_2lpg_nr2"),       4,  64},
            {"2lpg_nr2_nsg4 (128t,8r)", mk(@"q4_2lpg_nr2"),       8, 128},
            {"2lpg_nr4_nsg2 (64t,8r)",  mk(@"q4_2lpg_nr4"),       8,  64},
            {"2lpg_nr4_nsg4 (128t,16r)",mk(@"q4_2lpg_nr4"),      16, 128},
            {"sk2_2lpg_nr2 (128t,4r)",  mk(@"q4_sk2_2lpg_nr2"),   4, 128},
            {"sk2_4lpg_nr2 (128t,4r)",  mk(@"q4_sk2_4lpg_nr2"),   4, 128},
            {"sk2_1lpg_nr2 (128t,4r)",  mk(@"q4_sk2_1lpg_nr2"),   4, 128},
            {"sk4_2lpg_nr2 (128t,2r)",  mk(@"q4_sk4_2lpg_nr2"),   2, 128},
            {"sk4_2lpg_nr1_hx (128t)",  mk(@"q4_sk4_2lpg_nr1_hx"),1, 128},
            {"sk2_2lpg_nr1_nsg2 (64t)", mk(@"q4_sk2_2lpg_nr1_nsg2"),1,64},
        };

        // 1.5 GB weight pool so EVERY layer dispatch streams COLD from real DRAM (zero 48MB SLC distortion!)
        const size_t pool_q = 1024ULL * 1024 * 1024;
        const size_t pool_s = 128ULL * 1024 * 1024;
        id<MTLBuffer> bQ = [dev newBufferWithLength:pool_q options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS = [dev newBufferWithLength:pool_s options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX = [dev newBufferWithLength:19968 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY = [dev newBufferWithLength:202048 * 4 options:MTLResourceStorageModeShared];
        memset(bQ.contents, 0x5A, pool_q);
        uint16_t* sp = (uint16_t*)bS.contents;
        for (size_t i = 0; i < pool_s / 2; i++) sp[i] = (i & 1) ? 0xB800 : 0x3C00;
        uint16_t* xp = (uint16_t*)bX.contents;
        for (size_t i = 0; i < 19968; i++) xp[i] = 0x3800;

        // Prime GPU clocks cleanly!
        {
            uint32_t N = 202048, K = 6656;
            for (int w = 0; w < 3; w++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:vars[0].pso];
                [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bS offset:0 atIndex:1];
                [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bY offset:0 atIndex:3];
                [enc setBytes:&N length:4 atIndex:4]; [enc setBytes:&K length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N+3)/4,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
        }

        struct Shape { const char* label; uint32_t N; uint32_t K; int slices; };
        Shape shapes[] = {
            {"attn_qkvg  [8704x6656]",    8704,  6656, 20},
            {"attn_o     [6656x4096]",    6656,  4096, 32},
            {"mlp_gu     [39936x6656]",  39936,  6656,  6},
            {"mlp_down   [6656x19968]",   6656, 19968, 12},
            {"lm_head    [202048x6656]", 202048, 6656,  1},
        };

        printf("Device: %s (DRAM-streaming multi-slice, zero SLC cache bias!)\n", dev.name.UTF8String);
        for (const auto& sh : shapes) {
            size_t q_bytes = ((size_t)sh.N * sh.K / 2 + 255) & ~255ULL;
            size_t s_bytes = ((size_t)sh.N * (sh.K / 64) * 4 + 255) & ~255ULL;
            double bytes_mb = (double)sh.N * sh.K * 0.5625 / 1e6;
            printf("\n=== %s (%.1f MB/layer x %d distinct slices) ===\n", sh.label, bytes_mb, sh.slices);
            double best_bw = 0.0; const char* best_name = "";
            for (const auto& v : vars) {
                auto run = [&]() {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:v.pso];
                    for (int s = 0; s < sh.slices; s++) {
                        [enc setBuffer:bQ offset:(size_t)s * q_bytes atIndex:0];
                        [enc setBuffer:bS offset:(size_t)s * s_bytes atIndex:1];
                        [enc setBuffer:bX offset:0 atIndex:2];
                        [enc setBuffer:bY offset:0 atIndex:3];
                        [enc setBytes:&sh.N length:4 atIndex:4];
                        [enc setBytes:&sh.K length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((sh.N + v.rows_per_tg - 1)/v.rows_per_tg, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(v.tptg, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / sh.slices;
                };
                run(); // warmup
                double ms = (run() + run()) * 0.5;
                double bw = bytes_mb / ms;
                if (bw > best_bw) { best_bw = bw; best_name = v.name; }
                printf("  %-26s: %7.4f ms | %6.1f GB/s\n", v.name, ms, bw);
            }
            printf("  >>> WINNER: %s (%.1f GB/s)\n", best_name, best_bw);
        }
    }
    return 0;
}

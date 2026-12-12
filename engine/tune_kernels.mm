#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static NSString *const kTuneShader = @R"(
#include <metal_stdlib>
using namespace metal;

inline float dot32_f32(uint4 qv, half2 sb, half4 x0, half4 x1, half4 x2, half4 x3,
                       half4 x4, half4 x5, half4 x6, half4 x7, float xsum) {
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    { uint w = qv.x;
      a0 = fma(float4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu), float4(x0), a0);
      a1 = fma(float4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu), float4(x1), a1); }
    { uint w = qv.y;
      a0 = fma(float4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu), float4(x2), a0);
      a1 = fma(float4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu), float4(x3), a1); }
    { uint w = qv.z;
      a0 = fma(float4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu), float4(x4), a0);
      a1 = fma(float4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu), float4(x5), a1); }
    { uint w = qv.w;
      a0 = fma(float4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu), float4(x6), a0);
      a1 = fma(float4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu), float4(x7), a1); }
    float4 f = a0 + a1;
    return float(sb.x) * ((f.x + f.y) + (f.z + f.w)) + float(sb.y) * xsum;
}

// Centered half4 FMA: (q - 8.0h) -> zero cancellation, 2x FP16 ALU throughput!
inline float dot32_h16_centered(uint4 qv, half2 sb, half4 x0, half4 x1, half4 x2, half4 x3,
                                half4 x4, half4 x5, half4 x6, half4 x7, float xsum) {
    half4 a0 = half4(0.0h), a1 = half4(0.0h);
    const half4 c8 = half4(8.0h);
    { uint w = qv.x;
      a0 = fma(half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu)) - c8, x0, a0);
      a1 = fma(half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu)) - c8, x1, a1); }
    { uint w = qv.y;
      a0 = fma(half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu)) - c8, x2, a0);
      a1 = fma(half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu)) - c8, x3, a1); }
    { uint w = qv.z;
      a0 = fma(half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu)) - c8, x4, a0);
      a1 = fma(half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu)) - c8, x5, a1); }
    { uint w = qv.w;
      a0 = fma(half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu)) - c8, x6, a0);
      a1 = fma(half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu)) - c8, x7, a1); }
    float4 f = float4(a0) + float4(a1);
    float sc = float(sb.x);
    return sc * ((f.x + f.y) + (f.z + f.w)) + (float(sb.y) + 8.0f * sc) * xsum;
}

// Fast bit-mask nibble unpack using uint->half without shift on low nibbles (two 16-bit halves at once!)
inline float dot32_f32_fastmask(uint4 qv, half2 sb, half4 x0, half4 x1, half4 x2, half4 x3,
                                half4 x4, half4 x5, half4 x6, half4 x7, float xsum) {
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    // Multiply by 1/16, 1/256, 1/4096 via float4 mul after masking? Actually ushort4 + fma is super fast on Apple7!
    #define STEP(W, XA, XB) { \
        ushort lo = ushort(W); ushort hi = ushort(W >> 16); \
        a0 = fma(float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), float4(XA), a0); \
        a1 = fma(float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), float4(XB), a1); \
    }
    STEP(qv.x, x0, x1);
    STEP(qv.y, x2, x3);
    STEP(qv.z, x4, x5);
    STEP(qv.w, x6, x7);
    #undef STEP
    float4 f = a0 + a1;
    return float(sb.x) * ((f.x + f.y) + (f.z + f.w)) + float(sb.y) * xsum;
}

// NR=2, NR=4 GEMV test with function constant for mode
constant uint MODE [[function_constant(0)]]; // 0=f32, 1=h16_centered, 2=f32_fastmask
constant uint NR   [[function_constant(1)]]; // 1, 2, or 4

kernel void gemv_tune(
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
    uint row0 = (tg_id * n_sg + sg_id) * NR;
    if (row0 >= N) return;
    uint k_vec32 = K >> 5;
    uint k_grp64 = K >> 6;
    float acc[4] = {0,0,0,0};

    for (uint g = 0; g < k_vec32; g += 32u) {
        uint vi = g + lane;
        if (vi < k_vec32) {
            device const half4* xp = (device const half4*)(x + (vi << 5));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xsum = float(x0.x+x0.y+x0.z+x0.w + x1.x+x1.y+x1.z+x1.w +
                               x2.x+x2.y+x2.z+x2.w + x3.x+x3.y+x3.z+x3.w +
                               x4.x+x4.y+x4.z+x4.w + x5.x+x5.y+x5.z+x5.w +
                               x6.x+x6.y+x6.z+x6.w + x7.x+x7.y+x7.z+x7.w);
            uint si = vi >> 1;
            for (uint r = 0; r < NR; r++) {
                uint rr = row0 + r;
                if (rr < N) {
                    uint4 qv = W_q[(size_t)rr * k_vec32 + vi];
                    half2 sb = W_sb[(size_t)rr * k_grp64 + si];
                    if (MODE == 0)      acc[r] += dot32_f32(qv, sb, x0,x1,x2,x3,x4,x5,x6,x7, xsum);
                    else if (MODE == 1) acc[r] += dot32_h16_centered(qv, sb, x0,x1,x2,x3,x4,x5,x6,x7, xsum);
                    else                acc[r] += dot32_f32_fastmask(qv, sb, x0,x1,x2,x3,x4,x5,x6,x7, xsum);
                }
            }
        }
    }
    for (uint r = 0; r < NR; r++) {
        float v = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < N) y[row0 + r] = v;
    }
}

// Fast parallel Top-8 router test
kernel void router_f16_fast(
    device const uint4* router_w [[buffer(0)]], // [257, 256] uint4 (= 2048 halfs)
    device const uint4* x        [[buffer(1)]], // [256] uint4
    device float*       logits   [[buffer(2)]], // [257]
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    uint row = tg_id * n_sg + sg_id;
    if (row >= 257u) return;
    float acc = 0.0f;
    for (uint i = lane; i < 256u; i += 32u) {
        uint4 wv = router_w[(size_t)row * 256u + i];
        uint4 xv = x[i];
        half4 w0 = as_type<half4>(wv.xy), w1 = as_type<half4>(wv.zw);
        half4 x0 = as_type<half4>(xv.xy), x1 = as_type<half4>(xv.zw);
        acc += dot(float4(w0), float4(x0)) + dot(float4(w1), float4(x1));
    }
    acc = simd_sum(acc);
    if (lane == 0u) logits[row] = acc;
}

kernel void router_topk_parallel(
    device const float* logits  [[buffer(0)]], // [257]
    device int*         top_ids [[buffer(1)]], // [9]
    device float*       top_w   [[buffer(2)]], // [9]
    uint tid   [[thread_index_in_threadgroup]], // 0..255
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    float v = logits[tid];
    threadgroup float sg_val[8];
    threadgroup uint  sg_idx[8];

    // Softmax
    float lm = simd_max(v);
    if (lane == 0u) sg_val[sg_id] = lm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = max(max(max(sg_val[0], sg_val[1]), max(sg_val[2], sg_val[3])),
                   max(max(sg_val[4], sg_val[5]), max(sg_val[6], sg_val[7])));
    float ex = exp(v - gm);
    float ls = simd_sum(ex);
    if (lane == 0u) sg_val[sg_id] = ls;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gs = (sg_val[0]+sg_val[1]+sg_val[2]+sg_val[3]) + (sg_val[4]+sg_val[5]+sg_val[6]+sg_val[7]);
    float p = ex / gs;

    // Parallel Top-8 using 8 simd_max iterations!
    threadgroup float picked_w[8];
    threadgroup int   picked_i[8];
    for (uint k = 0; k < 8u; k++) {
        float sm = simd_max(p);
        uint cand = (p == sm) ? tid : 999u;
        uint si = simd_min(cand);
        if (lane == 0u) { sg_val[sg_id] = sm; sg_idx[sg_id] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = sg_val[0]; uint bi = sg_idx[0];
            for (uint s = 1; s < 8u; s++) {
                if (sg_val[s] > bv) { bv = sg_val[s]; bi = sg_idx[s]; }
            }
            picked_w[k] = bv;
            picked_i[k] = (int)bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)tid == picked_i[k]) p = -1.0f;
    }
    if (tid < 8u) {
        float wsum = (picked_w[0]+picked_w[1]+picked_w[2]+picked_w[3]) +
                     (picked_w[4]+picked_w[5]+picked_w[6]+picked_w[7]);
        top_ids[tid] = picked_i[tid];
        top_w[tid]   = picked_w[tid] / wsum;
    } else if (tid == 8u) {
        top_ids[8] = 256;
        top_w[8]   = 1.0f / (1.0f + exp(-logits[256]));
    }
}

// Fast DeltaNet decode: 256 TGs (8 TGs per head, 128 threads/TG = 4 simdgroups, each owns 4 columns -> 16 cols/TG)
kernel void deltanet_decode_256tg_f32(
    device const float* qkv_act [[buffer(0)]],
    device const float* ab      [[buffer(1)]],
    device float*       S       [[buffer(2)]], // [32, 128, 128] float
    device float*       raw_out [[buffer(3)]], // [32, 128]
    uint2 tg_id [[threadgroup_position_in_grid]], // x: col_blk(0..7), y: head(0..31)
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.y;
    uint kh = h >> 1;
    uint j0 = tg_id.x * 16u + sg_id * 4u;
    size_t hoff = (size_t)h * 128u * 128u;
    device float4* sp = (device float4*)(S + hoff);
    float4 s0 = sp[(j0 + 0u) * 32u + lane];
    float4 s1 = sp[(j0 + 1u) * 32u + lane];
    float4 s2 = sp[(j0 + 2u) * 32u + lane];
    float4 s3 = sp[(j0 + 3u) * 32u + lane];

    device const float4* qp = (device const float4*)(qkv_act + kh * 128u);
    device const float4* kp = (device const float4*)(qkv_act + 2048u + kh * 128u);
    float4 qv = qp[lane];
    float4 kv = kp[lane];
    qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * rsqrt(128.0f);
    kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);

    float decay = 0.9f, beta = 0.5f;
    float4 vv = *(device const float4*)(qkv_act + 4096u + h * 128u + j0);

    s0 *= decay; s0 = fma(kv, float4((vv.x - simd_sum(dot(s0, kv))) * beta), s0);
    s1 *= decay; s1 = fma(kv, float4((vv.y - simd_sum(dot(s1, kv))) * beta), s1);
    s2 *= decay; s2 = fma(kv, float4((vv.z - simd_sum(dot(s2, kv))) * beta), s2);
    s3 *= decay; s3 = fma(kv, float4((vv.w - simd_sum(dot(s3, kv))) * beta), s3);

    sp[(j0 + 0u) * 32u + lane] = s0;
    sp[(j0 + 1u) * 32u + lane] = s1;
    sp[(j0 + 2u) * 32u + lane] = s2;
    sp[(j0 + 3u) * 32u + lane] = s3;

    float o0 = simd_sum(dot(s0, qv));
    float o1 = simd_sum(dot(s1, qv));
    float o2 = simd_sum(dot(s2, qv));
    float o3 = simd_sum(dot(s3, qv));
    if (lane == 0u) {
        raw_out[h * 128u + j0 + 0u] = o0;
        raw_out[h * 128u + j0 + 1u] = o1;
        raw_out[h * 128u + j0 + 2u] = o2;
        raw_out[h * 128u + j0 + 3u] = o3;
    }
}

// Same but with FP16 storage for S (half4 load/store, FP32 math!)
kernel void deltanet_decode_256tg_f16(
    device const float* qkv_act [[buffer(0)]],
    device const float* ab      [[buffer(1)]],
    device half*        S       [[buffer(2)]], // [32, 128, 128] half
    device float*       raw_out [[buffer(3)]], // [32, 128]
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.y;
    uint kh = h >> 1;
    uint j0 = tg_id.x * 16u + sg_id * 4u;
    size_t hoff = (size_t)h * 128u * 128u;
    device half4* sp = (device half4*)(S + hoff);
    float4 s0 = float4(sp[(j0 + 0u) * 32u + lane]);
    float4 s1 = float4(sp[(j0 + 1u) * 32u + lane]);
    float4 s2 = float4(sp[(j0 + 2u) * 32u + lane]);
    float4 s3 = float4(sp[(j0 + 3u) * 32u + lane]);

    device const float4* qp = (device const float4*)(qkv_act + kh * 128u);
    device const float4* kp = (device const float4*)(qkv_act + 2048u + kh * 128u);
    float4 qv = qp[lane];
    float4 kv = kp[lane];
    qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * rsqrt(128.0f);
    kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);

    float decay = 0.9f, beta = 0.5f;
    float4 vv = *(device const float4*)(qkv_act + 4096u + h * 128u + j0);

    s0 *= decay; s0 = fma(kv, float4((vv.x - simd_sum(dot(s0, kv))) * beta), s0);
    s1 *= decay; s1 = fma(kv, float4((vv.y - simd_sum(dot(s1, kv))) * beta), s1);
    s2 *= decay; s2 = fma(kv, float4((vv.z - simd_sum(dot(s2, kv))) * beta), s2);
    s3 *= decay; s3 = fma(kv, float4((vv.w - simd_sum(dot(s3, kv))) * beta), s3);

    sp[(j0 + 0u) * 32u + lane] = half4(s0);
    sp[(j0 + 1u) * 32u + lane] = half4(s1);
    sp[(j0 + 2u) * 32u + lane] = half4(s2);
    sp[(j0 + 3u) * 32u + lane] = half4(s3);

    float o0 = simd_sum(dot(s0, qv));
    float o1 = simd_sum(dot(s1, qv));
    float o2 = simd_sum(dot(s2, qv));
    float o3 = simd_sum(dot(s3, qv));
    if (lane == 0u) {
        raw_out[h * 128u + j0 + 0u] = o0;
        raw_out[h * 128u + j0 + 1u] = o1;
        raw_out[h * 128u + j0 + 2u] = o2;
        raw_out[h * 128u + j0 + 3u] = o3;
    }
}
)";

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kTuneShader options:opts error:&err];
        if (!lib) { printf("Compile err: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        // Allocate cold-cache multi-layer buffers (30 layers of [12288, 2048] = 425 MB!)
        const int NL = 30;
        uint32_t shapes[][3] = {
            {12288, 2048, 30}, // 30x Lin in_qkvz
            {2048,  4096, 30}, // 30x Lin out_proj
            {256,   8192, 80}, // 80x HC down
            {248320,2048,  1}, // 1x  lm_head
        };
        const char* snames[] = {"30x [12288x2048]", "30x [2048x4096]", "80x [256x8192]", "1x [248320x2048]"};

        for (int s = 0; s < 4; s++) {
            uint32_t N = shapes[s][0], K = shapes[s][1], L = shapes[s][2];
            size_t qb = (size_t)N * (K / 2);
            size_t sb = (size_t)N * (K / 64) * 4;
            id<MTLBuffer> bWq = [dev newBufferWithLength:qb * L options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWs = [dev newBufferWithLength:sb * L options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX  = [dev newBufferWithLength:K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY  = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
            memset(bWq.contents, 0x55, qb * L);
            memset(bWs.contents, 0x3C, sb * L);
            memset(bX.contents, 0x3C, K * 2);

            printf("\n=== Shape %s (%.1f MB total) ===\n", snames[s], (qb + sb) * L / 1e6);
            uint32_t modes[] = {0, 1, 2};
            const char* mnames[] = {"f32", "h16_ctr", "f32_u16"};
            uint32_t nrs[] = {1, 2, 4};
            uint32_t nsgs[] = {2, 4, 8};
            for (int mi = 0; mi < 3; mi++) {
                for (int ri = 0; ri < 3; ri++) {
                    if (N == 248320 && nrs[ri] == 1) continue;
                    if (N == 256 && nrs[ri] == 4) continue;
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    [fc setConstantValue:&modes[mi] type:MTLDataTypeUInt atIndex:0];
                    [fc setConstantValue:&nrs[ri] type:MTLDataTypeUInt atIndex:1];
                    id<MTLFunction> fn = [lib newFunctionWithName:@"gemv_tune" constantValues:fc error:&err];
                    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
                    for (int si = 0; si < 3; si++) {
                        uint32_t n_sg = nsgs[si];
                        uint32_t tgs = (N + n_sg * nrs[ri] - 1) / (n_sg * nrs[ri]);
                        if (tgs < 32 && N >= 256) continue;
                        // warmup + timed
                        for (int w = 0; w < 2; w++) {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:pso];
                            for (uint32_t l = 0; l < L; l++) {
                                [enc setBuffer:bWq offset:l * qb atIndex:0];
                                [enc setBuffer:bWs offset:l * sb atIndex:1];
                                [enc setBuffer:bX offset:0 atIndex:2];
                                [enc setBuffer:bY offset:0 atIndex:3];
                                [enc setBytes:&N length:4 atIndex:4];
                                [enc setBytes:&K length:4 atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
                            }
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        }
                        int reps = 15;
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso];
                        for (int r = 0; r < reps; r++) {
                            for (uint32_t l = 0; l < L; l++) {
                                [enc setBuffer:bWq offset:l * qb atIndex:0];
                                [enc setBuffer:bWs offset:l * sb atIndex:1];
                                [enc setBuffer:bX offset:0 atIndex:2];
                                [enc setBuffer:bY offset:0 atIndex:3];
                                [enc setBytes:&N length:4 atIndex:4];
                                [enc setBytes:&K length:4 atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
                            }
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
                        double bw = ((double)(qb + sb) * L / 1e9) / (ms * 1e-3);
                        printf("  mode=%-7s NR=%u NSG=%u (tgs=%5u): %.3f ms  (%5.1f GB/s)\n", mnames[mi], nrs[ri], n_sg, tgs, ms, bw);
                    }
                }
            }
        }

        // Test fast 40x Router
        {
            id<MTLComputePipelineState> pso_r = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"router_f16_fast"] error:&err];
            id<MTLComputePipelineState> pso_t = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"router_topk_parallel"] error:&err];
            size_t rb = 257ULL * 2048 * 2;
            id<MTLBuffer> bR = [dev newBufferWithLength:rb * 40 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX = [dev newBufferWithLength:2048 * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bL = [dev newBufferWithLength:257 * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bI = [dev newBufferWithLength:9 * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW = [dev newBufferWithLength:9 * 4 options:MTLResourceStorageModeShared];
            memset(bR.contents, 0x3C, rb * 40);
            int reps = 30;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < reps; r++) {
                for (int l = 0; l < 40; l++) {
                    [enc setComputePipelineState:pso_r];
                    [enc setBuffer:bR offset:l * rb atIndex:0];
                    [enc setBuffer:bX offset:0 atIndex:1];
                    [enc setBuffer:bL offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(129, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:pso_t];
                    [enc setBuffer:bL offset:0 atIndex:0];
                    [enc setBuffer:bI offset:0 atIndex:1];
                    [enc setBuffer:bW offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
            printf("\n=== 40x Fast Router + Parallel Top-8 ===\n  %.3f ms  (%.1f GB/s for 42.1 MB)\n", ms, 42.1 / ms);
        }

        // Test 30x DeltaNet 256-TG FP32 vs FP16 S
        {
            id<MTLComputePipelineState> pso_f32 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"deltanet_decode_256tg_f32"] error:&err];
            id<MTLComputePipelineState> pso_f16 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"deltanet_decode_256tg_f16"] error:&err];
            size_t sf32 = 32ULL * 128 * 128 * 4;
            size_t sf16 = 32ULL * 128 * 128 * 2;
            id<MTLBuffer> bQ = [dev newBufferWithLength:8192 * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bAB = [dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS32 = [dev newBufferWithLength:sf32 * 30 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS16 = [dev newBufferWithLength:sf16 * 30 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO = [dev newBufferWithLength:4096 * 4 options:MTLResourceStorageModeShared];
            memset(bS32.contents, 0, sf32 * 30);
            memset(bS16.contents, 0, sf16 * 30);
            int reps = 30;
            for (int f16 = 0; f16 < 2; f16++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:(f16 ? pso_f16 : pso_f32)];
                for (int r = 0; r < reps; r++) {
                    for (int l = 0; l < 30; l++) {
                        [enc setBuffer:bQ offset:0 atIndex:0];
                        [enc setBuffer:bAB offset:0 atIndex:1];
                        [enc setBuffer:(f16 ? bS16 : bS32) offset:l * (f16 ? sf16 : sf32) atIndex:2];
                        [enc setBuffer:bO offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(8, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
                double mb = f16 ? 62.9 : 125.8;
                printf("\n=== 30x DeltaNet 256-TG (%s) ===\n  %.3f ms  (%.1f GB/s for %.1f MB)\n", f16 ? "FP16 S" : "FP32 S", ms, mb / ms, mb);
            }
        }
    }
    return 0;
}

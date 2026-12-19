#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdint.h>
#include <mach/mach_time.h>

static double now_sec(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

static NSString *const kBenchShader = @R"(
#include <metal_stdlib>
using namespace metal;

kernel void bw_read_uint4(
    device const uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant uint& n_vec4 [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint stride [[threads_per_grid]]
) {
    uint4 acc = uint4(0);
    for (uint i = tid; i < n_vec4; i += stride) {
        acc ^= src[i];
    }
    if ((acc.x | acc.y | acc.z | acc.w) == 0xdeadbeefu) {
        dst[tid & 255] = acc;
    }
}

// Q4_0 group_size=64 GEMV benchmark:
// Weight layout: for each output row r (0..N-1), K/64 groups.
// Each group: 32 bytes (8 x uint, each uint = 8 nibbles) + 2 bytes half scale + 2 bytes half zero (36 bytes -> 4.5 bits/w)
// OR pure symmetric Q4_0 g64: 32 bytes packed nibbles + 2 bytes half scale = 34 bytes (4.25 bits/w), stored in split arrays:
//   W_q: [N, K/8] uint32 (coalesced uint4 = 16 bytes = 32 weights per load!)
//   W_s: [N, K/64] half (or half2)
// Let's benchmark split-array Q4_0 (group_size=64):
//   q_val = (nibble - 8.0) * scale  -> zero extra bias array! 4.25 bits/param!
// Each simdgroup (32 threads) processes NR=4 output rows simultaneously!
// For K=2048: 2048/32 = 64 weights per thread = 2 x uint4 per thread!
kernel void gemv_q4_g64_split(
    device const uint4* W_q [[buffer(0)]],   // [N, K/32] uint4 (each uint4 = 32 nibbles = half a group of 64)
    device const half*  W_s [[buffer(1)]],   // [N, K/64] half
    device const half*  x   [[buffer(2)]],   // [K] half
    device float*       y   [[buffer(3)]],   // [N] float
    constant uint&      N   [[buffer(4)]],
    constant uint&      K   [[buffer(5)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_sg  [[simdgroups_per_threadgroup]]
) {
    constexpr uint NR = 4;
    uint row0 = (tg_id * n_sg + sg_id) * NR;
    if (row0 >= N) return;

    uint k_vec32 = K >> 5;  // K / 32 (number of uint4 per row)
    uint k_grp64 = K >> 6;  // K / 64 (number of scales per row)

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // 32 lanes cover 32 * 32 = 1024 weights per iteration (16 groups of 64, 2 lanes per group)
    for (uint g_base = 0; g_base < k_vec32; g_base += 32) {
        uint v_idx = g_base + lane;
        if (v_idx < k_vec32) {
            uint x_off = v_idx << 5;
            // Load 32 halfs of x into registers (8 x half4)
            device const half4* xp = (device const half4*)(x + x_off);
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

            // Pre-sum x for subtracting 8*scale once per 32 weights
            float xsum = float(x0.x+x0.y+x0.z+x0.w + x1.x+x1.y+x1.z+x1.w +
                               x2.x+x2.y+x2.z+x2.w + x3.x+x3.y+x3.z+x3.w +
                               x4.x+x4.y+x4.z+x4.w + x5.x+x5.y+x5.z+x5.w +
                               x6.x+x6.y+x6.z+x6.w + x7.x+x7.y+x7.z+x7.w);
            uint s_idx = v_idx >> 1;

            #define DO_ROW(R, ACC) \
            if (row0 + R < N) { \
                uint4 qv = W_q[(row0 + R) * k_vec32 + v_idx]; \
                float sc = float(W_s[(row0 + R) * k_grp64 + s_idx]); \
                float d = 0.0f; \
                { uint w = qv.x; \
                  half4 w0 = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu)); \
                  half4 w1 = half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu)); \
                  d += dot(float4(w0), float4(x0)) + dot(float4(w1), float4(x1)); } \
                { uint w = qv.y; \
                  half4 w0 = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu)); \
                  half4 w1 = half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu)); \
                  d += dot(float4(w0), float4(x2)) + dot(float4(w1), float4(x3)); } \
                { uint w = qv.z; \
                  half4 w0 = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu)); \
                  half4 w1 = half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu)); \
                  d += dot(float4(w0), float4(x4)) + dot(float4(w1), float4(x5)); } \
                { uint w = qv.w; \
                  half4 w0 = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu)); \
                  half4 w1 = half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu)); \
                  d += dot(float4(w0), float4(x6)) + dot(float4(w1), float4(x7)); } \
                ACC += sc * (d - 8.0f * xsum); \
            }
            DO_ROW(0, acc0)
            DO_ROW(1, acc1)
            DO_ROW(2, acc2)
            DO_ROW(3, acc3)
            #undef DO_ROW
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0) {
        if (row0 + 0 < N) y[row0 + 0] = acc0;
        if (row0 + 1 < N) y[row0 + 1] = acc1;
        if (row0 + 2 < N) y[row0 + 2] = acc2;
        if (row0 + 3 < N) y[row0 + 3] = acc3;
    }
}
)";

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("No Metal device!\n"); return 1; }
        printf("Device: %s\n", dev.name.UTF8String);

        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kBenchShader options:opts error:&err];
        if (!lib) { printf("Shader compile error: %s\n", err.localizedDescription.UTF8String); return 1; }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLComputePipelineState> pso_bw = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bw_read_uint4"] error:&err];
        id<MTLComputePipelineState> pso_gemv = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemv_q4_g64_split"] error:&err];

        // 1. Raw memory read bandwidth (1 GB buffer)
        const size_t bytes = 1024ULL * 1024ULL * 1024ULL;
        const uint32_t n_vec4 = (uint32_t)(bytes / 16);
        id<MTLBuffer> bufSrc = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufDst = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        memset(bufSrc.contents, 0x5A, bytes);

        for (int warm = 0; warm < 5; warm++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_bw];
            [enc setBuffer:bufSrc offset:0 atIndex:0];
            [enc setBuffer:bufDst offset:0 atIndex:1];
            [enc setBytes:&n_vec4 length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        int iters = 30;
        double t0 = now_sec();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_bw];
        [enc setBuffer:bufSrc offset:0 atIndex:0];
        [enc setBuffer:bufDst offset:0 atIndex:1];
        [enc setBytes:&n_vec4 length:4 atIndex:2];
        for (int i = 0; i < iters; i++) {
            [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double dt = now_sec() - t0;
        printf("Raw DRAM Read BW (1GB x %d): %.2f GB/s (%.3f ms/iter)\n",
               iters, (double)bytes * iters / dt / 1e9, dt * 1e3 / iters);

        // 2. Q4_g64 GEMV benchmark on lm_head shape [248320, 2048] and layer shape [12352, 2048]
        uint32_t shapes[][2] = {{248320, 2048}, {12352, 2048}, {8192, 2048}, {2048, 4096}};
        for (int s = 0; s < 4; s++) {
            uint32_t N = shapes[s][0], K = shapes[s][1];
            size_t q_bytes = (size_t)N * (K / 2);
            size_t s_bytes = (size_t)N * (K / 64) * 2;
            size_t x_bytes = (size_t)K * 2;
            size_t y_bytes = (size_t)N * 4;
            id<MTLBuffer> bWq = [dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWs = [dev newBufferWithLength:s_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX  = [dev newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY  = [dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
            memset(bWq.contents, 0x77, q_bytes);
            memset(bWs.contents, 0x3C, s_bytes);
            memset(bX.contents, 0x3C, x_bytes);

            uint32_t n_sg = 4; // 128 threads/TG, 16 rows/TG
            uint32_t tgs = (N + n_sg * 4 - 1) / (n_sg * 4);
            int rep = (N > 100000) ? 50 : 500;

            // Warmup
            {
                id<MTLCommandBuffer> cb2 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
                [e2 setComputePipelineState:pso_gemv];
                [e2 setBuffer:bWq offset:0 atIndex:0];
                [e2 setBuffer:bWs offset:0 atIndex:1];
                [e2 setBuffer:bX offset:0 atIndex:2];
                [e2 setBuffer:bY offset:0 atIndex:3];
                [e2 setBytes:&N length:4 atIndex:4];
                [e2 setBytes:&K length:4 atIndex:5];
                for (int i = 0; i < 10; i++)
                    [e2 dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
                [e2 endEncoding];
                [cb2 commit];
                [cb2 waitUntilCompleted];
            }
            double t1 = now_sec();
            {
                id<MTLCommandBuffer> cb2 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
                [e2 setComputePipelineState:pso_gemv];
                [e2 setBuffer:bWq offset:0 atIndex:0];
                [e2 setBuffer:bWs offset:0 atIndex:1];
                [e2 setBuffer:bX offset:0 atIndex:2];
                [e2 setBuffer:bY offset:0 atIndex:3];
                [e2 setBytes:&N length:4 atIndex:4];
                [e2 setBytes:&K length:4 atIndex:5];
                for (int i = 0; i < rep; i++)
                    [e2 dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
                [e2 endEncoding];
                [cb2 commit];
                [cb2 waitUntilCompleted];
            }
            double dt2 = now_sec() - t1;
            double total_b = (double)(q_bytes + s_bytes + x_bytes + y_bytes) * rep;
            printf("Q4_g64 GEMV [%6u x %4u]: %.2f GB/s (%.3f ms, %.1f MB)\n",
                   N, K, total_b / dt2 / 1e9, dt2 * 1e3 / rep, (q_bytes + s_bytes) / 1e6);
        }
    }
    return 0;
}

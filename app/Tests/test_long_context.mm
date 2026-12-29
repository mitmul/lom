#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "lom_api.h"
#include "LomTokenizer.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach/mach_time.h>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

static double now_sec() {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

static id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { fprintf(stderr, "FAIL: missing Metal kernel %s\n", name.UTF8String); exit(1); }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "FAIL: PSO error for %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String); exit(1); }
    return pso;
}

// ============================================================================
// PART 1: Direct Metal GPU Kernel Verification at Literal 1M Context (pos=1,048,575)
// ============================================================================

static int test_gpu_kernels_1m() {
    @autoreleasepool {
        printf("\n=== PART 1: DIRECT METAL GPU KERNEL VERIFICATION AT 1M (pos=1,048,575) ===\n");
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        assert(dev != nil);
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
            opts.languageVersion = MTLLanguageVersion3_2;
        }

        NSError* err = nil;
        NSString* q4_src = [NSString stringWithContentsOfFile:@"engine/qwen4/qwen4_kernels.metal"
                                                     encoding:NSUTF8StringEncoding error:&err];
        assert(q4_src != nil);
        id<MTLLibrary> q4_lib = [dev newLibraryWithSource:q4_src options:opts error:&err];
        if (!q4_lib) { fprintf(stderr, "Qwen4 shader compile err: %s\n", err.localizedDescription.UTF8String); return 1; }

        NSString* mg_src = [NSString stringWithContentsOfFile:@"engine/muse_glimmer/muse_glimmer_kernels.metal"
                                                     encoding:NSUTF8StringEncoding error:&err];
        assert(mg_src != nil);
        id<MTLLibrary> mg_lib = [dev newLibraryWithSource:mg_src options:opts error:&err];
        if (!mg_lib) { fprintf(stderr, "MuseGlimmer shader compile err: %s\n", err.localizedDescription.UTF8String); return 1; }

        // --------------------------------------------------------------------
        // 1A. Qwen4 Q64 RoPE exactness at pos up to 1,048,575 (vs FP64 CPU ref)
        // --------------------------------------------------------------------
        {
            id<MTLComputePipelineState> pso_prep = load_pso(dev, q4_lib, @"qsa_prep_qkv_rope");
            id<MTLComputePipelineState> pso_comp = load_pso(dev, q4_lib, @"qsa_compress_idx_keys");

            id<MTLBuffer> buf_qkvz    = [dev newBufferWithLength:4 * 9856 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_qnw     = [dev newBufferWithLength:256 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_knw     = [dev newBufferWithLength:256 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_iqnw    = [dev newBufferWithLength:128 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_iknw    = [dev newBufferWithLength:128 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_q_out   = [dev newBufferWithLength:4 * 4096 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_gate    = [dev newBufferWithLength:4 * 4096 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_iq_out  = [dev newBufferWithLength:4 * 512 * sizeof(float) options:MTLResourceStorageModeShared];
            // Only 1024-slot ring buffer for idx_k_raw even when testing pos = 1,048,575!
            id<MTLBuffer> buf_iraw    = [dev newBufferWithLength:1024 * 128 * sizeof(float) options:MTLResourceStorageModeShared];
            // Single-layer K/V/comp sized to 1,048,576 for direct pos=1,048,575 test!
            id<MTLBuffer> buf_k       = [dev newBufferWithLength:(size_t)1048576 * 512 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_v       = [dev newBufferWithLength:(size_t)1048576 * 512 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_icomp   = [dev newBufferWithLength:(size_t)262144 * 128 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            assert(buf_k && buf_v && buf_icomp);

            std::mt19937 rng(12345);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            float* qkvz = (float*)buf_qkvz.contents;
            for (size_t i = 0; i < 4 * 9856; i++) qkvz[i] = dist(rng);
            for (int i = 0; i < 256; i++) { ((float*)buf_qnw.contents)[i] = 1.0f; ((float*)buf_knw.contents)[i] = 1.0f; }
            for (int i = 0; i < 128; i++) { ((float*)buf_iqnw.contents)[i] = 1.0f; ((float*)buf_iknw.contents)[i] = 1.0f; }

            const uint32_t test_positions[] = {0u, 1020u, 16384u, 262144u, 1048572u};
            double max_q_err = 0.0, max_comp_err = 0.0;

            for (uint32_t pos0 : test_positions) {
                uint32_t M4 = 4u;
                uint32_t g0 = pos0 >> 2;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_prep];
                [enc setBuffer:buf_qkvz offset:0 atIndex:0];
                [enc setBuffer:buf_qnw offset:0 atIndex:1];
                [enc setBuffer:buf_knw offset:0 atIndex:2];
                [enc setBuffer:buf_iqnw offset:0 atIndex:3];
                [enc setBuffer:buf_q_out offset:0 atIndex:4];
                [enc setBuffer:buf_gate offset:0 atIndex:5];
                [enc setBuffer:buf_k offset:0 atIndex:6];
                [enc setBuffer:buf_v offset:0 atIndex:7];
                [enc setBuffer:buf_iq_out offset:0 atIndex:8];
                [enc setBuffer:buf_iraw offset:0 atIndex:9];
                [enc setBytes:&pos0 length:4 atIndex:10];
                [enc setBytes:&M4 length:4 atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(23, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:pso_comp];
                [enc setBuffer:buf_iraw offset:0 atIndex:0];
                [enc setBuffer:buf_iknw offset:0 atIndex:1];
                [enc setBuffer:buf_icomp offset:0 atIndex:2];
                [enc setBytes:&g0 length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                // Verify Q head 0 at token t=3 (pos = pos0 + 3, including pos = 1,048,575!) against FP64 CPU ref
                uint32_t pos = pos0 + 3u;
                const float* q_in = qkvz + (size_t)3 * 9856;
                double ss = 0.0;
                for (int d = 0; d < 256; d++) ss += (double)q_in[d] * (double)q_in[d];
                double inv = 1.0 / std::sqrt(ss / 256.0 + 1e-6);
                std::vector<double> qn(256);
                for (int d = 0; d < 256; d++) qn[d] = (double)q_in[d] * inv;

                const float* q_gpu = (const float*)buf_q_out.contents + (size_t)3 * 4096;
                for (int d = 0; d < 64; d++) {
                    int hd = d & 31;
                    double inv_f = 1.0 / std::pow(1e7, (2.0 * hd) / 64.0);
                    double ang = (double)pos * inv_f;
                    double c = std::cos(ang), s = std::sin(ang);
                    double ref = (d < 32) ? (qn[hd] * c - qn[hd + 32] * s) : (qn[hd + 32] * c + qn[hd] * s);
                    max_q_err = std::max(max_q_err, std::fabs((double)q_gpu[d] - ref));
                }

                // Verify idx_k_comp[g0] compressed from 1024-slot ring buffer at pos0..pos0+3!
                std::vector<double> km(128, 0.0);
                for (int d = 0; d < 128; d++) {
                    for (int t = 0; t < 4; t++) km[d] += 0.25 * (double)qkvz[(size_t)t * 9856 + 9728 + d];
                }
                double kss = 0.0;
                for (int d = 0; d < 128; d++) kss += km[d] * km[d];
                double kinv = 1.0 / std::sqrt(kss / 128.0 + 1e-6);
                std::vector<double> kn(128);
                for (int d = 0; d < 128; d++) kn[d] = km[d] * kinv;

                const __fp16* ic_gpu = (const __fp16*)buf_icomp.contents + (size_t)g0 * 128;
                for (int d = 0; d < 64; d++) {
                    int hd = d & 31;
                    double inv_f = 1.0 / std::pow(1e7, (2.0 * hd) / 64.0);
                    double ang = (double)pos0 * inv_f;
                    double c = std::cos(ang), s = std::sin(ang);
                    double ref = (d < 32) ? (kn[hd] * c - kn[hd + 32] * s) : (kn[hd + 32] * c + kn[hd] * s);
                    max_comp_err = std::max(max_comp_err, std::fabs((double)(float)ic_gpu[d] - ref));
                }
            }
            printf("  [1A/1B] Qwen4 Q64 RoPE + 1024-Ring idx_k_raw @ pos=1,048,575: max_q_err=%.3e (FP32), max_comp_err=%.3e (FP16)\n",
                   max_q_err, max_comp_err);
            assert(max_q_err < 1e-5);
            assert(max_comp_err < 3e-3);
            printf("  PASS: Qwen4 1M Q64 RoPE & 1024-slot ring wrap exact vs FP64!\n");

            // ----------------------------------------------------------------
            // 1C. Qwen4 Full-1M QSA Sparse Top-512 Indexer (262,144 groups!)
            // ----------------------------------------------------------------
            id<MTLComputePipelineState> pso_score_long  = load_pso(dev, q4_lib, @"qsa_indexer_score_long");
            id<MTLComputePipelineState> pso_select_long = load_pso(dev, q4_lib, @"qsa_indexer_select_long");

            const uint32_t kGroups1M = 262144u; // 1,048,576 / 4
            const uint32_t test_M = 5u;
            id<MTLBuffer> buf_scores = [dev newBufferWithLength:(size_t)test_M * kGroups1M * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_topk   = [dev newBufferWithLength:(size_t)test_M * 512 * sizeof(int) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_zctrl  = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_iq     = [dev newBufferWithLength:(size_t)test_M * 512 * sizeof(float) options:MTLResourceStorageModeShared];
            memset(buf_zctrl.contents, 0, 256);

            // Set idx_q[t, h, d] = 1.0 for d < 32, 0 elsewhere so dot product is controlled & deterministic
            float* iq_ptr = (float*)buf_iq.contents;
            memset(iq_ptr, 0, (size_t)test_M * 512 * sizeof(float));
            for (uint32_t t = 0; t < test_M; t++) {
                for (uint32_t h = 0; h < 4u; h++) {
                    for (uint32_t d = 0; d < 32u; d++) {
                        iq_ptr[t * 512u + h * 128u + d] = 1.0f;
                    }
                }
            }

            // Fill all 262,144 groups in buf_icomp with small random values in [0.0, 0.2],
            // then plant 512 distinct "needle" groups scattered from g=0 to g=262,143 with high score!
            __fp16* ic_ptr = (__fp16*)buf_icomp.contents;
            std::uniform_real_distribution<float> bg_dist(0.0f, 0.15f);
            for (uint32_t g = 0; g < kGroups1M; g++) {
                float base_v = bg_dist(rng);
                for (uint32_t d = 0; d < 128u; d++) {
                    ic_ptr[(size_t)g * 128u + d] = (__fp16)(d < 32u ? base_v : 0.0f);
                }
            }
            std::unordered_set<int> planted;
            // Spread 512 planted needles across the entire 1M range including edges (0, 4096, 4097, 262142, 262143)
            std::vector<uint32_t> must_include = {0u, 1u, 4095u, 4096u, 4097u, 65536u, 131072u, 200000u, 262142u, 262143u};
            for (uint32_t g : must_include) planted.insert((int)g);
            for (uint32_t k = 0; planted.size() < 512u; k++) {
                uint32_t g = (k * 511u + 17u) % (kGroups1M - 1u); // stay < 262,143 so valid for pos=1,048,571..1,048,575
                planted.insert((int)g);
            }
            for (int g : planted) {
                // Distinctly higher than background [0, 0.15] -> score >= 0.60 * 32 * 4 / sqrt(128) = 6.79 vs bg <= 1.70
                float nv = (g == 262143) ? 0.90f : (0.50f + 0.0005f * (float)(g % 512));
                for (uint32_t d = 0; d < 32u; d++) ic_ptr[(size_t)g * 128u + d] = (__fp16)nv;
            }

            // Dispatch M=5 spanning pos = 1,048,571 .. 1,048,575!
            // Note: pos=1,048,571 has complete_groups=262,143 (does NOT include g=262,143!);
            //       pos=1,048,575 has complete_groups=262,144 (DOES include g=262,143!)
            uint32_t pos_start = 1048571u, t_off = 0u, sub_M = test_M, stride_g = kGroups1M;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_score_long];
            [enc setBuffer:buf_iq offset:0 atIndex:0];
            [enc setBuffer:buf_icomp offset:0 atIndex:1];
            [enc setBuffer:buf_scores offset:0 atIndex:2];
            [enc setBuffer:buf_zctrl offset:0 atIndex:3];
            [enc setBytes:&pos_start length:4 atIndex:4];
            [enc setBytes:&t_off length:4 atIndex:5];
            [enc setBytes:&sub_M length:4 atIndex:6];
            [enc setBytes:&stride_g length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((stride_g + 7u) / 8u, (sub_M + 3u) / 4u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:pso_select_long];
            [enc setBuffer:buf_scores offset:0 atIndex:0];
            [enc setBuffer:buf_topk offset:0 atIndex:1];
            [enc setBuffer:buf_zctrl offset:0 atIndex:2];
            [enc setBytes:&pos_start length:4 atIndex:3];
            [enc setBytes:&t_off length:4 atIndex:4];
            [enc setBytes:&sub_M length:4 atIndex:5];
            [enc setBytes:&stride_g length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(sub_M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const int* topk = (const int*)buf_topk.contents;
            // Token t=4 (pos=1,048,575) MUST recall ALL 512/512 planted needles (including g=262,143!)
            std::unordered_set<int> got_last(topk + 4 * 512, topk + 5 * 512);
            int hits_last = 0;
            for (int g : planted) if (got_last.count(g)) hits_last++;
            assert(got_last.size() == 512u);
            assert(hits_last == 512);

            // Token t=0 (pos=1,048,571) has complete_groups=262,143: MUST NOT include g=262,143, MUST include all other 511!
            std::unordered_set<int> got_first(topk, topk + 512);
            assert(got_first.size() == 512u);
            assert(got_first.count(262143) == 0);
            int hits_first = 0;
            for (int g : planted) if (g < 262143 && got_first.count(g)) hits_first++;
            assert(hits_first == 511);

            // Measure M=1 GPU latency at FULL 1M (262,144 groups) broken down by pass!
            uint32_t pos1m = 1048575u, m1 = 1u;
            double score_ms_sum = 0.0, select_ms_sum = 0.0;
            for (int r = 0; r < 6; r++) {
                id<MTLCommandBuffer> cb2a = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e2a = [cb2a computeCommandEncoder];
                [e2a setComputePipelineState:pso_score_long];
                [e2a setBuffer:buf_iq offset:0 atIndex:0];
                [e2a setBuffer:buf_icomp offset:0 atIndex:1];
                [e2a setBuffer:buf_scores offset:0 atIndex:2];
                [e2a setBuffer:buf_zctrl offset:0 atIndex:3];
                [e2a setBytes:&pos1m length:4 atIndex:4];
                [e2a setBytes:&t_off length:4 atIndex:5];
                [e2a setBytes:&m1 length:4 atIndex:6];
                [e2a setBytes:&stride_g length:4 atIndex:7];
                [e2a dispatchThreadgroups:MTLSizeMake((stride_g + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e2a endEncoding];
                [cb2a commit];
                [cb2a waitUntilCompleted];

                id<MTLCommandBuffer> cb2b = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e2b = [cb2b computeCommandEncoder];
                [e2b setComputePipelineState:pso_select_long];
                [e2b setBuffer:buf_scores offset:0 atIndex:0];
                [e2b setBuffer:buf_topk offset:0 atIndex:1];
                [e2b setBuffer:buf_zctrl offset:0 atIndex:2];
                [e2b setBytes:&pos1m length:4 atIndex:3];
                [e2b setBytes:&t_off length:4 atIndex:4];
                [e2b setBytes:&m1 length:4 atIndex:5];
                [e2b setBytes:&stride_g length:4 atIndex:6];
                [e2b dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e2b endEncoding];
                [cb2b commit];
                [cb2b waitUntilCompleted];
                if (r >= 1) {
                    score_ms_sum  += (cb2a.GPUEndTime - cb2a.GPUStartTime) * 1e3;
                    select_ms_sum += (cb2b.GPUEndTime - cb2b.GPUStartTime) * 1e3;
                }
            }
            // Also verify ascending sorted order of topk_groups[0..511]!
            for (int i = 1; i < 512; i++) assert(topk[i - 1] < topk[i]);
            printf("  [1C] Qwen4 Full-1M QSA Top-512 (262,144 groups): 512/512 EXACT sorted recall | M=1 GPU=%.3f ms/layer (score=%.3f + select=%.3f)\n",
                   (score_ms_sum + select_ms_sum) / 5.0, score_ms_sum / 5.0, select_ms_sum / 5.0);

            // Also verify fallback branch (extreme outlier forcing >2048 items into bin 0!)
            float* sc_ptr = (float*)buf_scores.contents;
            for (uint32_t g = 0; g < kGroups1M; g++) sc_ptr[g] = 0.001f * (float)(g % 100);
            sc_ptr[0] = 1e6f; // Massive outlier forces all other 262,143 items into bin 0!
            int planted_fb = 0;
            for (int g : planted) {
                if (g == 0) continue;
                sc_ptr[g] = 5.0f + 0.001f * (float)planted_fb++;
            }
            {
                id<MTLCommandBuffer> cb3 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e3 = [cb3 computeCommandEncoder];
                [e3 setComputePipelineState:pso_select_long];
                [e3 setBuffer:buf_scores offset:0 atIndex:0];
                [e3 setBuffer:buf_topk offset:0 atIndex:1];
                [e3 setBuffer:buf_zctrl offset:0 atIndex:2];
                [e3 setBytes:&pos1m length:4 atIndex:3];
                [e3 setBytes:&t_off length:4 atIndex:4];
                [e3 setBytes:&m1 length:4 atIndex:5];
                [e3 setBytes:&stride_g length:4 atIndex:6];
                [e3 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e3 endEncoding];
                [cb3 commit];
                [cb3 waitUntilCompleted];
            }
            std::unordered_set<int> got_fb(topk, topk + 512);
            int hits_fb = 0;
            for (int g : planted) if (got_fb.count(g)) hits_fb++;
            assert(got_fb.size() == 512u && hits_fb == 512);
            printf("  PASS: Qwen4 1M QSA fallback branch (extreme outlier) also 512/512 EXACT recall!\n");
        }

        // --------------------------------------------------------------------
        // 1D. Muse-Glimmer Q64 RoPE exactness at pos up to 1,048,575 (vs FP64)
        // --------------------------------------------------------------------
        {
            id<MTLComputePipelineState> pso_mg_prep = load_pso(dev, mg_lib, @"mg_qkv_prep");
            id<MTLBuffer> buf_qkvg  = [dev newBufferWithLength:8704 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_tq64  = [dev newBufferWithLength:64 * sizeof(uint64_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_Q     = [dev newBufferWithLength:32 * 128 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_K     = [dev newBufferWithLength:2 * 4096 * 128 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_V     = [dev newBufferWithLength:2 * 4096 * 128 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_zctrl = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
            memset(buf_zctrl.contents, 0, 256);

            constexpr double kTwoPi = 6.283185307179586476925286766559;
            constexpr double kTheta = 500000.0;
            uint64_t* tq64 = (uint64_t*)buf_tq64.contents;
            for (int i = 0; i < 64; i++) {
                double inv_f = 1.0 / std::pow(kTheta, (2.0 * (double)i) / 128.0);
                double turns = inv_f / kTwoPi;
                double t32   = turns * 4294967296.0;
                uint64_t hi  = (uint64_t)std::floor(t32);
                uint64_t lo  = (uint64_t)std::llround((t32 - (double)hi) * 4294967296.0);
                tq64[i] = (hi << 32) + lo;
            }

            std::mt19937 rng(54321);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            float* qkvg = (float*)buf_qkvg.contents;
            for (int i = 0; i < 8704; i++) qkvg[i] = dist(rng);

            const uint32_t test_positions[] = {0u, 123u, 16384u, 262144u, 1048575u};
            double max_mg_q_err = 0.0, max_mg_k_err = 0.0;
            for (uint32_t pos : test_positions) {
                uint32_t kv_cap = 4096u, is_local = 1u;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_mg_prep];
                [enc setBuffer:buf_qkvg offset:0 atIndex:0];
                [enc setBuffer:buf_tq64 offset:0 atIndex:1];
                [enc setBuffer:buf_Q offset:0 atIndex:2];
                [enc setBuffer:buf_K offset:0 atIndex:3];
                [enc setBuffer:buf_V offset:0 atIndex:4];
                [enc setBuffer:buf_zctrl offset:0 atIndex:5];
                [enc setBytes:&pos length:4 atIndex:6];
                [enc setBytes:&kv_cap length:4 atIndex:7];
                [enc setBytes:&is_local length:4 atIndex:8];
                const uint32_t depth = 0u; // one row, no draft tree
                [enc setBytes:&depth length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(34, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                // Verify Q head 0 (FP32) & K head 0 (FP16 at ring slot pos & 4095) vs FP64 CPU ref
                double qss = 0.0, kss = 0.0;
                for (int d = 0; d < 128; d++) {
                    qss += (double)qkvg[d] * (double)qkvg[d];
                    kss += (double)qkvg[4096 + d] * (double)qkvg[4096 + d];
                }
                double qinv = 3.87 / std::sqrt(qss / 128.0 + 1e-5);
                double kinv = 1.0  / std::sqrt(kss / 128.0 + 1e-5);
                const float* q_gpu = (const float*)buf_Q.contents;
                uint32_t slot = pos & 4095u;
                const __fp16* k_gpu = (const __fp16*)buf_K.contents + (size_t)slot * 128u;
                for (int d = 0; d < 128; d++) {
                    int hd = d & 63;
                    double inv_f = 1.0 / std::pow(kTheta, (2.0 * (double)hd) / 128.0);
                    double ang = (double)pos * inv_f;
                    double c = std::cos(ang), s = std::sin(ang);
                    double qref = (d < 64) ? (qkvg[d] * qinv * c - qkvg[d + 64] * qinv * s)
                                           : (qkvg[d] * qinv * c + qkvg[d - 64] * qinv * s);
                    double kref = (d < 64) ? (qkvg[4096 + d] * kinv * c - qkvg[4096 + d + 64] * kinv * s)
                                           : (qkvg[4096 + d] * kinv * c + qkvg[4096 + d - 64] * kinv * s);
                    max_mg_q_err = std::max(max_mg_q_err, std::fabs((double)q_gpu[d] - qref));
                    max_mg_k_err = std::max(max_mg_k_err, std::fabs((double)(float)k_gpu[d] - kref));
                }
            }
            printf("  [1D] Muse-Glimmer Q64 RoPE @ pos=1,048,575: max_q_err=%.3e (FP32), max_k_err=%.3e (FP16)\n",
                   max_mg_q_err, max_mg_k_err);
            assert(max_mg_q_err < 3e-5);
            assert(max_mg_k_err < 3e-3);
            printf("  PASS: Muse-Glimmer 1M Q64 RoPE exact vs FP64!\n");
        }
        return 0;
    }
}

// ============================================================================
// PART 2A: Live Qwen4-35B-A3B Engine @ max_seq = 1,048,576 (Crossing 16K Boundary!)
// ============================================================================

struct TokenCollector {
    std::vector<int> tokens;
};

static void collect_cb(int tid, double, int, void* vctx) {
    ((TokenCollector*)vctx)->tokens.push_back(tid);
}

static int argmax_vec(const float* v, int n) {
    int bi = 0;
    float bv = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; bi = i; }
    }
    return bi;
}

static int test_live_qwen4_1m(const char* model_dir) {
    printf("\n=== PART 2A: LIVE QWEN4-35B-A3B @ 1M CONTEXT (Dynamic KV Growth + >16K QSA) ===\n");
    LomEngine* eng = lom_create_ex("qwen4", model_dir, "engine/qwen4/qwen4_kernels.metal",
                                   1048576, "/tmp/lom_1m_cache", 0, nullptr, nullptr);
    if (!eng) { fprintf(stderr, "FAIL: lom_create_ex(qwen4, 1048576) failed\n"); return 1; }

    int max_seq = lom_get_max_seq(eng);
    double alloc_gb_init = (double)lom_get_gpu_allocated_bytes(eng) / 1e9;
    printf("  Loaded Qwen4: max_seq=%d | initial GPU alloc=%.2f GB (dynamic kv_cap=16384!)\n",
           max_seq, alloc_gb_init);
    assert(max_seq == 1048576);
    assert(alloc_gb_init < 36.0); // Proves we did NOT eagerly allocate 55+ GB!

    // Prefill 16,380 tokens (right before initial 16,384 kv_cap boundary!)
    const int kPrefillLen = 16380;
    std::vector<int> prompt(kPrefillLen);
    for (int i = 0; i < kPrefillLen; i++) prompt[i] = 100 + ((i * 73 + 19) % 50000);

    double t0 = now_sec();
    const float* lg = lom_prefill(eng, prompt.data(), kPrefillLen);
    double pre_dt = now_sec() - t0;
    assert(lg != nullptr);
    assert(lom_get_seq_pos(eng) == kPrefillLen);
    printf("  Prefilled %d tokens in %.2f s (%.1f tok/s) | GPU=%.2f GB\n",
           kPrefillLen, pre_dt, kPrefillLen / pre_dt, lom_get_gpu_allocated_bytes(eng) / 1e9);

    // Verify finite logits
    for (int i = 0; i < 1024; i++) assert(std::isfinite(lg[i]));
    int first_tok = argmax_vec(lg, 248320);

    // Save state right at pos = 16,380 (just below 16,384!)
    assert(lom_save_state(eng, 0) == 0);

    // Stream 24 greedy tokens crossing 16,380 -> 16,404 via 2-deep GPU-pipelined decode!
    // This triggers dynamic KV growth (16,384 -> 32,768) mid-stream AND transitions
    // into qsa_indexer_score_long + qsa_indexer_select_long (>4096 groups)!
    TokenCollector col{};
    LomStreamStats st{};
    int n_gen = lom_generate_stream_mm(
        eng, nullptr, 0, nullptr, 0, 24,
        0.0f, 1.0f, 0, 42, 0, nullptr, 0, nullptr, collect_cb, &col, &st
    );
    assert(n_gen == 24);
    assert((int)col.tokens.size() == 24);
    assert(col.tokens[0] == first_tok);
    int pos_after_stream = lom_get_seq_pos(eng);
    double alloc_gb_grown = (double)lom_get_gpu_allocated_bytes(eng) / 1e9;
    printf("  Pipelined stream crossed 16,384 -> seq_pos=%d | decode=%.2f tok/s | GPU=%.2f GB\n",
           pos_after_stream, (st.decode_tokens - 1) / std::max(1e-6, st.decode_sec), alloc_gb_grown);
    assert(pos_after_stream == kPrefillLen + 23);

    // Now restore slot 0 (pos=16,380) and run synchronous lom_decode_one for exact same 23 steps!
    assert(lom_restore_state(eng, 0) == 0);
    assert(lom_get_seq_pos(eng) == kPrefillLen);
    std::vector<int> sync_toks;
    sync_toks.push_back(first_tok);
    int cur = first_tok;
    for (int s = 0; s < 23; s++) {
        const float* slg = lom_decode_one(eng, cur);
        assert(slg != nullptr);
        cur = argmax_vec(slg, 248320);
        sync_toks.push_back(cur);
    }
    if (sync_toks != col.tokens) {
        fprintf(stderr, "  MISMATCH between sync_toks and pipelined col.tokens:\n");
        for (size_t i = 0; i < std::min(sync_toks.size(), col.tokens.size()); i++) {
            if (sync_toks[i] != col.tokens[i]) {
                fprintf(stderr, "    First diff at step %zu (pos=%d): sync=%d pipe=%d\n",
                        i, kPrefillLen + (int)i - 1, sync_toks[i], col.tokens[i]);
                break;
            }
        }
        return 1;
    }
    printf("  PASS: 24/24 BIT-EXACT GREEDY PARITY across 16,384 dynamic KV growth & >16K QSA transition!\n");

    // Verify save_state / restore_state past 16K (at pos = 16,403) gives 0.0 max logit diff!
    assert(lom_save_state(eng, 1) == 0);
    const float* lg_a = lom_decode_one(eng, cur);
    std::vector<float> ref_lg(lg_a, lg_a + 248320);
    assert(lom_restore_state(eng, 1) == 0);
    const float* lg_b = lom_decode_one(eng, cur);
    float max_diff = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < 248320; i++) {
        max_diff = std::max(max_diff, std::fabs(ref_lg[i] - lg_b[i]));
        dot += (double)ref_lg[i] * (double)lg_b[i];
        na  += (double)ref_lg[i] * (double)ref_lg[i];
        nb  += (double)lg_b[i]   * (double)lg_b[i];
    }
    double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    printf("  Save/Restore @ pos=%d: max_logit_diff=%.6f | cos_sim=%.8f | argmax %d vs %d\n",
           lom_get_seq_pos(eng), max_diff, cos_sim, argmax_vec(ref_lg.data(), 248320), argmax_vec(lg_b, 248320));
    assert(max_diff == 0.0f);
    printf("  PASS: Qwen4 save/restore bit-exact past 16K (with 1024-ring idx_k_raw)!\n");

    lom_destroy(eng);
    return 0;
}

// ============================================================================
// PART 2B: Live Muse-Glimmer-1.5-30B @ max_seq = 1,048,576 (16.4K Passkey Recall!)
// ============================================================================

static int test_live_muse_glimmer_1m(const char* model_dir) {
    printf("\n=== PART 2B: LIVE MUSE-GLIMMER-1.5-30B @ 1M CONTEXT (Dynamic KV Growth + Passkey Recall) ===\n");
    LomTokenizer* tok = lom_tok_create("muse_glimmer", model_dir);
    assert(tok != nullptr);

    LomEngine* eng = lom_create_ex("muse_glimmer", model_dir, "engine/muse_glimmer/muse_glimmer_kernels.metal",
                                   1048576, "/tmp/lom_1m_cache", 0, nullptr, nullptr);
    if (!eng) { fprintf(stderr, "FAIL: lom_create_ex(muse_glimmer, 1048576) failed\n"); return 1; }

    int max_seq = lom_get_max_seq(eng);
    double alloc_gb_init = (double)lom_get_gpu_allocated_bytes(eng) / 1e9;
    printf("  Loaded Muse-Glimmer: max_seq=%d | initial GPU alloc=%.2f GB (dynamic kv_cap=16384!)\n",
           max_seq, alloc_gb_init);
    assert(max_seq == 1048576);
    LomModelInfo info{};
    lom_get_model_info(eng, &info);
    const bool has_draft = (info.capabilities & LOM_CAP_DRAFT_MODEL) != 0; // adds about 3 GB
    assert(alloc_gb_init < (has_draft ? 36.5 : 33.0)); // Proves we did NOT eagerly allocate 45 GB!

    // Construct a REAL Needle-in-a-Haystack passkey prompt just under 16,384 tokens
    // so the needle sits >16,300 tokens back (8x past the 2048 SWA window -> 100% reliant on Global KV!)
    // and generation crosses the 16,384 dynamic kv_cap boundary mid-stream!
    std::string haystack =
        "The secret verification code is 749281. Remember this exact 6-digit code.\n\n";
    const std::string filler =
        "The sky is blue and grass is green in the quiet valley beyond the hills. "
        "Travelers often walk along the winding river path in the early morning breeze. ";

    // Grow haystack until formatted prompt is ~16,370 tokens (right before 16,384 boundary!)
    auto build_prompt_ids = [&](const std::string& body) -> std::vector<int> {
        LomChatMessageC msgs[2];
        msgs[0] = {"system", "You are a helpful assistant.", "", nullptr, 0, 0};
        msgs[1] = {"user", body.c_str(), "", nullptr, 0, 0};
        int32_t* raw = nullptr;
        int n = lom_tok_apply_chat_template(tok, msgs, 2, "low", 1, 0, &raw);
        assert(n > 0 && raw != nullptr);
        std::vector<int> ids(raw, raw + n);
        lom_tok_free_ids(raw);
        return ids;
    };

    const std::string question =
        "\n\nQuestion: What is the secret verification code mentioned at the very beginning? "
        "Reply directly with the 6-digit number.";
    // Binary search exact number of filler repetitions so prompt lands strictly in [16340, 16380]
    // (< 16,384 initial kv_cap so 2-deep pipelined decode crosses 16,384 -> 32,768 mid-stream!)
    int lo_rep = 300, hi_rep = 600, best_rep = 450;
    while (lo_rep <= hi_rep) {
        int mid = (lo_rep + hi_rep) / 2;
        std::string body = haystack;
        body.reserve(haystack.size() + (size_t)mid * filler.size() + question.size());
        for (int r = 0; r < mid; r++) body += filler;
        body += question;
        auto ids = build_prompt_ids(body);
        if ((int)ids.size() <= 16375) {
            best_rep = mid;
            lo_rep = mid + 1;
        } else {
            hi_rep = mid - 1;
        }
    }
    std::string final_body = haystack;
    for (int r = 0; r < best_rep; r++) final_body += filler;
    // Fine-pad with single-token words so prompt lands tightly in [16375, 16381] (< 16,384)
    // guaranteeing even concise passkey replies (~15 tok) cross the 16,384 -> 32,768 growth boundary!
    std::vector<int> prompt_ids = build_prompt_ids(final_body + question);
    while ((int)prompt_ids.size() < 16376) {
        std::string cand = final_body + " note";
        auto cand_ids = build_prompt_ids(cand + question);
        if ((int)cand_ids.size() >= 16382) break;
        final_body = std::move(cand);
        prompt_ids = std::move(cand_ids);
    }
    int n_prompt = (int)prompt_ids.size();
    assert(n_prompt > 16300 && n_prompt < 16384);
    printf("  Built real Needle-in-a-Haystack prompt: %d tokens (< 16,384 -> stream will cross dynamic KV growth!)\n", n_prompt);

    double t0 = now_sec();
    const float* lg = lom_prefill(eng, prompt_ids.data(), n_prompt);
    double pre_dt = now_sec() - t0;
    assert(lg != nullptr);
    assert(lom_get_seq_pos(eng) == n_prompt);
    printf("  Prefilled %d tokens in %.2f s (%.1f tok/s) | GPU=%.2f GB\n",
           n_prompt, pre_dt, n_prompt / pre_dt, lom_get_gpu_allocated_bytes(eng) / 1e9);

    assert(lom_save_state(eng, 0) == 0);

    // Stream up to 80 greedy tokens -> crosses 16,384 dynamic kv_cap mid-pipeline!
    int stop_ids[2] = {lom_tok_eos_id(tok), lom_tok_eot_id(tok)};
    TokenCollector col{};
    LomStreamStats st{};
    int n_gen = lom_generate_stream_mm(
        eng, nullptr, 0, nullptr, 0, 80,
        0.0f, 1.0f, 0, 42, 0, stop_ids, 2, nullptr, collect_cb, &col, &st
    );
    assert(n_gen > 0);
    int pos_after = lom_get_seq_pos(eng);
    double alloc_gb_grown = (double)lom_get_gpu_allocated_bytes(eng) / 1e9;

    // Decode generated tokens to text
    LomUTF8Stream* u8 = lom_utf8_stream_create();
    std::string out_text;
    char buf[256];
    for (int tid : col.tokens) {
        size_t nb = lom_utf8_stream_push(u8, tok, tid, 0, buf, sizeof(buf));
        if (nb > 0) out_text.append(buf, nb);
    }
    size_t fl = lom_utf8_stream_flush(u8, buf, sizeof(buf));
    if (fl > 0) out_text.append(buf, fl);
    lom_utf8_stream_destroy(u8);

    printf("  Generated %d tokens -> seq_pos=%d | decode=%.2f tok/s | GPU=%.2f GB\n",
           n_gen, pos_after, (st.decode_tokens > 1 ? (st.decode_tokens - 1) / std::max(1e-6, st.decode_sec) : 0.0), alloc_gb_grown);
    printf("  Response text: \"%s\"\n", out_text.c_str());
    assert(pos_after > 16384); // Confirmed crossing 16,384 boundary mid-stream!
    assert(out_text.find("749281") != std::string::npos);
    printf("  PASS: Muse-Glimmer 1.5 recalled exact passkey '749281' across 16,384+ tokens & live KV growth!\n");

    // Verify save_state / restore_state past 16,384 gives 0.0 max logit diff!
    assert(lom_save_state(eng, 1) == 0);
    int probe_tok = col.tokens.back();
    const float* lg_a = lom_decode_one(eng, probe_tok);
    std::vector<float> ref_lg(lg_a, lg_a + 202048);
    assert(lom_restore_state(eng, 1) == 0);
    const float* lg_b = lom_decode_one(eng, probe_tok);
    float max_diff = 0.0f;
    for (int i = 0; i < 202048; i++) max_diff = std::max(max_diff, std::fabs(ref_lg[i] - lg_b[i]));
    printf("  Save/Restore @ pos=%d: max_logit_diff=%.6f\n", lom_get_seq_pos(eng), max_diff);
    assert(max_diff == 0.0f);
    printf("  PASS: Muse-Glimmer save/restore bit-exact past 16K!\n");

    lom_destroy(eng);
    lom_tok_destroy(tok);
    return 0;
}

int main(int argc, char** argv) {
    const char* qwen4_dir = nullptr;
    const char* muse_dir  = nullptr;
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--qwen4") == 0) qwen4_dir = argv[++i];
        else if (strcmp(argv[i], "--muse") == 0) muse_dir = argv[++i];
    }

    if (test_gpu_kernels_1m() != 0) return 1;
    if (qwen4_dir && test_live_qwen4_1m(qwen4_dir) != 0) return 1;
    if (muse_dir  && test_live_muse_glimmer_1m(muse_dir) != 0) return 1;

    printf("\nALL 1M LONG-CONTEXT TESTS PASSED!\n");
    return 0;
}

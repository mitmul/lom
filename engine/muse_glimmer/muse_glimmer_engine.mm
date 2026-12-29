#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "muse_glimmer_api.h"
#include "muse_glimmer_vision.h"
#include "muse_glimmer_dflash.h"
#include "../common/lom_api.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

static double now_sec(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

static constexpr uint32_t kNumLayers       = 52;
static constexpr uint32_t kNumLocalLayers  = 39;
static constexpr uint32_t kNumGlobalLayers = 13;
static constexpr uint32_t kHidden          = 6656;
static constexpr uint32_t kInterm          = 19968;
static constexpr uint32_t kVocabSize       = 202048;
static constexpr uint32_t kQKVG            = 8704;
static constexpr uint32_t kSWABufLen             = 4096; // 2048 window + 2048 rollback headroom (1-cycle &4095 mask)
static constexpr uint32_t kMaxSplits             = 128;  // Up to 256 TGs for 1M global Split-KV decode (local SWA uses <=32)
static constexpr uint32_t kMaxBatchPrefill       = 512;
static constexpr uint32_t kMaxSpecDraft          = 7;    // n-gram drafts per round (verify batch <= 8)
static constexpr uint32_t kMaxFewRow             = 16;   // rows of one few-row GEMM / verification pass
static constexpr size_t   kSpecArgStride         = 256;
static constexpr uint32_t kMuseGlimmerMaxContext = 1048576u; // Official Muse-Glimmer-1.5 1M context limit!
static constexpr uint32_t kInitialGlobalKvCap    = 16384u;   // Dynamic global KV starts at 16K (218 MB), grows 2x on demand!
static constexpr int      kNumSavedSlots         = 4;
static constexpr double   kRefDramCeiling        = 356.23;

static uint64_t mg_fnv1a_64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = seed;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct TensorRef {
    size_t offset = 0;
    size_t nbytes = 0;
};

struct WeightRef {
    TensorRef q;
    TensorRef s;
    bool      is_q4 = false;
    size_t    tiled = mgdf::kNotTiled; // offset of the re-ordered scales in fr.buf_tiled
};

struct MgLayerRefs {
    bool is_local   = true;
    int  local_idx  = -1; // 0..38
    int  global_idx = -1; // 0..12

    TensorRef input_norm;
    TensorRef post_attn_norm;
    TensorRef pre_ffn_norm;
    TensorRef post_ffn_norm;
    WeightRef qkvg;
    WeightRef o_proj;
    WeightRef mlp_gu;
    WeightRef mlp_down;
};

struct DecodeCtrlHost {
    int32_t  abort;
    int32_t  next_tok;
    uint32_t step_count;
    uint32_t n_stop_ids;
    int32_t  stop_ids[8];
    float    max_logit;
    float    sum_all;
    float    sum_hi;
    uint32_t cand_count;
    uint32_t reserved[3];
};

struct StepResultHost {
    int32_t token_id;
    int32_t status;
};

struct SavedState {
    bool valid = false;
    uint32_t seq_pos = 0;
    std::vector<int>     token_hist;
    std::vector<uint8_t> local_k;
    std::vector<uint8_t> local_v;
    std::vector<uint8_t> global_k;
    std::vector<uint8_t> global_v;
    uint32_t df_lo = 0, df_hi = 0; // drafter context positions held in df_k / df_v
    std::vector<uint8_t> df_k;
    std::vector<uint8_t> df_v;
};

static inline void barrier(id<MTLComputeCommandEncoder> enc) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

// Exact CPU sampling (greedy / temperature + top_k + top_p), also returns normalized sparse probs if requested
struct SparseProb {
    int   id;
    float p;
};

static int sample_from_logits(
    const float* logits,
    float temperature, float top_p, int top_k,
    std::mt19937_64& rng,
    std::vector<SparseProb>* out_dist = nullptr
) {
    if (out_dist) out_dist->clear();
    if (temperature <= 1e-6f) {
        int best_i = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < kVocabSize; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = (int)i; }
        }
        if (out_dist) out_dist->push_back({best_i, 1.0f});
        return best_i;
    }

    float max_v = -1e38f;
    for (uint32_t i = 0; i < kVocabSize; i++) if (logits[i] > max_v) max_v = logits[i];

    float inv_t = 1.0f / temperature;
    float cutoff = max_v - 20.0f * temperature;
    std::vector<std::pair<float, int>> cands;
    cands.reserve(256);
    double sum_all = 0.0;
    for (uint32_t i = 0; i < kVocabSize; i++) {
        float v = logits[i];
        if (v >= cutoff) {
            float e = std::exp((v - max_v) * inv_t);
            sum_all += e;
            cands.emplace_back(e, (int)i);
        }
    }
    if (cands.empty()) return 0;

    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    size_t limit = cands.size();
    if (top_k > 0 && (size_t)top_k < limit) {
        std::nth_element(cands.begin(), cands.begin() + top_k, cands.end(), cmp);
        cands.resize((size_t)top_k);
        limit = (size_t)top_k;
    }
    std::sort(cands.begin(), cands.end(), cmp);

    size_t keep = limit;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        double denom = (top_k > 0) ? 0.0 : sum_all;
        if (top_k > 0) {
            for (size_t i = 0; i < limit; i++) denom += cands[i].first;
        }
        if (denom <= 0.0) denom = 1.0;
        keep = 0;
        for (size_t i = 0; i < limit; i++) {
            cum += (double)cands[i].first / denom;
            keep = i + 1;
            if (cum >= (double)top_p) break;
        }
        if (keep < 1) keep = 1;
    }

    double new_sum = 0.0;
    for (size_t i = 0; i < keep; i++) new_sum += cands[i].first;
    if (out_dist) {
        out_dist->reserve(keep);
        for (size_t i = 0; i < keep; i++) {
            out_dist->push_back({cands[i].second, (float)((double)cands[i].first / new_sum)});
        }
    }
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double target = u01(rng) * new_sum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; i++) {
        acc += cands[i].first;
        if (target <= acc) return cands[i].second;
    }
    return cands[keep - 1].second;
}

// Prompt / N-gram Lookup Speculative Drafter (0 extra weights, 100% lossless!)
static int draft_ngram_pld(const std::vector<int>& hist, int max_k, int* out_draft) {
    const int n = (int)hist.size();
    if (n < 6 || max_k <= 0) return 0;
    for (int ng = std::min(5, n - 2); ng >= 2; ng--) {
        // Search backwards for most recent matching n-gram suffix
        for (int pos = n - ng - 1; pos >= 0; pos--) {
            bool match = true;
            for (int j = 0; j < ng; j++) {
                if (hist[(size_t)(pos + j)] != hist[(size_t)(n - ng + j)]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                int avail = (n - 1) - (pos + ng);
                int k = std::min(max_k, avail);
                if (k >= 2) {
                    for (int d = 0; d < k; d++) {
                        out_draft[d] = hist[(size_t)(pos + ng + d)];
                    }
                    return k;
                }
            }
        }
    }
    return 0;
}

static std::string resolve_vision_bin(const char* model_dir, const char* explicit_path) {
    if (explicit_path && explicit_path[0] && access(explicit_path, R_OK) == 0) {
        return std::string(explicit_path);
    }
    if (!model_dir || !model_dir[0]) return {};
    std::string dir(model_dir);
    std::vector<std::string> cands;
    cands.push_back(dir + "/muse_glimmer_vision.bin");
    size_t slash = dir.find_last_of('/');
    if (slash != std::string::npos) {
        std::string parent = dir.substr(0, slash);
        cands.push_back(parent + "/Muse-Glimmer-1.5-30B-metal/muse_glimmer_vision.bin");
        cands.push_back(parent + "/muse_glimmer_vision.bin");
    }
    for (const auto& p : cands) {
        if (access(p.c_str(), R_OK) == 0) return p;
    }
    return {};
}

} // namespace

struct MuseGlimmerEngine {
    id<MTLDevice>       dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary>      lib = nil;
    id<MTLResidencySet> residency_set = nil;

    std::string model_dir;
    std::string model_display_name = "Muse-Glimmer-1.5-30B";
    std::string quant_desc         = "Q8_g64 Lossless";
    MuseGlimmerVisionEncoder* vision = nullptr;

    // Pipelines (Q8_sym_g64_amax + Q4_g64_span hardware-limit kernels!)
    id<MTLComputePipelineState> pso_embed_m1            = nil;
    id<MTLComputePipelineState> pso_embed_batched_mm    = nil;
    id<MTLComputePipelineState> pso_post_res_pre        = nil;
    id<MTLComputePipelineState> pso_gemv_4lpg_nr2       = nil;
    id<MTLComputePipelineState> pso_gemv_sk2_nr2        = nil;
    id<MTLComputePipelineState> pso_gemv_sk2_swiglu     = nil;
    id<MTLComputePipelineState> pso_gemv_sk2_lm_head    = nil;
    id<MTLComputePipelineState> pso_gemm_32x64          = nil;
    id<MTLComputePipelineState> pso_gemm_64x64          = nil;
    id<MTLComputePipelineState> pso_q4_gemv_4lpg_nr4    = nil;
    id<MTLComputePipelineState> pso_q4_gemv_sk2_2lpg    = nil;
    id<MTLComputePipelineState> pso_q4_gemv_sk2_4lpg    = nil;
    id<MTLComputePipelineState> pso_q4_gemv_4lpg_swiglu = nil;
    id<MTLComputePipelineState> pso_q4_gemv_4lpg_lmhead = nil;
    id<MTLComputePipelineState> pso_q4_gemm_32x64       = nil;
    id<MTLComputePipelineState> pso_q4_gemm_64x64       = nil;
    id<MTLComputePipelineState> pso_qkv_prep            = nil;
    id<MTLComputePipelineState> pso_gqa_dec_short       = nil;
    id<MTLComputePipelineState> pso_gqa_dec_splitkv     = nil;
    id<MTLComputePipelineState> pso_gqa_dec_reduce      = nil;
    id<MTLComputePipelineState> pso_gqa_prefill         = nil;
    id<MTLComputePipelineState> pso_argmax_p1           = nil;
    id<MTLComputePipelineState> pso_argmax_p2           = nil;
    id<MTLComputePipelineState> pso_samp_max_p1         = nil;
    id<MTLComputePipelineState> pso_samp_max_p2         = nil;
    id<MTLComputePipelineState> pso_samp_filt_p1        = nil;
    id<MTLComputePipelineState> pso_samp_fin            = nil;

    // Few-row GEMM, on-GPU accept/reject and the optional DFlash-2 drafter
    mgdf::FewRow   fr;
    mgdf::Drafter* df = nullptr;
    id<MTLComputePipelineState> pso_gqa_fewrow  = nil;
    id<MTLComputePipelineState> pso_topk_rows   = nil;
    id<MTLComputePipelineState> pso_accept_rows = nil;
    id<MTLComputePipelineState> pso_df_commit   = nil;
    id<MTLComputePipelineState> pso_df_compact  = nil;
    id<MTLBuffer> buf_vtop_id  = nil; // [16, 64] int
    id<MTLBuffer> buf_vtop_val = nil; // [16, 64] float
    id<MTLBuffer> buf_vtop_n   = nil; // [16] uint
    id<MTLBuffer> buf_row_out  = nil; // [16, 4] int
    id<MTLBuffer> buf_acc_rnd  = nil; // [16, 2] float
    id<MTLBuffer> buf_spec_args = nil; // [2] DfAcceptParams, kSpecArgStride apart, indexed like the tree being verified
    id<MTLBuffer> buf_row_map  = nil; // rows in sequence: depth[512] = 0, 1, .. then ancestor masks [16]

    // Zero-copy mmap weights
    void*         core_mmap = nullptr;
    size_t        core_size = 0;
    int           core_fd   = -1;
    id<MTLBuffer> buf_core  = nil;

    double active_bytes_per_tok_gb = 27.343;
    float  rope_theta = 500000.0f;

    TensorRef   w_embed;
    TensorRef   w_final_norm;
    WeightRef   w_lm_head;
    MgLayerRefs layers[kNumLayers];

    // Runtime state
    uint32_t model_max_pos = kMuseGlimmerMaxContext;
    uint32_t max_seq       = 16384;
    uint32_t kv_cap        = 0; // Dynamic allocated global KV capacity (starts at min(max_seq, 16384), doubles on demand!)
    uint32_t seq_pos       = 0;
    double   last_gpu_sec  = 0.0;
    std::vector<int> token_hist;

    // KV Cache buffers (exact FP16!)
    // Local SWA (39 layers x 2 kv_heads x 4096 x 128 x 2B = 81.8 MB K + 81.8 MB V)
    id<MTLBuffer> buf_local_k  = nil;
    id<MTLBuffer> buf_local_v  = nil;
    // Global Full (13 per-layer buffers, each [2, kv_cap, 128] FP16 -> max 536 MB/buffer at 1M!)
    id<MTLBuffer> buf_global_k[kNumGlobalLayers] = {};
    id<MTLBuffer> buf_global_v[kNumGlobalLayers] = {};

    // Precomputed Q64 fixed-point RoPE turns/position [64] uint64_t
    id<MTLBuffer> buf_inv_freq = nil;

    // Activation scratch buffers (sized for kMaxBatchPrefill = 512)
    id<MTLBuffer> buf_X          = nil; // [512, 6656] FP32 residual
    id<MTLBuffer> buf_H_norm     = nil; // [512, 6656] FP16 normed hidden
    id<MTLBuffer> buf_qkvg       = nil; // [512, 8704] FP32
    id<MTLBuffer> buf_Q          = nil; // [512, 32, 128] FP32
    id<MTLBuffer> buf_attn_out   = nil; // [512, 4096] FP16
    id<MTLBuffer> buf_proj_out   = nil; // [512, 6656] FP32
    id<MTLBuffer> buf_mlp_act    = nil; // [512, 19968] FP16
    id<MTLBuffer> buf_logits     = nil; // [16, 202048] FP32 (up to 16 verify rows or 2 pipelined slots)
    id<MTLBuffer> buf_part_m     = nil; // [32, kMaxSplits] FP32
    id<MTLBuffer> buf_part_l     = nil; // [32, kMaxSplits] FP32
    id<MTLBuffer> buf_part_o     = nil; // [32, kMaxSplits, 128] FP32

    // Input & multimodal staging
    id<MTLBuffer> buf_token_in   = nil; // [512] int
    id<MTLBuffer> buf_vis_embeds = nil; // [512, 6656] FP32
    id<MTLBuffer> buf_vis_mask   = nil; // [512] uint8

    // 2-deep pipeline control & GPU sampling scratch
    id<MTLBuffer> buf_decode_ctrl = nil;
    id<MTLBuffer> buf_zero_ctrl   = nil;
    id<MTLBuffer> buf_step_res    = nil;
    id<MTLBuffer> buf_cancel_flag = nil;
    id<MTLBuffer> buf_samp_part_v = nil; // [128] float
    id<MTLBuffer> buf_samp_part_i = nil; // [128] int
    id<MTLBuffer> buf_samp_part_h = nil; // [128] float
    id<MTLBuffer> buf_samp_cand_p = nil; // [2048] float
    id<MTLBuffer> buf_samp_cand_i = nil; // [2048] int

    SavedState saved_states[kNumSavedSlots];
};

namespace {

static bool mg_ensure_kv_capacity(MuseGlimmerEngine* eng, uint32_t needed) {
    if (!eng) return false;
    uint32_t req = std::min<uint32_t>(needed, eng->max_seq);
    if (req <= eng->kv_cap) return true;
    @autoreleasepool {
        uint32_t new_cap = std::max<uint32_t>(eng->kv_cap ? eng->kv_cap : kInitialGlobalKvCap, 256u);
        while (new_cap < req && new_cap < eng->max_seq) {
            uint64_t doubled = (uint64_t)new_cap * 2ULL;
            new_cap = (doubled >= eng->max_seq) ? eng->max_seq : (uint32_t)doubled;
        }
        new_cap = (new_cap + 63u) & ~63u;
        if (new_cap > eng->max_seq) new_cap = eng->max_seq;

        size_t per_layer_bytes = (size_t)2u * (size_t)new_cap * 128u * sizeof(uint16_t);
        id<MTLBuffer> new_k[kNumGlobalLayers] = {};
        id<MTLBuffer> new_v[kNumGlobalLayers] = {};
        bool ok = true;
        for (uint32_t g = 0; g < kNumGlobalLayers; g++) {
            new_k[g] = [eng->dev newBufferWithLength:std::max<size_t>(per_layer_bytes, 256u) options:MTLResourceStorageModeShared];
            new_v[g] = [eng->dev newBufferWithLength:std::max<size_t>(per_layer_bytes, 256u) options:MTLResourceStorageModeShared];
            if (!new_k[g] || !new_v[g]) { ok = false; break; }
        }
        if (!ok) {
            fprintf(stderr, "[MuseGlimmer] OOM growing global KV capacity %u -> %u tokens (%.2f GB)\n",
                    eng->kv_cap, new_cap, (double)(per_layer_bytes * 2u * kNumGlobalLayers) / 1e9);
            return false;
        }

        // Preserve live global KV prefix for BOTH heads (layout: [2, kv_cap, 128] FP16) via single GPU blit!
        if (eng->seq_pos > 0u && eng->kv_cap > 0u) {
            uint32_t live_pos       = std::min<uint32_t>(eng->seq_pos, eng->kv_cap);
            size_t copy_bytes       = (size_t)live_pos * 128u * sizeof(uint16_t);
            size_t old_head_stride  = (size_t)eng->kv_cap * 128u * sizeof(uint16_t);
            size_t new_head_stride  = (size_t)new_cap * 128u * sizeof(uint16_t);
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (uint32_t g = 0; g < kNumGlobalLayers; g++) {
                if (eng->buf_global_k[g]) {
                    [blit copyFromBuffer:eng->buf_global_k[g] sourceOffset:0               toBuffer:new_k[g] destinationOffset:0               size:copy_bytes];
                    [blit copyFromBuffer:eng->buf_global_k[g] sourceOffset:old_head_stride toBuffer:new_k[g] destinationOffset:new_head_stride size:copy_bytes];
                }
                if (eng->buf_global_v[g]) {
                    [blit copyFromBuffer:eng->buf_global_v[g] sourceOffset:0               toBuffer:new_v[g] destinationOffset:0               size:copy_bytes];
                    [blit copyFromBuffer:eng->buf_global_v[g] sourceOffset:old_head_stride toBuffer:new_v[g] destinationOffset:new_head_stride size:copy_bytes];
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        if (@available(macOS 15.0, *)) {
            if (eng->residency_set) {
                for (uint32_t g = 0; g < kNumGlobalLayers; g++) {
                    if (eng->buf_global_k[g]) [eng->residency_set removeAllocation:eng->buf_global_k[g]];
                    if (eng->buf_global_v[g]) [eng->residency_set removeAllocation:eng->buf_global_v[g]];
                    [eng->residency_set addAllocation:new_k[g]];
                    [eng->residency_set addAllocation:new_v[g]];
                }
                [eng->residency_set commit];
                [eng->residency_set requestResidency];
            }
        }

        for (uint32_t g = 0; g < kNumGlobalLayers; g++) {
            eng->buf_global_k[g] = new_k[g];
            eng->buf_global_v[g] = new_v[g];
        }
        eng->kv_cap = new_cap;
        return true;
    }
}

static mgdf::Mat as_mat(const MuseGlimmerEngine* eng, const WeightRef& W) {
    return {eng->buf_core, W.q.offset, W.s.offset, W.is_q4, W.tiled};
}

static void encode_gemm_batched(
    MuseGlimmerEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const mgdf::Mat& W,
    id<MTLBuffer> bufX, size_t offX,
    id<MTLBuffer> bufY, size_t offY,
    id<MTLBuffer> bufYh,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t epilogue_mode // 0=plain FP32, 1=SwiGLU FP16, 2=softcap FP32
) {
    if (M <= kMaxFewRow) {
        mgdf::encode_fewrow(eng->fr, enc, W, bufX, offX, bufY, offY, bufYh, M, N, K, epilogue_mode);
        return;
    }
    id<MTLComputePipelineState> pso = nil;
    MTLSize grid;
    MTLSize tptg;
    if (M <= 48u) {
        pso  = W.is_q4 ? eng->pso_q4_gemm_32x64 : eng->pso_gemm_32x64;
        grid = MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1);
        tptg = MTLSizeMake(128, 1, 1);
    } else {
        pso  = W.is_q4 ? eng->pso_q4_gemm_64x64 : eng->pso_gemm_64x64;
        grid = MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1);
        tptg = MTLSizeMake(256, 1, 1);
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:W.buf offset:W.q atIndex:0];
    [enc setBuffer:W.buf offset:W.s atIndex:1];
    [enc setBuffer:bufX offset:offX atIndex:2];
    [enc setBuffer:bufY offset:offY atIndex:3];
    [enc setBuffer:bufYh offset:0 atIndex:4];
    [enc setBytes:&M length:4 atIndex:5];
    [enc setBytes:&N length:4 atIndex:6];
    [enc setBytes:&K length:4 atIndex:7];
    [enc setBytes:&epilogue_mode length:4 atIndex:8];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tptg];
}

// Copy the residual stream after layer l when the drafter reads it.
static void encode_tap_if_needed(MuseGlimmerEngine* eng, id<MTLComputeCommandEncoder> enc, uint32_t l, uint32_t M) {
    for (uint32_t t = 0; t < mgdf::kDfTaps; t++) {
        if (eng->df->tap_layers[t] == l) {
            mgdf::encode_tap(*eng->df, enc, eng->buf_X, M, t);
            barrier(enc);
        }
    }
}

// Encode one M=1 forward pass into an existing command encoder (used by BOTH sync and 2-deep pipelined decode!)
static void encode_m1_forward(
    MuseGlimmerEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> ctrl_buf,
    uint32_t pos,
    size_t logits_off,
    bool capture_taps = false
) {
    // 1. Embed + scaleless embed_norm + Layer 0 input_norm
    [enc setComputePipelineState:eng->pso_embed_m1];
    [enc setBuffer:eng->buf_core offset:eng->w_embed.offset atIndex:0];
    [enc setBuffer:eng->buf_core offset:eng->layers[0].input_norm.offset atIndex:1];
    [enc setBuffer:eng->buf_token_in offset:0 atIndex:2];
    [enc setBuffer:ctrl_buf offset:0 atIndex:3];
    [enc setBuffer:eng->buf_X offset:0 atIndex:4];
    [enc setBuffer:eng->buf_H_norm offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier(enc);

    // 2. 52 Dense Transformer Layers (ONLY 7-8 dispatches/layer -> <1% barrier overhead!)
    const size_t local_stride = (size_t)2u * kSWABufLen * 128u * sizeof(uint16_t);

    for (uint32_t l = 0; l < kNumLayers; l++) {
        const MgLayerRefs& L = eng->layers[l];
        uint32_t is_local = L.is_local ? 1u : 0u;
        uint32_t kv_cap   = L.is_local ? kSWABufLen : eng->kv_cap;
        id<MTLBuffer> k_buf = L.is_local ? eng->buf_local_k : eng->buf_global_k[L.global_idx];
        id<MTLBuffer> v_buf = L.is_local ? eng->buf_local_v : eng->buf_global_v[L.global_idx];
        size_t kv_off = L.is_local ? ((size_t)L.local_idx * local_stride) : 0u;

        // 2a. Fused QKVG [8704, 6656] (Q8: 4lpg_nr2; Q4: 4lpg_nr4 -> 355+ GB/s!)
        {
            uint32_t N = kQKVG, K = kHidden;
            if (L.qkvg.is_q4) {
                [enc setComputePipelineState:eng->pso_q4_gemv_4lpg_nr4];
                [enc setBuffer:eng->buf_core offset:L.qkvg.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:L.qkvg.s.offset atIndex:1];
                [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
                [enc setBuffer:eng->buf_qkvg offset:0 atIndex:3];
                [enc setBuffer:ctrl_buf offset:0 atIndex:4];
                [enc setBytes:&N length:4 atIndex:5];
                [enc setBytes:&K length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:eng->pso_gemv_4lpg_nr2];
                [enc setBuffer:eng->buf_core offset:L.qkvg.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:L.qkvg.s.offset atIndex:1];
                [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
                [enc setBuffer:eng->buf_qkvg offset:0 atIndex:3];
                [enc setBuffer:ctrl_buf offset:0 atIndex:4];
                [enc setBytes:&N length:4 atIndex:5];
                [enc setBytes:&K length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier(enc);
        }

        // 2b. QK-Norm + RoPE (local) / NoPE (global) + KV Store
        {
            [enc setComputePipelineState:eng->pso_qkv_prep];
            [enc setBuffer:eng->buf_qkvg offset:0 atIndex:0];
            [enc setBuffer:eng->buf_inv_freq offset:0 atIndex:1];
            [enc setBuffer:eng->buf_Q offset:0 atIndex:2];
            [enc setBuffer:k_buf offset:kv_off atIndex:3];
            [enc setBuffer:v_buf offset:kv_off atIndex:4];
            [enc setBuffer:ctrl_buf offset:0 atIndex:5];
            [enc setBytes:&pos length:4 atIndex:6];
            [enc setBytes:&kv_cap length:4 atIndex:7];
            [enc setBytes:&is_local length:4 atIndex:8];
            [enc setBuffer:eng->buf_row_map offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(34, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(enc);
        }

        // 2c. GQA-16 Decode Attention + Fused Sigmoid Gate
        //     Short context (kv_len <= 96): 32-TG direct kernel fills all 32 GPU cores (2.6x faster!).
        //     Long context  (kv_len >  96): GQA-16 Shared-KV Split-KV (16x less KV DRAM traffic!).
        {
            uint32_t kv_len = L.is_local ? std::min<uint32_t>(pos + 1u, 2048u) : (pos + 1u);
            if (kv_len <= 96u) {
                [enc setComputePipelineState:eng->pso_gqa_dec_short];
                [enc setBuffer:eng->buf_Q offset:0 atIndex:0];
                [enc setBuffer:k_buf offset:kv_off atIndex:1];
                [enc setBuffer:v_buf offset:kv_off atIndex:2];
                [enc setBuffer:eng->buf_qkvg offset:0 atIndex:3];
                [enc setBuffer:eng->buf_attn_out offset:0 atIndex:4];
                [enc setBuffer:ctrl_buf offset:0 atIndex:5];
                [enc setBytes:&pos length:4 atIndex:6];
                [enc setBytes:&kv_cap length:4 atIndex:7];
                [enc setBytes:&is_local length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(enc);
            } else {
                uint32_t layer_max_splits = L.is_local ? 32u : kMaxSplits;
                uint32_t num_splits = std::min<uint32_t>(layer_max_splits, (kv_len + 31u) / 32u);
                uint32_t max_sp = kMaxSplits;
                [enc setComputePipelineState:eng->pso_gqa_dec_splitkv];
                [enc setBuffer:eng->buf_Q offset:0 atIndex:0];
                [enc setBuffer:k_buf offset:kv_off atIndex:1];
                [enc setBuffer:v_buf offset:kv_off atIndex:2];
                [enc setBuffer:eng->buf_qkvg offset:0 atIndex:3];
                [enc setBuffer:eng->buf_attn_out offset:0 atIndex:4];
                [enc setBuffer:eng->buf_part_m offset:0 atIndex:5];
                [enc setBuffer:eng->buf_part_l offset:0 atIndex:6];
                [enc setBuffer:eng->buf_part_o offset:0 atIndex:7];
                [enc setBuffer:ctrl_buf offset:0 atIndex:8];
                [enc setBytes:&pos length:4 atIndex:9];
                [enc setBytes:&kv_cap length:4 atIndex:10];
                [enc setBytes:&is_local length:4 atIndex:11];
                [enc setBytes:&num_splits length:4 atIndex:12];
                [enc setBytes:&max_sp length:4 atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(num_splits, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);

                if (num_splits > 1u) {
                    [enc setComputePipelineState:eng->pso_gqa_dec_reduce];
                    [enc setBuffer:eng->buf_part_m offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_part_l offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_part_o offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_qkvg offset:0 atIndex:3];
                    [enc setBuffer:eng->buf_attn_out offset:0 atIndex:4];
                    [enc setBuffer:ctrl_buf offset:0 atIndex:5];
                    [enc setBytes:&num_splits length:4 atIndex:6];
                    [enc setBytes:&max_sp length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier(enc);
                }
            }
        }

        // 2d. Output Projection [6656, 4096] (Q8: 357 GB/s; Q4 sk2_4lpg: 305+ GB/s)
        {
            uint32_t N = kHidden, K = 4096u;
            [enc setComputePipelineState:(L.o_proj.is_q4 ? eng->pso_q4_gemv_sk2_4lpg : eng->pso_gemv_sk2_nr2)];
            [enc setBuffer:eng->buf_core offset:L.o_proj.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.o_proj.s.offset atIndex:1];
            [enc setBuffer:eng->buf_attn_out offset:0 atIndex:2];
            [enc setBuffer:eng->buf_proj_out offset:0 atIndex:3];
            [enc setBuffer:ctrl_buf offset:0 atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(enc);
        }

        // 2e. Fused post_attention_layernorm (eps=1e-8) + residual add + pre_feedforward_layernorm (eps=1e-5)
        {
            [enc setComputePipelineState:eng->pso_post_res_pre];
            [enc setBuffer:eng->buf_proj_out offset:0 atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.post_attn_norm.offset atIndex:1];
            [enc setBuffer:eng->buf_core offset:L.pre_ffn_norm.offset atIndex:2];
            [enc setBuffer:eng->buf_X offset:0 atIndex:3];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:4];
            [enc setBuffer:ctrl_buf offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            barrier(enc);
        }

        // 2f. Fused MLP Gate+Up + SwiGLU [39936, 6656] -> FP16 [19968] (Q8: 363 GB/s; Q4: 362 GB/s!)
        {
            uint32_t N_pairs = kInterm, K = kHidden;
            if (L.mlp_gu.is_q4) {
                [enc setComputePipelineState:eng->pso_q4_gemv_4lpg_swiglu];
                [enc setBuffer:eng->buf_core offset:L.mlp_gu.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:L.mlp_gu.s.offset atIndex:1];
                [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
                [enc setBuffer:eng->buf_mlp_act offset:0 atIndex:3];
                [enc setBuffer:ctrl_buf offset:0 atIndex:4];
                [enc setBytes:&N_pairs length:4 atIndex:5];
                [enc setBytes:&K length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N_pairs + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:eng->pso_gemv_sk2_swiglu];
                [enc setBuffer:eng->buf_core offset:L.mlp_gu.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:L.mlp_gu.s.offset atIndex:1];
                [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
                [enc setBuffer:eng->buf_mlp_act offset:0 atIndex:3];
                [enc setBuffer:ctrl_buf offset:0 atIndex:4];
                [enc setBytes:&N_pairs length:4 atIndex:5];
                [enc setBytes:&K length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N_pairs + 1u) / 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier(enc);
        }

        // 2g. MLP Down Projection [6656, 19968] (Q8: 355 GB/s; Q4: 345 GB/s!)
        {
            uint32_t N = kHidden, K = kInterm;
            [enc setComputePipelineState:(L.mlp_down.is_q4 ? eng->pso_q4_gemv_sk2_4lpg : eng->pso_gemv_sk2_nr2)];
            [enc setBuffer:eng->buf_core offset:L.mlp_down.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.mlp_down.s.offset atIndex:1];
            [enc setBuffer:eng->buf_mlp_act offset:0 atIndex:2];
            [enc setBuffer:eng->buf_proj_out offset:0 atIndex:3];
            [enc setBuffer:ctrl_buf offset:0 atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(enc);
        }

        // 2h. Fused post_feedforward_layernorm (eps=1e-8) + residual + NEXT input_norm (or final_norm!)
        {
            size_t next_norm_off = (l + 1u < kNumLayers)
                ? eng->layers[l + 1u].input_norm.offset
                : eng->w_final_norm.offset;
            [enc setComputePipelineState:eng->pso_post_res_pre];
            [enc setBuffer:eng->buf_proj_out offset:0 atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.post_ffn_norm.offset atIndex:1];
            [enc setBuffer:eng->buf_core offset:next_norm_off atIndex:2];
            [enc setBuffer:eng->buf_X offset:0 atIndex:3];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:4];
            [enc setBuffer:ctrl_buf offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            barrier(enc);
        }
        if (capture_taps) encode_tap_if_needed(eng, enc, l, 1u);
    }

    // 3. LM Head [202048, 6656] + FUSED output_multiplier & tanh softcap (Q8: 366 GB/s; Q4: 367 GB/s!)
    {
        uint32_t N = kVocabSize, K = kHidden;
        if (eng->w_lm_head.is_q4) {
            [enc setComputePipelineState:eng->pso_q4_gemv_4lpg_lmhead];
            [enc setBuffer:eng->buf_core offset:eng->w_lm_head.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:eng->w_lm_head.s.offset atIndex:1];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
            [enc setBuffer:eng->buf_logits offset:logits_off atIndex:3];
            [enc setBuffer:ctrl_buf offset:0 atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:eng->pso_gemv_sk2_lm_head];
            [enc setBuffer:eng->buf_core offset:eng->w_lm_head.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:eng->w_lm_head.s.offset atIndex:1];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
            [enc setBuffer:eng->buf_logits offset:logits_off atIndex:3];
            [enc setBuffer:ctrl_buf offset:0 atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
}

// Project the M tapped rows for the drafter's context ring.
static void encode_drafter_projection(MuseGlimmerEngine* eng, id<MTLComputeCommandEncoder> enc, uint32_t M) {
    mgdf::encode_context(*eng->df, enc, M,
        [&](const mgdf::Mat& W, id<MTLBuffer> X, id<MTLBuffer> Y, uint32_t m, uint32_t N, uint32_t K) {
            encode_gemm_batched(eng, enc, W, X, 0, Y, 0, eng->buf_mlp_act, m, N, K, 0u);
        });
}

// Encode a 2-deep pipelined M=1 decode command buffer (forward + on-GPU exact sampling!)
static id<MTLCommandBuffer> encode_decode_m1_pipelined_cb(
    MuseGlimmerEngine* eng,
    uint32_t pos, uint32_t slot, uint32_t lslot, uint32_t is_last,
    float temperature, float top_p, int top_k, float rand_u01, bool feed_drafter
) {
    id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    size_t logits_off = (size_t)lslot * kVocabSize * sizeof(float);
    encode_m1_forward(eng, enc, eng->buf_decode_ctrl, pos, logits_off, feed_drafter);
    barrier(enc);
    if (feed_drafter) {
        // A step skipped after a stop writes one ring row past the end, which the next real step overwrites.
        encode_drafter_projection(eng, enc, 1u);
        barrier(enc);
        mgdf::encode_context_store(*eng->df, enc, eng->buf_inv_freq, 1u, pos, /*use_path=*/false);
        barrier(enc);
    }

    uint32_t vocab_n = kVocabSize;
    if (temperature <= 1e-6f) {
        [enc setComputePipelineState:eng->pso_argmax_p1];
        [enc setBuffer:eng->buf_logits offset:logits_off atIndex:0];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:1];
        [enc setBuffer:eng->buf_samp_part_i offset:0 atIndex:2];
        [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:3];
        [enc setBytes:&vocab_n length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_argmax_p2];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:0];
        [enc setBuffer:eng->buf_samp_part_i offset:0 atIndex:1];
        [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:2];
        [enc setBuffer:eng->buf_token_in offset:0 atIndex:3];
        [enc setBuffer:eng->buf_step_res offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cancel_flag offset:0 atIndex:5];
        [enc setBytes:&slot length:4 atIndex:6];
        [enc setBytes:&is_last length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:eng->pso_samp_max_p1];
        [enc setBuffer:eng->buf_logits offset:logits_off atIndex:0];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:1];
        [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:2];
        [enc setBytes:&vocab_n length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_samp_max_p2];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:0];
        [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_samp_filt_p1];
        [enc setBuffer:eng->buf_logits offset:logits_off atIndex:0];
        [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:1];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:2];
        [enc setBuffer:eng->buf_samp_part_h offset:0 atIndex:3];
        [enc setBuffer:eng->buf_samp_cand_p offset:0 atIndex:4];
        [enc setBuffer:eng->buf_samp_cand_i offset:0 atIndex:5];
        [enc setBytes:&vocab_n length:4 atIndex:6];
        [enc setBytes:&temperature length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_samp_fin];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:0];
        [enc setBuffer:eng->buf_samp_part_h offset:0 atIndex:1];
        [enc setBuffer:eng->buf_samp_cand_p offset:0 atIndex:2];
        [enc setBuffer:eng->buf_samp_cand_i offset:0 atIndex:3];
        [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:4];
        [enc setBuffer:eng->buf_token_in offset:0 atIndex:5];
        [enc setBuffer:eng->buf_step_res offset:0 atIndex:6];
        [enc setBuffer:eng->buf_cancel_flag offset:0 atIndex:7];
        [enc setBytes:&top_p length:4 atIndex:8];
        [enc setBytes:&top_k length:4 atIndex:9];
        [enc setBytes:&rand_u01 length:4 atIndex:10];
        [enc setBytes:&slot length:4 atIndex:11];
        [enc setBytes:&is_last length:4 atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    return cb;
}

// Bind layer l's K and V caches at idx, idx + 1. Returns the capacity in positions.
static uint32_t bind_layer_kv(MuseGlimmerEngine* eng, id<MTLComputeCommandEncoder> enc, const MgLayerRefs& L, NSUInteger idx) {
    size_t off = L.is_local ? (size_t)L.local_idx * 2u * kSWABufLen * 128u * sizeof(uint16_t) : 0u;
    [enc setBuffer:(L.is_local ? eng->buf_local_k : eng->buf_global_k[L.global_idx]) offset:off atIndex:idx];
    [enc setBuffer:(L.is_local ? eng->buf_local_v : eng->buf_global_v[L.global_idx]) offset:off atIndex:idx + 1u];
    return L.is_local ? kSWABufLen : eng->kv_cap;
}

// Depth (idx) and ancestor masks (idx + 1, few-row passes) of the rows: a draft tree, or plain sequence order when tree is nil.
static void bind_row_map(MuseGlimmerEngine* eng, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> tree, NSUInteger idx, bool with_anc) {
    [enc setBuffer:(tree ? tree : eng->buf_row_map) offset:(tree ? offsetof(mgdf::DfTree, depth) : 0u) atIndex:idx];
    if (with_anc) [enc setBuffer:(tree ? tree : eng->buf_row_map) offset:(tree ? offsetof(mgdf::DfTree, anc) : kMaxBatchPrefill * 4u) atIndex:idx + 1u];
}

// QK-norm + RoPE + KV store for M rows of buf_qkvg
static void encode_qkv_prep(MuseGlimmerEngine* eng, id<MTLComputeCommandEncoder> enc, uint32_t l, uint32_t M, const mgdf::PassPos& pos_start, id<MTLBuffer> tree = nil) {
    const MgLayerRefs& L = eng->layers[l];
    uint32_t is_local = L.is_local ? 1u : 0u;
    [enc setComputePipelineState:eng->pso_qkv_prep];
    [enc setBuffer:eng->buf_qkvg offset:0 atIndex:0];
    [enc setBuffer:eng->buf_inv_freq offset:0 atIndex:1];
    [enc setBuffer:eng->buf_Q offset:0 atIndex:2];
    uint32_t kv_cap = bind_layer_kv(eng, enc, L, 3);
    [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:5];
    pos_start.bind(enc, 6);
    [enc setBytes:&kv_cap length:4 atIndex:7];
    [enc setBytes:&is_local length:4 atIndex:8];
    bind_row_map(eng, enc, tree, 9, false);
    [enc dispatchThreadgroups:MTLSizeMake(34, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Causal / sliding-window GQA attention + sigmoid gate for M rows. few_row: MMA kernel, 8 Q heads per threadgroup.
static void encode_batched_attn(MuseGlimmerEngine* eng, id<MTLComputeCommandEncoder> enc, uint32_t l, uint32_t M, const mgdf::PassPos& pos_start, bool few_row, id<MTLBuffer> tree = nil) {
    const MgLayerRefs& L = eng->layers[l];
    uint32_t is_local = L.is_local ? 1u : 0u;
    [enc setComputePipelineState:(few_row ? eng->pso_gqa_fewrow : eng->pso_gqa_prefill)];
    [enc setBuffer:eng->buf_Q offset:0 atIndex:0];
    uint32_t kv_cap = bind_layer_kv(eng, enc, L, 1);
    [enc setBuffer:eng->buf_qkvg offset:0 atIndex:3];
    [enc setBuffer:eng->buf_attn_out offset:0 atIndex:4];
    pos_start.bind(enc, 5);
    [enc setBytes:&kv_cap length:4 atIndex:6];
    [enc setBytes:&is_local length:4 atIndex:7];
    if (few_row) bind_row_map(eng, enc, tree, 8, true);
    if (few_row) [enc dispatchThreadgroups:MTLSizeMake(M, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    else         [enc dispatchThreadgroups:MTLSizeMake(M, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Encode the forward pass of the M tokens in buf_token_in at positions pos_start.. (KV capacity already ensured).
// With a tree, its first M rows are evaluated instead: row m still uses cache cell pos_start + m.
// all_logits (M <= 16): logits of ALL rows into buf_logits[0..M-1], plus per-tile maxima for mg_topk_rows.
// Otherwise logits ONLY for the last row, into buf_logits[0].
static void encode_forward(
    MuseGlimmerEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    uint32_t M,
    const mgdf::PassPos& pos_start,
    bool compute_logits,
    bool all_logits,
    bool has_vis,
    bool capture_taps,
    id<MTLBuffer> tree = nil
) {
    if (M == 1u && !has_vis && !all_logits) {
        encode_m1_forward(eng, enc, eng->buf_zero_ctrl, pos_start.value, 0, capture_taps);
    } else {
        uint32_t hv = has_vis ? 1u : 0u;
        [enc setComputePipelineState:eng->pso_embed_batched_mm];
        [enc setBuffer:eng->buf_core offset:eng->w_embed.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:eng->layers[0].input_norm.offset atIndex:1];
        [enc setBuffer:(tree ? tree : eng->buf_token_in) offset:0 atIndex:2]; // DfTree starts with its tokens
        [enc setBuffer:eng->buf_vis_embeds offset:0 atIndex:3];
        [enc setBuffer:eng->buf_vis_mask offset:0 atIndex:4];
        [enc setBuffer:eng->buf_X offset:0 atIndex:5];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:6];
        [enc setBytes:&hv length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        for (uint32_t l = 0; l < kNumLayers; l++) {
            const MgLayerRefs& L = eng->layers[l];

            // QKVG [M, 6656] @ [8704, 6656]^T -> buf_qkvg [M, 8704]
            encode_gemm_batched(eng, enc, as_mat(eng, L.qkvg), eng->buf_H_norm, 0, eng->buf_qkvg, 0, eng->buf_mlp_act, M, kQKVG, kHidden, 0u);
            barrier(enc);

            encode_qkv_prep(eng, enc, l, M, pos_start, tree);
            barrier(enc);
            encode_batched_attn(eng, enc, l, M, pos_start, M <= kMaxFewRow, tree);
            barrier(enc);

            // O proj [M, 4096] @ [6656, 4096]^T -> buf_proj_out [M, 6656]
            encode_gemm_batched(eng, enc, as_mat(eng, L.o_proj), eng->buf_attn_out, 0, eng->buf_proj_out, 0, eng->buf_mlp_act, M, kHidden, 4096u, 0u);
            barrier(enc);

            // Fused post_attn_norm + residual + pre_ffn_norm
            [enc setComputePipelineState:eng->pso_post_res_pre];
            [enc setBuffer:eng->buf_proj_out offset:0 atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.post_attn_norm.offset atIndex:1];
            [enc setBuffer:eng->buf_core offset:L.pre_ffn_norm.offset atIndex:2];
            [enc setBuffer:eng->buf_X offset:0 atIndex:3];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:4];
            [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            barrier(enc);

            // Fused MLP Gate+Up + SwiGLU [M, 6656] @ [39936, 6656]^T -> FP16 buf_mlp_act [M, 19968]
            encode_gemm_batched(eng, enc, as_mat(eng, L.mlp_gu), eng->buf_H_norm, 0, eng->buf_proj_out, 0, eng->buf_mlp_act, M, kInterm * 2u, kHidden, 1u);
            barrier(enc);

            // MLP Down [M, 19968] @ [6656, 19968]^T -> buf_proj_out [M, 6656]
            encode_gemm_batched(eng, enc, as_mat(eng, L.mlp_down), eng->buf_mlp_act, 0, eng->buf_proj_out, 0, eng->buf_mlp_act, M, kHidden, kInterm, 0u);
            barrier(enc);

            // Fused post_ffn_norm + residual + next input_norm (or final_norm!)
            size_t next_norm_off = (l + 1u < kNumLayers)
                ? eng->layers[l + 1u].input_norm.offset
                : eng->w_final_norm.offset;
            [enc setComputePipelineState:eng->pso_post_res_pre];
            [enc setBuffer:eng->buf_proj_out offset:0 atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.post_ffn_norm.offset atIndex:1];
            [enc setBuffer:eng->buf_core offset:next_norm_off atIndex:2];
            [enc setBuffer:eng->buf_X offset:0 atIndex:3];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:4];
            [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            barrier(enc);
            if (capture_taps) encode_tap_if_needed(eng, enc, l, M);
        }

        if (compute_logits) {
            if (all_logits && M <= kMaxFewRow) {
                encode_gemm_batched(eng, enc, as_mat(eng, eng->w_lm_head), eng->buf_H_norm, 0, eng->buf_logits, 0, eng->buf_mlp_act, M, kVocabSize, kHidden, 2u);
            } else {
                // Compute logits ONLY for last token (M-1) using fast GEMV!
                size_t last_off = (size_t)(M - 1u) * kHidden * sizeof(uint16_t);
                uint32_t N = kVocabSize, K = kHidden;
                if (eng->w_lm_head.is_q4) {
                    [enc setComputePipelineState:eng->pso_q4_gemv_4lpg_lmhead];
                    [enc setBuffer:eng->buf_core offset:eng->w_lm_head.q.offset atIndex:0];
                    [enc setBuffer:eng->buf_core offset:eng->w_lm_head.s.offset atIndex:1];
                    [enc setBuffer:eng->buf_H_norm offset:last_off atIndex:2];
                    [enc setBuffer:eng->buf_logits offset:0 atIndex:3];
                    [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:4];
                    [enc setBytes:&N length:4 atIndex:5];
                    [enc setBytes:&K length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:eng->pso_gemv_sk2_lm_head];
                    [enc setBuffer:eng->buf_core offset:eng->w_lm_head.q.offset atIndex:0];
                    [enc setBuffer:eng->buf_core offset:eng->w_lm_head.s.offset atIndex:1];
                    [enc setBuffer:eng->buf_H_norm offset:last_off atIndex:2];
                    [enc setBuffer:eng->buf_logits offset:0 atIndex:3];
                    [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:4];
                    [enc setBytes:&N length:4 atIndex:5];
                    [enc setBytes:&K length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        }
    }
}

// Forward chunk of M tokens (M = 1..512), synchronous. Logits as in encode_forward.
static void forward_chunk(
    MuseGlimmerEngine* eng,
    const int* tokens,
    uint32_t M,
    uint32_t pos_start,
    bool compute_logits,
    bool all_logits,
    const float* vis_embeds = nullptr,
    const uint8_t* vis_mask = nullptr,
    bool drafter_context = false
) {
    if (M == 0) return;
    if (!mg_ensure_kv_capacity(eng, pos_start + M)) return;
    memcpy(eng->buf_token_in.contents, tokens, (size_t)M * sizeof(int));
    bool has_vis = (vis_embeds != nullptr && vis_mask != nullptr);
    if (has_vis) {
        memcpy(eng->buf_vis_embeds.contents, vis_embeds, (size_t)M * kHidden * sizeof(float));
        memcpy(eng->buf_vis_mask.contents, vis_mask, (size_t)M);
    }
    drafter_context = drafter_context && eng->df != nullptr;

    id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_forward(eng, enc, M, pos_start, compute_logits, all_logits, has_vis, drafter_context);
    if (drafter_context) {
        barrier(enc);
        encode_drafter_projection(eng, enc, M);
        barrier(enc);
        mgdf::Drafter& D = *eng->df;
        mgdf::encode_context_store(D, enc, eng->buf_inv_freq, M, pos_start, /*use_path=*/false);
        if (pos_start < D.ctx_lo || pos_start > D.ctx_hi) D.ctx_lo = pos_start;
        D.ctx_hi = pos_start + M;
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    eng->last_gpu_sec = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) : 0.0;
}

// ---------------------------------------------------------------------------------------------
// DFlash-2 speculative rounds
// ---------------------------------------------------------------------------------------------

struct SpecSampling {
    float temperature, top_p;
    int   top_k;
    bool  greedy() const { return temperature <= 1e-6f; }
    // Rejection sampling runs on the GPU when the filtered distribution fits the 64 extracted candidates.
    bool  on_gpu() const { return greedy() || (top_k >= 1 && top_k <= (int)mgdf::kDfTopTarget); }
};

struct SpecPlan {
    uint32_t block;        // drafted positions + 1
    uint32_t rows;         // rows per verification pass, anchor included
    uint32_t max_children; // 1 = plain chain
};

// Draft into tree buffer out_tree, the one that is not being verified. The caller flips D.tree_cur afterwards.
static void encode_draft_step(MuseGlimmerEngine* eng, id<MTLComputeCommandEncoder> enc, uint32_t out_tree, const SpecPlan& P, const SpecSampling& S) {
    mgdf::encode_draft(*eng->df, eng->fr, enc, eng->pso_topk_rows, eng->buf_core, eng->w_embed.offset, as_mat(eng, eng->w_lm_head),
                       eng->buf_inv_freq, P.block, P.rows, P.max_children, S.greedy() ? 0.0f : S.temperature, out_tree);
}

// Everything that follows the accept decision in buf_round: pack the accepted K/V rows, extend the drafter context
// (projection already in buf_ctx_f), draft the next tree.
static void encode_after_accept(MuseGlimmerEngine* eng, id<MTLComputeCommandEncoder> enc, uint32_t M, const mgdf::PassPos& base_pos, uint32_t out_tree, const SpecPlan& P, const SpecSampling& S) {
    if (P.max_children > 1u) {
        auto compact = [&](id<MTLBuffer> k, id<MTLBuffer> v, uint32_t cap, uint32_t is_local, uint32_t layers) {
            [enc setComputePipelineState:eng->pso_df_compact];
            [enc setBuffer:k offset:0 atIndex:0];
            [enc setBuffer:v offset:0 atIndex:1];
            [enc setBuffer:eng->df->buf_round offset:0 atIndex:2];
            [enc setBytes:&cap length:4 atIndex:3];
            [enc setBytes:&is_local length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(64, layers, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        };
        compact(eng->buf_local_k, eng->buf_local_v, kSWABufLen, 1u, kNumLocalLayers);
        for (uint32_t g = 0; g < kNumGlobalLayers; g++) compact(eng->buf_global_k[g], eng->buf_global_v[g], eng->kv_cap, 0u, 1u);
    }
    mgdf::encode_context_store(*eng->df, enc, eng->buf_inv_freq, M, base_pos, /*use_path=*/true);
    barrier(enc);
    encode_draft_step(eng, enc, out_tree, P, S);
}

// Verify the first M rows of the current tree, accept on the GPU, extend the drafter context and draft the next tree, all
// in one command buffer. With gpu_accept == false it stops after the logits and the context projection.
// The round's position is read from buf_spec_args, so a round can be encoded while the previous one is still running:
// encode_spec_round records everything, commit_spec_round fills in the position.
struct SpecRound {
    id<MTLCommandBuffer> cb = nil;
    uint32_t M = 0, tree = 0, kv_cap = 0;
};

static SpecRound encode_spec_round(MuseGlimmerEngine* eng, uint32_t M, uint32_t tree_idx, const SpecPlan& P, const SpecSampling& S, bool gpu_accept) {
    mgdf::Drafter& D = *eng->df;
    id<MTLBuffer> tree = D.buf_tree[tree_idx];
    const mgdf::PassPos base_pos(eng->buf_spec_args, (size_t)tree_idx * kSpecArgStride + offsetof(mgdf::DfAcceptParams, base_pos));
    id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_forward(eng, enc, M, base_pos, true, true, false, true, tree);
    barrier(enc);
    if (gpu_accept) {
        uint32_t k = S.greedy() ? 1u : (uint32_t)S.top_k, stride = mgdf::kDfTopTarget;
        [enc setComputePipelineState:eng->pso_topk_rows];
        [enc setBuffer:eng->buf_logits offset:0 atIndex:0];
        [enc setBuffer:eng->fr.buf_tile_max offset:0 atIndex:1];
        [enc setBuffer:eng->buf_vtop_id offset:0 atIndex:2];
        [enc setBuffer:eng->buf_vtop_val offset:0 atIndex:3];
        [enc setBuffer:eng->buf_vtop_n offset:0 atIndex:4];
        [enc setBytes:&k length:4 atIndex:5];
        [enc setBytes:&stride length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_accept_rows];
        [enc setBuffer:eng->buf_vtop_id offset:0 atIndex:0];
        [enc setBuffer:eng->buf_vtop_val offset:0 atIndex:1];
        [enc setBuffer:eng->buf_vtop_n offset:0 atIndex:2];
        [enc setBuffer:tree offset:0 atIndex:3];
        [enc setBuffer:eng->buf_acc_rnd offset:0 atIndex:4];
        [enc setBuffer:eng->buf_row_out offset:0 atIndex:5];
        [enc setBuffer:eng->buf_spec_args offset:(size_t)tree_idx * kSpecArgStride atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_df_commit];
        [enc setBuffer:eng->buf_row_out offset:0 atIndex:0];
        [enc setBuffer:D.buf_round offset:0 atIndex:1];
        [enc setBuffer:eng->buf_spec_args offset:(size_t)tree_idx * kSpecArgStride atIndex:2];
        [enc setBuffer:tree offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        barrier(enc);
    }
    encode_drafter_projection(eng, enc, M);
    if (gpu_accept) {
        barrier(enc);
        encode_after_accept(eng, enc, M, base_pos, tree_idx ^ 1u, P, S);
    }
    [enc endEncoding];
    return {cb, M, tree_idx, eng->kv_cap};
}

static void commit_spec_round(MuseGlimmerEngine* eng, const SpecRound& R, uint32_t base_pos, const SpecSampling& S) {
    mgdf::DfAcceptParams ap{R.M, base_pos, S.greedy() ? 0.0f : S.temperature, S.top_p, S.greedy() ? 1u : (uint32_t)S.top_k, {0, 0, 0}};
    memcpy((uint8_t*)eng->buf_spec_args.contents + (size_t)R.tree * kSpecArgStride, &ap, sizeof(ap));
    [R.cb commit];
}

static id<MTLCommandBuffer> submit_after_accept(MuseGlimmerEngine* eng, uint32_t M, uint32_t base_pos, const SpecPlan& P, const SpecSampling& S) {
    id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_after_accept(eng, enc, M, base_pos, eng->df->tree_cur ^ 1u, P, S);
    [enc endEncoding];
    [cb commit];
    return cb;
}

// Copy ring positions [lo, hi) of all drafter layers and heads to (save) or from (restore) packed host arrays.
static void copy_drafter_ring(const mgdf::Drafter& D, uint32_t lo, uint32_t hi, std::vector<uint8_t>& k, std::vector<uint8_t>& v, bool save) {
    const size_t row = 128u * sizeof(uint16_t), heads = mgdf::kDfLayers * 8u, n = hi - lo;
    if (save) { k.resize(heads * n * row); v.resize(heads * n * row); }
    for (size_t h = 0; h < heads; h++) {
        for (size_t i = 0; i < n; i++) {
            size_t ring = (h * mgdf::kDfRing + ((lo + i) & (mgdf::kDfRing - 1u))) * row, flat = (h * n + i) * row;
            uint8_t* rk = (uint8_t*)D.buf_ctx_k.contents + ring;
            uint8_t* rv = (uint8_t*)D.buf_ctx_v.contents + ring;
            if (save) { memcpy(k.data() + flat, rk, row); memcpy(v.data() + flat, rv, row); }
            else      { memcpy(rk, k.data() + flat, row); memcpy(rv, v.data() + flat, row); }
        }
    }
}

static id<MTLCommandBuffer> submit_draft_only(MuseGlimmerEngine* eng, const SpecPlan& P, const SpecSampling& S) {
    id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_draft_step(eng, enc, eng->df->tree_cur ^ 1u, P, S);
    [enc endEncoding];
    [cb commit];
    return cb;
}

// CPU twin of mg_df_accept_rows + mg_df_commit from the full logits of a verification pass (any top_k / top_p). Used when
// the GPU path does not apply. Fills *round.
static void cpu_accept(MuseGlimmerEngine* eng, uint32_t M, uint32_t base_pos, const SpecSampling& S, std::mt19937_64& rng, mgdf::DfRound* round) {
    const mgdf::DfTree& T = eng->df->tree();
    const float* lg = (const float*)eng->buf_logits.contents;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<SparseProb> p;
    uint32_t u = 0, a = 0;
    int next = 0;
    round->path[0] = 0; round->tok[0] = T.tok[0];
    for (;;) {
        next = sample_from_logits(lg + (size_t)u * kVocabSize, S.temperature, S.top_p, S.top_k, rng, &p);
        const uint32_t fc = T.first[u];
        if (fc == 0u || fc >= M) break;
        const int dt = T.tok[fc];
        uint32_t v = 0;
        if (S.greedy()) {
            if (next == dt) v = fc;
        } else {
            auto q_of = [&](int id) {
                for (uint32_t c = 0; c < mgdf::kDfTopDraft; c++) if (T.q_id[u][c] == id) return (double)T.q_p[u][c];
                return 0.0;
            };
            double p_dt = 0.0, rs = 0.0;
            for (const auto& e : p) { if (e.id == dt) p_dt = e.p; rs += std::max(0.0, (double)e.p - q_of(e.id)); }
            if (u01(rng) * q_of(dt) < p_dt) {
                v = fc;
            } else if (rs > 1e-9) {
                double t = u01(rng) * rs, acc = 0.0;
                for (const auto& e : p) {
                    double w = std::max(0.0, (double)e.p - q_of(e.id));
                    if (w <= 0.0) continue;
                    next = e.id;
                    acc += w;
                    if (t < acc) break;
                }
            }
        }
        if (v == 0u) for (uint32_t c = fc + 1u; c < M && v == 0u; c++) if (T.parent[c] == u && T.tok[c] == next) v = c;
        if (v == 0u) break;
        a++;
        round->path[a] = (int)v; round->tok[a] = T.tok[v];
        u = v;
    }
    round->n_acc = a; round->fallback = 0u; round->anchor = next; round->pos = base_pos + a + 1u;
}

static id<MTLComputePipelineState> make_pso(
    id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLBinaryArchive> binArchive, NSString* name
) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[MuseGlimmer] Missing Metal kernel: %s\n", name.UTF8String);
        return nil;
    }
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    if (binArchive) desc.binaryArchives = @[binArchive];
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!pso) {
        fprintf(stderr, "[MuseGlimmer] PSO failed %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
        return nil;
    }
    if (binArchive) [binArchive addComputePipelineFunctionsWithDescriptor:desc error:nil];
    return pso;
}

} // namespace

extern "C" {

MuseGlimmerEngine* muse_glimmer_create_ex(
    const char* model_dir,
    const char* shader_path,
    int max_seq_len,
    const char* cache_dir,
    int warm_weights,
    LomProgressCallback progress_cb,
    void* progress_ctx
) {
    @autoreleasepool {
        auto report = [&](float p, const char* stage) {
            if (progress_cb) progress_cb(p, stage, progress_ctx);
        };
        if (!model_dir || !model_dir[0]) return nullptr;
        report(0.05f, "Reading Muse-Glimmer-1.5-30B manifest.json...");

        NSString* dirStr = [NSString stringWithUTF8String:model_dir];
        NSString* mpath  = [dirStr stringByAppendingPathComponent:@"manifest.json"];
        NSData* mdata = [NSData dataWithContentsOfFile:mpath];
        if (!mdata) {
            fprintf(stderr, "[MuseGlimmer] Failed to read %s\n", mpath.UTF8String);
            return nullptr;
        }
        NSDictionary* manifest = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:nil];
        if (![manifest isKindOfClass:[NSDictionary class]]) return nullptr;

        NSString* coreFile = manifest[@"core_file"] ?: @"muse_glimmer_core.bin";
        NSString* corePath = [dirStr stringByAppendingPathComponent:coreFile];
        NSDictionary* coreMap = manifest[@"core"];
        if (![coreMap isKindOfClass:[NSDictionary class]]) return nullptr;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;

        auto* eng = new MuseGlimmerEngine();
        eng->dev       = dev;
        eng->queue     = [dev newCommandQueue];
        eng->model_dir = model_dir;

        if (NSString* mn = manifest[@"model_name"]) {
            if ([mn isKindOfClass:[NSString class]] && mn.length > 0) {
                eng->model_display_name = mn.UTF8String;
            }
        }
        if (NSString* qs = manifest[@"quant_scheme"]) {
            if ([qs isKindOfClass:[NSString class]] && qs.length > 0) {
                if ([qs localizedCaseInsensitiveContainsString:@"q4"] && [qs localizedCaseInsensitiveContainsString:@"q8"]) {
                    eng->quant_desc = "Q4/Q8 Mixed";
                } else if ([qs localizedCaseInsensitiveContainsString:@"q4"]) {
                    eng->quant_desc = "Q4_g64 Ultra-Fast";
                } else {
                    eng->quant_desc = "Q8_g64 Lossless";
                }
            }
        }
        if (NSNumber* ab = manifest[@"active_bytes_per_tok"]) {
            if (ab.doubleValue > 1e9) eng->active_bytes_per_tok_gb = ab.doubleValue / 1e9;
        }
        NSDictionary* cfg = manifest[@"config"];
        uint32_t model_max_pos = kMuseGlimmerMaxContext;
        if ([cfg isKindOfClass:[NSDictionary class]]) {
            if (NSNumber* rt = cfg[@"rope_theta"]) eng->rope_theta = rt.floatValue;
            if (NSNumber* mp = cfg[@"max_position_embeddings"]) {
                if (mp.unsignedIntValue >= 2048u) model_max_pos = mp.unsignedIntValue;
            }
        }
        eng->model_max_pos = model_max_pos;
        int req_seq = (max_seq_len > 0) ? max_seq_len : (int)model_max_pos;
        req_seq = std::clamp(req_seq, 2048, (int)model_max_pos);
        eng->max_seq = (uint32_t)((req_seq + 63) & ~63);
        if (eng->max_seq > model_max_pos) eng->max_seq = model_max_pos;
        eng->kv_cap  = std::min<uint32_t>(eng->max_seq, kInitialGlobalKvCap);

        // 1. Zero-copy mmap of muse_glimmer_core.bin (17.6 GB Q4 or 30.0 GB Q8)
        {
            std::string stage = "Zero-copy mapping " + eng->quant_desc + " weights...";
            report(0.15f, stage.c_str());
        }
        eng->core_fd = open(corePath.UTF8String, O_RDONLY);
        if (eng->core_fd < 0) {
            fprintf(stderr, "[MuseGlimmer] Failed to open %s\n", corePath.UTF8String);
            muse_glimmer_destroy(eng); return nullptr;
        }
        struct stat st;
        if (fstat(eng->core_fd, &st) != 0 || st.st_size == 0) {
            muse_glimmer_destroy(eng); return nullptr;
        }
        eng->core_size = (size_t)st.st_size;
        eng->core_mmap = mmap(nullptr, eng->core_size, PROT_READ, MAP_PRIVATE, eng->core_fd, 0);
        if (eng->core_mmap == MAP_FAILED) {
            eng->core_mmap = nullptr;
            muse_glimmer_destroy(eng); return nullptr;
        }
        if (warm_weights) madvise(eng->core_mmap, eng->core_size, MADV_WILLNEED);

        eng->buf_core = [dev newBufferWithBytesNoCopy:eng->core_mmap
                                               length:eng->core_size
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
        if (!eng->buf_core) {
            fprintf(stderr, "[MuseGlimmer] newBufferWithBytesNoCopy failed (size=%.2f GB, maxBuf=%.2f GB)\n",
                    eng->core_size / 1e9, dev.maxBufferLength / 1e9);
            muse_glimmer_destroy(eng); return nullptr;
        }

        // 2. Parse tensor offsets & per-tensor quant dtypes (Q8_sym_g64_amax or Q4_g64_span) from manifest.json
        auto get_ref = [&](const std::string& key, TensorRef& out, std::string* out_dtype = nullptr) -> bool {
            NSDictionary* e = coreMap[[NSString stringWithUTF8String:key.c_str()]];
            if (![e isKindOfClass:[NSDictionary class]]) {
                fprintf(stderr, "[MuseGlimmer] Missing tensor in manifest: %s\n", key.c_str());
                return false;
            }
            out.offset = (size_t)[e[@"offset"] unsignedLongLongValue];
            out.nbytes = (size_t)[e[@"nbytes"] unsignedLongLongValue];
            if (out.offset > eng->core_size || out.nbytes > eng->core_size - out.offset) {
                fprintf(stderr, "[MuseGlimmer] %s lies outside the weight file (incomplete file?)\n", key.c_str());
                return false;
            }
            if (out_dtype) {
                NSString* dt = e[@"dtype"];
                *out_dtype = [dt isKindOfClass:[NSString class]] ? dt.UTF8String : "";
            }
            return true;
        };
        auto get_weight = [&](const std::string& key, WeightRef& out) -> bool {
            std::string qdt;
            if (!get_ref(key + ".q", out.q, &qdt)) return false;
            out.is_q4 = (qdt == "q4_u4" || qdt == "q4_g64");
            if (out.is_q4) {
                if (coreMap[[NSString stringWithUTF8String:(key + ".sb").c_str()]]) {
                    return get_ref(key + ".sb", out.s);
                }
                return get_ref(key + ".s", out.s);
            }
            return get_ref(key + ".s", out.s);
        };

        bool ok = true;
        ok &= get_ref("embed_tokens", eng->w_embed);
        ok &= get_ref("final_norm",   eng->w_final_norm);
        ok &= get_weight("lm_head",   eng->w_lm_head);

        NSArray* ltypes = [cfg isKindOfClass:[NSDictionary class]] ? cfg[@"layer_types"] : nil;
        int loc_i = 0, glob_i = 0;
        for (uint32_t l = 0; l < kNumLayers; l++) {
            std::string dp = "L" + std::to_string(l);
            MgLayerRefs& L = eng->layers[l];
            bool is_full = ((l % 4u) == 3u);
            if ([ltypes isKindOfClass:[NSArray class]] && l < ltypes.count) {
                is_full = [[ltypes[l] description] isEqualToString:@"full_attention"];
            }
            L.is_local = !is_full;
            if (L.is_local) L.local_idx  = loc_i++;
            else            L.global_idx = glob_i++;

            ok &= get_ref(dp + ".input_norm",     L.input_norm);
            ok &= get_ref(dp + ".post_attn_norm", L.post_attn_norm);
            ok &= get_ref(dp + ".pre_ffn_norm",   L.pre_ffn_norm);
            ok &= get_ref(dp + ".post_ffn_norm",  L.post_ffn_norm);
            ok &= get_weight(dp + ".qkvg",        L.qkvg);
            ok &= get_weight(dp + ".o_proj",      L.o_proj);
            ok &= get_weight(dp + ".mlp_gu",      L.mlp_gu);
            ok &= get_weight(dp + ".mlp_down",    L.mlp_down);
        }
        if (!ok || loc_i != (int)kNumLocalLayers || glob_i != (int)kNumGlobalLayers) {
            fprintf(stderr, "[MuseGlimmer] Manifest parse failed (loc=%d, glob=%d)\n", loc_i, glob_i);
            muse_glimmer_destroy(eng); return nullptr;
        }

        // 3. Compile Metal shaders (with binary archive caching!)
        report(0.40f, "Compiling Muse-Glimmer Metal Q4/Q8 kernels...");
        NSString* sp = (shader_path && shader_path[0])
            ? [NSString stringWithUTF8String:shader_path]
            : @"engine/muse_glimmer/muse_glimmer_kernels.metal";
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:sp encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "[MuseGlimmer] Failed to load shader %s: %s\n",
                    sp.UTF8String, err.localizedDescription.UTF8String);
            muse_glimmer_destroy(eng); return nullptr;
        }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }
        eng->lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!eng->lib) {
            fprintf(stderr, "[MuseGlimmer] Metal compile error: %s\n", err.localizedDescription.UTF8String);
            muse_glimmer_destroy(eng); return nullptr;
        }

        id<MTLBinaryArchive> binArchive = nil;
        NSURL* archiveURL = nil;
        if (cache_dir && cache_dir[0]) {
            NSString* cdir = [NSString stringWithUTF8String:cache_dir];
            [[NSFileManager defaultManager] createDirectoryAtPath:cdir withIntermediateDirectories:YES attributes:nil error:nil];
            NSData* srcData = [src dataUsingEncoding:NSUTF8StringEncoding];
            uint64_t sh = mg_fnv1a_64(srcData.bytes, srcData.length);
            NSString* devKey = [NSString stringWithFormat:@"%@|%@", dev.name,
                                [[NSProcessInfo processInfo] operatingSystemVersionString]];
            NSData* devData = [devKey dataUsingEncoding:NSUTF8StringEncoding];
            sh = mg_fnv1a_64(devData.bytes, devData.length, sh);
            NSString* apath = [cdir stringByAppendingPathComponent:[NSString stringWithFormat:@"muse_glimmer_%016llx.metallib_cache", sh]];
            archiveURL = [NSURL fileURLWithPath:apath];
            MTLBinaryArchiveDescriptor* adesc = [MTLBinaryArchiveDescriptor new];
            if ([[NSFileManager defaultManager] fileExistsAtPath:apath]) adesc.url = archiveURL;
            binArchive = [dev newBinaryArchiveWithDescriptor:adesc error:nil];
        }

        eng->pso_embed_m1            = make_pso(dev, eng->lib, binArchive, @"mg_embed_norm_m1");
        eng->pso_embed_batched_mm    = make_pso(dev, eng->lib, binArchive, @"mg_embed_norm_batched_mm");
        eng->pso_post_res_pre        = make_pso(dev, eng->lib, binArchive, @"mg_post_norm_res_prenorm");
        eng->pso_gemv_4lpg_nr2       = make_pso(dev, eng->lib, binArchive, @"mg_gemv_q8_4lpg_nr2");
        eng->pso_gemv_sk2_nr2        = make_pso(dev, eng->lib, binArchive, @"mg_gemv_q8_sk2_nr2");
        eng->pso_gemv_sk2_swiglu     = make_pso(dev, eng->lib, binArchive, @"mg_gemv_q8_sk2_swiglu");
        eng->pso_gemv_sk2_lm_head    = make_pso(dev, eng->lib, binArchive, @"mg_gemv_q8_sk2_lm_head");
        eng->pso_gemm_32x64          = make_pso(dev, eng->lib, binArchive, @"mg_gemm_q8_hmma_32x64x64");
        eng->pso_gemm_64x64          = make_pso(dev, eng->lib, binArchive, @"mg_gemm_q8_hmma_64x64x64");
        eng->pso_q4_gemv_4lpg_nr4    = make_pso(dev, eng->lib, binArchive, @"mg_gemv_q4_4lpg_nr4");
        eng->pso_q4_gemv_sk2_2lpg    = make_pso(dev, eng->lib, binArchive, @"mg_gemv_q4_sk2_2lpg_nr2");
        eng->pso_q4_gemv_sk2_4lpg    = make_pso(dev, eng->lib, binArchive, @"mg_gemv_q4_sk2_4lpg_nr2");
        eng->pso_q4_gemv_4lpg_swiglu = make_pso(dev, eng->lib, binArchive, @"mg_gemv_q4_4lpg_nr4_swiglu");
        eng->pso_q4_gemv_4lpg_lmhead = make_pso(dev, eng->lib, binArchive, @"mg_gemv_q4_4lpg_nr4_lm_head");
        eng->pso_q4_gemm_32x64       = make_pso(dev, eng->lib, binArchive, @"mg_gemm_q4_hmma_32x64x64");
        eng->pso_q4_gemm_64x64       = make_pso(dev, eng->lib, binArchive, @"mg_gemm_q4_hmma_64x64x64");
        eng->pso_qkv_prep            = make_pso(dev, eng->lib, binArchive, @"mg_qkv_prep");
        eng->pso_gqa_dec_short       = make_pso(dev, eng->lib, binArchive, @"mg_gqa_decode_short");
        eng->pso_gqa_dec_splitkv     = make_pso(dev, eng->lib, binArchive, @"mg_gqa_decode_splitkv");
        eng->pso_gqa_dec_reduce      = make_pso(dev, eng->lib, binArchive, @"mg_gqa_decode_reduce_gate");
        eng->pso_gqa_prefill         = make_pso(dev, eng->lib, binArchive, @"mg_gqa_prefill_attn_gate");
        eng->pso_argmax_p1           = make_pso(dev, eng->lib, binArchive, @"mg_gpu_argmax_pass1");
        eng->pso_argmax_p2           = make_pso(dev, eng->lib, binArchive, @"mg_gpu_argmax_pass2");
        eng->pso_samp_max_p1         = make_pso(dev, eng->lib, binArchive, @"mg_gpu_sample_max_pass1");
        eng->pso_samp_max_p2         = make_pso(dev, eng->lib, binArchive, @"mg_gpu_sample_max_pass2");
        eng->pso_samp_filt_p1        = make_pso(dev, eng->lib, binArchive, @"mg_gpu_sample_filter_pass1");
        eng->pso_samp_fin            = make_pso(dev, eng->lib, binArchive, @"mg_gpu_sample_finalize");

        {
            auto mk = [&](NSString* n) { return make_pso(dev, eng->lib, binArchive, n); };
            mgdf::FewRow& F = eng->fr;
            F.q4_4x1_k2 = mk(@"mg_fewrow_q4_4x1_k2");
            F.q4_2x1_k2 = mk(@"mg_fewrow_q4_2x1_k2");
            F.q4_4x1_k4 = mk(@"mg_fewrow_q4_4x1_k4");
            F.q4_4x2_k4 = mk(@"mg_fewrow_q4_4x2_k4");
            F.q4_2x2_k8 = mk(@"mg_fewrow_q4_2x2_k8");
            F.q8_4x1_k8 = mk(@"mg_fewrow_q8_4x1_k8");
            F.q8_2x1_k8 = mk(@"mg_fewrow_q8_2x1_k8");
            F.q8_4x2_k1 = mk(@"mg_fewrow_q8_4x2_k1");
            F.q8_4x2_k4 = mk(@"mg_fewrow_q8_4x2_k4");
            F.q8_2x2_k8 = mk(@"mg_fewrow_q8_2x2_k8");
            F.buf_tile_max = [dev newBufferWithLength:(size_t)kMaxFewRow * mgdf::kDfTiles * sizeof(float) options:MTLResourceStorageModeShared];
            eng->pso_gqa_fewrow  = mk(@"mg_gqa_fewrow_attn_gate");
            eng->pso_topk_rows   = mk(@"mg_topk_rows");
            eng->pso_accept_rows = mk(@"mg_df_accept_rows");
            eng->pso_df_commit   = mk(@"mg_df_commit");
            eng->pso_df_compact  = mk(@"mg_df_compact");

            std::string ddir = mgdf::resolve_dir(eng->model_dir);
            if (!ddir.empty()) {
                report(0.55f, "Loading DFlash-2 drafter...");
                eng->df = mgdf::load(dev, ddir, kMaxBatchPrefill, warm_weights != 0, mk);
                if (!eng->df) fprintf(stderr, "[MuseGlimmer] DFlash-2 drafter in %s could not be loaded; using n-gram drafts\n", ddir.c_str());
            }
            if (eng->df) {
                // Few-row passes read the scales in tile order (about 10% less time per verification pass).
                F.q4_tiled_k4 = mk(@"mg_fewrow_q4_tiled_k4");
                F.q4_tiled_k8 = mk(@"mg_fewrow_q4_tiled_k8");
                F.q8_tiled_k4 = mk(@"mg_fewrow_q8_tiled_k4");
                F.q8_tiled_k8 = mk(@"mg_fewrow_q8_tiled_k8");
                std::vector<mgdf::TileJob> jobs;
                auto target = [&](WeightRef& w, uint32_t N, uint32_t K) {
                    jobs.push_back({(const uint8_t*)eng->core_mmap + w.s.offset, &w.tiled, N, K, w.is_q4});
                };
                auto draft = [&](mgdf::Mat& m, uint32_t N, uint32_t K) {
                    jobs.push_back({(const uint8_t*)m.buf.contents + m.s, &m.tiled, N, K, m.is_q4});
                };
                for (MgLayerRefs& L : eng->layers) {
                    target(L.qkvg, kQKVG, kHidden);           target(L.o_proj, kHidden, 4096u);
                    target(L.mlp_gu, kInterm * 2u, kHidden);  target(L.mlp_down, kHidden, kInterm);
                }
                target(eng->w_lm_head, kVocabSize, kHidden);
                mgdf::Drafter& D = *eng->df;
                draft(D.fc, kHidden, mgdf::kDfTaps * kHidden);
                draft(D.ctx_kv, mgdf::kDfLayers * 2048u, kHidden);
                draft(D.hproj, 256u, kHidden);
                if (D.head_rank) { draft(D.head_basis, D.head_rank, kHidden); draft(D.head_low, kVocabSize, D.head_rank); }
                for (mgdf::DfLayer& L : D.layers) {
                    draft(L.attn_proj, 1664u, kHidden);       draft(L.mlp_proj, 1664u, kHidden);
                    draft(L.qkv, 6144u, kHidden);             draft(L.o_proj, kHidden, 4096u);
                    draft(L.gu, 2u * mgdf::kDfInterm, kHidden); draft(L.down, kHidden, mgdf::kDfInterm);
                }
                if (F.q4_tiled_k4 && F.q4_tiled_k8 && F.q8_tiled_k4 && F.q8_tiled_k8) mgdf::build_tiled_scales(dev, F, jobs);
            }
        }

        if (binArchive && archiveURL) [binArchive serializeToURL:archiveURL error:nil];

        if (!eng->pso_embed_m1 || !eng->pso_post_res_pre || !eng->pso_gemv_sk2_nr2 ||
            !eng->pso_gemv_sk2_swiglu || !eng->pso_gemv_sk2_lm_head || !eng->pso_gemm_64x64 ||
            !eng->pso_q4_gemv_4lpg_nr4 || !eng->pso_q4_gemv_sk2_2lpg || !eng->pso_q4_gemv_sk2_4lpg ||
            !eng->pso_q4_gemv_4lpg_swiglu || !eng->pso_q4_gemv_4lpg_lmhead ||
            !eng->pso_q4_gemm_32x64 || !eng->pso_q4_gemm_64x64 ||
            !eng->pso_qkv_prep || !eng->pso_gqa_dec_short || !eng->pso_gqa_dec_splitkv || !eng->pso_gqa_prefill ||
            !eng->pso_argmax_p2 || !eng->pso_samp_fin ||
            !eng->fr.q4_4x1_k2 || !eng->fr.q4_2x1_k2 || !eng->fr.q4_4x1_k4 || !eng->fr.q4_4x2_k4 || !eng->fr.q4_2x2_k8 ||
            !eng->fr.q8_4x1_k8 || !eng->fr.q8_2x1_k8 || !eng->fr.q8_4x2_k1 || !eng->fr.q8_4x2_k4 || !eng->fr.q8_2x2_k8 ||
            !eng->pso_gqa_fewrow || !eng->pso_topk_rows || !eng->pso_accept_rows || !eng->pso_df_commit || !eng->pso_df_compact) {
            muse_glimmer_destroy(eng); return nullptr;
        }

        // 4. Allocate exact FP16 KV caches + scratch buffers
        report(0.65f, "Allocating hybrid SWA/Global FP16 KV caches & buffers...");
        auto mkbuf = [&](size_t bytes) -> id<MTLBuffer> {
            return [dev newBufferWithLength:std::max<size_t>(bytes, 256u) options:MTLResourceStorageModeShared];
        };

        size_t local_kv_bytes      = (size_t)kNumLocalLayers * 2u * kSWABufLen * 128u * sizeof(uint16_t);
        size_t global_layer_bytes  = (size_t)2u * (size_t)eng->kv_cap * 128u * sizeof(uint16_t);
        eng->buf_local_k  = mkbuf(local_kv_bytes);
        eng->buf_local_v  = mkbuf(local_kv_bytes);
        for (uint32_t g = 0; g < kNumGlobalLayers; g++) {
            eng->buf_global_k[g] = mkbuf(global_layer_bytes);
            eng->buf_global_v[g] = mkbuf(global_layer_bytes);
        }

        // Exact 64-bit unsigned fixed-point turns/position = round((inv_freq / (2*pi)) * 2^64)
        // Guarantees < 3e-7 cos/sin error vs FP64 all the way to pos = 1,048,575!
        eng->buf_inv_freq = mkbuf(64u * sizeof(uint64_t));
        uint64_t* tq64 = (uint64_t*)eng->buf_inv_freq.contents;
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        for (int i = 0; i < 64; i++) {
            double inv_f = 1.0 / std::pow((double)eng->rope_theta, (2.0 * (double)i) / 128.0);
            double turns = inv_f / kTwoPi;
            double t32   = turns * 4294967296.0;
            uint64_t hi32 = (uint64_t)std::floor(t32);
            uint64_t lo32 = (uint64_t)std::llround((t32 - (double)hi32) * 4294967296.0);
            tq64[i] = (hi32 << 32) + lo32;
        }

        eng->buf_X           = mkbuf((size_t)kMaxBatchPrefill * kHidden * sizeof(float));
        eng->buf_H_norm      = mkbuf((size_t)kMaxBatchPrefill * kHidden * sizeof(uint16_t));
        eng->buf_qkvg        = mkbuf((size_t)kMaxBatchPrefill * kQKVG * sizeof(float));
        eng->buf_Q           = mkbuf((size_t)kMaxBatchPrefill * 32u * 128u * sizeof(float));
        eng->buf_attn_out    = mkbuf((size_t)kMaxBatchPrefill * 4096u * sizeof(uint16_t));
        eng->buf_proj_out    = mkbuf((size_t)kMaxBatchPrefill * kHidden * sizeof(float));
        eng->buf_mlp_act     = mkbuf((size_t)kMaxBatchPrefill * kInterm * sizeof(uint16_t));
        eng->buf_logits      = mkbuf((size_t)kMaxFewRow * kVocabSize * sizeof(float));
        eng->buf_vtop_id     = mkbuf((size_t)kMaxFewRow * 64u * sizeof(int));
        eng->buf_vtop_val    = mkbuf((size_t)kMaxFewRow * 64u * sizeof(float));
        eng->buf_vtop_n      = mkbuf((size_t)kMaxFewRow * sizeof(uint32_t));
        eng->buf_row_out     = mkbuf((size_t)kMaxFewRow * 4u * sizeof(int));
        eng->buf_acc_rnd     = mkbuf((size_t)kMaxFewRow * 2u * sizeof(float));
        eng->buf_spec_args   = mkbuf(2u * kSpecArgStride);
        eng->buf_row_map     = mkbuf((size_t)(kMaxBatchPrefill + kMaxFewRow) * sizeof(uint32_t));
        if (eng->buf_row_map) {
            uint32_t* rm = (uint32_t*)eng->buf_row_map.contents;
            for (uint32_t i = 0; i < kMaxBatchPrefill; i++) rm[i] = i;
            for (uint32_t i = 0; i < kMaxFewRow; i++) rm[kMaxBatchPrefill + i] = (2u << i) - 1u;
        }
        eng->buf_part_m      = mkbuf((size_t)32u * kMaxSplits * sizeof(float));
        eng->buf_part_l      = mkbuf((size_t)32u * kMaxSplits * sizeof(float));
        eng->buf_part_o      = mkbuf((size_t)32u * kMaxSplits * 128u * sizeof(float));

        eng->buf_token_in    = mkbuf((size_t)kMaxBatchPrefill * sizeof(int));
        eng->buf_vis_embeds  = mkbuf((size_t)kMaxBatchPrefill * kHidden * sizeof(float));
        eng->buf_vis_mask    = mkbuf((size_t)kMaxBatchPrefill);

        eng->buf_decode_ctrl = mkbuf(sizeof(DecodeCtrlHost));
        eng->buf_zero_ctrl   = mkbuf(sizeof(DecodeCtrlHost));
        eng->buf_step_res    = mkbuf(16u * sizeof(StepResultHost));
        eng->buf_cancel_flag = mkbuf(64u);
        eng->buf_samp_part_v = mkbuf(128u * sizeof(float));
        eng->buf_samp_part_i = mkbuf(128u * sizeof(int));
        eng->buf_samp_part_h = mkbuf(128u * sizeof(float));
        eng->buf_samp_cand_p = mkbuf(2048u * sizeof(float));
        eng->buf_samp_cand_i = mkbuf(2048u * sizeof(int));

        memset(eng->buf_decode_ctrl.contents, 0, eng->buf_decode_ctrl.length);
        memset(eng->buf_zero_ctrl.contents,   0, eng->buf_zero_ctrl.length);
        memset(eng->buf_cancel_flag.contents, 0, eng->buf_cancel_flag.length);
        memset(eng->buf_vis_mask.contents,    0, eng->buf_vis_mask.length);

        // 5. Pin all 30.7 GB of weights + KV + scratch permanently into GPU IOMMU via MTLResidencySet!
        if (@available(macOS 15.0, *)) {
            report(0.85f, "Pinning 30.0 GB weights & KV into Metal ResidencySet...");
            MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
            rdesc.label = @"MuseGlimmerResidency";
            rdesc.initialCapacity = 64;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:nil];
            if (rset) {
                id<MTLBuffer> bufs[] = {
                    eng->buf_core, eng->buf_local_k, eng->buf_local_v,
                    eng->buf_inv_freq, eng->buf_X, eng->buf_H_norm, eng->buf_qkvg, eng->buf_Q,
                    eng->buf_attn_out, eng->buf_proj_out, eng->buf_mlp_act, eng->buf_logits,
                    eng->buf_part_m, eng->buf_part_l, eng->buf_part_o,
                    eng->buf_token_in, eng->buf_vis_embeds, eng->buf_vis_mask,
                    eng->buf_decode_ctrl, eng->buf_zero_ctrl, eng->buf_step_res, eng->buf_cancel_flag,
                    eng->buf_samp_part_v, eng->buf_samp_part_i, eng->buf_samp_part_h,
                    eng->buf_samp_cand_p, eng->buf_samp_cand_i,
                    eng->fr.buf_tile_max, eng->fr.buf_tiled, eng->buf_vtop_id, eng->buf_vtop_val, eng->buf_vtop_n,
                    eng->buf_row_out, eng->buf_acc_rnd, eng->buf_spec_args, eng->buf_row_map
                };
                if (eng->df) for (id<MTLBuffer> b : mgdf::all_buffers(*eng->df)) if (b) [rset addAllocation:b];
                for (id<MTLBuffer> b : bufs) if (b) [rset addAllocation:b];
                for (uint32_t g = 0; g < kNumGlobalLayers; g++) {
                    if (eng->buf_global_k[g]) [rset addAllocation:eng->buf_global_k[g]];
                    if (eng->buf_global_v[g]) [rset addAllocation:eng->buf_global_v[g]];
                }
                [rset commit];
                [rset requestResidency];
                [eng->queue addResidencySet:rset];
                eng->residency_set = rset;
            }
        }

        muse_glimmer_reset(eng);

        // 6. Silent 2-token warmup to prime GPU IOMMU & DRAM clock state!
        report(0.95f, "Priming Metal GPU shader & clock caches...");
        {
            int warm_toks[2] = {200000, 100};
            LomStreamStats wst{};
            muse_glimmer_generate_stream_mm(
                eng, warm_toks, 2, nullptr, 0, 2,
                0.0f, 1.0f, 0, 1, 0, nullptr, 0, nullptr, nullptr, nullptr, &wst
            );
            muse_glimmer_reset(eng);
        }

        report(1.0f, "Ready");
        return eng;
    }
}

void muse_glimmer_destroy(MuseGlimmerEngine* eng) {
    if (!eng) return;
    if (eng->vision) {
        muse_glimmer_vision_destroy(eng->vision);
        eng->vision = nullptr;
    }
    if (@available(macOS 15.0, *)) {
        if (eng->residency_set) {
            if (eng->queue) [eng->queue removeResidencySet:eng->residency_set];
            [eng->residency_set endResidency];
            eng->residency_set = nil;
        }
    }
    mgdf::destroy(eng->df);
    eng->df = nullptr;
    eng->buf_core = nil;
    if (eng->core_mmap && eng->core_mmap != MAP_FAILED) munmap(eng->core_mmap, eng->core_size);
    if (eng->core_fd >= 0) close(eng->core_fd);
    delete eng;
}

void muse_glimmer_reset(MuseGlimmerEngine* eng) {
    if (!eng) return;
    eng->seq_pos = 0;
    eng->token_hist.clear();
    if (eng->df) eng->df->ctx_lo = eng->df->ctx_hi = 0u;
}

const float* muse_glimmer_prefill(MuseGlimmerEngine* eng, const int* tokens, int n_tokens) {
    if (!eng || !tokens || n_tokens <= 0) return nullptr;
    @autoreleasepool {
        uint32_t actual = (eng->seq_pos < eng->max_seq)
            ? std::min<uint32_t>((uint32_t)n_tokens, eng->max_seq - eng->seq_pos)
            : 0u;
        if (actual > 0u && !mg_ensure_kv_capacity(eng, eng->seq_pos + actual)) return nullptr;
        int off = 0;
        while (off < n_tokens && eng->seq_pos < eng->max_seq) {
            uint32_t room  = eng->max_seq - eng->seq_pos;
            uint32_t chunk = (uint32_t)std::min<int>(std::min<int>(n_tokens - off, (int)kMaxBatchPrefill), (int)room);
            bool last = (off + (int)chunk >= n_tokens) || (eng->seq_pos + chunk >= eng->max_seq);
            forward_chunk(eng, tokens + off, chunk, eng->seq_pos, last, false, nullptr, nullptr, true);
            eng->token_hist.insert(eng->token_hist.end(), tokens + off, tokens + off + chunk);
            eng->seq_pos += chunk;
            off += (int)chunk;
        }
        return (const float*)eng->buf_logits.contents;
    }
}

const float* muse_glimmer_decode_one(MuseGlimmerEngine* eng, int token_id) {
    if (!eng || eng->seq_pos >= eng->max_seq) return nullptr;
    @autoreleasepool {
        if (!mg_ensure_kv_capacity(eng, eng->seq_pos + 1u)) return nullptr;
        forward_chunk(eng, &token_id, 1, eng->seq_pos, true, false);
        eng->token_hist.push_back(token_id);
        eng->seq_pos += 1u;
        return (const float*)eng->buf_logits.contents;
    }
}

int muse_glimmer_save_state(MuseGlimmerEngine* eng, int slot) {
    if (!eng || slot < 0 || slot >= kNumSavedSlots) return -1;
    SavedState& st = eng->saved_states[slot];
    st.valid      = true;
    st.seq_pos    = eng->seq_pos;
    st.token_hist = eng->token_hist;

    // Save local SWA buffers (only used prefix if seq_pos < kSWABufLen, else full ring buffer)
    uint32_t loc_slots = std::min<uint32_t>(eng->seq_pos, kSWABufLen);
    size_t loc_used_per_h = (size_t)loc_slots * 128u * sizeof(uint16_t);
    size_t loc_cap_per_h  = (size_t)kSWABufLen * 128u * sizeof(uint16_t);
    st.local_k.resize((size_t)kNumLocalLayers * 2u * loc_used_per_h);
    st.local_v.resize((size_t)kNumLocalLayers * 2u * loc_used_per_h);
    for (uint32_t h = 0; h < kNumLocalLayers * 2u; h++) {
        if (loc_used_per_h > 0u) {
            memcpy(st.local_k.data() + (size_t)h * loc_used_per_h, (const uint8_t*)eng->buf_local_k.contents + (size_t)h * loc_cap_per_h, loc_used_per_h);
            memcpy(st.local_v.data() + (size_t)h * loc_used_per_h, (const uint8_t*)eng->buf_local_v.contents + (size_t)h * loc_cap_per_h, loc_used_per_h);
        }
    }

    // Save per-layer global KV caches (used prefix 0..seq_pos)
    size_t glob_used_per_h = (size_t)eng->seq_pos * 128u * sizeof(uint16_t);
    size_t glob_cap_per_h  = (size_t)eng->kv_cap * 128u * sizeof(uint16_t);
    st.global_k.resize((size_t)kNumGlobalLayers * 2u * glob_used_per_h);
    st.global_v.resize((size_t)kNumGlobalLayers * 2u * glob_used_per_h);
    for (uint32_t g = 0; g < kNumGlobalLayers; g++) {
        const uint8_t* src_k = (const uint8_t*)eng->buf_global_k[g].contents;
        const uint8_t* src_v = (const uint8_t*)eng->buf_global_v[g].contents;
        for (uint32_t h = 0; h < 2u; h++) {
            size_t flat_h = (size_t)g * 2u + h;
            if (glob_used_per_h > 0u) {
                memcpy(st.global_k.data() + flat_h * glob_used_per_h, src_k + (size_t)h * glob_cap_per_h, glob_used_per_h);
                memcpy(st.global_v.data() + flat_h * glob_used_per_h, src_v + (size_t)h * glob_cap_per_h, glob_used_per_h);
            }
        }
    }
    // Drafter context ring: the live window only
    st.df_k.clear(); st.df_v.clear();
    st.df_lo = st.df_hi = 0u;
    if (eng->df) {
        const mgdf::Drafter& D = *eng->df;
        uint32_t hi = std::min(D.ctx_hi, eng->seq_pos);
        uint32_t lo = std::max(D.ctx_lo, hi > mgdf::kDfWindow ? hi - mgdf::kDfWindow : 0u);
        if (D.ctx_hi >= eng->seq_pos && hi > lo) {
            st.df_lo = lo; st.df_hi = hi;
            copy_drafter_ring(D, lo, hi, st.df_k, st.df_v, /*save=*/true);
        }
    }
    return 0;
}

int muse_glimmer_restore_state(MuseGlimmerEngine* eng, int slot) {
    if (!eng || slot < 0 || slot >= kNumSavedSlots || !eng->saved_states[slot].valid) return -1;
    const SavedState& st = eng->saved_states[slot];
    if (!mg_ensure_kv_capacity(eng, st.seq_pos)) return -1;
    eng->seq_pos    = st.seq_pos;
    eng->token_hist = st.token_hist;

    uint32_t loc_slots = std::min<uint32_t>(st.seq_pos, kSWABufLen);
    size_t loc_used_per_h = (size_t)loc_slots * 128u * sizeof(uint16_t);
    size_t loc_cap_per_h  = (size_t)kSWABufLen * 128u * sizeof(uint16_t);
    for (uint32_t h = 0; h < kNumLocalLayers * 2u; h++) {
        if (loc_used_per_h > 0u) {
            memcpy((uint8_t*)eng->buf_local_k.contents + (size_t)h * loc_cap_per_h, st.local_k.data() + (size_t)h * loc_used_per_h, loc_used_per_h);
            memcpy((uint8_t*)eng->buf_local_v.contents + (size_t)h * loc_cap_per_h, st.local_v.data() + (size_t)h * loc_used_per_h, loc_used_per_h);
        }
    }

    size_t glob_used_per_h = (size_t)st.seq_pos * 128u * sizeof(uint16_t);
    size_t glob_cap_per_h  = (size_t)eng->kv_cap * 128u * sizeof(uint16_t);
    for (uint32_t g = 0; g < kNumGlobalLayers; g++) {
        uint8_t* dst_k = (uint8_t*)eng->buf_global_k[g].contents;
        uint8_t* dst_v = (uint8_t*)eng->buf_global_v[g].contents;
        for (uint32_t h = 0; h < 2u; h++) {
            size_t flat_h = (size_t)g * 2u + h;
            if (glob_used_per_h > 0u) {
                memcpy(dst_k + (size_t)h * glob_cap_per_h, st.global_k.data() + flat_h * glob_used_per_h, glob_used_per_h);
                memcpy(dst_v + (size_t)h * glob_cap_per_h, st.global_v.data() + flat_h * glob_used_per_h, glob_used_per_h);
            }
        }
    }
    if (eng->df) {
        mgdf::Drafter& D = *eng->df;
        D.ctx_lo = D.ctx_hi = st.seq_pos;
        if (st.df_hi == st.seq_pos && st.df_hi > st.df_lo) {
            D.ctx_lo = st.df_lo;
            copy_drafter_ring(D, st.df_lo, st.df_hi, const_cast<std::vector<uint8_t>&>(st.df_k), const_cast<std::vector<uint8_t>&>(st.df_v), /*save=*/false);
        }
    }
    return 0;
}

int muse_glimmer_clear_state_slot(MuseGlimmerEngine* eng, int slot) {
    if (!eng || slot < 0 || slot >= kNumSavedSlots) return -1;
    eng->saved_states[slot] = SavedState{};
    return 0;
}

void muse_glimmer_request_cancel(MuseGlimmerEngine* eng) {
    if (!eng || !eng->buf_cancel_flag) return;
    __atomic_store_n((uint32_t*)eng->buf_cancel_flag.contents, 1u, __ATOMIC_RELEASE);
}

void muse_glimmer_clear_cancel(MuseGlimmerEngine* eng) {
    if (!eng || !eng->buf_cancel_flag) return;
    __atomic_store_n((uint32_t*)eng->buf_cancel_flag.contents, 0u, __ATOMIC_RELEASE);
}

int muse_glimmer_generate_stream_mm(
    MuseGlimmerEngine* eng,
    const int* prompt_tokens, int n_prompt,
    const LomVisionSpan* vision_spans, int n_vision_spans,
    int max_new_tokens,
    float temperature, float top_p, int top_k, uint64_t seed,
    int mtp_k,
    const int* stop_ids, int n_stop_ids,
    volatile uint32_t* cancel_flag,
    LomTokenCallback token_cb,
    void* token_ctx,
    LomStreamStats* stats
) {
    if (!eng) return 0;
    @autoreleasepool {
        auto is_stop = [&](int tid) {
            for (int i = 0; i < n_stop_ids; i++) if (stop_ids[i] == tid) return true;
            return false;
        };
        auto is_cancelled = [&]() -> bool {
            if (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_ACQUIRE) != 0u) return true;
            if (__atomic_load_n((uint32_t*)eng->buf_cancel_flag.contents, __ATOMIC_ACQUIRE) != 0u) return true;
            return false;
        };
        muse_glimmer_clear_cancel(eng);
        // mtp_k: 0 = off, > 0 = speculative (DFlash-2 drafter if loaded, else n-gram lookup), < 0 = n-gram lookup only
        const bool use_dflash = mtp_k > 0 && eng->df != nullptr;
        if (mtp_k < 0) mtp_k = -mtp_k;

        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        double t0 = now_sec();
        int actual_prompt = 0;
        if (n_prompt > 0 && eng->seq_pos < eng->max_seq) {
            actual_prompt = std::min<int>(n_prompt, (int)(eng->max_seq - eng->seq_pos - 1));
            if (actual_prompt < 0) actual_prompt = 0;
        }
        if (actual_prompt > 0 && !mg_ensure_kv_capacity(eng, eng->seq_pos + (uint32_t)actual_prompt + 1u)) {
            if (stats) memset(stats, 0, sizeof(*stats));
            return 0;
        }

        // Map optional vision spans to per-prompt-token embedding pointers
        const bool has_vis = (vision_spans != nullptr && n_vision_spans > 0 && actual_prompt > 0);
        std::vector<const float*> vis_lookup;
        if (has_vis) {
            vis_lookup.assign((size_t)actual_prompt, nullptr);
            for (int s = 0; s < n_vision_spans; s++) {
                const auto& sp = vision_spans[s];
                if (!sp.embeds_f32 || sp.grid_h < 2 || sp.grid_w < 2) continue;
                int n_vis = (sp.grid_h / 2) * (sp.grid_w / 2);
                for (int i = 0; i < n_vis; i++) {
                    int idx = sp.token_offset + i;
                    if (idx >= 0 && idx < actual_prompt) {
                        vis_lookup[(size_t)idx] = sp.embeds_f32 + (size_t)i * kHidden;
                    }
                }
            }
        }

        // 1. Batched Prefill
        std::vector<float> chunk_vis_emb;
        std::vector<uint8_t> chunk_vis_msk;
        int prefilled = 0;
        if (actual_prompt > 0) {
            int off = 0;
            while (off < actual_prompt && !is_cancelled()) {
                uint32_t chunk = (uint32_t)std::min<int>(actual_prompt - off, (int)kMaxBatchPrefill);
                bool last = (off + (int)chunk >= actual_prompt);
                const float* vp = nullptr;
                const uint8_t* mp = nullptr;
                if (has_vis) {
                    bool any_v = false;
                    for (uint32_t i = 0; i < chunk; i++) if (vis_lookup[(size_t)(off + (int)i)]) { any_v = true; break; }
                    if (any_v) {
                        chunk_vis_emb.resize((size_t)chunk * kHidden);
                        chunk_vis_msk.assign(chunk, 0u);
                        for (uint32_t i = 0; i < chunk; i++) {
                            const float* ep = vis_lookup[(size_t)(off + (int)i)];
                            if (ep) {
                                memcpy(chunk_vis_emb.data() + (size_t)i * kHidden, ep, kHidden * sizeof(float));
                                chunk_vis_msk[i] = 1u;
                            }
                        }
                        vp = chunk_vis_emb.data();
                        mp = chunk_vis_msk.data();
                    }
                }
                // Only the last window of the prompt can reach the drafter's sliding attention.
                bool feed_drafter = use_dflash && (actual_prompt - off - (int)chunk) < (int)mgdf::kDfWindow;
                forward_chunk(eng, prompt_tokens + off, chunk, eng->seq_pos, last, false, vp, mp, feed_drafter);
                eng->token_hist.insert(eng->token_hist.end(), prompt_tokens + off, prompt_tokens + off + chunk);
                eng->seq_pos += chunk;
                off += (int)chunk;
                prefilled += (int)chunk;
            }
        }
        double t1 = now_sec();

        int n_gen = 0, spec_rounds = 0, spec_drafted = 0, spec_accepted = 0, cpu_fallbacks = 0;
        int stopped_by_cancel = 0;
        double decode_gpu_sec = 0.0;

        if (is_cancelled() || max_new_tokens <= 0 || eng->seq_pos + 1 >= eng->max_seq) {
            stopped_by_cancel = is_cancelled() ? 1 : 0;
            if (stats) *stats = {t1 - t0, 0.0, 0.0, t1 - t0, prefilled, 0, 0, 0, 0, 0, stopped_by_cancel};
            return 0;
        }

        // First token from prefill logits
        int cur_tok = sample_from_logits((const float*)eng->buf_logits.contents, temperature, top_p, top_k, rng);
        double ttft_sec = now_sec() - t0;
        n_gen++;
        if (token_cb) token_cb(cur_tok, ttft_sec, 1, token_ctx);
        if (is_stop(cur_tok) || n_gen >= max_new_tokens || is_cancelled()) {
            stopped_by_cancel = is_cancelled() ? 1 : 0;
            if (stats) *stats = {t1 - t0, 0.0, 0.0, ttft_sec, prefilled, n_gen, 0, 0, 0, 0, stopped_by_cancel};
            return n_gen;
        }

        double td0 = now_sec();

        // ====================================================================
        // ZERO-BUBBLE 2-DEEP GPU-PIPELINED M=1 DECODE LOOP
        // (On-GPU Exact Sampling + GPU-Visible Atomic Cancel + <0.5% Ovh!)
        // Continues after first_tok until n_gen == limit or the turn ends; returns the last token, which is not in the KV
        // cache yet. feed_drafter keeps the draft model's context up to date.
        // ====================================================================
        bool plain_failed = false;
        auto decode_plain = [&](int first_tok, int limit, bool feed_drafter) -> int {
            int last_tok = first_tok;
            DecodeCtrlHost* ctrl = (DecodeCtrlHost*)eng->buf_decode_ctrl.contents;
            StepResultHost* sres = (StepResultHost*)eng->buf_step_res.contents;
            int* tin = (int*)eng->buf_token_in.contents;

            ctrl->n_stop_ids = (uint32_t)std::min<int>(n_stop_ids, 8);
            for (uint32_t s = 0; s < ctrl->n_stop_ids; s++) ctrl->stop_ids[s] = stop_ids[s];

            struct InFlight {
                id<MTLCommandBuffer> cb;
                uint32_t slot;
                uint32_t lslot;
            };

            int rem = std::min<int>(limit - n_gen, (int)(eng->max_seq - eng->seq_pos - 1));
            int next_tok_seed = first_tok;

            while (rem > 0 && !is_cancelled()) {
                if (!mg_ensure_kv_capacity(eng, eng->seq_pos + 1u)) break;
                int batch_rem = std::min<int>(rem, (int)(eng->kv_cap - eng->seq_pos));
                if (batch_rem <= 0) break;

                tin[0]           = next_tok_seed;
                ctrl->abort      = 0;
                ctrl->next_tok   = next_tok_seed;
                ctrl->step_count = 0;

                std::deque<InFlight> q;
                uint32_t base_pos = eng->seq_pos;
                uint32_t submitted = 0;
                const uint32_t max_depth = 2u;

                auto submit_next = [&]() {
                    if ((int)submitted >= batch_rem) return;
                    uint32_t idx = submitted++;
                    uint32_t pos = base_pos + idx;
                    uint32_t slot = idx & 15u;
                    uint32_t lslot = idx & 1u;
                    uint32_t is_last = ((int)submitted >= batch_rem) ? 1u : 0u;
                    float rval = u01(rng);
                    id<MTLCommandBuffer> cb = encode_decode_m1_pipelined_cb(
                        eng, pos, slot, lslot, is_last, temperature, top_p, top_k, rval, feed_drafter
                    );
                    q.push_back({cb, slot, lslot});
                };

                while (q.size() < max_depth && (int)submitted < batch_rem) submit_next();

                // Track the input token fed to the first step so token_hist matches KV exactly!
                std::vector<int> step_inputs;
                step_inputs.push_back(next_tok_seed);

                bool need_restart = false;
                while (!q.empty()) {
                    InFlight cur = q.front();
                    q.pop_front();
                    [cur.cb waitUntilCompleted];
                    if (cur.cb.error) {
                        fprintf(stderr, "[MuseGlimmer] decode step failed: %s\n", cur.cb.error.localizedDescription.UTF8String);
                        while (!q.empty()) { [q.front().cb waitUntilCompleted]; q.pop_front(); }
                        plain_failed = true;
                        break; // the accounting below keeps the steps whose tokens were reported
                    }

                    if (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_ACQUIRE) != 0u) {
                        muse_glimmer_request_cancel(eng);
                    }

                    double g_dt = cur.cb.GPUEndTime - cur.cb.GPUStartTime;
                    if (g_dt > 0.0 && g_dt < 10.0) decode_gpu_sec += g_dt;

                    StepResultHost res = sres[cur.slot];
                    if (res.status == 0) {
                        step_inputs.push_back(res.token_id);
                        last_tok = res.token_id;
                        n_gen++;
                        if (token_cb) token_cb(res.token_id, now_sec() - t0, 0, token_ctx);
                        if (!is_cancelled() && (int)submitted < batch_rem) submit_next();
                    } else if (res.status == 1) {
                        bool cancelled_now = is_cancelled();
                        bool hit_stop = is_stop(res.token_id);
                        if (!cancelled_now || hit_stop) {
                            last_tok = res.token_id;
                            n_gen++;
                            if (token_cb) token_cb(res.token_id, now_sec() - t0, 0, token_ctx);
                        } else {
                            stopped_by_cancel = 1;
                        }
                        while (!q.empty()) { [q.front().cb waitUntilCompleted]; q.pop_front(); }
                        uint32_t executed = ctrl->step_count;
                        eng->seq_pos += executed;
                        for (uint32_t e = 0; e < executed && e < step_inputs.size(); e++) {
                            eng->token_hist.push_back(step_inputs[e]);
                        }
                        // If we stopped solely because we reached current dynamic kv_cap boundary, grow & seamlessly continue!
                        if (!cancelled_now && !hit_stop && n_gen < limit && eng->seq_pos + 1u < eng->max_seq) {
                            next_tok_seed = res.token_id;
                            rem = std::min<int>(limit - n_gen, (int)(eng->max_seq - eng->seq_pos - 1));
                            need_restart = (rem > 0);
                        } else {
                            rem = 0;
                        }
                        break;
                    } else {
                        // Exact CPU tail fallback (status == 2)
                        while (!q.empty()) { [q.front().cb waitUntilCompleted]; q.pop_front(); }
                        uint32_t executed = ctrl->step_count;
                        eng->seq_pos += executed;
                        for (uint32_t e = 0; e < executed && e < step_inputs.size(); e++) {
                            eng->token_hist.push_back(step_inputs[e]);
                        }
                        cpu_fallbacks++;

                        const float* lptr = (const float*)eng->buf_logits.contents + (size_t)cur.lslot * kVocabSize;
                        int chosen = sample_from_logits(lptr, temperature, top_p, top_k, rng);
                        last_tok = chosen;
                        n_gen++;
                        if (token_cb) token_cb(chosen, now_sec() - t0, 0, token_ctx);
                        if (is_stop(chosen) || n_gen >= limit || is_cancelled()) {
                            if (is_cancelled()) stopped_by_cancel = 1;
                            rem = 0;
                            break;
                        }
                        next_tok_seed = chosen;
                        rem = std::min<int>(limit - n_gen, (int)(eng->max_seq - eng->seq_pos - 1));
                        need_restart = true;
                        break;
                    }
                }
                if (!need_restart) {
                    if (rem > 0) {
                        // The last input was reported but not fed, also when a step after a failed one still ran.
                        uint32_t executed = std::min<uint32_t>(ctrl->step_count, (uint32_t)step_inputs.size() - 1u);
                        eng->seq_pos += executed;
                        for (uint32_t e = 0; e < executed && e < step_inputs.size(); e++) {
                            eng->token_hist.push_back(step_inputs[e]);
                        }
                        rem = 0;
                    }
                    break;
                }
            }
            return last_tok;
        };

        if (mtp_k <= 0) {
            decode_plain(cur_tok, max_new_tokens, false);
        } else if (use_dflash) {
            // ================================================================
            // LOSSLESS DFLASH-2 SPECULATIVE DECODING
            // One command buffer per round: verify M rows -> accept on the GPU -> extend drafter context -> draft
            //
            // A round takes as long as break_even M=1 steps. While the text is too hard to draft for that, plain M=1 steps
            // are faster: `behind` counts the tokens lost against them since speculation last paid off. break_even is a
            // measured constant, not a live timing, so that a seed always gives the same text.
            // ================================================================
            constexpr int kPlainMin = 64, kPlainMax = 512; // tokens per plain stretch, doubled after each failed retry
            mgdf::Drafter& D = *eng->df;
            const SpecSampling S{temperature, top_p, top_k};
            const bool gpu_accept = S.on_gpu();
            auto env_u32 = [](const char* n, uint32_t def) { const char* e = getenv(n); return (e && *e) ? (uint32_t)atoi(e) : def; };
            SpecPlan P;
            P.block        = std::clamp<uint32_t>(env_u32("LOM_DFLASH_BLOCK", 8u), 2u, mgdf::kDfMaxBlock);
            P.max_children = std::clamp<uint32_t>(env_u32("LOM_DFLASH_CHILDREN", 16u), 1u, 16u);
            P.rows         = std::clamp<uint32_t>(env_u32("LOM_DFLASH_VERIFY", 8u), 2u, P.max_children > 1u ? mgdf::kDfMaxVerify : P.block);
            const bool     trace  = env_u32("LOM_DFLASH_TRACE", 0u) != 0u;
            const char*    hidden = getenv("LOM_DFLASH_HIDDEN"); // calibrate_head.py: append the drafter's final hidden states
            const double   break_even   = eng->layers[0].mlp_gu.is_q4 ? 2.0 : 1.4;
            // Tokens lost before falling back, 0: never. The M=1 loop knows only 8 stop tokens.
            const double   behind_limit = n_stop_ids > 8 ? 0.0 : (double)env_u32("LOM_DFLASH_FALLBACK", 12u);
            mgdf::DfRound* round  = (mgdf::DfRound*)D.buf_round.contents;
            float*         arnd   = (float*)eng->buf_acc_rnd.contents;
            float*         drnd   = (float*)D.buf_draft_rnd.contents;
            auto refill = [&](float* p, uint32_t n) { for (uint32_t i = 0; i < n; i++) p[i] = u01(rng); };
            double gpu_verify = 0.0, wall_verify = 0.0;
            SpecRound ahead; // the next round, encoded while the GPU runs the current one
            id<MTLCommandBuffer> cb = nil;

            double behind = 0.0, plain_sec = 0.0;
            int plain_next = kPlainMin, plain_steps = 0;

            // Draft the first tree after cur_tok. false: the GPU failed, and the tree is a stale one.
            auto start_drafting = [&]() -> bool {
                // The ring must end exactly at the anchor. After an M=1 turn without the drafter it starts empty.
                if (D.ctx_hi > eng->seq_pos && D.ctx_lo <= eng->seq_pos) D.ctx_hi = eng->seq_pos;
                if (D.ctx_hi != eng->seq_pos) D.ctx_lo = D.ctx_hi = eng->seq_pos;
                *round = {eng->seq_pos, cur_tok, 0u, 0u, {}, {}};
                refill(drnd, P.rows);
                cb = submit_draft_only(eng, P, S);
                [cb waitUntilCompleted];
                D.tree_cur ^= 1u;
                decode_gpu_sec += cb.GPUEndTime - cb.GPUStartTime;
                if (cb.error) fprintf(stderr, "[MuseGlimmer] drafting failed: %s\n", cb.error.localizedDescription.UTF8String);
                return !cb.error;
            };
            const bool drafting = start_drafting();

            while (drafting && n_gen < max_new_tokens && eng->seq_pos + 1u < eng->max_seq && !is_cancelled()) {
                if (behind_limit > 0.0 && behind > behind_limit) {
                    const int    n0 = n_gen;
                    const double tp = now_sec();
                    ahead   = {};
                    cur_tok = decode_plain(cur_tok, std::min(max_new_tokens, n_gen + plain_next), true);
                    D.ctx_hi = eng->seq_pos;
                    plain_steps += n_gen - n0;
                    plain_sec   += now_sec() - tp;
                    plain_next = std::min(plain_next * 2, kPlainMax);
                    behind     = 0.75 * behind_limit; // a failed retry costs a quarter of the limit
                    if (plain_failed || is_stop(cur_tok) || n_gen >= max_new_tokens || eng->seq_pos + 1u >= eng->max_seq || is_cancelled()) break;
                    if (!start_drafting()) break;
                }
                const uint32_t base = eng->seq_pos;
                uint32_t M = std::min<uint32_t>({P.rows, (uint32_t)(max_new_tokens - n_gen), eng->max_seq - base - 1u});
                M = std::max<uint32_t>(M, 1u);
                if (!mg_ensure_kv_capacity(eng, base + M + 1u)) break;
                refill(arnd, M * 2u);
                refill(drnd, P.rows);

                double tr0 = now_sec();
                SpecRound cur = ahead;
                if (!cur.cb || cur.M != M || cur.tree != D.tree_cur || cur.kv_cap != eng->kv_cap) cur = encode_spec_round(eng, M, D.tree_cur, P, S, gpu_accept);
                ahead = {};
                commit_spec_round(eng, cur, base, S);
                cb = cur.cb;
                ahead = encode_spec_round(eng, P.rows, D.tree_cur ^ 1u, P, S, gpu_accept);
                [cb waitUntilCompleted];
                if (cb.error) { fprintf(stderr, "[MuseGlimmer] speculative round failed: %s\n", cb.error.localizedDescription.UTF8String); break; }
                double g = cb.GPUEndTime - cb.GPUStartTime;
                decode_gpu_sec += g; gpu_verify += g; wall_verify += now_sec() - tr0;

                const bool redo = !gpu_accept || round->fallback != 0u;
                if (redo) {
                    if (gpu_accept) cpu_fallbacks++;
                    cpu_accept(eng, M, base, S, rng, round);
                    cb = submit_after_accept(eng, M, base, P, S);
                    [cb waitUntilCompleted];
                    // Nothing is committed yet: the KV rows of the accepted drafts may not be in place.
                    if (cb.error) { fprintf(stderr, "[MuseGlimmer] drafting failed: %s\n", cb.error.localizedDescription.UTF8String); break; }
                    decode_gpu_sec += cb.GPUEndTime - cb.GPUStartTime;
                }
                D.tree_cur ^= 1u;
                if (hidden && *hidden) if (FILE* f = fopen(hidden, "ab")) {
                    fwrite((const uint16_t*)D.buf_h.contents + kHidden, sizeof(uint16_t), (size_t)(P.block - 1u) * kHidden, f);
                    fclose(f);
                }
                const uint32_t n_acc = round->n_acc;
                const int next_tok = round->anchor;
                const int* accepted_toks = round->tok + 1;
                spec_rounds++;
                spec_drafted  += (int)M - 1;
                behind = std::max(0.0, behind + break_even - (double)(n_acc + 1u));
                if (behind == 0.0) plain_next = kPlainMin;

                // Commit anchor + accepted drafts. A stop token inside the draft ends the turn before it enters the KV.
                bool stopped = false;
                uint32_t fed = 1u;
                eng->token_hist.push_back(cur_tok);
                double tnow = now_sec() - t0;
                for (uint32_t i = 0; i < n_acc && !stopped; i++) {
                    n_gen++;
                    if (token_cb) token_cb(accepted_toks[i], tnow, 0, token_ctx);
                    if (is_stop(accepted_toks[i]) || n_gen >= max_new_tokens) { stopped = true; break; }
                    eng->token_hist.push_back(accepted_toks[i]);
                    fed++;
                }
                if (!stopped) {
                    n_gen++;
                    if (token_cb) token_cb(next_tok, tnow, 0, token_ctx);
                    if (is_stop(next_tok)) stopped = true;
                }
                spec_accepted += (int)fed - 1; // tokens gained over one per pass; drafts after a stop do not count
                eng->seq_pos = base + fed;
                D.ctx_hi = eng->seq_pos;
                if (stopped) break;
                cur_tok = next_tok;
            }
            if (is_cancelled()) stopped_by_cancel = 1;
            if (trace && spec_rounds > 0) {
                fprintf(stderr, "[DFlash] block=%u rows=%u children=%u rounds=%d acc/round=%.2f gpu=%.2f ms/round wall=%.2f ms/round plain=%d at %.2f ms/step\n", P.block, P.rows, P.max_children,
                        spec_rounds, (double)spec_accepted / spec_rounds, gpu_verify * 1e3 / spec_rounds, wall_verify * 1e3 / spec_rounds, plain_steps, plain_sec * 1e3 / std::max(plain_steps, 1));
            }
        } else {
            // ================================================================
            // LOSSLESS N-GRAM / PROMPT-LOOKUP SPECULATIVE DECODING (PLD)
            // Zero extra weights! Verifies in one few-row pass over the target
            // with 100% mathematically exact rejection sampling (0% quality drop)!
            // ================================================================
            int max_draft = std::min<int>(std::max<int>(1, mtp_k * 2 + 1), (int)kMaxSpecDraft);
            int draft_toks[kMaxSpecDraft];
            int verify_in[kMaxSpecDraft + 1];
            std::vector<SparseProb> target_dist;

            while (n_gen < max_new_tokens && eng->seq_pos + 1u < eng->max_seq && !is_cancelled()) {
                // Temporarily append cur_tok to history view to find n-gram continuations
                eng->token_hist.push_back(cur_tok);
                int avail_k = std::min<int>({max_draft, max_new_tokens - n_gen, (int)(eng->max_seq - eng->seq_pos - 2u)});
                int K = (avail_k >= 2) ? draft_ngram_pld(eng->token_hist, avail_k, draft_toks) : 0;

                if (K < 2) {
                    // No n-gram match -> run crisp single M=1 step (zero wasted verification compute!)
                    forward_chunk(eng, &cur_tok, 1u, eng->seq_pos, true, false);
                    decode_gpu_sec += eng->last_gpu_sec;
                    eng->seq_pos += 1u;
                    cur_tok = sample_from_logits((const float*)eng->buf_logits.contents, temperature, top_p, top_k, rng);
                    n_gen++;
                    if (token_cb) token_cb(cur_tok, now_sec() - t0, 0, token_ctx);
                    if (is_stop(cur_tok)) break;
                    continue;
                }

                // Batched verification of [cur_tok, draft_toks[0..K-1]] (M = K + 1 <= 8) in ONE weight read!
                spec_rounds++;
                spec_drafted += K;
                verify_in[0] = cur_tok;
                for (int d = 0; d < K; d++) verify_in[d + 1] = draft_toks[d];

                uint32_t M_ver = (uint32_t)(K + 1);
                uint32_t base_pos = eng->seq_pos;
                forward_chunk(eng, verify_in, M_ver, base_pos, true, true);
                decode_gpu_sec += eng->last_gpu_sec;

                const float* all_lg = (const float*)eng->buf_logits.contents;
                int n_acc = 0, next_tok = 0;
                for (int d = 0; d < K; d++) {
                    const float* lg = all_lg + (size_t)d * kVocabSize;
                    if (temperature <= 1e-6f) {
                        int argm = sample_from_logits(lg, 0.0f, 1.0f, 0, rng);
                        if (argm == draft_toks[d]) n_acc++;
                        else { next_tok = argm; break; }
                    } else {
                        // Exact lossless rejection sampling for deterministic 1-hot draft q(x)=1[x==dt]:
                        // Accept with probability p(dt); on reject, sample from p(x | x != dt)!
                        sample_from_logits(lg, temperature, top_p, top_k, rng, &target_dist);
                        int dt = draft_toks[d];
                        float p_dt = 0.0f;
                        for (const auto& sp : target_dist) if (sp.id == dt) { p_dt = sp.p; break; }
                        if (u01(rng) < p_dt) {
                            n_acc++;
                        } else {
                            // Sample from exact residual (all x != dt)
                            double rem_sum = 0.0;
                            for (const auto& sp : target_dist) if (sp.id != dt) rem_sum += sp.p;
                            if (rem_sum <= 1e-12) {
                                next_tok = dt;
                            } else {
                                double target = (double)u01(rng) * rem_sum;
                                double acc = 0.0;
                                next_tok = target_dist.back().id;
                                for (const auto& sp : target_dist) {
                                    if (sp.id == dt) continue;
                                    acc += sp.p;
                                    if (target <= acc) { next_tok = sp.id; break; }
                                }
                            }
                            break;
                        }
                    }
                }
                if (n_acc == K) {
                    next_tok = sample_from_logits(all_lg + (size_t)K * kVocabSize, temperature, top_p, top_k, rng);
                }
                spec_accepted += n_acc;

                // Commit exact accepted KV positions (note: SWA ring buffer has 2048 extra headroom slots!)
                eng->seq_pos = base_pos + (uint32_t)(n_acc + 1);
                for (int d = 0; d < n_acc; d++) eng->token_hist.push_back(draft_toks[d]);

                bool stopped = false;
                double tnow = now_sec() - t0;
                for (int d = 0; d < n_acc; d++) {
                    n_gen++;
                    if (token_cb) token_cb(draft_toks[d], tnow, 0, token_ctx);
                    if (is_stop(draft_toks[d]) || n_gen >= max_new_tokens) { stopped = true; break; }
                }
                if (!stopped && n_gen < max_new_tokens) {
                    n_gen++;
                    if (token_cb) token_cb(next_tok, tnow, 0, token_ctx);
                    if (is_stop(next_tok)) stopped = true;
                }
                if (stopped) break;
                cur_tok = next_tok;
            }
            if (is_cancelled()) stopped_by_cancel = 1;
        }

        double td1 = now_sec();
        if (stats) {
            *stats = {
                t1 - t0, td1 - td0, decode_gpu_sec, ttft_sec,
                prefilled, n_gen,
                spec_rounds, spec_drafted, spec_accepted,
                cpu_fallbacks, stopped_by_cancel
            };
        }
        return n_gen;
    }
}

int muse_glimmer_load_vision(MuseGlimmerEngine* eng, const char* vision_bin_path) {
    if (!eng) return -1;
    if (eng->vision) return 0;
    std::string p = resolve_vision_bin(eng->model_dir.c_str(), vision_bin_path);
    if (p.empty()) return -1;
    eng->vision = muse_glimmer_vision_create(eng->dev, eng->queue, eng->lib, p.c_str());
    return eng->vision ? 0 : -1;
}

int muse_glimmer_has_vision(const MuseGlimmerEngine* eng) {
    return (eng && eng->vision) ? 1 : 0;
}

void muse_glimmer_vision_calc_grid(
    int width, int height, int max_pixels,
    int* out_grid_h, int* out_grid_w, int* out_n_tokens
) {
    muse_glimmer_vision_calc_grid_impl(width, height, max_pixels, out_grid_h, out_grid_w, out_n_tokens);
}

int muse_glimmer_encode_image(
    MuseGlimmerEngine* eng,
    const LomImageInput* img,
    int* out_grid_h,
    int* out_grid_w,
    float* out_embeds_f32,
    int max_tokens_cap
) {
    if (!eng) return -1;
    if (!eng->vision) {
        if (muse_glimmer_load_vision(eng, nullptr) != 0) return -1;
    }
    return muse_glimmer_vision_encode_rgb(eng->vision, img, out_grid_h, out_grid_w, out_embeds_f32, max_tokens_cap);
}

int muse_glimmer_get_seq_pos(const MuseGlimmerEngine* eng) {
    return eng ? (int)eng->seq_pos : 0;
}
int muse_glimmer_get_max_seq(const MuseGlimmerEngine* eng) {
    return eng ? (int)eng->max_seq : 0;
}
uint64_t muse_glimmer_get_gpu_allocated_bytes(const MuseGlimmerEngine* eng) {
    return (eng && eng->dev) ? (uint64_t)eng->dev.currentAllocatedSize : 0ULL;
}
uint64_t muse_glimmer_get_gpu_recommended_max_bytes(const MuseGlimmerEngine* eng) {
    return (eng && eng->dev) ? (uint64_t)eng->dev.recommendedMaxWorkingSetSize : 0ULL;
}
void muse_glimmer_get_device_name(const MuseGlimmerEngine* eng, char* out_buf, int buf_size) {
    if (!out_buf || buf_size <= 0) return;
    if (!eng || !eng->dev) { out_buf[0] = '\0'; return; }
    snprintf(out_buf, (size_t)buf_size, "%s", eng->dev.name.UTF8String);
}

void muse_glimmer_run_quick_bench(MuseGlimmerEngine* eng, int n_warmup, int n_iters, LomBenchResult* out_res) {
    if (!eng || !out_res) return;
    memset(out_res, 0, sizeof(*out_res));
    @autoreleasepool {
        int iters = std::max(10, n_iters);
        int warm  = std::max(2, n_warmup);
        // Realistic Muse-Glimmer-1.5 prompt (<|begin_of_text|><|start|>system<|message|>You are an open source...<|eot|><|start|>user<|message|>Hello! 1+1=?<|eot|><|start|>assistant)
        int seed_toks[17] = {200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 200008, 200022, 1502, 200023, 19873, 200008, 200022};

        // 1. Sync baseline M=1
        muse_glimmer_reset(eng);
        muse_glimmer_prefill(eng, seed_toks, 17);
        for (int i = 0; i < warm; i++) muse_glimmer_decode_one(eng, 100 + i);
        double gpu_sum = 0.0;
        double t0 = now_sec();
        for (int i = 0; i < iters; i++) {
            muse_glimmer_decode_one(eng, 200 + (i & 63));
            gpu_sum += eng->last_gpu_sec;
        }
        double t1 = now_sec();
        double wall_s = (t1 - t0) / iters;
        double gpu_s  = gpu_sum / iters;

        // 2. 2-deep GPU-pipelined M=1 (T=1.0, top_p=0.95, top_k=64 — Muse Glimmer 1.5 official sampling!)
        muse_glimmer_reset(eng);
        LomStreamStats st{};
        muse_glimmer_generate_stream_mm(
            eng, seed_toks, 17, nullptr, 0, iters + 1,
            1.0f, 0.95f, 64, 42, 0, nullptr, 0, nullptr, nullptr, nullptr, &st
        );
        muse_glimmer_reset(eng);

        double pipe_wall_tps = (st.decode_sec > 1e-6 && st.decode_tokens > 1)
            ? ((double)(st.decode_tokens - 1) / st.decode_sec) : (1.0 / wall_s);
        double pipe_gpu_tps = (st.decode_gpu_sec > 1e-6 && st.decode_tokens > 1)
            ? ((double)(st.decode_tokens - 1) / st.decode_gpu_sec) : (1.0 / gpu_s);
        double pipe_bw = eng->active_bytes_per_tok_gb * pipe_wall_tps;

        out_res->wall_ms_per_tok    = wall_s * 1e3;
        out_res->gpu_ms_per_tok     = gpu_s * 1e3;
        out_res->wall_tps           = 1.0 / wall_s;
        out_res->gpu_tps            = 1.0 / gpu_s;
        out_res->eff_bw_gbs         = eng->active_bytes_per_tok_gb * (1.0 / wall_s);
        out_res->pipelined_wall_tps = pipe_wall_tps;
        out_res->pipelined_gpu_tps  = pipe_gpu_tps;
        out_res->pipelined_bw_gbs   = pipe_bw;
        out_res->pct_of_ceiling     = 100.0 * pipe_bw / kRefDramCeiling;
    }
}

void muse_glimmer_profile_breakdown(MuseGlimmerEngine* eng) {
    if (!eng) return;
    @autoreleasepool {
        auto time_gpu = [&](const char* label, double bytes_mb, int reps, void (^body)(id<MTLComputeCommandEncoder>)) {
            // Warmup
            {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                body(enc);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < reps; r++) { body(enc); barrier(enc); }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
            double bw = (bytes_mb > 0.0 && ms > 0.0) ? (bytes_mb / ms) : 0.0;
            printf("  %-34s: %7.3f ms | %6.1f GB/s (%.1f MB)\n", label, ms, bw, bytes_mb);
        };

        printf("\n=== %s (%s) Per-Component M=1 GPU Breakdown (52 layers + lm_head) ===\n",
               eng->model_display_name.c_str(), eng->quant_desc.c_str());
        auto sum_mb = [&](auto getter) {
            double tot = 0.0;
            for (uint32_t l = 0; l < kNumLayers; l++) {
                const WeightRef& w = getter(eng->layers[l]);
                tot += (double)(w.q.nbytes + w.s.nbytes);
            }
            return tot / 1e6;
        };
        time_gpu("52x attn_qkvg  [8704x6656]", sum_mb([](const MgLayerRefs& L) -> const WeightRef& { return L.qkvg; }), 3, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t N = kQKVG, K = kHidden;
            for (uint32_t l = 0; l < kNumLayers; l++) {
                const WeightRef& W = eng->layers[l].qkvg;
                [enc setComputePipelineState:(W.is_q4 ? eng->pso_q4_gemv_4lpg_nr4 : eng->pso_gemv_4lpg_nr2)];
                [enc setBuffer:eng->buf_core offset:W.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:W.s.offset atIndex:1];
                [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
                [enc setBuffer:eng->buf_qkvg offset:0 atIndex:3];
                [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:4];
                [enc setBytes:&N length:4 atIndex:5]; [enc setBytes:&K length:4 atIndex:6];
                uint32_t tg = W.is_q4 ? ((N + 15u) / 16u) : ((N + 7u) / 8u);
                [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu("52x attn_o     [6656x4096]", sum_mb([](const MgLayerRefs& L) -> const WeightRef& { return L.o_proj; }), 3, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t N = kHidden, K = 4096u;
            for (uint32_t l = 0; l < kNumLayers; l++) {
                const WeightRef& W = eng->layers[l].o_proj;
                [enc setComputePipelineState:(W.is_q4 ? eng->pso_q4_gemv_sk2_4lpg : eng->pso_gemv_sk2_nr2)];
                [enc setBuffer:eng->buf_core offset:W.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:W.s.offset atIndex:1];
                [enc setBuffer:eng->buf_attn_out offset:0 atIndex:2];
                [enc setBuffer:eng->buf_proj_out offset:0 atIndex:3];
                [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:4];
                [enc setBytes:&N length:4 atIndex:5]; [enc setBytes:&K length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u)/4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu("52x mlp_gu+act [39936x6656]", sum_mb([](const MgLayerRefs& L) -> const WeightRef& { return L.mlp_gu; }), 2, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t Np = kInterm, K = kHidden;
            for (uint32_t l = 0; l < kNumLayers; l++) {
                const WeightRef& W = eng->layers[l].mlp_gu;
                [enc setComputePipelineState:(W.is_q4 ? eng->pso_q4_gemv_4lpg_swiglu : eng->pso_gemv_sk2_swiglu)];
                [enc setBuffer:eng->buf_core offset:W.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:W.s.offset atIndex:1];
                [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
                [enc setBuffer:eng->buf_mlp_act offset:0 atIndex:3];
                [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:4];
                [enc setBytes:&Np length:4 atIndex:5]; [enc setBytes:&K length:4 atIndex:6];
                uint32_t tg = W.is_q4 ? ((Np + 7u) / 8u) : ((Np + 1u) / 2u);
                [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu("52x mlp_down   [6656x19968]", sum_mb([](const MgLayerRefs& L) -> const WeightRef& { return L.mlp_down; }), 2, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t N = kHidden, K = kInterm;
            for (uint32_t l = 0; l < kNumLayers; l++) {
                const WeightRef& W = eng->layers[l].mlp_down;
                [enc setComputePipelineState:(W.is_q4 ? eng->pso_q4_gemv_sk2_4lpg : eng->pso_gemv_sk2_nr2)];
                [enc setBuffer:eng->buf_core offset:W.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:W.s.offset atIndex:1];
                [enc setBuffer:eng->buf_mlp_act offset:0 atIndex:2];
                [enc setBuffer:eng->buf_proj_out offset:0 atIndex:3];
                [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:4];
                [enc setBytes:&N length:4 atIndex:5]; [enc setBytes:&K length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u)/4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu("1x  lm_head    [202048x6656]", (double)(eng->w_lm_head.q.nbytes + eng->w_lm_head.s.nbytes) / 1e6, 5, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t N = kVocabSize, K = kHidden;
            const WeightRef& W = eng->w_lm_head;
            [enc setComputePipelineState:(W.is_q4 ? eng->pso_q4_gemv_4lpg_lmhead : eng->pso_gemv_sk2_lm_head)];
            [enc setBuffer:eng->buf_core offset:W.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:W.s.offset atIndex:1];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
            [enc setBuffer:eng->buf_logits offset:0 atIndex:3];
            [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:4];
            [enc setBytes:&N length:4 atIndex:5]; [enc setBytes:&K length:4 atIndex:6];
            uint32_t tg = W.is_q4 ? ((N + 15u) / 16u) : ((N + 3u) / 4u);
            [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
    }
}

int muse_glimmer_has_drafter(const MuseGlimmerEngine* eng) { return eng && eng->df ? 1 : 0; }

// Test hook for verify_dflash.py: prefill n (<= 512) tokens, draft greedily after `anchor` and return the drafter's
// inputs (taps, [n, 5, 6656] FP16) and outputs. Returns 0 on success, -1 without a drafter.
int muse_glimmer_dflash_probe(
    MuseGlimmerEngine* eng, const int* tokens, int n, int anchor, int block,
    uint16_t* taps_f16, int* cand_id, float* cand_val, float* hproj, int* draft, float* conf
) {
    if (!eng || !eng->df || !tokens || n < 1 || n > (int)kMaxBatchPrefill || block < 2 || block > (int)mgdf::kDfMaxBlock) return -1;
    @autoreleasepool {
        mgdf::Drafter& D = *eng->df;
        muse_glimmer_reset(eng);
        forward_chunk(eng, tokens, (uint32_t)n, 0u, true, false, nullptr, nullptr, true);
        eng->seq_pos = (uint32_t)n;
        *(mgdf::DfRound*)D.buf_round.contents = {(uint32_t)n, anchor, 0u, 0u, {}, {}};
        id<MTLCommandBuffer> cb = submit_draft_only(eng, SpecPlan{(uint32_t)block, (uint32_t)block, 1u}, SpecSampling{0.0f, 1.0f, 0});
        [cb waitUntilCompleted];
        D.tree_cur ^= 1u;
        const size_t steps = (size_t)block - 1u;
        if (taps_f16) memcpy(taps_f16, D.buf_taps.contents, (size_t)n * mgdf::kDfTaps * kHidden * sizeof(uint16_t));
        if (cand_id)  memcpy(cand_id, D.buf_cand_id.contents, steps * mgdf::kDfTopDraft * sizeof(int));
        if (cand_val) memcpy(cand_val, D.buf_cand_val.contents, steps * mgdf::kDfTopDraft * sizeof(float));
        if (hproj)    memcpy(hproj, D.buf_hp.contents, (size_t)block * 256u * sizeof(float));
        if (draft)    memcpy(draft, D.tree().tok + 1, steps * sizeof(int));
        if (conf)     memcpy(conf, D.tree().value + 1, steps * sizeof(float));
        muse_glimmer_reset(eng);
        return cb.error ? -2 : 0;
    }
}

// Cost model of speculative decoding: whole passes (mean and best of `iters`) and the GEMMs of one verification pass
// in short command buffers, whose best-of-N is close to an idle GPU even when other processes share it.
void muse_glimmer_profile_spec(MuseGlimmerEngine* eng, int iters) {
    if (!eng) return;
    @autoreleasepool {
        iters = std::max(iters, 1);
        auto run = [&](int reps, void (^body)(id<MTLComputeCommandEncoder>)) {
            double best = 1e9, sum = 0.0;
            for (int i = 0; i < iters; i++) {
                id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int r = 0; r < reps; r++) { body(enc); barrier(enc); }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
                best = std::min(best, ms); sum += ms;
            }
            return std::make_pair(best, sum / iters);
        };
        const int prompt[17] = {200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 200008, 200022, 1502, 200023, 19873, 200008, 200022};
        muse_glimmer_reset(eng);
        muse_glimmer_prefill(eng, prompt, 17);
        int* tin = (int*)eng->buf_token_in.contents;
        for (int i = 0; i < 16; i++) tin[i] = prompt[i];
        printf("\n=== %s (%s) speculative cost model, best / mean of %d ===\n", eng->model_display_name.c_str(), eng->quant_desc.c_str(), iters);
        for (uint32_t M : {1u, 4u, 8u, 16u}) {
            struct Part { const char* name; uint32_t N, K, ep; };
            double total = 0.0;
            printf("  M=%-2u GEMM best ms          :", M);
            for (int part = 0; part < 5; part++) {
                auto r = run(part == 4 ? 1 : 4, ^(id<MTLComputeCommandEncoder> enc) {
                    static uint32_t l = 0; l = (l + 1u) % kNumLayers; // cold weights every time
                    const MgLayerRefs& L = eng->layers[l];
                    if (part == 0) encode_gemm_batched(eng, enc, as_mat(eng, L.qkvg), eng->buf_H_norm, 0, eng->buf_qkvg, 0, eng->buf_mlp_act, M, kQKVG, kHidden, 0u);
                    if (part == 1) encode_gemm_batched(eng, enc, as_mat(eng, L.o_proj), eng->buf_attn_out, 0, eng->buf_proj_out, 0, eng->buf_mlp_act, M, kHidden, 4096u, 0u);
                    if (part == 2) encode_gemm_batched(eng, enc, as_mat(eng, L.mlp_gu), eng->buf_H_norm, 0, eng->buf_proj_out, 0, eng->buf_mlp_act, M, kInterm * 2u, kHidden, 1u);
                    if (part == 3) encode_gemm_batched(eng, enc, as_mat(eng, L.mlp_down), eng->buf_mlp_act, 0, eng->buf_proj_out, 0, eng->buf_mlp_act, M, kHidden, kInterm, 0u);
                    if (part == 4) encode_gemm_batched(eng, enc, as_mat(eng, eng->w_lm_head), eng->buf_H_norm, 0, eng->buf_logits, 0, eng->buf_mlp_act, M, kVocabSize, kHidden, 2u);
                });
                static const char* names[5] = {"qkvg", "o", "gu", "down", "head"};
                printf(" %s %.3f", names[part], r.first);
                total += r.first * (part == 4 ? 1 : (int)kNumLayers);
            }
            printf(" | 52 layers + head = %.1f ms\n", total);
        }
        for (uint32_t pos : {128u, 2040u, 8000u}) {
            if (!mg_ensure_kv_capacity(eng, pos + 16u)) break;
            for (uint32_t M : {4u, 8u}) {
                static uint32_t layer_it = 0;
                auto next = [] { return layer_it = (layer_it + 1u) % kNumLayers; };
                auto prep = run(8, ^(id<MTLComputeCommandEncoder> enc) { encode_qkv_prep(eng, enc, next(), M, pos); });
                auto old_ = run(8, ^(id<MTLComputeCommandEncoder> enc) { encode_batched_attn(eng, enc, next(), M, pos, false); });
                auto new_ = run(8, ^(id<MTLComputeCommandEncoder> enc) { encode_batched_attn(eng, enc, next(), M, pos, true); });
                printf("  context %-5u M=%-2u, 52 layers: qkv prep %.2f  attention per-head %.2f  attention MMA %.2f ms\n",
                       pos, M, prep.first * kNumLayers, old_.first * kNumLayers, new_.first * kNumLayers);
            }
        }
        // Whole passes, interleaved so that load from other processes hits every row alike
        typedef void (^Body)(id<MTLComputeCommandEncoder>);
        std::vector<std::pair<std::string, Body>> passes;
        passes.push_back({"M=1 decode pass", ^(id<MTLComputeCommandEncoder> enc) { encode_m1_forward(eng, enc, eng->buf_zero_ctrl, 17, 0); }});
        for (uint32_t M : {1u, 4u, 8u, 12u, 16u}) {
            passes.push_back({"verify pass M=" + std::to_string(M), ^(id<MTLComputeCommandEncoder> enc) { encode_forward(eng, enc, M, 17, true, true, false, false); }});
        }
        if (eng->df) {
            *(mgdf::DfRound*)eng->df->buf_round.contents = {17u, 200022, 0u, 0u, {}, {}};
            passes.push_back({"drafter context M=8", ^(id<MTLComputeCommandEncoder> enc) { encode_drafter_projection(eng, enc, 8); barrier(enc); mgdf::encode_context_store(*eng->df, enc, eng->buf_inv_freq, 8, 17, false); }});
            for (uint32_t B : {8u, 16u}) {
                passes.push_back({"draft block B=" + std::to_string(B) + " " + eng->df->quant, ^(id<MTLComputeCommandEncoder> enc) {
                    encode_draft_step(eng, enc, eng->df->tree_cur ^ 1u, SpecPlan{B, B, 16u}, SpecSampling{0.0f, 1.0f, 0});
                }});
            }
        }
        std::vector<std::vector<double>> t(passes.size());
        for (int i = 0; i < iters; i++) {
            for (size_t k = 0; k < passes.size(); k++) {
                id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                passes[k].second(enc);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                t[k].push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
            }
        }
        printf("  %-26s   best  median   (interleaved)\n", "pass, ms");
        for (size_t k = 0; k < passes.size(); k++) {
            std::sort(t[k].begin(), t[k].end());
            printf("  %-26s %7.2f %7.2f\n", passes[k].first.c_str(), t[k][0], t[k][t[k].size() / 2]);
        }
        fflush(stdout);
        muse_glimmer_reset(eng);
    }
}

// ============================================================================
// LOM Unified Multi-Model Backend Adapter (engine/muse_glimmer -> LomBackendOps)
// ============================================================================

static int mg_be_probe_model_dir(const char* model_dir) {
    if (!model_dir || !model_dir[0]) return 0;
    @autoreleasepool {
        NSString* dir = [NSString stringWithUTF8String:model_dir];
        NSString* mpath = [dir stringByAppendingPathComponent:@"manifest.json"];
        NSData* data = [NSData dataWithContentsOfFile:mpath];
        if (!data) return 0;
        NSDictionary* json = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![json isKindOfClass:[NSDictionary class]]) return 0;
        NSString* arch = json[@"arch"];
        if ([arch isKindOfClass:[NSString class]] && arch.length > 0) {
            return ([arch caseInsensitiveCompare:@"muse_glimmer"] == NSOrderedSame) ? 1 : 0;
        }
        return 0;
    }
}

static int mg_be_probe_vision_available(const char* model_dir) {
    return resolve_vision_bin(model_dir, nullptr).empty() ? 0 : 1;
}

static void mg_be_get_default_info(LomModelInfo* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    snprintf(out->arch, sizeof(out->arch), "muse_glimmer");
    snprintf(out->display_name, sizeof(out->display_name), "Muse-Glimmer-1.5-30B");
    snprintf(out->quant_desc, sizeof(out->quant_desc), "Q8_g64 Lossless");
    snprintf(out->default_shader, sizeof(out->default_shader), "muse_glimmer_kernels.metal");
    out->capabilities = LOM_CAP_VISION | LOM_CAP_REASONING_EFFORT | LOM_CAP_MTP |
                        LOM_CAP_STATE_SNAPSHOT | LOM_CAP_BENCHMARK;
    out->hidden_size             = (int32_t)kHidden;
    out->vocab_size              = (int32_t)kVocabSize;
    out->max_context_default     = (int32_t)kMuseGlimmerMaxContext;
    out->max_context_limit       = (int32_t)kMuseGlimmerMaxContext;
    out->vision_patch_size       = 14;
    out->active_bytes_per_tok_gb = 27.343;
}

static void mg_be_get_info(const void* impl, LomModelInfo* out) {
    mg_be_get_default_info(out);
    if (impl && out) {
        const auto* eng = (const MuseGlimmerEngine*)impl;
        if (!eng->model_display_name.empty()) {
            snprintf(out->display_name, sizeof(out->display_name), "%s", eng->model_display_name.c_str());
        }
        if (!eng->quant_desc.empty()) {
            snprintf(out->quant_desc, sizeof(out->quant_desc), "%s", eng->quant_desc.c_str());
        }
        if (eng->max_seq > 0) out->max_context_default = (int32_t)eng->max_seq;
        if (eng->model_max_pos > 0) out->max_context_limit = (int32_t)eng->model_max_pos;
        if (eng->active_bytes_per_tok_gb > 0.0) out->active_bytes_per_tok_gb = eng->active_bytes_per_tok_gb;
        if (eng->df) out->capabilities |= LOM_CAP_DRAFT_MODEL;
    }
}

static void* mg_be_create(
    const char* model_dir, const char* shader_path, int max_seq_len,
    const char* cache_dir, int warm_weights,
    LomProgressCallback progress_cb, void* progress_ctx
) {
    return (void*)muse_glimmer_create_ex(model_dir, shader_path, max_seq_len, cache_dir, warm_weights, progress_cb, progress_ctx);
}

static void mg_be_destroy(void* impl) { muse_glimmer_destroy((MuseGlimmerEngine*)impl); }
static void mg_be_reset(void* impl)   { muse_glimmer_reset((MuseGlimmerEngine*)impl); }
static const float* mg_be_prefill(void* impl, const int* t, int n) { return muse_glimmer_prefill((MuseGlimmerEngine*)impl, t, n); }
static const float* mg_be_decode_one(void* impl, int t)            { return muse_glimmer_decode_one((MuseGlimmerEngine*)impl, t); }

static int mg_be_generate_stream_mm(
    void* impl, const int* p, int np, const LomVisionSpan* vs, int nvs,
    int max_new, float temp, float top_p, int top_k, uint64_t seed, int mtp_k,
    const int* stops, int n_stops, volatile uint32_t* cflag,
    LomTokenCallback cb, void* ctx, LomStreamStats* stats
) {
    return muse_glimmer_generate_stream_mm(
        (MuseGlimmerEngine*)impl, p, np, vs, nvs, max_new, temp, top_p, top_k, seed, mtp_k,
        stops, n_stops, cflag, cb, ctx, stats
    );
}

static int  mg_be_save_state(void* impl, int s)        { return muse_glimmer_save_state((MuseGlimmerEngine*)impl, s); }
static int  mg_be_restore_state(void* impl, int s)     { return muse_glimmer_restore_state((MuseGlimmerEngine*)impl, s); }
static int  mg_be_clear_state_slot(void* impl, int s)  { return muse_glimmer_clear_state_slot((MuseGlimmerEngine*)impl, s); }
static void mg_be_request_cancel(void* impl)           { muse_glimmer_request_cancel((MuseGlimmerEngine*)impl); }
static void mg_be_clear_cancel(void* impl)             { muse_glimmer_clear_cancel((MuseGlimmerEngine*)impl); }
static int  mg_be_load_vision(void* impl, const char* p) { return muse_glimmer_load_vision((MuseGlimmerEngine*)impl, p); }
static int  mg_be_has_vision(const void* impl)         { return muse_glimmer_has_vision((const MuseGlimmerEngine*)impl); }
static int  mg_be_encode_image(void* impl, const LomImageInput* img, int* gh, int* gw, float* out, int cap) {
    return muse_glimmer_encode_image((MuseGlimmerEngine*)impl, img, gh, gw, out, cap);
}
static int      mg_be_get_seq_pos(const void* impl)               { return muse_glimmer_get_seq_pos((const MuseGlimmerEngine*)impl); }
static int      mg_be_get_max_seq(const void* impl)               { return muse_glimmer_get_max_seq((const MuseGlimmerEngine*)impl); }
static uint64_t mg_be_get_gpu_alloc(const void* impl)             { return muse_glimmer_get_gpu_allocated_bytes((const MuseGlimmerEngine*)impl); }
static uint64_t mg_be_get_gpu_max(const void* impl)               { return muse_glimmer_get_gpu_recommended_max_bytes((const MuseGlimmerEngine*)impl); }
static void     mg_be_get_device_name(const void* impl, char* b, int n) { muse_glimmer_get_device_name((const MuseGlimmerEngine*)impl, b, n); }
static void     mg_be_run_quick_bench(void* impl, int nw, int ni, LomBenchResult* r) { muse_glimmer_run_quick_bench((MuseGlimmerEngine*)impl, nw, ni, r); }

const LomBackendOps* lom_muse_glimmer_backend(void) {
    static const LomBackendOps kOps = {
        /* arch */                         "muse_glimmer",
        /* default_shader */               "muse_glimmer_kernels.metal",
        /* probe_model_dir */              mg_be_probe_model_dir,
        /* probe_vision_available */       mg_be_probe_vision_available,
        /* get_default_info */             mg_be_get_default_info,
        /* vision_calc_grid */             muse_glimmer_vision_calc_grid,
        /* create */                       mg_be_create,
        /* destroy */                      mg_be_destroy,
        /* reset */                        mg_be_reset,
        /* get_info */                     mg_be_get_info,
        /* prefill */                      mg_be_prefill,
        /* decode_one */                   mg_be_decode_one,
        /* generate_stream_mm */           mg_be_generate_stream_mm,
        /* save_state */                   mg_be_save_state,
        /* restore_state */                mg_be_restore_state,
        /* clear_state_slot */             mg_be_clear_state_slot,
        /* request_cancel */               mg_be_request_cancel,
        /* clear_cancel */                 mg_be_clear_cancel,
        /* load_vision */                  mg_be_load_vision,
        /* has_vision */                   mg_be_has_vision,
        /* encode_image */                 mg_be_encode_image,
        /* get_seq_pos */                  mg_be_get_seq_pos,
        /* get_max_seq */                  mg_be_get_max_seq,
        /* get_gpu_allocated_bytes */      mg_be_get_gpu_alloc,
        /* get_gpu_recommended_max_bytes */mg_be_get_gpu_max,
        /* get_device_name */              mg_be_get_device_name,
        /* run_quick_bench */              mg_be_run_quick_bench,
    };
    return &kOps;
}

} // extern "C"

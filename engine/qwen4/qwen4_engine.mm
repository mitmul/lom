#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qwen4_api.h"
#include "qwen4_vision.h"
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
#include <thread>
#include <unistd.h>
#include <vector>

static double now_sec(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

static constexpr uint32_t kNumLayers           = 40;
static constexpr uint32_t kNumFullAttnLayers   = 10;
[[maybe_unused]] static constexpr uint32_t kHidden   = 2048;
[[maybe_unused]] static constexpr uint32_t kHcCount  = 4;
[[maybe_unused]] static constexpr uint32_t kHcHidden = 8192;
static constexpr uint32_t kVocabSize           = 248320;
static constexpr int      kEosPleId            = 248044;
static constexpr uint32_t kMaxBatchPrefill     = 512;
static constexpr uint32_t kMaxMtpK             = 6;
static constexpr size_t   kDnStateBytes        = 2; // BF16 DeltaNet state storage (8-bit FP32 exp, 2x less BW!)
static constexpr uint32_t kQwen4MaxContext     = 1048576u; // Official Qwen4-35B-A3B 1M native context limit!
static constexpr uint32_t kQwen4InitialKvCap   = 16384u;   // Dynamic KV starts at 16K (~342 MB), grows 2x on demand!
static constexpr uint32_t kIdxRawRingLen       = 1024u;    // Fixed 1024-slot ring buffer (512 KB/layer vs 5.37 GB @ 1M!)
static constexpr uint32_t kIdxRawRingMask      = kIdxRawRingLen - 1u;
static constexpr size_t   kMaxIdxScoreBufBytes = 64ULL << 20; // Bounded 64 MB scratch for >16K QSA top-k scoring

struct TensorRef {
    size_t offset = 0;
    size_t nbytes = 0;
};

struct Q4Ref {
    TensorRef q;
    TensorRef sb;
};

struct HCRefs {
    TensorRef norm;
    Q4Ref     down;
    Q4Ref     up;
    TensorRef inject;
};

struct LayerRefs {
    bool is_full_attn = false;
    int  lin_idx  = -1;
    int  full_idx = -1;

    HCRefs attn_hc;
    Q4Ref     lin_qkvz;
    TensorRef lin_ab;
    TensorRef lin_conv;
    TensorRef lin_neg_exp_A;
    TensorRef lin_dt_bias;
    TensorRef lin_norm;
    Q4Ref     lin_out;

    Q4Ref     attn_qkv_idx;
    TensorRef attn_q_norm;
    TensorRef attn_k_norm;
    TensorRef attn_idx_q_norm;
    TensorRef attn_idx_k_norm;
    Q4Ref     attn_o;

    HCRefs    mlp_hc;
    TensorRef moe_router;
    Q4Ref     moe_gate_up;
    Q4Ref     moe_down;
};

struct SavedState {
    bool valid = false;
    uint32_t seq_pos = 0;
    uint32_t mtp_pos = 0;
    int32_t  mrope_delta = 0;
    bool     use_mrope_active = false;
    std::vector<uint32_t> pos_thw; // [seq_pos * 4]
    std::vector<int> token_hist;
    std::vector<uint8_t> deltanet_S;
    std::vector<uint8_t> deltanet_conv;
    std::vector<uint8_t> ple_conv;
    std::vector<uint8_t> kv_k;
    std::vector<uint8_t> kv_v;
    std::vector<uint8_t> idx_k_raw;
    std::vector<uint8_t> idx_k_comp;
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

struct MtpFilterMetaHost {
    int32_t  argmax_id;
    float    max_logit;
    float    sum_all;
    float    sum_hi;
    uint32_t cand_cnt;
    uint32_t pad0, pad1, pad2;
};

static constexpr int kNumSavedSlots = 4;

struct Qwen4Engine {
    id<MTLDevice>       dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary>      lib = nil;
    id<MTLResidencySet> residency_set = nil;

    // Pipelines
    id<MTLComputePipelineState> pso_embed_hc_init = nil;
    id<MTLComputePipelineState> pso_embed_hc_init_mm = nil;
    id<MTLComputePipelineState> pso_qsa_prep_mrope = nil;
    id<MTLComputePipelineState> pso_qsa_comp_mrope = nil;
    id<MTLComputePipelineState> pso_ple_gate_norm = nil;
    id<MTLComputePipelineState> pso_ple_conv_add = nil;
    id<MTLComputePipelineState> pso_hc_norm_only = nil;
    id<MTLComputePipelineState> pso_hc_down_m1 = nil;
    id<MTLComputePipelineState> pso_hc_down_m2 = nil;
    id<MTLComputePipelineState> pso_hc_down_small = nil;
    id<MTLComputePipelineState> pso_hc_inject_small = nil;
    id<MTLComputePipelineState> pso_hc_norm_inj = nil;
    id<MTLComputePipelineState> pso_hc_inj_fin = nil;
    id<MTLComputePipelineState> pso_silu_div4 = nil;
    id<MTLComputePipelineState> pso_hc_up_m1 = nil;
    id<MTLComputePipelineState> pso_hc_up_m2 = nil;
    id<MTLComputePipelineState> pso_hc_up_sig_prefill = nil;
    id<MTLComputePipelineState> pso_hc_up_mix = nil;
    id<MTLComputePipelineState> pso_hc_inj_add = nil;
    id<MTLComputePipelineState> pso_gemv_fm64_nr4 = nil;
    id<MTLComputePipelineState> pso_gemv_fm64_nr2 = nil;
    id<MTLComputePipelineState> pso_gemv_nr2 = nil;
    id<MTLComputePipelineState> pso_gemv_nr4 = nil;
    id<MTLComputePipelineState> pso_out_proj_sk2_fm64_hc = nil;
    id<MTLComputePipelineState> pso_gemv_nr4_hc = nil;
    id<MTLComputePipelineState> pso_gemv_uonce_nr4_m2 = nil;
    id<MTLComputePipelineState> pso_gemv_uonce_nr2_m3 = nil;
    id<MTLComputePipelineState> pso_out_proj_sk4_m2_hc = nil;
    id<MTLComputePipelineState> pso_out_proj_sk4_m3_hc = nil;
    id<MTLComputePipelineState> pso_gemv_m2 = nil;
    id<MTLComputePipelineState> pso_gemv_nr4_m2 = nil;
    id<MTLComputePipelineState> pso_gemv_m2_hc = nil;
    id<MTLComputePipelineState> pso_gemv_batch_small = nil;
    id<MTLComputePipelineState> pso_gemv_batch_small_hc = nil;
    id<MTLComputePipelineState> pso_gemm_prefill = nil;
    id<MTLComputePipelineState> pso_lin_ab_m1_sk4 = nil;
    id<MTLComputePipelineState> pso_lin_ab = nil;
    id<MTLComputePipelineState> pso_dn_conv = nil;
    id<MTLComputePipelineState> pso_dn_conv_step_m1 = nil;
    id<MTLComputePipelineState> pso_dn_step = nil;
    id<MTLComputePipelineState> pso_dn_norm = nil;
    id<MTLComputePipelineState> pso_qsa_prep = nil;
    id<MTLComputePipelineState> pso_qsa_comp = nil;
    id<MTLComputePipelineState> pso_qsa_topk = nil;
    id<MTLComputePipelineState> pso_qsa_score_long = nil;
    id<MTLComputePipelineState> pso_qsa_select_long = nil;
    id<MTLComputePipelineState> pso_qsa_attn = nil;
    id<MTLComputePipelineState> pso_qsa_splitkv = nil;
    id<MTLComputePipelineState> pso_qsa_reduce = nil;
    id<MTLComputePipelineState> pso_moe_router_m1 = nil;
    id<MTLComputePipelineState> pso_moe_router_sk4_m1 = nil;
    id<MTLComputePipelineState> pso_moe_router_sk4_m2 = nil;
    id<MTLComputePipelineState> pso_moe_router_logits = nil;
    id<MTLComputePipelineState> pso_moe_router_topk = nil;
    id<MTLComputePipelineState> pso_moe_topk_dedup_small = nil;
    id<MTLComputePipelineState> pso_moe_shared_gu_m1 = nil;
    id<MTLComputePipelineState> pso_moe_shared_gu_m2 = nil;
    id<MTLComputePipelineState> pso_moe_gu_m1 = nil;
    id<MTLComputePipelineState> pso_moe_gu_np2_m1 = nil;
    id<MTLComputePipelineState> pso_moe_dn_m1 = nil;
    id<MTLComputePipelineState> pso_moe_dedup_build = nil;
    id<MTLComputePipelineState> pso_moe_gu_dedup = nil;
    id<MTLComputePipelineState> pso_moe_dn_dedup = nil;
    id<MTLComputePipelineState> pso_moe_gu_dedup_m2 = nil;
    id<MTLComputePipelineState> pso_moe_dn_dedup_m2 = nil;
    id<MTLComputePipelineState> pso_moe_prefill_gu = nil;
    id<MTLComputePipelineState> pso_moe_prefill_dn = nil;
    id<MTLComputePipelineState> pso_moe_prefill_red = nil;
    id<MTLComputePipelineState> pso_mtp_prep = nil;
    id<MTLComputePipelineState> pso_mtp_combine = nil;

    // Zero-bubble pipelined decode + GPU PLE + GPU sampling pipelines
    id<MTLComputePipelineState> pso_ple_lookup_q4 = nil;
    id<MTLComputePipelineState> pso_ple_conv_add_m1_pipe = nil;
    id<MTLComputePipelineState> pso_dn_conv_step_m1_pipe = nil;
    id<MTLComputePipelineState> pso_dn_conv_step_fused_1tg_m1_pipe = nil;
    id<MTLComputePipelineState> pso_dn_conv_step_fused_1tg_m2_snap = nil;
    id<MTLComputePipelineState> pso_qsa_prep_m1_pipe = nil;
    id<MTLComputePipelineState> pso_qsa_comp_pipe = nil;
    id<MTLComputePipelineState> pso_gpu_argmax_p1 = nil;
    id<MTLComputePipelineState> pso_gpu_argmax_p2 = nil;
    id<MTLComputePipelineState> pso_gpu_sample_max_p1 = nil;
    id<MTLComputePipelineState> pso_gpu_sample_max_p2 = nil;
    id<MTLComputePipelineState> pso_gpu_sample_filt_p1 = nil;
    id<MTLComputePipelineState> pso_gpu_sample_fin = nil;
    id<MTLComputePipelineState> pso_mtp_argmax_p1 = nil;
    id<MTLComputePipelineState> pso_mtp_argmax_p2 = nil;
    id<MTLComputePipelineState> pso_mtp_filter_p1 = nil;
    id<MTLComputePipelineState> pso_mtp_filter_p2 = nil;

    // Mapped weight buffers
    void*  core_mmap = nullptr;
    size_t core_size = 0;
    int    core_fd   = -1;
    id<MTLBuffer> buf_core = nil;

    void*  ple_mmap = nullptr;
    size_t ple_size = 0;
    int    ple_fd   = -1;
    bool   ple_is_q4 = false;
    id<MTLBuffer> buf_ple = nil; // Zero-copy GPU view of Q4 PLE (10.56 GB) for zero-bubble pipelining!
    int64_t ple_mult[3] = {0};
    int64_t ple_offs[16] = {0};
    int64_t ple_vs[16] = {0};

    // Last-step perf counters (for benchmarking)
    double last_ple_sec = 0.0;
    double last_enc_sec = 0.0;
    double last_gpu_sec = 0.0;

    // Weight offsets
    TensorRef w_embed;
    Q4Ref     w_lm_head;
    HCRefs    w_final_hc;
    TensorRef w_ple_mult, w_ple_offs, w_ple_vs;
    Q4Ref     w_ple_key, w_ple_val;
    TensorRef w_ple_nk, w_ple_nq, w_ple_nc, w_ple_conv;
    LayerRefs layers[kNumLayers];

    TensorRef w_mtp_enorm, w_mtp_hnorm;
    Q4Ref     w_mtp_eproj, w_mtp_hproj;
    LayerRefs mtp_layer;
    HCRefs    w_mtp_final_hc;
    TensorRef w_ple_q, w_ple_s;

    // Runtime state
    uint32_t max_seq              = 16384;
    uint32_t kv_cap               = 0;     // Dynamic allocated KV capacity (starts at min(max_seq, 16384), doubles on demand!)
    uint32_t mtp_kv_cap           = 0;     // Lazy dynamic MTP KV capacity (0 bytes until MTP is actually used!)
    size_t   idx_scores_cap_bytes = 0;
    uint32_t seq_pos              = 0;
    uint32_t mtp_pos              = 0;

    id<MTLBuffer> buf_token_hist   = nil;
    id<MTLBuffer> buf_token_in     = nil;
    id<MTLBuffer> buf_dn_S         = nil; // FP16: 30 MB!
    id<MTLBuffer> buf_dn_conv      = nil;
    id<MTLBuffer> buf_dn_conv_alt  = nil; // Double-buffer for race-free fused conv+DN!
    id<MTLBuffer> buf_dn_S_snap    = nil; // FP16: 210 MB!
    id<MTLBuffer> buf_dn_conv_snap = nil;
    id<MTLBuffer> buf_ple_conv     = nil;
    id<MTLBuffer> buf_ple_conv_bak = nil;

    // Per-layer QSA KV caches (avoids 10+ GB monolithic buffer overflow & supports seamless 1M growth!)
    id<MTLBuffer> buf_kv_k[kNumFullAttnLayers]       = {};
    id<MTLBuffer> buf_kv_v[kNumFullAttnLayers]       = {};
    id<MTLBuffer> buf_idx_k_raw[kNumFullAttnLayers]  = {}; // Fixed 1024-slot ring [1024, 128] FP32
    id<MTLBuffer> buf_idx_k_comp[kNumFullAttnLayers] = {}; // Dynamic [kv_cap / 4, 128] FP16
    id<MTLBuffer> buf_idx_scores                     = nil; // Lazy scratch for complete_groups > 4096
    id<MTLBuffer> buf_qsa_part_m = nil;
    id<MTLBuffer> buf_qsa_part_l = nil;
    id<MTLBuffer> buf_qsa_part_o = nil;

    id<MTLBuffer> buf_mtp_k          = nil;
    id<MTLBuffer> buf_mtp_v          = nil;
    id<MTLBuffer> buf_mtp_idx_k_raw  = nil;
    id<MTLBuffer> buf_mtp_idx_k_comp = nil;

    // Scratch buffers
    id<MTLBuffer> buf_H          = nil;
    id<MTLBuffer> buf_H_norm     = nil;
    id<MTLBuffer> buf_hc_mid_f32 = nil; // for prefill hc_down GEMM
    id<MTLBuffer> buf_hc_mid     = nil;
    id<MTLBuffer> buf_mixed      = nil;
    id<MTLBuffer> buf_inj_part   = nil;
    id<MTLBuffer> buf_inj_w      = nil;
    id<MTLBuffer> buf_qkvz       = nil;
    id<MTLBuffer> buf_ab         = nil;
    id<MTLBuffer> buf_qkv_act    = nil;
    id<MTLBuffer> buf_dn_raw_out = nil;
    id<MTLBuffer> buf_core_out   = nil;
    id<MTLBuffer> buf_proj_out   = nil;
    id<MTLBuffer> buf_q          = nil;
    id<MTLBuffer> buf_gate       = nil;
    id<MTLBuffer> buf_idx_q      = nil;
    id<MTLBuffer> buf_topk_grp   = nil;
    id<MTLBuffer> buf_ple_emb    = nil;
    id<MTLBuffer> buf_ple_gv     = nil;
    id<MTLBuffer> buf_ple_gvn    = nil;
    id<MTLBuffer> buf_r_logits   = nil;
    id<MTLBuffer> buf_top_ids    = nil;
    id<MTLBuffer> buf_top_w      = nil;
    id<MTLBuffer> buf_moe_mid    = nil;
    id<MTLBuffer> buf_moe_slot   = nil;
    id<MTLBuffer> buf_sorted_tok = nil;
    id<MTLBuffer> buf_sorted_sl  = nil;
    id<MTLBuffer> buf_moe_tiles  = nil;
    id<MTLBuffer> buf_dedup_grp  = nil;
    id<MTLBuffer> buf_ind_gu     = nil;
    id<MTLBuffer> buf_ind_dn     = nil;
    id<MTLBuffer> buf_logits     = nil;

    id<MTLBuffer> buf_mtp_prev_H = nil;
    id<MTLBuffer> buf_mtp_H      = nil;
    id<MTLBuffer> buf_mtp_enorm  = nil;
    id<MTLBuffer> buf_mtp_hnorm  = nil;
    id<MTLBuffer> buf_mtp_eproj  = nil;
    id<MTLBuffer> buf_mtp_hproj  = nil;
    id<MTLBuffer> buf_mtp_tok    = nil;

    // Zero-bubble pipelined decode & GPU sampling buffers
    id<MTLBuffer> buf_decode_ctrl = nil;
    id<MTLBuffer> buf_step_res    = nil;
    id<MTLBuffer> buf_cancel_flag = nil;
    id<MTLBuffer> buf_samp_part_v = nil;
    id<MTLBuffer> buf_samp_part_i = nil;
    id<MTLBuffer> buf_samp_part_h = nil;
    id<MTLBuffer> buf_samp_cand_p = nil;
    id<MTLBuffer> buf_samp_cand_i = nil;
    id<MTLBuffer> buf_mtp_meta    = nil;
    id<MTLBuffer> buf_zero_ctrl   = nil;

    // Multimodal / Vision state (zero overhead on text-only decode!)
    std::string          model_dir_str;
    Qwen4VisionEncoder*  vision           = nullptr;
    int32_t              mrope_delta      = 0;
    bool                 use_mrope_active = false;
    id<MTLBuffer>        buf_pos_thw      = nil; // [max_seq] uint4
    id<MTLBuffer>        buf_vis_embeds   = nil; // [kMaxBatchPrefill, 2048] float
    id<MTLBuffer>        buf_vis_mask     = nil; // [kMaxBatchPrefill] uint8_t

    SavedState saved_states[kNumSavedSlots];
};

static uint64_t fnv1a_64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = seed;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static id<MTLComputePipelineState> make_pso(
    id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name,
    id<MTLBinaryArchive> archive = nil, bool record_to_archive = false
) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { fprintf(stderr, "Missing Metal function: %s\n", name.UTF8String); exit(1); }
    NSError* err = nil;
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    if (archive) {
        if (record_to_archive) {
            [archive addComputePipelineFunctionsWithDescriptor:desc error:nil];
        } else {
            desc.binaryArchives = @[archive];
        }
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&err];
    if (!pso) { fprintf(stderr, "Pipeline error for %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String); exit(1); }
    return pso;
}

static TensorRef get_ref(NSDictionary* dict, NSString* key) {
    NSDictionary* e = dict[key];
    if (!e) { fprintf(stderr, "Missing manifest key: %s\n", key.UTF8String); exit(1); }
    return {[e[@"offset"] unsignedLongLongValue], [e[@"nbytes"] unsignedLongLongValue]};
}
static Q4Ref get_q4(NSDictionary* dict, NSString* p) {
    return {get_ref(dict, [p stringByAppendingString:@".q"]), get_ref(dict, [p stringByAppendingString:@".sb"])};
}
static HCRefs get_hc(NSDictionary* dict, NSString* p, bool uc) {
    HCRefs hc;
    hc.norm = get_ref(dict, [p stringByAppendingString:@".norm"]);
    hc.down = get_q4(dict, [p stringByAppendingString:@".down"]);
    hc.up   = get_q4(dict, [p stringByAppendingString:@".up"]);
    if (uc) hc.inject = get_ref(dict, [p stringByAppendingString:@".inject"]);
    return hc;
}

static inline void barrier(id<MTLComputeCommandEncoder> enc) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void compute_ple_emb_cpu(Qwen4Engine* eng, uint32_t pos_start, uint32_t M) {
    const int*    hist  = (const int*)eng->buf_token_hist.contents;
    const __fp16* ple_s = (const __fp16*)((const uint8_t*)eng->ple_mmap + eng->w_ple_s.offset);
    __fp16*       out   = (__fp16*)eng->buf_ple_emb.contents;

    const uint64_t m0 = (uint64_t)eng->ple_mult[0];
    const uint64_t m1 = (uint64_t)eng->ple_mult[1];
    const uint64_t m2 = (uint64_t)eng->ple_mult[2];

    if (eng->ple_is_q4) {
        const uint8_t* ple_q4 = (const uint8_t*)eng->ple_mmap + eng->w_ple_q.offset;
        for (uint32_t t = 0; t < M; t++) {
            uint32_t p = pos_start + t + 2u;
            uint64_t t0   = (uint64_t)(int64_t)hist[p];
            int64_t  raw1 = (int64_t)hist[p - 1u];
            int64_t  raw2 = (int64_t)hist[p - 2u];
            uint64_t t1   = (uint64_t)raw1;
            uint64_t t2   = (uint64_t)((raw1 == (int64_t)kEosPleId) ? (int64_t)kEosPleId : raw2);

            uint64_t mix2 = (t0 * m0) ^ (t1 * m1);
            uint64_t mix3 = mix2 ^ (t2 * m2);

            __fp16* dst_t = out + (size_t)t * 2048u;
            for (uint32_t h = 0; h < 16u; h++) {
                int64_t mixed = (int64_t)((h < 8u) ? mix2 : mix3);
                int64_t vs = eng->ple_vs[h];
                int64_t rem = mixed % vs;
                if (rem < 0) rem += vs;
                size_t row = (size_t)(rem + eng->ple_offs[h]);
                float sc = (float)ple_s[row];
                const uint8_t* qp = ple_q4 + row * 64u;
                __fp16* dp = dst_t + h * 128u;
                for (uint32_t b = 0; b < 64u; b++) {
                    uint8_t byte = qp[b];
                    dp[b * 2u + 0u] = (__fp16)(((float)(byte & 0xFu) - 7.5f) * sc);
                    dp[b * 2u + 1u] = (__fp16)(((float)(byte >> 4)   - 7.5f) * sc);
                }
            }
        }
    } else {
        const int8_t* ple_q8 = (const int8_t*)eng->ple_mmap + eng->w_ple_q.offset;
        for (uint32_t t = 0; t < M; t++) {
            uint32_t p = pos_start + t + 2u;
            uint64_t t0   = (uint64_t)(int64_t)hist[p];
            int64_t  raw1 = (int64_t)hist[p - 1u];
            int64_t  raw2 = (int64_t)hist[p - 2u];
            uint64_t t1   = (uint64_t)raw1;
            uint64_t t2   = (uint64_t)((raw1 == (int64_t)kEosPleId) ? (int64_t)kEosPleId : raw2);

            uint64_t mix2 = (t0 * m0) ^ (t1 * m1);
            uint64_t mix3 = mix2 ^ (t2 * m2);

            __fp16* dst_t = out + (size_t)t * 2048u;
            for (uint32_t h = 0; h < 16u; h++) {
                int64_t mixed = (int64_t)((h < 8u) ? mix2 : mix3);
                int64_t vs = eng->ple_vs[h];
                int64_t rem = mixed % vs;
                if (rem < 0) rem += vs;
                size_t row = (size_t)(rem + eng->ple_offs[h]);
                float sc = (float)ple_s[row];
                const int8_t* qp = ple_q8 + row * 128u;
                __fp16* dp = dst_t + h * 128u;
                for (uint32_t d = 0; d < 128u; d++) {
                    dp[d] = (__fp16)((float)qp[d] * sc);
                }
            }
        }
    }
}

// ============================================================================
// Encoding Helpers (inside MTLDispatchTypeConcurrent encoder!)
// ============================================================================

static void encode_q4_linear(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc,
    const Q4Ref& w, id<MTLBuffer> x, size_t x_off, id<MTLBuffer> y, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K
) {
    if (M == 1) {
        if (K == 2048u && (N & 3u) == 0u) {
            // ZERO-LOOP 64w/lane NR=4, NSG=2 -> 372+ GB/s on lm_head, 330+ GB/s on lin_qkvz!
            [enc setComputePipelineState:eng->pso_gemv_fm64_nr4];
            [enc setBuffer:eng->buf_core offset:w.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:w.sb.offset atIndex:1];
            [enc setBuffer:x offset:x_off atIndex:2];
            [enc setBuffer:y offset:y_off atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            uint32_t n_sg = 2;
            uint32_t tgs = (N + n_sg * 4 - 1) / (n_sg * 4);
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
        } else if (K == 2048u) {
            [enc setComputePipelineState:eng->pso_gemv_fm64_nr2];
            [enc setBuffer:eng->buf_core offset:w.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:w.sb.offset atIndex:1];
            [enc setBuffer:x offset:x_off atIndex:2];
            [enc setBuffer:y offset:y_off atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            uint32_t n_sg = 2;
            uint32_t tgs = (N + n_sg * 2 - 1) / (n_sg * 2);
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
        } else if (N >= 65536u) {
            [enc setComputePipelineState:eng->pso_gemv_nr4];
            [enc setBuffer:eng->buf_core offset:w.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:w.sb.offset atIndex:1];
            [enc setBuffer:x offset:x_off atIndex:2];
            [enc setBuffer:y offset:y_off atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            uint32_t n_sg = 2;
            uint32_t tgs = (N + n_sg * 4 - 1) / (n_sg * 4);
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
        } else {
            [enc setComputePipelineState:eng->pso_gemv_nr2];
            [enc setBuffer:eng->buf_core offset:w.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:w.sb.offset atIndex:1];
            [enc setBuffer:x offset:x_off atIndex:2];
            [enc setBuffer:y offset:y_off atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            uint32_t n_sg = 2;
            uint32_t tgs = (N + n_sg * 2 - 1) / (n_sg * 2);
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
        }
    } else if (M == 2) {
        if ((N & 3u) == 0u) {
            // HARDWARE-LIMIT UNPACK-ONCE M=2 NR=4 NSG=2 (runtime K -> 346 GB/s lm_head, 311 GB/s lin_qkvz!)
            [enc setComputePipelineState:eng->pso_gemv_uonce_nr4_m2];
            [enc setBuffer:eng->buf_core offset:w.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:w.sb.offset atIndex:1];
            [enc setBuffer:x offset:x_off atIndex:2];
            [enc setBuffer:y offset:y_off atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            uint32_t n_sg = 2;
            uint32_t tgs = (N + n_sg * 4 - 1) / (n_sg * 4);
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
        } else {
            [enc setComputePipelineState:(N >= 65536u ? eng->pso_gemv_nr4_m2 : eng->pso_gemv_m2)];
            [enc setBuffer:eng->buf_core offset:w.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:w.sb.offset atIndex:1];
            [enc setBuffer:x offset:x_off atIndex:2];
            [enc setBuffer:y offset:y_off atIndex:3];
            [enc setBytes:&N length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            uint32_t n_sg = 2;
            uint32_t tgs = (N + n_sg * 2 - 1) / (n_sg * 2);
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
        }
    } else if (M == 3) {
        // UNPACK-ONCE M=3 NR=2 NSG=2 (runtime K -> ZERO spill, 1.52 ms lm_head M=3!)
        [enc setComputePipelineState:eng->pso_gemv_uonce_nr2_m3];
        [enc setBuffer:eng->buf_core offset:w.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:w.sb.offset atIndex:1];
        [enc setBuffer:x offset:x_off atIndex:2];
        [enc setBuffer:y offset:y_off atIndex:3];
        [enc setBytes:&N length:4 atIndex:4];
        [enc setBytes:&K length:4 atIndex:5];
        uint32_t n_sg = 2;
        uint32_t tgs = (N + n_sg * 2 - 1) / (n_sg * 2);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
    } else if (M <= 8) {
        [enc setComputePipelineState:eng->pso_gemv_batch_small];
        [enc setBuffer:eng->buf_core offset:w.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:w.sb.offset atIndex:1];
        [enc setBuffer:x offset:x_off atIndex:2];
        [enc setBuffer:y offset:y_off atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc setBytes:&N length:4 atIndex:5];
        [enc setBytes:&K length:4 atIndex:6];
        uint32_t n_sg = 2;
        uint32_t tgs = (N + n_sg * 2 - 1) / (n_sg * 2);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
    } else {
        // 32x64 Tiled simdgroup_matrix W4A16 GEMM (8 acc/SG -> zero register spill!)
        [enc setComputePipelineState:eng->pso_gemm_prefill];
        [enc setBuffer:eng->buf_core offset:w.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:w.sb.offset atIndex:1];
        [enc setBuffer:x offset:x_off atIndex:2];
        [enc setBuffer:y offset:y_off atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc setBytes:&N length:4 atIndex:5];
        [enc setBytes:&K length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void encode_hc_pre_mix(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc,
    const HCRefs& hc, id<MTLBuffer> H_buf, uint32_t M, bool use_combine
) {
    if (M == 1) {
        // Step 1: Lightweight Group RMSNorm only (4 TGs, reads 64KB, writes 16KB!)
        [enc setComputePipelineState:eng->pso_hc_norm_only];
        [enc setBuffer:H_buf offset:0 atIndex:0];
        [enc setBuffer:eng->buf_core offset:hc.norm.offset atIndex:1];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        // Step 2: FUSED Split-K=8 hc_down [256, 8192] (ZERO loop, 256 thr/TG, dot32_q4_fm) + block_inject [4, 8192] in Wave 0!
        uint32_t uc = use_combine ? 1u : 0u;
        [enc setComputePipelineState:eng->pso_hc_down_m1];
        [enc setBuffer:eng->buf_core offset:hc.down.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:hc.down.sb.offset atIndex:1];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
        [enc setBuffer:eng->buf_hc_mid offset:0 atIndex:3];
        [enc setBuffer:eng->buf_core offset:(use_combine ? hc.inject.offset : 0) atIndex:4];
        [enc setBuffer:eng->buf_inj_w offset:0 atIndex:5];
        [enc setBytes:&uc length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(use_combine ? 132 : 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        // Step 3: Pre-interleaved zero-TG-mem hc_up_interleaved_m1 (128 TGs x 128 thr -> NSG=4!)
        [enc setComputePipelineState:eng->pso_hc_up_m1];
        [enc setBuffer:eng->buf_core offset:hc.up.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:hc.up.sb.offset atIndex:1];
        [enc setBuffer:eng->buf_hc_mid offset:0 atIndex:2];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:3];
        [enc setBuffer:eng->buf_mixed offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(enc);
    } else if (M == 2) {
        [enc setComputePipelineState:eng->pso_hc_norm_only];
        [enc setBuffer:H_buf offset:0 atIndex:0];
        [enc setBuffer:eng->buf_core offset:hc.norm.offset atIndex:1];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(4, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        // FUSED Split-K=8 hc_down_m2 + Wave-0 W_inj (132/128 TGs x 256 thr, ZERO hc_inject_small dispatch!)
        uint32_t uc = use_combine ? 1u : 0u;
        [enc setComputePipelineState:eng->pso_hc_down_m2];
        [enc setBuffer:eng->buf_core offset:hc.down.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:hc.down.sb.offset atIndex:1];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
        [enc setBuffer:eng->buf_hc_mid offset:0 atIndex:3];
        [enc setBuffer:eng->buf_core offset:(use_combine ? hc.inject.offset : 0) atIndex:4];
        [enc setBuffer:eng->buf_inj_w offset:0 atIndex:5];
        [enc setBytes:&uc length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(use_combine ? 132 : 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_hc_up_m2];
        [enc setBuffer:eng->buf_core offset:hc.up.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:hc.up.sb.offset atIndex:1];
        [enc setBuffer:eng->buf_hc_mid offset:0 atIndex:2];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:3];
        [enc setBuffer:eng->buf_mixed offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(enc);
    } else if (M <= 8) {
        [enc setComputePipelineState:eng->pso_hc_norm_only];
        [enc setBuffer:H_buf offset:0 atIndex:0];
        [enc setBuffer:eng->buf_core offset:hc.norm.offset atIndex:1];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_hc_down_small];
        [enc setBuffer:eng->buf_core offset:hc.down.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:hc.down.sb.offset atIndex:1];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
        [enc setBuffer:eng->buf_hc_mid offset:0 atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (use_combine) {
            [enc setComputePipelineState:eng->pso_hc_inject_small];
            [enc setBuffer:eng->buf_core offset:hc.inject.offset atIndex:0];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:1];
            [enc setBuffer:eng->buf_inj_w offset:0 atIndex:2];
            [enc setBytes:&M length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier(enc);

        [enc setComputePipelineState:eng->pso_hc_up_mix];
        [enc setBuffer:eng->buf_core offset:hc.up.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:hc.up.sb.offset atIndex:1];
        [enc setBuffer:eng->buf_hc_mid offset:0 atIndex:2];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:3];
        [enc setBuffer:eng->buf_mixed offset:0 atIndex:4];
        [enc setBytes:&M length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(enc);
    } else {
        // Prefill M > 8: uses 32x64 tiled simdgroup_matrix GEMM for BOTH hc_down AND hc_up (4x faster prefill HC!)
        [enc setComputePipelineState:eng->pso_hc_norm_only];
        [enc setBuffer:H_buf offset:0 atIndex:0];
        [enc setBuffer:eng->buf_core offset:hc.norm.offset atIndex:1];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        if (use_combine) {
            [enc setComputePipelineState:eng->pso_hc_inject_small];
            [enc setBuffer:eng->buf_core offset:hc.inject.offset atIndex:0];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:1];
            [enc setBuffer:eng->buf_inj_w offset:0 atIndex:2];
            [enc setBytes:&M length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(4, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        encode_q4_linear(eng, enc, hc.down, eng->buf_H_norm, 0, eng->buf_hc_mid_f32, 0, M, 256, 8192);
        barrier(enc);

        uint32_t tot = M * 256u;
        [enc setComputePipelineState:eng->pso_silu_div4];
        [enc setBuffer:eng->buf_hc_mid_f32 offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_mid offset:0 atIndex:1];
        [enc setBytes:&tot length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((tot + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        // hc.up is pre-interleaved [2048, 4, 256] = [8192, 256] -> buf_qkvz scratch -> hc_up_sigmoid_mix_prefill!
        encode_q4_linear(eng, enc, hc.up, eng->buf_hc_mid, 0, eng->buf_qkvz, 0, M, 8192, 256);
        barrier(enc);

        [enc setComputePipelineState:eng->pso_hc_up_sig_prefill];
        [enc setBuffer:eng->buf_qkvz offset:0 atIndex:0];
        [enc setBuffer:eng->buf_H_norm offset:0 atIndex:1];
        [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
        [enc setBytes:&M length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(2048 / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
    }
}

static void encode_out_proj_and_hc_inject(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc,
    const Q4Ref& w_out, id<MTLBuffer> x_in, id<MTLBuffer> H_buf, uint32_t M, uint32_t K
) {
    if (M == 1) {
        if (K == 4096u) {
            // ZERO-LOOP Split-K=2 in-TG fm64 NR=2 -> 1024 TGs x 64 thr (1.76x faster!)
            [enc setComputePipelineState:eng->pso_out_proj_sk2_fm64_hc];
            [enc setBuffer:eng->buf_core offset:w_out.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:w_out.sb.offset atIndex:1];
            [enc setBuffer:x_in offset:0 atIndex:2];
            [enc setBuffer:H_buf offset:0 atIndex:3];
            [enc setBuffer:eng->buf_inj_w offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            barrier(enc);
        } else {
            [enc setComputePipelineState:eng->pso_gemv_nr4_hc];
            [enc setBuffer:eng->buf_core offset:w_out.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:w_out.sb.offset atIndex:1];
            [enc setBuffer:x_in offset:0 atIndex:2];
            [enc setBuffer:H_buf offset:0 atIndex:3];
            [enc setBuffer:eng->buf_inj_w offset:0 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(2048 / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            barrier(enc);
        }
    } else if (M == 2) {
        if (K == 4096u) {
            [enc setComputePipelineState:eng->pso_out_proj_sk4_m2_hc];
            [enc setBuffer:eng->buf_core offset:w_out.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:w_out.sb.offset atIndex:1];
            [enc setBuffer:x_in offset:0 atIndex:2];
            [enc setBuffer:H_buf offset:0 atIndex:3];
            [enc setBuffer:eng->buf_inj_w offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(enc);
        } else {
            [enc setComputePipelineState:eng->pso_gemv_m2_hc];
            [enc setBuffer:eng->buf_core offset:w_out.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:w_out.sb.offset atIndex:1];
            [enc setBuffer:x_in offset:0 atIndex:2];
            [enc setBuffer:H_buf offset:0 atIndex:3];
            [enc setBuffer:eng->buf_inj_w offset:0 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            uint32_t n_sg = 4;
            [enc dispatchThreadgroups:MTLSizeMake(2048 / n_sg, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
            barrier(enc);
        }
    } else if (M == 3 && K == 4096u) {
        [enc setComputePipelineState:eng->pso_out_proj_sk4_m3_hc];
        [enc setBuffer:eng->buf_core offset:w_out.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:w_out.sb.offset atIndex:1];
        [enc setBuffer:x_in offset:0 atIndex:2];
        [enc setBuffer:H_buf offset:0 atIndex:3];
        [enc setBuffer:eng->buf_inj_w offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(enc);
    } else if (M <= 8) {
        [enc setComputePipelineState:eng->pso_gemv_batch_small_hc];
        [enc setBuffer:eng->buf_core offset:w_out.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:w_out.sb.offset atIndex:1];
        [enc setBuffer:x_in offset:0 atIndex:2];
        [enc setBuffer:H_buf offset:0 atIndex:3];
        [enc setBuffer:eng->buf_inj_w offset:0 atIndex:4];
        [enc setBytes:&M length:4 atIndex:5];
        [enc setBytes:&K length:4 atIndex:6];
        uint32_t n_sg = 2;
        [enc dispatchThreadgroups:MTLSizeMake(2048 / (n_sg * 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32, 1, 1)];
        barrier(enc);
    } else {
        encode_q4_linear(eng, enc, w_out, x_in, 0, eng->buf_proj_out, 0, M, 2048, K);
        barrier(enc);
        [enc setComputePipelineState:eng->pso_hc_inj_add];
        [enc setBuffer:H_buf offset:0 atIndex:0];
        [enc setBuffer:eng->buf_proj_out offset:0 atIndex:1];
        [enc setBuffer:eng->buf_inj_w offset:0 atIndex:2];
        [enc setBytes:&M length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(2048 / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
    }
}

static bool qwen4_ensure_idx_scores_buf(Qwen4Engine* eng, uint32_t cap_tokens, bool& rset_dirty) {
    if (cap_tokens <= 16384u) return true;
    size_t min_bytes  = (size_t)(cap_tokens / 4u) * sizeof(float);
    size_t want_bytes = std::min<size_t>(kMaxIdxScoreBufBytes, (size_t)kMaxBatchPrefill * min_bytes);
    want_bytes = std::max<size_t>(want_bytes, min_bytes);
    if (eng->buf_idx_scores && eng->idx_scores_cap_bytes >= want_bytes) return true;

    id<MTLBuffer> new_buf = [eng->dev newBufferWithLength:want_bytes options:MTLResourceStorageModeShared];
    if (!new_buf) {
        fprintf(stderr, "[Qwen4] Failed to allocate QSA long-context score buffer (%.1f MB)\n", want_bytes / 1e6);
        return false;
    }
    if (@available(macOS 15.0, *)) {
        if (eng->residency_set) {
            if (eng->buf_idx_scores) [eng->residency_set removeAllocation:eng->buf_idx_scores];
            [eng->residency_set addAllocation:new_buf];
            rset_dirty = true;
        }
    }
    eng->buf_idx_scores = new_buf;
    eng->idx_scores_cap_bytes = want_bytes;
    return true;
}

static bool qwen4_ensure_kv_capacity(Qwen4Engine* eng, uint32_t needed) {
    if (!eng) return false;
    uint32_t req = std::min<uint32_t>(needed, eng->max_seq);
    if (req <= eng->kv_cap && (eng->kv_cap <= 16384u || eng->buf_idx_scores != nil)) {
        return true;
    }
    @autoreleasepool {
        bool rset_dirty = false;
        if (req > eng->kv_cap) {
            uint32_t new_cap = std::max<uint32_t>(eng->kv_cap ? eng->kv_cap : kQwen4InitialKvCap, 256u);
            while (new_cap < req && new_cap < eng->max_seq) {
                uint64_t doubled = (uint64_t)new_cap * 2ULL;
                new_cap = (doubled >= eng->max_seq) ? eng->max_seq : (uint32_t)doubled;
            }
            new_cap = (new_cap + 63u) & ~63u;
            if (new_cap > eng->max_seq) new_cap = eng->max_seq;

            auto mkbuf = [&](size_t bytes) -> id<MTLBuffer> {
                return [eng->dev newBufferWithLength:std::max<size_t>(bytes, 256u) options:MTLResourceStorageModeShared];
            };

            id<MTLBuffer> new_hist = mkbuf((size_t)(new_cap + 64u) * sizeof(int));
            id<MTLBuffer> new_pthw = mkbuf((size_t)new_cap * 4u * sizeof(uint32_t));
            id<MTLBuffer> new_k[kNumFullAttnLayers]  = {};
            id<MTLBuffer> new_v[kNumFullAttnLayers]  = {};
            id<MTLBuffer> new_ic[kNumFullAttnLayers] = {};
            bool ok = (new_hist != nil && new_pthw != nil);
            for (uint32_t l = 0; l < kNumFullAttnLayers && ok; l++) {
                new_k[l]  = mkbuf((size_t)new_cap * 512u * sizeof(uint16_t));
                new_v[l]  = mkbuf((size_t)new_cap * 512u * sizeof(uint16_t));
                new_ic[l] = mkbuf((size_t)(new_cap / 4u) * 128u * sizeof(uint16_t));
                if (!new_k[l] || !new_v[l] || !new_ic[l]) ok = false;
            }
            if (!ok) {
                fprintf(stderr, "[Qwen4] OOM growing dynamic KV capacity %u -> %u tokens\n", eng->kv_cap, new_cap);
                return false;
            }

            // Preserve live prefix on GPU via high-speed blit encoder (350+ GB/s!)
            memset(new_pthw.contents, 0, new_pthw.length);
            if (eng->buf_token_hist) {
                size_t hist_copy = std::min<size_t>((size_t)(eng->seq_pos + 64u) * sizeof(int), eng->buf_token_hist.length);
                memcpy(new_hist.contents, eng->buf_token_hist.contents, hist_copy);
            }
            if (eng->buf_pos_thw && eng->seq_pos > 0u) {
                size_t pthw_copy = std::min<size_t>((size_t)eng->seq_pos * 4u * sizeof(uint32_t), eng->buf_pos_thw.length);
                memcpy(new_pthw.contents, eng->buf_pos_thw.contents, pthw_copy);
            }
            if (eng->seq_pos > 0u) {
                size_t kv_bytes = (size_t)eng->seq_pos * 512u * sizeof(uint16_t);
                size_t ic_bytes = (size_t)(eng->seq_pos / 4u) * 128u * sizeof(uint16_t);
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                for (uint32_t l = 0; l < kNumFullAttnLayers; l++) {
                    if (eng->buf_kv_k[l] && kv_bytes > 0u) {
                        [blit copyFromBuffer:eng->buf_kv_k[l] sourceOffset:0 toBuffer:new_k[l] destinationOffset:0 size:kv_bytes];
                    }
                    if (eng->buf_kv_v[l] && kv_bytes > 0u) {
                        [blit copyFromBuffer:eng->buf_kv_v[l] sourceOffset:0 toBuffer:new_v[l] destinationOffset:0 size:kv_bytes];
                    }
                    if (eng->buf_idx_k_comp[l] && ic_bytes > 0u) {
                        [blit copyFromBuffer:eng->buf_idx_k_comp[l] sourceOffset:0 toBuffer:new_ic[l] destinationOffset:0 size:ic_bytes];
                    }
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            if (@available(macOS 15.0, *)) {
                if (eng->residency_set) {
                    if (eng->buf_token_hist) [eng->residency_set removeAllocation:eng->buf_token_hist];
                    if (eng->buf_pos_thw)    [eng->residency_set removeAllocation:eng->buf_pos_thw];
                    [eng->residency_set addAllocation:new_hist];
                    [eng->residency_set addAllocation:new_pthw];
                    for (uint32_t l = 0; l < kNumFullAttnLayers; l++) {
                        if (eng->buf_kv_k[l])       [eng->residency_set removeAllocation:eng->buf_kv_k[l]];
                        if (eng->buf_kv_v[l])       [eng->residency_set removeAllocation:eng->buf_kv_v[l]];
                        if (eng->buf_idx_k_comp[l]) [eng->residency_set removeAllocation:eng->buf_idx_k_comp[l]];
                        [eng->residency_set addAllocation:new_k[l]];
                        [eng->residency_set addAllocation:new_v[l]];
                        [eng->residency_set addAllocation:new_ic[l]];
                    }
                    rset_dirty = true;
                }
            }

            eng->buf_token_hist = new_hist;
            eng->buf_pos_thw    = new_pthw;
            for (uint32_t l = 0; l < kNumFullAttnLayers; l++) {
                eng->buf_kv_k[l]       = new_k[l];
                eng->buf_kv_v[l]       = new_v[l];
                eng->buf_idx_k_comp[l] = new_ic[l];
            }
            eng->kv_cap = new_cap;
        }

        if (!qwen4_ensure_idx_scores_buf(eng, std::max<uint32_t>(eng->kv_cap, eng->mtp_kv_cap), rset_dirty)) {
            return false;
        }

        if (@available(macOS 15.0, *)) {
            if (rset_dirty && eng->residency_set) {
                [eng->residency_set commit];
                [eng->residency_set requestResidency];
            }
        }
        return true;
    }
}

static bool qwen4_ensure_mtp_kv_capacity(Qwen4Engine* eng, uint32_t needed) {
    if (!eng) return false;
    uint32_t req = std::min<uint32_t>(needed, eng->max_seq);
    if (req <= eng->mtp_kv_cap && eng->buf_mtp_idx_k_raw != nil &&
        (eng->mtp_kv_cap <= 16384u || eng->buf_idx_scores != nil)) {
        return true;
    }
    @autoreleasepool {
        bool rset_dirty = false;
        auto mkbuf = [&](size_t bytes) -> id<MTLBuffer> {
            return [eng->dev newBufferWithLength:std::max<size_t>(bytes, 256u) options:MTLResourceStorageModeShared];
        };

        if (!eng->buf_mtp_idx_k_raw) {
            eng->buf_mtp_idx_k_raw = mkbuf((size_t)kIdxRawRingLen * 128u * sizeof(float));
            if (!eng->buf_mtp_idx_k_raw) return false;
            if (@available(macOS 15.0, *)) {
                if (eng->residency_set) {
                    [eng->residency_set addAllocation:eng->buf_mtp_idx_k_raw];
                    rset_dirty = true;
                }
            }
        }

        if (req > eng->mtp_kv_cap) {
            uint32_t new_cap = std::max<uint32_t>(eng->mtp_kv_cap ? eng->mtp_kv_cap : std::min<uint32_t>(eng->max_seq, kQwen4InitialKvCap), 256u);
            while (new_cap < req && new_cap < eng->max_seq) {
                uint64_t doubled = (uint64_t)new_cap * 2ULL;
                new_cap = (doubled >= eng->max_seq) ? eng->max_seq : (uint32_t)doubled;
            }
            new_cap = (new_cap + 63u) & ~63u;
            if (new_cap > eng->max_seq) new_cap = eng->max_seq;

            id<MTLBuffer> new_k  = mkbuf((size_t)new_cap * 512u * sizeof(uint16_t));
            id<MTLBuffer> new_v  = mkbuf((size_t)new_cap * 512u * sizeof(uint16_t));
            id<MTLBuffer> new_ic = mkbuf((size_t)(new_cap / 4u) * 128u * sizeof(uint16_t));
            if (!new_k || !new_v || !new_ic) {
                fprintf(stderr, "[Qwen4] OOM growing MTP KV capacity %u -> %u tokens\n", eng->mtp_kv_cap, new_cap);
                return false;
            }

            if (eng->mtp_kv_cap > 0u) {
                uint32_t copy_pos = std::min<uint32_t>(eng->mtp_kv_cap, std::max<uint32_t>(eng->seq_pos + 16u, eng->mtp_pos + 16u));
                size_t kv_bytes = (size_t)copy_pos * 512u * sizeof(uint16_t);
                size_t ic_bytes = (size_t)(copy_pos / 4u) * 128u * sizeof(uint16_t);
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                if (eng->buf_mtp_k && kv_bytes > 0u) {
                    [blit copyFromBuffer:eng->buf_mtp_k sourceOffset:0 toBuffer:new_k destinationOffset:0 size:kv_bytes];
                }
                if (eng->buf_mtp_v && kv_bytes > 0u) {
                    [blit copyFromBuffer:eng->buf_mtp_v sourceOffset:0 toBuffer:new_v destinationOffset:0 size:kv_bytes];
                }
                if (eng->buf_mtp_idx_k_comp && ic_bytes > 0u) {
                    [blit copyFromBuffer:eng->buf_mtp_idx_k_comp sourceOffset:0 toBuffer:new_ic destinationOffset:0 size:ic_bytes];
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            if (@available(macOS 15.0, *)) {
                if (eng->residency_set) {
                    if (eng->buf_mtp_k)          [eng->residency_set removeAllocation:eng->buf_mtp_k];
                    if (eng->buf_mtp_v)          [eng->residency_set removeAllocation:eng->buf_mtp_v];
                    if (eng->buf_mtp_idx_k_comp) [eng->residency_set removeAllocation:eng->buf_mtp_idx_k_comp];
                    [eng->residency_set addAllocation:new_k];
                    [eng->residency_set addAllocation:new_v];
                    [eng->residency_set addAllocation:new_ic];
                    rset_dirty = true;
                }
            }
            eng->buf_mtp_k          = new_k;
            eng->buf_mtp_v          = new_v;
            eng->buf_mtp_idx_k_comp = new_ic;
            eng->mtp_kv_cap         = new_cap;
        }

        if (!qwen4_ensure_idx_scores_buf(eng, std::max<uint32_t>(eng->kv_cap, eng->mtp_kv_cap), rset_dirty)) {
            return false;
        }

        if (@available(macOS 15.0, *)) {
            if (rset_dirty && eng->residency_set) {
                [eng->residency_set commit];
                [eng->residency_set requestResidency];
            }
        }
        return true;
    }
}

static void encode_qsa_topk_dispatch(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> idx_comp, size_t idx_comp_off,
    id<MTLBuffer> ctrl_buf,
    uint32_t pos_start, uint32_t M
) {
    uint32_t max_complete_groups = (pos_start + M) >> 2;
    if (max_complete_groups <= 4096u) {
        // Fast single-TG in-threadgroup path (<= 16K context, zero regression!)
        [enc setComputePipelineState:eng->pso_qsa_topk];
        [enc setBuffer:eng->buf_idx_q offset:0 atIndex:0];
        [enc setBuffer:idx_comp offset:idx_comp_off atIndex:1];
        [enc setBuffer:eng->buf_topk_grp offset:0 atIndex:2];
        [enc setBytes:&pos_start length:4 atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
        return;
    }

    // Exact full-1M 2-pass device-buffer Top-512 indexer (up to 262,144 groups = 1,048,576 tokens!)
    size_t row_bytes = (size_t)max_complete_groups * sizeof(float);
    uint32_t max_sub_m = (uint32_t)std::max<size_t>(1u, eng->idx_scores_cap_bytes / std::max<size_t>(row_bytes, 4u));
    for (uint32_t t_off = 0u; t_off < M; ) {
        uint32_t sub_M = std::min<uint32_t>(M - t_off, max_sub_m);
        uint32_t stride_g = (pos_start + t_off + sub_M) >> 2;

        [enc setComputePipelineState:eng->pso_qsa_score_long];
        [enc setBuffer:eng->buf_idx_q offset:0 atIndex:0];
        [enc setBuffer:idx_comp offset:idx_comp_off atIndex:1];
        [enc setBuffer:eng->buf_idx_scores offset:0 atIndex:2];
        [enc setBuffer:ctrl_buf offset:0 atIndex:3];
        [enc setBytes:&pos_start length:4 atIndex:4];
        [enc setBytes:&t_off length:4 atIndex:5];
        [enc setBytes:&sub_M length:4 atIndex:6];
        [enc setBytes:&stride_g length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((stride_g + 7u) / 8u, (sub_M + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_qsa_select_long];
        [enc setBuffer:eng->buf_idx_scores offset:0 atIndex:0];
        [enc setBuffer:eng->buf_topk_grp offset:0 atIndex:1];
        [enc setBuffer:ctrl_buf offset:0 atIndex:2];
        [enc setBytes:&pos_start length:4 atIndex:3];
        [enc setBytes:&t_off length:4 atIndex:4];
        [enc setBytes:&sub_M length:4 atIndex:5];
        [enc setBytes:&stride_g length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(sub_M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        t_off += sub_M;
    }
}

static void encode_full_attn_block(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc,
    const LayerRefs& L, id<MTLBuffer> H_buf,
    id<MTLBuffer> kv_k, size_t kv_k_off,
    id<MTLBuffer> kv_v, size_t kv_v_off,
    id<MTLBuffer> idx_raw, size_t idx_raw_off,
    id<MTLBuffer> idx_comp, size_t idx_comp_off,
    uint32_t pos_start, uint32_t M
) {
    encode_q4_linear(eng, enc, L.attn_qkv_idx, eng->buf_mixed, 0, eng->buf_qkvz, 0, M, 9856, 2048);
    barrier(enc);

    if (eng->use_mrope_active) {
        [enc setComputePipelineState:eng->pso_qsa_prep_mrope];
        [enc setBuffer:eng->buf_qkvz offset:0 atIndex:0];
        [enc setBuffer:eng->buf_core offset:L.attn_q_norm.offset atIndex:1];
        [enc setBuffer:eng->buf_core offset:L.attn_k_norm.offset atIndex:2];
        [enc setBuffer:eng->buf_core offset:L.attn_idx_q_norm.offset atIndex:3];
        [enc setBuffer:eng->buf_q offset:0 atIndex:4];
        [enc setBuffer:eng->buf_gate offset:0 atIndex:5];
        [enc setBuffer:kv_k offset:kv_k_off atIndex:6];
        [enc setBuffer:kv_v offset:kv_v_off atIndex:7];
        [enc setBuffer:eng->buf_idx_q offset:0 atIndex:8];
        [enc setBuffer:idx_raw offset:idx_raw_off atIndex:9];
        [enc setBuffer:eng->buf_pos_thw offset:0 atIndex:10];
        [enc setBytes:&pos_start length:4 atIndex:11];
        [enc setBytes:&M length:4 atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(23, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:eng->pso_qsa_prep];
        [enc setBuffer:eng->buf_qkvz offset:0 atIndex:0];
        [enc setBuffer:eng->buf_core offset:L.attn_q_norm.offset atIndex:1];
        [enc setBuffer:eng->buf_core offset:L.attn_k_norm.offset atIndex:2];
        [enc setBuffer:eng->buf_core offset:L.attn_idx_q_norm.offset atIndex:3];
        [enc setBuffer:eng->buf_q offset:0 atIndex:4];
        [enc setBuffer:eng->buf_gate offset:0 atIndex:5];
        [enc setBuffer:kv_k offset:kv_k_off atIndex:6];
        [enc setBuffer:kv_v offset:kv_v_off atIndex:7];
        [enc setBuffer:eng->buf_idx_q offset:0 atIndex:8];
        [enc setBuffer:idx_raw offset:idx_raw_off atIndex:9];
        [enc setBytes:&pos_start length:4 atIndex:10];
        [enc setBytes:&M length:4 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(23, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier(enc);

    uint32_t g_prev = pos_start >> 2;
    uint32_t g_now  = (pos_start + M) >> 2;
    bool need_sparse = (pos_start + M > 2051u);
    if (g_now > g_prev) {
        if (eng->use_mrope_active) {
            [enc setComputePipelineState:eng->pso_qsa_comp_mrope];
            [enc setBuffer:idx_raw offset:idx_raw_off atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.attn_idx_k_norm.offset atIndex:1];
            [enc setBuffer:idx_comp offset:idx_comp_off atIndex:2];
            [enc setBuffer:eng->buf_pos_thw offset:0 atIndex:3];
            [enc setBytes:&g_prev length:4 atIndex:4];
        } else {
            [enc setComputePipelineState:eng->pso_qsa_comp];
            [enc setBuffer:idx_raw offset:idx_raw_off atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.attn_idx_k_norm.offset atIndex:1];
            [enc setBuffer:idx_comp offset:idx_comp_off atIndex:2];
            [enc setBytes:&g_prev length:4 atIndex:3];
        }
        [enc dispatchThreadgroups:MTLSizeMake(g_now - g_prev, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (need_sparse) barrier(enc);
    }

    if (need_sparse) {
        encode_qsa_topk_dispatch(eng, enc, idx_comp, idx_comp_off, eng->buf_zero_ctrl, pos_start, M);
    }

    if (M == 1 && pos_start >= 255u) {
        // GQA FlashDecoding Split-KV: 8 Q heads share 1 KV load (8x less KV BW + 32 cores active!)
        uint32_t n_splits = (pos_start >= 512u) ? 16u : 8u;
        [enc setComputePipelineState:eng->pso_qsa_splitkv];
        [enc setBuffer:eng->buf_q offset:0 atIndex:0];
        [enc setBuffer:kv_k offset:kv_k_off atIndex:1];
        [enc setBuffer:kv_v offset:kv_v_off atIndex:2];
        [enc setBuffer:eng->buf_topk_grp offset:0 atIndex:3];
        [enc setBuffer:eng->buf_qsa_part_m offset:0 atIndex:4];
        [enc setBuffer:eng->buf_qsa_part_l offset:0 atIndex:5];
        [enc setBuffer:eng->buf_qsa_part_o offset:0 atIndex:6];
        [enc setBytes:&pos_start length:4 atIndex:7];
        [enc setBytes:&n_splits length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_splits, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_qsa_reduce];
        [enc setBuffer:eng->buf_qsa_part_m offset:0 atIndex:0];
        [enc setBuffer:eng->buf_qsa_part_l offset:0 atIndex:1];
        [enc setBuffer:eng->buf_qsa_part_o offset:0 atIndex:2];
        [enc setBuffer:eng->buf_gate offset:0 atIndex:3];
        [enc setBuffer:eng->buf_core_out offset:0 atIndex:4];
        [enc setBytes:&n_splits length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
    } else {
        [enc setComputePipelineState:eng->pso_qsa_attn];
        [enc setBuffer:eng->buf_q offset:0 atIndex:0];
        [enc setBuffer:eng->buf_gate offset:0 atIndex:1];
        [enc setBuffer:kv_k offset:kv_k_off atIndex:2];
        [enc setBuffer:kv_v offset:kv_v_off atIndex:3];
        [enc setBuffer:eng->buf_topk_grp offset:0 atIndex:4];
        [enc setBuffer:eng->buf_core_out offset:0 atIndex:5];
        [enc setBytes:&pos_start length:4 atIndex:6];
        [enc setBytes:&M length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
    }

    encode_out_proj_and_hc_inject(eng, enc, L.attn_o, eng->buf_core_out, H_buf, M, 4096);
}

static void encode_moe_m1_or_dedup(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc,
    const LayerRefs& L, id<MTLBuffer> H_buf, uint32_t M
) {
    if (M == 1) {
        // 1. High-occupancy Router (257 TGs x 128 thr, Split-K=4 in-TG)
        [enc setComputePipelineState:eng->pso_moe_router_sk4_m1];
        [enc setBuffer:eng->buf_core offset:L.moe_router.offset atIndex:0];
        [enc setBuffer:eng->buf_mixed offset:0 atIndex:1];
        [enc setBuffer:eng->buf_r_logits offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(enc);

        // 2. 1-TG Top-8 Softmax (0.4 us) HIDDEN 100% CONCURRENTLY inside Shared Expert #256 NP=1 Gate+Up (256 TGs x 64 thr)!
        [enc setComputePipelineState:eng->pso_moe_router_topk];
        [enc setBuffer:eng->buf_r_logits offset:0 atIndex:0];
        [enc setBuffer:eng->buf_top_ids offset:0 atIndex:1];
        [enc setBuffer:eng->buf_top_w offset:0 atIndex:2];
        [enc setBytes:&M length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:eng->pso_moe_shared_gu_m1];
        [enc setBuffer:eng->buf_core offset:L.moe_gate_up.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:L.moe_gate_up.sb.offset atIndex:1];
        [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
        [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        barrier(enc);

        // 3. PURE ZERO-TG-MEM 8 Routed Experts Gate+Up+SiLU 64w/lane (NP=1, 256x8 TGs x 64 thr -> ~1.166 ms!)
        [enc setComputePipelineState:eng->pso_moe_gu_m1];
        [enc setBuffer:eng->buf_core offset:L.moe_gate_up.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:L.moe_gate_up.sb.offset atIndex:1];
        [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
        [enc setBuffer:eng->buf_top_ids offset:0 atIndex:3];
        [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(256, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        barrier(enc);

        // 4. 9 Experts Down + Weighted Reduce + HC Inject (IN-TG SPLIT-3SG 8-lane fm64 -> 512 TGs x 96 thr!)
        [enc setComputePipelineState:eng->pso_moe_dn_m1];
        [enc setBuffer:eng->buf_core offset:L.moe_down.q.offset atIndex:0];
        [enc setBuffer:eng->buf_core offset:L.moe_down.sb.offset atIndex:1];
        [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:2];
        [enc setBuffer:eng->buf_top_ids offset:0 atIndex:3];
        [enc setBuffer:eng->buf_top_w offset:0 atIndex:4];
        [enc setBuffer:H_buf offset:0 atIndex:5];
        [enc setBuffer:eng->buf_inj_w offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
        barrier(enc);
    } else {
        // Batched M=2..8 Router + FUSED TopK/Dedup + 64w/lane GPU-Deduplicated MoE!
        if (M == 2) {
            [enc setComputePipelineState:eng->pso_moe_router_sk4_m2];
            [enc setBuffer:eng->buf_core offset:L.moe_router.offset atIndex:0];
            [enc setBuffer:eng->buf_mixed offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_logits offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:eng->pso_moe_router_logits];
            [enc setBuffer:eng->buf_core offset:L.moe_router.offset atIndex:0];
            [enc setBuffer:eng->buf_mixed offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_logits offset:0 atIndex:2];
            [enc setBytes:&M length:4 atIndex:3];
            uint32_t n_sg_r = 2;
            [enc dispatchThreadgroups:MTLSizeMake((257 + n_sg_r - 1) / n_sg_r, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg_r * 32, 1, 1)];
        }
        barrier(enc);

        // FUSED 1-TG Top-8 Softmax + DedupGroup builder (for M==2, HIDDEN 100% CONCURRENTLY inside moe_shared_gu_m2!)
        [enc setComputePipelineState:eng->pso_moe_topk_dedup_small];
        [enc setBuffer:eng->buf_r_logits offset:0 atIndex:0];
        [enc setBuffer:eng->buf_top_ids offset:0 atIndex:1];
        [enc setBuffer:eng->buf_top_w offset:0 atIndex:2];
        [enc setBuffer:eng->buf_dedup_grp offset:0 atIndex:3];
        [enc setBuffer:eng->buf_ind_gu offset:0 atIndex:4];
        [enc setBytes:&M length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (M == 2) {
            uint32_t K_moe = 2048u;
            [enc setComputePipelineState:eng->pso_moe_shared_gu_m2];
            [enc setBuffer:eng->buf_core offset:L.moe_gate_up.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.moe_gate_up.sb.offset atIndex:1];
            [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
            [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:3];
            [enc setBytes:&K_moe length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        barrier(enc);

        uint32_t max_g = std::min<uint32_t>(M * 9u, 72u);
        if (M == 2) {
            uint32_t K_moe = 2048u;
            [enc setComputePipelineState:eng->pso_moe_gu_dedup_m2];
            [enc setBuffer:eng->buf_core offset:L.moe_gate_up.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.moe_gate_up.sb.offset atIndex:1];
            [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
            [enc setBuffer:eng->buf_dedup_grp offset:0 atIndex:3];
            [enc setBuffer:eng->buf_ind_gu offset:0 atIndex:4];
            [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:5];
            [enc setBytes:&K_moe length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(128, max_g, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            barrier(enc);

            [enc setComputePipelineState:eng->pso_moe_dn_dedup_m2];
            [enc setBuffer:eng->buf_core offset:L.moe_down.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.moe_down.sb.offset atIndex:1];
            [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:2];
            [enc setBuffer:eng->buf_top_w offset:0 atIndex:3];
            [enc setBuffer:eng->buf_dedup_grp offset:0 atIndex:4];
            [enc setBuffer:eng->buf_ind_gu offset:0 atIndex:5];
            [enc setBuffer:eng->buf_moe_slot offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(256, max_g, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            barrier(enc);
        } else {
            [enc setComputePipelineState:eng->pso_moe_gu_dedup];
            [enc setBuffer:eng->buf_core offset:L.moe_gate_up.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.moe_gate_up.sb.offset atIndex:1];
            [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
            [enc setBuffer:eng->buf_dedup_grp offset:0 atIndex:3];
            [enc setBuffer:eng->buf_ind_gu offset:0 atIndex:4];
            [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(256, max_g, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            barrier(enc);

            [enc setComputePipelineState:eng->pso_moe_dn_dedup];
            [enc setBuffer:eng->buf_core offset:L.moe_down.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.moe_down.sb.offset atIndex:1];
            [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:2];
            [enc setBuffer:eng->buf_top_w offset:0 atIndex:3];
            [enc setBuffer:eng->buf_dedup_grp offset:0 atIndex:4];
            [enc setBuffer:eng->buf_ind_gu offset:0 atIndex:5];
            [enc setBuffer:eng->buf_moe_slot offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(256, max_g, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            barrier(enc);
        }

        [enc setComputePipelineState:eng->pso_moe_prefill_red];
        [enc setBuffer:eng->buf_moe_slot offset:0 atIndex:0];
        [enc setBuffer:H_buf offset:0 atIndex:1];
        [enc setBuffer:eng->buf_inj_w offset:0 atIndex:2];
        [enc setBytes:&M length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(2048 / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
    }
}

static void run_moe_prefill_grouped(
    Qwen4Engine* eng, __strong id<MTLCommandBuffer>& cb, __strong id<MTLComputeCommandEncoder>& enc,
    const LayerRefs& L, id<MTLBuffer> H_buf, uint32_t M
) {
    [enc setComputePipelineState:eng->pso_moe_router_logits];
    [enc setBuffer:eng->buf_core offset:L.moe_router.offset atIndex:0];
    [enc setBuffer:eng->buf_mixed offset:0 atIndex:1];
    [enc setBuffer:eng->buf_r_logits offset:0 atIndex:2];
    [enc setBytes:&M length:4 atIndex:3];
    uint32_t n_sg_r = 2;
    [enc dispatchThreadgroups:MTLSizeMake((257 + n_sg_r - 1) / n_sg_r, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(n_sg_r * 32, 1, 1)];
    barrier(enc);

    [enc setComputePipelineState:eng->pso_moe_router_topk];
    [enc setBuffer:eng->buf_r_logits offset:0 atIndex:0];
    [enc setBuffer:eng->buf_top_ids offset:0 atIndex:1];
    [enc setBuffer:eng->buf_top_w offset:0 atIndex:2];
    [enc setBytes:&M length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const int* top_ids = (const int*)eng->buf_top_ids.contents;
    int counts[257] = {0};
    for (uint32_t i = 0; i < M * 9; i++) counts[top_ids[i]]++;
    int offsets[258];
    offsets[0] = 0;
    for (int e = 0; e < 257; e++) offsets[e + 1] = offsets[e] + counts[e];
    int cur[257];
    memcpy(cur, offsets, sizeof(cur));

    int* sorted_tok  = (int*)eng->buf_sorted_tok.contents;
    int* sorted_slot = (int*)eng->buf_sorted_sl.contents;
    for (uint32_t t = 0; t < M; t++) {
        for (uint32_t sl = 0; sl < 9; sl++) {
            int e = top_ids[t * 9 + sl];
            int pos = cur[e]++;
            sorted_tok[pos]  = (int)t;
            sorted_slot[pos] = (int)sl;
        }
    }

    struct U4 { uint32_t x, y, z, w; };
    U4* tiles = (U4*)eng->buf_moe_tiles.contents;
    uint32_t num_tiles = 0;
    for (uint32_t e = 0; e < 257; e++) {
        int s = offsets[e], n = counts[e];
        while (n > 0) {
            uint32_t c = (n > 32) ? 32u : (uint32_t)n;
            tiles[num_tiles++] = {e, (uint32_t)s, c, 0u};
            s += (int)c; n -= (int)c;
        }
    }

    cb = [eng->queue commandBuffer];
    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    [enc setComputePipelineState:eng->pso_moe_prefill_gu];
    [enc setBuffer:eng->buf_core offset:L.moe_gate_up.q.offset atIndex:0];
    [enc setBuffer:eng->buf_core offset:L.moe_gate_up.sb.offset atIndex:1];
    [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
    [enc setBuffer:eng->buf_sorted_tok offset:0 atIndex:3];
    [enc setBuffer:eng->buf_sorted_sl offset:0 atIndex:4];
    [enc setBuffer:eng->buf_moe_tiles offset:0 atIndex:5];
    [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(32, num_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier(enc);

    [enc setComputePipelineState:eng->pso_moe_prefill_dn];
    [enc setBuffer:eng->buf_core offset:L.moe_down.q.offset atIndex:0];
    [enc setBuffer:eng->buf_core offset:L.moe_down.sb.offset atIndex:1];
    [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:2];
    [enc setBuffer:eng->buf_sorted_tok offset:0 atIndex:3];
    [enc setBuffer:eng->buf_sorted_sl offset:0 atIndex:4];
    [enc setBuffer:eng->buf_top_w offset:0 atIndex:5];
    [enc setBuffer:eng->buf_moe_tiles offset:0 atIndex:6];
    [enc setBuffer:eng->buf_moe_slot offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(64, num_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    barrier(enc);

    [enc setComputePipelineState:eng->pso_moe_prefill_red];
    [enc setBuffer:eng->buf_moe_slot offset:0 atIndex:0];
    [enc setBuffer:H_buf offset:0 atIndex:1];
    [enc setBuffer:eng->buf_inj_w offset:0 atIndex:2];
    [enc setBytes:&M length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(2048 / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier(enc);
}

// ============================================================================
// Core Forward Pass (Single Concurrent Command Buffer for M=1..8!)
// ============================================================================

struct L39TailCapture {
    float* H_post_attn = nullptr;
    float* mlp_mixed   = nullptr;
    float* mlp_inj_w   = nullptr;
    float* routed_out  = nullptr;
    float* shared_out  = nullptr;
    float* final_h     = nullptr;
};

static void encode_mtp_gpu_filter(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc, uint32_t M_logits, float temperature
) {
    uint32_t vocab_n = kVocabSize;
    barrier(enc);
    [enc setComputePipelineState:eng->pso_mtp_argmax_p1];
    [enc setBuffer:eng->buf_logits offset:0 atIndex:0];
    [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:1];
    [enc setBuffer:eng->buf_samp_part_i offset:0 atIndex:2];
    [enc setBytes:&vocab_n length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(128, M_logits, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier(enc);

    [enc setComputePipelineState:eng->pso_mtp_argmax_p2];
    [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:0];
    [enc setBuffer:eng->buf_samp_part_i offset:0 atIndex:1];
    [enc setBuffer:eng->buf_mtp_meta offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, M_logits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (temperature > 1e-6f) {
        barrier(enc);
        [enc setComputePipelineState:eng->pso_mtp_filter_p1];
        [enc setBuffer:eng->buf_logits offset:0 atIndex:0];
        [enc setBuffer:eng->buf_mtp_meta offset:0 atIndex:1];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:2];
        [enc setBuffer:eng->buf_samp_part_h offset:0 atIndex:3];
        [enc setBuffer:eng->buf_samp_cand_p offset:0 atIndex:4];
        [enc setBuffer:eng->buf_samp_cand_i offset:0 atIndex:5];
        [enc setBytes:&vocab_n length:4 atIndex:6];
        [enc setBytes:&temperature length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(128, M_logits, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_mtp_filter_p2];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:0];
        [enc setBuffer:eng->buf_samp_part_h offset:0 atIndex:1];
        [enc setBuffer:eng->buf_mtp_meta offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, M_logits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void forward_main_chunk(
    Qwen4Engine* eng,
    const int* tokens,
    uint32_t M,
    uint32_t pos_start,
    bool compute_all_logits,
    bool save_mtp_snapshots,
    float* dbg_l0 = nullptr,
    float* dbg_l1 = nullptr,
    float* dbg_l3 = nullptr,
    float* dbg_l39 = nullptr,
    float* dbg_final_h = nullptr,
    L39TailCapture* cap = nullptr,
    float mtp_filter_temp = -1.0f,
    const float* chunk_vis_embeds = nullptr,
    const uint8_t* chunk_vis_mask = nullptr,
    bool pos_thw_prepopulated = false
) {
    if (!qwen4_ensure_kv_capacity(eng, pos_start + M)) return;
    int* tin = (int*)eng->buf_token_in.contents;
    int* hist = (int*)eng->buf_token_hist.contents;
    for (uint32_t t = 0; t < M; t++) {
        tin[t] = tokens[t];
        hist[pos_start + t + 2] = tokens[t];
    }
    if (eng->use_mrope_active && !pos_thw_prepopulated) {
        uint32_t* pthw = (uint32_t*)eng->buf_pos_thw.contents;
        for (uint32_t t = 0; t < M; t++) {
            uint32_t rp = (uint32_t)((int)(pos_start + t) + eng->mrope_delta);
            uint32_t* dst = pthw + (size_t)(pos_start + t) * 4u;
            dst[0] = rp; dst[1] = rp; dst[2] = rp; dst[3] = 0u;
        }
    }
    double t_ple0 = now_sec();
    // 16-row PLE Q4/Q8 lookup on CPU directly from mmap (1 KB/tok, avoids 10.56 GB GPU buffer churn in MTP!)
    compute_ple_emb_cpu(eng, pos_start, M);
    double t_ple1 = now_sec();
    eng->last_ple_sec = t_ple1 - t_ple0;

    bool use_grouped_moe = (M > 8);
    bool want_dbg = (dbg_l0 || dbg_l1 || dbg_l3 || dbg_l39 || dbg_final_h || cap != nullptr);
    bool use_fused_dn_m1 = (M == 1 && !save_mtp_snapshots);
    bool use_fused_dn_m2 = (M == 2);
    bool use_unretained  = (!use_grouped_moe && !want_dbg);

    id<MTLCommandBuffer> cb0 = nil;
    id<MTLCommandBuffer> cb = use_unretained ? [eng->queue commandBufferWithUnretainedReferences] : [eng->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    // 1. Embed + 4-stream HC init (with optional multimodal vision embedding scatter)
    if (chunk_vis_embeds && chunk_vis_mask) {
        memcpy(eng->buf_vis_embeds.contents, chunk_vis_embeds, (size_t)M * 2048u * sizeof(float));
        memcpy(eng->buf_vis_mask.contents, chunk_vis_mask, (size_t)M);
        [enc setComputePipelineState:eng->pso_embed_hc_init_mm];
        [enc setBuffer:eng->buf_token_in offset:0 atIndex:0];
        [enc setBuffer:eng->buf_core offset:eng->w_embed.offset atIndex:1];
        [enc setBuffer:eng->buf_vis_embeds offset:0 atIndex:2];
        [enc setBuffer:eng->buf_vis_mask offset:0 atIndex:3];
        [enc setBuffer:eng->buf_H offset:0 atIndex:4];
        [enc setBytes:&M length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(2048 / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:eng->pso_embed_hc_init];
        [enc setBuffer:eng->buf_token_in offset:0 atIndex:0];
        [enc setBuffer:eng->buf_core offset:eng->w_embed.offset atIndex:1];
        [enc setBuffer:eng->buf_H offset:0 atIndex:2];
        [enc setBytes:&M length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(2048 / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier(enc);

    // 2. All 40 Decoder Layers
    for (uint32_t i = 0; i < kNumLayers; i++) {
        const LayerRefs& L = eng->layers[i];

        if (i == 1) {
            // buf_ple_emb already populated on CPU -> key_proj and value_proj run CONCURRENTLY!
            encode_q4_linear(eng, enc, eng->w_ple_key, eng->buf_ple_emb, 0, eng->buf_qkv_act, 0, M, 8192, 2048);
            encode_q4_linear(eng, enc, eng->w_ple_val, eng->buf_ple_emb, 0, eng->buf_proj_out, 0, M, 2048, 2048);
            barrier(enc);

            [enc setComputePipelineState:eng->pso_ple_gate_norm];
            [enc setBuffer:eng->buf_H offset:0 atIndex:0];
            [enc setBuffer:eng->buf_qkv_act offset:0 atIndex:1];
            [enc setBuffer:eng->buf_proj_out offset:0 atIndex:2];
            [enc setBuffer:eng->buf_core offset:eng->w_ple_nk.offset atIndex:3];
            [enc setBuffer:eng->buf_core offset:eng->w_ple_nq.offset atIndex:4];
            [enc setBuffer:eng->buf_core offset:eng->w_ple_nc.offset atIndex:5];
            [enc setBuffer:eng->buf_ple_gv offset:0 atIndex:6];
            [enc setBuffer:eng->buf_ple_gvn offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);

            uint32_t ple_save_all = save_mtp_snapshots ? ((M == 2) ? 2u : 1u) : 0u;
            [enc setComputePipelineState:eng->pso_ple_conv_add];
            [enc setBuffer:eng->buf_H offset:0 atIndex:0];
            [enc setBuffer:eng->buf_ple_gv offset:0 atIndex:1];
            [enc setBuffer:eng->buf_ple_gvn offset:0 atIndex:2];
            [enc setBuffer:eng->buf_core offset:eng->w_ple_conv.offset atIndex:3];
            [enc setBuffer:eng->buf_ple_conv offset:0 atIndex:4];
            [enc setBuffer:(save_mtp_snapshots ? eng->buf_ple_conv_bak : eng->buf_ple_conv) offset:0 atIndex:5];
            [enc setBytes:&M length:4 atIndex:6];
            [enc setBytes:&ple_save_all length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(8192 / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);
        }

        // Attn HC pre-mix
        encode_hc_pre_mix(eng, enc, L.attn_hc, eng->buf_H, M, true);

        if (!L.is_full_attn) {
            size_t S_off         = (size_t)L.lin_idx * 32u * 128u * 128u * kDnStateBytes;
            size_t conv_off      = (size_t)L.lin_idx * 3u * 8192u * sizeof(float);
            size_t S_snap_off    = (size_t)L.lin_idx * (kMaxMtpK + 1) * 32u * 128u * 128u * kDnStateBytes;
            size_t conv_snap_off = (size_t)L.lin_idx * (kMaxMtpK + 1) * 3u * 8192u * sizeof(float);
            uint32_t save_all = save_mtp_snapshots ? ((M == 2) ? 2u : 1u) : 0u;

            // in_ab (Wave 0!) and in_qkvz are 100% independent -> run CONCURRENTLY!
            if (M == 1) {
                [enc setComputePipelineState:eng->pso_lin_ab_m1_sk4];
                [enc setBuffer:eng->buf_core offset:L.lin_ab.offset atIndex:0];
                [enc setBuffer:eng->buf_mixed offset:0 atIndex:1];
                [enc setBuffer:eng->buf_ab offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                encode_q4_linear(eng, enc, L.lin_qkvz, eng->buf_mixed, 0, eng->buf_qkvz, 0, 1, 12288, 2048);
            } else {
                encode_q4_linear(eng, enc, L.lin_qkvz, eng->buf_mixed, 0, eng->buf_qkvz, 0, M, 12288, 2048);
                [enc setComputePipelineState:eng->pso_lin_ab];
                [enc setBuffer:eng->buf_core offset:L.lin_ab.offset atIndex:0];
                [enc setBuffer:eng->buf_mixed offset:0 atIndex:1];
                [enc setBuffer:eng->buf_ab offset:0 atIndex:2];
                [enc setBytes:&M length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(16, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier(enc);

            if (use_fused_dn_m1) {
                // FUSED 1-TG-per-head 16B-coalesced DeltaNet (exact same kernel as pipelined decode -> 100% bit-exact parity!)
                [enc setComputePipelineState:eng->pso_dn_conv_step_fused_1tg_m1_pipe];
                [enc setBuffer:eng->buf_qkvz offset:0 atIndex:0];
                [enc setBuffer:eng->buf_core offset:L.lin_conv.offset atIndex:1];
                [enc setBuffer:eng->buf_dn_conv offset:conv_off atIndex:2];
                [enc setBuffer:eng->buf_dn_conv_alt offset:conv_off atIndex:3];
                [enc setBuffer:eng->buf_ab offset:0 atIndex:4];
                [enc setBuffer:eng->buf_core offset:L.lin_neg_exp_A.offset atIndex:5];
                [enc setBuffer:eng->buf_core offset:L.lin_dt_bias.offset atIndex:6];
                [enc setBuffer:eng->buf_dn_S offset:S_off atIndex:7];
                [enc setBuffer:eng->buf_core offset:L.lin_norm.offset atIndex:8];
                [enc setBuffer:eng->buf_core_out offset:0 atIndex:9];
                [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                barrier(enc);
            } else if (use_fused_dn_m2) {
                // FUSED 1-TG-per-head 16B-coalesced M=2 DeltaNet (reads S ONCE, saves snap[0] only, 3.5x faster!)
                uint32_t save_sn0 = save_mtp_snapshots ? 1u : 0u;
                [enc setComputePipelineState:eng->pso_dn_conv_step_fused_1tg_m2_snap];
                [enc setBuffer:eng->buf_qkvz offset:0 atIndex:0];
                [enc setBuffer:eng->buf_core offset:L.lin_conv.offset atIndex:1];
                [enc setBuffer:eng->buf_dn_conv offset:conv_off atIndex:2];
                [enc setBuffer:eng->buf_dn_conv_alt offset:conv_off atIndex:3];
                [enc setBuffer:(save_mtp_snapshots ? eng->buf_dn_conv_snap : eng->buf_dn_conv_alt)
                        offset:(save_mtp_snapshots ? conv_snap_off : conv_off) atIndex:4];
                [enc setBuffer:eng->buf_ab offset:0 atIndex:5];
                [enc setBuffer:eng->buf_core offset:L.lin_neg_exp_A.offset atIndex:6];
                [enc setBuffer:eng->buf_core offset:L.lin_dt_bias.offset atIndex:7];
                [enc setBuffer:eng->buf_dn_S offset:S_off atIndex:8];
                [enc setBuffer:(save_mtp_snapshots ? eng->buf_dn_S_snap : eng->buf_dn_S)
                        offset:(save_mtp_snapshots ? S_snap_off : S_off) atIndex:9];
                [enc setBuffer:eng->buf_core offset:L.lin_norm.offset atIndex:10];
                [enc setBuffer:eng->buf_core_out offset:0 atIndex:11];
                [enc setBytes:&save_sn0 length:4 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                barrier(enc);
            } else {
                // Causal conv1d + SiLU
                [enc setComputePipelineState:eng->pso_dn_conv];
                [enc setBuffer:eng->buf_qkvz offset:0 atIndex:0];
                [enc setBuffer:eng->buf_core offset:L.lin_conv.offset atIndex:1];
                [enc setBuffer:eng->buf_dn_conv offset:conv_off atIndex:2];
                [enc setBuffer:(save_mtp_snapshots ? eng->buf_dn_conv_snap : eng->buf_dn_conv)
                        offset:(save_mtp_snapshots ? conv_snap_off : conv_off) atIndex:3];
                [enc setBuffer:eng->buf_qkv_act offset:0 atIndex:4];
                [enc setBytes:&M length:4 atIndex:5];
                [enc setBytes:&save_all length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(8192 / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);

                // Ultra-fast 256-TG DeltaNet recurrent update (BF16 S storage, FP32 math!)
                [enc setComputePipelineState:eng->pso_dn_step];
                [enc setBuffer:eng->buf_qkv_act offset:0 atIndex:0];
                [enc setBuffer:eng->buf_ab offset:0 atIndex:1];
                [enc setBuffer:eng->buf_core offset:L.lin_neg_exp_A.offset atIndex:2];
                [enc setBuffer:eng->buf_core offset:L.lin_dt_bias.offset atIndex:3];
                [enc setBuffer:eng->buf_dn_S offset:S_off atIndex:4];
                [enc setBuffer:(save_mtp_snapshots ? eng->buf_dn_S_snap : eng->buf_dn_S)
                        offset:(save_mtp_snapshots ? S_snap_off : S_off) atIndex:5];
                [enc setBuffer:eng->buf_dn_raw_out offset:0 atIndex:6];
                [enc setBytes:&M length:4 atIndex:7];
                [enc setBytes:&save_all length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(8, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(enc);

                // 32-TG RMSNormGated(sigmoid) -> buf_core_out
                [enc setComputePipelineState:eng->pso_dn_norm];
                [enc setBuffer:eng->buf_dn_raw_out offset:0 atIndex:0];
                [enc setBuffer:eng->buf_qkvz offset:0 atIndex:1];
                [enc setBuffer:eng->buf_core offset:L.lin_norm.offset atIndex:2];
                [enc setBuffer:eng->buf_core_out offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(enc);
            }

            // out_proj + HC inject
            encode_out_proj_and_hc_inject(eng, enc, L.lin_out, eng->buf_core_out, eng->buf_H, M, 4096);
        } else {
            int fl = L.full_idx;
            encode_full_attn_block(
                eng, enc, L, eng->buf_H,
                eng->buf_kv_k[fl], 0, eng->buf_kv_v[fl], 0,
                eng->buf_idx_k_raw[fl], 0, eng->buf_idx_k_comp[fl], 0,
                pos_start, M
            );
        }

        // MLP HC pre-mix
        encode_hc_pre_mix(eng, enc, L.mlp_hc, eng->buf_H, M, true);

        if (cap && i == kNumLayers - 1) {
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cap->H_post_attn) memcpy(cap->H_post_attn, eng->buf_H.contents, (size_t)M * 8192u * sizeof(float));
            if (cap->mlp_mixed) {
                const __fp16* mp = (const __fp16*)eng->buf_mixed.contents;
                for (size_t k = 0; k < (size_t)M * 2048u; k++) cap->mlp_mixed[k] = (float)mp[k];
            }
            if (cap->mlp_inj_w) memcpy(cap->mlp_inj_w, eng->buf_inj_w.contents, (size_t)M * 4u * sizeof(float));
            cb = [eng->queue commandBuffer];
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        }

        // Sparse MoE
        if (use_grouped_moe) {
            run_moe_prefill_grouped(eng, cb, enc, L, eng->buf_H, M);
        } else {
            encode_moe_m1_or_dedup(eng, enc, L, eng->buf_H, M);
        }

        // Early-commit CB #0 after Layer 3 so GPU starts Layers 0..3 WHILE CPU encodes Layers 4..39!
        if (!use_grouped_moe && !want_dbg && i == 3) {
            [enc endEncoding];
            [cb commit];
            cb0 = cb;
            cb = [eng->queue commandBufferWithUnretainedReferences];
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        }

        if (want_dbg && ((i == 0 && dbg_l0) || (i == 1 && dbg_l1) || (i == 3 && dbg_l3) || (i == 39 && dbg_l39))) {
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const float* hp = (const float*)eng->buf_H.contents + (size_t)(M - 1) * 8192u;
            if (i == 0 && dbg_l0) memcpy(dbg_l0, hp, 8192 * sizeof(float));
            if (i == 1 && dbg_l1) memcpy(dbg_l1, hp, 8192 * sizeof(float));
            if (i == 3 && dbg_l3) memcpy(dbg_l3, hp, 8192 * sizeof(float));
            if (i == 39 && dbg_l39) memcpy(dbg_l39, hp, 8192 * sizeof(float));
            cb = [eng->queue commandBuffer];
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        }
    }

    // 3. Final HC Mixer + lm_head
    encode_hc_pre_mix(eng, enc, eng->w_final_hc, eng->buf_H, M, false);
    if (compute_all_logits || M == 1) {
        encode_q4_linear(eng, enc, eng->w_lm_head, eng->buf_mixed, 0, eng->buf_logits, 0, M, kVocabSize, 2048);
        if (mtp_filter_temp >= 0.0f && M <= kMaxMtpK + 1) {
            encode_mtp_gpu_filter(eng, enc, M, mtp_filter_temp);
        }
    } else {
        encode_q4_linear(eng, enc, eng->w_lm_head, eng->buf_mixed, (size_t)(M - 1) * 2048u * sizeof(uint16_t),
                         eng->buf_logits, 0, 1, kVocabSize, 2048);
        if (mtp_filter_temp >= 0.0f) {
            encode_mtp_gpu_filter(eng, enc, 1, mtp_filter_temp);
        }
    }

    [enc endEncoding];
    double t_enc1 = now_sec();
    eng->last_enc_sec = t_enc1 - t_ple1;
    [cb commit];
    [cb waitUntilCompleted];
    eng->last_gpu_sec = (cb0 ? (cb0.GPUEndTime - cb0.GPUStartTime) : 0.0) + (cb.GPUEndTime - cb.GPUStartTime);

    if (use_fused_dn_m1 || use_fused_dn_m2) {
        std::swap(eng->buf_dn_conv, eng->buf_dn_conv_alt);
    }

    if (dbg_final_h) {
        const __fp16* mp = (const __fp16*)eng->buf_mixed.contents + (size_t)(M - 1) * 2048u;
        for (uint32_t d = 0; d < 2048; d++) dbg_final_h[d] = (float)mp[d];
    }
    if (cap) {
        if (cap->routed_out || cap->shared_out) {
            const float* sl = (const float*)eng->buf_moe_slot.contents;
            for (uint32_t t = 0; t < M; t++) {
                const float* base = sl + (size_t)t * 9u * 2048u;
                if (cap->routed_out) {
                    float* dst = cap->routed_out + (size_t)t * 2048u;
                    for (uint32_t d = 0; d < 2048u; d++) {
                        float s = 0.0f;
                        for (uint32_t e = 0; e < 8u; e++) s += base[(size_t)e * 2048u + d];
                        dst[d] = s;
                    }
                }
                if (cap->shared_out) {
                    memcpy(cap->shared_out + (size_t)t * 2048u, base + 8u * 2048u, 2048u * sizeof(float));
                }
            }
        }
        if (cap->final_h) {
            const __fp16* mp = (const __fp16*)eng->buf_mixed.contents;
            for (size_t k = 0; k < (size_t)M * 2048u; k++) cap->final_h[k] = (float)mp[k];
        }
    }
}

// ============================================================================
// Zero-Bubble Pipelined M=1 Decode Encoder (1 Unretained CB: GPU PLE + 40L + GPU Sampling!)
// ============================================================================

static void encode_full_attn_block_m1_pipe(
    Qwen4Engine* eng, id<MTLComputeCommandEncoder> enc,
    const LayerRefs& L, id<MTLBuffer> H_buf,
    id<MTLBuffer> kv_k, size_t kv_k_off,
    id<MTLBuffer> kv_v, size_t kv_v_off,
    id<MTLBuffer> idx_raw, size_t idx_raw_off,
    id<MTLBuffer> idx_comp, size_t idx_comp_off,
    uint32_t pos
) {
    encode_q4_linear(eng, enc, L.attn_qkv_idx, eng->buf_mixed, 0, eng->buf_qkvz, 0, 1, 9856, 2048);
    barrier(enc);

    [enc setComputePipelineState:eng->pso_qsa_prep_m1_pipe];
    [enc setBuffer:eng->buf_qkvz offset:0 atIndex:0];
    [enc setBuffer:eng->buf_core offset:L.attn_q_norm.offset atIndex:1];
    [enc setBuffer:eng->buf_core offset:L.attn_k_norm.offset atIndex:2];
    [enc setBuffer:eng->buf_core offset:L.attn_idx_q_norm.offset atIndex:3];
    [enc setBuffer:eng->buf_core offset:L.attn_idx_k_norm.offset atIndex:4];
    [enc setBuffer:eng->buf_q offset:0 atIndex:5];
    [enc setBuffer:eng->buf_gate offset:0 atIndex:6];
    [enc setBuffer:kv_k offset:kv_k_off atIndex:7];
    [enc setBuffer:kv_v offset:kv_v_off atIndex:8];
    [enc setBuffer:eng->buf_idx_q offset:0 atIndex:9];
    [enc setBuffer:idx_raw offset:idx_raw_off atIndex:10];
    [enc setBuffer:idx_comp offset:idx_comp_off atIndex:11];
    int32_t rd = eng->mrope_delta;
    [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:12];
    [enc setBytes:&pos length:4 atIndex:13];
    [enc setBytes:&rd length:4 atIndex:14];
    [enc dispatchThreadgroups:MTLSizeMake(23, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier(enc);

    bool need_sparse = (pos + 1u > 2051u);

    uint32_t M1 = 1u;
    if (need_sparse) {
        encode_qsa_topk_dispatch(eng, enc, idx_comp, idx_comp_off, eng->buf_decode_ctrl, pos, M1);
    }

    if (pos >= 255u) {
        uint32_t n_splits = (pos >= 512u) ? 16u : 8u;
        [enc setComputePipelineState:eng->pso_qsa_splitkv];
        [enc setBuffer:eng->buf_q offset:0 atIndex:0];
        [enc setBuffer:kv_k offset:kv_k_off atIndex:1];
        [enc setBuffer:kv_v offset:kv_v_off atIndex:2];
        [enc setBuffer:eng->buf_topk_grp offset:0 atIndex:3];
        [enc setBuffer:eng->buf_qsa_part_m offset:0 atIndex:4];
        [enc setBuffer:eng->buf_qsa_part_l offset:0 atIndex:5];
        [enc setBuffer:eng->buf_qsa_part_o offset:0 atIndex:6];
        [enc setBytes:&pos length:4 atIndex:7];
        [enc setBytes:&n_splits length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_splits, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_qsa_reduce];
        [enc setBuffer:eng->buf_qsa_part_m offset:0 atIndex:0];
        [enc setBuffer:eng->buf_qsa_part_l offset:0 atIndex:1];
        [enc setBuffer:eng->buf_qsa_part_o offset:0 atIndex:2];
        [enc setBuffer:eng->buf_gate offset:0 atIndex:3];
        [enc setBuffer:eng->buf_core_out offset:0 atIndex:4];
        [enc setBytes:&n_splits length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
    } else {
        [enc setComputePipelineState:eng->pso_qsa_attn];
        [enc setBuffer:eng->buf_q offset:0 atIndex:0];
        [enc setBuffer:eng->buf_gate offset:0 atIndex:1];
        [enc setBuffer:kv_k offset:kv_k_off atIndex:2];
        [enc setBuffer:kv_v offset:kv_v_off atIndex:3];
        [enc setBuffer:eng->buf_topk_grp offset:0 atIndex:4];
        [enc setBuffer:eng->buf_core_out offset:0 atIndex:5];
        [enc setBytes:&pos length:4 atIndex:6];
        [enc setBytes:&M1 length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
    }

    encode_out_proj_and_hc_inject(eng, enc, L.attn_o, eng->buf_core_out, H_buf, 1, 4096);
}

static id<MTLCommandBuffer> encode_decode_m1_pipelined_cb(
    Qwen4Engine* eng,
    uint32_t pos,
    uint32_t conv_parity,
    uint32_t step_slot,
    uint32_t logits_slot,
    uint32_t is_last,
    float temperature,
    float top_p,
    int top_k,
    float rand_u01
) {
    // Unretained references eliminates ~6,400 ARC retain/release calls per token!
    id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    id<MTLBuffer> conv_in  = (conv_parity == 0u) ? eng->buf_dn_conv     : eng->buf_dn_conv_alt;
    id<MTLBuffer> conv_out = (conv_parity == 0u) ? eng->buf_dn_conv_alt : eng->buf_dn_conv;

    // 1. Embed + GPU PLE Q4 lookup run CONCURRENTLY (PLE Q4 adds 0.000 ms to critical path!)
    uint32_t M1 = 1u;
    [enc setComputePipelineState:eng->pso_embed_hc_init];
    [enc setBuffer:eng->buf_token_in offset:0 atIndex:0];
    [enc setBuffer:eng->buf_core offset:eng->w_embed.offset atIndex:1];
    [enc setBuffer:eng->buf_H offset:0 atIndex:2];
    [enc setBytes:&M1 length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(2048 / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    int eos_ple = kEosPleId;
    [enc setComputePipelineState:eng->pso_ple_lookup_q4];
    [enc setBuffer:eng->buf_token_hist offset:0 atIndex:0];
    [enc setBuffer:eng->buf_core offset:eng->w_ple_mult.offset atIndex:1];
    [enc setBuffer:eng->buf_core offset:eng->w_ple_offs.offset atIndex:2];
    [enc setBuffer:eng->buf_core offset:eng->w_ple_vs.offset atIndex:3];
    [enc setBuffer:eng->buf_ple offset:eng->w_ple_q.offset atIndex:4];
    [enc setBuffer:eng->buf_ple offset:eng->w_ple_s.offset atIndex:5];
    [enc setBuffer:eng->buf_ple_emb offset:0 atIndex:6];
    [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:7];
    [enc setBytes:&pos length:4 atIndex:8];
    [enc setBytes:&eos_ple length:4 atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    barrier(enc);

    // 2. All 40 Decoder Layers in ONE single concurrent command buffer (zero CB-split bubble!)
    for (uint32_t i = 0; i < kNumLayers; i++) {
        const LayerRefs& L = eng->layers[i];

        if (i == 1) {
            encode_q4_linear(eng, enc, eng->w_ple_key, eng->buf_ple_emb, 0, eng->buf_qkv_act, 0, 1, 8192, 2048);
            encode_q4_linear(eng, enc, eng->w_ple_val, eng->buf_ple_emb, 0, eng->buf_proj_out, 0, 1, 2048, 2048);
            barrier(enc);

            [enc setComputePipelineState:eng->pso_ple_gate_norm];
            [enc setBuffer:eng->buf_H offset:0 atIndex:0];
            [enc setBuffer:eng->buf_qkv_act offset:0 atIndex:1];
            [enc setBuffer:eng->buf_proj_out offset:0 atIndex:2];
            [enc setBuffer:eng->buf_core offset:eng->w_ple_nk.offset atIndex:3];
            [enc setBuffer:eng->buf_core offset:eng->w_ple_nq.offset atIndex:4];
            [enc setBuffer:eng->buf_core offset:eng->w_ple_nc.offset atIndex:5];
            [enc setBuffer:eng->buf_ple_gv offset:0 atIndex:6];
            [enc setBuffer:eng->buf_ple_gvn offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);

            [enc setComputePipelineState:eng->pso_ple_conv_add_m1_pipe];
            [enc setBuffer:eng->buf_H offset:0 atIndex:0];
            [enc setBuffer:eng->buf_ple_gv offset:0 atIndex:1];
            [enc setBuffer:eng->buf_ple_gvn offset:0 atIndex:2];
            [enc setBuffer:eng->buf_core offset:eng->w_ple_conv.offset atIndex:3];
            [enc setBuffer:eng->buf_ple_conv offset:0 atIndex:4];
            [enc setBuffer:eng->buf_ple_conv offset:0 atIndex:5];
            [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:6];
            [enc setBytes:&M1 length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(8192 / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);
        }

        encode_hc_pre_mix(eng, enc, L.attn_hc, eng->buf_H, 1, true);

        if (!L.is_full_attn) {
            size_t S_off    = (size_t)L.lin_idx * 32u * 128u * 128u * kDnStateBytes;
            size_t conv_off = (size_t)L.lin_idx * 3u * 8192u * sizeof(float);

            [enc setComputePipelineState:eng->pso_lin_ab_m1_sk4];
            [enc setBuffer:eng->buf_core offset:L.lin_ab.offset atIndex:0];
            [enc setBuffer:eng->buf_mixed offset:0 atIndex:1];
            [enc setBuffer:eng->buf_ab offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            encode_q4_linear(eng, enc, L.lin_qkvz, eng->buf_mixed, 0, eng->buf_qkvz, 0, 1, 12288, 2048);
            barrier(enc);

            // FUSED 1-TG-per-head DeltaNet (Conv + SiLU + L2Norm + BF16 State + RMSNormGated -> ZERO 30x norm barriers!)
            [enc setComputePipelineState:eng->pso_dn_conv_step_fused_1tg_m1_pipe];
            [enc setBuffer:eng->buf_qkvz offset:0 atIndex:0];
            [enc setBuffer:eng->buf_core offset:L.lin_conv.offset atIndex:1];
            [enc setBuffer:conv_in offset:conv_off atIndex:2];
            [enc setBuffer:conv_out offset:conv_off atIndex:3];
            [enc setBuffer:eng->buf_ab offset:0 atIndex:4];
            [enc setBuffer:eng->buf_core offset:L.lin_neg_exp_A.offset atIndex:5];
            [enc setBuffer:eng->buf_core offset:L.lin_dt_bias.offset atIndex:6];
            [enc setBuffer:eng->buf_dn_S offset:S_off atIndex:7];
            [enc setBuffer:eng->buf_core offset:L.lin_norm.offset atIndex:8];
            [enc setBuffer:eng->buf_core_out offset:0 atIndex:9];
            [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            barrier(enc);

            encode_out_proj_and_hc_inject(eng, enc, L.lin_out, eng->buf_core_out, eng->buf_H, 1, 4096);
        } else {
            int fl = L.full_idx;
            encode_full_attn_block_m1_pipe(
                eng, enc, L, eng->buf_H,
                eng->buf_kv_k[fl], 0, eng->buf_kv_v[fl], 0,
                eng->buf_idx_k_raw[fl], 0, eng->buf_idx_k_comp[fl], 0,
                pos
            );
        }

        encode_hc_pre_mix(eng, enc, L.mlp_hc, eng->buf_H, 1, true);
        encode_moe_m1_or_dedup(eng, enc, L, eng->buf_H, 1);
    }

    // 3. Final HC + lm_head into double-buffered logits slot
    size_t logits_off = (size_t)logits_slot * kVocabSize * sizeof(float);
    encode_hc_pre_mix(eng, enc, eng->w_final_hc, eng->buf_H, 1, false);
    encode_q4_linear(eng, enc, eng->w_lm_head, eng->buf_mixed, 0, eng->buf_logits, logits_off, 1, kVocabSize, 2048);
    barrier(enc);

    // 4. 100% GPU Sampling (directly writes token_in[0] & token_hist[next_pos+2] for NEXT pipelined CB!)
    uint32_t vocab_n  = kVocabSize;
    uint32_t next_pos = pos + 1u;
    if (temperature <= 1e-6f) {
        [enc setComputePipelineState:eng->pso_gpu_argmax_p1];
        [enc setBuffer:eng->buf_logits offset:logits_off atIndex:0];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:1];
        [enc setBuffer:eng->buf_samp_part_i offset:0 atIndex:2];
        [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:3];
        [enc setBytes:&vocab_n length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_gpu_argmax_p2];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:0];
        [enc setBuffer:eng->buf_samp_part_i offset:0 atIndex:1];
        [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:2];
        [enc setBuffer:eng->buf_token_in offset:0 atIndex:3];
        [enc setBuffer:eng->buf_token_hist offset:0 atIndex:4];
        [enc setBuffer:eng->buf_step_res offset:0 atIndex:5];
        [enc setBuffer:eng->buf_cancel_flag offset:0 atIndex:6];
        [enc setBytes:&next_pos length:4 atIndex:7];
        [enc setBytes:&step_slot length:4 atIndex:8];
        [enc setBytes:&is_last length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:eng->pso_gpu_sample_max_p1];
        [enc setBuffer:eng->buf_logits offset:logits_off atIndex:0];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:1];
        [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:2];
        [enc setBytes:&vocab_n length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_gpu_sample_max_p2];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:0];
        [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:eng->pso_gpu_sample_filt_p1];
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

        [enc setComputePipelineState:eng->pso_gpu_sample_fin];
        [enc setBuffer:eng->buf_samp_part_v offset:0 atIndex:0];
        [enc setBuffer:eng->buf_samp_part_h offset:0 atIndex:1];
        [enc setBuffer:eng->buf_samp_cand_p offset:0 atIndex:2];
        [enc setBuffer:eng->buf_samp_cand_i offset:0 atIndex:3];
        [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:4];
        [enc setBuffer:eng->buf_token_in offset:0 atIndex:5];
        [enc setBuffer:eng->buf_token_hist offset:0 atIndex:6];
        [enc setBuffer:eng->buf_step_res offset:0 atIndex:7];
        [enc setBuffer:eng->buf_cancel_flag offset:0 atIndex:8];
        [enc setBytes:&top_p length:4 atIndex:9];
        [enc setBytes:&top_k length:4 atIndex:10];
        [enc setBytes:&rand_u01 length:4 atIndex:11];
        [enc setBytes:&next_pos length:4 atIndex:12];
        [enc setBytes:&step_slot length:4 atIndex:13];
        [enc setBytes:&is_last length:4 atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    return cb;
}

// ============================================================================
// MTP Forward Pass (1 full-attention + MoE layer + HC mixer + shared lm_head)
// ============================================================================

static void encode_deltanet_snapshot_blit(Qwen4Engine* eng, id<MTLCommandBuffer> cb, uint32_t accept_idx) {
    const size_t S_layer = 32u * 128u * 128u * kDnStateBytes;
    const size_t C_layer = 3u * 8192u * sizeof(float);
    const size_t ple_sz  = 9u * 8192u * sizeof(float);
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (uint32_t l = 0; l < 30; l++) {
        [blit copyFromBuffer:eng->buf_dn_S_snap
                sourceOffset:(l * (kMaxMtpK + 1) + accept_idx) * S_layer
                    toBuffer:eng->buf_dn_S
           destinationOffset:l * S_layer
                        size:S_layer];
        [blit copyFromBuffer:eng->buf_dn_conv_snap
                sourceOffset:(l * (kMaxMtpK + 1) + accept_idx) * C_layer
                    toBuffer:eng->buf_dn_conv
           destinationOffset:l * C_layer
                        size:C_layer];
    }
    [blit copyFromBuffer:eng->buf_ple_conv_bak
            sourceOffset:accept_idx * ple_sz
                toBuffer:eng->buf_ple_conv
       destinationOffset:0
                    size:ple_sz];
    [blit endEncoding];
}

static void commit_deltanet_snapshot(Qwen4Engine* eng, uint32_t accept_idx) {
    id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
    encode_deltanet_snapshot_blit(eng, cb, accept_idx);
    [cb commit];
    [cb waitUntilCompleted];
}

static void forward_mtp_step(
    Qwen4Engine* eng,
    const int* tokens,
    id<MTLBuffer> prev_H_buf,
    size_t prev_H_off,
    uint32_t M,
    uint32_t pos_start,
    bool compute_logits,
    int snap_idx = -1,
    float mtp_filter_temp = -1.0f
) {
    if (!qwen4_ensure_mtp_kv_capacity(eng, pos_start + M)) return;
    if (eng->use_mrope_active && !qwen4_ensure_kv_capacity(eng, pos_start + M)) return;
    int* tin = (int*)eng->buf_mtp_tok.contents;
    for (uint32_t t = 0; t < M; t++) tin[t] = tokens[t];
    if (eng->use_mrope_active) {
        uint32_t* pthw = (uint32_t*)eng->buf_pos_thw.contents;
        for (uint32_t t = 0; t < M; t++) {
            uint32_t p = pos_start + t;
            if (p >= eng->seq_pos && p < eng->max_seq) {
                uint32_t rp = (uint32_t)((int)p + eng->mrope_delta);
                uint32_t* dst = pthw + (size_t)p * 4u;
                dst[0] = rp; dst[1] = rp; dst[2] = rp; dst[3] = 0u;
            }
        }
    }

    id<MTLCommandBuffer> cb = (M <= 8) ? [eng->queue commandBufferWithUnretainedReferences] : [eng->queue commandBuffer];
    if (snap_idx >= 0) {
        encode_deltanet_snapshot_blit(eng, cb, (uint32_t)snap_idx);
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    [enc setComputePipelineState:eng->pso_mtp_prep];
    [enc setBuffer:eng->buf_mtp_tok offset:0 atIndex:0];
    [enc setBuffer:eng->buf_core offset:eng->w_embed.offset atIndex:1];
    [enc setBuffer:prev_H_buf offset:prev_H_off atIndex:2];
    [enc setBuffer:eng->buf_core offset:eng->w_mtp_enorm.offset atIndex:3];
    [enc setBuffer:eng->buf_core offset:eng->w_mtp_hnorm.offset atIndex:4];
    [enc setBuffer:eng->buf_mtp_enorm offset:0 atIndex:5];
    [enc setBuffer:eng->buf_mtp_hnorm offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(5, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier(enc);

    // e_proj and h_proj run CONCURRENTLY!
    encode_q4_linear(eng, enc, eng->w_mtp_eproj, eng->buf_mtp_enorm, 0, eng->buf_mtp_eproj, 0, M, 2048, 2048);
    encode_q4_linear(eng, enc, eng->w_mtp_hproj, eng->buf_mtp_hnorm, 0, eng->buf_mtp_hproj, 0, M * 4, 2048, 2048);
    barrier(enc);

    [enc setComputePipelineState:eng->pso_mtp_combine];
    [enc setBuffer:eng->buf_mtp_eproj offset:0 atIndex:0];
    [enc setBuffer:eng->buf_mtp_hproj offset:0 atIndex:1];
    [enc setBuffer:eng->buf_mtp_H offset:0 atIndex:2];
    [enc setBytes:&M length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(2048 / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier(enc);

    encode_hc_pre_mix(eng, enc, eng->mtp_layer.attn_hc, eng->buf_mtp_H, M, true);
    encode_full_attn_block(
        eng, enc, eng->mtp_layer, eng->buf_mtp_H,
        eng->buf_mtp_k, 0, eng->buf_mtp_v, 0,
        eng->buf_mtp_idx_k_raw, 0, eng->buf_mtp_idx_k_comp, 0,
        pos_start, M
    );
    encode_hc_pre_mix(eng, enc, eng->mtp_layer.mlp_hc, eng->buf_mtp_H, M, true);
    if (M > 8) {
        run_moe_prefill_grouped(eng, cb, enc, eng->mtp_layer, eng->buf_mtp_H, M);
    } else {
        encode_moe_m1_or_dedup(eng, enc, eng->mtp_layer, eng->buf_mtp_H, M);
    }

    if (compute_logits) {
        encode_hc_pre_mix(eng, enc, eng->w_mtp_final_hc, eng->buf_mtp_H, M, false);
        encode_q4_linear(eng, enc, eng->w_lm_head, eng->buf_mixed, (size_t)(M - 1) * 2048u * sizeof(uint16_t),
                         eng->buf_logits, 0, 1, kVocabSize, 2048);
        if (mtp_filter_temp >= 0.0f) {
            encode_mtp_gpu_filter(eng, enc, 1, mtp_filter_temp);
        }
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    eng->last_gpu_sec = cb.GPUEndTime - cb.GPUStartTime;
}

// ============================================================================
// Sampling (SIMD-Friendly Fast Scan + O(K) Sparse Rejection Sampling for MTP!)
// ============================================================================

struct SparseProb { int id; float p; };
using SparseDist = std::vector<SparseProb>;

static inline float find_max_logit_fast(const float* logits) {
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    uint32_t i = 0;
    for (; i + 4u <= kVocabSize; i += 4u) {
        m0 = std::max(m0, logits[i + 0u]);
        m1 = std::max(m1, logits[i + 1u]);
        m2 = std::max(m2, logits[i + 2u]);
        m3 = std::max(m3, logits[i + 3u]);
    }
    float mv = std::max(std::max(m0, m1), std::max(m2, m3));
    for (; i < kVocabSize; i++) mv = std::max(mv, logits[i]);
    return mv;
}

static inline int argmax_logits_fast(const float* logits) {
    float mv = find_max_logit_fast(logits);
    for (uint32_t i = 0; i < kVocabSize; i++) {
        if (logits[i] == mv) return (int)i;
    }
    return 0;
}

static void build_sparse_probs(
    const float* logits, float temperature, float top_p, int top_k, SparseDist& out_dist
) {
    out_dist.clear();
    if (temperature <= 1e-6f) {
        out_dist.push_back({argmax_logits_fast(logits), 1.0f});
        return;
    }
    float inv_t = 1.0f / temperature;
    float max_v = find_max_logit_fast(logits);

    struct Cand { float p; int id; };
    static thread_local std::vector<Cand> cands;
    cands.clear();
    float hi_cut = max_v - 10.0f * temperature;
    float lo_cut = max_v - 25.0f * temperature;
    double sum_all = 0.0, sum_hi = 0.0;
    uint32_t i = 0;
    for (; i + 4u <= kVocabSize; i += 4u) {
        float a = logits[i], b = logits[i + 1u], c = logits[i + 2u], d = logits[i + 3u];
        if (std::max(std::max(a, b), std::max(c, d)) < lo_cut) continue;
        float vals[4] = {a, b, c, d};
        for (uint32_t j = 0; j < 4u; j++) {
            float v = vals[j];
            if (v >= lo_cut) {
                float e = expf((v - max_v) * inv_t);
                sum_all += e;
                if (v >= hi_cut) {
                    cands.push_back({e, (int)(i + j)});
                    sum_hi += e;
                }
            }
        }
    }
    for (; i < kVocabSize; i++) {
        float v = logits[i];
        if (v >= lo_cut) {
            float e = expf((v - max_v) * inv_t);
            sum_all += e;
            if (v >= hi_cut) { cands.push_back({e, (int)i}); sum_hi += e; }
        }
    }
    bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
    bool need_full = has_top_p ? (sum_hi < (double)top_p * sum_all)
                               : (top_k > 0 ? ((int)cands.size() < top_k) : true);
    if (need_full) {
        cands.clear();
        for (uint32_t k = 0; k < kVocabSize; k++) {
            float v = logits[k];
            if (v >= lo_cut) cands.push_back({expf((v - max_v) * inv_t), (int)k});
        }
    }
    double inv_sum = 1.0 / sum_all;
    for (auto& c : cands) c.p = (float)(c.p * inv_sum);
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return (a.p > b.p) || (a.p == b.p && a.id < b.id);
    });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize(top_k);
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f; size_t keep = 0;
        for (; keep < cands.size(); keep++) { cum += cands[keep].p; if (cum >= top_p) { keep++; break; } }
        if (keep < 1) keep = 1;
        cands.resize(keep);
    }
    float new_sum = 0.0f;
    for (const auto& c : cands) new_sum += c.p;
    float inv_ns = 1.0f / new_sum;
    out_dist.reserve(cands.size());
    for (const auto& c : cands) out_dist.push_back({c.id, c.p * inv_ns});
    std::sort(out_dist.begin(), out_dist.end(), [](const SparseProb& a, const SparseProb& b) { return a.id < b.id; });
}

static inline float sparse_lookup(const SparseDist& d, int id) {
    auto it = std::lower_bound(d.begin(), d.end(), id, [](const SparseProb& a, int key) { return a.id < key; });
    return (it != d.end() && it->id == id) ? it->p : 0.0f;
}

static int sample_from_logits(
    const float* logits, float temperature, float top_p, int top_k, std::mt19937_64& rng,
    SparseDist* out_dist = nullptr
) {
    if (temperature <= 1e-6f) {
        int best = argmax_logits_fast(logits);
        if (out_dist) { out_dist->clear(); out_dist->push_back({best, 1.0f}); }
        return best;
    }
    static thread_local SparseDist tmp;
    SparseDist& dist_ref = out_dist ? *out_dist : tmp;
    build_sparse_probs(logits, temperature, top_p, top_k, dist_ref);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    float r = u01(rng), acc = 0.0f;
    for (const auto& sp : dist_ref) { acc += sp.p; if (r <= acc) return sp.id; }
    return dist_ref.back().id;
}

static int sample_sparse_residual(
    const SparseDist& target_d, const SparseDist& draft_d,
    const float* t_logits, float temperature, float top_p, int top_k,
    std::mt19937_64& rng
) {
    static thread_local SparseDist res;
    res.clear();
    double rsum = 0.0;
    size_t i = 0, j = 0;
    while (i < target_d.size()) {
        int tid = target_d[i].id;
        float pv = target_d[i].p;
        while (j < draft_d.size() && draft_d[j].id < tid) j++;
        float qv = (j < draft_d.size() && draft_d[j].id == tid) ? draft_d[j].p : 0.0f;
        float diff = pv - qv;
        if (diff > 0.0f) {
            res.push_back({tid, diff});
            rsum += diff;
        }
        i++;
    }
    if (rsum > 1e-12) {
        std::uniform_real_distribution<double> u01(0.0, rsum);
        double r = u01(rng), acc = 0.0;
        for (const auto& sp : res) { acc += sp.p; if (r <= acc) return sp.id; }
        return res.back().id;
    }
    return sample_from_logits(t_logits, temperature, top_p, top_k, rng);
}

// Ultra-fast GPU-pre-filtered sparse distribution builder (~3 us CPU vs 700 us CPU full scan!)
// Seamlessly falls back to exact CPU build_sparse_probs if >2048 candidates or hi_cut didn't cover top_p/top_k.
static void build_sparse_probs_from_gpu(
    const Qwen4Engine* eng, uint32_t slot,
    const float* fallback_logits, float temperature, float top_p, int top_k,
    SparseDist& out_dist
) {
    const MtpFilterMetaHost& meta = ((const MtpFilterMetaHost*)eng->buf_mtp_meta.contents)[slot];
    if (temperature <= 1e-6f) {
        out_dist.clear();
        out_dist.push_back({meta.argmax_id, 1.0f});
        return;
    }
    uint32_t cnt = meta.cand_cnt;
    bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
    bool need_more = has_top_p ? (meta.sum_hi < top_p * meta.sum_all)
                               : (top_k > 0 ? ((int)cnt < top_k) : true);
    bool need_fb = (cnt == 0u) || (cnt > 2048u) || !(meta.sum_all > 0.0f) || need_more;
    if (need_fb) {
        build_sparse_probs(fallback_logits, temperature, top_p, top_k, out_dist);
        return;
    }
    const float* cp = (const float*)eng->buf_samp_cand_p.contents + (size_t)slot * 2048u;
    const int*   ci = (const int*)eng->buf_samp_cand_i.contents   + (size_t)slot * 2048u;
    struct Cand { float p; int id; };
    static thread_local std::vector<Cand> cands;
    cands.resize(cnt);
    double inv_sum = 1.0 / (double)meta.sum_all;
    for (uint32_t i = 0; i < cnt; i++) cands[i] = {(float)((double)cp[i] * inv_sum), ci[i]};
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return (a.p > b.p) || (a.p == b.p && a.id < b.id);
    });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize(top_k);
    if (has_top_p) {
        float cum = 0.0f; size_t keep = 0;
        for (; keep < cands.size(); keep++) { cum += cands[keep].p; if (cum >= top_p) { keep++; break; } }
        if (keep < 1) keep = 1;
        cands.resize(keep);
    }
    float new_sum = 0.0f;
    for (const auto& c : cands) new_sum += c.p;
    float inv_ns = 1.0f / new_sum;
    out_dist.clear();
    out_dist.reserve(cands.size());
    for (const auto& c : cands) out_dist.push_back({c.id, c.p * inv_ns});
    std::sort(out_dist.begin(), out_dist.end(), [](const SparseProb& a, const SparseProb& b) { return a.id < b.id; });
}

static int sample_from_gpu_mtp(
    const Qwen4Engine* eng, uint32_t slot,
    const float* fallback_logits, float temperature, float top_p, int top_k,
    std::mt19937_64& rng, SparseDist* out_dist = nullptr
) {
    if (temperature <= 1e-6f) {
        int best = ((const MtpFilterMetaHost*)eng->buf_mtp_meta.contents)[slot].argmax_id;
        if (out_dist) { out_dist->clear(); out_dist->push_back({best, 1.0f}); }
        return best;
    }
    static thread_local SparseDist tmp;
    SparseDist& dref = out_dist ? *out_dist : tmp;
    build_sparse_probs_from_gpu(eng, slot, fallback_logits, temperature, top_p, top_k, dref);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    float r = u01(rng), acc = 0.0f;
    for (const auto& sp : dref) { acc += sp.p; if (r <= acc) return sp.id; }
    return dref.back().id;
}

// ============================================================================
// Public C API
// ============================================================================

extern "C" {

static void page_in_parallel(
    const void* ptr, size_t total,
    float p_start, float p_end, const char* stage,
    Qwen4ProgressCallback progress_cb, void* progress_ctx
) {
    if (!ptr || total == 0) return;
    madvise(const_cast<void*>(ptr), total, MADV_SEQUENTIAL);
    const uint8_t* base = (const uint8_t*)ptr;
    const int n_thr = 8;
    std::atomic<size_t> done_pages{0};
    const size_t total_pages = (total + 16383u) >> 14;
    std::atomic<uint64_t> sink{0};
    std::vector<std::thread> thrs;
    thrs.reserve(n_thr);
    for (int t = 0; t < n_thr; t++) {
        size_t p0 = (total * (size_t)t / (size_t)n_thr) & ~(size_t)16383;
        size_t p1 = (t == n_thr - 1) ? total : ((total * (size_t)(t + 1) / (size_t)n_thr) & ~(size_t)16383);
        thrs.emplace_back([base, p0, p1, &done_pages, &sink, t, total_pages, p_start, p_end, stage, progress_cb, progress_ctx]() {
            uint64_t s = 0;
            size_t batch = 0;
            for (size_t off = p0; off < p1; off += 16384) {
                s += base[off];
                batch++;
                if (batch == 4096) {
                    size_t dp = done_pages.fetch_add(batch, std::memory_order_relaxed) + batch;
                    batch = 0;
                    if (t == 0 && progress_cb && total_pages > 0) {
                        float frac = std::min(1.0f, (float)dp / (float)total_pages);
                        progress_cb(p_start + frac * (p_end - p_start), stage, progress_ctx);
                    }
                }
            }
            if (batch) done_pages.fetch_add(batch, std::memory_order_relaxed);
            sink.fetch_add(s, std::memory_order_relaxed);
        });
    }
    for (auto& th : thrs) th.join();
    (void)sink.load();
}

Qwen4Engine* qwen4_create_ex(
    const char* model_dir,
    const char* shader_path,
    int max_seq_len,
    const char* cache_dir,
    int warm_weights,
    Qwen4ProgressCallback progress_cb,
    void* progress_ctx
) {
    @autoreleasepool {
        auto report = [&](float p, const char* st) {
            if (progress_cb) progress_cb(p, st, progress_ctx);
        };
        report(0.02f, "Initializing Metal device...");

        auto* eng = new Qwen4Engine();
        eng->model_dir_str = model_dir ? std::string(model_dir) : std::string();
        int req_seq = (max_seq_len > 0) ? max_seq_len : (int)kQwen4MaxContext;
        req_seq = std::clamp(req_seq, 256, (int)kQwen4MaxContext);
        eng->max_seq = (uint32_t)((req_seq + 63) & ~63);
        if (eng->max_seq > kQwen4MaxContext) eng->max_seq = kQwen4MaxContext;
        eng->kv_cap = std::min<uint32_t>(eng->max_seq, kQwen4InitialKvCap);
        eng->dev = MTLCreateSystemDefaultDevice();
        if (!eng->dev) { fprintf(stderr, "No Metal device!\n"); delete eng; return nullptr; }
        eng->queue = [eng->dev newCommandQueue];

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "Read shader err: %s\n", err.localizedDescription.UTF8String); delete eng; return nullptr; }
        report(0.05f, "Compiling Metal kernels...");

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        if (@available(macOS 15.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_2;
        }
        eng->lib = [eng->dev newLibraryWithSource:src options:opts error:&err];
        if (!eng->lib) { fprintf(stderr, "Shader compile err:\n%s\n", err.localizedDescription.UTF8String); delete eng; return nullptr; }

        // Optional MTLBinaryArchive cache for instant warm PSO creation
        id<MTLBinaryArchive> binArchive = nil;
        NSURL* archiveURL = nil;
        bool recordArchive = false;
        if (cache_dir && cache_dir[0] != '\0') {
            NSString* cdir = [NSString stringWithUTF8String:cache_dir];
            [[NSFileManager defaultManager] createDirectoryAtPath:cdir withIntermediateDirectories:YES attributes:nil error:nil];
            NSData* srcData = [src dataUsingEncoding:NSUTF8StringEncoding];
            uint64_t h = fnv1a_64(srcData.bytes, srcData.length);
            NSString* devKey = [NSString stringWithFormat:@"%@|%@", eng->dev.name,
                                [[NSProcessInfo processInfo] operatingSystemVersionString]];
            NSData* devData = [devKey dataUsingEncoding:NSUTF8StringEncoding];
            h = fnv1a_64(devData.bytes, devData.length, h);
            NSString* apath = [cdir stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines_%016llx.binarchive", h]];
            archiveURL = [NSURL fileURLWithPath:apath];
            MTLBinaryArchiveDescriptor* adesc = [MTLBinaryArchiveDescriptor new];
            if ([[NSFileManager defaultManager] fileExistsAtPath:apath]) {
                adesc.url = archiveURL;
                binArchive = [eng->dev newBinaryArchiveWithDescriptor:adesc error:nil];
            }
            if (!binArchive) {
                adesc.url = nil;
                binArchive = [eng->dev newBinaryArchiveWithDescriptor:adesc error:nil];
                recordArchive = (binArchive != nil);
            }
        }

        auto mkpso = [&](NSString* name) {
            return make_pso(eng->dev, eng->lib, name, binArchive, recordArchive);
        };

        eng->pso_embed_hc_init       = mkpso(@"embed_hc_init");
        eng->pso_embed_hc_init_mm    = mkpso(@"embed_hc_init_mm");
        eng->pso_qsa_prep_mrope      = mkpso(@"qsa_prep_qkv_rope_mrope");
        eng->pso_qsa_comp_mrope      = mkpso(@"qsa_compress_idx_keys_mrope");
        eng->pso_ple_gate_norm       = mkpso(@"ple_gate_and_norm");
        eng->pso_ple_conv_add        = mkpso(@"ple_dilated_conv_add");
        eng->pso_hc_norm_only        = mkpso(@"hc_norm_only");
        eng->pso_hc_down_m1          = mkpso(@"hc_down_splitk4_m1");
        eng->pso_hc_down_m2          = mkpso(@"hc_down_splitk4_m2");
        eng->pso_hc_down_small       = mkpso(@"hc_down_small");
        eng->pso_hc_inject_small     = mkpso(@"hc_inject_small");
        eng->pso_hc_norm_inj         = mkpso(@"hc_norm_and_inject_part");
        eng->pso_hc_inj_fin          = mkpso(@"hc_inject_finalize");
        eng->pso_silu_div4           = mkpso(@"silu_div4_f32_to_f16");
        eng->pso_hc_up_m1            = mkpso(@"hc_up_interleaved_m1");
        eng->pso_hc_up_m2            = mkpso(@"hc_up_interleaved_m2");
        eng->pso_hc_up_sig_prefill   = mkpso(@"hc_up_sigmoid_mix_prefill");
        eng->pso_hc_up_mix           = mkpso(@"hc_up_mix_q4_g64_batched");
        eng->pso_hc_inj_add          = mkpso(@"hc_inject_add");
        eng->pso_gemv_fm64_nr4       = mkpso(@"gemv_q4_g64_fm64_nr4");
        eng->pso_gemv_fm64_nr2       = mkpso(@"gemv_q4_g64_fm64_nr2");
        eng->pso_gemv_nr2            = mkpso(@"gemv_q4_g64_nr2");
        eng->pso_gemv_nr4            = mkpso(@"gemv_q4_g64_nr4");
        eng->pso_out_proj_sk2_fm64_hc = mkpso(@"out_proj_sk2_nr2_fm64_hc_inject");
        eng->pso_gemv_nr4_hc         = mkpso(@"gemv_q4_g64_nr4_hc_inject");
        eng->pso_gemv_uonce_nr4_m2   = mkpso(@"gemv_q4_g64_uonce_nr4_m2");
        eng->pso_gemv_uonce_nr2_m3   = mkpso(@"gemv_q4_g64_uonce_nr2_m3");
        eng->pso_out_proj_sk4_m2_hc  = mkpso(@"out_proj_sk4_nr4_m2_hc_inject");
        eng->pso_out_proj_sk4_m3_hc  = mkpso(@"out_proj_sk4_nr2_m3_hc_inject");
        eng->pso_gemv_m2             = mkpso(@"gemv_q4_g64_m2");
        eng->pso_gemv_nr4_m2         = mkpso(@"gemv_q4_g64_nr4_m2");
        eng->pso_gemv_m2_hc          = mkpso(@"gemv_q4_g64_m2_hc_inject");
        eng->pso_gemv_batch_small    = mkpso(@"gemv_q4_g64_batch_small");
        eng->pso_gemv_batch_small_hc = mkpso(@"gemv_q4_g64_batch_small_hc_inject");
        eng->pso_gemm_prefill        = mkpso(@"gemm_q4_g64_prefill");
        eng->pso_lin_ab_m1_sk4       = mkpso(@"linear_in_ab_f16_m1_sk4");
        eng->pso_lin_ab              = mkpso(@"linear_in_ab_f16_batched");
        eng->pso_dn_conv             = mkpso(@"deltanet_conv1d_silu");
        eng->pso_dn_conv_step_m1     = mkpso(@"dn_conv_step_256tg_m1");
        eng->pso_dn_step             = mkpso(@"deltanet_step_256tg");
        eng->pso_dn_norm             = mkpso(@"deltanet_norm_gated");
        eng->pso_qsa_prep            = mkpso(@"qsa_prep_qkv_rope");
        eng->pso_qsa_comp            = mkpso(@"qsa_compress_idx_keys");
        eng->pso_qsa_topk            = mkpso(@"qsa_indexer_select_topk");
        eng->pso_qsa_score_long      = mkpso(@"qsa_indexer_score_long");
        eng->pso_qsa_select_long     = mkpso(@"qsa_indexer_select_long");
        eng->pso_qsa_attn            = mkpso(@"qsa_gqa_attention");
        eng->pso_qsa_splitkv         = mkpso(@"qsa_gqa_decode_splitkv");
        eng->pso_qsa_reduce          = mkpso(@"qsa_gqa_decode_reduce");
        eng->pso_moe_router_m1       = mkpso(@"moe_router_f16_nr2_m1");
        eng->pso_moe_router_sk4_m1   = mkpso(@"moe_router_sk4_m1");
        eng->pso_moe_router_sk4_m2   = mkpso(@"moe_router_sk4_m2");
        eng->pso_moe_router_logits   = mkpso(@"moe_router_logits_f16_batched");
        eng->pso_moe_router_topk     = mkpso(@"moe_router_topk_parallel");
        eng->pso_moe_topk_dedup_small = mkpso(@"moe_router_topk_dedup_small");
        eng->pso_moe_shared_gu_m1    = mkpso(@"moe_shared_gu_m1");
        eng->pso_moe_shared_gu_m2    = mkpso(@"moe_shared_gu_m2");
        eng->pso_moe_gu_m1           = mkpso(@"moe_gate_up_silu_m1");
        eng->pso_moe_gu_np2_m1       = mkpso(@"moe_gate_up_silu_np2_m1");
        eng->pso_moe_dn_m1           = mkpso(@"moe_down_reduce_hc_m1");
        eng->pso_moe_dedup_build     = mkpso(@"moe_dedup_build_small");
        eng->pso_moe_gu_dedup        = mkpso(@"moe_gu_dedup_small");
        eng->pso_moe_dn_dedup        = mkpso(@"moe_dn_dedup_small");
        eng->pso_moe_gu_dedup_m2     = mkpso(@"moe_gu_dedup_m2");
        eng->pso_moe_dn_dedup_m2     = mkpso(@"moe_dn_dedup_m2");
        eng->pso_moe_prefill_gu      = mkpso(@"moe_prefill_gate_up_silu_tiled");
        eng->pso_moe_prefill_dn      = mkpso(@"moe_prefill_down_tiled");
        eng->pso_moe_prefill_red     = mkpso(@"moe_prefill_reduce_inject");
        eng->pso_mtp_prep            = mkpso(@"mtp_prep_norms");
        eng->pso_mtp_combine         = mkpso(@"mtp_combine_eh");

        // Zero-bubble pipelined decode + GPU PLE + GPU sampling PSOs
        eng->pso_ple_lookup_q4       = mkpso(@"ple_ngram_lookup_q4");
        eng->pso_ple_conv_add_m1_pipe = mkpso(@"ple_dilated_conv_add_m1_pipe");
        eng->pso_dn_conv_step_m1_pipe = mkpso(@"dn_conv_step_256tg_m1_pipe");
        eng->pso_dn_conv_step_fused_1tg_m1_pipe = mkpso(@"dn_conv_step_fused_1tg_m1_pipe");
        eng->pso_dn_conv_step_fused_1tg_m2_snap = mkpso(@"dn_conv_step_fused_1tg_m2_snap");
        eng->pso_qsa_prep_m1_pipe    = mkpso(@"qsa_prep_qkv_rope_m1_pipe");
        eng->pso_qsa_comp_pipe       = mkpso(@"qsa_compress_idx_keys_pipe");
        eng->pso_gpu_argmax_p1       = mkpso(@"gpu_argmax_pass1");
        eng->pso_gpu_argmax_p2       = mkpso(@"gpu_argmax_pass2");
        eng->pso_gpu_sample_max_p1   = mkpso(@"gpu_sample_max_pass1");
        eng->pso_gpu_sample_max_p2   = mkpso(@"gpu_sample_max_pass2");
        eng->pso_gpu_sample_filt_p1  = mkpso(@"gpu_sample_filter_pass1");
        eng->pso_gpu_sample_fin      = mkpso(@"gpu_sample_finalize");
        eng->pso_mtp_argmax_p1       = mkpso(@"gpu_mtp_argmax_p1");
        eng->pso_mtp_argmax_p2       = mkpso(@"gpu_mtp_argmax_p2");
        eng->pso_mtp_filter_p1       = mkpso(@"gpu_mtp_filter_p1");
        eng->pso_mtp_filter_p2       = mkpso(@"gpu_mtp_filter_p2");

        if (recordArchive && binArchive && archiveURL) {
            [binArchive serializeToURL:archiveURL error:nil];
        }

        report(0.12f, "Mapping zero-copy Metal weight buffers...");

        std::string mpath = std::string(model_dir) + "/manifest.json";
        NSData* mdata = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:mpath.c_str()]];
        if (!mdata) { fprintf(stderr, "Failed to read manifest: %s\n", mpath.c_str()); delete eng; return nullptr; }
        NSDictionary* manifest = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&err];
        if (!manifest || ![manifest[@"hc_up_interleaved"] boolValue]) {
            fprintf(stderr, "ERROR: manifest hc_up_interleaved is not true! Run repack_v4.py first.\n");
            delete eng;
            return nullptr;
        }
        NSDictionary* core = manifest[@"core"];
        bool has_ple_q4 = (manifest[@"ple_q4_file"] != nil && manifest[@"ple_q4"] != nil);
        NSDictionary* ple  = has_ple_q4 ? manifest[@"ple_q4"] : manifest[@"ple"];
        eng->ple_is_q4 = has_ple_q4;

        std::string core_path = std::string(model_dir) + "/" + [manifest[@"core_file"] UTF8String];
        eng->core_fd = open(core_path.c_str(), O_RDONLY);
        if (eng->core_fd < 0) { fprintf(stderr, "Failed to open %s\n", core_path.c_str()); delete eng; return nullptr; }
        struct stat st; fstat(eng->core_fd, &st); eng->core_size = (size_t)st.st_size;
        eng->core_mmap = mmap(nullptr, eng->core_size, PROT_READ, MAP_PRIVATE, eng->core_fd, 0);
        if (eng->core_mmap == MAP_FAILED) { fprintf(stderr, "mmap core failed\n"); close(eng->core_fd); delete eng; return nullptr; }
        if (warm_weights) {
            page_in_parallel(eng->core_mmap, eng->core_size, 0.14f, 0.62f,
                             "Pre-warming 21 GB core weights into Unified Memory...", progress_cb, progress_ctx);
            madvise(eng->core_mmap, eng->core_size, MADV_WILLNEED);
        }
        eng->buf_core = [eng->dev newBufferWithBytesNoCopy:eng->core_mmap length:eng->core_size
                                                   options:MTLResourceStorageModeShared deallocator:nil];
        if (!eng->buf_core) { fprintf(stderr, "Failed to wrap buf_core\n"); qwen4_destroy(eng); return nullptr; }

        NSString* ple_fname = has_ple_q4 ? manifest[@"ple_q4_file"] : manifest[@"ple_file"];
        std::string ple_path = std::string(model_dir) + "/" + [ple_fname UTF8String];
        eng->ple_fd = open(ple_path.c_str(), O_RDONLY);
        if (eng->ple_fd < 0) { fprintf(stderr, "Failed to open %s\n", ple_path.c_str()); qwen4_destroy(eng); return nullptr; }
        fstat(eng->ple_fd, &st); eng->ple_size = (size_t)st.st_size;
        eng->ple_mmap = mmap(nullptr, eng->ple_size, PROT_READ, MAP_PRIVATE, eng->ple_fd, 0);
        if (eng->ple_mmap == MAP_FAILED) { fprintf(stderr, "mmap ple failed\n"); qwen4_destroy(eng); return nullptr; }
        if (has_ple_q4) {
            page_in_parallel(eng->ple_mmap, eng->ple_size, 0.62f, 0.90f,
                             "Pre-warming 10.6 GB Q4 PLE table...", progress_cb, progress_ctx);
            // Zero-copy GPU buffer view of Q4 PLE (fits well within M1 Max 60 GB working set -> enables 100% GPU pipelining!)
            if (eng->core_size + eng->ple_size + (2ULL << 30) <= eng->dev.recommendedMaxWorkingSetSize &&
                eng->ple_size <= eng->dev.maxBufferLength) {
                eng->buf_ple = [eng->dev newBufferWithBytesNoCopy:eng->ple_mmap length:eng->ple_size
                                                         options:MTLResourceStorageModeShared deallocator:nil];
            }
        }
        madvise(eng->ple_mmap, eng->ple_size, MADV_RANDOM);

        report(0.92f, "Allocating KV cache and recurrent state...");

        eng->w_embed    = get_ref(core, @"embed_tokens");
        eng->w_lm_head  = get_q4(core, @"lm_head");
        eng->w_final_hc = get_hc(core, @"final_hc", false);
        eng->w_ple_mult = get_ref(core, @"ple.multipliers");
        eng->w_ple_offs = get_ref(core, @"ple.offsets");
        eng->w_ple_vs   = get_ref(core, @"ple.vocab_sizes");
        memcpy(eng->ple_mult, (const uint8_t*)eng->core_mmap + eng->w_ple_mult.offset, 3 * sizeof(int64_t));
        memcpy(eng->ple_offs, (const uint8_t*)eng->core_mmap + eng->w_ple_offs.offset, 16 * sizeof(int64_t));
        memcpy(eng->ple_vs,   (const uint8_t*)eng->core_mmap + eng->w_ple_vs.offset,   16 * sizeof(int64_t));
        eng->w_ple_key  = get_q4(core, @"ple.key_proj");
        eng->w_ple_val  = get_q4(core, @"ple.value_proj");
        eng->w_ple_nk   = get_ref(core, @"ple.norm_key");
        eng->w_ple_nq   = get_ref(core, @"ple.norm_query");
        eng->w_ple_nc   = get_ref(core, @"ple.norm_conv");
        eng->w_ple_conv = get_ref(core, @"ple.conv1d");
        eng->w_ple_q    = get_ref(ple, @"ple_q");
        eng->w_ple_s    = get_ref(ple, @"ple_s");

        int lin_c = 0, full_c = 0;
        for (uint32_t i = 0; i < kNumLayers; i++) {
            LayerRefs& L = eng->layers[i];
            NSString* lp = [NSString stringWithFormat:@"L%u", i];
            L.is_full_attn = ((i + 1) % 4 == 0);
            L.attn_hc = get_hc(core, [lp stringByAppendingString:@".attn_hc"], true);
            if (!L.is_full_attn) {
                L.lin_idx = lin_c++;
                NSString* p = [lp stringByAppendingString:@".lin"];
                L.lin_qkvz      = get_q4(core, [p stringByAppendingString:@".in_qkvz"]);
                L.lin_ab        = get_ref(core, [p stringByAppendingString:@".in_ab"]);
                L.lin_conv      = get_ref(core, [p stringByAppendingString:@".conv1d"]);
                L.lin_neg_exp_A = get_ref(core, [p stringByAppendingString:@".neg_exp_A"]);
                L.lin_dt_bias   = get_ref(core, [p stringByAppendingString:@".dt_bias"]);
                L.lin_norm      = get_ref(core, [p stringByAppendingString:@".norm"]);
                L.lin_out       = get_q4(core, [p stringByAppendingString:@".out_proj"]);
            } else {
                L.full_idx = full_c++;
                NSString* p = [lp stringByAppendingString:@".attn"];
                L.attn_qkv_idx    = get_q4(core, [p stringByAppendingString:@".qkv_idx"]);
                L.attn_q_norm     = get_ref(core, [p stringByAppendingString:@".q_norm"]);
                L.attn_k_norm     = get_ref(core, [p stringByAppendingString:@".k_norm"]);
                L.attn_idx_q_norm = get_ref(core, [p stringByAppendingString:@".idx_q_norm"]);
                L.attn_idx_k_norm = get_ref(core, [p stringByAppendingString:@".idx_k_norm"]);
                L.attn_o          = get_q4(core, [p stringByAppendingString:@".o_proj"]);
            }
            L.mlp_hc      = get_hc(core, [lp stringByAppendingString:@".mlp_hc"], true);
            L.moe_router  = get_ref(core, [lp stringByAppendingString:@".moe.router"]);
            L.moe_gate_up = get_q4(core, [lp stringByAppendingString:@".moe.gate_up"]);
            L.moe_down    = get_q4(core, [lp stringByAppendingString:@".moe.down"]);
        }

        eng->w_mtp_enorm    = get_ref(core, @"mtp.enorm");
        eng->w_mtp_hnorm    = get_ref(core, @"mtp.hnorm");
        eng->w_mtp_eproj    = get_q4(core, @"mtp.e_proj");
        eng->w_mtp_hproj    = get_q4(core, @"mtp.h_proj");
        eng->w_mtp_final_hc = get_hc(core, @"mtp.final_hc", false);
        {
            LayerRefs& M = eng->mtp_layer;
            M.is_full_attn    = true;
            M.attn_hc         = get_hc(core, @"mtp.attn_hc", true);
            M.attn_qkv_idx    = get_q4(core, @"mtp.attn.qkv_idx");
            M.attn_q_norm     = get_ref(core, @"mtp.attn.q_norm");
            M.attn_k_norm     = get_ref(core, @"mtp.attn.k_norm");
            M.attn_idx_q_norm = get_ref(core, @"mtp.attn.idx_q_norm");
            M.attn_idx_k_norm = get_ref(core, @"mtp.attn.idx_k_norm");
            M.attn_o          = get_q4(core, @"mtp.attn.o_proj");
            M.mlp_hc          = get_hc(core, @"mtp.mlp_hc", true);
            M.moe_router      = get_ref(core, @"mtp.moe.router");
            M.moe_gate_up     = get_q4(core, @"mtp.moe.gate_up");
            M.moe_down        = get_q4(core, @"mtp.moe.down");
        }

        auto mkbuf = [&](size_t bytes) {
            return [eng->dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared];
        };
        uint32_t MB = kMaxBatchPrefill, KC = eng->kv_cap;

        eng->buf_token_hist   = mkbuf((size_t)(KC + 64u) * sizeof(int));
        eng->buf_token_in     = mkbuf(MB * sizeof(int));
        eng->buf_dn_S         = mkbuf(30ULL * 32 * 128 * 128 * kDnStateBytes);
        eng->buf_dn_conv      = mkbuf(30ULL * 3 * 8192 * sizeof(float));
        eng->buf_dn_conv_alt  = mkbuf(30ULL * 3 * 8192 * sizeof(float));
        eng->buf_dn_S_snap    = mkbuf(30ULL * (kMaxMtpK + 1) * 32 * 128 * 128 * kDnStateBytes);
        eng->buf_dn_conv_snap = mkbuf(30ULL * (kMaxMtpK + 1) * 3 * 8192 * sizeof(float));
        eng->buf_ple_conv     = mkbuf(9ULL * 8192 * sizeof(float));
        eng->buf_ple_conv_bak = mkbuf((kMaxMtpK + 1) * 9ULL * 8192 * sizeof(float));

        for (uint32_t l = 0; l < kNumFullAttnLayers; l++) {
            eng->buf_kv_k[l]       = mkbuf((size_t)KC * 512u * sizeof(uint16_t));
            eng->buf_kv_v[l]       = mkbuf((size_t)KC * 512u * sizeof(uint16_t));
            eng->buf_idx_k_raw[l]  = mkbuf((size_t)kIdxRawRingLen * 128u * sizeof(float));
            eng->buf_idx_k_comp[l] = mkbuf((size_t)(KC / 4u) * 128u * sizeof(uint16_t));
        }
        eng->buf_qsa_part_m = mkbuf(16ULL * 16 * sizeof(float));
        eng->buf_qsa_part_l = mkbuf(16ULL * 16 * sizeof(float));
        eng->buf_qsa_part_o = mkbuf(16ULL * 16 * 256 * sizeof(float));

        // MTP KV buffers are lazily allocated on first mtp_k > 0 call (0 bytes when MTP is off!)
        eng->mtp_kv_cap = 0;

        eng->buf_H          = mkbuf((size_t)MB * 8192 * sizeof(float));
        eng->buf_H_norm     = mkbuf((size_t)MB * 8192 * sizeof(uint16_t));
        eng->buf_hc_mid_f32 = mkbuf((size_t)MB * 256 * sizeof(float));
        eng->buf_hc_mid     = mkbuf((size_t)MB * 256 * sizeof(uint16_t));
        eng->buf_mixed      = mkbuf((size_t)MB * 2048 * sizeof(uint16_t));
        eng->buf_inj_part   = mkbuf((size_t)MB * 16 * sizeof(float));
        eng->buf_inj_w      = mkbuf((size_t)MB * 4 * sizeof(float));
        eng->buf_qkvz       = mkbuf((size_t)MB * 12288 * sizeof(float));
        eng->buf_ab         = mkbuf((size_t)MB * 64 * sizeof(float));
        eng->buf_qkv_act    = mkbuf((size_t)MB * 8192 * sizeof(float));
        eng->buf_dn_raw_out = mkbuf((size_t)MB * 4096 * sizeof(float));
        eng->buf_core_out   = mkbuf((size_t)MB * 4096 * sizeof(uint16_t));
        eng->buf_proj_out   = mkbuf((size_t)MB * 2048 * sizeof(float));
        eng->buf_q          = mkbuf((size_t)MB * 4096 * sizeof(float));
        eng->buf_gate       = mkbuf((size_t)MB * 4096 * sizeof(float));
        eng->buf_idx_q      = mkbuf((size_t)MB * 512 * sizeof(float));
        eng->buf_topk_grp   = mkbuf((size_t)MB * 512 * sizeof(int));
        eng->buf_ple_emb    = mkbuf((size_t)MB * 2048 * sizeof(uint16_t));
        eng->buf_ple_gv     = mkbuf((size_t)MB * 8192 * sizeof(float));
        eng->buf_ple_gvn    = mkbuf((size_t)MB * 8192 * sizeof(float));
        eng->buf_r_logits   = mkbuf((size_t)MB * 257 * sizeof(float));
        eng->buf_top_ids    = mkbuf((size_t)MB * 9 * sizeof(int));
        eng->buf_top_w      = mkbuf((size_t)MB * 9 * sizeof(float));
        eng->buf_moe_mid    = mkbuf((size_t)MB * 9 * 512 * sizeof(uint16_t));
        eng->buf_moe_slot   = mkbuf((size_t)MB * 9 * 2048 * sizeof(float));
        eng->buf_sorted_tok = mkbuf((size_t)MB * 9 * sizeof(int));
        eng->buf_sorted_sl  = mkbuf((size_t)MB * 9 * sizeof(int));
        eng->buf_moe_tiles  = mkbuf((size_t)(MB * 9 + 257) * 16);
        eng->buf_dedup_grp  = mkbuf(72 * 32);
        eng->buf_ind_gu     = mkbuf(256);
        eng->buf_ind_dn     = mkbuf(256);
        eng->buf_logits     = mkbuf((size_t)(kMaxMtpK + 1) * kVocabSize * sizeof(float));

        eng->buf_mtp_prev_H = mkbuf((size_t)MB * 8192 * sizeof(float));
        eng->buf_mtp_H      = mkbuf((size_t)MB * 8192 * sizeof(float));
        eng->buf_mtp_enorm  = mkbuf((size_t)MB * 2048 * sizeof(uint16_t));
        eng->buf_mtp_hnorm  = mkbuf((size_t)MB * 8192 * sizeof(uint16_t));
        eng->buf_mtp_eproj  = mkbuf((size_t)MB * 2048 * sizeof(float));
        eng->buf_mtp_hproj  = mkbuf((size_t)MB * 8192 * sizeof(float));
        eng->buf_mtp_tok    = mkbuf((size_t)MB * sizeof(int));

        // Zero-bubble pipelined decode + GPU sampling buffers
        eng->buf_decode_ctrl = mkbuf(sizeof(DecodeCtrlHost));
        eng->buf_step_res    = mkbuf(16 * sizeof(StepResultHost));
        eng->buf_cancel_flag = mkbuf(256);
        eng->buf_samp_part_v = mkbuf((size_t)(kMaxMtpK + 1) * 128 * sizeof(float));
        eng->buf_samp_part_i = mkbuf((size_t)(kMaxMtpK + 1) * 128 * sizeof(int));
        eng->buf_samp_part_h = mkbuf((size_t)(kMaxMtpK + 1) * 128 * sizeof(float));
        eng->buf_samp_cand_p = mkbuf((size_t)(kMaxMtpK + 1) * 2048 * sizeof(float));
        eng->buf_samp_cand_i = mkbuf((size_t)(kMaxMtpK + 1) * 2048 * sizeof(int));
        eng->buf_mtp_meta    = mkbuf((size_t)(kMaxMtpK + 1) * sizeof(MtpFilterMetaHost));
        eng->buf_zero_ctrl   = mkbuf(sizeof(DecodeCtrlHost));
        eng->buf_pos_thw     = mkbuf((size_t)KC * 4u * sizeof(uint32_t));
        eng->buf_vis_embeds  = mkbuf((size_t)MB * 2048u * sizeof(float));
        eng->buf_vis_mask    = mkbuf((size_t)MB);
        memset(eng->buf_decode_ctrl.contents, 0, eng->buf_decode_ctrl.length);
        memset(eng->buf_cancel_flag.contents, 0, eng->buf_cancel_flag.length);
        memset(eng->buf_zero_ctrl.contents, 0, eng->buf_zero_ctrl.length);
        memset(eng->buf_pos_thw.contents, 0, eng->buf_pos_thw.length);
        memset(eng->buf_vis_mask.contents, 0, eng->buf_vis_mask.length);

        // Lock all weight + state buffers permanently resident in GPU IOMMU via MTLResidencySet (macOS 15+)!
        // Eliminates ALL first-turn & per-command-buffer IOGPU wiring/validation stalls forever!
        if (@available(macOS 15.0, *)) {
            report(0.94f, "Pinning weights & state into Metal Residency Set...");
            MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
            rdesc.label = @"Qwen4EngineResidency";
            rdesc.initialCapacity = 128;
            NSError* rerr = nil;
            id<MTLResidencySet> rset = [eng->dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rset) {
                id<MTLBuffer> all_bufs[] = {
                    eng->buf_core, eng->buf_ple,
                    eng->buf_token_hist, eng->buf_token_in,
                    eng->buf_dn_S, eng->buf_dn_conv, eng->buf_dn_conv_alt,
                    eng->buf_dn_S_snap, eng->buf_dn_conv_snap,
                    eng->buf_ple_conv, eng->buf_ple_conv_bak,
                    eng->buf_qsa_part_m, eng->buf_qsa_part_l, eng->buf_qsa_part_o,
                    eng->buf_H, eng->buf_H_norm, eng->buf_hc_mid_f32, eng->buf_hc_mid,
                    eng->buf_mixed, eng->buf_inj_part, eng->buf_inj_w,
                    eng->buf_qkvz, eng->buf_ab, eng->buf_qkv_act, eng->buf_dn_raw_out,
                    eng->buf_core_out, eng->buf_proj_out, eng->buf_q, eng->buf_gate,
                    eng->buf_idx_q, eng->buf_topk_grp, eng->buf_ple_emb, eng->buf_ple_gv, eng->buf_ple_gvn,
                    eng->buf_r_logits, eng->buf_top_ids, eng->buf_top_w, eng->buf_moe_mid, eng->buf_moe_slot,
                    eng->buf_sorted_tok, eng->buf_sorted_sl, eng->buf_moe_tiles, eng->buf_dedup_grp,
                    eng->buf_ind_gu, eng->buf_ind_dn, eng->buf_logits,
                    eng->buf_mtp_prev_H, eng->buf_mtp_H, eng->buf_mtp_enorm, eng->buf_mtp_hnorm,
                    eng->buf_mtp_eproj, eng->buf_mtp_hproj, eng->buf_mtp_tok,
                    eng->buf_decode_ctrl, eng->buf_step_res, eng->buf_cancel_flag,
                    eng->buf_samp_part_v, eng->buf_samp_part_i, eng->buf_samp_part_h,
                    eng->buf_samp_cand_p, eng->buf_samp_cand_i, eng->buf_mtp_meta, eng->buf_zero_ctrl,
                    eng->buf_pos_thw, eng->buf_vis_embeds, eng->buf_vis_mask
                };
                for (id<MTLBuffer> b : all_bufs) {
                    if (b) [rset addAllocation:b];
                }
                for (uint32_t l = 0; l < kNumFullAttnLayers; l++) {
                    if (eng->buf_kv_k[l])       [rset addAllocation:eng->buf_kv_k[l]];
                    if (eng->buf_kv_v[l])       [rset addAllocation:eng->buf_kv_v[l]];
                    if (eng->buf_idx_k_raw[l])  [rset addAllocation:eng->buf_idx_k_raw[l]];
                    if (eng->buf_idx_k_comp[l]) [rset addAllocation:eng->buf_idx_k_comp[l]];
                }
                [rset commit];
                [rset requestResidency];
                [eng->queue addResidencySet:rset];
                eng->residency_set = rset;
            }
        }

        qwen4_reset(eng);
        // Always run a 2-token silent warmup on startup (even if warm_weights==0, primes GPU IOMMU & pipeline caches!)
        {
            report(0.97f, "Priming Metal GPU shader & clock caches...");
            int warm_toks[2] = {100, 101};
            Qwen4StreamStats wst{};
            qwen4_generate_stream(eng, warm_toks, 2, 3, 0.0f, 1.0f, 0, 1, 0, nullptr, 0, nullptr, nullptr, nullptr, &wst);
            qwen4_reset(eng);
        }
        report(1.0f, "Ready");
        return eng;
    }
}

Qwen4Engine* qwen4_create(const char* model_dir, const char* shader_path, int max_seq_len) {
    return qwen4_create_ex(model_dir, shader_path, max_seq_len, nullptr, 0, nullptr, nullptr);
}

void qwen4_destroy(Qwen4Engine* eng) {
    if (!eng) return;
    if (eng->vision) {
        qwen4_vision_destroy(eng->vision);
        eng->vision = nullptr;
    }
    if (@available(macOS 15.0, *)) {
        if (eng->residency_set) {
            if (eng->queue) [eng->queue removeResidencySet:eng->residency_set];
            [eng->residency_set endResidency];
            eng->residency_set = nil;
        }
    }
    // Release zero-copy MTLBuffers BEFORE munmap!
    eng->buf_core = nil;
    eng->buf_ple  = nil;
    if (eng->core_mmap && eng->core_mmap != MAP_FAILED) munmap(eng->core_mmap, eng->core_size);
    if (eng->core_fd >= 0) close(eng->core_fd);
    if (eng->ple_mmap && eng->ple_mmap != MAP_FAILED) munmap(eng->ple_mmap, eng->ple_size);
    if (eng->ple_fd >= 0) close(eng->ple_fd);
    delete eng;
}

void qwen4_reset(Qwen4Engine* eng) {
    eng->seq_pos = 0;
    eng->mtp_pos = 0;
    eng->mrope_delta = 0;
    eng->use_mrope_active = false;
    int* hist = (int*)eng->buf_token_hist.contents;
    hist[0] = kEosPleId;
    hist[1] = kEosPleId;
    memset(eng->buf_dn_S.contents, 0, eng->buf_dn_S.length);
    memset(eng->buf_dn_conv.contents, 0, eng->buf_dn_conv.length);
    memset(eng->buf_ple_conv.contents, 0, eng->buf_ple_conv.length);
}

const float* qwen4_prefill(Qwen4Engine* eng, const int* tokens, int n_tokens) {
    if (!eng || !tokens || n_tokens <= 0 || eng->seq_pos >= eng->max_seq) return nullptr;
    @autoreleasepool {
        int actual = std::min<int>(n_tokens, (int)(eng->max_seq - eng->seq_pos));
        if (actual <= 0) return (const float*)eng->buf_logits.contents;
        if (!qwen4_ensure_kv_capacity(eng, eng->seq_pos + (uint32_t)actual)) return nullptr;
        int off = 0;
        while (off < actual) {
            uint32_t chunk = (uint32_t)std::min<int>(actual - off, (int)kMaxBatchPrefill);
            forward_main_chunk(eng, tokens + off, chunk, eng->seq_pos, false, false);
            eng->seq_pos += chunk;
            off += (int)chunk;
        }
        return (const float*)eng->buf_logits.contents;
    }
}

const float* qwen4_decode_one(Qwen4Engine* eng, int token_id) {
    if (!eng || eng->seq_pos >= eng->max_seq) return nullptr;
    @autoreleasepool {
        if (!qwen4_ensure_kv_capacity(eng, eng->seq_pos + 1u)) return nullptr;
        forward_main_chunk(eng, &token_id, 1, eng->seq_pos, false, false);
        eng->seq_pos += 1;
        return (const float*)eng->buf_logits.contents;
    }
}

void qwen4_debug_step(
    Qwen4Engine* eng, const int* tokens, int n_tokens,
    float* out_l0, float* out_l1, float* out_l3, float* out_l39,
    float* out_final_h, float* out_logits
) {
    @autoreleasepool {
        forward_main_chunk(eng, tokens, (uint32_t)n_tokens, eng->seq_pos, false, false,
                           out_l0, out_l1, out_l3, out_l39, out_final_h);
        eng->seq_pos += (uint32_t)n_tokens;
        if (out_logits) memcpy(out_logits, eng->buf_logits.contents, kVocabSize * sizeof(float));
    }
}

void qwen4_extract_l39_tail(
    Qwen4Engine* eng, const int* tokens, int n_tokens,
    float* out_H_post_attn, float* out_mlp_mixed, float* out_mlp_inj_w,
    float* out_routed_out, float* out_shared_out, float* out_final_h
) {
    @autoreleasepool {
        if (n_tokens < 2 || n_tokens > (int)kMaxBatchPrefill) {
            fprintf(stderr, "qwen4_extract_l39_tail requires 2 <= n_tokens <= %u (got %d)\n", kMaxBatchPrefill, n_tokens);
            return;
        }
        L39TailCapture cap = {out_H_post_attn, out_mlp_mixed, out_mlp_inj_w, out_routed_out, out_shared_out, out_final_h};
        forward_main_chunk(eng, tokens, (uint32_t)n_tokens, eng->seq_pos, false, false,
                           nullptr, nullptr, nullptr, nullptr, nullptr, &cap);
        eng->seq_pos += (uint32_t)n_tokens;
    }
}

const float* qwen4_debug_mtp(Qwen4Engine* eng, const int* tokens, int n_tokens, int pos_start) {
    @autoreleasepool {
        memcpy(eng->buf_mtp_prev_H.contents, eng->buf_H.contents, (size_t)n_tokens * 8192 * sizeof(float));
        forward_mtp_step(eng, tokens, eng->buf_mtp_prev_H, 0, (uint32_t)n_tokens, (uint32_t)pos_start, true);
        return (const float*)eng->buf_logits.contents;
    }
}

int qwen4_save_state(Qwen4Engine* eng, int slot) {
    if (slot < 0 || slot >= kNumSavedSlots) return -1;
    SavedState& st = eng->saved_states[slot];
    st.valid   = true;
    st.seq_pos = eng->seq_pos;
    st.mtp_pos = eng->mtp_pos;
    st.mrope_delta = eng->mrope_delta;
    st.use_mrope_active = eng->use_mrope_active;
    st.pos_thw.resize((size_t)eng->seq_pos * 4u);
    if (eng->seq_pos > 0) memcpy(st.pos_thw.data(), eng->buf_pos_thw.contents, (size_t)eng->seq_pos * 4u * sizeof(uint32_t));
    st.token_hist.resize(eng->seq_pos + 2);
    memcpy(st.token_hist.data(), eng->buf_token_hist.contents, (eng->seq_pos + 2) * sizeof(int));
    auto copy_buf = [](std::vector<uint8_t>& dst, id<MTLBuffer> src, size_t nbytes) {
        dst.resize(nbytes); memcpy(dst.data(), src.contents, nbytes);
    };
    copy_buf(st.deltanet_S, eng->buf_dn_S, eng->buf_dn_S.length);
    copy_buf(st.deltanet_conv, eng->buf_dn_conv, eng->buf_dn_conv.length);
    copy_buf(st.ple_conv, eng->buf_ple_conv, eng->buf_ple_conv.length);

    size_t kv_used = (size_t)eng->seq_pos * 512u * sizeof(uint16_t);
    st.kv_k.resize(kNumFullAttnLayers * kv_used);
    st.kv_v.resize(kNumFullAttnLayers * kv_used);
    for (uint32_t l = 0; l < kNumFullAttnLayers; l++) {
        if (kv_used > 0u) {
            memcpy(st.kv_k.data() + (size_t)l * kv_used, eng->buf_kv_k[l].contents, kv_used);
            memcpy(st.kv_v.data() + (size_t)l * kv_used, eng->buf_kv_v[l].contents, kv_used);
        }
    }
    // Only the active partial 4-token uncompressed tail group in the 1024-slot ring buffer is ever needed!
    // Saves 5.37 GB -> 20 KB per snapshot at 1M context!
    size_t ir_slot_bytes = 128u * sizeof(float);
    st.idx_k_raw.resize(kNumFullAttnLayers * 4u * ir_slot_bytes);
    uint32_t tail_base = eng->seq_pos & ~3u;
    for (uint32_t l = 0; l < kNumFullAttnLayers; l++) {
        const uint8_t* src_ring = (const uint8_t*)eng->buf_idx_k_raw[l].contents;
        for (uint32_t j = 0; j < 4u; j++) {
            uint32_t rslot = (tail_base + j) & kIdxRawRingMask;
            memcpy(st.idx_k_raw.data() + ((size_t)l * 4u + j) * ir_slot_bytes,
                   src_ring + (size_t)rslot * ir_slot_bytes, ir_slot_bytes);
        }
    }
    size_t ic_used = (size_t)(eng->seq_pos / 4u) * 128u * sizeof(uint16_t);
    st.idx_k_comp.resize(kNumFullAttnLayers * ic_used);
    for (uint32_t l = 0; l < kNumFullAttnLayers; l++) {
        if (ic_used > 0u) {
            memcpy(st.idx_k_comp.data() + (size_t)l * ic_used, eng->buf_idx_k_comp[l].contents, ic_used);
        }
    }
    return 0;
}

int qwen4_restore_state(Qwen4Engine* eng, int slot) {
    if (slot < 0 || slot >= kNumSavedSlots || !eng->saved_states[slot].valid) return -1;
    const SavedState& st = eng->saved_states[slot];
    if (!qwen4_ensure_kv_capacity(eng, st.seq_pos)) return -1;
    eng->seq_pos = st.seq_pos;
    eng->mtp_pos = st.mtp_pos;
    eng->mrope_delta = st.mrope_delta;
    eng->use_mrope_active = st.use_mrope_active;
    if (!st.pos_thw.empty()) memcpy(eng->buf_pos_thw.contents, st.pos_thw.data(), st.pos_thw.size() * sizeof(uint32_t));
    memcpy(eng->buf_token_hist.contents, st.token_hist.data(), st.token_hist.size() * sizeof(int));
    memcpy(eng->buf_dn_S.contents, st.deltanet_S.data(), st.deltanet_S.size());
    memcpy(eng->buf_dn_conv.contents, st.deltanet_conv.data(), st.deltanet_conv.size());
    memcpy(eng->buf_ple_conv.contents, st.ple_conv.data(), st.ple_conv.size());

    size_t kv_used = (size_t)eng->seq_pos * 512u * sizeof(uint16_t);
    for (uint32_t l = 0; l < kNumFullAttnLayers; l++) {
        if (kv_used > 0u) {
            memcpy(eng->buf_kv_k[l].contents, st.kv_k.data() + (size_t)l * kv_used, kv_used);
            memcpy(eng->buf_kv_v[l].contents, st.kv_v.data() + (size_t)l * kv_used, kv_used);
        }
    }
    size_t ir_slot_bytes = 128u * sizeof(float);
    uint32_t tail_base = eng->seq_pos & ~3u;
    for (uint32_t l = 0; l < kNumFullAttnLayers; l++) {
        uint8_t* dst_ring = (uint8_t*)eng->buf_idx_k_raw[l].contents;
        for (uint32_t j = 0; j < 4u; j++) {
            uint32_t rslot = (tail_base + j) & kIdxRawRingMask;
            memcpy(dst_ring + (size_t)rslot * ir_slot_bytes,
                   st.idx_k_raw.data() + ((size_t)l * 4u + j) * ir_slot_bytes, ir_slot_bytes);
        }
    }
    size_t ic_used = (size_t)(eng->seq_pos / 4u) * 128u * sizeof(uint16_t);
    for (uint32_t l = 0; l < kNumFullAttnLayers; l++) {
        if (ic_used > 0u) {
            memcpy(eng->buf_idx_k_comp[l].contents, st.idx_k_comp.data() + (size_t)l * ic_used, ic_used);
        }
    }
    return 0;
}

int qwen4_clear_state_slot(Qwen4Engine* eng, int slot) {
    if (!eng || slot < 0 || slot >= kNumSavedSlots) return -1;
    eng->saved_states[slot] = SavedState{};
    return 0;
}

void qwen4_request_cancel(Qwen4Engine* eng) {
    if (!eng || !eng->buf_cancel_flag) return;
    __atomic_store_n((uint32_t*)eng->buf_cancel_flag.contents, 1u, __ATOMIC_RELEASE);
}

void qwen4_clear_cancel(Qwen4Engine* eng) {
    if (!eng || !eng->buf_cancel_flag) return;
    __atomic_store_n((uint32_t*)eng->buf_cancel_flag.contents, 0u, __ATOMIC_RELEASE);
}

int qwen4_get_seq_pos(Qwen4Engine* eng) {
    return eng ? (int)eng->seq_pos : 0;
}

int qwen4_get_max_seq(Qwen4Engine* eng) {
    return eng ? (int)eng->max_seq : 0;
}

uint64_t qwen4_get_gpu_allocated_bytes(Qwen4Engine* eng) {
    return (eng && eng->dev) ? (uint64_t)eng->dev.currentAllocatedSize : 0ULL;
}

uint64_t qwen4_get_gpu_recommended_max_bytes(Qwen4Engine* eng) {
    return (eng && eng->dev) ? (uint64_t)eng->dev.recommendedMaxWorkingSetSize : 0ULL;
}

void qwen4_get_device_name(Qwen4Engine* eng, char* out_buf, int buf_size) {
    if (!out_buf || buf_size <= 0) return;
    if (!eng || !eng->dev) { out_buf[0] = '\0'; return; }
    snprintf(out_buf, (size_t)buf_size, "%s", eng->dev.name.UTF8String);
}

int qwen4_generate(
    Qwen4Engine* eng,
    const int* prompt_tokens, int n_prompt,
    int max_new_tokens,
    float temperature, float top_p, int top_k, uint64_t seed,
    int mtp_k,
    const int* stop_ids, int n_stop_ids,
    int* out_tokens,
    Qwen4GenStats* stats
) {
    @autoreleasepool {
        auto is_stop = [&](int tid) {
            for (int i = 0; i < n_stop_ids; i++) if (stop_ids[i] == tid) return true;
            return false;
        };
        std::mt19937_64 rng(seed);
        if (mtp_k < 0) mtp_k = 0;
        if (mtp_k > (int)kMaxMtpK) mtp_k = (int)kMaxMtpK;

        double t0 = now_sec();
        const float* logits = nullptr;
        int mtp_last_chunk_off = 0;
        uint32_t mtp_last_chunk_len = 0;
        if (n_prompt > 0 && eng->seq_pos < eng->max_seq) {
            int actual = std::min<int>(n_prompt, (int)(eng->max_seq - eng->seq_pos));
            if (!qwen4_ensure_kv_capacity(eng, eng->seq_pos + (uint32_t)actual)) return 0;
            if (mtp_k > 0) {
                if (!qwen4_ensure_mtp_kv_capacity(eng, eng->seq_pos + (uint32_t)actual + 1u)) return 0;
                eng->mtp_pos = eng->seq_pos;
                int off = 0;
                while (off < actual) {
                    uint32_t chunk = (uint32_t)std::min<int>(actual - off, (int)kMaxBatchPrefill);
                    forward_main_chunk(eng, prompt_tokens + off, chunk, eng->seq_pos, false, false);
                    eng->seq_pos += chunk;
                    if (off + (int)chunk < actual) {
                        // Zero-copy interleaved MTP prefill: avoids 32 GB prefill_H_all at 1M context!
                        forward_mtp_step(eng, prompt_tokens + off + 1, eng->buf_H, 0, chunk,
                                         eng->mtp_pos + 1u + (uint32_t)off, false);
                    } else {
                        mtp_last_chunk_off = off;
                        mtp_last_chunk_len = chunk;
                    }
                    off += (int)chunk;
                }
                logits = (const float*)eng->buf_logits.contents;
            } else {
                logits = qwen4_prefill(eng, prompt_tokens, actual);
            }
        } else {
            logits = (const float*)eng->buf_logits.contents;
        }
        double t1 = now_sec();

        int n_gen = 0, mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0;
        if (max_new_tokens <= 0) {
            if (stats) *stats = {t1 - t0, 0.0, n_prompt, 0, 0, 0, 0};
            return 0;
        }

        int cur_tok = sample_from_logits(logits, temperature, top_p, top_k, rng);
        out_tokens[n_gen++] = cur_tok;
        if (is_stop(cur_tok) || n_gen >= max_new_tokens) {
            double t2 = now_sec();
            if (stats) *stats = {t1 - t0, t2 - t1, n_prompt, n_gen, 0, 0, 0};
            return n_gen;
        }

        double td0 = now_sec();
        if (mtp_k == 0) {
            while (n_gen < max_new_tokens && eng->seq_pos + 1 < eng->max_seq) {
                logits = qwen4_decode_one(eng, cur_tok);
                cur_tok = sample_from_logits(logits, temperature, top_p, top_k, rng);
                out_tokens[n_gen++] = cur_tok;
                if (is_stop(cur_tok)) break;
            }
        } else {
            if (mtp_last_chunk_len > 0u) {
                std::vector<int> mtp_in(mtp_last_chunk_len);
                for (uint32_t i = 0; i + 1u < mtp_last_chunk_len; i++) {
                    mtp_in[i] = prompt_tokens[mtp_last_chunk_off + (int)i + 1];
                }
                mtp_in[mtp_last_chunk_len - 1u] = cur_tok;
                forward_mtp_step(eng, mtp_in.data(), eng->buf_H, 0, mtp_last_chunk_len,
                                 eng->mtp_pos + 1u + (uint32_t)mtp_last_chunk_off, true);
                eng->mtp_pos = eng->seq_pos;
            }

            SparseDist draft_probs[kMaxMtpK], target_probs;
            int draft_toks[kMaxMtpK], verify_in[kMaxMtpK + 1];
            std::vector<float> main_H_saved((kMaxMtpK + 1) * 8192u), last_mtp_H(8192u);
            if (mtp_last_chunk_len > 0u) {
                memcpy(last_mtp_H.data(), (const float*)eng->buf_mtp_H.contents + (size_t)(mtp_last_chunk_len - 1u) * 8192u, 8192u * sizeof(float));
            }
            bool have_first_draft_logits = (mtp_last_chunk_len > 0u);

            while (n_gen < max_new_tokens && eng->seq_pos + (uint32_t)mtp_k + 2 < eng->max_seq) {
                mtp_rounds++;
                int K = std::min<int>(mtp_k, max_new_tokens - n_gen);

                uint32_t mtp_cur_pos = eng->seq_pos;
                for (int d = 0; d < K; d++) {
                    if (d == 0 && have_first_draft_logits) {
                        draft_toks[0] = sample_from_logits(
                            (const float*)eng->buf_logits.contents, temperature, top_p, top_k, rng,
                            (temperature > 1e-6f ? &draft_probs[0] : nullptr)
                        );
                        have_first_draft_logits = false;
                    } else {
                        int in_tok = draft_toks[d - 1];
                        memcpy(eng->buf_mtp_prev_H.contents, last_mtp_H.data(), 8192u * sizeof(float));
                        // Fixed position: d=0 was already predicted at mtp_cur_pos (= seq_pos), so d>=1 is at mtp_cur_pos + d!
                        forward_mtp_step(eng, &in_tok, eng->buf_mtp_prev_H, 0, 1, mtp_cur_pos + (uint32_t)d, true);
                        memcpy(last_mtp_H.data(), eng->buf_mtp_H.contents, 8192u * sizeof(float));
                        draft_toks[d] = sample_from_logits(
                            (const float*)eng->buf_logits.contents, temperature, top_p, top_k, rng,
                            (temperature > 1e-6f ? &draft_probs[d] : nullptr)
                        );
                    }
                }
                mtp_drafted += K;

                verify_in[0] = cur_tok;
                for (int d = 0; d < K; d++) verify_in[d + 1] = draft_toks[d];

                uint32_t M_ver = (uint32_t)(K + 1);
                uint32_t base_pos = eng->seq_pos;
                forward_main_chunk(eng, verify_in, M_ver, base_pos, true, true);
                memcpy(main_H_saved.data(), eng->buf_H.contents, (size_t)M_ver * 8192u * sizeof(float));

                const float* all_logits = (const float*)eng->buf_logits.contents;
                int n_acc = 0, next_tok = 0;
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);

                for (int d = 0; d < K; d++) {
                    const float* t_logits = all_logits + (size_t)d * kVocabSize;
                    if (temperature <= 1e-6f) {
                        int argm = sample_from_logits(t_logits, 0.0f, 1.0f, 0, rng);
                        if (argm == draft_toks[d]) n_acc++;
                        else { next_tok = argm; break; }
                    } else {
                        build_sparse_probs(t_logits, temperature, top_p, top_k, target_probs);
                        int dt = draft_toks[d];
                        float p_val = sparse_lookup(target_probs, dt);
                        float q_val = sparse_lookup(draft_probs[d], dt);
                        float accept_p = (q_val > 0.0f) ? std::min(1.0f, p_val / q_val) : 0.0f;
                        if (u01(rng) < accept_p) {
                            n_acc++;
                        } else {
                            next_tok = sample_sparse_residual(target_probs, draft_probs[d], t_logits, temperature, top_p, top_k, rng);
                            break;
                        }
                    }
                }
                if (n_acc == K) {
                    next_tok = sample_from_logits(all_logits + (size_t)K * kVocabSize, temperature, top_p, top_k, rng);
                }
                mtp_accepted += n_acc;

                uint32_t kept = (uint32_t)(n_acc + 1);
                eng->seq_pos = base_pos + kept;

                bool stopped = false;
                for (int d = 0; d < n_acc; d++) {
                    out_tokens[n_gen++] = draft_toks[d];
                    if (is_stop(draft_toks[d]) || n_gen >= max_new_tokens) { stopped = true; break; }
                }
                if (!stopped && n_gen < max_new_tokens) {
                    out_tokens[n_gen++] = next_tok;
                    if (is_stop(next_tok)) stopped = true;
                }
                bool need_blit = !(K == 1 && n_acc == 1); // Zero-blit fast path when mtp_k=1 accepts!
                if (stopped || n_gen >= max_new_tokens) {
                    if (need_blit) commit_deltanet_snapshot(eng, kept - 1u);
                    break;
                }

                cur_tok = next_tok;

                int mtp_sync_toks[kMaxMtpK + 1];
                for (int d = 0; d < n_acc; d++) mtp_sync_toks[d] = draft_toks[d];
                mtp_sync_toks[n_acc] = cur_tok;
                memcpy(eng->buf_mtp_prev_H.contents, main_H_saved.data(), (size_t)kept * 8192u * sizeof(float));
                // Fuse DeltaNet snapshot blit directly into MTP sync CB (skipped completely when mtp_k=1 accepts!)
                forward_mtp_step(eng, mtp_sync_toks, eng->buf_mtp_prev_H, 0, kept, base_pos + 1u, true,
                                 need_blit ? (int)(kept - 1u) : -1);
                memcpy(last_mtp_H.data(), (const float*)eng->buf_mtp_H.contents + (size_t)(kept - 1u) * 8192u, 8192u * sizeof(float));
                have_first_draft_logits = true;
            }
        }
        double td1 = now_sec();
        if (stats) *stats = {t1 - t0, td1 - td0, n_prompt, n_gen, mtp_rounds, mtp_drafted, mtp_accepted};
        return n_gen;
    }
}

int qwen4_generate_stream_mm(
    Qwen4Engine* eng,
    const int* prompt_tokens, int n_prompt,
    const Qwen4VisionSpan* vision_spans, int n_vision_spans,
    int max_new_tokens,
    float temperature, float top_p, int top_k, uint64_t seed,
    int mtp_k,
    const int* stop_ids, int n_stop_ids,
    volatile uint32_t* cancel_flag,
    Qwen4TokenCallback token_cb,
    void* token_ctx,
    Qwen4StreamStats* stats
) {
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
        qwen4_clear_cancel(eng);

        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        if (mtp_k < 0) mtp_k = 0;
        if (mtp_k > (int)kMaxMtpK) mtp_k = (int)kMaxMtpK;

        double t0 = now_sec();
        const float* logits = nullptr;
        int actual_prompt = 0;
        int mtp_last_chunk_off = 0;
        uint32_t mtp_last_chunk_len = 0;

        if (n_prompt > 0 && eng->seq_pos < eng->max_seq) {
            actual_prompt = std::min<int>(n_prompt, (int)(eng->max_seq - eng->seq_pos - 1));
            if (actual_prompt < 0) actual_prompt = 0;
        }
        if (actual_prompt > 0) {
            if (!qwen4_ensure_kv_capacity(eng, eng->seq_pos + (uint32_t)actual_prompt + 1u)) {
                if (stats) memset(stats, 0, sizeof(*stats));
                return 0;
            }
            if (mtp_k > 0 && !qwen4_ensure_mtp_kv_capacity(eng, eng->seq_pos + (uint32_t)actual_prompt + 1u)) {
                if (stats) memset(stats, 0, sizeof(*stats));
                return 0;
            }
        }

        // Prepare exact 3D interleaved M-RoPE positions & vision span index map if multimodal
        const bool has_vis = (vision_spans != nullptr && n_vision_spans > 0 && actual_prompt > 0);
        std::vector<std::pair<int, const float*>> vis_lookup; // per-prompt-token optional embed ptr
        bool pos_thw_ready = false;

        if (has_vis) {
            // Backfill earlier pure-text positions if this is the first multimodal turn in a chat
            uint32_t* pthw = (uint32_t*)eng->buf_pos_thw.contents;
            if (!eng->use_mrope_active && eng->seq_pos > 0) {
                for (uint32_t p = 0; p < eng->seq_pos; p++) {
                    uint32_t* dst = pthw + (size_t)p * 4u;
                    dst[0] = p; dst[1] = p; dst[2] = p; dst[3] = 0u;
                }
            }
            eng->use_mrope_active = true;

            // Sort spans by token_offset (defensive)
            std::vector<const Qwen4VisionSpan*> spans;
            spans.reserve((size_t)n_vision_spans);
            for (int s = 0; s < n_vision_spans; s++) {
                if (vision_spans[s].embeds_f32 && vision_spans[s].grid_h >= 2 && vision_spans[s].grid_w >= 2) {
                    spans.push_back(&vision_spans[s]);
                }
            }
            std::sort(spans.begin(), spans.end(), [](const Qwen4VisionSpan* a, const Qwen4VisionSpan* b) {
                return a->token_offset < b->token_offset;
            });

            vis_lookup.assign((size_t)actual_prompt, {-1, nullptr});
            int cur_rope_pos = (int)eng->seq_pos + eng->mrope_delta;
            size_t sp_idx = 0;
            int t = 0;
            while (t < actual_prompt) {
                while (sp_idx < spans.size() && spans[sp_idx]->token_offset < t) sp_idx++;
                if (sp_idx < spans.size() && spans[sp_idx]->token_offset == t) {
                    const Qwen4VisionSpan* sp = spans[sp_idx++];
                    int llm_h = sp->grid_h / 2;
                    int llm_w = sp->grid_w / 2;
                    int n_vis = llm_h * llm_w;
                    for (int r = 0; r < llm_h; r++) {
                        for (int c = 0; c < llm_w; c++) {
                            int local_i = r * llm_w + c;
                            if (t + local_i >= actual_prompt) break;
                            uint32_t gpos = eng->seq_pos + (uint32_t)(t + local_i);
                            uint32_t* dst = pthw + (size_t)gpos * 4u;
                            dst[0] = (uint32_t)cur_rope_pos;
                            dst[1] = (uint32_t)(cur_rope_pos + r);
                            dst[2] = (uint32_t)(cur_rope_pos + c);
                            dst[3] = 0u;
                            vis_lookup[(size_t)(t + local_i)] = {local_i, sp->embeds_f32 + (size_t)local_i * 2048u};
                        }
                    }
                    cur_rope_pos += std::max(llm_h, llm_w);
                    t += n_vis;
                } else {
                    uint32_t gpos = eng->seq_pos + (uint32_t)t;
                    uint32_t* dst = pthw + (size_t)gpos * 4u;
                    dst[0] = (uint32_t)cur_rope_pos;
                    dst[1] = (uint32_t)cur_rope_pos;
                    dst[2] = (uint32_t)cur_rope_pos;
                    dst[3] = 0u;
                    cur_rope_pos += 1;
                    t += 1;
                }
            }
            eng->mrope_delta = cur_rope_pos - (int)(eng->seq_pos + (uint32_t)actual_prompt);
            pos_thw_ready = true;
        }

        std::vector<float> chunk_vis_emb;
        std::vector<uint8_t> chunk_vis_msk;
        auto run_prefill_chunk = [&](int off, uint32_t chunk) {
            const float* vis_ptr = nullptr;
            const uint8_t* msk_ptr = nullptr;
            if (has_vis) {
                bool any_v = false;
                for (uint32_t i = 0; i < chunk; i++) {
                    if (vis_lookup[(size_t)(off + (int)i)].second != nullptr) { any_v = true; break; }
                }
                if (any_v) {
                    chunk_vis_emb.resize((size_t)chunk * 2048u);
                    chunk_vis_msk.assign(chunk, 0u);
                    for (uint32_t i = 0; i < chunk; i++) {
                        const float* ep = vis_lookup[(size_t)(off + (int)i)].second;
                        if (ep) {
                            memcpy(chunk_vis_emb.data() + (size_t)i * 2048u, ep, 2048u * sizeof(float));
                            chunk_vis_msk[i] = 1u;
                        }
                    }
                    vis_ptr = chunk_vis_emb.data();
                    msk_ptr = chunk_vis_msk.data();
                }
            }
            forward_main_chunk(eng, prompt_tokens + off, chunk, eng->seq_pos, false, false,
                               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, -1.0f,
                               vis_ptr, msk_ptr, pos_thw_ready);
        };

        if (mtp_k > 0 && actual_prompt > 0) {
            eng->mtp_pos = eng->seq_pos;
            int off = 0;
            while (off < actual_prompt) {
                if (is_cancelled()) break;
                uint32_t chunk = (uint32_t)std::min<int>(actual_prompt - off, (int)kMaxBatchPrefill);
                run_prefill_chunk(off, chunk);
                eng->seq_pos += chunk;
                if (off + (int)chunk < actual_prompt) {
                    // Zero-copy interleaved MTP prefill (eliminates 32 GB prefill_H_all at 1M!)
                    forward_mtp_step(eng, prompt_tokens + off + 1, eng->buf_H, 0, chunk,
                                     eng->mtp_pos + 1u + (uint32_t)off, false, -1, -1.0f);
                } else {
                    mtp_last_chunk_off = off;
                    mtp_last_chunk_len = chunk;
                }
                off += (int)chunk;
            }
            logits = (const float*)eng->buf_logits.contents;
        } else if (actual_prompt > 0) {
            int off = 0;
            while (off < actual_prompt) {
                if (is_cancelled()) break;
                uint32_t chunk = (uint32_t)std::min<int>(actual_prompt - off, (int)kMaxBatchPrefill);
                run_prefill_chunk(off, chunk);
                eng->seq_pos += chunk;
                off += (int)chunk;
            }
            logits = (const float*)eng->buf_logits.contents;
        } else {
            logits = (const float*)eng->buf_logits.contents;
        }
        double t1 = now_sec();
        const uint32_t seq_pos_after_prefill = eng->seq_pos;

        int n_gen = 0, mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0, cpu_fallbacks = 0;
        int stopped_by_cancel = 0;
        double decode_gpu_sec = 0.0;

        if (is_cancelled() || max_new_tokens <= 0 || eng->seq_pos + 1 >= eng->max_seq) {
            stopped_by_cancel = is_cancelled() ? 1 : 0;
            if (stats) *stats = {t1 - t0, 0.0, 0.0, t1 - t0, actual_prompt, 0, 0, 0, 0, 0, stopped_by_cancel};
            return 0;
        }

        // First token from prefill logits
        int cur_tok = sample_from_logits(logits, temperature, top_p, top_k, rng);
        double ttft_sec = now_sec() - t0;
        n_gen++;
        if (token_cb) token_cb(cur_tok, ttft_sec, 1, token_ctx);
        if (is_stop(cur_tok) || n_gen >= max_new_tokens || is_cancelled()) {
            stopped_by_cancel = is_cancelled() ? 1 : 0;
            if (stats) *stats = {t1 - t0, 0.0, 0.0, ttft_sec, actual_prompt, n_gen, 0, 0, 0, 0, stopped_by_cancel};
            return n_gen;
        }

        double td0 = now_sec();

        if (mtp_k == 0 && eng->buf_ple != nil) {
            // ================================================================
            // ZERO-BUBBLE 2-DEEP GPU-PIPELINED DECODE LOOP
            // (GPU PLE Q4 + Single Unretained CB + On-GPU Exact Sampling!)
            // ================================================================
            DecodeCtrlHost* ctrl = (DecodeCtrlHost*)eng->buf_decode_ctrl.contents;
            StepResultHost* sres = (StepResultHost*)eng->buf_step_res.contents;
            int* tin  = (int*)eng->buf_token_in.contents;

            ctrl->n_stop_ids = (uint32_t)std::min<int>(n_stop_ids, 8);
            for (uint32_t s = 0; s < ctrl->n_stop_ids; s++) ctrl->stop_ids[s] = stop_ids[s];

            struct InFlight {
                id<MTLCommandBuffer> cb;
                uint32_t step_idx;
                uint32_t slot;
                uint32_t logits_slot;
            };

            int rem = std::min<int>(max_new_tokens - n_gen, (int)(eng->max_seq - eng->seq_pos - 1));
            int next_tok_seed = cur_tok;

            while (rem > 0 && !is_cancelled()) {
                if (!qwen4_ensure_kv_capacity(eng, eng->seq_pos + 1u)) break;
                int* hist = (int*)eng->buf_token_hist.contents;
                int batch_rem = std::min<int>(rem, (int)(eng->kv_cap - eng->seq_pos));
                if (batch_rem <= 0) break;

                tin[0] = next_tok_seed;
                hist[eng->seq_pos + 2u] = next_tok_seed;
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
                    uint32_t conv_parity = idx & 1u;
                    uint32_t slot = idx & 15u;
                    uint32_t lslot = idx & 1u;
                    uint32_t is_last = ((int)submitted >= batch_rem) ? 1u : 0u;
                    float rval = u01(rng);
                    id<MTLCommandBuffer> cb = encode_decode_m1_pipelined_cb(
                        eng, pos, conv_parity, slot, lslot, is_last,
                        temperature, top_p, top_k, rval
                    );
                    q.push_back({cb, idx, slot, lslot});
                };

                // Prime pipeline to depth 2!
                while (q.size() < max_depth && (int)submitted < batch_rem) {
                    submit_next();
                }

                bool need_restart = false;
                while (!q.empty()) {
                    InFlight cur = q.front();
                    q.pop_front();
                    [cur.cb waitUntilCompleted];

                    // Mirror external cancel_flag into GPU-visible buffer immediately
                    if (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_ACQUIRE) != 0u) {
                        qwen4_request_cancel(eng);
                    }

                    double g_dt = cur.cb.GPUEndTime - cur.cb.GPUStartTime;
                    if (g_dt > 0.0 && g_dt < 10.0) decode_gpu_sec += g_dt;

                    StepResultHost res = sres[cur.slot];
                    if (res.status == 0) {
                        n_gen++;
                        if (token_cb) token_cb(res.token_id, now_sec() - t0, 0, token_ctx);
                        if (!is_cancelled() && (int)submitted < batch_rem) {
                            submit_next();
                        }
                    } else if (res.status == 1) {
                        bool cancelled_now = is_cancelled();
                        bool hit_stop = is_stop(res.token_id);
                        if (!cancelled_now || hit_stop) {
                            n_gen++;
                            if (token_cb) token_cb(res.token_id, now_sec() - t0, 0, token_ctx);
                        } else {
                            stopped_by_cancel = 1;
                        }
                        // Drain remaining speculatively queued CB (aborted safely on GPU without mutating state!)
                        while (!q.empty()) {
                            [q.front().cb waitUntilCompleted];
                            q.pop_front();
                        }
                        uint32_t executed = ctrl->step_count;
                        eng->seq_pos += executed;
                        if (executed & 1u) std::swap(eng->buf_dn_conv, eng->buf_dn_conv_alt);
                        // If we stopped solely because we reached current dynamic kv_cap boundary, grow & seamlessly continue!
                        if (!cancelled_now && !hit_stop && n_gen < max_new_tokens && eng->seq_pos + 1u < eng->max_seq) {
                            next_tok_seed = res.token_id;
                            rem = std::min<int>(max_new_tokens - n_gen, (int)(eng->max_seq - eng->seq_pos - 1));
                            need_restart = (rem > 0);
                        } else {
                            rem = 0;
                        }
                        break;
                    } else {
                        // Rare CPU tail fallback (status == 2): drain trailing no-op CB, sync exact state, sample on CPU!
                        while (!q.empty()) {
                            [q.front().cb waitUntilCompleted];
                            q.pop_front();
                        }
                        uint32_t executed = ctrl->step_count;
                        eng->seq_pos += executed;
                        if (executed & 1u) std::swap(eng->buf_dn_conv, eng->buf_dn_conv_alt);
                        cpu_fallbacks++;

                        const float* lptr = (const float*)eng->buf_logits.contents + (size_t)cur.logits_slot * kVocabSize;
                        int chosen = sample_from_logits(lptr, temperature, top_p, top_k, rng);
                        n_gen++;
                        if (token_cb) token_cb(chosen, now_sec() - t0, 0, token_ctx);
                        if (is_stop(chosen) || n_gen >= max_new_tokens || is_cancelled()) {
                            if (is_cancelled()) stopped_by_cancel = 1;
                            rem = 0;
                            break;
                        }
                        next_tok_seed = chosen;
                        rem = std::min<int>(max_new_tokens - n_gen, (int)(eng->max_seq - eng->seq_pos - 1));
                        need_restart = true;
                        break;
                    }
                }
                if (!need_restart) {
                    // Normal completion of entire batch (if loop ended without status==1)
                    if (rem > 0) {
                        uint32_t executed = ctrl->step_count;
                        eng->seq_pos += executed;
                        if (executed & 1u) std::swap(eng->buf_dn_conv, eng->buf_dn_conv_alt);
                        rem = 0;
                    }
                    break;
                }
            }
        } else if (mtp_k == 0) {
            // Fallback synchronous M=1 decode (when PLE Q4 GPU buffer unavailable)
            while (n_gen < max_new_tokens && eng->seq_pos + 1 < eng->max_seq && !is_cancelled()) {
                logits = qwen4_decode_one(eng, cur_tok);
                decode_gpu_sec += eng->last_gpu_sec;
                cur_tok = sample_from_logits(logits, temperature, top_p, top_k, rng);
                n_gen++;
                if (token_cb) token_cb(cur_tok, now_sec() - t0, 0, token_ctx);
                if (is_stop(cur_tok)) break;
            }
            if (is_cancelled()) stopped_by_cancel = 1;
        } else {
            // Streaming MTP speculative decode (exact rejection sampling + GPU-filtered zero-CPU-scan!)
            float gpu_filt_t = (temperature > 1e-6f) ? temperature : 0.0f;
            if (mtp_last_chunk_len > 0u) {
                std::vector<int> mtp_in(mtp_last_chunk_len);
                for (uint32_t i = 0; i + 1u < mtp_last_chunk_len; i++) {
                    mtp_in[i] = prompt_tokens[mtp_last_chunk_off + (int)i + 1];
                }
                mtp_in[mtp_last_chunk_len - 1u] = cur_tok;
                forward_mtp_step(eng, mtp_in.data(), eng->buf_H, 0, mtp_last_chunk_len,
                                 eng->mtp_pos + 1u + (uint32_t)mtp_last_chunk_off, true, -1, gpu_filt_t);
                eng->mtp_pos = eng->seq_pos;
            }

            SparseDist draft_probs[kMaxMtpK], target_probs;
            int draft_toks[kMaxMtpK], verify_in[kMaxMtpK + 1];
            std::vector<float> last_mtp_H(8192u);
            if (mtp_last_chunk_len > 0u) {
                memcpy(last_mtp_H.data(), (const float*)eng->buf_mtp_H.contents + (size_t)(mtp_last_chunk_len - 1u) * 8192u, 8192u * sizeof(float));
            }
            bool have_first_draft_logits = (mtp_last_chunk_len > 0u);

            while (n_gen < max_new_tokens && eng->seq_pos + (uint32_t)mtp_k + 2 < eng->max_seq && !is_cancelled()) {
                mtp_rounds++;
                int K = std::min<int>(mtp_k, max_new_tokens - n_gen);
                uint32_t mtp_cur_pos = eng->seq_pos;
                for (int d = 0; d < K; d++) {
                    if (d == 0 && have_first_draft_logits) {
                        draft_toks[0] = sample_from_gpu_mtp(
                            eng, 0, (const float*)eng->buf_logits.contents, temperature, top_p, top_k, rng,
                            (temperature > 1e-6f ? &draft_probs[0] : nullptr)
                        );
                        have_first_draft_logits = false;
                    } else {
                        int in_tok = (d == 0) ? cur_tok : draft_toks[d - 1];
                        memcpy(eng->buf_mtp_prev_H.contents, last_mtp_H.data(), 8192u * sizeof(float));
                        forward_mtp_step(eng, &in_tok, eng->buf_mtp_prev_H, 0, 1, mtp_cur_pos + (uint32_t)d, true, -1, gpu_filt_t);
                        decode_gpu_sec += eng->last_gpu_sec;
                        memcpy(last_mtp_H.data(), eng->buf_mtp_H.contents, 8192u * sizeof(float));
                        draft_toks[d] = sample_from_gpu_mtp(
                            eng, 0, (const float*)eng->buf_logits.contents, temperature, top_p, top_k, rng,
                            (temperature > 1e-6f ? &draft_probs[d] : nullptr)
                        );
                    }
                }
                mtp_drafted += K;

                verify_in[0] = cur_tok;
                for (int d = 0; d < K; d++) verify_in[d + 1] = draft_toks[d];

                uint32_t M_ver = (uint32_t)(K + 1);
                uint32_t base_pos = eng->seq_pos;
                forward_main_chunk(eng, verify_in, M_ver, base_pos, true, true,
                                   nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, gpu_filt_t);
                decode_gpu_sec += eng->last_gpu_sec;

                const float* all_logits = (const float*)eng->buf_logits.contents;
                int n_acc = 0, next_tok = 0;

                for (int d = 0; d < K; d++) {
                    const float* t_logits = all_logits + (size_t)d * kVocabSize;
                    if (temperature <= 1e-6f) {
                        int argm = ((const MtpFilterMetaHost*)eng->buf_mtp_meta.contents)[d].argmax_id;
                        if (argm == draft_toks[d]) n_acc++;
                        else { next_tok = argm; break; }
                    } else {
                        build_sparse_probs_from_gpu(eng, (uint32_t)d, t_logits, temperature, top_p, top_k, target_probs);
                        int dt = draft_toks[d];
                        float p_val = sparse_lookup(target_probs, dt);
                        float q_val = sparse_lookup(draft_probs[d], dt);
                        float accept_p = (q_val > 0.0f) ? std::min(1.0f, p_val / q_val) : 0.0f;
                        if (u01(rng) < accept_p) {
                            n_acc++;
                        } else {
                            next_tok = sample_sparse_residual(target_probs, draft_probs[d], t_logits, temperature, top_p, top_k, rng);
                            break;
                        }
                    }
                }
                if (n_acc == K) {
                    next_tok = sample_from_gpu_mtp(eng, (uint32_t)K, all_logits + (size_t)K * kVocabSize,
                                                   temperature, top_p, top_k, rng);
                }
                mtp_accepted += n_acc;

                uint32_t kept = (uint32_t)(n_acc + 1);
                eng->seq_pos = base_pos + kept;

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
                bool need_blit = !(K == 1 && n_acc == 1);
                if (stopped || n_gen >= max_new_tokens || is_cancelled()) {
                    if (is_cancelled()) stopped_by_cancel = 1;
                    if (need_blit) commit_deltanet_snapshot(eng, kept - 1u);
                    break;
                }

                cur_tok = next_tok;
                int mtp_sync_toks[kMaxMtpK + 1];
                for (int d = 0; d < n_acc; d++) mtp_sync_toks[d] = draft_toks[d];
                mtp_sync_toks[n_acc] = cur_tok;
                // Zero-copy: forward_mtp_step reads prev_H directly from eng->buf_H (never mutated by MTP!)
                forward_mtp_step(eng, mtp_sync_toks, eng->buf_H, 0, kept, base_pos + 1u, true,
                                 need_blit ? (int)(kept - 1u) : -1, gpu_filt_t);
                decode_gpu_sec += eng->last_gpu_sec;
                if (mtp_k > 1) {
                    memcpy(last_mtp_H.data(), (const float*)eng->buf_mtp_H.contents + (size_t)(kept - 1u) * 8192u, 8192u * sizeof(float));
                }
                have_first_draft_logits = true;
            }
        }

        // Keep buf_pos_thw synced for any decoded text tokens so future multi-turn prefills
        // compressing a straddling 4-token QSA group read exact positions!
        if (eng->use_mrope_active && eng->seq_pos > seq_pos_after_prefill) {
            uint32_t* pthw = (uint32_t*)eng->buf_pos_thw.contents;
            for (uint32_t p = seq_pos_after_prefill; p < eng->seq_pos && p < eng->max_seq; p++) {
                uint32_t rp = (uint32_t)((int)p + eng->mrope_delta);
                uint32_t* dst = pthw + (size_t)p * 4u;
                dst[0] = rp; dst[1] = rp; dst[2] = rp; dst[3] = 0u;
            }
        }

        double td1 = now_sec();
        if (stats) {
            *stats = {
                t1 - t0, td1 - td0, decode_gpu_sec, ttft_sec,
                actual_prompt, n_gen,
                mtp_rounds, mtp_drafted, mtp_accepted,
                cpu_fallbacks, stopped_by_cancel
            };
        }
        return n_gen;
    }
}

int qwen4_generate_stream(
    Qwen4Engine* eng,
    const int* prompt_tokens, int n_prompt,
    int max_new_tokens,
    float temperature, float top_p, int top_k, uint64_t seed,
    int mtp_k,
    const int* stop_ids, int n_stop_ids,
    volatile uint32_t* cancel_flag,
    Qwen4TokenCallback token_cb,
    void* token_ctx,
    Qwen4StreamStats* stats
) {
    return qwen4_generate_stream_mm(
        eng, prompt_tokens, n_prompt, nullptr, 0,
        max_new_tokens, temperature, top_p, top_k, seed, mtp_k,
        stop_ids, n_stop_ids, cancel_flag, token_cb, token_ctx, stats
    );
}

void qwen4_vision_calc_grid(
    int width, int height, int max_pixels,
    int* out_grid_h, int* out_grid_w, int* out_n_tokens
) {
    qwen4_vision_calc_grid_impl(width, height, max_pixels, out_grid_h, out_grid_w, out_n_tokens);
}

int qwen4_load_vision(Qwen4Engine* eng, const char* vision_bin_path) {
    if (!eng) return -1;
    if (eng->vision) return 0;

    std::vector<std::string> candidates;
    if (vision_bin_path && vision_bin_path[0]) {
        candidates.push_back(vision_bin_path);
    }
    if (!eng->model_dir_str.empty()) {
        candidates.push_back(eng->model_dir_str + "/qwen4_vision.bin");
        // Also check sibling base model dir (e.g. Qwen4-35B-A3B-metal/qwen4_vision.bin)
        size_t slash = eng->model_dir_str.find_last_of('/');
        if (slash != std::string::npos) {
            std::string parent = eng->model_dir_str.substr(0, slash);
            candidates.push_back(parent + "/Qwen4-35B-A3B-metal/qwen4_vision.bin");
            candidates.push_back(parent + "/qwen4_vision.bin");
        }
    }

    for (const auto& p : candidates) {
        if (access(p.c_str(), R_OK) == 0) {
            eng->vision = qwen4_vision_create(eng->dev, eng->queue, eng->lib, p.c_str());
            if (eng->vision) return 0;
        }
    }
    return -1;
}

int qwen4_has_vision(const Qwen4Engine* eng) {
    return (eng && eng->vision != nullptr) ? 1 : 0;
}

int qwen4_encode_image(
    Qwen4Engine* eng,
    const Qwen4ImageInput* img,
    int* out_grid_h,
    int* out_grid_w,
    float* out_embeds_f32,
    int max_tokens_cap
) {
    if (!eng || !img) return -1;
    if (!eng->vision && out_embeds_f32 != nullptr) {
        if (qwen4_load_vision(eng, nullptr) != 0) return -1;
    }
    if (!out_embeds_f32) {
        int n_vis = 0;
        qwen4_vision_calc_grid_impl(img->width, img->height, img->max_pixels, out_grid_h, out_grid_w, &n_vis);
        return n_vis;
    }
    return qwen4_vision_encode_rgb(eng->vision, img, out_grid_h, out_grid_w, out_embeds_f32, max_tokens_cap);
}

void qwen4_run_quick_bench(Qwen4Engine* eng, int n_warmup, int n_iters, Qwen4BenchResult* out_res) {
    if (!eng || !out_res) return;
    @autoreleasepool {
        qwen4_reset(eng);
        int dummy[16];
        for (int i = 0; i < 16; i++) dummy[i] = 100 + i;
        qwen4_prefill(eng, dummy, 16);

        for (int i = 0; i < n_warmup; i++) qwen4_decode_one(eng, 200 + i);
        double gpu_sum = 0.0;
        double t0 = now_sec();
        for (int i = 0; i < n_iters; i++) {
            qwen4_decode_one(eng, 300 + i * 17);
            gpu_sum += eng->last_gpu_sec;
        }
        double dt = now_sec() - t0;
        double ms = dt * 1e3 / n_iters;
        double gpu_ms = gpu_sum * 1e3 / n_iters;
        double tps = n_iters / dt;
        double gpu_tps = n_iters / std::max(gpu_sum, 1e-9);
        double eff_bw = 2.031 / (ms * 1e-3);

        // Now benchmark our zero-bubble pipelined stream path (with sampling T=0.7, top_p=0.95, top_k=20)!
        qwen4_reset(eng);
        Qwen4StreamStats sst{};
        qwen4_generate_stream(eng, dummy, 16, n_iters + 1, 0.7f, 0.95f, 20, 42, 0, nullptr, 0, nullptr, nullptr, nullptr, &sst);
        double pipe_wall_tps = (sst.decode_tokens > 1 && sst.decode_sec > 1e-9)
            ? ((double)(sst.decode_tokens - 1) / sst.decode_sec) : tps;
        double pipe_gpu_tps = (sst.decode_tokens > 1 && sst.decode_gpu_sec > 1e-9)
            ? ((double)(sst.decode_tokens - 1) / sst.decode_gpu_sec) : gpu_tps;
        double pipe_bw = 2.031 * pipe_wall_tps;

        out_res->wall_ms_per_tok    = ms;
        out_res->gpu_ms_per_tok     = gpu_ms;
        out_res->wall_tps           = tps;
        out_res->gpu_tps            = gpu_tps;
        out_res->eff_bw_gbs         = eff_bw;
        out_res->pct_of_ceiling     = 100.0 * pipe_bw / 356.23;
        out_res->pipelined_wall_tps = pipe_wall_tps;
        out_res->pipelined_gpu_tps  = pipe_gpu_tps;
        out_res->pipelined_bw_gbs   = pipe_bw;
        qwen4_reset(eng);
    }
}

void qwen4_benchmark_decode(Qwen4Engine* eng, int n_warmup, int n_iters) {
    @autoreleasepool {
        qwen4_reset(eng);
        int dummy[16];
        for (int i = 0; i < 16; i++) dummy[i] = 100 + i;
        qwen4_prefill(eng, dummy, 16);

        for (int i = 0; i < n_warmup; i++) qwen4_decode_one(eng, 200 + i);
        double ple_sum = 0.0, enc_sum = 0.0, gpu_sum = 0.0;
        double t0 = now_sec();
        for (int i = 0; i < n_iters; i++) {
            qwen4_decode_one(eng, 300 + i * 17); // brand-new distinct tokens every iter!
            ple_sum += eng->last_ple_sec;
            enc_sum += eng->last_enc_sec;
            gpu_sum += eng->last_gpu_sec;
        }
        double dt = now_sec() - t0;
        double ms = dt * 1e3 / n_iters;
        double tps = n_iters / dt;
        // True active DRAM traffic per token (BF16 DeltaNet S R+W): 1.868 Q4 + 0.055 FP16 + 0.108 DN/KV/HC = 2.031 GB!
        double eff_bw = 2.031 / (ms * 1e-3);
        printf("Single-token decode (%d iters): %.3f ms/tok -> %.2f tok/s (%.1f GB/s effective BW = %.1f%% of 356 GB/s ceiling!)\n",
               n_iters, ms, tps, eff_bw, 100.0 * eff_bw / 356.23);
        printf("  Step anatomy: ple_cpu=%.3f ms | cpu_enc=%.3f ms (overlapped!) | gpu_exec=%.3f ms (%.2f tok/s GPU) | wall=%.3f ms\n",
               ple_sum * 1e3 / n_iters, enc_sum * 1e3 / n_iters, gpu_sum * 1e3 / n_iters,
               (double)n_iters / gpu_sum, ms);
    }
}

void qwen4_profile_breakdown(Qwen4Engine* eng, int n_iters) {
    @autoreleasepool {
        auto time_gpu = [&](const char* name, double bytes_mb, void (^fn)(id<MTLComputeCommandEncoder>)) {
            {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (int r = 0; r < 5; r++) fn(enc);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (int r = 0; r < n_iters; r++) fn(enc);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / n_iters;
            double bw = (bytes_mb > 0) ? (bytes_mb / gpu_ms) : 0.0;
            printf("  %-34s: %7.3f ms/tok  (%6.1f GB/s, %6.1f MB)\n", name, gpu_ms, bw, bytes_mb);
        };

        memset(eng->buf_decode_ctrl.contents, 0, eng->buf_decode_ctrl.length);
        printf("\n=== PER-COMPONENT GPU BREAKDOWN (v5 FINE-GRAINED) ===\n");
        time_gpu("81x HC ALL (norm+down+up)", 196.0, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) {
                encode_hc_pre_mix(eng, enc, eng->layers[i].attn_hc, eng->buf_H, 1, true);
                encode_hc_pre_mix(eng, enc, eng->layers[i].mlp_hc, eng->buf_H, 1, true);
            }
            encode_hc_pre_mix(eng, enc, eng->w_final_hc, eng->buf_H, 1, false);
        });
        time_gpu("  -> 81x HC norm_only only", 5.2, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) {
                const HCRefs* hcs[2] = {&eng->layers[i].attn_hc, &eng->layers[i].mlp_hc};
                for (int k = 0; k < 2; k++) {
                    [enc setComputePipelineState:eng->pso_hc_norm_only];
                    [enc setBuffer:eng->buf_H offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_core offset:hcs[k]->norm.offset atIndex:1];
                    [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier(enc);
                }
            }
            [enc setComputePipelineState:eng->pso_hc_norm_only];
            [enc setBuffer:eng->buf_H offset:0 atIndex:0];
            [enc setBuffer:eng->buf_core offset:eng->w_final_hc.norm.offset atIndex:1];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);
        });
        time_gpu("  -> 81x HC down_sk8_nr2 only", 95.4, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t uc1 = 1u, uc0 = 0u;
            for (int i = 0; i < 40; i++) {
                const HCRefs* hcs[2] = {&eng->layers[i].attn_hc, &eng->layers[i].mlp_hc};
                for (int k = 0; k < 2; k++) {
                    [enc setComputePipelineState:eng->pso_hc_down_m1];
                    [enc setBuffer:eng->buf_core offset:hcs[k]->down.q.offset atIndex:0];
                    [enc setBuffer:eng->buf_core offset:hcs[k]->down.sb.offset atIndex:1];
                    [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_hc_mid offset:0 atIndex:3];
                    [enc setBuffer:eng->buf_core offset:hcs[k]->inject.offset atIndex:4];
                    [enc setBuffer:eng->buf_inj_w offset:0 atIndex:5];
                    [enc setBytes:&uc1 length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(132, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier(enc);
                }
            }
            [enc setComputePipelineState:eng->pso_hc_down_m1];
            [enc setBuffer:eng->buf_core offset:eng->w_final_hc.down.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:eng->w_final_hc.down.sb.offset atIndex:1];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:2];
            [enc setBuffer:eng->buf_hc_mid offset:0 atIndex:3];
            [enc setBuffer:eng->buf_core offset:0 atIndex:4];
            [enc setBuffer:eng->buf_inj_w offset:0 atIndex:5];
            [enc setBytes:&uc0 length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);
        });
        time_gpu("  -> 81x HC up_interl (128x128)", 95.4, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) {
                const HCRefs* hcs[2] = {&eng->layers[i].attn_hc, &eng->layers[i].mlp_hc};
                for (int k = 0; k < 2; k++) {
                    [enc setComputePipelineState:eng->pso_hc_up_m1];
                    [enc setBuffer:eng->buf_core offset:hcs[k]->up.q.offset atIndex:0];
                    [enc setBuffer:eng->buf_core offset:hcs[k]->up.sb.offset atIndex:1];
                    [enc setBuffer:eng->buf_hc_mid offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_H_norm offset:0 atIndex:3];
                    [enc setBuffer:eng->buf_mixed offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier(enc);
                }
            }
            [enc setComputePipelineState:eng->pso_hc_up_m1];
            [enc setBuffer:eng->buf_core offset:eng->w_final_hc.up.q.offset atIndex:0];
            [enc setBuffer:eng->buf_core offset:eng->w_final_hc.up.sb.offset atIndex:1];
            [enc setBuffer:eng->buf_hc_mid offset:0 atIndex:2];
            [enc setBuffer:eng->buf_H_norm offset:0 atIndex:3];
            [enc setBuffer:eng->buf_mixed offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(enc);
        });
        time_gpu("30x Lin in_ab_sk4 || in_qkvz NR4", 432.6, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) if (!eng->layers[i].is_full_attn) {
                [enc setComputePipelineState:eng->pso_lin_ab_m1_sk4];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].lin_ab.offset atIndex:0];
                [enc setBuffer:eng->buf_mixed offset:0 atIndex:1];
                [enc setBuffer:eng->buf_ab offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                encode_q4_linear(eng, enc, eng->layers[i].lin_qkvz, eng->buf_mixed, 0, eng->buf_qkvz, 0, 1, 12288, 2048);
                barrier(enc);
            }
        });
        time_gpu("30x Lin FUSED 1-TG/head DN (30b)", 70.0, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) if (!eng->layers[i].is_full_attn) {
                const LayerRefs& L = eng->layers[i];
                size_t S_off = (size_t)L.lin_idx * 32u * 128u * 128u * kDnStateBytes;
                size_t c_off = (size_t)L.lin_idx * 3u * 8192u * sizeof(float);
                [enc setComputePipelineState:eng->pso_dn_conv_step_fused_1tg_m1_pipe];
                [enc setBuffer:eng->buf_qkvz offset:0 atIndex:0];
                [enc setBuffer:eng->buf_core offset:L.lin_conv.offset atIndex:1];
                [enc setBuffer:eng->buf_dn_conv offset:c_off atIndex:2];
                [enc setBuffer:eng->buf_dn_conv_alt offset:c_off atIndex:3];
                [enc setBuffer:eng->buf_ab offset:0 atIndex:4];
                [enc setBuffer:eng->buf_core offset:L.lin_neg_exp_A.offset atIndex:5];
                [enc setBuffer:eng->buf_core offset:L.lin_dt_bias.offset atIndex:6];
                [enc setBuffer:eng->buf_dn_S offset:S_off atIndex:7];
                [enc setBuffer:eng->buf_core offset:L.lin_norm.offset atIndex:8];
                [enc setBuffer:eng->buf_core_out offset:0 atIndex:9];
                [enc setBuffer:eng->buf_decode_ctrl offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu("30x Lin out_proj_hc NR4 [2048x4096]", 141.6, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) if (!eng->layers[i].is_full_attn)
                encode_out_proj_and_hc_inject(eng, enc, eng->layers[i].lin_out, eng->buf_core_out, eng->buf_H, 1, 4096);
        });
        time_gpu("10x Full Attn (pos=100, SplitKV)", 164.0, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) if (eng->layers[i].is_full_attn) {
                const LayerRefs& L = eng->layers[i];
                int fl = L.full_idx;
                encode_full_attn_block(eng, enc, L, eng->buf_H, eng->buf_kv_k[fl], 0, eng->buf_kv_v[fl], 0,
                                       eng->buf_idx_k_raw[fl], 0, eng->buf_idx_k_comp[fl], 0, 100, 1);
            }
        });
        time_gpu("  -> 10x attn_qkv_idx only", 113.5, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) if (eng->layers[i].is_full_attn) {
                encode_q4_linear(eng, enc, eng->layers[i].attn_qkv_idx, eng->buf_mixed, 0, eng->buf_qkvz, 0, 1, 9856, 2048);
                barrier(enc);
            }
        });
        time_gpu("  -> 10x qsa_prep+attn (pos=100)", 5.0, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t pos = 100, M1 = 1;
            for (int i = 0; i < 40; i++) if (eng->layers[i].is_full_attn) {
                const LayerRefs& L = eng->layers[i];
                int fl = L.full_idx;
                [enc setComputePipelineState:eng->pso_qsa_prep_m1_pipe];
                [enc setBuffer:eng->buf_qkvz offset:0 atIndex:0];
                [enc setBuffer:eng->buf_core offset:L.attn_q_norm.offset atIndex:1];
                [enc setBuffer:eng->buf_core offset:L.attn_k_norm.offset atIndex:2];
                [enc setBuffer:eng->buf_core offset:L.attn_idx_q_norm.offset atIndex:3];
                [enc setBuffer:eng->buf_core offset:L.attn_idx_k_norm.offset atIndex:4];
                [enc setBuffer:eng->buf_q offset:0 atIndex:5];
                [enc setBuffer:eng->buf_gate offset:0 atIndex:6];
                [enc setBuffer:eng->buf_kv_k[fl] offset:0 atIndex:7];
                [enc setBuffer:eng->buf_kv_v[fl] offset:0 atIndex:8];
                [enc setBuffer:eng->buf_idx_q offset:0 atIndex:9];
                [enc setBuffer:eng->buf_idx_k_raw[fl] offset:0 atIndex:10];
                [enc setBuffer:eng->buf_idx_k_comp[fl] offset:0 atIndex:11];
                int32_t rd0 = 0;
                [enc setBuffer:eng->buf_zero_ctrl offset:0 atIndex:12];
                [enc setBytes:&pos length:4 atIndex:13];
                [enc setBytes:&rd0 length:4 atIndex:14];
                [enc dispatchThreadgroups:MTLSizeMake(23, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
                [enc setComputePipelineState:eng->pso_qsa_attn];
                [enc setBuffer:eng->buf_q offset:0 atIndex:0];
                [enc setBuffer:eng->buf_gate offset:0 atIndex:1];
                [enc setBuffer:eng->buf_kv_k[fl] offset:0 atIndex:2];
                [enc setBuffer:eng->buf_kv_v[fl] offset:0 atIndex:3];
                [enc setBuffer:eng->buf_topk_grp offset:0 atIndex:4];
                [enc setBuffer:eng->buf_core_out offset:0 atIndex:5];
                [enc setBytes:&pos length:4 atIndex:6];
                [enc setBytes:&M1 length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu("  -> 10x attn_o_hc only", 47.2, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) if (eng->layers[i].is_full_attn)
                encode_out_proj_and_hc_inject(eng, enc, eng->layers[i].attn_o, eng->buf_core_out, eng->buf_H, 1, 4096);
        });
        time_gpu("40x MoE ALL (rtr+sh||topk+8gu+dn)", 679.1, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) {
                encode_moe_m1_or_dedup(eng, enc, eng->layers[i], eng->buf_H, 1);
            }
        });
        time_gpu("1x lm_head [248320x2048]", 286.1, ^(id<MTLComputeCommandEncoder> enc) {
            encode_q4_linear(eng, enc, eng->w_lm_head, eng->buf_mixed, 0, eng->buf_logits, 0, 1, kVocabSize, 2048);
        });
        printf("\n=== M=2 MTP VERIFY GPU BREAKDOWN ===\n");
        time_gpu("M=2 81x HC pre-mix", 196.0, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) {
                encode_hc_pre_mix(eng, enc, eng->layers[i].attn_hc, eng->buf_H, 2, true);
                encode_hc_pre_mix(eng, enc, eng->layers[i].mlp_hc, eng->buf_H, 2, true);
            }
            encode_hc_pre_mix(eng, enc, eng->w_final_hc, eng->buf_H, 2, false);
        });
        time_gpu("M=2 30x Lin in_qkvz + in_ab", 432.6, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t M = 2;
            for (int i = 0; i < 40; i++) if (!eng->layers[i].is_full_attn) {
                encode_q4_linear(eng, enc, eng->layers[i].lin_qkvz, eng->buf_mixed, 0, eng->buf_qkvz, 0, 2, 12288, 2048);
                [enc setComputePipelineState:eng->pso_lin_ab];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].lin_ab.offset atIndex:0];
                [enc setBuffer:eng->buf_mixed offset:0 atIndex:1];
                [enc setBuffer:eng->buf_ab offset:0 atIndex:2];
                [enc setBytes:&M length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu("M=2 40x MoE dedup ALL", 1050.0, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) encode_moe_m1_or_dedup(eng, enc, eng->layers[i], eng->buf_H, 2);
        });
        time_gpu("M=2 1x lm_head [248320x2048]", 286.1, ^(id<MTLComputeCommandEncoder> enc) {
            encode_q4_linear(eng, enc, eng->w_lm_head, eng->buf_mixed, 0, eng->buf_logits, 0, 2, kVocabSize, 2048);
        });
    }
}

void qwen4_profile_detailed(Qwen4Engine* eng) {
    @autoreleasepool {
        printf("\n=== DETAILED MTP / BATCH / PREFILL PROFILER ===\n");
        qwen4_reset(eng);
        int dummy[512];
        for (int i = 0; i < 512; i++) dummy[i] = 100 + (i * 13) % 50000;

        // 1. Compare M=1, 2, 3, 4 end-to-end forward_main_chunk (with & without save_mtp_snapshots)
        for (uint32_t M : {1u, 2u, 3u, 4u}) {
            qwen4_reset(eng);
            forward_main_chunk(eng, dummy, 16, 0, false, false);
            for (int w = 0; w < 5; w++) forward_main_chunk(eng, dummy + 16 + w * M, M, 16 + w * M, (M > 1), (M > 1));
            double t0 = now_sec(), gpu_s = 0.0;
            const int R = 20;
            for (int r = 0; r < R; r++) {
                forward_main_chunk(eng, dummy + 64 + r * M, M, 64 + r * M, (M > 1), (M > 1));
                gpu_s += eng->last_gpu_sec;
            }
            double dt = now_sec() - t0;
            printf("  forward_main_chunk(M=%u, snap=%d): wall=%6.3f ms | gpu=%6.3f ms | eff=%.1f tok/s (if all acc)\n",
                   M, (M > 1 ? 1 : 0), dt * 1e3 / R, gpu_s * 1e3 / R, (double)M * R / dt);
        }

        // 2. Time forward_mtp_step(M=1, M=2) and commit_deltanet_snapshot
        {
            for (uint32_t M : {1u, 2u}) {
                for (int w = 0; w < 5; w++) forward_mtp_step(eng, dummy, eng->buf_mtp_prev_H, 0, M, 100 + w, true);
                double t0 = now_sec();
                const int R = 20;
                for (int r = 0; r < R; r++) forward_mtp_step(eng, dummy, eng->buf_mtp_prev_H, 0, M, 120 + r, true);
                double dt = now_sec() - t0;
                printf("  forward_mtp_step(M=%u, logits=1): wall=%6.3f ms\n", M, dt * 1e3 / R);
            }
            for (int w = 0; w < 5; w++) commit_deltanet_snapshot(eng, 0);
            double t0 = now_sec();
            for (int r = 0; r < 20; r++) commit_deltanet_snapshot(eng, 0);
            printf("  commit_deltanet_snapshot (blit) : wall=%6.3f ms\n", (now_sec() - t0) * 1e3 / 20.0);
        }

        // 3. Time MoE sub-kernels separately for M=1 and M=2!
        auto time_gpu_once = [&](const char* name, int R, void (^fn)(id<MTLComputeCommandEncoder>)) {
            for (int w = 0; w < 2; w++) {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (int r = 0; r < (w == 0 ? 3 : R); r++) fn(enc);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (w == 1) printf("  %-36s: %6.3f ms\n", name, (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / R);
            }
        };
        // Set realistic varied top_ids for M=2
        int* tids = (int*)eng->buf_top_ids.contents;
        for (int t = 0; t < 2; t++) {
            for (int k = 0; k < 8; k++) tids[t * 9 + k] = (t * 17 + k * 29) % 256;
            tids[t * 9 + 8] = 256;
        }
        time_gpu_once("40x M=1 MoE rtr_sk4 + topk||sh256", 15, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t M1 = 1;
            for (int i = 0; i < 40; i++) {
                [enc setComputePipelineState:eng->pso_moe_router_sk4_m1];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_router.offset atIndex:0];
                [enc setBuffer:eng->buf_mixed offset:0 atIndex:1];
                [enc setBuffer:eng->buf_r_logits offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(enc);
                [enc setComputePipelineState:eng->pso_moe_router_topk];
                [enc setBuffer:eng->buf_r_logits offset:0 atIndex:0];
                [enc setBuffer:eng->buf_top_ids offset:0 atIndex:1];
                [enc setBuffer:eng->buf_top_w offset:0 atIndex:2];
                [enc setBytes:&M1 length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_shared_gu_m1];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_gate_up.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_gate_up.sb.offset atIndex:1];
                [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu_once("40x M=1 MoE rtr_sk4||sh256 + topk", 15, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t M1 = 1;
            for (int i = 0; i < 40; i++) {
                [enc setComputePipelineState:eng->pso_moe_router_sk4_m1];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_router.offset atIndex:0];
                [enc setBuffer:eng->buf_mixed offset:0 atIndex:1];
                [enc setBuffer:eng->buf_r_logits offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_shared_gu_m1];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_gate_up.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_gate_up.sb.offset atIndex:1];
                [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier(enc);
                [enc setComputePipelineState:eng->pso_moe_router_topk];
                [enc setBuffer:eng->buf_r_logits offset:0 atIndex:0];
                [enc setBuffer:eng->buf_top_ids offset:0 atIndex:1];
                [enc setBuffer:eng->buf_top_w offset:0 atIndex:2];
                [enc setBytes:&M1 length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu_once("40x M=1 MoE PURE gu NP1 (256x8)", 10, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) {
                [enc setComputePipelineState:eng->pso_moe_gu_m1];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_gate_up.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_gate_up.sb.offset atIndex:1];
                [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
                [enc setBuffer:eng->buf_top_ids offset:0 atIndex:3];
                [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(256, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu_once("40x M=1 MoE PURE gu NP2 (128x8)", 10, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) {
                [enc setComputePipelineState:eng->pso_moe_gu_np2_m1];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_gate_up.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_gate_up.sb.offset atIndex:1];
                [enc setBuffer:eng->buf_mixed offset:0 atIndex:2];
                [enc setBuffer:eng->buf_top_ids offset:0 atIndex:3];
                [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(128, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu_once("40x M=1 MoE dn (9e, 3SG 512x96)", 10, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) {
                [enc setComputePipelineState:eng->pso_moe_dn_m1];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_down.q.offset atIndex:0];
                [enc setBuffer:eng->buf_core offset:eng->layers[i].moe_down.sb.offset atIndex:1];
                [enc setBuffer:eng->buf_moe_mid offset:0 atIndex:2];
                [enc setBuffer:eng->buf_top_ids offset:0 atIndex:3];
                [enc setBuffer:eng->buf_top_w offset:0 atIndex:4];
                [enc setBuffer:eng->buf_H offset:0 atIndex:5];
                [enc setBuffer:eng->buf_inj_w offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
                barrier(enc);
            }
        });
        time_gpu_once("40x M=2 MoE dedup ALL (17 exp)", 5, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) encode_moe_m1_or_dedup(eng, enc, eng->layers[i], eng->buf_H, 2);
        });
        time_gpu_once("1x lm_head M=2 (batch_small)", 10, ^(id<MTLComputeCommandEncoder> enc) {
            encode_q4_linear(eng, enc, eng->w_lm_head, eng->buf_mixed, 0, eng->buf_logits, 0, 2, kVocabSize, 2048);
        });

        // 4. Prefill M=512 breakdown!
        uint32_t M = 512;
        time_gpu_once("Prefill512: 81x HC", 1, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) {
                encode_hc_pre_mix(eng, enc, eng->layers[i].attn_hc, eng->buf_H, M, true);
                encode_hc_pre_mix(eng, enc, eng->layers[i].mlp_hc, eng->buf_H, M, true);
            }
            encode_hc_pre_mix(eng, enc, eng->w_final_hc, eng->buf_H, M, false);
        });
        time_gpu_once("Prefill512: 30x Lin in_qkvz+ab", 1, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) if (!eng->layers[i].is_full_attn) {
                encode_q4_linear(eng, enc, eng->layers[i].lin_qkvz, eng->buf_mixed, 0, eng->buf_qkvz, 0, M, 12288, 2048);
                barrier(enc);
            }
        });
        time_gpu_once("Prefill512: 30x Lin conv+DN+norm", 1, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t sa = 0;
            for (int i = 0; i < 40; i++) if (!eng->layers[i].is_full_attn) {
                const LayerRefs& L = eng->layers[i];
                size_t S_off = (size_t)L.lin_idx * 32u * 128u * 128u * kDnStateBytes;
                size_t c_off = (size_t)L.lin_idx * 3u * 8192u * sizeof(float);
                [enc setComputePipelineState:eng->pso_dn_conv];
                [enc setBuffer:eng->buf_qkvz offset:0 atIndex:0]; [enc setBuffer:eng->buf_core offset:L.lin_conv.offset atIndex:1];
                [enc setBuffer:eng->buf_dn_conv offset:c_off atIndex:2]; [enc setBuffer:eng->buf_dn_conv offset:c_off atIndex:3];
                [enc setBuffer:eng->buf_qkv_act offset:0 atIndex:4]; [enc setBytes:&M length:4 atIndex:5]; [enc setBytes:&sa length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; barrier(enc);
                [enc setComputePipelineState:eng->pso_dn_step];
                [enc setBuffer:eng->buf_qkv_act offset:0 atIndex:0]; [enc setBuffer:eng->buf_ab offset:0 atIndex:1];
                [enc setBuffer:eng->buf_core offset:L.lin_neg_exp_A.offset atIndex:2]; [enc setBuffer:eng->buf_core offset:L.lin_dt_bias.offset atIndex:3];
                [enc setBuffer:eng->buf_dn_S offset:S_off atIndex:4]; [enc setBuffer:eng->buf_dn_S offset:S_off atIndex:5];
                [enc setBuffer:eng->buf_dn_raw_out offset:0 atIndex:6]; [enc setBytes:&M length:4 atIndex:7]; [enc setBytes:&sa length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(8, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; barrier(enc);
                [enc setComputePipelineState:eng->pso_dn_norm];
                [enc setBuffer:eng->buf_dn_raw_out offset:0 atIndex:0]; [enc setBuffer:eng->buf_qkvz offset:0 atIndex:1];
                [enc setBuffer:eng->buf_core offset:L.lin_norm.offset atIndex:2]; [enc setBuffer:eng->buf_core_out offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; barrier(enc);
            }
        });
        time_gpu_once("Prefill512: 30x Lin out_proj", 1, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) if (!eng->layers[i].is_full_attn)
                encode_out_proj_and_hc_inject(eng, enc, eng->layers[i].lin_out, eng->buf_core_out, eng->buf_H, M, 4096);
        });
        time_gpu_once("Prefill512: 10x Full Attn", 1, ^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 40; i++) if (eng->layers[i].is_full_attn) {
                const LayerRefs& L = eng->layers[i];
                int fl = L.full_idx;
                encode_full_attn_block(eng, enc, L, eng->buf_H, eng->buf_kv_k[fl], 0, eng->buf_kv_v[fl], 0,
                                       eng->buf_idx_k_raw[fl], 0, eng->buf_idx_k_comp[fl], 0, 0, M);
            }
        });
        {
            double t0 = now_sec();
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (int i = 0; i < 40; i++) run_moe_prefill_grouped(eng, cb, enc, eng->layers[i], eng->buf_H, M);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            printf("  %-36s: %6.3f ms\n", "Prefill512: 40x MoE grouped (wall)", (now_sec() - t0) * 1e3);
        }
    }
}

// ============================================================================
// LOM Multi-Model Backend Adapter (engine/qwen4 -> LomBackendOps)
// ============================================================================

static int qwen4_be_probe_model_dir(const char* model_dir) {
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
            return ([arch caseInsensitiveCompare:@"qwen4"] == NSOrderedSame) ? 1 : 0;
        }
        // Legacy Qwen4 manifests (without "arch" key) identify via hc_up_interleaved + core_file
        if (![json[@"hc_up_interleaved"] boolValue]) return 0;
        NSString* coreFile = json[@"core_file"];
        if (![coreFile isKindOfClass:[NSString class]] || coreFile.length == 0) return 0;
        NSString* corePath = [dir stringByAppendingPathComponent:coreFile];
        return [[NSFileManager defaultManager] fileExistsAtPath:corePath] ? 1 : 0;
    }
}

static int qwen4_be_probe_vision_available(const char* model_dir) {
    if (!model_dir || !model_dir[0]) return 0;
    std::string dir(model_dir);
    std::vector<std::string> cands;
    cands.push_back(dir + "/qwen4_vision.bin");
    size_t slash = dir.find_last_of('/');
    if (slash != std::string::npos) {
        std::string parent = dir.substr(0, slash);
        cands.push_back(parent + "/Qwen4-35B-A3B-metal/qwen4_vision.bin");
        cands.push_back(parent + "/qwen4_vision.bin");
    }
    for (const auto& p : cands) {
        if (access(p.c_str(), R_OK) == 0) return 1;
    }
    return 0;
}

static void qwen4_be_get_default_info(LomModelInfo* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    snprintf(out->arch, sizeof(out->arch), "qwen4");
    snprintf(out->display_name, sizeof(out->display_name), "Qwen4-35B-A3B");
    snprintf(out->quant_desc, sizeof(out->quant_desc), "Q4_g64 Metal");
    snprintf(out->default_shader, sizeof(out->default_shader), "qwen4_kernels.metal");
    out->capabilities = LOM_CAP_VISION | LOM_CAP_REASONING_EFFORT | LOM_CAP_MTP |
                        LOM_CAP_STATE_SNAPSHOT | LOM_CAP_BENCHMARK;
    out->hidden_size             = (int32_t)kHidden;
    out->vocab_size              = (int32_t)kVocabSize;
    out->max_context_default     = (int32_t)kQwen4MaxContext;
    out->max_context_limit       = (int32_t)kQwen4MaxContext;
    out->vision_patch_size       = 16;
    out->active_bytes_per_tok_gb = 2.031;
}

static void qwen4_be_get_info(const void* impl, LomModelInfo* out) {
    qwen4_be_get_default_info(out);
    if (impl && out) {
        const auto* eng = (const Qwen4Engine*)impl;
        if (eng->max_seq > 0) out->max_context_default = (int32_t)eng->max_seq;
    }
}

static void* qwen4_be_create(
    const char* model_dir,
    const char* shader_path,
    int max_seq_len,
    const char* cache_dir,
    int warm_weights,
    LomProgressCallback progress_cb,
    void* progress_ctx
) {
    return (void*)qwen4_create_ex(
        model_dir, shader_path, max_seq_len, cache_dir, warm_weights,
        (Qwen4ProgressCallback)progress_cb, progress_ctx
    );
}

static void qwen4_be_destroy(void* impl) { qwen4_destroy((Qwen4Engine*)impl); }
static void qwen4_be_reset(void* impl)   { qwen4_reset((Qwen4Engine*)impl); }

static const float* qwen4_be_prefill(void* impl, const int* tokens, int n_tokens) {
    return qwen4_prefill((Qwen4Engine*)impl, tokens, n_tokens);
}

static const float* qwen4_be_decode_one(void* impl, int token_id) {
    return qwen4_decode_one((Qwen4Engine*)impl, token_id);
}

static int qwen4_be_generate_stream_mm(
    void* impl,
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
    std::vector<Qwen4VisionSpan> qspans;
    if (vision_spans && n_vision_spans > 0) {
        qspans.resize((size_t)n_vision_spans);
        for (int i = 0; i < n_vision_spans; i++) {
            qspans[(size_t)i].token_offset = vision_spans[i].token_offset;
            qspans[(size_t)i].grid_h       = vision_spans[i].grid_h;
            qspans[(size_t)i].grid_w       = vision_spans[i].grid_w;
            qspans[(size_t)i].embeds_f32   = vision_spans[i].embeds_f32;
        }
    }
    Qwen4StreamStats qst{};
    int n = qwen4_generate_stream_mm(
        (Qwen4Engine*)impl,
        prompt_tokens, n_prompt,
        qspans.empty() ? nullptr : qspans.data(), (int)qspans.size(),
        max_new_tokens, temperature, top_p, top_k, seed, mtp_k,
        stop_ids, n_stop_ids, cancel_flag,
        (Qwen4TokenCallback)token_cb, token_ctx,
        stats ? &qst : nullptr
    );
    if (stats) {
        stats->prefill_sec       = qst.prefill_sec;
        stats->decode_sec        = qst.decode_sec;
        stats->decode_gpu_sec    = qst.decode_gpu_sec;
        stats->ttft_sec          = qst.ttft_sec;
        stats->prefill_tokens    = qst.prefill_tokens;
        stats->decode_tokens     = qst.decode_tokens;
        stats->mtp_rounds        = qst.mtp_rounds;
        stats->mtp_drafted       = qst.mtp_drafted;
        stats->mtp_accepted      = qst.mtp_accepted;
        stats->cpu_fallbacks     = qst.cpu_fallbacks;
        stats->stopped_by_cancel = qst.stopped_by_cancel;
    }
    return n;
}

static int qwen4_be_save_state(void* impl, int slot)       { return qwen4_save_state((Qwen4Engine*)impl, slot); }
static int qwen4_be_restore_state(void* impl, int slot)    { return qwen4_restore_state((Qwen4Engine*)impl, slot); }
static int qwen4_be_clear_state_slot(void* impl, int slot) { return qwen4_clear_state_slot((Qwen4Engine*)impl, slot); }
static void qwen4_be_request_cancel(void* impl)            { qwen4_request_cancel((Qwen4Engine*)impl); }
static void qwen4_be_clear_cancel(void* impl)              { qwen4_clear_cancel((Qwen4Engine*)impl); }
static int qwen4_be_load_vision(void* impl, const char* p) { return qwen4_load_vision((Qwen4Engine*)impl, p); }
static int qwen4_be_has_vision(const void* impl)           { return qwen4_has_vision((const Qwen4Engine*)impl); }

static int qwen4_be_encode_image(
    void* impl,
    const LomImageInput* img,
    int* out_grid_h,
    int* out_grid_w,
    float* out_embeds_f32,
    int max_tokens_cap
) {
    if (!img) return -1;
    Qwen4ImageInput qin{};
    qin.rgb_data   = img->rgb_data;
    qin.width      = img->width;
    qin.height     = img->height;
    qin.max_pixels = img->max_pixels;
    return qwen4_encode_image((Qwen4Engine*)impl, &qin, out_grid_h, out_grid_w, out_embeds_f32, max_tokens_cap);
}

static int qwen4_be_get_seq_pos(const void* impl) {
    return qwen4_get_seq_pos((Qwen4Engine*)impl);
}
static int qwen4_be_get_max_seq(const void* impl) {
    return qwen4_get_max_seq((Qwen4Engine*)impl);
}
static uint64_t qwen4_be_get_gpu_allocated_bytes(const void* impl) {
    return qwen4_get_gpu_allocated_bytes((Qwen4Engine*)impl);
}
static uint64_t qwen4_be_get_gpu_recommended_max_bytes(const void* impl) {
    return qwen4_get_gpu_recommended_max_bytes((Qwen4Engine*)impl);
}
static void qwen4_be_get_device_name(const void* impl, char* out_buf, int buf_size) {
    qwen4_get_device_name((Qwen4Engine*)impl, out_buf, buf_size);
}

static void qwen4_be_run_quick_bench(void* impl, int n_warmup, int n_iters, LomBenchResult* out_res) {
    if (!out_res) return;
    Qwen4BenchResult qr{};
    qwen4_run_quick_bench((Qwen4Engine*)impl, n_warmup, n_iters, &qr);
    out_res->wall_ms_per_tok    = qr.wall_ms_per_tok;
    out_res->gpu_ms_per_tok     = qr.gpu_ms_per_tok;
    out_res->wall_tps           = qr.wall_tps;
    out_res->gpu_tps            = qr.gpu_tps;
    out_res->eff_bw_gbs         = qr.eff_bw_gbs;
    out_res->pct_of_ceiling     = qr.pct_of_ceiling;
    out_res->pipelined_wall_tps = qr.pipelined_wall_tps;
    out_res->pipelined_gpu_tps  = qr.pipelined_gpu_tps;
    out_res->pipelined_bw_gbs   = qr.pipelined_bw_gbs;
}

const LomBackendOps* lom_qwen4_backend(void) {
    static const LomBackendOps kOps = {
        /* arch */                         "qwen4",
        /* default_shader */               "qwen4_kernels.metal",
        /* probe_model_dir */              qwen4_be_probe_model_dir,
        /* probe_vision_available */       qwen4_be_probe_vision_available,
        /* get_default_info */             qwen4_be_get_default_info,
        /* vision_calc_grid */             qwen4_vision_calc_grid,
        /* create */                       qwen4_be_create,
        /* destroy */                      qwen4_be_destroy,
        /* reset */                        qwen4_be_reset,
        /* get_info */                     qwen4_be_get_info,
        /* prefill */                      qwen4_be_prefill,
        /* decode_one */                   qwen4_be_decode_one,
        /* generate_stream_mm */           qwen4_be_generate_stream_mm,
        /* save_state */                   qwen4_be_save_state,
        /* restore_state */                qwen4_be_restore_state,
        /* clear_state_slot */             qwen4_be_clear_state_slot,
        /* request_cancel */               qwen4_be_request_cancel,
        /* clear_cancel */                 qwen4_be_clear_cancel,
        /* load_vision */                  qwen4_be_load_vision,
        /* has_vision */                   qwen4_be_has_vision,
        /* encode_image */                 qwen4_be_encode_image,
        /* get_seq_pos */                  qwen4_be_get_seq_pos,
        /* get_max_seq */                  qwen4_be_get_max_seq,
        /* get_gpu_allocated_bytes */      qwen4_be_get_gpu_allocated_bytes,
        /* get_gpu_recommended_max_bytes */qwen4_be_get_gpu_recommended_max_bytes,
        /* get_device_name */              qwen4_be_get_device_name,
        /* run_quick_bench */              qwen4_be_run_quick_bench,
    };
    return &kOps;
}

} // extern "C"

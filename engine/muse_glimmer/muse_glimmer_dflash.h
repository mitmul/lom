#pragma once
// ============================================================================
// DFlash-2 block-diffusion drafter for the muse_glimmer backend (GPU encoders + state).
// Private to muse_glimmer_engine.mm. The spec-decode loop itself lives in the engine.
//
// The drafter shares the embedding table and lm_head with the target. Its context is a KV ring built from the
// residual stream after target layers 1, 13, 25, 37 and 49; the noise block [anchor, MASK...] attends to that ring
// and to itself, bidirectionally. Block K/V never enters the ring.
// ============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace mgdf {

static constexpr uint32_t kDfLayers    = 5;
static constexpr uint32_t kDfTaps      = 5;
static constexpr uint32_t kDfMaxBlock  = 16;
static constexpr uint32_t kDfMaxVerify = 16;   // rows of one verification pass
static constexpr uint32_t kDfRing      = 4096; // 2048 window + rollback headroom
static constexpr uint32_t kDfWindow    = 2048;
static constexpr uint32_t kDfTopTarget = 64;
static constexpr uint32_t kDfTopDraft  = 16;
static constexpr uint32_t kDfH         = 6656;
static constexpr uint32_t kDfInterm    = 19968;
static constexpr uint32_t kDfVocab     = 202048;
static constexpr uint32_t kDfTiles     = 6314;

struct Ref { size_t off = 0, nbytes = 0; };
struct Mat { id<MTLBuffer> buf = nil; size_t q = 0, s = 0; bool is_q4 = false; };

struct DfLayer {
    Ref input_norm, post_norm, q_norm, k_norm, attn_base, mlp_base;
    Mat attn_proj, mlp_proj, qkv, o_proj, gu, down;
};

// Mirrors of the Metal structs
struct DfRound        { uint32_t pos; int32_t anchor; uint32_t n_acc; uint32_t fallback; };
struct DfAcceptParams { uint32_t M, base_pos; float temperature, top_p; uint32_t top_k, pad[3]; };
struct DfWalkParams   { uint32_t steps; float temperature; uint32_t pad[2]; };

struct FewRow {
    id<MTLComputePipelineState> xsum = nil;
    id<MTLComputePipelineState> q4_4x1_k1 = nil, q4_4x1_k4 = nil, q4_4x1_k8 = nil, q4_4x2_k1 = nil, q4_2x2_k4 = nil, q4_2x2_k8 = nil;
    id<MTLComputePipelineState> q8_4x1_k1 = nil, q8_2x1_k4 = nil, q8_2x1_k8 = nil, q8_4x2_k1 = nil, q8_2x2_k8 = nil;
    id<MTLBuffer> buf_xs = nil;       // [16, 520] float2
    id<MTLBuffer> buf_tile_max = nil; // [16, 6314] float
};

struct Drafter {
    void*         map = nullptr;
    size_t        map_size = 0;
    int           fd = -1;
    id<MTLBuffer> buf_w = nil;
    std::string   dir, quant;
    int32_t       mask_token = 201818;
    uint32_t      tap_layers[kDfTaps] = {1, 13, 25, 37, 49};

    Ref     hidden_norm, norm, pred_cb, succ_cb;
    Mat     fc, hproj, ctx_kv;
    DfLayer layers[kDfLayers];

    id<MTLComputePipelineState> pso_tap = nil, pso_norm = nil, pso_embed = nil, pso_conv_pre = nil, pso_conv_post = nil,
                                pso_ctx_store = nil, pso_qkv_prep = nil, pso_attn = nil, pso_walk = nil;

    id<MTLBuffer> buf_ctx_k = nil, buf_ctx_v = nil; // [5, 8, 4096, 128] FP16
    id<MTLBuffer> buf_taps = nil;                   // [512, 5, 6656] FP16
    id<MTLBuffer> buf_ctx_h = nil;                  // [512, 6656] FP16
    id<MTLBuffer> buf_ctx_f = nil;                  // [512, 10240] FP32 (also holds fc output)
    id<MTLBuffer> buf_X = nil, buf_h = nil, buf_y = nil, buf_out = nil, buf_coeff = nil; // [16, ...]
    id<MTLBuffer> buf_qkv = nil, buf_Q = nil, buf_kb = nil, buf_vb = nil, buf_attn = nil, buf_act = nil;
    id<MTLBuffer> buf_logits = nil;                 // [15, vocab]
    id<MTLBuffer> buf_hp = nil, buf_cand_id = nil, buf_cand_val = nil, buf_cand_n = nil;
    id<MTLBuffer> buf_draft = nil, buf_conf = nil, buf_qp = nil, buf_draft_rnd = nil;
    id<MTLBuffer> buf_round = nil;                  // DfRound

    // Ring positions [ctx_lo, ctx_hi) hold valid context K/V.
    uint32_t ctx_lo = 0, ctx_hi = 0;

    const DfRound* round() const { return (const DfRound*)buf_round.contents; }
};

static inline void mem_barrier(id<MTLComputeCommandEncoder> enc) { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }

// Y[M, N] = X[M, K] @ W^T for M <= 16. epilogue: 0 plain, 1 SwiGLU (Y_h), 2 softcap + tile max, 3 plain + tile max.
static void encode_fewrow(const FewRow& F, id<MTLComputeCommandEncoder> enc, const Mat& W,
                          id<MTLBuffer> X, size_t offX, id<MTLBuffer> Y, size_t offY, id<MTLBuffer> Yh,
                          uint32_t M, uint32_t N, uint32_t K, uint32_t epilogue) {
    uint32_t q4 = W.is_q4 ? 1u : 0u;
    [enc setComputePipelineState:F.xsum];
    [enc setBuffer:X offset:offX atIndex:0];
    [enc setBuffer:F.buf_xs offset:0 atIndex:1];
    [enc setBytes:&K length:4 atIndex:2];
    [enc setBytes:&q4 length:4 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(K / 64u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    mem_barrier(enc);

    const bool wide = M > 8u, head = epilogue >= 2u;
    id<MTLComputePipelineState> pso;
    uint32_t nt, sk;
    if (head)      { nt = 4; sk = 1; pso = q4 ? (wide ? F.q4_4x2_k1 : F.q4_4x1_k1) : (wide ? F.q8_4x2_k1 : F.q8_4x1_k1); }
    else if (wide) { nt = 2; sk = (q4 && N > 16384u) ? 4u : 8u; pso = q4 ? (sk == 4u ? F.q4_2x2_k4 : F.q4_2x2_k8) : F.q8_2x2_k8; }
    else if (q4)   { nt = 4; sk = (N > 16384u || K < 6000u) ? 4u : 8u; pso = (sk == 4u) ? F.q4_4x1_k4 : F.q4_4x1_k8; }
    else           { nt = 2; sk = (K > 16384u) ? 4u : 8u; pso = (sk == 4u) ? F.q8_2x1_k4 : F.q8_2x1_k8; }
    const uint32_t nsg = std::max(4u, sk), rows_tg = 8u * nt * nsg / sk, mt = wide ? 16u : 8u;
    [enc setComputePipelineState:pso];
    [enc setBuffer:W.buf offset:W.q atIndex:0];
    [enc setBuffer:W.buf offset:W.s atIndex:1];
    [enc setBuffer:X offset:offX atIndex:2];
    [enc setBuffer:Y offset:offY atIndex:3];
    [enc setBuffer:Yh offset:0 atIndex:4];
    [enc setBytes:&M length:4 atIndex:5];
    [enc setBytes:&N length:4 atIndex:6];
    [enc setBytes:&K length:4 atIndex:7];
    [enc setBytes:&epilogue length:4 atIndex:8];
    [enc setBuffer:F.buf_xs offset:0 atIndex:9];
    [enc setBuffer:F.buf_tile_max offset:0 atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake((N + rows_tg - 1u) / rows_tg, (M + mt - 1u) / mt, 1)
        threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1, 1)];
}

static void encode_tap(const Drafter& D, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> X, uint32_t M, uint32_t tap) {
    [enc setComputePipelineState:D.pso_tap];
    [enc setBuffer:X offset:0 atIndex:0];
    [enc setBuffer:D.buf_taps offset:0 atIndex:1];
    [enc setBytes:&tap length:4 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(kDfH / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_norm(const Drafter& D, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> X, const Ref& w, id<MTLBuffer> H, uint32_t M) {
    [enc setComputePipelineState:D.pso_norm];
    [enc setBuffer:X offset:0 atIndex:0];
    [enc setBuffer:D.buf_w offset:w.off atIndex:1];
    [enc setBuffer:H offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(832, 1, 1)];
}

// Context projection of M tapped rows at positions pos0..pos0+M-1 into the ring. gemm(W, X, Y, M, N, K) must handle M up to 512.
template <typename Gemm>
static void encode_context(const Drafter& D, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> turns, uint32_t M, uint32_t pos0, Gemm gemm) {
    gemm(D.fc, D.buf_taps, D.buf_ctx_f, M, kDfH, kDfTaps * kDfH);
    mem_barrier(enc);
    encode_norm(D, enc, D.buf_ctx_f, D.hidden_norm, D.buf_ctx_h, M);
    mem_barrier(enc);
    gemm(D.ctx_kv, D.buf_ctx_h, D.buf_ctx_f, M, kDfLayers * 2048u, kDfH);
    mem_barrier(enc);
    // k_norm of the 5 layers is gathered into one [5, 128] table at load time (end of buf_draft_rnd's sibling)
    [enc setComputePipelineState:D.pso_ctx_store];
    [enc setBuffer:D.buf_ctx_f offset:0 atIndex:0];
    [enc setBuffer:D.buf_round offset:256 atIndex:1];
    [enc setBuffer:turns offset:0 atIndex:2];
    [enc setBuffer:D.buf_ctx_k offset:0 atIndex:3];
    [enc setBuffer:D.buf_ctx_v offset:0 atIndex:4];
    [enc setBytes:&pos0 length:4 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(kDfLayers * 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_conv(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, id<MTLBuffer> x, id<MTLBuffer> coeff,
                        id<MTLBuffer> w, size_t base_off, id<MTLBuffer> y, uint32_t B) {
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:coeff offset:0 atIndex:1];
    [enc setBuffer:w offset:base_off atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(kDfH / 4u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Draft B - 1 tokens after round()->anchor at round()->pos (both may be produced earlier in the same command buffer).
static void encode_draft(const Drafter& D, const FewRow& F, id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso_topk,
                         id<MTLBuffer> embed_buf, size_t embed_off, const Mat& lm_head, id<MTLBuffer> turns,
                         uint32_t B, float temperature) {
    const uint32_t ctx_lo = D.ctx_lo;
    [enc setComputePipelineState:D.pso_embed];
    [enc setBuffer:embed_buf offset:embed_off atIndex:0];
    [enc setBuffer:D.buf_round offset:0 atIndex:1];
    [enc setBuffer:D.buf_X offset:0 atIndex:2];
    [enc setBytes:&D.mask_token length:4 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(kDfH / 4u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    mem_barrier(enc);

    for (uint32_t l = 0; l < kDfLayers; l++) {
        const DfLayer& L = D.layers[l];
        const size_t ring_off = (size_t)l * 8u * kDfRing * 128u * 2u;

        // Attention sublayer
        encode_norm(D, enc, D.buf_X, L.input_norm, D.buf_h, B);
        mem_barrier(enc);
        encode_fewrow(F, enc, L.attn_proj, D.buf_h, 0, D.buf_coeff, 0, D.buf_act, B, 1664u, kDfH, 0u);
        mem_barrier(enc);
        encode_conv(enc, D.pso_conv_pre, D.buf_h, D.buf_coeff, D.buf_w, L.attn_base.off, D.buf_y, B);
        mem_barrier(enc);
        encode_fewrow(F, enc, L.qkv, D.buf_y, 0, D.buf_qkv, 0, D.buf_act, B, 6144u, kDfH, 0u);
        mem_barrier(enc);
        [enc setComputePipelineState:D.pso_qkv_prep];
        [enc setBuffer:D.buf_qkv offset:0 atIndex:0];
        [enc setBuffer:D.buf_w offset:L.q_norm.off atIndex:1];
        [enc setBuffer:D.buf_w offset:L.k_norm.off atIndex:2];
        [enc setBuffer:turns offset:0 atIndex:3];
        [enc setBuffer:D.buf_Q offset:0 atIndex:4];
        [enc setBuffer:D.buf_kb offset:0 atIndex:5];
        [enc setBuffer:D.buf_vb offset:0 atIndex:6];
        [enc setBuffer:D.buf_round offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(40, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        mem_barrier(enc);
        [enc setComputePipelineState:D.pso_attn];
        [enc setBuffer:D.buf_Q offset:0 atIndex:0];
        [enc setBuffer:D.buf_ctx_k offset:ring_off atIndex:1];
        [enc setBuffer:D.buf_ctx_v offset:ring_off atIndex:2];
        [enc setBuffer:D.buf_kb offset:0 atIndex:3];
        [enc setBuffer:D.buf_vb offset:0 atIndex:4];
        [enc setBuffer:D.buf_attn offset:0 atIndex:5];
        [enc setBuffer:D.buf_round offset:0 atIndex:6];
        [enc setBytes:&B length:4 atIndex:7];
        [enc setBytes:&ctx_lo length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(B, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        mem_barrier(enc);
        encode_fewrow(F, enc, L.o_proj, D.buf_attn, 0, D.buf_out, 0, D.buf_act, B, kDfH, 4096u, 0u);
        mem_barrier(enc);
        encode_conv(enc, D.pso_conv_post, D.buf_out, D.buf_coeff, D.buf_w, L.attn_base.off, D.buf_X, B);
        mem_barrier(enc);

        // MLP sublayer
        encode_norm(D, enc, D.buf_X, L.post_norm, D.buf_h, B);
        mem_barrier(enc);
        encode_fewrow(F, enc, L.mlp_proj, D.buf_h, 0, D.buf_coeff, 0, D.buf_act, B, 1664u, kDfH, 0u);
        mem_barrier(enc);
        encode_conv(enc, D.pso_conv_pre, D.buf_h, D.buf_coeff, D.buf_w, L.mlp_base.off, D.buf_y, B);
        mem_barrier(enc);
        encode_fewrow(F, enc, L.gu, D.buf_y, 0, D.buf_out, 0, D.buf_act, B, 2u * kDfInterm, kDfH, 1u);
        mem_barrier(enc);
        encode_fewrow(F, enc, L.down, D.buf_act, 0, D.buf_out, 0, D.buf_act, B, kDfH, kDfInterm, 0u);
        mem_barrier(enc);
        encode_conv(enc, D.pso_conv_post, D.buf_out, D.buf_coeff, D.buf_w, L.mlp_base.off, D.buf_X, B);
        mem_barrier(enc);
    }

    encode_norm(D, enc, D.buf_X, D.norm, D.buf_h, B);
    mem_barrier(enc);
    encode_fewrow(F, enc, D.hproj, D.buf_h, 0, D.buf_hp, 0, D.buf_act, B, 256u, kDfH, 0u);
    mem_barrier(enc);
    // Raw lm_head logits: the drafter was trained without the target's output multiplier and softcap.
    const uint32_t steps = B - 1u;
    encode_fewrow(F, enc, lm_head, D.buf_h, (size_t)kDfH * 2u, D.buf_logits, 0, D.buf_act, steps, kDfVocab, kDfH, 3u);
    mem_barrier(enc);
    uint32_t k = kDfTopDraft, stride = kDfTopDraft;
    [enc setComputePipelineState:pso_topk];
    [enc setBuffer:D.buf_logits offset:0 atIndex:0];
    [enc setBuffer:F.buf_tile_max offset:0 atIndex:1];
    [enc setBuffer:D.buf_cand_id offset:0 atIndex:2];
    [enc setBuffer:D.buf_cand_val offset:0 atIndex:3];
    [enc setBuffer:D.buf_cand_n offset:0 atIndex:4];
    [enc setBytes:&k length:4 atIndex:5];
    [enc setBytes:&stride length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(steps, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    mem_barrier(enc);
    DfWalkParams wp{steps, temperature, {0, 0}};
    [enc setComputePipelineState:D.pso_walk];
    [enc setBuffer:D.buf_cand_id offset:0 atIndex:0];
    [enc setBuffer:D.buf_cand_val offset:0 atIndex:1];
    [enc setBuffer:D.buf_hp offset:0 atIndex:2];
    [enc setBuffer:D.buf_w offset:D.pred_cb.off atIndex:3];
    [enc setBuffer:D.buf_w offset:D.succ_cb.off atIndex:4];
    [enc setBuffer:D.buf_round offset:0 atIndex:5];
    [enc setBuffer:D.buf_draft_rnd offset:0 atIndex:6];
    [enc setBuffer:D.buf_draft offset:0 atIndex:7];
    [enc setBuffer:D.buf_conf offset:0 atIndex:8];
    [enc setBuffer:D.buf_qp offset:0 atIndex:9];
    [enc setBytes:&wp length:sizeof(wp) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

static void destroy(Drafter* D) {
    if (!D) return;
    D->buf_w = nil;
    if (D->map) munmap(D->map, D->map_size);
    if (D->fd >= 0) close(D->fd);
    delete D;
}

// LOM_DFLASH_DIR overrides the search ("0" or "off" disables the drafter).
static std::string resolve_dir(const std::string& model_dir) {
    auto ok = [](const std::string& d) { return access((d + "/dflash_manifest.json").c_str(), R_OK) == 0; };
    if (const char* e = getenv("LOM_DFLASH_DIR")) {
        std::string s(e);
        if (s == "0" || s == "off") return {};
        if (!s.empty()) return ok(s) ? s : std::string();
    }
    if (ok(model_dir)) return model_dir;
    std::string d = model_dir;
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    size_t slash = d.find_last_of('/');
    std::string sib = (slash == std::string::npos ? std::string(".") : d.substr(0, slash)) + "/Muse-Glimmer-1.5-30B-assistant-metal";
    return ok(sib) ? sib : std::string();
}

template <typename MakePso>
static Drafter* load(id<MTLDevice> dev, const std::string& dir, uint32_t max_prefill, bool warm, MakePso make_pso) {
    NSString* ns = [NSString stringWithUTF8String:dir.c_str()];
    NSData* md = [NSData dataWithContentsOfFile:[ns stringByAppendingPathComponent:@"dflash_manifest.json"]];
    NSDictionary* man = md ? [NSJSONSerialization JSONObjectWithData:md options:0 error:nil] : nil;
    if (![man isKindOfClass:[NSDictionary class]] || ![man[@"arch"] isEqual:@"muse_glimmer_dflash2"]) return nullptr;
    NSDictionary* tensors = man[@"tensors"];
    auto* D = new Drafter();
    D->dir   = dir;
    D->quant = [[man[@"quant"] description] UTF8String];
    if (NSNumber* m = man[@"mask_token_id"]) D->mask_token = m.intValue;
    NSArray* tl = man[@"target_layer_ids"];
    if (![tl isKindOfClass:[NSArray class]] || tl.count != kDfTaps) { destroy(D); return nullptr; }
    for (uint32_t i = 0; i < kDfTaps; i++) D->tap_layers[i] = [tl[i] unsignedIntValue];

    NSString* bp = [ns stringByAppendingPathComponent:(man[@"bin_file"] ?: @"muse_glimmer_dflash.bin")];
    D->fd = open(bp.UTF8String, O_RDONLY);
    struct stat st;
    if (D->fd < 0 || fstat(D->fd, &st) != 0 || st.st_size == 0) { destroy(D); return nullptr; }
    D->map_size = (size_t)st.st_size;
    D->map = mmap(nullptr, D->map_size, PROT_READ, MAP_PRIVATE, D->fd, 0);
    if (D->map == MAP_FAILED) { D->map = nullptr; destroy(D); return nullptr; }
    if (warm) madvise(D->map, D->map_size, MADV_WILLNEED);
    D->buf_w = [dev newBufferWithBytesNoCopy:D->map length:D->map_size options:MTLResourceStorageModeShared deallocator:nil];

    bool ok = D->buf_w != nil;
    auto ref = [&](const std::string& k, Ref& r) {
        NSDictionary* e = tensors[[NSString stringWithUTF8String:k.c_str()]];
        if (![e isKindOfClass:[NSDictionary class]]) { fprintf(stderr, "[MuseGlimmer] drafter tensor missing: %s\n", k.c_str()); ok = false; return; }
        r.off = (size_t)[e[@"offset"] unsignedLongLongValue];
        r.nbytes = (size_t)[e[@"nbytes"] unsignedLongLongValue];
        if (r.off + r.nbytes > D->map_size) ok = false;
    };
    auto mat = [&](const std::string& k, Mat& m) {
        Ref q, s;
        ref(k + ".q", q);
        NSDictionary* e = tensors[[NSString stringWithUTF8String:(k + ".q").c_str()]];
        m.is_q4 = [e isKindOfClass:[NSDictionary class]] && [[e[@"dtype"] description] isEqualToString:@"q4_u4"];
        ref(k + (m.is_q4 ? ".sb" : ".s"), s);
        m.buf = D->buf_w; m.q = q.off; m.s = s.off;
    };
    mat("fc", D->fc); mat("hproj", D->hproj); mat("ctx_kv", D->ctx_kv);
    ref("hidden_norm", D->hidden_norm); ref("norm", D->norm); ref("pred_cb", D->pred_cb); ref("succ_cb", D->succ_cb);
    for (uint32_t l = 0; l < kDfLayers; l++) {
        std::string p = "D" + std::to_string(l) + ".";
        DfLayer& L = D->layers[l];
        ref(p + "input_norm", L.input_norm); ref(p + "post_norm", L.post_norm);
        ref(p + "q_norm", L.q_norm); ref(p + "k_norm", L.k_norm);
        ref(p + "attention_conv.base", L.attn_base); ref(p + "mlp_conv.base", L.mlp_base);
        mat(p + "attention_conv.proj", L.attn_proj); mat(p + "mlp_conv.proj", L.mlp_proj);
        mat(p + "qkv", L.qkv); mat(p + "o_proj", L.o_proj); mat(p + "gu", L.gu); mat(p + "down", L.down);
    }
    if (!ok) { destroy(D); return nullptr; }

    D->pso_tap = make_pso(@"mg_df_tap");               D->pso_norm = make_pso(@"mg_df_norm");
    D->pso_embed = make_pso(@"mg_df_embed");           D->pso_conv_pre = make_pso(@"mg_df_conv_pre");
    D->pso_conv_post = make_pso(@"mg_df_conv_post");   D->pso_ctx_store = make_pso(@"mg_df_ctx_store");
    D->pso_qkv_prep = make_pso(@"mg_df_qkv_prep");     D->pso_attn = make_pso(@"mg_df_attn");
    D->pso_walk = make_pso(@"mg_df_walk");
    if (!D->pso_tap || !D->pso_norm || !D->pso_embed || !D->pso_conv_pre || !D->pso_conv_post || !D->pso_ctx_store ||
        !D->pso_qkv_prep || !D->pso_attn || !D->pso_walk) { destroy(D); return nullptr; }

    auto mk = [&](size_t n) { return [dev newBufferWithLength:std::max<size_t>(n, 256u) options:MTLResourceStorageModeShared]; };
    const size_t B = kDfMaxBlock;
    D->buf_ctx_k = mk((size_t)kDfLayers * 8u * kDfRing * 128u * 2u);
    D->buf_ctx_v = mk((size_t)kDfLayers * 8u * kDfRing * 128u * 2u);
    D->buf_taps  = mk((size_t)max_prefill * kDfTaps * kDfH * 2u);
    D->buf_ctx_h = mk((size_t)max_prefill * kDfH * 2u);
    D->buf_ctx_f = mk((size_t)max_prefill * kDfLayers * 2048u * 4u);
    D->buf_X = mk(B * kDfH * 4u); D->buf_h = mk(B * kDfH * 2u); D->buf_y = mk(B * kDfH * 2u); D->buf_out = mk(B * kDfH * 4u);
    D->buf_coeff = mk(B * 1664u * 4u); D->buf_qkv = mk(B * 6144u * 4u); D->buf_Q = mk(B * 4096u * 4u);
    D->buf_kb = mk(8u * 16u * 128u * 2u); D->buf_vb = mk(8u * 16u * 128u * 2u);
    D->buf_attn = mk(B * 4096u * 2u); D->buf_act = mk(B * kDfInterm * 2u);
    D->buf_logits = mk((B - 1u) * kDfVocab * 4u); D->buf_hp = mk(B * 256u * 4u);
    D->buf_cand_id = mk(B * 16u * 4u); D->buf_cand_val = mk(B * 16u * 4u); D->buf_cand_n = mk(B * 4u);
    D->buf_draft = mk(B * 4u); D->buf_conf = mk(B * 4u); D->buf_qp = mk(B * 16u * 4u); D->buf_draft_rnd = mk(B * 4u);
    D->buf_round = mk(256u + kDfLayers * 128u * 4u);
    if (!D->buf_ctx_k || !D->buf_ctx_v || !D->buf_taps || !D->buf_ctx_f || !D->buf_logits || !D->buf_round) { destroy(D); return nullptr; }
    memset(D->buf_round.contents, 0, D->buf_round.length);
    for (uint32_t l = 0; l < kDfLayers; l++) {
        memcpy((uint8_t*)D->buf_round.contents + 256u + (size_t)l * 512u, (const uint8_t*)D->map + D->layers[l].k_norm.off, 512u);
    }
    return D;
}

static std::vector<id<MTLBuffer>> all_buffers(const Drafter& D) {
    return {D.buf_w, D.buf_ctx_k, D.buf_ctx_v, D.buf_taps, D.buf_ctx_h, D.buf_ctx_f, D.buf_X, D.buf_h, D.buf_y, D.buf_out, D.buf_coeff,
            D.buf_qkv, D.buf_Q, D.buf_kb, D.buf_vb, D.buf_attn, D.buf_act, D.buf_logits, D.buf_hp, D.buf_cand_id, D.buf_cand_val,
            D.buf_cand_n, D.buf_draft, D.buf_conf, D.buf_qp, D.buf_draft_rnd, D.buf_round};
}

} // namespace mgdf

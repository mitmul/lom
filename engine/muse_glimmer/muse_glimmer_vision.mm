#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "muse_glimmer_vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

static constexpr int      kVisPatchSize   = 14;
static constexpr int      kVisMergeSize   = 2;
static constexpr int      kVisFactor      = kVisPatchSize * kVisMergeSize; // 28
static constexpr int      kVisDefaultMaxT = 1024;  // ~1024 merged tokens default (~896x896)
static constexpr int      kVisHardMaxT    = 4096;  // official max_image_tokens = 4096
static constexpr uint32_t kVisDepth       = 50;
static constexpr uint32_t kVisDim         = 1536;
static constexpr uint32_t kVisHeads       = 16;
static constexpr uint32_t kVisMlpD        = 8960;
static constexpr uint32_t kVisMergeD      = 6144;
static constexpr uint32_t kVisProjD       = 4096;
static constexpr uint32_t kVisLlmD        = 6656;
static constexpr uint32_t kVisPosSide     = 32;
static constexpr uint32_t kVisWinPatches  = 32; // pos_emb_height = 32 patches/window

#pragma pack(push, 1)
struct MgVisHeader {
    char     magic[8];
    uint32_t version;
    uint32_t depth;
    uint32_t hidden_size;
    uint32_t num_heads;
    uint32_t intermediate_size;
    uint32_t out_hidden_size;
    uint32_t projector_hidden_size;
    uint32_t llm_hidden_size;
    uint32_t patch_size;
    uint32_t patch_temporal;
    uint32_t merge_size;
    uint32_t pos_emb_side;
    uint32_t use_ij_pos_encoding;
    uint32_t num_tensors;
    uint8_t  layer_is_full[64];
};

struct MgVisTensorEntry {
    char     name[64];
    uint64_t offset;
    uint64_t nbytes;
    uint32_t dtype; // 0 = FP32, 1 = FP16
    uint32_t ndim;
    uint32_t shape[4];
};
#pragma pack(pop)
static_assert(sizeof(MgVisHeader) == 128, "MgVisHeader size mismatch");
static_assert(sizeof(MgVisTensorEntry) == 104, "MgVisTensorEntry size mismatch");

struct MgVisBlockRefs {
    uint64_t norm1_w, norm1_b;
    uint64_t qkv_w, qkv_b;
    uint64_t proj_w, proj_b;
    uint64_t norm2_w, norm2_b;
    uint64_t fc1_w, fc1_b;
    uint64_t fc2_w, fc2_b;
};

// Lanczos-3 kernel (matches PILImageResampling.LANCZOS used by MuseGlimmerImageProcessor!)
inline float lanczos3_weight(float x) {
    float ax = std::fabs(x);
    if (ax < 1e-6f) return 1.0f;
    if (ax >= 3.0f) return 0.0f;
    const float pi = 3.14159265358979323846f;
    float px = pi * ax;
    return (std::sin(px) / px) * (std::sin(px / 3.0f) / (px / 3.0f));
}

static void resize_lanczos_normalize_rgb(
    const uint8_t* src, int src_h, int src_w,
    float* dst, int dst_h, int dst_w
) {
    if (src_h == dst_h && src_w == dst_w) {
        const size_t n = (size_t)src_h * (size_t)src_w * 3u;
        const float scale = 2.0f / 255.0f;
        for (size_t i = 0; i < n; i++) dst[i] = src[i] * scale - 1.0f;
        return;
    }

    std::vector<float> tmp((size_t)src_h * (size_t)dst_w * 3u);
    const float scale_x = (float)src_w / (float)dst_w;
    const float support_x = std::max(1.0f, scale_x) * 3.0f;
    const float inv_s_x = 1.0f / std::max(1.0f, scale_x);

    struct Tap { int idx; float w; };
    std::vector<std::vector<Tap>> x_taps((size_t)dst_w);
    for (int dx = 0; dx < dst_w; dx++) {
        float center = (dx + 0.5f) * scale_x - 0.5f;
        int left = (int)std::floor(center - support_x);
        int right = (int)std::ceil(center + support_x);
        auto& taps = x_taps[(size_t)dx];
        float wsum = 0.0f;
        for (int sx = left; sx <= right; sx++) {
            float w = lanczos3_weight((sx - center) * inv_s_x);
            if (w != 0.0f) {
                taps.push_back({std::clamp(sx, 0, src_w - 1), w});
                wsum += w;
            }
        }
        if (wsum != 0.0f) {
            float inv = 1.0f / wsum;
            for (auto& t : taps) t.w *= inv;
        }
    }

    for (int y = 0; y < src_h; y++) {
        const uint8_t* srow = src + (size_t)y * (size_t)src_w * 3u;
        float* trow = tmp.data() + (size_t)y * (size_t)dst_w * 3u;
        for (int dx = 0; dx < dst_w; dx++) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (const auto& t : x_taps[(size_t)dx]) {
                const uint8_t* px = srow + (size_t)t.idx * 3u;
                r += t.w * px[0]; g += t.w * px[1]; b += t.w * px[2];
            }
            trow[dx * 3 + 0] = r; trow[dx * 3 + 1] = g; trow[dx * 3 + 2] = b;
        }
    }

    const float scale_y = (float)src_h / (float)dst_h;
    const float support_y = std::max(1.0f, scale_y) * 3.0f;
    const float inv_s_y = 1.0f / std::max(1.0f, scale_y);

    for (int dy = 0; dy < dst_h; dy++) {
        float center = (dy + 0.5f) * scale_y - 0.5f;
        int top = (int)std::floor(center - support_y);
        int bot = (int)std::ceil(center + support_y);
        std::vector<Tap> taps;
        float wsum = 0.0f;
        for (int sy = top; sy <= bot; sy++) {
            float w = lanczos3_weight((sy - center) * inv_s_y);
            if (w != 0.0f) {
                taps.push_back({std::clamp(sy, 0, src_h - 1), w});
                wsum += w;
            }
        }
        if (wsum != 0.0f) {
            float inv = 1.0f / wsum;
            for (auto& t : taps) t.w *= inv;
        }
        float* drow = dst + (size_t)dy * (size_t)dst_w * 3u;
        std::memset(drow, 0, (size_t)dst_w * 3u * sizeof(float));
        for (const auto& t : taps) {
            const float* srow = tmp.data() + (size_t)t.idx * (size_t)dst_w * 3u;
            const float w = t.w;
            const int n3 = dst_w * 3;
            for (int i = 0; i < n3; i++) drow[i] += w * srow[i];
        }
        const int n3 = dst_w * 3;
        const float norm_s = 2.0f / 255.0f;
        for (int i = 0; i < n3; i++) {
            drow[i] = std::clamp(drow[i], 0.0f, 255.0f) * norm_s - 1.0f;
        }
    }
}

static id<MTLComputePipelineState> mk_vis_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[MuseVision] Missing Metal kernel: %s\n", name.UTF8String);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[MuseVision] Failed PSO %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    }
    return pso;
}

} // namespace

struct MuseGlimmerVisionEncoder {
    id<MTLDevice>       dev   = nil;
    id<MTLCommandQueue> queue = nil;

    void*         mmap_ptr  = nullptr;
    size_t        mmap_size = 0;
    int           fd        = -1;
    id<MTLBuffer> buf_w     = nil;

    bool use_ij_pos = true;
    uint8_t layer_is_full[kVisDepth]{};

    uint64_t patch_w = 0;
    uint64_t pos_emb = 0;
    uint64_t ln_pre_w = 0, ln_pre_b = 0;
    MgVisBlockRefs blocks[kVisDepth];
    uint64_t ln_post_w = 0, ln_post_b = 0;
    uint64_t adapter_fc1_w = 0;
    uint64_t adapter_fc2_w = 0;
    uint64_t proj_w = 0;

    id<MTLComputePipelineState> pso_add_pos        = nil;
    id<MTLComputePipelineState> pso_gather_f16_f32 = nil;
    id<MTLComputePipelineState> pso_gather_f32     = nil;
    id<MTLComputePipelineState> pso_layernorm      = nil;
    id<MTLComputePipelineState> pso_qkv_rope       = nil;
    id<MTLComputePipelineState> pso_sdpa_varlen    = nil;
    id<MTLComputePipelineState> pso_res_add_bias   = nil;
    id<MTLComputePipelineState> pso_gelu_exact     = nil;
    id<MTLComputePipelineState> pso_pixel_shuffle  = nil;
    id<MTLComputePipelineState> pso_perc_rmsnorm   = nil;

    uint32_t      cap_patches    = 0;
    id<MTLBuffer> buf_patches    = nil; // [N, 1176] half
    id<MTLBuffer> buf_x          = nil; // [N, 1536] float (FP32 residual - zero overflow on 50L ViT-G/14!)
    id<MTLBuffer> buf_tmp        = nil; // [N, 1536] float
    id<MTLBuffer> buf_delta_f32  = nil; // [N, 1536] float (FP32 MPS output for proj & fc2!)
    id<MTLBuffer> buf_norm       = nil; // [N, 1536] half
    id<MTLBuffer> buf_qkv        = nil; // [N, 4608] half
    id<MTLBuffer> buf_Q          = nil; // [16, N, 96] half
    id<MTLBuffer> buf_K          = nil; // [16, N, 96] half
    id<MTLBuffer> buf_V          = nil; // [16, N, 96] half
    id<MTLBuffer> buf_attn_out   = nil; // [N, 1536] half
    id<MTLBuffer> buf_mlp_h      = nil; // [N, 8960] half
    id<MTLBuffer> buf_shuffled   = nil; // [N/4, 6144] half
    id<MTLBuffer> buf_adapt1     = nil; // [N/4, 4096] half
    id<MTLBuffer> buf_adapt2     = nil; // [N/4, 4096] half
    id<MTLBuffer> buf_out_f16    = nil; // [N/4, 6656] half
    id<MTLBuffer> buf_out_f32    = nil; // [N/4, 6656] float
    id<MTLBuffer> buf_interp_i   = nil; // [N] uint4
    id<MTLBuffer> buf_interp_w   = nil; // [N] float4
    id<MTLBuffer> buf_win_idx    = nil; // [N] uint
    id<MTLBuffer> buf_rev_idx    = nil; // [N] uint
    id<MTLBuffer> buf_shuf_idx   = nil; // [N] uint
    id<MTLBuffer> buf_win_bounds = nil; // [N] uint2
    id<MTLBuffer> buf_full_bounds= nil; // [N] uint2
    id<MTLBuffer> buf_rope_cos   = nil; // [N, 48] float
    id<MTLBuffer> buf_rope_sin   = nil; // [N, 48] float
    id<MTLBuffer> buf_dummy_bias = nil; // [4096] float zeros

    bool ensure_scratch(uint32_t N) {
        if (N <= cap_patches) return true;
        uint32_t cap = ((N + 255u) / 256u) * 256u;
        uint32_t cap_vis = (cap + 3u) / 4u;
        auto mk = [&](size_t bytes) -> id<MTLBuffer> {
            return [dev newBufferWithLength:std::max<size_t>(bytes, 256u) options:MTLResourceStorageModeShared];
        };
        buf_patches     = mk((size_t)cap * 1176u * 2u);
        buf_x           = mk((size_t)cap * kVisDim * 4u);
        buf_tmp         = mk((size_t)cap * kVisDim * 4u);
        buf_delta_f32   = mk((size_t)cap * kVisDim * 4u);
        buf_norm        = mk((size_t)cap * kVisDim * 2u);
        buf_qkv         = mk((size_t)cap * (kVisDim * 3u) * 2u);
        buf_Q           = mk((size_t)cap * kVisDim * 2u);
        buf_K           = mk((size_t)cap * kVisDim * 2u);
        buf_V           = mk((size_t)cap * kVisDim * 2u);
        buf_attn_out    = mk((size_t)cap * kVisDim * 2u);
        buf_mlp_h       = mk((size_t)cap * kVisMlpD * 2u);
        buf_shuffled    = mk((size_t)cap_vis * kVisMergeD * 2u);
        buf_adapt1      = mk((size_t)cap_vis * kVisProjD * 2u);
        buf_adapt2      = mk((size_t)cap_vis * kVisProjD * 2u);
        buf_out_f16     = mk((size_t)cap_vis * kVisLlmD * 2u);
        buf_out_f32     = mk((size_t)cap_vis * kVisLlmD * 4u);
        buf_interp_i    = mk((size_t)cap * 16u);
        buf_interp_w    = mk((size_t)cap * 16u);
        buf_win_idx     = mk((size_t)cap * 4u);
        buf_rev_idx     = mk((size_t)cap * 4u);
        buf_shuf_idx    = mk((size_t)cap * 4u);
        buf_win_bounds  = mk((size_t)cap * 8u);
        buf_full_bounds = mk((size_t)cap * 8u);
        buf_rope_cos    = mk((size_t)cap * 48u * 4u);
        buf_rope_sin    = mk((size_t)cap * 48u * 4u);
        buf_dummy_bias  = mk(4096u * 4u);
        if (buf_dummy_bias) memset(buf_dummy_bias.contents, 0, buf_dummy_bias.length);
        if (!buf_patches || !buf_mlp_h || !buf_shuffled || !buf_out_f32) {
            cap_patches = 0;
            return false;
        }
        cap_patches = cap;
        return true;
    }

    void encode_gemm(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer> bufA, size_t offA,
        id<MTLBuffer> bufB, size_t offB,
        id<MTLBuffer> bufC, size_t offC,
        uint32_t M, uint32_t N, uint32_t K,
        bool out_f32 = false
    ) {
        MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:(size_t)K * 2u dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:K rowBytes:(size_t)K * 2u dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:(size_t)N * (out_f32 ? 4u : 2u)
                                                                       dataType:(out_f32 ? MPSDataTypeFloat32 : MPSDataTypeFloat16)];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bufA offset:offA descriptor:dA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bufB offset:offB descriptor:dB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bufC offset:offC descriptor:dC];
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:dev transposeLeft:NO transposeRight:YES
            resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
        [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
    }
};

// Exact parity with MuseGlimmerImageProcessor.smart_resize(height, width, patch_size=28, max_tokens)!
void muse_glimmer_vision_calc_grid_impl(
    int width, int height, int max_pixels,
    int* out_grid_h, int* out_grid_w, int* out_n_tokens
) {
    if (width <= 0 || height <= 0) {
        if (out_grid_h) *out_grid_h = 0;
        if (out_grid_w) *out_grid_w = 0;
        if (out_n_tokens) *out_n_tokens = 0;
        return;
    }
    // Convert max_pixels to max merged tokens (1 merged token = 28x28 = 784 pixels)
    int max_tokens = (max_pixels > 0)
        ? std::clamp(max_pixels / (kVisFactor * kVisFactor), 1, kVisHardMaxT)
        : kVisDefaultMaxT;

    double ideal_h = (double)height / (double)kVisFactor;
    double ideal_w = (double)width  / (double)kVisFactor;
    double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
    if (ideal_h * ideal_w > (double)max_tokens) {
        ideal_h = std::sqrt((double)max_tokens / ratio);
        ideal_w = ideal_h * ratio;
    }

    int hs[2] = { (int)std::floor(ideal_h), (int)std::ceil(ideal_h) };
    int ws[2] = { (int)std::floor(ideal_w), (int)std::ceil(ideal_w) };

    double target_ar = (double)height / (double)width;
    double best_err = std::numeric_limits<double>::infinity();
    int best_ph = 0, best_pw = 0;

    for (int hi = 0; hi < 2; hi++) {
        for (int wi = 0; wi < 2; wi++) {
            int ph = hs[hi], pw = ws[wi];
            if (ph >= 1 && pw >= 1 && ph * pw <= max_tokens) {
                double err = std::fabs((double)ph / (double)pw - target_ar);
                if (err < best_err) {
                    best_err = err;
                    best_ph = ph;
                    best_pw = pw;
                }
            }
        }
    }
    if (best_ph == 0 || best_pw == 0) {
        best_ph = std::max(1, (int)std::llround(ideal_h));
        best_pw = std::max(1, (int)std::llround(ideal_w));
    }

    int gh = best_ph * kVisMergeSize;
    int gw = best_pw * kVisMergeSize;
    int nt = best_ph * best_pw;
    if (out_grid_h) *out_grid_h = gh;
    if (out_grid_w) *out_grid_w = gw;
    if (out_n_tokens) *out_n_tokens = nt;
}

MuseGlimmerVisionEncoder* muse_glimmer_vision_create(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    id<MTLLibrary> lib,
    const char* vision_bin_path
) {
    if (!dev || !queue || !lib || !vision_bin_path || !vision_bin_path[0]) return nullptr;

    int fd = open(vision_bin_path, O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 131072) {
        close(fd);
        return nullptr;
    }
    size_t sz = (size_t)st.st_size;
    void* ptr = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) { close(fd); return nullptr; }
    madvise(ptr, sz, MADV_WILLNEED);

    const MgVisHeader* hdr = (const MgVisHeader*)ptr;
    if (memcmp(hdr->magic, "MG15VIS1", 8) != 0 || hdr->depth != kVisDepth || hdr->hidden_size != kVisDim) {
        fprintf(stderr, "[MuseVision] Invalid header in %s\n", vision_bin_path);
        munmap(ptr, sz); close(fd); return nullptr;
    }

    id<MTLBuffer> buf_w = [dev newBufferWithBytesNoCopy:ptr length:sz options:MTLResourceStorageModeShared deallocator:nil];
    if (!buf_w) {
        fprintf(stderr, "[MuseVision] newBufferWithBytesNoCopy failed (size=%zu)\n", sz);
        munmap(ptr, sz); close(fd); return nullptr;
    }

    std::unordered_map<std::string, MgVisTensorEntry> tmap;
    const MgVisTensorEntry* ents = (const MgVisTensorEntry*)((const uint8_t*)ptr + sizeof(MgVisHeader));
    for (uint32_t i = 0; i < hdr->num_tensors; i++) {
        char nb[65];
        memcpy(nb, ents[i].name, 64);
        nb[64] = '\0';
        tmap[std::string(nb)] = ents[i];
    }

    auto need = [&](const std::string& name, uint64_t& out_off) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            fprintf(stderr, "[MuseVision] Missing tensor: %s\n", name.c_str());
            return false;
        }
        out_off = it->second.offset;
        return true;
    };

    auto* vis = new MuseGlimmerVisionEncoder();
    vis->dev        = dev;
    vis->queue      = queue;
    vis->mmap_ptr   = ptr;
    vis->mmap_size  = sz;
    vis->fd         = fd;
    vis->buf_w      = buf_w;
    vis->use_ij_pos = (hdr->use_ij_pos_encoding != 0);
    memcpy(vis->layer_is_full, hdr->layer_is_full, kVisDepth);

    bool ok = true;
    ok &= need("patch_embedding.weight",    vis->patch_w);
    ok &= need("position_embedding.weight", vis->pos_emb);
    ok &= need("ln_pre.weight",             vis->ln_pre_w);
    ok &= need("ln_pre.bias",               vis->ln_pre_b);
    for (uint32_t l = 0; l < kVisDepth; l++) {
        std::string p = "L" + std::to_string(l) + ".";
        auto& B = vis->blocks[l];
        ok &= need(p + "norm1.weight", B.norm1_w);
        ok &= need(p + "norm1.bias",   B.norm1_b);
        ok &= need(p + "qkv.weight",   B.qkv_w);
        ok &= need(p + "qkv.bias",     B.qkv_b);
        ok &= need(p + "proj.weight",  B.proj_w);
        ok &= need(p + "proj.bias",    B.proj_b);
        ok &= need(p + "norm2.weight", B.norm2_w);
        ok &= need(p + "norm2.bias",   B.norm2_b);
        ok &= need(p + "fc1.weight",   B.fc1_w);
        ok &= need(p + "fc1.bias",     B.fc1_b);
        ok &= need(p + "fc2.weight",   B.fc2_w);
        ok &= need(p + "fc2.bias",     B.fc2_b);
    }
    ok &= need("ln_post.weight",     vis->ln_post_w);
    ok &= need("ln_post.bias",       vis->ln_post_b);
    ok &= need("adapter.fc1.weight", vis->adapter_fc1_w);
    ok &= need("adapter.fc2.weight", vis->adapter_fc2_w);
    ok &= need("projection.weight",  vis->proj_w);

    vis->pso_add_pos        = mk_vis_pso(dev, lib, @"mg_vis_add_pos");
    vis->pso_gather_f16_f32 = mk_vis_pso(dev, lib, @"mg_vis_gather_f16_to_f32");
    vis->pso_gather_f32     = mk_vis_pso(dev, lib, @"mg_vis_gather_f32");
    vis->pso_layernorm      = mk_vis_pso(dev, lib, @"mg_vis_layernorm");
    vis->pso_qkv_rope       = mk_vis_pso(dev, lib, @"mg_vis_qkv_rope");
    vis->pso_sdpa_varlen    = mk_vis_pso(dev, lib, @"mg_vis_sdpa_varlen");
    vis->pso_res_add_bias   = mk_vis_pso(dev, lib, @"mg_vis_res_add_bias");
    vis->pso_gelu_exact     = mk_vis_pso(dev, lib, @"mg_vis_gelu_exact_bias");
    vis->pso_pixel_shuffle  = mk_vis_pso(dev, lib, @"mg_vis_pixel_shuffle");
    vis->pso_perc_rmsnorm   = mk_vis_pso(dev, lib, @"mg_vis_perception_rmsnorm_f32");

    if (!ok || !vis->pso_add_pos || !vis->pso_gather_f16_f32 || !vis->pso_gather_f32 || !vis->pso_layernorm ||
        !vis->pso_qkv_rope || !vis->pso_sdpa_varlen || !vis->pso_res_add_bias ||
        !vis->pso_gelu_exact || !vis->pso_pixel_shuffle || !vis->pso_perc_rmsnorm) {
        muse_glimmer_vision_destroy(vis);
        return nullptr;
    }

    fprintf(stderr, "[MuseVision] Loaded %s (%.2f GB FP16, 50-layer ViT-G/14 + Adapter ready, use_ij=%d)\n",
            vision_bin_path, (double)sz / 1e9, vis->use_ij_pos ? 1 : 0);
    return vis;
}

void muse_glimmer_vision_destroy(MuseGlimmerVisionEncoder* vis) {
    if (!vis) return;
    vis->buf_w = nil;
    if (vis->mmap_ptr && vis->mmap_ptr != MAP_FAILED) munmap(vis->mmap_ptr, vis->mmap_size);
    if (vis->fd >= 0) close(vis->fd);
    delete vis;
}

int muse_glimmer_vision_encode_rgb(
    MuseGlimmerVisionEncoder* vis,
    const LomImageInput* img,
    int* out_grid_h,
    int* out_grid_w,
    float* out_embeds_f32,
    int max_tokens_cap
) {
    if (!vis || !img || !img->rgb_data || img->width <= 0 || img->height <= 0) return -1;

    int grid_h = 0, grid_w = 0, n_vis = 0;
    muse_glimmer_vision_calc_grid_impl(img->width, img->height, img->max_pixels, &grid_h, &grid_w, &n_vis);
    if (out_grid_h) *out_grid_h = grid_h;
    if (out_grid_w) *out_grid_w = grid_w;
    if (!out_embeds_f32) return n_vis;
    if (n_vis <= 0 || (max_tokens_cap > 0 && n_vis > max_tokens_cap)) return -1;

    @autoreleasepool {
        const uint32_t N = (uint32_t)(grid_h * grid_w);
        const uint32_t N_vis = (uint32_t)n_vis;
        if (!vis->ensure_scratch(N)) return -1;

        const int dst_h = grid_h * kVisPatchSize;
        const int dst_w = grid_w * kVisPatchSize;
        std::vector<float> norm_rgb((size_t)dst_h * (size_t)dst_w * 3u);
        resize_lanczos_normalize_rgb(img->rgb_data, img->height, img->width, norm_rgb.data(), dst_h, dst_w);

        // 1. Patchify in raster (row, col) order -> [N, T=2, C=3, 14, 14] FP16 (1176 elems/patch)
        __fp16* p_dst = (__fp16*)vis->buf_patches.contents;
        for (int row = 0; row < grid_h; row++) {
            for (int col = 0; col < grid_w; col++) {
                uint32_t pidx = (uint32_t)(row * grid_w + col);
                __fp16* out_p = p_dst + (size_t)pidx * 1176u;
                for (int c = 0; c < 3; c++) {
                    for (int py = 0; py < 14; py++) {
                        const float* srow = norm_rgb.data() + ((size_t)(row * 14 + py) * (size_t)dst_w + (size_t)(col * 14)) * 3u;
                        __fp16* t0 = out_p + ((0 * 3 + c) * 14 + py) * 14;
                        __fp16* t1 = out_p + ((1 * 3 + c) * 14 + py) * 14;
                        for (int px = 0; px < 14; px++) {
                            __fp16 hv = (__fp16)srow[px * 3 + c];
                            t0[px] = hv;
                            t1[px] = hv;
                        }
                    }
                }
            }
        }

        // 2. Precompute bilinear pos_embed 4-taps (use_ij_pos_encoding=true, align_corners=False, padding="zeros", side=32)
        struct U4 { uint32_t x, y, z, w; };
        struct F4 { float x, y, z, w; };
        struct U2 { uint32_t x, y; };
        U4* interp_i = (U4*)vis->buf_interp_i.contents;
        F4* interp_w = (F4*)vis->buf_interp_w.contents;
        const int side = (int)kVisPosSide;

        const int eff_h = vis->use_ij_pos ? grid_h : grid_w;
        const int eff_w = vis->use_ij_pos ? grid_w : grid_h;
        for (int row = 0; row < grid_h; row++) {
            for (int col = 0; col < grid_w; col++) {
                uint32_t pidx = (uint32_t)(row * grid_w + col);
                int r_idx = vis->use_ij_pos ? row : col;
                int c_idx = vis->use_ij_pos ? col : row;
                float hc = ((float)r_idx + 0.5f) * ((float)side / (float)eff_h) - 0.5f;
                float wc = ((float)c_idx + 0.5f) * ((float)side / (float)eff_w) - 0.5f;
                int h0 = (int)std::floor(hc);
                int w0 = (int)std::floor(wc);
                int h1 = h0 + 1;
                int w1 = w0 + 1;
                float dh = hc - (float)h0;
                float dw = wc - (float)w0;

                float wh0 = (h0 >= 0 && h0 < side) ? (1.0f - dh) : 0.0f;
                float wh1 = (h1 >= 0 && h1 < side) ? dh          : 0.0f;
                float ww0 = (w0 >= 0 && w0 < side) ? (1.0f - dw) : 0.0f;
                float ww1 = (w1 >= 0 && w1 < side) ? dw          : 0.0f;

                int ch0 = std::clamp(h0, 0, side - 1);
                int ch1 = std::clamp(h1, 0, side - 1);
                int cw0 = std::clamp(w0, 0, side - 1);
                int cw1 = std::clamp(w1, 0, side - 1);

                interp_i[pidx] = {
                    (uint32_t)(ch0 * side + cw0),
                    (uint32_t)(ch0 * side + cw1),
                    (uint32_t)(ch1 * side + cw0),
                    (uint32_t)(ch1 * side + cw1)
                };
                interp_w[pidx] = { wh0 * ww0, wh0 * ww1, wh1 * ww0, wh1 * ww1 };
            }
        }

        // 3. Build 32x32 window_index, reverse_index, per-row segment bounds, and 2D axial Vision RoPE (width+1, height+1)
        uint32_t* win_idx     = (uint32_t*)vis->buf_win_idx.contents;
        uint32_t* rev_idx     = (uint32_t*)vis->buf_rev_idx.contents;
        U2*       win_bounds  = (U2*)vis->buf_win_bounds.contents;
        U2*       full_bounds = (U2*)vis->buf_full_bounds.contents;
        float*    r_cos       = (float*)vis->buf_rope_cos.contents;
        float*    r_sin       = (float*)vis->buf_rope_sin.contents;

        float inv_freq[24];
        for (int k = 0; k < 24; k++) {
            inv_freq[k] = (float)(1.0 / std::pow(10000.0, (2.0 * (double)k) / 48.0));
        }

        uint32_t cursor = 0;
        const int nw_h = (grid_h + (int)kVisWinPatches - 1) / (int)kVisWinPatches;
        const int nw_w = (grid_w + (int)kVisWinPatches - 1) / (int)kVisWinPatches;
        for (int wh = 0; wh < nw_h; wh++) {
            int r0 = wh * (int)kVisWinPatches;
            int r1 = std::min(grid_h, r0 + (int)kVisWinPatches);
            for (int ww = 0; ww < nw_w; ww++) {
                int c0 = ww * (int)kVisWinPatches;
                int c1 = std::min(grid_w, c0 + (int)kVisWinPatches);
                uint32_t seg_start = cursor;
                for (int r = r0; r < r1; r++) {
                    for (int c = c0; c < c1; c++) {
                        uint32_t orig = (uint32_t)(r * grid_w + c);
                        win_idx[cursor] = orig;
                        rev_idx[orig]   = cursor;
                        // 2D Axial Vision RoPE: width+1 first (0..23), height+1 second (24..47)
                        float pw = (float)(c + 1);
                        float ph = (float)(r + 1);
                        float* cp = r_cos + (size_t)cursor * 48u;
                        float* sp = r_sin + (size_t)cursor * 48u;
                        for (int k = 0; k < 24; k++) {
                            float aw = pw * inv_freq[k];
                            float ah = ph * inv_freq[k];
                            cp[k]      = std::cos(aw);
                            sp[k]      = std::sin(aw);
                            cp[24 + k] = std::cos(ah);
                            sp[24 + k] = std::sin(ah);
                        }
                        cursor++;
                    }
                }
                uint32_t seg_end = cursor;
                for (uint32_t i = seg_start; i < seg_end; i++) {
                    win_bounds[i] = { seg_start, seg_end };
                }
            }
        }
        for (uint32_t i = 0; i < N; i++) full_bounds[i] = { 0u, N };

        // 4. Pixel shuffle index: groups each 2x2 block of raster patches
        uint32_t* shuf_idx = (uint32_t*)vis->buf_shuf_idx.contents;
        int bh_n = grid_h / kVisMergeSize;
        int bw_n = grid_w / kVisMergeSize;
        uint32_t sc = 0;
        for (int bh = 0; bh < bh_n; bh++) {
            for (int bw = 0; bw < bw_n; bw++) {
                shuf_idx[sc++] = (uint32_t)((bh * 2 + 0) * grid_w + (bw * 2 + 0));
                shuf_idx[sc++] = (uint32_t)((bh * 2 + 0) * grid_w + (bw * 2 + 1));
                shuf_idx[sc++] = (uint32_t)((bh * 2 + 1) * grid_w + (bw * 2 + 0));
                shuf_idx[sc++] = (uint32_t)((bh * 2 + 1) * grid_w + (bw * 2 + 1));
            }
        }

        // 5. Execute entire 50-layer ViT-G/14 + PixelShuffle + Adapter + Projection + RMSNorm in ONE CB!
        id<MTLCommandBuffer> cb = [vis->queue commandBuffer];

        // Patch embedding GEMM: [N, 1176] @ [1536, 1176]^T -> buf_norm [N, 1536] FP16
        vis->encode_gemm(cb, vis->buf_patches, 0, vis->buf_w, vis->patch_w, vis->buf_norm, 0, N, kVisDim, 1176u);

        // Add pos_embed (-> buf_tmp FP32) -> ln_pre (-> buf_norm FP16) -> gather into window_index (-> buf_x FP32)!
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:vis->pso_add_pos];
            [enc setBuffer:vis->buf_norm offset:0 atIndex:0];
            [enc setBuffer:vis->buf_w offset:vis->pos_emb atIndex:1];
            [enc setBuffer:vis->buf_interp_i offset:0 atIndex:2];
            [enc setBuffer:vis->buf_interp_w offset:0 atIndex:3];
            [enc setBuffer:vis->buf_tmp offset:0 atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(kVisDim, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

            [enc setComputePipelineState:vis->pso_layernorm];
            [enc setBuffer:vis->buf_tmp offset:0 atIndex:0];
            [enc setBuffer:vis->buf_w offset:vis->ln_pre_w atIndex:1];
            [enc setBuffer:vis->buf_w offset:vis->ln_pre_b atIndex:2];
            [enc setBuffer:vis->buf_norm offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            uint32_t D = kVisDim;
            [enc setComputePipelineState:vis->pso_gather_f16_f32];
            [enc setBuffer:vis->buf_norm offset:0 atIndex:0];
            [enc setBuffer:vis->buf_win_idx offset:0 atIndex:1];
            [enc setBuffer:vis->buf_x offset:0 atIndex:2];
            [enc setBytes:&N length:4 atIndex:3];
            [enc setBytes:&D length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            [enc endEncoding];
        }

        // 50 Transformer Blocks
        for (uint32_t l = 0; l < kVisDepth; l++) {
            const MgVisBlockRefs& B = vis->blocks[l];

            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:vis->pso_layernorm];
                [enc setBuffer:vis->buf_x offset:0 atIndex:0];
                [enc setBuffer:vis->buf_w offset:B.norm1_w atIndex:1];
                [enc setBuffer:vis->buf_w offset:B.norm1_b atIndex:2];
                [enc setBuffer:vis->buf_norm offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            // Fused QKV GEMM: [N, 1536] @ [4608, 1536]^T -> buf_qkv
            vis->encode_gemm(cb, vis->buf_norm, 0, vis->buf_w, B.qkv_w, vis->buf_qkv, 0, N, kVisDim * 3u, kVisDim);

            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:vis->pso_qkv_rope];
                [enc setBuffer:vis->buf_qkv offset:0 atIndex:0];
                [enc setBuffer:vis->buf_w offset:B.qkv_b atIndex:1];
                [enc setBuffer:vis->buf_rope_cos offset:0 atIndex:2];
                [enc setBuffer:vis->buf_rope_sin offset:0 atIndex:3];
                [enc setBuffer:vis->buf_Q offset:0 atIndex:4];
                [enc setBuffer:vis->buf_K offset:0 atIndex:5];
                [enc setBuffer:vis->buf_V offset:0 atIndex:6];
                [enc setBytes:&N length:4 atIndex:7];
                [enc dispatchThreads:MTLSizeMake(48, kVisHeads, N) threadsPerThreadgroup:MTLSizeMake(48, 4, 1)];

                [enc setComputePipelineState:vis->pso_sdpa_varlen];
                [enc setBuffer:vis->buf_Q offset:0 atIndex:0];
                [enc setBuffer:vis->buf_K offset:0 atIndex:1];
                [enc setBuffer:vis->buf_V offset:0 atIndex:2];
                [enc setBuffer:(vis->layer_is_full[l] ? vis->buf_full_bounds : vis->buf_win_bounds) offset:0 atIndex:3];
                [enc setBuffer:vis->buf_attn_out offset:0 atIndex:4];
                [enc setBytes:&N length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, kVisHeads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            }

            // Attn out proj GEMM -> FP32 buf_delta_f32 (zero overflow!)
            vis->encode_gemm(cb, vis->buf_attn_out, 0, vis->buf_w, B.proj_w, vis->buf_delta_f32, 0, N, kVisDim, kVisDim, true);

            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t D = kVisDim;
                [enc setComputePipelineState:vis->pso_res_add_bias];
                [enc setBuffer:vis->buf_x offset:0 atIndex:0];
                [enc setBuffer:vis->buf_delta_f32 offset:0 atIndex:1];
                [enc setBuffer:vis->buf_w offset:B.proj_b atIndex:2];
                [enc setBytes:&N length:4 atIndex:3];
                [enc setBytes:&D length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

                [enc setComputePipelineState:vis->pso_layernorm];
                [enc setBuffer:vis->buf_x offset:0 atIndex:0];
                [enc setBuffer:vis->buf_w offset:B.norm2_w atIndex:1];
                [enc setBuffer:vis->buf_w offset:B.norm2_b atIndex:2];
                [enc setBuffer:vis->buf_norm offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            // MLP fc1 GEMM: [N, 1536] @ [8960, 1536]^T -> buf_mlp_h
            vis->encode_gemm(cb, vis->buf_norm, 0, vis->buf_w, B.fc1_w, vis->buf_mlp_h, 0, N, kVisMlpD, kVisDim);

            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t D = kVisMlpD, hb = 1u;
                [enc setComputePipelineState:vis->pso_gelu_exact];
                [enc setBuffer:vis->buf_mlp_h offset:0 atIndex:0];
                [enc setBuffer:vis->buf_w offset:B.fc1_b atIndex:1];
                [enc setBytes:&N length:4 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&hb length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                [enc endEncoding];
            }

            // MLP fc2 GEMM: [N, 8960] @ [1536, 8960]^T -> FP32 buf_delta_f32 (zero overflow!)
            vis->encode_gemm(cb, vis->buf_mlp_h, 0, vis->buf_w, B.fc2_w, vis->buf_delta_f32, 0, N, kVisDim, kVisMlpD, true);

            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t D = kVisDim;
                [enc setComputePipelineState:vis->pso_res_add_bias];
                [enc setBuffer:vis->buf_x offset:0 atIndex:0];
                [enc setBuffer:vis->buf_delta_f32 offset:0 atIndex:1];
                [enc setBuffer:vis->buf_w offset:B.fc2_b atIndex:2];
                [enc setBytes:&N length:4 atIndex:3];
                [enc setBytes:&D length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                [enc endEncoding];
            }
        }

        // Reverse window order (FP32) -> ln_post (FP32 -> FP16) -> pixel_shuffle [N_vis, 6144]
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t D = kVisDim;
            [enc setComputePipelineState:vis->pso_gather_f32];
            [enc setBuffer:vis->buf_x offset:0 atIndex:0];
            [enc setBuffer:vis->buf_rev_idx offset:0 atIndex:1];
            [enc setBuffer:vis->buf_tmp offset:0 atIndex:2];
            [enc setBytes:&N length:4 atIndex:3];
            [enc setBytes:&D length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

            [enc setComputePipelineState:vis->pso_layernorm];
            [enc setBuffer:vis->buf_tmp offset:0 atIndex:0];
            [enc setBuffer:vis->buf_w offset:vis->ln_post_w atIndex:1];
            [enc setBuffer:vis->buf_w offset:vis->ln_post_b atIndex:2];
            [enc setBuffer:vis->buf_norm offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:vis->pso_pixel_shuffle];
            [enc setBuffer:vis->buf_norm offset:0 atIndex:0];
            [enc setBuffer:vis->buf_shuf_idx offset:0 atIndex:1];
            [enc setBuffer:vis->buf_shuffled offset:0 atIndex:2];
            [enc setBytes:&N_vis length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(kVisDim, N_vis, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            [enc endEncoding];
        }

        // vision_adapter: fc1 [4096, 6144] -> GELU -> fc2 [4096, 4096] -> GELU
        vis->encode_gemm(cb, vis->buf_shuffled, 0, vis->buf_w, vis->adapter_fc1_w, vis->buf_adapt1, 0, N_vis, kVisProjD, kVisMergeD);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t D = kVisProjD, hb = 0u;
            [enc setComputePipelineState:vis->pso_gelu_exact];
            [enc setBuffer:vis->buf_adapt1 offset:0 atIndex:0];
            [enc setBuffer:vis->buf_dummy_bias offset:0 atIndex:1];
            [enc setBytes:&N_vis length:4 atIndex:2];
            [enc setBytes:&D length:4 atIndex:3];
            [enc setBytes:&hb length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, N_vis, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            [enc endEncoding];
        }
        vis->encode_gemm(cb, vis->buf_adapt1, 0, vis->buf_w, vis->adapter_fc2_w, vis->buf_adapt2, 0, N_vis, kVisProjD, kVisProjD);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t D = kVisProjD, hb = 0u;
            [enc setComputePipelineState:vis->pso_gelu_exact];
            [enc setBuffer:vis->buf_adapt2 offset:0 atIndex:0];
            [enc setBuffer:vis->buf_dummy_bias offset:0 atIndex:1];
            [enc setBytes:&N_vis length:4 atIndex:2];
            [enc setBytes:&D length:4 atIndex:3];
            [enc setBytes:&hb length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, N_vis, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            [enc endEncoding];
        }

        // vision_projection: [N_vis, 4096] @ [6656, 4096]^T -> buf_out_f16 -> perception_emb_norm -> buf_out_f32
        vis->encode_gemm(cb, vis->buf_adapt2, 0, vis->buf_w, vis->proj_w, vis->buf_out_f16, 0, N_vis, kVisLlmD, kVisProjD);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:vis->pso_perc_rmsnorm];
            [enc setBuffer:vis->buf_out_f16 offset:0 atIndex:0];
            [enc setBuffer:vis->buf_out_f32 offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(N_vis, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[MuseVision] Command buffer failed: %s\n", cb.error.localizedDescription.UTF8String);
            return -1;
        }

        memcpy(out_embeds_f32, vis->buf_out_f32.contents, (size_t)N_vis * kVisLlmD * sizeof(float));
        return (int)N_vis;
    }
}

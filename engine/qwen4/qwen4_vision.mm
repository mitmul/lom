#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "qwen4_vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

static constexpr int kVisPatchSize   = 16;
static constexpr int kVisMergeSize   = 2;
static constexpr int kVisFactor      = kVisPatchSize * kVisMergeSize; // 32
static constexpr int kVisMinPixels   = 65536;   // 256 * 256
static constexpr int kVisDefaultMaxP = 786432;  // ~886x886 -> ~768 visual tokens
static constexpr int kVisHardMaxP    = 2097152; // safety cap (~2048 visual tokens / image)
static constexpr uint32_t kVisDim    = 1152;
static constexpr uint32_t kVisHeads  = 16;
static constexpr uint32_t kVisMlpD   = 4304;
static constexpr uint32_t kVisMergeD = 4608;
static constexpr uint32_t kVisOutD   = 2048;
static constexpr uint32_t kVisDepth  = 27;
static constexpr uint32_t kVisGridSide = 48; // sqrt(2304)

#pragma pack(push, 1)
struct VisFileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t depth;
    uint32_t hidden_size;
    uint32_t num_heads;
    uint32_t intermediate_size;
    uint32_t out_hidden_size;
    uint32_t patch_size;
    uint32_t temporal_patch_size;
    uint32_t spatial_merge_size;
    uint32_t num_pos_embeds;
    uint32_t num_tensors;
    uint32_t reserved;
};

struct VisTensorEntry {
    char     name[64];
    uint64_t offset;
    uint64_t nbytes;
    uint32_t dtype; // 0 = FP32, 1 = FP16
    uint32_t ndim;
    uint32_t shape[4];
};
#pragma pack(pop)
static_assert(sizeof(VisFileHeader) == 56, "VisFileHeader size mismatch");
static_assert(sizeof(VisTensorEntry) == 104, "VisTensorEntry size mismatch");

struct VisBlockRefs {
    uint64_t norm1_w, norm1_b;
    uint64_t qkv_w, qkv_b;
    uint64_t proj_w, proj_b;
    uint64_t norm2_w, norm2_b;
    uint64_t fc1_w, fc1_b;
    uint64_t fc2_w, fc2_b;
};

inline float cubic_weight(float x) {
    // Keys bicubic kernel with a = -0.75 (matches PIL/torchvision BICUBIC)
    const float a = -0.75f;
    float ax = std::fabs(x);
    if (ax <= 1.0f) {
        return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
    } else if (ax < 2.0f) {
        return (((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a);
    }
    return 0.0f;
}

// Separable bicubic resize RGB888 [src_h, src_w, 3] -> normalized float [-1, 1] [dst_h, dst_w, 3]
static void resize_bicubic_normalize_rgb(
    const uint8_t* src, int src_h, int src_w,
    float* dst, int dst_h, int dst_w
) {
    if (src_h == dst_h && src_w == dst_w) {
        const size_t n = (size_t)src_h * src_w * 3u;
        const float scale = 2.0f / 255.0f;
        for (size_t i = 0; i < n; i++) {
            dst[i] = src[i] * scale - 1.0f;
        }
        return;
    }

    // Pass 1: Horizontal [src_h, dst_w, 3]
    std::vector<float> tmp((size_t)src_h * dst_w * 3u);
    const float scale_x = (float)src_w / (float)dst_w;
    const float support_x = std::max(1.0f, scale_x) * 2.0f;
    const float inv_s_x = 1.0f / std::max(1.0f, scale_x);

    struct Tap { int idx; float w; };
    std::vector<std::vector<Tap>> x_taps(dst_w);
    for (int dx = 0; dx < dst_w; dx++) {
        float center = (dx + 0.5f) * scale_x - 0.5f;
        int left = (int)std::floor(center - support_x);
        int right = (int)std::ceil(center + support_x);
        auto& taps = x_taps[dx];
        float wsum = 0.0f;
        for (int sx = left; sx <= right; sx++) {
            float w = cubic_weight((sx - center) * inv_s_x);
            if (w != 0.0f) {
                int cx = std::clamp(sx, 0, src_w - 1);
                taps.push_back({cx, w});
                wsum += w;
            }
        }
        if (wsum != 0.0f) {
            float inv = 1.0f / wsum;
            for (auto& t : taps) t.w *= inv;
        }
    }

    for (int y = 0; y < src_h; y++) {
        const uint8_t* srow = src + (size_t)y * src_w * 3u;
        float* trow = tmp.data() + (size_t)y * dst_w * 3u;
        for (int dx = 0; dx < dst_w; dx++) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (const auto& t : x_taps[dx]) {
                const uint8_t* px = srow + (size_t)t.idx * 3u;
                r += t.w * px[0];
                g += t.w * px[1];
                b += t.w * px[2];
            }
            trow[dx * 3 + 0] = r;
            trow[dx * 3 + 1] = g;
            trow[dx * 3 + 2] = b;
        }
    }

    // Pass 2: Vertical [dst_h, dst_w, 3] + normalize (val/255 - 0.5)/0.5
    const float scale_y = (float)src_h / (float)dst_h;
    const float support_y = std::max(1.0f, scale_y) * 2.0f;
    const float inv_s_y = 1.0f / std::max(1.0f, scale_y);

    for (int dy = 0; dy < dst_h; dy++) {
        float center = (dy + 0.5f) * scale_y - 0.5f;
        int top = (int)std::floor(center - support_y);
        int bot = (int)std::ceil(center + support_y);
        std::vector<Tap> taps;
        float wsum = 0.0f;
        for (int sy = top; sy <= bot; sy++) {
            float w = cubic_weight((sy - center) * inv_s_y);
            if (w != 0.0f) {
                taps.push_back({std::clamp(sy, 0, src_h - 1), w});
                wsum += w;
            }
        }
        if (wsum != 0.0f) {
            float inv = 1.0f / wsum;
            for (auto& t : taps) t.w *= inv;
        }
        float* drow = dst + (size_t)dy * dst_w * 3u;
        std::memset(drow, 0, (size_t)dst_w * 3u * sizeof(float));
        for (const auto& t : taps) {
            const float* srow = tmp.data() + (size_t)t.idx * dst_w * 3u;
            const float w = t.w;
            const int n3 = dst_w * 3;
            for (int i = 0; i < n3; i++) {
                drow[i] += w * srow[i];
            }
        }
        const int n3 = dst_w * 3;
        const float norm_s = 2.0f / 255.0f;
        for (int i = 0; i < n3; i++) {
            float v = std::clamp(drow[i], 0.0f, 255.0f);
            drow[i] = v * norm_s - 1.0f;
        }
    }
}

static id<MTLComputePipelineState> mk_vis_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[Vision] Missing Metal kernel: %s\n", name.UTF8String);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[Vision] Failed PSO %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    }
    return pso;
}

} // namespace

struct Qwen4VisionEncoder {
    id<MTLDevice>       dev   = nil;
    id<MTLCommandQueue> queue = nil;

    void*         mmap_ptr  = nullptr;
    size_t        mmap_size = 0;
    int           fd        = -1;
    id<MTLBuffer> buf_w     = nil;

    uint64_t patch_w = 0, patch_b = 0;
    uint64_t pos_embed = 0;
    VisBlockRefs blocks[kVisDepth];
    uint64_t merger_nw = 0, merger_nb = 0;
    uint64_t merger_fc1_w = 0, merger_fc1_b = 0;
    uint64_t merger_fc2_w = 0, merger_fc2_b = 0;

    // Pipelines
    id<MTLComputePipelineState> pso_add_bias_pos   = nil;
    id<MTLComputePipelineState> pso_layernorm      = nil;
    id<MTLComputePipelineState> pso_qkv_rope       = nil;
    id<MTLComputePipelineState> pso_sdpa           = nil;
    id<MTLComputePipelineState> pso_res_add_bias   = nil;
    id<MTLComputePipelineState> pso_gelu_tanh_bias = nil;
    id<MTLComputePipelineState> pso_gelu_exact_bias = nil;
    id<MTLComputePipelineState> pso_add_bias_f32   = nil;

    // Reusable scratch buffers sized to cap_patches
    uint32_t      cap_patches = 0;
    id<MTLBuffer> buf_patches   = nil; // [N, 1536] half
    id<MTLBuffer> buf_x         = nil; // [N, 1152] half
    id<MTLBuffer> buf_norm      = nil; // [N, 1152] half
    id<MTLBuffer> buf_qkv       = nil; // [N, 3456] half
    id<MTLBuffer> buf_Q         = nil; // [16, N, 72] half
    id<MTLBuffer> buf_K         = nil; // [16, N, 72] half
    id<MTLBuffer> buf_V         = nil; // [16, N, 72] half
    id<MTLBuffer> buf_attn_out  = nil; // [N, 1152] half
    id<MTLBuffer> buf_mlp_h     = nil; // [N, 4304] half
    id<MTLBuffer> buf_merger_h  = nil; // [N/4, 4608] half
    id<MTLBuffer> buf_out_f16   = nil; // [N/4, 2048] half
    id<MTLBuffer> buf_out_f32   = nil; // [N/4, 2048] float
    id<MTLBuffer> buf_interp_i  = nil; // [N] uint4
    id<MTLBuffer> buf_interp_w  = nil; // [N] float4
    id<MTLBuffer> buf_rope_cos  = nil; // [N, 36] float
    id<MTLBuffer> buf_rope_sin  = nil; // [N, 36] float

    bool ensure_scratch(uint32_t N) {
        if (N <= cap_patches) return true;
        uint32_t cap = ((N + 255u) / 256u) * 256u;
        uint32_t cap_vis = (cap + 3u) / 4u;
        auto mk = [&](size_t bytes) -> id<MTLBuffer> {
            return [dev newBufferWithLength:std::max<size_t>(bytes, 256u) options:MTLResourceStorageModeShared];
        };
        buf_patches  = mk((size_t)cap * 1536u * 2u);
        buf_x        = mk((size_t)cap * kVisDim * 2u);
        buf_norm     = mk((size_t)cap * kVisDim * 2u);
        buf_qkv      = mk((size_t)cap * (kVisDim * 3u) * 2u);
        buf_Q        = mk((size_t)cap * kVisDim * 2u);
        buf_K        = mk((size_t)cap * kVisDim * 2u);
        buf_V        = mk((size_t)cap * kVisDim * 2u);
        buf_attn_out = mk((size_t)cap * kVisDim * 2u);
        buf_mlp_h    = mk((size_t)cap * kVisMlpD * 2u);
        buf_merger_h = mk((size_t)cap_vis * kVisMergeD * 2u);
        buf_out_f16  = mk((size_t)cap_vis * kVisOutD * 2u);
        buf_out_f32  = mk((size_t)cap_vis * kVisOutD * 4u);
        buf_interp_i = mk((size_t)cap * 16u);
        buf_interp_w = mk((size_t)cap * 16u);
        buf_rope_cos = mk((size_t)cap * 36u * 4u);
        buf_rope_sin = mk((size_t)cap * 36u * 4u);
        if (!buf_patches || !buf_mlp_h || !buf_merger_h || !buf_out_f32) {
            cap_patches = 0;
            return false;
        }
        cap_patches = cap;
        return true;
    }

    // Encode FP16 GEMM: C[M, N] = A[M, K] @ B[N, K]^T via Apple MPSMatrixMultiplication
    void encode_gemm(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer> bufA, size_t offA,
        id<MTLBuffer> bufB, size_t offB,
        id<MTLBuffer> bufC, size_t offC,
        uint32_t M, uint32_t N, uint32_t K
    ) {
        MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:(size_t)K * 2u dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:K rowBytes:(size_t)K * 2u dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:(size_t)N * 2u dataType:MPSDataTypeFloat16];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bufA offset:offA descriptor:dA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bufB offset:offB descriptor:dB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bufC offset:offC descriptor:dC];
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:dev
            transposeLeft:NO
            transposeRight:YES
            resultRows:M
            resultColumns:N
            interiorColumns:K
            alpha:1.0
            beta:0.0];
        [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
    }
};

void qwen4_vision_calc_grid_impl(
    int width, int height, int max_pixels,
    int* out_grid_h, int* out_grid_w, int* out_n_tokens
) {
    if (width <= 0 || height <= 0) {
        if (out_grid_h) *out_grid_h = 0;
        if (out_grid_w) *out_grid_w = 0;
        if (out_n_tokens) *out_n_tokens = 0;
        return;
    }
    int max_p = (max_pixels > 0) ? std::min(max_pixels, kVisHardMaxP) : kVisDefaultMaxP;
    int min_p = std::min(kVisMinPixels, max_p);

    int h_bar = std::max(kVisFactor, (int)std::llround((double)height / kVisFactor) * kVisFactor);
    int w_bar = std::max(kVisFactor, (int)std::llround((double)width / kVisFactor) * kVisFactor);

    if ((int64_t)h_bar * w_bar > max_p) {
        double beta = std::sqrt(((double)height * (double)width) / (double)max_p);
        h_bar = std::max(kVisFactor, (int)std::floor((double)height / beta / kVisFactor) * kVisFactor);
        w_bar = std::max(kVisFactor, (int)std::floor((double)width / beta / kVisFactor) * kVisFactor);
    } else if ((int64_t)h_bar * w_bar < min_p) {
        double beta = std::sqrt((double)min_p / ((double)height * (double)width));
        h_bar = std::max(kVisFactor, (int)std::ceil((double)height * beta / kVisFactor) * kVisFactor);
        w_bar = std::max(kVisFactor, (int)std::ceil((double)width * beta / kVisFactor) * kVisFactor);
    }

    int gh = h_bar / kVisPatchSize;
    int gw = w_bar / kVisPatchSize;
    int nt = (gh / kVisMergeSize) * (gw / kVisMergeSize);
    if (out_grid_h) *out_grid_h = gh;
    if (out_grid_w) *out_grid_w = gw;
    if (out_n_tokens) *out_n_tokens = nt;
}

Qwen4VisionEncoder* qwen4_vision_create(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    id<MTLLibrary> lib,
    const char* vision_bin_path
) {
    if (!dev || !queue || !lib || !vision_bin_path || !vision_bin_path[0]) return nullptr;

    int fd = open(vision_bin_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 65536) {
        close(fd);
        return nullptr;
    }

    size_t sz = (size_t)st.st_size;
    void* ptr = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        return nullptr;
    }
    madvise(ptr, sz, MADV_WILLNEED);

    const VisFileHeader* hdr = (const VisFileHeader*)ptr;
    if (memcmp(hdr->magic, "QW4VIS01", 8) != 0 || hdr->depth != kVisDepth || hdr->hidden_size != kVisDim) {
        fprintf(stderr, "[Vision] Invalid header in %s\n", vision_bin_path);
        munmap(ptr, sz);
        close(fd);
        return nullptr;
    }

    id<MTLBuffer> buf_w = [dev newBufferWithBytesNoCopy:ptr length:sz options:MTLResourceStorageModeShared deallocator:nil];
    if (!buf_w) {
        fprintf(stderr, "[Vision] newBufferWithBytesNoCopy failed (size=%zu)\n", sz);
        munmap(ptr, sz);
        close(fd);
        return nullptr;
    }

    std::unordered_map<std::string, VisTensorEntry> tmap;
    const VisTensorEntry* ents = (const VisTensorEntry*)((const uint8_t*)ptr + sizeof(VisFileHeader));
    for (uint32_t i = 0; i < hdr->num_tensors; i++) {
        char nb[65];
        memcpy(nb, ents[i].name, 64);
        nb[64] = '\0';
        tmap[std::string(nb)] = ents[i];
    }

    auto need = [&](const std::string& name, uint64_t& out_off) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            fprintf(stderr, "[Vision] Missing tensor: %s\n", name.c_str());
            return false;
        }
        out_off = it->second.offset;
        return true;
    };

    auto* vis = new Qwen4VisionEncoder();
    vis->dev       = dev;
    vis->queue     = queue;
    vis->mmap_ptr  = ptr;
    vis->mmap_size = sz;
    vis->fd        = fd;
    vis->buf_w     = buf_w;

    bool ok = true;
    ok &= need("patch_embed.proj.weight", vis->patch_w);
    ok &= need("patch_embed.proj.bias",   vis->patch_b);
    ok &= need("pos_embed.weight",        vis->pos_embed);
    for (uint32_t l = 0; l < kVisDepth; l++) {
        std::string p = "blocks." + std::to_string(l) + ".";
        auto& B = vis->blocks[l];
        ok &= need(p + "norm1.weight",       B.norm1_w);
        ok &= need(p + "norm1.bias",         B.norm1_b);
        ok &= need(p + "attn.qkv.weight",    B.qkv_w);
        ok &= need(p + "attn.qkv.bias",      B.qkv_b);
        ok &= need(p + "attn.proj.weight",   B.proj_w);
        ok &= need(p + "attn.proj.bias",     B.proj_b);
        ok &= need(p + "norm2.weight",       B.norm2_w);
        ok &= need(p + "norm2.bias",         B.norm2_b);
        ok &= need(p + "mlp.linear_fc1.weight", B.fc1_w);
        ok &= need(p + "mlp.linear_fc1.bias",   B.fc1_b);
        ok &= need(p + "mlp.linear_fc2.weight", B.fc2_w);
        ok &= need(p + "mlp.linear_fc2.bias",   B.fc2_b);
    }
    ok &= need("merger.norm.weight",       vis->merger_nw);
    ok &= need("merger.norm.bias",         vis->merger_nb);
    ok &= need("merger.linear_fc1.weight", vis->merger_fc1_w);
    ok &= need("merger.linear_fc1.bias",   vis->merger_fc1_b);
    ok &= need("merger.linear_fc2.weight", vis->merger_fc2_w);
    ok &= need("merger.linear_fc2.bias",   vis->merger_fc2_b);

    vis->pso_add_bias_pos    = mk_vis_pso(dev, lib, @"vis_add_bias_pos");
    vis->pso_layernorm       = mk_vis_pso(dev, lib, @"vis_layernorm");
    vis->pso_qkv_rope        = mk_vis_pso(dev, lib, @"vis_qkv_rope");
    vis->pso_sdpa            = mk_vis_pso(dev, lib, @"vis_sdpa");
    vis->pso_res_add_bias    = mk_vis_pso(dev, lib, @"vis_residual_add_bias");
    vis->pso_gelu_tanh_bias  = mk_vis_pso(dev, lib, @"vis_gelu_tanh_bias");
    vis->pso_gelu_exact_bias = mk_vis_pso(dev, lib, @"vis_gelu_exact_bias");
    vis->pso_add_bias_f32    = mk_vis_pso(dev, lib, @"vis_add_bias_to_f32");

    if (!ok || !vis->pso_add_bias_pos || !vis->pso_layernorm || !vis->pso_qkv_rope ||
        !vis->pso_sdpa || !vis->pso_res_add_bias || !vis->pso_gelu_tanh_bias ||
        !vis->pso_gelu_exact_bias || !vis->pso_add_bias_f32) {
        qwen4_vision_destroy(vis);
        return nullptr;
    }

    fprintf(stderr, "[Vision] Loaded %s (%.1f MB FP16, 27-layer ViT + 2x2 Merger ready)\n",
            vision_bin_path, (double)sz / 1e6);
    return vis;
}

void qwen4_vision_destroy(Qwen4VisionEncoder* vis) {
    if (!vis) return;
    vis->buf_w = nil;
    if (vis->mmap_ptr && vis->mmap_ptr != MAP_FAILED) munmap(vis->mmap_ptr, vis->mmap_size);
    if (vis->fd >= 0) close(vis->fd);
    delete vis;
}

int qwen4_vision_encode_rgb(
    Qwen4VisionEncoder* vis,
    const Qwen4ImageInput* img,
    int* out_grid_h,
    int* out_grid_w,
    float* out_embeds_f32,
    int max_tokens_cap
) {
    if (!vis || !img || !img->rgb_data || img->width <= 0 || img->height <= 0) return -1;

    int grid_h = 0, grid_w = 0, n_vis = 0;
    qwen4_vision_calc_grid_impl(img->width, img->height, img->max_pixels, &grid_h, &grid_w, &n_vis);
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
        std::vector<float> norm_rgb((size_t)dst_h * dst_w * 3u);
        resize_bicubic_normalize_rgb(img->rgb_data, img->height, img->width, norm_rgb.data(), dst_h, dst_w);

        // 1. Patchify in exact spatial-merge-block order (bh, bw, mh, mw) -> [N, C=3, T=2, 16, 16] FP16
        __fp16* p_dst = (__fp16*)vis->buf_patches.contents;
        const int blocks_h = grid_h / kVisMergeSize;
        const int blocks_w = grid_w / kVisMergeSize;
        for (int bh = 0; bh < blocks_h; bh++) {
            for (int bw = 0; bw < blocks_w; bw++) {
                for (int mh = 0; mh < kVisMergeSize; mh++) {
                    for (int mw = 0; mw < kVisMergeSize; mw++) {
                        uint32_t pidx = (uint32_t)(((bh * blocks_w + bw) * 4) + (mh * 2 + mw));
                        int row = bh * 2 + mh;
                        int col = bw * 2 + mw;
                        __fp16* out_p = p_dst + (size_t)pidx * 1536u;
                        for (int c = 0; c < 3; c++) {
                            for (int py = 0; py < 16; py++) {
                                const float* srow = norm_rgb.data() + ((size_t)(row * 16 + py) * dst_w + (col * 16)) * 3u;
                                __fp16* t0_ptr = out_p + (((c * 2 + 0) * 16 + py) * 16);
                                __fp16* t1_ptr = out_p + (((c * 2 + 1) * 16 + py) * 16);
                                for (int px = 0; px < 16; px++) {
                                    __fp16 hv = (__fp16)srow[px * 3 + c];
                                    t0_ptr[px] = hv;
                                    t1_ptr[px] = hv;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Precompute bilinear pos_embed 4-taps (align_corners=True, side=48) + 2D Vision RoPE cos/sin
        struct U4 { uint32_t x, y, z, w; };
        struct F4 { float x, y, z, w; };
        U4* interp_i = (U4*)vis->buf_interp_i.contents;
        F4* interp_w = (F4*)vis->buf_interp_w.contents;
        float* r_cos = (float*)vis->buf_rope_cos.contents;
        float* r_sin = (float*)vis->buf_rope_sin.contents;

        float inv_freq[18];
        for (int k = 0; k < 18; k++) {
            inv_freq[k] = 1.0f / std::pow(10000.0f, (2.0f * (float)k) / 36.0f);
        }

        const float h_den = (float)std::max(1, grid_h - 1);
        const float w_den = (float)std::max(1, grid_w - 1);
        const int side = (int)kVisGridSide;

        for (int bh = 0; bh < blocks_h; bh++) {
            for (int bw = 0; bw < blocks_w; bw++) {
                for (int mh = 0; mh < kVisMergeSize; mh++) {
                    for (int mw = 0; mw < kVisMergeSize; mw++) {
                        uint32_t pidx = (uint32_t)(((bh * blocks_w + bw) * 4) + (mh * 2 + mw));
                        int row = bh * 2 + mh;
                        int col = bw * 2 + mw;

                        float sh = (float)row * (float)(side - 1) / h_den;
                        float sw = (float)col * (float)(side - 1) / w_den;
                        int h0 = (int)std::floor(sh);
                        int w0 = (int)std::floor(sw);
                        float dh = sh - (float)h0;
                        float dw = sw - (float)w0;
                        int h1 = std::min(side - 1, h0 + 1);
                        int w1 = std::min(side - 1, w0 + 1);
                        h0 = std::clamp(h0, 0, side - 1);
                        w0 = std::clamp(w0, 0, side - 1);
                        float wh0 = 1.0f - dh, wh1 = dh;
                        float ww0 = 1.0f - dw, ww1 = dw;

                        interp_i[pidx] = {
                            (uint32_t)(h0 * side + w0),
                            (uint32_t)(h0 * side + w1),
                            (uint32_t)(h1 * side + w0),
                            (uint32_t)(h1 * side + w1)
                        };
                        interp_w[pidx] = { wh0 * ww0, wh0 * ww1, wh1 * ww0, wh1 * ww1 };

                        float* cp = r_cos + (size_t)pidx * 36u;
                        float* sp = r_sin + (size_t)pidx * 36u;
                        for (int k = 0; k < 18; k++) {
                            float ah = (float)row * inv_freq[k];
                            float aw = (float)col * inv_freq[k];
                            cp[k]      = std::cos(ah);
                            sp[k]      = std::sin(ah);
                            cp[18 + k] = std::cos(aw);
                            sp[18 + k] = std::sin(aw);
                        }
                    }
                }
            }
        }

        // 3. Execute entire 27-layer ViT + Merger in ONE Metal command buffer!
        id<MTLCommandBuffer> cb = [vis->queue commandBuffer];

        // Patch embedding GEMM: [N, 1536] @ [1152, 1536]^T -> buf_x [N, 1152]
        vis->encode_gemm(cb, vis->buf_patches, 0, vis->buf_w, vis->patch_w, vis->buf_x, 0, N, kVisDim, 1536u);

        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:vis->pso_add_bias_pos];
            [enc setBuffer:vis->buf_x offset:0 atIndex:0];
            [enc setBuffer:vis->buf_w offset:vis->patch_b atIndex:1];
            [enc setBuffer:vis->buf_w offset:vis->pos_embed atIndex:2];
            [enc setBuffer:vis->buf_interp_i offset:0 atIndex:3];
            [enc setBuffer:vis->buf_interp_w offset:0 atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(kVisDim, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            [enc endEncoding];
        }

        // 27 Transformer Blocks
        for (uint32_t l = 0; l < kVisDepth; l++) {
            const VisBlockRefs& B = vis->blocks[l];

            // norm1 -> buf_norm
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t D = kVisDim;
                [enc setComputePipelineState:vis->pso_layernorm];
                [enc setBuffer:vis->buf_x offset:0 atIndex:0];
                [enc setBuffer:vis->buf_w offset:B.norm1_w atIndex:1];
                [enc setBuffer:vis->buf_w offset:B.norm1_b atIndex:2];
                [enc setBuffer:vis->buf_norm offset:0 atIndex:3];
                [enc setBytes:&D length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            // QKV GEMM: [N, 1152] @ [3456, 1152]^T -> buf_qkv [N, 3456]
            vis->encode_gemm(cb, vis->buf_norm, 0, vis->buf_w, B.qkv_w, vis->buf_qkv, 0, N, kVisDim * 3u, kVisDim);

            // QKV bias + 2D Vision RoPE + SDPA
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
                [enc dispatchThreads:MTLSizeMake(36, kVisHeads, N) threadsPerThreadgroup:MTLSizeMake(36, 4, 1)];

                [enc setComputePipelineState:vis->pso_sdpa];
                [enc setBuffer:vis->buf_Q offset:0 atIndex:0];
                [enc setBuffer:vis->buf_K offset:0 atIndex:1];
                [enc setBuffer:vis->buf_V offset:0 atIndex:2];
                [enc setBuffer:vis->buf_attn_out offset:0 atIndex:3];
                [enc setBytes:&N length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, kVisHeads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            }

            // Attn out proj GEMM: [N, 1152] @ [1152, 1152]^T -> buf_norm (reuse)
            vis->encode_gemm(cb, vis->buf_attn_out, 0, vis->buf_w, B.proj_w, vis->buf_norm, 0, N, kVisDim, kVisDim);

            // Residual add + proj bias, then norm2 -> buf_norm
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t D = kVisDim;
                [enc setComputePipelineState:vis->pso_res_add_bias];
                [enc setBuffer:vis->buf_x offset:0 atIndex:0];
                [enc setBuffer:vis->buf_norm offset:0 atIndex:1];
                [enc setBuffer:vis->buf_w offset:B.proj_b atIndex:2];
                [enc setBytes:&N length:4 atIndex:3];
                [enc setBytes:&D length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

                [enc setComputePipelineState:vis->pso_layernorm];
                [enc setBuffer:vis->buf_x offset:0 atIndex:0];
                [enc setBuffer:vis->buf_w offset:B.norm2_w atIndex:1];
                [enc setBuffer:vis->buf_w offset:B.norm2_b atIndex:2];
                [enc setBuffer:vis->buf_norm offset:0 atIndex:3];
                [enc setBytes:&D length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            // MLP fc1 GEMM: [N, 1152] @ [4304, 1152]^T -> buf_mlp_h [N, 4304]
            vis->encode_gemm(cb, vis->buf_norm, 0, vis->buf_w, B.fc1_w, vis->buf_mlp_h, 0, N, kVisMlpD, kVisDim);

            // GELU (tanh approx) + fc1 bias
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t D = kVisMlpD;
                [enc setComputePipelineState:vis->pso_gelu_tanh_bias];
                [enc setBuffer:vis->buf_mlp_h offset:0 atIndex:0];
                [enc setBuffer:vis->buf_w offset:B.fc1_b atIndex:1];
                [enc setBytes:&N length:4 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                [enc endEncoding];
            }

            // MLP fc2 GEMM: [N, 4304] @ [1152, 4304]^T -> buf_norm [N, 1152]
            vis->encode_gemm(cb, vis->buf_mlp_h, 0, vis->buf_w, B.fc2_w, vis->buf_norm, 0, N, kVisDim, kVisMlpD);

            // Residual add + fc2 bias
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t D = kVisDim;
                [enc setComputePipelineState:vis->pso_res_add_bias];
                [enc setBuffer:vis->buf_x offset:0 atIndex:0];
                [enc setBuffer:vis->buf_norm offset:0 atIndex:1];
                [enc setBuffer:vis->buf_w offset:B.fc2_b atIndex:2];
                [enc setBytes:&N length:4 atIndex:3];
                [enc setBytes:&D length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                [enc endEncoding];
            }
        }

        // 4. Spatial 2x2 Merger (use_postshuffle_norm=False: LayerNorm on [N, 1152], then view as [N/4, 4608])
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t D = kVisDim;
            [enc setComputePipelineState:vis->pso_layernorm];
            [enc setBuffer:vis->buf_x offset:0 atIndex:0];
            [enc setBuffer:vis->buf_w offset:vis->merger_nw atIndex:1];
            [enc setBuffer:vis->buf_w offset:vis->merger_nb atIndex:2];
            [enc setBuffer:vis->buf_norm offset:0 atIndex:3];
            [enc setBytes:&D length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        // Merger fc1 GEMM: [N_vis, 4608] @ [4608, 4608]^T -> buf_merger_h [N_vis, 4608]
        vis->encode_gemm(cb, vis->buf_norm, 0, vis->buf_w, vis->merger_fc1_w, vis->buf_merger_h, 0, N_vis, kVisMergeD, kVisMergeD);

        // Merger exact GELU + fc1 bias
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t D = kVisMergeD;
            [enc setComputePipelineState:vis->pso_gelu_exact_bias];
            [enc setBuffer:vis->buf_merger_h offset:0 atIndex:0];
            [enc setBuffer:vis->buf_w offset:vis->merger_fc1_b atIndex:1];
            [enc setBytes:&N_vis length:4 atIndex:2];
            [enc setBytes:&D length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(D, N_vis, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            [enc endEncoding];
        }

        // Merger fc2 GEMM: [N_vis, 4608] @ [2048, 4608]^T -> buf_out_f16 [N_vis, 2048]
        vis->encode_gemm(cb, vis->buf_merger_h, 0, vis->buf_w, vis->merger_fc2_w, vis->buf_out_f16, 0, N_vis, kVisOutD, kVisMergeD);

        // Add fc2 bias & convert to FP32
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t D = kVisOutD;
            [enc setComputePipelineState:vis->pso_add_bias_f32];
            [enc setBuffer:vis->buf_out_f16 offset:0 atIndex:0];
            [enc setBuffer:vis->buf_w offset:vis->merger_fc2_b atIndex:1];
            [enc setBuffer:vis->buf_out_f32 offset:0 atIndex:2];
            [enc setBytes:&N_vis length:4 atIndex:3];
            [enc setBytes:&D length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, N_vis, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            [enc endEncoding];
        }

        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[Vision] Command buffer failed: %s\n", cb.error.localizedDescription.UTF8String);
            return -1;
        }

        memcpy(out_embeds_f32, vis->buf_out_f32.contents, (size_t)N_vis * kVisOutD * sizeof(float));
        return (int)N_vis;
    }
}

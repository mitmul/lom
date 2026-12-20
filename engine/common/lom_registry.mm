#import <Foundation/Foundation.h>
#include "lom_api.h"
#include "../qwen4/qwen4_api.h"
#include "../muse_glimmer/muse_glimmer_api.h"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <strings.h>
#include <vector>

struct LomEngine {
    const LomBackendOps* ops  = nullptr;
    void*                impl = nullptr;
    LomModelInfo         info{};
};

namespace {

std::mutex& registry_mutex() {
    static std::mutex mtx;
    return mtx;
}

std::vector<const LomBackendOps*>& registry_list() {
    static std::vector<const LomBackendOps*> backends;
    static bool initialized = false;
    if (!initialized) {
        initialized = true;
        // Built-in LOM model backends (add new optimized model backends here!)
        if (const LomBackendOps* q4 = lom_qwen4_backend()) {
            backends.push_back(q4);
        }
        if (const LomBackendOps* mg = lom_muse_glimmer_backend()) {
            backends.push_back(mg);
        }
    }
    return backends;
}

const LomBackendOps* find_backend_locked(const char* arch) {
    if (!arch || !arch[0]) return nullptr;
    auto& list = registry_list();
    for (const LomBackendOps* ops : list) {
        if (ops && ops->arch && strcasecmp(ops->arch, arch) == 0) {
            return ops;
        }
    }
    return nullptr;
}

const LomBackendOps* find_backend(const char* arch) {
    std::lock_guard<std::mutex> lk(registry_mutex());
    return find_backend_locked(arch);
}

const LomBackendOps* detect_backend_for_dir(const char* model_dir) {
    if (!model_dir || !model_dir[0]) return nullptr;
    @autoreleasepool {
        // 1. Explicit "arch" or "model_family" key in manifest.json takes precedence.
        NSString* mpath = [[NSString stringWithUTF8String:model_dir] stringByAppendingPathComponent:@"manifest.json"];
        NSData* data = [NSData dataWithContentsOfFile:mpath];
        if (data) {
            NSDictionary* json = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
            if ([json isKindOfClass:[NSDictionary class]]) {
                NSString* archStr = json[@"arch"];
                if (![archStr isKindOfClass:[NSString class]] || archStr.length == 0) {
                    archStr = json[@"model_family"];
                }
                if ([archStr isKindOfClass:[NSString class]] && archStr.length > 0) {
                    if (const LomBackendOps* exact = find_backend(archStr.UTF8String)) {
                        return exact;
                    }
                }
            }
        }
    }

    // 2. Ask each registered backend to probe model_dir (supports legacy manifests without "arch").
    std::vector<const LomBackendOps*> snapshot;
    {
        std::lock_guard<std::mutex> lk(registry_mutex());
        snapshot = registry_list();
    }
    for (const LomBackendOps* ops : snapshot) {
        if (ops && ops->probe_model_dir && ops->probe_model_dir(model_dir)) {
            return ops;
        }
    }
    return nullptr;
}

} // namespace

extern "C" {

int lom_register_backend(const LomBackendOps* ops) {
    if (!ops || !ops->arch || !ops->arch[0]) return -1;
    std::lock_guard<std::mutex> lk(registry_mutex());
    auto& list = registry_list();
    for (const LomBackendOps*& existing : list) {
        if (existing && existing->arch && strcasecmp(existing->arch, ops->arch) == 0) {
            existing = ops;
            return 0;
        }
    }
    list.push_back(ops);
    return 0;
}

int lom_list_registered_archs(const char** out_archs, int max_archs) {
    std::lock_guard<std::mutex> lk(registry_mutex());
    auto& list = registry_list();
    int written = 0;
    for (const LomBackendOps* ops : list) {
        if (ops && ops->arch) {
            if (out_archs && written < max_archs) {
                out_archs[written] = ops->arch;
            }
            written++;
        }
    }
    return written;
}

int lom_detect_arch(const char* model_dir, char* out_arch, int buf_size) {
    const LomBackendOps* ops = detect_backend_for_dir(model_dir);
    if (!ops || !ops->arch) {
        if (out_arch && buf_size > 0) out_arch[0] = '\0';
        return 0;
    }
    if (out_arch && buf_size > 0) {
        snprintf(out_arch, (size_t)buf_size, "%s", ops->arch);
    }
    return 1;
}

int lom_get_arch_info(const char* arch, LomModelInfo* out_info) {
    if (!out_info) return 0;
    memset(out_info, 0, sizeof(*out_info));
    const LomBackendOps* ops = find_backend(arch);
    if (!ops || !ops->get_default_info) return 0;
    ops->get_default_info(out_info);
    return 1;
}

int lom_probe_vision_available(const char* arch, const char* model_dir) {
    if (!model_dir || !model_dir[0]) return 0;
    const LomBackendOps* ops = (arch && arch[0]) ? find_backend(arch) : detect_backend_for_dir(model_dir);
    if (!ops || !ops->probe_vision_available) return 0;
    return ops->probe_vision_available(model_dir);
}

void lom_vision_calc_grid(
    const char* arch,
    int width, int height, int max_pixels,
    int* out_grid_h, int* out_grid_w, int* out_n_tokens
) {
    const LomBackendOps* ops = (arch && arch[0]) ? find_backend(arch) : nullptr;
    if (!ops) {
        std::lock_guard<std::mutex> lk(registry_mutex());
        auto& list = registry_list();
        if (!list.empty()) ops = list.front();
    }
    if (ops && ops->vision_calc_grid) {
        ops->vision_calc_grid(width, height, max_pixels, out_grid_h, out_grid_w, out_n_tokens);
        return;
    }
    if (out_grid_h) *out_grid_h = 0;
    if (out_grid_w) *out_grid_w = 0;
    if (out_n_tokens) *out_n_tokens = 0;
}

LomEngine* lom_create_ex(
    const char* arch,
    const char* model_dir,
    const char* shader_path,
    int max_seq_len,
    const char* cache_dir,
    int warm_weights,
    LomProgressCallback progress_cb,
    void* progress_ctx
) {
    if (!model_dir || !model_dir[0]) return nullptr;
    const LomBackendOps* ops = (arch && arch[0])
        ? find_backend(arch)
        : detect_backend_for_dir(model_dir);
    if (!ops || !ops->create) {
        fprintf(stderr, "LOM: No registered Metal backend found for model directory: %s (arch=%s)\n",
                model_dir, arch ? arch : "<auto>");
        return nullptr;
    }

    void* impl = ops->create(model_dir, shader_path, max_seq_len, cache_dir, warm_weights, progress_cb, progress_ctx);
    if (!impl) return nullptr;

    auto* eng = new LomEngine();
    eng->ops  = ops;
    eng->impl = impl;
    if (ops->get_info) {
        ops->get_info(impl, &eng->info);
    } else if (ops->get_default_info) {
        ops->get_default_info(&eng->info);
    }
    return eng;
}

LomEngine* lom_create(const char* model_dir, const char* shader_path, int max_seq_len) {
    return lom_create_ex(nullptr, model_dir, shader_path, max_seq_len, nullptr, 0, nullptr, nullptr);
}

void lom_destroy(LomEngine* eng) {
    if (!eng) return;
    if (eng->ops && eng->ops->destroy && eng->impl) {
        eng->ops->destroy(eng->impl);
    }
    delete eng;
}

void lom_reset(LomEngine* eng) {
    if (eng && eng->ops && eng->ops->reset && eng->impl) {
        eng->ops->reset(eng->impl);
    }
}

const char* lom_get_arch(const LomEngine* eng) {
    return (eng && eng->ops && eng->ops->arch) ? eng->ops->arch : "";
}

void lom_get_model_info(const LomEngine* eng, LomModelInfo* out_info) {
    if (!out_info) return;
    memset(out_info, 0, sizeof(*out_info));
    if (!eng) return;
    *out_info = eng->info;
}

const float* lom_prefill(LomEngine* eng, const int* tokens, int n_tokens) {
    if (!eng || !eng->ops || !eng->ops->prefill || !eng->impl) return nullptr;
    return eng->ops->prefill(eng->impl, tokens, n_tokens);
}

const float* lom_decode_one(LomEngine* eng, int token_id) {
    if (!eng || !eng->ops || !eng->ops->decode_one || !eng->impl) return nullptr;
    return eng->ops->decode_one(eng->impl, token_id);
}

int lom_generate_stream_mm(
    LomEngine* eng,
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
    if (!eng || !eng->ops || !eng->ops->generate_stream_mm || !eng->impl) return 0;
    return eng->ops->generate_stream_mm(
        eng->impl, prompt_tokens, n_prompt, vision_spans, n_vision_spans,
        max_new_tokens, temperature, top_p, top_k, seed, mtp_k,
        stop_ids, n_stop_ids, cancel_flag, token_cb, token_ctx, stats
    );
}

int lom_generate_stream(
    LomEngine* eng,
    const int* prompt_tokens, int n_prompt,
    int max_new_tokens,
    float temperature, float top_p, int top_k, uint64_t seed,
    int mtp_k,
    const int* stop_ids, int n_stop_ids,
    volatile uint32_t* cancel_flag,
    LomTokenCallback token_cb,
    void* token_ctx,
    LomStreamStats* stats
) {
    return lom_generate_stream_mm(
        eng, prompt_tokens, n_prompt, nullptr, 0,
        max_new_tokens, temperature, top_p, top_k, seed, mtp_k,
        stop_ids, n_stop_ids, cancel_flag, token_cb, token_ctx, stats
    );
}

int lom_save_state(LomEngine* eng, int slot) {
    if (!eng || !eng->ops || !eng->ops->save_state || !eng->impl) return -1;
    return eng->ops->save_state(eng->impl, slot);
}

int lom_restore_state(LomEngine* eng, int slot) {
    if (!eng || !eng->ops || !eng->ops->restore_state || !eng->impl) return -1;
    return eng->ops->restore_state(eng->impl, slot);
}

int lom_clear_state_slot(LomEngine* eng, int slot) {
    if (!eng || !eng->ops || !eng->ops->clear_state_slot || !eng->impl) return -1;
    return eng->ops->clear_state_slot(eng->impl, slot);
}

void lom_request_cancel(LomEngine* eng) {
    if (eng && eng->ops && eng->ops->request_cancel && eng->impl) {
        eng->ops->request_cancel(eng->impl);
    }
}

void lom_clear_cancel(LomEngine* eng) {
    if (eng && eng->ops && eng->ops->clear_cancel && eng->impl) {
        eng->ops->clear_cancel(eng->impl);
    }
}

int lom_load_vision(LomEngine* eng, const char* vision_bin_path) {
    if (!eng || !eng->ops || !eng->ops->load_vision || !eng->impl) return -1;
    return eng->ops->load_vision(eng->impl, vision_bin_path);
}

int lom_has_vision(const LomEngine* eng) {
    if (!eng || !eng->ops || !eng->ops->has_vision || !eng->impl) return 0;
    return eng->ops->has_vision(eng->impl);
}

int lom_encode_image(
    LomEngine* eng,
    const LomImageInput* img,
    int* out_grid_h,
    int* out_grid_w,
    float* out_embeds_f32,
    int max_tokens_cap
) {
    if (!eng || !eng->ops || !eng->ops->encode_image || !eng->impl) return -1;
    return eng->ops->encode_image(eng->impl, img, out_grid_h, out_grid_w, out_embeds_f32, max_tokens_cap);
}

int lom_get_seq_pos(const LomEngine* eng) {
    if (!eng || !eng->ops || !eng->ops->get_seq_pos || !eng->impl) return 0;
    return eng->ops->get_seq_pos(eng->impl);
}

int lom_get_max_seq(const LomEngine* eng) {
    if (!eng || !eng->ops || !eng->ops->get_max_seq || !eng->impl) return 0;
    return eng->ops->get_max_seq(eng->impl);
}

uint64_t lom_get_gpu_allocated_bytes(const LomEngine* eng) {
    if (!eng || !eng->ops || !eng->ops->get_gpu_allocated_bytes || !eng->impl) return 0;
    return eng->ops->get_gpu_allocated_bytes(eng->impl);
}

uint64_t lom_get_gpu_recommended_max_bytes(const LomEngine* eng) {
    if (!eng || !eng->ops || !eng->ops->get_gpu_recommended_max_bytes || !eng->impl) return 0;
    return eng->ops->get_gpu_recommended_max_bytes(eng->impl);
}

void lom_get_device_name(const LomEngine* eng, char* out_buf, int buf_size) {
    if (!out_buf || buf_size <= 0) return;
    out_buf[0] = '\0';
    if (eng && eng->ops && eng->ops->get_device_name && eng->impl) {
        eng->ops->get_device_name(eng->impl, out_buf, buf_size);
    }
}

void lom_run_quick_bench(LomEngine* eng, int n_warmup, int n_iters, LomBenchResult* out_res) {
    if (!out_res) return;
    memset(out_res, 0, sizeof(*out_res));
    if (eng && eng->ops && eng->ops->run_quick_bench && eng->impl) {
        eng->ops->run_quick_bench(eng->impl, n_warmup, n_iters, out_res);
    }
}

} // extern "C"

#pragma once
#include <stdint.h>
#include "../common/lom_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// LOM — Muse-Glimmer-1.5-30B Hardware-Limit Metal Engine Backend
// ============================================================================

typedef struct MuseGlimmerEngine MuseGlimmerEngine;

// Direct C API (also exposed through unified LomBackendOps via lom_muse_glimmer_backend())
MuseGlimmerEngine* muse_glimmer_create_ex(
    const char* model_dir,
    const char* shader_path,
    int max_seq_len,
    const char* cache_dir,
    int warm_weights,
    LomProgressCallback progress_cb,
    void* progress_ctx
);
void muse_glimmer_destroy(MuseGlimmerEngine* eng);
void muse_glimmer_reset(MuseGlimmerEngine* eng);

const float* muse_glimmer_prefill(MuseGlimmerEngine* eng, const int* tokens, int n_tokens);
const float* muse_glimmer_decode_one(MuseGlimmerEngine* eng, int token_id);

int muse_glimmer_generate_stream_mm(
    MuseGlimmerEngine* eng,
    const int* prompt_tokens, int n_prompt,
    const LomVisionSpan* vision_spans, int n_vision_spans,
    int max_new_tokens,
    float temperature, float top_p, int top_k, uint64_t seed,
    int mtp_k, // 0 = off, > 0 = speculative (DFlash-2 draft model if loaded, else n-gram lookup), < 0 = n-gram lookup only
    const int* stop_ids, int n_stop_ids,
    volatile uint32_t* cancel_flag,
    LomTokenCallback token_cb,
    void* token_ctx,
    LomStreamStats* stats
);

int  muse_glimmer_save_state(MuseGlimmerEngine* eng, int slot);
int  muse_glimmer_restore_state(MuseGlimmerEngine* eng, int slot);
int  muse_glimmer_clear_state_slot(MuseGlimmerEngine* eng, int slot);

void muse_glimmer_request_cancel(MuseGlimmerEngine* eng);
void muse_glimmer_clear_cancel(MuseGlimmerEngine* eng);

int  muse_glimmer_load_vision(MuseGlimmerEngine* eng, const char* vision_bin_path);
int  muse_glimmer_has_vision(const MuseGlimmerEngine* eng);
void muse_glimmer_vision_calc_grid(
    int width, int height, int max_pixels,
    int* out_grid_h, int* out_grid_w, int* out_n_tokens
);
int muse_glimmer_encode_image(
    MuseGlimmerEngine* eng,
    const LomImageInput* img,
    int* out_grid_h,
    int* out_grid_w,
    float* out_embeds_f32,
    int max_tokens_cap
);

int      muse_glimmer_get_seq_pos(const MuseGlimmerEngine* eng);
int      muse_glimmer_get_max_seq(const MuseGlimmerEngine* eng);
uint64_t muse_glimmer_get_gpu_allocated_bytes(const MuseGlimmerEngine* eng);
uint64_t muse_glimmer_get_gpu_recommended_max_bytes(const MuseGlimmerEngine* eng);
void     muse_glimmer_get_device_name(const MuseGlimmerEngine* eng, char* out_buf, int buf_size);
void     muse_glimmer_run_quick_bench(MuseGlimmerEngine* eng, int n_warmup, int n_iters, LomBenchResult* out_res);
void     muse_glimmer_profile_breakdown(MuseGlimmerEngine* eng);
void     muse_glimmer_profile_spec(MuseGlimmerEngine* eng, int iters); // verify / draft pass cost by batch width
int      muse_glimmer_has_drafter(const MuseGlimmerEngine* eng); // 1 when a DFlash-2 draft model is loaded
int      muse_glimmer_dflash_probe( // test hook, see verify_dflash.py
    MuseGlimmerEngine* eng, const int* tokens, int n, int anchor, int block,
    uint16_t* taps_f16, int* cand_id, float* cand_val, float* hproj, int* draft, float* conf);

// LOM Unified Multi-Model Backend Descriptor
const LomBackendOps* lom_muse_glimmer_backend(void);

#ifdef __cplusplus
}
#endif

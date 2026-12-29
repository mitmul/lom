#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// LOM — LLMs Optimized for Metal
// Unified Zero-Overhead Multi-Model C Inference & Backend Registry API
// ============================================================================

typedef struct LomEngine LomEngine;

// Model capability bitmask (stored in LomModelInfo.capabilities)
typedef enum {
    LOM_CAP_VISION           = 1u << 0, // Native Metal Vision Encoder (images / PDFs)
    LOM_CAP_REASONING_EFFORT = 1u << 1, // Reasoning effort control (off / low / high / xhigh)
    LOM_CAP_MTP              = 1u << 2, // Multi-Token Prediction / lossless speculative decode
    LOM_CAP_STATE_SNAPSHOT   = 1u << 3, // Save / restore KV & recurrent state snapshots (slots 0..3)
    LOM_CAP_BENCHMARK        = 1u << 4, // Built-in hardware limit decode benchmark
    LOM_CAP_DRAFT_MODEL      = 1u << 5  // Live engines only: a draft model is loaded. Speculative decoding (mtp_k > 0) then keeps
                                        // the KV prefix cache and state snapshots usable, so callers can leave it on.
} LomCapabilityFlags;

// Architecture & hardware accounting metadata provided by each model backend
typedef struct {
    char     arch[32];                // Canonical backend identifier, e.g. "qwen4"
    char     display_name[64];        // Human-readable family name, e.g. "Qwen4-35B-A3B"
    char     quant_desc[32];          // Quantization / kernel label, e.g. "Q4_g64 Metal"
    char     default_shader[64];      // Default Metal shader filename, e.g. "qwen4_kernels.metal"
    uint32_t capabilities;            // Bitmask of LomCapabilityFlags
    int32_t  hidden_size;             // Model hidden dimension (also vision embedding dim)
    int32_t  vocab_size;              // Vocabulary size
    int32_t  max_context_default;     // Default context window length
    int32_t  max_context_limit;       // Official maximum native context length supported by the model
    int32_t  vision_patch_size;       // Vision patch stride in pixels (0 if no vision)
    double   active_bytes_per_tok_gb; // Active weight/state traffic per decoded token (GB)
} LomModelInfo;

typedef struct {
    double prefill_sec;
    double decode_sec;
    double decode_gpu_sec;
    double ttft_sec;
    int    prefill_tokens;
    int    decode_tokens;
    int    mtp_rounds;
    int    mtp_drafted;
    int    mtp_accepted;
    int    cpu_fallbacks;
    int    stopped_by_cancel;
} LomStreamStats;

typedef struct {
    double wall_ms_per_tok;
    double gpu_ms_per_tok;
    double wall_tps;
    double gpu_tps;
    double eff_bw_gbs;
    double pct_of_ceiling;
    double pipelined_wall_tps;
    double pipelined_gpu_tps;
    double pipelined_bw_gbs;
} LomBenchResult;

typedef struct {
    const uint8_t* rgb_data;   // Tightly packed RGB888 (height * width * 3 bytes)
    int            width;
    int            height;
    int            max_pixels; // 0 -> backend default
} LomImageInput;

typedef struct {
    int          token_offset; // Index of first vision pad token in prompt_tokens
    int          grid_h;       // Unmerged patch grid H
    int          grid_w;       // Unmerged patch grid W
    const float* embeds_f32;   // [n_vis_tokens * hidden_size] FP32 embeddings
} LomVisionSpan;

typedef void (*LomProgressCallback)(float progress, const char* stage, void* ctx);
typedef void (*LomTokenCallback)(int token_id, double elapsed_sec, int is_first, void* ctx);

// ============================================================================
// Backend VTable (implemented once per model architecture under engine/<arch>/)
// Called per load/turn — ZERO overhead inside the Metal decode hot loop!
// ============================================================================

typedef struct LomBackendOps {
    const char* arch;             // Canonical arch id, e.g. "qwen4"
    const char* default_shader;   // Default shader filename, e.g. "qwen4_kernels.metal"

    // Return 1 if model_dir belongs to this backend (e.g. manifest.json inspection), else 0.
    int  (*probe_model_dir)(const char* model_dir);
    // Optional: return 1 if vision weights exist alongside model_dir (without loading).
    int  (*probe_vision_available)(const char* model_dir);
    // Populate static default metadata for this architecture.
    void (*get_default_info)(LomModelInfo* out_info);

    // Optional: stateless vision patch grid computation on CPU.
    void (*vision_calc_grid)(
        int width, int height, int max_pixels,
        int* out_grid_h, int* out_grid_w, int* out_n_tokens
    );

    // Lifecycle
    void* (*create)(
        const char* model_dir,
        const char* shader_path,
        int max_seq_len,
        const char* cache_dir,
        int warm_weights,
        LomProgressCallback progress_cb,
        void* progress_ctx
    );
    void (*destroy)(void* impl);
    void (*reset)(void* impl);

    // Optional: refine LomModelInfo from a live engine instance.
    void (*get_info)(const void* impl, LomModelInfo* out_info);

    // Core inference
    const float* (*prefill)(void* impl, const int* tokens, int n_tokens);
    const float* (*decode_one)(void* impl, int token_id);
    int (*generate_stream_mm)(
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
    );

    // Optional state snapshots (slots 0..3)
    int  (*save_state)(void* impl, int slot);
    int  (*restore_state)(void* impl, int slot);
    int  (*clear_state_slot)(void* impl, int slot);

    // Cancellation
    void (*request_cancel)(void* impl);
    void (*clear_cancel)(void* impl);

    // Optional native Metal Vision Encoder
    int (*load_vision)(void* impl, const char* vision_bin_path);
    int (*has_vision)(const void* impl);
    int (*encode_image)(
        void* impl,
        const LomImageInput* img,
        int* out_grid_h,
        int* out_grid_w,
        float* out_embeds_f32,
        int max_tokens_cap
    );

    // Introspection & built-in benchmark
    int      (*get_seq_pos)(const void* impl);
    int      (*get_max_seq)(const void* impl);
    uint64_t (*get_gpu_allocated_bytes)(const void* impl);
    uint64_t (*get_gpu_recommended_max_bytes)(const void* impl);
    void     (*get_device_name)(const void* impl, char* out_buf, int buf_size);
    void     (*run_quick_bench)(void* impl, int n_warmup, int n_iters, LomBenchResult* out_res);
} LomBackendOps;

// ============================================================================
// Backend Registration & Architecture Discovery
// ============================================================================

// Register an additional backend at runtime (built-in backends are auto-registered).
int  lom_register_backend(const LomBackendOps* ops);

// List all registered architecture names. Returns total count written (up to max_archs).
int  lom_list_registered_archs(const char** out_archs, int max_archs);

// Inspect model_dir/manifest.json and detect its LOM architecture.
// Returns 1 on match (filling out_arch), 0 if unrecognized.
int  lom_detect_arch(const char* model_dir, char* out_arch, int buf_size);

// Query default metadata for a registered architecture. Returns 1 on success, 0 if unknown.
int  lom_get_arch_info(const char* arch, LomModelInfo* out_info);

// Probe whether native vision weights exist for model_dir under arch (arch may be NULL for auto-detect).
int  lom_probe_vision_available(const char* arch, const char* model_dir);

// Stateless vision grid calculation for the given architecture (arch may be NULL -> default "qwen4").
void lom_vision_calc_grid(
    const char* arch,
    int width, int height, int max_pixels,
    int* out_grid_h, int* out_grid_w, int* out_n_tokens
);

// ============================================================================
// Unified Multi-Model Engine API
// ============================================================================

LomEngine* lom_create(
    const char* model_dir,
    const char* shader_path,
    int max_seq_len
);

// arch may be NULL or "" to auto-detect from model_dir/manifest.json.
LomEngine* lom_create_ex(
    const char* arch,
    const char* model_dir,
    const char* shader_path,
    int max_seq_len,
    const char* cache_dir,
    int warm_weights,
    LomProgressCallback progress_cb,
    void* progress_ctx
);

void        lom_destroy(LomEngine* eng);
void        lom_reset(LomEngine* eng);
const char* lom_get_arch(const LomEngine* eng);
void        lom_get_model_info(const LomEngine* eng, LomModelInfo* out_info);

const float* lom_prefill(LomEngine* eng, const int* tokens, int n_tokens);
const float* lom_decode_one(LomEngine* eng, int token_id);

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
);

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
);

int  lom_save_state(LomEngine* eng, int slot);
int  lom_restore_state(LomEngine* eng, int slot);
int  lom_clear_state_slot(LomEngine* eng, int slot);

void lom_request_cancel(LomEngine* eng);
void lom_clear_cancel(LomEngine* eng);

int  lom_load_vision(LomEngine* eng, const char* vision_bin_path);
int  lom_has_vision(const LomEngine* eng);
int  lom_encode_image(
    LomEngine* eng,
    const LomImageInput* img,
    int* out_grid_h,
    int* out_grid_w,
    float* out_embeds_f32,
    int max_tokens_cap
);

int      lom_get_seq_pos(const LomEngine* eng);
int      lom_get_max_seq(const LomEngine* eng);
uint64_t lom_get_gpu_allocated_bytes(const LomEngine* eng);
uint64_t lom_get_gpu_recommended_max_bytes(const LomEngine* eng);
void     lom_get_device_name(const LomEngine* eng, char* out_buf, int buf_size);
void     lom_run_quick_bench(LomEngine* eng, int n_warmup, int n_iters, LomBenchResult* out_res);

#ifdef __cplusplus
}
#endif

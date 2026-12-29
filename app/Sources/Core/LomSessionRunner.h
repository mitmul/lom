#pragma once
#include <stdint.h>
#include <stddef.h>
#include "LomTokenizer.h"
#include "../../../engine/common/lom_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// LOM — LLMs Optimized for Metal
// Model-Agnostic Zero-Overhead P-Core Session Runner & Lock-Free SPSC Stream
// ============================================================================

typedef struct LomSessionRunner LomSessionRunner;

typedef enum {
    LOM_RUNNER_UNLOADED = 0,
    LOM_RUNNER_LOADING  = 1,
    LOM_RUNNER_READY    = 2,
    LOM_RUNNER_PREFILL  = 3,
    LOM_RUNNER_DECODING = 4,
    LOM_RUNNER_BENCH    = 5,
    LOM_RUNNER_ERROR    = 6
} LomRunnerState;

typedef struct {
    int32_t  state;                   // LomRunnerState
    float    load_progress;           // 0.0 .. 1.0
    char     load_stage[128];
    char     error_msg[256];
    char     device_name[128];
    char     model_dir[512];
    char     model_arch[32];          // e.g. "qwen4"
    char     model_display_name[64];  // e.g. "Qwen4-35B-A3B"
    char     quant_desc[32];          // e.g. "Q4_g64 Metal"
    uint32_t capabilities;            // LomCapabilityFlags bitmask
    double   active_bytes_per_tok_gb; // Active weight/state traffic per decoded token (GB)

    // Current/last turn metrics
    double   ttft_ms;
    double   prefill_tps;
    double   decode_wall_tps;
    double   decode_gpu_tps;
    double   host_overhead_pct;
    double   eff_bw_gbs;
    double   pct_hw_ceiling;          // % of raw Apple Silicon DRAM ceiling (356.23 GB/s ref)
    int32_t  cache_hit_tokens;
    int32_t  prefilled_tokens;
    int32_t  generated_tokens;
    int32_t  seq_pos;
    int32_t  max_seq;
    int32_t  cpu_fallbacks;
    int32_t  mtp_accepted;
    int32_t  mtp_drafted;
    double   gpu_alloc_gb;
    double   gpu_max_gb;
    int32_t  generation_id;           // increments per turn
    int32_t  is_thinking;             // 1 while inside <think>...</think>
    double   thinking_sec;
    int32_t  thinking_tokens;
    int32_t  vision_available;        // 1 if native vision weights exist for loaded model
    int32_t  encoding_images;         // >0 while encoding N images on Metal GPU
    double   vision_encode_ms;        // vision encode latency (ms) on current/last turn
} LomLiveTelemetry;

typedef struct {
    int32_t        message_index; // index into messages[] this image belongs to
    const uint8_t* rgb_data;      // tightly packed RGB888 [height, width, 3]
    int32_t        width;
    int32_t        height;
    int32_t        max_pixels;    // 0 => backend default
    const char*    cache_key;     // unique stable key (e.g. "<uuid>:p0:786432")
} LomAttachImageC;

typedef struct {
    int32_t  max_new_tokens;
    float    temperature;
    float    top_p;
    int32_t  top_k;
    uint64_t seed;
    int32_t  mtp_k;                // speculative decoding: -1 = auto (on when a draft model is loaded), 0 = off, 1..3 = level
    int32_t  preserve_thinking;
    char     reasoning_effort[16]; // "off", "low", "high", "xhigh"
} LomGenParams;

// Token batch drained by the UI thread from the lock-free SPSC ring buffer
typedef struct {
    int32_t  generation_id;
    int32_t  finished;            // 1 if generation completed (or cancelled)
    int32_t  cancelled;           // 1 if stopped by user cancel
    int32_t  tokens_drained;
    char*    thinking_utf8;       // newly decoded thinking text (caller frees with lom_runner_free_drain)
    size_t   thinking_len;
    char*    content_utf8;        // newly decoded response content (caller frees with lom_runner_free_drain)
    size_t   content_len;
    int32_t* raw_tokens;          // exact non-stop token IDs drained (for 100% prefix cache hit)
    int32_t  n_raw_tokens;
} LomDrainBatch;

LomSessionRunner* lom_runner_create(void);
void              lom_runner_destroy(LomSessionRunner* r);

// Asynchronous model load (runs on dedicated P-core pthread; UI stays 100% responsive!).
// arch may be NULL or "" to auto-detect from model_dir/manifest.json.
void lom_runner_load_async(
    LomSessionRunner* r,
    const char* arch,
    const char* model_dir,
    const char* tokenizer_dir,
    const char* shader_path,
    const char* cache_dir,
    int32_t max_seq_len,
    int32_t warm_weights
);

// Asynchronous chat generation (returns generation_id > 0, or -1 if busy/not ready).
// Automatically uses exact multi-turn KV / recurrent state prefix caching!
int32_t lom_runner_generate_async(
    LomSessionRunner* r,
    const LomChatMessageC* messages,
    int32_t n_messages,
    const LomGenParams* params
);

// Multimodal chat generation (images attached to user messages via message_index).
// Lazily loads native Metal Vision Encoder on first image/PDF and caches embeddings + KV prefix!
int32_t lom_runner_generate_async_mm(
    LomSessionRunner* r,
    const LomChatMessageC* messages,
    int32_t n_messages,
    const LomAttachImageC* images,
    int32_t n_images,
    const LomGenParams* params
);

// Returns 1 if native vision weights are available for the currently loaded model.
int lom_runner_vision_available(LomSessionRunner* r);

// Instant zero-latency GPU + CPU cancellation (atomic store, safe from Main Thread!)
void lom_runner_cancel(LomSessionRunner* r);

// Reset live KV / recurrent state (e.g., on Clear / New Chat)
void lom_runner_reset_async(LomSessionRunner* r);

// Run built-in hardware limit benchmark asynchronously (populates out_bench when state returns to READY)
void lom_runner_benchmark_async(LomSessionRunner* r, int32_t n_warmup, int32_t n_iters);
int  lom_runner_get_last_bench(LomSessionRunner* r, LomBenchResult* out_bench);

// Lock-free drain of newly generated tokens (called from UI timer at 30Hz — ZERO contention with GPU!)
void lom_runner_drain(LomSessionRunner* r, LomDrainBatch* out_batch);
void lom_runner_free_drain(LomDrainBatch* batch);

// Snapshot current live telemetry (non-blocking!)
void lom_runner_get_telemetry(LomSessionRunner* r, LomLiveTelemetry* out_tel);

// ============================================================================
// In-Process Local API Server Integration (Claude Code / Codex Harnesses)
// Shares the active Metal engine & KV prefix cache with ZERO double-loading!
// ============================================================================

typedef struct {
    char    arch[32];
    char    display_name[64];
    int32_t max_seq;
    int32_t bos_id;
    int32_t eos_id;
    int32_t eot_id;
    int32_t im_start_id;
    int32_t eom_id;
    int32_t message_id;
    int32_t think_start_id;
    int32_t think_end_id;
    int32_t tool_call_open_id;
    int32_t tool_call_close_id;
    int32_t ready;
} LomRunnerModelMeta;

typedef void (*LomApiTokenCallback)(
    int32_t token_id,
    const char* piece_utf8,
    size_t piece_len,
    int32_t is_special,
    void* ctx
);

typedef struct {
    int32_t input_tokens;
    int32_t output_tokens;
    int32_t cache_hit_tokens;
    int32_t stopped_by_cancel;
    int32_t stop_token_id;
    int32_t error_code;     // 0 = ok, -1 = not ready/cancelled, -2 = context overflow
    char    error_msg[256];
} LomApiResultC;

// Non-blocking snapshot of active model architecture & special token IDs.
void lom_runner_get_model_meta(LomSessionRunner* r, LomRunnerModelMeta* out_meta);

// Thread-safe exact prompt token count using active tokenizer (returns >= 0, or -1 if unloaded).
int32_t lom_runner_count_tokens(
    LomSessionRunner* r,
    const LomApiMessageC* messages,
    int32_t n_messages,
    const LomToolDefC* tools,
    int32_t n_tools,
    const char* reasoning_effort
);

// Blocking streaming completion routed to the dedicated P-core inference thread.
// Safe to invoke from HTTP server background threads; serializes cleanly with Direct Chat.
int lom_runner_api_complete(
    LomSessionRunner* r,
    const LomApiMessageC* messages,
    int32_t n_messages,
    const LomToolDefC* tools,
    int32_t n_tools,
    const LomAttachImageC* images,
    int32_t n_images,
    const LomGenParams* params,
    LomApiTokenCallback token_cb,
    void* token_ctx,
    LomApiResultC* out_result
);

#ifdef __cplusplus
}
#endif

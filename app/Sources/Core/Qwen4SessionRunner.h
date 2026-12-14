#pragma once
#include <stdint.h>
#include <stddef.h>
#include "Qwen4Tokenizer.h"
#include "../../../engine/qwen4_api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Qwen4SessionRunner Qwen4SessionRunner;

typedef enum {
    QWEN4_RUNNER_UNLOADED = 0,
    QWEN4_RUNNER_LOADING  = 1,
    QWEN4_RUNNER_READY    = 2,
    QWEN4_RUNNER_PREFILL  = 3,
    QWEN4_RUNNER_DECODING = 4,
    QWEN4_RUNNER_BENCH    = 5,
    QWEN4_RUNNER_ERROR    = 6
} Qwen4RunnerState;

typedef struct {
    int32_t  state;              // Qwen4RunnerState
    float    load_progress;      // 0.0 .. 1.0
    char     load_stage[128];
    char     error_msg[256];
    char     device_name[128];
    char     model_dir[512];

    // Current/last turn metrics
    double   ttft_ms;
    double   prefill_tps;
    double   decode_wall_tps;
    double   decode_gpu_tps;
    double   host_overhead_pct;
    double   eff_bw_gbs;
    double   pct_hw_ceiling;     // % of 356.23 GB/s M1 Max raw DRAM ceiling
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
    int32_t  generation_id;      // increments per turn
    int32_t  is_thinking;        // 1 while inside <think>...</think>
    double   thinking_sec;
    int32_t  thinking_tokens;
    int32_t  vision_available;   // 1 if qwen4_vision.bin is found/loaded for current model
    int32_t  encoding_images;    // >0 while encoding N images on Metal ViT
    double   vision_encode_ms;   // vision encode latency (ms) on current/last turn
} Qwen4LiveTelemetry;

typedef struct {
    int32_t        message_index; // index into messages[] this image belongs to
    const uint8_t* rgb_data;      // tightly packed RGB888 [height, width, 3]
    int32_t        width;
    int32_t        height;
    int32_t        max_pixels;    // 0 => default (786432)
    const char*    cache_key;     // unique stable key (e.g. "<uuid>:p0:786432")
} Qwen4AttachImageC;

typedef struct {
    int32_t  max_new_tokens;
    float    temperature;
    float    top_p;
    int32_t  top_k;
    uint64_t seed;
    int32_t  mtp_k;
    int32_t  preserve_thinking;
    char     reasoning_effort[16]; // "off", "low", "high", "xhigh"
} Qwen4GenParams;

// Token batch drained by the UI thread from the lock-free SPSC ring buffer!
typedef struct {
    int32_t  generation_id;
    int32_t  finished;            // 1 if generation completed (or cancelled)
    int32_t  cancelled;           // 1 if stopped by user cancel
    int32_t  tokens_drained;
    char*    thinking_utf8;       // newly decoded thinking text (caller frees with qwen4_runner_free_drain)
    size_t   thinking_len;
    char*    content_utf8;        // newly decoded response content (caller frees with qwen4_runner_free_drain)
    size_t   content_len;
    int32_t* raw_tokens;          // exact non-stop token IDs drained (for 100% prefix cache hit on next turn!)
    int32_t  n_raw_tokens;
} Qwen4DrainBatch;

Qwen4SessionRunner* qwen4_runner_create(void);
void                qwen4_runner_destroy(Qwen4SessionRunner* r);

// Asynchronous model load (runs on dedicated P-core pthread; UI stays 100% responsive!)
void qwen4_runner_load_async(
    Qwen4SessionRunner* r,
    const char* model_dir,
    const char* tokenizer_dir,
    const char* shader_path,
    const char* cache_dir,
    int32_t max_seq_len,
    int32_t warm_weights
);

// Asynchronous chat generation (returns generation_id > 0, or -1 if busy/not ready).
// Automatically uses exact multi-turn KV/DeltaNet prefix caching!
int32_t qwen4_runner_generate_async(
    Qwen4SessionRunner* r,
    const Qwen4ChatMessageC* messages,
    int32_t n_messages,
    const Qwen4GenParams* params
);

// Multimodal chat generation (images attached to user messages via message_index).
// Lazily loads native Metal ViT on first image/PDF and caches encoded embeddings + KV prefix!
int32_t qwen4_runner_generate_async_mm(
    Qwen4SessionRunner* r,
    const Qwen4ChatMessageC* messages,
    int32_t n_messages,
    const Qwen4AttachImageC* images,
    int32_t n_images,
    const Qwen4GenParams* params
);

// Returns 1 if native vision encoder binary (qwen4_vision.bin) is available for the loaded model.
int qwen4_runner_vision_available(Qwen4SessionRunner* r);

// Instant zero-latency GPU + CPU cancellation (atomic store, safe from Main Thread!)
void qwen4_runner_cancel(Qwen4SessionRunner* r);

// Reset live KV/DeltaNet state (e.g., on Clear / New Chat)
void qwen4_runner_reset_async(Qwen4SessionRunner* r);

// Run built-in hardware limit benchmark asynchronously (populates out_bench when state returns to READY)
void qwen4_runner_benchmark_async(Qwen4SessionRunner* r, int32_t n_warmup, int32_t n_iters);
int  qwen4_runner_get_last_bench(Qwen4SessionRunner* r, Qwen4BenchResult* out_bench);

// Lock-free drain of newly generated tokens (called from UI timer at 30Hz — ZERO contention with GPU!)
void qwen4_runner_drain(Qwen4SessionRunner* r, Qwen4DrainBatch* out_batch);
void qwen4_runner_free_drain(Qwen4DrainBatch* batch);

// Snapshot current live telemetry (non-blocking!)
void qwen4_runner_get_telemetry(Qwen4SessionRunner* r, Qwen4LiveTelemetry* out_tel);

#ifdef __cplusplus
}
#endif

#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Qwen4Engine Qwen4Engine;

typedef struct {
    double prefill_sec;
    double decode_sec;
    int    prefill_tokens;
    int    decode_tokens;
    int    mtp_rounds;
    int    mtp_drafted;
    int    mtp_accepted;
} Qwen4GenStats;

Qwen4Engine* qwen4_create(const char* model_dir, const char* shader_path, int max_seq_len);
void         qwen4_destroy(Qwen4Engine* eng);
void         qwen4_reset(Qwen4Engine* eng);

const float* qwen4_prefill(Qwen4Engine* eng, const int* tokens, int n_tokens);
const float* qwen4_decode_one(Qwen4Engine* eng, int token_id);

int qwen4_generate(
    Qwen4Engine* eng,
    const int* prompt_tokens, int n_prompt,
    int max_new_tokens,
    float temperature, float top_p, int top_k, uint64_t seed,
    int mtp_k,
    const int* stop_ids, int n_stop_ids,
    int* out_tokens,
    Qwen4GenStats* stats
);

// Layer-by-layer debug verification (copies last token of layer 0,1,3,39, final_h, logits, and optional mtp_logits)
void qwen4_debug_step(
    Qwen4Engine* eng,
    const int* tokens, int n_tokens,
    float* out_l0, float* out_l1, float* out_l3, float* out_l39,
    float* out_final_h, float* out_logits
);

// Extract exact Layer-39 MLP inputs & routed/shared MoE outputs for a chunk (2 <= n_tokens <= 512).
// Advances eng->seq_pos by n_tokens just like qwen4_prefill().
void qwen4_extract_l39_tail(
    Qwen4Engine* eng,
    const int* tokens, int n_tokens,
    float* out_H_post_attn,
    float* out_mlp_mixed,
    float* out_mlp_inj_w,
    float* out_routed_out,
    float* out_shared_out,
    float* out_final_h
);

// Run 1 MTP step from current main model's last pre_mixer_h and token_ids[0..n-1] at pos_start
const float* qwen4_debug_mtp(
    Qwen4Engine* eng,
    const int* tokens, int n_tokens, int pos_start
);

// Snapshot/restore full recurrent + KV + PLE state (slot 0..3)
int qwen4_save_state(Qwen4Engine* eng, int slot);
int qwen4_restore_state(Qwen4Engine* eng, int slot);
int qwen4_clear_state_slot(Qwen4Engine* eng, int slot);

// Extended zero-overhead streaming & native app APIs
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
} Qwen4StreamStats;

typedef void (*Qwen4ProgressCallback)(float progress, const char* stage, void* ctx);
typedef void (*Qwen4TokenCallback)(int token_id, double elapsed_sec, int is_first, void* ctx);

Qwen4Engine* qwen4_create_ex(
    const char* model_dir,
    const char* shader_path,
    int max_seq_len,
    const char* cache_dir,
    int warm_weights,
    Qwen4ProgressCallback progress_cb,
    void* progress_ctx
);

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
);

void     qwen4_request_cancel(Qwen4Engine* eng);
void     qwen4_clear_cancel(Qwen4Engine* eng);

int      qwen4_get_seq_pos(Qwen4Engine* eng);
int      qwen4_get_max_seq(Qwen4Engine* eng);
uint64_t qwen4_get_gpu_allocated_bytes(Qwen4Engine* eng);
uint64_t qwen4_get_gpu_recommended_max_bytes(Qwen4Engine* eng);
void     qwen4_get_device_name(Qwen4Engine* eng, char* out_buf, int buf_size);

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
} Qwen4BenchResult;

void qwen4_run_quick_bench(Qwen4Engine* eng, int n_warmup, int n_iters, Qwen4BenchResult* out_res);

// Profiling helper: run N decode tokens and print per-component GPU breakdown
void qwen4_benchmark_decode(Qwen4Engine* eng, int n_warmup, int n_iters);
void qwen4_profile_breakdown(Qwen4Engine* eng, int n_iters);
void qwen4_profile_detailed(Qwen4Engine* eng);

#ifdef __cplusplus
}
#endif

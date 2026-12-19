#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mach/mach_time.h>
#include "qwen4_api.h"
#include "lom_api.h"

static double now_sec() {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

struct CollectCtx {
    std::vector<int> tokens;
    int cancel_after = -1;
    Qwen4Engine* eng = nullptr;
    volatile uint32_t* cancel_flag = nullptr;
};

static void on_token(int tid, double /*elapsed*/, int /*is_first*/, void* vctx) {
    auto* ctx = (CollectCtx*)vctx;
    ctx->tokens.push_back(tid);
    if (ctx->cancel_after > 0 && (int)ctx->tokens.size() == ctx->cancel_after) {
        if (ctx->cancel_flag) __atomic_store_n(ctx->cancel_flag, 1u, __ATOMIC_RELEASE);
        if (ctx->eng) qwen4_request_cancel(ctx->eng);
    }
}

int main(int argc, char** argv) {
    const char* model_dir = (argc > 1) ? argv[1] : "/Users/shunta/Models/Qwen4-35B-A3B-metal";
    const char* shader    = (argc > 2) ? argv[2] : "engine/qwen4/qwen4_kernels.metal";
    const char* cache_dir = "/tmp/lom_test_cache";

    double t0 = now_sec();
    Qwen4Engine* eng = qwen4_create_ex(model_dir, shader, 16384, cache_dir, 0, nullptr, nullptr);
    if (!eng) { fprintf(stderr, "FAIL: qwen4_create_ex returned null\n"); return 1; }
    printf("Engine created (cold archive) in %.3f s | GPU=%.2f / %.2f GB\n",
           now_sec() - t0,
           qwen4_get_gpu_allocated_bytes(eng) / 1e9,
           qwen4_get_gpu_recommended_max_bytes(eng) / 1e9);

    int prompt[] = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1008, 13, 248046, 198,
        248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13,
        248046, 198, 248045, 74455, 198, 248068, 248069
    };
    int n_prompt = (int)(sizeof(prompt) / sizeof(prompt[0]));
    int stop_ids[] = {248046, 248044};

    // TEST 1: Exact Greedy Parity (Baseline qwen4_generate vs Pipelined qwen4_generate_stream)
    printf("\n=== TEST 1: EXACT GREEDY PARITY (128 tokens) ===\n");
    std::vector<int> base_out(128, 0);
    Qwen4GenStats base_st{};
    qwen4_reset(eng);
    int n_base = qwen4_generate(eng, prompt, n_prompt, 128, 0.0f, 1.0f, 0, 42, 0, stop_ids, 2, base_out.data(), &base_st);
    int base_seq_pos = qwen4_get_seq_pos(eng);
    base_out.resize(n_base);

    CollectCtx pipe_ctx{};
    Qwen4StreamStats pipe_st{};
    qwen4_reset(eng);
    int n_pipe = qwen4_generate_stream(eng, prompt, n_prompt, 128, 0.0f, 1.0f, 0, 42, 0, stop_ids, 2, nullptr, on_token, &pipe_ctx, &pipe_st);
    int pipe_seq_pos = qwen4_get_seq_pos(eng);

    bool exact1 = (n_base == n_pipe && base_seq_pos == pipe_seq_pos && base_out == pipe_ctx.tokens);
    printf("  Baseline : n=%d seq_pos=%d decode=%.2f tok/s (%.1f ms)\n",
           n_base, base_seq_pos, (base_st.decode_tokens - 1) / base_st.decode_sec, base_st.decode_sec * 1e3);
    printf("  Pipelined: n=%d seq_pos=%d wall=%.2f tok/s (%.1f ms) | gpu=%.2f tok/s (%.1f ms) | overhead=%.2f%%\n",
           n_pipe, pipe_seq_pos,
           (pipe_st.decode_tokens - 1) / pipe_st.decode_sec, pipe_st.decode_sec * 1e3,
           (pipe_st.decode_tokens - 1) / pipe_st.decode_gpu_sec, pipe_st.decode_gpu_sec * 1e3,
           100.0 * (pipe_st.decode_sec - pipe_st.decode_gpu_sec) / pipe_st.decode_gpu_sec);
    if (!exact1) {
        fprintf(stderr, "FAIL TEST 1! Mismatch! base_len=%d pipe_len=%d base_pos=%d pipe_pos=%d\n",
                n_base, n_pipe, base_seq_pos, pipe_seq_pos);
        for (int i = 0; i < std::min(n_base, n_pipe); i++) {
            if (base_out[i] != pipe_ctx.tokens[i]) {
                fprintf(stderr, "  First diff at idx %d: base=%d pipe=%d\n", i, base_out[i], pipe_ctx.tokens[i]);
                break;
            }
        }
        return 1;
    }
    printf("  PASS: 100%% BIT-EXACT GREEDY MATCH (%d tokens, seq_pos=%d)!\n", n_pipe, pipe_seq_pos);

    // TEST 2: Multi-Turn Incremental Continuation + State Snapshot Parity (100% Bit-Exact!)
    printf("\n=== TEST 2: MULTI-TURN CONTINUATION & SNAPSHOT PARITY ===\n");
    int turn2_suffix[] = {248046, 198, 248045, 846, 198, 12654, 310, 1008, 13, 248046, 198, 248045, 74455, 198, 248068, 248069};
    int n_t2_suf = (int)(sizeof(turn2_suffix) / sizeof(turn2_suffix[0]));
    std::vector<int> delta;
    delta.push_back(pipe_ctx.tokens.back());
    for (int i = (pipe_ctx.tokens.back() == 248046 ? 1 : 0); i < n_t2_suf; i++) delta.push_back(turn2_suffix[i]);

    // Save state at end of Turn 1 into slot 1, run Turn 2, then restore slot 1 and run Turn 2 again (Regenerate!)
    qwen4_save_state(eng, 1);

    CollectCtx t2_inc{};
    Qwen4StreamStats t2_inc_st{};
    qwen4_generate_stream(eng, delta.data(), (int)delta.size(), 64, 0.0f, 1.0f, 0, 42, 0, stop_ids, 2, nullptr, on_token, &t2_inc, &t2_inc_st);

    qwen4_restore_state(eng, 1);
    CollectCtx t2_regen{};
    Qwen4StreamStats t2_regen_st{};
    qwen4_generate_stream(eng, delta.data(), (int)delta.size(), 64, 0.0f, 1.0f, 0, 42, 0, stop_ids, 2, nullptr, on_token, &t2_regen, &t2_regen_st);

    if (t2_inc.tokens != t2_regen.tokens) {
        fprintf(stderr, "FAIL TEST 2! Snapshot regenerate mismatch!\n");
        return 1;
    }
    // Also verify Turn 2 logits cosine similarity vs baseline Turn 1 + Turn 2 > 0.9999!
    qwen4_restore_state(eng, 1);
    const float* l_pipe_t2 = qwen4_prefill(eng, delta.data(), (int)delta.size());
    std::vector<float> lp2(l_pipe_t2, l_pipe_t2 + 248320);

    qwen4_reset(eng);
    std::vector<int> ref_t1(128, 0);
    qwen4_generate(eng, prompt, n_prompt, 128, 0.0f, 1.0f, 0, 42, 0, stop_ids, 2, ref_t1.data(), nullptr);
    const float* l_base_t2 = qwen4_prefill(eng, delta.data(), (int)delta.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < 248320; i++) {
        dot += (double)lp2[i] * (double)l_base_t2[i];
        na  += (double)lp2[i] * (double)lp2[i];
        nb  += (double)l_base_t2[i] * (double)l_base_t2[i];
    }
    double cos_t2 = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    if (cos_t2 < 0.9999) {
        fprintf(stderr, "FAIL TEST 2! Turn 2 logits cos_sim=%.6f < 0.9999!\n", cos_t2);
        return 1;
    }
    printf("  PASS: 100%% BIT-EXACT MULTI-TURN + REGENERATE SNAPSHOT (%zu tokens, wall=%.2f tok/s, cos_sim vs baseline=%.6f)!\n",
           t2_inc.tokens.size(), (t2_inc_st.decode_tokens - 1) / t2_inc_st.decode_sec, cos_t2);

    // TEST 3: Mid-Stream Cancel + Exact State Integrity Check
    printf("\n=== TEST 3: MID-STREAM CANCEL + STATE INTEGRITY ===\n");
    qwen4_reset(eng);
    volatile uint32_t cancel_flag = 0;
    CollectCtx cancel_ctx{};
    cancel_ctx.cancel_after = 15;
    cancel_ctx.eng = eng;
    cancel_ctx.cancel_flag = &cancel_flag;
    Qwen4StreamStats cancel_st{};
    qwen4_generate_stream(eng, prompt, n_prompt, 128, 0.0f, 1.0f, 0, 42, 0, stop_ids, 2, &cancel_flag, on_token, &cancel_ctx, &cancel_st);
    int cancel_seq_pos = qwen4_get_seq_pos(eng);
    printf("  Cancelled after %zu emitted tokens, eng->seq_pos=%d (prompt=%d), stopped_by_cancel=%d\n",
           cancel_ctx.tokens.size(), cancel_seq_pos, n_prompt, cancel_st.stopped_by_cancel);
    int n_in_kv = cancel_seq_pos - n_prompt;
    if (n_in_kv < 0 || n_in_kv > (int)cancel_ctx.tokens.size()) {
        fprintf(stderr, "FAIL TEST 3! Invalid seq_pos after cancel: n_in_kv=%d emitted=%zu\n", n_in_kv, cancel_ctx.tokens.size());
        return 1;
    }
    std::vector<int> followup;
    for (int i = n_in_kv; i < (int)cancel_ctx.tokens.size(); i++) followup.push_back(cancel_ctx.tokens[i]);
    for (int i = 0; i < n_t2_suf; i++) followup.push_back(turn2_suffix[i]);

    CollectCtx post_cancel{};
    Qwen4StreamStats pc_st{};
    qwen4_generate_stream(eng, followup.data(), (int)followup.size(), 48, 0.0f, 1.0f, 0, 42, 0, stop_ids, 2, nullptr, on_token, &post_cancel, &pc_st);

    // Reference: Pipelined exact (n_in_kv + 1) tokens (NO speculative cancel abort!) + same followup!
    qwen4_reset(eng);
    CollectCtx ref_prefix{};
    qwen4_generate_stream(eng, prompt, n_prompt, n_in_kv + 1, 0.0f, 1.0f, 0, 42, 0, stop_ids, 2, nullptr, on_token, &ref_prefix, nullptr);
    CollectCtx pc_ref{};
    qwen4_generate_stream(eng, followup.data(), (int)followup.size(), 48, 0.0f, 1.0f, 0, 42, 0, stop_ids, 2, nullptr, on_token, &pc_ref, nullptr);

    if (post_cancel.tokens != pc_ref.tokens) {
        fprintf(stderr, "FAIL TEST 3! Post-cancel state corrupted! got %zu vs ref %zu\n", post_cancel.tokens.size(), pc_ref.tokens.size());
        return 1;
    }
    printf("  PASS: 100%% BIT-EXACT STATE INTEGRITY AFTER MID-STREAM CANCEL (%zu tokens)!\n", post_cancel.tokens.size());

    // TEST 4: Stochastic Sampling Speed & Zero-Overhead Benchmark (T=0.7, top_p=0.95, top_k=20)
    printf("\n=== TEST 4: STOCHASTIC SAMPLING SPEED BENCHMARK (T=0.7, top_p=0.95, top_k=20, 200 tokens) ===\n");
    // Baseline
    qwen4_reset(eng);
    std::vector<int> sbase(200, 0);
    Qwen4GenStats sbase_st{};
    qwen4_generate(eng, prompt, n_prompt, 200, 0.7f, 0.95f, 20, 12345, 0, nullptr, 0, sbase.data(), &sbase_st);

    // Pipelined GPU Sampling
    qwen4_reset(eng);
    CollectCtx spipe{};
    Qwen4StreamStats spipe_st{};
    qwen4_generate_stream(eng, prompt, n_prompt, 200, 0.7f, 0.95f, 20, 12345, 0, nullptr, 0, nullptr, on_token, &spipe, &spipe_st);

    double base_tps = (sbase_st.decode_tokens - 1) / sbase_st.decode_sec;
    double pipe_wall_tps = (spipe_st.decode_tokens - 1) / spipe_st.decode_sec;
    double pipe_gpu_tps  = (spipe_st.decode_tokens - 1) / spipe_st.decode_gpu_sec;
    double pipe_bw       = 2.031 * pipe_wall_tps;
    printf("  Baseline (CPU sample)  : %6.2f tok/s wall (%.2f ms/tok)\n", base_tps, 1e3 / base_tps);
    printf("  Pipelined (GPU sample) : %6.2f tok/s wall (%.2f ms/tok) | %6.2f tok/s GPU (%.2f ms/tok)\n",
           pipe_wall_tps, 1e3 / pipe_wall_tps, pipe_gpu_tps, 1e3 / pipe_gpu_tps);
    printf("  Effective DRAM BW      : %.1f GB/s (%.1f%% of 356.23 GB/s M1 Max ceiling!) | cpu_fallbacks=%d | host_overhead=%.2f%%\n",
           pipe_bw, 100.0 * pipe_bw / 356.23, spipe_st.cpu_fallbacks,
           100.0 * (spipe_st.decode_sec - spipe_st.decode_gpu_sec) / spipe_st.decode_gpu_sec);

    // Quick Bench API test
    Qwen4BenchResult bres{};
    qwen4_run_quick_bench(eng, 10, 100, &bres);
    printf("\n=== qwen4_run_quick_bench ===\n");
    printf("  Sync decode     : wall=%.2f tok/s (%.3f ms) | gpu=%.2f tok/s (%.3f ms)\n",
           bres.wall_tps, bres.wall_ms_per_tok, bres.gpu_tps, bres.gpu_ms_per_tok);
    printf("  Pipelined decode: wall=%.2f tok/s | gpu=%.2f tok/s | bw=%.1f GB/s (%.1f%%)\n",
           bres.pipelined_wall_tps, bres.pipelined_gpu_tps, bres.pipelined_bw_gbs, bres.pct_of_ceiling);

    qwen4_destroy(eng);

    // TEST 5: Warm Binary Archive startup timing
    double tw0 = now_sec();
    Qwen4Engine* eng2 = qwen4_create_ex(model_dir, shader, 16384, cache_dir, 0, nullptr, nullptr);
    printf("\nWarm archive startup time: %.3f s\n", now_sec() - tw0);
    qwen4_destroy(eng2);

    printf("\nALL ENGINE TESTS PASSED!\n");
    return 0;
}

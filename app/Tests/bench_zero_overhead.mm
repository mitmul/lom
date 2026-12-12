// Head-to-head Zero-Overhead Benchmark:
// Compares (1) Original Baseline Engine, (2) 2-Deep GPU-Pipelined Stream Engine,
// and (3) Full Native Qwen4SessionRunner (Tiktoken + P-Core pthread + Lock-Free SPSC Ring + 30Hz UI drain)
#import <Foundation/Foundation.h>
#include "qwen4_api.h"
#include "Qwen4Tokenizer.h"
#include "Qwen4SessionRunner.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static const char* kModelDir  = "/Users/shunta/Models/Qwen4-35B-A3B-metal";
static const char* kTokDir    = "/Users/shunta/Models/Qwen--Qwen4-35B-A3B";
static const char* kShader    = "engine/qwen4_kernels.metal";
static const char* kCacheDir  = "/tmp/qwen4_bench_cache";

static void noop_cb(int, double, int, void*) {}

int main(int argc, char** argv) {
    @autoreleasepool {
        const char* model_dir = (argc > 1) ? argv[1] : kModelDir;
        const int max_new = 160;
        const float temp = 0.7f, top_p = 0.95f;
        const int top_k = 20;
        const uint64_t seed = 42;
        const double kBytesPerTokGB = 2.031;
        const double kCeilingGBs    = 356.23;

        printf("==================================================================================\n");
        printf("  Qwen4-35B-A3B Zero-Overhead Hardware Limit Benchmark\n");
        printf("==================================================================================\n");

        // --- Stage A: Engine Head-to-Head (Baseline vs Pipelined Stream) ---
        Qwen4Tokenizer* tok = qwen4_tok_create(kTokDir);
        if (!tok) { fprintf(stderr, "Failed to load tokenizer\n"); return 1; }

        int32_t stop_ids[2] = { qwen4_tok_eos_id(tok), qwen4_tok_eot_id(tok) };
        Qwen4ChatMessageC msg1[1] = {
            {"user", "Apple SiliconのUnified MemoryがLLM推論で高速な理由を3点にまとめて簡潔に解説してください。", nullptr, nullptr, 0, 0}
        };
        int32_t* prompt_ids = nullptr;
        int32_t n_prompt = qwen4_tok_apply_chat_template(tok, msg1, 1, "off", 1, 1, &prompt_ids);

        double t_load0 = now_sec();
        Qwen4Engine* eng = qwen4_create_ex(model_dir, kShader, 16384, kCacheDir, 1, nullptr, nullptr);
        double t_load = now_sec() - t_load0;
        if (!eng) { fprintf(stderr, "Failed to load engine\n"); return 1; }

        char dev_name[128] = {0};
        qwen4_get_device_name(eng, dev_name, sizeof(dev_name));
        double alloc_gb = (double)qwen4_get_gpu_allocated_bytes(eng) / 1e9;
        double max_gb   = (double)qwen4_get_gpu_recommended_max_bytes(eng) / 1e9;
        printf("Device: %s | Alloc: %.2f / %.2f GB | Warm Load: %.2fs | Prompt: %d tok\n\n",
               dev_name, alloc_gb, max_gb, t_load, n_prompt);

        // 1) Original baseline qwen4_generate (CPU sampling, sequential CB)
        qwen4_reset(eng);
        std::vector<int> out_base(max_new);
        Qwen4GenStats gs_base{};
        qwen4_generate(eng, prompt_ids, n_prompt, max_new, temp, top_p, top_k, seed, 0,
                       stop_ids, 2, out_base.data(), &gs_base);
        double base_wall_tps = (gs_base.decode_sec > 0) ? (double)gs_base.decode_tokens / gs_base.decode_sec : 0.0;

        // 2) Upgraded 2-deep GPU-pipelined qwen4_generate_stream (greedy T=0)
        qwen4_reset(eng);
        Qwen4StreamStats st_greedy{};
        qwen4_generate_stream(eng, prompt_ids, n_prompt, max_new, 0.0f, 1.0f, 0, seed, 0,
                              stop_ids, 2, nullptr, noop_cb, nullptr, &st_greedy);

        // 3) Upgraded 2-deep GPU-pipelined qwen4_generate_stream (stochastic T=0.7, top_p=0.95, top_k=20)
        qwen4_reset(eng);
        Qwen4StreamStats st_stoch{};
        qwen4_generate_stream(eng, prompt_ids, n_prompt, max_new, temp, top_p, top_k, seed, 0,
                              stop_ids, 2, nullptr, noop_cb, nullptr, &st_stoch);

        // 4) Built-in hardware benchmark
        Qwen4BenchResult qb{};
        qwen4_run_quick_bench(eng, 16, 100, &qb);

        qwen4_tok_free_ids(prompt_ids);
        qwen4_destroy(eng);
        qwen4_tok_destroy(tok);

        // --- Stage B: Full Native Qwen4SessionRunner (P-Core pthread + Lock-Free Ring + 30Hz Drain) ---
        Qwen4SessionRunner* runner = qwen4_runner_create();
        qwen4_runner_load_async(runner, model_dir, kTokDir, kShader, kCacheDir, 16384, 1);
        while (true) {
            Qwen4LiveTelemetry lt{};
            qwen4_runner_get_telemetry(runner, &lt);
            if (lt.state == QWEN4_RUNNER_READY) break;
            if (lt.state == QWEN4_RUNNER_ERROR) {
                fprintf(stderr, "Runner error: %s\n", lt.error_msg);
                qwen4_runner_destroy(runner);
                return 1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }

        auto run_runner_turn = [&](const std::vector<Qwen4ChatMessageC>& msgs,
                                   std::string& out_text,
                                   std::vector<int32_t>& out_raw,
                                   Qwen4LiveTelemetry& out_tel) {
            Qwen4GenParams p{};
            p.max_new_tokens = max_new;
            p.temperature = temp;
            p.top_p = top_p;
            p.top_k = top_k;
            p.seed = seed;
            p.mtp_k = 0;
            p.preserve_thinking = 1;
            std::snprintf(p.reasoning_effort, sizeof(p.reasoning_effort), "off");
            int32_t gid = qwen4_runner_generate_async(runner, msgs.data(), (int32_t)msgs.size(), &p);
            out_text.clear();
            out_raw.clear();
            while (true) {
                std::this_thread::sleep_for(std::chrono::milliseconds(33)); // 30Hz UI drain simulation
                Qwen4DrainBatch b{};
                qwen4_runner_drain(runner, &b);
                if (b.generation_id == gid) {
                    if (b.content_utf8 && b.content_len > 0) out_text.append(b.content_utf8, b.content_len);
                    if (b.raw_tokens && b.n_raw_tokens > 0) out_raw.insert(out_raw.end(), b.raw_tokens, b.raw_tokens + b.n_raw_tokens);
                    bool done = (b.finished != 0);
                    qwen4_runner_free_drain(&b);
                    if (done) break;
                } else {
                    qwen4_runner_free_drain(&b);
                }
            }
            qwen4_runner_get_telemetry(runner, &out_tel);
        };

        // Turn 1 via Runner
        std::string t1_text;
        std::vector<int32_t> t1_raw;
        Qwen4LiveTelemetry tel_t1{};
        run_runner_turn({msg1[0]}, t1_text, t1_raw, tel_t1);

        // Turn 2 via Runner (live multi-turn prefix cache hit!)
        std::vector<Qwen4ChatMessageC> conv2 = {
            msg1[0],
            {"assistant", t1_text.c_str(), nullptr, t1_raw.data(), (int32_t)t1_raw.size(), 1},
            {"user", "その中でメモリ帯域幅が一番重要な理由を2文で教えてください。", nullptr, nullptr, 0, 0}
        };
        std::string t2_text;
        std::vector<int32_t> t2_raw;
        Qwen4LiveTelemetry tel_t2{};
        run_runner_turn(conv2, t2_text, t2_raw, tel_t2);

        qwen4_runner_destroy(runner);

        auto calc_tps = [](int toks, double sec) { return (toks > 0 && sec > 0) ? (double)toks / sec : 0.0; };
        auto calc_oh  = [](double wall_tps, double gpu_tps) {
            return (wall_tps > 0 && gpu_tps > 0) ? ((gpu_tps / wall_tps) - 1.0) * 100.0 : 0.0;
        };

        double gr_wall = calc_tps(st_greedy.decode_tokens, st_greedy.decode_sec);
        double gr_gpu  = calc_tps(st_greedy.decode_tokens, st_greedy.decode_gpu_sec);
        double st_wall = calc_tps(st_stoch.decode_tokens,  st_stoch.decode_sec);
        double st_gpu  = calc_tps(st_stoch.decode_tokens,  st_stoch.decode_gpu_sec);
        double qb_oh   = calc_oh(qb.pipelined_wall_tps, qb.pipelined_gpu_tps);

        printf("%-44s | %9s | %9s | %8s | %9s | %7s\n",
               "Configuration", "Wall t/s", "GPU t/s", "Overhead", "Eff BW", "Ceiling");
        printf("---------------------------------------------+-----------+-----------+----------+-----------+--------\n");
        printf("%-44s | %9.2f | %9s | %8s | %6.1f GB | %6.1f%%\n",
               "1. Baseline Engine (seq CB, CPU sample)",
               base_wall_tps, "-", "-", base_wall_tps * kBytesPerTokGB, (base_wall_tps * kBytesPerTokGB / kCeilingGBs) * 100.0);
        printf("%-44s | %9.2f | %9.2f | %7.2f%% | %6.1f GB | %6.1f%%\n",
               "2. Pipelined Engine (GPU Argmax, T=0)",
               gr_wall, gr_gpu, calc_oh(gr_wall, gr_gpu),
               gr_wall * kBytesPerTokGB, (gr_wall * kBytesPerTokGB / kCeilingGBs) * 100.0);
        printf("%-44s | %9.2f | %9.2f | %7.2f%% | %6.1f GB | %6.1f%%\n",
               "3. Pipelined Engine (GPU Top-K/P, T=0.7)",
               st_wall, st_gpu, calc_oh(st_wall, st_gpu),
               st_wall * kBytesPerTokGB, (st_wall * kBytesPerTokGB / kCeilingGBs) * 100.0);
        printf("%-44s | %9.2f | %9.2f | %7.2f%% | %6.1f GB | %6.1f%%\n",
               "4. Quick Bench (M=1 Pipelined 100 tok)",
               qb.pipelined_wall_tps, qb.pipelined_gpu_tps, qb_oh,
               qb.pipelined_bw_gbs, (qb.pipelined_bw_gbs / kCeilingGBs) * 100.0);
        printf("%-44s | %9.2f | %9.2f | %7.2f%% | %6.1f GB | %6.1f%%\n",
               "5. SessionRunner T1 (P-core+SPSC+30Hz)",
               tel_t1.decode_wall_tps, tel_t1.decode_gpu_tps, tel_t1.host_overhead_pct,
               tel_t1.eff_bw_gbs, tel_t1.pct_hw_ceiling);
        printf("%-44s | %9.2f | %9.2f | %7.2f%% | %6.1f GB | %6.1f%%\n",
               "6. SessionRunner T2 (Multi-Turn KV Hit)",
               tel_t2.decode_wall_tps, tel_t2.decode_gpu_tps, tel_t2.host_overhead_pct,
               tel_t2.eff_bw_gbs, tel_t2.pct_hw_ceiling);
        printf("---------------------------------------------+-----------+-----------+----------+-----------+--------\n");
        printf("Turn 1: TTFT=%.1f ms | prefilled=%d tok | gen=%d tok | cpu_fallbacks=%d\n",
               tel_t1.ttft_ms, tel_t1.prefilled_tokens, tel_t1.generated_tokens, st_stoch.cpu_fallbacks);
        printf("Turn 2: TTFT=%.1f ms | cache_hit=%d tok | prefilled=%d tok | gen=%d tok\n",
               tel_t2.ttft_ms, tel_t2.cache_hit_tokens, tel_t2.prefilled_tokens, tel_t2.generated_tokens);
        printf("==================================================================================\n");
        return 0;
    }
}

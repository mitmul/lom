#import <Foundation/Foundation.h>
#include "Qwen4SessionRunner.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <string>
#include <vector>

namespace {

static constexpr size_t kRingCap  = 16384; // power of 2
static constexpr size_t kRingMask = kRingCap - 1;

struct RingEntry {
    int32_t token_id;
    int32_t gen_id;
};

struct OwnedChatMessage {
    std::string role;
    std::string content;
    std::string reasoning;
    std::vector<int32_t> raw_tokens;
    int32_t generated_think_off = 0;
};

enum class CmdType {
    None = 0,
    Load,
    Generate,
    Reset,
    Benchmark,
    Shutdown
};

struct RunnerCmd {
    CmdType type = CmdType::None;
    // Load
    std::string model_dir;
    std::string tokenizer_dir;
    std::string shader_path;
    std::string cache_dir;
    int32_t max_seq_len = 16384;
    int32_t warm_weights = 1;
    // Generate
    int32_t gen_id = 0;
    std::vector<OwnedChatMessage> messages;
    Qwen4GenParams params{};
    // Benchmark
    int32_t bench_warmup = 10;
    int32_t bench_iters  = 100;
};

static size_t common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}

} // namespace

struct Qwen4SessionRunner {
    Qwen4Engine*    eng = nullptr;
    Qwen4Tokenizer* tok = nullptr;

    // Dedicated P-core worker thread
    pthread_t               worker{};
    bool                    worker_started = false;
    std::mutex              cmd_mtx;
    std::condition_variable cmd_cv;
    RunnerCmd               pending_cmd;
    bool                    has_cmd = false;

    // Lock-free SPSC token ring (Producer: inference P-core thread, Consumer: UI 30Hz timer)
    RingEntry             ring[kRingCap];
    std::atomic<uint64_t> ring_write{0};
    std::atomic<uint64_t> ring_read{0};
    std::atomic<int32_t>  active_gen_id{0};
    std::atomic<int32_t>  done_gen_id{0};
    std::atomic<int32_t>  done_cancelled{0};

    // UI-thread-only UTF-8 incremental decoders (touched exclusively inside qwen4_runner_drain!)
    Qwen4UTF8Stream* think_utf8 = nullptr;
    Qwen4UTF8Stream* content_utf8 = nullptr;
    int32_t          drain_gen_id = 0;
    bool             drain_in_thinking = false;
    std::atomic<int32_t> gen_starts_thinking{0};

    // Prefix cache state (touched only on worker thread)
    std::vector<int32_t> live_tokens;
    std::vector<int32_t> snap_tokens[4];
    bool                 snap_valid[4] = {false, false, false, false};

    // Cancellation flag (written from UI thread, read by worker + GPU)
    alignas(64) volatile uint32_t cancel_flag = 0;

    // Telemetry (protected by lightweight mutex for string/struct reads; hot counters mirrored atomically)
    std::mutex         tel_mtx;
    Qwen4LiveTelemetry tel{};
    std::atomic<int32_t>  hot_state{QWEN4_RUNNER_UNLOADED};
    std::atomic<int32_t>  hot_gen_tokens{0};
    std::atomic<int32_t>  hot_think_tokens{0};
    std::atomic<int32_t>  hot_is_thinking{0};
    std::atomic<uint64_t> hot_wall_tps_bits{0};
    std::atomic<uint64_t> hot_bw_bits{0};
    std::atomic<uint64_t> hot_think_sec_bits{0};
    std::atomic<int32_t>  hot_seq_pos{0};

    // Last hardware benchmark result
    std::mutex       bench_mtx;
    bool             has_bench = false;
    Qwen4BenchResult last_bench{};

    static uint64_t f64_to_bits(double v) {
        uint64_t u; memcpy(&u, &v, sizeof(u)); return u;
    }
    static double bits_to_f64(uint64_t u) {
        double v; memcpy(&v, &u, sizeof(v)); return v;
    }

    void set_state(Qwen4RunnerState s) {
        hot_state.store((int32_t)s, std::memory_order_release);
        std::lock_guard<std::mutex> lk(tel_mtx);
        tel.state = (int32_t)s;
    }

    void set_load_progress(float p, const char* stage) {
        std::lock_guard<std::mutex> lk(tel_mtx);
        tel.load_progress = p;
        snprintf(tel.load_stage, sizeof(tel.load_stage), "%s", stage ? stage : "");
    }

    void set_error(const char* msg) {
        hot_state.store(QWEN4_RUNNER_ERROR, std::memory_order_release);
        std::lock_guard<std::mutex> lk(tel_mtx);
        tel.state = QWEN4_RUNNER_ERROR;
        snprintf(tel.error_msg, sizeof(tel.error_msg), "%s", msg ? msg : "Unknown error");
    }

    void clear_snapshots() {
        live_tokens.clear();
        for (int s = 0; s < 4; s++) {
            snap_tokens[s].clear();
            snap_valid[s] = false;
            if (eng) qwen4_clear_state_slot(eng, s);
        }
    }

    void handle_load(const RunnerCmd& cmd) {
        @autoreleasepool {
            id<NSObject> activity = [[NSProcessInfo processInfo]
                beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical | NSActivityIdleSystemSleepDisabled)
                                  reason:@"Qwen4 Metal Model Loading"];
            set_state(QWEN4_RUNNER_LOADING);
            set_load_progress(0.01f, "Loading native Qwen4 BPE tokenizer...");

            // Destroy old instances cleanly
            clear_snapshots();
            if (eng) { qwen4_destroy(eng); eng = nullptr; }
            if (tok) { qwen4_tok_destroy(tok); tok = nullptr; }

            tok = qwen4_tok_create(cmd.tokenizer_dir.c_str());
            if (!tok) {
                set_error("Failed to load Qwen4 tokenizer (tiktoken.model / tokenizer_config.json)");
                [[NSProcessInfo processInfo] endActivity:activity];
                return;
            }

            auto prog_cb = [](float p, const char* stage, void* ctx) {
                auto* self = (Qwen4SessionRunner*)ctx;
                self->set_load_progress(p, stage);
            };

            eng = qwen4_create_ex(
                cmd.model_dir.c_str(),
                cmd.shader_path.c_str(),
                cmd.max_seq_len,
                cmd.cache_dir.empty() ? nullptr : cmd.cache_dir.c_str(),
                cmd.warm_weights,
                prog_cb,
                this
            );
            if (!eng) {
                set_error("Failed to initialize Metal inference engine (check manifest.json & weights)");
                [[NSProcessInfo processInfo] endActivity:activity];
                return;
            }

            {
                std::lock_guard<std::mutex> lk(tel_mtx);
                tel.error_msg[0] = '\0';
                tel.load_progress = 1.0f;
                snprintf(tel.load_stage, sizeof(tel.load_stage), "Ready");
                qwen4_get_device_name(eng, tel.device_name, (int)sizeof(tel.device_name));
                snprintf(tel.model_dir, sizeof(tel.model_dir), "%s", cmd.model_dir.c_str());
                tel.max_seq = qwen4_get_max_seq(eng);
                tel.seq_pos = 0;
                tel.gpu_alloc_gb = (double)qwen4_get_gpu_allocated_bytes(eng) / 1e9;
                tel.gpu_max_gb   = (double)qwen4_get_gpu_recommended_max_bytes(eng) / 1e9;
            }
            hot_seq_pos.store(0, std::memory_order_release);
            set_state(QWEN4_RUNNER_READY);
            [[NSProcessInfo processInfo] endActivity:activity];
        }
    }

    void handle_reset() {
        if (!eng) return;
        qwen4_reset(eng);
        live_tokens.clear();
        // Keep slot 0 (system prompt cache) valid; clear turn slot 1
        snap_tokens[1].clear();
        snap_valid[1] = false;
        qwen4_clear_state_slot(eng, 1);
        hot_seq_pos.store(0, std::memory_order_release);
        std::lock_guard<std::mutex> lk(tel_mtx);
        tel.seq_pos = 0;
        tel.cache_hit_tokens = 0;
    }

    void handle_benchmark(const RunnerCmd& cmd) {
        if (!eng) return;
        @autoreleasepool {
            id<NSObject> activity = [[NSProcessInfo processInfo]
                beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical | NSActivityIdleSystemSleepDisabled)
                                  reason:@"Qwen4 Metal Hardware Benchmark"];
            set_state(QWEN4_RUNNER_BENCH);
            // Save current conversation state into slot 3 so benchmark does not lose chat cache!
            bool saved_live = false;
            std::vector<int32_t> saved_live_toks;
            if (!live_tokens.empty()) {
                qwen4_save_state(eng, 3);
                saved_live_toks = live_tokens;
                saved_live = true;
            }

            Qwen4BenchResult res{};
            qwen4_run_quick_bench(eng, cmd.bench_warmup, cmd.bench_iters, &res);

            if (saved_live) {
                qwen4_restore_state(eng, 3);
                qwen4_clear_state_slot(eng, 3);
                live_tokens = std::move(saved_live_toks);
            } else {
                live_tokens.clear();
            }

            {
                std::lock_guard<std::mutex> lk(bench_mtx);
                last_bench = res;
                has_bench = true;
            }
            hot_seq_pos.store(qwen4_get_seq_pos(eng), std::memory_order_release);
            set_state(QWEN4_RUNNER_READY);
            [[NSProcessInfo processInfo] endActivity:activity];
        }
    }

    void handle_generate(const RunnerCmd& cmd) {
        if (!eng || !tok) {
            done_cancelled.store(0, std::memory_order_release);
            done_gen_id.store(cmd.gen_id, std::memory_order_release);
            return;
        }
        @autoreleasepool {
            id<NSObject> activity = [[NSProcessInfo processInfo]
                beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical | NSActivityIdleSystemSleepDisabled)
                                  reason:@"Qwen4 Metal Token Generation"];

            __atomic_store_n(&cancel_flag, 0u, __ATOMIC_RELEASE);
            qwen4_clear_cancel(eng);

            // 1. Encode full chat prompt using exact native Qwen4ChatEncoder
            std::vector<Qwen4ChatMessageC> cmsgs;
            cmsgs.reserve(cmd.messages.size());
            for (const auto& m : cmd.messages) {
                Qwen4ChatMessageC cm{};
                cm.role = m.role.c_str();
                cm.content = m.content.c_str();
                cm.reasoning_content = m.reasoning.empty() ? nullptr : m.reasoning.c_str();
                cm.raw_tokens = m.raw_tokens.empty() ? nullptr : m.raw_tokens.data();
                cm.n_raw_tokens = (int32_t)m.raw_tokens.size();
                cm.generated_think_off = m.generated_think_off;
                cmsgs.push_back(cm);
            }

            int32_t* raw_ids = nullptr;
            int32_t n_target = qwen4_tok_apply_chat_template(
                tok, cmsgs.data(), (int32_t)cmsgs.size(),
                cmd.params.reasoning_effort, 1, cmd.params.preserve_thinking, &raw_ids
            );
            if (n_target <= 0 || !raw_ids) {
                if (raw_ids) qwen4_tok_free_ids(raw_ids);
                done_cancelled.store(0, std::memory_order_release);
                done_gen_id.store(cmd.gen_id, std::memory_order_release);
                set_state(QWEN4_RUNNER_READY);
                [[NSProcessInfo processInfo] endActivity:activity];
                return;
            }
            std::vector<int32_t> target(raw_ids, raw_ids + n_target);
            qwen4_tok_free_ids(raw_ids);

            // Context window guard: keep room for generation
            int32_t max_seq = qwen4_get_max_seq(eng);
            if ((int32_t)target.size() >= max_seq - 16) {
                // Trim oldest tokens if exceeding max_seq (preserving the newest context)
                size_t keep = (size_t)std::max(64, max_seq - 256);
                target.erase(target.begin(), target.end() - (ptrdiff_t)keep);
            }

            // 2. Smart Prefix Cache Selection (Zero Re-Prefill on Multi-Turn & Regenerate!)
            set_state(QWEN4_RUNNER_PREFILL);
            size_t cache_hit = 0;

            if (cmd.params.mtp_k == 0) {
                // Check live state first (0 ms cost!)
                bool live_matches = (!live_tokens.empty() &&
                                     target.size() > live_tokens.size() &&
                                     common_prefix_len(live_tokens, target) == live_tokens.size());
                if (live_matches) {
                    cache_hit = live_tokens.size();
                } else {
                    // Check saved snapshots (slot 1 = pre-last-turn, slot 0 = system prompt prefix)
                    int best_slot = -1;
                    size_t best_len = 0;
                    for (int s = 0; s < 2; s++) {
                        if (snap_valid[s] && !snap_tokens[s].empty() &&
                            target.size() > snap_tokens[s].size() &&
                            common_prefix_len(snap_tokens[s], target) == snap_tokens[s].size()) {
                            if (snap_tokens[s].size() > best_len) {
                                best_len = snap_tokens[s].size();
                                best_slot = s;
                            }
                        }
                    }
                    if (best_slot >= 0) {
                        qwen4_restore_state(eng, best_slot);
                        live_tokens = snap_tokens[best_slot];
                        cache_hit = best_len;
                    } else {
                        qwen4_reset(eng);
                        live_tokens.clear();
                        cache_hit = 0;
                    }
                }

                // If starting fresh (cache_hit == 0) and we have system header tokens, cache system prefix into slot 0!
                // Find end of leading system turns (<|im_start|>user\n) so New Chats reuse system prefill instantly!
                if (cache_hit == 0 && target.size() > 24) {
                    // Find first user turn boundary: [<|im_end|>, \n, <|im_start|>] after system turns
                    int32_t im_end   = qwen4_tok_eos_id(tok);
                    int32_t im_start = qwen4_tok_im_start_id(tok);
                    size_t sys_end = 0;
                    // Locate last system turn end before first non-system turn
                    // Count leading system messages in cmd.messages (+1 for the reasoning_effort turn)
                    int n_sys_turns = 1;
                    for (const auto& m : cmd.messages) {
                        if (m.role == "system" || m.role == "developer") n_sys_turns++;
                        else break;
                    }
                    int seen_ends = 0;
                    for (size_t i = 0; i + 2 < target.size(); i++) {
                        if (target[i] == im_end && target[i + 2] == im_start) {
                            seen_ends++;
                            if (seen_ends == n_sys_turns) {
                                sys_end = i + 2; // includes <|im_end|>\n
                                break;
                            }
                        }
                    }
                    if (sys_end >= 8 && sys_end + 4 < target.size()) {
                        qwen4_prefill(eng, target.data(), (int)sys_end);
                        live_tokens.assign(target.begin(), target.begin() + (ptrdiff_t)sys_end);
                        qwen4_save_state(eng, 0);
                        snap_tokens[0] = live_tokens;
                        snap_valid[0] = true;
                        cache_hit = 0; // we just prefilled it this turn, don't count as cache hit yet
                        // Remaining delta starts at sys_end
                    }
                }

                // Save pre-delta state into slot 1 for instant Regenerate / Edit-last-message!
                if (!live_tokens.empty() && live_tokens.size() < target.size()) {
                    qwen4_save_state(eng, 1);
                    snap_tokens[1] = live_tokens;
                    snap_valid[1] = true;
                }
            } else {
                // MTP speculative decode requires full prompt H history
                qwen4_reset(eng);
                live_tokens.clear();
                cache_hit = 0;
            }

            size_t delta_start = live_tokens.size();
            const int* delta_ptr = target.data() + delta_start;
            int n_delta = (int)(target.size() - delta_start);

            bool starts_thinking = (strcmp(cmd.params.reasoning_effort, "off") != 0);
            gen_starts_thinking.store(starts_thinking ? 1 : 0, std::memory_order_release);

            hot_gen_tokens.store(0, std::memory_order_release);
            hot_think_tokens.store(0, std::memory_order_release);
            hot_is_thinking.store(starts_thinking ? 1 : 0, std::memory_order_release);
            hot_wall_tps_bits.store(f64_to_bits(0.0), std::memory_order_release);
            hot_bw_bits.store(f64_to_bits(0.0), std::memory_order_release);
            hot_think_sec_bits.store(f64_to_bits(0.0), std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(tel_mtx);
                tel.generation_id = cmd.gen_id;
                tel.cache_hit_tokens = (int32_t)cache_hit;
                tel.prefilled_tokens = n_delta;
                tel.generated_tokens = 0;
                tel.thinking_tokens  = 0;
                tel.thinking_sec     = 0.0;
                tel.is_thinking      = starts_thinking ? 1 : 0;
            }

            // 3. Zero-overhead streaming generation on dedicated P-core!
            struct StreamCtx {
                Qwen4SessionRunner* self;
                int32_t  gen_id;
                int32_t  think_start_id;
                int32_t  think_end_id;
                int32_t  eos_id;
                int32_t  eot_id;
                bool     in_thinking;
                double   t_decode_start;
                double   t_think_start;
                int32_t  n_emitted;
                int32_t  n_think;
                std::vector<int32_t> emitted;
            } sctx{};
            sctx.self           = this;
            sctx.gen_id         = cmd.gen_id;
            sctx.think_start_id = qwen4_tok_think_start_id(tok);
            sctx.think_end_id   = qwen4_tok_think_end_id(tok);
            sctx.eos_id         = qwen4_tok_eos_id(tok);
            sctx.eot_id         = qwen4_tok_eot_id(tok);
            sctx.in_thinking    = starts_thinking;
            sctx.emitted.reserve((size_t)std::max(64, cmd.params.max_new_tokens));

            auto tok_cb = [](int token_id, double elapsed_sec, int is_first, void* vctx) {
                auto* c = (StreamCtx*)vctx;
                auto* s = c->self;
                c->emitted.push_back(token_id);
                c->n_emitted++;

                if (is_first) {
                    c->t_decode_start = elapsed_sec;
                    c->t_think_start  = elapsed_sec;
                    s->hot_state.store(QWEN4_RUNNER_DECODING, std::memory_order_release);
                }

                // Track thinking state with zero allocations
                if (token_id == c->think_start_id) {
                    c->in_thinking = true;
                    c->t_think_start = elapsed_sec;
                    s->hot_is_thinking.store(1, std::memory_order_release);
                } else if (token_id == c->think_end_id) {
                    c->in_thinking = false;
                    s->hot_is_thinking.store(0, std::memory_order_release);
                    s->hot_think_sec_bits.store(f64_to_bits(std::max(0.0, elapsed_sec - c->t_think_start)), std::memory_order_release);
                } else if (c->in_thinking && token_id != c->eos_id && token_id != c->eot_id) {
                    c->n_think++;
                    s->hot_think_tokens.store(c->n_think, std::memory_order_release);
                    s->hot_think_sec_bits.store(f64_to_bits(std::max(0.0, elapsed_sec - c->t_think_start)), std::memory_order_release);
                }

                // Lock-free SPSC push (~5 nanoseconds!)
                uint64_t w = s->ring_write.load(std::memory_order_relaxed);
                uint64_t r = s->ring_read.load(std::memory_order_acquire);
                if (w - r < kRingCap) {
                    s->ring[w & kRingMask] = { token_id, c->gen_id };
                    s->ring_write.store(w + 1, std::memory_order_release);
                }

                // Update atomic live HUD counters every 4 tokens (zero locks!)
                s->hot_gen_tokens.store(c->n_emitted, std::memory_order_release);
                if ((c->n_emitted & 3) == 0 && c->n_emitted > 1) {
                    double dec_dt = elapsed_sec - c->t_decode_start;
                    if (dec_dt > 1e-4) {
                        double tps = (double)(c->n_emitted - 1) / dec_dt;
                        s->hot_wall_tps_bits.store(f64_to_bits(tps), std::memory_order_release);
                        s->hot_bw_bits.store(f64_to_bits(2.031 * tps), std::memory_order_release);
                    }
                }
            };

            int stop_ids[2] = { qwen4_tok_eos_id(tok), qwen4_tok_eot_id(tok) };
            int pos_before = qwen4_get_seq_pos(eng);
            Qwen4StreamStats st{};

            qwen4_generate_stream(
                eng, delta_ptr, n_delta,
                cmd.params.max_new_tokens,
                cmd.params.temperature, cmd.params.top_p, cmd.params.top_k, cmd.params.seed,
                cmd.params.mtp_k,
                stop_ids, 2,
                &cancel_flag,
                tok_cb, &sctx,
                &st
            );

            // 4. Sync exact live_tokens to GPU seq_pos (for 100% cache hit on Turn N+1!)
            int pos_after = qwen4_get_seq_pos(eng);
            int actual_pre = st.prefill_tokens;
            if (actual_pre > 0) {
                live_tokens.insert(live_tokens.end(), delta_ptr, delta_ptr + actual_pre);
            }
            int n_dec_in_kv = pos_after - pos_before - actual_pre;
            if (n_dec_in_kv > 0 && n_dec_in_kv <= (int)sctx.emitted.size()) {
                live_tokens.insert(live_tokens.end(), sctx.emitted.begin(), sctx.emitted.begin() + n_dec_in_kv);
            }
            if ((int)live_tokens.size() != pos_after) {
                // Safety fallback: never allow live_tokens drift
                live_tokens.clear();
            }

            // 5. Record final accurate hardware telemetry
            double pre_tps  = (st.prefill_sec > 1e-6 && st.prefill_tokens > 0) ? ((double)st.prefill_tokens / st.prefill_sec) : 0.0;
            double wall_tps = (st.decode_sec > 1e-6 && st.decode_tokens > 1) ? ((double)(st.decode_tokens - 1) / st.decode_sec) : 0.0;
            double gpu_tps  = (st.decode_gpu_sec > 1e-6 && st.decode_tokens > 1) ? ((double)(st.decode_tokens - 1) / st.decode_gpu_sec) : wall_tps;
            double overhead = (st.decode_gpu_sec > 1e-6 && st.decode_sec > 1e-6)
                ? (100.0 * (st.decode_sec - st.decode_gpu_sec) / st.decode_gpu_sec) : 0.0;
            double bw_gbs   = 2.031 * wall_tps;

            hot_wall_tps_bits.store(f64_to_bits(wall_tps), std::memory_order_release);
            hot_bw_bits.store(f64_to_bits(bw_gbs), std::memory_order_release);
            hot_seq_pos.store(pos_after, std::memory_order_release);
            hot_is_thinking.store(0, std::memory_order_release);

            {
                std::lock_guard<std::mutex> lk(tel_mtx);
                tel.ttft_ms           = st.ttft_sec * 1e3;
                tel.prefill_tps       = pre_tps;
                tel.decode_wall_tps   = wall_tps;
                tel.decode_gpu_tps    = gpu_tps;
                tel.host_overhead_pct = overhead;
                tel.eff_bw_gbs        = bw_gbs;
                tel.pct_hw_ceiling    = 100.0 * bw_gbs / 356.23;
                tel.cache_hit_tokens  = (int32_t)cache_hit;
                tel.prefilled_tokens  = st.prefill_tokens;
                tel.generated_tokens  = st.decode_tokens;
                tel.seq_pos           = pos_after;
                tel.max_seq           = qwen4_get_max_seq(eng);
                tel.cpu_fallbacks     = st.cpu_fallbacks;
                tel.mtp_accepted      = st.mtp_accepted;
                tel.mtp_drafted       = st.mtp_drafted;
                tel.gpu_alloc_gb      = (double)qwen4_get_gpu_allocated_bytes(eng) / 1e9;
                tel.gpu_max_gb        = (double)qwen4_get_gpu_recommended_max_bytes(eng) / 1e9;
                tel.is_thinking       = 0;
                tel.thinking_tokens   = sctx.n_think;
                tel.thinking_sec      = bits_to_f64(hot_think_sec_bits.load(std::memory_order_acquire));
            }

            done_cancelled.store(st.stopped_by_cancel, std::memory_order_release);
            done_gen_id.store(cmd.gen_id, std::memory_order_release);
            set_state(QWEN4_RUNNER_READY);
            [[NSProcessInfo processInfo] endActivity:activity];
        }
    }

    static void* worker_main(void* arg) {
        auto* self = (Qwen4SessionRunner*)arg;
        // Pin scheduling priority to Apple Silicon Firestorm P-cores!
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        pthread_setname_np("qwen4.metal.inference");

        while (true) {
            RunnerCmd cmd;
            {
                std::unique_lock<std::mutex> lk(self->cmd_mtx);
                self->cmd_cv.wait(lk, [&]() { return self->has_cmd; });
                cmd = std::move(self->pending_cmd);
                self->has_cmd = false;
            }
            if (cmd.type == CmdType::Shutdown) break;
            if (cmd.type == CmdType::Load)      self->handle_load(cmd);
            if (cmd.type == CmdType::Generate)  self->handle_generate(cmd);
            if (cmd.type == CmdType::Reset)     self->handle_reset();
            if (cmd.type == CmdType::Benchmark) self->handle_benchmark(cmd);
        }
        return nullptr;
    }
};

extern "C" {

Qwen4SessionRunner* qwen4_runner_create(void) {
    auto* r = new Qwen4SessionRunner();
    r->think_utf8   = qwen4_utf8_stream_create();
    r->content_utf8 = qwen4_utf8_stream_create();
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
    if (pthread_create(&r->worker, &attr, &Qwen4SessionRunner::worker_main, r) == 0) {
        r->worker_started = true;
    }
    pthread_attr_destroy(&attr);
    return r;
}

void qwen4_runner_destroy(Qwen4SessionRunner* r) {
    if (!r) return;
    qwen4_runner_cancel(r);
    if (r->worker_started) {
        {
            std::lock_guard<std::mutex> lk(r->cmd_mtx);
            r->pending_cmd = RunnerCmd{};
            r->pending_cmd.type = CmdType::Shutdown;
            r->has_cmd = true;
        }
        r->cmd_cv.notify_one();
        pthread_join(r->worker, nullptr);
    }
    if (r->eng) qwen4_destroy(r->eng);
    if (r->tok) qwen4_tok_destroy(r->tok);
    qwen4_utf8_stream_destroy(r->think_utf8);
    qwen4_utf8_stream_destroy(r->content_utf8);
    delete r;
}

void qwen4_runner_load_async(
    Qwen4SessionRunner* r,
    const char* model_dir,
    const char* tokenizer_dir,
    const char* shader_path,
    const char* cache_dir,
    int32_t max_seq_len,
    int32_t warm_weights
) {
    if (!r) return;
    qwen4_runner_cancel(r);
    {
        std::lock_guard<std::mutex> lk(r->cmd_mtx);
        RunnerCmd cmd{};
        cmd.type          = CmdType::Load;
        cmd.model_dir     = model_dir ? model_dir : "";
        cmd.tokenizer_dir = tokenizer_dir ? tokenizer_dir : "";
        cmd.shader_path   = shader_path ? shader_path : "";
        cmd.cache_dir     = cache_dir ? cache_dir : "";
        cmd.max_seq_len   = max_seq_len;
        cmd.warm_weights  = warm_weights;
        r->pending_cmd = std::move(cmd);
        r->has_cmd = true;
    }
    r->cmd_cv.notify_one();
}

int32_t qwen4_runner_generate_async(
    Qwen4SessionRunner* r,
    const Qwen4ChatMessageC* messages,
    int32_t n_messages,
    const Qwen4GenParams* params
) {
    if (!r || !messages || n_messages <= 0 || !params) return -1;
    int32_t st = r->hot_state.load(std::memory_order_acquire);
    if (st != QWEN4_RUNNER_READY) return -1;

    int32_t gid = r->active_gen_id.fetch_add(1, std::memory_order_acq_rel) + 1;
    {
        std::lock_guard<std::mutex> lk(r->cmd_mtx);
        RunnerCmd cmd{};
        cmd.type   = CmdType::Generate;
        cmd.gen_id = gid;
        cmd.params = *params;
        cmd.messages.reserve((size_t)n_messages);
        for (int32_t i = 0; i < n_messages; i++) {
            OwnedChatMessage om;
            om.role      = messages[i].role ? messages[i].role : "user";
            om.content   = messages[i].content ? messages[i].content : "";
            om.reasoning = messages[i].reasoning_content ? messages[i].reasoning_content : "";
            if (messages[i].raw_tokens && messages[i].n_raw_tokens > 0) {
                om.raw_tokens.assign(messages[i].raw_tokens, messages[i].raw_tokens + messages[i].n_raw_tokens);
            }
            om.generated_think_off = messages[i].generated_think_off;
            cmd.messages.push_back(std::move(om));
        }
        r->pending_cmd = std::move(cmd);
        r->has_cmd = true;
    }
    r->cmd_cv.notify_one();
    return gid;
}

void qwen4_runner_cancel(Qwen4SessionRunner* r) {
    if (!r) return;
    __atomic_store_n(&r->cancel_flag, 1u, __ATOMIC_RELEASE);
    if (r->eng) qwen4_request_cancel(r->eng);
}

void qwen4_runner_reset_async(Qwen4SessionRunner* r) {
    if (!r) return;
    {
        std::lock_guard<std::mutex> lk(r->cmd_mtx);
        RunnerCmd cmd{};
        cmd.type = CmdType::Reset;
        r->pending_cmd = std::move(cmd);
        r->has_cmd = true;
    }
    r->cmd_cv.notify_one();
}

void qwen4_runner_benchmark_async(Qwen4SessionRunner* r, int32_t n_warmup, int32_t n_iters) {
    if (!r) return;
    if (r->hot_state.load(std::memory_order_acquire) != QWEN4_RUNNER_READY) return;
    {
        std::lock_guard<std::mutex> lk(r->cmd_mtx);
        RunnerCmd cmd{};
        cmd.type = CmdType::Benchmark;
        cmd.bench_warmup = n_warmup;
        cmd.bench_iters  = n_iters;
        r->pending_cmd = std::move(cmd);
        r->has_cmd = true;
    }
    r->cmd_cv.notify_one();
}

int qwen4_runner_get_last_bench(Qwen4SessionRunner* r, Qwen4BenchResult* out_bench) {
    if (!r || !out_bench) return 0;
    std::lock_guard<std::mutex> lk(r->bench_mtx);
    if (!r->has_bench) return 0;
    *out_bench = r->last_bench;
    return 1;
}

void qwen4_runner_drain(Qwen4SessionRunner* r, Qwen4DrainBatch* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!r || !r->tok) return;

    int32_t cur_gid = r->active_gen_id.load(std::memory_order_acquire);
    out->generation_id = cur_gid;
    if (cur_gid == 0) return;

    if (r->drain_gen_id != cur_gid) {
        r->drain_gen_id = cur_gid;
        r->drain_in_thinking = (r->gen_starts_thinking.load(std::memory_order_acquire) != 0);
        qwen4_utf8_stream_reset(r->think_utf8);
        qwen4_utf8_stream_reset(r->content_utf8);
    }

    uint64_t rd = r->ring_read.load(std::memory_order_relaxed);
    uint64_t wr = r->ring_write.load(std::memory_order_acquire);

    std::string think_acc;
    std::string content_acc;
    std::vector<int32_t> raw_toks;
    char tmp[256];

    int32_t think_o = qwen4_tok_think_start_id(r->tok);
    int32_t think_c = qwen4_tok_think_end_id(r->tok);
    int32_t eos_id  = qwen4_tok_eos_id(r->tok);
    int32_t eot_id  = qwen4_tok_eot_id(r->tok);

    int32_t drained = 0;
    while (rd < wr) {
        RingEntry e = r->ring[rd & kRingMask];
        rd++;
        if (e.gen_id != cur_gid) continue;
        drained++;

        int32_t tid = e.token_id;
        if (tid == eos_id || tid == eot_id) continue;
        raw_toks.push_back(tid);

        if (tid == think_o) {
            r->drain_in_thinking = true;
            continue;
        }
        if (tid == think_c) {
            size_t fl = qwen4_utf8_stream_flush(r->think_utf8, tmp, sizeof(tmp));
            if (fl) think_acc.append(tmp, fl);
            r->drain_in_thinking = false;
            continue;
        }
        if (r->drain_in_thinking) {
            size_t got = qwen4_utf8_stream_push(r->think_utf8, r->tok, tid, 1, tmp, sizeof(tmp));
            if (got) think_acc.append(tmp, got);
        } else {
            size_t got = qwen4_utf8_stream_push(r->content_utf8, r->tok, tid, 1, tmp, sizeof(tmp));
            if (got) content_acc.append(tmp, got);
        }
    }
    r->ring_read.store(rd, std::memory_order_release);

    if (r->done_gen_id.load(std::memory_order_acquire) == cur_gid &&
        r->ring_write.load(std::memory_order_acquire) == rd) {
        size_t fl1 = qwen4_utf8_stream_flush(r->think_utf8, tmp, sizeof(tmp));
        if (fl1) think_acc.append(tmp, fl1);
        size_t fl2 = qwen4_utf8_stream_flush(r->content_utf8, tmp, sizeof(tmp));
        if (fl2) content_acc.append(tmp, fl2);
        out->finished  = 1;
        out->cancelled = r->done_cancelled.load(std::memory_order_acquire);
    }

    out->tokens_drained = drained;
    if (!think_acc.empty()) {
        out->thinking_utf8 = (char*)malloc(think_acc.size() + 1);
        memcpy(out->thinking_utf8, think_acc.data(), think_acc.size() + 1);
        out->thinking_len = think_acc.size();
    }
    if (!content_acc.empty()) {
        out->content_utf8 = (char*)malloc(content_acc.size() + 1);
        memcpy(out->content_utf8, content_acc.data(), content_acc.size() + 1);
        out->content_len = content_acc.size();
    }
    if (!raw_toks.empty()) {
        out->raw_tokens = (int32_t*)malloc(raw_toks.size() * sizeof(int32_t));
        memcpy(out->raw_tokens, raw_toks.data(), raw_toks.size() * sizeof(int32_t));
        out->n_raw_tokens = (int32_t)raw_toks.size();
    }
}

void qwen4_runner_free_drain(Qwen4DrainBatch* b) {
    if (!b) return;
    free(b->thinking_utf8);
    free(b->content_utf8);
    free(b->raw_tokens);
    memset(b, 0, sizeof(*b));
}

void qwen4_runner_get_telemetry(Qwen4SessionRunner* r, Qwen4LiveTelemetry* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!r) return;
    {
        std::lock_guard<std::mutex> lk(r->tel_mtx);
        *out = r->tel;
    }
    int32_t st = r->hot_state.load(std::memory_order_acquire);
    out->state = st;
    if (st == QWEN4_RUNNER_DECODING || st == QWEN4_RUNNER_PREFILL) {
        out->generated_tokens = r->hot_gen_tokens.load(std::memory_order_acquire);
        out->thinking_tokens  = r->hot_think_tokens.load(std::memory_order_acquire);
        out->is_thinking      = r->hot_is_thinking.load(std::memory_order_acquire);
        out->thinking_sec     = Qwen4SessionRunner::bits_to_f64(r->hot_think_sec_bits.load(std::memory_order_acquire));
        double wtps = Qwen4SessionRunner::bits_to_f64(r->hot_wall_tps_bits.load(std::memory_order_acquire));
        if (wtps > 0.0) {
            out->decode_wall_tps = wtps;
            out->eff_bw_gbs      = Qwen4SessionRunner::bits_to_f64(r->hot_bw_bits.load(std::memory_order_acquire));
            out->pct_hw_ceiling  = 100.0 * out->eff_bw_gbs / 356.23;
        }
    } else {
        out->seq_pos = r->hot_seq_pos.load(std::memory_order_acquire);
    }
}

} // extern "C"

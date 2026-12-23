#import <Foundation/Foundation.h>
#include "LomSessionRunner.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

static constexpr size_t kRingCap            = 16384; // power of 2
static constexpr size_t kRingMask           = kRingCap - 1;
static constexpr size_t kMaxVisCacheEntries = 24;
static constexpr double kRefDramCeilingGBs  = 356.23; // Apple M1 Max raw DRAM read ceiling reference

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

struct OwnedToolDef {
    std::string name;
    std::string description;
    std::string parameters_json;
};

struct OwnedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct OwnedApiMessage {
    std::string role;
    std::string content;
    std::string reasoning;
    std::string tool_name;
    std::string tool_call_id;
    std::vector<OwnedToolCall> tool_calls;
    std::vector<int32_t> raw_tokens;
    int32_t generated_think_off = 0;
};

struct ApiRequestSync {
    std::mutex mtx;
    std::condition_variable cv;
    bool done = false;
    LomApiResultC result{};
    int32_t token_count = -1;
};

struct OwnedAttachImage {
    int32_t message_index = 0;
    int32_t width = 0;
    int32_t height = 0;
    int32_t max_pixels = 0;
    std::string cache_key;
    std::vector<uint8_t> rgb;
};

struct ImgKeySpan {
    int32_t token_offset = 0;
    int32_t n_tokens = 0;
    std::string cache_key;
    bool operator==(const ImgKeySpan& o) const {
        return token_offset == o.token_offset && n_tokens == o.n_tokens && cache_key == o.cache_key;
    }
};

struct CachedVisEmbed {
    int32_t grid_h = 0;
    int32_t grid_w = 0;
    std::vector<float> embeds;
};

enum class CmdType {
    None = 0,
    Load,
    Generate,
    ApiComplete,
    CountTokens,
    Reset,
    Benchmark,
    Shutdown
};

struct RunnerCmd {
    CmdType type = CmdType::None;
    // Load
    std::string arch;
    std::string model_dir;
    std::string tokenizer_dir;
    std::string shader_path;
    std::string cache_dir;
    int32_t max_seq_len = 1048576;
    int32_t warm_weights = 1;
    // Generate
    int32_t gen_id = 0;
    std::vector<OwnedChatMessage> messages;
    std::vector<OwnedAttachImage> images;
    LomGenParams params{};
    // ApiComplete / CountTokens
    std::vector<OwnedApiMessage> api_messages;
    std::vector<OwnedToolDef> api_tools;
    std::string count_effort;
    LomApiTokenCallback api_token_cb = nullptr;
    void* api_token_ctx = nullptr;
    std::shared_ptr<ApiRequestSync> api_sync;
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

// Multimodal prefix match: cached tokens AND all image spans within cached range must match identically!
static bool multimodal_prefix_matches(
    const std::vector<int32_t>& cached_toks,
    const std::vector<ImgKeySpan>& cached_imgs,
    const std::vector<int32_t>& tgt_toks,
    const std::vector<ImgKeySpan>& tgt_imgs
) {
    if (cached_toks.empty() || tgt_toks.size() <= cached_toks.size()) return false;
    if (common_prefix_len(cached_toks, tgt_toks) != cached_toks.size()) return false;
    const int32_t L = (int32_t)cached_toks.size();
    std::vector<ImgKeySpan> tgt_prefix;
    for (const auto& sp : tgt_imgs) {
        if (sp.token_offset < L) {
            if (sp.token_offset + sp.n_tokens > L) return false; // straddling span
            tgt_prefix.push_back(sp);
        }
    }
    return cached_imgs == tgt_prefix;
}

} // namespace

struct LomSessionRunner {
    LomEngine*    eng = nullptr;
    LomTokenizer* tok = nullptr;
    LomModelInfo  eng_info{};

    // Dedicated P-core worker thread
    pthread_t               worker{};
    bool                    worker_started = false;
    std::mutex              cmd_mtx;
    std::condition_variable cmd_cv;
    std::deque<RunnerCmd>   cmd_queue;
    std::mutex              api_call_mtx; // serializes concurrent HTTP API completions cleanly

    // Lock-free SPSC token ring (Producer: inference P-core thread, Consumer: UI 30Hz timer)
    RingEntry             ring[kRingCap];
    std::atomic<uint64_t> ring_write{0};
    std::atomic<uint64_t> ring_read{0};
    std::atomic<int32_t>  active_gen_id{0};
    std::atomic<int32_t>  done_gen_id{0};
    std::atomic<int32_t>  done_cancelled{0};

    // UI-thread-only UTF-8 incremental decoders (touched exclusively inside lom_runner_drain!)
    LomUTF8Stream* think_utf8 = nullptr;
    LomUTF8Stream* content_utf8 = nullptr;
    int32_t        drain_gen_id = 0;
    bool           drain_in_thinking = false;
    int32_t        drain_mg_state = 0; // 0=Header, 1=BodyThinking (to=self), 2=BodyContent (to=user/commentary)
    std::string    drain_mg_hdr;
    std::atomic<int32_t> gen_starts_thinking{0};

    // Prefix cache state (touched only on worker thread)
    std::vector<int32_t>    live_tokens;
    std::vector<ImgKeySpan> live_img_keys;
    std::vector<int32_t>    snap_tokens[4];
    std::vector<ImgKeySpan> snap_img_keys[4];
    bool                    snap_valid[4] = {false, false, false, false};

    // Encoded vision embedding cache (worker thread only, bounded FIFO/LRU)
    std::unordered_map<std::string, CachedVisEmbed> vis_cache;
    std::deque<std::string>                         vis_cache_order;
    std::atomic<int32_t>                            vision_avail{0};

    // Cancellation flag (written from UI thread, read by worker + GPU)
    alignas(64) volatile uint32_t cancel_flag = 0;

    // Telemetry (protected by lightweight mutex for string/struct reads; hot counters mirrored atomically)
    std::mutex            tel_mtx;
    LomLiveTelemetry      tel{};
    LomRunnerModelMeta    model_meta{};
    std::atomic<int32_t>  hot_state{LOM_RUNNER_UNLOADED};
    std::atomic<int32_t>  hot_gen_tokens{0};
    std::atomic<int32_t>  hot_think_tokens{0};
    std::atomic<int32_t>  hot_is_thinking{0};
    std::atomic<uint64_t> hot_wall_tps_bits{0};
    std::atomic<uint64_t> hot_bw_bits{0};
    std::atomic<uint64_t> hot_think_sec_bits{0};
    std::atomic<int32_t>  hot_seq_pos{0};

    // Last hardware benchmark result
    std::mutex     bench_mtx;
    bool           has_bench = false;
    LomBenchResult last_bench{};

    static uint64_t f64_to_bits(double v) {
        uint64_t u; memcpy(&u, &v, sizeof(u)); return u;
    }
    static double bits_to_f64(uint64_t u) {
        double v; memcpy(&v, &u, sizeof(v)); return v;
    }

    void set_state(LomRunnerState s) {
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
        hot_state.store(LOM_RUNNER_ERROR, std::memory_order_release);
        std::lock_guard<std::mutex> lk(tel_mtx);
        tel.state = LOM_RUNNER_ERROR;
        snprintf(tel.error_msg, sizeof(tel.error_msg), "%s", msg ? msg : "Unknown error");
    }

    void clear_snapshots() {
        live_tokens.clear();
        live_img_keys.clear();
        for (int s = 0; s < 4; s++) {
            snap_tokens[s].clear();
            snap_img_keys[s].clear();
            snap_valid[s] = false;
            if (eng) lom_clear_state_slot(eng, s);
        }
    }

    void handle_load(const RunnerCmd& cmd) {
        @autoreleasepool {
            id<NSObject> activity = [[NSProcessInfo processInfo]
                beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical | NSActivityIdleSystemSleepDisabled)
                                  reason:@"LOM Metal Model Loading"];
            set_state(LOM_RUNNER_LOADING);
            set_load_progress(0.01f, "Detecting model architecture & loading tokenizer...");

            // Destroy old instances cleanly
            clear_snapshots();
            vis_cache.clear();
            vis_cache_order.clear();
            vision_avail.store(0, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(tel_mtx);
                memset(&model_meta, 0, sizeof(model_meta));
            }
            if (eng) { lom_destroy(eng); eng = nullptr; }
            if (tok) { lom_tok_destroy(tok); tok = nullptr; }
            memset(&eng_info, 0, sizeof(eng_info));

            std::string arch = cmd.arch;
            if (arch.empty()) {
                char detected[32] = {0};
                if (lom_detect_arch(cmd.model_dir.c_str(), detected, (int)sizeof(detected))) {
                    arch = detected;
                }
            }

            tok = lom_tok_create(arch.empty() ? nullptr : arch.c_str(), cmd.tokenizer_dir.c_str());
            if (!tok) {
                set_error("Failed to load native tokenizer (check tokenizer directory)");
                [[NSProcessInfo processInfo] endActivity:activity];
                return;
            }

            auto prog_cb = [](float p, const char* stage, void* ctx) {
                auto* self = (LomSessionRunner*)ctx;
                self->set_load_progress(p, stage);
            };

            eng = lom_create_ex(
                arch.empty() ? nullptr : arch.c_str(),
                cmd.model_dir.c_str(),
                cmd.shader_path.c_str(),
                cmd.max_seq_len,
                cmd.cache_dir.empty() ? nullptr : cmd.cache_dir.c_str(),
                cmd.warm_weights,
                prog_cb,
                this
            );
            if (!eng) {
                set_error("Failed to initialize LOM Metal engine (check manifest.json & weights)");
                [[NSProcessInfo processInfo] endActivity:activity];
                return;
            }

            lom_get_model_info(eng, &eng_info);
            bool vis_ok = lom_probe_vision_available(eng_info.arch, cmd.model_dir.c_str()) != 0;
            vision_avail.store(vis_ok ? 1 : 0, std::memory_order_release);

            {
                std::lock_guard<std::mutex> lk(tel_mtx);
                tel.error_msg[0] = '\0';
                tel.load_progress = 1.0f;
                snprintf(tel.load_stage, sizeof(tel.load_stage), "Ready");
                lom_get_device_name(eng, tel.device_name, (int)sizeof(tel.device_name));
                snprintf(tel.model_dir, sizeof(tel.model_dir), "%s", cmd.model_dir.c_str());
                snprintf(tel.model_arch, sizeof(tel.model_arch), "%s", eng_info.arch);
                snprintf(tel.model_display_name, sizeof(tel.model_display_name), "%s", eng_info.display_name);
                snprintf(tel.quant_desc, sizeof(tel.quant_desc), "%s", eng_info.quant_desc);
                tel.capabilities            = eng_info.capabilities;
                tel.active_bytes_per_tok_gb = eng_info.active_bytes_per_tok_gb;
                tel.max_seq                 = lom_get_max_seq(eng);
                tel.seq_pos                 = 0;
                tel.gpu_alloc_gb            = (double)lom_get_gpu_allocated_bytes(eng) / 1e9;
                tel.gpu_max_gb              = (double)lom_get_gpu_recommended_max_bytes(eng) / 1e9;
                tel.vision_available        = vis_ok ? 1 : 0;
                tel.encoding_images         = 0;
                tel.vision_encode_ms        = 0.0;

                memset(&model_meta, 0, sizeof(model_meta));
                snprintf(model_meta.arch, sizeof(model_meta.arch), "%s", eng_info.arch);
                snprintf(model_meta.display_name, sizeof(model_meta.display_name), "%s", eng_info.display_name);
                model_meta.max_seq            = tel.max_seq;
                model_meta.bos_id             = lom_tok_bos_id(tok);
                model_meta.eos_id             = lom_tok_eos_id(tok);
                model_meta.eot_id             = lom_tok_eot_id(tok);
                model_meta.im_start_id        = lom_tok_im_start_id(tok);
                model_meta.eom_id             = lom_tok_eom_id(tok);
                model_meta.message_id         = lom_tok_message_id(tok);
                model_meta.think_start_id     = lom_tok_think_start_id(tok);
                model_meta.think_end_id       = lom_tok_think_end_id(tok);
                model_meta.tool_call_open_id  = lom_tok_tool_call_open_id(tok);
                model_meta.tool_call_close_id = lom_tok_tool_call_close_id(tok);
                model_meta.ready              = 1;
            }
            hot_seq_pos.store(0, std::memory_order_release);
            set_state(LOM_RUNNER_READY);
            [[NSProcessInfo processInfo] endActivity:activity];
        }
    }

    void handle_reset() {
        if (!eng) return;
        lom_reset(eng);
        live_tokens.clear();
        live_img_keys.clear();
        // Keep slot 0 (system prompt cache) valid; clear turn slots 1 & 2
        for (int s = 1; s <= 2; s++) {
            snap_tokens[s].clear();
            snap_img_keys[s].clear();
            snap_valid[s] = false;
            lom_clear_state_slot(eng, s);
        }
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
                                  reason:@"LOM Hardware Benchmark"];
            set_state(LOM_RUNNER_BENCH);
            // Save current conversation state into slot 3 so benchmark does not lose chat cache!
            bool saved_live = false;
            std::vector<int32_t> saved_live_toks;
            std::vector<ImgKeySpan> saved_live_imgs;
            if (!live_tokens.empty() && (eng_info.capabilities & LOM_CAP_STATE_SNAPSHOT)) {
                if (lom_save_state(eng, 3) == 0) {
                    saved_live_toks = live_tokens;
                    saved_live_imgs = live_img_keys;
                    saved_live = true;
                }
            }

            LomBenchResult res{};
            lom_run_quick_bench(eng, cmd.bench_warmup, cmd.bench_iters, &res);

            if (saved_live) {
                lom_restore_state(eng, 3);
                lom_clear_state_slot(eng, 3);
                live_tokens   = std::move(saved_live_toks);
                live_img_keys = std::move(saved_live_imgs);
            } else {
                live_tokens.clear();
                live_img_keys.clear();
            }

            {
                std::lock_guard<std::mutex> lk(bench_mtx);
                last_bench = res;
                has_bench = true;
            }
            hot_seq_pos.store(lom_get_seq_pos(eng), std::memory_order_release);
            set_state(LOM_RUNNER_READY);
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
                                  reason:@"LOM Metal Token Generation"];

            __atomic_store_n(&cancel_flag, 0u, __ATOMIC_RELEASE);
            lom_clear_cancel(eng);

            const char* arch = eng_info.arch[0] ? eng_info.arch : nullptr;
            const bool can_snapshot = (eng_info.capabilities & LOM_CAP_STATE_SNAPSHOT) != 0;
            const bool can_mtp      = (eng_info.capabilities & LOM_CAP_MTP) != 0;
            const bool has_draft    = can_mtp && (eng_info.capabilities & LOM_CAP_DRAFT_MODEL) != 0;
            const int32_t eff_mtp_k = !can_mtp ? 0 : (cmd.params.mtp_k >= 0 ? cmd.params.mtp_k : (has_draft ? 3 : 0));
            const bool keep_prefix  = eff_mtp_k == 0 || has_draft; // other speculative modes need the whole prompt's hidden states

            // 1. Organize per-message images & compute exact visual token grids (instant CPU math)
            const int32_t n_msgs = (int32_t)cmd.messages.size();
            const bool has_any_images = !cmd.images.empty() && ((eng_info.capabilities & LOM_CAP_VISION) != 0);
            std::vector<std::vector<int32_t>> msg_img_indices((size_t)n_msgs);
            std::vector<std::vector<int32_t>> msg_img_counts((size_t)n_msgs);
            std::vector<int32_t> img_grid_h(cmd.images.size(), 0);
            std::vector<int32_t> img_grid_w(cmd.images.size(), 0);
            std::vector<int32_t> img_n_toks(cmd.images.size(), 0);
            std::vector<int32_t> ordered_img_indices;
            ordered_img_indices.reserve(cmd.images.size());

            if (has_any_images) {
                for (size_t k = 0; k < cmd.images.size(); k++) {
                    const auto& im = cmd.images[k];
                    if (im.message_index < 0 || im.message_index >= n_msgs) continue;
                    int gh = 0, gw = 0, nt = 0;
                    lom_vision_calc_grid(arch, im.width, im.height, im.max_pixels, &gh, &gw, &nt);
                    if (nt <= 0) continue;
                    img_grid_h[k] = gh;
                    img_grid_w[k] = gw;
                    img_n_toks[k] = nt;
                    msg_img_indices[(size_t)im.message_index].push_back((int32_t)k);
                    msg_img_counts[(size_t)im.message_index].push_back(nt);
                }
                for (int32_t i = 0; i < n_msgs; i++) {
                    if (cmd.messages[(size_t)i].role == "user") {
                        for (int32_t idx : msg_img_indices[(size_t)i]) {
                            ordered_img_indices.push_back(idx);
                        }
                    }
                }
            }

            // Encode full chat prompt using native architecture-matched chat template
            std::vector<LomChatMessageC> cmsgs;
            cmsgs.reserve(cmd.messages.size());
            std::vector<const int32_t*> c_img_counts_ptrs(cmd.messages.size(), nullptr);
            std::vector<int32_t> c_img_n(cmd.messages.size(), 0);
            for (size_t i = 0; i < cmd.messages.size(); i++) {
                const auto& m = cmd.messages[i];
                LomChatMessageC cm{};
                cm.role = m.role.c_str();
                cm.content = m.content.c_str();
                cm.reasoning_content = m.reasoning.empty() ? nullptr : m.reasoning.c_str();
                cm.raw_tokens = m.raw_tokens.empty() ? nullptr : m.raw_tokens.data();
                cm.n_raw_tokens = (int32_t)m.raw_tokens.size();
                cm.generated_think_off = m.generated_think_off;
                cmsgs.push_back(cm);
                if (!msg_img_counts[i].empty()) {
                    c_img_counts_ptrs[i] = msg_img_counts[i].data();
                    c_img_n[i] = (int32_t)msg_img_counts[i].size();
                }
            }

            int32_t* raw_ids = nullptr;
            std::vector<int32_t> img_offsets(ordered_img_indices.size(), -1);
            int32_t n_target = lom_tok_apply_chat_template_mm(
                tok, cmsgs.data(), (int32_t)cmsgs.size(),
                ordered_img_indices.empty() ? nullptr : c_img_counts_ptrs.data(),
                ordered_img_indices.empty() ? nullptr : c_img_n.data(),
                cmd.params.reasoning_effort, 1, cmd.params.preserve_thinking,
                &raw_ids,
                ordered_img_indices.empty() ? nullptr : img_offsets.data()
            );
            if (n_target <= 0 || !raw_ids) {
                if (raw_ids) lom_tok_free_ids(raw_ids);
                done_cancelled.store(0, std::memory_order_release);
                done_gen_id.store(cmd.gen_id, std::memory_order_release);
                set_state(LOM_RUNNER_READY);
                [[NSProcessInfo processInfo] endActivity:activity];
                return;
            }
            std::vector<int32_t> target(raw_ids, raw_ids + n_target);
            lom_tok_free_ids(raw_ids);

            std::vector<ImgKeySpan> target_img_keys;
            target_img_keys.reserve(ordered_img_indices.size());
            for (size_t j = 0; j < ordered_img_indices.size(); j++) {
                int32_t k = ordered_img_indices[j];
                if (img_offsets[j] >= 0) {
                    target_img_keys.push_back({img_offsets[j], img_n_toks[(size_t)k], cmd.images[(size_t)k].cache_key});
                }
            }

            // Context window guard: keep room for generation (never slice mid-image!)
            int32_t max_seq = lom_get_max_seq(eng);
            if ((int32_t)target.size() >= max_seq - 16) {
                size_t keep = (size_t)std::max(64, max_seq - 256);
                size_t trim = target.size() - keep;
                for (const auto& sp : target_img_keys) {
                    if ((size_t)sp.token_offset < trim && (size_t)(sp.token_offset + sp.n_tokens) > trim) {
                        trim = (size_t)(sp.token_offset + sp.n_tokens);
                    }
                }
                if (trim < target.size()) {
                    target.erase(target.begin(), target.begin() + (ptrdiff_t)trim);
                    std::vector<int32_t> new_ord;
                    std::vector<int32_t> new_off;
                    std::vector<ImgKeySpan> new_keys;
                    for (size_t j = 0; j < ordered_img_indices.size(); j++) {
                        if (img_offsets[j] >= (int32_t)trim) {
                            int32_t noff = img_offsets[j] - (int32_t)trim;
                            int32_t k = ordered_img_indices[j];
                            new_ord.push_back(k);
                            new_off.push_back(noff);
                            new_keys.push_back({noff, img_n_toks[(size_t)k], cmd.images[(size_t)k].cache_key});
                        }
                    }
                    ordered_img_indices = std::move(new_ord);
                    img_offsets         = std::move(new_off);
                    target_img_keys     = std::move(new_keys);
                }
            }

            // 2. Smart Multimodal Prefix Cache Selection (Zero Re-Prefill & Zero Re-Encode on Multi-Turn & Regenerate!)
            set_state(LOM_RUNNER_PREFILL);
            size_t cache_hit = 0;

            if (keep_prefix) {
                bool live_matches = multimodal_prefix_matches(live_tokens, live_img_keys, target, target_img_keys);
                if (live_matches) {
                    cache_hit = live_tokens.size();
                } else {
                    int best_slot = -1;
                    size_t best_len = 0;
                    if (can_snapshot) {
                        for (int s = 0; s < 2; s++) {
                            if (snap_valid[s] &&
                                multimodal_prefix_matches(snap_tokens[s], snap_img_keys[s], target, target_img_keys)) {
                                if (snap_tokens[s].size() > best_len) {
                                    best_len = snap_tokens[s].size();
                                    best_slot = s;
                                }
                            }
                        }
                    }
                    if (best_slot >= 0) {
                        lom_restore_state(eng, best_slot);
                        live_tokens   = snap_tokens[best_slot];
                        live_img_keys = snap_img_keys[best_slot];
                        cache_hit = best_len;
                    } else {
                        lom_reset(eng);
                        live_tokens.clear();
                        live_img_keys.clear();
                        cache_hit = 0;
                    }
                }

                // Cache system prefix into slot 0 when starting fresh
                if (can_snapshot && cache_hit == 0 && target.size() > 24) {
                    int32_t im_end   = lom_tok_eos_id(tok);
                    int32_t im_start = lom_tok_im_start_id(tok);
                    bool is_mg_proto = (lom_tok_eom_id(tok) >= 0 && lom_tok_message_id(tok) >= 0);
                    if (im_end >= 0 && im_start >= 0) {
                        size_t sys_end = 0;
                        if (is_mg_proto) {
                            // Muse-Glimmer merges leading system/developer prompt into ONE <|start|>system<|message|>...<|eot|><|start|> block
                            for (size_t i = 0; i + 1 < target.size(); i++) {
                                if (target[i] == im_end && target[i + 1] == im_start) {
                                    sys_end = i + 1;
                                    break;
                                }
                            }
                        } else {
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
                                        sys_end = i + 2;
                                        break;
                                    }
                                }
                            }
                        }
                        if (sys_end >= 8 && sys_end + 4 < target.size()) {
                            lom_prefill(eng, target.data(), (int)sys_end);
                            live_tokens.assign(target.begin(), target.begin() + (ptrdiff_t)sys_end);
                            live_img_keys.clear();
                            if (lom_save_state(eng, 0) == 0) {
                                snap_tokens[0] = live_tokens;
                                snap_img_keys[0].clear();
                                snap_valid[0]  = true;
                            }
                            cache_hit = 0;
                        }
                    }
                }

                // Save pre-delta state into slot 1 for instant Regenerate / Edit-last-message!
                if (can_snapshot && !live_tokens.empty() && live_tokens.size() < target.size()) {
                    if (lom_save_state(eng, 1) == 0) {
                        snap_tokens[1]   = live_tokens;
                        snap_img_keys[1] = live_img_keys;
                        snap_valid[1]    = true;
                    }
                }
            } else {
                // MTP speculative decode requires full prompt hidden-state history
                lom_reset(eng);
                live_tokens.clear();
                live_img_keys.clear();
                cache_hit = 0;
            }

            size_t delta_start = live_tokens.size();
            const int* delta_ptr = target.data() + delta_start;
            int n_delta = (int)(target.size() - delta_start);

            // 2b. Encode ONLY uncached delta images on Metal Vision Encoder (with worker embedding cache!)
            std::vector<LomVisionSpan> delta_spans;
            std::vector<ImgKeySpan> delta_img_keys;
            double vis_ms_total = 0.0;
            const size_t vis_hidden = (size_t)std::max<int32_t>(1, eng_info.hidden_size);

            if (!ordered_img_indices.empty()) {
                std::vector<size_t> delta_j;
                for (size_t j = 0; j < ordered_img_indices.size(); j++) {
                    if (img_offsets[j] >= (int32_t)delta_start) {
                        delta_j.push_back(j);
                    }
                }
                if (!delta_j.empty()) {
                    auto t_v0 = std::chrono::steady_clock::now();
                    int n_to_encode = 0;
                    for (size_t j : delta_j) {
                        const auto& im = cmd.images[(size_t)ordered_img_indices[j]];
                        if (vis_cache.find(im.cache_key) == vis_cache.end()) n_to_encode++;
                    }
                    if (n_to_encode > 0) {
                        std::lock_guard<std::mutex> lk(tel_mtx);
                        tel.encoding_images = n_to_encode;
                        snprintf(tel.load_stage, sizeof(tel.load_stage),
                                 "Encoding %d image%s on Metal GPU...",
                                 n_to_encode, n_to_encode == 1 ? "" : "s");
                    }
                    bool vision_ok = true;
                    for (size_t j : delta_j) {
                        if (__atomic_load_n(&cancel_flag, __ATOMIC_ACQUIRE) != 0u) {
                            vision_ok = false;
                            break;
                        }
                        int32_t k = ordered_img_indices[j];
                        const auto& im = cmd.images[(size_t)k];
                        auto it = vis_cache.find(im.cache_key);
                        if (it == vis_cache.end()) {
                            if (!lom_has_vision(eng)) {
                                if (lom_load_vision(eng, nullptr) != 0) {
                                    vision_ok = false;
                                    break;
                                }
                                vision_avail.store(1, std::memory_order_release);
                            }
                            LomImageInput lin{};
                            lin.rgb_data   = im.rgb.data();
                            lin.width      = im.width;
                            lin.height     = im.height;
                            lin.max_pixels = im.max_pixels;
                            CachedVisEmbed entry{};
                            int gh = 0, gw = 0;
                            entry.embeds.resize((size_t)img_n_toks[(size_t)k] * vis_hidden);
                            int got = lom_encode_image(eng, &lin, &gh, &gw, entry.embeds.data(), img_n_toks[(size_t)k]);
                            if (got != img_n_toks[(size_t)k]) {
                                vision_ok = false;
                                break;
                            }
                            entry.grid_h = gh;
                            entry.grid_w = gw;
                            if (vis_cache.size() >= kMaxVisCacheEntries && !vis_cache_order.empty()) {
                                vis_cache.erase(vis_cache_order.front());
                                vis_cache_order.pop_front();
                            }
                            auto ins = vis_cache.emplace(im.cache_key, std::move(entry));
                            vis_cache_order.push_back(im.cache_key);
                            it = ins.first;
                        }
                        LomVisionSpan sp{};
                        sp.token_offset = img_offsets[j] - (int32_t)delta_start;
                        sp.grid_h       = it->second.grid_h;
                        sp.grid_w       = it->second.grid_w;
                        sp.embeds_f32   = it->second.embeds.data();
                        delta_spans.push_back(sp);
                        delta_img_keys.push_back({img_offsets[j], img_n_toks[(size_t)k], im.cache_key});
                    }
                    auto t_v1 = std::chrono::steady_clock::now();
                    vis_ms_total = std::chrono::duration<double, std::milli>(t_v1 - t_v0).count();
                    {
                        std::lock_guard<std::mutex> lk(tel_mtx);
                        tel.encoding_images  = 0;
                        tel.vision_encode_ms = vis_ms_total;
                        snprintf(tel.load_stage, sizeof(tel.load_stage), "Ready");
                    }
                    if (!vision_ok) {
                        done_cancelled.store(__atomic_load_n(&cancel_flag, __ATOMIC_ACQUIRE) ? 1 : 0, std::memory_order_release);
                        done_gen_id.store(cmd.gen_id, std::memory_order_release);
                        set_state(LOM_RUNNER_READY);
                        [[NSProcessInfo processInfo] endActivity:activity];
                        return;
                    }
                }
            }

            const bool supports_reasoning = (eng_info.capabilities & LOM_CAP_REASONING_EFFORT) != 0;
            const bool is_mg_channels   = (lom_tok_eom_id(tok) >= 0 && lom_tok_message_id(tok) >= 0);
            bool starts_thinking = !is_mg_channels && supports_reasoning && (strcmp(cmd.params.reasoning_effort, "off") != 0);
            gen_starts_thinking.store(starts_thinking ? 1 : 0, std::memory_order_release);

            hot_gen_tokens.store(0, std::memory_order_release);
            hot_think_tokens.store(0, std::memory_order_release);
            hot_is_thinking.store(starts_thinking ? 1 : 0, std::memory_order_release);
            hot_wall_tps_bits.store(f64_to_bits(0.0), std::memory_order_release);
            hot_bw_bits.store(f64_to_bits(0.0), std::memory_order_release);
            hot_think_sec_bits.store(f64_to_bits(0.0), std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(tel_mtx);
                tel.generation_id    = cmd.gen_id;
                tel.cache_hit_tokens = (int32_t)cache_hit;
                tel.prefilled_tokens = n_delta;
                tel.generated_tokens = 0;
                tel.thinking_tokens  = 0;
                tel.thinking_sec     = 0.0;
                tel.is_thinking      = starts_thinking ? 1 : 0;
                tel.vision_encode_ms = vis_ms_total;
            }

            // 3. Zero-overhead streaming generation on dedicated P-core!
            struct StreamCtx {
                LomSessionRunner* self;
                const LomTokenizer* tok;
                int32_t  gen_id;
                int32_t  think_start_id;
                int32_t  think_end_id;
                int32_t  eos_id;
                int32_t  eot_id;
                int32_t  im_start_id;
                int32_t  eom_id;
                int32_t  message_id;
                bool     is_mg_channels;
                int32_t  mg_state; // 0=Header, 1=BodyThinking, 2=BodyContent
                char     mg_hdr[64];
                int32_t  mg_hdr_len;
                bool     think_started;
                double   active_bytes_per_tok_gb;
                bool     in_thinking;
                double   t_decode_start;
                double   t_think_start;
                int32_t  n_emitted;
                int32_t  n_think;
                std::vector<int32_t> emitted;
            } sctx{};
            sctx.self                    = this;
            sctx.tok                     = tok;
            sctx.gen_id                  = cmd.gen_id;
            sctx.think_start_id          = lom_tok_think_start_id(tok);
            sctx.think_end_id            = lom_tok_think_end_id(tok);
            sctx.eos_id                  = lom_tok_eos_id(tok);
            sctx.eot_id                  = lom_tok_eot_id(tok);
            sctx.im_start_id             = lom_tok_im_start_id(tok);
            sctx.eom_id                  = lom_tok_eom_id(tok);
            sctx.message_id              = lom_tok_message_id(tok);
            sctx.is_mg_channels          = is_mg_channels;
            sctx.mg_state                = 0;
            sctx.mg_hdr_len              = 0;
            sctx.think_started           = false;
            sctx.active_bytes_per_tok_gb = eff_mtp_k == 0 ? eng_info.active_bytes_per_tok_gb : 0.0; // passes are unknown until the end
            sctx.in_thinking             = starts_thinking;
            sctx.emitted.reserve((size_t)std::max(64, cmd.params.max_new_tokens));

            auto tok_cb = [](int token_id, double elapsed_sec, int is_first, void* vctx) {
                auto* c = (StreamCtx*)vctx;
                auto* s = c->self;
                c->emitted.push_back(token_id);
                c->n_emitted++;

                if (is_first) {
                    c->t_decode_start = elapsed_sec;
                    c->t_think_start  = elapsed_sec;
                    s->hot_state.store(LOM_RUNNER_DECODING, std::memory_order_release);
                }

                // Track thinking state with zero heap allocations!
                if (c->is_mg_channels) {
                    if (token_id == c->eom_id || token_id == c->im_start_id || token_id == c->eos_id || token_id == c->eot_id) {
                        if (c->in_thinking) {
                            c->in_thinking = false;
                            s->hot_is_thinking.store(0, std::memory_order_release);
                            s->hot_think_sec_bits.store(f64_to_bits(std::max(0.0, elapsed_sec - c->t_think_start)), std::memory_order_release);
                        }
                        c->mg_state = 0;
                        c->mg_hdr_len = 0;
                    } else if (c->mg_state == 0) {
                        if (token_id == c->message_id) {
                            c->mg_hdr[std::min<int32_t>(c->mg_hdr_len, 63)] = '\0';
                            bool is_self = (strstr(c->mg_hdr, "to=self") != nullptr);
                            c->mg_hdr_len = 0;
                            if (is_self) {
                                c->mg_state = 1;
                                c->in_thinking = true;
                                if (!c->think_started) {
                                    c->t_think_start = elapsed_sec;
                                    c->think_started = true;
                                }
                                s->hot_is_thinking.store(1, std::memory_order_release);
                            } else {
                                c->mg_state = 2;
                                c->in_thinking = false;
                                s->hot_is_thinking.store(0, std::memory_order_release);
                            }
                        } else {
                            size_t plen = 0;
                            const char* pb = lom_tok_piece_bytes(c->tok, token_id, &plen);
                            if (pb && plen > 0) {
                                int32_t room = 63 - c->mg_hdr_len;
                                int32_t cp = (int32_t)std::min<size_t>(plen, (size_t)std::max(0, room));
                                if (cp > 0) {
                                    memcpy(c->mg_hdr + c->mg_hdr_len, pb, (size_t)cp);
                                    c->mg_hdr_len += cp;
                                }
                            }
                            if (c->mg_hdr_len >= 48) {
                                c->mg_state = 2;
                                c->mg_hdr_len = 0;
                            }
                        }
                    } else if (c->mg_state == 1) {
                        c->n_think++;
                        s->hot_think_tokens.store(c->n_think, std::memory_order_release);
                        s->hot_think_sec_bits.store(f64_to_bits(std::max(0.0, elapsed_sec - c->t_think_start)), std::memory_order_release);
                    }
                } else {
                    if (c->think_start_id >= 0 && token_id == c->think_start_id) {
                        c->in_thinking = true;
                        c->t_think_start = elapsed_sec;
                        s->hot_is_thinking.store(1, std::memory_order_release);
                    } else if (c->think_end_id >= 0 && token_id == c->think_end_id) {
                        c->in_thinking = false;
                        s->hot_is_thinking.store(0, std::memory_order_release);
                        s->hot_think_sec_bits.store(f64_to_bits(std::max(0.0, elapsed_sec - c->t_think_start)), std::memory_order_release);
                    } else if (c->in_thinking && token_id != c->eos_id && token_id != c->eot_id) {
                        c->n_think++;
                        s->hot_think_tokens.store(c->n_think, std::memory_order_release);
                        s->hot_think_sec_bits.store(f64_to_bits(std::max(0.0, elapsed_sec - c->t_think_start)), std::memory_order_release);
                    }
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
                        s->hot_bw_bits.store(f64_to_bits(c->active_bytes_per_tok_gb * tps), std::memory_order_release);
                    }
                }
            };

            int stop_ids[2];
            int n_stop = 0;
            if (sctx.eos_id >= 0) stop_ids[n_stop++] = sctx.eos_id;
            if (sctx.eot_id >= 0 && sctx.eot_id != sctx.eos_id) stop_ids[n_stop++] = sctx.eot_id;

            int pos_before = lom_get_seq_pos(eng);
            LomStreamStats st{};

            lom_generate_stream_mm(
                eng, delta_ptr, n_delta,
                delta_spans.empty() ? nullptr : delta_spans.data(),
                (int)delta_spans.size(),
                cmd.params.max_new_tokens,
                cmd.params.temperature, cmd.params.top_p, cmd.params.top_k, cmd.params.seed,
                eff_mtp_k,
                stop_ids, n_stop,
                &cancel_flag,
                tok_cb, &sctx,
                &st
            );

            // 4. Sync exact live_tokens & live_img_keys to GPU seq_pos (for 100% cache hit on Turn N+1!)
            int pos_after = lom_get_seq_pos(eng);
            int actual_pre = st.prefill_tokens;
            if (actual_pre > 0) {
                live_tokens.insert(live_tokens.end(), delta_ptr, delta_ptr + actual_pre);
                int32_t pre_end = (int32_t)delta_start + actual_pre;
                for (const auto& sp : delta_img_keys) {
                    if (sp.token_offset + sp.n_tokens <= pre_end) {
                        live_img_keys.push_back(sp);
                    }
                }
            }
            int n_dec_in_kv = pos_after - pos_before - actual_pre;
            if (n_dec_in_kv > 0 && n_dec_in_kv <= (int)sctx.emitted.size()) {
                live_tokens.insert(live_tokens.end(), sctx.emitted.begin(), sctx.emitted.begin() + n_dec_in_kv);
            }
            if ((int)live_tokens.size() != pos_after) {
                live_tokens.clear();
                live_img_keys.clear();
            }

            // 5. Record final accurate hardware telemetry
            double pre_tps  = (st.prefill_sec > 1e-6 && st.prefill_tokens > 0) ? ((double)st.prefill_tokens / st.prefill_sec) : 0.0;
            double wall_tps = (st.decode_sec > 1e-6 && st.decode_tokens > 1) ? ((double)(st.decode_tokens - 1) / st.decode_sec) : 0.0;
            double gpu_tps  = (st.decode_gpu_sec > 1e-6 && st.decode_tokens > 1) ? ((double)(st.decode_tokens - 1) / st.decode_gpu_sec) : wall_tps;
            double overhead = (st.decode_gpu_sec > 1e-6 && st.decode_sec > 1e-6)
                ? (100.0 * (st.decode_sec - st.decode_gpu_sec) / st.decode_gpu_sec) : 0.0;
            // One pass over the weights yields one token plus the drafts it accepted.
            const int    passes = std::max(st.decode_tokens - 1 - st.mtp_accepted, st.mtp_rounds);
            double bw_gbs   = (st.decode_sec > 1e-6 && passes > 0) ? eng_info.active_bytes_per_tok_gb * passes / st.decode_sec : 0.0;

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
                tel.pct_hw_ceiling    = 100.0 * bw_gbs / kRefDramCeilingGBs;
                tel.cache_hit_tokens  = (int32_t)cache_hit;
                tel.prefilled_tokens  = st.prefill_tokens;
                tel.generated_tokens  = st.decode_tokens;
                tel.seq_pos           = pos_after;
                tel.max_seq           = lom_get_max_seq(eng);
                tel.cpu_fallbacks     = st.cpu_fallbacks;
                tel.mtp_accepted      = st.mtp_accepted;
                tel.mtp_drafted       = st.mtp_drafted;
                tel.gpu_alloc_gb      = (double)lom_get_gpu_allocated_bytes(eng) / 1e9;
                tel.gpu_max_gb        = (double)lom_get_gpu_recommended_max_bytes(eng) / 1e9;
                tel.is_thinking       = 0;
                tel.thinking_tokens   = sctx.n_think;
                tel.thinking_sec      = bits_to_f64(hot_think_sec_bits.load(std::memory_order_acquire));
            }

            done_cancelled.store(st.stopped_by_cancel, std::memory_order_release);
            done_gen_id.store(cmd.gen_id, std::memory_order_release);
            set_state(LOM_RUNNER_READY);
            [[NSProcessInfo processInfo] endActivity:activity];
        }
    }

    void handle_count_tokens(const RunnerCmd& cmd) {
        if (!cmd.api_sync) return;
        int32_t cnt = -1;
        if (tok) {
            std::vector<std::vector<LomToolCallC>> tc_storage(cmd.api_messages.size());
            std::vector<LomApiMessageC> cmsgs;
            cmsgs.reserve(cmd.api_messages.size());
            for (size_t i = 0; i < cmd.api_messages.size(); i++) {
                const auto& m = cmd.api_messages[i];
                tc_storage[i].reserve(m.tool_calls.size());
                for (const auto& tc : m.tool_calls) {
                    LomToolCallC ctc{};
                    ctc.id             = tc.id.empty() ? nullptr : tc.id.c_str();
                    ctc.name           = tc.name.c_str();
                    ctc.arguments_json = tc.arguments_json.c_str();
                    tc_storage[i].push_back(ctc);
                }
                LomApiMessageC cm{};
                cm.role                = m.role.c_str();
                cm.content             = m.content.c_str();
                cm.reasoning_content   = m.reasoning.empty() ? nullptr : m.reasoning.c_str();
                cm.tool_name           = m.tool_name.empty() ? nullptr : m.tool_name.c_str();
                cm.tool_call_id        = m.tool_call_id.empty() ? nullptr : m.tool_call_id.c_str();
                cm.tool_calls          = tc_storage[i].empty() ? nullptr : tc_storage[i].data();
                cm.n_tool_calls        = (int32_t)tc_storage[i].size();
                cm.raw_tokens          = m.raw_tokens.empty() ? nullptr : m.raw_tokens.data();
                cm.n_raw_tokens        = (int32_t)m.raw_tokens.size();
                cm.generated_think_off = m.generated_think_off;
                cmsgs.push_back(cm);
            }
            std::vector<LomToolDefC> ctools;
            ctools.reserve(cmd.api_tools.size());
            for (const auto& t : cmd.api_tools) {
                LomToolDefC ct{};
                ct.name            = t.name.c_str();
                ct.description     = t.description.empty() ? nullptr : t.description.c_str();
                ct.parameters_json = t.parameters_json.empty() ? nullptr : t.parameters_json.c_str();
                ctools.push_back(ct);
            }
            int32_t* ids = nullptr;
            cnt = lom_tok_apply_chat_template_tools(
                tok,
                cmsgs.data(), (int32_t)cmsgs.size(),
                ctools.empty() ? nullptr : ctools.data(), (int32_t)ctools.size(),
                nullptr, nullptr,
                cmd.count_effort.empty() ? nullptr : cmd.count_effort.c_str(),
                1, 1, &ids, nullptr
            );
            if (ids) lom_tok_free_ids(ids);
        }
        {
            std::lock_guard<std::mutex> lk(cmd.api_sync->mtx);
            cmd.api_sync->token_count = cnt;
            cmd.api_sync->done = true;
        }
        cmd.api_sync->cv.notify_all();
    }

    void handle_api_complete(const RunnerCmd& cmd) {
        auto finish_sync = [&](const LomApiResultC& res) {
            if (!cmd.api_sync) return;
            {
                std::lock_guard<std::mutex> lk(cmd.api_sync->mtx);
                cmd.api_sync->result = res;
                cmd.api_sync->done = true;
            }
            cmd.api_sync->cv.notify_all();
        };

        LomApiResultC api_res{};
        api_res.stop_token_id = -1;
        if (!eng || !tok) {
            api_res.error_code = -1;
            snprintf(api_res.error_msg, sizeof(api_res.error_msg), "LOM Metal engine is not ready");
            finish_sync(api_res);
            return;
        }

        @autoreleasepool {
            id<NSObject> activity = [[NSProcessInfo processInfo]
                beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical | NSActivityIdleSystemSleepDisabled)
                                  reason:@"LOM Local API Agent Completion"];

            __atomic_store_n(&cancel_flag, 0u, __ATOMIC_RELEASE);
            lom_clear_cancel(eng);

            const char* arch = eng_info.arch[0] ? eng_info.arch : nullptr;
            const bool can_snapshot = (eng_info.capabilities & LOM_CAP_STATE_SNAPSHOT) != 0;
            const bool can_mtp      = (eng_info.capabilities & LOM_CAP_MTP) != 0;
            const bool has_draft    = can_mtp && (eng_info.capabilities & LOM_CAP_DRAFT_MODEL) != 0;
            const int32_t eff_mtp_k = !can_mtp ? 0 : (cmd.params.mtp_k >= 0 ? cmd.params.mtp_k : (has_draft ? 3 : 0));
            const bool keep_prefix  = eff_mtp_k == 0 || has_draft; // other speculative modes need the whole prompt's hidden states

            // 1. Organize per-message images & compute exact visual token grids
            const int32_t n_msgs = (int32_t)cmd.api_messages.size();
            const bool has_any_images = !cmd.images.empty() && ((eng_info.capabilities & LOM_CAP_VISION) != 0);
            std::vector<std::vector<int32_t>> msg_img_indices((size_t)n_msgs);
            std::vector<std::vector<int32_t>> msg_img_counts((size_t)n_msgs);
            std::vector<int32_t> img_grid_h(cmd.images.size(), 0);
            std::vector<int32_t> img_grid_w(cmd.images.size(), 0);
            std::vector<int32_t> img_n_toks(cmd.images.size(), 0);
            std::vector<int32_t> ordered_img_indices;
            ordered_img_indices.reserve(cmd.images.size());

            if (has_any_images) {
                for (size_t k = 0; k < cmd.images.size(); k++) {
                    const auto& im = cmd.images[k];
                    if (im.message_index < 0 || im.message_index >= n_msgs) continue;
                    int gh = 0, gw = 0, nt = 0;
                    lom_vision_calc_grid(arch, im.width, im.height, im.max_pixels, &gh, &gw, &nt);
                    if (nt <= 0) continue;
                    img_grid_h[k] = gh;
                    img_grid_w[k] = gw;
                    img_n_toks[k] = nt;
                    msg_img_indices[(size_t)im.message_index].push_back((int32_t)k);
                    msg_img_counts[(size_t)im.message_index].push_back(nt);
                }
                for (int32_t i = 0; i < n_msgs; i++) {
                    if (cmd.api_messages[(size_t)i].role == "user") {
                        for (int32_t idx : msg_img_indices[(size_t)i]) {
                            ordered_img_indices.push_back(idx);
                        }
                    }
                }
            }

            // Build C message & tool structs
            std::vector<std::vector<LomToolCallC>> tc_storage(cmd.api_messages.size());
            std::vector<LomApiMessageC> cmsgs;
            cmsgs.reserve(cmd.api_messages.size());
            std::vector<const int32_t*> c_img_counts_ptrs(cmd.api_messages.size(), nullptr);
            std::vector<int32_t> c_img_n(cmd.api_messages.size(), 0);

            for (size_t i = 0; i < cmd.api_messages.size(); i++) {
                const auto& m = cmd.api_messages[i];
                tc_storage[i].reserve(m.tool_calls.size());
                for (const auto& tc : m.tool_calls) {
                    LomToolCallC ctc{};
                    ctc.id             = tc.id.empty() ? nullptr : tc.id.c_str();
                    ctc.name           = tc.name.c_str();
                    ctc.arguments_json = tc.arguments_json.c_str();
                    tc_storage[i].push_back(ctc);
                }
                LomApiMessageC cm{};
                cm.role                = m.role.c_str();
                cm.content             = m.content.c_str();
                cm.reasoning_content   = m.reasoning.empty() ? nullptr : m.reasoning.c_str();
                cm.tool_name           = m.tool_name.empty() ? nullptr : m.tool_name.c_str();
                cm.tool_call_id        = m.tool_call_id.empty() ? nullptr : m.tool_call_id.c_str();
                cm.tool_calls          = tc_storage[i].empty() ? nullptr : tc_storage[i].data();
                cm.n_tool_calls        = (int32_t)tc_storage[i].size();
                cm.raw_tokens          = m.raw_tokens.empty() ? nullptr : m.raw_tokens.data();
                cm.n_raw_tokens        = (int32_t)m.raw_tokens.size();
                cm.generated_think_off = m.generated_think_off;
                cmsgs.push_back(cm);
                if (!msg_img_counts[i].empty()) {
                    c_img_counts_ptrs[i] = msg_img_counts[i].data();
                    c_img_n[i] = (int32_t)msg_img_counts[i].size();
                }
            }

            std::vector<LomToolDefC> ctools;
            ctools.reserve(cmd.api_tools.size());
            for (const auto& t : cmd.api_tools) {
                LomToolDefC ct{};
                ct.name            = t.name.c_str();
                ct.description     = t.description.empty() ? nullptr : t.description.c_str();
                ct.parameters_json = t.parameters_json.empty() ? nullptr : t.parameters_json.c_str();
                ctools.push_back(ct);
            }

            int32_t* raw_ids = nullptr;
            std::vector<int32_t> img_offsets(ordered_img_indices.size(), -1);
            int32_t n_target = lom_tok_apply_chat_template_tools(
                tok, cmsgs.data(), (int32_t)cmsgs.size(),
                ctools.empty() ? nullptr : ctools.data(), (int32_t)ctools.size(),
                ordered_img_indices.empty() ? nullptr : c_img_counts_ptrs.data(),
                ordered_img_indices.empty() ? nullptr : c_img_n.data(),
                cmd.params.reasoning_effort, 1, cmd.params.preserve_thinking,
                &raw_ids,
                ordered_img_indices.empty() ? nullptr : img_offsets.data()
            );
            if (n_target <= 0 || !raw_ids) {
                if (raw_ids) lom_tok_free_ids(raw_ids);
                api_res.error_code = -1;
                snprintf(api_res.error_msg, sizeof(api_res.error_msg), "Failed to tokenize chat template");
                set_state(LOM_RUNNER_READY);
                finish_sync(api_res);
                [[NSProcessInfo processInfo] endActivity:activity];
                return;
            }
            std::vector<int32_t> target(raw_ids, raw_ids + n_target);
            lom_tok_free_ids(raw_ids);
            api_res.input_tokens = n_target;

            int32_t max_seq = lom_get_max_seq(eng);
            if (n_target >= max_seq - 64) {
                api_res.error_code = -2;
                snprintf(api_res.error_msg, sizeof(api_res.error_msg),
                         "Prompt (%d tokens) exceeds active context window (%d tokens). Increase Context Window in LOM Settings (up to 1M tokens).",
                         n_target, max_seq);
                set_state(LOM_RUNNER_READY);
                finish_sync(api_res);
                [[NSProcessInfo processInfo] endActivity:activity];
                return;
            }

            std::vector<ImgKeySpan> target_img_keys;
            target_img_keys.reserve(ordered_img_indices.size());
            for (size_t j = 0; j < ordered_img_indices.size(); j++) {
                int32_t k = ordered_img_indices[j];
                if (img_offsets[j] >= 0) {
                    target_img_keys.push_back({img_offsets[j], img_n_toks[(size_t)k], cmd.images[(size_t)k].cache_key});
                }
            }

            // 2. Smart 3-Slot Multimodal Prefix Cache (Slot 0 = System+Tools, Slot 1 = Pre-Delta, Slot 2 = Pre-Assistant!)
            set_state(LOM_RUNNER_PREFILL);
            size_t cache_hit = 0;
            double split_pre_sec = 0.0;
            int32_t split_pre_toks = 0;

            if (keep_prefix) {
                bool live_matches = multimodal_prefix_matches(live_tokens, live_img_keys, target, target_img_keys);
                if (live_matches) {
                    cache_hit = live_tokens.size();
                } else {
                    int best_slot = -1;
                    size_t best_len = 0;
                    if (can_snapshot) {
                        for (int s = 0; s < 3; s++) {
                            if (snap_valid[s] &&
                                multimodal_prefix_matches(snap_tokens[s], snap_img_keys[s], target, target_img_keys)) {
                                if (snap_tokens[s].size() > best_len) {
                                    best_len = snap_tokens[s].size();
                                    best_slot = s;
                                }
                            }
                        }
                    }
                    if (best_slot >= 0) {
                        lom_restore_state(eng, best_slot);
                        live_tokens   = snap_tokens[best_slot];
                        live_img_keys = snap_img_keys[best_slot];
                        cache_hit = best_len;
                    } else {
                        lom_reset(eng);
                        live_tokens.clear();
                        live_img_keys.clear();
                        cache_hit = 0;
                    }
                }

                // Cache System+Tools prefix into slot 0 when starting fresh
                if (can_snapshot && cache_hit == 0 && target.size() > 24) {
                    int32_t im_end   = lom_tok_eos_id(tok);
                    int32_t im_start = lom_tok_im_start_id(tok);
                    bool is_mg_proto = (lom_tok_eom_id(tok) >= 0 && lom_tok_message_id(tok) >= 0);
                    if (im_end >= 0 && im_start >= 0) {
                        size_t sys_end = 0;
                        if (is_mg_proto) {
                            for (size_t i = 0; i + 1 < target.size(); i++) {
                                if (target[i] == im_end && target[i + 1] == im_start) {
                                    sys_end = i + 1;
                                    break;
                                }
                            }
                        } else {
                            int n_sys_turns = 1;
                            for (const auto& m : cmd.api_messages) {
                                if (m.role == "system" || m.role == "developer") n_sys_turns++;
                                else break;
                            }
                            int seen_ends = 0;
                            for (size_t i = 0; i + 2 < target.size(); i++) {
                                if (target[i] == im_end && target[i + 2] == im_start) {
                                    seen_ends++;
                                    if (seen_ends == n_sys_turns) {
                                        sys_end = i + 2;
                                        break;
                                    }
                                }
                            }
                        }
                        if (sys_end >= 8 && sys_end + 4 < target.size()) {
                            auto t_sp0 = std::chrono::steady_clock::now();
                            lom_prefill(eng, target.data(), (int)sys_end);
                            auto t_sp1 = std::chrono::steady_clock::now();
                            split_pre_sec += std::chrono::duration<double>(t_sp1 - t_sp0).count();
                            split_pre_toks += (int32_t)sys_end;
                            live_tokens.assign(target.begin(), target.begin() + (ptrdiff_t)sys_end);
                            live_img_keys.clear();
                            if (lom_save_state(eng, 0) == 0) {
                                snap_tokens[0] = live_tokens;
                                snap_img_keys[0].clear();
                                snap_valid[0]  = true;
                            }
                        }
                    }
                }

                // Save pre-delta into slot 1
                if (can_snapshot && !live_tokens.empty() && live_tokens.size() < target.size()) {
                    if (lom_save_state(eng, 1) == 0) {
                        snap_tokens[1]   = live_tokens;
                        snap_img_keys[1] = live_img_keys;
                        snap_valid[1]    = true;
                    }
                }
            } else {
                lom_reset(eng);
                live_tokens.clear();
                live_img_keys.clear();
                cache_hit = 0;
            }

            // 2a. Pre-assistant checkpoint in Slot 2 (when text-only delta is non-trivial):
            // Allows 100% KV reuse across multi-step agent loops even when harness omits prior thinking!
            if (keep_prefix && can_snapshot && ordered_img_indices.empty()) {
                int32_t im_end = lom_tok_eos_id(tok);
                if (im_end >= 0 && target.size() > live_tokens.size() + 8) {
                    size_t last_eot = 0;
                    for (size_t i = target.size(); i-- > 0; ) {
                        if (target[i] == im_end) {
                            last_eot = i + 1;
                            // For Qwen4, include trailing "\n" after <|im_end|>
                            if (lom_tok_eom_id(tok) < 0 && last_eot < target.size()) {
                                size_t plen = 0;
                                const char* pb = lom_tok_piece_bytes(tok, target[last_eot], &plen);
                                if (pb && plen == 1 && pb[0] == '\n') last_eot++;
                            }
                            break;
                        }
                    }
                    if (last_eot > live_tokens.size() + 4 && last_eot < target.size()) {
                        int n_chunk = (int)(last_eot - live_tokens.size());
                        auto t_p0 = std::chrono::steady_clock::now();
                        lom_prefill(eng, target.data() + live_tokens.size(), n_chunk);
                        auto t_p1 = std::chrono::steady_clock::now();
                        split_pre_sec += std::chrono::duration<double>(t_p1 - t_p0).count();
                        split_pre_toks += n_chunk;
                        live_tokens.insert(live_tokens.end(), target.begin() + (ptrdiff_t)live_tokens.size(), target.begin() + (ptrdiff_t)last_eot);
                        if (lom_save_state(eng, 2) == 0) {
                            snap_tokens[2]   = live_tokens;
                            snap_img_keys[2] = live_img_keys;
                            snap_valid[2]    = true;
                        }
                    }
                }
            }

            size_t delta_start = live_tokens.size();
            const int* delta_ptr = target.data() + delta_start;
            int n_delta = (int)(target.size() - delta_start);

            // 2b. Encode any uncached delta images on Metal Vision Encoder
            std::vector<LomVisionSpan> delta_spans;
            std::vector<ImgKeySpan> delta_img_keys;
            double vis_ms_total = 0.0;
            const size_t vis_hidden = (size_t)std::max<int32_t>(1, eng_info.hidden_size);

            if (!ordered_img_indices.empty()) {
                std::vector<size_t> delta_j;
                for (size_t j = 0; j < ordered_img_indices.size(); j++) {
                    if (img_offsets[j] >= (int32_t)delta_start) {
                        delta_j.push_back(j);
                    }
                }
                if (!delta_j.empty()) {
                    auto t_v0 = std::chrono::steady_clock::now();
                    bool vision_ok = true;
                    for (size_t j : delta_j) {
                        if (__atomic_load_n(&cancel_flag, __ATOMIC_ACQUIRE) != 0u) {
                            vision_ok = false;
                            break;
                        }
                        int32_t k = ordered_img_indices[j];
                        const auto& im = cmd.images[(size_t)k];
                        auto it = vis_cache.find(im.cache_key);
                        if (it == vis_cache.end()) {
                            if (!lom_has_vision(eng)) {
                                if (lom_load_vision(eng, nullptr) != 0) {
                                    vision_ok = false;
                                    break;
                                }
                                vision_avail.store(1, std::memory_order_release);
                            }
                            LomImageInput lin{};
                            lin.rgb_data   = im.rgb.data();
                            lin.width      = im.width;
                            lin.height     = im.height;
                            lin.max_pixels = im.max_pixels;
                            CachedVisEmbed entry{};
                            int gh = 0, gw = 0;
                            entry.embeds.resize((size_t)img_n_toks[(size_t)k] * vis_hidden);
                            int got = lom_encode_image(eng, &lin, &gh, &gw, entry.embeds.data(), img_n_toks[(size_t)k]);
                            if (got != img_n_toks[(size_t)k]) {
                                vision_ok = false;
                                break;
                            }
                            entry.grid_h = gh;
                            entry.grid_w = gw;
                            if (vis_cache.size() >= kMaxVisCacheEntries && !vis_cache_order.empty()) {
                                vis_cache.erase(vis_cache_order.front());
                                vis_cache_order.pop_front();
                            }
                            auto ins = vis_cache.emplace(im.cache_key, std::move(entry));
                            vis_cache_order.push_back(im.cache_key);
                            it = ins.first;
                        }
                        LomVisionSpan sp{};
                        sp.token_offset = img_offsets[j] - (int32_t)delta_start;
                        sp.grid_h       = it->second.grid_h;
                        sp.grid_w       = it->second.grid_w;
                        sp.embeds_f32   = it->second.embeds.data();
                        delta_spans.push_back(sp);
                        delta_img_keys.push_back({img_offsets[j], img_n_toks[(size_t)k], im.cache_key});
                    }
                    auto t_v1 = std::chrono::steady_clock::now();
                    vis_ms_total = std::chrono::duration<double, std::milli>(t_v1 - t_v0).count();
                    if (!vision_ok) {
                        api_res.stopped_by_cancel = (__atomic_load_n(&cancel_flag, __ATOMIC_ACQUIRE) != 0u) ? 1 : 0;
                        api_res.error_code = -1;
                        snprintf(api_res.error_msg, sizeof(api_res.error_msg), "Vision encoding failed or cancelled");
                        set_state(LOM_RUNNER_READY);
                        finish_sync(api_res);
                        [[NSProcessInfo processInfo] endActivity:activity];
                        return;
                    }
                }
            }

            const bool supports_reasoning = (eng_info.capabilities & LOM_CAP_REASONING_EFFORT) != 0;
            const bool is_mg_channels   = (lom_tok_eom_id(tok) >= 0 && lom_tok_message_id(tok) >= 0);
            bool starts_thinking = !is_mg_channels && supports_reasoning && (strcmp(cmd.params.reasoning_effort, "off") != 0);

            hot_gen_tokens.store(0, std::memory_order_release);
            hot_think_tokens.store(0, std::memory_order_release);
            hot_is_thinking.store(starts_thinking ? 1 : 0, std::memory_order_release);
            hot_wall_tps_bits.store(f64_to_bits(0.0), std::memory_order_release);
            hot_bw_bits.store(f64_to_bits(0.0), std::memory_order_release);
            hot_think_sec_bits.store(f64_to_bits(0.0), std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(tel_mtx);
                tel.cache_hit_tokens = (int32_t)cache_hit;
                tel.prefilled_tokens = n_delta + split_pre_toks;
                tel.generated_tokens = 0;
                tel.thinking_tokens  = 0;
                tel.thinking_sec     = 0.0;
                tel.is_thinking      = starts_thinking ? 1 : 0;
                tel.vision_encode_ms = vis_ms_total;
            }

            // 3. Stream directly from Metal GPU callback to API consumer with guaranteed UTF-8 boundaries!
            struct ApiStreamCtx {
                LomSessionRunner* self;
                const LomTokenizer* tok;
                LomUTF8Stream* utf8;
                LomApiTokenCallback user_cb;
                void* user_ctx;
                int32_t eos_id;
                int32_t eot_id;
                int32_t im_start_id;
                int32_t eom_id;
                int32_t message_id;
                int32_t think_start_id;
                int32_t think_end_id;
                bool    is_mg_channels;
                int32_t mg_state;
                char    mg_hdr[64];
                int32_t mg_hdr_len;
                bool    think_started;
                bool    in_thinking;
                double  active_bytes_per_tok_gb;
                double  t_decode_start;
                double  t_think_start;
                int32_t n_emitted;
                int32_t n_think;
                int32_t stop_tok;
                std::vector<int32_t> emitted;
            } actx{};
            actx.self                    = this;
            actx.tok                     = tok;
            actx.utf8                    = lom_utf8_stream_create();
            actx.user_cb                 = cmd.api_token_cb;
            actx.user_ctx                = cmd.api_token_ctx;
            actx.eos_id                  = lom_tok_eos_id(tok);
            actx.eot_id                  = lom_tok_eot_id(tok);
            actx.im_start_id             = lom_tok_im_start_id(tok);
            actx.eom_id                  = lom_tok_eom_id(tok);
            actx.message_id              = lom_tok_message_id(tok);
            actx.think_start_id          = lom_tok_think_start_id(tok);
            actx.think_end_id            = lom_tok_think_end_id(tok);
            actx.is_mg_channels          = is_mg_channels;
            actx.in_thinking             = starts_thinking;
            actx.active_bytes_per_tok_gb = eff_mtp_k == 0 ? eng_info.active_bytes_per_tok_gb : 0.0; // passes are unknown until the end
            actx.stop_tok                = -1;
            actx.emitted.reserve((size_t)std::max(64, cmd.params.max_new_tokens));

            auto api_tok_cb = [](int token_id, double elapsed_sec, int is_first, void* vctx) {
                auto* c = (ApiStreamCtx*)vctx;
                auto* s = c->self;
                c->emitted.push_back(token_id);
                c->n_emitted++;

                if (is_first) {
                    c->t_decode_start = elapsed_sec;
                    c->t_think_start  = elapsed_sec;
                    s->hot_state.store(LOM_RUNNER_DECODING, std::memory_order_release);
                }

                // Live telemetry tracking
                if (c->is_mg_channels) {
                    if (token_id == c->eom_id || token_id == c->im_start_id || token_id == c->eos_id || token_id == c->eot_id) {
                        if (c->in_thinking) {
                            c->in_thinking = false;
                            s->hot_is_thinking.store(0, std::memory_order_release);
                            s->hot_think_sec_bits.store(f64_to_bits(std::max(0.0, elapsed_sec - c->t_think_start)), std::memory_order_release);
                        }
                        c->mg_state = 0;
                        c->mg_hdr_len = 0;
                    } else if (c->mg_state == 0) {
                        if (token_id == c->message_id) {
                            c->mg_hdr[std::min<int32_t>(c->mg_hdr_len, 63)] = '\0';
                            bool is_self = (strstr(c->mg_hdr, "to=self") != nullptr);
                            c->mg_hdr_len = 0;
                            c->mg_state = is_self ? 1 : 2;
                            c->in_thinking = is_self;
                            if (is_self && !c->think_started) {
                                c->t_think_start = elapsed_sec;
                                c->think_started = true;
                            }
                            s->hot_is_thinking.store(is_self ? 1 : 0, std::memory_order_release);
                        } else {
                            size_t plen = 0;
                            const char* pb = lom_tok_piece_bytes(c->tok, token_id, &plen);
                            if (pb && plen > 0) {
                                int32_t room = 63 - c->mg_hdr_len;
                                int32_t cp = (int32_t)std::min<size_t>(plen, (size_t)std::max(0, room));
                                if (cp > 0) {
                                    memcpy(c->mg_hdr + c->mg_hdr_len, pb, (size_t)cp);
                                    c->mg_hdr_len += cp;
                                }
                            }
                        }
                    } else if (c->mg_state == 1) {
                        c->n_think++;
                        s->hot_think_tokens.store(c->n_think, std::memory_order_release);
                        s->hot_think_sec_bits.store(f64_to_bits(std::max(0.0, elapsed_sec - c->t_think_start)), std::memory_order_release);
                    }
                } else {
                    if (c->think_start_id >= 0 && token_id == c->think_start_id) {
                        c->in_thinking = true;
                        c->t_think_start = elapsed_sec;
                        s->hot_is_thinking.store(1, std::memory_order_release);
                    } else if (c->think_end_id >= 0 && token_id == c->think_end_id) {
                        c->in_thinking = false;
                        s->hot_is_thinking.store(0, std::memory_order_release);
                        s->hot_think_sec_bits.store(f64_to_bits(std::max(0.0, elapsed_sec - c->t_think_start)), std::memory_order_release);
                    } else if (c->in_thinking && token_id != c->eos_id && token_id != c->eot_id) {
                        c->n_think++;
                        s->hot_think_tokens.store(c->n_think, std::memory_order_release);
                        s->hot_think_sec_bits.store(f64_to_bits(std::max(0.0, elapsed_sec - c->t_think_start)), std::memory_order_release);
                    }
                }

                s->hot_gen_tokens.store(c->n_emitted, std::memory_order_release);
                if ((c->n_emitted & 3) == 0 && c->n_emitted > 1) {
                    double dec_dt = elapsed_sec - c->t_decode_start;
                    if (dec_dt > 1e-4) {
                        double tps = (double)(c->n_emitted - 1) / dec_dt;
                        s->hot_wall_tps_bits.store(f64_to_bits(tps), std::memory_order_release);
                        s->hot_bw_bits.store(f64_to_bits(c->active_bytes_per_tok_gb * tps), std::memory_order_release);
                    }
                }

                bool is_stop = (token_id == c->eos_id || token_id == c->eot_id);
                if (is_stop) c->stop_tok = token_id;

                if (c->user_cb) {
                    char tmp[256];
                    int is_sp = lom_tok_is_special(c->tok, token_id);
                    if (is_sp || is_stop) {
                        size_t fl = lom_utf8_stream_flush(c->utf8, tmp, sizeof(tmp));
                        if (fl > 0) c->user_cb(-1, tmp, fl, 0, c->user_ctx);
                        if (!is_stop) {
                            size_t slen = 0;
                            const char* sb = lom_tok_piece_bytes(c->tok, token_id, &slen);
                            c->user_cb(token_id, sb, slen, 1, c->user_ctx);
                        }
                    } else {
                        size_t got = lom_utf8_stream_push(c->utf8, c->tok, token_id, 0, tmp, sizeof(tmp));
                        if (got > 0) c->user_cb(token_id, tmp, got, 0, c->user_ctx);
                    }
                }
            };

            int stop_ids[2];
            int n_stop = 0;
            if (actx.eos_id >= 0) stop_ids[n_stop++] = actx.eos_id;
            if (actx.eot_id >= 0 && actx.eot_id != actx.eos_id) stop_ids[n_stop++] = actx.eot_id;

            int max_new = cmd.params.max_new_tokens;
            int room = std::max(1, max_seq - n_target - 4);
            if (max_new <= 0 || max_new > room) max_new = room;

            int pos_before = lom_get_seq_pos(eng);
            LomStreamStats st{};

            lom_generate_stream_mm(
                eng, delta_ptr, n_delta,
                delta_spans.empty() ? nullptr : delta_spans.data(),
                (int)delta_spans.size(),
                max_new,
                cmd.params.temperature, cmd.params.top_p, cmd.params.top_k, cmd.params.seed,
                eff_mtp_k,
                stop_ids, n_stop,
                &cancel_flag,
                api_tok_cb, &actx,
                &st
            );

            // Flush any trailing UTF-8 bytes
            if (actx.user_cb) {
                char tmp[256];
                size_t fl = lom_utf8_stream_flush(actx.utf8, tmp, sizeof(tmp));
                if (fl > 0) actx.user_cb(-1, tmp, fl, 0, actx.user_ctx);
            }
            lom_utf8_stream_destroy(actx.utf8);

            // Sync exact live_tokens to GPU seq_pos
            int pos_after = lom_get_seq_pos(eng);
            int actual_pre = st.prefill_tokens;
            if (actual_pre > 0) {
                live_tokens.insert(live_tokens.end(), delta_ptr, delta_ptr + actual_pre);
                int32_t pre_end = (int32_t)delta_start + actual_pre;
                for (const auto& sp : delta_img_keys) {
                    if (sp.token_offset + sp.n_tokens <= pre_end) {
                        live_img_keys.push_back(sp);
                    }
                }
            }
            int n_dec_in_kv = pos_after - pos_before - actual_pre;
            if (n_dec_in_kv > 0 && n_dec_in_kv <= (int)actx.emitted.size()) {
                live_tokens.insert(live_tokens.end(), actx.emitted.begin(), actx.emitted.begin() + n_dec_in_kv);
            }
            if ((int)live_tokens.size() != pos_after) {
                live_tokens.clear();
                live_img_keys.clear();
            }

            // Record final accurate hardware telemetry
            int total_pre_toks = st.prefill_tokens + split_pre_toks;
            double total_pre_sec = st.prefill_sec + split_pre_sec;
            double pre_tps  = (total_pre_sec > 1e-6 && total_pre_toks > 0) ? ((double)total_pre_toks / total_pre_sec) : 0.0;
            double wall_tps = (st.decode_sec > 1e-6 && st.decode_tokens > 1) ? ((double)(st.decode_tokens - 1) / st.decode_sec) : 0.0;
            double gpu_tps  = (st.decode_gpu_sec > 1e-6 && st.decode_tokens > 1) ? ((double)(st.decode_tokens - 1) / st.decode_gpu_sec) : wall_tps;
            double overhead = (st.decode_gpu_sec > 1e-6 && st.decode_sec > 1e-6)
                ? (100.0 * (st.decode_sec - st.decode_gpu_sec) / st.decode_gpu_sec) : 0.0;
            // One pass over the weights yields one token plus the drafts it accepted.
            const int    passes = std::max(st.decode_tokens - 1 - st.mtp_accepted, st.mtp_rounds);
            double bw_gbs   = (st.decode_sec > 1e-6 && passes > 0) ? eng_info.active_bytes_per_tok_gb * passes / st.decode_sec : 0.0;

            hot_wall_tps_bits.store(f64_to_bits(wall_tps), std::memory_order_release);
            hot_bw_bits.store(f64_to_bits(bw_gbs), std::memory_order_release);
            hot_seq_pos.store(pos_after, std::memory_order_release);
            hot_is_thinking.store(0, std::memory_order_release);

            {
                std::lock_guard<std::mutex> lk(tel_mtx);
                tel.ttft_ms           = (st.ttft_sec + split_pre_sec) * 1e3;
                tel.prefill_tps       = pre_tps;
                tel.decode_wall_tps   = wall_tps;
                tel.decode_gpu_tps    = gpu_tps;
                tel.host_overhead_pct = overhead;
                tel.eff_bw_gbs        = bw_gbs;
                tel.pct_hw_ceiling    = 100.0 * bw_gbs / kRefDramCeilingGBs;
                tel.cache_hit_tokens  = (int32_t)cache_hit;
                tel.prefilled_tokens  = total_pre_toks;
                tel.generated_tokens  = st.decode_tokens;
                tel.seq_pos           = pos_after;
                tel.max_seq           = lom_get_max_seq(eng);
                tel.cpu_fallbacks     = st.cpu_fallbacks;
                tel.mtp_accepted      = st.mtp_accepted;
                tel.mtp_drafted       = st.mtp_drafted;
                tel.gpu_alloc_gb      = (double)lom_get_gpu_allocated_bytes(eng) / 1e9;
                tel.gpu_max_gb        = (double)lom_get_gpu_recommended_max_bytes(eng) / 1e9;
                tel.is_thinking       = 0;
                tel.thinking_tokens   = actx.n_think;
                tel.thinking_sec      = bits_to_f64(hot_think_sec_bits.load(std::memory_order_acquire));
            }

            api_res.output_tokens     = st.decode_tokens;
            api_res.cache_hit_tokens  = (int32_t)cache_hit;
            api_res.stopped_by_cancel = st.stopped_by_cancel;
            api_res.stop_token_id     = actx.stop_tok;
            api_res.error_code        = 0;

            set_state(LOM_RUNNER_READY);
            finish_sync(api_res);
            [[NSProcessInfo processInfo] endActivity:activity];
        }
    }

    static void fail_queued_api_cmds(std::deque<RunnerCmd>& q, const char* reason) {
        for (auto& c : q) {
            if (c.api_sync) {
                {
                    std::lock_guard<std::mutex> lk(c.api_sync->mtx);
                    c.api_sync->result.error_code = -1;
                    c.api_sync->result.stopped_by_cancel = 1;
                    snprintf(c.api_sync->result.error_msg, sizeof(c.api_sync->result.error_msg), "%s", reason);
                    c.api_sync->token_count = -1;
                    c.api_sync->done = true;
                }
                c.api_sync->cv.notify_all();
            }
        }
        q.clear();
    }

    static void* worker_main(void* arg) {
        auto* self = (LomSessionRunner*)arg;
        // Pin scheduling priority to Apple Silicon P-cores!
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        pthread_setname_np("lom.metal.inference");

        while (true) {
            RunnerCmd cmd;
            {
                std::unique_lock<std::mutex> lk(self->cmd_mtx);
                self->cmd_cv.wait(lk, [&]() { return !self->cmd_queue.empty(); });
                cmd = std::move(self->cmd_queue.front());
                self->cmd_queue.pop_front();
            }
            if (cmd.type == CmdType::Shutdown)    break;
            if (cmd.type == CmdType::Load)        self->handle_load(cmd);
            if (cmd.type == CmdType::Generate)    self->handle_generate(cmd);
            if (cmd.type == CmdType::ApiComplete) self->handle_api_complete(cmd);
            if (cmd.type == CmdType::CountTokens) self->handle_count_tokens(cmd);
            if (cmd.type == CmdType::Reset)       self->handle_reset();
            if (cmd.type == CmdType::Benchmark)   self->handle_benchmark(cmd);
        }
        return nullptr;
    }
};

extern "C" {

LomSessionRunner* lom_runner_create(void) {
    auto* r = new LomSessionRunner();
    r->think_utf8   = lom_utf8_stream_create();
    r->content_utf8 = lom_utf8_stream_create();
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
    if (pthread_create(&r->worker, &attr, &LomSessionRunner::worker_main, r) == 0) {
        r->worker_started = true;
    }
    pthread_attr_destroy(&attr);
    return r;
}

void lom_runner_destroy(LomSessionRunner* r) {
    if (!r) return;
    lom_runner_cancel(r);
    if (r->worker_started) {
        {
            std::lock_guard<std::mutex> lk(r->cmd_mtx);
            LomSessionRunner::fail_queued_api_cmds(r->cmd_queue, "Runner shutting down");
            RunnerCmd cmd{};
            cmd.type = CmdType::Shutdown;
            r->cmd_queue.push_back(std::move(cmd));
        }
        r->cmd_cv.notify_one();
        pthread_join(r->worker, nullptr);
    }
    if (r->eng) lom_destroy(r->eng);
    if (r->tok) lom_tok_destroy(r->tok);
    lom_utf8_stream_destroy(r->think_utf8);
    lom_utf8_stream_destroy(r->content_utf8);
    delete r;
}

void lom_runner_load_async(
    LomSessionRunner* r,
    const char* arch,
    const char* model_dir,
    const char* tokenizer_dir,
    const char* shader_path,
    const char* cache_dir,
    int32_t max_seq_len,
    int32_t warm_weights
) {
    if (!r) return;
    lom_runner_cancel(r);
    {
        std::lock_guard<std::mutex> lk(r->cmd_mtx);
        LomSessionRunner::fail_queued_api_cmds(r->cmd_queue, "Model reloading");
        RunnerCmd cmd{};
        cmd.type          = CmdType::Load;
        cmd.arch          = arch ? arch : "";
        cmd.model_dir     = model_dir ? model_dir : "";
        cmd.tokenizer_dir = tokenizer_dir ? tokenizer_dir : "";
        cmd.shader_path   = shader_path ? shader_path : "";
        cmd.cache_dir     = cache_dir ? cache_dir : "";
        cmd.max_seq_len   = max_seq_len;
        cmd.warm_weights  = warm_weights;
        r->cmd_queue.push_back(std::move(cmd));
    }
    r->cmd_cv.notify_one();
}

int32_t lom_runner_generate_async_mm(
    LomSessionRunner* r,
    const LomChatMessageC* messages,
    int32_t n_messages,
    const LomAttachImageC* images,
    int32_t n_images,
    const LomGenParams* params
) {
    if (!r || !messages || n_messages <= 0 || !params) return -1;
    int32_t st = r->hot_state.load(std::memory_order_acquire);
    if (st != LOM_RUNNER_READY) return -1;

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
        if (images && n_images > 0) {
            cmd.images.reserve((size_t)n_images);
            for (int32_t k = 0; k < n_images; k++) {
                const auto& im = images[k];
                if (!im.rgb_data || im.width <= 0 || im.height <= 0) continue;
                OwnedAttachImage oi;
                oi.message_index = im.message_index;
                oi.width         = im.width;
                oi.height        = im.height;
                oi.max_pixels    = im.max_pixels;
                oi.cache_key     = (im.cache_key && im.cache_key[0])
                    ? std::string(im.cache_key)
                    : ("img_" + std::to_string(gid) + "_" + std::to_string(k));
                size_t nbytes = (size_t)im.width * (size_t)im.height * 3u;
                oi.rgb.assign(im.rgb_data, im.rgb_data + nbytes);
                cmd.images.push_back(std::move(oi));
            }
        }
        r->cmd_queue.push_back(std::move(cmd));
    }
    r->cmd_cv.notify_one();
    return gid;
}

int32_t lom_runner_generate_async(
    LomSessionRunner* r,
    const LomChatMessageC* messages,
    int32_t n_messages,
    const LomGenParams* params
) {
    return lom_runner_generate_async_mm(r, messages, n_messages, nullptr, 0, params);
}

int lom_runner_vision_available(LomSessionRunner* r) {
    return r ? r->vision_avail.load(std::memory_order_acquire) : 0;
}

void lom_runner_cancel(LomSessionRunner* r) {
    if (!r) return;
    __atomic_store_n(&r->cancel_flag, 1u, __ATOMIC_RELEASE);
    if (r->eng) lom_request_cancel(r->eng);
}

void lom_runner_reset_async(LomSessionRunner* r) {
    if (!r) return;
    {
        std::lock_guard<std::mutex> lk(r->cmd_mtx);
        RunnerCmd cmd{};
        cmd.type = CmdType::Reset;
        r->cmd_queue.push_back(std::move(cmd));
    }
    r->cmd_cv.notify_one();
}

void lom_runner_benchmark_async(LomSessionRunner* r, int32_t n_warmup, int32_t n_iters) {
    if (!r) return;
    if (r->hot_state.load(std::memory_order_acquire) != LOM_RUNNER_READY) return;
    {
        std::lock_guard<std::mutex> lk(r->cmd_mtx);
        RunnerCmd cmd{};
        cmd.type = CmdType::Benchmark;
        cmd.bench_warmup = n_warmup;
        cmd.bench_iters  = n_iters;
        r->cmd_queue.push_back(std::move(cmd));
    }
    r->cmd_cv.notify_one();
}

int lom_runner_get_last_bench(LomSessionRunner* r, LomBenchResult* out_bench) {
    if (!r || !out_bench) return 0;
    std::lock_guard<std::mutex> lk(r->bench_mtx);
    if (!r->has_bench) return 0;
    *out_bench = r->last_bench;
    return 1;
}

void lom_runner_drain(LomSessionRunner* r, LomDrainBatch* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!r || !r->tok) return;

    int32_t cur_gid = r->active_gen_id.load(std::memory_order_acquire);
    out->generation_id = cur_gid;
    if (cur_gid == 0) return;

    if (r->drain_gen_id != cur_gid) {
        r->drain_gen_id = cur_gid;
        r->drain_in_thinking = (r->gen_starts_thinking.load(std::memory_order_acquire) != 0);
        r->drain_mg_state = 0;
        r->drain_mg_hdr.clear();
        lom_utf8_stream_reset(r->think_utf8);
        lom_utf8_stream_reset(r->content_utf8);
    }

    uint64_t rd = r->ring_read.load(std::memory_order_relaxed);
    uint64_t wr = r->ring_write.load(std::memory_order_acquire);

    std::string think_acc;
    std::string content_acc;
    std::vector<int32_t> raw_toks;
    char tmp[256];

    int32_t think_o  = lom_tok_think_start_id(r->tok);
    int32_t think_c  = lom_tok_think_end_id(r->tok);
    int32_t eos_id   = lom_tok_eos_id(r->tok);
    int32_t eot_id   = lom_tok_eot_id(r->tok);
    int32_t im_start = lom_tok_im_start_id(r->tok);
    int32_t eom_id   = lom_tok_eom_id(r->tok);
    int32_t msg_id   = lom_tok_message_id(r->tok);
    bool is_mg_proto = (eom_id >= 0 && msg_id >= 0);

    int32_t drained = 0;
    while (rd < wr) {
        RingEntry e = r->ring[rd & kRingMask];
        rd++;
        if (e.gen_id != cur_gid) continue;
        drained++;

        int32_t tid = e.token_id;
        if ((eos_id >= 0 && tid == eos_id) || (eot_id >= 0 && tid == eot_id)) continue;
        raw_toks.push_back(tid);

        if (is_mg_proto) {
            if (tid == eom_id || tid == im_start) {
                if (r->drain_mg_state == 1) {
                    size_t fl = lom_utf8_stream_flush(r->think_utf8, tmp, sizeof(tmp));
                    if (fl) think_acc.append(tmp, fl);
                } else if (r->drain_mg_state == 2) {
                    size_t fl = lom_utf8_stream_flush(r->content_utf8, tmp, sizeof(tmp));
                    if (fl) content_acc.append(tmp, fl);
                }
                r->drain_mg_state = 0;
                r->drain_mg_hdr.clear();
                r->drain_in_thinking = false;
                continue;
            }
            if (r->drain_mg_state == 0) {
                if (tid == msg_id) {
                    bool is_self = (r->drain_mg_hdr.find("to=self") != std::string::npos);
                    r->drain_mg_hdr.clear();
                    r->drain_mg_state = is_self ? 1 : 2;
                    r->drain_in_thinking = is_self;
                } else if (!lom_tok_is_special(r->tok, tid)) {
                    size_t plen = 0;
                    const char* pb = lom_tok_piece_bytes(r->tok, tid, &plen);
                    if (pb && plen > 0) r->drain_mg_hdr.append(pb, plen);
                    if (r->drain_mg_hdr.size() >= 48) {
                        // Safety fallback if prompt ever bypassed channel header
                        content_acc.append(r->drain_mg_hdr);
                        r->drain_mg_hdr.clear();
                        r->drain_mg_state = 2;
                        r->drain_in_thinking = false;
                    }
                }
                continue;
            }
            if (r->drain_mg_state == 1) {
                size_t got = lom_utf8_stream_push(r->think_utf8, r->tok, tid, 1, tmp, sizeof(tmp));
                if (got) think_acc.append(tmp, got);
            } else {
                size_t got = lom_utf8_stream_push(r->content_utf8, r->tok, tid, 1, tmp, sizeof(tmp));
                if (got) content_acc.append(tmp, got);
            }
            continue;
        }

        if (think_o >= 0 && tid == think_o) {
            r->drain_in_thinking = true;
            continue;
        }
        if (think_c >= 0 && tid == think_c) {
            size_t fl = lom_utf8_stream_flush(r->think_utf8, tmp, sizeof(tmp));
            if (fl) think_acc.append(tmp, fl);
            r->drain_in_thinking = false;
            continue;
        }
        if (r->drain_in_thinking) {
            size_t got = lom_utf8_stream_push(r->think_utf8, r->tok, tid, 1, tmp, sizeof(tmp));
            if (got) think_acc.append(tmp, got);
        } else {
            size_t got = lom_utf8_stream_push(r->content_utf8, r->tok, tid, 1, tmp, sizeof(tmp));
            if (got) content_acc.append(tmp, got);
        }
    }
    r->ring_read.store(rd, std::memory_order_release);

    if (r->done_gen_id.load(std::memory_order_acquire) == cur_gid &&
        r->ring_write.load(std::memory_order_acquire) == rd) {
        size_t fl1 = lom_utf8_stream_flush(r->think_utf8, tmp, sizeof(tmp));
        if (fl1) think_acc.append(tmp, fl1);
        size_t fl2 = lom_utf8_stream_flush(r->content_utf8, tmp, sizeof(tmp));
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

void lom_runner_free_drain(LomDrainBatch* b) {
    if (!b) return;
    free(b->thinking_utf8);
    free(b->content_utf8);
    free(b->raw_tokens);
    memset(b, 0, sizeof(*b));
}

void lom_runner_get_telemetry(LomSessionRunner* r, LomLiveTelemetry* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!r) return;
    {
        std::lock_guard<std::mutex> lk(r->tel_mtx);
        *out = r->tel;
    }
    int32_t st = r->hot_state.load(std::memory_order_acquire);
    out->state = st;
    if (st == LOM_RUNNER_DECODING || st == LOM_RUNNER_PREFILL) {
        out->generated_tokens = r->hot_gen_tokens.load(std::memory_order_acquire);
        out->thinking_tokens  = r->hot_think_tokens.load(std::memory_order_acquire);
        out->is_thinking      = r->hot_is_thinking.load(std::memory_order_acquire);
        out->thinking_sec     = LomSessionRunner::bits_to_f64(r->hot_think_sec_bits.load(std::memory_order_acquire));
        double wtps = LomSessionRunner::bits_to_f64(r->hot_wall_tps_bits.load(std::memory_order_acquire));
        if (wtps > 0.0) {
            out->decode_wall_tps = wtps;
            out->eff_bw_gbs      = LomSessionRunner::bits_to_f64(r->hot_bw_bits.load(std::memory_order_acquire));
            out->pct_hw_ceiling  = 100.0 * out->eff_bw_gbs / kRefDramCeilingGBs;
        }
    } else {
        out->seq_pos = r->hot_seq_pos.load(std::memory_order_acquire);
    }
}

void lom_runner_get_model_meta(LomSessionRunner* r, LomRunnerModelMeta* out_meta) {
    if (!out_meta) return;
    memset(out_meta, 0, sizeof(*out_meta));
    if (!r) return;
    std::lock_guard<std::mutex> lk(r->tel_mtx);
    *out_meta = r->model_meta;
    if (r->hot_state.load(std::memory_order_acquire) == LOM_RUNNER_UNLOADED ||
        r->hot_state.load(std::memory_order_acquire) == LOM_RUNNER_LOADING ||
        r->hot_state.load(std::memory_order_acquire) == LOM_RUNNER_ERROR) {
        out_meta->ready = 0;
    }
}

int32_t lom_runner_count_tokens(
    LomSessionRunner* r,
    const LomApiMessageC* messages,
    int32_t n_messages,
    const LomToolDefC* tools,
    int32_t n_tools,
    const char* reasoning_effort
) {
    if (!r || !messages || n_messages <= 0) return -1;
    auto sync = std::make_shared<ApiRequestSync>();
    {
        std::lock_guard<std::mutex> lk(r->cmd_mtx);
        RunnerCmd cmd{};
        cmd.type = CmdType::CountTokens;
        cmd.count_effort = reasoning_effort ? reasoning_effort : "";
        cmd.api_sync = sync;
        cmd.api_messages.reserve((size_t)n_messages);
        for (int32_t i = 0; i < n_messages; i++) {
            OwnedApiMessage om;
            om.role         = messages[i].role ? messages[i].role : "user";
            om.content      = messages[i].content ? messages[i].content : "";
            om.reasoning    = messages[i].reasoning_content ? messages[i].reasoning_content : "";
            om.tool_name    = messages[i].tool_name ? messages[i].tool_name : "";
            om.tool_call_id = messages[i].tool_call_id ? messages[i].tool_call_id : "";
            if (messages[i].tool_calls && messages[i].n_tool_calls > 0) {
                om.tool_calls.reserve((size_t)messages[i].n_tool_calls);
                for (int32_t j = 0; j < messages[i].n_tool_calls; j++) {
                    OwnedToolCall otc;
                    otc.id             = messages[i].tool_calls[j].id ? messages[i].tool_calls[j].id : "";
                    otc.name           = messages[i].tool_calls[j].name ? messages[i].tool_calls[j].name : "";
                    otc.arguments_json = messages[i].tool_calls[j].arguments_json ? messages[i].tool_calls[j].arguments_json : "{}";
                    om.tool_calls.push_back(std::move(otc));
                }
            }
            cmd.api_messages.push_back(std::move(om));
        }
        if (tools && n_tools > 0) {
            cmd.api_tools.reserve((size_t)n_tools);
            for (int32_t i = 0; i < n_tools; i++) {
                OwnedToolDef ot;
                ot.name            = tools[i].name ? tools[i].name : "";
                ot.description     = tools[i].description ? tools[i].description : "";
                ot.parameters_json = tools[i].parameters_json ? tools[i].parameters_json : "";
                cmd.api_tools.push_back(std::move(ot));
            }
        }
        r->cmd_queue.push_back(std::move(cmd));
    }
    r->cmd_cv.notify_one();

    std::unique_lock<std::mutex> lk(sync->mtx);
    sync->cv.wait(lk, [&]() { return sync->done; });
    return sync->token_count;
}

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
) {
    if (out_result) memset(out_result, 0, sizeof(*out_result));
    if (!r || !messages || n_messages <= 0 || !params) {
        if (out_result) {
            out_result->error_code = -1;
            snprintf(out_result->error_msg, sizeof(out_result->error_msg), "Invalid API request arguments");
        }
        return -1;
    }

    std::lock_guard<std::mutex> api_lk(r->api_call_mtx);
    int32_t st = r->hot_state.load(std::memory_order_acquire);
    if (st == LOM_RUNNER_UNLOADED || st == LOM_RUNNER_LOADING || st == LOM_RUNNER_ERROR) {
        if (out_result) {
            out_result->error_code = -1;
            snprintf(out_result->error_msg, sizeof(out_result->error_msg), "LOM Metal engine is not loaded yet");
        }
        return -1;
    }

    auto sync = std::make_shared<ApiRequestSync>();
    {
        std::lock_guard<std::mutex> lk(r->cmd_mtx);
        RunnerCmd cmd{};
        cmd.type          = CmdType::ApiComplete;
        cmd.params        = *params;
        cmd.api_token_cb  = token_cb;
        cmd.api_token_ctx = token_ctx;
        cmd.api_sync      = sync;
        cmd.api_messages.reserve((size_t)n_messages);
        for (int32_t i = 0; i < n_messages; i++) {
            OwnedApiMessage om;
            om.role                = messages[i].role ? messages[i].role : "user";
            om.content             = messages[i].content ? messages[i].content : "";
            om.reasoning           = messages[i].reasoning_content ? messages[i].reasoning_content : "";
            om.tool_name           = messages[i].tool_name ? messages[i].tool_name : "";
            om.tool_call_id        = messages[i].tool_call_id ? messages[i].tool_call_id : "";
            om.generated_think_off = messages[i].generated_think_off;
            if (messages[i].raw_tokens && messages[i].n_raw_tokens > 0) {
                om.raw_tokens.assign(messages[i].raw_tokens, messages[i].raw_tokens + messages[i].n_raw_tokens);
            }
            if (messages[i].tool_calls && messages[i].n_tool_calls > 0) {
                om.tool_calls.reserve((size_t)messages[i].n_tool_calls);
                for (int32_t j = 0; j < messages[i].n_tool_calls; j++) {
                    OwnedToolCall otc;
                    otc.id             = messages[i].tool_calls[j].id ? messages[i].tool_calls[j].id : "";
                    otc.name           = messages[i].tool_calls[j].name ? messages[i].tool_calls[j].name : "";
                    otc.arguments_json = messages[i].tool_calls[j].arguments_json ? messages[i].tool_calls[j].arguments_json : "{}";
                    om.tool_calls.push_back(std::move(otc));
                }
            }
            cmd.api_messages.push_back(std::move(om));
        }
        if (tools && n_tools > 0) {
            cmd.api_tools.reserve((size_t)n_tools);
            for (int32_t i = 0; i < n_tools; i++) {
                OwnedToolDef ot;
                ot.name            = tools[i].name ? tools[i].name : "";
                ot.description     = tools[i].description ? tools[i].description : "";
                ot.parameters_json = tools[i].parameters_json ? tools[i].parameters_json : "";
                cmd.api_tools.push_back(std::move(ot));
            }
        }
        if (images && n_images > 0) {
            cmd.images.reserve((size_t)n_images);
            for (int32_t k = 0; k < n_images; k++) {
                const auto& im = images[k];
                if (!im.rgb_data || im.width <= 0 || im.height <= 0) continue;
                OwnedAttachImage oi;
                oi.message_index = im.message_index;
                oi.width         = im.width;
                oi.height        = im.height;
                oi.max_pixels    = im.max_pixels;
                oi.cache_key     = (im.cache_key && im.cache_key[0])
                    ? std::string(im.cache_key)
                    : ("api_img_" + std::to_string(k));
                size_t nbytes = (size_t)im.width * (size_t)im.height * 3u;
                oi.rgb.assign(im.rgb_data, im.rgb_data + nbytes);
                cmd.images.push_back(std::move(oi));
            }
        }
        r->cmd_queue.push_back(std::move(cmd));
    }
    r->cmd_cv.notify_one();

    std::unique_lock<std::mutex> lk(sync->mtx);
    sync->cv.wait(lk, [&]() { return sync->done; });
    if (out_result) *out_result = sync->result;
    return sync->result.error_code;
}

} // extern "C"

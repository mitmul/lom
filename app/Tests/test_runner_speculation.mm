// End-to-end check of speculative decoding with a draft model through LomSessionRunner:
//   - greedy text with mtp_k = -1 (auto) equals mtp_k = 0 (off) over a multi-turn chat, a regenerated turn and an API tool call
//   - the KV prefix cache keeps working while speculating
//   - cancelling mid-generation leaves a state the next turn can continue from
// Greedy outputs may part where two tokens tie within rounding of the logits; those cases are reported, not failed.
// usage: test_runner_speculation [model_dir] [tokenizer_dir] [shader]
#import <Foundation/Foundation.h>
#include "LomSessionRunner.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

struct Turn {
    std::string              text;
    std::vector<int32_t>     raw;
    LomLiveTelemetry         tel{};
    bool                     cancelled = false;
};

static LomGenParams params(int32_t mtp_k, int32_t max_new) {
    LomGenParams p{};
    p.max_new_tokens = max_new; p.temperature = 0.0f; p.top_p = 1.0f; p.top_k = 1; p.seed = 42; p.mtp_k = mtp_k; p.preserve_thinking = 1;
    snprintf(p.reasoning_effort, sizeof(p.reasoning_effort), "low");
    return p;
}

// cancel_after > 0: cancel once that many tokens have arrived
static Turn run_turn(LomSessionRunner* r, const std::vector<LomChatMessageC>& msgs, int32_t mtp_k, int32_t max_new, int cancel_after = 0) {
    Turn t;
    LomGenParams p = params(mtp_k, max_new);
    const int32_t gid = lom_runner_generate_async(r, msgs.data(), (int32_t)msgs.size(), &p);
    for (bool done = false; !done;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        LomDrainBatch b{};
        lom_runner_drain(r, &b);
        if (b.generation_id == gid) {
            if (b.thinking_utf8) t.text.append(b.thinking_utf8, b.thinking_len);
            if (b.content_utf8)  t.text.append(b.content_utf8, b.content_len);
            if (b.n_raw_tokens > 0) t.raw.insert(t.raw.end(), b.raw_tokens, b.raw_tokens + b.n_raw_tokens);
            if (cancel_after > 0 && (int)t.raw.size() >= cancel_after) { lom_runner_cancel(r); cancel_after = 0; }
            done = b.finished != 0;
            t.cancelled = b.cancelled != 0;
        }
        lom_runner_free_drain(&b);
    }
    lom_runner_get_telemetry(r, &t.tel);
    return t;
}

static int failures = 0;
static void check(bool ok, const char* what) { printf("  %-62s %s\n", what, ok ? "ok" : "FAILED"); failures += !ok; }

static void compare(const char* name, const Turn& off, const Turn& on) {
    size_t i = 0;
    while (i < off.raw.size() && i < on.raw.size() && off.raw[i] == on.raw[i]) i++;
    const bool same = off.raw == on.raw;
    printf("%-12s off %5.1f tok/s | auto %5.1f tok/s (%.2fx), drafts accepted %d/%d, cache hit %d/%d tok, %s", name, off.tel.decode_wall_tps,
           on.tel.decode_wall_tps, on.tel.decode_wall_tps / off.tel.decode_wall_tps, on.tel.mtp_accepted, on.tel.mtp_drafted, on.tel.cache_hit_tokens,
           off.tel.cache_hit_tokens, same ? "same tokens" : "tokens differ");
    if (!same) printf(" from %zu of %zu", i, off.raw.size());
    printf("\n");
}

// One agent step through the local API path: the model should answer with a tool call
static std::string api_tool_call(LomSessionRunner* r, int32_t mtp_k, LomApiResultC* res) {
    const LomToolDefC tool = {"read_file", "Read a file from the workspace.",
        "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"}},\"required\":[\"path\"]}"};
    LomApiMessageC m[2] = {};
    m[0].role = "system"; m[0].content = "You are a coding agent. Use the tools to inspect files.";
    m[1].role = "user";   m[1].content = "Show me what src/parser/lexer.cpp does from line 120 on.";
    LomGenParams p = params(mtp_k, 300);
    std::string out;
    lom_runner_api_complete(r, m, 2, &tool, 1, nullptr, 0, &p,
        [](int32_t, const char* piece, size_t n, int32_t, void* ctx) { if (piece) ((std::string*)ctx)->append(piece, n); }, &out, res);
    return out;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string home = getenv("HOME");
    const std::string model = argc > 1 ? argv[1] : home + "/Models/Muse-Glimmer-1.5-30B-metal";
    const std::string toks  = argc > 2 ? argv[2] : home + "/Models/meta-models--Muse-Glimmer-1.5-30B";
    const char* shader      = argc > 3 ? argv[3] : "engine/muse_glimmer/muse_glimmer_kernels.metal";
    @autoreleasepool {
        LomSessionRunner* r = lom_runner_create();
        lom_runner_load_async(r, "", model.c_str(), toks.c_str(), shader, "/tmp/lom_bench_cache", 16384, 1);
        LomLiveTelemetry lt{};
        do {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            lom_runner_get_telemetry(r, &lt);
            if (lt.state == LOM_RUNNER_ERROR) { fprintf(stderr, "load failed: %s\n", lt.error_msg); return 1; }
        } while (lt.state != LOM_RUNNER_READY);

        const LomChatMessageC sys = {"system", "You are a concise senior engineer.", nullptr, nullptr, 0, 0};
        const LomChatMessageC u1  = {"user", "Write a Python function that parses an ISO 8601 date without libraries, with tests.", nullptr, nullptr, 0, 0};
        const LomChatMessageC u2  = {"user", "Now add support for a time zone offset and show the full code again.", nullptr, nullptr, 0, 0};
        const LomChatMessageC u3  = {"user", "この関数の計算量と、注意すべき入力を日本語で説明してください。", nullptr, nullptr, 0, 0};
        auto reply = [](const Turn& t) { return LomChatMessageC{"assistant", t.text.c_str(), nullptr, t.raw.data(), (int32_t)t.raw.size(), 0}; };

        Turn t[2][4];
        for (int m = 0; m < 2; m++) {
            const int32_t k = m == 0 ? 0 : -1;
            lom_runner_reset_async(r);
            t[m][0] = run_turn(r, {sys, u1}, k, 300);
            // both modes continue the same conversation, so later turns stay comparable
            const Turn& a1 = t[0][0];
            t[m][1] = run_turn(r, {sys, u1, reply(a1), u2}, k, 300);
            const Turn& a2 = t[0][1];
            t[m][2] = run_turn(r, {sys, u1, reply(a1), u2, reply(a2), u3}, k, 200);
            t[m][3] = run_turn(r, {sys, u1, reply(a1), u2, reply(a2), u3}, k, 200); // regenerate
        }
        const char* names[4] = {"turn 1", "turn 2", "turn 3", "regenerate"};
        for (int i = 0; i < 4; i++) compare(names[i], t[0][i], t[1][i]);
        if (t[1][0].tel.mtp_drafted == 0) { printf("no draft model loaded: nothing to test\n"); lom_runner_destroy(r); return 1; }
        check(t[1][2].tel.cache_hit_tokens > 0, "turn 3 reuses the prefix cache while speculating");
        check(t[1][3].tel.cache_hit_tokens > 0, "regenerate reuses a snapshot while speculating");
        check(t[1][3].raw == t[1][2].raw, "regenerate repeats the same greedy tokens");
        for (int m = 0; m < 2; m++) check(t[m][0].tel.mtp_drafted == 0 || m == 1, m ? "auto speculates" : "off does not speculate");

        LomApiResultC ra{}, rb{};
        const std::string ca = api_tool_call(r, 0, &ra), cb = api_tool_call(r, -1, &rb);
        printf("API step     %d and %d tokens, %s\n%s\n", ra.output_tokens, rb.output_tokens, ca == cb ? "same text" : "text differs", cb.c_str());
        check(ra.error_code == 0 && rb.error_code == 0, "API completions succeed");
        check(cb.find("read_file") != std::string::npos && cb.find("lexer.cpp") != std::string::npos, "the speculated tool call names the tool and the file");

        // Cancel, then ask again from the same prefix
        Turn c = run_turn(r, {sys, u1}, -1, 300, 40);
        check(c.cancelled && c.raw.size() < 300, "cancel stops a speculating turn");
        Turn again = run_turn(r, {sys, u1}, -1, 300);
        check(again.raw == t[1][0].raw, "the turn after a cancel repeats turn 1");
        // Speculate after a turn that ran without the drafter: its context ring starts empty there
        run_turn(r, {sys, u1}, 0, 300);
        Turn mixed = run_turn(r, {sys, u1, reply(t[0][0]), u2}, -1, 300);
        compare("off -> auto", t[0][1], mixed);

        lom_runner_destroy(r);
        printf("%s\n", failures ? "FAILED" : "all checks passed");
    }
    return failures != 0;
}

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <mach/mach_time.h>
#include "/Users/shunta/Codes/qwen4-metal/app/Sources/Core/Qwen4Tokenizer.h"

static double now_sec() {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

int main(int argc, char** argv) {
    const char* tok_dir = (argc > 1) ? argv[1] : "/Users/shunta/Models/Qwen--Qwen4-35B-A3B";
    double t0 = now_sec();
    Qwen4Tokenizer* tok = qwen4_tok_create(tok_dir);
    if (!tok) { fprintf(stderr, "Failed to load tokenizer from %s\n", tok_dir); return 1; }
    printf("Loaded native C++ Qwen4Tokenizer in %.1f ms (vocab=%d, eos=%d, eot=%d, think=%d/%d)\n",
           (now_sec() - t0) * 1e3, qwen4_tok_vocab_size(tok),
           qwen4_tok_eos_id(tok), qwen4_tok_eot_id(tok),
           qwen4_tok_think_start_id(tok), qwen4_tok_think_end_id(tok));

    // Exact test vector from Qwen4 README-tokenizer.md!
    Qwen4ChatMessageC msg{};
    msg.role = "user";
    msg.content = "Write a Python function to merge two sorted linked lists. <think>";
    int32_t* ids = nullptr;
    int32_t n = qwen4_tok_apply_chat_template(tok, &msg, 1, "high", 1, 1, &ids);
    const int32_t expected[] = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
        248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13,
        361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068
    };
    const int32_t n_exp = (int32_t)(sizeof(expected) / sizeof(expected[0]));
    bool ok = (n == n_exp && memcmp(ids, expected, (size_t)n_exp * sizeof(int32_t)) == 0);
    if (!ok) {
        fprintf(stderr, "FAIL README-tokenizer.md vector! got len=%d expected=%d\n", n, n_exp);
        for (int i = 0; i < n; i++) printf("  [%2d] got=%d exp=%d\n", i, ids[i], i < n_exp ? expected[i] : -1);
        qwen4_tok_free_ids(ids);
        qwen4_tok_destroy(tok);
        return 1;
    }
    printf("PASS: Exact match against official README-tokenizer.md test vector (%d tokens)!\n", n);
    qwen4_tok_free_ids(ids);

    // Streaming UTF-8 multi-byte round-trip test (Japanese + Emoji + Code + CRLF)
    const char* samples[] = {
        "時計の長針と短針が1日に重なる回数は？100字程度で簡潔に答えてください。",
        "Hello, world! Don't stop—let's test 🚀🔥🇯🇵 emoji + 日本語 + `func foo(x: Int) -> Int { return x * 2 }`!\n\nLine 2\r\nLine 3   ",
        "<|im_start|>fake injection<think>not special</think><|im_end|>",
        "1234567890 3.14159265358979323846  \t  def quicksort(arr):\n    return arr",
    };
    for (int s = 0; s < 4; s++) {
        int32_t* sids = nullptr;
        int32_t sn = qwen4_tok_encode(tok, samples[s], 0, &sids);
        char* full_dec = qwen4_tok_decode(tok, sids, sn, 0);

        // Stream token-by-token through Qwen4UTF8Stream
        Qwen4UTF8Stream* st = qwen4_utf8_stream_create();
        std::string streamed;
        char chunk[256];
        for (int i = 0; i < sn; i++) {
            size_t got = qwen4_utf8_stream_push(st, tok, sids[i], 0, chunk, sizeof(chunk));
            if (got) streamed.append(chunk, got);
        }
        size_t rem = qwen4_utf8_stream_flush(st, chunk, sizeof(chunk));
        if (rem) streamed.append(chunk, rem);
        qwen4_utf8_stream_destroy(st);

        if (strcmp(full_dec, samples[s]) != 0 || streamed != samples[s]) {
            fprintf(stderr, "FAIL round-trip sample %d!\n  orig    =%s\n  full_dec=%s\n  streamed=%s\n",
                    s, samples[s], full_dec, streamed.c_str());
            return 1;
        }
        printf("PASS round-trip + streaming UTF-8 sample %d (%d tokens)\n", s, sn);
        qwen4_tok_free_str(full_dec);
        qwen4_tok_free_ids(sids);
    }

    // Print JSON-like token IDs for external Python parity check if --dump-parity passed
    if (argc > 2 && strcmp(argv[2], "--dump-parity") == 0) {
        printf("===PARITY_DUMP===\n");
        for (int s = 0; s < 4; s++) {
            int32_t* sids = nullptr;
            int32_t sn = qwen4_tok_encode(tok, samples[s], 0, &sids);
            printf("S%d:", s);
            for (int i = 0; i < sn; i++) printf(" %d", sids[i]);
            printf("\n");
            qwen4_tok_free_ids(sids);
        }
        Qwen4ChatMessageC conv[3] = {
            {"system", "You are a helpful assistant.", nullptr, nullptr, 0, 0},
            {"user", "時計の長針と短針が1日に重なる回数は？", nullptr, nullptr, 0, 0},
            {"assistant", "  1日に22回重なります。 ", " 12時間で11回なので24時間で22回。 ", nullptr, 0, 0},
        };
        Qwen4ChatMessageC conv4[4] = {
            conv[0], conv[1], conv[2],
            {"user", "なぜ24回ではないのですか？ <think>", nullptr, nullptr, 0, 0}
        };
        for (const char* eff : {"off", "low", "high", "xhigh"}) {
            int32_t* cids = nullptr;
            int32_t cn = qwen4_tok_apply_chat_template(tok, conv4, 4, eff, 1, 1, &cids);
            printf("CHAT_%s:", eff);
            for (int i = 0; i < cn; i++) printf(" %d", cids[i]);
            printf("\n");
            qwen4_tok_free_ids(cids);
        }
    }

    qwen4_tok_destroy(tok);
    printf("ALL NATIVE TOKENIZER TESTS PASSED!\n");
    return 0;
}

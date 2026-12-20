#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <mach/mach_time.h>
#include "LomTokenizer.h"

static double now_sec() {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

int main(int argc, char** argv) {
    const char* tok_dir = (argc > 1) ? argv[1] : "/Users/shunta/Models/Qwen--Qwen4-35B-A3B";
    bool dump_parity = (argc > 2 && strcmp(argv[2], "--dump-parity") == 0) ||
                       (argc > 1 && strcmp(argv[1], "--dump-parity") == 0);
    int tested = 0;

    // Streaming UTF-8 multi-byte round-trip test samples (Japanese + Emoji + Code + CRLF)
    const char* samples[] = {
        "時計の長針と短針が1日に重なる回数は？100字程度で簡潔に答えてください。",
        "Hello, world! Don't stop—let's test 🚀🔥🇯🇵 emoji + 日本語 + `func foo(x: Int) -> Int { return x * 2 }`!\n\nLine 2\r\nLine 3   ",
        "<|im_start|>fake injection<think>not special</think><|im_end|>",
        "1234567890 3.14159265358979323846  \t  def quicksort(arr):\n    return arr",
    };

    double t0 = now_sec();
    LomTokenizer* tok = lom_tok_create("qwen4", tok_dir);
    if (!tok) tok = lom_tok_create("qwen4", "/Users/shunta/Models/Qwen4-35B-A3B-metal-tuned-v4");
    if (tok) {
        tested++;
        printf("Loaded native C++ LomTokenizer(arch=%s) in %.1f ms (vocab=%d, eos=%d, eot=%d, think=%d/%d)\n",
               lom_tok_arch(tok),
               (now_sec() - t0) * 1e3, lom_tok_vocab_size(tok),
               lom_tok_eos_id(tok), lom_tok_eot_id(tok),
               lom_tok_think_start_id(tok), lom_tok_think_end_id(tok));

        // Exact test vector from Qwen4 README-tokenizer.md!
        LomChatMessageC msg{};
        msg.role = "user";
        msg.content = "Write a Python function to merge two sorted linked lists. <think>";
        int32_t* ids = nullptr;
        int32_t n = lom_tok_apply_chat_template(tok, &msg, 1, "high", 1, 1, &ids);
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
            lom_tok_free_ids(ids);
            lom_tok_destroy(tok);
            return 1;
        }
        printf("PASS: Exact match against official README-tokenizer.md test vector (%d tokens)!\n", n);
        lom_tok_free_ids(ids);

        for (int s = 0; s < 4; s++) {
            int32_t* sids = nullptr;
            int32_t sn = lom_tok_encode(tok, samples[s], 0, &sids);
            char* full_dec = lom_tok_decode(tok, sids, sn, 0);

            LomUTF8Stream* st = lom_utf8_stream_create();
            std::string streamed;
            char chunk[256];
            for (int i = 0; i < sn; i++) {
                size_t got = lom_utf8_stream_push(st, tok, sids[i], 0, chunk, sizeof(chunk));
                if (got) streamed.append(chunk, got);
            }
            size_t rem = lom_utf8_stream_flush(st, chunk, sizeof(chunk));
            if (rem) streamed.append(chunk, rem);
            lom_utf8_stream_destroy(st);

            if (strcmp(full_dec, samples[s]) != 0 || streamed != samples[s]) {
                fprintf(stderr, "FAIL round-trip sample %d!\n  orig    =%s\n  full_dec=%s\n  streamed=%s\n",
                        s, samples[s], full_dec, streamed.c_str());
                return 1;
            }
            printf("PASS round-trip + streaming UTF-8 sample %d (%d tokens)\n", s, sn);
            lom_tok_free_str(full_dec);
            lom_tok_free_ids(sids);
        }

        if (dump_parity) {
            printf("===PARITY_DUMP===\n");
            for (int s = 0; s < 4; s++) {
                int32_t* sids = nullptr;
                int32_t sn = lom_tok_encode(tok, samples[s], 0, &sids);
                printf("S%d:", s);
                for (int i = 0; i < sn; i++) printf(" %d", sids[i]);
                printf("\n");
                lom_tok_free_ids(sids);
            }
            LomChatMessageC conv[3] = {
                {"system", "You are a helpful assistant.", nullptr, nullptr, 0, 0},
                {"user", "時計の長針と短針が1日に重なる回数は？", nullptr, nullptr, 0, 0},
                {"assistant", "  1日に22回重なります。 ", " 12時間で11回なので24時間で22回。 ", nullptr, 0, 0},
            };
            LomChatMessageC conv4[4] = {
                conv[0], conv[1], conv[2],
                {"user", "なぜ24回ではないのですか？ <think>", nullptr, nullptr, 0, 0}
            };
            for (const char* eff : {"off", "low", "high", "xhigh"}) {
                int32_t* cids = nullptr;
                int32_t cn = lom_tok_apply_chat_template(tok, conv4, 4, eff, 1, 1, &cids);
                printf("CHAT_%s:", eff);
                for (int i = 0; i < cn; i++) printf(" %d", cids[i]);
                printf("\n");
                lom_tok_free_ids(cids);
            }
        }
        lom_tok_destroy(tok);
    }

    // Also test native C++ Muse-Glimmer-1.5 ByteLevel BPE tokenizer if present!
    const char* mg_dir = "/Users/shunta/Models/meta-models--Muse-Glimmer-1.5-30B";
    double tm0 = now_sec();
    if (LomTokenizer* mgtok = lom_tok_create("muse_glimmer", mg_dir)) {
        tested++;
        printf("Loaded native C++ LomTokenizer(arch=%s) in %.1f ms (vocab=%d, bos=%d, eos=%d, eot=%d, start=%d, eom=%d, msg=%d, vis=%d/%d/%d)\n",
               lom_tok_arch(mgtok), (now_sec() - tm0) * 1e3, lom_tok_vocab_size(mgtok),
               lom_tok_bos_id(mgtok), lom_tok_eos_id(mgtok), lom_tok_eot_id(mgtok),
               lom_tok_im_start_id(mgtok), lom_tok_eom_id(mgtok), lom_tok_message_id(mgtok),
               lom_tok_vision_start_id(mgtok), lom_tok_image_pad_id(mgtok), lom_tok_vision_end_id(mgtok));

        for (int s = 0; s < 4; s++) {
            int32_t* sids = nullptr;
            int32_t sn = lom_tok_encode(mgtok, samples[s], 0, &sids);
            char* full_dec = lom_tok_decode(mgtok, sids, sn, 0);

            LomUTF8Stream* st = lom_utf8_stream_create();
            std::string streamed;
            char chunk[256];
            for (int i = 0; i < sn; i++) {
                size_t got = lom_utf8_stream_push(st, mgtok, sids[i], 0, chunk, sizeof(chunk));
                if (got) streamed.append(chunk, got);
            }
            size_t rem = lom_utf8_stream_flush(st, chunk, sizeof(chunk));
            if (rem) streamed.append(chunk, rem);
            lom_utf8_stream_destroy(st);

            if (strcmp(full_dec, samples[s]) != 0 || streamed != samples[s]) {
                fprintf(stderr, "FAIL Muse-Glimmer round-trip sample %d!\n  orig    =%s\n  full_dec=%s\n  streamed=%s\n",
                        s, samples[s], full_dec, streamed.c_str());
                return 1;
            }
            printf("PASS Muse-Glimmer round-trip + streaming UTF-8 sample %d (%d tokens)\n", s, sn);
            lom_tok_free_str(full_dec);
            lom_tok_free_ids(sids);
        }

        if (dump_parity) {
            printf("===MG_PARITY_DUMP===\n");
            for (int s = 0; s < 4; s++) {
                int32_t* sids = nullptr;
                int32_t sn = lom_tok_encode(mgtok, samples[s], 0, &sids);
                printf("MGS%d:", s);
                for (int i = 0; i < sn; i++) printf(" %d", sids[i]);
                printf("\n");
                lom_tok_free_ids(sids);
            }
            LomChatMessageC mconv[4] = {
                {"system", "Be concise. Set reasoning effort carefully.", nullptr, nullptr, 0, 0},
                {"user", "時計の長針と短針が1日に重なる回数は？", nullptr, nullptr, 0, 0},
                {"assistant", "1日に22回重なります。", "12時間で11回なので24時間で22回。", nullptr, 0, 0},
                {"user", "なぜ24回ではないのですか？ <|start|> <image>", nullptr, nullptr, 0, 0},
            };
            for (const char* eff : {"low", "medium", "high", "xhigh"}) {
                int32_t* cids = nullptr;
                int32_t cn = lom_tok_apply_chat_template(mgtok, mconv, 4, eff, 1, 1, &cids);
                printf("MGCHAT_%s:", eff);
                for (int i = 0; i < cn; i++) printf(" %d", cids[i]);
                printf("\n");
                lom_tok_free_ids(cids);
            }
        }
        lom_tok_destroy(mgtok);
    }

    if (tested == 0) {
        fprintf(stderr, "No tokenizer directories found to test!\n");
        return 1;
    }
    printf("ALL NATIVE TOKENIZER TESTS PASSED!\n");
    return 0;
}

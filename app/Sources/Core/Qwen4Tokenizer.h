#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Qwen4Tokenizer Qwen4Tokenizer;
typedef struct Qwen4UTF8Stream Qwen4UTF8Stream;

typedef struct {
    const char*    role;              // "system", "user", "assistant"
    const char*    content;           // UTF-8 text (nullable)
    const char*    reasoning_content; // UTF-8 reasoning text for assistant turns (nullable)
    const int32_t* raw_tokens;        // optional exact generated tokens (excluding <|im_end|>) for 100% prefix cache hit
    int32_t        n_raw_tokens;      // 0 if unavailable
    int32_t        generated_think_off; // 1 if generated with reasoning_effort=="off" (prefilled <think></think>)
} Qwen4ChatMessageC;

// Load from directory containing tiktoken.model and tokenizer_config.json
Qwen4Tokenizer* qwen4_tok_create(const char* tokenizer_dir);
void            qwen4_tok_destroy(Qwen4Tokenizer* tok);

int32_t qwen4_tok_vocab_size(const Qwen4Tokenizer* tok);
int32_t qwen4_tok_eos_id(const Qwen4Tokenizer* tok);         // <|im_end|>
int32_t qwen4_tok_eot_id(const Qwen4Tokenizer* tok);         // <|endoftext|>
int32_t qwen4_tok_im_start_id(const Qwen4Tokenizer* tok);    // <|im_start|>
int32_t qwen4_tok_think_start_id(const Qwen4Tokenizer* tok);  // <think>
int32_t qwen4_tok_think_end_id(const Qwen4Tokenizer* tok);    // </think>
int32_t qwen4_tok_vision_start_id(const Qwen4Tokenizer* tok); // <|vision_start|>
int32_t qwen4_tok_vision_end_id(const Qwen4Tokenizer* tok);   // <|vision_end|>
int32_t qwen4_tok_image_pad_id(const Qwen4Tokenizer* tok);    // <|image_pad|>
int     qwen4_tok_is_special(const Qwen4Tokenizer* tok, int32_t token_id);

// Encode UTF-8 text segment into newly allocated int32_t array (caller frees with qwen4_tok_free_ids).
// Returns token count, or -1 on error.
int32_t qwen4_tok_encode(
    const Qwen4Tokenizer* tok,
    const char* utf8_text,
    int allow_special,
    int32_t** out_ids
);

// Official Qwen4 Chat Protocol encoder (100% parity with encoding_qwen4.py).
// reasoning_effort: "off", "low", "high", or "xhigh" (defaults to "off" if NULL).
int32_t qwen4_tok_apply_chat_template(
    const Qwen4Tokenizer* tok,
    const Qwen4ChatMessageC* messages,
    int32_t n_messages,
    const char* reasoning_effort,
    int add_generation_prompt,
    int preserve_thinking,
    int32_t** out_ids
);

// Multimodal chat template encoder (exact parity with encoding_qwen4.py + processing_qwen4.py).
// msg_image_counts[i] (nullable): array of length msg_n_images[i] giving exact <|image_pad|> token
// counts for each image attached to messages[i] (emitted before user text as
// <|vision_start|> + N*<|image_pad|> + <|vision_end|>).
// out_image_offsets (nullable): receives exact starting index in (*out_ids) of each image's first
// <|image_pad|> token (buffer must hold sum of msg_n_images[0..n_messages-1]).
int32_t qwen4_tok_apply_chat_template_mm(
    const Qwen4Tokenizer* tok,
    const Qwen4ChatMessageC* messages,
    int32_t n_messages,
    const int32_t* const* msg_image_counts,
    const int32_t* msg_n_images,
    const char* reasoning_effort,
    int add_generation_prompt,
    int preserve_thinking,
    int32_t** out_ids,
    int32_t* out_image_offsets
);

void qwen4_tok_free_ids(int32_t* ids);

// Decode token IDs to newly allocated null-terminated UTF-8 string (caller frees with qwen4_tok_free_str).
char* qwen4_tok_decode(
    const Qwen4Tokenizer* tok,
    const int32_t* ids,
    int32_t n_ids,
    int skip_special_tokens
);
void qwen4_tok_free_str(char* s);

// Zero-allocation fast byte pointer lookup for a single token ID (valid for lifetime of tok)
const char* qwen4_tok_piece_bytes(const Qwen4Tokenizer* tok, int32_t token_id, size_t* out_len);

// Stateful streaming UTF-8 decoder (handles multi-byte CJK/emoji split across tokens with zero corruption)
Qwen4UTF8Stream* qwen4_utf8_stream_create(void);
void             qwen4_utf8_stream_destroy(Qwen4UTF8Stream* st);
void             qwen4_utf8_stream_reset(Qwen4UTF8Stream* st);
// Appends bytes for token_id and writes complete valid UTF-8 bytes into out_buf (null-terminated).
// Returns number of UTF-8 bytes written (excluding null terminator).
size_t qwen4_utf8_stream_push(
    Qwen4UTF8Stream* st,
    const Qwen4Tokenizer* tok,
    int32_t token_id,
    int skip_special,
    char* out_buf,
    size_t out_cap
);
size_t qwen4_utf8_stream_flush(Qwen4UTF8Stream* st, char* out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

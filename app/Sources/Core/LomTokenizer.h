#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// LOM — LLMs Optimized for Metal
// Unified Native C++ Multi-Model Tokenizer & Streaming UTF-8 Decoder API
// ============================================================================

typedef struct LomTokenizer LomTokenizer;
typedef struct LomUTF8Stream LomUTF8Stream;

typedef struct {
    const char*    role;                // "system", "user", "assistant"
    const char*    content;             // UTF-8 text (nullable)
    const char*    reasoning_content;   // UTF-8 reasoning text for assistant turns (nullable)
    const int32_t* raw_tokens;          // optional exact generated tokens (excluding EOS) for 100% prefix cache hit
    int32_t        n_raw_tokens;        // 0 if unavailable
    int32_t        generated_think_off; // 1 if generated with reasoning_effort=="off"
} LomChatMessageC;

typedef struct {
    const char* name;                   // function / tool name
    const char* description;            // nullable UTF-8 description
    const char* parameters_json;        // nullable JSON Schema object string
} LomToolDefC;

typedef struct {
    const char* id;                     // nullable call id (e.g. "toolu_...", "call_...")
    const char* name;                   // function / tool name
    const char* arguments_json;         // JSON object string (nullable -> {})
} LomToolCallC;

typedef struct {
    const char*         role;                // "system", "developer", "user", "assistant", "tool"
    const char*         content;             // UTF-8 text (nullable)
    const char*         reasoning_content;   // UTF-8 reasoning text for assistant turns (nullable)
    const char*         tool_name;           // for role=="tool" (nullable; resolved via tool_call_id if NULL)
    const char*         tool_call_id;        // for role=="tool" (nullable)
    const LomToolCallC* tool_calls;          // for role=="assistant" (nullable)
    int32_t             n_tool_calls;        // 0 if none
    const int32_t*      raw_tokens;          // optional exact generated tokens (excluding EOS)
    int32_t             n_raw_tokens;        // 0 if unavailable
    int32_t             generated_think_off; // 1 if generated with reasoning_effort=="off"
} LomApiMessageC;

// Load a tokenizer for the given architecture (e.g. "qwen4"; NULL auto-detects from tokenizer_dir).
LomTokenizer* lom_tok_create(const char* arch, const char* tokenizer_dir);
void          lom_tok_destroy(LomTokenizer* tok);

const char* lom_tok_arch(const LomTokenizer* tok);
int32_t     lom_tok_vocab_size(const LomTokenizer* tok);
int32_t     lom_tok_bos_id(const LomTokenizer* tok);          // e.g. <|begin_of_text|> (-1 if unused)
int32_t     lom_tok_eos_id(const LomTokenizer* tok);          // e.g. <|im_end|> or <|eot|>
int32_t     lom_tok_eot_id(const LomTokenizer* tok);          // e.g. <|endoftext|> or <|end_of_text|>
int32_t     lom_tok_im_start_id(const LomTokenizer* tok);     // e.g. <|im_start|> or <|start|> (-1 if unused)
int32_t     lom_tok_eom_id(const LomTokenizer* tok);          // e.g. <|eom|> (-1 if unused)
int32_t     lom_tok_message_id(const LomTokenizer* tok);      // e.g. <|message|> (-1 if unused)
int32_t     lom_tok_think_start_id(const LomTokenizer* tok);  // e.g. <think> (-1 if unused)
int32_t     lom_tok_think_end_id(const LomTokenizer* tok);    // e.g. </think> (-1 if unused)
int32_t     lom_tok_tool_call_open_id(const LomTokenizer* tok);  // e.g. <tool_call> (-1 if unused)
int32_t     lom_tok_tool_call_close_id(const LomTokenizer* tok); // e.g. </tool_call> (-1 if unused)
int32_t     lom_tok_vision_start_id(const LomTokenizer* tok); // e.g. <|vision_start|> or <|image_start|> (-1 if unused)
int32_t     lom_tok_vision_end_id(const LomTokenizer* tok);   // e.g. <|vision_end|> or <|image_end|> (-1 if unused)
int32_t     lom_tok_image_pad_id(const LomTokenizer* tok);    // e.g. <|image_pad|> or <|patch|> (-1 if unused)
int         lom_tok_is_special(const LomTokenizer* tok, int32_t token_id);

// Encode UTF-8 text segment into newly allocated int32_t array (caller frees with lom_tok_free_ids).
// Returns token count, or -1 on error.
int32_t lom_tok_encode(
    const LomTokenizer* tok,
    const char* utf8_text,
    int allow_special,
    int32_t** out_ids
);

// Architecture-specific chat template encoder (for Qwen4: 100% parity with encoding_qwen4.py).
// reasoning_effort: "off", "low", "high", or "xhigh" (defaults to "off" if NULL).
int32_t lom_tok_apply_chat_template(
    const LomTokenizer* tok,
    const LomChatMessageC* messages,
    int32_t n_messages,
    const char* reasoning_effort,
    int add_generation_prompt,
    int preserve_thinking,
    int32_t** out_ids
);

// Multimodal chat template encoder.
// msg_image_counts[i] (nullable): array of length msg_n_images[i] giving exact vision pad token
// counts for each image attached to messages[i].
// out_image_offsets (nullable): receives exact starting index in (*out_ids) of each image's first
// vision pad token (buffer must hold sum of msg_n_images[0..n_messages-1]).
int32_t lom_tok_apply_chat_template_mm(
    const LomTokenizer* tok,
    const LomChatMessageC* messages,
    int32_t n_messages,
    const int32_t* const* msg_image_counts,
    const int32_t* msg_n_images,
    const char* reasoning_effort,
    int add_generation_prompt,
    int preserve_thinking,
    int32_t** out_ids,
    int32_t* out_image_offsets
);

// Tool-aware + multimodal chat template encoder (exact parity with Muse-Glimmer ATEM & Qwen4 XML tool protocols).
int32_t lom_tok_apply_chat_template_tools(
    const LomTokenizer* tok,
    const LomApiMessageC* messages,
    int32_t n_messages,
    const LomToolDefC* tools,
    int32_t n_tools,
    const int32_t* const* msg_image_counts,
    const int32_t* msg_n_images,
    const char* reasoning_effort,
    int add_generation_prompt,
    int preserve_thinking,
    int32_t** out_ids,
    int32_t* out_image_offsets
);

void lom_tok_free_ids(int32_t* ids);

// Decode token IDs to newly allocated null-terminated UTF-8 string (caller frees with lom_tok_free_str).
char* lom_tok_decode(
    const LomTokenizer* tok,
    const int32_t* ids,
    int32_t n_ids,
    int skip_special_tokens
);
void lom_tok_free_str(char* s);

// Zero-allocation fast byte pointer lookup for a single token ID (valid for lifetime of tok)
const char* lom_tok_piece_bytes(const LomTokenizer* tok, int32_t token_id, size_t* out_len);

// Stateful streaming UTF-8 decoder (handles multi-byte CJK/emoji split across tokens with zero corruption)
LomUTF8Stream* lom_utf8_stream_create(void);
void           lom_utf8_stream_destroy(LomUTF8Stream* st);
void           lom_utf8_stream_reset(LomUTF8Stream* st);

// Appends bytes for token_id and writes complete valid UTF-8 bytes into out_buf (null-terminated).
// Returns number of UTF-8 bytes written (excluding null terminator).
size_t lom_utf8_stream_push(
    LomUTF8Stream* st,
    const LomTokenizer* tok,
    int32_t token_id,
    int skip_special,
    char* out_buf,
    size_t out_cap
);
size_t lom_utf8_stream_flush(LomUTF8Stream* st, char* out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

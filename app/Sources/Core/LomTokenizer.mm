#import <Foundation/Foundation.h>
#include "LomTokenizer.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <strings.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

static constexpr uint32_t kNoRank = std::numeric_limits<uint32_t>::max();
static constexpr uint64_t kEmptyMergeKey = std::numeric_limits<uint64_t>::max();

enum class LomTokenizerKind {
    Qwen4Tiktoken = 0,
    MuseGlimmerBPE = 1,
};

// Flat open-addressed hash table for HuggingFace BPE (id_a, id_b) -> (rank, merged_id) (~12ns lookup!)
struct MergeHashMap {
    struct Slot {
        uint64_t key       = kEmptyMergeKey;
        uint32_t rank      = kNoRank;
        int32_t  merged_id = -1;
    };
    std::vector<Slot> slots;
    size_t mask = 0;

    void init(size_t expected_entries) {
        size_t cap = 1024;
        while (cap < expected_entries * 2u) cap <<= 1;
        slots.assign(cap, Slot{});
        mask = cap - 1u;
    }

    static inline size_t hash_key(uint64_t k) noexcept {
        k ^= k >> 30;
        k *= 0xbf58476d1ce4e5b9ULL;
        k ^= k >> 27;
        return (size_t)k;
    }

    void insert_if_absent(uint64_t key, uint32_t rank, int32_t merged_id) {
        size_t idx = hash_key(key) & mask;
        while (true) {
            if (slots[idx].key == kEmptyMergeKey) {
                slots[idx] = {key, rank, merged_id};
                return;
            }
            if (slots[idx].key == key) return; // keep earliest (lowest) rank
            idx = (idx + 1u) & mask;
        }
    }

    inline bool lookup(uint64_t key, uint32_t& out_rank, int32_t& out_merged) const noexcept {
        if (slots.empty()) return false;
        size_t idx = hash_key(key) & mask;
        while (true) {
            uint64_t k = slots[idx].key;
            if (k == key) {
                out_rank   = slots[idx].rank;
                out_merged = slots[idx].merged_id;
                return true;
            }
            if (k == kEmptyMergeKey) return false;
            idx = (idx + 1u) & mask;
        }
    }
};

// Standard GPT-2 ByteLevel Unicode <-> Raw Byte mapping
static void init_gpt2_u2b(uint8_t u2b[512], uint8_t valid[512]) {
    memset(u2b, 0, 512);
    memset(valid, 0, 512);
    uint8_t is_direct[256] = {0};
    for (int b = 33;  b <= 126; b++) is_direct[b] = 1;
    for (int b = 161; b <= 172; b++) is_direct[b] = 1;
    for (int b = 174; b <= 255; b++) is_direct[b] = 1;
    int next_cp = 256;
    for (int b = 0; b < 256; b++) {
        int cp = is_direct[b] ? b : next_cp++;
        u2b[cp] = (uint8_t)b;
        valid[cp] = 1;
    }
}

static bool decode_bytelevel_utf8(
    std::string_view s, const uint8_t u2b[512], const uint8_t valid[512], std::string& out
) {
    out.clear();
    out.reserve(s.size());
    size_t i = 0, n = s.size();
    while (i < n) {
        uint8_t b0 = (uint8_t)s[i];
        uint32_t cp = 0;
        if (b0 < 0x80) {
            cp = b0; i += 1;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((uint32_t)(b0 & 0x1F) << 6) | ((uint32_t)((uint8_t)s[i + 1] & 0x3F));
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)((uint8_t)s[i + 1] & 0x3F) << 6) | ((uint32_t)((uint8_t)s[i + 2] & 0x3F));
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)((uint8_t)s[i + 1] & 0x3F) << 12) |
                 ((uint32_t)((uint8_t)s[i + 2] & 0x3F) << 6) | ((uint32_t)((uint8_t)s[i + 3] & 0x3F));
            i += 4;
        } else {
            return false;
        }
        if (cp < 512u && valid[cp]) {
            out.push_back((char)u2b[cp]);
        } else {
            return false;
        }
    }
    return true;
}

static void append_utf8_cp(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FFu) {
        out.push_back((char)(0xC0u | (cp >> 6)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back((char)(0xE0u | (cp >> 12)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back((char)(0xF0u | (cp >> 18)));
        out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
}

// Fast RFC-8259 streaming JSON cursor (~60 ms to parse 28 MB tokenizer.json with zero ObjC allocations!)
struct JsonCursor {
    const char* p;
    const char* end;

    inline void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    }

    inline bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) { p++; return true; }
        return false;
    }

    static inline int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool parse_hex4(uint32_t& out) {
        if (p + 4 > end) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            int h = hex_val(p[i]);
            if (h < 0) return false;
            v = (v << 4) | (uint32_t)h;
        }
        p += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        p++;
        out.clear();
        const char* seg_start = p;
        while (p < end) {
            char c = *p;
            if (c == '"') {
                out.append(seg_start, (size_t)(p - seg_start));
                p++;
                return true;
            }
            if (c == '\\') {
                out.append(seg_start, (size_t)(p - seg_start));
                p++;
                if (p >= end) return false;
                char esc = *p++;
                switch (esc) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8_cp(cp, out);
                        break;
                    }
                    default: out.push_back(esc); break;
                }
                seg_start = p;
            } else {
                p++;
            }
        }
        return false;
    }

    bool parse_int64(int64_t& out) {
        skip_ws();
        if (p >= end) return false;
        bool neg = false;
        if (*p == '-') { neg = true; p++; }
        if (p >= end || *p < '0' || *p > '9') return false;
        int64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            v = v * 10 + (*p - '0');
            p++;
        }
        out = neg ? -v : v;
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (p + 4 <= end && memcmp(p, "true", 4) == 0) { p += 4; out = true; return true; }
        if (p + 5 <= end && memcmp(p, "false", 5) == 0) { p += 5; out = false; return true; }
        return false;
    }

    bool skip_value() {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') {
            p++;
            while (p < end) {
                if (*p == '\\') { p += 2; continue; }
                if (*p == '"') { p++; return true; }
                p++;
            }
            return false;
        }
        if (c == '{') {
            p++;
            if (consume('}')) return true;
            while (p < end) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        if (c == '[') {
            p++;
            if (consume(']')) return true;
            while (p < end) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        // number / true / false / null
        while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
        return true;
    }

    // Recursively find first `"Regex": "..."` inside current JSON object/array (for pre_tokenizer)
    bool find_first_regex(std::string& out_regex) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '{') {
            p++;
            if (consume('}')) return true;
            std::string k;
            while (p < end) {
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (k == "Regex" && out_regex.empty()) {
                    if (!parse_string(out_regex)) return false;
                } else {
                    if (!find_first_regex(out_regex)) return false;
                }
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        if (*p == '[') {
            p++;
            if (consume(']')) return true;
            while (p < end) {
                if (!find_first_regex(out_regex)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        return skip_value();
    }
};

static std::string replace_all_str(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

static std::string mg_escape_text(std::string_view s) {
    std::string out(s);
    out = replace_all_str(std::move(out), "<|", "< |");
    out = replace_all_str(std::move(out), "<image>", "< image>");
    out = replace_all_str(std::move(out), "<video>", "< video>");
    return out;
}

static std::string mg_escape_header(std::string_view s) {
    std::string out = mg_escape_text(s);
    out = replace_all_str(std::move(out), "\r", " ");
    out = replace_all_str(std::move(out), "\n", " ");
    return out;
}

static std::string mg_escape_attr(std::string_view s) {
    std::string out = mg_escape_header(s);
    out = replace_all_str(std::move(out), "&", "&amp;");
    out = replace_all_str(std::move(out), "\"", "&quot;");
    out = replace_all_str(std::move(out), "'", "&#39;");
    out = replace_all_str(std::move(out), "<", "&lt;");
    out = replace_all_str(std::move(out), ">", "&gt;");
    return out;
}

static std::string json_quote_utf8(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b");  break;
            case '\f': out.append("\\f");  break;
            case '\n': out.append("\\n");  break;
            case '\r': out.append("\\r");  break;
            case '\t': out.append("\\t");  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

struct JsonArgPair {
    std::string key;
    std::string value; // unescaped UTF-8 if is_string; raw JSON token/object/array otherwise
    bool        is_string = false;
};

static bool parse_json_object_pairs(std::string_view json, std::vector<JsonArgPair>& out) {
    out.clear();
    if (json.empty()) return true;
    JsonCursor jc{json.data(), json.data() + json.size()};
    if (!jc.consume('{')) return false;
    if (jc.consume('}')) return true;
    while (jc.p < jc.end) {
        std::string k;
        if (!jc.parse_string(k)) return false;
        if (!jc.consume(':')) return false;
        jc.skip_ws();
        if (jc.p >= jc.end) return false;
        JsonArgPair pair{};
        pair.key = std::move(k);
        if (*jc.p == '"') {
            if (!jc.parse_string(pair.value)) return false;
            pair.is_string = true;
        } else {
            const char* vstart = jc.p;
            if (!jc.skip_value()) return false;
            const char* vend = jc.p;
            while (vend > vstart && (vend[-1] == ' ' || vend[-1] == '\t' || vend[-1] == '\n' || vend[-1] == '\r')) {
                vend--;
            }
            pair.value.assign(vstart, (size_t)(vend - vstart));
            pair.is_string = false;
        }
        out.push_back(std::move(pair));
        if (jc.consume('}')) return true;
        if (!jc.consume(',')) return false;
    }
    return false;
}

static bool json_object_has_top_level_key(std::string_view json, std::string_view target_key) {
    JsonCursor jc{json.data(), json.data() + json.size()};
    if (!jc.consume('{')) return false;
    if (jc.consume('}')) return false;
    while (jc.p < jc.end) {
        std::string k;
        if (!jc.parse_string(k)) return false;
        if (!jc.consume(':')) return false;
        if (k == target_key) return true;
        if (!jc.skip_value()) return false;
        if (jc.consume('}')) return false;
        if (!jc.consume(',')) return false;
    }
    return false;
}

static std::string trim_ascii_ws(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) b++;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) e--;
    return std::string(s.substr(b, e - b));
}

static std::string normalize_mg_params_json(std::string_view raw) {
    std::string p = trim_ascii_ws(raw);
    if (p.empty()) {
        return "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    }
    // Check if empty object "{}"
    JsonCursor jc{p.data(), p.data() + p.size()};
    if (jc.consume('{') && jc.consume('}')) {
        return "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    }
    if (p.size() >= 2 && p.front() == '{' && p.back() == '}' &&
        !json_object_has_top_level_key(p, "additionalProperties")) {
        p.pop_back();
        p.append(", \"additionalProperties\": false}");
    }
    return p;
}

static std::string render_mg_atem(const LomToolCallC& tc) {
    std::string name = tc.name ? tc.name : "";
    std::string args_str = tc.arguments_json ? tc.arguments_json : "";
    std::vector<JsonArgPair> pairs;
    bool ok = parse_json_object_pairs(args_str, pairs);
    std::string out;
    out.reserve(args_str.size() + 128);
    out.append("<atem:function_calls>\n<atem:invoke name=\"");
    out.append(mg_escape_attr(name));
    out.append("\">\n");
    if (ok) {
        for (const auto& kv : pairs) {
            out.append("<atem:parameter name=\"");
            out.append(mg_escape_attr(kv.key));
            out.append("\">");
            out.append(mg_escape_text(kv.value));
            out.append("</atem:parameter>\n");
        }
    } else if (!args_str.empty()) {
        out.append("<atem:parameter name=\"input\">");
        out.append(mg_escape_text(args_str));
        out.append("</atem:parameter>\n");
    }
    out.append("</atem:invoke>\n</atem:function_calls>");
    return out;
}

static std::string render_mg_tool_defs(const LomToolDefC* tools, int32_t n_tools) {
    std::string out;
    out.reserve(2048 + (size_t)n_tools * 256);
    out.append("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.append("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.append("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.append("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.append("Here are the functions available in JSONSchema format:\n");
    out.append("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for (int32_t i = 0; i < n_tools; i++) {
        std::string name = tools[i].name ? tools[i].name : "";
        std::string desc = tools[i].description ? tools[i].description : "";
        std::string pjson = normalize_mg_params_json(tools[i].parameters_json ? tools[i].parameters_json : "");
        out.append("\n{\"name\": ");
        out.append(mg_escape_text(json_quote_utf8(name)));
        out.append(", \"description\": ");
        out.append(mg_escape_text(json_quote_utf8(desc)));
        out.append(", \"parameters\": ");
        out.append(mg_escape_text(pjson));
        out.append("}");
    }
    out.append("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.append("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.append("to=example_tool_name_1.example_function_name_1\n\n");
    out.append("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    out.append("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.append("</atem:invoke>\n</atem:function_calls>\n\n");
    out.append("to=example_tool_name_2.example_function_name_2\n\n");
    out.append("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    out.append("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    out.append("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    out.append("</atem:invoke>\n</atem:function_calls>\n\n");
    out.append("Tool Use Constraints:\n");
    out.append("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    return out;
}

static std::string render_mg_valid_recipients(const LomToolDefC* tools, int32_t n_tools) {
    std::string out;
    out.append("Use the appropriate recipient for each message:\n\n");
    out.append("- \"self\": private reasoning and tool planning.\n");
    out.append("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    std::vector<std::string> recips = {"\"self\"", "\"commentary\""};
    if (tools && n_tools > 0 && tools[0].name && tools[0].name[0]) {
        std::string first_example = "[func_name] (e.g., " + mg_escape_header(tools[0].name) + ")";
        recips.push_back("\"" + first_example + "\"");
        out.append("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recips.push_back("\"user\"");
    out.append("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n");
    out.append("# Valid recipients: ");
    for (size_t i = 0; i < recips.size(); i++) {
        if (i > 0) out.append(", ");
        out.append(recips[i]);
    }
    out.append(".");
    return out;
}

static std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return out;
}

// Fast branchless Base64 decode for tiktoken.model loading
static bool base64_decode(const char* src, size_t len, std::string& out) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((len * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (size_t i = 0; i < len; i++) {
        int8_t d = T[(uint8_t)src[i]];
        if (d == -2) break;
        if (d == -1) return false;
        val = (val << 6) | (uint32_t)d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((char)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return true;
}

struct SVHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : sv) {
            h ^= (uint64_t)c;
            h *= 1099511628211ULL;
        }
        return (size_t)h;
    }
};

struct SVEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept {
        return a == b;
    }
};

static std::string trim_whitespace_utf8(std::string_view s) {
    if (s.empty()) return {};
    @autoreleasepool {
        NSString* ns = [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
        if (!ns) return std::string(s);
        NSString* trimmed = [ns stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        const char* u = trimmed.UTF8String;
        return u ? std::string(u) : std::string();
    }
}

// Compute length of complete valid UTF-8 prefix (holding back only trailing incomplete valid multi-byte codepoints)
static size_t utf8_complete_prefix_len(const std::string& buf) {
    const size_t n = buf.size();
    if (n == 0) return 0;
    size_t check = std::min<size_t>(n, 3);
    for (size_t back = 1; back <= check; back++) {
        uint8_t b = (uint8_t)buf[n - back];
        if ((b & 0x80) == 0) {
            return n;
        }
        if ((b & 0xC0) == 0xC0) {
            size_t expected = 0;
            if ((b & 0xE0) == 0xC0) expected = 2;
            else if ((b & 0xF0) == 0xE0) expected = 3;
            else if ((b & 0xF8) == 0xF0) expected = 4;
            else return n;
            if (back < expected) {
                bool valid_cont = true;
                for (size_t k = 1; k < back; k++) {
                    if (((uint8_t)buf[n - back + k] & 0xC0) != 0x80) { valid_cont = false; break; }
                }
                if (valid_cont) return n - back;
            }
            return n;
        }
    }
    return n;
}

} // namespace

struct LomTokenizer {
    LomTokenizerKind kind = LomTokenizerKind::Qwen4Tiktoken;
    std::string arch = "qwen4";

    std::vector<std::string> id_to_bytes;
    std::unordered_map<std::string_view, int32_t, SVHash, SVEq> bytes_to_id;
    std::unordered_map<std::string, int32_t> special_to_id;
    std::vector<std::pair<std::string, int32_t>> special_sorted; // longest-first for greedy matching
    std::unordered_set<int32_t> special_id_set;

    // MuseGlimmer ByteLevel BPE explicit merge table
    MergeHashMap bpe_merges;
    int32_t      byte_to_id[256]{};
    bool         all_specials_angle_pipe = false;

    int32_t num_base_tokens = 0;
    int32_t vocab_size      = 0;
    int32_t bos_id          = -1;
    int32_t eos_id          = 248046;
    int32_t eot_id          = 248044;
    int32_t im_start_id     = 248045;
    int32_t eom_id          = -1;
    int32_t message_id      = -1;
    int32_t think_start_id  = 248068;
    int32_t think_end_id    = 248069;
    int32_t tool_call_open_id  = -1;
    int32_t tool_call_close_id = -1;
    int32_t vision_start_id = 248053;
    int32_t vision_end_id   = 248054;
    int32_t image_pad_id    = 248056;

    NSRegularExpression* pat_regex = nil;
    NSRegularExpression* special_regex = nil;

    void bpe_encode_piece_merges(std::string_view piece, std::vector<int32_t>& out) const {
        const size_t n = piece.size();
        if (n == 0) return;
        if (n == 1) {
            int32_t tid = byte_to_id[(uint8_t)piece[0]];
            if (tid >= 0) out.push_back(tid);
            return;
        }
        std::vector<int32_t> word;
        word.reserve(n);
        for (size_t i = 0; i < n; i++) {
            int32_t tid = byte_to_id[(uint8_t)piece[i]];
            if (tid >= 0) word.push_back(tid);
        }
        while (word.size() > 1) {
            uint32_t best_rank = kNoRank;
            int32_t  best_id   = -1;
            int32_t  best_a    = -1;
            int32_t  best_b    = -1;
            const size_t lim = word.size() - 1;
            for (size_t i = 0; i < lim; i++) {
                uint64_t key = ((uint64_t)(uint32_t)word[i] << 32) | (uint32_t)word[i + 1];
                uint32_t r = kNoRank;
                int32_t mid = -1;
                if (bpe_merges.lookup(key, r, mid) && r < best_rank) {
                    best_rank = r;
                    best_id   = mid;
                    best_a    = word[i];
                    best_b    = word[i + 1];
                }
            }
            if (best_rank == kNoRank) break;
            size_t dst = 0;
            for (size_t i = 0; i < word.size(); ) {
                if (i + 1 < word.size() && word[i] == best_a && word[i + 1] == best_b) {
                    word[dst++] = best_id;
                    i += 2;
                } else {
                    word[dst++] = word[i++];
                }
            }
            word.resize(dst);
        }
        out.insert(out.end(), word.begin(), word.end());
    }

    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
        if (kind == LomTokenizerKind::MuseGlimmerBPE) {
            bpe_encode_piece_merges(piece, out);
            return;
        }
        if (piece.empty()) return;
        // O(1) fast path: whole piece is already a single vocabulary token (>90% of words!)
        auto it = bytes_to_id.find(piece);
        if (it != bytes_to_id.end()) {
            out.push_back(it->second);
            return;
        }
        const size_t n = piece.size();
        if (n == 1) {
            auto bit = bytes_to_id.find(piece);
            if (bit != bytes_to_id.end()) out.push_back(bit->second);
            return;
        }

        // Exact tiktoken _byte_pair_merge algorithm
        struct Part {
            uint32_t start;
            uint32_t rank;
        };
        std::vector<Part> parts;
        parts.reserve(n + 1);

        auto get_rank = [&](const std::vector<Part>& ps, size_t idx) -> uint32_t {
            if (idx + 2 >= ps.size()) return kNoRank;
            std::string_view sv(piece.data() + ps[idx].start, ps[idx + 2].start - ps[idx].start);
            auto fit = bytes_to_id.find(sv);
            return (fit != bytes_to_id.end()) ? (uint32_t)fit->second : kNoRank;
        };

        for (size_t i = 0; i <= n; i++) {
            parts.push_back({(uint32_t)i, kNoRank});
        }
        for (size_t i = 0; i + 2 <= n; i++) {
            std::string_view sv(piece.data() + i, 2);
            auto fit = bytes_to_id.find(sv);
            if (fit != bytes_to_id.end()) parts[i].rank = (uint32_t)fit->second;
        }

        while (parts.size() > 2) {
            uint32_t min_rank = kNoRank;
            size_t   min_idx  = 0;
            const size_t limit = parts.size() - 2;
            for (size_t i = 0; i < limit; i++) {
                if (parts[i].rank < min_rank) {
                    min_rank = parts[i].rank;
                    min_idx  = i;
                }
            }
            if (min_rank == kNoRank) break;

            parts.erase(parts.begin() + (ptrdiff_t)(min_idx + 1));
            parts[min_idx].rank = get_rank(parts, min_idx);
            if (min_idx > 0) {
                parts[min_idx - 1].rank = get_rank(parts, min_idx - 1);
            }
        }

        for (size_t i = 0; i + 1 < parts.size(); i++) {
            std::string_view sv(piece.data() + parts[i].start, parts[i + 1].start - parts[i].start);
            auto fit = bytes_to_id.find(sv);
            if (fit != bytes_to_id.end()) {
                out.push_back(fit->second);
            }
        }
    }

    void encode_ordinary(std::string_view utf8, std::vector<int32_t>& out) const {
        if (utf8.empty()) return;
        @autoreleasepool {
            NSString* ns = [[NSString alloc] initWithBytes:utf8.data() length:utf8.size() encoding:NSUTF8StringEncoding];
            if (!ns) {
                bpe_encode_piece(utf8, out);
                return;
            }
            NSRange full = NSMakeRange(0, ns.length);
            __block NSUInteger cursor = 0;
            [pat_regex enumerateMatchesInString:ns options:0 range:full usingBlock:^(NSTextCheckingResult* match, NSMatchingFlags, BOOL*) {
                if (!match) return;
                NSRange r = match.range;
                if (r.length == 0) return;
                if (kind == LomTokenizerKind::MuseGlimmerBPE && r.location > cursor) {
                    NSString* gap = [ns substringWithRange:NSMakeRange(cursor, r.location - cursor)];
                    const char* gu = gap.UTF8String;
                    if (gu) bpe_encode_piece(std::string_view(gu), out);
                }
                NSString* sub = [ns substringWithRange:r];
                const char* u = sub.UTF8String;
                if (u) bpe_encode_piece(std::string_view(u), out);
                cursor = r.location + r.length;
            }];
            if (kind == LomTokenizerKind::MuseGlimmerBPE && cursor < ns.length) {
                NSString* tail = [ns substringWithRange:NSMakeRange(cursor, ns.length - cursor)];
                const char* tu = tail.UTF8String;
                if (tu) bpe_encode_piece(std::string_view(tu), out);
            }
        }
    }

    void encode_segment(std::string_view utf8, bool allow_special, std::vector<int32_t>& out) const {
        if (utf8.empty()) return;
        if (!allow_special) {
            encode_ordinary(utf8, out);
            return;
        }
        // Ultra-fast O(N) special-token scanner when all specials are <|...|> (2,048 Muse-Glimmer specials!)
        if (all_specials_angle_pipe) {
            size_t cursor = 0;
            const size_t n = utf8.size();
            while (cursor < n) {
                size_t open = utf8.find("<|", cursor);
                if (open == std::string_view::npos) {
                    encode_ordinary(utf8.substr(cursor), out);
                    return;
                }
                size_t close = utf8.find("|>", open + 2);
                if (close == std::string_view::npos) {
                    encode_ordinary(utf8.substr(cursor), out);
                    return;
                }
                std::string cand(utf8.substr(open, (close + 2) - open));
                auto it = special_to_id.find(cand);
                if (it != special_to_id.end()) {
                    if (open > cursor) encode_ordinary(utf8.substr(cursor, open - cursor), out);
                    out.push_back(it->second);
                    cursor = close + 2;
                } else {
                    // Not a valid special token — advance past "<|" and keep scanning
                    encode_ordinary(utf8.substr(cursor, (open + 2) - cursor), out);
                    cursor = open + 2;
                }
            }
            return;
        }
        @autoreleasepool {
            NSString* ns = [[NSString alloc] initWithBytes:utf8.data() length:utf8.size() encoding:NSUTF8StringEncoding];
            if (!ns) {
                encode_ordinary(utf8, out);
                return;
            }
            NSUInteger cursor = 0;
            NSUInteger totalLen = ns.length;
            NSRange full = NSMakeRange(0, totalLen);
            NSArray<NSTextCheckingResult*>* matches = [special_regex matchesInString:ns options:0 range:full];
            for (NSTextCheckingResult* m in matches) {
                NSRange r = m.range;
                if (r.location > cursor) {
                    NSString* plain = [ns substringWithRange:NSMakeRange(cursor, r.location - cursor)];
                    const char* u = plain.UTF8String;
                    if (u) encode_ordinary(std::string_view(u), out);
                }
                NSString* sp = [ns substringWithRange:r];
                const char* sp_u = sp.UTF8String;
                if (sp_u) {
                    auto it = special_to_id.find(std::string(sp_u));
                    if (it != special_to_id.end()) out.push_back(it->second);
                }
                cursor = r.location + r.length;
            }
            if (cursor < totalLen) {
                NSString* tail = [ns substringWithRange:NSMakeRange(cursor, totalLen - cursor)];
                const char* u = tail.UTF8String;
                if (u) encode_ordinary(std::string_view(u), out);
            }
        }
    }
};

struct LomUTF8Stream {
    std::string pending;
};

namespace {

static LomTokenizer* load_qwen4_tiktoken(const char* tokenizer_dir) {
    @autoreleasepool {
        auto* tok = new LomTokenizer();
        tok->kind = LomTokenizerKind::Qwen4Tiktoken;
        tok->arch = "qwen4";

        // 1. Load tiktoken.model (base64_piece rank)
        std::string vocab_path = std::string(tokenizer_dir) + "/tiktoken.model";
        std::ifstream fin(vocab_path, std::ios::binary);
        if (!fin) {
            fprintf(stderr, "LOM: Failed to open tiktoken.model: %s\n", vocab_path.c_str());
            delete tok;
            return nullptr;
        }
        tok->id_to_bytes.reserve(248320);

        std::string line;
        std::string decoded;
        int32_t max_base_id = -1;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            if (line.back() == '\r') line.pop_back();
            size_t sp = line.find(' ');
            if (sp == std::string::npos) continue;
            if (!base64_decode(line.data(), sp, decoded)) continue;
            int32_t rank = (int32_t)std::strtol(line.c_str() + sp + 1, nullptr, 10);
            if (rank >= (int32_t)tok->id_to_bytes.size()) {
                tok->id_to_bytes.resize((size_t)rank + 1);
            }
            tok->id_to_bytes[rank] = decoded;
            if (rank > max_base_id) max_base_id = rank;
        }
        tok->num_base_tokens = max_base_id + 1;
        tok->vocab_size = tok->num_base_tokens + 276;
        tok->id_to_bytes.resize((size_t)tok->vocab_size);
        // Populate string_view map AFTER final resize so all string buffers are stable forever!
        tok->bytes_to_id.reserve((size_t)tok->num_base_tokens * 4 / 3);
        for (int32_t r = 0; r < tok->num_base_tokens; r++) {
            if (!tok->id_to_bytes[r].empty()) {
                tok->bytes_to_id.emplace(std::string_view(tok->id_to_bytes[r]), r);
            }
        }

        // 2. Load tokenizer_config.json for special tokens
        std::string cfg_path = std::string(tokenizer_dir) + "/tokenizer_config.json";
        NSData* cfgData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:cfg_path.c_str()]];
        std::unordered_map<int32_t, std::string> known_specials;
        if (cfgData) {
            NSDictionary* cfg = [NSJSONSerialization JSONObjectWithData:cfgData options:0 error:nil];
            NSDictionary* added = cfg[@"added_tokens_decoder"];
            if ([added isKindOfClass:[NSDictionary class]]) {
                for (NSString* key in added) {
                    int32_t tid = [key intValue];
                    id val = added[key];
                    NSString* content = [val isKindOfClass:[NSDictionary class]] ? val[@"content"] : [val description];
                    if (content) known_specials[tid] = std::string(content.UTF8String);
                }
            }
        }

        for (int32_t tid = tok->num_base_tokens; tid < tok->vocab_size; tid++) {
            auto it = known_specials.find(tid);
            std::string s = (it != known_specials.end())
                ? it->second
                : ("<|reserved_token_" + std::to_string(tid) + "|>");
            tok->id_to_bytes[tid] = s;
            tok->special_to_id[s] = tid;
            tok->special_id_set.insert(tid);
            tok->special_sorted.emplace_back(s, tid);
        }

        auto get_sp = [&](const char* name, int32_t def_id) {
            auto it = tok->special_to_id.find(name);
            return (it != tok->special_to_id.end()) ? it->second : def_id;
        };
        tok->eos_id          = get_sp("<|im_end|>", 248046);
        tok->eot_id          = get_sp("<|endoftext|>", 248044);
        tok->im_start_id     = get_sp("<|im_start|>", 248045);
        tok->think_start_id     = get_sp("<think>", 248068);
        tok->think_end_id       = get_sp("</think>", 248069);
        tok->tool_call_open_id  = get_sp("<tool_call>", -1);
        tok->tool_call_close_id = get_sp("</tool_call>", -1);
        tok->vision_start_id    = get_sp("<|vision_start|>", 248053);
        tok->vision_end_id   = get_sp("<|vision_end|>", 248054);
        tok->image_pad_id    = get_sp("<|image_pad|>", 248056);

        // 3. Compile pre-tokenization ICU regex (exact PAT_STR from Qwen4 tokenizer_config.json)
        NSString* patStr = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        NSError* err = nil;
        tok->pat_regex = [NSRegularExpression regularExpressionWithPattern:patStr options:0 error:&err];
        if (!tok->pat_regex) {
            fprintf(stderr, "LOM: Failed to compile PAT_STR regex: %s\n", err.localizedDescription.UTF8String);
            delete tok;
            return nullptr;
        }

        // 4. Compile special-token alternation regex (longest first!)
        std::sort(tok->special_sorted.begin(), tok->special_sorted.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        NSMutableArray<NSString*>* escaped = [NSMutableArray arrayWithCapacity:tok->special_sorted.size()];
        for (const auto& kv : tok->special_sorted) {
            NSString* s = [NSString stringWithUTF8String:kv.first.c_str()];
            if (s) [escaped addObject:[NSRegularExpression escapedPatternForString:s]];
        }
        NSString* spPat = [escaped componentsJoinedByString:@"|"];
        tok->special_regex = [NSRegularExpression regularExpressionWithPattern:spPat options:0 error:&err];
        if (!tok->special_regex) {
            fprintf(stderr, "LOM: Failed to compile special regex: %s\n", err.localizedDescription.UTF8String);
            delete tok;
            return nullptr;
        }

        return tok;
    }
}

static LomTokenizer* load_muse_glimmer_bpe(const char* tokenizer_dir) {
    @autoreleasepool {
        std::string tj_path = std::string(tokenizer_dir) + "/tokenizer.json";
        std::ifstream fin(tj_path, std::ios::binary | std::ios::ate);
        if (!fin) {
            fprintf(stderr, "LOM: Failed to open tokenizer.json: %s\n", tj_path.c_str());
            return nullptr;
        }
        std::streamsize fsize = fin.tellg();
        if (fsize <= 0) return nullptr;
        fin.seekg(0, std::ios::beg);
        std::string buf((size_t)fsize, '\0');
        if (!fin.read(buf.data(), fsize)) return nullptr;

        auto* tok = new LomTokenizer();
        tok->kind = LomTokenizerKind::MuseGlimmerBPE;
        tok->arch = "muse_glimmer";
        for (int b = 0; b < 256; b++) tok->byte_to_id[b] = -1;

        uint8_t u2b[512], u2b_valid[512];
        init_gpt2_u2b(u2b, u2b_valid);

        std::string pat_str;
        std::unordered_map<std::string, int32_t> raw_vocab_to_id;
        raw_vocab_to_id.reserve(220000);
        std::vector<std::pair<std::string, std::string>> raw_merges;
        raw_merges.reserve(450000);
        struct AddedTok { int32_t id; std::string content; bool special; };
        std::vector<AddedTok> added_toks;
        added_toks.reserve(2048);
        int32_t max_id = -1;

        JsonCursor jc{buf.data(), buf.data() + buf.size()};
        if (!jc.consume('{')) { delete tok; return nullptr; }
        std::string key;
        while (jc.p < jc.end) {
            if (jc.consume('}')) break;
            if (!jc.parse_string(key) || !jc.consume(':')) { delete tok; return nullptr; }

            if (key == "added_tokens") {
                if (!jc.consume('[')) { delete tok; return nullptr; }
                while (!jc.consume(']')) {
                    if (!jc.consume('{')) { delete tok; return nullptr; }
                    AddedTok at{-1, {}, true};
                    std::string ak;
                    while (!jc.consume('}')) {
                        if (!jc.parse_string(ak) || !jc.consume(':')) { delete tok; return nullptr; }
                        if (ak == "id") {
                            int64_t v = 0;
                            if (!jc.parse_int64(v)) { delete tok; return nullptr; }
                            at.id = (int32_t)v;
                        } else if (ak == "content") {
                            if (!jc.parse_string(at.content)) { delete tok; return nullptr; }
                        } else if (ak == "special") {
                            if (!jc.parse_bool(at.special)) { delete tok; return nullptr; }
                        } else {
                            if (!jc.skip_value()) { delete tok; return nullptr; }
                        }
                        jc.consume(',');
                    }
                    if (at.id >= 0) {
                        if (at.id > max_id) max_id = at.id;
                        added_toks.push_back(std::move(at));
                    }
                    jc.consume(',');
                }
            } else if (key == "pre_tokenizer") {
                if (!jc.find_first_regex(pat_str)) { delete tok; return nullptr; }
            } else if (key == "model") {
                if (!jc.consume('{')) { delete tok; return nullptr; }
                std::string mk;
                while (!jc.consume('}')) {
                    if (!jc.parse_string(mk) || !jc.consume(':')) { delete tok; return nullptr; }
                    if (mk == "vocab") {
                        if (!jc.consume('{')) { delete tok; return nullptr; }
                        std::string vk;
                        int64_t vid = 0;
                        while (!jc.consume('}')) {
                            if (!jc.parse_string(vk) || !jc.consume(':') || !jc.parse_int64(vid)) {
                                delete tok; return nullptr;
                            }
                            if (vid >= 0) {
                                int32_t id32 = (int32_t)vid;
                                if (id32 > max_id) max_id = id32;
                                raw_vocab_to_id.emplace(std::move(vk), id32);
                            }
                            jc.consume(',');
                        }
                    } else if (mk == "merges") {
                        if (!jc.consume('[')) { delete tok; return nullptr; }
                        std::string a, b;
                        while (!jc.consume(']')) {
                            jc.skip_ws();
                            if (jc.p < jc.end && *jc.p == '[') {
                                jc.p++;
                                if (!jc.parse_string(a) || !jc.consume(',') || !jc.parse_string(b) || !jc.consume(']')) {
                                    delete tok; return nullptr;
                                }
                                raw_merges.emplace_back(std::move(a), std::move(b));
                            } else {
                                if (!jc.parse_string(a)) { delete tok; return nullptr; }
                                size_t sp = a.find(' ');
                                if (sp != std::string::npos) {
                                    raw_merges.emplace_back(a.substr(0, sp), a.substr(sp + 1));
                                }
                            }
                            jc.consume(',');
                        }
                    } else {
                        if (!jc.skip_value()) { delete tok; return nullptr; }
                    }
                    jc.consume(',');
                }
            } else {
                if (!jc.skip_value()) { delete tok; return nullptr; }
            }
            jc.consume(',');
        }

        if (raw_vocab_to_id.empty() || max_id < 0) {
            fprintf(stderr, "LOM: Empty vocab in %s\n", tj_path.c_str());
            delete tok;
            return nullptr;
        }

        tok->num_base_tokens = (int32_t)raw_vocab_to_id.size();
        tok->vocab_size      = max_id + 1;
        tok->id_to_bytes.resize((size_t)tok->vocab_size);

        // Decode GPT-2 ByteLevel vocab strings -> exact raw UTF-8 bytes & build 256-entry single-byte LUT
        std::string raw_b;
        for (const auto& kv : raw_vocab_to_id) {
            if (decode_bytelevel_utf8(kv.first, u2b, u2b_valid, raw_b)) {
                tok->id_to_bytes[(size_t)kv.second] = raw_b;
                if (raw_b.size() == 1) {
                    tok->byte_to_id[(uint8_t)raw_b[0]] = kv.second;
                }
            } else {
                tok->id_to_bytes[(size_t)kv.second] = kv.first;
            }
        }

        // Build flat open-addressed BPE merge hash table: (id_a, id_b) -> (rank, merged_id)
        tok->bpe_merges.init(raw_merges.size());
        std::string concat_ab;
        concat_ab.reserve(64);
        for (uint32_t rank = 0; rank < (uint32_t)raw_merges.size(); rank++) {
            const auto& ab = raw_merges[rank];
            auto ita = raw_vocab_to_id.find(ab.first);
            auto itb = raw_vocab_to_id.find(ab.second);
            if (ita == raw_vocab_to_id.end() || itb == raw_vocab_to_id.end()) continue;
            concat_ab.assign(ab.first);
            concat_ab.append(ab.second);
            auto itm = raw_vocab_to_id.find(concat_ab);
            if (itm == raw_vocab_to_id.end()) continue;
            uint64_t mkey = ((uint64_t)(uint32_t)ita->second << 32) | (uint32_t)itb->second;
            tok->bpe_merges.insert_if_absent(mkey, rank, itm->second);
        }

        // Register added special tokens
        bool all_ap = !added_toks.empty();
        for (const auto& at : added_toks) {
            if (at.id >= 0 && at.id < tok->vocab_size) {
                tok->id_to_bytes[(size_t)at.id] = at.content;
                tok->special_to_id[at.content] = at.id;
                if (at.special) tok->special_id_set.insert(at.id);
                tok->special_sorted.emplace_back(at.content, at.id);
                if (at.content.size() < 4 || at.content.compare(0, 2, "<|") != 0 ||
                    at.content.compare(at.content.size() - 2, 2, "|>") != 0) {
                    all_ap = false;
                }
            }
        }
        tok->all_specials_angle_pipe = all_ap;

        auto get_sp = [&](const char* name, int32_t def_id) {
            auto it = tok->special_to_id.find(name);
            return (it != tok->special_to_id.end()) ? it->second : def_id;
        };
        tok->bos_id          = get_sp("<|begin_of_text|>", 200000);
        tok->eos_id          = get_sp("<|eot|>",           200008); // Turn stop token (NOT <|eom|>!)
        tok->eot_id          = get_sp("<|end_of_text|>",   200001); // Secondary stop token
        tok->im_start_id     = get_sp("<|start|>",         200022);
        tok->eom_id          = get_sp("<|eom|>",           200007);
        tok->message_id      = get_sp("<|message|>",       200023);
        tok->think_start_id     = -1; // Muse-Glimmer uses channel framing (to=self<|message|>...<|eom|>)
        tok->think_end_id       = -1;
        tok->tool_call_open_id  = -1;
        tok->tool_call_close_id = -1;
        tok->vision_start_id    = get_sp("<|image_start|>",   200080);
        tok->vision_end_id   = get_sp("<|image_end|>",     200081);
        tok->image_pad_id    = get_sp("<|patch|>",         200092);

        if (pat_str.empty()) {
            pat_str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        }
        NSError* err = nil;
        NSString* patNS = [NSString stringWithUTF8String:pat_str.c_str()];
        tok->pat_regex = [NSRegularExpression regularExpressionWithPattern:patNS options:0 error:&err];
        if (!tok->pat_regex) {
            fprintf(stderr, "LOM: Failed to compile MuseGlimmer regex: %s\n", err.localizedDescription.UTF8String);
            delete tok;
            return nullptr;
        }

        if (!tok->all_specials_angle_pipe && !tok->special_sorted.empty()) {
            std::sort(tok->special_sorted.begin(), tok->special_sorted.end(),
                      [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
            NSMutableArray<NSString*>* escaped = [NSMutableArray arrayWithCapacity:tok->special_sorted.size()];
            for (const auto& kv : tok->special_sorted) {
                NSString* s = [NSString stringWithUTF8String:kv.first.c_str()];
                if (s) [escaped addObject:[NSRegularExpression escapedPatternForString:s]];
            }
            NSString* spPat = [escaped componentsJoinedByString:@"|"];
            tok->special_regex = [NSRegularExpression regularExpressionWithPattern:spPat options:0 error:&err];
        }

        return tok;
    }
}

static int32_t apply_chat_template_muse_glimmer_tools(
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
) {
    // Exact parity with Muse-Glimmer-1.5-30B chat_template.jinja (including ATEM tool calling)!
    std::string effort = (reasoning_effort && reasoning_effort[0]) ? reasoning_effort : "xhigh";
    int strength = 512;
    if      (effort == "low" || effort == "off") strength = 8;
    else if (effort == "medium")                 strength = 32;
    else if (effort == "high")                   strength = 256;
    else if (effort == "xhigh")                  strength = 512;
    else                                         strength = 512;

    int32_t last_user = -1;
    if (!preserve_thinking) {
        for (int32_t i = n_messages - 1; i >= 0; i--) {
            if (messages[i].role && strcmp(messages[i].role, "user") == 0) {
                last_user = i;
                break;
            }
        }
    }

    // Build tool_call_id -> function name index for resolving tool_name when omitted
    std::unordered_map<std::string, std::string> call_id_to_name;
    for (int32_t i = 0; i < n_messages; i++) {
        if (messages[i].tool_calls && messages[i].n_tool_calls > 0) {
            for (int32_t j = 0; j < messages[i].n_tool_calls; j++) {
                const auto& tc = messages[i].tool_calls[j];
                if (tc.id && tc.id[0] && tc.name && tc.name[0]) {
                    call_id_to_name[tc.id] = tc.name;
                }
            }
        }
    }

    std::vector<int32_t> ids;
    ids.reserve(512 + (size_t)std::max<int32_t>(0, n_tools) * 128);

    auto sp = [&](std::string_view s) { tok->encode_segment(s, true, ids); };
    auto dt = [&](std::string_view s) { tok->encode_segment(s, false, ids); };

    // 1. BOS token
    ids.push_back(tok->bos_id);

    // 2. Leading system/developer instructions (matches lines 186-212 of chat_template.jinja)
    int32_t rest_start = 0;
    std::string instructions;
    if (n_messages > 0 && messages[0].role &&
        (strcmp(messages[0].role, "system") == 0 || strcmp(messages[0].role, "developer") == 0)) {
        if (messages[0].content && messages[0].content[0]) {
            instructions = mg_escape_text(messages[0].content);
            instructions = replace_all_str(std::move(instructions), "Reasoning effort", "Reasoning strength");
            instructions = replace_all_str(std::move(instructions), "Reasoning Effort", "Reasoning Strength");
            instructions = replace_all_str(std::move(instructions), "reasoning effort", "reasoning strength");
            instructions = replace_all_str(std::move(instructions), "REASONING EFFORT", "REASONING STRENGTH");
        }
        rest_start = 1;
    }

    time_t now_t = time(nullptr);
    struct tm lt{};
    localtime_r(&now_t, &lt);
    char date_buf[32];
    snprintf(date_buf, sizeof(date_buf), "%04d-%02d-%02d", lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday);

    std::vector<std::string> sys_parts;
    sys_parts.emplace_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.emplace_back("Knowledge cutoff: 2026-02-28.");
    sys_parts.emplace_back(std::string("Current date: ") + date_buf + ".");
    if (!instructions.empty()) {
        sys_parts.push_back(instructions);
    }
    if (tools && n_tools > 0) {
        sys_parts.push_back(render_mg_tool_defs(tools, n_tools));
    }
    if (to_lower_ascii(instructions).find("reasoning strength:") == std::string::npos) {
        sys_parts.emplace_back("Reasoning strength: " + std::to_string(strength) + ".");
    }
    sys_parts.push_back(render_mg_valid_recipients(tools, n_tools));

    std::string sys_body;
    for (size_t i = 0; i < sys_parts.size(); i++) {
        if (i > 0) sys_body.append("\n\n");
        sys_body.append(sys_parts[i]);
    }
    sp("<|start|>system<|message|>");
    dt(sys_body);
    ids.push_back(tok->eos_id); // <|eot|>

    int32_t img_out_cursor = 0;

    // 3. Render rest of messages
    for (int32_t i = rest_start; i < n_messages; i++) {
        const char* role_c = messages[i].role ? messages[i].role : "user";
        std::string role(role_c);
        std::string content   = messages[i].content ? messages[i].content : "";
        std::string reasoning = messages[i].reasoning_content ? messages[i].reasoning_content : "";
        bool next_same_role   = (i + 1 < n_messages && messages[i + 1].role && strcmp(messages[i + 1].role, role_c) == 0);
        int32_t end_tok       = next_same_role ? tok->eom_id : tok->eos_id;

        if (role == "system" || role == "developer") {
            sp("<|start|>");
            dt(role);
            ids.push_back(tok->message_id);
            if (!content.empty()) dt(mg_escape_text(content));
            ids.push_back(tok->eos_id);
        } else if (role == "user") {
            sp("<|start|>user<|message|>");
            if (msg_image_counts && msg_n_images && msg_n_images[i] > 0 && msg_image_counts[i]) {
                int32_t n_imgs = msg_n_images[i];
                for (int32_t k = 0; k < n_imgs; k++) {
                    int32_t n_pads = msg_image_counts[i][k];
                    ids.push_back(tok->vision_start_id); // <|image_start|>
                    if (out_image_offsets) {
                        out_image_offsets[img_out_cursor] = (int32_t)ids.size();
                    }
                    img_out_cursor++;
                    if (n_pads > 0) {
                        ids.insert(ids.end(), (size_t)n_pads, tok->image_pad_id); // <|patch|> * N
                    }
                    ids.push_back(tok->vision_end_id); // <|image_end|>
                }
            }
            if (!content.empty()) dt(mg_escape_text(content));
            ids.push_back(tok->eos_id);
        } else if (role == "tool") {
            std::string tname = (messages[i].tool_name && messages[i].tool_name[0]) ? messages[i].tool_name : "";
            if (tname.empty() && messages[i].tool_call_id && messages[i].tool_call_id[0]) {
                auto it = call_id_to_name.find(messages[i].tool_call_id);
                tname = (it != call_id_to_name.end()) ? it->second : std::string(messages[i].tool_call_id);
            }
            if (tname.empty()) tname = "tool";
            ids.push_back(tok->im_start_id);
            dt("tool " + mg_escape_header(tname));
            ids.push_back(tok->message_id);
            std::string tool_body = "<tool_output name=\"" + mg_escape_attr(tname) + "\">\n";
            if (!content.empty()) tool_body.append(mg_escape_text(content));
            tool_body.append("\n</tool_output>");
            dt(tool_body);
            ids.push_back(tok->eos_id);
        } else if (role == "assistant") {
            bool use_raw = (messages[i].raw_tokens != nullptr && messages[i].n_raw_tokens > 0 &&
                            (preserve_thinking || i >= last_user));
            if (use_raw) {
                sp("<|start|>assistant");
                ids.insert(ids.end(), messages[i].raw_tokens, messages[i].raw_tokens + messages[i].n_raw_tokens);
                ids.push_back(tok->eos_id);
            } else {
                bool show_reason = (preserve_thinking || i >= last_user) && !reasoning.empty();
                if (show_reason) {
                    sp("<|start|>assistant to=self<|message|>");
                    dt(mg_escape_text(reasoning));
                    ids.push_back(tok->eom_id);
                }
                std::string esc_body = mg_escape_text(content);
                if (messages[i].tool_calls && messages[i].n_tool_calls > 0) {
                    if (!esc_body.empty()) {
                        sp("<|start|>assistant to=commentary<|message|>");
                        dt(esc_body);
                        ids.push_back(tok->eom_id);
                    }
                    for (int32_t j = 0; j < messages[i].n_tool_calls; j++) {
                        const auto& tc = messages[i].tool_calls[j];
                        std::string fn_name = tc.name ? tc.name : "";
                        ids.push_back(tok->im_start_id);
                        dt("assistant to=" + mg_escape_header(fn_name));
                        ids.push_back(tok->message_id);
                        dt(render_mg_atem(tc));
                        ids.push_back((j + 1 == messages[i].n_tool_calls) ? end_tok : tok->eom_id);
                    }
                } else if (!esc_body.empty() || !show_reason) {
                    sp("<|start|>assistant to=user<|message|>");
                    if (!esc_body.empty()) dt(esc_body);
                    ids.push_back(tok->eos_id);
                }
            }
        }
    }

    // 4. Generation prompt
    if (add_generation_prompt) {
        sp("<|start|>assistant");
    }

    int32_t* buf = (int32_t*)malloc(std::max<size_t>(1, ids.size()) * sizeof(int32_t));
    if (!buf) return -1;
    if (!ids.empty()) memcpy(buf, ids.data(), ids.size() * sizeof(int32_t));
    *out_ids = buf;
    return (int32_t)ids.size();
}

static void render_qwen4_tools_block(
    const LomTokenizer* tok,
    const LomToolDefC* tools,
    int32_t n_tools,
    std::vector<int32_t>& ids
) {
    auto sp = [&](std::string_view s) { tok->encode_segment(s, true, ids); };
    auto dt = [&](std::string_view s) { tok->encode_segment(s, false, ids); };

    sp("# Tools\n\n"
       "You may call one or more functions to assist with the user query.\n\n"
       "You are provided with function signatures within <tools></tools> XML tags:\n"
       "<tools>\n");
    for (int32_t i = 0; i < n_tools; i++) {
        std::string name = tools[i].name ? tools[i].name : "";
        std::string desc = tools[i].description ? tools[i].description : "";
        std::string params = trim_ascii_ws(tools[i].parameters_json ? tools[i].parameters_json : "");
        if (params.empty()) params = "{}";
        std::string line = "{\"type\": \"function\", \"function\": {\"name\": " + json_quote_utf8(name)
            + ", \"description\": " + json_quote_utf8(desc)
            + ", \"parameters\": " + params + "}}";
        dt(line);
        sp("\n");
    }
    sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    sp("<tool_call>\n");
    dt("<function={function-name}>\n"
       "<parameter={parameter-name}>\n"
       "{parameter-value}\n"
       "</parameter>\n"
       "</function>\n");
    sp("</tool_call>");
}

static void render_qwen4_tool_call(
    const LomTokenizer* tok,
    const LomToolCallC& tc,
    std::vector<int32_t>& ids
) {
    auto sp = [&](std::string_view s) { tok->encode_segment(s, true, ids); };
    auto dt = [&](std::string_view s) { tok->encode_segment(s, false, ids); };

    std::string name = tc.name ? tc.name : "";
    std::string args_str = tc.arguments_json ? tc.arguments_json : "";
    std::vector<JsonArgPair> pairs;
    bool ok = parse_json_object_pairs(args_str, pairs);

    std::string body = "<function=" + name + ">\n";
    if (ok) {
        for (const auto& kv : pairs) {
            body.append("<parameter=");
            body.append(kv.key);
            body.append(">\n");
            body.append(kv.value);
            body.append("\n</parameter>\n");
        }
    } else if (!args_str.empty()) {
        body.append("<parameter=input>\n");
        body.append(args_str);
        body.append("\n</parameter>\n");
    }
    body.append("</function>\n");

    sp("<tool_call>\n");
    dt(body);
    sp("</tool_call>");
}

} // namespace

extern "C" {

LomTokenizer* lom_tok_create(const char* arch, const char* tokenizer_dir) {
    if (!tokenizer_dir || !tokenizer_dir[0]) return nullptr;

    // Dispatch by architecture (or auto-detect from tokenizer files when arch is NULL/empty)
    if (arch && strcasecmp(arch, "muse_glimmer") == 0) {
        std::string tj_path = std::string(tokenizer_dir) + "/tokenizer.json";
        if (access(tj_path.c_str(), R_OK) == 0) {
            return load_muse_glimmer_bpe(tokenizer_dir);
        }
    }
    if (!arch || !arch[0] || strcasecmp(arch, "qwen4") == 0) {
        std::string tik_path = std::string(tokenizer_dir) + "/tiktoken.model";
        if (access(tik_path.c_str(), R_OK) == 0) {
            return load_qwen4_tiktoken(tokenizer_dir);
        }
    }
    if (!arch || !arch[0]) {
        std::string tj_path = std::string(tokenizer_dir) + "/tokenizer.json";
        if (access(tj_path.c_str(), R_OK) == 0) {
            return load_muse_glimmer_bpe(tokenizer_dir);
        }
    }

    fprintf(stderr, "LOM: Unsupported or missing tokenizer in %s (arch=%s)\n",
            tokenizer_dir, arch ? arch : "<auto>");
    return nullptr;
}

void lom_tok_destroy(LomTokenizer* tok) {
    delete tok;
}

const char* lom_tok_arch(const LomTokenizer* tok) { return tok ? tok->arch.c_str() : ""; }
int32_t lom_tok_vocab_size(const LomTokenizer* tok)     { return tok ? tok->vocab_size : 0; }
int32_t lom_tok_bos_id(const LomTokenizer* tok)         { return tok ? tok->bos_id : -1; }
int32_t lom_tok_eos_id(const LomTokenizer* tok)         { return tok ? tok->eos_id : -1; }
int32_t lom_tok_eot_id(const LomTokenizer* tok)         { return tok ? tok->eot_id : -1; }
int32_t lom_tok_im_start_id(const LomTokenizer* tok)    { return tok ? tok->im_start_id : -1; }
int32_t lom_tok_eom_id(const LomTokenizer* tok)         { return tok ? tok->eom_id : -1; }
int32_t lom_tok_message_id(const LomTokenizer* tok)     { return tok ? tok->message_id : -1; }
int32_t lom_tok_think_start_id(const LomTokenizer* tok)  { return tok ? tok->think_start_id : -1; }
int32_t lom_tok_think_end_id(const LomTokenizer* tok)    { return tok ? tok->think_end_id : -1; }
int32_t lom_tok_tool_call_open_id(const LomTokenizer* tok)  { return tok ? tok->tool_call_open_id : -1; }
int32_t lom_tok_tool_call_close_id(const LomTokenizer* tok) { return tok ? tok->tool_call_close_id : -1; }
int32_t lom_tok_vision_start_id(const LomTokenizer* tok) { return tok ? tok->vision_start_id : -1; }
int32_t lom_tok_vision_end_id(const LomTokenizer* tok)   { return tok ? tok->vision_end_id : -1; }
int32_t lom_tok_image_pad_id(const LomTokenizer* tok)    { return tok ? tok->image_pad_id : -1; }

int lom_tok_is_special(const LomTokenizer* tok, int32_t token_id) {
    if (!tok) return 0;
    return tok->special_id_set.count(token_id) ? 1 : 0;
}

int32_t lom_tok_encode(
    const LomTokenizer* tok,
    const char* utf8_text,
    int allow_special,
    int32_t** out_ids
) {
    if (!tok || !utf8_text || !out_ids) return -1;
    std::vector<int32_t> ids;
    tok->encode_segment(std::string_view(utf8_text), allow_special != 0, ids);
    int32_t* buf = (int32_t*)malloc(std::max<size_t>(1, ids.size()) * sizeof(int32_t));
    if (!buf) return -1;
    if (!ids.empty()) memcpy(buf, ids.data(), ids.size() * sizeof(int32_t));
    *out_ids = buf;
    return (int32_t)ids.size();
}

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
) {
    if (!tok || !out_ids) return -1;

    if (tok->kind == LomTokenizerKind::MuseGlimmerBPE) {
        return apply_chat_template_muse_glimmer_tools(
            tok, messages, n_messages, tools, n_tools,
            msg_image_counts, msg_n_images,
            reasoning_effort, add_generation_prompt, preserve_thinking,
            out_ids, out_image_offsets
        );
    }

    // Qwen4 chat + tool protocol (exact parity with encoding_qwen4.py!).
    std::string effort = (reasoning_effort && reasoning_effort[0]) ? reasoning_effort : "off";
    if (effort == "medium") effort = "low";
    if (effort != "off" && effort != "low" && effort != "high" && effort != "xhigh") {
        effort = "off";
    }

    // Build index order with consecutive tool-result reordering matching preceding assistant's tool_calls
    std::vector<int32_t> order;
    order.reserve((size_t)std::max<int32_t>(0, n_messages));
    {
        std::unordered_map<std::string, int32_t> tc_pos;
        int32_t i = 0;
        while (i < n_messages) {
            const char* r = messages[i].role ? messages[i].role : "user";
            if (strcmp(r, "assistant") == 0) {
                tc_pos.clear();
                if (messages[i].tool_calls && messages[i].n_tool_calls > 0) {
                    for (int32_t j = 0; j < messages[i].n_tool_calls; j++) {
                        if (messages[i].tool_calls[j].id && messages[i].tool_calls[j].id[0]) {
                            tc_pos.emplace(messages[i].tool_calls[j].id, j);
                        }
                    }
                }
                order.push_back(i++);
                continue;
            }
            if (strcmp(r, "tool") != 0) {
                order.push_back(i++);
                continue;
            }
            struct ToolRunEntry { int32_t pos; int32_t off; int32_t idx; };
            std::vector<ToolRunEntry> run;
            bool unresolved = false;
            int32_t off = 0;
            while (i < n_messages && messages[i].role && strcmp(messages[i].role, "tool") == 0) {
                int32_t pos = -1;
                if (messages[i].tool_call_id && messages[i].tool_call_id[0]) {
                    auto it = tc_pos.find(messages[i].tool_call_id);
                    if (it != tc_pos.end()) pos = it->second;
                }
                if (pos < 0) unresolved = true;
                run.push_back({pos, off++, i++});
            }
            if (!unresolved && run.size() > 1) {
                std::sort(run.begin(), run.end(), [](const ToolRunEntry& a, const ToolRunEntry& b) {
                    return a.pos != b.pos ? a.pos < b.pos : a.off < b.off;
                });
            }
            for (const auto& e : run) order.push_back(e.idx);
        }
    }

    int32_t last_user_ord = -1;
    if (!preserve_thinking) {
        for (int32_t oi = (int32_t)order.size() - 1; oi >= 0; oi--) {
            int32_t idx = order[(size_t)oi];
            if (messages[idx].role && strcmp(messages[idx].role, "user") == 0) {
                last_user_ord = oi;
                break;
            }
        }
    }

    std::vector<int32_t> ids;
    ids.reserve(512 + (size_t)std::max<int32_t>(0, n_tools) * 128);

    auto sp = [&](std::string_view s) { tok->encode_segment(s, true, ids); };
    auto dt = [&](std::string_view s) { tok->encode_segment(s, false, ids); };

    // 1. Official Qwen4 leading system turn (reasoning effort + optional # Tools block in position 0!)
    sp("<|im_start|>system\n");
    std::string effort_msg = "Reasoning effort is set to " + effort + ".";
    dt(effort_msg);
    if (tools && n_tools > 0) {
        sp("\n\n");
        render_qwen4_tools_block(tok, tools, n_tools, ids);
    }
    sp("<|im_end|>\n");

    int32_t img_out_cursor = 0;

    // 2. Render each conversation message
    for (int32_t oi = 0; oi < (int32_t)order.size(); oi++) {
        int32_t i = order[(size_t)oi];
        const char* role_c = messages[i].role ? messages[i].role : "user";
        std::string role(role_c);
        if (role == "developer") role = "system";
        std::string content   = messages[i].content ? messages[i].content : "";
        std::string reasoning = messages[i].reasoning_content ? messages[i].reasoning_content : "";

        if (role == "system") {
            sp("<|im_start|>system\n");
            if (!content.empty()) dt(content);
            sp("<|im_end|>\n");
        } else if (role == "user") {
            sp("<|im_start|>user\n");
            if (msg_image_counts && msg_n_images && msg_n_images[i] > 0 && msg_image_counts[i]) {
                int32_t n_imgs = msg_n_images[i];
                for (int32_t k = 0; k < n_imgs; k++) {
                    int32_t n_pads = msg_image_counts[i][k];
                    ids.push_back(tok->vision_start_id);
                    if (out_image_offsets) {
                        out_image_offsets[img_out_cursor] = (int32_t)ids.size();
                    }
                    img_out_cursor++;
                    if (n_pads > 0) {
                        ids.insert(ids.end(), (size_t)n_pads, tok->image_pad_id);
                    }
                    ids.push_back(tok->vision_end_id);
                }
            }
            if (!content.empty()) dt(content);
            sp("<|im_end|>\n");
        } else if (role == "tool") {
            sp("<|im_start|>tool\n");
            if (!content.empty()) dt(content);
            sp("\n<|im_end|>\n");
        } else if (role == "assistant") {
            sp("<|im_start|>assistant\n");
            bool use_raw = (messages[i].raw_tokens != nullptr && messages[i].n_raw_tokens > 0 &&
                            (preserve_thinking || oi >= last_user_ord));
            if (use_raw) {
                sp("<think>");
                if (messages[i].generated_think_off) sp("</think>");
                ids.insert(ids.end(), messages[i].raw_tokens, messages[i].raw_tokens + messages[i].n_raw_tokens);
                sp("<|im_end|>");
                sp("\n");
            } else {
                std::string trimmed_content = trim_whitespace_utf8(content);
                std::string trimmed_reason  = (!preserve_thinking && oi < last_user_ord)
                    ? std::string()
                    : trim_whitespace_utf8(reasoning);
                sp("<think>");
                if (!trimmed_reason.empty()) dt(trimmed_reason);
                sp("</think>");
                if (!trimmed_content.empty()) dt(trimmed_content);
                if (messages[i].tool_calls && messages[i].n_tool_calls > 0) {
                    for (int32_t j = 0; j < messages[i].n_tool_calls; j++) {
                        render_qwen4_tool_call(tok, messages[i].tool_calls[j], ids);
                    }
                }
                sp("<|im_end|>");
                sp("\n");
            }
        }
    }

    // 3. Generation prompt
    if (add_generation_prompt) {
        sp("<|im_start|>assistant\n");
        sp("<think>");
        if (effort == "off") {
            sp("</think>");
        }
    }

    int32_t* buf = (int32_t*)malloc(std::max<size_t>(1, ids.size()) * sizeof(int32_t));
    if (!buf) return -1;
    if (!ids.empty()) memcpy(buf, ids.data(), ids.size() * sizeof(int32_t));
    *out_ids = buf;
    return (int32_t)ids.size();
}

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
) {
    if (!tok || !out_ids) return -1;
    std::vector<LomApiMessageC> api_msgs;
    api_msgs.reserve((size_t)std::max<int32_t>(0, n_messages));
    for (int32_t i = 0; i < n_messages; i++) {
        LomApiMessageC am{};
        am.role                = messages[i].role;
        am.content             = messages[i].content;
        am.reasoning_content   = messages[i].reasoning_content;
        am.raw_tokens          = messages[i].raw_tokens;
        am.n_raw_tokens        = messages[i].n_raw_tokens;
        am.generated_think_off = messages[i].generated_think_off;
        api_msgs.push_back(am);
    }
    return lom_tok_apply_chat_template_tools(
        tok, api_msgs.data(), n_messages, nullptr, 0,
        msg_image_counts, msg_n_images,
        reasoning_effort, add_generation_prompt, preserve_thinking,
        out_ids, out_image_offsets
    );
}

int32_t lom_tok_apply_chat_template(
    const LomTokenizer* tok,
    const LomChatMessageC* messages,
    int32_t n_messages,
    const char* reasoning_effort,
    int add_generation_prompt,
    int preserve_thinking,
    int32_t** out_ids
) {
    return lom_tok_apply_chat_template_mm(
        tok, messages, n_messages, nullptr, nullptr,
        reasoning_effort, add_generation_prompt, preserve_thinking, out_ids, nullptr
    );
}

void lom_tok_free_ids(int32_t* ids) {
    free(ids);
}

char* lom_tok_decode(
    const LomTokenizer* tok,
    const int32_t* ids,
    int32_t n_ids,
    int skip_special_tokens
) {
    if (!tok) return nullptr;
    std::string out;
    out.reserve((size_t)std::max<int32_t>(0, n_ids) * 4u + 16u);
    for (int32_t i = 0; i < n_ids; i++) {
        int32_t tid = ids[i];
        if (tid < 0 || tid >= tok->vocab_size) continue;
        if (skip_special_tokens && tok->special_id_set.count(tid)) continue;
        out.append(tok->id_to_bytes[tid]);
    }
    char* res = (char*)malloc(out.size() + 1);
    if (!res) return nullptr;
    memcpy(res, out.data(), out.size());
    res[out.size()] = '\0';
    return res;
}

void lom_tok_free_str(char* s) {
    free(s);
}

const char* lom_tok_piece_bytes(const LomTokenizer* tok, int32_t token_id, size_t* out_len) {
    if (!tok || token_id < 0 || token_id >= tok->vocab_size) {
        if (out_len) *out_len = 0;
        return "";
    }
    const std::string& s = tok->id_to_bytes[token_id];
    if (out_len) *out_len = s.size();
    return s.data();
}

LomUTF8Stream* lom_utf8_stream_create(void) {
    return new LomUTF8Stream();
}

void lom_utf8_stream_destroy(LomUTF8Stream* st) {
    delete st;
}

void lom_utf8_stream_reset(LomUTF8Stream* st) {
    if (st) st->pending.clear();
}

size_t lom_utf8_stream_push(
    LomUTF8Stream* st,
    const LomTokenizer* tok,
    int32_t token_id,
    int skip_special,
    char* out_buf,
    size_t out_cap
) {
    if (!st || !tok || !out_buf || out_cap == 0) return 0;
    out_buf[0] = '\0';
    if (token_id < 0 || token_id >= tok->vocab_size) return 0;
    if (skip_special && tok->special_id_set.count(token_id)) return 0;
    st->pending.append(tok->id_to_bytes[token_id]);

    size_t ready = utf8_complete_prefix_len(st->pending);
    if (ready == 0) return 0;
    size_t emit = std::min(ready, out_cap - 1);
    memcpy(out_buf, st->pending.data(), emit);
    out_buf[emit] = '\0';
    st->pending.erase(0, emit);
    return emit;
}

size_t lom_utf8_stream_flush(LomUTF8Stream* st, char* out_buf, size_t out_cap) {
    if (!st || !out_buf || out_cap == 0) return 0;
    size_t emit = std::min(st->pending.size(), out_cap - 1);
    if (emit > 0) memcpy(out_buf, st->pending.data(), emit);
    out_buf[emit] = '\0';
    st->pending.clear();
    return emit;
}

} // extern "C"

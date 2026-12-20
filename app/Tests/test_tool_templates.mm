#import <Foundation/Foundation.h>
#include "LomTokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void die(const char* msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(1);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const char* mg_dir = (argc >= 2) ? argv[1] : "/Users/shunta/Models/Muse-Glimmer-1.5-30B-metal";
        LomTokenizer* tok = lom_tok_create("muse_glimmer", mg_dir);
        if (!tok) die("Could not load Muse-Glimmer tokenizer");

        LomToolDefC tools[2]{};
        tools[0].name = "Bash";
        tools[0].description = "Run a shell command";
        tools[0].parameters_json = "{\"type\": \"object\", \"properties\": {\"command\": {\"type\": \"string\"}, \"timeout\": {\"type\": \"integer\"}}, \"required\": [\"command\"]}";
        tools[1].name = "Read";
        tools[1].description = "Read a file from disk";
        tools[1].parameters_json = "{\"type\": \"object\", \"properties\": {\"file_path\": {\"type\": \"string\"}}, \"required\": [\"file_path\"]}";

        LomToolCallC tc{};
        tc.id = "toolu_01";
        tc.name = "Bash";
        tc.arguments_json = "{\"command\": \"ls -la\", \"timeout\": 5000}";

        LomApiMessageC msgs[4]{};
        msgs[0].role = "system";
        msgs[0].content = "You are a helpful coding agent.";
        msgs[1].role = "user";
        msgs[1].content = "List files in workspace.";
        msgs[2].role = "assistant";
        msgs[2].reasoning_content = "I will run ls -la via Bash.";
        msgs[2].content = "Checking workspace files.";
        msgs[2].tool_calls = &tc;
        msgs[2].n_tool_calls = 1;
        msgs[3].role = "tool";
        msgs[3].tool_call_id = "toolu_01";
        msgs[3].content = "Makefile\nREADME.md";

        int32_t* ids = nullptr;
        int32_t n = lom_tok_apply_chat_template_tools(
            tok, msgs, 4, tools, 2, nullptr, nullptr, "high", 1, 1, &ids, nullptr
        );
        if (n <= 0 || !ids) die("lom_tok_apply_chat_template_tools failed");

        char* rendered = lom_tok_decode(tok, ids, n, 0);
        if (!rendered) die("lom_tok_decode failed");
        std::string s(rendered);

        auto require_substr = [&](const char* needle) {
            if (s.find(needle) == std::string::npos) {
                fprintf(stderr, "FAIL: Rendered template missing expected substring:\n%s\n\nFull rendered:\n%s\n", needle, s.c_str());
                exit(1);
            }
        };

        require_substr("<|begin_of_text|><|start|>system<|message|>");
        require_substr("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}");
        require_substr("\"additionalProperties\": false}");
        require_substr("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., Bash)\", \"user\".");
        require_substr("<|start|>assistant to=self<|message|>I will run ls -la via Bash.<|eom|>");
        require_substr("<|start|>assistant to=commentary<|message|>Checking workspace files.<|eom|>");
        require_substr("<|start|>assistant to=Bash<|message|><atem:function_calls>\n<atem:invoke name=\"Bash\">\n<atem:parameter name=\"command\">ls -la</atem:parameter>\n<atem:parameter name=\"timeout\">5000</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");
        require_substr("<|start|>tool Bash<|message|><tool_output name=\"Bash\">\nMakefile\nREADME.md\n</tool_output><|eot|>");
        require_substr("<|start|>assistant");

        printf("PASS Muse-Glimmer tool template formatting (%d tokens)\n", n);
        if (argc >= 3 && strcmp(argv[2], "--dump") == 0) {
            printf("=== IDS ===\n");
            for (int32_t i = 0; i < n; i++) {
                printf("%d%s", ids[i], (i + 1 < n) ? "," : "\n");
            }
        }

        lom_tok_free_str(rendered);
        lom_tok_free_ids(ids);
        lom_tok_destroy(tok);
        return 0;
    }
}

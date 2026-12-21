#import <Foundation/Foundation.h>
#include "lom_api.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

static int dummy_probe_dir(const char* dir) {
    if (!dir) return 0;
    @autoreleasepool {
        NSString* p = [[NSString stringWithUTF8String:dir] stringByAppendingPathComponent:@"dummy.flag"];
        return [[NSFileManager defaultManager] fileExistsAtPath:p] ? 1 : 0;
    }
}

static void dummy_get_info(LomModelInfo* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    snprintf(out->arch, sizeof(out->arch), "dummy_test");
    snprintf(out->display_name, sizeof(out->display_name), "Dummy-Test-1B");
    snprintf(out->quant_desc, sizeof(out->quant_desc), "Q4 Test");
    snprintf(out->default_shader, sizeof(out->default_shader), "dummy_kernels.metal");
    out->capabilities = LOM_CAP_BENCHMARK;
    out->hidden_size = 1024;
    out->vocab_size = 32000;
    out->max_context_default = 8192;
    out->active_bytes_per_tok_gb = 0.5;
}

int main() {
    @autoreleasepool {
        // 1. Verify built-in qwen4 & muse_glimmer backends are auto-registered
        const char* archs[16] = {nullptr};
        int n = lom_list_registered_archs(archs, 16);
        assert(n >= 2);
        bool found_qwen4 = false, found_mg = false;
        for (int i = 0; i < n; i++) {
            if (archs[i] && strcmp(archs[i], "qwen4") == 0) found_qwen4 = true;
            if (archs[i] && strcmp(archs[i], "muse_glimmer") == 0) found_mg = true;
        }
        assert(found_qwen4 && found_mg);
        printf("PASS: Built-in backend registry lists %d arch(es) including 'qwen4' and 'muse_glimmer'\n", n);

        // 2. Verify Qwen4 LomModelInfo metadata
        LomModelInfo q4info{};
        assert(lom_get_arch_info("qwen4", &q4info) == 1);
        assert(strcmp(q4info.arch, "qwen4") == 0);
        assert(strcmp(q4info.default_shader, "qwen4_kernels.metal") == 0);
        assert(q4info.hidden_size == 2048);
        assert(q4info.vocab_size == 248320);
        assert(q4info.vision_patch_size == 16);
        assert(q4info.max_context_limit == 1048576);
        assert(q4info.max_context_default == 1048576);
        assert((q4info.capabilities & LOM_CAP_VISION) != 0);
        assert((q4info.capabilities & LOM_CAP_REASONING_EFFORT) != 0);
        assert((q4info.capabilities & LOM_CAP_MTP) != 0);
        assert(std::fabs(q4info.active_bytes_per_tok_gb - 2.031) < 1e-6);
        printf("PASS: Qwen4 LomModelInfo metadata verified (%s, %s, %.3f GB/tok)\n",
               q4info.display_name, q4info.quant_desc, q4info.active_bytes_per_tok_gb);

        // 2b. Verify Muse-Glimmer-1.5-30B LomModelInfo metadata & vision grid
        LomModelInfo mginfo{};
        assert(lom_get_arch_info("muse_glimmer", &mginfo) == 1);
        assert(strcmp(mginfo.arch, "muse_glimmer") == 0);
        assert(strcmp(mginfo.default_shader, "muse_glimmer_kernels.metal") == 0);
        assert(mginfo.hidden_size == 6656);
        assert(mginfo.vocab_size == 202048);
        assert(mginfo.vision_patch_size == 14);
        assert(mginfo.max_context_limit == 1048576);
        assert(mginfo.max_context_default == 1048576);
        assert((mginfo.capabilities & LOM_CAP_VISION) != 0);
        assert((mginfo.capabilities & LOM_CAP_REASONING_EFFORT) != 0);
        assert((mginfo.capabilities & LOM_CAP_STATE_SNAPSHOT) != 0);
        assert(std::fabs(mginfo.active_bytes_per_tok_gb - 27.343) < 1e-3);
        printf("PASS: Muse-Glimmer LomModelInfo metadata verified (%s, %s, %.3f GB/tok)\n",
               mginfo.display_name, mginfo.quant_desc, mginfo.active_bytes_per_tok_gb);

        int mgh = 0, mgw = 0, mnt = 0;
        lom_vision_calc_grid("muse_glimmer", 504, 336, 1024 * 784, &mgh, &mgw, &mnt);
        assert(mgh == 24 && mgw == 36 && mnt == 216);
        printf("PASS: lom_vision_calc_grid('muse_glimmer', 504x336) -> grid=%dx%d, n_tokens=%d\n", mgh, mgw, mnt);

        // 3. Verify stateless vision grid dispatch via lom_vision_calc_grid
        int gh = 0, gw = 0, nt = 0;
        lom_vision_calc_grid("qwen4", 1024, 768, 786432, &gh, &gw, &nt);
        assert(gh > 0 && gw > 0 && nt == (gh / 2) * (gw / 2));
        printf("PASS: lom_vision_calc_grid('qwen4', 1024x768) -> grid=%dx%d, n_tokens=%d\n", gh, gw, nt);

        // 4. Verify manifest.json auto-detection (both explicit "arch" and legacy Qwen4 manifest)
        NSFileManager* fm = [NSFileManager defaultManager];
        NSString* tmpRoot = [NSTemporaryDirectory() stringByAppendingPathComponent:
            [NSString stringWithFormat:@"lom_reg_test_%u", arc4random()]];
        NSString* explicitDir = [tmpRoot stringByAppendingPathComponent:@"explicit_q4"];
        NSString* legacyDir   = [tmpRoot stringByAppendingPathComponent:@"legacy_q4"];
        NSString* mgQ4Dir     = [tmpRoot stringByAppendingPathComponent:@"mg_chips_q4"];
        NSString* customDir   = [tmpRoot stringByAppendingPathComponent:@"custom_dummy"];
        [fm createDirectoryAtPath:explicitDir withIntermediateDirectories:YES attributes:nil error:nil];
        [fm createDirectoryAtPath:legacyDir   withIntermediateDirectories:YES attributes:nil error:nil];
        [fm createDirectoryAtPath:mgQ4Dir     withIntermediateDirectories:YES attributes:nil error:nil];
        [fm createDirectoryAtPath:customDir   withIntermediateDirectories:YES attributes:nil error:nil];

        [@"{\"arch\":\"qwen4\",\"core_file\":\"qwen4_core.bin\"}"
            writeToFile:[explicitDir stringByAppendingPathComponent:@"manifest.json"]
             atomically:YES encoding:NSUTF8StringEncoding error:nil];

        [@"{\"hc_up_interleaved\":true,\"core_file\":\"qwen4_core.bin\"}"
            writeToFile:[legacyDir stringByAppendingPathComponent:@"manifest.json"]
             atomically:YES encoding:NSUTF8StringEncoding error:nil];
        [[NSData data] writeToFile:[legacyDir stringByAppendingPathComponent:@"qwen4_core.bin"] atomically:YES];

        [@"{\"arch\":\"muse_glimmer\",\"model_name\":\"Muse-Glimmer-1.5-30B-CHiPS-Abliterated\",\"quant_scheme\":\"q4_g64_span\",\"core_file\":\"muse_glimmer_core.bin\"}"
            writeToFile:[mgQ4Dir stringByAppendingPathComponent:@"manifest.json"]
             atomically:YES encoding:NSUTF8StringEncoding error:nil];

        char detected[32] = {0};
        assert(lom_detect_arch(explicitDir.UTF8String, detected, sizeof(detected)) == 1);
        assert(strcmp(detected, "qwen4") == 0);
        printf("PASS: Explicit manifest arch='qwen4' detected\n");

        memset(detected, 0, sizeof(detected));
        assert(lom_detect_arch(legacyDir.UTF8String, detected, sizeof(detected)) == 1);
        assert(strcmp(detected, "qwen4") == 0);
        printf("PASS: Legacy Qwen4 manifest (no 'arch' key) auto-detected as 'qwen4'\n");

        memset(detected, 0, sizeof(detected));
        assert(lom_detect_arch(mgQ4Dir.UTF8String, detected, sizeof(detected)) == 1);
        assert(strcmp(detected, "muse_glimmer") == 0);
        printf("PASS: Muse-Glimmer CHiPS-Abliterated Q4 manifest detected as 'muse_glimmer'\n");

        // 5. Verify dynamic registration of a second model backend
        static LomBackendOps dummyOps{};
        dummyOps.arch             = "dummy_test";
        dummyOps.default_shader   = "dummy_kernels.metal";
        dummyOps.probe_model_dir  = dummy_probe_dir;
        dummyOps.get_default_info = dummy_get_info;
        assert(lom_register_backend(&dummyOps) == 0);

        [[NSData data] writeToFile:[customDir stringByAppendingPathComponent:@"dummy.flag"] atomically:YES];
        memset(detected, 0, sizeof(detected));
        assert(lom_detect_arch(customDir.UTF8String, detected, sizeof(detected)) == 1);
        assert(strcmp(detected, "dummy_test") == 0);

        LomModelInfo dinfo{};
        assert(lom_get_arch_info("dummy_test", &dinfo) == 1);
        assert(strcmp(dinfo.display_name, "Dummy-Test-1B") == 0);
        printf("PASS: Dynamic multi-model backend registration & detection verified\n");

        [fm removeItemAtPath:tmpRoot error:nil];
        printf("ALL LOM REGISTRY TESTS PASSED!\n");
    }
    return 0;
}

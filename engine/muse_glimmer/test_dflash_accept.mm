// Statistical test of the lossless accept path: mg_df_tree -> mg_df_accept_rows -> mg_df_commit on a synthetic Markov
// target with a 24-token vocabulary. Every emitted sequence is completed to 3 tokens with the exact conditionals, so the
// joint distribution of the 3 tokens must equal p(a) p(b | a) p(c | b) whatever the drafter proposes. Chi-square test.
//
//   make test_dflash_accept && ./test_dflash_accept [muse_glimmer_kernels.metal]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "muse_glimmer_dflash.h"
#include <cmath>
#include <map>
#include <random>

static constexpr int kIds = 24, kBatch = 256, kLen = 3;
struct Case { const char* name; uint32_t rows, steps, children; float temperature, top_p; uint32_t top_k; float drift; int batches; uint32_t cands; float overflow = 0.0f; };

int main(int argc, char** argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@(argc > 1 ? argv[1] : "muse_glimmer_kernels.metal") encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lib = src ? [dev newLibraryWithSource:src options:nil error:&err] : nil;
        if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 2; }
        auto pso = [&](NSString* n) { return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:nil]; };
        id<MTLComputePipelineState> p_tree = pso(@"mg_df_tree"), p_acc = pso(@"mg_df_accept_rows"), p_com = pso(@"mg_df_commit");
        auto mk = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
        const size_t kTree = (sizeof(mgdf::DfTree) + 255u) & ~size_t(255), kRound = 256, kTop = 16u * 64u * 4u, kOut = 256, kR = 256;
        id<MTLBuffer> cid = mk(15 * 16 * 4), cval = mk(15 * 16 * 4), hp = mk(16 * 256 * 4), pred = mk(kIds * 512), succ = mk(kIds * 512), cn = mk(15 * 4);
        id<MTLBuffer> round = mk(kBatch * kRound), drnd = mk(kBatch * kR), arnd = mk(kBatch * kR), tree = mk(kBatch * kTree);
        id<MTLBuffer> tid = mk(kBatch * kTop), tval = mk(kBatch * kTop), tn = mk(kBatch * kR), rout = mk(kBatch * kOut);
        std::mt19937_64 rng(7);
        std::normal_distribution<float> nrm;
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        const Case cases[] = {
            {"greedy tree",            8,  7, 16, 0.0f, 1.0f,  1, 0.2f, 40, 16},
            {"chain, good drafter",    8,  7,  1, 1.0f, 1.0f, 24, 0.4f, 400, 16},
            {"tree, good drafter",     8,  7, 16, 1.0f, 1.0f, 24, 0.4f, 400, 16},
            {"tree, poor drafter",     8,  7, 16, 1.0f, 1.0f, 24, 2.0f, 400, 16},
            {"tree, T 0.7 top-p 0.9",  8,  7, 16, 0.7f, 0.9f, 24, 0.7f, 400, 16},
            {"tree, 16 rows top-k 5", 16, 15, 16, 1.3f, 1.0f,  5, 0.7f, 400, 16},
            {"16 rows, 3 steps",      16,  3, 16, 1.0f, 1.0f, 24, 0.7f, 400, 16},
            {"5 fresh candidates",     8,  7, 16, 1.0f, 1.0f, 24, 0.4f, 400, 5}, // the other slots repeat them with old scores
            {"1 fresh candidate",     16,  7, 16, 1.0f, 1.0f, 24, 0.4f, 200, 1},
            {"no candidates",          8,  7, 16, 1.0f, 1.0f, 24, 0.4f, 100, 0},
            {"some lists overflowed",  8,  7, 16, 1.0f, 1.0f, 24, 0.4f, 400, 16, 0.3f}, // stale slots repeat tokens
            {"overflow, greedy",       8,  7, 16, 0.0f, 1.0f,  1, 0.2f, 40, 16, 0.3f},
        };
        int bad = 0;
        for (const Case& C : cases) {
            // Target logits depend on the previous token; the drafter sees a perturbed copy of them.
            float lg[kIds][kIds];
            double P[kIds][kIds] = {};
            for (auto& r : lg) for (float& v : r) v = 1.6f * nrm(rng);
            for (int a = 0; a < kIds; a++) {
                std::vector<int> o(kIds);
                for (int i = 0; i < kIds; i++) o[i] = i;
                std::sort(o.begin(), o.end(), [&](int x, int y) { return lg[a][x] > lg[a][y]; });
                if (C.temperature <= 0.0f) { P[a][o[0]] = 1.0; continue; }
                double z = 0.0, cum = 0.0, s = 0.0;
                const int n = std::min<int>((int)C.top_k, kIds);
                for (int i = 0; i < n; i++) z += exp((lg[a][o[i]] - lg[a][o[0]]) / C.temperature);
                for (int i = 0; i < n; i++) {
                    double p = exp((lg[a][o[i]] - lg[a][o[0]]) / C.temperature) / z;
                    P[a][o[i]] = p; s += p; cum += p;
                    if (cum >= C.top_p) break;
                }
                for (double& p : P[a]) p /= s;
            }
            // score(c | prev) = unary + <pred[prev] * h, succ[c]>: a rank-24 table reproduces any (prev, c) matrix.
            __fp16* pr = (__fp16*)pred.contents; __fp16* su = (__fp16*)succ.contents; float* h = (float*)hp.contents;
            memset(pr, 0, pred.length); memset(su, 0, succ.length);
            for (int i = 0; i < 16 * 256; i++) h[i] = 1.0f;
            for (int a = 0; a < kIds; a++) { pr[a * 256 + a] = 1.0f; for (int c = 0; c < kIds; c++) su[c * 256 + a] = lg[a][c] + C.drift * nrm(rng); }
            std::map<int, double> hist;
            double acc = 0.0;
            const int anchor = 3;
            for (int b = 0; b < C.batches; b++) {
                @autoreleasepool {
                    for (int s = 0; s < 15; s++) {
                        std::vector<int> ids(kIds);
                        for (int i = 0; i < kIds; i++) ids[i] = i;
                        std::shuffle(ids.begin(), ids.end(), rng);
                        const bool over = u01(rng) < C.overflow;
                        const int distinct = over ? 5 : std::max(1, (int)C.cands);
                        for (int c = 0; c < 16; c++) {
                            ((int*)cid.contents)[s * 16 + c] = ids[c % distinct];
                            ((float*)cval.contents)[s * 16 + c] = 0.2f * nrm(rng) - (c < (int)C.cands ? 0.0f : 6.0f);
                        }
                        ((uint32_t*)cn.contents)[s] = over ? 0xFFFFFFFFu : C.cands;
                    }
                    for (int i = 0; i < kBatch; i++) {
                        *(mgdf::DfRound*)((uint8_t*)round.contents + i * kRound) = {100u, anchor, 0u, 0u, {}, {}};
                        for (int k = 0; k < 16; k++) ((float*)((uint8_t*)drnd.contents + i * kR))[k] = (float)u01(rng);
                        for (int k = 0; k < 32; k++) ((float*)((uint8_t*)arnd.contents + i * kR))[k] = (float)u01(rng);
                    }
                    mgdf::DfTreeParams tp{C.rows, C.steps, C.children, C.temperature};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:p_tree];
                    id<MTLBuffer> bt[] = {cid, cval, hp, pred, succ};
                    for (int k = 0; k < 5; k++) [e setBuffer:bt[k] offset:0 atIndex:k];
                    [e setBytes:&tp length:sizeof(tp) atIndex:8];
                    [e setBuffer:cn offset:0 atIndex:9];
                    for (int i = 0; i < kBatch; i++) {
                        [e setBuffer:round offset:i * kRound atIndex:5]; [e setBuffer:drnd offset:i * kR atIndex:6]; [e setBuffer:tree offset:i * kTree atIndex:7];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    }
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    for (int i = 0; i < kBatch; i++) {
                        const auto& T = *(const mgdf::DfTree*)((uint8_t*)tree.contents + i * kTree);
                        for (uint32_t r = 0; r < C.rows; r++) {
                            int* id = (int*)((uint8_t*)tid.contents + i * kTop) + r * 64; float* v = (float*)((uint8_t*)tval.contents + i * kTop) + r * 64;
                            const float* row = lg[T.tok[r]];
                            for (int k = 0; k < kIds; k++) id[k] = k;
                            std::sort(id, id + kIds, [&](int x, int y) { return row[x] > row[y]; });
                            for (int k = 0; k < kIds; k++) v[k] = row[id[k]];
                            ((uint32_t*)((uint8_t*)tn.contents + i * kR))[r] = std::min<uint32_t>(C.top_k, kIds);
                            // structure: parents first, first child has the smallest index, ancestors match
                            if (r > 0) {
                                const uint32_t p = T.parent[r];
                                if (p == 16u && T.anc[r] == (1u | (1u << r))) continue; // filler after the last candidate
                                if (p >= r || T.depth[r] != T.depth[p] + 1u || T.anc[r] != (T.anc[p] | (1u << r)) || T.first[p] == 0u || T.first[p] > r) {
                                    fprintf(stderr, "malformed tree at row %u\n", r); return 1;
                                }
                                for (uint32_t c = 1; c < r; c++) if (T.parent[c] == p && T.tok[c] == T.tok[r]) { fprintf(stderr, "duplicate sibling\n"); return 1; }
                            }
                        }
                    }
                    mgdf::DfAcceptParams ap{C.rows, 100u, C.temperature, C.top_p, C.top_k, {0, 0, 0}};
                    cb = [q commandBuffer]; e = [cb computeCommandEncoder];
                    [e setComputePipelineState:p_acc];
                    [e setBytes:&ap length:sizeof(ap) atIndex:6];
                    for (int i = 0; i < kBatch; i++) {
                        [e setBuffer:tid offset:i * kTop atIndex:0]; [e setBuffer:tval offset:i * kTop atIndex:1]; [e setBuffer:tn offset:i * kR atIndex:2];
                        [e setBuffer:tree offset:i * kTree atIndex:3]; [e setBuffer:arnd offset:i * kR atIndex:4]; [e setBuffer:rout offset:i * kOut atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(C.rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e setComputePipelineState:p_com];
                    [e setBytes:&ap length:sizeof(ap) atIndex:2];
                    for (int i = 0; i < kBatch; i++) {
                        [e setBuffer:rout offset:i * kOut atIndex:0]; [e setBuffer:round offset:i * kRound atIndex:1]; [e setBuffer:tree offset:i * kTree atIndex:3];
                        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    }
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    for (int i = 0; i < kBatch; i++) {
                        const auto& R = *(const mgdf::DfRound*)((uint8_t*)round.contents + i * kRound);
                        std::vector<int> out(R.tok + 1, R.tok + 1 + R.n_acc);
                        out.push_back(R.anchor);
                        acc += R.n_acc;
                        if (R.pos != 101u + R.n_acc || R.fallback) { fprintf(stderr, "bad round state\n"); return 1; }
                        while ((int)out.size() < kLen) {
                            double t = u01(rng), a = 0.0; int pick = 0;
                            for (int k = 0; k < kIds; k++) if (P[out.back()][k] > 0.0) { pick = k; a += P[out.back()][k]; if (t < a) break; }
                            out.push_back(pick);
                        }
                        hist[(out[0] * kIds + out[1]) * kIds + out[2]] += 1.0;
                    }
                }
            }
            // Pool cells with an expected count below 10.
            const double N = (double)C.batches * kBatch;
            double chi = 0.0, pe = 0.0, po = 0.0, impossible = 0.0; int df = -1;
            for (int a = 0; a < kIds; a++) for (int b = 0; b < kIds; b++) for (int c = 0; c < kIds; c++) {
                const double e = N * P[anchor][a] * P[a][b] * P[b][c];
                auto it = hist.find((a * kIds + b) * kIds + c);
                const double o = it == hist.end() ? 0.0 : it->second;
                if (e == 0.0) { impossible += o; continue; }
                if (e < 10.0) { pe += e; po += o; continue; }
                chi += (o - e) * (o - e) / e; df++;
            }
            if (pe > 0.0) { chi += (po - pe) * (po - pe) / pe; df++; }
            const double z = df > 0 ? (std::cbrt(chi / df) - (1.0 - 2.0 / (9.0 * df))) / std::sqrt(2.0 / (9.0 * df)) : 0.0; // Wilson-Hilferty
            const bool ok = impossible == 0.0 && z < 4.0;
            bad += !ok;
            printf("%-24s accepted/round %.2f  chi2 %.0f  df %d  z %+.2f  impossible %.0f  %s\n", C.name, acc / N, chi, df, z, impossible, ok ? "ok" : "FAIL");
            fflush(stdout);
        }
        return bad ? 1 : 0;
    }
}

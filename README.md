# Qwen4 Metal — Zero-Overhead Native macOS Chat App & Custom Metal Engine

Apple Silicon 向けにゼロから最適化した **Qwen4-35B-A3B カスタム Metal 推論エンジン** と、Python / IPC / HTTP / WebView / SwiftUI 差分更新のオーバーヘッドを一切排除した **100% ネイティブ macOS チャットアプリ (`Qwen4Metal.app`)** です。

---

## ハードウェア限界性能（Apple M1 Max 64GB 実測値）

モデル: `Qwen4-35B-A3B-metal` (`qwen4_core.bin` 20.97 GB + `qwen4_ple_q4.bin` 10.56 GB, GPU 確保 32.54 GB / 64.42 GB, Context 16,384)  
M1 Max 生 DRAM 読み出し帯域天井: **356–362 GB/s**（理論バス 409.6 GB/s / 1 トークンあたり実効読み出し 2.031 GB / Metal バリア排水 2.2–3.3 µs）

### 総合デコード性能（Pure M=1 ＆ Lossless MTP-1）

| 構成 | Wall (tok/s) | GPU (tok/s) | Host+UI Overhead | 実効帯域 / 備考 |
|---|---:|---:|---:|---|
| 1. 元エンジン (Sequential CB, CPU Sample, 最適化前) | 87.27 | — | — | 177.2 GB/s（基準値） |
| 2. 旧 2-Deep パイプライン (最適化前) | 105.80 | 106.34 | 0.51% | 214.9 GB/s |
| 3. **新 Pure M=1 パイプライン (Greedy, 128 tok ピーク)** | **126.44** | **129.09** | **0.56%** | **256.8 GB/s（72.1% of 356 GB/s 天井）** |
| 4. **新 Pure M=1 パイプライン (Top-K/P `T=0.7`, 128 tok ピーク)** | **125.01** | **129.62** | **0.53%** | **253.9 GB/s（`cpu_fallbacks = 0`）** |
| 5. **新 Pure M=1 実チャット (日本語技術解説, `T=0.7`, 200 tok)** | **126.00** | **127.20** | **0.95%** | **元エンジン比 +44.4% 高速化** |
| 6. **新 Lossless MTP-1 (日本語技術解説, `T=0.7`, acc 64.5%)** | **121.13** | **128.56** | — | 完全同一分布（厳密棄却サンプリング） |
| 7. **新 Lossless MTP-1 (C++17 コード生成, `T=0.7`, acc 92.3%)** | **139.32** | **148.18** | — | **M=1 DRAM 帯域の壁を突破（元比 +59.6%）** |

### 主要コンポーネント別 DRAM 帯域達成率（Pure M=1 / Apple M1 Max）

| コンポーネント | 転送量 | 実測時間 | 実効帯域 | 物理天井比（バリア込み） |
|---|---:|---:|---:|---:|
| `1x lm_head [248320×2048]` (`gemv_q4_g64_fm64_nr4`) | 286.1 MB | **0.755 ms** | **378.9 GB/s** | **100%**（生コピー超え） |
| `30x Lin in_ab_sk4 \|\| in_qkvz NR4` | 432.6 MB | **1.255 ms** | **344.8 GB/s** | **99.2%** |
| `10x Full Attn qkv_idx` + `attn_o_hc` | 160.7 MB | **0.503 ms** | **319.5 GB/s** | **95%+** |
| `30x Lin out_proj_hc` (`out_proj_sk2_nr2_fm64_hc_inject`) | 141.6 MB | **0.496 ms** | **285.6 GB/s** | **91.5%** |
| `40x MoE ALL` (`rtr_sk4 + topk\|\|sh + pure_gu + dn_3SG`) | 679.1 MB | **2.456 ms** | **276.6 GB/s** | **92%+** |
| `30x Fused 1-TG/head DeltaNet` (`uint4` 8×BF16, 30b) | 70.0 MB | **0.300 ms** | **233.1 GB/s** | **86%+** |
| `81x Hyper-Connection` (`norm + sk8_down + interl_up`) | 196.0 MB | **1.469 ms** | **133.5 GB/s** | 243 バリア律速 |

- **元エンジン比 +44.4%（Pure M=1: `87.27` → `126.0–129.6 tok/s`）、Lossless MTP-1 で最大 +59.6%（`139.3 tok/s Wall` / `148.2 tok/s GPU`）高速化**
- **ライブ GUI ストリーミング時のホスト＋UI オーバーヘッドは 0.5–1.3%**（ヘッドレス GPU 限界性能と同等）
- **マルチターン KV / DeltaNet プレフィックスキャッシュ 100% ヒット**（履歴数百〜数千トークンでも 0ms 再利用）
- **数値精度・トークナイザ完全一致**：元エンジン出力とコサイン類似度 `1.000000` / ビット完全一致、M=2/M=3 検証カーネルも `cos_sim = 0.999997+`、公式 `Qwen4FastTokenizer`（tiktoken + `encoding_qwen4.py`）と全 4 段階 Reasoning Effort (`off`/`low`/`high`/`xhigh`) で 100% ビット一致

---

## ゼロオーバーヘッド＆DRAM帯域限界設計の要点

### 1. Custom Metal 推論エンジン (`engine/`)
- **ゼロループ・シフトレス Q4_g64 GEMV (`dot64_q4_fm`, `gemv_q4_g64_fm64_nr4`)**: IEEE-754 ビットマスク展開で 64 重み/レーン（1 グループ/レーン）を一括演算し、`lm_head` で **378.9 GB/s**、`lin_qkvz` で **344.8 GB/s** を達成。
- **イン TG Split-K=2 Out-Proj ＆ Split-3SG MoE Down (`out_proj_sk2_nr2_fm64_hc_inject`, `moe_down_reduce_hc_m1`)**: アトミックやスクラッチ書き戻しを一切使わずにスレッドグループ内並列リダクション＋HC 残差注入を融合し、40 層 MoE Down を `0.979 ms` → **`0.741 ms`** に短縮。
- **1-TG/Head 16-Byte `uint4` 融合 DeltaNet (`dn_conv_step_fused_1tg_m1_pipe`, `dn_conv_step_fused_1tg_m2_snap`)**: Conv1D + SiLU + L2Norm + BF16 状態更新（`uint4` 8×BF16 コアレス転送）+ RMSNormGated を 1 ディスパッチへ完全融合し、M=1 で 30 バリア、M=2 で 60 バリア＋スナップショット書き出し 50% を削減。
- **UNPACK-ONCE M=2/M=3 ＆ GPU フィルタ付き Lossless MTP (`dot32_q4_m2_uonce`, `gpu_mtp_filter_*`)**: Q4 重みのデクオンタイズを 2〜3 トークンで 1 回に共有してレジスタスピルを完全回避（`M=2 lm_head` **348.9 GB/s**、`M=2 30x lin_qkvz` **301 GB/s**）。さらに GPU 側で Argmax／候補フィルタを実行し CPU 側を O(K) 疎棄却サンプリング化することで、MTP ラウンド間の CPU 処理を **`0.001–0.003 ms`** まで圧縮。
- **2-Deep ゼロバブル GPU パイプライン ＆ 並列早期終了 GPU サンプラー (`gpu_sample_finalize`)**: Per-TG ローカル圧縮＋並列早期終了 Top-K/Top-P 抽出により、実テキストの確率的サンプリング（`T=0.7`）でも Greedy と同等の **126–129.6 tok/s** を維持（`cpu_fallbacks = 0`）。
- **100% オン GPU Q4 PLE Lookup (`ple_ngram_lookup_q4`) ＆ `MTLResidencySet`**: 10.56 GB の `qwen4_ple_q4.bin` と全 32.54 GB の重み・状態を GPU IOMMU へ事前常駐化し、1 トークン目のストールと ARC オーバーヘッドを排除。
- **GPU 可視アトミックキャンセル**: ストップボタン押下・`Esc` で実行中の次トークンを GPU カーネル側で即座に安全中断し、KV / DeltaNet 状態整合性を 100% 維持。

### 2. 100% ネイティブ C++ トークナイザ & 推論ランナー (`app/Sources/Core/`)
- **Pure C++ Tiktoken BPE & 公式 Qwen4 チャットテンプレート (`Qwen4Tokenizer.mm`)**: `tiktoken.model`（248,044 語彙）と `tokenizer_config.json`（276 特殊トークン）を 60 ms で読み込み、Python 依存ゼロで動作。CJK・絵文字を絶対に破損しないステートフル UTF-8 ストリーミングデコーダ内蔵。
- **専用 P-Core スレッド + ロックフリー SPSC リングバッファ (`Qwen4SessionRunner.mm`)**: `QOS_CLASS_USER_INTERACTIVE` の専用スレッドと `.latencyCritical` アクティビティで App Nap / E-core 降格を防止。推論コールバック内はアトミック 16K リングバッファへの書き込み（~5 ns）のみでロック・メモリ確保・ObjC 呼び出しゼロ。
- **自動マルチターン・プレフィックスキャッシュ管理**: 会話履歴の生のトークン列とエンジン内状態（4 スロットのスナップショット対応）を追跡し、再プリフィルを完全スキップ。

### 3. ゼロオーバーヘッド AppKit ネイティブ UI (`app/Sources/UI/`)
- **AppKit + 30Hz コアレッシング描画**: SwiftUI の毎トークン差分計算を排し、30Hz（設定で 60Hz 変更可）でリングバッファを一括ドレインして `NSTextStorage` へ `O(|delta|)` 追記。アイドル時はタイマー完全停止で **CPU 0.0%**。
- **日本語 IME 完全対応 & リッチ Markdown**: 変換中の `Return` 誤送信を防止（`hasMarkedText()` ガード）。生成完了後にのみ Markdown・シンタックスハイライト付きコードカード（コピーボタン付）・折りたたみ可能な Thinking ボックスを描画。
- **リアルタイム・ハードウェアテレメトリ & 内蔵ベンチマーク**: ツールバーのライブ速度ピルから、Wall / GPU tok/s・オーバーヘッド %・実効メモリ帯域幅・KV キャッシュ使用量を確認し、ワンクリックで 100 トークン限界性能ベンチマークを実行可能。

---

## ディレクトリ構成

```text
qwen4-metal/
├── Makefile                        # ワンコマンドビルド・テスト・起動
├── engine/                         # kuroko/qwen4-metal 由来 + ゼロバブル GPU 拡張エンジン
│   ├── qwen4_api.h                 # C API（後方互換 + ゼロオーバーヘッド拡張 API）
│   ├── qwen4_engine.mm             # Metal パイプライン / MTLResidencySet / BinaryArchive
│   ├── qwen4_kernels.metal         # Q4_g64 GEMV / DeltaNet / QSA / GPU PLE / GPU Sampling
│   ├── Makefile                    # libqwen4_metal.dylib 単体ビルド用
│   └── ...                         # 変換・検証用スクリプト群
└── app/
    ├── Resources/                  # Info.plist, AppIcon.icns 生成スクリプト
    ├── Sources/
    │   ├── Core/                   # Qwen4Tokenizer (C++), Qwen4SessionRunner (P-core + SPSC)
    │   ├── Models/                 # モデル自動検出 (/Users/shunta/Models), 設定, セッション保存
    │   ├── Rendering/              # Markdown + シンタックスハイライト
    │   └── UI/                     # 純 AppKit ネイティブ UI (SplitView, Toolbar, Popovers)
    └── Tests/
        ├── test_tokenizer_parity.mm # 公式 Tiktoken / チャットテンプレート完全一致テスト
        ├── test_engine_accuracy.mm  # ビット一致・マルチターン・キャンセル・GPUサンプル精度テスト
        └── bench_zero_overhead.mm   # Baseline vs Pipelined vs SessionRunner 比較ベンチマーク
└── training/                        # 全40層 MLX QLoRA・BF16 Model Soup・評価の再現コード一式
    ├── fast_gdn_autograd.py         # 3.8x 高速 8-SG Metal GatedDeltaNet VJP カーネル
    ├── train_qwen4_qlora.py         # 40層 MLX QLoRA 学習器（exact_sft_loss 搭載）
    ├── merge_lora_to_metal.py       # ゼロオーバーヘッド BF16 Model Soup → 単発 Q4_g64 パッチャー
    ├── check_pfgen.py               # 公式 pfgen-bench 評価ランナー
    ├── run_jfbench_metal.py         # 公式 pfnet/jfbench-verified 評価ランナー
    ├── reproduce_v4_soup.sh         # ワンコマンド再現スクリプト
    └── data_generation/             # ゼロリーク SFT データ生成スクリプト群
```

---

## ゼロオーバーヘッド全40層 QLoRA チューニング（JFBench & `pfgen-bench`）

本リポジトリの [`training/`](training/README.md) には、推論カーネル・`Q4_g64` レイアウトを一切変更せず（**推論オーバーヘッド 0%**）に、日本語指示追従性能と 100字 QA 品質を同時強化する学習・マージ・評価パイプライン一式を収録しています。

- **公開モデル重み**: [`mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen`](https://huggingface.co/mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen)（v4）
- **公開 SFT データセット**: [`mitmul/Qwen4-35B-A3B-JFBench-SFT`](https://huggingface.co/datasets/mitmul/Qwen4-35B-A3B-JFBench-SFT)（ゼロリーク検証済み）

| モデル | JFBench-Verified `n=1` (200問, Judge: `gemma-4-31b-it`) | Rule-135 | LLM-65 | `pfgen-bench` (10-trial) | デコード速度 (`wall / gpu tok/s`) |
|---|---:|---:|---:|---:|---:|
| Base Q4 (`Qwen4-35B-A3B-metal`) | `118/200` (59.00%) | `65/135` (48.15%) | `53/65` (81.54%) | `0.5334` (1t) | `111.0 / 112.8` (`fb=0`) |
| `v4-r1` (`r=16, s=32, 1600 iters`) | `137/200` (68.50%) | `81/135` (60.00%) | `56/65` (86.15%) | `0.9979` (2t) | `112.7 / 114.7` (`fb=0`) |
| `v4-r4-1800` (`r=32, s=16, 1800 iters`) | `135/200` (67.50%) | `78/135` (57.78%) | `57/65` (87.69%) | `1.0160` (2t) | `108.0 / 109.8` (`fb=0`) |
| **最終 `v4-soup` (`0.70*r1 + 0.60*r4`, `lm_head×1.20`)** | **`140/200` (70.00%)** | **`83/135` (61.48%)** | **`57/65` (87.69%)** | **`1.0282 ± 0.0140`** (500/500) | **Core `112.1 / 114.3`** (`fb=0`) |

詳細は [`training/README.md`](training/README.md) を参照してください。

---

## ビルドと起動

### 必要環境
- Apple Silicon Mac（推奨ユニファイドメモリ 48GB 以上、64GB 推奨）
- macOS 15 以降、Xcode Command Line Tools
- `/Users/shunta/Models/Qwen4-35B-A3B-metal/`（変換済み重み）および `/Users/shunta/Models/Qwen--Qwen4-35B-A3B/`（`tiktoken.model`, `tokenizer_config.json`）  
  ※ `/Users/shunta/Models/Qwen4-35B-A3B-metal-tuned/` などの追加モデルも自動検出し、ツールバーから切り替え可能です。

### ビルド・起動コマンド

```bash
# エンジン (libqwen4_metal.dylib) とネイティブアプリ (build/Qwen4Metal.app) をビルド
make all

# アプリを起動（Finder から build/Qwen4Metal.app をダブルクリックでも可）
make run
```

### 検証テスト・ベンチマーク

```bash
# 全テスト・ベンチマークをビルド
make tests

# 1. トークナイザ & チャットテンプレート検証
./build/test_tokenizer_parity

# 2. エンジン数値精度・マルチターン・キャンセル・GPUサンプリング検証
./build/test_engine_accuracy

# 3. Baseline vs GPUパイプライン vs SessionRunner ヘッドトゥヘッド計測
./build/bench_zero_overhead

# 4. ライブ GUI 自動テスト（スクリーンショット保存対応）
./build/Qwen4Metal.app/Contents/MacOS/Qwen4Metal --self-test-ui --effort off
```

---

## ショートカットキー

| キー | 操作 |
|---|---|
| `Return` | メッセージ送信（日本語 IME 変換中は確定のみ） |
| `Shift + Return` | 改行 |
| `Esc` / `⌘.` | 生成を即座に中断 |
| `⌘N` | 新規チャット |
| `⌘K` | 現在の会話をクリア |
| `⌘T` | ハードウェアテレメトリを表示 |
| `⌘B` | 内蔵 100 トークン限界性能ベンチマークを実行 |
| `⌘,` | 推論・サンプリング設定 |
| `⌘\` | サイドバーの表示 / 非表示 |

# Qwen4 Metal — Zero-Overhead Native macOS Chat App & Custom Metal Engine

Apple Silicon 向けにゼロから最適化した **Qwen4-35B-A3B カスタム Metal 推論エンジン** と、Python / IPC / HTTP / WebView / SwiftUI 差分更新のオーバーヘッドを一切排除した **100% ネイティブ macOS チャットアプリ (`Qwen4Metal.app`)** です。

---

## ハードウェア限界性能（Apple M1 Max 64GB 実測値）

モデル: `Qwen4-35B-A3B-metal` (`qwen4_core.bin` 20.97 GB + `qwen4_ple_q4.bin` 10.56 GB, GPU 確保 32.54 GB / 64.42 GB, Context 16,384)  
M1 Max 生 DRAM 帯域天井: **356.23 GB/s**（1トークンあたり実効読み出し 2.031 GB）

| 構成 | Wall (tok/s) | GPU (tok/s) | Host+UI Overhead | 実効帯域 | HW 天井比 |
|---|---:|---:|---:|---:|---:|
| 1. 元エンジン (Sequential CB, CPU Sample) | 87.27 | — | — | 177.2 GB/s | 49.8% |
| 2. 2-Deep GPU パイプライン (GPU Argmax, T=0) | 105.80 | 106.34 | **0.51%** | 214.9 GB/s | 60.3% |
| 3. 2-Deep GPU パイプライン (GPU Top-K/P, T=0.7) | 103.29 | 103.79 | **0.48%** | 209.8 GB/s | 58.9% |
| 4. `Qwen4SessionRunner` Turn 1 (P-core + SPSC + 30Hz) | 107.34 | 107.90 | **0.52%** | 218.0 GB/s | 61.2% |
| 5. `Qwen4SessionRunner` Turn 2 (Multi-Turn KV Hit) | 106.49 | 108.04 | **1.46%** | 216.3 GB/s | 60.7% |
| 6. **`Qwen4Metal.app` ライブ UI ストリーミング (通常, 551 tok)** | **108.08** | **108.76** | **0.64%** | **219.5 GB/s** | **61.6%** |
| 7. **`Qwen4Metal.app` ライブ UI ストリーミング (思考モード Low, 1170 tok)** | **105.88** | **106.53** | **0.62%** | **215.0 GB/s** | **60.4%** |

- **元エンジン比 +23.8% 高速化**（`87.27` → `108.08 tok/s`）
- **ライブ GUI ストリーミング時のホスト＋UI オーバーヘッドは 0.62–0.64%**（ヘッドレス GPU 限界性能と同等）
- **マルチターン KV / DeltaNet プレフィックスキャッシュ 100% ヒット**（履歴 1,237 トークンでも Turn 2 TTFT は **294.6 ms** で一定）
- **数値精度・トークナイザ完全一致**：元エンジン出力とコサイン類似度 `1.000000` / ビット完全一致、公式 `Qwen4FastTokenizer`（tiktoken + `encoding_qwen4.py`）と全 4 段階 Reasoning Effort (`off`/`low`/`high`/`xhigh`) で 100% ビット一致

---

## ゼロオーバーヘッド設計の要点

### 1. Custom Metal 推論エンジン (`engine/`)
- **2-Deep ゼロバブル GPU パイプライン (`qwen4_generate_stream`)**: トークン `N` の GPU 実行中にトークン `N+1` のコマンドバッファを先行エンコードし、CPU↔GPU 同期バブル（約 0.6–0.8 ms/tok）を完全消去。
- **100% オン GPU サンプリング (`gpu_argmax_*`, `gpu_sample_*`)**: 248,320 語彙の Greedy Argmax および Top-K/Top-P サンプリング（Threadgroup メモリ上の並列 Bitonic Sort）を GPU 上で完結させ、毎トークンの 993 KB ロジット CPU 読み戻しを完全廃止（`cpu_fallbacks = 0`）。
- **100% オン GPU Q4 PLE Lookup (`ple_ngram_lookup_q4`)**: 10.56 GB の `qwen4_ple_q4.bin` をゼロコピー `newBufferWithBytesNoCopy` で GPU に直結し、Layer 0 計算とオーバーラップさせてクリティカルパス `0.000 ms` 化。
- **`MTLResidencySet` + 起動時ウォームアップ**: 全 32.54 GB の重み・KV・DeltaNet 状態を GPU IOMMU へ事前常駐化し、1 トークン目の IOGPU 配線ストールを完全排除。
- **Single Unretained CommandBuffer + `MTLBinaryArchive`**: `[queue commandBufferWithUnretainedReferences]` で毎トークンの Objective-C ARC オーバーヘッドを排除し、コンパイル済み PSO をディスクキャッシュ（`~/Library/Caches/Qwen4Metal`）。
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
```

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

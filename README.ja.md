# LOM — LLMs Optimized for Metal

[English](README.md) | **日本語**

**LOM (LLMs Optimized for Metal)** は、Apple Silicon のユニファイドメモリ上で複数モデルの推論をハードウェア限界速度まで引き出すための**モデル別最適化カスタム Metal 推論エンジン群**と、それらをゼロオーバーヘッド共通 C API（`engine/common/lom_api.h`）で統合する **100% ネイティブ macOS AppKit チャットアプリ (`LOM.app`)** です。Python / IPC / HTTP / WebView / SwiftUI 差分更新のオーバーヘッドを一切排除し、テキスト・画像・PDF をすべてローカル Apple Silicon GPU 上で高速処理します。

---

## 対応モデル

| モデルファミリー | Arch ID | エンジン実装 | 主な機能 | M1 Max ピーク速度 |
|---|---|---|---|---|
| **Qwen4-35B-A3B**（Hybrid GatedDeltaNet + QSA + 257-Expert MoE + 27層 ViT） | `qwen4` | [`engine/qwen4/`](engine/qwen4/README.md) | Q4_g64 GEMV/GEMM、ネイティブ 27層 Metal Vision（画像・PDF）、3D M-RoPE、Lossless MTP、Reasoning Effort (`off`/`low`/`high`/`xhigh`)、4スロット状態スナップショット | **126.4–129.6 tok/s** (Pure M=1) / **139.3–148.2 tok/s** (Lossless MTP-1) |
| **Muse-Glimmer-1.5-30B**（52層 Dense Hybrid SWA/NoPE + 50層 ViT-G/14） | `muse_glimmer` | [`engine/muse_glimmer/`](engine/muse_glimmer/README.md) | 劣化ゼロ `Q8_sym_g64` GEMV/HMMA、ネイティブ 50層 Metal ViT-G/14 Vision（画像・PDF）、GQA-16 Split-KV、Lossless PLD 投機デコード、Reasoning Strength (`low`/`medium`/`high`/`xhigh`)、4スロット状態スナップショット | **12.41–12.53 tok/s**（`339.4–342.6 GB/s`, **生 DRAM 天井の 95.3–96.2%**） |

> LOM は `engine/<arch>/` 配下にモデルアーキテクチャごとのハードウェア限界 Metal 最適化実装（および必要に応じ `training/<arch>/` 配下に学習・評価パイプライン）を追加していける設計です。すべてのバックエンドは `LomBackendOps` を通じて `liblom.dylib` と `LOM.app` に統合され、**GPU デコードループ内のディスパッチオーバーヘッドは 0%** です。

---

## ハードウェア限界性能：`qwen4` バックエンド（Apple M1 Max 64GB 実測値）

モデル: `Qwen4-35B-A3B-metal` (`qwen4_core.bin` 20.97 GB + `qwen4_ple_q4.bin` 10.56 GB, GPU 確保 32.54 GB / 64.42 GB, Context 16,384; オプション `qwen4_vision.bin` 894 MB は初回画像/PDF送信時のみ遅延ロード)  
M1 Max 生 DRAM 読み出し帯域天井: **356–362 GB/s**（理論バス 409.6 GB/s / 1 トークンあたり実効読み出し 2.031 GB / Metal バリア排水 2.2–3.3 µs）

### 総合デコード性能（Pure M=1 ＆ Lossless MTP-1）

| 構成 | Wall (tok/s) | GPU (tok/s) | Host+UI Overhead | 実効帯域 / 備考 |
|---|---:|---:|---:|---|
| 1. 元エンジン (Sequential CB, CPU Sample, 最適化前) | 87.27 | — | — | 177.2 GB/s（基準値） |
| 2. 旧 2-Deep パイプライン (最適化前) | 105.80 | 106.34 | 0.51% | 214.9 GB/s |
| 3. **Pure M=1 パイプライン (Greedy, 128 tok ピーク)** | **126.44** | **129.09** | **0.56%** | **256.8 GB/s（72.1% of 356 GB/s 天井）** |
| 4. **Pure M=1 パイプライン (Top-K/P `T=0.7`, 128 tok ピーク)** | **125.01** | **129.62** | **0.53%** | **253.9 GB/s（`cpu_fallbacks = 0`）** |
| 5. **Pure M=1 実チャット (日本語技術解説, `T=0.7`, 200 tok)** | **126.00** | **127.20** | **0.95%** | **元エンジン比 +44.4% 高速化** |
| 6. **Lossless MTP-1 (日本語技術解説, `T=0.7`, acc 64.5%)** | **121.13** | **128.56** | — | 完全同一分布（厳密棄却サンプリング） |
| 7. **Lossless MTP-1 (C++17 コード生成, `T=0.7`, acc 92.3%)** | **139.32** | **148.18** | — | **M=1 DRAM 帯域の壁を突破（元比 +59.6%）** |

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
- **マルチターン KV / DeltaNet プレフィックスキャッシュ 100% ヒット**（テキスト・画像・PDF 混在チャットでも履歴を再利用して 0ms スキップ）
- **数値精度・トークナイザ完全一致**：テキスト推論は元エンジン出力とコサイン類似度 `1.000000` / ビット完全一致、Metal Vision Encoder は BF16/FP32 参照実装と **`cos_sim = 0.999995`**（`mean_diff = 0.00011`）、公式 `Qwen4FastTokenizer`（tiktoken + `encoding_qwen4.py`）と全 4 段階 Reasoning Effort (`off`/`low`/`high`/`xhigh`) で 100% ビット一致

---

## ハードウェア限界性能：`muse_glimmer` バックエンド（Apple M1 Max 64GB 実測値）

- **公開済み変換モデル（Hugging Face・変換不要で `LOM.app` から即実行可能）**: [`mitmul/Muse-Glimmer-1.5-30B-Metal-Q8`](https://huggingface.co/mitmul/Muse-Glimmer-1.5-30B-Metal-Q8)（`muse_glimmer_core.bin` 30.03 GB `Q8_sym_g64` + `muse_glimmer_vision.bin` 3.85 GB FP16 50層 ViT-G/14 + トークナイザ + `manifest.json` 同梱）

モデル: `Muse-Glimmer-1.5-30B-metal` (`MTLResidencySet` により GPU 30.52 GB / 64.42 GB 常駐、最大 Context 32,768; Vision は初回画像/PDF送信時のみ遅延ロード)  
1 トークンあたり実効読み出し: **27.343 GB/tok**（52層 Dense + 202,048 語彙独立 `lm_head`） / M1 Max 生 DRAM 読み出し天井 **356.23 GB/s**

### 公称ベンチマーク劣化ゼロ検証 & 総合実測性能

| 項目 / 構成 | 実測値 | 備考 |
|---|---|---|
| **52層テキスト BF16 参照一致度** | **CosSim = `0.9999926`**, **KL = `0.000000`** | Top-5 順位完全一致；`amax` スケール `Q8_sym_g64` + FP16 埋め込み/KV + FP32 残差/Norm |
| **50層 Vision 一致度 (`use_ij_pos_encoding=true`)** | **CosSim vs FP32 = `0.99998`** (336×336) / **`0.99993`** (336×504) | 216 視覚トークン `1,239 ms`；FP32 残差で Layer 49 オーバーフロー完全回避 |
| **実生成 2-Deep パイプライン (`T=1.0, top_p=0.95, top_k=64`)** | **12.50 tok/s wall** / **12.51 tok/s GPU** | **341.8 GB/s（356.2 GB/s 天井の 95.9%）**, `cpu_fallbacks = 0`, **ホスト遅延 0.08%** |
| **Quick Bench（Sync M=1 / 2-Deep Pipelined）** | **12.53 tok/s** (`342.6 GB/s`, **96.2%**) / **12.41 tok/s** (`339.4 GB/s`, **95.3%**) | ホスト遅延 `0.32%`；Prefill 512 tok: `124.6 tok/s` (`4,108 ms`) |
| **Lossless PLD 投機デコード（コード編集タスク）** | **1.06×**（`11.16` → `11.83 tok/s`, **100% ビット完全一致**） | 追加重みゼロ、`hmma_8x64x64` バッチ検証 |
| **ライブ `LOM.app` GUI マルチターン（テキスト・画像）** | **UI オーバーヘッド 0.06–0.08%**, **KV キャッシュ 100% ヒット** | テキスト `449 tok` / 画像 `830 tok` を 0ms 再利用、`to=self`/`to=user` 完全分離 |

### コンポーネント別 DRAM 帯域達成率（`muse_glimmer` M=1 / Apple M1 Max）

| コンポーネント（全52層 + 独立 LM Head） | 転送量 | 実測時間 | 実効帯域 |
|---|---:|---:|---:|
| `52x attn_qkvg  [8704×6656]` (`mg_gemv_q8_4lpg_nr2`) | 3,106.7 MB | **9.005 ms** | **345.0 GB/s** |
| `52x attn_o     [6656×4096]` (`mg_gemv_q8_sk2_nr2`) | 1,462.0 MB | **4.095 ms** | **357.0 GB/s** |
| `52x mlp_gu+act [39936×6656]` (`mg_gemv_q8_sk2_swiglu`) | 14,254.3 MB | **39.247 ms** | **363.2 GB/s** |
| `52x mlp_down   [6656×19968]` (`mg_gemv_q8_sk2_nr2`) | 7,127.1 MB | **20.056 ms** | **355.4 GB/s** |
| `1x  lm_head    [202048×6656]` (`mg_gemv_q8_sk2_lm_head`) | 1,386.9 MB | **3.794 ms** | **365.5 GB/s** |
| **全重み GEMV 合計** | **27,337.0 MB** | **76.197 ms** | **358.8 GB/s** |

---

## ネイティブ画像・PDF マルチモーダル対応（Metal Vision + PDFKit）

外部 Python プロセスや OCR ライブラリを一切使わず、Vision 対応バックエンド（`qwen4` / `muse_glimmer`）それぞれの Vision Tower を Metal GPU 上で直接実行します。

- **`qwen4` ゼロコピー 27 層 Metal ViT + 2×2 Spatial Merger (`engine/qwen4/qwen4_vision.mm`)**: `MPSMatrixMultiplication` (FP16 GEMM) + カスタム Metal カーネル（LayerNorm、2D Vision RoPE、Bidirectional SDPA、GELU、Bilinear `pos_embed` 補間）を単一コマンドバッファで実行（`qwen4_vision.bin`, 894 MB, 遅延ロード）。`mrope_section = [11, 11, 10]` の 3D M-RoPE とマルチターン KV 再利用により、2 ターン目以降も **111–119 tok/s** を維持します。
- **`muse_glimmer` ゼロコピー 50 層 Metal ViT-G/14 + Adapter (`engine/muse_glimmer/muse_glimmer_vision.mm`)**: 50 層 ViT-G/14（`patch=14`、32×32 ウィンドウ/フル可変長 SDPA、`use_ij_pos_encoding=true` バイリニア補間、2D Axial RoPE、FP32 残差ストリーム、2×2 `pixel_shuffle`、2 層 GELU Adapter、Projection、`perception_emb_norm`）を単一コマンドバッファで実行（`muse_glimmer_vision.bin`, 3.85 GB, 遅延ロード）。FP32 参照一致度 **`0.99993–0.99998`**・2 ターン目以降の画像再エンコード 0ms を実現しています。
- **ネイティブ Apple `PDFKit` / `CoreGraphics` 連携 (`AttachmentProcessor.swift`)**:
  - **対応形式**: PNG, JPEG, WebP, HEIC, TIFF, GIF, BMP, PDF
  - **PDF 処理**: 最大 8 ページをモデルの ViT ネイティブ解像度グリッドへ直接ベクタラスタライズ（スキャン PDF・図表・日本語文字を高精細認識）、9 ページ目以降は `PDFPage.string` によるテキスト抽出を自動併用。
  - **3 通りの添付方法**: 入力欄左の `+` ボタン（または `⌘O`）、ウィンドウ全体への **ドラッグ＆ドロップ**、クリップボードからの **画像・ファイル貼付（`⌘V`）** に対応。

---

## アーキテクチャの要点

### 1. マルチモデル共通エンジン層 ＆ レジストリ (`engine/common/`)
- **ゼロオーバーヘッド共通 C API (`lom_api.h`, `lom_registry.mm`)**: 各モデルバックエンドが `LomBackendOps` を実装してレジストリに登録する設計です。`manifest.json` の `"arch"` フィールド（および既存マニフェスト向け自動プローブ）からモデルアーキテクチャを自動判別し、機能フラグ（`LOM_CAP_VISION` / `LOM_CAP_REASONING_EFFORT` / `LOM_CAP_MTP` / `LOM_CAP_STATE_SNAPSHOT` / `LOM_CAP_BENCHMARK`）や 1 トークンあたり実効転送量（`active_bytes_per_tok_gb`）をアプリ層へ動的に提供します。
- **Apple Silicon 共通マイクロベンチマーク (`bench_bw.mm`, `tune_kernels.mm`)**: 生 DRAM 帯域天井の計測や Q4/FP16 カーネルの単体チューニングに使用します。

### 2. モデル別カスタム Metal バックエンド (`engine/<arch>/`)
- **`engine/qwen4/`（Qwen4-35B-A3B）**:
  - **ゼロループ・シフトレス Q4_g64 GEMV (`dot64_q4_fm`, `gemv_q4_g64_fm64_nr4`)**: IEEE-754 ビットマスク展開で 64 重み/レーン（1 グループ/レーン）を一括演算し、`lm_head` で **378.9 GB/s**、`lin_qkvz` で **344.8 GB/s** を達成。
  - **イン TG Split-K=2 Out-Proj ＆ Split-3SG MoE Down (`out_proj_sk2_nr2_fm64_hc_inject`, `moe_down_reduce_hc_m1`)**: アトミックやスクラッチ書き戻しを一切使わずにスレッドグループ内並列リダクション＋HC 残差注入を融合し、40 層 MoE Down を `0.979 ms` → **`0.741 ms`** に短縮。
  - **1-TG/Head 16-Byte `uint4` 融合 DeltaNet (`dn_conv_step_fused_1tg_m1_pipe`, `dn_conv_step_fused_1tg_m2_snap`)**: Conv1D + SiLU + L2Norm + BF16 状態更新（`uint4` 8×BF16 コアレス転送）+ RMSNormGated を 1 ディスパッチへ完全融合。
  - **UNPACK-ONCE M=2/M=3 ＆ GPU フィルタ付き Lossless MTP (`dot32_q4_m2_uonce`, `gpu_mtp_filter_*`)**: Q4 重みのデクオンタイズを 2〜3 トークンで 1 回に共有（`M=2 lm_head` **348.9 GB/s**、`M=2 30x lin_qkvz` **301 GB/s**）し、MTP ラウンド間の CPU 処理を **`0.001–0.003 ms`** まで圧縮。
  - **2-Deep ゼロバブル GPU パイプライン ＆ 並列早期終了 GPU サンプラー (`gpu_sample_finalize`)**: 確率的サンプリング（`T=0.7`）でも Greedy と同等の **126–129.6 tok/s** を維持（`cpu_fallbacks = 0`）。
  - **100% オン GPU Q4 PLE Lookup (`ple_ngram_lookup_q4`) ＆ `MTLResidencySet`**: 全 32.54 GB の重み・状態を GPU IOMMU へ事前常駐化し、1 トークン目のストールと ARC オーバーヘッドを排除。
  - **GPU 可視アトミックキャンセル**: ストップボタン押下・`Esc` で実行中の次トークンを GPU カーネル側で即座に安全中断し、KV / DeltaNet 状態整合性を 100% 維持。
- **`engine/muse_glimmer/`（Muse-Glimmer-1.5-30B）**:
  - **劣化ゼロ `Q8_sym_g64` コアレス GEMV ＆ 転置 HMMA GEMM (`mg_gemv_q8_4lpg_nr2`, `mg_gemv_q8_sk2_*`, `mg_gemm_q8_hmma_*`)**: FP16 非正規化丸めを避けるため生の `amax` を FP16 保持（`1/127` は FP32 エピローグで 1 回のみ乗算）し、M=1 デコードで **345–365.5 GB/s**、Prefill で **5.66 TFLOPS**（`64×64×64` HMMA）を実現。
  - **Muse-Glimmer-1.5 アーキテクチャ完全再現**: 52 層（3:1 ハイブリッド `sliding_attention` W=2048 NEOX RoPE `θ=500000` + `full_attention` NoPE）、スケーレス埋め込み RMSNorm、Centered サンドイッチ RMSNorm（`1+w`、`eps=1e-5` / `1e-8`、`float4` ベクトル融合）、Plain `final_norm`、重みなし QK-Norm（`Q *= 3.87`）、要素別 Sigmoid 出力ゲート、融合 SwiGLU、`20 * tanh(x * 0.196116 / 20)` Softcap を厳密実装。
  - **GQA-16 共有 KV Split-KV デコード Attention (`mg_gqa_decode_splitkv`)**: 16 個の Q ヘッドに対し K/V をスレッドグループメモリへ 1 回のみ読み込み（KV DRAM 転送 1/16）、4096 スロット SWA リングバッファ（`& 4095`）により投機デコードのロールバックにも対応。
  - **2-Deep パイプライン・オン GPU 厳密 Top-K/P（`T=1.0, top_p=0.95, top_k=64`）・Lossless PLD 投機デコード**: 公式サンプリング条件で **12.50 tok/s wall / 12.51 tok/s GPU（生 DRAM 天井の 95.9%, `cpu_fallbacks = 0`）** を達成し、n-gram Prompt Lookup Decoding による 100% ロスレス高速化も備えています。

### 3. 100% ネイティブ C++ マルチモデル・トークナイザ & 推論ランナー (`app/Sources/Core/`)
- **共通ネイティブ C++ トークナイザ (`LomTokenizer.h/.mm`)**: アーキテクチャごとにディスパッチする高速ネイティブトークナイザで、**Qwen4**（`tiktoken.model` + `encoding_qwen4.py`, ~45 ms ロード）と **Muse-Glimmer-1.5**（28 MB `tokenizer.json` を直接パースする高速 JSON リーダー、202,048 語彙 + 439,802 明示 BPE マージのフラットハッシュテーブル、公式 `chat_template.jinja` 完全一致、~168 ms ロード）に対応。CJK・絵文字を絶対に破損しない `LomUTF8Stream` を内蔵します。
- **モデル非依存の専用 P-Core スレッド + ロックフリー SPSC リング (`LomSessionRunner.h/.mm`)**: `lom_api.h` を介し `QOS_CLASS_USER_INTERACTIVE` 専用スレッド＋`.latencyCritical` アクティビティで実行。Qwen4 の `<think>...</think>` と Muse-Glimmer-1.5 の `to=self`/`to=user` チャネル分離の双方を制御トークン漏洩ゼロで処理し、推論コールバック内はアトミック 16K リングバッファへの書き込み（~5 ns）のみでロック・メモリ確保・ObjC 呼び出しゼロです。
- **自動マルチターン・プレフィックス＆画像埋め込みキャッシュ**: 会話履歴の生のトークン列・画像キー・エンジン内状態（Slot-0 システムプロンプトキャッシュを含む 4 スロットスナップショット）を追跡し、再プリフィルと画像再エンコードを完全スキップ。

### 4. ゼロオーバーヘッド AppKit ネイティブ UI (`app/Sources/UI/`)
- **AppKit + 30Hz コアレッシング描画 (`LOM.app`)**: 30Hz（設定で 15Hz / 60Hz 変更可）でリングバッファを一括ドレインして `NSTextStorage` へ `O(|delta|)` 追記。アイドル時はタイマー完全停止で **CPU 0.0%**。
- **複数モデル自動検出 & ケイパビリティ連動 UI**: 変換済み LOM モデルディレクトリ（`Qwen4-35B-A3B`、`Muse-Glimmer-1.5-30B` 等）を自動検出し、`lom_detect_arch` でアーキテクチャと機能フラグを判別。モデル切替時に Reasoning Effort セレクタ（`Off/Low/High/XHigh` ↔ `Low/Med/High/XHigh`）・推奨サンプリング設定・4K〜32K コンテキスト選択を自動適応します。
- **リッチなマルチモーダル UX・日本語 IME 完全対応・リアルタイムテレメトリ**: ドラッグ＆ドロップ／貼付、変換中 `Return` の `hasMarkedText()` ガード、シンタックスハイライト付きコードカード、折りたたみ可能な Thinking ブロック、リアルタイム帯域・速度表示、ワンクリック 100 トークンベンチマークを搭載。

---

## ディレクトリ構成

```text
lom/
├── Makefile                            # ワンコマンドビルド（全エンジン + LOM.app）・テスト・起動
├── README.md                           # 英語版 README
├── README.ja.md                        # 日本語版 README（本ドキュメント）
├── engine/
│   ├── Makefile                        # engine/liblom.dylib・各モデル dylib・マイクロベンチビルド
│   ├── common/                         # 複数モデル共通 C API・レジストリ・Metal マイクロベンチ
│   │   ├── lom_api.h                   # 統一 C API & LomBackendOps vtable
│   │   ├── lom_registry.mm             # バックエンド登録 & manifest.json アーキテクチャ自動検出
│   │   ├── bench_bw.mm                 # Apple Silicon 生 DRAM 帯域 & Q4 GEMV 計測
│   │   └── tune_kernels.mm             # Metal Q4 GEMV カーネルチューナー
│   ├── qwen4/                          # Qwen4-35B-A3B 最適化 Metal バックエンド
│   │   ├── Makefile                    # libqwen4_metal.dylib 単体ビルド用
│   │   ├── README.md                   # Qwen4 エンジン詳細ドキュメント
│   │   ├── qwen4_api.h                 # Qwen4 直接 C API + lom_qwen4_backend()
│   │   ├── qwen4_engine.mm             # Metal パイプライン / MTLResidencySet / 3D M-RoPE / LOM アダプタ
│   │   ├── qwen4_vision.h/.mm          # ネイティブ 27層 Metal ViT + 2×2 Spatial Merger
│   │   ├── qwen4_kernels.metal         # Q4_g64 GEMV / DeltaNet / QSA / M-RoPE / Vision カーネル
│   │   ├── convert_weights.py          # BF16 safetensors → ゼロコピー qwen4_core.bin + manifest.json
│   │   ├── convert_vision.py           # BF16 safetensors → ゼロコピー qwen4_vision.bin 変換
│   │   └── ...                         # リパック・検証・プロファイル用スクリプト群
│   └── muse_glimmer/                   # Muse-Glimmer-1.5-30B 劣化ゼロ Q8 ハードウェア限界 Metal バックエンド
│       ├── Makefile                    # libmuse_glimmer_metal.dylib 単体ビルド用
│       ├── README.md                   # Muse-Glimmer エンジン詳細ドキュメント・実測結果
│       ├── muse_glimmer_api.h          # Muse-Glimmer 直接 C API + lom_muse_glimmer_backend()
│       ├── muse_glimmer_engine.mm      # Metal パイプライン / MTLResidencySet / PLD / LOM アダプタ
│       ├── muse_glimmer_vision.h/.mm   # ネイティブ 50層 Metal ViT-G/14 + Adapter + Projection
│       ├── muse_glimmer_kernels.metal  # Q8_sym_g64 GEMV/HMMA・GQA-16 Split-KV・Sampler・ViT カーネル
│       ├── convert_weights.py          # BF16 safetensors → ゼロコピー 30.0 GB Q8 muse_glimmer_core.bin
│       ├── convert_vision.py           # BF16 safetensors → ゼロコピー 3.85 GB FP16 muse_glimmer_vision.bin
│       ├── verify_and_bench.py         # 全52層 BF16・50層 Vision 一致検証・帯域内訳・PLD 計測
│       └── bench_q8.mm                 # Q8_sym_g64 GEMV / HMMA カーネルマイクロベンチマーク
├── app/                                # LOM.app — 100% ネイティブ macOS AppKit チャットアプリ
│   ├── Resources/                      # Info.plist, LOM AppIcon.icns 生成スクリプト
│   ├── Sources/
│   │   ├── Core/                       # LomBridge.h, LomTokenizer (C++), LomSessionRunner (P-core + SPSC)
│   │   ├── Models/                     # AttachmentProcessor (PDFKit/CG), モデル検出, 設定, セッション保存
│   │   ├── Rendering/                  # Markdown + シンタックスハイライト
│   │   └── UI/                         # 純 AppKit ネイティブ UI (SplitView, Toolbar, DropView, Cards)
│   └── Tests/
│       ├── test_lom_registry.mm        # マルチモデルレジストリ・自動検出・Vision グリッド単体テスト
│       ├── test_tokenizer_parity.mm    # 公式トークナイザ / チャットテンプレート完全一致テスト
│       ├── test_engine_accuracy.mm     # ビット一致・マルチターン・キャンセル・GPUサンプル精度テスト
│       └── bench_zero_overhead.mm      # Sync vs Pipelined vs LomSessionRunner 比較ベンチマーク
└── training/
    └── qwen4/                          # Qwen4-35B-A3B 全40層 MLX QLoRA・BF16 Model Soup・評価一式
        ├── fast_gdn_autograd.py        # 3.8x 高速 8-SG Metal GatedDeltaNet VJP カーネル
        ├── train_qwen4_qlora.py        # 40層 MLX QLoRA 学習器（exact_sft_loss 搭載）
        ├── merge_lora_to_metal.py      # ゼロオーバーヘッド BF16 Model Soup → 単発 Q4_g64 パッチャー
        ├── check_pfgen.py              # 公式 pfgen-bench 評価ランナー
        ├── run_jfbench_metal.py        # 公式 pfnet/jfbench-verified 評価ランナー
        ├── reproduce_v4_soup.sh        # ワンコマンド再現スクリプト
        └── data_generation/            # ゼロリーク SFT データ生成スクリプト群
```

---

## 新しいモデルバックエンドを追加する手順

1. `engine/<arch>/` を作成し、最適化 Metal シェーダ（`<arch>_kernels.metal`）・Objective-C++ 推論エンジン・重み変換スクリプト（`manifest.json` に `"arch": "<arch>"` を出力）・`const LomBackendOps* lom_<arch>_backend(void)` を実装します。
2. `engine/common/lom_registry.mm` に `lom_<arch>_backend()` を登録します。
3. `app/Sources/Core/LomTokenizer.mm` に `<arch>` 用トークナイザ／チャットテンプレートを追加し、必要に応じ `app/Sources/Models/ChatModels.swift` のトークナイザ検出ルールを追記します。
4. ルート `Makefile` と `engine/Makefile` の `ENGINE_OBJ_FILES` / `SHADER_FILES` にオブジェクトと `.metal` ファイルを追加すると、`LOM.app` がシェーダの同梱・モデル自動検出・UI 適応を自動で行います。

---

## ゼロオーバーヘッド全40層 QLoRA チューニング（`training/qwen4/`）

[`training/qwen4/`](training/qwen4/README.md) には、Qwen4-35B-A3B の推論カーネル・`Q4_g64` レイアウトを一切変更せず（**推論オーバーヘッド 0%**）に、日本語指示追従性能と 100字 QA 品質を同時強化する学習・マージ・評価パイプライン一式を収録しています。

- **公開モデル重み**: [`mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen`](https://huggingface.co/mitmul/Qwen4-35B-A3B-Metal-Q4-pfgen)（v4）
- **公開 SFT データセット**: [`mitmul/Qwen4-35B-A3B-JFBench-SFT`](https://huggingface.co/datasets/mitmul/Qwen4-35B-A3B-JFBench-SFT)（ゼロリーク検証済み）

| モデル | JFBench-Verified `n=1` (200問, Judge: `gemma-4-31b-it`) | Rule-135 | LLM-65 | `pfgen-bench` (10-trial) | デコード速度 (`wall / gpu tok/s`) |
|---|---:|---:|---:|---:|---:|
| Base Q4 (`Qwen4-35B-A3B-metal`) | `118/200` (59.00%) | `65/135` (48.15%) | `53/65` (81.54%) | `0.5334` (1t) | `111.0 / 112.8` (`fb=0`) |
| `v4-r1` (`r=16, s=32, 1600 iters`) | `137/200` (68.50%) | `81/135` (60.00%) | `56/65` (86.15%) | `0.9979` (2t) | `112.7 / 114.7` (`fb=0`) |
| `v4-r4-1800` (`r=32, s=16, 1800 iters`) | `135/200` (67.50%) | `78/135` (57.78%) | `57/65` (87.69%) | `1.0160` (2t) | `108.0 / 109.8` (`fb=0`) |
| **最終 `v4-soup` (`0.70*r1 + 0.60*r4`, `lm_head×1.20`)** | **`140/200` (70.00%)** | **`83/135` (61.48%)** | **`57/65` (87.69%)** | **`1.0282 ± 0.0140`** (500/500) | **Core `112.1 / 114.3`** (`fb=0`) |

詳細は [`training/qwen4/README.md`](training/qwen4/README.md) を参照してください。

---

## ビルドと起動

### 必要環境
- Apple Silicon Mac（対象モデルに応じたユニファイドメモリ容量。30B–35B クラスは 48–64GB 推奨）
- macOS 15 以降、Xcode Command Line Tools
- `~/Models/` 配下の変換済み LOM モデルディレクトリ（例: `~/Models/Qwen4-35B-A3B-metal/`, `~/Models/Muse-Glimmer-1.5-30B-Metal-Q8/`）および対応トークナイザ  
  ※ `~/Models/` 配下の全対応モデルは自動検出され、ツールバーから切り替え可能です。

```bash
# 方法 A（推奨）: Hugging Face から変換済み Muse-Glimmer-1.5-30B Metal 重みを直接ダウンロード
hf download mitmul/Muse-Glimmer-1.5-30B-Metal-Q8 \
  --local-dir ~/Models/Muse-Glimmer-1.5-30B-Metal-Q8

# 方法 B: 元の BF16 safetensors からローカル変換
# Qwen4-35B-A3B ネイティブ Metal Vision 重み (894 MB) 変換
python3 engine/qwen4/convert_vision.py \
  --src-dir /path/to/Qwen--Qwen4-35B-A3B \
  --out-path /path/to/Qwen4-35B-A3B-metal/qwen4_vision.bin

# Muse-Glimmer-1.5-30B 劣化ゼロ Q8 重み (30.0 GB) + 50層 Vision 重み (3.85 GB) 変換
python3 engine/muse_glimmer/convert_weights.py \
  --src-dir /path/to/meta-models--Muse-Glimmer-1.5-30B \
  --out-dir /path/to/Muse-Glimmer-1.5-30B-metal
python3 engine/muse_glimmer/convert_vision.py \
  --src-dir /path/to/meta-models--Muse-Glimmer-1.5-30B \
  --out-path /path/to/Muse-Glimmer-1.5-30B-metal/muse_glimmer_vision.bin
```

### ビルド・起動コマンド

```bash
# 統一エンジン (engine/liblom.dylib + 各モデル dylib) とネイティブアプリ (build/LOM.app) をビルド
make all

# アプリを起動（Finder から build/LOM.app をダブルクリックでも可）
make run
```

### 検証テスト・ベンチマーク

```bash
# 全テスト・ベンチマークをビルド
make tests

# 1. マルチモデルレジストリ・アーキテクチャ自動検出・Vision グリッド検証（重み不要）
./build/test_lom_registry

# 2. トークナイザ & チャットテンプレート検証（Qwen4・Muse-Glimmer-1.5）
./build/test_tokenizer_parity

# 3. エンジン数値精度・マルチターン・キャンセル・GPUサンプリング検証
./build/test_engine_accuracy
python3 engine/muse_glimmer/verify_and_bench.py

# 4. Sync vs GPUパイプライン vs LomSessionRunner ヘッドトゥヘッド計測
./build/bench_zero_overhead

# 5. ライブ GUI 自動テスト（モデル指定 / テキスト / 画像 / PDF 添付＆スクリーンショット保存対応）
./build/LOM.app/Contents/MacOS/LOM --self-test-ui --effort off
./build/LOM.app/Contents/MacOS/LOM --self-test-ui --model /Users/shunta/Models/Muse-Glimmer-1.5-30B-metal --effort low --screenshot /tmp/ui_mg.png
./build/LOM.app/Contents/MacOS/LOM --self-test-ui --model /Users/shunta/Models/Muse-Glimmer-1.5-30B-metal --effort low --self-test-attach /path/to/sample.png --screenshot /tmp/ui_mg_vis.png
```

---

## ショートカットキー

| キー | 操作 |
|---|---|
| `Return` | メッセージ送信（日本語 IME 変換中は確定のみ） |
| `Shift + Return` | 改行 |
| `⌘O` | 画像または PDF ファイルを添付 |
| `⌘V` | テキスト・スクリーンショット・コピーした画像/PDF を貼付 |
| `Esc` / `⌘.` | 生成を即座に中断 |
| `⌘N` | 新規チャット |
| `⌘K` | 現在の会話をクリア |
| `⌘T` | ハードウェアテレメトリを表示 |
| `⌘B` | 内蔵 100 トークン限界性能ベンチマークを実行 |
| `⌘,` | 推論・サンプリング設定 |
| `⌘\` | サイドバーの表示 / 非表示 |

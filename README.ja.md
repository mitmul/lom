# LOM — LLMs Optimized for Metal

[English](README.md) | **日本語**

**LOM (LLMs Optimized for Metal)** は、Apple Silicon のユニファイドメモリ上で複数モデルの推論をハードウェア限界速度まで引き出すための**モデル別最適化カスタム Metal 推論エンジン群**と、それらをゼロオーバーヘッド共通 C API（`engine/common/lom_api.h`）で統合する **100% ネイティブ macOS AppKit チャット＆コーディングエージェントアプリ (`LOM.app`)** です。**両モデルの公称限界 1M（`1,048,576`）動的コンテキスト長**と、**Claude Code / OpenAI Codex / Hermes Agent** との自由な組み合わせに対応します。

---

## 対応モデル

| モデルファミリー | Arch ID | エンジン実装 | 公称最大コンテキスト長 | 主な機能 | M1 Max ピーク速度 |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B**（Hybrid GatedDeltaNet + QSA + 257-Expert MoE + 27層 ViT） | `qwen4` | [`engine/qwen4/`](engine/qwen4/README.md) | **1,048,576 (1M)**（動的 16K→1M KV・Q64 RoPE・262K グループ QSA） | Q4_g64 GEMV/GEMM、ネイティブ 27層 Metal Vision（画像・PDF）、3D M-RoPE、Lossless MTP、XML Tool Calling、Reasoning Effort (`off`/`low`/`high`/`xhigh`)、4スロット状態スナップショット | **126.4–129.6 tok/s** (Pure M=1) / **139.3–148.2 tok/s** (Lossless MTP-1) |
| **Muse-Glimmer-1.5-30B** ＆ **CHiPS-Abliterated**（52層 Dense Hybrid SWA/NoPE + 50層 ViT-G/14） | `muse_glimmer` | [`engine/muse_glimmer/`](engine/muse_glimmer/README.md) | **1,048,576 (1M)**（動的 16K→1M KV・Q64 RoPE・128-split Split-KV） | 超高速 `Q4_g64_span` (17.6 GB) ＆ 劣化ゼロ `Q8_sym_g64` (30.0 GB) GEMV/HMMA、HF safetensors / GGUF 直接変換、ネイティブ 50層 Metal ViT-G/14 Vision（画像・PDF）、GQA-16 Split-KV + 短文高速経路、Lossless PLD 投機デコード、ATEM Tool Calling、Reasoning Strength (`low`/`medium`/`high`/`xhigh`)、4スロット状態スナップショット | **22.30–22.43 tok/s**（`Q4_g64`, `332.6 GB/s`, **天井比 93.4%**） / **12.41–12.53 tok/s**（`Q8_sym_g64`, `339.4–342.6 GB/s`, **天井比 95.3–96.2%**） |

> LOM は `engine/<arch>/` 配下にモデルアーキテクチャごとのハードウェア限界 Metal 最適化実装（および必要に応じ `training/<arch>/` 配下に学習・評価パイプライン）を追加していける設計です。すべてのバックエンドは `LomBackendOps` を通じて `liblom.dylib` と `LOM.app` に統合され、**GPU デコードループ内のディスパッチオーバーヘッドは 0%** です。

---

## ハードウェア限界性能：`qwen4` バックエンド（Apple M1 Max 64GB 実測値）

モデル: `Qwen4-35B-A3B-metal` (`qwen4_core.bin` 20.97 GB + `qwen4_ple_q4.bin` 10.56 GB, 起動時 GPU 確保 ~32.5 GB / 64.42 GB, Context 最大 **1,048,576 (1M)** 動的オンデマンド KV 拡張; オプション `qwen4_vision.bin` 894 MB は初回画像/PDF送信時のみ遅延ロード)  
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

- **対応モデル**: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)（HF BF16 safetensors）および [`Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF`](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF)（GGUF → Metal 直接変換対応：GGUF 固有のインターリーブ RoPE Q/K 自動逆置換・事前中心化 Norm 自動処理）。`manifest.json` により **超高速 `Q4_g64_span`（17.61 GB, 14.917 GB/tok）** と **劣化ゼロ `Q8_sym_g64`（30.03 GB, 27.343 GB/tok）** を自動判別し、50層 ViT-G/14 Vision Encoder（3.85 GB）およびフル **1,048,576 (1M)** 動的コンテキストを共通サポートします。
- **公開済み変換モデル（Hugging Face・変換不要で `LOM.app` から即実行可能）**: [`mitmul/Muse-Glimmer-1.5-30B-Metal-Q8`](https://huggingface.co/mitmul/Muse-Glimmer-1.5-30B-Metal-Q8)（`muse_glimmer_core.bin` 30.03 GB `Q8_sym_g64` + `muse_glimmer_vision.bin` 3.85 GB FP16 50層 ViT-G/14 + トークナイザ + `manifest.json` 同梱）

M1 Max 生 DRAM 読み出し天井: **356.23 GB/s**

### 精度検証 & 総合実測性能（超高速 `Q4_g64_span` vs 劣化ゼロ `Q8_sym_g64`）

| 項目 / 構成 | 超高速 `Q4_g64_span` (17.6 GB, `14.917 GB/tok`) | 劣化ゼロ `Q8_sym_g64` (30.0 GB, `27.343 GB/tok`) |
|---|---|---|
| **52層テキスト BF16 参照一致度** | **CosSim = `0.9983555`**, **KL = `0.000001`**（Top-1 完全一致） | **CosSim = `0.9999908–0.9999926`**, **KL = `0.000000`**（Top-5 完全一致） |
| **状態スナップショット保存・復元** | **`max\|diff\| = 0.00000000`**（ビット完全一致） | **`max\|diff\| = 0.00000000`**（ビット完全一致） |
| **実生成 2-Deep パイプライン (`T=1.0, top_p=0.95, top_k=64`)** | **22.30 tok/s wall** / **22.36 tok/s GPU**（`332.6 GB/s`, **93.4%**, `fb=0`） | **12.45–12.50 tok/s wall** / **12.46–12.51 tok/s GPU**（`340.4–341.8 GB/s`, **95.6–95.9%**, `fb=0`） |
| **Quick Bench（Sync M=1 / 2-Deep GPU ピーク）** | **22.18 tok/s wall** / **22.43 tok/s GPU** (`44.59 ms`) | **12.50–12.53 tok/s wall** / **12.59–12.61 tok/s GPU** (`79.44 ms`) |
| **Prefill 512 tok / 16.38K Needle-in-a-Haystack** | `122.1 tok/s` (512) / **`91.7 tok/s`** (16.38K, `19.31 tok/s` decode, `"749281"` 正確想起) | `121.3–124.6 tok/s` (512) / `85.4 tok/s` (16.35K, `11.76 tok/s` decode, `"749281"` 正確想起) |
| **Lossless PLD 投機デコード（Greedy）** | 6 種類中 5 種類で M=1 と同じ出力（残り 1 種類は、ロジットの差が 0.004 のほぼ同点の位置で分岐） | **1.04–1.06×**（`11.83–12.92 tok/s`）、6 種類すべてで M=1 と同じ出力 |
| **ライブ `LOM.app` GUI Direct Chat（マルチターン）** | **21.61–21.64 tok/s**（UI 遅延 `0.11–0.13%`, `408 tok` KV ヒット） | **12.50 tok/s**（UI 遅延 `0.06–0.08%`, `449–830 tok` KV ヒット） |
| **ライブ `LOM.app` × Hermes Agent（実ツール 2 回）** | **20.14 tok/s**（`300.4 GB/s`, `5,473 tok` KV ヒット） | **11.67–12.18 tok/s**（`319.0–333.1 GB/s`, `5,635–5,720 tok` KV ヒット） |
| **50層 Vision 一致度 (`use_ij_pos_encoding=true`)** | **共通 50層 ViT-G/14**（`1,239 ms` / 216 視覚トークン） | **CosSim vs FP32 = `0.99998`** (336×336) / **`0.99993`** (336×504) |

### DFlash-2 ドラフトモデルによる投機デコード（`muse_glimmer`）

公式ドラフトモデル（[`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)、5 層）をターゲットの重みと同じ場所に置くと、1 ラウンドで 7 トークンをドラフトし、8 行の木を重み 1 周分の計算でまとめて検証し、GPU 上で受理判定します。greedy ではターゲットの argmax に従い、サンプリングでは棄却サンプリングを使うため、出力の分布はターゲットモデルのままです。

M1 Max 64 GB で `bench_spec.py` により測定（6 プロンプト × 200 トークン、全トークン数 ÷ 全時間、M=1 と交互に測定、`T=1` は Q8 が 16 シード、Q4 が 4 シード）。GPU が空いた状態で始め、各行の測定では 2〜44 分間 GPU を使い続けています。測定中は他のプログラムが CPU を使っていたため（load average の平均 13〜22）、M=1 は上の表より最大 9% 遅い値です:

| | M=1 | DFlash-2 | 倍率 |
|---|---:|---:|---:|
| **`Q8_sym_g64`、greedy** | 11.56 tok/s | **38.72 tok/s** | **3.35×** |
| **`Q8_sym_g64`、`T=1.0, top_p=0.95, top_k=64`** | 11.41 tok/s | **34.72 tok/s** | **3.04×** |
| `Q4_g64_span`、greedy | 20.45 tok/s | **39.75 tok/s** | **1.94×** |
| `Q4_g64_span`、`T=1.0, top_p=0.95, top_k=64` | 20.30 tok/s | **38.57 tok/s** | **1.90×** |

伸び方は文章によって変わります。Q8 の greedy では日本語の解説文の 2.3 倍から数学の 4.8 倍まで、`T=1` では 2.2 倍から 4.8 倍まででした。`T=1` のシードごとの値は 2.86〜3.29 倍です（合計の 95% 区間は 2.98〜3.11 倍）。Q4 の伸びが小さいのは、検証の計算がメモリ帯域ではなく GPU の演算性能で頭打ちになるためです。同じ理由で、Q4 は負荷が続くと遅くなります。macOS が GPU のクロックを下げるためで（1296 MHz・45 W から、1296 MHz・972 MHz・それ以下が混ざった約 30 W の状態へ）、1 ラウンドの時間は最初の 10 秒が約 80 ms、約 1 分後には 91〜123 ms です。これまでに測った greedy の最高値は、Q8 で 40.60 tok/s（3.42×、プロンプトごとに 256 トークン）、Q4 で 45.78 tok/s（2.14×）です。

- ドラフトモデルは最初に一度だけ変換し（`convert_dflash.py`、1.94 GB）、続けて `calibrate_head.py` を一度だけ実行します（約 10 分、0.22 GB 追加）。ドラフトの候補を順位づけする階数 1024 の `lm_head` を追加するもので、正確なロジットは上位 128 個だけ計算します。これで Q8 のドラフト計算が 10.6 ms から 7.5 ms になります。実行しない場合や `LOM_DFLASH_HEAD=full` を指定した場合は、`lm_head` 全体を使います。エンジンはターゲットのフォルダと同じ階層の `Muse-Glimmer-1.5-30B-assistant-metal`、または `LOM_DFLASH_DIR` で指定したフォルダを使います（`off` で無効）。CHiPS-Abliterated の重みでも使えます。
- `LOM.app` とローカル API は自動で使います（**Speculative Decode → Auto**）。KV プレフィックスキャッシュもそのまま効きます。
- `T=1` の詩や小説はドラフトが当たりにくく、伸びが小さくなります。こうした文章の 18 回の生成（最大 700 トークン）で、Q8 はすべて M=1 の 1.16 倍以上でした。Q4 では 1 ラウンドに通常の約 2.0 ステップ分の時間がかかるため、そのままでは M=1 より遅くなる文章があります。そこで、M=1 に対して 12 トークン分遅れたら、通常のデコードを 64〜512 ステップ行ってからドラフトを再開します。当たりにくい文章を中心とした Q4 の 24 回では、平均 1.15 倍（最低 0.92 倍）でした。切り替えまでのトークン数は `LOM_DFLASH_FALLBACK` で変えられます（`0` で切り替えなし）。
- 追加メモリは、ドラフトモデルと並べ替えたスケールの写しを合わせて約 3.0 GB（Q8）／約 4.0 GB（Q4）です。ドラフトモデルが見つかると、**Speculative Decode → Off** でも確保されます。解放するには、ドラフトモデルのフォルダを移すか、`LOM_DFLASH_DIR=off` を指定します。
- 計算はすべて GPU で行います。各層の FFN の一部を CPU（1〜13%）や Neural Engine（3〜13%）に分担させる試作では、Q8 の検証パスがかえって遅くなりました（最速値で CPU 併用 88.7 ms、Neural Engine 併用 87.1 ms、GPU だけなら 84〜85 ms）。層ごとに 2 回のデータの受け渡しだけで、1 パスあたり 4〜6 ms かかるためです。CPU は、GPU の実行中に次のラウンドの命令を準備します。
- `T=0` でも、上位 2 トークンがほぼ同点の位置では M=1 と結果が分かれることがあります。同じトークン列でもパスの分け方が違うと、ロジットが最大 0.1 程度ずれるためです。これは通常の M=1 デコードでも起こります (KV キャッシュから続けた場合と、最初から計算した場合)。`bench_spec.py` の greedy 12 本では、11 本が M=1 と同じトークン列でした。

### コンポーネント別 DRAM 帯域達成率（`muse_glimmer` M=1 / Apple M1 Max）

| コンポーネント（全52層 + 独立 LM Head） | `Q4_g64_span` 転送量 / 時間 / 実効帯域 | `Q8_sym_g64` 転送量 / 時間 / 実効帯域 |
|---|---:|---:|
| `52x attn_qkvg  [8704×6656]` (`q4_4lpg_nr4` / `q8_4lpg_nr2`) | 1,694.6 MB / **5.005 ms** / **338.6 GB/s** | 3,106.7 MB / **8.940–9.005 ms** / **345.0–347.5 GB/s** |
| `52x attn_o     [6656×4096]` (`q4_sk2_4lpg_nr2` / `q8_sk2_nr2`) | 797.4 MB / **2.437 ms** / **327.2 GB/s** | 1,462.0 MB / **4.095–4.283 ms** / **341.3–357.0 GB/s** |
| `52x mlp_gu+act [39936×6656]` (`q4_4lpg_swiglu` / `q8_sk2_swiglu`) | 7,775.1 MB / **21.557 ms** / **360.7 GB/s** | 14,254.3 MB / **39.247–40.357 ms** / **353.2–363.2 GB/s** |
| `52x mlp_down   [6656×19968]` (`q4_sk2_4lpg_nr2` / `q8_sk2_nr2`) | 3,887.5 MB / **11.506 ms** / **337.9 GB/s** | 7,127.1 MB / **20.056–20.646 ms** / **345.2–355.4 GB/s** |
| `1x  lm_head    [202048×6656]` (`q4_4lpg_lm_head` / `q8_sk2_lm_head`) | 756.5 MB / **2.070–2.215 ms** / **341.5–365.4 GB/s** | 1,386.9 MB / **3.794–3.854 ms** / **359.8–365.5 GB/s** |
| **全重み GEMV 合計** | **14,911.1 MB / 42.720 ms / 349.0 GB/s (98.0%)** | **27,337.0 MB / 76.197 ms / 358.8 GB/s (100%)** |

---

## フル 1M（`1,048,576`）動的コンテキスト長対応（`qwen4` & `muse_glimmer`）

**Qwen4-35B-A3B**・**Muse-Glimmer-1.5-30B** の両バックエンドで、公称最大コンテキスト長 **`max_position_embeddings = 1,048,576`（1M トークン）** を**起動時 VRAM 増加ゼロ**・**短文速度劣化ゼロ**・**FP64 相当の数値精度**でネイティブサポートしています。

- **レイヤー単位の動的オンデマンド KV 拡張**: 単一の巨大 KV バッファを廃止し、レイヤー別 `MTLBuffer` 配列（Qwen4: `buf_kv_k/v/idx_k_comp[10]`、Muse-Glimmer: `buf_global_k/v[13]`）へ移行。初期確保を `min(max_seq, 16,384)`（Qwen4 約 342 MB / Muse-Glimmer 約 218 MB）に抑え、長文入力や 2-Deep GPU パイプライン生成中に境界を超えたタイミングで `MTLBlitCommandEncoder` + `MTLResidencySet` により `2×` ずつ最大 `1,048,576` までシームレスに拡張します。
- **64-bit 固定小数点（Q64）RoPE 位相計算**: `MTLMathModeFast` 下の `pos = 1,048,575` で発生する FP32 三角関数位相ドリフト（`0.024–0.039 rad`）を `ulong` 剰余乗算による Q64 固定小数点位相縮小（`(ulong)pos * turn_q64`）へ置換し、FP64 参照に対し **`2.81e-7`**（Qwen4）/ **`1.84e-6`**（Muse-Glimmer）の高精度を実現。
- **Qwen4 フル 1M QSA スパースインデクサ & 省メモリ化**: 従来の `4,096` グループ（16K）上限を撤廃し、`>4,096` グループ（最大 `262,144` グループ）向けに 2 パス構成の Metal カーネル（`qsa_indexer_score_long` + 1024-bin ヒストグラム `qsa_indexer_select_long` + 9 段 Bitonic Sort による決定論的 Top-512）を実装。さらに `idx_k_raw` を 1,024 スロットの固定リングバッファ化（1M 時 **5.37 GB → 5.12 MB**、スナップショット `20 KB`）、MTP KV の遅延割り当てとゼロコピー逐次 prefill 化を行っています。
- **Muse-Glimmer 長文 Split-KV**: Global Full-Attention の Split-KV を最大 `128` 分割（`256` スレッドグループで GPU 全コアを稼働）へ拡張しつつ、Local SWA（窓幅 2,048）は `<= 32` 分割を維持して短文性能劣化をゼロに抑えています。

### 1M ロングコンテキスト実測検証（`./build/test_long_context` & ライブ `LOM.app`）

| 検証項目 | 実測結果 |
|---|---|
| **Qwen4 Q64 RoPE + 1024 リング (`pos = 1,048,575`)** | FP64 参照比 `max_q_err = 2.808e-07` (FP32), `max_comp_err = 9.761e-04` (FP16) |
| **Qwen4 フル 1M QSA Top-512 (`262,144` グループ)** | **512/512 完全一致ソート想起**（通常・極端外れ値フォールバック・因果境界検証済み）, **`1.973 ms/layer`** (`score 0.461 + select 1.512 ms`) |
| **Muse-Glimmer Q64 RoPE (`pos = 1,048,575`)** | FP64 参照比 `max_q_err = 1.839e-06` (FP32), `max_k_err = 8.536e-04` (FP16) |
| **Qwen4-35B-A3B 実機 (`max_seq = 1,048,576`)** | 初期 GPU **`32.42 GB`** → `16,380` tok prefill (`400.6 tok/s`) → 生成途中で `16,384 → 32,768` 動的拡張 (`33.13 GB`, `82.97 tok/s`)、**24/24 bit-exact greedy 一致**、Save/Restore `max_logit_diff = 0.000000` (`cos_sim = 1.00000000`) |
| **Muse-Glimmer-1.5-30B (`Q8`) 実機 (`max_seq = 1,048,576`)** | 初期 GPU **`30.52 GB`** → `16,350` tok の Needle-in-a-Haystack (`85.4 tok/s`) → 生成途中で `16,384 → 32,768` 動的拡張 (`30.96 GB`, `11.76 tok/s`)、**16.3K トークン先のパスキー `"749281"` を正確に想起**、Save/Restore `max_logit_diff = 0.000000` |
| **Muse-Glimmer-1.5-30B-CHiPS-Abliterated (`Q4`) 実機 (`max_seq = 1,048,576`)** | 初期 GPU **`18.10 GB`** → `16,376` tok の Needle-in-a-Haystack (`91.7 tok/s`) → 生成途中で `16,384 → 32,768` 動的拡張 (`18.53 GB`, `19.31 tok/s`)、**16.3K トークン先のパスキー `"749281"` を正確に想起**、Save/Restore `max_logit_diff = 0.000000` |
| **ライブ `LOM.app` GUI (`1,048,576` Ctx, `Q4` / `Q8`)** | **`21.61–21.64 tok/s`**（遅延 `0.11–0.13%`, GPU `18.1 GB`, `Q4`） / **`12.50 tok/s`**（遅延 `0.07%`, **`341.7 GB/s` = 95.9%**, GPU `30.5 GB`, `Q8`） |

---

## エージェントハーネス対応（Claude Code / OpenAI Codex / Hermes Agent × 任意ローカルモデル）

`LOM.app` はツールバー上で **モデル** と **エージェントハーネス** を直交に組み合わせ可能で、任意のローカル Metal モデル（`Qwen4-35B-A3B`、`Muse-Glimmer-1.5-30B`、`Muse-Glimmer-1.5-30B-CHiPS-Abliterated` Q4/Q8 等）を任意のワークスペースディレクトリ上でコーディングエージェントとして動かせます。

| ハーネス | 連携 CLI | LOM アプリ内 API サーバー対応プロトコル | 主な設定・機能 |
|---|---|---|---|
| **Direct Chat** | 内蔵（`LomSessionRunner`） | ゼロコピーネイティブ C++ / Metal | 画像・PDF マルチモーダル、Reasoning Effort、4スロット Prefix Cache |
| **Claude Code** | [`claude`](https://github.com/anthropics/claude-code) | Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`) | ワークスペース指定、Permission Mode（`Accept Edits` / `Plan` / `Bypass`）、セッション継続 |
| **OpenAI Codex** | [`codex`](https://github.com/openai/codex) | OpenAI Responses API (`/v1/responses`) + SSE ストリーミング | ワークスペース指定、Sandbox Mode（`Workspace Write` / `Read Only` / `Full Access`）、スレッド継続 |
| **Hermes Agent** | [`hermes`](https://github.com/NousResearch/hermes-agent) | OpenAI Chat Completions (`/v1/chat/completions`, `/v1/models`) | ワークスペース指定、Toolset Preset（`Compact Coding` / `Standard CLI` / `Full Hermes`）、セッション継続 |

- **インプロセス Loopback API サーバー (`LomLocalAPIServer.swift`)**: ハーネス実行時のみ `127.0.0.1` で遅延起動し、既に GPU 常駐済みの `LomSessionRunner` から直接 3 プロトコルを配信（モデルの二重ロード・外部プロキシ不要）。**3 スロット API KV Prefix Cache**（Slot 0: System+Tools / Slot 1: Pre-Delta / Slot 2: Pre-Assistant）と自動コンテキスト圧縮を搭載。
- **公式準拠ネイティブ Tool Calling テンプレート & パーサ (`LomTokenizer.mm`, `LomToolCallParser.swift`)**: Muse-Glimmer ATEM 形式（HF `AutoTokenizer` と **841/841 トークン完全一致**）および Qwen4 公式 `encoding_qwen4.py` XML 形式をネイティブ C++ で生成・解析し、ライブ思考表示＋折りたたみ可能な **ツール実行カード (`ToolActivityCardView`)** をタイムラインへ描画します。
- **実機 E2E 動作検証（`LOM.app` 内）**:
  - **`Muse-Glimmer-1.5-30B-CHiPS-Abliterated (Q4 超高速)` × Hermes Agent**: 実ツール 2 回実行（`terminal` + `read_file`）、**`20.14 tok/s`**（`300.4 GB/s`）、KV キャッシュヒット `5,473 tok`
  - **`Muse-Glimmer-1.5-30B (Q8 Lossless)` × Claude Code**: `Bash` ツール 2 回実行、**`12.22–12.35 tok/s`**（`334–338 GB/s`）、KV キャッシュヒット `1,545–1,965 tok`
  - **`Muse-Glimmer-1.5-30B (Q8 Lossless)` × OpenAI Codex**: `Shell` ツール 2 回実行、**`11.93 tok/s`**（`326.2 GB/s`）、Slot-2 KV キャッシュヒット `6,275 tok`
  - **`Muse-Glimmer-1.5-30B / CHiPS-Abliterated (Q8 Lossless)` × Hermes Agent**: 実ツール 2 回実行（`terminal` / `read_file`）、**`11.67–12.18 tok/s`**（`319.0–333.1 GB/s`）、KV キャッシュヒット `5,635–5,720 tok`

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
  - **動的 1M コンテキスト & 高精度 QSA/RoPE (`qsa_indexer_score_long`, `qsa_indexer_select_long`, `qwen4_rope_sincos`)**: レイヤー別オンデマンド KV 拡張（`16K`→`1M`）、Q64 固定小数点 RoPE（`pos=1,048,575` 誤差 `2.81e-7`）、Bitonic Sort 付き 262,144 グループ決定論的 Top-512 インデクサ、1,024 スロット `idx_k_raw` リングバッファ、遅延動的 MTP KV を搭載。
  - **GPU 可視アトミックキャンセル**: ストップボタン押下・`Esc` で実行中の次トークンを GPU カーネル側で即座に安全中断し、KV / DeltaNet 状態整合性を 100% 維持。
- **`engine/muse_glimmer/`（Muse-Glimmer-1.5-30B & CHiPS-Abliterated）**:
  - **ハードウェア限界 `Q4_g64_span` (17.6 GB) ＆ 劣化ゼロ `Q8_sym_g64` (30.0 GB) GEMV / HMMA**: `manifest.json` からテンソル単位で Q4/Q8 をゼロオーバーヘッド自動切替。`Q4_g64_span` は FP16 非正規化丸めを避けるため生の `span`・`bias` を保持（`1/15` はシフトレス IEEE-754 係数 `kS` に事前統合）し、**全重み GEMV 合計 349.0 GB/s（DRAM 天井の 98.0%）**・**22.30–22.43 tok/s**（`mlp_gu+SwiGLU` **360.7 GB/s**, `lm_head` **365.4 GB/s**）を達成。`Q8_sym_g64` は生の `amax` を保持し、**全重み GEMV 合計 358.8 GB/s**・**12.50–12.53 tok/s** を実現。
  - **Muse-Glimmer-1.5 アーキテクチャ完全再現＆非 GEMV 高速化**: 52 層（3:1 ハイブリッド `sliding_attention` W=2048 Q64 固定小数点 NEOX RoPE `θ=500000` + `full_attention` NoPE）、1024 スレッド（32-SG）融合 `mg_post_norm_res_prenorm`（104 回/tok を `0.607 ms` へ 4.5× 高速化）、32-TG 短文専用 `mg_gqa_decode_short`（`kv_len <= 96` の 52 層を `0.455 ms` へ 2.6× 高速化）、重みなし QK-Norm（`Q *= 3.87`）、要素別 Sigmoid 出力ゲート、融合 SwiGLU、`20 * tanh(x * 0.196116 / 20)` Softcap を厳密実装。
  - **HF safetensors ＆ GGUF 直接変換 (`convert_weights.py`)**: BF16 safetensors に加え GGUF（`BF16`/`F16`/`F32`/`Q8_0`）を直接読み込み、GGUF のインターリーブ RoPE Q/K を HF NEOX へ誤差 `0.00e+00` で逆置換・事前中心化 `(1+w)` Norm を正確に保持しつつ、`--quant q4|q8|q4_q8head` 生成およびトークナイザ／50層 Vision バイナリの自動リンクを実行。
  - **GQA-16 共有 KV Split-KV デコード Attention & 動的 1M Global KV (`mg_gqa_decode_splitkv`)**: 16 個の Q ヘッドに対し K/V をスレッドグループメモリへ 1 回のみ読み込み（KV DRAM 転送 1/16）、Global 層はレイヤー別 `16K`→`1M` GPU Blit 動的拡張＋最大 `128` 分割 Split-KV に対応し、Local 層は 4,096 スロット SWA リングバッファ（`& 4095`）により投機デコードのロールバックにも対応。
  - **2-Deep パイプライン・オン GPU 厳密 Top-K/P（`T=1.0, top_p=0.95, top_k=64`）・Lossless PLD 投機デコード**: 公式サンプリング条件で **22.30 tok/s（Q4, 93.4%）** / **12.50 tok/s（Q8, 95.9%）**（`cpu_fallbacks = 0`）を達成し、ターゲットの argmax に従う n-gram Prompt Lookup Decoding による高速化も備えています。

### 3. 100% ネイティブ C++ マルチモデル・トークナイザ / 推論ランナー / ローカル API (`app/Sources/Core/`)
- **共通ネイティブ C++ トークナイザ (`LomTokenizer.h/.mm`)**: アーキテクチャごとにディスパッチする高速ネイティブトークナイザで、**Qwen4**（`tiktoken.model` + `encoding_qwen4.py` + XML Tool Calling, ~45 ms ロード）と **Muse-Glimmer-1.5**（28 MB `tokenizer.json` を直接パースする高速 JSON リーダー、202,048 語彙 + 439,802 明示 BPE マージ、公式 `chat_template.jinja` + ATEM Tool Calling 完全一致、~168 ms ロード）に対応。CJK・絵文字を絶対に破損しない `LomUTF8Stream` を内蔵します。
- **モデル非依存の専用 P-Core スレッド + ロックフリー SPSC リング (`LomSessionRunner.h/.mm`)**: `lom_api.h` を介し `QOS_CLASS_USER_INTERACTIVE` 専用スレッド＋`.latencyCritical` アクティビティで実行。Qwen4 の `<think>...</think>` と Muse-Glimmer-1.5 の `to=self`/`to=user`/Tool Call 分離の双方を制御トークン漏洩ゼロで処理し、推論コールバック内はアトミック 16K リングバッファへの書き込み（~5 ns）のみでロック・メモリ確保・ObjC 呼び出しゼロです。
- **インプロセス・ハーネス連携ブリッジ (`LomLocalAPIServer.swift`, `LomToolCallParser.swift`, `AgentHarnessRunner.swift`)**: `127.0.0.1` 上に Anthropic Messages / OpenAI Responses / OpenAI Chat Completions を公開して `LomSessionRunner`（3 スロット API KV キャッシュ付き）に直結し、`claude`・`codex`・`hermes` の CLI 実行と出力をネイティブタイムラインへ統合します。
- **自動マルチターン・プレフィックス＆画像埋め込みキャッシュ**: 会話履歴の生のトークン列・画像キー・エンジン内状態（Slot-0 システムプロンプトキャッシュを含む 4 スロットスナップショット）を追跡し、再プリフィルと画像再エンコードを完全スキップ。

### 4. ゼロオーバーヘッド AppKit ネイティブ UI (`app/Sources/UI/`)
- **AppKit + 30Hz コアレッシング描画 (`LOM.app`)**: 30Hz（設定で 15Hz / 60Hz 変更可）でリングバッファを一括ドレインして `NSTextStorage` へ `O(|delta|)` 追記。アイドル時はタイマー完全停止で **CPU 0.0%**。
- **複数モデル × ハーネス連動ツールバー**: `manifest.json`（`model_name` / `quant_scheme` / `arch`）を読み取り、`~/Models/` 配下の変換済み LOM モデル（`Muse-Glimmer-1.5-30B CHiPS-Abliterated (Q4)` / `(Q8)`、`Muse-Glimmer-1.5-30B (Q8 Lossless)`、`Qwen4-35B-A3B` 等）を自動検出して `Direct Chat` / `Claude Code` / `Codex` / `Hermes Agent` と自由に組み合わせ可能。モデル切替時に Reasoning Effort セレクタ（`Off/Low/High/XHigh` ↔ `Low/Med/High/XHigh`）・推奨サンプリング設定・4K〜1M 動的コンテキスト選択・ワークスペース選択を自動適応します。
- **リッチなマルチモーダル＆エージェント UX・日本語 IME 完全対応・リアルタイムテレメトリ**: ドラッグ＆ドロップ／貼付、折りたたみ可能な Thinking ブロック＆ツール実行カード、変換中 `Return` の `hasMarkedText()` ガード、シンタックスハイライト付きコードカード、リアルタイム帯域・速度表示、ワンクリック 100 トークンベンチマークを搭載。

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
│   └── muse_glimmer/                   # Muse-Glimmer-1.5-30B & CHiPS-Abliterated Q4/Q8 ハードウェア限界 Metal バックエンド
│       ├── Makefile                    # libmuse_glimmer_metal.dylib 単体ビルド用
│       ├── README.md                   # Muse-Glimmer エンジン詳細ドキュメント・実測結果
│       ├── muse_glimmer_api.h          # Muse-Glimmer 直接 C API + lom_muse_glimmer_backend()
│       ├── muse_glimmer_engine.mm      # Metal パイプライン / Q4・Q8 自動切替 / MTLResidencySet / PLD / LOM アダプタ
│       ├── muse_glimmer_vision.h/.mm   # ネイティブ 50層 Metal ViT-G/14 + Adapter + Projection
│       ├── muse_glimmer_kernels.metal  # Q4_g64_span & Q8_sym_g64 GEMV/HMMA・GQA-16 Split-KV・Sampler・ViT カーネル
│       ├── convert_weights.py          # HF safetensors / GGUF → ゼロコピー Q4 (17.6 GB) / Q8 (30.0 GB) 変換
│       ├── convert_vision.py           # BF16 safetensors → ゼロコピー 3.85 GB FP16 muse_glimmer_vision.bin 変換
│       ├── verify_and_bench.py         # 全52層 BF16 (HF/GGUF)・50層 Vision 一致検証・帯域内訳・PLD 計測
│       ├── bench_q4.mm                 # DRAM ストリーミング Q4_g64_span GEMV / HMMA カーネルマイクロベンチ
│       └── bench_q8.mm                 # Q8_sym_g64 GEMV / HMMA カーネルマイクロベンチマーク
├── app/                                # LOM.app — 100% ネイティブ macOS AppKit チャット＆エージェントアプリ
│   ├── Resources/                      # Info.plist, LOM AppIcon.icns 生成スクリプト
│   ├── Sources/
│   │   ├── Core/                       # LomBridge.h, LomTokenizer (C++), LomSessionRunner (P-core + SPSC),
│   │   │                               # LomLocalAPIServer (Anthropic/Responses/Chat), LomToolCallParser, AgentHarnessRunner
│   │   ├── Models/                     # AttachmentProcessor (PDFKit/CG), モデル検出, ハーネス/アプリ設定, セッション保存
│   │   ├── Rendering/                  # Markdown + シンタックスハイライト
│   │   └── UI/                         # 純 AppKit ネイティブ UI (SplitView, モデル×ハーネス Toolbar, DropView, Tool Cards)
│   └── Tests/
│       ├── test_lom_registry.mm        # マルチモデルレジストリ・1M メタデータ・自動検出・Vision グリッド単体テスト
│       ├── test_tokenizer_parity.mm    # 公式トークナイザ / チャットテンプレート完全一致テスト
│       ├── test_tool_templates.mm      # Muse-Glimmer ATEM (841/841) & Qwen4 XML ツールテンプレート完全一致テスト
│       ├── test_engine_accuracy.mm     # ビット一致・マルチターン・キャンセル・GPUサンプル精度テスト
│       ├── test_long_context.mm        # 1M GPU カーネル（Q64 RoPE + 262K QSA Top-512）＆実機動的 KV 拡張テスト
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
- Apple Silicon Mac（対象モデルに応じたユニファイドメモリ容量：`Q4_g64` 30B は **24–32GB+** で動作（1M 動的 KV 起動時 ~18.1 GB）、`Q8` 30B / `Qwen4-35B` は **48–64GB** 推奨）
- macOS 15 以降、Xcode Command Line Tools
- `~/Models/` 配下の変換済み LOM モデルディレクトリ（例: `~/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4/`, `~/Models/Muse-Glimmer-1.5-30B-Metal-Q8/`, `~/Models/Qwen4-35B-A3B-metal/`）および対応トークナイザ（`~/Models/` 配下の全対応モデルは自動検出され、ツールバーから切り替え可能です）
- オプションのエージェントハーネス CLI（該当ハーネス利用時のみ）: `claude`（Claude Code）、`codex`（OpenAI Codex）、`hermes`（Nous Research Hermes Agent）

```bash
# 方法 A（推奨）: Hugging Face から変換済み Muse-Glimmer-1.5-30B Metal 重みを直接ダウンロード
hf download mitmul/Muse-Glimmer-1.5-30B-Metal-Q8 \
  --local-dir ~/Models/Muse-Glimmer-1.5-30B-Metal-Q8

# 方法 B: 元の HF BF16 safetensors または GGUF からローカル変換
# Qwen4-35B-A3B ネイティブ Metal Vision 重み (894 MB) 変換
python3 engine/qwen4/convert_vision.py \
  --src-dir /path/to/Qwen--Qwen4-35B-A3B \
  --out-path /path/to/Qwen4-35B-A3B-metal/qwen4_vision.bin

# Muse-Glimmer-1.5-30B BF16 safetensors → 劣化ゼロ Q8 (30.0 GB; --quant q4 で 17.6 GB) + 50層 Vision (3.85 GB) 変換
python3 engine/muse_glimmer/convert_weights.py \
  --src-dir /path/to/meta-models--Muse-Glimmer-1.5-30B \
  --out-dir ~/Models/Muse-Glimmer-1.5-30B-metal
python3 engine/muse_glimmer/convert_vision.py \
  --src-dir /path/to/meta-models--Muse-Glimmer-1.5-30B \
  --out-path ~/Models/Muse-Glimmer-1.5-30B-metal/muse_glimmer_vision.bin

# Muse-Glimmer-1.5-30B-CHiPS-Abliterated GGUF → 超高速 17.6 GB Q4（--quant q8 で劣化ゼロ 30.0 GB Q8）変換
hf download Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF \
  Muse-Glimmer-1.5-30B-CHiPS-Abliterated-BF16.gguf \
  --local-dir ~/Models/Kujirachan--Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF
python3 engine/muse_glimmer/convert_weights.py \
  --src-dir ~/Models/Kujirachan--Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF \
  --out-dir ~/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4 \
  --quant q4 --model-name Muse-Glimmer-1.5-30B-CHiPS-Abliterated \
  --tokenizer-dir /path/to/meta-models--Muse-Glimmer-1.5-30B \
  --vision-bin ~/Models/Muse-Glimmer-1.5-30B-metal/muse_glimmer_vision.bin

# 任意: 投機デコード用ドラフトモデル（Q8 で約 3 倍）
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir ~/Models/meta-models--Muse-Glimmer-1.5-30B-assistant
python3 engine/muse_glimmer/convert_dflash.py \
  --src ~/Models/meta-models--Muse-Glimmer-1.5-30B-assistant \
  --dst ~/Models/Muse-Glimmer-1.5-30B-assistant-metal
# 任意: ドラフトの高速化（約 10 分）。mlx、transformers、ビルド済みのエンジンと、元のターゲットのチェックポイントが必要
# （トークナイザと、lm_head.weight を含む safetensors。変換済みモデルのフォルダは不可）
python3 engine/muse_glimmer/calibrate_head.py \
  --metal-dir ~/Models/Muse-Glimmer-1.5-30B-metal \
  --drafter ~/Models/Muse-Glimmer-1.5-30B-assistant-metal \
  --tok-dir /path/to/meta-models--Muse-Glimmer-1.5-30B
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

# 1. マルチモデルレジストリ・1M メタデータ・アーキテクチャ自動検出・Vision グリッド検証（重み不要）
./build/test_lom_registry

# 2. トークナイザ・チャットテンプレート & Tool Calling テンプレート完全一致検証（Qwen4・Muse-Glimmer-1.5）
./build/test_tokenizer_parity
./build/test_tool_templates

# 3. 1M (1,048,576) GPU カーネル検証（Q64 RoPE + 262,144 グループ QSA Top-512）＆実機動的 KV 拡張検証
./build/test_long_context
./build/test_long_context --muse ~/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4
./build/test_long_context --muse ~/Models/Muse-Glimmer-1.5-30B-Metal-Q8
./build/test_long_context --qwen4 ~/Models/Qwen4-35B-A3B-metal

# 4. エンジン数値精度・マルチターン・キャンセル・GPUサンプリング検証
./build/test_engine_accuracy
python3 engine/muse_glimmer/verify_and_bench.py
python3 engine/muse_glimmer/verify_and_bench.py \
  --metal-dir ~/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4 \
  --ref-src ~/Models/Kujirachan--Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF

# 5. Sync vs GPUパイプライン vs LomSessionRunner ヘッドトゥヘッド計測
./build/bench_zero_overhead

# 6. ライブ GUI 自動テスト（モデル × Direct Chat / Claude Code / Codex / Hermes Agent・画像/PDF 添付対応）
./build/LOM.app/Contents/MacOS/LOM --self-test-ui --harness direct --effort off
./build/LOM.app/Contents/MacOS/LOM --self-test-ui --harness direct --model ~/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4 --effort low --screenshot /tmp/ui_mg_q4.png
./build/LOM.app/Contents/MacOS/LOM --self-test-ui --model ~/Models/Muse-Glimmer-1.5-30B-Metal-Q8 --harness claude --workspace . --self-test-prompt "List files in this directory"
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

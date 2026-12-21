# LOM — `muse_glimmer` Engine Backend (`Muse-Glimmer-1.5-30B` & `CHiPS-Abliterated`)

**LOM (LLMs Optimized for Metal)** における `Muse-Glimmer-1.5-30B` および `Muse-Glimmer-1.5-30B-CHiPS-Abliterated`（29.8B Dense 52層 Hybrid SWA/NoPE LLM + 50層 ViT-G/14 Vision Encoder）向けのハードウェア限界 Metal 推論バックエンド（`engine/muse_glimmer/`）です。

**超高速 `Q4_g64_span`（17.61 GB, `22.30–22.43 tok/s`, 生 DRAM 天井の 93.4% / GEMV 単体 98.0%）** と **公称ベンチマーク劣化ゼロ `Q8_sym_g64`（30.03 GB, `12.45–12.53 tok/s`, 生 DRAM 天井の 95.3–96.2%）** の両方を `manifest.json` によりゼロオーバーヘッド自動切替でサポートし、Hugging Face BF16 safetensors および GGUF（`BF16`/`F16`/`F32`/`Q8_0`）からの直接変換に対応します。

- **公開済みモデル重み（Hugging Face）**: [`mitmul/Muse-Glimmer-1.5-30B-Metal-Q8`](https://huggingface.co/mitmul/Muse-Glimmer-1.5-30B-Metal-Q8)（`muse_glimmer_core.bin` 30.03 GB + `muse_glimmer_vision.bin` 3.85 GB + トークナイザ + `manifest.json` 同梱）

> 重みファイル（`*.bin`, `*.safetensors`, `*.gguf`）はリポジトリに含めず、リポジトリ外（`/Users/shunta/Models/` 配下）に配置します。元チェックポイント（`/Users/shunta/Models/meta-models--Muse-Glimmer-1.5-30B`, `/Users/shunta/Models/Kujirachan--Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF`）は読み取り専用で一切変更しません。

## 構成

- [muse_glimmer_kernels.metal](muse_glimmer_kernels.metal):
  - **超高速 `Q4_g64_span`（Affine group-64, 生 FP16 `span`/`bias` + シフトレス IEEE-754 `kS` 展開）**: 4-lane/group NR=4 GEMV（`mg_gemv_q4_4lpg_nr4`）、Split-K=2 GEMV（`mg_gemv_q4_sk2_4lpg_nr2`）、融合 SwiGLU（`mg_gemv_q4_4lpg_nr4_swiglu`, 360.7 GB/s）、融合 Softcap LM Head（`mg_gemv_q4_4lpg_nr4_lm_head`, 365.4 GB/s）、転置 HMMA GEMM（`mg_gemm_q4_hmma_8x64x64` / `32x64x64` / `64x64x64`）
  - **劣化ゼロ `Q8_sym_g64`（対称 group-64, 生 FP16 `amax`）**: 4-lane/group GEMV（`mg_gemv_q8_4lpg_nr2`）、Split-K=2 GEMV / 融合 SwiGLU / 融合 Softcap LM Head（`mg_gemv_q8_sk2_*`）、転置 HMMA GEMM（`8×64×64` / `32×64×64` / `64×64×64`, 最大 5.66 TFLOPS）
  - **1024 スレッド（32-SG）融合 `mg_post_norm_res_prenorm`**: Post-Norm (`eps=1e-8`) + Residual + Next Pre-Norm (`eps=1e-5`)（104 回/tok を `0.607 ms` へ 4.5× 高速化）
  - **GQA-16 適応デコード Attention**: 短文（`kv_len <= 96`）向け 32-TG 1-TG/head 高速カーネル（`mg_gqa_decode_short`, 52 層 `0.455 ms` へ 2.6× 高速化）＋長文向け共有 KV Split-KV（Global 層はレイヤー別動的 `16K`→`1M` KV 拡張＋最大 128 分割、Local SWA 層は Q64 固定小数点 RoPE＋4096 スロットリングバッファ＋Sigmoid 出力ゲート融合）
  - オン GPU 厳密 Argmax / Top-K / Top-P サンプラー（公式 `T=1.0, top_p=0.95, top_k=64` で `cpu_fallbacks = 0`）
  - 50層 ViT-G/14 Vision Encoder カーネル群（FP32 残差 LayerNorm、2D Axial RoPE、32×32 ウィンドウ/フル可変長 SDPA、`pixel_shuffle`、`perception_emb_norm`）
- [muse_glimmer_engine.mm](muse_glimmer_engine.mm) / [muse_glimmer_api.h](muse_glimmer_api.h): Objective-C++ 推論ランタイム、テンソル単位 Q4/Q8 自動ディスパッチ、`MTLResidencySet` GPU 常駐ピン留め（Q4: 18.1 GB / Q8: 30.5 GB）、レイヤー別動的オンデマンド `16K`→`1M`（`1,048,576`）GPU Blit KV 拡張、2-Deep ゼロバブルパイプライン、4 スロット KV スナップショット、Lossless PLD 投機デコード、および LOM 共通バックエンドアダプタ（`lom_muse_glimmer_backend()`）
- [muse_glimmer_vision.mm](muse_glimmer_vision.mm) / [muse_glimmer_vision.h](muse_glimmer_vision.h): ネイティブ 50 層 Metal ViT-G/14 + 2 層 GELU Adapter + Projection（`use_ij_pos_encoding=true`・Lanczos-3 リサイズ・単一コマンドバッファ実行）
- [convert_weights.py](convert_weights.py) / [convert_vision.py](convert_vision.py): HF BF16 safetensors および GGUF（`BF16`/`F16`/`F32`/`Q8_0`）→ ゼロコピー 16KB アライン `muse_glimmer_core.bin`（`--quant q4` 17.61 GB / `--quant q8` 30.03 GB）+ `manifest.json` 変換スクリプト（GGUF インターリーブ RoPE Q/K 逆置換・事前中心化 Norm 自動処理・トークナイザ／Vision 自動リンク対応）
- [verify_and_bench.py](verify_and_bench.py): 全52層 BF16（HF/GGUF）参照一致度・50層 Vision 一致度・状態スナップショット・帯域内訳・Quick Bench・Lossless PLD 一括検証スクリプト
- [bench_q4.mm](bench_q4.mm) / [bench_q8.mm](bench_q8.mm): `Q4_g64_span`（DRAM ストリーミングマルチスライス計測）および `Q8_sym_g64` GEMV / HMMA カーネル単体マイクロベンチマーク

## ビルドと実行

```bash
# 1A. Hugging Face から変換済みモデルをダウンロード（推奨・変換不要）
hf download mitmul/Muse-Glimmer-1.5-30B-Metal-Q8 \
  --local-dir ~/Models/Muse-Glimmer-1.5-30B-Metal-Q8

# 1B. または元の BF16 チェックポイントからローカル変換（元モデルは無改変）
python3 engine/muse_glimmer/convert_weights.py \
  --src-dir /Users/shunta/Models/meta-models--Muse-Glimmer-1.5-30B \
  --out-dir /Users/shunta/Models/Muse-Glimmer-1.5-30B-metal

python3 engine/muse_glimmer/convert_vision.py \
  --src-dir /Users/shunta/Models/meta-models--Muse-Glimmer-1.5-30B \
  --out-path /Users/shunta/Models/Muse-Glimmer-1.5-30B-metal/muse_glimmer_vision.bin

# 1C. GGUF（CHiPS-Abliterated 等）から超高速 Q4（17.6 GB）または劣化ゼロ Q8（30.0 GB）へ直接変換
python3 engine/muse_glimmer/convert_weights.py \
  --src-dir /Users/shunta/Models/Kujirachan--Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF \
  --out-dir /Users/shunta/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4 \
  --quant q4 --model-name Muse-Glimmer-1.5-30B-CHiPS-Abliterated \
  --tokenizer-dir /Users/shunta/Models/meta-models--Muse-Glimmer-1.5-30B \
  --vision-bin /Users/shunta/Models/Muse-Glimmer-1.5-30B-metal/muse_glimmer_vision.bin

# 2. ビルド（バックエンド単体または統合エンジン + LOM.app）
make -C engine/muse_glimmer
# またはリポジトリルートから:
make all

# 3. 数値一致検証・ベンチマーク実行
python3 engine/muse_glimmer/verify_and_bench.py
python3 engine/muse_glimmer/verify_and_bench.py \
  --metal-dir /Users/shunta/Models/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4 \
  --ref-src /Users/shunta/Models/Kujirachan--Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF
```

## 実測結果（Apple M1 Max / 64GB Unified Memory）

### 数値精度（BF16 参照検証）

| 検証項目 | 超高速 `Q4_g64_span` (17.6 GB) | 劣化ゼロ `Q8_sym_g64` (30.0 GB) |
|---|---|---|
| 52層テキスト BF16 参照 vs Metal（CHiPS-Abliterated GGUF） | **CosSim = `0.9983555`** / **KL = `0.000001`** / Top-1 一致 | **CosSim = `0.9999908`** / **KL = `0.000000`** / Top-5 一致 |
| 52層テキスト BF16 参照 vs Metal（Base Safetensors） | — | **CosSim = `0.9999926`** / **KL = `0.000000`** / Top-5 一致 |
| Prefill vs M=1 Decode 一貫性 | **CosSim = `0.9999998`** / Top-1 完全一致 | **CosSim = `0.9999999–1.0000001`** / Top-1 完全一致 |
| KV 状態スナップショット保存・復元 | `max\|diff\| = 0.00000000`（ビット完全一致） | `max\|diff\| = 0.00000000`（ビット完全一致） |
| 50層 Metal ViT-G/14 vs FP32 参照（336×336 / 336×504） | 共通 50層 ViT-G/14（`1,239 ms` / 216 視覚トークン） | **CosSim = `0.9999818` / `0.9999282`** |
| 1M (`1,048,576`) 16.38K パスキー想起 & 動的 `16K→32K` KV 拡張 | 初期 `18.10 GB` → `18.53 GB`、`91.7 tok/s` prefill、`19.31 tok/s` decode、`"749281"` 正確想起（Save/Restore 差 `0.000000`） | 初期 `30.52 GB` → `30.96 GB`、`85.4 tok/s` prefill、`11.76 tok/s` decode、`"749281"` 正確想起（Save/Restore 差 `0.000000`） |
| Lossless PLD 投機デコード（Greedy） | M=1 と **100% ビット完全一致 (`BIT-EXACT=True`)** | M=1 と **100% ビット完全一致 (`BIT-EXACT=True`)** |

### 推論速度（生 DRAM 天井 `356.23 GB/s`）

| 項目 | 超高速 `Q4_g64_span` (`14.917 GB/tok`) | 劣化ゼロ `Q8_sym_g64` (`27.343 GB/tok`) |
|---|---|---|
| 実生成 2-Deep パイプライン (`T=1.0, top_p=0.95, top_k=64`) | **22.30 tok/s wall** / **22.36 tok/s GPU**（`332.6 GB/s`, **93.4% 天井**, `cpu_fb=0`） | **12.45–12.50 tok/s wall** / **12.46–12.51 tok/s GPU**（`340.4–341.8 GB/s`, **95.6–95.9% 天井**, `cpu_fb=0`） |
| Quick Bench（Sync M=1 / GPU ピーク） | **22.18 tok/s wall** / **22.43 tok/s GPU** (`44.59 ms`) | **12.50–12.53 tok/s wall** / **12.59–12.61 tok/s GPU** (`79.44 ms`) |
| 全重み GEMV 合計（52層 + `lm_head`） | **42.720 ms / 349.0 GB/s（98.0% 天井）**（`mlp_gu+SwiGLU` 360.7 GB/s, `lm_head` 365.4 GB/s） | **76.197 ms / 358.8 GB/s（100% 天井）**（`mlp_gu+SwiGLU` 363.2 GB/s, `lm_head` 365.5 GB/s） |
| Prefill（512 tok） | **122.1 tok/s** (`4,192 ms`) | **121.3–124.6 tok/s** (`4,108–4,222 ms`) |
| Lossless PLD（コード編集タスク） | **100% BIT-EXACT** | **11.83–12.92 tok/s** (`1.04–1.06×` vs M=1) |
| ライブ `LOM.app` Direct Chat / Hermes Agent | **21.61–21.64 tok/s** (UI 遅延 `0.11–0.13%`) / **20.14 tok/s** (2 ツール, `5,473 tok` KV ヒット) | **12.50 tok/s** (UI 遅延 `0.06–0.08%`) / **11.67–12.18 tok/s** (2 ツール, `5,635–5,720 tok` KV ヒット) |

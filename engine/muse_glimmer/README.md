# LOM — `muse_glimmer` Engine Backend (`Muse-Glimmer-1.5-30B`)

**LOM (LLMs Optimized for Metal)** における `Muse-Glimmer-1.5-30B`（29.8B Dense 52層 Hybrid SWA/NoPE LLM + 50層 ViT-G/14 Vision Encoder）向けのハードウェア限界 Metal 推論バックエンド（`engine/muse_glimmer/`）です。

公称ベンチマークスコアを一切落とさない精度設計（`amax` スケール対称 `Q8_sym_g64` + 完全 FP16 埋め込み/KV キャッシュ + FP32 残差/Norm + 公式チャットテンプレート・サンプリング設定）と、Apple M1 Max の生 DRAM 帯域上限（356.23 GB/s）の **95.3–96.2%** を引き出す専用 Metal カーネル群を収録しています。

- **公開済みモデル重み（Hugging Face）**: [`mitmul/Muse-Glimmer-1.5-30B-Metal-Q8`](https://huggingface.co/mitmul/Muse-Glimmer-1.5-30B-Metal-Q8)（`muse_glimmer_core.bin` 30.03 GB + `muse_glimmer_vision.bin` 3.85 GB + トークナイザ + `manifest.json` 同梱）

> 重みファイル（`*.bin`, `*.safetensors`）はリポジトリに含めず、リポジトリ外（`/Users/shunta/Models/Muse-Glimmer-1.5-30B-Metal-Q8/` 等）に配置します。元 BF16 チェックポイント（`/Users/shunta/Models/meta-models--Muse-Glimmer-1.5-30B`）は読み取り専用で一切変更しません。

## 構成

- [muse_glimmer_kernels.metal](muse_glimmer_kernels.metal):
  - `Q8_sym_g64` 4-lane/group GEMV（`mg_gemv_q8_4lpg_nr2`）、Split-K=2 GEMV / 融合 SwiGLU / 融合 Softcap LM Head（`mg_gemv_q8_sk2_*`）
  - 転置 `simdgroup_half8x8 -> simdgroup_float8x8` HMMA GEMM（`8×64×64` / `32×64×64` / `64×64×64`, 最大 5.66 TFLOPS）
  - `float4` ベクトル融合 Post-Norm (`eps=1e-8`) + Residual + Next Pre-Norm (`eps=1e-5`)
  - GQA-16 共有 KV Split-KV デコード Attention（Global 層はレイヤー別動的 `16K`→`1M` KV 拡張＋最大 128 分割 Split-KV、Local SWA 層は Q64 固定小数点 RoPE＋4096 スロットリングバッファ＋Sigmoid 出力ゲート融合）
  - オン GPU 厳密 Argmax / Top-K / Top-P サンプラー（公式 `T=1.0, top_p=0.95, top_k=64` で `cpu_fallbacks = 0`）
  - 50層 ViT-G/14 Vision Encoder カーネル群（FP32 残差 LayerNorm、2D Axial RoPE、32×32 ウィンドウ/フル可変長 SDPA、`pixel_shuffle`、`perception_emb_norm`）
- [muse_glimmer_engine.mm](muse_glimmer_engine.mm) / [muse_glimmer_api.h](muse_glimmer_api.h): Objective-C++ 推論ランタイム、`MTLResidencySet` 30.5 GB GPU 常駐ピン留め、レイヤー別動的オンデマンド `16K`→`1M`（`1,048,576`）GPU Blit KV 拡張、2-Deep ゼロバブルパイプライン、4 スロット KV スナップショット、Lossless PLD 投機デコード、および LOM 共通バックエンドアダプタ（`lom_muse_glimmer_backend()`）
- [muse_glimmer_vision.mm](muse_glimmer_vision.mm) / [muse_glimmer_vision.h](muse_glimmer_vision.h): ネイティブ 50 層 Metal ViT-G/14 + 2 層 GELU Adapter + Projection（`use_ij_pos_encoding=true`・Lanczos-3 リサイズ・単一コマンドバッファ実行）
- [convert_weights.py](convert_weights.py) / [convert_vision.py](convert_vision.py): BF16 safetensors → ゼロコピー 16KB アライン `muse_glimmer_core.bin` (30.03 GB) + `manifest.json` および `muse_glimmer_vision.bin` (3.85 GB FP16) 変換スクリプト
- [verify_and_bench.py](verify_and_bench.py): 全52層 BF16 参照一致度・50層 Vision 一致度・状態スナップショット・帯域内訳・Quick Bench・Lossless PLD 一括検証スクリプト
- [bench_q8.mm](bench_q8.mm): `Q8_sym_g64` GEMV / HMMA カーネル単体マイクロベンチマーク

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

# 2. ビルド（バックエンド単体または統合エンジン + LOM.app）
make -C engine/muse_glimmer
# またはリポジトリルートから:
make all

# 3. 数値一致検証・ベンチマーク実行
python3 engine/muse_glimmer/verify_and_bench.py
```

## 実測結果（Apple M1 Max / 64GB Unified Memory）

### 数値精度（公称ベンチマーク劣化ゼロ検証）

| 検証項目 | 実測値 |
|---|---|
| 52層テキスト BF16 参照 vs Metal `Q8_sym_g64` | **CosSim = `0.9999926`** / **KL = `0.000000`** / Top-5 順位完全一致 |
| Prefill vs M=1 Decode 一貫性 | **CosSim = `1.0000001`** / Top-1 完全一致 |
| KV 状態スナップショット保存・復元 | `max\|diff\| = 0.00000000`（ビット完全一致） |
| 50層 Metal ViT-G/14 vs FP32 参照（336×336 / 336×504） | **CosSim = `0.9999818` / `0.9999282`**（`1,239 ms` / 216 視覚トークン） |
| 1M (`1,048,576`) Q64 RoPE & 16.35K パスキー想起 | `pos=1,048,575` 誤差 **`1.84e-6`** / 動的 `16K→32K` 拡張越しに `"749281"` 正確想起（Save/Restore 差 `0.000000`） |
| Lossless PLD 投機デコード（Greedy） | M=1 と **100% ビット完全一致 (`BIT-EXACT=True`)** |

### 推論速度（実効転送 `27.343 GB/tok` / 生 DRAM 天井 `356.23 GB/s`）

| 項目 | 実測値 | 実効帯域 / 備考 |
|---|---:|---|
| 実生成 2-Deep パイプライン (`T=1.0, top_p=0.95, top_k=64`) | **12.50 tok/s wall** / **12.51 tok/s GPU** | **341.8 GB/s（95.9% 天井）**, `cpu_fb=0`, 遅延 `0.08%` |
| Quick Bench（Sync M=1） | **12.53 tok/s wall** / **12.61 tok/s GPU** | **342.6 GB/s（96.2% 天井）** |
| Quick Bench（2-Deep Pipelined） | **12.41 tok/s wall** / **12.45 tok/s GPU** | **339.4 GB/s（95.3% 天井）** |
| 全重み GEMV 合計（52層 + `lm_head`） | **76.197 ms** | **358.8 GB/s**（`mlp_gu+SwiGLU` 363.2 GB/s, `lm_head` 365.5 GB/s） |
| Prefill（512 tok） | **124.6 tok/s** (`4,108 ms`) | `hmma_64x64x64`（最大 5.66 TFLOPS） |
| Lossless PLD（コード編集タスク） | **11.83 tok/s** (`1.06×` vs M=1) | `hmma_8x64x64` バッチ検証 |

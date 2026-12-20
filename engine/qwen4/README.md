# LOM — `qwen4` Engine Backend (`Qwen4-35B-A3B`)

**LOM (LLMs Optimized for Metal)** における `Qwen4-35B-A3B` 向けの最適化 Metal バックエンド（`engine/qwen4/`）です。Apple M1 Max (32-core GPU / 64GB Unified Memory) 向けにハードウェア限界級の速度で推論するカスタム Metal カーネル、ネイティブ 27 層 Metal Vision Encoder、MLX QAT による重み編集、および `pfgen-bench` 評価パイプラインを収録しています。

> 重みファイル(`*.bin`、`*.safetensors`)はリポジトリに含めず、リポジトリ外(`/Users/shunta/Models/`など)に配置します。

## 構成

- [qwen4_kernels.metal](qwen4_kernels.metal): `Q4_g64` GEMV/GEMM、4-stream Hyper-Connections(HC)、BF16状態Gated DeltaNet、フル 1M（`1,048,576`）対応 QSA Sparse Full Attention（Q64 固定小数点 RoPE・1,024 スロット `idx_k_raw` リングバッファ・262,144 グループ決定論的 Top-512 インデクサ）、257-expert MoE(Zero-barrier Top-8+Shared Expert)、MTP用カスタムMetalシェーダ
- [qwen4_engine.mm](qwen4_engine.mm) / [qwen4_api.h](qwen4_api.h): Objective-C++推論ランタイム（レイヤー別動的オンデマンド `16K`→`1M` GPU Blit KV 拡張・遅延動的 MTP KV・`MTLResidencySet` 常駐）、直接 C API、および LOM 共通バックエンドアダプタ（`lom_qwen4_backend()`）
- [qwen4_vision.mm](qwen4_vision.mm) / [qwen4_vision.h](qwen4_vision.h): ネイティブ 27 層 Metal ViT + 2×2 Spatial Merger
- [convert_weights.py](convert_weights.py) / [convert_vision.py](convert_vision.py) / [repack_v4.py](repack_v4.py) / [repack_ple_q4.py](repack_ple_q4.py): BF16 safetensors から `qwen4_core.bin` (20.97GB)・`qwen4_ple_q4.bin` (10.56GB)・`qwen4_vision.bin` (894MB) への変換・事前インターリーブ・Q4パッキング
- [tune_weights_pfgen.py](tune_weights_pfgen.py): MLX上でのLayer39 Shared Expert+`final_hc`+`lm_head` QAT重み編集(厳密`Q4_g64` STE+Stage-2 Q4ポリッシュ+KL正則化+APFS CoWパッチ)
- [verify_and_bench.py](verify_and_bench.py) / [diag_consistency.py](diag_consistency.py) / [ref_verify.py](ref_verify.py): BF16/FP32参照モデルとの数値一致検証およびスループット計測
- [run_pfgen_metal.py](run_pfgen_metal.py): 無改変の`pfgen-bench`(`pfgen.py`/`pfgen_eval.py`)とカスタムMetalエンジンを接続する評価ランナー
- [`../common/bench_bw.mm`](../common/bench_bw.mm) / [`../common/tune_kernels.mm`](../common/tune_kernels.mm): M1 Maxの生DRAM帯域上限計測とカーネル単体マイクロベンチマーク

## ビルド

```bash
# Qwen4 バックエンド単体 (libqwen4_metal.dylib)
cd engine/qwen4
make

# またはリポジトリルートから統合エンジン (engine/liblom.dylib) を含めてビルド
make engine
```

## 実行手順

### 1.重み変換

```bash
python convert_weights.py
python repack_v4.py /Users/shunta/Models/Qwen4-35B-A3B-metal
python repack_ple_q4.py /Users/shunta/Models/Qwen4-35B-A3B-metal
```

### 2.数値検証・速度ベンチマーク

```bash
python verify_and_bench.py
```

### 3.MLX QATによる重み編集

```bash
python tune_weights_pfgen.py --phase extract
python tune_weights_pfgen.py --phase train \
  --epochs 10 --polish-epochs 6 --alpha 1.5 --lora-rank 48 \
  --lr 1.0e-3 --noise-std 0.05 --gen-fh-weight 4.0 --gen-ce-weight 2.0 --reg-weight 0.2
```

### 4.公式`pfgen-bench`評価

```bash
python run_pfgen_metal.py \
  --model-dir /Users/shunta/Models/Qwen4-35B-A3B-metal-tuned \
  --mode completion --model-name qwen4-35b-a3b-metal/tuned-v3-comp \
  --num-trials 10 --temperature 1.0 --top-p 0.98 --top-k 0
```

## 実測結果(Apple M1 Max 64GB)

### 推論速度(生DRAM上限356.23GB/s)

| 項目 | 実測値 | 備考 |
|---|---:|---|
| 単一トークンDecode(100iters,編集後重み) | **100.85tok/s** wall(9.916ms)<br>**105.68tok/s** GPU(9.462ms) | 実効帯域204.8GB/s wall / 214.6GB/s GPU<br>物理下限7.05ms(DRAM+540barrier)の74.5% |
| `lm_head` `[248320×2048]` | 0.905ms/tok(**316.3-320GB/s**) | 生DRAM上限の89-90% |
| 30x Linear `in_qkvz+in_ab` | 1.466ms/tok(**295.1-298GB/s**) | 生DRAM上限の83-84% |
| 30x Linear `conv+DN256+norm` | 0.535ms/tok(**246.4GB/s**) | BF16 DeltaNet状態 |
| 40x MoE全体 | 2.991-3.038ms/tok(223.5-227GB/s) | 1-simdgroup Zero-barrier Top-8 |
| 1024-token Prefill | **495.6tok/s**(2066.1ms) | `simdgroup_matrix` W4A16 GEMM |
| 1M (`1,048,576`) 動的コンテキスト検証 | Q64 RoPE 誤差 **`2.81e-7`** / QSA 262K グループ **512/512 一致** (`1.973 ms/layer`) | 起動時 GPU `32.42 GB`（動的 16K 開始）→ 16K 境界越え 24/24 bit-exact・Save/Restore 差 `0.000000` |
| 起動時間 | **0.33s** | Zero-copy mmap+CPU側Q4 PLE参照 |

### 公式`pfgen-bench`スコア(`completion`, `T=1.0`, `top_p=0.98`, `top_k=0`)

| 構成 | Score(mean±std) | Trials(Valid) | Length(chars) | Fluency | Truthfulness | Helpfulness |
|---|---:|---:|---:|---:|---:|---:|
| 未編集ベースライン | 0.5334 | 1(50/50) | 135.9±88.9 | 0.6132 | 0.6870 | 0.3000 |
| `lm_head`スケール補正のみ(`α=1.8`) | 0.7319 | 1(50/50) | 97.9±15.5 | 0.7730 | 0.8988 | 0.5240 |
| **本カーネル+MLX QAT重み(`tuned-v3`)** | **0.9939±0.0432** | **10(500/500)** | **103.8±38.0** | **1.0920** | **0.9783** | **0.9116** |

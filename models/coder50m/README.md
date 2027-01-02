# NSL-Coder-50M (v3)

Deep-narrow 50.61M-parameter code language model built on `nsl.nn.decoder.DecoderBlock` and Tokenizer v3 (`VOCAB_SIZE = 32,768`). Designed as the fast consumer-GPU (8 GB+) and end-to-end lifecycle reference model.

## Architecture

| Parameter | Value | Notes |
|---|---|---|
| Total parameters | **50.61M** | 16.78M embed (33.2%) + 33.83M non-embed |
| Layers (`N_LAYERS`) | `12` | Deep-narrow (up from 8L) |
| Hidden dim (`D_MODEL`) | `512` | Multiple of 128 (MXFP8/NVFP4 aligned) |
| Attention heads (`Q : KV`) | `8 : 2` (`4:1` GQA) | `HEAD_DIM = 64` (KIR TC FlashAttention) |
| QK-Norm | `RMSNorm(64)` | Per-head on Q and K before RoPE |
| FFN (`SwiGLUFFN`) | `1408` (`2.75×`) | Depth-scaled `w_down` (`1/sqrt(24)`) |
| Context / RoPE | `4096` / `θ = 500,000` | Single shared model-level `RotaryEmbedding` |
| Dropout / Head | `0.0` / Tied | BF16 KV cache @ 8K: **50.3 MB** |
| Tokenizer | `nsl_code_v3_v32768.json` | 32,768 vocab, 16 contiguous specials (`32752..32767`), FIM + ChatML + `<|think|>` |

## Files

- `config.nsl` — architecture, Tokenizer v3, training, and generation constants.
- `model.nsl` — `NSLCoder` (`forward`, `forward_train`, `forward_train_packed`, `forward_cached`).
- `pretrain_bf16.nsl` — portable GPU pretraining (`precision="bf16"`, `param_dtype="bf16-split"`, BF16 first moment, WSD, packed FIM, `@fused_lm_ce`, `@no_grad` dual val). Add `gemm_dtype="fp8"` on `sm_89`/`sm_90`.
- `pretrain_prod.nsl` — Blackwell `sm_100+` flagship pretraining (`precision="bf16"`, `gemm_dtype="mxfp8"`, `param_dtype="bf16-split"`, BF16 first moment, WSD, packed FIM, `PEAK_*` memory posture). Swap `gemm_dtype="nvfp4"` for FP4 training.
- `finetune_lora.nsl` — `@freeze` + `@adapter(type=lora, rank=16, alpha=32)` SFT on assistant-masked v3 distillation traces (`sft_train.bin` + `sft_labels.bin`).
- `generate.nsl` — `@no_grad` KV-cached code + FIM completion (`nsl.inference.generate.generate_cached`).
- `quantize_export.nsl` — real packed `quant static` (W4A16 INT4 per-group 128 + FP8 E4M3) + packed `.nslm` / `.safetensors` / ONNX opset-21 QDQ export.
- `serve.nsl` — CFIE serving specification with 2× FP8 E4M3 quantized KV-cache (`kv_quant: "fp8_e4m3"`).
- Provenance/certification fixtures: `det_train_check.nsl`, `det_forward_check.nsl`, `ad_differential.nsl`, `sr_differential.nsl`, `sr_determinism_check.nsl`, `pretrain_cert.nsl`, `pretrain_srbf16_{cert,continue}.nsl`.

## Full Lifecycle Commands

From `models/coder50m/`:

```bash
# 1a. Portable BF16 pretraining (Ampere / Ada / Hopper / Blackwell)
nsl run --source-ad --checkpoint-blocks --checkpoint-selective \
        --fuse-rmsnorm-backward --fuse-wgrad-accum pretrain_bf16.nsl

# 1b. Blackwell MXFP8 flagship pretraining (sm_100+)
nsl run --source-ad --checkpoint-blocks --checkpoint-selective \
        --fuse-rmsnorm-backward --fuse-wgrad-accum pretrain_prod.nsl

# 2. LoRA SFT fine-tuning (loads pretrained checkpoint directly — no nslm_splice.py needed)
#    Auto-selects: pretrain_prod_final.nslm -> pretrain_bf16_final.nslm -> pretrain_prod_state.nslm -> pretrain_bf16_state.nslm
#    Override explicitly with `-- checkpoints/<file>.nslm`.
nsl run --source-ad finetune_lora.nsl
# nsl run --source-ad finetune_lora.nsl -- checkpoints/pretrain_bf16_final.nslm

# 3. KV-cached generation & FIM completion (same checkpoint priority & `-- <path>` override)
nsl run generate.nsl
# nsl run generate.nsl -- checkpoints/pretrain_prod_final.nslm

# 4. Packed W4A16 / FP8 quantization & safetensors / ONNX QDQ export (same priority & `-- <path>` override)
nsl run quantize_export.nsl

# 5. Export safetensors for CFIE serving & build serving binary with FP8 KV-cache
nsl convert checkpoints/pretrain_prod_final.nslm checkpoints/coder50m.safetensors
nsl build serve.nsl
```

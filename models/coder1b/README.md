# NSL-Coder-1B (v3)

Flagship deep-narrow 1.00B-parameter code language model built on `nsl.nn.decoder.DecoderBlock` and Tokenizer v3 (`VOCAB_SIZE = 32,768`). Trains resident on a single 24–32 GB GPU with portable BF16 or Blackwell MXFP8/NVFP4.

## Architecture

| Parameter | Value | Notes |
|---|---|---|
| Total parameters | **997.29M (~1.00B)** | 50.33M embed (5.0%) + 946.96M non-embed |
| Layers (`N_LAYERS`) | `28` | Deep-narrow (up from shallow 16L×2048) |
| Hidden dim (`D_MODEL`) | `1536` | Multiple of 128 (MXFP8/NVFP4 aligned) |
| Attention heads (`Q : KV`) | `24 : 4` (`6:1` GQA) | `HEAD_DIM = 64`; 2× smaller KV than legacy 32:8 |
| QK-Norm | `RMSNorm(64)` | Per-head on Q and K before RoPE |
| FFN (`SwiGLUFFN`) | `6144` (`4.00×`) | Depth-scaled `w_down` (`1/sqrt(56)`) |
| Context / RoPE | `4096` (8K-ext) / `θ = 1,000,000` | Single shared model-level `RotaryEmbedding` |
| Dropout / Head | `0.0` / Tied | BF16 KV cache @ 8K: **234.9 MB** |
| Tokenizer | `nsl_code_v3_v32768.json` | 32,768 vocab, 16 contiguous specials (`32752..32767`), FIM + ChatML + `<|think|>` |

> **Historical LR notice (2026-11-12):** Prior 1B LR measurements (`1.5e-5`) predated the attention-backward f16 underflow fix (which corrected an 80% error in top-block Q/K gradients). `config.nsl` sets a width-scaled starting point (`2e-4`) — verify with a short pilot sweep before a multi-day run.

## Files

- `config.nsl` — architecture, Tokenizer v3, training, and generation constants.
- `model.nsl` — `NSLCoder` (`forward`, `forward_train`, `forward_train_packed`, `forward_cached`).
- `pretrain_bf16.nsl` — portable GPU pretraining (`precision="bf16"`, `param_dtype="bf16-split"`, BF16 first moment, WSD, packed FIM, `@fused_lm_ce`, `@no_grad` dual val). Add `gemm_dtype="fp8"` on `sm_89`/`sm_90`.
- `pretrain_prod.nsl` — Blackwell `sm_100+` flagship pretraining (`precision="bf16"`, `gemm_dtype="mxfp8"`, `param_dtype="bf16-split"`, BF16 first moment, WSD, packed FIM, `PEAK_*` memory posture). Swap `gemm_dtype="nvfp4"` for FP4 training or `param_dtype="bf16-sr"` for 16 GB cards.
- `finetune_lora.nsl` — `@freeze` + `@adapter(type=lora, rank=16, alpha=32)` SFT on assistant-masked v3 distillation traces.
- `generate.nsl` — GPU `@no_grad` KV-cached code + FIM completion.
- `quantize_export.nsl` — real packed `quant static` (W4A16 INT4 per-group 128 + FP8 E4M3) + packed `.nslm` / `.safetensors` / ONNX opset-21 QDQ export.
- `serve.nsl` — CFIE serving specification with 2× FP8 E4M3 quantized KV-cache (`kv_quant: "fp8_e4m3"`).
- Provenance/certification fixtures: `pretrain_fase.nsl`, `pretrain_1b2048.nsl`, `pretrain_cert.nsl`, `pretrain_srbf16_{cert,continue}.nsl`.

## Full Lifecycle Commands

From `models/coder1b/`:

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
nsl run --source-ad --checkpoint-blocks --checkpoint-selective \
        --fuse-rmsnorm-backward finetune_lora.nsl
# nsl run --source-ad --checkpoint-blocks --checkpoint-selective \
#         --fuse-rmsnorm-backward finetune_lora.nsl -- checkpoints/pretrain_bf16_final.nslm

# 3. GPU KV-cached generation & FIM completion (same checkpoint priority & `-- <path>` override)
nsl run generate.nsl
# nsl run generate.nsl -- checkpoints/pretrain_prod_final.nslm

# 4. Packed W4A16 / FP8 quantization & safetensors / ONNX QDQ export (same priority & `-- <path>` override)
nsl run quantize_export.nsl

# 5. Export safetensors for CFIE serving & build serving binary with FP8 KV-cache
nsl convert checkpoints/pretrain_prod_final.nslm checkpoints/coder1b.safetensors
nsl build serve.nsl
```

# NSL-Coder-500M (v3)

Deep-narrow 495.00M-parameter code language model built on `nsl.nn.decoder.DecoderBlock` and Tokenizer v3 (`VOCAB_SIZE = 32,768`). Fits resident on a single 16 GB GPU.

## Architecture

| Parameter | Value | Notes |
|---|---|---|
| Total parameters | **495.00M** | 33.55M embed (6.8%) + 461.44M non-embed |
| Layers (`N_LAYERS`) | `32` | Deep-narrow (up from 24L) |
| Hidden dim (`D_MODEL`) | `1024` | Multiple of 128 (MXFP8/NVFP4 aligned) |
| Attention heads (`Q : KV`) | `16 : 4` (`4:1` GQA) | `HEAD_DIM = 64`; 2.5× smaller KV than legacy 20:10 |
| QK-Norm | `RMSNorm(64)` | Per-head on Q and K before RoPE |
| FFN (`SwiGLUFFN`) | `3840` (`3.75×`) | Depth-scaled `w_down` (`1/sqrt(64)`) |
| Context / RoPE | `4096` / `θ = 500,000` | Single shared model-level `RotaryEmbedding` |
| Dropout / Head | `0.0` / Tied | BF16 KV cache @ 8K: **268.4 MB** |
| Tokenizer | `nsl_code_v3_v32768.json` | 32,768 vocab, 16 contiguous specials (`32752..32767`), FIM + ChatML + `<|think|>` |

> **Historical LR notice (2026-11-12):** Prior 500M LR measurements (`1.5e-4`) predated the attention-backward f16 underflow fix. `config.nsl` sets a width-scaled starting point (`3e-4`) — verify with a short pilot sweep before a multi-day run.

## Files

- `config.nsl` — architecture, Tokenizer v3, training, and generation constants.
- `model.nsl` — `NSLCoder` (`forward`, `forward_train`, `forward_train_packed`, `forward_cached`).
- `pretrain_bf16.nsl` — portable GPU pretraining (`precision="bf16"`, `param_dtype="bf16-split"`, BF16 first moment, WSD, packed FIM, `@fused_lm_ce`, `@no_grad` dual val). Add `gemm_dtype="fp8"` on `sm_89`/`sm_90`.
- `pretrain_prod.nsl` — Blackwell `sm_100+` flagship pretraining (`precision="bf16"`, `gemm_dtype="mxfp8"`, `param_dtype="bf16-split"`, BF16 first moment, WSD, packed FIM, `PEAK_*` memory posture). Swap `gemm_dtype="nvfp4"` for FP4 training.
- `finetune_lora.nsl` — `@freeze` + `@adapter(type=lora, rank=16, alpha=32)` SFT on assistant-masked v3 distillation traces.
- `generate.nsl` — GPU `@no_grad` KV-cached code + FIM completion.
- Provenance/certification fixtures: `pretrain_fase.nsl`, `pretrain_cert.nsl`, `pretrain_srbf16_{cert,continue}.nsl`.

## Full Lifecycle Commands

From `models/coder500m/`:

```bash
# 1a. Portable BF16 pretraining (Ampere / Ada / Hopper / Blackwell)
nsl run --source-ad --checkpoint-blocks --checkpoint-selective \
        --fuse-rmsnorm-backward --fuse-wgrad-accum pretrain_bf16.nsl

# 1b. Blackwell MXFP8 flagship pretraining (sm_100+)
nsl run --source-ad --checkpoint-blocks --checkpoint-selective \
        --fuse-rmsnorm-backward --fuse-wgrad-accum pretrain_prod.nsl

# 2. LoRA SFT fine-tuning (loads pretrained checkpoint directly)
#    Auto-selects: pretrain_prod_final.nslm -> pretrain_bf16_final.nslm -> pretrain_prod_state.nslm -> pretrain_bf16_state.nslm
#    Override explicitly with `-- checkpoints/<file>.nslm`.
nsl run --source-ad --checkpoint-blocks --checkpoint-selective \
        --fuse-rmsnorm-backward finetune_lora.nsl
# nsl run --source-ad --checkpoint-blocks --checkpoint-selective \
#         --fuse-rmsnorm-backward finetune_lora.nsl -- checkpoints/pretrain_bf16_final.nslm

# 3. GPU KV-cached generation & FIM completion (same checkpoint priority & `-- <path>` override)
nsl run generate.nsl
# nsl run generate.nsl -- checkpoints/pretrain_prod_final.nslm
```

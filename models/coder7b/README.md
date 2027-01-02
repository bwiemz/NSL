# NSL-Coder-7B (v3)

Large-scale 7.25B-parameter code language model built on `nsl.nn.decoder.DecoderBlock` and Tokenizer v3 (`VOCAB_SIZE = 32,768`), featuring an untied `@param_role("head") lm_head` and 8K native context.

## Architecture

| Parameter | Value | Notes |
|---|---|---|
| Total parameters | **7,248.03M (~7.25B)** | 134.2M embed (1.9%) + 134.2M untied head + 6,979.6M blocks |
| Layers (`N_LAYERS`) | `32` | Pre-norm `DecoderBlock` |
| Hidden dim (`D_MODEL`) | `4096` | Multiple of 128 (MXFP8/NVFP4 aligned) |
| Attention heads (`Q : KV`) | `32 : 8` (`4:1` GQA) | `HEAD_DIM = 128` (KIR TC FlashAttention) |
| QK-Norm | `RMSNorm(128)` | Per-head on Q and K before RoPE |
| FFN (`SwiGLUFFN`) | `14336` (`3.50×`) | Depth-scaled `w_down` (`1/sqrt(64)`) |
| Context / RoPE | `8192` / `θ = 1,000,000` | Single shared model-level `RotaryEmbedding` |
| Dropout / Head | `0.0` / **Untied** (`@param_role("head")`) | BF16 KV cache @ 8K: **1,073.7 MB** |
| Tokenizer | `nsl_code_v3_v32768.json` | 32,768 vocab, 16 contiguous specials (`32752..32767`), FIM + ChatML + `<|think|>` |

## Files

- `config.nsl` — architecture, Tokenizer v3, training, and generation constants.
- `model.nsl` — `NSLCoder` (`forward`, `forward_train`, `forward_train_packed`, `forward_cached`).
- `pretrain_bf16.nsl` — portable GPU pretraining (`precision="bf16"`, `param_dtype="bf16-sr"`, BF16 first moment, WSD, packed FIM, `@fused_lm_ce`, `@no_grad` dual val). Add `gemm_dtype="fp8"` on `sm_89`/`sm_90`.
- `pretrain_prod.nsl` — Blackwell `sm_100+` flagship pretraining (`precision="bf16"`, `gemm_dtype="mxfp8"`, `param_dtype="bf16-sr"`, BF16 first moment, WSD, packed FIM, `PEAK_*` memory posture). Swap `gemm_dtype="nvfp4"` for FP4 training.
- `pretrain_fase.nsl` — FASE memory-reduction / offload training fixture.
- `finetune_lora.nsl` — `@freeze` + `@adapter(type=lora, rank=16, alpha=32)` SFT on assistant-masked v3 distillation traces.
- `generate.nsl` — GPU `@no_grad` KV-cached code + FIM completion.

## Full Lifecycle Commands

From `models/coder7b/`:

```bash
# 1a. Portable BF16-SR pretraining (Ampere / Ada / Hopper / Blackwell)
nsl run --source-ad --checkpoint-blocks --checkpoint-selective \
        --fuse-rmsnorm-backward --fuse-wgrad-accum pretrain_bf16.nsl

# 1b. Blackwell MXFP8 + BF16-SR flagship pretraining (sm_100+)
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

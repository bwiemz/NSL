# refcheck — NSL against an independent implementation

Every other gate in this repository compares NSL with NSL: tape AD against
source AD, the PTX interpreter against silicon, a kernel against an oracle that
rounds the way the kernel rounds. Those catch a path that disagrees with its
twin. They cannot catch what both sides share.

`refcheck` compares a training step with PyTorch instead. `ref.py` is a PyTorch
twin of the modern v3 NSL-Coder family (`rl`, `50m`, `500m`, `1b`, `7b`) that
loads an `.nslm` file, so both sides start from the same weights and read the
same batches; what differs afterwards is NSL's doing.

## Supported Model Family (`SIZES` in `ref.py`)

All five architectures share **Tokenizer v3 (`VOCAB_SIZE = 32,768`, EOS = `32752`)**,
per-head **QK-Norm** (`RMSNorm` on `[B, S, H, D]` before `.transpose(1, 2)`), and
a single shared model-level **RoPE** `(cos, sin)` table:

| `--size` | directory | arch (`L / D / Q:KV / HD / FF`) | context / θ | head |
|---|---|---|---|---|
| `rl` | `models/coder-rl` | `8 / 384 / 6:2 / 64 / 1024` | `2048` / `500k` | tied |
| `50m` | `models/coder50m` | `12 / 512 / 8:2 / 64 / 1408` | `4096` / `500k` | tied |
| `500m` | `models/coder500m` | `32 / 1024 / 16:4 / 64 / 3840` | `4096` / `500k` | tied |
| `1b` | `models/coder1b` | `28 / 1536 / 24:4 / 64 / 6144` | `4096` / `1M` | tied |
| `7b` | `models/coder7b` | `32 / 4096 / 32:8 / 128 / 14336` | `8192` / `1M` | untied (`lm_head`) |

## Setup

A CUDA build of `nsl`, and a Python environment with `torch`, `numpy` and
`tokenizers`:

```bash
cargo build --release --bin nsl --features cuda
python -m venv .venv && .venv/bin/pip install torch numpy tokenizers
.venv/bin/python tools/refcheck/make_corpus.py refcheck-work/data
```

`make_corpus.py` encodes the repository's tracked text with the committed v3
tokenizer (`models/tokenizers/nsl_code_v3_v32768.json`) and appends structural
`<|endoftext|>` (`32752`) separators so both unpacked and `--packing` checks
work out of the box.

## The checks

Each takes `--nsl <binary>` and passes everything after `--` to `nsl run`, so a
recipe's flag set is checked as the recipe runs it. Each exits non-zero on
failure.

**Gradients (unpacked, packed, bf16, MXFP8/FP8):**

```bash
tools/refcheck/grad_check.py --size 50m --tokens refcheck-work/data/train.bin \
    --nsl target/release/nsl --packing --pack-separator 32752 \
    --precision bf16 --autocast bf16 --gemm-dtype mxfp8 --batches 4 \
    -- --source-ad --checkpoint-blocks --fuse-rmsnorm-backward
```

**Optimizer stack (AdamW / Muon, WSD / cosine, `no_decay`, `first_moment_dtype="bf16"`, packing):**

```bash
# Modern v3 AdamW recipe (WSD + optimizer_step + no_decay=["vector"] + bf16 m + packed):
tools/refcheck/optimizer_check.py --size 50m --tokens refcheck-work/data/train.bin \
    --nsl target/release/nsl --accum 4 --clip 1.0 --wd 0.1 \
    --no-decay vector --first-moment-dtype bf16 \
    --scheduler wsd --decay-steps 20 --schedule-unit optimizer_step \
    --packing --precision bf16 --autocast bf16 -- --source-ad

# Muon (mixed Newton-Schulz + AdamW routing):
tools/refcheck/optimizer_check.py --size 50m --tokens refcheck-work/data/train.bin \
    --nsl target/release/nsl --optimizer muon --lr 0.02 --adamw-lr 3e-4 \
    --wd 0.1 --no-decay vector --scheduler wsd -- --source-ad
```

**Applied learning rate (`warmup_cosine` or `warmup_stable_decay`):**

```bash
tools/refcheck/optimizer_check.py --tokens refcheck-work/data/train.bin \
    --nsl target/release/nsl --applied-lr --scheduler wsd --accum 4 -- --source-ad
```

**Loss curves (`train_ref.py`):**

```bash
tools/refcheck/train_ref.py --size 500m --init init.nslm \
    --tokens train.bin --val val.bin --batch 2 --accum 8 --micro-steps 4096 \
    --lr 3e-4 --scheduler wsd --warmup 200 --total 512 --decay-steps 100 \
    --min-lr 3e-5 --schedule-unit optimizer_step --wd 0.1 --no-decay vector \
    --first-moment-dtype bf16 --clip 1.0 --packing --autocast bf16
```

## What it does not cover

Dropout (the two frameworks cannot share a dropout mask; every check forces
dropout to 0.0). Architectures outside `SIZES` need their twin in `ref.py`.

# Changelog

All notable changes to NeuralScript will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added

<!-- Mini-batched transformers (2026-12-25): N-D token ids, [batch, seq, dim] stdlib layers, reshape -1. -->
- **The stdlib transformer can be mini-batched.**
  - `Embedding.forward` / `embedding_lookup` take token ids of any shape and return `ids.shape + [width]`, so `[batch, seq]` ids give `[batch, seq, dim]`. Ids of rank 2 or more used to abort.
  - `Attention.forward` and `TransformerBlock.forward` take `[seq, dim]` or `[batch, seq, dim]` (any number of leading dimensions), with a causal mask per sequence. They used to abort on a batch.
  - `reshape` infers one dimension given as `-1`, e.g. `x.reshape([-1, 512])`. It used to abort.
  - `Attention` and `PositionalEmbedding` stop with a message for a tensor without a sequence axis, and `Attention` for a `dim` its heads do not divide.
  - Outputs, gradients and one SGD step of a batched block match PyTorch with the same weights (`batched_transformer_gate`).
  - Under `--source-ad`, the stdlib `Attention` and `PositionalEmbedding` still run on the tape, with a message: source AD has no rule for `causal_mask` or `.slice()`.

<!-- Tensor mini-batches, CSV matrices, format specs, checked imports (2026-12-25). -->
- **An ordinary tabular training script can be written: CSV in, `TensorLoader` mini-batches, `{loss:.4f}` out.**
  - `load_csv_tensor(path, has_header=)` reads a numeric CSV as an f32 `[rows, columns]` tensor. A field that is not a number, a ragged row, or a first line that may be either a header or data is an error.
  - `TensorLoader(x, y, batch_size=, shuffle=, drop_last=, seed=)` batches `x` and `y` along dim 0 as `batch.x` and `batch.y`, with any label shape and dtype. The loader makes no copy of an unshuffled batch (it is a view of the data) and one of a shuffled batch; as for any dict entry, each `batch.x` read in the program then copies it. `len(loader)` is the batches per epoch. The token `DataLoader` is unchanged.
  - A train block with more than one loader in scope is refused when one of them is a `TensorLoader`, unless its `data:` section says which one it trains on.
  - f-strings take Python's format specs (`[[fill]align][sign][0][width][,][.precision][f F e E g G d % s]`), on numbers, strings, bools and one-element tensors.
  - `print` of a tensor with more than 1000 elements shows the head and tail of each long dimension, as NumPy does. f32, bf16 and f16 elements print with f32 digits (`0.1`, not `0.10000000149011612`). `NSL_PRINT_THRESHOLD=` moves the limit.
  - Importing a name a module does not define is a compile error that names it, in `nsl build`/`run` and `nsl check`.
  - `Linear`, `Conv1d`, `Conv2d`, `LayerNorm`, `BatchNorm`, `Dropout`, `Embedding` and `MultiheadAttention` are no longer declared as builtins nothing implemented. Using one without defining or importing it is `undefined variable`, with a note saying which stdlib module has it, or that NSL has none.
  - Each `for` over a `TensorLoader` starts at its first batch and keeps its own place and order, so loops nest, and a validation or logging loop in a callback or after the train block does not move the train block's epoch.
  - A data loader handle stored in a list, tuple or dict, printed, indexed, passed to a function, or made inside a train callback is refused at compile time (it crashed, or printed garbage).

<!-- NumPy / PyTorch tensor operations (2026-12-25): comparisons, operators, reductions, construction. -->
- **Tensors take the comparisons, operators, reductions and constructors NumPy and PyTorch users write.**
  - Comparisons broadcast and give a 0/1 tensor: `t > 2.0`, `t == u`, `(preds == labels).sum()`. There is no bool tensor, so a mask is f32 (f64 for f64 operands) and multiplies values directly. A one-element mask is a condition (`if loss < best:`).
  - `t ** s`, `t % s`, `t // s`, `s / t`, their tensor-tensor forms and `%=`, `//=`. `%` and `//` round as Python's do. `//` passes no gradient.
  - `floor`, `ceil` and `round` (halves to even) take tensors and numbers.
  - `sum`, `mean`, `max`, `min`, `argmax`, `argmin` work as functions and methods with `dim` and `keepdim` (`x.sum(0)`, `x.mean(dim=1, keepdim=true)`). A `max()` over everything shares its gradient among ties; along a dim the first one takes it. `x.argmax()` looks at the flattened tensor, as in PyTorch; `argmax(x)` still looks along the last dim.
  - `tensor(..)` from a number, a nested list literal or a list; `zeros_like`, `ones_like`, `full_like`, `one_hot`, `randint`, `randperm` (both seeded by `manual_seed`), `eye`, `linspace`; `x.T` of a matrix.
  - The checker types reductions with the reduced shape when `dim` is a literal, where it gave the input's.
  - Gradients are tape AD's. Under `--source-ad`, a grad block using an operation source AD does not lower runs on the tape, with a warning. The operations compute on the host, so GPU operands are copied there and back.
- **Fixed: `x.sum(0)` and `x.mean(1)` on a parameter with no type annotation ignored the argument and reduced the whole tensor.** On a typed tensor they were refused.
- **Fixed: under `--source-ad`, arithmetic in a `grad` block on a number from outside it failed to compile or stopped with `invalid tensor handle`** (`sum(n * x)`, `sum(x * (s))`, `sum(x * float(k))`). Source AD now types such a number by what holds it and computes with it; where it is used as something fixed when the graph is built (a dim, a `causal` or `training` flag), the block runs on the tape, with a warning.
- **Fixed: the result of a call written in parentheses and used once was never freed** (`(y.min()) + z`).
<!-- Codebase audit (2026-12-22): the native link step. -->
- **`nsl build` is 2-7x faster and its programs are 20-30x smaller on Linux.**
  - Why: nearly all of `nsl build`'s time is the link. It copied the whole runtime archive, debug info included, into every program.
  - The link now drops the sections a program does not reach and the archive's debug info. Symbol names stay, so backtraces and profilers read as before. macOS passes the equivalent flags; Windows is unchanged.
  - Linux programs are linked at a fixed address. Cranelift emits absolute addresses, so each position-independent build carried text relocations and printed `warning: creating DT_TEXTREL in a PIE`.
  - `lld` is used when `ld.lld` is on the `PATH`. If it is missing or fails, the default linker runs and reports its own errors.
  - `-lssl -lcrypto` are gone: TLS is rustls, compiled into the runtime. A machine without the OpenSSL development package can now link.

    | `hello.nsl`, release toolchain | before | GNU ld | lld |
    |---|---:|---:|---:|
    | `nsl build` | 640 ms | 300 ms | 92 ms |
    | program size | 25.5 MB | 0.80 MB | 1.32 MB |

<!-- FP8 phase 3 (2026-11-30): each value the MXFP8 GEMMs read is quantized once. -->
- **MXFP8 GEMMs quantize each value once: 1.035x at Coder-1B and Coder-500M.**
  - Why: under `gemm_dtype="mxfp8"`, every GEMM quantized its own operands. At 1B that cost 92.8 ms of a 774 ms update, with the quantizers already at DRAM bandwidth (780-900 GB/s), so only fewer reads could save time. Several readers re-quantized the same value:
    - q, k and v read one attention input, and gate and up read one MLP input, in the forward and again in their weight gradients;
    - every projection's output gradient was read by its input gradient (blocks along rows) and by its weight gradient (blocks along columns);
    - every weight's two images, one per direction, were each made by their own read of the f32 weight.
  - A new KIR kernel, `nsl_mx_quant_both_{f32,bf16}`, writes both quantizations of a tensor from one read. The eight lanes that load a tile row hold exactly one row block, so they quantize it before the tile is transposed. It writes the bytes of the two single-direction kernels (`mx_quant_gpu`, against the host reference).
  - Weights: when the weight-image cache hands out a stale image while the other direction's image exists and is stale too (after every optimizer step), it marks both valid and the dual kernel fills them.
  - Activations and gradients: codegen plans, per lowering range, the values that more than one MXFP8 operand read touches (`wengert_lower::plan_mx_sharing`). Each is quantized once into a handle (`nsl_mx_operand_new`, both directions from one read when both are needed) at its first reader, passed to the `_h` entry points, and freed after its last reader. Any handle still live when the range ends is freed then. A reader uses a handle only when it describes its exact operand. Otherwise it quantizes for itself, counted as `shared-missed`. A handle never outlives its range, so no quantized copy is held across the forward.
  - The same bytes as before: the `mxfp8_gemm_gate` GPU run with `NSL_MX_SHARED_QUANT=0` (build) and `NSL_MX_DUAL_QUANT=0` (run) trains bit-identical losses and weights, runs the same GEMMs and quantizes as many weight images. With both on, it serves every planned read (`shared-missed=0`). The planned counts are pinned per range (2 values / 5 reads per block forward; 18 / 38 for the fixture's backward).
  - Measured (perfcheck `nsl_bf16s_mx` against the new control arm `nsl_bf16s_mx_plain`, the same toolchain, 4 interleaved rounds, `nsl-audit/research/work/PERF-MXQ`):

    | size | tok/s, quantized once | tok/s, per GEMM | per-round ratio | median |
    |---|---:|---:|---|---:|
    | Coder-1B | 22,197-22,298 | 21,460-21,514 | 1.034-1.036 | 1.035x |
    | Coder-500M (dropout 0.1) | 37,416-37,866 | 36,168-36,722 | 1.019-1.038 | 1.035x |

    - nsys at 1B: the quantizers take 64.0 ms per update instead of 92.8, in 1,072 launches instead of 2,016.
    - Memory is unchanged: +0.01 GiB allocated at 1B.
  - `[mxfp8]` at exit gains `shared-made=`, `shared-used=` and `shared-missed=`, and `weight-images ... paired=`.

<!-- FP8 phase 4 (2026-11-29): the train() key gemm_dtype="mxfp8" replaces the build variable as the way to ask. -->
- **`train(..., precision="bf16", gemm_dtype="mxfp8")` runs the projection GEMMs in MXFP8, declared in source and recorded in the execution fingerprint.**
  - Why: a recipe can now ask for MXFP8. Until now the only switch was `NSL_MXFP8_GEMMS=1` in the build shell, which a recipe cannot carry and no record captured. A checkpoint written by an MXFP8 build resumed into a bf16 build, or the reverse, without a word.
  - It gates on MXFP8's 500M convergence campaign, which passed. `nsl-audit/research/work/PERF-FP8-CONV` was pre-registered before its first run. It compared MXFP8 with bf16 GEMMs on channel 0.12 over five seeds, using held-out loss at 1k, 2k, 3k and 4k updates. Every mark passed: mean ≤ 2 SE and ≤ the bf16 arm's seed range.
    - The point estimate is above zero at every mark: +0.011 nats at 4k, about 0.4% of the loss.
  - What runs is #895's route, unchanged: every GEMM that reads a weight matrix (forward, input gradient, fused weight gradient) on E4M3 operands with a UE8M0 scale per 32 along K. The LM head and attention stay bf16.
  - `gemm_dtype="bf16"` is the default. Every train block of a program must agree, and the key works on a top-level block only, as `param_dtype=` does.
  - The fingerprint gains the arithmetic key `gemm=mxfp8`. A resume across it is refused. A bf16 build emits no key, so it still agrees with every older checkpoint.
  - Compiled `main` declares the format to the runtime (`nsl_set_gemm_dtype`, banner `[nsl-matmul] projection GEMMs: MXFP8`).
    - On a GPU below compute capability 10.0 the run now stops at the first projection GEMM. Before, it multiplied bf16 under a record that says MXFP8.
    - A shape outside the MXFP8 contract still declines to bf16 per GEMM, counted in `[mxfp8]`. So does a GEMM on host tensors, which no GPU check applies to.
  - Compile errors:
    - without `precision="bf16"`, for either value;
    - any value other than `"bf16"` or `"mxfp8"`;
    - two train blocks that disagree;
    - an MXFP8 program that also has a train block inside a function, or a distill block. Neither can run MXFP8, because `precision="bf16"` is top-level only. A function's block also compiles before the program's format is resolved, so a check in the block itself could not catch it. (`precision="bf16"` has the same gap for `act=bf16`, and it is left open here.)
    - a step whose plan has no GEMM that reads a weight matrix;
    - beside `param_dtype=`. That pair would save nothing: under MXFP8 the GEMMs read MXFP8 images of the f32 weights, and the cast cache never allocates the bf16 copy `param_dtype=` removes. A bf16-split matrix costs 4 bytes per element, like an f32 one.
  - `NSL_MXFP8_GEMMS=1` stays, as a build-time stand-in for the key on blocks that do not write it, so one source can be A/B'd. It compiles the same program, fingerprint included. Against a block that says `gemm_dtype="bf16"` it is a compile error.
  - Verified:
    - `mxfp8_gemm_gate` CPU builds: the key plans the fixture's 28 projection GEMMs MXFP8 and writes `,gemm=mxfp8` into the program; the variable does the same; `gemm_dtype="bf16"` and the default do neither; every refusal above is a compile error naming what to drop. The nested-block refusal has a control: the same program without the key builds.
    - `mxfp8_gemm_gate` GPU: 112 forward, 112 input-gradient and 112 weight-gradient GEMMs in MXFP8, 0 declines, and the banner. Under `--deterministic`, a key run and a variable run give the same losses, weights and counts, bit for bit. `mx_route_gpu` (7) still passes with the reordered guards.
    - Unit tests: the fingerprint classification (`a_gemm_dtype_change_refuses_a_resume`), the key/variable decision, and the header contract.
    - Not exercised: the stop on a pre-Blackwell GPU, since this machine has none.
  - The production recipes adopted it on channel 0.13, dropping bf16-split parameters, which the key refuses (see Changed, recipes-0.13).

<!-- FP8 phase 2 (2026-11-24): NSL_MXFP8_GEMMS=1 routes the parameter GEMMs to MXFP8. -->
- **`NSL_MXFP8_GEMMS=1` (experimental, compile time) runs the GEMMs that read a parameter in MXFP8.**
  - Under `precision="bf16"` the compiler lowers these GEMMs in MXFP8 instead of bf16 (`storage_plan::mx_projection_gemms`):
    - the planned GEMMs that read a parameter or its last-two-axes transpose, `x @ W` (`nsl_tensor_matmul_mx`) and `g @ W^T` (alone, or summed into an f32 input gradient: `nsl_tensor_matmul_acc` route 4);
    - every fused weight gradient (`nsl_tensor_wgrad_accum_mx`).
  - In a transformer block these are the seven projections. The LM head and attention keep their own kernels.
  - Operands are quantized along K as the GEMM needs (phase 1's quantizers): the forward reads the weight down its columns and the input gradient along its rows. The weight gradient reads the activation and the gradient down their token columns.
  - A parameter's two images hang on the weight-cast cache entry. They are quantized once per optimizer step and freed or invalidated by everything that stales its bf16 image. Before the first step the weights are quantized into scratch.
  - A shape outside the MXFP8 contract (K or N not a multiple of 32), or a device below compute capability 10.0, takes the bf16 path. `NSL_BF16_LT_COUNTER=1` prints `[mxfp8]` counts at exit: forward, input-gradient, summed input-gradient and weight-gradient GEMMs, declines, weight images quantized and reused.
  - Refused at compile time without `precision="bf16"`, and with `param_dtype=`.
  - Off by default until convergence at the production scales is measured.
  - Speed, measured on the RTX PRO 4500 Blackwell (sm_120): perfcheck arm `nsl_bf16s_mx` against `nsl_bf16s`, the production flag line with `precision="bf16"`, same toolchain, interleaved rounds, median ms per update.
    - Coder-1B: 1.280-1.290x over three clean rounds (967-977 against 751-757 ms). That matches phase 1's budget of about 1.3x.
    - Coder-500M: 1.175-1.178x over two (523-524 against 444-446 ms).
    - The allocator peak is 0.06 GiB higher at 1B and 0.15 GiB at 500M, for the weight images and the quantized operands.
  - Verified:
    - `mx_route_gpu` checks each entry point against the f64 product of the host-quantized operands, at non-square shapes, so an operand in the wrong orientation cannot pass. It also covers:
      - route 4, out of place;
      - the weight gradient accumulating, and overwriting a fresh accumulator full of stale values;
      - a width outside the contract, which declines to bf16;
      - a registered parameter: an image per direction, quantized once and reused, quantized again after a step, and dropped by a write, after which the product follows the new bytes.
    - `mxfp8_gemm_gate`: a two-block grouped-query-attention + SwiGLU model on the production flag line runs all 112 forward, 112 input-gradient and 112 weight-gradient projection GEMMs in MXFP8 with no decline. Each weight image is quantized once per step and reused, the losses stay within 2.3% of bf16, and two `--deterministic` runs give the same bits.

<!-- FP8 phase 1 (2026-11-24): MXFP8 quantizers and the cublasLt MXFP8 GEMM, not yet routed from training. -->
- **MXFP8 GEMM building blocks: E4M3 operands with one power-of-two scale per 32 elements, multiplied by cublasLt.**
  - Why: GEMMs take about 70% of a production update, and they already run at cuBLAS's bf16 rate. On the RTX PRO 4500 Blackwell (sm_120), cublasLt's FP8 GEMMs run 1.7-2.4x the bf16 rate at every Coder-1B GEMM shape. With one UE8M0 scale per 32 elements along K (`VEC32_UE8M0`, the OCP MX format) they run 1.7-2.3x. Measured with the heuristic's best of 16 candidates.
  - Two KIR kernels (`nsl_kir::kernels::mx_quant`) quantize f32 or bf16 data. `Rows` puts the blocks along each row. `ColsT` puts them along each column and writes the transpose, because cublasLt wants both operands K-major.
  - The scale is the smallest power of two that keeps the block's largest magnitude within 448, computed exactly from the bits, so nothing saturates. A block holding NaN or Inf gets the UE8M0 NaN.
  - The kernels write the scales in cublasLt's 128 × 4 tile layout.
  - KIR gains `PackE4m3x4` (two `cvt.rn.satfinite.e4m3x2.f32`) and the `FP8_CONVERT` feature (sm_89, PTX ISA 8.1).
  - `nsl_runtime::mxfp8` launches the quantizers and the GEMM (`lt_matmul::matmul_mxfp8`: TN, f32 accumulation, bf16 or f32 output, `beta = 1` accumulation, its own plan cache and counters).
  - Nothing in training routes here yet. Using it is the next step.
  - Verified:
    - The quantizers write the host reference's bytes exactly: every data byte and every scale byte, f32 and bf16 sources, zero, subnormal, saturation-edge and non-finite blocks, ragged and production shapes, padded scale tiles (`mx_quant_gpu`).
    - The GEMM is the f64 product of the dequantized operands, with per-block scales spread over 2^±20. At the Coder-1B gate+up weight-gradient shape (K = 4096) the largest error is 6.7e-7 of `sum |a·b|`.
    - Each block's scale lands on its own block. This is checked without the reference's layout function: one operand selects a single K block per output, and the other has a distinct power-of-two scale per block with values E4M3 holds exactly. So every output is an exact sum, and a misplaced scale is off by a power of two. A NaN block turns its row NaN and leaves the others finite.

<!-- perf round 3 (2026-11-24): fresh gradient accumulators instead of the AdamW step's zero store. -->
- **The AdamW step no longer zeroes the gradient accumulators; the next window's first writes overwrite them.**
  - Under the FASE-Deferred source-AD hook every parameter gradient is added into its accumulation buffer as it is computed. The fused multi-tensor AdamW step used to store zeros into every buffer after reading it (4 bytes per parameter: at Coder-1B 6.5 of its 47 ms), and the first micro-batch of the next window then read those zeros back in each weight-gradient GEMM's `beta = 1` epilogue.
  - Now the step leaves the buffers and the runtime marks them *fresh* (`nsl_runtime::accum_fresh`: zero in value, stale in bytes). A writer that covers a whole buffer takes the mark and overwrites it: the fused weight-gradient GEMMs and the LM head's row-chunked weight gradient run at `beta = 0`. Any other writer (a norm gain's scaled add, the embedding scatter, the head's vocabulary-chunked route) zeroes a fresh buffer before adding. Before the clip, the step or the trailing window's rescale read the buffers, whatever is still fresh is zeroed. So every reader sees the values the zeroing step gave, and the result is the same bits (`accum_overwrite_gate`, f32 and bf16 storage, `param_dtype="bf16-split"`, with and without the clip, against `NSL_ACCUM_OVERWRITE=0`).
  - The AdamW kernels gain `_keepmp` variants (`nsl_kir::kernels::optim::MpTail`). The protocol is admitted with the hook and the multi-tensor step, and refused under the layer-major window, ZeRO, optimizer-state offload, CUDA graphs and `--grad-integrity`. `NSL_ACCUM_OVERWRITE=0` (compile time) keeps the zeroing step. `NSL_ACCUM_COUNTER=1` prints at exit how many buffers were marked, overwritten and zeroed.
  - GPU time per update (nsys, `tools/perfcheck` arm `nsl_bf16s`): the AdamW step 40.2 ms instead of 46.7 at Coder-1B, 18.9 instead of 22.0 at Coder-500M. Paired tok/s over 5 interleaved rounds against main 085a0ce5: Coder-1B 1.007x [1.007-1.016], Coder-500M 1.008x [0.969-1.075]. Memory unchanged (22.80 / 11.55 GiB allocator peak).

<!-- perf round 3 (2026-11-24): the RMSNorm backward in one pass over the row. -->
- **The RMSNorm backward reads each row once.**
  - With `--fuse-rmsnorm-backward`, an RMSNorm's input gradient (`dx`, with the residual gradient folded in where it was) and its gain gradient (`dgamma`) used to take four launches. The dx kernel read `dy`, `x` and the residual. One kernel recomputed `1/rms` from `x`, another read `dy` and `x` again for the per-chunk column sums, and a final pass added the chunks. Now one KIR kernel (`nsl_kir::kernels::rmsnorm_bwd`) does both from a single read of the row: a block per chunk of rows, the row's values in registers (the kernel is specialised by the 256-column slots a thread needs, up to 4,096 columns), then the final pass. The compiler pairs a dx op with the later dgamma op of the same operands (`[fuse] rmsnorm dx+dgamma passes: N`). `NSL_FUSE_NORM_DGAMMA=0` (compile time) keeps the two ops.
  - `dx` is bit-identical to the dx kernel's: the same operations in the same order. `dgamma` is the gain kernels' arithmetic (the same `1/rms` reduction, the same products added in row order) over a finer row chunking, 16 rows instead of 128 at Coder-1B, because a block that holds whole rows needs more of them than the old plan's 32 chunks. So `dgamma` rounds differently in the last bits. It stays deterministic and within the documented bound, which tightens with the shorter chunks. At the same chunking the fused kernel gives the three kernels' bits (`rmsnorm_backward_fused_gpu`).
  - GPU time per update in the training step (nsys, `tools/perfcheck` arm `nsl_bf16s`): Coder-1B 24.8 ms instead of 38.5 (168 µs per norm instead of 269, the final pass included), Coder-500M 19.2 instead of 27.0 (the fused kernel, 42 µs, is faster than the dx kernel alone was). Paired tok/s over 5 interleaved rounds against main 085a0ce5: Coder-1B 1.013x [0.997-1.018], Coder-500M 1.013x [1.003-1.013]. Memory unchanged.

<!-- perf round 2 (2026-11-23): register bounds for the head_dim-64 tensor-core attention backward, on top of the [b, s, h, d] layout below. -->
- **The head_dim-64 tensor-core attention backward keeps 3 CTAs per SM.**
  - The dQ and dK/dV kernels carry `.minnctapersm 3`. Left to itself, ptxas gave the `[b, s, h, d]` dQ kernel 176 registers (its row strides are run-time values) and dK/dV 213 in either layout. At 128 threads per CTA that leaves room for 2 CTAs per SM instead of 3. Bounded, dQ fits in 168 registers with a 20-byte spill, and dK/dV fits in 168 with none. Head dim 128 stays unbounded: its kernels use about 254 registers on 256 threads.
  - Register allocation does not change the arithmetic. The bounded kernels give the unbounded ones' bits (`the_register_bound_gives_the_same_bits`), and a 50M model's 12 updates under `--deterministic` give byte-identical checkpoints. `NSL_TC_ATTN_MIN_CTAS=0` restores ptxas's own allocation.
  - GPU time per call in the training step (nsys, `tools/perfcheck` arm `nsl_bf16s`, 15 updates):
    - Coder-1B: dQ 472.7 µs instead of 554.7 and dK/dV 687.9 instead of 699.7, 9.6 ms less per update (about 0.9%).
    - Coder-500M: dQ 80.3 instead of 94.0 and dK/dV 109.9 instead of 111.6, 4.7 ms less per update.
  - This closes the `[b, s, h, d]` dQ kernel's regression against the contiguous one (497 against 406 µs per call when the layout landed). The tok/s difference is below what an interleaved perfcheck campaign on a shared machine resolved: 0.991x [0.871-1.002] at 1B and 1.003x [0.988-1.025] at 500M over 5 rounds, with four runs rerun because other processes shared the GPU.

<!-- perf round 2 (2026-11-23): the fused LM head's gradient computed in its forward. -->
- **The fused LM head computes its gradient in the forward.**
  - When a training step's fused linear cross-entropy head (`@fused_lm_ce`, biasless, GEMM route) has the loss seed itself as its upstream gradient, and its weight gradient goes to a FASE accumulation buffer (the parameter's whole adjoint, or the tied embedding's in-place sum), the forward runs the head's whole backward: per chunk of 1,024 token rows (96 MiB of bf16 logits at a 49,152 vocabulary), one logits GEMM, one KIR kernel (`nsl_lce_rows_grad_bf16`) that writes each row's loss and its dlogits times `1 / num_valid` in place, the dx GEMM, and the dW GEMM accumulated with `alpha = 1/N, beta = 1` into the accumulation buffer. The backward hands the saved x gradient on, and the head's input is freed right after the head when nothing else reads it. No logits recompute, no f32 dlogits and their cast, full-width GEMMs: per Coder-1B update the head takes 72.7 ms of GPU time instead of 106.9 (GEMMs 66.6 instead of 93.7, softmax kernels 6.1 instead of 13.2) and the casts 4.5 ms less (nsys; Coder-500M 49.4 instead of 68.4 ms, casts 2.3 ms less).
  - The scale is a fact of the tape, not an assumption: the plan (`nsl-codegen` `lce_grad_in_forward`) admits a head only where its extracts' upstream gradient IS the adjoint seed `Constant(1)` (a scaled loss such as `0.5 * cross_entropy(..)` keeps the head in its backward), and the backward checks the value at run time (`nsl_fused_lce_check_upstream_grad`) and stops the program if it is not the one the forward assumed. The build log says how many heads were planned and why the others were not (`[lce-grad-in-forward]`).
  - The row-chunked route runs in the BF16 matmul mode once the head weight has its cached bf16 image (from the first optimizer step on); before that, and in the f32/TF32 modes, the forward runs the vocabulary-chunked forward and backward it replaces, so those steps are the same arithmetic (bit-identical under `--deterministic` in f32 storage). The row-chunked route rounds the logits to bf16 before the softmax, as PyTorch autocast does; it is deterministic (no atomics, chunks accumulate in order) and runs under `--deterministic` too. `tools/refcheck` at 50M (`--precision bf16 --autocast bf16`): optimizer update error against PyTorch f32 median 1.82e-2, worst 2.81e-2 (main 1.81e-2 / 2.82e-2).
  - Not under `--layerwise-accum`, `--optim-state-offload`, `--grad-integrity`, `--cuda-graphs`, a 16-bit `dtype=` hint, a biased head or a head inside a checkpointed segment; without gradient accumulation (no FASE accumulation buffer) the head keeps its backward. `NSL_LCE_GRAD_IN_FORWARD=0` (compile time) restores the previous lowering bit for bit; `NSL_LCE_ROW_CHUNK` overrides the row chunk.
  - Paired on the production recipes (`precision = "bf16"`, `tools/perfcheck` arm `nsl_bf16s`, interleaved against main 35b087b0): Coder-1B 1.035x [1.035-1.043] tok/s over four rounds, Coder-500M 1.037x [1.032-1.051] over five; allocator peak unchanged (22.82 against 22.85 GiB, 11.56 against 11.57 GiB).

<!-- perf round 2 (2026-11-23): the attention head layout [b, s, h, d] kept from the projections through RoPE and the tensor-core attention, measured with tools/perfcheck against main b551f3e7. -->
- **The attention head layout `[b, s, h, d]` without transpose copies.**
  - The q/k/v projections write `[b, s, h·d]`, and `nsl.nn.gqa`'s head views `x.reshape([b, s, h, d]).transpose(1, 2)` are that buffer read through strides. RoPE now keeps its input's dense layout (a dense-rows KIR kernel moving 16-byte vectors, the same arithmetic bit for bit), the tensor-core attention forward, pre-pass, dQ and dK/dV kernels read and write `[b, s, h, d]` operands (Q, K, V, O, dO, dQ, dK, dV; the same arithmetic at other addresses, so the same bits), and `GroupedQueryAttention.forward` passes V's head view without a contiguous copy. The head views reach the attention, its output goes into the output projection (`out.transpose(1, 2).reshape(..)` is a view), and dO, dQ, dK, dV go back into the projections' GEMMs with no transpose copy. Before, RoPE wrote contiguous `[b, h, s, d]`, V was copied, and the output, dO and each gradient were transposed by copies.
  - Every other path takes the views as before: the previous fused kernels (`NSL_TC_ATTENTION=0`, packed batches, other head dims) and the `@flash_attention` launch copy them contiguous, the decomposed graph and the CPU reference backward (`--deterministic`) read through strides, and tape AD records the copies. `--checkpoint-compress` casts a saved view through a contiguous copy (it asserted a contiguous input, which the head views no longer are).
  - `NSL_ATTN_BSHD=0` makes RoPE write contiguous and the attention copy the views: the previous computation and values. The run prints `[attn-layout]` once for each route that keeps the layout.
  - Trains bit for bit like main on the production flag line: under `--deterministic` and with the tensor-core backward, f32 and bf16 storage, with dropout, under tape AD, with `NSL_TC_ATTENTION=0` and with `NSL_SDPA_GQA_EXPAND=1` (`attn_layout_gate`; a 50M model's 12 updates give byte-identical checkpoints).
  - Measured with rule 4b below, on top of the CTA order below, with `tools/perfcheck` (arm `nsl_bf16s`, 4 interleaved rounds, paired tok/s): Coder-1B 1.046x [1.042-1.050] over the CTA order alone (1.060x [1.048-1.067] over main b551f3e7, 15,546 against 14,705 tok/s), Coder-500M 1.090x [1.089-1.097] (1.108x [1.100-1.120], 28,344 against 25,643 tok/s). The allocator peak is unchanged (22.83 against 22.85 GiB; 11.56 against 11.57 GiB). Per Coder-1B update (nsys), the 21.6 ms of layout copies are gone, RoPE takes 6.1 ms instead of 27.5, casts 26.3 instead of 35.5 (rule 4b), and there are 768 fewer launches; the attention backward takes 4.8 ms more, because the dQ kernel loads its strided Q and dO rows straight from global memory. At Coder-500M the copies' 27.8 ms are gone, RoPE takes 8.3 ms instead of 33.0, casts 14.1 instead of 19.1, and the attention backward 3.3 ms more.

<!-- perf round 2 (2026-11-23): the RoPE adjoint's q/k gradients GEMM-ready in bf16. -->
- **`precision = "bf16"`: the RoPE adjoint writes the q/k gradients in bf16 when only GEMMs read them.**
  - The storage plan (rule 4b) stores a RoPE adjoint's result in bf16 when the adjoint reads a bf16 gradient and every reader of the result, through the head view's adjoint transposes and reshapes, is a GEMM operand. Those readers are the q and k projections' weight-gradient GEMMs and their input-gradient GEMMs (since the change above, accumulations onto the summed gradient), which read bf16 operands. Before, the adjoint wrote f32 and each of those GEMMs rounded it again (or, where the bf16 matmul mode's shape rule declines a small GEMM, ran it on the f32 values).
  - Not bit-identical: the q/k input-gradient GEMMs now run through the dtype-explicit bf16 GEMM on every shape. At 50M under `--deterministic` the losses stay within 1.9e-5 (relative) of the f32 adjoints' over 12 updates. `tools/refcheck/grad_check.py` against PyTorch puts NSL's gradients at a median relative error of 9.07e-3 against f32, worst 1.53e-2 (9.00e-3 and 1.53e-2 before), inside the bf16 criterion.
  - Under `param_dtype = "bf16-split"` those GEMMs read a bf16 gradient, so they take the storage route instead of the eager bf16 mode's per-shape operand choice: `[param-storage]` counts 0 such GEMMs instead of 2 per block.
  - `NSL_ROPE_BWD_BF16=0` at build time keeps the gradients f32.

<!-- perf round 2 (2026-11-23): heaviest-first CTA order for the causal tensor-core attention kernels, measured with tools/perfcheck against main b551f3e7. -->
- **Causal tensor-core attention dispatches its heaviest CTAs first.**
  - The forward, dQ and dK/dV kernels launch with `batch · heads` (dK/dV: `batch · kv_heads`) on the grid's x and the sequence tiles on y, heaviest first, so every row's longest CTA is in the first wave and the shortest fill the end. Before, x ran over tiles and the heavy CTAs of the last rows started last. Each CTA computes exactly what it did, so every output is the same bits. `NSL_TC_ATTN_LPT=0` restores the previous order.
  - It matters most for the grouped dK/dV kernel, whose CTAs walk a whole group of query heads since grouped-query attention stopped expanding K/V. GPU time per call, from CUDA events:
    - Coder-1B (batch 2, 32 heads over 8 key/value heads, seq 2048, head_dim 64): dK/dV 0.674 ms instead of 0.779 (the expanded form took 0.707), forward 0.321 instead of 0.358, dQ 0.499 instead of 0.524.
    - Coder-500M (20 over 10 heads, seq 1024): dK/dV 0.102 ms instead of 0.136, forward 0.057 instead of 0.071, dQ 0.077 instead of 0.088.
  - Measured with `tools/perfcheck` (arm `nsl_bf16s`, paired tok/s against main b551f3e7): Coder-1B 1.011x [1.004-1.016] over 3 rounds (a fourth, whose main run was 11% slow, left out), Coder-500M 1.016x [1.011-1.021] over 4 rounds. The allocator peak is unchanged. Per update (nsys), the attention backward takes 72.1 ms instead of 80.2 at Coder-1B and 38.3 instead of 48.6 at Coder-500M.

<!-- perf round 2 (2026-11-22): residual add + RMSNorm and summed input gradients, measured with tools/perfcheck against main 35b087b0. -->
- **Residual add and RMSNorm in one launch; input-gradient sums by GEMM accumulation.**
  - A pre-norm block's residual add and the RMSNorm of its sum (each block's mid-block add into the MLP norm, each block's output into the next block's attention norm and into the final norm, and the pair CCR recomputes in the backward) run as one KIR kernel that reads the residual and the sublayer output and writes the sum and the normalized value: the RMSNorm kernel's own code with the add as its first loop's prologue, so both outputs are bit-identical to the two launches it replaces, for every f32/bf16 storage mix (`nsl_add_rmsnorm_*`). Grouped at lowering, so checkpointing, the bf16 storage plan and AD see the two ops they saw; under `--weight-stream` a pair across a streamed slice keeps two launches. `NSL_FUSE_ADD_RMSNORM=0` keeps the unfused lowering; `[fuse] add+rmsnorm pairs: N (F forward, B backward)` per train block. Coder-1B: 48 pairs per micro-batch step (32 forward, 16 in the recompute), Coder-500M 72 (48, 24). The backward's residual add was already part of the fused norm backward.
  - A value read by several linear layers (the attention norm's output feeding q, k and v; the MLP norm's feeding gate and up) gets its input gradients summed by the GEMMs themselves: each later term's dgrad GEMM adds the sum so far in its epilogue (beta = 1, out of place) instead of writing its own output for an add kernel. The accumulating GEMM runs the same cublasLt plan as the standalone one (the plan cache keys on shape, not beta), so the f32 accumulator is the same and the epilogue's one rounding of `acc + c` is the add kernel's: bit-identical, also under `--deterministic` (GemmEx, C copied into D first) and for the attention q/k gradients the eager BF16 mode issues. Elsewhere (TF32/f32 products, a shape the GEMM cannot express) it is the unfused GEMM, reduce and add. `NSL_FUSE_DGRAD_ACCUM=0` keeps the unfused form; `[fuse] dgrad accumulations: N` (1B 48, 500M 72: exactly the elementwise sum chains main fused). With `NSL_BF16_LT_COUNTER=1` the exit report counts one-GEMM and decomposed sums (`[dgrad-acc]`) and fused and unfused add+norm launches (`[add-rmsnorm]`).
  - Measured with `tools/perfcheck` on the production flag line with `precision = "bf16"` against main 35b087b0, 8 interleaved rounds: Coder-1B 1.014x tok/s paired median [1.005-1.066] (every round faster), Coder-500M 1.015x [0.978-1.030]; per optimizer update (nsys, 15 updates) the elementwise and norm kernels' GPU time falls from 84.1 to 64.5 ms at 1B and from 74.2 to 60.1 ms at 500M, the input-gradient GEMMs that now read the running sum take 11.8 / 1.4 ms more, with 320 / 960 fewer launches; allocator peak unchanged (22.85 / 11.57 GiB). Each item alone, and either on top of the other, lies within this campaign's ~1% run-to-run noise (first-use GEMM tuning under the 200 W cap). Both are bit-identical to the kill switches under `--deterministic` across the composition matrix (f32 and bf16 storage, dropout, Block/Selective/no checkpointing, CSLA, `--weight-stream`, `--transient-arena`, checkpoint compression and budget, `param_dtype = "bf16-split"`), and `tools/refcheck` at 50M prints the same errors with and without them (gradient median 0.86-1.14e-2 / worst 1.49-1.88e-2 per batch against autocast's 1.88e-2 / 2.62e-2; update 1.82e-2 / 2.82e-2 against 2.70e-2 / 5.14e-2).

<!-- perf round 2 (2026-11-22): the tied embedding's gradient accumulated in place. -->
- **A tied embedding's gradient accumulated in place.** With the token embedding tied to the fused LM head under gradient accumulation (the FASE-Deferred step), the LM head's dW GEMMs add `dW / N` straight into the embedding's accumulation buffer (`beta = 1`) and the embedding backward scatter-adds `dy / N` rows into it (one KIR kernel, `nsl_embedding_bwd_acc_*`): no zero-filled `[V, H]` buffers, no `[V, H]` add, no separate scale-accumulate. Not bit-identical (`m + (dW + dE)/N` becomes `(m + dW/N) + dE/N`, each token's row added into `m`). `--deterministic` and `NSL_EMBEDDING_BWD_CPU=1` keep their scatter (deterministic kernel or host) and add it scaled. Not planned under `--grad-integrity` or `--optim-state-offload`, or when the LM head's backward is not the biasless GEMM route. `NSL_TIED_EMBED_INPLACE=0` (build time) keeps the summed gradient; the compile prints `[tied-embed]` when it applies. Paired on the production recipes (`precision = "bf16"`, `tools/perfcheck` arm `nsl_bf16s`, three rounds, on top of the grouped-K/V change below): Coder-1B 1.013x [1.009-1.014] tok/s and a 0.74 GiB lower allocator peak (22.92 against 23.66 GiB), Coder-500M 1.029x [1.028-1.030] and 0.58 GiB lower (12.30 against 12.88 GiB); the embedding gradient's kernels take 1.4 ms per Coder-1B update instead of 14.1. At 50M under `--deterministic` the losses stay within 2.3e-5 (relative) of the summed gradient's over 12 updates, and `tools/refcheck/optimizer_check.py` measures the same gradient error against PyTorch.

<!-- perf round 2 (2026-11-22): native grouped-query attention in the stdlib. -->
- **Grouped-query attention without expanded K/V.**
  - `scaled_dot_product_attention(q, k, v, ...)` takes K and V with `kv_heads` heads when `kv_heads` divides Q's head count (query head `h` reads key/value head `h / (heads / kv_heads)`), on every path: the tensor-core kernels and the previous GPU backward's grouped kernel read them in place and sum dK/dV over each group in the kernel; the previous fused forward (`NSL_TC_ATTENTION=0`, other head dims), the decomposed chain (source AD's fallback, CPU programs, tape AD) and the `@flash_attention` launch compute on K/V expanded to every query head, and the CPU reference backward (the `--deterministic` route) sums each group's dK/dV with the expansion's adjoint. `nsl.nn.gqa`'s `GroupedQueryAttention.forward` passes K/V grouped instead of expanding them in NSL source. Forward and dQ are the same bits as before on every path, and so are dK/dV except where a kernel sums the group in place: the tensor-core backward sums a group in one f32 accumulator instead of summing per-head results (bf16-rounded under bf16 storage), rounding-level differences that are no less accurate against an f64 reference. `NSL_SDPA_GQA_EXPAND=1` runs those kernels on expanded K/V with the group sum after, the previous computation bit for bit. `scaled_dot_product_attention_packed` and `_masked` still take K/V with Q's head count: the packed builtin, and the masked one under tape AD, refuse grouped K/V with a message (the masked one under source AD stops in its first matmul, as before); the stdlib's packed and masked forwards keep expanding.
  - Paired on the production recipes (`precision = "bf16"`, `tools/perfcheck` arm `nsl_bf16s`, three rounds): Coder-1B 1.020x [1.013-1.021] tok/s, Coder-500M 1.037x [1.037-1.037], allocator peak unchanged. Per Coder-1B update the layout copies take 9.0 ms less, the casts 7.1 ms less and the memsets 5.6 ms less (the expansion and its adjoint's group sum), with 640 fewer launches; the tensor-core dK/dV kernel, now one CTA per key/value head instead of one per query head, takes 2.8 ms more.

<!-- perf round 2 (2026-11-22): SwiGLU fusion, measured with tools/perfcheck against main bc543f71. -->
- **SwiGLU fusion.**
  - Source AD fuses `silu(g) * u` into one `swiglu` op before checkpointing plans the step: one KIR kernel forward (reads `g` and `u`, writes `silu(g)·u`; `silu(g)` is never stored), and one backward launch that reads the upstream gradient, `g` and `u` and writes both input gradients. Under `--checkpoint-blocks` the same launch also writes the forward value the down projection's weight gradient reads, so checkpointing no longer recomputes `silu(g)` and `silu(g)·u` with forward launches (the value is read through a shape stub). Per Coder-1B layer and micro-batch the SwiGLU work goes from six launches and 17 passes over the `[tokens, d_ff]` activation to two launches and 9 passes, the kernels torch.compile generates for it (measured on `[4096, 8192]` bf16: GPU time forward 264 us, backward 550 us, against torch.compile's 263 and 546 us). Measured with `tools/perfcheck` on the production flag line with `precision = "bf16"` against main, 8 interleaved rounds: Coder-1B 1.038x tok/s paired [0.941-1.049] (1.034-1.049 in the four rounds without other workers compiling; against the kill switch in the same binary 1.047x), Coder-500M 1.036x [1.026-1.057]; the SwiGLU kernel time per optimizer update falls from 109.8 to 55.9 ms at 1B and from 52.3 to 18.6 ms at 500M (nsys), 256 / 768 fewer launches; peak memory unchanged. With f32 storage the kernels compute the unfused launches' values bit for bit; with `precision = "bf16"` they skip one rounding of `silu(g)` to bf16 (about a quarter of the elements of `silu(g)·u` and of the up gradient move by one bf16 ulp), `NSL_SWIGLU_ROUND_SILU=1` reinstates it (then bit-identical to the unfused program). `tools/refcheck` at 50M (`--precision bf16 --autocast bf16`) passes as before: gradient error against PyTorch f32 median 0.86-1.14e-2, worst 1.49-1.88e-2 per batch (unfused 0.87-1.10e-2 / 1.54-1.95e-2; autocast bound 1.87e-2 / 2.62e-2), optimizer update 1.82e-2 / 2.82e-2 (unfused 1.82e-2 / 2.86e-2). `NSL_FUSE_SWIGLU=0` restores the unfused lowering (`fwd`: forward fusion only); grad blocks fuse too (certified against f64 central differences, `swiglu`, `swiglu_row`). Prints `[fuse] swiglu forward: N` and `[fuse] swiglu recompute folded into the backward: N`.
  - The bf16 storage plan decided a gradient's storage from a recompute clone before visiting it when checkpointing spliced the clone after the GEMM producing that gradient: in such a block the down projection's dgrad and the whole MLP backward ran f32. Clones and shape stubs now stand for their originals. The production recipes were not affected (their clone groups are spliced first).

<!-- bf16 parameter storage, first half (2026-11-20/21): design srbf16-design.md steps 0-2 and its fallback F (the split master), before stochastic rounding. -->
- **bf16 parameter storage.**
  - `train(..., precision = "bf16", param_dtype = "bf16-split")` stores the weight matrices the step's GEMMs read as bf16 tensors, so the weight-cast cache holds no bf16 image of them, and keeps the low 16 bits of each f32 master in optimizer state. The parameter is the master's top half rounded to nearest with a tie toward the truncation; the fused multi-tensor AdamW step reassembles the exact f32 master, takes today's f32 update and splits the result again, so the masters follow f32 parameters' arithmetic and the GEMMs read the master's RNE image except at a tie with an odd truncation (2^-17 of bit patterns), where they read the truncation. The embedding, norm gains and every parameter read by anything other than a GEMM stay f32. Checkpoints, `model_save` and `--monitor`'s weight norms read the exact f32 masters (a checkpoint is an f32 run's `.nslm`), and the parameters are f32 again after the train block. Inside it the stored matrices are bf16 tensors: a callback that references the model (by name anywhere in its body, or through a model-typed alias) is a compile error except for `model_save` of the model, and a host read of a stored matrix through a tensor alias the compiler cannot see stops the run when it is read. Tied weights (one tensor at two parameter names) stop the run at its first step, saying to untie them or drop `param_dtype=`. Measured with `tools/perfcheck` on the production flag line against `precision = "bf16"`: Coder-1B allocator peak 21.84 against 23.66 GiB (-1.81 GiB; driver peak -1.68 GiB) at a paired 1.002x tok/s [0.998-1.019], Coder-500M 12.04 against 12.88 GiB (-0.84; driver -1.19) at 1.001x [1.000-1.017], three interleaved rounds. At 50M over 52 deterministic updates (accumulation 4, clipping, weight decay, warmup-cosine) the initial images differ from f32 parameters' at 179 of 23.6M matrix elements, all odd ties, and from there the losses stay within 5.6e-5 relative and the cumulative update within 0.26% (relative L2) at update 50. Those ties are the only cause: the test mode that keeps the whole f32 master with an RNE image trains byte-identically to f32 parameters, and with the split's tie rule byte-identically to the split, so every later difference is the 179 ties propagated through the gradients; `tools/refcheck` optimizer_check passes (per-parameter update error against PyTorch f32 median 1.82e-2, worst 2.83e-2, against today's 1.83e-2 / 2.84e-2 and autocast's 2.69e-2 / 5.14e-2). It requires `precision = "bf16"` and the fused multi-tensor AdamW/Adam step with gradient accumulation, and is a compile error with `--optim-state-offload`, `--zero-stage`, more than one device, `--training-reference`, `--param-dtype bf16-sr`, a per-layer FASE mode table (`NSL_FASE_FUSED_OVERRIDE`, WGGO), `NSL_FASE_FUSED_STEP=0`, `NSL_FASE_MULTI_STEP=0`, `@pipeline`, on a nested train block, and on a step with no parameter that only GEMMs read. It prints `[param-storage] N of M parameters stored bf16-split` and adds `pdt=bf16split` to the execution fingerprint: a resume across parameter storages is refused. `param_dtype = "bf16-sr"` is reserved for the stochastic-rounding mode. A GEMM whose only bf16 operand is a stored parameter (the attention q/k input gradients) keeps the bf16 matmul mode's per-shape operand rule, reading the exact f32 master where that rule chooses f32.
  - KIR: the fused multi-tensor AdamW kernel as a family over the parameter's storage (f32; bf16 with the f32 master in optimizer state; bf16 with the master's low half; bf16 with stochastic rounding, keyed by a hash of seed and step), each with an f32 or bf16 first moment and today's clip fold and gradient zeroing, and split/join conversion kernels. The existing f32 optimizer kernels are pinned in `crates/nsl-kir/tests/golden_f32` and print the same bytes.
  - `tools/perfcheck` arm `nsl_bf16split` (and `nsl_bf16master`, the test-only mode that keeps the f32 master whole, which `param_dtype = "bf16-master"` builds under `NSL_PARAM_DTYPE_TEST_MODES=1`); `tools/refcheck/optimizer_check.py --param-dtype`.

<!-- bf16 activation storage (2026-11-15/16): the MLP half, then the attention half, the rope builtin and the LM head's single rounding. -->
- **bf16 activation storage.**
  - `train(..., precision = "bf16")` stores activations and their gradients in bf16 where PyTorch autocast does, computing in f32 inside every kernel with one rounding (to nearest even) on store; parameters, weight gradients, optimizer state, the residual stream and the gradient summed from several GEMMs stay f32. This first slice stores the SwiGLU MLP half of each pre-norm block (norm output, gate, up, silu, silu·up, down output and their gradients), decided by a compile-time storage plan over the source-AD step. Measured with `tools/perfcheck` against the bf16 matmul mode (`NSL_MATMUL_BF16=1`): Coder-1B 1.195x tok/s [1.187-1.198] with a 2.0 GiB lower allocator peak, Coder-500M 1.175x [1.106-1.225] and 0.54 GiB lower. At 50M its gradients are within PyTorch autocast's distance of f32 (about a third of it), and over 5 seeds and 1,000 updates its held-out loss matches the autocast twin (+0.006, 2 SE 0.030). It sets the bf16 matmul mode, adds `act=bf16` to the execution fingerprint and prints `activation storage: bf16`; it requires `--source-ad`, and is a compile error with a disagreeing `--matmul-mode`, `NSL_MATMUL_BF16=0`, `--cuda-graphs`, `--layerwise-accum`, `--weight-stream`, `--param-dtype bf16-sr`, `--checkpoint-compress`, `--transient-arena`, `--cpdt full`, a WGGO moment plan, `@pipeline`, a module with a `@flash_attention` context (whose attention cannot read bf16 operands), and on a step with neither a SwiGLU MLP half nor an attention half to store. The production recipes do not use it yet.
  - `precision = "bf16"` also stores the attention half of each pre-norm block: the attention norm output, q/k/v, the RoPE result, the GQA head copies, the attention output, the output projection and their gradients (dO/dQ/dK/dV); the RoPE intermediates, the q/k/v gradients after the RoPE backward and the logsumexp stay f32. The tensor-core attention reads and writes bf16 (its bf16-I/O results are the RNE rounding of the f32-I/O kernels' on the same inputs, bit for bit), and `contiguous` copies bf16 in place. Paired over the MLP-only slice: Coder-1B 1.054x [1.051-1.106] tok/s with a 0.87 GiB lower allocator peak, Coder-500M 1.080x [1.055-1.084] and 0.28 GiB lower (behind the recipe's dropout the output projection stays f32). At 50M NSL's gradient error against f32 is about 60% of autocast's, at 500M close to autocast's.
  - `rope(x, cos, sin)`: rotary position embedding as one builtin with its own source-AD adjoint, one KIR kernel reading `x` through its strides and the `[seq, dim]` tables directly (explicit `mul.rn`/`add.rn`, so its results are bit-identical to the expression it replaces). The stdlib `RotaryEmbedding.forward` calls it; the packed `forward_with_positions` path is unchanged. The adjoint produces no gradient for the tables, so source AD refuses a call whose table is computed from a trainable parameter. Paired over the decomposed expression on the TF32 path: Coder-1B 1.045x, Coder-500M 1.052x. Under `precision = "bf16"` it removes the last f32 fallback in the attention half: 1.061x then 1.044x (index arithmetic in 32 bits) at 1B, 1.044x then 1.082x at 500M.
  - The fused LM head under bf16 GEMMs (the bf16 matmul mode and `precision = "bf16"`) rounds `x` to bf16 once per call, takes the weight from the cached bf16 image and rounds each chunk's dlogits once for both of its GEMMs, instead of once per chunk GEMM: 36 fewer casts of `x` and 24 of dlogits per Coder-1B micro-batch, 1.008x at 1B and 1.009x at 500M. Each of the head's three GEMMs is gated on its own size, and the logits GEMM's gate is the same in the forward and the backward, so the backward recomputes exactly the forward's logits.
  - Together, against the bf16 matmul mode before this work (`perf/round-1`; medians from separate `tools/perfcheck` campaigns, not a paired ratio): Coder-1B 13,466 tok/s against about 9,580 and a 2.87 GiB lower allocator peak (23.66 against 26.53 GiB); Coder-500M 22,331 against about 15,546 and 0.82 GiB lower (12.88 against 13.70 GiB).
  - Storage-generic KIR kernels (elementwise, unary, SwiGLU gate backward, rotate_half, RMSNorm forward) taking f32 or bf16 per operand, and GEMMs on bf16 operands with a bf16 or f32 output (the fused weight gradient accumulates bf16 activations into f32). The f32 instantiations print the same PTX as before.
  - `tools/perfcheck` arm `nsl_bf16s`; `tools/refcheck` `--precision bf16`, `--autocast bf16` (the PyTorch twin under `torch.autocast`) and `--batches`.

<!-- perf round 1 (2026-11-15): host stalls, GEMM selection and tensor-core attention, measured with tools/perfcheck against main and PyTorch. -->
- **Memory.**
  - Source-AD dropout keeps a 32-byte key instead of its mask. The GPU dropout draws from a counter hash, so the forward keeps the launch's counter base (with the threshold, scale and length) and the backward redraws each keep bit and computes `(dy * m) * 1/(1-p)` with the stored-mask backward's two multiplies; the forward output, the RNG stream (and the counter a checkpoint saves) and every gradient are bit-identical to the stored mask's, so the execution fingerprint is unchanged and checkpoints resume across the change. CCR never replays the draw; the output is freed after its block when the backward reads only its shape (`--checkpoint-selective`) and recomputed from the key when it is read (full block recompute, `--layerwise-accum`). Measured with `tools/perfcheck`: Coder-500M production line 12.88 to 12.18 GiB allocator peak at 1.011x tok/s; Coder-500M `--layerwise-accum` 18.19 to 10.71 GiB (the 7.5 GB of buffered dropout state) at 1.008x; full block recompute 10.66 to 9.72 GiB at 0.992x (it recomputes the output projection to replay the attention dropout); Coder-1B with dropout 0.1 25.41 to 23.91 GiB at 1.010x (the 1B recipe has no dropout and is unchanged). At Coder-50M under `--deterministic` the losses and saved models are byte-identical to main's on the production flags, full block recompute, `--layerwise-accum` and `precision = "bf16"`. `NSL_DROPOUT_REGEN=0` at build time stores the mask; the build log's `[dropout]` line says what each dropout keeps. Tape AD and CPU runs keep the mask. Write-up: `models/benchmarks/DROPOUT_STORAGE_2026_11.md`; `tools/perfcheck` arm suffix `_drop01` (the model's dropout set to 0.1).
  - `Adam(...)` / `AdamW(...)` take `first_moment_dtype = "bf16"`: the first moment is stored in bf16 (rounded to nearest even on store, f32 arithmetic inside the fused AdamW step); the second moment, master weights and gradients stay f32. At Coder-1B it saves 2.00 GiB (driver peak 27.79 to 25.79 GiB in the bf16 recipe posture) at unchanged speed (paired 1.004); at Coder-500M 0.96 GiB. At 50M, held-out loss after 2,000 updates against f32 moments over 5 seeds: paired mean difference +0.008, within the pre-registered criterion. Checkpoints record the moment dtype and the execution fingerprint gains `m1=bf16`; resuming with the other dtype is refused. It requires the fused AdamW step and is a compile error with offload, layerwise accumulation, ZeRO, `bf16-sr` parameters, WGGO/CPDT moment plans, `@pipeline` and `--training-reference`.
  - `models/benchmarks/MEMORY_OPTIONS_2026_11.md`: every memory option measured on the Coder-500M and Coder-1B recipes (peak memory, paired speed, numerics), with a verdict per option and the defects found.
  - `tools/perfcheck`: arms for each memory option on the production flags (`MEMORY_ARMS`, with control arms where an option refuses a production flag) and for optimizer arguments (`OPTIM_ARMS`; the AdamW arguments are part of the build key).
  - A compile-time warning for `--zero-stage` with one device: it shards nothing.
- **Training speed.**
  - Tensor-core flash attention, forward and backward, built with KIR (`mma.sync` m16n8k16, f16 operands rounded to nearest, f32 accumulation): it serves unpacked `scaled_dot_product_attention` at head dims 64 and 128 on GPUs of compute capability 8.0 and up, at sequence lengths that are not a multiple of the tile as well as those that are, reading grouped K/V in place. At the Coder-1B shape a forward takes 0.42 ms and a backward 1.4 ms per call, against 1.76 and 8.6 ms before. `NSL_TC_ATTENTION=0` restores the previous kernels. Packed batches and other head dims keep the previous kernels. Write-up: `models/benchmarks/ATTENTION_TC_2026_11.md`.
  - TF32 GEMMs of at least 2^28 multiply-adds run through cublasLt with the kernel chosen per shape on first use by timing the heuristic's candidates and an enumerated set of configurations; cuBLAS's own heuristic picked 64x64-tile kernels for this card. bf16-storage GEMMs are timed the same way over a whitelist of five large tiles (first-use tuning at 1B: 11 s before, 1 s now). At most 128 shapes per process. Off under `--deterministic`, `--cuda-graphs` and `--no-bf16-lt-tune`.
  - `tools/perfcheck`: `--toolchain NAME=DIR` with `<arm>@NAME` times two compilers in the same rounds, `pairs` reports paired ratios, and `nsl_*_oldattn` arms run the same binary under `NSL_TC_ATTENTION=0`.
  - KIR: `CvtPack` packs two f32 into an f16x2 or bf16x2 fragment; an integer atomic max.

<!-- open-defects (2026-11-13/14): the Part 5 open lists of the fifteen research errata, worked through per subsystem. Each entry below is grouped by area. -->
- **CEP.**
  - CEP reads `.nslm` checkpoints and both layer-name spellings (`blocks[0].x`, `blocks.0.x`), and `--cep-emit-weights` writes `.nslm` that `model_load` accepts in the emitted source.
  - `--cep-joint` honours `--cep-emit-source`, shortening the block array for dropped layers.
- **CFIE.**
  - Tests: `cfie_sampling_distribution.rs`, `sampling_distribution_gate.rs`, GPU distribution and plain-equality tests in `cfie_speculative_generate_gpu_e2e.rs`.
- **WGGO, CPDT and the CSHA planner.**
  - `--cpdt-memory-budget <GiB>` sets the per-GPU budget CPDT's ZeRO search plans against (default 80); `--cpdt-report` prints it.
  - `--cpdt-prune-experts` opts in to slicing low-norm MoE experts under `--cpdt full --weights`.
  - The WGGO report prints the layer shapes it planned on, read from the model.
- **WRGA adapters and `-w`.**
  - `@adapter` works on a weight of any 2-D shape, on `x @ self.w.transpose(0, 1)` (the stdlib `Linear`), and on a model imported from another module.
  - `model_save` writes a model's adapter tensors after its parameters and `model_load` reads them back; a base-only file loads into a model with adapters and leaves the adapters as constructed.
  - `@wrga(budget=N)` is a compile-time cap on the parameters held by the declared adapters.
  - `@wrga(target=…)` accepts a string or identifier and selects the GPU of the WRGA report; names match without regard to punctuation (`rtx5070ti`).
  - `nsl check --wrga-analyze|--wrga-compare` honour `--weights`; the report gains a "Spectral analysis" line when a checkpoint weight matches a site.
  - The synthesized IA³ kernel is registered and launched when the fused path is opted in.
  - a program built with `-w` checks at startup the SHA-256 of every weights-file tensor its code was specialised on, and refuses to run if one changed, naming the file and the parameter. New execution-fingerprint key `wspec`.
- **CCR checkpointing.**
  - `crates/nsl-cli/tests/ccr_reference_gradient_gate.rs`: checkpointed training compared with PyTorch float64 values on CPU and GPU.
  - `ccr_budget_gate.rs` and `nsl-runtime/tests/ccr_compress_dtype_refusal.rs`.
  - Static tensor sizes for the CCR planner are propagated from shape annotations, model fields and a DataLoader with literal `batch_size`/`seq_len` and `drop_last=true`.
- **Accumulation (FASE), packing (PCA) and data loading.**
  - `NSL_FASE_FLUSH_TAIL=0` (compile time, recorded in the execution fingerprint when off): a run that ends inside an accumulation window drops its pending micro-batches, with a warning, instead of stepping on them. For comparing the interleaved schedule with `--layerwise-accum`.
  - `tools/hfcorpus/make_mix.py --placement token`; the placement is recorded in the mixture's manifest.
  - `tools/hfcorpus/decontaminate.py` reports, per benchmark, how many problems and reference solutions its line rule cannot detect (`coverage`).
  - `tools/hfcorpus/test_hfcorpus.py`.
- **Distillation and source AD.**
  - Source AD inlines undecorated free functions (module-local and imported, including the standard library) into `grad`, `train` and `distill` blocks; functions it cannot inline are named with the reason before the tape fallback.
  - `fused_kl_ce(...)` runs as the standard-library composite in a distill block wherever the fused kernel does not apply (no enabled decorator, `--target cpu`, `--training-reference`).
  - Distillation teachers are evaluated: `dropout` is the identity and `is_training()` is false inside methods called on the teacher.
- **CSHA attention kernels.**
  - `crates/nsl-codegen/tests/csha_f64_reference.rs`: f64 reference for the fused attention backward, pinned to PyTorch; `tools/refcheck/csha_backward_literals.py` and `tools/refcheck/csha_toy_literals.py` print the literals.
  - GPU gates: `csha_cuda_training_config.rs`, `tier_b2_backward_f64_gate.rs`, `crates/nsl-cli/tests/csha_toy_pretrain_gate.rs`.

- **Errata for the fifteen research proposals in `docs/research/`.** Each
  proposal PDF (CCR, CEP, CESH, CFA, CFIE, CFTP, CGAC, CIDP, CKVQ, CPDT,
  CPKD, CSHA, CSS, WGGO, WRGA) now has an `-errata.md` beside it, from a
  November 2026 review of the proposal against its own arithmetic, the
  literature and the code. Each file lists the proposal's errors with what
  is true instead, what later work supersedes, what the code actually
  implements, and the implementation defects the review found, split into
  fixed and still open. The WGGO errata that already existed keeps its
  entries E1 to E3 and gains the rest. Five of the proposals (CESH, CFA,
  CGAC, CIDP, CSS) and CKVQ have no implementation; the Glossary described
  several of them as existing machinery, and three under the wrong title,
  and now says what they are.

- **`tools/refcheck`: NSL against PyTorch.** A PyTorch twin of `NSLCoder`
  that loads an `.nslm`, and three checks built on it: per-parameter
  gradients (`grad_check.py`), AdamW updates and the learning rate applied
  per micro-batch (`optimizer_check.py`), and a reference training run
  (`train_ref.py`). Each passes its trailing flags to `nsl run`, so a
  recipe's flag set is checked as it is run. Every other training gate
  compares NSL with NSL; this is what found the attention-gradient and
  schedule defects listed under Fixed.
- **A GPU checkpoint-resume gate** (`train_checkpoint_resume_gpu.rs`,
  roadmap item 4 audit). No gate had resumed a GPU training run before.
  The branch of `checkpoint_load` that copies the AdamW moments into device
  tensors never ran in one. The CPU gate's fixtures have a single parameter.
  - **Setup.**
    - It trains the posture-certificate model (the 1B structure at toy
      scale) with the 1B recipe's AdamW, four distinct micro-batches per
      step, and a DataLoader.
    - A control trains 5 steps. A second run trains the same 5 steps and
      saves at step 3, which is its only save.
    - A new process resumes from that save. It must print the
      `[checkpoint] resumed:` witness and continue the step labels from 13.
    - Its losses for micro-batches 13 to 20, and its final parameters, are
      compared with the control's.
  - **Bit-exact tier.** This tier runs under `--deterministic`, where two
    uninterrupted runs measured bit-identical. Every loss byte and every
    parameter bit must match. It covers the canonical posture, the chain
    posture, and the exact canonical 1B recipe with `--param-dtype bf16-sr`.
  - **Production-kernel tier.** Without `--deterministic`, two
    uninterrupted runs differ by up to 1.0e-4 in loss and 2.9e-4 in
    parameters, relative to the run's update. The bounds are ten times
    that.
  - **Mutation-checked on the GPU.** Each of these mutants fails all five
    gates:
    - Skipping the device-moment restore: parameter gap 0.355.
    - Restoring the step counter one optimizer step late: 2.2e-2. Only
      AdamW's bias correction changes.
    - Restoring the step counter one micro-batch late, or re-zeroing it.
    - A `checkpoint_load` that does not arm the resume. Its final
      parameters equal the control's, so only the witness and the loss
      stream catch it.
  - **No resume bug found.** The resume was exact on every posture.

- **Toolchain pinning** (NSL V2 plan, Phase 0 item 0.1). Production coder
  runs stay on a long-term-support toolchain while the V2 redesign lands on
  `main`.
  - **Channels.** Every build belongs to a toolchain channel: `dev` on
    `main`, `0.10-lts` on `release/0.10-lts`. `nsl --version` prints it, as
    in `nsl 0.10.0 (toolchain channel dev)`.
  - **Pins.** A model directory's `nsl-toolchain.toml` (`[toolchain]
    channel = "0.10-lts"`) pins every `nsl run` / `nsl build` of a file in
    or below it. `models/coder500m`, `coder1b`, `coder7b` and `coder-rl` are
    pinned. `coder50m` is not, because the V2 parity gate runs it on the dev
    toolchain.
  - **Mismatches.** A toolchain of another channel hands the invocation over,
    with the same arguments, to `~/.nsl/toolchains/<channel>/bin/nsl`. If
    that is not installed, it refuses and says how to install it.
    `--ignore-toolchain-pin` runs on the invoked toolchain anyway. A
    malformed pin file is an error, with or without the flag.
  - **Installing.** `scripts/install-toolchain.sh <channel> <git-ref>` builds
    a ref (`--profile dist`, default features `cuda`) in a temporary worktree.
    It installs the release layout only if the build reports the requested
    channel and can compile a program against its own stdlib and runtime.
  - **Gates.** `toolchain::tests` and `tests/toolchain_pin.rs`. The latter
    drives the binary through refusal, override, malformed pins and
    `--version`, and on unix through a real handover to a stub toolchain.
    The gates that build the pinned production recipes pass
    `--ignore-toolchain-pin`.

- **Tape-AD backward certification inventory (NSL V2 item 0.4) and 103 new
  certificates.** `nsl_runtime::autodiff::tape_cert_status` gives every
  `TapeOp` a status with no wildcard arm: 22 `Certified`, 20 `Defective`
  (certified, plus ratcheted known failures), `Uncertified` (`Fp8MatMul`:
  its backward rounds to E5M2 by design, so no finite difference over random
  operands applies; an E5M2-exact analytic gate in `fp8.rs` holds its
  wiring),
  `GpuOnly` (`FlashAttention`) and `Unreachable` (`Checkpoint`: nothing
  calls `nsl_checkpoint_record`, and its backward arm is a no-op). The
  certificates are rows of `source_ad_rule_cert.rs`, and every claim is
  checked there: a named certificate exists, passes in tape mode, and its
  tape run RECORDS the op, read from the tape's own record trace
  (`NSL_DEBUG_MEM_TRACE=1` now prints every variant's name).
  - **Tape-only ops get finite-difference certificates** (source AD has no
    extraction for them, so their source runs are a ratcheted fall back that
    must stay a fall back): `.to(f64)` casts, `reduce_max`, `.slice` /
    `tensor_slice`, `stack`, `bias_add` (the stdlib `Linear`'s bias),
    `maxpool2d` (overlapping and padded windows) and dropout, whose mask is
    fixed by `manual_seed` and supplied by a same-seed draw the oracle
    checks (0 or 1/(1-p), both present).
  - **Layout is an axis.** Every base certificate hands its op contiguous
    tensors. 82 variants transpose the op's output before the loss
    (`_vgrad`: the backward receives a strided gradient view) or feed
    strided inputs (`_vin`). They found 32 tape failures across 20 ops,
    ratcheted at first and since fixed (see Fixed, "CPU ops honour
    strides"):
    - CPU backward helpers that read the upstream gradient's storage
      linearly: ReLU, GELU, SiLU, Clamp, Sigmoid, Tanh, Softmax,
      LogSoftmax, LayerNorm, RMSNorm, Embedding (dW), Conv2d, keepdim
      Sum/Mean/ReduceMax, Slice, BiasAdd (db), MaxPool2d, Dropout, and
      Unsqueeze (`reshape_to_shape` memcpys a view's raw storage).
    - Backward helpers that read a strided SAVED input linearly: ReLU,
      GELU, SiLU, Clamp, LayerNorm, RMSNorm.
    - CPU forwards that ignore input strides (wrong outputs in both AD
      modes where shared): `bias_add`, dropout, `maxpool2d`, `conv2d`,
      `embedding_lookup`. Source AD's conv2d backward also fails `_vgrad`:
      it wraps the same `conv2d_backward`.
  - **A contiguous-layout bug too:** `reduce_max(x, dim, keepdim=1)` over a
    non-last dim sends the whole gradient to the last dim's first slot
    (`scatter_grad_to_argmax` misaligns its index counter).
  - The ratchet now holds a known fall back to being a fall back, so a
    source-AD rule added later cannot hide a wrong gradient behind it. A
    certificate that fails in every mode is a defect probe: only a
    `Defective` status may name it, and a fix flips it into `certified`.

- **The parameter-coverage gate** (`param_coverage_gate.rs`, NSL V2 plan
  item 0.4). CI now fails when training leaves any trainable tensor of a
  model untouched, or moves one it must not, in either AD mode. Until now
  every check took its expected set from the enumeration that builds the
  optimizer's parameter list, so a tensor missing from the list was
  invisible. That is how #806's LoRA adapters went untrained:
  `--grad-integrity` counts the list, and source AD zero-fills a missing
  gradient and reports it only in a WARN line. The 1B posture certificate
  checks the right thing, but on the GPU only, and it cannot see adapters.
  - **Expected set.** It comes from the fixture's declarations as the
    semantic analysis records them (`nsl_cli::loader`), walked by the test:
    - model fields, sub-models and `[Model; N]` arrays;
    - one set of adapter tensors per instance of each `@adapter` target;
    - `@freeze` on a model definition and on the binding.
  - **Non-trainable state.** `Buffer<...>` fields (spec/02), plus the
    `_`-prefix and `inv_freq` convention.
  - **Observations.** `model_save` before and after training gives the
    struct fields, and the fixture's printed side-table tensors give the
    adapters (`print` writes an f32 exactly). Both must match the expected
    names exactly.
  - **Fixture.** `fixtures/param_coverage.nsl` holds a tied field, a nested
    sub-model and a `[Blk; 2]` array. It has a frozen model and a frozen
    field, and three kinds of non-trainable state. It carries LoRA, IA3 and
    GatedLoRA adapters, including LoRA on an array layer and on a frozen
    weight.
  - **Checks.** It trains three plain-SGD steps under the tape and under
    `--source-ad`. Every element of every trainable tensor must move, and
    every frozen and non-trainable tensor must stay bit-identical. The two
    modes must also agree on the trained values; they are bit-identical
    today.
  - **Mutation-checked.** Each of these fails the gate: adapters dropped
    from the enumeration (the #806 mechanism), source AD discarding adapter
    gradients, the last `[Blk; N]` element dropped, sub-model fields
    dropped from the parameter list, `@freeze` made ineffective, and source
    AD's freeze filter reaching a frozen model's adapters.
  - **Ratchet.** It first listed a `Buffer<...>` field as a known defect
    (it trained in both modes); the field-kind fix under **Fixed** delisted
    it, and it must now stay bit-identical.

- **The 1B-posture certificate** (`posture_certificate_gpu.rs`, roadmap item
  4). Before this, every GPU training gate compared two GPU arms with each
  other, mostly under AdamW, so a shared or scale-only bug cancelled. None
  held the 1B flag line to an independent reference.
  - **Setup.**
    - `fixtures/posture_lm.nsl` is NSL-Coder-1B's module structure at toy
      scale: GQA with RoPE, SwiGLU, RMSNorm and a tied head.
    - It trains with SGD, four micro-batches of distinct data per step, and
      a clip threshold calibrated to fire on some steps and not others.
    - It runs under both production postures, canonical
      (`--layerwise-accum --weight-stream`) and chain (`--checkpoint-selective
      --fuse-wgrad-accum`), against a CPU `--training-reference` run on the
      tape.
  - **Exact-attention tier.** The f16-operand flash kernels are swapped for
    exact ones, and every other production transformation must match the
    reference to about 1e-5 (bound 3e-4). A flag bisection found that the
    fused LM head, fused RMSNorm backward, fused wgrad accumulation,
    checkpointing and selective recompute each add no measurable error.
  - **Fused-attention tier.** The production kernels must stay within the
    f16-operand bound (measured about 2e-3, bound 5e-3).
  - **Accumulation identity.** A step over 4×2 sequences must equal one
    over 2×4. The reference shares the FASE recipe with the GPU arm, so only
    an identity can see a wrong 1/N.
  - **Trainable set.** Every trainable field updates in both arms (the #806
    class), and no configuration field moves.
  - **Mutation-checked.** A GPU clip norm that sums one partial per tensor
    fails the exact tier (3.8e-3 against a 1e-5 bound). Dropping the 1/N
    fails the identity.

- **Source-AD rule certification (`source_ad_rule_cert.rs`) and a coverage
  gate.** Each of 60 certificates spells one primitive as NSL source, takes
  `grad` of `sum(EXPR * r)` for a random `r`, and holds the forward loss and
  the RAW gradients to an f64 central-difference oracle, under both the tape
  and `--source-ad`. A source run must also prove it engaged (one
  `Using source-to-source AD` per block, no fallback line). No optimizer is
  involved, so a gradient-scale bug cannot hide behind AdamW. Shape variants
  cover broadcasting (row, column, scalar, numerator), batched matmul in
  each direction, reductions and softmax over a non-last dim, and
  non-default eps/scale/causal arguments.

  The first run found 20 source-AD failures, now a RATCHET (`known` per
  certificate: a listed failure must keep failing, so a fix must delist it).
  The tape passes all 60.
  - **Wrong gradient:**
    - `abs` has the wrong sign where x < 0.
    - `tensor_cos`/`tensor_sin` use an identity rule.
    - Softmax/log-softmax over dim 0 reduce along the last dim.
    - `layernorm` gets dx wrong and leaves db at the broadcast shape.
    - The mse/l1 target gets no gradient.
    - `tensor_cat` operands get none either.
  - **Wrong shape:** `matmul([3,4], [2,4,3])` returns da with the batch dim
    left in.
  - **Wrong forward:** the extractor maps `clamp` to infinite bounds, `sum`/
    `mean` with a dim to a full reduction, and layernorm/rmsnorm to eps 1e-5
    whatever the argument.
  - **Crash:** `gather` reads its dim literal as the index tensor. An SDPA
    grad block panics Cranelift ("block3 is not filled").

  Coverage: `ad_rules::ad_cert_status` gives every `PrimalOp` a status
  (certified by named certificates, not differentiable, adjoint-only,
  unreachable, or uncertified with what exists instead) with no wildcard
  arm, so a new op does not compile without one. Unit tests tie the statuses
  to the rules that exist (a rule added to an op re-opens its status) and
  hold the inventory to the enum's source. `RULED_PASSTHROUGHS` now gates
  the passthrough rules, so a new passthrough rule cannot fire unlisted. The
  CLI test holds the certificate names on both sides to each other.

- **WGGO layer prune is reachable: whole-block chain-collapse, plus
  `--wggo-prune-layers` and `--wggo-layer-prune-fraction` to request it.**
  Until now no program could prune a layer, and nothing said so:
  - the Level-1 DP offers `Prune` only below an importance floor, and
    production planning never fills per-layer importance (every layer reads
    1.0). The existing `--wggo-prune-fraction` drives per-HEAD scores only;
  - every layer WGGO's graph names is a whole block (`blocks.N`), which
    `wggo_prune` refused outright (`WholeBlockUnsupported`, spec §3.6);
  - its parameter matcher looked for `blocks.0.`, while source AD names
    every model field with its variable (`m.blocks.0.wq`), so even a
    sub-block prune would have found an empty closure.

  What changed:
  - **v2 chain-collapse** (`wggo_prune.rs`). A `LayerRole::Block` layer's
    residual Adds must form ONE chain `h0 -> Add(h0, out1)=h1 -> ... -> hk`.
    Each intermediate `h_i` may be read only by the block's own ops and the
    next Add (an outside reader is a skip connection), and each `out_i` only
    by its own Add. The closure and every chain Add are deleted and `hk` is
    aliased to `h0`; a violation refuses with the new three-part
    `BrokenResidualChain` (`OverrideRejectReason::PruneBrokenResidualChain`).
  - **Adjacent prunes** (`blocks.1,blocks.2`, or one block's `.attn` and
    `.ffn`) share a stream value that both rewrites were validated against.
    The commit now resolves it through the earlier collapse; the v1 commit
    repointed the second layer's readers at the VarId the first one had
    deleted. A post-commit assert refuses any surviving read of a pruned
    value, and `ops_deleted` now counts what actually left the list.
  - **Prefix matching:** a parameter belongs to layer `L` when its name
    starts with `L.` directly or after the model variable. Only one
    component is stripped: `m.encoder.blocks.0.w` does not match `blocks.0`.
  - **`--wggo-prune-layers blocks.1,blocks.3`** (`nsl build` and `nsl run`)
    forces `Prune` for the named layers through a new
    `DpConfig::forced_prune` set. `importance.per_layer` stays empty, so a
    build without the flags plans byte-identically. An unknown name, or a
    layer with no residual identity (`other`, an embedding), is a hard
    error listing the graph's layers.
  - **`--wggo-layer-prune-fraction F`** prunes the `floor(F x n)`
    least-important of the `n` block layers. Importance is the RMS of the
    block's weights in `--wggo-weights`, normalized by the max; ties go to
    the lower index, and all `n` are never pruned. It is refused without
    `--wggo-weights`, when the file cannot be loaded, when a block has no
    weights in it, and when `floor(F x n)` is 0. A `[wggo] layer-prune:`
    line prints the ranking.
  - Both flags require `--source-ad` and a WGGO mode other than off. The
    train-block driver refuses them otherwise, on `@pipeline`, and on a
    tape fallback; the refusals are registered in `feature_rules.rs`. A
    plan that does not carry every forced prune (the §2.4 shape refusal, or
    a planner that declined the block) fails the compile.
    `--training-reference` strips them with the other WGGO transformations.
  - **Removed:** the PR #102 `[prune] ... reason=ir_rewrite_not_implemented`
    stub (`collect_prune_diagnostics`,
    `whole_block_prune_not_implemented_reason`,
    `OverrideRejectReason::{WholeBlockPruneNotImplemented,
    PruneWholeBlockUnsupported}`). No plan can reach an unimplemented prune
    any more. `wggo_overrides_rename_test.rs`, which pinned that string, is
    deleted, and the whole-block refusal tests became chain-collapse tests.
  - **The gate,** `crates/nsl-cli/tests/wggo_layer_prune_gate.rs` (7 tests,
    CPU), trains a 4-block two-residual model with SGD; every block has the
    same deterministic init. With `--wggo-prune-layers blocks.1`, the loss
    trajectory and the surviving blocks' weights are BIT-IDENTICAL to the
    3-block model's, and blocks.1's weights come out of training untouched.
    The unpruned 4-block run differs (anti-vacuity). `blocks.1,blocks.2`
    is held to the 2-block model the same way, and the fraction flag
    prunes exactly blocks.2, the block at 1/50th the magnitude. Four
    refusal tests cover a missing `--source-ad`, a missing `--wggo`, an
    unknown layer, and a fraction without weights. Mutation-checked: each
    of these fails it — repointing to `h1`, keeping the second Add,
    collapsing only the last link, dropping the alias resolution, the
    model-variable strip, or the DP's forced set.

- **A silicon gate for the packed (Stage C) fused attention, forward and
  backward, against f64 oracles across KV tiles** (roadmap item 3,
  `crates/nsl-codegen/tests/sdpa_fused_packed_gpu_parity.rs`). The packed
  path's only silicon evidence was a one-epoch training run at seq 64 (one KV
  tile, 8 optimizer steps), fused against decomposed, checkpoint-compared at
  2e-2. Every GPU gate of the classic backward ran unmasked, against the
  runtime's own CPU fallback.
  - **Geometry:** seq 448 (seven 64-wide tiles, not a multiple of 128),
    2 batches × 2 heads, head_dim 32, 100-token documents at a different
    phase per row. The PTX and launch parameters are the ones a default
    packed build embeds, including the Tier-B forward the runtime selects at
    this length.
  - **Three gates:**
    - the forward (base and Tier-B) against the exact output and logsumexp;
    - the backward, fed the oracle's O and logsumexp, against the exact and
      f16-operand gradients;
    - the forward feeding the backward, against the exact gradients, which
      catches a disagreement between the two about the logsumexp or O.
  - **Launch proof:** the launch census proves both backward phases ran, since
    the FFI falls back to the CPU on any refusal, and the fused-launch
    counters prove which forward variant ran.
  - **Measured on the RTX PRO 4500 (sm_120), 2026-09-30, all within bounds:**
    - forward (base and Tier-B): out 4.95e-4 of max |out| (bound 2e-3),
      logsumexp 6.5e-4 absolute (bound 5e-3);
    - backward against the f16-operand oracle: dV 8.1e-6 (bound 2e-5), dK
      1.9e-5 and dQ 1.5e-4 (bound 5e-4); against the exact gradients 1.5e-3,
      which is within 5e-3 and above the 1e-4 floor;
    - forward then backward: 1.4e-3 from the exact gradients (bound 1e-2).
  - `stage_c_packed_parity.rs::packed_fused_matches_decomposed_on_gpu` is now
    `packed_fused_training_smoke_on_gpu`, documented as the integration
    smoke it is. The three gates join the hardware-cert bundle.
- **The Stage-C GPU smoke no longer measures how close its two checkpoints
  are.** `packed_fused_training_smoke_on_gpu` trains the packed program with
  the fused segment-masked kernels and with the decomposed fallback, and
  used to assert the checkpoints within 2e-2 of each other. That bound read
  as fused-kernel parity, which eight short steps at one KV tile cannot
  establish. It now asserts only what a smoke can:
  - each run trains (its loss falls);
  - the fused run launches the fused forward and the other does not;
  - each checkpoint is complete and finite;
  - the two are not bit-identical.

  Fused-kernel parity is `sdpa_fused_packed_gpu_parity.rs`, against f64
  oracles. The CPU packed-vs-masked differential in the same file stays a
  parity gate (1e-4), since its oracle is the Stage-B per-op adjoint chain.

- **Parser table tests** (roadmap T1): 312 new `#[test]`s in `nsl-parser`,
  one per construct, bringing the crate from 33 tests to 345. The roadmap's
  Phase 1 exit criterion asked for at least 300.
  - `tests/common/sexpr.rs` renders the AST as compact S-expressions, without
    spans or node ids.
  - `expr_table.rs` (143) covers each precedence row against its
    neighbours, associativity, unary and postfix binding, slices,
    collections, comprehensions, lambdas, f-strings and literals.
  - `stmt_table.rs` (73) covers bindings, assignments, control flow, the
    declarations, decorators and imports.
  - `type_table.rs` (25) and `pattern_table.rs` (21) cover every annotation
    and pattern form.
  - `refusal_table.rs` (50) pins the first diagnostic for one malformed line,
    and whether the statement after it still parses. Twelve cases swallow
    the next line today; they are marked, so a recovery fix flips one entry
    rather than breaking a pinned cascade.
  - `docs/architecture/frontend.md` describes the tables and adds them to
    the new-statement and new-operator recipes.

- **The fused adjoint elementwise-chain kernel is built as KIR by
  `nsl_codegen::ew_chain_ptx`** in place of `fusion::synthesize_fused_chain_ptx`'s
  hand-written PTX (new-roadmap item 5). This is the MFU campaign C3
  kernel the lowerer ships for every `fused_ew:v1:` chain that
  `ew_chain_fusion` collapses on the adjoint tape, and that
  `nsl_fused_ew_chain` launches on its fast path.
  - **The kernel** keeps the hand emitter's contract:
    - the `(out, in0…, n)` parameters;
    - one load per input slot, in slot order;
    - `add.rn`/`sub.rn`/`mul.rn`, which forbid contraction into an `FFMA`;
    - `div.approx.f32`, as `nsl_div_f32`;
    - `neg.f32`;
    - nothing for an `RtsCheck`;
    - one store.

    An immediate is a `mov.f32` of its bits where the hand emitter wrote it
    inline. The header is the KIR backend's ISA 7.0 / `sm_70`. The hand
    emitter clamped to `sm_80`, but the kernel uses no sm_80 instruction.
    `synthesize_fused_chain_ptx` drops its now-unused `gpu_sm` argument.
  - **The gate,** `ew_chain_kir_equivalence` (5 tests), runs the frozen hand
    emitter (`tests/fixtures/ew_chain_hand.rs`) and the KIR one on the CTA
    interpreter. It covers 35 chains:
    - every opcode with every operand kind on each side it may take;
    - an `RtsCheck` mid-chain and at the end;
    - an input no step reads;
    - the widest chain the fuser builds (six inputs, six steps);
    - 24 seeded random chains.

    Each chain runs over whole grids with a spare block, on 256- and
    32-thread blocks, under four schedules. The data includes signed zeros,
    infinities, a NaN and a 2^127 divisor. The two kernels leave the same
    bytes and match the chain restated in Rust. All 118 mutants of the
    sweep are killed. They cover every comparison, integer and float
    operation (dropped, swapped for a sibling, operands exchanged), every
    constant, the special registers, every parameter read, and
    `div.approx` as `div.rn`.
  - **SASS** (sm_80/90/120): the same loads, float arithmetic and store as
    the hand kernel, with no `FFMA`. Only the address arithmetic differs:
    one `IMAD.WIDE` per input, where the hand kernel shifted once. On
    sm_120 that is 38 and 52 instructions against 33 and 42. Registers are
    at most 18 against 18.
  - `fused_ew_ptx_pin.rs` now pins the `sm_70` header in place of the
    `sm_80` clamp.

- **The strided batched matmul is built by `nsl_kir::kernels::bmm`** in
  place of its hand-written constant (new-roadmap item 5): `nsl_bmm_f32`,
  every batch slice (`%ctaid.z`) of `C = A · B` in one launch of 16×16
  blocks, with stride-0 broadcasting. It was the last hand-written kernel in
  `cuda/fused_kernels.rs` other than the deliberately kept scatter-add.
  - **The kernel** keeps the hand kernel's bounds (`row`, then `col`, then the
    batch) and its `Σ_k` from `+0` in `k` order by explicit `fma.rn`. The
    `k` loop walks `A`'s row and `B`'s column by pointer where the hand kernel
    formed `row · K + k` and `k · N + col` on every trip; ptxas reduced
    those to the same walk.
  - **The CTA interpreter** models `%ctaid.z`, read from the launch's args
    under the key `%ctaid.z` (0 when absent), so no other gate changes.
  - **The gate,** `bmm_kir_equivalence` (5 tests), runs the frozen hand
    module (`tests/fixtures/bmm_hand.rs`) and the KIR one over whole
    three-dimensional grids with a spare block along every axis, on 16×16,
    8×4 and 4×8 blocks, under all four thread schedules and both block
    orders: one block and several along both axes, `K = 0`, and broadcasts of
    `A`, `B` and both. The two leave the same bytes and match the restated
    product. A sweep mutates every comparison, integer operation, constant,
    element size, special register (each grid or block axis read as
    another) and the `fma` (operands, dropped, split); every mutant parses
    and is killed.
  - **SASS** (sm_80/90/120): the same 16 `LDG`, one `STG` and 8 `FFMA` as the
    hand kernel, in 32/30/28 registers against 32/30/32 and 160/176/152
    instructions against 216/224/200.

- **The GEMM-chunked fused linear-CE's chunk kernels are built by
  `nsl_kir::kernels::lce_chunk`** in place of their hand-written constants
  (new-roadmap item 5): `nsl_lce_chunk_stats_f32`, one 256-thread block per
  row folding a logits chunk into the running online-softmax state, and
  `nsl_lce_chunk_dlogits_f32`, the grid-strided in-place gradient with its
  atomic bias gradient.
  - **The kernels** keep the hand kernels' order: the stats kernel's
    per-thread `max` and `Σ ex2` over columns `tid, tid + 256, …`, thread
    0's in-order folds to 256 through one shared buffer behind the same four
    barriers, `m_new = max(m_old, block max)`, `s = fma(s_old, ex2((m_old -
    m_new) · log2 e), sum)` and the target logit when the target is in the
    chunk; the gradient's `r = idx / cols`, `j = idx - r · cols`, `(ex2((val
    - lse) · log2 e) - [t == chunk_start + j]) · scale` (a `selp` where the
    hand kernel branched) and its `red.global.add.f32` into `dbias`. The
    bias is read only behind `has_bias`. Every add, subtract and multiply is
    `.rn`; none of the hand kernels' pairs could contract, so nothing
    changes.
  - **The CTA interpreter** models `cvt.s64.u64` and `cvt.u64.s64` (copies).
  - **Registers:** the stats entry caps them at 32 (`.maxnreg`). Left
    alone, ptxas gave it 34 on sm_80 where the hand kernel had 32, which
    would drop a 256-thread block from 64 warps to 48. At 32 nothing spills.
  - **The gate,** `lce_chunk_kir_equivalence` (6 tests), runs the frozen
    hand modules (`tests/fixtures/lce_chunk_hand.rs`) and the KIR ones on
    the CTA interpreter under all four thread schedules and both block
    orders, with shared memory poisoned: chunks 1 to 700 columns wide at
    offsets 0 and past, with and without a bias, fresh and running states,
    targets before, at the start of, inside, at the end of and just past the
    chunk, negative and `i64::MIN`, and dlogits grids of the runtime's size,
    one block and three. The two leave the same bytes and match the restated
    passes. A sweep mutates every comparison, integer and float operation,
    constant, element size, barrier, `selp`, the `fma` (operands, dropped,
    split), `ex2` and the atomic add; every mutant parses and is killed.
  - **SASS** (sm_80/90/120): the same loads, stores, shared-memory traffic,
    barriers, atomics, `FMNMX`, `FADD`, `FMUL`, `FFMA` and `MUFU` as the hand
    kernels. Registers: stats 32/32/32 against 32/30/34; dlogits 22/30/30
    against 19/20/22, all at or under 32.

- **The flash-attention log-sum-exp pair is built by
  `nsl_kir::kernels::flash_lse`** in place of its hand-written constants
  (new-roadmap item 5): `nsl_flash_lse_f32` and its native-GQA twin
  `nsl_flash_lse_gqa_f32`, a thread per attention row, which the flash
  backward uses to recompute `lse` from Q and K on the device.
  - **The kernels** keep the hand kernels' two passes: the row max of
    `score = (Σ q · k) · scale` from `-inf`, replaced when `score > max`,
    then `max + lg2(Σ ex2((score - max) · log2 e)) · ln 2`, over keys `j <
    qi + 1` when causal. The GQA twin reads kv-head `(bh / heads) ·
    kv_heads + (bh % heads) / (heads / kv_heads)`.
  - **Rounding:** every add, subtract and multiply is explicitly rounded
    (`.rn`). The hand kernels' comment asked for mul-then-add to mirror the
    CPU reference (`compute_logsumexp_gqa`), but ptxas contracted their 16
    unrolled dot-product terms, `score · scale - max` and `lg2 · ln 2 + max`
    into 18 `FFMA` on hardware. The KIR kernels round twice, as the PTX
    text and the CPU reference do, so on hardware the GPU `lse` now follows
    the CPU's rounding.
  - **The gate,** `flash_lse_kir_equivalence` (8 tests), runs the frozen
    hand modules (`tests/fixtures/flash_lse_hand.rs`) and the KIR ones over
    whole grids on 256- and 32-thread blocks, causal and not, with one to
    eight Q heads per kv-head, full-mantissa data, a NaN row and an `inf`
    row. The two leave the same bytes and match the restated passes.
    Mutants of every bound, the causal test and its `+ 1`, both `selp`s,
    the max's comparison, every `div`/`rem`, every index multiply and add,
    the loop starts and steps, every element size, the accumulators'
    starts, every float multiply, add and subtract, the `ex2` and `lg2`,
    both constants, and the dot product's and final sum's roundings (fused
    into an `fma`) are killed.
  - **SASS** (sm_80/90/120): the same 32 `LDG`, one `STG`, `MUFU`, float
    compares and 64-bit `div`/`rem` calls as the hand kernels, and the same
    unrolling; the hand kernels' 18 `FFMA` are as many `FMUL` and `FADD`.
    Registers are 30/32/35 against 30/32/34 (35 and 34 allocate alike).

- **The direct 2-D convolution forward is built by `nsl_kir::kernels::conv2d`**
  in place of its hand-written constant (new-roadmap item 5):
  `nsl_conv2d_f32`, a thread per output element over NCHW input and
  `[C_out, C_in, kH, kW]` weights, with an optional bias.
  - **The kernel** keeps the hand kernel's walk: the index split by `rem` /
    `div`, taps in `ci`, `ky`, `kx` order, padding and out-of-range taps
    skipped, the accumulator from `0` updated by the hand kernel's explicit
    `fma.rn`, and `bias[co]` added (`add.f32`) when the bias pointer is not
    null.
  - **The gate,** `conv2d_kir_equivalence` (8 tests), runs the frozen hand
    module (`tests/fixtures/conv2d_hand.rs`) and the KIR one over whole
    grids on 256- and 32-thread blocks, each shape with a bias and with a
    null one. The two leave the same bytes and match the restated walk,
    over strides and paddings that differ between the axes, windows wholly
    in the padding, and full-mantissa data on which a separately rounded
    multiply and add differ from the `fma`. Mutants of every bound, padding
    and null test, every `div` and `rem`, every index multiply, add and
    subtract, the loop starts and steps, the accumulator's start, the
    `fma`'s addend and its fusion, the bias add and every element size are
    killed. Swapping the `fma`'s factors is named equivalent.
  - **SASS** (sm_80/90/120): the same three loads, store, `FFMA`, `FADD`,
    branches and six 64-bit `div`/`rem` calls as the hand kernel, in
    28/30/38 registers against 30/30/36 (38 and 36 allocate alike).

- **The 2-D max pooling forward is built by `nsl_kir::kernels::maxpool`** in
  place of its hand-written constant (new-roadmap item 5):
  `nsl_maxpool2d_f32`, a thread per output element that writes the window's
  max and its flat input index.
  - **The kernel** keeps the hand kernel's walk: the index split by `rem` /
    `div`, taps in `ky`, `kx` order, padding and out-of-range taps skipped,
    and the running `(max, argmax)` from `(-inf, 0)` replaced unless `x <=
    max`. So ties keep the first tap, a NaN tap wins and the next tap
    displaces it, and a window wholly in the padding stays at `(-inf, 0)`.
    The update is two `selp`s where the hand kernel branched around two
    moves.
  - **The CTA interpreter** models `st` of `.u64`, `.b64` and `.s64` (the
    argmax store).
  - **The gate,** `maxpool_kir_equivalence` (8 tests), runs the frozen hand
    module (`tests/fixtures/maxpool_hand.rs`) and the KIR one over whole
    grids on 256- and 32-thread blocks. The two leave the same bytes and
    match the restated walk, over overlapping, tiling and gapped windows,
    padding of 0 to 2 (with windows wholly in the padding), ties, NaNs and
    infinities. Mutants of every bound and padding test, every `div` and
    `rem`, every index multiply, add and subtract, the loop starts and
    steps, the tie test, both `selp`s, the max's start, every element size
    and the argmax's 64-bit store are killed.
  - **SASS** (sm_80/90/120): the same load, stores, compare, branches and
    64-bit `div`/`rem` calls as the hand kernel, in 28/28/26 registers
    against 30.

- **The sparse matrix-matrix kernels are built by `nsl_kir::kernels::spmm`**
  in place of their hand-written constants (new-roadmap item 5):
  `nsl_csr_spmm_f32`, `nsl_coo_spmm_f32` and `nsl_bsr_spmm_f32`.
  - **The kernels** keep the hand kernels' order of loads and rounding. CSR
    and BSR accumulate each output with `fma.rn` from `+0.0` over the row's
    terms (BSR over each block's sub-columns) in order. COO adds each
    nonzero's `mul.rn` product into `C` atomically, as `red.global.add.f32`
    where the hand kernel used `atom` with an unread result. BSR's block
    is sized from the shapes at launch, so it declares no launch bounds, as
    before; CSR and COO keep `.maxntid 256`.
  - **The gate,** `spmm_kir_equivalence` (10 tests), runs the frozen hand
    modules (`tests/fixtures/spmm_hand.rs`) and the KIR ones on the CTA
    interpreter over whole grids with a spare block in each dimension, on
    the runtime's blocks and smaller ones (and, for BSR, one a row taller
    than a block so the sub-row guard has a thread to stop).
    - The two leave the same bytes on general data, and on exact data both
      are the restated product.
    - The data has empty rows, a single nonzero, ragged rows, repeated COO
      rows and columns, outputs narrower than, equal to and wider than a
      block, and BSR blocks of 1×1, 2×3 and 3×2.
    - Mutants of every bound, block and thread index, the output column's
      multiply and add, every element size, index add and multiply, the
      row pointer's `+ 1`, each loop's step and start, the accumulator's
      start, the `fma`s, the COO product and the atomic add are killed.
  - **SASS** (sm_80/90/120): the same loads, stores, atomics and `FFMA` /
    `FMUL` as the hand kernels, and the same unrolling. Registers are at
    or under 32, except BSR on sm_120 at 40 against 36, which allocate
    alike.

- **The fused RMSNorm input-gradient backward pair is built by
  `nsl_kir::kernels::rmsnorm_dx`** in place of its hand-written constants
  (new-roadmap item 5): `nsl_rmsnorm_dx_bwd_f32` and its residual-folding
  twin `nsl_rmsnorm_dx_bwd_add_f32`, one 256-thread block per row.
  - **The kernels** keep the hand kernels' order: per-thread `S1 = Σ x²` and
    `S2 = Σ (dy · γ) · x` with the hand kernels' explicit `fma.rn`, folded
    by thread 0 in order; `rinv = min(rsqrt(S1 / cols + eps), 1e12)`;
    `coeff = ((rinv · rinv) · rinv) · S2 / cols`; `dx = (γ · dy) · rinv - x ·
    coeff`, plus `res` for the twin. Every other add, subtract and multiply
    rounds explicitly (`.rn`). ptxas fused `S1 / cols + eps` and the multiply
    by `rinv` into the subtraction into `FFMA` on hardware; the KIR kernels
    round twice, as the PTX and the CPU reference do.
  - **Registers:** the entry caps them at 32 (`.maxnreg`). Left alone,
    ptxas gave the plain kernel 35–36 where the hand kernel had 32, which
    would drop a 256-thread block's occupancy on sm_80 and sm_90 from 64
    warps to 48. At 32 nothing spills and the loops unroll as before.
  - **The gate,** `rmsnorm_dx_kir_equivalence` (8 tests), runs the frozen
    hand modules (`tests/fixtures/rmsnorm_dx_hand.rs`) and the KIR ones on
    the CTA interpreter under all four thread schedules, one block per row
    plus one past the last, with shared memory poisoned.
    - The two leave the same bytes, and both match the restated passes.
    - Rows are 0 to 700 columns wide, with order-sensitive sums, a constant
      row, a NaN, `+inf`, squares that overflow, and zero and tiny rows at
      `eps = 0` whose `rsqrt` the clamp holds.
    - Mutants of every bound, stride, the fold's start and step, the
      thread-0 test, both barriers, the row base, the second region, every
      element size and 64-bit add, both `fma`s (dropped, or without their
      accumulate), every add, subtract and multiply (flipped and dropped),
      both `div.approx`, the `rsqrt`, the clamp and each identity are
      killed. The write pass striding by 128 and each sum's identity as
      `-0` are named as equivalent.
  - **SASS** (sm_80/90/120): the same loads, stores, shared accesses,
    barriers and `MUFU` as the hand kernels, and the same unrolling. The
    hand kernels' 18 `FFMA` are the 16 of the explicit `fma`s plus 2
    contractions, which become `FMUL` + `FADD`. Registers are 32/29/32 and
    29/30/30 against 32/32/34.

- **The row LayerNorm and RMSNorm forwards are built by
  `nsl_kir::kernels::norm`** in place of their hand-written constants
  (new-roadmap item 5): `nsl_layernorm_f32` and `nsl_rmsnorm_f32`, one
  256-thread block per row. The LayerNorm's shared-slot race is fixed.
  - **The race:** the hand LayerNorm reduced the mean and the variance
    through one 256-float region. Thread 0 stored its variance partial to the
    slot that held the mean with no barrier after the other threads read the
    mean, so a warp that fell a pass behind normalized with thread 0's
    partial as the mean. The KIR kernel gives each statistic its own region.
  - **The kernels** otherwise keep the hand kernels' passes and order of
    combines: per-thread partial sums over columns `k, k + 256, …`, folded by
    thread 0 in order, divided by `cols` (`div.approx`), `eps` added and
    `rsqrt` taken. Every add, subtract and multiply rounds explicitly
    (`.rn`). ptxas contracted the hand kernels' squares, `Σ / cols + eps`
    (`div.approx` is a multiply by the reciprocal) and the LayerNorm's `·
    gamma + beta` into `FFMA`; the KIR kernels round twice, as the PTX and
    the CPU reference do.
  - **The gate,** `norm_kir_equivalence` (10 tests), runs the frozen hand
    modules (`tests/fixtures/norm_hand.rs`) and the KIR ones on the CTA
    interpreter, one block per row plus one past the last, with shared
    memory poisoned.
    - The KIR kernels match the restated passes under all four thread
      schedules; the hand RMSNorm agrees byte for byte under all four, the
      hand LayerNorm only where thread 0 runs last.
    - Under the other three schedules the hand LayerNorm reads thread 0's
      variance partial as the mean on every case with more than one column.
      Moving the KIR variance region back onto the mean's is caught.
    - Rows are 0 to 700 columns wide, with order-sensitive sums, a constant
      row, a NaN, `+inf`, squares that overflow and a zero `eps`.
    - Mutants of every bound, stride, fold start and step, the thread-0
      test, every barrier, the row base, every element size and 64-bit add,
      every add, subtract and multiply (flipped and dropped), the
      `div.approx`, the `rsqrt` and each identity are killed. The last pass
      striding by 128 and each sum's identity as `-0` are named as
      equivalent.
  - **SASS** (sm_80/90/120): the same loads, stores, shared accesses,
    barriers and `MUFU` as the hand kernels, with the same unrolling. Each
    hand `FFMA` is an `FMUL` and an `FADD`. Registers are at or under 30.

- **The row softmax and log-softmax are built by `nsl_kir::kernels::softmax`**
  in place of their hand-written constants (new-roadmap item 5):
  `nsl_softmax_f32` and `nsl_log_softmax_f32`, one 256-thread block per row.
  - **The kernels** keep the hand kernels' three passes and order of
    combines. Each thread folds its columns into a partial max, then a
    partial sum of `2^((x - max) · log2 e)`. Thread 0 folds the partials in
    order and finishes with `rcp` (softmax) or `lg2 · ln 2` (log-softmax).
    Every add, subtract and multiply rounds explicitly (`.rn`); none of the
    hand kernels' pairs could contract.
  - **The CTA interpreter** reads several statements on one line (`mov …;
    add …; st …;`), as the hand kernels write their shared-memory accesses.
  - **The gate,** `softmax_kir_equivalence` (8 tests), runs the frozen hand
    modules (`tests/fixtures/softmax_hand.rs`) and the KIR ones on the CTA
    interpreter, one block per row plus one past the last.
    - The two leave the same bytes, and they match the restated passes.
    - The rows are 0 to 700 columns wide, with order-sensitive sums, masked
      (`-inf`) columns, a fully masked row, a NaN and `+inf`.
    - Mutants of every bound, stride, fold start and step, the thread-0
      test, all four barriers, the row base, the sum region, every element
      size and 64-bit add, every combine, `ex2` and its scale, the finish,
      the exponentials' store and each identity are killed.
    - Five mutants are named as equivalent: the max's idempotence covers
      two, the log-softmax's pure last pass one, the sum's `-0` identity
      one, and the fold's final `sm[0]` store one.
  - **SASS** (sm_80/90/120): the same loads, stores, shared accesses,
    barriers, `MUFU`, float and `FMNMX` instructions as the hand kernels,
    with no `FFMA` on either side, at or under 32 registers. Thread 0 reads
    `%ntid.x` before its fold; read in the fold's header, ptxas left the
    fold rolled for sm_90 and sm_120.

- **The deterministic scatter-add is built by
  `nsl_kir::kernels::det_scatter`** in place of its hand-written constant
  (new-roadmap item 5): `nsl_det_scatter_add_f32`, `out = input` plus `src`
  scattered by index, one thread per output element and no atomics.
  - **The kernel** starts each output from `input[row, col]`, walks every
    position in order and adds `src[i, col]` where the index names the row,
    so the result is the same on every run. The f32 index converts with
    the hand kernel's saturating `cvt.rzi.u64.f32` (a negative index or a
    NaN lands on row 0, as before), and the sum adds with `add.rn.f32`.
  - **The gate,** `det_scatter_kir_equivalence` (10 tests), runs the frozen
    hand module (`tests/fixtures/det_scatter_hand.rs`) and the KIR one on
    the CTA interpreter's two-dimensional blocks (16 × 16 and 8 × 4).
    - The two leave the same bytes, and they match the restated ordered
      scatter.
    - The indices include repeats, unhit rows, fractions, negatives, NaN,
      infinities and out-of-range values.
    - Mutants of every bound, block and thread index, address, the match,
      the step, the start, the accumulate, the signed conversion and every
      pointer are killed.
  - **SASS** (sm_80/90/120): the same unrolled loop, loads, conversions,
    adds, compares and registers as the hand kernel.

- **The fused linear cross-entropy finalize is built by
  `nsl_kir::kernels::lce_finalize`** in place of its hand-written constant
  (new-roadmap item 5): `nsl_lce_finalize_f32`, which turns the GEMM-chunked
  loss's per-row online-softmax state into `lse` and `loss`.
  - **KIR gains `Log2`,** the bare `lg2.approx.f32` (as `Exp2` is the bare
    `ex2`). `Log` multiplies by `ln 2` after, which would round twice; the
    kernel keeps the hand kernel's single `fma.rn.f32` for `lg2(s) · ln 2 +
    m`.
  - **The kernel** is grid-strided over rows, reads the target as `s64`,
    loads `tl` only for a valid row, and subtracts with `sub.rn.f32`.
  - **The gate,** `lce_finalize_kir_equivalence` (9 tests), runs the frozen
    hand module (`tests/fixtures/lce_finalize_hand.rs`) and the KIR one on
    the CTA interpreter over whole grids.
    - The two leave the same bytes, and they match the restated formulas.
    - The sums include zero, a subnormal, `inf` and NaN; the targets are
      valid, zero, negative and `i64::MIN`.
    - Mutants of the bound, stride, `lg2`, `ln 2`, the `fma` (including
      rounded twice), the sign test, the subtraction, every element size,
      64-bit add and pointer are killed.
    - A stride that shrinks but stays nonzero is named as an equivalent
      mutant.
  - **SASS** (sm_80/90/120): the same loads, stores, `MUFU`, `FFMA` and
    compares as the hand kernel, at or under 32 registers.

- **The tensor statistics kernel is built by
  `nsl_kir::kernels::tensor_stats`** in place of its hand-written constant
  (new-roadmap item 5): `nsl_tensor_stats_f32`, which writes `[min, max,
  Σx, Σx²]` for `tensor_stats`, gradient-norm and Muon's Frobenius scale.
  - **The kernel** keeps the hand kernel's order of combines. Thread `k`
    folds `k, k + 256, …` into four partials, and one shared-memory tree
    over four regions combines them. The sums use `add.rn.f32` and the
    square `mul.rn.f32`; min and max are `min.f32` and `max.f32`.
  - **Σx² now rounds the square on hardware.** ptxas contracted the hand
    kernel's `mul.f32` + `add.f32` into an `FFMA`, so its sum of squares
    rounded once per element. `nsl_muon_batch_sumsq_f32` rounds twice and
    was documented as bit-identical to this sum, which held only in the
    PTX. It now holds on the GPU, and the result no longer depends on
    ptxas. The last bits of `Σx²` (and so of a GPU `std` or Frobenius
    norm) can differ from before.
  - **The gate,** `tensor_stats_kir_equivalence` (9 tests), runs the frozen
    hand module (`tests/fixtures/tensor_stats_hand.rs`) and the KIR one on
    the CTA interpreter.
    - The two leave the same bytes, and they match the restated order.
    - It runs under all four thread schedules, over order-sensitive data
      with full significands, signed zeros, NaNs, infinities, a subnormal
      and squares out of range.
    - Mutants of every bound, address, stride, tree step, barrier, combine,
      identity and output slot are killed, as is the square fused into its
      accumulate.
    - Three mutants are named as equivalent: every thread writing the
      result, and the first output slot's element size and address add.
  - **SASS** (sm_80/90/120): the same loads, shared-memory traffic,
    barriers and min/max as the hand kernel; the 8 `FFMA` become `FMUL` +
    `FADD`.

- **The f64 sum-of-squares kernel is built by `nsl_kir::kernels::sum_sq`**
  in place of its hand-written constant (new-roadmap item 5):
  `nsl_sum_sq_f64_acc_f32`, which gradient clipping uses for its norm.
  - **The kernel** keeps the hand kernel's order and precision. It is
    grid-strided with the stride `%ntid.x · %nctaid.x`, squares and
    accumulates each value in f64 with one `fma`, and sums the block's
    partials with an f64 shared-memory tree. Thread 0 writes the block's
    partial.
  - **The CTA interpreter** gained `%nctaid.x` and f64 accumulation.
    `Launch` has a `nctaid_x` field; every existing gate sets it to 0,
    which makes a read panic rather than default.
  - **The gate,** `sum_sq_kir_equivalence` (9 tests), runs the frozen hand
    module (`tests/fixtures/sum_sq_hand.rs`) and the KIR one over whole
    grids, including the runtime's.
    - It uses all four thread schedules and both block orders.
    - The values' squares leave f32's range at both ends.
    - The two leave the same bytes and match the restated per-block fold
      and tree, bit for bit.
    - Mutants of the bound, the stride, both block indices, the widening,
      the fused square-accumulate, the tree, both barriers, the identity
      and every address are killed.
  - **SASS** (sm_80/90/120): the same loads, f64 arithmetic, shared-memory
    traffic and barriers as the hand kernel, with registers within three.

- **The shared-memory tree reductions are built by
  `nsl_kir::kernels::block_reduce`** in place of their hand-written
  constants (new-roadmap item 5): `nsl_global_sum_f32`, `nsl_sum_dim_f32`
  and `nsl_max_dim_f32`.
  - **The kernels** keep the hand kernels' order of combines. Thread `k`
    folds `k, k + 256, …` from the identity, then a shared-memory tree
    combines the 256 partials, so each result is the same bit for bit. The
    sums use `add.rn.f32`, which rounds as `add.f32` did, and the max uses
    `max.f32`. The per-dim loop carries its offset instead of multiplying
    on every trip.
  - **The gate,** `block_reduce_kir_equivalence` (11 tests), runs the
    frozen hand modules (`tests/fixtures/block_reduce_hand.rs`) and the KIR
    ones on the CTA interpreter.
    - The two leave the same bytes, and they match the restated tree
      order.
    - It runs under all four thread schedules and both block orders, over
      order-sensitive data, signed zeros and NaNs.
    - Mutants of every bound, address, stride, tree step, barrier, combine
      and identity are killed.
    - Two mutants are named as equivalent: every thread writing the result,
      and the max's stride halved.
  - **SASS** (sm_80/90/120): the same unrolled loads, shared-memory
    traffic, barriers and float instructions as the hand kernels, with
    registers within two of them.

- **The GPU cross-entropy backward kernels are built by
  `nsl_kir::kernels::ce_bwd`** in place of their hand-written constants
  (new-roadmap item 5): `nsl_ce_bwd_count_f32` and `nsl_ce_bwd_finish_f32`.
  - **The kernels:**
    - The count is one 256-thread block. Each thread counts valid targets
      at a stride of 256, a shared-memory tree sums the counts, and thread
      0 writes `max(count, 1)`.
    - The finish writes 0 for an invalid row, and otherwise
      `(sm - onehot) · (go / denom)` with `sub.rn`, `div.rn` and `mul.rn`.
      It reads `gop` only when the scale is on the device.
    - A target is loaded once and read as truncated f32 or as s32 through
      a `selp`, where the hand kernels branched between two loads.
  - **The gate,** `ce_bwd_kir_equivalence` (11 tests), runs the frozen hand
    modules (`tests/fixtures/ce_bwd_hand.rs`) and the KIR ones on the CTA
    interpreter, which gained the s32 compare and truncation.
    - The two leave the same bytes and match the restated formulas. The
      targets include NaN, `-0.5`, out-of-range floats and `i32::MIN`.
    - The count runs under four schedules. The finish runs on 256- and
      32-thread blocks, with a null `gop` whenever the scale is the
      immediate.
    - Mutants of every bound, the tree, both barriers, the valid test, the
      reading, the clamp, the row and column split, the one-hot, the scale
      and every address are killed.
  - **SASS** (sm_80/90/120): the same loads, shared-memory traffic,
    barriers and float instructions as the hand kernels, with equal or
    fewer registers.

- **`nsl_sum_dim_short_f32` is built by `nsl_kir::kernels::det_sum`**
  (`DetSumOp::DimShort`) in place of its hand-written constant (new-roadmap
  item 5). It is the per-dim sum used by most `sum_dim` calls: one thread
  per output on 256-thread blocks, walking the reduced axis in order from
  `+0.0`. It is the deterministic per-dim sum's loop, with the thread's
  global index in place of `%ctaid.x`.
  - **The gate:** `det_sum_kir_equivalence` now covers it, on 256- and
    4-thread blocks, with a 300-output shape that spans two 256-thread
    blocks. The `%tid.x` and `%ntid.x` mutants are killed along with the
    per-dim sum's.
  - **SASS** (sm_80/90/120): the hand kernel's 8× unrolled loop, with 2–5
    more registers and no occupancy change at 256 threads.

- **The fused RMSNorm gamma-backward kernels are built by
  `nsl_kir::kernels::rmsnorm_dgamma`** in place of their hand-written
  constants (new-roadmap item 5): `nsl_rmsnorm_rinv_rows_f32` and
  `nsl_rmsnorm_dgamma_f32`.
  - **The kernels** keep the hand kernels' loads and correctly rounded
    arithmetic:
    - `rinv[r] = 1 / sqrt(Σ x² / cols + eps)`, a thread per row;
    - `dgamma[j] = Σ_i (dy · x) · rinv[i]` in row order, a thread per
      column, so the result stays bit-deterministic.
  - **The gate,** `rmsnorm_dgamma_kir_equivalence` (9 tests), runs the
    frozen hand modules (`tests/fixtures/rmsnorm_dgamma_hand.rs`) and the
    KIR ones on the CTA interpreter. It requires the same bytes and the
    formulas, bit for bit, on 256- and 32-thread blocks under two
    schedules. Mutants of every bound, index, element size, add, stride,
    the step, start and every float operation are killed.
  - **SASS** (sm_80/90/120): the same loads and float instructions as the
    hand kernels, each loop unrolled 8×. Registers are within 6 of the hand
    kernels, with no occupancy change at 256 threads.

- **The sparse matrix-vector kernels are built by
  `nsl_kir::kernels::spmv`** in place of their hand-written constants
  (new-roadmap item 5): `nsl_csr_spmv_f32` and `nsl_coo_spmv_f32`.
  - **The kernels** keep the hand kernels' loads and rounding. CSR is a
    thread per row, `fma`-accumulating from `+0.0` in nonzero order over
    `u32` indices. COO is a thread per nonzero, adding `values[k] ·
    x[col]` (`mul.rn`) into `y[row]` atomically over `i64` indices; its
    atomic is now `red.global.add.f32`, the result-less form of the hand
    kernel's `atom`.
  - **The gate,** `spmv_kir_equivalence` (10 tests), runs the frozen hand
    modules (`tests/fixtures/spmv_hand.rs`) and the KIR ones on the CTA
    interpreter. The two leave the same bytes over empty, long and repeated
    rows, on 256- and 32-thread blocks, under two schedules. On exact data
    they are the fused CSR sum and the COO atomic update of the `y` they
    were given. Mutants of every bound, the block index, every element size
    and 64-bit add, the CSR step, start and `fma`, the COO product and the
    atomic add are killed.
  - **SASS** (sm_80/90/120): the same loads, multiply-adds and atomics as
    the hand kernels, the CSR loop unrolled 8× as before, with 0–4 more
    registers.

- **The deterministic sum kernels are built by `nsl_kir::kernels::det_sum`**
  in place of their hand-written constants (new-roadmap item 5):
  `nsl_det_global_sum_f32` and `nsl_det_sum_dim_f32`.
  - **The kernels** keep the hand kernels' contract: one thread per result,
    adding in ascending index order from `+0.0`. The global sum is a single
    thread; the per-dim sum is a one-thread block per output. Each add is
    now `add.rn.f32`: the rounding is unchanged, and the explicit mode keeps
    a multiply from being contracted into the sum.
  - **The gate,** `det_sum_kir_equivalence` (8 tests), runs the frozen hand
    modules (`tests/fixtures/det_sum_hand.rs`) and the KIR ones on the CTA
    interpreter. It requires the same bytes, and the ascending f32 sum bit
    for bit, over empty and ragged extents with order-sensitive data,
    signed zeros and an infinity, in both block orders. It kills mutants of
    each bound, the block index, the output's split into quotient and
    remainder, every element size, add and stride, the step, the
    accumulator's start and the add.
  - **SASS** (sm_80/90/120): the same 8× unrolled loop as the hand kernels,
    with 8 loads and 8 adds per trip. Registers are equal on sm_90 and
    sm_120, and two more on sm_80, on a one-thread block.

- **The embedding backward kernels are built by
  `nsl_kir::kernels::embedding_bwd`** in place of their hand-written
  constants (new-roadmap item 5): the atomic `nsl_embedding_bwd_f32` and
  `nsl_embedding_bwd_i32idx`, and the deterministic
  `nsl_embedding_bwd_det_f32` and `nsl_embedding_bwd_det_i32idx`.
  - **The kernels** keep the hand kernels' sequence:
    - the index is truncated from f32 or sign-extended from i32, to a
      signed 64-bit integer;
    - the atomic pair skips a negative index or one past `vocab`, then adds
      with `red.global.add.f32`;
    - the deterministic pair walks the positions in order and writes each
      output element once, bit-exact against the CPU reference.

    The atomic `vocab` bound compares the index's bits unsigned, after the
    signed `idx < 0` guard. The hand kernels compared it signed; given the
    guard, the two agree.
  - **Loop shape.** In the deterministic loop, the hit and skip paths join
    at a latch block, so no conditional branch carries block arguments.
    With edge copies inline around the match test, ptxas neither
    if-converted nor unrolled the loop. It now unrolls it as it did the hand
    kernel's, with the same 17–18 memory instructions.
  - **The gate.** `tests/embedding_bwd_kir_equivalence.rs` (10 tests) runs
    the frozen hand kernels and the KIR ones on the CTA interpreter's 2-D
    blocks (16 × 16 and 8 × 4) under two schedules.
    - The output starts non-zero, so an add is told from a store.
    - The indices include repeated rows, rows never hit, skipped indices
      (negative, at or past `vocab`, infinite) and indices that land on row
      0 (NaN, -0.5).
    - It requires identical global memory. The atomic sums must follow the
      schedule's order and the deterministic ones the positions'.
    - It kills mutants of:
      - each bound, both block indices, `%tid.y` and `%ntid.y`;
      - every element size, 64-bit add and row stride;
      - the negative guard's boundary and the f32 truncation;
      - the atomic add, read as a store;
      - the deterministic loop's match test, step, start and accumulate.
    - Two mutants are named as equivalent: the i32 index zero-extended, and
      the atomic guard removed outright (the unsigned bound rejects a
      negative index as well).
  - **SASS** on sm_80/90/120: the same memory, conversion and atomic
    instructions as the hand kernels. Registers are 14 against 12 for the
    atomic pair, and within ±4 either way for the deterministic pair.

- **The batched Muon Newton-Schulz kernels are built by
  `nsl_kir::kernels::muon_batch`** in place of their hand-written constants
  (new-roadmap item 5): `nsl_muon_batch_{mom,sumsq,pack,poly,update}_f32`.
  - **The kernels** keep the hand kernels' order of loads, operations and
    stores:
    - the momentum update;
    - the per-matrix sum of squares of the update direction;
    - the normalised pack into the workspace, transposed for tall matrices;
    - the polynomial combine with `nsa` on the diagonal;
    - the decayed parameter update.

    Every multiply and add is explicitly rounded (`mul.rn`, `add.rn`,
    `sub.rn`), so the momentum update stays bit-exact against the stdlib
    arm, and the sums stay bit-exact against the sequential Frobenius path.
  - **One structural difference.** The reduction tests `nest` once, before
    two straight-line loops, where the hand kernel tested it inside its
    loop. Each loop leaves through its own exit block, whose incoming edge
    carries no block arguments. With the edge copies printed inline in the
    loop header, ptxas did not unroll the loop. It now unrolls it 4× as it
    did the hand kernel, keeping several loads in flight in a reduction that
    runs one block per matrix. The additions happen in the same order.
  - **The gate.** `tests/muon_batch_kir_equivalence.rs` (15 tests) runs the
    frozen hand kernels and the KIR ones on the CTA interpreter under two
    schedules.
    - The cases batch 1–3 matrices at scattered addresses through the
      pointer tables. The shapes are square, wide and tall, with `n` below,
      at and past the 256-thread block, both `nest` and both `tr` settings,
      and IEEE-corner data.
    - It requires identical global memory and each kernel's formula. The
      sum follows the reduction's own stride-256 and tree order.
    - It kills mutants of:
      - each bound and both block indices;
      - every element size, including the pointer tables' 8;
      - every rounded float operation, and the pack's `sqrt`;
      - the `nest` and `tr` tests;
      - the transpose arithmetic, poly's diagonal test and its select;
      - the reduction's stride, tree start, step and end, and both
        barriers.
    - Poly's quotient read as a remainder is named as an equivalent mutant.
      It swaps row and column, and the diagonal test is symmetric.
  - **SASS** on sm_80/90/120: the same float and memory instructions as the
    hand kernels for mom, pack, poly and update, with registers equal or
    fewer. The reduction's two unrolled loops use 25–28 registers against
    the hand kernel's 30–38.

- **The fp8 E4M3 KV dequantization kernel, `nsl_dequant_fp8_e4m3_f32`, is
  built by `nsl_kir::kernels::dequant::build_fp8_e4m3`** in place of its
  hand-written constant (new-roadmap item 5). With it, every KV
  dequantization kernel is KIR.
  - **The kernel** is the hand kernel's decode:
    - normals by bit assembly, `sign | (e + 120) << 23 | m << 20`;
    - zero and subnormals as `m · 2^-9`, exact, with the sign OR-ed back
      in so `-0` stays `-0`;
    - the quiet NaN for `S.1111.111`.
  - **The gates.**
    - `tests/fp8_e4m3_kir_equivalence.rs` (9 tests) requires identical
      global memory with the frozen hand kernel over all 256 codes, and the
      restated OCP value for each. It kills the mutants of every field
      constant, both branches, each OR and the subnormal scale. Widening
      the sign mask from 1 to 3 is named as an equivalent mutant.
    - `nsl-runtime`'s `tests/fp8_e4m3_dequant_interp.rs` now runs the KIR
      module the runtime launches (`dequant_fp8_e4m3_f32_ptx()`), against
      the OCP reference and the CPU decoder.
  - **SASS** on sm_80/90/120: registers 10/10/10 against the hand kernel's
    10/9/12.

- **`nsl_dropout_f32` is built by `nsl_kir::kernels::dropout`** in place of
  its hand-written constant (new-roadmap item 5).
  - **The kernel** is the hand kernel's sequence:
    - the 32-bit multiply-xorshift hash of `seed + i`;
    - `keep = hash < threshold`, unsigned and strict;
    - `out = x · (keep ? scale : 0)` with a bare `mul.f32`, so a dropped
      NaN stays NaN;
    - `mask = keep ? 1 : 0`.
  - **The gate.** `tests/dropout_kir_equivalence.rs` (12 tests) runs the
    frozen hand kernel and the KIR one on the CTA interpreter.
    - It requires identical global memory under two schedules and the
      restated hash's decision for every element.
    - The thresholds include keep-nothing, keep-everything and the
      runtime's p = 0.1 and 0.5. Seeds include one whose `seed + i`
      crosses 2^32.
    - A pair of thresholds at `hash(e7)` and `hash(e7) + 1` makes every
      hash mutant a deterministic kill.
    - It kills mutants of the bound, the block index, each element size and
      parameter slot, each multiplier and shift, the counter, the
      comparison (`<=`, signed), both selects' constants and operands, and
      the product.
  - **SASS** on sm_80/90/120: the same instruction mix. Registers are
    12/16/14 against 12/13/12, with no occupancy effect at 256 threads.

- **The 2-D-block row lookups are built by `nsl_kir::kernels::lookup`** in
  place of their hand-written constants (new-roadmap item 5):
  `nsl_embedding_f32`, `nsl_embedding_i32idx`, `nsl_gather_f32` and
  `nsl_gather_i32idx`.
  - **The kernels** are the hand kernels' sequence:
    - the row from `x` and the column from `y` of a 16 × 16 block;
    - the row bound, then the column bound;
    - the index, truncated from f32 (`cvt.rzi.u64.f32`) or sign-extended
      from i32 (`cvt.u64.s32`);
    - for the gather, the unsigned index bound, which also skips a
      negative i32 index;
    - one load and one store.
  - **The CTA interpreter models two-dimensional blocks.**
    - `run_cta_2d` runs a `launch.ntid` × `ntid_y` block with `%tid.y` and
      `%ntid.y`, numbering threads `x + y · ntid.x` for the warps and the
      schedule.
    - `run_cta` is the one-row case, so no existing gate changes.
    - It also gained `ld.s32`, `cvt.s64.s32`, `cvt.u64.s32` and
      `cvt.rzi.s64.f32`.
  - **The gate.** `tests/lookup_kir_equivalence.rs` (8 tests) runs the
    frozen hand kernels and the KIR ones under two schedules, on the
    runtime's 16 × 16 block and on an 8 × 4 one, where `%ntid.x` and
    `%ntid.y` differ.
    - It requires identical global memory and the lookup's formula.
    - The f32 indices are fractional, negative, NaN, at the bound, past it
      and infinite. The i32 ones are negative, past the bound, `i32::MIN`
      and `i32::MAX`.
    - It kills mutants of each bound, both block indices, `%tid.y`,
      `%ntid.y`, each element size, every 64-bit add and row stride, and
      the f32 truncation.
    - The i32 index read zero-extended is named as an equivalent mutant: a
      negative index is past every table either way.
  - **SASS** on sm_80/90/120: the same loads, stores and compares.
    - Registers are 16 against 14 for the embedding (14 for the i32 one on
      sm_120) and 14 against 12 for the gather.
    - The KIR address arithmetic (`mul.lo.u64 ·, 4`) becomes `IMAD.WIDE`
      where the hand kernels' `shl` became `LEA`.
    - There is no occupancy effect at 256 threads.

- **The int8 and int4 KV dequantization kernels are built by
  `nsl_kir::kernels::dequant`** in place of their hand-written constants
  (new-roadmap item 5): `nsl_dequant_int8_per_head_f32`,
  `nsl_dequant_int8_per_token_f32` and `nsl_dequant_int4_per_group_f32`.
  - **KIR gains `KirType::U8`**, an unsigned byte in a 32-bit `%r` register,
    as `U16` is for 16 bits: `.u8` loads and stores, `cvt.u32.u8`. The int4
    kernel reads its packed nibbles through it. The int8 pair loads `s8`
    through the existing `I8`.
  - **The kernels** keep the hand kernels' sequence:
    - int8: a sign-extending byte load and an exact `cvt.rn.f32.s8`, times
      the head's or the token's scale (a bare `mul.f32`);
    - int4: the low nibble first, then one `fma.rn` of nibble, scale and
      zero point.
  - **The gate.** `tests/dequant_kir_equivalence.rs` (13 tests) runs the
    frozen hand kernels and the KIR ones on the CTA interpreter. The
    interpreter gained `cvt.rn.f32.s16` and `cvt.u32.u8` for them.
    - It requires identical global memory under two schedules and several
      layouts, for every byte value and scales and zero points with signed
      zeros, subnormals, infinities and NaN.
    - It checks each formula bit for bit, and that the int4 result is
      fused, on a case where one rounding and two differ.
    - It kills mutants of the bound, the block index, every element size
      and parameter slot, the scale index arithmetic, the signed widening
      and every part of the nibble unpack.
  - **SASS** on sm_80/90/120: the same registers and floating-point
    instructions as the hand kernels.

- **The multi-tensor SR-BF16 AdamW step, `nsl_fase_fused_adamw_multi_bf16sr`,
  is built by `nsl_kir::kernels::optim::build_fase_adamw_multi_bf16sr`** in
  place of its hand-written constant (new-roadmap item 5). With it, every
  FASE AdamW kernel is KIR.
  - **One set of parts.** The kernel is the f32 multi kernel's flat-grid
    header (`multi_header`: `p = bptab[b]`, `e = bbtab[b] + tid`, bound on
    `ntab[p]`), the per-parameter SR step's bf16 load, AdamW body and SR
    tail, and a `u64` counter table (`ctrtab[p] + e`). It has neither of
    the f32 multi kernel's extras: no `mp_scale` and no `mp` zeroing. The
    f32 multi and per-parameter SR kernels were refactored onto the same
    helpers; their PTX is byte-identical to before.
  - **The gate.** `tests/fase_adamw_multi_bf16sr_kir_equivalence.rs` (13
    tests) runs the frozen hand kernel and the KIR one on the CTA
    interpreter over a ragged parameter list with an empty member.
    - It requires identical global memory under two schedules, with and
      without decay, under four `(key, ctrtab)` sets. One set's counter
      wraps `u64` inside a parameter.
    - Each parameter must be the host `sr_bf16` reference applied to the
      f32 step, at its own counter base. Crafted elements reach the
      saturating carry.
    - It also checks the batching contract: every parameter is
      byte-identical to the per-parameter KIR kernel run on it alone at
      `sr_ctr_base = ctrtab[p]`.
    - It catches mutants of the bound, both indices, every element size,
      every scalar and table slot, the counter add, each hash constant and
      shift, each mask and special value, every branch and each arithmetic
      operation.
  - **SASS** on sm_80/90/120: the same floating-point and memory
    instructions as the hand kernel, in fewer registers (20/20/22 against
    22/22/24). The address arithmetic differs by −2/+8/+22 instructions:
    KIR scales with `mul.lo.u64` where the hand kernel shifts.

- **Four data-movement kernels from `cuda/fused_kernels.rs` are built by
  `nsl_kir::kernels::data_movement`** in place of their hand-written
  constants (new-roadmap item 5): `nsl_bias_add_f32`, `nsl_gather_dim_f32`,
  `nsl_strided_copy_f32` and `nsl_slice_f32`.
  - **The kernels** keep the hand kernels' instruction sequences: the
    32-bit index widened and a 64-bit bound, and a bare `add.f32` for the
    bias. The gather truncates its f32 index with `cvt.rzi.u64.f32` and
    writes 0 past `gather_dim_size`. The strided walk is a KIR loop over
    `(dim, remaining, src_offset)` block parameters, with the zero-stride
    skip and the broadcast modulus. The slice adds `slice_start` on
    `slice_dim` with a select.
  - **The interpreter** gains `cvt.rzi.u64.f32`: toward zero, saturating,
    NaN to 0.
  - **The gate.** `tests/data_movement_kir_equivalence.rs` (9 tests) runs
    the frozen hand kernels and the KIR ones on the CTA interpreter.
    - It requires identical global memory under two schedules and each
      kernel's formula bit for bit.
    - The inputs: IEEE-corner values; gather indices that are fractional,
      negative, NaN, at or past the bound, or huge; and strided views that
      are contiguous, transposed, broadcast, zero-destination-stride or
      0-d.
    - It catches mutants of the bound, the block index, every f32 and
      table element size, the bias modulus, the gather's quotient,
      remainder and range test, the walk's zero-stride skip, quotient,
      remainders and increment, and the slice's dimension test and start.
  - **SASS** on sm_80/90/120: registers are equal or fewer (bias 16/18/20,
    gather 18/20/20, copy 26/26/26, slice 26/28/28). The instruction
    count is within 16, mostly in the emulated 64-bit divisions.

- **KIR gains a `U16` type and a `Bitcast` op. With them, the SR-BF16
  rounding probe and the single-parameter bf16 FASE AdamW step are built
  by `nsl_kir::kernels::optim` in place of their hand-written constants**
  (new-roadmap item 5).
  - **`KirType::U16`** carries raw 16-bit storage bits in a 32-bit `%r`
    register. A `.u16` load zero-extends, a `.u16` store writes the low
    half, and `Cast` to or from `U32` is `cvt.u32.u16` / `cvt.u16.u32`.
  - **`KirOp::Bitcast`** reinterprets the bits between the 32-bit scalars
    (`U32`/`I32`/`F32`) or between the 64-bit ones, printed `mov.b32` /
    `mov.b64`. The verifier's new `BitcastWidth` rejects any other pair.
  - **The kernels.** `nsl_sr_bf16_round_probe` and
    `nsl_fase_fused_adamw_step_bf16sr` share one stochastic-rounding tail
    (`sr_bf16_bits`): the splitmix64 dither, then saturate, ∞ and quiet-NaN
    branches that join through a block parameter. The step reuses the f32
    step's AdamW body, which the f32 single and multi kernels now share;
    their PTX is byte-identical to before.
  - **The gate.** `tests/sr_bf16_kir_equivalence.rs` (13 tests) runs the
    frozen hand kernels and the KIR ones on the CTA interpreter.
    - The inputs cover every f32 bit-pattern class, four
      `(key, counter base)` pairs (one wrapping `u64`) and the f32 step's
      hyperparameter sets.
    - It requires identical global memory under two schedules, and the
      host's `sr_bf16` reference bit for bit. For the step that is the f32
      step followed by the host rounding. Crafted elements exercise the
      saturating carry.
    - It catches mutants of every splitmix64 constant and shift, the
      dither mask, the key and counter, every mask and special value, each
      branch, the widening and truncating shifts, the bound, the block
      index and every element size.
  - **SASS** on sm_80/90/120: the step issues the hand kernel's
    floating-point instructions, with 16/16/18 registers against
    18/18/18. The probe keeps the hand kernel's registers (10/10/11). The
    rest is address arithmetic.

- **`nsl_tanh_f32` and `nsl_gelu_backward_f32` are built by
  `nsl_kir::kernels::elementwise` in place of their hand-written constants**
  (new-roadmap item 5). They move with the saturation fix listed under
  *Fixed*.
  - **The kernels** (`build_tanh`, `build_gelu_backward`) keep the hand
    kernels' arithmetic: bare, contractible operations, `ex2.approx`, then
    `div.approx.f32`. Past `|v| = 43.5` (`TANH_SATURATION`) they saturate.
  - **The gate.** `tests/tanh_gelu_backward_kir_equivalence.rs` (16 tests)
    runs the frozen hand kernels and the KIR ones on the CTA interpreter.
    - The hand kernels' failure reproduces on the interpreter.
    - Where the hand kernels were right (`|x| ≤ 43.5`, `|k(x)| ≤ 43.5`),
      it requires identical global memory under two schedules.
    - Past that point it pins the limits, and over the whole range it
      holds the kernels to the f64 formulas.
    - It catches mutants of the bound, the block index, every element
      size, the old clamp, both arms of every select, the quotient's
      operands and each constant.
    - `div.approx` → `div.rn` is a named equivalent mutant: the
      saturation keeps the divisor out of the flush range.
  - **The interpreter** models `div.approx.f32`'s documented flush range.
    For `2^126 < |b| < 2^128` the result is `a * ±0`: 0, or NaN for an
    infinite `a`.
  - **SASS** on sm_80/90/120: tanh's floating-point sequence is the hand
    kernel's, with one `FSETP.NEU`; ptxas turns the NaN `selp` into a
    predicated quotient. The adjoint's is the hand kernel's plus two
    `FSETP` and two `FSEL`. Registers are 12/14/12 (tanh) and 15/13/13
    (adjoint), against 10 and 14.

- **`nsl_div_f32` and `nsl_div_scalar_f32` are built by
  `nsl_kir::kernels::elementwise` in place of their hand-written constants**
  (new-roadmap item 5), as `BinaryOp::Div` and `ScalarOp::Div`, lowered to
  `KirOp::DivApprox`. The approximate division is kept on purpose: the fused
  kernels held bit-exact to decomposed chains divide the way these do.
  - **The gates.** The hand modules are frozen beside their families'
    (`elementwise_binary_hand.rs`, `elementwise_scalar_hand.rs`), and
    `elementwise_binary_kir_equivalence` / `elementwise_scalar_kir_equivalence`
    now cover the divisions: identical global memory under two schedules,
    in and out of place, IEEE-corner inputs and scalars; `div.approx`
    pinned in both modules with `div.approx` → `div.rn` a named equivalent
    mutant; swapped operands and a neighbour's operation caught.
  - **SASS** on sm_80/90/120: the same instruction count and
    floating-point multiset; registers within two of the hand kernels'.

- **`nsl_fase_fused_adamw_multi_f32` is built by
  `nsl_kir::kernels::optim` in place of its hand-written constant**
  (new-roadmap item 5, after the single-parameter step). It is the
  multi-tensor FASE AdamW launch: one flat grid over every parameter,
  bit-exact with the per-parameter steps.
  - **The kernel** (`build_fase_adamw_multi`) reads each parameter's
    θ/m/v/mp bases from device pointer tables and its element from the
    host-built block tables, keeps the per-operation rounding, branches
    around the Phase-B clip pre-scale at `mp_scale == 1.0`, and zeroes the
    accumulated gradient after the step.
  - **The gate.** `tests/fase_adamw_multi_kir_equivalence.rs` (13 tests)
    runs the frozen hand kernel and the KIR one on the CTA interpreter over
    five ragged parameters, one of them empty.
    - It requires identical global memory under two schedules and five
      hyperparameter sets (with and without decay and clip pre-scale), and
      AdamW rounded per operation with `mp` zeroed and every tail intact.
    - It catches mutants of the bound, the block and thread indices, the
      block-base add, all fifteen element sizes, every scalar and table
      slot, both branches, each add and multiply, the square root, the
      division and the zeroing store.
  - **SASS** on sm_80/90/120: the same floating-point instructions,
    identically ordered on sm_80. Registers are 20/20/20 against the hand
    kernel's 24/24/21.

- **`nsl_fase_fused_adamw_step_f32` is built by
  `nsl_kir::kernels::optim` in place of its hand-written constant**
  (new-roadmap item 5). This is the fused FASE-Deferred AdamW/Adam step,
  bit-exact with the decomposed update program.
  - **New KIR op.** `KirOp::DivApprox` prints `div.approx.f32` (f32 only;
    `ApproxDivNotF32` rejects any other type). KIR's `Div` is the IEEE
    `div.rn`, so the step could not move without it. It is also what the
    still hand-written `div.approx` kernels need: `nsl_div_f32`,
    `nsl_tanh_f32` and the other AdamW variants.
  - **The kernel** keeps the hand kernel's per-operation rounding (`.rn`,
    `sqrt.rn`, `div.approx`) and instruction order. Weight decay is a
    branch joined through a block parameter.
  - **The gate.** `tests/fase_adamw_step_kir_equivalence.rs` (12 tests)
    runs the frozen hand kernel and the KIR one on the CTA interpreter.
    - It requires identical global memory under two schedules and five
      hyperparameter sets (with and without decay), and AdamW rounded per
      operation.
    - It pins every mnemonic count. `div.approx` → `div.rn` and a dropped
      `.rn` are named equivalent mutants the pin exists for.
    - It catches mutants of the bound, the block index, the seven element
      sizes, each hyperparameter slot, the decay branch, each add and
      multiply, the square root and the division.
  - **SASS** on sm_80/90/120: the same floating-point instructions. The
    order is identical on sm_80; on sm_90/120 two independent multiplies
    trade places. Registers are 16/16/18 against the hand kernel's
    18/18/18.
- A finite-difference gradcheck of the CPU-naive attention backward oracles
  (`crates/nsl-test/tests/cpu_naive_backward_gradcheck.rs`) — roadmap
  tolerance audit, fifth slice.
  - **What it covers.** The tier-B2 GPU backward tests compare against
    `cpu_naive_backward_{dq,dkdv,proj}`. On CPU, those oracles were checked
    only by the following:
    - an inline copy of the dQ formula (non-causal, one head);
    - an `s = 1` dK/dV case;
    - a one-row projection smoke test.
  - **What the new test does.** It differentiates an independent f64
    forward by central differences at the f16 inputs. It uses two batches
    and two heads, causal and non-causal, with a random `dO`.
  - **Tolerances.** dQ/dK must agree within 2e-3 of the largest gradient
    (they read the f16 `O`; measured 4.6e-4). dV and the projection must
    agree within 1e-5 (measured 1.8e-7).
  - **Mutants.** Of 11 oracle mutants, the old tests missed 5: causal
    masking dropped from either oracle, dK built from K, dV with its row
    and column swapped, and the dV path dropped from dx. The gradcheck
    fails all 11.
- The CSHA reference backward's finite-difference gradcheck
  (`csha_reference_backward_finite_difference_gradcheck`) is exhaustive
  (roadmap tolerance audit, fourth slice). Every CSHA GPU backward test
  trusts `csha_reference_backward` as its oracle.
  - **The old test** probed 4 entries each of dx, dwq and dwk (never dwv)
    at an absolute 1e-2. It used one head, Adjacent RoPE, unit norm weights
    and `dO = ones`.
  - **It passed with three backward bugs:** Adjacent pairing under
    HalfSplit, packed rows rotated by their absolute position, and the norm
    weight dropped from the RMSNorm backward.
  - **The new test** perturbs every entry of x, wq, wk and wv, with an f64
    loss. It uses two heads, non-uniform norm weights and a random `dO`, in
    four configs: Adjacent; causal HalfSplit; RoPE off; and packed causal.
  - **Tolerance.** It asserts 2e-3 of each tensor's largest gradient; the
    worst measured is 2.7e-4.
  - **Mutants.** It fails all nine named mutants of the reference backward.
- A multi-step Lion gate (`e2e_lion_momentum_trajectory_is_exact`, fixture
  `examples/lion_optimizer_momentum_e2e.nsl`) pins the stdlib optimizer's
  momentum (roadmap tolerance audit, second slice).
  - The existing Lion gate takes one step from `m = 0`. There the update is
    `sign(g)` whatever `beta1`, `beta2` and the momentum update are, so it
    cannot see any of them.
  - The new fixture runs 8 steps through a gradient sign change and asserts
    the exact final weight (0.4, tolerance 1e-4). It fails the run if
    `beta1` and `beta2` are swapped, if the momentum is dropped from the
    update, if `m` is set to `g`, or if `m` is never updated. Each of these
    lands a whole `lr` away.
  - The smallest pre-sign value along the trajectory is about 0.016, far
    above f32 noise.
- The RoPE `rotate_half` pair is built as KIR: `nsl_rotate_half_f32`
  (`out[..h] = -in[h..]`, `out[h..] = in[..h]` over the last dimension) and
  the fused backward `nsl_rotate_half_neg_f32` (the negation on the other
  half) come from `nsl_kir::kernels::elementwise::build_rotate_half`
  (roadmap A2 step 11). The runtime builds them on first use
  (`cuda::kernels::rotate_half_module`) in place of the hand-written
  constants.
  `tests/rotate_half_kir_equivalence.rs` runs the frozen hand kernels and
  the KIR ones on the CTA interpreter over IEEE-corner values (NaN payloads
  included) and six shapes (last dimension 2 to 128, an odd half, ragged
  final blocks). It requires:
  - the same bytes in all of global memory;
  - the formula bit for bit;
  - `_neg` to be exactly the plain kernel's sign flip.

  It catches named mutants: the partner on the wrong side, the negation
  dropped or in the other arm, `<=` for `<`, the flat index for the row
  position, the index bound, the block index, and each element size. On
  sm_80/90/120 the SASS keeps the hand kernels' registers and 64-bit
  remainder call. The address arithmetic (`IMAD.WIDE` for `LEA`) adds 2
  to 8 instructions.
- `nsl_clamp_backward_f32` is built as KIR
  (`nsl_kir::kernels::elementwise::build_clamp_backward`), the last
  activation-style backward kernel to leave hand-written PTX apart from
  `nsl_gelu_backward_f32` (roadmap A2 step 11). The runtime builds it on
  first use (`cuda::kernels::clamp_backward_f32_ptx()`) in place of the
  hand-written constant.
  `tests/clamp_backward_kir_equivalence.rs` runs the frozen hand kernel and
  the KIR one on the CTA interpreter over IEEE-corner inputs and seven
  bound pairs: ordinary, one-sided infinite, a single point, reversed, and
  a NaN on either side. It requires:
  - the same bytes in all of global memory;
  - the formula bit for bit: an input on a bound passes the gradient, and a
    NaN passes nothing.

  It catches nine named mutants:
  - a strict comparison on either bound;
  - `or` for `and`;
  - either bound read as the other;
  - the select's arms swapped;
  - the input passed in place of the gradient;
  - the index bound relaxed, the block index ignored, and every element
    size nudged.

  On sm_80/90/120 the SASS has the hand kernel's instruction count, its 12
  registers and its comparison-and-select core. Only the address arithmetic
  differs.

- Nine activation-backward kernels are built by
  `nsl_kir::kernels::elementwise` (`BackwardOp`) in place of their
  hand-written constants (roadmap A2 step 11, eighth slice). They are the
  tape-AD `nsl_{relu,sigmoid,tanh,silu}_backward_f32`, the source-AD
  `nsl_{sigmoid,tanh,silu,gelu}_backward_srcad_f32` and the fused SwiGLU
  gate adjoint `nsl_swiglu_gate_backward_f32`.
  - The tape-AD kernels keep their bare arithmetic, so ptxas contracts
    exactly what it did before.
  - The source-AD kernels spell every derivative operation `.rn`, as they
    must to match the launches they replace.
  - `tests/elementwise_backward_kir_equivalence.rs` (13 tests) checks them
    against the frozen hand kernels. It requires the same bytes under two
    schedules over IEEE corners, the formula with every operation rounded,
    and the derivative each kernel names. It pins every arithmetic
    mnemonic's count to the hand module, and it catches mutants of the
    bound, the element sizes, every baked constant, each operation, relu's
    strict comparison and the gate's `up` read.
  - Disassembled on sm_75/80/90/120, eight of the nine issue the hand
    kernels' exact floating-point instruction sequence. The ninth, the
    SwiGLU gate on sm_80 and later, schedules its independent `grad * up`
    multiply at a different point; it has the same instructions and no
    `FFMA`.
  - The GELU slope drift gate now reads both built modules.
  - `nsl_gelu_backward_f32` (`div.approx`) stays hand-written.
    `nsl_clamp_backward_f32` follows once the interpreter models
    `and.pred`.

- KIR has explicitly rounded float arithmetic: `KirOp::{AddRn, SubRn,
  MulRn}` print `add.rn` / `sub.rn` / `mul.rn`. ptxas never contracts these
  into an `fma`, so a kernel that must match a decomposed computation bit
  for bit can be built on KIR (roadmap A2 step 11, seventh slice). The
  verifier holds them to `f32`/`f64` (`RoundedArithNotFloat`). The first
  users, `nsl_scalar_mul_add_inplace_f32` and
  `nsl_muon_scale_inv_frob_f32`, are now built in
  `nsl_kir::kernels::elementwise` in place of their hand-written constants.
  `tests/elementwise_rn_kir_equivalence.rs` requires the hand kernels' bytes
  and formula, and pins the `.rn` spellings, which the interpreter cannot
  observe. Disassembled, both kernels issue the hand kernels' exact
  floating-point instruction sequence on sm_80/90/120, with the same
  registers.

- The scalar-operand kernels `nsl_mul_scalar_f32`, `nsl_add_scalar_f32` and
  `nsl_sub_scalar_f32` are built as KIR in `nsl_kir::kernels::elementwise`
  (`ScalarOp`; roadmap A2 step 11, sixth slice). The runtime builds each on
  first use (`cuda::kernels::{mul,add,sub}_scalar_f32_ptx()`) in place of the
  hand-written constants. `tests/elementwise_scalar_kir_equivalence.rs` runs
  the frozen hand kernels and the KIR ones out of place and in place, over
  IEEE-corner inputs and eleven scalars. It requires the same bytes and the
  IEEE result. Registers are the hand kernels' 10 on sm_80/90/120.
  `nsl_div_scalar_f32` stays hand-written with `nsl_div_f32`
  (`div.approx.f32`). `nsl_scalar_mul_add_inplace_f32` and
  `nsl_muon_scale_inv_frob_f32` wait for an explicitly rounded (`.rn`)
  arithmetic form in KIR, which they need to keep ptxas from fusing their
  multiply and add.

- `nsl_gelu_f32` is built as KIR in `nsl_kir::kernels::elementwise` (roadmap
  A2 step 11, fifth slice), now that its slope is fixed. It computes
  `x * sigmoid(k * x)` with `k = GELU_SLOPE` (`0f3FD9DB23`, 1.702). The
  runtime builds it on first use (`cuda::kernels::gelu_f32_ptx()`) in place
  of `GELU_F32_PTX`. `tests/elementwise_unary_kir_equivalence.rs` gains it
  in every test, against the frozen fixed hand kernel. Among its mutants it
  catches the slope put back to 1.7. The `gelu_slope_drift` gate now reads
  the forward slope from the KIR module and holds it to the hand-written
  source-AD backward's. Registers are 12/12/11 against the hand kernel's
  11/11/10 (sm_80/90/120). `nsl_tanh_f32` is the unary family's last hand
  kernel.

- Twelve unary elementwise kernels are built as KIR in
  `nsl_kir::kernels::elementwise` (roadmap A2 step 11, fourth slice):
  - `nsl_{neg,relu,exp,log,sqrt,abs,sign,sigmoid,sin,cos,silu}_f32`
  - `nsl_clamp_f32`

  Each keeps the hand kernel's instruction sequence. The runtime builds them
  on first use (`cuda::kernels::*_f32_ptx()`) in place of the hand-written
  constants. `tests/elementwise_unary_kir_equivalence.rs` runs both on the
  shared PTX interpreter, which learned `neg.f32`, `abs.f32` and `min.f32`,
  out of place and in place over IEEE corner cases. It requires the same
  bytes as the hand kernels and the kernels' formula. Registers are 10–12
  against the hand kernels' 10–12 (sm_80/120). Two kernels stay
  hand-written: `nsl_tanh_f32` divides with `div.approx.f32`, and
  `nsl_gelu_f32` multiplies by 1.7 where its backward uses 1.702, so it
  gets fixed in place first.

- The binary elementwise kernels `nsl_add_f32`, `nsl_sub_f32` and
  `nsl_mul_f32` are built as KIR in `nsl_kir::kernels::elementwise` (roadmap
  A2 step 11, third slice). The runtime builds each module on first use
  (`cuda::kernels::{add,sub,mul}_f32_ptx()`) in place of the hand-written
  `{ADD,SUB,MUL}_F32_PTX` constants. `tests/elementwise_binary_kir_equivalence.rs`
  runs the frozen hand kernels and the KIR ones on the shared PTX interpreter,
  out of place and in place, over IEEE corner cases, and requires the same
  bytes in all of global memory and the IEEE result. The kernels take the
  hand kernels' 12 registers on sm_80/90/120. `nsl_div_f32` stays
  hand-written: it divides with `div.approx.f32`, and KIR's f32 division is
  `div.rn.f32`, so moving it would change GPU division results.
  `cuda/kernels.rs` stays in the hand-PTX freeze until its last kernel moves.

- The CSHA Tier B.1 pre-pass kernels (`csha_tier_b1_prepass_x`, RMSNorm +
  narrow + chunkify, and `csha_tier_b1_prepass_w`, narrow + col-major
  chunkify) are built as KIR in `nsl_kir::kernels::tier_b1_prepass`
  (roadmap A2 step 11, second slice). The runtime builds each module on
  first use in place of the hand-written `CSHA_TIER_B1_PREPASS_{X,W}_PTX`
  (now `csha_tier_b1_prepass_{x,w}_ptx()`), so `cuda/tier_b1_prepass.rs`
  leaves the hand-PTX freeze (`ci/hand-ptx-manifest.txt`: 58 → 57 files).
  `tests/tier_b1_prepass_kir_equivalence.rs` runs the frozen hand kernels
  and the KIR ones on the shared PTX interpreter (which learned
  element-typed `.shared` blocks addressed by name, `div.approx.f32` and
  `cvt.rn.f32.u64`) and requires the same bytes in all of global memory, an
  f64 RMSNorm reference for X and the exact layout for W. The X kernel's
  mean square is now `div.rn.f32` (KIR's f32 division) where it was
  `div.approx.f32`. The kernels target the KIR floor (`sm_70`, was
  `sm_80`) and take 10–24 registers where the hand ones took 10–24
  (sm_80/90/120).

- The strided run-copy kernels behind `nsl_tensor_contiguous`'s fast path
  (`nsl_scopy_{run,run4,bcast,bcast4}_f32`) are built as KIR in
  `nsl_kir::kernels::strided_copy` (roadmap A2 step 11, first slice). The
  runtime builds their module on first use in place of the hand-written
  `STRIDED_COPY_RUN_PTX`, so `cuda/strided_copy.rs` leaves the hand-PTX
  freeze (`ci/hand-ptx-manifest.txt`: 59 → 58 files).
  `tests/strided_copy_kir_equivalence.rs` launches the frozen hand module
  and the KIR one over the whole two-dimensional grid on the shared PTX
  interpreter (which learned `%nctaid.y`, `v4.f32` loads and stores, and a
  label sharing its instruction's line) and requires the same bytes in all
  of global memory and the exact copy. The kernels target the KIR floor
  (`sm_70`, was `sm_80`) and take 14–24 registers where the hand ones took
  16–24 (sm_80/90/120).

- The CPKD fused KL-CE distillation kernels (`nsl_fused_kl_ce_*`, forward
  and backward) are built as KIR (roadmap A2 step 10), so
  `cpkd_fused_loss.rs` no longer writes PTX text and leaves the hand-PTX
  freeze (`ci/hand-ptx-manifest.txt`: 60 → 59 files).
  `tests/cpkd_fused_loss_kir_equivalence.rs` runs the frozen hand kernels
  and the KIR ones on the shared PTX interpreter (which learned
  `rcp.approx.f32`) and requires the same bits in the loss, the three LSEs
  and the student's gradients, and agreement with the crate's f64
  references. The kernels target the KIR floor (`sm_70`).

- The fused linear-CE backward (`nsl_fused_linear_ce_backward_*`) is built
  as KIR (roadmap A2 step 10, third slice), one builder for f32, f16 and
  bf16. `fused_linear_ce.rs` no longer writes PTX text and leaves the
  hand-PTX freeze (`ci/hand-ptx-manifest.txt`: 61 → 60 files).
  `tests/fused_linear_ce_bwd_kir_equivalence.rs` runs the frozen hand
  kernels and the KIR one on the shared PTX interpreter (which learned
  `red.add.f32`, run in the schedule's thread order) and requires the same
  bits in `dx`, `dW` and `dbias`, and an f64 reference's gradient. The
  backward byte-identity snapshot is re-blessed to the KIR module.

- The fused linear-CE large-vocab forward pair
  (`nsl_fused_linear_ce_fwd_large_{partials,finalize}_*`) is built as KIR
  (roadmap A2 step 10, second slice): one builder per kernel for f32, f16
  and bf16, replacing six hand-assembled PTX kernels.
  `nsl_kir::backend_ptx::lower_kir_module_to_ptx` lowers several kernels
  into one module under one header, which the launcher loads as before.
  `tests/fused_linear_ce_large_kir_equivalence.rs` launches Kernel A over
  its two-dimensional grid and then Kernel B, hand and KIR, on the shared
  PTX interpreter (which learned `%ctaid.y` and 64-bit signed arithmetic),
  and requires the same bits in all of global memory, partials included,
  and an f64 reference's loss and log-sum-exp; its mutation tests have no
  equivalent mutant. The module targets the KIR floor (`sm_70`; bf16 uses
  `sm_80` and ISA 7.8, where the hand bf16 module declared ISA 8.0).
- The fused linear-CE v1 forward kernel (`nsl_fused_linear_ce_{f32,f16,bf16}_*`)
  is built as KIR (roadmap A2 step 10, first slice). It was three
  hand-assembled PTX kernels, one per dtype; one KIR builder now makes all
  three, keeping their control flow, barriers and floating-point order,
  including the rounding of each logit to the storage dtype in the shared
  tile. `tests/fused_linear_ce_fwd_kir_equivalence.rs` runs the frozen hand
  emitters and the KIR one on the shared PTX interpreter across the three
  dtypes, ragged and exact vocab tiles, ignored rows and a target past the
  vocab. It requires the same output bits and an f64 reference's loss and
  log-sum-exp, and names the mutants that cannot change them. The kernel
  targets the KIR floor (`sm_70`; bf16 uses `sm_80` and ISA 7.8), and the
  two v1 forward byte-identity snapshots are re-blessed to the KIR module.
  The large-vocab pair and the backward follow in their own slices.
- The CFIE persistent decode-block kernel (`nsl_cfie_decode_block`) is
  built as KIR (roadmap A2 step 9, its last slice). It was
  hand-assembled PTX for a whole layer's decode step in one CTA: RMSNorm,
  the Q/K/V projections with RoPE, the f16 KV append, flash-decode
  attention, W_o, RMSNorm and the silu FFN. Its attention now reuses the
  decode-attention kernel's KIR sections, one head at a time, and its
  RMSNorms the spec sampler's sum-of-squares tree.
  `tests/cfie_persistent_kir_equivalence.rs` runs the frozen hand emitter
  and the KIR one on the shared PTX interpreter across GQA and MHA
  geometries and sequence lengths over every attention tile edge. It
  requires the same bytes in the output row and the KV pool, checks both
  against `cpu_reference`, and names the four barriers that guard nothing.
  KIR gains `KirOp::Exp2` (a bare `ex2.approx.f32`) for the RoPE
  frequency. `DecodeBlockConfig::sm_version` is gone, and
  `cfie_persistent_ptx.rs` leaves the hand-PTX freeze (62 files to 61):
  every CFIE kernel is KIR now.
- The CFIE fused decode-sample kernel (`nsl_cfie_fused_sample`) is built
  as KIR (roadmap A2 step 9, sixth slice). It was hand-assembled PTX:
  RMSNorm, the LM-head matvec over vocab tiles, a replace-min top-k list,
  and a greedy argmax or a softmax, optional nucleus filter and
  xorshift64* multinomial draw, with an optional grammar bitmask. It now
  reuses the spec sampler's KIR sections and the rejection kernel's PRNG
  draw. `tests/cfie_sample_kir_equivalence.rs` runs the frozen hand
  emitter and the KIR one on the shared PTX interpreter across greedy,
  top-k, top-k + nucleus and multinomial programs, with and without the
  RMSNorm and the grammar mask. It requires the same output bits and
  `cpu_reference`'s token, and names the mutants that cannot change the
  token. `FusedSampleKernelConfig::sm_version` is gone, and
  `cfie_sample_ptx.rs` leaves the hand-PTX freeze (63 files to 62).
- The CFIE tree-mask verify attention kernel (`nsl_cfie_spec_verify_attn`)
  is built as KIR (roadmap A2 step 9, fifth slice). It was hand-assembled
  PTX: the decode-attention flash loop written out once per tree node,
  plus a tile over the appended draft rows that masks each node's
  non-ancestors with a baked 64-bit immediate. The decode-attention KIR
  builder is now a set of sections (entry, Q row load, prefix tile loop,
  one tile, output publish), and the verify kernel is those sections per
  node plus one masked tile. `tests/cfie_spec_verify_kir_equivalence.rs`
  runs the frozen hand emitter and the KIR one on the shared PTX
  interpreter. It requires the same output bits, checks the answer
  against the CPU reference, and names the two barriers per node that
  guard nothing. `VerifyAttentionConfig::sm_version` is gone, and
  `cfie_speculative_ptx.rs` leaves the hand-PTX freeze (64 files to 63).
- The CFIE speculative rejection-sampling kernel (`nsl_cfie_spec_reject`)
  is built as KIR (roadmap A2 step 9, fourth slice). It was hand-assembled
  PTX: a serial walk that accepts or rejects each drafted token and, at
  the first rejection, samples the correction from the Leviathan residual
  with an xorshift64* PRNG. `tests/cfie_speculative_kir_equivalence.rs`
  runs it through the frozen hand emitter and the KIR one on the shared
  PTX interpreter, requires the same output bits, and requires the CPU
  reference's answer exactly. Its cases reach every branch of the kernel.
  `RejectionConfig::sm_version` is gone.
- The CFIE speculative-decoding sampler kernels are built as KIR (roadmap
  A2 step 9, third slice): the draft greedy sampler
  (`nsl_cfie_draft_sample`) and the target prob-row writer
  (`nsl_cfie_verify_probs`). Both are built from the same KIR sections, so
  the arithmetic order the self-speculation anchor needs identical in the
  two kernels is written once. `tests/cfie_spec_sampler_kir_equivalence.rs`
  runs both through the frozen hand emitter and the KIR one on the shared
  PTX interpreter. It requires the same output bits, checks the answers
  against the CPU references, and pins the anchor itself: the draft's
  probability equals the verify row at the drafted token, bit for bit.
  The hand-PTX freeze drops from 65 files to 64.
  `SpecSamplerConfig::sm_version` is gone: the modules target the KIR floor
  and the driver compiles them forward.
- `PoolGuard` restores the pool selector on the device slot it armed,
  rather than on whichever slot is current when it drops. It records
  `context::placement_slot()` when it arms and restores through
  `with_placement_in(slot, ..)`. While the registry has one slot the two are
  the same slot. Once roadmap A4 step 5 lets a thread switch devices, the
  other spelling would put the old pool back on the wrong device and leave
  the armed one pinned. `pool_guard_restores_the_slot_it_armed` pins it.
- The allocator's placement channel is per (thread, device) rather than
  per thread (roadmap A4 step 4b, completing step 4). Two things steer the
  next allocation on a thread: the persistent/transient pool selector
  (`CURRENT_POOL`) and the transient arena's pin (`PIN` / `PLACED_AT`).
  Both were `thread_local!` cells. They now live in the context's
  per-thread slot as one `Placement`, beside the streams and the capture
  state. Reaching the placement never creates a CUDA context, so a
  CPU-only program in a CUDA-featured binary still runs on a machine with
  no driver. Behaviour is unchanged while the registry has one slot.
- The CFIE per-layer KV-quant decode-attention kernels are built as KIR
  (roadmap A2 step 9, second slice). They were hand-assembled PTX, one
  kernel per layer with its K and V load paths specialized to that layer's
  precision. They now share the base decode-attention kernel's KIR builder
  (`build_flash_decode`) over a pool of baked per-half byte offsets, each
  half read as f16 or as int8 dequantized by its runtime scale. The
  hand-PTX freeze drops from 66 files to 65.
  `tests/cfie_kv_quant_kir_equivalence.rs` runs every layer of four
  mixed-precision pools through the frozen hand emitter and the KIR one on
  a PTX interpreter and requires the same output bits. The interpreter is
  now shared with the base kernel's gate.
  `QuantDecodeAttentionConfig::sm_version` is gone: the modules target the
  KIR floor and the driver compiles them forward.

- CUDA-graph capture state is per (thread, device) rather than per thread
  (roadmap A4 step 4a). The capture state machine was four `thread_local!`
  cells: the active region, the per-region states holding the captured
  `CUgraphExec`s, the occurrence counters and the nested-begin depth. It now
  lives in the context's per-thread slot, next to the compute stream it
  captures on. The `cuFuncGetParamInfo` cache is keyed by `CUfunction`, and
  moves from a process static onto the device context. Behaviour is unchanged
  while the registry has one slot.
- The CUDA caching allocator is per device (roadmap A4 step 3d, the last
  slice of step 3). It was one process-wide `CACHING_ALLOCATOR` static whose
  free lists held device pointers, so a second device's blocks would have
  been filed with the first's; each device context now owns its own.
  `caching_allocator::allocator()` serves the alloc and free paths;
  `allocator_if_initialized()` serves the `nsl_gpu_*` stats rows, the
  per-step reset, the allocation summary and the `NSL_MEMSTATS` report,
  which must answer zero rather than create a context in a CPU-only run of
  a CUDA-featured binary. The lock-order rule is restated on the context as
  what the code does: the allocator's mutex is a leaf, never held while
  another of the context's mutexes is taken, and a source check keeps the
  allocator's own methods lock-free.

- The GPU slab and the transient arena are per device rather than per process
  (roadmap A4 step 3c). Both are a device base pointer plus an extent, so
  both now live on the device's context, behind a new `device_region::Region`
  — plain atomics rather than the context's cache map, because the arena's
  range check runs at the top of every device free and its base is read once
  per wrapped op.

- The GPU resource caches are per device rather than per process (roadmap A4
  step 3b). The BF16 weight-image cache, the strided-copy resident-plan memo,
  Tier B.1's chunkified-weight cache and the small-metadata upload cache all
  hold device pointers; each now lives on its own device's context. Two of
  them had carried the device ordinal in their key for exactly that reason,
  and drop it — the map an entry is found in *is* the device.

- `FP8_SCALES` stays process-global, unlike the four caches above: it holds a
  scale per tensor keyed by a process-unique host pointer rather than any
  device state, `fp8.rs` is not CUDA-gated, and its removal hook runs on every
  tensor free — where forcing CUDA initialisation would abort a pure-CPU run
  of a CUDA-featured binary on a machine with no GPU.

- The cuBLAS and cublasLt handles are per device rather than per process
  (roadmap A4 step 3a). The cuBLAS handle, the cublasLt handle, its device
  workspace and its per-shape plan cache move onto the device context — each
  binds the CUDA context current at its creation, so a second device could
  not have shared them. Each is still created exactly once, now once per
  device. `RESOLVED_MATH_MODE` deliberately stays process-global: it caches
  an env read and exists so the handle and the transpose-dispatch coupling
  cannot disagree about the math mode.

- `CudaContext::with_cache` — the device-level counterpart to the
  per-(thread, device) `with_workspace` added in step 2. A cache shared by
  every thread on a device wants a lock rather than thread affinity, so this
  one hands out `&mut T` under the context's mutex; both are keyed by type so
  a cache's own types stay declared where they are used.

- CUDA streams and kernel workspaces are per **(thread, device)** rather
  than per thread (roadmap A4 step 2). The three named streams — the
  blocking compute stream, the non-blocking offload transfer stream and the
  inspect stream — and the five persistent device-pointer workspaces (the
  two fused-AdamW multi tables, the cross-entropy scratch, the Muon stats
  buffer and the batched Newton-Schulz workspace cache) were eight separate
  `thread_local!` cells across three modules; they are now one slot on the
  device context's `StreamPool`, keyed by registry slot. Thread affinity is
  unchanged and still load-bearing (two blocking streams do not synchronise
  with each other, so only the launching thread may record ordering events
  against its work); what is added is device affinity, so a second device
  will get its own streams and scratch instead of sharing device 0's.
  `current_stream()`, `transfer_stream()` and `current_inspect_stream()`
  are shims over the pool and no call site changed.

- `StreamLease` — a non-blocking stream borrowed from the device context for
  bounded work that should not serialise behind compute, returned to a free
  list on drop and recycled — together with the pool's `record` / `wait`
  event helpers, which reuse completion events instead of creating and
  destroying one per use. The weight-streaming prefetch is the first user,
  behind `NSL_WS_PREFETCH_LEASE=1`; with the switch off (the default) it
  shares the transfer stream exactly as before. The weight-stream arena's
  teardown drains the lease pool unconditionally, so the two modes differ in
  overlap and never in safety.

- The runtime's CUDA driver state is a per-device value rather than a
  process singleton (roadmap A4 step 1). `cuda::context::CudaContext` holds
  the `CUdevice`, the primary `CUcontext`, the PTX module and resolved-
  function caches, the deferred-free queue and its recycled-event pool, the
  `cuMemAllocAsync` support probe and the two allocation-tracking sets —
  every piece of state that names a device handle and would otherwise be
  shared if a second device existed. Contexts live in a registry
  (`static DEVICES`) reached through `context::current()`, chosen over
  threading a handle onto every FFI call because each `NslTensor` already
  carries the `device` byte that says which context an op needs. The
  registry has one slot in this step and binds the same ordinal the
  singleton did, so behaviour is unchanged; `cuda::inner`'s existing doors
  (`ensure_context`, `current_device_ordinal`, `detect_sm_version`,
  `async_alloc_enabled`, the deferred-free helpers) became shims and no
  call site changed.

- User `kernel` blocks compile through KIR on every target (roadmap A2
  step 3): `kernel_lower.rs` is the one AST → KIR front door, and it now
  lowers stores (`out[i] = v`, `out[i] += v`), `if`/`elif`/`else`,
  `for j in range(...)` (one to three arguments with a literal step, or
  `a..b` / `a..=b`), `while`, `break`, `continue`, a bare `return`, and
  assignment to a `let`-declared local (`x = v`, `x += v`) — a local
  reassigned inside a branch or a loop body reaches the join or the loop
  header as a block parameter, so the IR stays SSA without a phi. The
  index builtins take an optional literal dimension (`thread_id(1)`), and
  `thread_id_y()`, `block_id()`, `block_id_y()` join `block_dim()`,
  `global_id()` and `sync_threads()`; `%` (integers), `and` / `or` on
  comparisons and `==` / `!=` are accepted. Every kernel is verified
  before it is printed, and a construct outside the set is refused with
  the innermost node's span. `@autotune` substitutes its constants into
  the AST (`kernel_lower::substitute_constants`) before lowering, so a
  tile size can be a loop bound. The direct AST → PTX `KernelCompiler`
  (`crates/nsl-codegen/src/kernel.rs`) is deleted — the hand-PTX manifest
  is 70 members — and `tests/snapshot_tests.rs` pins the PTX of every
  shape the lowering accepts (`kernel_block_*`), which
  `tests/kernel_block_ptxas.rs` assembles in CI's cuda lane. The AMDGPU /
  Metal / WGSL printers have no control flow yet, so a kernel whose KIR
  passes block arguments is refused on those targets rather than printed
  with a comment where the edge should be.
- The four precision-cast kernels are KIR (roadmap A2 step 7).
  `nsl_kir::kernels::cast` describes f32 <-> bf16 and f32 <-> f16 as one
  grid-stride loop each — a `U64` induction variable carried as a block
  parameter, so a tensor of more than 2^32 elements is cast to the end
  rather than modulo 2^32 — and `nsl-runtime` builds them from that
  description on first use, behind a `OnceLock` that keeps the PTX at a
  stable address for `kernel_launch`'s module cache.
  `crates/nsl-codegen/src/precision_cast_ptx.rs` (436 lines of
  `push_str`) and the four `static` PTX strings `nsl-runtime` carried
  alongside it are deleted, and with them the byte-for-byte parity test
  that existed to hold the copy to the emitter and the `__test_runtime_*`
  hooks `nsl-runtime` re-exported to feed it. The runtime could not call
  the emitter — `nsl-codegen` depends on `nsl-runtime`, so the reverse
  edge is a cycle — which is why the bytes were duplicated; `nsl-kir` is
  a leaf crate, so there is now one description and no copy. The
  hand-PTX freeze list drops from 71 files to 69.
  Two header changes come with the move, both widening the set of devices
  the modules load on: the bf16 pair emits `.version 7.8` (the ISA level
  the bf16 `cvt` mnemonics actually require) where the hand path pinned
  `8.0`, and the f16 pair emits `.target sm_70` where it pinned `sm_80`.
  Equivalence is proved by execution rather than by inspection:
  `precision_cast_kir_equivalence` freezes the four modules the deleted
  emitter produced and runs both them and the KIR modules on a PTX
  interpreter over six launch geometries, asserting the same destination
  bytes and — separately — that those bytes match an independent
  reference cast. The interpreter rejects any mnemonic it does not model,
  so a silently-skipped instruction cannot make the comparison vacuous.

- The CFIE decode-attention kernel is KIR (roadmap A2 step 9, first
  slice). `cfie_decode_attention::build` describes the flash-decode kernel
  — the tile loop, its dot, max, exp-sum and P*V loops, the running max,
  sum and accumulator — with block parameters for every loop-carried value
  and an `SmemLayout` of four f32 regions at the hand kernel's offsets; the
  verifier checks it before `nsl_kir` prints it. `kv_strides` is the one
  place the pool strides are computed, for the kernel, its `//` header and
  the sibling kernel test that used to read them back out of hand-named
  registers. The grammar mask's initialized `.global` array is printed by
  `nsl_kir::backend_ptx::global_byte_array`, byte for byte as before. The
  hand-PTX freeze list drops from 68 files to 66. Equivalence is proved by
  execution: `cfie_decode_attn_kir_equivalence` keeps the deleted emitter
  verbatim as a fixture and runs both modules on a PTX interpreter that
  executes a whole CTA cooperatively (a `bar.sync` releases when every
  thread waits at it) under two thread schedules, asserting identical
  global memory over four geometries and twelve calls, agreement with
  `cpu_reference`, and that deleting any barrier, nudging any baked stride
  or the softmax scale, or dropping the tail-tile clamp is caught.
  `tests/cfie_decode_attn_ptxas.rs` assembles the module for sm_75 through
  sm_120 in CI's cuda lane. The KIR printer now declares `shared_mem` for
  a kernel whose shared memory is a region layout; nothing had, because no
  such kernel had reached the printer.

- KIR register allocation (roadmap A2 step 5): `nsl_kir::regalloc` gives
  every value a register class from its type (`RegClass::of`) and a dense
  index by linear scan over live intervals on the block-order
  linearisation (block-level liveness over the CFG, so a loop-carried
  value keeps its register through the whole loop; a block parameter is
  live at every incoming edge's terminator, where the edge copy writes
  it). The PTX printer renames its `%<class><VarId>` names through the
  allocation as a last pass and declares each class at its allocated
  count — a kernel with N values no longer declares four to five N
  registers — `GlobalId` lowers through named `%gid0`/`%gid1` scratch
  instead of registers at `dst + 1000`, `Bool` values report the
  predicate class, and `KirBuilder::set_launch_bounds` /
  `set_max_registers` print `.maxntid` / `.minnctapersm` / `.maxnreg` on
  the entry. `KernelIR::register_pressure()` is the per-class count. The
  four KIR-generated PTX snapshots are re-blessed with the dense numbering.
- The KIR scalar ISA (roadmap A2 step 4), the instruction families the
  hand-PTX estate's index math, reductions and 16-bit paths are made of:
  `And`/`Or`/`Xor`/`Not`, `Shl`/`Shr` (arithmetic for signed types),
  `Rem`, `Min`/`Max`, `Rcp`/`Rsqrt`, `WarpShuffle` in a struct form with
  `Down`/`Up`/`Xor`/`Idx` modes and a segment width, `Vote`
  (`Any`/`All`/`Ballot`), `LaneId`/`WarpId`, `LoadVec`/`StoreVec` (2 or 4
  pointee-typed values, one scalar per lane), `CastRounded { mode }`, and
  `Predicated { pred, negate, op }` for a guarded side effect (a
  predicated definition is refused: it would be a partial SSA
  definition). `Cast` now prints the rounding modifier PTX requires
  (`.rn` for a float result that can round, `.rzi` for float → int; it
  printed `cvt.bf16.f32`, which ptxas rejects), `I32`/`I64` print as
  `.s32`/`.s64` (they printed `.i32`/`.i64`, which PTX does not have; the
  one test that pinned that spelling is corrected), `Select` is typed
  (`selp.f32`/`.f64`/`.b64`/`.b16`, and a predicate select as `and`/`or`
  over the predicate class), the 16-bit register class is `.b16` and
  16-bit loads and stores are `.b16` (`ld.global.bf16` is not an
  instruction), and a kernel that requires `FeatureSet::BF16_ARITHMETIC`
  (any bf16 value or conversion) prints `.version 7.8` / `sm_80`. The
  verifier types every new op (rule 4b) and refuses a 3-wide vector op or
  a predicated value (rule 8). `crates/nsl-codegen/tests/kir_scalar_isa_ptxas.rs`
  assembles one kernel using every family in CI's cuda lane.
- KIR block parameters (roadmap A2 step 2): a loop-carried value is now
  expressible in KIR without phi nodes. `KirBlock::params`
  (`KirBuilder::add_block_param`) define SSA values at block entry, and
  every edge (`KirEdge { target, args }`, now the payload of
  `KirTerminator::Branch` / `CondBranch`; `block.into()` is an argument-less
  edge) passes one value per parameter. Verifier rule 7 holds the argument
  count and types to the target's parameters and refuses parameters on the
  entry block; block parameters take part in the SSA and dominance rules.
  The PTX printer implements an edge as a parallel copy into the parameter
  registers before the jump, with a per-class `%edge_*` scratch register for
  a swap and a `BB<n>_else` label when a conditional branch's edges carry
  arguments; kernels without block parameters print byte-identically. The
  AMDGPU, Metal and WGSL printers mark edge arguments as unhandled rather
  than dropping them. `crates/nsl-codegen/tests/kir_block_params_ptxas.rs`
  assembles a grid-stride loop with `ptxas` in CI's cuda lane, and
  `snapshot_tests.rs` pins its PTX.
- Design spec for the rest of roadmap A2,
  `docs/superpowers/specs/2026-09-09-a2-kir-v2-design.md`: what has
  landed (the freeze, the verifier, the async-copy and tensor-core ops),
  the 15.3K-line hand-PTX estate and what it uses that KIR cannot yet say
  (loop-carried values, the integer/bitwise ISA, 16-bit memory and cast
  rounding, vector memory, predicated side effects), the design of each
  addition with its verifier rule (block parameters rather than phi,
  per-class dense register numbering by linear scan with
  `register_pressure()`, a typed `SmemLayout` promoted from FA v2's
  offset functions, shape- and dtype-parameterised MMA), KIR as a leaf
  crate `nsl-kir` so the runtime's 6.0K lines of kernels can build on it,
  the three proof levels that replace "bit-identical PTX" (normalised-text
  identity, SASS-baseline equivalence, the kernel's device tests), and
  thirteen steps from the crate split to the FA v1 deletion.
- Design spec for the roadmap A4 endgame,
  `docs/superpowers/specs/2026-09-09-a4-cuda-context-design.md`: what the
  CUDA singleton is today (`CudaState`'s four fields plus about 25 sibling
  statics and thread-locals that hold device state), the per-device
  `CudaContext` (module caches, a `StreamPool` with leased copy streams,
  cuBLAS/cublasLt, the caching allocator, the free machinery, the
  device-pointer caches and workspaces, graph-capture state) in a registry
  keyed by the tensor `device` byte with a per-thread current device — no
  new parameter on any ABI row — the compatibility shims that keep the
  ~110 `ensure_context()` callers unchanged, which of the 30 thread-locals
  fold into the context, the session object and the thread-affine cells
  that stay, the two new `[cuda]` rows (`nsl_cuda_device_count`,
  `nsl_cuda_set_device`), in-process SPMD, and seven gated steps.
- Nightly frontend fuzzing (roadmap T1): `.github/workflows/fuzz-nightly.yml`
  runs the `lex` and `parse` cargo-fuzz targets from `fuzz/` every night
  (06:30 UTC; on `workflow_dispatch` with a per-target time budget; and
  as a 120 s smoke on a pull request that touches `fuzz/` or the workflow)
  on the nightly toolchain, seeded from `fuzz/corpus/<target>/`, with the
  documented `-max_len=4096 -timeout=10 -rss_limit_mb=4096` flags. A
  reproducer fails the lane and is uploaded with the fuzzer log. The
  `fuzz_seeds` stable test remains the per-PR gate; this is the
  coverage-guided search that feeds it.
- Design spec for the roadmap A1 endgame,
  `docs/superpowers/specs/2026-09-08-a1-train-plan-ir-design.md`: the
  `TrainPlan` mid-level IR (configuration, parameter facts, tapes and
  technique plans as plain data; Cranelift handles kept apart in an
  `EmitState`), the `TrainPass` trait with a single `PASS_ORDER` table
  mapped onto today's seventeen planning sites, the technique-free
  `emit_train_plan`, and the five snapshot-gated steps from the peeled
  driver to that shape.
- Design spec for the roadmap A3 endgame,
  `docs/superpowers/specs/2026-09-08-a3-abi-extern-table-design.md`: one
  X-macro table of the ~370 runtime functions the codegen calls in
  `nsl-abi`, rendered into the codegen's Cranelift declarations and into
  `rustc`-checked signature assertions in the runtime (replacing the
  text-parsing cross-check), the C-header and Python-mirror generators
  behind `assert_eq!` gates, and the three moves — `nsl-log`, the wire
  formats, a feature-gated runtime dependency — that drop the codegen →
  runtime edge; six gated steps.

- Runtime logging front door (roadmap C3): `nsl_log!(LEVEL, "target", …)`
  in nsl-runtime emits a `tracing` event per diagnostic line; the crate's own
  subscriber (`src/log.rs`) keeps stderr byte-identical to the `eprintln!` it
  replaces and mirrors each line into the `NSL_EVENTS` stream as a `log`
  event (`level`, `target`, `message`). A host with its own global
  subscriber receives the lines as events instead. The bracketed-marker
  family (`[zero3]`, `[cuda-graph]`, `[weight-stream]`, `[arena]`,
  `[sr-bf16]`, `[fused-lce-gemm]`, `[nsl-profiler]`, `[mem-trace]`,
  `[nsl-tcp]`, `[nsl-trace]`, `[tape-trace]`, `[scope]`; 133 sites) and the
  `nsl: …` family (292 sites, target `nsl`, `ERROR` before an abort or exit
  and `WARN` where the entry point returns) are migrated; the stderr path
  allocates nothing, so the out-of-memory line still prints. New dependency
  `tracing` (std only, with `tracing-core`).
- Runtime logging, step 3 (roadmap C3): the remaining 387 diagnostic
  `eprintln!` sites in nsl-runtime go through `nsl_log!` — the `[nsl] …`
  lines (target `nsl`), the `CFIE: …` refusals (`cfie`), FlashAttention
  (`flash-attention` / `flash-bwd` / the `csha-dump*` probes), the fused
  losses (`fused-linear-ce`, `fused-kl-ce`), `cuda`, `tensor`,
  `huggingface`, `safetensors-io`, `grad-integrity`, `param-plan`, … A line
  that starts with its own `[marker]` uses that marker as its target.
  Levels: `ERROR` before an abort/exit or for a lost result (a failed
  launch, a contract violation), `WARN` for a refusal or fallback, `INFO`
  for reports and traces. stderr is byte-identical; every line now also
  reaches the `NSL_EVENTS` stream and a host subscriber. Program output
  (`print.rs`, the tensor printer, the health JSON) stays on `println!`.
  No `eprintln!` remains in nsl-runtime. The `NSL_EVENTS` sink opens its
  file (and reports an unopenable path) outside its `OnceLock`
  initializer, since the warning now reaches the subscriber, which asks the
  same sink whether to mirror the line.
- Runtime logging, step 4 (roadmap C3): nsl-codegen's 371 compile-time
  diagnostic `eprintln!` sites go through `nsl_runtime::nsl_log!` — target
  `codegen` for the `warning:` / `error:` / `note:` lines, the subsystem
  otherwise (`autotune`, `ccr`, `source-ad`, `wggo`, `cpdt`, `arena`,
  `weight-stream`, `fusion-report`, …; a line that starts with its own
  `[marker]` uses that marker). stderr is byte-identical. The macro reaches
  `tracing` through a re-export in `nsl_runtime::log`, so a calling crate
  needs no dependency of its own. The `eprint!` report dumps and the
  dev-tool binaries under `src/bin/` keep raw prints. The `nsl` CLI now
  opts its own process out of the `NSL_EVENTS` stream
  (`nsl_runtime::events::opt_out_this_process`): the stream belongs to the
  compiled program (one writer per rank), and a compile-time diagnostic
  mirrored from the compiler would have added a second `seq` sequence.
- Runtime logging, step 5 (roadmap C3): nsl-cli's 274 diagnostic
  `eprintln!` sites go through `nsl_runtime::nsl_log!` as well — target
  `cli` for the `error:` / `warning:` / `note:` lines (`ERROR` where the
  command exits or returns failure), `nsl` for the `nsl: …` and `[nsl] …`
  launcher lines, `zk` / `tokenize` / `autotune` / `inspect` for the
  marker-prefixed ones. stderr is byte-identical; stdout output
  (`println!`) and the `eprint!` report dumps are untouched. With this,
  every diagnostic line the toolchain prints is a `tracing` event.

### Fixed

<!-- A train body runs again, so a loop in it cannot retype an outer name (2026-12-31). -->
- **A loop in a `step`, `eval` or callback body can no longer give a name from outside the body a value of another type.** The body runs again, and its next run read what the loop had left: after `for k in ones([2, 2])` in a step, the second step printed a tensor handle as the int `k`. This is now a compile error, as it already was in a loop nested in another loop. Some such programs ran correctly by accident and are now refused too; use another loop variable name. A name that only the body declares, or one of the same type, is unaffected.
  - A `let` of an outer name inside a block, the body included, writes the same variable and no longer hides such a reuse. Reading the outer name after `if c: let k = 5` followed by a row loop over `k` printed a tensor handle, with or without a train block, and is now a compile error.
<!-- A release checks whether the variable holds a borrow (2026-12-31). -->
- **A tensor a name only borrowed is no longer freed because another path owns one under that name.** After `if k: let t = p else: let t = x * 2.0`, or a loop whose body does `let t = p` and then returns, breaks or comes round again, the function could release `t` while it held `p`. The caller then read freed memory, or the program aborted with `invalid tensor handle`. Releasing such a variable now checks, at run time, whether the value in it was borrowed.
<!-- tensor-array-is-no-argument -->
- **A `[Tensor; N]` field given to a parameter with no type is a compile error.** `f(m.ws)` and `m.ws |> f` compiled, and the function read the address of the field's slots as a tensor or a list: the program stopped at run time with `invalid tensor handle`. Pass the model, or one element.

<!-- lent-copy-keeps-its-tensor -->
- **A copy of a list no longer reads a tensor after it was freed.** A list literal or constructor borrows a named tensor until something may still need it after the name lets go, and a copy of the list was not counted as such a something. Rebinding the name then freed the tensor, and reading the copy returned whatever took its memory.
  - This affected `reversed`, `sorted`, `zip`, `enumerate`, `filter` and slicing of lists, an element or field read into a struct or dict (`Box(t=xs[0])`, `Box(xs=[s])` then `reversed(b.xs)`), and functions, methods, lambdas and nested functions that return such a copy of what they are given.
  - A reference is taken only where the copy is stored or is read after the name is bound again, so loops over `zip(params, grads)` and the like free what each step replaces as before.
  - One case now uses more memory. A copy or slice of tensors made in each loop step and assigned to a variable declared outside the loop (`order = reversed([gw, gb])`) keeps every step's tensors, because the list it builds never gives their references back. Before, they were freed while the variable still pointed at them. Likewise, a function that returns `reversed([x, y])` of its parameters, or a struct built from items of a list it is given (`Sample(x=batch[0])`), now keeps what it is passed, as `return [x, y]` already does. And appending a list read out of a struct or list (`h.append(b.xs)`, `h.append(b[0])`), directly or through a function that appends it, keeps each step's tensors even when `h` lasts only one step, as `h.append([t])` already does.
  - Not covered yet: a function that returns its parameter as it is (`return xs`) or a list of elements read out of it (`return [xs[0]]`); slices and reads out of a list or struct inside imported modules, where the compiler has no types for them; and what a function value returns where the compiler cannot tell which function it is (one passed in as a parameter or kept in a struct), or where its result is stored without a `let`.
<!-- Tensor locals of functions returning strings and lists (2026-12-31). -->
- **A function that returns a string, a list of numbers, a dict or struct with no tensor in it now frees its tensor locals.**
  - Only functions returning a tensor, a number, a bool or nothing did, so `fn report(x: Tensor) -> str` kept every intermediate of every call. Sixty calls on 4 MB tensors peaked at 235 to 464 MB and now peak at 12 to 17 MB.
  - A local is freed only where no use of it, or of another name for its tensor, can leave a holder behind. A tensor stored in a list, dict or struct, captured by a lambda, passed to a function not proven to let go of it, or bound by a name some `for` or `match` also binds is kept, as before.
  - Such a function now takes a rebound tensor parameter (`x = f(x)`) too, and frees what the name held.
<!-- untyped-param-store-keeps-its-tensor -->
- **Storing a parameter that has no type no longer leaves the container reading freed memory.** In `fn record(loss, history: List<Tensor>): history.append(loss)`, the compiler did not know `loss` was a tensor, so the list took no reference; the caller then freed its temporary and `history` read whatever took the memory.
  - This covers appending or assigning into a list or dict, another name for the parameter, a list, tuple, dict or struct built around it, and the same inside methods, nested functions and lambdas.
  - Not covered yet: reading the parameter back out of a container made inside the function (`let xs = [t]` then storing `xs[0]`), or storing what a lambda call or `.to()` gives back. Annotate the parameter in those cases.
  - The store now behaves as it does for a typed parameter, memory included. One case costs more than before: a list the function fills and throws away used to take no memory with an untyped parameter, and now keeps the tensor, as it already did with a typed one.
<!-- float-of-unknown-type-is-a-number -->
- **Arithmetic on `.item()` of a parameter with no type compiles.** The checker gives no type to what such a parameter's methods return, and a value of unknown type was treated as a tensor even where it was a float. `t.sum().item() + t.mean().item()` failed the build with a Cranelift verifier error, as did `-`, `*` and `/` between such values and numbers, comparisons, unary minus, `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `int()` and `float()` of one.
  - Not covered, and annotating the parameter avoids each: a number held in a typed variable beside the parameter itself (`let k: float = 2.0` then `k * t`) behaves as before; such a float put in a list or tuple and read back is still treated as a tensor; `floor`, `ceil`, `round`, `clamp` and a lambda capturing one still fail to build.
<!-- A `grad` block no longer keeps the rest of its function's containers (2026-12-31). -->
- **A `train`, `grad` or `distill` block no longer stops the rest of its function freeing containers.** One block anywhere in a function or at the top level kept every list, dict, string and struct there, and with them their tensors, so a list rebuilt each step of a hand-written training loop grew without limit. Now only the containers a block names are kept. A tensor read out of such a list into a name the block uses (`let x = batch[0]`) is still never freed.
<!-- A source-AD train step frees its constants (2027-01-01). -->
- **A `train` block under `--source-ad` no longer keeps a few scalar tensors for every step.** The 1.0 the backward starts from, and each literal the step computes with (`* 2.0`), made a new tensor each step that was never freed, so memory grew with the number of steps, by one to a few small tensors each. `grad` blocks already freed theirs. Under `--layerwise-accum` they are still kept.
<!-- rebound-parameters-release -->
- **A function that reassigns a tensor parameter no longer keeps every tensor the name held.**
  - `x = layer(x)`, `let x = x @ w` or `x += 1.0` on a parameter `x: Tensor` stranded each replaced tensor until the program exited, in training and inference alike (197 KB a call for a 128×128 input).
  - Such a parameter now holds a reference of its own, as after `let x = __x`, and is released at each rebind, on return, and where a model method runs off its end.
  - This applies where the function only computes with the parameter: in arithmetic; as an argument of a builtin that keeps none of its arguments and gives a tensor or a number; of a function or model method shown to keep nothing of it and not to hand it back; through a field, an index or a loop over it; as a returned value; or under another name outside a loop. A second name for the same tensor, as `let s = x.contiguous()` or `x.T` of a vector, is held to the same rule. A function behaves as before when it puts the parameter in a list, dict, struct or tuple (other than one it returns), stores into it, captures it in a lambda or comprehension, passes it to anything else (a function value, or a function that stores it, returns it or rebinds and returns it), returns a list, dict, string, struct or model, or returns from inside a `grad` block. In a program that declares a function under a builtin's name inside another function, passing it to a function or method of the program counts as anything else.

<!-- Int arguments of narrower int parameters (2026-12-30). -->
- **An `int` can be passed to an `int32` or `int16` parameter.** The checker accepted it, but even `f(3)` for `fn f(v: int32)` failed the build with a Cranelift verifier error (`arg 0 has type i64, expected i32`). It now converts as `let x: int32 = n` does, wrapping a value out of range, in calls of functions, methods, constructors, lambdas and function values, in pipes, and in `map`, `filter` and `sorted`. An `int8` or `uint8` parameter still takes only a value of its own type.
<!-- views-and-aliases-released -->
- **A function returning a view, or a name bound to another, no longer keeps a list from freeing what it replaces.** A key-value cache that held what `.reshape(..).transpose(..)` or `let k = kr` returned grew without bound.
  - A `reshape`, `transpose`, `unsqueeze` or `expand` is counted as a new tensor, and `contiguous` or `to` of a new one; so is a returned name that other names of the function were bound to (`let k = kr`), when none of them is kept elsewhere.
  - A 4-layer Llama-style model decoding 1,000 tokens with a KV cache in a list peaked at 4068 MB and now peaks at 56 MB, with the same output.
<!-- A loop that reuses a number's name leaves one variable (2026-12-31). -->
- **A `for` or `while let` that reuses the name of a number or flag no longer loses the value outside the loop.** After `let c = 5`, a `for c in …` inside a branch or loop that never ran left `c` reading 0, and on the next turn of an enclosing loop, statements above the `for` still read the old value. This covers a name declared by `let`, or as a parameter annotated `int`, `float` or `bool`, that every binding in the function gives an `int`, `float` or `bool`. A name that also holds anything else is unchanged, as is one whose loop values are stored at another width (`int32` over a `range`).
<!-- imported-main-not-run -->
- **A program no longer runs the `fn main` of a file it imports a helper from.** A file holding only imports and definitions ran the `main` of an imported module, whatever it had imported from it. It now runs its own `fn main`, or one it imports by name (`from train import main`).

<!-- Missing returns, model methods without `self`, argument checks (2026-12-30). -->
- **A function that could end without a `return`, and several method calls, crashed the compiler or the program.** They now run, or are compile errors.
  - A function or method with a declared return type whose body could reach its end compiled, and died with SIGILL or returned 0 or `false` if it got there. A trailing expression is not a return value (spec §1). It is now a compile error naming the function, also in a program that never took that path: `return` on every path, or end the path in `exit(..)`, `assert(false, ..)` or a `while true` with no `break`. A call of a function of your own that never comes back does not count. A `match` with no `case _` counts when its cases name every variant of the enum, or both `true` and `false`. A case qualified with another enum (`case Level.Low` of a `Sev`) tests the value `Low` has in `Level`, and covers only that. Where the subject's type is not known there (a call of a function declared further down, say), a qualified case says what it is, and that enum or `bool` has to be covered. Bare names alone leave it any enum, of this module or imported, that has them all, and each of those has to be covered; where none has them all, the match does not count. A bare name there tests the value it has in the module's last enum that has it, and a later arm that falls through (`case _`) still counts. A match with a case qualified with an enum the module cannot see (not imported by name, or only re-exported) is not judged. Kernels and `serve` endpoints are not checked.
  - A model method need not declare `self` to say `self.w`, as in spec §4. It failed with "`self` used outside of model method", and a method with no parameters at all panicked the compiler.
  - `self` anywhere but first in a method, or in a function that is not a method, is a compile error. It failed the code generator's verifier in some programs.
  - `m(x)` is held to `forward`'s parameter count; the wrong count reached the verifier. It refuses an argument only where it could not be passed: a float for a parameter that is not one (the verifier failed), a tensor, string, list, tuple or dict for a number (its address was read as the number), an int for a `bool`, or an argument named after another parameter (`m(y = a, x = b)` silently bound by position). Dtypes, shapes, `Optional<T>` and other names are not checked, as before, though `m.forward(x)` checks them. A list literal or lambda is typed by `forward`'s parameter, as in `m.forward(x)`: `m([1, 2])` into a `List<float>` printed garbage.
  - A method or `module.function` call with the wrong number of arguments is a compile error also when a parameter has no type, and so is passing a float to such a parameter. Both failed the verifier.
  - `return print(x)` or `return self.reset()` in a `-> void` method failed the verifier; it runs the call and returns.
<!-- List elements are released when replaced or freed with their list (2026-12-28). -->
- **A list releases a tensor when its slot is written over, and when the list is freed.** A list never gave up an element, so a key-value cache kept in a list leaked every entry it replaced.
  - A 4-layer GPT generating 1,024 tokens with a KV cache peaked at 2090 MB and now peaks at 16 MB, with the same output.
  - A cache grown through a tuple-returning function for 600 steps went from 277 MB to 13 MB, a list element replaced and read back from 231 MB to 13 MB, lists made in a loop from 231 MB to 13 MB, and a list field replaced by its method from 140 MB to 13 MB.
  - This covers `xs.append(v)`, `xs[i] = v`, `xs[i] op= v`, list literals and comprehensions, when `v` is a new tensor or a name that alone holds it. A name taken out of a returned tuple counts when every `return` of the callee puts a new tensor of its own at that position.
  - Whatever may keep an element gets it for good, as before: a second name that is stored or returned, iteration, or a function that keeps its argument or may hand that very tensor back (`p.to(f32)`, `p.T`, `half_to_f32(p)`, `cast_like(p, q)`).
  - Temporaries are freed where they were before: the stricter check of what a function keeps applies to list elements only.
  - Still kept, as before:
    - an element passed to an imported or standard-library function or an imported model's method, passed in a call that has a keyword argument, or passed to a model called by name (`m(x, ks[0])`; `m.forward(x, ks[0])` releases it). So a KV cache split over two files is not freed yet;
    - an element bound to a name that is then a `grad` target, and an element indexed by row (`ks[0][i]`);
    - a list or tuple inside a list (`cache[i] = [k, v]` still peaks at 278 MB);
    - an element, or a name stored in a slot, that is also used as `k.T` or sliced (`ks[l][0:1, :]`), so a KV cache that multiplies by `k.T` needs `k.transpose(0, 1)` to be released;
    - a cache whose new entries come back in a tuple from a function that also passes them to a helper or uses them as `k.T` (a 4-layer, 512-step one still peaks at 1033 MB);
    - a quantized weight (a `.clone()` or `.to()` of one in a `quant` block model), in a list or a dict;
    - anything stored inside a `grad`, `train` or `distill` block, and everything under `--source-ad` or `--linear-types`.
  - Speed and memory: the loops over int lists that were measured, a bubble sort among them, run as fast as before. An element of a list of tensors read in place (`sum(ts[i])`, `ts[i].sum()`) now holds a reference for the statement: on tiny tensors such a loop is about 15% slower (1.5 million reads, 0.19 s against 0.16 s). A name bound to an element of a list of tensors (`let a = ts[i]`) now takes and releases a reference, about 20 ns a read: a loop that does nothing else with `a` takes 0.7 s for 30 million reads against 0.09 s before, and one that also sums it is about 25% slower. A list or tuple takes the same memory as before.

<!-- Dict values are released when replaced or freed with their dict (2026-12-28). -->
- **A dict releases a tensor when its entry is replaced, and when the dict is freed.** A dict never gave up a value, so a loop that updated one leaked a tensor a step.
  - A key-value cache grown with `tensor_cat` for 600 steps peaked at 415 MB and now peaks at 13 MB; one of 1,000 steps went from 384 MB to 13 MB.
  - This covers `d[k] = v`, `d[k] op= v` and dict literals, when `v` is a new tensor (an operation, a slice, a function that returns a new one) or a name that nothing else holds.
  - `d[k]` copies a tensor as before. A value read by name (`d.k`, a `grad` target, a dict with mixed value types) stays alive for good.
  - Still kept, as before: a value taken from a parameter, field or list, a value unpacked from a returned tuple (`let (out, k) = step(...)` then `d["k"] = k`; a list releases these), a value returned by an imported function, a value stored from a name that was first passed to a function of yours, a quantized weight, anything stored inside a `grad`, `train` or `distill` block, and everything under `--source-ad` or `--linear-types`.
  - While a `grad` block or train step is open, also in a `@no_grad` function it calls, a release waits until the block ends.
<!-- Loops over split and over a str free its strs (2027-01-01). -->
- **A `for` or comprehension over `split` or over a str frees the strs it walks.**
  - `for w in line.split():`, `for c in word:` and `[len(w) for w in s.split(",")]` freed the list when the loop ended but kept every str in it until the program exited.
  - They are now freed with the list, at the loop's end, `break` or `return`, where the loop's name is only read: compared, printed, measured, converted to a number, indexed or sliced, joined into a new str, looked up as a dict key, tested with `in`, walked, or used as a str method's receiver or argument.
  - Kept, as before: a name that is stored, returned, captured, given a second name, passed to a function or method other than `print`, `len`, `int`, `float` and a str's own, tested on its own (`if w:`), or used as `str(w)` or `f"{w}"` alone; a name bound twice in its function, or used outside its loop; a name a `grad`, `train` or `distill` block mentions; and everything under `--linear-types` or `--source-ad`.
  - Loops of 1,000,000 passes that each walked one of these peaked at 127 to 409 MB and now peak at 13 MB. wordfreq went from 319 to 118 MB and vocab_encode from 479 to 351 MB, each with about 10% less CPU time. clean_text, bpe_encode and metrics_csv changed by 6 MB or less.
  - Not covered: a split list that `sorted`, `reversed`, `enumerate`, `zip`, `map`, `min` or `max` walks, and one a name holds (`let parts = s.split()`).

<!-- Temporary lists for len, join and in are freed (2027-01-01). -->
- **A list made only for `len`, `join` or `in` is freed once read.**
  - `len(s.split())`, `" ".join(line.split())`, `c in s.split(",")`, `"".join([w.upper() for w in words])` and `x in ["a", "b"]` each kept their list until the program exited.
  - The parts of a `split`, and the new strs a comprehension makes, are freed with the list. A list literal or a comprehension of names and numbers is freed without what it holds.
  - Only lists of numbers, bools and strs. Not freed: a slice, `sorted`, `reversed` or `zip`, a function's result, and a list a name holds. Not under `--linear-types` or `--source-ad`, or in a `grad` block.
  - Loops that each did one of these 1,000,000 times peaked at 143 to 299 MB and now peak at 13 MB. clean_text went from 298 to 105 MB. The other text benchmarks did not change.

<!-- Strs made for one use are freed (2027-01-01). -->
- **A str made only to be read is freed once it has been read.**
  - Each of these kept the str until the program exited: a comparison (`if w.lower() == "the"`), `in`, a dict key (`d[w.lower()]`, `d[k.upper()] = v`, a dict literal), `len`, `int` and `float`, a str method's receiver or argument, an index, slice or `*`, and the path and text given to `read_file`, `write_file`, `append_file` and `file_exists`.
  - Only a str the expression itself makes is freed: a `+` or `*`, an f-string that builds one, `str()` of what is not a str, `upper`, `lower`, `strip`, `replace`, `join`, an index or slice of a str, and `read_file`. A str from a name, a field, a list, a dict, a function of your own, `if` or `match` is left alone.
  - A name bound to `read_file(..)` now frees the file's text when it is bound again or its function ends, unless something else holds it.
  - A nested function of yours named `read_file` or `str` is not the builtin. What it returns is not freed. In a module that declares one, what the builtin of that name returns is not freed either.
  - `read_file` allocates up to the file's first zero byte, where the str ends anyway.
  - Loops that each did one of these peaked at 65 to 258 MB and now peak at 13 MB. On the text benchmarks clean_text went from 316 to 298 MB and vocab_encode from 496 to 480 MB. wordfreq, bpe_encode and metrics_csv did not change, and no run time changed by more than the noise.
  - Not covered: a str held by a name, and a str your own function returns. The lists `split` makes, and their strs, are in the two entries above.

<!-- Exactness and leaks the PyTorch benchmarks found (2026-12-29). -->
- **Division by a number, `fn main`, reads of call results, integer batches and `arange` past 2^24.**
  - `tensor / number` is IEEE division, as in NumPy and PyTorch. It multiplied by the rounded reciprocal, so `full([1], 49.0) / 49.0` was not 1. A power-of-two divisor still multiplies (same bits).
  - A top-level `const` no longer stops the program's own `fn main` from running, unless something outside `main` names it (a `const` may call it that way, and it must not run twice). With a `const`, an imported module's `fn main` is not run, as before. A `fn main` that nothing calls in a program with other top-level statements is now a compile error (it was silently skipped), and so is one with parameters in a program with no statements.
  - `f(x).shape`, `.ndim`, `.T` and `f(x)[i, j]` free the call's result. Each leaked the whole tensor every time.
  - Arithmetic on i32 `DataLoader` batches and u16 `load_mmap` tokens works where it aborted: `* / + - abs relu clamp sum mean cumsum topk` and the float functions (`sin` and `cos` among them), with the dtype rules in `docs/architecture/runtime.md`. `topk` of integers gives f64 values and, as for floats, f32 indices. `softmax`, `log_softmax`, `multinomial`, `rotate_half` and `lt_scalar` refuse integers. A result that cannot be exact is an error.
  - `arange` stops instead of returning rounded values past 2^24; an f64 annotation gives them exactly. `multinomial` refuses to return an index above 2^24 (f64 weights are unaffected), as `argmax` and `topk` do, instead of rounding it.
<!-- Lists in lists are freed when replaced or dropped (2026-12-31). -->
- **A list in a list is freed when its slot is written over, and when the outer list is freed.** Every replaced or dropped inner list stayed allocated until the program exited.
  - Byte-pair-encoding training that rewrites 15,000 words in each of 300 merges peaked at 700 MB and now peaks at 82 MB, with the same results.
  - This covers `xs.append(v)` and `xs[i] = v` where `v` is a name of a list of int, float, bool or str, and `let n = xs[i]` of such a list.
  - Still kept: the strings in those lists; a list stored from a literal or from any expression other than a name; a list a function call returned, also when a name holds it (unless the function makes it for its caller, see the entry on what a function returns); a list whose name is used in another way (passed to a function that does more than read it, returned, put in a dict, tuple or struct, captured by a lambda); and a list of lists stored in a list.
  - A slot read in any other way (`xs[i][j]`, `len(xs[i])`, `f(xs[i])`, `n = xs[i]` without `let`, `for row in xs`, `reversed`, `sorted`, `enumerate`, `zip`) keeps the list it holds for good.
  - Nothing changes under `--source-ad` or `--linear-types`, or in a function (or a top level) with a `grad`, `train` or `distill` block.
<!-- locals-that-shadow-functions -->
- **A call of a variable or parameter calls what it holds, also when its name is a function's or a builtin's.**
  - `scale(x)`, where `scale` was a loop variable, a name a `let (..)` or a comprehension bound, or a model instance, ran the top-level function `scale` without a word; `abs(x)`, `sum(x)` or `range(n)` of such a value ran the builtin. The same held for the names of model classes, structs, enum variants and imports, and for `x |> scale`.
  - The value is now what is called, and a model instance runs its `forward`, also one that arrives through a parameter with no type.
  - A value whose type is not known to be a function (an untyped `sum` given a tensor) is refused: annotate it or rename it.
  - A function or a model field initializer that names a module-level variable, a nested function that names a variable or nested function around it, and a lambda that calls the nested function it is written in got the top-level function of that name. These are compile errors now, as they are when no function has the name. Module `const` scalars are read as before.

<!-- nan-relu-sign-and-bad-indices -->
- **`relu` and `sign` keep a NaN.** Both turned it into 0, so a network that had diverged could go on reporting finite losses. On the CPU, `relu`'s gradient passes a NaN input the incoming gradient, as PyTorch's does, in both AD modes; `abs` and `l1_loss` still give a NaN input no gradient. `sign(NaN)` is NaN as in NumPy (PyTorch gives 0); `nsl.math`'s scalar `sign` agrees. The CUDA kernels are unchanged: `relu` and `sign` still give 0 there, and `relu`'s tape-AD gradient still gives a NaN input none.
- The `Lion` optimizer, which steps by `sign`, writes a NaN gradient into the weight (on the CPU), as SGD, Adam and AdamW do. It used to leave that weight unchanged for the rest of training without a word: its momentum had become NaN, and `sign(NaN)` was 0.
- CUDA: a unary op that ran out of GPU memory and fell back to the CPU computed another function there. `relu` and `sign` gave 0 for a NaN, and `sin`, `cos`, `silu` and `gelu` returned their input unchanged. The fallback now runs the CPU op.
- `multinomial` refuses a negative or non-finite weight instead of reading a negative one as 0: logits passed by mistake gave plausible output.
- `argmax(x, dim)` over more than 2^24 elements refuses as `x.argmax()` does, and `topk` refuses to return an index above 2^24, instead of rounding it to a neighbouring one (f64 inputs are unaffected).

<!-- dict-read-and-store-by-name -->
- **`d.k` of a dict reads and stores what `d["k"]` does.** A float read by name came back as the bits of the number. `d.lr` printed `4602678819172646912` for 0.5, `d.lr == 0.5` was false, and a `grad` block got a gradient that large. A nested read (`d.a.b`) did the same. A bool, `int32` or `f32` value read by name failed to compile or came back wrong. `d.k = v`, `d.k += v` and the other compound updates were refused. They now store into the dict, and say what an untyped dict holds as `d["k"] = v` does, so a dict built by name can be returned or passed where its type is written. A tensor read by name stayed allocated once its entry was stored over, so a loop that did both grew by one tensor an iteration. It is now freed, as one read by key is. Under `--source-ad`, a `grad` block that computed with an `f32` read by name crashed. It now uses the tape. Through a `&Dict` parameter neither spelling is typed yet, and `d.k` there still reads a float as its bits. A float read by name where an `int` is needed (`manual_seed(cfg.seed)`) used to pass the bits of the number and now fails to build, as `cfg["seed"]` already did.
- A list or str slice bound or step, or a str index, of a narrow integer type (`int32`, `int16`, `int8` or `uint8`, as in `xs[d["n"]:]` or `s[i]`) failed to compile. It is widened now, a `uint8` as unsigned.

<!-- views-and-safetensors-data -->
- **Transposed and expanded tensors are saved, checked and decoded as what they are.** `save_safetensors`, `assert_close` and `tokenizer_decode` read a tensor's storage in order, so on a transposed or stepped view they saved the wrong values, passed an assert on unequal tensors and decoded the wrong text, and on an expanded one they read past the allocation. All three now read the elements in row-major order. `save_safetensors` also writes each tensor in its own dtype: fp16 and bf16 (as F16 and BF16) no longer abort it, and an f64 tensor is written as F64 where it was narrowed to F32. `tokenizer_decode` takes ids of any dtype.
- The dicts `load_safetensors` and `load_quantized_safetensors` return iterate in name order; the order differed from run to run.
- `load_safetensors` (the C API loader, `nsl convert` and, for int64, `load_quantized_safetensors` too) refuses an int64 or int32 value that f32 cannot hold exactly, naming the tensor, instead of rounding it. Integers up to 2^24 are unaffected.
- A build no longer fails over a tensor's dtype in a `load_safetensors("...")` file or a `-w` file. The compiler reads the former when it exists at build time; one int64, uint8, bool or FP8 tensor in either failed the whole build (`unsupported dtype: I64`), while the same program built before the file existed loaded it. It now reads every integer, bool and float dtype of whole bytes, and reports the others (FP4, complex) as not analyzed. `nsl cep` carries integer and bool tensors into its pruned file, and still refuses a dtype it cannot. `nsl build --standalone --weights` packs the file by another route and still takes only F64, F32, F16 and BF16.
- A `-w` file that holds a parameter only as a quantized tensor (`w.qweight` and `w.scales`, as `save_quantized_safetensors` writes one) fails the build, naming the parameter: `-w` cannot load it, and the program would have run on its initial value. A `-w` file of which no tensor matches any parameter is now reported as a warning that nothing is loaded.

<!-- norm-operands-none-reads-and-tensor-array-fields -->
- **`layernorm` and `rmsnorm` check their weight and bias before reading them.** `rmsnorm` read as many values as the input's last dimension whatever the weight held: a shorter weight was read past its end, and an expanded or transposed one was read in storage order, both giving wrong values without a word. A weight or bias now has to hold exactly that many values (in any shape, read in index order); any other count stops the program with a shape mismatch, including the longer one `layernorm` used to cut off. The RMSNorm backward ops, the embedding gradient and `batch_norm` check the sizes of what they read in the same way.
- A norm or `dropout` given an integer tensor, such as the ids of a `DataLoader` batch, aborted with a Rust panic. It now stops with a message naming the dtype. `dropout` outside training still passes any tensor through.
- Reading a `none` tensor back from a dict (`d["k"]` or `d.k`) aborted with `clone called on null tensor`. It reads back as `none`, as from a field, a list or a tuple, and `!= none` tests it.
- **A model field declared `[Tensor; N]`, `[Param; N]` or `[Buffer; N]` can be read.** `m.r[0]` failed with `cannot index ... not a list`. An element can be read by a literal or computed index, the field can be looped over and measured with `len`, and gradients pass through it. Neither the field nor an element can be assigned (writing into one, `m.r[0][i] = v`, works), and the field cannot be printed or sliced as a whole. The tensors in such a field were never trained or saved: `train`, `model_save` and `model_load` now refuse a model with a `[Tensor; N]` or `[Param; N]` field, unless its name starts with `_`. A `[Buffer; N]` field does not stop them; its buffers are still not written by `model_save` or read by `model_load`. A field with a written-out element type, such as `[Tensor<[4], f32>; N]`, is not affected: it is still one untyped slot that can hold a list (initialised with `[a, b]`, it reads as `a` alone, so `r[1]` is a row of `a`).
- **An element of a `[T; N]` model field keeps the tensor it was initialised with, as a scalar field does.** An element read from another model's or struct's field (`[net.w]`, or `= net.w`) held no reference, so a later store to that field could free the tensor under the array: reading it, also from a field with a written-out element type (`[Tensor<[4], f32>; 1] = net.w`), aborted with `invalid tensor handle` or gave another tensor's values. So did an element initialiser that reads a field and then stores to it (`[f(net.w, net.step())]`). Models are not freed yet, so a loop that builds one a step, tied to a tensor that changes, keeps every version of it, as with a scalar field.

<!-- Pipes into builtins, and builtin calls on untyped values. -->
- **Pipes into builtins and a few builtin calls are compile errors where they cannot work, and give the right result where they can.**
  - `x |> f` into a builtin is the call `f(x)`, and `x |> f(a)` is `f(x, a)`. `t |> sin`, `|> cos` and `|> exp` printed the tensor's handle as a number or failed in the code generator. A tensor field of the model whose method it is still multiplies (`x |> mean`).
  - A function or method that calls a name the module binds above it (`let cos = |x| x`) is told that the binding is not visible there. The builtin of that name ran instead.
  - `argmax` and `argmin` of a value of unknown type take `keepdim=` and `dim=none` as for a tensor: `keepdim=true` was ignored, and `dim=none` looked along dim 0 where it looks along the last dim.
  - `copy_data` into `contiguous(x.T)`, or into an `unsqueeze` of a transposed tensor, is a compile error (the write was lost). `.T` of a one-dimensional tensor is the tensor, so writing through it is accepted.
  - A `@pure` function that calls a parameter or variable holding a function is rejected, also when it is named like a pure builtin.

<!-- Builtin calls that type-checked and then crashed, failed to compile or did nothing. -->
- **Builtin calls that passed `nsl check` now run, or are compile errors.**
  - One int is a shape, as in NumPy and PyTorch: `zeros(n)`, `ones(4)`, `rand(n)`, `randn(n)`, `empty(n)`, `full(n, 1.0)`, `x.reshape(-1)` and `x.expand(n)` read the int as a list's address and crashed. A float, bool, str or other value that is not a shape is a compile error (`full([2], "a")` filled the tensor with the string's address, and `zeros(["a"])` used it as a size). A negative dimension is reported; it panicked inside the runtime.
  - `sin(x)` and `cos(x)` of a tensor work, with gradients; they failed with `undefined variable 'sin'`. `empty(..)` compiles (its values are zeros).
  - `round(x, n)` rounds to `n` decimal places (negative `n`: tens, hundreds) as Python does, ties to even on the exact value, and keeps an int an int. It was `undefined variable 'round'`.
  - A str or container where a number or a tensor is needed (`arange("a")`, `argmax([1.0, 2.0])`, `cumsum(x, "a")`, `floor("a")`) and a wrong argument count (`argmax()`, `manual_seed()`) are compile errors; they ran on garbage, aborted, or panicked the compiler.
  - `copy_data` into an indexed or sliced tensor or a dict entry (`copy_data(y[1], v)`, `copy_data(d["w"], v)`) is a compile error: each reads as a new tensor, so the write was lost without a word.
  - `copy_data` from or into a transposed view (`copy_data(w, v.T)`) copies element by element; a release runtime copied the storage in its own order, giving the untransposed values.

<!-- self.layer(x) and self.blocks[i](x) call forward. -->
- **`self.layer(x)` and `self.blocks[i](x)` run the instance's `forward`.**
  - Only a bare name did. A model field or array element called directly typed as the model (`expected Tensor, got Linear`), and `m.layer(x)` asked for a method named `layer`. The same now works for a list element, a struct field and a constructor's result (`Scale()(x)`).
  - The front end writes the call out as `.forward(x)` before anything reads it, so `grad` and `train` blocks, `--source-ad` and the ownership analyses see the explicit form.
  - Not for a model whose class the program uses as a value anywhere (`[Scale]`, `f(Scale)`, `let C = Scale`; `Scale()` and `Scale.name` do not count): what is called there could be the class, which has no instance, so it stays the compile error it was. Write `.forward(x)` on the instance.

<!-- Scalar // and % match Python; integer divide by zero is reported. -->
- **Scalar `//` and `%` on floats give Python's values, and an integer divisor of zero is reported.**
  - They computed `floor(a / b)` and `a - floor(a / b) * b`, which is wrong when the quotient rounds: `1.0 // 0.1` was 10 (Python: 9.0), `1.0 % 0.1` was 0 (0.09999999999999995), `1e17 % 3.0` was 0 (1.0) and `5.0 % inf` was NaN (5.0). Float division by zero gives the same values as before.
  - `1 // 0`, `1 % 0` and `1 / 0` on ints print ``nsl: integer `//` by zero`` and abort, instead of dying with "Illegal instruction".
  - `INT_MIN // -1` wraps to `INT_MIN` and `INT_MIN % -1` is 0, as in NumPy and PyTorch. It was a floating point exception.
<!-- Checkpoints and byte copies of tensor views (2026-12-29). -->
- **Checkpoints of a model whose field is a view are no longer saved or loaded wrong without an error.** Every checkpoint and weight-file writer and reader now goes by the tensor's shape and strides.
  - A 1-D expanded field (`m.w = tensor([3.0]).expand([2])`) was saved by `model_save` as its one element followed by whatever lay past it in memory, and loaded back as `[3.0, 0.0]`. The train checkpoint did the same with parameters and moments.
  - Saving a transposed or expanded field of two or more dimensions stopped with `is not contiguous`. It is now saved in the order of its shape.
  - `model_load` into a transposed field wrote the file's values in storage order: a saved `[[0, 1], [2, 3]]` loaded as `[[0, 2], [1, 3]]`. A train resume and the embedded weights of a standalone build did the same.
  - Loading into an expanded field stops with a message, before anything is written, unless the elements that share memory are given the same value.
  - `-w` loads into a field that is a strided view; it used to refuse.
  - A blockwise int8 tensor is saved with its scales, which were left out. A file saved without them is refused for its size.
  - A block-packed `datatype` is saved as its blocks. It was saved as one element size per element, read from past the buffer. Builds before this one refuse the shorter entry.
  - `model_save` (and `nsl convert` and `nsl cep`) now record in the file's header that its tensors are row-major, and a file without that record, from an earlier build, is read as it was written. A block-packed `datatype` takes its blocks from the longer entry. A 1-D expanded field takes the first element, the only one those builds saved correctly, with a warning when the others differ. The other elements are still junk when such a file is loaded into a field that is not expanded, so load it into the expanded model and save it again. A 1-D strided view (a column of a matrix) was saved as whatever lay next to it, and those values cannot be recovered.
  - The embedded and sidecar weights of a `--standalone` build are matched to parameters by name and converted to the field's dtype (f64, f32, fp16, bf16). They were handed out in the file's sorted order (fields `z` and `a` got each other's values) and copied as f64 bytes, so an f32 field held junk. A name, shape or dtype that does not fit is now refused. So is a `model_load` of a sub-model (`m.enc`) when the file does not say which tensors are its own, as when its parent has fields of the same names.
  - The same mistake is fixed where else a tensor's bytes are copied out: `nsl_model_call` results that are views and gradients from `nsl_model_backward` (nslpy reads both as row-major), pipeline stage messages, `@inspect` dumps and statistics, tensor trace statistics (which also read a half-precision tensor past its end), a prompt's token ids held in a 1-D view, and the disaggregated worker's argmax.

<!-- Temporaries of model field initializers released (2026-12-29). -->
- **A model field's initializer no longer leaks the tensors it makes on the way to the value.** `w: Tensor = randn([n, n]) * 0.02` kept the `randn` for the life of the process, so the standard library's layers held about twice the memory of their weights.
  - An initializer that gives a tensor to a function, constructor or method of yours, or to a function value (`head: Head = Head(ones([n]) * 2.0)`), still keeps its tensors: what is called may hold one without a reference of its own.
  - So does an initializer that builds a list, dict or tuple from computed values the checker does not type as tensors (`[t * 2.0]` with an unannotated `t`).
<!-- AWQ scale count checked on load (2026-12-29). -->
- **A quantized model file with the wrong number of AWQ channel scales is refused.** `model_load` and `load_quantized_safetensors` took any number of them. `matmul` then ignored them and `dequantize` applied them to the first rows only, so the model gave wrong numbers without a message. Files NSL wrote are not affected.

<!-- A list walked and bound again inside the same loop (2026-12-28). -->
- **A `let` inside a loop over a name no longer frees the list the loop is walking.**
  - A `let` in a loop body is not scoped at run time, so the next time round `for x in xs` walks the list the body bound last, and binding `xs` again freed it mid-walk: the program aborted with `list index out of bounds` or a misaligned pointer. Such a name is now left alone. A name bound again after its loops is freed as before.

<!-- A list bound to a second name is still freed (2026-12-28). -->
- **`b = a` of a list of numbers, bools or strings no longer keeps the list until the program exits.**
  - Binding a list to a second name counted as a use that might keep it, so `prev = cur` in a loop, or `let zs = ys`, freed neither name's lists. The second name now takes a share of the list, and the list is freed when the last name holding it lets go.
  - Where the second name is itself kept, say stored in a struct, nothing changes. Nor does anything for a list of tensors or of other values.
  - Loops carrying a list over to the next iteration peaked at 61 MB (300,000 iterations) and 200 MB (a million); both now peak at 13 MB.

<!-- A dict that a `for` walks is freed, all but its keys (2026-12-31). -->
- **A dict made with `{...}` and never handed on is now freed also where a `for` or a comprehension walks it.** `for k in d` counted as a use that might keep the dict, so a dict built and then walked stayed allocated until the program exited. It is now freed when its `let` runs again and when its function returns.
  - Byte-pair-encoding training that counts pairs into a new dict and walks it in each of 300 merges peaked at 82 MB and came down to 52 MB, with the same results. A loop that makes and walks a one-entry dict a million times went from 276 MB to 32 MB. With the key strings freed too (below), these peak at 31 MB and 9 MB.
  - This covers a dict that a `let` binds to a `{...}` in the function that walks it, with int, float, bool or str values, walked by its name. Apart from the walk, the code may look keys up and set them, use `in` and `len`, and print the dict or make a string of it.
  - Any other walked dict is kept as before. That includes one passed to a function that does more than read it, returned, bound to a second name, put in a container or captured by a closure. (One got from a function of your own, or passed to one that only reads it, is freed too in the cases the next entry gives.) So is one with values that are lists, tensors or anything else, one walked as `for k in (d)`, one both assigned (`d = {}`) and walked, and one that a `let` inside a loop over it binds again. This goes by the name: where one `d` of a function is kept, so is every other `d` there.
  - Its key strings are freed with it, now that a walk is handed copies of them (see the entry on keys below).

<!-- A list or dict a function makes is its caller's to free, and one it only reads stays so (2026-12-31). -->
- **A list or dict that a function of your own returns is now freed by the caller, and so is one passed to a function that only reads it.** Both stayed allocated until the program exited.
  - Counting the pairs of 200,000 ids into a dict and merging them into a new list, one function each, 100 times over, peaked at 210 MB and came down to 32 MB. A loop calling a function that returns a one-entry dict a million times went from 276 MB to 32 MB. The results are the same. With the key strings freed too (below), both peak at 9 MB.
  - Freed, for lists of int, float, bool or str and dicts of those with str keys:
    - a result bound to a name by `let` or `=`, on the terms of a list written there: when the `let` runs again, the name is assigned or its function returns, provided the name is only used in ways that keep nothing. The function must be a top-level one of the same file whose declared return type is such a list or dict, and every `return` of it must hand over a new one: a `[...]` or `{...}`, a comprehension, `a..b` (not `range(..)`), a slice of a list, `split`, a tensor's `.shape`, a call of another such function, or a local that only ever holds one of these and is given to nothing that keeps it.
    - a list or dict passed by name to a parameter declared as one, where the function only reads it: looks elements up or sets them, appends, walks it, prints it, or passes it to another function that only reads it.
  - Still kept:
    - a result that no name holds: `total(make(i))`, `for x in make(i)`, or a call on its own line;
    - anything to or from a function that is decorated, imported, nested, a method, or called through a value;
    - what only a function's own recursive call, direct or through others, could show: that what it returns is new, where that is the result of such a call or a name that also takes one, or that a parameter is only read, where the call hands it back to itself. Other recursion is no obstacle;
    - a result under a name that also gets something new of another kind, such as a dict from a function where the same name elsewhere gets a `[...]`. The `[...]` is freed as before;
    - an argument to a parameter of any other type, of none, or marked `*`, and one that the function returns, stores, gives a second name, captures or passes to anything else;
    - lists of lists, tensors or structs, and dicts of them;
    - the strings in a freed list;
    - a result or a lent argument in a very large body: where its ways out (its `return`s and its end), times the `let`s whose values it would free, come to more than 10,000, nothing known of functions is used there, since every way out compiles a free for each;
    - everything here, in a function (or a top level) with a `train`, `grad` or `distill` block, and under `--source-ad` or `--linear-types`.
  - A function's behaviour is not relied on in a body where a local or parameter has its name.

<!-- A loop is handed copies of a dict's keys, so the keys go with the dict (2027-01-01). -->
- **A dict's key strings are now freed with it, and a key kept from a walk of a `DataLoader` batch no longer reads freed memory.**
  - `for k in batch`, or a function of yours that walks a batch it is given, listed the addresses of the keys inside the batch's dict, which is freed at the end of the step. A `k` kept past it, say in a list, then read freed memory and printed garbage. It now reads `input_ids` or `labels`.
  - A `for`, a comprehension, `map` and `filter` over a dict are now handed an interned copy of each key, one for the whole program. So a walked dict, one a function returns and one lent to a function now take their keys with them when they are freed; those keys were all kept before. A name with one `let` that holds `{...}`s and also a dict from a function frees both, unless a `for` or a comprehension walks the name. A literal dict with a long key, made and walked 2,000,000 times, peaked at 185 MB and now peaks at 9 MB.
  - The cost in memory: each different key that a program walks stays allocated until it exits, with a slot in a table. Before, such keys stayed too, one copy for each dict that had them, so where keys repeat this is less. Where nearly every key is different, the table is a new cost: 200,000 dicts of ten keys each, no two alike, walked once and dropped, peaked at 195 MB against 127 MB.
  - The cost in time: walking a dict again costs what it did. The first walk of a dict looks each of its keys up in the table. The 200,000 dicts above took 0.57 s against 0.33 s; a dict of 1,000,000 keys walked five times 0.78 s against 0.70 s; byte-pair-encoding training that walks a new dict of pairs in each of 300 merges 1.80 s against 1.71 s. Where nearly every key is different, the relative cost grows with their number, as the table outgrows the processor's caches: 3,000,000 one-entry dicts, no two keys alike, each walked once, took 1.4 s against 0.49 s and peaked at 237 MB against 185 MB, and 12,000,000 took 7.1 s against 2.0 s, at 942 MB against 734 MB.
  - Saving a dict with `save_safetensors` and loading Hugging Face weights read the keys without adding them to the table.

<!-- A loop frees the list it made for itself (2026-12-28). -->
- **A loop over a string, a dict or a list written in place no longer keeps that list until the program exits.**
  - `for ch in s` lists the characters and `for k in d` the keys, and `for v in [a, b]`, a comprehension, a slice, `split`, `sorted`, `reversed`, `zip`, `enumerate`, `map` and `filter` build a list to walk. None of these were freed. The list is now freed when the loop ends, also for a comprehension and for `min`, `max`, `sum`, `mean`, `map` and `filter`, and when a `return` leaves the loop. A program's own function with the name of one of those builtins keeps its list.
  - `for ch in s` no longer counts as a use that might keep `s`, so a string built up and then walked is still freed.
  - A loop running 300,000 times over such lists peaked at 414 MB and now peaks at 13 MB. What the list held is not freed by this: 100,000 walks of a 57-character string went from 235 MB to 179 MB, a million walks of `line.split(" ")` from 566 MB to 383 MB, and a million loops over the keys of a fresh dict from 444 MB to 307 MB.

<!-- A loop that takes apart `zip` or `enumerate` counts, and builds no pairs (2027-01-01). -->
- **`for x, y in zip(a, b)` and `for i, v in enumerate(xs)` no longer build a list of pairs.**
  - Each pair was a list of its own, about 140 bytes, and none of them was ever freed. A `for` or a comprehension that takes the pair apart now counts, and reads element `i` of each list. A list made for the call, as in `zip(xs[1:], xs)` or `zip(sorted(a), b)`, is now freed when the loop ends.
  - The loop still reads what the lists held when it started, as it did from the pairs: a list not made for the call is copied first, 8 to 16 bytes an element, and the copy is freed with the loop. A write or an append while the loop runs is not seen by it, where `for x in b` sees a write and CPython sees both.
  - Peaks and times, before and after: encoding a corpus with a vocabulary went from 496 MB to 214 MB and from 1.05 s to 0.86 s, byte-pair encoding from 335 MB to 126 MB and 0.91 s to 0.77 s, classification metrics over a million labels from 338 MB to 198 MB and 1.34 s to 1.26 s, and ten passes of batched evaluation from 318 MB to 178 MB. Five loops over `zip` of a million elements went from 721 MB and 0.59 s to 26 MB and 0.07 s.
  - Still builds pairs, which are still never freed: `for p in zip(..)`, a `*rest` pattern, a `zip` or `enumerate` of anything not typed as a list, and one whose result is stored, passed on or given to another function, as in `sorted(zip(a, b))`.

<!-- A comprehension over `range` no longer keeps what only its bounds read (2027-01-01). -->
- **A function with `[.. for i in range(x.shape[0])]` no longer keeps its caller from freeing `x`.**
  - A parameter named in the iterable of a comprehension counted as kept, so a tensor made for the call, such as the slice in `predict(data, x[start:end])`, was never freed. A `range` there whose bounds only read (numbers, names, fields, elements, arithmetic and `len`) now counts for nothing, as in a `for` loop, where the function keeps nothing of the parameter in any other place.
  - "Any other place" is judged by the stricter analysis that list slots already use. The one for temporaries does not look at comprehension conditions, assignment targets or called expressions, and the name in the bound was sometimes all that kept what one of those stored.
  - Measured: 512 KB slices handed to such a function 960 times peaked at 502 MB and now at 13 MB. Batched evaluation went on from 178 MB to 52 MB at ten passes (318 MB before both changes) and is at 95 MB for thirty (892 MB before), in 0.49 s and 1.38 s where it took 0.67 s and 1.92 s.
  - Still kept: a bound that calls anything else, as in `range(n_rows(x))`, a parameter the stricter analysis finds kept, and every such parameter in a program with a nested function named like a builtin. A list passed to `zip` still counts as kept by the function that made it, so the predictions that loop walks are not freed (about 0.8 MB a pass).

<!-- A function that returns a name frees what else it owns (2026-12-28). -->
- **A function that returns its accumulator no longer keeps what it built along the way.**
  - `return s` counted as a use that might keep the string, so none of the values `s` had held were freed. A function that built a 2000-character string and returned it, called 20 times, peaked at 41 MB; it now peaks at 13 MB.
  - The same holds for a returned list or dict: the return hands over what the name holds now and frees what every other name owns.

<!-- `s += x` on a str frees the string it replaces (2026-12-28). -->
- **Building a string with `s += x` no longer keeps every intermediate.**
  - Each `+=` made a new string and left the one before allocated until the program exited. A function or script that appended 40000 characters one at a time peaked at 813 MB; it now peaks at 13 MB, as `s = s + x` already did.
  - The string is still left alone where something else may hold it: `let t = s`, `f"{s}"`, `str(s)`, a list or dict it was put in, a closure, a parameter.

<!-- A model passed to an untyped parameter (2026-12-28). -->
- **`nsl.inference.generate` builds and runs, as does a top-level `fn` of your own that uses an untyped parameter as a model.** It failed with "cannot dispatch '.forward()' on a generic (untyped) value here". A call that passes a model to such a parameter now gets a copy of the function compiled for that model's class (`fn generate(lm, ...)`, one per class). Greedy `generate` gives the tokens of the hand-written `argmax` loop.
  - The copy is made where the function calls the parameter, or a method that the model declares, on it (itself, or through a function it passes it to). A parameter that only calls other methods, such as `v.sum()`, is compiled as before.
  - Still refused, as before: a function whose name the module also binds to something else (`let run = other`) or defines twice.
  - Behaviour change: a function of an imported module that calls an untyped parameter or a method on it, and that nothing refers to, is no longer compiled. Importing `generate` without calling it builds.
  - `generate` takes batched prompts `[batch, seq]` (and `[1, seq]`). Its loop body appended correctly only for `[seq]`.
  - Still refused, as before: reading a field of an untyped parameter, a *method* that takes a model through an untyped parameter, and a list of models passed to one.
- **An imported module can construct an imported struct.** The link failed with "multiple definition of `__nsl_struct_…`".

<!-- Decorated functions can be imported (2026-12-28). -->
- **A function decorated with `@no_grad`, `@pure` or `@deterministic` can be imported.** It was refused with "cannot call expression of type Unknown", `nsl.inference.generate` among them.
<!-- CPU maxpool2d and conv2d operand checks (2026-12-28). -->
- **Fixed: wrong results from CPU `maxpool2d`.**
  - A window of only `-inf` gave its gradient to the first element of the whole tensor. It now gives it to the window's own first element, as PyTorch does.
  - A window wholly in the padding (a padding of more than half the kernel) did the same. It now gives no input a gradient.
  - NaN was ignored. A window holding a NaN is now NaN, and its gradient goes to the last NaN, as in PyTorch.
- **Fixed: operands that do not fit are refused.** `conv2d` with a weight for another number of channels, or a bias of the wrong length, ran and returned a result. These, a stride below 1, a negative padding, a pooling kernel below 1, a `maxpool2d`/`avgpool2d` of an integer tensor, and a `conv2d`/`maxpool2d` input that is not 4-D now stop the program with a message.
<!-- Crashes on dicts, batches, tuple dims, sorted, str methods and bare returns (2026-12-28). -->
- **Programs that segfaulted, dumped a Cranelift verifier error or printed a wrong value now work or say why.**
  - `let (x, y) = batch`, on a data loader's batch in its loop or in a train step, binds the batch's `x` and `y` (`input_ids` and `labels` for a `DataLoader`). Unpacking any other dict, an int, a str or a struct is a compile error. Indexing or unpacking a value of unknown type that is not a list stops with a message. Every list access checks for it: a loop that does nothing but read a list takes about a quarter longer.
  - `sum`, `mean`, `max` and `min` take a tuple or list of dims, as in `x.sum((0, 2))`, and reduce over all of them at once. A `max` or `min` over several dims splits its gradient evenly between ties, as `torch.amax` does. Under `@vmap` only the form `sum(x, (0, 1))` is batched, with `x` mapped and the dims written as numbers; any other reduction over several dims is a compile error there.
  - **Behaviour change:** `dim=none` is no `dim` at all, as in NumPy and PyTorch: `sum`, `mean`, `max` and `min` reduce every element (they reduced dim 0), and `argmax` and `argmin` do what they do without a dim. With `keepdim`, `sum` and `mean` now refuse it, as they do `keepdim` with no `dim`.
  - `sorted` takes `key=` and `reverse=`, keeping equal keys in their order as Python does. `sorted`, `reversed`, `enumerate` and `zip` refuse a tensor, str, dict or scalar, which crashed. `sorted` orders one-element tensors by their value and stops on larger ones, and refuses dicts, structs and models without a `key`; it ordered all of these by address. `filter` over a tensor, str or dict gives a list that prints its values, not addresses.
  - A dict key must be a str: another type is a compile error, in a literal, a subscript or a `Dict<K, V>` annotation. Where the compiler could not tell the type, a key that is a tensor, list, dict, float or small int stops with a message.
  - `str.split` takes no arguments (split on white space), a separator and `maxsplit`; `str.strip` takes the characters to strip. A wrong number or type of arguments to a str method is a compile error. **Behaviour change:** `s.split("")` stops with a message, as Python does. It gave the characters.
  - **Behaviour change:** a model method that returns a value must declare its return type, as a function must. Without one, a value of unknown type printed as its address.
  - A bare `return` works in a model method with no return type, and is a compile error where a value is declared. Both were verifier errors.

<!-- Saving a value that is not a tensor (2027-01-01). -->
- **Fixed: `save_safetensors` crashed on a value that is not a tensor.** A float or an int in the dict was a segfault. The compiler now refuses a dict whose values it knows are not tensors, and a first argument that is not a dict. Where it does not know the type, the program stops and names the key. That holds on Linux and macOS. On Windows such a value can still crash the program. `model_save` checks its parameters the same way.

<!-- Saving over a mapped file (2027-01-01). -->
- **Fixed: saving over a file that the program had mapped made the next read a bus error.** That is a file `load_mmap` reads, a `-w` weights file, or the weights file of a standalone build. The save cut the file short under the map. Before a runtime writer truncates such a file, it now copies the file's bytes and maps the copy where the file was. The tensor keeps its values, and the file is written as before.
  - A symlink, a hard link or another spelling of the path is covered. `append_file`, `model_save` and `train` checkpoints did not truncate, and are unchanged.
  - Weights bound with `-w` keep the values read at start, even after the program saves over the file. Loading a state dict in PyTorch does the same.
  - **Behaviour change:** a tensor from `load_mmap` no longer shows new bytes that the same program writes over its file. Before, it did where the new file was long enough.
  - **Behaviour change:** saving over a mapped file needs room for a copy of it. The copy is in memory on Linux, and in the temporary directory on macOS. It is kept until the program exits. Where it cannot be made, the program stops with a message and the file is not touched.
  - A loop that loads with `load_mmap` and then writes over the same file keeps one copy per round. Loading a file again without writing it maps it once.
  - Only this process's writes are covered. A mapped file that another process cuts short still crashes the program.
  - Windows is unchanged. It refuses to truncate a mapped file, so the save fails.

<!-- topk with NaN (2026-12-28). -->
- **Fixed: `topk` returned the wrong elements for a tensor with NaN.** `topk([1, NaN, 2, 4], 2)` gave `[1.0, NaN]`, and some such inputs aborted the program inside the sort. NaN now ranks above every number, as in PyTorch; equal values still come lowest index first, and -0.0 equals 0.0.
- **Fixed: the function `argmax(x)` aborted on an integer (i32 or u16) operand in the runtime.**

- **A temporary a lambda hands back outlives the `if` arm or lambda body that made it.** `a if c else g(a * 2.0)` with `let g = |v| v` released the arm's temporary as the arm ended, and `let h = |v| g(v * 1.0)` released it before returning it (`invalid tensor handle`). A reference is now taken there too.

- **A name handed back its own tensor by a lambda keeps it.** With `let g = |v| v` and `z` of unknown type, `z = g(z)` (and `let z = g(z)`) released the old value before storing the result, which was the same tensor (`invalid tensor handle`). The old value is now released only where the result is a different one.

- **A field read in an imported module is held when another module stores into the field.** `let old = m.w` took a reference only where the module reading it, or a function it imports, stored into a field named `w`. When only the program's main file or a sibling module stored into it, the store freed the tensor under `old` (`invalid tensor handle`). Every module is now compiled knowing the field names the whole program assigns to.

- **A lambda with untyped parameters that hands back an argument no longer gets it freed.** With `let g = |v| v`, `let z = g(b)` released `b` when `z` was released (`invalid tensor handle`), and `let z = g(a * 2.0)` held a tensor already freed. Where the result of such a call is bound, stored or returned and is one of the arguments, a reference is now taken to it. This includes an argument of unknown type, where the compiler can see that the function keeps none of its arguments and the result is only read, so what such a call makes is released too. Where it cannot see that, or the name the result is bound to is stored, aliased, captured or passed to code it does not read, no reference can be given to an argument of unknown type: the name releases nothing, and a new tensor such a call makes is never freed. Such a name bound by a `let` directly inside an `if` or `match` in a loop also keeps the reference it is given to an argument of known type, so one tensor a turn is never freed. A function that is a lambda whose body is an operation (`|v| v * 2.0`, `|v| -v`, `|v| v.clone()`, or a call of another such lambda) cannot hand an argument back, and is released as before.

- **A function declared `-> Tensor` no longer hands out a tensor it was only lent.** Returning a parameter with no type through an `if` expression or a second name (`let r = a if c else b`), or an element of a local list, gave the caller nobody's reference, which it released: the lender's tensor was freed under it (wrong values, or `invalid tensor handle`). Such a value is now held for the caller. A parameter's tensor is recognised by its address, so a value the function made is handed over as before. Where a name may hold either an element or a new tensor, returning it keeps one reference too many, so that tensor is never freed.

- **An `if` expression of unknown type no longer releases a tensor it only borrowed.** In `a if c else b * 1.0` with untyped `a` and `b`, the value was released whichever arm was taken: `print`, `let`, assignment and a model field store freed the caller's `a` (wrong values, or `invalid tensor handle`). Where the value is used only by its statement, or bound to a name that is only read, an arm that is a name, an element or a field now takes a reference of its own, and the value is released whichever arm was taken. Elsewhere nothing releases it, so what the other arm makes leaks, one tensor each time that arm runs: where the name is stored, aliased, captured or passed to code the compiler does not read; a name bound outside a loop at the top level, or in a function that returns a value of unknown type; in a function with a `train`, `grad` or `distill` block; in a model field store; and where the compiler cannot tell who holds what an arm yields, such as an element of a value of unknown type. An `if` nested in such an arm, and another `if` bound to such a name, take a reference in every arm too, so neither releases what it only borrowed. A name bound to an `if` or a function value's result typed `Optional` releases nothing. An `if` the checker types as a tensor takes one reference, not two, for an arm that calls such a function value.

- **`max` and `min` of two values of unknown type no longer release one of them.** They hand back one of the values they are given, which the compiler took for a new tensor: `let y = max(a, b)` in a loop, or as an arm of an `if`, freed `a` or `b` (`invalid tensor handle`). The same holds for `max` and `min` of a list.

- **A large integer of unknown type held by a local no longer segfaults.** A local whose type the checker does not know (an untyped lambda's result, an element of a mixed list or dict) is released by looking for a tensor's mark at the address it holds. An integer of 65536 or more that is a multiple of 8 was read as that address. On Linux and macOS the runtime now asks whether the address can be read before reading it (Windows is unchanged).
- `on_step(step, loss)` no longer frees the loss twice. This could abort with
  `invalid tensor handle`, or read freed memory without a message, when the
  callback reassigned or redeclared `loss`, or used it in or after an `if` or a
  loop.

- A train block no longer crashes on a model that has an unset tensor or
  sub-model (`cache: Tensor = none`, `child: Child = none`, a field with no
  initializer): it aborted on `invalid tensor handle 0x0` or segfaulted. The
  other parameters train, and a warning names each field that holds no tensor
  when training starts. Such a field is not trained. The elements of a model
  array field with no initializer (`blocks: [Block; 2]`) now start as unset like
  other fields; they held whatever the allocation did.

- A `float` can be passed to an `f32` or `bf16` parameter. The build failed in
  the Cranelift verifier (`arg 0 has type f64, expected f32`). `float()`,
  `int()` and `bool()` of a `bf16` or `fp16` value, which failed the same way,
  work too.

- `m.blocks[i] = Block()` stores element `i` of a fixed model array; it
  corrupted memory and aborted with `invalid tensor handle`. A literal index
  out of range is a compile error and a computed one stops the program.
  Assigning a whole model array (`m.blocks = other.blocks`), which corrupted
  memory in the same way, and compound assignment to an element (`+=`) are
  compile errors. An `int32`
  index, for a read or a store, failed in the verifier and works.
  Storing a new block in an element while the model is being trained stops the
  program, as assigning a sub-model does.

- The endpoint bodies of a disaggregated `serve` block (`prefill_workers` or
  `decode_workers` above 1) run on the router. Every statement in them was
  silently left out of the program. An error in such a body now fails the build,
  and `generate()` there is refused: this path has no decode loop. There is no
  request to read a prompt from yet, so a `str` parameter of an endpoint is the
  empty string, with or without workers; it was null, and `len(prompt)` or
  `prompt + "x"` crashed.

- A `@flash_attention` method compiles when the attention call is not its
  `return` expression: binding the result to a name, or any statement after the
  call, made the build panic with `block is not filled`. A launch also no longer
  leaks the list and tensors it builds for the softmax normalisers.

<!-- Tensor temporaries passed to a function that calls a layer (module tensors, slice 1). -->
- **A tensor made for one call is freed when the function it goes to only reads it through a method whose name two models share.** `f(m, ones([1, 100000]))`, where `f` calls `m.l1.forward(x)`, kept every such tensor: `Linear`, `Embedding` and `MLP` all declare `forward`, so `f` was taken to keep its argument.
  - A tensor temporary is now also freed when the rules that already free list slots prove that the callee only reads it.
  - Measured: 400 such calls went from 157 MB to 9 MB, and `serve_classify` at 20,000 requests from 70 MB to 44 MB, with the same output.
  - The new rule covers a function or method called as written: no decorator but `@no_grad` in the program's own file, and an imported one that the next entry's facts list. A temporary passed straight to an imported one that calls a shared name is kept by this rule; the proofs two entries down free it. `str`, list and dict temporaries are still kept.

<!-- What a module's compile proves about its functions, passed to the modules compiled after it (module tensors, slice 2a). -->
- **A list slot fed by an imported function or method frees the tensor it replaces.** `ks[0] = grow(ks[0])`, `ks[0] = g.grow(ks[0])` and `let (y, k) = g.pair(ks[0])` kept every replaced tensor when `grow` or `pair` came from another module.
  - Each module's compile now records which of its functions and methods only read each argument, and which return new tensors. The modules compiled after it use that.
  - Measured at 400 steps: 309 MB, 309 MB and 613 MB went to about 10 MB, with the same output. A temporary passed to an imported function that only concatenates it is freed too (156 MB to 9 MB).
  - A decorated or adapted function, and a function whose name a variable or parameter of the calling module also has, get no facts. Neither does anything under `--source-ad` or `--linear-types`.

<!-- A module's proof that an argument is only read stands for the modules compiled after it (module tensors, slice 2b). -->
- **The KV caches of an imported decoder are freed.** A cached decode through `nsl.nn.decoder` kept every K and V tensor it replaced. The caller judged `DecoderBlock` without its types, could not tell which model's `forward_cached` it calls, and took the arguments to be kept.
  - Each module's compile now proves, with its types, which arguments its functions and methods only read. It follows only calls that name their callee exactly: no call through a function value, on a value without a type, or by a method's name alone. Every module compiled after it takes that proof, libraries included.
  - Measured on a 4-block decoder at 250, 500 and 1000 tokens: peak memory went from 181, 580 and 2108 MB to 33, 33 and 38 MB, with the same output. With `--weights` at 1000 tokens it went from 2127 MB to 57 MB; PyTorch prints the same tokens on those weights and peaks at 627 MB.
  - A 500-step decode over one imported `DecoderBlock` went from 251 MB to 9 MB, with the loop in the program, in a library, in a library that steps through a helper from a third one, behind a wrapper of the program's own, and through a user's model around the block.
  - A function that wraps another module's now passes on that the argument is only read, and so does a list slot in a library's own loop (both 308 MB to 9 MB). A temporary passed to an imported function that calls a layer is freed too (156 MB to 9 MB).
  - Not covered: `return block.forward_cached(...)` still keeps every tensor (251 MB at 500 steps), in one file too, because a returned call passes on no tuple positions. The functions that get no facts get no proof either.

<!-- Function values and the tensors they keep (2026-12-28). -->
- **A function called through a value no longer hands back freed tensors.**
  - `let f = |x: Tensor| [x]` followed by `f(t * 1.0)` returned a list holding a tensor the call had already freed: the program stopped with `invalid tensor handle`, or read whatever had taken its place. The same went for a lambda that built a dict or a struct or returned something it had captured (including a closure made for one call, or rebound afterwards), a function declared inside another function, a named function passed around as a value, a function value called in a model's field initializer, and `map` with a function that keeps its argument.
  - Each function value now records which parameters its result holds, and a call through it takes a reference under the rule a direct call follows: for a temporary, and for a named value only where the result may outlast the name. A loop that calls through a value keeps no more memory than one that calls directly.
  - A call of a struct's function field (`h.step(x)`) is no longer analysed as a call of a model method that happens to have the same name.
  - `x.to(f64) |> f` through a function value no longer leaks the converted tensor on every call.

<!-- Loop names over lists, and bindings on paths not taken (2026-12-28). -->
- **A `for` loop's name no longer reads a freed tensor after the loop.** With `for b in [a * 2.0, a]:` followed by `a = ...`, reading `b` read freed memory (a wrong value, or `invalid tensor handle`); so did a list bound to a name, a zipped, enumerated or chained one, and one a function built around `a`. Where the loop's name is read after the loop, or the body may keep it without a reference of its own, and what the list holds may be released from then on, the list now takes its own reference. Assigning or returning a tensor takes one, and a function proven to keep nothing of its argument needs none. That reference is never given back, so such a list keeps those tensors each time it is made.
- **A `let` or a row loop on a path that is not taken no longer makes a borrowed name an owner.** After `let m = l[0]`, a `for i in range(0):` or `if false:` holding `let m = ...` or a row loop over `m` let the next `m = ...` free the tensor `l[0]` still held.
- **Binding a `match` subject of unknown type again inside its arm no longer frees what the arm's name holds.** In `match d:` / `case v:` / `d = x * 3.0`, where `d` has no declared type, `v` was then read from freed memory. Where the arm keeps `v`, or can still name it once `d` is bound again, the first such rebinding now releases nothing, so the old tensor is never freed.

<!-- Loops that bind nothing (2026-12-28). -->
- **A `for` or `while let` that binds nothing leaves an existing variable of the same name as it was.** It left a tensor name reading a null handle (`invalid tensor handle 0x0`), an int `0`, a string `(null)` and a list a crash. A tensor kept this way is never released, so a loop that rebinds such a name each turn around an empty loop over it now keeps one tensor per turn. An empty loop inside a branch not taken, or inside a loop that never runs, still leaves the name reading null.

<!-- Comprehension names (2026-12-28). -->
- **A comprehension variable no longer replaces an outer variable of the same name.** After `[sum(t).item() for t in m]`, an outer `t` read a freed row (`invalid tensor handle`), printed the last element, or, when the types differed, printed a pointer, panicked in the runtime or failed the Cranelift verifier. The name is now the comprehension's own, as in Python.

<!-- Loops inside branches (2026-12-28). -->
- **A `for` over a computed iterable compiles inside an `if`, a `match` arm or another loop.** `for t in [x * 2.0 + 1.0]:`, the rows of `x * 2.0 + 1.0`, `range(int(sum(x).item()))` and a model array of `make(x * 2.0).blocks` failed there with `Verifier errors` ("uses value from non-dominating inst"). What the iterable computes on the way is now freed when the loop ends.

<!-- Match arm names (2026-12-28). -->
- **A name bound by a `match` arm can be stored, looped over and kept when the subject was computed.** With `match x * 2.0:` / `case v:`, a model or struct field store, a `for` or a comprehension over `v` took the match's own reference for theirs, so the tensor was freed under them (`invalid tensor handle`). Where `x` has no declared type, `a = v`, `let b = v` and `l.append(v)` kept a freed tensor too; there an arm that may keep `v` (binds, stores or returns it, or passes it to a function whose parameter declares no tensor type) now never frees the computed tensor, which costs its memory once per execution of the arm. An arm that only reads `v`, or passes it where a tensor type is declared, frees it as before.

<!-- Parenthesised reads (2026-12-28). -->
- **`let q = (p)` no longer frees what `p` lent.** A parameter, a model field or a list element read in parentheses was taken for the new name's own tensor and freed with it, so the next read of the original aborted with `invalid tensor handle`. The same happened to `q = (p)` where `p` has no declared type.

<!-- Unowned results, follow-up: pipes that released what they were not given. -->
- Freeing the value of a pipe never releases a tensor that nothing handed over. Without this the pipe fix below stopped programs with "invalid tensor handle":
  - `x |> w` with a model's tensor field, returned in a tuple or written in a comprehension given to `tensor_cat`.
  - A pipe to a function that passes on what a function value returned, when its result was rebound or collected by such a comprehension.

<!-- Audit of the field-store release (#955), 2026-12-28. -->
- **A field store no longer frees a tensor something else still reads.** Since the field-store release, these printed wrong numbers or stopped with `invalid tensor handle`:
  - a field read by a module that does not itself store it (a library model the program assigns, a `serve` endpoint's store);
  - a tensor taken out of a list or dict literal, or passed on by a constructor, to a function value, a lambda, `zip` or `enumerate`;
  - a model field initialized from another object's field.
  - A field tensor lent to a container that takes no reference of its own is now kept (it leaks, as it did before).
  - `self.w = self.w.contiguous()`, `.to()` with the field's own dtype and a function returning its argument no longer keep one replaced tensor per store.
  - A local list of field tensors now releases them, so the field's replaced tensors are freed.
  - Still kept until exit, once the field replaces it: a field tensor put into a dict or struct that is read, returned in a list (`return [self.w]`), or given in a list to a function that does more than read it.

<!-- Fields stored into repeatedly (2026-12-28). -->
- **A model or struct field stored into over and over no longer grows memory.** A computed tensor stored in a field (`m.w = clamp(m.w, -1.0, 1.0)`, `m.w *= 0.999`, `self.h = tanh(self.h + x)`) was never freed when the next store replaced it, so a train step or callback that assigns a weight or a running average kept one tensor of that size per step. Only a tensor stored by name was released. The result of a function that may hand back a tensor something else holds, or of a function value, is still kept.
- **A named list, dict or struct built from a field (`let xs = [m.w, ...]`) could be left holding a freed tensor** when the field was stored into afterwards; reading it stopped the program with `invalid tensor handle`. It now takes a reference of its own.
- Moving a model to another device after storing a tensor in one of its fields no longer leaves the next store releasing the tensor the move had already freed.

<!-- Unowned results: negation, pipes, inline comprehensions, compound element stores. -->
- **Four per-iteration tensor leaks: results that nothing owned.** Each kept one tensor (or one list of tensors) every time the statement ran; memory now stays flat, outside and inside `grad` blocks.
  - Unary minus on a tensor anywhere but directly in a `let`, e.g. `exp(-x)`, `(-x).sum()`, `w - (-g)`, `return -x`.
  - The value of a pipe to a builtin or a named function, e.g. `x |> double` or `x |> relu`. A pipe to a function value (`x |> g` with `g` a lambda) still leaks.
  - A comprehension written as the argument of `tensor_cat` or `stack`, as in `tensor_cat([self.head(x, h) for h in range(4)], dim=1)`: neither the list nor its elements were freed.
  - A list of tensors with a compound element store (`ws[0] -= g`) was never freed, nor was any tensor it held.

- In a `@flash_attention` method, a tensor read before the attention call in the same statement (`return self.bias + scaled_dot_product_attention(...)`) got a reference that was never released, so the tensor leaked once the field was stored again. It is now released after the call.

- **A tensor read from a name or a model field could be freed while the statement was still using it.** The program aborted on a freed tensor or printed wrong numbers. This happened when a call stored into the field (`sgd(m, m.w)`, `m.w * m.bump()`, `for w in [m.a, m.b]:` with `m.a = ...` in the body, `match` and `while let` on a field), and when the same statement bound the name again (`a + if c:` with `a = ...` in the branch, `match a:` or `for v in [a, b]:` with `a = ...` in the body). Such a read now takes a reference until the value is no longer in use. A store in a `fn` declared inside another function now counts as a store into that field.
  - The tensor that was replaced now lives until the statement ends: to the end of the loop for a `for`, of the current turn for a `while let`, of the whole statement for a `match`.
  - Programs that neither store into a field that is read nor bind a name again in these places compile to the same code as before.

- A statement inside a block expression (`x + if c: ... else: ...`) no longer frees what the surrounding statement is still using. It stopped compilation with a Cranelift verifier error or a compiler panic.
- **Memory safety of the change above.** A tensor the train block puts in a weight's field, or takes out of one, is held until that step or callback is over, so an argument, list, struct or tied field that borrowed it is not left pointing at a freed tensor.
- **An adapter weight stored by name** (`let v = ...; m.lora_A_... = v`) was freed by the next store while the name still held it. The slot now takes its own reference.

<!-- Assigned parameters keep training (2026-12-28). -->
- **A weight assigned in a train step or callback keeps training.** `m.w = clamp(m.w, -1.0, 1.0)` in `on_step`, or `m.w = m.w * 1.0`, put a new tensor in the field while the optimizer went on updating the old one: the weight stopped training, or the run died with `gradient for NONE`.
  - The stored values now go into the parameter the optimizer steps, as PyTorch's `w.copy_(v)` under `no_grad`. Optimizer state, weight tying, sub-models, `[Block; N]` arrays, accumulation, clipping, distill and `--source-ad` follow.
  - The assignment is in place from the end of that step or callback: a name bound to the weight earlier (`let old = m.w`) then shows the new values. Use `m.w.clone()` for a copy.
  - A plain `Tensor` field the loss reads is a parameter, so a target network or average kept in one and updated in a callback is now stepped by the optimizer too, as is one a `@no_grad` method updates from itself and nothing else (`self.h = self.h * 0.5 + 1.0`). Declare it `Buffer<...>` or start its name with `_`.
  - State the forward or step keeps in a `Tensor` field (a running mean, a recurrent `h`, a cache) is not stepped, and a field the loss never reads keeps exactly what the program stored.
  - Refused with a message: assigning a weight a different shape or an integer dtype, replacing the model or a sub-model with a new object, and assigning a weight under `--layerwise-accum` or `param_dtype=`.
  - Still not trained, as before: a weight updated in the step or a method from a tensor that reaches it through a variable or argument and is no weight or buffer (`let e = randn([3])`, then `m.w = m.w + e`). It is taken for state. Write it as one expression (`m.w = m.w + randn([3]) * s`) or assign it in a callback.
- `fp16` values smaller than 6.1e-5 in magnitude (subnormals) were read as half
  their value by casts, printing, elementwise ops and the tensor-parallel
  all-reduce.
- `zeros_like` and `ones_like` of a CPU `fp16` or `bf16` tensor now return that
  dtype, as PyTorch does; they returned `f32`. Code that added the result to an
  `f32` tensor now gets a mixed-dtype error: convert one side with `.to()`.
- As in PyTorch, `Adam`, `AdamW` and `Muon` can turn `fp16` weights into `NaN`
  with the default `eps`, which `fp16` cannot hold; pass a larger one, such as
  `eps = 0.001`.

- On the CPU, `fp16` and `bf16` tensors now work in every tensor op that `f32`
  works in: reductions, unary ops, softmax and log-softmax, matmul, the norm
  layers, convolution and pooling, sampling, and the tape gradients, broadcast
  gradients included. These stopped the program with `data_f64() called on
  non-f64 tensor` or `unsupported dtype` before. Results and gradients keep the
  tensor's dtype, sums are added up at higher precision (a long `fp16` sum does
  not stall at 2048), and a model with `fp16` or `bf16` weights trains.
- The stdlib losses and layers no longer stop with a mixed-dtype error on
  `fp16` or `bf16` tensors, or (for the losses) on `f64`: `cross_entropy`,
  `bce_loss`, `fused_kl_ce`, `Attention`, `GroupedQueryAttention`,
  `RotaryEmbedding` and `scaled_dot_product_attention`. `f32` results are
  unchanged.
  - `RotaryEmbedding.forward`, the `rope` builtin and `GroupedQueryAttention`
    also take `f64` on the CPU: the `f32` rotary tables are cast to `f64`.
  - As in PyTorch, each loss has the dtype of its predictions or logits, and
    `LayerNorm` and `RMSNorm` take an `fp16` or `bf16` input with `f32` weights.
  - An `fp16` or `bf16` loss is averaged in `f32` and rounded once. PyTorch adds
    the rows up in the logits' dtype, so its `fp16` cross entropy is `inf` on a
    large batch.
  - `grad_accumulation` with `Adam` or `AdamW` now works with `fp16` and `bf16`
    weights.
  - Two builtins for code that mixes an `f32` mask or table with a tensor of any
    float dtype: `cast_like(x, like)` is `x` in `like`'s dtype, and
    `half_to_f32(x)` is `x` in `f32` if it is `fp16` or `bf16`, else `x`.
- Still not working: `--source-ad` with `fp16` or `bf16`. Its constants are
  `f32`, so most of what it lowers stops with a mixed-dtype error, down to
  `w * 2.0` (the stdlib norms, rotary positions, grouped-query attention,
  `bce_loss` and `fused_kl_ce` among it). Leave the flag off.

- Training a model passed as a parameter with no type annotation (`def fit(model, data)`) is refused with a message that says to annotate it. It used to report `no struct layout found`.

- Under the default tape AD, a `train` block that runs while a `grad` block or another train step is recording (in a function called from it) now stops with a message. It would replace their recording, so their gradients came back zero.

- A `train` or `distill` block in a function of an imported module now compiles. Only the file passed to `nsl` had its optimizer imported, so it failed with `undefined function` naming the optimizer step.

- `clamp` with `min=` / `max=` written out of order (`clamp(x, max=1.0, min=0.0)`) is now a compile error. Arguments bind by position, so the bounds were swapped.

- A train block in a program with a `@pipeline` field is refused with a message. It used to panic the compiler; pipeline-parallel training is not implemented.

- A `train` or `distill` block now compiles inside a function, a model method, `for`, `while`, `if` and `match`. It used to fail with a missing optimizer function or "no struct layout found" for a model passed as a parameter or bound by a loop. `nsl run --monitor` now finds such a block too.
- `return`, `break` and `continue` that would jump out of a train block are compile errors. Set a variable inside the block and test it afterwards. A loop inside the step can still use `break` and `continue`.
- A train step or callback that rebinds a name holding a borrowed tensor (such as `let pred = model.w` outside the block) now releases only its own reference.

- A train step that binds `loss` when a `loss` already exists outside the train block no longer leaves that name pointing at a freed tensor. After training it holds the last step's loss; reading it used to abort with `invalid tensor handle`, and rebinding it could free an unrelated tensor.
- The `step` and `loss` parameters of `on_step` / `on_epoch` callbacks no longer change how outer variables of the same names are released after the train block.

- Reading `.T`, `.shape`, `.ndim` or `.data` of a parameter with no type annotation (including `.T` inside `@`), or a field of a model or struct passed to one, is now a compile error that asks for the annotation. It used to segfault, and `nsl run` only exited with code 1. Where the compiler cannot tell what a value is (for example a copy of such a parameter), reading a name from a tensor, model, struct or list now stops with a message.
- A function without a return type that returns a value now reports that the return type is missing instead of a Cranelift verifier error. Model methods are not affected.
- `d["key"]` on a value of unknown type that holds a dict now reads the key instead of treating the dict as a list and crashing.
- `nsl run` now reports a program killed by a signal (`terminated by signal 11 (segmentation fault)`) and exits with 128 plus the signal number.

- Reusing a name of another type as a `for` or `while let` variable and reading it afterwards is now a compile error. It printed a pointer, gave a wrong value, stopped with `invalid tensor handle` or failed with a verifier error. Reuse that is not read afterwards, or of the same type, works as before. Inside an enclosing loop such a reuse is refused at the loop itself.
- Unpacking `let (a, b) = ...` in a block into an outer name of another type is now a compile error, as a plain `let` already was.

- `neg` and `clamp` work on numbers (`neg(2.0)`, `clamp(x, 0.0, 1.0)`); they failed to compile. `neg(3)` stopped the program with `invalid tensor handle`.
- `neg`, `clamp`, `exp`, `log`, `sqrt`, `sin`, `cos`, `abs`, `reduce_max` and `gather` given a string, list, bool (for `neg`/`clamp`) or other non-number is now a compile error naming the argument. It used to stop the program, or fail to compile with a verifier error.

<!-- Gradients the autodiff tape lost (2026-12-25). -->
- **Several programs whose gradients were silently wrong, or that read freed memory, under `grad` and `train`.**
  - A tensor read out of a dict (`d["k"]`, `d.k`) got no gradient: the read makes a copy, which the tape did not record. `grad(d["k"])` and `grad(d.k)` returned zeros. Under `--source-ad`, `d.k` of a dict made outside the block is still misread.
  - A name bound to a borrowed tensor (a parameter, a weight, a list element) and reassigned under an `if` was copied before the `if`, whether or not the branch ran: the tape did not record the copy, so the gradient was silently zero, and the name no longer changed with what it was bound to. The same name rebound in a `match` arm, or by a `let` in a branch, freed the tensor it had borrowed. Such a name now takes a reference and is never copied. Loops that rebind one also no longer grow without bound.
  - The same held for a name rebound inside a branch of an `if` expression (`let y = if c: ...`): the program read freed memory. Those branches are now treated like the branches of an `if` statement.
  - Rebinding the target of a `grad` block inside it (`x = x + 1.0`, `let w = w * 2.0`), or passing a temporary as the target, freed a tensor the backward pass was still to read: the gradient came out as `0.0` or that of an intermediate. The block now holds a reference to its target. Such a block is differentiated on the tape also under `--source-ad`, which gave the gradient of the new value.
  - `return`, `break` or `continue` out of a `grad` block or a train step left the tape recording: later in-place writes were refused and every later operation was kept. These are now compile errors. A `break` or `continue` of a loop inside the block is unchanged.
  - `copy_data` overwrote its destination without recording it, so gradients through the copy were wrong. It is now recorded as a write of the whole tensor. Over a tensor that an earlier operation saved for the backward pass, the backward keeps a copy of the saved values, so `copy_data` is not refused.
  - The values `topk` picks had no gradient; they now carry it back to the elements picked, as in PyTorch. `topk` of a 1D expanded view also read past the tensor and now reads its elements.
  - `@no_grad` on a model method did nothing: the gradient ran through it. It was also keyed by the bare function name, so one decorated `helper` zeroed the gradient of every other function called `helper`. It now applies to the definition it is written on, methods included. A `--source-ad` block that calls a `@no_grad` method runs on the tape. An element write (`y[i] = v`) under `@no_grad` over a tensor saved for the backward pass is now refused, as PyTorch refuses it where the backward reads the value; a `copy_data` there keeps the saved values, as above.
  - A `grad` block inside another one, or inside a train step, left the outer gradient zero: the inner block restarted the one tape. It is now a compile error where it is written there, and stops the program where it is reached through a call. Under `--source-ad` an inner block that source AD extracts records on the outer tape and keeps working.
  - A tensor held by two model fields (tied weights) was stepped once per field, so weight decay was applied twice. It is now stepped once per optimizer step; checkpoints still record it under both names. Each extra name costs one zero tensor of the weight's size.
  - Parameters held in a `list`, `dict` or tuple model field were never trained and never saved. `train`, `model_save` and `model_load` on such a model are now a compile error naming the field; use `[Block; N]` or separate fields. A field that starts out empty (`= []`) or whose name starts with `_` is taken for state and allowed.
  - On the tape, an f64 parameter with no gradient, and an f64 embedding table, got an f32 zero gradient, and the optimizer or the next op aborted on the mixed dtypes. Both gradients are now f64.
  - A `grad` target that was a list, tuple, model or number type-checked and then aborted, and a computed one (`grad(a * 1.0)`) returned zeros. Both are now compile errors: a target is a variable, a field, or an element of a list, tuple or dict.
<!-- Local lists of tensors are released (2026-12-25). -->
- **A local list of tensors is freed together with its tensors.**
  - Such a list used to keep every tensor it held for the life of the program, so building one in a loop or in a function called in a loop grew without bound. A 200-step loop over 1 MB tensors went from 203–406 MB to 13 MB, and a 300-step `grad` loop through a function that builds a list from 42 to 13 MB.
  - This applies to a list bound to a literal or comprehension, whose name is only appended to, indexed, assigned by index, iterated, measured, printed or passed to `stack` / `tensor_cat`, and whose elements are only read, or put into another such list.
  - Every tensor put into it must be a new one: the result of arithmetic, a slice that copies, a builtin or tensor method that makes a tensor, or a call of a function or model of the program whose every `return` is one of these. A local bound only to such values counts, if it is not passed to a function or otherwise shared, or returned.
  - Anything else keeps the list's tensors, as before: a parameter, a field or another name for a tensor; the result of `to`, `.T`, `reshape` and the other views, of a function that may return its argument, of most imported functions, of a decorated function, or of a function value or pipe; returning the list or an element, binding an element to a name, passing either to a function, storing either in a struct, dict, tuple or a list that is not freed, slicing, `sorted`, `enumerate`, `zip`, `map`, a closure that captures it, writing the list inside a loop over it, or a loop variable name used a second time in the function. So does any list in a function with a `train`, `grad` or `quant` block of its own.
<!-- --source-ad gradient correctness (2026-12-25): blocks the extractor misread. -->
- **`--source-ad` no longer returns wrong gradients, with no error, for `grad` and `train` blocks it misread.**
  - Why: source AD builds its graph from the block's text. Where the text meant something else at run time (a weight under another name, a list or tuple index, a local sharing a name with an outer variable, a rebinding the graph did not hold), the gradient was wrong or zero.
  - Now compiled to match tape AD: aliases and tied weights of the target, a weight read under a name bound outside the train step or under a `@freeze`-d field tied to it, numbers captured from outside, locals and `const`s that share a name with outer variables, compile-time `if`s, and method scopes. A tied weight is stepped once, including under `grad_accumulation`.
  - Now falls back to tape AD with a warning: list, tuple and dict subscripts (int lists still compile), tuple unpacking, `match`, assignments to outer names, calls of closures held in variables, run-time `if`s that do more than choose numbers, and computed numbers used as shapes or other values fixed when the graph is built. Some blocks that used to compile now fall back. With `--layerwise-accum`, `--fuse-lm-head require` or WGGO layer pruning, a train step that cannot be extracted is a build error.
  - Stops at run time, with a message: a train step that reads a weight under such an outer or frozen name while using `--checkpoint-blocks`, `--layerwise-accum`, `--weight-stream`, `--transient-arena`, `--csha`, a fused LM loss, or a bf16/MXFP8 storage plan.
  - A tensor read out of a dict gets its gradient: `d = {"k": w}; grad(w): sum(d.k * w)` gives `2w`, as PyTorch does, where tape AD gives `w`.
- **Fixed: a train step that `--source-ad` handed to tape AD never updated its weights under `grad_accumulation`.**
- **Fixed: a `for` loop over a model's layers left its variable bound to a layer.** A loop variable with the same name as a model took that model's place after the loop, in both AD modes, and gave a wrong gradient under `--source-ad`.
- **Fixed: under `--source-ad`, `clamp` passed the gradient of a value exactly at a bound** (`clamp(x, 0.0, 1.0)` at `x = 0.0`), where tape AD and PyTorch give 0.
- **Fixed: under `--source-ad`, a `grad` block kept a tensor for each literal in it, and one for its backward pass, every time it ran.** A `train` step still does.
- **Fixed: under `--source-ad`, `scaled_dot_product_attention` with a whole-number scale (`(q, k, v, 2)`) stopped in the backward pass with `invalid tensor handle`.**

<!-- Codebase audit (2026-12-25): names bound by grad and destructuring. -->
- **Loops that use `grad` or take tuples apart no longer grow without bound.**
  - The loss, the gradient and destructured tensors are released when their names are bound again, with tape AD and `--source-ad`. A 100-step `grad` loop went from 44 to 9 MB; a destructuring loop from 159 to 9 MB.
  - This also fixes crashes when taking apart a list or a held tuple (also inside a `train` step) or matching on a temporary tensor, several use-after-free cases, and `grad` inside an `if` block now compiles.
  - Tuples are reference counted. A second name, a function that returns its argument, a closure's result or a second `let (a, b) = t` shares the tuple, and its tensors are released with its last holder; reading it again after taking it apart is safe. A closure that captures a tuple holds it until the closure itself is freed, so it may be passed, stored or returned.
  - A name that a destructuring `let` or `grad` bound again inside an `if` or `match` arm read as unset when the arm was not taken: `invalid tensor handle`, a build error, or a segfault.
  - `x = x` on a tensor, and `x = v` where `v` stands for the tensor `x` holds (a `case v:` of `match x`), freed it before taking its reference, and the next read stopped with `invalid tensor handle`. `x = x` and `let x = x` on a value of unknown type read freed memory.
  - Still kept, where some were released and could still be in use: tensors taken out of a list (`let [a, b] = xs`), tensors of a tuple stored in a list, dict or struct, or passed to a function value or to a parameter without a tuple type, tensors of a tuple whose element types are not all known, and tensors a function with unannotated parameters computes and returns in a tuple. Code that does this on every call grows with each call.
  - A function declared `-> Tensor` that returns a parameter with no type annotation now hands the caller a reference of its own; `let y = same(x)` could free `x`.
<!-- Loops over data loaders, and loops in train callbacks (2026-12-25). -->
- **Loops over a `DataLoader` no longer run for ever, or zero times.**
  - A `for` over a `DataLoader` inside another over the same one, or inside `on_step` over the loader being trained on, ran for ever or crashed. It is now an error that says so: a token loader has one stream.
  - A `for` over a `DataLoader` after its train block ran zero times; it now starts from the first batch.
- A loop inside `on_step` (with `break`, or over a loader) freed the step's loss twice: `invalid tensor handle`.
- `let v = d.x` on a dict, inside a loop, kept one copy of the entry per iteration.
<!-- Operator results of unknown type are kept by what holds them (2027-01-01). -->
- **An operator's result that has no type is no longer freed while something still holds it.** In `let f = |z| z + y`, the checker does not know the type of `f(y)`, or of `f(y) - y`. The program could stop with `invalid tensor handle`, or read freed memory. The same happened with untyped parameters.
  - It happened when the value went into a tuple, list, dict or struct, or was appended or stored in one.
  - It also happened to a second name (`let q = z`, `q = z`) or a closure that kept a name's value, after the name was bound again.
  - Each of these now takes a reference of its own. A closure gives its reference up when it is freed, unless it may hand the value back.
  - What a container or a second name keeps this way may not be freed until the program ends. In a loop that stores one each time, memory then grows.
<!-- Daily audit (2026-12-25): the checked shape of a reduction. -->
- **`sum`, `mean`, `reduce_max` and `gather` no longer have the checked shape of their input.**
  - `b * sum(w)` was refused as a shape mismatch between `b` and `w`, and a reduced axis was still checked at its old size: `sum(w, 1, false) + v` was refused for the right `v` and accepted for a wrong one, which then stopped at run time.
  - A reduction of everything now fits any shape. One along a literal `dim`, with a literal `keepdim`, has its exact shape, so mismatches are still compile errors. In any other case, and for `gather`, the shape is checked at run time only.
<!-- Mini-batched transformers (2026-12-25): wrong values found on the way. -->
- **`PositionalEmbedding` gave every position the embedding of position 0 for a `[1, seq, dim]` input**, silently, and other wrong positions or an error for other batch sizes. It read the batch size as the sequence length.
  - A table of one row (`max_seq = 1`) was also broadcast to every position of a longer sequence. A sequence longer than `max_seq` is now refused.
- **`embedding_lookup` on an fp16 table returned unrelated memory on CPU.** It copied 8 bytes per 2-byte element.
- **A negative integer literal under `--source-ad` became a tensor**, so a `-1` in a shape list put a tensor handle there.
- **`reshape` accepted two negative dimensions whose product matched the size**, e.g. `[-2, -6]` on 12 elements. It now refuses any negative dimension except one `-1`.
- **A shape list held in a variable and passed to `reshape` or `expand` is now freed.** `let s = x.shape` followed by `y.reshape(s)` kept one list per execution.
<!-- Codebase audit (2026-12-25): tensor casts. -->
- **Casting a tensor to the dtype it already has no longer frees it while it is still in use.**
  - `x.to(f32)` on an f32 tensor could show another tensor's values or stop with `invalid tensor handle`.
  - Packing into a custom dtype from fp16 or from a transposed view now stores the correct values, and packing from an integer or fp8 tensor is refused.
  - `stack([...])` and `tensor_cat([...])` no longer keep the tensors computed inside the brackets.

<!-- Codebase audit (2026-12-25): function values. -->
- **A closure that captures a variable no longer crashes when it leaves the name it was bound to.**
  - Copying it, passing it to a function, storing it in a list, dict, tuple or struct field, returning it, or capturing it in another closure segfaulted or died with no output. Every function value is now called the same way.
  - A closure holds a reference to each tensor it captured, so rebinding the original name no longer leaves it reading freed memory. A closure that never leaves the name or call it was made for is freed with what it captured. A tensor returned by a lambda belongs to the caller, which fixes a use-after-free with `|x| x`.
  - Using a string or list method, or an enum variant that carries values, as a function value is now a compile error instead of a crash.
<!-- Silent wrong results (2026-12-24): tensors as numbers, missing gradients, unclipped weights. -->
- **`grad_clip` now clips `Linear` weights, and a tensor used as a number gives its value. Training runs that use `grad_clip` under tape AD will have different loss curves.**
  - `int(t)`, `float(t)` and `bool(t)` returned the tensor's memory address, and `if t:`, `while`, `and`, `or`, `not` and `assert` on a tensor were always true. They now read the one element of a one-element tensor; any other size stops with a message. `if self.cache:` on a field still `none` is false, and `== none` / `!= none` work on tensors.
  - The compiler now refuses a tensor where only a plain number works: a shape, an index or slice bound, a range bound, a dimension argument, a seed, and `assert_eq` (which compared addresses).
  - Under tape AD, a transposed weight (`x @ w.transpose(0, 1)`, every stdlib `Linear`) got a gradient that `grad_clip` skipped with a warning. Backward now returns row-major gradients and clipping reads views through their strides; results match PyTorch's `clip_grad_norm_`.
  - `cumsum` and `nsl_tensor_where` had no backward rule, so every parameter behind them silently got zeros. They have one now. `pad_zero`, `repeat` and `scatter_add` stop with an error when a parameter's value reaches them inside a `grad` or `train` block.
  - `m(x)` on a model instance has `forward`'s declared return type (it was typed as the model).
  - Still not covered: where the compiler has no type for a value (an unannotated function or lambda parameter), these conversions and conditions still read the address.

<!-- Codebase audit (2026-12-24): names bound to a field's tensor. -->
- **`let t = b.t` keeps its tensor, and leaves the field its own.**
  - In a function, a `let` that read a struct's tensor field freed the field's tensor on return. The next read of the field stopped the program with `invalid tensor handle`.
  - After `let old = self.h`, a store such as `self.h = new` freed the tensor `old` still named. `old` then showed whatever was allocated there next, with no error.
  - The name now takes a reference of its own, given back when it is rebound or goes out of scope. A model field the program never assigns to is still only borrowed, so weights cost nothing extra.
<!-- Memory held by names (2026-12-24). -->
- **Strings, lists, tuples, dicts, structs and closures bound to a name are freed.** Each stayed allocated until the program exited, so a loop making one per step grew without limit.
  - The value is freed when its `let` runs again, when the name is assigned, and when the function returns. 300000 passes making a 1 KB string now run in 13 MB; they ran out of memory before.
  - A name is only freed when every use of it reads the value: subscripts, fields, `len`, `print`, `str`, `int`, `float`, string methods, `append` on it, `+` / `*` / comparisons, a `for` over it, calling it.
  - Any other use keeps the value until exit, as before: a second name for it, `return`, an argument to your own function, an element of another list or struct, a lambda that captures it.
  - Still held until exit: what your own function returns (`let xs = make()`), the strings inside a list (including the pieces of `split`), and anything in a function with a `train`, `grad`, `distill`, `quant` or `serve` block.

<!-- Temporaries that were never freed (2026-12-23). -->
- **Programs no longer keep tensors, shapes and strings they are finished with.**
  - A tensor passed to a standard-library or imported function was never freed, so `mse_loss(m.forward(x), y)` kept the forward output of every training step. The same held for a function that passed its argument on to a builtin, such as `return mean(p)` or `print(t)`. The compiler now reads the bodies of imported functions, and knows which builtins only read their arguments.
  - A shape written in place, as in `zeros([4, 4])`, `x.reshape([2, 8])`, `x.expand([..])` or `full([..], v)`, was kept on every call.
  - The strings made on the way to another one were kept: the pieces of an f-string, the inner results of `"a" + str(i) + "b"`, and the lines built by `print`.

  Peak memory of a 16×16 linear model that reshapes its output and builds an f-string in `on_epoch`, at 100,000 and 400,000 steps: 182 MB and 718 MB before, 13 MB and 40 MB after. What still grows there is the f-string bound to a variable.
  - Not yet freed: a string, list, dict, struct or closure that is bound to a variable.
<!-- --source-ad repeatability (2026-12-23): numbers in a source-AD step. -->
- **`--source-ad` keeps numbers and tensors apart, so `examples/codeforge_nano.nsl` prints the same losses on every run.**
  - `full([1], 64.0)` was passed the address of a tensor holding 64.0 instead of the number, and filled the tensor with that address. Addresses change from run to run, and so did the loss. `full([4], 64)` and `arange` with a step had the same fault, and `arange`'s step was dropped.
  - A whole number used with a tensor (`x * 2`, `x / x.shape[1]`, `if n > 1:`) reached the runtime as a tensor handle and stopped the program: `handle 0x2: not an address a tensor can live at`. Its type now reaches the backward pass, and comparisons and branches turn it into a tensor as arithmetic already did.
  - `6 / 4` is 1.5 under source AD too; it was 1.
  - The rule giving each value its type was written three times, in the extractor, the lowering and the memory planner, and did not agree. It is now one function, `wengert::result_type`. A runtime call that would turn an integer or a handle into a float argument is a compile error instead.
<!-- Tensors held by containers (2026-12-24). -->
- **A struct, model, list or dict no longer ends up holding a freed tensor.** A later read printed whatever had been allocated there since, or stopped with `invalid tensor handle`.
  - A computed tensor given to a constructor, or to a function that returns it inside a container (`Box(t=x * 2.0)`, `wrap(x * 2.0)`), now moves there. It used to be freed at the end of the statement.
  - A field takes its own reference to a tensor stored by name (`b.t = w`, `self.c = n`) and releases it when the field is overwritten, so a loop that updates state does not grow.
  - A list, struct or dict takes a reference to a named tensor only when it outlives the name: it is appended or assigned somewhere, handed to a function that does that, or read after the name is rebound.
  - What a struct or list holds is not reclaimed when the container is dropped, because structs and lists are not freed yet. A loop that keeps building containers around named tensors and storing them now uses that memory; before, it read freed tensors.
  - Not covered: a call through a function value or a lambda (`let f = wrap`, then `f(x * 2.0)`). The callee is not known at the call, so its argument is still freed there.
<!-- Codebase audit (2026-12): one meaning per name across the modules of a program. -->
- **Two modules of a program can define the same name, and each gets its own definition.** The compiler looked functions, models, structs and enums up by bare name across the whole program.
  - A model of your own named like one in an imported file stopped the build. The common case: your own `MLP` beside `from nsl.nn.layers import Linear`, whose file has an `MLP(in, hidden, out)`. Two library modules' `Scale` models did not link.
  - When the two definitions took the same parameters, the program silently used the wrong one: another module's function or struct layout, and under `--source-ad` the wrong method's gradient (a loss that went to infinity). A function of the user's named `mse_loss` or `relu` was differentiated as the builtin, and one named `constant_lr` replaced the learning-rate schedule.
  - `from m import f as g` was accepted and `g` was then undefined. It now works.
  - The loader renames before type checking: all but one definition of a shared name become `<module prefix>__<name>`, along with every reference. The entry module keeps its names. Errors print names as written, and an `@export` function keeps its C name.
  - `crates/nsl-cli/tests/module_names_gate.rs` covers each case. Six of its eight tests fail on the previous compiler.
<!-- Codebase audit (2026-12): programs the language had left behind. -->
- **Eight example, test and benchmark programs compile again, and a test keeps every program in the repository compiling.**
  - They still used `tape_start()`, an integer `dropout` flag, or `GroupedQueryAttention.forward` without its `training` argument. Nothing compiled them, so nobody noticed.
  - `tests/m17b_gpu_backward_test.nsl` now compares each GPU gradient with the CPU's. It used to print PASS without checking anything.
  - `benchmarks/bench_optimal_config.nsl` is now `models/coder50m/bench_optimal_config.nsl`, next to the model it imports.
  - `crates/nsl-cli/tests/programs_compile_gate.rs` compiles everything in `examples/`, `tests/`, `benchmarks/` and `models/`. It lists the 17 programs written to be refused.
<!-- Tensor indexing (2026-12-23): rows, slices and loops over a tensor. -->
- **`t[i]`, `t[a:b]` and `for row in t` work on a tensor.** They passed `nsl check` and then read the tensor as a list, which crashed.
  - An index drops its axis and a slice keeps it, on any axes: `t[-1]`, `t[2:5]`, `t[:, 0]`, `t[1:3, -2:]`. Each is a new tensor. `t[i, j]`, with an index for every axis, still reads a float, and now accepts negative indices, as does `t[i, j] = v`.
  - `for row in t` and comprehensions visit the rows. A value of unknown type is asked whether it is a list or a tensor.
  - Clear errors for what is not supported: a slice step, a tensor or string as an index, unpacking a tensor, assigning to a row or slice, and subscripting a batched value inside `@vmap`. An `@vmap` rewrite that failed was logged and the function run unbatched; it is now a compile error.
  - A subscript of a tensor under `--source-ad` sends the block to the tape, as `tensor_slice` does.
- **`.select()` has a gradient.** It was not recorded, so everything before it silently got zero. `select` and `slice` now share one copy, which moves whole runs instead of single elements.
- **Control flow inside a `grad` block or a tape-AD `step` compiles.** A tensor made in a loop, an `if` or a conditional expression was given a second reference, dropped at the end of the block, where the value is out of reach: `uses value from non-dominating inst`. Each recorded op already holds what its backward reads, so the second reference is gone. It was also released only once for a tensor used twice, so `d * d` in a tape-AD `step` leaked `d` every step.
- **A `grad` loss that ends in an operator, `x.sum() * 2.0`, is no longer freed before it can be read.**
- **A list keeps the tensors put in it.** `xs.append(t)` and `xs[i] = t` stored a handle the list did not own, so `t` was freed when its statement ended or its name was bound again, and `xs[0]` then read other data or stopped the program. Lists themselves are not freed yet, so neither are the tensors in them.
- **A nested loop frees its last tensors.** Each run of an inner loop lost the last value of every `let` in it.
- A comprehension whose element or condition makes a temporary tensor compiles, and frees it before the next element.
- A lambda captures the variables in every part of a subscript, `t[i:, k - 1]`, and a string may appear in any part.

<!-- Daily audit (2026-12-23): ints and floats mixed inside containers. -->
- **An int and a float mixed inside a tuple or a nested literal no longer print as other numbers.** A slot holds a float by its bits, and these cases read one type as the other with no error:
  - `let p: (float, int) = (1, 2)`, and the same tuple as an argument or a returned value: each element is now stored as the tuple's type says.
  - `[(1, 2.5), (2, 3)]`, `[[1, 2], [3.5, 4.0]]` and `[[], [1.5]]` lost their element type. Ints and floats now join inside nested literals as they do in `[1, 2.5]`.
  - `for x in (2.5, 1)` and `1 in (2.5, 1)` are refused, as `for x in (1, 2.5)` already was.
  - A list that cannot be joined and holds a float at any depth, such as `[xs, [1.5]]` with `xs` a list of ints, is refused.

<!-- Codebase audit (2026-12): the runtime half. -->
- **`nsl run --trace-ops` records a trace again, and `nsl debug` reads it.** Nothing started the recorder, so a traced run recorded nothing, wrote no file and never warned.
  - A traced run now writes `trace.nsltrace` when the program ends, and warns at the first operation whose output is NaN or infinite. What follows is mostly its consequence, so it is not repeated.
  - `nsl debug trace.nsltrace --find-nan` names the operation (`div`) where it printed a number. `--diff` reports a trace that went NaN where the other did not; it called the two identical.
<!-- ONNX export (2026-12-22): no file `to_onnx` wrote could be read by another program. -->
- **`to_onnx` writes files other programs can read, and refuses a model it cannot represent.** `to_onnx(model, x, "m.onnx")` runs the model once on `x` and writes the operations it ran.
  - No exported file could be loaded: three field numbers of the ONNX format were wrong (`node`, `name`, `raw_data`), so ONNX Runtime reported a corrupt file. The only tests read the files back through the same definitions.
  - A model with more than one layer crashed the program. The trace named each value by its address without keeping the tensor alive, so a freed value was read later, or two values got one name. The trace now holds what it names.
  - The result of an operation the trace does not know (`gelu`, `sum`, `x[0:2]`, ...) was written as a constant: the file loaded, and answered every input with what the example input gave. The program now stops with exit code 19 and names the operation that needed the value. The same goes for a number read out of a computed tensor (`x.mean().item()`, `x[0, 1]`), for random values, and for writing into a weight inside `forward`. Values the program states (`zeros`, `arange`, a scalar, a mask filled element by element) are written as constants.
  - Now recorded: `bias_add` (every `Linear` layer), a tensor with a scalar, and copies. `transpose`, `unsqueeze`, `reshape`, `expand` and `cat` carry the axes or shape ONNX requires, and inputs and outputs have their real shapes.
  - A file that cannot be written ends the program; it was logged and the program went on.
  - A CI test exports a model that uses every supported operation and compares ONNX Runtime's results with NSL's on two inputs.
<!-- Codebase audit (2026-12-22): two memory bugs that an optimised runtime exposed. -->
- **An optimised runtime catches a tensor that is used after it was freed.** Freeing a tensor overwrites the marker in its first word, and every handle check reads that marker. In a release build the optimiser removed the write, because the memory was about to be freed. On Windows a freed tensor therefore still looked alive: using it went unnoticed, and a second free of it corrupted the heap. On Linux the allocator overwrites that word itself, which hid the problem. The write is volatile now, also for the gradient context of the C API.
- **With `-w`, `let z = x @ m.w` no longer makes `z` and `x` one tensor that is freed twice.** When the weight is the identity the compiler drops the matmul, and it handed out `x` itself as the result. Reassigning `z` freed `x`, and the next use of `x` aborted with "invalid tensor handle". The result is a copy now.
<!-- Base-language audit (2026-12-22): what the core language compiles, checks and prints. -->
- **The base language does what it says: loops, containers, strings, `match`, functions as values.**
  - Why: an audit of the language outside tensors and training found programs that compiled and then printed the wrong thing or crashed. Containers hold untyped 64-bit slots, and much of the compiler took every slot for an int.
  - Fixed (each compiled before, and gave a wrong answer, a crash or a link error):
    - floats and strings in lists, dicts, tuples, `zip`, `enumerate` and `sorted`: they printed as bit patterns, compared as pointers and sorted as ints;
    - `==` on strings, lists, tuples and dicts compares contents; `<` orders strings; `in` works on lists, tuples, dicts and strings;
    - `len("abc")` and `sum([1, 2])` crashed. `len`, `sum`, `mean`, `min` and `max` now take the containers they make sense for, and `min`/`max`/`abs` have types the checker knows;
    - `match` compares strings by contents, supports `|`, guards, negative literals and enum variants with or without the enum's name, and refuses a misspelled variant, which used to bind the value and match everything;
    - a function defined in a block changed the type of an outer function or builtin of the same name for the rest of the file;
    - a program with only definitions did not link. It now runs its `fn main()` if it has one, and `main` can be called like any function;
    - a program with an import and a function named `write`, `malloc` or the like replaced the C library's, and exited without a word. The entry module's functions are local symbols now;
    - strings are indexed, sliced and measured in characters. `s[i]` could split one;
    - a program that saves a file and loads it back (`load_safetensors("out.safetensors")`) did not compile until the file existed. The compiler reads a named file for its values only if it is there; `--cpdt` still requires it.
  - Refused at compile time, where the result had no meaning: mixed element types, swapped or missing struct fields, `x /= 2` on an int, ordering two tensors or two lists, `is`, a non-tensor passed to a parameter without a type, too many arguments to such a function.
  - New: `%=` and `//=`, chained comparisons (`0 < x <= 1`), `_` as a throwaway name, `print` with several values, `map`/`filter` over any element type without annotating the lambda, lambda parameters typed by the function they are passed to, `##` comments after code.
  - A `for` over a range counts instead of building a list, and dicts keep insertion order. A loop of 100M iterations: 0.74 s and 765 MB before, 0.07 s and 13 MB after (4-core cloud VM).
  - `spec/01-syntax-fundamentals.nsl.md` described features the compiler never had (generic functions, default parameters, `if … then … else`, `while let`, struct destructuring, list methods). Its examples are rewritten, and `the_spec_examples_run` compiles and runs them.
  - Ten runtime functions with no remaining caller are gone; `nsl_runtime::value` reads, prints and compares containers by their static type.

- **Weight streaming: the first prefetch into a new arena slot no longer races the kernels of the memory's previous owner.**
  - Under `--weight-stream --stream-arena --stream-prefetch`, the backward's first prefetch fills an arena slot allocated on the spot. `alloc_managed` hands out a caching-allocator block that the compute stream freed, and that block's previous owner may still have kernels queued. That is safe for compute-stream work, which runs after them, but the prefetch's HtoD runs on the non-blocking transfer stream.
  - Whenever the device ran behind the host, the queued kernels wrote their activations over the freshly prefetched weights. The layer then trained on those values: after one optimizer step its `norm_f` held values near -1.9 to 2.7 where the synchronous run had 1.0 ± 0.002, and the loss diverged from the third micro-step.
  - Found on the channel 0.13 certification lane. `ws_asyncwb_gate::asyncwb_plus_prefetch_bit_exact_ffn_gpu` failed while another process used the GPU.
    - The release/0.12 binary fails the same way, with the same wrong checkpoint. Earlier lanes passed because the GPU was quiet. No production recipe streams weights.
  - How it was pinned down, all outside cargo on the same fixture:
    - Prefetch alone fails under a matmul co-tenant; async writeback alone does not.
    - `CUDA_LAUNCH_BLOCKING=1` makes every run bit-exact.
    - After one step, only the pack prefetched into the new slot differs from the synchronous run.
  - A new slot now records a compute-stream event when it is created, and its first prefetch makes the transfer stream wait for it before the copy.
  - A slot released by a writeback-free (forward) evict records one too. No current schedule needs that event: the backward's first prefetch into such a slot re-uploads the same pack. It closes the same hazard for a schedule that prefetches another pack there.
  - A synchronous upload is already ordered after the compute stream by the legacy stream, so it only returns the event. Teardown waits on outstanding events before freeing a slot. If a slot's last fill was itself a prefetch, the CPU gather into its pinned stage first waits on the event.
  - Measured with frozen runtimes (each binary beside its own `lib/libnsl_runtime.a`), four async runs per cell:
    - With the events disabled: 0 of 16 bit-exact, at 50 µs and 200 µs launch lag, under the co-tenant, and with async writeback added.
    - With the fix: 20 of 20, including async writeback under both the co-tenant and the lag.
    - The new-slot event alone: 8 of 8. The release event alone: 0 of 8.
  - `NSL_TEST_KERNEL_LAG_US` (test hook) stalls the compute stream before every `kernel_launch` with a host callback, so the device runs behind the host on every run. The new `asyncwb_plus_prefetch_bit_exact_ffn_lagging_device_gpu` sets it to 200.
- **Tests that run a nested `cargo` no longer rebuild the workspace, twice.**
  - 46 test files (40 in nsl-cli, 6 in nsl-codegen) spawned `Command::new(env!("CARGO"))`, mostly `cargo run -p nsl-cli`. The nested cargo inherited the package variables `cargo test` sets on a test process: `CARGO_PKG_NAME`, `CARGO_MANIFEST_DIR`, `CARGO_PKG_VERSION_*` and, for nsl-codegen, `OUT_DIR`.
  - The build scripts of ring, libc, anyhow, thiserror and proc-macro2 declare `rerun-if-env-changed` on those, and cargo compares them against its own environment. So the nested cargo re-ran them ("the env variable CARGO_PKG_NAME changed") and rebuilt everything above: ring → rustls → ureq → hf_hub → nsl-runtime → nsl-codegen → nsl-cli. The next plain `cargo`, without the variables, rebuilt it all again.
  - Found on the channel 0.13 GPU certification lane. A job on a fully prebuilt tree spent 20+ minutes compiling, and it was the second cause, after the build.rs watch below, of 0.12's 44–95 minute jobs.
  - Every spawn now goes through `crates/nsl-cli/tests/support/nested_cargo.rs`, which removes those variables. Cargo sets them itself for every compiler, build script and program it runs, so the nested build and the program it runs still see them. In a two-crate reproduction, the nested build through the helper is `Fresh` and the plain spawn is `Dirty`.
  - `nested_cargo_env_gate` fails on any code line outside the helper that names `env!("CARGO")` or `Command::new("cargo")`, so a spawn wrapped over lines or routed through a variable is caught too. It also pins which variables the helper removes and which it keeps (`CARGO_HOME`, `CARGO_TARGET_DIR`, `CARGO_PROFILE_*`, `RUSTFLAGS`).

- **Build: nsl-codegen no longer rebuilds whenever another feature set of nsl-runtime is built.**
  - `crates/nsl-codegen/build.rs` watched `target/<profile>/libnsl_runtime.a` (`rerun-if-changed`). That file is the uplifted copy, which cargo rewrites from whichever build last had nsl-runtime as a root (`--workspace`, `-p nsl-runtime`), each with its own features, and which is absent until such a build runs.
  - So alternating two feature sets in one target directory made nsl-codegen stale every time. A missing file made it stale on every build. Everything that links nsl-codegen relinked behind it: nsl-cli and the integration-test binaries.
  - `scripts/gpu-cert.sh` does exactly that, a workspace build with the unified features and then per-target runs with each package's own features. On the 0.12 certification lane, jobs estimated at about 14 minutes ran 44-95, most of it rebuilding an already-built tree.
  - The script now reruns on `build.rs` only. The watch bought nothing: the crate bakes in only the path, and `linker.rs` finds and checks the archive when `nsl` links a program, so a rebuilt runtime is seen without rebuilding nsl-codegen.
  - Checked both ways on a built tree: with the old script, touching the uplifted archive or deleting it recompiled nsl-codegen and nsl-cli; with the new one, neither recompiles anything.
- **CUDA graphs: a region containing a dropout forward now captures.**
  - Before, `--cuda-graphs` never captured a region holding a dropout forward (`nsl_dropout_key_f32`, or `nsl_dropout_f32` under `NSL_DROPOUT_REGEN=0`).
    - The kernel took its counter base by value, and the base advances by every dropout's length each step.
    - The region's recorded argument bytes therefore never repeated, and the region recorded forever.
    - Found while tracing the arena-parity gate (#894): parameter byte 50 advanced by 0x80 every step.
  - Both forward kernels take a trailing `seed_ptr`. When it is null they use `seed` as before. Otherwise they read the base from the two u32 words at `seed_ptr`, low word first.
  - Only inside a graph region does the runtime pass the base through an 8-byte device word, with `seed = 0`. The word is written by `memcpy_htod`, an in-region pseudo-op whose payload each replay refreshes into the graph's staging buffer.
  - Outside a region the base stays by value, so there is no upload and no host stall. The key kernel records the base it used, so the backward and the replay are unchanged.
  - Measured on the `cuda_graph_gate` fixture with dropout 0.25 on both blocks (20 epochs, accumulation 2):
    - Before: 2 of 4 regions captured, with 12 replays.
    - After: 4 of 4, with 24 replays, the same as the dropout-free fixture.
    - The loss stream is byte-identical to the eager run on both the key and the mask paths.
  - Verified:
    - New `cuda_graph_dropout_forwards_capture_and_redraw_every_step_gpu`. It requires the capture and replay counts of the dropout-free control, and a loss stream byte-identical to eager. Two mutants fail it:
      - the base passed by value again fails the capture count;
      - a constant base in the word fails the loss stream.
    - The interpreter gates (`dropout_kir_equivalence`, `dropout_regen_kir_equivalence`) also run each forward with the base in a word and a decoy by value. Through the word, every byte of memory matches the by-value launch, the key's base words included, and the mutation tests try both forms.
- **bf16 parameter storage.**
  - `print` of a bf16 or f16 tensor showed `?` for every element; it prints the values.
  - Under `--weight-stream`, a callback whose only model read sat inside a conditional expression, a lambda or another expression the callback analysis did not walk ran without the residency bracket, on evicted (null) parameters. A conservative scan of the whole callback now brackets it (with writeback).
  - `nsl_tensor_l2_norm` (`--monitor`'s weight and gradient norms) read every tensor that was not f32 as f64: a bf16 or f16 tensor was read over 4x its allocation and its norm came back as garbage (the health JSON's `weight_norm_total` was `null`). Each dtype is now read at its own width, and an unsupported one is refused. `.item()` of a bf16 or f16 device scalar read 8 bytes from a 2-byte buffer the same way; it reads the two bytes, and refuses dtypes it does not know.
  - `--param-dtype bf16-sr` (the CSLA mode) was not in the execution fingerprint, and its checkpoints save the f32 working view, so resuming one without the flag, or an f32 run's checkpoint with it, silently changed the arithmetic of every streamed parameter. The build records `pdt=bf16sr-ws` and the runtime refuses a resume across the key in either direction.
- **bf16 activation storage.**
  - Under `precision = "bf16"`, a GEMM with a bf16 output that cublasLt does not serve (below 2^28 multiply-adds, or a shape it declines) went to `cublasGemmEx` with a bf16 C, which rounded it twice: at 64x520x1001, 4,672 of 64,064 outputs were one bf16 ulp from the correctly rounded value. It now writes f32 and rounds once to nearest even.
  - `tools/refcheck`: the bf16 gradient criterion compared with `>`, so an all-NaN gradient passed.
- **Training speed.**
  - `--checkpoint-compress bf16` dropped the flash forward's saved logsumexp, so every backward recomputed it (108 ms per call); a Coder-1B update took 9.2 s instead of 2.9 s.
- **Memory.**
  - `--layerwise-accum` and `--weight-stream` did not free a checkpointed block's interiors at the block's end (D1 in `models/benchmarks/MEMORY_OPTIONS_2026_11.md`): every block's interiors lived to the end of each micro-batch's forward, so both ran out of memory at Coder-1B on a 32 GB card. Both now free per segment, as the other schedules do. Under `--layerwise-accum` the accumulation window also buffers the shape stubs that stand in for a freed interior; the streamed forward frees a segment's interiors before evicting its weights. `NSL_CCR_SEGMENT_FREE=0` restores the old lifetimes in every mode. Measured with `tools/perfcheck` (allocator / driver peak): Coder-1B bf16 `--layerwise-accum` 19.57 / 20.77 GiB, 1.75 GiB under the same flags without it (21.32 / 22.59); `--weight-stream` with every layer streamed 14.35 / 15.57 GiB, down from 25.13 / 28.49. Coder-500M `--layerwise-accum` 18.19 / 20.22 GiB, down from 21.56 / 25.44 (speed 1.005x). It is still 7.5 GiB above its control: the window buffers the force-saved dropout outputs and masks (0.94 GiB per micro-batch at dropout 0.1) for all 8 micro-batches. Bit-exact under `--deterministic` at 50M, against the kill switch and against the schedules without layerwise accumulation.
- **CUDA runtime.**
  - The fused v2 flash-attention forward and `csha_with_saves` built their kernel argument arrays (raw pointers to locals) before the last writes to those locals: the per-row loop reassigned its pointers behind the array, and the multi-tile path reassigned tile parameters after taking their addresses. Writing a local by name after taking a raw pointer to it and then reading through that pointer is undefined behaviour in Rust; the launches read the right values only because the compiler did not exploit it. Each array is now built after its values are final.
  - `nsl-runtime` is clippy-clean with `--features cuda`; CI runs `cargo clippy --workspace --features cuda,nsl-runtime/test-hooks -- -D warnings`.

- **CEP.**
  - CEP head importance read `wq` along its input axis, cut `wk`/`wv` by query head and ignored `wo`; it pruned live heads and kept dead ones.
  - CEP ranked FFN neurons by `w_gate` alone and never found NSL's FFN weights when scoring layers.
  - CEP counted a tied output head twice (73.9M reported for the 48.8M model) and measured sparsity against that.
  - CEP's cost estimate omitted the attention matmuls and launch overhead and charged a stored score matrix beside a FlashAttention credit.
  - CEP memory and latency constraints could not steer the search; a missed sparsity target was reported as success.
  - CEP sliced weights kept stale stored head counts and lost tensor order; a dropped layer left its norms behind.
  - `--cep-profile` labelled a whole-forward time as "us/token".
- **CFIE.**
  - CFIE: each generated token has its own random draw (it was one quantile per request); new serve key `sampling: seed:`.
  - CFIE speculative decoding emits exactly the tokens plain decoding emits, under the configured temperature / top-k / top-p.
  - CFIE decode block applies RoPE in the half-split (Llama / `RotaryEmbedding`) convention.
  - CFIE samplers honour `norm_eps`; a sampler with no candidate reports an out-of-vocabulary id instead of token 0; prefill no longer runs the sampler on every prompt token.
  - CFIE weight binding checks tensor shapes, not element counts.
  - CFIE build report prints the launches the build makes and no estimated speed.
  - JSON-schema grammars accept only JSON (numbers, escapes, UTF-8, `required`, bounded whitespace).
  - `@speculative`: draft sampling and verification draw from the seeded generator.
  - `nsl_grammar_*` functions return -1 with no grammar installed instead of aborting.
- **WGGO, CPDT and the CSHA planner.**
  - WGGO planned every model as one built-in layer (d_model 512, 8 heads, FFN 2048). Plans, budgets, costs and memory now come from the model's own shapes; when a shape cannot be determined WGGO declines to plan, and flags that act only through the plan become compile errors.
  - `--wggo-memory-budget` refused budgets far larger than a small model, and its "Peak memory" was sized at the cheapest configuration and not the plan's.
  - `--wggo-weights` scored every tensor as 512 wide with 8 heads; missed its own retention threshold through f32 rounding; reused a cache across prune fractions and models; and ranked layers for `--wggo-layer-prune-fraction` by normalisation gains.
  - WGGO chose pruned heads together with a CSHA level that needs every head, planned CSHA level 3 where CSHA rejects it, always targeted A100-SXM, refused feasible budgets through bucket rounding, printed an infinite step time for an infeasible layer, and planned packing for unpacked grouped-query attention.
  - The 32-bit moment pin for embedding and LM-head parameters now applies.
  - CPDT assumed 8 blocks, so on a deeper model the wrong block was treated as last; weights-file names with a leading prefix now join their parameter.
  - CPDT's ZeRO cost model charged data-parallel training no communication and tied every configuration; it now follows the ZeRO paper's volumes per micro-batch.
  - `--cpdt-report` printed a built-in layer's size, and an inference-only MoE program under `--cpdt full` was refused as inert.
  - MoE routing dropped over-capacity assignments in token order without renormalising the survivors.
  - INT8 blockwise stochastic rounding reseeded identically on every call; the caller now supplies the seed.
  - The CSHA planner planned decorated attention on a nominal shape, used a constant level-1 saving, named a kernel the build does not emit, and passed the nominal 8 as the forward launch's head count.
- **WRGA adapters and `-w`.**
  - An adapter on a non-square weight aborted with a matmul dimension mismatch.
  - The class in an `@adapter` target was ignored.
  - With `NSL_WRGA_FUSED_CUDA=1`, an adapter on a 3-D activation aborted under `--source-ad`.
  - With `NSL_WRGA_FUSED_CUDA=1`, the fused kernels returned wrong values for outputs larger than 16 × 8 or ranks above 8; such calls now run the ordinary operations.
  - `print(m.lora_A_<site>.sum())` printed a tensor handle.
  - The WRGA randomized SVD was biased on low-rank weights (σ₁ = 1.333 for a true 1.0).
  - 8-bit-float checkpoints (`F8_E4M3`, `F8_E5M2`) were decoded as `byte / 127`.
  - WRGA report: mismatched units on the pruning and activation lines; adapter parameter count of `rank × 1024` per site; "Fused: n/n" for programs with no adapters; a memory plan that shared slots between activations the backward pass reads.
  - The false warning that `alpha` is ignored for gated LoRA.
  - `-w`/`--weights` on `nsl run` and `nsl build` now loads the file's tensors into the model (`Model.field`, `field`, or the parameter's path such as `blocks[0].w` / `blocks.0.w`). Previously the compiler specialised code to the file's values while the model kept its initializer: a weight initialised to twos, compiled against an identity file, printed `x` for `x @ self.w`.
  - the M52b weight constant fold freed its constant twice (abort with "invalid tensor handle") and emitted it unaligned.
  - Under `-w`, `from_hf(repo, m)` counts as overwriting parameters. A program that called it could have its matmul specialised away while running with the HF weights.
  - The M52b weight fold of BF16/F16 weights produced garbage (2-byte data labelled f32). Folds are computed in f64 and converted to the operands' dtype and device at run time. A broadcast sum of two weights no longer panics the compiler.
  - Two `@adapter` targets naming the same `Class.field` are a compile error. Previously only the first applied and both saved under the same tensor names.
- **CCR checkpointing.**
  - `--checkpoint-blocks` no longer recomputes interiors the backward reads only for shape (the product feeding each residual add) or not at all.
  - `--checkpoint-budget-mib` is used once and is the number given: no second application under `--checkpoint-stride auto|dp`, no FASE Deferred credit. The knapsack weighs by operation count instead of 25/4/1 per byte.
  - `--checkpoint-stride dp` counts only what a partition recomputes, reports "kept N of M" against the real anchor count, and uses the local GPU's constants (or says it could not).
  - `--checkpoint-compress` casts each save at the end of its segment instead of after the whole forward.
  - The CCR stride gates and the nondeterministic-baseline parity fallback could not fail; they now can.
- **Quantization, KV compression and sparse tensors.**
  - `quant` blocks: a strided (e.g. transposed) field was quantized in storage order; a model with a sub-model aborted or ran the wrong layout, differently from run to run. Blocks now read tensors in logical order, stage GPU tensors to the host, copy sub-models and `[Model; N]` arrays recursively, and match `exclude:` against dotted paths.
  - GPTQ (`nsl-runtime` `gptq.rs`, not reachable from NSL): group parameters are taken from the original weights and errors are spread with the Cholesky factor of H⁻¹. Output error is now about a fifth of round-to-nearest (was above it) and matches a NumPy reference.
  - `nsl_nvfp4_quantize` with the Hadamard flag returned transform coefficients; it now returns the reconstruction.
  - KV block quantizers: oversized blocks return an error instead of panicking; `nsl_kv_quantize_and_store` honours its token offset; `nsl_kv_compress_ratio` counts per-block metadata (1.60× / 2.66× for a 4×16×64 block, not 2× / 4×).
  - A per-channel or per-group `quant` request on a 0-D tensor read past its empty shape; it is refused like an out-of-range axis.
- **Accumulation (FASE), packing (PCA) and data loading.**
  - Gradient accumulation: a run whose micro-batch count is not a multiple of `grad_accumulation` steps once more at the end on the mean of the micro-batches its last window holds, instead of discarding them. `--layerwise-accum` cannot and prints a warning.
  - `DataLoader(shuffle = true)` permutes sequence windows instead of whole batches, on the plain and the packed path. The order of data in every shuffled run changes; a shuffled checkpoint from before is refused on resume.
  - GPU dropout: the mask stream no longer repeats every 2^32 elements.
  - A packed `DataLoader` row with more than 256 documents no longer aborts the run.
  - The fused packed-attention forward declines a sequence longer than 16384 positions instead of writing past its segment-id buffer.
  - A module with a `packing = true` dataset, `@flash_attention` and a train block reading any `DataLoader` no longer fails to compile with an internal verifier error.
  - `tools/hfcorpus/verify.py` compares every validation document with the training stream.
  - Event stream: `bf16_lt_counters` and `bf16_cast_cache_counters` are registered with their stderr markers.
  - Two kernel equivalence tests no longer depend on the unspecified sign of `max(-0, +0)` or of a produced NaN, and pass in release builds.
- **Distillation and source AD.**
  - Source-AD `mse_loss` / `l1_loss` gradients when prediction and target broadcast.
  - `gelu` is the tanh approximation on every device; the GPU computed `x·σ(1.702x)`. The GPU GELU adjoint's two wrong constants (0.0357143 and 0.105920 for 0.0356774 and 0.107032) are corrected.
  - `@fused_lm_ce(dtype = "fp16" | "bf16")`: the backward and the large-vocab finalize now use the logits the forward rounded, so the gradient is that of the computed loss.
  - Fused loss kernels: negative targets other than −100 no longer give a NaN loss; a target ≥ `vocab_size` aborts naming the row; a wrong row count names the decorator the program contains.
  - A failed fused KL-CE kernel launch exits (code 13) instead of training on a zero loss.
  - `let t = t0` of a tensor takes its own reference (double free at exit; in-place aliasing).
  - `print` of a tensor the checker could not type prints the tensor; `for block in self.blocks` types the loop variable's fields.
  - `nsl check --cpkd-design-student`: the layer map is spread over the teacher's depth, last to last.
  - `models/coder-rl/train_grpo.nsl` schedule sized to its 210-step run; coder-rl comments corrected.
  - Source AD resolves a call inside an inlined function or method in the module it was written in (its own functions, then builtins, then imports); an imported body no longer calls the importing module's same-named function, and an imported module's own function named like a builtin is no longer replaced by the builtin.
  - Inside an inlined free function, names are its parameters and locals only; a parameter named like a model no longer resolves to that model; a model argument sends the function to the tape.
  - A write through a subscript or a field (`y[i, j] = v`, `obj.field = v`) is no longer silently skipped by source AD. A function containing one is not inlined, and in a block body the block falls back to the tape (a distill block refuses).
- **CSHA attention kernels.**
  - CSHA fused backward: gradients are f32 from end to end. dO was narrowed to f16 unscaled and dQ, dK, dV, dWq, dWk, dWv were stored as f16, which is zero below 2.98e-8; at dO around 1e-7 dQ was 82–89% wrong.
  - CSHA tensor-core backward (Tier B.2): dO is prescaled by a power of two per (batch, head) slice before its f16 conversion and dQ, dK, dV are unscaled exactly; dS saturates instead of overflowing.
  - CSHA launchers launch `batch × heads` blocks under head pruning; with batch above 1 later batch elements were left zero.
  - CSHA launches pass the active-head count of the kernel's own configuration, not the planner's nominal 8.
  - A refused `@flash_attention` forward launch traps instead of returning a zero output.
  - Tier B.1: the address-keyed weight cache is removed; weights are re-read on every launch.
  - training through @flash_attention with --csha is now a compile error; the CSHA fused backward's gradients do not match a reference (wrong beyond one tile, fails beyond one head). Compile without --csha to train on the unfused attention.
  - @flash_attention kernels launched at a sequence length that is not a multiple of their tile (64 by default) wrote past the end of their output into a neighbouring tensor; such launches are now refused.
  - the CSHA backward launcher refuses a null projection weight instead of faulting the GPU.
  - The Tier B.2 CSHA backward also refuses a sequence that is not a multiple of its tiles.

- **Tape AD returned a zero gradient through a fused elementwise chain or
  a `clone`.** Two holes in the autodiff tape, both silent, both in the
  default AD mode of `nsl run`:
  - A chain of elementwise ops inside a function or model method
    (`tanh(sigmoid(u))`, `relu(a + b)`, `neg(log(u))`) is fused into one
    runtime call that records nothing on the tape. The compiler avoids
    this inside a `grad`/`train` block's own body, but functions are
    compiled without knowing a tape may be live. Every parameter behind
    such a chain in a model's `forward` got a gradient of exactly zero,
    with the loss correct; the run stopped only if every parameter was cut
    off. The fused call now runs as its separate recorded ops whenever a
    tape is recording.
  - `x.clone()` was invisible to the tape, so `let c = w.clone()` followed
    by a loss on `c` gave `w` a zero gradient. A clone written in the
    program is now recorded as an identity.
- **Reduced-precision optimizer moments destroyed training.**
  `--wggo-memory-budget`, `--wggo-moment-precision` and `--cpdt full
  --weights` stored Adam's second moment as f16. Its per-step increment
  for a gradient of 1e-3 is 1e-9, below half of f16's smallest subnormal,
  so it stayed zero and the step became `m_hat / eps`: a constant gradient
  of 1e-3 moved a weight from 1.0 to -0.85 in 200 steps where f32 moments
  reach +0.82. `--wggo-memory-budget` alone triggered it, at any budget.
  The second moment is now always f32 and a reduced first moment is BF16,
  which cannot underflow; the same run ends at 0.8158. The saving is
  therefore 2 of the 8 moment bytes per parameter, and the planner's byte
  accounting says so. With a budget and no other evidence the planner now
  keeps full precision wherever it fits.
- **Gradient accumulation computed a different optimizer for Lion, SOAP,
  Muon and `@fase(mode = off | full_buffer)`.** That path accumulated the
  sum of the micro-batch gradients instead of their mean, counted
  micro-batches instead of optimizer steps in Adam's bias correction, and
  applied `grad_clip` to each micro-batch before summing. `@fase(allow_v_approx
  = false)`, which reads as "be exact", selected it. All paths now match
  standard accumulation, and AdamW matches PyTorch to the last digit on
  every one. Muon under `--layerwise-accum` had copied the same sum and
  micro-batch count so as to stay bit-identical to that path; it follows
  the correction and is still bit-identical to it. Under `grad_clip`,
  `no_decay = [...]` was also ignored by the per-parameter step that
  `--training-reference` forces.
- **`--checkpoint-blocks` re-drew `randn` when it recomputed a block**, so
  the gradient was taken through activations the forward never produced.
  Random draws are now always saved.
- **`@wrga(mode = manual | hybrid)` trained nothing under `--source-ad`**
  and exited 0; tape AD ignored the mode and trained everything. Both AD
  modes now train what `@freeze` leaves trainable.
- **An `@adapter` on a `[batch, seq, d]` activation aborted at the first
  optimizer step when the build pinned a target** (`--target sm_80`).
- **MoE expert capacity ignored `top_k`**: balanced top-2 routing at
  capacity factor 1.0 dropped half its assignments, and later tokens left
  the layer as zeros. `--cpdt full` also replaced a user's
  `@moe(capacity_factor)` with 1.0.
- **A `DataLoader` worker that panicked ended the epoch early with exit
  status 0, or hung the run.** It now aborts the process.
- **`m.blocks[i]` on a `[Block; N]` model field read garbage** and aborted
  on first use; only `for block in self.blocks` could reach the elements.
- **`quant` blocks destroyed any tensor whose values excluded zero**: a
  normalisation gain of [0.90 .. 1.04] came back as 0.14 in every element.
- **`sample_top_k` / `sample_top_p` aborted at `temperature = 0`**; zero is
  now greedy.
- **Any `-w` run whose model held a matrix at least half zeros aborted**
  in the weight-aware sparse matmul. A dense tensor returned by a function
  with "sparse" in its name aborted at its first `+`.
- **Misleading output.** `--csha` on a model it does not apply to printed
  a fusion plan and a "6.00x speedup" while compiling an identical object;
  it now says it was not applied. The WGGO importance note printed several
  times on every compile, including builds that never mention WGGO. A
  CUDA-enabled runtime warned "A prior GPU operation failed" at every
  `grad` block of a CPU run.

- **Pretraining did not learn at 500M and 1B: the attention backward
  underflowed its gradients.** The flash-attention backward runs its
  matmuls on f16 tensor-core operands and converted `dO` and `dS` to f16
  unscaled. Gradients of realistic size (1e-6 to 1e-8) sit below f16's
  normal range, so they kept a few bits or became zero.
  - **Measured against PyTorch** on the same weights and batch
    (`tools/refcheck`): at Coder-1B with the production flags the
    query/key projection gradients were 80% wrong in the top block and
    every other parameter 6-12% wrong in the lower blocks. After the fix:
    0.2% and 0.1%.
  - **Effect on training.** One epoch of an 8.2M-token corpus, same
    initial weights and batch order, held-out loss (the corpus's unigram
    entropy is 8.18):

    | | before | after | PyTorch twin |
    | --- | --- | --- | --- |
    | Coder-500M, lr 3e-4 | 8.27 | 6.64 | 6.63 |
    | Coder-1B, lr 1e-4 | 8.21 | 6.85 | not run |

    Throughput is unchanged: 400 steps at Coder-50M took 46-51 s before
    and 40-46 s after on a loaded machine.
  - **The fix is exact.** The backward is linear in `dO`. Phase 1 records
    `max|dO|` per (batch-head, q-tile); phase 2 scales that tile's `dO` and
    `D` by a power of two before the f16 conversion and unscales its
    dQ/dK/dV contributions.
  - **Recipes.** The learning rates in `models/coder500m` and
    `models/coder1b` were measured against the broken gradients and are
    not re-derived here.
- **The learning-rate schedule was applied one step late.** The scheduler
  ran after the optimizer step, so `schedule(k)` was first used at step
  `k + 1` and the first optimizer step of a run trained at the optimizer's
  constructor rate: a warmup run took its first AdamW step at the peak
  rate. Without accumulation the same happened on the first step after a
  resume. The rate is now computed at the top of each micro-step.
- **GPU elementwise ops skipped broadcasting for operands of equal length.**
  `[3, 1] - [1, 3]` on GPU returned a `[3, 1]` tensor of three differences
  where the CPU returns the 3x3 result. The broadcast path was keyed on
  length; it is keyed on shape.
- **Wrong gradients on the GPU tape path**, each silent:
  - activation backward (relu, gelu, silu, sigmoid, tanh, clamp) read a
    strided gradient or input in storage order;
  - the GELU backward was the adjoint of the tanh form while the GPU
    forward is the sigmoid form;
  - `reduce_max` sent its whole gradient to index 0 of the reduced dim;
  - `gather` along dim 0 scattered only the first gradient row;
  - under `--deterministic`, `sum` / `mean` over a dim were not recorded,
    so no gradient flowed through them.
- **`t += e` on a tensor was compiled as integer arithmetic on the two
  pointers**; the program exited 1 with no message. It is lowered as
  `t = t + e` (likewise `-=`, `*=`, `/=`).
- **Source AD computed the wrong thing without a diagnostic** in four
  cases: a compound assignment was dropped from the graph;
  `.transpose(i, j)` with dims in variables had zero gradient;
  `softmax(x, d)` / `log_softmax(x, d)` with a non-literal `d` used the
  last dim; `abs'(0)` was -1. The first is now differentiated, the second
  and third decline to tape AD, and `abs'(0)` is 0.
- **CPU `sum` and `mean` accumulated f32 data in f32.**
  `sum(ones([20000000]))` returned 16777216. They accumulate in f64.
- **Three CPU ops read strided views in storage order** (`lt_scalar`,
  `multinomial`, the fused RMSNorm dx backward); `dropout(x, 1.0, true)`
  returned NaN; `rand` could return exactly 1.0.
- **The stdlib's generic layers were initialised at unit variance.**
  `Linear`, `MLP`, `Attention`, `Embedding` and `PositionalEmbedding` used
  a bare `randn`; four stacked `Linear(256, 256)` gave a mean square of
  4.4e9. Weights are now `N(0, 1/fan_in)`, embeddings `N(0, 0.02^2)`.
- **The source-AD fallback is documented as it behaves.**
  - **What the docs said.** README and SPECIFICATION said a failed source-AD
    extraction always falls back to tape AD.
  - **What happens.** It falls back, with a warning, only when the tape can
    honour the request. It is a compile error for features only source AD
    implements: `--layerwise-accum`, `--fuse-lm-head require`, a WGGO layer
    prune, and `distill` blocks. It is also a compile error for a value the
    tape would have to guess, such as an unresolvable dropout probability.
  - **The `--fuse-lm-head require` refusal.** Its message was missing its
    `\` line continuations and carried runs of spaces. It is now pinned by
    `lm_head_inference_gate::an_unextractable_step_body_refuses_under_require_and_falls_back_under_auto`,
    the first test of that refusal.

- **`nsl build --emit-obj -o X` writes the object to X.**
  - **Before.** On a single-module program, `-o` was ignored: the object
    always went to `<stem>.o` beside the source.
  - **Linked builds.** A linked build also wrote its intermediate object
    beside the source. A failed link left it there, and two builds of the
    same file raced on that path. The intermediate now lives in the build's
    scratch directory, as the multi-module path's objects already did.
  - **Programs that import modules.** These emit one object per module, so
    `-o` cannot hold them. The build now says so instead of ignoring `-o`
    silently.
- **CPU ops honour strides: a transposed view no longer gets wrong
  gradients or a wrong forward.** The layout certificates added with the
  tape inventory (see Added) failed 32 tape runs across 20 ops, plus 3 source
  runs through shared kernels; all now pass, and every `TapeOp` is
  `Certified` (none `Defective`).
  - **The bug class.** CPU loops read tensor storage linearly
    (`data.add(i)`, a `memcpy` of the buffer), which is the logical order
    only for a row-major tensor. A `.transpose` after an op hands its tape
    backward a strided gradient view; a transposed input is read by the
    forward and saved for the backward as one. Those pairs were in storage
    order:
    - upstream gradient: ReLU, GELU, SiLU, Clamp, Sigmoid, Tanh, Softmax,
      LogSoftmax, LayerNorm, RMSNorm, Embedding dW, Conv2d, keepdim
      Sum/Mean/ReduceMax, Slice, BiasAdd db, MaxPool2d, Dropout, Unsqueeze;
    - saved input: ReLU, GELU, SiLU, Clamp, LayerNorm, RMSNorm;
    - forward: `bias_add`, dropout, `maxpool2d`, `conv2d` and
      `embedding_lookup` (the last two in both AD modes; source AD's conv2d
      backward wraps the same `conv2d_backward`).
  - **The fix.** One helper, `tensor::with_row_major`, runs a CPU loop on
    row-major versions of its operands: a row-major tensor is handed through
    as itself with one more ref, a strided view as a row-major copy, and
    every ref is released when the loop returns (copies are made with the
    tape paused). Each affected CPU path now takes its operands through it;
    GPU paths are unchanged.
  - **A contiguous bug in the same code.** `reduce_max(x, d, keepdim=1)` over
    a non-last dim sent the whole gradient to the last dim's first slot:
    `scatter_grad_to_argmax` did not step its gradient-index counter past
    the kept size-1 dim. It now does, as `broadcast_grad_along_dim` already
    did.
  - **A leak in the same code.** The CPU `maxpool2d` record site bumped its
    input's refcount, but `TapeOp::MaxPool2d` saves no tensor, so nothing
    released it: one stranded input per recorded call. The bump is gone
    (pinned by a unit test). The GPU record site has the same bump and is
    not changed here.
  - **Contiguous programs are bit-identical.** The CPU `--training-reference`
    run of `fixtures/posture_lm.nsl` (the GPU posture certificate's oracle)
    gives the same loss stream and trained parameters, byte for byte, as a
    build linked against the pre-fix runtime archive. So does a grad-block
    program over every touched op with contiguous operands, except where it
    uses `reduce_max(.., keepdim=1)` over a non-last dim; there the fixed
    gradient now equals the non-keepdim spelling's.
  - **Mutation-checked.** Removing the keepdim index step fails
    `reduce_max_keepdim_mid`; reading LayerNorm's backward operands without
    `with_row_major` fails `layernorm_vgrad` and `layernorm_vin`.
  - **Still open.** The GPU `reduce_max` record site saves an all-zero
    argmax, so its tape gradient goes to index 0 of the reduced dim (CPU
    only is certified).

- **Every accepted `--target` spelling now compiles `@flash_attention`
  instead of panicking.**
  - **The bug.** The CLI accepted `cuda`, `sm_<N>`, `sm<N>`, `cuda_sm<N>` and
    `cpu`, but `parse_gpu_sm_from_target` parsed only `cuda` and `sm_<N>`. On
    the other three, an `@flash_attention` compile panicked.
  - **A related inconsistency.** The fused-SDPA variant tables and the
    packed-attention planner treated `sm80` and `cuda_sm80` as host-only:
    null kernels and the CPU backward. `sm_80` got the GPU kernels.
  - **The fix.** `gpu_target::CompileTarget::resolve` maps every accepted
    spelling to `Cpu` or `Cuda { pinned_sm }`, and every consumer asks it.
    - The three SM spellings now mean the same thing.
    - Plain `cuda` generates for sm_80, as before.
    - `--target cpu` refuses `@flash_attention` with a typed error.
    - `validate_cli_target` accepts exactly what the resolver resolves.
    - The looser `GpuTarget::parse_sm_version`, which accepted uppercase and
      `sm_90a`, is gone.
- **`Buffer<...>` model fields no longer train, and an `int` or `str` field
  no longer aborts training and `model_save`** (found by the
  parameter-coverage gate).
  - **Cause.** Every walk over a model's tensors took a struct slot's `I64`
    type to mean "tensor", and judged trainability by leaf name alone (the
    `_` prefix and `inv_freq`). So a `Buffer<...>` field, non-trainable
    state per spec/02, went into the optimizer's parameter list under both
    AD modes. An `int` or `str` field is an `I64` slot too, so its value
    reached the runtime as a tensor handle: `n: int = 3` aborted every train
    block and `model_save` with "invalid tensor handle 0x3", and source AD
    counted it as a trainable parameter. A bare `Param` or `Buffer`
    annotation was taken for an unknown sub-model, so that field was never
    trained or saved.
  - **Fix.** Each field in a model or struct layout records its declared
    kind (`FieldKind`: tensor, buffer, nested, scalar), from the annotation,
    when the models are collected. Everything that picks a model's tensors
    reads it:
    - the parameter walk (`enumerate_*model_tensor_paths`), so the train
      block's parameter list and its checkpoint names;
    - `is_trainable_param_name`, which source AD's consumers use: the
      dead-gradient pass, gradient alignment and its `N/M trainable`
      summary, CCR, CSLA and the FASE hook;
    - `@freeze`'s pattern check;
    - the field list `model_save`, `model_load` and `from_hf` share.
  - **Buffers are saved.** `model_save` and `model_load` carry a Buffer the
    way they carry a `_`-prefixed tensor, from one shared field list, so the
    two stay symmetric. A train-block checkpoint holds the trained
    parameters only, so it no longer includes one. Scalar fields are written
    by neither. A train-block checkpoint written before this fix, for a
    model with a Buffer, lists the Buffer among its parameters, so resuming
    from it now refuses on the count/name check.
  - **Nothing else moves.** A model with no Buffer and no `int`/`str` field
    gets the same parameter list and the same files. These are
    byte-identical before and after, under both AD modes:
    - coder50m's `model_save` (199 MB);
    - the posture fixture's initial and trained `model_save`, its
      train-block checkpoint and `.optim` sidecar, and its loss stream;
    - the nested round-trip fixture.
  - **The gate.** `buf` is delisted from `KNOWN_DEFECTS` and must stay
    bit-identical in both modes. The fixture gains an `int` (in each
    `[Blk; 2]` element), a `float` (in the sub-model) and a `str` field. It
    prints them before and after training, and none may be saved or
    change. A fresh instance loaded from the trained file must save it back
    exactly, Buffer included.
  - **Mutation-checked.** With the Buffer handling reverted, `buf` moves in
    both modes. With only the name-based check reverted, source AD aborts
    aligning `m.buf` with the parameter list. With the scalar handling
    reverted in the walk, in `model_save`, or in both, both modes abort on
    "invalid tensor handle 0x3".

- **Numerical gates refuse NaN instead of scoring it a perfect match**
  (external review 2026-10-06, finding 2).
  - **How NaN was dropped.** Error metrics folded with `f32::max` (which
    drops a NaN operand), `if d > max` loops, or `if diff > tol` tests. An
    all-NaN kernel output therefore scored 0 error and passed. Seen in the
    packed-attention forward gate and about 70 more GPU/CPU gates, oracle
    validators and two-arm "bit-exact" comparisons (both arms NaN compare
    equal).
  - **The fix.** Both operands of every comparison are now asserted finite
    first, including the reference side. Loss-stream parsers refuse a NaN
    token instead of dropping it.
  - **Production fixes.**
    - The in-program `assert_close` used `diff > tol`, so it passed on NaN.
      It now fails on any NaN, and treats an infinity as close only to the
      same infinity.
    - The training health monitor labelled a NaN gradient norm "(healthy)".
  - Weakened checks: none (audited).

- **Packed attention's source-AD wiring is certified** (external review
  2026-10-06, finding 6). `ScaledDotProductAttentionPacked` was the one
  attention primitive marked `Uncertified`: its kernels had an f64 oracle,
  the compiled program did not.
  - Four certificates in `source_ad_rule_cert.rs` take `grad` of the packed
    builtin and compare loss and raw q/k/v gradients, under both AD modes,
    to an f64 segment-causal oracle.
  - The cases are: two documents; three uneven documents, one of length 1;
    a batch whose rows pack differently; and a 0.9 scale, which settles
    whether the CPU paths honour a non-default scale (they do).
  - An oracle that ignores document boundaries fails all four.
  - On the CPU these cover the decomposed forward and the segment-aware
    flash backward reference, not the GPU kernels.

- **The fused loss kernels' source-AD wiring is certified on silicon**
  (finding 6). `FusedLinearCe` and `FusedKlCe` were `Uncertified`: their
  kernels had f64 references, but a compiled program's gradients through
  them did not. They exist only inside a GPU `train`/`distill` block, so a
  CPU `grad` certificate cannot reach them.
  - `fused_loss_gradient_cert_gpu.rs` certifies each with ONE compiled
    `SGD` step.
    - Every loss operand is a model field.
    - SGD has no momentum or decay, so the update is exactly `lr * grad`.
    - The loss is scaled by 0.37, so the backward must honour the upstream
      gradient.
    - Two of the eight targets are the ignore index.
  - `(before - after) / lr` is compared to an f64 central difference of the
    composite loss over every parameter entry. The distill certificate also
    asserts the teacher did not move.
  - Measured on the RTX PRO 4500 (worst absolute error):

    | Loss | dx | dW | db |
    |---|---|---|---|
    | LCE | 1.6e-8 | 1.5e-8 | 6e-9 |
    | KL-CE | 1.4e-8 | 8e-9 | 6e-9 |

    Tolerance is 1e-4 of the largest gradient.
  - A mismatched loss scale fails the LCE certificate, and a wrong KL
    weight fails the KL-CE one.
  - `ad_cert_status` now names these certificates. The coverage gate reads
    them from a `GPU_CERTS` list, each entry checked to be a GPU-ignored
    test of that name.
  - Packed attention also gets a GPU twin, `sdpa_packed_step`. It is one
    compiled step through the FUSED kernels, with the forward's launch
    counter and the GPU backward's dispatch line asserted.
    - Shape: 1×2×64×32, three uneven documents.
    - Reference: exact f64 gradients, the analytic attention backward,
      itself spot-checked against central differences.
    - Measured: dq/dk/dv at 7.3e-4 / 8.8e-4 / 5.8e-4 of scale, inside the
      packed parity gate's f16-operand bound of 1e-2.
    - An oracle that ignores document boundaries fails it.

- **An explicit `--matmul-mode` (and `--bf16-rounding`, `--bf16-min-ratio`,
  `--bf16-lt-workspace-mib`) beats an inherited environment variable, even
  when its value equals the default** (external review 2026-10-06). The
  matmul flags decided "the user omitted this" by "still equals the default",
  so `--matmul-mode tf32` with `NSL_MATMUL_BF16=1` in the environment ran --
  and fingerprinted -- bf16. The valued flags are now `Option`s and
  `MatmulExplicit` records which fields were set; only the others take an
  environment fallback. `--matmul-mode` / `--bf16-rounding` refuse a
  misspelled value (`tf23` silently meant tf32).
  - **The runtime honours an explicit mode too.** Codegen marks an explicit
    `--matmul-mode` (a flag bit in `nsl_set_matmul_config`'s mode; a default
    build emits the same constant), and `resolve_math_mode` then ignores
    `NSL_MATMUL_TF32` / `NSL_MATMUL_PEDANTIC`, with a warning. Without the
    flag they keep their meaning -- harnesses build once and pick an arm per
    run with them.
  - **One arithmetic identity.** The cuBLAS banner names where the mode came
    from (the flag, a variable, the compiled mode, the default) instead of
    always crediting an environment variable, and a checkpoint's `mm=` records
    the mode the runtime dispatches (`effective_exec_fingerprint`, used by save
    and resume alike), so a runtime override can no longer hide behind a
    compiled `tf32`.
  - **Compatibility:** a checkpoint saved by a run whose runtime override
    changed the mode (`NSL_MATMUL_TF32=0`, `NSL_MATMUL_PEDANTIC=1`, or a
    `strict-matmul` build) recorded the compiled `mm=tf32` while computing
    something else; resuming it now compares against the mode that runs and
    refuses, as it should have. Runs without overrides are unaffected. The
    on/off flags (`--no-bf16-cast-cache`, `--bf16-lt`, `--no-bf16-lt-tune`)
    are explicit only when passed, so their variables still apply otherwise.
  - Gates: CLI unit tests (explicit default beats each variable; typos
    refused), the codegen env test (explicit tf32 vs `NSL_MATMUL_BF16=1`),
    `resolve_math_mode_from` precedence tests (CUDA builds), `with_mm`, and
    `exec_fingerprint_resume_gate::an_explicit_default_matmul_mode_beats_an_inherited_variable`
    (fails under the old rule: the checkpoint records `mm=bf16`).

- **Source AD trains with the norm epsilon the program set.** The stdlib
  `LayerNorm` / `RMSNorm` pass their `eps` field to the kernel; source AD
  could not read a float field at compile time and baked 1e-5, so after
  `m.ln.eps = 0.5` the tape trained with 0.5 and `--source-ad` with 1e-5 --
  silently, since 1e-5 is also the field's default (external review
  2026-10-06). A norm's eps is now `NormEps`: a compile-time constant
  (literal, or a value the extractor proves) or the op's scalar operand read
  at run time (a model field), honoured in the forward, every backward
  expansion, the fused RMSNorm-backward passthroughs and the residual fold.
  An eps computed by an expression source AD cannot pass at run time
  declines the block to the tape, and a scalar field that cannot be loaded
  is a compile error -- never a default. The CSHA fused launches now pass the
  norm's own eps (they used the CSHA config's 1e-5 whatever the program
  said); the backward reuses the forward's value. Calibration binaries bind
  an eps field to its declared literal (they run no program statements).
  Gates: certificates `layernorm_field_eps` (was a recorded known failure),
  `rmsnorm_field_eps` and `rmsnorm_field_eps_reused`;
  `source_ad_norm_field_eps_gate` trains a model with reassigned stdlib norm
  eps under SGD -- tape, source AD and the fused RMSNorm backward agree, and a
  control at the default eps does not; a calibration build test.
- **The checker refuses a tensor on a device that cannot hold its dtype
  (C5 step 5).**
  - `types::device_support` is the (device, dtype) table:
    - The GPU computes f32 and stores fp16, bf16 and i32.
    - The CPU computes f32 and f64 and stores fp16, bf16 and i32.
    - f64 on any GPU device is refused.
  - Until now the only enforcement was the runtime fatal at upload. Three
    places are now compile errors naming `.to(f32)`:
    - a type such as `Tensor<[n], f64, cuda>`;
    - `x.to(cuda)` of a known-f64 tensor;
    - `m.to(cuda)` of a model with an f64 field, which names the field
      through sub-models and model arrays.
  - Assignability compares devices before the unknown/rank-0 shape bypass,
    which used to skip that comparison as it did dtype (fixed in step 4).
  - That needed the device types to be honest. Builtins like `relu` and the
    train callback's `loss` were typed `cpu` whatever their operand. They
    now have an open device, which only creation builtins (host tensors)
    and annotations set.
  - A model field annotated with a device is checked against its
    initialiser like any binding.
  - `.to(cuda)` still types its result's device as open. The runtime moves
    a binary op's second operand to the first one's device, so programs mix
    moved and host tensors, and a precise device would refuse them.
  - `@target` is not a placement (it is validated and then unused), so
    there is nothing to check there.
  - `nsl check` over the 328-file corpus baseline: no file changed.
- **`@export` and DLPack hold tensors to what they declare (C5 step 6).**
  - **Declared dtype and device, both directions.**
    - The wrapper discarded an export's declared dtype and device. A
      host descriptor under the wrong tag reached the implementation: f64
      under an f32 declaration computed garbage, and int8/int32 hit an
      `assert_eq!` inside `extern "C"`, which aborted the host (a Python
      interpreter under nslpy).
    - Results went back with whatever tag the runtime tensor had, under the
      declared signature.
    - Every import now goes through `nsl_desc_to_tensor_expect`, and every
      result through `nsl_export_check_result`. A mismatch returns -1, and
      the error names the parameter and the reason.
  - **Malformed descriptors are refused instead of crashing the host.**
    These used to abort or misread:
    - a negative or huge `ndim`;
    - a null shape;
    - a negative dimension;
    - an element count that overflows;
    - null data;
    - a negative stride;
    - a CUDA `device_id` that wrapped to the CPU (-1, 255);
    - tag 10 (`int8_blockwise`, an internal tag whose buffer is not `len`
      bytes).
  - **DLPack import validates the same fields**, plus `lanes` (vector dtypes
    used to import as their scalar) and `byte_offset` alignment. Every
    refusal now sets the error; `nsl_model_call_dlpack` used to report every
    one as an unsupported dtype.
  - **The checker refuses an `@export` tensor dtype with no C API tag**
    (int64, uint8, bool, fp8, …). The header lowering used to turn an unknown
    spelling into f32.
  - **nslpy decodes results by tag** (f64, f32, f16, bf16, int8, int32).
    `read_output_desc` used to accept only tags 0 and 1, and the gradient
    reader read f32 whatever the tag said.
  - **Gate:** `exports_hold_descriptors_and_results_to_their_declared_dtype`
    (interop) checks two things:
    - a byte-and-tag round trip through an identity export per dtype;
    - seven refusals (wrong tag in, wrong tag out, four malformed layouts,
      tag 10).

    Disabling either check fails it. With the input check off, the child
    aborts exactly as before. There are also unit tests for the DLPack
    fields, the declared device, the checker refusal and the nslpy decoders.
- **Checkpoints survive a crash during the save, and the sidecar pairs with
  the whole model file** (external review 2026-10-06).
  - `model_save` wrote the `.nslm` in place, so a crash mid-write destroyed
    the previous checkpoint. It now writes a temporary unique to the process
    and call (`<path>.tmp.<pid>.<n>`, so two processes saving one path
    cannot take each other's file away), fsyncs it, and renames it into
    place.
  - `train_checkpoint_save` already used temporaries but renamed them
    without an fsync and with nothing to undo a half-finished commit: a
    crash between the two renames left the new model beside the old
    sidecar, which the next load refused while the previous model was
    already gone. Both temporaries are now fsynced, the renames run model
    then sidecar with a directory fsync after each, and the load completes
    the commit when `<path>.optim.tmp` pairs with the model and the current
    sidecar does not.
  - The pairing signature sampled the model's first and last MiB, so a
    same-size change in between went unnoticed and the resume applied
    moments saved for different weights. The sidecar now records
    `model_sha256`, a SHA-256 of the whole `.nslm`, and the load checks it
    in preference to the old `model_sig` (still read for older sidecars).
  - The bf16 operand-cast stochastic-rounding counter
    (`NSL_MATMUL_BF16_ROUND=sr`) was not saved, so a resume restarted it at
    zero and reused the first steps' dither. It is now `bf16_sr_ctr` in the
    sidecar (0 when an older sidecar has none).
  - Gates: `train_checkpoint_gate.rs` builds the interrupted state exactly
    (step-4 model, step-2 sidecar, step-4 sidecar as the temporary) and
    requires a bit-exact continuation, plus refusal without the temporary;
    a 3.2 MB model with one byte flipped in the middle must be refused by
    the hash. Removing the recovery call or the hash check fails them.

- **Checkpoint loads validate the whole file before changing anything.**
  (External review 2026-10-06.)
  - `model_load` counted entries by substring and only WARNED on a count
    mismatch, then copied positionally. It ignored offsets and sizes, sliced
    an unchecked header length, and found a short file mid-copy, after
    earlier tensors were overwritten.
  - It now parses the header as JSON and requires the entries to tile the
    data section exactly. Every entry must match the live parameter at its
    position in count, dtype, shape and size, and all of this is checked
    before the first byte is copied.
  - `model_load` now also passes the parameter names (new ABI row
    `nsl_model_load_named`), so a model whose same-shaped parameters were
    reordered is refused instead of loaded swapped. Names match across the
    train checkpoint's `m.blocks.0.w` and `model_save`'s `blocks[0].w`, so
    loading a checkpoint for a weights-only warm start still works.
  - The train resume (`nsl_train_checkpoint_load`, which now takes the names
    list) validates the model file the same way. It also checks every
    sidecar entry's name, dtype, shape, size and offset, and the sidecar's
    total length, before restoring θ or the moments. A truncated sidecar
    used to be found after θ was overwritten.
  - **Behaviour change:** a count mismatch is now an error, not a warning.
    A train-block checkpoint holds only the trained parameters, so loading
    one into a model with buffers needs `tools/nslm_splice.py`. That was
    always the case; the loader used to proceed and misload.
  - Gates:
    - `model_checkpoint_dtype_tags.rs`: count, truncation, oversized header,
      reorder, and the cross-scheme name match.
    - `train_checkpoint_gate.rs`: a reordered model refused by both the
      resume and `model_load`, and a truncated sidecar.

- **C5 step 3: one default float dtype, f32, and an `f64` annotation stores
  f64.** The checker typed every `zeros`/`ones`/`full`/`rand`/`randn`/
  `arange` f64 while the runtime made f32, and an annotation changed the
  checker's type and nothing else: `let x: Tensor<[3], f64> = full([3], 0.1)`
  held f32 0.1 (`0.10000000149011612`). Now the default is f32 on both
  sides, and an annotated declaration's dtype -- f32 or f64 -- is the
  creation's dtype: the checker records it on the call, and codegen calls
  new `_dtype` creation FFIs for the f64 case, which compute in f64 (the
  random ones draw the same stream, unrounded). An unannotated creation
  emits exactly the call it always did. `zeros_like`/`ones_like` of an f64
  tensor are f64; `f16` is accepted as an alias of `fp16`; the training
  callback's `loss` is typed f32. Gate: `dtype_creation_follows_checker`.
  **Visible to programs:** a function parameter annotated `f64` no longer
  accepts an unannotated creation (it is f32, as it always was at run time);
  the `examples/m28_*`, `m10_symbolic_dims` and `m10_fn_shape_errors`
  programs now annotate the f32 they pass. Source AD lowers creation calls
  to the f32 FFIs, so a grad or train block holding an f64-annotated
  creation falls back to the tape, whose codegen honours it.

- **C5 step 2b: moving a tensor to the GPU no longer changes its dtype.**
  An upload is now a byte copy of the same dtype, like the download since
  step 2a. The GPU stores and computes f32, so an f64 tensor is refused --
  `Fatal::UnsupportedDtype`, naming `.to(f32)` -- instead of being narrowed
  behind the program's back
  (`docs/superpowers/specs/2026-09-26-dtype-semantics-design.md`).
  Runtime parameters were already f32 on both devices (every creation FFI
  makes f32), so a normal model moves unchanged. What still minted f64 now
  mints its operand's dtype, so nothing in a normal program reaches the
  refusal:
  - **Source-AD scalar operands** (`x * float(n)`, an int shape term) were
    f64 rank-0 tensors that `reconcile_device` uploaded next to a GPU
    tensor. They now take the tensor operand's dtype (f32 without one), and
    the SDPA scale is read straight to f64 instead of round-tripping
    through a tensor.
  - **`argmax`, `multinomial` and `topk` indices** were f64 whatever the
    input; they now take the input's dtype (exact below 2^24).
  - **Token ids** from `tokenizer.encode`/`encode_batch`, the CFIE bridge,
    speculative and disaggregated decoding are f32 (they were f64);
    `nsl_cfie_tensor_to_tokens` accepts f32 and f64.
  - **Sparse results** take their operand's dtype: SpMM/SpMV the dense
    operand's, `to_dense` the dtype its source had (`from_dense` now records
    it). They were f64 whatever the operand, which the GPU fallbacks then
    uploaded.
  - **The deterministic scatter-add** read its index, source and output
    tensors as raw f64, misreading the f32 tensors the runtime makes (and
    walking past an f32 index tensor); it now reads each in its own dtype.
  - **Gradient accumulation into a GPU buffer** (`nsl_grad_accumulate_add`,
    FASE's grad migration) converts a host gradient to the accumulator's
    dtype on the host -- explicitly, through the new
    `nsl_grad_migrate_like` -- before the upload.
  The `model_load` dtype-mismatch message no longer claims a CPU model
  holds f64 parameters.

- **Source AD: seven wrong gradients the rule certificates caught**
  (`source_ad_rule_cert.rs`; each fix delists its ratchet entry, and every
  one of them passed under the tape):
  - **`abs`** applied `sign(x[0])` to every element. Its backward is
    `where(x > 0, 1, -1)`, and `nsl_tensor_where` took the output's SHAPE
    from the true branch, here a scalar, so the 12-element result claimed
    shape `[]` and the next multiply broadcast its first element.
    `where` now takes shape, device and dtype from the first full-size
    operand and refuses any operand that is neither full-size nor scalar
    (it used to read past the end of one).
  - **`clamp`** never clamped: the extractor built `Clamp{-inf, +inf}` for
    every call. Literal bounds are now read off the call; a grad block with
    non-literal bounds falls back to the tape instead.
  - **`tensor_cos`/`tensor_sin`** used the identity rule, kept on the
    theory that they only ever see frozen RoPE tables. They now have
    `-sin(x)·ȳ` and `cos(x)·ȳ` and save their input.
  - **`matmul([3, 4], [2, 4, 3])`** returned `da` with the batch dim left
    in (24 values for a 12-element `a`). `dA = ȳ @ Bᵀ` is now reduced to
    `A`'s shape, as `dB` always was. The reduce is a refcount bump when
    nothing was broadcast; every training CLIF snapshot gains one
    `reduce_to_shape` and one `free` per backward `dA` matmul, nothing
    else.
  - **`mse_loss` / `l1_loss`** gave the target no gradient. It now gets
    the negated pred gradient, reduced to its own shape.

- **Reductions and softmax over a dim, in both AD modes**
  (`source_ad_rule_cert.rs`: `sum_dim`, `mean_dim`, `softmax_dim0`,
  `log_softmax_dim0` delisted; `sum_dim_neg`, `sum_dim_keepdim`,
  `softmax_mid`, `log_softmax_mid` added):
  - **Source AD turned `sum(x, d, 0)` / `mean(x, d, 0)` into a FULL
    reduction**: the extractor built `Sum{dim: None}` whatever the
    arguments. A literal dim with keepdim off is now honoured, and its
    backward re-inserts the dim and expands (`SumDimBackward`;
    `MeanDimBackward` now does the same after its 1/size scale). A
    non-literal dim, or keepdim on, falls back to the tape.
  - **`sum(x, -1, 0)` and `mean(x, -1, 0)` reduced EVERYTHING** outside
    source AD: `-1` is the runtime's global-reduction sentinel, and the
    call path passed the user's dim straight through (so
    `examples/m31_reduction_fusion.nsl`'s softmax divided by the global
    sum). A negative dim is now resolved against the rank first, so `-1`
    is the last dim, as for `reduce_max` and `softmax`, in both AD modes
    (`sum_dim_last`, `mean_dim_last`).
  - **Softmax / log-softmax backward summed along the LAST dim** whatever
    the softmax's `dim`, so `softmax(x, 0)` had a wrong gradient. The sum
    now runs along the softmax's own dim. `dim = -1` keeps the old code; a
    literal positive dim (`log_softmax(logits, 1)` in the `csla_ffn`
    fixtures, the last dim there) drops one `nsl_tensor_ndim` call.
  - **Tape: `sum(x, -2)` aborted the backward.** The forward resolved the
    negative dim and recorded it raw; the backward cast -2 to `usize`.
    Reductions now resolve it in the backward, for sum, mean and max.
  - **Tape: a keepdim reduction's gradient read the wrong stride**, since
    the backward skipped the kept size-1 dim without stepping past it. A
    reverted fix makes `sum_dim_keepdim` read an out-of-bounds denormal.
- **A WGGO layer prune is part of the checkpoint's execution record.** #807
  made `--wggo-prune-layers` / `--wggo-layer-prune-fraction` delete whole
  blocks from the forward, but left them out of the exec fingerprint. A
  resume that dropped or changed the prune continued the checkpoint under a
  different model without a word.
  - **The keys.** The record now carries two arithmetic-class keys, so a
    mismatch refuses the resume:
    - `prune_layers=` holds the sorted, deduplicated layer names;
    - `prune_frac=` holds the fraction and an FNV-1a digest of the
      `--wggo-weights` file it ranks blocks by, so the same request over
      different weights is a different model.
  - **Only when requested.** The keys are the one deliberate exception to
    the fingerprint's "no key omitted" rule. Layer prune did not exist before
    them, so a checkpoint without them was unpruned, and a key absent on both
    sides is the runtime's back-compatible case. An unpruned build therefore
    still resumes every existing checkpoint.
  - **Gates.**
    - `exec_fingerprint_resume_gate::changing_the_layer_prune_on_resume_is_refused`
      saves a pruned run, resumes it with the same prune, then refuses an
      unpruned resume naming `prune_layers: checkpoint blocks.1 -> this run
      <absent>`.
    - Unit tests pin the rendering (sorted, absent when off, the digest
      follows the file's content) and the refusal in both directions.
    - Dropping the key from the arithmetic class fails the gate.

- **Source-AD LayerNorm: wrong `dx`, unreduced `db`, ignored eps**
  (`layernorm`, `layernorm_eps`, `rmsnorm_eps` delisted; `layernorm_3d`
  added):
  - `dx` was the normalization backward of `ȳ`, not of `ȳ·γ`: right only
    for γ = 1. `LayerNormBackward` now takes γ (its two unused slots are
    gone).
  - `db` flowed through unreduced, at the input's shape (`[3, 4]` for a
    `[4]` β); it is now reduced to β's shape.
  - The extractor built every `layernorm`/`rmsnorm` with eps 1e-5. A
    literal eps, or one that resolves to a constant, is now baked in.
    **Still open:** an eps read from a model field (`self.eps`, as the
    stdlib `LayerNorm`/`RMSNorm` modules pass it) cannot be read at compile
    time and stays 1e-5 -- the modules' default, but source AD ignores a
    reassigned `m.eps` that the tape honours. Certificate
    `layernorm_field_eps` pins it as a known source-AD failure.

- **`gather` and `tensor_cat` under source AD; negative dims on the tape**
  (`gather`, `cat_dim0`, `cat_dim1` delisted; `gather_neg`, `cat_three`,
  `cat_neg` added):
  - **`gather(t, d, idx)` crashed** ("invalid tensor handle 0x1"): every
    call argument became an operand, so the lowering passed the dim
    CONSTANT as the index tensor. The op now has `[t, idx]` and a literal
    dim (else the tape). Its backward emitted `ScatterAdd`, which lowers to
    the EMBEDDING scatter (rows into a table sized by the largest index) and
    never saw the input's shape; new `nsl_tensor_gather_backward` (ABI row
    684) scatters into zeros shaped like the input, as the tape does. The
    `csla_ffn` fixtures use this spelling; their snapshots (compile-only)
    had encoded the crash.
  - **`tensor_cat([a, b], d)` gave its operands no gradient**: the list was
    the op's operand. The list literal's elements are now the operands
    (a list held in a variable stays on the tape), and each gets the slice
    of the gradient it occupied, at an offset read from the preceding
    operands' sizes. The backward used to slice `[i, i + 1)`, right only
    when every operand was one wide.
  - **Tape: `gather`, slice and `cat` with a negative dim** recorded it raw
    and cast it to `usize` in the backward; `tensor_cat([a, b], -1)`
    aborted. They now resolve it, like the reductions.
  - **Both modes: a gather along a non-trailing dim lost its gradient.**
    `gather(t, d, idx)` selects whole `prod(shape[d+1..])`-wide slices, but
    the shared backward (`scatter_gather_grad`) added back ONE element per
    index; it now mirrors the forward's loop (`gather_dim0`, `gather_mid`).
- **Source AD: a grad block over SDPA crashed the compiler, and the
  attention backward ignored a non-default scale** (`sdpa`, `sdpa_causal`,
  `sdpa_scale` delisted):
  - "FunctionBuilder finalized, but block block3 is not filled". The fused
    SDPA dispatch ends in its join block, but callers track where to keep
    emitting through `state.current_block`, which nothing updated: `main`
    read the entry block, saw its `brif`, and skipped its `return`.
    `compile_wengert_ops` now leaves `state.current_block` at the builder's
    actual block, for every lowering that switches blocks.
  - The backward computed with `1/sqrt(head_dim)` whatever scale the
    forward was given. It now reads the forward's scale operand (one
    `nsl_tensor_item` per SDPA backward; the `attention_source_ad`
    snapshot gains two).

- **`@freeze` froze nothing.** The decorator was validated and handed to
  WRGA's analysis, and nothing in the train block read it. A frozen weight
  stayed in the optimizer's parameter list and trained exactly as if
  unfrozen, in both AD modes, so a LoRA fine-tune that froze its base
  trained the base anyway.
  - **The fix.** One predicate, `Compiler::is_frozen_param_path`, decides
    which parameters are frozen, and every "is this trainable?" question
    asks it:
    - a frozen parameter is left out of `param_list`, so the optimizer never
      steps it, the tape does not track it, and it is not in checkpoint
      names or ZeRO's partition;
    - its adjoint is not "needed", so source AD's dead-gradient pass drops
      its weight gradient;
    - source AD's gradient alignment skips it, and its summary line counts
      it as `frozen`;
    - WRGA's trainable allowlist is built from the same predicate.
  - **Semantics.**
    - `include=[...]` freezes the matches; `exclude=[...]` freezes every
      parameter no pattern matches; a bare `@freeze` freezes every
      parameter. Several decorators freeze the union.
    - A freeze reaches only what it decorates. The checker records the
      target, and patterns are matched against what that target can see:
      - on `let m = ...`, the parameters of the model that statement bound,
        when a train block trains it, with or without the `m.` (`blocks.*.w`
        names `m.blocks.0.w`). The target is the `let` statement's id, not
        the name, so another `let m` (rebinding the name) is another model;
      - on `model Blk:`, the path below every `Blk` instance the trained
        model holds, array elements included.

      A freeze on one model never reaches another model's same-named
      weights (CPKD's teacher and student, say). Each train block records
      the model it trains (variable, type, binding statement), and clears
      the record when the block ends.
    - Patterns use `*` and `?` anywhere.
    - An adapter's tensors are never frozen, so `@freeze` beside `@adapter`
      trains only the adapter.
  - **A typo is refused.** A pattern that matches no parameter its freeze
    reaches used to freeze nothing silently; it is now a compile error that
    lists those parameters. A freeze on another model is not checked against
    this one.
  - **Freezing everything warns.** A freeze that leaves nothing to train is
    an explicit request (`nsl check --wrga-analyze` and `--wrga-report`
    analyse fully frozen models on purpose). The train block runs, updates
    nothing, and says so.
  - **The gate.** `freeze_decorator_gate` trains with SGD in both AD modes
    (9 tests). Cases:
    - `include`, `exclude`, and a frozen weight downstream of a trained
      one (its gradient still flows through);
    - a bare `@freeze` with a LoRA adapter;
    - a freeze on other bindings, one of the trained model's own type, and
      on an earlier `let` of the trained model's own name;
    - `@freeze` on a model definition, over a `[Blk; 2]` array.

    Each frozen weight comes out of training bit-identical. Every trained
    tensor is within 7.1e-8 of an f64 reference computed with the frozen
    ones held fixed. The typo refusal is tested, and so is a fully frozen
    model, which runs, warns and leaves every weight unchanged. Mutants:
    - disabling the predicate fails the freezing tests;
    - ignoring the scope fails the scoping tests;
    - matching a binding by name alone fails the rebinding test.
  - **Snapshot.** The new `wrga_lora_frozen_source_ad` is `wrga_lora` with a
    bare `@freeze`. Against `wrga_lora_source_ad`, its backward drops the
    base weight's `x^T @ dy` (one matmul, one transpose, two reduces and
    their frees), and its parameter list drops `w`.
  - **Found, not fixed here.** A train block inside a user function
    (`fn warm(): ... train(...)`) using `SGD` fails to link
    (`undefined function 'nsl_optim_sgd__sgd_step'`). So the
    same-name-in-another-function case is tested through a rebinding in one
    scope, which exercises the same check.

- **LoRA adapters crashed under tape AD and on `[Blk; N]` layers, and never
  trained in either AD mode.** `@adapter(type=lora, target=["Toy.w"])`
  rewrites `x @ self.w` into `x @ w + ((x @ A) @ B) * (alpha / rank)`, with
  A and B in a side-table hanging off the model instance.
  - **Tape AD aborted on the first forward.** The side-table was built only
    at source-AD train-block entry. Under tape AD (the default) the forward
    read a null A, and `x @ A` aborted with `invalid tensor handle 0x0`.
  - **Adapters on the layers of a `[Blk; N]` array aborted under source AD
    too.** Only the top-level instance got a table, and the adapter load
    walk could not step through an inline array field. Each
    `m.blocks.0.lora_A_…` resolved to a null placeholder.
  - **A and B never trained.** They were in neither AD mode's optimizer
    parameter list, so source AD computed their gradients and then dropped
    them. A run that worked trained `w` alone, and B stayed at zero, so the
    adapter contributed nothing.
  - **The fix.**
    - Each model constructor now builds its instance's side-table
      (`wrga_adapter_init`). That covers a top-level model, a sub-model
      field and every array element, in either AD mode and outside train
      blocks. The table is laid out from `bus.adapter_sites()` in the order
      `adapter_field_index` counts, and every temporary of the init is freed.
    - An adapter tensor is an ordinary parameter path. `plan_nested_field`
      reaches it through a new `FieldStep::AdapterSlot`, so the param list
      (and with it the tape, the optimizer, checkpoint names and ZeRO's
      partition) and source AD's primal map include it.
    - The hand-rolled `AdapterLoads` walk is gone.
    - `.to(device)` moves the side-table with the instance's weights.
    - The train-block WRGA run no longer replaces a pre-scan site list,
      since the constructors were built against it.
    - The `adapter_prescan_plan` bus channel lost its only reader and is
      retired.
  - **The gate.** `lora_adapter_training_gate` trains a flat model and a
    `[Blk; 2]` model with SGD in both AD modes. Each fixture prints its
    random initial `w` and `A`, and the test holds the final `w`, `A` and `B`
    to an f64 reference trajectory started from them. Both modes are within
    6e-8 everywhere. Two planted mutants each fail it: source AD dropping
    adapter gradients again, and adapters left out of the param list.
  - **On the device.** The WRGA adapter suites, run on sm_120 with
    `--features cuda --include-ignored`, are 26/26: both gate tests, the
    fused LoRA/GatedLoRA/IA³ fixtures, and `wrga_gatedlora_backward_trigger`.
    `cranelift_and_source_ad_see_same_rewritten_ast` passes too. It had been
    parked as `broken` for a segfault on a top-level read of an adapter
    field after a train block; it is now a `requires CUDA GPU` cert gate.
  - **Snapshot.** In `wrga_lora_source_ad` the adapter init moves from the
    train block into the `Toy` constructor. The train block gains the two
    adapters' param-list entries and gradient alignment.
  - **Found, not fixed here.**
    - `@freeze(include=[...])` does not freeze anything: the base weight
      trains identically with or without it, in both AD modes. A LoRA
      fine-tune that means to freeze its base does not.
    - Reading a synthesized adapter field in NSL source needs a typed `let`
      (`let a: Tensor = m.lora_A_Toy_w__lora`); a bare `print(m.lora_A_…)`
      prints the handle as an integer.

- **Source AD: the gradient of a `mean` was N times too large.**
  - **The bug.** The Mean adjoint rule (`ad_rules.rs`) emitted a bare
    broadcast of the output gradient. It was commented as "for source AD
    analysis", with the 1/N left to "the tape-based runtime backward". But
    source AD lowers these rules and never runs the tape, so every
    `mean(...)` in a source-AD train step had a gradient N× too large.
  - **Who it hit.** Stdlib `mse_loss` has its own op and was correct, as was
    `sum(...) / n`. An inline `mean(d * d)`, which is the loss of every train
    CLIF fixture, was not. Under SGD such a program trained uphill: a
    one-weight-matrix model moved 32× too far per step at N = 32. AdamW is
    invariant to a uniform gradient scale, so a mean-reduced loss trained
    almost the same, and every gate that trains with AdamW missed it.
  - **The fix.** The adjoint now scales the gradient by
    `numel(result) / numel(input)` at run time (the new `mean_grad_scale`
    passthrough) before the broadcast.
  - **The gate.** `source_ad_mean_backward_gate` trains an inline mean loss
    with SGD in both AD modes against an f64 reference. Source AD was 0.387
    off before the fix and is 4.5e-8 after. A mean inside a forward
    (`x @ w + mean(x @ v)`) is also checked against its reference under tape
    AD.
  - **Snapshots.** 23 of the 24 source-AD train CLIF snapshots gain the
    scaling: two `nsl_tensor_len` calls, a division, a `mul_scalar` and one
    free. The three CSLA layerwise entries also buffer the mean's operand and
    result for the window replay.
  - **A mean inside a forward under source AD** also needed the broadcast
    fix below; `a_mean_inside_a_forward_trains_like_its_gradient_under_source_ad`
    runs with it.

- **Source AD: a broadcast operand's gradient had the output's shape, not its
  own.**
  - **The bug.** The Add and Sub adjoints were `Identity` and `Negate`, and
    the Div adjoints reduced nothing. A broadcast operand therefore received
    the gradient at the output's shape. Two ways it showed:
    - a `[4]` bias in `x @ w + b` got a `[3, 4]` gradient, and SGD's update
      aborted on the length mismatch;
    - a one-element `sum(x @ v)` added to `x @ w` got the whole `[3, 4]`
      gradient element for element, so `v` trained as if it were `w`.
  - **A second bug it hid.** A full `sum`'s backward was a plain copy and
    never expanded its gradient to the operand's shape. It only worked
    because the Add above it had not reduced, so the copy was already full
    size. Reduced correctly, a one-element gradient reached the matmul
    backward, which rejects a 0-d operand.
  - **The fix.**
    - The Add, Sub and Div adjoints sum each operand's gradient back to that
      operand's shape with `reduce_to_shape`. When nothing was broadcast the
      runtime returns the gradient itself.
    - A full `sum` or `mean` expands its gradient to the operand's shape and
      materializes it, as the tape's `SumReduce`/`MeanReduce` backward does.
    - A float-literal or integer operand has no shape and keeps the
      pass-through.
    - `nsl_tensor_reduce_to_shape` now sums every broadcast dim. Its
      leading-dims shortcut turned a `[3, 4]` gradient into `[4]` for a
      `[1]` target. A gradient with fewer dims than its target (a 0-d seed
      meeting a `[1]` operand) now passes through instead of indexing below
      dim 0.
  - **Saved tensors.** The Add/Sub backward now reads its operands' shapes off
    the live tensors, and a full Sum's backward reads its operand's, so
    `wrga_prune` and `ad_rules::saved_for_backward` list Add, Sub and full
    Sum as saving their inputs. Forward values already live to the
    end of the step, and CCR recomputes every interior value, so no extra
    tensor is kept alive.
  - **The gate.** `source_ad_broadcast_backward_gate` trains three fixtures
    with SGD in both AD modes against an f64 reference:
    - a broadcast bias and subtrahend;
    - a `sum` intermediate;
    - a broadcast `[4]` denominator.
    Source AD is within 6.1e-8 of the reference on every parameter. Three
    planted mutants each fail it: Add/Sub back to `Identity`/`Negate`, the
    Div denominator unreduced, and the full sum's expand removed.
  - **It also broke the CLIF fixture that stands in for a production train
    block.** `mlp_adamw` (`x @ w1 + b1`, gradient accumulation 2) aborted
    under `--source-ad`: the accumulation add met an `[8]` buffer and a
    `[4, 8]` gradient. The snapshot tests only compile it, so nothing ran
    it. It now runs and prints the same losses as tape AD to every digit.
    Its `--transient-arena` plan had placed three slots that the run never
    allocated into; it now places one.
  - **Snapshots.** All 24 source-AD train CLIF snapshots change:
    - each full-mean loss swaps one `nsl_tensor_clone` for
      `nsl_tensor_shape`, `nsl_tensor_expand` and `nsl_tensor_contiguous`
      (plus two frees);
    - each Add and Sub adjoint gains an `nsl_tensor_reduce_to_shape` and its
      free (1 to 4 per fixture);
    - the CSLA layerwise entries also buffer the Sub's operands for the
      window replay.

- Mutation audit, slice 6 (roadmap item 5): **three gradient gates could not
  see a gradient's size.** Every mutant below was planted and run against the
  gate before and after; evidence in
  `.claude/campaign-evidence/mutation-audit-slice6/`.
  - **RMSNorm dx and dgamma** (`rmsnorm_dx_parity_gate`, all three lowerings:
    tape, source-AD decomposition, fused op).
    - **Why it was blind:** the fixture regressed `rmsnorm(x @ w)` onto
      `y = 0`, and RMSNorm fixes each row's norm, so the loss hardly depended
      on `w` (dL/dw about 1e-5). It trained with AdamW, which steps by
      `lr · sign(grad)`, and the three lowerings were compared only with each
      other at 2e-3.
    - **Before:** 8 of 9 mutants survived. They doubled dx or dgamma in each
      lowering, took dgamma's mean in place of its sum, or doubled
      `mse_loss`.
    - **Now:** the target is non-uniform and the optimizer is SGD. Every
      lowering is held to an f64 reference trajectory whose gradients are
      central differences of the forward. They land within 1e-6, against a
      1e-5 tolerance, and all 10 mutants fail.
    - The GPU leg's fixture rewrites now assert that they fired: its anchor
      was the old `y`, and a stale anchor would have left the run on the host.
  - **Cross-entropy and embedding backwards**
    (`nsl_cross_entropy_backward`, `nsl_embedding_backward`).
    - **Before:** their only CPU guard was the tape × loader AD differential:
      AdamW loss streams under `grad_clip = 1.0`, with no ignored labels. A CE
      gradient doubled in either dtype branch, a dropped upstream gradient, and
      dividing by the row count instead of the valid-row count all passed it.
    - **Now:** two unit gates compare the backwards with the gradients of the
      functions they differentiate. For CE that is central differences with
      two ignored rows and an upstream gradient of 0.7, in f32 and f64. For
      the embedding it is a scatter-add with repeated indices. Every mutant
      fails.
  - **Muon's Nesterov combine** (`muon_orthogonalize_matches_reference`).
    - **Before:** the step pin fed both steps the same gradient. Every
      candidate update was then a multiple of it and Newton-Schulz normalizes
      the scale away, so `update = m`, `= gradient` and `= gradient + m` all
      passed.
    - **Now:** the second step takes a nearly orthogonal gradient (cosine
      0.10), and the tolerance goes from 1e-4 to 1e-5 (measured noise 1.2e-6).
      All three mutants fail.

- Mutation audit, slice 2 (roadmap item 5): **Lion's decoupled weight decay
  was untested.** Neither Lion fixture sets `weight_decay`, so `lion_step`'s
  `if weight_decay > 0.0` branch never ran under any gate: dropping `lr` from
  the decay factor, or flipping its sign, left every Lion gate green.
  `examples/lion_optimizer_weight_decay_e2e.nsl` takes the branch on every
  step and pins an exact 8-step trajectory (final `w = 0.534154`, equal in f32
  and f64 to 5e-9, smallest sign argument 0.0086). Each wrong variant lands at
  least 0.13 away, and both mutants now fail. The five momentum mutants the
  existing fixture's comment claims to catch were each planted and confirmed
  killed, as was a sign-flip control proving the mutants reach the executed
  path (`nsl_optim_lion__lion_step`).

- **GPU `tanh` returned 0 for large inputs, and the tape-AD GELU gradient
  returned NaN past `x ≈ 10`.**
  - **The cause.** Both kernels compute `tanh(v)` as `(e − 1) / (e + 1)`
    with `div.approx.f32`, which returns 0 for a divisor whose magnitude is
    in `(2^126, 2^128)` and NaN for `∞ / ∞`.
    - `nsl_tanh_f32` clamped its input at 44, inside that range. It
      returned 0 for every `x` from about 43.67 up, `+∞` included, and for
      NaN.
    - `nsl_gelu_backward_f32` did not clamp. It returned garbage and then
      NaN once `k = 0.0356774·x³ + 0.797885·x` passed the same point.
  - **Now.** tanh clamps at 43.5, which gives ±1 in f32, and returns a
    NaN input as it is. The adjoint's derivative takes its limits past
    `|k| = 43.5`: 1 above, 0 below. Below that point both kernels are the
    old ones bit for bit.
  - **Other paths.** The CPU paths and the source-AD GELU backward were
    not affected.

- **The SwiGLU gate-backward peephole fires** (P5 item 20 slice B). It
  never had.
  - **Why it never fired.** `fuse_swiglu_gate_backward` looked for
    `silu_backward(Mul(y_bar, u), g)`. But `MulElementwise` always wraps its
    product in `reduce_to_shape` (for broadcasting), so the tape actually
    held `silu_backward(reduce_to_shape(Mul(y_bar, u), s), g)`. The
    peephole never matched, and `swiglu_fusion_gate` compared the unfused
    path with tape-AD.
  - **The rewrite.** The peephole now sees through the reduce when both
    intermediates have one reader and neither is a needed gradient. It
    drops the Mul and the reduce and emits one `swiglu_gate_backward`
    launch. The reduce is an identity whenever the fused kernel runs, since
    it requires `y_bar`, `u` and `g` to share a shape.
  - **The runtime fallback.** The non-uniform fallback in
    `nsl_tensor_swiglu_gate_backward` now reduces the product to `g`'s shape
    before `silu_backward`, as the decomposed chain did.
  - **New kill switch.** `NSL_FUSE_SWIGLU_GATE=0` (compile-time) disables
    the fusion. A new marker, `[fuse] swiglu gate-backward pairs: N`,
    reports how many pairs were fused.
  - **New gate.** `swiglu_peephole_fires_and_is_bit_exact_cpu` requires the
    marker on the fixture. It also requires the fused weights to equal the
    `NSL_FUSE_SWIGLU_GATE=0` weights digit for digit.
  - **GPU.** The fused kernel now runs in GPU SwiGLU training for the first
    time. The ignored `swiglu_fused_backward_gpu_deterministic_and_matches_reference`
    gate covers it.
- **FP8 simulation rounds onto the FP8 grid** (roadmap tolerance audit,
  third slice).
  - **What was wrong.** `fp8::quantize_fp8` (behind `nsl_fp8_cast`,
    `@fp8_compute` and the E5M2 backward) and `quantize_mxfp8` rounded
    `x / scale` onto a uniform grid of 0.125 (E4M3) or 0.5 (E5M2) across
    the whole range. That grid has about 7,000 (E4M3) or 230,000 (E5M2)
    levels, so values near the maximum kept far more precision than FP8
    can hold. Anything under a quarter step flushed to zero where FP8 has
    subnormals.
  - **Why the tests passed.** The test "reference" called the runtime's
    own `quantize_fp8`. It then compared the matmuls at 2% (E4M3) and 10%
    (E5M2).
  - **Now.** Both quantizers call `fp8::round_to_fp8`. It rounds to the
    nearest OCP E4M3/E5M2 value, ties to even, with subnormals, and
    saturates at ±448 / ±57344. NaN propagates.
  - **The reference is independent.** `tests/common/fp8_reference.rs`
    decodes the 256 codes itself and searches them.
    - The cast outputs must match it bit for bit.
    - The matmul tolerances drop to 1e-5, which only covers f32 against
      f64 accumulation. The old quantizer is 3–9% away from it; the E5M2
      10% bound passed all four shapes.
    - New tests cover every code and every midpoint between neighbours,
      hand-checked spec values, and a check that E5M2's error really is
      about 2^-3.
  - **KV-cache E4M3 bytes** (`kv_compress::quantize`).
    - The encoder truncated the mantissa: 447 became 416. It also flushed
      everything below 2^-6 to zero. Now it rounds with `round_to_fp8` and
      encodes subnormals.
    - The CPU decoder and the GPU `nsl_dequant_fp8_e4m3_f32` kernel both
      decoded subnormal codes as normals: code 1 read as 0.0088, not
      2^-9. The GPU kernel also decoded the NaN code as ±480. Both are
      fixed.
    - `tests/fp8_e4m3_dequant_interp.rs` runs the kernel on the CTA
      interpreter over all 256 codes and against the CPU decoder. It runs
      in CI, needs no GPU, and fails on the old kernel.
  - **Unit tests** that encoded the uniform grid now assert the exact FP8
    values. Examples: 1000 in E5M2 is 1024, and 5 at scale 8/57344 is 32/7.
- With `grad_clip` and FASE-Deferred accumulation on the tape path, the
  gradients were clipped twice. Section 7e2 clipped every micro-batch
  (`nsl_clip_grad_norm`), and the optimizer's two-phase clip then clipped
  the window's accumulated mean again. Only an active source-AD hook turned
  the first clip off. The two-phase clip is defined on the window mean's
  global norm. Clipping each micro-batch first shrank any micro-batch whose
  gradient was over the threshold before it was averaged, so the mean
  differed whenever micro-batches did. 7e2 now also skips when two-phase
  clip is active.

  Found by the tolerance mutation audit below: removing either clip alone
  left `adamw_deferred_with_grad_clip` green, because the other clip did the
  work. With the fix, removing the two-phase clip fails that test.
- Tolerance mutation audit (roadmap item 9). Each change below is backed
  by a named mutant that used to survive its gate and now fails it:
  - **FASE-Deferred AdamW gates** (`fase_numerical_validation`): the
    fixtures set `eps` near the gradient's size (1.0; 1e-2 for the clipped
    one), and the Rust references use the same values. With `eps = 1e-8`,
    AdamW's update does not depend on the gradient's magnitude. A sum where
    the window should average (`accum_scale` → 1, on both the hook and the
    accumulate paths) therefore passed.
  - **Dropout backward parity** (`dropout_backward_parity_gate`): trains
    with SGD, and the tolerance is 2e-3 → 1e-5. Measured source-vs-tape
    noise is about 1e-8 against about 0.2 of movement. A dropped 1/(1-p)
    rescale (a constant factor on w1's gradient, which AdamW cancels)
    passed before.
  - **SwiGLU fusion gate** (`swiglu_fusion_gate`): trains with SGD, the
    tolerance is 2e-3 → 1e-5 (noise 6e-8), and the anti-vacuity check
    measures movement from init. The old check, `|w| > 1e-4`, always passed
    because every init is non-zero.

    The audit also found that the SwiGLU gate-backward peephole never fires
    in a real program. The source-AD Mul adjoint is wrapped in
    `reduce_to_shape`, so the `Mul → silu_backward` pattern does not match,
    and `nsl_tensor_swiglu_gate_backward` is never called. The gate compares
    two unfused runs. Fixing that is a separate change.
  - **Differential tests** (`nsl-cli/tests/differential.rs`): all four
    passed without comparing anything. Three named scripts did not exist,
    `diff_basic_matmul.nsl` did not compile (`tensor` is not a builtin),
    and the harness skipped on a missing or failing script. Now:
    - a missing or failing script fails the test;
    - the three scripts are written and the fourth is fixed;
    - each runs from a scratch copy, since `nsl run` leaves objects beside
      the script;
    - both the fused and the `--disable-fusion` runs are held to an f64
      reference, so a wrong answer fails even when no fusion fires. A gelu
      cubic-coefficient mutant (0.044715 → 0.04) now fails
      `differential_fused_gelu`.
- The flash-attention backward on tensor cores (sm_80+) counted three of
  every four row tiles' gradients twice at head_dim <= 32 whenever its body
  was the single-warp one: every packed (segment-masked, PCA Stage C) step,
  and unmasked steps under `NSL_FA_BWD_MULTIWARP=0`. Those launches run
  `block_q` = 64 threads, two warps. The 4-warp partition (4f8336ca) had
  started every MMA m-loop at the warp's id but kept a stride of 1 for the
  single-warp body, and removed the warp-0 gate that used to discard the
  second warp's duplicate work. So warp 1 re-ran m-tiles 1..3 and their
  dQ, dK and dV atomics landed twice, giving gradients about 100% wrong.
  The single-warp body now strides its m-loops by the warps actually
  launched (`block_q / 32`), so each unit is accumulated once and the
  second warp does half the work instead of repeating it. The emitted PTX
  changes in exactly those ten stride lines. The 4-warp `_w4` kernel and
  the 32-thread launches (head_dim 64 and 128) are byte-identical. The
  Stage-C GPU gate could not see this: under AdamW each step moves a
  parameter by about lr whatever the gradient's size, so its 2e-2
  checkpoint tolerance passes on the sign of the gradient alone.
  `nsl-codegen/tests/sdpa_fused_backward_interp.rs` runs both phases of the
  production backward on the CTA interpreter, launched as
  `nsl_flash_attention_backward` launches them, against f64 gradients:
  - the packed kernel at sm_75 (scalar; exact to 2e-5);
  - the packed kernel at sm_90 (MMA);
  - the unmasked 4-warp kernel at sm_90.

  At sm_90 it pins dV to f32 noise of an oracle that rounds each MMA
  operand to f16, as the kernel does, and dQ and dK to within a few 1e-4
  of it. It catches eight named mutants, among them the old stride and
  five missing fences. The interpreter gained `mma.sync.aligned.m16n8k16`
  f16 with f32 accumulation (warp-synchronous, using the ISA's fragment
  layout; checked against the tensor-core forward, which it reproduces to
  one f16 rounding), statements broken across lines, several braced
  operand lists, `mov.b32 {lo, hi}`, `mad.lo` and `atom.add.f32`. It also
  gained two warp-serial schedules, which let one warp run a whole barrier
  interval ahead of the others.
- **`nsl build` refuses every calibration flag** instead of accepting it
  and doing nothing (roadmap item 8, second slice). The refused flags are
  `--calibration-data`, `--calibrate`, `--calibration-samples`,
  `--calibration-batch-size` and `--calibration-timeout`.
  - **Why:** the calibration harness lives in
    `nsl_codegen::compile_and_calibrate`, and no build path calls it.
    `--calibration-data` was validated, warned "validated but NOT consumed"
    and was then dropped. The other four configured a run that never
    happened, and did so silently whenever `--calibration-data` was absent.
  - **Now:** each flag given is named in one refusal, and nothing is built.
    The four knobs no longer have defaults to hide behind.
  - **WGGO grad mode:** its "requires calibration data" refusal no longer
    tells users to write a `quant awq { calibration_data = ... }` block,
    which does not exist. It says grad scoring is unavailable from the CLI
    and points to `--wggo-importance=magnitude`.
  - **Gates updated:**
    - the activation contract lists the five flags as refused;
    - the composition gate allowlists the single-flag refusal;
    - the `--calibrate best-effort` feature rule is gone;
    - the CLI reference is regenerated.
  - **Tests updated:** `calibration_flag_validation` (4),
    `calibration_pipeline_integration`, and `calibration_no_cargo` pin the
    refusal. They previously pinned accept-and-drop.

- **`.to(dtype)` converts** (dtype-semantics design, step 1).
  - **What was wrong.** On a standard-dtype tensor, `.to(f32)` and
    `.to(f64)` compiled to `nsl_tensor_from_custom_dtype`, which returns
    its input unchanged. The cast the GPU refusals tell users to write
    ("cast with `.to(f32)`") did nothing. `.to(f32)` of a packed BYOD
    tensor produced f64. `.to(fp16)` / `.to(bf16)` did not check.
  - **Now `.to(f32 | f64 | fp16 | bf16)` calls the new
    `nsl_tensor_to_dtype`:**
    - a converted copy on the same device;
    - host conversions round once, to nearest even, from the exact source
      value (f64 → f16/bf16 goes through a round-to-odd f32 step, because
      `half`'s `from_f64` double-rounds);
    - GPU conversions use the PTX cast kernels, staging fp16 ↔ bf16
      through f32;
    - f64 on a GPU tensor is refused;
    - strided views convert in index order;
    - the same dtype returns the source unchanged, as before.
  - **Gradients flow through the cast.** Under a recording tape the cast is
    a `TapeOp::Cast`, whose backward converts the gradient back to the
    source dtype.
  - **Checker:** `fp16` and `bf16` are now dtype identifiers next to `f32`
    and `f64`.
  - **Tests:** every conversion pair is checked against an exhaustive
    nearest-value search over each 16-bit format, over IEEE corners
    (ties, subnormals, overflow). Separate tests cover the double-rounding
    counterexamples for f16 and bf16, gradient flow through the cast, and
    a strided source.

- The CPU fused kernels no longer misread memory or return a null tensor
  (dtype-semantics design, step 0).
  - **`nsl_fused_elementwise_2`** returned the null handle 0 for operands
    of different lengths (any broadcast). Neither codegen call site checks
    for it, so the next op aborted on a null tensor.
  - **All three kernels misread memory.** `nsl_fused_elementwise_{1,2}`
    and `nsl_fused_matmul_epilogue` read their operands as flat host arrays
    in the first operand's dtype. A GPU tensor, a strided view, an f64 `b`
    next to an f32 `a`, or a 3-D/f64 matmul operand came out as the wrong
    numbers, and a K mismatch read past the end of `b`.
  - **Now:** each fast path requires what it reads: contiguous host tensors
    of one dtype and one shape, or 2-D f32 with matching K and bias.
    Everything else runs the same chain through the ordinary ops, which
    broadcast, dispatch to the GPU and check dtypes, and the result is
    identical to the unfused computation.
  - **f64 fused loops compute in f64.** They used to narrow each element to
    f32 and widen it back.
  - **In-place arms guard their dtype.** The CPU FBIP in-place arms (exp,
    log, sqrt, abs, sign, clamp, relu, gelu, silu, sigmoid, tanh, neg) now
    check the dtype they write, so a non-float buffer can never be
    overwritten with 8-byte f64 elements. They are unreachable today
    (`can_mutate_inplace()` is `false`), so this closes the hazard before
    FBIP is re-enabled.

- Calibration and quantization requests that were accepted and never
  honoured are refused at `nsl check` (first slice of "turn ignored
  calibration requests into implemented behavior or refusal"). The checks
  live in `nsl-semantic/src/quant_requests.rs` and `fp8.rs`.
  - **A `quant` block's `calibration:` section.** Its `data` and `samples`
    were parsed and never read; the block quantized from the weights alone.
  - **`quant` block `default: awq4 | gptq4 | gptq8`.** The runtime quantizer
    implements only int8 and int4, so these programs checked, built, and
    aborted when the block ran. The refusal points to `int4` or `int8`.
  - **`@quantize(...)` has a closed argument set.** Only `dtype = "awq4"`,
    the one value codegen reads, is accepted. `group_size` was logged and
    unused, and any other dtype, argument name or positional argument was
    dropped.
  - **`@fp8_compute(calibrate = true)`.** The flag was never read: FP8
    scales come from each call's absmax. `@fp8_compute` on functions and
    model methods, which is where codegen reads it, is now validated too.
    Before, only layer declarations were.

- `Adam(weight_decay=..)` and `Adam(no_decay=..)` are refused at `nsl check`
  and on the build/run path, with AdamW named as the way to decay.
  Classical Adam's decay is coupled: an L2 term added to the gradient.
  NSL never implemented that, and what `Adam` did with the knob depended
  on `grad_accumulation`. At 1, `adam_step` applied the decoupled AdamW
  form. Above 1, the FASE path compiled it to zero. The same source
  trained two different models. Plain `Adam(...)` is unchanged and trains
  without decay on every path. Refusal chosen over implementing coupled
  decay because no program in the tree passes decay to Adam, and every
  update path (stdlib step, FASE, fused and batched GPU steps) would
  otherwise need it (roadmap item 6). Gated by
  `optim_config::adam_refuses_weight_decay_and_no_decay_and_points_to_adamw`
  and `optim_config_contract_gate::adam_weight_decay_refuses_and_points_to_adamw`.

- The fused SDPA forward (the scalar flash-attention v2 path, which Stage C's
  packed segment-masked kernels use) had a shared-memory race on every
  sequence longer than one KV tile. K and V share one shared-memory region,
  and the KV loop branched from the P·V sweep straight into the next tile's
  K load with no barrier. A warp that finished early overwrote the V tile
  while slower warps were still reading it. The attention output came out
  wrong (not the logsumexp), and which rows were wrong depended on warp
  scheduling. Each KV iteration now ends with a `bar.sync`, in the standard
  path, the per-document CTA path and the CSHA P·V pass. The tensor-core
  forward already had this fence. The Stage-C GPU gate could not see the
  race: its fixture is 64 tokens, one KV tile. Its 2e-2 checkpoint
  tolerance could not fail on numerics either, since AdamW at lr 2e-3 over
  8 steps bounds any two runs' drift near 1.6e-2.
  `nsl-codegen/tests/sdpa_fused_forward_interp.rs` now executes the
  production segment-masked PTX (base and Tier-B variants, both thread
  schedules, seq 128, two batch rows, two heads) on the CTA interpreter
  against f64 oracles. It pins the output to within one f16 rounding of an
  oracle that stages K and V and the output in f16, as the kernel does
  (Q stays f32 in registers), and the logsumexp to f32 noise. It catches
  five named mutants, including the removed fence. The interpreter gained
  warp-synchronous `shfl.sync.bfly`, `setp.nan`, predicate `and`/`or`,
  `.u16` loads, stores and compares, `cvta.shared`, `max.u32`,
  `cvt.u16.u32`/`cvt.u32.u16` and `%laneid`.
- `nsl build --shared-lib` refuses an `@export` whose name is a symbol the
  library's statically linked runtime calls by name, such as `memcpy`,
  `pow`, `log` or `exp` (#693). The export is defined in the same image as
  the runtime. On macOS and Windows the linker binds the runtime's own calls
  to it, so every `memcpy` ran the export wrapper with `(dst, src, n)` as
  `(model, desc, ret)`. `dlpack_unsupported_dtype_refusal` exported
  `memcpy` on purpose, and on those platforms its first dispatch aborted: a
  misaligned dereference in `nsl_desc_to_tensor`, with an empty panic
  message because the panic printer's own copies re-entered the export.
  Linux passed only because ELF load order let libc win. The refusal applies
  on every platform, before linking, and names every offender. The set is
  read from the runtime archive the link would use and the program's own
  objects, not a hand list
  (`nsl_codegen::linker::refuse_runtime_symbol_shadowing`), and is gated by
  `nsl-cli/tests/shared_lib_refuses_runtime_symbol_shadowing.rs`. The dlpack
  suite no longer exports `memcpy`. `nsl_desc_to_tensor` also refuses a
  pointer that is not 8-byte aligned, returning 0 with an error, instead of
  dereferencing it.

- The GPU forward GELU, `nsl_gelu_f32`, computes `x·σ(1.702x)`. It
  multiplied by `0f3FD9999A`, which is 1.7, while its source-AD backward
  (`nsl_gelu_backward_srcad_f32`) differentiates `x·σ(1.702x)` and every
  description of the kernel says 1.702. So on the GPU the gradients were
  for a slightly different function than the forward, whose outputs sat
  low by up to about 2.6e-4 (near |x| = 1). GPU GELU outputs rise by that
  much now. The GPU finite-difference test missed it because its tolerance
  is wider than the gap. A CPU-lane test in `cuda/mod.rs`
  (`gelu_slope_drift`) now reads both kernels' slopes, and a GPU test checks
  the forward against `x·σ(1.702x)` to 1e-5. Found while moving the unary
  kernels onto KIR (roadmap A2 step 11).

- `KirOp::AtomicAdd` printed `atom.<space>.add.<ty> %v, [p], %v`, which
  writes memory's old value into the added value's register without the
  register allocator knowing, so a later read of that value, or a value
  sharing its register, saw the old memory. It returns nothing, so it now
  prints `red.<space>.add.<ty> [p], %v`.
- `tests/cfie_speculative_generate_gpu_e2e.rs` compiles again with the
  `cuda` feature: it still set `RejectionConfig::sm_version`, which the
  rejection kernel's move onto KIR removed.

- A KV-quant layout whose int8 half has an odd element count
  (`max_tokens * n_kv_heads * head_dim`) is refused instead of emitted. The
  next f16 half would start on an odd byte, and its 2-byte loads would
  fault on the GPU as misaligned.

- Five CFIE kernel families load on sm_86, sm_87, sm_89 and sm_120 GPUs
  (the RTX 30 and 40 series, Jetson Orin, the RTX 50 series): the
  kv-quant decode attention, the fused sampler, the persistent decode
  block, the speculative draft/verify samplers and the speculative verify
  and rejection kernels. Each wrote `.target sm_{N}` for the serving GPU
  under its own copy of a three-row ISA table — 7.0 below sm_90, 8.4
  below sm_100, 8.6 above — and `ptxas` refuses `.version 7.0` with
  sm_86, sm_87 or sm_89 and `.version 8.6` with sm_120; the driver's JIT
  makes the same check at load. The five copies are replaced by
  `gpu_specs::ptx_isa_for_sm`, which gives each architecture in the GPU
  table an ISA that names it (7.1, 7.4, 7.8 and 8.7 for those four;
  sm_80, sm_90 and sm_100 unchanged), and `GpuSpec::ptx_version` now
  agrees with the target `ptx_target` names. `tests/cfie_ptx_headers_ptxas.rs`
  (CI's cuda lane) builds every kernel of the five at every architecture
  in the table and assembles it. The direct-indexing decode-attention
  kernel had the same header and is fixed by its move onto KIR.

- The CFIE decode-attention module loads on sm_86, sm_87, sm_89 and sm_120
  GPUs (the RTX 30 and 40 series, Jetson Orin, the RTX 50 series). Its
  header named `.target sm_{N}` for the serving GPU with a PTX ISA version
  too old to name it — `ptxas` refuses `.version 7.0` with sm_86, sm_87 or
  sm_89 and `.version 8.6` with sm_120, and the driver's JIT applies the
  same rule. The module now targets `sm_70` and the driver compiles it forward
  for whatever part loads it; nothing in the kernel needs more.
  `DecodeAttentionConfig::sm_version` is gone. The other five CFIE
  emitters (`kv_quant`, `sample`, `spec_sampler`, `speculative`,
  `persistent`) shared the header convention; the entry above fixes them.
- The CUDA context's own tests now run in CI. The CUDA lane's two filtered
  test invocations selected the caching allocator and the ptxas gate, so
  everything under `cuda::context` — the device-registry invariant and the
  six GPU-free stream/workspace gates — was compiled and never executed.

- The strided-copy offset-table budget is per device. One process-wide
  counter capped every device's resident plans together, so on a second
  device whichever warmed up later fell back to the generic copy kernel with
  its own memory unspent. The budget now lives in the per-device plan cache,
  where reserve and refund happen under the same lock as the publish they
  belong to.

- `--features cuda,test-hooks` compiles again: roadmap A4 step 3a moved
  `lt_matmul`'s plan map onto the device context and left `reset_for_test`
  referencing the deleted `PLANS` static. Nothing in CI built that feature
  combination, so every `reset_for_test` in the CUDA modules was
  uncompiled — the CUDA lane now checks it.

- Daily invariant audit: `check_binary_op`'s `BitOr`/`BitAnd` arm
  (`nsl-semantic/src/checker/ops.rs`) returned the left operand's type
  verbatim, skipping the device and `shapes::check_elementwise` checks
  every sibling arithmetic arm runs. `|`/`&` are real, parsed and
  codegen'd tensor ops (used for boolean masks), so `mask_a & mask_b`
  with mismatched shapes or devices type-checked silently with no
  diagnostic. New `check_bitwise` mirrors `check_arithmetic`'s tensor
  branch; scalar `|`/`&` (ints) are unaffected.
- Daily invariant audit: the opt-in PTX register-cap report
  (`nsl-codegen/src/ptx_metadata.rs`, `--ptx-metadata`) never counted the
  `%v` packed-fragment register class that `backend_ptx.rs` emits for
  `mma.sync`/`ldmatrix` operands, so a tensor-core fusion kernel could
  exceed the sm_80 255-register-per-thread cap and silently spill to
  local memory with the checker reporting no warning at all.
  `RegisterCounts` now tracks `v_regs` and includes it in `total()`.
- The KIR PTX printer spelled a float multiply `mul.lo.f32` and a float
  division `div.f32`, neither of which is PTX (`.lo` is the integer
  half-product; a float division needs a rounding mode); they are
  `mul.f32` and `div.rn.f32`. Until roadmap A2 step 3 no user kernel
  reached the printer with either, so nothing shipped with them.
- A KIR kernel with launch bounds emitted PTX that `ptxas` refuses.
  `.maxntid`, `.minnctapersm` and `.maxnreg` belong to the entry's
  declaration, between the parameter list and the opening brace; the
  printer put them inside the body, where `ptxas` stops at "Parsing error
  near `.maxntid`". Every kernel that called `set_launch_bounds` or
  `set_max_registers` since roadmap A2 step 5 was therefore unassemblable.
  Nothing caught it because no such kernel had yet reached a `ptxas` gate,
  and the printer test asserted the invalid placement — it pinned the bug
  rather than the rule. The replacement asserts the grammar (every
  directive lies before the entry's opening brace) instead of the text, so
  it holds under any register numbering and any subset of the three.
  Kernels that set none keep `) {` on one line, so no existing snapshot
  moves.

- Aliasing-input probes (`tensor::alias_tests`, roadmap C2): every CPU
  entry point that takes two or more tensor handles is called with the same
  handle for all of them — `cat([x, x])`, `x == x`, `where(x, x, x)`,
  `x += x`, `layernorm(x, x, x)`, the activation backwards with `grad` and
  `x` aliased, and so on — natively and under Miri. Twelve of sixteen
  reported undefined behaviour: each op derived a `&mut NslTensor` per
  input, so the second derivation invalidated the first before it was
  read. `compare`, `where`, `cat`, `stack`, `copy_data`, `add_inplace`,
  `scalar_mul_add_inplace`, `wgrad_accum`, `reduce_to_shape`, `layernorm`,
  `rmsnorm`, `mse_backward` and the silu/gelu/sigmoid/tanh backwards now
  take shared references to their inputs (the in-place ops write through
  the data pointer, never the header).
- Miri sweep of every nsl-runtime module (`scripts/miri-cpu-tensor.sh
  --sweep`, roadmap C2) and its production findings: `nsl_tensor_matmul`
  derived two `&mut` for aliasing inputs (`matmul(x, x)`); `nsl_tensor_reshape`
  read its input through a reference held across `new_view_i64`; the sparse
  value buffer was a byte allocation read as `&[f64]` (now an f64
  allocation at all ten construction sites, freed with the same layout); the KV-transfer header was written
  to the socket as the struct's raw bytes, four uninitialized padding bytes
  included (now serialized field by field, same 48-byte layout);
  `nsl_tensor_to_dlpack_owned` held a `&mut` to the tensor across
  `storage_is_nsl_owned`, which re-derived the same handle (the export
  path now takes shared references throughout). Test-side fixes in
  `dlpack`, `cfie::bridge`, `tensor_parallel` and `zero`.
- Blockwise-int8 tensors (`nsl_tensor_quant_int8_blockwise`) carry their own
  wire tag, `DTYPE_INT8_BLOCKWISE = 10`, and `data_byte_size` sizes their
  buffer by the packed formula. They were tagged `DTYPE_INT8` and freed (and
  cloned) as `len` bytes while their buffer is `len` padded to 4 plus one f32
  scale per block — a mismatched-layout deallocation Miri caught (roadmap C2).
  Additive ABI change: the tag has no C-API / DLPack representation and is
  refused like any other unsupported dtype.
- Elementwise binary ops (`cpu.rs`) derive their two inputs as shared
  references: `nsl_tensor_mul(y, y)` had derived two `&mut` to one tensor
  (undefined behaviour under Stacked Borrows, found by Miri; roadmap C2).
- Miri on the CPU tensor tests (roadmap C2): `scripts/miri-cpu-tensor.sh`
  runs nsl-runtime's `tensor::tests` under Miri (nightly toolchain, by hand).
  The first run found ten tests holding a `from_ptr` reference across an op
  that re-derives the same handle — undefined behaviour under Stacked
  Borrows that ran fine natively; they now re-derive after the call. No
  production op tripped it; `docs/architecture/runtime.md` records the
  measured result and the aliasing-inputs gap that remains.
- CI now runs the `test-helpers`-gated nsl-codegen integration tests
  (`scripts/gated-tests.sh`, Linux lane): 28 crate-level-gated files and the
  three `required-features` targets had compiled to empty binaries or been
  skipped, so `cargo test --workspace` reported them green while running
  nothing. The CUDA lane's ptxas step now passes the feature too, so the
  gated `a1_gpu_sm_matches_compile_target` test and the whole
  `csha_ptx_ptxas_backward_validation` gate run for real. Eight targets had
  rotted in the dark and are repaired: the five fused-CE dtype-hint witnesses
  activate their config the way `compile_train_block` does (CFTP v10 scoped
  the active config to a train block), and the cycle-11/15/16 RoPE probes are
  restored to their pre-700bfaa8 structural assertions now that R7 is retired.

### Changed

<!-- ckptio -->
- `load_safetensors` and `save_safetensors` no longer hold a second and third
  copy of the data on the way to and from the file. Each f32 tensor is read
  straight into its own memory, and a tensor is written straight from its own.
  On a 200 MB checkpoint on one machine, saving fell from 0.31 s to 0.05 s,
  loading from 0.29 s to 0.11 s, and the program's peak memory from 586 MB to
  396 MB. The files written are byte for byte what they were.
  Saving also no longer takes over the references of the dict it saves. A loop
  that stored a new 4 MB tensor under one key and saved the dict each turn grew
  by 4 MB a turn (235 MB after 60 turns, now 13 MB), because what a save had
  read was never released when it was replaced.

<!-- str-allocations -->
- **Building strs is faster.** `str()` of an int makes one heap allocation
  where it made three, concatenation one where it made two, and `str()` of a
  float or bool, `upper`, `lower`, `strip`, `split`, `join` and `replace` one
  fewer. A str shorter than 8 bytes is now given 8, which also keeps it off the
  system allocator's slower aligned path.

<!-- Training-step kernels on the pool's threads (2026-12-30). -->
- **A small model's training step uses more of the machine.** Element-wise ops (fused chains included), optimizer steps, activations, softmax, LayerNorm and RMSNorm now share their work among threads as finely as matrix products and copies do in a run of kernels (from about 20 µs of work instead of 200). LayerNorm's backward and the bias gradient, which ran on one thread, are shared too, as are the zeroing and narrowing of the batched weight gradient. Results are bit-identical. On 4 cores, a training step of two small transformer LMs takes about 28% less time (26 and 28 ms instead of 37 and 40), with no more CPU time; with 2 threads, 10 to 22% less. MLPs and a CNN are within 10% of before.

<!-- finer-threading-of-small-kernels -->
- **Loops of small matrix products and copies now run on several threads (Linux), so decoding and small-model training are faster.**
  - Why: a product of some tens of microseconds was too small to be worth waking a thread for, so decoding a small model ran almost entirely on one core.
  - Once products or copies have followed one another closely for half a millisecond, they are shared from about 20 µs of work instead of 200 µs, and idle workers look for work for 200 µs before they sleep instead of 50 µs. Short bursts are cut as before. Results have the same bits.
  - The time a product with few rows or a transposed operand takes on one thread was estimated several times too low, so matrix-vector and other such products stayed on one thread. In a loop they are now up to 5 times as fast.
  - If a shared kernel takes far longer than it should, because other programs need the cores, the program goes back to the usual shares, and the usual 50 µs, for 100 ms.
  - 4 threads on 4-core x86-64, against the previous runtime: KV-cached decoding takes 1.01 instead of 1.59 ms per token (4 layers, batch 1), 2.3 instead of 5.7 ms per step at batch 16, and 1.34 instead of 1.70 ms per token with the standard library's decoder blocks. Training steps of small transformers, MLPs and a convnet take 5 to 32% less time.
  - The costs:
    - CPU time. Workers looking for work occupy cores: decoding now takes 2 to 3 times the CPU time at batch 1, and training up to 1.3 times. `NSL_CPU_THREADS=1` turns threads off.
    - A copy of 150 to 500 KB that one thread reads next, such as a slice followed by an elementwise op, can take up to 2.4 times as long for the two together.
    - Several programs sharing the cores: with four at once on four cores, a tight loop of small products was up to 1.4 times as slow, while decoding and training stayed within 5%.

<!-- few-row-products-read-b-in-place -->
- **Decoding and small batches are faster on x86: matrix products with few rows no longer copy the weights first.** With 64 rows of `A` or fewer (one token, or a small batch), packing `B` into panels cost about as much as multiplying, so most such products now read `B` where it lies, with AVX-512 or AVX2. The scores of one token in attention (`q @ k^T`) are computed several values at a time instead of one. On a 4-core AVX-512 machine, KV-cached decoding of a 4-layer model at batch 16 takes about a third less time per step, and a smaller single-sequence model 10 to 20% less per token. One case is slower: on one thread, 9 to 48 rows against some matrices of about 50,000 columns (an output layer) take up to 25% longer; on four threads they are level. Results have the same bits as before.

<!-- Large CPU buffers kept for reuse (2026-12-29). -->
- **Programs that make and drop tensors of 32 MiB and more no longer have the kernel fault each one in again (Linux).** glibc unmaps such a buffer as soon as it is freed, and faulting in a new one costs more than filling it. The runtime now keeps freed buffers for the next allocation, resizing one whose size differs. What is kept and the tensor buffers in use never exceed together what tensor buffers once took at the same time, so keeping them does not raise that peak. Buffers under 1 MiB are counted a MiB at a time by each thread. Not counted are buffers under 64 bytes (a tensor's shape and strides) and memory that is not such a buffer, such as a tensor's header, which can come on top of what is kept. Zero-filled tensors such as `zeros`, `eye` and `one_hot` are allocated as before, so their unwritten pages still take no memory. While a buffer waits for its next use, the whole pages in its first MiB cannot be read or written, so a pass over a tensor after it was freed still crashes instead of reading another tensor's data (a read of only its first few KiB gives NaN). Windows builds keep nothing, since a kept buffer is not closed there, and so does a program under a limit on the address space (`ulimit -v`); `NSL_CPU_CACHE_MB` (default 1024) bounds what is kept, and 0 turns it off.

<!-- CPU matmul with few columns (2026-12-29). -->
- **A matrix times a column vector, or times a matrix of 2 or 4 columns, is several times faster on the CPU.** The packing kernel fills tiles up to 16 columns wide, so for one column it mostly computed columns that do not exist: `A @ x` with `x` of shape `[n, 1]` was several times slower than the same product written as a row. Such a product, when `A` has 32 or more columns, now works on the rows of `A` side by side, with AVX-512 or AVX2, and a transposed `A` times a column is computed as the row product it is. A loop of `tanh(A @ x + u)` runs about 4 times faster at both 256 and 4096. Results have the same bits as before.
<!-- Faster CPU norms, pooling, sums, softmax and embedding rows (2026-12-29). -->
- **Several CPU kernels are faster, with the same results.** This covers `rmsnorm`, `layernorm`, `softmax` over a dim other than the last, `sum` and `mean`, 2x2 `maxpool2d` and its gradient, and `embedding_lookup`.
  - `rmsnorm` runs several rows side by side on several threads; it was one scalar loop.
  - Outputs and gradients have the same bits as before, with one exception. On a CPU without AVX-512, `layernorm` of rows that hold NaNs can give a NaN of another sign or payload: its AVX2 and AVX-512 code kept different ones, and every CPU now gets the AVX-512 choice.
  - Peak memory is unchanged, and so is the output at any thread count.

    | one thread (4-core x86-64 with AVX-512 under load; minima of interleaved runs) | before | after | PyTorch |
    |---|---:|---:|---:|
    | `rmsnorm` `[1024, 1024]`, 300 calls | 0.79 s | 0.35 s | 0.44 s |
    | `layernorm` `[1024, 1024]`, 300 calls | 0.44 s | 0.37 s | 0.15 s |
    | `softmax` over dim 1 of `[64, 256, 128]`, 300 calls | 2.04 s | 1.07 s | 0.87 s |
    | `sum` over dim 0 / 1 / 2 | 0.30 / 0.28 / 0.24 s | 0.14 / 0.16 / 0.13 s | 0.22 / 0.20 / 0.12 s |
    | `sum` of a whole tensor | 1.31 s | 0.70 s | 0.62 s |
    | `maxpool2d(x, 2, 2, 2, 0)`, `[64, 16, 28, 28]` | 2.25 ms | 0.31 ms | 0.66 ms (channels last) |
    | the same, forward and backward | 3.94 ms | 2.02 ms | 3.51 ms |
    | `embedding_lookup`, 16384 rows of width 4 | 116 us | 77 us | 63 us |

  - On four threads, `rmsnorm` takes 0.10 s where it took 0.69 s, and the three `sum`s 0.04-0.06 s where they took 0.13-0.17 s.

<!-- Attention intermediates released after their last use (2026-12-29). -->
- **The built-in attention (`scaled_dot_product_attention` and its `_masked` and `_packed` forms) uses much less memory.** It releases each step of its computation after its last use, also while a gradient tape records. It used to keep the score matrices until the tape stopped, four `batch x heads x S x S` tensors per layer in training where the backward reads one, and without a tape until the whole attention was done. Peak memory of a forward and backward through two layers fell from about 1.2 GB to 405 MB, the figure of the same attention written out. Outputs and gradients have the same bits.

<!-- A dict's tensor is lent to the operator that reads it (2027-01-01). -->
- **Inference that keeps its weights in a dict is faster on the CPU.** `x @ w["w1"] + w["b1"]` copied each weight before using it. A tensor read from a dict and used at once by `+ - * / @`, or as the weight of `embedding_lookup`, is now used where it is. On 4 cores, generating 8000 tokens with an MLP takes 1.60 s instead of 3.45 s on one thread and 0.82 s instead of 4.28 s on four. A beam search takes 0.89 s instead of 1.72 s, and 0.38 s instead of 2.12 s. Outputs are byte for byte the same. The copy is still made where the stored tensor is a strided view, in grad and train blocks, and while a gradient tape records. It is also made where something evaluated before the operator runs could change the tensor: any operand after the read that is more than a name, a literal, a dict or list read of a name, or arithmetic of those. Not covered: a read bound to a name (`let x = w["x"]`), passed to a function, or used by any other operator or builtin still copies.

<!-- CPU conv2d, pooling and slice-gradient kernels (2026-12-28). -->
- **CPU `conv2d` and its gradients are over 10x faster, and slice gradients and pooling faster.**
  - `conv2d` is a matrix product per sample on the threaded matmul (`im2col`), and its backward the two transposed products. It was one scalar loop, on one thread. The rearranged input is built a bounded block of output pixels at a time, so the memory a convolution needs beyond its operands does not grow with the image.
  - Only the gradients that are wanted are computed, so a first layer no longer pays for its input gradient.
  - `maxpool2d` compares eight windows at a time, on several threads. A slice's gradient is copied in contiguous runs, where each element cost a division per dimension.

    | ms per call, forward / forward and weight gradient (4-core x86-64 under some load; NSL before used one thread) | before | after, 1 thread | after, 4 threads | PyTorch, 1 thread |
    |---|---:|---:|---:|---:|
    | 7x7 stride 2, 8x3x224x224 to 64 channels | 1602 / 5091 | 50 / 104 | 26 / 57 | 36 / 66 |
    | 3x3, 8x64x56x56 to 64 | 1906 / 5832 | 34 / 64 | 16 / 36 | 16 / 37 |
    | 1x1, 8x256x28x28 to 256 | 1382 / 4315 | 9.4 / 22 | 5.1 / 12 | 7.2 / 15 |
    | 3x3, 1x256x14x14 to 256 | 220 / 638 | 2.6 / 6.2 | 1.8 / 4.5 | 2.5 / 5.9 |
    | 3x3, 256x3x8x8 to 8 | 6.9 / 19 | 0.60 / 1.4 | 0.40 / 1.0 | 0.32 / 0.82 |

  - A CNN training run (two conv layers, batch 64, 20 steps) takes 0.21 s, where it took 8.1 s (0.34 s on one thread; PyTorch on one thread 0.34 s). Its losses are unchanged to 6 decimals.
  - 100 gradients of a slice of a `[64, 16, 30, 30]` tensor: 1.65 s to 0.25 s. 100 3x3 `maxpool2d` calls: 1.41 s to 0.31 s; 200 2x2 ones: 0.41 s to 0.24 s.
  - The five-shape benchmark's peak memory is 150 MB (146 MB before; PyTorch 706 MB). One 3x3 convolution of a `[1, 64, 512, 512]` input peaks at 330 MB (323 MB before).
  - **Rounding changes.** An f32 `conv2d` (and an fp16 or bf16 one, which computes in f32) adds its terms in f32, as PyTorch does; each output value used to be summed in f64 and rounded once. Outputs and gradients can differ in their last digits. f64 results can differ in their last bits too (another order of addition, fused multiply-adds). Results do not depend on the thread count.
  - **Padding takes part as zeros**, as in PyTorch's reference kernel: an infinite or NaN weight, or output gradient, now gives NaN where a window reaches into the padding. Those terms used to be skipped.
<!-- CPU topk, max/min/argmax, last-axis sum/mean and cumsum kernels (2026-12-28). -->
- **CPU `topk`, `max`, `min`, `argmax`, `argmin`, `reduce_max`, `sum`/`mean` over the last axis and `cumsum` are faster.** Results are the same bit for bit, gradients included: float sums add in the same order and round as before. The only changes in results are the `topk` and `argmax` fixes under Fixed.
  - `topk(50)` of 50257 f32 values: 1.8 ms to 22 µs on `randn` data, 110 µs to 11 µs on sorted data.
  - 1024 x 1024 f32, ms per call on one thread: `max` 0.85-0.95 to 0.2, `argmax` 0.8-0.96 to 0.2-0.3, `sum(1)` and `mean(1)` 0.65 to 0.27, `cumsum(1)` 3.6 to 1.0, `cumsum(0)` 25 to 0.8.
  - `max`, `min`, `argmax`, `cumsum` and a `topk` of several rows now use the CPU threads.
<!-- Toolchain bump for smallvec 2.0 (2026-12-28). -->
- **Building NSL from source now needs Rust 1.101.0** (was 1.95.0); `rustup` installs it from `rust-toolchain.toml`. `nsl-runtime` moves to `smallvec` 2.0, which needs 1.100 or later.

<!-- Optimizer defaults follow the spec (2026-12-25). -->
- **An optimizer argument a program leaves out now takes the value in the spec** (`spec/05`'s table). For `Adam` and `AdamW` these are also PyTorch's defaults; `SGD`'s are too except `lr`, which is 0.01 here and 0.001 in PyTorch. Results of programs that rely on a default change. Values a program writes are never changed.

  | optimizer | before | now |
  |---|---|---|
  | `AdamW` | `lr=0.01`, `weight_decay=0.0` | `lr=1e-3`, `weight_decay=0.01` |
  | `Adam` | `lr=0.01` | `lr=1e-3` |
  | `Lion` | `lr=0.01`, `beta2=0.999` | `lr=1e-4`, `beta2=0.99` |
  | `SOAP` | `lr=0.01`, `beta1=0.9`, `beta2=0.999` | `lr=1e-3`, `beta1=0.95`, `beta2=0.95` |
  | `SGD` | `lr=0.01`, `momentum=0.0` | unchanged (`spec/05`'s table said `momentum=0.9`; corrected) |
  | `Muon` | `lr=0.02`, `momentum=0.95`, `nesterov=true` | unchanged |

  - To keep the old behaviour, write the old value of each argument the program leaves out: `AdamW(lr=0.01, weight_decay=0.0)`, `Adam(lr=0.01)`, `Lion(lr=0.01, beta2=0.999)`, `SOAP(lr=0.01, beta1=0.9, beta2=0.999)`.
  - `AdamW`'s weight decay applies to every parameter, norms and biases included; `no_decay=["vector"]` exempts them.
  - `one_cycle` without `max_lr` peaks at 10x the optimizer's lr, so its peak moves with the default.
  - `checkpoint_load` (`Adam`, `AdamW`) refuses a checkpoint saved under an old default rather than continue it with the new one. A changed `weight_decay` has no override: write `weight_decay=0.0`, or start from the weights with `model_load`. A changed `lr` is refused unless `NSL_RESUME_ALLOW_TRAJECTORY_DRIFT=1`. The refusal names the difference and says which values to write. A `.optim` sidecar with no train-config record still resumes, with the warning that the check is SKIPPED: write the old values by hand.
  - `models/coder50m/pretrain_tiny.nsl` and `pretrain_cpu_test.nsl` now write `weight_decay=0.0`, so they train as before.
  - `nsl check --training-report=json` prints the program's optimizer hyperparameters. It printed the planner's placeholders.
<!-- CPU training step (2026-12-25): masked softmax and the hottest backward rules. -->
- **A CPU transformer training step is faster, with bit-identical results.** On a small batched transformer (two blocks, width 128, 8 × 64 tokens), a step goes from 32 ms to 24 ms at one thread and from 27 ms to 20 ms at four.
  - `exp`, `softmax` and `log_softmax` no longer take a floating-point assist where the result is zero, as it is for a causal mask's -1e9. The backward of f32 `log_softmax` is unchanged.
  - f32 `softmax` computes the `exp` of short rows in vector registers; a row of 64 was computed one element at a time.
  - The backward passes of `layernorm`, of `bias_add`'s bias and of batched matmul weights are built for AVX-512 and AVX2.
  - The backward passes of `transpose` and `bias_add` pass the incoming gradient on without copying it when nothing else needs it.

<!-- CPU performance (2026-12-25): native optimizer steps. -->
- **Training with the stdlib `Adam`, `AdamW` and `SGD` is faster on the CPU. Results have the same bits.**
  - Why: the stdlib writes each step as tensor expressions. An AdamW step allocates 15 tensors the size of the parameter and makes 18 passes over memory.
  - `adam_step`, `adamw_step` and `sgd_step` now update their tensors in place in one pass, vectorised (AVX2 or AVX-512, picked at run time) and threaded, with the tensor ops' own arithmetic. Every element has the bits it had before, NaNs included, for every `NSL_CPU_THREADS` value.
  - Only a step that is exactly the program a kernel implements gets one. An edited or copied step is compiled as written.
  - The tensor ops still run for GPU, f16, bf16 or strided operands, while a tape or an ONNX trace is recording, and under `--trace-ops`, `--debug-training` or `--training-reference`. `nn.Linear` weights take the kernels under tape AD (the default) and `--source-ad`.
  - Measured on a 4-core AVX-512 machine, AdamW, batch 256, whole-program time at 4 threads (median of 9 runs). The printed losses are identical.

    | | time before | time after | peak RSS before | peak RSS after |
    |---|---:|---:|---:|---:|
    | 100 steps, 784-512-512-10 MLP (0.67M parameters) | 1.23 s | 0.91 s | 32 MB | 29 MB |
    | 50 steps, 784-1536-1536-10 MLP (3.6M parameters) | 3.77 s | 2.91 s | 144 MB | 118 MB |

  - The step alone, on 4k to 4M elements: AdamW is 5 to 10 times as fast, SGD 5 to 15 times. A compiled MLP training program grows by 26 KB.
<!-- CPU memory (2026-12-25): tape backward computes what is asked for. -->
- **Tape-AD backward computes only the gradients you ask for, and frees intermediate gradients once they have been read. Gradients have the same bits.**
  - Why: backward computed a gradient for every value on the tape, including the first layer's input batch (a matmul as large as the forward's), masks and targets, and held each intermediate gradient until the end.
  - Applies to `grad` blocks and `train` under the default tape AD. `--source-ad` is unaffected.
  - Peak memory on the CPU: a 24-layer MLP (width 256, batch 1024) went from 141 to 77 MB, a 2-block transformer from 53 to 34 MB, one `Linear(2048, 256)` from 41 to 30 MB, and that last one also runs about a quarter faster. A small 784-512-512-10 MLP uses the same memory.
  - An error raised only while computing a gradient nobody asked for is no longer reached. An f64 program that looks up an embedding table and also uses it as a weight (a tied output layer) no longer stops with `operands have different dtypes` when the table's gradient is not requested.

<!-- CPU performance (2026-12-24): allocator settings and kernel threads. -->
- **Compiled programs on Linux keep freed tensor memory and reuse their kernel threads.**
  - Why: glibc returned each large buffer to the kernel as soon as it was freed, so every training step page-faulted its tensors in again, and every large kernel started and joined new threads.
  - At start, a program sets glibc's mmap threshold to 32 MiB, its trim threshold to 128 MiB, its top padding to 1 MiB and its arena count to 2. A `MALLOC_*` or `GLIBC_TUNABLES` setting of your own is left alone.
  - The cost: up to 128 MiB of freed memory stays resident (a softmax benchmark's peak went from 65 to 81 MB).
  - Kernel threads are started once, at the first kernel that is shared among threads. Shared libraries, forked children and systems other than Linux start threads per call, as before.
  - Measured on a 4-core machine: 100 MLP training steps 6.7 → 5.2 s; address space at 4 threads 408 → 40 MB.
  - Results have the same bits.
<!-- CPU performance (2026-12-24): matrix multiply, math functions, elementwise ops, copies and reductions. -->
- **Tensor code on the CPU is much faster. The last bits of some results change.**
  - Why: matmul was a loop without packing or fused multiply-add, `exp` and `tanh` went to libm one element at a time, and broadcasting, transposes and axis sums did per-element bookkeeping, some with a heap allocation per element.
  - Matmul uses packed, fused multiply-add kernels (the `matrixmultiply` crate, plus NSL's own loops for products of a few rows) and reads transposed or expanded operands where they lie.
  - f32 `exp`, `tanh`, sigmoid, SiLU, GELU, softmax and log-softmax are vectorised (AVX2 or AVX-512, picked at run time). Fused, unfused, forward and backward paths share one function each.
  - Broadcasting `+ - * /`, the scalar and in-place ops, `bias_add` and `layernorm` are vectorised and threaded. Transpose, slicing, `cat`, `stack` and per-axis `sum`, `mean` and `reduce_max` share one strided-copy engine or no longer allocate per element.
  - Under tape AD, the weight gradient of `[B, T, d] @ [d, o]` is summed batch by batch instead of first building `[B, d, o]`.
  - `rand`, `randn`, `multinomial` and CPU dropout draw on several threads, and give the same values as before. Sums of a whole tensor (`sum`, `mean`, `sum_sq`, the norm of `clip_grad_norm`) are vectorised and threaded. They add in fixed blocks, so an f64 result can differ from earlier releases in the last bits. An f32 result can differ too where large values of opposite sign cancel.
  - **What changes in results.** Matmul (f32 and f64) and the f32 functions above can differ from earlier releases in the last bits, so training curves will not match old runs exactly. Matmul results can also differ between CPUs with and without fused multiply-add. Every result is still the same for every `NSL_CPU_THREADS` value. f64 `exp` and `tanh` are unchanged.
  - Fixed along the way: a gradient through an empty batch is zeros in the parameter's shape (matmul crashed); `layernorm` reads a transposed weight or bias in index order, and refuses one shorter than the input's last dimension; the mean of an empty transposed tensor no longer reads freed memory; `softmax` with an out-of-range dim reports an error instead of panicking.
  - Measured on a 4-core AVX-512 machine: 100 MLP training steps 6.7 → 1.6 s, 30 steps of a small transformer 4.5 → 1.1 s, thirty 1024×1024 matmuls 0.99 → 0.34 s. Compiled programs grow by 160 to 620 KB.

<!-- Codebase audit (2026-12-22): test-suite time and repository size. -->
- **Dev and test builds optimise the runtime and Cranelift, so the test suite runs much faster.** Hundreds of tests start the debug `nsl` to compile a program and then run it, and all of that ran unoptimised. `attn_layout_gate` takes 63 s instead of 353 s, `pass_trace_gate` 11 s instead of 21 s. A clean build takes 84 s instead of 59 s (4 cores), and a rebuild after an edit in the runtime takes 0.3 s longer. Debug assertions and overflow checks stay on.
- **The 69 MB calibration fixture `calib_small.safetensors` is no longer in the repository.** The tests that read it generate it on first use, into Cargo's temporary test directory, in about 10 s. The bytes are identical, and a test checks that the generator still reproduces the small fixture that stays committed. The checkout shrinks from 148 MB to 79 MB; the git history keeps the old file.
<!-- Codebase audit (2026-12-22): CPU kernels use the machine, with the same bits. -->
- **CPU kernels are 1.5 to 5 times as fast: they use several threads, matmul uses AVX2, and fused chains no longer run an interpreter per element. Results are bit-identical, with one exception.**
  - Why: every CPU kernel ran on one thread and was compiled for the oldest x86-64 CPU. A fused chain such as `sqrt(relu(a))` looked up its op codes again for every element, which made fusing slower than not fusing.
  - Only loops whose items are independent are split: rows of a matmul (or whole matrices of a batch), elements of an elementwise op or activation, slices of a softmax. A matmul element still adds its products in the same order, one rounding each, and no fused multiply-add is used. So the result does not depend on the thread count or the CPU; tests compare the bits with the textbook loops. (Host matmul has since moved to fused kernels: it still does not depend on the thread count, but its last bits can differ between CPUs.)
  - A kernel starts a thread per 100 us of work (per 10 us in a loop of small matrix products and copies), up to the core count (16 at most). `NSL_CPU_THREADS` sets the limit; `1` turns threads off.
  - Whole programs, one thread and four, against before: 512x512 `a @ b` 138 -> 81 -> 51 ms; `relu(a @ b)` 136 -> 79 -> 44 ms; `softmax(gelu(a), -1)` 695 -> 669 -> 213 ms; `a * b + a` 154 -> 154 -> 99 ms; `sqrt(relu(a))`, `sign`, `clamp` 327 -> 107 -> 64 ms.
  - The exception: `gelu` in a fused f32 chain used a rounded constant and could differ from `gelu` on its own in the last bit. It gives the same result now.
  - Removed `nsl_fused_matmul_epilogue`, which no compiled program calls.
  - Each unary op is one formula now, instead of six copies of its loop; `tensor/activation.rs` goes from 2,592 to 1,418 lines. The branches that reused an input's buffer when its reference count was 1 are gone: they were turned off in July because that count does not prove that a tensor is unshared. The `_inplace` ops that the compiler selects are unchanged.
  - A batched matmul with a batch dimension of 0 returns an empty tensor. It crashed, or read past an operand when the other one had 1 there.

<!-- recipes-0.13 (2026-12-01): production recipes move to channel 0.13 with MXFP8 GEMMs and a bf16 first moment. -->
- **The production recipes move to channel 0.13, with MXFP8 GEMMs and a bf16 first moment: 1.33x at Coder-1B, 1.22x at Coder-500M, at about the same memory.**
  - `models/coder500m` and `models/coder1b` pin `0.13` (release/0.13 at e6f339bd). Their train headers declare `gemm_dtype="mxfp8"` next to `precision="bf16"`, and their AdamW declares `first_moment_dtype="bf16"`. `param_dtype="bf16-split"` leaves: no MXFP8 GEMM reads the bf16 image it keeps, so the pair saves nothing and is refused.
  - Both changes gated on pre-registered 500M convergence campaigns (5 seeds x 4,000 updates, held-out loss at 1k-4k):
    - MXFP8 against bf16 GEMMs passed at every mark (+0.011 nats at 4k).
    - The bf16 first moment under MXFP8 passed at every mark (-0.002 nats at 4k).
  - Channel 0.13's GPU certification lane (575 gates at 5e4790d2): 570 PASS, the 4 nccl gates NOTFOUND as always, and one FAIL that predates the channel. That FAIL is a weight-streaming prefetch race the release/0.12 binary shares, fixed by #906. No recipe streams weights.
  - Measured with `tools/perfcheck` at each recipe's geometry and run line, through the toolchain hand-over, 3 interleaved rounds against the 0.12 recipes (`nsl-audit/research/work/PERF-REL013`, every run's contamination check clean):

    | size | 0.12, bf16-split | 0.13, mxfp8 + bf16 m1 | paired | allocator peak | driver peak |
    |---|---:|---:|---:|---:|---:|
    | Coder-1B | 16,191-16,221 tok/s | 20,329-21,581 tok/s | 1.329x (1.256-1.330) | 20.99 -> 20.87 GiB | 21.86 -> 21.56 GiB |
    | Coder-500M (dropout 0.1) | 29,747-30,124 tok/s | 33,525-36,661 tok/s | 1.217x (1.127-1.222) | 10.71 -> 10.75 GiB | 11.78 -> 11.54 GiB |

    - Per-update medians give 1.328x and 1.218x.
    - Round 0's 0.13 runs had a few slow updates (within-run CV 0.19 / 0.12); rounds 1-2 ran at CV <= 0.003.
    - The 1B epoch becomes about 12.2 days resident instead of 16.
  - Resuming: `gemm=mxfp8` and `m1=bf16` are arithmetic fingerprint keys, so a checkpoint from the 0.12 recipe does not resume; the recipes start a new chain, as the precision and parameter-storage changes did.
  - The 1B header's smaller-card escape is now to drop `first_moment_dtype=`: the bf16 first moment refuses `--optim-state-offload` and MXFP8 does not.
  - `pretrain_prod_agreement_gate` gains `gemm_dtype` and `first_moment_dtype` columns with header tests; `param_dtype` is now `None` for both recipes. The tests fail when a header drops or changes either key, or spells it in a form the gate cannot read.
  - `tools/perfcheck` gains the arm `nsl_mxm1`, the 0.13 recipe posture declared in the program, with its MXFP8 banner checked.

<!-- recipes-0.12 (2026-11-29): production recipes move to channel 0.12 with bf16-split parameters. -->
- **Production recipes: channel `0.12` and bf16-split parameters.**
  - `models/coder500m` and `models/coder1b` are pinned to the new channel `0.12` (`release/0.12`, cut from `main` at d2c49db1: the GPU certification lane at 68b9efc8 passed every gate it runs, and #897/#898's gates and every dropout gate were re-run on top). Both `pretrain_prod.nsl` headers add `param_dtype = "bf16-split"` next to `precision = "bf16"`; `0.11` refuses that key. The pin covers each whole directory, so the other programs there also hand over to `0.12`; they declare no `param_dtype`, so only their speed changes. `coder7b` and `coder-rl` stay on `0.10-lts`.
  - Measured with `tools/perfcheck` at each recipe's geometry and run line (3 interleaved rounds): Coder-1B 16,655 tok/s against 13,486 on `0.11`, 1.234x paired, for 2.67 GiB less allocator peak (20.99 against 23.66 GiB). Coder-500M (dropout 0.1) 30,570 against 22,474, 1.360x paired, for 2.17 GiB less (10.71 against 12.88 GiB). The 1B epoch estimate falls from about 19 days to about 16.
  - The split's own share, against f32 parameters on `0.12`: -1.81 GiB at 1B and -0.84 GiB at 500M (the bf16 weight copies the GEMMs no longer cast into), at no cost in speed (per-update medians 0.984 s against 0.991 s at 1B, 0.536 s against 0.539 s at 500M).
  - `param_dtype` is an arithmetic key of the execution fingerprint, so a checkpoint from the previous recipes does not resume under these. It refuses `--optim-state-offload`, the 1B header's escape hatch for cards smaller than ~24 GB: a chain that may need offload must start without `param_dtype=`. The headers say so.
  - `pretrain_prod_agreement_gate` has a `param_dtype` column, and its new test requires each train header to declare exactly the tabled value. Dropping the key, or changing its value, fails the test.

<!-- det-tc (2026-11-25): --deterministic takes the tensor-core attention backward. -->
- **`--deterministic` takes the tensor-core attention backward wherever it applies.**
  - Before: every flash-attention backward under `--deterministic` went to the CPU reference, because the phase-2 kernels add dQ with cross-CTA atomics. That cost about 36x per step at Coder-50M. It also made `--deterministic` with `precision="bf16"` fail unless `NSL_FLASH_BWD_CPU=0` was set, because the reference reads no bf16.
  - The tensor-core kernels (unpacked, head_dim 64 or 128) give every dQ, dK and dV element one writer and use no atomics, so they are bit-reproducible run to run.
  - Only the phase-2 shapes still go to the host: packed batches, other head dims, and `NSL_TC_ATTENTION=0`. `NSL_FLASH_BWD_CPU=1` forces the host everywhere.
  - Grouped and expanded K/V give the same bits only on the host reference. The tensor-core kernel sums a group inside its dK/dV kernel, in a different order.
  - `NSL_FLASH_BWD_CPU=0` under `--deterministic` now warns only when a backward reaches the phase-2 kernels, which is where the guarantee is lost. A run the tensor-core kernels serve end to end stays silent.
  - `scripts/arena-parity.sh` allows the composed `--cuda-graphs --transient-arena` arm to capture one window after graphs alone, where it used to require capture no later. With the backward capturable again, the caching pool's warm-up ends one step later in the composed arm. The arena's own slots never move. On main the script cannot pass under `--deterministic`: the host backward taints the region, and the graphs arm captures nothing.
  - Verified:
    - every `--deterministic` attention gate (69) plus cert parts 00-06 (42 gates) pass on the branch;
    - after merging main, the 26 gates of the touched and newly routed files pass, including `norm_bwd_fusion_gate`, which now runs on the tensor-core backward.
- **Coder-500M runs the 1B recipe's flag line, at twice the speed.**
  - `models/coder500m/pretrain_prod.nsl` and its README now run `--source-ad --checkpoint-blocks --checkpoint-selective --fuse-rmsnorm-backward --fuse-wgrad-accum`; the line was `--source-ad --checkpoint-blocks`. Measured on the recipe's pinned 0.11 toolchain with the recipe itself (3 interleaved rounds, 40 updates timed after 20): 22,526 against 11,340 tok/s, 1.986x paired (1.975-1.989), for a 1.60 GiB higher allocator peak (12.88 against 11.28 GiB; driver 14.22 against 12.50).
  - The two fusions change the summation order of the weight and RMSNorm-gain gradients. Over the first 480 micro-steps the per-step losses of the two lines differ by at most 0.71% (mean 0.03%); two runs of the old line differ by up to 0.68%. Neither diverges over that span.
  - Dropout (0.1 at this size) is saved, not re-drawn, under selective recomputation. With the run-to-run nondeterminism pinned, 48 micro-steps of the new line are bit-identical to the same flags without checkpointing. New unit test `dropout_is_not_recomputed_under_the_selective_policy`: the existing force-save tests planned under full block recompute only.
  - A checkpoint written under the old line is refused under the new one: the fusions are arithmetic keys of the execution fingerprint.
  - "`--checkpoint-blocks` is required" was measured with f32 activation storage. With bf16 storage the run fits a 32 GB card without checkpointing: 19.99 GiB allocator peak, 1.077x the new line. The recipe keeps checkpointing for those 7.1 GiB.
  - `pretrain_prod_agreement_gate` and `fused_ew_prod_recipe_gate` build the new line.
- **Production recipes: bf16 activation storage on the `0.11` toolchain channel.**
  - `models/coder500m` and `models/coder1b`: `pretrain_prod.nsl` declares `precision = "bf16"`, and both directories are pinned to the new channel `0.11` (`release/0.11`, cut from `main` after its GPU certification lane). It is the first channel with bf16 activation storage; 0.10-lts cannot build these recipes. The pin covers the whole directory, so the other programs there (the 1B endurance benchmark, the certification and experiment arms) also hand over to 0.11; they declare no precision, so their arithmetic is unchanged, and their speed is 0.11's. `coder7b` and `coder-rl` stay on 0.10-lts.
  - Against the bf16 GEMM mode the 1B recipe used, on the same toolchain: 1.215x tok/s and a 2.94 GiB lower allocator peak at Coder-1B, 1.167x and 0.94 GiB lower at Coder-500M. The 1B recipe's wall estimate falls from about 40 days to about 19.
  - Convergence: at Coder-500M, over 5 seeds x 4,000 updates, held-out loss was no worse than TF32's or the bf16 GEMM mode's at any 1,000-update mark, under a criterion fixed before the first run (`models/benchmarks/BF16_STORAGE_CONVERGENCE_2026_11.md`).
  - The 1B recipe no longer asks for `NSL_MATMUL_BF16=1`. The precision is part of the program and of the execution fingerprint, so a resume under other arithmetic is refused, and a checkpoint from the previous recipes does not resume under these. Its train header no longer carries `checkpoint_load=`, which made a fresh start abort on the missing file; as its RESUME note says, it is added for a resume.
  - `pretrain_prod_agreement_gate`: the train header must declare the precision the table records, and a bf16 recipe's tape build must fail with the precision refusal.
- **Fused weight gradients under selective checkpointing.** `--fuse-wgrad-accum` now fuses every projection's weight gradient under `--checkpoint-selective`: the recompute splice placed a free inside Wq's chain (transpose, batched GEMM, reduce), which then ran unfused as a TF32 batched GEMM. Coder-1B 1.02-1.03x, Coder-500M 1.03-1.05x.
- The bf16 weight-cast cache serves sub-views of a registered parameter (the fused LM head's vocabulary chunks), which were recast on every chunk.
- The execution fingerprint no longer carries `dtype=`, which was the same ("bf16") on every build; checkpoints that have it still resume.
- **Flags that did not do what they said.**
  - `--pretrain-optimized` is the measured production flag set (`--source-ad --checkpoint-blocks --checkpoint-selective --fuse-rmsnorm-backward --fuse-wgrad-accum`) plus `--fuse-lm-head auto`. It included `--wggo greedy` and `--csha auto`: WGGO unbatched the fused AdamW step and cost 12-18% (0.82x at Coder-1B bf16) without saving memory. `--wggo greedy` stays available on its own and its help states the cost. A typed `--checkpoint-blocks` alone keeps full block recompute.
  - `--wggo-moment-precision` on a train block where WGGO decides no reduced-precision moment is a compile error naming `first_moment_dtype = "bf16"`. It used to build a byte-identical binary and report the decision as witnessed.
  - Help text and recipe headers state measured effects: `--fuse-wgrad-accum` is worth 1.41x at Coder-1B bf16 (they said +11.5%); `--cuda-graphs` is 0.89x since timed GEMM selection (they said +0.8%), because it turns that selection off; `--weight-stream` keeps a parameter resident whenever its residency policy says it fits, which on a 32 GB card at 1B is every parameter; the streaming sub-options, `--optim-state-offload` and `NSL_ASYNC_ALLOC` state their measured costs.
- **Training speed.** Measured with `tools/perfcheck` (production flags, 3 interleaved rounds, ratios paired within a round): Coder-1B trains 1.42x faster in its bf16 recipe posture (6,778 to 9,619 tok/s) and 1.43x faster at TF32 (5,067 to 7,245); Coder-500M 1.42x at TF32 (its recipe) and 1.34x in bf16. Peak memory is unchanged (driver peak within 0.3 GiB).
  - The step-boundary GPU drain returns idle cached memory to the driver only when the pool holds more than max(1 GiB, half the step's demand) beyond the step's peak. It used to drain, with a synchronisation, after every micro-batch. A failed allocation still drains and retries.
  - RoPE positions are gathered from a device-resident iota instead of an 8 KB host upload per call.
  - The fused RMSNorm gamma backward (`--fuse-rmsnorm-backward`) is block-parallel: a block per row for 1/rms, chunked column sums and a final pass, built with KIR and still deterministic (the partition depends only on the shape; fixed summation order; no atomics). Per call at Coder-1B: 1/rms 220 to 47 µs, dgamma 396 to 73 µs. Paired over 3 rounds: Coder-1B x1.024 TF32 and x1.035 bf16, Coder-500M x1.056 TF32 and x1.073 bf16; memory unchanged. The gamma gradient's low bits change with the summation order, within the error bound derived in `nsl_kir::kernels::rmsnorm_dgamma`. Its interpreter gate checks that bound, the documented order, independence from scheduling and a set of kernel mutations instead of byte equality with the old kernels; new GPU gate `rmsnorm_dgamma_backward_gpu`.
  - A program run with an `NSL_MATMUL_BF16` setting that disagrees with the matmul mode it was compiled with refuses to start (exit 19). The variable is read at build time, so a run-time-only setting used to run TF32 without saying so.
  - `--no-bf16-lt-tune` also turns off timed selection for TF32 GEMMs, which then use cuBLAS's own heuristic. With timing on, the kernel chosen for a shape can differ between runs, so results are not bit-reproducible across runs; `--deterministic` turns it off.

- **Learning-rate schedules count optimizer steps under accumulation.**
  With `grad_accumulation = N`, `warmup_steps`, `total_steps`, `step_size`
  and `t_max` now count optimizer steps, the unit other frameworks'
  schedulers use; they counted micro-batches, so a schedule copied from
  elsewhere warmed up and decayed N times too fast. `train(...)` and
  `distill(...)` take `schedule_unit = "optimizer_step" | "micro_batch"`;
  a block that combines a stepped schedule with accumulation and states
  neither gets a compile-time warning, because a schedule written for the
  old unit now runs N times slower, and a checkpoint saved under the old
  unit is refused on resume as a trajectory change. The production
  recipes are converted and state the unit (50M 163/3269, 500M 50/512,
  1B 2048/1379146); the 1B experiment arms, benchmark generators and test
  fixtures state `"micro_batch"` and reproduce their recorded results.
  The 0.10-lts toolchain accepts the key from #853 on, with micro-batches
  still its default.
- **CEP.**
  - `--cep-prune`, `--cep-joint` and `--cep-search` exit 1 and write nothing when they miss their target; outputs are written all-or-nothing.
  - `@cep_search` requires an `objective`.
  - The CEP search takes the least important head group, FFN step or layer per parameter saved at each step, instead of three fixed phases.
  - CEP refuses weights with missing, transposed or non-finite tensors, a sparsity outside 0..1, and output paths that overwrite an input.
- **CFIE.**
  - Serve blocks: `grammar:`, INT8 `kv_quant`, non-greedy sampling without `top_k`, `top_k` > 64, tree/medusa/lookahead speculation, a non-fitting `kv_layout: "static"`, non-positive shape keys, and `generate()` without a decode path are compile errors.
  - `kv_quant: "auto"` is advisory; the CFIE KV cache is FP16.
  - `nsl_grammar_init` refuses; `nsl_speculative_verify_tree` refuses a non-zero temperature.
- **WGGO, CPDT and the CSHA planner.**
  - `--wggo-prune-fraction` defaults to 0.0 (was 0.25); head pruning is opt-in.
  - A `--wggo-weights` tensor of the wrong shape is a compile error (was skipped).
  - Low-norm MoE experts are reported, and sliced only with `--cpdt-prune-experts`.
  - The ZeRO section of `--cpdt-report` is labelled a recommendation and states the stage the program runs.
  - WGGO report wording: "kept/total heads", "FP32 m" or "BF16 m".
- **WRGA adapters and `-w`.**
  - `@adapter` targets that attach nowhere are compile errors.
  - `@wrga(mode=hybrid)` and `@wrga(layers=[…])` are compile errors.
  - An unknown WRGA target GPU is a compile error; a report made without a target says the GPU shown is the default.
  - `.nslm` files saved from a model with adapters hold the adapter tensors.
  - `nsl check --wrga-compare` prints adapter parameter counts only (WRGA, LoRA r=16, GaLore, ReFT).
  - Building with `NSL_WRGA_FUSED_CUDA=1` warns that adapted matmuls run in half precision, base product included.
  - weight-aware rewrites that depend on values (M52b constant fold, near-identity matmul elimination) are made only for parameters the program never writes after loading; refused rewrites are reported. M52d scaling-constant fusion is no longer applied.
  - a binary built with `-w` reads its weights file at run time, from the absolute path given at build time.
  - Under `-w`, rewrites that depend on weight values use the file's exact values. The `--dead-weight-threshold` approximations (zeroed small values, near-identity treated as identity) apply only when the threshold is passed explicitly.
- **CCR checkpointing.**
  - `--checkpoint-budget-mib` and `--checkpoint-stride auto|dp` fail the build when the tensors they need have no static size (previously a note and exit 0).
  - `--checkpoint-compress` with nothing to compress fails the build.
  - `--checkpoint-stride` rejects values that are not `auto`, `dp` or an integer ≥ 1.
  - A compressed save is only made from an f32 activation; any other dtype exits with a message.
- **Quantization, KV compression and sparse tensors.**
  - `@kv_compress`, `@sparse`, `@fp4_compute` are compile errors (they were accepted and ignored).
  - GPTQ refuses a bit width other than 4 and a Hessian of the wrong size; the NVFP4 Hadamard rotation refuses a length that is not a power of two.
  - `nsl_kv_cache_init{,_gpu}`, `nsl_kv_quantize_and_store`, `nsl_kv_compress_ratio` signatures (see ABI table).
  - `docs/summaries/06-implementation-status.md`, `SPECIFICATION.md`, `STATUS.md` no longer list AWQ, GPTQ, KV compression or sparse tensors as available from NSL.
  - `@quantize` is a compile error in every form. `dtype="awq4"` says AWQ calibration is not implemented and points at the `quant` block and `@fp8_compute`.
  - `Sparse<…>` types and `@layout` are refused, naming `attic/sparse-tensors-2026-11`.
- **Accumulation (FASE), packing (PCA) and data loading.**
  - A `dataset` block accepts only `packing`, `max_sequence_length` (`max_seq_len`), `mean_doc_length` and `doc_length_stddev`, as literals; every other former field is a compile-time error; `source` is no longer required.
  - `@pca(strategy = per_document)` and `@pca(strategy = off)` are compile-time errors.
  - `DataLoader(..., packing = true)` in a module with segment-masked `@flash_attention` kernels is a compile-time error.
  - `@flash_attention(causal = false)` with a `packing = true` dataset is a compile-time error.
- **Distillation and source AD.**
  - A named argument out of position on an imported function, constructor or method is a compile error.
  - A distill `loss:` section must agree with the block's `fused_kl_ce(...)` call and is an error when nothing consumes it; `feature_weight` and `feature_layers` are refused; call-site alpha/temperature are range-checked by `nsl check`.
  - `--target cpu` distill compiles never lower the fused KL-CE kernel.
  - `nsl_fused_lce_targets_i64_alloc` takes `vocab_size` and a site code.
  - Inside the `fused_kl_ce` composite, `cross_entropy` is the standard library's NSL body rather than the builtin op.
- **CSHA attention kernels.**
  - Fused-projection CSHA launches with `d_model > head_dim` are refused; they read across rows and past the save buffer.
  - Tier B.1 launches with batch or heads above 1 are refused.
  - `examples/csha_toy_pretrain_hd32.nsl` is replaced by a runnable, non-degenerate program.

- **A packed `DataLoader` must name its separator.**
  `DataLoader(..., packing = true)` without `pack_separator = <token id>`
  is a compile error. The default was id 0, which is the token "!" in the
  shipped tokenizers, so documents were split at every "!". Passing
  `labels` with `packing = true` is also an error: a packed batch derives
  its labels from the stream and ignored the tensor.
- **The fused adapter kernel is opt-in at compile time.** A pinned target
  of sm_80 or later no longer selects it by itself; set
  `NSL_WRGA_FUSED_CUDA=1` as well. It handles 2-D activations only and
  measured slower than the GEMMs it replaces.
- **The weight-aware sparse matmul is withheld** unless
  `NSL_M52C_SPARSE_MATMUL=1`; `-w` runs use the dense matmul.

- **Three requests that were silently not honoured are now compile
  errors.**
  - `DataLoader(...)` with an unknown keyword argument or a literal of the
    wrong type. These used to fall back to the default: `seq_len = 2048.0`
    trained at seq_len 128.
  - `SGD(momentum | weight_decay | dampening | nesterov)` with
    `grad_accumulation > 1`. The accumulated SGD step applies plain
    `theta -= lr * mean(g)` and ignored all four.
  - A named call argument that is not in its parameter's position, for
    functions, model constructors and methods declared in the same module.
    Calls bind by position, so `f(b = 1.0, a = 10.0)` ran as
    `f(a = 1.0, b = 10.0)`.
- **The checker refuses an op on tensors of two known dtypes** (C5 step 4b).
  `+ - * / // % **`, `@`, comparisons, `|`/`&` and tensor `+=`-style
  assignment on, say, an f32 and an f64 tensor are a compile error --
  ``"`+` on tensors of different dtypes, f32 and f64"``, labelled with the
  conversion -- where the checker used to type the result with the wider
  dtype while the runtime computed in f32. An open (Unknown) dtype matches
  anything, and the runtime refuses what the checker cannot see (step 4a);
  ternary and custom (BYOD) dtypes are left to the ops that consume them.
  - **Assignability compares dtypes whatever the shape.** An unknown or
    rank-0 shape used to skip the dtype comparison along with the shape one,
    so `zeros(s)` with a non-literal `s` was assignable to a `bf16` binding.
  - **Builtins other than the creation functions take and return any
    dtype.** Their tensors were typed f32, so `relu(x)` of an f64 `x` was
    f32 to the checker -- invisible while it ignored mismatches, a false
    refusal of a correct f64 program now.
  - **Only dtypes the runtime stores can prove a mismatch.** `bool`, `int64`,
    `int16`, `uint8` and `int4` have no runtime tag, so an annotation of one
    does not describe storage and is not refused against f32 (`x * mask`).
    The error's label names only conversions that exist (`.to(f64|f32|fp16|
    bf16)`); between, say, int8 and f32 it says which side to convert.
  - **A model field's annotation is its dtype.** An f64-annotated field built
    by a creation call now holds f64, as a `let` does (it held f32 while the
    checker typed it f64, so every use was mistyped); an annotation the
    initializer cannot honour -- a bf16 field built with `ones` -- is an error
    at the field. The training callback's `loss` is typed with an open dtype
    (it was f32, wrong in an f64 program).
  - **`.to(dtype)` is typed**: `x.to(f64)` is an f64 tensor of `x`'s shape
    (it was a tensor of unknown dtype, shape and device), so the conversion
    a refusal names is one the checker sees. `.to(f16)` converts like
    `.to(fp16)`; it fell through to a device transfer. A sparse operand no
    longer panics the checker's arithmetic typing.

- **A tensor op on two different dtypes is refused** (C5 step 4,
  `docs/superpowers/specs/2026-09-26-dtype-semantics-design.md`). The CPU
  used to convert silently: if either operand was f32 the result was f32 and
  the other operand was narrowed per element ("f32 wins"), in `+ - * /`,
  matmul, conv2d and bias_add; compare and where read each operand at its
  own width; `tensor_cat` converted later inputs into the first one's dtype;
  and `add_inplace` cast its source into the destination's dtype. Each now
  stops with `Fatal::UnsupportedDtype` (exit 17), naming the op, both dtypes
  and the conversion: `nsl_tensor_add: operands have different dtypes, f32
  and f64; ... convert one operand with .to(f32) or .to(f64)`. The same
  check covers layernorm/rmsnorm weights, `scalar_mul_add_inplace` and
  sparse SpMM/SpMV.
  - **Nothing the compiler emits mixes dtypes on its own.** Source AD makes
    its constants f32 rank-0 tensors, so a grad block the checker typed f64
    is now left to the tape (which keeps f64) instead of lowering to a mix;
    `nsl_qtensor_dequantize` returns f32 (it returned f64, beside f32
    activations), and `nsl_qtensor_matmul_mixed` dequantizes in the
    activation's dtype. `nsl_qtensor_quantize` accepts an f32 tensor -- it
    read f64 only, so quantizing any default tensor aborted.
  - **Removed:** `nsl_tensor_{add,sub,mul,div}_inplace_fbip`. Nothing called
    them, and for any pair but f32/f32 they read and wrote both buffers as
    f64 -- an out-of-bounds write on an f32 destination.
  - **Gates:** `nsl-runtime/tests/mixed_dtype_refusal.rs` (one subprocess
    per op; asserts the exit code, the op name and both dtypes, so deleting
    an op's check fails it) and `nsl-cli/tests/dtype_mixed_refusal.rs` (an
    f64 program trains f64-exact under both AD modes; a mixed program is
    refused). The checker's compile-time refusal is the next step.

- **A GPU → CPU transfer keeps the dtype tag** (C5 step 2a,
  `docs/superpowers/specs/2026-09-26-dtype-semantics-design.md`). The
  download arm of `nsl_tensor_to_device` used to widen f32 to f64, so an f32
  tensor that went CPU → GPU → CPU came back f64. Every dtype is now a byte
  copy. A device tensor tagged f64 is refused rather than read at a guessed
  width; no device path produces one. The upload still narrows f64 to f32
  until step 2b turns it into a refusal.
  - **The gate,** `transfer_preserves_dtype_gpu` (4 GPU tests), round-trips
    f32 edge values by bit pattern: ±0, a NaN payload, a signalling NaN,
    ±inf, subnormals and full significands. It also covers 134k random f32
    bit patterns, every other byte-copied dtype, a transposed device view,
    and an f64 upload.
  - **`model_load` compares the real tags.** The `.nslm` header wrote "f64"
    for every tag but f32, so an fp16 checkpoint loaded into a bf16 model and
    its bytes were reinterpreted. Each tag now has its own name; "f32" and
    "f64" are unchanged, so existing files still load. `model_save` drops its
    f64-staging downcast, which no download produces any more.
  - **Code that relied on the widening:**
    - `nsl_sparse_spmv` falls back to the CPU for BSR, which has no GPU
      kernel. That CPU path, `nsl_sparse_spmm`'s and `nsl_sparse_from_dense`
      read the dense operand as raw f64. They now decode it by tag, which also
      fixes f32 CPU operands such as those `zeros`/`ones` make.
    - The CPU fallback for unary GPU ops on allocation failure read and wrote
      raw f64. It now reads and writes by tag.
    - `nsl_grad_accumulate_add` with a CPU f64 accumulator and a GPU f32
      gradient would have returned -1, which codegen discards, dropping the
      gradient. A CPU destination now takes the per-element CPU arm.
    - Dropout backward read its mask with `data_f64()`. It now reads by tag.

- **`STATUS.md` reviewed against `main` @ bba1b564** (new-roadmap item 11,
  after the KIR and per-device context campaigns). No subsystem changes
  tier.
  - **CUDA row:** it now states which runtime kernels are KernelIR and how
    they were proved. It records the hand-PTX set at 56 files and the
    per-device `CudaContext`, with single-device execution only (A4 step 5
    not done). It also says the September migrations have not been
    re-certified on hardware, because the GPU runner has been offline since
    2026-09-18.
  - **Other rows:** they record `.to(dtype)` converting, the Adam
    decay refusal and the calibration/quantization refusals.
  - **Operator fusion:** a `@fuse` chain runs through the runtime's fused
    elementwise ops.
  - **Pretokenization:** the stale "in review" note for the fast encoder
    (#527/#528, merged) is gone.

- **The KIR PTX printer places a conditional edge's copies out of line**
  (new-roadmap item 5). A `CondBranch` edge that carries block arguments
  now branches to a trampoline printed after the kernel's last block. The
  trampoline makes the edge's copies and jumps to the target. The branch
  itself stays a plain `@p bra; bra` pair. The earlier form printed the
  copies inline around the branch (`@!p bra BBn_else; copies; bra; BBn_else:
  ...`), and ptxas then neither unrolled nor if-converted the loops such
  branches close.
  - **What moves.** Across the runtime's 67 KIR modules, SASS changes only
    for `nsl_csha_tier_b1_prepass_x`, whose loops now unroll (sm_80: 22
    memory instructions against 8, registers 24 → 26). The other ten
    modules that printed the old form assemble to identical SASS.
  - **fused_linear_ce v1.** The forward's SASS is unchanged. The backward's
    tiled loop now unrolls again, as the hand kernel's did before #723:
    at `V = 4096, H = 128`, sm_80, 340 memory instructions against 17, with
    32 registers either way (the frozen hand kernel: 772 and 32). On sm_120
    registers go 38 → 40, the hand kernel's count.
  - **Snapshots.** The three `fused_linear_ce_v1_byte_identity` snapshots
    and the `kernel_block_for_range` / `kernel_block_while_break_continue`
    kernel-block snapshots are re-blessed for the new branch form. The
    `emit_terminator` unit test pins the trampoline and its placement.

- **The train-block driver's planning order is a value: `PASS_ORDER`**
  (roadmap A1, `TrainPlan` step 4a).
  - **The table.** `stmt_train/pass_order.rs` lists the 17 planning steps
    `compile_train_block` runs, in order. It runs from the CPDT pre-plan
    offer and the FASE contract, through the admissions, extraction, CPKD,
    WGGO, CSHA and the prune, WRGA and CPDT, the CCR plan and adjoint
    generation, to the adjoint passes, the arena projection and the CSLA
    precompute. Each step names its stage, the registry passes it
    schedules, its file and the call the driver makes.
  - **The gate.** `tests/train_pass_order.rs` (8 tests) holds the table to
    the tree:
    - The driver makes the calls in table order, and each call is defined
      where the table says.
    - The `schedule` sites in the driver's files are exactly the table's
      `(file, pass)` pairs, and every `TrainBlock`-phase registry pass has
      a step.
    - The table inverts none of the pass bus's `InvocationOrdered` edges.
      Reversed, it is refused.
    - Stages never go backwards, and no tape-touching pass precedes
      extraction.
  - **No behaviour change.** The driver still makes the calls itself; the
    CLIF snapshots are untouched. Wrapping the rows whose inputs are
    already plan facts in a `TrainPass` trait is step 4b.

- **The train block's late emitters take their setup handles as one
  `EmitState`** (roadmap A1, `TrainPlan` step 3).
  - **The change.** `stmt_train/emit_state.rs` holds the Cranelift handles
    the setup phase produces: the parameter, route, exempt and checkpoint
    name lists, the optimizer state lists, the accumulation buffers, the
    CSLA window lists, the resume handles and the loop variables. The
    driver builds it once, before the epoch loop.
  - `OptimizerStepInputs`, `CslaWindowInputs`, `SchedulerStepInputs` and
    `HealthHooksInputs` now take `plan: &TrainPlan` and `emit: &EmitState`,
    plus only what one micro-batch produces: its gradients, its loss, its
    `should_step` flag and the CSLA window's pending save.
    `OptimizerStepInputs` went from 15 fields to 5, `CslaWindowInputs` from
    16 to 4, and `SchedulerStepInputs` from 10 to 2.
  - **No behaviour change.** Each emitter destructures `EmitState` under the
    old names, so its body, and the CLIF it emits, is unchanged. The 28
    CLIF snapshots pass untouched.
  - **The gate.** `tests/train_plan_emit_state.rs` reads `EmitState`'s
    fields and refuses any of them as a field of a late emitter's `Inputs`
    struct.
- **The train block's planning modules take facts, not Cranelift handles**
  (roadmap A1, `TrainPlan` step 2).
  - **The change.** `plan_wggo` took Muon's mode-table base `Value` only to
    ask whether a mode table had been emitted. It now takes
    `mode_table_emitted: bool`. This removes the last planning-time
    `Value` read.
  - **The gate.** `tests/train_plan_handle_free.rs` refuses any non-comment
    line naming a Cranelift type or crate (`Value`, `Variable`,
    `FunctionBuilder`, `InstBuilder`, `cranelift*`). It covers the
    planning modules: `plan*.rs`, `csla_precompute`, `adjoint_tape_opt` and
    `ccr_adjoint_frees`.
  - No behaviour change: the CLIF snapshots and
    `wggo_prepass_consumption` pass unchanged.

- `KernelIR`, `KirBuilder`, the KIR verifier, the PTX printer and
  `FeatureSet` moved from `nsl-codegen` into a new leaf crate `nsl-kir`
  (roadmap A2 step 1), so the runtime can build kernels on the same IR
  without depending on the compiler. `nsl_codegen::{kernel_ir, kir_verify,
  backend_ptx}` and `nsl_codegen::gpu_target::FeatureSet` re-export
  everything at the historical paths, so no caller changes;
  `crates/nsl-kir/tests/leaf.rs` pins the crate dependency-free; the
  KIR-generated PTX snapshots are byte-identical. The hand-PTX freeze
  manifest now lists `crates/nsl-kir/src/backend_ptx.rs` as the member
  by construction.
- The last production `panic!` sites in `nsl-runtime` are typed fatal
  exits (roadmap C1, tier 3): `Fatal::ShapeMismatch` (**18**, `nsl_tensor_
  compare`'s short `b` operand and `fase_fused_step`'s mixed-dtype CPU
  path) and `Fatal::Unsupported` (**19**, the device-to-device
  `nsl_tensor_to_device` and an ONNX export of a block-packed dtype) join
  the table; the eight remaining unsupported-dtype panics
  (`nsl_tensor_compare`, `nsl_tensor_where`, the f16 elementwise readers,
  the token readers of `packing.rs` and `dataloader.rs`) go through the
  new `fatal::unsupported_dtype(op, dtype)` with their message unchanged;
  `nsl_packed_mask_from_segment_ids`'s non-CUDA arm is
  `fatal::cuda_not_compiled()`; the inspect stream's `cuStreamCreate`
  failure is `Fatal::CudaDriver`. Every `panic!` left in the crate is in a
  `#[cfg(test)]` module or the test-only `alloc_pinned` wrapper.
  `fatal::tests::the_codes_are_stable` pins all eight codes;
  `docs/architecture/runtime.md`'s table has the two new rows.

- The AWQ activation-scales blob has one definition (roadmap A3, step 4 of
  the A3 design spec, second PR): `nsl_abi::wire::awq_scales` holds the
  layout, `encode`, `AwqScales::from_blob` / `to_blob`, `AwqBlobError` and
  `AWQ_SIDECAR_KEY`, replacing three hand-matched copies — the codegen's
  `calibration/awq_sidecar.rs` (encoder + decoder, deleted), the
  runtime's `AwqScales::from_blob`, and the inline encoder in the
  runtime's `nsl_calib_write_sidecar`. The runtime re-exports `AwqScales`
  at `nsl_runtime::awq`; its JSON + base64 sidecar reader is now the free
  function `awq::awq_scales_from_sidecar_json_path`, and
  `AwqScalesError` wraps the blob error as `Blob(AwqBlobError)`. Bytes on
  disk are unchanged (the `awq_sidecar_baseline` snapshot pins them).
- `NslTensorDesc` and the train-config record's key classes are wire
  declarations (roadmap A3, step 4 of the A3 design spec, first PR):
  `nsl_abi::wire::tensor_desc::NslTensorDesc` is the `repr(C)` descriptor
  every generated header, host and emitted wrapper addresses by byte
  offset, with its 48-byte layout constant-asserted on the struct; the
  compiler's descriptor stride and scratch-slot size are now its `sizeof`
  rather than a literal kept in lockstep. `nsl_abi::wire::train_config::
  {MOMENT_KEYS, TRAJECTORY_KEYS}` are the record's schema, read by the
  codegen renderer and the runtime's resume checker alike. The runtime
  re-exports both at their historical paths (`c_api::NslTensorDesc`,
  `train_config_record::{MOMENT_KEYS, TRAJECTORY_KEYS}`); nothing on the
  C ABI or in a checkpoint changes.
- The logging front door is its own crate (roadmap A3, step 3 of the
  A3 design spec): `crates/nsl-log` holds `nsl_log!`, the
  `NslSubscriber` that renders every line to stderr byte-identically to
  the `eprintln!` it replaced, and `ensure_installed`; it depends on
  `tracing` alone. The runtime's `NSL_EVENTS` mirror stays in the runtime
  as an `nsl_log::EventsMirror` hook (`nsl_runtime::log::EventsStreamMirror`)
  that `nsl_runtime::log::ensure_installed` registers before the first
  line and the subscriber consults at event time, so the install order
  cannot lose it. `nsl_runtime::nsl_log!` is now a thin wrapper
  (register the mirror, then `nsl_log::nsl_log!`); nsl-codegen's 371 and
  nsl-cli's 274 diagnostic sites call `nsl_log::nsl_log!` directly, and the
  `nsl` CLI installs the subscriber with the mirror registered first
  thing in `main`. stderr, the `log` events on the stream and the marker
  gates are unchanged; the compiler's diagnostics are no longer a reason
  for it to depend on the runtime.
- The CUDA device-identity record is a wire declaration (roadmap A3, step
  4 of the A3 design spec): `nsl_abi::wire::device_identity::CudaDeviceIdentity`
  (name, `sm_version`, `sm_count`, `driver_version`) is what the runtime's
  compile-time probe `cuda_device_identity` returns and what the compiler
  keys its `@autotune` cache on; the runtime re-exports it at
  `nsl_runtime::CudaDeviceIdentity`, and `gpu_specs::local_device_identity`
  names the `nsl-abi` type. No behaviour change.
- The train block has a `TrainPlan` carrier (roadmap A1; step 1 of the
  design in `docs/superpowers/specs/2026-09-08-a1-train-plan-ir-design.md`):
  `stmt_train/plan.rs` holds the planning-time facts as plain data — the
  resolved optimizer/scheduler contract and hyper-parameters, the FASE plan
  and the admissions (`TrainSpec`), the parameter paths and state-buffer
  count (`ParamPlan`), accumulation and checkpointing (`TrainSchedule`).
  The driver builds it once after the optimizer-state phase, and the four
  late emitters (`optimizer_step`, `scheduler_step`, `csla_window`,
  `health_hooks`) plus the checkpoint-identity record take `&plan` in place
  of the 39 copied fields their `Inputs` structs used to carry; nothing in
  the plan is a Cranelift handle. The emitter bodies are unchanged (each
  rebinds the facts under their old names), and the train-block CLIF
  snapshots are unchanged.
- Two more typed fatal exits (roadmap C1): `Fatal::CudaNotCompiled`
  (**16**) replaces the 51 `panic!("CUDA support not compiled")` sites in
  the `#[cfg(not(feature = "cuda"))]` arms of the GPU-capable tensor ops
  (one helper, `fatal::cuda_not_compiled`, one message) and the six
  "compiled without the `cuda` feature" checks in the cast paths;
  `Fatal::UnsupportedDtype` (**17**) replaces the 19 unsupported-dtype
  panics in `tensor/precision_cast.rs` and the scalar readers of
  `tensor/mod.rs`. All of them sit under `extern "C"` tensor ops, where a
  panic cannot unwind; they now print, flush and exit with a code a
  supervisor can attribute. Message text is unchanged.
- The runtime C-ABI has one typed source (roadmap A3, step 1):
  `crates/nsl-abi/src/table.rs` holds every runtime function the codegen
  calls — 682 rows, `[group] name(params) -> ret = runtime::path;` — as the
  X-macro `nsl_abi::for_each_runtime_fn!`, plus the same rows as data
  (`nsl_abi::RUNTIME_ABI`). The codegen renders its Cranelift declarations
  from it (`builtins/mod.rs`; the fourteen hand-written `RUNTIME_FUNCTIONS*`
  tables under `builtins/` and `runtime_abi/` are gone, and `runtime_abi/`
  with them), and the runtime renders it into compile-time assertions
  (`nsl-runtime/src/abi_check.rs`, via `nsl_abi::typed`): each implementation
  is cast to `unsafe extern "C" fn(_, …) -> _` and its inferred signature
  compared slot by slot, so a row that disagrees with its implementation —
  arity, register class, or path — fails the runtime's build naming the
  function. The `signature_agreement` gate now reads the typed table for the
  declared side and keeps the text parser for the runtime side, as
  belt-and-braces. Row order, grouping and comments are carried over
  verbatim; the train-block CLIF snapshots are unchanged.
- Runtime fatal exits are typed (roadmap C1): `nsl_runtime::fatal::die(kind,
  msg)` is the one chokepoint for a condition the runtime cannot continue
  from, and each `Fatal` kind has its own exit code — `GpuOom` **12**
  (unchanged), `CudaDriver` **13**, `CudaAsync` **14**, `Cublas` **15** — so
  a supervisor can tell them apart from each other and from a crash. The
  nine `panic!` sites in `cuda/mod.rs` that sat under `extern "C"` entry
  points (a non-OOM `cuMemAlloc` failure, a failed `cuMemcpyHtoD`, the
  `--cuda-sync` post-launch and post-cuBLAS async errors, the fused wgrad
  accumulate's cuBLAS failure) now print, flush and exit with those codes
  instead of aborting with a core dump; the message text is unchanged. The
  codes are documented in `docs/architecture/runtime.md` and pinned by
  `fatal::tests`.
- The `quant`, `distill` and `@inspect` lowerings moved out of `stmt.rs`
  whole (roadmap A1): `compile_quant_block` and `discover_awq_projections`
  now live in `stmt_quant.rs`, `compile_distill_block` in
  `stmt_distill.rs` and `emit_inspect_hook` in `stmt_inspect.rs`,
  byte-for-byte; the `stmt.rs` glob helper they share is `pub(crate)`.
  727 lines out of `stmt.rs` (~3.2k lines now); the train-block CLIF
  snapshots are unchanged. The `cpkd_plan` bus consumer list names
  `stmt_distill.rs`.
- The pass bridges moved out of `stmt.rs` whole (roadmap A1):
  `invoke_wrga_if_enabled`, `invoke_cpdt_if_enabled`,
  `invoke_csha_if_enabled` and the `cpdt_forced_stale_plan` test knob now
  live in `stmt_pass_bridges.rs`, byte-for-byte; the driver sites in
  `stmt_train/` call the new path. 707 lines out of `stmt.rs` (~4.0k lines
  now); the train-block CLIF snapshots are unchanged. The `[csha]` /
  `[cpdt]` marker registry and the `csha_bridge` / `wggo_overrides` bus
  consumer lists name the new file.
- The train-block driver moved out of `stmt.rs` whole (roadmap A1):
  `compile_train_block` (the phase scope, the composition refusals, the
  CPDT offer, the dependency-order check, the fused-CE config bracket)
  and `compile_train_block_inner` (the epoch and batch loops and the
  bindings between the peeled phases) now live in
  `stmt_train/driver.rs`, byte-for-byte; the one `stmt.rs` helper it calls
  is `pub(crate)`. 2,630 lines out of `stmt.rs` (~4.7k lines now, under
  the roadmap's Phase 1 exit criterion of 5k); the train-block CLIF
  snapshots are unchanged. The marker registry, the pass-manager and
  pass-registry drift scans name the new file.

- The `grad` block drivers moved out of `stmt.rs` whole (roadmap A1):
  `compile_grad_block`, `compile_source_ad_grad_block`,
  `compile_tape_grad_block` and `compile_tape_backward` now live in
  `stmt_grad.rs`, byte-for-byte; the two `stmt.rs` source-AD helpers they
  call are `pub(crate)`. 382 lines out of `stmt.rs` (~7.3k lines now);
  the train-block CLIF snapshots are unchanged.

- The assignment lowering moved out of `stmt.rs` whole (roadmap A1):
  `compile_assign`, the destructuring-pattern lowering and its typing
  helpers, the slab-tensor fast path, the pattern-bound-symbol and
  assignment-target collectors, the non-owning-binding update and the
  binding-ownership facts (`sym_bindings_all_owning_in_*`,
  `pattern_binds_sym`, `loop_binding_rhs_is_owning`) now live in
  `stmt_assign.rs`, byte-for-byte; the two `stmt.rs` handle predicates
  they call are `pub(crate)`. 1,160 lines out of `stmt.rs` (~7.7k lines
  now, under the roadmap's 8k target); the train-block CLIF snapshots are
  unchanged.

- The control-flow statement lowerings moved out of `stmt.rs` whole
  (roadmap A1): `compile_if_stmt`, `compile_while`, `compile_while_let`,
  `compile_for`, `compile_for_model_array`, `compile_for_dataloader`,
  `compile_match` and the two non-owning-alias materialization helpers
  now live in `stmt_control.rs`, byte-for-byte; the five `stmt.rs` helpers
  they call are `pub(crate)`. 1,211 lines out of `stmt.rs` (~8.9k lines
  now); the train-block CLIF snapshots are unchanged.

- `compile_train_block_inner` peel continued (roadmap A1): the CSHA
  planner schedule and the spec §4 WGGO prune of the source-AD arm (with
  the ELTLS tape-held free and the `NSL_DEBUG_WENGERT` dump between them)
  moved byte-for-byte into `stmt_train/plan_csha_prune.rs`
  (`run_csha_and_wggo_prune`, fed by a `CshaPruneInputs`). 152 lines
  out of the driver (now ~2.3k lines); the train-block CLIF snapshots are
  unchanged.
- `compile_train_block_inner` peel continued (roadmap A1): the tail of
  the step after the optimizer — the scheduler call that redefines the
  learning rate, the step-count increment and the periodic
  full-train-state checkpoint — moved byte-for-byte into
  `stmt_train/scheduler_step.rs` (`emit_scheduler_step`, fed by a
  `SchedulerStepInputs`). 132 lines out of the driver (now ~2.4k
  lines); the train-block CLIF snapshots are unchanged.
- `compile_train_block_inner` peel continued (roadmap A1): the per-step
  diagnostics after the backward — the `--debug-training` gradient
  checksum, the P0.3 grad-integrity scan and the health-monitor hooks
  (loss record, per-parameter gradient and weight norms, snapshot flush)
  — moved byte-for-byte into `stmt_train/health_hooks.rs`
  (`emit_train_health_hooks`, fed by a `HealthHooksInputs`). 195
  lines out of the driver (now ~2.6k lines); the train-block CLIF
  snapshots are unchanged.
- The pipelined train block moved out of `stmt.rs` whole (roadmap A1):
  `compile_train_block_pipelined` (the dispatch entry point) and
  `compile_train_block_pipelined_inner` (the stage loop) now live in
  `stmt_train/pipelined.rs`, byte-for-byte. 699 lines out of `stmt.rs`
  (~10.5k lines now); the train-block CLIF snapshots are unchanged.

- `compile_train_block_inner` peel continued (roadmap A1): the WRGA
  adapter sites of the source-AD arm — the override-rejected diagnostics,
  the adapter init side-table and the adapter-tensor loads into the VarMap
  — moved byte-for-byte into `stmt_train/adapter_sites.rs`
  (`emit_wrga_adapter_sites`, fed by an `AdapterSitesInputs`). 158
  lines out of the driver; the train-block CLIF snapshots are unchanged.
  The pass-bus channel inventory names the new file as the
  `adapter_prescan_plan` consumer.
- `compile_train_block_inner` peel continued (roadmap A1): the WRGA driver
  run and the CPDT planning site of the source-AD arm — the WRGA driver
  under `PassScheduler::schedule` (pruning / rank allocation / fusion), the
  CPDT tier agreement with the wrapper's pre-plan, the optimizer-moment
  precision arbitration, the stale-plan refusal and the no-WGGO skip
  notice — moved byte-for-byte into `stmt_train/plan_wrga_cpdt.rs`
  (`run_wrga_and_plan_cpdt`, fed by a `WrgaCpdtInputs` and returning the
  WRGA plan). 294 lines out of the driver; the train-block CLIF
  snapshots are unchanged. The execution-marker registry lists the new
  file among the `[cpdt]` emitters, and the pass-bus channel inventory
  lists it as the `cpdt_plan` consumer and a `wggo_overrides` consumer.
- `compile_train_block_inner` peel continued (roadmap A1): the WRGA fork
  and the CCR planning of the source-AD arm — the positional-reference
  guard, the fork of the extractor's list onto the WRGA plan (the effective
  primal), and the CCR plan under `PassScheduler::schedule` (checkpoint
  blocks, the fixed / `dp` / `auto` stride, the VRAM budget flips, the
  compressed saves, the owned-tensor restriction) — moved byte-for-byte
  into `stmt_train/plan_ccr.rs` (`fork_wrga_and_plan_ccr`, fed by a
  `PreForwardPlanInputs` and returning a `PreForwardPlans`: the effective
  primal, the CCR plan, the next fresh VarId and the compressed-save map).
  390 lines out of the driver; the train-block CLIF snapshots are
  unchanged. The execution-marker registry lists the new file among the
  `[ccr]` emitters, and the pass-bus channel inventory lists it as a
  `csha_backward_claims` consumer.
- `compile_train_block_inner` peel continued (roadmap A1): the WGGO
  planning site of the source-AD arm — the wrapper pre-plan reuse under its
  tape fingerprint, the planner run under `PassScheduler::schedule`, the
  applied-plan derivation and the `WggoOverrides` publication — moved
  byte-for-byte into `stmt_train/plan_wggo.rs` (`plan_wggo`, fed by a
  `WggoPlanningInputs` and returning a `WggoPlanning`: the applied plan and
  the pre-plan offered / rejected facts the CPDT site consults). 348
  lines out of the driver; the train-block CLIF snapshots are unchanged. The
  execution-marker registry now attributes `[wggo]` and `[pca]` to the new
  file, and the pass-bus channel inventory lists it as a `wggo_preplans`
  consumer.
- `compile_train_block_inner` peel continued (roadmap A1): the forward
  lowering of the source-AD arm — the memory-planner tape-unchanged
  assertion, the Item 11 per-segment early-free plan and the primal
  lowering (monolithic, or segment-streamed under `--weight-stream` with
  the upload / evict or arena-pack calls between slices) inside the
  in-place-suppress window — moved byte-for-byte into
  `stmt_train/forward_lowering.rs` (`emit_forward_lowering`, fed by a
  `ForwardLoweringInputs` and returning the early-free plan and the lowered
  forward; `CcrSegmentFree` is now a module-level `pub(crate)` struct).
  294 lines out of the driver; the train-block CLIF snapshots are
  unchanged. The execution-marker registry lists the new file among the
  `[ccr]` emitters.
- `compile_train_block_inner` peel continued (roadmap A1): the D2b part 2
  CSLA schedule precompute of the source-AD arm — the layerwise plan,
  per-param facts, replay ranges and update grouping computed on the final
  adjoint, and the `--weight-stream` sliced-forward plan (register / upload
  / evict per primal-op slice, or the per-layer arena packs) with the
  parameter plan it derives from — moved byte-for-byte into
  `stmt_train/csla_precompute.rs` (`precompute_csla_schedule`, fed by a
  `CslaPrecomputeInputs` and returning the `CslaPre` / `WsForwardPlan`
  pair; `WsForwardPlan` is now a module-level `pub(crate)` struct). 450
  lines out of the driver; the train-block CLIF snapshots are unchanged. The
  execution-marker registry now attributes `[csla]` to the two peeled files
  that emit it.
- `compile_train_block_inner` peel continued (roadmap A1): section 6e of
  the source-AD arm — the Milestone C·p2 transient-memory arena projection
  over the final tape (the Stage-2A element hints, the `--memory-report` /
  `NSL_ARENA_REPORT=1` arena report, and the `--transient-arena` Stage-2B
  placement with its `nsl_arena_init` / `nsl_arena_declare_slot`
  declarations) — moved byte-for-byte into
  `stmt_train/transient_arena_projection.rs`
  (`emit_transient_arena_projection`, fed by a `TransientArenaInputs` and
  returning the element hints the CSLA schedule precompute shares).
  573 lines out of the driver; the train-block CLIF snapshots are
  unchanged. The execution-marker registry now attributes `[arena]` to the
  new file.
- `compile_train_block_inner` peel continued (roadmap A1): sections 6a–6b.5
  of the source-AD arm — the adjoint tape optimizations between adjoint
  generation and the CCR splice (the WRGA backward-live filter,
  dead-gradient elimination, the SwiGLU / RMSNorm-residual /
  elementwise-chain backward folds, the RoPE fold witness count and the
  `NSL_CSLA_REPORT` schedule report) — moved byte-for-byte into
  `stmt_train/adjoint_tape_opt.rs` (`optimize_adjoint_tape`, fed by an
  `AdjointTapeOptInputs` and returning the parameter-gradient adjoint set
  the gradient-integrity guard reuses; a pure tape rewrite). 120 lines
  out of the driver; the train-block CLIF snapshots are unchanged. The
  execution-marker registry (`nsl-cli/src/exec_markers.rs`) now attributes
  `[fuse]` and its four negative needles to the new file.
- `compile_train_block_inner` peel continued (roadmap A1): section 6d of
  the source-AD arm — CCR's adjoint-region last-use freeing (the protected
  parameter-gradient set, the pre-insertion weight-gradient fusion plan,
  the fresh-VarId advance, the in-place `FreeTensor` insertion and its
  chain-preservation check) — moved byte-for-byte into
  `stmt_train/ccr_adjoint_frees.rs` (`insert_ccr_adjoint_frees`, fed by a
  `CcrAdjointFreesInputs`; a pure tape rewrite). 116 lines out of the
  driver; the train-block CLIF snapshots are unchanged.
- `compile_train_block_inner` peel continued (roadmap A1): the FASE-hook
  arm of the adjoint lowering (section 7 of the source-AD arm) — the
  per-parameter accumulate callback (`m_partial` accumulate or the fused
  `--fuse-wgrad-accum` GEMM, the grad-integrity note, the deferred free),
  the P0.3 grad-integrity bracket and the guarded `compile_wengert_ops`
  call — moved byte-for-byte into `stmt_train/fase_hook_lowering.rs`
  (`emit_fase_hook_adjoint_lowering`, fed by a `FaseHookLoweringInputs`,
  returning the lowered adjoint). 163 lines out of the driver; the
  train-block CLIF snapshots are unchanged.
- `compile_train_block_inner` peel continued (roadmap A1): section 3 of
  the source-AD arm — the initial primal `VarMap` (the two name-order
  passes, the input device guards, the step parameter, the nested
  model-parameter and frozen teacher loads, the CPKD report facts) — moved
  byte-for-byte into `stmt_train/primal_vars.rs` (`emit_primal_vars`, fed by
  a `PrimalVarsInputs`, returning the map). 239 lines out of the driver;
  the train-block CLIF snapshots are unchanged.
- `compile_train_block_inner` peel continued (roadmap A1): section 8 of
  the source-AD arm — the parameter-gradient list (or the FASE-hook null
  sentinel), the gradient-summary diagnostics and the ownership sweep of
  the lowering's intermediates — moved into `stmt_train/source_ad_grads.rs`
  (`emit_source_ad_grads`, fed by a `SourceAdGradsInputs`, returning the
  arm's `(grads, loss, source_ad, wengert_freed)` value). 332 lines out of
  the driver; the train-block CLIF snapshots are unchanged.
- `compile_train_block_inner` peel continued (roadmap A1): the CSLA window
  save phase — the `csla_active` arm of the adjoint-lowering site: the
  side-channel refusals, the per-micro-batch slot push of every
  adjoint-read primal value (plus the LSE / fused-CE tape-carries) and the
  pending carrier — moved into `stmt_train/csla_window.rs`
  (`emit_csla_window_save`, fed by a `CslaSaveInputs`, returning the three
  window carriers as a `CslaWindowSave`), together with the `CslaPre`
  carrier; `ParamHookEntry` moves from the driver's local scope to
  `stmt.rs` module scope. 347 lines out of the driver; the train-block
  CLIF snapshots are unchanged.
- `compile_train_block_inner` peel continued (roadmap A1): section 7e3b,
  the CSLA (`--layerwise-accum`) window backward — the D1b layer-major
  schedule replay, per-micro-batch seeding, per-range lowering with the
  fused per-layer update, the weight-stream prefetch belt and the window
  cleanup — moved byte-for-byte into `stmt_train/csla_window.rs`
  (`emit_csla_window_backward`, fed by a `CslaWindowInputs`), together
  with the `CslaPending` / `CslaSchedule` / `CslaParam` / `CslaSlotKind`
  carriers that were local to the driver. 1,527 lines out of the driver,
  no escaping binding; the train-block CLIF snapshots are unchanged.
- `compile_train_block_inner` peel continued (roadmap A1): sections 7e4–7g,
  the optimizer step — the accumulation gate, the mode-table / FASE-deferred
  / stdlib step arms, the ZeRO reduce and param sync, the post-optimizer
  cleanup — moved byte-for-byte into `stmt_train/optimizer_step.rs`
  (`emit_optimizer_step`, fed by an `OptimizerStepInputs`). 987 lines out of
  the driver, no escaping binding; the train-block CLIF snapshots are
  unchanged.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the
  determinism pair moved into `DeterminismOptions`
  (`opts.determinism.{enabled, seed}` for `--deterministic` / `--seed`;
  formerly the flat `deterministic` / `rng_seed`). Pure rename; defaults
  unchanged; the execution fingerprint reads `det` through the new path.
  30 → 29 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the
  training-execution knobs moved into `TrainOptions`
  (`opts.train.{optim_state_offload, layerwise_accum, param_dtype_bf16sr,
  cuda_graphs}` for `--optim-state-offload` / `--layerwise-accum` /
  `--param-dtype bf16-sr` / `--cuda-graphs`; field names unchanged). Pure
  rename; defaults unchanged; the execution fingerprint reads `offload` and
  `graphs` through the new path. 33 → 30 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the
  shared-library export trio moved into `ExportOptions`
  (`opts.export.{shared_lib, emit_table, functions_out}` for `--shared-lib`,
  the export-table emitter decision and the `@export` C-header slot;
  `emit_export_table` → `emit_table`, `export_functions_out` →
  `functions_out`). Pure rename; defaults unchanged. 35 → 33 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the facts
  the CLI bridge forwards from semantic analysis moved into
  `AnalysisOptions` (`opts.analysis.{ownership_info, csha_configs,
  fused_ce_configs, fused_kl_ce_configs, pca_user_strategies}`: the
  per-function ownership metadata and the `@csha` / `@fused_lm_ce` /
  `@fused_kl_ce` / `@pca` decorator configs). Pure rename; defaults
  unchanged. 39 → 35 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the WRGA
  cluster moved into `WrgaOptions` (`opts.wrga.{inputs, fold_allocations,
  check}`: the decorator configs the CLI bridge forwards from nsl-semantic,
  `--wrga-fold-allocations`, and the `nsl check --wrga-analyze |
  --wrga-compare` override context). Pure rename; defaults unchanged.
  41 → 39 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the
  memory-planning knobs moved into `MemoryOptions` (`opts.memory.{vram_budget,
  report, transient_arena}` for `--vram-budget` / `--memory-report` /
  `--transient-arena`). Pure rename; defaults unchanged; the execution
  fingerprint reads `arena` through the new path. 43 → 41 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the training
  diagnostics moved into `DiagnosticsOptions` (`opts.diagnostics.{trace_ops,
  nan_analysis, debug_training, grad_integrity, training_reference}` for
  `--trace-ops` / `--nan-analysis` / `--debug-training` / `--grad-integrity`
  / `--training-reference`; field names unchanged). Pure rename; defaults
  unchanged. 47 → 43 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the fusion
  flags moved into `FusionOptions` (`opts.fusion.{disabled, report,
  rmsnorm_backward, wgrad_accum, wgrad_accum_from_bundle}` for
  `--disable-fusion` / `--fusion-report` / `--fuse-rmsnorm-backward` /
  `--fuse-wgrad-accum` and its bundle provenance). Pure rename; defaults
  unchanged; the execution fingerprint reads `fusion` / `fuse_rms` /
  `fuse_wgrad` through the new path and `--training-reference` clears the
  same three knobs. 51 → 47 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the
  autotune flags moved into `AutotuneOptions` (`opts.autotune.{disabled,
  fresh}` for `--no-autotune` / `--autotune-fresh`) and the weight-aware
  cluster into `WeightsOptions` (`opts.weights.{file, config, analysis,
  index_map}`: the `--weights` path, the M52 sparsity / dead-weight /
  constant-fold config, the `nsl check --weight-analysis` flag and the
  `@export` weight-index map). Pure rename; defaults unchanged.
  57 → 51 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the ZeRO
  knobs moved into `ZeroOptions` (`opts.zero.{stage, elementwise}`, for
  `--zero-stage` / `--zero-elementwise`). Defaults unchanged (off); the
  execution fingerprint reads both through the new path, and `Features` /
  `PlanFeatures` keep their own `zero_stage` / `zero_elementwise` copies.
  59 → 57 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the
  imported-model shape channel moved into `ImportedModelOptions`
  (`opts.imported_model.{field_dims, field_ranks, tensor_fields_without_dims,
  field_values}` — the dims/ranks/values of model fields declared in imported
  modules that the multi-file build and `ctor_fold` publish and
  `entry_points` merges under the entry module's collection). Pure rename;
  defaults unchanged (all empty). 62 → 59 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the Muon
  knobs moved into `MuonOptions` (`opts.muon.{batch_ns, resident_momentum,
  state_bf16}`, for `--muon-batch-ns` / `--muon-resident-momentum` /
  `--muon-state-dtype`). Defaults unchanged (all off); the execution
  fingerprint reads `batch_ns` / `resident_momentum` through the new path and
  `Features` keeps its own `muon_state_bf16` copy. 64 → 62 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the
  weight-streaming ladder moved into `WeightStreamOptions`
  (`opts.weight_stream.{enabled, arena, prefetch, async_writeback}`, for
  `--weight-stream` / `--stream-arena` / `--stream-prefetch` /
  `--stream-async-writeback`). Defaults unchanged (all off); the parameter
  plan's `PlanFeatures` keeps its own `weight_stream` flag. 67 → 64 flat
  fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the ten
  `calibration_*` fields moved into `CalibrationOptions`
  (`opts.calibration.{data, mode, samples, batch_size, timeout_secs, sidecar,
  retention, batch_seq, compile_bundle, grad_retention}`). Defaults are
  unchanged; `HarnessConfig` and the CLI `BuildArgs` keep their own
  `calibration_data` fields. 87 → 78 flat fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the dev-tools
  cluster moved into `DevToolsOptions`
  (`opts.dev_tools.{profile_kernels, manifest_output_path, profile_source_text,
  profile_source_file_name, health_monitor, health_flush_interval,
  inspect_enabled}`). Defaults unchanged (all off / `None`); `target_gpu` and
  `dtype` stay flat because they are shared beyond the profiler. 78 → 72 flat
  fields.
- `CompileOptions` decomposition continued (roadmap A5 step 3): the six
  `checkpoint_*` fields moved into `CheckpointOptions`
  (`opts.checkpoint.{blocks, selective, budget_mib, stride, compress,
  policies}`). Defaults unchanged; `AnalysisResult`, `ModuleData` and
  `WengertExtractor` keep their own `checkpoint_policies`; the CLI's
  training-reference override macro now takes a field path. 72 → 67 flat
  fields.

### Removed

<!-- Codebase audit (2026-12): what the calibration harness left in the runtime. -->
- **The runtime half of the calibration harness.** `nsl_calib_write_sidecar`, the four `nsl_calibration_*` functions, and the two file formats in `nsl_abi::wire` that only they used. Nothing has called them since the harness was removed. The `base64` dependency of `nsl-runtime` goes with them.

<!-- Codebase audit (2026-12): the runtime half. -->
- **Runtime functions that nothing could call: about 15,700 lines of `nsl-runtime` and 91 rows of the runtime ABI (702 to 611).**
  - Each was unreachable from all three callers a runtime function has: code the compiler emits, the C API, and the `nsl` binary. Their own unit tests were the only users.
  - Whole modules: the GPTQ quantizer and the round-to-nearest packer named AWQ, the KV-cache block quantizers, the elastic / fault-tolerance and sharded-data modules, the multimodal and `vmap` functions, the ring-attention simulation, the draft-tree and lookahead decoders, the request scheduler behind a serve block (a serve block answers one sequence at a time, as before), the runtime grammar stepper, and the backward-context slot table.
  - Also the tape's `Checkpoint` operation, the fused FP8 dequantize kernels, and the allocator's per-allocation op and tensor ids, which nothing set.
  - No NSL program and no C API symbol changes. A program that asked for one of these by decorator was already refused or warned, and still is; `@context_parallel` with a ring of 2 or more now says ring attention is not implemented instead of pointing at the simulation.
  - The code is in the history at `968e394`.
<!-- Base-language audit (2026-12-22): syntax the compiler never supported. -->
- **Syntax and decorators the compiler never supported are refused in the parser and the checker, and the code behind them is gone.**
  - Why: these were parsed, carried through the AST and partly checked. Most then had no effect, and a few failed later with an unrelated error.
  - Removed syntax:
    - type parameters. `fn id<T>` failed with "undefined type `T`". `struct Box<T>` worked for an int; a float stopped the code generator and a string printed as an address. `Box<int>` as an annotation never matched a `Box`;
    - `trait`, `pub` and `priv`, which had no effect;
    - union types `A | B`, which no value was assignable to, and struct patterns `let {x, y} = p`, which bound nothing;
    - `async fn`, `await` and `yield`. A call to an `async fn` ran to completion like any other call, and the other two never compiled;
    - `tokenizer` blocks. They were parsed, checked and dropped. `nsl.tokenize.tokenizer` and `bpe_train` are the tokenizer API, and `spec/07-tokenization.nsl.md` now documents those;
    - a name on a `train` or `distill` block, which was dropped without a word.
  - Refused decorators: `@fuse_graph`, `@no_fuse`, `@no_trace`, `@trace_breakpoint`, `@shape_assert`, `@perf_budget`, `@target`, `@shared`, `@shard`, `@grammar`, `@multimodal`. Generated code is the same without them, so removing the line is enough.
  - Block words (`model`, `train`, `kernel`, `dataset`, `serve` and the rest) are ordinary names outside a block header, and any keyword can follow a dot. `pass` is accepted as an empty body.
  - Two type annotations that were accepted and meant something else:
    - a misspelled dtype, as in `Tensor<[2], flaot>`, is an error. It matched every dtype, so the dtype checks were off for that tensor;
    - `_` in a shape matches any size. It was read as a size named `_`, so `Tensor<[_, _], f32>` refused a 2x3 tensor.
  - The lexer reads the source as bytes instead of building a list of characters first, and the parser does not clone tokens. Over the stdlib, examples and models, lexing went from 123 to 131 MiB/s (+6%) and parsing from 22.1 to 26.9 million tokens/s (+21%), medians of five interleaved rounds.
  - The lexer, parser and AST are 5,008 lines, down from 7,877.
  - All 492 `.nsl` files in the repository were checked by the old and the new compiler. Eight are newly refused: seven examples and a fuzz seed, each written to show a removed construct. Seven fixtures that use `pass` are newly accepted. No model, recipe or stdlib file changes.
<!-- Codebase audit (2026-12-22): kernel variants and BitNet code no compiled program could reach. -->
- **The CSHA pipelined kernels (Tier B.1 forward, Tier B.2 backward) and the BitNet code are gone. No compiled program could use either.** Everything is preserved at commit `968e394`.
  - CSHA Tier B.1 and B.2 were selected at fusion level 2 or higher. The compiler builds training kernels at level 1 only, because the Tier B.1 forward saves no activations for the backward. Removed: both emitters, their runtime pre-pass and launch paths, their shared-memory layouts, and their tests.
  - They were correct: Tier B.2 matched a CPU reference on an RTX 5070 Ti, and `docs/hardware/attention_backward_certification.md` keeps those rows. PCA Tier B, which skips tiles in packed sequences, is a different feature with a similar name. It is unchanged.
  - BitNet: the ternary kernels, their HuggingFace fixtures and two workflows. NSL source could name the `ternary` and `ternary_unpacked` types, but had no operation that produced one. The type names are gone with the code.
  - `nsl_flash_attention_csha_backward` takes 53 arguments instead of 54. Only compiled programs call it, and the kernels it launches at level 1 are byte-identical.
  - Also removed: the `csha_cycle19_probe` and `csha_cycle20_g163_probe` Cargo features, the `@paged_kv` + `@checkpoint` refusal that nothing could trigger, and the `nsl-test` crate, whose one used file moved to the tests that read it.
<!-- Codebase audit (2026-12): compiler code that no program, flag or decorator could reach. -->
- **Compiler code no program could reach: 31,000 lines of source and 9,000 of tests.** Preserved at commit `968e394`.
  - How it was found: the CLI and the compiler crates were compiled as one program with every `allow(dead_code)` removed, once for the CPU build and once with `cuda`, so rustc itself reported what nothing calls. Code used only by its own unit tests was removed with those tests.
  - The calibration harness (`nsl_codegen::calibration`, `compile_and_calibrate`), WGGO's gradient scorer, and the flags `--calibration-data`, `--calibrate`, `--calibration-samples`, `--calibration-batch-size`, `--calibration-timeout` and `--wggo-importance`. Every one of these flags was refused, or had only one value that worked. Every compile kept a second copy of the syntax tree for this harness; that copy is gone too.
  - The v1 forward attention emitter and its MMA/WGMMA variants (`flash_attention.rs`, 8,660 to 4,795 lines). Programs use the v2 emitter.
  - Grammar-constrained decoding, medusa, the hand-written MoE kernels, the multimodal and FP8 codegen modules, and the symbolic shape solver.
- **Six decorators are compile errors instead of being ignored.**
  - `@tree_mask` and `@paged_kv` on an attention kernel changed only the kernel's name. The kernel computed ordinary causal attention, so the result was wrong with no message. The tests did not catch it because they checked the unused v1 emitter.
  - `@paged_kv` on a model allocated a cache that nothing read.
  - `@grammar`, `@medusa`, `@multimodal` and `@wggo_target` configured the code removed above.
- **`nsl check` no longer warns about valid reshapes.** It printed `reshape may be invalid`, with no source location, for most reshapes with a named dimension. It now reports `reshape changes the number of elements: A to B`, at the call, and only when that is certain.
- **The `@deterministic` error no longer suggests an `rng: Rng` parameter.** NSL has no `Rng` type. It says to pass the random tensor in as an argument.

- **CEP.**
  - `cep_importance::{head_frobenius, weight_l1, score_head, score_ffn}`, `cep_slice::ffn_survivors_by_magnitude`, and the test `cep_g18_e2e_binary_claim`.
- **CFIE.**
  - CFIE rejection, prob-row, tree-mask verify and INT8/FP16 read kernels; the request ring; the `static_with_bump` layout; the cost model (`cfie_cost.rs`); nine `nsl_cfie_*` FFI functions.
  - `tests/m19_topk_test.nsl`, `tests/test_sampling.nsl` (replaced by `sampling_distribution_gate.rs`).
- **WGGO, CPDT and the CSHA planner.**
  - The `@wggo` decorator (was accepted and ignored); it is now a compile error pointing to `--wggo`.
  - Non-zero `@moe(aux_loss_coeff=…)` (was accepted and ignored); now a compile error.
- **WRGA adapters and `-w`.**
  - `crates/nsl-runtime/src/peft/` (`nsl_wrga_epilogue_fused_lora`, `nsl_wrga_epilogue_fused_ia3`, `nsl_wrga_result_free`): no caller.
  - The fused-site "no `x @ A` intermediate" check, which could not fire, and its test.
- **CCR checkpointing.**
  - `--checkpoint-compress fp16`.
  - `@checkpoint(policy="selective")`, and `@checkpoint` on models and model methods (now errors).
  - Arm E (`--checkpoint-stride auto`) of the 1B pipeline benchmark.
- **Quantization, KV compression and sparse tensors.**
  - The weight-aware CSR sparse matmul (`try_sparse_matmul`, `nsl_sparse_matmul`) and `NSL_M52C_SPARSE_MATMUL`.
  - `nsl_awq_pre_scale_weight`, `awq_quantize_with_scales`, the `awq4` quant-block lowering, `CodegenError::missing_scales`.
  - The `@kv_compress`/`@sparse` validators and the `@fp4_compute` extractor.
  - general sparse tensors (M50): the type, sparse codegen and planning, the COO/CSR/CSC/BSR runtime library, the SpMM/SpMV kernels and the `nsl_sparse_*` ABI rows. Preserved at tag `attic/sparse-tensors-2026-11`.
  - the AWQ calibration hook, `@quantize` model discovery, the AWQ snapshot test and its CI workflow, and `nsl_awq_write_sidecar`.
  - the H2O and sliding-window KV eviction managers and their FFI.
- **Accumulation (FASE), packing (PCA) and data loading.**
  - `nsl-codegen`: `fase_clip.rs`, `fase_memory.rs`, `pca_tileskip.rs`, `pca_segment::plan_kernel`, `pca_rope::plan`, `stmt_fase::emit_deferred_accumulate` / `emit_deferred_final_step`, the `SgdMomentum` plan variant, `UpdateRecipe::v_uses_approx`, and the training report's `memory` field.
- **Distillation and source AD.**
  - `crates/nsl-codegen/src/cpkd_spectral.rs` (no callers) and the build-report line that pointed at it.
  - The sigmoid-form GPU GELU kernels (`nsl_gelu_f32` as `x·σ(1.702x)`, `nsl_gelu_backward_srcad_f32`).
- **CSHA attention kernels.**
  - The `a4_grid_y_*` unit tests in `nsl-runtime`, which pinned the defective grid formula against a copy of itself.

- **The `@rope` decorator is refused.** It asked `@flash_attention` for
  in-kernel RoPE, but the feature was never wired.
  - **No tables.** Every launch site passed the kernel null cos/sin tables.
  - **Q only.** The non-CSHA kernel it selected rotates Q only, and it has
    no null guard.
  - **The effect.** A decorated function compiled, and its first launch would
    have read from address ~0. Nothing called one: the only user,
    `examples/m27_rope_gqa.nsl`, was a decorator-validation stub.
  - **Now.** `@rope` gets a typed refusal that stays an error under
    `--allow-unknown-decorators`. Codegen refuses it too, for a caller that
    skips the checker. The example is now `examples/m27_gqa.nsl`.
  - **What to do instead.** Apply RoPE to Q and K before the attention call,
    as `nsl.nn.gqa` does.

- **Unikernel deployment (M54)**, in the Phase 0.6 scope freeze. The code is
  preserved at tag `attic/scope-freeze-2026-10`. `nsl build --unikernel`
  parsed `--listen` and `--memory` into a configuration that was printed and
  never read: no build path emitted the boot stub, the linker script or an
  image. Removed: `nsl-codegen`'s `unikernel`/`unikernel_boot` modules,
  `nsl-runtime`'s `unikernel` module, the eight `nsl_unikernel_*` runtime ABI
  rows (692 → 684), `CompileOptions::unikernel_config`, and the three flags.
  Two registry entries had been misattributed: the pass registry listed
  `--memory` as a MemoryPlanner flag, and the activation allowlist called
  `--listen` a serve-mode selector. Both flags belonged only to the unikernel.
  They are removed with it. MemoryPlanner keeps `--memory-report`, and `nsl
  profile --memory` is a different flag that is unaffected.
- **AMDGPU/ROCm, Metal and WGSL/WebGPU kernel backends (M47)**, in the Phase
  0.6 scope freeze. The code is preserved at tag `attic/scope-freeze-2026-10`.
  None of the three printers was ever run on hardware. They had no
  control-flow support, and nothing could load what they printed, because the
  runtime loads only PTX. Removed: `backend_amdgpu.rs`, `backend_metal.rs`,
  `backend_wgsl.rs`, the `GpuTarget::{Rocm, Metal, WebGpu}` variants, the
  non-CUDA dispatch and control-flow refusal in `compiler/kernel.rs`, and the
  runtime `gpu_backend.rs` trait (no implementor, no user) with its `gpu`
  facade. KIR, the PTX printer, `FeatureSet` and the language-level
  `metal`/`rocm` device annotations stay. `--target` is now checked at parse
  time on `nsl build` and `nsl run`. Before, `GpuTarget::from_target_string`
  mapped any unknown string to CUDA, so after this removal `--target rocm`
  would have compiled CUDA kernels without an error. Accepted values are
  `cuda`, `sm_<N>`, `sm<N>`, `cuda_sm<N>`, `cpu` and `fpga`. The removed names
  (`rocm`/`amd`/`hip`, `metal`/`apple`/`mps`, `webgpu`/`wgsl`) are refused
  with the attic tag, and anything else is refused as unknown. `@target(...)`
  now accepts only `cuda`, and it names the tag when given a removed backend.
- **ZK inference circuits (M55)**, in the Phase 0.6 scope freeze. The code is
  preserved at tag `attic/scope-freeze-2026-10`. No model on the coder
  roadmap consumes a proof, and the `--zk-circuit` build ran a hand-copied
  compile pipeline (`compile_with_zk_info*`) that had already drifted from the
  normal one: it logged `--vram-budget` as "planner integration in progress"
  instead of running the planner or refusing. Removed: `nsl-codegen`'s `zk`
  module (circuit IR, lowering, witness generation, the folding and plonky3
  backends, about 9,600 lines), that pipeline, `ZkOptions` and
  `CompileOptions::zk`, the `nsl zk` subcommand (`stats`/`prove`/`verify`),
  the five `--zk-*` build flags, and the `@zk_proof`/`@zk_lookup` registry
  rows. Both decorators now get a typed refusal that names the tag. It stays
  an error under `--allow-unknown-decorators`, so a program that still
  carries one cannot build without its circuit unnoticed.
- **WCET analysis (M53)**, in the Phase 0.6 scope freeze. The code is
  preserved at tag `attic/scope-freeze-2026-10`. The analysis never read the
  function it certified. Every `@real_time` function was priced as the same
  fixed 1×512×512 matmul plus a 512-element ReLU. The certificate and the
  DO-178C report were built from that estimate. `--cpu` only printed an
  advisory line, and under the default `--wcet-target gpu`, `nsl build`
  always priced an A100, because it had no `--gpu`. A bound that does not
  describe the program is worse than no bound, and no model on the coder
  roadmap needs one. Removed: `nsl-codegen`'s `wcet` module,
  `Compiler::run_wcet_analysis` and its three call sites, `WcetOptions` and
  `CompileOptions::wcet`, the `--wcet`/`--wcet-cert`/`--wcet-target`/`--cpu`/
  `--do178c-report`/`--fpga-device` flags on `nsl build` and `nsl run`, the
  FPGA and CPU spec databases (`FpgaSpec`/`FPGA_DATABASE`/`find_fpga`,
  `CpuSpec`/`CPU_DATABASE`/`find_cpu`), and the `GpuSpec` fields only WCET
  read (`base_clock_mhz`, `sync_overhead_ns`, `occupancy_worst_case`,
  `empirical_p95_ratio`). `kernel_launch_overhead_ns` and
  `pcie_bandwidth_gbps` stay, because CFIE, CSLA and CCR read them. Also
  removed: `tests/test_wcet_{pass,fail}.nsl` and
  `examples/m53_safety_controller.nsl`. `@real_time` and `@wcet_budget` get
  the same typed refusal as the ZK decorators. `nsl run --gpu` stays: it
  picks the GPU for `--monitor`'s predicted-vs-actual profile, and its help
  text now says that. CEP's `wcet_us` roofline bound is unrelated and stays.
- **FPGA / Verilog backend (M57)**, in the Phase 0.6 scope freeze. The code is
  preserved at tag `attic/scope-freeze-2026-10`. Nothing it emitted ever ran
  on an FPGA: the gates stopped at Verilator simulation and Yosys synthesis of
  one fixed int8 MLP, and `nsl build --target fpga` only refused `kernel`
  blocks with a pointer to `nsl fpga-compile`. Removed: `nsl-codegen`'s `hir`
  module (the hardware IR), `backend_verilog`, `kernel_lower_fpga` and
  `fpga_error`, the `experimental::fpga` facade, `GpuTarget::Fpga`,
  `FPGA_TARGET_REDIRECT_MSG`, the `nsl fpga-compile` subcommand, the
  FPGA-only KIR ops (`KirOp::{Matmul, ElementwiseAdd, Relu}`, which only that
  lowering emitted; the PTX printer declared them unreachable), their codegen
  tests and 15 snapshots, and `nsl-test`'s FPGA harness (`fpga_harness`,
  `fixture`, `cpu_reference`, `stimuli`, the Verilator testbenches, the int8
  MLP fixtures and their generator binary, and four `fpga_mlp_*` tests). CI
  loses the `fpga` job and the `fpga-nightly` workflow. Dependency edges
  removed: `nsl-cli` → `nsl-test` (only `fpga-compile` read the fixture
  parser), `nsl-codegen` → `thiserror`, and `nsl-test` → `toml`, `thiserror`,
  `sha2`, `rand`, `rand_chacha` plus its `insta`/`tempfile` dev-dependencies.
  `--target fpga` is now refused with the attic tag, like the other removed
  backends. The `I8`/`I16` KIR types stay; the int8 KV-cache and
  dequantization kernels use `I8`. The name HIR is free for NSL V2.
- **Agents (M56)**, in the Phase 0.6 scope freeze. The code is preserved at
  tag `attic/scope-freeze-2026-10`. No model on the coder roadmap is a
  multi-agent pipeline, and the subsystem was a language change carried
  through every layer: a keyword, an AST node every exhaustive `StmtKind`
  match had to name, a parser, about 1,800 lines of action-port-graph checks
  that ran on every module, three agent-compile calls in each of seven
  codegen entry points, and a mailbox/scheduler/pool runtime whose seven
  `nsl_agent_*` FFI rows the codegen never called. Removed: `nsl-ast`'s and
  `nsl-parser`'s `agent` modules, `StmtKind::AgentDef` and the agent
  decorator hosts, `nsl-semantic`'s `agent` module (E0601-E0603,
  E0607-E0610), `Type::Agent` and `AgentFieldOwnership`, `nsl-codegen`'s
  `agent` module with `@pipeline_agent` lowering and the agent dispatch and
  field-access arms, `nsl-runtime`'s `agent` module, the seven ABI rows (the
  pinned count goes from 684 to 677), the `NOT_A_PASS` row, the eight
  `examples/m56_*.nsl` programs and the tests that covered them. `agent`
  stays a reserved word: an `agent` block is now one parse error that names
  the removal and the tag, and its body is skipped, rather than reparsing as
  an expression statement. `@pipeline_agent` and `@auto_device_transfer` get
  the same typed refusal as the other removed decorators, an error even
  under `--allow-unknown-decorators`. `--linear-types` (M38a), `@shared` and
  `nsl_tensor_to_device` stay; `nsl run --linear-types`, which M56 added,
  still turns on the ownership walker.

_v0.10.0 below is the whole of the 0.9 line's unreleased work
(2026-03-19 → 2026-09-06); from here releases are cut monthly (roadmap D5),
so this section stays short._

## [0.10.0] - 2026-09-06

The first tagged release since v0.9.0 — five and a half months of `main`.
Highlights, newest first, with the full record below: Milestone B (1B@2048
as a stable single-GPU workload) and its checkpoint/resume identity work
(items 4, 7, 8, 17 and 19); the production 50M/500M/1B pretraining
recipes and the v2 corpus; the Training Configuration Contract; SR-BF16,
the fused LM head, the transient arena and CUDA-graph composition; the
bf16 GEMM path (cuBLASLt, weight-cast cache) promoted to first-class
config; the optimization roadmap's Phase 0/1 hygiene — release profile,
cargo-deny/Dependabot, criterion benches, every `#[ignore]` with a reason,
typed and spanned `CodegenError` with no `process::exit` in the codegen
library, the `NSL_*` registry, Cranelift 0.135, edition 2024, the
workspace lints, frontend golden tests and fuzz targets, generated CLI,
env and stdlib references.

### Milestone B — 1B@2048 as a stable first-class single-GPU workload

- **Full training-state checkpoint/restart** (`train(checkpoint_save=…,
  checkpoint_every=N)` / `checkpoint_load=…`): θ as a normal `.nslm` plus an
  `NSLO` `.optim` sidecar carrying the AdamW m/v moments and the micro-batch
  step counter, written atomically (tmp + rename) at optimizer-step
  boundaries only. Resume restores all three and seeds the step counter, so
  bias correction, the scheduler, and the checkpoint cadence continue.
  `train_checkpoint_gate.rs` proves a resumed run is **byte-identical** to an
  uninterrupted control on CPU, pins the accumulation-boundary cadence, and
  pins the refusals (AdamW/Adam only, no `--zero-stage`, no CPDT moment
  precision, literal-only args, missing checkpoint aborts).
- **Dropout at statically-known p=0 is now elided in source AD** — and the
  1B model was silently training with REAL p=0.1 dropout: call sites pass
  `self._dropout_p.item()`, the extractor only understood literals, and its
  fallback default was 0.1. The resolver now follows the ctor-folded config
  scalar through the `.item()` passthrough; at 1B@2048 this removes the
  entire `dropout_f32` context (≈1.5 GB of force-saved outputs+masks at the
  microbatch-2 peak, window-multiplied) and corrects the semantics drift.
- **True peak attribution**: the caching allocator snapshots the per-context
  table at the moment the global peak is set (`Top contexts at peak` in
  NSL_MEMSTATS), alongside the existing per-surface at-global-peak
  decomposition. The live `Top contexts` table describes teardown residue,
  not the peak — the two now print side by side. bf16-sr widen views name
  themselves (`srbf16_widen_view`) instead of inheriting a stale kernel tag.
- **Weight-traffic accounting**: the streaming stack counts its own PCIe
  bytes (`h2d_bytes`/`d2h_bytes` appended to the `[weight-stream]` counters
  line), separable from dataloader/logits traffic in the global counters.
  `weight_stream_stat(kind)` (new builtin) exposes traffic, residency
  posture, and the capacity plan in-process; `NSL_WS_DECISION_JSON=<path>`
  banks the residency decision machine-readably at exit.
- **Canonical workload**: `models/coder1b/pretrain_1b2048.nsl` — microbatch
  2, seq 2048, accum 2, `--fuse-lm-head require`, periodic checkpoints, and
  in-program witness blocks (fused-CE launch counters, residency posture,
  at-peak surface decomposition). `models/benchmarks/endurance_1b.py` runs
  the milestone's exit criteria as assertions: fused-CE proven active
  (compile witness AND runtime launch counters), flat VRAM high-water over
  100+ optimizer steps, zero weight-stream traffic bytes, the recorded
  residency decision validated against the measured peak, a ≥3 GiB margin,
  and checkpoint/resume continuity — banking F32 and SR-BF16 trajectories.
- Removed the stale `@fused_lm_ce`-refused-under-`--layerwise-accum` claim
  from `pretrain_layerwise_fit.nsl` (annotated in place, dated).

### Measured — SR-BF16 at 1B@2048: streaming is gone; the fused LM head is what moves the ceiling

- **bf16-sr eliminates parameter streaming at 1B@2048 completely** — 0.5 MiB
  of H2D per step (the DataLoader's batch) against the streaming baseline's
  3,712 MiB. `[weight-stream] registered: 0`: `nsl_weight_stream_register`
  redirects to `srbf16_register` before the capacity policy is consulted, so
  the mirrors are device-resident bf16 and the 12,672 widen-uploads are
  device-to-device casts. **This is no longer a differentiator**, though —
  `layerwise_policy` (plain f32, same flags) also moves 0.5 MiB/step, because
  the residency policy pins all 144 parameters on this card.
- **Throughput is a dead heat**: 772.2 ms/step / 2,652 tok/s (bf16-sr) vs
  771.5 ms / 2,655 tok/s (f32 resident), 0.09% apart, inside the 5.8% spread
  of bf16-sr's own rounds.
- **The microbatch ceiling at seq 2048 is 1, for both arms** (both OOM at 2,
  4, 8 and 16). Each arm was probed alone — the "microbatch 1" in previous 1B
  matrices was `largest_fitting` falling back because `reference`/`optimized`
  OOM in the same cell, so no srbf16 ceiling had ever been measured. At the
  peak that decides fit: activations 10.41 GB (51%), f32 optimizer moments
  8.00 GB (39%), weights 2.20 GB (11%). **bf16-sr saves exactly 1.81 GB, and
  a microbatch costs ~10.4 GB of activations** — the rung is six times taller
  than the saving. At microbatch 2 the failing allocation is 768.0 MB for
  `matmul_f32`, which is `2 × 2048 × 49152 × 4`: the materialized CE logits
  tensor — exactly what a fused LM head removes.
- **Acting on that: microbatch 2 now runs.** `pretrain_layerwise_fit.nsl`'s
  header claims `@fused_lm_ce` is refused under `--layerwise-accum` "until
  its cast cache is tape-carried". That is **stale** — `csla_layerwise_gate`
  already asserts `fused-ce tape-carry: 1 slots` on layerwise arms, and no
  rule pairs them in `feature_rules.rs`. New arm `layerwise_srbf16_fusedce`
  composes `--fuse-lm-head require` with `--layerwise-accum` and
  `--param-dtype bf16-sr`; it compiles, fuses (witnessed: `1 slots`, where
  every other arm reads `0`), and **runs at microbatch 2**, where both arms
  measured there OOM. Peak allocated 28.94 GB of 31.39 GB usable, activations
  down 1.14 GB at microbatch 1, 2,695.6 tok/s, and 8,192 tokens per optimizer
  step instead of 4,096. Loss 11.20 -> 7.88 over 14 optimizer steps.
  `require` not `auto` deliberately: `auto` silently falls back to the
  composite path, which would have re-measured the unfused arm under a fused
  name.
- **Caveat on every throughput delta here.** `matrix_bench` interleaves arms
  *within one invocation*; `--arms` restricts a run to one arm, so these
  figures are cross-process, which is the confound interleaving exists to
  remove. Sub-few-percent deltas are "indistinguishable", not measurements.
  The capacity results do not depend on clocks.
- **MFU roofline corrected for every bf16-sr arm.** `--param-dtype bf16-sr`
  is a STORAGE dtype — the mirror is widened to f32 before the GEMM and these
  arms set no matmul env, so the GEMM runs TF32 (`[nsl-matmul] cuBLAS math
  mode: TF32 tensor cores`). They were quoted against the 200.3 TFLOPS bf16
  peak, understating MFU by 2.29x (1b@2048 read 9.1%; it is 20.7%). This also
  corrects the 500M `srbf16` row in MATRIX_2026_08_06.
  Full write-up in `models/benchmarks/SRBF16_1B_2026_08_08.md`.

### Fixed — bf16-sr's parameter surface was accounted as `activations`

- `alloc_managed` inherits the ambient allocation surface, and
  `srbf16_register` / `srbf16_upload` run from the register belt inside the
  step body where codegen has set `activations`; `sr_bf16.rs` set no tag of
  its own. bf16-sr's entire parameter surface — the authoritative mirrors and
  the widened f32 working views — therefore landed in the activation bucket,
  and the memory report read `weights 400 MB / activations 12.23 GB`, making
  bf16-sr look like it made activations **1.81 GB worse**. Both sites now tag
  `weights`, restored through a Drop guard because `alloc_managed` panics on
  OOM. Pure accounting: `Peak allocated` is 20.62 GB before and after, and the
  1.81 GB that moved puts activations at 10.41 GB against the f32 arm's
  10.42 GB. Pinned by a new gate,
  `srbf16_parameter_surface_is_accounted_as_weights_gpu`, which was verified
  to FAIL with the fix reverted (`other` 132,096 B vs `weights` 16,896 B) —
  it asserts on the surface table's `current` column, because the `peak`
  column includes the correctly-tagged initial f32 allocation and so passes
  either way.
- **Scope:** this covers the two `sr_bf16.rs` sites that hold theta (the
  authoritative mirror and its widened f32 working view). The batched SR
  optimizer's small device pointer/block tables
  (`cuda/mod.rs:4209-4215`, ~7 KB at k=144, allocated once and never freed)
  still inherit the ambient surface. Left alone deliberately: they are
  immaterial at every measured scale and wrapping them would mean touching a
  hot dispatch path for a rounding error in a diagnostic.

### Added — `residency_probe.py`, and `--arms` for `matrix_bench.py`

- `matrix_bench.py` cannot answer capacity questions: it kills each run after
  `--max-steps` (so no `atexit` reporter ever fires), its microbatch probe
  returns the largest batch fitting *every* arm in the cell, and it discards
  run stderr — where the per-surface attribution and the OOM diagnostic live.
  `residency_probe.py` runs a short token stream to completion with
  `NSL_WS_COUNTER=1` / `NSL_MEMSTATS=1`, samples per-PID VRAM while the run is
  in flight, and reports the at-global-peak surface table. It treats an OOM as
  a result, not a failure.
- **`matrix_bench.py`'s `peak_alloc_mb` / `peak_driver_mb` are step-boundary
  samples, not peaks.** `[gpu-mem]` prints after each step's transients are
  released, so at 1b@2048 they report 12,304 MB where the allocator's own
  high-water mark is 20.62 GB and nvidia-smi sees 23.6 GB — which is how
  "12.3 GB on a 32 GB card" coexisted with an OOM at microbatch 2. Both
  columns now carry the caveat in the harness docstring.
- `--arms` restricts every selected cell to the named arms, so the microbatch
  probe reports a ceiling for the arms under study. Restricted runs are tagged
  `arms_filter` in the JSON so they cannot be mistaken for the full matrix.

### Changed — weight streaming is now a capacity-aware DECISION (1B@2048: +18.6% tokens/s)

- **`--weight-stream` streamed unconditionally, and at 1B that cost ~16% of
  step time for under 1 GiB of memory.** Measured on this 32 GB card, same
  harness and cell as the 2026-08-06 matrix, at **identical flags** with the
  policy off vs on: 912.0 → **765.2 ms/step**, 2,246 → **2,676 tokens/s**,
  for **+935 MB** of peak device memory. Dropping `--weight-stream` entirely
  lands in the same place (768.9 ms, 20.8% MFU — the highest in the matrix),
  confirming the pinned path costs nothing over not streaming at all. The streaming stack was
  designed for a 16 GiB card where weights (3.9 GiB) + moments (7.7 GiB)
  left nothing for activations; on 32 GB it re-uploaded the whole parameter
  set every step — ~3.7 GiB/step of H2D — while ~18 GB of VRAM sat unused.
  Nothing noticed, because streaming was a consequence of the flag rather
  than a decision: there was no capacity model, no device query, and nowhere
  that "does it fit?" was asked. Full write-up and per-round data in
  `models/benchmarks/RESIDENCY_1B_2026_08_08.md`; the corresponding claim in
  MATRIX_2026_08_06 ("weight streaming's cost, and the reason it fits") is
  annotated in place as corrected.
- **The policy.** At registration every parameter is *already* device-
  resident, so streaming does not acquire memory — it frees θ and buys it
  back over PCIe every step. The decision is therefore
  `must_free = reserve − free_at_first_registration`: parameters stream, in
  registration order, only until that debt is paid, and every remaining one
  is **pinned resident** with no host mirror at all (so the run also stops
  paying pinned host memory for it) and with its upload/evict sites reduced
  to no-ops. `reserve` defaults to 50% of total VRAM — deliberately generous,
  since the activation peak is not modelled here and being wrong costs an
  OOM — and reproduces both known data points: everything pins on this 32 GB
  card, and on a 16 GiB card the debt exceeds all of θ so everything streams
  exactly as before. `NSL_WS_RESIDENT_RESERVE_MIB` overrides the reserve;
  `NSL_WS_RESIDENT=0` restores unconditional streaming.
- **Bit-exact by construction** — a host round trip is an exact copy, so this
  changes only *where* bytes live. Pinned parameters are also strictly better
  for pointer stability: their device address never moves, so `ptr_moves`
  stays 0 and the #397 view-of-θ hazard cannot arise for them. Gated by
  `weight_stream_residency_is_bit_exact_and_moves_no_bytes_gpu`, which runs
  the same binary and flags with only `NSL_WS_RESIDENT` differing and
  requires identical loss streams and `.nslm` bytes, zero uploads/evicts/
  writebacks, and a streaming control arm as the non-vacuity witness.
- **The arena pack paths needed the same treatment, and adversarial review
  found three defects there that no gate could see** (the residency gate did
  not pass `--stream-arena`, and the gates that do were pinned policy-off):
  `evict_pack_async` carried a second copy of the "resident but not
  arena-backed" abort with no pinned skip — a hard crash on the first async
  writeback under `--stream-async-writeback`; `await_pack` aborted when a
  pack was entirely pinned, since it acquires no slot while codegen still
  emits the await from compile-time info; and `upload_pack` charged the
  arena slot for ALL members while `evict_pack` released only the streamed
  ones, stranding one device + pinned-host buffer per upload of a
  partially-pinned pack — unbounded growth in exactly the new middle regime
  the policy introduces. All three are fixed and now covered by
  `weight_stream_residency_composes_with_arena_pack_paths_gpu`.
- Three hazards the pinned path introduced are refused rather than risked:
  `upload` of a pinned-but-evicted param aborts (it has no mirror, so the old
  code would have memcpy'd from null and filled θ with garbage); `evict_pack`
  skips pinned members *before* the check that treats "resident but not
  arena-backed" as a fatal grouping mismatch, which pinned params trip by
  construction; and the residency plan resets per train block so a second
  block re-decides against the VRAM free then. The four gates that test the
  streaming *machinery* pin `NSL_WS_RESIDENT=0`, so their transfer counts no
  longer depend on the host card's size.
- **Also measured, and it revises an earlier reading:** `--param-dtype
  bf16-sr` is ~1% *slower* than f32 at 1B once residency is equalised (2,639
  vs 2,663 tokens/s) — the first controlled comparison, same schedule, same
  accumulation, both resident. The 500M ladder's srbf16 win (405 → 239 ms)
  was the CSLA schedule, not the dtype, exactly as that document's own note
  said; its fp32/bf16 arms run `--source-ad` alone.

### Added — arena × CUDA graphs: the composition measured, gated, and one hole closed

- **`--transient-arena` composes with `--cuda-graphs` by construction, now
  proven and pinned.** The arena's allocator pin returns the same device
  pointer every step — exactly what the graph recorder's digest-stability
  streak needs — so no separate "offset feeding" mechanism was ever
  required. Measured on coder50m: the composed run is byte-identical to
  eager (loss stream + `.nslm`), reconciles 7240/7240 binds with **0
  misplaced** (the precondition for a captured graph never baking an
  op-local scratch address), and stabilizes capture one window earlier
  than graphs-alone (36 vs 35 replays). The canonical graph fixture shows
  no delta — its transients are exactly the classes arena admission
  refuses (forward-region, unsized, tape-escaping) — so the composition
  gate lives in `scripts/arena-parity.sh` (two new arms: capture
  non-vacuity, `mismatches=0`, replays ≥ graphs-alone, `0 misplaced`).
- **`NSL_ASYNC_ALLOC=1` now disables `--cuda-graphs` up front.**
  `cuMemAllocAsync` issues on the NULL stream with no taint hook, so an
  allocation inside a capture region would be recorded into the graph (or
  fail the capture) with nothing self-healing it — every other
  stream-touching primitive taints. Refused loudly at `enable()` (the
  `NSL_LEGACY_NULL_STREAM` shape); training continues eager
  (`cuda_graphs_refuse_async_alloc_env`).

### Added — SR-BF16 composes with elementwise ZeRO-3 (`--param-dtype bf16-sr --zero-stage 3 --zero-elementwise`)

- **The two memory features stack**: bf16 authoritative weights (2 bytes/elem)
  AND 1/ws elementwise sharding, so each rank persistently holds
  `numel/ws × 2` bytes per streamed param. The elementwise slice IS the bf16
  authoritative storage — carved by the same f32→bf16 cast as the mirror
  backend's register, widened to f32 at gather (collectives stay f32), and
  stepped in place by the same fused SR kernel with the counter base offset
  by `rank * shard`, which makes every element's dither identical to the
  single-rank baseline's at the same global index. **Validated bit-exact**:
  2-rank sim-gpu composed training equals single-rank plain SR — loss stream
  and saved `.nslm` bytes (`srbf16_elementwise_bit_exact_vs_plain_sr_gpu`),
  and the composed ws=1 lifecycle equals the mirror path bitwise at the unit
  level (`srbf16_elementwise_ws1_matches_the_mirror_path_bitwise`).
- **Everything else stays refused, loudly**: stages 1/2 (defense-in-depth —
  the layerwise chain refuses them first), tensor-granular stage 3 (the
  owner-gated update would leave non-owner slices un-stepped), and — new
  fail-closed arm — a streamed param whose numel does not divide the world
  size, which would silently fall back to the tensor-granular path and train
  without stochastic rounding. The plan refusal names the param and the
  arithmetic.
- The `[zero3] teardown:` line gains `sr_elem_params`/`sr_elem_steps`
  (label-anchored; appended fields), the composed step samples `NSL_SR_HIST`
  histograms like both mirror paths, θ-mutating callback writes follow plain
  SR's contract (dropped — the SR step is the only sanctioned θ writer), and
  the `[sr-bf16]` teardown line converts to single-write formatting (it can
  now print from multiple ranks).
### Fixed — the generated C header described an ABI the runtime does not have

**Regenerate `model.h` and recompile any C/C++ host that includes it.** The
runtime ABI has not changed and `NSL_ABI_VERSION` is unchanged (a version bump
would tell correct hosts to refuse an unchanged runtime, and tells a host with
a stale header nothing — see the note in `docs/abi/README.md`). What changed is
that the header now describes the ABI correctly. A host built against the old
header emitted wrong calls:

- `NslExportFn` declared its return value and both count parameters as
  `int32_t` against a runtime that has always taken and returned `int64_t`.
  Calls through it passed counts whose upper halves the callee reads as
  caller-undefined, and truncated the status.
- `@export` prototypes declared narrow scalar parameters (`uint8_t`,
  `int16_t`, …) against wrapper slots that are 64-bit — the same defect, on
  any `@export` taking a scalar that is not `i32`/`i64`/`f32`/`f64`. The
  header's spelling is now derived from the slot rather than mapped
  independently, so a widened parameter reads `int64_t /* NSL u8, widened to
  its ABI slot */`.
- `nsl_model_destroy` was declared `void`; it returns `int64_t`.
- The convenience inlines are renamed `nsl_model_forward`/`_backward`/
  `_forward_with_saves` → **`nsl_export_forward`/`_backward`/
  `_forward_with_saves`**. The old names shadowed real runtime symbols with
  different signatures — `nsl_model_backward` takes a `GradContext*` — so a
  host calling them bound to a file-local inline instead of the library
  symbol. Hosts using these helpers must rename their call sites.
- `nsl_get_last_error` / `nsl_clear_error` are now declared (the error
  contract already told hosts to call them), with the borrowed, thread-local
  lifetime of the returned string stated; and the `NslTensorDesc` dtype
  comment lists all ten accepted tags instead of six.

`crates/nsl-codegen/tests/c_header_agreement.rs` now cross-checks every
generated prototype against the runtime externs and the wrapper signatures
codegen actually builds, so this class fails CI instead of shipping.
### Changed — item 17 phase 3a: packing metadata becomes dataflow on the fused-AD path

- **The `@flash_attention` reads inside a train block no longer consult the
  `PACKING_METADATA` thread-local.** The stash `def_var`s the
  `(segment_ids, doc_starts)` device pointers into function-local Cranelift
  variables per micro-batch, and the wengert-lowered forward claim and csha
  backward read those — so the CSLA window-backward's re-stash now feeds
  per-iteration dataflow instead of compensating for a global that survives
  loop iterations, and a read can no longer see a stale batch's (freed)
  pointers on that path. The variables are cleared on every train-block
  exit path (they belong to that function; a later block or grad block gets
  the getter fallback). The thread-local, its setter, and both getters stay
  for the model-METHOD readers (`expr/advanced.rs`) — a different Cranelift
  function that needs phase 3b's ABI decision (hidden param vs opaque
  handle) documented in `docs/architecture/compiler-state.md`.

- **An ~8.5% measured step-time win no longer depends on hand-editing model
  source.** The CFTP fused linear-CE kernel required a `@fused_lm_ce`
  decorator carrying four numbers the compiler already knows; no shipped
  pretraining script had one. `--fuse-lm-head {off,auto,require}` infers the
  chain and the numbers: `vocab/hidden` from the head weight's derivable dims,
  `batch/seq` from a **unanimous-or-nothing DataLoader scan** that refuses
  `drop_last=false`, non-literal shapes, or disagreeing loaders — the row
  count is baked into PTX, so a short batch would read out of bounds and the
  scan treats "cannot prove" as "do not fuse". `require` turns the decline
  into a compile error; `--pretrain-optimized` selects `auto`;
  `--training-reference` forces `off`; an explicit decorator (including
  `enabled=false`) always wins.
- **The house `logits.shape` idiom is folded to the proven `[B, S, V]`** so
  the shape read stops keeping the logits alive — without this the flag fires
  on zero shipped programs. Validated: inferred vs explicit decorator
  bit-identical over 195 deterministic steps; composite-vs-fused divergence
  3.7e-2 max-rel (the kernel's known numerics), fused arm bit-reproducible.
- Fixed en route: the multi-file build dropped `model_field_dims`/`ranks` on
  the floor for every imported model, which had silently disarmed the CFTP
  v10 rank guard for every real model since it landed.

### Added — `--fuse-lm-head`: the fused LM head joins the production profile

### Added — `--transient-arena` Stage 2B/2C: placed backward temporaries

- **Compile-time shape propagation that can actually cross a matmul.** Dims
  flow through the `[forward ; adjoint]` tape from semantic types,
  model-field initializers, constructor-argument folding (`ctor_fold.rs`:
  `randn([d_model, d_ff])` under `TransformerBlock(512, …)` — previously
  structurally underivable, which was ALL block weights), and the
  `--fuse-lm-head` loader proof for batch fields. A constant lattice folds
  `x.shape` reads, subscripts, integer arithmetic, and
  `int(self._n_heads.item())` config reads, so the attention stack's
  runtime-value reshapes resolve statically. coder50m: 1456 of 2159 tape
  values sized, where the numel-only Stage-2A bridge sized 1.
- **Admission models the runtime it actually runs against.** Beyond the
  Stage-1 rules (backward-only, sized, unsaved, non-escaping, non-aliasing,
  single-allocation elementwise), two rules exist because the bind/placement
  reconciliation caught the plan lying: an op whose input dies at it is
  refused (the FBIP arm mutates a dying uniquely-owned input IN PLACE — every
  admitted Sqrt/Neg leaked its bind through exactly that), and a binary
  without provably-equal shapes or with a view operand is refused (broadcast
  and non-contiguous routes allocate off the straight-line path).
- **Placement is sequential disjoint regions, deliberately not BFD
  time-sharing.** The shared-offset plan aliased payload ranges under the
  runtime layout (`payload = base + offset + REDZONE·(idx+1)`) — found by
  planned-vs-unplanned byte-bisection (`NSL_ARENA_SLOT_LIMIT`), losses
  diverging at step 1 from slot 8 on. Stable addresses are the point; the
  sequential cost on coder50m is 308 MiB.
- **The pin is size-exact, single-shot, and audited.** Armed before each
  admitted op, disarmed after; consumed only by an allocation of exactly the
  planned bytes — and the consult now sits in BOTH allocator entries
  (`try_alloc_managed` is the one elementwise outputs use; with the consult
  only in `alloc_managed`, all 7240 binds leaked). Teardown reconciles binds
  vs placements; `NSL_ARENA_CHECK=1` sweeps every 0xA5 red zone per step.
- **Validation (coder50m, 40 steps, `--deterministic --seed 4242`):** planned
  vs unplanned loss streams and 199 MB `.nslm` checkpoints byte-identical;
  7240/7240 binds placed; 0 guard failures; canary run clean. CUDA-graph
  offset feeding is deliberately NOT wired — that lands separately now that
  the byte-identity gate is green.

### Added — SR-BF16 certification instrumentation (item 7)

- `NSL_SR_HIST=1`: every fused SR step samples each mirrored parameter's
  bf16 mirror before/after the update and reports a `|Δθ|`
  binary-exponent histogram plus the **stalled rate** (bf16 bits unchanged —
  the empirical underflow measure under stochastic rounding) at teardown.
- `models/coder{500m,1b}/pretrain_srbf16_{cert,continue}.nsl` and a `1b`
  campaign scale; `srbf16_campaign.py` gains `--corpus` (slice a real token
  stream instead of the synthetic tiled block), `--tag` (parallel log
  namespaces), `--sr-hist`; `tools/build_byte_corpus.py` builds a 23M-token
  real corpus from the repo's own sources (byte-level, labeled as such).

### Fixed — the item-6 matrix silently dropped its layerwise-family arms

- The generated program hard-coded `grad_clip=1.0` (refused by
  `--layerwise-accum`) and never emitted `grad_accumulation>=2` (required by
  FASE-Deferred), so the 500M `srbf16` and both 1B `layerwise` arms failed to
  BUILD and vanished from the results without a trace. Arms now carry their
  own `accum`/`grad_clip`; tokens-per-step scales with accumulation;
  loss-divergence only compares config-matching arms. Also fixed: the
  admissions/dispositions capture scanned the RUNTIME stderr for
  COMPILE-time markers (every optimized-arm admission read false), and
  `REGION_RE` lacked `re.M` so region attribution parsed nothing.

- **The trace could say a pass was REACHED; it could not say whether anything
  happened.** "CSHA did not run" and "CSHA ran and found no attention chain it
  could fuse" were the same line, and only one of them is a bug. A flag that
  enables a pass which then declines produces a clean, plausible, wrong build
  exactly like a flag that enables a pass which never runs.

  `PassDisposition` — `Applied { rewrites }` / `Declined { reason }` /
  `AdvisoryOnly` — with a `DeclineReason` of five structural categories
  (`ModeOff`, `NoCandidates`, `PreconditionViolated`, `FeatureDisabled`,
  `BudgetInfeasible`) carrying `&'static str` detail. All eleven registered
  passes report at every exit, 36 sites. Under `NSL_PASS_TRACE=1`:

  ```text
  [pass-trace] 3 pass(es) ran: WGGO(OnWengert)@KernelPrepass -> FASE(PreExtraction)@TrainBlock -> CSHA(OnWengert)@TrainBlock
  [pass-trace] WGGO: applied, 3 rewrite(s)
  [pass-trace] FASE: applied, 2 rewrite(s)
  [pass-trace] CSHA: declined, no candidates - no attention boundary chain admitted a fused kernel
  ```

- **Disposition is recorded through a SECOND function that asserts a prior
  entry record.** `record` stays exactly as it was; `record_disposition`
  panics unless the pass is already in the trace. That is what makes
  disposition structurally presuppose invocation, so it can never quietly
  become a replacement for the entry instrumentation — the property the
  original module was built to protect.

- **`Applied { rewrites: 0 }` is not how "nothing happened" is spelled.** Zero
  is exactly what a hard-coded stub produces, so a pass that changed nothing
  reports a `Declined` with a reason instead. There is deliberately **no
  `Failed` variant**: no registered pass returns an error — the driver raises
  `CodegenError` — so it would have zero producers, which is the
  decorative-metadata defect `pass_registry.rs` deleted its `status` field to
  avoid.

- **FASE reports from the driver, not from inside the pass.** `stmt.rs`
  rewrites FASE's mode after `plan` returns (muon, `--layerwise-accum`), so a
  disposition recorded inside would be accurate about the pass and wrong about
  the build.

- `pass_registry_drift`'s static scan matched the literal
  `pass_trace::record("`, which `record_disposition(` does not contain — the
  new sites would have had strictly WEAKER coverage than the ones they extend.
  Extended to both spellings, with a subset assertion (every disposition name
  must be an entry name) and raised floors. `wgrad_fusion` stays out of the
  registry: it is invoked from the Cranelift lowerer rather than
  `compile_train_block` and already prints its own banner; its `NOT_A_PASS`
  reason now states that boundary instead of merely asserting it.

### Added — GPU kernel paths refuse a non-f32 tensor instead of misreading it

- **~45 wrappers in `cuda/mod.rs` size buffers at `n * 4`, publish dtype 1, and
  cast `t.data as *const f32` — while the dispatchers reaching them branched on
  `device > 0` alone.** Feed a bf16 or fp16 device tensor in and the kernel
  reads twice its allocation: not a fault, a plausible wrong answer, published
  as f32 and believed. Device-resident non-f32 tensors are not hypothetical —
  `nsl_tensor_to_device` carries any dtype outside {f64, f32} to the GPU
  verbatim, `nsl_tensor_zeros_like_dtype` allocates 2-byte device buffers,
  `nsl_tensor_zeros_f16_on` is emitted six times per CSHA fused backward, and
  `--checkpoint-compress bf16` publishes bf16 halves. Each is kept away from
  these kernels today only by a widen the compiler happens to emit.

- `assert_gpu_f32` at 68 call sites across 47 functions in `cuda/mod.rs`,
  plus 3 more in its callers. The two highest-reach
  are in `shape_ops`: `nsl_tensor_contiguous` and `nsl_tensor_slice` have
  dtype-correct CPU arms that were simply unreachable for a device tensor.
  Falling through to them is not an option — that arm allocates HOST memory, so
  a per-element copy would read a device address from the host.

- **A static drift gate keeps it from rotting.** It reads `cuda/mod.rs` as
  text, finds every function that sizes a buffer at 4 bytes per element or
  launches an `*_f32` kernel, and requires either a guard or an allowlist entry
  with a stated reason — checked in both directions, so a stale exemption fails
  too. It runs under `cargo test --lib` with no GPU, which means a new
  unguarded path reddens the ordinary CPU lane on the commit that introduces
  it rather than a day later in the nightly.

- `assert!`, never `debug_assert!` — CI ships release and there is no
  `[profile.release]` override. One consequence worth recording: an assert
  reached through a `pub extern "C"` frame **aborts** rather than panicking
  (`panic_cannot_unwind`, Rust >= 1.81), so `#[should_panic]` cannot observe
  any of these. The new `gpu_dtype_refusal` gate re-execs itself and checks the
  child's exit status and stderr, which also pins the operand name and the
  offending dtype tag rather than substring-matching a payload.

### Fixed — three GPU-cert lane defects that only running the lane could find

- **`tf32_is_faster_and_less_accurate_than_full_f32` took ONE timing sample per
  arm.** Run ~340 targets deep on a GPU saturated for the better part of an
  hour, both arms dilated ~5x (2.79 / 2.48 ms against the 0.583 / 0.365 ms
  reference) and the ratio fell under the 1.35x floor — while the error ratio
  stayed at 402x, which is proof TF32 *was* reaching cuBLAS. The same binary
  passed in isolation. Now best-of-3 INTERLEAVED: a stall can only make a
  sample slower, so the fastest sample measures the throughput ceiling the
  assertion is actually about, and alternating keeps a drifting clock off one
  arm. It does not weaken the gate — if the mode never reached cuBLAS the two
  arms would be the same code and no round would be fast. Verified green idle
  and under deliberate contention. The failure message now says to read the
  error ratio first, since that is what separates "timing" from "dispatch".

- **The self-hosted runner was never registered, and the script said it was.**
  `setup-gpu-runner.sh` aborted at `config.sh` under `set -e` and then printed
  "registered and running" unconditionally — which is why the box sat
  unregistered while the script reported success. It now verifies against the
  GitHub API before claiming anything, treats a linger failure as fatal
  (without it the 09:00 UTC schedule silently never fires), passes `--replace`
  and `curl --fail`, and stops truncating a hand-edited systemd unit on every
  run. The unit gained an explicit `PATH`: Actions steps are non-login shells
  that never source `~/.cargo/env`, and a missing `ptxas` makes `gpu-cert.sh`
  refuse outright rather than merely run slower.

- **A failing gate left no durable diagnostic.** Every log lived in a `mktemp`
  dir the EXIT trap deleted, so a red gate left three grep'd lines in an
  Actions log that expires long before the 90-day artifact — and a target whose
  `--ignored --list` failed to build produced silent mass-`NOTFOUND` with no
  error text anywhere. The lane now banks per-gate logs, the batch log, the
  listing stderr and a `run-metadata.tsv` recording tier, features and the
  timeout actually in force; the workflow copies the manifest, known-red list
  and long-arms table beside them, and tees the preflight.

- `ci/gpu-cert-long-arms.txt` raises the per-gate budget to 1800s for the three
  full-training targets, as `max(NSL_CERT_TIMEOUT, entry)` so a deliberately
  raised global is never shortened back. It is a separate file rather than a
  fifth manifest column because `--write-manifest` regenerates the manifest
  verbatim from a four-field scanner and `--check-inventory` diffs it
  byte-exactly — a fifth column would go permanently red and then be erased.
  The new GPU-free `--check-long-arms` validates the format and cross-checks
  every path against the manifest, so a test-file rename fails CI instead of
  silently reverting the gate to the default.

### Fixed — module-level fns now win every builtin dispatch arm; stale closure info cleared

- **~50 builtin dispatch arms carried no registry guard**, so a
  module-level user fn sharing the name silently misdispatched to the
  builtin: `fn sum(x: Tensor) -> float: return 42.0` printed the
  BUILTIN's sum (4.0), exit 0; `fn abs` likewise; `fn reduce_max` hit
  the builtin's arity check as a compile error (the gap documented in
  PR #435). One hoisted `registry.functions` check at the top of
  `compile_call` now routes to the registered fn before every arm —
  placed after the local-binding route (#435), the vmap rewrite, kernel
  dispatch, and the @fuse arm (whose fns live in the registry and must
  keep fusion precedence). The 37 per-arm guards remain (redundant but
  each arm stays correct in isolation).
- **The checker had the same by-name claiming bug internally**: its
  special-case typing for `sum`/`mean`/`reduce_max`/`gather`/`clamp`/
  `neg`/math builtins fired regardless of user declarations, so after
  the hoist a shadowed `sum(t)` was typed as the builtin (Tensor) while
  codegen called the user fn (Float) — a verifier error. The whole
  by-name special-case block in `check_call` now yields when the name
  resolves to a USER declaration (real `def_span`; builtins carry DUMMY
  spans). Checker and codegen now agree in both directions.
- The one stdlib name collision is `generate`: unimported, the CFIE
  serve arm still owns the name (pinned); imported, the user asked for
  the stdlib loop and it now actually runs (previously the arm
  intercepted and errored even with the import).
- **`closure_info` staleness (#435 review LOW)**: the map is
  compiler-global and symbol-keyed, so rebinding a captured-lambda name
  to a NON-capturing lambda left the stale capture count — the call
  site then read the bare function pointer as a closure struct (probed:
  silent death mid-program). VarDecl now clears the entry on any
  non-capturing rebind.
- Review fixes on the first cut, all gated: the closure_info CLEAR was
  itself a regression — the map is compiler-global and a nested fn body
  compiles mid-way through the outer body, so a nested non-capturing
  `let f = ...` deleted the OUTER function's live closure entry (the
  outer call then executed the closure struct as code). The FnDef arm
  now snapshots/restores closure_info around the nested compile, which
  also stops nested capture-counts leaking outward (pre-existing).
  Plain-Assign rebinds (`f = <lambda>`, no let) get the same
  transfer/clear as VarDecl (previously stale in both directions,
  pre-existing death). The checker's user-vs-builtin distinguisher is
  now an explicit `is_builtin` flag on SymbolInfo (only
  register_builtins sets it; user redeclaration sheds it) — the interim
  DUMMY-span heuristic mislabeled synthesized glob imports (train-block
  auto-imports carry DUMMY spans). The `cumsum` arm arity-checks
  instead of indexing args[1] (compiler panic → diagnosed refusal).
- **Deliberate behavior change**: shadowing a builtin name with a
  NON-Function value (`let sum = 5`) now makes calls of that name a
  compile error ("not callable") — Python semantics — instead of the
  silent fallback to the builtin. Pinned by a gate.
- Second review pass found the clear was still BLOCK-scope-blind: a
  dead if-arm's non-capturing rebind deleted the outer closure's entry
  (the post-arm call executed the closure struct as code — a
  regression over pre-audit behavior). `closure_info` now lives on
  FuncState (per-function by construction — the nested-fn snapshot is
  retired) with a per-scope undo log rolled back by
  `pop_fn_binding_scope`, mirroring the checker's block scoping the
  same way `live_fn_bindings` does.
- Third review pass: the FuncState move itself broke closure
  COMPOSITION — a lambda capturing a capturing closure and calling it
  died (deferred lambda bodies compile with a fresh FuncState, losing
  the definer's closure metadata). PendingLambda now records captured
  closures' capture counts and compile_lambda_body seeds its state
  from them.
- 12 new CPU gates in `builtin_shadow_dispatch.rs` (23 total).
  Mutation-proven in three directions: hoist off → exactly the 3
  module-fn shadow gates red; checker gating off → exactly the 2
  tensor-arg shadow gates red (verifier disagreement); closure clear
  off → exactly the rebind gate red.


### Fixed — container/field assignments no longer strand or dangle tensor temporaries

- **`d["k"] = t * 2.0` left the stored tensor in the statement-
  temporaries list** (PR #433 review LOW-2): the next statement's sweep
  freed it while the container still held the raw handle — dict reads
  cloned a freed tensor (bad-magic abort), list reads handed out the
  dangling pointer itself, struct/model field loads read freed memory,
  and the WRGA adapter side-table's free-on-overwrite became a double
  free. `compile_assign`'s Ident arm has always ended with the
  ownership-transfer + drain pair; the Subscript arms (dict/list set,
  tensor multi-dim set) and every MemberAccess store path had neither.
- All five store paths now share one exit
  (`assign_container_store_tail`): `free_tensor_temporaries` with the
  just-stored value as `keep` — the drain removes the handle from the
  sweep's reach without freeing it, which IS the ownership transfer
  into the container (per the dict_lifetime.rs borrow-store convention
  nothing retains: no machinery ever releases a container-stored
  borrow). Sub-expression temporaries (`d["k"] = t * 2.0 + 1.0` leaves
  the inner product) are freed at the statement — previously they
  straddled into any region that frees the list without draining it,
  and the train-block step loop freed such a straddler once per step:
  double free at step 2, the review's original scenario.
- The review's residual pass found the SAME class in two adjacent
  arms, both fixed here: **dict/list LITERALS stored owned-temp
  elements raw** while the VarDecl statement-end sweep freed them —
  `let d = {"a": t * 2.0}` then reading `d["a"]` SILENTLY returned the
  reused header of the next allocation (printed 2 instead of 8; list
  reads aborted on bad magic). Owned elements now transfer into the
  container (consume-only — no retain for borrows, since nothing ever
  frees container-held values, unlike the tuple literal's convention).
  And **destructuring `let (a, b) = ...` arms had no statement-end
  drain** — a sub-expression temp straddled into the train step loop
  exactly like the assign case (double free at step 2, runtime-
  confirmed); both destructure arms now drain with the destructured
  value kept.
- 10 CPU gates in `assign_temp_drain_gate.rs`: dict, list, and
  struct-field stores of owned temps surviving later sweeps; the
  sub-expression straddler crossing a real 2-epoch train block; a
  borrow-store + source-variable-liveness pin; an int-list pin.
  Mutation-proven in both directions: drain removed → exactly the 4
  defect gates red (delayed-sweep use-after-free); keep dropped →
  exactly the 4 defect gates red (immediate-free direction), pins
  green both times.

### Fixed — indirect calls no longer miscompile float arguments, returns, or captures

- **`(|v: float| v * 2.0)(3.0)` returned 4** — silent wrong values,
  exit 0 (bugs.md 2026-07-29). `compile_lambda` hardcoded every
  parameter to I64 in the lambda's compiled signature while
  `compile_indirect_call` builds the call-site signature from the
  checker's `Type::Function` (F64 for float): the caller passed the
  argument in an XMM register, the callee read an integer register, and
  the value-type-keyed int→float promotion in `compile_binary_op`
  laundered the garbage into a plausible float. Lambda signatures are
  now derived from the checker's Function type — the same source every
  call site lowers from. Int lambdas agreed by accident and are
  unchanged.
- **Float and bool captures had the mirror bug**: the lambda's
  signature declared capture params with the captured variable's real
  cl_type while the closure call site declares and loads every capture
  slot as I64. Capture slots are now raw I64 bit-patterns on BOTH
  sides — normalized at closure construction (floats bitcast, narrow
  ints widened) and restored at lambda entry.
- **`map()`/`filter()` refuse float-typed functions at compile time.**
  The runtime invokes the passed pointer as `extern "C" fn(i64) -> i64`
  (hof.rs) — a float parameter or return cannot survive that ABI and
  produced silent garbage (the lambda wrote XMM0; the runtime read
  RAX). Narrow-int returns (int8/16/32) are refused too (undefined
  upper register bits). Int-typed functions work unchanged.
- **`filter()` with a bool predicate kept garbage-dependent elements**
  (pre-existing): a bool return lowers to I8 — only the low byte of the
  return register is defined — but `nsl_filter` compared the full i64
  against 0, seeing stale upper bits. `nsl_map`/`nsl_filter` now take a
  codegen-supplied `ret_is_bool` flag and mask to the defined byte.
- Two review follow-ups folded in: indirect call sites now COERCE
  checker-legal numeric widenings to the declared param type (`f(3)` on
  `(float) -> float` previously reached the Cranelift verifier as an
  i64-vs-f64 arg mismatch — an ICE with a raw dump), and map()/filter()
  refuse UNANNOTATED lambda params (Unknown-typed bodies lowered through
  tensor ops and aborted at runtime; refusing is strictly an upgrade).
- 16 CPU gates in `lambda_float_abi.rs`: the two bugs.md repros, float
  through a fn-typed parameter, mixed float/int params, float + bool +
  int captures, the nested-fn float route, int map/filter regression
  pins, int→float widening (direct + via fn-typed param), and four
  compile-time refusals. Mutation-proven in six independent directions:
  param typing reverted → exactly the 5 float-param gates red; capture
  convention reverted → exactly the 2 non-I64 capture gates red;
  refusal guard off → exactly the 3 float-refusal gates red;
  ret_is_bool flag off → exactly the filter gate red; arg coercion
  off → exactly the 2 widening gates red; Unknown-param refusal off →
  exactly the unannotated-map gate red.

### Fixed — nested fns, lambdas, and fn-typed params now win builtin-name dispatch

- **A local binding holding a function value lost dispatch to any
  builtin arm sharing its name.** The registry guards from #429 cover
  module-level user fns, but nested `fn`s are removed from
  `registry.functions` right after their body compiles and lambdas
  never enter it — so a nested `fn topk` hit the BUILTIN arm while the
  checker had typed the user fn: a runtime magic-abort or a cranelift
  ICE depending on arity (the bugs.md 2026-07-28 `fn topk` shadow ICE).
  `compile_call` now routes any local binding whose checker type is
  `Type::Function` straight to `compile_indirect_call` before every
  builtin arm; non-Function locals (a tensor named `sum`) keep builtin
  dispatch unchanged.
- The guard's binding lookup is the new scope-aware `live_fn_bindings`
  map, NOT the flat `state.variables`: the flat map never unbinds, but
  the checker is block-scoped — the first cut trusted the flat map and
  the independent review runtime-confirmed four crash shapes where a
  call AFTER the shadowing arm exited (which the checker resolves to
  the builtin or module fn) rerouted into a dead function pointer.
  Every arm/body/match/block-expression lowering now pushes and pops a
  binding scope mirroring the checker.
- The review's residual-gap pass added grad-block bodies (runtime-
  confirmed crash: a post-grad-block builtin call rerouted into the
  grad body's dead nested fn) and both serve endpoint-body sites to the
  scoped lowerings; the pop-direction safety comment was also inverted
  and is now stated correctly (a MISSED pop is the dangerous direction —
  balance is load-bearing).
- Eight new CPU gates: nested fn, let-bound lambda, fn-typed parameter
  (each value-pinned; mutation-proven red with the route disabled) plus
  the reviewer's four post-scope repros — dead-arm nested fn, LIVE-arm
  nested fn, dead-arm lambda, dead-arm module-fn shadow (mutation-proven
  red with the scope pop disabled) — and the post-grad-block shape
  (mutation-proven red with the grad scope removed). Module-level arms
  WITHOUT a registry guard (e.g. `reduce_max`) remain a documented gap
  for the dispatch-arm audit.
- Discovered en route, filed in bugs.md, NOT fixed here: indirect calls
  MISCOMPILE float arguments (`(|v: float| v * 2.0)(3.0)` returns 4,
  silently) — pre-existing on the parent tree, int-typed indirect calls
  are correct; the new gates use int lambdas deliberately and say why.

### Fixed — while-condition temporaries no longer strand per evaluation

- **A while loop's condition stranded its tensor temporaries once per
  evaluation** (all but the final one): condition temps register below
  the loop-scope mark, and the only free site was the While statement's
  end-of-statement cleanup in the exit block — which frees exactly one
  evaluation's values (the final one, whose SSA results dominate the
  exit). `while sum(cumsum(g, -1)).item() * n > 0.0:` leaked 2 blocks
  per iteration. This was the deliberately-pinned exact-6 residual in
  `nested_arg_temporaries_gate` (documented as "needs a header/exit free
  placement", PR #430).
- Fix: `free_condition_temporaries` — the loop HEADER frees each
  evaluation's temps right after the branch scalar is computed and
  before the `brif`, and drains them from `tensor_temporaries` so the
  exit-block cleanup cannot double-free. The header re-executes before
  every body entry AND before the exit branch, so the final evaluation
  is freed exactly once too; entries below the snapshot (an outer
  statement's temps) stay listed and untouched. `while-let` routes
  through the same helper with the bound expression value excluded (it
  is read throughout the body — the exclusion is defensive today since
  top-level expression results are not tracked, and stated as such).
- Gate updated: the exact-6 pin is retired — zero strands at 4 AND 7
  evaluations (two counts so per-evaluation frees can't be faked by a
  constant offset), plus a new while-let shape (int-typed binding whose
  expression carries nested tensor temps; 4 stranded pre-fix) with loop
  value correctness pinned throughout.
### Added — AdamW parameter groups: `no_decay=[...]`

- `AdamW(weight_decay=λ)` in a `train` block applied λ to EVERY trainable
  parameter — RMSNorm gains and the tied embedding included — because the
  optimizer DSL had no parameter groups, so the conventional
  decay-the-matrices-only recipe could not be expressed. `no_decay=[...]` now
  names parameter ROLES to exempt, reusing the vocabulary `@param_role` and the
  mixed Muon/AdamW router already share: `"vector"`, `"embedding"`, `"head"`,
  `"hidden"`. `no_decay=["vector"]` is the usual norms-and-biases convention.
- **`"vector"` is resolved at STEP time from the tensor's real rank, not at
  compile time, and that is the load-bearing decision.** A model field only
  gets a statically-known rank when its initializer is a direct
  `zeros/ones/randn/rand/full/arange` call whose shape list is all integer
  literals (`extract_shape_from_tensor_init`). Real models fail that on both
  counts: `RMSNorm.weight = ones([dim])` passes an identifier, and
  `wq = randn([...]) * sqrt(...)` is a multiply. Measured on `models/coder50m`
  — 74 parameters classify as 1 `embedding` + 73 `hidden`, **zero** `vector`,
  with both RMSNorm gains in that `hidden` bucket. A static-only "exempt
  rank < 2" would have compiled, printed a plausible exemption table, and
  decayed every norm in the model anyway.
- Exemption is expressed as λ = 0, so it reuses each optimizer arm's EXISTING
  no-decay branch rather than adding arithmetic: the stdlib `adamw_step` /
  `muon_step` already guard `if weight_decay > 0.0`, the FASE update program
  already elides its `wd·θ` term when `wd == 0.0`, and the fused kernels
  already take `has_wd` as a launch parameter. A decayed parameter's numerics
  are therefore bit-identical to a run without the feature.
- The rule lives in ONE place, `nsl-runtime/src/optim_groups.rs`
  (`nsl_optim_param_wd`). Codegen calls it per parameter inside the optimizer
  loop and `nsl_fase_fused_adamw_step_multi` calls it while bucketing launches
  — two copies of an eligibility predicate that had to agree exactly is the bug
  pattern that module exists to avoid.
- The flat-grid fused AdamW kernel takes `neg_lr_wd`/`has_wd` as LAUNCH
  parameters, one value per grid, so λ is now part of `UpdateKey` alongside
  device and dtype. λ takes at most two distinct values, so this costs at most
  one extra launch and each parameter still gets bit-identical arithmetic to a
  scalar-λ launch at its own λ.
- Threaded through the FullBuffer per-param loop, both sub-arms of the unified
  WGGO mode-table dispatch, and the two Deferred `fase_emit_final_step` sites.
  The Deferred sites branch between two COMPILE-TIME recipes (the plan's, and a
  λ = 0 clone) rather than handing the emitter a runtime λ: each arm is then
  byte-identical to its pre-feature emission, and the exempt arm contains no
  decay arithmetic at all. Multiplying θ by a runtime zero would have been the
  smaller diff and is deliberately not used — the same file already documents
  that mul-by-0.0 is not a zeroing idiom here because it keeps NaN/Inf alive.
- Refused loudly, not silently ignored, where a single λ is hoisted out of the
  per-parameter loop: `--muon-batch-ns`, `--layerwise-accum`,
  `--optim-state-offload`, and the `@pipeline` train path.
- Everything about this is loud. Every run prints a `[wd-groups]` table naming
  the parameters it exempted; an unknown role name is a compile error; a scope
  that matches no parameter is a compile error that points at
  `no_decay=["vector"]`; and exempting every role a parameter can have refuses
  in favour of writing `weight_decay=0.0`.
- `crates/nsl-codegen/src/muon_roles.rs` is renamed `param_roles.rs`
  (`classify_muon_param_roles` -> `classify_param_roles`) — it now has two
  consumers, and the Muon-specific name would have implied weight-decay groups
  only work under Muon.
- Gates: `crates/nsl-cli/tests/weight_decay_groups_gate.rs` (12 tests). The two
  load-bearing ones are exact equivalences rather than "the numbers moved" — an
  all-rank-1 model under `no_decay=["vector"]` must be BIT-IDENTICAL to
  `weight_decay=0.0`, and an all-rank-2 model must be BIT-IDENTICAL to plain
  `weight_decay=λ` — each with an anti-vacuity assertion that λ affects the
  fixture at all. Plus `optim_groups` unit tests and two `UpdateKey` bucketing
  tests (λ splits launches; uniform λ stays one launch).

### Fixed — dispatch results classify from the ffi_ownership table without allowlist entries (ELTLS v2a)

- **A dispatch arm whose NSL-level name was missing from the
  hand-maintained owning-ref allowlist stranded its fresh result** in
  nested, receiver, and bare-statement position — the recurring leak
  class behind three separate hand-patch cycles (#423 sdpa, #424
  rmsnorm/dropout, #426 lt_scalar/multinomial). `reduce_max` and `clamp`
  were live instances: `reduce_max(x, 0, 0).item()` stranded one block
  per call.
- Root closure at the dispatch boundary: `compile_call_by_name` records
  its last non-void emission (the EFFECTIVE extern name — alias-resolved,
  so alias-path calls are covered — plus the result Value), and the
  `compile_expr` Call arm registers the dispatch result as Owned when it
  is provably that emission's fresh output: the emission counter must
  have advanced DURING the dispatch (stale records from earlier
  statements or function bodies cannot match) and the recorded Value
  must be identical to the value the arm returned. The nested tracker
  accepts the per-statement `dispatch_fresh` set as an owning signal, so
  any arm composing table-listed FFIs is tracked automatically — the
  allowlist is no longer the single point of drift.
- Deliberate refusals, documented in
  `register_dispatch_result_ownership`: nothing registers inside tape
  regions (the promote_to_tape_held retain balance stays byte-identical
  to pre-v2a); an arm's own ownership claim always wins; and the
  "thread `state` through all ~867 `compile_call_by_name` sites" v2
  sketch was REJECTED as unsound — machinery-managed emissions (clone,
  to_device in stmt.rs choreography) registered Owned would double-free
  inside train regions.
- Five new table classifications, each from a per-runtime freshness
  read: `nsl_tensor_reduce_to_shape` and `nsl_tensor_gelu_backward`
  (closing the drift-gate's STILL-UNCLASSIFIED note; the raw-call strand
  that note predicted turned out to be unreachable — the semantic
  checker refuses raw extern names, so these matter for machinery and
  future arms), plus `nsl_tensor_clamp`, `nsl_tensor_conv2d`,
  `nsl_tensor_maxpool2d` (live dispatch-arm terminals that stranded).
- The method table's `.to()` comment claimed "no refcount bump" — stale:
  `nsl_tensor_to_device` retains before returning the receiver on the
  same-device path (a counted reference). The static entry stays false
  (dtype-arg `.to()` forms route to unverified custom-dtype FFIs and
  model `.to()` returns the model); the dynamic path classifies the
  device-transfer form from the FFI actually emitted, fixing the
  pre-existing `.to()` receiver-position strand as a side effect.
- Gates (`dispatch_ownership_gate.rs`, both GPU): unallowlisted
  dispatch results leave live_blocks == 0 at two round counts with
  exact bound-vs-nested value parity (mutation-proven red at exactly
  (6, 18) — 3 strands/round — with the wrapper disabled, and again with
  only the tracking half disabled); an identity-shaped dispatch fixture
  pins that `copy_data` never steals a live binding (defensive — no
  current arm has the full dangerous shape, stated plainly in the gate
  header).

### Fixed — the three ownership authorities are now drift-gated against each other

- The ownership campaign's recurring bug class was silent divergence
  between the owning-ref Ident ALLOWLIST, the FFI ownership TABLE
  (`ffi_ownership.rs`), and the runtime's actual extern inventory: three
  leak cycles came from allowlist omissions, the allowlist carried a dead
  `"slice"` entry, and the table carried a documented-wrong
  `nsl_tensor_slice` borrow plus TWELVE entries naming FFIs that do not
  exist (`nsl_tensor_concat` vs the real `nsl_tensor_cat`,
  `nsl_tensor_tanh` vs `nsl_tensor_tanh_act`, `nsl_tensor_log_softmax`
  vs `nsl_tensor_logsoftmax`, `nsl_tensor_max` vs
  `nsl_tensor_reduce_max`, and eight keys with no counterpart at all —
  min/argmin/permute/scatter/view/broadcast_to/sum_to_scalar/
  mean_to_scalar).
- New `ffi_ownership_drift.rs` (3 CPU gates, each mutation-proven red):
  the allowlist parsed from source must equal the gate's classified map
  exactly; every mapped FFI must be in the table as OwnedNewResult; and
  every table key must name a real `pub extern "C"` fn.
- Table corrections: dead keys renamed to the real externs or removed
  (removal is behavior-neutral — absence takes the instrumented
  fallback); `nsl_tensor_slice` flipped to OwnedNewResult (the runtime
  allocates fresh on both paths — triple-re-verified across the
  #423/#426/#427 cycles, and the owning classification has been live on
  the method/free-fn paths with leak gates green throughout; the borrow
  misfile governed only the two `register_ffi_result_ownership` sites,
  where it under-freed); the Ident-allowlist family added with the
  verifications those PRs recorded; `nsl_tensor_topk` classified
  NotATensor (dict handle — `dict_lifetime.rs` owns its lifecycle).
- The generic-dispatch `tensor_unary_runtime_alias` fallback mapped
  `tanh` to the nonexistent bare spelling — an "undefined function"
  error instead of a fallback; corrected to `nsl_tensor_tanh_act`.
- Full emission-site registration (threading `state` through
  `compile_call_by_name` so the table becomes the single runtime
  authority) is the queued v2; these bindings close the drift class
  first.

### Fixed — nested builtin arguments no longer strand their results

- **A builtin call nested as another builtin's argument stranded its
  fresh output** — `sum(cumsum(g, -1))` leaked the inner cumsum result 1
  block per call (device-independent) while the bound spelling was
  clean. 184 argument-compilation sites across `compile_call`'s dispatch
  arms used `compile_expr`, which never registers a nested call's result
  as a statement temporary; all now use `compile_nested_expr`, whose
  tracking predicate registers exactly fresh-owning tensor results
  (idents, literals, and non-tensor arguments are untouched — the
  tracking fires only for `expr_call_returns_owning_ref` + tensor-typed
  results, so string/path/int arms are no-ops by construction).
- Gate `nested_arg_temporaries_gate.rs` pins the sampling + norm +
  reduction families incl. a double-nested shape at zero per-round
  strand (red-proven at exactly 6/round pre-fix) with bound-vs-nested
  VALUE parity folded in. Method-form receiver chains were already
  tracked (PR #423); method-form ARGUMENTS stay as-is (lists/ints
  today).
- **A pre-existing loop-scope ICE became trivially reachable and is
  fixed** (review HIGH): temps registered while compiling a WHILE
  condition / FOR iterable predate the loop-scope mark, and
  `free_tensor_temporaries`' whole-list drain stole them — leaving the
  exit cleanup's `[scope_start..]` slice out of bounds, a COMPILE-TIME
  panic (`while sum(cumsum(g,-1)).item() ...` — also reproducible on
  main via method-form conditions). The drain now takes only entries
  above the innermost scope mark, and both loop-exit slices clamp
  defensively. Residuals pinned by the new loop-condition gate: a
  for-iterable evaluates once and sweeps clean; a while condition's
  per-evaluation temps still strand until condition temps get a
  header/exit free placement (queued).
- Sites deliberately NOT converted (differently-spelled or unsound to
  convert): module-alias/agent/`@fuse`/kv-cache/kernel-launch argument
  paths, DataLoader data/labels, the escape-gated generic-call path
  (converting it unconditionally would be unsound), and indirect/lambda
  calls (no escape info — a lambda can store the pointer). These keep
  their status-quo strands.

### Fixed — dict-lifetime follow-ups: loop-local dicts, load_safetensors, builtin shadowing

- **Loop-local dict bindings no longer strand per iteration** (the eltls
  clear twin for dicts). A dict `let` in the direct body of a top-level
  `for`/`while` joins the sweep plan's loop-rebind pool: the loop
  lowering zero-predeclares its slot, `compile_var_decl` frees the
  previous iteration's dict before each rebind, and the return sweep
  frees the last one. Measured 2 blocks/iteration → 0 across for/while/
  break/zero-iteration/script-scope shapes
  (`loop_local_dicts_are_cleared_per_rebind`); admission-off and
  clear-off mutations proven red (the latter at exactly the predicted
  4 = stranded-iterations count). A subscript read after the loop is a
  checker error, so the scan's outside-the-loop mention veto is
  unreachable belt-and-braces.
- **`load_safetensors` joins `FRESH_DICT_BUILTINS`** — a weights dict
  that is only subscript-read is now swept at exit (was 2 stranded GPU
  blocks in the new gate's shape, red-proven). The #427 review had
  verified the runtime side (fresh, solely-owned stores; reads clone);
  the entry waited for its gate per the fail-closed rule.
- **A user `fn` shadowing a sampling builtin no longer miscompiles.**
  The `topk`/`multinomial`/`manual_seed`/`argmax`/`cumsum`/`lt_scalar`
  dispatch arms claimed calls by name while the checker had resolved the
  user fn — a runtime magic-probe abort or a cranelift-frontend panic
  depending on signature shape (found by the #427 review). The arms now
  carry the `!registry.functions.contains_key` guard ~30 sibling arms
  already had, so the user definition wins, matching the checker
  (`builtin_shadow_dispatch.rs`, CPU-runnable).

### Fixed — dict locals no longer strand their stored tensors (aggregate-lifetime gap)

- **A `Dict<Str, Tensor>` local was never freed outside DataLoader
  lowerings** — `let r = topk(scaled, k)` stranded the dict plus both
  stored tensors on every call: 2 VRAM blocks per call once the sampling
  FFIs gained GPU support, and CPU heap before that (CPU sweep proven by
  trace: exactly +2 tensor destroys per call on the minimal fixture; the
  large `topk(x, 1M)`-loop fixture's remaining RSS growth is
  allocator-level retention of transients — identical with the fix
  reverted, no handle strand: destroys ≥ creations per iteration). The dict OWNS its
  stored tensors outright (`nsl_dict_set_str` stores the raw handle;
  every subscript read CLONES), so nothing but the dict itself ever
  releases them.
- The return-local sweep now carries a `nsl_dict_free_tensor_values` pass
  armed by a conservative usage scan (`dict_lifetime.rs`): a dict local
  qualifies only when its single binding is a top-level `let` from a
  fresh-dict BUILTIN call (whitelist; today `topk`) and every other
  appearance is a subscript READ. Aliases (`let r2 = r`), subscript
  writes, ANY pattern re-binding of the name (loop patterns,
  comprehension generators, match arms), a locally-bound callee name, and
  opaque blocks all veto — the failure direction of a wrong admit is a
  double-free, so the scan only allows shapes it fully understands.
  Review proved that direction twice with runtime crashes on the first
  cut (a `[0 for r in ...]` generator shadowing the candidate's slot; a
  lambda returning its captured dict minting two "owning" candidates) —
  both are vetoed and pinned as gates now
  (`comprehension_generator_shadowing_vetoes_the_sweep`,
  `lambda_returned_dict_aliases_do_not_double_free`).
  `load_safetensors` also returns a fresh solely-owned tensor dict
  (reviewer-verified) but stays OFF the whitelist until it has its own
  gate. Probed: returning a dict
  from a user fn is structurally impossible today (checker "wrong type"),
  and passing one to a user fn dies in codegen — the two big escape shapes
  cannot occur.
- The whole stdlib sampling chain is now leak-free on GPU logits:
  `sample_top_k` + `sample_top_p` went from 4 stranded blocks per round to
  ZERO (`topk_dicts_no_longer_strand` ratchets the old 2-per-topk pin).
  New gate file `dict_local_lifetime_gate.rs` (5 gates) pins the allowed
  shape, the veto shapes (run-success asserts catch the double-free
  direction), and the loop-local status quo. Scan-disable and veto-removal
  mutations proven red.
- Loop-local dict bindings (`for ...: let r = topk(...)`) keep the
  pre-existing per-iteration strand — the eltls predeclare/clear twin for
  dicts is queued follow-up work; the real generation pattern (sampling
  helpers called per token) is function-wrapped and fully covered.

### Fixed — sampling builtins no longer segfault on GPU tensors

- **`topk` / `multinomial` / `argmax` / `cumsum` / `lt_scalar` accepted GPU
  tensors and dereferenced their device pointers on the host** — an
  immediate SIGSEGV. This is the entire tensor-input surface of
  `sampling.rs`, and it is exactly what `stdlib/nsl/inference/sampling.nsl`
  (`sample_greedy` / `sample_top_k` / `sample_top_p`) feeds with
  GPU-resident logits, so *every* sampling strategy crashed on a model
  living on the GPU. Reproduced on all five ops (RTX 5070 Ti, CUDA 13.3).
- Fixed with the established CPU-redirect idiom (`nsl_tensor_gather`'s
  non-dim-0 arm): GPU inputs are staged through the host and results are
  handed back on the input's device, tape paused across the redirect. The
  f32→f64→f32 round trip is value-exact; sampling tensors are vocab-sized,
  so the transfer cost is noise next to a forward pass.
- **`return multinomial(...)` / `return lt_scalar(...)` double-owned** —
  both were missing from the owning-ref allowlist (the `return rmsnorm`
  class), stranding one block per call from a user fn. Added with
  per-runtime verification; `topk` deliberately stays out (it returns a
  dict handle, not a tensor).
- New gate `sampling_device_gate.rs` (5 tests): per-primitive CPU/GPU exact
  parity, the stdlib chain end-to-end on GPU logits, redirect
  leak-cleanliness, the return-position double-own, and a pin on the
  PRE-EXISTING `topk` dict strand (below). Crash + double-own gates
  mutation-proven red against their reverted fixes.
- **Surfaced, pre-existing, now measured and pinned (not fixed here):**
  (a) `topk`'s result dict owns its `values`/`indices` tensors and no
  codegen path ever frees non-DataLoader dict locals — ~79 MB/call resident
  growth in a CPU `topk(x, 1M)` loop, 2 VRAM blocks/call on GPU (the
  aggregate-lifetime gap); (b) most builtin dispatch arms compile arguments
  with `compile_expr`, so a NESTED call's fresh result (`sum(cumsum(g,-1))`)
  never registers as a statement temporary and strands 1 block/call,
  device-independent (76 arms affected). Both are queued as their own
  items.

### Fixed — CPU tape-mode dropout no longer strands its mask; ref-trace completed

- The CPU tape-recording arm of `nsl_tensor_dropout` published its mask and
  then bumped it again before recording. The mask is TAPE-ONLY — no caller
  ever receives it — so the tape takes the publish reference itself and
  `release_tape_op_refs` frees it exactly once, the accounting the GPU arm
  has always used. The extra bump stranded one mask tensor per
  training-mode CPU dropout call (independent-review finding on 1def2b9f).
  Pinned by `cpu_tape_mode_dropout_mask_refcount_is_exactly_the_tapes`,
  which asserts the recorded mask's refcount is exactly the tape's one —
  red before the fix (rc=2), and rc=0 would flag the opposite
  (use-after-free) direction.
- `nsl_tensor_release` (decrement-without-free) now emits a
  `[tensor-trace] release` event under `NSL_DEBUG_MEM_TRACE=1`, closing the
  last unlogged refcount path (retain/release pairs were half-visible).
- Investigated, deliberately NOT changed: the review's declared-vs-inferred
  return-type divergence (a `-> Tensor` method whose return expression is
  indeterminate skips the callee-side retain). Two candidate reproducers
  produced correct values and balanced refcounts — the skip is symmetric
  (the same static type gates both the retain and the sweep), so no
  demonstrable defect exists to gate a change against, and adding
  retains/frees without a reproducer is how UAFs get shipped. Recorded as a
  watch item alongside the ffi_ownership dual-authority refactor.

### Fixed — Coder-50M pure-inference forward no longer leaks AT ALL (roadmap item 1 complete)

- **The remaining +33 blocks / +132 MB per forward is closed: per-call growth
  is now ZERO** (154 blocks / 216 MB at N=1 and N=3, RTX 5070 Ti). At the
  campaign's start a Coder-50M forward stranded +292 MB per call.
- **Root cause A — the Return-arm double-own, recurring:** a compiled
  function's Return arm conservatively retains any result it cannot prove
  owning. `return rmsnorm(...)` (RMSNorm) and `return dropout(...)` (GQA,
  SwiGLUFFN) hit that arm because the free-function builtins were missing
  from the owning-ref allowlist — the same bug previously fixed for
  `return scaled_dot_product_attention(...)`, one allowlist gap later. Each
  nested call stranded its fresh output: 4 blocks per TransformerBlock call
  (two RMSNorm outputs + two eval-`dropout` clones — eval dropout returns
  `nsl_tensor_clone`, which ALWAYS allocates), ×8 layers = 32 of the 33.
  Fixed by adding `rmsnorm`/`dropout`/`layernorm`/`bias_add`/`gather`/
  `embedding_lookup` to the allowlist, each verified against its runtime
  implementation on every path (the stdlib's complete set of
  return-position tensor builtins).
- **Root cause B — the Assign-arm double-own:** the Return handler had an
  Unknown→Owned upgrade via `expr_call_returns_owning_ref`; the ASSIGN
  handler did not, so `x = self.norm.forward(x)` (model-method results carry
  no ELTLS registration) conservatively retained and stranded one block per
  reassignment — the final-norm strand on every Coder-50M forward
  (`forward_core`'s post-loop `x = self.norm.forward(x)`). The Assign
  handler now carries the identical upgrade.
- **The GQA gate's former "1 block/call floor" was a misdiagnosis** — that
  block was GQA's double-owned `dropout` clone, not the caller-bound live
  result (top-level `let`s are swept at main's return). The ceiling is now
  0.0 and `the_gqa_residual_is_closed_exactly` pins exactly zero.
- **New composition gate**
  (`nested_model_composition_and_reassignment_do_not_strand_per_call`):
  the exact Coder-50M TransformerBlock/forward_core shape — nested
  model-method args and operands, builtin-returning callees, assign-in-loop
  and post-loop reassignment — asserts zero per-call growth. Mutation-proven
  red against both root causes independently (M6: Assign upgrade reverted;
  M7: rmsnorm/dropout entries removed — which also reddens the GQA gate).
- Diagnostics: `NSL_DEBUG_MEM_TRACE=1` now also prints `retain` and
  `deref-owner` events, completing the per-handle ref-history needed to find
  double-owns (this is how both root causes were isolated).

### Fixed — the GQA view-chain residual: Unknown-typed chain links no longer strand (roadmap item 1)

- **Root cause, two layers.** The semantic member table
  (`check_member_access`, nsl-semantic/src/checker/ops.rs) typed the results
  of `expand`, `contiguous`, `unsqueeze`, `select`, `slice` and `cumsum` as
  `Unknown` — only `reshape`/`transpose` were covered — so every LATER link
  of a method chain was Unknown-typed. Codegen ownership tracking
  (`track_owned_tensor_expr_result`) filters on the result type and the
  owned-temporary classifier required a proven-Tensor receiver, so each such
  anonymous link silently stranded its handle: per
  `expand(..).contiguous().reshape(..)` chain, the expand view pinned the
  source block (the RoPE output) and the contiguous materialisation stranded
  outright. `GroupedQueryAttention::forward` leaked 4 blocks (12 MB) per
  pure-inference call.
- **Fix layer 1 (root):** the six methods are now typed in the member table —
  `contiguous`/`cumsum` return the receiver's type (shape-preserving),
  `expand`/`unsqueeze`/`select`/`slice` return tensor-typed unknown-shape
  results, and `expand` gets its exact target shape at the call site the same
  way `reshape` does. Drift gate:
  `nsl-semantic/tests/tensor_method_result_typing.rs` (fails naming the
  method if any of them regresses to Unknown).
- **Fix layer 2 (backstop):** the codegen ownership filters accept
  indeterminate types exactly where the dispatcher already defaults to tensor
  dispatch — an Unknown-receiver method call classified by the same ownership
  table the dispatch uses, and an indeterminate RESULT type accepted only for
  table-owning tensor-method calls (never Ident-callee builtins or user fns,
  where an Unknown-typed value can be a scalar or list and freeing it as a
  tensor is memory corruption; a Cranelift I64 pointer-type guard backs this
  up). With layer 1 deliberately reverted, this layer alone still holds GQA
  at the 1-block floor — mutation-verified both ways.
- **Fix layer 3:** the free-function spellings (`contiguous(t)`,
  `unsqueeze(t,d)`, `tensor_slice(t,..)`, `stack(l,d)`, `tensor_cat(l,d)`,
  `cumsum(t,d)`, `argmax(t)`, `causal_mask(n)`) joined the Ident allowlist in
  `expr_result_is_owned_temporary`, each entry verified against its runtime
  implementation. (The entry first shipped as `"slice"`, which is dead — no
  free function of that name exists; review caught it and it is now the real
  spelling `tensor_slice`.) Measured before:
  `contiguous(x.transpose(0,1)).sum()` retained 2 blocks/call while the
  method spelling retained 1 — same runtime call, different books.
- **Review hardening (independent review of 734c548e):** the
  indeterminate-receiver arms now mirror the dispatcher's precedence — an
  indeterminate-typed Ident registered as a model-array or agent variable
  routes to compiled model/agent methods, so it is never classified by the
  tensor ownership table (`indeterminate_receiver_takes_tensor_dispatch`).
  Unguarded, a method sharing a table name (`fn mean(self) -> int`) would
  have its plain-I64 return freed as a tensor — memory corruption, not a
  leak. Mutation-tested reachability: today's checker types model-array loop
  vars concretely, so the model-array shape does not currently reach the
  unguarded arm; the live exposure is the M56 @pipeline_agent path (agent
  vars are Error-typed by design) and any future inference regression. CPU
  regression gate:
  `model_array_methods_with_tensor_table_names_are_not_freed_as_tensors`
  (doubles as the crash reproducer if inference ever de-types those
  receivers).
  The free-function gate now exercises every allowlist entry that yields a
  fresh GPU block (contiguous/tensor_slice/stack/tensor_cat) and documents
  why the other four cannot be observed by a GPU block gate (views pin
  already-live roots; cumsum/argmax/causal_mask are host-side — and
  device-blind, a pre-existing hazard noted for follow-up).
- **Measured (RTX 5070 Ti, CUDA 13.3):** GQA `[2,1024,512]` forward
  5 → **1 block/call** (the caller-bound result — the floor), 16 → 4 MB/call.
  Coder-50M `[2,1024]` pure-inference forward +65 → **+33 blocks/call**,
  +228 → **+132 MB/call**; N=3 reserved 2.10 → 1.99 GB. The remaining +33 is
  the separate nested-model-method-argument class (escape.rs's sound refusal
  for un-analysed callees), unchanged by this fix.
- **Gates:** `view_chain_leak_gate.rs` ceiling lowered 5.0 → 1.0;
  `the_residual_is_still_present_and_bounded` (which deliberately failed on
  improvement) replaced by `the_gqa_residual_is_closed_exactly`, pinning
  exactly one retained block per call in both directions — fewer than one
  means the bound result itself was freed, the use-after-free direction. New:
  `free_function_chain_links_do_not_strand_per_call` and
  `unknown_typed_receiver_chains_do_not_strand_per_call` (anti-vacuity via
  the compiler's "defaulting to tensor dispatch" warning and driver
  allocation counters). Every gate proven RED against its own layer's
  reverted fix before shipping.
- **Diagnostics:** `NSL_DEBUG_MEM_TRACE=1` now prints a `[tensor-trace] new`
  line at every tensor-handle publish (pointer, data, len, ndim, device,
  data-owner), pairing with the existing free trace so leaked handles can be
  diffed generation-accurately instead of by data-pointer heuristics.

### Fixed — RoPE configuration was dead config; attention output projection was not depth-scaled

- **`ROPE_THETA` never reached the model.** `models/coder1b` and
  `models/coder7b` both declared `ROPE_THETA = 500000.0` (and
  `MAX_SEQ_LEN = 2048`), but `stdlib/nsl/nn/gqa.nsl` hardcoded
  `RotaryEmbedding(head_dim, 1024, 10000.0)`. Every model in `models/`
  therefore trained at theta=10000 with a 1024-row rotary table regardless
  of what its config said — the "Llama-3 long-context readiness" the model
  comments claimed was not what ran. `GroupedQueryAttention` now takes
  `max_seq_len` and `rope_theta` explicitly and threads them through; the
  models pass their own constants. `coder500m` / `coder50m` / `coder-rl` /
  the muon benchmarks pass `(1024, 10000.0)`, which is what they were
  effectively using, so their numerics are unchanged.
- **Asymmetric residual depth-scaling.** `SwiGLUFFN.w_down` carried the
  GPT-2 `1/sqrt(2 * n_layers)` residual-stream scale but the attention
  output projection `wo` did not, so only half the contributions into the
  residual stream were damped. `GroupedQueryAttention` now takes `n_layers`
  and applies the same factor to `wo`. The models' FFN scale is now derived
  from `n_layers` too instead of a hand-written `sqrt(32.0)` / `sqrt(64.0)`
  literal per model.
- **RoPE cos/sin are cached instead of rebuilt per call.**
  `RotaryEmbedding` now precomputes cos/sin over the full
  `[max_seq_len, dim]` position grid at construction (`max_seq_len` was
  previously accepted and ignored) and `forward` gathers the first
  `seq_len` rows. The old path rebuilt `arange -> outer product -> cat ->
  cos/sin` on every call, twice per attention layer (Q and K) — 32 rebuilds
  per forward for a 16-layer model. Bit-exact with the old path (sum of
  squared differences == 0 over the shared prefix). The tables use `_`
  prefixes so they are excluded from the trainable parameter set — no
  gradients, no AdamW moments, no weight decay.
  - The gather is deliberate, not a slice: `PrimalOp::Slice` bakes its
    bounds in as compile-time constants, so a runtime `seq_len` cannot go
    through it, and neither `.slice()` nor `tensor_slice()` is reachable
    from the source-AD extractor at all (both fall back to tape AD).
    `embedding_lookup` takes runtime indices and is already a first-class
    source-AD op.
  - `forward_with_positions` (the packed path) still builds its table per
    call: its positions are per-token, and its op sequence is what
    `pca_rope` / the segment-masked flash kernel selection match on.
- **Packed entry points wired into the coder models.**
  `NSLCoder.forward_train_packed(input_ids, segment_ids, position_ids,
  training)` and `TransformerBlock.forward_packed(...)` route through the
  stdlib GQA's `forward_packed`, so a `DataLoader(..., packing=true)`
  stream gets document-masked attention and per-document RoPE position
  reset. The `pretrain_fase.nsl` demos stay on the unpacked path on
  purpose — their corpus is a single repeated token with no document
  boundaries — and the READMEs now say so.
- **New drift gate** `crates/nsl-cli/tests/model_config_drift.rs`: NSL
  `const`s are not in scope inside model field initializers and
  `[TransformerBlock; N_LAYERS]` does not parse, so every model restates
  its architecture as literals. The gate parses `config.nsl`, the
  `model.nsl` const block, and the literals actually passed to
  `TransformerBlock(...)` / `randn([V, D])`, and fails on any disagreement.
  It is anti-vacuous: a stdlib-GQA model missing from its coverage list
  fails the gate.
- **Documented, not fixed:** `AdamW(weight_decay=...)` in a `train` block
  is one scalar over all trainable parameters, RMSNorm gains and the tied
  embedding included — NSL's train-block optimizer DSL has no parameter
  groups, so the conventional decay-2-D-weights-only split cannot be
  expressed. The per-parameter classification a fix would need already
  exists in `crates/nsl-codegen/src/muon_roles.rs`. The `coder1b` /
  `coder7b` READMEs also now state the pretrain token budget against a
  compute-optimal reference (~15% and ~1.7% respectively) so their cert
  curves are not read as quality claims.

### Fixed — flip hardening: one shared math-mode resolution, and the two gates the flip broke

- The cuBLAS handle and the dispatch coupling each did their own lazy
  `resolve_math_mode()` env read at different first-use times, so a process
  mutating `NSL_MATMUL_TF32` between them silently landed in a mixed cell
  (e.g. TF32 handle + copy dispatch — the measured-slower configuration)
  with no numeric signature. Both now read one `OnceLock`; first reader
  wins, both consumers agree forever (review finding).
- The full lane caught two e2e gates broken by the flip, both the same
  shape: they compare two paths whose transposes sit at different call
  sites, so the coupled default put the compared paths on different kernel
  arms and the reduction-order delta crossed their tolerances
  (`muon_p1_gate` at 1.09e-6 vs 1e-6; the FASE-vs-plain checkpoint gate
  past 5e-3 after 32 AdamW steps). Both gates' subjects are not dispatch
  policy — the Muon primitive and optimizer windowing semantics — so both
  pin `NSL_MATMUL_TRANSPOSE_VIEWS=0` in their child runs, the same
  isolation move as the existing `NSL_FLASH_BWD_CPU` pin. Dispatch arms
  keep their own value gates.
- OP_T-under-Pedantic — the one env-reachable cell no value gate had ever
  touched — is now gated (`op_t_override_is_correct_under_pedantic`); the
  vacuity probe's expected math-mode signature is parent-declared so the
  pedantic parent can require the ABSENCE of TF32 drift. Stale
  "OFF BY DEFAULT" comments inside the shared dispatch predicate corrected.

### Changed — transposed views now reach cuBLAS as `OP_T` under TF32 (math-mode-coupled default)

- `NSL_MATMUL_TRANSPOSE_VIEWS` grew a per-math-mode default: **OP_T under
  TF32** (the shipped default), the materialising copy under FP32 cores and
  Pedantic. The literal `"1"`/`"0"` always win; any other value falls
  through to the coupling (same tri-state discipline as `NSL_MATMUL_TF32`).
- Flipped on two levels of measurement plus gates, per the process the
  reproducer commit demanded: the per-call grid (OP_T 0.65x/0.72x/0.46x
  under TF32) and a Coder-50M 20-forward loop — **63.4 → 56.6 ms
  end-to-end (1.12x)**, three paired runs, sgemm at parity, the whole win
  the vanished 96 MiB LM-head copy; plus the ~90 MB of peak memory that
  copy always cost. OP_T values under TF32 are gated by
  `matmul_dispatch_under_tf32` (path-witnessed).
- The coupling is a decision per **measured cell**, not a shape heuristic:
  FP32 cores keep the copy because OP_T measured 1.40x slower on the LM
  head in that cell; Pedantic keeps the copy because that cell is
  unmeasured and unmeasured cells keep the conservative arm.
- New behavior gates spawn children with all three matmul variables
  controlled: default-under-TF32 takes OP_T, default-under-f32/Pedantic
  materialises, and the env var beats the coupling in both directions.
  The under-TF32 suite gained an explicit copy-arm configuration, and its
  path witness now takes its expectation from the parent instead of
  re-deriving the resolution it is testing.

### Fixed — gpu-cert lane: `cpu-stub` class ends the permanent 2-NOTFOUND noise

- The gate-inventory scanner classified `#[cfg(not(feature = "cuda"))]`
  placeholder tests into RUN classes, but the lane builds WITH the cuda
  feature, which compiles those tests out of every binary it can run — a
  guaranteed, permanent NOTFOUND on every sweep
  (`wrga_b32_trigger_measurement_requires_cuda`,
  `fp8_dispatcher::cuda_feature_required`). The scanner now tracks the cfg
  through the attribute stack and files them as `cpu-stub`, a never-run
  class; the flag is cleared at the first non-attribute line so a cfg-gated
  item elsewhere in a file cannot demote a later, genuinely runnable gate.
- Regenerating the manifest also heals a red CI drift gate: the TF32 commit
  renamed two `matmul_tf32_mode` gates after its manifest regeneration, and
  the fp8 device-guard commit added five gates without one.

### Fixed — inventory-scanner review findings, pinned by committed probes

- The batch review probed `gpu-gate-inventory.awk` with synthetic files and
  found holes the in-tree stubs don't exercise: a one-line
  `#[ignore] #[cfg(not(feature = "cuda"))]` classified `gpu` (a permanent
  NOTFOUND back from the dead), the mirror order vanished from the
  inventory entirely, a block-comment line inside the attribute stack
  cleared the cfg flag, and spacing variants of the cfg escaped the
  anchored regex. All fixed; a block-comment state machine also stops the
  scanner from parsing `#[ignore]` prose inside `/* ... */` as gates.
- The probes are committed as `.rs-probe` fixtures with a 7-gate test
  (`gpu_gate_inventory_scanner`) — not inline strings, which the
  line-oriented scanner itself inventoried as phantom gates; not `.rs`
  files, which the inventory's `find` would walk.
- Known limit, documented in the scanner: `#[cfg(not(feature = "cuda"))]`
  on a `mod` of stubs is still defeated by the boundary rule (surfaces as a
  visible NOTFOUND, never silent coverage loss). No in-tree stub is
  mod-scoped; brace tracking waits until one is.
- The OP_T measurement children now strip `NSL_MATMUL_PEDANTIC`, which
  outranks `NSL_MATMUL_TF32` and would have silently measured pedantic math
  in all four grid cells under a pedantic-pinned shell.

### Added — dispatch-path correctness gates UNDER TF32

- Every pinned matmul suite documents the same gap: dispatch paths were
  gated at full f32 only, while TF32 — the shipped default — selects a
  different cuBLAS kernel family that could carry its own operand-mapping
  bug. `matmul_dispatch_under_tf32` closes it from fresh child processes
  (the math mode resolves once per process): transposed left/right/both,
  batch collapse, the tied-LM-head composite, and fused wgrad accumulation,
  each against an f64 CPU reference at 5e-3 relative (~5x TF32 drift,
  three orders below a mapping bug).
- Two anti-vacuity devices: a probe that requires a 256^3 product to drift
  MORE than full f32 ever would (so a math-mode resolver regression fails
  loudly instead of making the gates trivially green), and a path witness
  that counts `nsl_strided_copy_f32` launches — at small K the OP_T and
  copy arms produce bit-identical values, so values alone cannot prove
  which arm ran.
- `op_t_exemption_is_correct_under_tf32` is the named precondition for
  flipping the `NSL_MATMUL_TRANSPOSE_VIEWS` default, now that the
  reproducer below shows OP_T is faster under TF32.

### Added — committed reproducer for the OP_T-vs-copy measurement, which now flips under TF32

- `matmul_transposed_operand::the_op_t_tradeoff_is_remeasurable` (class
  `diagnostic`, manual-run) re-measures the grid behind the
  `NSL_MATMUL_TRANSPOSE_VIEWS` default from four fresh child processes —
  {copy+OP_N, OP_T} × {full f32, TF32} over the three documented shapes —
  with the clock-ramp discipline (1 s busy warmup per shape, drained
  per-call timing). Until now the default rode on a one-off hand
  measurement reconstructible only from prose.
- First run reproduced the documented f32 table (OP_T 1.40x slower on the
  LM head vs the recorded 1.51x) **and showed the premise inverts under
  the new TF32 default**: OP_T measured faster on every shape (0.65x /
  0.72x / 0.46x). The default stays OFF — OP_T has no correctness gates
  under TF32 yet, and a dispatch default should not move on one grid — but
  both doc sites now record that the "copy wins" table is a property of
  FP32-core math, and the flip is an open decision rather than an
  oversight.

### Changed — `@fp8_compute × --source-ad` joins the feature-composition registry

- The item-9 refusal is now a registered item-20 rule
  (`@fp8_compute` Conflicts `--source-ad`, enforced in `stmt.rs`), so the
  deleted-refusal and fragment gates defend it like every other composition.
  The refusal message now names `--source-ad` explicitly — required by the
  fragment-distinctiveness gate, and clearer for the user. The subprocess
  sweep cannot drive a source-level decorator from the command line, so the
  rule is covered by the source tier only.

### Fixed — fp8 host-path FFIs: GPU segfault and wrong tape gradients

- Every fp8 FFI (`nsl_fp8_cast`, `nsl_fp8_compute_scale`,
  `calibrate_gradient_scale`, `nsl_fp8_update_calibration`,
  `nsl_mxfp8_quantize`, `nsl_nvfp4_quantize`) walked `t.data` with
  `from_raw_parts` as host memory. Two live consequences:
  - **GPU segfault:** the tape-AD backward for `@fp8_compute` hands
    GPU-resident gradients straight into `calibrate_gradient_scale` and
    `nsl_fp8_cast`, so `@fp8_compute` + `--tape-ad` + GPU crashed at the
    first backward step — and since source AD refuses `@fp8_compute`, that
    was the only path. Reproduced as SIGSEGV by the new
    `fp8_gpu_device_guard` gates against the pre-fix code.
  - **Wrong CPU gradients:** the backward transposes `saved_a`/`saved_b` as
    zero-copy views, and the stride-blind cast read the shared storage flat
    while stamping fresh row-major strides onto the view's shape — turning
    the transpose into a reshape. `grad_A = G @ reshape(B)` instead of
    `G @ B^T`: misplaced operands, not reduced precision. Confirmed by
    mutation control (the new rectangular-shape tape gate fails against the
    old code with errors of order 1e0).
- Fix: a `stage_for_host_read` guard on every host-path FFI — D2H transfer
  for device tensors, `nsl_tensor_contiguous` for CPU views, loud refusal
  (abort with a named FFI) for dtypes outside {f32, f64}, which would read
  at the wrong element stride. Quantizer outputs are built on host and moved
  to the input's device, replacing the old behavior of stamping the input's
  device label onto a host allocation.
- `nsl_fp8_update_calibration` refuses a device-resident or non-{f32,f64}
  running-max state tensor instead of corrupting it through a host
  read-modify-write (no in-tree caller creates one).
- New gates: 3 CPU unit gates (view ordering for cast + block quantizer,
  end-to-end tape gradients on rectangular shapes) and 5 GPU gates
  (`fp8_gpu_device_guard`: cast/scale/backward/tape/block-quantizers vs the
  CPU run on identical values). The two load-bearing GPU gates joined the
  canary list (26 entries).
- Post-review hardening: the guard no longer trusts `is_contiguous()` for
  rank-1 tensors (it returns true regardless of strides, so a 1-D stride-0
  expand view would have flat-read past its buffer — gated by a new unit
  test with a mutation control); the tape backward now quantizes each
  operand ONCE instead of staging the gradient three times per matmul
  (five→three synchronous PCIe round-trips per step on GPU); the dtype
  refusal now fires for empty tensors on every FFI.

### Changed — TF32 is now the matmul default (`NSL_MATMUL_TF32=0` opts out)

- Every `cublasSgemm` NSL issues now runs on tensor cores with a 10-bit
  mantissa instead of FP32 CUDA cores. This is a numerics change for the whole
  stack, taken deliberately.
- **Measured at model scale, not extrapolated from a microbenchmark.** On a
  Coder-50M forward (RTX 5070 Ti, sm_120), steady state over the second half
  of a 20-forward loop:

  | | FP32 cores | TF32 | |
  |---|---|---|---|
  | sgemm | 33.3 ms | 21.4 ms | **1.55x** |
  | all kernels | 76.5 ms | 64.8 ms | **1.18x** |

  Three paired runs, spread under 5%. **The end-to-end win is ~15%, not 55%** —
  GEMM is only ~44% of kernel time at this size. The N=2048 microbenchmark says
  1.60x and agrees with the sgemm column; it says nothing about the model.
- A first attempt measuring ONE forward per configuration gave
  `{9.9, 9.7, 10.1, 25.3, 25.5}` against `{3.3, 24.1, 35.5, 3.6, 10.3}` — the
  same configuration swinging 10x, because the SM clock idles at 1515 MHz
  against a ~2900 boost and a single forward samples a different point on the
  ramp each run. Numbers from unlooped GPU runs are not evidence.
- Cost: ~13 bits of mantissa per product. Measured at N=2048, pedantic f32
  drifts 1.36e-6 and TF32 9.48e-4 — **698x**, bit-deterministic across runs.
- `NSL_MATMUL_TF32` is a tri-state: only the literal `"1"` and `"0"` are
  honoured and anything else falls through to the default, so a typo'd
  `NSL_MATMUL_TF32=true` cannot quietly change the arithmetic.
  `NSL_MATMUL_PEDANTIC=1` and the `strict-matmul` feature still win.
- **Known property of the dispatcher, now default-visible:** the naive PTX
  matmul kernels run on FP32 cores regardless of the cuBLAS math mode, so a
  product that falls off the cuBLAS path is computed at a different precision
  than the same product on it — `matmul_batch_collapse` measures 1.03e-3
  versus 9.75e-7 for the two arms. In practice nothing falls off: a kernel
  histogram of a 20-forward Coder-50M loop shows 758 `sgemm_cublas` + 212
  `sgemm_cublas_batched` and **zero** naive-matmul launches, because
  `nsl_tensor_matmul` materialises every non-expressible operand first.
- Gates: the operand-mapping suites (`matmul_batch_collapse`,
  `matmul_transposed_operand`) pin `NSL_MATMUL_TF32=0` rather than widening
  their tolerances. They exist to catch a crossed `lda`/`ldb` or an `OP_T` on
  the wrong operand, which produce errors of order 1e0 — full f32 keeps three
  orders of magnitude of headroom for free. `matmul_tf32_mode` asserts both
  halves from fresh child processes: the default IS TF32, and the opt-out
  restores f32.

### Removed — the M31 fusion-graph subsystem (4,200 lines that never ran)

- `epilogue_fusion.rs` (1237), `reduction_fusion.rs` (1573) and
  `fusion_graph.rs` (496) implemented matmul-epilogue fusion, map-into-reduction
  fusion, and DAG-level fusion planning. A `FusionGraph` was never constructed
  outside a `#[cfg(test)]` block or a test file, so **none of the three passes
  was reachable from any compilation**. Their only non-test references were to
  each other.
- `epilogue_fusion`'s PTX synthesiser was also wrong, not merely unused: it
  computed an indexed load (`add.u64 %rd6, %rd2, %rd5`) against an
  **un-indexed store** (`st.global.f32 [%rd4]`), so every thread would have
  written element 0. Nothing noticed because the kernel had never been
  assembled by ptxas, let alone launched; all ten of its tests were
  `.contains()` checks on the emitted string.
- Went with them: `csha_apply::apply_marks_to_graph` / `is_csha_fused` (CSHA's
  interface to the graph — the marks it applied had no reader), the two test
  files that existed solely to exercise the dead passes, and one snapshot.
  `FusionMark` and its producers stay: the fused-backward emitter consumes
  them directly.
- Also removed `fp8.rs`'s `compile_fp8_matmul` and both
  `emit_fp8_matmul_ptx{,_wgmma}` emitters (~365 lines). Both were already
  `#[allow(dead_code)]`, `compile_fp8_matmul` had no caller outside its own
  file, and the PTX targets `sm_90` — unloadable on this repo's sm_120
  hardware. Every test was a string `.contains()`.
- Docs corrected rather than deleted: `docs/wiki/Glossary.md` claimed `@fuse`
  works "via the epilogue fusion pass in `epilogue_fusion.rs`". It does not —
  `stmt.rs` validates the body and extracts its op chain for a fused launch at
  each call site. `docs/summaries/02-gpu-kernels-and-optimization.md` described
  all three passes as shipping features.

### Fixed — cuda-graph eager repair replayed a weight-grad gemm as a plain one

- `GpuOp::Sgemm` recorded no operand transposition and no wrapper identity.
  `sgemm_wgrad_accum` and the plain row-major path both fed one shared hook,
  while handing cuBLAS different mappings — `OP_N/OP_T` for the
  weight-gradient contraction versus `OP_N/OP_N` with the row-major swap.
- The unconditional half was **replay**: the dispatch branched on
  `batch == 1` alone, so a recorded wgrad op was reconstructed as a
  row-major gemm regardless of what else it carried. Wrong contraction,
  silently wrong gradients, no error.
- Equality and the digest could also collide, but only for two gemms sharing
  all three device pointers as well as `(m, n, k, alpha, beta)` — a much
  narrower precondition than the replay bug, and one an earlier draft of this
  entry overstated as "the same eight values compare equal". Corrected here.
- `GpuOp::Sgemm` gains `kind` (`RowMajor` / `WgradAccum`) plus `transa`/`transb`,
  in equality, in the digest, and in replay dispatch. Four unit gates in
  `graph_capture.rs` now pin that those three agree — the failure class being
  fixed is precisely "three places that must agree, and one didn't", and
  nothing had pinned it.

### Fixed — `--profile-kernels` reported every kernel as 0.0 ms

- `kernel_profile.json` gave `"dur": 0.0` and `"ts": 0.0` for every launch and
  `total_kernel_time_ms: 0.0`, on runs doing tens of milliseconds of real GPU
  work. Long-standing enough that a previous campaign attributed kernel cost
  by launch count and bytes moved instead.
- Root cause is `atexit` ordering. Handlers run LIFO. The profiler registered
  its flush from `nsl_kernel_profiler_start`, inside `nsl_args_init` — before
  the first kernel launch, so before the CUDA context exists, so before the
  driver registers its own teardown. LIFO ran the driver's teardown FIRST and
  the flush met a deinitialised driver. Reproduced deliberately: the flush
  then reports `744 of 744 timing queries FAILED (CUDA_ERROR_DEINITIALIZED)`.
  (The same hazard is already documented for the cuBLAS handle, leaked on
  purpose because destroying it post-teardown "produces spurious driver
  errors".) Registration moved to `ensure_event_pool_initialized`, which runs
  from `kernel_launch` after `ensure_context()`.
- Second defect, independent: `cu_event_elapsed_time` discarded its
  `CUresult`, and `cuEventElapsedTime_v2` leaves its out-param UNTOUCHED on
  failure — so a failed query became a 0.0 indistinguishable from a
  measurement. It now returns the status; the flush counts failures, prints a
  refusal naming the driver error, and stamps `timing_valid` /
  `timing_query_failures` into the JSON so a consumer can reject the file.
- Measured after the fix on the cuda-graph fixture: 412/412 durations
  non-zero, `total_kernel_time_ms: 52.26`, `timing_valid: true`.

### Fixed — `@fp8_compute` was silently ignored under source-to-source AD

- The decorator routes matmuls to `nsl_fp8_matmul_training` so the backward
  records a `TapeOp::Fp8MatMul` and applies the E5M2 round-trip. That routing
  lives in `expr/advanced.rs`, which source AD does not use: it inlines the
  method body into a Wengert list, and `wengert_lower.rs` lowers
  `PrimalOp::Matmul` to an unconditional `nsl_tensor_matmul`. Neither
  `source_ad.rs` nor `wengert_lower.rs` contains a single occurrence of "fp8".
- So a user who wrote the decorator and trained with `--source-ad` — the
  default, and the path every production model in this repo uses — got plain
  f32 with no error and no warning.
- The train/grad lowering now refuses, naming each offending
  `Model::method` and pointing at `--tape-ad`, where the decorator does take
  effect. Sub-model methods reached through `self.field` are covered, which is
  how every real model here is structured.

### Changed — dispatch narrowing in `gpu_matmul_f32` (documenting an item 9 side effect)

- The 2-D cuBLAS arm's condition changed from `total_batch == 1` to also
  requiring each operand be contiguous or an expressible transpose. A strided
  2-D operand that is neither now falls through to the naive `nsl_bmm_f32`
  kernel rather than cuBLAS. Not a live behaviour change — `nsl_tensor_matmul`
  is the sole caller and materialises every non-exempt operand first, and both
  kernels are stride-blind — but it removes a defence-in-depth property and
  went undocumented when it landed.

### Fixed — GPU matmul read non-f32 tensors as f32, two bytes for one

- `gpu_matmul_f32` never inspected `.dtype`: it sizes the output `* 4`,
  hardcodes the output dtype to f32, and casts `a.data as *const f32`. A bf16
  or f16 operand carries the same element COUNT in half the bytes, so it was
  read past the end of its allocation — returning plausible numbers rather
  than faulting. It now refuses, naming the dtypes. Mixed-precision GEMM
  dispatch is roadmap item 9 and remains unimplemented; saying so is the only
  honest option.
- Relatedly, `gpu_matmul_f32` returns 0 on a cuBLAS error with a comment
  saying that is "so callers can detect the failure". No caller ever did — the
  null propagated and the process died wherever it was next dereferenced.
  `nsl_tensor_matmul` now checks it, with the shapes still in scope.

### Added — `NSL_MATMUL_TRANSPOSE_VIEWS=1`: CUBLAS_OP_T for transposed operands (opt-in, and the default is faster)

- A 2-D transposed view can go to cuBLAS as `OP_T` instead of being copied.
  For the weight-tied LM head (`x @ embed.transpose(0,1)`,
  models/coder50m/model.nsl:80) the copy is 25,165,824 elements — 96 MiB per
  forward, through a kernel doing a software 64-bit div/rem per element. On a
  Coder-50M forward, `nsl_strided_copy_f32` was the most-launched kernel of
  all: 105 of 308 launches, 453 MB moved.
- **The obvious conclusion is wrong, and only measurement caught it.** That
  copy is not waste; it buys a much faster GEMM:

  | shape | `OP_T` | copy + `OP_N` | verdict |
  |---|---|---|---|
  | `[2048,512] @ [512,49152]` (LM head) | 5.92 ms | 1.04 + 2.89 = **3.93 ms** | OP_T **1.51x slower** |
  | `[2048,512] @ [512,4096]` | 0.344 ms | 0.351 ms | a wash |
  | `[512,512] @ [512,512]` | **0.023 ms** | 0.043 ms | OP_T 1.9x faster |

  End to end: 29 ms/forward with the copy, 33 ms without; peak GPU 2.10 GB
  versus 2.01 GB. So it trades ~90 MB of peak memory for ~4 ms per forward —
  useful when memory binds, a regression otherwise. Hence opt-in, and hence a
  gate asserting the default still materialises.
- Not defaulted on behind a shape heuristic: three data points is not a cost
  model, and this repo already shipped one of those (item 10's autotune DB
  ranked variants by a roofline estimate with no measurement behind it).

### Fixed — every transformer projection ran on a naive scalar PTX kernel, not cuBLAS

- `gpu_matmul_f32` dispatched to cuBLAS **only when `total_batch == 1`**;
  everything else launched `nsl_bmm_f32`, a 16x16 scalar-`fma.rn.f32` kernel.
  `total_batch` counts the OUTPUT batch dims, so `[B,S,C] @ [C,O]` — the shape
  of every transformer projection — had `total_batch = B` and took the naive
  arm, and nothing in codegen flattened it first. A `GroupedQueryAttention`
  forward profiled six `nsl_bmm_f32` launches and ZERO cuBLAS calls.
- Two dispatch paths added. `[..,m,k] @ [k,n]` with a batch-free B collapses to
  a single sgemm — a reinterpretation of A's existing buffer as
  `(batch*m) x k`, summing the same products in the same order. Genuinely
  batched products (in a transformer, QK^T and PV) go to
  `cublasGemmStridedBatchedEx` via a new row-major `sgemm_batched_row_major`.
  `NSL_MATMUL_NO_BATCH_COLLAPSE=1` restores the old dispatch.
- Measured on an RTX 5070 Ti / CUDA 13.3: `[8,1024,512] @ [512,512]`
  **0.67 -> 29.5 TFLOP/s**; a Coder-50M `[2,1024]` forward
  **147.1 -> 33.3 ms (4.42x)**; GQA forward 6 naive launches -> 0.
- `GpuOp::Sgemm` gains batch/stride fields. Batched products used to reach a
  captured CUDA-graph region as `GpuOp::Kernel`, whose params blob
  distinguished them for free; as cuBLAS pseudo-ops they would otherwise have
  compared equal on `(a,b,c,m,n,k)` alone and replayed a graph built for the
  wrong shape.

### Fixed — `NSL_MATMUL_TF32=1` did nothing, and the startup banner said the opposite

- The 2026-04-21 cuBLAS-swap work recorded `CUBLAS_DEFAULT_MATH` as "TF32
  tensor cores on sm_80+" and shipped a banner telling users pedantic mode was
  "~5-10x slower than TF32 default". Both false: that mode does not enable
  TF32 for `cublasSgemm`. Measured at 4096^3 — default 32.9 TFLOP/s, pedantic
  **33.2** (marginally *faster*). `NSL_MATMUL_TF32=1` selected the same
  do-nothing variant, so there was no way to reach tensor cores at all outside
  the muon batch engine. (The P6 muon notes below had already recorded the
  discrepancy; nothing acted on it.)
- `CublasMathMode` is now `{Fp32Cores, Pedantic, Tf32}`, named for what each
  actually does, and `Tf32` sets `CUBLAS_TF32_TENSOR_OP_MATH`. Measured:
  N=2048 **4.12x** faster / 698x less accurate, N=4096 **1.51x** / 190x.
- **The default is unchanged** — it is what NSL has always really done, only
  now described accurately. Flipping it to TF32 buys 1.5-4x on every matmul
  but costs ~13 bits of mantissa per product, which needs a tolerance audit
  across every numerical gate first. Deliberately left as a separate decision.
- `matmul_cublas_tf32_default_sanity.rs` could not have caught any of this:
  its 5e-3 tolerance is satisfied by real f32 and real TF32 alike. The new
  `matmul_tf32_mode.rs` asserts TF32 is both measurably faster AND measurably
  less accurate, because either alone passes for the wrong reasons.

### Fixed — FlashAttention forward output and fused-backward operands crossed the f16/f32 boundary as raw bits

- **Every** FlashAttention forward kernel (classic and v2) stores its
  output as f16, but `nsl_flash_attention`, `nsl_flash_attention_csha`,
  and `nsl_flash_attention_csha_with_saves` handed the caller's f32
  tensor straight to the kernel and never widened: f16 bit pairs
  reinterpreted as f32 are ~0, so every `@flash_attention` inference
  call returned an input-independent noise-scale output (identical
  1.7e-8 L1 across different inputs) with exit 0, and the fused
  training forward fed the same garbage to the loss.
  `nsl_sdpa_fused_forward` has carried the correct stage-and-widen
  contract since PCA Stage C; the `nsl_flash_attention*` entries never
  did — hidden until the launch pipeline was repaired. The three
  entries now launch into transient f16 staging and widen on-device
  into the caller's tensor — but only for f32 `NslTensor` targets: the
  kernel-harness ABI (raw device f16 buffers) keeps the direct f16
  store. Inference certified against exact numpy ground truth at seq 32
  (rel 2.8e-5) and seq 64 (rel 3.7e-6).
- The fused CSHA **backward** had three mirror-image breaks: it reads
  dO and O as f16 (the `D = rowsum(dO . O)` preprocess) but received
  f32 tensors — dO showed the classic reinterpret signature (powers of
  two, -512.0) and amplified into dwq = -inf; the dRMSNorm phase reads
  Wq/Wk/Wv as f16 but got the f32 model weights — dx_norm came out
  2/3 NaN, poisoning dgamma and dx; and the six f16 gradient outputs
  were handed directly to the f32-reading optimizer — weight updates
  collapsed to ~1e-39 denormals ("frozen" wq/wk with exit 0). The FFI
  now narrows f32-boxed f16-read operands into transient staging, and
  the lowering widens the f16 gradients on-device before the extract
  cache.
- Certification: new `csha_gap_gpu_e2e_fused_vs_baseline_parity` gate
  trains the toy twice (per-op AD baseline vs `--csha auto`) and
  compares per-parameter SGD movement — one step makes
  `delta_l1 = lr * |grad|_1`, so this certifies gradient-L1 parity for
  dQ/dK/dV/dgamma. Measured agreement: ≤3e-4 relative on all four
  params (tolerance bar 5e-2). The old e2e fixture was doubly
  degenerate (all-ones x AND weights → dQ/dK mathematically zero, the
  baseline "passed" on one f32 ulp of noise; softmax saturation;
  never `m.to(cuda)`) — rewritten sin-varied on GPU with
  `sum(abs(w - w0))` movement probes, and the historical
  graceful-skip ladders are now hard asserts.

### Fixed — FBIP refcount-based in-place elision silently mutated live variables and MODEL WEIGHTS

- `let s = abs(x)` left `x` overwritten with `|x|`; `print(sum(abs(m.wq)))`
  rewrote the model weight in place — silently, exit 0. The runtime's
  `can_mutate_inplace{,_gpu}` treated refcount==1 as "exclusively owned",
  but ident/member reads hand out pointers WITHOUT retaining, so a live
  `let` binding, a model field, or a dict entry is indistinguishable from
  an owned temporary at the FFI boundary. Training was shielded only by
  accident (tape recording gates the elision under tape-AD; the source-AD
  forward raises the suppression scope) — inference and script-scope code
  corrupted freely. Both predicates are now permanently disabled; sound
  in-place mutation is unaffected (the codegen-proven `nsl_tensor_*_inplace`
  variants and the binary relinquish-flag paths carry compile-time
  ownership proof). Runtime unit tests now pin the input-preserving
  contract.
- **`@flash_attention` inference never worked from compiled NSL code** —
  three stacked breaks, all fixed: the Cranelift call site passes tensor
  BOX pointers which `nsl_flash_attention` forwarded raw as device
  addresses (inputs now resolve through the CSHA data-pointer path with
  CPU auto-promote; CPU-resident write targets hard-abort with an
  actionable message); the launch passed 21 then 30 args against a v2
  kernel that declares 36 parameters (a short kernel-params array is not
  an error the driver reports — cuLaunchKernel SEGFAULTS); and a failed
  launch printed "Refusing to continue silently" while continuing with a
  zeros output (now a real abort, `NSL_FLASH_ALLOW_FAILED=1` escape).
  The "v2 kernel produces ~zero output" residual noted here at the time
  was the missing f16→f32 output widen — fixed above.

### Added — `--grad-integrity` now covers the CSLA (`--layerwise-accum`) windowed backward

- The gradient-integrity gate previously reported `checks=0` under
  `--layerwise-accum` (with a loud not-wired warning): the CSLA windowed
  replay consumed parameter gradients through its own hook, which never
  fed the accumulator. The replay hook now notes each parameter's
  gradient before accumulating it, bracketed once per accumulation
  window (`step_begin` before the range loop, `step_end` after the
  epilogue update) — so `checks` counts optimizer steps and the report
  proves every trainable parameter received a finite, nonzero gradient
  on EVERY window. Repeat notes for the same parameter (one per
  micro-batch under the window bracket) MERGE — finite ANDs, nonzero
  ORs — so a NaN in any micro-batch's partial gradient is caught, not
  just micro-batch 0's (review finding; the accumulator previously kept
  only the first classification). Trailing partial windows don't check,
  exactly as they don't step. Observe-only: the CSLA loss stream AND
  saved model bytes are bit-identical with the flag on. Gate:
  `csla_grad_integrity_layerwise_cpu` (window-count pin, full-coverage
  pin, anti-vacuity via the window-phase counter, stale-warning absence,
  observe-only loss + model-bytes comparison).

### Fixed — inference-loop tensor leak: the loop-let free machinery never fired

- **The ELTLS loop-let predeclare zero-def was emitted INSIDE the loop
  body**, re-zeroing the variable slot at the top of every iteration — so
  the rebind free (`eltls_clear_old_slot`) only ever saw `0` and the
  previous iteration's tensor stranded, at ALL FIVE loop lowerings
  (for/while/while-let/model-array/dataloader — including the one labeled
  "THE PRIMARY FIX FOR THE TRAINING-LOOP LEAK", which had therefore never
  worked at runtime). A script-scope `for i in range(N): let y =
  m.forward(x)` leaked one activation set per iteration forever — the
  "2.3GB/forward" inference-leak class. The predeclare now lands in the
  pre-loop block, so each rebind frees the loop-carried value.
- **Ownership veto on the newly-activated frees:** a symbol is only
  predeclared (and its loop-top free armed) when EVERY binding of it in
  the loop body yields an owning, tensor-typed reference. Ident copies,
  member reads (`let w = m.w_in`), and non-dict subscripts (lists,
  tuples, Unknown all share elements via `nsl_list_get` with no retain)
  hand out the referent's own pointer — freeing a loop-carried borrow
  would free a model weight or a shared tuple element. Int-typed
  bindings are vetoed too: an armed clear on an INT slot hands the
  integer to `free_if_valid`, whose magic probe dereferences any
  8-aligned value >= 0x10000. Loop/while-let/match PATTERN bindings of
  the same name and opaque block constructs (train/grad/distill/quant/
  serve) also veto — their bindings write the same slot. Vetoed symbols
  keep the old declare-in-body behavior.
- **`main()` now runs the return-local sweep**: top-level `let`-bound
  tensors (script inputs, the final iteration's activations) were never
  freed — `compile_main` had no epilogue sweep at all.
- **The return-local sweep (fn returns AND the new main epilogue) now
  filters by semantic type** (tensor/indeterminate locals only).
  `nsl_tensor_free_if_valid`'s pointer probes are not sufficient for
  plain integers: a large 8-aligned int local (e.g. a byte count from
  `gpu_peak_bytes()`) passes the null/low/alignment checks and the magic
  probe dereferences it — a latent segfault in the #415 fn sweeps, caught
  live by the mem-accounting gate once main() gained the sweep.
- **Method-form calls participate in temporary cleanup.** `y.sum()`
  parses as `Call{callee: MemberAccess}`, which the owned-temporary
  predicate never matched — statement-position method temps
  (`print(y.sum())`) stranded one block per call. The predicate now
  covers fresh-result tensor methods (never `.clone()`/`.to()`, which can
  hand back the receiver) and model methods (compiled NSL fns return
  owning refs by contract; `.to(device)` excepted), and the safe
  consumer sites (print args, expression statements, method receivers)
  compile through the tracking path. Call ARGS deliberately stay
  untracked: a callee may ESCAPE a param (member-assign stores the raw
  pointer with no retain — `self.buf = t`), so freeing a tracked owning
  arg at statement end would be a use-after-free on the stored field;
  owning call-result args strand (status quo) until member stores
  retain.
- Gate: `inference_loop_leak_gate.rs` — exit live_blocks must be
  IDENTICAL across iteration counts (3 vs 9) for the method-call and
  method-temp loops, pinned to the exact weight count; plus a borrow
  fixture asserting the veto (identical per-iteration sums prove the
  rebound weight survived).

### Fixed — #415 follow-ups (previously unreleased-note gaps)

- `TapeOp::Reshape`: reshape views carried tape_id 0 and silently
  disconnected the tape at every reshape; the masked-SDPA tape parity
  gate had passed vacuously since inception. Backward reshapes the
  gradient back via a zero-copy view.
- `csla_parity_fused_lmce_gpu` ground truth re-derived: the pinned
  composite loss predated P0's `--seed` fix (which changed deterministic
  init); the fused kernel bit-matches a freshly derived composite twin —
  the "parity failure" was a stale pin, not a kernel bug.
- CSHA g14_b/g14_c gates set `rope_q=false` — checkpoint(full)+rope_q now
  refuses up front by design.
- `cuda_clock` checkout_event calls `ensure_context()` before
  `cuEventCreate` (silent dead-handle class).

### Fixed — tape-AD on GPU computed ZERO gradients (silent), plus the per-step tensor leaks

- **GPU ops now record on the autodiff tape.** Every GPU arm in the tensor
  FFIs (add/sub/mul/div/neg/scalar ops/matmul, exp/log/sqrt/abs/clamp/
  relu/gelu/silu/sigmoid/tanh, sin/cos, stack/slice/cat, gather/softmax,
  embedding_lookup/bias_add) returned before the CPU path's `maybe_record`,
  so a train block WITHOUT `--source-ad` on GPU taped almost nothing,
  every parameter gradient fell back to `zeros_like`, and "training"
  moved on weight decay alone (~0.02%/step loss drift). Records now mirror
  the CPU conventions exactly (saved-ref bumps ordered before relinquish
  frees); CPU-redirect wrappers (stack/cat/gather/softmax/log_softmax)
  pause the tape across the redirect (`TapePause`) and record the real op
  against the caller's tensors; FBIP in-place arms are defensively gated
  on `!is_recording()`. The tape backward is now device-safe: the
  SumReduce/MeanReduce global arms keep grads on the graph's device,
  `broadcast_grad_along_dim`/`scatter_grad_to_argmax` bounce through the
  CPU, and the raw activation-backward helpers reconcile mixed
  grad/saved devices.
- **Disconnection backstop:** `nsl_tape_backward` (train entry) now aborts
  loudly when the backward produces a gradient for NONE of the parameters
  — the silent zero-grad failure mode is a hard error with an actionable
  message (`NSL_TAPE_ALLOW_DISCONNECTED=1` escape hatch; grad blocks keep
  the permissive zeros answer for unused inputs).
- **Explicit-`return` paths now free function locals.** Only the implicit
  fall-off-the-end path swept I64 locals; every `let`-bound tensor local
  in a function ending with `return <expr>` leaked its final reference
  (`mse_loss`'s `diff`, residual-block `f`s, loop-carried `h`s) — the
  tape-mode per-step leak AND a large slice of the `@no_grad` inference
  leak. The sweep is shared (`emit_return_local_sweep`) and
  `state.param_symbols` is now populated on EVERY function-body compile
  path (model methods/constructors/export methods, dtype methods, agent
  fns, train callbacks) so the sweep can never free caller-owned params.
- **`return <call>(...)` no longer double-owns the result.** Calls to
  compiled NSL functions (and fresh-tensor builtins, now incl. mean/sum)
  contractually return an owning reference; the Return arm's conservative
  Unknown-retain added a second owner and stranded one tensor per call.
- **Tape-path train epilogue owns the loss** (both the pure-tape arm and
  the source-AD extraction-failure fallback), closing the last +1/step.
- Gates: `mse_leak_gate.rs` now runs BOTH paths — source-AD and tape-AD
  exact-flat live_blocks (post optimizer-state warmup) plus a loss-descent
  assert on the tape path (live_blocks stays plausible under zero-grad;
  only the descent assert catches it). Debug tooling added (permanent,
  env-gated): `NSL_DEBUG_MEM_TRACE=1` traces allocator handout/free with
  pointer+context, tensor frees with pre-decrement refcount, and tape
  record/release events.

### Added — Fusion queue: multi-tensor fused AdamW + GPU-native cross-entropy backward

- **Multi-tensor fused AdamW** (always on for eligible configs;
  `NSL_FASE_MULTI_STEP=0` kill-switch): the non-clip FASE-Deferred
  optimizer loop (one fused-step launch + one zero per param per step)
  collapses into ONE `nsl_fase_fused_adamw_step_multi` pointer-table
  launch over the param/m/v/m_partial lists — grid.y = param index,
  per-param length table with early-exit blocks, tables staged through
  persistent pinned memory on the compute stream. The kernel body is
  byte-for-byte the single-step kernel's sequence, so results are
  **BIT-IDENTICAL** to N launches; the shared tail's m_partial zeroing is
  folded into the same kernel. CPU/non-uniform tensors fall back
  per-param (also bit-identical). Admission mirrors the fused-step
  conditions exactly and excludes ZeRO / offload / bf16-sr / CPDT
  precision; the fused-step counter keeps per-param semantics. Gates:
  GPU and CPU bit-identity (multi on vs off) + marker/kill-switch
  anti-vacuity.
- **GPU-native cross-entropy backward** (default on;
  `NSL_GPU_CE_BACKWARD=0` restores the bounce): `nsl_cross_entropy_backward`
  no longer copies logits `[N, vocab]`, targets, and grad_output to the
  host — the whole softmax-minus-onehot gradient runs on device (existing
  softmax kernel + a valid-count reduction + an in-place finish pass),
  with grad_output read in-kernel when device-resident. Kills CE
  training's largest per-step PCIe round trip and removes one of the two
  taints keeping loss-epilogue cuda-graph regions eager (embedding
  backward still bounces). Target semantics mirror the CPU arm exactly
  (truncate-then-compare, `target < 0` rows zeroed, `max(valid, 1)`
  denominator); f32 kernel vs the old f64 host math differs ~1e-6
  relative. Gates: GPU-vs-CPU elementwise parity, ignored-row exact-zero,
  device-scalar grad_output; ptxas covers all new kernels.

### Deferred — wgrad GEMM-accumulate into CSLA buffers (fusion item 3, design banked)
Writing weight-gradient GEMMs straight into `m_partial` with
`alpha=accum_scale, beta=1` (eliminating the fresh dW alloc + the
separate axpy launch) requires a wengert-lowering pattern pass that fuses
across Transpose -> Matmul -> reduce_to_shape AND re-plumbs the FASE
hook's ownership bookkeeping (owned_values / explicit_freed /
still_needed) — grad-integrity-sensitive surgery deliberately not
attempted as a session add-on. Admission notes for the future slice:
identity-reduce shapes only, non-still_needed adjoints only, Deferred
hook path only; two-phase clip composes (it scales m_partial after
accumulation).

### Added — Muon perf campaign: batched Newton-Schulz + resident momentum + internal profiler

- **`--muon-batch-ns`** (default off, GPU-only): every Muon-routed rank-2
  param is updated by ONE batched runtime call per optimizer step
  (`nsl_muon_step_batch`): momentum update + Frobenius normalization +
  quintic Newton-Schulz + parameter update, shape-grouped and executed as
  strided-batched tensor-core **TF32** GEMMs (`cublasGemmStridedBatchedEx`,
  `CUBLAS_COMPUTE_32F_FAST_TF32`) over persistent per-shape workspaces with
  device pointer-table addressing. Design wins folded in: no physical
  transposes anywhere (tall matrices transpose on the fly in the pack/update
  kernels; the Gram product runs as a `transa=T` GEMM), the polynomial
  combine folds `ns_a*x + b@x` into one GEMM via a diagonal add
  (`(ns_a*I + B) @ x`), and every square NS intermediate is symmetric so the
  row/column-major operand swaps cancel. Workspace bounded by
  `NSL_MUON_BATCH_MB` (default 256 MiB) with budget chunking;
  `NSL_MUON_BATCH_TF32=0` forces strict FP32. Measured on the coder500m
  Muon-routed load (168 matrices, ns=5): **341 ms vs 795 ms sequential
  (2.3x)**; ~2,520 GEMM launches/step collapse to ~110 batched calls.
  The AdamW-routed arm keeps the stdlib path bit-for-bit; the momentum
  update is bit-exact vs the stdlib arm; NS output is tolerance-equivalent
  (TF32 + batched reduction order), pinned by differential gates. Refuses
  `--layerwise-accum`, `--optim-state-offload`, `--zero-stage`,
  `--muon-state-dtype bf16`, and non-muon optimizers loudly.
- **`--muon-resident-momentum`** (default off): under `--optim-state-offload`,
  Muon-routed rank-2 params keep their first moment DEVICE-resident and skip
  the per-step PCIe stage-in/writeback envelope entirely (plus the pointless
  v round-trip on that route). AdamW state (embeddings/head/vectors) stays
  offloaded. Bit-identical to plain offload (gated). This removes the mixed
  recipe's only per-step optimizer-state round trip — the 500M campaign's
  main non-GEMM pathology.
- **`NSL_MUON_PROF`** internal profiler (perf item 2): 13 timestamp regions
  across the whole Muon path (momentum stage-in/update, Frobenius reduce,
  normalize scale, entry/exit transpose, Gram/Gram-square/poly GEMMs, param
  update, momentum writeback) with two modes — `1` synced attribution, `2`
  enqueue-only (the difference isolates launch/dispatch overhead from
  execution). `[muon-prof]` table at exit; `nsl_muon_prof_report()` on
  demand. First profile findings: the sequential NS load is ~0.8 s/step at
  500M scale (NOT the 66.8 s/micro pathology — that was staging/offload);
  within NS, the Gram GEMM dominates (~40%) and the per-matrix
  single-block Frobenius reduction costs ~1 ms/call.
- Batched-path building blocks: 5 new PTX kernels (ptxas-gated) —
  pointer-table momentum update, deterministic per-matrix sum-square
  reduction (same order as the sequential stats kernel — bit-identical
  sums), transposing pack/scale, diagonal-folded polynomial combine, fused
  transposing unpack + parameter update; `sgemm_strided_batched_raw` cuBLAS
  wrapper with per-call compute-type control.
- Fixed en route: `nsl_cpdt_allgather_add` relinquish-flag orientation (see
  the FBIP leak fix); NOTE `[nsl-matmul]`'s "TF32 (default)" banner —
  `CUBLAS_DEFAULT_MATH` does NOT enable TF32 tensor cores for f32 GEMMs on
  cuBLAS >= 11, so the runtime's standard matmuls run FP32 CUDA cores; the
  batch engine requests TF32 per call. A global re-evaluation is a separate
  (numerics-affecting) decision, deliberately not made here.
- Deferred (documented): CSLA x batch composition (per-layer groups /
  deferred-epilogue batching), WGGO-driven workspace budget, cublasLt
  autotuned plans, batched SYRK (no strided-batched SYRK exists in cuBLAS —
  symmetry is exploited for mapping, not half-flop Grams).

### Added — P5 item 19: opportunistic per-region CUDA graph capture (`--cuda-graphs`)

- Every source-AD Wengert lowering (forward CCR slice, CSLA backward layer
  range, recompute segment) becomes a capture REGION; weight-stream transfers
  and optimizer updates stay outside. Per (region, accumulation-phase) state
  machine: record the full pseudo-op sequence (kernel function/dims/param
  bytes via `cuFuncGetParamInfo`, cuBLAS sgemm, memset, HtoD/DtoD) until two
  passes prove it static, capture it as a CUDA graph on the compute stream
  (the capture step still executes via instantiate+launch), then replay:
  verify-and-skip each issued op, one `cuGraphLaunch` per region end.
- Self-healing everywhere: mismatches eager-repair the verified prefix from
  the stored records (bit-identical by construction); sync readbacks and
  transfer ops taint regions to permanent-eager; deferred frees queue
  in-region and record their events only after the region's work is on the
  stream; the allocator pool drain taints first so a pending graph never
  references unmapped memory. HtoD uploads flow through graph-owned pinned
  staging buffers refreshed per step (token-id batches stream fresh data
  through a stable memcpy node).
- Refuses tape AD, ZeRO, `@pipeline`, `--cuda-sync`, `--profile-kernels`,
  the legacy NULL stream. `NSL_CUDA_GRAPHS=0` kill-switch,
  `NSL_CUDA_GRAPH_LOG=1` decision tracing. Gates: capture+replay
  bit-identical to eager (plain + CSLA shapes, anti-vacuity counters),
  self-heal bit-identical on a fixture with real per-step host bounces.

### Fixed — root causes surfaced by the capture digests

- **`model.to(device)` missed every field declared after an inline model
  array** (`[Blk; N]` spans N slots but the walker got `fields.len()`):
  such params silently stayed CPU-resident — the P4 "`ones([64])` norm param
  still on CPU" gotcha — costing a hidden per-step PCIe upload + host
  bounces through `reconcile_device` on every use. Now passes
  `total_size / 8`, the convention `nsl_collect_model_params` always used.
- **`nsl_l1_backward` crashed on GPU tensors**: it captured the dtype before
  the CPU transfer widens f32→f64, then read f64 buffers through
  `data_f32()`.
- Known issue (pre-existing, tracked separately): `mse_loss` leaks its
  `(pred-target)` intermediate every step on the source-AD path; the leak
  set is expression-structure-dependent (an identity-mul variant leaks six
  blocks/step, l1 is leak-free). Documented in the cuda-graph gate fixture.

### Added — P5 item 20: more fused backward regions

- **Fused RMSNorm gamma backward** under `--fuse-rmsnorm-backward` (which
  previously fused only dx): the 7-op decomposition with three
  `[rows, cols]` temporaries becomes one `nsl_rmsnorm_dgamma_backward` op —
  a per-row 1/rms kernel into a tiny `[rows]` scratch, then a per-column
  sequential row-loop kernel. Fixed summation order → bit-deterministic
  run-to-run; f64 CPU reference. Gates: fused == decomposition == tape-AD on
  trained w AND gamma (CPU), fused-GPU == CPU tape reference +
  bit-deterministic reruns.
- **SwiGLU gate-backward peephole** (always-on, BIT-EXACT): for
  `f = silu(g) * u` the adjoint pair Mul(dy, up) → silu_backward fuses into
  one `swiglu_gate_backward` launch when the product has exactly one reader;
  the kernel rounds `t = mul.rn(dy, up)` exactly like the standalone Mul then
  runs the identical silu-backward sequence — proven `to_bits`-equal on CPU
  f64 and GPU f32. Mismatched shapes fall back to the decomposed pair.

### Added — P5 item 21: non-uniform checkpoint partition DP (`--checkpoint-stride dp`)

- A Pareto-frontier dynamic program over NON-uniform block-anchor partitions:
  per-block escape/force-saved/recompute bytes come from the exact stride-1
  plan; cost is the GpuSpec-calibrated recompute estimate (launches ×
  worst-case launch overhead floored by 2×bytes/HBM bandwidth, × the CSLA
  window), lowered when `--fuse-rmsnorm-backward` is active and credited
  10 µs/segment under `--stream-prefetch`. Cheapest partition whose projected
  peak fits `--checkpoint-budget-mib` wins (min-peak otherwise); the DP's
  projection is re-verified against the true plan before committing, with
  fallback to the uniform `auto` search. `plan_with_kept_anchors` generalizes
  the plan machinery to arbitrary anchor subsets — bit-exact for the same
  reason any stride is. Gates: DP units (incl. dropping a single huge
  boundary non-uniformly — inexpressible as a uniform stride), dp/dp+budget
  e2e bit-exact vs stride 1, GPU peak-not-worse.

### Changed — P4 item 16: dtype ABI migration (both tag collisions removed)

- **`DTYPE_I32 = 9`**: i32 token tensors carry their own canonical tag.
  Tag 4 means `DTYPE_INT8` alone, with its true 1-byte width in
  `dtype_element_size`. Every producer/consumer migrated in lockstep:
  DataLoader batches, the CPU tensor factory, the `*i32` runtime readers,
  the GPU i32-index kernel dispatch (embedding fwd/bwd, gather), the
  fused-CE label decoder, the elementwise promote paths, and the
  collective byte-width table (which gains `I32=4`, closing a latent
  1-byte mis-size for i32 tensors through collectives). No on-disk format
  stores numeric tags, so the migration is disk-safe.
- **The C API speaks the canonical tag space verbatim** (`NslTensorDesc.
  dtype`: 0=f64, 1=f32, 2=f16, 3=bf16, 4=int8, ..., 9=i32). The
  historical inverted 0=f32/1=f64 convention is GONE; `capi_dtype_to_nsl`
  / `nsl_dtype_to_capi` remain only as validating identity chokepoints
  that abort on unknown tags instead of the old silent fall-back-to-f64
  (which mislabeled the never-mapped C-API int64/uint8 slots). Updated in
  lockstep: calibration-wrapper codegen immediates, the ONNX-RT element
  map (int64/uint8 now refused — they never reached a real compute path),
  the dispatch element-size table, the generated C header, and the Python
  ctypes mirrors. **Breaking for external C/ctypes callers** that baked
  the old convention; the `dtype_abi_lock` golden test pins the new one.

### Added — P4 item 17: SR-BF16 authoritative weights (`--param-dtype bf16-sr`)

- Every STREAMED parameter's authoritative copy is a device-resident
  BF16 buffer — 2 bytes/param, **no FP32 master copy, no host mirror**.
  Rides the weight-stream residency schedule: upload = device-side
  bf16→f32 widen into a transient working view (no PCIe), evict = free
  (no writeback — the fused SR optimizer step IS the persistence),
  teardown re-materializes plain f32 tensors for model_save/eval.
  Un-streamed params (view-rooted/tied — the set ZeRO-3 keeps
  Replicated) keep f32 authority through the plain fused step.
- The update is a fused AdamW PTX kernel with the f32 kernel's exact
  rounding sequence plus a stochastic-rounding tail: `splitmix64(seed ^
  step·SALT, param_idx≪40 + elem)` → 16-bit dither added to the f32
  result bits before bf16 truncation. **Compiler-owned counters**: the
  stream is a pure function of (`--seed`, step, param, element) —
  deterministic across reruns, ranks, and launch order. Explicit edge
  policy: rounding-induced overflow saturates to ±max-normal; arithmetic
  Inf propagates; NaN forced to quiet NaN; underflow gradual.
- FP32 gradients/reductions everywhere (m/v/m_partial stay f32).
  Refusals: requires `--weight-stream` + the FASE-Deferred fused
  AdamW/Adam shape; refuses Muon, ZeRO, offload, reduced-precision
  moments, WGGO per-layer overrides, `--training-reference`.
- Gates: exhaustive-dither exact-unbiasedness unit tests; GPU rounding
  tail bit-identical to the CPU reference over 65k adversarial values;
  e2e training with bit-identical same-seed reruns, seed-sensitive
  streams, and per-step tracking of the f32 baseline.

### Added — P4 item 18 rung 2: compressed Muon state (`--muon-state-dtype bf16`)

- Ladder order: f32 (default) → **bf16 momentum + f32 working buffer**
  (this rung) → blockwise 8-bit → 4-bit structural (later rungs refuse
  loudly with the ladder order in the message).
- `bf16` halves Muon first-moment memory: m allocates BF16; each CSLA
  group update dequants to f32, runs the unchanged stdlib `muon_step`,
  and quant-stores back with counter-based SR (salted separately from
  the item-17 weight stream). SR — not RTE — because the momentum EMA's
  `(1−β)·g` increment routinely falls below a bf16 ulp. `v` stays f32.
  Muon-only; requires `--layerwise-accum`; refuses ZeRO and offload.

### Added — P3: ZeRO-3 tensor-granular parameter sharding (items 12-14)

- **`--zero-stage 3` is lowered** on the layerwise residency schedule
  (requires `--layerwise-accum --weight-stream --checkpoint-blocks
  --source-ad`; anything else refuses with the flag list). Each parameter
  tensor is OWNED by one rank (the stage-1/2 byte-balanced partition);
  at rest the owner keeps it device-resident and every other rank holds
  NOTHING — per-rank at-rest parameter memory is ~1/ws. This is the
  per-parameter FSDP granularity (owner = singleton group per tensor):
  it reuses the existing owner maps, composes with Muon (whole matrices
  stay whole), and needs no gather in the optimizer. Elementwise 1/ws
  sharding via `all_gather` is the documented follow-up.
- **Item 12 — `ParameterResidency`** (`Replicated | ShardedResident |
  GatheredTemporary | Evicted`) tracked per replica in the runtime.
  Callbacks that touch θ ride the existing residency bracket
  (`upload_all`/`reevict_all` redirect to gather/release), `model_save`
  reads full replicas via the teardown restore, and tied/view-rooted
  params stay `Replicated` through the same view-rooted exclusion the
  weight streamer uses (updated identically on every rank from
  all-reduced gradients).
- **Item 13 — JIT gather per layer**: the weight-stream upload/evict
  sites (per-segment forward brackets, window range heads, packs,
  prefetch, async evict) redirect to a collective broadcast-fill /
  free-release backend when zero3 is active — GPU-only, no host mirrors
  involved. Registration evicts non-owner replicas on the first window.
- **Item 14 — comm ordering from source-AD readiness**: each layer
  group's gradient slots all-reduce (sum ÷ ws, the stage-1/2 averaging
  convention) at its group update — the exact point the layerwise
  schedule knows that layer's backward completed — then the owner
  updates and non-owners release; the next range head (or the prefetch
  edge, when `--stream-prefetch` is on) gathers the following layer.
  Under the sim/sim-gpu backends collectives are synchronous, so the
  ordering is validated bit-exactly; true comm/compute overlap on a
  dedicated stream is NCCL-gated follow-up (not reachable on a 1-GPU
  box).
- Constraints (loud refusals): stage 3 × `--optim-state-offload`,
  stage 3 × reduced-precision moments, stage ≥ 4. Optimizer state stays
  REPLICATED in v1 (the enable note says so).
- Gates (`zero3_gate.rs`): 2-rank sim-gpu training is BIT-IDENTICAL to
  the single-rank baseline (rank-0 loss stream + saved model bytes),
  with gather/release counters asserted non-vacuous; the same parity
  holds for Muon × zero3 × arena/prefetch/async-writeback × a callback
  that reads a sharded param mid-training; refusal coverage for the
  unsupported combos.

### Changed — P1: Muon validation + performance (items 5-11)

- **Parameter-ROLE routing replaces the name-substring exclusion list**
  (item 6). Mixed Muon/AdamW routing is now decided per parameter:
  explicit `@param_role("embedding"|"head"|"hidden")` field decorator
  (invalid values are compile errors) > structural inference (the table
  argument of `embedding_lookup(self.field, ids)` is role `embedding`;
  weight-tied heads are the same tensor) > declared rank != 2 (`vector`)
  > default `hidden`. A hidden weight named `embed_proj` now correctly
  takes Muon; an embedding named `tok_table` now correctly takes AdamW —
  both silently misrouted before. The routing table prints every param's
  role + provenance; untied-head models get a loud annotate-me note.
- **`adamw_lr` knob on `Muon(...)`** (item 5 prerequisite): the AdamW arm
  (embeddings/head/vectors) gets its own learning rate, threaded as a
  fixed ratio of `lr` so schedulers modulate both arms proportionally.
  Unset, it follows `lr` exactly (bit-exact with the old single-lr step).
- **`ns_steps` is validated** (item 7): floats, zero, and negatives are
  compile errors instead of silently degrading the NS iteration.
- **`.item()` removed from the Muon step / planned NS primitive**
  (items 8+10): `muon_step` now calls `muon_orthogonalize_fast`, a
  runtime primitive (`nsl_tensor_muon_orthogonalize`) that runs the
  quintic Newton-Schulz chain from Rust — on GPU the Frobenius
  pre-normalization is computed and consumed entirely on-device (stats
  kernel into a persistent 16-byte scratch + a scale kernel that reads
  it; no DtoH sync per rank-2 param per step), tall/wide handled by
  materialized transposes at entry/exit, intermediates recycled through
  the caching allocator. The NSL-level `muon_orthogonalize` stays in
  `nsl.optim.muon` as the pinned reference (CPU f64 gate: sum-sq diff
  < 1e-18; GPU gate bounds the f32 norm-path drift). Deferred:
  batched small-matrix NS, stochastic-rounded direct updates.
- **v (AdamW second moment) allocates only where the AdamW arm reads it**
  (item 9): Muon-routed params carry a null slot (exactly the runtime
  condition `muon_step` routes on); ZeRO owner-gating composes. Under
  `--optim-state-offload` / CPDT moment-precision plans v stays fully
  allocated (their stage-in envelopes touch both moments) with a loud
  note; reduced-precision moments + muon refuse outright.
- **Muon composes with `--layerwise-accum`** (item 11, the
  separate-accumulator full-quality mode): the window backward
  accumulates RAW per-layer gradient sums (Deferred-shaped plan,
  accum_scale forced to 1.0 — the FullBuffer convention) and the
  per-layer group updates dispatch the stdlib `muon_step` (bias
  correction from the micro-batch counter, as the non-layerwise path
  does). Gated BIT-IDENTICAL to the non-layerwise Muon run on CPU and
  GPU (loss stream + saved model bytes). The exact one-buffer
  "classical Muon" accumulation is intentionally NOT this mode and
  would ship separately named.

### Known issues — found by the P1 Muon campaign (not fixed here)

- The plain-call inference path (`m.forward(...)` from functions,
  callbacks, or top-level code — NOT the source-AD-extracted train step)
  LEAKS its device intermediates: a [2, 1024] coder50m forward leaves
  ~2.3 GB of un-freed GPU tensors per call (the non-flash GQA attention
  scores dominate), and `@no_grad` does not change it — the temps are
  simply never freed. Repeated in-training validation forwards OOM'd
  after 3 calls until the campaign switched to [2, 256] eval windows.
  Needs a bounded-lifetime fix for function-body tensor temps.
- Returning from a user fn whose body mixes tensor ops with several
  scalar (`.item()`-derived) `let` locals SIGSEGVs the emitted program
  shortly after the call returns (JIT frames, masked as exit 1 by
  `execute_temp_build`; repro: `shape_probe`'s original fn-based form).
- A float `let` after tensor `let`s inside a top-level `while` body
  fails Cranelift verification: "declared type of variable varN doesn't
  match type of value vM". Both worked around by inlining + avoiding
  scalar locals in `models/benchmarks/muon50m/shape_probe.nsl`.
- Subscripting a model fixed-array field from a CALLBACK body
  (`m.blocks[0].w_up` in `on_step`) compiles but SIGSEGVs the emitted
  program; the `for pb in m.blocks:` iteration form works (used by the
  zero3 callback gate).

### Added — P5: full-precision mixed Muon/AdamW optimizer

- `Muon(...)` in train blocks is now the REAL Muon (Jordan et al., 2024):
  rank-2 hidden weight matrices take the quintic Newton-Schulz
  orthogonalized-momentum update (`ns_steps`, default 5) scaled by
  `sqrt(max(1, rows/cols))`; embeddings and the LM head (name-routed:
  embed/lm_head/unembed/wte/wpe/vocab in the param path) plus all
  non-rank-2 params (biases, norms) take a standard AdamW step
  (`beta1`/`beta2`/`eps`/`weight_decay`). Previously `muon` was plain
  momentum-SGD with decoupled weight decay — out of spec.
- Muon is now two-state (m = Muon momentum / AdamW first moment; v = AdamW
  second moment). The routing table prints at train start (`[muon]` line).
- The Newton-Schulz chain is pinned against an independent f64 reference
  (wide + tall branches), the all-AdamW-routed case is bit-exact vs
  `AdamW(...)`, and GPU training is gated (device f32 end-to-end).
- `@pipeline` train blocks refuse `Muon` loudly (not wired there yet).

### Fixed — ZeRO deferred hardening (post-#404)

- Stage-2 reduce_scatter groups now split into padded sub-groups capped at
  `NSL_ZERO_BUCKET_MB` (fractional MB accepted), and tensors larger than
  cap/ws are chunked by byte range — a 1B-scale gradient group (or a single
  64MB embedding grad) no longer hits the 64MB CPU-shm slot wall.
- Cross-rank partition-plan verification: every rank hashes
  (stage, ws, param sizes, owners) and compares against rank 0 at partition
  time — a divergent plan refuses loudly instead of training a torn model.
- Non-owner `m_partial` cleanup uses a true zero-fill instead of `x *= 0.0`
  (which preserved NaN/Inf forever after a diverging window).
- `cuda_device_name()` probes the device the process will actually bind
  (NSL_CUDA_DEVICE / spawner striping), not unconditionally ordinal 0.
- `NcclBackend` tracks `ncclCommAbort` and skips `ncclCommDestroy` in Drop
  after an abort (destroying an aborted communicator is undefined).

### Added — Architecture hardening (stable/experimental boundaries, ABI versioning)

- `STATUS.md` — single source of truth tiering every subsystem as Stable / Beta /
  Experimental, with the per-tier test expectations.
- `docs/hardware/` — tested-on matrix plus `cuda_status.md` and `fpga_status.md`,
  making GPU/FPGA claims traceable (Validated / Built / Analysis-only) to actual
  evidence instead of aspirational support.
- `docs/abi/README.md` — runtime C-ABI contract: versioning policy and the
  per-symbol FFI safety checklist.
- Runtime C-ABI versioning: `nsl_runtime::c_api::{NSL_ABI_VERSION_MAJOR,
  NSL_ABI_VERSION_MINOR}` constants and the `nsl_abi_version()` exported fn
  (packed `(major<<16)|minor`). Generated C headers now emit matching
  `NSL_ABI_VERSION_*` macros (pinned to the runtime constants) and the
  `nsl_abi_version()` prototype, so hosts can detect runtime/header skew.
- Golden ABI-layout test pinning `NslTensorDesc` to 48 bytes / 8-byte align /
  fixed field offsets (`nsl_tensor_desc_abi_layout_is_pinned`).
- `CONTRIBUTING.md` — "Review gates" section formalizing the stable-vs-
  experimental, FFI, hardware-claim, config-sprawl, and clippy-suppression
  boundaries; test requirements split into required-on-PR / nightly / research.

### Added — Architecture hardening (cont.: config decomposition, PTX metadata, FFI/state)

- `CompileOptions` decomposition continued: extracted the `csha_*` cluster into
  `CshaOptions` and the `cpdt_*` cluster into `CpdtOptions` (joining the existing
  `WcetOptions`/`ZkOptions`/`WggoOptions`). `CompileOptions.{csha,cpdt}` replace
  six flat fields; behavior-preserving. The `calibration_*` and dev-tools
  clusters are left flat deliberately (already prefix-cohesive; their field names
  collide with identically-named fields on other structs, so a blind rename is
  unsafe) — rationale recorded in `STATUS.md`.
- `nsl_codegen::ptx_metadata` — static, dependency-free, GPU-free parser that
  extracts per-kernel declared register counts, static shared-memory bytes, and
  target SM from synthesized PTX text, plus a report formatter that flags kernels
  exceeding the 255-register per-thread cap. Covered by unit tests + a public-API
  integration test.
- `nsl ptx-metadata <file.ptx>` — CLI subcommand surfacing the per-kernel PTX
  resource report (registers / shared memory / target SM). Pure text analysis;
  no CUDA toolkit required.
- FFI safety tests: `grad_context::abi_layout_tests::magic_is_first_field_for_ffi_validation`
  pins `GradContext.magic` at offset 0 (the only field the C side reads through
  the opaque handle); `c_header_abi_version_matches_runtime_constants` asserts the
  generated header's `NSL_ABI_VERSION_*` macros equal the live runtime constants
  (catches codegen/runtime version skew; no C compiler needed).
- Experimental subsystem feature flags: `experimental-wrga` / `experimental-cpdt`
  (both in `default`) gate the WRGA and CPDT pass entry points in `stmt.rs`, so a
  `--no-default-features` build can turn those research passes into no-ops. The
  default build is byte-identical (gates compile out). Phase-1 behavioral gating;
  see `docs/architecture/compiler-state.md`.
- `docs/architecture/compiler-state.md` — audit of compiler/runtime thread-local
  globals (classified test-only / FFI-OK / migrate), establishing `Compiler` as
  the session object and a staged plan to retire the WRGA build-side globals into
  explicit context (review item: "replace hidden thread-local state").
- `docs/hardware/cuda_status.md` — "Golden CPU-reference test coverage" section
  making the GPU-vs-CPU-oracle validation pattern traceable to specific tests.

### Changed

- `SECURITY.md` — corrected the supported-versions table (now `main` + 0.9.x)
  and enumerated the highest-risk areas (C ABI, dlopen, model/weight parsers,
  path handling, CUDA launch, generated-code execution, compiler DoS).
- `README.md` — replaced the inaccurate "no runtime" claim with "no Python
  interpreter / no GIL; programs link a small native runtime", and added a
  pre-1.0 maturity pointer to `STATUS.md`.

### Fixed

- `test-onnx-rt` CI job: install the `rustfmt` toolchain component, which
  `bindgen` requires when generating bindings in `tools/verify-ort-vendoring.sh`
  (the pinned 1.95.0 toolchain ships without it, failing the job at the
  vendoring step independently of ONNX itself).

### Added — CSHA Tier B.2 backward Phase 2 (foundation + dQ-kernel emitter)

- `flash_attention_v2::tier_b2::backward::d_prepass::synthesize_d_prepass` — D pre-pass kernel emitter (row-per-lane schedule: 32 lanes × 1 row each, sequential over `head_dim`; no inter-lane reduction; no SMEM; sm_80+; computes `D[b,h,q] = rowsum(dO * O)`). Spec §3.3's original butterfly-reduction schedule was replaced after the first GPU launch revealed a row/col conflation bug — both schedules are HBM-bandwidth-bound at canonical sizes, and the row-per-lane schedule avoids the bug class entirely.
- `flash_attention_v2::tier_b2::backward::dq::synthesize_dq_kernel` — dQ-kernel emitter (~700 LOC), producer-consumer warp specialization, register-resident dQ accumulator across kv-inner loop, **no atomicAdd**. Inner-loop MAC chain: S = QK^T → P recompute → dP = dO·V^T → dS = P·(dP - D) → col-major K re-stage band (Path A) → dQ_acc += dS @ K.
- `flash_attention_v2::tier_b2::register_budget_backward` — `BackwardKernel` enum (DPrePass | DQ | DKDV), `count_registers_backward`, `predict_fallback` planner helper covering BOTH SMEM-pressure (hd=128) and register-pressure (hd=256) cases.
- `flash_attention_v2::smem_layout::tier_b2_dq_*_offset` accessors including the new `tier_b2_dq_k_colmajor_offset` Path A re-stage band, plus `tier_b2_effective_bq`/`tier_b2_effective_bkv` per-hd fallback schedule and `tier_b2_dkdv_*` stubs for Phase 3.
- `matmul_mma::emit_load_b_fragment_smem` parameter renamed `row_stride_bytes` → `col_stride_bytes` (was misnamed for B.1's actual use as the column stride between adjacent n-axis positions). The Task 2 `load_transposed: bool` extension was reverted after V-B2-5 verification found it architecturally unsound (commit `275d849d`).
- `nsl-test` crate (new workspace member) with `nsl_test::diagnostic_mode::{DSource, compute_d_for_test}` — permanent test utility for backward-kernel localizability (swap CPU-D in for B.2-pre-pass-D to bisect failures). Phase 3 dK/dV-kernel and future-milestone backward work inherit the primitive.
- `crates/nsl-codegen/tests/tier_b2_no_atomic_in_dq.rs` — Rust-level PTX-parse invariant test (CPU-only, runs every commit; asserts dQ-kernel emits zero `atom.*` instructions per spec §7.2).
- `crates/nsl-codegen/tests/tier_b2_dq_k_colmajor_lane_mapping.rs` — Spec §5.5 institutional pin: lane-mapping byte-pattern test for the col-major K re-stage band.
- `crates/nsl-codegen/tests/tier_b2_dq_kernel_cpu_reference.rs` — Layer-1 dQ tests (Test 1: D pre-pass standalone; Test 2: dQ smoke at canonical; Test 3: dQ head_dim sweep across {32, 64, 128}). All `#[ignore]` + `feature="cuda"` — manual GPU validation gates Phase 2 closure.
- `crates/nsl-test/tests/diagnostic_mode_localizes_d_bug.rs` — Spec §7.3 sharpened FAIL→PASS exit criterion: injects corrupted D and proves the swap localizes correctly.
- Phase 1 `synthesize_tier_b2_backward → Err(NotImplemented)` stub removed; selector wrapper now routes through the real emitter.
- `crates/nsl-codegen/tests/tier_b2_ascii_only_ptx.rs` — ASCII-only invariant guardrail: every byte of emitted PTX must be 7-bit ASCII. Catches Unicode characters in `//` comments that cause cudarc's ptxas JIT to abort with `CUDA_ERROR_INVALID_PTX`. First-incident origin: 2026-05-20 D pre-pass launch failed because of em-dash + multiplication-sign characters in section comments.

### Validated on GPU (RTX 5070 Ti sm_120, 2026-05-20)

- D pre-pass GPU validation: **max_abs = 0.0** (bit-exact vs CPU reference) at all 4 tested configurations: canonical `(b=1, h=1, s=32, hd=32)` plus sweep cases `(1,1,64,32)` / `(1,2,96,64)` / `(2,1,128,128)`. Tolerances 5e-3 / 2e-2 / 4e-2 not even relevant — match is exact.
- `run_d_prepass_on_gpu` cudarc launcher wired (via `nsl_kernel_launch` + `nsl_test_cuda_*` primitives).
- `run_b1_forward_for_test` + `run_dq_kernel_on_gpu` remain `unimplemented!()`, **explicitly gated on Phase 2.5**. The dQ-kernel emitter is currently a structural scaffold (sections + register decls + MMA chain + labels — verified by ~20 ptxas/structural tests) but is **not data-mobile**: cp.async loads, HBM address derivation, dS SMEM scatter, col-major K re-stage scatter, tile_skip predicate computation, MMA fragment row/col setup, and loop back-edges all ship as PTX comments rather than emitted instructions. A launched dQ-kernel would read uninitialized SMEM. Phase 2.5 fills the data-mobility gap and is the gate to dQ GPU validation (Tests 2 + 3 in `tier_b2_dq_kernel_cpu_reference.rs`).

### Changed
- Moved the root-level research PDFs into `docs/research/` so research artifacts live with the rest of the repository's research material.
- Refreshed `README.md` to reflect the current documentation layout and the current local validation snapshot instead of stale passing-test counts.
- Refreshed `SPECIFICATION.md` to match the workspace version in `Cargo.toml` (`0.9.0`) and point readers at the current docs/research layout and validation status.

### 2026-03-26 tranche — M41b / M35b / M54b

> The tranche headings from here down to the `[0.9.0]` release section were
> previously headed
> `## [0.9.1] - 2026-03-26`. No v0.9.1 was ever tagged and the workspace
> version never left 0.9.0, so that heading recorded a release that did not
> happen — and, being *ahead* of Cargo, it inverted the changelog/version
> ordering the version-agreement gate now enforces (item 19, 2026-08-25).
> The content is unreleased work on the 0.9 line, folded into
> `[Unreleased]` where it belongs.

### M41b: NVLink/RDMA/TCP KV Transfer Backends
- **TcpBackend**: TCP socket-based KV transfer for multi-node disaggregated inference (per-rank listener, retry logic, Nagle disabled)
- **NvlinkBackend**: CUDA IPC GPU-direct transfer for same-node multi-GPU (cuIpcGetMemHandle/cuIpcOpenMemHandle, falls back to staged CPU transfer)
- **RdmaBackend**: RDMA verbs-based zero-copy transport for HPC clusters (ibverbs memory registration, InfiniBand/RoCE hardware probe, TCP fallback)
- **Auto-detection**: `auto_select_backend()` probes NVLink > RDMA > TCP > SharedMem based on available hardware
- **Serve block wiring**: `kv_transfer` config string flows through codegen, workers emit `nsl_kv_transfer_init`/`destroy`

### M35b: GPTQ Full OBQ Algorithm
- **Optimal Brain Quantizer**: Column-wise quantization with Hessian-based error compensation (replaces RTN stub)
- **Hessian computation**: `HessianAccumulator` for X^T X calibration data accumulation
- **Cholesky factorization**: Damped Hessian inverse via Cholesky decomposition for numerical stability
- **Act-order**: Columns quantized in descending Hessian diagonal order for better quality
- **Blocked updates**: Lazy batch error propagation for memory efficiency on large matrices
- **Calibration FFI**: `nsl_gptq_hessian_init`, `nsl_gptq_hessian_add_batch`, `nsl_gptq_hessian_finalize`

### M54b: Bare-Metal Unikernel Boot Stub, Runtime & GPU Init
- **x86_64 boot stub generator**: Multiboot2 header, GDT (64-bit code/data segments), PML4/PDPT page tables (identity-map 4GB), SSE/AVX enable, long mode transition
- **Unikernel runtime**: Bump allocator (lock-free atomic), serial console (COM1 115200 8N1), boot config JSON parser
- **GPU init framework**: PCI bus scan (CF8h/CFCh), NVIDIA device discovery, VFIO passthrough path (cuInit), direct register path (BAR0 MMIO)
- **ELF image builder**: Combines boot stub + compiled code + weights + linker script into single binary

### Documentation
- Updated README.md with new CLI commands (unikernel, ZK), test count (1,558)
- Updated implementation status: 34 production milestones (was 30), 131,800 LOC across 282 files
- Updated CHANGELOG and SPECIFICATION

## [0.9.0] - 2026-03-19

Tagged release (`v0.9.0`): M52 weight-aware compilation (safetensors loader,
sparsity analysis, constant folding), M62 legacy interop (DLPack zero-copy
bridge + C API), M54 unikernel infrastructure, plus memory-safety, numerical
and ZeRO ABI fixes. This marker section was added retroactively by the
item-19 reconciliation (2026-08-25): the release was tagged without a
changelog cut, so its bullets were drafted in the then-current section and
never moved under a `[0.9.0]` heading.

## [0.8.0] - 2026-03-18

### Consolidation & Code Quality
- **CLI flag wiring**: all CompileOptions (--no-autotune, --deterministic, --disable-fusion, --tape-ad, --trace-ops, --nan-analysis, --target) now flow from CLI to compiler
- **Refactored hotspot files**: tensor.rs (5K→6 files), expr.rs (3.5K→6), compiler.rs (2.8K→7), checker.rs (2.6K→8), autodiff.rs (1.8K→3)
- **Error handling**: replaced 14 panics in process spawning and FFI with graceful error codes
- **Parser**: generic trait bounds now parsed (not enforced yet); if-expression limitations documented
- **Deterministic scatter_add**: changed from silent null return to explicit abort with message
- **E2E precision**: float comparison tightened from 4 to 6 decimal places
- **Version**: workspace version aligned to release tags

### Phase 8–9 Infrastructure (analysis + FFI complete, codegen wiring in progress)
- **M45**: Tensor debugger — trace recording, NaN analysis, trace diffing, Chrome export
- **M46**: Reproducibility — determinism checker, kernel variant selection, RNG tracking
- **M48**: Multimodal — PatchEmbed, MelSpectrogram, cross_attention, modality classification
- **M49**: Shape algebra — symbolic dimension solver (equality, divisibility, range proofs)
- **M50**: Sparse tensors — NslSparseTensor, COO/CSR/CSC/BSR format dispatch

## [0.7.0] - 2026-03-18

### Phase 7: Distributed Training
- **M38b**: Linear types codegen — ownership decisions for tensor lifetime
- **M40b**: Source AD extraction — Wengert extraction from AST, backward context
- **M43**: Pipeline parallelism — 1F1B/GPipe scheduling, 3D rank mapping, ZeRO sharding

## [0.6.0] - 2026-03-18

### Phase 6: Deployment & Portability
- **M41**: Disaggregated inference — prefill/decode worker separation, KV transfer
- **M47**: Multi-backend KIR — Kernel IR, PTX backend, GpuTarget, GpuBackend trait
- **M39b**: vmap AST transform — VmapTransformer FnDef→FnDef rewriting
- Snapshot testing (insta) and differential testing infrastructure

## [0.5.0] - 2026-03-18

### Phase 5: Inference Optimization
- **M42**: KV-cache compression — INT8/INT4/FP8, sliding window, H2O eviction
- **M44**: Constrained decoding — compiled FSM, token-level DFA, logit masking

## [0.4.0] - 2026-03-18

### Phase 4 continued
- **M41**: Disaggregated inference (moved to Phase 6 delivery)

## [0.3.0] - 2026-03-17

### Phase 4: Scaling & Optimization (M32-M40)
- **M32**: Mixture of Experts — @moe, top-k gating, capacity routing, aux loss
- **M33**: Speculative Decoding — @speculative, tree attention, rejection sampling
- **M34**: Ring Attention — @context_parallel, cross-GPU sequence parallelism
- **M35**: FP8/AWQ/GPTQ quantization
- **M36**: Memory planning — compile-time liveness analysis, slab allocation
- **M37**: Roofline cost model — per-op FLOP/byte analysis
- **M38a**: Linear types semantics — ownership checker, @shared
- **M39a**: vmap analysis — batch tracking, shape rewriting, matmul classification
- **M40a**: Source AD analysis — Wengert list, adjoint rules, dead gradient elimination

## [0.2.0] - 2026-03-15

### Production Inference & Optimization (M23-M31)

#### M23: Custom Datatypes (BYOD)
- `datatype` block with `@pack`/`@unpack` methods for user-defined numeric formats
- Custom dtype registration with element-wise pack/unpack dispatch
- NslTensor.dtype expanded from u8 to u16 for custom dtype IDs

#### M24: Standalone Export
- `nsl build --standalone` produces zero-dependency native executables
- Embedded weights (bundled in binary) and sidecar weights (.nslweights file)
- WeightProvider abstraction with embedded and mmap backends
- Build-time safetensors reading for weight bundling

#### M25: PagedAttention & Memory Profiling
- Paged KV-cache with BlockAllocator, PageTable, and KvCacheManager
- `@paged_kv` decorator for automatic KV-cache management
- Memory watermark profiler with `--profile-memory` flag
- Chrome tracing JSON output for memory analysis

#### M26: @autotune, Fusion & Kernel Profiling
- `@autotune` decorator with Cartesian product search and build-time caching
- `@fuse` decorator for elementwise fusion chain detection
- Fused PTX synthesis for elementwise op chains
- Kernel profiler with Chrome tracing JSON (`--profile-kernels`)

#### M27: FlashAttention-2
- FlashAttention-2 PTX template synthesis with 5 kernel variants
- `scaled_dot_product_attention` lowering with naive and flash paths
- RoPE cache write kernels and GQA replication
- `@flash_attention`, `@rope`, `@gqa` decorator validation
- Shared memory parameter support in kernel_launch

#### M28: Dynamic Shapes & Bounded Dimensions
- Symbolic dimension tracking with `SymbolicDimTracker`
- Bounded dimension syntax (`SeqLen < 4096`) with parse/semantic/codegen support
- Runtime dimension assertions (`nsl_tensor_assert_dim`, `assert_dim_bound`)
- Dimension unification for Bounded and Computed dimensions

#### M29: Continuous Batching & Serving
- `serve` block language frontend (lexer, AST, parser, semantic, codegen)
- `BatchScheduler` with chunked prefill and `RaggedBatchBuilder`
- `PreemptionManager` with swap/recompute policies
- `InferenceRequest` lifecycle management

#### M30: Tensor Parallelism
- `@shard` decorator for weight distribution across GPUs
- `CollectiveBackend` trait with simulated backend for testing
- SPMD process launcher with `--devices` flag
- Tensor parallel FFI: init, rank, collectives (all-reduce, all-gather, broadcast), destroy
- Weight sharding with `compute_shard_slice` and `copy_shard`

#### M31: Graph-Level Operator Fusion
- `FusionGraph` DAG with ANF node model and consumer counting
- Epilogue fusion: matmul+bias+activation chain detection and PTX synthesis
- Reduction fusion: softmax, layernorm, rmsnorm pattern matching and PTX synthesis
- `@fuse_graph` and `@no_fuse` decorator validation
- `--fusion-report` CLI flag for fusion event logging

### Bug Fixes
- Fix use-after-free in autodiff backward for SumReduce/MeanReduce global reductions
- Add `in_tape_region` guard to suppress tensor temporary cleanup during tape recording
- Fix macOS platform version for Cranelift objects
- Fix macOS linker flags and E2E baselines
- Make interop non-default feature to avoid OpenSSL link dependency
- Numerous clippy warning fixes across all modules

## [0.1.0] - 2026-03-12

### Language Features
- Indentation-based syntax with Python-familiar keywords
- Pipe operator (`|>`) for model op chaining
- `let`/`const` variable declarations with type inference
- `fn` functions with named/default parameters
- `model` keyword for neural network definitions
- `grad` keyword for tape-based automatic differentiation
- `train` block DSL with declarative data/optimizer/scheduler
- `quant` block for INT4/INT8 weight quantization
- `kernel` keyword for custom GPU kernels (PTX codegen)
- Compile-time tensor shape checking with named dimensions
- `@no_grad`, `@checkpoint`, `@backward`, `@test` decorators
- Import system with multi-file compilation

### Standard Library
- **nsl.nn**: Linear, Embedding, Conv2d, MaxPool2d, LayerNorm, RMSNorm, Dropout, Attention, TransformerBlock
- **nsl.nn.activations**: relu, gelu, silu, sigmoid, tanh, softmax, elu
- **nsl.nn.losses**: mse_loss, l1_loss, cross_entropy, bce_loss
- **nsl.optim**: SGD, Adam, AdamW, Lion, Muon, SOAP
- **nsl.optim.schedulers**: constant_lr, step_lr, exponential_lr, linear_decay, cosine_anneal, warmup_cosine, one_cycle
- **nsl.tokenize**: byte_tokenizer, BPE encode/decode
- **nsl.data**: JSONL/CSV/mmap DataLoader with batching, shuffling, sequence packing
- **nsl.inference**: topk, multinomial, argmax, autoregressive generation
- **nsl.quant**: quantize/dequantize (INT4/INT8)
- **nsl.compat**: safetensors load/save, HuggingFace model loading, ONNX export

### Tooling
- `nsl run` -- compile and execute NSL programs
- `nsl build` -- compile to native executable
- `nsl check` -- type checking and semantic analysis
- `nsl test` -- run `@test` annotated functions
- `nsl export` -- ONNX model export
- `nsl fmt` -- code formatter
- `nsl init` -- project scaffolding

### GPU Support
- CUDA backend with 15 PTX kernels (elementwise ops + matmul)
- `kernel` keyword for custom GPU ops
- Device transfer (`.to(cuda)`, `.to(cpu)`)
- Unified memory via cuMemAllocManaged

### Interop
- Safetensors read/write
- HuggingFace Hub model loading (single + sharded)
- ONNX export

### Known Limitations
- No package manager or dependency resolution
- No PyTorch FFI (`to_torch`/`from_torch`)
- No distributed multi-GPU training (DDP)
- No REPL
- CUDA required for GPU features (no ROCm/Metal)
- Windows requires Visual Studio Build Tools for linking

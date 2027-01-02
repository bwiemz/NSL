---
name: neuralscript
description: NeuralScript (NSL) canonical language, compiler CLI, effect/error model, and standard library skill generated directly from the toolchain.
---

# NeuralScript (`nsl`) Toolchain Skill

> Auto-generated from `clap` CLI, `nsl-semantic` builtins, and `stdlib/nsl/**`. Do not hand-edit; regenerate with `nsl doc skill > SKILL.md`.

## Canonical R2 Idioms (Write This / Not)

| Write this | Not | Rule / Code |
|---|---|---|
| `Tensor<[B, S, D], bf16>` | `Tensor<[b="B", s="S", d="D"], bf16>` | Bare symbolic dims (`E0201`) |
| `param w: Tensor<[D, D], bf16>` | `w: Param<[D, D], bf16>` | Model field modifier (`E0202`/`W0204`) |
| `buffer inv_freq: Tensor<[D], f32>` | `inv_freq: Buffer<[D], f32>` or `_`-prefix magic | Explicit non-trainable buffer (`E0202`) |
| `fn f() -> T needs { Fs } fails { IoError }:` | `fn f() needs { Fs } -> T:` | Post-return `needs`/`fails` order (`E0210`) |
| `provide { Fs }:` / `with grad:` / `with no_grad:` | Global ambient toggles | Scoped capabilities & AD contexts |
| `x?`, `expr catch { Pat => val }`, `opt ?? default` | Unchecked panics | Structured failure propagation & handling |
| `train(model: m, optimizer: AdamW(lr: 3e-4, wd: 0.01), precision: bf16):` + `step(batch): return loss` | Legacy `loss = ...` without return | Unified training block (`precision: bf16` targets pre-norm SwiGLU/attention with `--source-ad`) |
| `let (loss, dw) = grad(w):` | `grad(w) -> (dw):` | Explicit gradient block syntax |
| `assert(cond, "msg")` / `assert cond` / `assert_close(a, b, tol)` | `assert_eq` on tensors | Use `assert_close` for tensors; `assert` works in both call and statement forms |
| `x.reshape([...])`, `x.transpose(0, 1)`, `x.slice(...)` or free `reshape`/`transpose`/`slice`/`cat`/`stack`/`unsqueeze`/`squeeze` | Calling unlisted aliases | Both tensor methods and free functions are supported |

## Canonical Training, Data Loading & Autodiff

- `load_mmap(path, dtype_tag)`: memory-map binary shard (`0` = `f64`, `1` = `f32`, `2` = `i32`, `3` = `u16` tokens), `needs { Fs }`.
- `DataLoader(tokens, batch_size=..., seq_len=..., shuffle=false, drop_last=true)`: batch iterator (`for batch in loader:`).
- Stdlib losses (`from nsl.nn.losses import cross_entropy, mse_loss, l1_loss, bce_loss`) and pure layers (`from nsl.nn.norms import RMSNorm, LayerNorm`, `from nsl.nn.linear import Linear`) are `Pure` (`fn main()` may omit `needs` for ambient host capabilities, or declare exact `needs { Io }`).
- `train(...)` sections: `optimizer: AdamW(...)` (header or indented; no stdlib import needed), optional `scheduler: warmup_cosine(warmup_steps=..., total_steps=..., min_lr=...)` / `cosine_anneal(...)` / `constant_lr()` (omit `scheduler:` for fixed base LR), `step(batch): return loss`, `callbacks: on_step(step, loss):`.
- Inside `callbacks: on_step(step, loss):`, `step` is `int` and `loss` is `Tensor` — extract a scalar via `let loss_val = loss.item()` and print with `print(loss.item())` or `print(loss)`.
- Assertions: `assert(cond, "msg")`, statement-form `assert cond` / `assert cond, "msg"`, `assert_eq(a, b)` (scalars/strings/containers), `assert_close(a, b, tol)` or `assert_close(a, b, rtol, atol)` (tensors).
- Explicit gradients: `let (loss, dw) = grad(w):` (`needs { Grad }`); `with grad:` / `with no_grad:`. A `grad(...)` block MUST end with the bare scalar loss expression (e.g. `sum(y)`), NOT `let loss = ...` or `return ...`.

```nsl
fn step_grad(x: Tensor<[2, 4], f32>, w: Tensor<[4, 4], f32>) -> Tensor<[4, 4], f32> needs { Grad }:
    let (loss, dw) = grad(w):
        let y = x @ w
        sum(y * y)
    return dw
```

## CLI Subcommands (Live `clap` Surface)

- `nsl check`
- `nsl run`
- `nsl build`
- `nsl test`
- `nsl export`
- `nsl convert`
- `nsl new`
- `nsl init`
- `nsl bench`
- `nsl guide`
- `nsl map`
- `nsl show`
- `nsl fmt`
- `nsl debug`
- `nsl profile`
- `nsl autotune`
- `nsl ptx-metadata`
- `nsl env`
- `nsl env list`
- `nsl env current`
- `nsl doc`
- `nsl doc cli`
- `nsl doc stdlib`
- `nsl doc skill`
- `nsl doc llms`
- `nsl abi`
- `nsl abi python`

## Agent Discovery Commands

- `nsl guide [topic] [--format json]` — offline indexed language guides (`quickstart`, `tensors`, `models`, `effects`, `errors`, `training`, `ownership`, `interop`, `syntax`)
- `nsl map [--sig PATTERN] [--module MOD] [--effect EFF] [--format json]` — search typed builtin & stdlib signatures
- `nsl show --docs <symbol> [--format json]` — inspect full signature, effects, and doc comments
- `nsl check --format json <file>` / `nsl test --format json <file>` — structured diagnostics (`code`, `rule`, `suggestion`; exit code `2` on 0 matching tests)

## Builtin Functions & Effects

| Symbol | Signature | Effects | Summary |
|---|---|---|---|
| `zeros` | `fn zeros(shape: list<int>) -> Tensor<_, f32>` | `Pure` | Create a zero-initialized tensor on CPU. |
| `ones` | `fn ones(shape: list<int>) -> Tensor<_, f32>` | `Pure` | Create a one-initialized tensor on CPU. |
| `full` | `fn full(shape: list<int>, value: float) -> Tensor<_, f32>` | `Pure` | Create a tensor filled with `value`. |
| `empty` | `fn empty(shape: list<int>) -> Tensor<_, f32>` | `Pure` | Allocate an uninitialized tensor. |
| `rand` | `fn rand(shape: list<int>) -> Tensor<_, f32>` | `Random` | Create a uniform [0, 1) random tensor. |
| `randn` | `fn randn(shape: list<int>) -> Tensor<_, f32>` | `Random` | Create a standard normal random tensor. |
| `arange` | `fn arange(start: int, stop: int, step: int) -> Tensor<_, f32>` | `Pure` | Create a 1D arithmetic sequence tensor. |
| `matmul` | `fn matmul(a: Tensor, b: Tensor) -> Tensor` | `Pure` | Matrix multiplication (supports batched 3D/4D broadcasting). |
| `sum` | `fn sum(x: Tensor, dim: int, keepdim: bool) -> Tensor` | `Pure` | Sum tensor elements globally or along `dim`. |
| `mean` | `fn mean(x: Tensor, dim: int, keepdim: bool) -> Tensor` | `Pure` | Arithmetic mean globally or along `dim`. |
| `max` | `fn max(x: Tensor, dim: int) -> Tensor` | `Pure` | Maximum value across tensor or dimension. |
| `min` | `fn min(x: Tensor, dim: int) -> Tensor` | `Pure` | Minimum value across tensor or dimension. |
| `argmax` | `fn argmax(x: Tensor, dim: int) -> Tensor<_, i64>` | `Pure` | Indices of maximum values along `dim`. |
| `reshape` | `fn reshape(x: Tensor, shape: list<int>) -> Tensor` | `Pure` | Reshape tensor to `shape` (one `-1` dimension allowed); also `x.reshape(shape)`. |
| `transpose` | `fn transpose(x: Tensor, d0: int, d1: int) -> Tensor` | `Pure` | Swap dimensions `d0` and `d1`; also `x.transpose(d0, d1)`. |
| `cat` | `fn cat(tensors: list<Tensor>, dim: int) -> Tensor` | `Pure` | Concatenate tensors along `dim` (alias `tensor_cat`). |
| `stack` | `fn stack(tensors: list<Tensor>, dim: int) -> Tensor` | `Pure` | Stack tensors along a new dimension `dim`. |
| `slice` | `fn slice(x: Tensor, dim: int, start: int, end: int) -> Tensor` | `Pure` | Slice `x` along `dim` from `start` to `end` (alias `tensor_slice`; also `x.slice(dim, start, end)`). |
| `unsqueeze` | `fn unsqueeze(x: Tensor, dim: int) -> Tensor` | `Pure` | Insert size-1 axis at `dim`; also `x.unsqueeze(dim)`. |
| `squeeze` | `fn squeeze(x: Tensor, dim: int) -> Tensor` | `Pure` | Remove size-1 axis at `dim` (or all size-1 axes via `squeeze(x)` / `x.squeeze(...)`). |
| `contiguous` | `fn contiguous(x: Tensor) -> Tensor` | `Pure` | Return contiguous tensor copy if strided; also `x.contiguous()`. |
| `relu` | `fn relu(x: Tensor) -> Tensor` | `Pure` | Rectified linear unit activation. |
| `gelu` | `fn gelu(x: Tensor) -> Tensor` | `Pure` | Gaussian error linear unit activation. |
| `silu` | `fn silu(x: Tensor) -> Tensor` | `Pure` | Sigmoid linear unit (Swish) activation. |
| `sigmoid` | `fn sigmoid(x: Tensor) -> Tensor` | `Pure` | Logistic sigmoid activation. |
| `tanh` | `fn tanh(x: Tensor) -> Tensor` | `Pure` | Hyperbolic tangent activation. |
| `softmax` | `fn softmax(x: Tensor, dim: int) -> Tensor` | `Pure` | Normalized exponential softmax along `dim`. |
| `log_softmax` | `fn log_softmax(x: Tensor, dim: int) -> Tensor` | `Pure` | Logarithm of softmax along `dim`. |
| `layernorm` | `fn layernorm(x: Tensor, weight: Tensor, bias: Tensor, eps: float) -> Tensor` | `Pure` | Layer normalization. |
| `rmsnorm` | `fn rmsnorm(x: Tensor, weight: Tensor, eps: float) -> Tensor` | `Pure` | Root mean square layer normalization. |
| `embedding_lookup` | `fn embedding_lookup(table: Tensor, indices: Tensor) -> Tensor` | `Pure` | Lookup embeddings by integer token IDs. |
| `exp` | `fn exp(x: Tensor) -> Tensor` | `Pure` | Element-wise natural exponential. |
| `log` | `fn log(x: Tensor) -> Tensor` | `Pure` | Element-wise natural logarithm. |
| `sqrt` | `fn sqrt(x: Tensor) -> Tensor` | `Pure` | Element-wise square root. |
| `sin` | `fn sin(x: Tensor) -> Tensor` | `Pure` | Element-wise sine. |
| `cos` | `fn cos(x: Tensor) -> Tensor` | `Pure` | Element-wise cosine. |
| `abs` | `fn abs(x: Tensor) -> Tensor` | `Pure` | Element-wise absolute value. |
| `sign` | `fn sign(x: Tensor) -> Tensor` | `Pure` | Element-wise sign (-1, 0, +1). |
| `clamp` | `fn clamp(x: Tensor, min: float, max: float) -> Tensor` | `Pure` | Clamp tensor values into [min, max]. |
| `print` | `fn print(value: _) -> void needs { Io }` | `Io` | Write formatted value to stdout. |
| `read_file` | `fn read_file(path: str) -> str needs { Fs } fails { IoError }` | `Fs` | Read UTF-8 text file from disk. |
| `write_file` | `fn write_file(path: str, content: str) -> void needs { Fs } fails { IoError }` | `Fs` | Write UTF-8 text file to disk. |
| `model_save` | `fn model_save(model: Model, path: str) -> void needs { Fs } fails { IoError }` | `Fs` | Save model checkpoint/safetensors to `path`. |
| `model_load` | `fn model_load(model: Model, path: str) -> void needs { Fs, Mutation } fails { IoError }` | `Fs, Mutation` | Load model weights from `path` into `model` in place. |
| `save_safetensors` | `fn save_safetensors(weights: dict<str, Tensor>, path: str) -> void needs { Fs } fails { IoError }` | `Fs` | Save tensor dictionary to a `.safetensors` file at `path`. |
| `load_safetensors` | `fn load_safetensors(path: str, device: int = 0) -> dict<str, Tensor> needs { Fs } fails { IoError }` | `Fs` | Load tensor dictionary from a `.safetensors` file (`0` = CPU, `1` = CUDA). |
| `load_mmap` | `fn load_mmap(path: str, dtype: int) -> Tensor needs { Fs } fails { IoError }` | `Fs` | Memory-map a flat binary token/tensor shard (`0` = f64, `1` = f32, `2` = i32, `3` = u16 tokens). |
| `DataLoader` | `fn DataLoader(data: Tensor, batch_size: int = 32, seq_len: int = 128, shuffle: bool = false, drop_last: bool = true) -> list<dict<str, Tensor>>` | `Pure` | Create streaming batch iterator over tokenized/packed tensor data. |
| `len` | `fn len(x: _) -> int` | `Pure` | Length of list, dict, or string (use `x.shape` for tensors). |
| `range` | `fn range(start: int, stop: int) -> list<int>` | `Pure` | Integer sequence. |
| `assert` | `fn assert(cond: bool, msg: str = "assertion failed") -> void` | `Pure` | Abort if `cond` is false (`assert(cond, "msg")`, `assert cond`, or `assert cond, "msg"`). |
| `assert_eq` | `fn assert_eq(a: _, b: _) -> void` | `Pure` | Assert two scalars, strings, or containers are equal (use `assert_close` for tensors). |
| `assert_close` | `fn assert_close(a: Tensor, b: Tensor, tol: float = 1e-5, atol: float = 1e-5) -> void` | `Pure` | Assert tensors `a` and `b` are close (`assert_close(a, b, tol)` or `assert_close(a, b, rtol, atol)`). |
| `clock` | `fn clock() -> float` | `Pure` | Monotonic wall-clock time in seconds. |
| `gpu_peak_bytes` | `fn gpu_peak_bytes() -> int needs { Gpu }` | `Gpu` | Peak allocated CUDA VRAM in bytes. |

## Standard Library Modules (`stdlib/nsl/**`)

### `nsl.compat` (`nsl/compat.nsl`)

Interoperability with external ML frameworks — safetensors, HuggingFace

- `fn compat_version() -> int`

### `nsl.data.loader` (`nsl/data/loader.nsl`)

Data loading and input pipelines.

- `fn data_version() -> int`

### `nsl.inference.generate` (`nsl/inference/generate.nsl`)

Autoregressive text generation.

- `@no_grad fn _decode_next_token_ng(logits: Tensor, past_tokens: Tensor, temperature: float, top_k: int, top_p: float, repetition_penalty: float) -> Tensor`
- `fn decode_next_token(logits: Tensor, past_tokens: Tensor, temperature: float, top_k: int, top_p: float, repetition_penalty: float) -> Tensor`
- `@no_grad fn _append_token_ng(tokens: Tensor, next_token: Tensor) -> Tensor`
- `fn append_token(tokens: Tensor, next_token: Tensor) -> Tensor`
- `@no_grad fn _generate_ng(forward_fn: (Tensor) -> Tensor, prompt: Tensor, max_tokens: int, temperature: float, top_k: int) -> Tensor`
- `fn generate(forward_fn: (Tensor) -> Tensor, prompt: Tensor, max_tokens: int, temperature: float, top_k: int) -> Tensor`
- `@no_grad fn _generate_cached_ng(step_fn: (Tensor, Tensor, Tensor, bool) -> (Tensor, Tensor, Tensor), prompt: Tensor, max_tokens: int, temperature: float, top_k: int, top_p: float, eos_id: int, repetition_penalty: float) -> Tensor`
- `fn generate_cached(step_fn: (Tensor, Tensor, Tensor, bool) -> (Tensor, Tensor, Tensor), prompt: Tensor, max_tokens: int, temperature: float, top_k: int, top_p: float, eos_id: int, repetition_penalty: float) -> Tensor`

### `nsl.inference.sampling` (`nsl/inference/sampling.nsl`)

Token sampling strategies for generation.

- `fn sample_top_k(logits: Tensor, k: int, temperature: float) -> Tensor`
- `fn sample_top_p(logits: Tensor, p: float, temperature: float) -> Tensor`
- `fn sample_greedy(logits: Tensor) -> Tensor`
- `fn apply_repetition_penalty(logits: Tensor, past_tokens: Tensor, penalty: float) -> Tensor`
- `fn sample_token(logits: Tensor, temperature: float, top_k: int, top_p: float) -> Tensor`

### `nsl.io` (`nsl/io.nsl`)

Console input.

- `fn input(prompt: str) -> str`

### `nsl.math` (`nsl/math.nsl`)

Scalar helpers that NSL does not provide as builtins.

- `fn clamp(x: float, lo: float, hi: float) -> float`
- `fn lerp(a: float, b: float, t: float) -> float`
- `fn sign(x: float) -> float`
- `fn max_val(a: float, b: float) -> float`
- `fn min_val(a: float, b: float) -> float`

### `nsl.nn.activations` (`nsl/nn/activations.nsl`)

Named wrappers over the activation builtins.

- `fn relu_act(x: Tensor) -> Tensor`
- `fn gelu_act(x: Tensor) -> Tensor`
- `fn silu_act(x: Tensor) -> Tensor`
- `fn sigmoid_act(x: Tensor) -> Tensor`
- `fn tanh_act(x: Tensor) -> Tensor`
- `fn softmax_act(x: Tensor, dim: int) -> Tensor`

### `nsl.nn.attention` (`nsl/nn/attention.nsl`)

Reference multi-head self-attention.

- `model Attention(dim: int, num_heads: int)`

### `nsl.nn.decoder` (`nsl/nn/decoder.nsl`)

Modern decoder building blocks: SwiGLU FFN, QK-Norm grouped-query attention

- `model SwiGLUFFN(d_model: int, d_ff: int, dropout_p: float, n_layers: int)`
- `model GQAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float, n_layers: int)`
- `model DecoderBlock(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, d_ff: int, dropout_p: float, n_layers: int)`

### `nsl.nn.dropout` (`nsl/nn/dropout.nsl`)

Dropout regularisation.

- `model Dropout(p: float)`

### `nsl.nn.gqa` (`nsl/nn/gqa.nsl`)

Grouped-query attention — the production attention block.

- `model GroupedQueryAttention(d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, dropout_p: float, max_seq_len: int, rope_theta: float, n_layers: int)`

### `nsl.nn.layers` (`nsl/nn/layers.nsl`)

The dense building blocks: projection, embedding table, and the

- `model Linear(in_features: int, out_features: int)`
- `model Embedding(vocab_size: int, embed_dim: int)`
- `model MLP(in_features: int, hidden: int, out_features: int)`

### `nsl.nn.losses` (`nsl/nn/losses.nsl`)

Loss functions for training and distillation.

- `fn mse_loss(pred: Tensor, target: Tensor) -> Tensor`
- `fn l1_loss(pred: Tensor, target: Tensor) -> Tensor`
- `fn cross_entropy(logits: Tensor, targets: Tensor) -> Tensor`
- `fn cross_entropy_per_token(logits: Tensor, targets: Tensor) -> Tensor`
- `fn token_log_probs(logits: Tensor, targets: Tensor) -> Tensor`
- `fn bce_loss(pred: Tensor, target: Tensor) -> Tensor`
- `fn fused_linear_ce(x: Tensor, W: Tensor, bias: Tensor, targets: Tensor) -> Tensor`
- `fn fused_linear_ce_nobias(x: Tensor, W: Tensor, targets: Tensor) -> Tensor`
- `fn fused_kl_ce(x_s: Tensor, W_s: Tensor, bias_s: Tensor, x_t: Tensor, W_t: Tensor, bias_t: Tensor, targets: Tensor, alpha: float, temperature: float) -> Tensor`

### `nsl.nn.norms` (`nsl/nn/norms.nsl`)

Normalisation layers.

- `model LayerNorm(dim: int)`
- `model RMSNorm(dim: int)`

### `nsl.nn.position` (`nsl/nn/position.nsl`)

Learned absolute position embeddings.

- `model PositionalEmbedding(max_seq: int, dim: int)`

### `nsl.nn.rope` (`nsl/nn/rope.nsl`)

Rotary position embeddings.

- `fn rope_freq_table(dim: int, max_seq_len: int, theta: float) -> Tensor`
- `fn rope_freq_table_scaled(dim: int, max_seq_len: int, theta: float, ntk_factor: float) -> Tensor`
- `model RotaryEmbedding(dim: int, max_seq_len: int, theta: float)`

### `nsl.nn.transformer` (`nsl/nn/transformer.nsl`)

A single transformer block.

- `model TransformerBlock(dim: int, num_heads: int)`

### `nsl.optim.adam` (`nsl/optim/adam.nsl`)

Adam (Kingma & Ba, 2015), without weight decay.

- `fn adam_step(param: Tensor, gradient: Tensor, m: Tensor, v: Tensor, lr: float, beta1: float, beta2: float, eps: float, weight_decay: float, t: float)`

### `nsl.optim.adamw` (`nsl/optim/adamw.nsl`)

AdamW: Adam with decoupled weight decay (Loshchilov & Hutter, 2019).

- `fn adamw_step(param: Tensor, gradient: Tensor, m: Tensor, v: Tensor, lr: float, beta1: float, beta2: float, eps: float, weight_decay: float, t: float)`

### `nsl.optim.lion` (`nsl/optim/lion.nsl`)

Lion (EvoLved Sign Momentum; Chen et al., 2023): the update is the

- `fn lion_step(param: Tensor, gradient: Tensor, m: Tensor, lr: float, beta1: float, beta2: float, weight_decay: float)`

### `nsl.optim.muon` (`nsl/optim/muon.nsl`)

Muon: momentum orthogonalized by Newton-Schulz, with AdamW routing.

- `fn muon_orthogonalize(g: Tensor, ns_steps: float) -> Tensor`
- `fn muon_step(param: Tensor, gradient: Tensor, m: Tensor, v: Tensor, adamw_route: float, lr: float, adamw_lr: float, momentum: float, beta1: float, beta2: float, eps: float, weight_decay: float, nesterov: bool, ns_steps: float, t: float)`

### `nsl.optim.schedulers` (`nsl/optim/schedulers.nsl`)

Learning-rate schedules: `(base_lr, step, ...) -> lr`.

- `fn constant_lr(base_lr: float, step: float) -> float`
- `fn step_lr(base_lr: float, step: float, step_size: float, gamma: float) -> float`
- `fn exponential_lr(base_lr: float, step: float, gamma: float) -> float`
- `fn linear_decay(base_lr: float, step: float, total_steps: float, end_factor: float) -> float`
- `fn cosine_anneal(base_lr: float, step: float, t_max: float, eta_min: float) -> float`
- `fn warmup_cosine(base_lr: float, step: float, warmup_steps: float, total_steps: float, min_lr: float) -> float`
- `fn warmup_stable_decay(base_lr: float, step: float, warmup_steps: float, total_steps: float, decay_steps: float, min_lr: float) -> float`
- `fn one_cycle(base_lr: float, step: float, max_lr: float, total_steps: float, pct_start: float) -> float`

### `nsl.optim.sgd` (`nsl/optim/sgd.nsl`)

Stochastic gradient descent with momentum, dampening, decoupled weight

- `fn sgd_step(param: Tensor, gradient: Tensor, velocity: Tensor, lr: float, momentum: float, dampening: float, weight_decay: float, nesterov: bool)`

### `nsl.optim.soap` (`nsl/optim/soap.nsl`)

SOAP (Vyas et al., 2024), diagonal form.

- `fn soap_step(param: Tensor, gradient: Tensor, m: Tensor, v: Tensor, lr: float, beta1: float, beta2: float, eps: float, t: float)`

### `nsl.peft` (`nsl/peft.nsl`)

Parameter-efficient fine-tuning surface.

- `model WrgaAdapter()`
- `model LoRALinear(d_in: int, d_out: int, rank: int, alpha: float)`
- `model GatedLoRA(d_in: int, d_out: int, rank: int)`

### `nsl.quant.ops` (`nsl/quant/ops.nsl`)

Quantization entry points.

- `fn _dtype_code(dtype: str) -> int`
- `fn _gran_code(granularity: str) -> int`
- `fn quantize(t: Tensor, dtype: str, granularity: str, axis: int, group_size: int) -> QuantizedTensor`
- `fn quantize_mse(t: Tensor, dtype: str, granularity: str, axis: int, group_size: int) -> QuantizedTensor`
- `fn quantize_calibrated(w: Tensor, calib_data: Tensor, dtype: str, granularity: str, axis: int, group_size: int, samples: int) -> QuantizedTensor`
- `fn dequantize(qt: QuantizedTensor) -> Tensor`
- `fn matmul_quantized(x: Tensor, qw: QuantizedTensor) -> Tensor`
- `fn qtensor_to_device(qt: QuantizedTensor, device: int) -> QuantizedTensor`
- `fn qtensor_memory_bytes(qt: QuantizedTensor) -> int`
- `fn save_quantized_safetensors(weights_dict: dict<str, QuantizedTensor>, path: str)`
- `fn load_quantized_safetensors(path: str, device: int) -> dict<str, QuantizedTensor>`
- `fn _fake_quant_mode(dtype: str) -> int`
- `fn fake_quant(x: Tensor, dtype: str, group_size: int) -> Tensor`
- `fn fake_quant_ste(x: Tensor, dtype: str, group_size: int, clip_grad: int) -> Tensor`

### `nsl.tokenize.tokenizer` (`nsl/tokenize/tokenizer.nsl`)

Tokenizer handles.

- `fn create_byte_tokenizer() -> int`
- `fn encode(tok: int, text: str) -> Tensor`
- `fn decode(tok: int, ids: Tensor) -> str`
- `fn vocab_size(tok: int) -> int`
- `fn save(tok: int, path: str)`
- `fn load(path: str) -> int`


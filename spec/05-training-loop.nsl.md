# Section 5 — Training Loop & Optimization

## Design Rationale

PyTorch training loops are boilerplate-heavy: 40+ lines of repetitive code for `zero_grad`,
`forward`, `loss`, `backward`, `clip`, `step`, `scheduler.step`, `logging`, `checkpointing` —
repeated in every project. NSL's `train` block is a first-class construct that encapsulates
the entire training pipeline with declarative configuration. The compiler can optimize the
entire loop holistically (e.g., fusing optimizer steps with gradient computation, overlapping
data loading with computation).

## Train Block Grammar

```ebnf
train_block     ::= 'train' '(' train_config ')' ':' INDENT train_body DEDENT
train_config    ::= config_entry (',' config_entry)*
config_entry    ::= train_key '=' expression
train_key       ::= 'model' | 'epochs' | 'grad_accumulation' | 'grad_clip'
                  | 'checkpoint_save' | 'checkpoint_every' | 'checkpoint_load'
                  | 'schedule_unit' | 'precision' | 'param_dtype' | 'gemm_dtype'
(* Values are constrained beyond this grammar: epochs, grad_accumulation and
   checkpoint_every must be positive integer LITERALS (a variable or config
   reference is a compile error), grad_clip a positive number, and
   checkpoint_save/checkpoint_every must appear together. schedule_unit,
   precision, param_dtype and gemm_dtype are string literals; see "Storage and
   GEMM arithmetic" below. *)
train_body      ::= (train_stmt NEWLINE)*
train_stmt      ::= 'data' ':' data_config
                   | 'optimizer' ':' optim_config
                   | 'scheduler' ':' sched_config
                   | 'loss' ':' loss_def
                   | 'step' ':' INDENT step_body DEDENT
                   | 'callbacks' ':' callback_list
                   | 'eval' ':' INDENT eval_body DEDENT
                   | statement

optim_config    ::= optim_type '(' optim_params ')'
optim_type      ::= 'Adam' | 'AdamW' | 'SGD' | 'Lion' | 'Muon' | 'SOAP'

sched_config    ::= sched_type '(' sched_params ')'
sched_type      ::= 'WarmupCosine' | 'CosineAnneal' | 'LinearDecay' | 'OneCycle'
                   | 'ConstantLR' | 'StepLR' | 'ExponentialLR'

# Distributed training annotations
distribute_ann  ::= 'distribute' '(' dist_config ')'
dist_config     ::= 'strategy' '=' dist_strategy (',' dist_params)*
dist_strategy   ::= 'ddp' | 'fsdp' | 'pipeline' | 'tensor_parallel' | 'zero3'
```

## Storage and GEMM arithmetic

Three header keys choose how a source-AD train step stores and multiplies.
Each is arithmetic: it is recorded in the execution fingerprint, so a resume
under a different value aborts. Every train block of a program must agree.

- `precision="bf16"` stores the planned activations and activation gradients
  bf16 (rounded once from f32 arithmetic) and runs the GEMMs on bf16 operands.
  Parameters, gradients and optimizer state stay f32. The default is `"f32"`.
- `param_dtype="bf16-split"` (needs `precision="bf16"`) stores each weight
  matrix that only GEMMs read as its bf16 image beside the f32 master's low
  16 bits, instead of an f32 parameter plus a bf16 copy for the GEMMs.
- `gemm_dtype="mxfp8"` (needs `precision="bf16"`, compute capability 10.0 or
  newer) runs every GEMM that reads a weight matrix (the forward, the input
  gradient and the fused weight gradient) on E4M3 operands with one UE8M0
  scale per 32 elements along K, accumulating in f32. The LM head and
  attention stay bf16. On a GPU without MXFP8 the run stops instead of
  multiplying bf16 under a fingerprint that says MXFP8. It is refused beside
  `param_dtype=`, which would save nothing: under MXFP8 the GEMMs read MXFP8
  images of the f32 weights, not the bf16 copy `param_dtype=` removes. The
  default is `"bf16"`.

## Checkpointing and resume (shipped, item 8 — 2026-08-19)

`checkpoint_save=` / `checkpoint_every=` / `checkpoint_load=` are first-class
config keys. The `.optim` sidecar (v2) carries the optimizer moments, the
step counter, the training epoch, the DataLoader's epoch and delivery slot, a
corpus/geometry fingerprint, and every RNG stream's state — a resumed run
CONTINUES the data stream and dropout masks, and REFUSES when the corpus,
geometry, shuffle seed or loader presence drifted. `epochs` is the TOTAL for
the run under resume, not "how many more". A checkpoint also records an
execution fingerprint: resuming under a build whose arithmetic differs
ABORTS; placement differences warn. The RESOLVED optimizer/scheduler/train
config is identity too (item 4): drift in betas/weight-decay/accumulation
refuses outright; lr/schedule/clip drift refuses unless
`NSL_RESUME_ALLOW_TRAJECTORY_DRIFT=1` converts it to a loud acknowledgment. (The full contract, including the
`model_load(...)` weights-only escape hatch, is restated in the distill
section below.)

## Built-in Optimizers

An argument the program leaves out takes the value shown here. For `Adam` and
`AdamW` these are also PyTorch's defaults. `SGD`'s are too except `lr`, which
is 0.001 in PyTorch.

| Optimizer | Constructor                                                          | Description                              |
|-----------|----------------------------------------------------------------------|------------------------------------------|
| `Adam`    | `Adam(lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8)`                   | Adam without weight decay (`weight_decay`/`no_decay` refused — use AdamW) |
| `AdamW`   | `AdamW(lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, no_decay=[])` | Adam with decoupled weight decay; `no_decay=[role...]` exempts parameter roles from decay |
| `SGD`     | `SGD(lr=0.01, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=false)` | Stochastic gradient descent              |
| `Lion`    | `Lion(lr=1e-4, beta1=0.9, beta2=0.99, weight_decay=0.0)`            | Google Brain's Lion optimizer            |
| `Muon`    | `Muon(lr=0.02, momentum=0.95, nesterov=true, ns_steps=5, adamw_lr=lr, weight_decay=0.0)` | Mixed Muon/AdamW: Newton-Schulz orthogonalized momentum on rank-2 hidden weights; AdamW (beta1/beta2/eps args) on embeddings, the LM head and non-rank-2 params |
| `SOAP`    | `SOAP(lr=1e-3, beta1=0.95, beta2=0.95, eps=1e-8)`                   | SOAP preconditioned optimizer            |

## Built-in Schedulers

| Scheduler       | Constructor                                                    | Description                              |
|-----------------|----------------------------------------------------------------|------------------------------------------|
| `CosineAnneal`  | `CosineAnneal(t_max=1000, eta_min=0.0)`                        | Cosine annealing                         |
| `WarmupCosine`  | `WarmupCosine(warmup_steps=100, total_steps=1000, min_lr=1e-5)` | Linear warmup then cosine decay          |
| `LinearDecay`   | `LinearDecay(total_steps=1000, end_factor=0.0)`                | Linear learning rate decay               |
| `OneCycle`      | `OneCycle(max_lr=10*lr, total_steps=1000, pct_start=0.3)`      | 1cycle policy (super-convergence); `max_lr` defaults to 10x the optimizer lr |
| `StepLR`        | `StepLR(step_size=10, gamma=0.1)`                              | Decay by gamma every step_size steps     |
| `ConstantLR`    | `ConstantLR()`                                                 | No scheduling (constant LR)             |

## 5 Complete Training Loop Examples

### Example 1: Simple Image Classifier Training

```nsl
## Train a CNN image classifier on CIFAR-10 with standard settings.
## This demonstrates the minimal train block syntax.

model CNN:
    conv1: Conv2d = Conv2d(3, 32, kernel=3, padding=1)
    conv2: Conv2d = Conv2d(32, 64, kernel=3, padding=1)
    pool: MaxPool2d = MaxPool2d(2)
    fc1: Linear = Linear(64 * 8 * 8, 256)
    fc2: Linear = Linear(256, 10)

    fn forward(x: Tensor<[batch, 3, 32, 32], fp32>) -> Tensor<[batch, 10], fp32>:
        let h = self.conv1(x) |> relu |> self.pool
        let h = self.conv2(h) |> relu |> self.pool
        let h = h.flatten(start_dim=1)
        return self.fc1(h) |> relu |> self.fc2

let cnn = CNN().to(cuda)
let dataset = nsl.data.CIFAR10(root="./data", train=true)

train(model=cnn, epochs=20):
    # Data configuration
    data:
        source = dataset
        batch_size = 128
        shuffle = true
        num_workers = 4

    # Optimizer and scheduler
    optimizer: SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler: StepLR(step_size=7, gamma=0.1)

    # Training step — called for each batch
    step(batch):
        let (images, labels) = batch
        let logits = model.forward(images)
        loss = cross_entropy(logits, labels)

    # Evaluation — called at end of each epoch
    eval(epoch):
        let test_data = nsl.data.CIFAR10(root="./data", train=false)
        let accuracy = evaluate_accuracy(model, test_data)
        log.metric("test_accuracy", accuracy)
        if accuracy > 0.93:
            model.save(f"best_cnn_epoch{epoch}.nslm")
```

### Example 2: LLM Pre-training with Mixed Precision and Gradient Accumulation

```nsl
## Pre-train a transformer language model with full production settings:
## BF16 mixed precision, gradient accumulation, cosine scheduler with warmup,
## gradient clipping, and periodic checkpointing.

let llm = TransformerDecoder(
    vocab_size=50257, d_model=768, n_layers=12, n_heads=12, d_ff=3072
).to(cuda)

let corpus = dataset("webtext"):
    source = nsl.data.MemoryMapped("data/openwebtext.bin")
    sequence_length = 2048
    packing = true    # pack multiple documents into one sequence

train(
    model=llm,
    epochs=1,
    grad_accumulation=8,                # 8 micro-batches per optimizer step
    grad_clip=1.0                       # global gradient norm clipping
):
    data:
        source = corpus
        batch_size = 4                  # micro-batch size (effective = 4 * 8 = 32)
        num_workers = 8
        prefetch = 2

    optimizer: AdamW(
        lr=6e-4,
        beta1=0.9,
        beta2=0.95,
        weight_decay=0.1,
        # No weight decay on non-rank-2 params (biases, norms):
        no_decay=["vector"]
    )

    scheduler: WarmupCosine(
        warmup_steps=2000,
        total_steps=100000,
        min_lr=6e-5                     # 10x reduction at end
    )

    step(batch):
        let logits = model.forward(batch.input_ids)
        # Shift logits and labels for next-token prediction
        let shift_logits = logits[:, :-1, :]
        let shift_labels = batch.input_ids[:, 1:]
        loss = cross_entropy(shift_logits.flatten(0, 1), shift_labels.flatten())

    callbacks:
        on_step(step, loss):
            if step % 100 == 0:
                log.metric("train/loss", loss)
                log.metric("train/lr", scheduler.get_lr())
                log.metric("train/grad_norm", grads.global_norm())

        on_step(step, _):
            if step % 5000 == 0:
                model.save(f"checkpoints/step_{step}.nslm")

    eval(epoch):
        let val_loss = evaluate_loss(model, val_data)
        log.metric("val/loss", val_loss)
        log.metric("val/perplexity", val_loss.exp())
```

### Example 3: Fine-tuning with LoRA

```nsl
## Fine-tune a pre-trained model using Low-Rank Adaptation (LoRA).
## Only LoRA parameters are trained — base model is frozen.

import nsl.nn.lora.{LoRA, apply_lora}

# Load pre-trained model and freeze it
let base_model = TransformerDecoder.load("llama-7b.nslm")
base_model.freeze()    # all parameters become non-trainable

# Apply LoRA adapters to attention projections
let lora_model = apply_lora(base_model,
    target_modules=["wq", "wk", "wv", "wo"],
    rank=16,
    alpha=32,
    dropout=0.05
)

# Only LoRA parameters are trainable
print(f"trainable params: {lora_model.trainable_count()}")  # ~4M vs 7B total

let finetune_data = dataset("instruct"):
    source = nsl.data.JSONL("data/alpaca.jsonl")
    format = InstructFormat(
        instruction_key="instruction",
        input_key="input",
        output_key="output"
    )
    max_length = 2048

train(model=lora_model, epochs=3):
    data:
        source = finetune_data
        batch_size = 8
        shuffle = true

    optimizer: AdamW(lr=2e-4, weight_decay=0.0)    # no weight decay for LoRA
    scheduler: WarmupCosine(warmup_steps=100, total_steps=3000)

    step(batch):
        let logits = model.forward(batch.input_ids)
        # Only compute loss on output tokens (mask instruction tokens)
        loss = cross_entropy(logits, batch.labels, ignore_index=-100)

    eval(epoch):
        let score = evaluate_on_benchmark(model, "mmlu")
        log.metric("mmlu_score", score)

# Save only the LoRA weights (small file)
lora_model.save_adapter("lora_alpaca.nslm")

# Merge LoRA weights into base model for inference
let merged = lora_model.merge()
merged.save("llama-7b-alpaca-merged.nslm")
```

### Example 4: Distributed Training with FSDP

```nsl
## Multi-GPU training with Fully Sharded Data Parallel (FSDP).
## The model is sharded across GPUs, each GPU processes a slice of data.

let model = TransformerDecoder(
    vocab_size=50257, d_model=4096, n_layers=32, n_heads=32, d_ff=11008
)

# Distribute across 8 GPUs with FSDP
distribute(strategy=fsdp, ranks=8):
    # FSDP configuration
    sharding = full             # fully shard parameters, gradients, and optimizer states
    mixed_precision = bf16       # communication in bf16
    cpu_offload = false          # keep everything on GPU
    activation_checkpointing = true
    wrap_policy = transformer_layer(TransformerBlock)   # shard at block boundaries

train(
    model=model,
    epochs=1,
    grad_accumulation=4,
    grad_clip=1.0
):
    data:
        source = corpus
        batch_size = 2          # per-GPU micro-batch
        num_workers = 4
        # Automatically uses DistributedSampler — each GPU gets different data
        distributed = true

    optimizer: AdamW(lr=3e-4, beta1=0.9, beta2=0.95, weight_decay=0.1)
    scheduler: WarmupCosine(warmup_steps=1000, total_steps=50000)

    step(batch):
        let logits = model.forward(batch.input_ids)
        loss = cross_entropy(logits[:, :-1, :].flatten(0, 1),
                             batch.input_ids[:, 1:].flatten())

    callbacks:
        on_step(step, loss):
            # Only log from rank 0
            if dist.rank() == 0 and step % 100 == 0:
                log.metric("train/loss", loss)

        on_step(step, _):
            if step % 5000 == 0:
                # FSDP-aware checkpoint: gathers full state dict
                model.save(f"checkpoints/step_{step}.nslm", distributed=true)
```

### Example 5: Reinforcement Learning from Human Feedback (RLHF)

```nsl
## RLHF training with PPO. Demonstrates:
## - Multiple models in one training loop
## - Custom step logic with reward model
## - KL divergence penalty against reference model

let policy = TransformerDecoder.load("sft_model.nslm").to(cuda)
let ref_model = TransformerDecoder.load("sft_model.nslm").to(cuda)
ref_model.freeze()
let reward_model = RewardModel.load("reward_model.nslm").to(cuda)
reward_model.freeze()

let prompts = dataset("prompts"):
    source = nsl.data.JSONL("data/prompts.jsonl")

train(model=policy, epochs=1):
    data:
        source = prompts
        batch_size = 16
        shuffle = true

    optimizer: AdamW(lr=1e-6, weight_decay=0.0)
    scheduler: ConstantLR()

    step(batch):
        # 1. Generate completions from policy
        let completions = @no_grad policy.generate(
            batch.prompt_ids, max_tokens=256, temperature=0.7
        )

        # 2. Score with reward model
        let rewards = @no_grad reward_model.score(completions)

        # 3. Compute KL penalty against reference model
        let policy_logprobs = policy.log_probs(completions)
        let ref_logprobs = @no_grad ref_model.log_probs(completions)
        let kl_penalty = (policy_logprobs - ref_logprobs).mean()

        # 4. PPO objective
        let advantages = compute_advantages(rewards, kl_penalty, gamma=1.0, lam=0.95)
        let ratio = (policy_logprobs - old_logprobs).exp()
        let clipped = ratio.clamp(1.0 - 0.2, 1.0 + 0.2)
        let ppo_loss = -min(ratio * advantages, clipped * advantages).mean()

        # 5. Combined loss
        loss = ppo_loss + 0.1 * kl_penalty

    callbacks:
        on_step(step, loss):
            if step % 10 == 0:
                let mean_reward = rewards.mean().item()
                log.metric("rlhf/reward", mean_reward)
                log.metric("rlhf/kl", kl_penalty.item())
                log.metric("rlhf/loss", loss.item())
```

## Train Block Compiler Optimizations

The compiler can optimize the `train` block holistically:

1. **Overlapped data loading**: Data for step N+1 is loaded while step N computes
2. **Fused optimizer**: Gradient clipping + optimizer step are fused into one kernel
3. **Communication overlap**: In distributed training, gradient all-reduce overlaps with backward computation
4. **Memory planning**: The compiler knows the entire training loop and can plan memory allocation to avoid fragmentation
5. **Mixed precision**: parameter storage precision is a CLI concern (`--param-dtype bf16-sr`, stochastic-rounding BF16), not a train-config key — the `precision=` key from earlier drafts of this spec was never shipped and is refused by the closed config namespace

## Design Tensions & Tradeoffs

1. **DSL vs Code**: The `train` block is a DSL — it constrains how training loops look. Custom
   training algorithms (like RLHF or GAN training with multiple models) push against this
   structure. Mitigation: the `step` block is arbitrary NSL code, giving full flexibility
   where it matters most. Only the outer structure (data, optimizer, scheduler) is declarative.

2. **Implicit vs Explicit**: `train(grad_accumulation=8)` hides the accumulation loop. Users who
   need to customize accumulation behavior (e.g., different scaling per accumulation step)
   must drop to the manual `grad` + `GradAccumulator` API from Section 3.

3. **Parameter groups**: Per-parameter optimizer settings (different LR for different layers)
   use a filter pattern syntax. This is less flexible than PyTorch's arbitrary param groups
   but covers 95% of use cases with far less code.

## Knowledge Distillation: the `distill` Block (CPKD v1)

CPKD (Compiler-Planned Knowledge Distillation) treats distillation as a joint
compilation problem. The `distill` block compiles a training loop over the
STUDENT while the TEACHER is structurally frozen: every teacher weight the
step body touches registers as a no-grad input on the Wengert list, so the
teacher backward is physically absent from the compiled step — no teacher
gradient buffers exist (composition-paper invariant I-11 / failure mode F-06).

```nsl
let teacher = Teacher()      # both must be model instances bound before the block
let student = Student()

@fused_kl_ce(enabled = true, vocab_size = 4096, hidden_size = 128,
             teacher_hidden = 256, batch_size = 2, seq_len = 32)
distill(teacher = teacher, student = student, epochs = 3):
    optimizer: AdamW(lr = 1e-4)
    loss:                     # optional; see "The loss: section" below
        alpha = 0.5           # hard-label CE weight; KL gets (1 - alpha)
        temperature = 2.0     # KL temperature (Hinton T^2 scaling)
    step(batch):
        let t_h = teacher.encode(x)
        let s_h = student.encode(x)
        let loss = fused_kl_ce(s_h, student.head_w, student.head_b,
                               t_h, teacher.head_w, teacher.head_b,
                               targets, 0.5, 2.0)
```

Semantics and constraints (v1):

- `teacher=` / `student=` must be distinct, already-bound model instances.
  Separately-compiled teachers (`@export` binaries) are deferred.
- `distill` requires source AD (`--source-ad`). The tape fallback is REFUSED:
  a tape would record teacher ops and allocate teacher gradient buffers.
- `optimizer:` / `scheduler:` / `data:` / `step()` / `callbacks:` behave
  exactly as in `train`. `distribute:` is not supported, as on `train`, which
  refuses the same section; distribution is configured through CLI options.
  (`@pipeline` is the remedy `train` offers, but a `distill` block refuses
  pipeline-parallel training outright in CPKD v1, so it is not one here.
  This line used to attribute the refusal to a deferred CPDT composition.
  CPDT × `distill` is NOT deferred: `--cpdt full --cpdt-num-gpus N` plans
  weights-only for a `distill` block and lowers the student's
  optimizer-moment precision.)
- `grad_accumulation = N` is accepted on the header and means exactly what it
  means on `train`: the step body runs per micro-batch and the optimizer fires
  every `N`. It is refused when it is not a positive integer literal — a
  silently-clamped window is indistinguishable from having no window, which
  strands the FASE-Deferred envelope (and with it CPDT's optimizer-moment
  precision plan) with no diagnostic. (`train` historically CLAMPED a
  non-literal to 1 while `distill` refused; the Training Configuration
  Contract closed that asymmetry — both refuse, and `train`'s whole config
  namespace is closed: unknown keys, duplicate keys, positional args,
  `epochs < 1`, non-positive `grad_clip`, and an unpaired
  `checkpoint_save`/`checkpoint_every` are all compile errors at
  `nsl check` time. See `nsl_semantic::train_config`.)
- `epochs = N` must likewise be an integer literal `>= 1`, and is refused
  rather than defaulted — on both blocks. (`distill` used to accept the
  expression and then train ONE epoch, reporting `Epochs: 1`; `train` used
  to accept `epochs = 0` and silently train nothing.)
- Under `checkpoint_load`, **`epochs` is the TOTAL for the run**, not a count
  of additional epochs. A recipe that says `epochs = 40` and dies at epoch 12
  is re-run *unchanged* with `checkpoint_load` and trains epochs 12..40; the
  restored epoch, the DataLoader's position within it, and the RNG streams all
  continue. An `epochs` at or below the checkpoint's epoch is refused, because
  the epoch loop would run zero steps and exit 0. (Before this the epoch
  counter restarted at 0, so an unedited re-run trained its whole budget a
  second time over data the model had already seen.)
- A resume refuses, rather than reordering silently, when the DataLoader it is
  resuming into is not the one the checkpoint was written from: a different
  corpus, batch geometry or shuffle seed, or a loader-less `train` block
  resuming a loader checkpoint (and vice versa). `model_load(...)` is the
  weights-only warm start for those cases.
- A `distill` block is a training loop, and the module-level analyses that
  decide how it trains now see it as one: `nsl check --training-report`
  reports its FASE plan under `Kind: distill` with the student as `Model:`,
  and a packed `data:` corpus selects the segment-masked attention kernels
  exactly as it does under `train`. Not yet universal — `nsl profile` still
  resolves only `train(...)` and reports "no train block or top-level fn
  found" for a distill-only module.
- `fused_kl_ce(x_s, W_s, b_s, x_t, W_t, b_t, targets, alpha, T)` computes
  `alpha*CE(student, targets) + (1-alpha)*T^2*KL(softmax(t/T) || softmax(s/T))`,
  the mean over rows whose target is not negative. With the `@fused_kl_ce`
  decorator (`enabled = true` and all shape hints) on a CUDA target it is ONE
  kernel that materializes neither `[rows, vocab]` logit tensor in HBM;
  `alpha`/`temperature` must then be numeric literals. Without an enabled
  decorator, under `--target cpu`, and under `--training-reference`, it is
  the standard library's composite of the same name, differentiated at
  compile time like the rest of the step. The two compute the same loss.
  Kernel limits: f32 only, `vocab_size <= 8192`, hidden sizes a multiple of
  32. A target `>= vocab_size` aborts the run on either path.
- **The `loss:` section** is optional and states `alpha` and `temperature`
  for the block's `fused_kl_ce(...)` call. It does not define the loss: the
  step body does. The call's literals must equal the section's, and a
  section whose values no `fused_kl_ce` call consumes is a compile error.
  `alpha` must be in `[0, 1]` and `temperature` positive, at the call as
  well as in the section. `feature_weight` and `feature_layers` are refused
  (feature matching is not implemented; write a feature loss in the step
  body), as is `attn_transfer = true`.
- **The teacher is evaluated, not trained.** Inside a method called on the
  teacher, `dropout(...)` is the identity whatever its training argument,
  and `is_training()` is false, so a teacher built on the stdlib `Dropout`
  module gives the same output on every step.
- A loss may be written as an ordinary function and called from the step:
  source AD inlines undecorated free functions (see "Shipped AD modes" in
  `03-automatic-differentiation.nsl.md`).
- Every `distill` compile prints a Distillation Build Report (stderr): the
  loss the step computes (`fused_kl_ce` and whether the kernel or the
  composite runs it, or "the step body's own expression"), whether the
  fused kernel fired, the frozen-teacher counts, and that teacher scheduling
  is sequential. `nsl check --cpkd-design-student` separately searches
  student architectures under a parameter budget and prints an advisory
  layer map.

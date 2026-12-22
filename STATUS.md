# NSL Status

This file is the single source of truth for **which parts of NSL are stable,
which are maturing, and which are research/experimental.** It exists so that a
reviewer, contributor, or potential user can tell at a glance how much to trust
any given subsystem.

NSL is **pre-1.0**. Only the **Stable** tier carries a compatibility
expectation. Beta features work but may change. Experimental features are
research vehicles: they may change shape, regress, or be removed between
releases, and they are not part of the green-build contract.

Last reviewed against: `main` @ bba1b564 (2026-09-30), the new-roadmap
item-11 reconciliation after the KIR (A2) and per-device context (A4)
campaigns. No subsystem changed tier; the rows below record what those
campaigns and the refusals of September changed inside a tier, and what is
still unproven on hardware. The previous review was the v0.10.0 release cut
(2026-09-06, roadmap D5), itself unchanged since the item-19 reconciliation
of 2026-08-25. v0.10.0 is the first tag since v0.9.0 (2026-03-19); no
v0.9.1 was ever tagged. Releases are monthly from here, each with a review
of this file.
If you change a subsystem's maturity, update this file in the same PR.

---

## Tier definitions

| Tier             | Meaning                                                                                  | CI expectation                              |
|------------------|------------------------------------------------------------------------------------------|---------------------------------------------|
| **Stable**       | Part of the core language contract. Breaking changes need a deliberate, documented bump. | Must build + clippy clean + unit tests pass |
| **Beta**         | Works and is used, but hardening, API, and coverage are still in motion.                  | Built in CI; some tests env-gated           |
| **Experimental** | Research subsystem. Opt-in. No stability promise. Validated by research tests only.       | Build-gated only; research tests informational |

The crate-level facade namespaces in `nsl-codegen` (`core`, `gpu`, `training`,
`quantization`, `distributed`, `analysis`, `experimental`) mirror these tiers;
`experimental::*` is the Experimental tier by definition.

---

## Stable

The boring, must-always-work core.

- **Frontend** — `nsl-lexer`, `nsl-ast`, `nsl-parser` (indentation-aware
  tokenizer, recursive-descent parser).
- **Semantic analysis** — type checking, name resolution, **compile-time tensor
  shape checking** (`nsl-semantic`).
- **CPU codegen** — Cranelift IR lowering and native object emission for the CPU
  target (`nsl-codegen` `core`).
- **CPU runtime** — core tensor ops, memory management, autograd tape
  (`nsl-runtime` tensor/memory/autodiff on CPU).
- **Operator fusion** — automatic elementwise-chain fusion (M31). The
  elementwise-chain core is the stable part; broader graph-rewrite integration
  is still uneven (see `docs/summaries/06-implementation-status.md`) and is
  NOT covered by the stable contract. A `@fuse` chain executes through the
  runtime's fused elementwise ops (`nsl_fused_elementwise_N`); the PTX
  `fusion::synthesize_fused_ptx` builds for it is not loaded. The training
  backward's adjoint-chain fusion (MFU C3, `ew_chain_fusion`) is a separate
  source-AD peephole and rides the Beta Autodiff/CUDA rows.
- **DataLoader** — zero-copy mmap tokenized-data loading (M19).
- **CLI** — `nsl check`, `nsl run`, `nsl build`, `nsl fmt`, `nsl test` carry
  the stability promise. The full shipped surface is larger (`export, convert,
  init, debug, profile, autotune, tokenize, ptx-metadata`) —
  those ride their subsystem's tier, not this one.

**Compatibility contract:** only the Stable tier above carries a cross-version
"won't break" promise. That promise is *narrower* than the **CI merge gate** —
CI blocks every PR on more than just the Stable tier (build, workspace unit
tests, clippy, the CLI e2e suite on Linux/Windows, and the ONNX-RT job).
`.github/workflows/ci.yml` is the source of truth; the table at the
bottom of this file maps each tier to what CI runs.

```bash
# The floor every contributor can reproduce locally:
cargo build --workspace
cargo clippy --workspace -- -D warnings
cargo test --workspace -- --skip e2e_
```

---

## Beta

Works today, exercised in CI and examples, but still hardening — expect rough
edges and occasional API churn.

- **CUDA / PTX backend** — native GPU codegen and kernel launch. Validated on
  specific hardware (see [`docs/hardware/`](docs/hardware/)); not yet a
  cross-vendor guarantee.
  - **Kernels (roadmap A2).** The runtime's own kernels — the elementwise,
    activation, reduction, norm, softmax, loss, optimizer-step, sparse,
    embedding, dequantization, pooling, convolution, batched-matmul and
    data-movement families, the CFIE inference kernels, and the fused
    linear-CE and CPKD losses — are built from KernelIR, not hand-written
    PTX. Each was proved against its frozen hand-written predecessor on the
    CTA interpreter, with a mutation sweep and a `ptxas` gate. The hand-PTX
    set (`ci/hand-ptx-manifest.txt`, frozen at 71 files on 2026-09-02) is
    56 files, among them the flash-attention v1/v2 and CSHA tier
    emitters, the MMA fragment primitives, BitNet, WRGA, PCA, MoE, the
    Hopper FA3 template, the `@fuse` emitter, and `fused_kernels.rs`'s
    one kept scatter kernel.
  - **Per-device context (roadmap A4).** Streams, workspaces, cuBLAS
    handles, device caches, the slab and transient arena, the caching
    allocator, capture state and the placement channel are per device or
    per (thread, device) (`CudaContext`). Only single-device execution is
    exercised; switching devices in one process (A4 step 5) is not done
    and waits for hardware to validate it.
  - **Not re-certified on hardware since 2026-09-18.** The self-hosted GPU
    runner is offline, so the September kernel migrations are validated
    on the interpreter and by `ptxas`, not by the LOCAL certification lane
    (`scripts/gpu-tier.sh`). The packed fused-attention Stage-C GPU gate
    waits on the same hardware.
- **Autodiff** — tape-based reverse-mode AD (default) and `--source-ad`
  compile-time lowering. Source AD REFUSES what it cannot lower soundly
  (unresolved dropout probability, unresolved Input leaves) rather than
  falling back silently; `distill` refuses the tape fallback outright.
  Dropout under source AD carries the exact forward mask (P0 fix, 2026-08).
  `.to(f32 | f64 | fp16 | bf16)` converts (and its gradient converts back);
  it used to return its input. The rest of the CPU/GPU dtype-semantics
  redesign (a tensor's dtype tag surviving device transfer) is in
  progress and is a pre-1.0 item.
- **Training DSL** — `train` blocks, optimizers, LR schedulers. The config
  namespace is CLOSED (unknown/duplicate/non-literal keys are compile errors
  — the Training Configuration Contract), and training state is resumable:
  the `.optim` sidecar v2 restores optimizer moments, data position, and every
  RNG stream, refusing on corpus/geometry drift (item 8).
  `Adam(weight_decay=..)` / `Adam(no_decay=..)` are refused (use AdamW):
  NSL never implemented coupled decay, and the knob meant different things
  on different update paths.
- **Quantization** — FP8, BitNet, and `quant` blocks at `int8`/`int4`
  (`quantization`). The 4-bit weight routines in the runtime (one named AWQ,
  which is per-group round-to-nearest, and GPTQ) are library code that NSL
  source does not reach.
  Requests that were accepted and never honoured are refused: `nsl build`'s
  calibration flags, a `quant` block's `calibration:` section and its
  `awq4`/`gptq*` defaults, `@fp8_compute(calibrate = true)`, and the
  decorators `@quantize` (every form: its one accepted dtype, `awq4`, drove
  an activation-statistics pass whose output nothing read; that pass is
  deleted), `@kv_compress`, `@sparse` and `@fp4_compute`.
- **FlashAttention** — codegen path and selector (`analysis`).
- **C ABI / shared-library export** — `nsl_model_*` C API and generated headers
  (M62), including the DLPack output-ownership models `nsl_model_call_into` /
  `nsl_model_call_alloc` + `nsl_model_get_export_signature` (item 7). See
  `crates/nsl-runtime/ARCHITECTURE.md` and `docs/abi/`.
- **ONNX import** and **safetensors** loading.
- **Structured runtime events** — `NSL_EVENTS=<path>` JSONL stream twinning
  the counter markers + per-step GPU memory with exact bytes (item 17);
  stderr stays byte-identical.
- **Pretokenization pipeline** — two-stage BPE tokenizers of record
  (`models/tokenizers/`) and the headerless u16 corpus format
  (`load_mmap(path, 3)`), and the fast byte-domain encoder (`tokbench
  --backend fast`, same-token parity gated; items 15/16, #527/#528).

---

## Experimental

Research subsystems. **Opt-in, no stability promise.** Exercised by research
tests that are *not* part of the green-build contract (see README → Benchmarks
→ test tiers). Most live under `experimental::*` in `nsl-codegen` /
`nsl-runtime`.

- **WGGO** — weight-graph global optimization.
- **WRGA** — weight-rewrite / gated-LoRA adapter codegen (PEFT fusion).
- **CEP** — compiler-extracted pruning.
- **CFIE** — fused inference engine (static KV layout, decode block, fused
  sampler, draft-model speculative decoding).
- **CSHA** — compiler-specialized hardware attention (FlashAttention-v2 tiers).
- **CPDT** — compiler-planned distributed training (ZeRO, expert/precision tiers).
- **CPKD** — compiler-planned knowledge distillation (distill block, frozen
  teacher, fused KL-CE GPU kernel).
- **FASE** — quantization-aware optimizer/codegen.
- **WCET** (M53: worst-case execution time, `--wcet`, `--wcet-cert`,
  `--wcet-target`, `--cpu`, `--do178c-report`, `--fpga-device`) —
  **Removed** in the Phase 0.6 scope freeze; preserved at tag
  `attic/scope-freeze-2026-10`. `@real_time`/`@wcet_budget` are refused with
  the tag.
- **ZK** (M55: zero-knowledge inference circuits, `nsl zk`, `--zk-*`) —
  **Removed** in the Phase 0.6 scope freeze; preserved at tag
  `attic/scope-freeze-2026-10`. `@zk_proof`/`@zk_lookup` are refused with the
  tag.
- **FPGA / Verilog** (M57: HIR, Verilog emission, `nsl fpga-compile`,
  `--target fpga`) — **Removed** in the Phase 0.6 scope freeze; preserved at
  tag `attic/scope-freeze-2026-10`. `--target fpga` is refused with the tag.
- **Unikernel** (M54) — **Removed** in the Phase 0.6 scope freeze; preserved at
  tag `attic/scope-freeze-2026-10`.
- **Agents** (M56: `agent` blocks, the action-port-graph checks, the agent
  runtime and its `nsl_agent_*` ABI rows) — **Removed** in the Phase 0.6 scope
  freeze; preserved at tag `attic/scope-freeze-2026-10`. `agent` stays a
  reserved word and an `agent` block is refused with the tag, as are
  `@pipeline_agent`/`@auto_device_transfer`. `--linear-types` (M38a) stays.
- **General sparse tensors** (M50: the `Sparse<[shape], dtype, format>`
  type, sparse code generation and planning, the COO/CSR/CSC/BSR runtime
  library, its SpMM/SpMV kernels and `nsl_sparse_*` ABI rows) — **Removed**
  in 2026-11; preserved at tag `attic/sparse-tensors-2026-11`. Nothing
  could construct a value of the type. A `Sparse<...>` annotation and the
  `@layout` decorator are refused with the tag. The weight-aware sparsity
  report (`--weights`, `--sparse-threshold`) stays.
- **Runtime library routines no program could reach** (GPTQ and the packer
  named AWQ, the KV-cache block quantizers, the elastic / fault-tolerance and
  sharded-data modules, the multimodal and `vmap` runtime functions, the ring
  attention simulation, the draft-tree and lookahead decoders, the request
  scheduler) — **Removed** in 2026-12: neither the compiler, the C API nor the
  `nsl` binary called them. They are in the history at `968e394`.
- **Distributed** — tensor / pipeline / context parallelism, MoE serving.
- **Inference serving** — speculative decoding, paged KV, disaggregated serving.
- **Non-CUDA GPU backends** (M47: AMDGPU/ROCm, Metal, WGSL/WebGPU KIR printers)
  — **Removed** in the Phase 0.6 scope freeze; preserved at tag
  `attic/scope-freeze-2026-10`. `--target` accepts only CUDA spellings (plus `cpu`)
  and refuses the removed names.
- **SR-BF16 parameter storage** — `--param-dtype bf16-sr` (stochastic
  rounding). Mechanism + refusals complete; a real-corpus differential found
  no quality delta, and f32 remains the default.
- **CUDA graph capture** — `--cuda-graphs` whole-step capture; several
  features taint capture and fall back.

---

## Opting out of experimental subsystems

The experimental passes are compiled in by default. A downstream build can opt
out of a research subsystem with Cargo features (phase-1: behavioral gating at
the pass entry point — the pass becomes a no-op; it does not yet strip the
modules from the binary):

```bash
# Build with WRGA + CPDT planning disabled (passes become no-ops):
cargo build -p nsl-codegen --no-default-features --features "<keep these>"
```

Currently gated at their entry point: `experimental-wrga`, `experimental-cpdt`
(in `crates/nsl-codegen/Cargo.toml`, both in `default`). WGGO/CSHA
follow the same pattern as gating is extended. See
[`docs/architecture/compiler-state.md`](docs/architecture/compiler-state.md)
for the compiler-state model (and the thread-local audit + migration plan that
the same hardening pass produced).

The `CompileOptions` "god-config" is being decomposed into cohesive sub-structs
(`WggoOptions`, `CshaOptions`, `CpdtOptions`,
`CalibrationOptions`, `DevToolsOptions`, `CheckpointOptions`, `WeightStreamOptions`,
`MuonOptions`, `ImportedModelOptions`, `ZeroOptions`, `AutotuneOptions`,
`WeightsOptions`, `FusionOptions`, `DiagnosticsOptions`, `MemoryOptions`,
`WrgaOptions`, `AnalysisOptions`, `ExportOptions`, `TrainOptions`,
`DeterminismOptions`, …). The determinism pair moved into `DeterminismOptions`
(`opts.determinism.{enabled, seed}`, formerly the flat `deterministic` /
`rng_seed`). The
training-execution knobs moved into `TrainOptions` (`opts.train.{optim_state_offload,
layerwise_accum, param_dtype_bf16sr, cuda_graphs}`). The shared-library
export trio moved into `ExportOptions` (`opts.export.{shared_lib, emit_table,
functions_out}`). The semantic-analysis facts moved into
`AnalysisOptions` (`opts.analysis.{ownership_info, csha_configs,
fused_ce_configs, fused_kl_ce_configs, pca_user_strategies}`). The WRGA
cluster moved into `WrgaOptions` (`opts.wrga.{inputs,
fold_allocations, check}`). The
memory-planning knobs moved into `MemoryOptions` (`opts.memory.{vram_budget,
report, transient_arena}`). The training
diagnostics moved into `DiagnosticsOptions` (`opts.diagnostics.{trace_ops,
nan_analysis, debug_training, grad_integrity, training_reference}`). The fusion flags moved into
`FusionOptions` (`opts.fusion.{disabled, report, rmsnorm_backward, wgrad_accum,
wgrad_accum_from_bundle}`). The autotune flags moved into `AutotuneOptions`
(`opts.autotune.{disabled, fresh}`) and the weight-aware cluster into
`WeightsOptions` (`opts.weights.{file, config, analysis, index_map}`). The ZeRO knobs moved
into `ZeroOptions` (`opts.zero.{stage, elementwise}`). The imported-model shape channel
moved into `ImportedModelOptions` (`opts.imported_model.{field_dims,
field_ranks, tensor_fields_without_dims, field_values}`). The Muon knobs moved into `MuonOptions`
(`opts.muon.{batch_ns, resident_momentum, state_bf16}`; `Features` keeps its
own `muon_state_bf16` copy).
The weight-streaming ladder moved into `WeightStreamOptions`
(`opts.weight_stream.{enabled, arena, prefetch, async_writeback}`; the
`PlanFeatures` struct keeps its own `weight_stream` flag). The `checkpoint_*` cluster moved
into `CheckpointOptions` (`opts.checkpoint.{blocks, selective, budget_mib,
stride, compress, policies}`; `AnalysisResult` / `ModuleData` /
`WengertExtractor` keep their own `checkpoint_policies`). The `calibration_*`
cluster moved into
`CalibrationOptions` (`opts.calibration.{data, mode, samples, batch_size,
timeout_secs, sidecar, retention, batch_seq, compile_bundle, grad_retention}`)
and the dev-tools cluster into `DevToolsOptions` (`opts.dev_tools.{profile_kernels,
manifest_output_path, profile_source_text, profile_source_file_name,
health_monitor, health_flush_interval, inspect_enabled}`), each with the
per-site type analysis the move needed: `HarnessConfig` and the CLI `BuildArgs`
keep their own identically-named `calibration_data` / `profile_kernels` fields.
`target_gpu` and `dtype` stay flat *deliberately*: the profile walker shares
them with `serve`, the GPU-spec lookups and the execution fingerprint, and
they collide with identically-named fields on other structs.

## How this maps to tests

| Tier         | CI gate (blocks every PR)                            | Informational / non-blocking              |
|--------------|------------------------------------------------------|-------------------------------------------|
| Stable       | build, clippy, workspace unit tests (`--skip e2e_`)  | Miri on the CPU tensor tests (`scripts/miri-cpu-tensor.sh`, nightly toolchain, by hand) |
| Beta         | CLI e2e (Linux/Windows), ONNX-RT integration job     | real-CUDA-device tests, perf baselines    |
| Experimental | no job of its own (its tests run in the Stable row's workspace suite) | `#[ignore]`'d research tests, macOS e2e |

CI jobs are cumulative — the Beta row runs *in addition to* the Stable row on
every PR (its jobs are separate, blocking CI jobs, not nightly).
Six drift gates also block every PR outside the tier table: `version-agreement`
(Cargo == spec/README/CLI/C API/python), `doc-agreement` (docs == tree),
`gpu-gate-inventory` (cert-lane manifest == tree), `hand-ptx-freeze` (no file
joins the hand-written-PTX set in `ci/hand-ptx-manifest.txt` — new kernels go
through KernelIR), and `python-interop` + `cuda-feature` (compile + GPU-free
tests). GPU execution itself is certified by
the LOCAL lane (`scripts/gpu-tier.sh smoke|certify|endurance`, item 14) on the
self-hosted box — GitHub runners have no GPU.
Non-blocking entries are `continue-on-error` jobs or tests CI cannot run (no GPU
on the runners). See [`CONTRIBUTING.md`](CONTRIBUTING.md) and
`.github/workflows/ci.yml` for the exact commands.

<!-- owner: @bwiemz -->

# Roadmap

NSL's development is organized into milestones (M9-M62) grouped into phases (1-13) shipping as versions (v0.1-v1.2). The roadmap is living -- phases beyond the next version boundary are subject to re-ordering.

**Current version:** `0.10.0` (cut from `main` 2026-09-06; the first release since v0.9.0 on 2026-03-19 — no v0.9.1 was ever tagged. Releases are monthly from here, roadmap D5)

## Phase table

| Phase | Version | Milestones | Status |
|---|---|---|---|
| 1 | v0.1 | M9-M13 (runtime, shape checking, model, autodiff, imports) | Shipped 2026-03-12 |
| 2 | v0.1 | M14 (training DSL), M17 (GPU/CUDA) | Shipped 2026-03-12 |
| 3 | v0.2 | M23-M31 (BYOD datatypes to graph fusion) | Shipped 2026-03-15 |
| 4 | v0.3 | M38a (linear types, semantics), M32 (MoE), M33 (spec dec), M34 (ring attn), M35 (FP8/AWQ/GPTQ), M36 (mem planning), M37 (roofline), M39a (vmap analysis), M40a (source AD analysis) | Shipped 2026-03-17 |
| 5 | v0.4-v0.5 | M41 (disagg inference), M42 (KV compress), M44 (constrained decode), M47 (multi-backend subset), M39b (vmap transform) | Shipped 2026-03-18 |
| 6 | v0.6 | M41 full (NVLink/RDMA/TCP KV backends), M47 full (KIR + backends), M39b AST transform | Shipped 2026-03-18 |
| 7 | v0.6-v0.7 | M38b (linear types codegen), M40b (source AD extraction), M43 (pipeline parallel) | Shipped 2026-03-18 |
| 8 | v0.8 | M45 (tensor debugger), M46 (reproducibility), M48 (multimodal) | Shipped 2026-03-18 |
| 9 | v0.8 | M49 (shape algebra), M50 (sparse tensors), M51 (effect system) | Shipped 2026-03-18; M50 removed 2026-11 (preserved at tag `attic/sparse-tensors-2026-11`) |
| 10 | v0.9 | M52 (weight-aware compilation), M62 (PyTorch FFI), M54 (unikernels) | M52/M62 shipped; M54 removed in the Phase 0.6 scope freeze (preserved at tag `attic/scope-freeze-2026-10`) |
| 11 | v1.0 | M53 (WCET proofs), M55 (ZK circuits), M56 (agent shared memory) | M53/M55/M56 removed in the Phase 0.6 scope freeze (preserved at tag `attic/scope-freeze-2026-10`) |
| 12 | v1.1 | M58 (elastic FT), M59 (topology routing), M61 (cluster debug) | Planned |
| 13 | v1.2 | M57 (FPGA/neuromorphic), M60 (exabyte streaming) | M57 removed in the Phase 0.6 scope freeze (preserved at tag `attic/scope-freeze-2026-10`); M60 planned |

> **Note on phases 4-9:** v0.3.0 through v0.8.0 shipped within a week (2026-03-17 to 2026-03-18) as a rapid catch-up release train. The phase boundaries above reflect the logical groupings from the roadmap design, not a multi-week development cycle.

## Milestone one-liners

### M9 -- Rust runtime + `nsl run` (Shipped v0.1, 2026-03-12)
Native Rust runtime library replacing the original C runtime (~770 LOC), plus the `nsl run` CLI entry point.

### M10 -- Compile-time tensor type system (Shipped v0.1, 2026-03-12)
`Tensor<[shape], dtype, device>` with named dimensions and compile-time shape verification at semantic analysis.

### M11 -- `model` keyword + model codegen (Shipped v0.1, 2026-03-12)
`model` blocks compiled to structs with forward/parameter methods; native `.nslm` binary serialization.

### M12 -- `grad` keyword + tape-based autodiff (Shipped v0.1, 2026-03-12)
First-class `grad` keyword triggering tape-based reverse-mode AD; `@no_grad`, `@checkpoint`, `@backward` decorators.

### M13 -- Import system + multi-file compilation (Shipped v0.1, 2026-03-12)
Module resolution, import graph construction, and incremental multi-file compilation.

### M14 -- Training DSL (Shipped v0.1, 2026-03-12)
`train` block lowered to epoch loops with implicit tape start/backward/stop; AdamW/Lion/Muon optimizers; schedulers auto-imported.

### M15-M16 -- Data pipeline + tokenization (Shipped v0.1, 2026-03-12)
`nsl.data` JSONL/CSV/mmap DataLoader; `nsl.tokenize` byte tokenizer and BPE encode/decode.

### M17 -- GPU/CUDA + `kernel` keyword (Shipped v0.1, 2026-03-12)
CUDA 13.x backend via cudarc 0.19; 15 PTX kernels; `kernel` blocks emit custom PTX; `.to(cuda)` device transfer.

### M18 -- Interop (Shipped v0.1, 2026-03-12)
Safetensors read/write; HuggingFace Hub model loading (single + sharded); ONNX export.

### M19-M20 -- Package ecosystem + v0.1 release (Shipped v0.1, 2026-03-12)
CLI commands (`nsl init`, `nsl fmt`, `nsl export`), project scaffolding, and the v0.1.0 public release.

### M21-M22 -- INT4/INT8 + FP8 quantization (Shipped v0.1-v0.2)
`quant` block with INT4/INT8 per-channel/group granularity; `nsl.quant` stdlib (quantize/dequantize).

### M23 -- BYOD custom datatypes (Shipped v0.2, 2026-03-15)
`datatype` block with `@pack`/`@unpack` for user-defined numeric formats; NslTensor.dtype widened to u16.

### M24 -- Zero-dependency standalone export (Shipped v0.2, 2026-03-15)
`nsl build --standalone` embeds weights into the binary; mmap sidecar backend; zero third-party runtime required.

### M25 -- PagedAttention + memory profiling (Shipped v0.2, 2026-03-15)
Paged KV-cache with BlockAllocator and PageTable; `@paged_kv` decorator (now refused: the attention kernels never read the paged cache); `--profile-memory` and Chrome tracing.

### M26 -- `@autotune` + elementwise fusion (Shipped v0.2, 2026-03-15)
Build-time Cartesian-product tuner; `@fuse` elementwise chain detection; fused PTX synthesis; `--profile-kernels`.

### M27 -- FlashAttention-2 (Shipped v0.2, 2026-03-15)
Tiled FA-2 PTX with 5 kernel variants; RoPE/GQA fusion; `@flash_attention`, `@rope`, `@gqa` decorators. (`@rope` is refused since 2026-10: no launch ever passed it cos/sin tables.)

### M28 -- Dynamic shapes + ragged tensors (Shipped v0.2, 2026-03-15)
Symbolic dimension tracking; bounded syntax (`SeqLen < 4096`); runtime dimension assertions.

### M29 -- Continuous batching + serving engine (Shipped v0.2, 2026-03-15)
`serve` block frontend; chunked prefill with `RaggedBatchBuilder`; preemption manager (swap/recompute).

### M30 -- Tensor parallelism + NCCL (Shipped v0.2, 2026-03-15)
SPMD process launcher; all-reduce/all-gather/broadcast FFI; weight shard copy. The `@shard` decorator never split a layer and is refused.

### M31 -- Graph-level operator fusion (Shipped v0.2, 2026-03-15)
`FusionGraph` DAG; epilogue fusion (matmul+bias+activation); reduction fusion (softmax, layernorm, rmsnorm). `@fuse_graph` had no reader and is refused; fusion does not depend on it.

### M32 -- Mixture of Experts (Shipped v0.3, 2026-03-17)
`@moe` annotation; top-k gating; capacity routing; auxiliary load-balancing loss.

### M33 -- Speculative Decoding (Shipped v0.3, 2026-03-17)
`@speculative` decorator; tree attention; rejection sampling for speculative token acceptance.

### M34 -- Ring Attention (Shipped v0.3, 2026-03-17)
`@context_parallel` for cross-GPU sequence parallelism over arbitrarily long sequences.

### M35 -- FP8/AWQ/GPTQ quantization (Shipped v0.3, 2026-03-17; extended 2026-03-26, 0.9 line unreleased)
FP8 MMA paths; GPTQ as a runtime library routine (2026-03-26, unreleased; corrected against a reference in 2026-11, not reachable from NSL). The AWQ calibration pipeline shipped here collected statistics nothing consumed and was removed in 2026-11; `awq4` is refused. Design: [`2026-04-15-m35-fp8-mma-correctness-design.md`](../superpowers/specs/2026-04-15-m35-fp8-mma-correctness-design.md).

### M36 -- Memory planning (Shipped v0.3, 2026-03-17)
Compile-time tensor liveness analysis; slab allocator for static memory budgets.

### M37 -- Roofline cost model (Shipped v0.3, 2026-03-17)
Per-op FLOP/byte analysis; roofline chart output; bandwidth-bound vs compute-bound classification.

### M38a -- Linear types semantics (Shipped v0.3, 2026-03-17)
Ownership checker behind a feature flag; stdlib rewritten to be ownership-correct from day one.

### M38b -- Linear types codegen (Shipped v0.7, 2026-03-18)
Ownership decisions lowered to codegen; tensor lifetime proofs emitted; safety rules stabilized over v0.3-v0.6.

### M39 -- vmap (Shipped v0.3 analysis / v0.6 transform, 2026-03-17-18)
Batch dimension tracking and shape rewriting (M39a); `VmapTransformer` FnDef->FnDef AST rewriting (M39b).

### M40 -- Source-to-Source AD (Shipped v0.3 analysis / v0.7 extraction, 2026-03-17-18)
Wengert list construction and adjoint rules (M40a); source extraction and backward context wiring (M40b).

### M41 -- Disaggregated inference (Shipped v0.4-v0.6, 2026-03-18)
Prefill/decode worker separation; KV transfer abstraction; NVLink, RDMA, and TCP backends (M41b, 2026-03-26, unreleased).

### M42 -- KV-cache compression (Shipped v0.5, 2026-03-18)
INT8/INT4/FP8 KV block quantizers (runtime library; the KV cache does not use them and `@kv_compress` is refused). The sliding-window and H2O eviction managers shipped here had no caller and were removed in 2026-11.

### M43 -- Pipeline parallelism (Shipped v0.7, 2026-03-18)
1F1B and GPipe micro-batch scheduling; 3D rank mapping (tensor x pipeline x data); ZeRO-style gradient sharding.

### M44 -- Constrained decoding (Shipped v0.5, 2026-03-18)
Compiled FSM from grammar; token-level DFA for logit masking. Removed: no serve build could reach it (`@grammar` and a `grammar:` section are refused).

### M45 -- Tensor debugger (Shipped v0.8, 2026-03-18)
Trace recording with NaN analysis; trace diffing across runs; Chrome tracing JSON export.

### M46 -- Reproducibility (Shipped v0.8, 2026-03-18)
Determinism checker; kernel variant selection for bitwise reproducibility; RNG state tracking.

### M47 -- Multi-backend KIR (Shipped v0.6, 2026-03-18; non-CUDA backends removed 2026-10)
Kernel IR (KIR) intermediate representation; PTX backend; `GpuTarget`/`GpuBackend` trait -- dense inference only (FlashAttention/MoE stay CUDA-only). The AMDGPU/Metal/WGSL printers and the unused runtime `GpuBackend` trait were removed in the Phase 0.6 scope freeze (never tested on hardware); preserved at tag `attic/scope-freeze-2026-10`. KIR and the PTX backend stay.

### M48 -- Multimodal (Shipped v0.8, 2026-03-18)
`PatchEmbed` (vision), `MelSpectrogram` (audio), `cross_attention` (cross-modal fusion), modality classification.

### M49 -- Shape algebra (Shipped v0.8, 2026-03-18)
Symbolic dimension solver; equality, divisibility, and range proofs at compile time.

### M50 -- Sparse tensors (Shipped v0.8, 2026-03-18)
`NslSparseTensor`; COO/CSR/CSC/BSR format dispatch; sparse-dense matmul routing. Removed in 2026-11 (preserved at tag `attic/sparse-tensors-2026-11`): nothing could construct a sparse value, so none of it was reachable from NSL.

### M51 -- Effect system (Shipped v0.8, 2026-03-18)
`@pure` and `@deterministic` on functions; io/random/mutation/communication effects inferred through the call graph; required by M46 determinism proofs and M49 shape algebra.

### M52 -- Weight-aware compilation (In flight, Phase 10)
Compiles model weights into the binary as compile-time constants; constant folding over weight tensors; CPDT Phase 1 shipped 2026-04-21, Phase 2 measurement-triggered. Design: [`2026-03-19-m52-m62-roadmap-design.md`](../plans/2026-03-19-m52-m62-roadmap-design.md).

### M53 -- WCET proofs (Removed, 2026-10)
Worst-case execution time analysis for robotics/safety-critical deployments; requires M52 weight constants. A partial implementation shipped (`--wcet`, certificate and DO-178C report output for `@real_time` functions), but it priced every function as the same fixed matmul-plus-relu estimate instead of analysing its body. Removed in the Phase 0.6 scope freeze, together with its flags, the `@real_time`/`@wcet_budget` decorators and the FPGA/CPU spec databases it alone read; preserved at tag `attic/scope-freeze-2026-10`. Design: [`2026-03-19-m52-m62-roadmap-design.md`](../plans/2026-03-19-m52-m62-roadmap-design.md).

### M54 -- Bare-metal unikernels (Removed, 2026-10)
x86_64 boot stub + unikernel runtime + GPU init (M54b, 2026-03-26, never released); single-binary AI inference with no OS. Removed in the Phase 0.6 scope freeze — the build configuration was parsed and printed but never consumed; preserved at tag `attic/scope-freeze-2026-10`. Design: [`2026-03-19-m52-m62-roadmap-design.md`](../plans/2026-03-19-m52-m62-roadmap-design.md).

### M55 -- ZK inference circuits (Removed, 2026-10)
Zero-knowledge proofs over model inference; verifiable computation for privacy-sensitive deployments. The folding backend was wired end-to-end (`nsl build --zk-backend folding` proves + `nsl zk verify`); `halo2` and `plonky3` were refused at compile time. Removed in the Phase 0.6 scope freeze, together with `nsl zk`, the `--zk-*` build flags and the `@zk_proof`/`@zk_lookup` decorators; preserved at tag `attic/scope-freeze-2026-10`. Design: [`2026-03-19-m52-m62-roadmap-design.md`](../plans/2026-03-19-m52-m62-roadmap-design.md).

### M56 -- Multi-agent shared memory (Removed, 2026-10)
Safe shared-memory protocol for multi-agent systems; ownership enforced by M38 linear types. A v1 landed: `agent` blocks gated behind `--linear-types`, the action-port-graph checks (cycles, device compatibility, fan-out, cross-agent access and mutation), `@pipeline_agent` lowering with direct method dispatch, `@auto_device_transfer`, and a mailbox/scheduler/pool runtime whose `nsl_agent_*` FFI the codegen never called. Removed in the Phase 0.6 scope freeze; `agent` stays a reserved word, and an `agent` block and both decorators are refused with the tag. Preserved at tag `attic/scope-freeze-2026-10`. Design: [`2026-03-19-m56-multi-agent-design.md`](../superpowers/specs/2026-03-19-m56-multi-agent-design.md).

### M57 -- FPGA/neuromorphic backend (Removed, 2026-10)
Emit to FPGA HLS or neuromorphic hardware targets via the M47 KIR; dense inference only. A v1 shipped: a KIR→HIR lowering, a Verilog emitter with a sequential clocked-FSM mode for a fixed int8 MLP (PR #211), `nsl fpga-compile`, and Verilator/Yosys simulation and synthesis gates; nothing ran on an FPGA. Removed in the Phase 0.6 scope freeze, together with `nsl fpga-compile`, `--target fpga` (now refused with the tag) and the CI `fpga` job; preserved at tag `attic/scope-freeze-2026-10`. The name "HIR" is free again. Design: [`2026-03-19-m57-fpga-neuromorphic-design.md`](../superpowers/specs/2026-03-19-m57-fpga-neuromorphic-design.md).

### M58 -- Elastic fault tolerance (Planned, Phase 12)
Checkpoint/restore with worker elasticity; re-route around failed nodes mid-training. Design: [`2026-03-19-m58-fault-tolerance-design.md`](../superpowers/specs/2026-03-19-m58-fault-tolerance-design.md).

### M59 -- Topology-aware routing (Planned, Phase 12)
NVLink/IB topology discovery; placement optimization for multi-GPU communication patterns. Design: [`2026-03-19-m59-topology-routing-design.md`](../superpowers/specs/2026-03-19-m59-topology-routing-design.md).

### M60 -- Exabyte data streaming (Planned, Phase 13)
Distributed data pipeline for exabyte-scale corpora; streaming without full dataset materialization. Design: [`2026-03-19-m60-distributed-data-design.md`](../superpowers/specs/2026-03-19-m60-distributed-data-design.md).

### M61 -- Cluster debugging (Planned, Phase 12)
Cross-node trace correlation; per-rank NaN/divergence detection; cluster-level Chrome trace export. Design: [`2026-03-19-m61-cluster-debugging-design.md`](../superpowers/specs/2026-03-19-m61-cluster-debugging-design.md).

### M62 -- Legacy interop / PyTorch FFI (Shipped; ownership models added 2026-08-18)
`from_torch()`/`to_torch()` round-trips; `@export` decorator shipped 2026-04-15; grad-context bridge shipped 2026-04-16; per-function C wrappers + Python E2E shipped 2026-04-21 (PR #48). Item 7 (2026-08-18) added the DLPack **output** ownership models: `nsl_model_call_into` (caller-alloc, capacity contract), `nsl_model_call_alloc` (DLManagedTensor transfer, deleter releases exactly once), `nsl_model_get_export_signature` introspection — `NslModel.forward` now returns owned torch tensors. Designs: [`2026-03-19-m62-legacy-interop-design.md`](../superpowers/specs/2026-03-19-m62-legacy-interop-design.md), [`2026-08-18-item7-dlpack-output-ownership.md`](../superpowers/specs/2026-08-18-item7-dlpack-output-ownership.md).

### Resumable training state (Shipped 2026-08-19, item 8)

`train(checkpoint_save=…)`'s `.optim` sidecar reached version 2: beyond θ, the
AdamW moments and the micro-batch step counter, it now carries the training
epoch, the DataLoader's epoch + delivery slot, a corpus/geometry fingerprint,
and every RNG stream's state. A resumed run continues the data stream and the
dropout masks instead of restarting them, and refuses (rather than silently
reordering) when the corpus, geometry or loader presence drifted. The
single-rank shuffle became seeded — it used entropy, which made any recorded
data position meaningless. **`epochs` is the run TOTAL under resume**, not "how
many more". Design:
[`2026-08-19-item8-resumable-training-state.md`](../superpowers/specs/2026-08-19-item8-resumable-training-state.md).

### Production 500M recipe + validation (Shipped 2026-08-19, item 9)

`models/coder500m/pretrain_prod.nsl` — the 50M production workflow (item 4) at
500M, plus the held-out validation the roadmap item asks for. The 500M config
still carried `total_steps = 305000` for a corpus this repo has never
contained (item 4 only rewrote the 50M pair); the schedule is now derived from
the corpus and `pretrain_prod_agreement_gate.rs` checks every size from one
table (two at the time, three since item 10), including a gate that the
held-out tail cannot overlap the training prefix by even part of a window.

Validated on GPU, not just compiled — see
[`PROD500M_VALIDATION_2026_08_19.md`](../../models/benchmarks/PROD500M_VALIDATION_2026_08_19.md).
Two results worth carrying forward. `--checkpoint-blocks` is **required** —
the bare configuration OOMs with 168 MB free of 31.39 GB; recomputation puts
the activation peak at 8.34 GB alongside 8.25 GB of persistent state. (That
was f32 activation storage. With bf16 storage, on the 0.11 toolchain, the run
fits without checkpointing, and since 2026-11-22 the recipe runs the 1B
recipe's flag line at twice the old line's speed: `models/coder500m/README.md`.) And
**the `lr = 3e-4` this repo carries unchanged across d_model 512 / 1280 / 2048
is too high at 500M**: halving it and doubling the warmup turned an erratic
epoch (excursions to 10.94 and 12.17) into a monotone one and took 0.57 nats
off the held-out loss (9.765 → 9.197). Two caveats on that result, both of
them item 10's doing: it varied the learning rate and the warmup *together*,
so the attribution to the learning rate alone was not controlled; and the "1B
config inherits the same constant and has never been trained long enough to
find out" that closed this section is no longer true — item 10 trained it.

### Production 1B recipe + validation (Shipped 2026-08-20, item 10)

`models/coder1b/pretrain_prod.nsl` — the same production workflow at 1B,
separated from Milestone B's endurance benchmark (`pretrain_1b2048.nsl`), which
carries machine-rewritable marker strings, runs no scheduler and reports no
held-out loss. Neither replaces the other: the benchmark certifies the memory
stack, this one trains. The 1B config carried `total_steps = 100000` /
`warmup = 2000` — a ~3.28B-token budget for a corpus of 8.93M — and that
fiction is gone; the schedule is derived from the corpus and
`pretrain_prod_agreement_gate.rs` now covers all three sizes from one table
(3 → 9 tests).

Validated on GPU — see
[`PROD1B_VALIDATION_2026_08_19.md`](../../models/benchmarks/PROD1B_VALIDATION_2026_08_19.md).

**The headline is a negative, and it is the useful part.** Item 9's result did
not reproduce at 1B: two full epochs at 3e-4 and 1.5e-4, *neither descending*,
both landing just under the `ln(49152) = 10.803` uniform bound (held-out 10.284
vs 10.525), with the ordering flipping between the early and the held-out
horizon and no null control behind either. So the recipe ships `lr = 1e-4` as
the **width scaling** of item 9's measurement (`1.5e-4 × 1280/2048 = 9.4e-5`),
explicitly labelled a principled default rather than a measurement. The reason
is budget, not tooling: **0.008 tokens/param is not an experiment**, and a run
that never leaves the neighbourhood of the unigram bound cannot rank two
learning rates. Settling it needs item 15's corpus. Three defect hypotheses
were tested and all refuted — offload correctness (against a null control),
grad-clip saturation, and `--grad-integrity` (146/146 parameters finite and
nonzero every step).

**Mid-epoch resume across host-resident optimizer state works, and is now
measured end to end.** This is the first exercise anywhere of checkpoint/resume
× `--optim-state-offload`, where `m` and `v` live on the host. Resuming 848 of
2048 micro-steps (41% of the epoch, against item 9's 2% at 500M): the first two
prints after restore agree to ~5 significant figures (|Δ| ≈ 5e-05 — *not*
bit-identical, as an earlier draft claimed by reading equality off 3-decimal
output), and on one arm the resumed run reproduces the final held-out loss to
**0.0055 nats**. The other arm missed by 0.673, and its parent contained a late
excursion the rerun did not repeat. That pairing is suggestive but not a
demonstration: per-print divergence turns out to be generic — the *smooth* arm's
resume actually diverges sooner and further than the unstable one's — and no 1B
held-out noise floor was ever measured, so the record says plainly what the
evidence does and does not support.

Three more things worth carrying forward. **Per-flag necessity is now measured
rather than asserted**: dropping `--checkpoint-blocks` OOMs at step 0, while dropping
`--fuse-rmsnorm-backward` has **no resolvable memory effect** and the run
survives without it — so the gate's
`required_flags` field was renamed `run_line_flags`, because the measurement
contradicted the name. And **the allocator peak is the stable number, not the
driver's**: two arms of the same program reported a byte-identical
`PEAK_BYTES = 20.56 GiB` while their driver-level peaks differed by 1548 MiB.

Also recorded, because it was re-committed inside the campaign that already
carried the lesson: a correlation banked from a *partial-run* window (r ≈ 0.96)
did not survive recomputation over the finished epochs (r = +0.217), and the
reading built on it was never supported. No derived statistic gets banked until
the run feeding it has exited.

### Per-segment forward early-free + 1B re-profile (Shipped 2026-08-23, items 11+12, PR #524)

CCR had never reduced the FORWARD peak — recomputation bounds the backward,
but the forward's activation high-water was untouched. Per-segment early-free
took 1B@2048 forward activations from 16.54 GiB to 3.42 GiB, and a fully
resident 1B run COMPLETES. Item 12 closed in the same PR by measurement: the
re-profiled peak is 82% persistent state, so no further fusion is justified —
the roadmap row's premise dissolved. Evidence:
[`ITEM12_REPROFILE_2026_08_24.md`](../../models/benchmarks/ITEM12_REPROFILE_2026_08_24.md).

### Pretraining corpus of record (Shipped 2026-08-19, PR #523)

22.6B-token v2 mixture (60% Stack / 39.8% FineWeb / 0.2% NSL) with a
committed, checkable identity: `models/datasets/CORPUS_MANIFEST_v2.json`
pins bin sha256s, token counts, tokenizer hashes, reserved-id tables and HF
source revisions, gated by `corpus_manifest_gate.rs`.

### Single-GPU certification tiers (Shipped 2026-08-24, item 14, PR #525)

`scripts/gpu-tier.sh smoke|certify|endurance` (measured: 36s / 63m32s /
~4.5h budget) over one GPU guard (`scripts/gpu-guard.sh`): flock on
`/tmp/nsl-gpu.lock`, refuse-don't-warn on busy-GPU (names the offender),
setsid + group-kill so an interrupted lane cannot orphan VRAM holders.
Evidence: [`GPU_TIERS_2026_08_24.md`](../../models/benchmarks/GPU_TIERS_2026_08_24.md).

### Structured runtime event stream (Shipped 2026-08-24, item 17, PR #526)

`NSL_EVENTS=<path>` appends JSONL twins of every registered counter marker
plus per-step `[gpu-mem]` with exact bytes; stderr stays byte-identical, both
renderings from one snapshot; `EVENT_SCHEMAS` registry + consistency gate
(whose first catch: `[grad-integrity]` was never in the marker registry).
See [Testing-Strategy](Testing-Strategy.md).

### Tokenizer pipeline closure + fast encoder (items 15+16, PRs #527/#528 — in review at this reconciliation, 2026-08-25)

Item 15: the corpus of record was UNREBUILDABLE — the tokbench flags that
built it existed only in an uncommitted worktree patch; recovered, committed,
re-proven sha256-identical; packed batches stop carrying token ids as f32.
Item 16: a GigaToken-adapted byte-domain encoder
(`nsl_runtime::tokenizer_fast`) re-encodes all 74 GB of the corpus
sha256-identical in under 8 minutes (~3.7x less CPU); refusal-perimeter
loader, differential gates against the `tokenizers` crate every CI build.
Evidence: `models/benchmarks/ITEM16_FAST_ENCODER_2026_08_24.md` (arrives with PR #528).

## Currently in flight

Re-verified 2026-08-25 (item 19). The 2026-08 roadmap campaign (items 1-17 above) is shipped through PR #526, with items 15/16 in PRs #527/#528 and this reconciliation as item 19; item 13 (capacity-based residency plan) was never started, and its motivation is re-scoped by item 12's finding that the peak is 82% persistent state. Distributed, TrainIR, BitNet and new quant formats remain frozen. Older in-flight entries, cross-verified against `git log`:

- **M52 CPDT Phase 2** -- weight-aware spectral factor; fires when committed-fixture disagreement exceeds 20% (currently 15.6%); measurement-triggered, not yet scheduled. Design: `docs/superpowers/specs/2026-04-18-cpdt-weight-aware-phase2-stub.md`.
- **CSHA Tier B** -- Section 9.2 Level 2 pipelining PTX (double-buffered async loads); not yet started; Tier A and C both shipped.
- **CSHA Tier D** -- Section 3.3 per-head mixed precision; not yet started; planned after Tier B.
- **WRGA B.3.2 fused backward** -- *deferred indefinitely (resolved 2026-05-23)*. The per-op profiling bench (`wrga_b32_per_op_breakdown.rs`) ran on current `main`: wall 6.6s/iter, GPU 86.3% of wall (NOT host/allocator-dominated), and **backward is 0.37x the forward, not >2.5x** -- the STUB's trigger condition fails on a clean baseline. The original 106x trigger was measured on a broken substrate (pre-cuBLAS / CPU-fallback / zero-duration profiler). A fused backward kernel would target at most 15% of GPU time. Decision tree resolved in `docs/plans/2026-04-18-wrga-b32-fused-backward-STUB.md`.
- **WRGA B.4 fused-forward staging** -- *resolved 2026-05-23: NOT pursued; fused stays opt-in, unfused cuBLAS is the default everywhere*. The fused GatedLoRA forward kernel is 73.4% of GPU time, but an m-sweep shows it **loses to cuBLAS at every m** (15x slower at m=1, widening to 68x at m=1024) -- there is no regime where it wins, so there is no niche to optimize the staging for. The assumed small-m niche (fusion's launch/round-trip savings dominate) was falsified: the lane-0 staging tax scales with n-block count (stays large at small-m), so the kernel's own cost dwarfs the savings ~10x. The staging rewrite is a speculative bet, gated on a concrete deployment need + a re-measured prototype that beats unfused. Beating cuBLAS at scale would need a multi-warp + tensor-core rewrite (a different, larger project). A separate robustness bug -- forward-only `@adapter` on sm>=80 segfaults because the side-table is materialized train-block-only -- is fixed independently. Full record: `docs/plans/2026-05-23-wrga-b4-fused-forward-staging-scope.md`.

Items removed from in-flight because git shows shipped: M62 per-function C wrappers + Python E2E (2026-04-21, PR #48 — the old #96 half of that attribution does not check out; #96 touched no python files), AWQ retention subprocess gaps (PRs #98/#134/#145), WGGO Phase 2 gradient scoring (PRs #144/#146/#148/#149), CSHA Gap J NaN (PR #103), CSHA block_q asymmetry (PR #101), CPDT Phase 1 + Tier A follow-ups (PRs #88-#94), PCA Tier A (PRs #78+#105+#109), WRGA B.3.2 Option 3 (PR #93), CSHA Tier A e2e (2026-04-15), CSHA Tier C close-out (2026-04-16), CSHA dead-head elim backward (PR #110), MSE backward /N fix (commit `c215194b`).

## How to pick up a milestone

1. **Check the milestone spec** in `docs/superpowers/specs/` (local, gitignored) or `docs/plans/`. Milestones progress: spec -> plan -> branch -> PR.
2. **Check for an open branch** -- `git branch -a | grep -i <milestone>` often shows partial work.
3. **Open an issue** on GitHub announcing intent to pick up -- this is how you claim a milestone.
4. **Branch naming** -- `feat/m<N>-<short-slug>` (e.g., `feat/m45-tensor-debugger`).
5. **Definition of done:**
   - Spec implemented
   - Unit + snapshot tests added
   - E2E example if user-facing
   - `cargo clippy -- -D warnings` clean
   - Design spec updated if implementation diverged

## How this roadmap changes

The M32-M51 phase ordering was revised once (2026-03-15 design doc). Phase 4 re-ordered after user feedback on inference-first identity. This is the expected behavior of a roadmap for a pre-1.0 compiler -- do not treat it as a schedule, treat it as a topological ordering that relaxes at phase boundaries.

What is load-bearing and won't move:

- **M38a (linear types semantics) ships before any stdlib rewrite** because the stdlib must be ownership-correct from day one.
- **CUDA-first** -- M47's non-CUDA backends only ever covered dense inference, and the 2026-10 scope freeze removed them; FlashAttention / Ring Attention / FP8 / MoE stay CUDA-only until there is demonstrated demand.
- **Inference-first identity** -- debugging, determinism, constrained decoding, and KV compression land before training niceties like source AD and pipeline parallelism.

## References

- Phase 10-13 (M52-M62): [`docs/plans/2026-03-19-m52-m62-roadmap-design.md`](../plans/2026-03-19-m52-m62-roadmap-design.md)

> **Note:** The phase 1-9 roadmap design files (`2026-03-09-nsl-roadmap-design.md`, `2026-03-13-m23-m31-roadmap-design.md`, `2026-03-15-m32-m51-roadmap-design.md`) are not present in this worktree's `docs/plans/` directory. The CHANGELOG and MEMORY.md are the authoritative records for phases 1-9 status.

---

*Version surfaces, phase table, and the in-flight section verified against the tree on 2026-08-25 (item 19). Individual milestone entries carry their own dates.*

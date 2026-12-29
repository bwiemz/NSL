# NeuralScript: Implementation Status & Maturity Assessment

**Last updated:** 2026-04-03
**Audit method:** Full codebase scan (285 Rust source files, ~131,800 LOC), stub pattern analysis, NotebookLM cross-reference

## Version History
- **v0.1.0** (2026-03-12): Core language, tensors, autodiff, models, training DSL, GPU/CUDA
- **v0.2.0** (2026-03-15): Inference-focused release — PagedAttention, FlashAttention, continuous batching, plus early tensor-parallel and graph-fusion work
- **v0.9.0** (current): Most M9-M62 compiler/runtime features have landed — FlashAttention-3 scaffolding, 50+ AD rules, speculative decoding core with lookahead plus tree-method scaffolding, Blackwell quantization scaffolding (MXFP8/NVFP4 helpers and runtime quantizers), FBIP in-place mutation, effect polymorphism, fusion analysis/profitability scaffolding, two-tier WCET, Jolt ZK lookup-native, rematerialization, SharedMem pipeline comm, C API forward pass, x86_64 unikernel boot-stub generation, and tuple/list `*rest` destructuring in pattern bindings. Some subsystems still retain deferred or fallback-only paths (for example RDMA ibverbs wiring, GDS cuFile integration, partial tree-method speculative serving, and several backend-specific runtime paths).

## Codebase Size
- ~131,800 lines of Rust across 285 files in 8 crates
- 128 runtime source files (51,574 LOC)
- 84 codegen source files (49,991 LOC)
- 34 semantic analysis files (10,809 LOC)
- 1,558 tests passing across all crates
- Full stdlib in NSL

---

## Milestone Status

### Legend
- **Production**: Real algorithms, tested, ready for use
- **Functional**: Core logic works but missing optimizations, GPU kernels, or edge cases
- **Framework**: Configuration/types defined, but core algorithms are stubs or incomplete

---

### Foundation (M9-M14) — PRODUCTION
All complete and shipped in v0.1.0.

| Milestone | Feature | Status | Notes |
|-----------|---------|--------|-------|
| M9 | Rust runtime + tensor foundation | Production | NslTensor struct, CPU ops, C ABI |
| M10 | Tensor type system + shape checking | Production | Named dims, symbolic shapes, broadcasting |
| M11 | Model keyword + codegen | Production | model, Param, Buffer, model arrays |
| M12 | Autodiff (grad keyword, tape) | Production | 50+ backward rules (expanded from original 11), tape-based + source-to-source AD |
| M13 | Import system + multi-file | Production | Module resolution, dependency ordering |
| M14 | Training DSL | Production | train block, 6 optimizers, 7 schedulers |

### Data & Quantization (M15-M22) — PRODUCTION
| M15-M16 | Data pipeline, tokenization | Production | DataLoader, BPE tokenizer |
| M17 | GPU/CUDA + kernel keyword | Production | 15 PTX kernels, cudarc 0.19 |
| M18 | Interop (ONNX, SafeTensors, HuggingFace) | Production | SafeTensors I/O, ONNX export, HF model loading |
| M21-M22 | INT4/INT8/FP8/AWQ quantization | Production | `quant static` stores real packed `QuantizedTensor`s (`int8`, `int4`, `fp8_e4m3`, `awq4` + `calibration:` & MSE clipping) on CPU/GPU with tiled CPU matmul, packed embedding gather, `.nslm` & quantized `.safetensors` I/O, DLPack v1.0 FP8, and ONNX opset-21 QDQ export. `gptq4`/`gptq8` remain refused |

### Production Inference (M23-M31) — MOSTLY SHIPPED
Core inference milestones shipped in v0.2.0, with later auditing showing M30-M31 remain more functional/partial than fully productionized.

| Milestone | Feature | Status | Notes |
|-----------|---------|--------|-------|
| M23 | Custom datatypes | Production | `datatype` block, block-aware packing |
| M24 | Standalone export | Production | Zero-dependency binary, weight embedding |
| M25 | PagedAttention | Production | Paged KV-cache (`F32`/`FP16`/`BF16`/`FP8 E4M3`/`INT8` with per-token-head scale pools), CoW, memory watermark |
| M26 | @autotune + elementwise fusion | Production | Fused PTX kernels, kernel profiling |
| M27 | FlashAttention-2/3 | Production | Tiled attention, paged KV, RoPE/GQA fusion, plus Hopper-specific wgmma/TMA scaffolding that is present but still partially placeholder |
| M28 | Dynamic shapes | Production | Symbolic dims, stride-based codegen |
| M29 | Continuous batching | Production | serve block, chunked prefill, ragged tensors |
| M30 | Tensor parallelism | Runtime only | Worker-per-GPU and simulated collective ops; the compiler splits no layer and refuses `@shard` |
| M31 | Graph-level fusion | Functional | Fusion analysis, epilogue + reduction patterns, **cost-guided profitability** and register pressure estimation; full graph-rewrite integration remains uneven |

### Scaling Features (M32-M35) — FUNCTIONAL TO PRODUCTION

| Milestone | Feature | Status | Notes |
|-----------|---------|--------|-------|
| M32 | Mixture of Experts | Functional | @moe decorator, router, dispatch, aux loss, expert parallel FFI (all-to-all stub) |
| M33 | Speculative Decoding | Functional | DraftModelRunner (524 LOC), Lookahead n-gram decoding, rejection sampling (greedy + stochastic), tree attention masks; EAGLE-2/Medusa tree-method plumbing remains partial |
| M34 | Ring Attention | Not implemented | `@context_parallel` is accepted and warns that nothing is distributed; the single-process ring simulation had no caller and was removed |
| M35 | FP8 / MXFP8 / NVFP4 compute | Functional | Production Blackwell MXFP8 (`gemm_dtype="mxfp8"`, KIR `mx_quant` + cuBLASLt `VEC32_UE8M0`), plus `gemm_dtype="fp8"` (`sm_89+` cuBLASLt `SCALAR_32F`/`OUTER_VEC_32F`) and `gemm_dtype="nvfp4"` (`sm_100+` cuBLASLt `VEC16_UE4M3`) infrastructure. `@quantize` stays refused in favor of `quant static` blocks with `awq4`/`int4`/`int8`/`fp8_e4m3` + `calibration:` |

### Compiler Analysis (M36-M40) — FUNCTIONAL TO PRODUCTION

| Milestone | Feature | Status | Notes |
|-----------|---------|--------|-------|
| M36 | Memory Planning | **Production** | Liveness analysis, interference graph, BFD slab allocation, rematerialization pass (score_remat_candidate, recompute cheap activations) |
| M37 | Roofline Cost Model | **Production** | **Multi-level cache hierarchy (L1/L2/HBM)**, occupancy estimation, fusion profitability, 15+ op FLOP formulas |
| M38 | Linear Types & Borrowing | **Production** | Ownership checker, `&T` borrow syntax, auto-borrow, autodiff tape transparency, FBIP in-place mutation (refcount==1 check), GPU in-place kernels, static reuse analysis (refcount elision) |
| M39 | vmap | Functional | Batch tracking, @vmap config, shape rewriting classification |
| M40 | Source-to-Source AD | **Production** | Wengert extraction, **50+ adjoint rules** (all common ops: softmax, layernorm, cross-entropy, dropout, conv2d, attention, RoPE), checkpointing, if/else branch support |

### Infrastructure (M41-M44) — FUNCTIONAL

| Milestone | Feature | Status | Notes |
|-----------|---------|--------|-------|
| M41 | Disaggregated Inference | Functional | Router, KV transfer (KVXF format), **real prefill/decode worker loops**, NVLink/TCP transport backends, auto-detection, CUDA IPC GPU-direct, PCI bus scan; RDMA backend currently falls back to TCP until ibverbs is wired |
| M42 | KV Compression | Removed | The block quantizers and the H2O and sliding-window eviction managers had no caller. The paged KV cache stores K and V uncompressed; `@kv_compress` is refused |
| M43 | Pipeline Parallelism | **Functional** | Config parsed, 1F1B/GPipe schedules, SharedMemPipeline backend with mailbox pattern, condvar signaling |
| M44 | Constrained Decoding | Functional | Thompson NFA → DFA → Hopcroft minimize, token alignment, logit masking |

### DX & Correctness (M45-M51) — FUNCTIONAL

| Milestone | Feature | Status | Notes |
|-----------|---------|--------|-------|
| M45 | Tensor Debugger | Functional | Trace recording, Chrome JSON export, trace diff |
| M46 | Reproducibility | Functional | Determinism checker, CPU deterministic scatter_add, GPU deterministic scatter_add, deterministic-kernel selection for flagged ops |
| M47 | Multi-Backend | Framework | PTX production; AMDGPU/Metal/WGSL generate plausible code but untested on real hardware |
| M48 | Multimodal | Functional | Patch embed, mel spectrogram, cross-attention config |
| M49 | Shape Algebra | Functional | Symbolic solver, Fourier-Motzkin constraints, range bounds |
| M50 | Sparse Tensors | Removed | Removed in 2026-11; preserved at tag `attic/sparse-tensors-2026-11`. Nothing could construct a `Sparse<...>` value, so the type, its codegen, the COO/CSR/CSC/BSR runtime library and its kernels were unreachable. `Sparse<...>` and `@layout` are refused with the tag; `@sparse` is refused |
| M51 | Effect System | **Production** | 4 effects (IO, Random, Mutation, Communication), bitset tracking, @pure/@deterministic, inference through the call graph |

### Weight Intelligence & Frontier (M52-M55) — FUNCTIONAL TO PRODUCTION

| Milestone | Feature | Status | Notes |
|-----------|---------|--------|-------|
| M52 | Weight-Aware Compilation | Functional | SafeTensors loading, constant folding, dead weight elimination, sparsity detection (a report only: every matmul is dense) |
| M53 | WCET Proofs | **Production** | Two-tier model: GPU statistical bounds + FPGA certified path (wcet_matmul_fpga_certified, wcet_elementwise_fpga_certified), DO-178C reporting |
| M54 | Unikernels | **Functional** | Config, linker script, boot config, **x86_64 boot stub** (Multiboot2, GDT, page tables, SSE/AVX), **bump allocator**, serial console, **PCI GPU discovery** (VFIO + direct), ELF image builder |
| M55 | ZK Inference | **Functional** | **AST-to-ZkDag** compilation, IR lowering, witness gen, **Jolt lookup-native gates**, **folding proofs** (sumcheck + Fiat-Shamir), Mersenne-31 field, **INT8→M31 mapping**, **CLI pipeline** (build/verify/stats); Halo2/Plonky3 backend coverage remains partial |

### Adoption & Scale (M56-M62)

| Milestone | Feature | Status | Notes |
|-----------|---------|--------|-------|
| M56-M61 | Multi-Agent, FPGA, Elastic, Topology, Exabyte, Cluster Debug | Mixed | The M58 elastic fault-tolerance and M60 data-streaming runtime modules had no caller and were removed; the rest remain not started or partial |
| M62 | Legacy Interop (C API / PyTorch FFI) | **Production** | NslTensorDesc, dtype mapping, **real model_forward** (calls compiled function), DLPack v0.8 with **two output-ownership models** (item 7, 2026-08-18): `nsl_model_call_into` (caller-alloc, capacity-checked) + `nsl_model_call_alloc`/`_dlpack` (ownership transfer, deleter releases exactly once) + `nsl_model_get_export_signature` introspection. Before item 7 the DLPack output path refused every tensor-returning export |

---

## Summary Statistics

| Category | Count | Production | Functional | Framework | Stub | Not Started |
|----------|-------|-----------|------------|-----------|------|-------------|
| Foundation (M9-M22) | 14 | 14 | 0 | 0 | 0 | 0 |
| Inference (M23-M31) | 9 | 8 | 1 | 0 | 0 | 0 |
| Scaling (M32-M55) | 24 | 11 | 10 | 1 | 1 | 1 |
| Frontier (M56-M62) | 7 | 1 | 2 | 0 | 0 | 4 |
| **Total** | **54** | **34** | **13** | **1** | **1** | **5** |

---

## What's Shipped Today

This list includes both production-ready features and higher-value functional subsystems that are already present in tree.

1. **Core language**: Variables, functions, control flow, pattern matching, modules, imports, tuple/list destructuring including `*rest`
2. **Tensor operations**: Creation, arithmetic, reductions, shape ops, 30+ activations (CPU + GPU)
3. **Type system**: Compile-time shape checking, named dimensions, dtype tracking, borrowing (`&T`)
4. **Autodiff**: Tape-based + source-to-source with 50+ backward rules (softmax, layernorm, cross-entropy, dropout, conv2d, attention, RoPE)
5. **Models**: model keyword, parameter management, serialization (.nslm)
6. **Training**: train block, 6 optimizers, 7 schedulers, loss functions, gradient checkpointing, **resumable training state** (`.optim` sidecar v2, item 8 2026-08-19: θ + AdamW moments + step counter + training/loader epoch + loader delivery slot + corpus fingerprint + RNG streams — a resumed run continues the data order and the dropout masks, and refuses a corpus/geometry mismatch)
7. **GPU**: 15+ PTX kernels, .to(cuda), kernel keyword, FlashAttention-3 scaffolding with Hopper-specific wgmma/TMA work still partially placeholder
8. **Quantization**: Real packed `quant static` blocks (`int4`, `int8`, `fp8_e4m3`, `awq4` with `calibration:` and MSE clipping), production Blackwell MXFP8 (`gemm_dtype="mxfp8"`), Ada/Hopper/Blackwell FP8 & Blackwell NVFP4 cuBLASLt dispatchers (`gemm_dtype="fp8"|"nvfp4"`), FP8/INT8 paged KV-cache pools, `.nslm` & quantized `.safetensors` persistence, DLPack v1.0 FP8, and ONNX opset-21 QDQ export (`gptq4`/`gptq8` remain refused)
9. **Inference serving**: PagedAttention (CoW), continuous batching, chunked prefill, speculative decoding core with Lookahead plus partial EAGLE-2/Medusa tree-method scaffolding
10. **Disaggregated inference**: Prefill/decode worker separation, NVLink/TCP KV transfer, RDMA backend scaffold with TCP fallback, auto-detection
11. **Optimization**: Fusion analysis/pattern detection (elementwise + epilogue + reduction), multi-level cache cost model, memory planning
12. **Sparse tensors**: removed in 2026-11 (tag `attic/sparse-tensors-2026-11`); the weight-aware sparsity report remains
13. **Weight-aware compilation**: Constant folding, dead weight elimination, sparsity-aware codegen, scaling fusion
14. **Interop**: C API (real forward pass), DLPack, SafeTensors, ONNX export, HuggingFace loading
15. **ZK circuits**: AST-to-ZkDag, Jolt lookup-native gates, folding proofs (sumcheck + Fiat-Shamir), Mersenne-31 field, CLI pipeline
16. **Unikernels**: x86_64 boot stub (Multiboot2/Linux boot), PCI GPU discovery, bump allocator, ELF image builder

## Remaining Plans (1 active)

| Plan | Area | Priority | Effort |
|------|------|----------|--------|
| 2026-03-28-nsl-coder-rl-design | NSL-Coder-RL design for a small 10-15M compiler-guided code generation model | LOW | TBD |

Most compiler, runtime, and optimization plans have been implemented, but a small set of partial integrations and stubbed backends still remain in tree.

## Future Roadmaps

- **M52-M62 roadmap**: `docs/plans/2026-03-19-m52-m62-roadmap-design.md` (Phases 10-13)
- **M63-M71 roadmap**: `docs/plans/2026-03-21-m63-m71-roadmap-design.md` (Phases 12-15: System 2 reasoning, ternary types, refinement types, neuromorphic, production upgrades)

# NeuralScript (NSL) Overhaul Plan (`OVERHAUL_PLAN.md`)

**Workspace:** `/mnt/extrastorage/NSL`  
**Target Hardware:** Auto-detected local NVIDIA GPU — **NVIDIA RTX PRO 4500 Blackwell (`sm_120a`)**, 32 GB GDDR7 ECC, 200 W TDP, CUDA 13.5  
**Reference Workload:** 125M Llama-style Transformer (`124,668,672` params: `vocab=32000`, `d=768`, `L=12`, `H=12/4`, `d_ff=2048`, `seq_len=1024`, `micro_batch=8`, untied `lm_head`, BF16, AdamW `lr=3e-4`, `wd=0.1`, `grad_clip=1.0`, `warmup_cosine`)  
**Specification:** `/home/brandon/.gemini/antigravity/brain/82d1855e-0a95-450a-957a-f77f398c937b/scratch/.agents/teamwork/orchestrator/SPEC.md` (Stage-1 Reviewed: `PASS`)

---

## Specialist Roles & Disjoint Ownership

| Role | Responsibility | Owned Scope |
|---|---|---|
| **Worker 1** | Compiler Diet & Incremental Speed Architect | `Cargo.toml`, `Cargo.lock`, `crates/*/Cargo.toml` (Phase 1A/1B gating), `crates/nsl-{errors,lexer,ast,semantic}`, `crates/nsl-kir/src/lib.rs`, `crates/nsl-abi/src/table.rs` (Phase 1A gating), `crates/nsl-codegen` (core/incremental/gating), `crates/*/tests/**` consolidation, CI scripts |
| **Worker 2** | Blood-Inspired AI & Human Ergonomics Designer | `crates/nsl-parser/**`, `crates/nsl-cli/src/**`, `stdlib/**`, `examples/**`, `models/**`, `tests/**` (`.nsl` fixtures), `SKILL.md`, `llms.txt`, `docs/wiki/**`, `docs/architecture/compiler-state.md` |
| **Worker 3** | GPU Training Runtime & Zero-Leak Overhaul Engineer | `crates/nsl-abi/src/table.rs` (Phase 3 GPU ABI), `crates/nsl-runtime/src/**`, `crates/nsl-kir/src/{kernel_ir.rs,kir_verify.rs,backend_ptx.rs,kernels/**}`, `crates/nsl-codegen/src/{wengert_lower.rs,ad_rules.rs,memory_planner.rs,transient_arena.rs,fused_linear_ce.rs,flash_attention*.rs,ew_chain*,*fusion*.rs,gpu_*,matmul_mma.rs,stmt_train/**}` |
| **Worker 4** | Immutable Benchmark, Leak & Parity Gatekeeper | `./benchmarks/**`, `./verification/**`, `baseline_metrics.json`, `PYTORCH_BENCHMARK_REPORT.md`, `verify_nsl_overhaul.sh` (strictly read-only to Workers 1–3) |
| **Worker 5** | Teamwork Orchestrator & Phased Ledger Manager | `OVERHAUL_PLAN.md`, `OVERHAUL_LEDGER.md`, `PEERS.md`, `GATE_RESULT.md` |

---

## Phased Execution Schedule

### Phase 0 — Baseline Capture & Spec Freeze (Active)
- Capture Step 0 `baseline_metrics.json` (clean build time, 1-line incremental check/build, stripped binary size, toolchain footprint, `target/` disk size, peak compiler RSS, baseline workspace test pass counts, baseline NSL GPU metrics if runnable).
- Lock `benchmarks/bench_pytorch_ref.py` (eager BF16 + `torch.compile(mode="max-autotune")`), `benchmarks/fixtures/{llama125m_init.safetensors,tokens_seq1024.bin,train_config.json}`, and `./verification/` 5-pillar gate harness + blind 10-task AI eval suite.
- Initialize `OVERHAUL_LEDGER.md` with Row 0 baseline.

### Phase 1 — R1 Lean Core Compiler & Incremental Core (Worker 1)
- **Step 1A (Feature Gating & Diet):** Move `experimental-{wggo,wrga,cep,cfie,csha,cpdt,cpkd,fase}` and `interop-{hub,onnx}` + `tokenizer-onig` behind opt-in Cargo features (`default = []`, `cuda` opt-in, `safetensors` always-on) with `#[cfg(feature = "...")]` stripping across `nsl-codegen`, `nsl-runtime`, `nsl-semantic`, `nsl-abi`, `nsl-cli`; consolidate 719 test binaries into core/gpu/e2e/experimental suites; trim dependencies & Cargo profiles (`lto = false`, `strip = "symbols"`, `debug = 0` dev/test).
- **Step 1B (SoA Arenas & Phase 1B API Freeze):** Refactor `nsl-ast` (`AstArena`), `nsl-semantic` (`TypePool`/`ShapePool`), `nsl-errors` (`Diagnostic`), and `nsl-codegen` (`WengertTape`) to flat SoA tables with `u32` handles. Freeze public APIs before Phase 2/3.
- **Step 1C (Per-Definition Incremental Cache):** Implement `DefGraph` + two-level SHA-256/BLAKE3 content hashing (`sig_hash`, `body_hash`) in `.nsl-cache/v1/` so 1-line function body edits check in `<200ms` and rebuild/test only affected definitions in `<1s`.
- **Gate:** Worker 4 runs Pillars 1 & 2; Worker 5 logs Phase 1 metrics to `OVERHAUL_LEDGER.md`.

### Phase 2 — R2 Blood-Inspired Ergonomics & Agent Tooling (Worker 2)
- **Step 2A (Canonical Syntax & Effect Semantics):** Unified `Tensor<[B, S, D], bf16>`, `param`/`buffer`, post-return `needs { ... } fails { ... }`, `?`/`catch`/`??`, explicit `GradCtx`/`TrainStepCtx` (retiring `MIGRATE` thread-locals + syncing `docs/architecture/compiler-state.md`), automatic safe borrow/FBIP inference, clean `nsl.*` module resolution; migrate `stdlib/`, `examples/`, `tests/`, `models/`.
- **Step 2B (CLI & Auto-Generated Agent Docs):** Ship `nsl guide`, `nsl map --sig`, `nsl show --docs`, `--format=json` + structured diagnostics with exact span/rule/suggestion, `nsl new/check/test/run/bench`, and CI-verified `SKILL.md` & `llms.txt`.
- **Gate:** Worker 4 runs Pillars 1, 2, & 3 (unprimed blind 10-task AI eval `>= 90%`); Worker 5 updates `OVERHAUL_LEDGER.md`.

### Phase 3 — R3 GPU Training Runtime & Zero-Leak Overhaul (Worker 3)
- **Step 3A (Static 4-Arena Planner & RAII Teardown):** `WeightsArena`, `GradsArena`, `OptimArena` (with 2-slot Device Control Block), and `ActivationAndWorkspaceArena` (live-interval coloring + 2-slot input buffers); zero per-step `cudaMalloc`/`cudaFree`; deterministic teardown.
- **Step 3B (`sm_120a` Fused KernelIR & `cuBLASLt`):** Fused `ResidualAdd+RMSNorm`, `RoPE` (device `cos/sin` tables), native-GQA BF16 `FlashAttention-v2` (single batched grid + deterministic two-pass partial reductions, zero `atomicAdd`), `SwiGLU` fwd+bwd recompute, Chunked BF16 `Linear+CE`, device-controlled `GradClip+MultiTensorAdamW`, and `cuBLASLt` BF16 heuristic tuning.
- **Step 3C (Full-Step 2-Slot CUDA Graph Capture & Rematerialization):** Zero per-step host-GPU syncs; `transfer_done`/`compute_done` `CUevent` barriers across 2 instantiated `CUgraphExec`s; selective BF16 activation rematerialization to beat PyTorch peak VRAM.
- **Gate:** Worker 4 runs Pillars 4 (`compute-sanitizer` kernel-filtered + 16 GiB RSS watchdog + 500-step 0-byte-leak soak) & 5 (200-step parity `<= 0.005 nats`, VRAM `< PyTorch`, throughput `>= 2.0x` PyTorch eager & `torch.compile`); Worker 5 updates `OVERHAUL_LEDGER.md`.

### Phase 4 — Integration, Stress Verification & Delivery (All + Worker 4)
- Merge cleanly onto `/mnt/extrastorage/NSL`, regenerate/verify `SKILL.md` & `llms.txt`, run `./verify_nsl_overhaul.sh` end-to-end across all 5 pillars from scratch, finalize `PYTORCH_BENCHMARK_REPORT.md` and `OVERHAUL_LEDGER.md`.

---

## Ledger & Rollback Governance
- Every phase/iteration logs: `Iter | Phase | Compile Time | Binary MB | Peak RAM MB | AI Pass % | Leak Bytes | NSL VRAM MB | NSL Tok/s | Speedup vs PyTorch | Status`.
- Any memory leak (`delta != 0` or sanitizer error), numerical parity drift (`> 0.005 nats` / `0.5%`), or compile/RAM regression is **BLOCKED** and reverted before advancing.

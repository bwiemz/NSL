# CUDA / PTX Backend Status

NSL emits PTX for custom `kernel` ops and for the FlashAttention/CSHA codegen
paths, loaded at runtime through cudarc (`nsl_kernel_launch`, `nsl_test_cuda_*`).
This document records the **public contract** of that path: what is validated,
on what silicon, and what guarantees do (and do not) hold.

> Tier: **Beta** (see [`STATUS.md`](../../STATUS.md)). The PTX path works and is
> validated on specific hardware, but it is not yet a cross-vendor or
> cross-architecture guarantee.

## Supported SM versions

| Capability                          | Minimum SM | Notes |
|-------------------------------------|-----------|-------|
| MMA / tensor-core matmul fragments  | sm_80     | `matmul_mma` fragment loads |
| General custom `kernel` ops         | sm_70+    | Scalar/elementwise PTX |

Validated silicon: **NVIDIA RTX 5070 Ti, sm_120** (2026-05-20).

## Numerical contract

- **Golden comparison against CPU reference is the correctness gate.**
- Where bit-exactness is not achievable (reductions, fast-math), kernels declare
  a tolerance; the staged tolerances for attention backward are 5e-3 / 2e-2 /
  4e-2 by stage.
- Determinism: NSL provides `nsl check --deterministic`. Kernels that use
  atomics or non-deterministic reduction order are flagged.

## Known gaps (do not assume these work)

These are tracked honestly so users don't over-trust the backend:

- sm_80/sm_90 (A100/H100-class) are **targeted and roofline-modeled** but the
  golden-validation rows are not yet recorded on this repo's hardware.
- Multi-GPU / NCCL collectives live in the **Experimental** distributed
  subsystem — not covered by this Beta contract.

## Golden CPU-reference test coverage

GPU correctness is gated by **CPU-reference golden tests**: a kernel's output is
compared against an independent CPU implementation of the same math. The
pattern splits into two halves so CI stays GPU-free while the GPU path remains
checkable on real silicon:

- **CPU-reference half** — pure-CPU oracle computation, runs on every
  `cargo test` (no GPU). This locks the oracle so it cannot silently drift.
- **GPU half** — `#[cfg(feature = "cuda")]` + `#[ignore]`, launched manually on
  a GPU box, asserts the kernel matches the oracle within the declared
  tolerance (bit-exact where achievable).

Representative tests (search the tree for the current set):

| Test | Oracle | Status |
|------|--------|--------|
| `crates/nsl-codegen/tests/csha_cuda_backward.rs` | CPU backward, all 7 grads | GPU-only (`cuda`+`#[ignore]`), single tile, heads=1 |
| `crates/nsl-codegen/tests/flash_attention_gqa_backward_gpu.rs` | CPU GQA backward | GPU-only, five GQA ratios |
| `crates/nsl-codegen/tests/ptx_metadata_public_api.rs` | declared regs / SMEM / target SM parsed from PTX text | CI (no GPU; static analysis) |

The static [`ptx_metadata`](../../crates/nsl-codegen/src/ptx_metadata.rs) report
(`nsl ptx-metadata <file.ptx>`) complements these: it surfaces per-kernel
register/shared-memory/target-SM figures from PTX text without a device, so a
reviewer can sanity-check occupancy assumptions against the golden runs.

## What to record when validating new silicon

When you validate a kernel on new hardware, add a row to
[`README.md`](README.md) and note:

- GPU model + SM (compute capability)
- CUDA toolkit + driver version
- Register usage / SMEM per kernel, target occupancy (cross-check with
  `nsl ptx-metadata`)
- Stream/synchronization assumptions
- Golden tolerance vs CPU reference (bit-exact preferred)

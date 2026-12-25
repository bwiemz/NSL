# nsl-codegen architecture

`nsl-codegen` turns the type-checked NSL AST into native object code via
Cranelift, and runs the analysis/optimization passes in between. It is by far
the largest crate in the workspace, so this document maps its modules onto the
subsystems they belong to.

## Stable public API

Only a small, curated surface is intended for outside use. These are
re-exported at the crate root and are covered by the usual
backwards-compatibility expectations:

- `compile`, `compile_module`, `compile_entry`, `compile_test`,
  `compile_standalone`, and the `compile_*_returning_plan` family — the
  compilation entry points.
- `CompileOptions` — the configuration struct threaded through every pass.
- `CodegenError` — the crate error type.
- `create_weight_object`, `StandaloneConfig`, and the `WrgaInputs` /
  decorator-config structs consumed by the CLI.

Everything else is implementation detail. The modules are still reachable at
their crate-root paths for the CLI and the integration-test suite.

## Subsystems

Every module is declared at the crate root; `lib.rs` groups the declarations by
subsystem, and this is the map:

| Subsystem | Responsibility | Representative modules |
|--------|----------------|------------------------|
| `core` | The compilation pipeline itself | `compiler`, `stmt`, `expr`, `func`, `closure`, `context`, `linker`, `c_header`, `c_wrapper`, `ownership`, `standalone` |
| `gpu` | The CUDA/PTX backend & kernel lowering | `backend_ptx`, `kernel_ir`, `kir_verify` (re-exported from the `nsl-kir` leaf crate), `gpu_specs`, `gpu_target`, `kernel*`, `matmul_mma`, `ptxas_validation` |
| `training` | Autodiff & training-time codegen | `ad_rules`, `source_ad`, `wengert`, `wengert_lower`, `vmap`, `training_report`, `native_optim` |
| `quantization` | Reduced-precision execution | `weight_aware`, `pca_*` |
| `distributed` | Parallelism strategies | `tensor_parallel`, `context_parallel`, `pipeline`, `moe*`, `cpdt*` |
| `analysis` | Cost model, fusion, planning | `cost_model`, `autotune`, `fusion*`, `ew_chain_fusion`, `memory_planner`, `profiling`, `inspect`, `flash_attention*` |
| `experimental` | Research subsystems (**unstable**) | `cep*`, `cfie*`, `csha*`, `wggo*`, `wrga*`, `fase*`, `speculative` |

## Experimental vs. supported

The `experimental` group is the research-grade subsystems described in
`docs/research/`. They compile and are tested, but their APIs, CLI flags, and
on-disk formats are explicitly **not stable** and may change or be removed
between releases. Treat them as opt-in.

## Pipeline overview

```
AST (nsl-ast) + TypeMap (nsl-semantic)
        │
        ▼
  compiler::Compiler           core
        │  collect → declare → compile (kernels, functions, main)
        ▼
  analysis passes              analysis / training / quantization / distributed
        │  fusion, AD, cost model, memory planning, …
        ▼
  kernel lowering              gpu
        │
        ▼
  object emission + linking    core::linker
        │
        ▼
  native object / shared lib
```

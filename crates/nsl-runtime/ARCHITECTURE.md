# nsl-runtime architecture

`nsl-runtime` is the static library linked into every compiled NSL program. It
is the **C ABI boundary**: Cranelift-generated code calls into it through
`extern "C"` functions that take raw pointers. That shapes everything about the
crate's public surface.

## FFI safety contract

Because almost every public function is an `extern "C"` raw-pointer entry point,
marking each one `unsafe` with its own `# Safety` block would add boilerplate to
hundreds of call sites that the compiler emits, not humans. Instead the crate
states one contract that **all** FFI functions uphold (see the crate-level docs
in `src/lib.rs`), and individual modules document deviations:

- **Ownership** — pointers are borrowed for the call only unless documented
  otherwise. Allocating functions return a pointer freed by the matching
  `*_free`.
- **Nullability** — inputs must be non-null and aligned unless documented
  nullable; violating this is UB.
- **Lifetimes** — returned pointers are valid until their free/reset call or
  until the owning arena drops.
- **Alignment & layout** — tensor buffers must match the layout the compiler
  emits. `nsl-codegen` and `nsl-runtime` are two halves of one ABI and must be
  built from the same revision.
- **Errors** — failures are reported via documented sentinel values, never by
  unwinding across the ABI. Panics are treated as aborts.

Boundary fuzz/property tests live in `src/fuzz.rs` (`cfg(test)`).

## Subsystems

Every module is declared at the crate root (`nsl_runtime::foo`). By subsystem:

| Subsystem | Modules |
|-----------|---------|
| Language builtins / base runtime | `tensor`, `string`, `list`, `dict`, `closure`, `math`, `memory`, `io`, `mapped_files`, `slab` |
| Autodiff and training | `autodiff`, `grad_context`, `checkpoint`, `zero`, `fase_step`, `fase_bc`, `muon`, `optim_step` |
| Reduced precision | `fp8`, `mxfp8`, `quantize`, `packing`, `sr_bf16` |
| Attention | `flash_attention`, `sdpa_gqa`, `pca_rope_runtime`, `pca_tier_b_runtime` |
| Data and tokenization | `dataloader`, `data_source`, `tokenizer`, `sampling` |
| Serving | `cfie`, `serving`, `paged_kv`, `speculative`, `disaggregated` |
| Parallelism | `tensor_parallel`, `pipeline`, `moe` |
| PEFT adapters | `fused_adapter` |
| Profiling, tracing, health | `profiler`, `profiling`, `kernel_profiler`, `tensor_trace`, `health`, `inspect` |
| Always-on interop | `c_api`, `dlpack`, `weight_provider` |
| Framework bridges (`feature = "interop"`) | `safetensors_io`, `huggingface`, `onnx`, `onnx_proto`, `weight_map`, `trace` |

A runtime function exists for one of three callers: code the compiler emits
(a row in `nsl-abi`'s table), a C host (`c_api`, `dlpack`), or the `nsl`
binary. One with none of them is dead; it can only be reached by its own
tests, and is better deleted.

## Feature flags

- `interop` — safetensors / Hugging Face / ONNX bridges. When disabled,
  `interop_stubs` provides the FFI symbols the compiler always declares, so the
  linker is satisfied even if the program never calls them.
- `onnx-rt-op` — ONNX Runtime custom-op registration surface.
- `cuda` — the CUDA driver backend.
- `test-hooks` — test-only introspection re-exports.

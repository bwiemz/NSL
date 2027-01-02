# Effects & Capabilities (`needs` & `provide`)

Functions may declare required runtime capabilities after their return type:

```nsl
fn load_shard(path: str) -> Tensor<[1024, 1024], bf16> needs { Fs, Gpu } fails { IoError }:
    let raw = read_file(path)?
    return zeros([1024, 1024]).to(bf16).to(cuda)
```

## Capability Set (`EffectSet`)

- `Io` — stdout/stderr/stdin (`print`, `read_line`)
- `Fs` — filesystem / checkpoint IO (`read_file`, `write_file`, `model_save`, `save_safetensors`, `load_safetensors`, `load_mmap`; `model_load` requires `Fs, Mutation`)
- `Random` — stochastic RNG (`rand`, `randn`, `dropout`, `bernoulli`, `randint`, `multinomial`)
- `Mutation` — in-place tensor/state/model mutation (`model_load` mutates `model` in place)
- `Gpu` — CUDA device transfers, launches, and VRAM telemetry
- `Grad` — autograd tape / `with grad:` / `grad` blocks
- `Comm` — distributed collectives (`nsl_tp_*`, `nsl_pipeline_*`)

`fn main()` can omit `needs { ... }` for ambient host capabilities, or declare exact capabilities (`needs { Io }`) cleanly when instantiating and calling `.forward(x)` on pure models such as `RMSNorm`, `LayerNorm`, or `Linear`.

## Handling Effects Locally with `provide`

Use `provide { ... }:` to satisfy or scope capabilities for a block without leaking them into an enclosing function's `needs { ... }` contract:

```nsl
fn deterministic_helper(x: Tensor<[4], f32>) -> Tensor<[4], f32> needs { }:
    provide { Random }:
        return x + randn([4]) * 0.0
```

Missing declared effects fail with `E0401` (`effects.undeclared_need`), and unknown capability names fail with `E0402`.

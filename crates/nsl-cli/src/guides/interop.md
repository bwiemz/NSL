# Safetensors, Checkpoints & Data Files (`interop`)

## Safetensors Dictionaries (`Fs` effect)

Both string literals and `str` variables/expressions work as paths:

```nsl
fn roundtrip(path: str, w: Tensor<[4, 4], f32>) -> Tensor<[4, 4], f32> needs { Fs } fails { IoError }:
    let weights = {"w": w}
    save_safetensors(weights, path)
    let loaded = load_safetensors(path, 0)
    return loaded["w"]
```

- `save_safetensors(weights: dict<str, Tensor>, path: str) -> void needs { Fs } fails { IoError }`
- `load_safetensors(path: str, device: int = 0) -> dict<str, Tensor> needs { Fs } fails { IoError }` (`0` = CPU, `1` = CUDA)

## Model Checkpoints (`.nslm` / `.safetensors`)

```nsl
model Tiny:
    param w: Tensor<[4, 4], f32> = ones([4, 4])

fn save_and_reload(m: Tiny, path: str) -> void needs { Fs, Mutation } fails { IoError }:
    model_save(m, path)
    model_load(m, path)
```

- `model_save(model: Model, path: str) -> void needs { Fs } fails { IoError }` — read-only checkpoint save.
- `model_load(model: Model, path: str) -> void needs { Fs, Mutation } fails { IoError }` — mutates `model` parameters/buffers in place.

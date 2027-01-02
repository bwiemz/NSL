# Canonical NSL Grammar & Syntax Card

## Declarations

```nsl
import nsl.nn.layers as layers
from nsl.nn.norms import RMSNorm

struct Config:
    d_model: int
    vocab_size: int

enum Precision:
    F32
    Bf16

model Block(d_model: int):
    param w: Tensor<[d_model, d_model], bf16> = randn([d_model, d_model]).to(bf16)
    buffer scale: Tensor<[1], f32> = ones([1])

    fn forward(self, x: Tensor<[B, d_model], bf16>) -> Tensor<[B, d_model], bf16> needs { Gpu }:
        return x @ self.w

fn train_step(x: &Tensor<[B, D], bf16>) -> Tensor<[B, D], bf16> needs { Grad } fails { ShapeMismatch }:
    let out = x.clone()
    with grad:
        out = out * 2.0
    return out
```

## Diagnostic Codes Quick Reference

- `E0201`: Legacy string dim (`batch="B"` -> `B`)
- `E0202`: Removed `Param<...>` / `Buffer<...>` type (`param f: Tensor<...>` / `buffer f: Tensor<...>`)
- `E0203`: Invalid `param` field type (must be tensor or submodule)
- `E0206`: Invalid `buffer` field type (must be tensor)
- `W0204`: Missing `param` or `buffer` modifier on model tensor field
- `E0210`: Signature clause order (`fn f(...) -> T needs { ... } fails { ... }:`)
- `E0401`: Undeclared capability in `needs { ... }`
- `E0402`: Unknown effect name
- `E0410` / `E0411` / `E0413`: `?` or `fail` without matching `fails { ... }`
- `E0420`: Attempted mutation of read-only `&T` borrow

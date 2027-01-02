# Tensors, Shapes & DTypes

## Canonical Tensor Syntax

- Fully specified: `Tensor<[B, S, D], bf16>` or `Tensor<[768, 2048], f32>`
- Bounded symbolic dim: `Tensor<[B, S < 4096, D], bf16>`
- Wildcard dim: `Tensor<[_, D], f32>`
- Unconstrained shape/dtype (local inference or helpers): `Tensor`
- Explicit device suffix (FFI/transfer boundaries only): `Tensor<[B, D], bf16, cuda>`

## Supported DTypes

- Floating point: `f32`, `f64`, `bf16`, `fp16`, `fp8_e4m3`, `fp8_e5m2`
- Integer & boolean: `i8`, `i16`, `i32`, `i64`, `u8`, `i4`, `bool`

Use `.to(bf16)` / `.to(f32)` for dtype casts and `.to(cuda)` / `.to(cpu)` for device transfers. Mixed-dtype ops without an explicit `.to(...)` fail semantic checking.

## Shape & View Operations (Methods & Free Functions)

Both method syntax and free-function syntax are supported:

```nsl
fn shape_ops(x: Tensor<[2, 4, 8], f32>) -> Tensor<[1, 8, 4], f32>:
    let a = x.reshape([2, 32]).transpose(0, 1)
    let b = reshape(a, [4, 16])
    let c = transpose(b, 0, 1)
    let s = slice(c, 0, 0, 8)
    let u = unsqueeze(s, 0)
    let z = squeeze(u, 0)
    let p = cat([z, z], 0)
    return p.slice(0, 0, 8).reshape([1, 8, 4])
```

- Methods: `x.reshape(shape)`, `x.transpose(d0, d1)`, `x.slice(dim, start, end)`, `x.unsqueeze(dim)`, `x.squeeze([dim])`, `x.contiguous()`, `x.expand(shape)`, `x.select(dim, idx)`
- Free functions: `reshape(x, shape)`, `transpose(x, d0, d1)`, `slice(x, dim, start, end)` / `tensor_slice(...)`, `cat(list, dim)` / `tensor_cat(...)`, `stack(list, dim)`, `unsqueeze(x, dim)`, `squeeze(x[, dim])`, `contiguous(x)`

## Write This / Not

| Write this | Not | Error |
|---|---|---|
| `Tensor<[B, S, D], bf16>` | `Tensor<[b="B", s="S", d="D"], bf16>` | `E0201` |
| `m.to(cuda)` after constructing `m` | `param w: Tensor<[4, 4], f32, cuda>` on model field | `E0205` |
| `x.to(bf16) + y` | implicit mixed `f32 + bf16` | dtype mismatch |

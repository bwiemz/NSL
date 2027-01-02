# NeuralScript Quickstart

NeuralScript (NSL) is a statically typed, indentation-scoped tensor and systems language with effect tracking, explicit trainable parameters, and verified GPU training.

## Project Lifecycle

```bash
nsl new my_model
cd my_model
nsl check src/main.nsl
nsl test tests/
nsl run src/main.nsl
nsl bench src/main.nsl
```

## Canonical Program Structure

```nsl
import nsl.nn.norms as norms

model MLP(d_in: int, d_out: int):
    param w1: Tensor<[d_in, d_out], bf16> = randn([d_in, d_out]).to(bf16) * 0.02
    buffer step_scale: Tensor<[1], f32> = ones([1])

    fn forward(self, x: Tensor<[B, d_in], bf16>) -> Tensor<[B, d_out], bf16>:
        return (x @ self.w1) * self.step_scale.to(bf16)

fn main() needs { Io, Random, Gpu, Grad }:
    let m = MLP(64, 16).to(cuda)
    let batch = {"input_ids": randn([4, 64]).to(bf16).to(cuda)}
    with no_grad:
        let out = m.forward(batch["input_ids"])
        print(out.shape)
```

## Assertions & Tests

```nsl
@test
fn test_checks():
    let x = ones([2, 2])
    let y = ones([2, 2])
    assert(x.shape[0] == 2, "expected 2 rows")
    assert x.shape[1] == 2
    assert_eq(x.shape[0], 2)
    assert_close(x, y, 1e-5)
```

- `assert(cond, "msg")` and statement-form `assert cond` / `assert cond, "msg"` abort on false conditions.
- `assert_eq(a, b)` checks scalars, strings, or containers; `assert_close(a, b, tol)` (or `assert_close(a, b, rtol, atol)`) compares tensors.

## Write This / Not

| Write this | Not | Why |
|---|---|---|
| `Tensor<[B, S, D], bf16>` | `Tensor<[batch="B", seq="S", d="D"], bf16>` | Symbolic dims are bare identifiers (`E0201`). |
| `param w: Tensor<[D, D], bf16>` | `w: Param<[D, D], bf16>` | `param` is a model field modifier, not a type (`E0202`). |
| `buffer cache: Tensor<[S, D], f32>` | `cache: Buffer<[S, D], f32>` | `buffer` marks non-trainable state explicitly (`E0202`). |
| `fn f() -> T needs { Fs } fails { IoError }:` | `fn f() needs { Fs } -> T:` | `needs` and `fails` follow the return type (`E0210`). |
| `train(model: m, optimizer: AdamW(lr: 3e-4, wd: 0.01), precision: bf16):` | `train(model=m, precision="bf16"):` | Unified training block with `step(batch): return loss`. |

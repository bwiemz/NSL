<!-- owner: @bwiemz -->

# Syntax Reference

One-page cheat sheet. For complete semantics, every section links to the authoritative [`spec/`](../../spec/) file.

## Bindings — `let`, `const`

```python
let x = 3                       # mutable
const PI = 3.14                 # immutable
let (a, b) = (1, "one")         # tuple destructuring
let [head, *rest] = [1, 2, 3]   # list destructuring
x += 1                          # also -= *= /= //= %=
```

## Functions — `fn`

```python
fn add(a: int, b: int) -> int:
    return a + b

fn twice(f: (int) -> int, x: int) -> int:
    return f(f(x))

print(twice(|x| x * 2, 5), add(a = 1, b = 2))   # 20 3
```

Parameters without an annotation are tensors. A program with no statements
outside its definitions runs its `fn main()`, and so does one whose only
statements are `const` declarations, unless something outside `main` names it.
With other statements, those are the program, and a `fn main` that nothing
calls is a compile error.

## Numbers, strings and containers

```python
print(7 / 2, 7 // 2, -7 % 3)                    # 3.5 3 2
print(0 < x <= 10)                              # comparisons chain
print([1, 2.5])                                 # one element type: list of float
let ages = {"bo": 4, "ann": 3}                  # str keys, one value type, insertion order
print("ann" in ages, 2 in [1, 2], "ell" in "hello")
print(len(xs), sum(xs), mean(xs), min(xs), max(xs), sorted(xs), min(1, 2))
print(map(|x| x * 2, xs), filter(|x| x > 1, xs), [x * 2 for x in xs if x > 1])
print("hello"[1:3], "hello"[::-1])              # strings count characters
```

## Control flow

```python
for i in 0..10:                 # counted, not stored; 0..=10 includes 10
    continue
for (i, name) in enumerate(names):
    print(i, name)
for (x, y) in zip(xs, ys):
    print(x, y)

match n:
    case 0:
        print("none")
    case 1 | 2:
        print("few")
    case k if k < 0:
        print("negative")
    case _:
        print("many")
```

## `struct` and `enum`

```python
struct Config:
    lr: float
    steps: int
enum Mode:
    Train
    Eval

let c = Config(lr = 0.1, steps = 10)   # every field, in order
c.steps = 20
let m = Mode.Eval
```

Full reference for all of the above: [`spec/01-syntax-fundamentals.nsl.md`](../../spec/01-syntax-fundamentals.nsl.md).

## Tensor types

```python
let x: Tensor<[32, 768], fp32, cpu> = randn([32, 768])
let y: Tensor<[batch="B", heads="H", seq="S"], fp8>

print(x[0], x[-1], x[2:5], x[:, 0], x[1:3, -2:])  # new tensors; an index drops its axis
for row in x:                                      # x[0], x[1], ...
    print(row.sum().item())
print(x[0, 1])                                     # an index for every axis: a float
x[0, 1] = 2.0                                      # writes that element
```

Gradients flow through rows and slices. `x[0, 1]` is a plain number, like
`.item()`, so none flows through it; `x[0][1]` is a tensor.

A NaN stays a NaN through `relu` and `sign` (on the CPU; the CUDA kernels of
these two give 0), and `topk` ranks it above every number. `argmax` and
`argmin` pass over it, unlike NumPy's, which answer with its position.
`multinomial(weights, n)` takes finite weights that are not negative: give it
`softmax(logits, -1)`, not logits.

A row or a slice is a new tensor, not a view (NumPy and PyTorch give views):
after `let row = x[0]`, writing `row[0] = 1.0` leaves `x` unchanged, and
`copy_data(x[0], v)` is a compile error, as the write would be lost. A tensor
read out of a dict is a copy in the same way; `d["w"] = v` replaces the entry.
`x.T`, `transpose` and `reshape` do write through to `x`.

Full reference: [`spec/02-tensor-type-system.nsl.md`](../../spec/02-tensor-type-system.nsl.md).

## Pipe operator — `|>`

```python
let y = x |> norm |> linear |> gelu
```

Full reference: [`spec/01-syntax-fundamentals.nsl.md`](../../spec/01-syntax-fundamentals.nsl.md).

## `model` blocks

```python
model MLP:
    w: Tensor = randn([512, 1408])
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w
```

Full reference: [`spec/04-model-definition.nsl.md`](../../spec/04-model-definition.nsl.md).

## `train` blocks

```python
train(model=m, epochs=100):
    optimizer: AdamW(lr=0.001)
    step(batch):
        let loss = mse_loss(m.forward(batch.x), batch.y)
```

Full reference: [`spec/05-training-loop.nsl.md`](../../spec/05-training-loop.nsl.md).

## Autodiff — `grad`, `@no_grad`, `@checkpoint`

```python
let g = grad(loss, params)
@no_grad
fn evaluate(m, x): ...
```

Full reference: [`spec/03-automatic-differentiation.nsl.md`](../../spec/03-automatic-differentiation.nsl.md).

## Quantization — `quant`

```python
quant static quantized from model:
    default: int4, per_group(128)
    exclude: ["*norm*"]
```

Full reference: [`spec/06-quantization.nsl.md`](../../spec/06-quantization.nsl.md).

## GPU kernels — `kernel`

```python
kernel my_kernel(x: Tensor<[N]>, out: Tensor<[N]>):
    let i = thread.x
    out[i] = x[i] * 2
```

Full reference: [`spec/09-hardware-abstraction.nsl.md`](../../spec/09-hardware-abstraction.nsl.md).

## Decorators

| Decorator | Purpose | Spec |
|---|---|---|
| [`@export`](Glossary.md#dec-export) | Mark function as C-ABI exported | [`spec/11-interoperability.nsl.md`](../../spec/11-interoperability.nsl.md) |
| [`@inspect`](Glossary.md#dec-inspect) | Dev-time shape/value inspection | [`Development-Setup`](Development-Setup.md#devtools) |
| [`@flash_attention`](Glossary.md#dec-flash-attention) | Lower to FA-2 kernel | [`Optimization-Passes`](Optimization-Passes.md) |
| [`@cpdt`](Glossary.md#dec-cpdt) | Weight-aware compilation | [`spec/06-quantization.nsl.md`](../../spec/06-quantization.nsl.md) |
| [`@no_grad`](Glossary.md#dec-no-grad) | Disable autodiff tape | [`spec/03-automatic-differentiation.nsl.md`](../../spec/03-automatic-differentiation.nsl.md) |
| [`@checkpoint`](Glossary.md#dec-checkpoint) | Gradient checkpointing | [`spec/03-automatic-differentiation.nsl.md`](../../spec/03-automatic-differentiation.nsl.md) |
| [`@fuse`](Glossary.md#dec-fuse) | Elementwise fusion hint | [`spec/09-hardware-abstraction.nsl.md`](../../spec/09-hardware-abstraction.nsl.md) |
| [`@autotune`](Glossary.md#dec-autotune) | Build-time kernel tuning | M26 milestone spec |

**Not implemented:** `@tie_weights` appears in
[`spec/04-model-definition.nsl.md`](../../spec/04-model-definition.nsl.md) but
has no implementation; the compiler refuses it with a typed error (Milestone
A). Share weights by assigning the same tensor to both fields. The full
closed decorator namespace lives in
`crates/nsl-semantic/src/decorator_registry.rs`; unknown names are compile
errors with did-you-mean suggestions.

---

*Last structurally verified against commit `9a1b512e` on 2026-04-21. If the crate graph or pass order in this page no longer matches reality, open an issue tagged `docs-rot`.*

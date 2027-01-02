# Training Loop & Autodiff Scopes

## Unified `train(...)` + `DataLoader` + `scheduler` + `callbacks`

```nsl
from nsl.nn.losses import mse_loss

model Tiny:
    param w: Tensor<[4, 4], f32> = randn([4, 4]) * 0.02

    fn forward(self, x: Tensor<[B, 4], f32>) -> Tensor<[B, 4], f32>:
        return x @ self.w

fn run_training(tokens_path: str) -> void needs { Fs, Io, Random, Mutation, Grad } fails { IoError }:
    let m = Tiny()
    # load_mmap(path, dtype_tag): 0 = f64, 1 = f32, 2 = i32, 3 = u16 tokens
    let tokens = load_mmap(tokens_path, 3)
    let loader = DataLoader(tokens, batch_size = 8, seq_len = 16, shuffle = false, drop_last = true)
    let x = ones([2, 4])
    let y = zeros([2, 4])

    train(model: m, optimizer: AdamW(lr: 0.0003, wd: 0.01), epochs: 2):
        scheduler: warmup_cosine(warmup_steps = 10, total_steps = 100, min_lr = 0.00003)
        step(batch):
            let pred = m.forward(x)
            return mse_loss(pred, y)
        callbacks:
            on_step(step, loss):
                let loss_val = loss.item()
                print(step, loss_val)
```

- Both header `optimizer: AdamW(lr: ..., wd: ...)` and indented `optimizer:` / `scheduler:` / `callbacks:` sections are supported without needing an explicit `AdamW` import, and both `step(batch): return loss` and `step(batch): let loss = ...` work identically (`precision: bf16` targets SwiGLU/attention pre-norm blocks and requires `--source-ad` on `nsl run`/`nsl build`).
- In `callbacks: on_step(step, loss):`, `step` is `int` and `loss` is `Tensor`: extract a scalar via `let loss_val = loss.item()` and print with `print(loss.item())` or `print(loss)`.
- Canonical `scheduler:` values: `warmup_cosine(warmup_steps=..., total_steps=..., min_lr=...)`, `cosine_anneal(t_max=..., eta_min=...)`, `constant_lr()`, `step_lr(...)`, `exponential_lr(...)`, `linear_decay(...)`, `warmup_stable_decay(...)`, `one_cycle(...)` — or omit `scheduler:` completely when fixed base LR is desired.

## Explicit Gradient Scopes (`with grad:`, `with no_grad:`, `let (loss, dw) = grad(w):`)

```nsl
fn step_grad(x: Tensor<[2, 4], f32>, w: Tensor<[4, 4], f32>) -> Tensor<[4, 4], f32> needs { Grad }:
    let (loss, dw) = grad(w):
        let y = x @ w
        sum(y * y)
    return dw
```

- `with grad:` — enable gradient recording for the block (`Grad` effect).
- `with no_grad:` — disable gradient recording for inference, sampling, or validation steps.
- `let (loss, dw) = grad(w):` — differentiate the block's trailing scalar expression with respect to tensor `w`. The block **must** end with the bare scalar loss expression (e.g. `sum(y * y)`), NOT `let loss = ...` or `return ...`.

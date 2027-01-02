# Models, Parameters & Buffers

Inside a `model` declaration, every tensor field declares whether it is a trainable `param` or non-trainable `buffer` state:

```nsl
from nsl.nn.layers import Linear

model RoPE(head_dim: int, max_seq: int):
    buffer inv_freq: Tensor<[head_dim], f32> = ones([head_dim])

model Block(d_model: int):
    param attn: Linear = Linear(d_model, d_model)
    param scale: Tensor<[d_model], bf16> = ones([d_model]).to(bf16)
    buffer cos_cache: Tensor<[128, 128], f32> = ones([128, 128])
    n_heads: int = 8

    fn forward(self, x: Tensor<[B, d_model], bf16>) -> Tensor<[B, d_model], bf16>:
        return self.attn(x) * self.scale
```

## Rules

- `param field: Tensor<...>` or `param sub: SubModel(...)` -> included in optimizer parameter lists (`E0203` if used on scalar config types like `int`/`float`).
- `buffer field: Tensor<...>` -> non-trainable state: zero gradient, zero optimizer moment buffers, preserved across checkpoints (`E0206` if non-tensor).
- Plain scalar config fields (`n_heads: int = 8`, `eps: float = 1e-5`) need no `_`-prefix.
- Legacy `_`-prefix and `inv_freq` name heuristics are retired; use `buffer` explicitly.

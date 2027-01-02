# Ownership, Borrowing (`&T`) & FBIP

## Immutable Borrows (`&T`)

Use `&Tensor<...>` for read-only parameters that must not be mutated or consumed:

```nsl
fn rms_score(x: &Tensor<[B, D], f32>) -> Tensor<[B, 1], f32>:
    return mean(x * x, dim: -1, keepdim: true)
```

- Attempting to mutate a borrowed `&T` binding (`x = ...`) or field is rejected with `E0420` (`borrow.mutate_borrowed`).
- Returning a `&T` borrow (`-> &Tensor<...>`) is rejected at semantic check time.
- Functional But In-Place (FBIP) reuse reclaims uniquely owned intermediate buffers safely without violating gradient tapes.
- Pass `--linear-types` to `nsl check` / `nsl run` to enforce strict affine move semantics on every tensor binding.

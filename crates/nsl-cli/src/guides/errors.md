# Error Handling (`fails`, `?`, `catch`, `??`, `fail`)

Fallible functions declare possible error types post-return after `needs`:

```nsl
fn parse_dim(raw: str) -> int fails { ParseError, ValueError }:
    if raw == "":
        fail ValueError("empty dimension")
    return 64
```

## Standard Error Types

`Error`, `IoError`, `ShapeMismatch`, `ParseError`, `KeyError`, `ValueError`, `RuntimeError`, `GradError`, `DeviceError` (plus user-defined `struct` / `enum` error types).

## Propagation & Recovery

- `expr?` — propagate failure to enclosing `fails { ... }` function (or unwrap `Optional<T>`); requires `fails` clause on enclosing `fn` (`E0410`).
- `expr catch { Pat => fallback, _ => default }` — handle errors inline into a recovery expression (`E0412` on arm type mismatch).
- `opt ?? default` — unwrap `Optional<T>` / nullable value with lazy fallback (`E0415` on fallback type mismatch).
- `fail err` — abort/return an error declared in enclosing `fails { ... }` (`E0411` / `E0413`).

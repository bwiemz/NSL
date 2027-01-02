//! Auto-generated `SKILL.md` (`nsl doc skill`) and `llms.txt` (`nsl doc llms`)
//! synthesized directly from `clap` CLI definitions, `nsl-semantic` builtins,
//! and parsed `stdlib/nsl/**` modules.

use std::fmt::Write as _;
use std::path::Path;

use clap::Command;

use crate::{cli_reference, stdlib_reference};

pub(crate) fn render_skill_md(cli: &Command, stdlib_root: &Path) -> Result<String, String> {
    let mut out = String::new();
    writeln!(
        &mut out,
        "---\nname: neuralscript\ndescription: NeuralScript (NSL) canonical language, compiler CLI, effect/error model, and standard library skill generated directly from the toolchain.\n---\n"
    ).unwrap();
    writeln!(&mut out, "# NeuralScript (`nsl`) Toolchain Skill\n").unwrap();
    writeln!(
        &mut out,
        "> Auto-generated from `clap` CLI, `nsl-semantic` builtins, and `stdlib/nsl/**`. Do not hand-edit; regenerate with `nsl doc skill > SKILL.md`.\n"
    ).unwrap();

    writeln!(&mut out, "## Canonical R2 Idioms (Write This / Not)\n").unwrap();
    writeln!(&mut out, "| Write this | Not | Rule / Code |").unwrap();
    writeln!(&mut out, "|---|---|---|").unwrap();
    writeln!(&mut out, "| `Tensor<[B, S, D], bf16>` | `Tensor<[b=\"B\", s=\"S\", d=\"D\"], bf16>` | Bare symbolic dims (`E0201`) |").unwrap();
    writeln!(&mut out, "| `param w: Tensor<[D, D], bf16>` | `w: Param<[D, D], bf16>` | Model field modifier (`E0202`/`W0204`) |").unwrap();
    writeln!(&mut out, "| `buffer inv_freq: Tensor<[D], f32>` | `inv_freq: Buffer<[D], f32>` or `_`-prefix magic | Explicit non-trainable buffer (`E0202`) |").unwrap();
    writeln!(&mut out, "| `fn f() -> T needs {{ Fs }} fails {{ IoError }}:` | `fn f() needs {{ Fs }} -> T:` | Post-return `needs`/`fails` order (`E0210`) |").unwrap();
    writeln!(&mut out, "| `provide {{ Fs }}:` / `with grad:` / `with no_grad:` | Global ambient toggles | Scoped capabilities & AD contexts |").unwrap();
    writeln!(&mut out, "| `x?`, `expr catch {{ Pat => val }}`, `opt ?? default` | Unchecked panics | Structured failure propagation & handling |").unwrap();
    writeln!(&mut out, "| `train(model: m, optimizer: AdamW(lr: 3e-4, wd: 0.01), precision: bf16):` + `step(batch): return loss` | Legacy `loss = ...` without return | Unified training block (`precision: bf16` targets pre-norm SwiGLU/attention with `--source-ad`) |").unwrap();
    writeln!(&mut out, "| `let (loss, dw) = grad(w):` | `grad(w) -> (dw):` | Explicit gradient block syntax |").unwrap();
    writeln!(&mut out, "| `assert(cond, \"msg\")` / `assert cond` / `assert_close(a, b, tol)` | `assert_eq` on tensors | Use `assert_close` for tensors; `assert` works in both call and statement forms |").unwrap();
    writeln!(&mut out, "| `x.reshape([...])`, `x.transpose(0, 1)`, `x.slice(...)` or free `reshape`/`transpose`/`slice`/`cat`/`stack`/`unsqueeze`/`squeeze` | Calling unlisted aliases | Both tensor methods and free functions are supported |").unwrap();
    writeln!(&mut out).unwrap();

    writeln!(&mut out, "## Canonical Training, Data Loading & Autodiff\n").unwrap();
    writeln!(&mut out, "- `load_mmap(path, dtype_tag)`: memory-map binary shard (`0` = `f64`, `1` = `f32`, `2` = `i32`, `3` = `u16` tokens), `needs {{ Fs }}`.").unwrap();
    writeln!(&mut out, "- `DataLoader(tokens, batch_size=..., seq_len=..., shuffle=false, drop_last=true)`: batch iterator (`for batch in loader:`).").unwrap();
    writeln!(&mut out, "- Stdlib losses (`from nsl.nn.losses import cross_entropy, mse_loss, l1_loss, bce_loss`) and pure layers (`from nsl.nn.norms import RMSNorm, LayerNorm`, `from nsl.nn.linear import Linear`) are `Pure` (`fn main()` may omit `needs` for ambient host capabilities, or declare exact `needs {{ Io }}`).").unwrap();
    writeln!(&mut out, "- `train(...)` sections: `optimizer: AdamW(...)` (header or indented; no stdlib import needed), optional `scheduler: warmup_cosine(warmup_steps=..., total_steps=..., min_lr=...)` / `cosine_anneal(...)` / `constant_lr()` (omit `scheduler:` for fixed base LR), `step(batch): return loss`, `callbacks: on_step(step, loss):`.").unwrap();
    writeln!(&mut out, "- Inside `callbacks: on_step(step, loss):`, `step` is `int` and `loss` is `Tensor` — extract a scalar via `let loss_val = loss.item()` and print with `print(loss.item())` or `print(loss)`.").unwrap();
    writeln!(&mut out, "- Assertions: `assert(cond, \"msg\")`, statement-form `assert cond` / `assert cond, \"msg\"`, `assert_eq(a, b)` (scalars/strings/containers), `assert_close(a, b, tol)` or `assert_close(a, b, rtol, atol)` (tensors).").unwrap();
    writeln!(&mut out, "- Explicit gradients: `let (loss, dw) = grad(w):` (`needs {{ Grad }}`); `with grad:` / `with no_grad:`. A `grad(...)` block MUST end with the bare scalar loss expression (e.g. `sum(y)`), NOT `let loss = ...` or `return ...`.").unwrap();
    writeln!(&mut out, "\n```nsl\nfn step_grad(x: Tensor<[2, 4], f32>, w: Tensor<[4, 4], f32>) -> Tensor<[4, 4], f32> needs {{ Grad }}:\n    let (loss, dw) = grad(w):\n        let y = x @ w\n        sum(y * y)\n    return dw\n```\n").unwrap();

    writeln!(&mut out, "## CLI Subcommands (Live `clap` Surface)\n").unwrap();
    let cli_md = cli_reference::render_markdown(cli);
    for line in cli_md.lines() {
        if line.starts_with("## `nsl ") {
            writeln!(&mut out, "- {}", line.trim_start_matches("## ")).unwrap();
        }
    }
    writeln!(&mut out).unwrap();

    writeln!(&mut out, "## Agent Discovery Commands\n").unwrap();
    writeln!(&mut out, "- `nsl guide [topic] [--format json]` — offline indexed language guides (`quickstart`, `tensors`, `models`, `effects`, `errors`, `training`, `ownership`, `interop`, `syntax`)").unwrap();
    writeln!(&mut out, "- `nsl map [--sig PATTERN] [--module MOD] [--effect EFF] [--format json]` — search typed builtin & stdlib signatures").unwrap();
    writeln!(&mut out, "- `nsl show --docs <symbol> [--format json]` — inspect full signature, effects, and doc comments").unwrap();
    writeln!(&mut out, "- `nsl check --format json <file>` / `nsl test --format json <file>` — structured diagnostics (`code`, `rule`, `suggestion`; exit code `2` on 0 matching tests)").unwrap();
    writeln!(&mut out).unwrap();

    writeln!(&mut out, "## Builtin Functions & Effects\n").unwrap();
    writeln!(&mut out, "| Symbol | Signature | Effects | Summary |").unwrap();
    writeln!(&mut out, "|---|---|---|---|").unwrap();
    for b in nsl_semantic::builtins::builtin_docs() {
        writeln!(
            &mut out,
            "| `{}` | `{}` | `{}` | {} |",
            b.name, b.signature, b.effects, b.summary
        )
        .unwrap();
    }
    writeln!(&mut out).unwrap();

    writeln!(&mut out, "## Standard Library Modules (`stdlib/nsl/**`)\n").unwrap();
    let mods = stdlib_reference::collect_modules(stdlib_root)?;
    for m in &mods {
        writeln!(&mut out, "### `{}` (`{}`)\n", m.path, m.file).unwrap();
        if let Some(first) = m.docs.first() {
            writeln!(&mut out, "{first}\n").unwrap();
        }
        for e in &m.entries {
            writeln!(&mut out, "- `{}`", e.signature).unwrap();
        }
        writeln!(&mut out).unwrap();
    }

    Ok(out)
}

pub(crate) fn render_llms_txt(cli: &Command, stdlib_root: &Path) -> Result<String, String> {
    let mut out = String::new();
    writeln!(&mut out, "# NeuralScript (NSL)").unwrap();
    writeln!(
        &mut out,
        "\n> Statically typed tensor & systems language for AI models, effect/error safety, and compiled CUDA/CPU execution. Generated via `nsl doc llms`.\n"
    ).unwrap();

    writeln!(&mut out, "## Quick Commands\n").unwrap();
    let mut subcmds: Vec<&Command> = cli.get_subcommands().filter(|c| !c.is_hide_set()).collect();
    subcmds.sort_by(|a, b| a.get_name().cmp(b.get_name()));
    for sub in subcmds {
        let about = sub
            .get_about()
            .map(|s| s.to_string())
            .unwrap_or_default();
        writeln!(&mut out, "- `nsl {}`: {}", sub.get_name(), about).unwrap();
    }
    writeln!(&mut out).unwrap();

    writeln!(&mut out, "## Canonical Grammar Summary\n").unwrap();
    writeln!(&mut out, "- Tensors: `Tensor<[B, S, D], bf16>`, `Tensor<[B, S < 4096, D], bf16>`, `Tensor<[_, D], f32>`").unwrap();
    writeln!(&mut out, "- Model fields: `param w: Tensor<[D, D], bf16>`, `buffer cache: Tensor<[S, D], f32>`").unwrap();
    writeln!(&mut out, "- Signatures: `fn name(x: &Tensor<[B, D], bf16>) -> Tensor<[B, D], bf16> needs {{ Gpu }} fails {{ ShapeMismatch }}:`").unwrap();
    writeln!(&mut out, "- Capabilities: `Io`, `Fs`, `Random`, `Mutation`, `Gpu`, `Grad`, `Comm`; local handler `provide {{ ... }}:` (`fn main()` may omit `needs` for ambient host capabilities, or declare exact `needs {{ Io }}` with pure models like `RMSNorm`)").unwrap();
    writeln!(&mut out, "- Errors: `?`, `catch {{ Pat => val }}`, `??`, `fail Err(...)`").unwrap();
    writeln!(&mut out, "- Training: `train(model: m, optimizer: AdamW(lr: 3e-4, wd: 0.01), precision: bf16):` with optional `scheduler: warmup_cosine(...)` / `cosine_anneal(...)` / `constant_lr()` (omit for fixed LR), `step(batch): return loss`, `callbacks: on_step(step, loss):` (`step` is `int`, `loss` is `Tensor`, use `let loss_val = loss.item()` or `print(loss.item())`)").unwrap();
    writeln!(&mut out, "- Assertions: `assert(cond, \"msg\")`, `assert cond`, `assert cond, \"msg\"`, `assert_eq(a, b)`, `assert_close(a, b, tol)` (or `assert_close(a, b, rtol, atol)`)").unwrap();
    writeln!(&mut out, "- Data loading: `load_mmap(path, dtype_tag)` + `DataLoader(tokens, batch_size=..., seq_len=..., shuffle=false, drop_last=true)`").unwrap();
    writeln!(&mut out, "- AD scopes: `with grad:`, `with no_grad:`, `let (loss, dw) = grad(w):` (must end with a bare scalar loss expression, e.g. `sum(y)`, not `let loss = ...`)\n").unwrap();

    writeln!(&mut out, "## Builtins\n").unwrap();
    for b in nsl_semantic::builtins::builtin_docs() {
        writeln!(&mut out, "- `{}` [{}] — {}", b.signature, b.effects, b.summary).unwrap();
    }
    writeln!(&mut out).unwrap();

    writeln!(&mut out, "## Standard Library Index\n").unwrap();
    let mods = stdlib_reference::collect_modules(stdlib_root)?;
    for m in &mods {
        let names: Vec<String> = m
            .entries
            .iter()
            .map(|e| {
                e.signature
                    .trim_start_matches("fn ")
                    .trim_start_matches("model ")
                    .split('(')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_string()
            })
            .collect();
        writeln!(&mut out, "- `{}`: {}", m.path, names.join(", ")).unwrap();
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory as _;

    fn workspace_root() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("workspace root")
    }

    #[test]
    fn skill_md_agrees_with_nsl_doc_skill() {
        let root = workspace_root();
        let disk = std::fs::read_to_string(root.join("SKILL.md"))
            .expect("read checked-in SKILL.md")
            .replace("\r\n", "\n");
        let rendered = render_skill_md(&crate::args::Cli::command(), &root.join("stdlib"))
            .expect("render SKILL.md");
        assert_eq!(
            disk, rendered,
            "SKILL.md is out of date; run `cargo run -p nsl-cli -- doc skill > SKILL.md`"
        );
    }

    #[test]
    fn llms_txt_agrees_with_nsl_doc_llms() {
        let root = workspace_root();
        let disk = std::fs::read_to_string(root.join("llms.txt"))
            .expect("read checked-in llms.txt")
            .replace("\r\n", "\n");
        let rendered = render_llms_txt(&crate::args::Cli::command(), &root.join("stdlib"))
            .expect("render llms.txt");
        assert_eq!(
            disk, rendered,
            "llms.txt is out of date; run `cargo run -p nsl-cli -- doc llms > llms.txt`"
        );
    }
}

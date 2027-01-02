//! A decorated function can be imported.
//!
//! The loader exported, and code generation declared, only plain `fn`
//! statements, so an imported `@no_grad fn` had no type and no symbol: the
//! call was refused with "cannot call expression of type Unknown". That
//! included `nsl.inference.generate.generate`.

use std::path::PathBuf;
use std::process::Command;

use assert_cmd::prelude::*;

fn workspace_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

/// Run `main.nsl` beside the other `files`, and give its output.
fn run(files: &[(&str, &str)], args: &[&str]) -> String {
    let dir = tempfile::tempdir().unwrap();
    for (name, source) in files {
        std::fs::write(dir.path().join(name), source).unwrap();
    }
    let out = Command::cargo_bin("nsl")
        .unwrap()
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .current_dir(dir.path())
        .args(["run", "main.nsl"])
        .args(args)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "run failed:\n{stderr}");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

const LIB: &str = "\
@no_grad
fn tripled(x: Tensor) -> Tensor:
    return x * 3.0
";

/// `d/dw sum(tripled(w) * w)` is `tripled(w)`, not `2 * tripled(w)`: the
/// imported function keeps its `@no_grad`, under either way of building the
/// backward pass. It is reached by name and through a module alias.
#[test]
fn an_imported_no_grad_function_runs_and_stays_off_the_tape() {
    let main = "\
from lib import tripled
import lib as l
let w: Tensor = full([2], 2.0)
let (loss, g) = grad(w):
    sum(tripled(w) * w)
print(loss)
print(g)
let (loss2, g2) = grad(w):
    sum(l.tripled(w) * w)
print(loss2)
print(g2)
";
    let expected = "24.0\ntensor([6.0, 6.0])\n24.0\ntensor([6.0, 6.0])\n";
    for args in [&[][..], &["--source-ad"][..]] {
        assert_eq!(run(&[("lib.nsl", LIB), ("main.nsl", main)], args), expected, "{args:?}");
    }
}

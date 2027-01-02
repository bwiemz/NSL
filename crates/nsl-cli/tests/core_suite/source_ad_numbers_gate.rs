//! Numbers in a `--source-ad` training step: literals, shape reads and the
//! arguments of `full`, `arange`, `int` and `float`.
//!
//! Source AD lowers each value as a tensor handle, a float or an integer. A
//! number it took for a tensor was passed to the runtime as a handle (a
//! crash), and a tensor handle it took for a number became that number: the
//! handle's address. `full([4], 64.0)` then filled the tensor with an address,
//! so `examples/codeforge_nano.nsl` printed a different loss on every run of
//! the same program.
//!
//! Each case is built once per AD mode and its program run twice: the two runs
//! must print the same, and the source-AD losses must match the tape's.

use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Build `program` in `dir` and run it twice. Returns what it printed and the
/// compiler's own output.
fn build_and_run(dir: &Path, program: &Path, flags: &[&str]) -> (String, String) {
    let exe = dir.join(if flags.is_empty() { "tape" } else { "source" });
    let built = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("build")
        .args(flags)
        .arg(program)
        .arg("-o")
        .arg(&exe)
        .env("NSL_STDLIB_PATH", root().join("stdlib"))
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&built.stderr).into_owned();
    assert!(built.status.success(), "{} {flags:?} did not build:\n{log}", program.display());
    let run = || {
        let out = Command::new(&exe).output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{} {flags:?} failed:\n{stderr}", program.display());
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let (first, second) = (run(), run());
    assert_eq!(first, second, "{} {flags:?}: two runs of one program differ", program.display());
    (first, log)
}

fn numbers(out: &str) -> Vec<f64> {
    out.lines().filter_map(|l| l.trim().parse().ok()).collect()
}

/// Train `program` in both modes; source AD must engage and agree with the
/// tape to `tolerance`, relative, on every number printed.
fn agree(program: &Path, tolerance: f64) {
    let dir = tempfile::tempdir().unwrap();
    let (tape, _) = build_and_run(dir.path(), program, &[]);
    let (source, log) = build_and_run(dir.path(), program, &["--source-ad"]);
    assert!(
        log.contains("Using source-to-source AD") && !log.contains("falling back"),
        "{}: source AD did not engage:\n{log}",
        program.display()
    );
    let (tape, source) = (numbers(&tape), numbers(&source));
    assert!(!tape.is_empty() && tape.len() == source.len(), "{tape:?} vs {source:?}");
    for (t, s) in tape.iter().zip(&source) {
        assert!((t - s).abs() <= tolerance * t.abs().max(1.0), "{}: tape {tape:?}, source AD {source:?}", program.display());
    }
}

/// A model whose forward binds `s` (any statements may follow) and returns `ret`, trained
/// for two SGD steps; prints each loss and a weight.
fn step_with(s: &str, ret: &str) -> String {
    format!(
        "model M:
    w: Tensor = ones([4, 4])
    fn forward(self, x: Tensor) -> Tensor:
        let s = {s}
        return {ret}
let m = M()
let x = arange(1.0, 9.0).reshape([2, 4])
train(model = m, epochs = 2):
    optimizer: SGD(lr = 0.01)
    step(batch):
        let loss = mean(m.forward(x))
    callbacks:
        on_epoch(epoch, loss):
            print(loss)
print(m.w[0, 0])
"
    )
}

fn check(cases: &[(&str, &str)]) {
    let dir = tempfile::tempdir().unwrap();
    for (i, (s, ret)) in cases.iter().enumerate() {
        let program = dir.path().join(format!("case{i}.nsl"));
        std::fs::write(&program, step_with(s, ret)).unwrap();
        agree(&program, 1e-6);
    }
}

const TIMES_S: &str = "(x @ self.w) * s";

#[test]
fn constructors_get_their_numbers() {
    check(&[
        ("full([4], 64.0)", TIMES_S),
        ("full([4], -2.5)", TIMES_S),
        ("full([x.shape[1]], 2.0 * 3.0)", TIMES_S),
        ("full([4], sum(x).item())", TIMES_S),
        ("arange(0.0, 8.0, 2.0)", TIMES_S),
        ("arange(8.0, 0.0, -2.0)", TIMES_S),
        ("arange(0, 8, 2)", TIMES_S),
    ]);
}

#[test]
fn whole_numbers_are_numbers() {
    check(&[
        ("2", TIMES_S),
        ("2", "(x @ self.w) / s"),
        ("x.shape[1]", "(x @ self.w) / s"),
        ("x.shape[1] - 1", TIMES_S),
        ("x.ndim", TIMES_S),
        ("int(3.7)", TIMES_S),
        // `/` divides exactly, as it does outside source AD.
        ("6 / 4", TIMES_S),
    ]);
}

#[test]
fn a_branch_on_a_number_compiles() {
    check(&[
        ("2\n        if s > 1:\n            s = 3", TIMES_S),
        ("x.shape[1]\n        if s >= 4:\n            s = 1\n        else:\n            s = 2", TIMES_S),
        ("x.ndim\n        if s == 2:\n            s = 5", TIMES_S),
    ]);
}

/// The program the bug was found in: its first loss is computed before any
/// update, so it is the tape's; the rest are close to it.
#[test]
fn codeforge_nano_is_repeatable() {
    agree(&root().join("examples/codeforge_nano.nsl"), 1e-3);
}

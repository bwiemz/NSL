//! The elementwise math and softmax kernels print the same digits at any
//! thread count, forward and backward.
//!
//! The count is read once per process, so this is checked on whole programs.
//! A tensor prints every digit of its values, so equal output is equal bits.

use std::path::Path;
use std::process::Command;

use assert_cmd::prelude::*;

/// 400 x 1009 elements are enough for several threads, and 1009 is no
/// multiple of a vector's width.
const PROGRAM: &str = r#"from nsl.nn.losses import cross_entropy

# Around where 2, 3 and 4 threads divide the work, and the end.
fn show(y: Tensor):
    print(sum(y).item())
    print(y[99:101, 0:8])
    print(y[133:134, 330:345])
    print(y[199:201, 1001:1009])
    print(y[399:400, 1001:1009])

let p = arange(0.0, 403600.0).reshape([400, 1009]) * 0.0000517 - 10.0
let w = tanh(p * 3.0) + 0.25
let targets = arange(0.0, 400.0)

show(exp(p))
show(tanh(p))
show(sigmoid(p))
show(silu(p))
show(gelu(p))
show(exp(tanh(sigmoid(p))))
show(softmax(p, 1))
show(softmax(p, 0))
show(log_softmax(p, 1))
show(log_softmax(p, 0))

let (l1, g1) = grad(p):
    sum(silu(gelu(tanh(sigmoid(exp(p * 0.1))))) * w)
show(g1)
let (l2, g2) = grad(p):
    sum(softmax(p, 1) * w) + sum(log_softmax(p, 0) * w)
show(g2)
let (l3, g3) = grad(p):
    cross_entropy(p, targets)
print(l3.item())
show(g3)
"#;

fn stdout_with_threads(path: &Path, threads: &str) -> String {
    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    let out = Command::cargo_bin("nsl")
        .unwrap()
        .env("NSL_STDLIB_PATH", stdlib)
        .env("NSL_CPU_THREADS", threads)
        .current_dir(path.parent().unwrap())
        .arg("run")
        .arg(path)
        .args(["--target", "cpu"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "run with {threads} threads failed:\n{stderr}");
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn the_thread_count_changes_no_printed_digit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prog.nsl");
    std::fs::write(&path, PROGRAM).unwrap();
    let one = stdout_with_threads(&path, "1");
    // Thirteen `show`s of five prints each, and the last loss.
    assert_eq!(one.lines().count(), 66, "{one}");
    for threads in ["2", "3", "4", "7"] {
        let got = stdout_with_threads(&path, threads);
        for (i, (got, want)) in got.lines().zip(one.lines()).enumerate() {
            assert_eq!(got, want, "line {i} with {threads} threads");
        }
        assert_eq!(got, one, "with {threads} threads");
    }
}

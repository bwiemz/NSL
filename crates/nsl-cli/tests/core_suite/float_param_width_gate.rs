//! A `float` passed to an `f32` or `bf16` parameter.
//!
//! Such a parameter is a 32-bit float in the compiled program, and an argument
//! was only ever widened: the build failed in Cranelift's verifier with
//! `arg 0 has type f64, expected f32`.

use std::path::PathBuf;
use std::process::Command;

use assert_cmd::prelude::*;

fn workspace_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn a_float_argument_takes_the_width_of_the_parameter() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prog.nsl");
    std::fs::write(
        &path,
        r#"fn g(v: f32) -> float:
    return v

fn h(v: bf16) -> float:
    return v

model M:
    w: Tensor = ones([4])

    fn take(self, k: f32) -> float:
        return k

struct S:
    v: f32

print(g(1.5))
print(h(2.5))
print(g(ones([4]).sum().item()))
let f = g
print(f(0.1))
let m = M()
print(m.take(0.5))
print(S(3.25).v)
let double = |x: f32| x * 2.0
print(double(1.25))
print(1.5 |> g)
print(g(v=2.5))
"#,
    )
    .unwrap();
    let out = Command::cargo_bin("nsl")
        .unwrap()
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .current_dir(dir.path())
        .arg("run")
        .arg(&path)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "run failed:\n{stderr}");
    let printed: Vec<f64> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| line.trim().parse().ok())
        .collect();
    // 0.1 is rounded to the parameter's f32.
    let tenth = f64::from(0.1f32);
    assert_eq!(
        printed,
        vec![1.5, 2.5, 4.0, tenth, 0.5, 3.25, 2.5, 1.5, 2.5],
        "stderr:\n{stderr}"
    );
}

/// Now that such a function can be called, its parameter converts like any
/// other number: `float`, `int` and `bool` of a `bf16` or `fp16` value failed
/// the verifier too.
#[test]
fn a_narrow_float_parameter_converts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prog.nsl");
    std::fs::write(
        &path,
        r#"fn a(v: bf16):
    print(float(v))
    print(int(v))
    print(bool(v))

fn b(v: fp16):
    print(float(v))
    print(int(v))
    print(bool(v))

a(2.5)
b(0.0)
"#,
    )
    .unwrap();
    let out = Command::cargo_bin("nsl")
        .unwrap()
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .current_dir(dir.path())
        .arg("run")
        .arg(&path)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "run failed:\n{stderr}");
    let printed = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        printed.split_whitespace().collect::<Vec<_>>(),
        ["2.5", "2", "true", "0", "0", "false"],
        "stderr:\n{stderr}"
    );
}

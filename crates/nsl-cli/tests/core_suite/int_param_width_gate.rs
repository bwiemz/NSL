//! An `int` passed to an `int32` or `int16` parameter.
//!
//! The checker accepts it, as it does `let x: int32 = n`, but such a parameter
//! is narrower than `int` in the compiled program and the argument was passed
//! at its own width: the build failed in Cranelift's verifier with
//! `arg 0 has type i64, expected i32`, even for `f(3)`.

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

fn run(src: &str) -> String {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prog.nsl");
    std::fs::write(&path, src).unwrap();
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
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Every way to call something: by name, by pipe, through a function value or
/// a lambda, a method, a model instance, a constructor, `map` and `sorted`.
#[test]
fn an_int_argument_takes_the_width_of_the_parameter() {
    let printed = run(r#"fn f(v: int32) -> int:
    return v

fn sum3(a: int32, b: int16, c: int64) -> int:
    return a + b + c

model M:
    k: int = 1

    fn take(self, v: int32) -> int:
        return v + self.k

    fn forward(self, v: int32) -> int:
        return v * 2

model N(k: int32):
    j: int = k

struct S:
    v: int32

let n = 41
print(f(-3))
print(f(n))
print(sum3(-1, 300, n))
print(n |> f)
let g = f
print(g(n))
let double = |x: int32| x * 2
print(double(-21))
let m = M()
print(m.take(n))
print(m(n))
print(N(n).j)
print(S(n).v)
print(map(f, [1, -2]))
print(filter(|x: int32| x > 1, [1, 2, 3]))
print(sorted([1, 3, 2], key=|x: int32| -x))
"#);
    assert_eq!(
        printed.lines().collect::<Vec<_>>(),
        [
            "-3", "41", "340", "41", "41", "-42", "42", "82", "41", "41", "[1, -2]", "[2, 3]",
            "[3, 2, 1]"
        ]
    );
}

/// An argument out of the parameter's range wraps, as an assignment does.
#[test]
fn an_argument_converts_as_an_assignment_does() {
    let printed = run(r#"fn f(v: int32) -> int:
    return v

let big = 4294967297
let x: int32 = big
print(x)
print(f(big))
"#);
    assert_eq!(printed.lines().collect::<Vec<_>>(), ["1", "1"]);
}

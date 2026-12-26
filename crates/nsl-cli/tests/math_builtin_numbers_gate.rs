//! `neg`, `clamp`, `exp`, `log` and the rest are declared to take anything,
//! and code generation handed whatever was not a number to the tensor runtime.
//! `neg(2.0)` and `clamp(2.0, 0.0, 1.0)` failed the Cranelift verifier,
//! `neg(3)` and `log("a")` were read as tensor addresses at run time.

use std::process::{Command, Output};

fn nsl(src: &str, args: &[&str]) -> Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    let prog = dir.path().join("case.nsl");
    std::fs::write(&prog, src).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&prog)
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl")
}

fn stdout_of(src: &str, args: &[&str]) -> String {
    let out = nsl(src, args);
    assert!(out.status.success(), "{src}\n{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n")
}

#[test]
fn neg_and_clamp_of_numbers() {
    let src = "\
let n = 7
print(neg(2.5))
print(neg(3))
print(neg(n) + 1)
print(clamp(2.0, 0.0, 1.5))
print(clamp(-2, 0, 1))
print(clamp(n, 0.0, 2.5))
print(clamp(0.5, 0, 1))
print(clamp(3, 2, 1))
let half: float = clamp(n, 0, 3) * 0.5
print(half)
";
    assert_eq!(stdout_of(src, &["run"]), "-2.5\n-3\n-6\n1.5\n0\n2.5\n0.5\n1\n1.5\n");
}

#[test]
fn neg_of_a_number_inside_a_grad_block() {
    let src = "\
let s = 2.0
let w = ones([2])
let (loss, g) = grad(w):
    sum(w * neg(s) * clamp(s, 0.0, 3.0))
print(loss)
print(g)
";
    for args in [&["run"][..], &["run", "--source-ad"][..]] {
        assert_eq!(stdout_of(src, args), "-8.0\ntensor([-4.0, -4.0])\n", "{args:?}");
    }
}

#[test]
fn neg_and_clamp_of_tensors_are_unchanged() {
    let src = "\
let x = tensor([-1.0, 0.5, 2.0])
print(neg(x))
print(clamp(x, 0.0, 1.0))
";
    assert_eq!(stdout_of(src, &["run"]), "tensor([1.0, -0.5, -2.0])\ntensor([0.0, 0.5, 1.0])\n");
}

#[test]
fn a_math_builtin_refuses_what_is_neither_a_number_nor_a_tensor() {
    for (src, message) in [
        ("print(neg(true))\n", "`neg` takes a tensor or a number, not a bool"),
        ("print(neg(\"a\"))\n", "`neg` takes a tensor or a number, not a str"),
        ("print(log(\"a\"))\n", "`log` takes a tensor or a number, not a str"),
        ("print(exp([1.0]))\n", "`exp` takes a tensor or a number, not a list"),
        ("print(sqrt((1, 2)))\n", "`sqrt` takes a tensor or a number, not a"),
        ("print(abs(\"a\"))\n", "`abs` takes a tensor or a number, not a str"),
        ("print(clamp(\"a\", 0.0, 1.0))\n", "`clamp` takes a tensor or a number, not a str"),
        ("print(clamp(1.0, \"a\", 1.0))\n", "`clamp` takes a number, not a str"),
        ("print(clamp(ones([2]), \"a\", 1.0))\n", "`clamp` takes a number, not a str"),
        ("print(clamp(1.0, 0.0))\n", "clamp() takes exactly 3 arguments"),
        ("print(reduce_max(2.0))\n", "`reduce_max` takes a tensor, not a float"),
    ] {
        let out = nsl(src, &["check"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{src}\n{stderr}");
        assert!(stderr.contains(message), "{src}\nwanted {message:?} in:\n{stderr}");
    }
}

/// Arguments bind by position, so `max=` before `min=` swapped the bounds: on
/// numbers that printed a wrong value, on tensors the runtime panicked.
#[test]
fn clamp_refuses_bounds_named_out_of_order() {
    for src in [
        "print(clamp(2.0, max=1.0, min=0.0))\n",
        "print(clamp(tensor([2.0]), max=1.0, min=0.0))\n",
        "print(clamp(2.0, 0.0, min=1.0))\n",
    ] {
        let out = nsl(src, &["check"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{src}\n{stderr}");
        assert!(stderr.contains("clamp() takes its arguments in order"), "{src}\n{stderr}");
    }
    assert_eq!(stdout_of("print(clamp(x=2.0, min=0.0, max=0.5))\n", &["run"]), "0.5\n");
}

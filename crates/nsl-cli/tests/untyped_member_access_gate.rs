//! A property or field read from a parameter with no type annotation used to
//! be compiled as a dict lookup, which segfaulted `nsl run` with no message.
//! It is refused when compiled; where the compiler cannot tell, the program
//! stops and says so. A program killed by a signal is reported as such.

use std::process::{Command, Output};

fn run(source: &str) -> Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "main.nsl"])
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .current_dir(dir.path())
        .output()
        .expect("spawn nsl")
}

fn assert_refused(source: &str, message: &str) {
    let out = run(source);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{source}\n{stderr}");
    assert!(stderr.contains(message), "{source}\n{stderr}");
}

#[test]
fn reading_from_a_parameter_without_a_type_is_refused() {
    for member in ["shape", "T", "ndim", "data"] {
        let source = format!("fn f(x):\n    let r = x.{member}\n\nf(ones([2, 3]))\n");
        assert_refused(&source, &format!("cannot read `x.{member}`"));
    }
    assert_refused(
        "fn f(x, w):\n    print((x @ w.T).sum().item())\n\nf(ones([2, 3]), ones([2, 3]))\n",
        "cannot read `w.T`",
    );
    assert_refused("let g = |x| x.T\nprint(1)\n", "cannot read `x.T`");
    assert_refused(
        "struct S:\n    b: int\n\nfn f(s):\n    let t = s.b\n\nf(S(b=1))\n",
        "cannot read `s.b`",
    );
    assert_refused(
        "model M:\n    w: Tensor = ones([2])\n\nfn f(m):\n    let t = m.w\n\nf(M())\n",
        "cannot read `m.w`",
    );
}

#[test]
fn a_value_of_unknown_type_that_is_not_a_dict_stops_with_a_message() {
    let out = run("fn f(x):\n    let y = x\n    print(y.shape)\n\nf(ones([2]))\n");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(19), "{stderr}");
    assert!(stderr.contains("cannot read `shape` of this value: it is not a dict"), "{stderr}");
}

#[test]
fn annotated_parameters_and_dicts_read_by_name_still_work() {
    let out = run("\
model M:
    w: Tensor = ones([2])

    fn read(self, batch):
        let a = batch.a
        print(a.sum().item())
        let b = batch[\"a\"]
        print(b.sum().item())

fn f(x: Tensor) -> Tensor:
    return x.T

print(f(ones([2, 3])).shape)
M().read({\"a\": ones([3])})
");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "[3, 2]\n3\n3\n", "{stderr}");
}

#[test]
fn returning_a_value_without_a_return_type_is_refused() {
    let message = "returns a value but declares no return type";
    assert_refused("fn f(x):\n    return x\n\nf(ones([2]))\n", message);
    assert_refused("fn g():\n    print(1)\n\nfn f():\n    return g()\n\nf()\n", message);
}

#[cfg(unix)]
#[test]
fn a_program_killed_by_a_signal_is_reported() {
    let out = run("let d = {\"a\": 1}\nprint(d[\"b\"])\n");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(128 + 6), "{stderr}");
    assert!(stderr.contains("terminated by signal 6 (abort)"), "{stderr}");
}

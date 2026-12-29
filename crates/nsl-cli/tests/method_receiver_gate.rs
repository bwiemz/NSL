//! `x.name(..)` is a call of the model method `name` only when `x` is that
//! model. On a struct the member is a function value in a field, which may
//! keep what it is given, so its argument must not be released as the
//! method's would be.

use std::path::Path;
use std::process::{Command, Output};

fn stdlib() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib")
}

fn nsl(dir: &Path, source: &str, args: &[&str]) -> Output {
    let program = dir.join("program.nsl");
    std::fs::write(&program, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&program)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", stdlib())
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

#[test]
fn a_function_in_a_field_keeps_what_a_method_of_its_name_would_not() {
    let dir = tempfile::tempdir().unwrap();
    let source = r#"struct Cell:
    v: Tensor

struct H:
    step: (Tensor) -> Cell

model Other:
    w: Tensor = ones([2])
    fn step(self, x: Tensor) -> Tensor:
        return x * 2.0

fn go(h: H, p: Tensor) -> Cell:
    return h.step(p)

fn wrap(x: Tensor) -> Cell:
    return Cell(x)

fn churn() -> float:
    let t = 0.0
    for i in range(20):
        let a = ones([2]) * 36.0
        t = t + a.sum().item()
    return t

fn f() -> int:
    let h = H(wrap)
    let c = go(h, ones([2]))
    print(churn())
    print(c.v)
    return 0

let r = f()
"#;
    let out = nsl(dir.path(), source, &["run"]);
    assert!(
        out.status.success(),
        "{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim_end(),
        "1440\ntensor([1.0, 1.0])"
    );
}

/// The types of an imported model's body are not known, but `self` and its
/// sub-models are: the argument handed on to one is still released.
#[test]
#[cfg(target_os = "linux")]
fn a_sub_model_call_in_an_imported_model_still_releases_its_argument() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("lib.nsl"),
        r#"model Reader:
    k: float = 1.0
    fn total(self, x: Tensor) -> float:
        return x.sum().item()

model Top:
    r: Reader = Reader()
    fn run(self, x: Tensor) -> float:
        return self.r.total(x)
"#,
    )
    .unwrap();
    let source = r#"from lib import Top

fn go(t: Top) -> float:
    let acc = 0.0
    for i in range(300):
        acc = acc + t.run(ones([262144]))
    return acc

let t = Top()
print(go(t))
print("done")
"#;
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    // 300 tensors of 1 MB each would not fit.
    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 150000; exec ./prog")
        .current_dir(dir.path())
        .env("MALLOC_ARENA_MAX", "1")
        .env("NSL_CPU_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success() && out.stdout.ends_with(b"done\n"),
        "{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

/// An imported body is typed by its own module's check, so a call on a
/// parameter, a list field's element or a local is known there too.
#[test]
#[cfg(target_os = "linux")]
fn a_method_call_in_an_imported_body_still_releases_its_argument() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("lib.nsl"),
        r#"model Reader:
    k: float = 1.0
    fn total(self, x: Tensor) -> float:
        return x.sum().item()

model Top:
    r: Reader = Reader()
    rs: List<Reader> = [Reader()]
    fn indexed(self, x: Tensor) -> float:
        return self.rs[0].total(x)
    fn walked(self, x: Tensor) -> float:
        let t = 0.0
        for r in self.rs:
            t = t + r.total(x)
        return t
    fn local(self, x: Tensor) -> float:
        let r = self.r
        return r.total(x)

fn by_param(r: Reader, x: Tensor) -> float:
    return r.total(x)
"#,
    )
    .unwrap();
    let source = r#"from lib import Reader, Top, by_param

fn go(t: Top, r: Reader) -> float:
    let acc = 0.0
    for i in range(100):
        acc = acc + t.indexed(ones([262144]))
        acc = acc + t.walked(ones([262144]))
        acc = acc + t.local(ones([262144]))
        acc = acc + by_param(r, ones([262144]))
    return acc

let t = Top()
let r = Reader()
print(go(t, r))
print("done")
"#;
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    // Any one of the four calls keeping its 100 tensors of 1 MB would not fit.
    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 90000; exec ./prog")
        .current_dir(dir.path())
        .env("MALLOC_ARENA_MAX", "1")
        .env("NSL_CPU_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success() && out.stdout.ends_with(b"done\n"),
        "{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The same check says when the receiver of such a name is a struct.
#[test]
fn a_function_in_a_field_keeps_its_argument_in_an_imported_body_too() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("lib.nsl"),
        r#"struct Cell:
    v: Tensor

struct H:
    step: (Tensor) -> Cell

model Other:
    w: Tensor = ones([2])
    fn step(self, x: Tensor) -> Tensor:
        return x * 2.0

fn go(h: H, p: Tensor) -> Cell:
    return h.step(p)

fn wrap(x: Tensor) -> Cell:
    return Cell(x)
"#,
    )
    .unwrap();
    let source = r#"from lib import H, Cell, go, wrap

fn churn() -> float:
    let t = 0.0
    for i in range(20):
        let a = ones([2]) * 36.0
        t = t + a.sum().item()
    return t

fn f() -> int:
    let h = H(wrap)
    let c = go(h, ones([2]))
    print(churn())
    print(c.v)
    return 0

let r = f()
"#;
    let out = nsl(dir.path(), source, &["run"]);
    assert!(
        out.status.success(),
        "{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim_end(),
        "1440\ntensor([1.0, 1.0])"
    );
}

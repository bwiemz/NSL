//! Ownership of values whose type the checker does not know: what untyped
//! lambdas, untyped functions and untyped `if` expressions hand back, and
//! what an imported module reads out of a field.

use std::process::Command;

fn run_program(files: &[(&str, &str)], tag: &str) -> std::process::Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!("nsl_untyped_own_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    for (name, source) in files {
        std::fs::write(tmp.join(name), source).unwrap();
    }
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "--deterministic"])
        .arg(tmp.join(files[0].0))
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .env("MALLOC_PERTURB_", "165")
        .output()
        .expect("spawn nsl run");
    std::fs::remove_dir_all(&tmp).ok();
    out
}

/// The lines the program prints.
fn assert_prints(files: &[(&str, &str)], tag: &str, expected: &[&str]) {
    let out = run_program(files, tag);
    assert!(
        out.status.success(),
        "[{tag}] run failed ({:?}):\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines, expected, "[{tag}]");
}

/// Build `source` and run it with 150 MB of address space, which it only
/// meets when what it drops is freed. One thread and one allocator arena keep
/// the baseline far below that on any machine.
#[cfg(target_os = "linux")]
fn runs_in_150_mb(source: &str, tag: &str) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    let built = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "main.nsl", "-o", "prog"])
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl build");
    assert!(built.status.success(), "[{tag}]:\n{}", String::from_utf8_lossy(&built.stderr));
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
        "[{tag}] {:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn assert_main_prints(source: &str, tag: &str, expected: &[&str]) {
    assert_prints(&[("main.nsl", source)], tag, expected);
}

/// The guarded release of a local of unknown type used to read memory at
/// whatever integer the local held.
#[cfg(unix)]
#[test]
fn a_large_integer_of_unknown_type_is_not_read_as_a_tensor() {
    let source = r#"
fn show() -> int:
    let g = |v| v
    let l = [100000000, "x"]
    let z = g(l[0])
    print(z)
    let d = {"a": 200000000, "b": "x"}
    let w = d["a"]
    print(w)
    for i in range(3):
        let each = d["a"]
        print(each)
    return 0

show()
"#;
    assert_main_prints(
        source,
        "integer",
        &["100000000", "200000000", "200000000", "200000000", "200000000"],
    );
}

/// An `if` of unknown type with a borrowed arm and a new one used to release
/// whichever it yielded.
#[test]
fn an_untyped_if_releases_nothing_it_borrows() {
    let source = r#"
model M:
    w: Tensor = zeros([4])

fn show(a, b, c: bool):
    let z = str(a if c else b * 1.0)

fn bind(a, b, c: bool):
    let z = a if c else b * 1.0
    let again = (a if c else b * 1.0)

fn both(a, b, c: bool):
    let z = a if c else b

fn reassign(a, b, c: bool):
    let z = b * 1.0
    z = a if c else b * 1.0

fn put(m: M, a, b, c: bool):
    m.w = a if c else b * 1.0

let x = full([4], 5.0) * 1.0
let y = full([4], 6.0) * 1.0
show(x, y, true)
show(x, y, false)
let junk = full([4], 9.0)
print(x)
bind(x, y, true)
bind(x, y, false)
let junk2 = full([4], 9.0)
print(x)
both(x, y, true)
both(x, y, false)
let junk3 = full([4], 9.0)
print(x)
print(y)
reassign(x, y, true)
reassign(x, y, false)
let junk4 = full([4], 9.0)
print(x)

let m = M()
put(m, x, y, true)
x = full([4], 7.0) * 1.0
let junk5 = full([4], 9.0)
print(m.w)
print(x)
put(m, x, y, false)
print(m.w)
"#;
    assert_main_prints(
        source,
        "if_expr",
        &[
            "tensor([5.0, 5.0, 5.0, 5.0])",
            "tensor([5.0, 5.0, 5.0, 5.0])",
            "tensor([5.0, 5.0, 5.0, 5.0])",
            "tensor([6.0, 6.0, 6.0, 6.0])",
            "tensor([5.0, 5.0, 5.0, 5.0])",
            "tensor([5.0, 5.0, 5.0, 5.0])",
            "tensor([7.0, 7.0, 7.0, 7.0])",
            "tensor([6.0, 6.0, 6.0, 6.0])",
        ],
    );
}

/// Under `-> Tensor` the caller releases what it gets. A function handing back
/// what it was only lent used to hand over nobody's reference.
#[test]
fn a_tensor_return_holds_what_the_function_only_borrowed() {
    let source = r#"
fn lend(a, b, c: bool) -> Tensor:
    return a if c else b

fn named(a, b, c: bool) -> Tensor:
    let r = a if c else b
    return r

fn element(a) -> Tensor:
    let l = [a, 1]
    return l[0]

fn renamed(a) -> Tensor:
    let l = [a, 1]
    let first = l[0]
    let again = first
    return again

fn rebound(a, b, c: bool) -> Tensor:
    let l = [a, b]
    let r = l[0]
    if c:
        r = l[1] * 1.0
    return r

fn looped(a) -> Tensor:
    let l = [a, 1]
    for each in l:
        return each
    return a

fn mixed(a, c: bool) -> Tensor:
    return a if c else a * 2.0

fn outer(x: Tensor, y: Tensor):
    for i in range(3):
        let t = lend(x, y, true)
        let u = named(x, y, false)
        let v = element(x)
        let w = renamed(x)
        let r = rebound(x, y, false)
        let l = looped(y)
        let m = mixed(x, true)
        let n = mixed(x, false)
        print(sum(n).item())

let x = full([4], 5.0) * 1.0
let y = full([4], 6.0) * 1.0
outer(x, y)
let junk = full([4], 9.0)
let junk2 = full([4], 9.0)
print(x)
print(y)
"#;
    assert_main_prints(
        source,
        "returns",
        &[
            "40",
            "40",
            "40",
            "tensor([5.0, 5.0, 5.0, 5.0])",
            "tensor([6.0, 6.0, 6.0, 6.0])",
        ],
    );
}

/// What such a function makes itself is handed over, not held twice: 1 MB a
/// call, 200 calls of each, so any one kept would pass the limit.
#[cfg(target_os = "linux")]
#[test]
fn what_an_untyped_function_makes_is_not_kept() {
    runs_in_150_mb(
        r#"
fn doubled(v) -> Tensor:
    let r = v * 2.0
    return r

fn rebound(v) -> Tensor:
    v = v * 2.0
    return v

fn either(v, c: bool) -> Tensor:
    return v if c else v * 1.0

fn run():
    let x = ones([262144])
    for i in range(200):
        let a = doubled(x)
        let b = rebound(x)
        let c = either(x, false)
        let d = either(x, true)

run()
print("done")
"#,
        "made",
    );
}

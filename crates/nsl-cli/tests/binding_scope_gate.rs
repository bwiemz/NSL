//! What a name means after it was bound in parentheses, by a `match` arm, by a
//! comprehension or by a loop. Each program here used to read a freed tensor,
//! lose the value of an outer variable or fail to compile.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the values are freed.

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
        // Freed memory is overwritten, so a stale read does not pass by luck.
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

/// The lines a program prints, which must end by exiting normally.
fn lines_of(source: &str) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &["run"]);
    assert!(out.status.success(), "{:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap().lines().map(String::from).collect()
}

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
fn runs_in_150_mb(source: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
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

const FOURS: &str = "tensor([1.0, 1.0, 1.0, 1.0])";
const TWOS: &str = "tensor([2.0, 2.0, 2.0, 2.0])";

/// `let q = (p)` took the parameter, the field or the list element for its own
/// and freed it on return.
#[test]
fn a_parenthesised_read_borrows_as_the_plain_one_does() {
    let out = lines_of(
        r#"model M:
    w: Tensor = ones([4])

fn through_param(p: Tensor) -> float:
    let q = (p)
    return sum(q).item()

fn through_field(m: M) -> float:
    let r = ((m).w)
    return sum(r).item()

fn through_element(l: List<Tensor>) -> float:
    let r = (l[0])
    return sum(r).item()

fn assigned(p) -> int:
    let q = ones([4])
    q = (p)
    print(q)
    return 0

let a = ones([4])
let m = M()
let l = [ones([4]) * 2.0]
for i in range(2):
    print(through_param(a))
    print(through_field(m))
    print(through_element(l))
assigned(a)
print(a)
print(m.w)
print(l[0])
"#,
    );
    assert_eq!(out, ["4", "4", "8", "4", "4", "8", FOURS, FOURS, FOURS, TWOS]);
}

/// The assignment forms took a reference and released it before the change, and
/// still do: 4 MB tensors over 200 calls of each.
#[test]
#[cfg(target_os = "linux")]
fn a_parenthesised_assignment_still_releases_its_reference() {
    runs_in_150_mb(
        r#"fn from_param(p: Tensor) -> float:
    let q = ones([1000000])
    q = (p)
    return sum(q).item()

fn from_element(l: List<Tensor>) -> float:
    let q = ones([1000000])
    q = (l[0])
    return sum(q).item()

let t = 0.0
for i in range(200):
    let a = ones([1000000])
    t += from_param(a)
    t += from_element([a])
print("done")
"#,
    );
}

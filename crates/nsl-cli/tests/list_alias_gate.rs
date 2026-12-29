//! `b = a` of a list of plain values gives `b` a share of the list, so that
//! `a` still frees what it built: the list goes when the last name holding it
//! lets go. Before, neither name ever freed it.
//!
//! Freeing a list another name holds is the worse failure, so most of this
//! file changes, rebinds and returns each of the two names and then reads the
//! other. It allocates other lists before reading and runs with
//! `MALLOC_PERTURB_`, under which freed memory is overwritten at once.
//!
//! The memory test runs a built program under an address-space limit that it
//! can only meet when the lists are freed.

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

/// Allocates and drops lists, so that a freed list is handed out again before
/// one that should still be alive is read.
const CHURN: &str = r##"fn churn() -> int:
    let n = 0
    for i in range(50):
        let a = [i, i, i, i]
        let b = [i, i]
        n += a[0] - a[1] + b[0] - b[1] + 1
    return n

"##;

/// Run `body` after `churn` and compare what it prints.
#[track_caller]
fn prints_after_churn(body: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let source = format!("{CHURN}{body}");
    let out = nsl(dir.path(), &source, &["run"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{:?}\n{stdout}\n{}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(stdout.trim_end(), expected.trim_end(), "program:\n{source}");
}

#[test]
fn each_name_keeps_the_list_it_holds() {
    // carried across iterations, also into itself, then changed through both
    prints_after_churn(
        r##"fn f() -> int:
    let prev = [0]
    for i in range(20):
        let cur = [i, i + 1]
        prev = cur
        prev = prev
    print(churn())
    print(prev)
    let ys = [1, 2]
    let zs = ys
    zs.append(3)
    ys.append(4)
    ys = [9]
    print(churn())
    print(zs)
    zs = [8]
    print(churn())
    print(ys)
    print(zs)
    return 0

f()
"##,
        r##"50
[19, 20]
50
[1, 2, 3, 4]
50
[9]
[8]"##,
    );
    // of a parameter, of another alias, and returned by either name
    prints_after_churn(
        r##"fn of_param(p: List<int>) -> int:
    let q = p
    let r = q
    q = [5]
    r = [6]
    return len(p) + q[0] + r[0]

fn second(n: int) -> List<int>:
    let a = [n, n]
    let b = a
    return b

fn first(n: int) -> List<int>:
    let a = [n, n + 1]
    let b = a
    return a

fn f() -> int:
    let xs = [4, 4, 4]
    for i in range(3):
        print(of_param(xs))
    let x = second(1)
    let y = first(2)
    let z = x
    x = [0]
    print(churn())
    print(xs)
    print(x)
    print(y)
    print(z)
    return 0

f()
"##,
        r##"14
14
14
50
[4, 4, 4]
[0]
[2, 3]
[1, 1]"##,
    );
}

#[test]
fn a_list_something_else_keeps_is_left_alone() {
    // a struct, a list of lists and a lambda hold it; a `for` walks it
    prints_after_churn(
        r##"struct Box:
    items: List<int>

fn f() -> int:
    let a = [1, 2, 3]
    let b = a
    let boxed = Box(a)
    let c = [7]
    let d = c
    let other = Box(d)
    let e = [2]
    let g = e
    let rows: List<List<int>> = []
    rows.append(g)
    for i in range(3):
        a = [i]
        c = [i, i, i]
        e = [i, i]
    print(churn())
    print(boxed.items)
    print(other.items)
    print(rows)
    print(b)
    let h = [3, 4]
    let k = h
    let get = |i: int| h[i]
    let m = k
    k = [0]
    h = [1]
    print(churn())
    print(get(0))
    print(m)
    return 0

fn walked() -> int:
    let a = [1, 2, 3]
    let b = a
    let total = 0
    for x in b:
        a = [x]
        total += x
    for x in a:
        b = [x]
        total += x
    let c = [4, 5]
    for x in c:
        let d = c
        total += d[0] + x
    print(churn())
    print(a)
    print(b)
    print(c)
    return total

f()
print(walked())
"##,
        r##"50
[1, 2, 3]
[7]
[[2]]
[1, 2, 3]
50
3
[3, 4]
50
[3]
[3]
[4, 5]
26"##,
    );
    // a list of strings, and names at the top level
    prints_after_churn(
        r##"let words = ["a" + str(1), "b" + str(2)]
let same = words
let last = words
for i in range(3):
    words = ["c" + str(i)]
    last = words
let top = [1, 2]
let also = top
for i in range(2):
    top = [i]
    let inner = also
    print(inner)
print(churn())
print(same)
print(last)
print(top)
print(also)
"##,
        r##"[1, 2]
[1, 2]
50
["a1", "b2"]
["c2"]
[1]
[1, 2]"##,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn a_shared_list_is_freed_with_its_last_name() {
    // Kept until exit the lists of these loops would hold several hundred MB.
    let source = r##"let total = 0
let prev = [0]
for i in range(1000000):
    let cur = [i, i, i, i, i, i, i, i, i, i]
    total += cur[0] - prev[0]
    let seen = cur
    total += seen[1] - cur[1]
    prev = cur
print(total)
print("done")
"##;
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

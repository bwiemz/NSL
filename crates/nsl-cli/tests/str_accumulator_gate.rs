//! A string built up in a loop, `s += x`, frees each string it replaces, and a
//! function that returns one frees what it built along the way. Each used to
//! stay allocated until the program exited.
//!
//! Freeing one too early is the worse failure, so most of this file is programs
//! that keep the string some other way and then add to it. They allocate other
//! strings before reading it back and run with `MALLOC_PERTURB_`, under which
//! freed memory is overwritten at once.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the strings are freed.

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

/// Allocates and drops strings, so that freed memory is handed out again
/// before a value that should still be alive is read.
const CHURN: &str = r##"fn churn() -> int:
    let n = 0
    for i in range(50):
        let a = "zz" + str(i)
        let b = "yyyyyyyy" + str(i)
        n += len(a) + len(b)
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

/// Build `source` and run it with 150 MB of address space.
#[cfg(target_os = "linux")]
#[track_caller]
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

#[test]
fn a_string_kept_elsewhere_survives_adding_to_it() {
    // alias, f-string and str() hand the same string back
    prints_after_churn(
        r##"fn f() -> int:
    let s = "a" + str(1)
    let t = s
    s += "x"
    let u = f"{s}"
    let v = str(s)
    s += "y"
    print(churn())
    print(t)
    print(u)
    print(v)
    print(s)
    return 0

f()
"##,
        r##"680
a1
a1x
a1x
a1xy"##,
    );
    // a list, a dict key, a closure
    prints_after_churn(
        r##"fn f() -> int:
    let xs: List<str> = []
    let s = "c" + str(1)
    xs.append(s)
    s += "x"
    let d: Dict<str, int> = {}
    let k = "k" + str(1)
    d[k] = 1
    k += "z"
    let t = "d" + str(1)
    let g = |n: int| print(t)
    t += "x"
    print(churn())
    print(xs)
    print(s)
    print(d)
    print(k)
    g(1)
    return 0

f()
"##,
        r##"680
["c1"]
c1x
{"k1": 1}
k1z
d1"##,
    );
    // a parameter is the caller's
    prints_after_churn(
        r##"fn f(p: str) -> int:
    p += "!"
    print(churn())
    print(p)
    return 0

let s = "p" + str(1)
f(s)
print(s)
"##,
        r##"680
p1!
p1"##,
    );
    // itself, a loop over itself, a literal start with no iterations
    prints_after_churn(
        r##"fn f() -> int:
    let s = "ab"
    for i in range(3):
        s += s
    s += str(s)
    s += f"{s}|"
    let w = "xy"
    w += "z"
    for ch in w:
        w += ch
    let t = "lit"
    for i in range(0):
        t += "x"
    print(churn())
    print(len(s))
    print(s[0:5])
    print(w)
    print(t)
    return 0

f()
"##,
        r##"680
65
ababa
xyzxyz
lit"##,
    );
    // branches, match and while, at the top level too
    prints_after_churn(
        r##"let s = str(7)
if len(s) > 0:
    s += "yes"
match len(s):
    case 4:
        s += "m4"
    case _:
        s += "m?"
while len(s) < 12:
    s += "."
    if len(s) == 9:
        continue
    if len(s) == 11:
        break
print(churn())
print(s)
"##,
        r##"680
7yesm4....."##,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn each_replaced_string_is_freed() {
    // Kept until exit these would hold 800 MB.
    runs_in_150_mb(
        r##"fn f() -> int:
    let s = ""
    for i in range(40000):
        s += "x"
    return len(s)

print(f())
let t = ""
let n = "7"
for i in range(20000):
    t += n
print(len(t))
print("done")
"##,
    );
}

//! A list a loop makes for itself is freed when the loop ends, or when a
//! `return` leaves it: the characters of a string, the keys of a dict, and a
//! literal, comprehension, slice or builtin's result that the loop walks.
//! Each used to stay allocated until the program exited.
//!
//! Freeing a list somebody else holds is the worse failure, so most of this
//! file is programs that keep what a loop walked, or read it from a function
//! with the name of a builtin. They allocate other values before reading it
//! back and run with `MALLOC_PERTURB_`, under which freed memory is
//! overwritten at once.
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

/// Allocates and drops strings and lists, so that freed memory is handed out
/// again before a value that should still be alive is read.
const CHURN: &str = r##"fn churn() -> int:
    let n = 0
    for i in range(50):
        let a = "zz" + str(i)
        let b = [i, i, i, i]
        let c = "yyyyyyyy" + str(i)
        n += len(a) + len(c) + b[0] - b[1]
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
fn a_program_function_named_like_a_builtin_keeps_its_list() {
    // a module function that hands its argument back
    prints_after_churn(
        r##"fn sorted(x: List<int>) -> List<int>:
    return x

fn f() -> int:
    let keep = [3, 1, 2]
    for i in range(2):
        for e in sorted(keep):
            print(e)
    print(sum(sorted(keep)))
    print([v for v in sorted(keep)])
    print(churn())
    print(keep)
    return 0

f()
"##,
        r##"3
1
2
3
1
2
6
[3, 1, 2]
680
[3, 1, 2]"##,
    );
    // a local lambda, a nested function and a parameter
    prints_after_churn(
        r##"fn f(zip: (List<int>) -> List<int>) -> int:
    let keep = [7, 8]
    let sorted = |x: List<int>| x
    fn reversed(x: List<int>) -> List<int>:
        return x
    for i in range(2):
        for e in sorted(keep):
            print(e)
        print(sum(reversed(keep)))
        for e in zip(keep):
            print(e)
    print(churn())
    print(keep)
    return 0

f(|x: List<int>| x)
"##,
        r##"7
8
15
7
8
7
8
15
7
8
680
[7, 8]"##,
    );
}

#[test]
fn what_a_loop_walked_stays_readable() {
    // keys and characters kept after their loop
    prints_after_churn(
        r##"fn keys(kept: List<str>) -> str:
    let d = {"alpha_key": 1, "beta_key": 2}
    for k in d:
        kept.append(k)
    let last = ""
    for k in {"gamma": 1, "delta": 2}:
        last = k
    return last

fn f() -> int:
    let kept: List<str> = []
    let last = keys(kept)
    let s = "he" + str(11)
    let chars: List<str> = []
    let end = ""
    for ch in s:
        chars.append(ch)
        end = ch
    let caps = [c for c in s]
    print(churn())
    print(kept)
    print(last)
    print(s)
    print(chars)
    print(end)
    print(caps)
    return 0

f()
"##,
        r##"680
["alpha_key", "beta_key"]
delta
he11
["h", "e", "1", "1"]
1
["h", "e", "1", "1"]"##,
    );
    // return, break and continue out of loops inside loops
    prints_after_churn(
        r##"fn leaves(n: int) -> str:
    let word = "abc" + str(n)
    for ch in word:
        for k in {"x": 1, "y": 2}:
            for e in [ch + k, "z" + str(n)]:
                if e == "cx":
                    return e
                if e == "by":
                    break
                if e == "ax":
                    continue
    return word

fn first_over(xs: List<int>, lim: int) -> int:
    for v in xs[1:]:
        if v > lim:
            return v
    for v in reversed(xs):
        if v > lim:
            return v + 100
    for (a, b) in zip(xs, xs):
        if a > lim:
            return b + 200
    for v in [q * 2 for q in xs]:
        if v > lim:
            return v + 400
    for v in map(|q| q * 3, xs):
        if v > lim:
            return v + 600
    return 0

let a = leaves(1)
let b = leaves(2)
print(churn())
print(a)
print(b)
print(first_over([1, 2, 3], 2))
print(first_over([3, 2, 1], 2))
print(first_over([1, 2, 3], 5))
print(first_over([1, 2, 3], 8))
"##,
        r##"680
cx
cx
3
103
406
609"##,
    );
    // reductions, and lists a name still holds
    prints_after_churn(
        r##"fn f() -> int:
    let xs = [5, 3, 9]
    let ws = ["b" + str(1), "a" + str(2), "c" + str(3)]
    let lo = min([w + "!" for w in ws])
    let hi = max(ws[0:2])
    let total = sum(sorted(xs)) + sum([x * x for x in xs]) + sum(xs[1:])
    let kept = sorted(xs)
    for v in kept:
        total += v
    for v in xs:
        total += v
    let t = ones([2]) * 3.0
    for row in [t, t * 2.0]:
        total += int(row.sum().item())
    print(churn())
    print(lo)
    print(hi)
    print(total)
    print(kept)
    print(xs)
    print(ws)
    print(t)
    return 0

f()
"##,
        r##"680
a2!
b1
196
[3, 5, 9]
[5, 3, 9]
["b1", "a2", "c3"]
tensor([3.0, 3.0])"##,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn lists_made_for_a_loop_are_freed() {
    // Kept until exit the lists of these loops would hold several hundred MB.
    let source = r##"fn first(d: Dict<str, int>) -> int:
    for k in d:
        for v in [1, 2]:
            return v
    return 0

let d = {"abc": 1, "d": 2}
let xs = [1, 2, 3]
let empty = ""
let total = 0
for i in range(300000):
    for ch in empty:
        total += 1
    for k in d:
        total += 1
    for v in [1, 2]:
        total += v
    for v in [x for x in xs[1:]]:
        total += v
    for v in reversed(xs):
        total += v
    total += sum(sorted(xs)) + max(map(|x| x, xs))
    total += first(d)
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

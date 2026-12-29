//! A `let` in a loop body is not scoped at run time: the next time round, a
//! loop over that name walks what the body bound last. Binding the name again
//! inside the loop must not free that, so such a name frees nothing. A name
//! bound again only after the loops over it still frees what it binds.
//!
//! Each program allocates other lists and strings before reading, and runs
//! with `MALLOC_PERTURB_`, under which freed memory is overwritten at once.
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

/// Allocates and drops lists and strings, so that freed memory is handed out
/// again before what should still be alive is read.
const CHURN: &str = r##"fn churn() -> int:
    let n = 0
    for i in range(300):
        let a = [i, i, i, i]
        let b = [i, i]
        let s = "q" + str(i % 10)
        n += a[0] - a[1] + b[0] - b[1] + len(s) - 1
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
    // The churn's own lines say nothing.
    let lines: Vec<&str> = stdout.lines().filter(|line| *line != "300").collect();
    assert_eq!(lines.join("\n"), expected, "program:\n{source}");
}

#[test]
fn a_returned_list_bound_again_inside_its_loop_is_not_freed_mid_walk() {
    prints_after_churn(
        r##"fn f() -> List<int>:
    let xs = [1, 2, 3]
    for step in range(3):
        for x in xs:
            let xs = [step, step, step]
            print(churn())
            print(x)
    return xs

print(f())
"##,
        "1\n2\n3\n0\n0\n0\n1\n1\n1\n[2, 2, 2]",
    );
}

#[test]
fn a_shared_list_bound_again_inside_its_loop_is_not_freed_mid_walk() {
    // by the name that was shared
    prints_after_churn(
        r##"fn f() -> int:
    let xs = [1, 2, 3]
    let keep = xs
    for step in range(3):
        for x in xs:
            let xs = [step, step, step]
            print(churn())
            print(x)
    print(keep)
    return 0

f()
"##,
        "1\n2\n3\n0\n0\n0\n1\n1\n1\n[1, 2, 3]",
    );
    // by the name that took the share
    prints_after_churn(
        r##"fn f() -> int:
    let xs = [1, 2, 3]
    let keep = xs
    for step in range(3):
        for x in keep:
            let keep = [step + 7]
            print(churn())
            print(x)
    print(keep)
    print(xs)
    return 0

f()
"##,
        "1\n2\n3\n7\n8\n[9]\n[1, 2, 3]",
    );
}

#[test]
fn a_binding_deeper_in_the_loop_counts_too() {
    // under an `if` and a `while`, in another loop, in a `match` arm
    prints_after_churn(
        r##"fn f() -> int:
    let xs = [1, 2, 3]
    for step in range(3):
        for x in xs:
            if x >= 0:
                let k = 0
                while k < 2:
                    let xs = [step, k, step]
                    k += 1
            print(churn())
            print(x)
    print(xs)
    return 0

f()
"##,
        "1\n2\n3\n0\n1\n0\n1\n1\n1\n[2, 1, 2]",
    );
    prints_after_churn(
        r##"fn f() -> List<str>:
    let xs = ["a" + "b"]
    for step in range(3):
        for x in xs:
            for y in [1, 2]:
                match y:
                    case 1:
                        let xs = ["c" + str(step)]
                    case _:
                        let xs = ["d" + str(step), "e"]
                print(churn())
            print(x)
    return xs

print(f())
"##,
        "ab\nd0\ne\nd1\ne\n[\"d2\", \"e\"]",
    );
    // a string, walked by character
    prints_after_churn(
        r##"fn f() -> str:
    let s = "ab" + "c"
    for step in range(3):
        for c in s:
            let s = "x" + str(step)
            print(churn())
            print(c)
    return s

print(f())
"##,
        "a\nb\nc\nx\n0\nx\n1\nx2",
    );
}

/// A name walked and then bound again, both inside an outer loop, still frees
/// each list it binds: no `let` of it runs during a walk.
#[test]
#[cfg(target_os = "linux")]
fn a_name_bound_again_after_its_loop_still_frees() {
    let dir = tempfile::tempdir().unwrap();
    let source = r##"fn go() -> int:
    let n = 0
    for i in range(300):
        let xs = [j for j in range(65536)]
        for x in xs:
            n += x % 2
        let xs = [j for j in range(65536)]
        for x in xs:
            n += x % 2
    return n

print(go())
print("done")
"##;
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    // 600 lists of 512 KB each would not fit.
    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 200000; exec ./prog")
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

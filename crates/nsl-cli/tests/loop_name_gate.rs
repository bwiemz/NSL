//! A `for` or `while let` may reuse the name of a number or a flag. The name
//! stays one variable to everything around the loop.

use std::path::Path;
use std::process::Command;

/// Each case is a program and what it prints.
#[track_caller]
fn prints(cases: &[(&str, &str)]) {
    for &(source, expected) in cases {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("program.nsl"), source).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
            .args(["run", "program.nsl"])
            .current_dir(dir.path())
            .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{:?}\n{stdout}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let lines: Vec<&str> = stdout.lines().collect();
        assert_eq!(lines.join(" "), expected, "program:\n{source}");
    }
}

#[test]
fn a_loop_that_does_not_run_leaves_its_name_as_it_was() {
    prints(&[
        (
            r#"fn f(k: int) -> int:
    let c = 5
    if k > 0:
        for c in range(3):
            print(c)
    print(c)
    return 0

f(0)
"#,
            "5",
        ),
        (
            r#"fn f(k: int) -> int:
    let c = 5
    if k > 0:
        for c in [13]:
            print(c)
    else:
        print(1)
    print(c)
    return 0

f(0)
"#,
            "1 5",
        ),
        (
            r#"fn f(k: int) -> int:
    let c = 5
    match k:
        case 1:
            for c in [13]:
                print(c)
        case _:
            print(1)
    print(c)
    return 0

f(0)
"#,
            "1 5",
        ),
        (
            r#"fn f(k: int) -> int:
    let c = 5
    while k > 0:
        for c in [13]:
            print(c)
        k = k - 1
    print(c)
    return 0

f(0)
"#,
            "5",
        ),
        (
            r#"fn f(k: int) -> int:
    let c = 5
    if k > 0:
        for (c, d) in [(1, 2)]:
            print(c + d)
    print(c)
    return 0

f(0)
"#,
            "5",
        ),
        (
            r#"fn f(k: int) -> int:
    let c = 5
    for i in range(3):
        if k == 0:
            break
        for c in [13]:
            print(c)
    print(c)
    return 0

f(0)
"#,
            "5",
        ),
        (
            r#"let c = 5
if 0 > 1:
    for c in [13]:
        print(c)
print(c)
"#,
            "5",
        ),
        (
            r#"fn f(n: int, k: int) -> int:
    if k > 0:
        for n in range(3):
            pass
    print(n)
    return 0
f(9, 0)
f(9, 1)
"#,
            "9 2",
        ),
        (
            r#"fn g(i: int) -> int:
    return i - 1

fn f(k: int) -> int:
    let c = 5
    if k > 0:
        let i = 3
        while let c = g(i):
            print(c)
            i = c
    print(c)
    return 0
f(0)
f(1)
"#,
            "5 2 1 1",
        ),
    ]);
}

#[test]
fn the_next_turn_of_an_enclosing_loop_reads_what_the_inner_loop_bound() {
    prints(&[
        (
            r#"fn f() -> int:
    let c = 5
    for i in range(3):
        print(c)
        for c in [13 + i]:
            pass
    print(c)
    return 0

f()
"#,
            "5 13 14 15",
        ),
        (
            r#"fn f() -> int:
    let c = 5
    let s = 0
    while s < 3:
        print(c)
        for c in range(s, s + 1):
            s += 1
    print(c)
    return 0

f()
"#,
            "5 0 1 2",
        ),
        (
            r#"fn f() -> int:
    let c = 5
    for i in range(2):
        print(c)
        for c in [7, 8]:
            for c in range(20, 22):
                if c > 20:
                    break
            print(c)
            c = c + 100
            continue
        print(c)
    return 0
f()
"#,
            "5 21 21 121 121 21 21 121",
        ),
        (
            r#"let c = 5
let flag = true
for i in range(2):
    print(c)
    print(flag)
    for c in [i]:
        pass
    for flag in [false]:
        pass
print(c)
"#,
            "5 true 0 false 1",
        ),
    ]);
}

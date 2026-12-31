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

/// The name belongs to a loop, and a loop inside it uses it again.
#[test]
fn a_loop_keeps_the_name_of_the_loop_around_it() {
    prints(&[
        (
            r#"for c in range(2):
    for c in range(0):
        pass
    print(c)
"#,
            "0 1",
        ),
        (
            r#"fn f(k: int) -> int:
    for (e, v) in enumerate([4, 7, 9]):
        if k > 0:
            for e in [100]:
                pass
        print(e)
    let e = 10
    return e

print(f(0))
"#,
            "0 1 2 10",
        ),
        (
            r#"fn f() -> int:
    let c = 5
    for a in [5, 5]:
        print(c)
        for q in range(0):
            for a in [1]:
                pass
        for c in [a]:
            pass
    return 0

print(f())
"#,
            "5 5 0",
        ),
    ]);
}

/// A variable the loop may not write to: a train step's batch, or one that
/// holds a handle, whatever the last type recorded for the name.
#[test]
fn a_loop_writes_only_a_variable_declared_for_a_number() {
    let train = r#"model M:
    w: Tensor = ones([4])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

"#;
    let step_batch = format!(
        "{train}{}",
        r#"let m = M()
let loader = DataLoader(arange(0, 16), batch_size=2, seq_len=4)
let batch = 0

train(model = m, epochs = 2):
    optimizer: SGD(lr = 0.01)
    step(batch):
        let loss = sum(m.forward(ones([4])))
        for batch in range(3):
            pass

print("done")
"#
    );
    let parameter = format!(
        "{train}{}",
        r#"fn run(target: Tensor) -> int:
    let m = M()
    let loader = DataLoader(arange(0, 16), batch_size=2, seq_len=4)
    train(model = m, epochs = 2):
        optimizer: SGD(lr = 0.01)
        step(batch):
            let loss = sum(m.forward(target))
            for target in range(3):
                pass
    print("done")
    return 0

run(ones([4]))
"#
    );
    prints(&[
        (&step_batch, "done"),
        (&parameter, "done"),
        (
            r#"fn f(c) -> int:
    for i in range(3):
        let y = c * 2
        for c in range(3):
            pass
    print("done")
    return 0

f(ones([4]))
"#,
            "done",
        ),
        (
            r#"fn f(n: int, x: float, b: bool) -> int:
    if n < 0:
        for n in range(3):
            pass
        for x in [1.5]:
            pass
        for b in [false]:
            pass
    print(n)
    print(x)
    print(b)
    return 0

f(9, 2.5, true)
"#,
            "9 2.5 true",
        ),
    ]);
}

/// The name counts as a number only where every binding of it is one,
/// wherever those are written.
#[test]
fn every_binding_of_a_name_decides_whether_a_loop_may_write_it() {
    let step = r#"model M:
    w: Tensor = ones([4])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = M()
let loader = DataLoader(arange(0, 16), batch_size=2, seq_len=4)
let n = 3

train(model = m, epochs = 2):
    optimizer: SGD(lr = 0.01)
    step(batch):
        let loss = sum(m.forward(ones([4])))
        print(n)
        for n in [[1, 2]]:
            pass
"#;
    prints(&[
        // A later step reads the number, not the list.
        (step, "3 3 3 3"),
        (
            r#"fn f(n: int, k: int) -> int:
    for i in range(3):
        pass
    let i = 5
    let (a, b) = (6, 7)
    let s = 100
    for (n, t) in [(n, 1)]:
        pass
    if k > 0:
        for i in range(3):
            pass
        for a in range(3):
            pass
        for n in range(3):
            pass
        for (s, w) in enumerate(["x"]):
            pass
    print(i)
    print(a)
    print(n)
    print(s)
    return 0

f(9, 0)
"#,
            "5 6 9 100",
        ),
        (
            r#"model M:
    w: Tensor = ones([2])

    fn f(self, n: int, k: int):
        if k > 0:
            for n in range(3):
                pass
        print(n)

let m = M()
m.f(9, 0)
"#,
            "9",
        ),
        // Also a tensor's name: left to the tensor's own handling.
        (
            r#"fn f(k: int, x):
    let c = 5
    let c = x * 2.0
    if k > 0:
        let c = 7
    for c in range(3):
        pass
    let c = ones([4])
    print(sum(c).item())

f(0, zeros([1]))
"#,
            "4",
        ),
    ]);
}

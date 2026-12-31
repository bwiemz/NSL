//! A name may hold a borrow on one path to a release and own its tensor on
//! another: a release reads, at run time, which the path taken left.

use std::path::Path;
use std::process::Command;

/// Each case is a program and what it prints. A tensor freed while still held
/// is overwritten and its memory taken again, so the wrong values show.
#[track_caller]
fn prints(cases: &[(&str, &str)]) {
    for &(source, expected) in cases {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("program.nsl"), source).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
            .args(["run", "program.nsl"])
            .current_dir(dir.path())
            .env(
                "NSL_STDLIB_PATH",
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"),
            )
            .env("MALLOC_PERTURB_", "165")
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

/// A name first bound inside the branches, by a `for`, `match` or plain `let`
/// in one and an owning `let` in another.
#[test]
fn a_borrow_on_one_branch_stays_one_where_the_branches_meet() {
    prints(&[
        (
            r#"fn f(x: Tensor, p: Tensor, k: int) -> int:
    if k > 0:
        let t = p
    else:
        let t = x * 2.0
    let z = [t for t in range(2)]
    return 7

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
            "7 32",
        ),
        (
            r#"fn f(x: Tensor, store: List<Tensor>, k: int) -> int:
    if k > 0:
        for t in store:
            print(1)
    else:
        let t = x * 2.0
    return 7

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
let store: List<Tensor> = [p]
print(f(x, store, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(store[0]).item())
"#,
            "1 7 32",
        ),
        (
            r#"fn f(x: Tensor, p: Tensor, k: int) -> int:
    if k > 0:
        match p:
            case t:
                print(1)
    else:
        let t = x * 2.0
    return 7

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
            "1 7 32",
        ),
        (
            r#"fn f(x: Tensor, p: Tensor, k: int) -> int:
    match k:
        case 1:
            let t = p
        case _:
            let t = x * 2.0
    let z = [t for t in range(2)]
    return 7

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
            "7 32",
        ),
        (
            r#"fn f(x: Tensor, p: Tensor, k: int) -> int:
    if k > 0:
        let i = 0
        for t in [p]:
            print(1)
    else:
        let t = x * 2.0
    return 7

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
            "1 7 32",
        ),
        (
            r#"fn f(x: Tensor, store: List<Tensor>, k: int) -> int:
    if k == 1:
        for h in store:
            print(sum(h).item())
    elif k == 2:
        let h = x * 2.0
        print(sum(h).item())
    return 7

let x = ones([4, 4])
let store: List<Tensor> = [ones([4, 4]) * 2.0]
print(f(x, store, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(store[0]).item())
"#,
            "32 7 32",
        ),
        (
            r#"fn f(x: Tensor, store: List<Tensor>, k: int):
    if k == 1:
        for h in store:
            print(sum(h).item())
    elif k == 2:
        let h = x * 2.0
        print(sum(h).item())

let x = ones([4, 4])
let store: List<Tensor> = [ones([4, 4]) * 2.0]
f(x, store, 1)
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(store[0]).item())
"#,
            "32 32",
        ),
        (
            r#"fn f(x: Tensor, store: List<Tensor>, k: int) -> (int, str):
    if k == 1:
        for h in store:
            print(sum(h).item())
    elif k == 2:
        let h = x * 2.0
        print(sum(h).item())
    return (7, "ok")

let x = ones([4, 4])
let store: List<Tensor> = [ones([4, 4]) * 2.0]
print(f(x, store, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(store[0]).item())
"#,
            "32 (7, \"ok\") 32",
        ),
    ]);
}

/// A later binding in a loop body leaves the name borrowed at the start of the
/// next turn, and at what `return`, `break` and `continue` leave by.
#[test]
fn a_borrow_from_an_earlier_turn_of_a_loop_is_not_released() {
    prints(&[
        (
            r#"fn f(x: Tensor, p: Tensor, store: List<Tensor>) -> int:
    let t = x * 2.0
    for i in range(3):
        if i == 1:
            return 7
        let t = p
    for t in store:
        print(1)
    return 8

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
let store: List<Tensor> = []
print(f(x, p, store))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
            "7 32",
        ),
        (
            r#"fn f(x: Tensor, p: Tensor) -> int:
    let t = x * 2.0
    let i = 0
    while i < 3:
        if i == 1:
            return 7
        let t = p
        i = i + 1
    for t in [1]:
        print(t)
    return 8

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
            "7 32",
        ),
        (
            r#"fn f(x: Tensor, p: Tensor, k: int) -> int:
    let t = x * 2.0
    for i in range(3):
        if i == 1:
            return 7
        let t = p
    match k:
        case t:
            print(t)
    return 8

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p, 1))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
            "7 32",
        ),
        (
            r#"fn f(x: Tensor, p: Tensor) -> int:
    let t = x * 2.0
    for i in range(3):
        if i == 1:
            return 7
        let t = p
    let z = [t for t in range(2)]
    return 8

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
            "7 32",
        ),
        (
            r#"fn f(x: Tensor, p: Tensor) -> int:
    let t = x * 2.0
    for i in range(3):
        for j in range(2):
            if i == 1:
                return 7
            let t = x * 3.0
        let t = p
    for t in [1]:
        print(t)
    return 8

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
            "7 32",
        ),
        (
            r#"fn f(x: Tensor, p: Tensor) -> int:
    for t in [1]:
        print(t)
    let t = x * 2.0
    for i in range(3):
        let t = p
        if i == 1:
            break
        let t = x * 3.0
    return 8

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
            "1 8 32",
        ),
        (
            r#"fn f(x: Tensor, p: Tensor) -> int:
    for t in [1]:
        print(t)
    let t = x * 2.0
    for i in range(3):
        let t = p
        if i == 2:
            continue
        let t = x * 3.0
    return 8

let x = ones([4, 4])
let p = ones([4, 4]) * 2.0
print(f(x, p))
let j1 = x * 7.0
let j2 = x * 9.0
let j3 = x * 11.0
print(sum(p).item())
"#,
            "1 8 32",
        ),
    ]);
}

/// A name a pattern also binds takes no reference when bound to a borrow. A
/// release on another path, or on a later turn, must still leave that alone.
#[test]
fn a_name_a_pattern_also_binds_keeps_its_borrows() {
    prints(&[
        (
            r#"fn f(p: Tensor) -> float:
    let x = ones([4])
    let acc = 0.0
    for i in range(4):
        if i == 0:
            let t = x * 2.0
            acc = acc + sum(t).item()
        else:
            let t = p
            acc = acc + sum(t).item()
    for t in [x]:
        pass
    return acc

fn main():
    let p = ones([4])
    print(f(p))
    let q = ones([4]) * 7.0
    print(sum(p).item())
    print(sum(q).item())

main()
"#,
            "20 4 28",
        ),
        (
            r#"fn f(xs: List<Tensor>, k: int) -> float:
    let i = 0
    let t = ones([4])
    while i < 3:
        for t in xs:
            pass
        match 1:
            case t:
                let t = ones([4]) * 3.0
                if k > 0:
                    break
        let t = ones([4]) * 4.0
        i = i + 1
    return sum(t).item()

fn main():
    let xs = [ones([4]) * 7.0]
    print(f(xs, 1))
    let q = ones([4]) * 9.0
    print(sum(xs[0]).item())
    print(sum(q).item())

main()
"#,
            "28 28 36",
        ),
        (
            r#"fn f(xs: List<Tensor>, k: int) -> float:
    let i = 0
    let t = ones([4])
    while i < 3:
        for t in xs:
            pass
        if k > 0:
            break
        let t = ones([4]) * 4.0
        i = i + 1
    return sum(t).item()

fn main():
    let xs = [ones([4]) * 7.0]
    print(f(xs, 1))
    let q = ones([4]) * 9.0
    print(sum(xs[0]).item())
    print(sum(q).item())

main()
"#,
            "28 28 36",
        ),
        (
            r#"fn f(p: Tensor) -> float:
    let m = ones([3, 4])
    let acc = 0.0
    let row = ones([4]) * 2.0
    for row in m:
        acc = acc + sum(row).item()
        let row = p
        acc = acc + sum(row).item()
    return acc

fn main():
    let p = ones([4])
    print(f(p))
    let q = ones([4]) * 7.0
    print(sum(p).item())
    print(sum(q).item())

main()
"#,
            "24 4 28",
        ),
        (
            r#"fn f(p: Tensor, k: int) -> int:
    let x = p * 1.0
    for i in range(3):
        if k > 100:
            let x = p
            break
        x = p * 2.0
    for i in range(3):
        x = p * 3.0
    let n = [x for x in range(1)]
    return 7

fn main():
    let p = ones([4, 4])
    print(f(p, 200))
    let j1 = ones([4, 4]) * 7.0
    let j2 = ones([4, 4]) * 9.0
    print(sum(p).item())

main()
"#,
            "7 16",
        ),
    ]);
}

/// The borrow is where paths met, and another name is then bound to it or the
/// name is bound again. That binding takes its reference or releases the old
/// value as the path taken requires.
#[test]
fn a_name_bound_from_a_borrow_where_paths_meet_keeps_it() {
    prints(&[
        (
            r#"fn f(p: Tensor, flag: bool):
    let x = ones([4])
    let u = x * 0.0
    for i in range(3):
        if i == 0:
            let t = x * 1.0
        if i > 0:
            let t = x * 2.0
            print(u)
        let t = x * 3.0
        if flag:
            let t = p
        else:
            let t = x * 4.0
        let u = t
    for t in [x]:
        pass
    for u in [x]:
        pass

fn main():
    let p = ones([4])
    f(p, false)
    print(sum(p).item())

main()
"#,
            "tensor([4.0, 4.0, 4.0, 4.0]) tensor([4.0, 4.0, 4.0, 4.0]) 4",
        ),
        (
            r#"fn f(p: Tensor, flag: bool):
    let x = ones([4])
    let m = ones([3, 4])
    let kept = x * 0.0
    let row = x * 1.0
    for row in m:
        print(kept)
        if flag:
            let row = p
        else:
            let row = row * 4.0
        let kept = row
    for kept in [x]:
        pass

fn main():
    let p = ones([4])
    f(p, false)
    print(sum(p).item())

main()
"#,
            "tensor([0.0, 0.0, 0.0, 0.0]) tensor([4.0, 4.0, 4.0, 4.0]) tensor([4.0, 4.0, 4.0, 4.0]) 4",
        ),
        (
            r#"fn f(p: Tensor, flag: bool, empty: List<Tensor>):
    let x = ones([4])
    let m = ones([3, 4])
    let i = 0
    let t = x * 1.0
    for t in m:
        if i == 1:
            break
        if flag:
            let t = p
        else:
            let t = x * 4.0
        for t in empty:
            pass
        i = i + 1
    print(t)

fn main():
    let p = ones([4])
    let empty: List<Tensor> = []
    f(p, false, empty)
    print(sum(p).item())

main()
"#,
            "tensor([4.0, 4.0, 4.0, 4.0]) 4",
        ),
        (
            r#"fn f(p: Tensor, k: int) -> float:
    let x = ones([4])
    let acc = 0.0
    if k == 0:
        let t = p
    elif k == 1:
        let t = 5
        acc = acc + 1.0
    else:
        let t = x * 2.0
    if k == 1:
        let t = x * 3.0
        acc = acc + sum(t).item()
    return acc

fn main():
    let p = ones([4])
    print(f(p, 1))
    print(sum(p).item())

main()
"#,
            "13 4",
        ),
    ]);
}

/// Builds `source`, which ends by printing `done`, and runs it with too
/// little memory for what a leak in any of its loops would hold.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_within_memory(source: &str) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("program.nsl"), source).unwrap();
    let program = dir.path().join("prog");
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "program.nsl", "-o", program.to_str().unwrap()])
        .current_dir(dir.path())
        .env(
            "NSL_STDLIB_PATH",
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"),
        )
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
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

/// Names a pattern also binds, holding tensors of their own. Each function
/// replaces a 4 MB tensor 60 times under 150 MB of address space.
#[cfg(target_os = "linux")]
#[test]
fn a_name_a_pattern_also_binds_is_still_released() {
    runs_within_memory(
        r#"fn by_for(x: Tensor, l: List<Tensor>) -> int:
    let t = x * 2.0
    for i in range(60):
        let t = x * 3.0
        for t in l:
            pass
    return 0

fn by_match(x: Tensor) -> int:
    let t = x * 2.0
    for i in range(60):
        let t = x * 3.0
        match x:
            case t:
                pass
    return 0

fn by_assign(w: Tensor) -> int:
    let h = w * 1.0
    for i in range(60):
        let h_new = h + w
        h = h_new
    let n = [h for h in range(2)]
    return 0

fn by_let(w: Tensor) -> int:
    let out = w * 2.0
    for i in range(60):
        let y = w * 1.0
        let out = y
    let parts = [1, 2]
    for out in parts:
        pass
    return 0

fn by_update(p: Tensor) -> int:
    let h = p * 1.0
    for i in range(60):
        let h = p
        h = h * 3.0
    let n = [h for h in range(1)]
    return 0

let x = ones([1000, 1000])
let l = [ones([2])]
print(by_for(x, l))
print(by_match(x))
print(by_assign(x))
print(by_let(x))
print(by_update(x))
print("done")
"#,
    );
}

/// A borrow that may as well be a new tensor (a row of an untyped value, a
/// call or `if` that may hand one back, an alias of a name that owns) is not
/// recorded as one: its release is the only one the tensor gets.
#[cfg(target_os = "linux")]
#[test]
fn what_may_have_been_made_here_is_still_released() {
    runs_within_memory(
        r#"fn by_alias(q: Tensor, c: int) -> int:
    let ls: List<Tensor> = []
    for y in ls:
        print(1)
    let x = q * 1.0
    for x in ls:
        print(1)
    let y = q * 1.0
    for i in range(60):
        x = q * 2.0
        if c > 100:
            x = q
        let y = x
    return 0

fn by_row(p) -> int:
    let x = ones([4])
    for i in range(60):
        x = p[0]
    return 0

fn by_value(p) -> int:
    let gs = [|v| v * 2.0]
    let x = ones([4])
    for i in range(60):
        x = gs[0](p)
    return 0

fn by_call(v, k: int) -> int:
    let g = |a| a if k > 0 else a * 2.0
    let t = v * 1.0
    for i in range(60):
        t = t * 1.0
        let t = g(v)
        let u = t
    return 0

fn by_if(v, c: bool) -> int:
    let t = v * 1.0
    for i in range(60):
        t = t * 1.0
        let t = v if c else v * 2.0
        let u = t
    return 0

fn by_param(v) -> int:
    let t = v * 1.0
    for i in range(60):
        v = v * 1.0
        t = v
    return 0

fn by_hold(p: Tensor, c: bool, e: List<Tensor>):
    let t = p * 1.0
    for i in range(2):
        t = t * 1.0
        if c:
            let t = p
        else:
            t = p * 2.0
        if i == 0:
            for t in e:
                print(1)

let x = ones([1000, 1000])
print(by_alias(x, 0))
print(by_row(ones([2, 1000, 1000])))
print(by_value(x))
print(by_call(x, 0))
print(by_if(x, false))
print(by_param(x))
let e: List<Tensor> = []
let i = 0
while i < 60:
    let p = ones([1000, 1000])
    by_hold(p, true, e)
    i += 1
print("done")
"#,
    );
}

/// A parameter the body binds again is a borrow until it is, and another name
/// for it borrows just as long.
#[test]
fn another_name_for_a_parameter_borrows_until_it_is_bound_again() {
    prints(&[
        (
            r#"fn f(x: Tensor, p) -> int:
    let u = x * 2.0
    let j = 0
    while j < 2:
        j = j + 1
        u = p
    return 0

let x = ones([4])
let p = x * 5.0
print(f(x, p))
print(sum(p).item())
"#,
            "0 20",
        ),
        (
            r#"fn f(h) -> float:
    let prev = h * 1.0
    for i in range(3):
        prev = h
        h = h * 2.0
    return sum(prev).item()

let x = ones([4])
print(f(x))
print(sum(x).item())
"#,
            "16 4",
        ),
        (
            r#"fn f(v) -> int:
    let t = v * 1.0
    for i in range(3):
        t = v
        v = v * 2.0
    return 0

let x = ones([4])
print(f(x))
let j1 = x * 7.0
let j2 = x * 9.0
print(sum(x).item())
"#,
            "0 4",
        ),
    ]);
}

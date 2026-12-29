//! Ownership of values whose type the checker does not know: what untyped
//! lambdas, untyped functions and untyped `if` expressions hand back, and
//! what an imported module reads out of a field.

use std::process::Command;

fn run_program(files: &[(&str, &str)], tag: &str) -> std::process::Output {
    run_program_with(&[], files, tag)
}

fn run_program_with(flags: &[&str], files: &[(&str, &str)], tag: &str) -> std::process::Output {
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
        .args(flags)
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

/// `|v| v` hands its argument straight back, and whoever keeps the result
/// releases it as its own.
#[test]
fn a_lambda_that_hands_back_an_argument_does_not_free_it() {
    let source = r#"
struct Box:
    t: Tensor

model M:
    w: Tensor = zeros([4])

fn inside(a):
    let g = |v| v
    for i in range(3):
        let z = g(a)

fn back(x: Tensor) -> Tensor:
    let g = |v| v
    return g(x)

fn piped(x: Tensor) -> Tensor:
    let g = |v| v
    return x |> g

fn temporary() -> Tensor:
    let g = |v| v
    return g(full([4], 2.0) * 1.0)

fn put(m: M, v: Tensor):
    let g = |v| v
    m.w = g(v)

let g = |v| v
let h = |v| v
let second = |u, v| v
let b = full([4], 1.0) * 1.0
for i in range(3):
    let z = g(b)
print(sum(b).item())

let t = g(full([4], 2.0) * 1.0)
let again = full([4], 3.0) * 1.0
for i in range(3):
    again = g(again)
    again = second(b, again)
let chained = h(g(full([4], 4.0) * 1.0))
let nested = g(h(b))
let arm = g(b) if true else b * 1.0
let piece = b |> g
let listed = [g(full([4], 5.0) * 1.0), g(b)]
let boxed = Box(t=g(full([4], 6.0) * 1.0))
let grown = [b]
grown.append(g(full([4], 7.0) * 1.0))
let m = M()
put(m, b)
inside(b)
for i in range(3):
    let r = back(b)
    let p = piped(b)
    let q = temporary()
    print(sum(q).item())
b = full([4], 8.0) * 1.0
let junk = full([4], 9.0)
let junk2 = full([4], 9.0)
print(sum(t).item())
print(again)
print(sum(chained).item())
print(sum(nested).item())
print(sum(arm).item())
print(sum(piece).item())
let first: Tensor = listed[0]
print(first)
let other: Tensor = listed[1]
print(other)
print(boxed.t)
print(grown[1])
print(m.w)
print(b)
"#;
    assert_main_prints(
        source,
        "lambda",
        &[
            "4",
            "8",
            "8",
            "8",
            "8",
            "tensor([3.0, 3.0, 3.0, 3.0])",
            "16",
            "4",
            "4",
            "4",
            "tensor([5.0, 5.0, 5.0, 5.0])",
            "tensor([1.0, 1.0, 1.0, 1.0])",
            "tensor([6.0, 6.0, 6.0, 6.0])",
            "tensor([7.0, 7.0, 7.0, 7.0])",
            "tensor([1.0, 1.0, 1.0, 1.0])",
            "tensor([8.0, 8.0, 8.0, 8.0])",
        ],
    );
}

/// An `if` arm and a lambda body release their temporaries as they end, which
/// may be what their own call just handed back.
#[test]
fn a_temporary_handed_back_outlives_its_arm() {
    let source = r#"
fn show(t: Tensor):
    let junk = full([4], 9.0)
    print(sum(t).item())

fn run(a: Tensor, c: bool):
    let g = |v| v
    let h = |v| g(v * 1.0)
    show(h(a))
    let y = h(a)
    show(y)
    show(a if c else g(a * 2.0))
    let z = a if c else g(a * 2.0)
    show(z)
    show(g(a * 2.0) if c else g(g(a * 3.0)))

let x = full([4], 5.0) * 1.0
run(x, true)
run(x, false)
print(x)
"#;
    assert_main_prints(
        source,
        "arm",
        &[
            "20", "20", "20", "20", "40", //
            "20", "20", "40", "40", "60", //
            "tensor([5.0, 5.0, 5.0, 5.0])",
        ],
    );
}

/// Only what is kept takes a reference, and only to an argument: statement
/// position and what the lambda makes stay as flat as they were.
#[cfg(target_os = "linux")]
#[test]
fn a_lambda_call_keeps_nothing_it_did_not_lend() {
    runs_in_150_mb(
        r#"
fn run():
    let same = |v| v
    let doubled = |v| v * 2.0
    let x = ones([262144])
    let total = 0.0
    for i in range(200):
        total += sum(same(x * 2.0)).item()
        let a = same(x * 2.0)
        let b = doubled(x)
        let c = same(x)
        let d = x |> same
        let e = same(same(x * 1.0))

run()
print("done")
"#,
        "lambda_flat",
    );
}

/// An argument of unknown type cannot be given a reference, so a name bound to
/// a call that may hand it back releases nothing. A lambda whose body is an
/// operation cannot: what it returns is still released, 1 MB a call.
#[cfg(target_os = "linux")]
#[test]
fn what_a_computing_lambda_makes_is_not_kept() {
    runs_in_150_mb(
        r#"
fn run(x):
    let scale = |v| v * 2.0
    let negate = |v| -v
    let copy = |v| v.clone()
    let either = |v| v * 2.0 if false else v * 3.0
    let through = |v| scale(v)
    let alias = scale
    for i in range(200):
        let a = scale(x)
        let b = scale(a)
        let c = negate(b)
        let d = copy(c)
        let e = either(d)
        let f = through(e)
        let g = alias(f)
        let h = f |> scale

run(ones([262144]))
print("done")
"#,
        "computing_lambda",
    );
}

/// One lambda of those a name can be may hand its argument back: the name
/// bound to the result must not release it.
#[test]
fn a_name_that_may_be_an_identity_lambda_borrows() {
    let source = r#"
fn show(a):
    let g = |v| v * 2.0
    g = |v| v
    for i in range(3):
        let z = g(a)
    let pick = |v| v if true else v * 2.0
    let through = |v| pick(v)
    for i in range(3):
        let y = through(a)

# The name already holds what it is handed back: releasing the old value
# first would release that.
fn again(v):
    let g = |u| u
    let z = v * 1.0
    z = g(z)
    print_sum(z)
    let w = v * 1.0
    let w = g(w)
    print_sum(w)
    let each = v * 1.0
    for i in range(3):
        each = g(each)
    print_sum(each)

fn print_sum(t: Tensor):
    let junk = full([4], 9.0)
    print(sum(t).item())

let x = full([4], 5.0) * 1.0
show(x)
let junk = full([4], 9.0)
print(x)
again(x)
"#;
    assert_main_prints(source, "identity", &["tensor([5.0, 5.0, 5.0, 5.0])", "20", "20", "20"]);
}

/// The walk over what a returned name was bound to visits each name once:
/// two branches to the name before, 60 deep, is 2^60 paths.
#[test]
fn a_long_chain_of_names_compiles() {
    let mut source = String::from("fn f(v, c: bool) -> Tensor:\n    let a0 = v\n");
    source.push_str("    let g0 = |u| u * 1.0\n");
    for i in 1..60 {
        let j = i - 1;
        source.push_str(&format!("    let a{i} = a{j} if c else a{j}\n"));
        source.push_str(&format!("    let g{i} = g{j}\n    g{i} = g{j}\n"));
    }
    source.push_str("    let z = g59(v)\n    return a59\n\n");
    source.push_str("print(sum(f(ones([2]), true)).item())\n");
    assert_main_prints(&source, "chain", &["2"]);
}

/// A module that reads a field into a name holds what it read, whichever
/// module stores into the field.
#[test]
fn a_field_stored_by_another_module_is_held_where_it_is_read() {
    let lib = r#"
model M:
    w: Tensor = zeros([4])

fn use_after(m: M, cb: (int) -> int) -> Tensor:
    let old = m.w
    let z = cb(0)
    let junk = full([4], 7.0)
    return old * 1.0
"#;
    // The store is the entry's, and then another imported module's.
    let stores = r#"
from lib import M, use_after

fn put(m: M, v: Tensor):
    m.w = v

fn run():
    let m = M()
    put(m, full([4], 1.0) * 1.0)
    let cb = |z: int| bump(m)
    print(use_after(m, cb))

fn bump(mm: M) -> int:
    put(mm, full([4], 2.0) * 1.0)
    return 1
"#;
    let expected = &["tensor([1.0, 1.0, 1.0, 1.0])"];
    let entry = format!("{stores}\nrun()\n");
    assert_prints(&[("main.nsl", &entry), ("lib.nsl", lib)], "cross", expected);
    assert_prints(
        &[("main.nsl", "from other import run\n\nrun()\n"), ("other.nsl", stores), ("lib.nsl", lib)],
        "sibling",
        expected,
    );
}

/// An `if` of unknown type with a borrowed arm and a made one: the borrowed arm
/// takes a reference, so that what the other makes is released, 1 MB a time.
#[cfg(target_os = "linux")]
#[test]
fn what_one_arm_of_an_untyped_if_makes_is_released() {
    runs_in_150_mb(
        r#"
fn use_one(t) -> float:
    return t.sum().item()

fn bound(x, n: int):
    let s = 0.0
    for i in range(n):
        let y = x if i < 0 else x * 2.0
        s = s + y.sum().item()

fn nested(x, n: int):
    let s = 0.0
    for i in range(n):
        if i > -1:
            let y = x if i < 0 else x * 2.0
            s = s + y.sum().item()

fn assigned(x, n: int):
    let y = x * 1.0
    let s = 0.0
    for i in range(n):
        y = x if i < 0 else x * 2.0
        s = s + y.sum().item()

fn read(x, n: int):
    let s = 0.0
    for i in range(n):
        s = s + (x if i < 0 else x * 2.0).sum().item()
        s = s + use_one(x if i < 0 else x * 2.0)

# One arm is what a call did: nothing is bound to the value.
fn called(x, n: int):
    let same = |v| v
    let doubled = |v| v * 2.0
    let s = 0.0
    for i in range(n):
        s = s + use_one(x if i < 0 else same(x * 2.0))
        s = s + use_one(x * 2.0 if i > -1 else doubled(x))
        s = s + use_one(doubled(x) if i > -1 else doubled(x * 2.0))

let x = ones([262144])
bound(x, 200)
nested(x, 200)
assigned(x, 200)
read(x, 200)
called(x, 200)
print("done")
"#,
        "if_flat",
    );
}

/// A function value that may hand back an argument of unknown type or make a
/// value: its caller takes a reference to the argument, and releases either.
#[cfg(target_os = "linux")]
#[test]
fn what_a_function_value_may_make_is_released() {
    runs_in_150_mb(
        r#"
fn run(x, pair, n: int):
    let either = |v| v if false else v * 2.0
    let block = |v| if n > 0:
        v * 2.0
    else:
        v * 3.0
    let row = |v| v[0]
    let s = 0.0
    for i in range(n):
        # `v` is also every lambda's parameter, which is another value.
        let v = either(x)
        s = s + v.sum().item()
        let b = block(x)
        s = s + b.sum().item()
        let c = row(pair)
        s = s + c.sum().item()
        s = s + either(x).sum().item()

# A cast made for the call: it got a second reference for the function to
# keep, which a claimed function does not.
fn cast(x: Tensor, n: int):
    let same = |v| v
    let s = 0.0
    for i in range(n):
        let z = same(x.to(f64))
        s = s + z.sum().item()
        s = s + same(x.to(f64)).sum().item()
        # The arm of a tensor `if` takes a reference, which a claimed call
        # has already.
        s = s + (x if i < 0 else same(x * 2.0)).sum().item()

model Twice:
    w: Tensor = ones([1])
    fn forward(self, a: Tensor) -> Tensor:
        return a * 2.0
    fn again(self, a: Tensor) -> Tensor:
        return a * 2.0

# What is made for the call and held by nothing hands its one reference on
# with the result: one more would never be given back.
fn made(x: Tensor, square: Tensor, n: int):
    let same = |v| v
    let m = Twice()
    let s = 0.0
    for i in range(n):
        let a = same(m(x))
        s = s + a.sum().item()
        s = s + same(m.again(x)).sum().item()
        let b = same(x[0:262144])
        s = s + b.sum().item()
        s = s + same(x[0:262144]).sum().item()
        let c = same((square * 2.0).T)
        s = s + c.sum().item()
        s = s + same((square * 2.0).T).sum().item()

fn cloned(x, n: int):
    let same = |v| v
    let s = 0.0
    for i in range(n):
        let a = same(x.clone())
        s = s + a.sum().item()
        s = s + same(x.clone()).sum().item()
        let b = same(x[0:262144])
        s = s + b.sum().item()
        s = s + same(x[0:262144]).sum().item()

run(ones([262144]), ones([2, 262144]), 200)
cast(ones([262144]), 200)
made(ones([262144]), ones([512, 512]), 200)
cloned(ones([262144]), 200)
print("done")
"#,
        "call_flat",
    );
}

/// `|v| v` called by a `let` inside an `if` or a `match` of a loop takes a
/// reference to the argument, which the loop gives back each time round.
#[cfg(target_os = "linux")]
#[test]
fn a_let_under_an_if_or_match_gives_back_what_it_was_lent() {
    runs_in_150_mb(
        r#"
fn run(n: int):
    let same = |v| v
    let s = 0.0
    for i in range(n):
        let a = ones([262144]) * 2.0
        if i > -1:
            let z = same(a)
            s = s + z.sum().item()
        let b = ones([262144]) * 3.0
        match i % 2:
            case 0:
                let w = same(b)
                s = s + w.sum().item()
            case _:
                let w = same(b)
                s = s + w.sum().item()

run(400)
print("done")
"#,
        "nested_flat",
    );
}

/// What something else still holds is not released: a value that is stored,
/// renamed or handed to a function that keeps it, and an argument or element
/// that a release would be one too many for. `again` crashed before the arm
/// took a reference.
#[test]
fn releasing_what_was_made_frees_nothing_still_held() {
    let source = r#"
fn total(t) -> float:
    return t.sum().item()

fn stored(x, n: int):
    let keep = []
    for i in range(n):
        let y = x if i == 0 else x * 2.0
        keep.append(y)
    for t in keep:
        print(t.sum())

fn again(x, n: int):
    let y = x * 1.0
    let s = 0.0
    for i in range(n):
        y = x if i == 0 else x * 2.0
        s = s + total(y)
        y = y if i == 0 else y * 1.0
        s = s + total(y)
    print(s)

fn handed_back(x, n: int):
    let same = |v| v
    let pick = |a, b| a if total(a) > 0.0 else b
    let z = x * 1.0
    let s = 0.0
    for i in range(n):
        z = same(z)
        s = s + total(z)
        let w = same(x)
        w = same(w)
        s = s + total(w) + total(pick(x, z)) + total(pick(x * 0.0, z))
        let q = pick(z, z)
        s = s + total(q) + total(same(x * 2.0))
    print(s)
    print(z.sum())

fn elements(n: int):
    let a = ones([4]) * 2.0
    let b = ones([4]) * 3.0
    let first = |v: list<Tensor>| v[0]
    let held = [a, b]
    let s = 0.0
    for i in range(n):
        let z = first(held)
        s = s + z.sum().item() + first(held).sum().item()
        let y = held[1] if i == 0 else a * 2.0
        s = s + total(y)
    print(s)
    print(held[0].sum())
    print(held[1].sum())

let x = ones([4])
stored(x, 3)
again(x, 3)
handed_back(x, 3)
elements(3)
let junk = full([4], 9.0)
print(x.sum())
"#;
    assert_main_prints(
        source,
        "still_held",
        &["4.0", "8.0", "8.0", "40", "84", "4.0", "92", "8.0", "12.0", "4.0"],
    );
}

/// A callback of a `train` block that rebinds what it was given through `|v| v`
/// ran into a freed tensor under `--source-ad`.
#[test]
fn a_callback_rebinds_through_an_identity_lambda_under_source_ad() {
    let source = r#"
from nsl.nn.losses import mse_loss

model Linear:
    w: Tensor = ones([2, 1])

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = Linear()
let x = ones([4, 2])
let y = zeros([4, 1])
let f = |v| v

fn value(t) -> float:
    return t.sum().item()

fn positive(t) -> bool:
    return value(t) > 0.0

train(model = m, epochs = 4):
    optimizer: AdamW(lr = 0.05)
    step(batch):
        let pred = m.forward(x)
        let loss = mse_loss(pred, y)
    callbacks:
        on_step(step, loss):
            loss = f(loss)
            let z = f(loss)
            print(positive(z))
            x = f(x)

print("done")
"#;
    for (flags, tag) in [(&["--source-ad"][..], "source_ad"), (&[][..], "tape")] {
        let out = run_program_with(flags, &[("main.nsl", source)], tag);
        assert!(
            out.status.success(),
            "[{tag}] run failed ({:?}):\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let lines: Vec<&str> = stdout.lines().collect();
        assert_eq!(lines, ["true", "true", "true", "true", "done"], "[{tag}]");
    }
}

/// What may not be released: the result of a call with named arguments, which
/// no reference is taken for, and an element of a dict, which is the dict's.
#[test]
fn a_named_argument_or_a_dict_element_is_not_released() {
    let source = r#"
fn total(t) -> float:
    return t.sum().item()

fn named(x, n: int):
    let g = |v| v
    let s = 0.0
    for i in range(n):
        let y = x if i < 0 else g(v = x)
        s = s + total(y)
        let z = g(v = x)
        s = s + total(z)
    print(s)
    print(total(x))

fn element(x, n: int):
    let d = {"a": ones([4]) * 3.0, "b": "s"}
    let s = 0.0
    for i in range(n):
        let y = d["a"] if i < 1 else x * 2.0
        s = s + total(y)
        let w = d["a"] if i < 2 else x
        s = s + total(w)
    print(s)
    let junk = full([4], 9.0)
    print(total(d["a"]))

let x = ones([4])
named(x, 4)
element(x, 4)
let junk = full([4], 9.0)
print(total(x))
"#;
    assert_main_prints(source, "named_dict", &["32", "4", "68", "12", "4"]);
}

/// A name that releases, and a converted `if`, take every binding and arm to
/// hand on a reference. An inner `if`, or another `if` bound to the name,
/// with no arm that itself needed one borrowed instead, and what it borrowed
/// was released. So was a value held under `Optional`, which is not converted.
#[test]
fn an_if_inside_or_beside_a_converted_one_releases_nothing_it_borrowed() {
    let source = r#"
fn total(t) -> float:
    return t.sum().item()

fn nested(a, b, c: int, n: int):
    let f = |v| v
    let g = |v| v
    for i in range(n):
        let y = (f(g(a)) if c > 0 else a * 2.0) if c > 0 else b
        print(total(y))
    print(total(a))

fn rebound(a, b, n: int):
    let f = |v| v
    let g = |v| v
    let y = a if n > 0 else b * 2.0
    for i in range(n):
        y = b if n > 0 else a * 2.0
        print(total(y))
        y = f(g(a)) if i >= 0 else a * 3.0
        print(total(y))
    print(total(a))
    print(total(b))

fn maybe(pp, a, b, n: int):
    let p: Optional<Tensor> = pp
    let y = a if n > 0 else b * 2.0
    for i in range(n):
        y = b if n > 0 else a * 2.0
        print(total(y))
        y = p if i < n - 1 else none
        print(total(p))
    print(total(a))

let a = ones([4])
let b = ones([4]) * 2.0
nested(a, b, 1, 2)
rebound(a, b, 2)
let p = ones([4]) * 3.0
maybe(p, a, b, 3)
let junk = full([4], 9.0)
print(total(a))
print(total(b))
print(total(p))
"#;
    assert_main_prints(
        source,
        "nested_if",
        &["4", "4", "4", "8", "4", "8", "4", "4", "8", "8", "12", "8", "12", "8", "12", "4", "4", "8", "12"],
    );
}

/// `min` and `max` of two values of unknown type hand back one of the two,
/// not a new tensor.
#[test]
fn min_and_max_of_values_of_unknown_type_release_neither() {
    let source = r#"
fn total(t) -> float:
    return t.sum().item()

fn pick(a, b) -> Tensor:
    return max(a, b)

fn show(a, b, n: int):
    let g = |v| v
    for i in range(n):
        print(total(max(a, b) if n > 0 else b * 2.0))
        print(total(min(a, b) if n > 0 else b * 2.0))
        let y = min(a, b) if n > 0 else b * 2.0
        print(total(y))
        let m = max(a, b)
        print(total(m))
        print(total(pick(a, b)))
        let f = |p, q| max(p, q)
        print(total(g(f(a, b)) if n > 0 else b * 2.0))
    print(total(a))
    print(total(b))

let a = ones([4])
let b = ones([4])
show(a, b, 2)
let junk = full([4], 9.0)
let more = full([4], 7.0)
print(total(a))
print(total(b))
"#;
    assert_main_prints(source, "extremum", &["4"; 16]);
}

/// A call through a module alias runs the module's function, not the method
/// of a model that has the name.
#[test]
fn a_module_function_is_not_taken_for_a_method_of_its_name() {
    let lib = "fn step(into: list<Tensor>, p):\n    into.append(p)\n\nfn wrap(x: Tensor) -> list<Tensor>:\n    return [x]\n";
    let outer = "import lib as l\n\nfn relay(held: list<Tensor>, p: Tensor):\n    l.step(held, p)\n\nfn boxed(p: Tensor) -> list<Tensor>:\n    return l.wrap(p)\n";
    let main = r#"from outer import relay, boxed

model Reader:
    fn step(self, held: list<Tensor>, x: Tensor) -> Tensor:
        return x * 2.0

    fn wrap(self, x: Tensor) -> Tensor:
        return x * 2.0

fn go(held: list<Tensor>, p: Tensor):
    relay(held, p)

let held: list<Tensor> = []
let xs = [ones([2]) * 3.0]
go(held, xs[0])
xs[0] = zeros([2])
let ys = boxed(ones([2]) * 4.0)
let junk = [ones([2]) * 9.0 for i in range(40)]
print(held[0])
print(ys[0])
"#;
    assert_prints(
        &[("main.nsl", main), ("outer.nsl", outer), ("lib.nsl", lib)],
        "modfn",
        &["tensor([3.0, 3.0])", "tensor([4.0, 4.0])"],
    );
}

/// The methods of an imported model with a decorator are known too.
#[test]
fn a_method_of_a_decorated_imported_model_keeps_its_argument() {
    let lib = "@deterministic\nmodel Keeper:\n    fn step(self, held: list<Tensor>, x):\n        held.append(x)\n\nfn relay(held: list<Tensor>, p: Tensor):\n    let k = Keeper()\n    k.step(held, p)\n";
    let main = r#"from lib import relay

model Reader:
    fn step(self, held: list<Tensor>, x: Tensor) -> Tensor:
        return x * 2.0

fn go(held: list<Tensor>, p: Tensor):
    relay(held, p)

let held: list<Tensor> = []
let xs = [ones([2]) * 3.0]
go(held, xs[0])
xs[0] = zeros([2])
go(held, ones([2]) * 4.0)
let junk = [ones([2]) * 9.0 for i in range(40)]
print(held[0])
print(held[1])
"#;
    assert_prints(
        &[("main.nsl", main), ("lib.nsl", lib)],
        "decorated",
        &["tensor([3.0, 3.0])", "tensor([4.0, 4.0])"],
    );
}

/// Helpers for the programs below, which keep what a function without types
/// was given and read it once the caller has dropped it.
const KEPT: &str = "\
fn mk(v: float) -> Tensor:
    return full([64], v)

fn total(t: Tensor) -> float:
    return sum(t).item()

fn churn() -> float:
    for i in 0..30:
        let tmp = full([64], 101.0)
        let z = total(tmp * 2.0)
    return 0.0
";

/// `p` reaches a list of the caller's through a local, a pattern, a
/// comprehension, a function value or another function: each takes it a
/// reference where it is stored.
#[test]
fn what_is_reached_through_a_local_keeps_its_own_reference() {
    let forms = [
        "for q in [p]:\n        into.append(q)",
        "let l = [q for q in [p]]\n    into.append(l[0])",
        "into.append([q for q in [p]][0])",
        "let l = [p]\n    into.append(l[0])",
        "let t = (p, p)\n    into.append(t[1])",
        "let (a, b) = (p, p)\n    into.append(a)",
        "match p:\n        case q:\n            into.append(q)",
        "let d = {\"k\": p}\n    into.append(d[\"k\"])",
        "let d = {\"k\": p}\n    into.append(d.k)",
        "let d = {}\n    d[\"k\"] = p\n    let a = d[\"k\"]\n    into.append(a)",
        "let g = |x| x\n    into.append(g(p))",
        "let g = |i: int| p\n    into.append(g(0))",
        "let q = if true:\n        p\n    else:\n        p\n    into.append(q)",
        "into[0] = if true:\n        p\n    else:\n        p",
        "let xs = []\n    xs.append(p)\n    for x in xs:\n        let y = x\n        into.append(y)",
        "let l = [[p]]\n    into.append(l[0][0])",
        "let xs = []\n    xs.append(p)\n    keep(into, xs[0])",
        "let xs = []\n    xs.append(p)\n    let a = xs[0]\n    keep(into, a)",
        "fn g(into: list<Tensor>, q):\n        let l = [q]\n        into.append(l[0])\n    g(into, p)",
        "let xs = []\n    xs.append(p)\n    let n = keep_first(into, xs)",
    ];
    let mut source = String::from(KEPT);
    source.push_str("\nfn keep(into: list<Tensor>, t):\n    let d = {\"k\": t}\n    into.append(d[\"k\"])\n");
    source.push_str(
        "\nfn keep_first(into: list<Tensor>, xs: list<Tensor>) -> int:\n    \
         into.append(xs[0])\n    return 1\n",
    );
    for (i, body) in forms.iter().enumerate() {
        source.push_str(&format!(
            "\nfn f{i}(into: list<Tensor>, p):\n    {body}\n\n\
             fn run{i}():\n    let a: list<Tensor> = [mk(0.0)]\n    f{i}(a, mk(1.0) * 3.0)\n    \
             let w = churn()\n    print(total(a[-1]))\n\nrun{i}()\n"
        ));
    }
    assert_prints(&[("main.nsl", &source)], "reached", &["192"; 20]);
}

/// A function of the program that has the name of a builtin which copies what
/// it is given keeps it like any other.
#[test]
fn a_function_named_like_a_copying_builtin_keeps_what_it_is_given() {
    for name in ["stack", "len", "tensor_cat", "save_safetensors"] {
        let source = format!(
            "{KEPT}
fn {name}(l: list<Tensor>, into: list<list<Tensor>>):
    into.append(l)

fn f(into: list<list<Tensor>>, p):
    let l: list<Tensor> = []
    l.append(p)
    {name}(l, into)

fn run():
    let a: list<list<Tensor>> = []
    f(a, mk(1.0) * 3.0)
    let w = churn()
    print(total(a[0][0]))

run()
"
        );
        assert_prints(&[("main.nsl", &source)], &format!("named_{name}"), &["192"]);
    }
}

/// A list or dict that dies with the call, and hands out nothing that
/// outlasts it, takes no reference: 500 calls with a 640 KB argument would
/// otherwise keep 320 MB each.
#[cfg(target_os = "linux")]
#[test]
fn a_container_that_dies_with_the_call_takes_no_reference() {
    let bodies = [
        "let d = {}\n    d[\"w\"] = p\n    return d[\"w\"].sum().item()",
        "let d = {}\n    d[\"w\"] = p\n    return total(d[\"w\"])",
        "let xs = [0]\n    xs[0] = p\n    return 1.0",
        "let u = p\n    let xs = []\n    xs.append(u)\n    return total(xs[0])",
        "let xs = []\n    xs.append(p)\n    let n = 0.0\n    for x in xs:\n        n = n + total(x)\n    return n",
        "let xs = []\n    xs.append(p)\n    let a = xs[0]\n    show(a)\n    return xs.len() * 1.0",
        "let out = []\n    for (a, b) in zip([p], [p]):\n        out.append(a)\n    return total(out[0])",
        "let xs = []\n    xs.append(p)\n    return first(xs)",
    ];
    for (i, body) in bodies.iter().enumerate() {
        let source = format!(
            "fn total(t: Tensor) -> float:
    return sum(t).item()

fn show(t: Tensor):
    let n = total(t)

fn first(ts: list<Tensor>) -> float:
    return total(ts[0])

fn g(p) -> float:
    {body}

fn f(x: Tensor) -> float:
    return g(x * 2.0)

fn run():
    let n = 0.0
    for i in 0..500:
        n = n + f(ones([400, 400]))
    print(\"done\")

run()
"
        );
        runs_in_150_mb(&source, &format!("confined{i}"));
    }
}

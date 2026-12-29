//! A list releases a slot's tensor when the slot is written over, so a read
//! passed to a function is only released under it when the function is known
//! not to keep that argument. The analysis that answers has to walk every part
//! of the body: each program here keeps an element in a part it once skipped,
//! writes the element's slot over, allocates tensors of the same size and then
//! reads what it kept. They run with `MALLOC_PERTURB_`, under which freed
//! memory is overwritten at once.

use std::path::Path;
use std::process::Command;

const HELPERS: &str = r#"fn mk(v: float) -> Tensor:
    return full([64], v)

fn churn() -> float:
    let out = 0.0
    for i in range(20):
        let a = full([64], 100.0 + float(i))
        out = out + sum(a).item()
    return out

fn total(t: Tensor) -> float:
    return sum(t).item()

"#;

/// Run `body` after the helpers and compare what it prints.
#[track_caller]
fn prints(body: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let source = format!("{HELPERS}{body}");
    let program = dir.path().join("program.nsl");
    std::fs::write(&program, &source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .arg(&program)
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
    assert_eq!(stdout.trim_end(), expected, "program:\n{source}");
}

/// A closure takes no reference to an untyped value it captures, however it
/// names it: through another name, in an index or in a condition.
#[test]
fn a_closure_keeps_what_it_names_anywhere() {
    prints(
        r#"fn by_alias(p) -> () -> float:
    let q = p
    return || total(q)

fn which(t: Tensor) -> int:
    return int(sum(t).item()) % 7

fn by_index(p) -> () -> float:
    let k = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    return || k[which(p)]

fn by_condition(p) -> () -> int:
    return || len([1 for i in range(1000) if float(i) < sum(p).item()])

fn run():
    let xs = [mk(1.0), mk(1.0), mk(1.0)]
    let f = by_alias(xs[0])
    let g = by_index(xs[1])
    let h = by_condition(xs[2])
    xs[0] = mk(0.5)
    xs[1] = mk(0.5)
    xs[2] = mk(0.5)
    let w = churn()
    let ys = [mk(5.0), mk(6.0), mk(7.0)]
    print(f())
    print(g())
    print(h())
    print(total(ys[0]) + total(ys[1]) + total(ys[2]))

run()
"#,
        "64\n1\n64\n1152",
    );
}

/// A temporary, which the caller releases by the same answer.
#[test]
fn a_closure_keeps_a_temporary_it_was_passed() {
    prints(
        r#"fn reader(p) -> () -> int:
    return || len([1 for i in range(1000) if float(i) < sum(p).item()])

fn run():
    let f = reader(mk(1.0))
    let w = churn()
    print(f())

run()
"#,
        "64",
    );
}

/// A call inside a comprehension, in its condition or its element, that stores
/// what it is given.
#[test]
fn a_call_in_a_comprehension_keeps_its_argument() {
    prints(
        r#"struct Box:
    t: Tensor

fn add(into: list<Tensor>, p) -> int:
    into.append(p)
    return 1

fn wrap(into: list<Box>, p) -> int:
    into.append(Box(t=p))
    return 1

fn in_condition(into: list<Tensor>, p) -> int:
    return len([1 for i in range(1) if add(into, p) > 0])

fn in_element(into: list<Tensor>, p) -> int:
    let q = p
    return len([add(into, q) for i in range(1)])

fn in_box(into: list<Box>, p) -> int:
    return len([1 for i in range(1) if wrap(into, p) > 0])

fn run():
    let kept = [mk(0.0)]
    let boxes = [Box(t=mk(0.0))]
    let xs = [mk(1.0), mk(2.0), mk(3.0)]
    let n = in_condition(kept, xs[0]) + in_element(kept, xs[1]) + in_box(boxes, xs[2])
    xs[0] = mk(0.5)
    xs[1] = mk(0.5)
    xs[2] = mk(0.5)
    let w = churn()
    let ys = [mk(5.0), mk(6.0), mk(7.0)]
    print(total(kept[1]))
    print(total(kept[2]))
    print(total(boxes[1].t))
    print(total(ys[0]) + total(ys[1]) + total(ys[2]))

run()
"#,
        "64\n128\n192\n1152",
    );
}

/// The index of an assignment target and a callee that is itself a call run
/// like any other expression.
#[test]
fn a_call_in_a_target_or_a_callee_keeps_its_argument() {
    prints(
        r#"fn add(into: list<Tensor>, p) -> int:
    into.append(p)
    return 0

fn ident(x: int) -> int:
    return x

fn pick(into: list<Tensor>, p) -> (int) -> int:
    into.append(p)
    return ident

fn in_target(into: list<Tensor>, p) -> float:
    let t = [0.0]
    t[add(into, p)] = 1.0
    return t[0]

fn in_callee(into: list<Tensor>, p) -> int:
    return pick(into, p)(1)

fn run():
    let kept = [mk(0.0)]
    let xs = [mk(1.0), mk(2.0)]
    let a = in_target(kept, xs[0])
    let b = in_callee(kept, xs[1])
    xs[0] = mk(0.5)
    xs[1] = mk(0.5)
    let w = churn()
    let ys = [mk(5.0), mk(6.0), mk(7.0)]
    print(total(kept[1]))
    print(total(kept[2]))
    print(total(ys[0]) + total(ys[1]) + total(ys[2]))

run()
"#,
        "64\n128\n1152",
    );
}

/// A parameter assigned another one holds that one's value, and a value may
/// reach a store through any number of assignments.
#[test]
fn an_argument_stored_under_another_name_outlives_its_slot() {
    let n = 14;
    let mut chain = "fn chain(into: list<Tensor>, z, p):\n".to_string();
    for i in 1..=n {
        chain += &format!("    let a{i} = z\n");
    }
    chain += &format!(
        "    for i in range(20):\n        if i == 19:\n            into.append(a{n})\n"
    );
    for i in (2..=n).rev() {
        chain += &format!("        a{i} = a{}\n", i - 1);
    }
    chain += "        a1 = p\n";
    let body = r#"
fn reassigned(into: list<Tensor>, a, b):
    a = b
    into.append(a)

fn run():
    let kept = [mk(0.0)]
    let xs = [mk(1.0), mk(2.0)]
    let z = mk(9.0)
    reassigned(kept, z, xs[0])
    chain(kept, z, xs[1])
    xs[0] = mk(0.5)
    xs[1] = mk(0.5)
    let w = churn()
    let ys = [mk(5.0), mk(6.0), mk(7.0)]
    print(total(kept[1]))
    print(total(kept[2]))
    print(total(ys[0]) + total(ys[1]) + total(ys[2]))

run()
"#;
    prints(&format!("{chain}{body}"), "64\n128\n1152");
}

/// A tensor that only picks an element out, or filters one, in a
/// comprehension is not put into the list, so a temporary passed for it is
/// freed with the statement.
#[cfg(target_os = "linux")]
#[test]
fn a_temporary_only_indexed_with_in_a_comprehension_is_freed() {
    // 8 MB a call: 200 of them do not fit in the limit unless each is freed.
    let source = r#"fn pick(table: Tensor, ids: Tensor) -> float:
    let got = [table[ids.shape[0] - 1000000].sum().item() for i in range(1)]
    return got[0]

fn count(ids: Tensor) -> int:
    return len([[1 for j in range(2) if j < ids.shape[0]] for i in range(1)])

fn run():
    let total = 0.0
    let table = ones([3, 2])
    for i in range(200):
        total += pick(table, ones([1000000]))
        total += float(count(ones([1000000])))
    print(total)

run()
"#;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    let built = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "main.nsl", "-o", "prog"])
        .current_dir(dir.path())
        .env(
            "NSL_STDLIB_PATH",
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"),
        )
        .output()
        .unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let out = Command::new("sh")
        .args(["-c", "ulimit -v 200000; exec ./prog"])
        .current_dir(dir.path())
        .env("MALLOC_ARENA_MAX", "1")
        .env("NSL_CPU_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success() && out.stdout.trim_ascii_end() == b"600",
        "{:?}\n{}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A function declared in a body is not the builtin it is named like.
#[test]
fn a_nested_function_named_like_a_builtin_keeps_its_argument() {
    prints(
        r#"fn keep(into: list<Tensor>, p: Tensor):
    fn mean(h: list<Tensor>, x: Tensor):
        h.append(x)
    mean(into, p)

fn run():
    let held: list<Tensor> = []
    let xs = [mk(3.0)]
    keep(held, xs[0])
    xs[0] = mk(0.5)
    let w = churn()
    keep(held, mk(1.0) * 4.0)
    let z = churn()
    print(total(held[0]))
    print(total(held[1]))

run()
"#,
        "192\n256",
    );
}

/// A parameter of unknown type takes no reference where it is stored unless
/// the store takes one, and the caller releases the temporary it passed; so
/// does the statement that computed a value of unknown type.
#[test]
fn a_stored_value_of_unknown_type_is_held() {
    prints(
        r#"fn add(into: list<Tensor>, x):
    into.append(x)

fn alias(into: list<Tensor>, p):
    let q = p
    into.append(q)

fn at(into: list<Tensor>, p):
    into[0] = p

fn keyed(into: dict<str, Tensor>, p):
    into["k"] = p

fn inner(into: list<list<Tensor>>, p):
    into.append([p])

fn computed(into: list<Tensor>, t):
    into.append(t * 2.0)

struct S:
    t: Tensor

fn wrapped(into: list<S>, t):
    into.append(S(t * 3.0))

model M:
    w: Tensor = zeros([1])

    fn keep(self, into: list<Tensor>, x):
        into.append(x)

fn run():
    let a: list<Tensor> = []
    add(a, mk(1.0) * 3.0)
    alias(a, mk(1.0) * 4.0)
    computed(a, mk(1.0))
    let m = M()
    m.keep(a, mk(1.0) * 6.0)
    let b = [mk(0.0)]
    at(b, mk(1.0) * 5.0)
    let d = {"k": mk(0.0)}
    keyed(d, mk(1.0) * 7.0)
    let c: list<S> = []
    wrapped(c, mk(1.0))
    let e: list<list<Tensor>> = []
    inner(e, mk(1.0) * 8.0)
    let w = churn()
    print(total(a[0]))
    print(total(a[1]))
    print(total(a[2]))
    print(total(a[3]))
    print(total(b[0]))
    print(total(d["k"]))
    print(total(c[0].t))
    print(total(e[0][0]))

run()
"#,
        "192\n256\n128\n384\n320\n448\n192\n512",
    );
}

/// A closure takes a reference to a tensor it captures under a name whose
/// type is not known, as to one whose type is.
#[test]
fn a_closure_holds_a_captured_tensor_of_unknown_type() {
    prints(
        r#"fn reader(p) -> () -> float:
    return || total(p)

fn through(p) -> () -> float:
    let q = p
    return || total(q)

model M:
    h: Tensor = zeros([64])

    fn put(self, x: Tensor):
        self.h = x * 1.0

fn run():
    let x = mk(1.0)
    let f = reader(x.to(f64))
    let m = M()
    m.put(mk(2.0))
    let g = through(m.h)
    m.put(mk(0.5))
    let w = churn()
    let ys = [mk(5.0).to(f64), mk(6.0).to(f64), mk(7.0).to(f64)]
    let zs = [mk(5.0), mk(6.0), mk(7.0)]
    print(f())
    print(g())
    print(total(ys[0]) + total(zs[0]))

run()
"#,
        "64\n128\n640",
    );
}

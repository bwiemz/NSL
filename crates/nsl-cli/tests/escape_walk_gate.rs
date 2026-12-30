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
    prints_with(&[], body, expected);
}

/// [`prints`], with other modules next to the program.
#[track_caller]
fn prints_with(modules: &[(&str, &str)], body: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in modules {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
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

/// Build `source` and run it where 200 MB is all the memory there is.
#[cfg(target_os = "linux")]
#[track_caller]
fn prints_in_little_memory(source: &str, expected: &str) {
    prints_in_little_memory_with(&[], source, expected);
}

/// [`prints_in_little_memory`], with other modules next to the program.
#[cfg(target_os = "linux")]
#[track_caller]
fn prints_in_little_memory_with(modules: &[(&str, &str)], source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in modules {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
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
        out.status.success() && out.stdout.trim_ascii_end() == expected.as_bytes(),
        "{:?}\n{}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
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
    prints_in_little_memory(source, "600");
}

/// A function defined in another and named like a builtin is the one called,
/// and is judged by what its body does with what it is given.
#[test]
fn a_nested_function_named_like_a_builtin_keeps_its_argument() {
    prints(
        r#"fn keep(into: list<Tensor>, p: Tensor):
    fn mean(h: list<Tensor>, x: Tensor):
        h.append(x)
    mean(into, p)

fn keep_alias(into: list<Tensor>, p: Tensor):
    fn mean(h: list<Tensor>, x):
        let q = x
        h.append(q)
    mean(into, p)

fn keep_looped(into: list<Tensor>, p: Tensor):
    fn mean(h: list<Tensor>, x):
        for q in [x]:
            h.append(q)
    mean(into, p)

fn store(into: list<Tensor>, x):
    into.append(x)

fn keep_handed_on(into: list<Tensor>, p: Tensor):
    fn mean(h: list<Tensor>, x: Tensor):
        store(h, x)
    mean(into, p)

fn keep_after_recursing(into: list<Tensor>, p: Tensor):
    fn mean(h: list<Tensor>, x, n: int):
        if n > 0:
            mean(h, x, n - 1)
        else:
            store(h, x)
    mean(into, p, 2)

fn keep_in_a_closure(into: list<() -> float>, p: Tensor):
    fn mean(x) -> () -> float:
        return || total(x)
    into.append(mean(p))

fn run():
    let held: list<Tensor> = []
    let calls: list<() -> float> = []
    let xs = [mk(3.0), mk(3.0), mk(3.0), mk(3.0), mk(3.0), mk(3.0)]
    let also = xs
    keep(held, xs[0])
    keep_alias(held, xs[1])
    keep_looped(held, xs[2])
    keep_in_a_closure(calls, xs[3])
    keep_handed_on(held, xs[4])
    keep_after_recursing(held, xs[5])
    for i in range(6):
        xs[i] = mk(0.5)
    let w = churn()
    for t in held:
        print(total(t))
    print(calls[0]())

run()
"#,
        "192\n192\n192\n192\n192\n192",
    );
}

/// `l.step(x)` calls the module function, not the method `step` some model has.
#[test]
fn a_module_function_is_not_judged_as_a_method_of_its_name() {
    prints_with(
        &[
            (
                "lib.nsl",
                "fn step(into: list<Tensor>, p):\n    into.append(p)\n",
            ),
            (
                "outer.nsl",
                "import lib as l\n\nfn relay(held: list<Tensor>, p: Tensor):\n    l.step(held, p)\n",
            ),
        ],
        r#"from outer import relay

model Reader:
    fn step(self, held: list<Tensor>, x: Tensor) -> Tensor:
        return x * 2.0

fn go(held: list<Tensor>, p: Tensor):
    relay(held, p)

fn run():
    let held: list<Tensor> = []
    let xs = [mk(3.0)]
    let also = xs
    go(held, xs[0])
    xs[0] = mk(0.5)
    let w = churn()
    print(total(held[0]))

run()
"#,
        "192",
    );
}

/// An imported model with a decorator has a method that stores; a call of that
/// name on an untyped value is not another model's method, which only reads.
#[test]
fn a_decorated_imported_model_keeps_what_its_method_stores() {
    prints_with(
        &[(
            "lib.nsl",
            "@deterministic\nmodel Keeper:\n    fn step(self, held: list<Tensor>, x):\n        \
             held.append(x)\n\nfn relay(held: list<Tensor>, p: Tensor):\n    \
             let k = Keeper()\n    k.step(held, p)\n",
        )],
        r#"from lib import relay

model Reader:
    fn step(self, held: list<Tensor>, x: Tensor) -> Tensor:
        return x * 2.0

fn go(held: list<Tensor>, p: Tensor):
    relay(held, p)

fn run():
    let held: list<Tensor> = []
    let xs = [mk(3.0)]
    let also = xs
    go(held, xs[0])
    xs[0] = mk(0.5)
    let w = churn()
    print(total(held[0]))

run()
"#,
        "192",
    );
}

/// One that only reads what it is given keeps nothing, so a temporary passed
/// through to it is freed as one passed to the builtin was.
#[cfg(target_os = "linux")]
#[test]
fn a_nested_function_named_like_a_builtin_that_only_reads_keeps_nothing() {
    // 8 MB a call: 200 of them do not fit in the limit unless each is freed.
    prints_in_little_memory(
        r#"fn f(x: Tensor) -> float:
    fn mean(y: Tensor) -> float:
        return y.sum().item()
    return mean(x)

fn run():
    let total = 0.0
    for i in range(200):
        total += f(ones([1000000]))
    print(total)

run()
"#,
        "200000000",
    );
}

/// `.to()` to the dtype a tensor has, `.T` of a vector, `half_to_f32` and
/// `cast_like` hand the tensor itself back, and a list that takes the result
/// holds no reference of its own. A slot passed to such a callee is kept.
#[test]
fn a_result_that_is_the_argument_itself_keeps_its_slot() {
    prints(
        r#"fn by_to(into: list<Tensor>, p):
    into.append(p.to(f32))

fn by_transpose(into: list<Tensor>, p: Tensor):
    into.append(p.T)

fn by_half(into: list<Tensor>, p):
    into.append(half_to_f32(p))

fn by_like(into: list<Tensor>, p):
    into.append(cast_like(p, p))

fn same(p: Tensor) -> Tensor:
    let q = p.to(f32)
    return q

fn keep(into: list<Tensor>, p):
    into.append(p)

fn returned(xs: list<Tensor>, into: list<Tensor>):
    let t = same(xs[4])
    keep(into, t)

fn halved(xs: list<Tensor>, into: list<Tensor>):
    keep(into, half_to_f32(xs[5]))

fn named(xs: list<Tensor>, into: list<Tensor>):
    let a = xs[1]
    by_transpose(into, a)

fn run():
    let kept = [mk(0.0)]
    let xs = [mk(1.0), mk(2.0), mk(3.0), mk(4.0), mk(5.0), mk(6.0)]
    by_to(kept, xs[0])
    named(xs, kept)
    by_half(kept, xs[2])
    by_like(kept, xs[3])
    returned(xs, kept)
    halved(xs, kept)
    for i in range(6):
        xs[i] = mk(0.5)
    let w = churn()
    for i in range(1, 7):
        print(total(kept[i]))

run()
"#,
        "64\n128\n192\n256\n320\n384",
    );
}

/// A temporary is judged by the rules it always was. The stricter ones a list
/// slot is released by would keep each of these: a method name a decorated
/// imported model also has, a module function a model's method shares its name
/// with, and a comprehension over a name that may alias the parameter.
#[cfg(target_os = "linux")]
#[test]
fn a_temporary_is_not_judged_by_the_rules_for_a_slot() {
    // 4 MB a temporary: any one of the three, kept 100 times, does not fit.
    prints_in_little_memory_with(
        &[
            (
                "frozen.nsl",
                "@deterministic\nmodel Frozen:\n    fn forward(self, x: Tensor) -> Tensor:\n        \
                 return x * 2.0\n",
            ),
            ("lib.nsl", "fn norm(x: Tensor) -> float:\n    return sum(x).item()\n"),
            (
                "outer.nsl",
                "import lib as l\n\nfn relay(p) -> float:\n    return l.norm(p)\n\n\
                 fn score(m, x: Tensor) -> float:\n    return sum(m.forward(x)).item()\n",
            ),
        ],
        r#"from frozen import Frozen
from outer import relay, score

model Head:
    w: Tensor = ones([1000000])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

    fn norm(self, x: Tensor) -> float:
        return sum(x).item()

fn aliased(x: Tensor) -> float:
    let y = x.reshape([1000, 1000])
    let got = [sum(y[i]).item() for i in range(2)]
    return got[0]

fn run():
    let m = Head()
    let total = 0.0
    for i in range(100):
        total += score(m, ones([1000000]))
        total += relay(ones([1000000]))
        total += aliased(ones([1000000]))
    print(total)

run()
"#,
        "200100000",
    );
}

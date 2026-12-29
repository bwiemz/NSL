//! A call through a function value releases its temporaries when the
//! statement ends, so whatever the callee keeps of them it must hold a
//! reference to itself: lambdas, nested functions, and named functions used
//! as values.

use std::process::Command;

/// The lines `source` prints, after a `churn()` it can call to reuse freed
/// memory.
fn assert_prints(source: &str, tag: &str, expected: &[&str]) {
    assert_prints_with(&[], source, tag, expected);
}

/// [`assert_prints`] for a program that imports `modules`.
fn assert_prints_with(modules: &[(&str, &str)], source: &str, tag: &str, expected: &[&str]) {
    let source = format!(
        "fn churn() -> float:\n    let acc = 0.0\n    for i in range(20):\n        let z = ones([2]) * 36.0\n        acc = acc + z.sum().item()\n    return acc\n\n{source}"
    );
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    for (name, module) in modules {
        std::fs::write(dir.path().join(name), module).unwrap();
    }
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "--deterministic", "main.nsl"])
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .env("MALLOC_PERTURB_", "165")
        .output()
        .expect("spawn nsl run");
    assert!(
        out.status.success(),
        "[{tag}] run failed ({:?}):\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| *l != "1440").collect();
    assert_eq!(lines, expected, "[{tag}]");
}

const THREE: &str = "tensor([3.0, 3.0])";

/// The value `ys`, made by `make` from a temporary, read after the temporary's
/// memory is reused.
fn holds(make: &str, read: &str, tag: &str) {
    let source = format!(
        "fn run():\n{make}    print(churn())\n    print({read})\n\nrun()\n"
    );
    assert_prints(&source, tag, &[THREE]);
}

/// Build `source` and run it with `limit` KB of address space, expecting it
/// to print `done` last.
#[cfg(target_os = "linux")]
fn assert_runs_within(source: &str, limit: u32) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    let built = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "main.nsl", "-o", "prog"])
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl build");
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let out = Command::new("sh")
        .arg("-c")
        .arg(format!("ulimit -v {limit}; exec ./prog"))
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
fn a_lambda_holds_what_it_puts_in_a_container() {
    let call = "    let y = f(ones([2]) * 3.0)\n";
    for (lambda, read) in [
        ("|x: Tensor| [x]", "y[0]"),
        ("|x: Tensor| {\"k\": x}", "y[\"k\"]"),
        ("|x: Tensor| [x * 1.0, x]", "y[1]"),
    ] {
        holds(&format!("    let f = {lambda}\n{call}"), read, lambda);
    }
    holds(
        "    let f = |x: Tensor| [x]\n    let g = |x: Tensor| f(x)\n    let y = g(ones([2]) * 3.0)\n",
        "y[0]",
        "a lambda calling another",
    );
}

#[test]
fn a_struct_built_by_a_lambda_holds_its_field() {
    let source = "struct B:\n    t: Tensor\n\nfn run():\n    let f = |x: Tensor| B(x)\n    let y = f(ones([2]) * 3.0)\n    print(churn())\n    print(y.t)\n\nrun()\n";
    assert_prints(source, "struct", &[THREE]);
}

#[test]
fn a_function_held_in_a_field_holds_what_it_returns() {
    let source = "struct H:\n    step: (Tensor) -> List<Tensor>\n\nfn go(h: H, p: Tensor) -> List<Tensor>:\n    return h.step(p)\n\nfn run():\n    let h = H(|x: Tensor| [x])\n    let y = go(h, ones([2]) * 3.0)\n    print(churn())\n    print(y[0])\n\nrun()\n";
    assert_prints(source, "field", &[THREE]);
}

#[test]
fn a_nested_function_holds_what_it_returns() {
    let nested = "    fn wrap(x: Tensor) -> List<Tensor>:\n        return [x]\n";
    holds(
        &format!("{nested}    let y = wrap(ones([2]) * 3.0)\n"),
        "y[0]",
        "direct",
    );
    holds(
        &format!("{nested}    let f = wrap\n    let y = f(ones([2]) * 3.0)\n"),
        "y[0]",
        "as a value",
    );
}

#[test]
fn a_named_function_used_as_a_value_holds_what_it_returns() {
    let source = "fn wrap(x: Tensor) -> List<Tensor>:\n    return [x]\n\nfn pair(x: Tensor, c: int) -> List<Tensor>:\n    match c:\n        case 0:\n            return [x]\n        case _:\n            return [x, x]\n\nfn go(f: (Tensor) -> List<Tensor>, p: Tensor) -> List<Tensor>:\n    return f(p)\n\nfn run():\n    let f = wrap\n    let a = f(ones([2]) * 3.0)\n    let g = pair\n    let b = g(ones([2]) * 3.0, 1)\n    let c = go(wrap, ones([2]) * 3.0)\n    print(churn())\n    print(a[0])\n    print(b[1])\n    print(c[0])\n\nrun()\n";
    assert_prints(source, "named", &[THREE, THREE, THREE]);
}

#[test]
fn a_method_of_the_same_name_does_not_stand_in_for_a_field() {
    // `h.step` is the field's function, which keeps `p`, not `Other.step`,
    // which does not.
    let source = "struct H:\n    step: (Tensor) -> List<Tensor>\n\nmodel Other:\n    w: Tensor = ones([2])\n    fn step(self, x: Tensor) -> int:\n        return 1\n\nfn go(h: H, p: Tensor) -> List<Tensor>:\n    return h.step(p)\n\nfn run():\n    let h = H(|x: Tensor| [x])\n    let y = go(h, ones([2]) * 3.0)\n    print(churn())\n    print(y[0])\n\nrun()\n";
    assert_prints(source, "same name", &[THREE]);
}

#[test]
fn what_a_lambda_passes_to_a_keeper_or_comprehends_is_held() {
    let call = "    let y = f(ones([2]) * 3.0)\n";
    holds(
        &format!("    let f = |x: Tensor| [x for i in range(2)]\n{call}"),
        "y[1]",
        "comprehension",
    );
    holds(
        &format!("    let f = |x: Tensor| [x if true else x * 2.0]\n{call}"),
        "y[0]",
        "inline if",
    );
    let source = "fn wrap(x: Tensor) -> List<Tensor>:\n    return [x]\n\nfn run():\n    let f = |x: Tensor| wrap(x)\n    let y = f(ones([2]) * 3.0)\n    print(churn())\n    print(y[0])\n\nrun()\n";
    assert_prints(source, "keeper", &[THREE]);
}

#[test]
fn an_untyped_lambda_holds_what_it_puts_in_a_container() {
    // Nothing in the lambda says `x` is a tensor.
    let source = "fn show(t: Tensor):\n    print(t)\n\nfn run():\n    let f = |x| [x]\n    let y = f(ones([2]) * 3.0)\n    print(churn())\n    show(y[0])\n\nrun()\n";
    assert_prints(source, "untyped", &[THREE]);
}

#[test]
fn an_imported_function_used_as_a_value_holds_what_it_returns() {
    let source = "from helpers import wrap\n\nfn run():\n    let f = wrap\n    let y = f(ones([2]) * 3.0)\n    print(churn())\n    print(y[0])\n\nrun()\n";
    assert_prints_with(
        &[("helpers.nsl", "fn wrap(x: Tensor) -> List<Tensor>:\n    return [x]\n")],
        source,
        "imported",
        &[THREE],
    );
}

#[test]
fn a_nested_function_that_calls_itself_holds_what_it_returns() {
    let source = "fn rec(x: Tensor, n: int) -> List<Tensor>:\n    fn go(y: Tensor, k: int) -> List<Tensor>:\n        if k == 0:\n            return [y]\n        return go(y * 2.0, k - 1)\n    return go(x, n)\n\nfn run():\n    let y = rec(ones([2]), 3)\n    print(churn())\n    print(y[0])\n\nrun()\n";
    assert_prints(source, "recursion", &["tensor([8.0, 8.0])"]);
}

#[test]
fn a_captured_tensor_in_a_kept_result_outlives_the_closure() {
    let source = "fn run():\n    let out: List<List<Tensor>> = []\n    for i in range(2):\n        let w = ones([2]) * 3.0\n        let f = |k: int| [w]\n        out.append(f(0))\n    for i in range(2):\n        let t = ones([2]) * 3.0\n        out.append(map(|k: int| [t], [1])[0])\n    print(churn())\n    for l in out:\n        print(l[0])\n\nrun()\n";
    assert_prints(source, "captured", &[THREE, THREE, THREE, THREE]);
}

#[test]
fn map_holds_the_elements_its_function_keeps() {
    let source = "fn wrap(x: Tensor) -> List<Tensor>:\n    return [x]\n\nfn lists() -> List<List<Tensor>>:\n    let xs = [ones([2]) * 3.0]\n    return map(wrap, xs)\n\nfn run():\n    let a = lists()\n    let b = map(|x: Tensor| [x], [ones([2]) * 3.0])\n    print(churn())\n    print(a[0][0])\n    print(b[0][0])\n\nrun()\n";
    assert_prints(source, "map", &[THREE, THREE]);
}

/// What a result only holds while its argument's name lives needs no
/// reference, so a loop keeps one batch at a time, as with a direct call.
#[cfg(target_os = "linux")]
#[test]
fn a_call_through_a_value_keeps_no_more_than_a_direct_call() {
    // 4 MB a batch: 200 of them do not fit in the limit unless each is freed.
    let source = "fn wrap(x: Tensor) -> List<Tensor>:\n    return [x]\n\nfn run():\n    let f = wrap\n    let g = |x: Tensor| [x]\n    let h = |x| {\"x\": x}\n    fn nested(x: Tensor) -> List<Tensor>:\n        return [x]\n    let acc = 0.0\n    for i in range(200):\n        let batch = ones([1000000])\n        let a = f(batch)\n        let b = g(batch)\n        let c = h(batch)\n        let d = nested(batch)\n        let e = map(wrap, [batch])\n        acc = acc + a[0].sum().item() + b[0].sum().item() + d[0].sum().item()\n    print(\"done\")\n\nrun()\n";
    assert_runs_within(source, 200_000);
}

#[test]
fn an_untyped_inline_if_takes_its_reference_in_the_lambda() {
    let source = "fn show(t: Tensor):\n    print(t)\n\nfn run():\n    let f = |x| [x if true else x]\n    let y = f(ones([2]) * 3.0)\n    print(churn())\n    show(y[0])\n\nrun()\n";
    assert_prints(source, "untyped if", &[THREE]);
}

#[test]
fn a_field_function_is_not_taken_for_a_method_of_its_name() {
    let source = "struct H:\n    step: (Tensor) -> Dict<str, Tensor>\n\nmodel Other:\n    w: Tensor = ones([2])\n    fn step(self, x: Tensor) -> int:\n        return 1\n\nfn go(h: H, p: Tensor) -> Dict<str, Tensor>:\n    return h.step(p)\n\nfn run():\n    let h = H(|x: Tensor| {\"k\": x})\n    let y = go(h, ones([2]) * 3.0)\n    print(churn())\n    print(y[\"k\"])\n\nrun()\n";
    assert_prints(source, "field dict", &[THREE]);
}

#[test]
fn a_closure_that_dies_first_leaves_what_its_result_captured() {
    // Made for one call, rebound, or given to `map` and dropped.
    let source = "fn mk(v: float) -> (int) -> List<Tensor>:\n    let t: Tensor = full([2], v)\n    return |k: int| [t]\n\nfn run():\n    let once = mk(3.0)(0)\n    let g = mk(3.0)\n    let rebound = g(0)\n    g = mk(4.0)\n    let t: Tensor = full([2], 3.0)\n    let inline = (|k: int| [t])(0)\n    t = zeros([2])\n    let mapped = map(mk(3.0), [1, 2])\n    print(churn())\n    print(once[0])\n    print(rebound[0])\n    print(inline[0])\n    print(mapped[1][0])\n\nrun()\n";
    assert_prints(source, "dying closures", &[THREE, THREE, THREE, THREE]);
}

#[test]
fn a_field_initializer_and_a_swapping_recursion_hold_what_they_are_given() {
    let source = "fn wrap(x: Tensor) -> List<Tensor>:\n    return [x]\n\nmodel M(x: Tensor, f: (Tensor) -> List<Tensor>):\n    items: List<Tensor> = f(x)\n\nfn run():\n    let m = M(ones([2]) * 3.0, wrap)\n    fn go(a: Tensor, b: Tensor, k: int) -> List<Tensor>:\n        if k == 0:\n            return [a]\n        return go(b, a, k - 1)\n    let r = go(ones([2]) * 4.0, ones([2]) * 3.0, 1)\n    print(churn())\n    print(m.items[0])\n    print(r[0])\n\nrun()\n";
    assert_prints(source, "fields and recursion", &[THREE, THREE]);
}

#[test]
fn a_tuple_the_result_holds_keeps_its_untyped_parts() {
    let source = "fn show(t: Tensor):\n    print(t)\n\nfn id(p: (Tensor, int)) -> (Tensor, int):\n    return p\n\nfn run():\n    let pair = |a| (a, 1)\n    let second = |t| (1.0, t)[1]\n    let listed = |t| [(t, 1)]\n    let through = |t| id((t, 1))\n    let p = pair(ones([2]) * 3.0)\n    let q = second(ones([2]) * 3.0)\n    let l = listed(ones([2]) * 3.0)\n    let i = through(ones([2]) * 3.0)\n    print(churn())\n    let (a, n) = p\n    let (b, m) = l[0]\n    let (c, k) = i\n    show(a)\n    show(q)\n    show(b)\n    show(c)\n\nrun()\n";
    assert_prints(source, "tuples", &[THREE, THREE, THREE, THREE]);
}

/// A tuple or closure used up inside the body reaches no result, so nothing
/// takes a reference the caller's temporary would never give back.
#[cfg(target_os = "linux")]
#[test]
fn what_a_function_value_only_reads_is_freed_with_the_call() {
    let source = "fn mse(p: (Tensor, Tensor)) -> float:\n    let (a, b) = p\n    return (a - b).sum().item()\n\nfn addp(p: (Tensor, Tensor)) -> Tensor:\n    let (a, b) = p\n    return a + b\n\nfn use(t: Tensor, k: int) -> int:\n    return k\n\nfn run():\n    let loss = |a, b| mse((a, b))\n    let add = |a, b| addp((a, b))\n    let item = |t| (t.sum().item(), t)[0]\n    let count = |t| len(map(|k: int| use(t, k), [1, 2]))\n    let x = ones([1000000])\n    let total = 0.0\n    for i in range(200):\n        total = total + loss(x * 2.0, x * 1.0) + add(x * 2.0, x * 1.0).sum().item()\n        total = total + item(x * 2.0) + float(count(x * 2.0))\n    print(\"done\")\n\nrun()\n";
    assert_runs_within(source, 200_000);
}

/// `d[k]` of a dict of tensors copies the value and the statement releases the
/// copy, so a function value that keeps it needs a reference, as of any
/// temporary.
#[test]
fn a_dict_read_given_to_a_function_value_is_held() {
    let source = r#"fn wrap(x: Tensor) -> List<Tensor>:
    return [x]

struct H:
    step: (Tensor) -> List<Tensor>

struct B:
    t: Tensor

fn run():
    let d = {"a": ones([2]) * 3.0}
    let f = |x: Tensor| [x]
    let g = |x: Tensor| {"k": x}
    let made = |x: Tensor| B(t=x)
    let h = H(wrap)
    fn nested(x: Tensor) -> List<Tensor>:
        return [x]
    let a = f(d["a"])
    let b = g((d["a"]))
    let c = d["a"] |> f
    let e = made(d["a"])
    let i = h.step(d["a"])
    let j = nested(d["a"])
    let l = f(d["a"].to(f64))
    print(churn())
    print(a[0])
    print(b["k"])
    print(c[0])
    print(e.t)
    print(i[0])
    print(j[0])
    print(l[0])

run()
let top = {"a": ones([2]) * 3.0}
let keep = |x: Tensor| [x]
let kept = keep(top["a"])
print(churn())
print(kept[0])
"#;
    assert_prints(source, "dict read", &[THREE; 8]);
}

/// `d.k` copies the value of a dict of tensors as `d["k"]` does.
#[test]
fn a_dict_member_read_given_to_a_function_value_is_held() {
    let source = r#"fn wrap(x: Tensor) -> List<Tensor>:
    return [x]

struct H:
    step: (Tensor) -> List<Tensor>

struct B:
    t: Tensor

fn run():
    let d = {"a": ones([2]) * 3.0}
    let ds = [{"a": ones([2]) * 3.0}]
    let f = |x: Tensor| [x]
    let g = |x: Tensor| {"k": x}
    let made = |x: Tensor| B(t=x)
    let h = H(wrap)
    let fs = [wrap]
    let named = wrap
    fn nested(x: Tensor) -> List<Tensor>:
        return [x]
    let a = f(d.a)
    let b = g((d.a))
    let c = d.a |> f
    let e = made(d.a)
    let i = h.step(d.a)
    let j = nested(d.a)
    let l = f(d.a.to(f64))
    let m = named(d.a)
    let n = fs[0](ds[0].a)
    let o = [f(d.a) for k in range(2)]
    d["a"] = ones([2]) * 4.0
    print(churn())
    print(a[0])
    print(b["k"])
    print(c[0])
    print(e.t)
    print(i[0])
    print(j[0])
    print(l[0])
    print(m[0])
    print(n[0])
    print(o[1][0])

run()
"#;
    assert_prints(source, "dict member read", &[THREE; 10]);
}

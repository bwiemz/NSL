//! A local list of tensors is freed together with its tensors. Such a list
//! takes a reference to every value stored in it, and only one whose elements
//! nothing else can reach without a reference of its own is released.
//!
//! Releasing too much is the worse failure, so most of this file is programs
//! that keep an element after its list is rebound or its function returns. They
//! run with `MALLOC_PERTURB_`, under which freed memory is overwritten at once,
//! and the runtime aborts on a tensor it has already freed.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the values are released.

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

/// Tape AD and source AD.
const BOTH_AD: [&[&str]; 2] = [&[], &["--source-ad"]];

#[track_caller]
fn prints_with(flags: &[&str], source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let mut args = vec!["run"];
    args.extend(flags);
    let out = nsl(dir.path(), source, &args);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{flags:?}: {:?}\n{stdout}\n{}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        stdout.trim_end(),
        expected.trim_end(),
        "{flags:?} program:\n{source}"
    );
}

/// Allocates and drops tensors, so that freed memory is handed out again
/// before a value that should still be alive is read.
const CHURN: &str = r#"fn churn() -> float:
    let t = 0.0
    for i in range(20):
        let a = ones([4]) * 9.0
        t = t + a.sum().item()
    return t

"#;

/// Run `body` after `churn` and compare what it prints.
#[track_caller]
fn prints_after_churn(body: &str, expected: &str) {
    prints_with(&[], &format!("{CHURN}{body}"), expected);
}

/// `let a = xs[0]`, `last = v`: the list hands out an address, so it is left alone.
#[test]
fn an_element_bound_to_a_name_keeps_its_list_alive() {
    // let elem
    prints_after_churn(
        r#"fn f() -> Tensor:
    let xs = [ones([2]) * 3.0]
    let a = xs[0]
    xs = [ones([2]) * 7.0]
    print(churn())
    print(a)
    return a

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
tensor([3.0, 3.0])"#,
    );
    // assign loop var
    prints_after_churn(
        r#"fn f() -> Tensor:
    let last = ones([2])
    let xs = [ones([2]) * 3.0, ones([2]) * 4.0]
    for v in xs:
        last = v
    xs = [ones([2]) * 7.0]
    print(churn())
    print(last)
    return last

print(f())
"#,
        r#"720
tensor([4.0, 4.0])
tensor([4.0, 4.0])"#,
    );
    // v2 comp var outer: the comprehension's `v` is its own, so the outer
    // one still holds its fives, not the list's last element
    prints_after_churn(
        r#"fn f() -> float:
    let v = ones([2]) * 5.0
    let xs = [ones([2]) * 3.0]
    let ys = [v * 1.0 for v in xs]
    xs = [ones([2]) * 7.0]
    print(churn())
    print(v)
    return 0.0

print(f())
"#,
        r#"720
tensor([5.0, 5.0])
0"#,
    );
}

/// `return xs[0]`, `return [xs[0]]`, `P(t=v)`, and views of an element.
#[test]
fn an_element_returned_or_built_into_something_survives() {
    // return elem
    prints_after_churn(
        r#"fn f() -> Tensor:
    let xs = [ones([2]) * 3.0]
    return xs[0]

let a = f()
print(churn())
print(a)
"#,
        r#"720
tensor([3.0, 3.0])"#,
    );
    // return list of elem
    prints_after_churn(
        r#"fn f() -> List<Tensor>:
    let xs = [ones([2]) * 3.0]
    return [xs[0]]

let a = f()
print(churn())
print(a[0])
"#,
        r#"720
tensor([3.0, 3.0])"#,
    );
    // struct of elem
    prints_after_churn(
        r#"struct P:
    t: Tensor

fn f() -> P:
    let xs = [ones([2]) * 3.0]
    for v in xs:
        return P(t=v)
    return P(t=ones([2]))

let p = f()
print(churn())
print(p.t)
"#,
        r#"720
tensor([3.0, 3.0])"#,
    );
    // struct of index
    prints_after_churn(
        r#"struct P:
    t: Tensor

fn f() -> P:
    let xs = [ones([2]) * 3.0]
    let p = P(t=xs[0])
    xs = [ones([2]) * 7.0]
    print(churn())
    print(p.t)
    return p

print(f().t)
"#,
        r#"720
tensor([3.0, 3.0])
tensor([3.0, 3.0])"#,
    );
    // views outlive
    prints_after_churn(
        r#"fn f() -> Tensor:
    let xs = [ones([2, 3]) * 3.0]
    let a = xs[0].reshape([3, 2])
    let b = xs[0].transpose(0, 1)
    let d = xs[0].contiguous()
    let e = xs[0].to(f64)
    let g = xs[0].clone()
    let h = xs[0].unsqueeze(0)
    let k = xs[0].expand([2, 3])
    let sl = xs[0].slice(0, 0, 1)
    let se = xs[0].select(0, 1)
    xs = [ones([2, 3]) * 7.0]
    print(churn())
    print(a)
    print(b)
    print(d)
    print(e)
    print(g)
    print(h)
    print(k)
    print(sl)
    print(se)
    return a

print(f())
"#,
        r#"720
tensor([[3.0, 3.0], [3.0, 3.0], [3.0, 3.0]])
tensor([[3.0, 3.0], [3.0, 3.0], [3.0, 3.0]])
tensor([[3.0, 3.0, 3.0], [3.0, 3.0, 3.0]])
tensor([[3.0, 3.0, 3.0], [3.0, 3.0, 3.0]])
tensor([[3.0, 3.0, 3.0], [3.0, 3.0, 3.0]])
tensor([[[3.0, 3.0, 3.0], [3.0, 3.0, 3.0]]])
tensor([[3.0, 3.0, 3.0], [3.0, 3.0, 3.0]])
tensor([[3.0, 3.0, 3.0]])
tensor([3.0, 3.0, 3.0])
tensor([[3.0, 3.0], [3.0, 3.0], [3.0, 3.0]])"#,
    );
}

/// A function that stores from it, a struct, list or dict that holds it, a closure.
#[test]
fn a_list_something_else_holds_is_not_released() {
    // fn stores
    prints_after_churn(
        r#"fn keep_in(out: List<Tensor>, src: List<Tensor>):
    out.append(src[0])

fn f() -> Tensor:
    let out: List<Tensor> = []
    for i in range(3):
        let xs = [ones([2]) * 3.0]
        keep_in(out, xs)
    print(churn())
    print(out[0])
    return out[2]

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
tensor([3.0, 3.0])"#,
    );
    // struct holds list
    prints_after_churn(
        r#"struct P:
    items: List<Tensor>

fn f() -> P:
    let xs = [ones([2]) * 3.0, ones([2]) * 4.0]
    return P(items=xs)

let p = f()
print(churn())
print(p.items[0])
print(p.items[1])
"#,
        r#"720
tensor([3.0, 3.0])
tensor([4.0, 4.0])"#,
    );
    // list in list
    prints_after_churn(
        r#"fn f() -> float:
    let out = []
    for i in range(3):
        let xs = [ones([2]) * 3.0]
        out.append(xs)
    print(churn())
    let first: List<Tensor> = out[0]
    print(first[0])
    return first[0].sum().item()

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
6"#,
    );
    // dict holds list
    prints_after_churn(
        r#"fn mk() -> Dict<str, List<Tensor>>:
    let xs = [ones([2]) * 3.0]
    return {"a": xs}

fn f() -> float:
    let d = mk()
    let held = [mk(), mk()]
    print(churn())
    print(d["a"][0])
    let h = held[0]
    print(h["a"][0])
    return d["a"][0].sum().item()

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
tensor([3.0, 3.0])
6"#,
    );
    // lambda captures elem
    prints_after_churn(
        r#"fn f() -> float:
    let fs = []
    for i in range(3):
        let xs = [ones([2]) * 3.0]
        for v in xs:
            fs.append(|k: int| v * 2.0)
    print(churn())
    let g = fs[0]
    let y: Tensor = g(1)
    print(y)
    return y.sum().item()

print(f())
"#,
        r#"720
tensor([6.0, 6.0])
12"#,
    );
    // lambda captures list
    prints_after_churn(
        r#"fn f() -> float:
    let fs = []
    for i in range(3):
        let xs = [ones([2]) * 3.0]
        fs.append(|k: int| xs[0] * 2.0)
    print(churn())
    let g = fs[0]
    let y: Tensor = g(1)
    print(y)
    return y.sum().item()

print(f())
"#,
        r#"720
tensor([6.0, 6.0])
12"#,
    );
}

/// A slice, `sorted`, `enumerate`, `zip` and `map` pass the pointers along.
#[test]
fn a_builtin_that_hands_the_elements_on_keeps_the_list_alive() {
    // slice
    prints_after_churn(
        r#"fn f() -> Tensor:
    let xs = [ones([2]) * 3.0, ones([2]) * 4.0]
    let ys = xs[1:]
    xs = [ones([2]) * 7.0]
    print(churn())
    print(ys[0])
    return ys[0]

print(f())
"#,
        r#"720
tensor([4.0, 4.0])
tensor([4.0, 4.0])"#,
    );
    // sorted elems
    prints_after_churn(
        r#"fn f() -> float:
    let out = []
    for i in range(3):
        let xs = [ones([2]) * 3.0]
        let ys = sorted(xs)
        out.append(ys)
    print(churn())
    let ys: List<Tensor> = out[0]
    print(ys[0])
    return ys[0].sum().item()

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
6"#,
    );
    // enumerate elems
    prints_after_churn(
        r#"fn f() -> Tensor:
    let last = ones([2])
    let xs = [ones([2]) * 3.0]
    for (i, v) in enumerate(xs):
        last = v
    xs = [ones([2]) * 7.0]
    print(churn())
    print(last)
    return last

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
tensor([3.0, 3.0])"#,
    );
    // zip elems
    prints_after_churn(
        r#"fn f() -> Tensor:
    let last = ones([2])
    let xs = [ones([2]) * 3.0]
    let ys = [ones([2]) * 4.0]
    for (a, b) in zip(xs, ys):
        last = a
    xs = [ones([2]) * 7.0]
    print(churn())
    print(last)
    return last

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
tensor([3.0, 3.0])"#,
    );
    // map elems
    prints_after_churn(
        r#"fn f() -> float:
    let out = []
    for i in range(3):
        let xs = [ones([2]) * 3.0]
        let ys = map(|v: Tensor| v, xs)
        out.append(ys)
    print(churn())
    let ys: List<Tensor> = out[0]
    print(ys[0])
    return ys[0].sum().item()

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
6"#,
    );
}

/// The loop variable has no reference of its own.
#[test]
fn a_list_written_while_it_is_walked_is_not_released() {
    // replace under loop
    prints_after_churn(
        r#"fn f() -> float:
    let xs = [ones([2]) * 3.0, ones([2]) * 4.0]
    for v in xs:
        xs[0] = v * 2.0
        xs[1] = v * 3.0
        print(churn())
        print(v)
    print(xs[0])
    print(xs[1])
    return 0.0

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
720
tensor([9.0, 9.0])
tensor([18.0, 18.0])
tensor([27.0, 27.0])
0"#,
    );
    // rebind under loop
    prints_after_churn(
        r#"fn f() -> float:
    let t = 0.0
    let xs = [ones([2]) * 3.0, ones([2]) * 4.0]
    for v in xs:
        let xs = [ones([2]) * 5.0]
        print(churn())
        print(v)
    return t

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
720
tensor([4.0, 4.0])
0"#,
    );
}

/// A function value, or a function forwarding one, may hand back what it was lent.
#[test]
fn a_value_the_list_cannot_take_over_gets_a_reference_of_its_own() {
    // lambda lends
    prints_after_churn(
        r#"fn f(z: Tensor) -> Tensor:
    let g = |v| v
    let y = g(z)
    return y

fn run() -> float:
    let t = ones([2]) * 3.0
    for i in range(3):
        let xs: List<Tensor> = []
        xs.append(f(t))
        xs.append(f(t))
        xs[0] = f(t)
    print(churn())
    print(t)
    return t.sum().item()

print(run())
"#,
        r#"720
tensor([3.0, 3.0])
6"#,
    );
    // lambda lends chain
    prints_after_churn(
        r#"fn lend(z: Tensor) -> Tensor:
    let g = |v| v
    return g(z)

fn f(z: Tensor) -> Tensor:
    return lend(z)

fn h(z: Tensor) -> Tensor:
    return f(z) if z.sum().item() > 0.0 else z * 2.0

fn run() -> float:
    let t = ones([2]) * 3.0
    for i in range(3):
        let xs = [f(t), h(t)]
        let ys = [h(t) for k in range(2)]
        xs.append(lend(t))
        xs[1] = lend(t) if i > 0 else f(t)
    print(churn())
    print(t)
    return t.sum().item()

print(run())
"#,
        r#"720
tensor([3.0, 3.0])
6"#,
    );
    // lambda call stored
    prints_after_churn(
        r#"fn run() -> float:
    let g = |v: Tensor| v
    let t = ones([2]) * 3.0
    for i in range(3):
        let xs = [g(t)]
        xs.append(g(t))
        xs[0] = g(t)
    print(churn())
    print(t)
    return t.sum().item()

print(run())
"#,
        r#"720
tensor([3.0, 3.0])
6"#,
    );
    // pipe stored
    prints_after_churn(
        r#"fn lend(v: Tensor) -> Tensor:
    let g = |w| w
    return g(v)

fn run() -> float:
    let t = ones([2]) * 3.0
    for i in range(3):
        let xs: List<Tensor> = [t]
        xs.append(t |> lend)
        xs[0] = t if i > 0 else t * 1.0
    print(churn())
    print(t)
    return t.sum().item()

print(run())
"#,
        r#"720
tensor([3.0, 3.0])
6"#,
    );
    // first of list lends
    prints_after_churn(
        r#"fn first(a: List<Tensor>) -> Tensor:
    return a[0]

fn run() -> float:
    let t = ones([2]) * 3.0
    let keep = [t]
    for i in range(3):
        let xs = [first(keep)]
        xs.append(first(keep))
        xs[0] = first(keep)
    print(churn())
    print(keep[0])
    print(t)
    return t.sum().item()

print(run())
"#,
        r#"720
tensor([3.0, 3.0])
tensor([3.0, 3.0])
6"#,
    );
    // param elem stored
    prints_after_churn(
        r#"fn run(p: Tensor, ps: List<Tensor>) -> float:
    let s = 0.0
    for i in range(3):
        let xs = [p, ps[0]]
        xs.append(ps[0])
        xs[0] = p
        for v in xs:
            s = s + v.sum().item()
    return s

let p = ones([2]) * 3.0
let ps = [ones([2]) * 4.0]
print(run(p, ps))
print(churn())
print(p)
print(ps[0])
"#,
        r#"66
720
tensor([3.0, 3.0])
tensor([4.0, 4.0])"#,
    );
}

/// `xs.append(xs[0])`, `xs[0] = xs[0]`, `xs[0] = xs[1]`, `keep.append(v)`, `x = x`.
#[test]
fn elements_stored_again_keep_their_values() {
    // self store
    prints_after_churn(
        r#"fn f() -> float:
    let t = 0.0
    for i in range(3):
        let xs = [ones([2]) * 3.0, ones([2]) * 4.0]
        xs.append(xs[0])
        xs[0] = xs[0]
        xs[0] = xs[1]
        xs[1] = xs[2]
        xs[2] = xs[2]
        print(churn())
        print(xs[0])
        print(xs[1])
        print(xs[2])
        t = t + xs[0].sum().item()
    return t

print(f())
"#,
        r#"720
tensor([4.0, 4.0])
tensor([3.0, 3.0])
tensor([3.0, 3.0])
720
tensor([4.0, 4.0])
tensor([3.0, 3.0])
tensor([3.0, 3.0])
720
tensor([4.0, 4.0])
tensor([3.0, 3.0])
tensor([3.0, 3.0])
24"#,
    );
    // same name again
    prints_after_churn(
        r#"fn f() -> float:
    let a = ones([2]) * 3.0
    let t = 0.0
    for i in range(3):
        let xs = [a, a]
        xs[0] = a
        a = a + 1.0
        print(churn())
        print(xs[0])
        print(xs[1])
        print(a)
    return t

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
tensor([3.0, 3.0])
tensor([4.0, 4.0])
720
tensor([4.0, 4.0])
tensor([4.0, 4.0])
tensor([5.0, 5.0])
720
tensor([5.0, 5.0])
tensor([5.0, 5.0])
tensor([6.0, 6.0])
0"#,
    );
    // self assign
    prints_after_churn(
        r#"fn f() -> float:
    let x = ones([2]) * 3.0
    x = x
    let xs = [x]
    xs = xs
    print(churn())
    print(xs[0])
    print(x)
    return 0.0

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
tensor([3.0, 3.0])
0"#,
    );
    // loop var stored elsewhere
    prints_after_churn(
        r#"fn f() -> float:
    let keep: List<Tensor> = []
    for i in range(3):
        let xs = [ones([2]) * 3.0, ones([2]) * 4.0]
        for v in xs:
            keep.append(v)
        keep.append(xs[1])
        keep[0] = xs[0]
    print(churn())
    for k in keep:
        print(k)
    return 0.0

print(f())
"#,
        r#"720
tensor([3.0, 3.0])
tensor([4.0, 4.0])
tensor([4.0, 4.0])
tensor([3.0, 3.0])
tensor([4.0, 4.0])
tensor([4.0, 4.0])
tensor([3.0, 3.0])
tensor([4.0, 4.0])
tensor([4.0, 4.0])
0"#,
    );
    // elem into param
    prints_after_churn(
        r#"fn fill(out: List<Tensor>):
    let xs = [ones([2]) * 3.0, ones([2]) * 4.0]
    out.append(xs[0])
    for v in xs:
        out.append(v)
    out[0] = xs[1]

fn run() -> float:
    let out = [ones([2])]
    fill(out)
    print(churn())
    for v in out:
        print(v)
    return 0.0

print(run())
"#,
        r#"720
tensor([4.0, 4.0])
tensor([3.0, 3.0])
tensor([3.0, 3.0])
tensor([4.0, 4.0])
0"#,
    );
}

/// Every use the list and its elements are allowed, and every way out of a body.
#[test]
fn reading_a_released_list_gives_the_same_values() {
    // all reads
    prints_after_churn(
        r#"fn f(x: Tensor) -> float:
    let t = 0.0
    for i in range(3):
        let xs = [x * 2.0, x * 3.0]
        xs.append(-xs[0])
        xs.append(xs[0] @ xs[1])
        print(len(xs))
        print(xs[0].shape)
        print(xs[1].ndim)
        print(xs[0] > 1.0)
        print(f"first {xs[1]}")
        print(sum(xs[0]))
        print(xs[0].sum().item())
        print(stack([xs[0], xs[1]], 0))
        print(tensor_cat([xs[0], -xs[1]], 0))
        for v in xs:
            t = t + v.sum().item()
        let ys = [w * 0.5 for w in xs]
        print(len(ys))
        print(tensor_cat(ys, 0))
    return t

print(f(ones([2, 2])))
"#,
        r#"4
[2, 2]
2
tensor([[1.0, 1.0], [1.0, 1.0]])
first tensor([[3.0, 3.0], [3.0, 3.0]])
8.0
8
tensor([[[2.0, 2.0], [2.0, 2.0]], [[3.0, 3.0], [3.0, 3.0]]])
tensor([[2.0, 2.0], [2.0, 2.0], [-3.0, -3.0], [-3.0, -3.0]])
4
tensor([[1.0, 1.0], [1.0, 1.0], [1.5, 1.5], [1.5, 1.5], [-1.0, -1.0], [-1.0, -1.0], [6.0, 6.0], [6.0, 6.0]])
4
[2, 2]
2
tensor([[1.0, 1.0], [1.0, 1.0]])
first tensor([[3.0, 3.0], [3.0, 3.0]])
8.0
8
tensor([[[2.0, 2.0], [2.0, 2.0]], [[3.0, 3.0], [3.0, 3.0]]])
tensor([[2.0, 2.0], [2.0, 2.0], [-3.0, -3.0], [-3.0, -3.0]])
4
tensor([[1.0, 1.0], [1.0, 1.0], [1.5, 1.5], [1.5, 1.5], [-1.0, -1.0], [-1.0, -1.0], [6.0, 6.0], [6.0, 6.0]])
4
[2, 2]
2
tensor([[1.0, 1.0], [1.0, 1.0]])
first tensor([[3.0, 3.0], [3.0, 3.0]])
8.0
8
tensor([[[2.0, 2.0], [2.0, 2.0]], [[3.0, 3.0], [3.0, 3.0]]])
tensor([[2.0, 2.0], [2.0, 2.0], [-3.0, -3.0], [-3.0, -3.0]])
4
tensor([[1.0, 1.0], [1.0, 1.0], [1.5, 1.5], [1.5, 1.5], [-1.0, -1.0], [-1.0, -1.0], [6.0, 6.0], [6.0, 6.0]])
180"#,
    );
    // stack of list
    prints_after_churn(
        r#"fn f(x: Tensor) -> float:
    let t = 0.0
    for i in range(3):
        let xs: List<Tensor> = []
        for k in range(3):
            xs.append(x * 2.0)
        let s = stack(xs, 0)
        let c = tensor_cat(xs, 0)
        print(churn())
        print(s)
        print(c)
        t = t + s.sum().item() + c.sum().item()
    return t

print(f(ones([2])))
"#,
        r#"720
tensor([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]])
tensor([2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
720
tensor([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]])
tensor([2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
720
tensor([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]])
tensor([2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
72"#,
    );
    // one elem cat
    prints_after_churn(
        r#"fn f(x: Tensor) -> Tensor:
    let xs = [x * 2.0]
    let c = tensor_cat(xs, 0)
    let s = stack(xs, 0)
    xs = [x * 7.0]
    print(churn())
    print(s)
    return c

print(f(ones([2])))
"#,
        r#"720
tensor([[2.0, 2.0]])
tensor([2.0, 2.0])"#,
    );
    // temporaries and models
    prints_after_churn(
        r#"model M:
    w: Tensor = ones([2, 2])

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

    fn twice(self, x: Tensor) -> Tensor:
        return x * 2.0

fn id_weight(m: M) -> Tensor:
    return m.w

fn run() -> float:
    let m = M()
    let t = 0.0
    for i in range(5):
        let xs = [m(ones([2, 2])), m.twice(m.w), id_weight(m), m.w]
        xs.append(m(ones([2, 2])))
        xs.append(m.w)
        xs[0] = m.w
        xs[1] = id_weight(m)
        for v in xs:
            t = t + v.sum().item()
    print(churn())
    print(m.w)
    return t

print(run())
"#,
        r#"720
tensor([[1.0, 1.0], [1.0, 1.0]])
140"#,
    );
    // break continue return
    prints_after_churn(
        r#"fn f(n: int) -> float:
    let t = 0.0
    for i in range(n):
        let xs = [ones([2]) * 3.0]
        for v in xs:
            if i == 1:
                continue
            t = t + v.sum().item()
        if i == 2:
            continue
        if i == 3:
            return t + xs[0].sum().item()
        if i == 4:
            break
    return t

fn g() -> float:
    let xs = [ones([2]) * 3.0]
    for v in xs:
        return v.sum().item()
    return 0.0

print(f(10))
print(f(3))
print(g())
print(churn())
"#,
        r#"24
12
6
720"#,
    );
    // conditional let
    prints_after_churn(
        r#"fn f(n: int) -> float:
    let t = 0.0
    let i = 0
    while i < n:
        if i % 2 == 0:
            let xs = [ones([2]) * 3.0]
            t = t + xs[0].sum().item()
        else:
            let xs = [ones([2]) * 4.0]
            t = t + xs[0].sum().item()
        i = i + 1
    return t

print(f(5))
print(churn())
"#,
        r#"34
720"#,
    );
    // print list
    prints_after_churn(
        r#"fn f() -> int:
    let xs = [ones([2]) * 3.0]
    print(len(xs))
    return len(xs)

print(f())
"#,
        r#"1
1"#,
    );
}

/// A loader keeps the tensor it was given.
#[test]
fn a_loader_built_from_an_element_keeps_it() {
    prints_with(
        &[],
        r#"fn run() -> float:
    let t = 0.0
    let xs = [arange(16)]
    let loader = DataLoader(xs[0], batch_size=2, seq_len=4, shuffle=false, drop_last=true)
    xs = [ones([16]) * 7.0]
    for i in range(20):
        let a = ones([16]) * 9.0
        t = t + a.sum().item()
    for batch in loader:
        print(batch.input_ids)
    return t

print(run())
"#,
        r#"tensor([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]])
tensor([[8.0, 9.0, 10.0, 11.0], [12.0, 13.0, 14.0, 15.0]])
2880"#,
    );
}

/// The same where source AD differentiates the list-building function itself.
#[test]
fn source_ad_through_a_function_with_a_list_is_unchanged() {
    for flags in BOTH_AD {
        prints_with(
            flags,
            r#"fn forward(w: Tensor, x: Tensor) -> Tensor:
    let parts = [x @ w, x @ w * 2.0]
    return tensor_cat(parts, 0)

let w = ones([3, 3]) * 0.3
let x = ones([2, 3])
for i in range(3):
    let (loss, g) = grad(w):
        let y = forward(w, x)
        sum(y * y)
    print(loss)
    print(g)
"#,
            r#"24.300001
tensor([[18.0, 18.0, 18.0], [18.0, 18.0, 18.0], [18.0, 18.0, 18.0]])
24.300001
tensor([[18.0, 18.0, 18.0], [18.0, 18.0, 18.0], [18.0, 18.0, 18.0]])
24.300001
tensor([[18.0, 18.0, 18.0], [18.0, 18.0, 18.0], [18.0, 18.0, 18.0]])"#,
        );
    }
}

/// `listy` and `plain` compute the same; `listy` does it through lists that
/// are released while the tape still has to run backwards over their tensors.
#[test]
fn the_gradient_through_released_lists_is_the_gradient_without_them() {
    for flags in BOTH_AD {
        prints_with(
            flags,
            r#"fn listy(w: Tensor, x: Tensor) -> Tensor:
    let hs: List<Tensor> = []
    let h = x
    for i in range(3):
        h = h @ w
        hs.append(h)
    hs[0] = hs[0] * 2.0
    let ys = [v * 0.5 for v in hs]
    let parts = [ys[0], hs[1] @ w]
    parts.append(x * 3.0)
    let a = stack(ys, 0)
    let b = tensor_cat(parts, 0)
    return sum(a * a) + sum(b * b)

fn plain(w: Tensor, x: Tensor) -> Tensor:
    let h0 = x @ w
    let h1 = h0 @ w
    let h2 = h1 @ w
    let g0 = h0 * 2.0
    let y0 = g0 * 0.5
    let y1 = h1 * 0.5
    let y2 = h2 * 0.5
    let a = stack([y0, y1, y2], 0)
    let b = tensor_cat([y0, h1 @ w, x * 3.0], 0)
    return sum(a * a) + sum(b * b)

let w = ones([3, 3]) * 0.3
let x = ones([2, 3])
for i in range(3):
    let (l1, g1) = grad(w):
        listy(w, x)
    let (l2, g2) = grad(w):
        plain(w, x)
    print(l1)
    print(l2)
    print(g1)
    print(g2)
"#,
            r#"68.689964
68.689964
tensor([[17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352]])
tensor([[17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352]])
68.689964
68.689964
tensor([[17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352]])
tensor([[17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352]])
68.689964
68.689964
tensor([[17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352]])
tensor([[17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352], [17.515352, 17.515352, 17.515352]])"#,
        );
    }
}

/// A function may hand back a tensor it was lent, and what binds the result
/// then gives up a reference it never took. A list holding that tensor must
/// not give up its own: it may be the one that keeps the tensor alive.
#[test]
fn a_tensor_a_function_may_hand_back_keeps_the_list() {
    let expected = r#"tensor([3.0, 3.0])
tensor([3.0, 3.0])
1
tensor([3.0, 3.0])
tensor([3.0, 3.0])
1
720
tensor([3.0, 3.0])"#;
    let outer = r#"
fn outer() -> float:
    let t = ones([2]) * 3.0
    let ps = [t]
    print(run(ps[0]))
    print(run(ps[0]))
    print(churn())
    print(ps[0])
    return 1.0

let q = outer()
"#;
    // the parameter on one arm of an `if`, lent a name the list holds
    prints_after_churn(
        &format!(
            r#"fn lend(p, c: bool) -> Tensor:
    return p if c else p * 2.0

fn run(t: Tensor) -> float:
    let ys: List<Tensor> = []
    ys.append(t)
    let y = lend(t, true)
    print(y)
    print(ys[0])
    return 1.0
{outer}"#
        ),
        expected,
    );
    // a parameter bound to a name in brackets, which releases it
    prints_after_churn(
        &format!(
            r#"fn lend(p: Tensor) -> float:
    let y = (p)
    print(y)
    return 1.0

fn run(t: Tensor) -> float:
    let ys: List<Tensor> = []
    ys.append(t)
    let q = lend(t)
    print(ys[0])
    return q
{outer}"#
        ),
        expected,
    );
}

/// `contiguous` and `to` may return the tensor itself, so whatever releases
/// the result once too often releases the tensor the list holds.
#[test]
fn a_method_that_may_return_its_receiver_keeps_the_list() {
    for same in ["contiguous(a)", "a.contiguous()", "a.to(f32)"] {
        prints_after_churn(
            &format!(
                r#"fn eat(p: Tensor) -> float:
    let y = (p)
    print(y)
    return 1.0

fn run() -> float:
    let a = ones([2]) * 3.0
    let xs: List<Tensor> = []
    xs.append(a)
    let y = {same}
    let q = eat(y)
    print(churn())
    print(xs[0])
    return 1.0

print(run())
"#
            ),
            r#"tensor([3.0, 3.0])
720
tensor([3.0, 3.0])
1"#,
        );
    }
}

/// An element that another list takes is read through that list, which may
/// outlive this one, and by whatever that list is handed to.
#[test]
fn an_element_another_list_takes_outlives_the_list() {
    prints_after_churn(
        r#"fn collect(out: List<Tensor>) -> float:
    let xs = [ones([2]) * 3.0]
    out.append(xs[0])
    for v in xs:
        out.append(v)
    return 1.0

fn keep() -> float:
    let xs = [ones([2]) * 4.0]
    let ys = [ones([2])]
    ys[0] = xs[0]
    xs = [ones([2]) * 7.0]
    print(churn())
    print(ys[0])
    return 1.0

fn run() -> float:
    let out: List<Tensor> = []
    let q = collect(out)
    print(churn())
    print(out[0])
    print(out[1])
    return keep()

print(run())
"#,
        r#"720
tensor([3.0, 3.0])
tensor([3.0, 3.0])
720
tensor([4.0, 4.0])
1"#,
    );
}

/// An imported function is not the builtin of its name.
#[test]
fn an_imported_function_named_like_a_builtin_keeps_the_list() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("lib.nsl"),
        r#"fn relu(p, c: bool) -> Tensor:
    return p if c else p * 2.0
"#,
    )
    .unwrap();
    let source = format!(
        r#"from lib import relu

{CHURN}fn run(t: Tensor) -> float:
    let zs: List<Tensor> = []
    zs.append(t)
    zs.append(relu(t, true))
    let y = relu(t, true)
    print(y)
    print(zs[0])
    return 1.0

fn outer() -> float:
    let t = ones([2]) * 3.0
    let ps = [t]
    print(run(ps[0]))
    print(run(ps[0]))
    print(churn())
    print(ps[0])
    return 1.0

let q = outer()
"#
    );
    let out = nsl(dir.path(), &source, &["run"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{:?}\n{stdout}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        stdout.trim_end(),
        r#"tensor([3.0, 3.0])
tensor([3.0, 3.0])
1
tensor([3.0, 3.0])
tensor([3.0, 3.0])
1
720
tensor([3.0, 3.0])"#
    );
}

/// `break`, `continue` and `return` release what they leave behind.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_when_a_block_with_a_list_is_left_early() {
    runs_in_150_mb_with(
        &[],
        r#"fn left(i: int) -> float:
    let total = 0.0
    for j in range(3):
        let a = ones([262144]) * 2.0
        let xs = [a]
        if j == 0:
            continue
        if j == 1:
            break
        total = total + xs[0].sum().item()
    return total

fn returned(i: int) -> float:
    for j in range(3):
        let a = ones([262144]) * 2.0
        let xs = [a, a]
        for v in xs:
            if j == 1:
                return v.sum().item()
    return 0.0

let total = 0.0
for i in range(200):
    total = total + left(i) + returned(i)
print(total)
print("done")
"#,
    );
}

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb_with(flags: &[&str], source: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let mut args = vec!["build"];
    args.extend(flags);
    args.extend(["-o", program.to_str().unwrap()]);
    let out = nsl(dir.path(), source, &args);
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
        "{flags:?}: {:?}\n{}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_appended_in_a_loop() {
    runs_in_150_mb_with(
        &[],
        r#"let x = ones([262144])
let total = 0.0
for i in range(200):
    let xs = []
    xs.append(x * 2.0)
    total = total + xs[0].sum().item()
print(total)
print("done")
"#,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_literal() {
    runs_in_150_mb_with(
        &[],
        r#"let x = ones([262144])
let total = 0.0
for i in range(200):
    let xs = [x * 2.0, x * 3.0]
    total = total + xs[0].sum().item()
print(total)
print("done")
"#,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_literal_in_a_function() {
    runs_in_150_mb_with(
        &[],
        r#"fn f(x: Tensor) -> float:
    let xs = [x * 2.0, x * 3.0]
    return xs[1].sum().item()

let x = ones([262144])
let total = 0.0
for i in range(200):
    total = total + f(x)
print(total)
print("done")
"#,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_element_replaced() {
    runs_in_150_mb_with(
        &[],
        r#"let x = ones([262144])
let total = 0.0
let xs = [x * 0.0]
for i in range(200):
    xs[0] = x * 2.0
    total = total + xs[0].sum().item()
print(total)
print("done")
"#,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_stacked() {
    runs_in_150_mb_with(
        &[],
        r#"fn f(x: Tensor) -> float:
    let xs = [x * 2.0, x * 3.0]
    let s = stack(xs, 0)
    return s.sum().item()

let x = ones([262144])
let total = 0.0
for i in range(200):
    total = total + f(x)
print(total)
print("done")
"#,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_comprehension() {
    runs_in_150_mb_with(
        &[],
        r#"fn f(x: Tensor) -> float:
    let xs = [x * 2.0 for k in range(2)]
    let t = stack(xs, 0)
    return t.sum().item()

let x = ones([262144])
let total = 0.0
for i in range(200):
    total = total + f(x)
print(total)
print("done")
"#,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_appended_call_results() {
    runs_in_150_mb_with(
        &[],
        r#"fn g(x: Tensor) -> Tensor:
    return x * 2.0

let x = ones([262144])
let total = 0.0
for i in range(200):
    let xs: List<Tensor> = []
    for k in range(2):
        xs.append(g(x))
    for v in xs:
        total = total + v.sum().item()
print(total)
print("done")
"#,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_named_values() {
    runs_in_150_mb_with(
        &[],
        r#"let x = ones([262144])
let total = 0.0
for i in range(200):
    let a = x * 2.0
    let xs = [a]
    xs.append(a)
    xs[0] = a
    total = total + len(xs)
print(total)
print("done")
"#,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_model_forward() {
    runs_in_150_mb_with(
        &[],
        r#"model M:
    w: Tensor = ones([256, 256]) * 0.001

    fn forward(self, x: Tensor) -> Tensor:
        let parts = [x @ self.w, x @ self.w * 2.0]
        return tensor_cat(parts, 0)

let m = M()
let x = ones([64, 256])
let total = 0.0
for i in range(2000):
    total = total + m(x).sum().item()
print(total)
print("done")
"#,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_grad_of_a_function_with_a_list() {
    for flags in BOTH_AD {
        runs_in_150_mb_with(
            flags,
            r#"fn forward(w: Tensor, x: Tensor) -> Tensor:
    let parts = [x @ w, x @ w * 2.0]
    return tensor_cat(parts, 0).sum()

let w = ones([256, 256]) * 0.001
let x = ones([512, 256])
let total = 0.0
for i in range(200):
    let (loss, g) = grad(w):
        forward(w, x)
    total = total + loss.item() + g.sum().item()
print(total)
print("done")
"#,
        );
    }
}

/// What an untyped lambda returns carries no reference. A local bound to it
/// releases one all the same, which a list that never released its own made up
/// for: a list holding a tensor that may have been lent is not released.
#[test]
fn a_local_holding_what_a_lambda_lent_keeps_the_list() {
    // return another name after the local
    let program = |functions: &str| {
        format!(
            r#"{functions}
fn run() -> float:
    let t = ones([2]) * 3.0
    for i in range(3):
        let xs = [f(t)]
        xs.append(f(t))
        xs[0] = f(t)
        print(xs[0])
    print(churn())
    print(t)
    return t.sum().item()

print(run())
"#
        )
    };
    let expected = r#"tensor([3.0, 3.0])
tensor([3.0, 3.0])
tensor([3.0, 3.0])
720
tensor([3.0, 3.0])
6"#;
    prints_after_churn(
        &program(
            r#"fn f(z: Tensor) -> Tensor:
    let g = |v| v
    let y = g(z)
    return z
"#,
        ),
        expected,
    );
    // return a name bound to the parameter
    prints_after_churn(
        &program(
            r#"fn lend(v: Tensor) -> Tensor:
    let g = |w| w
    return g(v)

fn f(z: Tensor) -> Tensor:
    let y = z
    let q = lend(y)
    return y
"#,
        ),
        expected,
    );
    // a nested function named like a top-level one
    prints_after_churn(
        &program(
            r#"fn h(v: Tensor) -> Tensor:
    return v * 1.0

fn f(z: Tensor) -> Tensor:
    fn h(v: Tensor) -> Tensor:
        let k = |w| w
        return k(v)
    return h(z)
"#,
        ),
        expected,
    );
    // return an element of a lent list
    prints_after_churn(
        r#"fn lend(v: Tensor) -> Tensor:
    let g = |w| w
    return g(v)

fn f(ps: List<Tensor>) -> Tensor:
    let q = lend(ps[0])
    return ps[0]

fn run() -> float:
    let ps = [ones([2]) * 3.0]
    for i in range(3):
        let xs = [f(ps)]
        xs.append(f(ps))
        print(xs[0])
    print(churn())
    print(ps[0])
    return ps[0].sum().item()

print(run())
"#,
        expected,
    );
    // a method
    prints_after_churn(
        r#"model M:
    w: Tensor = ones([2])

    fn lend(self, v: Tensor) -> Tensor:
        let g = |w| w
        return g(v)

    fn forward(self, x: Tensor) -> Tensor:
        let q = self.lend(x)
        return x

fn run() -> float:
    let t = ones([2]) * 3.0
    let m = M()
    for i in range(3):
        let xs = [m(t)]
        xs.append(m.forward(t))
        print(xs[0])
    print(churn())
    print(t)
    return t.sum().item()

print(run())
"#,
        expected,
    );
    // the local itself is in the list
    prints_after_churn(
        r#"fn lend(v: Tensor) -> Tensor:
    let g = |w| w
    return g(v)

fn run(t: Tensor) -> float:
    let y = lend(t)
    let xs = [y]
    xs.append(y)
    print(xs[0])
    return 1.0

fn outer() -> float:
    let t = ones([2]) * 3.0
    let ps = [t, t]
    print(run(ps[0]))
    print(run(ps[0]))
    print(churn())
    print(ps[0])
    return t.sum().item()

print(outer())
"#,
        r#"tensor([3.0, 3.0])
1
tensor([3.0, 3.0])
1
720
tensor([3.0, 3.0])
6"#,
    );
}

/// A module cannot see the lambdas of the others: one that imports the
/// lender, and one a lambda is passed to.
#[test]
fn a_lambda_in_another_module_keeps_the_list() {
    let lender = r#"fn lend(v: Tensor) -> Tensor:
    let g = |w| w
    return g(v)
"#;
    let program = |imports: &str, defines: &str, call: &str| {
        format!(
            r#"{imports}

{CHURN}{defines}fn outer() -> float:
    let t = ones([2]) * 3.0
    print({call})
    print({call})
    print(churn())
    print(t)
    return t.sum().item()

print(outer())
"#
        )
    };
    let run = |files: &[(&str, &str)], source: &str| {
        let dir = tempfile::tempdir().unwrap();
        for (name, text) in files {
            std::fs::write(dir.path().join(name), text).unwrap();
        }
        let out = nsl(dir.path(), source, &["run"]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{:?}\n{stdout}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            stdout.trim_end(),
            r#"tensor([3.0, 3.0])
1
tensor([3.0, 3.0])
1
720
tensor([3.0, 3.0])
6"#,
            "program:\n{source}"
        );
    };
    // the list's module imports the lender
    run(
        &[
            ("alib.nsl", lender),
            (
                "blib.nsl",
                r#"from alib import lend

fn keep(x: Tensor) -> float:
    let y = lend(x)
    let xs = [y]
    xs.append(y)
    print(xs[0])
    return 1.0
"#,
            ),
        ],
        &program("from blib import keep", "", "keep(t)"),
    );
    // the list's module is handed the lender
    run(
        &[(
            "lib.nsl",
            r#"struct Held:
    act: (Tensor) -> Tensor

fn run(held: Held, x: Tensor) -> float:
    let y = held.act(x)
    let xs = [y]
    xs.append(y)
    print(xs[0])
    return 1.0

fn keep(f: (Tensor) -> Tensor, x: Tensor) -> float:
    return run(Held(act=f), x)
"#,
        )],
        &program(
            "from lib import keep",
            &format!("{lender}\n"),
            "keep(|w: Tensor| lend(w), t)",
        ),
    );
}

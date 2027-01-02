//! A tensor parameter that a function binds again, as in `x = layer(x)`: each
//! tensor the name held is freed, and whatever else holds one of them, the
//! caller's included, can still read it.
//!
//! As in `field_store_leak_gate`, the memory tests run under an address-space
//! limit that they can only meet when the tensors are freed.

use std::path::Path;
use std::process::{Command, Output};

fn nsl(dir: &Path, source: &str, args: &[&str]) -> Output {
    let program = dir.join("program.nsl");
    std::fs::write(&program, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&program)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        // Freed memory is overwritten, so a tensor freed too early shows.
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

const BOTH_AD: [&[&str]; 2] = [&[], &["--source-ad"]];

#[track_caller]
fn prints(source: &str, expected: &str) {
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        let out = nsl(dir.path(), source, &[&["run"], flags].concat());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let lines: Vec<&str> = stdout.split_whitespace().collect();
        let wanted: Vec<&str> = expected.split_whitespace().collect();
        assert_eq!(lines, wanted, "{flags:?} program:\n{source}");
    }
}

/// As [`prints`], with `modules` (file name, source) beside the program.
#[track_caller]
fn prints_with(modules: &[(&str, &str)], source: &str, expected: &str) {
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        for (name, module) in modules {
            std::fs::write(dir.path().join(name), module).unwrap();
        }
        let out = nsl(dir.path(), source, &[&["run"], flags].concat());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{flags:?}: {:?}\n{stdout}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let lines: Vec<&str> = stdout.split_whitespace().collect();
        let wanted: Vec<&str> = expected.split_whitespace().collect();
        assert_eq!(lines, wanted, "{flags:?} program:\n{source}");
    }
}

/// Build `source` and run it with 150 MB of address space, on one thread and
/// one allocator arena.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb(source: &str) {
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("prog");
        let args = [&["build", "-o", program.to_str().unwrap()], flags].concat();
        let out = nsl(dir.path(), source, &args);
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
            "{flags:?}: {:?}\n{}\nprogram:\n{source}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// 1 MB tensors, 300 times over: 300 MB for each rebind that frees nothing.
#[test]
#[cfg(target_os = "linux")]
fn tensors_a_rebound_parameter_held_are_freed() {
    runs_in_150_mb(
        r#"fn step(x: Tensor, w: Tensor) -> Tensor:
    x = x @ w
    x = relu(x)
    let x = x + 1.0
    if x.sum().item() > 0.0:
        x = x * 0.5
    return x

fn total(x: Tensor) -> float:
    x = x + 1.0
    x += 1.0
    return x.sum().item()

fn pair(x: Tensor) -> (Tensor, Tensor):
    x = x * 2.0
    return (x, x + 1.0)

fn discard(x: Tensor):
    x = x + 1.0

fn repeat(x: Tensor, n: int) -> Tensor:
    for i in range(n):
        x = x + 1.0
    return x

model Net:
    w: Tensor = full([512, 512], 0.001)

    fn forward(self, x: Tensor) -> Tensor:
        x = x @ self.w
        x = relu(x)
        return x

    fn observe(self, x: Tensor):
        x = x * 2.0
        x = x + 1.0

model Lin:
    w: Tensor = full([512, 512], 0.001)

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

fn halve(t: Tensor) -> Tensor:
    return t * 0.5

model Deep:
    a: Lin = Lin()
    blocks: list<Lin> = [Lin(), Lin()]

    fn forward(self, x: Tensor) -> Tensor:
        x = x + self.a(x)
        x = x + self.a.forward(x)
        for blk in self.blocks:
            x = blk(x)
        x = halve(x)
        return x

let deep = Deep()
let m = Net()
let w = full([512, 512], 0.001)
let v = ones([512, 512])
for i in range(300):
    let a = step(v, w)
    let b = total(v)
    let (c, d) = pair(v)
    discard(v)
    let e = repeat(v, 3)
    let f = m.forward(v)
    m.observe(v)
    let g = deep.forward(v)
print(v.sum().item())
print("done")
"#,
    );
}

#[test]
fn what_else_holds_a_tensor_of_a_rebound_parameter_can_still_read_it() {
    prints(
        r#"fn junk() -> float:
    let p = full([4], 99.0)
    let q = full([4], 77.0)
    return p.sum().item() + q.sum().item()

struct Box:
    t: Tensor

fn aliased(x: Tensor) -> Tensor:
    let first = x
    x = x + 1.0
    let second = x
    x = x * 2.0
    let j = junk()
    return first + second + x

fn swapped(x: Tensor, y: Tensor) -> Tensor:
    let t = x
    x = y
    y = t
    let j = junk()
    x = x * 100.0
    return x + y

fn listed(x: Tensor) -> float:
    let xs = []
    x = x + 1.0
    xs.append(x)
    x = x + 1.0
    let ys = [x, x]
    x = x + 1.0
    let j = junk()
    return xs[0].sum().item() + ys[1].sum().item() + x.sum().item()

fn stored(x: Tensor) -> float:
    let d = {"k": zeros([4])}
    x = x + 1.0
    d["k"] = x
    let b = Box(t=x)
    x = x + 1.0
    let j = junk()
    return d["k"].sum().item() + b.t.sum().item() + x.sum().item()

fn keep(xs: list<Tensor>, v: Tensor):
    xs.append(v)

fn given_away(x: Tensor, xs: list<Tensor>) -> Tensor:
    x = x * 3.0
    keep(xs, x)
    x = x * 3.0
    return x

fn captured(x: Tensor) -> float:
    let f = |v| v + x
    x = x + 100.0
    let j = junk()
    return f(x).sum().item()

fn some_paths(x: Tensor, k: int) -> Tensor:
    if k == 0:
        return x
    match k:
        case 1:
            x = x + 1.0
        case _:
            x = x
    for i in range(3):
        x = x + 1.0
        if i == k:
            return x * 2.0
    return x

fn views(x: Tensor) -> float:
    x = x * 2.0
    let v = x[1]
    let t = x.T
    let c = x.contiguous()
    x = x.reshape([16])
    x = x[0:4]
    let j = junk()
    return v.sum().item() + t.sum().item() + c.sum().item() + x.sum().item()

fn handed_back(x: Tensor) -> Tensor:
    let g = |v| v
    for i in range(3):
        x = g(x)
        x = x + 1.0
        x = x
    return x

let a = full([4], 1.0)
let b = full([4], 2.0)
let m = full([4, 4], 1.0)
for i in range(2):
    print(aliased(a).sum().item())
    print(swapped(a, b).sum().item())
    print(listed(a))
    print(stored(a))
    let out = []
    let r = given_away(a, out)
    let p = some_paths(a, 0)
    let q = some_paths(a, 1)
    let s = some_paths(a, 5)
    let h = handed_back(a)
    print(captured(a))
    print(views(m))
    a = a + 1.0
    let j = junk()
    print(out[0].sum().item())
    print(r.sum().item())
    print(p.sum().item())
    print(q.sum().item())
    print(s.sum().item())
    print(h.sum().item())
    print(a.sum().item())
    print(b.sum().item())
"#,
        "28 804 36 28 408 80 12 36 4 32 16 16 8 8 44 808 48 40 416 80 24 72 8 40 20 20 12 8",
    );
}

#[test]
fn a_rebound_parameter_in_a_gradient_keeps_its_value() {
    prints(
        r#"fn chain(x: Tensor) -> Tensor:
    x = x * 2.0
    x = x * x
    x = x + 1.0
    return x

fn loss_of(w: Tensor, x: Tensor) -> Tensor:
    w = w * 1.0
    x = x @ w
    x = relu(x)
    let y = x
    x = x - 0.5
    x = x * x + y * 0.0
    return mean(x)

let v = ones([8, 4])
let w = full([4, 4], 2.0)
let (a, ga) = grad(w):
    chain(w).sum()
print(a.item())
print(ga.sum().item())
let u = full([4, 4], 0.3)
for step in range(3):
    let (loss, g) = grad(u):
        loss_of(u, v)
    print(loss.item())
    u = u - 0.1 * g
print(u.sum().item())
print(v.sum().item())
"#,
        "272 256 0.49000006914138794 0.3136000633239746 0.20070406794548035 3.4336001873016357 32",
    );
}

/// Such a parameter is still released where a callee takes or hands back what
/// it holds, and while a loop walks it: they hold references of their own.
#[test]
fn what_a_callee_takes_or_hands_back_outlives_the_rebind() {
    prints(
        r#"fn junk() -> float:
    let p = full([4], 99.0)
    let q = full([4], 77.0)
    return p.sum().item() + q.sum().item()

struct Box:
    t: Tensor

fn stash(d: dict<str, Tensor>, xs: list<Tensor>, b: Box, v: Tensor) -> int:
    d["g"] = v
    xs.append(v)
    b.t = v
    return 1

fn twice(v: Tensor) -> (Tensor, int):
    let p = (v, 2)
    return p

fn either(v: Tensor, c: bool) -> Tensor:
    return v if c else v * 2.0

fn stashed(x: Tensor) -> float:
    let d: dict<str, Tensor> = {"k": zeros([4])}
    let xs = [zeros([4])]
    let b = Box(t=zeros([4]))
    x = x * 2.0
    let n = stash(d, xs, b, x)
    x = x * 3.0
    let j = junk()
    return d["g"].sum().item() + xs[1].sum().item() + b.t.sum().item() + x.sum().item()

fn handed(x: Tensor) -> float:
    x = x * 2.0
    let a = either(x, true)
    let (b, n) = twice(x)
    x = x * 3.0
    let j = junk()
    return a.sum().item() + b.sum().item() + x.sum().item()

fn walked(x: Tensor) -> float:
    let acc = 0.0
    x = x * 1.0
    for row in x:
        x = x * 2.0
        let j = junk()
        acc = acc + row.sum().item()
    return acc + x.sum().item()

let a = full([4], 1.0)
let m = full([2, 2], 1.0)
for i in range(2):
    print(stashed(a))
    print(handed(a))
    print(walked(m))
    a = a + 1.0
    m = m + 1.0
    let j = junk()
    print(a.sum().item())
    print(m.sum().item())
"#,
        "48 40 20 8 8 96 80 40 12 12",
    );
}

/// The analyses take such a name for a parameter, which nothing releases, so
/// it is left as it was where one of them might have lent from it: a list or a
/// struct made around it, a loop's name over that list, another name for it
/// in a loop or in a returned tuple.
#[test]
fn a_parameter_something_borrows_from_is_left_as_it_was() {
    prints(
        r#"struct Box:
    t: Tensor

fn held(x: Tensor) -> float:
    let acc = 0.0
    for i in range(3):
        let s = [x]
        let d = {"k": x}
        let b = Box(t=x)
        let x = x * 2.0
        let j = full([4], 99.0)
        acc = acc + s[0].sum().item() + d["k"].sum().item() + b.t.sum().item()
    return acc

fn walked(x: Tensor) -> float:
    x = x * 2.0
    let t = zeros([4])
    for t in [x]:
        let n = 1
    x = x * 3.0
    let j = full([4], 99.0)
    return t.sum().item()

let a = full([4], 1.0)
print(held(a))
print(walked(a))
print(a.sum().item())
"#,
        "84 8 4",
    );
}

/// A parameter declared with no type is kept without a reference, so whatever
/// may reach one is not lent such a name: the call of its function, directly,
/// through a typed parameter, a method or a function value. Nor is a nested
/// function that has a builtin's name.
#[test]
fn an_argument_a_callee_keeps_without_a_reference_is_not_released() {
    prints(
        r#"fn junk() -> float:
    let p = full([4], 99.0)
    let q = full([4], 77.0)
    return p.sum().item() + q.sum().item()

fn stash(l: list<Tensor>, v) -> int:
    l.append(v)
    return 0

fn forwarded(t: Tensor, l: list<Tensor>) -> int:
    return stash(l, t)

model H:
    xs: list<Tensor> = []

    fn keep(self, v) -> int:
        self.xs.append(v)
        return 0

fn kept(x: Tensor, l: list<Tensor>) -> float:
    let h = H()
    x = x * 2.0
    let a = stash(l, x)
    x = x * 3.0
    let b = forwarded(x, l)
    x = x * 5.0
    let g = stash
    let c = g(l, x)
    x = x * 2.0
    let d = h.keep(x)
    x = x * 7.0
    let j = junk()
    let held = l[0].sum().item() + l[1].sum().item() + l[2].sum().item()
    return held + h.xs[0].sum().item() + x.sum().item()

fn nested(x: Tensor, out: list<list<Tensor>>):
    fn stack(l: list<Tensor>, o: list<list<Tensor>>) -> int:
        o.append(l)
        return 0
    x = x * 2.0
    let r = stack([x], out)
    x = x * 3.0

let a = full([4], 1.0)
let l: list<Tensor> = []
print(kept(a, l))
let out: list<list<Tensor>> = []
nested(a, out)
let j = junk()
print(out[0][0].sum().item())
print(a.sum().item())
"#,
        "2072 8 4",
    );
}

/// A method that runs off its end releases the parameters it took a reference
/// for, and no other local: one may hold a tensor without a reference.
#[test]
fn a_method_running_off_its_end_keeps_its_other_locals() {
    prints(
        r#"fn junk() -> float:
    let p = full([4], 99.0)
    let q = full([4], 77.0)
    return p.sum().item() + q.sum().item()

fn stash(l: list<Tensor>, v):
    l.append(v)

model M:
    n: int = 0

    fn keep(self, l: list<Tensor>, x: Tensor):
        x = x * 2.0
        let y = ones([4]) * 6.0
        stash(l, y)

    fn walk(self, xs):
        for v in xs:
            let u = v

    fn call(self, x):
        let g = || x
        let u: Tensor = g()

let m = M()
let a = ones([4])
let l: list<Tensor> = []
m.keep(l, a)
let xs = [full([4], 2.0)]
m.walk(xs)
m.call(a)
let j = junk()
print(l[0].sum().item())
print(xs[0].sum().item())
print(a.sum().item())
"#,
        "24 8 4",
    );
}

/// Some expressions give the very tensor they are given: a second name bound
/// to one of them is another name for the parameter's tensor.
#[test]
fn another_expression_for_the_same_tensor_is_followed() {
    prints(
        r#"fn junk() -> float:
    let p = full([4], 99.0)
    let q = full([4], 77.0)
    return p.sum().item() + q.sum().item()

fn ident(t: Tensor) -> Tensor:
    return t

fn rev(t) -> list<Tensor>:
    return reversed([t])

model I:
    n: int = 0

    fn same(self, t: Tensor) -> Tensor:
        return t

fn method(x: Tensor, out: list<list<Tensor>>):
    x = x * 2.0
    let s = x.contiguous()
    out.append(reversed([s]))
    x = x * 3.0

fn builtin(x: Tensor, out: list<list<Tensor>>):
    x = x * 3.0
    let s = contiguous(x)
    out.append(reversed([s]))
    x = x * 3.0

fn piped(x: Tensor, out: list<list<Tensor>>):
    x = x * 4.0
    let s = x |> contiguous
    out.append(reversed([s]))
    x = x * 3.0

fn transposed(x: Tensor, out: list<list<Tensor>>):
    x = x * 5.0
    let s = x.T
    out.append([s, s][0:1])
    x = x * 3.0

fn moved(x: Tensor, out: list<list<Tensor>>):
    x = x * 6.0
    let s = x.to(f32)
    out.append(reversed([s]))
    x = x * 3.0

fn cast(x: Tensor, out: list<list<Tensor>>):
    x = x * 7.0
    let s = cast_like(x, x)
    out.append(reversed([s]))
    x = x * 3.0

fn halved(x: Tensor, out: list<list<Tensor>>):
    x = x * 8.0
    let s = half_to_f32(x)
    out.append(reversed([s]))
    x = x * 3.0

fn unnamed(x: Tensor, out: list<list<Tensor>>):
    x = x * 9.0
    out.append(reversed([x.contiguous()]))
    x = x * 3.0

fn wrapped(x: Tensor, out: list<list<Tensor>>):
    x = x * 10.0
    let s = x.contiguous()
    out.append(rev(s))
    x = x * 3.0

fn returned(x: Tensor, out: list<list<Tensor>>):
    x = x * 11.0
    let s = ident(x)
    out.append(reversed([s]))
    x = x * 3.0

fn returned_by_method(x: Tensor, out: list<list<Tensor>>):
    let m = I()
    x = x * 12.0
    let s = m.same(x)
    out.append(reversed([s]))
    x = x * 3.0

let a = full([4], 1.0)
let out: list<list<Tensor>> = []
method(a, out)
builtin(a, out)
piped(a, out)
transposed(a, out)
moved(a, out)
cast(a, out)
halved(a, out)
unnamed(a, out)
wrapped(a, out)
returned(a, out)
returned_by_method(a, out)
let j = junk()
for held in out:
    print(held[0].sum().item())
print(a.sum().item())
"#,
        "8 12 16 20 24 28 32 36 40 44 48 4",
    );
}

/// A callee is lent such a name only where it is proven to keep nothing of it
/// and not to hand it back, whatever the reason it cannot be proven.
#[test]
fn a_callee_not_proven_to_let_go_of_the_tensor_is_not_lent_it() {
    prints(
        r#"fn junk() -> float:
    let p = full([4], 99.0)
    let q = full([4], 77.0)
    return p.sum().item() + q.sum().item()

model A:
    n: int = 1

    fn go(self, t: Tensor, h: list<(Tensor, int)>) -> int:
        let keep = |v| h.append((v, 1))
        keep(t)
        return 0

model B:
    n: int = 1

    fn go(self, t: Tensor, h: list<(Tensor, int)>) -> int:
        return 0

fn two_models(t: Tensor, a: A, h: list<(Tensor, int)>) -> int:
    return a.go(t, h)

fn wildcard(v: _, h: list<(Tensor, int)>) -> int:
    h.append((v, 1))
    return 0

fn to_wildcard(t: Tensor, h: list<(Tensor, int)>) -> int:
    return wildcard(t, h)

fn mapped(t: Tensor, h: list<(Tensor, int)>) -> int:
    let keep = |v| h.append((v, 1))
    let ys = map(keep, [t])
    return 0

fn looped(t: Tensor, h: list<(Tensor, int)>) -> int:
    let keep = |v| h.append((v, 1))
    for v in [t]:
        keep(v)
    return 0

fn f(x: Tensor, a: A, h: list<(Tensor, int)>) -> int:
    x = x * 2.0
    let n = two_models(x, a, h)
    x = x * 3.0
    let m = to_wildcard(x, h)
    x = x * 5.0
    let k = mapped(x, h)
    x = x * 7.0
    let l = looped(x, h)
    x = x * 11.0
    return 0

let h: list<(Tensor, int)> = []
let r = f(ones([4]), A(), h)
let j = junk()
for held in h:
    let (t, n) = held
    print(t.sum().item())
"#,
        "8 24 120 840",
    );
}

/// The same across modules: a callee whose body the module being compiled does
/// not have, a decorated one, and one reached by a module's other name.
#[test]
fn a_callee_in_another_module_is_judged_the_same_way() {
    prints_with(
        &[
            ("k.nsl", r#"fn keep(t, h: list<Tensor>):
    let u = t
    h.append(u)

fn mid(t: Tensor, h: list<Tensor>) -> int:
    keep(t, h)
    return 0
"#),
            ("m.nsl", r#"from k import mid

fn f(x: Tensor, h: list<Tensor>) -> int:
    x = x * 2.0
    let n = mid(x, h)
    x = x * 3.0
    return n
"#),
        ],
        r#"from m import f

let h: list<Tensor> = []
let r = f(ones([4]), h)
let j = full([4], 99.0)
print(h[0].sum().item())
"#,
        "8",
    );
    prints_with(
        &[("k.nsl", r#"@no_grad
fn keep(t, h: list<Tensor>):
    let u = t
    h.append(u)

fn mid(t: Tensor, h: list<Tensor>) -> int:
    keep(t, h)
    return 0
"#)],
        r#"from k import mid

fn f(x: Tensor, h: list<Tensor>) -> int:
    x = x * 2.0
    let n = mid(x, h)
    x = x * 3.0
    return n

let h: list<Tensor> = []
let r = f(ones([4]), h)
let j = full([4], 99.0)
print(h[0].sum().item())
"#,
        "8",
    );
    prints_with(
        &[("k.nsl", r#"fn deeper(t: Tensor, h: list<(Tensor, int)>) -> int:
    let keep = |v| h.append((v, 1))
    keep(t)
    return 0
"#)],
        r#"import k as kk

fn mid(t: Tensor, h: list<(Tensor, int)>) -> int:
    return kk.deeper(t, h)

fn f(x: Tensor, h: list<(Tensor, int)>) -> int:
    x = x * 2.0
    let n = mid(x, h)
    x = x * 3.0
    return n

let h: list<(Tensor, int)> = []
let r = f(ones([4]), h)
let j = full([4], 99.0)
let (t, n) = h[0]
print(t.sum().item())
"#,
        "8",
    );
}

/// The analysis judges a call by a nested function of a builtin's name even
/// where that function is out of scope.
#[test]
fn a_nested_function_with_a_builtins_name_does_not_vouch_for_another_callee() {
    prints(
        r#"fn mean(t, out: List<Tensor>) -> float:
    out.append(t)
    return 0.0

fn f(p: Tensor, out: List<Tensor>) -> float:
    if false:
        fn mean(t: Tensor, o: List<Tensor>) -> float:
            return 1.0
    return mean(p, out)

fn run(out: List<Tensor>, x: Tensor):
    x = x * 2.0
    let r = f(x, out)
    x = x * 2.0
    let junk = full([4], 99.0)
    print(out[0].sum().item())
    print(junk.sum().item())

let out: List<Tensor> = []
run(out, ones([4]))
"#,
        "8 396",
    );
}

/// An untyped caller can hand such a parameter a value that is no tensor.
#[test]
fn what_is_no_tensor_passes_through_such_a_parameter() {
    prints(
        r#"struct S:
    a: int
    b: int

fn f(x: Tensor, rebind: bool) -> int:
    if rebind:
        x = x * 2.0
    return 1

fn g(v) -> int:
    return f(v, false)

let s = S(a=5, b=6)
print(g(s))
print(s.a)
print(s.b)
"#,
        "1 5 6",
    );
}

#[test]
#[cfg(target_os = "linux")]
fn another_name_for_a_parameter_does_not_keep_the_callers_tensor() {
    runs_in_150_mb(
        r#"fn looped(x: Tensor, c: bool) -> float:
    for i in range(2):
        let y = x
    if c:
        x = x * 2.0
    return 1.0

fn paired(x: Tensor, c: bool) -> (Tensor, int):
    let y = x
    let g = |v| v + y
    if c:
        x = x + 1.0
    return (x, 1)

for i in range(300):
    let v = full([512, 512], 1.0)
    let r = looped(v, false)
    let (a, b) = paired(v, false)
print("done")
"#,
    );
}

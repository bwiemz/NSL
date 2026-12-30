//! Results that nothing owned, one for each run of the statement: unary minus
//! anywhere but a direct `let`, the value of `x |> f`, a comprehension written
//! as the argument of `tensor_cat` or `stack` (its list and its elements), and
//! the tensor a compound element store (`ws[0] -= g`) replaced, which kept the
//! whole list from being released.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the tensors are freed: every statement in them alone
//! needs more than the limit when it leaks.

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

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
fn runs_in_150_mb(source: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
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
        "{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

/// 1 MB tensors, 300 times over: 300 MB for each negation that is not freed.
#[test]
#[cfg(target_os = "linux")]
fn negated_tensors_are_freed() {
    runs_in_150_mb(
        r#"fn flip(t: Tensor) -> Tensor:
    return -t
fn total(t: Tensor) -> Tensor:
    return mean(t)
let x = ones([262144])
let y = x * 1.0
for i in range(300):
    let a = (-x).sum()
    y = -x
    y = y - (-x)
    let b = flip(x)
    let c = total(-x)
    let d = -x if i >= 0 else x * 2.0
    let e = (-exp(x)).sum()
    let f = (-(x * 2.0)).sum()
    let g = exp(abs(flip(x))).sum()
print("done")
"#,
    );
}

/// The result of a pipe, and the result of a call piped on.
#[test]
#[cfg(target_os = "linux")]
fn piped_results_are_freed() {
    runs_in_150_mb(
        r#"fn double(t: Tensor) -> Tensor:
    return t * 2.0
fn total(t: Tensor) -> Tensor:
    return mean(t)
fn four(t: Tensor) -> Tensor:
    return t |> double |> double
model Field:
    w: Tensor = ones([4, 262144])

    fn forward(self, x: Tensor) -> Tensor:
        return (x |> w) * 1.0
let m = Field()
let row = ones([1, 4])
let x = ones([262144])
let y = x * 1.0
for i in range(300):
    y = x |> double
    let a = (x |> double).sum()
    let b = four(x)
    let c = total(x |> double)
    let d = (x |> relu).sum()
    let e = (double(x) |> double).sum()
    let f = m.forward(row)
print("done")
"#,
    );
}

/// As multi-head attention writes it, and with elements that are views.
#[test]
#[cfg(target_os = "linux")]
fn comprehensions_given_to_cat_and_stack_are_freed() {
    runs_in_150_mb(
        r#"model Heads:
    w: Tensor = ones([4, 4])

    fn head(self, x: Tensor, h: int) -> Tensor:
        return x @ self.w * 0.25

    fn turned(self, x: Tensor, h: int) -> Tensor:
        return (x @ self.w).transpose(0, 1)

    fn forward(self, x: Tensor) -> Tensor:
        return tensor_cat([self.head(x, h) for h in range(4)], dim=1)

    fn views(self, x: Tensor) -> Tensor:
        return tensor_cat([self.turned(x, h) for h in range(4)], dim=1)
let m = Heads()
let x = ones([16384, 4])
for i in range(300):
    let a = m.forward(x)
    let b = m.views(x)
    let c = stack([x * 2.0 for h in range(4)], 0)
    let d = tensor_cat([-x for h in range(4)], 0)
    let e = tensor_cat([(x * 2.0).reshape([65536]) for h in range(4)], 0)
print("done")
"#,
    );
}

/// At the top level and in a function called over and over.
#[test]
#[cfg(target_os = "linux")]
fn a_list_updated_element_by_element_is_freed_with_its_tensors() {
    runs_in_150_mb(
        r#"fn step(g: Tensor) -> Tensor:
    let ws = [ones([262144]), ones([262144])]
    ws[0] -= g
    return ws[0] * 1.0
let g = ones([262144])
let subtracted = [ones([262144])]
let added = [ones([262144])]
let scaled = [ones([262144])]
let divided = [ones([262144])]
for i in range(300):
    subtracted[0] -= g * 0.001
    added[0] += 1.0
    scaled[-1] *= g
    divided[i % 1] /= 1.0
    let a = step(g)
print("done")
"#,
    );
}

/// The same results made while the tape records.
#[test]
#[cfg(target_os = "linux")]
fn they_are_freed_inside_grad_blocks() {
    runs_in_150_mb(
        r#"fn square(t: Tensor) -> Tensor:
    return t * t
let w = ones([262144]) * 0.5
for i in range(300):
    let (loss0, g0) = grad(w):
        sum(-w)
    let (loss1, g1) = grad(w):
        sum(exp(-w)) - (-sum(w))
    let (loss2, g2) = grad(w):
        let y = w |> square
        sum(y)
    let (loss3, g3) = grad(w):
        (w |> square).sum()
    let (loss4, g4) = grad(w):
        sum(tensor_cat([w * 2.0 for h in range(2)], 0))
print("done")
"#,
    );
}

/// What the program still holds is not freed: negated, piped, concatenated and
/// updated tensors that are stored in containers, bound to names and returned,
/// and functions that hand back what they were given.
#[test]
fn tensors_still_held_survive() {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(
        dir.path(),
        r#"model Box:
    w: Tensor = ones([2])
    items: List<Tensor> = []

    fn keep(self, t: Tensor):
        self.items.append(t)

    fn view(self, x: Tensor, h: int) -> Tensor:
        return x.reshape([2])

    fn lend(self, x: Tensor, h: int) -> Tensor:
        return self.w

    fn back(self, x: Tensor, h: int) -> Tensor:
        return x

    fn joined(self, x: Tensor) -> Tensor:
        let a = tensor_cat([self.view(x, h) for h in range(2)], dim=0)
        let b = tensor_cat([self.lend(x, h) for h in range(2)], dim=0)
        let c = tensor_cat([self.back(x, h) for h in range(2)], dim=0)
        return a + b + c

struct Pair:
    a: Tensor
    b: Tensor

fn same(t: Tensor) -> Tensor:
    return t

fn double(t: Tensor) -> Tensor:
    return t * 2.0

fn first(xs: List<Tensor>) -> Tensor:
    return xs[0]

fn push(xs: List<Tensor>, t: Tensor):
    xs.append(t)

fn total(xs: List<Tensor>) -> float:
    let t = 0.0
    for v in xs:
        let junk = ones([2]) * 100.0
        t = t + v.sum().item() + junk.sum().item() * 0.0
    return t

fn negations(a: Tensor):
    let xs: List<Tensor> = []
    let pairs: List<Pair> = []
    let d: Dict<str, Tensor> = {}
    let b = Box()
    let store = push
    let capture = |v: Tensor| xs.append(v)
    let kept = -a
    for i in range(3):
        push(xs, -a)
        store(xs, -a)
        capture(-a)
        b.keep(-a)
        xs.append(-a)
        xs.append(same(-a))
        xs.append(-a if i > 0 else a)
        pairs.append(Pair(-a, -(-a)))
        d["k" + str(i)] = -a
        b.w = -a
        let y = -a
        kept = y
    let t = total(xs) + total(b.items) + b.w.sum().item() + kept.sum().item()
    for p in pairs:
        t = t + p.a.sum().item() + p.b.sum().item()
    for i in range(3):
        t = t + d["k" + str(i)].sum().item()
    print(t)

fn pipes(a: Tensor):
    let xs: List<Tensor> = []
    let held = [a * 1.0]
    let same_value = |v| v
    let kept = a * 1.0
    for i in range(3):
        let y = a |> same
        xs.append(y)
        xs.append(a |> same)
        xs.append(a |> double |> double)
        xs.append(double(a) |> relu)
        xs.append(-a |> same)
        xs.append(a |> same_value)
        kept = held |> first
        kept = a |> same_value
        kept = a |> same
        if i > 0:
            let z = held |> first
            let w = a |> same
            xs.append(z)
            xs.append(w)
        print((a |> same).sum())
        print((held |> first).sum())
    print(total(xs) + a.sum().item() + held[0].sum().item() + kept.sum().item())

fn comprehensions(x: Tensor):
    let m = Box()
    let pair = [x * 2.0, x * 3.0]
    let same_value = |v| v
    for i in range(3):
        print(m.joined(x))
        print(tensor_cat([same(x) for h in range(2)], dim=0))
        print(tensor_cat([pair[h] for h in range(2)], dim=0))
        print(tensor_cat([t for t in pair], dim=0))
        print(tensor_cat([same_value(x) for h in range(2)], dim=0))
        print(tensor_cat([x |> same_value for h in range(2)], dim=0))
        print(tensor_cat([x.contiguous() for h in range(2)], dim=0))
        print(stack([x if h > 0 else x * 2.0 for h in range(2)], 0))
    print(x.sum().item() + pair[0].sum().item() + pair[1].sum().item() + m.w.sum().item())

fn updates(a: Tensor):
    let g = ones([2]) * 0.5
    let ws = [a * 1.0, a * 2.0]
    let shared = [a, g]
    for i in range(3):
        ws[0] -= g
        ws[-1] += 1.0
        ws[i % 2] *= g
        ws[0] += ws[0]
        ws[1] -= ws[0]
        ws[0] += a
        ws[0] -= -a
        shared[0] -= g
        shared[1] += a
        ws.append(a * 1.0)
        ws[len(ws) - 1] /= g
    let last = ws[0]
    ws[0] -= g
    print(total(ws) + total(shared) + last.sum().item() + a.sum().item() + g.sum().item())

fn main():
    let a = ones([2]) * 3.0
    negations(a)
    pipes(a)
    comprehensions(a)
    updates(a)
    print(a)

main()
"#,
        &["run"],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        r#"-144
6.0
6.0
6.0
6.0
6.0
6.0
186
tensor([7.0, 7.0, 7.0, 7.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([6.0, 6.0, 9.0, 9.0])
tensor([6.0, 6.0, 9.0, 9.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([[6.0, 6.0], [3.0, 3.0]])
tensor([7.0, 7.0, 7.0, 7.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([6.0, 6.0, 9.0, 9.0])
tensor([6.0, 6.0, 9.0, 9.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([[6.0, 6.0], [3.0, 3.0]])
tensor([7.0, 7.0, 7.0, 7.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([6.0, 6.0, 9.0, 9.0])
tensor([6.0, 6.0, 9.0, 9.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([[6.0, 6.0], [3.0, 3.0]])
38
107.5
tensor([3.0, 3.0])
"#,
    );
}

/// Gradients through negations, pipes and comprehensions are the same as
/// written without them.
#[test]
fn gradients_are_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(
        dir.path(),
        r#"fn square(t: Tensor) -> Tensor:
    return t * t

let w = ones([2]) * 3.0
for i in range(3):
    let (a, da) = grad(w):
        sum(-w)
    let (b, db) = grad(w):
        -sum(w |> square)
    let (c, dc) = grad(w):
        sum(tensor_cat([-w * float(h) for h in range(3)], 0))
    let (d, dd) = grad(w):
        let y = w |> square
        sum(y) - sum(-w)
    print(a)
    print(da)
    print(b)
    print(db)
    print(c)
    print(dc)
    print(d)
    print(dd)
"#,
        &["run"],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let once = "-6.0\ntensor([-1.0, -1.0])\n-18.0\ntensor([-6.0, -6.0])\n-18.0\n\
                tensor([-3.0, -3.0])\n24.0\ntensor([7.0, 7.0])\n";
    assert_eq!(String::from_utf8_lossy(&out.stdout), once.repeat(3));
}

/// A pipe into a view of its own, and a comprehension of such views.
#[test]
#[cfg(target_os = "linux")]
fn piped_views_are_freed() {
    runs_in_150_mb(
        r#"fn flat(t: Tensor) -> Tensor:
    return (t * 2.0).reshape([262144])
let x = ones([2, 131072])
let y = x |> flat
for i in range(300):
    y = x |> flat
    let a = (x |> flat).sum()
    let b = tensor_cat([x |> flat for h in range(2)], 0)
print("done")
"#,
    );
}

/// `x |> w` with a model's tensor field is a matmul the checker does not type:
/// what stores it takes no reference, so the statement must not release it.
#[test]
fn a_pipe_into_a_model_field_keeps_its_result() {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(
        dir.path(),
        r#"model Field:
    w: Tensor = ones([4, 4]) * 0.5

    fn pair(self, x: Tensor) -> (Tensor, Tensor):
        return (x |> w, x |> w)

    fn joined(self, x: Tensor) -> Tensor:
        return tensor_cat([x |> w for i in range(3)], 0)
let m = Field()
let row = ones([1, 4])
for i in range(3):
    let (a, b) = m.pair(row)
    let c = m.joined(row)
    print(a.sum().item(), b.sum().item(), c.sum().item(), m.w.sum().item())
"#,
        &["run"],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "8 8 24 8\n".repeat(3));
}

/// `lent` is typed to return a tensor but hands on what a function value gave
/// back with no reference of its own, so a pipe into it, or into a function
/// passing that on, has nothing to release.
#[test]
fn a_pipe_releases_nothing_it_was_only_lent() {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(
        dir.path(),
        r#"fn lent(v: Tensor) -> Tensor:
    let g = |a| a
    return g(v)

fn on(v: Tensor) -> Tensor:
    return lent(v)

fn kept(v: Tensor) -> (Tensor, int):
    let y = v |> on
    return (y, 1)

let x = arange(0, 4) * 1.0
for i in range(3):
    let a = (x |> on).sum().item()
    let (b, n) = kept(x)
    let c = tensor_cat([x |> on for j in range(3)], 0)
    let d = tensor_cat([on(x) for j in range(3)], 0)
    print(a, b.sum().item(), c.sum().item(), d.sum().item(), x.sum().item())
print(x.sum().item())
"#,
        &["run"],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let expected = "6 6 18 18 6\n".repeat(3) + "6\n";
    assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
}

/// A shape, a rank or one element read straight out of a call's result: 1 MB
/// tensors, 300 times over, for each form.
#[test]
#[cfg(target_os = "linux")]
fn tensors_read_in_place_are_freed() {
    runs_in_150_mb(
        r#"fn mk() -> Tensor:
    return ones([512, 512])
let total = 0
for i in range(300):
    total += mk().shape[0] + mk().ndim
    let a = mk()[i, 0] + (mk())[0, i]
    let s = mk().shape
    if mk().shape[1] > 0 and mk()[0, 0] > 0.0:
        total += 1
    let b = 1.0 if mk().ndim == 2 else mk()[1, 1]
    while mk().shape[0] < 0:
        total += 1
    let c = [mk()[j, j] for j in range(1)]
print(total, mk().shape, mk()[1, 2])
print("done")
"#,
    );
}

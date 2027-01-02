//! Tensors a function or method of another module is handed, or hands back, are
//! released by what that module's own compile proved of it (with its types):
//! the caller has the body but not the types, and took nothing for released.
//!
//! Releasing too much is the worse failure, so most of this file is libraries
//! that keep what they are given or hand it back. The programs run with
//! `MALLOC_PERTURB_`, under which freed memory is overwritten at once, and
//! allocate tensors of the same size before reading what was kept. Their
//! expected output is what the compiler printed before it released anything
//! across modules.
//!
//! The memory test runs built programs under an address-space limit that they
//! can only meet when the tensors are released.

use std::path::Path;
use std::process::{Command, Output};

fn stdlib() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib")
}

/// Runs `nsl` on `source`, written beside the modules `libs` it imports.
fn nsl(dir: &Path, libs: &[(&str, &str)], source: &str, args: &[&str]) -> Output {
    for (name, text) in libs {
        std::fs::write(dir.join(format!("{name}.nsl")), text).unwrap();
    }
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

#[track_caller]
fn prints(libs: &[(&str, &str)], source: &str, args: &[&str], expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), libs, source, args);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{:?}\n{stdout}\n{}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(stdout.trim_end(), expected, "program:\n{source}");
}

#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb(libs: &[(&str, &str)], source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let args = ["build", "-o", program.to_str().unwrap()];
    let out = nsl(dir.path(), libs, source, &args);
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
        out.status.success() && String::from_utf8_lossy(&out.stdout).trim_end() == expected,
        "{:?}\n{}\n{}\nprogram:\n{source}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

const KEEPERS: &str = r#"struct Holder:
    t: Tensor

model Keeper:
    saved: Tensor = ones([4])
    cache: list<Tensor> = []

    fn give_field(self, c: Tensor) -> Tensor:
        return self.saved
    fn give_arg(self, c: Tensor) -> Tensor:
        return c
    fn give_view(self, c: Tensor) -> Tensor:
        return c.reshape([2, 2])
    fn give_to(self, c: Tensor) -> Tensor:
        return c.to(f32)
    fn maybe(self, c: Tensor, new: bool) -> Tensor:
        if new:
            return c * 2.0
        return c
    fn store_field(self, c: Tensor) -> Tensor:
        self.saved = c
        return c * 2.0
    fn append(self, c: Tensor) -> Tensor:
        self.cache.append(c)
        return c * 2.0
    fn cache_new(self, c: Tensor) -> Tensor:
        let y = c * 3.0
        self.cache.append(y)
        return y
    fn cached(self) -> Tensor:
        return self.cache[len(self.cache) - 1]
    fn pair_arg(self, c: Tensor) -> (Tensor, Tensor):
        return (c, c * 2.0)
    fn pair_field(self, c: Tensor) -> (Tensor, Tensor):
        return (self.saved, c * 2.0)
    fn pair_new(self, c: Tensor) -> (Tensor, Tensor):
        return (c * 1.0, c * 2.0)
    fn fresh(self, c: Tensor) -> Tensor:
        return c * 2.0

fn fgive_arg(c: Tensor) -> Tensor:
    return c

fn fgive_view(c: Tensor) -> Tensor:
    return c.reshape([4])

fn fnew(c: Tensor) -> Tensor:
    return c + 1.0

fn fpair(c: Tensor) -> (Tensor, Tensor):
    return (c, c + 1.0)

fn fpair_new(c: Tensor) -> (Tensor, Tensor):
    return (c * 1.0, c + 1.0)

fn fstore(xs: list<Tensor>, c: Tensor) -> Tensor:
    xs.append(c)
    return c * 1.0

fn fdict(d: dict<str, Tensor>, c: Tensor) -> Tensor:
    d["x"] = c
    return c * 1.0

fn fstruct(c: Tensor) -> Holder:
    return Holder(t=c)

fn flambda(c: Tensor) -> (int) -> Tensor:
    return |i: int| c * float(i)

fn fvalue(f: (Tensor) -> Tensor, c: Tensor) -> Tensor:
    return f(c)

fn fview_of_new(c: Tensor) -> Tensor:
    let y = c * 2.0
    return y.reshape([4])

@no_grad
fn ng_give_arg(c: Tensor) -> Tensor:
    return c

@no_grad
fn ng_pair(c: Tensor) -> (Tensor, Tensor):
    return (c, c * 2.0)
"#;

const WRAPPERS: &str = r#"from lib_a import fgive_arg, fnew, fpair, Keeper

fn dwrap_new(c: Tensor) -> Tensor:
    return fnew(c)

fn dwrap_arg(c: Tensor) -> Tensor:
    return fgive_arg(c)

fn dpair(c: Tensor) -> (Tensor, Tensor):
    let (a, b) = fpair(c)
    return (a, b)

fn dslots(c: Tensor) -> Tensor:
    let ks = [zeros([4])]
    ks[0] = fgive_arg(c)
    ks[0] = fnew(ks[0])
    ks[0] = fgive_arg(ks[0])
    ks[0] = fnew(ks[0])
    return ks[0] * 1.0

fn dmethod(k: Keeper, c: Tensor) -> Tensor:
    let ks = [zeros([4])]
    ks[0] = k.give_arg(c)
    ks[0] = k.give_field(c)
    ks[0] = k.fresh(ks[0])
    ks[0] = full([4], 0.0)
    return c * 1.0
"#;

/// Every way a library keeps or hands back what it is given: its argument, a
/// view of it, a field, a list, a dict, a struct, a closure, a function value,
/// a position of a tuple, and the same through a second library and a pipe.
#[test]
fn a_tensor_another_module_keeps_is_not_released() {
    prints(
        &[("lib_a", KEEPERS), ("lib_d", WRAPPERS)],
        r#"from lib_a import Keeper, Holder, fgive_arg, fgive_view, fnew, fpair, fpair_new, fstore, fdict, fstruct, flambda, fvalue, fview_of_new, ng_give_arg, ng_pair
from lib_d import dwrap_new, dwrap_arg, dpair, dslots, dmethod

fn churn() -> float:
    let s = 0.0
    for i in range(8):
        let a = full([4], 999.0)
        let b = full([2, 2], 998.0)
        s += sum(a).item() + sum(b).item()
    return s

fn slot_rounds(k: Keeper, r: int) -> float:
    let total = 0.0
    let held = full([4], float(r + 1))
    let ks = [zeros([4])]
    ks[0] = k.give_arg(held)
    ks[0] = k.give_arg(ks[0])
    ks[0] = full([4], 5.0)
    total += churn()
    print(held)
    ks[0] = k.give_view(held)
    ks[0] = full([4], 5.0)
    total += churn()
    print(held)
    ks[0] = k.give_to(held)
    ks[0] = full([4], 5.0)
    total += churn()
    print(held)
    ks[0] = k.maybe(held, false)
    ks[0] = k.maybe(ks[0], false)
    ks[0] = full([4], 5.0)
    total += churn()
    print(held)
    ks[0] = k.maybe(held, true)
    ks[0] = k.maybe(ks[0], false)
    print(ks[0])
    ks[0] = fgive_arg(held)
    ks[0] = fgive_view(ks[0])
    ks[0] = full([4], 5.0)
    total += churn()
    print(held)
    ks[0] = k.give_field(held)
    ks[0] = full([4], 6.0)
    total += churn()
    print(k.saved)
    ks[0] = full([4], float(r + 10))
    let y = k.store_field(ks[0])
    ks[0] = full([4], 7.0)
    total += churn()
    print(k.saved)
    print(y)
    ks[0] = full([4], float(r + 20))
    let y2 = k.append(ks[0])
    ks[0] = full([4], 7.0)
    total += churn()
    print(k.cached())
    print(y2)
    ks[0] = k.cache_new(ks[0])
    ks[0] = full([4], 8.0)
    total += churn()
    print(k.cached())
    let (a, b) = k.pair_arg(held)
    ks[0] = a
    ks[0] = b
    ks[0] = full([4], 9.0)
    total += churn()
    print(held)
    print(a)
    let (c, d) = k.pair_field(held)
    ks[0] = c
    ks[0] = d
    ks[0] = full([4], 9.0)
    total += churn()
    print(k.saved)
    print(c)
    let (e, f) = k.pair_new(held)
    ks[0] = e
    ks[0] = f
    ks[0] = full([4], 9.0)
    total += churn()
    print(e)
    print(f)
    let (g, h) = fpair(held)
    ks[0] = g
    ks[0] = h
    ks[0] = full([4], 9.0)
    total += churn()
    print(g)
    print(held)
    return total

fn store_rounds(k: Keeper, r: int) -> float:
    let total = 0.0
    let ks = [zeros([4])]
    let xs = [zeros([4])]
    ks[0] = full([4], float(r + 30))
    let y = fstore(xs, ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(xs[1])
    let d: dict<str, Tensor> = {"x": zeros([4])}
    ks[0] = full([4], float(r + 40))
    let y2 = fdict(d, ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(d["x"])
    ks[0] = full([4], float(r + 50))
    let box = fstruct(ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(box.t)
    ks[0] = full([4], float(r + 60))
    let lam = flambda(ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(lam(2))
    ks[0] = full([4], float(r + 70))
    let v = fvalue(fgive_arg, ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(v)
    ks[0] = fview_of_new(ks[0])
    ks[0] = fview_of_new(ks[0])
    total += churn()
    print(ks[0])
    let held = full([4], float(r + 80))
    ks[0] = ng_give_arg(held)
    ks[0] = full([4], 1.0)
    let (a, b) = ng_pair(held)
    ks[0] = a
    ks[0] = b
    ks[0] = full([4], 1.0)
    total += churn()
    print(held)
    print(a)
    return total

fn temp_rounds(k: Keeper, r: int) -> float:
    let total = 0.0
    let a = k.give_arg(full([4], float(r + 1)))
    let b = k.give_view(full([4], float(r + 2)))
    let c = fgive_arg(full([4], float(r + 3)))
    let d = k.store_field(full([4], float(r + 4)))
    let e = fstruct(full([4], float(r + 5)))
    let f = flambda(full([4], float(r + 6)))
    let g = k.append(full([4], float(r + 7)))
    total += churn()
    print(a)
    print(b)
    print(c)
    print(k.saved)
    print(d)
    print(e.t)
    print(f(3))
    print(k.cached())
    print(g)
    print(k.fresh(full([4], float(r))))
    print(fnew(full([4], float(r))))
    return total

fn pipe_rounds(k: Keeper, r: int) -> float:
    let total = 0.0
    let held = full([4], float(r + 1))
    let p = held |> fgive_arg
    let q = held |> fnew
    let s = full([4], float(r + 2)) |> fgive_arg
    let ks = [zeros([4])]
    ks[0] = held |> fgive_arg
    ks[0] = full([4], 1.0)
    ks[0] = held |> fnew
    ks[0] = ks[0] |> fnew
    let xs = [held |> fnew, held |> fgive_arg, q |> fnew]
    let d: dict<str, Tensor> = {"p": held |> fgive_arg, "q": held |> fnew}
    let box = Holder(t=held |> fgive_arg)
    let box2 = Holder(t=held |> fnew)
    k.saved = held |> fnew
    total += churn()
    print(held)
    print(p)
    print(q)
    print(s)
    print(ks[0])
    print(xs[0])
    print(xs[1])
    print(xs[2])
    print(d["p"])
    print(d["q"])
    print(box.t)
    print(box2.t)
    print(k.saved)
    return total

fn wrap_rounds(k: Keeper, r: int) -> float:
    let total = 0.0
    let held = full([4], float(r + 1))
    let ks = [zeros([4])]
    ks[0] = dwrap_arg(held)
    ks[0] = full([4], 1.0)
    ks[0] = dwrap_new(held)
    ks[0] = dwrap_new(ks[0])
    total += churn()
    print(held)
    print(ks[0])
    let (a, b) = dpair(held)
    ks[0] = a
    ks[0] = b
    ks[0] = full([4], 2.0)
    total += churn()
    print(held)
    print(a)
    print(dslots(held))
    print(held)
    print(dmethod(k, held))
    print(held)
    print(k.saved)
    return total

fn main():
    let k = Keeper()
    let total = 0.0
    for r in range(2):
        total += slot_rounds(k, r)
        total += store_rounds(k, r)
        total += temp_rounds(k, r)
        total += pipe_rounds(k, r)
        total += wrap_rounds(k, r)
    print(total)
main()
"#,
        &["run"],
        r#"tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([10.0, 10.0, 10.0, 10.0])
tensor([20.0, 20.0, 20.0, 20.0])
tensor([20.0, 20.0, 20.0, 20.0])
tensor([40.0, 40.0, 40.0, 40.0])
tensor([21.0, 21.0, 21.0, 21.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([10.0, 10.0, 10.0, 10.0])
tensor([10.0, 10.0, 10.0, 10.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([30.0, 30.0, 30.0, 30.0])
tensor([40.0, 40.0, 40.0, 40.0])
tensor([50.0, 50.0, 50.0, 50.0])
tensor([120.0, 120.0, 120.0, 120.0])
tensor([70.0, 70.0, 70.0, 70.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([80.0, 80.0, 80.0, 80.0])
tensor([80.0, 80.0, 80.0, 80.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([[2.0, 2.0], [2.0, 2.0]])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([8.0, 8.0, 8.0, 8.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([18.0, 18.0, 18.0, 18.0])
tensor([7.0, 7.0, 7.0, 7.0])
tensor([14.0, 14.0, 14.0, 14.0])
tensor([0.0, 0.0, 0.0, 0.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([11.0, 11.0, 11.0, 11.0])
tensor([22.0, 22.0, 22.0, 22.0])
tensor([21.0, 21.0, 21.0, 21.0])
tensor([42.0, 42.0, 42.0, 42.0])
tensor([21.0, 21.0, 21.0, 21.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([11.0, 11.0, 11.0, 11.0])
tensor([11.0, 11.0, 11.0, 11.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([31.0, 31.0, 31.0, 31.0])
tensor([41.0, 41.0, 41.0, 41.0])
tensor([51.0, 51.0, 51.0, 51.0])
tensor([122.0, 122.0, 122.0, 122.0])
tensor([71.0, 71.0, 71.0, 71.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([81.0, 81.0, 81.0, 81.0])
tensor([81.0, 81.0, 81.0, 81.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([[3.0, 3.0], [3.0, 3.0]])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([10.0, 10.0, 10.0, 10.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([21.0, 21.0, 21.0, 21.0])
tensor([8.0, 8.0, 8.0, 8.0])
tensor([16.0, 16.0, 16.0, 16.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([3.0, 3.0, 3.0, 3.0])
3067392"#,
    );
}

/// A library that passes what it is given on to another library's function or
/// method, which keeps it or hands it back, applied to a list slot's own value
/// and to temporaries; also a method that does so through `self`, by a name
/// two models declare.
#[test]
fn what_a_wrapped_callee_keeps_is_not_released() {
    prints(
        &[
            (
                "lib_k",
                r#"struct Box:
    t: Tensor

model Twin:
    fn stow(self, c: Tensor) -> Tensor:
        return c * 1.0
    fn back(self, c: Tensor) -> Tensor:
        return c * 1.0

model K:
    held: Tensor = ones([4])
    seen: list<Tensor> = []

    fn stow(self, c: Tensor) -> Tensor:
        self.held = c
        return c * 2.0
    fn note(self, c: Tensor) -> Tensor:
        self.seen.append(c)
        return c * 2.0
    fn noted(self) -> Tensor:
        return self.seen[len(self.seen) - 1]
    fn closed(self, c: Tensor) -> (int) -> Tensor:
        return |i: int| c * float(i)
    fn boxed(self, c: Tensor) -> Box:
        return Box(t=c)
    fn back(self, c: Tensor) -> Tensor:
        return c
    fn stow_by_self(self, c: Tensor) -> Tensor:
        return self.stow(c)
    fn back_by_self(self, c: Tensor) -> Tensor:
        return self.back(c)
    fn shaped(self, c: Tensor) -> Tensor:
        return c.reshape([2, 2])

fn back(c: Tensor) -> Tensor:
    return c

fn note_in(xs: list<Tensor>, c: Tensor) -> Tensor:
    xs.append(c)
    return c * 2.0

fn closed(c: Tensor) -> (int) -> Tensor:
    return |i: int| c * float(i)
"#,
            ),
            (
                "lib_w",
                r#"from lib_k import K, Box, back, note_in, closed

fn w_stow(k: K, c: Tensor) -> Tensor:
    return k.stow(c)

fn w_note(k: K, c: Tensor) -> Tensor:
    return k.note(c)

fn w_back(k: K, c: Tensor) -> Tensor:
    return k.back(c)

fn w_shaped(k: K, c: Tensor) -> Tensor:
    return k.shaped(c)

fn w_free_back(c: Tensor) -> Tensor:
    return back(c)

fn w_free_note(xs: list<Tensor>, c: Tensor) -> Tensor:
    return note_in(xs, c)

fn w_closed(k: K, c: Tensor) -> (int) -> Tensor:
    return k.closed(c)

fn w_boxed(k: K, c: Tensor) -> Box:
    return k.boxed(c)

fn w_free_closed(c: Tensor) -> (int) -> Tensor:
    return closed(c)
"#,
            ),
        ],
        r#"from lib_k import K, Box
from lib_w import w_stow, w_note, w_back, w_shaped, w_free_back, w_free_note, w_closed, w_boxed, w_free_closed

fn churn() -> float:
    let s = 0.0
    for i in range(8):
        let a = full([4], 999.0)
        let b = full([2, 2], 998.0)
        s += sum(a).item() + sum(b).item()
    return s

fn slots(k: K, r: int) -> float:
    let total = 0.0
    let ks = [zeros([4])]
    ks[0] = full([4], float(r + 2))
    let a = w_stow(k, ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(k.held)
    ks[0] = full([4], float(r + 3))
    ks[0] = w_stow(k, ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(k.held)
    ks[0] = full([4], float(r + 4))
    ks[0] = w_note(k, ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(k.noted())
    let held = full([4], float(r + 5))
    ks[0] = w_back(k, held)
    ks[0] = w_back(k, ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(held)
    ks[0] = w_shaped(k, held)
    ks[0] = full([4], 1.0)
    total += churn()
    print(held)
    ks[0] = w_free_back(held)
    ks[0] = w_free_back(ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(held)
    let xs = [zeros([4])]
    ks[0] = full([4], float(r + 6))
    ks[0] = w_free_note(xs, ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(xs[1])
    ks[0] = full([4], float(r + 12))
    let lam = w_closed(k, ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(lam(2))
    ks[0] = full([4], float(r + 13))
    let box = w_boxed(k, ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(box.t)
    ks[0] = full([4], float(r + 14))
    let lam2 = w_free_closed(ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(lam2(3))
    return total

fn temporaries(k: K, r: int) -> float:
    let total = 0.0
    let a = w_stow(k, full([4], float(r + 7)))
    total += churn()
    print(k.held)
    let b = w_note(k, full([4], float(r + 8)))
    total += churn()
    print(k.noted())
    let c = w_back(k, full([4], float(r + 9)))
    let d = w_shaped(k, full([4], float(r + 10)))
    let e = w_free_back(full([4], float(r + 11)))
    total += churn()
    print(c)
    print(d)
    print(e)
    let f = k.stow_by_self(full([4], float(r + 15)))
    total += churn()
    print(k.held)
    let g = k.back_by_self(full([4], float(r + 16)))
    total += churn()
    print(g)
    return total

fn main():
    let k = K()
    let total = 0.0
    for r in range(2):
        total += slots(k, r)
        total += temporaries(k, r)
    print(total)
main()
"#,
        &["run"],
        r#"tensor([2.0, 2.0, 2.0, 2.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([24.0, 24.0, 24.0, 24.0])
tensor([13.0, 13.0, 13.0, 13.0])
tensor([42.0, 42.0, 42.0, 42.0])
tensor([7.0, 7.0, 7.0, 7.0])
tensor([8.0, 8.0, 8.0, 8.0])
tensor([9.0, 9.0, 9.0, 9.0])
tensor([[10.0, 10.0], [10.0, 10.0]])
tensor([11.0, 11.0, 11.0, 11.0])
tensor([15.0, 15.0, 15.0, 15.0])
tensor([16.0, 16.0, 16.0, 16.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([7.0, 7.0, 7.0, 7.0])
tensor([26.0, 26.0, 26.0, 26.0])
tensor([14.0, 14.0, 14.0, 14.0])
tensor([45.0, 45.0, 45.0, 45.0])
tensor([8.0, 8.0, 8.0, 8.0])
tensor([9.0, 9.0, 9.0, 9.0])
tensor([10.0, 10.0, 10.0, 10.0])
tensor([[11.0, 11.0], [11.0, 11.0]])
tensor([12.0, 12.0, 12.0, 12.0])
tensor([16.0, 16.0, 16.0, 16.0])
tensor([17.0, 17.0, 17.0, 17.0])
1917120"#,
    );
}

const CHURN: &str = r#"fn churn() -> float:
    let s = 0.0
    for i in range(8):
        let a = full([4], 999.0)
        s += sum(a).item()
    return s
"#;

const NEW_RESULTS: &str = r#"model M:
    w: Tensor = ones([4])
    fn grow(self, c: Tensor) -> Tensor:
        return c + self.w

fn grow(c: Tensor) -> Tensor:
    return c * 2.0

fn same(c: Tensor) -> Tensor:
    return c * 1.0
"#;

const OLD_RESULTS: &str = r#"model M:
    w: Tensor = ones([4])
    fn grow(self, c: Tensor) -> Tensor:
        return c

fn grow(c: Tensor) -> Tensor:
    return c
"#;

const IMPORTS_NEW: &str = r#"from lib_b import M, grow, same
"#;

const IMPORTS_OLD: &str = r#"from lib_c import M as C, grow as cgrow
"#;

const SHARED_NAMES: &str = r#"import lib_c as lc

fn identity(c: Tensor) -> Tensor:
    return c

fn var_shadow(x: Tensor) -> float:
    let same = identity
    let ks = [zeros([4])]
    ks[0] = same(x)
    ks[0] = same(ks[0])
    ks[0] = full([4], 1.0)
    let s = churn()
    print(x)
    let y = same(x)
    return s + sum(y).item()

fn nested_shadow(x: Tensor) -> float:
    fn same(c: Tensor) -> Tensor:
        return c
    let ks = [zeros([4])]
    ks[0] = same(x)
    ks[0] = same(ks[0])
    ks[0] = full([4], 1.0)
    let s = churn()
    print(x)
    return s

fn param_shadow(grow: (Tensor) -> Tensor, x: Tensor) -> float:
    let ks = [zeros([4])]
    ks[0] = grow(x)
    ks[0] = grow(ks[0])
    ks[0] = full([4], 1.0)
    let s = churn()
    print(x)
    return s

fn round(m: M, c: C, r: int) -> float:
    let total = 0.0
    let held = full([4], float(r + 1))
    let ks = [zeros([4])]
    ks[0] = grow(held)
    ks[0] = grow(ks[0])
    ks[0] = m.grow(ks[0])
    ks[0] = m.grow(held)
    ks[0] = full([4], 1.0)
    total += churn()
    print(held)
    ks[0] = cgrow(held)
    ks[0] = cgrow(ks[0])
    ks[0] = c.grow(ks[0])
    ks[0] = c.grow(held)
    ks[0] = full([4], 1.0)
    total += churn()
    print(held)
    ks[0] = lc.grow(held)
    ks[0] = lc.grow(ks[0])
    ks[0] = full([4], 1.0)
    total += churn()
    print(held)
    total += var_shadow(held)
    total += nested_shadow(held)
    total += param_shadow(identity, held)
    total += param_shadow(cgrow, held)
    let t = cgrow(full([4], 5.0))
    let u = c.grow(full([4], 6.0))
    let v = grow(full([4], 7.0))
    let w = m.grow(full([4], 8.0))
    total += churn()
    print(t)
    print(u)
    print(v)
    print(w)
    return total

fn main():
    let m = M()
    let c = C()
    let total = 0.0
    for r in range(3):
        total += round(m, c, r)
    print(total)
main()
"#;

/// Two libraries with a model and a function of one name, one making new
/// tensors and one handing its argument back, imported in either order, and a
/// variable, a nested function and a parameter that shadow such a name.
#[test]
fn facts_follow_the_definition_a_name_stands_for() {
    let libs = [
        ("churn", CHURN),
        ("lib_b", NEW_RESULTS),
        ("lib_c", OLD_RESULTS),
    ];
    for imports in [[IMPORTS_NEW, IMPORTS_OLD], [IMPORTS_OLD, IMPORTS_NEW]] {
        let source = format!("from churn import churn\n{}{SHARED_NAMES}", imports.concat());
        prints(
            &libs,
            &source,
            &["run"],
            r#"tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([14.0, 14.0, 14.0, 14.0])
tensor([9.0, 9.0, 9.0, 9.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([14.0, 14.0, 14.0, 14.0])
tensor([9.0, 9.0, 9.0, 9.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([14.0, 14.0, 14.0, 14.0])
tensor([9.0, 9.0, 9.0, 9.0])
767256"#,
        );
    }
}

const TRAINED: &str = r#"model Enc:
    w: Tensor = ones([4, 4])
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w
    fn pair(self, x: Tensor) -> (Tensor, Tensor):
        return (x @ self.w, x * 2.0)

model Dec:
    v: Tensor = ones([4, 1])
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.v

model M:
    enc: Enc = Enc()
    dec: Dec = Dec()

fn scaled(x: Tensor) -> Tensor:
    return x * 0.5

fn loss_of(p: Tensor, y: Tensor) -> Tensor:
    return mean((p - y) * (p - y))
"#;

/// A train block calling library methods and functions, with and without source
/// AD, and an `@adapter` on a library's model, which rewrites its method.
#[test]
fn library_calls_under_training_and_adapters_give_the_same_values() {
    let train = r#"from lib_m import M, Enc, Dec, scaled, loss_of

fn run_enc(m: M, x: Tensor) -> Tensor:
    let ks = [zeros([2, 4])]
    ks[0] = scaled(x)
    ks[0] = m.enc.forward(ks[0])
    ks[0] = m.enc.forward(ks[0] * 0.25)
    let (a, b) = m.enc.pair(ks[0])
    ks[0] = a * 0.25
    ks[0] = scaled(b)
    return ks[0] * 0.125

fn head(m: M, h: Tensor) -> Tensor:
    return m.dec.forward(h)

let m = M()
let x = ones([2, 4])
let y = zeros([2, 1])

train(model = m, epochs = 5):
    optimizer: SGD(lr = 0.001)
    step(batch):
        let p = head(m, run_enc(m, x * 0.5).reshape([2, 4]) * 1.5)
        let q = scaled(p) |> scaled
        let loss = loss_of(q * 0.25, y + 0.5)
    callbacks:
        on_step(step, loss):
            print(round(loss.item() * 1000000.0))

print(round(sum(m.enc.w).item() * 1000000.0))
print(round(sum(m.dec.v).item() * 1000000.0))
let h = ones([2, 4]) |> scaled
print(h)
print(round(sum(run_enc(m, x)).item() * 1000000.0))
"#;
    let trained = r#"205322
205321
205320
205320
205319
16000429
4000212
tensor([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]])
2000107"#;
    prints(&[("lib_m", TRAINED)], train, &["run"], trained);
    prints(&[("lib_m", TRAINED)], train, &["run", "--source-ad"], trained);
    prints(
        &[("lib_t", r#"model Toy:
    w: Tensor = ones([4, 4])
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w
    fn keep(self, x: Tensor) -> Tensor:
        return x
"#)],
        r#"from lib_t import Toy

fn go(m: Toy, x: Tensor) -> Tensor:
    let ks = [zeros([2, 4])]
    ks[0] = m.forward(x)
    ks[0] = m.forward(ks[0])
    ks[0] = m.keep(x)
    ks[0] = m.forward(ks[0])
    return ks[0] * 1.0

@adapter(type=lora, target=["Toy.w"], rank=2, alpha=4)
let m = Toy()

let x = full([2, 4], 0.5)
for i in range(3):
    let y = go(m, x)
    let junk = full([2, 4], 999.0)
    print(y)
    print(x)
    print(m.forward(full([2, 4], 0.25)))
"#,
        &["run"],
        r#"tensor([[2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0]])
tensor([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]])
tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
tensor([[2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0]])
tensor([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]])
tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
tensor([[2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0]])
tensor([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]])
tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])"#,
    );
}

/// Each of these alone kept every tensor it replaced.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_across_modules() {
    let helpers = r#"fn grow(c: Tensor) -> Tensor:
    return tensor_cat([c, ones([1000])], 0)

model G:
    w: Tensor = ones([1000])
    fn grow(self, c: Tensor) -> Tensor:
        return tensor_cat([c, self.w], 0)
    fn pair(self, c: Tensor) -> (Tensor, Tensor):
        return (c * 1.0, tensor_cat([c, self.w], 0))
"#;
    // `again` and `by_method` pass on what `helpers` proved, that the result
    // is new and `c` only read, and `looped` uses it in a library's own slot.
    let wrappers = r#"from helpers import G, grow

fn again(c: Tensor) -> Tensor:
    return grow(c)

fn looped(n: int) -> int:
    let ks = [zeros([1])]
    for i in range(n):
        ks[0] = grow(ks[0])
    return ks[0].shape[0]

fn by_method(g: G, c: Tensor) -> Tensor:
    return g.grow(c)
"#;
    runs_in_150_mb(
        &[("helpers", helpers), ("wrappers", wrappers)],
        r#"from helpers import G, grow
from wrappers import again, by_method, looped

let g = G()

fn slot_of_a_function(n: int) -> int:
    let ks = [zeros([1])]
    for i in range(n):
        ks[0] = grow(ks[0])
    return ks[0].shape[0]

fn slot_of_a_method(g: G, n: int) -> int:
    let ks = [zeros([1])]
    for i in range(n):
        ks[0] = g.grow(ks[0])
    return ks[0].shape[0]

fn slot_of_a_tuple(g: G, n: int) -> int:
    let ks = [zeros([1])]
    for i in range(n):
        let (y, k) = g.pair(ks[0])
        ks[0] = k
    return ks[0].shape[0]

fn through_a_second_module(n: int) -> int:
    let x = ones([100000])
    let ks = [zeros([1])]
    for i in range(n):
        ks[0] = again(x)
    return ks[0].shape[0]

fn through_a_wrapped_method(g: G, n: int) -> int:
    let ks = [zeros([1])]
    for i in range(n):
        ks[0] = by_method(g, ks[0])
    return ks[0].shape[0]

fn slot_of_a_wrapper(n: int) -> int:
    let ks = [zeros([1])]
    for i in range(n):
        ks[0] = again(ks[0])
    return ks[0].shape[0]

fn temporary(n: int) -> int:
    let total = 0
    for i in range(n):
        let y = grow(ones([100000]))
        total += y.shape[0]
    return total

print(slot_of_a_function(400))
print(slot_of_a_method(g, 400))
print(slot_of_a_tuple(g, 400))
print(through_a_second_module(700))
print(temporary(700))
print(through_a_wrapped_method(g, 400))
print(slot_of_a_wrapper(400))
print(looped(400))
"#,
        "400001\n400001\n400001\n101000\n70700000\n400001\n400001\n400001",
    );
}

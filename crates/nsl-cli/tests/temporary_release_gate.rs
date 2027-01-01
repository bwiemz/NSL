//! A tensor made for one call (`f(ones([8]))`) is released with its statement
//! when the callee only reads it. A callee whose body calls a method name two
//! models declare, as every layer's `forward` is, was taken to keep all its
//! arguments, so those temporaries were never released.
//!
//! Releasing too much is the worse failure, so most of this file is programs
//! that keep what they are given. They run with `MALLOC_PERTURB_`, under which
//! freed memory is overwritten at once, and allocate tensors of the same size
//! before reading what was kept.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the temporaries are released.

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

#[track_caller]
fn prints(source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &["run"]);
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
fn runs_in_150_mb(source: &str, expected: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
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

/// Temporaries that a callee returns, views, stores, captures or hands to a function value.
#[test]
fn a_temporary_the_callee_keeps_is_not_released() {
    prints(
        r#"struct Box:
    t: Tensor
    n: int

model Keeper:
    held: Tensor = zeros([4])
    xs: list<Tensor> = []
    fn forward(self, x: Tensor) -> int:
        self.held = x
        return 0

model Appender:
    xs: list<Tensor> = []
    fn forward(self, x: Tensor) -> int:
        self.xs.append(x)
        return 0

model Other:
    fn forward(self, x: Tensor) -> Tensor:
        return x * 2.0


fn churn() -> float:
    let s = 0.0
    for i in range(8):
        let a = ones([4]) * 999.0
        let b = ones([2, 4]) * 999.0
        s += sum(a).item() + sum(b).item()
    return s

fn h_field(k: Keeper, t: Tensor) -> int:
    return k.forward(t)
fn h_append(a: Appender, t: Tensor) -> int:
    return a.forward(t)
fn h_glist(o: Other, glist: list<Tensor>, t: Tensor) -> int:
    let r = o.forward(t)
    glist.append(t)
    return 0
fn h_gslot(o: Other, glist: list<Tensor>, t: Tensor) -> int:
    let r = o.forward(t)
    glist[0] = t
    return 0
fn h_gdict(o: Other, gdict: dict<str, Tensor>, t: Tensor) -> int:
    let r = o.forward(t)
    gdict["a"] = t
    return 0
fn h_lambda(o: Other, funs: list<() -> Tensor>, t: Tensor) -> int:
    let r = o.forward(t)
    let f = || t * 1.0
    funs.append(f)
    return 0
fn h_ret(o: Other, t: Tensor) -> Tensor:
    let r = o.forward(t)
    return t
fn h_ret_t(o: Other, t: Tensor) -> Tensor:
    let r = o.forward(t)
    return t.T
fn h_ret_to(o: Other, t: Tensor) -> Tensor:
    let r = o.forward(t)
    return t.to(f32)
fn h_ret_view(o: Other, t: Tensor) -> Tensor:
    let r = o.forward(t)
    return t.reshape([2, 2])
fn h_ret_alias(o: Other, t: Tensor) -> Tensor:
    let r = o.forward(t)
    let v = t
    return v
fn h_ret_untyped(o: Other, x) -> Tensor:
    let r = o.forward(x)
    return x
fn h_tuple(o: Other, t: Tensor) -> (Tensor, int):
    let r = o.forward(t)
    return (t, 1)
fn h_struct(o: Other, t: Tensor) -> Box:
    let r = o.forward(t)
    return Box(t=t, n=1)
fn h_ifexpr(o: Other, t: Tensor, c: bool) -> Tensor:
    let r = o.forward(t)
    return t if c else r
fn h_sub(o: Other, t: Tensor) -> Tensor:
    let r = o.forward(t)
    return t[0]
model Sink:
    xs: list<Tensor> = []
    fn keep(self, x: Tensor) -> int:
        self.xs.append(x)
        return 0
fn h_value(o: Other, t: Tensor, f: (Tensor) -> int) -> int:
    let r = o.forward(t)
    let q = f(t)
    return 0
fn hp(t: Tensor) -> int:
    let o = Other()
    let r = o.forward(t)
    return int(sum(r).item())
fn h_stack(o: Other, t: Tensor) -> Tensor:
    let r = o.forward(t)
    return stack([t, r], 0)
fn h_cat(o: Other, t: Tensor) -> Tensor:
    let r = o.forward(t)
    return tensor_cat([t, r], 0)
fn h_cat_one(o: Other, t: Tensor) -> Tensor:
    let r = o.forward(t)
    return tensor_cat([t], 0)
fn h_read(o: Other, t: Tensor) -> float:
    let r = o.forward(t)
    return sum(r + t).item()

model Runner:
    k: Keeper = Keeper()
    o: Other = Other()
    fn forward(self, x: Tensor) -> int:
        let n = self.k.forward(x * 5.0)
        let r = self.o.forward(x * 7.0)
        return 0

fn main():
    let k = Keeper()
    let a = Appender()
    let o = Other()
    let glist = [zeros([4])]
    let gdict: dict<str, Tensor> = {"a": zeros([4])}
    let funs: list<() -> Tensor> = []
    let sink = Sink()
    for round in range(3):
        let base = float(round + 1)
        let n1 = h_field(k, full([4], base))
        let c1 = churn()
        print(k.held)
        let n2 = h_append(a, full([4], base + 1.0))
        let c2 = churn()
        print(a.xs[len(a.xs) - 1])
        let n3 = h_glist(o, glist, full([4], base + 2.0))
        let c3 = churn()
        print(glist[len(glist) - 1])
        let n4 = h_gslot(o, glist, full([4], base + 3.0))
        let c4 = churn()
        print(glist[0])
        let n5 = h_gdict(o, gdict, full([4], base + 4.0))
        let c5 = churn()
        print(gdict["a"])
        let n6 = h_lambda(o, funs, full([4], base + 5.0))
        let c6 = churn()
        let fun = funs[len(funs) - 1]
        print(fun())
        let r7 = h_ret(o, full([4], base + 6.0))
        let c7 = churn()
        print(r7)
        let r8 = h_ret_t(o, full([4], base + 7.0))
        let c8 = churn()
        print(r8)
        let r9 = h_ret_to(o, full([4], base + 8.0))
        let c9 = churn()
        print(r9)
        let r10 = h_ret_view(o, full([4], base + 9.0))
        let c10 = churn()
        print(r10)
        let r11 = h_ret_alias(o, full([4], base + 10.0))
        let c11 = churn()
        print(r11)
        let r12 = h_ret_untyped(o, full([4], base + 11.0))
        let c12 = churn()
        print(r12)
        let (r13, m) = h_tuple(o, full([4], base + 12.0))
        let c13 = churn()
        print(r13)
        let r14 = h_struct(o, full([4], base + 13.0))
        let c14 = churn()
        print(r14.t)
        let r15 = h_ifexpr(o, full([4], base + 14.0), true)
        let c15 = churn()
        print(r15)
        let r16 = h_sub(o, full([2, 4], base + 15.0))
        let c16 = churn()
        print(r16)
        let n17 = h_value(o, full([4], base + 16.0), |x: Tensor| sink.keep(x))
        let c17 = churn()
        print(sink.xs[len(sink.xs) - 1])
        let n18 = (full([4], base + 17.0)) |> hp
        let c18 = churn()
        print(n18)
        let r19 = h_stack(o, full([4], base + 18.0))
        let c19 = churn()
        print(r19)
        let r20 = h_cat(o, full([4], base + 19.0))
        let c20 = churn()
        print(r20)
        let r21 = h_cat_one(o, full([4], base + 20.0))
        let c21 = churn()
        print(r21)
        print(h_read(o, full([4], base + 21.0)))
        let run = Runner()
        let n22 = run.forward(full([4], base + 22.0))
        let c22 = churn()
        print(run.k.held)
        let r23 = o.forward(ones([4]) * base).reshape([2, 2])
        let n24 = h_field(k, o.forward(full([4], base + 23.0)))
        let c24 = churn()
        print(k.held)
        print(r23)
main()
"#,
        r#"tensor([1.0, 1.0, 1.0, 1.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([7.0, 7.0, 7.0, 7.0])
tensor([8.0, 8.0, 8.0, 8.0])
tensor([9.0, 9.0, 9.0, 9.0])
tensor([[10.0, 10.0], [10.0, 10.0]])
tensor([11.0, 11.0, 11.0, 11.0])
tensor([12.0, 12.0, 12.0, 12.0])
tensor([13.0, 13.0, 13.0, 13.0])
tensor([14.0, 14.0, 14.0, 14.0])
tensor([15.0, 15.0, 15.0, 15.0])
tensor([16.0, 16.0, 16.0, 16.0])
tensor([17.0, 17.0, 17.0, 17.0])
144
tensor([[19.0, 19.0, 19.0, 19.0], [38.0, 38.0, 38.0, 38.0]])
tensor([20.0, 20.0, 20.0, 20.0, 40.0, 40.0, 40.0, 40.0])
tensor([21.0, 21.0, 21.0, 21.0])
264
tensor([115.0, 115.0, 115.0, 115.0])
tensor([48.0, 48.0, 48.0, 48.0])
tensor([[2.0, 2.0], [2.0, 2.0]])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([7.0, 7.0, 7.0, 7.0])
tensor([8.0, 8.0, 8.0, 8.0])
tensor([9.0, 9.0, 9.0, 9.0])
tensor([10.0, 10.0, 10.0, 10.0])
tensor([[11.0, 11.0], [11.0, 11.0]])
tensor([12.0, 12.0, 12.0, 12.0])
tensor([13.0, 13.0, 13.0, 13.0])
tensor([14.0, 14.0, 14.0, 14.0])
tensor([15.0, 15.0, 15.0, 15.0])
tensor([16.0, 16.0, 16.0, 16.0])
tensor([17.0, 17.0, 17.0, 17.0])
tensor([18.0, 18.0, 18.0, 18.0])
152
tensor([[20.0, 20.0, 20.0, 20.0], [40.0, 40.0, 40.0, 40.0]])
tensor([21.0, 21.0, 21.0, 21.0, 42.0, 42.0, 42.0, 42.0])
tensor([22.0, 22.0, 22.0, 22.0])
276
tensor([120.0, 120.0, 120.0, 120.0])
tensor([50.0, 50.0, 50.0, 50.0])
tensor([[4.0, 4.0], [4.0, 4.0]])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([7.0, 7.0, 7.0, 7.0])
tensor([8.0, 8.0, 8.0, 8.0])
tensor([9.0, 9.0, 9.0, 9.0])
tensor([10.0, 10.0, 10.0, 10.0])
tensor([11.0, 11.0, 11.0, 11.0])
tensor([[12.0, 12.0], [12.0, 12.0]])
tensor([13.0, 13.0, 13.0, 13.0])
tensor([14.0, 14.0, 14.0, 14.0])
tensor([15.0, 15.0, 15.0, 15.0])
tensor([16.0, 16.0, 16.0, 16.0])
tensor([17.0, 17.0, 17.0, 17.0])
tensor([18.0, 18.0, 18.0, 18.0])
tensor([19.0, 19.0, 19.0, 19.0])
160
tensor([[21.0, 21.0, 21.0, 21.0], [42.0, 42.0, 42.0, 42.0]])
tensor([22.0, 22.0, 22.0, 22.0, 44.0, 44.0, 44.0, 44.0])
tensor([23.0, 23.0, 23.0, 23.0])
288
tensor([125.0, 125.0, 125.0, 125.0])
tensor([52.0, 52.0, 52.0, 52.0])
tensor([[6.0, 6.0], [6.0, 6.0]])"#,
    );
}

/// A callee that binds its parameter to something else releases nothing of what it was given.
#[test]
fn a_temporary_given_to_a_rebound_parameter_is_released_once() {
    prints(
        r#"model Other:
    fn forward(self, x: Tensor) -> Tensor:
        return x * 2.0

model Lin:
    fn forward(self, x: Tensor) -> Tensor:
        x = x + 1.0
        x = x + 1.0
        return x

fn churn() -> float:
    let s = 0.0
    for i in range(8):
        let a = full([4], 999.0)
        s += sum(a).item()
    return s

fn r_once(o: Other, t: Tensor) -> float:
    let r = o.forward(t)
    t = t + 1.0
    return sum(t).item() + sum(r).item()
fn r_loop(o: Other, t: Tensor, n: int) -> float:
    let r = o.forward(t)
    let s = 0.0
    for i in range(n):
        t = t + 1.0
        s += sum(t).item()
    return s + sum(r).item()
fn r_branch(o: Other, t: Tensor, c: bool) -> float:
    let r = o.forward(t)
    if c:
        t = o.forward(t)
    return sum(t).item() + sum(r).item()
fn r_method(o: Lin, t: Tensor) -> float:
    let r = o.forward(t)
    return sum(t).item() + sum(r).item()
fn r_same(o: Other, t: Tensor) -> float:
    t = t
    let r = o.forward(t)
    t = o.forward(t)
    t = t.reshape([2, 2])
    return sum(t).item() + sum(r).item()
fn r_ret(o: Other, t: Tensor) -> Tensor:
    let r = o.forward(t)
    t = t + r
    return t

fn main():
    let o = Other()
    let l = Lin()
    let total = 0.0
    for round in range(5):
        let b = float(round + 1)
        total += r_once(o, full([4], b))
        total += churn()
        total += r_loop(o, full([4], b), 3)
        total += r_branch(o, full([4], b), round % 2 == 0)
        total += r_branch(o, full([4], b), round % 2 == 1)
        total += r_method(l, full([4], b))
        total += r_same(o, full([4], b))
        let k = r_ret(o, full([4], b))
        let c = churn()
        print(k)
        let held = full([4], b)
        total += r_once(o, held)
        total += r_loop(o, held, 2)
        total += r_same(o, held)
        print(held)
    print(total)
main()
"#,
        r#"tensor([3.0, 3.0, 3.0, 3.0])
tensor([1.0, 1.0, 1.0, 1.0])
tensor([6.0, 6.0, 6.0, 6.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([9.0, 9.0, 9.0, 9.0])
tensor([3.0, 3.0, 3.0, 3.0])
tensor([12.0, 12.0, 12.0, 12.0])
tensor([4.0, 4.0, 4.0, 4.0])
tensor([15.0, 15.0, 15.0, 15.0])
tensor([5.0, 5.0, 5.0, 5.0])
162020"#,
    );
}

/// Temporaries passed on under a training tape, whose ops hold their own inputs.
#[test]
fn a_temporary_under_a_train_step_keeps_the_gradient() {
    prints(
        r#"model Enc:
    w: Tensor = ones([4, 4])
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

model Dec:
    v: Tensor = ones([4, 1])
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.v

model M:
    enc: Enc = Enc()
    dec: Dec = Dec()

fn run_enc(m: M, x: Tensor) -> Tensor:
    return m.enc.forward(x)

fn head(m: M, h: Tensor) -> Tensor:
    return m.dec.forward(h)

fn loss_of(p: Tensor, y: Tensor) -> Tensor:
    return mean((p - y) * (p - y))

let m = M()
let x = ones([2, 4])
let y = zeros([2, 1])

train(model = m, epochs = 5):
    optimizer: SGD(lr = 0.001)
    step(batch):
        let p = head(m, run_enc(m, x * 0.5).reshape([2, 4]) * 1.5)
        let loss = loss_of(p * 0.25, y + 0.5)
    callbacks:
        on_step(step, loss):
            print(round(loss.item() * 1000.0))

# Rounded: the kernels' last bits differ between CPUs.
print(round(sum(m.enc.w).item() * 1000.0))
print(round(sum(m.dec.v).item() * 1000.0))
"#,
        "6250\n6180\n6111\n6043\n5976\n15926\n3926",
    );
}

/// A direct call, a method call of a view and a pipe, each reaching `forward` of one of two models.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_temporaries_passed_to_a_shared_method_name() {
    runs_in_150_mb(
        r#"model Lin:
    w: Tensor = ones([2, 100000])
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w.transpose(0, 1)

model Other:
    fn forward(self, x: Tensor) -> Tensor:
        return x * 2.0

model Net:
    l1: Lin = Lin()

    fn run(self, x: Tensor) -> float:
        return sum(self.l1.forward(x)).item()

fn once(m: Net, x: Tensor) -> float:
    let h = m.l1.forward(x)
    return sum(h).item()

fn through(m: Net, x: Tensor) -> float:
    return m.run(x.reshape([1, 100000]))

fn doubled(x: Tensor) -> float:
    let h = Other().forward(x)
    return sum(h).item()

let m = Net()
let total = 0.0
for i in range(700):
    total += once(m, ones([1, 100000]))
    total += through(m, ones([100000]))
    total += (ones([1, 100000]) |> doubled)
print(total)
"#,
        "420000000",
    );
}

/// The same with an imported layer, whose `forward` three layers declare.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_temporaries_passed_to_an_imported_layer() {
    runs_in_150_mb(
        r#"from nsl.nn.layers import Linear

model Net:
    l1: Linear = Linear(100000, 2)

fn once(m: Net, x: Tensor) -> int:
    let h = m.l1.forward(x)
    return 1

let m = Net()
let total = 0
for i in range(700):
    total += once(m, ones([1, 100000]))
print(total)
"#,
        "700",
    );
}

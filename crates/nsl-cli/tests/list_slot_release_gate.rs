//! A list may hold a reference of its own to a tensor in a slot, and gives it
//! up when `xs[i] = v` writes the slot over or the list is freed. A read that
//! may keep the handle forfeits that reference, so it leaks and is never
//! released under whoever kept it.
//!
//! Releasing too much is the worse failure, so most of this file is programs
//! that keep an element and then replace its slot. They run with
//! `MALLOC_PERTURB_`, under which freed memory is overwritten at once, and
//! allocate tensors of the same size before reading what they kept.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the replaced tensors are released.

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

/// An element taken out of a list in every way, its slot then replaced.
#[test]
fn an_element_kept_any_way_outlives_its_slot() {
    prints(
        r#"struct Cell:
    v: Tensor

model Keeper:
    t: Tensor = zeros([64])

    fn keep(self, x: Tensor):
        self.t = x

    fn held(self) -> float:
        return sum(self.t).item()

fn churn() -> float:
    let total = 0.0
    for i in range(20):
        let a = full([64], 100.0 + float(i))
        total = total + sum(a).item()
    return total

fn fresh(x: float) -> list<Tensor>:
    return [full([64], x), full([64], x + 1.0)]

fn total(t: Tensor) -> float:
    return sum(t).item()

fn same(t: Tensor) -> Tensor:
    return t

fn keep_in_list(into: list<Tensor>, t: Tensor):
    into.append(t)

fn by_name() -> float:
    let xs = fresh(1.0)
    let a = xs[0]
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(a) + total(xs[0])

fn by_loop() -> float:
    let xs = fresh(2.0)
    let out = 0.0
    for x in xs:
        xs[0] = full([64], 7.0)
        xs[1] = full([64], 7.0)
        let w = churn()
        out = out + total(x)
    return out

fn by_slice() -> float:
    let xs = fresh(3.0)
    let ys = xs[0:2]
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(ys[0]) + total(xs[0])

fn by_reversed() -> float:
    let xs = fresh(4.0)
    let ys = reversed(xs)
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(ys[1])

fn by_zip() -> float:
    let xs = fresh(5.0)
    let pairs = zip(xs, fresh(0.0))
    xs[0] = full([64], 7.0)
    let w = churn()
    let out = 0.0
    for (a, b) in pairs:
        out = out + total(a)
    return out

fn by_enumerate() -> float:
    let xs = fresh(6.0)
    let ys = enumerate(xs)
    xs[0] = full([64], 7.0)
    let w = churn()
    let out = 0.0
    for (i, a) in ys:
        out = out + total(a)
    return out

fn by_comprehension() -> float:
    let xs = fresh(8.0)
    let ys = [x for x in xs]
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(ys[0])

fn by_map() -> float:
    let xs = fresh(9.0)
    let ys = map(same, xs)
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(ys[0])

fn positive(t: Tensor) -> bool:
    return sum(t).item() > 0.0

fn by_filter() -> float:
    let xs = fresh(9.5)
    let ys = filter(positive, xs)
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(ys[0])

fn by_sorted() -> float:
    let xs = fresh(9.75)
    let ys = sorted(xs, key=total)
    let ones = [full([1], 9.0), full([1], 8.0)]
    let zs = sorted(ones)
    xs[0] = full([64], 7.0)
    ones[1] = full([1], 7.0)
    let w = churn()
    return total(ys[0]) + total(zs[0])

fn by_return(xs: list<Tensor>) -> Tensor:
    return xs[0]

fn returned() -> float:
    let xs = fresh(10.0)
    let a = by_return(xs)
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(a)

fn by_identity() -> float:
    let xs = fresh(11.0)
    let a = same(xs[0])
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(a)

fn by_keeping_call() -> float:
    let xs = fresh(12.0)
    let kept = [zeros([1])]
    keep_in_list(kept, xs[0])
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(kept[1])

fn by_method() -> float:
    let xs = fresh(13.0)
    let k = Keeper()
    k.keep(xs[0])
    xs[0] = full([64], 7.0)
    let w = churn()
    return k.held()

fn by_struct() -> float:
    let xs = fresh(14.0)
    let c = Cell(v=xs[0])
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(c.v)

fn by_tuple() -> float:
    let xs = fresh(15.0)
    let pair = (xs[0], 1)
    xs[0] = full([64], 7.0)
    let w = churn()
    let (a, one) = pair
    return total(a)

fn by_dict() -> float:
    let xs = fresh(16.0)
    let d = {"k": xs[0]}
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(d["k"])

fn by_other_list() -> float:
    let xs = fresh(17.0)
    let ys = [zeros([64])]
    ys[0] = xs[0]
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(ys[0])

fn by_contiguous() -> float:
    let xs = fresh(18.0)
    let a = xs[0].contiguous()
    let b = xs[1].to(f32)
    xs[0] = full([64], 7.0)
    xs[1] = full([64], 7.0)
    let w = churn()
    return total(a) + total(b)

fn by_view() -> float:
    let xs = fresh(19.0)
    let a = xs[0].reshape([8, 8])
    let b = xs[1].T
    xs[0] = full([64], 7.0)
    xs[1] = full([64], 7.0)
    let w = churn()
    return total(a) + total(b)

fn by_closure() -> float:
    let xs = fresh(20.0)
    let a = xs[0]
    let f = |x: float| sum(a).item() + x
    xs[0] = full([64], 7.0)
    let w = churn()
    return f(0.0)

fn by_name_in_list() -> float:
    let xs = fresh(21.0)
    let a = full([64], 22.0)
    let ys = [zeros([64])]
    ys.append(a)
    xs[0] = a
    let tmp = [a]
    a = full([64], 23.0)
    xs[0] = full([64], 7.0)
    ys[1] = full([64], 7.0)
    let w = churn()
    return total(tmp[0]) + total(a)

fn by_alias_name() -> float:
    let xs = [zeros([64])]
    let a = full([64], 24.0)
    let b = a
    xs.append(a)
    a = full([64], 25.0)
    xs[1] = full([64], 7.0)
    let w = churn()
    return total(b) + total(a)

fn by_if_arm(flag: int) -> float:
    let xs = fresh(26.0)
    let a = xs[0] if flag > 0 else xs[1]
    xs[0] = full([64], 7.0)
    xs[1] = full([64], 7.0)
    let w = churn()
    return total(a)

fn by_conditional_name(flag: int) -> float:
    let xs = fresh(28.0)
    let a = zeros([64])
    if flag > 0:
        a = xs[0]
    xs[0] = full([64], 7.0)
    let w = churn()
    return total(a)

fn by_while() -> float:
    let xs = fresh(30.0)
    let out = 0.0
    let i = 0
    while i < 4:
        let a = xs[0]
        let b = xs[0]
        xs[0] = a + 1.0
        let w = churn()
        out = out + total(a) + total(b)
        i = i + 1
    return out + total(xs[0])

fn same_slot_loop() -> float:
    let xs = fresh(31.0)
    let out = 0.0
    for i in range(5):
        let a = xs[0]
        out = out + total(a)
    xs[0] = full([64], 7.0)
    let w = churn()
    return out

fn self_store() -> float:
    let xs = fresh(32.0)
    for i in range(3):
        xs[0] = xs[0]
        xs[1] += xs[1]
        xs[1] += 1.0
        xs[0] = xs[0] + xs[1]
    let w = churn()
    return total(xs[0]) + total(xs[1])

fn replace_while_read() -> float:
    let xs = fresh(33.0)
    let out = sum(xs[0] + bump(xs)).item()
    let w = churn()
    return out + total(xs[0])

fn bump(xs: list<Tensor>) -> Tensor:
    xs[0] = full([64], 50.0)
    let w = churn()
    return full([64], 1.0)

fn lone(t: Tensor, xs: list<Tensor>) -> float:
    xs[0] = full([64], 60.0)
    let w = churn()
    return total(t)

fn replace_while_argument() -> float:
    let xs = fresh(34.0)
    let out = lone(xs[0], xs)
    return out + total(xs[0])

fn stacked() -> float:
    let xs = fresh(35.0)
    let s = stack([xs[0], xs[1], bump(xs)], 0)
    let w = churn()
    return sum(s).item()

fn printed() -> float:
    let xs = [full([2], 36.0)]
    print(xs[0])
    print(f"{xs[0]}")
    print(xs[0].shape)
    xs[0] = full([2], 37.0)
    print(xs[0])
    return total(xs[0])

print(by_name())
print(by_loop())
print(by_slice())
print(by_reversed())
print(by_zip())
print(by_enumerate())
print(by_comprehension())
print(by_map())
print(by_filter())
print(by_sorted())
print(returned())
print(by_identity())
print(by_keeping_call())
print(by_method())
print(by_struct())
print(by_tuple())
print(by_dict())
print(by_other_list())
print(by_contiguous())
print(by_view())
print(by_closure())
print(by_name_in_list())
print(by_alias_name())
print(by_if_arm(1))
print(by_conditional_name(1))
print(by_while())
print(same_slot_loop())
print(self_store())
print(replace_while_read())
print(replace_while_argument())
print(stacked())
print(printed())
"#,
        r#"512
576
640
256
704
832
512
576
608
632
640
704
768
832
896
960
1024
1088
2368
2496
1280
2880
3136
1664
1792
18304
9920
49664
5376
6016
4608
tensor([36.0, 36.0])
tensor([36.0, 36.0])
[2]
tensor([37.0, 37.0])
74"#,
    );
}

/// An element passed to a function or method, some of which keep it.
#[test]
fn an_argument_a_callee_keeps_outlives_its_slot() {
    prints(
        r#"
model Holder:
    t: Tensor = zeros([64])

    fn step(self, x: Tensor) -> float:
        self.t = x
        return 0.0

    fn read(self, x: Tensor) -> float:
        return sum(x).item()

    fn stash(self, x: Tensor) -> float:
        self.t = x
        return sum(self.t).item()

    fn via_self(self, xs: list<Tensor>) -> float:
        let out = self.stash(xs[0])
        xs[0] = full([64], 3.0)
        let w = churn()
        return out + sum(self.t).item()

model Reader:
    fn step(self, x: Tensor) -> float:
        return sum(x).item()

fn churn() -> float:
    let total = 0.0
    for i in range(20):
        let a = full([64], 100.0 + float(i))
        total = total + sum(a).item()
    return total

fn total(t: Tensor) -> float:
    return sum(t).item()

fn apply(f: (Tensor) -> float, t: Tensor) -> float:
    return f(t)

fn swap_then_read(t: Tensor, xs: list<Tensor>) -> float:
    xs[0] = full([64], 5.0)
    let w = churn()
    return total(t)

fn by_value() -> float:
    let xs = [full([64], 1.0)]
    let g = total
    let out = g(xs[0]) + apply(g, xs[0]) + apply(total, xs[0])
    xs[0] = full([64], 3.0)
    return out + total(xs[0])

fn two_steps() -> float:
    let xs = [full([64], 2.0)]
    let h = Holder()
    let r = Reader()
    let a = h.step(xs[0])
    let b = r.step(xs[0])
    xs[0] = full([64], 3.0)
    let w = churn()
    return total(h.t) + b

fn replaced_in_callee() -> float:
    let xs = [full([64], 4.0)]
    let out = swap_then_read(xs[0], xs)
    return out + total(xs[0])

fn via_self() -> float:
    let h = Holder()
    return h.via_self([full([64], 6.0)])

fn shadowed() -> float:
    let xs = [full([64], 8.0)]
    let out = 0.0
    let h = Holder()
    let total = |x: Tensor| h.step(x)
    let a = total(xs[0])
    xs[0] = full([64], 3.0)
    let w = churn()
    return sum(h.t).item()

fn main_loop() -> float:
    let h = Holder()
    let r = Reader()
    let xs = [full([64], 9.0)]
    let out = 0.0
    for i in range(5):
        out = out + r.step(xs[0]) + h.read(xs[0]) + total(xs[0] * 2.0) + sum(xs[0]).item()
        xs[0] = xs[0] + 1.0
    let w = churn()
    return out

print(by_value())
print(two_steps())
print(replaced_in_callee())
print(via_self())
print(shadowed())
print(main_loop())
"#,
        r#"384
256
576
768
512
17600"#,
    );
}

/// A train step whose forward replaces a slot keeps its losses.
#[test]
fn a_slot_replaced_under_a_train_step_keeps_the_gradient() {
    prints(
        r#"model M:
    w: Tensor = ones([4, 4])
    _cache: list<Tensor> = [zeros([4, 4])]

    fn forward(self, x: Tensor) -> Tensor:
        let old = self._cache[0]
        self._cache[0] = old + 1.0
        let y = x @ self.w
        self._cache[0] = self._cache[0] * 0.5
        return y + sum(self._cache[0]) * 0.001 + sum(old) * 0.001

let m = M()
let x = ones([2, 4])
let y = zeros([2, 4])

train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.01)
    step(batch):
        let p = m.forward(x)
        let loss = mean((p - y) * (p - y))
    callbacks:
        on_step(step, loss):
            print(loss)

print(sum(m._cache[0]).item())
print(sum(m.forward(x)).item())
"#,
        r#"16.064064
15.52234
14.954023
14.384592
15
29.746788024902344"#,
    );
}

/// Tensors out of a returned tuple that the callee or another position also holds.
#[test]
fn a_tuple_position_something_else_holds_outlives_the_slot() {
    prints(
        r#"# Each tensor here is kept somewhere while the slot it was stored in is
# written over; freed memory is reused before it is read.
fn churn() -> float:
    let t = 0.0
    for i in range(20):
        let a = ones([4]) * 9.0
        let b = ones([1, 4]) * 8.0
        t = t + sum(a).item() + sum(b).item()
    return t

fn twice(p: Tensor) -> (Tensor, Tensor):
    let nk = p * 2.0
    return (nk, nk)

model Keep:
    last: Tensor = zeros([4])

    fn step(self, p: Tensor) -> (Tensor, Tensor):
        let nk = p * 3.0
        self.last = nk
        return (p * 1.0, nk)

fn logged(p: Tensor, hist: list<Tensor>) -> (Tensor, Tensor):
    let nk = p * 4.0
    hist.append(nk)
    return (p * 1.0, nk)

fn maybe(p: Tensor, keep: bool) -> (Tensor, Tensor):
    if keep:
        return (p, p * 1.0)
    return (p * 5.0, p * 1.0)

model Holder:
    held: Tensor = zeros([4])

    fn step(self, p: Tensor) -> (Tensor, Tensor):
        self.held = p
        return (p * 1.0, p * 2.0)

model Reader:
    w: Tensor = ones([4])

    fn step(self, p: Tensor) -> (Tensor, Tensor):
        return (p * self.w, p + self.w)

fn kept_twice() -> float:
    let ks = [ones([4])]
    let vs = [ones([4])]
    let (a, b) = twice(ks[0])
    ks[0] = a
    vs[0] = b
    ks[0] = ones([4]) * 7.0
    let t = churn()
    print(vs[0])
    print(b)
    return t + sum(a).item()

fn field_of_callee() -> float:
    let m = Keep()
    let ks = [ones([4])]
    for i in range(2):
        let (a, nk) = m.step(ks[0])
        ks[0] = nk
    ks[0] = ones([4]) * 7.0
    let t = churn()
    print(m.last)
    return t

fn list_of_callee() -> float:
    let hist = [zeros([4])]
    let ks = [ones([4])]
    for i in range(2):
        let (a, nk) = logged(ks[0], hist)
        ks[0] = nk
    ks[0] = ones([4]) * 7.0
    let t = churn()
    print(hist)
    return t

fn handed_back() -> float:
    let other = [ones([4]) * 2.0]
    let ks = [zeros([4])]
    let held = [ones([4]) * 6.0]
    let t = 0.0
    for keep in [true, false]:
        let (a, b) = maybe(held[0], keep)
        ks[0] = a
        ks[0] = ones([4]) * 7.0
        held[0] = b * 6.0
        t = t + churn()
        print(a)
    return t

fn two_models() -> float:
    let h = Holder()
    let r = Reader()
    let ks = [ones([4]) * 3.0]
    let vs = [ones([4]) * 4.0]
    let (a, b) = h.step(ks[0])
    let (c, d) = r.step(vs[0])
    ks[0] = a
    ks[0] = d
    vs[0] = c
    vs[0] = b
    let t = churn()
    print(h.held)
    print(ks[0])
    print(vs[0])
    return t

fn through_a_value() -> float:
    let g = twice
    let ks = [ones([4])]
    let vs = [ones([4])]
    let (a, b) = g(ks[0])
    ks[0] = a
    vs[0] = b
    ks[0] = ones([4]) * 7.0
    let t = churn()
    print(vs[0])
    return t

fn viewed(p: Tensor) -> (Tensor, Tensor):
    return (p.reshape([1, 4]), p * 1.0)

fn views() -> float:
    let ks = [ones([4]) * 3.0]
    let vs = [zeros([1, 4])]
    let (a, b) = viewed(ks[0])
    vs[0] = a
    ks[0] = b
    let t = churn()
    print(vs[0])
    print(a)
    vs[0] = zeros([1, 4])
    print(churn())
    print(a)
    return t

fn joined(p: Tensor) -> Tensor:
    return tensor_cat([p, p], 0)

fn stacked(p: Tensor) -> Tensor:
    return stack([p, p * 2.0], 0)

fn cats() -> float:
    let t = 0.0
    let xs = [ones([2]) * 3.0]
    for i in range(3):
        let a = joined(xs[0] * 2.0)
        let c = stacked(xs[0] + 1.0)
        xs[0] = ones([2]) * float(i)
        t = t + churn() + sum(a).item() + sum(c).item()
        print(a)
        print(c)
    return t

print(kept_twice())
print(field_of_callee())
print(list_of_callee())
print(handed_back())
print(two_models())
print(through_a_value())
print(views())
print(cats())
"#,
        r#"tensor([2.0, 2.0, 2.0, 2.0])
tensor([2.0, 2.0, 2.0, 2.0])
1368
tensor([9.0, 9.0, 9.0, 9.0])
1360
[tensor([0.0, 0.0, 0.0, 0.0]), tensor([4.0, 4.0, 4.0, 4.0]), tensor([16.0, 16.0, 16.0, 16.0])]
1360
tensor([6.0, 6.0, 6.0, 6.0])
tensor([180.0, 180.0, 180.0, 180.0])
2720
tensor([3.0, 3.0, 3.0, 3.0])
tensor([5.0, 5.0, 5.0, 5.0])
tensor([6.0, 6.0, 6.0, 6.0])
1360
tensor([2.0, 2.0, 2.0, 2.0])
1360
tensor([[3.0, 3.0, 3.0, 3.0]])
tensor([[3.0, 3.0, 3.0, 3.0]])
1360
tensor([[3.0, 3.0, 3.0, 3.0]])
1360
tensor([6.0, 6.0, 6.0, 6.0])
tensor([[4.0, 4.0], [8.0, 8.0]])
tensor([0.0, 0.0, 0.0, 0.0])
tensor([[1.0, 1.0], [2.0, 2.0]])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([[2.0, 2.0], [4.0, 4.0]])
4154"#,
    );
}

/// A declared function of a builtin name is called instead, and may keep an item.
#[test]
fn a_function_of_a_builtins_name_keeps_what_it_is_given() {
    prints(
        r#"# A declared function of a builtin's name is called instead, and may keep
# what is in the list it is given.
fn churn() -> float:
    let t = 0.0
    for i in range(20):
        let a = ones([4]) * 9.0
        t = t + sum(a).item()
    return t

fn tensor_cat(xs: list<Tensor>, d: int) -> Tensor:
    return xs[0]

fn stack(xs: list<Tensor>, d: int) -> Tensor:
    return xs[0]

fn joined(p: Tensor) -> (Tensor, Tensor):
    let a = tensor_cat([p], 0)
    let b = stack([p], 0)
    return (a, b)

fn main_loop() -> float:
    let ks = [ones([4])]
    let t = 0.0
    for i in range(3):
        let (a, b) = joined(ks[0])
        ks[0] = a * 2.0
        t = t + churn()
        print(b)
    return t

print(main_loop())
"#,
        r#"tensor([1.0, 1.0, 1.0, 1.0])
tensor([2.0, 2.0, 2.0, 2.0])
tensor([4.0, 4.0, 4.0, 4.0])
2160"#,
    );
}

/// A temporary passed to a function that only concatenates it, under a tape.
#[test]
fn temporaries_copied_under_a_tape_keep_the_gradient() {
    prints(
        r#"# Temporaries passed to a function that only copies from them, while a tape
# records.
fn joined(p: Tensor, q: Tensor) -> Tensor:
    return tensor_cat([p, q * 2.0, p], 0)

fn pair(p: Tensor) -> (Tensor, Tensor):
    let nk = tensor_cat([p, p], 0)
    return (p * 1.0, nk)

fn inner(w: Tensor) -> Tensor:
    let ks = [ones([2])]
    for i in range(3):
        let y = joined(w * 2.0, w + 1.0)
        let (a, nk) = pair(ks[0])
        ks[0] = a * sum(y)
    return sum(ks[0]) + sum(joined(w * 3.0, ks[0] * w))

let w = tensor([1.0, 2.0])
for i in range(3):
    let (l, g) = grad(w):
        inner(w)
    print(l)
    print(g)
    w = w - g * 0.001
print(w)
"#,
        r#"85202.0
tensor([90998.0, 90998.0])
436076216320.0
tensor([-9785948160.0, -9785948160.0])
63386935000000000000000000000000
tensor([12954801000000000000000000, 12954801000000000000000000])
tensor([-12954802000000000000000, -12954802000000000000000])"#,
    );
}

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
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

/// An element bound to a name, and then replaced, each step.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_an_element_replaced_through_a_name() {
    runs_in_150_mb(
        r#"fn run(n: int) -> float:
    let cache = [zeros([1, 100000])]
    let total = 0.0
    for i in range(n):
        let old = cache[0]
        cache[0] = old + 1.0
        total = total + sum(old).item()
    return total

print(run(600))
"#,
        "17970000000",
    );
}

/// A cache a function grows through its parameter, by concatenation.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_a_list_replaced_through_a_parameter() {
    runs_in_150_mb(
        r#"fn update(cache: list<Tensor>, i: int):
    cache[i] = tensor_cat([cache[i], ones([1, 100])], 1)

fn make() -> list<Tensor>:
    return [zeros([1, 0]) for i in range(2)]

fn run(n: int) -> float:
    let cache = make()
    for t in range(n):
        for i in range(2):
            update(cache, i)
    return sum(cache[0]).item() + sum(cache[1]).item()

print(run(800))
"#,
        "160000",
    );
}

/// The same cache held in a model field, and replaced by its method.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_a_list_field_replaced_by_a_method() {
    runs_in_150_mb(
        r#"model Cache:
    ks: list<Tensor> = [zeros([1, 0]) for i in range(2)]

    fn append(self, i: int):
        self.ks[i] = tensor_cat([self.ks[i], ones([1, 100])], 1)

fn run(c: Cache, n: int) -> float:
    for t in range(n):
        for i in range(2):
            c.append(i)
    return sum(c.ks[0]).item() + sum(c.ks[1]).item()

let c = Cache()
print(run(c, 800))
"#,
        "160000",
    );
}

/// A list made each step whose element is read by name: it is freed.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_lists_made_in_a_loop() {
    runs_in_150_mb(
        r#"fn run(n: int) -> float:
    let total = 0.0
    for i in range(n):
        let xs = [ones([1, 100000])]
        let a = xs[0]
        total = total + sum(a).item()
    return total

print(run(600))
"#,
        "60000000",
    );
}

/// `+=` on an element, and an element given to a function that only reads it.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_an_element_updated_in_place() {
    runs_in_150_mb(
        r#"fn norm(t: Tensor) -> float:
    return sum(t).item()

fn run(n: int) -> float:
    let xs = [zeros([1, 100000]), ones([1, 100000])]
    let total = 0.0
    for i in range(n):
        xs[0] += xs[1]
        total = total + norm(xs[0])
    return total

print(run(600))
"#,
        "18030000000",
    );
}

/// A key-value cache whose new entries come back from a function in a tuple.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_a_cache_returned_in_a_tuple() {
    runs_in_150_mb(
        r#"fn step(k: Tensor, v: Tensor) -> (Tensor, Tensor):
    let nk = tensor_cat([k, ones([1, 100])], 1)
    let nv = tensor_cat([v, ones([1, 100])], 1)
    return (nk, nv)

fn run(n: int) -> float:
    let ks = [zeros([1, 0]) for i in range(2)]
    let vs = [zeros([1, 0]) for i in range(2)]
    for t in range(n):
        for i in range(2):
            let (nk, nv) = step(ks[i], vs[i])
            ks[i] = nk
            vs[i] = nv
    return sum(ks[0]).item() + sum(vs[1]).item()

print(run(600))
"#,
        "120000",
    );
}

/// The same through methods of two models that share a name, one calling the other.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_a_cache_passed_down_model_methods() {
    runs_in_150_mb(
        r#"model Attn:
    w: Tensor = ones([1, 100])

    fn step(self, x: Tensor, past: Tensor) -> (Tensor, Tensor):
        let nk = tensor_cat([past, x * self.w], 0)
        return (x + 1.0, nk)

model Block:
    attn: Attn = Attn()

    fn step(self, x: Tensor, past: Tensor) -> (Tensor, Tensor):
        let (a, nk) = self.attn.step(x, past)
        return (x + a, nk)

model Net:
    h: [Block; 2] = Block()

@no_grad
fn gen(m: Net, n: int) -> float:
    let ks = [zeros([0, 100]) for i in range(2)]
    let x = ones([1, 100])
    for i in range(n):
        let j = 0
        for block in m.h:
            let (y, nk) = block.step(x, ks[j])
            ks[j] = nk
            j = j + 1
    return sum(ks[0]).item() + sum(ks[1]).item()

let m = Net()
print(gen(m, 800))
"#,
        "160000",
    );
}

/// A name first bound under an `if` or a `match` in a loop takes a reference
/// each time it runs, and gives it up as one bound by the loop itself does:
/// the usual first step of a key-value cache.
#[test]
#[cfg(target_os = "linux")]
fn memory_is_flat_for_an_element_named_in_a_branch() {
    runs_in_150_mb(
        r#"fn cache(n: int) -> float:
    let ks: list<Tensor> = []
    for t in range(n):
        for l in range(2):
            if t == 0:
                ks.append(ones([1, 1000]))
            else:
                let past = ks[l]
                ks[l] = tensor_cat([past, ones([1, 1000])], 1)
    return sum(ks[0]).item() + sum(ks[1]).item()

fn branches(n: int) -> float:
    let xs = [ones([200000])]
    let total = 0.0
    let i = 0
    while i < n:
        if i % 2 == 0:
            let a = xs[0]
            total = total + sum(a).item()
        xs[0] = ones([200000])
        i = i + 1
        if i > 1:
            let b = xs[0]
            total = total + sum(b).item()
            continue
    return total

print(cache(200))
print(branches(400))
"#,
        "400000\n119800000",
    );
}

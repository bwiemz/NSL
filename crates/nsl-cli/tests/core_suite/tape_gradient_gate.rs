//! Tensor values the autodiff tape lost track of, each of which gave a wrong
//! gradient without a word.
//!
//! A read of a tensor out of a dict (`d["k"]`, `d.k`) makes a copy, and the
//! copy was not recorded: the path through the dict got no gradient, and
//! `grad(d["k"])` differentiated a copy nothing read.
//!
//! Rebinding the target of a `grad` block inside it freed the tensor the
//! backward pass was still to read, and the gradient came out zero.
//!
//! `return`, `break` and `continue` could jump out of a `grad` block or a train
//! step, leaving the tape recording for the rest of the program.
//!
//! `copy_data` overwrote a tensor without telling the tape.
//!
//! The values `topk` picks had no gradient.
//!
//! A name bound to a borrowed tensor (a parameter, a weight, a list element)
//! and rebound under an `if` was given an unrecorded copy there, taken or not.
//! `match` arms and `let`s in branches freed the tensor the name had borrowed.
//!
//! Every expected value agrees with PyTorch. `--source-ad` falls back to the
//! tape for a block it cannot extract, so most programs run in both modes.

use std::path::Path;
use std::process::{Command, Output};

fn stdlib() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib")
}

/// Tape AD and source AD.
const BOTH_AD: [&[&str]; 2] = [&[], &["--source-ad"]];
/// Tape AD only.
const TAPE_AD: [&[&str]; 1] = [&[]];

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
fn prints(modes: &[&[&str]], source: &str, expected: &str) {
    for flags in modes {
        let dir = tempfile::tempdir().unwrap();
        let mut args = vec!["run"];
        args.extend(*flags);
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
}

/// Build `source` and run it with 150 MB of address space, which it only
/// meets when what each iteration makes is released.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb(modes: &[&[&str]], source: &str) {
    for flags in modes {
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("prog");
        let mut args = vec!["build"];
        args.extend(*flags);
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
}

// ── tensors read out of a dict ──────────────────────────────────────────

#[test]
fn a_tensor_read_out_of_a_dict_carries_its_gradient() {
    prints(
        &BOTH_AD,
        r#"
let w = ones([3]) * 3.0
let d = {"k": w}
let (l1, g1) = grad(w):
    sum(d["k"] * w)
print(g1)
let (l2, g2) = grad(w):
    let inner = {"k": w}
    sum(inner["k"] * inner.k)
print(g2)
let (l3, g3) = grad(w):
    let x = w * 5.0
    let inner = {"y": x}
    sum(inner["y"])
print(g3)
let (l4, g4) = grad(w):
    let xs = [{"k": w}]
    sum(xs[0]["k"] * w)
print(g4)
let (l5, g5) = grad(w):
    let inner = {"a": w, "b": w * 2.0}
    let acc = zeros([3])
    for k in inner:
        acc = acc + inner[k] * w
    sum(acc)
print(g5)
let (l6, g6) = grad(w):
    let inner = {"k": w}
    inner["k"] += w
    sum(inner["k"])
print(g6)
"#,
        "tensor([6.0, 6.0, 6.0])\ntensor([6.0, 6.0, 6.0])\ntensor([5.0, 5.0, 5.0])\n\
         tensor([6.0, 6.0, 6.0])\ntensor([18.0, 18.0, 18.0])\ntensor([2.0, 2.0, 2.0])",
    );
}

/// The member form of a dict made outside the block. `--source-ad` does not
/// yet extract it correctly.
#[test]
fn a_dict_member_read_carries_its_gradient() {
    prints(
        &TAPE_AD,
        r#"
let w = ones([3]) * 3.0
let d = {"k": w}
let (l1, g1) = grad(w):
    sum(d.k * w)
print(g1)
let (l2, g2) = grad(w):
    sum(d.k * d.k)
print(g2)
"#,
        "tensor([6.0, 6.0, 6.0])\ntensor([6.0, 6.0, 6.0])",
    );
}

#[test]
fn a_dict_entry_can_be_the_grad_target() {
    prints(
        &BOTH_AD,
        r#"
let w = ones([3]) * 3.0
let d = {"k": w}
let (l1, g1) = grad(d["k"]):
    sum(d["k"] * d["k"])
print(g1)
let (l2, g2) = grad(d.k):
    sum(d.k * d.k)
print(g2)
let ds = [{"k": w}]
let (l3, g3) = grad((ds[0]["k"])):
    sum(ds[0]["k"] * ds[0].k)
print(g3)
"#,
        "tensor([6.0, 6.0, 6.0])\ntensor([6.0, 6.0, 6.0])\ntensor([6.0, 6.0, 6.0])",
    );
}

#[test]
fn a_train_step_trains_a_parameter_read_through_a_dict() {
    // A dict made in the step, and one returned by `forward`.
    prints(
        &BOTH_AD,
        r#"
model Net:
    w: Tensor = ones([3]) * 3.0
    v: Tensor = ones([3]) * 5.0

let m = Net()

train(model = m, epochs = 1):
    optimizer: SGD(lr = 1.0)
    step(batch):
        let d = {"w": m.w, "v": m.v}
        let loss = sum(d["w"] * d["v"])

print(m.w)
print(m.v)
"#,
        "tensor([-2.0, -2.0, -2.0])\ntensor([2.0, 2.0, 2.0])",
    );
    prints(
        &BOTH_AD,
        r#"
model M:
    a: Tensor = full([2], 5.0)
    b: Tensor = full([2], 1.0)

    fn forward(self, x: Tensor) -> dict<str, Tensor>:
        return {"out": x * self.a}

let m = M()
let x = full([2], 3.0)

train(model = m, epochs = 1):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let r = m.forward(x)
        let loss = sum(r["out"]) + sum(m.b * 2.0)

print(m.a)
print(m.b)
"#,
        "tensor([4.7, 4.7])\ntensor([0.8, 0.8])",
    );
}

/// The tape holds each copy a read made until the backward is done.
#[test]
#[cfg(target_os = "linux")]
fn a_grad_loop_over_dict_reads_releases_them() {
    runs_in_150_mb(
        &BOTH_AD,
        r#"
let w = ones([100000]) * 3.0
let d = {"k": w}
for i in range(400):
    let (l, g) = grad(d["k"]):
        sum(d["k"] * d["k"])
print("done")
"#,
    );
}

// ── names rebound under `if` and `match` ────────────────────────────────

#[test]
fn an_if_that_rebinds_a_borrowed_name_keeps_the_gradient() {
    // The borrow is a parameter, then a weight; the branch is skipped, then
    // taken.
    prints(
        &BOTH_AD,
        r#"
fn of_param(x: Tensor, w: Tensor, flag: bool) -> Tensor:
    let h = x
    if flag:
        h = h * 2.0
    return sum(h * w)

model Net:
    w: Tensor = ones([3]) * 3.0

    fn forward(self, x: Tensor, flag: bool) -> Tensor:
        let a = self.w
        if flag:
            a = a * 2.0
        return sum(a * x)

let w = ones([3]) * 3.0
let (l1, g1) = grad(w):
    of_param(w, w, false)
print(g1)
let (l2, g2) = grad(w):
    of_param(w, w, true)
print(g2)

let m = Net()
let x = ones([3]) * 4.0
let (l3, g3) = grad(m.w):
    m.forward(x, false)
print(g3)
let (l4, g4) = grad(m.w):
    m.forward(x, true)
print(g4)

// In the block itself, and under a loop.
let (l5, g5) = grad(w):
    let h = w
    if false:
        h = h * 2.0
    sum(h * w)
print(g5)
fn looped(x: Tensor, w: Tensor) -> Tensor:
    let h = x
    for i in 0..2:
        if i == 1:
            h = h * 2.0
    return sum(h * w)

let (l6, g6) = grad(w):
    looped(w, w)
print(g6)
"#
        .replace("//", "#")
        .as_str(),
        "tensor([6.0, 6.0, 6.0])\ntensor([12.0, 12.0, 12.0])\n\
         tensor([4.0, 4.0, 4.0])\ntensor([8.0, 8.0, 8.0])\n\
         tensor([6.0, 6.0, 6.0])\ntensor([12.0, 12.0, 12.0])",
    );
}

#[test]
fn a_match_arm_that_rebinds_a_borrowed_name_keeps_the_tensor() {
    prints(
        &BOTH_AD,
        r#"
fn loss(w: Tensor, k: int) -> Tensor:
    let h = w
    match k:
        case 0:
            h = h * 2.0
        case _:
            print("other")
    return sum(h * w)

let w = ones([3]) * 3.0
let (l1, g1) = grad(w):
    loss(w, 0)
print(g1)
let (l2, g2) = grad(w):
    loss(w, 1)
print(g2)
print(loss(w, 1).item())
let junk = ones([3]) * 100.0
print(w)
"#,
        "tensor([12.0, 12.0, 12.0])\nother\ntensor([6.0, 6.0, 6.0])\nother\n27\n\
         tensor([3.0, 3.0, 3.0])",
    );
}

#[test]
fn a_train_step_keeps_the_gradient_of_a_weight_behind_an_alias() {
    // w = 3, d/dw of sum(w * w) is 6, and 12 with the branch taken.
    for (condition, expected) in [
        ("s.item() > 1000.0", "tensor([-3.0, -3.0, -3.0])"),
        ("s.item() < 1000.0", "tensor([-9.0, -9.0, -9.0])"),
    ] {
        prints(
            &TAPE_AD,
            &format!(
                r#"
model Net:
    w: Tensor = ones([3]) * 3.0

let m = Net()

train(model = m, epochs = 1):
    optimizer: SGD(lr = 1.0)
    step(batch):
        let a = m.w
        let s = sum(a * m.w)
        if {condition}:
            a = a * 2.0
        let loss = sum(a * m.w)

print(m.w)
"#
            ),
            expected,
        );
    }
}

#[test]
fn a_name_stays_the_tensor_it_was_bound_to() {
    // A write through the name reaches what it was bound to, and a weight's
    // other name sees the optimizer's updates: an `if` that is not taken used
    // to leave the name holding a copy.
    prints(
        &BOTH_AD,
        r#"
fn write(x: Tensor, c: bool):
    let a = x
    if c:
        a = a * 2.0
    a[0] = 100.0

let p = ones([3])
write(p, false)
print(p)

model Net:
    w: Tensor = ones([3]) * 3.0

let m = Net()
let a = m.w
if false:
    a = m.w * 2.0
let x = ones([3]) * 2.0

train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.1, momentum = 0.9)
    step(batch):
        let loss = sum(m.w * x)

print(m.w)
print(a)
"#,
        "tensor([100.0, 1.0, 1.0])\ntensor([1.878, 1.878, 1.878])\ntensor([1.878, 1.878, 1.878])",
    );
}

/// Each of these freed a tensor that a list, a caller or a model still held.
#[test]
fn a_name_that_borrows_on_one_path_does_not_free_what_it_borrowed() {
    prints(
        &BOTH_AD,
        r#"
fn block(x: Tensor, training: bool):
    if not training:
        let h = x
        print(h)
    else:
        let h = x * 2.0
        print(h)

fn pick(batches: list<Tensor>):
    for i in 0..2:
        if i == 1:
            let b = batches[i]
            print(b)
        else:
            let b = batches[i] * 10.0
            print(b)

fn outer():
    let items = [ones([2]) * 1.0, ones([2]) * 2.0]
    let x = ones([2]) * 100.0
    for i in 0..2:
        x = ones([2]) * 50.0
        let x = items[i]
    let junk = ones([2]) * 7.0
    print(items[0])
    print(items[1])

fn either(v: Tensor, c: bool) -> f64:
    let a = zeros([2])
    if c:
        let a = v
    else:
        a = a + 1.0
    return sum(a).item()

let p = ones([2]) * 3.0
block(p, false)
block(p, false)
print(p)
let batches = [ones([2]) * 1.0, ones([2]) * 2.0]
pick(batches)
print(batches[1])
outer()
let v = ones([2]) * 5.0
print(either(v, true))
let junk = ones([2]) * 100.0
print(v)
"#,
        "tensor([3.0, 3.0])\ntensor([3.0, 3.0])\ntensor([3.0, 3.0])\n\
         tensor([10.0, 10.0])\ntensor([2.0, 2.0])\ntensor([2.0, 2.0])\n\
         tensor([1.0, 1.0])\ntensor([2.0, 2.0])\n10\ntensor([5.0, 5.0])",
    );
}

/// What such a name takes a reference to, and what it is rebound to, is
/// released as the loop goes round.
#[test]
#[cfg(target_os = "linux")]
fn loops_that_rebind_a_borrowed_name_release_each_value() {
    // A list element, a weight in a loop body, a weight in a `while`.
    runs_in_150_mb(
        &BOTH_AD,
        r#"
model Net:
    w: Tensor = ones([100000])

let m = Net()

fn count(m: Net):
    let i = 0
    while i < 400:
        let x = m.w
        let y = x * 2.0
        x = y
        if i > 1000:
            x = m.w
        i = i + 1

for i in range(400):
    let t = zeros([100000]) + 1.0
    let xs = [t]
    let h = xs[0]
    if i < 0:
        h = h * 2.0

for i in range(400):
    let h = m.w
    if i % 2 == 0:
        h = h * 2.0
    let a = m.w
    a = a * 2.0
    for j in 0..2:
        if j == 0:
            let k = m.w
            k = k * 2.0
        else:
            let k = m.w

count(m)
print("done")
"#,
    );
}

/// The branches of an `if` expression are blocks. A name one of them rebound
/// freed what it had borrowed, on the other path too.
#[test]
fn an_if_expression_that_rebinds_a_borrowed_name_keeps_the_tensor() {
    prints(
        &BOTH_AD,
        r#"
fn rebound(v: Tensor, c: bool) -> float:
    let a = v
    let y = if c:
        a = a * 2.0
        a.sum().item()
    else:
        a.sum().item()
    return y

fn loss(w: Tensor, x: Tensor, c: bool) -> Tensor:
    let a = w
    let y = if c:
        a = a * 2.0
        sum(a * x)
    else:
        sum(a * x)
    return y + sum(a * w)

let w = full([3], 3.0)
let x = full([3], 2.0)
for i in range(2):
    print(rebound(w, false))
    print(rebound(w, true))
print(w)
let (l1, g1) = grad(w):
    loss(w, x, true)
print(l1.item())
print(g1)
let (l2, g2) = grad(w):
    loss(w, x, false)
print(l2.item())
print(g2)
"#,
        "9\n18\n9\n18\ntensor([3.0, 3.0, 3.0])\n90\ntensor([16.0, 16.0, 16.0])\n\
         45\ntensor([8.0, 8.0, 8.0])",
    );
}

/// A name declared in such a branch is gone after it, so the reference it
/// takes to what it borrows is released there.
#[test]
#[cfg(target_os = "linux")]
fn a_name_declared_in_an_if_expression_releases_what_it_borrowed() {
    runs_in_150_mb(
        &TAPE_AD,
        r#"
fn f(x: Tensor, c: bool) -> float:
    let t = x * 2.0
    let y = if c:
        let a = t
        if c:
            a = a * 2.0
        a.sum().item()
    else:
        let a = t
        if c:
            a = a * 2.0
        a.sum().item()
    return y

let x = ones([100000])
for i in range(400):
    let s = f(x, false) + f(x, true)
print("done")
"#,
    );
}

/// A loop that declares a name must not empty its slot when the loop is
/// reached again: a later binding of the name, after the loop, left the
/// reference it took there.
#[test]
#[cfg(target_os = "linux")]
fn a_name_bound_again_after_its_loop_keeps_no_extra_reference() {
    runs_in_150_mb(
        &TAPE_AD,
        r#"
# A second loop, and a branch of an `if` expression, bind the name again.
fn two_loops(x: Tensor) -> float:
    let total = 0.0
    for j in range(3):
        for i in range(1):
            let a = x
            total = total + a.sum().item()
        for i in range(1):
            let a = x
            total = total + a.sum().item()
    return total

fn loop_then_if(x: Tensor) -> float:
    let total = 0.0
    for j in range(3):
        for i in range(1):
            let a = x
            total = total + a.sum().item()
        let v = if j >= 0:
            let a = x
            a.sum().item()
        else:
            0.0
        total = total + v
    return total

let x = ones([100000])
for k in range(200):
    let s = two_loops(x * 2.0) + loop_then_if(x * 2.0)
print("done")
"#,
    );
}

/// In a loop the branch may run without running the `let`: what it released
/// last time is not released again.
#[test]
fn a_branch_that_skips_its_let_does_not_release_the_name_twice() {
    prints(
        &TAPE_AD,
        r#"
fn f(x: Tensor) -> float:
    let total = 0.0
    let keep = x
    for i in range(20):
        let y = if i % 3 < 2:
            if i % 3 == 0:
                let a = keep
                if i < 0:
                    a = x * 2.0
                total = total + a.sum().item()
            x * 3.0
        else:
            x * 1.0
        total = total + y.sum().item()
    return total

let x = ones([4])
print(f(x))
print(x.sum().item())
"#,
        "220\n4\n",
    );
}

// ── the grad target rebound in its own block ────────────────────────────

/// The gradient is that of the value the target had on entry.
#[test]
fn rebinding_the_grad_target_in_its_block_keeps_the_gradient() {
    prints(
        &BOTH_AD,
        r#"
let x = tensor([1.0, 2.0, 3.0])
let (l1, g1) = grad(x):
    x = x + 1.0
    sum(x * x)
print(l1.item())
print(g1)

let m = tensor([[1.0, -2.0], [3.0, 0.5]])
let (l2, g2) = grad(m):
    m = m * 2.0
    m = m + m
    sum(m * m)
print(g2)

let base = ones([3]) * 3.0
let (l3, g3) = grad(base):
    let base = base * 2.0
    sum(base * base)
print(g3)

# Rebound after its last use, and under a branch.
let w = ones([3]) * 3.0
let (l4, g4) = grad(w):
    let a = w * w
    w = ones([3]) * 100.0
    sum(a)
print(g4)

fn f(flag: bool):
    let w = ones([3]) * 3.0
    let (l, g) = grad(w):
        if flag:
            w = w * 2.0
        sum(w * w)
    print(g)

f(true)
f(false)
"#,
        "29\ntensor([4.0, 6.0, 8.0])\ntensor([[32.0, -64.0], [96.0, 16.0]])\n\
         tensor([24.0, 24.0, 24.0])\ntensor([6.0, 6.0, 6.0])\n\
         tensor([24.0, 24.0, 24.0])\ntensor([6.0, 6.0, 6.0])",
    );
}

#[test]
#[cfg(target_os = "linux")]
fn grad_loops_release_the_reference_to_the_target() {
    runs_in_150_mb(
        &BOTH_AD,
        r#"
let w = ones([100000])
for i in range(400):
    let x = w * 1.0
    let (l, g) = grad(x):
        x = x * 2.0
        let y = x * x
        sum(y)
    let unread = w * 2.0
    let (l2, g2) = grad(unread):
        sum(w * w)
    let base = ones([100000])
    let (l3, g3) = grad(base):
        let base = base * 2.0
        sum(base * base)
print("done")
"#,
    );
}

// ── jumping out of a block the tape records ─────────────────────────────

#[test]
fn a_jump_out_of_a_grad_block_or_train_step_is_refused() {
    let in_grad = |jump: &str| {
        format!(
            r#"
fn f(w: Tensor) -> Tensor:
    for i in range(3):
        let (l, g) = grad(w):
            if i == 0:
                {jump}
            sum(w * w)
        print(g)
    return w

print(f(ones([3])))
"#
        )
    };
    // The loop inside the block does not make `return` legal.
    let from_inner_loop = r#"
fn f(w: Tensor) -> Tensor:
    let (l, g) = grad(w):
        for i in range(3):
            return w
        sum(w * w)
    return g

print(f(ones([3])))
"#;
    let in_step = |jump: &str| {
        format!(
            r#"
model Net:
    w: Tensor = ones([3])

let m = Net()

for round in range(2):
    train(model = m, epochs = 1):
        optimizer: SGD(lr = 0.1)
        step(batch):
            if round == 0:
                {jump}
            let loss = sum(m.w * m.w)
"#
        )
    };
    for (source, keyword, what) in [
        (in_grad("return w"), "return", "grad block"),
        (in_grad("break"), "break", "grad block"),
        (in_grad("continue"), "continue", "grad block"),
        (from_inner_loop.to_string(), "return", "grad block"),
        (in_step("break"), "break", "train step"),
        (in_step("continue"), "continue", "train step"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let out = nsl(dir.path(), &source, &["check"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let expected = format!("`{keyword}` cannot leave a {what}");
        assert!(
            !out.status.success() && stderr.contains(&expected),
            "expected {expected:?}:\n{stderr}\nprogram:\n{source}"
        );
    }
}

/// Jumps that stay inside the block, and the `return` of a function defined in
/// it, are untouched.
#[test]
fn a_jump_within_a_grad_block_is_allowed() {
    prints(
        &BOTH_AD,
        r#"
let w = ones([3]) * 3.0
let (l, g) = grad(w):
    fn twice(a: int) -> int:
        return a + a
    let acc = zeros([3])
    for i in range(10):
        if i == 0:
            continue
        if i == twice(2):
            break
        acc = acc + w * w
    sum(acc)
print(g)
let y = w * 1.0
y[0] = 100.0
print(y)
"#,
        "tensor([18.0, 18.0, 18.0])\ntensor([100.0, 3.0, 3.0])",
    );
}

// ── copy_data ───────────────────────────────────────────────────────────

/// As PyTorch's `copy_`: the destination stands for the source from there on.
#[test]
fn copy_data_in_a_grad_block_carries_the_gradient() {
    prints(
        &BOTH_AD,
        r#"
let w = tensor([1.0, 2.0, 3.0])
let c = tensor([10.0, 20.0, 30.0])

# From a source of another shape.
let (l1, g1) = grad(w):
    let buf = zeros([1, 3])
    copy_data(buf, (w * 3.0).reshape([3, 1]))
    sum(buf * buf)
print(l1.item())
print(g1)

# A computed tensor overwritten by a constant.
let (l2, g2) = grad(w):
    let y = w * 2.0
    let s = sum(y)
    copy_data(y, c)
    s + sum(y * w)
print(l2.item())
print(g2)

# Twice, the second time from itself.
let (l3, g3) = grad(w):
    let buf = zeros([3])
    copy_data(buf, w)
    copy_data(buf, buf * 2.0)
    sum(buf * w)
print(l3.item())
print(g3)

# Into the target.
let t = tensor([1.0, 2.0, 3.0])
let (l4, g4) = grad(t):
    let s = sum(t + t)
    copy_data(t, c)
    s + sum(t * 2.0)
print(l4.item())
print(g4)
print(t)
"#,
        "126\ntensor([18.0, 36.0, 54.0])\n152\ntensor([12.0, 22.0, 32.0])\n\
         28\ntensor([4.0, 8.0, 12.0])\n132\ntensor([2.0, 2.0, 2.0])\ntensor([10.0, 20.0, 30.0])",
    );
    prints(
        &BOTH_AD,
        r#"
model Net:
    w: Tensor = full([3], 2.0)

let m = Net()

train(model = m, epochs = 1):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let buf = zeros([3])
        copy_data(buf, m.w * 5.0)
        let loss = sum(buf * m.w)

print(m.w)
"#,
        "tensor([0.0, 0.0, 0.0])",
    );
}

/// The backward reads the values the forward saved, not those copied over
/// them: here both factors of a product, an exponential's output, and the
/// target itself. PyTorch refuses some of these and gives the same gradients
/// for the rest.
#[test]
fn copy_data_over_a_saved_tensor_keeps_what_the_backward_reads() {
    prints(
        &BOTH_AD,
        r#"
let w = tensor([1.0, 2.0, 3.0])
let (l, g) = grad(w):
    let y = w * w
    let z = y * y
    copy_data(y, tensor([10.0, 20.0, 30.0]))
    sum(z) + sum(y)
print(l.item())
print(g)

# Saved twice, written twice, through a view of the target.
let v = tensor([[1.0, 2.0], [3.0, 4.0]])
let (l2, g2) = grad(v):
    let flat = v.reshape([4])
    let a = sum(flat * flat)
    let b = sum(flat * flat)
    copy_data(flat, tensor([0.0, 0.0, 0.0, 0.0]))
    copy_data(flat, tensor([1.0, 1.0, 1.0, 1.0]))
    a + b + sum(flat)
print(l2.item())
print(g2)

# Under @no_grad too.
@no_grad
fn poke(t: Tensor):
    copy_data(t, t * 0.0)

let u = tensor([1.0, 2.0, 3.0])
let (l3, g3) = grad(u):
    let x = ones([3]) * 2.0
    let y = x * u
    poke(x)
    sum(y) + sum(x)
print(l3.item())
print(g3)
"#,
        "158\ntensor([4.0, 32.0, 108.0])\n64\ntensor([[4.0, 8.0], [12.0, 16.0]])\n\
         12\ntensor([2.0, 2.0, 2.0])",
    );
}

/// An average of the weights updated inside the step: the gradient saw the
/// values from before the update, which PyTorch needs too.
#[test]
fn a_train_step_may_copy_over_a_weight_the_forward_read() {
    prints(
        &BOTH_AD,
        r#"
model Net:
    w: Tensor = full([2], 2.0)
    ema: Tensor = full([2], 2.0)

    fn forward(self, x: Tensor) -> Tensor:
        return sum(x * self.w) + sum(x * self.ema) * 0.0

let m = Net()
let x = full([2], 1.0)

train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = m(x)
        copy_data(m.ema, m.ema * 0.9 + m.w * 0.1)

print(m.w)
print(m.ema)
"#,
        "tensor([1.6999999, 1.6999999])\ntensor([1.971, 1.971])",
    );
}

/// A saved value is kept aside once per step and released with the tape.
#[test]
#[cfg(target_os = "linux")]
fn copying_over_saved_tensors_in_a_loop_releases_the_copies() {
    runs_in_150_mb(
        &TAPE_AD,
        r#"
let w = ones([100000])
for i in range(1000):
    let (l, g) = grad(w):
        let y = w * 2.0
        let s = sum(y * y) + sum(y * y)
        copy_data(y, w)
        copy_data(y, w)
        s + sum(y)
print("done")
"#,
    );
}

// ── topk ────────────────────────────────────────────────────────────────

#[test]
fn the_values_topk_picks_carry_the_gradient() {
    prints(
        &BOTH_AD,
        r#"
let v = tensor([3.0, 1.0, 2.0])
let (l1, g1) = grad(v):
    sum(topk(v, 2)["values"])
print(g1)

let m = tensor([[1.0, 5.0, 3.0], [9.0, 2.0, 4.0]])
let (l2, g2) = grad(m):
    let picked = topk(m, 2, 1)["values"]
    sum(picked * picked)
print(g2)
let (l3, g3) = grad(m):
    sum(topk(m, 1, 0)["values"] * tensor([[1.0, 2.0, 3.0]]))
print(g3)

# A strided input.
let (l4, g4) = grad(m):
    sum(topk(m.transpose(0, 1), 1, -1)["values"] * tensor([[1.0], [2.0], [3.0]]))
print(g4)

# Every element of this view is the one element of `x`.
let x = tensor([7.0])
let (l5, g5) = grad(x):
    sum(topk(x.expand([3]), 2)["values"])
print(l5.item())
print(g5)

model Net:
    w: Tensor = tensor([3.0, 1.0, 2.0])

let net = Net()

train(model = net, epochs = 1):
    optimizer: SGD(lr = 1.0)
    step(batch):
        let loss = sum(topk(net.w, 1)["values"] * 2.0)

print(net.w)
"#,
        "tensor([1.0, 0.0, 1.0])\ntensor([[0.0, 10.0, 6.0], [18.0, 0.0, 8.0]])\n\
         tensor([[0.0, 2.0, 0.0], [1.0, 0.0, 3.0]])\ntensor([[0.0, 2.0, 0.0], [1.0, 0.0, 3.0]])\n\
         14\ntensor([2.0])\ntensor([1.0, 1.0, 2.0])",
    );
}

/// Over any dim of a 4-D tensor, where `topk`'s picks cross the planes that
/// `maxpool2d`'s backward, which it shares, works through. Over dim 0 and 1 it
/// aborted or dropped gradients.
#[test]
fn topk_over_any_dim_of_a_4d_tensor_carries_the_gradient() {
    prints(
        &BOTH_AD,
        r#"
let a = tensor([[[[1.0, 2.0], [3.0, 4.0]], [[8.0, 1.0], [0.5, 9.0]], [[2.0, 7.0], [6.0, 5.0]]],
                [[[4.0, 3.0], [2.0, 1.0]], [[0.0, 5.0], [9.0, 0.5]], [[7.0, 2.0], [1.0, 6.0]]]])
let (l1, g1) = grad(a):
    sum(topk(a, 1, 0)["values"].reshape([12]) * arange(1.0, 13.0))
print(g1)
let (l2, g2) = grad(a):
    sum(topk(a, 1, 1)["values"].reshape([8]) * arange(1.0, 9.0))
print(g2)
let (l3, g3) = grad(a):
    sum(topk(a, 1, 2)["values"].reshape([12]) * arange(1.0, 13.0))
print(g3)

# Four picks in three planes.
let b = tensor([[[[9.0, 1.0], [1.0, 7.0]], [[2.0, 8.0], [2.0, 1.0]], [[3.0, 3.0], [6.0, 2.0]]]])
let (l4, g4) = grad(b):
    sum(topk(b, 1, 1)["values"].reshape([4]) * arange(1.0, 5.0))
print(g4)

# Fewer picks than planes.
let c = tensor([[[[1.0]], [[5.0]], [[3.0]], [[2.0]], [[4.0]]], [[[9.0]], [[0.0]], [[7.0]], [[8.0]], [[6.0]]]])
let (l5, g5) = grad(c):
    sum(topk(c, 1, 1)["values"].reshape([2]) * arange(1.0, 3.0))
print(g5)
"#,
        "tensor([[[[0.0, 0.0], [3.0, 4.0]], [[5.0, 0.0], [0.0, 8.0]], [[0.0, 10.0], [11.0, 0.0]]], \
         [[[1.0, 2.0], [0.0, 0.0]], [[0.0, 6.0], [7.0, 0.0]], [[9.0, 0.0], [0.0, 12.0]]]])\n\
         tensor([[[[0.0, 0.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 4.0]], [[0.0, 2.0], [3.0, 0.0]]], \
         [[[0.0, 0.0], [0.0, 0.0]], [[0.0, 6.0], [7.0, 0.0]], [[5.0, 0.0], [0.0, 8.0]]]])\n\
         tensor([[[[0.0, 0.0], [1.0, 2.0]], [[3.0, 0.0], [0.0, 4.0]], [[0.0, 6.0], [5.0, 0.0]]], \
         [[[7.0, 8.0], [0.0, 0.0]], [[0.0, 10.0], [9.0, 0.0]], [[11.0, 0.0], [0.0, 12.0]]]])\n\
         tensor([[[[1.0, 0.0], [0.0, 4.0]], [[0.0, 2.0], [0.0, 0.0]], [[0.0, 0.0], [3.0, 0.0]]]])\n\
         tensor([[[[0.0]], [[1.0]], [[0.0]], [[0.0]], [[0.0]]], [[[2.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]]]])",
    );
}

// ── @no_grad ────────────────────────────────────────────────────────────

/// `target` is a constant: the gradient is its value, `2 * w`. The methods
/// with an early return, and with no `return` at all, resume recording on the
/// way out.
#[test]
fn a_no_grad_method_is_a_constant() {
    prints(
        &BOTH_AD,
        r#"
model M:
    w: Tensor = tensor([1.0, 2.0, 3.0])
    @no_grad
    fn target(self, x: Tensor) -> Tensor:
        return x * 2.0
    @no_grad
    fn early(self, x: Tensor, double: bool) -> Tensor:
        if double:
            return x * 2.0
        return x * 4.0
    @no_grad
    fn note(self):
        let unused = self.w * 2.0
    fn forward(self) -> Tensor:
        self.note()
        let c = self.target(self.w)
        return self.w * c

let m = M()
let (l, g) = grad(m.w):
    sum(m.forward())
print(g)
let (l2, g2) = grad(m.w):
    m.note()
    sum(m.w * m.early(m.w, true))
print(g2)
let (l3, g3) = grad(m.w):
    sum(m.early(m.w, false) * m.w)
print(g3)
train(model = m, epochs = 1):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = sum(m.forward())
print(m.w)
"#,
        "tensor([2.0, 4.0, 6.0])\ntensor([2.0, 4.0, 6.0])\ntensor([4.0, 8.0, 12.0])\n\
         tensor([0.8, 1.6, 2.4])",
    );
}

/// `@no_grad` belongs to the function it is written on, not to every function
/// of that name.
#[test]
fn no_grad_marks_one_definition_not_a_name() {
    prints(
        &BOTH_AD,
        r#"
@no_grad
fn helper(x: Tensor) -> Tensor:
    return x * 2.0

fn model_fn(w: Tensor) -> Tensor:
    fn helper(y: Tensor) -> Tensor:
        return y * y
    return sum(helper(w))

fn a(w: Tensor) -> Tensor:
    @no_grad
    fn inner(y: Tensor) -> Tensor:
        return y * 2.0
    return w * inner(w)

fn b(w: Tensor) -> Tensor:
    fn inner(y: Tensor) -> Tensor:
        return y * y
    return inner(w)

let w = tensor([1.0, 2.0, 3.0])
let (l1, g1) = grad(w):
    model_fn(w)
print(g1)
let (l2, g2) = grad(w):
    sum(b(w))
print(g2)
let (l3, g3) = grad(w):
    sum(a(w))
print(g3)
let (l4, g4) = grad(w):
    sum(helper(w) * w)
print(g4)
"#,
        "tensor([2.0, 4.0, 6.0])\ntensor([2.0, 4.0, 6.0])\ntensor([2.0, 4.0, 6.0])\n\
         tensor([2.0, 4.0, 6.0])",
    );
}

/// The imported model's method is inlined by source AD from the module that
/// declares it, so it must know of the decorator too.
#[test]
fn an_imported_no_grad_method_is_a_constant() {
    let library = r#"
model M:
    w: Tensor = tensor([1.0, 2.0, 3.0])
    @no_grad
    fn target(self, x: Tensor) -> Tensor:
        return x * 2.0
    fn forward(self) -> Tensor:
        return self.w * self.target(self.w)
"#;
    let source = r#"
from no_grad_lib import M
let m = M()
train(model = m, epochs = 1):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = sum(m.forward())
print(m.w)
"#;
    for flags in BOTH_AD {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("no_grad_lib.nsl"), library).unwrap();
        let mut args = vec!["run"];
        args.extend(flags);
        let out = nsl(dir.path(), source, &args);
        assert!(
            out.status.success(),
            "{flags:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim_end(),
            "tensor([0.8, 1.6, 2.4])",
            "{flags:?}"
        );
    }
}

/// Pausing the tape does not let a write change what the backward will read.
#[test]
fn a_write_over_a_saved_tensor_under_no_grad_is_refused() {
    let source = r#"
@no_grad
fn poke(t: Tensor):
    t[0] = 5.0

let w = tensor([1.0, 2.0, 3.0])
let x = ones([3])
let (l, g) = grad(w):
    let y = x * w
    poke(x)
    sum(y)
print(g)
"#;
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &["run"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr.contains("an earlier `Mul` saved"),
        "{:?}\n{stderr}",
        out.status
    );
}

// ── nested grad blocks ──────────────────────────────────────────────────

#[track_caller]
fn refused(source: &str, message: &str) {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &["run"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr.contains(message),
        "{:?}\n{stderr}\nprogram:\n{source}",
        out.status
    );
}

/// Starting the tape discards what is on it, so the outer gradient of each of
/// these was zero.
#[test]
fn a_grad_block_written_inside_another_is_a_compile_error() {
    for source in [
        r#"
let w = ones([3]) * 3.0
let (l1, g1) = grad(w):
    let (l2, g2) = grad(w):
        sum(w * w)
    sum(w * w)
print(g1)
"#,
        r#"
model Net:
    w: Tensor = ones([3]) * 3.0

let m = Net()
let x = ones([3])
train(model = m, epochs = 1):
    optimizer: SGD(lr = 1.0)
    step(batch):
        let (l2, g2) = grad(x):
            sum(x * x)
        let loss = sum(m.w * m.w)
print(m.w)
"#,
    ] {
        refused(source, "cannot run inside another one");
    }
}

#[test]
fn a_grad_block_reached_through_a_call_inside_another_is_refused() {
    let inner = r#"
fn inner(x: Tensor) -> Tensor:
    let (l, g) = grad(x):
        sum(x * x)
    return g
"#;
    for rest in [
        r#"
let w = ones([3]) * 3.0
let (l1, g1) = grad(w):
    sum(w * w * inner(ones([3])))
print(g1)
"#,
        r#"
model Net:
    w: Tensor = ones([3]) * 3.0

let m = Net()
train(model = m, epochs = 1):
    optimizer: SGD(lr = 1.0)
    step(batch):
        let loss = sum(m.w * inner(ones([3])))
print(m.w)
"#,
        r#"
@no_grad
fn quietly(x: Tensor) -> Tensor:
    return inner(x)

let w = ones([3]) * 3.0
let (l1, g1) = grad(w):
    sum(w * quietly(w))
print(g1)
"#,
    ] {
        refused(&format!("{inner}{rest}"), "started inside another one");
    }
}

/// One after another, and inside a function that pauses a tape that is not
/// recording, grad blocks are fine.
#[test]
fn grad_blocks_that_do_not_overlap_are_unchanged() {
    prints(
        &BOTH_AD,
        r#"
fn inner(x: Tensor) -> Tensor:
    let (l, g) = grad(x):
        sum(x * x)
    return g

@no_grad
fn quietly(x: Tensor) -> Tensor:
    return inner(x)

let w = ones([3]) * 3.0
print(quietly(w))
let (l1, g1) = grad(w):
    sum(w * w)
print(g1)
print(inner(w))
"#,
        "tensor([6.0, 6.0, 6.0])\ntensor([6.0, 6.0, 6.0])\ntensor([6.0, 6.0, 6.0])",
    );
}

/// A source-AD inner block records its operations on the outer tape instead
/// of starting its own, so these keep working there.
#[test]
fn source_ad_inner_blocks_still_nest() {
    prints(
        &[&["--source-ad"]],
        r#"
fn inner(x: Tensor) -> Tensor:
    let (l, g) = grad(x):
        sum(x * x)
    return g

let w = ones([3]) * 3.0
let (l1, g1) = grad(w):
    sum(w * w * inner(ones([3])))
print(g1)
let (l2, g2) = grad(w):
    let (l3, g3) = grad(w):
        sum(w * w * w)
    sum(g3 * w)
print(g2)
"#,
        "tensor([12.0, 12.0, 12.0])\ntensor([81.0, 81.0, 81.0])",
    );
}

// ── one tensor under two names ──────────────────────────────────────────

/// Weight decay (and the momentum it feeds) was applied once per name.
/// The expected values are PyTorch's gradients of the one tensor under each
/// optimizer's update rule (`torch.optim.AdamW` itself for AdamW; decoupled
/// decay for SGD and Lion, as `nsl.optim` has them).
#[test]
fn a_tensor_under_two_names_is_stepped_once() {
    let mut source = String::from(
        r#"
model Net(p: Tensor):
    a: Tensor = p
    b: Tensor = p
    fn forward(self, x: Tensor, y: Tensor) -> Tensor:
        return self.a * x + self.a * self.b * y * 0.25

let x = tensor([1.0, 1.0])
let y = tensor([2.0, 2.0])
"#,
    );
    for (i, (optimizer, header)) in [
        ("AdamW(lr = 0.1, weight_decay = 0.5)", "epochs = 3"),
        ("AdamW(lr = 0.1, weight_decay = 0.5)", "epochs = 6, grad_accumulation = 2"),
        ("SGD(lr = 0.1, weight_decay = 0.5)", "epochs = 3"),
        ("SGD(lr = 0.1, momentum = 0.9, weight_decay = 0.5)", "epochs = 3"),
        ("Lion(lr = 0.1, weight_decay = 0.5)", "epochs = 3"),
    ]
    .iter()
    .enumerate()
    {
        source.push_str(&format!(
            r#"
let m{i} = Net(tensor([2.0, 3.0]))
train(model = m{i}, {header}):
    optimizer: {optimizer}
    step(batch):
        let loss = sum(m{i}.forward(x, y))
print(m{i}.a)
print(m{i}.b)
"#
        ));
    }
    let each_twice = |values: &[&str]| -> String {
        values.iter().map(|v| format!("tensor({v})\ntensor({v})\n")).collect()
    };
    prints(
        &BOTH_AD,
        &source,
        &each_twice(&[
            "[1.4303696, 2.287674]",
            #[cfg(feature = "experimental-fase")]
            "[1.4303696, 2.2876742]",
            #[cfg(not(feature = "experimental-fase"))]
            "[1.4303696, 2.287674]",
            "[0.97099996, 1.5851249]",
            "[0.26449996, 0.64462495]",
            "[1.4294999, 2.286875]",
        ]),
    );
}

/// Muon's orthogonalized step and the clipped paths have their own update
/// code. Each must leave a tied weight exactly where it leaves one field.
#[test]
fn a_tied_weight_trains_like_one_weight() {
    let program = |tied: bool, optimizer: &str, header: &str| {
        let (second, read, print) = if tied {
            ("    b: Tensor = p\n", "self.b", "print(m.b)\n")
        } else {
            ("", "self.a", "print(m.a)\n")
        };
        format!(
            r#"
model Net(p: Tensor):
    a: Tensor = p
{second}    fn forward(self, x: Tensor) -> Tensor:
        let h = x @ self.a
        return h * (x @ {read}) * 0.25 + h

let x = tensor([[1.0, 0.5], [0.25, 2.0]])
let m = Net(tensor([[2.0, 3.0, 1.0], [0.5, -1.0, 4.0]]))
train(model = m, {header}):
    optimizer: {optimizer}
    step(batch):
        let loss = sum(m.forward(x))
print(m.a)
{print}"#
        )
    };
    for (optimizer, header) in [
        ("Muon(lr = 0.1, momentum = 0.9, weight_decay = 0.5)", "epochs = 3"),
        ("AdamW(lr = 0.1, weight_decay = 0.5)", "epochs = 3, grad_clip = 1.0"),
        (
            "AdamW(lr = 0.1, weight_decay = 0.5)",
            "epochs = 4, grad_accumulation = 2, grad_clip = 1.0",
        ),
    ] {
        for flags in BOTH_AD {
            let [tied, single] = [true, false].map(|tied| {
                let dir = tempfile::tempdir().unwrap();
                let mut args = vec!["run"];
                args.extend(flags);
                let out = nsl(dir.path(), &program(tied, optimizer, header), &args);
                assert!(
                    out.status.success(),
                    "{}",
                    String::from_utf8_lossy(&out.stderr)
                );
                String::from_utf8(out.stdout).unwrap()
            });
            assert_eq!(tied, single, "{optimizer} {header} {flags:?}");
        }
    }
}

/// The zero tensor that stands in for a second name needs storage of its own:
/// one that overlapped the slot's moments was declined by the native optimizer
/// kernel, so every step of it went through temporaries. A tied model releases
/// about as many tensors a step as one with two separate weights.
#[test]
fn a_tied_weight_is_stepped_without_temporaries() {
    let frees = |second: &str, optimizer: &str, epochs: usize, flags: &[&str]| {
        let source = format!(
            r#"
model Net(p: Tensor, q: Tensor):
    a: Tensor = p
    b: Tensor = {second}

let m = Net(randn([4, 4]) * 0.1, randn([4, 4]) * 0.1)
let x = ones([2, 4])
train(model = m, epochs = {epochs}):
    optimizer: {optimizer}
    step(batch):
        let loss = mean((x @ m.a @ m.b) ** 2.0)
"#
        );
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("program.nsl");
        std::fs::write(&program, &source).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
            .arg("run")
            .args(flags)
            .arg(&program)
            .current_dir(dir.path())
            .env("NSL_STDLIB_PATH", stdlib())
            .env("NSL_DEBUG_MEM_TRACE", "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stderr}\nprogram:\n{source}");
        stderr.matches("[tensor-trace] free").count()
    };
    for optimizer in [
        "AdamW(lr = 0.001, weight_decay = 0.1)",
        "SGD(lr = 0.001, momentum = 0.9)",
    ] {
        for flags in BOTH_AD {
            let per_step = |second| {
                let short = frees(second, optimizer, 2, flags);
                (frees(second, optimizer, 12, flags) - short) / 10
            };
            let (tied, separate) = (per_step("p"), per_step("q"));
            assert!(
                tied < separate + 8,
                "{optimizer} {flags:?}: {tied} frees a step tied, {separate} separate"
            );
        }
    }
}

/// A resumed run steps the tied weight as the uninterrupted one does, and
/// the checkpoint keeps both names.
#[test]
fn a_tied_weight_resumes_from_a_checkpoint() {
    let program = |header: &str| {
        format!(
            r#"
model Net(p: Tensor):
    a: Tensor = p
    b: Tensor = p
    fn forward(self, x: Tensor, y: Tensor) -> Tensor:
        return self.a * x + self.a * self.b * y * 0.25

let x = tensor([1.0, 1.0])
let y = tensor([2.0, 2.0])
let m = Net(tensor([2.0, 3.0]))
train(model = m, {header}):
    optimizer: AdamW(lr = 0.1, weight_decay = 0.5)
    step(batch):
        let loss = sum(m.forward(x, y))
print(m.a)
print(m.b)
"#
        )
    };
    let dir = tempfile::tempdir().unwrap();
    let first = program(r#"epochs = 1, checkpoint_save = "ck.nslm", checkpoint_every = 1"#);
    let out = nsl(dir.path(), &first, &["run"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let resumed = program(r#"epochs = 3, checkpoint_load = "ck.nslm""#);
    let out = nsl(dir.path(), &resumed, &["run"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "tensor([1.4303696, 2.287674])\ntensor([1.4303696, 2.287674])\n"
    );
}

// ── parameters in a list, dict or tuple field ───────────────────────────

/// Such parameters were never trained and never saved, without a word.
#[test]
fn parameters_in_a_container_field_are_a_compile_error() {
    let train = r#"
train(model = m, epochs = 1):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = sum(m.w * m.w)
"#;
    for (model, path) in [
        ("    ws: list<Tensor> = [ones([2]), ones([2])]\n", "Net.ws"),
        ("    layers: list<Blk> = [Blk(), Blk()]\n", "Net.layers"),
        ("    d: dict<str, Tensor> = {\"a\": ones([2])}\n", "Net.d"),
        ("    pair: (Tensor, Tensor) = (ones([2]), ones([2]))\n", "Net.pair"),
        ("    n: list<list<Tensor>> = [[ones([2])]]\n", "Net.n"),
        ("    sub: Holder = Holder()\n", "Net.sub.ws"),
        ("    blocks: [Holder; 2] = Holder()\n", "Net.blocks.0.ws"),
    ] {
        let source = format!(
            r#"
model Blk:
    w: Tensor = ones([2])

model Holder:
    w: Tensor = ones([2])
    ws: list<Tensor> = [ones([2])]

model Net:
    w: Tensor = ones([2])
{model}
let m = Net()
"#
        );
        let message = format!("train(): `{path}` holds parameters in a list, dict or tuple");
        refused(&format!("{source}{train}"), &message);
        for (surface, call) in [
            ("model_save", "model_save(m, \"w.nslm\")\n"),
            ("model_load", "model_load(m, \"w.nslm\")\n"),
        ] {
            refused(
                &format!("{source}{call}"),
                &format!("{surface}(): `{path}` holds parameters"),
            );
        }
    }
}

#[test]
fn an_imported_model_with_parameters_in_a_list_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("list_lib.nsl"),
        "model Net:\n    w: Tensor = ones([2])\n    ws: list<Tensor> = [ones([2])]\n",
    )
    .unwrap();
    let out = nsl(
        dir.path(),
        "from list_lib import Net\nlet m = Net()\nmodel_save(m, \"w.nslm\")\n",
        &["run"],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr.contains("`Net.ws` holds parameters"),
        "{stderr}"
    );
}

/// Lists that hold no parameters: other element types, a list that starts
/// out empty, and a field marked as state by its name.
#[test]
fn container_fields_without_parameters_are_allowed() {
    prints(
        &BOTH_AD,
        r#"
model Net:
    w: Tensor = tensor([1.0, 2.0])
    dims: list<int> = [2, 2]
    names: dict<str, str> = {"a": "b"}
    history: list<Tensor> = []
    _cache: list<Tensor> = [ones([2])]

    fn forward(self, x: Tensor) -> Tensor:
        return self.w * x + self._cache[0] * float(self.dims[0])

let m = Net()
train(model = m, epochs = 1):
    optimizer: SGD(lr = 0.5)
    step(batch):
        let loss = sum(m.forward(ones([2])))
model_save(m, "w.nslm")
model_load(m, "w.nslm")
print(m.w)
"#,
        "tensor([0.5, 1.5])",
    );
}

// ── f64 ─────────────────────────────────────────────────────────────────

/// The embedding rule made an f32 gradient for an f64 table. The values are
/// PyTorch's, to the last f64 digit.
#[test]
fn an_f64_embedding_gets_an_f64_gradient() {
    prints(
        &BOTH_AD,
        r#"
let table = tensor([[1.0, 2.0], [3.0, 4.0]]).to(f64)
let ids = tensor([1, 0, 1])
let (l, g) = grad(table):
    sum(embedding_lookup(table, ids) @ table) * 0.1
print(g)
"#,
        "tensor([[1.0, 1.4000000000000001], [1.6, 2.4000000000000004]])",
    );
}

/// A parameter the loss does not reach (and every later name of a tied one)
/// got f32 zeros, and the optimizer aborted on the mix. Tape AD only: a
/// `--source-ad` train step on an f64 model aborts for another reason (its
/// seed gradient is f32).
#[test]
fn f64_parameters_train_with_or_without_a_gradient() {
    prints(
        &TAPE_AD,
        r#"
let ids = tensor([1, 0, 1])

model Net:
    table: Tensor = tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).to(f64)
    unused: Tensor = tensor([1.0, 2.0]).to(f64)

let m = Net()
train(model = m, epochs = 2):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let e = embedding_lookup(m.table, ids)
        let loss = sum(e * e) * 0.3
print(m.table)
print(m.unused)

model Pair:
    w: Tensor = tensor([1.0, 2.0]).to(f64)
    unused: Tensor = tensor([1.0, 2.0]).to(f64)

let p = Pair()
train(model = p, epochs = 2):
    optimizer: AdamW(lr = 0.1, weight_decay = 0.01)
    step(batch):
        let loss = sum(p.w * tensor([1.0, 1.0]).to(f64))
print(p.w)
print(p.unused)

model Tied(v: Tensor):
    a: Tensor = v
    b: Tensor = v

let t = Tied(tensor([1.0, 2.0]).to(f64))
train(model = t, epochs = 2):
    optimizer: AdamW(lr = 0.1, weight_decay = 0.01)
    step(batch):
        let loss = sum(t.a * t.b)
print(t.b)
"#,
        "tensor([[0.8835999999999999, 1.7671999999999999], [2.3232, 3.0976], [5.0, 6.0]])\n\
         tensor([1.0, 2.0])\n\
         tensor([0.7981010019990007, 1.7961020019990006])\n\
         tensor([0.998001, 1.996002])\n\
         tensor([0.7985190271685215, 1.7962725886447977])",
    );
}

// ── grad targets ────────────────────────────────────────────────────────

/// A list, tuple, model or number as the target aborted with "invalid tensor
/// handle" (or in the Cranelift verifier). A computed tensor gave zeros: the
/// block has no name to read it by.
#[test]
fn a_grad_target_that_is_not_one_stored_tensor_is_a_compile_error() {
    let prelude = r#"
model M:
    w: Tensor = ones([2])
    fn get(self) -> Tensor:
        return self.w

struct S:
    t: Tensor

let a = ones([2])
let b = ones([2])
let l = [a, b]
let pair = (a, b)
let m = M()
let s = S(t=a)
let n = 3
"#;
    const COMPUTED: &str = "must be a tensor the block can read by the same name";
    const NOT_A_TENSOR: &str = "must be one tensor, and this is";
    for (target, message) in [
        ("[a, b]", COMPUTED),
        ("(a, b)", COMPUTED),
        ("a * 1.0", COMPUTED),
        ("w_of(a)", COMPUTED),
        ("m.get()", COMPUTED),
        ("a[0]", COMPUTED),
        ("a[0..1]", COMPUTED),
        ("3.0", COMPUTED),
        ("m", NOT_A_TENSOR),
        ("s", NOT_A_TENSOR),
        ("l", NOT_A_TENSOR),
        ("pair", NOT_A_TENSOR),
        ("n", NOT_A_TENSOR),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let source = format!(
            "fn w_of(x: Tensor) -> Tensor:\n    return x\n{prelude}\
             let (loss, g) = grad({target}):\n    sum(a * b)\nprint(g)\n"
        );
        let out = nsl(dir.path(), &source, &["check"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains(message),
            "grad({target}): {stderr}"
        );
    }
}

#[test]
fn every_way_of_naming_a_stored_tensor_is_a_grad_target() {
    prints(
        &BOTH_AD,
        r#"
model M:
    w: Tensor = ones([2])
    fn own(self) -> Tensor:
        let (l, g) = grad(self.w):
            sum(self.w * 3.0)
        return g

struct S:
    t: Tensor

let a = ones([2])
let l = [a]
let pair = (a, a)
let d = {"k": a}
let ds = [{"k": a}]
let s = S(t=a)
let m = M()
let (v1, g1) = grad(a):
    sum(a * 2.0)
let (v2, g2) = grad(l[0]):
    sum(a * 2.0)
let (v3, g3) = grad(pair[1]):
    sum(a * 2.0)
let (v4, g4) = grad(d.k):
    sum(a * 2.0)
let (v5, g5) = grad((ds[0]["k"])):
    sum(a * 2.0)
let (v6, g6) = grad(s.t):
    sum(a * 2.0)
let (v7, g7) = grad(m.w):
    sum(m.w * 2.0)
print(g1 + g2 + g3 + g4 + g5 + g6 + g7)
print(m.own())
"#,
        "tensor([14.0, 14.0])\ntensor([3.0, 3.0])",
    );
}

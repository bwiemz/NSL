//! What `let (a, b) = ...` and `grad` bind is released when it is bound again.
//! Both used to declare a fresh slot each time and drop the old pointer, so a
//! training loop written with `grad` grew with every step.
//!
//! Releasing one tensor too many is the worse failure, so much of this file is
//! programs that keep a value while the name it came from moves on: borrowed
//! from a list, a struct or a model, copied, stored, captured or returned.
//! They run with `MALLOC_PERTURB_`, under which freed memory is overwritten at
//! once, and the runtime aborts on a tensor it has already freed.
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

#[track_caller]
fn prints(source: &str, expected: &str) {
    prints_with(&[], source, expected);
}

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb_with(flags: &[&str], source: &str) {
    runs_in_150_mb_in(tempfile::tempdir().unwrap().path(), flags, source);
}

/// `runs_in_150_mb_with`, building in `dir`: beside the modules it imports.
#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb_in(dir: &Path, flags: &[&str], source: &str) {
    let program = dir.join("prog");
    let mut args = vec!["build"];
    args.extend(flags);
    args.extend(["-o", program.to_str().unwrap()]);
    let out = nsl(dir, source, &args);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 150000; exec ./prog")
        .current_dir(dir)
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

#[cfg(target_os = "linux")]
#[track_caller]
fn runs_in_150_mb(source: &str) {
    runs_in_150_mb_with(&[], source);
}

/// The training loop written by hand: an 800 KB gradient a step.
#[test]
#[cfg(target_os = "linux")]
fn a_grad_loop_releases_the_loss_and_the_gradient() {
    for flags in BOTH_AD {
        runs_in_150_mb_with(
            flags,
            r#"let x = randn([16, 1000])
let w = randn([1000, 100])
for i in range(400):
    let (loss, g) = grad(w):
        mean((x @ w - 1.0) * (x @ w - 1.0))
    w = w - g * 0.001
print("done")
"#,
        );
    }
}

/// The body's `let`s are variables on the tape, and are released like the
/// loop's own.
#[test]
#[cfg(target_os = "linux")]
fn a_grad_body_releases_its_locals() {
    for flags in BOTH_AD {
        runs_in_150_mb_with(
            flags,
            r#"let x = ones([200, 200])
let w = ones([200, 200]) * 0.001
for i in 0..300:
    if i >= 0:
        let (l, g) = grad(w):
            let pred = x @ w
            let diff = pred - 1.0
            mean(diff * diff)
print("done")
"#,
        );
    }
}

/// Source AD makes a scalar tensor for every literal of a `grad` block, and
/// one the backward pass starts from.
#[test]
#[cfg(target_os = "linux")]
fn a_grad_loop_releases_its_literals() {
    let terms = vec!["0.5"; 40].join(" + ");
    let source = format!(
        r#"let w = arange(1.0, 5.0)
for i in range(60000):
    let (loss, g) = grad(w):
        sum(w * ({terms}))
print("done")
"#
    );
    for flags in BOTH_AD {
        runs_in_150_mb_with(flags, &source);
    }
}

/// `grad` in a function a loop calls.
#[test]
#[cfg(target_os = "linux")]
fn grad_in_a_called_function_releases_its_outputs() {
    for flags in BOTH_AD {
        runs_in_150_mb_with(
            flags,
            r#"fn step(w: Tensor, x: Tensor) -> float:
    let (loss, g) = grad(w):
        mean((x @ w - 1.0) * (x @ w - 1.0))
    return loss.item()
let x = ones([200, 200])
let w = ones([200, 200]) * 0.001
for i in 0..300:
    let l = step(w, x)
print("done")
"#,
        );
    }
}

/// A literal, a variable holding one, and names taken apart inside it.
#[test]
#[cfg(target_os = "linux")]
fn destructured_literals_are_released() {
    runs_in_150_mb(
        r#"let w = ones([500, 500])
for i in range(200):
    let (a, b) = (w * 2.0, w * 3.0)
    let [c, d] = [w * 4.0, w * 5.0]
    let (e, (f, _)) = (w * 6.0, (w * 7.0, w * 8.0))
    let pair = (w * 9.0, w)
    let (h, k) = pair
    let (_, *rest) = (w * 10.0, w)
    let (first, *_) = (w * 11.0, w * 12.0)
print("done")
"#,
    );
}

/// Tuples that functions, methods and an imported module build.
#[test]
#[cfg(target_os = "linux")]
fn destructured_returns_are_released() {
    runs_in_150_mb(
        r#"fn two(w: Tensor) -> (Tensor, Tensor):
    let a = w * 2.0
    let b = w * 3.0
    return (a, b)
fn nested(w: Tensor) -> ((Tensor, Tensor), float):
    return ((w * 2.0, w), 1.0)
model M:
    w: Tensor = ones([500, 500])
    fn both(self) -> (Tensor, Tensor):
        let doubled = self.w * 2.0
        return (doubled, self.w)
fn tail(w: Tensor) -> (Tensor, Tensor):
    return two(w)
fn local(w: Tensor, fresh: bool) -> (Tensor, Tensor):
    if fresh:
        return (w * 2.0, w * 3.0)
    let out = tail(w)
    return out
fn inside(w: Tensor) -> float:
    let (a, b) = two(w)
    return a.sum().item()
let w = ones([500, 500])
let m = M()
for i in range(100):
    let (a, b) = two(w)
    let ((c, d), e) = nested(w)
    let (f, g) = m.both()
    let pair = two(w)
    let (h, k) = pair
    let _ = inside(w)
    let (_, l) = two(w)
    let (n, o) = tail(w)
    let (p, q) = local(w, i % 2 == 0)
    let (r, t) = (w * 4.0, w) if i % 2 == 0 else (w * 5.0, w)
print("done")
"#,
    );
}

/// Names bound in an `if` or a `match` arm, and loops inside loops that are
/// left early.
#[test]
#[cfg(target_os = "linux")]
fn names_bound_in_blocks_of_a_loop_are_released() {
    runs_in_150_mb(
        r#"let w = ones([500, 500])
for i in range(200):
    if i % 2 == 0:
        let y = w * 2.0
    else:
        let (a, b) = (w * 3.0, w * 4.0)
    match i % 3:
        case 0:
            let z = w * 5.0
        case _:
            let (c, d) = (w * 6.0, w)
    for j in range(3):
        let (e, f) = (w * 7.0, w * 8.0)
        if j == 1:
            break
    let k = 0
    while k < 2:
        k = k + 1
        let (g, h) = (w * 9.0, w)
        if k == 1:
            continue
    match w * 2.0:
        case t:
            let s = t.sum()
print("done")
"#,
    );
}

/// The names copy, store, capture and return what they were bound to; each
/// kept value outlives the next binding.
#[test]
fn a_kept_value_outlives_the_next_binding() {
    prints(
        r#"fn two(k: float) -> (Tensor, Tensor):
    let a = ones([2]) * k
    return (a, a * 10.0)
let kept = []
let boxed = {"first": ones([2])}
let alias = ones([2])
for i in 0..3:
    let (a, b) = two(float(i + 1))
    let copy = a
    kept.append(b)
    kept.append(a)
    if i == 0:
        boxed["first"] = a
        alias = b
    let (c, d) = (a, a)
    let (e, f) = (c * 2.0, d)
    print(copy.sum().item() + e.sum().item() + f.sum().item())
let junk = ones([2]) * 99.0
for t in kept:
    print(t.sum().item())
print(boxed["first"].sum().item())
print(alias.sum().item())
"#,
        "8\n16\n24\n20\n2\n40\n4\n60\n6\n2\n20",
    );
}

/// The two names of a swap trade references.
#[test]
fn a_swap_keeps_both_tensors() {
    prints(
        r#"let (a, b) = (ones([2]), ones([2]) * 2.0)
for i in 0..5:
    let (a, b) = (b, a)
    let (a, b) = (a * 1.0, b)
let junk = ones([2]) * 99.0
print(a.sum().item())
print(b.sum().item())
"#,
        "4\n2",
    );
}

#[test]
fn a_returned_tuple_outlives_the_function() {
    prints(
        r#"fn mix(p: Tensor) -> (Tensor, Tensor, Tensor, float):
    let t = p * 2.0
    let u = t
    return (p, t, u, t.sum().item())
fn pick(xs: List<Tensor>, i: int) -> (Tensor, Tensor):
    let head = xs[i]
    let made = head * 3.0
    return (head, made)
let x = ones([2])
let xs = [ones([2]) * 5.0]
for i in 0..3:
    let (p, t, u, s) = mix(x)
    let (h, m) = pick(xs, 0)
    print(p.sum().item() + t.sum().item() + u.sum().item() + s + h.sum().item() + m.sum().item())
let junk = ones([2]) * 99.0
print(x.sum().item())
print(xs[0].sum().item())
"#,
        "54\n54\n54\n2\n10",
    );
}

/// Destructuring what somebody else holds takes references, and gives back
/// only those. These freed the list's own tensors when the function returned.
#[test]
fn a_borrowed_tuple_keeps_its_tensors() {
    prints(
        r#"struct S:
    pair: (Tensor, Tensor)
fn make(k: float) -> (Tensor, Tensor):
    return (ones([2]) * k, ones([2]) * (k + 1.0))
fn from_list(xs: List<Tensor>) -> float:
    let (a, b) = xs
    return a.sum().item() + b.sum().item()
fn from_field(s: S) -> float:
    let (a, b) = s.pair
    return a.sum().item() + b.sum().item()
fn from_nested(ys: List<(Tensor, Tensor)>) -> float:
    let (a, b) = ys[0]
    return a.sum().item() + b.sum().item()
let xs = [ones([2]), ones([2]) * 2.0]
let s = S(pair = (ones([2]) * 3.0, ones([2]) * 4.0))
let ys = [make(5.0)]
for i in 0..3:
    print(from_list(xs) + from_field(s) + from_nested(ys))
    let (p, q) = xs
    let (r, t) = ys[0]
let junk = ones([2]) * 99.0
print(from_list(xs))
print(from_field(s))
print(from_nested(ys))
"#,
        "42\n42\n42\n6\n14\n22",
    );
}

/// A call that hands on a tuple it was given is not one that builds its own.
#[test]
fn a_passed_through_tuple_keeps_its_tensors() {
    prints(
        r#"fn make(k: float) -> (Tensor, Tensor):
    return (ones([2]) * k, ones([2]) * (k + 1.0))
fn same(p: (Tensor, Tensor)) -> (Tensor, Tensor):
    return p
fn either(p: (Tensor, Tensor), fresh: bool) -> (Tensor, Tensor):
    if fresh:
        return (ones([2]), ones([2]))
    return p
let pair = make(2.0)
for i in 0..3:
    let (a, b) = same(pair)
    let (c, d) = either(pair, i == 0)
let junk = ones([2]) * 99.0
let (a, b) = pair
print(a.sum().item() + b.sum().item())
"#,
        "10",
    );
}

/// A `grad` block inside an `if` did not build: what computing its loss left
/// behind was freed after the branch.
#[test]
fn grad_runs_inside_a_branch() {
    for flags in BOTH_AD {
        prints_with(
            flags,
            r#"let w = ones([2])
for i in 0..3:
    if i != 1:
        let (loss, g) = grad(w):
            sum(w * w * 2.0)
        print(loss.item() + g.sum().item())
print("done")
"#,
            "12\n12\ndone",
        );
    }
}

/// A closure's tuple, and a list's element, are not the statement's own.
#[test]
fn a_tuple_of_unknown_origin_is_borrowed() {
    prints(
        r#"fn make(k: float) -> (Tensor, Tensor):
    return (ones([2]) * k, ones([2]) * (k + 1.0))
fn take(n: int) -> float:
    let held = make(1.0)
    let other = make(3.0)
    let both = [held, other]
    let get = |k: int| both[k]
    let total = 0.0
    for i in 0..n:
        let (a, b) = get(i % 2)
        total = total + a.sum().item() + b.sum().item()
    let (c, d) = both[1]
    let (e, f) = both[0]
    let junk = ones([2]) * 99.0
    return total + held[0].sum().item() + other[1].sum().item() + c.sum().item() + e.sum().item()
for i in 0..3:
    print(take(4))
"#,
        "58\n58\n58",
    );
}

/// A local function of the same name as one that builds its tuple may hand out
/// a tuple it holds.
#[test]
fn a_shadowing_function_is_not_taken_for_the_module_s() {
    prints(
        r#"fn split(x: Tensor) -> (Tensor, Tensor):
    return (x * 2.0, x * 3.0)
fn make() -> (Tensor, Tensor):
    return (ones([2]), ones([2]))
fn use(held: (Tensor, Tensor)) -> float:
    let split = |x: Tensor| held
    for i in 0..3:
        let (a, b) = split(ones([2]))
    let (c, d) = held
    return c.sum().item() + d.sum().item()
let held = make()
print(use(held))
let junk = ones([2]) * 99.0
let (a, b) = held
print(a.sum().item() + b.sum().item())
"#,
        "4\n4",
    );
}

/// `for`, `while let` and `match` names borrow: a local that had the name
/// before must not make the function release them.
#[test]
fn a_pattern_name_that_was_a_local_releases_nothing() {
    prints(
        r#"fn make(k: float) -> (Tensor, Tensor):
    return (ones([2]) * k, ones([2]) * (k + 1.0))
fn loops(xs: List<Tensor>, pairs: List<(Tensor, Tensor)>) -> float:
    let x = ones([2]) * 100.0
    let y = ones([2]) * 100.0
    let s = x.sum().item() + y.sum().item()
    for x in xs:
        let k = x.sum().item()
    for (y, z) in pairs:
        let k = y.sum().item()
    return s
fn arm(xs: List<Tensor>) -> float:
    let t = ones([2]) * 100.0
    match xs[0]:
        case t:
            print(t.sum().item())
    return t.sum().item()
let xs = [ones([2]) * 2.0, ones([2]) * 3.0]
let pairs = [make(4.0)]
print(loops(xs, pairs))
print(arm(xs))
let junk = ones([2]) * 7.0
print(xs[0].sum().item() + xs[1].sum().item())
let (p, q) = pairs[0]
print(p.sum().item() + q.sum().item())
"#,
        "400\n4\n200\n10\n18",
    );
}

/// A struct built in the destructured value, or around a destructured name or
/// a `grad` output, keeps its tensor after the name moves on.
#[test]
fn a_struct_keeps_a_destructured_tensor() {
    prints(
        r#"struct Box:
    t: Tensor
let w = ones([2])
let xs = []
for i in 0..3:
    let (a, b) = (ones([2]) * float(i), ones([2]))
    let (s, n) = (Box(t = a), 1)
    xs.append(s)
    let t = Box(t = b * float(i + 1))
    xs.append(t)
    let (loss, g) = grad(w):
        sum(w * w * float(i + 1))
    let u = Box(t = g)
    xs.append(u)
let junk = ones([2]) * 99.0
for s in xs:
    print(s.t.sum().item())
"#,
        "0\n2\n4\n2\n4\n8\n4\n6\n12",
    );
}

/// A training step runs once a batch, so it takes references of its own to
/// what it takes apart out of a tuple made before it.
#[test]
fn a_training_step_takes_apart_a_tuple_made_before_it() {
    prints(
        r#"model M:
    w: Tensor = ones([4, 4]) * 0.5
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w
fn pair(x: Tensor) -> (Tensor, Tensor):
    return (x * 2.0, x * 3.0)
let m = M()
let t = pair(ones([4, 4]))
let y = zeros([4, 4])
train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.001)
    step(batch):
        let (a, b) = t
        let out = m.forward(a)
        let loss = mean((out - y) * (out - y))
let junk = ones([4, 4]) * 99.0
print(y.sum().item())
print("done")
"#,
        "0\ndone",
    );
}

/// An imported module takes apart what it imports from another one, so what a
/// function there binds is released like anywhere else.
#[test]
#[cfg(target_os = "linux")]
fn an_imported_module_releases_what_it_takes_apart() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("pairs.nsl"),
        "fn pair(w: Tensor) -> (Tensor, Tensor):\n    return (w * 2.0, w * 3.0)\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("sums.nsl"),
        "from pairs import pair\n\nfn run(w: Tensor) -> float:\n    let (a, b) = pair(w)\n    return a.sum().item() + b.sum().item()\n",
    )
    .unwrap();
    runs_in_150_mb_in(
        dir.path(),
        &[],
        r#"from sums import run
let w = ones([1000, 100])
let total = 0.0
for i in 0..200:
    total = total + run(w)
if total == 100000000.0:
    print("done")
"#,
    );
}

/// The first statement of an arm used to free the tensor made for the `match`.
#[test]
fn a_match_subject_lives_through_its_arm() {
    prints(
        r#"let w = ones([4])
fn early(w: Tensor) -> Tensor:
    match w * 3.0:
        case t:
            let junk = w * 7.0
            return t
for i in 0..3:
    match w * 2.0:
        case t:
            let junk = w * 7.0
            print(t.sum().item())
            let more = w * 9.0
            print(t.sum().item())
    let e = early(w)
    let junk = w * 5.0
    print(e.sum().item())
"#,
        "8\n8\n12\n8\n8\n12\n8\n8\n12",
    );
}

/// A list written before a name is declared again keeps what the name held.
#[test]
fn a_list_keeps_a_value_whose_name_is_declared_again() {
    prints(
        r#"let t = ones([4]) * 2.0
let hist = [t]
let t = ones([4]) * 3.0
let (u, v) = (ones([4]) * 4.0, ones([4]))
let more = [u, v]
let (u, v) = (ones([4]) * 5.0, ones([4]))
for i in 0..3:
    let a = ones([4]) * float(i)
    let (b, c) = (a, a * 2.0)
    hist.append(a)
    more.append(c)
let junk = ones([4]) * 99.0
for h in hist:
    print(h.sum().item())
for m in more:
    print(m.sum().item())
"#,
        "8\n0\n4\n8\n16\n4\n0\n8\n16",
    );
}

/// The outputs of `grad` are copied, stored and returned like other tensors,
/// and a loss that is just a name is not the name's own reference.
#[test]
fn grad_outputs_that_are_kept_survive_the_next_step() {
    for flags in BOTH_AD {
        prints_with(
            flags,
            r#"fn slope(w: Tensor) -> (Tensor, Tensor):
    let (loss, g) = grad(w):
        sum(w * w)
    return (loss, g)
let w = ones([2])
let losses = []
let grads = []
let first = ones([1])
for i in 0..3:
    let (loss, g) = grad(w):
        sum(w * w)
    losses.append(loss)
    grads.append(g)
    if i == 0:
        first = g
    let copy = g
    w = w - g * 0.25
    print(copy.sum().item())
let (l, g) = slope(w)
let junk = ones([2]) * 99.0
for x in losses:
    print(x.item())
for x in grads:
    print(x.sum().item())
print(first.sum().item())
print(l.item())
print(g.sum().item())
"#,
            "4\n2\n1\n2\n0.5\n0.125\n4\n2\n1\n4\n0.03125\n0.5",
        );
    }
}

// A name bound by destructuring may hold a borrow in one place and a tensor of
// its own in another. Each program below read or released freed memory when
// the two were confused.

/// A name that a `for` or `match` pattern borrows is destructured into on a
/// path that may not run; the sweep at the return must still leave it alone.
#[test]
fn a_borrowed_name_rebound_on_some_paths_stays_borrowed() {
    prints(
        r#"fn from_for(xs: List<Tensor>):
    for a in xs:
        print(a)
    if len(xs) > 100:
        let (a, b) = (ones([2]) * 5.0, 1.0)
        print(a)

fn from_match(xs: List<Tensor>, w: Tensor):
    match xs[0]:
        case a:
            print(a)
    if len(xs) > 100:
        let (loss, a) = grad(w):
            (w * 2.0).sum()
        print(a)

let one: Tensor = ones([2]) * 3.0
let w: Tensor = ones([2])
let keep: List<Tensor> = []
keep.append(one)
for i in range(3):
    from_for(keep)
    from_match(keep, w)
    print(keep[0])
"#,
        &["tensor([3.0, 3.0])"; 9].join("\n"),
    );
}

/// The returned name is also a `for`, `match` or destructured name, so what
/// is returned may be a tuple that somebody holds.
#[test]
fn a_returned_name_bound_twice_is_not_a_fresh_tuple() {
    prints(
        r#"fn by_for(xs: List<(Tensor, Tensor)>, p: Tensor) -> (Tensor, Tensor):
    let t = (p * 7.0, p * 8.0)
    for t in xs:
        return t
    return t

fn by_match(xs: List<(Tensor, Tensor)>, p: Tensor) -> (Tensor, Tensor):
    let t = (p * 7.0, p * 8.0)
    match xs[0]:
        case t:
            return t

fn by_destructure(xs: List<(Tensor, Tensor)>, p: Tensor) -> (Tensor, Tensor):
    if len(xs) > 100:
        let t = (p * 7.0, p * 8.0)
        print(t)
    let (t, u) = (xs[0], 1)
    return t

let one: Tensor = ones([2]) * 1.0
let two: Tensor = ones([2]) * 2.0
let keep: List<(Tensor, Tensor)> = []
keep.append((one, two))
for i in range(3):
    let (a, b) = by_for(keep, one)
    print(a)
    print(b)
    let (c, d) = by_match(keep, one)
    print(c)
    print(d)
    let (e, f) = by_destructure(keep, one)
    print(e)
    print(f)
"#,
        &["tensor([1.0, 1.0])\ntensor([2.0, 2.0])"; 9].join("\n"),
    );
}

/// `case t` binds another `t`, so the one read of `t` is not of the tuple the
/// `let` made.
#[test]
fn a_shadowed_tuple_name_is_not_taken_apart_in_place() {
    prints(
        r#"let one: Tensor = ones([2]) * 3.0
let two: Tensor = ones([2]) * 4.0
let keep: List<(Tensor, Tensor)> = []
keep.append((one, two))
for i in range(4):
    let t = (ones([2]), ones([2]))
    match keep[0]:
        case t:
            let (a, b) = t
            print(a)
            print(b)
"#,
        &["tensor([3.0, 3.0])\ntensor([4.0, 4.0])"; 4].join("\n"),
    );
}

/// Lists and dicts built where no rule gives them a reference: the names
/// taken apart that they hold are not released when bound again.
#[test]
fn a_list_built_from_a_destructured_name_keeps_it() {
    prints(
        r#"fn chosen(c: bool):
    let a = ones([2]) * 2.0
    let (xs, n) = ([a] if c else [a], 1)
    let (a, b) = (ones([2]) * 100.0, 2)
    print(xs[0])

fn through_a_name():
    let a = ones([2]) * 2.0
    let xs = [a]
    let (p, n) = (xs, 1)
    let (a, b) = (ones([2]) * 100.0, 2)
    print(p[0])

fn iterated():
    let a = ones([2]) * 2.0
    for v in [a, a]:
        let (a, c) = (ones([2]) * 100.0, 1)
        print(v)

fn element():
    let a = ones([2]) * 2.0
    let xs = [a]
    let v = xs[0]
    let (a, c) = (ones([2]) * 100.0, 1)
    print(v)

let (a0, n0) = (ones([2]) * 2.0, 0)
chosen(true)
through_a_name()
iterated()
element()
"#,
        &["tensor([2.0, 2.0])"; 5].join("\n"),
    );
}

/// What a tuple of unknown origin holds is borrowed. Once the name is assigned
/// a tensor of its own, those are released as it moves on: 360 KB a step.
#[test]
#[cfg(target_os = "linux")]
fn a_borrowed_name_releases_what_is_assigned_to_it() {
    runs_in_150_mb(
        r#"fn same(t: (Tensor, Tensor)) -> (Tensor, Tensor):
    return t

fn train(steps: int, decay: bool) -> Tensor:
    let held: (Tensor, Tensor) = (ones([300, 300]), ones([300, 300]))
    let (w, v) = same(held)
    v = v * 1.0
    for i in range(steps):
        w = w * 0.999
        if decay:
            v = v * 0.999
    let (p, q) = held
    print(p.sum())
    print(q.sum())
    return w

let (w, v) = same((ones([300, 300]), ones([300, 300])))
for i in range(400):
    w = w * 0.999
let a = train(400, true)
let b = train(0, false)
print("done")
"#,
    );
}

/// A borrowed name takes its own reference only in code every path runs once:
/// inside a branch or a loop body, a later release would not have a match.
#[test]
fn a_borrowed_name_assigned_in_a_nested_branch_keeps_the_tuple_whole() {
    prints(
        r#"fn same(t: (Tensor, Tensor)) -> (Tensor, Tensor):
    return t

fn nested(c: bool, d: bool):
    let held: (Tensor, Tensor) = (ones([2]) * 3.0, ones([2]))
    let (w, v) = same(held)
    let (a, b) = same(held)
    if c:
        if d:
            w = w * 2.0
            a = a * 2.0
    for i in range(3):
        if d:
            for j in range(2):
                a = a * 2.0
    let (p, q) = held
    print(p)

for c in [true, false]:
    for d in [true, false]:
        nested(c, d)
"#,
        &["tensor([3.0, 3.0])"; 4].join("\n"),
    );
}

/// Every holder of a tuple has a reference to it, so a tuple with more than one
/// reader is still released when the last of them is done with it.
#[test]
#[cfg(target_os = "linux")]
fn a_shared_tuple_is_released_with_its_last_holder() {
    runs_in_150_mb(
        r#"fn two(w: Tensor) -> (Tensor, Tensor):
    return (w * 2.0, w * 3.0)

fn same(t: (Tensor, Tensor)) -> (Tensor, Tensor):
    return t

fn aliased(w: Tensor) -> (Tensor, Tensor):
    let t = two(w)
    let u = t
    return u

fn passed_through(w: Tensor):
    let (a, b) = same(two(w))
    let t = two(w)
    let (c, d) = same(t)
    let (e, f) = aliased(w)

fn read_again(w: Tensor):
    let t = two(w)
    let x = t[0]
    let y = t[1]
    let u = t
    let (a, b) = t
    let (c, d) = u
    let n = len(t)
    let equal = t == u
    t
    two(w)

fn through_closures(w: Tensor):
    let held = two(w)
    let get = |i: int| held
    let (a, b) = get(0)
    let make = |x: Tensor| (x * 2.0, x * 3.0)
    let (c, d) = make(w)

fn either(w: Tensor, k: int):
    let t = two(w)
    let (a, b) = t if k % 2 == 0 else two(w)

model Twice:
    k: float = 2.0

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.k

    fn split(self, t: (Tensor, Tensor)):
        let n = len(t)

fn through_models(m: Twice, w: Tensor):
    m.split(two(w))
    let t = (m(w), m.forward(w))
    let (a, b) = t
    m.split(t)

let m = Twice()
let w = ones([300, 300])
for i in 0..400:
    through_models(m, w)
    passed_through(w)
    read_again(w)
    through_closures(w)
    either(w, i)
    let t = two(w)
    let u = t
    let (a, b) = u
    let (c, d) = t
print("done")
"#,
    );
}

/// The names and tuples that share a tensor each keep it: nothing here may
/// read freed memory when the others are bound again.
#[test]
fn a_shared_tuple_outlives_its_other_holders() {
    prints(
        r#"fn two(w: Tensor, k: float) -> (Tensor, Tensor):
    return (w * k, w * (k + 1.0))

fn same(t: (Tensor, Tensor)) -> (Tensor, Tensor):
    return t

fn keep(x: Tensor) -> Tensor:
    return x

fn total(t: (Tensor, Tensor)) -> float:
    let (a, b) = t
    return a.sum().item() + b.sum().item()

fn read_again(w: Tensor) -> float:
    let t = two(w, 2.0)
    let u = same(t)
    let x = t[1]
    let (a, b) = t
    let (a, b) = two(w, 10.0)
    let (c, d) = t
    t = two(w, 20.0)
    let junk = w * 99.0
    return total(u) + c.sum().item() + d.sum().item() + x.sum().item()

fn captured(w: Tensor) -> float:
    let s = 0.0
    let last = |i: int| two(w, 100.0)
    for i in 0..3:
        let held = two(w, 1.0)
        let get = |j: int| held
        if i == 2:
            last = get
        held = two(w, 50.0)
        let (a, b) = get(0)
        s = s + a.sum().item() + b.sum().item()
    let junk = w * 99.0
    let (c, d) = last(0)
    return s + c.sum().item() + d.sum().item()

fn contained(w: Tensor) -> float:
    let t = two(w, 2.0)
    let xs = [two(w, 1.0)]
    xs.append(t)
    let by_name = {"a": t}
    t = two(w, 90.0)
    let s = 0.0
    for i in 0..3:
        for (a, b) in xs:
            s = s + a.sum().item() + b.sum().item()
        let (c, d) = xs[1]
        let (e, f) = by_name["a"]
        s = s + c.sum().item() + d.sum().item() + e.sum().item() + f.sum().item()
    return s

fn dropped(w: Tensor) -> float:
    let t = (keep(w), w)
    t = (w, keep(keep(w)))
    let junk = w * 99.0
    return w.sum().item()

let w = ones([2])
for i in 0..3:
    print(read_again(w))
    print(captured(w))
    print(contained(w))
    print(dropped(w))
"#,
        &["26\n24\n108\n2"; 3].join("\n"),
    );
}

/// A reference is given up only where whoever takes the tuple apart knows what
/// is in it. A parameter or a place with no type may keep what it is given with
/// no reference of its own, so nothing here may be released.
#[test]
fn a_tuple_read_without_its_type_keeps_its_tensors() {
    prints(
        r#"fn two(w: Tensor) -> (Tensor, Tensor):
    return (w * 2.0, w * 3.0)

fn loose(w: Tensor) -> (Tensor, _):
    return (w * 4.0, w * 5.0)

fn lent(x) -> Tensor:
    let y = x
    return y

fn itself(x) -> Tensor:
    return x

fn named_then_paired(v: Tensor) -> (Tensor, Tensor):
    let y = itself(v)
    return (y, v)

model Keeper:
    k: int = 0

    fn keep(self, t, pairs: List<(Tensor, Tensor)>):
        pairs.append(t)

    fn parts(self, t, items: List<Tensor>):
        let (a, b) = t
        items.append(a)
        items.append(b)

    fn same(self, x) -> Tensor:
        return x

    fn forward(self, x) -> Tensor:
        return x

fn kept_by_a_method(w: Tensor, k: Keeper):
    let pairs: List<(Tensor, Tensor)> = []
    let items: List<Tensor> = []
    k.keep(two(w), pairs)
    for i in 0..2:
        let t = two(w * 2.0)
        k.keep(t, pairs)
    k.parts((w * 6.0, w * 7.0), items)
    let junk = (w * 99.0, w * 98.0)
    for (a, b) in pairs:
        print(a.sum().item() + b.sum().item())
    let y: Tensor = items[0]
    let z: Tensor = items[1]
    print(y.sum().item() + z.sum().item())

fn handed_back(w: Tensor, k: Keeper):
    let v = w * 2.0
    for i in 0..3:
        let t = (k.same(v), k(v))
        let u = (lent(v), w)
        let (a, b) = (lent(v), v if i > 0 else lent(v))
    let junk = (w * 99.0, w * 98.0)
    print(v.sum().item())
    for i in 0..3:
        let (c, d) = named_then_paired(v)
        let y = itself(v)
    let other = (w * 99.0, w * 98.0)
    print(v.sum().item())

fn unknown_places(w: Tensor):
    let items: List<Tensor> = []
    for i in 0..2:
        let (a, b) = loose(w)
        items.append(b)
        let [c, d] = [w * 8.0, 1]
        items.append(c)
    let junk = (w * 99.0, w * 98.0)
    for x in items:
        print(x.sum().item())

let k = Keeper()
let w = ones([2])
kept_by_a_method(w, k)
handed_back(w, k)
unknown_places(w)
"#,
        "10\n20\n20\n26\n4\n4\n10\n16\n10\n16",
    );
}

/// A parameter with no type, returned under `-> Tensor`, gets a reference for
/// the caller, unless the body has bound the name to something of its own.
#[cfg(target_os = "linux")]
#[test]
fn an_untyped_parameter_is_returned_with_a_reference() {
    runs_in_150_mb(
        r#"fn itself(x) -> Tensor:
    return x

fn doubled(x) -> Tensor:
    x = x * 2.0
    return x

fn shadowed(x) -> Tensor:
    let x = x * 2.0
    return x

fn renamed(x) -> Tensor:
    let y = x
    let z = y
    return z

fn step(w: Tensor):
    let e = renamed(w * 2.0)
    let a = itself(w * 2.0)
    let b = itself(w)
    let c = doubled(w)
    let d = shadowed(w)
    let total = a.sum().item() + b.sum().item() + c.sum().item() + d.sum().item() + e.sum().item()

let w = ones([300, 300])
for i in 0..400:
    step(w)
print("done")
"#,
    );
}

/// A closure holds the tuple it captured, however far it gets from the names
/// that held the tuple and the closure: returned, captured by another closure
/// (under another name or not), or stored.
#[test]
fn a_closure_keeps_the_tuple_it_captured() {
    prints(
        r#"fn two(w: Tensor) -> (Tensor, Tensor):
    return (w * 2.0, w * 3.0)

fn returned(w: Tensor) -> (int) -> float:
    let t = two(w)
    let f = |i: int| sum(t[i]).item()
    let g = |i: int| f(i)
    return g

fn wrap(g: (int) -> float) -> (int) -> float:
    let g2 = g
    return |i: int| g2(i)

fn renamed(w: Tensor) -> (int) -> float:
    let t = two(w)
    let f = |i: int| sum(t[i]).item()
    return wrap(f)

fn handed_back(w: Tensor) -> (int) -> (Tensor, Tensor):
    let t = two(w)
    return |i: int| t

let a = returned(ones([4]))
let b = renamed(ones([4]))
let c = handed_back(ones([4]))
let fs = [|i: int| 0.0]
for k in range(3):
    let t = two(ones([4]) * float(k + 1))
    let f = |i: int| sum(t[i]).item()
    let g = |i: int| f(i)
    fs.append(g)
let junk = ones([4]) * 100.0
let junk2 = ones([4]) * 200.0
print(a(0) + a(1))
print(b(0) + b(1))
let (x, y) = c(0)
let (u, v) = c(0)
print(x + y + u + v)
for each in fs:
    print(each(0) + each(1))
"#,
        "20\n20\ntensor([10.0, 10.0, 10.0, 10.0])\n0\n20\n40\n60",
    );
}

/// The closure's reference goes when the closure does, and what a function
/// value returns is destructured like any call's result.
#[test]
#[cfg(target_os = "linux")]
fn a_freed_closure_releases_the_tuples_it_captured() {
    runs_in_150_mb(
        r#"struct Box:
    f: (Tensor) -> (Tensor, Tensor)

fn two(w: Tensor) -> (Tensor, Tensor):
    return (w * 2.0, w * 3.0)

fn over(w: Tensor) -> (int) -> float:
    let t = two(w)
    return |i: int| sum(t[i]).item()

fn nested(w: Tensor) -> float:
    let t = two(w)
    let f = |i: int| sum(t[i]).item()
    let g = |i: int| f(i)
    return g(0)

fn step(w: Tensor, box: Box):
    let kept = over(w)
    let x = kept(0)
    let y = over(w)(1)
    let z = nested(w)
    let t = two(w)
    let sums = map(|i: int| sum(t[i]).item(), range(2))
    let (a, b) = box.f(w)
    let made = |i: int| two(w)
    let (c, d) = made(0)
    let held = two(w)
    let get = |i: int| held
    let (e, g) = get(0)

let w = ones([300, 300])
let box = Box(f=|x: Tensor| (x * 2.0, x * 3.0))
for i in 0..400:
    step(w, box)
    let t = two(w)
    let f = |j: int| sum(t[j]).item()
    let g = |j: int| f(j)
    let n = g(0)
print("done")
"#,
    );
}

/// Assigning a name the value it already holds releases nothing.
#[test]
fn a_name_assigned_its_own_value_keeps_it() {
    prints(
        r#"fn assigned() -> float:
    let x = ones([4]) * 2.0
    x = x
    x = (x)
    match x:
        case v:
            x = v
    let x = x
    let junk = ones([4]) * 100.0
    return x.sum().item()

fn untyped(y) -> Tensor:
    let x = y * 3.0
    x = x
    let x = x
    let junk = y * 100.0
    return x

print(assigned())
let z = ones([4]) * 2.0
for i in 0..3:
    z = z
    let junk = ones([4]) * 100.0
print(z)
print(untyped(ones([4])))
"#,
        "8\ntensor([2.0, 2.0, 2.0, 2.0])\ntensor([3.0, 3.0, 3.0, 3.0])",
    );
}

/// A name bound again in a branch that is not taken keeps what it held. A
/// destructuring `let` and `grad` used to leave it unset there.
#[test]
fn a_name_bound_again_in_a_branch_not_taken_keeps_its_value() {
    let source = r#"fn two(x: Tensor) -> (Tensor, Tensor):
    return (x * 0.5, x + 1.0)

fn param(c: bool, p: Tensor) -> float:
    if c:
        let (p, y) = two(p)
    return p.sum().item()

fn local(c: bool, p: Tensor) -> float:
    let x = p * 3.0
    let t = two(p)
    let held = [p * 2.0]
    let z = held[0]
    let n = 7.0
    if c:
        let (x, z) = two(p)
        let (n, m) = (9.0, 1.0)
        let (a, t) = (p, two(p * 4.0))
    let junk = ones([4]) * 100.0
    let (u, v) = t
    return x.sum().item() + z.sum().item() + held[0].sum().item() + u.sum().item() + n

fn graded(c: bool) -> float:
    let base = ones([4])
    let g = base * 5.0
    if c:
        let (l, g) = grad(base):
            sum(base * base)
    return g.sum().item()

let w = ones([4])
for c in [false, true, false]:
    print(param(c, w))
    print(local(c, w))
    print(graded(c))
print(w)
"#;
    for flags in BOTH_AD {
        prints_with(
            flags,
            source,
            "4\n37\n20\n2\n35\n8\n4\n37\n20\ntensor([1.0, 1.0, 1.0, 1.0])",
        );
    }
}

//! Values made for one use and dropped: tensors passed to a function, shapes
//! written in place and strings built on the way to another string. Each used
//! to stay allocated until the program exited.
//!
//! The memory tests run a built program under an address-space limit that it
//! can only meet when the values are freed; every single leaked path alone
//! needs more than the limit.

use std::path::Path;
use std::process::{Command, Output};

fn stdlib() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib")
}

fn nsl(dir: &Path, source: &str, args: &[&str], env: &[(&str, &str)]) -> Output {
    let program = dir.join("program.nsl");
    std::fs::write(&program, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&program)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", stdlib())
        .envs(env.iter().copied())
        .output()
        .unwrap()
}

fn stdout_of(source: &str, args: &[&str], env: &[(&str, &str)]) -> String {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, args, env);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

/// Build `source` and run it with 150 MB of address space. One thread and one
/// allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
fn runs_in_150_mb(source: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()], &[]);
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

/// 1 MB forward outputs handed to an imported loss and to a local function,
/// 200 training steps: 200 MB for each that is not freed.
#[test]
#[cfg(target_os = "linux")]
fn tensors_passed_to_a_loss_are_freed() {
    runs_in_150_mb(
        r#"from nsl.nn.losses import mse_loss
fn through(p: Tensor) -> Tensor:
    return mean(p)
model M:
    w: Tensor = randn([1, 256])
    fn forward(self, x: Tensor) -> Tensor:
        return x + self.w
let m = M()
let x = randn([1024, 256])
let y = zeros([1024, 256])
train(model = m, epochs = 200):
    optimizer: SGD(lr = 0.0000001)
    step(batch):
        let loss = mse_loss(m.forward(x), y) + through(m.forward(x))
print("done")
"#,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn tensors_a_function_only_prints_are_freed() {
    runs_in_150_mb(
        r#"fn show(t: Tensor):
    print(f"{t.sum()}")
let x = ones([262144])
for i in range(300):
    show(x * 2.0)
print("done")
"#,
    );
}

/// A 1000-dimensional shape is an 8 KB list; 30000 rounds is 240 MB for each
/// of the four calls that does not free its own.
/// 1 MB values: `.T` bound to a name in a loop, and a call or `.T` written in
/// parentheses and used once. 300 MB for each that is not freed.
#[test]
#[cfg(target_os = "linux")]
fn transposes_and_parenthesized_values_are_freed() {
    runs_in_150_mb(
        r#"let m = ones([2, 131072])
for i in range(300):
    let a = (m * 2.0).T
    let b = (m.floor()) + 1.0
    let c = ((m * 2.0).T) + 1.0
print("done")
"#,
    );
}

#[test]
#[cfg(target_os = "linux")]
fn shapes_written_in_place_are_freed() {
    let ones = vec!["1"; 1000].join(", ");
    runs_in_150_mb(&format!(
        r#"let x = ones([256])
for i in range(30000):
    let a = zeros([{ones}, 256])
    let b = x.reshape([{ones}, 256])
    let c = full([{ones}, 256], 2.0)
    let d = x.reshape([{ones}, 256]).expand([{ones}, 256])
print("done")
"#
    ));
}

/// 100 KB strings, 3000 rounds: 300 MB for each intermediate not freed.
#[test]
#[cfg(target_os = "linux")]
fn strings_built_on_the_way_are_freed() {
    runs_in_150_mb(
        r#"let big = "x" * 100000
for i in range(3000):
    print(f"{big} {i}")
    print(big + str(i) + "!")
    print("a", big, i, 2.5)
    print(f"{big + str(i)} {f"{big} {i}"}")
    print(str(f"{i}{big}"))
print("done")
"#,
    );
}

/// Only values nothing else holds are freed: a variable, a literal and a
/// string handed back by `str()` are still there afterwards.
#[test]
fn strings_the_program_still_holds_survive() {
    let source = r#"fn same(s: str) -> str:
    return str(s)
let name = "bob"
for i in 0..3:
    let s = "abc" + str(i) + "def"
    let t = f"a {i} b {name} {f"in {name}"}"
    let w = f"{name}"
    print(s, t)
    print(str(name) + "!" + w + same(name) + same(s))
    print(f"{s}{name}", name, [i, 2])
    print(str(name))
    print(f"{name}")
    print(s)
    let parts = ["<", ">"]
    parts[0] += s
    parts[0] += str(i)
    parts[1] += name
    let grown = name
    grown += str(i)
    print(parts, grown, name, s)
print(name)
"#;
    let mut expected = String::new();
    for i in 0..3 {
        expected += &format!(
            "abc{i}def a {i} b bob in bob\nbob!bobbobabc{i}def\nabc{i}defbob bob [{i}, 2]\nbob\nbob\nabc{i}def\n"
        );
        expected += &format!("[\"<abc{i}def{i}\", \">bob\"] bob{i} bob abc{i}def\n");
    }
    expected += "bob\n";
    assert_eq!(stdout_of(source, &["run"], &[]), expected);
}

/// The same losses and weights as when every argument is kept: freeing the
/// temporaries takes nothing the backward pass still reads.
#[test]
fn training_is_unchanged_by_freeing_the_arguments() {
    let source = r#"from nsl.nn.losses import mse_loss, l1_loss
fn through(p: Tensor) -> Tensor:
    return mean(p * p)
fn twice(p: Tensor, y: Tensor) -> Tensor:
    return through(p - y) + l1_loss(p, y)
model M:
    w: Tensor = ones([8, 8]) * 0.1
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w
let m = M()
let x = ones([4, 8])
let y = zeros([4, 8])
train(model = m, epochs = 6):
    optimizer: SGD(lr = 0.05)
    step(batch):
        let loss = mse_loss(m.forward(x), y) + twice(m.forward(x), y) + through(m.forward(x))
    callbacks:
        on_epoch(epoch, loss):
            print(loss)
print(m.w.sum().item())
"#;
    for flags in [&["run"][..], &["run", "--source-ad"][..]] {
        let freed = stdout_of(source, flags, &[]);
        let kept = stdout_of(source, flags, &[("NSL_NO_ESCAPE_ANALYSIS", "1")]);
        assert_eq!(freed, kept, "{flags:?}");
        let losses: Vec<f64> = freed.lines().take(6).map(|l| l.parse().unwrap()).collect();
        assert!(losses[5] < losses[0], "{flags:?}: {losses:?}");
    }
}

/// A struct, or a function reached through `import *`, can have a builtin's
/// name. It may keep its argument, so the caller must not free the tensor.
#[test]
fn a_declared_name_is_not_taken_for_the_builtin() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str, source: &str| std::fs::write(dir.path().join(name), source).unwrap();
    file("lib.nsl", "fn mean(p: Tensor) -> List<Tensor>:\n    return [p]\n");
    file(
        "mid.nsl",
        r#"from lib import *
fn through(p: Tensor) -> List<Tensor>:
    return mean(p)
fn globbed() -> int:
    let kept = through(full([4], 2.0))
    let other = full([4], 7.0)
    print(kept[0])
    return 0
"#,
    );
    let source = r#"from mid import globbed
struct exp:
    t: Tensor
fn wrap(p: Tensor) -> exp:
    return exp(t=p)
let r = globbed()
let kept = wrap(full([4], 3.0))
let other = full([4], 7.0)
print(kept.t)
"#;
    let out = nsl(dir.path(), source, &["run"], &[]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "tensor([2.0, 2.0, 2.0, 2.0])\ntensor([3.0, 3.0, 3.0, 3.0])\n"
    );
}

/// A comprehension over `range(x.shape[0])` only reads `x`: the 512 KB slices
/// given to it are freed. 60 MB a pass over the 4 MB tensor, 480 MB in all.
#[test]
#[cfg(target_os = "linux")]
fn tensors_a_comprehension_only_ranges_over_are_freed() {
    runs_in_150_mb(
        r#"fn picks(x: Tensor) -> list<int>:
    return [i for i in range(x.shape[0])]

fn spans(x: Tensor) -> list<int>:
    return [i for i in 0..x.shape[0]]

fn main():
    let x = ones([4096, 256])
    let n = 0
    for p in range(60):
        let start = 0
        while start < 4096:
            n += len(picks(x[start:start + 512]))
            n += len(spans(x[start:start + 512]))
            start += 512
    print(n)
    print("done")

main()
"#,
    );
}

/// What such a function also stores, hands back, lists or captures stays.
#[test]
fn what_a_function_with_a_range_comprehension_keeps_survives() {
    let out = stdout_of(
        r#"fn churn() -> int:
    let n = 0
    for i in range(30):
        let c = ones([2, 2]) * float(i + 100)
        let l = [i, i + 1, i + 2]
        n += int(c.sum().item()) + l[2]
    return n

fn store(out: list<Tensor>, t: Tensor) -> bool:
    out.append(t)
    return true

fn stored(t: Tensor, out: list<Tensor>) -> int:
    return len([i for i in range(t.shape[0]) if i > 0 or store(out, t)])

fn handed_back(t: Tensor) -> Tensor:
    print(len([i for i in range(t.shape[0])]))
    return t

fn listed(t: Tensor) -> list<Tensor>:
    return [t for i in range(t.shape[0])]

fn captured(t: Tensor) -> list<() -> Tensor>:
    return [|| t for i in range(t.shape[0])]

fn main():
    let data = ones([2, 2])
    let kept: list<Tensor> = []
    for k in range(3):
        let f = float(k + 1)
        let n = stored(data * f, kept)
        let back = handed_back(data * (f + 0.5))
        let ts = listed(data * (f + 0.25))
        let fs = captured(data * (f + 0.75))
        print(n, churn())
        print(back.sum().item(), ts[1].sum().item(), fs[0]().sum().item())
    for t in kept:
        print(t.sum().item())

main()
"#,
        &["run"],
        &[("MALLOC_PERTURB_", "165")],
    );
    let passes = "2\n2 14235\n6 5 7\n2\n2 14235\n10 9 11\n2\n2 14235\n14 13 15\n";
    assert_eq!(out, format!("{passes}4\n8\n12\n"));
}

/// A name in a range bound was all that kept `x` where another statement stores
/// it in a part of the body the analysis for temporaries does not walk: a
/// condition, an index, a callee, or the same in a caller. The tensors stay.
/// `keep`'s `t` is untyped: such a store takes no reference of its own, so a
/// caller that frees the argument leaves the list with a dead tensor.
#[test]
fn a_tensor_kept_by_a_part_the_analysis_skips_is_not_freed() {
    let out = stdout_of(
        r#"fn keep(fs: list<Tensor>, t) -> int:
    let y = [t]
    fs.append(y[0])
    return 0

fn make(fs: list<Tensor>, t) -> () -> int:
    let n = keep(fs, t)
    return || n

fn ranged(x: Tensor) -> int:
    return len([i for i in range(x.shape[0])])

fn condition(fs: list<Tensor>, x: Tensor) -> int:
    let q = [1 for j in [1] if keep(fs, x) == 0]
    return len(q) + ranged(x)

fn caller(fs: list<Tensor>, x: Tensor) -> int:
    return condition(fs, x)

fn target(fs: list<Tensor>, x: Tensor) -> int:
    let q = [7]
    q[keep(fs, x)] += 1
    return len([i for i in range(x.shape[0])])

fn index(fs: list<Tensor>, x: Tensor) -> int:
    let ys = [7]
    let q = [ys[keep(fs, x)] for j in [1]]
    return len([i for i in range(x.shape[0])])

fn summed(fs: list<Tensor>, x: Tensor) -> int:
    let q = sum([1 for j in [1] if keep(fs, x) == 0])
    return len([i for i in range(x.shape[0])])

fn callee(fs: list<Tensor>, x: Tensor) -> int:
    let q = make(fs, x)()
    return len([i for i in range(x.shape[0])])

fn alias(fs: list<Tensor>, x: Tensor) -> int:
    let y = x
    let q = [keep(fs, y) for j in [1]]
    return len([i for i in range(x.shape[0])])

fn mk(r: int) -> Tensor:
    return ones([4]) * (r + 2.0)

fn churn() -> int:
    let n = 0
    for k in range(30):
        let c = ones([4]) * float(k + 100)
        n += int(c.sum().item())
    return n

fn main():
    let kept: list<Tensor> = []
    print(condition(kept, mk(0)), caller(kept, mk(1)), target(kept, mk(2)))
    print(index(kept, mk(3)), summed(kept, mk(4)), callee(kept, mk(5)))
    print(alias(kept, mk(6)), churn())
    for t in kept:
        print(t.sum().item())

main()
"#,
        &["run"],
        &[("MALLOC_PERTURB_", "165")],
    );
    assert_eq!(out, "5 5 4\n4 4 4\n4 13740\n8\n12\n16\n20\n24\n28\n32\n");
}

/// With a nested function named like a builtin, a name in a range bound could
/// be all that kept a tensor a list had lent to the call. `max(x, x)` calls the
/// builtin here, which can be `x` itself, and the analysis judges it by the
/// nested function: the list released the slot under `out`.
#[test]
fn a_lent_tensor_is_kept_where_a_nested_function_is_named_like_a_builtin() {
    let out = stdout_of(
        r#"fn keep(x, out: list<Tensor>) -> int:
    if len(out) > 100:
        fn max(a: int, b: int) -> int:
            return 1
        print(max(1, 2))
    out.append(max(x, x))
    return len([i for j in range(0) for i in range(len(x))])

fn lend(out: list<Tensor>):
    let xs: list<Tensor> = []
    xs.append(ones([3]))
    print(keep(xs[0], out))
    xs[0] = ones([3]) * 2.0
    let n = ones([3]) * 3.0
    print(out[0])
    print(n)
    print(xs[0])

fn main():
    let out: list<Tensor> = []
    lend(out)

main()
"#,
        &["run"],
        &[("MALLOC_PERTURB_", "165")],
    );
    assert_eq!(
        out,
        "0\ntensor([1.0, 1.0, 1.0])\ntensor([3.0, 3.0, 3.0])\ntensor([2.0, 2.0, 2.0])\n"
    );
}

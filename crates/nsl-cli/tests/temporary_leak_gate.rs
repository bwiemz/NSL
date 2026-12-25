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

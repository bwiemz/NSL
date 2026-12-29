//! The tensors a model field's initializer makes on the way to the field's value
//! are released. They used to stay allocated for the life of the process:
//! `w: Tensor = randn(shape) * 0.02` kept the `randn` as well as the weight.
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
        // Freed blocks are overwritten (glibc).
        .env("MALLOC_PERTURB_", "165")
        .output()
        .unwrap()
}

/// Build `source` and run it with `limit_kb` of address space. One thread and
/// one allocator arena keep the baseline far below that on any machine.
#[cfg(target_os = "linux")]
fn runs_within(limit_kb: u32, source: &str) {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let out = Command::new("sh")
        .arg("-c")
        .arg(format!("ulimit -v {limit_kb}; exec ./prog"))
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

/// Twelve 4 MB fields: 48 MB of weights, twice that with the temporaries.
#[test]
#[cfg(target_os = "linux")]
fn computed_fields_cost_their_own_size() {
    let fields: String = ('a'..='l')
        .map(|name| format!("    {name}: Tensor = full([1048576], 1.0) * 0.5\n"))
        .collect();
    runs_within(
        80_000,
        &format!(
            "model M:\n{fields}
let m = M()
print(m.a.sum() + m.l.sum())
print(\"done\")
"
        ),
    );
}

/// An array field's initializer runs once for each element, in a loop or item
/// by item, and each run releases its own: 8 MB a run, 27 runs.
#[test]
#[cfg(target_os = "linux")]
fn array_elements_release_their_own_temporaries() {
    let item = |value: u32| format!("Sub((full([1048576], {value}.0) * 0.5).sum().item())");
    let (one, two, three) = (item(1), item(2), item(3));
    runs_within(
        60_000,
        &format!(
            r#"model Sub(total: float):
    w: Tensor = full([2], total)

model Looped:
    subs: [Sub; 12] = {one}

model Listed:
    subs: [Sub; 3] = [{one}, {two}, {three}]

let a = Looped()
let b = Listed()
let c = Listed()
let d = Listed()
let e = Listed()
for s in a.subs:
    print(s.w.sum())
for s in e.subs:
    print(s.w.sum())
print("done")
"#
        ),
    );
}

/// The stdlib's grouped-query attention has four 16 MB weights, each computed;
/// with the temporaries it held 144 MB.
#[test]
#[cfg(target_os = "linux")]
fn stdlib_layer_weights_cost_their_own_size() {
    runs_within(
        130_000,
        r#"from nsl.nn.gqa import GroupedQueryAttention
let m = GroupedQueryAttention(2048, 8, 8, 256, 0.0, 64, 10000.0, 4)
print(m.wq.shape)
print("done")
"#,
    );
}

/// Field values that are a temporary, a view of one, or one handed on with no
/// reference of its own (`fv`), read after the memory freed around them has been
/// used again.
#[test]
fn a_value_that_is_or_came_from_a_temporary_survives() {
    let source = r#"struct Box:
    t: Tensor

fn pass(x: Tensor) -> Tensor:
    return x

fn boxed(x: Tensor) -> Box:
    return Box(x)

fn both(x: Tensor) -> (Tensor, Tensor):
    return (x, x)

fn pick(xs: list<Tensor>) -> Tensor:
    return xs[0]

fn apply(f: (Tensor) -> Tensor, x: Tensor) -> Tensor:
    return f(x)

fn kept(x: Tensor, into: list<Tensor>) -> Tensor:
    into.append(x)
    return x

model Holder(t: Tensor):
    w: Tensor = t
    u: Tensor = t * 2.0

model M(flag: bool):
    fv: Tensor = (|v| v)(ones([2]) * 2.0)
    applied: Tensor = apply(|v| v, ones([2]) * 3.0)
    passed: Tensor = pass(pass(ones([2]) * 4.0))
    piped: Tensor = (ones([2]) * 5.0) |> pass
    picked: Tensor = ones([2]) * 6.0 if flag else zeros([2])
    listed: Tensor = [ones([2]) * 7.0, ones([2])][0]
    listed_call: Tensor = pick([ones([2]) * 8.0])
    in_box: Tensor = boxed(ones([2]) * 9.0).t
    in_struct: Tensor = Box(ones([2]) * 10.0).t
    in_tuple: Tensor = both(ones([2]) * 11.0)[1]
    in_dict: Tensor = {"k": ones([2]) * 12.0}["k"]
    appended: Tensor = kept(ones([2]) * 13.0, [])
    cast: Tensor = (ones([2]) * 14.0).to(f32)
    moved: Tensor = (ones([2]) * 15.0).to(cpu)
    packed: Tensor = (ones([2]) * 16.0).contiguous()
    view: Tensor = (ones([2, 2]) * 17.0).T.reshape([4])
    part: Tensor = (ones([4]) * 18.0)[0:2]
    sum: Tensor = ones([2]) * 19.0 + ones([2])
    held: Holder = Holder(ones([2]) * 21.0)
    items: [Holder; 2] = [Holder(ones([2]) * 22.0), Holder(ones([2]) * 23.0)]
    looped: [Holder; 2] = Holder(ones([2]) * 24.0)
    fn forward(self, x: Tensor) -> Tensor:
        return x

let m = M(true)
let junk = []
for n in range(80):
    junk.append(ones([2]) * 99.0)
    junk.append(ones([4]) * 99.0)
print(m.fv)
print(m.applied)
print(m.passed)
print(m.piped)
print(m.picked)
print(m.listed)
print(m.listed_call)
print(m.in_box)
print(m.in_struct)
print(m.in_tuple)
print(m.in_dict)
print(m.appended)
print(m.cast)
print(m.moved)
print(m.packed)
print(m.view)
print(m.part)
print(m.sum)
print(m.held.w)
print(m.held.u)
for h in m.items:
    print(h.w)
for h in m.looped:
    print(h.u)
"#;
    let twice = |v: u32| format!("tensor([{v}.0, {v}.0])");
    let mut expected: Vec<String> = (2..=16).map(twice).collect();
    expected.push("tensor([17.0, 17.0, 17.0, 17.0])".into());
    expected.extend([18, 20, 21, 42, 22, 23, 48, 48].map(twice));

    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &["run"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_eq!(stdout.lines().collect::<Vec<_>>(), expected);
}

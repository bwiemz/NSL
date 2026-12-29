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

/// Giving a function or a constructor no tensor keeps nothing alive: what it
/// returns is released as any temporary is. Twelve 4 MB fields again.
#[test]
#[cfg(target_os = "linux")]
fn a_call_given_no_tensor_releases_its_result() {
    let fields: String = ('a'..='l')
        .map(|name| format!("    {name}: Tensor = filled(1048576) * 0.5\n"))
        .collect();
    runs_within(
        80_000,
        &format!(
            "fn filled(n: int) -> Tensor:
    return full([n], 1.0)

model M:
{fields}
let m = M()
print(m.a.sum() + m.l.sum())
print(\"done\")
"
        ),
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

/// A callee given a temporary can keep it with no reference of its own, as
/// `w: Tensor = [x][0]` does, also inside the object or list it returns. No
/// temporary of such an initializer is released. The fields after it release
/// their own.
#[test]
fn a_temporary_that_a_callee_keeps_survives() {
    let source = r#"struct Box:
    t: Tensor

fn first(x: Tensor) -> Tensor:
    return x

fn wrapped(x: Tensor) -> list<Tensor>:
    return [x]

fn boxed_part(x: Tensor) -> Box:
    let parts = [x]
    return Box(parts[0])

fn boxed_item(x: Tensor) -> Box:
    return Box([x][0])

fn listed_item(x: Tensor) -> list<Tensor>:
    return [[x][0]]

fn untyped(x) -> Box:
    return Box([x][0])

model Item(x: Tensor):
    w: Tensor = [x][0]

model Second(x: Tensor):
    w: Tensor = [x, x][1]

model Nested(x: Tensor):
    w: Tensor = [[x]][0][0]

model Sliced(x: Tensor):
    w: Tensor = [x][0:1][0]

model Called(x: Tensor):
    w: Tensor = wrapped(x)[0]

model Listed(x: Tensor):
    w: list<Tensor> = [[x][0]]

model Boxed(x: Tensor):
    w: Box = Box([x][0])

model Maker:
    k: int = 1
    fn make(self, x: Tensor) -> Box:
        return Box([x][0])

model Linear(w0: Tensor):
    w: Tensor = [w0][0]
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

model M(maker: Maker):
    item: Item = Item(ones([2]) * 2.0)
    second: Second = Second(ones([2]) * 3.0)
    nested: Nested = Nested(ones([2]) * 4.0)
    sliced: Sliced = Sliced(ones([2]) * 5.0)
    called: Called = Called(ones([2]) * 6.0)
    listed: Listed = Listed(ones([2]) * 7.0)
    boxed: Boxed = Boxed(ones([2]) * 8.0)
    in_list: list<Item> = [Item(ones([2]) * 9.0)]
    looped: [Item; 2] = Item(ones([2]) * 10.0)
    items: [Item; 2] = [Item(ones([2]) * 11.0), Item(ones([2]) * 12.0)]
    part: Box = boxed_part(ones([2]) * 13.0)
    piece: Box = boxed_item(ones([2]) * 14.0)
    pieces: list<Tensor> = listed_item(ones([2]) * 15.0)
    loose: Box = untyped(ones([2]) * 16.0)
    in_lambda: Box = (|v: Tensor| Box([v][0]))(ones([2]) * 17.0)
    piped: Box = (ones([2]) * 18.0) |> boxed_item
    through: Box = boxed_item(first(ones([2]) * 19.0))
    method: Box = maker.make(ones([2]) * 20.0)
    fc1: Linear = Linear(ones([2, 2]) * 2.0)
    fc2: Linear = Linear(ones([2, 2]) * 3.0)
    bias: Tensor = ones([2, 2]) * 50.0

let m = M(Maker())
let junk = []
for n in range(80):
    junk.append(ones([2]) * 99.0)
    junk.append(ones([2, 2]) * 99.0)
print(m.item.w)
print(m.second.w)
print(m.nested.w)
print(m.sliced.w)
print(m.called.w)
for t in m.listed.w:
    print(t)
print(m.boxed.w.t)
for i in m.in_list:
    print(i.w)
for i in m.looped:
    print(i.w)
for i in m.items:
    print(i.w)
print(m.part.t)
print(m.piece.t)
for t in m.pieces:
    print(t)
print(m.loose.t)
print(m.in_lambda.t)
print(m.piped.t)
print(m.through.t)
print(m.method.t)
print(m.fc1.forward(ones([1, 2])))
print(m.fc2.forward(ones([1, 2])))
print(m.bias)
"#;
    let twice = |v: u32| format!("tensor([{v}.0, {v}.0])");
    let mut expected: Vec<String> = (2..=10).map(twice).collect();
    expected.extend((10..=20).map(twice));
    expected.push("tensor([[4.0, 4.0]])".into());
    expected.push("tensor([[6.0, 6.0]])".into());
    expected.push("tensor([[50.0, 50.0], [50.0, 50.0]])".into());

    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &["run"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_eq!(stdout.lines().collect::<Vec<_>>(), expected);
}

/// A list, dict or tuple takes no reference to an element that the checker does
/// not type as a tensor, so an initializer that builds one releases nothing.
#[test]
fn untyped_elements_of_a_field_survive() {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(
        dir.path(),
        r#"model M(t, o: Optional<Tensor>):
    listed: list<Tensor> = [t * 2.0, t + 2.0]
    mapped: dict<str, Tensor> = {"a": t * 4.0}
    paired: (Tensor, int) = (t * 5.0, 1)
    methods: list<Tensor> = [t.to(f64), t.sum()]
    negated: list<Tensor> = [neg(o) * 7.0, -t]
    clamped: dict<str, Tensor> = {"k": clamp(o, 0.0, 10.0) + 8.0}
    nested: list<list<Tensor>> = [[t * 9.0]]

let m = M(ones([4]), ones([4]))
let junk = [full([4], 99.0) for i in range(80)]
let more = [full([1], 99.0) for i in range(80)]
print(m.listed[0])
print(m.listed[1])
print(m.mapped["a"])
print(m.paired[0])
print(m.methods[0])
print(m.methods[1])
print(m.negated[0])
print(m.negated[1])
print(m.clamped["k"])
print(m.nested[0][0])
"#,
        &["run"],
    );
    assert!(
        out.status.success(),
        "{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let four = |v: i32| format!("tensor([{v}.0, {v}.0, {v}.0, {v}.0])");
    let expected = [
        four(2),
        four(3),
        four(4),
        four(5),
        four(1),
        "4.0".into(),
        four(-7),
        four(-1),
        four(9),
        four(9),
    ];
    assert_eq!(
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .collect::<Vec<_>>(),
        expected
    );
}

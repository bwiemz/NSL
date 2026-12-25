//! A tensor of one element used as a number or a true/false value gives that
//! element. A tensor value is a pointer at run time, and `int()`, `float()`,
//! `bool()`, `if`, `while`, `and`, `or`, `not` and `assert` used to read the
//! pointer: `float(t)` printed an address and `if zeros([1])` was taken.

use std::path::Path;
use std::process::{Command, Output};

fn nsl(dir: &Path, source: &str, args: &[&str], env: &[(&str, &str)]) -> Output {
    let program = dir.join("program.nsl");
    std::fs::write(&program, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&program)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        .envs(env.iter().copied())
        .output()
        .unwrap()
}

fn stdout_of(source: &str, env: &[(&str, &str)]) -> String {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &["run"], env);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap().replace("\r\n", "\n")
}

#[test]
fn a_one_element_tensor_converts_to_its_element() {
    let source = r#"let x = full([1], 2.5)
print(int(x), float(x), bool(x))
print(float(x.to(f16)), float(x.to(bf16)), float(x.to(f64)), int(x.to(f64)))
let negative = mean(full([3], -2.5))
print(int(negative), float(negative), bool(negative))
let zero = zeros([])
print(int(zero), float(zero), bool(zero))
print(int(full([], 7.0)))
let a = arange(0.0, 6.0).reshape([2, 3])
let view = a.transpose(0, 1).slice(0, 2, 3).slice(1, 1, 2)
print(int(view), float(view), bool(view))
print(int(a[1, 1]), float(a[0, 2]), int(argmax(a, 0)[0]))
let nan = zeros([1]) / zeros([1])
print(int(nan), bool(nan))
"#;
    assert_eq!(
        stdout_of(source, &[]),
        "2 2.5 true\n\
         2.5 2.5 2.5 2\n\
         -2 -2.5 true\n\
         0 0 false\n\
         7\n\
         5 5 true\n\
         4 2 1\n\
         0 true\n"
    );
}

#[test]
fn a_one_element_tensor_is_as_true_as_its_element() {
    let source = r#"let no = zeros([1])
let yes = ones([1, 1])
if no:
    print("wrong: if")
elif not yes:
    print("wrong: elif")
elif yes:
    print("elif")
if not no:
    print("not")
print(no and yes, no or yes, yes and yes, not yes)
let steps = full([1], 3.0)
while steps:
    steps = steps - 1.0
print(steps)
print(1 if no else 2)
let tensors = [full([1], 1.0), full([1], 0.0), full([1], 4.0)]
print([float(t) for t in tensors if t])
fn same(t: Tensor) -> Tensor:
    return t
print(len(filter(same, tensors)))
match 1:
    case 1 if no:
        print("wrong: guard")
    case _:
        print("guard")
assert(yes)
assert(no + 1.0, "kept")
# The right side of `and` and `or` is compiled on one path only; a tensor it
# makes used to fail the compiler's verifier.
let flag = true
print(flag and (yes * 2.0).sum(), flag and (yes * 2.0).sum().item() > 1.0)
print((no * 1.0).sum() or (yes * 0.0).sum())
"#;
    assert_eq!(
        stdout_of(source, &[]),
        "elif\n\
         not\n\
         false true true false\n\
         tensor([0.0])\n\
         2\n\
         [1, 4]\n\
         2\n\
         guard\n\
         true true\n\
         false\n"
    );
}

#[test]
fn a_false_tensor_fails_an_assert() {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), "assert(zeros([1]), \"the tensor is zero\")\nprint(\"passed\")\n", &["run"], &[]);
    assert!(!out.status.success());
    assert!(out.stdout.is_empty(), "{}", String::from_utf8_lossy(&out.stdout));
}

/// A field declared `= none` holds a null handle until a tensor is stored. It
/// is false in a condition, which is how a cache was tested before `!= none`
/// compiled, and `== none` / `!= none` ask that of a tensor of any size.
#[test]
fn a_tensor_field_that_is_none_is_false_and_equals_none() {
    let source = r#"model Scalar:
    cache: Tensor = none

    fn forward(self, x: Tensor) -> Tensor:
        if not self.cache:
            self.cache = x * 1.0
        else:
            self.cache = self.cache + x
        return self.cache

model Wide:
    cache: Tensor = none

    fn forward(self, x: Tensor) -> Tensor:
        if self.cache != none:
            self.cache = self.cache + x
        else:
            self.cache = x * 1.0
        return self.cache

let a = Scalar()
print(bool(a.cache), not a.cache, a.cache and true, 1 if a.cache else 2)
print(a.forward(ones([1])))
print(a.forward(ones([1])))
let b = Wide()
print(b.cache == none, none != b.cache)
for i in range(3):
    print(b.forward(ones([2])))
print(b.cache == none, b.cache != none, (b.cache * 2.0) == none)
"#;
    assert_eq!(
        stdout_of(source, &[]),
        "false true false 2\n\
         tensor([1.0])\n\
         tensor([2.0])\n\
         true false\n\
         tensor([1.0, 1.0])\n\
         tensor([2.0, 2.0])\n\
         tensor([3.0, 3.0])\n\
         false true false\n"
    );
}

/// No single element answers for several, or for none.
#[test]
fn a_tensor_without_exactly_one_element_stops_the_program() {
    for source in [
        "if ones([4]):\n    print(\"taken\")",
        "while zeros([2]):\n    print(\"taken\")",
        "print(not ones([2, 2]))",
        "print(ones([2]) and true)",
        "assert(ones([2]))",
        "print(int(ones([2])))",
        "print(float(ones([0])))",
        "print(bool(ones([3, 1])))",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let out = nsl(dir.path(), source, &["run"], &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{source}");
        assert!(stderr.contains("must have exactly one element"), "{source}: {stderr}");
        assert!(out.stdout.is_empty(), "{source}");
    }
}

/// Positions that take a plain number and have no conversion: the checker
/// refuses a tensor there. Several used to read the address (`full` filled
/// with it, a slice came back empty, `zeros` never returned).
#[test]
fn a_tensor_where_a_number_is_required_is_refused() {
    let setup = "let t = full([1], 2.0)\nlet m = ones([2, 3])\nlet xs = [1, 2, 3]\n";
    for (line, why) in [
        ("print(zeros([t]))", "a shape dimension must be a number"),
        ("print(ones([t, 2]))", "a shape dimension must be a number"),
        ("print(m.reshape([t, 3]))", "a shape dimension must be a number"),
        ("print(m.expand([t, 3]))", "a shape dimension must be a number"),
        ("print(m.transpose(t, 1))", "a transpose() dimension must be a number"),
        ("print(full([2], t))", "full() argument must be a number"),
        ("print(range(t))", "range() argument must be a number"),
        ("for i in 0..t:\n    print(i)", "a range bound must be a number"),
        ("print(arange(0.0, t))", "arange() argument must be a number"),
        ("print(cumsum(m, t))", "cumsum() argument must be a number"),
        ("print(sum(m, t))", "sum() argument must be a number"),
        ("print(clamp(m, t, 3.0))", "clamp() argument must be a number"),
        ("manual_seed(t)", "manual_seed() argument must be a number"),
        ("print(xs[t])", "an index must be a number"),
        ("print(xs[0:t])", "an index must be a number"),
        ("print(m[0:t])", "an index must be a number"),
        ("assert_eq(t, 2.0)", "assert_eq() cannot compare tensors"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let out = nsl(dir.path(), &format!("{setup}{line}\n"), &["check"], &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{line}: accepted");
        assert!(stderr.contains(why), "{line}: {stderr}");
    }
}

/// `m(x)` runs `forward` and is what it returns. It was typed as the model, so
/// its result converted like a model: by its address.
#[test]
fn a_call_on_a_model_instance_is_its_forward_result() {
    let source = r#"from nsl.nn.layers import Linear
model Scale(k: float):
    scale: float = k

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.scale

let double = Scale(2.0)
let y = double(ones([1]))
print(int(y), float(double(ones([1]) * 5.0)))
if double(zeros([1])):
    print("wrong")
print(double(ones([2])) * 1.0)
let linear = Linear(3, 2)
print(linear(ones([4, 3])).sum().item() == linear.forward(ones([4, 3])).sum().item())
"#;
    assert_eq!(stdout_of(source, &[]), "2 10\ntensor([2.0, 2.0])\ntrue\n");
}

#[test]
fn a_conversion_reads_the_same_value_at_every_thread_count() {
    let source = r#"let x = ones([1024, 1024])
let total = sum(x * 2.0)
print(int(total), float(mean(x)), bool(total - 2097152.0))
"#;
    for threads in ["1", "4"] {
        assert_eq!(
            stdout_of(source, &[("NSL_CPU_THREADS", threads)]),
            "2097152 1 false\n",
            "{threads} threads"
        );
    }
}

/// The tensors a test or a conversion makes are freed: 1 MB each, 300 rounds,
/// in 150 MB of address space.
#[test]
#[cfg(target_os = "linux")]
fn tensors_made_for_a_test_are_freed() {
    let source = r#"model Scale:
    scale: float = 2.0

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.scale

let m = Scale()
let x = ones([262144])
let small = ones([1])
let total = 0.0
for i in range(300):
    let y = m(x)
    if (x * 2.0).sum():
        total = total + float(m(small))
    while (x * 1.0 - x).sum():
        total = total + 100.0
    assert(not (x.sum() * 0.0))
    total = total + float(int(x.sum()) - 262144)
print(total)
"#;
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
    assert!(out.status.success(), "{:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "600\n");
}

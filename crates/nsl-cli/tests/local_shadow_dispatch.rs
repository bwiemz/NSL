//! A call of a variable or parameter calls what it holds, whatever else its
//! name means.
//!
//! Code generation looks functions, constructors and builtins up by their bare
//! name. So `scale(x)`, where `scale` was a parameter, a loop variable or a
//! local model and also a top-level function, ran the top-level function
//! without a word; `abs(x)` of such a value ran the builtin.

use std::process::Command;

fn run(files: &[(&str, &str)], tag: &str) -> std::process::Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!("nsl_local_shadow_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    for (name, source) in files {
        std::fs::write(tmp.join(name), source).unwrap();
    }
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "--deterministic"])
        .arg(tmp.join(files[0].0))
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .env("MALLOC_PERTURB_", "165")
        .output()
        .expect("spawn nsl run");
    std::fs::remove_dir_all(&tmp).ok();
    out
}

fn printed(files: &[(&str, &str)], tag: &str) -> Vec<String> {
    let out = run(files, tag);
    assert!(
        out.status.success(),
        "[{tag}] run failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect()
}

fn refused(source: &str, tag: &str, needle: &str) {
    let out = run(&[("prog.nsl", source)], tag);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "[{tag}] was accepted and printed:\n{}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(stderr.contains(needle), "[{tag}] no `{needle}` in:\n{stderr}");
}

/// Names a loop, a destructuring `let`, a comprehension and a pipe bind.
#[test]
fn a_bound_name_that_is_also_a_function_calls_the_bound_value() {
    let src = r#"
fn scale(x: int) -> int:
    return x * 10

fn looped(x: int):
    for scale in [|v: int| v * 2, |v: int| v * 3]:
        print(scale(x))
        print(x |> scale)
        let h = scale
        print(h(x))

fn taken_apart(x: int):
    let (scale, n) = (|v: int| v * 4, 1)
    print(scale(x))
    print([scale(x) for scale in [|v: int| v * 5]])

model M:
    fn forward(self, x: int) -> int:
        for scale in [|v: int| v * 6]:
            return scale(x)
        return 0

looped(3)
taken_apart(3)
let m = M()
print(m(3))
if true:
    for scale in [|v: int| v * 7]:
        print(scale(3))
print(scale(3))
"#;
    assert_eq!(
        printed(&[("prog.nsl", src)], "bound"),
        ["6", "6", "6", "9", "9", "9", "12", "[15]", "18", "21", "30"]
    );
}

/// A value named like a builtin: `abs`, `range`, `print`, `len`.
#[test]
fn a_bound_name_that_is_also_a_builtin_calls_the_bound_value() {
    let src = r#"
fn absolute(x: int):
    for abs in [|v: int| v * 2]:
        print(abs(x))
        print(x |> abs)

fn ranged():
    for range in [|n: int| [n, n]]:
        for i in range(3):
            print(i)

fn nested_range():
    fn range(n: int) -> List<int>:
        return [n, n + 1]
    for i in range(3):
        print(i)

fn shown(print: (int) -> int) -> int:
    return print(4)

fn count(s: str) -> int:
    return 3

fn measured(len: (str) -> int) -> int:
    return len("abcdefgh")

absolute(-3)
ranged()
nested_range()
print(shown(|v: int| v + 1))
print(measured(count))
"#;
    assert_eq!(
        printed(&[("prog.nsl", src)], "builtin"),
        ["-6", "-6", "3", "3", "3", "4", "5", "3"]
    );
}

/// A model instance under the name of a function or a builtin runs its
/// `forward`, also when it arrives through a parameter with no type.
#[test]
fn a_model_instance_that_shadows_a_function_runs_forward() {
    let src = r#"
model Twice:
    fn forward(self, x: Tensor) -> Tensor:
        return x * 2.0

model Thrice:
    fn forward(self, x: Tensor) -> Tensor:
        return x * 3.0

fn net(x: Tensor) -> Tensor:
    return x * 100.0

fn local(x: Tensor) -> Tensor:
    let net = Twice()
    let y = net(x)
    return y + (x |> net) + net(x = x)

fn given(net, x: Tensor) -> Tensor:
    return net(x) + (x |> net)

let x = ones([2])
print(local(x))
print(given(Twice(), x))
print(given(Thrice(), x))
let net = Thrice()
print(net(x))
let sum = Twice()
print(sum(x))
"#;
    assert_eq!(
        printed(&[("prog.nsl", src)], "model"),
        [
            "tensor([6.0, 6.0])",
            "tensor([4.0, 4.0])",
            "tensor([6.0, 6.0])",
            "tensor([3.0, 3.0])",
            "tensor([2.0, 2.0])",
        ]
    );
}

/// The names of a model class, a struct, an enum variant and an import.
#[test]
fn a_value_that_shadows_a_constructor_or_an_import_is_what_is_called() {
    let lib = r#"
fn helper(x: int) -> int:
    return x * 10

fn apply_there(x: int) -> int:
    for helper in [|v: int| v * 2]:
        return helper(x)
    return 0
"#;
    let src = r#"
from lib import helper, apply_there

model Net:
    fn forward(self, x: int) -> int:
        return x * 100

struct Point:
    x: int

enum Shape:
    Circle(float)
    Empty

fn imported(helper: (int) -> int) -> int:
    return helper(3)

fn class_names(x: int):
    for Net in [|v: int| v * 7]:
        print(Net(x))
    for Point in [|v: int| v * 8]:
        print(Point(x))

fn variant(Circle: (float) -> float) -> float:
    return Circle(2.0)

print(imported(|v: int| v * 4))
print(helper(3))
print(apply_there(3))
class_names(3)
print(variant(|r: float| r * 4.0))
"#;
    assert_eq!(
        printed(&[("prog.nsl", src), ("lib.nsl", lib)], "ctor"),
        ["12", "30", "6", "21", "24", "8"]
    );
}

/// A nested function calls itself by name, a module `const` is still read by
/// functions, and a factory function's name on a local does not make the
/// local's results look like new closures.
#[test]
fn reachable_names_keep_working() {
    let src = r#"
const max = 10

fn make(k: int) -> (int) -> int:
    return |v: int| v + k

fn add(x: int) -> int:
    return x + max

fn outer() -> int:
    fn sum(n: int) -> int:
        if n <= 0:
            return 0
        return sum(n - 1) + n
    return sum(4)

fn factory():
    let f = |k: int| |v: int| v + k * 100
    for make in [f]:
        let g = make(1)
        print(g(2))
        print(g(3))

print(add(1))
print(outer())
factory()
"#;
    assert_eq!(
        printed(&[("prog.nsl", src)], "reach"),
        ["11", "10", "102", "103"]
    );
}

/// A value whose type does not say it is a function is not called, and neither
/// is the function or builtin of its name.
#[test]
fn a_value_that_cannot_be_called_is_refused() {
    refused(
        r#"
fn relu2(x: Tensor) -> Tensor:
    return x * 2.0

fn apply(relu2, x: Tensor) -> Tensor:
    return relu2(x)

let x = ones([2])
print(apply(x, x))
"#,
        "untyped",
        "cannot call `relu2`",
    );
    refused(
        r#"
fn apply(sum, x: Tensor) -> Tensor:
    return sum(x)

let x = ones([2])
print(apply(x, x))
"#,
        "untypedbuiltin",
        "cannot call `sum`",
    );
    refused(
        r#"
fn scale(x: int) -> int:
    return x

fn apply(scale: int) -> int:
    return scale(1)

print(apply(2))
"#,
        "int",
        "not callable",
    );
    refused(
        r#"
fn scale(x: int, y: int) -> int:
    return x * 10 + y

fn apply(scale: (int, int) -> int) -> int:
    return scale(y = 1, x = 2)

print(apply(|a: int, b: int| a * 100 + b))
"#,
        "named",
        "parameters have no names",
    );
}

/// A value that code cannot see used to be replaced by the function of its
/// name.
#[test]
fn a_shadowing_value_that_is_not_visible_is_refused() {
    refused(
        r#"
fn scale(x: int) -> int:
    return x * 10

let scale = |v: int| v * 2

fn use_it() -> int:
    return scale(3)

print(use_it())
"#,
        "module",
        "the module's variable",
    );
    refused(
        r#"
fn helper(x: int) -> int:
    return x * 10

fn outer() -> int:
    fn helper(x: int) -> int:
        return x + 1
    fn other() -> int:
        return helper(1)
    return other()

print(outer())
"#,
        "sibling",
        "a nested function of an enclosing function",
    );
    refused(
        r#"
fn helper(x: int) -> int:
    return x * 10

fn outer(helper: (int) -> int) -> int:
    fn other() -> int:
        let h = helper
        return h(1)
    return other()

print(outer(|v: int| v + 1))
"#,
        "outer",
        "a variable of an enclosing function",
    );
    refused(
        r#"
fn rec(n: int) -> int:
    return 1000

fn outer() -> int:
    fn rec(n: int) -> int:
        if n <= 0:
            return 0
        let again = |m: int| rec(m)
        return again(n - 1) + 1
    return rec(3)

print(outer())
"#,
        "lambdaself",
        "cannot see",
    );
}

/// Calls through the value in a loop, with tensors, direct and piped.
#[test]
fn tensors_through_a_shadowing_function_value_in_a_loop() {
    let src = r#"
fn relu(x: Tensor) -> Tensor:
    return x * 1000.0

fn run(relu: (Tensor) -> Tensor, x: Tensor) -> Tensor:
    let y = x
    for i in range(50):
        y = relu(y) - 1.0
        let z = y |> relu
        y = z - relu(ones([3]))
    return y

fn unit(v: Tensor) -> Tensor:
    return v * 1.0

print(run(unit, ones([3])))
"#;
    assert_eq!(
        printed(&[("prog.nsl", src)], "tensors"),
        ["tensor([-99.0, -99.0, -99.0])"]
    );
}

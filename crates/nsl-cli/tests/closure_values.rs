//! Every function value is called the same way, wherever it came from.
//!
//! A lambda that captured a variable used to be a struct and every other
//! function value a bare code address, and which one a call had was
//! remembered per variable name. A capturing closure that had been copied,
//! passed, stored or returned was then jumped to as code and crashed.

use std::process::Command;

fn run_program(files: &[(&str, &str)], tag: &str) -> std::process::Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!("nsl_closures_{}_{tag}", std::process::id()));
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

/// The lines the program prints.
fn assert_prints(files: &[(&str, &str)], tag: &str, expected: &[&str]) {
    let out = run_program(files, tag);
    assert!(
        out.status.success(),
        "[{tag}] run failed ({:?}):\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines, expected, "[{tag}]");
}

fn assert_refused(source: &str, tag: &str, message: &str) {
    let out = run_program(&[("main.nsl", source)], tag);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "[{tag}]:\n{stderr}");
    assert!(stderr.contains(message), "[{tag}]:\n{stderr}");
}

#[test]
fn a_capturing_closure_can_be_passed_anywhere_and_called() {
    let source = r#"
struct Box:
    f: (int) -> int

fn apply(f: (int) -> int, x: int) -> int:
    return f(x)

fn make(k: int) -> (int) -> int:
    return |x: int| x + k

fn choose(first: bool, a: (int) -> int, b: (int) -> int) -> (int) -> int:
    if first:
        return a
    return b

let k = 100
let f = |x: int| x + k
let g = f
print(g(1))
print(apply(f, 2))
print(apply(|x: int| x + k, 3))

let h = make(200)
print(h(1))
print(make(300)(2))

let b = Box(f=f)
print(b.f(4))
b.f = make(400)
print(b.f(5))

let xs = [f, h]
print(xs[0](6))
for each in xs:
    print(each(7))
let d = {"f": f}
print(d["f"](8))

let picked = choose(false, f, h)
print(picked(9))

let mut_f = f
mut_f = make(500)
print(mut_f(1))
mut_f = |x: int| x * k
print(mut_f(2))

let (p, q) = (f, make(600))
print(p(3) + q(3))
"#;
    assert_prints(
        &[("main.nsl", source)],
        "passed_anywhere",
        &[
            "101", "102", "103", "201", "302", "104", "405", "106", "107", "207", "108", "209",
            "501", "200", "706",
        ],
    );
}

#[test]
fn captures_of_every_type_arrive_intact() {
    let source = r#"
struct Point:
    x: int

fn call(f: (int) -> str, x: int) -> str:
    return f(x)

fn scale(f: (float) -> float, x: float) -> float:
    return f(x)

fn flag(f: (bool) -> bool, x: bool) -> bool:
    return f(x)

fn run(f: (Tensor<[2], f32, cpu>) -> Tensor<[2], f32, cpu>, x: Tensor<[2], f32, cpu>) -> Tensor:
    return f(x)

let n = 7
let ratio = 1.5
let yes = true
let name = "nsl"
let w = ones([2]) * 3.0
let p = Point(x=40)
let words = ["a", "b"]

let half = |x: float| x * ratio
print(scale(half, 4.0))
let both = |x: bool| x and yes
print(flag(both, true))
let add = |x: Tensor<[2], f32, cpu>| x + w
print(run(add, ones([2])))
let all = |i: int| name + str(i + n + p.x) + words[1] + str(ratio) + str(yes) + str(w.shape[0])
print(call(all, 1))
"#;
    assert_prints(
        &[("main.nsl", source)],
        "capture_types",
        &["6", "true", "tensor([4.0, 4.0])", "nsl48b1.5true2"],
    );
}

#[test]
fn a_closure_made_in_a_loop_keeps_its_own_values() {
    let source = r##"
let fs = [|x: int| x]
let ts = [|x: float| ones([2]) * x]
for i in range(3):
    let label = "#" + str(i)
    let weights = ones([2]) * float(i)
    fs.append(|x: int| x + i * 10 + len(label) * 100)
    ts.append(|x: float| weights * x)
for f in fs:
    print(f(1))
for t in ts:
    print(t(2.0))
"##;
    assert_prints(
        &[("main.nsl", source)],
        "loop_captures",
        &[
            "1",
            "201",
            "211",
            "221",
            "tensor([2.0, 2.0])",
            "tensor([0.0, 0.0])",
            "tensor([2.0, 2.0])",
            "tensor([4.0, 4.0])",
        ],
    );
}

#[test]
fn closures_can_capture_closures_and_named_functions() {
    let source = r#"
fn inc(x: int) -> int:
    return x + 1

fn compose(f: (int) -> int, g: (int) -> int) -> (int) -> int:
    return |x: int| g(f(x))

let step = compose(inc, |x: int| x * 2)
print(step(3))

let chain = inc
for i in range(5):
    chain = compose(chain, |x: int| x + i)
print(chain(0))

let base = inc
let outer = |x: int| base(x) + step(x)
base = step
print(outer(1))

let nested = |x: int| apply_twice(|y: int| y + x, x)

fn apply_twice(f: (int) -> int, x: int) -> int:
    return f(f(x))

print(apply_twice(inc, 5))
let k = 4
let make = |a: int| (|b: int| a * 10 + b + k)
let made = make(2)
print(made(3))
print(make(5)(6))
"#;
    assert_prints(
        &[("main.nsl", source)],
        "composition",
        &["8", "11", "6", "7", "27", "60"],
    );
}

#[test]
fn named_imported_and_nested_functions_are_values() {
    let helpers = r#"
fn inc(x: int) -> int:
    return x + 1

fn scaled(k: int) -> (int) -> int:
    return |x: int| x * k

fn twice(f: (int) -> int, x: int) -> int:
    return f(f(x))
"#;
    let source = r#"
from helpers import inc, scaled, twice
import nsl.math as m

struct Box:
    f: (int) -> int

fn apply(f: (int) -> int, x: int) -> int:
    return f(x)

fn down(n: int) -> int:
    if n <= 0:
        return 0
    let next = down
    return n + next(n - 1)

fn walk(f: (int) -> int, n: int) -> int:
    if n > 0:
        return walk(f, n - 1) + f(n)
    return 0

fn counter(start: int) -> int:
    fn bump(x: int) -> int:
        return x + 1
    return apply(bump, start)

print(apply(inc, 1))
let g = inc
print(g(2))
print(twice(scaled(3), 2))
let clamp = m.clamp
print(clamp(5.0, 0.0, 1.0))
let b = Box(f=inc)
print(b.f(3))
print(down(4))
print(walk(|v: int| v * 2, 4))
print(counter(9))
let fs = [inc, down]
print(fs[0](fs[1](3)))
"#;
    assert_prints(
        &[("main.nsl", source), ("helpers.nsl", helpers)],
        "named",
        &["2", "3", "18", "1", "4", "10", "20", "10", "7"],
    );
}

#[test]
fn functions_without_a_result_are_values_too() {
    let source = r#"
fn say(x: int):
    print(x)

fn run(f: (int) -> void):
    f(7)

let s = say
s(1)
run(say)
let k = 10
let show = |x: int| print(x + k)
show(2)
run(show)
"#;
    assert_prints(&[("main.nsl", source)], "void", &["1", "7", "12", "17"]);
}

#[test]
fn map_and_filter_take_any_function_value() {
    let source = r#"
fn inc(x: int) -> int:
    return x + 1

fn above(k: int) -> (int) -> bool:
    return |x: int| x > k

fn shifted(xs: List<int>, f: (int) -> int) -> List<int>:
    return map(f, xs)

let xs = [1, 2, 3, 4]
let k = 10
let add = |x: int| x + k
print(map(inc, xs))
print(map(add, xs))
print(map(|x: int| x * k, xs))
print(filter(above(2), xs))
print(filter(|x: int| x < k - 7, xs))
print(shifted(xs, add))
print(shifted(xs, |x: int| x - k))
for i in range(3):
    print(map(|x: int| x + i, [0]))
    print(filter(|x: int| x == i, xs))
"#;
    assert_prints(
        &[("main.nsl", source)],
        "higher_order",
        &[
            "[2, 3, 4, 5]",
            "[11, 12, 13, 14]",
            "[10, 20, 30, 40]",
            "[3, 4]",
            "[1, 2]",
            "[11, 12, 13, 14]",
            "[-9, -8, -7, -6]",
            "[0]",
            "[]",
            "[1]",
            "[1]",
            "[2]",
            "[2]",
        ],
    );
}

#[test]
fn a_pipe_calls_a_function_value() {
    let source = r#"
fn inc(x: int) -> int:
    return x + 1

let k = 10
let f = |x: int| x + k
let h = inc
print(1 |> f)
print(2 |> h)
print(1 |> f |> h |> inc)
"#;
    assert_prints(&[("main.nsl", source)], "pipe", &["11", "3", "13"]);
}

#[test]
fn a_captured_tensor_outlives_its_name() {
    let source = r#"
fn getter(n: int) -> () -> Tensor<[2], f32, cpu>:
    let t = ones([2]) * float(n)
    return || t

fn call(f: () -> Tensor<[2], f32, cpu>) -> Tensor:
    return f()

let w = ones([2])
let keep = || w
for i in range(3):
    let a = keep()
    let b = call(keep)
    print(a + b)
w = ones([2]) * 9.0
print(keep())
print(w)

let fs = [getter(1)]
for i in range(2, 4):
    fs.append(getter(i))
for i in range(3):
    print(fs[i]())
    print(fs[i]())

let held = ones([2]) * 5.0
let scaled = |x: Tensor| x * held
for i in range(3):
    held = ones([2]) * float(i)
    print(scaled(ones([2])))
"#;
    let two = "tensor([2.0, 2.0])";
    assert_prints(
        &[("main.nsl", source)],
        "captured_tensor",
        &[
            two,
            two,
            two,
            "tensor([1.0, 1.0])",
            "tensor([9.0, 9.0])",
            "tensor([1.0, 1.0])",
            "tensor([1.0, 1.0])",
            two,
            two,
            "tensor([3.0, 3.0])",
            "tensor([3.0, 3.0])",
            "tensor([5.0, 5.0])",
            "tensor([5.0, 5.0])",
            "tensor([5.0, 5.0])",
        ],
    );
}

#[test]
fn a_function_value_returns_a_tensor_the_caller_owns() {
    // Each of these hands back a tensor it was given or holds. The caller
    // frees what a call returns, so it has to be given its own reference.
    let source = r#"
struct Cell:
    t: Tensor

fn id(x: Tensor) -> Tensor:
    return x

let a = ones([2])
let cell = Cell(t=ones([2]) * 2.0)
let ts = [ones([2]) * 3.0]
let same = |x: Tensor| x
let field = |i: int| cell.t
let item = |i: int| ts[i]
let named = id
for i in range(3):
    let p = same(a)
    let q = field(0)
    let r = item(0)
    let s = named(a)
    print(p + q + r + s)
let out = map(same, [a, cell.t])
for t in out:
    print(t)
print(a)
print(cell.t)
print(ts[0])
"#;
    let seven = "tensor([7.0, 7.0])";
    assert_prints(
        &[("main.nsl", source)],
        "owned_results",
        &[
            seven,
            seven,
            seven,
            "tensor([1.0, 1.0])",
            "tensor([2.0, 2.0])",
            "tensor([1.0, 1.0])",
            "tensor([2.0, 2.0])",
            "tensor([3.0, 3.0])",
        ],
    );
}

#[test]
fn a_container_a_closure_keeps_holds_its_tensors() {
    let source = r#"
fn make() -> (int) -> Tensor<[2], f32, cpu>:
    let ts = [ones([2]) * 4.0]
    let d = {"w": ones([2]) * 5.0}
    return |i: int| ts[i] + d["w"]

let f = make()
let g = make()
print(f(0))
print(f(0))
print(g(0))
"#;
    let nine = "tensor([9.0, 9.0])";
    assert_prints(&[("main.nsl", source)], "kept_containers", &[nine, nine, nine]);
}

/// Dropping the name a closure was made under must not free it from under a
/// copy, another closure or a caller. Freed memory is overwritten at once.
#[test]
fn releasing_a_name_leaves_the_closure_to_whoever_else_holds_it() {
    let source = r#"
fn make(k: int) -> (int) -> int:
    return |x: int| x + k

let k = 10
let a = make(1)
let b = a
a = make(2)
print(b(0))
print(a(0))

let f = |x: int| x + k
let g = |x: int| f(x) * 2
f = make(100)
let junk = make(5)
print(g(1))
print(f(1))

let shared = |x: int| x + k
let give = || shared
fn use_it(make: () -> (int) -> int) -> int:
    let got = make()
    return got(1)
print(use_it(give))
print(use_it(give))
print(shared(2))

fn hand_out() -> () -> (int) -> int:
    let by = 10
    let inner = |x: int| x * by
    return || inner
let outer = hand_out()
let got = outer()
outer = hand_out()
let junk2 = make(6)
print(got(3))

fn keep(f: (int) -> int) -> List<(int) -> int>:
    return [f]
let kept = keep(|x: int| x - k)
for i in range(3):
    let more = keep(make(i))
    kept.append(more[0])
for each in kept:
    print(each(20))
"#;
    assert_prints(
        &[("main.nsl", source)],
        "release",
        &["1", "2", "22", "101", "11", "11", "12", "30", "10", "20", "21", "22"],
    );
}

/// Every closure here holds an 80 KB tensor; kept, they are 2 GB and do not
/// fit in the address space the program is given.
#[cfg(target_os = "linux")]
#[test]
fn a_closure_made_every_iteration_is_freed() {
    let source = r#"
fn apply(f: (int) -> int, x: int) -> int:
    return f(x)

fn make(n: int) -> (int) -> int:
    let w = zeros([10000])
    return |x: int| x + n + w.shape[0]

fn run() -> int:
    let total = 0
    let xs = [1]
    for i in range(5000):
        let w = zeros([10000])
        let f = |x: int| x + w.shape[0]
        let g = |x: int| f(x) + i
        total = total + g(0) + apply(f, 0)
        total = total + apply(|x: int| x + w.shape[0], 0)
        total = total + map(|x: int| x + w.shape[0], xs)[0]
        let h = make(i)
        total = total + h(0) + make(i)(0) + apply(make(i), 0)
    return total

print(run())
"#;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let tmp = std::env::temp_dir().join(format!("nsl_closures_{}_freed", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(tmp.join("main.nsl"), source).unwrap();
    let built = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "main.nsl", "-o", "prog"])
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl build");
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 200000; exec ./prog")
        .current_dir(&tmp)
        .env("MALLOC_ARENA_MAX", "1")
        .env("NSL_CPU_THREADS", "1")
        .output()
        .expect("spawn program");
    std::fs::remove_dir_all(&tmp).ok();
    assert!(
        out.status.success(),
        "{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    // Per iteration: 7 * 10000 from the tensor lengths, 1 from `map`'s
    // element, and `i` four times.
    let n = 5000i64;
    let expected = n * (7 * 10_000 + 1) + 4 * n * (n - 1) / 2;
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), expected.to_string());
}

#[test]
fn a_method_is_not_a_value() {
    assert_refused(
        "let s = \"abc\"\nlet u = s.upper\nprint(1)\n",
        "str_method",
        "'.upper' is a method and can only be called",
    );
    assert_refused(
        "let xs = [1]\nlet u = xs.append\nprint(1)\n",
        "list_method",
        "'.append' is a method and can only be called",
    );
}

#[test]
fn an_enum_variant_with_fields_is_not_a_value() {
    let source = r#"
enum Shape:
    Circle(float)
    Empty

let ys = map(Shape.Circle, [1.0])
"#;
    assert_refused(source, "variant", "enum variant 'Circle' carries values");
}

/// `return |x| ...` drops the function's reference on the tensors the closure
/// holds. A name a pattern bound has none to drop: releasing it freed what
/// the caller's tuple or list still held.
#[test]
fn a_returned_closure_leaves_what_a_pattern_bound_to_its_holder() {
    assert_prints(
        &[(
            "main.nsl",
            r#"fn from_tuple(t: (Tensor, Tensor)) -> (int) -> Tensor:
    let (a, b) = t
    return |x: int| a + x

fn from_loop(xs: List<Tensor<[2], f32, cpu>>) -> (int) -> Tensor<[2], f32, cpu>:
    let a: Tensor<[2], f32, cpu> = ones([2])
    print(a)
    for a in xs:
        return |x: int| a + x
    return |x: int| zeros([2])

let t: (Tensor, Tensor) = (ones([2]) * 3.0, ones([2]))
let w: Tensor<[2], f32, cpu> = ones([2]) * 7.0
let xs: List<Tensor<[2], f32, cpu>> = []
xs.append(w)
for i in range(3):
    let f = from_tuple(t)
    print(f(1))
    let g = from_loop(xs)
    print(g(1))
let (p, q) = t
print(p)
print(xs[0])
"#,
        )],
        "pattern_bound",
        &[
            "tensor([4.0, 4.0])",
            "tensor([1.0, 1.0])",
            "tensor([8.0, 8.0])",
            "tensor([4.0, 4.0])",
            "tensor([1.0, 1.0])",
            "tensor([8.0, 8.0])",
            "tensor([4.0, 4.0])",
            "tensor([1.0, 1.0])",
            "tensor([8.0, 8.0])",
            "tensor([3.0, 3.0])",
            "tensor([7.0, 7.0])",
        ],
    );
}

/// A lambda over a list whose type is not known where the lambda is made
/// returns a value of unknown type, with no reference for its caller.
#[test]
fn a_tuple_a_lambda_returns_untyped_stays_alive() {
    let source = r#"
fn run():
    let w = ones([2])
    let xs = []
    let f = |i: int| xs[i]
    xs.append((w * 2.0, w * 3.0))
    for i in range(3):
        let u: (Tensor, Tensor) = f(0)
        print(u[0])
    let junk = ones([2]) * 100.0
    let kept = xs[0]
    print(kept[1])

run()
"#;
    assert_prints(
        &[("main.nsl", source)],
        "untyped_tuple_result",
        &[
            "tensor([2.0, 2.0])",
            "tensor([2.0, 2.0])",
            "tensor([2.0, 2.0])",
            "tensor([3.0, 3.0])",
        ],
    );
}

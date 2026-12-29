//! A builtin call that type-checks runs and does what it says, or it is a
//! compile error.
//!
//! `zeros(n)` and `x.reshape(-1)` passed the checker and then read the int as
//! a list's address; `sin(x)` of a tensor passed `nsl check` and failed with
//! "undefined variable 'sin'"; `full([2], "a")` filled the tensor with the
//! string's address.

use std::path::PathBuf;
use std::process::{Command, Output};

fn workspace_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn nsl(command: &str, source: &str, args: &[&str]) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prog.nsl");
    std::fs::write(&path, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        // Says whether source AD compiled a gradient or fell back to the tape.
        .env("NSL_LOG", "info")
        .current_dir(dir.path())
        .arg(command)
        .arg(&path)
        .args(args)
        .output()
        .unwrap()
}

fn lines(source: &str, args: &[&str]) -> Vec<String> {
    let out = nsl("run", source, args);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "run failed:\n{stderr}");
    // Under `--source-ad` the gradient has to be source AD's, not the tape's.
    assert!(!stderr.contains("falling back"), "source AD was not used:\n{stderr}");
    String::from_utf8_lossy(&out.stdout).lines().map(|l| l.trim().to_string()).collect()
}

fn refused(source: &str, message: &str) {
    let out = nsl("check", source, &[]);
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(!out.status.success(), "check accepted:\n{source}");
    assert!(text.contains(message), "{source}: want `{message}`, got:\n{text}");
    assert!(!text.contains("panicked"), "{source}: the compiler panicked:\n{text}");
}

/// One int is a shape of one dimension, as in NumPy and PyTorch, wherever a
/// shape is taken and wherever the int comes from.
#[test]
fn one_int_is_a_shape() {
    let out = lines(
        r#"fn make(n: int) -> Tensor:
    return ones(n)
let x = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
let d = {"n": 2}
let n = 4
print(zeros(3).shape)
print(zeros(n).shape)
print(make(n).shape)
print(zeros(d["n"]).shape)
print(zeros(x.shape[1]).shape)
print(rand(n + 1).shape)
print(randn(n).shape)
print(empty(n).shape)
print(empty([2, 2]).shape)
print(full(2, 1.5))
print(x.reshape(-1).shape)
print(x.reshape(6))
print(tensor([7.0]).expand(n))
for i in range(2, 4):
    print(ones(i).sum().item())
let w: Tensor<[3], f64> = zeros(3)
print(w.shape)
"#,
        &[],
    );
    assert_eq!(
        out,
        [
            "[3]",
            "[4]",
            "[4]",
            "[2]",
            "[3]",
            "[5]",
            "[4]",
            "[4]",
            "[2, 2]",
            "tensor([1.5, 1.5])",
            "[6]",
            "tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])",
            "tensor([7.0, 7.0, 7.0, 7.0])",
            "2",
            "3",
            "[3]",
        ]
    );
}

/// The shape written as an int inside a `grad` block differentiates as the
/// list does, on the tape and under source AD.
#[test]
fn an_int_shape_differentiates_like_the_list() {
    let source = r#"fn loss(w: Tensor, n: int) -> Tensor:
    let b = ones(n)
    return sum(w.reshape(-1) * b * 3.0)
let w = tensor([[1.0, 2.0], [3.0, 4.0]])
let (value, g) = grad(w):
    loss(w, 4)
print(g)
"#;
    for args in [&[][..], &["--source-ad"][..]] {
        assert_eq!(lines(source, args), ["tensor([[3.0, 3.0], [3.0, 3.0]])"], "{args:?}");
    }
}

#[test]
fn what_is_not_a_shape_is_a_compile_error() {
    for (call, message) in [
        ("zeros(2, 3)", "zeros() takes exactly 1 argument"),
        ("x.reshape(2, 2)", "reshape() takes exactly 1 argument"),
        ("full([2])", "full() takes exactly 2 arguments"),
        ("zeros(2.5)", "the shape is a float, not an int"),
        ("zeros(true)", "a shape is an int or a list of ints, not a bool"),
        ("zeros(\"a\")", "a shape is an int or a list of ints, not a str"),
        ("ones(none)", "a shape is an int or a list of ints"),
        ("zeros({\"a\": 1})", "a shape is an int or a list of ints"),
        ("zeros([\"a\"])", "a shape dimension must be an int, not a str"),
        ("zeros([true, 2])", "a shape dimension must be an int, not a bool"),
        ("zeros([[2]])", "a shape dimension must be an int, not a list"),
        ("zeros((2.5, 3))", "a shape dimension is a float, not an int"),
        ("x.reshape(\"a\")", "a shape is an int or a list of ints, not a str"),
        ("x.expand(2.5)", "the shape is a float, not an int"),
        ("full([2], \"a\")", "this full() argument must be a number, not a str"),
        ("arange(\"a\")", "this arange() argument must be a number, not a str"),
        ("range(\"a\")", "this range() argument must be a number, not a str"),
        ("manual_seed(\"a\")", "this manual_seed() argument must be a number, not a str"),
        ("manual_seed()", "manual_seed() takes 1 arguments, not 0"),
        ("argmax()", "argmax() takes 1 to 2 arguments, not 0"),
        ("argmin(2.5)", "`argmin` takes a tensor, not a float"),
        ("argmax(3)", "`argmax` takes a tensor, not a int"),
        ("argmax([1.0, 3.0])", "`argmax` takes a tensor, not a list"),
        ("cumsum([1, 2], 0)", "`cumsum` takes a tensor, not a list"),
        ("cumsum(x, \"a\")", "this cumsum() argument must be a number, not a str"),
        ("topk(2.0, 1)", "`topk` takes a tensor, not a float"),
        ("multinomial(2.0, 1)", "`multinomial` takes a tensor, not a float"),
        ("lt_scalar(2.0, 1.0)", "`lt_scalar` takes a tensor, not a float"),
        ("gather(x, 1, 2)", "`gather` takes a tensor, not a int"),
        ("copy_data(2.0, x)", "`copy_data` takes a tensor, not a float"),
        ("copy_data(x, 2.0)", "`copy_data` takes a tensor, not a float"),
        ("floor(\"a\")", "`floor` takes a tensor or a number, not a str"),
        ("round(\"a\")", "`round` takes a tensor or a number, not a str"),
        ("floor(2.5, 1)", "floor() takes one argument"),
        ("round(2.5, 1.5)", "round() takes an int count of digits, not a float"),
        ("x.transpose(0.5, 1)", "a transpose() dimension must be an int, not a float"),
    ] {
        refused(&format!("let x = tensor([[1.0, 2.0], [3.0, 4.0]])\nlet r = {call}\n"), message);
    }
}

#[test]
fn a_negative_dimension_is_reported() {
    for source in ["print(zeros([2, -1]))\n", "let n = -3\nprint(ones(n))\n"] {
        let out = nsl("run", source, &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{source}");
        assert!(stderr.contains("negative dimension"), "{source}: {stderr}");
        assert!(!stderr.contains("panicked"), "{source}: {stderr}");
    }
}

#[test]
fn rounding_and_creating_are_pure() {
    let source = r#"@pure
fn f(x: float) -> Tensor:
    return empty(2) * round(x, 1) + floor(x)

print(f(2.54).shape)
"#;
    assert_eq!(lines(source, &[]), ["[2]"]);
}

/// Indexing, `.slice()` and reading a dict entry copy, so a `copy_data` into
/// one was lost.
#[test]
fn copy_data_into_a_temporary_copy_is_a_compile_error() {
    let dests = [
        "x[0]",
        "x[0:1]",
        "x[0].T",
        "x.slice(0, 0, 1)",
        "tensor_slice(x, 0, 0, 1)",
        "x[0].reshape(2)",
        "x.T.reshape(4)",
        "contiguous(x.T)",
        "x.T.unsqueeze(0).reshape(4)",
        "unsqueeze(x.T, 0).reshape(4)",
        "d[\"w\"]",
        "d.w",
        "d[\"w\"].reshape(4)",
    ];
    for dest in dests {
        refused(
            &format!("let x = zeros([2, 2])\nlet d = {{\"w\": x}}\nlet v = ones(2)\ncopy_data({dest}, v)\n"),
            "copy_data() would write into a temporary copy",
        );
    }
}

/// A list's element is the tensor itself, and `.T` and `reshape` are views:
/// these writes land.
#[test]
fn copy_data_writes_through_elements_and_views() {
    let out = lines(
        r#"let xs = [zeros(2)]
copy_data(xs[0], full([2], 1.0))
print(xs[0])
let x = zeros([2, 3])
copy_data(x.reshape(6), tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
print(x)
copy_data(x.T, tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
print(x)
let y = zeros([3, 2])
copy_data(y, x.T)
print(y)
let z = zeros([4])
copy_data(z.T.reshape([2, 2]), ones([2, 2]))
print(z)
let s = tensor([[1.0, 2.0], [3.0, 4.0]])
copy_data(s.T, s)
print(s)
copy_data(s, s.T)
print(s)
"#,
        &[],
    );
    assert_eq!(
        out,
        [
            "tensor([1.0, 1.0])",
            "tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])",
            "tensor([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])",
            "tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])",
            "tensor([1.0, 1.0, 1.0, 1.0])",
            "tensor([[1.0, 3.0], [2.0, 4.0]])",
            "tensor([[1.0, 2.0], [3.0, 4.0]])",
        ]
    );
}

/// Every math builtin the checker accepts on a tensor runs on one.
#[test]
fn every_math_builtin_runs_on_a_tensor() {
    type F = fn(f64) -> f64;
    let sigmoid: F = |v| 1.0 / (1.0 + (-v).exp());
    let cases: &[(&str, F)] = &[
        ("exp(x)", f64::exp),
        ("log(x)", f64::ln),
        ("sqrt(x)", f64::sqrt),
        ("sin(x)", f64::sin),
        ("cos(x)", f64::cos),
        ("tensor_sin(x)", f64::sin),
        ("tensor_cos(x)", f64::cos),
        ("abs(x)", f64::abs),
        ("neg(x)", |v| -v),
        ("sign(x)", |_| 1.0),
        ("relu(x)", |v| v.max(0.0)),
        ("sigmoid(x)", sigmoid),
        ("tanh(x)", f64::tanh),
        ("silu(x)", |v| v / (1.0 + (-v).exp())),
        ("floor(x)", f64::floor),
        ("ceil(x)", f64::ceil),
        ("round(x)", f64::round_ties_even),
        ("clamp(x, 1.0, 2.0)", |v| v.clamp(1.0, 2.0)),
    ];
    let values = [0.25, 1.5, 2.75];
    let mut source = String::from("let x = tensor([0.25, 1.5, 2.75])\n");
    for (call, _) in cases {
        source.push_str(&format!("print({call}.sum().item())\n"));
    }
    // These have no scalar form to compare with; they run.
    source.push_str("print(gelu(x).shape)\nprint(softmax(x, 0).shape)\nprint(log_softmax(x, 0).shape)\n");
    let out = lines(&source, &[]);
    assert_eq!(out.len(), cases.len() + 3, "{out:?}");
    for ((call, f), got) in cases.iter().zip(&out) {
        let want: f64 = values.iter().map(|&v| f(v)).sum();
        let got: f64 = got.parse().unwrap();
        assert!((got - want).abs() < 1e-5 * want.abs().max(1.0), "{call}: {got}, not {want}");
    }
    assert_eq!(out[cases.len()..], ["[3]", "[3]", "[3]"]);
}

#[test]
fn sin_and_cos_have_gradients() {
    let source = r#"let x = tensor([0.0, 1.0])
let (value, g) = grad(x):
    sum(sin(x) + cos(x) * 2.0)
print(g[0].item())
print(g[1].item())
"#;
    for args in [&[][..], &["--source-ad"][..]] {
        let out = lines(source, args);
        let want = [1.0, 1f64.cos() - 2.0 * 1f64.sin()];
        for (got, want) in out.iter().zip(want) {
            let got: f64 = got.parse().unwrap();
            assert!((got - want).abs() < 1e-5, "{args:?}: {got}, not {want}");
        }
        assert_eq!(out.len(), 2);
    }
}

/// Python's `round(x, n)`: ties to even on the exact value, and an int stays
/// an int.
#[test]
fn round_takes_a_count_of_digits() {
    let out = lines(
        r#"fn r(x: float, n: int) -> float:
    return round(x, n)
let k = round(12345, -2)
print(round(2.567, 2))
print(r(2.675, 2))
print(r(0.125, 2))
print(r(1234.5678, -2))
print(k // 7)
print(round(25, -1))
print(round(7, 2))
print(round(2.5))
"#,
        &[],
    );
    assert_eq!(out, ["2.57", "2.67", "0.12", "1200", "1757", "20", "7", "2"]);
}

/// `x |> f` is `f(x)`. Into a builtin it was a call of the runtime function of
/// that name: `t |> sin` printed the tensor's handle as a number.
#[test]
fn a_pipe_into_a_builtin_is_the_call() {
    let out = lines(
        r#"let t = tensor([0.0, 1.0])
let pairs = tensor([[1.0, 3.0], [2.0, 0.0]])
print((t |> sin) * 2.0)
print(sin(t) * 2.0)
print(t |> cos |> exp)
print(exp(cos(t)))
print(0.5 |> sin)
print(sin(0.5))
print(t |> clamp(0.25, 0.75))
print(pairs |> argmax(dim=1))
print(t |> relu |> sum)
model M:
    mean: Tensor = full([2, 2], 2.0)
    fn forward(self, x: Tensor) -> Tensor:
        return x |> mean
print(M()(ones([1, 2])))
"#,
        &[],
    );
    assert_eq!(out.len(), 10, "{out:?}");
    assert_eq!(out[0], out[1]);
    assert_eq!(out[2], out[3]);
    assert_eq!(out[4], out[5]);
    // A tensor field named like a builtin still multiplies.
    assert_eq!(out[6..], ["tensor([0.25, 0.75])", "tensor([1.0, 0.0])", "1.0", "tensor([[4.0, 4.0]])"]);
}

/// A name the module binds is that binding, which a function does not see; it
/// is not the builtin of the same name.
#[test]
fn a_module_binding_named_like_a_builtin_is_not_replaced_by_it() {
    for call in ["cos(t)", "t |> cos"] {
        let source = format!(
            "let cos = |x: Tensor| x\nfn run() -> float:\n    let t = ones([4])\n    return float(sum({call}))\nprint(run())\n"
        );
        let out = nsl("run", &source, &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{source}");
        assert!(stderr.contains("'cos' is bound at the module's top level"), "{source}: {stderr}");
    }
    // Bound below the function, the name in it is the builtin.
    let out = lines(
        "fn run() -> float:\n    return float(sum(ones([4])))\nlet sum = run()\nprint(sum)\nlet cos = |x: Tensor| x\nprint(cos(ones([1])))\n",
        &[],
    );
    assert_eq!(out, ["4", "tensor([1.0])"]);
}

/// The argument names of `argmax` and `argmin` hold where the operand's type
/// is not known.
#[test]
fn argmax_of_an_untyped_value_takes_its_named_arguments() {
    let out = lines(
        r#"fn f(x):
    print(argmax(x, 0, keepdim=false))
    print(argmax(x, dim=none))
    print(argmax(x))
    print(argmax(x, dim=1, keepdim=true))
    print(argmin(x, keepdim=false, dim=0))
f(tensor([[1.0, 3.0], [2.0, 0.0]]))
"#,
        &[],
    );
    assert_eq!(
        out,
        [
            "tensor([1.0, 0.0])",
            "tensor([1.0, 0.0])",
            "tensor([1.0, 0.0])",
            "tensor([[1.0], [0.0]])",
            "tensor([0.0, 1.0])",
        ]
    );
}

/// Bound to a name, the result is still a tensor: left untyped, `.item()` gave
/// the float's bits, and `print` and `int` the handle.
#[test]
fn argmax_of_an_untyped_value_is_a_tensor() {
    let out = lines(
        r#"fn pick(x):
    let p = argmax(x)
    let q = argmin(x)
    print(int(p.item()))
    print(int(p))
    print(int(q))
    print(p)
    if p == 1:
        print("one")
    let ids = []
    ids.append(int(argmax(x, dim=0).item()))
    print(ids)
    print(["a", "b", "c"][int(p)])
    let r = x |> argmax
    print(r)
pick(tensor([0.0, 9.0, -1.0]))
"#,
        &[],
    );
    assert_eq!(out, ["1", "1", "2", "tensor([1.0])", "one", "[1]", "b", "tensor([1.0])"]);
}

/// A parameter that holds a function is not the builtin of its name, so a
/// `@pure` function calling it is not known to be pure.
#[test]
fn a_function_value_named_like_a_pure_builtin_is_not_pure() {
    for name in ["sin", "floor", "empty", "other"] {
        refused(
            &format!("@pure\nfn f(x: float, {name}: (float) -> float) -> float:\n    return {name}(x)\n"),
            "has effects",
        );
    }
}

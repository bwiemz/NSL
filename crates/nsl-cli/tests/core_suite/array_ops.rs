//! The NumPy / PyTorch operations a training script reaches for: comparisons
//! with broadcasting, `**` `//` `%`, rounding, reductions with `dim` and
//! `keepdim`, and tensor construction. Each value is what PyTorch prints for
//! the same operation (masks are 0/1 floats: NSL has no bool tensor).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn nsl(args: &[&str], source: &str) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let file: PathBuf = dir.path().join("array_ops.nsl");
    std::fs::write(&file, source).unwrap();
    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&file)
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", stdlib)
        .output()
        .expect("spawn nsl")
}

/// `cases` are `line of NSL => what it prints`, run as one program.
#[track_caller]
fn prints(args: &[&str], setup: &str, cases: &[(&str, &str)]) {
    let mut source = format!("{setup}\n");
    let mut expected = String::new();
    for (code, output) in cases {
        source += code;
        source += "\n";
        if !output.is_empty() {
            expected += output;
            expected += "\n";
        }
    }
    let out = nsl(args, &source);
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "failed:\n{source}\n{stderr}\n{stdout}"
    );
    assert_eq!(
        stdout, expected,
        "printed something else; stderr:\n{stderr}"
    );
}

/// Each program must fail under `args` with an error containing the text.
#[track_caller]
fn fails(args: &[&str], setup: &str, cases: &[(&str, &str)]) {
    for (code, message) in cases {
        let source = format!("{setup}\n{code}\n");
        let out = nsl(args, &source);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "accepted:\n{source}");
        assert!(
            stderr.contains(message),
            "expected `{message}` for:\n{source}\ngot:\n{stderr}"
        );
    }
}

const T: &str =
    "let t = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])\nlet u = tensor([1.0, 5.0, 3.0])";

#[test]
fn comparisons_broadcast_to_masks() {
    prints(
        &["run"],
        T,
        &[
            (
                "print(t > 2.0)",
                "tensor([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])",
            ),
            (
                "print(2.0 < t)",
                "tensor([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])",
            ),
            (
                "print(t <= 2)",
                "tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])",
            ),
            (
                "print(t == u)",
                "tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])",
            ),
            (
                "print(t != u)",
                "tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])",
            ),
            (
                "print(u >= t)",
                "tensor([[1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])",
            ),
            // A number is compared at the tensor's precision.
            ("print(tensor([0.1]) == 0.1)", "tensor([1.0])"),
            ("print((t == u).sum())", "3.0"),
            ("if t.sum() > 9.0:\n    print(\"big\")", "big"),
            (
                "let w = tensor(0.0)\nwhile w < 3.0:\n    w = w + 1.0\nprint(w)",
                "3.0",
            ),
        ],
    );
}

#[test]
fn powers_division_and_rounding() {
    prints(
        &["run"],
        T,
        &[
            (
                "print(t ** 2)",
                "tensor([[1.0, 4.0, 9.0], [16.0, 25.0, 36.0]])",
            ),
            (
                "print(t ** u)",
                "tensor([[1.0, 32.0, 27.0], [4.0, 3125.0, 216.0]])",
            ),
            ("print(2 ** u)", "tensor([2.0, 32.0, 8.0])"),
            ("print(t % 4)", "tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 2.0]])"),
            (
                "print(t // 4)",
                "tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])",
            ),
            // `%` takes the divisor's sign, as Python's does.
            ("print(tensor([7.0, -7.0]) % 3.0)", "tensor([1.0, 2.0])"),
            ("print(-7 % tensor([3.0, -3.0]))", "tensor([2.0, -1.0])"),
            ("print(tensor([-7.0, 7.0]) // 2.0)", "tensor([-4.0, 3.0])"),
            (
                "print(12.0 / t)",
                "tensor([[12.0, 6.0, 4.0], [3.0, 2.4, 2.0]])",
            ),
            (
                "print(floor(t / 4.0))",
                "tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])",
            ),
            (
                "print(ceil(t / 4.0))",
                "tensor([[1.0, 1.0, 1.0], [1.0, 2.0, 2.0]])",
            ),
            // Halves go to even.
            (
                "print((t / 4.0).round())",
                "tensor([[0.0, 0.0, 1.0], [1.0, 1.0, 2.0]])",
            ),
            (
                "print(floor(2.7), ceil(2.2), round(2.5), round(3.5))",
                "2 3 2 4",
            ),
            (
                "let c = tensor([5.0, 7.0])\nc %= 3.0\nprint(c)",
                "tensor([2.0, 1.0])",
            ),
            ("c //= 2.0\nprint(c)", "tensor([1.0, 0.0])"),
            (
                "let l = [tensor([5.0, 7.0])]\nl[0] %= 4.0\nprint(l[0])",
                "tensor([1.0, 3.0])",
            ),
        ],
    );
}

#[test]
fn reductions_take_dim_and_keepdim() {
    prints(
        &["run"],
        T,
        &[
            ("print(t.sum(), sum(t))", "21.0 21.0"),
            ("print(t.sum(0))", "tensor([5.0, 7.0, 9.0])"),
            ("print(t.sum(1, true))", "tensor([[6.0], [15.0]])"),
            (
                "print(t.sum(keepdim=true, dim=-1))",
                "tensor([[6.0], [15.0]])",
            ),
            ("print(sum(t, dim=1))", "tensor([6.0, 15.0])"),
            ("print(sum(t, 1, 0))", "tensor([6.0, 15.0])"),
            ("print(t.mean(1))", "tensor([2.0, 5.0])"),
            ("print(mean(t, axis=0))", "tensor([2.5, 3.5, 4.5])"),
            ("print(t.max(), max(t), t.min())", "6.0 6.0 1.0"),
            ("print(t.max(0))", "tensor([4.0, 5.0, 6.0])"),
            ("print(max(t, 1))", "tensor([3.0, 6.0])"),
            (
                "print(t.min(dim=1, keepdim=true))",
                "tensor([[1.0], [4.0]])",
            ),
            ("print(reduce_max(t, 0))", "tensor([4.0, 5.0, 6.0])"),
            ("print(reduce_max(t, 0, 1))", "tensor([[4.0, 5.0, 6.0]])"),
            // `x.argmax()` is over the flattened tensor, as in PyTorch;
            // `argmax(x)` along the last dim, as it always was.
            ("print(t.argmax(), t.argmin())", "5.0 0.0"),
            ("print(t.argmax(1))", "tensor([2.0, 2.0])"),
            ("print(argmax(t))", "tensor([2.0, 2.0])"),
            ("print(t.argmax(0))", "tensor([1.0, 1.0, 1.0])"),
            ("print(argmin(t, dim=0))", "tensor([0.0, 0.0, 0.0])"),
            ("print(max(3, 4), max([1, 5, 2]))", "4 5"),
        ],
    );
}

/// `topk` ranks NaN above every number, as PyTorch does, and takes equal
/// values (both zeros are one) from the lowest index. `max` passes a NaN on,
/// and so does `reduce_max(x, dim)`; the `argmax`es and `reduce_max` with a
/// `keepdim` pass it over. All but `topk` did the same before its kernels
/// were rewritten.
#[test]
fn nans_ties_and_signed_zeros() {
    let setup = "let x = tensor([1.0, 0.0, 2.0, 4.0]) / tensor([1.0, 0.0, 1.0, 1.0])\n\
                 let z = tensor([0.0, 0.0, 0.0]) / tensor([-1.0, 1.0, -1.0])\n\
                 let a = topk(x, 2, 0)\n\
                 let b = topk(tensor([2.0, 5.0, 3.0, 5.0, 5.0]), 3, -1)\n\
                 let c = topk(z, 3, 0)";
    prints(
        &["run"],
        setup,
        &[
            ("print(a[\"values\"])", "tensor([NaN, 4.0])"),
            ("print(a[\"indices\"])", "tensor([1.0, 3.0])"),
            ("print(b[\"indices\"])", "tensor([1.0, 3.0, 4.0])"),
            ("print(c[\"values\"])", "tensor([-0.0, 0.0, -0.0])"),
            ("print(c[\"indices\"])", "tensor([0.0, 1.0, 2.0])"),
            ("print(x.max(), x.min())", "NaN NaN"),
            ("print(x.argmax(), x.argmin())", "3.0 0.0"),
            ("print(argmax(x))", "tensor([3.0])"),
            ("print(reduce_max(x, 0))", "NaN"),
            ("print(reduce_max(x, 0, false))", "4.0"),
            ("print(z.max(), z.min(), z.argmax())", "-0.0 -0.0 0.0"),
            ("print(z.cumsum(0))", "tensor([0.0, 0.0, 0.0])"),
        ],
    );
}

/// Lanes along the last axis are summed several at a time, and a running sum
/// walks the tensor in memory order along either axis.
#[test]
fn sums_over_the_last_axis_and_running_sums() {
    prints(
        &["run"],
        "let m = arange(0.0, 72.0).reshape([8, 9])",
        &[
            (
                "print(m.sum(1))",
                "tensor([36.0, 117.0, 198.0, 279.0, 360.0, 441.0, 522.0, 603.0])",
            ),
            (
                "print(m.mean(-1))",
                "tensor([4.0, 13.0, 22.0, 31.0, 40.0, 49.0, 58.0, 67.0])",
            ),
            (
                "print(m.cumsum(0).max(0))",
                "tensor([252.0, 260.0, 268.0, 276.0, 284.0, 292.0, 300.0, 308.0, 316.0])",
            ),
            (
                "print(m.cumsum(-1).max(1))",
                "tensor([36.0, 117.0, 198.0, 279.0, 360.0, 441.0, 522.0, 603.0])",
            ),
        ],
    );
}

#[test]
fn tensors_are_built_from_numbers_lists_and_templates() {
    prints(
        &["run"],
        "let t = tensor([[1.0, 2.0], [3.0, 4.0]])\nlet row = [1.0, 2.0]\nlet n = 3",
        &[
            ("print(tensor(3.0))", "3.0"),
            ("print(tensor([1, 2, 3]))", "tensor([1.0, 2.0, 3.0])"),
            ("print(tensor([true, false]))", "tensor([1.0, 0.0])"),
            ("print(tensor([n, n * 2]))", "tensor([3.0, 6.0])"),
            (
                "print(tensor([row, [3.0, 4.0]]))",
                "tensor([[1.0, 2.0], [3.0, 4.0]])",
            ),
            (
                "let d: Tensor<[2], f64> = tensor([0.1, 0.2])\nprint(d)",
                "tensor([0.1, 0.2])",
            ),
            ("print(zeros_like(t))", "tensor([[0.0, 0.0], [0.0, 0.0]])"),
            ("print(ones_like(t))", "tensor([[1.0, 1.0], [1.0, 1.0]])"),
            (
                "print(full_like(t, 7.5))",
                "tensor([[7.5, 7.5], [7.5, 7.5]])",
            ),
            (
                "print(full_like(t, fill_value=2))",
                "tensor([[2.0, 2.0], [2.0, 2.0]])",
            ),
            (
                "print(one_hot(tensor([0, 2, 1]), 3))",
                "tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])",
            ),
            (
                "print(eye(2, 3))",
                "tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])",
            ),
            ("print(eye(2))", "tensor([[1.0, 0.0], [0.0, 1.0]])"),
            (
                "print(linspace(0.0, 1.0, 5))",
                "tensor([0.0, 0.25, 0.5, 0.75, 1.0])",
            ),
            (
                "print(linspace(start=-1, end=1, steps=3))",
                "tensor([-1.0, 0.0, 1.0])",
            ),
            ("print(t.T)", "tensor([[1.0, 3.0], [2.0, 4.0]])"),
            ("print((t @ t).T)", "tensor([[7.0, 15.0], [10.0, 22.0]])"),
            ("print(tensor(row).T)", "tensor([1.0, 2.0])"),
        ],
    );
}

#[test]
fn random_draws_follow_the_seed() {
    prints(
        &["run"],
        "manual_seed(3)\nlet a = randint(0, 10, [64])\nlet p = randperm(32)\n\
         manual_seed(3)\nlet b = randint(0, 10, shape=[64])\nlet q = randperm(32)",
        &[
            ("print((a == b).sum(), (p == q).sum())", "64.0 32.0"),
            ("print(a.min() >= 0.0, a.max() <= 9.0)", "1.0 1.0"),
            // A permutation of 0..32: their sum and the sum of squares.
            ("print(p.sum(), (p * p).sum())", "496.0 10416.0"),
            ("print(randint(3, 4, [3]))", "tensor([3.0, 3.0, 3.0])"),
            ("print(randint(1, [2]))", "tensor([0.0, 0.0])"),
        ],
    );
}

/// PyTorch's gradients, under tape AD and `--source-ad` (which hands these
/// blocks to the tape where it has no rule).
#[test]
fn gradients_match_pytorch() {
    let setup = "let x = tensor([[1.0, 5.0, 5.0], [4.0, 2.0, 3.0]])";
    let grad = |expr: &str| format!("let (_, d) = grad(x):\n    {expr}\nprint(d)");
    let cases = [
        // The global maximum shares its gradient among its ties.
        ("x.max()", "tensor([[0.0, 0.5, 0.5], [0.0, 0.0, 0.0]])"),
        // Along a dim it goes to the first.
        (
            "x.max(1).sum()",
            "tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])",
        ),
        (
            "x.min(1).sum()",
            "tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])",
        ),
        (
            "((x > 2.0) * x).sum()",
            "tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])",
        ),
        (
            "(x ** 2).sum()",
            "tensor([[2.0, 10.0, 10.0], [8.0, 4.0, 6.0]])",
        ),
        (
            "(x % 3.0).sum()",
            "tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])",
        ),
        (
            "(x // 2.0 + floor(x) + x.round() + x).sum()",
            "tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])",
        ),
        (
            "(x.T @ tensor([1.0, 2.0]).unsqueeze(1)).sum()",
            "tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])",
        ),
        (
            "(x.sum(0) * tensor([1.0, 2.0, 3.0])).sum()",
            "tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])",
        ),
        (
            "x.sum(dim=1, keepdim=true).sum() + x.sum()",
            "tensor([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]])",
        ),
    ];
    for args in [&["run"][..], &["run", "--source-ad"][..]] {
        for (expr, expected) in &cases {
            prints(args, setup, &[(&grad(expr), expected)]);
        }
    }
}

/// The reduction that saves positions, on the dtypes whose own `max` kernels
/// do not take them: its backward used to assert on an f64 buffer.
#[test]
fn half_precision_max_along_a_dim_passes_its_gradient() {
    let setup = "let x = tensor([[1.0, 5.0, 5.0], [4.0, 2.0, 3.0]])";
    for dtype in ["bf16", "fp16"] {
        let grad = format!(
            "let (_, d) = grad(x):\n    let h = x.to({dtype})\n    \
             sum((h.max(1) - h.min(1)).to(f32))\nprint(d)"
        );
        let expected = "tensor([[-1.0, 1.0, 0.0], [1.0, -1.0, 0.0]])";
        prints(&["run"], setup, &[(&grad, expected)]);
    }
}

/// A number from outside the block, however it is written, used to stop
/// `--source-ad` with a verifier error or an invalid tensor handle.
#[test]
fn gradients_use_numbers_from_outside_the_block() {
    let setup = "let x = tensor([[1.0, 5.0, 5.0], [4.0, 2.0, 3.0]])\n\
                 let s = 2.0\nlet k = 3\nlet z = 0.0\nlet n = 6\nlet off = false";
    let grad = |expr: &str| format!("let (_, d) = grad(x):\n    {expr}\nprint(d)");
    let twos = "tensor([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]])";
    let threes = "tensor([[3.0, 3.0, 3.0], [3.0, 3.0, 3.0]])";
    let cases = [
        ("sum(x * (s))", twos),
        ("sum((s) * x)", twos),
        ("let a = s\n    sum(x * a)", twos),
        ("sum(x * float(k))", threes),
        // Numbers that reach something other than arithmetic.
        ("let y = x\n    if k > 0:\n        y = x * s\n    sum(y)", twos),
        ("sum(x * cos(z) * 2.0)", twos),
        (
            "sum(x.reshape([6]) * arange(n))",
            "tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])",
        ),
        ("sum(dropout(x, 0.5, off) * 2.0)", twos),
    ];
    for args in [&["run"][..], &["run", "--source-ad"][..]] {
        for (expr, expected) in &cases {
            prints(args, setup, &[(&grad(expr), expected)]);
        }
    }
}

#[test]
fn a_scalar_tensor_reduces_over_its_only_dim() {
    prints(
        &["run"],
        T,
        &[
            ("print(sum(sum(t), -1, 0))", "21.0"),
            ("print(sum(t).sum(0), t.sum().mean(-1))", "21.0 21.0"),
        ],
    );
}

#[test]
fn unsupported_calls_are_refused_by_check() {
    fails(
        &["check"],
        T,
        &[
            ("print(t.sum(0.5))", "the sum dim must be an int"),
            ("print(t.sum(axes=0))", "`sum` has no parameter `axes`"),
            ("print(t.sum(0, dim=1))", "`dim` is given twice"),
            ("print(max(t, t))", "the dim must be an int, not a tensor"),
            ("print(t == tensor([1.0, 2.0]))", "shape mismatch"),
            ("print(t > \"a\")", "`>` cannot compare tensors"),
            ("print(t ** tensor([1.0, 2.0]))", "shape mismatch"),
            ("print(tensor([[1.0], [1.0, 2.0]]))", "ragged"),
            ("print(tensor(t))", "use `x.clone()`"),
            ("print(tensor(\"ab\"))", "takes numbers or nested lists"),
            ("print(tensor([1.0], dtype=2))", "takes no `dtype`"),
            ("print(linspace(0.0, 1.0))", "`linspace` needs `steps`"),
            (
                "print(randint(0, 10))",
                "`randint` takes its shape as a list of ints",
            ),
            (
                "print(randint(0.5, 2, [2]))",
                "a randint bound must be an int",
            ),
            ("print(ones_like(3.0))", "`ones_like` takes a tensor"),
            // The reduced shapes are known, so a wrong annotation is caught.
            ("let a: Tensor<[2]> = t.sum(0)", "Tensor"),
        ],
    );
}

#[test]
fn bad_values_stop_the_program() {
    fails(
        &["run"],
        T,
        &[
            ("print(t.sum(2))", "dim 2 is out of range"),
            ("print(t.max(-3))", "dim -3 is out of range"),
            (
                "print(one_hot(tensor([0, 5]), 3))",
                "5 is not a class index below 3",
            ),
            (
                "print(one_hot(tensor([0.5]), 3))",
                "0.5 is not a class index",
            ),
            (
                "print(randint(5, 5, [2]))",
                "low (5) must be less than high (5)",
            ),
            ("print(eye(-1))", "must not be negative"),
            ("print(zeros([0]).max())", "max of an empty tensor"),
            ("print(zeros([2, 2, 2]).T)", "`.T` transposes a matrix"),
            (
                "let a = [1.0]\nlet b = [2.0, 3.0]\nprint(tensor([a, b]))",
                "ragged",
            ),
            (
                "print(tensor([1, 2]) % tensor([1.0, 2.0, 3.0]))",
                "mismatch",
            ),
            ("print(randint(0, 9, [-1]))", "cannot be negative"),
            ("print(eye(4294967296, 4294967296))", "is too large"),
            (
                "print(linspace(0.0, 1.0, 4611686018427387904))",
                "is too large",
            ),
            (
                "print(one_hot(tensor([0]), 9223372036854775807))",
                "is too large",
            ),
            // Countable in bytes but beyond any address space. A smaller size
            // can be granted lazily (macOS does), and the program then runs.
            ("print(eye(1000000000))", "out of memory"),
        ],
    );
}

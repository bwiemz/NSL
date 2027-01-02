//! Scalar `//` and `%` give Python's values, and an integer divisor of zero
//! is reported.
//!
//! Floats used `floor(a / b)` and `a - floor(a / b) * b`, which is wrong
//! whenever the quotient rounds: `1.0 // 0.1` gave 10 (Python 9.0),
//! `1.0 % 0.1` gave 0 (0.09999999999999995), `1e17 % 3.0` gave 0 (1.0) and
//! `5.0 % inf` gave NaN (5.0). `1 // 0` died with "Illegal instruction" and
//! no message, and `INT_MIN % -1` with a floating point exception.

use std::path::PathBuf;
use std::process::{Command, Output};

fn workspace_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn run(source: &str) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prog.nsl");
    std::fs::write(&path, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .current_dir(dir.path())
        .arg("run")
        .arg(&path)
        .args(["--target", "cpu"])
        .output()
        .unwrap()
}

fn stdout_lines(out: &Output) -> Vec<String> {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "run failed:\n{stderr}");
    String::from_utf8_lossy(&out.stdout).lines().map(|l| l.trim().to_string()).collect()
}

/// A float as NSL source.
fn literal(v: f64) -> String {
    match v {
        f64::INFINITY => "(1.0 / 0.0)".into(),
        f64::NEG_INFINITY => "(-1.0 / 0.0)".into(),
        _ => format!("({v:?})").replace("e", ".0e").replace(".0.0e", ".0e"),
    }
}

/// `(x, y, x // y, x % y)` as CPython 3 computes them.
const FLOATS: &[(f64, f64, f64, f64)] = &[
    (1.0, 0.1, 9.0, 0.09999999999999995),
    (1.0, -0.1, -10.0, -5.551115123125783e-17),
    (-1.0, 0.1, -10.0, 5.551115123125783e-17),
    (10.0, 0.1, 99.0, 0.09999999999999945),
    (100.0, 0.3, 333.0, 0.1000000000000037),
    (1e17, 3.0, 3.3333333333333332e+16, 1.0),
    (-1e17, 3.0, -3.3333333333333332e+16, 2.0),
    (5.0, f64::INFINITY, 0.0, 5.0),
    (-5.0, f64::INFINITY, -1.0, f64::INFINITY),
    (5.0, f64::NEG_INFINITY, -1.0, f64::NEG_INFINITY),
    (-5.0, f64::NEG_INFINITY, 0.0, -5.0),
    (0.0, 3.0, 0.0, 0.0),
    (-0.0, 3.0, -0.0, 0.0),
    (0.0, -3.0, -0.0, -0.0),
    (6.0, -3.0, -2.0, -0.0),
    (-6.0, 3.0, -2.0, 0.0),
    (7.5, 2.0, 3.0, 1.5),
    (-7.5, 2.0, -4.0, 0.5),
    (7.5, -2.0, -4.0, -0.5),
    (-7.5, -2.0, 3.0, -1.5),
    (-1.0, 1e-20, -1e+20, 3.2714542095686434e-21),
    (1e300, 1e-300, f64::INFINITY, 4.891554850853602e-301),
    (-0.5, 1.0, -1.0, 0.5),
    (0.5, -1.0, -1.0, -0.5),
    (5.3, 1.7, 3.0, 0.19999999999999996),
    // A zero divisor keeps the IEEE answers it had.
    (1.0, 0.0, f64::INFINITY, f64::NAN),
    (-1.0, 0.0, f64::NEG_INFINITY, f64::NAN),
];

/// Every bit matters, the sign of a zero included (`1.0 / x` shows it).
fn assert_same(got: &str, want: f64, what: &str) {
    let got: f64 = got.parse().unwrap_or_else(|_| panic!("{what}: not a number: {got}"));
    assert!(
        got == want || (got.is_nan() && want.is_nan()),
        "{what}: got {got:e}, Python gives {want:e}"
    );
}

#[test]
fn float_floor_division_and_modulo_match_python() {
    // Through a function, so that nothing is folded.
    let mut src = String::from(
        "fn show(x: float, y: float):\n    let q = x // y\n    let r = x % y\n    print(q)\n    print(r)\n    print(1.0 / q)\n    print(1.0 / r)\n",
    );
    for (x, y, _, _) in FLOATS {
        src.push_str(&format!("show({}, {})\n", literal(*x), literal(*y)));
    }
    let lines = stdout_lines(&run(&src));
    assert_eq!(lines.len(), 4 * FLOATS.len());
    for ((x, y, q, r), got) in FLOATS.iter().zip(lines.chunks(4)) {
        assert_same(&got[0], *q, &format!("{x:?} // {y:?}"));
        assert_same(&got[1], *r, &format!("{x:?} % {y:?}"));
        assert_same(&got[2], 1.0 / q, &format!("sign of {x:?} // {y:?}"));
        assert_same(&got[3], 1.0 / r, &format!("sign of {x:?} % {y:?}"));
    }
}

/// The same operators in compound form, on list elements and fields, and
/// with one int operand.
#[test]
fn compound_and_mixed_operands_use_the_same_rule() {
    let out = run(r#"model M:
    x: float = 1.0
    fn step(self):
        self.x %= 0.1
        print(self.x)
let m = M()
m.step()
let a = 1.0
a //= 0.1
print(a)
let xs = [1.0, 10.0]
xs[0] %= 0.1
xs[1] //= 0.1
print(xs[0])
print(xs[1])
let ns = [-7, 7]
ns[0] //= 2
ns[1] %= -2
print(ns[0])
print(ns[1])
print(7 // 2.0)
print(-7 % 2.5)
print(1.0 // 0.1)
"#);
    let lines = stdout_lines(&out);
    let want = [0.09999999999999995, 9.0, 0.09999999999999995, 99.0, -4.0, -1.0, 3.0, 0.5, 9.0];
    assert_eq!(lines.len(), want.len(), "{lines:?}");
    for (i, (got, want)) in lines.iter().zip(want).enumerate() {
        assert_same(got, want, &format!("line {i}"));
    }
}

/// `int // int` and `int % int`: Python's rounding and signs, wrapping at the
/// one overflow (`INT_MIN // -1`) as NumPy and PyTorch do. Divisors both
/// constant and computed.
#[test]
fn int_floor_division_and_modulo_cover_the_edges() {
    let values = [i64::MIN, i64::MIN + 1, -8, -7, -1, 0, 1, 3, 7, i64::MAX];
    let divisors = [i64::MIN, -7, -3, -2, -1, 1, 2, 3, 7, i64::MAX];
    let lit = |v: i64| {
        if v == i64::MIN {
            "(-9223372036854775807 - 1)".to_string()
        } else {
            format!("({v})")
        }
    };
    let mut src = String::from(
        "fn show(x: int, y: int):\n    print(x // y)\n    print(x % y)\n",
    );
    let mut want = Vec::new();
    for a in values {
        for b in divisors {
            src.push_str(&format!("show({}, {})\n", lit(a), lit(b)));
            // A literal divisor takes its own path in the compiler.
            src.push_str(&format!("print({} // {})\nprint({} % {})\n", lit(a), lit(b), lit(a), lit(b)));
            let (a, b) = (i128::from(a), i128::from(b));
            let (mut q, mut r) = (a / b, a % b);
            if r != 0 && (r < 0) != (b < 0) {
                q -= 1;
                r += b;
            }
            for _ in 0..2 {
                want.push((q as i64).to_string());
                want.push((r as i64).to_string());
            }
        }
    }
    assert_eq!(stdout_lines(&run(&src)), want);
}

#[test]
fn integer_division_by_zero_is_reported() {
    for (body, op) in [
        ("let z = len([])\nprint(1 // z)\n", "//"),
        ("let z = len([])\nprint(1 % z)\n", "%"),
        ("let z = len([])\nprint(1 / z)\n", "/"),
        ("print(1 // 0)\n", "//"),
        ("print(1 % 0)\n", "%"),
        ("let xs = [7]\nxs[0] //= 0\n", "//"),
        ("let n = 7\nn %= len([])\nprint(n)\n", "%"),
    ] {
        let out = run(&format!("print(\"before\")\n{body}print(\"unreachable\")\n"));
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{body} succeeded:\n{stdout}");
        assert_eq!(stdout.trim(), "before", "{body}");
        assert!(
            stderr.contains(&format!("integer `{op}` by zero")),
            "{body}: no message:\n{stderr}"
        );
    }
}

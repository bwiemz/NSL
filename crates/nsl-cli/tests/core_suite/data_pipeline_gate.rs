//! An ordinary training script's data path: a numeric CSV loaded as a 2-D
//! tensor, `TensorLoader` mini-batches over `(x, y)`, f-string format specs,
//! printing large and f32 tensors, and imports of names that do not exist.
//!
//! The pinned losses are PyTorch 2.x CPU's for the same data, initial weights,
//! batches and SGD steps (the data and weights are the formulas below).

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// A fresh directory holding `files`, removed when dropped.
struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str, files: &[(&str, &str)]) -> Dir {
        let dir = std::env::temp_dir().join(format!("nsl_datapipe_{}_{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, text) in files {
            std::fs::write(dir.join(name), text).unwrap();
        }
        Dir(dir)
    }

    /// Write `src` as `prog.nsl` here and run `nsl <command>` on it:
    /// whether it succeeded, its stdout and its stderr.
    fn nsl(&self, command: &str, src: &str) -> (bool, String, String) {
        std::fs::write(self.0.join("prog.nsl"), src).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
            .args([command, "prog.nsl"])
            .current_dir(&self.0)
            .env("NSL_STDLIB_PATH", repo_root().join("stdlib"))
            .output()
            .expect("spawn nsl");
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    /// The stdout lines of a program that must run with `name` set to `value`.
    fn run_with_env(&self, src: &str, name: &str, value: &str) -> Vec<String> {
        std::fs::write(self.0.join("prog.nsl"), src).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
            .args(["run", "prog.nsl"])
            .current_dir(&self.0)
            .env("NSL_STDLIB_PATH", repo_root().join("stdlib"))
            .env(name, value)
            .output()
            .expect("spawn nsl");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).lines().map(str::to_string).collect()
    }

    /// The stdout lines of a program that must run.
    fn run(&self, src: &str) -> Vec<String> {
        let (ok, stdout, stderr) = self.nsl("run", src);
        assert!(ok, "the program failed:\n{stderr}\n{stdout}");
        stdout.lines().map(str::to_string).collect()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// The numbers of a printed tensor or list.
fn numbers(line: &str) -> Vec<f64> {
    line.trim_start_matches("tensor(")
        .split(|c: char| matches!(c, '[' | ']' | ',' | ' ' | ')'))
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap_or_else(|_| panic!("not a number list: {line}")))
        .collect()
}

fn rows_csv(header: Option<&str>, rows: usize, cols: usize, value: impl Fn(usize, usize) -> f64) -> String {
    let mut text = header.map(|h| format!("{h}\n")).unwrap_or_default();
    for i in 0..rows {
        let row: Vec<String> = (0..cols).map(|j| format!("{:.6}", value(i, j))).collect();
        text.push_str(&row.join(","));
        text.push('\n');
    }
    text
}

/// 48 rows of 3 features and a target, and the initial weights of a 3-4-1 MLP.
fn regression_files(tag: &str) -> Dir {
    let feature = |i: usize, j: usize| (0.37 * (i * (j + 1)) as f64).sin();
    let target = |i: usize| {
        0.5 * (0.37 * i as f64).sin() - (0.74 * i as f64).sin() + 0.25 * (1.11 * i as f64).sin()
    };
    let data = rows_csv(Some("a,b,c,y"), 48, 4, |i, j| {
        if j < 3 { feature(i, j) } else { target(i) }
    });
    let w1 = rows_csv(None, 3, 4, |i, j| (1.3 * (i * 4 + j) as f64 + 0.2).cos() * 0.6);
    let w2 = rows_csv(None, 4, 1, |i, _| (0.9 * i as f64 + 0.5).cos() * 0.5);
    Dir::new(tag, &[("data.csv", &data), ("w1.csv", &w1), ("w2.csv", &w2)])
}

const MLP: &str = r#"
from nsl.nn.losses import mse_loss

model Net:
    w1: Tensor = load_csv_tensor("w1.csv", has_header=false)
    b1: Tensor = zeros([4]).to(f32)
    w2: Tensor = load_csv_tensor("w2.csv", has_header=false)
    b2: Tensor = zeros([1]).to(f32)

    fn forward(self, x: Tensor) -> Tensor:
        let h = relu(bias_add(x @ self.w1, self.b1))
        return bias_add(h @ self.w2, self.b2)

let data = load_csv_tensor("data.csv")
let x = data[:, 0:3]
let y = data[:, 3:4]
let m = Net()
"#;

const PYTORCH: [&str; 4] = [
    "epoch 0 loss 1.2076",
    "epoch 1 loss 1.1232",
    "epoch 2 loss 1.0774",
    "final 0.6589",
];

#[test]
fn a_train_block_over_a_tensor_loader_matches_pytorch() {
    let dir = regression_files("train");
    // 48 rows in batches of 20: the last batch of each epoch has 8.
    let src = format!(
        "{MLP}
train(model = m, epochs = 3):
    data:
        let loader = TensorLoader(x, y, batch_size=20)
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = mse_loss(m.forward(batch.x), batch.y)
    callbacks:
        on_epoch(epoch, loss):
            print(f\"epoch {{epoch}} loss {{loss:.4f}}\")

print(f\"final {{mse_loss(m.forward(x), y):.4f}}\")
"
    );
    assert_eq!(dir.run(&src), PYTORCH);
}

#[test]
fn a_loader_made_before_the_train_block_trains_it_too() {
    let dir = regression_files("outer");
    let src = format!(
        "{MLP}
let loader = TensorLoader(x, y, batch_size=20)
train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = mse_loss(m.forward(batch[\"x\"]), batch[\"y\"])
    callbacks:
        on_epoch(epoch, loss):
            print(f\"epoch {{epoch}} loss {{loss:.4f}}\")

print(f\"final {{mse_loss(m.forward(x), y):.4f}}\")
"
    );
    assert_eq!(dir.run(&src), PYTORCH);
}

#[test]
fn gradients_through_loader_batches_are_the_analytic_ones() {
    let dir = regression_files("grad");
    // d/dw mean((x @ w)^2) = 2 x^T (x @ w) / (rows * cols), on views (no
    // shuffle) and on gathered copies (shuffle).
    let src = r#"
let data = load_csv_tensor("data.csv")
let w = load_csv_tensor("w1.csv", has_header=false)
fn check(x: Tensor, w: Tensor, g: Tensor):
    let ref = x.transpose(0, 1) @ (x @ w) * (2.0 / float(x.shape[0] * 4))
    let diff = g - ref
    print(f"{mean(diff * diff):.3e} {mean(g * g):.3e}")

let plain = TensorLoader(data[:, 0:3], batch_size=20)
let shuffled = TensorLoader(data[:, 0:3], batch_size=20, shuffle=true, seed=1)
for batch in plain:
    let (loss, g) = grad(w):
        let d = batch.x @ w
        mean(d * d)
    check(batch.x, w, g)
for batch in shuffled:
    let (loss, g) = grad(w):
        let d = batch.x @ w
        mean(d * d)
    check(batch.x, w, g)
"#;
    let lines = dir.run(src);
    assert_eq!(lines.len(), 6, "{lines:?}");
    for line in &lines {
        let parts: Vec<f64> = line.split(' ').map(|s| s.parse().unwrap()).collect();
        assert!(parts[0] < 1e-12, "gradient differs from 2x^Txw/n: {line}");
        assert!(parts[1] > 1e-3, "gradient is zero: {line}");
    }
}

#[test]
fn shuffling_is_seeded_and_keeps_rows_with_their_targets() {
    let dir = Dir::new("shuffle", &[]);
    let src = r#"
let x = arange(0, 10).reshape([10, 1])
let y = x * 10.0
let loader = TensorLoader(x, y, batch_size=3, shuffle=true, seed=7)
for epoch in range(3):
    print("epoch")
    for batch in loader:
        print(batch.x.reshape([batch.x.shape[0]]))
        let off = batch.y - batch.x * 10.0
        print(mean(off * off))
"#;
    let lines = dir.run(src);
    let epochs: Vec<Vec<f64>> = lines
        .split(|l| l == "epoch")
        .skip(1)
        .map(|epoch| {
            // Batches alternate with the row/target mismatch, which is zero.
            assert!(epoch.iter().skip(1).step_by(2).all(|l| l == "0.0"), "{epoch:?}");
            epoch.iter().step_by(2).flat_map(|l| numbers(l)).collect()
        })
        .collect();
    assert_eq!(epochs.len(), 3, "{lines:?}");
    let in_order: Vec<f64> = (0..10).map(f64::from).collect();
    for epoch in &epochs {
        let mut sorted = epoch.clone();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(sorted, in_order, "each row once per epoch");
        assert_ne!(epoch, &in_order);
    }
    assert_ne!(epochs[0], epochs[1], "each epoch has its own order");
    assert_eq!(dir.run(src), lines, "the seed reproduces the run");
}

#[test]
fn len_counts_batches_and_drop_last_drops_the_short_one() {
    let dir = Dir::new("droplast", &[]);
    let lines = dir.run(
        r#"
fn run_epoch():
    let x = ones([10, 2])
    let all = TensorLoader(x, batch_size=4)
    let full_only = TensorLoader(x, batch_size=4, drop_last=true)
    print(len(all), len(full_only))
    for batch in all:
        print(batch.x.shape)
    print("-")
    for batch in full_only:
        print(batch.x.shape)

run_epoch()
"#,
    );
    assert_eq!(lines, ["3 2", "[4, 2]", "[4, 2]", "[2, 2]", "-", "[4, 2]", "[4, 2]"]);
}

#[test]
fn a_loader_that_cannot_work_is_refused_by_name() {
    let dir = Dir::new("refused", &[]);
    let loader = "let l = TensorLoader(ones([4, 2]), batch_size=2)\n";
    let cases: &[(String, &str)] = &[
        (
            "let l = TensorLoader(ones([4, 2]), zeros([3]), batch_size=2)\n".into(),
            "`x` has 4 rows but `y` has 3",
        ),
        ("let l = TensorLoader(ones([4, 2]))\n".into(), "needs `batch_size=`"),
        (
            "let l = TensorLoader(ones([4, 2]), batch_size=0)\n".into(),
            "`batch_size` takes a positive integer",
        ),
        (
            "let l = TensorLoader(ones([4, 2]), batch_size=2, num_workers=4)\n".into(),
            "unknown keyword argument 'num_workers'",
        ),
        (
            "let l = TensorLoader(ones([4, 2]), batch_size=8, drop_last=true)\n".into(),
            "leaves no batch of 8 in 4 rows",
        ),
        (
            "let l = TensorLoader(sum(ones([4])), batch_size=2)\n".into(),
            "`x` is a scalar",
        ),
        (
            "for i in range(2):\n    let l = TensorLoader(ones([4, 2]), batch_size=2)\n".into(),
            "straight-line function scope",
        ),
        (
            "let ls = [TensorLoader(ones([4, 2]), batch_size=2)]\n".into(),
            "a data loader cannot be stored in a value",
        ),
        (
            "let d = {\"a\": DataLoader(arange(0, 40), batch_size=2, seq_len=4)}\n".into(),
            "a data loader cannot be stored in a value",
        ),
        (
            "print(TensorLoader(ones([4, 2]), batch_size=2).x)\n".into(),
            "a data loader cannot be stored in a value",
        ),
        (format!("{loader}print(l)\n"), "a data loader cannot be printed"),
        (format!("{loader}print(f\"{{l}}\")\n"), "a data loader cannot be formatted"),
        (format!("{loader}let b = l[0]\n"), "a data loader cannot be indexed"),
        (format!("{loader}let ls = [l]\n"), "`l` is a data loader"),
        (format!("{loader}let t = (l, 1)\n"), "`l` is a data loader"),
        (
            "fn f():\n    let l = TensorLoader(ones([4, 2]), batch_size=2)\n    \
             let g = |a: int| len(l) + a\n    print(g(1))\nf()\n"
                .into(),
            "a lambda cannot capture the data loader `l`",
        ),
    ];
    for (src, expected) in cases {
        let (ok, stdout, stderr) = dir.nsl("run", src);
        assert!(!ok, "{src}accepted:\n{stdout}");
        assert!(stderr.contains(expected), "{src}expected `{expected}`:\n{stderr}");
    }
}

/// Each `for` over a TensorLoader starts at its first batch and has its own
/// place: loops nest, `break` leaves nothing behind, and a loop in a callback
/// or after the train block sees every row without moving the train block's
/// epoch.
#[test]
fn for_loops_over_a_tensor_loader_are_independent() {
    let dir = Dir::new("loops", &[]);
    let lines = dir.run(
        r#"
let l = TensorLoader(arange(0, 4), batch_size=2)
for a in l:
    for b in l:
        print(a.x[0].item(), b.x[0].item())
    for b in l:
        break
for l in l:
    print(l.x.shape)
"#,
    );
    assert_eq!(lines, ["0 0", "0 2", "2 0", "2 2", "[2]", "[2]"]);

    // The loss trace of a run whose callbacks and epilogue loop over the
    // training loader equals that of a run that does not.
    let program = |callbacks: &str, after: &str| {
        format!(
            r#"
model M:
    w: Tensor = zeros([2, 1])
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let x = arange(0, 16).reshape([8, 2]) * 0.1
let y = arange(0, 8).reshape([8, 1]) * 0.1
let train_set = TensorLoader(x, y, batch_size=2, shuffle=true, seed=5)
let m = M()
train(model = m, epochs = 2):
    optimizer: SGD(lr = 0.05)
    step(batch):
        let loss = mean((m.forward(batch.x) - batch.y) * (m.forward(batch.x) - batch.y))
    callbacks:
        on_step(step, loss):
            print(f"step {{step}} {{loss:.6f}}")
{callbacks}
{after}
"#
        )
    };
    let dir = Dir::new("loops_train", &[]);
    let plain = dir.run(&program("", ""));
    assert_eq!(plain.len(), 8, "{plain:?}");

    let rows = r#"
            let seen = 0.0
            let n = 0
            while true:
                n = n + 1
                if n > 2:
                    break
            for j in range(3):
                break
            for i in range(2):
                for b in train_set:
                    seen = seen + sum(b.x).item()
                    break
            for b in train_set:
                seen = seen + 1.0
            print("seen", seen > 0.0)
        on_epoch(epoch, loss):
            let total = 0.0
            for b in train_set:
                total = total + sum(b.x).item()
            print(f"epoch total {total:.1f}")"#;
    let after = r#"
let total = 0.0
for b in train_set:
    total = total + sum(b.x).item()
print(f"after {total:.1f}")"#;
    let looped = dir.run(&program(rows, after));
    let steps: Vec<&String> = looped.iter().filter(|l| l.starts_with("step")).collect();
    assert_eq!(steps, plain.iter().collect::<Vec<_>>(), "{looped:?}");
    assert_eq!(looped.iter().filter(|l| *l == "seen true").count(), 8, "{looped:?}");
    // sum(0..16) * 0.1
    assert_eq!(looped.iter().filter(|l| *l == "epoch total 12.0").count(), 2, "{looped:?}");
    assert_eq!(looped.last().unwrap(), "after 12.0");
}

/// A token DataLoader has one stream. A second loop over it while one is
/// reading used to run for ever; after a train block it ran zero times.
#[test]
fn a_token_loader_being_read_cannot_be_read_again() {
    let dir = Dir::new("tokenloops", &[]);
    let lines = dir.run(
        r#"
let l = DataLoader(arange(0, 40), batch_size=2, seq_len=4)
for i in range(2):
    for b in l:
        break
let n = 0
for b in l:
    n += 1
print(n, len(l))

model M:
    w: Tensor = ones([4, 1])

let m = M()
train(model = m, epochs = 2):
    optimizer: SGD(lr = 0.0001)
    step(batch):
        let loss = mean(m.w)
let after = 0
for b in l:
    after += 1
print(after)
"#,
    );
    assert_eq!(lines, ["5 5", "5"]);

    let loader = "let l = DataLoader(arange(0, 40), batch_size=2, seq_len=4)\n";
    let nested = format!("{loader}for a in l:\n    for b in l:\n        print(1)\n");
    let callback = format!(
        "{loader}
model M:
    w: Tensor = ones([4, 1])

let m = M()
train(model = m, epochs = 1):
    optimizer: SGD(lr = 0.0001)
    step(batch):
        let loss = mean(m.w)
    callbacks:
        on_step(step, loss):
            for b in l:
                print(1)
"
    );
    for src in [nested, callback] {
        let (ok, stdout, stderr) = dir.nsl("run", &src);
        assert!(!ok, "{src}ran:\n{stdout}");
        assert!(stderr.contains("this DataLoader is already being read"), "{src}{stderr}");
    }

    // A loader made in a callback would be made again every step.
    let made = "\
model M:
    w: Tensor = ones([2, 1])

let m = M()
train(model = m, epochs = 1):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = mean(m.w)
    callbacks:
        on_step(step, loss):
            let l = TensorLoader(ones([4, 2]), batch_size=2)
";
    let (ok, _, stderr) = dir.nsl("run", made);
    assert!(!ok);
    assert!(stderr.contains("straight-line function scope"), "{stderr}");
}

/// Nothing a loop over batches binds outlives the run: `let bx = batch.x`
/// (and `let v = d.x` on any dict) used to keep one copy per iteration.
#[test]
fn a_batch_entry_bound_in_a_loop_is_freed() {
    let dir = Dir::new("leak", &[]);
    for read in ["b.x", "b[\"x\"]"] {
        let src = format!(
            r#"
let x = ones([8, 2])
let l = TensorLoader(x, batch_size=4)
let d = {{"x": x}}
for i in range(5):
    for b in l:
        let bx = {read}
        print(sum(bx))
    let v = d.x
    print(sum(v))
"#
        );
        std::fs::write(dir.0.join("prog.nsl"), &src).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
            .args(["run", "prog.nsl"])
            .current_dir(&dir.0)
            .env("NSL_STDLIB_PATH", repo_root().join("stdlib"))
            .env("NSL_DEBUG_MEM_TRACE", "1")
            .output()
            .expect("spawn nsl");
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        let made = log.lines().filter(|l| l.contains("[tensor-trace] new ")).count();
        // A free of a tensor with one reference left destroys it.
        let destroyed = log
            .lines()
            .filter(|l| l.contains("[tensor-trace] free ") && l.contains(" rc_pre=1 "))
            .count();
        assert!(made > 20, "no trace: {made}");
        assert_eq!(made, destroyed, "{read}: tensors left alive");
    }
}

#[test]
fn a_train_block_with_two_loaders_in_scope_is_refused() {
    let dir = Dir::new("twoloaders", &[]);
    let src = r#"
model M:
    w: Tensor = ones([2, 1])
    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let valid = TensorLoader(ones([4, 2]), ones([4, 1]), batch_size=2)
let other = TensorLoader(ones([4, 2]), ones([4, 1]), batch_size=2)
let m = M()
train(model = m, epochs = 1):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = mean(m.forward(batch.x) - batch.y)
"#;
    let (ok, _, stderr) = dir.nsl("run", src);
    assert!(!ok);
    assert!(stderr.contains("the last of the 2 data loaders in scope"), "{stderr}");
}

#[test]
fn a_numeric_csv_loads_as_an_f32_matrix() {
    let dir = Dir::new(
        "csv",
        &[
            ("header.csv", "a,b\n1,2.5\n-3,4e2\n"),
            ("plain.csv", "1,2.5\r\n-3,4e2\r\n\r\n"),
            ("ragged.csv", "a,b\n1,2\n3\n"),
            ("text.csv", "a,b\n1,x\n"),
            ("columns.csv", "0,1,2\n4,5,6\n"),
        ],
    );
    let lines = dir.run(
        r#"
for name in ["header.csv", "plain.csv"]:
    let t = load_csv_tensor(name)
    print(t.shape)
    print(t)
print(load_csv_tensor("columns.csv", has_header=true))
"#,
    );
    let matrix = "tensor([[1.0, 2.5], [-3.0, 400.0]])";
    assert_eq!(lines, ["[2, 2]", matrix, "[2, 2]", matrix, "tensor([[4.0, 5.0, 6.0]])"]);

    for (call, expected) in [
        ("\"ragged.csv\"", "line 3 has 1 field(s), but line 2 has 2"),
        ("\"text.csv\"", "line 2, column 2: `x` is not a number"),
        ("\"columns.csv\"", "looks like column numbers"),
        ("\"header.csv\", has_header=false", "line 1, column 1: `a` is not a number"),
        ("\"absent.csv\"", "'absent.csv': cannot read it"),
    ] {
        let (ok, _, stderr) = dir.nsl("run", &format!("let t = load_csv_tensor({call})\n"));
        assert!(!ok, "{call} accepted");
        assert!(stderr.contains(expected), "{call}: expected `{expected}`:\n{stderr}");
    }
}

#[test]
fn large_tensors_print_head_and_tail_and_f32_prints_as_f32() {
    let dir = Dir::new("print", &[]);
    let lines = dir.run(
        r#"
print(arange(0, 2000))
print(zeros([1000, 1000]))
let a = full([2], 0.1)
print(a)
print(f"{a}")
"#,
    );
    let row = "[0.0, 0.0, 0.0, ..., 0.0, 0.0, 0.0]";
    assert_eq!(
        lines,
        [
            "tensor([0.0, 1.0, 2.0, ..., 1997.0, 1998.0, 1999.0])".to_string(),
            format!("tensor([{row}, {row}, {row}, ..., {row}, {row}, {row}])"),
            "tensor([0.1, 0.1])".to_string(),
            "tensor([0.1, 0.1])".to_string(),
        ]
    );
    // The limit can be raised to print every element.
    let whole = dir.run_with_env("print(arange(0, 2000))\n", "NSL_PRINT_THRESHOLD", "100000");
    assert_eq!(numbers(&whole[0]).len(), 2000);
}

#[test]
fn f_string_format_specs_format_as_python_does() {
    let dir = Dir::new("fspec", &[]);
    let lines = dir.run(
        r#"
let loss = 0.123456
let n = 3
print(f"{loss:.4f}|{1234567.891:,.2f}|{0.000123456:.3e}|{n:05d}")
print(f"{-2.5:+08.2f}|{0.5:.1%}|{0.0000001:g}")
print(f"{'ab':>4}|{'ab':*^6}|{42:<6}|")
let t = full([1], 2.0 / 3.0)
print(f"{t:.3f} {sum(t):.2f} {t[0]:8.4f}|")
let xs = [10, 20, 30]
let d = {"k": 2}
print(f"{xs[1:3]} {d['k']:03} {n }")
"#,
    );
    assert_eq!(
        lines,
        [
            "0.1235|1,234,567.89|1.235e-04|00003",
            "-0002.50|50.0%|1e-07",
            "  ab|**ab**|42    |",
            "0.667 0.67   0.6667|",
            "[20, 30] 002 3",
        ]
    );
}

#[test]
fn a_tensor_of_several_elements_has_no_single_value_to_format() {
    let dir = Dir::new("fspecmany", &[]);
    let (ok, _, stderr) = dir.nsl("run", "let a = ones([3])\nprint(f\"{a:.2f}\")\n");
    assert!(!ok);
    assert!(stderr.contains("the tensor has 3 elements"), "{stderr}");
}

#[test]
fn importing_a_name_a_module_does_not_define_is_an_error_that_names_it() {
    let dir = Dir::new(
        "imports",
        &[
            ("base.nsl", "fn size() -> int:\n    return 3\nfn double(x: int) -> int:\n    return x * 2\n"),
            ("again.nsl", "from base import *\n"),
        ],
    );
    // What a module defines, or re-exports, imports.
    let lines = dir.run("from base import size\nfrom again import double\nprint(double(size()))\n");
    assert_eq!(lines, ["6"]);
    // The stdlib modules that document builtins still hand them out.
    let lines = dir.run(
        "from nsl.data.loader import DataLoader, TensorLoader, load_csv_tensor\n\
         from nsl.compat import from_hf, save_safetensors\nprint(1)\n",
    );
    assert_eq!(lines, ["1"]);

    for (src, module, name) in [
        ("from base import double, nothing\n", "base", "nothing"),
        ("from again import missing as m\n", "again", "missing"),
        ("from nsl.nn.losses import does_not_exist\n", "nsl.nn.losses", "does_not_exist"),
        // A builtin needs no import, but only the stdlib may be asked for one.
        ("from base import TensorLoader\n", "base", "TensorLoader"),
    ] {
        for command in ["run", "check"] {
            let (ok, stdout, stderr) = dir.nsl(command, &format!("{src}print(1)\n"));
            assert!(!ok, "`nsl {command}` accepted {src}{stdout}");
            let expected = format!("module `{module}` has no export `{name}`");
            assert!(stderr.contains(&expected), "`nsl {command}` on {src}{stderr}");
        }
    }
}

/// A checkpoint saved mid-epoch resumes a shuffled TensorLoader on the batch
/// it stopped before: the resumed steps print what an uninterrupted run does.
#[test]
fn a_resumed_run_continues_the_shuffled_batches() {
    let program = |config: &str| {
        format!(
            r#"
from nsl.nn.losses import mse_loss

model Tiny:
    w: Tensor = randn([4, 1])

    fn forward(self, x: Tensor) -> Tensor:
        return dropout(x @ self.w, 0.5, true)

let m = Tiny()
let x = arange(0, 64).reshape([16, 4]) * (1.0 / 64.0)
let y = arange(0, 16).reshape([16, 1]) * (1.0 / 16.0)
let loader = TensorLoader(x, y, batch_size=2, shuffle=true, drop_last=true)

train(model = m{config}):
    optimizer: AdamW(lr = 0.01)
    step(batch):
        let loss = mse_loss(m.forward(batch.x), batch.y)
    callbacks:
        on_step(step, loss):
            print(f"step {{step}} {{loss:.9e}}")
"#
        )
    };
    let dir = Dir::new("resume", &[]);
    // 8 batches an epoch; the last save is at step 15, seven batches into
    // epoch 1.
    let first = dir.run(&program(
        ", epochs = 2, checkpoint_save = \"ck.nslm\", checkpoint_every = 3",
    ));
    assert_eq!(first.len(), 16, "{first:?}");
    let resumed = dir.run(&program(", epochs = 3, checkpoint_load = \"ck.nslm\""));
    let control = Dir::new("resume_control", &[]).run(&program(", epochs = 3"));
    assert_eq!(control.len(), 24, "{control:?}");
    assert_eq!(resumed, control[15..]);
}

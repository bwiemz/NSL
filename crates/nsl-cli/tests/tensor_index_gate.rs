//! `t[i]`, `t[a:b]`, `t[:, i]` and `for row in t` on a tensor.
//!
//! These passed `nsl check` and then read the tensor as a list: a crash. A
//! row is a tensor of its own, so the same programs also pin who frees it:
//! the name a loop binds it to, the list it is appended to, the statement it
//! is used in.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn nsl(dir: &Path, source: &str, args: &[&str]) -> Output {
    let program = dir.join("prog.nsl");
    std::fs::write(&program, source).unwrap();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .arg(&program)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .unwrap()
}

/// What `source` prints, a line each.
fn run_with(source: &str, flags: &[&str]) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &[&["run"], flags].concat());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{source}\nfailed:\n{stderr}");
    String::from_utf8_lossy(&out.stdout).lines().map(str::to_string).collect()
}

fn run(source: &str) -> Vec<String> {
    run_with(source, &[])
}

fn check_error(source: &str) -> String {
    let dir = tempfile::tempdir().unwrap();
    let out = nsl(dir.path(), source, &["check"]);
    assert!(!out.status.success(), "{source}\npassed `nsl check`");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// `x[i][j]` is `2i + j`.
const X: &str = "let x = arange(0.0, 6.0).reshape([3, 2])\n";

#[test]
fn an_index_takes_an_axis_away_and_a_slice_keeps_it() {
    let source = r#"let x = arange(0.0, 24.0).reshape([4, 3, 2])
print(x[1])
print(x[-1])
print(x[1:3].shape)
print(x[:, 1])
print(x[1:3, 0:2, 1])
print(x[:, -1, :])
print(x[1][2][0])
print(x[1, 2, 0])
print(x[-1, -1, -1])
print(x[:-3])
print(x[3:1].shape)
print(x[2:99].shape)
print(x[2] * 2.0 + x[1])
print(x[0][1][1].item())
"#;
    assert_eq!(
        run(source),
        [
            "tensor([[6.0, 7.0], [8.0, 9.0], [10.0, 11.0]])",
            "tensor([[18.0, 19.0], [20.0, 21.0], [22.0, 23.0]])",
            "[2, 3, 2]",
            "tensor([[2.0, 3.0], [8.0, 9.0], [14.0, 15.0], [20.0, 21.0]])",
            "tensor([[7.0, 9.0], [13.0, 15.0]])",
            "tensor([[4.0, 5.0], [10.0, 11.0], [16.0, 17.0], [22.0, 23.0]])",
            "10.0",
            "10",
            "23",
            "tensor([[[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]])",
            "[0, 3, 2]",
            "[2, 3, 2]",
            "tensor([[30.0, 33.0], [36.0, 39.0], [42.0, 45.0]])",
            "3",
        ]
    );
}

/// A view's elements do not lie in order in its storage.
#[test]
fn a_view_is_indexed_by_its_own_axes() {
    let source = r#"let x = arange(0.0, 24.0).reshape([2, 3, 4])
let t = x.transpose(0, 2)
print(t.shape)
print(t[1])
print(t[1:3, 2])
print(t[:, 0:2, 1])
print(t[3][0:2][1])
print(t[1, 2, 1])
let wide = ones([1, 2]).expand([3, 2])
print(wide[2])
print(x[0].transpose(0, 1)[1:3])
"#;
    assert_eq!(
        run(source),
        [
            "[4, 3, 2]",
            "tensor([[1.0, 13.0], [5.0, 17.0], [9.0, 21.0]])",
            "tensor([[9.0, 21.0], [10.0, 22.0]])",
            "tensor([[12.0, 16.0], [13.0, 17.0], [14.0, 18.0], [15.0, 19.0]])",
            "tensor([7.0, 19.0])",
            "21",
            "tensor([1.0, 1.0])",
            "tensor([[1.0, 5.0, 9.0], [2.0, 6.0, 10.0]])",
        ]
    );
}

#[test]
fn a_loop_visits_the_rows() {
    let body = r#"for row in x:
    print(row)
let total = 0.0
for row in x:
    for e in row:
        total = total + e.item()
print(total)
let y = x
for row in y:
    y = y * 2.0
    print(row[1].item())
for row in x[1:] * 10.0:
    if row[0].item() > 30.0:
        break
    print(row)
for row in x:
    row = row + 1.0
    if row[0].item() < 4.0:
        continue
    print(row)
"#;
    assert_eq!(
        run(&format!("{X}{body}")),
        [
            "tensor([0.0, 1.0])",
            "tensor([2.0, 3.0])",
            "tensor([4.0, 5.0])",
            "15",
            "1",
            "3",
            "5",
            "tensor([20.0, 30.0])",
            "tensor([5.0, 6.0])",
        ]
    );
}

#[test]
fn a_row_outlives_the_loop_it_came_from() {
    let body = r#"fn above(t: Tensor, limit: float) -> Tensor:
    for row in t:
        if row.sum().item() > limit:
            return row
    return t[0]
fn last(t: Tensor) -> Tensor:
    let kept = t[0]
    for row in t:
        kept = row
    return kept
print(above(x, 4.0))
print(above(x, 99.0))
print(last(x * 2.0))
let (a, b) = (x[0], x[1])
print(a + b)
let d = {"k": x[2]}
print(d["k"])
"#;
    assert_eq!(
        run(&format!("{X}{body}")),
        [
            "tensor([2.0, 3.0])",
            "tensor([0.0, 1.0])",
            "tensor([8.0, 10.0])",
            "tensor([2.0, 4.0])",
            "tensor([4.0, 5.0])",
        ]
    );
}

#[test]
fn a_comprehension_over_a_tensor_builds_from_its_rows() {
    let body = r#"print([row.sum().item() for row in x])
print([e.item() for row in x for e in row])
let kept = [row for row in x]
print(kept[1])
let doubled = [row * 2.0 for row in x if row.sum().item() > 2.0]
print(len(doubled))
print(doubled[1])
let pairs = [(row, 1) for row in x]
print(pairs[2][0])
"#;
    assert_eq!(
        run(&format!("{X}{body}")),
        [
            "[1, 5, 9]",
            "[0, 1, 2, 3, 4, 5]",
            "tensor([2.0, 3.0])",
            "2",
            "tensor([8.0, 10.0])",
            "tensor([4.0, 5.0])",
        ]
    );
}

/// `append` stored the handle and nothing else: a temporary was freed at the
/// end of its statement, and a loop's `let` when it was bound again. The
/// list then printed another tensor's values, or crashed.
#[test]
fn a_list_keeps_the_tensors_put_in_it() {
    let source = r#"let y = ones([2])
let outs = []
outs.append(y * 2.0)
y = y * 5.0
outs.append(y)
y = y + 1.0
print(outs[0])
print(outs[1])
fn scaled(n: int) -> list<Tensor>:
    let out = []
    for i in range(n):
        let t = ones([2]) * float(i)
        out.append(t)
    return out
let m = scaled(4)
print(stack(m, 0))
m[0] = y * 2.0
m[1] = y
y = y * 0.0
print(m[0])
print(m[1])
"#;
    assert_eq!(
        run(source),
        [
            "tensor([2.0, 2.0])",
            "tensor([5.0, 5.0])",
            "tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])",
            "tensor([12.0, 12.0])",
            "tensor([6.0, 6.0])",
        ]
    );
}

/// A parameter without a type may be either, so the program asks the value.
#[test]
fn an_untyped_value_is_indexed_as_what_it_is() {
    let body = r#"fn rows(t) -> int:
    let n = 0
    for row in t:
        n = n + 1
    return n
print(rows(x))
"#;
    assert_eq!(run(&format!("{X}{body}")), ["3"]);
}

#[test]
fn an_element_is_written_by_index() {
    let body = r#"x[0, 1] = 9.0
x[-1, -1] = 7.0
x[1, 0] += 4.0
print(x)
let row = x[0]
row[0] = 5.0
print(row)
print(x[0])
"#;
    assert_eq!(
        run(&format!("{X}{body}")),
        [
            "tensor([[0.0, 9.0], [6.0, 3.0], [4.0, 7.0]])",
            "tensor([5.0, 9.0])",
            "tensor([0.0, 9.0])",
        ]
    );
}

/// Only `x[i]` was searched for strings, and only `x[i]` and `x[a:b]` for
/// what a lambda captures.
#[test]
fn every_part_of_a_subscript_is_an_expression() {
    let body = r#"print(x[len("a"):3])
print(x[:, len("")])
fn column(t: Tensor, k: int) -> Tensor:
    let below = |i: int| t[i:, k - 1]
    return below(1)
print(column(x, 2))
"#;
    assert_eq!(
        run(&format!("{X}{body}")),
        ["tensor([[2.0, 3.0], [4.0, 5.0]])", "tensor([0.0, 2.0, 4.0])", "tensor([3.0, 5.0])"]
    );
}

/// `@vmap` puts a batch axis first, so `x[0]` would take the first example.
#[test]
fn a_mapped_function_cannot_index_its_batch() {
    let dir = tempfile::tempdir().unwrap();
    let source = "@vmap\nfn f(x: Tensor) -> Tensor:\n    return x[0]\nprint(f(ones([2, 2])))\n";
    let out = nsl(dir.path(), source, &["run"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && stderr.contains("vmap: unsupported operation 'x[i]'"), "{stderr}");
}

/// `.select()` was not recorded, so its gradient was silently zero.
#[test]
fn gradients_flow_through_rows_and_slices() {
    let block = |body: &str| format!("let (l, g) = grad(x):\n    {body}\nprint(g)\n");
    let blocks = [
        block("(x[1] * x[1]).sum()"),
        block("x[1:3].sum() * 2.0"),
        block("sum(x[:, 1] * x[:, 1])"),
        block("sum(x.select(1, 0))"),
        block("let s = zeros([2])\n    for r in x:\n        s = s + r * r\n    s.sum()"),
    ];
    let expected = [
        "tensor([[0.0, 0.0], [4.0, 6.0], [0.0, 0.0]])",
        "tensor([[0.0, 0.0], [2.0, 2.0], [2.0, 2.0]])",
        "tensor([[0.0, 2.0], [0.0, 6.0], [0.0, 10.0]])",
        "tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])",
        "tensor([[0.0, 2.0], [4.0, 6.0], [8.0, 10.0]])",
    ];
    let source = format!("{X}{}", blocks.concat());
    assert_eq!(run(&source), expected);
    assert_eq!(run_with(&source, &["--source-ad"]), expected);
}

/// A tensor made in a loop or a branch of a `grad` block was also held until
/// the block's end, by a reference that only the loop or branch could name:
/// the program did not compile. A loss that is itself an operator's result
/// was freed before it could be read.
#[test]
fn a_grad_block_may_branch_and_loop() {
    let source = r#"let w = arange(0.0, 3.0)
let k = 3
let (l1, g1) = grad(w):
    let s = zeros([3])
    for i in range(3):
        if i == 1:
            continue
        s = s + w * w * float(i)
    s.sum() * 2.0
let other = ones([3]) * 3.0
print(l1)
print(g1)
let (l2, g2) = grad(w):
    let s = w * 1.0
    if k > 2:
        s = w * w
    else:
        s = w * 3.0
    let t = s if k > 5 else s * 2.0
    t.sum()
print(g2)
"#;
    assert_eq!(run(source), ["20.0", "tensor([0.0, 8.0, 16.0])", "tensor([0.0, 4.0, 8.0])"]);
}

#[test]
fn what_cannot_index_a_tensor_is_an_error() {
    for (statement, message) in [
        ("print(x[\"a\"])", "a tensor index must be an int, not str"),
        ("print(x[x[0]])", "a tensor index must be an int, not Tensor"),
        ("print(x[1.5])", "an index must be an int, not a float"),
        ("print(x[0:3:2])", "a tensor slice has no step"),
        ("print(x[0, 1, 0:1])", "3 subscripts for a tensor of 2 dimension(s)"),
        ("x[0] = 1.0", "an assignment into a tensor writes one element"),
        ("x[0:1] = 1.0", "an assignment into a tensor writes one element"),
        ("let (a, b) = x", "a tensor cannot be unpacked"),
        ("for (a, b) in x:\n    print(a)", "a tensor cannot be unpacked"),
    ] {
        let error = check_error(&format!("{X}{statement}\n"));
        assert!(error.contains(message), "{statement}: {error}");
    }
}

#[test]
fn an_index_out_of_range_stops_the_program() {
    for index in ["x[3]", "x[-4]", "x[0][2]", "x[0, -3]"] {
        let dir = tempfile::tempdir().unwrap();
        let out = nsl(dir.path(), &format!("{X}print({index})\n"), &["run"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{index} ran");
        assert!(stderr.contains("tensor index out of bounds"), "{index}: {stderr}");
    }
}

/// Every statement here makes at least one 1 MB tensor each time round. If
/// one of them is not freed the program needs 1 GB, and has 0.8.
#[test]
#[cfg(target_os = "linux")]
fn rows_and_slices_are_freed() {
    let source = r#"fn first(t: Tensor) -> Tensor:
    for row in t:
        return row
    return t[0]
fn total(t: Tensor) -> float:
    for row in t + 1.0:
        for part in row.reshape([4, 65536]) * 2.0:
            return part[0].item()
    return 0.0
fn leave(t: Tensor):
    for row in t + 1.0:
        return
let x = ones([4, 262144])
for i in range(1000):
    let a = x[i % 4]
    a = x[1] + a
    let b = (x[0] * 2.0 + x[-1]).sum().item()
    let c = x[1:2]
    let d = x[:, 0:65536]
    let e = first(x * 2.0)
    let f = total(x)
    leave(x)
    for row in x:
        let g = row * 2.0
        if i % 2 == 0:
            break
    let h = [row[0].item() for row in x * 1.0]
    for j in range(2):
        let k = x[0] + 1.0
print("done")
"#;
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("prog");
    let out = nsl(dir.path(), source, &["build", "-o", program.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let out = Command::new("sh").arg("-c").arg("ulimit -v 800000; exec ./prog").current_dir(dir.path()).output().unwrap();
    assert!(
        out.status.success() && out.stdout == b"done\n",
        "{:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

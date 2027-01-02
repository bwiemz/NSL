//! Gradients that used to be wrong with no message under tape AD: zero for
//! everything upstream of `cumsum` and `where`, zero through `pad_zero`,
//! `repeat` and `scatter_add`, and never clipped for a weight used as
//! `x @ w.transpose(0, 1)`, which is every stdlib `Linear`.

use std::path::Path;
use std::process::{Command, Output};

fn run(source: &str, env: &[(&str, &str)]) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program.nsl");
    std::fs::write(&program, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .arg(&program)
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        .envs(env.iter().copied())
        .output()
        .unwrap()
}

fn stdout_of(source: &str, env: &[(&str, &str)]) -> String {
    let out = run(source, env);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(!stderr.contains("Skipping"), "{stderr}");
    String::from_utf8(out.stdout).unwrap().replace("\r\n", "\n")
}

#[test]
fn cumsum_and_where_pass_gradients_back() {
    let source = r#"let w = arange(1.0, 5.0)
let mask = nsl_tensor_compare(arange(0.0, 4.0), full([4], 1.5), 0)
let (a, through_cumsum) = grad(w):
    sum(cumsum(w, 0))
print(through_cumsum)
let (b, through_method) = grad(w):
    sum(w.cumsum(0) * w)
print(through_method)
let (c, through_where) = grad(w):
    sum(nsl_tensor_where(mask, w, zeros([4])) * 3.0)
print(mask)
print(through_where)
let (d, other_branch) = grad(w):
    sum(nsl_tensor_where(mask, zeros([4]), w))
print(other_branch)
"#;
    let out = stdout_of(source, &[]);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "tensor([4.0, 3.0, 2.0, 1.0])");
    // d/dw_i sum(cumsum(w) * w) = cumsum(w)_i + the sum of w from i on.
    assert_eq!(lines[1], "tensor([11.0, 12.0, 13.0, 14.0])");
    let mask: Vec<bool> = values(lines[2]).iter().map(|&v| v != 0.0).collect();
    assert!(mask.contains(&true) && mask.contains(&false), "{}", lines[2]);
    let picked: Vec<f64> = mask.iter().map(|&m| if m { 3.0 } else { 0.0 }).collect();
    assert_eq!(values(lines[3]), picked);
    let rest: Vec<f64> = mask.iter().map(|&m| if m { 0.0 } else { 1.0 }).collect();
    assert_eq!(values(lines[4]), rest);
}

/// The numbers of a printed one-dimensional tensor.
fn values(printed: &str) -> Vec<f64> {
    printed
        .trim_start_matches("tensor([")
        .trim_end_matches("])")
        .split(", ")
        .map(|v| v.parse().unwrap())
        .collect()
}

/// An op with no backward rule stops the program when a gradient would have
/// to pass through it: from a parameter itself or from anything computed from
/// one.
#[test]
fn an_op_without_a_backward_rule_refuses_a_tracked_tensor() {
    for (op, expr) in [
        ("nsl_tensor_pad_zero", "sum(nsl_tensor_pad_zero(w, 0, 1, 1))"),
        ("nsl_tensor_pad_zero", "sum(nsl_tensor_pad_zero(w * 2.0, 0, 1, 1))"),
        ("nsl_tensor_pad_zero", "sum(nsl_tensor_pad_zero(exp(arange(0.0, 4.0) * 2.0 + w), 0, 1, 1))"),
        ("nsl_tensor_scatter_add", "sum(nsl_tensor_scatter_add(w.reshape([2, 2]), full([2], 1.0), 0))"),
        ("nsl_tensor_repeat", "sum(nsl_tensor_repeat(w.reshape([1, 1, 2, 2]), 2))"),
    ] {
        let out = run(
            &format!("let w = arange(1.0, 5.0)\nlet (loss, g) = grad(w):\n    {expr}\nprint(g)\n"),
            &[],
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{expr}: accepted");
        assert!(stderr.contains(&format!("`{op}` has no backward rule")), "{expr}: {stderr}");
        assert!(out.stdout.is_empty(), "{expr}");
    }
}

/// On a tensor that does not depend on the parameter, and outside a gradient
/// block, those ops work as before.
#[test]
fn an_op_without_a_backward_rule_still_takes_constants() {
    let source = r#"let w = arange(1.0, 5.0)
let c = arange(0.0, 2.0)
let (loss, g) = grad(w):
    sum(w * nsl_tensor_pad_zero(c, 0, 1, 1))
print(g)
print(nsl_tensor_pad_zero(w, 0, 0, 1))
"#;
    assert_eq!(
        stdout_of(source, &[]),
        "tensor([0.0, 0.0, 1.0, 0.0])\ntensor([1.0, 2.0, 3.0, 4.0, 0.0])\n"
    );
}

/// A constant built inside the block by recorded ops depends on no parameter,
/// so it still goes through those ops: a mask made in `forward` is the usual
/// case. Refusing it would stop programs whose gradients were right.
#[test]
fn a_constant_built_inside_the_block_is_not_refused() {
    let source = r#"let w = arange(1.0, 5.0)
let c = arange(0.0, 2.0)
let (loss, g) = grad(w):
    let doubled = c * 2.0
    sum(w * nsl_tensor_pad_zero(doubled, 0, 1, 1))
print(g)

model M:
    w: Tensor = ones([4, 4])

    fn forward(self, x: Tensor) -> Tensor:
        let tile = arange(0.0, 4.0).reshape([1, 1, 2, 2]) * 1.0
        let mask = nsl_tensor_repeat(tile, 2).reshape([4, 4])
        return x @ self.w * mask

let m = M()
train(model = m, epochs = 1):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = mean(m.forward(ones([4, 4])))
print(m.w[0, 0], m.w[0, 2])
"#;
    // d/dw_0j = the sum of column j of the mask / 16: 2 / 16 and 4 / 16.
    let out = stdout_of(source, &[]);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "tensor([0.0, 0.0, 2.0, 0.0])");
    let stepped: Vec<f64> = lines[1].split(' ').map(|v| v.parse().unwrap()).collect();
    assert_close(&stepped, &[0.975, 0.95]);
}

/// One clipped step of a weight used through a transpose. The expected values
/// are PyTorch's (`clip_grad_norm_(w, 1.0)` then `step()`); unclipped, the
/// gradient norm is 459 and the weights land near -6 and -20.
fn clipped_step(optimizer: &str, epochs: u32, env: &[(&str, &str)]) -> Vec<f64> {
    let source = format!(
        r#"model M:
    w: Tensor = arange(0.0, 6.0).reshape([2, 3]) * 0.5

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w.transpose(0, 1)

let m = M()
let x = arange(0.0, 12.0).reshape([4, 3]) * 1.0
let y = zeros([4, 2])

train(model = m, epochs = {epochs}, grad_clip = 1.0):
    optimizer: {optimizer}
    step(batch):
        let d = m.forward(x) - y
        let loss = mean(d * d)

for i in range(2):
    for j in range(3):
        print(m.w[i, j])
"#
    );
    stdout_of(&source, env).lines().map(|v| v.parse().unwrap()).collect()
}

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 2e-6, "got {got:?}, want {want:?}");
    }
}

#[test]
fn grad_clip_clips_the_gradient_of_a_transposed_weight() {
    for threads in ["1", "4"] {
        assert_close(
            &clipped_step("SGD(lr = 0.1)", 1, &[("NSL_CPU_THREADS", threads)]),
            &[-0.0127486, 0.4852355, 0.9832197, 1.4519475, 1.944538, 2.4371285],
        );
    }
    assert_close(
        &clipped_step("AdamW(lr = 0.1, weight_decay = 0.01)", 5, &[]),
        &[-0.4817353, 0.0155529, 0.5128946, 0.9931865, 1.4906889, 1.988192],
    );
}

/// The gradient a `grad` block returns for a transposed weight has the
/// weight's own layout and values.
#[test]
fn the_gradient_of_a_transposed_weight_is_that_of_the_weight() {
    let source = r#"let w = arange(0.0, 6.0).reshape([2, 3])
let x = arange(0.0, 12.0).reshape([4, 3])
let (loss, g) = grad(w):
    sum(x @ w.transpose(0, 1))
print(g)
"#;
    assert_eq!(stdout_of(source, &[]), "tensor([[18.0, 22.0, 26.0], [18.0, 22.0, 26.0]])\n");
}

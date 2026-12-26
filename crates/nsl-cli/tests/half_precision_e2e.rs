//! fp16 and bf16 programs on the CPU.
//!
//! Reductions, many unary ops, softmax, matmul and broadcast gradients used
//! to stop with `data_f64() called on non-f64 tensor` or `unsupported
//! dtype`. Every expected line here is what PyTorch prints for the same
//! computation on the CPU. The runtime's op-by-op sweep is
//! `nsl-runtime/tests/half_precision_ops.rs`.

use std::process::Command;

fn run_nsl(tag: &str, src: &str) -> Vec<String> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let tmp = std::env::temp_dir().join(format!("nsl_half_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("temp dir");
    let program = tmp.join("prog.nsl");
    std::fs::write(&program, src).expect("write program");
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .arg(&program)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl run");
    std::fs::remove_dir_all(&tmp).ok();
    assert!(
        out.status.success(),
        "{tag} exited {:?}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_owned)
        .collect()
}

fn check(tag: &str, template: &str, expected: &[&str]) {
    for dtype in ["fp16", "bf16"] {
        let out = run_nsl(&format!("{tag}_{dtype}"), &template.replace("DT", dtype));
        assert_eq!(out, expected, "{tag} on {dtype}");
    }
}

#[test]
fn reductions_and_unary_ops() {
    check(
        "forward",
        "\
let x = (ones([2, 2]) * 2.0).to(DT)
print(x.sum())
print(abs(x))
print(reduce_max(x, 1, false))
print(x.mean(0))
print(relu(-x))
print(softmax(x, 1))
print(x @ x)
",
        &[
            "8.0",
            "tensor([[2.0, 2.0], [2.0, 2.0]])",
            "tensor([2.0, 2.0])",
            "tensor([2.0, 2.0])",
            "tensor([[0.0, 0.0], [0.0, 0.0]])",
            "tensor([[0.5, 0.5], [0.5, 0.5]])",
            "tensor([[8.0, 8.0], [8.0, 8.0]])",
        ],
    );
}

#[test]
fn broadcast_and_max_gradients() {
    check(
        "grad",
        "\
let w = (ones([2]) * 2.0).to(DT)
let x = ones([2, 2]).to(DT)
let (a, g) = grad(w):
    sum(x * w)
print(g)
let (b, h) = grad(w):
    sum((x * w).to(f32))
print(h)
let m = (ones([2, 2]) * 2.0).to(DT)
let (c, k) = grad(m):
    (m * x).max()
print(c)
print(k)
",
        &[
            "tensor([2.0, 2.0])",
            "tensor([2.0, 2.0])",
            "2.0",
            "tensor([[0.25, 0.25], [0.25, 0.25]])",
        ],
    );
}

/// Adding 5000 ones up in fp16 itself would stop at 2048, and in bf16 at 256.
#[test]
fn long_reductions_do_not_add_up_in_half_precision() {
    let program = "\
let x = ones([5000, 2]).to(DT)
print(x.sum(0))
print(x.mean())
let w = ones([2]).to(DT)
let (loss, g) = grad(w):
    sum((x * w).to(f32))
print(loss)
print(g)
";
    assert_eq!(
        run_nsl("long_fp16", &program.replace("DT", "fp16")),
        ["tensor([5000.0, 5000.0])", "1.0", "10000.0", "tensor([5000.0, 5000.0])"]
    );
    // bf16 holds 5000 as 4992.
    assert_eq!(
        run_nsl("long_bf16", &program.replace("DT", "bf16")),
        ["tensor([4992.0, 4992.0])", "1.0", "10000.0", "tensor([4992.0, 4992.0])"]
    );
}

#[test]
fn a_model_with_half_weights_trains() {
    let program = "\
from nsl.nn.losses import mse_loss

model Linear:
    w: Tensor = (ones([2, 1]) * 0.5).to(DT)

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = Linear()
let x = ones([4, 2]).to(DT)
let y = zeros([4, 1]).to(DT)

train(model = m, epochs = 3):
    optimizer: AdamW(lr = 0.01, weight_decay = 0.01)
    step(batch):
        let pred = m.forward(x)
        let loss = mse_loss(pred, y)
    callbacks:
        on_step(step, loss):
            print(loss)

print(m.w)
";
    assert_eq!(
        run_nsl("train_fp16", &program.replace("DT", "fp16")),
        ["1.0", "0.9604492", "0.9213867", "tensor([[0.4699707], [0.4699707]])"]
    );
    assert_eq!(
        run_nsl("train_bf16", &program.replace("DT", "bf16")),
        ["1.0", "0.9609375", "0.921875", "tensor([[0.47070313], [0.47070313]])"]
    );
}

/// fp16 values below 6.1e-5 in magnitude are subnormal. They were read as
/// half their value, so elementwise results and gradients of that size were
/// too small by half.
#[test]
fn fp16_subnormals_keep_their_value() {
    let out = run_nsl(
        "subnormal_fp16",
        "\
let x = (arange(1, 6) * 0.00001).to(fp16)
print(x * 1000.0)
print((x + x) * 1000.0)
print(x.to(f32) * 1000.0)
let w = ones([3]).to(fp16)
let c = tensor([0.00001, 0.00002, 0.00004]).to(fp16)
let (l, g) = grad(w):
    sum(w * c)
print(g.to(f32) * 1000.0)
",
    );
    assert_eq!(
        out,
        [
            "tensor([0.010009766, 0.020019531, 0.02998352, 0.040008545, 0.05001831])",
            "tensor([0.020019531, 0.040039063, 0.05996704, 0.08001709, 0.10003662])",
            "tensor([0.01001358, 0.02002716, 0.029981136, 0.039994717, 0.050008297])",
            "tensor([0.01001358, 0.02002716, 0.039994717])",
        ]
    );
}

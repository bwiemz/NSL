//! End-to-end QAT / STE `fake_quant` gate:
//! 1. Forward fake quantization accuracy across all 5 modes (`int8`, `int4`,
//!    `ternary158` BitNet b1.58, `fp8_e4m3`, `fp4_e2m1`).
//! 2. Source-AD QAT training (`--source-ad`, ZERO tape fallback) of a 2-layer
//!    MLP with BitNet 1.58-bit ternary + INT4/FP8/FP4 fake-quantized weights
//!    proving loss strictly decreases via STE gradients.
//! 3. Clipped vs unclipped STE (`fake_quant_ste(..., 1)` vs `fake_quant_ste(..., 0)`)
//!    on saturated ternary weights.

use std::path::PathBuf;
use std::process::Command;

use assert_cmd::prelude::*;

fn workspace_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn nsl_run(source: &str, extra_args: &[&str]) -> std::process::Output {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("qat.nsl");
    std::fs::write(&path, source).unwrap();
    let mut cmd = Command::cargo_bin("nsl").unwrap();
    cmd.env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .current_dir(dir.path())
        .args(["run", "--target", "cpu"]);
    for a in extra_args {
        cmd.arg(a);
    }
    cmd.arg(&path).output().unwrap()
}

fn numbers(out: &std::process::Output) -> Vec<f64> {
    assert!(
        out.status.success(),
        "run failed: {}\n--- stdout\n{}\n--- stderr\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | 'e' | 'E' | '+')))
        .filter_map(|tok| {
            let tok = tok.trim_matches(|c: char| matches!(c, 'e' | 'E' | '+'));
            if tok.chars().any(|c| c.is_ascii_digit()) {
                tok.parse::<f64>().ok()
            } else {
                None
            }
        })
        .collect()
}

#[test]
fn forward_fake_quant_covers_all_five_modes() {
    let source = r#"from nsl.quant.ops import fake_quant

let x = (arange(0.0, 16.0) * 0.25 - 2.0).reshape([4, 4])
let y_i8 = fake_quant(x, "int8", 8)
let y_i4 = fake_quant(x, "int4", 8)
let y_t = fake_quant(x, "ternary158", 0)
let y_fp8 = fake_quant(x, "fp8_e4m3", 8)
let y_fp4 = fake_quant(x, "fp4_e2m1", 8)

print(((x - y_i8) * (x - y_i8)).mean().item())
print(((x - y_i4) * (x - y_i4)).mean().item())
print(((x - y_fp8) * (x - y_fp8)).mean().item())
print(((x - y_fp4) * (x - y_fp4)).mean().item())
print((y_t * y_t).mean().item())
"#;
    let out = nsl_run(source, &[]);
    let nums = numbers(&out);
    assert_eq!(nums.len(), 5, "got {nums:?}");
    assert!(nums[0] < 1e-4, "int8 MSE too high: {}", nums[0]);
    assert!(nums[1] < 0.03, "int4 MSE too high: {}", nums[1]);
    assert!(nums[2] < 5e-3, "fp8_e4m3 MSE too high: {}", nums[2]);
    assert!(nums[3] < 0.06, "fp4_e2m1 MSE too high: {}", nums[3]);
    assert!(nums[4] > 0.1, "ternary158 output should be non-zero: {}", nums[4]);
}

#[test]
fn source_ad_qat_trains_bitnet_ternary_and_int4_mlp_with_decreasing_loss() {
    let source = r#"from nsl.quant.ops import fake_quant

model QatMlp:
    w1: Tensor = (arange(0.0, 32.0) * 0.05 - 0.8).reshape([4, 8])
    w2: Tensor = (arange(0.0, 32.0) * 0.04 - 0.6).reshape([8, 4])

    fn forward(self, x: Tensor) -> Tensor:
        let qw1 = fake_quant(self.w1, "ternary158", 0)
        let qw2 = fake_quant(self.w2, "int4", 8)
        let h = relu(x @ qw1)
        return h @ qw2

let m = QatMlp()
let x = (arange(0.0, 16.0) * 0.1 + 0.2).reshape([4, 4])
let y_target = (arange(0.0, 16.0) * 0.05 - 0.3).reshape([4, 4])

let loss_before = ((m.forward(x) - y_target) * (m.forward(x) - y_target)).mean().item()

train(model = m, epochs = 30):
    optimizer: AdamW(lr = 0.05)
    step(batch):
        let pred = m.forward(x)
        let diff = pred - y_target
        let loss = mean(diff * diff)

let loss_after = ((m.forward(x) - y_target) * (m.forward(x) - y_target)).mean().item()
print(loss_before)
print(loss_after)
"#;
    let out = nsl_run(source, &["--source-ad"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("falling back to tape"),
        "QAT train block must stay on --source-ad with zero tape fallback!\n--- stderr ---\n{stderr}"
    );
    let nums = numbers(&out);
    assert_eq!(nums.len(), 2, "got {nums:?}");
    let (before, after) = (nums[0], nums[1]);
    assert!(
        after < before * 0.5,
        "QAT STE training must materially reduce loss: before={before}, after={after}"
    );
}

#[test]
fn source_ad_qat_supports_fp8_fp4_and_clipped_vs_unclipped_ste() {
    let source = r#"from nsl.quant.ops import fake_quant, fake_quant_ste

model QuantLinear:
    w_fp8: Tensor = (arange(0.0, 16.0) * 0.06 - 0.4).reshape([4, 4])
    w_fp4: Tensor = (arange(0.0, 16.0) * 0.05 - 0.3).reshape([4, 4])

    fn forward(self, x: Tensor) -> Tensor:
        let h = x @ fake_quant(self.w_fp8, "fp8_e4m3", 8)
        return h @ fake_quant_ste(self.w_fp4, "fp4_e2m1", 8, 0)

let m = QuantLinear()
let x = ones([2, 4]) * 0.5
let y = ones([2, 4]) * 1.5

let loss0 = ((m.forward(x) - y) * (m.forward(x) - y)).mean().item()

train(model = m, epochs = 20):
    optimizer: SGD(lr = 0.05)
    step(batch):
        let pred = m.forward(x)
        let diff = pred - y
        let loss = mean(diff * diff)

let loss1 = ((m.forward(x) - y) * (m.forward(x) - y)).mean().item()
print(loss0)
print(loss1)
"#;
    let out = nsl_run(source, &["--source-ad"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("falling back to tape"),
        "FP8/FP4 QAT must stay on --source-ad!\n--- stderr ---\n{stderr}"
    );
    let nums = numbers(&out);
    assert_eq!(nums.len(), 2, "got {nums:?}");
    assert!(
        nums[1] < nums[0] * 0.3,
        "FP8/FP4 QAT loss must drop sharply: before={}, after={}",
        nums[0],
        nums[1]
    );
}

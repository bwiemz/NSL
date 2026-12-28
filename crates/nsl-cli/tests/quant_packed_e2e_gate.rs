//! End-to-end tests for real packed `quant static` models (`int4`, `int8`,
//! `fp8_e4m3`, `awq4` + `calibration:`), `nsl.quant.ops` stdlib API, packed
//! safetensors persistence, and ONNX opset-21 QDQ export.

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

fn nsl_run(source: &str) -> (std::process::Output, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prog.nsl");
    std::fs::write(&path, source).unwrap();
    let out = Command::cargo_bin("nsl")
        .unwrap()
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .current_dir(dir.path())
        .args(["run", "--target", "cpu"])
        .arg(&path)
        .output()
        .unwrap();
    (out, dir)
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
fn quant_static_keeps_packed_qtensor_memory_and_supports_fp8_e4m3() {
    let source = r#"from nsl.quant.ops import qtensor_memory_bytes

model Linear32:
    w: Tensor = (arange(0.0, 2048.0) * 0.001 - 1.0).reshape([32, 64])

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = Linear32()
let x = ones([2, 32]) * 0.1
let y_ref = m.forward(x)

quant static q4 from m:
    default: int4, per_group(16)

quant static qfp8 from m:
    default: fp8_e4m3, per_channel(1)

let y_q4 = q4.forward(x)
let y_fp8 = qfp8.forward(x)

print(qtensor_memory_bytes(q4.w))
print(qtensor_memory_bytes(qfp8.w))
print(((y_ref - y_q4) * (y_ref - y_q4)).mean().item())
print(((y_ref - y_fp8) * (y_ref - y_fp8)).mean().item())
"#;
    let (out, _dir) = nsl_run(source);
    let nums = numbers(&out);
    assert_eq!(nums.len(), 4, "got {nums:?}");
    let q4_bytes = nums[0];
    let fp8_bytes = nums[1];
    let mse_q4 = nums[2];
    let mse_fp8 = nums[3];

    // FP32 [32, 64] = 8192 bytes.
    // INT4 per_group(16) = 1024 data + 2*4 scale + 2 zp = 1034 bytes (< 1/7th of FP32!).
    assert!(q4_bytes <= 1100.0, "INT4 q4.w must stay packed (got {q4_bytes} bytes vs 8192 FP32)");
    // FP8 E4M3 per_channel(1) = 2048 data + 64*4 scale + 64 zp = 2368 bytes (< 1/3rd of FP32!).
    assert!(fp8_bytes <= 2500.0, "FP8 qfp8.w must stay packed (got {fp8_bytes} bytes vs 8192 FP32)");
    assert!(mse_q4 < 0.02, "INT4 forward MSE too high: {mse_q4}");
    assert!(mse_fp8 < 0.002, "FP8 E4M3 forward MSE too high: {mse_fp8}");
}

#[test]
fn quant_static_awq4_with_calibration_beats_uncalibrated_int4() {
    let source = r#"model OutlierLinear:
    w: Tensor = (arange(0.0, 64.0) * 0.05 - 1.6).reshape([8, 8])

    fn forward(self, x: Tensor) -> Tensor:
        return x @ self.w

let m = OutlierLinear()
let calib = ones([8, 8]) * 0.25
for r in range(8):
    calib[r, 0] = 40.0 * (float(r) - 3.5)

let y_ref = m.forward(calib)

quant static q_rtn from m:
    default: int4, per_tensor

quant static q_awq from m:
    default: awq4, per_tensor
    calibration:
        data: calib
        samples: 8

let y_rtn = q_rtn.forward(calib)
let y_awq = q_awq.forward(calib)

print(((y_ref - y_rtn) * (y_ref - y_rtn)).mean().item())
print(((y_ref - y_awq) * (y_ref - y_awq)).mean().item())
"#;
    let (out, _dir) = nsl_run(source);
    let nums = numbers(&out);
    assert_eq!(nums.len(), 2, "got {nums:?}");
    let mse_rtn = nums[0];
    let mse_awq = nums[1];
    assert!(
        mse_awq < mse_rtn,
        "AWQ4 calibrated MSE ({mse_awq}) must beat uncalibrated RTN INT4 MSE ({mse_rtn})"
    );
}

#[test]
fn stdlib_quant_ops_and_quantized_safetensors_roundtrip_end_to_end() {
    let source = r#"from nsl.quant.ops import quantize, quantize_mse, quantize_calibrated, dequantize, matmul_quantized, qtensor_to_device, qtensor_memory_bytes, save_quantized_safetensors, load_quantized_safetensors

let x = (arange(0.0, 16.0) * 0.1 - 0.5).reshape([2, 8])
let w = (arange(0.0, 48.0) * 0.05 - 1.2).reshape([8, 6])

let q4 = quantize(w, "int4", "per_group", 0, 4)
let qmse = quantize_mse(w, "fp8_e4m3", "per_channel", 1, 0)
let qawq = quantize_calibrated(w, x, "awq4", "per_tensor", 0, 0, 2)
let q4_cpu = qtensor_to_device(q4, 0)

let y_mixed = matmul_quantized(x, q4_cpu)
let y_deq = x @ dequantize(q4_cpu)

let weights = {"w4": q4_cpu, "wfp8": qmse, "wawq": qawq}
save_quantized_safetensors(weights, "packed_weights.safetensors")
let loaded = load_quantized_safetensors("packed_weights.safetensors", 0)
let y_reloaded = matmul_quantized(x, loaded["w4"])

print(qtensor_memory_bytes(q4_cpu))
print(((y_mixed - y_deq) * (y_mixed - y_deq)).mean().item())
print(((y_mixed - y_reloaded) * (y_mixed - y_reloaded)).mean().item())
"#;
    let (out, dir) = nsl_run(source);
    let nums = numbers(&out);
    assert_eq!(nums.len(), 3, "got {nums:?}");
    assert!(nums[0] < 60.0, "expected packed INT4 [8,6] < 60 bytes, got {}", nums[0]);
    assert!(nums[1] < 1e-10, "matmul_quantized must match x @ dequantize(qw): {}", nums[1]);
    assert!(nums[2] < 1e-10, "reloaded quantized safetensors must match bit-exact: {}", nums[2]);
    assert!(dir.path().join("packed_weights.safetensors").exists());
}

#[test]
fn to_onnx_on_quant_static_model_exports_opset21_qdq() {
    let source = r#"model QuantNet:
    w: Tensor = (arange(0.0, 24.0) * 0.1 - 1.0).reshape([4, 6])

    fn forward(self, x: Tensor) -> Tensor:
        return relu(x @ self.w)

let m = QuantNet()
quant static qm from m:
    default: int4, per_group(2)

to_onnx(qm, ones([1, 4]), "quant_net.onnx")
print(1)
"#;
    let (out, dir) = nsl_run(source);
    let nums = numbers(&out);
    assert_eq!(nums, vec![1.0]);
    let file = std::fs::read(dir.path().join("quant_net.onnx")).expect("quant_net.onnx written");
    let has = |s: &str| file.windows(s.len()).any(|w| w == s.as_bytes());
    assert!(has("DequantizeLinear"), "exported ONNX must contain DequantizeLinear node");
    assert!(has("MatMul"), "exported ONNX must contain MatMul node");
    assert!(has("Relu"), "exported ONNX must contain Relu node");
    assert!(has("qweight_"), "exported ONNX must contain qweight initializer");
    assert!(has("qscale_"), "exported ONNX must contain qscale initializer");
}

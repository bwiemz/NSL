//! `to_onnx(model, input, path)`: a multi-layer model exports, and a model
//! the exporter cannot represent stops the program instead of writing a file
//! that answers every input alike.
//!
//! Whether another program computes the same numbers from the file is checked
//! by `python/tests/test_onnx_export.py`, against ONNX Runtime.

use std::path::Path;
use std::process::{Command, Output};

/// `nsl run` a model whose `forward` returns `result`, exporting `model.onnx`.
fn export(dir: &Path, result: &str) -> Output {
    let source = format!(
        "from nsl.nn.layers import Linear

model Net:
    l1: Linear = Linear(4, 8)
    l2: Linear = Linear(8, 2)

    fn forward(self, x: Tensor) -> Tensor:
        let h = relu(self.l1.forward(x * 0.5))
        return {result}

    fn mask(self) -> Tensor:
        let m = zeros([1, 8])
        for i in range(8):
            m[0, i] = float(i) * 0.5
        return m

    fn grown(self) -> Tensor:
        self.l2.b[0] = 1.0
        return self.l2.b

let net = Net()
to_onnx(net, ones([1, 4]), \"model.onnx\")
print(\"exported\")
"
    );
    std::fs::write(dir.join("net.nsl"), source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "net.nsl"])
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", concat!(env!("CARGO_MANIFEST_DIR"), "/../../stdlib"))
        .output()
        .expect("nsl runs")
}

fn has(bytes: &[u8], text: &str) -> bool {
    bytes.windows(text.len()).any(|w| w == text.as_bytes())
}

#[test]
fn a_multi_layer_model_exports() {
    let dir = tempfile::tempdir().unwrap();
    let out = export(dir.path(), "softmax(self.l2.forward(h), 1)");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(String::from_utf8_lossy(&out.stdout).contains("exported"));
    let file = std::fs::read(dir.path().join("model.onnx")).expect("the file is written");
    for name in ["input_0", "output_0", "Mul", "MatMul", "Add", "Relu", "Softmax"] {
        assert!(has(&file, name), "{name} is missing from the file");
    }
}

/// The value of `result` depends on the input in a way the file cannot hold.
fn refused(result: &str, why: &str) {
    let dir = tempfile::tempdir().unwrap();
    let out = export(dir.path(), result);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(19), "{result}: {stderr}");
    assert!(stderr.contains(why), "{result}: {stderr}");
    assert!(!String::from_utf8_lossy(&out.stdout).contains("exported"));
    assert!(!dir.path().join("model.onnx").exists());
}

#[test]
fn a_model_with_no_onnx_form_stops_the_program() {
    refused("self.l2.forward(gelu(h))", "computed by an operation that cannot be exported");
    refused("self.l2.forward(h) * x.mean().item()", "reads a number out of a tensor that depends on its input");
    refused("self.l2.forward(h) * x[0, 1]", "reads a number out of a tensor that depends on its input");
    // `float()`, `int()` and a conditional read one too.
    refused("self.l2.forward(h) * float(x.sum())", "reads a number out of a tensor that depends on its input");
    refused("self.l2.forward(h) * int(x.sum())", "reads a number out of a tensor that depends on its input");
    refused(
        "self.l2.forward(h) * (2.0 if x.sum() else 1.0)",
        "reads a number out of a tensor that depends on its input",
    );
}

/// A tensor the program fills in by itself is a constant like any other.
#[test]
fn a_tensor_built_by_elements_exports() {
    let dir = tempfile::tempdir().unwrap();
    let out = export(dir.path(), "h + self.mask()");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let file = std::fs::read(dir.path().join("model.onnx")).unwrap();
    let mask: Vec<u8> = (0..8).flat_map(|i| (i as f32 * 0.5).to_le_bytes()).collect();
    assert!(file.windows(mask.len()).any(|w| w == mask), "the mask's values are not in the file");
}

#[test]
fn a_write_to_a_weight_stops_the_program() {
    refused("self.l2.forward(h) + self.grown()", "writes into an existing tensor");
}

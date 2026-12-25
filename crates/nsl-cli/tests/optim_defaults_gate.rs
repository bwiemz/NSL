//! A bare `AdamW()` / `Adam()` steps as `torch.optim.AdamW` / `Adam` do with
//! their own defaults.
//!
//! The expected numbers are PyTorch CPU float32's: `w` starts at
//! `arange(6).reshape(2, 3) - 2.5`, the loss is `((w * x) ** 2).sum()` with
//! `x = arange(6).reshape(2, 3) * 0.3 - 0.7`, and each row is `w` after one of
//! three steps. A missing 0.01 weight decay moves the first element by 2.5e-5,
//! and an lr of 0.01 moves every element ten times as far.

use std::process::Command;

#[rustfmt::skip]
const TORCH_ADAMW: [[f64; 6]; 3] = [
    [-2.498975038528, -1.498984932899, -0.498995006084, 0.498995006084, 1.498984932899, 2.498975038528],
    [-2.497950077057, -1.497969985008, -0.497990041971, 0.497990041971, 1.497969985008, 2.497950077057],
    [-2.496925115585, -1.496955037117, -0.496985197067, 0.496985197067, 1.496955037117, 2.496925115585],
];

#[rustfmt::skip]
const TORCH_ADAM: [[f64; 6]; 3] = [
    [-2.499000072479, -1.498999953270, -0.499000012875, 0.499000012875, 1.498999953270, 2.499000072479],
    [-2.498000144958, -1.498000025749, -0.498000055552, 0.498000055552, 1.498000025749, 2.498000144958],
    [-2.497000217438, -1.497000098228, -0.497000187635, 0.497000187635, 1.497000098228, 2.497000217438],
];

fn assert_steps_match(optimizer: &str, torch: &[[f64; 6]; 3]) {
    let src = format!(
        r#"model M:
    w: Tensor = arange(0.0, 6.0, 1.0).reshape([2, 3]) - 2.5

    fn forward(self, x: Tensor) -> Tensor:
        return self.w * x

let m = M()
let x = arange(0.0, 6.0, 1.0).reshape([2, 3]) * 0.3 - 0.7

train(model = m, epochs = 3):
    optimizer: {optimizer}
    step(batch):
        let loss = (m.forward(x) * m.forward(x)).sum()
    callbacks:
        on_step(step, loss):
            for row in m.w:
                for v in row:
                    print(f"{{v.item():.12f}}")
"#
    );
    let dir = tempfile::tempdir().unwrap();
    let prog = dir.path().join("p.nsl");
    std::fs::write(&prog, src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .arg(&prog)
        .current_dir(dir.path())
        .env(
            "NSL_STDLIB_PATH",
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"),
        )
        .output()
        .expect("spawn nsl run");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{optimizer}:\n{stdout}\n{stderr}");
    let got: Vec<f64> = stdout
        .lines()
        .filter_map(|l| l.trim().parse().ok())
        .collect();
    let want: Vec<f64> = torch.iter().flatten().copied().collect();
    assert_eq!(got.len(), want.len(), "{optimizer}:\n{stdout}\n{stderr}");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < 5e-7,
            "{optimizer}, step {}, element {}: {g} here, {w} in PyTorch",
            i / 6 + 1,
            i % 6
        );
    }
}

#[test]
fn a_bare_adamw_steps_as_torch_adamw_does() {
    assert_steps_match("AdamW()", &TORCH_ADAMW);
}

#[test]
fn a_bare_adam_steps_as_torch_adam_does() {
    assert_steps_match("Adam()", &TORCH_ADAM);
}

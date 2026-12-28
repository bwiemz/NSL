//! A train block over a model with a field that holds nothing.
//!
//! The parameter list takes one tensor for every path of the model. A `none`
//! tensor field put a null there, which aborted on "invalid tensor handle
//! 0x0", and a `none` sub-model was read through: a segmentation fault. Such
//! a slot now holds a zero that nothing learns through.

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

fn program(optimizer: &str) -> String {
    format!(
        r#"model Child:
    w: Tensor = zeros([2, 2])

model M:
    w: Tensor = zeros([2, 2])
    child: Child = none
    blocks: [Child; 2]
    cache: Tensor = none
    spare: Tensor
    last: Tensor = zeros([2, 2])

    fn forward(self, x: Tensor) -> Tensor:
        self.cache = x * 1.0
        return x @ self.w + x @ self.last

let m = M()
train(model = m, epochs = 2):
    optimizer: {optimizer}(lr = 0.1)
    step(batch):
        let loss = mean(m.forward(ones([2, 2])))
print(m.w.sum().item())
print(m.last.sum().item())
print(m.cache.sum().item())
"#
    )
}

/// The weights before and after the unset fields learn alike, and the field
/// the forward assigns keeps what it was given.
#[test]
fn the_other_parameters_train() {
    for (optimizer, after) in [("SGD", -0.4), ("AdamW", -0.7996)] {
        for source_ad in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("prog.nsl");
            std::fs::write(&path, program(optimizer)).unwrap();
            let mut cmd = Command::cargo_bin("nsl").unwrap();
            cmd.env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
                .current_dir(dir.path())
                .arg("run")
                .arg(&path);
            if source_ad {
                cmd.arg("--source-ad");
            }
            let out = cmd.output().unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "{optimizer}, source_ad={source_ad}: exit {:?}\n{stderr}",
                out.status.code()
            );
            let printed: Vec<f64> = String::from_utf8_lossy(&out.stdout)
                .lines()
                .filter_map(|line| line.trim().parse().ok())
                .collect();
            assert_eq!(printed.len(), 3, "{optimizer}: {printed:?}\n{stderr}");
            for (got, want) in printed.iter().zip([after, after, 4.0]) {
                assert!(
                    (got - want).abs() < 1e-3,
                    "{optimizer}, source_ad={source_ad}: {printed:?}\n{stderr}"
                );
            }
            for field in ["m.child.w", "m.blocks.0.w", "m.blocks.1.w", "m.cache", "m.spare"] {
                assert!(
                    stderr.contains(&format!("`{field}` holds no tensor")),
                    "{field}:\n{stderr}"
                );
            }
        }
    }
}

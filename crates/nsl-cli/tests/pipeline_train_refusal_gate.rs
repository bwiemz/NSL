//! A train block in a program with a `@pipeline` field panicked the compiler
//! (`assertion failed: !self.is_sealed(block)`): the pipelined lowering never
//! ran. It is refused with a message instead.

use std::process::Command;

const SOURCE: &str = "\
model Tiny:
    @pipeline(stages = 2)
    w: Tensor = ones([2])

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w

let m = Tiny()
train(model = m, epochs = 3):
    optimizer: AdamW(lr = 0.001)
    step(batch):
        let loss = sum(m.forward(ones([2])))
";

#[test]
fn a_pipelined_train_block_is_refused_without_a_panic() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    let prog = dir.path().join("main.nsl");
    std::fs::write(&prog, SOURCE).unwrap();
    for flags in [&[][..], &["--source-ad"][..]] {
        let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
            .arg("build")
            .args(flags)
            .arg(&prog)
            .env("NSL_STDLIB_PATH", root.join("stdlib"))
            .current_dir(dir.path())
            .output()
            .expect("spawn nsl");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{stderr}");
        assert!(!stderr.contains("panicked"), "{stderr}");
        assert!(stderr.contains("train blocks do not support @pipeline yet"), "{stderr}");
    }
}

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

/// The numbers a program prints, run in both AD modes. Freshly allocated
/// memory is filled with a pattern, so that a slot nothing wrote is not null
/// by luck.
fn numbers_in_both_modes(source: &str) -> [Vec<f64>; 2] {
    [false, true].map(|source_ad| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("prog.nsl");
        std::fs::write(&path, source).unwrap();
        let mut cmd = Command::cargo_bin("nsl").unwrap();
        cmd.env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
            .env("MALLOC_PERTURB_", "165")
            .current_dir(dir.path())
            .arg("run")
            .arg(&path);
        if source_ad {
            cmd.arg("--source-ad");
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "source_ad={source_ad}: exit {:?}\n{}\n{source}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|line| line.trim().parse().ok())
            .collect()
    })
}

fn assert_close(source: &str, want: &[f64]) {
    for (mode, got) in ["tape", "source"].iter().zip(numbers_in_both_modes(source)) {
        assert!(
            got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-3),
            "{mode}: {got:?}, not {want:?}\n{source}"
        );
    }
}

/// A number the forward reads from a field that can be unset (no initializer,
/// or inside a sub-model that can be `none`) is still read as that number.
/// Set before training, such a model trained already; under --source-ad its
/// build must not now fail.
#[test]
fn a_number_in_a_field_that_can_be_unset_is_still_a_number() {
    for (fields, set_up) in [
        ("    k: float\n", "net.child.k = 2.0"),
        ("    k: float = 2.0\n", ""),
    ] {
        let source = format!(
            r#"model Child:
    w: Tensor = ones([4])
{fields}
    fn forward(self, x: Tensor) -> Tensor:
        return x * self.w * self.k

model Net:
    child: Child = none

    fn forward(self, x: Tensor) -> Tensor:
        return self.child.forward(x)

let net = Net()
net.child = Child()
{set_up}
train(model = net, epochs = 3):
    optimizer: SGD(lr = 0.01)
    step(batch):
        let loss = sum(net.forward(ones([4])))
    callbacks:
        on_step(step, loss):
            print(loss)
"#
        );
        assert_close(&source, &[8.0, 7.84, 7.6800003]);
    }
}

/// The slots of a model array with no initializer are null, and the walk to a
/// parameter goes through them.
#[test]
fn a_model_array_with_no_initializer_holds_nothing() {
    let source = r#"model Leaf:
    w: Tensor = ones([4])

model Child:
    leaves: [Leaf; 2] = Leaf()
    k: float = 2.0

    fn forward(self, x: Tensor) -> Tensor:
        return x * self.leaves[0].w * self.leaves[1].w * self.k

model M:
    child: Child = none
    blocks: [Child; 2]
    w: Tensor = ones([4])

    fn forward(self, x: Tensor) -> Tensor:
        return self.child.forward(x) * self.w

let m = M()
m.child = Child()
train(model = m, epochs = 3):
    optimizer: SGD(lr = 0.01)
    step(batch):
        let loss = sum(m.forward(ones([4])))
    callbacks:
        on_step(step, loss):
            print(loss)
"#;
    assert_close(source, &[8.0, 7.5295367, 7.0954204]);
}

/// A program that assigns fields of the model it trains has them followed, and
/// the walk to each goes through the sub-model that is `none`. What is assigned
/// to a field that held nothing when training started is left alone.
#[test]
fn assigned_fields_are_followed_beside_unset_ones() {
    // `v` is not first in `C`: its address in a null `C` is not null.
    let source = r#"model C:
    k: float = 2.0
    v: Tensor = ones([4])

model M:
    w: Tensor = ones([4])
    extra: Tensor = none
    child: C = none

    fn forward(self, x: Tensor) -> Tensor:
        let y = x * self.w
        if self.extra != none:
            return y + self.extra
        if self.child != none:
            return y + self.child.v * self.child.k
        return y

let m = M()
train(model = m, epochs = 4):
    optimizer: SGD(lr = 0.1)
    step(batch):
        let loss = sum(m.forward(ones([4])))
    callbacks:
        on_step(step, loss):
            print(loss)
            if step == 2:
                m.child = C()
            if step == 3:
                m.extra = ones([4])
            m.w = m.w * 0.5
let total: Tensor = m.w.sum()
print(total.item())
"#;
    assert_close(source, &[4.0, 1.8, 8.7, 4.15, -0.125]);
}

//! `on_step(step, loss)` and the reference to the loss.
//!
//! The step's epilogue frees the loss, and the sweep of the step's variables
//! told it apart by its value. A branch in the callback gives the same value
//! a new SSA name, so the sweep freed it a second time:
//! `nsl: invalid tensor handle ... use-after-free`. A body that binds `loss`
//! again now owns what the name holds.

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

/// Three SGD steps on `loss = sum(w)`, with `step` as further lines of the
/// step body and `callback` as the `on_step` body. The losses are 4, 3.96
/// and 3.92.
fn program(step: &str, callback: &str) -> String {
    let indent = |text: &str, by: &str| {
        text.lines().map(|line| format!("{by}{line}\n")).collect::<String>()
    };
    format!(
        "model M:\n    w: Tensor = ones([4])\n\n    fn forward(self, x: Tensor) -> Tensor:\n        \
         return x * self.w\n\nlet m = M()\ntrain(model = m, epochs = 3):\n    \
         optimizer: SGD(lr = 0.01)\n    step(batch):\n        \
         let loss = sum(m.forward(ones([4])))\n{}    callbacks:\n        \
         on_step(step, loss):\n{}print(sum(m.w).item() < 3.9)\n",
        indent(step, "        "),
        indent(callback, "            "),
    )
}

/// The lines printed, with each number rounded to two places.
fn run(source: &str, source_ad: bool) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prog.nsl");
    std::fs::write(&path, source).unwrap();
    let mut cmd = Command::cargo_bin("nsl").unwrap();
    cmd.env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .current_dir(dir.path())
        .arg("run")
        .arg(&path);
    if source_ad {
        cmd.arg("--source-ad");
    }
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "{source}\nexit {:?}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|line| match line.trim().parse::<f64>() {
            Ok(number) => format!("{number:.2}"),
            Err(_) => line.trim().to_string(),
        })
        .collect()
}

fn check(step: &str, callback: &str, expected: &[&str]) {
    let source = program(step, callback);
    for source_ad in [false, true] {
        assert_eq!(run(&source, source_ad), expected, "source_ad: {source_ad}\n{source}");
    }
}

#[test]
fn a_branch_beside_a_use_of_the_loss_frees_it_once() {
    check(
        "",
        "if step > 100:\n    print(0)\nprint(loss)",
        &["4.00", "3.96", "3.92", "true"],
    );
}

#[test]
fn a_loss_reassigned_on_some_steps_is_freed_once_on_every_step() {
    check(
        "",
        "if step > 1:\n    loss = loss * 2.0\nprint(loss)",
        &["4.00", "7.92", "7.84", "true"],
    );
    check(
        "",
        "if step > 1:\n    let loss = loss * 3.0\n    print(loss)\nprint(step)",
        &["1.00", "11.88", "2.00", "11.76", "3.00", "true"],
    );
    check(
        "",
        "for i in range(step - 1):\n    loss = loss * 2.0\nprint(loss)",
        &["4.00", "7.92", "15.68", "true"],
    );
}

/// The callback's name may be given a tensor somebody else owns, a number, or
/// nothing but another name.
#[test]
fn what_the_callback_binds_loss_to_is_not_freed_for_it() {
    check(
        "",
        "if step > 1:\n    loss = m.w\n    print(sum(loss).item() < 4.0)\nprint(sum(m.w).item() < 4.0)",
        &["true", "true", "true", "true", "true", "true"],
    );
    check(
        "",
        "let loss = step * 100000\nif step > 100:\n    print(0)\nprint(loss)",
        &["100000.00", "200000.00", "300000.00", "true"],
    );
    check(
        "",
        "let first = loss\nloss = loss * 2.0\nif step > 1:\n    loss = first\nprint(loss)\nprint(first)",
        &["8.00", "4.00", "3.96", "3.96", "3.92", "3.92", "true"],
    );
}

/// A name the step bound from the loss has a reference of its own.
#[test]
fn a_copy_of_the_loss_in_the_step_is_freed_once() {
    check(
        "let other = loss",
        "if step > 100:\n    print(0)\nprint(loss)",
        &["4.00", "3.96", "3.92", "true"],
    );
    check(
        "let other = loss * 2.0",
        "if step > 100:\n    print(0)\nprint(loss)",
        &["4.00", "3.96", "3.92", "true"],
    );
}

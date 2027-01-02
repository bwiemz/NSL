//! End-to-end regression for the stdlib Lion optimizer.
//!
//! Lion's update is `sign(β₁m + (1-β₁)g)`, which requires the element-wise
//! tensor `sign` builtin. Before this was wired up, a Lion `train` block failed
//! two different ways in sequence:
//!   1. semantic: `undefined variable sign` (no builtin registration), then
//!   2. codegen: `sign` typed `Unknown` made `lr * update` mis-dispatch to a
//!      scalar multiply, failing Cranelift verification ("arg has type f64,
//!      expected i64").
//!
//! This runs `nsl run` on a Lion training fixture whose `assert_close` guard
//! encodes Lion's signature property (each weight moves by exactly `lr`, so
//! `w = 1.0 - 0.01 = 0.99`). A pass proves the whole pipeline — semantic →
//! codegen → runtime → stdlib `lion.nsl` — is correct end to end. CPU-only; no
//! GPU required. A second, multi-step fixture pins the momentum wiring.

#[path = "../support/nested_cargo.rs"]
mod nested_cargo;


fn workspace_root() -> std::path::PathBuf {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    std::path::Path::new(manifest_dir)
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn run_fixture(fixture: &str, marker: &str) {
    let root = workspace_root();
    let example_path = root.join(fixture);
    let output = nested_cargo::command()
        .args(["run", "-q", "-p", "nsl-cli", "--features", if cfg!(feature = "cuda") { "cuda" } else { "" }, "--", "run"])
        .arg(&example_path)
        .current_dir(&root)
        .output()
        .expect("failed to execute nsl run");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    // Nonzero exit means either a compile error (sign not wired up) or the
    // in-program `assert_close` aborted (wrong Lion update).
    assert!(
        output.status.success(),
        "Lion training e2e {} failed (exit {:?}).\nstdout:\n{}\nstderr:\n{}",
        fixture,
        output.status.code(),
        stdout,
        stderr
    );
    assert!(
        stdout.contains(marker),
        "Expected '{}' (post-assert_close) in stdout, got:\nstdout:\n{}\nstderr:\n{}",
        marker,
        stdout,
        stderr
    );
}

#[test]
fn e2e_lion_optimizer_trains_and_verifies() {
    run_fixture("examples/lion_optimizer_sign_e2e.nsl", "lion-verified");
}

/// The single-step fixture starts from m = 0, where the update is sign(g) for
/// any beta1/beta2, so it cannot see the momentum. This one runs 8 steps
/// through a gradient sign change: swapping beta1/beta2, dropping the momentum
/// from the update, setting m = g, or never updating m each land a whole `lr`
/// away from the exact final weight.
#[test]
fn e2e_lion_momentum_trajectory_is_exact() {
    run_fixture("examples/lion_optimizer_momentum_e2e.nsl", "lion-momentum-verified");
}

/// Neither fixture above sets `weight_decay`, so `lion_step`'s
/// `if weight_decay > 0.0` branch never ran under any Lion gate. The mutation
/// audit (2026-09-29) found that dropping `lr` from the decay factor, or
/// flipping its sign, left both green. This one takes the branch on every step
/// and pins its exact trajectory: the decoupled factor `1 - lr*wd` lands on
/// 0.534154, and each wrong variant lands at least 0.13 away.
#[test]
fn e2e_lion_weight_decay_trajectory_is_exact() {
    run_fixture("examples/lion_optimizer_weight_decay_e2e.nsl", "lion-weight-decay-verified");
}

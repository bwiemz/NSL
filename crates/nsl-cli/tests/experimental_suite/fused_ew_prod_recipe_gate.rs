//! MFU campaign C3 anti-vacuity gate — the elementwise chain fuser, dgrad
//! accumulation fuser, RoPE backward fuser, BF16 storage planner, and MXFP8
//! lowering must FIRE ON THE REAL PRODUCTION RECIPE (`models/coder500m/pretrain_prod.nsl`),
//! not just on small synthetic gate fixtures. Compile-only (`nsl build`), so it
//! costs zero GPU and runs in CI's no-cuda build.
//!
//! Baselines for the clean-slate v3 500M recipe (32 layers, QK-Norm packed
//! `DecoderBlock`, `DROPOUT = 0.0`, `precision="bf16"`, `param_dtype="bf16-split"`,
//! `gemm_dtype="mxfp8"`):
//!   - `[fuse] swiglu forward: 32`
//!   - `[fuse] dgrad accumulations: 96` (32 blocks x k, q, gate)
//!   - `[fuse] rope backward folds: 64` (32 blocks x q and k packed per-position RoPE)
//!   - Under `NSL_FUSE_DGRAD_ACCUM=0`: `[fuse] elementwise backward chains: 32`
//!     (floor `>= 26` = 0.8 x 32 residual joins)
//!   - `[bf16-storage] 32 SwiGLU MLP block(s) stored bf16` and
//!     `[bf16-storage] 32 attention half(s) stored bf16`
//!   - `[mxfp8] 448 parameter GEMM(s) and every fused weight gradient lowered MXFP8`
//!   - All dropouts elided at compile time (`DROPOUT = 0.0`, no `[dropout]` key site)

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn marker_count(stderr: &str, marker: &str) -> Option<u64> {
    stderr.lines().find_map(|l| {
        l.strip_prefix(marker)
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|n| n.parse().ok())
    })
}

/// `nsl build` of the 500M v3 prod recipe on its documented run line with `env`.
fn build_prod_500m(tag: &str, env: &[(&str, &str)]) -> String {
    let root = repo_root();
    let tmp = std::env::temp_dir().join(format!("nsl_ewprod_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_nsl"));
    cmd.env_remove("NSL_FUSE_DGRAD_ACCUM");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd
        .args([
            "build",
            "--source-ad",
            "--checkpoint-blocks",
            "--checkpoint-selective",
            "--fuse-rmsnorm-backward",
            "--fuse-wgrad-accum",
            "--ignore-toolchain-pin",
        ])
        .arg(root.join("models/coder500m/pretrain_prod.nsl"))
        .args(["--emit-obj", "-o"])
        .arg(tmp.join("prod500m.o"))
        .current_dir(root.join("models/coder500m"))
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl build");
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let _ = std::fs::remove_dir_all(&tmp);

    assert!(
        out.status.success(),
        "prod recipe must build in the prod posture:\n{stderr}"
    );
    stderr
}

#[test]
fn prod_500m_recipe_fuses_above_the_observed_floor() {
    let stderr = build_prod_500m("on", &[]);

    assert_eq!(
        marker_count(&stderr, "[fuse] swiglu forward:"),
        Some(32),
        "expected 32 fused SwiGLU forward blocks:\n{stderr}"
    );
    assert_eq!(
        marker_count(&stderr, "[fuse] dgrad accumulations:"),
        Some(96),
        "expected 96 GEMM dgrad accumulations (32 blocks x k, q, gate):\n{stderr}"
    );
    assert_eq!(
        marker_count(&stderr, "[fuse] rope backward folds:"),
        Some(64),
        "expected 64 packed per-position RoPE backward folds (32 blocks x q and k):\n{stderr}"
    );
    assert!(
        stderr.contains("[bf16-storage] 32 SwiGLU MLP block(s) stored bf16"),
        "expected all 32 SwiGLU MLP blocks stored bf16:\n{stderr}"
    );
    assert!(
        stderr.contains("[bf16-storage] 32 attention half(s) stored bf16"),
        "expected all 32 QK-Norm packed attention halves stored bf16:\n{stderr}"
    );
    assert!(
        stderr.contains("[mxfp8] 448 parameter GEMM(s) and every fused weight gradient lowered MXFP8"),
        "expected all 448 parameter GEMMs lowered MXFP8:\n{stderr}"
    );
    assert!(
        !stderr.contains("[dropout]"),
        "DROPOUT=0.0 must be statically elided with zero dropout key ops:\n{stderr}"
    );

    // Without dgrad GEMM accumulation, the 32 residual joins become elementwise
    // chains and the chain fuser must take at least 0.8x = 26 of them.
    let joins = build_prod_500m("joins", &[("NSL_FUSE_DGRAD_ACCUM", "0")]);
    let chains = marker_count(&joins, "[fuse] elementwise backward chains:")
        .unwrap_or_else(|| {
            panic!("no `[fuse] elementwise backward chains:` marker (vacuous):\n{joins}")
        });
    assert!(
        chains >= 26,
        "chain count {chains} fell below floor (26 = 0.8 x 32 residual joins):\n{joins}"
    );
}

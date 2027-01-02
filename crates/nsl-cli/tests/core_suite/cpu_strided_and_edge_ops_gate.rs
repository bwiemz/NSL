//! CPU ops that read a strided view in storage order, and two edge cases.
//!
//! * `lt_scalar` and `multinomial` indexed `data[i]` over a view's storage,
//!   so on `x.transpose(0, 1)` they answered for the wrong elements.
//! * The fused RMSNorm dx backward (`--fuse-rmsnorm-backward`) read a strided
//!   upstream gradient the same way on its CPU arm; the sibling dgamma
//!   backward and the GPU arm already materialized it.
//! * `dropout(x, 1.0, true)` returned NaN everywhere (`x * 0 * inf`).

use std::process::Command;

fn repo_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

/// Every number the program prints, tensors included.
fn run(tag: &str, flags: &[&str], src: &str) -> Vec<f64> {
    let dir = std::env::temp_dir().join(format!("nsl_cpuedge_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let prog = dir.join("p.nsl");
    std::fs::write(&prog, src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "--target", "cpu"])
        .args(flags)
        .arg(&prog)
        .current_dir(&dir)
        .env("NSL_STDLIB_PATH", repo_root().join("stdlib"))
        .output()
        .expect("spawn nsl run");
    let _ = std::fs::remove_dir_all(&dir);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "[{tag}] failed:\n{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    stdout
        .to_lowercase()
        .replace("nan", " 1e999 ")
        .split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | 'e')))
        .filter_map(|t| t.parse().ok())
        .collect()
}

/// x = [[1,2,3],[4,5,6]]; x^T < 3.5 is [[1,0],[1,0],[1,0]]. Read in storage
/// order it was [[1,1],[1,0],[0,0]].
#[test]
fn lt_scalar_reads_a_transposed_view_through_its_strides() {
    let got = run(
        "lt",
        &[],
        "let x = arange(1.0, 7.0).reshape([2, 3])\n\
         print(lt_scalar(x.transpose(0, 1), 3.5))\n",
    );
    assert_eq!(got, [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
}

/// P = [[1,0],[0,1],[0,1]], so P^T has rows [1,0,0] and [0,1,1]: row 0 can
/// only draw index 0, and row 1 can never draw it. Read in storage order
/// row 1 was [1,0,1] and drew index 0 half the time.
#[test]
fn multinomial_reads_a_transposed_view_through_its_strides() {
    let draws = run(
        "multinomial_draws",
        &["--seed", "11"],
        "let col0 = lt_scalar(arange(0.0, 3.0), 0.5).reshape([3, 1])\n\
         let col1 = (1.0 - lt_scalar(arange(0.0, 3.0), 0.5)).reshape([3, 1])\n\
         let parts = [col0, col1]\n\
         let p = tensor_cat(parts, 1)\n\
         for i in range(40):\n\
         \x20   print(multinomial(p.transpose(0, 1), 1))\n",
    );
    assert_eq!(draws.len(), 80, "40 draws of 2 rows: {draws:?}");
    for pair in draws.chunks(2) {
        assert_eq!(pair[0], 0.0, "row 0 is [1,0,0]: only index 0 has mass");
        assert_ne!(pair[1], 0.0, "row 1 is [0,1,1]: index 0 has no mass");
    }
}

#[test]
fn dropout_at_p_one_is_zero_not_nan() {
    let got = run("dropout", &[], "let x = full([4], 3.0)\nprint(dropout(x, 1.0, true))\n");
    assert_eq!(got, [0.0, 0.0, 0.0, 0.0]);
}

/// d/dx sum(rmsnorm(x)^T * w) under the fused dx backward equals the tape's.
#[test]
fn fused_rmsnorm_backward_handles_a_strided_gradient() {
    let src = "let x = arange(1.0, 7.0).reshape([2, 3]) * 0.5 - 1.2\n\
               let g = ones([3])\n\
               let w = arange(1.0, 7.0).reshape([3, 2])\n\
               let (loss, grads) = grad(x):\n\
               \x20   let y = rmsnorm(x, g, 0.00001)\n\
               \x20   let z = sum(y.transpose(0, 1) * w)\n\
               \x20   z\n\
               print(grads)\n";
    let tape = run("rms_tape", &["--tape-ad"], src);
    let fused = run("rms_fused", &["--source-ad", "--fuse-rmsnorm-backward"], src);
    assert_eq!(tape.len(), 6, "{tape:?}");
    assert_eq!(fused.len(), 6, "{fused:?}");
    assert!(tape.iter().any(|v| v.abs() > 1e-3), "the reference gradient is not trivially zero: {tape:?}");
    for (f, t) in fused.iter().zip(&tape) {
        assert!((f - t).abs() < 1e-5, "fused {fused:?}\n tape {tape:?}");
    }
}

/// The tape backward reads the upstream gradient without copying it first, so
/// an arm must follow its strides: here it is a `[2, 3]` view of a `[3, 2]`
/// gradient.
#[test]
fn tape_backward_reads_a_strided_upstream_gradient() {
    let got = run(
        "strided_upstream",
        &["--tape-ad"],
        "let x = arange(0.0, 6.0).reshape([2, 3]) * 0.1\n\
         let w = arange(1.0, 7.0).reshape([3, 2])\n\
         let (l, g) = grad(x):\n\
         \x20   sum(exp(x).transpose(0, 1) * w)\n\
         print(g)\n\
         print(exp(x) * w.transpose(0, 1))\n",
    );
    assert_eq!(got.len(), 12, "{got:?}");
    assert_eq!(got[..6], got[6..], "d/dx sum(exp(x)^T * w) = exp(x) * w^T");
}

/// A batch of no inputs against one weight: the loss is 0 and so is every
/// entry of the weight's gradient. The backward read past an empty buffer.
#[test]
fn weight_gradient_of_an_empty_batch_is_zero() {
    let got = run(
        "empty_batch",
        &["--tape-ad"],
        "let x = zeros([0, 3, 4])\n\
         let w = ones([4, 2])\n\
         let (l, g) = grad(w):\n\
         \x20   sum(x @ w)\n\
         print(l)\n\
         print(g)\n",
    );
    assert_eq!(got, [0.0; 9]);
}

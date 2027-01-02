//! Every program in the repository compiles, except the ones that exist to be
//! refused.
//!
//! Nothing compiled most of `examples/`, `tests/` and `benchmarks/`, so a
//! change to the language or the stdlib left programs behind without a word:
//! eight of them no longer built when this gate was written. `nsl check` sees
//! only five of the eight, because it does not follow imports; the gate
//! compiles to an object file, which skips the slow part of a build, the link.

use std::path::Path;
use std::process::Command;

use assert_cmd::prelude::*;

/// Written to show an error message. They must keep failing.
const REFUSED: &[&str] = &[
    "examples/m10_fn_shape_errors.nsl",
    "examples/m10_shape_errors.nsl",
    "examples/m17_kernel_pow_operator_error.nsl",
    "examples/m17_kernel_unknown_call_error.nsl",
    #[cfg(feature = "experimental-cpkd")]
    "examples/m32_moe_validation_error.nsl",
    #[cfg(feature = "experimental-cpkd")]
    "examples/m33_vocab_mismatch.nsl",
    #[cfg(feature = "experimental-cpdt")]
    "examples/m34_cp_validation_error.nsl",
    "examples/m35_fp8_validation_error.nsl",
    "examples/m39_vmap_validation_error.nsl",
    "examples/m5_dataset_validation_error.nsl",
    "examples/m5_if_expr_branch_type_mismatch.nsl",
    "examples/m5_if_expr_dataloader_rejected.nsl",
    "examples/m5_if_expr_lambda_validation_error.nsl",
    "examples/m5_if_expr_missing_else.nsl",
    "examples/m5_if_expr_non_value_branch.nsl",
    "examples/m5_if_expr_shadowing_validation_error.nsl",
    "examples/type_errors.nsl",
];

/// These hold placeholders that `models/benchmarks/muon_campaign.py` and the
/// GPU tests fill in before use.
const TEMPLATES: &[&str] = &[
    "models/benchmarks/muon500m/pretrain_exp.nsl",
    "models/benchmarks/muon50m/pretrain_exp.nsl",
    "models/coder1b/pretrain_1b2048.nsl",
];

/// `precision="bf16"` is planned over the source-AD step.
const SOURCE_AD: &[&str] = &[
    "models/coder50m/pretrain_bf16.nsl",
    "models/coder50m/pretrain_prod.nsl",
    "models/coder500m/pretrain_bf16.nsl",
    "models/coder500m/pretrain_prod.nsl",
    "models/coder1b/pretrain_bf16.nsl",
    "models/coder1b/pretrain_prod.nsl",
    "models/coder7b/pretrain_bf16.nsl",
    "models/coder7b/pretrain_prod.nsl",
];

#[test]
fn every_program_compiles() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap();
    // Tracked files, so that a scratch program in a checkout is left alone.
    let listing = Command::new("git")
        .args(["ls-files", "examples/*.nsl", "tests/*.nsl", "benchmarks/*.nsl", "models/*.nsl"])
        .current_dir(root)
        .output()
        .expect("git ls-files");
    assert!(listing.status.success(), "{}", String::from_utf8_lossy(&listing.stderr));
    let listing = String::from_utf8(listing.stdout).unwrap();
    let names: Vec<&str> = listing.lines().collect();
    assert!(names.len() > 200, "only {} programs found", names.len());
    for listed in REFUSED.iter().chain(TEMPLATES).chain(SOURCE_AD) {
        assert!(names.contains(listed), "{listed} is listed here but does not exist");
    }

    // Objects of imported modules go to the system's temporary directory.
    let tmp = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for name in names.iter().filter(|n| !TEMPLATES.contains(n)) {
        let mut nsl = Command::cargo_bin("nsl").unwrap();
        nsl.env("NSL_STDLIB_PATH", root.join("stdlib"));
        for var in ["TMPDIR", "TMP", "TEMP"] {
            nsl.env(var, tmp.path());
        }
        // The models pin released toolchains; this asks about the present one.
        nsl.current_dir(root).args(["build", "--emit-obj", "--ignore-toolchain-pin", name]);
        nsl.arg("-o").arg(tmp.path().join("program.o"));
        if SOURCE_AD.contains(name) {
            nsl.arg("--source-ad");
        }
        let out = nsl.output().unwrap();
        // 1 is a program with errors; anything else is a crash.
        let expected = i32::from(REFUSED.contains(name));
        if out.status.code() != Some(expected) {
            let stderr = String::from_utf8_lossy(&out.stderr);
            #[cfg(not(feature = "experimental-all"))]
            if out.status.code() == Some(1)
                && (stderr.contains("--features experimental-")
                    || stderr.contains("--features interop")
                    || stderr.contains("--features tokenizer-onig")
                    || stderr.contains("experimental-fase")
                    || stderr.contains("requires building with `--features"))
            {
                continue;
            }
            let first = stderr.lines().find(|l| l.contains("error")).unwrap_or("no error message");
            wrong.push(format!("{name}: {:?}, expected {expected}: {first}", out.status.code()));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

//! What follows a `@flash_attention` launch in the same function.
//!
//! The launch ends in a check of its return code, which splits the block; the
//! lowering kept its note of the current block on the half that already ends
//! in the branch. The statement after the call was then dropped as
//! unreachable and the block left open, so the build panicked in
//! `cranelift-frontend` with "block is not filled". Only a `return` of the
//! call itself compiled. These are build tests: a launch needs a GPU.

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

fn build(body: &str) {
    let source = format!(
        r#"model Attn:
    @flash_attention(head_dim=32, causal=false)
    fn forward(self, x: Tensor, n: int) -> Tensor:
{body}

let m = Attn()
let y = m.forward(ones([4, 32]), 2)
print(y)
"#
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prog.nsl");
    std::fs::write(&path, &source).unwrap();
    let out = Command::cargo_bin("nsl")
        .unwrap()
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .current_dir(dir.path())
        .arg("build")
        .arg(&path)
        .arg("-o")
        .arg(dir.path().join("prog"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{source}\nbuild failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn a_result_bound_to_a_name_builds() {
    build(
        "        let y = scaled_dot_product_attention(x, x, x, 0.1, causal=false)
        return y",
    );
}

#[test]
fn statements_after_the_call_build() {
    build(
        "        let y = scaled_dot_product_attention(x, x, x, 0.1, causal=false)
        let z = y + 1.0
        if n > 1:
            return z * 2.0
        return z",
    );
}

#[test]
fn a_call_inside_a_branch_builds() {
    build(
        "        let z = x * 1.0
        if n > 1:
            z = scaled_dot_product_attention(x, x, x, 0.1, causal=false)
        return z",
    );
}

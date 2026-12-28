//! The endpoint bodies of a disaggregated `serve` block.
//!
//! The router role runs them. The lowering left its note of the current block
//! on the one that ends in the branch on the role, so every statement of every
//! body was taken for unreachable and left out of the program.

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

#[test]
fn the_router_runs_the_endpoint_bodies() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prog.nsl");
    std::fs::write(
        &path,
        r#"let t = ones([2])
let borrowed = t
serve S:
    max_batch: 4
    kv_blocks: 64
    prefill_workers: 2

    @endpoint
    fn process(prompt: str) -> str:
        print("endpoint-body-marker")
        borrowed = borrowed * 3.0
        print(borrowed)

    @endpoint
    fn other(prompt: str) -> str:
        let u = 1.5
        if u > 1.0:
            print(prompt)

print(t)
print(borrowed)
"#,
    )
    .unwrap();
    let out = Command::cargo_bin("nsl")
        .unwrap()
        .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
        .env_remove("NSL_ROLE")
        .current_dir(dir.path())
        .arg("run")
        .arg(&path)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "run failed:\n{stderr}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        stdout.lines().map(str::trim_end).collect::<Vec<_>>(),
        [
            "endpoint-body-marker",
            "tensor([3.0, 3.0])",
            // No request loop yet: the prompt is the empty string.
            "",
            "tensor([1.0, 1.0])",
            "tensor([3.0, 3.0])",
        ],
        "stderr:\n{stderr}"
    );
}

/// The bodies run now, and there is no request to take a prompt from. A null
/// string crashed whatever read it, so a program that had only skipped its
/// endpoint would have stopped with a segmentation fault.
#[test]
fn a_body_that_reads_the_prompt_runs() {
    for workers in ["prefill_workers: 2", "max_seq_len: 512"] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("prog.nsl");
        std::fs::write(
            &path,
            format!(
                r#"serve S:
    max_batch: 4
    kv_blocks: 64
    {workers}

    @endpoint
    fn process(prompt: str, tag: str) -> str:
        print(len(prompt) + len(tag))
        print(prompt + "x")
        print(f"got [{{prompt}}]")
        for c in prompt:
            print(c)

print("after")
"#
            ),
        )
        .unwrap();
        let out = Command::cargo_bin("nsl")
            .unwrap()
            .env("NSL_STDLIB_PATH", workspace_root().join("stdlib"))
            .env_remove("NSL_ROLE")
            .current_dir(dir.path())
            .arg("run")
            .arg(&path)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{workers}: run failed:\n{stderr}");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).lines().collect::<Vec<_>>(),
            ["0", "x", "got []", "after"],
            "{workers}: {stderr}"
        );
    }
}

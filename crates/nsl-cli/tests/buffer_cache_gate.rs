//! A program keeps large CPU buffers it frees for its next allocations
//! (`nsl-runtime/src/memory/large.rs`). That must not make it take more memory.
//!
//! Each test builds a program that ends by printing `/proc/self/status`, and
//! reads there how much memory the kernel says it took.

#![cfg(target_os = "linux")]

use std::path::Path;
use std::process::Command;

/// Build `source` and run it, through `prefix` when there is one, and return
/// what it printed. One thread keeps thread stacks out of the figures.
fn run(source: &str, prefix: &str) -> String {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("program.nsl"), source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "program.nsl", "-o", "prog"])
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let out = Command::new("sh")
        .arg("-c")
        .arg(format!("{prefix} exec ./prog"))
        .current_dir(dir.path())
        .env("NSL_CPU_THREADS", "1")
        .env_remove("NSL_CPU_CACHE_MB")
        .output()
        .unwrap();
    assert!(out.status.success(), "{:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

/// The figure of `field` (`VmHWM`, `VmRSS`) in MiB.
fn mib(status: &str, field: &str) -> u64 {
    let line = status.lines().find(|line| line.starts_with(field)).unwrap_or_else(|| panic!("no {field}: {status}"));
    line.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() / 1024
}

/// A tensor of 256 MB of which a few pages are written takes those pages only,
/// also the second time round. Served from a kept buffer and cleared, it took
/// all 256.
#[test]
fn zero_filled_tensors_take_only_what_is_written() {
    let status = run(
        r#"let ids = arange(0.0, 1024.0, 1.0)
let s = 0.0
for i in range(3):
    let e = one_hot(ids, 65536)
    s = s + e[i][i].item()
for i in range(3):
    let e = eye(8192)
    s = s + e[i][i].item()
print(s)
print(read_file("/proc/self/status"))
"#,
        "",
    );
    assert!(status.starts_with("6"), "{status}");
    let peak = mib(&status, "VmHWM:");
    assert!(peak < 150, "peak {peak} MiB");
}

/// Four buffers of 64 MB, freed, and then 320 MB in tensors of 400 KB: what was
/// kept of the four makes room for them. Left kept, the peak passed 550 MB.
#[test]
fn tensors_too_small_to_keep_push_kept_buffers_out() {
    let status = run(
        r#"fn prepare() -> float:
    let a = arange(0.0, 16000000.0, 1.0)
    let b = a + 1.0
    let c = a * 2.0
    let d = b + c
    return sum(d).item() + sum(a).item()
print(prepare())
let xs = [arange(0.0, 100000.0, 1.0) + float(i) for i in range(800)]
print(len(xs))
print(read_file("/proc/self/status"))
"#,
        "",
    );
    let peak = mib(&status, "VmHWM:");
    assert!(peak < 430, "peak {peak} MiB");
}

/// Kept buffers count against `ulimit -v`, where an allocation the cache knows
/// nothing of would fail for them.
#[test]
fn nothing_is_kept_under_an_address_space_limit() {
    let source = r#"fn churn() -> float:
    let s = 0.0
    for i in range(3):
        let a = arange(0.0, 16000000.0, 1.0)
        let b = a + 1.0
        s = s + b[1].item()
    return s
print(churn())
print(read_file("/proc/self/status"))
"#;
    let free = mib(&run(source, ""), "VmRSS:");
    assert!(free > 120, "the two buffers of 64 MB are not kept: {free} MiB");
    let limited = mib(&run(source, "ulimit -v 4000000;"), "VmRSS:");
    assert!(limited < 100, "{limited} MiB with a limit on the address space");
}

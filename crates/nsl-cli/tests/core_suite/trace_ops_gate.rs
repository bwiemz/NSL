//! `nsl run --trace-ops` writes a trace that `nsl debug` reads.
//!
//! The two halves were each tested alone while nothing started the recorder,
//! so a traced run recorded nothing, wrote no file and warned about nothing.

use std::process::{Command, Output};

const SRC: &str = "\
let a = ones([2, 2])
let z = zeros([2, 2])
let s = a + a
let b = s / z
let c = b * a
print(c)
";

fn nsl(dir: &std::path::Path, args: &[&str]) -> Output {
    let stdlib = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(args)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", stdlib)
        .output()
        .expect("nsl runs")
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

#[test]
fn a_traced_run_leaves_a_trace_that_names_the_first_nonfinite_op() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("t.nsl"), SRC).unwrap();

    let run = nsl(dir.path(), &["run", "--trace-ops", "t.nsl"]);
    let out = text(&run);
    assert!(run.status.success(), "{out}");
    assert_eq!(out.matches("NaN/Inf").count(), 1, "one warning, for the first op only:\n{out}");

    let trace = dir.path().join("trace.nsltrace");
    assert!(trace.exists(), "no trace.nsltrace after a traced run:\n{out}");
    let dbg = text(&nsl(dir.path(), &["debug", "trace.nsltrace", "--find-nan"]));
    assert!(dbg.contains("3 ops"), "{dbg}");
    assert!(dbg.contains("NaN/Inf detected at op #1: div"), "{dbg}");
}

#[test]
fn an_untraced_run_writes_no_trace() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("t.nsl"), SRC).unwrap();
    let run = nsl(dir.path(), &["run", "t.nsl"]);
    assert!(run.status.success(), "{}", text(&run));
    assert!(!dir.path().join("trace.nsltrace").exists());
}

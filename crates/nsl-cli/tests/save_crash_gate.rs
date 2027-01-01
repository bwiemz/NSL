//! Crashes of programs that write weights. A value in a saved dict that is not
//! a tensor was a segfault.

use std::process::{Command, Output};

fn run(source: &str) -> (Output, tempfile::TempDir) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("main.nsl"), source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "main.nsl"])
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .current_dir(dir.path())
        .output()
        .expect("spawn nsl");
    (out, dir)
}

/// A float and an int in the dict were both segfaults.
#[test]
fn a_dict_of_numbers_is_refused_when_compiled() {
    for (source, got) in [
        ("save_safetensors({\"b\": 1.5}, \"w.safetensors\")\n", "float"),
        (
            "let f = |x: int| x\nlet d = {\"b\": f(100000)}\nsave_safetensors(d, \"w.safetensors\")\n",
            "int",
        ),
    ] {
        let (out, dir) = run(source);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{source}\n{stderr}");
        let message = format!("`save_safetensors` writes tensors, and this dict's values are {got}");
        assert!(stderr.contains(&message), "{source}\n{stderr}");
        assert!(!dir.path().join("w.safetensors").exists(), "{source}");
    }
}

/// A struct through an untyped parameter, and what an untyped lambda hands
/// back: the compiler knows neither.
#[test]
fn a_value_the_compiler_does_not_know_stops_with_a_message() {
    let through_a_parameter = |saved: &str| {
        format!(
            "struct P:\n    x: int\n\nfn save_it(v):\n    \
             save_safetensors({saved}, \"w.safetensors\")\n\nsave_it(P(1))\n"
        )
    };
    for (source, message) in [
        (through_a_parameter("{\"b\": v}"), "the value under `b` is not a tensor."),
        (through_a_parameter("v"), "the first argument is not a dict of tensors"),
        (
            "let f = |x| x\nsave_safetensors({\"b\": f(none)}, \"w.safetensors\")\n".to_string(),
            "the value under `b` is `none` or zero, not a tensor",
        ),
    ] {
        let (out, dir) = run(&source);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{source}\n{stderr}");
        assert!(stderr.contains(message), "{source}\n{:?}\n{stderr}", out.status);
        assert!(!dir.path().join("w.safetensors").exists(), "{source}");
    }
}

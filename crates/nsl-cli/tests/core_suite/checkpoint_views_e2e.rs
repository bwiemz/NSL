//! `model_save` and `model_load` on fields that are views, and `model_load` in
//! a standalone build. The runtime's byte-for-byte sweep is
//! `nsl-runtime/tests/checkpoint_views.rs`; these are the programs that lost
//! data without a word.

use std::process::Command;

fn run_nsl(tag: &str, src: &str) -> Vec<String> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let tmp = std::env::temp_dir().join(format!("nsl_ckpt_views_e2e_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("temp dir");
    let program = tmp.join("prog.nsl");
    std::fs::write(&program, src).expect("write program");
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .arg(&program)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl run");
    std::fs::remove_dir_all(&tmp).ok();
    assert!(
        out.status.success(),
        "{tag} exited {:?}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_owned)
        .collect()
}

/// Loaded `tensor([3.0, 0.0])`: one element is in memory, and the second was
/// read from past it.
#[test]
fn an_expanded_field_is_saved_with_all_its_elements() {
    let out = run_nsl(
        "expand",
        "\
model M:
    w: Tensor = zeros([2])

let m = M()
m.w = tensor([3.0]).expand([2])
model_save(m, \"expand.nslm\")
let n = M()
model_load(n, \"expand.nslm\")
print(n.w)
",
    );
    assert_eq!(out, ["tensor([3.0, 3.0])"]);
}

/// Loaded `[[0, 2], [1, 3]]`: the file's row-major values went into the
/// field's storage order.
#[test]
fn a_transposed_field_loads_the_saved_values() {
    let out = run_nsl(
        "transpose",
        "\
model M:
    w: Tensor = zeros([2, 2])

let src = M()
src.w = tensor([[0.0, 1.0], [2.0, 3.0]])
model_save(src, \"transpose.nslm\")
let dst = M()
dst.w = zeros([2, 2]).transpose(0, 1)
model_load(dst, \"transpose.nslm\")
print(dst.w)
",
    );
    assert_eq!(out, ["tensor([[0.0, 1.0], [2.0, 3.0]])"]);
}

/// A `--standalone` build printed junk for every f32 field (the f64 bytes it
/// embeds, copied as they are), and gave `z` the values of `a`: the weights
/// are sorted by name, and were handed out in that order.
#[test]
fn a_standalone_build_loads_its_weights_by_name_and_dtype() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let tmp = std::env::temp_dir().join(format!("nsl_ckpt_standalone_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("temp dir");
    std::fs::write(
        tmp.join("prog.nsl"),
        "\
model M:
    z: Tensor = zeros([2])
    a: Tensor = zeros([2, 2]).transpose(0, 1)

let m = M()
model_load(m, \"embedded\")
print(m.z)
print(m.a)
",
    )
    .expect("write program");
    let header = r#"{"z":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[8,24]}}"#;
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend_from_slice(header.as_bytes());
    for v in [1.0f32, 2.0, 10.0, 20.0, 30.0, 40.0] {
        weights.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(tmp.join("w.safetensors"), weights).expect("write weights");

    let exe = tmp.join(if cfg!(windows) { "prog.exe" } else { "prog" });
    let build = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "--standalone", "--embed-weights", "always"])
        .args(["-w", "w.safetensors", "prog.nsl", "-o"])
        .arg(&exe)
        .current_dir(&tmp)
        .env("NSL_STDLIB_PATH", root.join("stdlib"))
        .output()
        .expect("spawn nsl build");
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(&exe)
        .current_dir(&tmp)
        .output()
        .expect("spawn the program");
    std::fs::remove_dir_all(&tmp).ok();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert_eq!(
        stdout.lines().collect::<Vec<_>>(),
        ["tensor([1.0, 2.0])", "tensor([[10.0, 20.0], [30.0, 40.0]])"]
    );
}

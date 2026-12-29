//! `ptxas` assembly gate for the storage-parameterized BF16 dropout KIR
//! kernels (`nsl_dropout_{key,bwd,apply}_{f32,bf16}` and mixed-storage forms).
//!
//! Verifies every `(inp, out)` storage pair across `key`, `bwd`, and `apply`
//! passes KIR verification, emits exact widening/RNE narrowing instructions,
//! and assembles cleanly via `ptxas` for `sm_80` and `sm_120`.

use std::io::Write;
use std::process::{Command, Stdio};

use nsl_kir::kernels::dropout::{
    build_dropout_apply_bf16, build_dropout_apply_st, build_dropout_bwd_bf16, build_dropout_bwd_st,
    build_dropout_key_bf16, build_dropout_key_st, dropout_apply_bf16_ptx, dropout_apply_name,
    dropout_apply_st_ptx, dropout_bwd_bf16_ptx, dropout_bwd_name, dropout_bwd_st_ptx,
    dropout_key_bf16_ptx, dropout_key_name, dropout_key_st_ptx, DROPOUT_APPLY_BF16_NAME,
    DROPOUT_BWD_BF16_NAME, DROPOUT_KEY_BF16_NAME,
};
use nsl_kir::kernels::storage::Storage;
use nsl_kir::kir_verify::verify;

fn ptxas_available() -> bool {
    Command::new("ptxas")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn assemble(ptx: &[u8], arch: &str, label: &str) {
    let slice = if ptx.last() == Some(&0) {
        &ptx[..ptx.len() - 1]
    } else {
        ptx
    };
    let mut child = Command::new("ptxas")
        .args(["--gpu-name", arch, "-o", "/dev/null", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ptxas");
    child.stdin.take().unwrap().write_all(slice).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "ptxas rejected {label} ({arch}):\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn dropout_bf16_and_mixed_storage_kernels_verify_and_assemble() {
    assert_eq!(build_dropout_key_bf16().name, DROPOUT_KEY_BF16_NAME);
    assert_eq!(build_dropout_bwd_bf16().name, DROPOUT_BWD_BF16_NAME);
    assert_eq!(build_dropout_apply_bf16().name, DROPOUT_APPLY_BF16_NAME);

    let have_ptxas = ptxas_available();
    for inp in [Storage::F32, Storage::Bf16] {
        for out in [Storage::F32, Storage::Bf16] {
            let cases = [
                (
                    dropout_key_name(inp, out),
                    build_dropout_key_st(inp, out),
                    dropout_key_st_ptx(inp, out),
                ),
                (
                    dropout_bwd_name(inp, out),
                    build_dropout_bwd_st(inp, out),
                    dropout_bwd_st_ptx(inp, out),
                ),
                (
                    dropout_apply_name(inp, out),
                    build_dropout_apply_st(inp, out),
                    dropout_apply_st_ptx(inp, out),
                ),
            ];
            for (name, ir, ptx) in cases {
                verify(&ir).unwrap_or_else(|e| panic!("{name}: {e:?}"));
                assert_eq!(ir.name, name);
                let text = std::str::from_utf8(&ptx[..ptx.len() - 1]).unwrap();
                assert!(text.contains(&format!(".visible .entry {name}(")), "{name}");
                assert_eq!(
                    text.matches("cvt.f32.bf16").count(),
                    usize::from(inp == Storage::Bf16),
                    "{name}: bf16 widen count"
                );
                assert_eq!(
                    text.matches("cvt.rn.bf16.f32").count(),
                    usize::from(out == Storage::Bf16),
                    "{name}: bf16 RNE store count"
                );
                assert!(!text.contains("fma."), "{name}: must not fuse fma");
                if have_ptxas {
                    for arch in ["sm_80", "sm_120"] {
                        assemble(&ptx, arch, &name);
                    }
                }
            }
        }
    }

    // Convenience bf16 wrappers match the `(Bf16, Bf16)` builders byte-for-byte.
    assert_eq!(
        dropout_key_bf16_ptx(),
        dropout_key_st_ptx(Storage::Bf16, Storage::Bf16)
    );
    assert_eq!(
        dropout_bwd_bf16_ptx(),
        dropout_bwd_st_ptx(Storage::Bf16, Storage::Bf16)
    );
    assert_eq!(
        dropout_apply_bf16_ptx(),
        dropout_apply_st_ptx(Storage::Bf16, Storage::Bf16)
    );
}

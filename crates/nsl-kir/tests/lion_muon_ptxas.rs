//! `ptxas` assembly gate for the fused multi-tensor KIR Lion optimizer kernels
//! (`nsl_fase_fused_lion_multi_f32{,_mbf16}{,_keepmp}`) and the BF16 Muon
//! Newton-Schulz workspace kernels (`nsl_muon_batch_{pack,poly,update}_bf16`).

use std::io::Write;
use std::process::{Command, Stdio};

use nsl_kir::kernels::muon_batch::{build_bf16, ptx_bf16, MuonBatchBf16Op};
use nsl_kir::kernels::optim::{
    build_fase_lion_multi, fase_lion_multi_ptx, lion_multi_kernel_name, FirstMoment, MpTail,
};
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
fn lion_multi_and_muon_bf16_kernels_verify_and_assemble() {
    let have_ptxas = ptxas_available();

    // 1. All 4 fused multi-tensor Lion variants
    for fm in [FirstMoment::F32, FirstMoment::Bf16] {
        for tail in [MpTail::Zero, MpTail::Keep] {
            let name = lion_multi_kernel_name(fm, tail);
            let ir = build_fase_lion_multi(fm, tail);
            verify(&ir).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            assert_eq!(ir.name, name);
            let ptx = fase_lion_multi_ptx(fm, tail);
            let text = std::str::from_utf8(&ptx[..ptx.len() - 1]).unwrap();
            assert!(text.contains(&format!(".visible .entry {name}(")), "{name}");
            // Exact .rn arithmetic, zero fma, flat-grid (no %ntid).
            assert!(!text.contains("fma."), "{name}: must not emit fma");
            assert!(!text.contains("%ntid"), "{name}: must use flat-grid bbtab");
            assert_eq!(text.matches("mul.rn.f32").count(), 7, "{name}: 7 mul.rn.f32");
            assert_eq!(text.matches("add.rn.f32").count(), 3, "{name}: 3 add.rn.f32");
            assert_eq!(
                text.matches("cvt.f32.bf16").count(),
                usize::from(fm == FirstMoment::Bf16),
                "{name}: m widen count"
            );
            assert_eq!(
                text.matches("cvt.rn.bf16.f32").count(),
                usize::from(fm == FirstMoment::Bf16),
                "{name}: m RNE store count"
            );
            // f32 stores: theta + (m if F32) + (mp zero if Zero)
            let want_f32_st = 1 + usize::from(fm == FirstMoment::F32) + usize::from(tail == MpTail::Zero);
            assert_eq!(text.matches("st.global.f32 ").count(), want_f32_st, "{name}: st.global.f32");
            if have_ptxas {
                for arch in ["sm_80", "sm_120"] {
                    assemble(&ptx, arch, &name);
                }
            }
        }
    }

    // 2. All 3 BF16 Muon Newton-Schulz workspace kernels
    for op in MuonBatchBf16Op::ALL {
        let name = op.kernel_name();
        let ir = build_bf16(op);
        verify(&ir).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(ir.name, name);
        let ptx = ptx_bf16(op);
        let text = std::str::from_utf8(&ptx[..ptx.len() - 1]).unwrap();
        assert!(text.contains(&format!(".visible .entry {name}(")), "{name}");
        assert!(!text.contains("fma."), "{name}: must not emit fma");
        match op {
            MuonBatchBf16Op::Pack => {
                assert_eq!(text.matches("cvt.rn.bf16.f32").count(), 1, "{name}");
                assert_eq!(text.matches("cvt.f32.bf16").count(), 0, "{name}");
            }
            MuonBatchBf16Op::Poly => {
                assert_eq!(text.matches("cvt.f32.bf16").count(), 2, "{name}");
                assert_eq!(text.matches("cvt.rn.bf16.f32").count(), 1, "{name}");
            }
            MuonBatchBf16Op::Update => {
                assert_eq!(text.matches("cvt.f32.bf16").count(), 1, "{name}");
                assert_eq!(text.matches("cvt.rn.bf16.f32").count(), 0, "{name}");
            }
        }
        if have_ptxas {
            for arch in ["sm_80", "sm_120"] {
                assemble(&ptx, arch, name);
            }
        }
    }
}

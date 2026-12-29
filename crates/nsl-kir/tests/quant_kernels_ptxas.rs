//! `ptxas` assembly verification for all 5 new quantization KIR kernel modules:
//! - `fp8_quant` (absmax, quant_rows, quant_cols_t, fake_round — E4M3/E5M2 × F32/BF16)
//! - `nvfp4_quant` (Rows, ColsT, Both × F32/BF16)
//! - `quant_gemm` (W4A16 GEMV/GEMM, W8A16 GEMV, FP8 GEMV × F32/BF16, GPU Int4/Int8/Fp8 packers)
//! - `kv_cache` (post-RoPE KV writers + paged GQA decode attention × FP16/FP8_E4M3/INT8)
//! - `fake_quant` (QAT STE forward & backward × Int8/Int4/Ternary158/Fp8E4m3/Fp4E2m1)
//!
//! Non-FP8 kernels assemble on `sm_80`, `sm_89`, and `sm_120`; FP8/NVFP4 kernels
//! (which emit PTX 8.1 `cvt.rn.satfinite.{e4m3x2,e5m2x2}.f32` / `cvt.rn.f16x2.*`)
//! assemble on `sm_89` and `sm_120`.

use std::io::Write;
use std::process::{Command, Stdio};

use nsl_kir::kernels::fake_quant::{self, FakeQuantKernelMode};
use nsl_kir::kernels::fp8_quant::{self, Fp8Format};
use nsl_kir::kernels::kv_cache::{self, KvKernelDtype};
use nsl_kir::kernels::nvfp4_quant::{self, Nvfp4Quant};
use nsl_kir::kernels::quant_gemm::{self, PackDtype};
use nsl_kir::kernels::storage::Storage;

fn find_ptxas() -> Option<String> {
    for name in ["ptxas", "ptxas.exe"] {
        if Command::new(name)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok()
        {
            return Some(name.to_string());
        }
    }
    None
}

fn assemble(ptxas: &str, ptx: &str, gpu: &str) -> Result<(), String> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let cubin = std::env::temp_dir().join(format!(
        "nsl_quant_kir_{}_{}.cubin",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let mut child = Command::new(ptxas)
        .args(["--gpu-name", gpu, "-o"])
        .arg(&cubin)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn ptxas: {e}"))?;
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(ptx.as_bytes())
        .map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&cubin);
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

fn check_batch(ptxas: &str, kernels: &[(&str, String, &[&str])]) {
    let mut failures = Vec::new();
    for (name, ptx, gpus) in kernels {
        for &gpu in *gpus {
            if let Err(e) = assemble(ptxas, ptx, gpu) {
                failures.push(format!("{name} on {gpu}:\n{e}"));
            }
        }
    }
    assert!(failures.is_empty(), "ptxas failures:\n\n{}", failures.join("\n\n"));
}

#[test]
fn all_five_quantization_kir_modules_assemble_cleanly_on_ptxas() {
    let Some(ptxas) = find_ptxas() else {
        eprintln!("ptxas not on PATH; skipping assembly verification");
        return;
    };

    let mut kernels: Vec<(&str, String, &[&str])> = Vec::new();

    // 1. fp8_quant
    for s in Storage::ALL {
        kernels.push((fp8_quant::absmax_kernel_name(s), fp8_quant::emit_absmax_ptx(s), &["sm_80", "sm_89", "sm_120"]));
        for f in Fp8Format::ALL {
            kernels.push((fp8_quant::quant_rows_kernel_name(f, s), fp8_quant::emit_quant_rows_ptx(f, s), &["sm_89", "sm_120"]));
            kernels.push((fp8_quant::quant_cols_t_kernel_name(f, s), fp8_quant::emit_quant_cols_t_ptx(f, s), &["sm_89", "sm_120"]));
        }
    }
    for f in Fp8Format::ALL {
        kernels.push((fp8_quant::fake_round_kernel_name(f), fp8_quant::emit_fake_round_ptx(f), &["sm_89", "sm_120"]));
    }

    // 2. nvfp4_quant
    for mode in Nvfp4Quant::ALL {
        for s in Storage::ALL {
            kernels.push((mode.kernel_name(s), nvfp4_quant::emit_ptx(mode, s), &["sm_89", "sm_120"]));
        }
    }

    // 3. quant_gemm
    for act in Storage::ALL {
        kernels.push((quant_gemm::gemv_w4a16_name(act), quant_gemm::emit_gemv_w4a16_ptx(act), &["sm_80", "sm_89", "sm_120"]));
        kernels.push((quant_gemm::gemm_w4a16_name(act), quant_gemm::emit_gemm_w4a16_ptx(act), &["sm_80", "sm_89", "sm_120"]));
        kernels.push((quant_gemm::gemv_w8a16_name(act), quant_gemm::emit_gemv_w8a16_ptx(act), &["sm_80", "sm_89", "sm_120"]));
        kernels.push((quant_gemm::gemv_fp8_name(act), quant_gemm::emit_gemv_fp8_ptx(act), &["sm_89", "sm_120"]));
    }
    for dt in PackDtype::ALL {
        let gpus: &[&str] = match dt {
            PackDtype::Fp8E4m3 => &["sm_89", "sm_120"],
            _ => &["sm_80", "sm_89", "sm_120"],
        };
        kernels.push((dt.pack_kernel_name(), quant_gemm::emit_pack_gpu_ptx(dt), gpus));
    }

    // 4. kv_cache
    for dt in KvKernelDtype::ALL {
        let gpus: &[&str] = match dt {
            KvKernelDtype::Fp8E4m3 => &["sm_89", "sm_120"],
            _ => &["sm_80", "sm_89", "sm_120"],
        };
        kernels.push((dt.write_kernel_name(), kv_cache::emit_kv_rope_write_ptx(dt), gpus));
        kernels.push((dt.attn_kernel_name(), kv_cache::emit_paged_decode_attn_ptx(dt), gpus));
    }

    // 5. fake_quant
    for mode in FakeQuantKernelMode::ALL {
        let gpus: &[&str] = match mode {
            FakeQuantKernelMode::Fp8E4m3 => &["sm_89", "sm_120"],
            _ => &["sm_80", "sm_89", "sm_120"],
        };
        kernels.push((mode.fwd_kernel_name(), fake_quant::emit_fwd_ptx(mode), gpus));
        kernels.push((mode.bwd_kernel_name(), fake_quant::emit_bwd_ptx(mode), &["sm_80", "sm_89", "sm_120"]));
    }

    check_batch(&ptxas, &kernels);
}

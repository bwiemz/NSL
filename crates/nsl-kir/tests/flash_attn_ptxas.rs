//! PTX assembly & register-pressure gate for the overhauled KIR FlashAttention
//! variants (native BF16 MMA, `cp.async` double-buffered SMEM pipelining,
//! low-register `head_dim = 128` backward, packed `segment_ids` tile-skip) and
//! the shared KIR FP8/async ops (`CpAsyncZfill`, `PackE5m2x4`, `UnpackE4m3x2`,
//! `UnpackE5m2x2`).
//!
//! When `ptxas` is on `PATH`, every variant is assembled with `ptxas -v` on
//! both `sm_80` (Ampere floor) and `sm_120` (Blackwell flagship), printing
//! `"ptxas accepted ..."` and asserting register & spill budgets for
//! `head_dim = 128` backward.

use std::io::Write;
use std::process::{Command, Stdio};

use nsl_kir::backend_ptx::lower_kir_to_ptx;
use nsl_kir::kernel_ir::{
    AddressSpace, ConstValue, KernelIR, KirBuilder, KirConst, KirOp, KirTerminator, KirType,
    MmaOperandTy, SmemLayout, SmemRegion,
};
use nsl_kir::kernels::flash_attn::{bwd, fwd};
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

#[derive(Debug, Default)]
struct PtxasStats {
    regs: Option<u32>,
    spill_stores: u32,
    spill_loads: u32,
    smem_bytes: u32,
}

fn parse_ptxas_stats(stderr: &str) -> PtxasStats {
    let mut s = PtxasStats::default();
    for line in stderr.lines() {
        // e.g. "ptxas info    : Used 168 registers, used 1 barriers, 32768 bytes smem"
        if let Some(pos) = line.find("Used ")
            && let Some(end) = line[pos + 5..].find(" registers")
            && let Ok(r) = line[pos + 5..pos + 5 + end].trim().parse::<u32>()
        {
            s.regs = Some(r);
        }
        // e.g. "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
        if let Some(pos) = line.find(" bytes spill stores") {
            let prefix = &line[..pos];
            if let Some(num) = prefix.split_whitespace().last()
                && let Ok(v) = num.parse::<u32>()
            {
                s.spill_stores = v;
            }
        }
        if let Some(pos) = line.find(" bytes spill loads") {
            let prefix = &line[..pos];
            if let Some(num) = prefix.split_whitespace().last()
                && let Ok(v) = num.parse::<u32>()
            {
                s.spill_loads = v;
            }
        }
        if let Some(pos) = line.find(" bytes smem") {
            let prefix = &line[..pos];
            if let Some(num) = prefix.split_whitespace().last()
                && let Ok(v) = num.parse::<u32>()
            {
                s.smem_bytes = v;
            }
        }
    }
    s
}

fn assemble_verbose(ptxas: &str, ptx_bytes: &[u8], sm_arch: &str) -> Result<PtxasStats, String> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let cubin = std::env::temp_dir().join(format!(
        "nsl_fa_ptxas_{sm_arch}_{}_{}.cubin",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let mut child = Command::new(ptxas)
        .args(["--gpu-name", sm_arch, "-v", "-o"])
        .arg(&cubin)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn ptxas: {e}"))?;
    let text = if ptx_bytes.last() == Some(&0) {
        &ptx_bytes[..ptx_bytes.len() - 1]
    } else {
        ptx_bytes
    };
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(text)
        .map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&cubin);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if out.status.success() {
        Ok(parse_ptxas_stats(&stderr))
    } else {
        Err(stderr)
    }
}

#[test]
fn flash_attn_bf16mma_cpasync_packed_variants_verify_and_assemble() {
    let ptxas = find_ptxas();
    if ptxas.is_none() {
        eprintln!("ptxas not found; checking KIR verification and PTX mnemonics only");
    }

    let mut checked = 0usize;
    for hd in fwd::FwdConfig::HEAD_DIMS {
        // Atomic-free BF16 MMA pre-pass (both layouts).
        for bshd in [false, true] {
            let pre = bwd::BwdConfig::pre_only(hd)
                .with_io(Storage::Bf16)
                .with_bshd(bshd)
                .with_mma_ty(MmaOperandTy::Bf16);
            let ir = bwd::build_pre(pre);
            assert_eq!(ir.verify(), Ok(()), "{}", pre.pre_kernel_name());
            let ptx = bwd::pre_ptx(pre);
            let text = String::from_utf8_lossy(&ptx);
            assert!(
                !text.contains("red.global.max"),
                "BF16 MMA pre-pass must be atomic-free:\n{text}"
            );
            if let Some(p) = &ptxas {
                for arch in ["sm_80", "sm_120"] {
                    let st = assemble_verbose(p, &ptx, arch)
                        .unwrap_or_else(|e| panic!("{} ({arch}): {e}", pre.pre_kernel_name()));
                    println!(
                        "ptxas accepted {} ({arch}): regs={:?} spill=({}/{}) smem={}",
                        pre.pre_kernel_name(),
                        st.regs,
                        st.spill_stores,
                        st.spill_loads,
                        st.smem_bytes
                    );
                }
            }
            checked += 1;
        }

        for causal in [false, true] {
            for bshd in [false, true] {
                for (pipelined, packed) in [(false, false), (true, false), (true, true), (false, true)] {
                    // Forward
                    let fcfg = fwd::FwdConfig::new(hd, causal)
                        .with_io(Storage::Bf16)
                        .with_lpt(causal)
                        .with_bshd(bshd)
                        .with_mma_ty(MmaOperandTy::Bf16)
                        .with_pipelined(pipelined)
                        .with_packed(packed);
                    let fir = fwd::build(fcfg);
                    assert_eq!(fir.verify(), Ok(()), "{}", fcfg.kernel_name());
                    let fptx = fwd::ptx(fcfg);
                    let ftext = String::from_utf8_lossy(&fptx);
                    assert!(
                        ftext.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
                        "{}: missing native bf16 MMA",
                        fcfg.kernel_name()
                    );
                    assert!(
                        !ftext.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"),
                        "{}: must not emit f16 MMA",
                        fcfg.kernel_name()
                    );
                    assert_eq!(
                        ftext.contains("cp.async.cg.shared.global"),
                        pipelined,
                        "{}: cp.async mismatch",
                        fcfg.kernel_name()
                    );
                    assert_eq!(
                        ftext.contains("param_seg_ids"),
                        packed,
                        "{}: packed param mismatch",
                        fcfg.kernel_name()
                    );
                    if let Some(p) = &ptxas {
                        for arch in ["sm_80", "sm_120"] {
                            let st = assemble_verbose(p, &fptx, arch)
                                .unwrap_or_else(|e| panic!("{} ({arch}): {e}", fcfg.kernel_name()));
                            println!(
                                "ptxas accepted {} ({arch}): regs={:?} spill=({}/{}) smem={}",
                                fcfg.kernel_name(),
                                st.regs,
                                st.spill_stores,
                                st.spill_loads,
                                st.smem_bytes
                            );
                        }
                    }
                    checked += 1;

                    // Backward dQ & dK/dV
                    let bcfg = bwd::BwdConfig::new(hd, causal)
                        .with_io(Storage::Bf16)
                        .with_lpt(causal)
                        .with_bshd(bshd)
                        .with_mma_ty(MmaOperandTy::Bf16)
                        .with_pipelined(pipelined)
                        .with_packed(packed);
                    if hd == 128 {
                        assert_eq!(bcfg.dq_min_ctas, 2, "hd=128 BF16 MMA dQ defaults to 2 CTAs/SM");
                        assert_eq!(bcfg.dkdv_min_ctas, 2, "hd=128 BF16 MMA dK/dV defaults to 2 CTAs/SM");
                    }
                    for (label, name, ir, ptx) in [
                        ("dQ", bcfg.dq_kernel_name(), bwd::build_dq(bcfg), bwd::dq_ptx(bcfg)),
                        ("dK/dV", bcfg.dkdv_kernel_name(), bwd::build_dkdv(bcfg), bwd::dkdv_ptx(bcfg)),
                    ] {
                        assert_eq!(ir.verify(), Ok(()), "{name}");
                        let text = String::from_utf8_lossy(&ptx);
                        assert!(
                            text.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
                            "{name}: missing native bf16 MMA"
                        );
                        assert!(
                            !text.contains("0f477FE000"),
                            "{name}: BF16 MMA backward must not clamp dS to F16_MAX (65504.0)"
                        );
                        assert!(
                            !text.contains("param_gmax"),
                            "{name}: BF16 MMA backward must not take gmax"
                        );
                        assert_eq!(
                            text.contains("cp.async.cg.shared.global"),
                            pipelined,
                            "{name}: cp.async mismatch"
                        );
                        assert_eq!(
                            text.contains("param_seg_ids"),
                            packed,
                            "{name}: packed param mismatch"
                        );
                        if let Some(p) = &ptxas {
                            for arch in ["sm_80", "sm_120"] {
                                let st = assemble_verbose(p, &ptx, arch)
                                    .unwrap_or_else(|e| panic!("{name} ({arch}): {e}"));
                                println!(
                                    "ptxas accepted {label} {name} ({arch}): regs={:?} spill=({}/{}) smem={}",
                                    st.regs, st.spill_stores, st.spill_loads, st.smem_bytes
                                );
                                // Target budget for hd=128 BF16 MMA cp.async backward:
                                // <= 168 regs/thread and 0 spill bytes!
                                if hd == 128 && pipelined && !packed {
                                    let regs = st.regs.expect("ptxas -v reports register count");
                                    assert!(
                                        regs <= 168,
                                        "{name} ({arch}): used {regs} regs (budget <= 168)"
                                    );
                                    assert_eq!(
                                        st.spill_stores, 0,
                                        "{name} ({arch}): spilled {} store bytes",
                                        st.spill_stores
                                    );
                                    assert_eq!(
                                        st.spill_loads, 0,
                                        "{name} ({arch}): spilled {} load bytes",
                                        st.spill_loads
                                    );
                                }
                            }
                        }
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked >= 100, "checked {checked} flash_attn variants");
}

#[test]
fn shared_kir_fp8_pack_unpack_and_cp_async_zfill_assemble() {
    let Some(ptxas) = find_ptxas() else {
        eprintln!("ptxas not found; skipping");
        return;
    };

    // 1. CpAsyncZfill (sm_80 + sm_120)
    let cp_ir: KernelIR = {
        let mut b = KirBuilder::new("kir_cp_async_zfill_gate");
        let src = b.add_param(
            "src",
            KirType::Ptr(Box::new(KirType::Bf16), AddressSpace::Global),
            AddressSpace::Global,
        );
        let out = b.add_param(
            "out",
            KirType::Ptr(Box::new(KirType::U32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let sz = b.add_param("sz", KirType::U32, AddressSpace::Local);
        b.set_smem_layout(SmemLayout {
            regions: vec![SmemRegion {
                name: "buf".into(),
                bytes: 64,
                align: 16,
                elem: MmaOperandTy::Bf16.fragment_ty(),
            }],
            dynamic: false,
        });
        let e = b.new_block();
        b.set_block(e);
        let smem = b.new_typed_var(KirType::Ptr(
            Box::new(MmaOperandTy::Bf16.fragment_ty()),
            AddressSpace::Shared,
        ));
        b.emit(KirOp::SharedRegion { dst: smem, region: 0 });
        b.emit(KirOp::CpAsyncZfill { dst: smem, src, bytes: 16, src_size: sz });
        b.emit(KirOp::CpAsyncCommit);
        b.emit(KirOp::CpAsyncWait { pending: 0 });
        b.emit(KirOp::Barrier);
        let s_u32 = b.new_typed_var(KirType::Ptr(Box::new(KirType::U32), AddressSpace::Shared));
        b.emit(KirOp::Bitcast(s_u32, smem));
        let v = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Load(v, s_u32, AddressSpace::Shared));
        b.emit(KirOp::Store(out, v, AddressSpace::Global));
        b.terminate(KirTerminator::Return);
        b.finalize()
    };
    assert_eq!(cp_ir.verify(), Ok(()));
    let cp_ptx = lower_kir_to_ptx(&cp_ir);
    for arch in ["sm_80", "sm_120"] {
        assemble_verbose(&ptxas, &cp_ptx, arch)
            .unwrap_or_else(|e| panic!("cp_async_zfill ({arch}): {e}"));
        println!("ptxas accepted kir_cp_async_zfill_gate ({arch})");
    }

    // 2. PackE5m2x4 + UnpackE4m3x2 + UnpackE5m2x2 (sm_89 + sm_120)
    let fp8_ir: KernelIR = {
        let mut b = KirBuilder::new("kir_fp8_ops_gate");
        let in_f = b.add_param(
            "in_f",
            KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let out_u = b.add_param(
            "out_u",
            KirType::Ptr(Box::new(KirType::U32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let out_f = b.add_param(
            "out_f",
            KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let e = b.new_block();
        b.set_block(e);
        let mut vals = [0; 4];
        for (i, slot) in vals.iter_mut().enumerate() {
            let idx = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Const(idx, KirConst { ty: KirType::U32, value: ConstValue::U32(i as u32) }));
            let p = b.new_typed_var(KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
            b.emit(KirOp::PtrOffset(p, in_f, idx));
            let v = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Load(v, p, AddressSpace::Global));
            *slot = v;
        }
        let packed = b.new_typed_var(KirType::U32);
        b.emit(KirOp::PackE5m2x4 { dst: packed, vals });
        b.emit(KirOp::Store(out_u, packed, AddressSpace::Global));
        let e4_0 = b.new_typed_var(KirType::F32);
        let e4_1 = b.new_typed_var(KirType::F32);
        b.emit(KirOp::UnpackE4m3x2 { dst: [e4_0, e4_1], src: packed });
        let e5_0 = b.new_typed_var(KirType::F32);
        let e5_1 = b.new_typed_var(KirType::F32);
        b.emit(KirOp::UnpackE5m2x2 { dst: [e5_0, e5_1], src: packed });
        let s0 = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Add(s0, e4_0, e4_1));
        let s1 = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Add(s1, e5_0, e5_1));
        let sum = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Add(sum, s0, s1));
        b.emit(KirOp::Store(out_f, sum, AddressSpace::Global));
        b.terminate(KirTerminator::Return);
        b.finalize()
    };
    assert_eq!(fp8_ir.verify(), Ok(()));
    let fp8_ptx = lower_kir_to_ptx(&fp8_ir);
    for arch in ["sm_89", "sm_120"] {
        assemble_verbose(&ptxas, &fp8_ptx, arch)
            .unwrap_or_else(|e| panic!("fp8_ops ({arch}): {e}"));
        println!("ptxas accepted kir_fp8_ops_gate ({arch})");
    }
}

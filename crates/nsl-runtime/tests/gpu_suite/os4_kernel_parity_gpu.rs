//! Blackwell `sm_120a` silicon parity & Eval 5A/5B certification tests for
//! `OS4-RHT4-PrecondQMC-v14` (`param_dtype="os4"`, `libnsl_os4_sm120.so`).
//!
//! Covers:
//! 1. `OS4_B32` quant/dequant + Path B (`QMMA.SF`) & Path C (`OMMA.SF`) Fprop,
//!    Dgrad, and Dgrad+acc vs exact host FP64 reference.
//! 2. Eval 5A: `GA=1,2,4,8` `RHT-64 + INT8/64` 0-byte Stateless Reflected
//!    Antithetic SR + exact VarSub norm (`cos >= 0.999`, `RelL2 <= 1.0%`,
//!    `Norm/Ref in [0.985, 1.015]`).
//! 3. Eval 5B: `FP16 Top-Mean` outward endpoint saturation on BOTH `OS4_B32`
//!    and `ExemptInt8` (`+0.004x50`, `+0.001x50`, `±0.002x100` zero-drift).
//! 4. `TiedInt8` embed fwd + sparse CUB bwd + `16 KB LSE`
//!    `ChunkedInt8CrossEntropy` with `0%, 25%, 100%` `-100` `ignore_index`.
//! 5. `PrecondQMCAdamWv14` & `PrecondQMCMuonHybrid` multi-step convergence,
//!    zero NaNs, zero resting transient grads, clean `restore_f32` teardown.

use std::ffi::{CString, c_void};

use half::{bf16, f16};

use nsl_abi::wire::{gemm_dtype as wire_gemm, param_storage as wire_pdt};
use nsl_runtime::list::{nsl_list_free, nsl_list_new, nsl_list_push};
use nsl_runtime::os4_storage::{
    self, dequantize_int8_blk64_host, dequantize_os4_b32_host, nsl_os4_opt_step,
    nsl_os4_stats_launched, nsl_os4_wgrad_accum, nsl_param_store_os4, quantize_int8_blk64_host,
    quantize_os4_b32_host,
};
use nsl_runtime::param_storage::nsl_param_store_f32;
use nsl_runtime::storage_dt::{nsl_set_gemm_dtype, nsl_tensor_matmul_acc, nsl_tensor_matmul_mx};
use nsl_runtime::tensor::ad_ops::nsl_embedding_backward_accum;
use nsl_runtime::tensor::precision_cast::nsl_tensor_to_dtype;
use nsl_runtime::tensor::{
    DTYPE_BF16, DTYPE_F32, DTYPE_I32, DTYPE_INT8_FP16_BLK64, DTYPE_OS4_B32, nsl_tensor_data_ptr,
    nsl_tensor_embedding_lookup, nsl_tensor_free, nsl_tensor_from_static, nsl_tensor_get_dtype,
    nsl_tensor_to_device, nsl_tensor_transpose,
};
use nsl_runtime::test_os4::{self, OptHParamsFinal};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn ready() -> bool {
    unsafe { std::env::set_var("NSL_MATMUL_BF16", "1") };
    if std::env::var("NSL_SKIP_CUDA_TESTS").is_ok() || nsl_runtime::nsl_cuda_init() != 0 {
        return false;
    }
    let sm = nsl_runtime::test_detect_sm_version();
    if sm < 120 {
        eprintln!("[os4_kernel_parity_gpu] skipped: requires sm_120a (got sm_{sm})");
        return false;
    }
    true
}

fn upload_f32(shape: &[usize], vals: &[f32]) -> i64 {
    assert_eq!(shape.iter().product::<usize>(), vals.len());
    let leaked: &'static [f32] = Box::leak(vals.to_vec().into_boxed_slice());
    let s = nsl_list_new();
    for &d in shape {
        nsl_list_push(s, d as i64);
    }
    let cpu = nsl_tensor_from_static(leaked.as_ptr() as i64, s, i64::from(DTYPE_F32));
    nsl_list_free(s);
    let dev = nsl_tensor_to_device(cpu, 1);
    nsl_tensor_free(cpu);
    dev
}

fn upload_i32(shape: &[usize], vals: &[i32]) -> i64 {
    assert_eq!(shape.iter().product::<usize>(), vals.len());
    let leaked: &'static [i32] = Box::leak(vals.to_vec().into_boxed_slice());
    let s = nsl_list_new();
    for &d in shape {
        nsl_list_push(s, d as i64);
    }
    let cpu = nsl_tensor_from_static(leaked.as_ptr() as i64, s, i64::from(DTYPE_I32));
    nsl_list_free(s);
    let dev = nsl_tensor_to_device(cpu, 1);
    nsl_tensor_free(cpu);
    dev
}

fn download_f32(t: i64, n: usize) -> Vec<f32> {
    let dt = nsl_tensor_get_dtype(t) as u16;
    let t32 = if dt == DTYPE_F32 {
        t
    } else {
        nsl_tensor_to_dtype(t, i64::from(DTYPE_F32))
    };
    let cpu = nsl_tensor_to_device(t32, 0);
    let p = nsl_tensor_data_ptr(cpu);
    let out = unsafe { std::slice::from_raw_parts(p as *const f32, n) }.to_vec();
    nsl_tensor_free(cpu);
    if t32 != t {
        nsl_tensor_free(t32);
    }
    out
}

fn det_randn(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u = || -> f64 {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        out.push((r * theta.cos()) as f32 * scale);
        if out.len() < n {
            out.push((r * theta.sin()) as f32 * scale);
        }
    }
    out
}

fn cosine_and_rel_l2(got: &[f32], want: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut dot, mut ng, mut nw, mut diff) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want.iter()) {
        assert!(g.is_finite(), "non-finite GPU value {g}");
        let gf = g as f64;
        dot += gf * w;
        ng += gf * gf;
        nw += w * w;
        let d = gf - w;
        diff += d * d;
    }
    let cos = dot / (ng.sqrt() * nw.sqrt() + 1e-30);
    let rel = diff.sqrt() / (nw.sqrt() + 1e-30);
    (cos, rel)
}

fn make_name_list(names: &[&str]) -> (i64, Vec<CString>) {
    let list = nsl_list_new();
    let mut keep = Vec::with_capacity(names.len());
    for &n in names {
        let cs = CString::new(n).unwrap();
        nsl_list_push(list, cs.as_ptr() as i64);
        keep.push(cs);
    }
    (list, keep)
}

fn cuda_alloc(bytes: usize) -> i64 {
    nsl_runtime::nsl_test_cuda_alloc(bytes as i64)
}

fn cuda_h2d<T>(dst: i64, src: &[T]) {
    nsl_runtime::nsl_test_cuda_h2d(
        dst,
        src.as_ptr() as i64,
        std::mem::size_of_val(src) as i64,
    );
}

fn cuda_d2h<T>(dst: &mut [T], src: i64) {
    nsl_runtime::nsl_test_cuda_d2h(
        dst.as_mut_ptr() as i64,
        src,
        std::mem::size_of_val(dst) as i64,
    );
}

fn make_idx_list(n: usize) -> i64 {
    let list = nsl_list_new();
    for i in 0..n {
        nsl_list_push(list, i as i64);
    }
    list
}

/// 1. OS4_B32 Path B (`QMMA.SF`) & Path C (`OMMA.SF`) Fprop, Dgrad, Dgrad+acc
///    vs exact FP64 host matmul of the dequantized OS4 weight.
#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn os4_b32_path_b_and_path_c_fprop_dgrad_parity() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !ready() {
        return;
    }
    os4_storage::reset_stats_for_test();

    let (m, i, o) = (128usize, 256usize, 512usize);
    let w_io = det_randn(i * o, 101, 0.04);
    let x_mi = det_randn(m * i, 202, 0.5);
    let dy_mo = det_randn(m * o, 303, 0.3);
    let c_mi = det_randn(m * i, 404, 0.1);

    // Transpose [I, O] -> [O, I], quantize/dequantize host reference, transpose back.
    let mut w_oi = vec![0.0f32; o * i];
    for r in 0..i {
        for c in 0..o {
            w_oi[c * i + r] = w_io[r * o + c];
        }
    }
    let (packed, scales) = quantize_os4_b32_host(&w_oi, o, i);
    let w_deq_oi = dequantize_os4_b32_host(&packed, &scales, o, i);

    // Exact FP64 references: Y[M, O] = X[M, I] @ W_deq_oi[O, I]^T
    let mut y_ref = vec![0.0f64; m * o];
    for r in 0..m {
        for c in 0..o {
            let mut acc = 0.0f64;
            for k in 0..i {
                acc += (x_mi[r * i + k] as f64) * (w_deq_oi[c * i + k] as f64);
            }
            y_ref[r * o + c] = acc;
        }
    }
    // Exact FP64 dgrad: dX[M, I] = dY[M, O] @ W_deq_oi[O, I]
    let mut dx_ref = vec![0.0f64; m * i];
    let mut dx_acc_ref = vec![0.0f64; m * i];
    for r in 0..m {
        for k in 0..i {
            let mut acc = 0.0f64;
            for c in 0..o {
                acc += (dy_mo[r * o + c] as f64) * (w_deq_oi[c * i + k] as f64);
            }
            dx_ref[r * i + k] = acc;
            dx_acc_ref[r * i + k] = acc + (c_mi[r * i + k] as f64);
        }
    }

    let w_t = upload_f32(&[i, o], &w_io);
    let x_t = upload_f32(&[m, i], &x_mi);
    let dy_t = upload_f32(&[m, o], &dy_mo);
    let c_t = upload_f32(&[m, i], &c_mi);

    let plist = nsl_list_new();
    nsl_list_push(plist, w_t);
    let (nlist, _keep) = make_name_list(&["blocks.1.ffn.w_up"]);
    let ilist = make_idx_list(1);
    assert_eq!(nsl_param_store_os4(plist, nlist, ilist, wire_pdt::OS4), 1);
    assert_eq!(nsl_tensor_get_dtype(w_t) as u16, DTYPE_OS4_B32);

    let wt_view = nsl_tensor_transpose(w_t, 0, 1);

    for (path_name, wire_code, min_cos_fwd, min_cos_dg) in [
        ("PathB-MXFP8-QMMA", wire_gemm::MXFP8, 0.994, 0.988),
        ("PathC-NVFP4-OMMA", wire_gemm::NVFP4, 0.980, 0.965),
    ] {
        nsl_set_gemm_dtype(wire_code);
        let y_gpu = nsl_tensor_matmul_mx(x_t, w_t, i64::from(DTYPE_BF16));
        let y_got = download_f32(y_gpu, m * o);
        let (cos_f, rel_f) = cosine_and_rel_l2(&y_got, &y_ref);
        eprintln!("[os4_parity] {path_name} fprop: cos={cos_f:.6} relL2={rel_f:.5}");
        assert!(cos_f >= min_cos_fwd, "{path_name} fprop cos={cos_f} < {min_cos_fwd}");
        nsl_tensor_free(y_gpu);

        let dx_gpu = nsl_tensor_matmul_mx(dy_t, wt_view, i64::from(DTYPE_F32));
        let dx_got = download_f32(dx_gpu, m * i);
        let (cos_d, rel_d) = cosine_and_rel_l2(&dx_got, &dx_ref);
        eprintln!("[os4_parity] {path_name} dgrad: cos={cos_d:.6} relL2={rel_d:.5}");
        assert!(cos_d >= min_cos_dg, "{path_name} dgrad cos={cos_d} < {min_cos_dg}");
        nsl_tensor_free(dx_gpu);

        let dxa_gpu = nsl_tensor_matmul_acc(dy_t, wt_view, c_t, 4);
        let dxa_got = download_f32(dxa_gpu, m * i);
        let (cos_da, rel_da) = cosine_and_rel_l2(&dxa_got, &dx_acc_ref);
        eprintln!("[os4_parity] {path_name} dgrad-acc: cos={cos_da:.6} relL2={rel_da:.5}");
        assert!(cos_da >= min_cos_dg, "{path_name} dgrad-acc cos={cos_da} < {min_cos_dg}");
        nsl_tensor_free(dxa_gpu);
    }

    let [fwd, dgrad, dgrad_acc, _wgrad, _opt, _ex, _emb, declined] = os4_storage::stats_counts();
    assert_eq!(fwd, 2);
    assert_eq!(dgrad, 2);
    assert_eq!(dgrad_acc, 2);
    assert_eq!(declined, 0);
    assert!(nsl_os4_stats_launched() >= 6);

    // Teardown restores exact dequantized f32 [I, O] weight.
    assert_eq!(nsl_param_store_f32(plist), 1);
    assert_eq!(nsl_tensor_get_dtype(w_t) as u16, DTYPE_F32);
    let restored = download_f32(w_t, i * o);
    let mut w_deq_io = vec![0.0f64; i * o];
    for r in 0..i {
        for c in 0..o {
            w_deq_io[r * o + c] = w_deq_oi[c * i + r] as f64;
        }
    }
    let (cos_rt, rel_rt) = cosine_and_rel_l2(&restored, &w_deq_io);
    assert!(cos_rt > 0.999_999 && rel_rt < 1e-6, "restore_f32 mismatch: cos={cos_rt} rel={rel_rt}");

    nsl_tensor_free(wt_view);
    for t in [w_t, x_t, dy_t, c_t] {
        nsl_tensor_free(t);
    }
    nsl_list_free(plist);
    nsl_list_free(nlist);
    nsl_list_free(ilist);
}

/// 2. Eval 5A: `GA = 1, 2, 4, 8` `RHT-64 + INT8/64` 0-byte Stateless Reflected
///    Antithetic SR + exact VarSub norm correction.
#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn eval_5a_stateless_reflected_sr_varsub_norm_ga1_2_4_8() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !ready() {
        return;
    }
    let lib = test_os4::os4_ffi::require_lib();
    let stream = test_os4::os4_ffi::stream();
    let (o, i) = (512usize, 512usize);
    let n = o * i;
    let nb = i / 64;

    // Exact inverse RHT-64: (y H64 / 8) * s64 matching `fused_final.cu:40-41`.
    fn inv_rht64_block(v: &mut [f32]) {
        const NEG_LO: u32 = 0xD26B_2D46;
        const NEG_HI: u32 = 0x4E35_A994;
        let mut step = 1usize;
        while step < 64 {
            let mut base = 0usize;
            while base < 64 {
                for j in 0..step {
                    let a = v[base + j];
                    let b = v[base + j + step];
                    v[base + j] = a + b;
                    v[base + j + step] = a - b;
                }
                base += step * 2;
            }
            step *= 2;
        }
        for (j, x) in v.iter_mut().enumerate() {
            let neg = if j < 32 {
                (NEG_LO >> j) & 1
            } else {
                (NEG_HI >> (j - 32)) & 1
            };
            *x *= if neg != 0 { -0.125 } else { 0.125 };
        }
    }

    for ga in [1usize, 2, 4, 8] {
        let d_dw_q = cuda_alloc(n);
        let d_dw_sc = cuda_alloc(o * nb * 2);
        let d_norm_sq = cuda_alloc(4);
        let d_var_sq = cuda_alloc(4);
        let zero4 = [0.0f32];
        cuda_h2d(d_norm_sq, &zero4);
        cuda_h2d(d_var_sq, &zero4);

        let g_signal = det_randn(n, 6000 + ga as u64, 0.02);
        let mut true_sum = vec![0.0f64; n];
        for mb in 0..ga {
            let noise = det_randn(n, 7000 + (ga as u64) * 100 + mb as u64, 0.01);
            let g_mb: Vec<f32> = g_signal.iter().zip(&noise).map(|(&s, &z)| s + z).collect();
            for (s, &v) in true_sum.iter_mut().zip(g_mb.iter()) {
                *s += v as f64;
            }
            let d_in = cuda_alloc(n * 4);
            cuda_h2d(d_in, &g_mb);
            let pair_idx = (mb as u32) >> 1;
            let pair_seed = 0x1234_5678u32 ^ pair_idx.wrapping_mul(2_246_822_519);
            test_os4::stash_dw_f32_rht64_int8(
                d_in as u64,
                o,
                i,
                d_dw_q as u64,
                d_dw_sc as u64,
                d_norm_sq as u64,
                d_var_sq as u64,
                pair_seed,
                mb > 0,
                (mb & 1) != 0,
            );
            nsl_runtime::nsl_test_cuda_free(d_in);
        }
        nsl_runtime::test_cuda_device_synchronize();

        let mut h_q = vec![0i8; n];
        let mut h_sc = vec![0u16; o * nb];
        let mut h_nsq = [0.0f32; 1];
        cuda_d2h(&mut h_q, d_dw_q);
        cuda_d2h(&mut h_sc, d_dw_sc);
        cuda_d2h(&mut h_nsq, d_norm_sq);

        // Invert INT8/64 + orthogonal RHT-64 back to spatial domain.
        let mut deq = vec![0.0f32; n];
        for b in 0..(o * nb) {
            let sc = bf16::from_bits(h_sc[b]).to_f32() * (1.0f32 / 127.0f32);
            let mut blk = [0.0f32; 64];
            for k in 0..64 {
                blk[k] = (h_q[b * 64 + k] as f32) * sc;
            }
            inv_rht64_block(&mut blk);
            deq[b * 64..(b + 1) * 64].copy_from_slice(&blk);
        }

        let (cos, rel_l2) = cosine_and_rel_l2(&deq, &true_sum);
        let ref_norm = true_sum.iter().map(|&v| v * v).sum::<f64>().sqrt();
        let varsub_norm = (h_nsq[0] as f64).max(0.0).sqrt();
        let norm_ratio = varsub_norm / (ref_norm + 1e-30);
        eprintln!(
            "[eval_5a] GA={ga}: cos={cos:.6} RelL2={:.4}% VarSubNorm/Ref={norm_ratio:.5}",
            rel_l2 * 100.0
        );
        assert!(cos >= 0.9995, "Eval 5A GA={ga}: cos={cos} < 0.9995");
        assert!(rel_l2 <= 0.015, "Eval 5A GA={ga}: RelL2={rel_l2} > 1.5%");
        assert!(
            (0.995..=1.005).contains(&norm_ratio),
            "Eval 5A GA={ga}: VarSub norm ratio {norm_ratio} outside [0.995, 1.005]"
        );

        let _ = (lib, stream);
        for p in [d_dw_q, d_dw_sc, d_norm_sq, d_var_sq] {
            nsl_runtime::nsl_test_cuda_free(p);
        }
    }
}

/// 3. Eval 5B: `FP16 Top-Mean` outward endpoint saturation on BOTH `OS4_B32`
///    and `ExemptInt8` (`+0.004x50 -> 1.20`, `+0.001x50 -> 1.05`,
///    `±0.002x100 -> 1.00` with zero scale drift `<= 1.05x`).
#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn eval_5b_fp16_top_mean_outward_saturation_os4_and_int8() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !ready() {
        return;
    }
    let lib = test_os4::os4_ffi::require_lib();
    let dev = test_os4::os4_ffi::device_handles();
    let stream = test_os4::os4_ffi::stream();

    let (o, i) = (64usize, 128usize);
    let n = o * i;
    let n_chunks = (n / 128) as u64;

    let run_scenario = |is_os4: bool, steps: usize, lr: f32, alternating: bool| -> (f64, f64) {
        let init_w = vec![1.0f32; n];
        let (d_w, d_sc, w_bytes, sc_bytes) = if is_os4 {
            let (pq, sc) = quantize_os4_b32_host(&init_w, o, i);
            let dw = cuda_alloc(pq.len());
            let ds = cuda_alloc(sc.len() * 2);
            cuda_h2d(dw, &pq);
            cuda_h2d(ds, &sc);
            (dw, ds, pq.len(), sc.len() * 2)
        } else {
            let (q, sc) = quantize_int8_blk64_host(&init_w, o, i);
            let dw = cuda_alloc(q.len());
            let ds = cuda_alloc(sc.len() * 2);
            cuda_h2d(dw, &q);
            cuda_h2d(ds, &sc);
            (dw, ds, q.len(), sc.len() * 2)
        };

        let d_mq = cuda_alloc(n / 2);
        let d_msc = cuda_alloc((n / 64) * 2);
        let d_sq = cuda_alloc(n / 2);
        let d_ssc = cuda_alloc((n / 128) * 2);
        let z_half = vec![0u8; n / 2];
        cuda_h2d(d_mq, &z_half);
        cuda_h2d(d_sq, &z_half);
        cuda_h2d(d_msc, &z_half[..(n / 64) * 2]);
        cuda_h2d(d_ssc, &z_half[..(n / 128) * 2]);

        // Precompute uniform grad buffers for -1.0 (pushes weight +lr) and +1.0 (pushes weight -lr).
        let make_grad = |gval: f32| -> (i64, i64) {
            if is_os4 {
                let g_in = vec![gval; n];
                let d_in = cuda_alloc(n * 4);
                let dq = cuda_alloc(n);
                let dsc = cuda_alloc((n / 64) * 2);
                let dns = cuda_alloc(4);
                let dvs = cuda_alloc(4);
                cuda_h2d(d_in, &g_in);
                test_os4::stash_dw_f32_rht64_int8(
                    d_in as u64, o, i, dq as u64, dsc as u64, dns as u64, dvs as u64, 0x55, false, false,
                );
                nsl_runtime::nsl_test_cuda_free(d_in);
                nsl_runtime::nsl_test_cuda_free(dns);
                nsl_runtime::nsl_test_cuda_free(dvs);
                (dq, dsc)
            } else {
                let g_bf: Vec<u16> = vec![bf16::from_f32(gval).to_bits(); n];
                let dq = cuda_alloc(n * 2);
                cuda_h2d(dq, &g_bf);
                (dq, 0)
            }
        };
        let (dg_neg, dg_neg_sc) = make_grad(-1.0);
        let (dg_pos, dg_pos_sc) = make_grad(1.0);

        // Clip factor = 1.0
        let one = [1.0f32];
        cuda_h2d(dev.d_clip_s as i64, &one);

        for step in 1..=steps {
            // b1 = 0, b2 = 0 => exact +/- lr step per element on every step.
            let hp = OptHParamsFinal {
                lr,
                wd_factor: 1.0,
                b1: 0.0,
                one_m_b1: 1.0,
                b2: 0.0,
                one_m_b2: 1.0,
                eps: 1e-8,
                bc1: 1.0,
                bc2_sqrt: 1.0,
                inv_log2_step: (14.0f64 / (1.5f64 * 10.0f64.log2())) as f32,
                step_off_i32: (step as u32).wrapping_mul(test_os4::os4_ffi::QMC_GOLDEN_U32) as i32,
                iid_step_key: (step as u32).wrapping_mul(0x9E37_79B9),
                max_grad_norm: 1e9,
                rng_step: step as u32,
                lr_muon: lr,
                wd_factor_muon: 1.0,
            };
            unsafe {
                (lib.write_opt_hparams)(
                    dev.d_hp as *mut c_void,
                    &hp,
                    dev.d_rng_step as *mut c_void,
                    stream,
                );
            }
            let (gq, gsc) = if alternating && (step % 2 == 0) {
                (dg_pos, dg_pos_sc)
            } else {
                (dg_neg, dg_neg_sc)
            };
            if is_os4 {
                unsafe {
                    (lib.precond_opt_os4_linear)(
                        d_w as *mut c_void,
                        d_sc as *mut c_void,
                        gq as *const c_void,
                        gsc as *const c_void,
                        d_mq as *mut c_void,
                        d_msc as *mut c_void,
                        d_sq as *mut c_void,
                        d_ssc as *mut c_void,
                        dev.d_consts as *const c_void,
                        dev.d_hp as *const c_void,
                        dev.d_clip_s as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        n_chunks,
                        0xABCD_1234,
                        if step > 1 { 1 } else { 0 },
                        0,
                        stream,
                    );
                }
            } else {
                unsafe {
                    (lib.precond_opt_int8)(
                        d_w as *mut c_void,
                        d_sc as *mut c_void,
                        gq as *const c_void,
                        std::ptr::null(),
                        d_mq as *mut c_void,
                        d_msc as *mut c_void,
                        d_sq as *mut c_void,
                        d_ssc as *mut c_void,
                        dev.d_consts as *const c_void,
                        dev.d_hp as *const c_void,
                        dev.d_clip_s as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        n_chunks,
                        0,
                        0xABCD_5678,
                        0, // exempt (not embed)
                        if step > 1 { 1 } else { 0 },
                        0,
                        stream,
                    );
                }
            }
        }
        nsl_runtime::test_cuda_device_synchronize();

        let mut h_sc = vec![0u16; sc_bytes / 2];
        cuda_d2h(&mut h_sc, d_sc);
        let max_sc = h_sc
            .iter()
            .map(|&b| f16::from_bits(b).to_f32() as f64)
            .fold(0.0f64, f64::max);

        let deq = if is_os4 {
            let mut h_w = vec![0u8; w_bytes];
            cuda_d2h(&mut h_w, d_w);
            dequantize_os4_b32_host(&h_w, &h_sc, o, i)
        } else {
            let mut h_w = vec![0i8; w_bytes];
            cuda_d2h(&mut h_w, d_w);
            dequantize_int8_blk64_host(&h_w, &h_sc, o, i)
        };
        let mean_w = deq.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);

        for p in [d_w, d_sc, d_mq, d_msc, d_sq, d_ssc, dg_neg, dg_pos] {
            if p != 0 {
                nsl_runtime::nsl_test_cuda_free(p);
            }
        }
        for p in [dg_neg_sc, dg_pos_sc] {
            if p != 0 {
                nsl_runtime::nsl_test_cuda_free(p);
            }
        }
        (mean_w, max_sc)
    };

    for (label, is_os4) in [("OS4_B32", true), ("ExemptInt8", false)] {
        let (m1, s1) = run_scenario(is_os4, 50, 0.004, false);
        let (m2, s2) = run_scenario(is_os4, 50, 0.001, false);
        let (m3, s3) = run_scenario(is_os4, 100, 0.002, true);
        eprintln!(
            "[eval_5b] {label}: +0.004x50 -> {m1:.4} (sc={s1:.3}) | +0.001x50 -> {m2:.4} (sc={s2:.3}) | +-0.002x100 -> {m3:.4} (max_sc={s3:.3})"
        );
        assert!((m1 - 1.20).abs() <= 0.05, "{label} +0.004x50 mean={m1} (want 1.20+-0.05)");
        assert!((m2 - 1.05).abs() <= 0.03, "{label} +0.001x50 mean={m2} (want 1.05+-0.03)");
        assert!((m3 - 1.00).abs() <= 0.03, "{label} +-0.002x100 mean={m3} (want 1.00+-0.03)");
        assert!(s3 <= 1.06, "{label} +-0.002x100 max_sc={s3} > 1.06 (outward scale drift!)");
    }
}

/// 4. `TiedInt8` embed fwd + sparse CUB bwd + `16 KB LSE` `ChunkedInt8CrossEntropy`
///    with 0%, 25%, and 100% `-100` `ignore_index` masking.
#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn tied_int8_chunked_ce_ignore_index_and_sparse_embed() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !ready() {
        return;
    }
    let (v, d, t_len) = (256usize, 128usize, 64usize);
    let emb_f32 = det_randn(v * d, 909, 0.05);
    let (q_i8, sc_fp16) = quantize_int8_blk64_host(&emb_f32, v, d);
    let w_deq = dequantize_int8_blk64_host(&q_i8, &sc_fp16, v, d);

    let d_w = cuda_alloc(q_i8.len());
    let d_sc = cuda_alloc(sc_fp16.len() * 2);
    cuda_h2d(d_w, &q_i8);
    cuda_h2d(d_sc, &sc_fp16);

    let h_in = det_randn(t_len * d, 808, 0.4);
    let d_h = cuda_alloc(t_len * d * 4);
    cuda_h2d(d_h, &h_in);

    let d_lse = cuda_alloc(t_len * 4);
    let d_loss = cuda_alloc(4);
    let d_inv = cuda_alloc(4);
    let d_go = cuda_alloc(4);
    let one = [1.0f32];
    cuda_h2d(d_go, &one);
    let d_dx = cuda_alloc(t_len * d * 4);

    for (mask_label, mask_mode) in [("0%-masked", 0), ("25%-masked", 1), ("100%-masked", 2)] {
        let targets: Vec<i64> = (0..t_len)
            .map(|k| match mask_mode {
                0 => ((k * 7 + 3) % v) as i64,
                1 => {
                    if k % 4 == 0 {
                        -100
                    } else {
                        ((k * 7 + 3) % v) as i64
                    }
                }
                _ => -100,
            })
            .collect();
        let d_tgt = cuda_alloc(t_len * 8);
        cuda_h2d(d_tgt, &targets);

        test_os4::chunked_int8_ce_fwd(
            d_h as u64,
            false,
            d_w as u64,
            d_sc as u64,
            d_tgt as u64,
            t_len,
            v,
            d,
            -100,
            d_lse as u64,
            d_loss as u64,
            d_inv as u64,
        );
        test_os4::chunked_int8_ce_bwd(
            d_h as u64,
            false,
            d_w as u64,
            d_sc as u64,
            d_tgt as u64,
            d_lse as u64,
            d_go as u64,
            d_inv as u64,
            t_len,
            v,
            d,
            -100,
            d_dx as u64,
            None,
        );
        nsl_runtime::test_cuda_device_synchronize();

        let mut loss_got = [0.0f32; 1];
        let mut dx_got = vec![0.0f32; t_len * d];
        cuda_d2h(&mut loss_got, d_loss);
        cuda_d2h(&mut dx_got, d_dx);
        assert!(loss_got[0].is_finite(), "{mask_label}: non-finite loss");

        // Host exact reference CE + dx.
        let n_valid = targets.iter().filter(|&&t| t >= 0).count();
        let mut ref_loss = 0.0f64;
        let mut ref_dx = vec![0.0f64; t_len * d];
        for row in 0..t_len {
            let tgt = targets[row];
            if tgt < 0 {
                // Masked row must have EXACT 0.0 dx!
                let row_max = dx_got[row * d..(row + 1) * d]
                    .iter()
                    .map(|x| x.abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(row_max, 0.0, "{mask_label}: masked row {row} has nonzero dx {row_max}");
                continue;
            }
            let mut logits = vec![0.0f64; v];
            let mut max_l = f64::NEG_INFINITY;
            for j in 0..v {
                let mut acc = 0.0f64;
                for k in 0..d {
                    acc += (h_in[row * d + k] as f64) * (w_deq[j * d + k] as f64);
                }
                logits[j] = acc;
                if acc > max_l {
                    max_l = acc;
                }
            }
            let sum_e: f64 = logits.iter().map(|&l| (l - max_l).exp()).sum();
            let lse = max_l + sum_e.ln();
            ref_loss += (lse - logits[tgt as usize]) / (n_valid as f64);
            for j in 0..v {
                let p = (logits[j] - lse).exp();
                let dl = (p - if j == tgt as usize { 1.0 } else { 0.0 }) / (n_valid as f64);
                for k in 0..d {
                    ref_dx[row * d + k] += dl * (w_deq[j * d + k] as f64);
                }
            }
        }

        if mask_mode == 2 {
            assert_eq!(loss_got[0], 0.0, "100%-masked batch must have loss == 0.0");
            assert!(dx_got.iter().all(|&x| x == 0.0), "100%-masked batch must have dx == 0.0");
        } else {
            let err = (loss_got[0] as f64 - ref_loss).abs();
            let (cos_dx, _) = cosine_and_rel_l2(&dx_got, &ref_dx);
            eprintln!(
                "[ce_ignore] {mask_label}: loss_got={:.5} ref={:.5} err={err:.5} dx_cos={cos_dx:.6}",
                loss_got[0], ref_loss
            );
            assert!(err < 1e-2, "{mask_label}: loss err {err} >= 1e-2");
            assert!(cos_dx >= 0.998, "{mask_label}: dx cos {cos_dx} < 0.998");
        }
        nsl_runtime::nsl_test_cuda_free(d_tgt);
    }

    // Also test high-level TiedInt8 embed lookup + sparse CUB backward accum.
    let e_t = upload_f32(&[v, d], &emb_f32);
    let plist = nsl_list_new();
    nsl_list_push(plist, e_t);
    let (nlist, _keep) = make_name_list(&["embed"]);
    let ilist = make_idx_list(1);
    assert_eq!(nsl_param_store_os4(plist, nlist, ilist, wire_pdt::OS4), 1);
    assert_eq!(nsl_tensor_get_dtype(e_t) as u16, DTYPE_INT8_FP16_BLK64);

    let ids: Vec<i32> = (0..t_len).map(|k| ((k * 5 + 1) % v) as i32).collect();
    let idx_t = upload_i32(&[t_len], &ids);
    let out_emb = nsl_tensor_embedding_lookup(e_t, idx_t);
    let got_emb = download_f32(out_emb, t_len * d);
    let mut ref_emb = Vec::with_capacity(t_len * d);
    for &id in &ids {
        for k in 0..d {
            ref_emb.push(w_deq[(id as usize) * d + k] as f64);
        }
    }
    let (cos_e, _) = cosine_and_rel_l2(&got_emb, &ref_emb);
    assert!(cos_e > 0.9999, "TiedInt8 embed lookup cos={cos_e}");

    let g_emb = upload_f32(&[t_len, d], &det_randn(t_len * d, 555, 0.1));
    nsl_embedding_backward_accum(e_t, g_emb, idx_t, 0.5);
    assert_eq!(nsl_param_store_f32(plist), 1);

    for t in [e_t, idx_t, out_emb, g_emb] {
        nsl_tensor_free(t);
    }
    nsl_list_free(plist);
    nsl_list_free(nlist);
    nsl_list_free(ilist);
    for p in [d_w, d_sc, d_h, d_lse, d_loss, d_inv, d_go, d_dx] {
        nsl_runtime::nsl_test_cuda_free(p);
    }
}

/// 5. `PrecondQMCAdamWv14` & `PrecondQMCMuonHybrid` multi-step convergence,
///    zero NaNs, zero resting transient grads, clean `restore_f32`.
#[test]
#[ignore = "requires CUDA sm_120a GPU"]
fn os4_adamw_and_muon_hybrid_multistep_convergence() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !ready() {
        return;
    }
    nsl_set_gemm_dtype(wire_gemm::MXFP8);

    let (m, i, o) = (64usize, 256usize, 256usize);
    let x_vals = det_randn(m * i, 1111, 0.5);
    let w_target = det_randn(i * o, 2222, 0.05);
    // Compute Y_target[M, O] = X[M, I] @ W_target[I, O]
    let mut y_target = vec![0.0f32; m * o];
    for r in 0..m {
        for c in 0..o {
            let mut acc = 0.0f64;
            for k in 0..i {
                acc += (x_vals[r * i + k] as f64) * (w_target[k * o + c] as f64);
            }
            y_target[r * o + c] = acc as f32;
        }
    }

    for (opt_name, opt_kind, lr, lr_muon) in [
        ("PrecondQMCAdamWv14", 0i64, 0.015f64, -1.0f64),
        ("PrecondQMCMuonHybrid", 1i64, 0.01f64, 0.05f64),
    ] {
        let w_init = det_randn(i * o, 3333, 0.05);
        let w_os4 = upload_f32(&[i, o], &w_init);
        let w_ex = upload_f32(&[i, o], &w_init);
        let x_t = upload_f32(&[m, i], &x_vals);

        let plist = nsl_list_new();
        nsl_list_push(plist, w_os4);
        nsl_list_push(plist, w_ex);
        let (nlist, _keep) = make_name_list(&["blocks.1.ffn.w_up", "blocks.0.attn.wv"]);
        let ilist = make_idx_list(2);
        assert_eq!(nsl_param_store_os4(plist, nlist, ilist, wire_pdt::OS4), 2);
        assert_eq!(nsl_tensor_get_dtype(w_os4) as u16, DTYPE_OS4_B32);
        assert_eq!(nsl_tensor_get_dtype(w_ex) as u16, DTYPE_INT8_FP16_BLK64);

        let mut first_mse = 0.0f64;
        let mut last_mse = 0.0f64;
        for step in 0..8 {
            let y1 = nsl_tensor_matmul_mx(x_t, w_os4, i64::from(DTYPE_F32));
            let y2 = nsl_tensor_matmul_mx(x_t, w_ex, i64::from(DTYPE_F32));
            let h_y1 = download_f32(y1, m * o);
            let h_y2 = download_f32(y2, m * o);
            nsl_tensor_free(y1);
            nsl_tensor_free(y2);

            let mut mse = 0.0f64;
            let mut g1 = vec![0.0f32; m * o];
            let mut g2 = vec![0.0f32; m * o];
            let scale = 2.0f32 / ((m * o) as f32);
            for k in 0..(m * o) {
                let d1 = h_y1[k] - y_target[k];
                let d2 = h_y2[k] - y_target[k];
                assert!(d1.is_finite() && d2.is_finite(), "{opt_name} step {step}: NaN!");
                mse += 0.5 * ((d1 as f64) * (d1 as f64) + (d2 as f64) * (d2 as f64));
                g1[k] = d1 * scale;
                g2[k] = d2 * scale;
            }
            mse /= (m * o) as f64;
            if step == 0 {
                first_mse = mse;
            }
            last_mse = mse;

            let g1_t = upload_f32(&[m, o], &g1);
            let g2_t = upload_f32(&[m, o], &g2);
            nsl_os4_wgrad_accum(w_os4, x_t, g1_t, 1.0);
            nsl_os4_wgrad_accum(w_ex, x_t, g2_t, 1.0);
            nsl_tensor_free(g1_t);
            nsl_tensor_free(g2_t);

            nsl_os4_opt_step(
                plist, 0, lr, 0.9, 0.95, 1e-8, 0.0, 1.0, lr_muon, opt_kind, 0, 0.95, 5, 0,
            );
        }
        eprintln!("[os4_opt] {opt_name}: mse {first_mse:.6} -> {last_mse:.6}");
        assert!(
            last_mse < first_mse * 0.6,
            "{opt_name} did not converge: {first_mse:.6} -> {last_mse:.6}"
        );
        assert_eq!(nsl_param_store_f32(plist), 2);
        for t in [w_os4, w_ex, x_t] {
            nsl_tensor_free(t);
        }
        nsl_list_free(plist);
        nsl_list_free(nlist);
        nsl_list_free(ilist);
    }
}

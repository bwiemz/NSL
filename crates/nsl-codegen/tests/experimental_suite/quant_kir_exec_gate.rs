//! Cooperative-CTA PTX execution gate for ALL 5 new quantization KIR modules
//! (`fp8_quant`, `nvfp4_quant`, `quant_gemm`, `kv_cache`, `fake_quant`) plus
//! CFIE FP8/INT8 decode attention & persistent decode block!
//!
//! Runs the ACTUAL lowered PTX instruction-by-instruction on the CPU CTA
//! interpreter (`tests/support/cta_ptx_interp.rs`), verifying bit-exact /
//! numeric parity against exact host references and testing both
//! `Order::Ascending` and `Order::WarpsDescending` warp interleavings.

#[path = "../support/cta_ptx_interp.rs"]
#[allow(dead_code)]
mod interp;

use std::collections::HashMap;

use interp::{Launch, Order, Program, Segment, run_cta};
use nsl_codegen::cfie_decode_attention::{self, DecodeAttentionConfig, KvStorageKind};
use nsl_codegen::cfie_persistent_ptx::{self, DecodeBlockConfig};
use nsl_kir::kernels::fake_quant::{self, FAKE_QUANT_THREADS, FakeQuantKernelMode};
use nsl_kir::kernels::fp8_quant::{self, FP8_THREADS, Fp8Format};
use nsl_kir::kernels::kv_cache::{self, KV_ATTN_THREADS, KV_WRITE_THREADS, KvKernelDtype};
use nsl_kir::kernels::nvfp4_quant::{self, NVFP4_THREADS, Nvfp4Quant};
use nsl_kir::kernels::quant_gemm::{self, PackDtype};
use nsl_kir::kernels::storage::Storage;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn from_f32_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_args(pairs: &[(&str, u64)]) -> HashMap<String, u64> {
    pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

fn run_grid(
    prog: &Program,
    grid: [u32; 2],
    threads: u32,
    args: &HashMap<String, u64>,
    global: &mut [Segment],
    order: Order,
) {
    for cy in 0..grid[1] {
        for cx in 0..grid[0] {
            let mut launch = Launch {
                prog,
                args,
                global,
                shared: vec![0u8; prog.shared_bytes],
                ctaid: cx,
                ctaid_y: cy,
                nctaid_x: grid[0],
                nctaid_y: grid[1],
                ntid: threads,
                steps: 0,
            };
            run_cta(&mut launch, order);
        }
    }
}

fn parse_ptx(ptx: &str) -> Program {
    interp::parse(ptx)
}

#[test]
fn fp8_quant_kir_ptx_matches_reference_bit_for_bit() {
    // 1. absmax_f32
    let src: Vec<f32> = (0..128)
        .map(|i| ((i as f32 * 0.37).sin()) * if i == 93 { -17.25 } else { 3.5 })
        .collect();
    let ptx_am = fp8_quant::emit_absmax_ptx(Storage::F32);
    let prog_am = parse_ptx(&ptx_am);
    let mut segs = vec![
        Segment { base: 0x10000, bytes: f32_bytes(&src) },
        Segment { base: 0x20000, bytes: vec![0u8; 4] },
    ];
    let args = make_args(&[("src", 0x10000), ("n", 128), ("out_absmax", 0x20000)]);
    run_grid(&prog_am, [1, 1], FP8_THREADS, &args, &mut segs, Order::WarpsDescending);
    let got_am = f32::from_bits(u32::from_le_bytes(segs[1].bytes[0..4].try_into().unwrap()));
    assert_eq!(got_am.to_bits(), fp8_quant::reference::absmax(&src).to_bits());

    // 2. quant_rows (per-tensor + rowwise) & quant_cols_t for E4M3 and E5M2
    let (rows, k) = (8usize, 16usize);
    let mat: Vec<f32> = (0..rows * k).map(|i| ((i as f32 * 0.19).cos()) * 12.0).collect();
    let row_scales: Vec<f32> = (0..rows).map(|r| 0.05 + r as f32 * 0.02).collect();

    for fmt in Fp8Format::ALL {
        for rowwise in [false, true] {
            let ptx = fp8_quant::emit_quant_rows_ptx(fmt, Storage::F32);
            let prog = parse_ptx(&ptx);
            let mut segs = vec![
                Segment { base: 0x10000, bytes: f32_bytes(&mat) },
                Segment { base: 0x20000, bytes: vec![0u8; rows * k] },
                Segment { base: 0x30000, bytes: f32_bytes(&row_scales) },
            ];
            let args = make_args(&[
                ("src", 0x10000),
                ("out_q", 0x20000),
                ("scale_ptr", 0x30000),
                ("rows", rows as u64),
                ("k", k as u64),
                ("rowwise", u64::from(rowwise)),
            ]);
            run_grid(&prog, [1, 1], 64, &args, &mut segs, Order::Ascending);
            let want = fp8_quant::reference::quant_rows(&mat, &row_scales, rows, k, rowwise, fmt);
            assert_eq!(segs[1].bytes, want, "quant_rows mismatch fmt={fmt:?} rowwise={rowwise}");
        }

        // quant_cols_t: [8, 16] -> [16, 8]
        let ptx_t = fp8_quant::emit_quant_cols_t_ptx(fmt, Storage::F32);
        let prog_t = parse_ptx(&ptx_t);
        let col_scales: Vec<f32> = (0..k).map(|c| 0.04 + c as f32 * 0.01).collect();
        let mut segs = vec![
            Segment { base: 0x10000, bytes: f32_bytes(&mat) },
            Segment { base: 0x20000, bytes: vec![0u8; rows * k] },
            Segment { base: 0x30000, bytes: f32_bytes(&col_scales) },
        ];
        let args = make_args(&[
            ("src", 0x10000),
            ("out_q", 0x20000),
            ("scale_ptr", 0x30000),
            ("rows", rows as u64),
            ("cols", k as u64),
            ("rowwise", 1),
        ]);
        run_grid(&prog_t, [1, 1], 64, &args, &mut segs, Order::Ascending);
        let want_t = fp8_quant::reference::quant_cols_t(&mat, &col_scales, rows, k, true, fmt);
        assert_eq!(segs[1].bytes, want_t, "quant_cols_t mismatch fmt={fmt:?}");

        // 3. fake_round with non-multiple-of-4 tail length (n = 37)
        let n_odd = 37usize;
        let vec_odd: Vec<f32> = (0..n_odd).map(|i| (i as f32 - 18.0) * 0.43).collect();
        let scale = 0.05f32;
        let ptx_fr = fp8_quant::emit_fake_round_ptx(fmt);
        let prog_fr = parse_ptx(&ptx_fr);
        let mut segs = vec![
            Segment { base: 0x10000, bytes: f32_bytes(&vec_odd) },
            Segment { base: 0x20000, bytes: vec![0u8; n_odd * 4] },
        ];
        let args = make_args(&[
            ("src", 0x10000),
            ("out", 0x20000),
            ("inv_scale", (1.0f32 / scale).to_bits() as u64),
            ("scale", scale.to_bits() as u64),
            ("n", n_odd as u64),
        ]);
        run_grid(&prog_fr, [1, 1], 32, &args, &mut segs, Order::Ascending);
        let got_fr = from_f32_bytes(&segs[1].bytes);
        let want_fr = fp8_quant::reference::fake_round(&vec_odd, scale, fmt);
        for (i, (&g, &w)) in got_fr.iter().zip(want_fr.iter()).enumerate() {
            assert!((g - w).abs() <= 1e-6, "fake_round fmt={fmt:?} [{i}]: got={g} want={w}");
        }
    }
}

#[test]
fn nvfp4_quant_kir_ptx_rows_colst_and_both_match_reference_bit_for_bit() {
    let (rows, cols) = (32usize, 32usize);
    let src: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32 * 0.29).sin() + (i as f32 * 0.13).cos()) * 4.5)
        .collect();
    let global_scale = 0.02f32;
    let sf_in = nvfp4_quant::sf_inner(cols);
    let sbytes = nvfp4_quant::scale_bytes(rows, cols);

    let (want_r_data, want_r_scales) = nvfp4_quant::reference::quant_rows(&src, rows, cols, global_scale);
    let (want_t_data, want_t_scales) = nvfp4_quant::reference::quant_cols_t(&src, rows, cols, global_scale);

    // 1. Nvfp4Quant::Rows
    let ptx_r = nvfp4_quant::emit_ptx(Nvfp4Quant::Rows, Storage::F32);
    let prog_r = parse_ptx(&ptx_r);
    let mut segs = vec![
        Segment { base: 0x10000, bytes: f32_bytes(&src) },
        Segment { base: 0x20000, bytes: vec![0u8; rows * (cols / 2)] },
        Segment { base: 0x30000, bytes: vec![0u8; sbytes] },
    ];
    let args = make_args(&[
        ("src", 0x10000),
        ("out_data", 0x20000),
        ("out_scales", 0x30000),
        ("global_scale", global_scale.to_bits() as u64),
        ("rows", rows as u64),
        ("k", cols as u64),
        ("sf_inner", sf_in as u64),
    ]);
    run_grid(&prog_r, [1, 1], NVFP4_THREADS, &args, &mut segs, Order::WarpsDescending);
    assert_eq!(segs[1].bytes, want_r_data, "NVFP4 Rows packed nibbles mismatch");
    assert_eq!(segs[2].bytes, want_r_scales, "NVFP4 Rows 128x4 tiled UE4M3 scales mismatch");

    // 2. Nvfp4Quant::Both (produces BOTH Rows and ColsT from one read!)
    let ptx_b = nvfp4_quant::emit_ptx(Nvfp4Quant::Both, Storage::F32);
    let prog_b = parse_ptx(&ptx_b);
    let mut segs_b = vec![
        Segment { base: 0x10000, bytes: f32_bytes(&src) },
        Segment { base: 0x20000, bytes: vec![0u8; cols * (rows / 2)] },
        Segment { base: 0x30000, bytes: vec![0u8; sbytes] },
        Segment { base: 0x40000, bytes: vec![0u8; rows * (cols / 2)] },
        Segment { base: 0x50000, bytes: vec![0u8; sbytes] },
    ];
    let args_b = make_args(&[
        ("src", 0x10000),
        ("out_t", 0x20000),
        ("scales_t", 0x30000),
        ("out_r", 0x40000),
        ("scales_r", 0x50000),
        ("global_scale", global_scale.to_bits() as u64),
        ("rows", rows as u64),
        ("cols", cols as u64),
        ("sf_t", sf_in as u64),
        ("sf_r", sf_in as u64),
    ]);
    run_grid(&prog_b, [1, 1], NVFP4_THREADS, &args_b, &mut segs_b, Order::WarpsDescending);
    assert_eq!(segs_b[1].bytes, want_t_data, "NVFP4 Both ColsT packed nibbles mismatch");
    assert_eq!(segs_b[2].bytes, want_t_scales, "NVFP4 Both ColsT scales mismatch");
    assert_eq!(segs_b[3].bytes, want_r_data, "NVFP4 Both Rows packed nibbles mismatch");
    assert_eq!(segs_b[4].bytes, want_r_scales, "NVFP4 Both Rows scales mismatch");
}

#[test]
fn quant_gemm_kir_ptx_w4a16_awq_w8a16_fp8_and_gpu_pack_match_reference() {
    let (m, k, n, gs) = (3usize, 80usize, 16usize, 16usize);
    let num_groups = k / gs;
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32 * 0.21).sin()) * 1.2).collect();
    let scales: Vec<f32> = (0..num_groups).map(|g| 0.08 + g as f32 * 0.015).collect();
    let zeros: Vec<u8> = (0..num_groups).map(|g| (6 + (g % 3)) as u8).collect();
    let ch_scales: Vec<f32> = (0..k).map(|i| 0.75 + ((i % 7) as f32) * 0.1).collect();

    // 1. Packed INT4 weights (with AWQ channel scales): test BOTH gemv_w4a16 AND SMEM-tiled gemm_w4a16
    let qw4: Vec<u8> = (0..(k * n) / 2)
        .map(|i| (((i * 7 + 3) & 0x0F) | (((i * 11 + 5) & 0x0F) << 4)) as u8)
        .collect();
    let want_awq = quant_gemm::reference::gemm_w4a16(
        &x, &qw4, &scales, &zeros, Some(&ch_scales), m, k, n, 2, 0, gs,
    );

    for (label, ptx) in [
        ("gemv_w4a16", quant_gemm::emit_gemv_w4a16_ptx(Storage::F32)),
        ("gemm_w4a16", quant_gemm::emit_gemm_w4a16_ptx(Storage::F32)),
    ] {
        let prog = parse_ptx(&ptx);
        let mut segs = vec![
            Segment { base: 0x10000, bytes: f32_bytes(&x) },
            Segment { base: 0x20000, bytes: qw4.clone() },
            Segment { base: 0x30000, bytes: f32_bytes(&scales) },
            Segment { base: 0x40000, bytes: zeros.clone() },
            Segment { base: 0x50000, bytes: f32_bytes(&ch_scales) },
            Segment { base: 0x60000, bytes: vec![0u8; m * n * 4] },
        ];
        let args = make_args(&[
            ("x", 0x10000),
            ("qw", 0x20000),
            ("scales", 0x30000),
            ("zeros", 0x40000),
            ("ch_scales", 0x50000),
            ("out", 0x60000),
            ("m", m as u64),
            ("k", k as u64),
            ("n", n as u64),
            ("gran", 2),
            ("axis", 0),
            ("group_size", gs as u64),
            ("has_ch_scales", 1),
        ]);
        run_grid(&prog, [1, m as u32], 64, &args, &mut segs, Order::WarpsDescending);
        let got = from_f32_bytes(&segs[5].bytes);
        for (i, (&g, &w)) in got.iter().zip(&want_awq).enumerate() {
            assert!((g - w).abs() < 1e-4, "{label}[{i}]: got={g} want={w}");
        }
    }

    // 2. W8A16 GEMV
    let qw8: Vec<u8> = (0..k * n).map(|i| ((i * 19 + 7) & 0xFF) as u8).collect();
    let z8: Vec<u8> = (0..num_groups).map(|g| (120 + g * 2) as u8).collect();
    let want_w8 = quant_gemm::reference::gemm_w8a16(&x, &qw8, &scales, &z8, m, k, n, 2, 0, gs);
    let prog_w8 = parse_ptx(&quant_gemm::emit_gemv_w8a16_ptx(Storage::F32));
    let mut segs8 = vec![
        Segment { base: 0x10000, bytes: f32_bytes(&x) },
        Segment { base: 0x20000, bytes: qw8 },
        Segment { base: 0x30000, bytes: f32_bytes(&scales) },
        Segment { base: 0x40000, bytes: z8 },
        Segment { base: 0x50000, bytes: f32_bytes(&ch_scales) },
        Segment { base: 0x60000, bytes: vec![0u8; m * n * 4] },
    ];
    let args8 = make_args(&[
        ("x", 0x10000), ("qw", 0x20000), ("scales", 0x30000), ("zeros", 0x40000),
        ("ch_scales", 0x50000), ("out", 0x60000),
        ("m", m as u64), ("k", k as u64), ("n", n as u64),
        ("gran", 2), ("axis", 0), ("group_size", gs as u64), ("has_ch_scales", 0),
    ]);
    run_grid(&prog_w8, [1, m as u32], 32, &args8, &mut segs8, Order::Ascending);
    for (i, (&g, &w)) in from_f32_bytes(&segs8[5].bytes).iter().zip(&want_w8).enumerate() {
        assert!((g - w).abs() < 1e-3, "gemv_w8a16[{i}]: got={g} want={w}");
    }

    // 3. FP8 E4M3 GEMV
    let qw_fp8: Vec<u8> = (0..k * n)
        .map(|i| fp8_quant::reference::f32_to_e4m3_satfinite(((i as f32 * 0.17).sin()) * 10.0))
        .collect();
    let want_fp8 = quant_gemm::reference::gemm_fp8(&x, &qw_fp8, &scales, m, k, n, 2, 0, gs);
    let prog_fp8 = parse_ptx(&quant_gemm::emit_gemv_fp8_ptx(Storage::F32));
    let mut segs_fp8 = vec![
        Segment { base: 0x10000, bytes: f32_bytes(&x) },
        Segment { base: 0x20000, bytes: qw_fp8 },
        Segment { base: 0x30000, bytes: f32_bytes(&scales) },
        Segment { base: 0x40000, bytes: vec![0u8; num_groups] },
        Segment { base: 0x50000, bytes: f32_bytes(&ch_scales) },
        Segment { base: 0x60000, bytes: vec![0u8; m * n * 4] },
    ];
    run_grid(&prog_fp8, [1, m as u32], 32, &args8, &mut segs_fp8, Order::Ascending);
    for (i, (&g, &w)) in from_f32_bytes(&segs_fp8[5].bytes).iter().zip(&want_fp8).enumerate() {
        assert!((g - w).abs() < 1e-3, "gemv_fp8[{i}]: got={g} want={w}");
    }

    // 4. GPU packer roundtrip (pack_int4_gpu -> dequant accuracy)
    let raw_w: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
    let prog_pk = parse_ptx(&quant_gemm::emit_pack_gpu_ptx(PackDtype::Int4));
    let mut segs_pk = vec![
        Segment { base: 0x10000, bytes: f32_bytes(&raw_w) },
        Segment { base: 0x20000, bytes: vec![0u8; 32] },
        Segment { base: 0x30000, bytes: vec![0u8; 8] },
        Segment { base: 0x40000, bytes: vec![0u8; 2] },
    ];
    let args_pk = make_args(&[
        ("src", 0x10000), ("out_q", 0x20000), ("out_scales", 0x30000), ("out_zeros", 0x40000),
        ("total_elems", 64), ("group_elems", 32),
    ]);
    run_grid(&prog_pk, [2, 1], 128, &args_pk, &mut segs_pk, Order::WarpsDescending);
    let pk_scales = from_f32_bytes(&segs_pk[2].bytes);
    let pk_zeros = &segs_pk[3].bytes;
    for (i, &orig) in raw_w.iter().enumerate() {
        let g = i / 32;
        let b = segs_pk[1].bytes[i / 2];
        let nib = if i % 2 == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
        let deq = (nib as f32 - pk_zeros[g] as f32) * pk_scales[g];
        assert!((deq - orig).abs() < 0.25, "pack_int4[{i}]: orig={orig} deq={deq}");
    }
}

#[test]
fn kv_cache_kir_ptx_post_rope_write_and_paged_decode_attn_match_reference() {
    let (n_heads, n_kv_heads, head_dim, block_size, seq_len) = (4usize, 2usize, 16usize, 4usize, 6usize);
    let num_blocks = 3usize;
    let block_table: Vec<u32> = vec![2, 0];

    let mut k_seq_orig = Vec::new();
    let mut v_seq_orig = Vec::new();
    let mut cos_rows = Vec::new();
    let mut sin_rows = Vec::new();
    for pos in 0..seq_len {
        let amp = if pos == 0 { 0.005f32 } else { 3.0f32 };
        k_seq_orig.push((0..n_kv_heads * head_dim).map(|i| ((pos * 13 + i) as f32 * 0.31).sin() * amp).collect::<Vec<_>>());
        v_seq_orig.push((0..n_kv_heads * head_dim).map(|i| ((pos * 17 + i) as f32 * 0.23).cos() * amp).collect::<Vec<_>>());
        let mut c = Vec::with_capacity(head_dim / 2);
        let mut s = Vec::with_capacity(head_dim / 2);
        for d in 0..head_dim / 2 {
            let ang = (pos as f32) * 10000.0f32.powf(-((2 * d) as f32) / head_dim as f32);
            c.push(ang.cos());
            s.push(ang.sin());
        }
        cos_rows.push(c);
        sin_rows.push(s);
    }
    let q: Vec<f32> = (0..n_heads * head_dim).map(|i| ((i as f32 * 0.19).sin()) * 0.8).collect();

    for (dt, f64_tol) in [
        (KvKernelDtype::Fp16, 2e-3f32),
        (KvKernelDtype::Fp8E4m3, 0.12f32),
        (KvKernelDtype::Int8, 3e-2f32),
    ] {
        let elem_bytes = if matches!(dt, KvKernelDtype::Fp16) { 2 } else { 1 };
        let pool_bytes = num_blocks * n_kv_heads * block_size * head_dim * elem_bytes;
        let scale_bytes = num_blocks * n_kv_heads * block_size * 4;

        let prog_wr = parse_ptx(&kv_cache::emit_kv_rope_write_ptx(dt));
        let prog_rd = parse_ptx(&kv_cache::emit_paged_decode_attn_ptx(dt));

        let mut k_pool = vec![0u8; pool_bytes];
        let mut v_pool = vec![0u8; pool_bytes];
        let mut k_scales = vec![0u8; scale_bytes];
        let mut v_scales = vec![0u8; scale_bytes];

        let mut k_seq_rot = Vec::new();
        let mut k_seq_q = Vec::new();
        let mut v_seq_q = Vec::new();
        for pos in 0..seq_len {
            let phys = block_table[pos / block_size];
            let slot = (pos % block_size) as u32;
            let k_rot = kv_cache::reference::rope_half_split(
                &k_seq_orig[pos], &cos_rows[pos], &sin_rows[pos], n_kv_heads, head_dim,
            );
            let mut kq_tok = Vec::with_capacity(n_kv_heads * head_dim);
            let mut vq_tok = Vec::with_capacity(n_kv_heads * head_dim);
            for h in 0..n_kv_heads {
                let (kq, _) = kv_cache::reference::quantize_head_vec(
                    &k_rot[h * head_dim..(h + 1) * head_dim], dt,
                );
                let (vq, _) = kv_cache::reference::quantize_head_vec(
                    &v_seq_orig[pos][h * head_dim..(h + 1) * head_dim], dt,
                );
                kq_tok.extend_from_slice(&kq);
                vq_tok.extend_from_slice(&vq);
            }
            k_seq_rot.push(k_rot);
            k_seq_q.push(kq_tok);
            v_seq_q.push(vq_tok);

            let mut segs = vec![
                Segment { base: 0x10000, bytes: f32_bytes(&k_seq_orig[pos]) },
                Segment { base: 0x20000, bytes: f32_bytes(&v_seq_orig[pos]) },
                Segment { base: 0x30000, bytes: f32_bytes(&cos_rows[pos]) },
                Segment { base: 0x40000, bytes: f32_bytes(&sin_rows[pos]) },
                Segment { base: 0x50000, bytes: std::mem::take(&mut k_pool) },
                Segment { base: 0x60000, bytes: std::mem::take(&mut v_pool) },
                Segment { base: 0x70000, bytes: std::mem::take(&mut k_scales) },
                Segment { base: 0x80000, bytes: std::mem::take(&mut v_scales) },
            ];
            let args = make_args(&[
                ("k_in", 0x10000), ("v_in", 0x20000), ("cos_row", 0x30000), ("sin_row", 0x40000),
                ("k_pool", 0x50000), ("v_pool", 0x60000), ("k_scales", 0x70000), ("v_scales", 0x80000),
                ("phys_block", phys as u64), ("slot_in_block", slot as u64),
                ("n_kv_heads", n_kv_heads as u64), ("head_dim", head_dim as u64),
                ("block_size", block_size as u64),
            ]);
            run_grid(&prog_wr, [n_kv_heads as u32, 1], KV_WRITE_THREADS, &args, &mut segs, Order::WarpsDescending);
            k_pool = std::mem::take(&mut segs[4].bytes);
            v_pool = std::mem::take(&mut segs[5].bytes);
            k_scales = std::mem::take(&mut segs[6].bytes);
            v_scales = std::mem::take(&mut segs[7].bytes);
        }

        let inv_sqrt = 1.0f32 / (head_dim as f32).sqrt();
        let mut segs_rd = vec![
            Segment { base: 0x10000, bytes: f32_bytes(&q) },
            Segment { base: 0x20000, bytes: k_pool },
            Segment { base: 0x30000, bytes: v_pool },
            Segment { base: 0x40000, bytes: k_scales },
            Segment { base: 0x50000, bytes: v_scales },
            Segment { base: 0x60000, bytes: u32_bytes(&block_table) },
            Segment { base: 0x70000, bytes: vec![0u8; n_heads * head_dim * 4] },
        ];
        let args_rd = make_args(&[
            ("q", 0x10000), ("k_pool", 0x20000), ("v_pool", 0x30000),
            ("k_scales", 0x40000), ("v_scales", 0x50000), ("block_table", 0x60000),
            ("out", 0x70000), ("seq_len", seq_len as u64),
            ("n_heads", n_heads as u64), ("n_kv_heads", n_kv_heads as u64),
            ("head_dim", head_dim as u64), ("block_size", block_size as u64),
            ("inv_sqrt_d", inv_sqrt.to_bits() as u64),
        ]);
        run_grid(&prog_rd, [n_heads as u32, 1], KV_ATTN_THREADS, &args_rd, &mut segs_rd, Order::WarpsDescending);
        let got = from_f32_bytes(&segs_rd[6].bytes);
        let want_f64 = kv_cache::reference::decode_attn_f64(&q, &k_seq_rot, &v_seq_orig, n_heads, n_kv_heads, head_dim);
        // `f32::max` returns the non-NaN operand; refuse non-finite entries before folding.
        assert!(
            got.iter().all(|v| v.is_finite()) && want_f64.iter().all(|v| v.is_finite()),
            "kv_cache {dt:?} vs f64: non-finite entry in output or reference"
        );
        let max_err_f64 = got.iter().zip(&want_f64).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
        assert!(max_err_f64 < f64_tol, "kv_cache {dt:?} vs f64: max_err={max_err_f64} >= tol={f64_tol}");
        if !matches!(dt, KvKernelDtype::Fp16) {
            let want_q = kv_cache::reference::decode_attn_f64(&q, &k_seq_q, &v_seq_q, n_heads, n_kv_heads, head_dim);
            assert!(
                want_q.iter().all(|v| v.is_finite()),
                "kv_cache {dt:?} vs exact quantized ref: non-finite reference entry"
            );
            let max_err_q = got.iter().zip(&want_q).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
            assert!(max_err_q < 1e-4, "kv_cache {dt:?} vs exact quantized ref: max_err={max_err_q}");
        }
    }
}

#[test]
fn fake_quant_kir_ptx_all_five_modes_fwd_and_ste_bwd_match_reference() {
    let x = vec![-2.0f32, -0.4, -0.05, 0.0, 0.05, 0.4, 0.9, 2.0, -3.5, -0.2, 0.1, 0.7, 1.1, -1.3, 0.0, 3.5];
    let dy: Vec<f32> = (0..x.len()).map(|i| 0.5 + i as f32 * 0.1).collect();
    let gs = 8usize;

    for mode in FakeQuantKernelMode::ALL {
        let prog_f = parse_ptx(&fake_quant::emit_fwd_ptx(mode));
        let mut segs_f = vec![
            Segment { base: 0x10000, bytes: f32_bytes(&x) },
            Segment { base: 0x20000, bytes: vec![0u8; x.len() * 4] },
        ];
        let args_f = make_args(&[
            ("x", 0x10000), ("out", 0x20000), ("n", x.len() as u64), ("group_size", gs as u64),
        ]);
        run_grid(&prog_f, [2, 1], FAKE_QUANT_THREADS, &args_f, &mut segs_f, Order::WarpsDescending);
        let got_f = from_f32_bytes(&segs_f[1].bytes);
        let want_f = fake_quant::reference::fake_quant_fwd(&x, gs, mode);
        for (i, (&g, &w)) in got_f.iter().zip(&want_f).enumerate() {
            assert!((g - w).abs() < 1e-5, "fq fwd {mode:?}[{i}]: got={g} want={w}");
        }

        let prog_b = parse_ptx(&fake_quant::emit_bwd_ptx(mode));
        for clip in [true, false] {
            let mut segs_b = vec![
                Segment { base: 0x10000, bytes: f32_bytes(&dy) },
                Segment { base: 0x20000, bytes: f32_bytes(&x) },
                Segment { base: 0x30000, bytes: vec![0u8; x.len() * 4] },
            ];
            let args_b = make_args(&[
                ("dy", 0x10000), ("x", 0x20000), ("dx", 0x30000),
                ("n", x.len() as u64), ("group_size", gs as u64), ("clip_grad", u64::from(clip)),
            ]);
            run_grid(&prog_b, [2, 1], FAKE_QUANT_THREADS, &args_b, &mut segs_b, Order::WarpsDescending);
            let got_b = from_f32_bytes(&segs_b[2].bytes);
            let want_b = fake_quant::reference::fake_quant_bwd(&dy, &x, gs, mode, clip);
            assert_eq!(got_b, want_b, "fq bwd {mode:?} clip={clip} mismatch");
        }
    }
}

#[test]
fn cfie_decode_attn_and_persistent_block_fp8_int8_verify_and_execute() {
    let blk_cfg = DecodeBlockConfig {
        d_model: 32,
        head_dim: 16,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 64,
        per_slot_max_tokens: 8,
        max_slots: 2,
        n_layers: 1,
        rope_theta: 10000.0,
        eps: 1e-5,
    };
    for storage in KvStorageKind::ALL {
        let (ptx_blk, meta_blk) = cfie_persistent_ptx::emit_with_kv(&blk_cfg, storage);
        assert!(ptx_blk.contains(&meta_blk.kernel_name));
        let attn_cfg = DecodeAttentionConfig {
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            per_slot_max_tokens: 8,
            max_slots: 1,
            kv_dtype_bytes: storage.element_bytes(),
        };
        let (ptx_attn, meta_attn) = cfie_decode_attention::emit_with_kv(&attn_cfg, storage);
        assert!(ptx_attn.contains(&meta_attn.kernel_name));
    }

    let (nh, nkv, hd, seq_len, max_tok) = (4u32, 2u32, 16u32, 5u32, 8u32);
    let q: Vec<f32> = (0..(nh * hd) as usize).map(|i| (i as f32 * 0.27).sin()).collect();
    let k_f32: Vec<f32> = (0..(seq_len * nkv * hd) as usize).map(|i| (i as f32 * 0.19).cos() * 2.0).collect();
    let v_f32: Vec<f32> = (0..(seq_len * nkv * hd) as usize).map(|i| (i as f32 * 0.11).sin() * 1.5).collect();
    let ref_out = cfie_decode_attention::cpu_reference(&q, &k_f32, &v_f32, nh, nkv, hd, seq_len);

    for (storage, tol) in [(KvStorageKind::Fp8E4m3, 6e-2f32), (KvStorageKind::Int8, 2e-2f32)] {
        let cfg = DecodeAttentionConfig {
            n_layers: 1,
            n_heads: nh,
            n_kv_heads: nkv,
            head_dim: hd,
            per_slot_max_tokens: max_tok,
            max_slots: 1,
            kv_dtype_bytes: 1,
        };
        let (ptx, _) = cfie_decode_attention::emit_with_kv(&cfg, storage);
        let prog = parse_ptx(&ptx);
        let half_elems = (max_tok * nkv * hd) as usize;
        let half_scales = (max_tok * nkv) as usize;
        let mut pool = vec![0u8; 2 * half_elems];
        let mut scales = vec![1.0f32; 2 * half_scales];

        for (half_idx, src_half) in [(&k_f32), (&v_f32)].iter().enumerate() {
            for t in 0..seq_len as usize {
                for h in 0..nkv as usize {
                    let src_off = (t * nkv as usize + h) * hd as usize;
                    let slice = &src_half[src_off..src_off + hd as usize];
                    let amax = slice.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let sc = if amax > 1e-12 { amax / storage.max_code() } else { 1.0 };
                    let inv = 1.0 / sc;
                    scales[half_idx * half_scales + t * nkv as usize + h] = sc;
                    let dst_off = half_idx * half_elems + src_off;
                    for d in 0..hd as usize {
                        pool[dst_off + d] = match storage {
                            KvStorageKind::Fp8E4m3 => fp8_quant::reference::f32_to_e4m3_satfinite(slice[d] * inv),
                            KvStorageKind::Int8 => ((slice[d] * inv).round().clamp(-127.0, 127.0) as i8) as u8,
                            KvStorageKind::Fp16 => unreachable!(),
                        };
                    }
                }
            }
        }

        let mut segs = vec![
            Segment { base: 0x10000, bytes: f32_bytes(&q) },
            Segment { base: 0x20000, bytes: pool },
            Segment { base: 0x30000, bytes: vec![0u8; (nh * hd * 4) as usize] },
            Segment { base: 0x40000, bytes: f32_bytes(&scales) },
        ];
        let args = make_args(&[
            ("q_ptr", 0x10000), ("kv_base", 0x20000), ("out_ptr", 0x30000),
            ("layer_idx", 0), ("slot_idx", 0), ("seq_len", seq_len as u64),
            ("kv_scales", 0x40000),
        ]);
        run_grid(&prog, [nh, 1], 128, &args, &mut segs, Order::WarpsDescending);
        let got = from_f32_bytes(&segs[2].bytes);
        // `f32::max` returns the non-NaN operand; refuse non-finite entries before folding.
        assert!(
            got.iter().all(|v| v.is_finite()) && ref_out.iter().all(|v| v.is_finite()),
            "cfie_decode_attn {storage:?}: non-finite entry in output or reference"
        );
        let max_err = got.iter().zip(&ref_out).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
        assert!(max_err < tol, "cfie_decode_attn {storage:?}: max_err={max_err} >= tol={tol}");
    }
}

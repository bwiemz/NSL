//! Cooperative-CTA PTX execution gate for the overhauled KIR FlashAttention
//! kernels (native BF16 MMA, double-buffered `cp.async.cg`, low-register
//! `head_dim = 128` backward, packed `segment_ids` with warp-level tile-skip)
//! and the shared KIR FP8 / `CpAsyncZfill` primitives.
//!
//! Runs the ACTUAL lowered PTX instruction-by-instruction on the CPU CTA
//! interpreter (`tests/support/cta_ptx_interp.rs`), including across warp
//! interleavings (`Order::Ascending` and `Order::WarpsDescending`) to catch
//! any barrier hazard, and compares every output/gradient against exact f64
//! reference attention.

#[path = "../support/cta_ptx_interp.rs"]
#[allow(dead_code)]
mod interp;

use std::collections::HashMap;

use half::bf16;
use nsl_kir::backend_ptx::lower_kir_to_ptx;
use nsl_kir::kernel_ir::{
    AddressSpace, ConstValue, KirBuilder, KirConst, KirOp, KirTerminator, KirType, MmaOperandTy,
    SmemLayout, SmemRegion,
};
use nsl_kir::kernels::flash_attn::{bwd, fwd};
use nsl_kir::kernels::storage::Storage;

use interp::{run_cta, Launch, Order, Program, Segment};

struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16_vec(&mut self, n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|_| bf16::from_f32(self.next_f32() * amp).to_f32()).collect()
    }
}

fn to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &x in vals {
        out.extend_from_slice(&bf16::from_f32(x).to_bits().to_le_bytes());
    }
    out
}

fn from_bf16_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect()
}

fn from_f32_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn to_u16_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &x in vals {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Permute `[b, h, s, d]` <-> `[b, s, h, d]` for f32 vectors.
fn permute_bshd(src: &[f32], b: usize, h: usize, s: usize, d: usize, to_bshd: bool) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    for bi in 0..b {
        for hi in 0..h {
            for si in 0..s {
                let bhsd_off = ((bi * h + hi) * s + si) * d;
                let bshd_off = ((bi * s + si) * h + hi) * d;
                if to_bshd {
                    dst[bshd_off..bshd_off + d].copy_from_slice(&src[bhsd_off..bhsd_off + d]);
                } else {
                    dst[bhsd_off..bhsd_off + d].copy_from_slice(&src[bshd_off..bshd_off + d]);
                }
            }
        }
    }
    dst
}

fn ptx_str(bytes: &[u8]) -> &str {
    let slice = if bytes.last() == Some(&0) { &bytes[..bytes.len() - 1] } else { bytes };
    std::str::from_utf8(slice).expect("valid UTF-8 PTX")
}

fn run_grid(
    prog: &Program,
    grid: [u32; 3],
    threads: u32,
    dyn_smem: usize,
    args: &HashMap<String, u64>,
    global: &mut [Segment],
    order: Order,
) {
    let smem_total = prog.shared_bytes + dyn_smem;
    for cy in 0..grid[1] {
        for cx in 0..grid[0] {
            let mut launch = Launch {
                prog,
                args,
                global,
                shared: vec![0u8; smem_total],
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

#[derive(Clone, Copy, Debug)]
struct AttnShape {
    b: usize,
    h: usize,
    kvh: usize,
    s: usize,
    d: usize,
    causal: bool,
    bshd: bool,
}

/// Exact f64 reference forward + backward supporting optional per-position
/// `seg_ids` (`[b, s]`, cross-document pairs masked out).
#[allow(clippy::type_complexity)]
fn reference_attn_f64(
    sh: AttnShape,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    seg_ids: Option<&[u16]>,
    scale: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let AttnShape { b, h, kvh, s, d, causal, .. } = sh;
    let group = h / kvh;
    let mut o = vec![0.0f64; b * h * s * d];
    let mut lse = vec![0.0f64; b * h * s];
    let mut dq = vec![0.0f64; b * h * s * d];
    let mut dk = vec![0.0f64; b * kvh * s * d];
    let mut dv = vec![0.0f64; b * kvh * s * d];
    for bi in 0..b {
        for hi in 0..h {
            let kvh_i = hi / group;
            let qb = (bi * h + hi) * s * d;
            let kb = (bi * kvh + kvh_i) * s * d;
            for i in 0..s {
                let mut scores = vec![f64::NEG_INFINITY; s];
                for j in 0..s {
                    if causal && j > i {
                        continue;
                    }
                    if let Some(segs) = seg_ids
                        && segs[bi * s + i] != segs[bi * s + j]
                    {
                        continue;
                    }
                    let mut dot = 0.0f64;
                    for x in 0..d {
                        dot += (q[qb + i * d + x] as f64) * (k[kb + j * d + x] as f64);
                    }
                    scores[j] = dot * scale;
                }
                let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut p = vec![0.0f64; s];
                let mut l = 0.0f64;
                for j in 0..s {
                    if scores[j].is_finite() {
                        p[j] = (scores[j] - m).exp();
                        l += p[j];
                    }
                }
                for pj in &mut p {
                    *pj /= l;
                }
                lse[(bi * h + hi) * s + i] = m + l.ln();
                let mut o_row = vec![0.0f64; d];
                for j in 0..s {
                    if p[j] != 0.0 {
                        for x in 0..d {
                            o_row[x] += p[j] * (v[kb + j * d + x] as f64);
                        }
                    }
                }
                for x in 0..d {
                    o[qb + i * d + x] = o_row[x];
                }
                // Backward using BF16-rounded O (just as the backward kernel reads O_bf16).
                let mut d_row = 0.0f64;
                for x in 0..d {
                    let o_b = bf16::from_f32(o_row[x] as f32).to_f32() as f64;
                    d_row += (dout[qb + i * d + x] as f64) * o_b;
                }
                for j in 0..s {
                    if p[j] == 0.0 {
                        continue;
                    }
                    let mut dp = 0.0f64;
                    for x in 0..d {
                        dp += (dout[qb + i * d + x] as f64) * (v[kb + j * d + x] as f64);
                    }
                    let ds = p[j] * (dp - d_row);
                    for x in 0..d {
                        dq[qb + i * d + x] += scale * ds * (k[kb + j * d + x] as f64);
                        dk[kb + j * d + x] += scale * ds * (q[qb + i * d + x] as f64);
                        dv[kb + j * d + x] += p[j] * (dout[qb + i * d + x] as f64);
                    }
                }
            }
        }
    }
    (o, lse, dq, dk, dv)
}

#[allow(clippy::type_complexity)]
fn exec_flash_bf16_cpasync(
    sh: AttnShape,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    seg_ids: Option<&[u16]>,
    scale: f32,
    order: Order,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let packed = seg_ids.is_some();
    let q_mem = if sh.bshd { permute_bshd(q, sh.b, sh.h, sh.s, sh.d, true) } else { q.to_vec() };
    let k_mem = if sh.bshd { permute_bshd(k, sh.b, sh.kvh, sh.s, sh.d, true) } else { k.to_vec() };
    let v_mem = if sh.bshd { permute_bshd(v, sh.b, sh.kvh, sh.s, sh.d, true) } else { v.to_vec() };
    let do_mem = if sh.bshd { permute_bshd(dout, sh.b, sh.h, sh.s, sh.d, true) } else { dout.to_vec() };

    let n_q = sh.b * sh.h * sh.s * sh.d;
    let n_kv = sh.b * sh.kvh * sh.s * sh.d;
    let n_l = sh.b * sh.h * sh.s;

    let mut segs = vec![
        Segment { base: 0x0100_0000, bytes: to_bf16_bytes(&q_mem) },   // 0: q
        Segment { base: 0x0200_0000, bytes: to_bf16_bytes(&k_mem) },   // 1: k
        Segment { base: 0x0300_0000, bytes: to_bf16_bytes(&v_mem) },   // 2: v
        Segment { base: 0x0400_0000, bytes: vec![0xFF; n_q * 2] },     // 3: o
        Segment { base: 0x0500_0000, bytes: vec![0xFF; n_l * 4] },     // 4: lse
        Segment { base: 0x0600_0000, bytes: to_bf16_bytes(&do_mem) },  // 5: dout
        Segment { base: 0x0700_0000, bytes: vec![0xFF; n_l * 4] },     // 6: dvec
        Segment { base: 0x0800_0000, bytes: vec![0xFF; n_q * 2] },     // 7: dq
        Segment { base: 0x0900_0000, bytes: vec![0xFF; n_kv * 2] },    // 8: dk
        Segment { base: 0x0A00_0000, bytes: vec![0xFF; n_kv * 2] },    // 9: dv
        Segment {
            base: 0x0B00_0000,
            bytes: seg_ids.map(to_u16_bytes).unwrap_or_else(|| vec![0u8; 4]),
        }, // 10: seg_ids
    ];

    // 1. Forward
    let fcfg = fwd::FwdConfig::new(sh.d as u32, sh.causal)
        .with_io(Storage::Bf16)
        .with_lpt(sh.causal)
        .with_bshd(sh.bshd)
        .with_mma_ty(MmaOperandTy::Bf16)
        .with_pipelined(true)
        .with_packed(packed);
    let fptx = fwd::ptx(fcfg);
    let fprog = interp::parse(ptx_str(&fptx));
    let mut fargs: HashMap<String, u64> = HashMap::from([
        ("q".into(), 0x0100_0000),
        ("k".into(), 0x0200_0000),
        ("v".into(), 0x0300_0000),
        ("o".into(), 0x0400_0000),
        ("lse".into(), 0x0500_0000),
        ("seq".into(), sh.s as u64),
        ("heads".into(), sh.h as u64),
        ("kv_heads".into(), sh.kvh as u64),
        ("scale".into(), scale.to_bits() as u64),
    ]);
    if packed {
        fargs.insert("seg_ids".into(), 0x0B00_0000);
    }
    run_grid(
        &fprog,
        fcfg.grid(sh.b as u32, sh.h as u32, sh.s as u32),
        fcfg.threads(),
        fcfg.smem_bytes() as usize,
        &fargs,
        &mut segs,
        order,
    );

    // 2. Backward pre-pass (atomic-free BF16 MMA)
    let bcfg = bwd::BwdConfig::new(sh.d as u32, sh.causal)
        .with_io(Storage::Bf16)
        .with_lpt(sh.causal)
        .with_bshd(sh.bshd)
        .with_mma_ty(MmaOperandTy::Bf16)
        .with_pipelined(true)
        .with_packed(packed);
    let pre_ptx = bwd::pre_ptx(bcfg);
    let pre_prog = interp::parse(ptx_str(&pre_ptx));
    let mut pre_args: HashMap<String, u64> = HashMap::from([
        ("dout".into(), 0x0600_0000),
        ("out".into(), 0x0400_0000),
        ("dvec".into(), 0x0700_0000),
        ("rows".into(), n_l as u64),
        ("seq".into(), sh.s as u64),
    ]);
    if sh.bshd {
        pre_args.insert("heads".into(), sh.h as u64);
    }
    run_grid(
        &pre_prog,
        bcfg.pre_grid(n_l as u32),
        bcfg.pre_threads(),
        0,
        &pre_args,
        &mut segs,
        order,
    );

    // 3. Backward dQ
    let dq_ptx = bwd::dq_ptx(bcfg);
    let dq_prog = interp::parse(ptx_str(&dq_ptx));
    let mut dq_args: HashMap<String, u64> = HashMap::from([
        ("q".into(), 0x0100_0000),
        ("k".into(), 0x0200_0000),
        ("v".into(), 0x0300_0000),
        ("dout".into(), 0x0600_0000),
        ("lse".into(), 0x0500_0000),
        ("dvec".into(), 0x0700_0000),
        ("dq".into(), 0x0800_0000),
        ("seq".into(), sh.s as u64),
        ("heads".into(), sh.h as u64),
        ("kv_heads".into(), sh.kvh as u64),
        ("scale".into(), scale.to_bits() as u64),
    ]);
    if packed {
        dq_args.insert("seg_ids".into(), 0x0B00_0000);
    }
    run_grid(
        &dq_prog,
        bcfg.dq_grid(sh.b as u32, sh.h as u32, sh.s as u32),
        bcfg.dq_threads(),
        bcfg.dq_smem_bytes() as usize,
        &dq_args,
        &mut segs,
        order,
    );

    // 4. Backward dK/dV
    let dkdv_ptx = bwd::dkdv_ptx(bcfg);
    let dkdv_prog = interp::parse(ptx_str(&dkdv_ptx));
    let mut dkdv_args: HashMap<String, u64> = HashMap::from([
        ("q".into(), 0x0100_0000),
        ("k".into(), 0x0200_0000),
        ("v".into(), 0x0300_0000),
        ("dout".into(), 0x0600_0000),
        ("lse".into(), 0x0500_0000),
        ("dvec".into(), 0x0700_0000),
        ("dk".into(), 0x0900_0000),
        ("dv".into(), 0x0A00_0000),
        ("seq".into(), sh.s as u64),
        ("heads".into(), sh.h as u64),
        ("kv_heads".into(), sh.kvh as u64),
        ("scale".into(), scale.to_bits() as u64),
    ]);
    if packed {
        dkdv_args.insert("seg_ids".into(), 0x0B00_0000);
    }
    run_grid(
        &dkdv_prog,
        bcfg.dkdv_grid(sh.b as u32, sh.kvh as u32, sh.s as u32),
        bcfg.dkdv_threads(),
        bcfg.dkdv_smem_bytes() as usize,
        &dkdv_args,
        &mut segs,
        order,
    );

    let o_raw = from_bf16_bytes(&segs[3].bytes);
    let lse = from_f32_bytes(&segs[4].bytes);
    let dq_raw = from_bf16_bytes(&segs[7].bytes);
    let dk_raw = from_bf16_bytes(&segs[8].bytes);
    let dv_raw = from_bf16_bytes(&segs[9].bytes);
    let unperm_q = |x: Vec<f32>| if sh.bshd { permute_bshd(&x, sh.b, sh.h, sh.s, sh.d, false) } else { x };
    let unperm_kv = |x: Vec<f32>| if sh.bshd { permute_bshd(&x, sh.b, sh.kvh, sh.s, sh.d, false) } else { x };
    (unperm_q(o_raw), lse, unperm_q(dq_raw), unperm_kv(dk_raw), unperm_kv(dv_raw))
}

fn rel_frob(got: &[f32], want: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "non-finite value at {i}: {g}");
        let e = g as f64 - w;
        num += e * e;
        den += w * w;
    }
    if den == 0.0 { num.sqrt() } else { (num / den).sqrt() }
}

#[test]
fn bf16_mma_cpasync_forward_and_backward_match_f64_reference() {
    let cases = [
        // hd=64 causal GQA 4:2 BSHD ragged seq, WarpsDescending to check barrier safety
        (AttnShape { b: 1, h: 4, kvh: 2, s: 45, d: 64, causal: true, bshd: true }, 1.0f32, Order::WarpsDescending, 101u64),
        // hd=64 extreme tiny dO (1e-18): would underflow to 0 in f16 without prescaling; native BF16 MMA keeps exact gradients!
        (AttnShape { b: 1, h: 2, kvh: 1, s: 35, d: 64, causal: true, bshd: false }, 1e-18f32, Order::Ascending, 102u64),
        // hd=128 causal GQA 2:1 BSHD ragged seq with extreme large dO (1e6): exercises SMEM-staged Q/dO in dQ and remat/streamed dK/dV!
        (AttnShape { b: 1, h: 2, kvh: 1, s: 37, d: 128, causal: true, bshd: true }, 1e6f32, Order::Ascending, 103u64),
        // hd=128 full attention BHSD
        (AttnShape { b: 1, h: 2, kvh: 2, s: 25, d: 128, causal: false, bshd: false }, 1.0f32, Order::WarpsDescending, 104u64),
    ];
    for (sh, amp, order, seed) in cases {
        let mut rng = Lcg(seed);
        let q = rng.bf16_vec(sh.b * sh.h * sh.s * sh.d, 1.0);
        let k = rng.bf16_vec(sh.b * sh.kvh * sh.s * sh.d, 1.0);
        let v = rng.bf16_vec(sh.b * sh.kvh * sh.s * sh.d, 1.0);
        let dout = rng.bf16_vec(sh.b * sh.h * sh.s * sh.d, amp);
        let scale = 1.0 / (sh.d as f32).sqrt();

        let (o, lse, dq, dk, dv) = exec_flash_bf16_cpasync(sh, &q, &k, &v, &dout, None, scale, order);
        let (o_ref, lse_ref, dq_ref, dk_ref, dv_ref) =
            reference_attn_f64(sh, &q, &k, &v, &dout, None, scale as f64);

        let eo = rel_frob(&o, &o_ref);
        // `f64::max` returns the non-NaN operand; refuse non-finite LSE before folding.
        assert!(
            lse.iter().all(|v| v.is_finite()) && lse_ref.iter().all(|v| v.is_finite()),
            "{sh:?}: non-finite LSE value"
        );
        let else_max = lse
            .iter()
            .zip(&lse_ref)
            .map(|(&g, &w)| (g as f64 - w).abs())
            .fold(0.0f64, f64::max);
        let edq = rel_frob(&dq, &dq_ref);
        let edk = rel_frob(&dk, &dk_ref);
        let edv = rel_frob(&dv, &dv_ref);
        eprintln!(
            "{sh:?} amp={amp:e} {order:?}: O={eo:.2e} lse_max={else_max:.2e} dQ={edq:.2e} dK={edk:.2e} dV={edv:.2e}"
        );
        // BF16 has 7-bit mantissa (~3.9e-3 half-ULP). Across chained MMAs + bf16 output rounding, rel frob < 1.5e-2.
        assert!(eo < 1e-2, "{sh:?}: O rel frob {eo}");
        assert!(else_max < 2e-3, "{sh:?}: lse max err {else_max}");
        assert!(edq < 2e-2, "{sh:?} amp={amp:e}: dQ rel frob {edq}");
        assert!(edk < 2e-2, "{sh:?} amp={amp:e}: dK rel frob {edk}");
        assert!(edv < 2e-2, "{sh:?} amp={amp:e}: dV rel frob {edv}");
    }
}

#[test]
fn packed_segment_ids_forward_and_backward_isolate_documents_and_match_f64() {
    // 3 documents crossing tile boundaries:
    //   doc 0: [0..19)   (length 19)
    //   doc 1: [19..51)  (length 32)
    //   doc 2: [51..70)  (length 19)
    // Total seq = 70: exercises tile-skip (doc 2 queries skip tile 0 [0..32] / [0..16]),
    // interior uniform-doc fast path (plain_blk), and mixed-doc boundary masking!
    let mut seg_ids = Vec::with_capacity(70);
    seg_ids.extend(std::iter::repeat_n(0u16, 19));
    seg_ids.extend(std::iter::repeat_n(1u16, 32));
    seg_ids.extend(std::iter::repeat_n(2u16, 19));

    for sh in [
        AttnShape { b: 1, h: 2, kvh: 1, s: 70, d: 64, causal: true, bshd: true },
        AttnShape { b: 1, h: 2, kvh: 1, s: 70, d: 128, causal: true, bshd: true },
        AttnShape { b: 1, h: 2, kvh: 2, s: 70, d: 64, causal: false, bshd: false },
    ] {
        let mut rng = Lcg(0x7070 + sh.d as u64 + u64::from(sh.causal));
        let q = rng.bf16_vec(sh.b * sh.h * sh.s * sh.d, 1.0);
        let k = rng.bf16_vec(sh.b * sh.kvh * sh.s * sh.d, 1.0);
        let v = rng.bf16_vec(sh.b * sh.kvh * sh.s * sh.d, 1.0);
        let dout = rng.bf16_vec(sh.b * sh.h * sh.s * sh.d, 1.0);
        let scale = 1.0 / (sh.d as f32).sqrt();

        let (o1, lse1, dq1, dk1, dv1) =
            exec_flash_bf16_cpasync(sh, &q, &k, &v, &dout, Some(&seg_ids), scale, Order::Ascending);
        let (o_ref, lse_ref, dq_ref, dk_ref, dv_ref) =
            reference_attn_f64(sh, &q, &k, &v, &dout, Some(&seg_ids), scale as f64);

        let eo = rel_frob(&o1, &o_ref);
        assert!(
            lse1.iter().all(|v| v.is_finite()) && lse_ref.iter().all(|v| v.is_finite()),
            "packed {sh:?}: non-finite LSE value"
        );
        let else_max = lse1.iter().zip(&lse_ref).map(|(&g, &w)| (g as f64 - w).abs()).fold(0.0f64, f64::max);
        let edq = rel_frob(&dq1, &dq_ref);
        let edk = rel_frob(&dk1, &dk_ref);
        let edv = rel_frob(&dv1, &dv_ref);
        eprintln!(
            "packed {sh:?}: O={eo:.2e} lse_max={else_max:.2e} dQ={edq:.2e} dK={edk:.2e} dV={edv:.2e}"
        );
        assert!(eo < 1e-2, "packed {sh:?}: O rel frob {eo}");
        assert!(else_max < 2e-3, "packed {sh:?}: lse max {else_max}");
        assert!(edq < 2e-2, "packed {sh:?}: dQ rel frob {edq}");
        assert!(edk < 2e-2, "packed {sh:?}: dK rel frob {edk}");
        assert!(edv < 2e-2, "packed {sh:?}: dV rel frob {edv}");

        // Cross-document isolation test: massively perturb doc 1 [19..51) and
        // assert doc 0 [0..19) and doc 2 [51..70) are BIT-FOR-BIT UNCHANGED!
        let mut q2 = q.clone();
        let mut k2 = k.clone();
        let mut v2 = v.clone();
        let mut do2 = dout.clone();
        for hi in 0..sh.h {
            for pos in 19..51 {
                for x in 0..sh.d {
                    let idx = (hi * sh.s + pos) * sh.d + x;
                    q2[idx] = bf16::from_f32(q2[idx] + 50.0).to_f32();
                    do2[idx] = bf16::from_f32(do2[idx] - 75.0).to_f32();
                }
            }
        }
        for kvh_i in 0..sh.kvh {
            for pos in 19..51 {
                for x in 0..sh.d {
                    let idx = (kvh_i * sh.s + pos) * sh.d + x;
                    k2[idx] = bf16::from_f32(k2[idx] - 40.0).to_f32();
                    v2[idx] = bf16::from_f32(v2[idx] + 80.0).to_f32();
                }
            }
        }
        let (o2, lse2, dq2, dk2, dv2) =
            exec_flash_bf16_cpasync(sh, &q2, &k2, &v2, &do2, Some(&seg_ids), scale, Order::Ascending);

        for hi in 0..sh.h {
            for pos in (0..19).chain(51..70) {
                assert_eq!(
                    lse1[hi * sh.s + pos].to_bits(),
                    lse2[hi * sh.s + pos].to_bits(),
                    "packed {sh:?}: lse leaked across doc boundary at h={hi} pos={pos}"
                );
                for x in 0..sh.d {
                    let idx = (hi * sh.s + pos) * sh.d + x;
                    assert_eq!(
                        o1[idx].to_bits(),
                        o2[idx].to_bits(),
                        "packed {sh:?}: O leaked across doc boundary at h={hi} pos={pos} d={x}"
                    );
                    assert_eq!(
                        dq1[idx].to_bits(),
                        dq2[idx].to_bits(),
                        "packed {sh:?}: dQ leaked across doc boundary at h={hi} pos={pos} d={x}"
                    );
                }
            }
        }
        for kvh_i in 0..sh.kvh {
            for pos in (0..19).chain(51..70) {
                for x in 0..sh.d {
                    let idx = (kvh_i * sh.s + pos) * sh.d + x;
                    assert_eq!(
                        dk1[idx].to_bits(),
                        dk2[idx].to_bits(),
                        "packed {sh:?}: dK leaked across doc boundary at kvh={kvh_i} pos={pos} d={x}"
                    );
                    assert_eq!(
                        dv1[idx].to_bits(),
                        dv2[idx].to_bits(),
                        "packed {sh:?}: dV leaked across doc boundary at kvh={kvh_i} pos={pos} d={x}"
                    );
                }
            }
        }
    }
}

#[test]
fn shared_kir_cp_async_zfill_and_fp8_ops_execute_accurately() {
    // 1. CpAsyncZfill partial copy (src_size = 6 of 16 bytes -> trailing 10 bytes zero-filled!)
    let cp_ir = {
        let mut b = KirBuilder::new("test_cp_async_zfill_exec");
        let src = b.add_param("src", KirType::Ptr(Box::new(KirType::U16), AddressSpace::Global), AddressSpace::Global);
        let dst = b.add_param("dst", KirType::Ptr(Box::new(KirType::U32), AddressSpace::Global), AddressSpace::Global);
        let sz = b.add_param("sz", KirType::U32, AddressSpace::Local);
        b.set_smem_layout(SmemLayout {
            regions: vec![SmemRegion { name: "s".into(), bytes: 16, align: 16, elem: KirType::U32 }],
            dynamic: false,
        });
        let e = b.new_block();
        b.set_block(e);
        let s = b.new_typed_var(KirType::Ptr(Box::new(KirType::U32), AddressSpace::Shared));
        b.emit(KirOp::SharedRegion { dst: s, region: 0 });
        b.emit(KirOp::CpAsyncZfill { dst: s, src, bytes: 16, src_size: sz });
        b.emit(KirOp::CpAsyncCommit);
        b.emit(KirOp::CpAsyncWait { pending: 0 });
        b.emit(KirOp::Barrier);
        for i in 0..4u32 {
            let idx = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Const(idx, KirConst { ty: KirType::U32, value: ConstValue::U32(i) }));
            let ps = b.new_typed_var(KirType::Ptr(Box::new(KirType::U32), AddressSpace::Shared));
            b.emit(KirOp::PtrOffset(ps, s, idx));
            let v = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Load(v, ps, AddressSpace::Shared));
            let pd = b.new_typed_var(KirType::Ptr(Box::new(KirType::U32), AddressSpace::Global));
            b.emit(KirOp::PtrOffset(pd, dst, idx));
            b.emit(KirOp::Store(pd, v, AddressSpace::Global));
        }
        b.terminate(KirTerminator::Return);
        b.finalize()
    };
    assert_eq!(cp_ir.verify(), Ok(()));
    let cp_ptx = lower_kir_to_ptx(&cp_ir);
    let cp_prog = interp::parse(ptx_str(&cp_ptx));
    let src_bytes: Vec<u8> = (1u8..=16u8).collect();
    let mut segs = vec![
        Segment { base: 0x0100_0000, bytes: src_bytes },
        Segment { base: 0x0200_0000, bytes: vec![0xAA; 16] },
    ];
    let args = HashMap::from([
        ("src".into(), 0x0100_0000),
        ("dst".into(), 0x0200_0000),
        ("sz".into(), 6),
    ]);
    run_grid(&cp_prog, [1, 1, 1], 1, 0, &args, &mut segs, Order::Ascending);
    assert_eq!(&segs[1].bytes[..6], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(&segs[1].bytes[6..], &[0u8; 10]);

    // 2. PackE5m2x4 + UnpackE5m2x2 + PackE4m3x4 + UnpackE4m3x2 exact roundtrip!
    let fp8_ir = {
        let mut b = KirBuilder::new("test_fp8_roundtrip_exec");
        let inp = b.add_param("inp", KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global), AddressSpace::Global);
        let out_e5 = b.add_param("out_e5", KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global), AddressSpace::Global);
        let out_e4 = b.add_param("out_e4", KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global), AddressSpace::Global);
        let e = b.new_block();
        b.set_block(e);
        let mut vals = [0; 4];
        for (i, slot) in vals.iter_mut().enumerate() {
            let idx = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Const(idx, KirConst { ty: KirType::U32, value: ConstValue::U32(i as u32) }));
            let p = b.new_typed_var(KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
            b.emit(KirOp::PtrOffset(p, inp, idx));
            let v = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Load(v, p, AddressSpace::Global));
            *slot = v;
        }
        let p_e5 = b.new_typed_var(KirType::U32);
        b.emit(KirOp::PackE5m2x4 { dst: p_e5, vals });
        let p_e4 = b.new_typed_var(KirType::U32);
        b.emit(KirOp::PackE4m3x4 { dst: p_e4, vals });
        let sh16 = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Const(sh16, KirConst { ty: KirType::U32, value: ConstValue::U32(16) }));
        let p_e5_hi = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Shr(p_e5_hi, p_e5, sh16));
        let p_e4_hi = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Shr(p_e4_hi, p_e4, sh16));

        let (e5_0, e5_1, e5_2, e5_3) = (
            b.new_typed_var(KirType::F32),
            b.new_typed_var(KirType::F32),
            b.new_typed_var(KirType::F32),
            b.new_typed_var(KirType::F32),
        );
        b.emit(KirOp::UnpackE5m2x2 { dst: [e5_0, e5_1], src: p_e5 });
        b.emit(KirOp::UnpackE5m2x2 { dst: [e5_2, e5_3], src: p_e5_hi });
        let (e4_0, e4_1, e4_2, e4_3) = (
            b.new_typed_var(KirType::F32),
            b.new_typed_var(KirType::F32),
            b.new_typed_var(KirType::F32),
            b.new_typed_var(KirType::F32),
        );
        b.emit(KirOp::UnpackE4m3x2 { dst: [e4_0, e4_1], src: p_e4 });
        b.emit(KirOp::UnpackE4m3x2 { dst: [e4_2, e4_3], src: p_e4_hi });

        for (i, (v5, v4)) in [(e5_0, e4_0), (e5_1, e4_1), (e5_2, e4_2), (e5_3, e4_3)].into_iter().enumerate() {
            let idx = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Const(idx, KirConst { ty: KirType::U32, value: ConstValue::U32(i as u32) }));
            let p5 = b.new_typed_var(KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
            b.emit(KirOp::PtrOffset(p5, out_e5, idx));
            b.emit(KirOp::Store(p5, v5, AddressSpace::Global));
            let p4 = b.new_typed_var(KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
            b.emit(KirOp::PtrOffset(p4, out_e4, idx));
            b.emit(KirOp::Store(p4, v4, AddressSpace::Global));
        }
        b.terminate(KirTerminator::Return);
        b.finalize()
    };
    assert_eq!(fp8_ir.verify(), Ok(()));
    let fp8_ptx = lower_kir_to_ptx(&fp8_ir);
    let fp8_prog = interp::parse(ptx_str(&fp8_ptx));
    // Exact values representable in BOTH E4M3 and E5M2: [1.5, -2.0, 0.25, 16.0]
    let input = [1.5f32, -2.0, 0.25, 16.0];
    let mut in_bytes = Vec::new();
    for x in input {
        in_bytes.extend_from_slice(&x.to_le_bytes());
    }
    let mut segs = vec![
        Segment { base: 0x0100_0000, bytes: in_bytes },
        Segment { base: 0x0200_0000, bytes: vec![0; 16] },
        Segment { base: 0x0300_0000, bytes: vec![0; 16] },
    ];
    let args = HashMap::from([
        ("inp".into(), 0x0100_0000),
        ("out_e5".into(), 0x0200_0000),
        ("out_e4".into(), 0x0300_0000),
    ]);
    run_grid(&fp8_prog, [1, 1, 1], 1, 0, &args, &mut segs, Order::Ascending);
    assert_eq!(from_f32_bytes(&segs[1].bytes), input);
    assert_eq!(from_f32_bytes(&segs[2].bytes), input);
}

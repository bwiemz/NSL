//! Cooperative-CTA PTX execution gate for:
//! 1. BF16 and mixed-storage KIR dropout (`nsl_dropout_{key,apply,bwd}_{bf16,...}`),
//! 2. Fused multi-tensor KIR Lion (`nsl_fase_fused_lion_multi_f32{,_mbf16}{,_keepmp}`),
//! 3. BF16 Muon Newton-Schulz KIR kernels (`nsl_muon_batch_{pack,poly,update}_bf16`).
//!
//! Runs the ACTUAL lowered PTX instruction-by-instruction on `cta_ptx_interp.rs`
//! and checks bit-for-bit equality against exact Rust host reference math.

#[path = "../support/cta_ptx_interp.rs"]
#[allow(dead_code)]
mod interp;

use std::collections::HashMap;

use half::bf16;
use nsl_kir::kernels::dropout::{
    dropout_apply_bf16_ptx, dropout_bwd_bf16_ptx, dropout_bwd_st_ptx, dropout_key_bf16_ptx,
    dropout_key_st_ptx, DROPOUT_HASH_MULTIPLIERS, DROPOUT_HASH_SHIFTS, DROPOUT_KEY_MAGIC,
    DROPOUT_KEY_WORDS,
};
use nsl_kir::kernels::muon_batch::{ptx_bf16, MuonBatchBf16Op, MUON_BATCH_BLOCK};
use nsl_kir::kernels::optim::{fase_lion_multi_ptx, FirstMoment, MpTail};
use nsl_kir::kernels::storage::Storage;

use interp::{run_cta, Launch, Order, Program, Segment};

fn ptx_str(bytes: &[u8]) -> &str {
    let slice = if bytes.last() == Some(&0) { &bytes[..bytes.len() - 1] } else { bytes };
    std::str::from_utf8(slice).expect("valid UTF-8 PTX")
}

fn run_grid(
    prog: &Program,
    grid: [u32; 3],
    threads: u32,
    args: &HashMap<String, u64>,
    global: &mut [Segment],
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
            run_cta(&mut launch, Order::Ascending);
        }
    }
}

fn host_hash_keep(seed: u64, i: u64, threshold: u32) -> bool {
    let round = |mut x: u32, k: usize| -> u32 {
        x = x.wrapping_mul(DROPOUT_HASH_MULTIPLIERS[k]);
        x ^ (x >> DROPOUT_HASH_SHIFTS[k])
    };
    let c = seed.wrapping_add(i);
    let lo = c as u32;
    let hi = (c >> 32) as u32;
    let g = round(round(round(hi, 0), 1), 2);
    let h = round(round(round(lo, 0).wrapping_add(g), 1), 2);
    h < threshold
}

fn to_f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn from_f32_bytes(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| bf16::from_f32(x).to_bits().to_le_bytes()).collect()
}

fn from_bf16_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

#[test]
fn dropout_bf16_key_apply_and_bwd_match_host_bit_for_bit() {
    let n = 300usize;
    let inp_f32: Vec<f32> = (0..n)
        .map(|i| bf16::from_f32(((i as f32) * 0.137).sin() * 3.5).to_f32())
        .collect();
    let dy_f32: Vec<f32> = (0..n)
        .map(|i| bf16::from_f32(((i as f32) * 0.291).cos() * 2.25).to_f32())
        .collect();
    let p = 0.25f64;
    let threshold = ((1.0 - p) * (u32::MAX as f64)) as u32;
    let scale = (1.0 / (1.0 - p)) as f32;
    let seed: u64 = (3u64 << 32) | 0xDEAD_BEEF;

    let mut segs = vec![
        Segment { base: 0x0100_0000, bytes: to_bf16_bytes(&inp_f32) },       // 0: inp bf16
        Segment { base: 0x0200_0000, bytes: vec![0xAA; n * 2] },             // 1: out bf16
        Segment { base: 0x0300_0000, bytes: vec![0u8; DROPOUT_KEY_WORDS * 4] }, // 2: key
        Segment { base: 0x0400_0000, bytes: vec![0xBB; n * 2] },             // 3: apply out bf16
        Segment { base: 0x0500_0000, bytes: to_bf16_bytes(&dy_f32) },        // 4: dy bf16
        Segment { base: 0x0600_0000, bytes: vec![0xCC; n * 2] },             // 5: dx bf16
        Segment {
            base: 0x0700_0000,
            bytes: [seed as u32, (seed >> 32) as u32].iter().flat_map(|w| w.to_le_bytes()).collect(),
        }, // 6: seed_ptr
    ];

    let grid = [(n as u32).div_ceil(256), 1, 1];

    // 1. Forward key (using indirect seed_ptr to also verify CUDA-graph seed_ptr path!)
    let key_prog = interp::parse(ptx_str(&dropout_key_bf16_ptx()));
    let key_args = HashMap::from([
        ("inp".into(), 0x0100_0000),
        ("out".into(), 0x0200_0000),
        ("key".into(), 0x0300_0000),
        ("len".into(), n as u64),
        ("threshold".into(), threshold as u64),
        ("scale".into(), scale.to_bits() as u64),
        ("seed".into(), 0),
        ("seed_ptr".into(), 0x0700_0000),
    ]);
    run_grid(&key_prog, grid, 256, &key_args, &mut segs);

    let key_words: Vec<u32> = segs[2]
        .bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(key_words[0], DROPOUT_KEY_MAGIC);
    assert_eq!(key_words[1], seed as u32);
    assert_eq!(key_words[2], (seed >> 32) as u32);
    assert_eq!(key_words[3], threshold);
    assert_eq!(key_words[4], scale.to_bits());
    assert_eq!(key_words[5], n as u32);

    let want_out: Vec<u16> = (0..n)
        .map(|i| {
            let keep = host_hash_keep(seed, i as u64, threshold);
            let f = if keep { scale } else { 0.0 };
            bf16::from_f32(inp_f32[i] * f).to_bits()
        })
        .collect();
    assert_eq!(from_bf16_u16(&segs[1].bytes), want_out, "dropout_key_bf16 bit-exact mismatch");

    // 2. Replay apply_bf16 matches forward bit-for-bit
    let apply_prog = interp::parse(ptx_str(&dropout_apply_bf16_ptx()));
    let apply_args = HashMap::from([
        ("inp".into(), 0x0100_0000),
        ("out".into(), 0x0400_0000),
        ("key".into(), 0x0300_0000),
        ("len".into(), n as u64),
        ("threshold".into(), threshold as u64),
        ("scale".into(), scale.to_bits() as u64),
    ]);
    run_grid(&apply_prog, grid, 256, &apply_args, &mut segs);
    assert_eq!(segs[3].bytes, segs[1].bytes, "apply_bf16 must match key_bf16 bit-for-bit");

    // 3. Backward bwd_bf16 matches (dy * m) * scale RNE -> bf16 bit-for-bit
    let bwd_prog = interp::parse(ptx_str(&dropout_bwd_bf16_ptx()));
    let bwd_args = HashMap::from([
        ("grad".into(), 0x0500_0000),
        ("dx".into(), 0x0600_0000),
        ("key".into(), 0x0300_0000),
        ("len".into(), n as u64),
        ("threshold".into(), threshold as u64),
        ("scale".into(), scale.to_bits() as u64),
    ]);
    run_grid(&bwd_prog, grid, 256, &bwd_args, &mut segs);
    let want_dx: Vec<u16> = (0..n)
        .map(|i| {
            let m = if host_hash_keep(seed, i as u64, threshold) { 1.0f32 } else { 0.0f32 };
            bf16::from_f32((dy_f32[i] * m) * scale).to_bits()
        })
        .collect();
    assert_eq!(from_bf16_u16(&segs[5].bytes), want_dx, "dropout_bwd_bf16 bit-exact mismatch");

    // 4. Corrupted key poisons output with NaN
    segs[2].bytes[0] ^= 0xFF;
    run_grid(&bwd_prog, grid, 256, &bwd_args, &mut segs);
    for (i, bits) in from_bf16_u16(&segs[5].bytes).into_iter().enumerate() {
        assert!(bf16::from_bits(bits).is_nan(), "poisoned key must yield NaN at {i}");
    }

    // 5. Mixed storage: f32 -> bf16 forward & bf16 -> f32 backward
    let mix_fwd = interp::parse(ptx_str(&dropout_key_st_ptx(Storage::F32, Storage::Bf16)));
    let mix_bwd = interp::parse(ptx_str(&dropout_bwd_st_ptx(Storage::Bf16, Storage::F32)));
    let mut msegs = vec![
        Segment { base: 0x0100_0000, bytes: to_f32_bytes(&inp_f32) },
        Segment { base: 0x0200_0000, bytes: vec![0; n * 2] },
        Segment { base: 0x0300_0000, bytes: vec![0; DROPOUT_KEY_WORDS * 4] },
        Segment { base: 0x0400_0000, bytes: to_bf16_bytes(&dy_f32) },
        Segment { base: 0x0500_0000, bytes: vec![0; n * 4] },
    ];
    let mf_args = HashMap::from([
        ("inp".into(), 0x0100_0000),
        ("out".into(), 0x0200_0000),
        ("key".into(), 0x0300_0000),
        ("len".into(), n as u64),
        ("threshold".into(), threshold as u64),
        ("scale".into(), scale.to_bits() as u64),
        ("seed".into(), seed),
        ("seed_ptr".into(), 0),
    ]);
    run_grid(&mix_fwd, grid, 256, &mf_args, &mut msegs);
    assert_eq!(from_bf16_u16(&msegs[1].bytes), want_out);
    let mb_args = HashMap::from([
        ("grad".into(), 0x0400_0000),
        ("dx".into(), 0x0500_0000),
        ("key".into(), 0x0300_0000),
        ("len".into(), n as u64),
        ("threshold".into(), threshold as u64),
        ("scale".into(), scale.to_bits() as u64),
    ]);
    run_grid(&mix_bwd, grid, 256, &mb_args, &mut msegs);
    let want_dx_f32: Vec<u32> = (0..n)
        .map(|i| {
            let m = if host_hash_keep(seed, i as u64, threshold) { 1.0f32 } else { 0.0f32 };
            ((dy_f32[i] * m) * scale).to_bits()
        })
        .collect();
    let got_dx_f32: Vec<u32> = from_f32_bytes(&msegs[4].bytes).iter().map(|x| x.to_bits()).collect();
    assert_eq!(got_dx_f32, want_dx_f32);
}

#[test]
fn lion_multi_all_four_variants_match_host_bit_for_bit() {
    // 3 heterogeneous tensors spanning multiple 256-thread blocks: [17, 259, 64]
    let lens = [17u32, 259u32, 64u32];
    let mut bptab = Vec::<u32>::new();
    let mut bbtab = Vec::<u32>::new();
    for (p, &n) in lens.iter().enumerate() {
        let mut base = 0u32;
        while base < n {
            bptab.push(p as u32);
            bbtab.push(base);
            base += 256;
        }
    }
    let blocks = bptab.len() as u32;

    for fm in [FirstMoment::F32, FirstMoment::Bf16] {
        for tail in [MpTail::Zero, MpTail::Keep] {
            for (has_wd, mp_scale) in [(false, 1.0f32), (true, 0.25f32)] {
                let b1 = 0.9f32;
                let omb1 = 0.1f32;
                let b2 = 0.99f32;
                let omb2 = 0.01f32;
                let lr = 3e-4f32;
                let wd = if has_wd { 0.1f32 } else { 0.0f32 };
                let neg_lr = -lr;
                let wd_decay = 1.0f32 - lr * wd;

                let mut thetas_in = Vec::new();
                let mut ms_in = Vec::new();
                let mut mps_in = Vec::new();
                for (p, &n) in lens.iter().enumerate() {
                    let th: Vec<f32> = (0..n).map(|i| ((p * 37 + i as usize) as f32 * 0.17).sin()).collect();
                    let mut m: Vec<f32> = (0..n).map(|i| ((p * 53 + i as usize) as f32 * 0.23).cos() * 0.5).collect();
                    let mut mp: Vec<f32> = (0..n).map(|i| ((p * 19 + i as usize) as f32 * 0.31).sin() * 2.0).collect();
                    // Force exact c == 0.0 at index 0 to test sign(0.0) == 0.0!
                    m[0] = 0.0;
                    mp[0] = 0.0;
                    if fm == FirstMoment::Bf16 {
                        for x in &mut m {
                            *x = bf16::from_f32(*x).to_f32();
                        }
                    }
                    thetas_in.push(th);
                    ms_in.push(m);
                    mps_in.push(mp);
                }

                let mut segs = Vec::new();
                let mut t_addrs = Vec::new();
                let mut m_addrs = Vec::new();
                let mut mp_addrs = Vec::new();
                for p in 0..lens.len() {
                    let tb = 0x1000_0000 + (p as u64) * 0x0010_0000;
                    let mb = 0x2000_0000 + (p as u64) * 0x0010_0000;
                    let mpb = 0x3000_0000 + (p as u64) * 0x0010_0000;
                    t_addrs.push(tb);
                    m_addrs.push(mb);
                    mp_addrs.push(mpb);
                    segs.push(Segment { base: tb, bytes: to_f32_bytes(&thetas_in[p]) });
                    segs.push(Segment {
                        base: mb,
                        bytes: match fm {
                            FirstMoment::F32 => to_f32_bytes(&ms_in[p]),
                            FirstMoment::Bf16 => to_bf16_bytes(&ms_in[p]),
                        },
                    });
                    segs.push(Segment { base: mpb, bytes: to_f32_bytes(&mps_in[p]) });
                }
                let u64_bytes = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
                let u32_bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
                segs.push(Segment { base: 0x4000_0000, bytes: u64_bytes(&t_addrs) });
                segs.push(Segment { base: 0x4100_0000, bytes: u64_bytes(&m_addrs) });
                segs.push(Segment { base: 0x4200_0000, bytes: u64_bytes(&mp_addrs) });
                segs.push(Segment { base: 0x4300_0000, bytes: u32_bytes(&lens) });
                segs.push(Segment { base: 0x4400_0000, bytes: u32_bytes(&bptab) });
                segs.push(Segment { base: 0x4500_0000, bytes: u32_bytes(&bbtab) });

                let prog = interp::parse(ptx_str(&fase_lion_multi_ptx(fm, tail)));
                let args = HashMap::from([
                    ("ttab".into(), 0x4000_0000),
                    ("mtab".into(), 0x4100_0000),
                    ("mptab".into(), 0x4200_0000),
                    ("ntab".into(), 0x4300_0000),
                    ("b1".into(), b1.to_bits() as u64),
                    ("omb1".into(), omb1.to_bits() as u64),
                    ("b2".into(), b2.to_bits() as u64),
                    ("omb2".into(), omb2.to_bits() as u64),
                    ("neg_lr".into(), neg_lr.to_bits() as u64),
                    ("wd_decay".into(), wd_decay.to_bits() as u64),
                    ("has_wd".into(), u64::from(has_wd)),
                    ("bptab".into(), 0x4400_0000),
                    ("bbtab".into(), 0x4500_0000),
                    ("mp_scale".into(), mp_scale.to_bits() as u64),
                ]);
                run_grid(&prog, [blocks, 1, 1], 256, &args, &mut segs);

                // Bit-exact check on every tensor!
                for p in 0..lens.len() {
                    let got_th = from_f32_bytes(&segs[p * 3].bytes);
                    let got_mp = from_f32_bytes(&segs[p * 3 + 2].bytes);
                    for i in 0..lens[p] as usize {
                        let th = thetas_in[p][i];
                        let mi = ms_in[p][i];
                        let g_raw = mps_in[p][i];
                        let g = if mp_scale == 1.0 { g_raw } else { g_raw * mp_scale };
                        let c = (mi * b1) + (g * omb1);
                        let u = if c > 0.0 { 1.0f32 } else if c < 0.0 { -1.0f32 } else { 0.0f32 };
                        let step = u * neg_lr;
                        let th_base = if has_wd { th * wd_decay } else { th };
                        let want_th = th_base + step;
                        let want_m = (mi * b2) + (g * omb2);
                        assert_eq!(got_th[i].to_bits(), want_th.to_bits(), "{fm:?}/{tail:?} wd={has_wd} p={p} i={i} theta");
                        match fm {
                            FirstMoment::F32 => {
                                let got_m = from_f32_bytes(&segs[p * 3 + 1].bytes);
                                assert_eq!(got_m[i].to_bits(), want_m.to_bits(), "p={p} i={i} m f32");
                            }
                            FirstMoment::Bf16 => {
                                let got_m = from_bf16_u16(&segs[p * 3 + 1].bytes);
                                assert_eq!(got_m[i], bf16::from_f32(want_m).to_bits(), "p={p} i={i} m bf16");
                            }
                        }
                        let want_mp = if tail == MpTail::Zero { 0.0f32 } else { g_raw };
                        assert_eq!(got_mp[i].to_bits(), want_mp.to_bits(), "p={p} i={i} mp");
                    }
                }
            }
        }
    }
}

#[test]
fn muon_batch_bf16_pack_poly_update_match_host_bit_for_bit() {
    // Test tall (6x4, tr=1) and wide (4x6, tr=0), k=2 matrices, nesterov=true!
    for (r, c, tr, nest) in [(4usize, 6usize, 0u32, 0u32), (6usize, 4usize, 1u32, 1u32)] {
        let k = 2usize;
        let n = r * c;
        let rp = r.min(c);
        let r2 = rp * rp;
        let mu = 0.95f32;
        let eps = 1e-7f32;
        let nsa = 3.4445f32;
        let nsb = -4.7750f32;
        let nsc = 2.0315f32;
        let decay = 0.99f32;
        let step = 0.02f32;

        let ms: Vec<Vec<f32>> = (0..k).map(|m| (0..n).map(|i| ((m * 31 + i) as f32 * 0.19).sin()).collect()).collect();
        let gs: Vec<Vec<f32>> = (0..k).map(|m| (0..n).map(|i| ((m * 17 + i) as f32 * 0.27).cos()).collect()).collect();
        let ps: Vec<Vec<f32>> = (0..k).map(|m| (0..n).map(|i| ((m * 13 + i) as f32 * 0.11).sin() * 2.0).collect()).collect();
        let norms: Vec<f32> = (0..k).map(|m| 1.5 + m as f32 * 2.25).collect();

        let a_bf16: Vec<f32> = (0..k * r2).map(|i| bf16::from_f32((i as f32 * 0.31).sin()).to_f32()).collect();
        let aa_bf16: Vec<f32> = (0..k * r2).map(|i| bf16::from_f32((i as f32 * 0.43).cos()).to_f32()).collect();

        let u64_bytes = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let m_addrs = [0x1000_0000u64, 0x1010_0000u64];
        let g_addrs = [0x2000_0000u64, 0x2010_0000u64];
        let p_addrs = [0x3000_0000u64, 0x3010_0000u64];

        let mut segs = vec![
            Segment { base: m_addrs[0], bytes: to_f32_bytes(&ms[0]) },   // 0
            Segment { base: m_addrs[1], bytes: to_f32_bytes(&ms[1]) },   // 1
            Segment { base: g_addrs[0], bytes: to_f32_bytes(&gs[0]) },   // 2
            Segment { base: g_addrs[1], bytes: to_f32_bytes(&gs[1]) },   // 3
            Segment { base: p_addrs[0], bytes: to_f32_bytes(&ps[0]) },   // 4
            Segment { base: p_addrs[1], bytes: to_f32_bytes(&ps[1]) },   // 5
            Segment { base: 0x4000_0000, bytes: u64_bytes(&m_addrs) },   // 6: mtab
            Segment { base: 0x4100_0000, bytes: u64_bytes(&g_addrs) },   // 7: gtab
            Segment { base: 0x4200_0000, bytes: u64_bytes(&p_addrs) },   // 8: ptab
            Segment { base: 0x4300_0000, bytes: to_f32_bytes(&norms) },  // 9: norms
            Segment { base: 0x4400_0000, bytes: vec![0u8; k * n * 2] },  // 10: ybase bf16
            Segment { base: 0x4500_0000, bytes: to_bf16_bytes(&a_bf16) },  // 11: abase bf16
            Segment { base: 0x4600_0000, bytes: to_bf16_bytes(&aa_bf16) }, // 12: aabase bf16
        ];

        // 1. Pack BF16
        let pack_prog = interp::parse(ptx_str(&ptx_bf16(MuonBatchBf16Op::Pack)));
        let pack_args = HashMap::from([
            ("mtab".into(), 0x4000_0000),
            ("gtab".into(), 0x4100_0000),
            ("mu".into(), mu.to_bits() as u64),
            ("nest".into(), nest as u64),
            ("norms".into(), 0x4300_0000),
            ("ybase".into(), 0x4400_0000),
            ("r".into(), r as u64),
            ("c".into(), c as u64),
            ("tr".into(), tr as u64),
            ("eps".into(), eps.to_bits() as u64),
        ]);
        run_grid(&pack_prog, [(n as u32).div_ceil(MUON_BATCH_BLOCK), k as u32, 1], MUON_BATCH_BLOCK, &pack_args, &mut segs);

        let got_y = from_bf16_u16(&segs[10].bytes);
        let mut want_y = vec![0u16; k * n];
        for mat in 0..k {
            let inv = 1.0f32 / (norms[mat].sqrt() + eps);
            for i in 0..n {
                let u = if nest != 0 { gs[mat][i] + ms[mat][i] * mu } else { ms[mat][i] };
                let y = u * inv;
                let d = if tr != 0 { (i % c) * r + (i / c) } else { i };
                want_y[mat * n + d] = bf16::from_f32(y).to_bits();
            }
        }
        assert_eq!(got_y, want_y, "muon_batch_pack_bf16 r={r} c={c} tr={tr} nest={nest}");

        // 2. Poly BF16
        let poly_prog = interp::parse(ptx_str(&ptx_bf16(MuonBatchBf16Op::Poly)));
        let poly_args = HashMap::from([
            ("abase".into(), 0x4500_0000),
            ("aabase".into(), 0x4600_0000),
            ("nsa".into(), nsa.to_bits() as u64),
            ("nsb".into(), nsb.to_bits() as u64),
            ("nsc".into(), nsc.to_bits() as u64),
            ("rdim".into(), rp as u64),
            ("r2".into(), r2 as u64),
        ]);
        run_grid(&poly_prog, [(r2 as u32).div_ceil(MUON_BATCH_BLOCK), k as u32, 1], MUON_BATCH_BLOCK, &poly_args, &mut segs);
        let got_a = from_bf16_u16(&segs[11].bytes);
        for mat in 0..k {
            for i in 0..r2 {
                let idx = mat * r2 + i;
                let mut v = a_bf16[idx] * nsb + aa_bf16[idx] * nsc;
                if i / rp == i % rp {
                    v += nsa;
                }
                assert_eq!(got_a[idx], bf16::from_f32(v).to_bits(), "poly_bf16 mat={mat} i={i}");
            }
        }

        // 3. Update BF16 (reading back packed ybase)
        let upd_prog = interp::parse(ptx_str(&ptx_bf16(MuonBatchBf16Op::Update)));
        let upd_args = HashMap::from([
            ("ptab".into(), 0x4200_0000),
            ("ybase".into(), 0x4400_0000),
            ("r".into(), r as u64),
            ("c".into(), c as u64),
            ("tr".into(), tr as u64),
            ("decay".into(), decay.to_bits() as u64),
            ("step".into(), step.to_bits() as u64),
        ]);
        run_grid(&upd_prog, [(n as u32).div_ceil(MUON_BATCH_BLOCK), k as u32, 1], MUON_BATCH_BLOCK, &upd_args, &mut segs);
        for mat in 0..k {
            let got_p = from_f32_bytes(&segs[4 + mat].bytes);
            for i in 0..n {
                let s = if tr != 0 { (i % c) * r + (i / c) } else { i };
                let o = bf16::from_bits(want_y[mat * n + s]).to_f32();
                let want_p = ps[mat][i] * decay - step * o;
                assert_eq!(got_p[i].to_bits(), want_p.to_bits(), "update_bf16 mat={mat} i={i}");
            }
        }
    }
}

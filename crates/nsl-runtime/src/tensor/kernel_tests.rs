//! LayerNorm, RMSNorm and embedding lookup against the loops written out one
//! element at a time.

use super::*;
use crate::cpu::create_tensor_with_shape_rs_dtype;

/// Two NaNs that can be told apart, in f32 as in f64.
const P: f64 = f64::from_bits(0x7ff8_2000_0000_0000);
const N: f64 = f64::from_bits(0xfff8_4000_0000_0000);

/// A new f32 (dtype 1) or f64 tensor holding `x`.
fn tensor(shape: &[i64], dtype: u16, x: &[f64]) -> i64 {
    let p = create_tensor_with_shape_rs_dtype(shape, dtype);
    let t = NslTensor::from_ptr_ref(p);
    assert_eq!(t.len as usize, x.len());
    for (i, &v) in x.iter().enumerate() {
        t.write_scalar_from_f64(i, v);
    }
    p
}

/// The bits of every element, widened.
fn bits(p: i64) -> Vec<u64> {
    let t = NslTensor::from_ptr_ref(p);
    (0..t.len as usize).map(|i| t.read_scalar_as_f64(i).to_bits()).collect()
}

/// Values of very different sizes, so that another order of additions gives
/// other bits, with infinities and both zeros among them.
fn uneven(len: usize, seed: usize) -> Vec<f64> {
    (0..len)
        .map(|i| match (i * 31 + seed) % 211 {
            3 => f64::INFINITY,
            5 => -0.0,
            _ => f64::from(((i + seed) as f32).sin() * 10f32.powi(((i + seed) % 13) as i32 - 6)),
        })
        .collect()
}

/// `layernorm` (with `rms` false) or `rmsnorm` of `rows` rows, one element at a
/// time, for rows without a NaN.
fn normed_one_at_a_time(x: &[f64], w: &[f64], b: &[f64], n: usize, eps: f64, dtype: u16, rms: bool) -> Vec<u64> {
    let narrow = |v: f64| if dtype == 1 { f64::from(v as f32) } else { v };
    let mut out = Vec::new();
    for row in x.chunks(n) {
        let (mean, spread) = if rms {
            (0.0, row.iter().fold(0.0, |s, &v| s + v * v))
        } else {
            let mean = row.iter().fold(0.0, |s, &v| s + v) / n as f64;
            (mean, row.iter().fold(0.0, |s, &v| s + (v - mean) * (v - mean)))
        };
        let deviation = (spread / n as f64 + eps).sqrt();
        for (j, &v) in row.iter().enumerate() {
            let value = if rms { (v / deviation).times(w[j]) } else { (v - mean).times(1.0 / deviation).times(w[j]).plus(b[j]) };
            out.push(narrow(value).to_bits());
        }
    }
    out
}

#[test]
fn the_norms_have_the_bits_of_the_plain_loop() {
    let mut seed = 0;
    for rows in [1, 3, 4, 5, 8, 9, 13, 21] {
        for n in [1, 7, 8, 9, 33, 100] {
            seed += 1;
            let narrow = |v: Vec<f64>| v.into_iter().map(|v| f64::from(v as f32)).collect::<Vec<_>>();
            let x = narrow(uneven(rows * n, seed));
            let w = narrow(uneven(n, seed + 1));
            let b = narrow(uneven(n, seed + 2));
            for dtype in [0, 1] {
                let shape = [rows as i64, n as i64];
                let (xt, wt, bt) = (tensor(&shape, dtype, &x), tensor(&[n as i64], dtype, &w), tensor(&[n as i64], dtype, &b));
                let got = nsl_tensor_layernorm(xt, wt, bt, 1e-5);
                assert!(bits(got) == normed_one_at_a_time(&x, &w, &b, n, 1e-5, dtype, false), "layernorm [{rows}, {n}] dtype {dtype}");
                nsl_tensor_free(got);
                let got = nsl_tensor_rmsnorm(xt, wt, 1e-5);
                assert!(bits(got) == normed_one_at_a_time(&x, &w, &b, n, 1e-5, dtype, true), "rmsnorm [{rows}, {n}] dtype {dtype}");
                for t in [got, xt, wt, bt] {
                    nsl_tensor_free(t);
                }
            }
        }
    }
}

/// Every row of `rows` rows of 5 is all ones but for NaNs `a` and `b`.
/// Returns, per row, the NaN that an element of the output shows which was a
/// one.
fn shown(rows: usize, dtype: u16, a: (usize, f64), b: (usize, f64), rms: bool) -> Vec<u64> {
    let mut row = [1.0; 5];
    (row[a.0], row[b.0]) = (a.1, b.1);
    let x: Vec<f64> = (0..rows).flat_map(|_| row).collect();
    let xt = tensor(&[rows as i64, 5], dtype, &x);
    let (wt, bt) = (tensor(&[5], dtype, &[1.0; 5]), tensor(&[5], dtype, &[0.0; 5]));
    let out = if rms { nsl_tensor_rmsnorm(xt, wt, 1e-5) } else { nsl_tensor_layernorm(xt, wt, bt, 1e-5) };
    let one = (0..5).find(|&j| j != a.0 && j != b.0).unwrap();
    let got = bits(out).chunks(5).map(|row| row[one]).collect();
    for t in [out, xt, wt, bt] {
        nsl_tensor_free(t);
    }
    got
}

/// Which of two NaNs of a row the output shows depends on the row's place
/// among groups of four (LayerNorm) or on the element's (RMSNorm), and not on
/// the threads. The expected values are what the kernels gave when they summed
/// one group of four rows, or one row, at a time.
#[test]
fn a_norm_shows_the_nan_its_place_gives() {
    let (p, n) = (P.to_bits(), N.to_bits());
    // 10 rows: two groups of four and two left over.
    for dtype in [0, 1] {
        // f32 rows of a group show the last NaN, f64 rows the first, unless
        // the last element of an odd row is one.
        let in_group = if dtype == 1 { n } else { p };
        let mut want = vec![in_group; 8];
        want.extend([p, p]);
        assert_eq!(shown(10, dtype, (1, P), (3, N), false), want, "layernorm, dtype {dtype}");
        let mut want = vec![n; 8];
        want.extend([p, p]);
        assert_eq!(shown(10, dtype, (1, P), (4, N), false), want, "layernorm, last element, dtype {dtype}");
        // RMSNorm: in a whole group of four elements the last three take over.
        assert_eq!(shown(10, dtype, (0, P), (1, N), true), vec![n; 10], "rmsnorm, dtype {dtype}");
        assert_eq!(shown(10, dtype, (0, P), (4, N), true), vec![p; 10], "rmsnorm, left over, dtype {dtype}");
    }
}

/// A thread's share of the rows may start anywhere and gives the bits of the
/// whole, NaNs included.
#[test]
fn a_share_of_the_rows_has_the_bits_of_the_whole() {
    let (rows, n) = (27, 13);
    let mut x: Vec<f32> = uneven(rows * n, 3).into_iter().map(|v| v as f32).collect();
    for row in 0..rows {
        if row % 2 == 0 {
            x[row * n + 2] = P as f32;
            x[row * n + 7] = N as f32;
        }
    }
    let w: Vec<f32> = uneven(n, 4).into_iter().map(|v| v as f32).collect();
    let run = |shares: &[std::ops::Range<usize>]| {
        let (mut ln, mut rn) = (vec![0.0_f32; x.len()], vec![0.0_f32; x.len()]);
        let mut stats = (vec![0.0_f64; rows], vec![0.0_f64; rows], vec![0.0_f64; rows]);
        for share in shares {
            // SAFETY: every buffer has the size the kernel names.
            elementwise::widest(LayerNormRows {
                x: x.as_ptr(),
                w: w.as_ptr(),
                b: w.as_ptr(),
                out: ln.as_mut_ptr(),
                rows: share.clone(),
                n,
                eps: 1e-5,
                stats: Some((stats.0.as_mut_ptr(), stats.1.as_mut_ptr())),
                grouped: rows - rows % 4,
            });
            elementwise::widest(RmsNormRows {
                x: x.as_ptr(),
                w: w.as_ptr(),
                out: rn.as_mut_ptr(),
                rows: share.clone(),
                n,
                eps: 1e-5,
                rms: stats.2.as_mut_ptr(),
            });
        }
        let narrow = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let wide = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        (narrow(&ln), narrow(&rn), wide(&stats.0), wide(&stats.1), wide(&stats.2))
    };
    let whole = run(std::slice::from_ref(&(0..rows)));
    assert!(whole == run(&[0..1, 1..3, 3..14, 14..26, 26..27]));
    assert!(whole == run(&[0..9, 9..18, 18..27]));
}

#[test]
fn embedding_lookup_copies_the_row_of_every_id() {
    let rows = 37;
    // Widths of the fixed-size copies and others, and enough ids for several
    // threads.
    for (width, count) in [(1, 60), (2, 60), (3, 60), (4, 100_000), (8, 60), (16, 60), (32, 60), (33, 9000)] {
        // -0.5 and NaN read as row 0, as `as i64` makes them.
        let ids: Vec<f64> = (0..count)
            .map(|i| match i % 50 {
                7 => -0.5,
                8 => f64::NAN,
                9 => 4.75,
                _ => ((i * 17 + 3) % rows) as f64,
            })
            .collect();
        for dtype in [0, 1] {
            let table: Vec<f64> = (0..rows * width).map(|i| (i as f64) * 0.5 - 7.0).collect();
            let w = tensor(&[rows as i64, width as i64], dtype, &table);
            let i = tensor(&[count as i64], 1, &ids);
            let out = nsl_tensor_embedding_lookup(w, i);
            let want: Vec<u64> = ids
                .iter()
                .flat_map(|&id| {
                    let row = id as usize;
                    table[row * width..(row + 1) * width].iter().map(|v| v.to_bits())
                })
                .collect();
            assert!(bits(out) == want, "{count} rows of width {width}, dtype {dtype}");
            for t in [out, i, w] {
                nsl_tensor_free(t);
            }
        }
    }
}

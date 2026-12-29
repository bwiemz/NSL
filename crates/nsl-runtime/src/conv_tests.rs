use super::*;

/// Fixed pseudo-random whole numbers in [-3, 3]: every product and sum of the
/// kernels is exact in f32, so a result can be compared bit for bit.
fn whole(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 7) as f64 - 3.0
        })
        .collect()
}

/// Fixed pseudo-random values in [-1, 1).
fn fractions(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

fn narrow<T: Real>(v: &[f64]) -> Vec<T> {
    v.iter().map(|&v| T::narrow(v)).collect()
}

#[allow(clippy::too_many_arguments)]
fn conv(n: usize, ci: usize, hw: [usize; 2], co: usize, k: [usize; 2], s: [usize; 2], p: [usize; 2]) -> Option<Conv> {
    let [h, w] = hw;
    let ho = output_size(h, k[0], s[0], p[0])?;
    let wo = output_size(w, k[1], s[1], p[1])?;
    Some(Conv { n, ci, h, w, co, kh: k[0], kw: k[1], sh: s[0], sw: s[1], ph: p[0], pw: p[1], ho, wo })
}

/// Batches, channel counts, square and oblong inputs and kernels, strides and
/// paddings (also wider than the kernel), 1x1 and whole-input kernels.
fn shapes() -> Vec<Conv> {
    let mut out = Vec::new();
    for (n, ci, co) in [(1, 1, 1), (2, 3, 5), (5, 2, 1), (1, 4, 17), (19, 1, 2)] {
        for hw in [[1, 1], [5, 7], [8, 3]] {
            for k in [[1, 1], [3, 3], [1, 3], [3, 2], [5, 1]] {
                for s in [[1, 1], [2, 1], [1, 3], [2, 2]] {
                    for p in [[0, 0], [1, 2], [2, 0], [4, 4]] {
                        out.extend(conv(n, ci, hw, co, k, s, p));
                    }
                }
            }
        }
    }
    out
}

/// The sum of every `(input, weight, output)` index triple of `g`.
fn triples(g: &Conv, mut f: impl FnMut(usize, usize, usize)) {
    for s in 0..g.n {
        for co in 0..g.co {
            for oh in 0..g.ho {
                for ow in 0..g.wo {
                    for ci in 0..g.ci {
                        for ky in 0..g.kh {
                            for kx in 0..g.kw {
                                let (ih, iw) = (oh * g.sh + ky, ow * g.sw + kx);
                                if ih < g.ph || iw < g.pw || ih - g.ph >= g.h || iw - g.pw >= g.w {
                                    continue;
                                }
                                let x = ((s * g.ci + ci) * g.h + ih - g.ph) * g.w + iw - g.pw;
                                let w = ((co * g.ci + ci) * g.kh + ky) * g.kw + kx;
                                let y = ((s * g.co + co) * g.ho + oh) * g.wo + ow;
                                f(x, w, y);
                            }
                        }
                    }
                }
            }
        }
    }
}

struct Values {
    out: Vec<f64>,
    dx: Vec<f64>,
    dw: Vec<f64>,
    db: Vec<f64>,
}

/// The definition of the convolution and its gradients, in f64.
fn reference(g: &Conv, x: &[f64], w: &[f64], bias: &[f64], dy: &[f64]) -> Values {
    let l = g.ho * g.wo;
    let mut out: Vec<f64> = (0..g.n * g.co * l).map(|y| bias[y / l % g.co]).collect();
    let (mut dx, mut dw, mut db) = (vec![0.0; x.len()], vec![0.0; w.len()], vec![0.0; g.co]);
    triples(g, |xi, wi, y| {
        out[y] += x[xi] * w[wi];
        dx[xi] += dy[y] * w[wi];
        dw[wi] += dy[y] * x[xi];
    });
    for (y, &d) in dy.iter().enumerate() {
        db[y / l % g.co] += d;
    }
    Values { out, dx, dw, db }
}

fn run<T: Real>(g: &Conv, threads: Option<usize>, x: &[f64], w: &[f64], bias: &[f64], dy: &[f64]) -> Values {
    run_tiled::<T>(g, threads, g.tile(), x, w, bias, dy)
}

fn run_tiled<T: Real>(
    g: &Conv,
    threads: Option<usize>,
    tile: usize,
    x: &[f64],
    w: &[f64],
    bias: &[f64],
    dy: &[f64],
) -> Values {
    let (x, w, bias, dy) = (narrow::<T>(x), narrow::<T>(w), narrow::<T>(bias), narrow::<T>(dy));
    let mut out = vec![T::ZERO; g.n * g.co * g.ho * g.wo];
    let (mut dx, mut dw, mut db) = (vec![T::ZERO; x.len()], vec![T::ZERO; w.len()], vec![T::ZERO; g.co]);
    // SAFETY: every buffer has the geometry's size.
    unsafe {
        conv2d_on(threads, tile, g, x.as_ptr(), w.as_ptr(), bias.as_ptr(), out.as_mut_ptr());
        conv2d_backward_on(
            threads,
            tile,
            g,
            dy.as_ptr(),
            x.as_ptr(),
            w.as_ptr(),
            dx.as_mut_ptr(),
            dw.as_mut_ptr(),
            db.as_mut_ptr(),
        );
    }
    let wide = |v: Vec<T>| v.into_iter().map(Real::wide).collect();
    Values { out: wide(out), dx: wide(dx), dw: wide(dw), db: wide(db) }
}

fn inputs(g: &Conv, of: fn(usize, u64) -> Vec<f64>) -> [Vec<f64>; 4] {
    [
        of(g.n * g.ci * g.h * g.w, 1),
        of(g.co * g.ci * g.kh * g.kw, 2),
        of(g.co, 3),
        of(g.n * g.co * g.ho * g.wo, 4),
    ]
}

fn check_exact<T: Real>() {
    for g in shapes() {
        let [x, w, bias, dy] = inputs(&g, whole);
        let want = reference(&g, &x, &w, &bias, &dy);
        let got = run::<T>(&g, None, &x, &w, &bias, &dy);
        assert_eq!(got.out, want.out, "out of {g:?}");
        assert_eq!(got.dx, want.dx, "dx of {g:?}");
        assert_eq!(got.dw, want.dw, "dw of {g:?}");
        assert_eq!(got.db, want.db, "db of {g:?}");
    }
}

#[test]
fn f32_convolutions_match_the_definition_exactly_on_whole_numbers() {
    check_exact::<f32>();
}

#[test]
fn f64_convolutions_match_the_definition_exactly_on_whole_numbers() {
    check_exact::<f64>();
}

/// Sizes past one block of `k` in the matmul (256), past the sample blocks of
/// the weight gradient (16), and large enough to be split across threads.
#[test]
fn large_convolutions_are_close_to_the_definition_and_the_same_for_any_thread_count() {
    let cases = [
        conv(37, 3, [13, 11], 8, [3, 3], [1, 1], [1, 1]),
        conv(2, 40, [12, 12], 24, [3, 3], [2, 1], [1, 0]),
        conv(1, 6, [40, 33], 9, [7, 7], [1, 2], [3, 3]),
        conv(21, 30, [6, 6], 20, [1, 1], [1, 1], [0, 0]),
    ];
    for g in cases.into_iter().map(Option::unwrap) {
        let [x, w, bias, dy] = inputs(&g, fractions);
        let want = reference(&g, &x, &w, &bias, &dy);
        let close = |got: &[f64], want: &[f64], what: &str| {
            for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
                assert!((got - want).abs() <= 2e-6 * (50.0 + want.abs()), "{what}[{i}] of {g:?}: {got} != {want}");
            }
        };
        let one = run::<f32>(&g, Some(1), &x, &w, &bias, &dy);
        close(&one.out, &want.out, "out");
        close(&one.dx, &want.dx, "dx");
        close(&one.dw, &want.dw, "dw");
        close(&one.db, &want.db, "db");
        for threads in [None, Some(2), Some(3), Some(8)] {
            let many = run::<f32>(&g, threads, &x, &w, &bias, &dy);
            let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&many.out), bits(&one.out), "out of {g:?} on {threads:?} threads");
            assert_eq!(bits(&many.dx), bits(&one.dx), "dx of {g:?} on {threads:?} threads");
            assert_eq!(bits(&many.dw), bits(&one.dw), "dw of {g:?} on {threads:?} threads");
            assert_eq!(bits(&many.db), bits(&one.db), "db of {g:?} on {threads:?} threads");
        }
    }
}

/// A tile ends inside an output row, on its end or past it.
#[test]
fn convolutions_in_tiles_match_the_definition_exactly_on_whole_numbers() {
    for g in shapes() {
        let [x, w, bias, dy] = inputs(&g, whole);
        let want = reference(&g, &x, &w, &bias, &dy);
        for tile in [1, 2, g.wo, g.wo + 1, 2 * g.wo + 3] {
            let got = run_tiled::<f32>(&g, None, tile, &x, &w, &bias, &dy);
            assert_eq!(got.out, want.out, "out of {g:?} in tiles of {tile}");
            assert_eq!(got.dx, want.dx, "dx of {g:?} in tiles of {tile}");
            assert_eq!(got.dw, want.dw, "dw of {g:?} in tiles of {tile}");
        }
    }
}

/// The buffer a large image is convolved through stays small, and in tiles the
/// output has the same bits and no number of threads changes a gradient's.
#[test]
fn a_large_image_is_convolved_in_tiles() {
    let g = conv(2, 8, [60, 211], 6, [5, 5], [1, 1], [2, 2]).unwrap();
    assert!(g.tile() < g.ho * g.wo && g.k() * g.tile() <= COLUMN_ELEMENTS, "tile {}", g.tile());
    // Tiles are whole output rows. A kernel too large for the budget still
    // gets the fewest pixels, and part of a row if the row is wider.
    assert_eq!(g.tile() % g.wo, 0, "tile {}", g.tile());
    let deep = conv(1, 2048, [3, 202], 1, [3, 3], [1, 1], [0, 0]).unwrap();
    assert_eq!(deep.tile(), MIN_TILE);

    let [x, w, bias, dy] = inputs(&g, fractions);
    let one = run::<f32>(&g, Some(1), &x, &w, &bias, &dy);
    let whole_image = run_tiled::<f32>(&g, Some(1), g.ho * g.wo, &x, &w, &bias, &dy);
    let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&one.out), bits(&whole_image.out), "out of {g:?}");
    for threads in [None, Some(3)] {
        let many = run::<f32>(&g, threads, &x, &w, &bias, &dy);
        assert_eq!(bits(&many.out), bits(&one.out), "out on {threads:?} threads");
        assert_eq!(bits(&many.dx), bits(&one.dx), "dx on {threads:?} threads");
        assert_eq!(bits(&many.dw), bits(&one.dw), "dw on {threads:?} threads");
    }
    let want = reference(&g, &x, &w, &bias, &dy);
    let close = |got: &[f64], want: &[f64], what: &str| {
        // The weight gradient sums 25 000 products an element.
        for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
            assert!((got - want).abs() <= 2e-5 * (50.0 + want.abs()), "{what}[{i}]: {got} != {want}");
        }
    };
    close(&one.out, &want.out, "out");
    close(&one.dx, &want.dx, "dx");
    close(&one.dw, &want.dw, "dw");
}

/// A gradient not asked for is not written, and the others do not change.
#[test]
fn each_gradient_alone_is_the_same_as_with_the_others() {
    let g = conv(3, 2, [6, 5], 4, [3, 3], [2, 1], [1, 1]).unwrap();
    let [x, w, bias, dy] = inputs(&g, whole);
    let all = run::<f64>(&g, None, &x, &w, &bias, &dy);
    let mut dx = vec![0.0; x.len()];
    let mut dw = vec![0.0; w.len()];
    let mut db = vec![0.0; g.co];
    let null = std::ptr::null_mut::<f64>();
    // SAFETY: every buffer has the geometry's size.
    unsafe {
        conv2d_backward(&g, dy.as_ptr(), x.as_ptr(), w.as_ptr(), dx.as_mut_ptr(), null, null);
        conv2d_backward(&g, dy.as_ptr(), x.as_ptr(), w.as_ptr(), null, dw.as_mut_ptr(), null);
        conv2d_backward(&g, dy.as_ptr(), x.as_ptr(), w.as_ptr(), null, null, db.as_mut_ptr());
    }
    assert_eq!((dx, dw, db), (all.dx, all.dw, all.db));
}

#[test]
fn a_batch_of_no_samples_has_zero_gradients() {
    let g = conv(0, 2, [4, 4], 3, [3, 3], [1, 1], [0, 0]).unwrap();
    let got = run::<f32>(&g, None, &[], &whole(g.co * 18, 2), &whole(3, 3), &[]);
    assert!(got.out.is_empty() && got.dx.is_empty());
    assert_eq!((got.dw, got.db), (vec![0.0; 54], vec![0.0; 3]));
}

// === Pooling ===

#[allow(clippy::too_many_arguments)]
fn window(planes: usize, hw: [usize; 2], k: [usize; 2], s: [usize; 2], p: [usize; 2]) -> Option<Window> {
    let [h, w] = hw;
    let ho = output_size(h, k[0], s[0], p[0])?;
    let wo = output_size(w, k[1], s[1], p[1])?;
    Some(Window { planes, h, w, kh: k[0], kw: k[1], sh: s[0], sw: s[1], ph: p[0], pw: p[1], ho, wo })
}

/// The maximum, its input offset and the mean of every window, one value at a
/// time. A NaN beats everything, the last one winning; else the first of the
/// greatest values.
fn pooled(g: &Window, x: &[f64]) -> (Vec<f64>, Vec<usize>, Vec<f64>) {
    let (mut max, mut argmax, mut mean) = (Vec::new(), Vec::new(), Vec::new());
    for p in 0..g.planes {
        for oh in 0..g.ho {
            for ow in 0..g.wo {
                let (mut best, mut at, mut sum) = (f64::NEG_INFINITY, usize::MAX, 0.0);
                for ky in 0..g.kh {
                    for kx in 0..g.kw {
                        let (ih, iw) = (oh * g.sh + ky, ow * g.sw + kx);
                        if ih < g.ph || iw < g.pw || ih - g.ph >= g.h || iw - g.pw >= g.w {
                            continue;
                        }
                        let i = (p * g.h + ih - g.ph) * g.w + iw - g.pw;
                        sum += x[i];
                        if at == usize::MAX || x[i] > best || x[i].is_nan() {
                            (best, at) = (x[i], i);
                        }
                    }
                }
                max.push(best);
                argmax.push(at);
                mean.push(sum / (g.kh * g.kw) as f64);
            }
        }
    }
    (max, argmax, mean)
}

fn check_pooling<T: Real + std::ops::Div<Output = T>>() {
    let mut cases = Vec::new();
    for planes in [1, 3] {
        // Windows inside the input's columns are pooled 8 side by side when a
        // row has that many.
        for hw in [[1, 1], [4, 4], [5, 7], [9, 20], [3, 33], [4, 40]] {
            for k in [[1, 1], [2, 2], [3, 3], [1, 3], [3, 2]] {
                for s in [[1, 1], [2, 2], [3, 1]] {
                    for p in [[0, 0], [1, 1], [2, 0], [3, 3]] {
                        cases.extend(window(planes, hw, k, s, p));
                    }
                }
            }
        }
    }
    // Large enough to be split across threads.
    cases.extend(window(64, [30, 30], [3, 3], [2, 2], [1, 1]));
    for (seed, g) in cases.iter().enumerate() {
        // Ties, and here and there a NaN or an infinity.
        let mut x = whole(g.planes * g.h * g.w, seed as u64);
        for (i, v) in x.iter_mut().enumerate() {
            match (i + seed) % 11 {
                0 => *v = f64::NEG_INFINITY,
                5 if seed % 2 == 0 => *v = f64::NAN,
                _ => {}
            }
        }
        if seed % 5 == 0 {
            x.fill(f64::NEG_INFINITY);
        }
        let (max, argmax, mean) = pooled(g, &x);
        let x = narrow::<T>(&x);
        let len = max.len();
        let (mut out, mut alone, mut avg) = (vec![T::ZERO; len], vec![T::ZERO; len], vec![T::ZERO; len]);
        let mut at = vec![0; len];
        // SAFETY: every buffer has the window's size.
        unsafe {
            maxpool2d(g, x.as_ptr(), out.as_mut_ptr(), at.as_mut_ptr());
            maxpool2d(g, x.as_ptr(), alone.as_mut_ptr(), std::ptr::null_mut());
            avgpool2d(g, x.as_ptr(), avg.as_mut_ptr());
        }
        // NaN equals NaN here.
        let same = |got: &[T], want: &[f64]| {
            got.iter().zip(want).all(|(g, &w)| g.wide() == T::narrow(w).wide() || (g.is_nan() && w.is_nan()))
        };
        assert!(same(&out, &max), "max of {g:?}");
        assert!(same(&alone, &max), "max without argmax of {g:?}");
        assert_eq!(at, argmax, "argmax of {g:?}");
        assert!(same(&avg, &mean), "mean of {g:?}");
    }
}

#[test]
fn f32_pooling_matches_the_definition() {
    check_pooling::<f32>();
}

#[test]
fn f64_pooling_matches_the_definition() {
    check_pooling::<f64>();
}

/// The bytes of a slice of plain floats.
fn bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: f32 and f64 have no padding.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// The 2 by 2 windows two apart have their own loop: its maxima, to the bit,
/// and offsets are those of one window at a time.
fn check_pairs<T: Real>() {
    // Both zeros, both infinities and NaNs that can be told apart.
    let specials = [0x0000_0000_u32, 0x8000_0000, 0x3f80_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0001, 0xffc0_0002];
    for (planes, h, w) in [(1, 2, 2), (3, 3, 3), (2, 4, 17), (3, 7, 33), (2, 9, 64), (300, 20, 21)] {
        let g = window(planes, [h, w], [2, 2], [2, 2], [0, 0]).unwrap();
        let x: Vec<f64> = fractions(planes * h * w, (planes * w) as u64)
            .iter()
            .enumerate()
            .map(|(i, &v)| match (i * 7 + i / 11) % 13 {
                // Every special value, the NaNs more often.
                k @ 0..7 => f64::from(f32::from_bits(specials[k])),
                k @ 7..9 => f64::from(f32::from_bits(specials[k - 2])),
                _ => v,
            })
            .collect();
        let x = narrow::<T>(&x);
        let len = g.planes * g.ho * g.wo;
        let (mut out, mut alone, mut at) = (vec![T::ZERO; len], vec![T::ZERO; len], vec![0; len]);
        // SAFETY: every buffer has the window's size.
        unsafe {
            maxpool2d(&g, x.as_ptr(), out.as_mut_ptr(), at.as_mut_ptr());
            maxpool2d(&g, x.as_ptr(), alone.as_mut_ptr(), std::ptr::null_mut());
        }
        let (mut want, mut offsets) = (Vec::new(), Vec::new());
        for p in 0..planes {
            for oh in 0..g.ho {
                for ow in 0..g.wo {
                    let plane = &x[p * h * w..][..h * w];
                    let (max, at) = max_one(&g, plane, g.rows(oh), g.cols(ow));
                    want.push(max);
                    offsets.push(p * h * w + at);
                }
            }
        }
        assert!(bytes(&out) == bytes(&want), "maxima of {g:?}");
        assert!(bytes(&alone) == bytes(&want), "maxima without offsets of {g:?}");
        assert_eq!(at, offsets, "offsets of {g:?}");
    }
}

#[test]
fn f32_pooling_of_pairs_has_the_bits_of_one_window_at_a_time() {
    check_pairs::<f32>();
}

#[test]
fn f64_pooling_of_pairs_has_the_bits_of_one_window_at_a_time() {
    check_pairs::<f64>();
}

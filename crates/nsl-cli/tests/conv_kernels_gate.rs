//! `conv2d`, its three gradients, `maxpool2d` and the slice backward on the CPU,
//! in compiled programs, against plain loops written here. The values are whole
//! numbers small enough for f32 to hold every one exactly, and no two inputs of
//! a test are equal, so a wrong index or a lost term changes the answer.

use std::process::Command;

fn repo_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn output(tag: &str, flags: &[&str], src: &str) -> std::process::Output {
    let dir = std::env::temp_dir().join(format!("nsl_convgate_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let prog = dir.join("p.nsl");
    std::fs::write(&prog, src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["run", "--target", "cpu"])
        .args(flags)
        .arg(&prog)
        .current_dir(&dir)
        .env("NSL_STDLIB_PATH", repo_root().join("stdlib"))
        .output()
        .expect("spawn nsl run");
    let _ = std::fs::remove_dir_all(&dir);
    out
}

/// The values of every tensor the program prints, one list a tensor.
fn run(tag: &str, flags: &[&str], src: &str) -> Vec<Vec<f64>> {
    let out = output(tag, flags, src);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "[{tag}] failed:\n{stdout}\n{stderr}");
    assert!(!stderr.contains("falling back"), "[{tag}] source AD was not used:\n{stderr}");
    stdout
        .lines()
        .filter_map(|line| line.strip_prefix("tensor("))
        .map(|body| {
            body.split(['[', ']', ',', ' ', ')'])
                .filter(|t| !t.is_empty())
                .map(|t| t.parse().unwrap_or_else(|_| panic!("[{tag}] not a number: {t}")))
                .collect()
        })
        .collect()
}

/// `arange(from, from + len)`.
fn arange(from: i64, len: usize) -> Vec<f64> {
    (0..len).map(|i| (from + i as i64) as f64).collect()
}

#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    ci: usize,
    h: usize,
    w: usize,
    co: usize,
    kh: usize,
    kw: usize,
    stride: [usize; 2],
    pad: [usize; 2],
}

impl Shape {
    fn ho(&self) -> usize {
        (self.h + 2 * self.pad[0] - self.kh) / self.stride[0] + 1
    }

    fn wo(&self) -> usize {
        (self.w + 2 * self.pad[1] - self.kw) / self.stride[1] + 1
    }

    /// Calls `term(output, input, weight, channel)` for every product in the
    /// convolution that does not fall in the padding.
    fn terms(&self, mut term: impl FnMut(usize, usize, usize, usize)) {
        let (ho, wo) = (self.ho(), self.wo());
        for s in 0..self.n {
            for co in 0..self.co {
                for oh in 0..ho {
                    for ow in 0..wo {
                        let out = ((s * self.co + co) * ho + oh) * wo + ow;
                        for ci in 0..self.ci {
                            for ky in 0..self.kh {
                                for kx in 0..self.kw {
                                    let y = (oh * self.stride[0] + ky).wrapping_sub(self.pad[0]);
                                    let x = (ow * self.stride[1] + kx).wrapping_sub(self.pad[1]);
                                    if y < self.h && x < self.w {
                                        term(
                                            out,
                                            ((s * self.ci + ci) * self.h + y) * self.w + x,
                                            ((co * self.ci + ci) * self.kh + ky) * self.kw + kx,
                                            co,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn forward(&self, x: &[f64], w: &[f64], b: &[f64]) -> Vec<f64> {
        let per_channel = self.ho() * self.wo();
        let mut y: Vec<f64> =
            (0..self.n * self.co * per_channel).map(|o| b[o / per_channel % self.co]).collect();
        self.terms(|o, i, k, _| y[o] += x[i] * w[k]);
        y
    }

    /// The gradients of the input, the weight and the bias for the output
    /// gradient `dy`.
    fn backward(&self, x: &[f64], w: &[f64], dy: &[f64]) -> [Vec<f64>; 3] {
        let mut dx = vec![0.0; self.n * self.ci * self.h * self.w];
        let mut dw = vec![0.0; self.co * self.ci * self.kh * self.kw];
        let mut db = vec![0.0; self.co];
        self.terms(|o, i, k, _| {
            dx[i] += dy[o] * w[k];
            dw[k] += dy[o] * x[i];
        });
        let per_channel = self.ho() * self.wo();
        for (o, &d) in dy.iter().enumerate() {
            db[o / per_channel % self.co] += d;
        }
        [dx, dw, db]
    }
}

const PLAIN: Shape =
    Shape { n: 2, ci: 3, h: 5, w: 6, co: 4, kh: 3, kw: 2, stride: [2, 1], pad: [1, 0] };

/// The forward and all three gradients of `g`, from `x` and `w` as `x_src` and
/// `w_src` build them.
fn check(
    tag: &str,
    flags: &[&str],
    g: Shape,
    dtype: &str,
    (x_src, x): (&str, &[f64]),
    (w_src, w): (&str, &[f64]),
) {
    let ([sh, sw], [ph, pw]) = (g.stride, g.pad);
    let conv = format!("conv2d(x, w, b, {sh}, {sw}, {ph}, {pw})");
    let (n, co, ho, wo) = (g.n, g.co, g.ho(), g.wo());
    let len = n * co * ho * wo;
    let low = -(len as i64) / 2;
    let mut src = format!(
        "let x = {x_src}\nlet w = {w_src}\nlet b = arange(-2.0, 2.0){dtype}\n\
         let r = arange({low}.0, {}.0){dtype}.reshape([{n}, {co}, {ho}, {wo}])\nprint({conv})\n",
        low + len as i64
    );
    for leaf in ["x", "w", "b"] {
        src += &format!("let (l{leaf}, g{leaf}) = grad({leaf}):\n\x20   sum({conv} * r)\nprint(g{leaf})\n");
    }
    let got = run(tag, flags, &src);
    let b = arange(-2, g.co);
    let [dx, dw, db] = g.backward(x, w, &arange(low, len));
    assert_eq!(got.len(), 4, "[{tag}]");
    assert_eq!(got[0], g.forward(x, w, &b), "[{tag}] forward");
    assert_eq!(got[1], dx, "[{tag}] input gradient");
    assert_eq!(got[2], dw, "[{tag}] weight gradient");
    assert_eq!(got[3], db, "[{tag}] bias gradient");
}

fn plain_inputs(dtype: &str) -> [(String, Vec<f64>); 2] {
    [
        (format!("arange(-90.0, 90.0){dtype}.reshape([2, 3, 5, 6])"), arange(-90, 180)),
        (format!("arange(-36.0, 36.0){dtype}.reshape([4, 3, 3, 2])"), arange(-36, 72)),
    ]
}

#[test]
fn conv2d_and_its_gradients() {
    for (tag, dtype) in [("plain_f32", ""), ("plain_f64", ".to(f64)")] {
        let [(x_src, x), (w_src, w)] = plain_inputs(dtype);
        check(tag, &[], PLAIN, dtype, (&x_src, &x), (&w_src, &w));
    }
}

/// Source AD calls the three gradients one at a time. It takes an f32 `conv2d`
/// whose stride and padding are the same in both directions.
#[test]
fn conv2d_gradients_under_source_ad() {
    let g = Shape { stride: [2, 2], pad: [1, 1], ..PLAIN };
    let [(x_src, x), (w_src, w)] = plain_inputs("");
    check("source", &["--source-ad"], g, "", (&x_src, &x), (&w_src, &w));
}

#[test]
fn conv2d_reads_transposed_and_sliced_operands() {
    // x and w as transposes of tensors with their last two dimensions swapped.
    let swapped = |from: i64, [a, b, h, w]: [usize; 4]| -> Vec<f64> {
        let leaf = arange(from, a * b * h * w);
        (0..leaf.len())
            .map(|i| leaf[(i / (h * w)) * h * w + (i % w) * h + i / w % h])
            .collect()
    };
    check(
        "transposed",
        &[],
        PLAIN,
        "",
        ("arange(-90.0, 90.0).reshape([2, 3, 6, 5]).transpose(2, 3)", &swapped(-90, [2, 3, 5, 6])),
        ("arange(-36.0, 36.0).reshape([4, 3, 2, 3]).transpose(2, 3)", &swapped(-36, [4, 3, 3, 2])),
    );
    // Rows 1..6 and columns 2..8 of a [2, 3, 7, 9].
    let leaf = arange(-189, 378);
    let sliced: Vec<f64> = (0..180).map(|i| leaf[(i / 30) * 63 + (i / 6 % 5 + 1) * 9 + i % 6 + 2]).collect();
    let [_, (w_src, w)] = plain_inputs("");
    check(
        "sliced",
        &[],
        PLAIN,
        "",
        ("tensor_slice(tensor_slice(arange(-189.0, 189.0).reshape([2, 3, 7, 9]), 2, 1, 6), 3, 2, 8)", &sliced),
        (&w_src, &w),
    );
}

/// The first convolution's gradients come through the second's input gradient.
#[test]
fn a_gradient_passes_through_a_second_conv2d() {
    let g = Shape { n: 1, ci: 2, h: 5, w: 6, co: 2, kh: 3, kw: 3, stride: [1, 1], pad: [1, 1] };
    let conv = "conv2d(conv2d(x, v, b, 1, 1, 1, 1), w, b, 1, 1, 1, 1)";
    let mut src = "let x = arange(-30.0, 30.0).reshape([1, 2, 5, 6])\n\
                   let v = arange(-18.0, 18.0).reshape([2, 2, 3, 3])\n\
                   let w = arange(-11.0, 25.0).reshape([2, 2, 3, 3])\n\
                   let b = zeros([2])\n\
                   let r = arange(-30.0, 30.0).reshape([1, 2, 5, 6])\n"
        .to_string();
    for leaf in ["x", "v"] {
        src += &format!("let (l{leaf}, g{leaf}) = grad({leaf}):\n\x20   sum({conv} * r)\nprint(g{leaf})\n");
    }
    let got = run("chain", &[], &src);
    let (x, v, w) = (arange(-30, 60), arange(-18, 36), arange(-11, 36));
    let hidden = g.forward(&x, &v, &[0.0, 0.0]);
    let [d_hidden, _, _] = g.backward(&hidden, &w, &arange(-30, 60));
    let [dx, dv, _] = g.backward(&x, &v, &d_hidden);
    assert_eq!(got, [dx, dv]);
}

/// Each case is one `maxpool2d` gradient that PyTorch's rules decide.
#[test]
fn maxpool2d_gradients_at_minus_infinity_nan_ties_and_padding() {
    let got = run(
        "maxpool",
        &[],
        // -inf up to 10, then ln 1, ln 2, ...: the two top windows are all -inf.
        "let low = log(relu(arange(0.0, 16.0).reshape([1, 1, 4, 4]) - 10.0))\n\
         let r = arange(1.0, 5.0).reshape([1, 1, 2, 2])\n\
         let (l1, g1) = grad(low):\n\
         \x20   sum(maxpool2d(low, 2, 2, 2, 0) * r)\n\
         print(g1)\n\
         let tied = full([1, 1, 2, 2], 5.0)\n\
         let (l2, g2) = grad(tied):\n\
         \x20   sum(maxpool2d(tied, 2, 2, 1, 0))\n\
         print(g2)\n\
         let nan = sqrt(arange(0.0, 4.0).reshape([1, 1, 2, 2]) - 2.0)\n\
         print(maxpool2d(nan, 2, 2, 1, 0))\n\
         let (l3, g3) = grad(nan):\n\
         \x20   sum(maxpool2d(nan, 2, 2, 1, 0))\n\
         print(g3)\n\
         let small = arange(0.0, 4.0).reshape([1, 1, 2, 2])\n\
         let rr = arange(1.0, 17.0).reshape([1, 1, 4, 4])\n\
         let (l4, g4) = grad(small):\n\
         \x20   sum(maxpool2d(small, 1, 1, 1, 1) * rr)\n\
         print(g4)\n\
         let wide = log(relu(arange(0.0, 40.0).reshape([1, 1, 2, 20]) - 100.0))\n\
         let rw = arange(1.0, 20.0).reshape([1, 1, 1, 19])\n\
         let (l5, g5) = grad(wide):\n\
         \x20   sum(maxpool2d(wide, 2, 2, 1, 0) * rw)\n\
         print(g5)\n",
    );
    assert_eq!(got.len(), 6, "{got:?}");
    // A window of only -inf gives its own first value the gradient.
    let mut all_low = vec![0.0; 16];
    (all_low[0], all_low[2], all_low[13], all_low[15]) = (1.0, 2.0, 3.0, 4.0);
    assert_eq!(got[0], all_low, "-inf");
    assert_eq!(got[1], [1.0, 0.0, 0.0, 0.0], "a tie goes to the first");
    // [NaN, NaN, 0, 1]: the NaN wins, and the last of two takes the gradient.
    assert!(got[2].len() == 1 && got[2][0].is_nan(), "{got:?}");
    assert_eq!(got[3], [0.0, 1.0, 0.0, 0.0], "NaN");
    // Windows that lie wholly in the padding give no input a gradient.
    assert_eq!(got[4], [6.0, 7.0, 10.0, 11.0], "padding");
    let mut wide = vec![0.0; 40];
    wide[..19].copy_from_slice(&arange(1, 19));
    assert_eq!(got[5], wide, "-inf in a long row");
}

/// The gradient of a slice of a slice, whose upstream gradient is a transpose.
#[test]
fn slice_backward_puts_a_strided_gradient_back_in_place() {
    let got = run(
        "slice",
        &[],
        "let x = arange(0.0, 60.0).reshape([3, 4, 5])\n\
         let r = arange(1.0, 13.0).reshape([2, 2, 3])\n\
         let (l, g) = grad(x):\n\
         \x20   let part = tensor_slice(tensor_slice(tensor_slice(x, 0, 1, 3), 2, 1, 4), 1, 1, 3)\n\
         \x20   sum(part.transpose(0, 1) * r)\n\
         print(g)\n",
    );
    let mut want = vec![0.0; 60];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..3 {
                // `r` holds 1..13 as [j, i, k].
                want[((i + 1) * 4 + j + 1) * 5 + k + 1] = ((j * 2 + i) * 3 + k + 1) as f64;
            }
        }
    }
    assert_eq!(got, [want]);
}

/// Operands the kernels would read past end the program instead.
#[test]
fn ill_fitting_operands_are_refused() {
    for (tag, call) in [
        ("channels", "conv2d(zeros([1, 3, 4, 4]), zeros([2, 2, 3, 3]), zeros([2]), 1, 1, 0, 0)"),
        ("bias", "conv2d(zeros([1, 2, 4, 4]), zeros([3, 2, 3, 3]), zeros([2]), 1, 1, 0, 0)"),
        ("stride", "conv2d(zeros([1, 2, 4, 4]), zeros([2, 2, 3, 3]), zeros([2]), 0, 1, 0, 0)"),
        ("too_big", "conv2d(zeros([1, 2, 2, 2]), zeros([2, 2, 3, 3]), zeros([2]), 1, 1, 0, 0)"),
        ("pool_stride", "maxpool2d(zeros([1, 1, 4, 4]), 2, 2, 0, 0)"),
        ("pool_kernel", "maxpool2d(zeros([1, 1, 4, 4]), 2, 0, 1, 0)"),
    ] {
        let out = output(tag, &[], &format!("print({call})\n"));
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!out.status.success(), "[{tag}] ran:\n{text}");
        assert!(!text.contains("tensor("), "[{tag}] printed a result:\n{text}");
        assert!(text.contains("conv2d") || text.contains("maxpool2d"), "[{tag}] does not name the op:\n{text}");
    }
}

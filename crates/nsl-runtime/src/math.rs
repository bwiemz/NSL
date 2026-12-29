#[unsafe(no_mangle)]
pub extern "C" fn nsl_log(x: f64) -> f64 { x.ln() }

#[unsafe(no_mangle)]
pub extern "C" fn nsl_exp(x: f64) -> f64 { x.exp() }

#[unsafe(no_mangle)]
pub extern "C" fn nsl_sin(x: f64) -> f64 { x.sin() }

#[unsafe(no_mangle)]
pub extern "C" fn nsl_cos(x: f64) -> f64 { x.cos() }

/// Python's `round(x, ndigits)` on a float: the exact binary value rounded to
/// `ndigits` decimal places (negative: to tens, hundreds, ...), ties to even.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_float_round_digits(x: f64, ndigits: i64) -> f64 {
    // No f64 has a digit past the 323rd place or reaches 10^309.
    if !x.is_finite() || ndigits > 323 {
        return x;
    }
    if ndigits < -308 {
        return 0.0f64.copysign(x);
    }
    let parsed = if ndigits >= 0 {
        // Formatting to a precision rounds the exact value, ties to even.
        format!("{:.*}", ndigits as usize, x).parse()
    } else {
        let places = ndigits.unsigned_abs() as usize;
        let whole = format!("{:.0}", x.abs().trunc());
        if places > whole.len() {
            return 0.0f64.copysign(x);
        }
        let (kept, rest) = whole.split_at(whole.len() - places);
        let kept: u128 = kept.parse().unwrap_or(0);
        let above_half = rest[1..].bytes().any(|d| d != b'0') || x.fract() != 0.0;
        let up = match rest.as_bytes()[0] {
            b'5' => above_half || kept % 2 == 1,
            first => first > b'5',
        };
        // More than 38 digits kept do not fit: their low ones are below
        // f64's precision, so the value is its own rounding.
        if whole.len() - places > 38 {
            return x;
        }
        format!("{}e{places}", kept + u128::from(up)).parse().map(|v: f64| v.copysign(x))
    };
    parsed.unwrap_or(x)
}

/// Python's `round(n, ndigits)` on an int: unchanged for `ndigits >= 0`, else
/// rounded to tens, hundreds, ..., ties to even. Aborts where the result does
/// not fit, as `**` does.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_int_round_digits(n: i64, ndigits: i64) -> i64 {
    if ndigits >= 0 {
        return n;
    }
    // Half of 10^20 is past every i64.
    if ndigits < -19 {
        return 0;
    }
    let step = 10i128.pow(ndigits.unsigned_abs() as u32);
    let (mut q, r) = (i128::from(n).div_euclid(step), i128::from(n).rem_euclid(step));
    if 2 * r > step || (2 * r == step && q % 2 != 0) {
        q += 1;
    }
    i64::try_from(q * step).unwrap_or_else(|_| {
        crate::nsl_log!(ERROR, "nsl", "nsl: integer overflow in round({}, {})", n, ndigits);
        std::process::abort();
    })
}

/// High-resolution wall clock in seconds (monotonic).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_clock() -> f64 {
    use std::time::Instant;
    use std::sync::OnceLock;
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let epoch = EPOCH.get_or_init(Instant::now);
    epoch.elapsed().as_secs_f64()
}

/// Synchronize the CUDA device. Emitted by the NSL_PHASE_TIMING
/// train-block instrumentation before each phase-boundary `nsl_clock()`
/// read: most runtime ops already end with a `cuCtxSynchronize`, but a few
/// same-stream kernels deliberately skip it, so an explicit sync pins the
/// wall-clock delta to completed GPU work.
///
/// No-op unless a CUDA context ALREADY exists (review finding): this is a
/// diagnostics-only path, and force-initializing CUDA here would abort a
/// pure-CPU run of a cuda-featured binary on a GPU-less machine (the lazy
/// state init asserts on cuInit failure). On real GPU runs the first
/// tensor op initialized the context long before the first timed step.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_cuda_device_synchronize() {
    #[cfg(feature = "cuda")]
    {
        if crate::cuda::inner::context_initialized() {
            crate::cuda::inner::ensure_context();
            unsafe { crate::cuda::inner::cu_ctx_synchronize() };
        }
    }
}

/// NSL_PHASE_TIMING: one line per micro-batch with the forward(+loss) and
/// backward wall-clock seconds. Machine-parseable prefix `[phase]`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_phase_fwd_bwd_report(fwd_s: f64, bwd_s: f64) {
    println!("[phase] fwd={fwd_s:.6} bwd={bwd_s:.6}");
}

/// NSL_PHASE_TIMING: one line per OPTIMIZER step (accumulation boundaries
/// only) with the optimizer wall-clock seconds.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_phase_optim_report(opt_s: f64) {
    println!("[phase] opt={opt_s:.6}");
}

// ---------------------------------------------------------------------------
// Allocation tracking (for benchmarking memory pressure)
// ---------------------------------------------------------------------------
use std::sync::atomic::{AtomicU64, Ordering};

static ALLOC_COUNTER: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

/// Increment the global allocation counter. Called from tensor creation paths.
pub fn track_alloc(bytes: usize) {
    ALLOC_COUNTER.fetch_add(1, Ordering::Relaxed);
    ALLOC_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
}

/// Reset allocation counters to zero.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_alloc_reset() -> i64 {
    ALLOC_COUNTER.store(0, Ordering::Relaxed);
    ALLOC_BYTES.store(0, Ordering::Relaxed);
    0
}

/// Get the number of tensor allocations since last reset.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_alloc_count() -> i64 {
    ALLOC_COUNTER.load(Ordering::Relaxed) as i64
}

/// Get the total bytes allocated since last reset.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_alloc_bytes() -> i64 {
    ALLOC_BYTES.load(Ordering::Relaxed) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(x, ndigits, round(x, ndigits))` as CPython 3 computes them, ties and
    /// values just off a tie included.
    #[test]
    fn round_to_digits_matches_python() {
        for (x, n, want) in [
            (2.567_f64, 2, 2.57_f64),
            (2.675, 2, 2.67),
            (1.005, 2, 1.0),
            (0.125, 2, 0.12),
            (0.375, 2, 0.38),
            (-0.125, 2, -0.12),
            (2.5, 0, 2.0),
            (3.5, 0, 4.0),
            (-2.5, 0, -2.0),
            (0.5, 0, 0.0),
            (-0.4, 0, -0.0),
            (1234.5678, -2, 1200.0),
            (1250.0, -2, 1200.0),
            (1350.0, -2, 1400.0),
            (60.0, -2, 100.0),
            (5.0, -2, 0.0),
            (-1250.0, -2, -1200.0),
            (99.999, 2, 100.0),
            (1e300, 2, 1e300),
            (1e-300, 2, 0.0),
            (123456789.12345678, 4, 123456789.1235),
            (0.1, 20, 0.1),
            (2.0 / 3.0, 15, 0.666666666666667),
            (1e17, -18, 0.0),
            (5e-324, 400, 5e-324),
            (1.5, -400, 0.0),
            (9.95, 1, 9.9),
            (1.45, 1, 1.4),
            (12.0, 3, 12.0),
            (1e22, -22, 1e22),
            (4503599627370495.5, 0, 4503599627370496.0),
            (-0.0, 3, -0.0),
        ] {
            let got = nsl_float_round_digits(x, n);
            assert_eq!(got.to_bits(), want.to_bits(), "round({x:e}, {n}) = {got:e}, not {want:e}");
        }
        assert!(nsl_float_round_digits(f64::NAN, 2).is_nan());
        assert_eq!(nsl_float_round_digits(f64::INFINITY, -2), f64::INFINITY);
        for (n, digits, want) in [
            (12345, -2, 12300),
            (25, -1, 20),
            (35, -1, 40),
            (-25, -1, -20),
            (-35, -1, -40),
            (12, 2, 12),
            (-12, -1, -10),
            (5, -1, 0),
            (15, -1, 20),
            (4, -1, 0),
            (123, -5, 0),
            (1, -40, 0),
        ] {
            assert_eq!(nsl_int_round_digits(n, digits), want, "round({n}, {digits})");
        }
    }
}

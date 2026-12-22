//! M33: Speculative decoding FFI — rejection sampling on pre-computed logits.

use super::verify;
use crate::memory::checked_alloc;
use crate::tensor::NslTensor;
use std::os::raw::c_void;
use std::slice;

/// High-level speculative decode step.
///
/// Takes pre-computed draft and verifier logits, runs rejection sampling,
/// returns a new NslTensor containing the accepted token IDs.
///
/// This is the primary entry point for speculative decoding from codegen.
/// The codegen is responsible for:
///   1. Running the draft model K times to get draft_tokens + draft_logits
///   2. Running the verifier model once on [context + draft_tokens] to get verifier_logits
///   3. Calling this function with both sets of logits
///
/// Parameters:
///   draft_tokens_ptr:     NslTensor* [K] i64 draft token IDs
///   draft_logits_ptr:     NslTensor* [K, vocab_size] f32 draft logits
///   verifier_logits_ptr:  NslTensor* [K+1, vocab_size] f32 verifier logits
///   num_draft_tokens:     K (number of drafted tokens)
///   vocab_size:           vocabulary size
///   temperature_bits:     f32::to_bits() as i64
///   num_tokens:           configured draft length from @speculative(num_tokens=K)
///   method:               0=Draft, 1=Medusa, 2=Eagle2, 3=Lookahead
///   tree_width:           branching factor for tree-based methods (Medusa/Eagle2)
///
/// Returns: NslTensor* [num_accepted] i64 — accepted token IDs
#[unsafe(no_mangle)]
pub extern "C" fn nsl_speculative_decode_step(
    draft_tokens_ptr: i64,
    draft_logits_ptr: i64,
    verifier_logits_ptr: i64,
    num_draft_tokens: i64,
    vocab_size: i64,
    temperature_bits: i64,
    _num_tokens: i64,   // configured K from @speculative decorator (reserved for future use)
    _method: i64,       // 0=Draft, 1=Medusa, 2=Eagle2, 3=Lookahead (reserved for future use)
    _tree_width: i64,   // branching factor for tree-based methods (reserved for future use)
) -> i64 {
    let k = num_draft_tokens as usize;
    let vocab = vocab_size as usize;
    let temperature = f32::from_bits(temperature_bits as u32);

    // Read draft tokens — these are token IDs stored as f64 or f32 values
    let draft_tensor = NslTensor::from_ptr(draft_tokens_ptr);
    let draft_tokens: Vec<i64> = if draft_tensor.dtype == 0 {
        let data = unsafe { slice::from_raw_parts(draft_tensor.data as *const f64, k) };
        data.iter().map(|&v| v as i64).collect()
    } else {
        // f32 tensor — read as f32 and convert to i64
        let data = unsafe { slice::from_raw_parts(draft_tensor.data as *const f32, k) };
        data.iter().map(|&v| v as i64).collect()
    };

    // Read draft logits [K, vocab_size] as f32
    let draft_logits_tensor = NslTensor::from_ptr(draft_logits_ptr);
    let draft_logits: Vec<f32> = if draft_logits_tensor.dtype == 0 {
        let data = unsafe { slice::from_raw_parts(draft_logits_tensor.data as *const f64, k * vocab) };
        data.iter().map(|&v| v as f32).collect()
    } else {
        let data = unsafe { slice::from_raw_parts(draft_logits_tensor.data as *const f32, k * vocab) };
        data.to_vec()
    };

    // Read verifier logits [K+1, vocab_size] as f32
    let verifier_tensor = NslTensor::from_ptr(verifier_logits_ptr);
    let verifier_logits: Vec<f32> = if verifier_tensor.dtype == 0 {
        let data = unsafe { slice::from_raw_parts(verifier_tensor.data as *const f64, (k + 1) * vocab) };
        data.iter().map(|&v| v as f32).collect()
    } else {
        let data = unsafe { slice::from_raw_parts(verifier_tensor.data as *const f32, (k + 1) * vocab) };
        data.to_vec()
    };

    // A fresh seed from the runtime's seeded generator. It used to be the
    // first draft token's id: the accept/reject draws were then a function
    // of the token being judged, the same for every request that drafted
    // it, so a given draft token was always accepted or always rejected
    // at a given position.
    let seed = crate::sampling::rng_u64();

    // Run rejection sampling
    let result = verify::rejection_sample(
        &verifier_logits,
        &draft_logits,
        &draft_tokens,
        vocab,
        temperature,
        seed,
    );

    // Create output tensor: [num_accepted_tokens] of f64 (token IDs)
    let num_tokens = result.accepted_tokens.len();
    let data = checked_alloc(num_tokens * std::mem::size_of::<f64>()) as *mut f64;
    for (i, &token) in result.accepted_tokens.iter().enumerate() {
        unsafe { *data.add(i) = token as f64 };
    }

    let shape = checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
    unsafe { *shape = num_tokens as i64 };

    let strides = checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
    unsafe { *strides = 1 };

    let tensor = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        1,
        num_tokens as i64,
        0,
        0,
        1,
        0,
    ));

    Box::into_raw(tensor) as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, RngExt, SeedableRng};

    /// A 1-D or 2-D f64 tensor over `values` (`rows == 0`: 1-D).
    fn tensor(values: &[f64], rows: usize) -> i64 {
        let data = checked_alloc(std::mem::size_of_val(values)) as *mut f64;
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), data, values.len()) };
        let ndim = if rows == 0 { 1 } else { 2 };
        let shape = checked_alloc(ndim * std::mem::size_of::<i64>()) as *mut i64;
        let strides = checked_alloc(ndim * std::mem::size_of::<i64>()) as *mut i64;
        unsafe {
            if rows == 0 {
                *shape = values.len() as i64;
                *strides = 1;
            } else {
                let cols = values.len() / rows;
                *shape = rows as i64;
                *shape.add(1) = cols as i64;
                *strides = cols as i64;
                *strides.add(1) = 1;
            }
        }
        Box::into_raw(Box::new(NslTensor::new(
            data as *mut c_void,
            shape,
            strides,
            ndim as i64,
            values.len() as i64,
            0,
            0,
            1,
            0,
        ))) as i64
    }

    /// The draft and target distributions of the test below, as
    /// probabilities; the logits are their logarithms.
    const DRAFT_Q: [f64; 4] = [0.60, 0.25, 0.10, 0.05];
    const TARGET_P: [f64; 4] = [0.30, 0.10, 0.20, 0.40];

    /// Draft one token from q, verify it against p, and count what comes
    /// out: speculative sampling must emit a token distributed as p. The
    /// counts are checked against the exact probabilities, each within
    /// five standard deviations of its binomial count.
    ///
    /// The defect this covers made the answer far from p: the verifier's
    /// generator was seeded by the drafted token's id.
    #[test]
    fn draft_then_verify_samples_the_target_distribution() {
        const N: usize = 20_000;
        crate::sampling::nsl_manual_seed(20261113);
        let mut rng = StdRng::seed_from_u64(20261113);
        let q_logits = DRAFT_Q.map(f64::ln);
        // Row 0 is the target at the drafted position; row 1 (the bonus
        // position) is the same distribution.
        let verifier: Vec<f64> = TARGET_P.iter().chain(&TARGET_P).map(|p| p.ln()).collect();

        let mut drafted = [0usize; 4];
        let mut emitted = [0usize; 4];
        for _ in 0..N {
            let mut u: f64 = rng.random();
            let d = DRAFT_Q.iter().position(|q| { u -= q; u < 0.0 }).unwrap_or(3);
            drafted[d] += 1;
            let tokens = tensor(&[d as f64], 0);
            let logits = tensor(&q_logits, 1);
            let v = tensor(&verifier, 2);
            let out = nsl_speculative_decode_step(
                tokens,
                logits,
                v,
                1,
                4,
                1.0f32.to_bits() as i64,
                1,
                0,
                1,
            );
            let first = unsafe { *(NslTensor::from_ptr(out).data as *const f64) } as usize;
            emitted[first] += 1;
            for t in [tokens, logits, v, out] {
                crate::tensor::nsl_tensor_free(t);
            }
        }
        let within = |counts: &[usize; 4], probs: &[f64; 4], what: &str| {
            for (tok, (&c, &p)) in counts.iter().zip(probs).enumerate() {
                let mean = N as f64 * p;
                let sd = (N as f64 * p * (1.0 - p)).sqrt();
                assert!(
                    (c as f64 - mean).abs() <= 5.0 * sd,
                    "{what}: token {tok} came out {c} times of {N}; {mean:.0} expected (sd {sd:.1}). All counts: {counts:?}"
                );
            }
        };
        within(&drafted, &DRAFT_Q, "the draft samples q");
        within(&emitted, &TARGET_P, "the emitted token samples p");
    }

}

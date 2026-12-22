//! CPDT C-ABI collective wrappers.
//!
//! Every function here is `extern "C"` and accepts tensor handles as
//! `i64`, matching the rest of the NSL runtime's calling convention.
//! Single-GPU behaviour: copy-through (no-op) — the compile-time plan
//! assumes these calls are semantically correct even when the cluster
//! is a singleton.  In multi-GPU builds the stubs are replaced with
//! real NCCL / SHM implementations.
//!
//! The tensor returned by each call is freshly allocated and owned by
//! the caller.

use crate::tensor::arithmetic::nsl_tensor_mul_scalar;

// ---------------------------------------------------------------------------
// AllGather
// ---------------------------------------------------------------------------

/// Replicate a sharded tensor across the rank group.
///
/// On a single GPU this is a copy-through: the input shard *is* the
/// full tensor.  Returns a newly-allocated tensor; the caller must
/// free it.
///
/// # Safety
/// `tensor_ptr` must be a valid `*NslTensor` allocated by the NSL
/// runtime, or `0`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_cpdt_allgather(
    tensor_ptr: i64,
    _group_size: i64,
    _inter_node: i64,
) -> i64 {
    if tensor_ptr == 0 {
        return 0;
    }
    // Scale by 1.0 (no-op multiply producing a fresh tensor): keeps
    // the API's ownership semantics honest (callers free the result,
    // not the input).
    nsl_tensor_mul_scalar(tensor_ptr, 1.0, 0)
}

/// Reduce gradients across the rank group and scatter the result.
///
/// On a single GPU the input is the full gradient → output is the
/// same tensor, possibly divided by group_size (SUM reduction would
/// divide; MEAN would not).  We default to SUM semantics (no divide)
/// because CPDT's FASE integration already handles the averaging.
///
/// # Safety
/// See [`nsl_cpdt_allgather`].
#[unsafe(no_mangle)]
pub extern "C" fn nsl_cpdt_reducescatter(
    tensor_ptr: i64,
    _group_size: i64,
    _inter_node: i64,
) -> i64 {
    if tensor_ptr == 0 {
        return 0;
    }
    nsl_tensor_mul_scalar(tensor_ptr, 1.0, 0)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_inputs_return_null() {
        assert_eq!(nsl_cpdt_allgather(0, 8, 0), 0);
        assert_eq!(nsl_cpdt_reducescatter(0, 8, 0), 0);
    }

}

//! ELTLS accessor API on Compiler.
//!
//! See spec §4.3. All methods filter by Cranelift value type so only I64
//! (pointer-sized) Values pollute the tracking maps.

use cranelift_codegen::ir::{self, types as cl_types};
use cranelift_frontend::FunctionBuilder;

use crate::compiler::Compiler;
use crate::context::FuncState;
use crate::ownership_expr::Ownership;

impl<'a> Compiler<'a> {
    /// Read ownership state. Returns Unknown for missing entries — the
    /// strict conservative fallback (spec §4.3).
    pub fn get_ownership(&self, state: &FuncState, val: ir::Value) -> Ownership {
        state
            .cleanup
            .expr_ownership
            .get(&val)
            .copied()
            .unwrap_or(Ownership::Unknown)
    }

    /// Register ownership for a freshly-produced tensor Value.
    /// Filters by cl_types::I64 so non-tensor Values don't pollute the map.
    /// Maintains the owned_temporaries Vec invariant.
    pub fn set_ownership(
        &self,
        builder: &FunctionBuilder,
        state: &mut FuncState,
        val: ir::Value,
        own: Ownership,
    ) {
        if builder.func.dfg.value_type(val) != cl_types::I64 {
            return;
        }
        let prev = state.cleanup.expr_ownership.insert(val, own);
        if prev.is_none() && own == Ownership::Owned {
            state.cleanup.owned_temporaries.push(val);
        }
    }

    /// Mark a Value as consumed by an FFI with a relinquish flag set.
    /// Purges from all tracking queues (new and legacy) to prevent
    /// double-free during rollout. Silent no-op for Unknown or missing
    /// values (spec §4.3 consume_ownership notes + §9.1 Commit 5 tests).
    pub fn consume_ownership(&self, state: &mut FuncState, val: ir::Value) {
        state.cleanup.expr_ownership.remove(&val);
        state.cleanup.owned_temporaries.retain(|&v| v != val);
        state.cleanup.tensor_temporaries.retain(|&v| v != val);
    }

    /// Record an Unknown-fallback decision at a consumer site.
    pub fn note_unknown_fallback(&self, state: &mut FuncState, _val: ir::Value) {
        state.cleanup.unknown_ownership_count += 1;
    }

    /// ELTLS: purge ownership entries for branch-local Values at a
    /// branch-exit point. The phi-merge result takes over ownership of
    /// any surviving tensor; the arm values themselves are unreachable
    /// from the merge block (SSA dominance), so they must be dropped
    /// from `owned_temporaries` / `expr_ownership` to prevent
    /// statement-level cleanup from emitting frees on dead Values.
    ///
    /// Callers must snapshot `owned_temporaries.len()` before the
    /// branch compiles and pass that snapshot as `base_len`. The
    /// legacy `tensor_temporaries` queue is drained separately by the
    /// existing per-branch truncate + explicit free loop.
    pub fn purge_branch_local_ownership(
        &self,
        state: &mut FuncState,
        base_len: usize,
    ) {
        if state.cleanup.owned_temporaries.len() <= base_len {
            return;
        }
        let drained: Vec<_> = state
            .cleanup
            .owned_temporaries
            .drain(base_len..)
            .collect();
        for v in drained {
            state.cleanup.expr_ownership.remove(&v);
        }
    }
}

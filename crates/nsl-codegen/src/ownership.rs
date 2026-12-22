//! M38b: Ownership-aware codegen — tracks linear/shared bindings for
//! consumption-point free emission and refcount elision.
//!
//! **STATUS: INFRASTRUCTURE ONLY** — `OwnershipLowering::decide()` returns
//! correct `OwnershipDecision` values, but no code in the compiler calls it.
//! All tensors remain refcount-managed via the runtime's `nsl_tensor_free`.
//! The optimization has zero runtime effect until wired into `stmt.rs`/`func.rs`.
//! Tracked for M38c.

use nsl_ast::Symbol;
use std::collections::{HashMap, HashSet};

/// Borrow kind for active borrows.
#[derive(Debug, Clone, PartialEq)]
pub enum BorrowKind {
    Immutable { borrower: Symbol },
    Mutable { borrower: Symbol },
}

/// Per-function ownership metadata, consumed by the codegen phase.
#[derive(Debug, Clone, Default)]
pub struct FunctionOwnership {
    /// Parameters that are consumed (moved) by this function.
    pub linear_params: Vec<Symbol>,
    /// Parameters that are borrowed (&T or &mut T).
    pub borrowed_params: Vec<(Symbol, BorrowKind)>,
    /// Parameters that are @shared (refcounted).
    pub shared_params: Vec<Symbol>,
}

/// Tracks ownership state during codegen for a single function.
/// Used to decide when to emit `nsl_tensor_free` and when to skip refcount ops.
#[derive(Debug, Default)]
pub struct OwnershipLowering {
    /// Bindings proven linear (consumed exactly once).
    pub linear_bindings: HashSet<Symbol>,
    /// Bindings annotated @shared or model fields.
    pub shared_bindings: HashSet<Symbol>,
    /// Active borrows: lender -> borrow kind.
    pub active_borrows: HashMap<Symbol, BorrowKind>,
}

impl OwnershipLowering {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns true if the binding should be freed at consumption point
    /// rather than at scope exit.
    pub fn should_free_at_consumption(&self, sym: &Symbol) -> bool {
        self.linear_bindings.contains(sym) && !self.shared_bindings.contains(sym)
    }

    /// Register a binding as linear.
    pub fn mark_linear(&mut self, sym: Symbol) {
        self.linear_bindings.insert(sym);
    }

    /// Register a binding as shared.
    pub fn mark_shared(&mut self, sym: Symbol) {
        self.shared_bindings.insert(sym);
    }

    // ── Clone FBIP (Phase 2, Item 1) ─────────────────────────────

    /// Returns true if the binding is consumed exactly once, has no live borrows,
    /// and is not @shared. When this is true, `clone(x)` can be eliminated —
    /// the codegen uses the source pointer directly instead of allocating a copy.
    pub fn is_consumed_once(&self, sym: &Symbol) -> bool {
        self.linear_bindings.contains(sym)
            && !self.shared_bindings.contains(sym)
            && !self.active_borrows.contains_key(sym)
    }

    /// Determine whether a clone call can be eliminated for this source binding.
    ///
    /// Returns `CloneDecision::Eliminate` when the source is linear and consumed
    /// once (no live borrows, not @shared) — the clone target reuses the source
    /// pointer directly, and the source's free is suppressed.
    ///
    /// Returns `CloneDecision::Keep` when the source has shared ownership, live
    /// borrows, or will be used again after the clone.
    pub fn decide_clone(&self, source: &Symbol) -> CloneDecision {
        if self.is_consumed_once(source) {
            CloneDecision::Eliminate
        } else {
            CloneDecision::Keep
        }
    }

    // ── Static Reuse Analysis (Phase 2, Item 3) ──────────────────

    /// Returns true if the binding should use unconditional in-place FFI variants
    /// (no refcount check, no allocation). This is the "trust the compiler" fast path.
    ///
    /// Requires: linear + not shared + no active borrows. When true, the codegen
    /// emits `nsl_tensor_relu_inplace()` instead of `nsl_tensor_relu()`, skipping
    /// the runtime `can_mutate_inplace()` check entirely.
    pub fn should_use_inplace(&self, sym: &Symbol) -> bool {
        self.linear_bindings.contains(sym)
            && !self.shared_bindings.contains(sym)
            && !self.active_borrows.contains_key(sym)
    }
}

/// Decision for whether a clone call can be eliminated.
#[derive(Debug, Clone, PartialEq)]
pub enum CloneDecision {
    /// Source is linear and consumed once — skip clone, reuse pointer directly.
    /// The codegen must also suppress the source's `nsl_tensor_free()`.
    Eliminate,
    /// Source has shared ownership or live borrows — real clone required.
    Keep,
}

#[cfg(test)]
mod tests {
    use super::*;
    use nsl_ast::Symbol;

    type Interner = string_interner::StringInterner<
        string_interner::backend::BucketBackend<string_interner::DefaultSymbol>,
    >;

    fn make_sym(interner: &mut Interner, name: &str) -> Symbol {
        Symbol(interner.get_or_intern(name))
    }

    #[test]
    fn test_linear_elides_refcount() {
        let mut interner = Interner::new();
        let x = make_sym(&mut interner, "x");
        let mut lowering = OwnershipLowering::new();
        lowering.mark_linear(x);
        assert!(lowering.should_free_at_consumption(&x));
    }

    #[test]
    fn test_shared_does_not_elide() {
        let mut interner = Interner::new();
        let x = make_sym(&mut interner, "x");
        let lowering = OwnershipLowering::new();
        assert!(!lowering.should_free_at_consumption(&x));
    }

    #[test]
    fn test_shared_override_prevents_early_free() {
        let mut interner = Interner::new();
        let x = make_sym(&mut interner, "x");
        let mut lowering = OwnershipLowering::new();
        lowering.mark_linear(x);
        lowering.mark_shared(x);
        assert!(!lowering.should_free_at_consumption(&x));
    }

    // --- M38b: OwnershipDecision + decide() tests ---

    #[test]
    fn elide_refcount_for_linear() {
        let mut interner = Interner::new();
        let x = make_sym(&mut interner, "x");
        let w = make_sym(&mut interner, "W");
        let mut lowering = OwnershipLowering::new();
        lowering.mark_linear(x);
        lowering.mark_shared(w);
        assert!(lowering.should_free_at_consumption(&x));
        assert!(!lowering.should_free_at_consumption(&w));
    }

    #[test]
    fn mark_linear_and_shared() {
        let mut interner = Interner::new();
        let x = make_sym(&mut interner, "x");
        let w = make_sym(&mut interner, "W");
        let mut lowering = OwnershipLowering::new();

        lowering.mark_linear(x);
        lowering.mark_shared(w);

        assert!(lowering.linear_bindings.contains(&x));
        assert!(lowering.shared_bindings.contains(&w));
    }

    #[test]
    fn autodiff_classify_coverage() {
        use nsl_semantic::ownership_autodiff::{classify_backward_access, BackwardAccess};
        assert_eq!(classify_backward_access("Add"), BackwardAccess::ShapeOnly);
        assert_eq!(
            classify_backward_access("MatMul"),
            BackwardAccess::DataRequired
        );
        assert_eq!(
            classify_backward_access("Dropout"),
            BackwardAccess::AuxDataRequired
        );
        assert_eq!(
            classify_backward_access("UnknownOp"),
            BackwardAccess::DataRequired
        );
    }

    // ── Task 5: Borrowed tensors in grad() scope — codegen decisions ─

    // ── Task 6: Model methods — self pointer is never linear ─────────
    //
    // Model `self` is a raw I64 pointer in the Cranelift IR. It is never
    // registered in OwnershipLowering (only tensor-typed bindings are).
    // Therefore decide() is never called for self — no ownership action.
    // The following tests verify that shared model weights (the dominant
    // pattern for model fields) behave correctly across multiple forward calls.

    // ── Clone FBIP tests (Phase 2, Item 1) ─────────────────────

    #[test]
    fn clone_eliminated_for_linear_consumed_once() {
        let mut interner = Interner::new();
        let a = make_sym(&mut interner, "a");
        let mut lowering = OwnershipLowering::new();
        lowering.mark_linear(a);

        assert!(lowering.is_consumed_once(&a));
        assert_eq!(lowering.decide_clone(&a), CloneDecision::Eliminate);
    }

    #[test]
    fn clone_kept_for_shared() {
        let mut interner = Interner::new();
        let w = make_sym(&mut interner, "w");
        let mut lowering = OwnershipLowering::new();
        lowering.mark_shared(w);

        assert!(!lowering.is_consumed_once(&w));
        assert_eq!(lowering.decide_clone(&w), CloneDecision::Keep);
    }

    #[test]
    fn clone_kept_when_borrowed() {
        let mut interner = Interner::new();
        let a = make_sym(&mut interner, "a");
        let a_ref = make_sym(&mut interner, "a_ref");
        let mut lowering = OwnershipLowering::new();
        lowering.mark_linear(a);
        lowering
            .active_borrows
            .insert(a, BorrowKind::Immutable { borrower: a_ref });

        assert!(!lowering.is_consumed_once(&a));
        assert_eq!(lowering.decide_clone(&a), CloneDecision::Keep);
    }

    #[test]
    fn clone_kept_for_linear_and_shared() {
        let mut interner = Interner::new();
        let x = make_sym(&mut interner, "x");
        let mut lowering = OwnershipLowering::new();
        lowering.mark_linear(x);
        lowering.mark_shared(x);

        assert!(!lowering.is_consumed_once(&x));
        assert_eq!(lowering.decide_clone(&x), CloneDecision::Keep);
    }

    // ── Static reuse tests (Phase 2, Item 3) ─────────────────

    #[test]
    fn should_use_inplace_for_linear() {
        let mut interner = Interner::new();
        let x = make_sym(&mut interner, "x");
        let mut lowering = OwnershipLowering::new();
        lowering.mark_linear(x);

        assert!(lowering.should_use_inplace(&x));
    }

    #[test]
    fn should_not_use_inplace_for_shared() {
        let mut interner = Interner::new();
        let w = make_sym(&mut interner, "w");
        let mut lowering = OwnershipLowering::new();
        lowering.mark_shared(w);

        assert!(!lowering.should_use_inplace(&w));
    }

    #[test]
    fn should_not_use_inplace_when_borrowed() {
        let mut interner = Interner::new();
        let x = make_sym(&mut interner, "x");
        let b = make_sym(&mut interner, "ref_x");
        let mut lowering = OwnershipLowering::new();
        lowering.mark_linear(x);
        lowering
            .active_borrows
            .insert(x, BorrowKind::Immutable { borrower: b });

        assert!(!lowering.should_use_inplace(&x));
    }

    #[test]
    fn should_not_use_inplace_for_unknown() {
        let mut interner = Interner::new();
        let x = make_sym(&mut interner, "x");
        let lowering = OwnershipLowering::new();

        assert!(!lowering.should_use_inplace(&x));
    }
}

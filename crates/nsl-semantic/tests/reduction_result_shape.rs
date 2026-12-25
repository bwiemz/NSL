//! The checked shape of `sum`, `mean`, `reduce_max` and `gather`.
//!
//! These calls used to be typed as their input, shape included. So
//! `b * sum(w)` was refused as a shape mismatch between `b` and `w`, and a
//! reduced axis was still checked at its old size.

use nsl_errors::{FileId, Level};
use nsl_lexer::Interner;

const PRELUDE: &str = "let w = full([3, 4], 1.0)\nlet i = full([3], 1.0)\n";

/// The checker's errors for `source` after the prelude.
fn errors(source: &str) -> Vec<String> {
    let source = format!("{PRELUDE}{source}\n");
    let mut interner = Interner::new();
    let (tokens, lexed) = nsl_lexer::tokenize(&source, FileId(0), &mut interner);
    assert!(lexed.is_empty(), "{lexed:?}");
    let parsed = nsl_parser::parse(&tokens, &mut interner);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    nsl_semantic::analyze(&parsed.module, &mut interner)
        .diagnostics
        .into_iter()
        .filter(|d| d.level == Level::Error)
        .map(|d| d.message)
        .collect()
}

fn accepted(expr: &str) {
    let found = errors(&format!("let r = {expr}"));
    assert!(found.is_empty(), "{expr}: {found:?}");
}

fn mismatched(expr: &str) {
    let found = errors(&format!("let r = {expr}"));
    assert!(found.iter().any(|m| m.contains("shape mismatch")), "{expr}: {found:?}");
}

#[test]
fn a_reduction_of_everything_broadcasts_against_any_shape() {
    accepted("full([5, 2, 7], 1.0) * sum(w)");
    accepted("full([5, 2, 7], 1.0) / mean(w)");
}

#[test]
fn a_reduced_axis_is_dropped_or_kept_with_size_one() {
    for op in ["sum", "mean", "reduce_max"] {
        accepted(&format!("{op}(w, 1, false) + full([3], 1.0)"));
        accepted(&format!("{op}(w, 0, false) + full([4], 1.0)"));
        accepted(&format!("{op}(w, -1, false) + full([3], 1.0)"));
        accepted(&format!("{op}(w, -2, 0) + full([4], 1.0)"));
        accepted(&format!("{op}(w, 1, true) * full([3, 5], 1.0)"));
        accepted(&format!("{op}(w, 0, 1) * full([5, 4], 1.0)"));
    }
}

/// The new shape is checked like any other.
#[test]
fn a_reduced_shape_still_refuses_what_does_not_fit() {
    for op in ["sum", "mean", "reduce_max"] {
        mismatched(&format!("{op}(w, 1, false) + full([4], 1.0)"));
        mismatched(&format!("{op}(w, 0, false) + full([3], 1.0)"));
        mismatched(&format!("{op}(w, 0, true) * full([2, 5], 1.0)"));
    }
}

#[test]
fn a_reduction_whose_axis_is_only_known_at_run_time_has_no_checked_shape() {
    for op in ["sum", "mean", "reduce_max"] {
        let found = errors(&format!("let k = 1\nlet r = {op}(w, k, false) + full([3], 1.0)"));
        assert!(found.is_empty(), "{op}: {found:?}");
    }
}

#[test]
fn a_gather_does_not_have_the_shape_of_its_input() {
    accepted("gather(w, 1, i) + full([3], 1.0)");
}

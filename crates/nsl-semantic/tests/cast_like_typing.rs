//! The checked types of `cast_like` and `half_to_f32`, which the stdlib uses
//! to bring f32 masks and tables into the dtype of fp16 and bf16 operands.

use nsl_errors::{FileId, Level};
use nsl_lexer::Interner;

const PRELUDE: &str = "let h: Tensor<[2, 3], fp16> = full([2, 3], 1.0).to(fp16)\n\
                       let b: Tensor<[2, 3], bf16> = full([2, 3], 1.0).to(bf16)\n\
                       let d: Tensor<[2, 3], f64> = full([2, 3], 1.0).to(f64)\n\
                       let f: Tensor<[3], f32> = full([3], 1.0)\n";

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

fn accepted(binding: &str) {
    let found = errors(binding);
    assert!(found.is_empty(), "{binding}: {found:?}");
}

fn refused(binding: &str, needle: &str) {
    let found = errors(binding);
    assert!(found.iter().any(|m| m.contains(needle)), "{binding}: {found:?}");
}

/// The first argument's shape with the second's dtype.
#[test]
fn cast_like_keeps_the_shape_and_takes_the_dtype() {
    accepted("let r: Tensor<[3], fp16> = cast_like(f, h)");
    accepted("let r: Tensor<[2, 3], f32> = cast_like(h, f)");
    accepted("let r: Tensor<[3], f64> = cast_like(f, d)");
    refused("let r: Tensor<[3], f32> = cast_like(f, h)", "type mismatch");
    refused("let r: Tensor<[2, 3], fp16> = cast_like(f, h)", "type mismatch");
}

#[test]
fn half_to_f32_widens_only_fp16_and_bf16() {
    accepted("let r: Tensor<[2, 3], f32> = half_to_f32(h)");
    accepted("let r: Tensor<[2, 3], f32> = half_to_f32(b)");
    accepted("let r: Tensor<[2, 3], f64> = half_to_f32(d)");
    accepted("let r: Tensor<[3], f32> = half_to_f32(f)");
    refused("let r: Tensor<[2, 3], fp16> = half_to_f32(h)", "type mismatch");
}

#[test]
fn both_need_tensors() {
    refused("let r = half_to_f32(1.0)", "tensor");
    refused("let r = cast_like(f, 1.0)", "tensor");
}

//! Type-annotation table tests (roadmap T1): each case is parsed as the
//! annotation of `let x: <type> = 0`, and the test pins the type it
//! becomes in the S-expression form of `common/sexpr.rs`.

#[path = "common/sexpr.rs"]
#[allow(dead_code)]
#[macro_use]
mod sexpr;

use sexpr::ty;

cases! { ty;
    named_int: "int" => "int";
    named_float: "float" => "float";
    wildcard_type: "_" => "_";
    generic_one_argument: "list<int>" => "list<int>";
    generic_two_arguments: "dict<str, float>" => "dict<str float>";
    nested_generic: "list<list<int>>" => "list<list<int>>";
    optional_type: "Optional<int>" => "Optional<int>";
    tuple_type: "(int, float)" => "(ttuple int float)";
    function_type: "(int, int) -> int" => "(fn (int int) int)";
    fixed_array_type: "[Linear; 12]" => "[Linear; 12]";
    borrow_type: "&Tensor" => "&Tensor";
}

cases! { ty;
    tensor_concrete_shape: "Tensor<[2, 3], f32>" => "(Tensor [2 3] f32)";
    tensor_symbolic_and_concrete: "Tensor<[batch, 768], bf16>" => "(Tensor [batch 768] bf16)";
    tensor_on_cuda: "Tensor<[B, T, D], f16, cuda>" => "(Tensor [B T D] f16 cuda)";
    tensor_on_a_numbered_cuda_device: "Tensor<[4], f32, cuda(1)>" => "(Tensor [4] f32 cuda(1))";
    tensor_on_cpu: "Tensor<[4], f32, cpu>" => "(Tensor [4] f32 cpu)";
    tensor_on_metal: "Tensor<[4], f32, metal>" => "(Tensor [4] f32 metal)";
    tensor_on_rocm: "Tensor<[4], f32, rocm>" => "(Tensor [4] f32 rocm)";
    tensor_wildcard_dimension: "Tensor<[_, 3], f32>" => "(Tensor [_ 3] f32)";
    tensor_named_dimensions: "Tensor<[B, heads=12], f32>" => "(Tensor [B heads=12] f32)";
    tensor_bounded_dimension: "Tensor<[SeqLen < 4096], f32>" => "(Tensor [SeqLen<4096] f32)";
}

#[test]
fn legacy_param_buffer_and_string_dim_emit_structured_errors() {
    for (src, code, rule) in [
        ("let x: Param<[4], f32> = z", "E0202", "syntax.removed_param_buffer_type"),
        ("let x: Buffer<[4], f32> = z", "E0202", "syntax.removed_param_buffer_type"),
        ("let x: Tensor<[batch=\"B\"], f32> = z", "E0201", "syntax.legacy_string_dim"),
    ] {
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _) = nsl_lexer::tokenize(src, nsl_errors::FileId(0), &mut interner);
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        assert!(
            parsed.diagnostics.iter().any(|d| d.code == Some(code) && d.rule == rule && d.suggestion.is_some()),
            "expected ({code}, {rule}) with suggestion for `{src}`, got: {:?}",
            parsed.diagnostics
        );
    }
}

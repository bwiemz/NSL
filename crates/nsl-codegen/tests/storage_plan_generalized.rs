//! Unit gate for generalized `StoragePlanPass` (`crates/nsl-codegen/src/stmt_train/storage_plan.rs`):
//! - Per-head QK-Norm (`PrimalOp::RMSNorm` between `reshape` and `transpose` on Q/K)
//! - Packed attention (`ScaledDotProductAttentionPacked` + `FlashAttentionBackwardExtractPacked`)
//! - GELU MLP slices (`Norm -> W_up -> Gelu -> W_down -> residual`)
//! - BF16 dropout (`StoragePlanOptions { dropout_bf16: true, .. }`)
//! - Composition of `bf16` parameter storage (`select_bf16_params`) with `mx_projection_gemms`.

use std::collections::{HashMap, HashSet};

use nsl_codegen::stmt_train::storage_plan::{
    mx_projection_gemms, plan_with_options, plan_with_params, select_bf16_params, Storage,
    StoragePlanOptions,
};
use nsl_codegen::wengert::{NormEps, PrimalOp, VarId, WengertList, WengertOp};

fn op(result: VarId, op: PrimalOp, inputs: &[VarId]) -> WengertOp {
    WengertOp {
        id: result,
        op,
        inputs: inputs.to_vec(),
        result,
        saved_for_backward: false,
        checkpointed: false,
    }
}

fn empty_list() -> WengertList {
    WengertList {
        ops: Vec::new(),
        output: 0,
        var_names: HashMap::new(),
        var_types: HashMap::new(),
    }
}

fn pt(name: &str) -> PrimalOp {
    PrimalOp::Passthrough(name.to_string())
}

/// Build a QK-Norm attention half matching `stdlib/nsl/nn/decoder.nsl` (`GQAttention`):
///   n = rmsnorm(h, attn_gamma)
///   q_proj = n @ W_q -> reshape -> q_norm = rmsnorm(_, q_gamma) -> transpose -> rope
///   k_proj = n @ W_k -> reshape -> k_norm = rmsnorm(_, k_gamma) -> transpose -> rope
///   v_proj = n @ W_v -> reshape -> transpose
///   o = sdpa[_packed](q, k, v [, seg_ids]) -> transpose -> reshape -> wo = _ @ W_o -> h + wo
fn qknorm_attention_graph(packed: bool) -> (WengertList, WengertList) {
    let mut primal = empty_list();
    // Inputs & params
    primal.ops.push(op(1, pt("input"), &[])); // h
    primal.ops.push(op(2, PrimalOp::Param("attn_gamma".into()), &[]));
    primal.ops.push(op(3, PrimalOp::Param("wq".into()), &[]));
    primal.ops.push(op(4, PrimalOp::Param("wk".into()), &[]));
    primal.ops.push(op(5, PrimalOp::Param("wv".into()), &[]));
    primal.ops.push(op(6, PrimalOp::Param("q_gamma".into()), &[]));
    primal.ops.push(op(7, PrimalOp::Param("k_gamma".into()), &[]));
    primal.ops.push(op(8, PrimalOp::Param("wo".into()), &[]));
    primal.ops.push(op(9, pt("cos"), &[]));
    primal.ops.push(op(10, pt("sin"), &[]));
    primal.ops.push(op(11, pt("seg_ids"), &[]));

    // Pre-attention RMSNorm
    primal.ops.push(op(20, PrimalOp::RMSNorm { eps: NormEps::Const(1e-6) }, &[1, 2]));
    // Q path with QK-Norm
    primal.ops.push(op(21, PrimalOp::Matmul, &[20, 3])); // q_proj
    primal.ops.push(op(22, pt("reshape"), &[21]));
    primal.ops.push(op(23, PrimalOp::RMSNorm { eps: NormEps::Const(1e-6) }, &[22, 6])); // q_norm
    primal.ops.push(op(24, PrimalOp::Transpose { dim0: 1, dim1: 2 }, &[23]));
    primal.ops.push(op(25, pt("rope"), &[24, 9, 10])); // q_rope
    // K path with QK-Norm
    primal.ops.push(op(26, PrimalOp::Matmul, &[20, 4])); // k_proj
    primal.ops.push(op(27, pt("reshape"), &[26]));
    primal.ops.push(op(28, PrimalOp::RMSNorm { eps: NormEps::Const(1e-6) }, &[27, 7])); // k_norm
    primal.ops.push(op(29, PrimalOp::Transpose { dim0: 1, dim1: 2 }, &[28]));
    primal.ops.push(op(30, pt("rope"), &[29, 9, 10])); // k_rope
    // V path (no norm)
    primal.ops.push(op(31, PrimalOp::Matmul, &[20, 5])); // v_proj
    primal.ops.push(op(32, pt("reshape"), &[31]));
    primal.ops.push(op(33, PrimalOp::Transpose { dim0: 1, dim1: 2 }, &[32]));
    // SDPA (unpacked or packed)
    if packed {
        primal.ops.push(op(34, PrimalOp::ScaledDotProductAttentionPacked, &[25, 30, 33, 11]));
    } else {
        primal.ops.push(op(34, PrimalOp::ScaledDotProductAttention { causal: true }, &[25, 30, 33]));
    }
    // Output projection + residual add
    primal.ops.push(op(35, PrimalOp::Transpose { dim0: 1, dim1: 2 }, &[34]));
    primal.ops.push(op(36, pt("reshape"), &[35]));
    primal.ops.push(op(37, PrimalOp::Matmul, &[36, 8])); // wo_out
    primal.ops.push(op(38, PrimalOp::Add, &[1, 37])); // residual

    // Backward
    let mut adjoint = empty_list();
    adjoint.ops.push(op(100, pt("dloss"), &[])); // grad of 38 (f32)
    // d_wo_out -> d36 (bf16), dW_o (f32)
    adjoint.ops.push(op(101, PrimalOp::Transpose { dim0: 0, dim1: 1 }, &[8]));
    adjoint.ops.push(op(102, PrimalOp::Matmul, &[100, 101])); // d36 raw
    adjoint.ops.push(op(103, pt("reduce_to_shape"), &[102, 36])); // d36 (bf16!)
    adjoint.ops.push(op(104, PrimalOp::Transpose { dim0: 0, dim1: 1 }, &[36]));
    adjoint.ops.push(op(105, PrimalOp::Matmul, &[104, 100])); // dW_o (f32)
    // Back through reshape/transpose into attention backward
    adjoint.ops.push(op(106, pt("reshape"), &[103]));
    adjoint.ops.push(op(107, PrimalOp::Transpose { dim0: 1, dim1: 2 }, &[106])); // dO (bf16)
    if packed {
        adjoint.ops.push(op(108, PrimalOp::FlashAttentionBackwardExtractPacked { component: 0 }, &[107, 25, 30, 33, 34, 11])); // dq_rope
        adjoint.ops.push(op(109, PrimalOp::FlashAttentionBackwardExtractPacked { component: 1 }, &[107, 25, 30, 33, 34, 11])); // dk_rope
        adjoint.ops.push(op(110, PrimalOp::FlashAttentionBackwardExtractPacked { component: 2 }, &[107, 25, 30, 33, 34, 11])); // dv_t
    } else {
        adjoint.ops.push(op(108, PrimalOp::FlashAttentionBackwardExtract { component: 0, causal: true }, &[107, 25, 30, 33, 34]));
        adjoint.ops.push(op(109, PrimalOp::FlashAttentionBackwardExtract { component: 1, causal: true }, &[107, 25, 30, 33, 34]));
        adjoint.ops.push(op(110, PrimalOp::FlashAttentionBackwardExtract { component: 2, causal: true }, &[107, 25, 30, 33, 34]));
    }
    // RoPE backward -> transpose -> QK-Norm backward (f32!) -> reshape -> W_q / W_k dgrad & wgrad
    adjoint.ops.push(op(111, pt("rope_backward"), &[108, 9, 10]));
    adjoint.ops.push(op(112, PrimalOp::Transpose { dim0: 1, dim1: 2 }, &[111])); // dq_norm
    adjoint.ops.push(op(113, pt("rmsnorm_dx_backward:1e-6"), &[112, 22, 6])); // dq_view (must read f32!)
    adjoint.ops.push(op(114, pt("rmsnorm_dgamma_backward:1e-6"), &[112, 22, 6])); // dq_gamma
    adjoint.ops.push(op(115, pt("reshape"), &[113])); // dq_proj
    adjoint.ops.push(op(116, PrimalOp::Transpose { dim0: 0, dim1: 1 }, &[3]));
    adjoint.ops.push(op(117, PrimalOp::Matmul, &[115, 116])); // dn_q (f32)
    adjoint.ops.push(op(118, PrimalOp::Transpose { dim0: 0, dim1: 1 }, &[20]));
    adjoint.ops.push(op(119, PrimalOp::Matmul, &[118, 115])); // dW_q (f32)

    adjoint.ops.push(op(121, pt("rope_backward"), &[109, 9, 10]));
    adjoint.ops.push(op(122, PrimalOp::Transpose { dim0: 1, dim1: 2 }, &[121])); // dk_norm
    adjoint.ops.push(op(123, pt("rmsnorm_dx_backward:1e-6"), &[122, 27, 7])); // dk_view (must read f32!)
    adjoint.ops.push(op(124, pt("rmsnorm_dgamma_backward:1e-6"), &[122, 27, 7])); // dk_gamma
    adjoint.ops.push(op(125, pt("reshape"), &[123])); // dk_proj
    adjoint.ops.push(op(126, PrimalOp::Transpose { dim0: 0, dim1: 1 }, &[4]));
    adjoint.ops.push(op(127, pt("matmul_acc"), &[125, 126, 117])); // dn_qk (f32)
    adjoint.ops.push(op(128, PrimalOp::Matmul, &[118, 125])); // dW_k (f32)

    // V backward (bf16 straight into GEMMs)
    adjoint.ops.push(op(131, PrimalOp::Transpose { dim0: 1, dim1: 2 }, &[110]));
    adjoint.ops.push(op(132, pt("reshape"), &[131])); // dv_proj (bf16)
    adjoint.ops.push(op(133, PrimalOp::Transpose { dim0: 0, dim1: 1 }, &[5]));
    adjoint.ops.push(op(134, pt("matmul_acc"), &[132, 133, 127])); // dn (f32)
    adjoint.ops.push(op(135, PrimalOp::Matmul, &[118, 132])); // dW_v (f32)

    // Pre-attention RMSNorm backward
    adjoint.ops.push(op(140, pt("rmsnorm_dx_backward:1e-6"), &[134, 1, 2]));
    adjoint.ops.push(op(141, pt("rmsnorm_dgamma_backward:1e-6"), &[134, 1, 2]));

    (primal, adjoint)
}

#[test]
fn qknorm_unpacked_and_packed_attention_plan_bf16_with_f32_norm_backward() {
    for packed in [false, true] {
        let (primal, adjoint) = qknorm_attention_graph(packed);
        let got = plan_with_params(&primal, &adjoint, &HashMap::new(), &[], &HashSet::new(), true)
            .unwrap_or_else(|e| panic!("packed={packed}: {e}"));
        assert_eq!(got.attention, 1, "packed={packed}: exactly 1 attention block");
        assert_eq!(got.slices, 0);

        // Pre-norm, QK-Norm outputs, RoPE outputs, V proj, SDPA out, Wo out all BF16:
        for v in [20, 23, 25, 28, 30, 31, 34, 37] {
            assert!(got.bf16.contains(&v), "packed={packed}: VarId {v} must be bf16");
        }
        // Q/K projections stay F32 in plan.out (read bf16 n, feed f32 rmsnorm_backward):
        assert_eq!(got.out.get(&21), Some(&Storage::F32), "q_proj -> F32 in plan.out");
        assert_eq!(got.out.get(&26), Some(&Storage::F32), "k_proj -> F32 in plan.out");
        assert!(!got.bf16.contains(&21) && !got.bf16.contains(&26));
        // RoPE backwards before QK-Norm must write F32 so rmsnorm_dx/dgamma_backward read F32:
        assert_eq!(got.out.get(&111), Some(&Storage::F32), "dq rope_backward -> F32");
        assert_eq!(got.out.get(&121), Some(&Storage::F32), "dk rope_backward -> F32");
        // Attention backward extracts (dQ, dK, dV) are BF16:
        for v in [108, 109, 110] {
            assert!(got.bf16.contains(&v), "packed={packed}: bwd extract {v} must be bf16");
        }
        // `seg_ids` (11) is NEVER marked bf16:
        assert!(!got.bf16.contains(&11));

        // Compose with bf16 parameter storage (`bf16-split` / `bf16-sr`) + MXFP8 projection GEMMs:
        let names = ["attn_gamma", "wq", "wk", "wv", "q_gamma", "k_gamma", "wo"];
        let selected = select_bf16_params(&primal, &adjoint, &|s| names.iter().position(|&n| n == s));
        let sel_indices: Vec<usize> = selected.iter().map(|&(_, i)| i).collect();
        assert_eq!(sel_indices, vec![1, 2, 3, 6], "only W_q, W_k, W_v, W_o qualify (gammas stay f32)");
        let pset: HashSet<VarId> = selected.iter().map(|&(v, _)| v).collect();
        let with_p = plan_with_params(&primal, &adjoint, &HashMap::new(), &[], &pset, true)
            .unwrap_or_else(|e| panic!("packed={packed} with bf16 params: {e}"));
        let mx = mx_projection_gemms(&primal, &adjoint, &with_p.out);
        for g in [21, 26, 31, 37, 102, 117, 127, 134] {
            assert!(mx.contains(&g), "packed={packed}: GEMM {g} should be eligible for MXFP8/FP8/NVFP4");
        }
    }
}

#[test]
fn gelu_mlp_slice_plans_in_default_and_full_bf16_modes() {
    let mut primal = empty_list();
    primal.ops.push(op(1, pt("h"), &[]));
    primal.ops.push(op(2, PrimalOp::Param("ffn_gamma".into()), &[]));
    primal.ops.push(op(3, PrimalOp::Param("w_up".into()), &[]));
    primal.ops.push(op(4, PrimalOp::Param("w_down".into()), &[]));
    primal.ops.push(op(10, PrimalOp::RMSNorm { eps: NormEps::Const(1e-6) }, &[1, 2]));
    primal.ops.push(op(11, PrimalOp::Matmul, &[10, 3])); // a = n @ W_up
    primal.ops.push(op(12, PrimalOp::Gelu, &[11])); // p = gelu(a)
    primal.ops.push(op(13, PrimalOp::Matmul, &[12, 4])); // d = p @ W_down
    primal.ops.push(op(14, PrimalOp::Add, &[1, 13])); // residual

    let mut adjoint = empty_list();
    adjoint.ops.push(op(50, pt("dloss"), &[]));
    adjoint.ops.push(op(51, PrimalOp::Transpose { dim0: 0, dim1: 1 }, &[4]));
    adjoint.ops.push(op(52, PrimalOp::Matmul, &[50, 51])); // dp raw
    adjoint.ops.push(op(53, pt("reduce_to_shape"), &[52, 12]));
    adjoint.ops.push(op(54, pt("gelu_backward"), &[53, 11])); // da
    adjoint.ops.push(op(55, PrimalOp::Transpose { dim0: 0, dim1: 1 }, &[3]));
    adjoint.ops.push(op(56, PrimalOp::Matmul, &[54, 55])); // dn (f32)
    adjoint.ops.push(op(57, pt("rmsnorm_dx_backward:1e-6"), &[56, 1, 2]));

    // Default mode (`gelu_bf16 = false`): slice admitted, norm BF16, GEMMs in plan.out + MXFP8, gelu stays F32.
    let def = plan_with_params(&primal, &adjoint, &HashMap::new(), &[], &HashSet::new(), true)
        .expect("default GELU MLP plan");
    assert_eq!(def.slices, 1);
    assert_eq!(def.out.get(&10), Some(&Storage::Bf16));
    assert_eq!(def.out.get(&11), Some(&Storage::F32));
    assert_eq!(def.out.get(&13), Some(&Storage::F32));
    assert!(!def.bf16.contains(&12) && !def.bf16.contains(&54));
    let mx = mx_projection_gemms(&primal, &adjoint, &def.out);
    assert!(mx.contains(&11) && mx.contains(&13), "W_up and W_down are MXFP8-eligible");

    // Full BF16 GELU mode (`gelu_bf16 = true`): a, p, d, dp, da all BF16!
    let full = plan_with_options(
        &primal,
        &adjoint,
        &HashMap::new(),
        &[],
        &HashSet::new(),
        StoragePlanOptions {
            rope_grad_bf16: true,
            dropout_bf16: false,
            gelu_bf16: true,
        },
    )
    .expect("full BF16 GELU MLP plan");
    assert_eq!(full.slices, 1);
    for v in [10, 11, 12, 13, 52, 53, 54] {
        assert_eq!(full.out.get(&v), Some(&Storage::Bf16), "full gelu_bf16: VarId {v}");
    }
    assert_eq!(full.out.get(&56), Some(&Storage::F32), "norm gradient stays f32");
}

#[test]
fn bf16_dropout_option_plans_bf16_through_dropout_and_backward() {
    let mut primal = empty_list();
    primal.ops.push(op(1, pt("h"), &[]));
    primal.ops.push(op(2, PrimalOp::Param("g".into()), &[]));
    primal.ops.push(op(3, PrimalOp::Param("w_gate".into()), &[]));
    primal.ops.push(op(4, PrimalOp::Param("w_up".into()), &[]));
    primal.ops.push(op(5, PrimalOp::Param("w_down".into()), &[]));
    primal.ops.push(op(10, PrimalOp::RMSNorm { eps: NormEps::Const(1e-6) }, &[1, 2]));
    primal.ops.push(op(11, PrimalOp::Matmul, &[10, 3]));
    primal.ops.push(op(12, PrimalOp::Silu, &[11]));
    primal.ops.push(op(13, PrimalOp::Matmul, &[10, 4]));
    primal.ops.push(op(14, PrimalOp::Mul, &[12, 13]));
    primal.ops.push(op(15, PrimalOp::Matmul, &[14, 5])); // d
    primal.ops.push(op(16, PrimalOp::DropoutMask { p: 0.1 }, &[15]));
    primal.ops.push(op(17, PrimalOp::Dropout { p: 0.1 }, &[15, 16]));
    primal.ops.push(op(18, PrimalOp::Add, &[1, 17]));

    let mut adjoint = empty_list();
    adjoint.ops.push(op(50, pt("dloss"), &[])); // f32 residual grad
    adjoint.ops.push(op(51, pt("dropout_backward:0.1"), &[50, 16]));

    // With dropout_bf16 = false: d (15) stays F32, Dropout (17) is not bf16.
    let off = plan_with_options(
        &primal,
        &adjoint,
        &HashMap::new(),
        &[],
        &HashSet::new(),
        StoragePlanOptions { rope_grad_bf16: true, dropout_bf16: false, gelu_bf16: false },
    )
    .expect("dropout_bf16=false");
    assert_eq!(off.out.get(&15), Some(&Storage::F32));
    assert!(!off.bf16.contains(&17));

    // With dropout_bf16 = true: d (15) and Dropout (17) are BF16, residual add (18) reads mixed -> F32!
    let on = plan_with_options(
        &primal,
        &adjoint,
        &HashMap::new(),
        &[],
        &HashSet::new(),
        StoragePlanOptions { rope_grad_bf16: true, dropout_bf16: true, gelu_bf16: false },
    )
    .expect("dropout_bf16=true");
    assert_eq!(on.out.get(&15), Some(&Storage::Bf16));
    assert_eq!(on.out.get(&16), Some(&Storage::Bf16), "DropoutMask launches key_dt with out_dtype=BF16");
    assert!(!on.bf16.contains(&16), "u32 key itself is not a bf16 float tensor");
    assert_eq!(on.out.get(&17), Some(&Storage::Bf16));
    assert_eq!(on.out.get(&18), Some(&Storage::F32), "residual stream stays f32");
}

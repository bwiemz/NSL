//! Operand sizes that no NSL program can get wrong by itself: the backward ops
//! the compiler calls, and `batch_norm`, which no builtin reaches. Each read as
//! far as another operand's shape said, past the end of a short one.
//!
//! The refusal is a process exit (`fatal::die`), so each case runs in a child:
//! this test binary re-executed with the case's name in the environment, the
//! pattern `mixed_dtype_refusal.rs` uses.

use nsl_abi::wire::dtype::{DTYPE_F32, DTYPE_I32};
use nsl_runtime::fatal::{NSL_EXIT_SHAPE_MISMATCH, NSL_EXIT_UNSUPPORTED_DTYPE};
use nsl_runtime::list::{nsl_list_new, nsl_list_push};
use nsl_runtime::tensor::ad_ops::{
    nsl_embedding_backward, nsl_embedding_backward_accum, nsl_tensor_batchnorm,
};
use nsl_runtime::tensor::{
    nsl_rmsnorm_backward_fused, nsl_rmsnorm_dgamma_backward, nsl_rmsnorm_dx_backward,
    nsl_rmsnorm_dx_backward_add, nsl_tensor_from_static, nsl_tensor_full_dtype, nsl_tensor_layernorm,
    nsl_tensor_rmsnorm,
};

fn list_of(values: &[i64]) -> i64 {
    let list = nsl_list_new();
    for &v in values {
        nsl_list_push(list, v);
    }
    list
}

/// A new f32 tensor of ones.
fn f32s(shape: &[i64]) -> i64 {
    nsl_tensor_full_dtype(list_of(shape), 1.0, i64::from(DTYPE_F32))
}

/// An i32 tensor of zeros, as ids are.
fn i32s(shape: &[i64]) -> i64 {
    let len = shape.iter().product::<i64>() as usize;
    let data = Box::leak(vec![0i32; len].into_boxed_slice()).as_mut_ptr();
    nsl_tensor_from_static(data as i64, list_of(shape), i64::from(DTYPE_I32))
}

/// Every operand of the size its op asks for.
#[test]
fn operands_of_the_right_size_are_accepted() {
    nsl_tensor_batchnorm(f32s(&[3, 4]), f32s(&[4]), f32s(&[4]), 1e-5, 1);
    let (dy, x, gamma) = (f32s(&[3, 6]), f32s(&[3, 6]), f32s(&[6]));
    nsl_rmsnorm_dx_backward(dy, x, gamma, 1e-5);
    nsl_rmsnorm_dx_backward_add(dy, x, gamma, f32s(&[3, 6]), 1e-5);
    nsl_rmsnorm_dgamma_backward(dy, x, gamma, 1e-5);
    nsl_rmsnorm_backward_fused(dy, x, gamma, 0, 1e-5);
    let (grad, ids) = (f32s(&[3, 4]), i32s(&[3]));
    nsl_embedding_backward(grad, ids, f32s(&[5, 4]));
    nsl_embedding_backward_accum(f32s(&[5, 4]), grad, ids, 1.0);
    // Rows of width 0 divided by it to count them.
    nsl_tensor_rmsnorm(f32s(&[2, 0]), f32s(&[0]), 1e-5);
    nsl_tensor_layernorm(f32s(&[2, 0]), f32s(&[0]), f32s(&[0]), 1e-5);
}

/// The call of one case, which the runtime must not return from.
fn call(case: &str) {
    let (op, wrong) = case.split_once(':').expect("op:operand");
    match op {
        "batch_norm" => {
            let mut x = f32s(&[3, 4]);
            let (mut gamma, mut beta) = (f32s(&[4]), f32s(&[4]));
            match wrong {
                "rank" => x = f32s(&[4]),
                "weight" => gamma = f32s(&[2]),
                "bias" => beta = f32s(&[5]),
                "ids" => x = i32s(&[3, 4]),
                _ => unreachable!(),
            }
            nsl_tensor_batchnorm(x, gamma, beta, 1e-5, 1);
        }
        "dx" | "dx_add" | "dgamma" | "fused" => {
            let (mut dy, x, mut gamma) = (f32s(&[3, 6]), f32s(&[3, 6]), f32s(&[6]));
            match wrong {
                "gradient" => dy = f32s(&[2, 6]),
                "weight" => gamma = f32s(&[2]),
                _ => unreachable!(),
            }
            match op {
                "dx" => nsl_rmsnorm_dx_backward(dy, x, gamma, 1e-5),
                "dx_add" => nsl_rmsnorm_dx_backward_add(dy, x, gamma, f32s(&[3, 6]), 1e-5),
                "dgamma" => nsl_rmsnorm_dgamma_backward(dy, x, gamma, 1e-5),
                _ => nsl_rmsnorm_backward_fused(dy, x, gamma, 0, 1e-5),
            };
        }
        "embedding" | "embedding_accum" => {
            // Two rows of gradient for three ids.
            let (grad, ids, table) = (f32s(&[2, 4]), i32s(&[3]), f32s(&[5, 4]));
            if op == "embedding" {
                nsl_embedding_backward(grad, ids, table);
            } else {
                nsl_embedding_backward_accum(table, grad, ids, 1.0);
            }
        }
        "rmsnorm" => {
            nsl_tensor_rmsnorm(f32s(&[]), f32s(&[1]), 1e-5);
        }
        _ => unreachable!(),
    }
}

const CASE: &str = "OPERAND_SIZE_TEST_CASE";

/// Returns at once unless the parent named a case; else must EXIT inside it.
#[test]
fn zz_operand_size_child() {
    let Ok(case) = std::env::var(CASE) else {
        return;
    };
    call(&case);
    println!("NOT-REFUSED {case}");
}

/// Run `case` in a fresh process; require `code` and `message`.
fn assert_refused(case: &str, code: i32, message: &str) {
    let exe = std::env::current_exe().expect("test binary path");
    let out = std::process::Command::new(exe)
        .args(["operand_size_refusal::zz_operand_size_child", "--exact", "--nocapture", "--test-threads=1"])
        .env(CASE, case)
        .env("RUST_BACKTRACE", "0")
        .output()
        .expect("re-exec the test binary");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let ctx = format!("--- child stdout ---\n{stdout}\n--- child stderr ---\n{stderr}");
    assert!(!stdout.contains("NOT-REFUSED"), "{case} was not refused.\n{ctx}");
    assert_eq!(out.status.code(), Some(code), "{case}\n{ctx}");
    assert!(stderr.contains(message), "{case}: expected `{message}`.\n{ctx}");
}

#[test]
fn batch_norm_refuses_operands_it_would_misread() {
    let shape = NSL_EXIT_SHAPE_MISMATCH;
    assert_refused("batch_norm:rank", shape, "batch_norm needs an input of at least 2 dimensions");
    assert_refused("batch_norm:weight", shape, "the weight has shape [2], but the input needs 4");
    assert_refused("batch_norm:bias", shape, "the bias has shape [5], but the input needs 4");
    assert_refused(
        "batch_norm:ids",
        NSL_EXIT_UNSUPPORTED_DTYPE,
        "batch_norm needs a float tensor, but its input is i32",
    );
}

#[test]
fn a_norm_of_a_scalar_is_refused() {
    assert_refused(
        "rmsnorm:rank",
        NSL_EXIT_SHAPE_MISMATCH,
        "rmsnorm needs an input of at least 1 dimension",
    );
}

#[test]
fn the_rmsnorm_backward_ops_refuse_a_short_weight_or_gradient() {
    for op in ["dx", "dx_add", "dgamma", "fused"] {
        assert_refused(
            &format!("{op}:weight"),
            NSL_EXIT_SHAPE_MISMATCH,
            "rmsnorm backward shape mismatch -- the weight has shape [2]",
        );
        assert_refused(
            &format!("{op}:gradient"),
            NSL_EXIT_SHAPE_MISMATCH,
            "the gradient has 12 elements but the input has 18",
        );
    }
}

#[test]
fn the_embedding_backward_ops_refuse_a_short_gradient() {
    for (case, op) in [
        ("embedding:gradient", "nsl_embedding_backward"),
        ("embedding_accum:gradient", "nsl_embedding_backward_accum"),
    ] {
        assert_refused(
            case,
            NSL_EXIT_SHAPE_MISMATCH,
            &format!("{op}: the gradient has 8 elements, not a row of 4 for each of the 3 ids"),
        );
    }
}

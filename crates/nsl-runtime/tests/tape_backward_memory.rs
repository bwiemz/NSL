#![cfg(feature = "test-hooks")]

//! What the tape backward holds at its peak, in tensor bytes: a gradient goes
//! once the op that produced its value has passed it on, and a part of the
//! graph that leads to no requested tensor gets none at all.
//!
//! One test function: the byte counters are process-wide, and a second test
//! would run on its own thread and move them under this one.

use std::sync::atomic::Ordering;

use nsl_runtime::autodiff::{nsl_tape_backward, nsl_tape_start, nsl_tape_stop};
use nsl_runtime::list::{nsl_list_free, nsl_list_get, nsl_list_new, nsl_list_push};
use nsl_runtime::memory::peak::{CURRENT_BYTES, PEAK_BYTES};
use nsl_runtime::tensor::*;

const MIB: usize = 1 << 20;

fn list(items: &[i64]) -> i64 {
    let l = nsl_list_new();
    for &item in items {
        nsl_list_push(l, item);
    }
    l
}

/// An f32 tensor of ones.
fn ones(rows: i64, cols: i64) -> i64 {
    let data = vec![1.0f32; (rows * cols) as usize];
    test_build_tensor_2d_f32(rows as usize, cols as usize, &data)
}

/// Run `forward` under a tape that asks for `param`'s gradient, and return how
/// many bytes above its starting point the backward reached.
fn backward_growth(param: i64, forward: impl FnOnce() -> i64) -> usize {
    let params = list(&[param]);
    nsl_tape_start(params);
    let loss = forward();
    let before = CURRENT_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(before, Ordering::SeqCst);
    let grads = nsl_tape_backward(loss, params);
    let growth = PEAK_BYTES.load(Ordering::SeqCst) - before;
    let grad = nsl_list_get(grads, 0);
    assert!(test_read_tensor_f32(grad).iter().all(|&g| g != 0.0));
    nsl_tensor_free(grad);
    nsl_list_free(grads);
    nsl_tape_stop();
    nsl_list_free(params);
    growth
}

#[test]
fn backward_holds_only_the_gradients_it_still_needs() {
    // A chain of 64 values of 1 MiB each. Their gradients are read one at a
    // time, so kept until the end they would be 64 MiB.
    let p = ones(512, 512);
    let growth = backward_growth(p, || {
        let mut h = p;
        for _ in 0..64 {
            let next = nsl_tensor_neg(h);
            if h != p {
                nsl_tensor_free(h);
            }
            h = next;
        }
        nsl_tensor_sum(h)
    });
    assert!(growth < 8 * MIB, "a 64-op chain grew backward by {growth} bytes");

    // A branch of constants: its matmul's two gradients are 1 MiB each.
    let x = ones(512, 512);
    let w = ones(512, 512);
    let p = ones(4, 4);
    let growth = backward_growth(p, || {
        let constants = nsl_tensor_sum(nsl_tensor_matmul(x, w, 0));
        nsl_tensor_add(nsl_tensor_sum(p), constants, 0)
    });
    assert!(growth < MIB / 4, "a branch of constants grew backward by {growth} bytes");
}

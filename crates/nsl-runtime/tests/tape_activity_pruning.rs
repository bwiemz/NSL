#![cfg(feature = "test-hooks")]

//! The tape backward computes only the gradients on a path to a requested
//! tensor. A dependency it missed would not crash: the parameter would
//! silently get zero. So each graph here is differentiated for every subset of
//! its leaves, and each gradient must have the bits it has when all of them
//! are asked for, which is when nothing is left out.

use nsl_runtime::autodiff::{nsl_tape_backward, nsl_tape_start, nsl_tape_stop};
use nsl_runtime::list::{nsl_list_free, nsl_list_get, nsl_list_new, nsl_list_push};
use nsl_runtime::sampling::nsl_tensor_cumsum;
use nsl_runtime::tensor::precision_cast::nsl_tensor_to_dtype;
use nsl_runtime::tensor::*;

fn list(items: &[i64]) -> i64 {
    let l = nsl_list_new();
    for &item in items {
        nsl_list_push(l, item);
    }
    l
}

/// An f32 tensor of `shape` with distinct values of both signs and of very
/// different sizes, so a sum taken in another order would show.
fn leaf(shape: &[i64], seed: usize) -> i64 {
    let len = shape.iter().product::<i64>() as usize;
    let data: Vec<f32> = (0..len)
        .map(|i| {
            let k = ((i + 1) * 7919 + seed * 104_729) % 2003;
            (k as f32 - 1001.0) / if (i + seed).is_multiple_of(7) { 97.0 } else { 9973.0 }
        })
        .collect();
    let flat = test_build_tensor_2d_f32(1, len, &data);
    let out = nsl_tensor_reshape(flat, list(shape));
    let contiguous = nsl_tensor_clone(out);
    nsl_tensor_free(out);
    nsl_tensor_free(flat);
    contiguous
}

/// The elements of an f32 tensor in logical order, as bit patterns.
fn bits(t: i64) -> Vec<u32> {
    let row_major = nsl_tensor_contiguous(t);
    let values = test_read_tensor_f32(row_major).iter().map(|v| v.to_bits()).collect();
    nsl_tensor_free(row_major);
    values
}

/// One forward and backward of `forward`, the gradients asked for `targets`.
/// The leaves are cloned first, so that a forward that writes into one of
/// them finds the same values every time.
fn gradients(leaves: &[i64], targets: &[usize], forward: &dyn Fn(&[i64]) -> i64) -> Vec<Vec<u32>> {
    let fresh: Vec<i64> = leaves.iter().map(|&l| nsl_tensor_clone(l)).collect();
    let params = list(&targets.iter().map(|&i| fresh[i]).collect::<Vec<_>>());
    nsl_tape_start(params);
    let loss = forward(&fresh);
    let grads = nsl_tape_backward(loss, params);
    let out = (0..targets.len())
        .map(|i| {
            let g = nsl_list_get(grads, i as i64);
            let values = bits(g);
            nsl_tensor_free(g);
            values
        })
        .collect();
    nsl_list_free(grads);
    nsl_tape_stop();
    nsl_list_free(params);
    out
}

/// Differentiate for every non-empty subset of the leaves and hold each
/// gradient to the one of the run that asks for all of them. Returns that
/// run's gradients.
fn check_every_subset(leaves: &[i64], forward: &dyn Fn(&[i64]) -> i64) -> Vec<Vec<u32>> {
    let all: Vec<usize> = (0..leaves.len()).collect();
    let full = gradients(leaves, &all, forward);
    for subset in 1..(1u32 << leaves.len()) {
        let targets: Vec<usize> = all.iter().copied().filter(|&i| subset & (1 << i) != 0).collect();
        let got = gradients(leaves, &targets, forward);
        for (&i, grad) in targets.iter().zip(&got) {
            assert!(
                *grad == full[i],
                "gradient of leaf {i} differs when only {targets:?} are asked for:\n{:?}\nall asked for:\n{:?}",
                floats(grad),
                floats(&full[i]),
            );
        }
    }
    full
}

fn floats(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|&b| f32::from_bits(b)).collect()
}

fn assert_reached(grads: &[Vec<u32>]) {
    for (i, g) in grads.iter().enumerate() {
        assert!(
            floats(g).iter().any(|&v| v != 0.0),
            "leaf {i} is connected to the loss but its gradient is all zero"
        );
    }
}

#[test]
fn matmul_bias_mask_and_target() {
    // x, w1, b1, mask, w2, target
    let leaves = [
        leaf(&[8, 6], 1),
        leaf(&[6, 5], 2),
        leaf(&[5], 3),
        leaf(&[8, 5], 4),
        leaf(&[5, 4], 5),
        leaf(&[8, 4], 6),
    ];
    let full = check_every_subset(&leaves, &|l| {
        let [x, w1, b1, mask, w2, target] = l[..] else { unreachable!() };
        let h = nsl_tensor_bias_add(nsl_tensor_matmul(x, w1, 0), b1);
        let h = nsl_tensor_relu(nsl_tensor_mul(h, mask, 0));
        let y = nsl_tensor_matmul(h, w2, 0);
        let d = nsl_tensor_sub(y, target, 0);
        nsl_tensor_mean(nsl_tensor_mul(d, d, 0))
    });
    assert_reached(&full);
}

#[test]
fn broadcast_binary_ops_and_a_branch_of_constants() {
    // a [3, 4], b [4] (broadcast), c [1] (broadcast), d [3, 4] (constant in most subsets)
    let leaves = [leaf(&[3, 4], 7), leaf(&[4], 8), leaf(&[1], 9), leaf(&[3, 4], 10)];
    let full = check_every_subset(&leaves, &|l| {
        let [a, b, c, d] = l[..] else { unreachable!() };
        // Nothing below depends on `a`, `b` or `c`.
        let side = nsl_tensor_exp(nsl_tensor_mul_scalar(d, 0.5, 0));
        let sum = nsl_tensor_add(a, b, 0);
        let diff = nsl_tensor_sub(sum, c, 0);
        let prod = nsl_tensor_mul(diff, b, 0);
        let quot = nsl_tensor_div(prod, side, 0);
        let quot = nsl_tensor_div(quot, nsl_tensor_add_scalar(nsl_tensor_mul(c, c, 0), 2.0, 0), 0);
        let out = nsl_tensor_sub(side, nsl_tensor_neg(quot), 0);
        nsl_tensor_sum(out)
    });
    assert_reached(&full);
}

#[test]
fn views_slices_and_the_same_tensor_twice() {
    // w [4, 4], c [2, 4]
    let leaves = [leaf(&[4, 4], 11), leaf(&[2, 4], 12)];
    let full = check_every_subset(&leaves, &|l| {
        let [w, c] = l[..] else { unreachable!() };
        let wt = nsl_tensor_transpose(w, 0, 1);
        let r = nsl_tensor_reshape(wt, list(&[2, 8]));
        let head = nsl_tensor_slice(r, 1, 0, 4);
        let row = nsl_tensor_select(r, 0, 1);
        let row = nsl_tensor_unsqueeze(row, 0);
        let row = nsl_tensor_slice(row, 1, 2, 6);
        // `c` twice in one cat, `head` twice in one op.
        let cat = nsl_tensor_cat(list(&[head, c, row, c]), 0);
        let stack = nsl_tensor_stack(list(&[head, c, head]), 0);
        let picked = nsl_tensor_select(stack, 0, 2);
        let expanded = nsl_tensor_expand(nsl_tensor_reshape(c, list(&[2, 1, 4])), list(&[2, 3, 4]));
        let total = nsl_tensor_add(
            nsl_tensor_sum(nsl_tensor_mul(cat, cat, 0)),
            nsl_tensor_sum(nsl_tensor_mul(picked, picked, 0)),
            0,
        );
        let reduced = nsl_tensor_sum_dim(expanded, 1, 0);
        let reduced = nsl_tensor_mean_dim(reduced, -1, 1);
        nsl_tensor_add(total, nsl_tensor_sum(nsl_tensor_mul(reduced, reduced, 0)), 0)
    });
    assert_reached(&full);
}

#[test]
fn tied_weights_and_matmul_of_a_value_with_itself() {
    // x [5, 4], w [4, 4]
    let leaves = [leaf(&[5, 4], 13), leaf(&[4, 4], 14)];
    let full = check_every_subset(&leaves, &|l| {
        let [x, w] = l[..] else { unreachable!() };
        let h = nsl_tensor_matmul(x, w, 0);
        let back = nsl_tensor_matmul(h, nsl_tensor_transpose(w, -2, -1), 0);
        let gram = nsl_tensor_matmul(w, w, 0);
        let squared = nsl_tensor_mul(back, back, 0);
        let loss = nsl_tensor_add(nsl_tensor_sum(squared), nsl_tensor_sum(gram), 0);
        nsl_tensor_add(loss, nsl_tensor_sum(nsl_tensor_clone_traced(h)), 0)
    });
    assert_reached(&full);
}

#[test]
fn batched_matmul_against_one_weight() {
    // x [3, 5, 4], w [4, 2]
    let leaves = [leaf(&[3, 5, 4], 15), leaf(&[4, 2], 16)];
    let full = check_every_subset(&leaves, &|l| {
        let [x, w] = l[..] else { unreachable!() };
        let y = nsl_tensor_matmul(x, w, 0);
        nsl_tensor_sum(nsl_tensor_mul(y, y, 0))
    });
    assert_reached(&full);
}

#[test]
fn cumsum_and_where_with_constant_branches() {
    // x [3, 4], y [3, 4], fill [1] (read at every position by its `where`)
    let leaves = [leaf(&[3, 4], 37), leaf(&[3, 4], 38), leaf(&[1], 39)];
    let ones_and_zeros = |step: usize| {
        let data: Vec<f32> = (0..12).map(|i| f32::from(u8::from(i % step == 0))).collect();
        test_build_tensor_2d_f32(3, 4, &data)
    };
    let (mask, other) = (ones_and_zeros(2), ones_and_zeros(3));
    let full = check_every_subset(&leaves, &|l| {
        let [x, y, fill] = l[..] else { unreachable!() };
        let along = nsl_tensor_cumsum(x, 1);
        let down = nsl_tensor_cumsum(y, -2);
        let picked = nsl_tensor_where(mask, along, down);
        let filled = nsl_tensor_where(other, fill, picked);
        // Neither branch of this one depends on anything in most subsets.
        let side = nsl_tensor_cumsum(nsl_tensor_where(mask, y, fill), 0);
        nsl_tensor_add(
            nsl_tensor_sum(nsl_tensor_mul(filled, filled, 0)),
            nsl_tensor_sum(nsl_tensor_mul(side, along, 0)),
            0,
        )
    });
    assert_reached(&full);
}

#[test]
fn norms_embedding_and_cast_with_constant_operands() {
    // x [3, 4], gamma [4], beta [4], table [6, 4]
    let leaves = [leaf(&[3, 4], 17), leaf(&[4], 18), leaf(&[4], 19), leaf(&[6, 4], 20)];
    let ids = leaf(&[3], 21);
    for (i, id) in [4.0f32, 1.0, 4.0].iter().enumerate() {
        let flat = nsl_tensor_contiguous(ids);
        nsl_tensor_set(flat, list(&[i as i64]), f64::from(*id));
        nsl_tensor_free(flat);
    }
    let full = check_every_subset(&leaves, &|l| {
        let [x, gamma, beta, table] = l[..] else { unreachable!() };
        let rows = nsl_tensor_embedding_lookup(table, ids);
        let normed = nsl_tensor_layernorm(x, gamma, beta, 1e-5);
        let rms = nsl_tensor_rmsnorm(rows, gamma, 1e-5);
        let kept = nsl_tensor_dropout(rms, 0.0, 1);
        let wide = nsl_tensor_to_dtype(kept, 0);
        let narrow = nsl_tensor_to_dtype(wide, 1);
        let out = nsl_tensor_mul(normed, narrow, 0);
        nsl_tensor_sum(nsl_tensor_tanh_act(out))
    });
    assert_reached(&full);
}

#[test]
fn writes_in_place_into_computed_values_constants_and_a_parameter() {
    // x [3, 3], w [3, 3], c [3, 3]
    let leaves = [leaf(&[3, 3], 22), leaf(&[3, 3], 23), leaf(&[3, 3], 24)];
    let full = check_every_subset(&leaves, &|l| {
        let [x, w, c] = l[..] else { unreachable!() };
        // The matmul saves a copy, so that `w` itself can be written below.
        let h = nsl_tensor_matmul(x, nsl_tensor_clone_traced(w), 0);
        nsl_tensor_set(h, list(&[1, 2]), 7.0);
        let first = 3.0 * f64::from(test_read_tensor_f32(h)[0]);
        nsl_tensor_set_compound(h, list(&[0, 0]), first, 3.0);
        // A write into a value made of constants alone.
        let k = nsl_tensor_matmul(c, c, 0);
        nsl_tensor_set(k, list(&[0, 0]), 1.0);
        // A write into a leaf, after it was used.
        let before = nsl_tensor_sum(nsl_tensor_mul_scalar(w, 2.0, 0));
        nsl_tensor_set(w, list(&[2, 0]), 0.25);
        let after = nsl_tensor_sum(nsl_tensor_mul(w, k, 0));
        let loss = nsl_tensor_add(nsl_tensor_sum(nsl_tensor_mul(h, h, 0)), before, 0);
        nsl_tensor_add(loss, after, 0)
    });
    assert_reached(&full);
}

/// A requested tensor written during the forward is read back under the id it
/// entered with, not the one the write gave it: both the uses before the write
/// and those after it must reach it. (The written element's later uses read
/// the constant, so they send it nothing.)
#[test]
fn a_written_parameter_gets_the_gradient_of_the_value_it_entered_with() {
    let w = leaf(&[2, 2], 34);
    let c = leaf(&[2, 2], 35);
    let d = leaf(&[2, 2], 36);
    let (cv, dv) = (test_read_tensor_f32(c), test_read_tensor_f32(d));
    let grads = gradients(&[w, c, d], &[0], &|l| {
        let [w, c, d] = l[..] else { unreachable!() };
        let before = nsl_tensor_sum(nsl_tensor_mul(w, c, 0));
        // `mul` saved both, so the write goes into a later version.
        let w2 = nsl_tensor_add(w, d, 0);
        let sum = nsl_tensor_sum(w2);
        nsl_tensor_add(before, sum, 0)
    });
    let want: Vec<f32> = cv.iter().map(|&c| c + 1.0).collect();
    assert_eq!(floats(&grads[0]), want);

    let grads = gradients(&[w, c, d], &[0], &|l| {
        let [w, c, d] = l[..] else { unreachable!() };
        let before = nsl_tensor_sum(nsl_tensor_mul_scalar(w, 2.0, 0));
        nsl_tensor_set(w, list(&[0, 0]), 5.0);
        let after = nsl_tensor_sum(nsl_tensor_mul(w, nsl_tensor_add(c, d, 0), 0));
        nsl_tensor_add(before, after, 0)
    });
    let mut want: Vec<f32> = cv.iter().zip(&dv).map(|(&c, &d)| 2.0 + (c + d)).collect();
    want[0] = 2.0;
    assert_eq!(floats(&grads[0]), want);
}

#[test]
fn conv2d_and_maxpool() {
    // images [2, 1, 4, 4], kernel [2, 1, 3, 3], bias [2]
    let leaves = [leaf(&[2, 1, 4, 4], 25), leaf(&[2, 1, 3, 3], 26), leaf(&[2], 27)];
    let full = check_every_subset(&leaves, &|l| {
        let [images, kernel, bias] = l[..] else { unreachable!() };
        let conv = nsl_tensor_conv2d(images, kernel, bias, 1, 1, 1, 1);
        let pooled = nsl_tensor_maxpool2d(conv, 2, 2, 2, 0);
        let unbiased = nsl_tensor_conv2d(images, kernel, 0, 1, 1, 0, 0);
        nsl_tensor_add(
            nsl_tensor_sum(nsl_tensor_mul(pooled, pooled, 0)),
            nsl_tensor_sum(unbiased),
            0,
        )
    });
    assert_reached(&full);
}

#[test]
fn a_computed_value_can_be_asked_for_and_so_can_an_unused_tensor() {
    let x = leaf(&[2, 3], 28);
    let w = leaf(&[3, 2], 29);
    let w2 = leaf(&[2, 2], 30);
    let unused = leaf(&[2], 31);

    let start = list(&[w, w2]);
    nsl_tape_start(start);
    let h = nsl_tensor_matmul(x, w, 0);
    let y = nsl_tensor_matmul(h, w2, 0);
    let loss = nsl_tensor_sum(y);
    // `h` was made under the tape: its gradient must survive the walk, and
    // nothing before it is needed for it.
    let asked = list(&[h, unused]);
    let grads = nsl_tape_backward(loss, asked);
    let dh = floats(&bits(nsl_list_get(grads, 0)));
    let dunused = floats(&bits(nsl_list_get(grads, 1)));
    nsl_tape_stop();

    let rows = test_read_tensor_f32(w2);
    let sums = [rows[0] + rows[1], rows[2] + rows[3]];
    assert_eq!(dh, [sums[0], sums[1], sums[0], sums[1]]);
    assert_eq!(dunused, [0.0, 0.0]);

    // Asked for together with `w`, the matmul that made `h` runs too: `h`'s
    // gradient is read by it and must still be there at the end.
    nsl_tape_start(start);
    let h = nsl_tensor_matmul(x, w, 0);
    let loss = nsl_tensor_sum(nsl_tensor_matmul(h, w2, 0));
    let asked = list(&[h, w]);
    let grads = nsl_tape_backward(loss, asked);
    assert_eq!(floats(&bits(nsl_list_get(grads, 0))), dh);
    assert!(floats(&bits(nsl_list_get(grads, 1))).iter().any(|&g| g != 0.0));
    nsl_tape_stop();
}

#[test]
fn a_loss_that_uses_no_requested_tensor_gives_zeros() {
    let w = leaf(&[2, 2], 32);
    let x = leaf(&[2, 2], 33);
    let grads = gradients(&[w, x], &[0], &|l| {
        let x = l[1];
        nsl_tensor_sum(nsl_tensor_matmul(x, x, 0))
    });
    assert_eq!(floats(&grads[0]), [0.0; 4]);
}

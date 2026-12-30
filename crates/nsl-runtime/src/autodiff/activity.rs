//! Which gradients a backward has to compute, and how long it needs each one.
//!
//! A tape holds every op of the forward, also those on values no requested
//! gradient passes through: the input batch, masks, targets, positions. Their
//! gradients would be computed and then thrown away (for the first layer of a
//! network, a matmul as large as the one the forward did). [`Plan`] finds them
//! before the reverse walk, and tells the walk when the gradient of an
//! intermediate value has been read for the last time.

use std::collections::{HashMap, HashSet};

use super::TapeOp;
use crate::tensor::NslTensor;

/// The key a tensor's gradient is filed under: its tape id, or its pointer
/// when the tape never gave it one.
pub(super) fn tensor_key(ptr: i64) -> i64 {
    let id = NslTensor::from_ptr_ref(ptr).tape_id;
    if id != 0 { id } else { ptr }
}

/// The key the gradient of `op`'s output is filed under. `FlashAttention`
/// records its output by pointer (`assign_ids`), so the tensor is asked: call
/// this before the op's backward frees it.
pub(super) fn out_key(op: &TapeOp) -> i64 {
    match op {
        TapeOp::FlashAttention { out, .. } => tensor_key(*out),
        _ => op.out_id(),
    }
}

pub(super) struct Plan {
    /// The requested keys, and the outputs of every op that has one of these
    /// among its inputs: the values a gradient has to be passed through.
    wanted: HashSet<i64>,
    /// The keys the caller asked for. Their gradients are the result.
    requested: HashSet<i64>,
    /// Per key, how many of the ops still to run read the gradient filed
    /// under it, which are the ops that produced that value.
    readers: HashMap<i64, u32>,
}

impl Plan {
    /// Plan the backward of `ops`, in the order they were recorded, for the
    /// gradients of the values filed under `requested`.
    pub(super) fn new(ops: &[TapeOp], requested: HashSet<i64>) -> Self {
        let mut wanted = requested.clone();
        for op in ops {
            // A value is recorded before it is used, so one pass in recording
            // order reaches everything that depends on a requested one.
            let mut reached = false;
            op.for_each_input_id(|id| reached |= wanted.contains(&id));
            if reached {
                wanted.insert(out_key(op));
            }
        }
        let mut plan = Plan { wanted, requested, readers: HashMap::new() };
        for op in ops {
            if plan.runs(op) {
                *plan.readers.entry(out_key(op)).or_insert(0) += 1;
            }
        }
        plan
    }

    /// Whether a gradient filed under `key` is of any use.
    pub(super) fn wants(&self, key: i64) -> bool {
        self.wanted.contains(&key)
    }

    /// Whether any gradient `op`'s backward could produce is of use.
    pub(super) fn runs(&self, op: &TapeOp) -> bool {
        let mut runs = false;
        op.for_each_input_id(|id| runs |= self.wants(id));
        runs
    }

    /// Whether the op now running is the last to read the gradient filed under
    /// `key` and the caller did not ask for it: `spent` will be true once it
    /// has run.
    pub(super) fn last_read(&self, key: i64) -> bool {
        self.readers.get(&key) == Some(&1) && !self.requested.contains(&key)
    }

    /// Note that an op whose output is filed under `key` has run. True when
    /// its gradient can be freed: no op left reads it and the caller did not
    /// ask for it.
    pub(super) fn spent(&mut self, key: i64) -> bool {
        let Some(left) = self.readers.get_mut(&key) else {
            return false;
        };
        *left -= 1;
        *left == 0 && !self.requested.contains(&key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::TapeShape;

    fn shape() -> TapeShape {
        TapeShape::new()
    }

    fn inputs_of(op: &TapeOp) -> Vec<i64> {
        let mut ids = Vec::new();
        op.for_each_input_id(|id| ids.push(id));
        ids
    }

    /// Every op must name each of its differentiable inputs: one left out is
    /// a parameter that silently gets no gradient.
    #[test]
    fn every_differentiable_input_is_named() {
        // The ops with one input, 1, and nothing else the plan could take for
        // one (`Gather`'s indices are tensor 2).
        macro_rules! unary {
            ($op:ident $(, $field:ident: $value:expr)*) => {
                (TapeOp::$op { a: 1, out: 9 $(, $field: $value)* }, &[1][..])
            };
        }
        let cases: Vec<(TapeOp, &[i64])> = vec![
            (TapeOp::Add { a: 1, b: 2, out: 9, a_shape: shape(), b_shape: shape() }, &[1, 2]),
            (TapeOp::Sub { a: 1, b: 2, out: 9, a_shape: shape(), b_shape: shape() }, &[1, 2]),
            (
                TapeOp::Mul { a: 1, b: 2, out: 9, saved_a: 0, saved_b: 0, a_shape: shape(), b_shape: shape() },
                &[1, 2],
            ),
            (
                TapeOp::Div { a: 1, b: 2, out: 9, saved_a: 0, saved_b: 0, a_shape: shape(), b_shape: shape() },
                &[1, 2],
            ),
            (TapeOp::MatMul { a: 1, b: 2, out: 9, saved_a: 0, saved_b: 0 }, &[1, 2]),
            (
                TapeOp::Fp8MatMul {
                    a: 1, b: 2, out: 9, saved_a: 0, saved_b: 0,
                    scale_a: 1.0, scale_b: 1.0, k_dim: 1, device: 0,
                },
                &[1, 2],
            ),
            (TapeOp::Cat { inputs: vec![1, 2, 3], out: 9, dim: 0, split_sizes: vec![1, 1, 1] }, &[1, 2, 3]),
            (TapeOp::Stack { inputs: vec![1, 2, 3], out: 9, dim: 0 }, &[1, 2, 3]),
            (
                TapeOp::LayerNorm {
                    input: 1, weight: 2, bias: 3, out: 9,
                    saved_input: 0, saved_mean: 0, saved_inv_std: 0, saved_weight: 0,
                },
                &[1, 2, 3],
            ),
            (
                TapeOp::RMSNorm { input: 1, weight: 2, out: 9, saved_input: 0, saved_rms: 0, saved_weight: 0 },
                &[1, 2],
            ),
            (
                TapeOp::Conv2d {
                    input: 1, weight: 2, bias: 3, out: 9, saved_input: 0, saved_weight: 0,
                    stride_h: 1, stride_w: 1, pad_h: 0, pad_w: 0,
                },
                &[1, 2, 3],
            ),
            (TapeOp::BiasAdd { tensor: 1, bias: 2, out: 9 }, &[1, 2]),
            (
                TapeOp::FlashAttention {
                    q: 1, k: 2, v: 3, out: 9, logsumexp: 0, scale: 1.0,
                    batch: 1, heads: 1, seq_len: 1, head_dim: 1, causal: false,
                    saved_q: 0, saved_k: 0, saved_v: 0,
                },
                &[1, 2, 3],
            ),
            // The indices of a lookup are not differentiable.
            (
                TapeOp::EmbeddingLookup { weight: 1, indices: 2, out: 9, saved_weight: 0, saved_indices: 0 },
                &[1],
            ),
            (TapeOp::IndexWrite { a: 1, out: 9, region: vec![(0, 1)], keep: 0.0 }, &[1]),
            // Nor is the condition of a `where`.
            (
                TapeOp::Where { a: 1, b: 2, out: 9, saved_cond: 7, a_shape: shape(), b_shape: shape() },
                &[1, 2],
            ),
            // The partial derivatives are saved values, not inputs. A
            // one-operand op has no `b`.
            (
                TapeOp::Partials { a: 1, b: 2, out: 9, da: 7, db: 8, a_shape: shape(), b_shape: shape() },
                &[1, 2],
            ),
            (
                TapeOp::Partials { a: 1, b: 0, out: 9, da: 7, db: 0, a_shape: shape(), b_shape: shape() },
                &[1],
            ),
            (
                TapeOp::Unsqueeze { input: 1, out: 9, input_shape: shape() },
                &[1],
            ),
            (TapeOp::Expand { input: 1, out: 9, original_shape: shape() }, &[1]),
            unary!(Neg),
            unary!(Cast, src_dtype: 0),
            unary!(MulScalar, scalar: 2.0),
            unary!(DivScalar, scalar: 2.0),
            unary!(AddScalar),
            unary!(Transpose, dim0: 0, dim1: 1),
            unary!(SumReduce, dim: 0, keepdim: false, input_shape: shape()),
            unary!(MeanReduce, dim: 0, keepdim: false, num_elements: 1, input_shape: shape()),
            unary!(ReduceMax, dim: 0, keepdim: false, saved_argmax: vec![], input_shape: shape()),
            unary!(Gather, dim: 0, indices_ptr: 2, input_shape: shape()),
            unary!(Exp, saved_out: 0),
            unary!(Log, saved_a: 0),
            unary!(Sqrt, saved_out: 0),
            unary!(Abs, saved_a: 0),
            unary!(Clamp, saved_a: 0, min_val: 0.0, max_val: 1.0),
            unary!(ReLU, saved_a: 0),
            unary!(GELU, saved_a: 0),
            unary!(SiLU, saved_a: 0),
            unary!(Sin, saved_a: 0),
            unary!(Cos, saved_a: 0),
            unary!(Sigmoid, saved_out: 0),
            unary!(Tanh, saved_out: 0),
            unary!(Softmax, saved_out: 0, dim: 0),
            unary!(LogSoftmax, saved_out: 0, dim: 0),
            unary!(Slice, dim: 0, start: 0, input_shape: shape(), dropped: false),
            unary!(Reshape, input_shape: shape()),
            unary!(Dropout, saved_mask: 0, scale: 1.0),
            unary!(MaxPool2d, saved_argmax: vec![], input_shape: shape(), by_plane: false),
            unary!(RotateHalf),
            unary!(Cumsum, dim: 0),
        ];
        for (op, want) in &cases {
            assert_eq!(inputs_of(op), *want, "{}", op.variant_name());
            assert_eq!(op.out_id(), 9, "{}", op.variant_name());
        }
        let checked: HashSet<&str> = cases.iter().map(|(op, _)| op.variant_name()).collect();
        for (name, _) in crate::autodiff::tape_cert_inventory() {
            assert!(checked.contains(name), "`TapeOp::{name}` has no case here");
        }
    }

    fn neg(a: i64, out: i64) -> TapeOp {
        TapeOp::Neg { a, out }
    }

    fn add(a: i64, b: i64, out: i64) -> TapeOp {
        TapeOp::Add { a, b, out, a_shape: shape(), b_shape: shape() }
    }

    fn plan(ops: &[TapeOp], requested: &[i64]) -> Plan {
        Plan::new(ops, requested.iter().copied().collect())
    }

    #[test]
    fn only_what_depends_on_a_requested_value_is_wanted() {
        // 1 is the parameter, 2 a constant: 3 = -2, 4 = 1 + 3, 5 = -4, 6 = -3.
        let ops = [neg(2, 3), add(1, 3, 4), neg(4, 5), neg(3, 6)];
        let p = plan(&ops, &[1]);
        let wanted: Vec<bool> = (1..=6).map(|k| p.wants(k)).collect();
        assert_eq!(wanted, [true, false, false, true, true, false]);
        let runs: Vec<bool> = ops.iter().map(|op| p.runs(op)).collect();
        assert_eq!(runs, [false, true, true, false]);
    }

    /// An in-place write gives the tensor a new id, linked to the old one.
    #[test]
    fn a_write_carries_the_dependency_to_the_new_version() {
        let ops = [
            TapeOp::IndexWrite { a: 1, out: 2, region: vec![(0, 1)], keep: 0.0 },
            neg(2, 3),
        ];
        let p = plan(&ops, &[1]);
        assert!(p.wants(2) && p.wants(3));
        assert!(ops.iter().all(|op| p.runs(op)));
    }

    #[test]
    fn a_gradient_is_spent_after_the_op_that_produced_its_value() {
        let ops = [neg(1, 2), add(2, 2, 3)];
        let mut p = plan(&ops, &[1]);
        assert!(p.spent(3));
        assert!(p.spent(2));
        // No op produced the parameter: its gradient stays.
        assert!(!p.spent(1));
    }

    #[test]
    fn a_requested_intermediate_is_never_spent() {
        let ops = [neg(1, 2), neg(2, 3)];
        let mut p = plan(&ops, &[1, 2]);
        assert!(p.spent(3));
        assert!(!p.spent(2));
    }

    /// Two nodes with one output id (a node that relabels a tensor as
    /// itself): the gradient is read by both and freed after the last.
    #[test]
    fn a_value_produced_twice_keeps_its_gradient_for_both_readers() {
        let ops = [neg(1, 2), neg(2, 2), neg(2, 3)];
        let mut p = plan(&ops, &[1]);
        assert!(p.spent(3));
        assert!(!p.spent(2), "the node that produced 2 first has still to read it");
        assert!(p.spent(2));
    }

    #[test]
    fn nothing_is_wanted_when_the_requested_value_is_unused() {
        let ops = [neg(2, 3), neg(3, 4)];
        let p = plan(&ops, &[1]);
        assert!(ops.iter().all(|op| !p.runs(op)));
    }

    #[test]
    fn flash_attention_passes_the_dependency_on_under_its_output_tensors_id() {
        let out = crate::cpu::create_tensor_with_shape_rs_dtype(&[1], 1);
        NslTensor::from_ptr(out).tape_id = 40;
        let ops = [
            TapeOp::FlashAttention {
                q: 1, k: 2, v: 3, out, logsumexp: 0, scale: 1.0,
                batch: 1, heads: 1, seq_len: 1, head_dim: 1, causal: false,
                saved_q: 0, saved_k: 0, saved_v: 0,
            },
            neg(40, 41),
        ];
        assert_eq!(out_key(&ops[0]), 40);
        let p = plan(&ops, &[3]);
        assert!(ops.iter().all(|op| p.runs(op)));
        assert!(p.wants(41));
        crate::tensor::nsl_tensor_free(out);
    }

    /// Only GPU kernel launches record `FlashAttention`, so no CPU program
    /// reaches its arm in the walk; the arm itself runs on the CPU reference.
    #[test]
    fn flash_attention_gradients_do_not_depend_on_which_are_asked_for() {
        let gradients = |asked: &[usize]| -> Vec<Vec<u32>> {
            let tensor = |shape: &[i64], id: i64| {
                let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(shape, 1);
                let t = NslTensor::from_ptr(ptr);
                for i in 0..t.len as usize {
                    let value = ((i as i64 * 7 + id * 5) % 11) as f32 * 0.1 - 0.45;
                    // SAFETY: an f32 tensor of `len` elements, written in range.
                    unsafe { *t.data_f32().add(i) = value };
                }
                t.tape_id = id;
                // The op below holds its own reference, as a recording does.
                t.refcount.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                ptr
            };
            let shape = [1, 1, 3, 2];
            let (q, k, v) = (tensor(&shape, 1), tensor(&shape, 2), tensor(&shape, 3));
            let (out, logsumexp) = (tensor(&shape, 4), tensor(&[1, 1, 3], 5));
            let op = TapeOp::FlashAttention {
                q: 1, k: 2, v: 3, out, logsumexp, scale: 0.7,
                batch: 1, heads: 1, seq_len: 3, head_dim: 2, causal: false,
                saved_q: q, saved_k: k, saved_v: v,
            };
            let params: Vec<i64> = asked.iter().map(|&i| [q, k, v][i]).collect();
            let list = crate::autodiff::backward::run_backward_core(vec![op], out, &params);
            let grads = (0..params.len() as i64)
                .map(|i| {
                    let grad = crate::list::nsl_list_get(list, i);
                    let t = NslTensor::from_ptr_ref(grad);
                    let bits = (0..t.len as usize).map(|j| (t.read_scalar_as_f64(j) as f32).to_bits());
                    let bits = bits.collect();
                    crate::tensor::nsl_tensor_free(grad);
                    bits
                })
                .collect();
            crate::list::nsl_list_free(list);
            for ptr in [q, k, v, out, logsumexp] {
                crate::tensor::nsl_tensor_free(ptr);
            }
            grads
        };

        let all = gradients(&[0, 1, 2]);
        assert!(all.iter().all(|g| g.iter().any(|&b| f32::from_bits(b) != 0.0)), "{all:?}");
        for i in 0..3 {
            assert_eq!(gradients(&[i])[0], all[i], "input {i} asked for alone");
        }
        assert_eq!(gradients(&[0, 2]), [all[0].clone(), all[2].clone()]);
    }
}

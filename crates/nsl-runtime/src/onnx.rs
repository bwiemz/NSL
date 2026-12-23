// M18b: TraceGraph -> ONNX protobuf conversion
//
// Converts a recorded TraceGraph (see trace.rs) into a serialised ONNX model
// that can be consumed by any ONNX-compatible runtime (ONNX Runtime, PyTorch,
// etc.).

use std::collections::HashMap;

use prost::Message as _;

use crate::onnx_proto::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    TensorShapeDimProto, TensorShapeProto, TensorTypeProto, TypeProto, ValueInfoProto,
    ATTRIBUTE_INT, ATTRIBUTE_INTS, DOUBLE, FLOAT, FLOAT16, INT64,
};
use crate::tensor::{
    nsl_tensor_contiguous, nsl_tensor_free, NslTensor, DTYPE_CUSTOM_START, DTYPE_F32, DTYPE_F64, DTYPE_FP16,
};
use crate::trace::{shape_of, AttrValue, OpType, TraceGraph};

// ─────────────────────────────────────────────────────────────────────────────
// OpType → ONNX op-name mapping
// ─────────────────────────────────────────────────────────────────────────────

fn op_type_to_onnx(op: OpType) -> &'static str {
    match op {
        OpType::Add => "Add",
        OpType::Sub => "Sub",
        OpType::Mul => "Mul",
        OpType::Div => "Div",
        OpType::MatMul => "MatMul",
        OpType::Transpose => "Transpose",
        OpType::Relu => "Relu",
        OpType::Sigmoid => "Sigmoid",
        OpType::Tanh => "Tanh",
        OpType::Softmax => "Softmax",
        OpType::Reshape => "Reshape",
        OpType::Unsqueeze => "Unsqueeze",
        OpType::Expand => "Expand",
        OpType::Concat => "Concat",
        OpType::Neg => "Neg",
        OpType::Exp => "Exp",
        OpType::Log => "Log",
        OpType::Sqrt => "Sqrt",
        OpType::Identity => "Identity",
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: build a ValueInfoProto for a named tensor with a known shape/dtype
// ─────────────────────────────────────────────────────────────────────────────

fn make_value_info(name: &str, elem_type: i32, shape: &[i64]) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        r#type: Some(TypeProto {
            tensor_type: Some(TensorTypeProto {
                elem_type,
                shape: Some(TensorShapeProto {
                    dim: shape
                        .iter()
                        .map(|&d| TensorShapeDimProto { dim_value: d })
                        .collect(),
                }),
            }),
        }),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: read raw bytes from a live NslTensor (CPU only)
// ─────────────────────────────────────────────────────────────────────────────

/// Read all tensor data as little-endian bytes.
/// Returns (raw_bytes, onnx_data_type).
///
/// f64/f32 keep their exact ONNX types (DOUBLE/FLOAT). fp16 is emitted natively
/// as ONNX FLOAT16 — its raw little-endian IEEE-754 half bits are exactly NSL's
/// in-memory layout. Every other *known* numeric dtype (bf16, i32, u16 token
/// ids) is upcast losslessly to f32 and emitted as FLOAT so any ONNX consumer
/// can read it. Custom block-packed dtypes (>= DTYPE_CUSTOM_START) have no ONNX
/// tensor representation and refuse loudly.
///
/// The previous implementation silently returned an EMPTY `raw_data` with a
/// FLOAT placeholder for every dtype other than f64/f32, corrupting exported
/// initializers (fp16/bf16/int weights) into zero-length tensors with no error —
/// a deferral-must-refuse violation.
unsafe fn tensor_raw_bytes(t: &NslTensor) -> (Vec<u8>, i32) {
    let len = t.len as usize;
    match t.dtype {
        DTYPE_F64 => {
            let slice = unsafe { std::slice::from_raw_parts(t.data as *const f64, len) };
            (slice.iter().flat_map(|v| v.to_le_bytes()).collect(), DOUBLE)
        }
        DTYPE_F32 => {
            let slice = unsafe { std::slice::from_raw_parts(t.data as *const f32, len) };
            (slice.iter().flat_map(|v| v.to_le_bytes()).collect(), FLOAT)
        }
        DTYPE_FP16 => {
            // ONNX FLOAT16 raw_data is the little-endian half bits verbatim.
            let slice = unsafe { std::slice::from_raw_parts(t.data as *const u16, len) };
            (slice.iter().flat_map(|v| v.to_le_bytes()).collect(), FLOAT16)
        }
        d if d >= DTYPE_CUSTOM_START => crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "ONNX export: custom/block-packed dtype {d} has no ONNX tensor \
                 representation; convert the tensor to f32/f16 before export"
            ),
        ),
        _ => {
            // Known narrow dtypes (bf16, i32, u16 token ids): upcast losslessly
            // to f32 element-by-element via read_scalar_as_f64 and emit FLOAT.
            let bytes: Vec<u8> = (0..len)
                .flat_map(|i| (t.read_scalar_as_f64(i) as f32).to_le_bytes())
                .collect();
            (bytes, FLOAT)
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Core builder
// ─────────────────────────────────────────────────────────────────────────────

/// The type `tensor_raw_bytes` writes a dtype in.
fn onnx_dtype(dtype: u16) -> i32 {
    match dtype {
        DTYPE_F64 => DOUBLE,
        DTYPE_FP16 => FLOAT16,
        _ => FLOAT,
    }
}

/// Write the tensor `ptr`, which `user` reads, into the file.
///
/// Only a value that is the same in every run may be: one that existed before
/// the forward pass (a weight) or one the program states (`zeros`, a scalar).
/// Anything else is the result of an op the trace does not know. Written as a
/// constant, it would give a file that loads and answers every input with
/// what the example input gave.
fn initializer(graph: &TraceGraph, ptr: i64, user: &str, name: String) -> Result<TensorProto, String> {
    let t = NslTensor::from_ptr_ref(ptr);
    let dims = shape_of(t);
    if t.device != 0 {
        return Err("the model is on a GPU: move it and its input to the CPU first".to_string());
    }
    if t.traced != 0 && !graph.constants.contains(&ptr) {
        return Err(format!(
            "{user} (shape {dims:?}) is computed by an operation that cannot be exported. \
             These can: + - * / @, neg, exp, log, sqrt, relu, sigmoid, tanh, softmax, reshape, \
             transpose, unsqueeze, expand and cat"
        ));
    }
    let row_major = nsl_tensor_contiguous(ptr);
    let (raw_data, data_type) = unsafe { tensor_raw_bytes(NslTensor::from_ptr_ref(row_major)) };
    nsl_tensor_free(row_major);
    Ok(TensorProto { dims, data_type, name, raw_data })
}

fn attribute(name: &str, value: &AttrValue) -> AttributeProto {
    let (r#type, i, ints) = match value {
        AttrValue::Int(i) => (ATTRIBUTE_INT, *i, vec![]),
        AttrValue::Ints(v) => (ATTRIBUTE_INTS, 0, v.clone()),
    };
    AttributeProto { name: name.to_string(), r#type, i, ints }
}

/// The ops an output depends on.
fn live_ops(graph: &TraceGraph) -> Vec<bool> {
    let mut live = vec![false; graph.ops.len()];
    let mut todo: Vec<i64> = graph.outputs.iter().map(|(ptr, _)| *ptr).collect();
    while let Some(ptr) = todo.pop() {
        if let Some(&op) = graph.ptr_to_node.get(&ptr)
            && !std::mem::replace(&mut live[op], true)
        {
            todo.extend(&graph.ops[op].input_ptrs);
        }
    }
    live
}

/// Convert a `TraceGraph` into an ONNX `ModelProto`, or say what in it has no
/// ONNX form.
///
/// An op's operand is a graph input, the result of an earlier op, or an
/// initializer (see [`initializer`]).
pub fn build_onnx_model(graph: &TraceGraph) -> Result<ModelProto, String> {
    let mut names: HashMap<i64, String> = graph.inputs.iter().cloned().collect();
    let mut initializers: Vec<TensorProto> = Vec::new();
    let mut nodes: Vec<NodeProto> = Vec::new();
    let live = live_ops(graph);

    for (op, _) in graph.ops.iter().zip(live).filter(|(_, live)| *live) {
        let op_type = op_type_to_onnx(op.op_type);
        let mut input = Vec::with_capacity(op.input_ptrs.len() + 1);
        for (i, ptr) in op.input_ptrs.iter().enumerate() {
            if !names.contains_key(ptr) {
                let name = format!("initializer_{}", initializers.len());
                let user = format!("operand {i} of `{op_type}`");
                initializers.push(initializer(graph, *ptr, &user, name.clone())?);
                names.insert(*ptr, name);
            }
            input.push(names[ptr].clone());
        }

        // ONNX takes these as an operand, not as an attribute.
        let axes = op.attributes.iter().find_map(|(name, value)| match value {
            AttrValue::Ints(axes) if name == "axes" => Some(axes),
            _ => None,
        });
        let operand = match op.op_type {
            OpType::Reshape | OpType::Expand => Some(&op.output_shape),
            _ => axes,
        };
        if let Some(ints) = operand {
            let name = format!("initializer_{}", initializers.len());
            input.push(name.clone());
            initializers.push(TensorProto {
                dims: vec![ints.len() as i64],
                data_type: INT64,
                name,
                raw_data: ints.iter().flat_map(|v| v.to_le_bytes()).collect(),
            });
        }

        let name = format!("node_{}", nodes.len());
        let output = format!("{name}_out");
        nodes.push(NodeProto {
            input,
            output: vec![output.clone()],
            name,
            op_type: op_type.to_string(),
            domain: String::new(),
            attribute: op
                .attributes
                .iter()
                .filter(|(name, _)| name != "axes")
                .map(|(name, value)| attribute(name, value))
                .collect(),
        });
        names.insert(op.output_ptr, output);
    }

    let mut output = Vec::with_capacity(graph.outputs.len());
    for (ptr, name) in &graph.outputs {
        let result = NslTensor::from_ptr_ref(*ptr);
        output.push(make_value_info(name, onnx_dtype(result.dtype), &shape_of(result)));
        // Rename the result: the op that computes it writes to the output's
        // name, and later readers follow. A model that returns its input or a
        // weight computes nothing, so it copies.
        if graph.ptr_to_node.contains_key(ptr) {
            let old = names[ptr].clone();
            for value in nodes.iter_mut().flat_map(|n| n.input.iter_mut().chain(&mut n.output)) {
                if *value == old {
                    value.clone_from(name);
                }
            }
            continue;
        }
        if !names.contains_key(ptr) {
            let init = format!("initializer_{}", initializers.len());
            initializers.push(initializer(graph, *ptr, "the model's result", init.clone())?);
            names.insert(*ptr, init);
        }
        nodes.push(NodeProto {
            input: vec![names[ptr].clone()],
            output: vec![name.clone()],
            name: format!("copy_{name}"),
            op_type: "Identity".to_string(),
            domain: String::new(),
            attribute: vec![],
        });
    }

    let input = graph
        .inputs
        .iter()
        .map(|(ptr, name)| {
            let t = NslTensor::from_ptr_ref(*ptr);
            make_value_info(name, onnx_dtype(t.dtype), &shape_of(t))
        })
        .collect();

    Ok(ModelProto {
        ir_version: 8,
        producer_name: "nsl".to_string(),
        producer_version: env!("CARGO_PKG_VERSION").to_string(),
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        graph: Some(GraphProto {
            name: "nsl_graph".to_string(),
            node: nodes,
            initializer: initializers,
            input,
            output,
        }),
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// FFI
// ─────────────────────────────────────────────────────────────────────────────

/// Write a traced graph to an ONNX file, and free the graph.
///
/// The program stops if it cannot: `to_onnx` returns the model's result, so
/// there is nowhere else to report it.
///
/// # Arguments
/// * `trace_ptr`  — raw pointer (i64) returned by `nsl_trace_stop()`
/// * `path_ptr`   — pointer to UTF-8 bytes of the output path
/// * `path_len`   — byte length of the path (not NUL-terminated)
#[unsafe(no_mangle)]
pub extern "C" fn nsl_onnx_export(trace_ptr: i64, path_ptr: i64, path_len: i64) {
    let graph = unsafe { Box::from_raw(trace_ptr as *mut TraceGraph) };
    let path = unsafe { std::slice::from_raw_parts(path_ptr as *const u8, path_len as usize) };
    let path = String::from_utf8_lossy(path);

    let model = build_onnx_model(&graph).unwrap_or_else(|why| {
        crate::fatal::die(crate::fatal::Fatal::Unsupported, &format!("to_onnx(\"{path}\"): {why}"))
    });
    if let Err(e) = std::fs::write(&*path, model.encode_to_vec()) {
        crate::nsl_log!(ERROR, "onnx", "nsl: to_onnx: cannot write '{path}': {e}");
        std::process::exit(1);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::*;
    use crate::trace::tests::{full, traced};

    /// Build a contiguous 1-D CPU NslTensor over `data` bytes for dtype tests.
    /// The backing buffers are intentionally leaked — the test process reclaims
    /// them on exit, and `owns_data = 0` keeps `Drop` from freeing borrowed data.
    unsafe fn raw_tensor(data: Vec<u8>, len: i64, dtype: u16) -> NslTensor {
        let data_ptr = Box::leak(data.into_boxed_slice()).as_ptr() as *mut std::ffi::c_void;
        let shape = Box::leak(Box::new([len])).as_mut_ptr();
        let strides = Box::leak(Box::new([1i64])).as_mut_ptr();
        NslTensor::new(data_ptr, shape, strides, 1, len, 0, dtype, 0, 0)
    }

    /// Every supported dtype must serialize to non-empty, correctly-typed ONNX
    /// bytes — regression for the old silent `(Vec::new(), FLOAT)` fallback that
    /// zeroed out fp16/bf16/int initializers.
    #[test]
    fn tensor_raw_bytes_covers_all_dtypes() {
        use crate::tensor::{DTYPE_BF16, DTYPE_F32, DTYPE_F64, DTYPE_FP16};
        unsafe {
            // f64 -> DOUBLE, exact
            let t = raw_tensor(1.5f64.to_le_bytes().to_vec(), 1, DTYPE_F64);
            let (bytes, dt) = tensor_raw_bytes(&t);
            assert_eq!(dt, DOUBLE);
            assert_eq!(f64::from_le_bytes(bytes.try_into().unwrap()), 1.5);

            // f32 -> FLOAT, exact
            let t = raw_tensor(2.5f32.to_le_bytes().to_vec(), 1, DTYPE_F32);
            let (bytes, dt) = tensor_raw_bytes(&t);
            assert_eq!(dt, FLOAT);
            assert_eq!(f32::from_le_bytes(bytes.try_into().unwrap()), 2.5);

            // fp16 -> FLOAT16, raw half bits preserved
            let h = half::f16::from_f32(3.5);
            let t = raw_tensor(h.to_bits().to_le_bytes().to_vec(), 1, DTYPE_FP16);
            let (bytes, dt) = tensor_raw_bytes(&t);
            assert_eq!(dt, FLOAT16);
            let bits = u16::from_le_bytes(bytes.try_into().unwrap());
            assert_eq!(half::f16::from_bits(bits).to_f32(), 3.5);

            // bf16 -> FLOAT (upcast), value preserved, NOT empty
            let b = half::bf16::from_f32(4.0);
            let t = raw_tensor(b.to_bits().to_le_bytes().to_vec(), 1, DTYPE_BF16);
            let (bytes, dt) = tensor_raw_bytes(&t);
            assert_eq!(dt, FLOAT);
            assert_eq!(bytes.len(), 4, "bf16 must upcast to 4-byte f32, not be empty");
            assert_eq!(f32::from_le_bytes(bytes.try_into().unwrap()), 4.0);

            // i32 token dtype (DTYPE_I32) -> FLOAT (upcast), value preserved
            let t = raw_tensor(7i32.to_le_bytes().to_vec(), 1, crate::tensor::DTYPE_I32);
            let (bytes, dt) = tensor_raw_bytes(&t);
            assert_eq!(dt, FLOAT);
            assert_eq!(f32::from_le_bytes(bytes.try_into().unwrap()), 7.0);
        }
    }

    /// A custom block-packed dtype (>= 256) must refuse loudly rather than
    /// silently emit empty ONNX data.
    ///
    /// The refusal is a typed fatal exit, not a panic, so `#[should_panic]`
    /// cannot observe it — `die` exits the process before libtest regains
    /// control, which takes the whole binary down with it. So this re-execs
    /// the test binary with `NSL_ONNX_REFUSAL_CHILD` set and asserts on
    /// the child's exit status and stderr, the same shape
    /// `tests/gpu_dtype_refusal.rs` uses for the abort-on-refusal gates. It
    /// is stronger than the `should_panic` it replaces: the exit code is
    /// part of the runtime's supervisor contract, and matching it alongside
    /// the message means an unrelated earlier failure cannot pass the gate.
    #[test]
    fn tensor_raw_bytes_refuses_custom_dtype() {
        const CHILD: &str = "NSL_ONNX_REFUSAL_CHILD";

        // Child arm: reached only through the re-exec below.
        if std::env::var_os(CHILD).is_some() {
            unsafe {
                let t = raw_tensor(vec![0u8; 4], 1, DTYPE_CUSTOM_START);
                let _ = tensor_raw_bytes(&t);
            }
            unreachable!("tensor_raw_bytes returned for a block-packed dtype");
        }

        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args([
                "onnx::tests::tensor_raw_bytes_refuses_custom_dtype",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .output()
            .expect("failed to re-exec the test binary");

        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(crate::fatal::NSL_EXIT_UNSUPPORTED),
            "a block-packed dtype must exit with the `unsupported` code\n\
             --- child stderr ---\n{stderr}"
        );
        assert!(
            stderr.contains("no ONNX tensor"),
            "the refusal must name the missing ONNX representation\n\
             --- child stderr ---\n{stderr}"
        );
    }

    fn export(x: i64, forward: impl FnOnce(i64) -> i64) -> Result<GraphProto, String> {
        build_onnx_model(&traced(x, forward)).map(|model| {
            assert_eq!(model.opset_import[0].version, 17);
            model.graph.expect("a model has a graph")
        })
    }

    /// Each node as `Op(operands) -> results`.
    fn listing(g: &GraphProto) -> Vec<String> {
        let line = |n: &NodeProto| format!("{}({}) -> {}", n.op_type, n.input.join(", "), n.output.join(", "));
        g.node.iter().map(line).collect()
    }

    fn floats(t: &TensorProto) -> Vec<f32> {
        assert_eq!(t.data_type, FLOAT);
        t.raw_data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    fn ints(t: &TensorProto) -> Vec<i64> {
        assert_eq!(t.data_type, INT64);
        t.raw_data.as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b)).collect()
    }

    fn shape(v: &ValueInfoProto) -> Vec<i64> {
        let ty = v.r#type.as_ref().unwrap().tensor_type.as_ref().unwrap();
        ty.shape.as_ref().unwrap().dim.iter().map(|d| d.dim_value).collect()
    }

    #[test]
    fn a_two_layer_model_exports() {
        let (x, w, b) = (full(&[1, 4], 1.0), full(&[4, 4], 0.5), full(&[4], 0.25));
        let layer = |x: i64| {
            let product = nsl_tensor_matmul(x, w, 0);
            let out = nsl_tensor_bias_add(product, b);
            nsl_tensor_free(product);
            out
        };
        let g = export(x, |x| {
            let hidden = layer(x);
            let active = nsl_tensor_relu(hidden);
            let out = layer(active);
            nsl_tensor_free(hidden);
            nsl_tensor_free(active);
            out
        })
        .unwrap();
        assert_eq!(
            listing(&g),
            [
                "MatMul(input, initializer_0) -> node_0_out",
                "Add(node_0_out, initializer_1) -> node_1_out",
                "Relu(node_1_out) -> node_2_out",
                "MatMul(node_2_out, initializer_0) -> node_3_out",
                "Add(node_3_out, initializer_1) -> output",
            ]
        );
        assert_eq!(g.initializer.len(), 2, "a weight is written once");
        assert_eq!(g.initializer[0].dims, [4, 4]);
        assert_eq!(floats(&g.initializer[1]), [0.25; 4]);
        assert_eq!(shape(&g.input[0]), [1, 4]);
        assert_eq!(shape(&g.output[0]), [1, 4]);
    }

    /// The operands and attributes ONNX requires of these ops were missing.
    #[test]
    fn shape_ops_carry_what_onnx_needs() {
        let x = full(&[2, 3], 1.0);
        let g = export(x, |x| {
            let list = |items: &[i64]| {
                let l = crate::list::nsl_list_new();
                items.iter().for_each(|&i| crate::list::nsl_list_push(l, i));
                l
            };
            let turned = nsl_tensor_transpose(x, 0, 1);
            let raised = nsl_tensor_unsqueeze(turned, -1);
            let wide = nsl_tensor_expand(raised, list(&[3, 2, 4]));
            let flat = nsl_tensor_reshape(raised, list(&[3, 2, 1]));
            nsl_tensor_cat(list(&[wide, flat]), -1)
        })
        .unwrap();
        assert_eq!(
            listing(&g),
            [
                "Transpose(input) -> node_0_out",
                "Unsqueeze(node_0_out, initializer_0) -> node_1_out",
                "Expand(node_1_out, initializer_1) -> node_2_out",
                "Reshape(node_1_out, initializer_2) -> node_3_out",
                "Concat(node_2_out, node_3_out) -> output",
            ]
        );
        let operands: Vec<_> = g.initializer.iter().map(ints).collect();
        assert_eq!(operands, [vec![2], vec![3, 2, 4], vec![3, 2, 1]]);
        assert_eq!(g.node[0].attribute[0].name, "perm");
        assert_eq!(g.node[0].attribute[0].ints, [1, 0]);
        assert_eq!((g.node[4].attribute[0].name.as_str(), g.node[4].attribute[0].i), ("axis", 2));
        assert_eq!(shape(&g.output[0]), [3, 2, 5]);
    }

    #[test]
    fn a_scalar_and_a_stated_tensor_are_constants() {
        let x = full(&[2], 1.0);
        let g = export(x, |x| {
            let doubled = nsl_tensor_mul_scalar(x, 2.0, 0);
            let list = crate::list::nsl_list_new();
            crate::list::nsl_list_push(list, 2);
            nsl_tensor_add(doubled, nsl_tensor_full(list, 0.5), 0)
        })
        .unwrap();
        assert_eq!(listing(&g), ["Mul(input, initializer_0) -> node_0_out", "Add(node_0_out, initializer_1) -> output"]);
        assert_eq!((g.initializer[0].dims.len(), floats(&g.initializer[0])), (0, vec![2.0]));
        assert_eq!(floats(&g.initializer[1]), [0.5, 0.5]);
    }

    /// The result of an op the trace does not know was written as a constant:
    /// the file answered every input with what the example input gave.
    #[test]
    fn a_value_the_trace_does_not_know_is_refused() {
        let x = full(&[2], 1.0);
        let inner = export(x, |x| nsl_tensor_relu(nsl_tensor_gelu(x))).unwrap_err();
        assert!(inner.contains("operand 0 of `Relu` (shape [2]) is computed by an operation"), "{inner}");
        let last = export(x, |x| nsl_tensor_gelu(x)).unwrap_err();
        assert!(last.contains("the model's result (shape [2]) is computed by an operation"), "{last}");
        let random = export(x, |x| {
            let list = crate::list::nsl_list_new();
            crate::list::nsl_list_push(list, 2);
            nsl_tensor_add(x, nsl_tensor_rand(list), 0)
        });
        assert!(random.is_err(), "random values must not be frozen");
        // One that nothing uses does no harm.
        let unused = export(x, |x| {
            nsl_tensor_relu(nsl_tensor_gelu(x));
            nsl_tensor_neg(x)
        });
        assert_eq!(listing(&unused.unwrap()), ["Neg(input) -> output"]);
    }

    #[test]
    fn a_strided_weight_is_written_in_row_major_order() {
        let (x, w) = (full(&[1, 3], 1.0), full(&[2, 3], 0.0));
        for i in 0..6 {
            unsafe { *NslTensor::from_ptr_ref(w).data_f32().add(i) = i as f32 };
        }
        let turned = nsl_tensor_transpose(w, 0, 1);
        let g = export(x, |x| nsl_tensor_matmul(x, turned, 0)).unwrap();
        assert_eq!(g.initializer[0].dims, [3, 2]);
        assert_eq!(floats(&g.initializer[0]), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn a_model_that_returns_its_input_copies_it() {
        let x = full(&[2], 1.0);
        let g = export(x, |x| {
            nsl_tensor_retain(x);
            x
        })
        .unwrap();
        assert_eq!(listing(&g), ["Identity(input) -> output"]);
    }

    /// A result can be an operand too, so its new name must reach its readers.
    #[test]
    fn an_output_that_is_read_again_keeps_one_name() {
        let x = full(&[2], 1.0);
        let graph = traced(x, |x| {
            let out = nsl_tensor_neg(x);
            nsl_tensor_free(nsl_tensor_relu(out));
            out
        });
        let mut graph = graph;
        let relu = graph.ops[1].output_ptr;
        graph.outputs.push((relu, "second".to_string()));
        let g = build_onnx_model(&graph).unwrap().graph.unwrap();
        assert_eq!(listing(&g), ["Neg(input) -> output", "Relu(output) -> second"]);
    }

    #[test]
    fn the_file_is_the_encoded_model() {
        let file = tempfile::NamedTempFile::new().expect("tempfile");
        let path = file.path().to_str().unwrap();
        let graph = traced(full(&[2], 1.0), |x| nsl_tensor_relu(x));
        nsl_onnx_export(Box::into_raw(graph) as i64, path.as_ptr() as i64, path.len() as i64);
        let written = std::fs::read(path).expect("the file is written");
        let model = ModelProto::decode(written.as_slice()).expect("the file is a model");
        assert_eq!(model.producer_name, "nsl");
        assert_eq!(listing(&model.graph.unwrap()), ["Relu(input) -> output"]);
    }
}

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
    ATTRIBUTE_INT, ATTRIBUTE_INTS, BFLOAT16, DOUBLE, FLOAT, FLOAT16, FLOAT8E4M3FN, FLOAT8E5M2,
    INT32, INT64, INT8, UINT4, UINT8,
};
use crate::tensor::{
    nsl_tensor_contiguous, nsl_tensor_free, NslTensor, DTYPE_BF16, DTYPE_CUSTOM_START, DTYPE_F32,
    DTYPE_F64, DTYPE_FP16, DTYPE_FP8E4M3, DTYPE_FP8E5M2, DTYPE_I32, DTYPE_INT8,
};
use crate::trace::{shape_of, AttrValue, OpType, QdqWeightSnapshot, TraceGraph};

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
        OpType::QuantizeLinear => "QuantizeLinear",
        OpType::DequantizeLinear => "DequantizeLinear",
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
/// Emits native ONNX TensorProto types for f64 (DOUBLE), f32 (FLOAT),
/// fp16 (FLOAT16), bf16 (BFLOAT16), int8 (INT8), fp8e4m3 (FLOAT8E4M3FN),
/// fp8e5m2 (FLOAT8E5M2), and i32 (INT32). Custom block-packed dtypes refuse loudly.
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
            let slice = unsafe { std::slice::from_raw_parts(t.data as *const u16, len) };
            (slice.iter().flat_map(|v| v.to_le_bytes()).collect(), FLOAT16)
        }
        DTYPE_BF16 => {
            let slice = unsafe { std::slice::from_raw_parts(t.data as *const u16, len) };
            (slice.iter().flat_map(|v| v.to_le_bytes()).collect(), BFLOAT16)
        }
        DTYPE_INT8 => {
            let slice = unsafe { std::slice::from_raw_parts(t.data as *const u8, len) };
            (slice.to_vec(), INT8)
        }
        DTYPE_FP8E4M3 => {
            let slice = unsafe { std::slice::from_raw_parts(t.data as *const u8, len) };
            (slice.to_vec(), FLOAT8E4M3FN)
        }
        DTYPE_FP8E5M2 => {
            let slice = unsafe { std::slice::from_raw_parts(t.data as *const u8, len) };
            (slice.to_vec(), FLOAT8E5M2)
        }
        DTYPE_I32 => {
            let slice = unsafe { std::slice::from_raw_parts(t.data as *const i32, len) };
            (slice.iter().flat_map(|v| v.to_le_bytes()).collect(), INT32)
        }
        d if d >= DTYPE_CUSTOM_START => crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "ONNX export: custom/block-packed dtype {d} has no ONNX tensor \
                 representation; convert the tensor to f32/f16 before export"
            ),
        ),
        _ => {
            // Remaining narrow token/segment tags: upcast losslessly to f32.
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
        DTYPE_BF16 => BFLOAT16,
        DTYPE_INT8 => INT8,
        DTYPE_FP8E4M3 => FLOAT8E4M3FN,
        DTYPE_FP8E5M2 => FLOAT8E5M2,
        DTYPE_I32 => INT32,
        _ => FLOAT,
    }
}

/// Whether an ONNX data type requires opset 21 (FP8 / 4-bit / blockwise QDQ).
fn needs_opset_21_dtype(dt: i32) -> bool {
    matches!(dt, BFLOAT16 | FLOAT8E4M3FN | FLOAT8E5M2 | UINT4 | crate::onnx_proto::INT4)
}

/// Emit initializers and QDQ `DequantizeLinear` (+ optional AWQ `Mul`) nodes
/// for a captured quantized weight snapshot, returning the output tensor name.
fn emit_qdq_dequant_node(
    snap: &QdqWeightSnapshot,
    initializers: &mut Vec<TensorProto>,
    nodes: &mut Vec<NodeProto>,
) -> String {
    use crate::quantize::{
        DTYPE_AWQ4, DTYPE_FP8_E4M3, DTYPE_INT4, DTYPE_INT8, GRAN_PER_CHANNEL, GRAN_PER_GROUP,
    };

    let base_idx = initializers.len();
    let qw_name = format!("qweight_{base_idx}");
    let sc_name = format!("qscale_{base_idx}");

    let (onnx_qdt, q_bytes, has_zp, zp_bytes) = match snap.dtype {
        DTYPE_INT8 => (UINT8, snap.data.clone(), true, snap.zero_points.clone()),
        DTYPE_INT4 | DTYPE_AWQ4 => {
            // ONNX opset 21 UINT4 packs 2 nibbles/byte, low nibble first — exact match!
            // Pack zero_points as UINT4 too (2 per byte, low nibble first).
            let mut zp_packed = vec![0u8; snap.zero_points.len().div_ceil(2)];
            for (i, &z) in snap.zero_points.iter().enumerate() {
                if i % 2 == 0 {
                    zp_packed[i / 2] |= z & 0x0F;
                } else {
                    zp_packed[i / 2] |= (z & 0x0F) << 4;
                }
            }
            (UINT4, snap.data.clone(), true, zp_packed)
        }
        DTYPE_FP8_E4M3 => (FLOAT8E4M3FN, snap.data.clone(), false, Vec::new()),
        _ => (UINT8, snap.data.clone(), true, snap.zero_points.clone()),
    };

    // Weight initializer
    initializers.push(TensorProto {
        dims: snap.shape.clone(),
        data_type: onnx_qdt,
        name: qw_name.clone(),
        raw_data: q_bytes,
    });

    // Scale / zero-point shape per ONNX opset 21 DequantizeLinear rules
    let mut attrs = Vec::new();
    let scale_dims: Vec<i64> = match snap.granularity {
        GRAN_PER_CHANNEL => {
            attrs.push(AttributeProto {
                name: "axis".to_string(),
                r#type: ATTRIBUTE_INT,
                i: snap.gran_axis,
                ints: vec![],
            });
            vec![snap.scales.len() as i64]
        }
        GRAN_PER_GROUP => {
            attrs.push(AttributeProto {
                name: "axis".to_string(),
                r#type: ATTRIBUTE_INT,
                i: snap.gran_axis,
                ints: vec![],
            });
            attrs.push(AttributeProto {
                name: "block_size".to_string(),
                r#type: ATTRIBUTE_INT,
                i: snap.group_size,
                ints: vec![],
            });
            let mut d = snap.shape.clone();
            let ax = snap.gran_axis as usize;
            if ax < d.len() {
                let gs = snap.group_size.max(1);
                d[ax] = (d[ax] + gs - 1) / gs;
                // Keep inner dims = 1 when scales are broadcast across inner dims
                for dim in d.iter_mut().skip(ax + 1) {
                    *dim = 1;
                }
            }
            let expected: i64 = d.iter().product();
            if expected == snap.scales.len() as i64 {
                d
            } else {
                vec![snap.scales.len() as i64]
            }
        }
        _ => vec![], // scalar per-tensor scale
    };

    initializers.push(TensorProto {
        dims: scale_dims.clone(),
        data_type: FLOAT,
        name: sc_name.clone(),
        raw_data: snap.scales.iter().flat_map(|v| v.to_le_bytes()).collect(),
    });

    let mut deq_inputs = vec![qw_name, sc_name];
    if has_zp {
        let zp_name = format!("qzp_{base_idx}");
        initializers.push(TensorProto {
            dims: scale_dims,
            data_type: onnx_qdt,
            name: zp_name.clone(),
            raw_data: zp_bytes,
        });
        deq_inputs.push(zp_name);
    }

    let deq_node_name = format!("node_{}", nodes.len());
    let deq_out = format!("{deq_node_name}_out");
    nodes.push(NodeProto {
        input: deq_inputs,
        output: vec![deq_out.clone()],
        name: deq_node_name,
        op_type: "DequantizeLinear".to_string(),
        domain: String::new(),
        attribute: attrs,
    });

    // If AWQ per-input-channel inverse scales were attached, emit `Mul(w_deq, awq_scales [K, 1])`.
    if let Some(ch_scales) = &snap.channel_scales {
        let awq_name = format!("awq_scales_{base_idx}");
        let awq_dims = if snap.shape.len() == 2 {
            vec![ch_scales.len() as i64, 1]
        } else {
            vec![ch_scales.len() as i64]
        };
        initializers.push(TensorProto {
            dims: awq_dims,
            data_type: FLOAT,
            name: awq_name.clone(),
            raw_data: ch_scales.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
        let mul_name = format!("node_{}", nodes.len());
        let mul_out = format!("{mul_name}_out");
        nodes.push(NodeProto {
            input: vec![deq_out, awq_name],
            output: vec![mul_out.clone()],
            name: mul_name,
            op_type: "Mul".to_string(),
            domain: String::new(),
            attribute: vec![],
        });
        mul_out
    } else {
        deq_out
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
             transpose, unsqueeze, expand, cat, QuantizeLinear and DequantizeLinear"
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
    let mut requires_opset_21 = false;
    let live = live_ops(graph);

    for (op, _) in graph.ops.iter().zip(live).filter(|(_, live)| *live) {
        // Quantized weight QDQ expansion (`DequantizeLinear` [+ optional AWQ `Mul`])
        if op.op_type == OpType::DequantizeLinear
            && op.input_ptrs.len() == 1
            && let Some(snap) = graph.qdq_weights.get(&op.input_ptrs[0])
        {
            requires_opset_21 = true;
            let out_name = emit_qdq_dequant_node(snap, &mut initializers, &mut nodes);
            names.insert(op.output_ptr, out_name);
            continue;
        }
        if matches!(op.op_type, OpType::QuantizeLinear | OpType::DequantizeLinear) {
            requires_opset_21 = true;
        }

        let op_type = op_type_to_onnx(op.op_type);
        let mut input = Vec::with_capacity(op.input_ptrs.len() + 1);
        for (i, ptr) in op.input_ptrs.iter().enumerate() {
            if !names.contains_key(ptr) {
                let name = format!("initializer_{}", initializers.len());
                let user = format!("operand {i} of `{op_type}`");
                let init = initializer(graph, *ptr, &user, name.clone())?;
                if needs_opset_21_dtype(init.data_type) {
                    requires_opset_21 = true;
                }
                initializers.push(init);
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
        let dt = onnx_dtype(result.dtype);
        if needs_opset_21_dtype(dt) {
            requires_opset_21 = true;
        }
        output.push(make_value_info(name, dt, &shape_of(result)));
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
            let init_name = format!("initializer_{}", initializers.len());
            let init = initializer(graph, *ptr, "the model's result", init_name.clone())?;
            if needs_opset_21_dtype(init.data_type) {
                requires_opset_21 = true;
            }
            initializers.push(init);
            names.insert(*ptr, init_name);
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
            let dt = onnx_dtype(t.dtype);
            if needs_opset_21_dtype(dt) {
                requires_opset_21 = true;
            }
            make_value_info(name, dt, &shape_of(t))
        })
        .collect();

    let (ir_version, opset_version) = if requires_opset_21 { (10, 21) } else { (8, 17) };

    Ok(ModelProto {
        ir_version,
        producer_name: "nsl".to_string(),
        producer_version: env!("CARGO_PKG_VERSION").to_string(),
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: opset_version,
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
    crate::mapped_files::detach(&*path);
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

            // bf16 -> BFLOAT16, raw bf16 bits preserved
            let b = half::bf16::from_f32(4.0);
            let t = raw_tensor(b.to_bits().to_le_bytes().to_vec(), 1, DTYPE_BF16);
            let (bytes, dt) = tensor_raw_bytes(&t);
            assert_eq!(dt, BFLOAT16);
            assert_eq!(bytes.len(), 2, "bf16 must emit 2-byte native BFLOAT16");
            let bits = u16::from_le_bytes(bytes.try_into().unwrap());
            assert_eq!(half::bf16::from_bits(bits).to_f32(), 4.0);

            // int8 -> INT8, fp8 -> FLOAT8E4M3FN / FLOAT8E5M2, i32 -> INT32
            let t = raw_tensor(vec![0xFBu8], 1, DTYPE_INT8);
            assert_eq!(tensor_raw_bytes(&t), (vec![0xFBu8], INT8));
            let t = raw_tensor(vec![0x38u8], 1, DTYPE_FP8E4M3);
            assert_eq!(tensor_raw_bytes(&t), (vec![0x38u8], FLOAT8E4M3FN));
            let t = raw_tensor(vec![0x3Cu8], 1, DTYPE_FP8E5M2);
            assert_eq!(tensor_raw_bytes(&t), (vec![0x3Cu8], FLOAT8E5M2));
            let t = raw_tensor(7i32.to_le_bytes().to_vec(), 1, DTYPE_I32);
            assert_eq!(tensor_raw_bytes(&t), (7i32.to_le_bytes().to_vec(), INT32));
        }
    }

    #[test]
    fn qdq_quantized_matmul_exports_opset21_dequantizelinear() {
        use crate::quantize::{
            DTYPE_AWQ4, DTYPE_FP8_E4M3, DTYPE_INT4, DTYPE_INT8, GRAN_PER_CHANNEL, GRAN_PER_GROUP,
            GRAN_PER_TENSOR, nsl_qtensor_calibrate_awq, nsl_qtensor_quantize, nsl_qtensor_release,
        };
        let x = full(&[2, 4], 0.5);
        let w = full(&[4, 6], 1.25);

        for (dtype, gran, axis, gs, want_qdt) in [
            (DTYPE_INT8, GRAN_PER_TENSOR, 0, 0, UINT8),
            (DTYPE_INT4, GRAN_PER_GROUP, 0, 2, UINT4),
            (DTYPE_FP8_E4M3, GRAN_PER_CHANNEL, 1, 0, FLOAT8E4M3FN),
        ] {
            let qw = nsl_qtensor_quantize(w, dtype, gran, axis, gs);
            let graph = traced(x, |inp| nsl_tensor_matmul(inp, qw, 0));
            let model = build_onnx_model(&graph).expect("QDQ model builds");
            assert_eq!(model.opset_import[0].version, 21, "QDQ requires opset 21");
            assert_eq!(model.ir_version, 10);
            let g = model.graph.as_ref().unwrap();
            assert_eq!(g.node.len(), 2, "expected DequantizeLinear + MatMul, got {:?}", listing(g));
            assert_eq!(g.node[0].op_type, "DequantizeLinear");
            assert_eq!(g.node[1].op_type, "MatMul");
            let qinit = g.initializer.iter().find(|i| i.name.starts_with("qweight_")).unwrap();
            assert_eq!(qinit.data_type, want_qdt);
            assert_eq!(qinit.dims, vec![4, 6]);
            // Protobuf round-trip
            let encoded = model.encode_to_vec();
            let decoded = ModelProto::decode(&encoded[..]).expect("protobuf round-trip");
            assert_eq!(decoded, model);
            nsl_qtensor_release(qw);
        }

        // AWQ4 with calibration emits DequantizeLinear -> (optional Mul for awq_scales) -> MatMul
        let qawq = nsl_qtensor_calibrate_awq(w, x, DTYPE_AWQ4, GRAN_PER_GROUP, 0, 2, 2);
        let graph = traced(x, |inp| nsl_tensor_matmul(inp, qawq, 0));
        let model = build_onnx_model(&graph).expect("AWQ4 QDQ model builds");
        assert_eq!(model.opset_import[0].version, 21);
        let g = model.graph.unwrap();
        assert_eq!(g.node[0].op_type, "DequantizeLinear");
        assert_eq!(g.node.last().unwrap().op_type, "MatMul");
        nsl_qtensor_release(qawq);
        nsl_tensor_free(x);
        nsl_tensor_free(w);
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

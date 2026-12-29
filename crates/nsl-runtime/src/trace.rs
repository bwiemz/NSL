// M18b: Trace-based op recording for ONNX export

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use crate::tensor::{nsl_tensor_free, nsl_tensor_retain, NslTensor};

// ─────────────────────────────────────────────────────────────────────────────
// Global tracing state
// ─────────────────────────────────────────────────────────────────────────────

pub static TRACING: AtomicBool = AtomicBool::new(false);
static TRACE_GRAPH: Mutex<Option<TraceGraph>> = Mutex::new(None);

// Test-only sentinel: set to `true` only while a `trace::tests` test body
// is actively recording.  `is_tracing` checks this in `#[cfg(test)]` builds
// so that tensor-op tests running in parallel (arithmetic, activation, etc.)
// cannot inject spurious ops into the shared TRACE_GRAPH and cause
// "expected N ops, got N+1" failures.
//
// **THREAD-LOCAL** — `nsl_trace_start()` sets the global `TRACING` flag to
// true, which means every test thread sees `is_tracing() == true` for the
// duration of any trace test's recording window. A global `AtomicBool` here
// was insufficient: the trace-test thread set it true, then parallel
// tensor-op test threads also saw it true and pushed stray ops into
// `TRACE_GRAPH`. Per-thread state means parallel threads always observe
// their own `false` initial value regardless of what the trace-test thread
// has set on its own thread.
#[cfg(test)]
thread_local! {
    pub(crate) static TRACE_TEST_RECORDING: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpType {
    Add,
    Sub,
    Mul,
    Div,
    MatMul,
    Transpose,
    Relu,
    Sigmoid,
    Tanh,
    Softmax,
    Reshape,
    Unsqueeze,
    Expand,
    Concat,
    Neg,
    Exp,
    Log,
    Sqrt,
    Identity,
    QuantizeLinear,
    DequantizeLinear,
}

#[derive(Debug, Clone)]
pub enum AttrValue {
    Int(i64),
    Ints(Vec<i64>),
}

/// Snapshot of a `QuantizedTensor` captured during `to_onnx` tracing so
/// `onnx.rs` can emit an ONNX opset-21 QDQ (`DequantizeLinear` -> `MatMul`)
/// subgraph without retaining raw pointers to transient quantized buffers.
#[derive(Debug, Clone)]
pub struct QdqWeightSnapshot {
    pub shape: Vec<i64>,
    pub dtype: i64,
    pub granularity: i64,
    pub gran_axis: i64,
    pub group_size: i64,
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
    pub zero_points: Vec<u8>,
    pub channel_scales: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct TraceOp {
    pub op_type: OpType,
    pub input_ptrs: Vec<i64>,
    pub output_ptr: i64,
    pub output_shape: Vec<i64>,
    pub attributes: Vec<(String, AttrValue)>,
}

/// The ops one forward pass ran.
///
/// A value is named by the address of its tensor, so the graph holds a
/// reference to every tensor it names: a freed one could not be read when the
/// file is written, and its address would soon name another value.
#[derive(Default)]
pub struct TraceGraph {
    pub ops: Vec<TraceOp>,
    pub inputs: Vec<(i64, String)>,
    pub outputs: Vec<(i64, String)>,
    pub ptr_to_node: HashMap<i64, usize>,
    /// Tensors the program created from values it states (`zeros`, a scalar).
    pub constants: HashSet<i64>,
    /// Synthetic negative handle ID -> captured quantized weight snapshot for QDQ ONNX export.
    pub qdq_weights: HashMap<i64, QdqWeightSnapshot>,
    next_synth_id: i64,
    /// The references held, given back when the graph is dropped.
    kept: Vec<i64>,
}

impl TraceGraph {
    fn keep(&mut self, ptr: i64) {
        if ptr > 0 {
            nsl_tensor_retain(ptr);
            self.kept.push(ptr);
        }
    }

    fn alloc_synth_id(&mut self) -> i64 {
        self.next_synth_id -= 1;
        self.next_synth_id
    }
}

impl Drop for TraceGraph {
    fn drop(&mut self) {
        for &ptr in &self.kept {
            nsl_tensor_free(ptr);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Public helpers (called by other runtime modules)
// ─────────────────────────────────────────────────────────────────────────────

/// Check whether tracing is currently active.
///
/// In test builds, only on a thread that opted in: `TRACING` is global, and
/// the ops of the tests running in parallel must neither be recorded nor
/// change how they reuse memory.
#[inline]
pub fn is_tracing() -> bool {
    #[cfg(test)]
    if !TRACE_TEST_RECORDING.with(|c| c.get()) {
        return false;
    }
    TRACING.load(Ordering::Relaxed) && PAUSED.with(|p| p.get()) == 0
}

thread_local! {
    static PAUSED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// RAII guard: the ops this thread runs are not traced. For an op that is
/// computed through other ops and records itself as one.
pub(crate) struct TracePause;

impl TracePause {
    pub(crate) fn new() -> Self {
        PAUSED.with(|p| p.set(p.get() + 1));
        TracePause
    }
}

impl Drop for TracePause {
    fn drop(&mut self) {
        PAUSED.with(|p| p.set(p.get() - 1));
    }
}

pub(crate) fn shape_of(t: &NslTensor) -> Vec<i64> {
    (0..t.ndim as usize).map(|i| unsafe { *t.shape.add(i) }).collect()
}

fn with_graph(f: impl FnOnce(&mut TraceGraph)) {
    if let Some(graph) = TRACE_GRAPH.lock().expect("TRACE_GRAPH mutex poisoned").as_mut() {
        f(graph);
    }
}

/// Record that `out` is `op_type(inputs)`. No-op if tracing is not active.
pub fn record(op_type: OpType, inputs: &[i64], out: i64, attributes: Vec<(String, AttrValue)>) {
    if !is_tracing() {
        return;
    }
    let output_shape = shape_of(NslTensor::from_ptr_ref(out));
    with_graph(|graph| {
        inputs.iter().chain([&out]).for_each(|&ptr| graph.keep(ptr));
        graph.ptr_to_node.insert(out, graph.ops.len());
        graph.ops.push(TraceOp {
            op_type,
            input_ptrs: inputs.to_vec(),
            output_ptr: out,
            output_shape,
            attributes,
        });
    });
}

/// Record that `out` is `op_type(input, scalar)`.
pub fn record_scalar(op_type: OpType, input: i64, scalar: f64, out: i64) {
    if !is_tracing() {
        return;
    }
    // f64 operands take an f64 scalar; every other result is written as f32.
    let dtype = (NslTensor::from_ptr_ref(out).dtype != crate::tensor::DTYPE_F64) as i64;
    let scalar = crate::tensor::ad_ops::nsl_tensor_scalar(scalar, dtype);
    record(op_type, &[input, scalar], out, vec![]);
    nsl_tensor_free(scalar);
}

/// Record a quantized matmul `x @ qw -> out` as an ONNX QDQ subgraph
/// (`DequantizeLinear(qw) -> MatMul(x, w_deq) -> out`).
pub fn record_qdq_matmul(x_ptr: i64, qw_ptr: i64, out_ptr: i64) {
    if !is_tracing() {
        return;
    }
    let qt_orig = crate::quantize::QuantizedTensor::from_ptr_ref(qw_ptr);
    let (host_qt, owned) = if qt_orig.device != 0 {
        (crate::quantize::nsl_qtensor_to_device(qw_ptr, 0), true)
    } else {
        (qw_ptr, false)
    };
    let qt = crate::quantize::QuantizedTensor::from_ptr_ref(host_qt);
    let shape = qt.shape_slice().to_vec();
    let data = unsafe { std::slice::from_raw_parts(qt.data, qt.data_bytes) }.to_vec();
    let scales = unsafe { std::slice::from_raw_parts(qt.scale, qt.num_scales) }.to_vec();
    let zero_points = unsafe { std::slice::from_raw_parts(qt.zero_point, qt.num_scales) }.to_vec();
    let channel_scales = if !qt.channel_scales.is_null() && qt.channel_scales_len > 0 {
        Some(unsafe { std::slice::from_raw_parts(qt.channel_scales, qt.channel_scales_len) }.to_vec())
    } else {
        None
    };
    let snapshot = QdqWeightSnapshot {
        shape: shape.clone(),
        dtype: qt.dtype,
        granularity: qt.granularity,
        gran_axis: qt.gran_axis,
        group_size: qt.group_size,
        data,
        scales,
        zero_points,
        channel_scales,
    };
    if owned {
        crate::quantize::nsl_qtensor_release(host_qt);
    }

    let out_shape = shape_of(NslTensor::from_ptr_ref(out_ptr));
    with_graph(|graph| {
        graph.keep(x_ptr);
        graph.keep(out_ptr);
        let q_id = graph.alloc_synth_id();
        let deq_id = graph.alloc_synth_id();
        graph.qdq_weights.insert(q_id, snapshot);

        let deq_node_idx = graph.ops.len();
        graph.ptr_to_node.insert(deq_id, deq_node_idx);
        graph.ops.push(TraceOp {
            op_type: OpType::DequantizeLinear,
            input_ptrs: vec![q_id],
            output_ptr: deq_id,
            output_shape: shape,
            attributes: vec![],
        });

        let mm_node_idx = graph.ops.len();
        graph.ptr_to_node.insert(out_ptr, mm_node_idx);
        graph.ops.push(TraceOp {
            op_type: OpType::MatMul,
            input_ptrs: vec![x_ptr, deq_id],
            output_ptr: out_ptr,
            output_shape: out_shape,
            attributes: vec![],
        });
    });
}

/// Note that `ptr` holds values the program states, which can be written into
/// the file as they are.
pub fn record_constant(ptr: i64) {
    if is_tracing() {
        with_graph(|graph| {
            graph.keep(ptr);
            graph.constants.insert(ptr);
        });
    }
}

/// Stop if the program reads a number out of a tensor whose value depends on
/// the model's input: whatever it does with the number, the file would hold
/// what the example input gave.
pub fn refuse_read(ptr: i64) {
    if !is_tracing() {
        return;
    }
    let mut depends = false;
    with_graph(|graph| {
        depends = graph.inputs.iter().any(|(input, _)| *input == ptr)
            || (NslTensor::from_ptr_ref(ptr).traced != 0 && !graph.constants.contains(&ptr));
    });
    if depends {
        refuse("`forward` reads a number out of a tensor that depends on its input (`.item()` or an index)");
    }
}

/// Stop if the program writes into a tensor, which the trace does not see.
/// One it is still building (a mask, element by element) may be written until
/// an op has read it.
pub fn refuse_write(ptr: i64) {
    if !is_tracing() {
        return;
    }
    let mut unread = false;
    with_graph(|graph| {
        unread = graph.constants.contains(&ptr) && !graph.ops.iter().any(|op| op.input_ptrs.contains(&ptr));
    });
    if !unread {
        refuse("`forward` writes into an existing tensor");
    }
}

fn refuse(what: &str) -> ! {
    crate::fatal::die(crate::fatal::Fatal::Unsupported, &format!("to_onnx: {what}, which cannot be exported"))
}

// ─────────────────────────────────────────────────────────────────────────────
// FFI functions
// ─────────────────────────────────────────────────────────────────────────────

/// Start tracing: set TRACING=true and initialise a fresh TraceGraph.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_trace_start() {
    let mut guard = TRACE_GRAPH.lock().expect("TRACE_GRAPH mutex poisoned");
    *guard = Some(TraceGraph::default());
    // Enable tracing after the graph is initialised so that any concurrent
    // callers that race on the flag will see a valid graph.
    TRACING.store(true, Ordering::SeqCst);
}

/// Register a tensor pointer + name as a graph input.
///
/// `name_ptr` must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_trace_register_input(tensor_ptr: i64, name_ptr: i64) {
    let name = unsafe { std::ffi::CStr::from_ptr(name_ptr as *const std::ffi::c_char) };
    let name = name.to_string_lossy().into_owned();
    with_graph(|graph| {
        graph.keep(tensor_ptr);
        graph.inputs.push((tensor_ptr, name));
    });
}

/// Register a tensor pointer + name as a graph output.
///
/// `name_ptr` must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_trace_register_output(tensor_ptr: i64, name_ptr: i64) {
    let name = unsafe { std::ffi::CStr::from_ptr(name_ptr as *const std::ffi::c_char) };
    let name = name.to_string_lossy().into_owned();
    with_graph(|graph| {
        graph.keep(tensor_ptr);
        graph.outputs.push((tensor_ptr, name));
    });
}

/// Stop tracing: set TRACING=false, take the graph out of the Mutex, box it,
/// and return its raw pointer as an i64.  Returns 0 if no trace was active.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_trace_stop() -> i64 {
    // Disable tracing first so concurrent calls stop recording.
    TRACING.store(false, Ordering::SeqCst);
    let mut guard = TRACE_GRAPH.lock().expect("TRACE_GRAPH mutex poisoned");
    match guard.take() {
        Some(graph) => Box::into_raw(Box::new(graph)) as i64,
        None => 0,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tensor::creation::tensor_from_shape_list;
    use crate::tensor::{nsl_tensor_add, nsl_tensor_relu};
    use std::sync::{Mutex as StdMutex, PoisonError};

    // Serialise all trace tests because they share global mutable state.
    static TEST_LOCK: StdMutex<()> = StdMutex::new(());

    pub(crate) fn full(shape: &[i64], value: f64) -> i64 {
        let list = crate::list::nsl_list_new();
        shape.iter().for_each(|&d| crate::list::nsl_list_push(list, d));
        let t = tensor_from_shape_list(list, value);
        crate::list::nsl_list_free(list);
        t
    }

    /// What `to_onnx` records when the model is `forward` and its input `x`.
    pub(crate) fn traced(x: i64, forward: impl FnOnce(i64) -> i64) -> Box<TraceGraph> {
        let _guard = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        TRACE_GRAPH.clear_poison();
        TRACE_TEST_RECORDING.with(|c| c.set(true));
        nsl_trace_start();
        nsl_trace_register_input(x, c"input".as_ptr() as i64);
        let out = forward(x);
        nsl_trace_register_output(out, c"output".as_ptr() as i64);
        nsl_tensor_free(out);
        let graph = nsl_trace_stop();
        TRACE_TEST_RECORDING.with(|c| c.set(false));
        unsafe { Box::from_raw(graph as *mut TraceGraph) }
    }

    #[test]
    fn a_trace_names_its_ops_inputs_and_outputs() {
        let (x, w) = (full(&[2, 3], 1.0), full(&[3], 2.0));
        let graph = traced(x, |x| {
            let sum = nsl_tensor_add(x, w, 0);
            let out = nsl_tensor_relu(sum);
            nsl_tensor_free(sum);
            out
        });
        let ops: Vec<_> = graph.ops.iter().map(|op| op.op_type).collect();
        assert_eq!(ops, [OpType::Add, OpType::Relu]);
        assert_eq!(graph.ops[0].input_ptrs, [x, w]);
        assert_eq!(graph.ops[0].output_shape, [2, 3]);
        assert_eq!(graph.ops[1].input_ptrs, [graph.ops[0].output_ptr]);
        assert_eq!(graph.inputs, [(x, "input".to_string())]);
        assert_eq!(graph.outputs, [(graph.ops[1].output_ptr, "output".to_string())]);
        assert!(!graph.ptr_to_node.contains_key(&w), "a weight is no op's result");
        drop(graph);
        nsl_tensor_free(x);
        nsl_tensor_free(w);
    }

    /// The program frees each intermediate after its last use. The trace held
    /// only the address, which the next op's result then got: two values had
    /// one name, and reading a freed one ended the program.
    #[test]
    fn a_trace_keeps_the_tensors_it_names() {
        let x = full(&[4], 1.0);
        let graph = traced(x, |x| {
            let mut last = nsl_tensor_add(x, x, 0);
            for _ in 0..8 {
                let next = nsl_tensor_add(last, x, 0);
                nsl_tensor_free(last);
                last = next;
            }
            last
        });
        let mut results: Vec<i64> = graph.ops.iter().map(|op| op.output_ptr).collect();
        results.sort_unstable();
        results.dedup();
        assert_eq!(results.len(), 9, "every result has a name of its own");
        let refs = |ptr: i64| NslTensor::from_ptr_ref(ptr).refcount.load(Ordering::SeqCst);
        assert!(results.iter().all(|&ptr| refs(ptr) >= 1));
        assert!(refs(x) > 1);
        drop(graph);
        assert_eq!(refs(x), 1, "the graph gives its references back");
        nsl_tensor_free(x);
    }

    /// An op that may reuse its operand's memory must not while tracing.
    #[test]
    fn a_relinquished_operand_is_not_written_over() {
        let x = full(&[4], -1.0);
        let graph = traced(x, |x| {
            let sum = nsl_tensor_add(x, x, 0);
            nsl_tensor_add(sum, x, crate::tensor::fbip_flags::RELINQUISH_A)
        });
        assert_eq!(graph.ops.len(), 2);
        assert_ne!(graph.ops[0].output_ptr, graph.ops[1].output_ptr);
        drop(graph);
        nsl_tensor_free(x);
    }

    // `TRACE_TEST_RECORDING` must be thread-local: an op that a parallel test
    // runs during a trace test's recording must not be recorded.
    #[test]
    fn a_parallel_test_is_not_recorded() {
        let x = full(&[4], 1.0);
        let graph = traced(x, |x| {
            assert!(is_tracing());
            std::thread::spawn(move || {
                assert!(!is_tracing());
                nsl_tensor_free(nsl_tensor_add(x, x, 0));
            })
            .join()
            .expect("the worker thread must not panic");
            nsl_tensor_relu(x)
        });
        assert_eq!(graph.ops.len(), 1);
        assert_eq!(graph.ops[0].op_type, OpType::Relu);
        drop(graph);
        nsl_tensor_free(x);
    }
}

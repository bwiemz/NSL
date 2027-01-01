//! Tensor module — NslTensor struct, core utilities, and re-exports of all sub-modules.

pub mod creation;
pub mod arithmetic;
pub mod reduction;
pub mod shape_ops;
pub mod activation;
pub mod trig;
pub mod ad_ops;
pub mod fbip_flags;
pub mod fused_chain;
pub mod precision_cast;
pub mod array_ops;
pub mod int8_blockwise;
pub(crate) mod extreme;
pub(crate) mod halfprec;
pub(crate) mod host_bytes;
pub(crate) mod int_ops;
pub(crate) mod strided_copy;
#[cfg(test)]
mod alias_tests;
#[cfg(test)]
mod elementwise_tests;
#[cfg(test)]
mod kernel_tests;
#[cfg(test)]
mod parallel_tests;
#[cfg(test)]
mod transcendental_tests;

// Re-export everything from sub-modules so the public API is unchanged.
pub use creation::*;
pub use arithmetic::*;
pub use reduction::*;
pub use shape_ops::*;
pub use activation::*;
pub use trig::*;
pub use ad_ops::*;
pub use fused_chain::*;
pub use array_ops::*;

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI64, AtomicU8, Ordering};
#[cfg(unix)]
use std::sync::atomic::AtomicUsize;

use crate::autodiff;
use crate::elementwise::{self, Float, Kernel, CHEAP};
use crate::list::{nsl_list_new, nsl_list_push, NslList};
use crate::par::{self, Shared};
use crate::memory::{checked_alloc, checked_alloc_zeroed, checked_free};

// ---------------------------------------------------------------------------
// FBIP (Functional But In-Place) metrics — enabled by NSL_FBIP_TRACE=1
// ---------------------------------------------------------------------------
static FBIP_REUSE_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FBIP_ALLOC_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// ELTLS instrumentation: counts how many times `nsl_tensor_free_if_valid`
/// actually freed a valid tensor. Goal: zero for training hot path after
/// full ELTLS rollout — proves no tensor escaped producer-site tracking.
static NSL_DEBUG_EPILOG_FREE_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn fbip_record_reuse() {
    FBIP_REUSE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
pub(crate) fn fbip_record_alloc() {
    FBIP_ALLOC_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// In-place suppression guard (source-AD primal preservation)
// ---------------------------------------------------------------------------
// Tape-AD blocks FBIP in-place mutation while the tape is recording, so a
// forward op never
// overwrites a value the backward still needs. Source-AD builds no tape, so
// without an equivalent guard a forward op with a uniquely-owned input (e.g.
// `silu(x)` in `grad(x): sum(silu(x))`) would mutate that input in place —
// corrupting the saved primal for input-reading adjoints (silu/gelu/relu/abs;
// output-reading sigmoid/tanh are unaffected since they read the result).
//
// This depth counter is raised around the source-AD FORWARD pass only (the
// adjoint pass leaves it clear so backward FBIP still reclaims memory). It is a
// counter, not a bool, so nested grad blocks compose. Thread-local to match the
// tape and the single-threaded execution of a compiled grad block.
thread_local! {
    static INPLACE_SUPPRESS_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// True while FBIP in-place mutation is suppressed (source-AD forward pass).
///
/// Note: the guard is intentionally cleared before the adjoint pass, so CCR
/// activation *recompute* during backward runs unsuppressed. That is safe in the
/// common case (recomputed inputs are model params / refcount > 1), but a future
/// `--checkpoint-blocks` path that recomputes a uniquely-owned input feeding an
/// input-reading activation would need the guard raised around the recompute too.
/// Currently unreferenced: its only consumers were the (permanently
/// disabled) refcount-elision predicates. Kept — source-AD still emits the
/// paired nsl_set_inplace_suppressed scopes, and any future compiler-proven
/// in-place path must consult this guard again.
// Deliberately unreferenced: its only consumers were the (permanently
// disabled) refcount-elision predicates. Source-AD still emits the paired
// `nsl_set_inplace_suppressed` scopes, so any future compiler-proven
// in-place path must consult this guard again.
#[allow(dead_code)]
#[inline]
pub(crate) fn inplace_suppressed() -> bool {
    INPLACE_SUPPRESS_DEPTH.with(|c| c.get() > 0)
}

/// Enter (`on != 0`) or leave (`on == 0`) the in-place-suppression scope.
/// Emitted by source-AD around its forward primal lowering. Paired inc/dec so
/// nested grad blocks compose; the leave saturates at zero.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_set_inplace_suppressed(on: i64) {
    INPLACE_SUPPRESS_DEPTH.with(|c| {
        let d = c.get();
        c.set(if on != 0 { d + 1 } else { d.saturating_sub(1) });
    });
}

// ---------------------------------------------------------------------------
// Tensor scope — lightweight arena for training loops
// ---------------------------------------------------------------------------
// Tracks all tensors allocated since scope_begin. scope_end frees any with
// refcount==1 (temporaries). Tensors still referenced (model weights, outputs
// explicitly kept) survive because their refcount > 1.
thread_local! {
    // Using UnsafeCell for zero-overhead scope tracking (no RefCell borrow checks).
    // Safety: single-threaded access guaranteed by thread_local + no reentrancy during push.
    static TENSOR_SCOPE: Cell<*mut Vec<i64>> = const { Cell::new(std::ptr::null_mut()) };
}

/// Register a newly-allocated tensor with the active scope (if any).
#[inline]
pub(crate) fn scope_track(tensor_ptr: i64) {
    TENSOR_SCOPE.with(|s| {
        let ptr = s.get();
        if !ptr.is_null() {
            unsafe { (*ptr).push(tensor_ptr) };
        }
    });
}

// ---------------------------------------------------------------------------
// Global training mode (thread-local)
// ---------------------------------------------------------------------------
thread_local! {
    static TRAINING_MODE: Cell<bool> = const { Cell::new(false) };
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_set_training_mode(mode: i8) {
    TRAINING_MODE.with(|t| t.set(mode != 0));
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_is_training() -> i8 {
    TRAINING_MODE.with(|t| t.get() as i8)
}

/// Magic marker for live NslTensor instances ("NSLT" in ASCII) and the
/// poison written into the field when a tensor is freed — declared in
/// `nsl_abi::wire::tensor` (A3), re-exported at the historical names.
pub use nsl_abi::wire::tensor::{FREED as TENSOR_FREED, MAGIC as TENSOR_MAGIC};

/// Why [`NslTensor::check_handle`] rejected a handle.
enum BadHandle {
    /// The handle is 0.
    Null,
    /// The handle cannot name an `NslTensor` whatever memory holds: it is in
    /// the first page, or it is not 8-aligned (the struct's first pointer
    /// field forces 8). Reported before the magic is read, because reading
    /// it at such an address is what would fault.
    Implausible,
    /// The handle addresses readable memory whose first word is not the live
    /// magic.
    Magic(u32),
}

/// Fatal path of [`NslTensor::from_ptr`] and [`NslTensor::from_ptr_ref`].
/// Out of line so the check itself stays a load and a branch at every one of
/// the ~1180 call sites.
///
/// Aborts rather than panics: the callers are `extern "C"` frames a panic
/// cannot unwind through (it would abort anyway, after a second backtrace),
/// and abort is what the neighbouring null-handle checks (`nsl_tensor_clone`)
/// and `assert.rs` do. `RUST_BACKTRACE=1` adds the Rust backtrace, which is
/// the fastest way to find the op that was handed the stale handle.
#[cold]
#[inline(never)]
fn bad_handle(ptr: i64, why: BadHandle) -> ! {
    use std::io::Write;
    let what = match why {
        BadHandle::Null => "null handle: the value is `none`, or was never assigned \
                            (test it with `!= none` before using it)"
            .to_string(),
        BadHandle::Implausible => {
            "not an address a tensor can live at (first page, or not 8-aligned)".to_string()
        }
        BadHandle::Magic(TENSOR_FREED) => {
            "use-after-free: this tensor was already freed".to_string()
        }
        BadHandle::Magic(m) => {
            format!("not a tensor (magic 0x{m:08X}, expected 0x{TENSOR_MAGIC:08X})")
        }
    };
    crate::nsl_log!(WARN, "nsl", "nsl: invalid tensor handle 0x{ptr:X}: {what}");
    if std::env::var_os("RUST_BACKTRACE").is_some_and(|v| v != "0") {
        crate::nsl_log!(ERROR, "tensor", "{}", std::backtrace::Backtrace::force_capture());
    }
    let _ = std::io::stderr().flush();
    std::process::abort();
}

/// Whether `to_onnx` is recording the ops being run.
#[inline]
pub(crate) fn is_tracing() -> bool {
    #[cfg(feature = "interop")]
    {
        crate::trace::is_tracing()
    }
    #[cfg(not(feature = "interop"))]
    {
        false
    }
}

#[repr(C)]
pub struct NslTensor {
    pub(crate) magic: u32,          // MUST be first — 0x4E534C54 ("NSLT") when live, 0x0000DEAD after free
    /// [`TENSOR_GUARD`], in what would be padding, so that a str that begins
    /// with the magic's bytes is not taken for a tensor (a dict key).
    pub(crate) guard: u32,
    pub(crate) data: *mut c_void,   // Opaque: CPU f64 or GPU f32
    pub(crate) shape: *mut i64,
    pub(crate) strides: *mut i64,
    pub(crate) ndim: i64,
    pub(crate) len: i64,
    pub(crate) refcount: AtomicI64,
    pub(crate) device: u8,          // 0 = CPU, 1+ = CUDA device ID
    pub(crate) dtype: u16,          // 0 = f64, 1 = f32; 256+ = custom user-defined dtypes
    pub(crate) owns_data: u8,       // 1 = heap-owned (free on drop), 0 = borrowed/mmap
    /// i64 pointer to the NslTensor that owns this tensor's data buffer.
    /// 0 means this tensor owns its own data. Non-zero means this is a view.
    /// When this tensor is freed, the owner's refcount is decremented.
    pub(crate) data_owner: i64,
    /// 1 = data is an offset into a GPU memory slab (do NOT free individually).
    /// The slab is freed once at program exit via nsl_slab_destroy.
    pub(crate) slab_managed: u8,
    /// 1 = created while `to_onnx` was recording. An op whose operand is one
    /// of these and was neither recorded nor a constant cannot be exported.
    pub(crate) traced: u8,
    /// [`FIELD_RECORDED`] and [`LENT_UNCOUNTED`].
    pub(crate) field_flags: AtomicU8,
    /// Monotonic ID assigned during tape recording (0 = unassigned).
    /// Decouples tensor identity from memory address for safe intermediate cleanup.
    pub(crate) tape_id: i64,
}

/// The word after the magic number: bytes that no UTF-8 text holds.
pub(crate) const TENSOR_GUARD: u32 = u32::MAX;

pub const NSL_TENSOR_DATA_OFFSET: usize = std::mem::offset_of!(NslTensor, data);
// The ABI declares this offset as a number (`nsl_abi::wire::tensor::DATA_OFFSET`)
// and codegen addresses the header by it; the struct above is the runtime's
// half of that contract, so the two are pinned to each other here (A3).
const _: () = assert!(NSL_TENSOR_DATA_OFFSET == nsl_abi::wire::tensor::DATA_OFFSET);

// ---------------------------------------------------------------------------
// Canonical built-in dtype IDs — the `NslTensor.dtype` (u16) wire tags.
//
// The single source of truth is `nsl_abi::wire::dtype` (roadmap A3); the
// tags are re-exported here at their historical paths so every
// `crate::tensor::DTYPE_*` reader is unchanged. Other modules that must speak these tags (tensor_parallel::collective,
// codegen::cpdt_precision_exec, dlpack, ...) are pinned to these values by
// compile-time `assert!`s; the golden `dtype_abi_lock` test below fails loudly
// if any tag moves. Add new tags at the next free slot — DO NOT reuse a value.
//
// P0.4 dtype/ABI cleanup (P4 item 16): both historical tag collisions are
// RESOLVED —
//   * i32 token tensors now carry their own tag, `DTYPE_I32` (9). Tag 4 means
//     DTYPE_INT8 and nothing else. The DataLoader, the CPU tensor factory,
//     the *i32 readers in this file, and the i32-index GPU kernels all key on
//     DTYPE_I32. `dtype_element_size(DTYPE_INT8)` is the true int8 width (1 B).
//   * The C API (`NslTensorDesc.dtype`) uses THIS canonical tag space verbatim
//     — no inverted 0=f32/1=f64 convention. `c_api::{capi_dtype_to_nsl,
//     nsl_dtype_to_capi}` survive only as validating identity chokepoints.
// See the `dtype_abi_lock` test, which pins both properties.
// ---------------------------------------------------------------------------
pub use nsl_abi::wire::dtype::{
    DTYPE_BF16, DTYPE_CUSTOM_START, DTYPE_F32, DTYPE_F64, DTYPE_FP16, DTYPE_FP8E4M3,
    DTYPE_FP8E5M2, DTYPE_I32, DTYPE_INT8, DTYPE_INT8_BLOCKWISE, DTYPE_U16_SEGMENT,
    DTYPE_U16_TOKEN,
};

/// Refuse a binary op on two tensors of different dtypes (C5 step 4). Called
/// at the entry of each op, before any device reconciliation, so the message
/// names the op and both dtypes whichever arm would have run. Gated per op by
/// `nsl-runtime/tests/mixed_dtype_refusal.rs`.
#[inline]
pub(crate) fn require_same_dtype(op: &str, a: i64, b: i64) {
    let (da, db) = (NslTensor::from_ptr_ref(a).dtype, NslTensor::from_ptr_ref(b).dtype);
    if da != db {
        crate::fatal::mixed_dtypes(op, da, db);
    }
}

/// [`require_same_dtype`] for the learned scale and shift of `layernorm` and
/// `rmsnorm`, with PyTorch's one exception on the CPU: an f16 or bf16 input
/// takes f32 parameters. The norm is computed in f32 and has the input's
/// dtype; the parameters' gradients are f32.
fn require_norm_dtypes<const N: usize>(op: &str, input: i64, params: [i64; N]) {
    let x = NslTensor::from_ptr_ref(input);
    let f32_on_host = |p: i64| {
        let t = NslTensor::from_ptr_ref(p);
        t.dtype == DTYPE_F32 && t.device == 0
    };
    if x.device == 0 && halfprec::is_half(x.dtype) && params.into_iter().all(f32_on_host) {
        return;
    }
    for p in params {
        require_same_dtype(op, input, p);
    }
}

/// Refuse a tensor that a float-only layer op cannot read. Their kernels take
/// f32 and f64 (f16 and bf16 are widened first) and read anything else as one
/// of those, which panicked on the integer ids a `DataLoader` gives.
pub(crate) fn require_float_input(op: &str, input: i64) {
    let dtype = NslTensor::from_ptr_ref(input).dtype;
    if matches!(dtype, DTYPE_F32 | DTYPE_F64) || halfprec::is_half(dtype) {
        return;
    }
    let hint = if dtype == DTYPE_I32 { " (`x + 0.0` converts it to f32)" } else { "" };
    crate::fatal::die(
        crate::fatal::Fatal::UnsupportedDtype,
        &format!(
            "nsl: {op} needs a float tensor, but its input is {}{hint}",
            crate::checkpoint::checkpoint_dtype_name(dtype)
        ),
    );
}

/// Refuse a learned weight or bias that does not hold exactly `len` values, one
/// for each column the op normalises. The kernels read `len` consecutive
/// values from it, so a shorter one was read out of bounds and a longer one
/// was cut off without a word. Its shape is free; a view is for the caller to
/// copy first (`with_row_major`), so that the values are read in index order.
pub(crate) fn require_param_len(op: &str, what: &str, param: i64, len: i64) {
    let t = NslTensor::from_ptr_ref(param);
    if t.len != len {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!(
                "nsl: {op} shape mismatch -- the {what} has shape {:?}, but the input needs {len} values there",
                get_shape_vec(t)
            ),
        );
    }
}

/// The size of the last dimension, over which `op` normalises.
fn last_dim(op: &str, input: i64) -> i64 {
    let shape = get_shape_vec(NslTensor::from_ptr_ref(input));
    let Some(&n) = shape.last() else {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!("nsl: {op} needs an input of at least 1 dimension (got a 0-d tensor)"),
        );
    };
    n
}

/// What `layernorm` and `rmsnorm` ask of their operands, checked before either
/// device's kernel reads them.
fn require_norm_operands<const N: usize>(op: &str, ffi: &str, input: i64, params: [(&str, i64); N]) {
    require_float_input(op, input);
    require_norm_dtypes(ffi, input, params.map(|(_, p)| p));
    let n = last_dim(op, input);
    for (what, p) in params {
        require_param_len(op, what, p, n);
    }
}

#[inline]
pub(crate) fn assert_elementwise_byte_copy(dtype: u16, op: &str) {
    if dtype < DTYPE_CUSTOM_START {
        return;
    }

    let supported = get_registry().get(&dtype).is_some_and(|info| {
        info.block_size == 0
            || (info.block_size == 1 && info.packed_block_size == info.element_size)
    });

    assert!(
        supported,
        "{op}: block-packed custom dtype {} is not supported by this byte-copy path",
        dtype,
    );
}

#[inline(always)]
pub(crate) fn dtype_element_size(dtype: u16) -> usize {
    match dtype {
        DTYPE_F64 => std::mem::size_of::<f64>(),
        DTYPE_F32 => std::mem::size_of::<f32>(),
        DTYPE_FP16 | DTYPE_BF16 | DTYPE_U16_TOKEN | DTYPE_U16_SEGMENT => std::mem::size_of::<u16>(),
        DTYPE_INT8 | DTYPE_FP8E4M3 | DTYPE_FP8E5M2 | DTYPE_INT8_BLOCKWISE => std::mem::size_of::<i8>(),
        DTYPE_I32 => std::mem::size_of::<i32>(),  // i32 token IDs
        _ => custom_dtype_element_size(dtype),
    }
}

/// The user-defined tags, and the refusal of unknown ones. Kept out of line so
/// that the built-in tags inline into element loops and size computations.
#[inline(never)]
fn custom_dtype_element_size(dtype: u16) -> usize {
    if dtype >= DTYPE_CUSTOM_START {
        return get_registry().get(&dtype).map(|info| info.element_size).unwrap_or(1);
    }
    crate::fatal::die(crate::fatal::Fatal::UnsupportedDtype, &format!("unknown dtype {}", dtype))
}

/// Convert IEEE 754 half-precision (f16) bits to f32.
/// Dedicated bit-twiddling fallback so callers can read f16 tensors on
/// hosts where the `half` crate isn't compiled in (e.g. `--features cuda`
/// without `--features interop`). Handles subnormals, NaN, and ±Inf.
#[inline]
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    if exp == 0 {
        // Zero or subnormal: `mant` steps of 2^-24, which f32 holds exactly.
        let magnitude = mant as f32 * (1.0 / 16_777_216.0);
        f32::from_bits(sign | magnitude.to_bits())
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let f_exp = (exp + 127 - 15) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

/// Convert f32 to IEEE 754 half-precision (f16) bits.
///
/// # CFTP v7 follow-on — RTE + NaN preservation
///
/// Delegates to `half::f16::from_f32`, which is IEEE-754 default
/// round-to-nearest-even and bit-identical to PTX `cvt.rn.f16.f32`.
/// This closes adversarial-review findings 2 (CPU vs GPU divergence),
/// 7 (one-sided bias up to one full unit roundoff), 8 (NaN silently
/// flushed to ±Inf — previous implementation tested `exp >= 143` first
/// which covered both finite overflow AND `exp == 255` non-finite),
/// and 10 (denormal range divergence).
///
/// Concrete previously-buggy cases now correct:
/// * `f32::NAN` → quiet f16 NaN (was f16 +Inf 0x7C00)
/// * f32 0x3F80FFFF → 0x3C01 (RTE, was 0x3C00 truncating)
/// * f32 0x387FFFFF → 0x0400 (smallest normal RTE up-round, was 0x03FF)
///
/// Saturates to ±Inf on overflow, flushes to zero on underflow (same
/// IEEE-754 boundary semantics as PTX cvt.rn).
#[inline]
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
    half::f16::from_f32(val).to_bits()
}

/// Convert bfloat16 bits to f32 — bf16 is just the top 16 bits of f32.
#[inline]
pub(crate) fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert f32 to bf16 bits.
///
/// # CFTP v7 follow-on — RTE + NaN preservation
///
/// Delegates to `half::bf16::from_f32`, which is IEEE-754 default
/// round-to-nearest-even and bit-identical to PTX `cvt.rn.bf16.f32`.
/// This closes adversarial-review findings 2 (CPU vs GPU divergence),
/// 7 (truncation bias), 8 (signaling NaNs whose payload sat in the low
/// 16 mantissa bits collapsed to bf16 +Inf), and 10 (f32 denormals
/// flushed to zero asymmetrically vs GPU).
///
/// Concrete previously-buggy cases now correct:
/// * `f32::from_bits(0x7F800001)` (sNaN with low-16 payload) → quiet
///   bf16 NaN (was bf16 +Inf 0x7F80)
/// * f32 = 0x3F80FFFF → 0x3F81 (RTE, was 0x3F80 truncating)
#[inline]
pub(crate) fn f32_to_bf16_bits(val: f32) -> u16 {
    half::bf16::from_f32(val).to_bits()
}

/// Metadata for a user-defined custom datatype
pub struct CustomDtypeInfo {
    pub id: u16,
    pub name: String,
    pub bit_width: u8,
    pub block_size: u32,           // 0 = element-wise, >0 = block format
    pub element_size: usize,       // bytes per packed ELEMENT (ceil(bits/8))
    pub packed_block_size: usize,  // bytes per packed BLOCK -- 0 for element-wise
    pub pack_fn: Option<*const c_void>,
    pub unpack_fn: Option<*const c_void>,
}

// SAFETY: function pointers are set once at startup, read-only after.
unsafe impl Send for CustomDtypeInfo {}
unsafe impl Sync for CustomDtypeInfo {}

/// Registry uses OnceLock -- initialized once at startup, read-only after.
static CUSTOM_DTYPE_REGISTRY: OnceLock<HashMap<u16, CustomDtypeInfo>> = OnceLock::new();

fn get_registry() -> &'static HashMap<u16, CustomDtypeInfo> {
    static EMPTY: std::sync::LazyLock<HashMap<u16, CustomDtypeInfo>> =
        std::sync::LazyLock::new(HashMap::new);
    CUSTOM_DTYPE_REGISTRY.get().unwrap_or(&EMPTY)
}

thread_local! {
    static STAGING_REGISTRY: std::cell::RefCell<HashMap<u16, CustomDtypeInfo>>
        = std::cell::RefCell::new(HashMap::new());
}

/// Register a custom datatype. Called by codegen-generated init code at startup.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_register_custom_dtype(
    id: i64,
    name_ptr: i64,
    name_len: i64,
    bit_width: i64,
    block_size: i64,
    packed_block_size: i64,
    pack_fn: i64,
    unpack_fn: i64,
) {
    let id = id as u16;
    let bit_width = bit_width as u8;
    let block_size = block_size as u32;
    let packed_block_size = packed_block_size as u32;
    let name_ptr = name_ptr as *const u8;
    let pack_fn = pack_fn as *const c_void;
    let unpack_fn = unpack_fn as *const c_void;

    // RISKY-3 fix: guard against null name_ptr or negative name_len
    if name_ptr.is_null() || name_len <= 0 {
        return;
    }
    let name = unsafe {
        let slice = std::slice::from_raw_parts(name_ptr, name_len as usize);
        String::from_utf8_lossy(slice).into_owned()
    };
    let info = CustomDtypeInfo {
        id,
        name,
        bit_width,
        block_size,
        element_size: (bit_width as usize).div_ceil(8),
        packed_block_size: if block_size > 0 { packed_block_size as usize } else { 0 },
        pack_fn: if pack_fn.is_null() { None } else { Some(pack_fn) },
        unpack_fn: if unpack_fn.is_null() { None } else { Some(unpack_fn) },
    };

    STAGING_REGISTRY.with(|r| r.borrow_mut().insert(id, info));
}

/// Called once after all registrations. Moves staging -> OnceLock.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_finalize_dtype_registry() {
    STAGING_REGISTRY.with(|r| {
        let entries = std::mem::take(&mut *r.borrow_mut());
        if !entries.is_empty() {
            let _ = CUSTOM_DTYPE_REGISTRY.set(entries);
        }
    });
}

impl NslTensor {
    /// Construct a new NslTensor, always setting `magic = TENSOR_MAGIC` and `refcount = 1`.
    /// This is the ONLY correct way to create an NslTensor — do not use struct literal syntax.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        data: *mut c_void,
        shape: *mut i64,
        strides: *mut i64,
        ndim: i64,
        len: i64,
        device: u8,
        dtype: u16,
        owns_data: u8,
        data_owner: i64,
    ) -> Self {
        Self {
            magic: TENSOR_MAGIC,
            guard: TENSOR_GUARD,
            data,
            shape,
            strides,
            ndim,
            len,
            refcount: AtomicI64::new(1),
            device,
            dtype,
            owns_data,
            data_owner,
            slab_managed: 0,
            traced: is_tracing() as u8,
            field_flags: AtomicU8::new(0),
            tape_id: 0,
        }
    }

    /// Turn a handle that compiled code (or another runtime op) passed in
    /// back into the tensor it names.
    ///
    /// The magic check is a real check, in release builds too. Every
    /// `extern "C"` tensor op is an entry point for a handle the compiler
    /// cannot type-check, and a stale or wrong-type handle used to be silent
    /// UB outside debug builds; now it is one load-and-compare of a field the
    /// op is about to read anyway, and a fatal diagnostic that says which
    /// handle and whether it was a freed tensor (the free path poisons the
    /// magic with `TENSOR_FREED`) or never a tensor at all.
    ///
    /// The magic is read through the raw pointer, so no reference to the
    /// struct exists until the handle has passed.
    #[inline]
    pub(crate) fn from_ptr(ptr: i64) -> &'static mut NslTensor {
        Self::check_handle(ptr);
        unsafe { &mut *(ptr as *mut NslTensor) }
    }

    /// Shared-reference twin of [`from_ptr`](Self::from_ptr) for the ops that
    /// only read the tensor. Same check; replaces the bare
    /// `unsafe { &*(ptr as *const NslTensor) }` that used to skip it.
    #[inline]
    pub(crate) fn from_ptr_ref(ptr: i64) -> &'static NslTensor {
        Self::check_handle(ptr);
        unsafe { &*(ptr as *const NslTensor) }
    }

    /// Null, plausibility, then magic — in that order, because each step is
    /// what makes the next one's memory access defined.
    ///
    /// The plausibility test is the pair `nsl_tensor_free_if_valid` applies
    /// before its own raw magic probe:
    /// below the first page nothing can be mapped, and an `NslTensor` begins
    /// with `u32` + `*mut c_void`, so its address is always 8-aligned. A
    /// handle failing either is not a tensor whatever the memory says, and
    /// reading a `u32` there is exactly what would fault — turning the
    /// diagnostic this exists to print into a bare SIGSEGV. It cannot rule
    /// out every unmapped address (nothing short of a syscall can), but it
    /// covers the shape a mis-read scalar field actually takes.
    #[inline]
    fn check_handle(ptr: i64) {
        if ptr == 0 {
            bad_handle(ptr, BadHandle::Null);
        }
        if (ptr as u64) < 0x10000 || !(ptr as usize).is_multiple_of(8) {
            bad_handle(ptr, BadHandle::Implausible);
        }
        // `magic` is the first field of a `#[repr(C)]` struct, so it sits at
        // offset 0 of the allocation the handle names.
        let magic = unsafe { (ptr as *const u32).read() };
        if magic != TENSOR_MAGIC {
            bad_handle(ptr, BadHandle::Magic(magic));
        }
    }

    /// Finalize a boxed tensor: convert to raw pointer, register with scope, return i64.
    #[inline]
    pub(crate) fn publish(tensor: Box<NslTensor>) -> i64 {
        let bytes = (tensor.len as usize) * tensor.element_size();
        let device = tensor.device;
        crate::math::track_alloc(bytes);
        if device > 0 {
            debug_track_gpu_alloc(bytes);
        }
        let ptr = Box::into_raw(tensor) as i64;
        if tensor_trace_on() {
            let t = NslTensor::from_ptr(ptr);
            crate::nsl_log!(INFO, "tensor-trace", 
                "[tensor-trace] new t={:#x} data={:p} len={} ndim={} dev={} owner={:#x}",
                ptr, t.data, t.len, t.ndim, t.device, t.data_owner
            );
        }
        scope_track(ptr);
        ptr
    }

    #[inline]
    pub(crate) fn data_f64(&self) -> *mut f64 {
        assert_eq!(self.dtype, 0, "data_f64() called on non-f64 tensor (dtype={})", self.dtype);
        self.data as *mut f64
    }

    #[inline]
    pub(crate) fn data_f32(&self) -> *mut f32 {
        assert_eq!(self.dtype, 1, "data_f32() called on non-f32 tensor (dtype={})", self.dtype);
        self.data as *mut f32
    }

    // same dtype-accessor family as `data_f16_bits` above
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn data_i32(&self) -> *mut i32 {
        assert_eq!(
            self.dtype, DTYPE_I32,
            "data_i32() called on non-i32 tensor (dtype={})", self.dtype,
        );
        self.data as *mut i32
    }

    #[inline]
    pub(crate) fn read_scalar_as_f64(&self, offset: usize) -> f64 {
        match self.dtype {
            DTYPE_I32 => unsafe { *(self.data as *const i32).add(offset) as f64 },
            DTYPE_U16_TOKEN => unsafe { *(self.data as *const u16).add(offset) as f64 },
            DTYPE_FP16 => {
                let bits = unsafe { *(self.data as *const u16).add(offset) };
                f16_bits_to_f32(bits) as f64
            }
            DTYPE_BF16 => {
                let bits = unsafe { *(self.data as *const u16).add(offset) };
                bf16_bits_to_f32(bits) as f64
            }
            1 => unsafe { *self.data_f32().add(offset) as f64 },
            0 => unsafe { *self.data_f64().add(offset) },
            _ => crate::fatal::die(crate::fatal::Fatal::UnsupportedDtype, &format!("read_scalar_as_f64() unsupported for dtype {}", self.dtype)),
        }
    }

    #[inline]
    pub(crate) fn has_writable_storage(&self) -> bool {
        if self.device != 0 {
            return false;
        }

        if self.owns_data != 0 {
            return true;
        }

        if self.data_owner != 0 {
            let owner = NslTensor::from_ptr(self.data_owner);
            // An owner that is itself a view is a read-only alias
            // (`new_read_only_alias`).
            return !self.views_read_only_alias() && owner.has_writable_storage();
        }

        false
    }

    /// True for a view of a read-only alias: a TensorLoader batch, or a
    /// reshape, transpose or expansion of one.
    #[inline]
    pub(crate) fn views_read_only_alias(&self) -> bool {
        self.data_owner != 0 && NslTensor::from_ptr(self.data_owner).data_owner != 0
    }

    #[inline]
    pub(crate) fn write_scalar_from_f64(&self, offset: usize, value: f64) {
        assert!(
            self.has_writable_storage(),
            "write_scalar_from_f64() cannot mutate borrowed tensor storage (dtype={})",
            self.dtype,
        );

        match self.dtype {
            DTYPE_I32 => unsafe { *(self.data as *mut i32).add(offset) = value as i32 },
            DTYPE_U16_TOKEN => {
                assert!(
                    value.is_finite()
                        && value.fract() == 0.0
                        && (0.0..=(u16::MAX as f64)).contains(&value),
                    "write_scalar_from_f64() invalid u16 token value {}",
                    value,
                );
                unsafe { *(self.data as *mut u16).add(offset) = value as u16 };
            }
            DTYPE_FP16 => {
                let bits = f32_to_f16_bits(value as f32);
                unsafe { *(self.data as *mut u16).add(offset) = bits };
            }
            DTYPE_BF16 => {
                let bits = f32_to_bf16_bits(value as f32);
                unsafe { *(self.data as *mut u16).add(offset) = bits };
            }
            1 => unsafe { *self.data_f32().add(offset) = value as f32 },
            0 => unsafe { *self.data_f64().add(offset) = value },
            _ => crate::fatal::die(crate::fatal::Fatal::UnsupportedDtype, &format!("write_scalar_from_f64() unsupported for dtype {}", self.dtype)),
        }
    }

    /// Read element at index `i` as an integer index value.
    /// Handles f64, f32, DTYPE_I32, and internal u16 token buffers.
    /// Used by embedding_lookup, gather, and their backward passes.
    #[inline]
    pub(crate) fn read_index(&self, i: usize) -> i64 {
        match self.dtype {
            DTYPE_U16_TOKEN => unsafe { *(self.data as *const u16).add(i) as i64 },
            DTYPE_I32 => unsafe { *(self.data as *const i32).add(i) as i64 },
            1 => unsafe { *(self.data as *const f32).add(i) as i64 },
            0 => unsafe { *(self.data as *const f64).add(i) as i64 },
            DTYPE_FP16 | DTYPE_BF16 => self.read_scalar_as_f64(i) as i64,
            _ => crate::fatal::die(crate::fatal::Fatal::UnsupportedDtype, &format!("read_index() unsupported for dtype {}", self.dtype)),
        }
    }

    #[inline]
    pub(crate) fn element_size(&self) -> usize {
        dtype_element_size(self.dtype)
    }

    /// Total byte size of the data buffer, accounting for block-packed custom dtypes.
    #[inline]
    pub(crate) fn data_byte_size(&self) -> usize {
        // Blockwise int8 is `len` values padded to 4 bytes plus one f32
        // scale per block in the same buffer — `len * 1` is the wrong
        // layout for its free and clone (Miri: "incorrect layout on
        // deallocation: alloc has size 36 ... but gave size 32").
        if self.dtype == DTYPE_INT8_BLOCKWISE {
            return int8_blockwise::int8_blockwise_byte_size(self.len as usize);
        }
        if self.dtype >= DTYPE_CUSTOM_START
            && let Some(info) = get_registry().get(&self.dtype)
            && info.block_size > 0 && info.packed_block_size > 0
        {
            let num_blocks = (self.len as usize)
                .div_ceil(info.block_size as usize);
            return num_blocks * info.packed_block_size;
        }
        (self.len as usize) * self.element_size()
    }

    pub(crate) fn compute_strides(shape: *const i64, ndim: i64) -> *mut i64 {
        let n = ndim as usize;
        let strides = checked_alloc(n * std::mem::size_of::<i64>()) as *mut i64;
        if n > 0 {
            unsafe {
                *strides.add(n - 1) = 1;
                for i in (0..n - 1).rev() {
                    *strides.add(i) = *strides.add(i + 1) * *shape.add(i + 1);
                }
            }
        }
        strides
    }

    pub(crate) fn total_elements(shape: *const i64, ndim: i64) -> i64 {
        let mut total: i64 = 1;
        for i in 0..ndim as usize {
            let dim = unsafe { *shape.add(i) };
            if dim < 0 {
                crate::nsl_log!(ERROR, "nsl", "nsl: a tensor shape cannot have a negative dimension ({dim})");
                std::process::abort();
            }
            total = total.checked_mul(dim).unwrap_or_else(|| {
                crate::nsl_log!(ERROR, "nsl", "nsl: tensor shape overflow -- dimensions too large");
                std::process::abort();
            });
        }
        total
    }

    pub(crate) fn copy_shape(src: *const i64, ndim: i64) -> *mut i64 {
        let n = ndim as usize;
        if n == 0 {
            return std::ptr::null_mut();
        }
        let dst = checked_alloc(n * std::mem::size_of::<i64>()) as *mut i64;
        unsafe { std::ptr::copy_nonoverlapping(src, dst, n); }
        dst
    }

    /// Returns true if two tensors have identical shapes.
    #[inline]
    pub(crate) fn shape_eq(&self, other: &NslTensor) -> bool {
        if self.ndim != other.ndim {
            return false;
        }
        for i in 0..self.ndim as usize {
            if unsafe { *self.shape.add(i) != *other.shape.add(i) } {
                return false;
            }
        }
        true
    }

    /// Returns true if the tensor has a contiguous row-major memory layout.
    ///
    /// # The rank-1 blind spot, closed 2026-09-02
    ///
    /// This used to short-circuit `ndim <= 1` to `true`, which is FALSE for
    /// every strided rank-1 view. `nsl_tensor_expand` legally produces a `[N]`
    /// tensor with stride 0 over a one-element buffer; the old predicate called
    /// it contiguous, so any caller taking the "just flat-copy it" path read one
    /// valid element and `N-1` bytes of adjacent heap. A 1-D slice with stride 2
    /// is the same hazard without the out-of-bounds part: the caller silently
    /// reads the wrong elements.
    ///
    /// Two call sites had already open-coded the missing stride check
    /// (`fp8.rs` and `nsl_tensor_download_gpu_to_cpu`). Patching consumers one
    /// at a time cannot converge -- `nsl_tensor_to_device` shared the same blind
    /// predicate and would flat-copy the same out-of-bounds range out of device
    /// memory -- so the predicate itself is now correct and rank-1 goes through
    /// exactly the same rule as every other rank.
    ///
    /// Rank 0 is still trivially contiguous: a scalar has no strides to be
    /// wrong about, and the loop below would not execute anyway.
    pub(crate) fn is_contiguous(&self) -> bool {
        if self.ndim == 0 {
            return true;
        }
        let ndim = self.ndim as usize;
        unsafe {
            let mut expected_stride = 1_i64;
            for d in (0..ndim).rev() {
                if *self.strides.add(d) != expected_stride {
                    return false;
                }
                expected_stride *= *self.shape.add(d);
            }
        }
        true
    }

    /// Whether `strides` are exactly what `compute_strides(shape)` would
    /// produce — the test `nsl_tensor_contiguous` makes before deciding a
    /// tensor can be handed back as-is. Unlike `is_contiguous` this has no
    /// `ndim <= 1` shortcut: a 1-D tensor with stride 2 (a column of a
    /// transposed view, a stepped slice) is NOT row-major and must be
    /// copied, and this is the one place that decision feeds a flat-indexed
    /// kernel. Compares in place; the old check allocated the expected
    /// strides just to read them once and free them.
    pub(crate) fn strides_are_row_major(&self) -> bool {
        let ndim = self.ndim as usize;
        let mut expected = 1_i64;
        for d in (0..ndim).rev() {
            unsafe {
                if *self.strides.add(d) != expected {
                    return false;
                }
                expected *= *self.shape.add(d);
            }
        }
        true
    }

    /// Create a new contiguous (row-major) copy of this tensor.
    pub(crate) fn make_contiguous(ptr: i64) -> i64 {
        let tensor = NslTensor::from_ptr(ptr);
        if tensor.is_contiguous() {
            return nsl_tensor_clone(ptr);
        }

        let len = tensor.len as usize;
        let elem_size = tensor.element_size();
        assert_elementwise_byte_copy(tensor.dtype, "nsl_tensor_contiguous");

        let new_shape = NslTensor::copy_shape(tensor.shape, tensor.ndim);
        let new_strides = NslTensor::compute_strides(new_shape, tensor.ndim);
        let new_data = checked_alloc(len * elem_size);

        let (shape, src_strides) = strided_copy::layout(tensor);
        assert_eq!(NslTensor::total_elements(new_shape, tensor.ndim), tensor.len, "make_contiguous: len");
        // SAFETY: the tensor's strides address its buffer for every index of
        // its shape, and `new_data` has a row-major slot for each.
        unsafe {
            strided_copy::copy_strided(
                tensor.data as *const u8,
                src_strides,
                new_data,
                &strided_copy::row_major_strides(shape),
                shape,
                elem_size,
            );
        }

        let result = Box::new(NslTensor::new(
            new_data as *mut c_void,
            new_shape,
            new_strides,
            tensor.ndim,
            tensor.len,
            tensor.device,
            tensor.dtype,
            1,
            0,
        ));
        NslTensor::publish(result)
    }

    /// Create a view tensor that shares data with `source_ptr`.
    /// Bumps source refcount. View has `owns_data = 0` and `data_owner = source_ptr`.
    /// `new_shape` and `new_strides` slices are copied into fresh allocations.
    pub fn new_view_i64(
        source_ptr: i64,
        new_shape: &[i64],
        new_strides: &[i64],
        ndim: i64,
        len: i64,
    ) -> i64 {
        let source = NslTensor::from_ptr(source_ptr);
        let n = ndim as usize;
        let shape_bytes = n * std::mem::size_of::<i64>();

        let shape = checked_alloc(shape_bytes) as *mut i64;
        unsafe { std::ptr::copy_nonoverlapping(new_shape.as_ptr(), shape, n) };

        let strides = checked_alloc(shape_bytes) as *mut i64;
        unsafe { std::ptr::copy_nonoverlapping(new_strides.as_ptr(), strides, n) };

        // Determine the true data owner: if source is itself a view, inherit its owner
        let true_owner = if source.data_owner != 0 {
            // Source is a view — our owner is the source's owner (the root)
            let root = NslTensor::from_ptr(source.data_owner);
            root.refcount.fetch_add(1, Ordering::SeqCst);
            source.data_owner
        } else {
            // Source owns its data — it becomes our owner
            source.refcount.fetch_add(1, Ordering::SeqCst);
            source_ptr
        };

        let tensor = Box::new(NslTensor::new(
            source.data,
            shape,
            strides,
            ndim,
            len,
            source.device,
            source.dtype,
            0,
            true_owner,
        ));

        NslTensor::publish(tensor)
    }

    /// A tensor over the buffer of the row-major HOST tensor `source_ptr`
    /// that nothing can write through: the root of a TensorLoader's
    /// zero-copy batches, so an element write into a batch is refused instead
    /// of changing the dataset. Takes over the caller's reference to
    /// `source_ptr`.
    ///
    /// Views are otherwise rooted at the tensor that owns (or borrows) the
    /// buffer, whose `data_owner` is 0, so "my owner is itself a view" is
    /// what marks a view of one of these (`has_writable_storage`). The
    /// alias itself is never handed to the program.
    pub(crate) fn new_read_only_alias(source_ptr: i64) -> i64 {
        let source = NslTensor::from_ptr(source_ptr);
        debug_assert!(source.device == 0 && source.is_contiguous());
        let shape = NslTensor::copy_shape(source.shape, source.ndim);
        let strides = NslTensor::compute_strides(shape, source.ndim);
        NslTensor::publish(Box::new(NslTensor::new(
            source.data,
            shape,
            strides,
            source.ndim,
            source.len,
            0,
            source.dtype,
            0,
            source_ptr,
        )))
    }
}

// ---------------------------------------------------------------------------
// Internal helpers used across sub-modules
// ---------------------------------------------------------------------------

/// Run `f` on ROW-MAJOR versions of the HOST tensors `ptrs`.
///
/// For the CPU loops that read a tensor's storage linearly (`data.add(i)` for
/// logical element `i`, or a `memcpy` of the buffer): right for a row-major
/// tensor, wrong for a strided view -- a transpose, a stepped slice, an
/// expand -- which those loops used to read in storage order. A `.transpose`
/// after an op hands its tape backward such a gradient, and a transposed
/// input reaches its forward and is saved for its backward as one.
///
/// Each handle `f` receives is an OWNED ref from `nsl_tensor_contiguous`:
/// the same tensor with one more ref when it is already row-major (so a
/// contiguous caller reads exactly the bytes it read before), otherwise a
/// fresh row-major copy. All are released when `f` returns, so `f` must not
/// free them and must not return one of them (its result must own its own
/// data). A 0 handle -- an absent optional operand such as conv2d's bias --
/// passes through as 0. The copies are made with the tape paused: they are
/// private scratch, and a materializing `nsl_tensor_contiguous` records a
/// Reshape edge for its copy when the tape is live.
///
/// Host tensors only for a caller that reads through host pointers: on a
/// device tensor `nsl_tensor_contiguous` launches a device copy. A device
/// kernel may take such a copy (`nsl_tensor_embedding_lookup`).
pub(crate) fn with_row_major<const N: usize, R>(
    ptrs: [i64; N],
    f: impl FnOnce([i64; N]) -> R,
) -> R {
    let row_major = {
        let _untaped = autodiff::TapePause::new();
        ptrs.map(|p| if p == 0 { 0 } else { nsl_tensor_contiguous(p) })
    };
    let out = f(row_major);
    for p in row_major {
        nsl_tensor_free(p);
    }
    out
}

/// [`with_row_major`] for a caller that reads through host pointers and may be
/// handed a device tensor: a serialiser or a check. A device operand is copied
/// to the host first; a host one costs what it does there.
pub(crate) fn with_host_row_major<const N: usize, R>(
    ptrs: [i64; N],
    f: impl FnOnce([i64; N]) -> R,
) -> R {
    let _untaped = autodiff::TapePause::new();
    let host = ptrs.map(|p| if p == 0 { 0 } else { nsl_tensor_to_device(p, 0) });
    let out = with_row_major(host, f);
    for p in host {
        nsl_tensor_free(p);
    }
    out
}

/// A new reference to the tensor `ptr` on the host, its elements laid out row by
/// row, for a caller that holds on to them: [`with_host_row_major`] otherwise.
#[cfg(feature = "interop")]
pub(crate) fn host_row_major(ptr: i64) -> i64 {
    let _untaped = autodiff::TapePause::new();
    let host = nsl_tensor_to_device(ptr, 0);
    let rows = nsl_tensor_contiguous(host);
    nsl_tensor_free(host);
    rows
}

/// Helper: get the shape of a tensor as a Vec<i64>.
pub(crate) fn get_shape_vec(tensor: &NslTensor) -> Vec<i64> {
    crate::cpu::get_shape_vec(tensor)
}

/// Helper: create a tensor with a given shape (Rust slice).
// exercised only by this crate's own unit tests; `#[cfg(test)]` code does
// not silence the lint in the plain lib build
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn create_tensor_with_shape_rs(shape: &[i64]) -> i64 {
    crate::cpu::create_tensor_with_shape_rs(shape)
}

// === Element access ===

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_get(tensor_ptr: i64, indices_list: i64) -> f64 {
    #[cfg(feature = "interop")]
    crate::trace::refuse_read(tensor_ptr);
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let indices = NslList::from_ptr(indices_list);

    if tensor.device > 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: element read on a GPU tensor is not supported; move it to the \
             CPU first (e.g. `t.to(cpu)`) — reading device memory host-side \
             would return garbage"
        );
        std::process::abort();
    }
    let offset = element_offset(tensor, indices, |_| ());
    tensor.read_scalar_as_f64(offset)
}

/// Where element `[i, j, ...]` lies in the tensor's storage; a negative index
/// counts from the end. `visit` sees each index as a position of its axis.
fn element_offset(tensor: &NslTensor, indices: &NslList, mut visit: impl FnMut(usize)) -> usize {
    if indices.len != tensor.ndim {
        crate::nsl_log!(ERROR, "nsl", "nsl: tensor index dimension mismatch (got {}, expected {})",
            indices.len, tensor.ndim
        );
        std::process::abort();
    }
    let mut offset = 0;
    for axis in 0..tensor.ndim as usize {
        let index = indices.peek(axis);
        let size = unsafe { *tensor.shape.add(axis) };
        let at = if index < 0 { index + size } else { index };
        if !(0..size).contains(&at) {
            crate::nsl_log!(ERROR, "nsl", "nsl: tensor index out of bounds (index {index} for dim {axis} of size {size})");
            std::process::abort();
        }
        visit(at as usize);
        offset += at as usize * unsafe { *tensor.strides.add(axis) } as usize;
    }
    offset
}

/// `t[i, j, ...] = value`. Inside a grad or train block the write is
/// recorded on the tape (`TapeOp::IndexWrite`): the written element passes
/// no gradient back to the value it replaced.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_set(tensor_ptr: i64, indices_list: i64, value: f64) {
    tensor_set_impl(tensor_ptr, indices_list, value, 0.0);
}

/// `t[i, j, ...] op= v` for `op` in `+ - * /`: stores `value` (the compound
/// result, computed by the caller from the element it read) and records
/// `keep`, the derivative of `value` with respect to the element it
/// replaces -- 1 for `+=` and `-=`, `v` for `*=`, `1/v` for `/=` -- so the
/// gradient through the element survives the write as it should.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_set_compound(tensor_ptr: i64, indices_list: i64, value: f64, keep: f64) {
    tensor_set_impl(tensor_ptr, indices_list, value, keep);
}

/// Every host-side element write (`nsl_tensor_set`, `_set_compound`) stops here on a device tensor, before
/// it changes anything. Writing device memory host-side would corrupt it,
/// and it is also what keeps the BF16 matmul mode's cached weight images
/// (`cuda::bf16_cast_cache`) fresh: a parameter those images copy lives on
/// a device, so no host write can change it behind its image.
fn refuse_host_write_to_device(tensor: &NslTensor) {
    if tensor.device > 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: element write on a GPU tensor is not supported; move it to the \
             CPU first (e.g. `t.to(cpu)`) — writing device memory host-side \
             would corrupt it"
        );
        std::process::abort();
    }
}

fn tensor_set_impl(tensor_ptr: i64, indices_list: i64, value: f64, keep: f64) {
    #[cfg(feature = "interop")]
    crate::trace::refuse_write(tensor_ptr);
    let tensor = NslTensor::from_ptr_ref(tensor_ptr);
    let indices = NslList::from_ptr(indices_list);

    refuse_host_write_to_device(tensor);
    if tensor.views_read_only_alias() {
        crate::nsl_log!(ERROR, "nsl", "nsl: element write into a TensorLoader batch, which is a read-only view \
             of the loader's data; copy it first (e.g. `batch.x.clone()`)"
        );
        std::process::abort();
    }
    let mut region = Vec::with_capacity(tensor.ndim as usize);
    let offset = element_offset(tensor, indices, |at| region.push((at, at + 1)));

    autodiff::record_index_write(tensor_ptr, &region, keep);
    NslTensor::from_ptr_ref(tensor_ptr).write_scalar_from_f64(offset, value);
}

// === Scalar extraction ===

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_item(tensor_ptr: i64) -> f64 {
    #[cfg(feature = "interop")]
    crate::trace::refuse_read(tensor_ptr);
    let tensor = NslTensor::from_ptr(tensor_ptr);
    if tensor.len != 1 {
        let shape: Vec<i64> = (0..tensor.ndim as usize).map(|i| unsafe { *tensor.shape.add(i) }).collect();
        crate::nsl_log!(ERROR, "nsl", "nsl: a tensor used as one number or one true/false value (`.item()`, `int()`, \
             `float()`, `bool()`, a condition) must have exactly one element (got {} elements, shape={:?}, ndim={}); \
             reduce it first, for example with `sum` or `mean` (to ask whether there is a tensor at all, \
             write `!= none`)",
            tensor.len, shape, tensor.ndim
        );
        std::process::abort();
    }
    // Device memory: must copy scalar to host before reading
    if tensor.device > 0 {
        #[cfg(feature = "cuda")]
        {
            // NSL_ITEM_PROFILE=1 accounts for the pipeline drain this forces.
            // Reading a device scalar mid-stream cannot avoid waiting for every
            // kernel queued ahead of it, so a hot-path `.item()` on a value that
            // is a compile-time constant costs a full serialization.
            let _hp = crate::host_profile::Timer::start(crate::host_profile::Probe::ScalarRead);
            // The same backstop as `nsl_tensor_to_device`'s download: this
            // copies the element directly, so it is checked here too.
            if crate::param_storage::is_stored_data(tensor.data as u64) {
                crate::fatal::die(
                    crate::fatal::Fatal::UnsupportedDtype,
                    ".item(): this tensor is a weight matrix stored bf16 by param_dtype= inside its train block \
                     (the f32 value lives in optimizer state until the block ends). Read it after the train \
                     block, or drop param_dtype=",
                );
            }
            unsafe { cudarc::driver::sys::cuCtxSynchronize(); }
            match tensor.dtype {
                DTYPE_I32 => {
                    let mut val: i32 = 0;
                    crate::cuda::inner::memcpy_dtoh(
                        &mut val as *mut i32 as *mut std::ffi::c_void,
                        tensor.data,
                        std::mem::size_of::<i32>(),
                    );
                    return val as f64;
                }
                DTYPE_U16_TOKEN => {
                    let mut val: u16 = 0;
                    crate::cuda::inner::memcpy_dtoh(
                        &mut val as *mut u16 as *mut std::ffi::c_void,
                        tensor.data,
                        std::mem::size_of::<u16>(),
                    );
                    return val as f64;
                }
                1 => {
                    let mut val: f32 = 0.0;
                    crate::cuda::inner::memcpy_dtoh(
                        &mut val as *mut f32 as *mut std::ffi::c_void,
                        tensor.data,
                        std::mem::size_of::<f32>(),
                    );
                    return val as f64;
                }
                // Two-byte floats: read their own width (this arm used to
                // fall to the f64 one and read 8 bytes from a 2-byte buffer).
                DTYPE_BF16 | DTYPE_FP16 => {
                    let mut bits: u16 = 0;
                    crate::cuda::inner::memcpy_dtoh(
                        &mut bits as *mut u16 as *mut std::ffi::c_void,
                        tensor.data,
                        std::mem::size_of::<u16>(),
                    );
                    return if tensor.dtype == DTYPE_BF16 {
                        bf16_bits_to_f32(bits) as f64
                    } else {
                        f16_bits_to_f32(bits) as f64
                    };
                }
                0 => {
                    let mut val: f64 = 0.0;
                    crate::cuda::inner::memcpy_dtoh(
                        &mut val as *mut f64 as *mut std::ffi::c_void,
                        tensor.data,
                        std::mem::size_of::<f64>(),
                    );
                    return val;
                }
                other => crate::fatal::unsupported_dtype(".item() on a device tensor", other),
            }
        }
        #[cfg(not(feature = "cuda"))]
        { crate::fatal::cuda_not_compiled(); }
    }
    tensor.read_scalar_as_f64(0)
}

// === Display ===

/// A tensor with more elements than this prints only the head and tail of
/// each long dimension, as NumPy does (its default `threshold`).
/// `NSL_PRINT_THRESHOLD` raises or lowers it.
const PRINT_THRESHOLD: i64 = 1000;
/// Entries kept at each end of a summarised dimension (NumPy's `edgeitems`).
const PRINT_EDGE: usize = 3;

/// The text `print(t)` shows for a tensor, without the newline: the value
/// alone for a 0-d tensor, `tensor([...])` otherwise. One formatter for
/// `nsl_tensor_print` and `nsl_tensor_to_str`, so `print(t)` and `f"{t}"`
/// agree.
///
/// A value is written with the digits that identify it in its OWN dtype: an
/// f32 (or bf16, f16) element as the shortest decimal that reads back to the
/// same f32, so 0.1f32 shows as `0.1` and not as the f64 expansion
/// `0.10000000149011612`.
fn format_tensor(tensor_ptr: i64) -> String {
    use std::fmt::Write;
    let tensor = NslTensor::from_ptr_ref(tensor_ptr);

    // Device memory: transfer to CPU for printing
    if tensor.device > 0 {
        let cpu_ptr = nsl_tensor_to_device(tensor_ptr, 0);
        let text = format_tensor(cpu_ptr);
        nsl_tensor_free(cpu_ptr);
        return text;
    }

    let mut out = String::new();
    if tensor.ndim == 0 {
        if tensor.len > 0 {
            return element_text(tensor.dtype, tensor.read_scalar_as_f64(0));
        }
        return "tensor([])".to_string();
    }

    out.push_str("tensor(");
    write_tensor_recursive(
        &mut out,
        tensor.data as *const u8,
        tensor.dtype,
        tensor.shape,
        tensor.strides,
        tensor.ndim,
        0,
        tensor.len > print_threshold(),
    );
    let _ = write!(out, ")");
    out
}

fn print_threshold() -> i64 {
    std::env::var("NSL_PRINT_THRESHOLD")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(PRINT_THRESHOLD)
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_print(tensor_ptr: i64) {
    println!("{}", format_tensor(tensor_ptr));
}

/// `f"{t}"` for a tensor: the text `print(t)` shows, as an NSL string. It
/// used to fall to the integer conversion and interpolate the handle.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_to_str(tensor_ptr: i64) -> i64 {
    crate::string::nsl_str_from_rust(&format_tensor(tensor_ptr))
}

/// The text `print` shows for one element `v` of a tensor of `dtype`.
pub(crate) fn element_text(dtype: u16, v: f64) -> String {
    let mut out = String::new();
    if matches!(dtype, DTYPE_F32 | DTYPE_BF16 | DTYPE_FP16) {
        write_f32_value(&mut out, v as f32);
    } else {
        write_float_value(&mut out, v);
    }
    out
}

fn write_float_value(out: &mut String, v: f64) {
    use std::fmt::Write;
    if v == v.floor() && v.abs() < 1e15 {
        let _ = write!(out, "{:.1}", v);
    } else {
        let _ = write!(out, "{}", v);
    }
}

fn write_f32_value(out: &mut String, v: f32) {
    use std::fmt::Write;
    if v == v.floor() && v.abs() < 1e15 {
        let _ = write!(out, "{:.1}", v);
    } else {
        let _ = write!(out, "{}", v);
    }
}

/// The positions of a dimension of `size` entries to print; `None` stands for
/// the elided middle.
fn printed_positions(size: usize, summarize: bool) -> impl Iterator<Item = Option<usize>> {
    let elide = summarize && size > 2 * PRINT_EDGE;
    let head = if elide { PRINT_EDGE } else { size };
    let tail = if elide { size - PRINT_EDGE..size } else { 0..0 };
    (0..head)
        .map(Some)
        .chain(elide.then_some(None))
        .chain(tail.map(Some))
}

#[allow(clippy::too_many_arguments)]
fn write_tensor_recursive(
    out: &mut String,
    data: *const u8,
    dtype: u16,
    shape: *mut i64,
    strides: *mut i64,
    ndim: i64,
    dim: usize,
    summarize: bool,
) {
    let size = unsafe { *shape.add(dim) } as usize;
    let stride = unsafe { *strides.add(dim) } as usize;
    let elem_size = dtype_element_size(dtype);

    out.push('[');
    for (n, position) in printed_positions(size, summarize).enumerate() {
        if n > 0 {
            out.push_str(", ");
        }
        let Some(i) = position else {
            out.push_str("...");
            continue;
        };
        if dim as i64 != ndim - 1 {
            let offset_data = unsafe { data.add(i * stride * elem_size) };
            write_tensor_recursive(out, offset_data, dtype, shape, strides, ndim, dim + 1, summarize);
            continue;
        }
        match dtype {
            DTYPE_F32 => write_f32_value(out, unsafe { *(data as *const f32).add(i * stride) }),
            DTYPE_F64 => write_float_value(out, unsafe { *(data as *const f64).add(i * stride) }),
            DTYPE_U16_TOKEN => {
                write_float_value(out, unsafe { *(data as *const u16).add(i * stride) as f64 })
            }
            DTYPE_I32 => {
                write_float_value(out, unsafe { *(data as *const i32).add(i * stride) as f64 })
            }
            // Two-byte floats print their values (they printed `?`).
            DTYPE_BF16 => write_f32_value(
                out,
                bf16_bits_to_f32(unsafe { *(data as *const u16).add(i * stride) }),
            ),
            DTYPE_FP16 => write_f32_value(
                out,
                f16_bits_to_f32(unsafe { *(data as *const u16).add(i * stride) }),
            ),
            _ => out.push('?'),
        }
    }
    out.push(']');
}

// === Memory ===

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_clone(tensor_ptr: i64) -> i64 {
    if tensor_ptr == 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: clone called on null tensor");
        std::process::abort();
    }
    if crate::quantize::is_qtensor(tensor_ptr) {
        crate::quantize::retain_qtensor(tensor_ptr);
        return tensor_ptr;
    }
    // Note: clone always allocates to maintain memory accounting invariants.
    // (FBIP for clone is Phase 2 — requires codegen-level ownership tracking.)
    // Ensure we clone from contiguous data so non-contiguous views are handled correctly
    let c_ptr = nsl_tensor_contiguous(tensor_ptr);
    let tensor = NslTensor::from_ptr(c_ptr);
    let ndim = tensor.ndim;
    let len = tensor.len;

    let shape = NslTensor::copy_shape(tensor.shape, ndim);

    let strides = NslTensor::compute_strides(shape, ndim);

    // The buffer's true size: block-packed dtypes (custom and blockwise
    // int8) are not `len * element_size` bytes.
    let data_size = tensor.data_byte_size();
    let data = if tensor.device > 0 {
        #[cfg(feature = "cuda")]
        {
            let dst = crate::cuda::inner::alloc_managed(data_size);
            // Device-to-device copy (no CPU access to device memory)
            crate::cuda::inner::memcpy_dtod(dst, tensor.data, data_size);
            dst as *mut u8
        }
        #[cfg(not(feature = "cuda"))]
        { checked_alloc(data_size) }
    } else {
        let dst = checked_alloc(data_size);
        unsafe { std::ptr::copy_nonoverlapping(tensor.data as *const u8, dst, data_size) };
        dst
    };

    let result = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        ndim,
        len,
        tensor.device,
        tensor.dtype,
        1,
        0,
    ));
    nsl_tensor_free(c_ptr);
    let out = NslTensor::publish(result);
    #[cfg(feature = "interop")]
    crate::trace::record(crate::trace::OpType::Identity, &[tensor_ptr], out, vec![]);
    out
}

/// Increment refcount (used by codegen to protect multi-use variables from runtime FBIP).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_retain(tensor_ptr: i64) {
    if tensor_ptr == 0 { return; }
    if crate::quantize::is_qtensor(tensor_ptr) {
        crate::quantize::retain_qtensor(tensor_ptr);
        return;
    }
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let prev = tensor.refcount.fetch_add(1, Ordering::SeqCst);
    if tensor_trace_on() {
        crate::nsl_log!(INFO, "tensor-trace", 
            "[tensor-trace] retain t={:#x} data={:p} rc_pre={}",
            tensor_ptr, tensor.data, prev
        );
    }
}

/// Take a second reference on a tensor that has only one. For a converted
/// tensor about to be passed to a function value, which may keep it without
/// a reference of its own while the caller releases the only one.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_retain_if_sole(tensor_ptr: i64) {
    if tensor_ptr != 0 && NslTensor::from_ptr(tensor_ptr).refcount.load(Ordering::SeqCst) == 1 {
        nsl_tensor_retain(tensor_ptr);
    }
}

/// By field address, the tensor a struct or model field has a reference of
/// its own to: one stored there by name, or a new one moved in.
static FIELD_REFS: std::sync::Mutex<std::collections::BTreeMap<i64, i64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// [`nsl_tensor_slot_hold`]: the tensor stays its owner's too, and the field
/// takes a reference.
pub(crate) const SLOT_RETAINS: i8 = 1;
/// [`nsl_tensor_slot_hold`]: the tensor is new and its only reference is now
/// the field's.
pub(crate) const SLOT_MOVED_IN: i8 = 2;
/// [`nsl_tensor_slot_hold`]: the value comes with a reference of its own,
/// which is now the field's. It may be a second one to the tensor the field
/// already holds (`self.w = self.w.contiguous()`).
pub(crate) const SLOT_HANDED_OVER: i8 = 3;
/// [`nsl_tensor_slot_hold`]: the value is a function's result, with a
/// reference of its own, but the tensor may have other holders that count
/// none. The field never releases it, unless it is the one the field already
/// holds, where the second reference is given up.
pub(crate) const SLOT_SPARE: i8 = 4;

/// [`NslTensor::field_flags`]: a field has had a reference of its own to the
/// tensor, which a later store releases.
const FIELD_RECORDED: u8 = 1;
/// [`NslTensor::field_flags`]: something that counts no reference has held the
/// tensor.
const LENT_UNCOUNTED: u8 = 2;
/// [`NslTensor::field_flags`]: a reference that is never given up was taken
/// for such a holder.
const PINNED: u8 = 4;

/// Notes that a field has a reference to `tensor` that a later store releases.
fn note_field_record(tensor: i64) {
    NslTensor::from_ptr_ref(tensor).field_flags.fetch_or(FIELD_RECORDED, Ordering::SeqCst);
}

/// Whether a field may take the only reference to `tensor` for its own, to be
/// released at a later store. Not where something that counts no reference
/// has held the tensor: the field then keeps it for good.
fn field_may_take(tensor: i64) -> bool {
    NslTensor::from_ptr_ref(tensor).field_flags.load(Ordering::SeqCst) & LENT_UNCOUNTED == 0
}

/// Gives up a reference a container has to `tensor`, one it counted for
/// itself, when it replaces the value or is freed. A tensor that something
/// counting no reference has held ([`nsl_tensor_lend_uncounted`]) is left, to
/// leak. So is a quantized weight, which compiled code types as a tensor: it
/// is not an [`NslTensor`] and has no mark to say who holds it. While a `grad`
/// block or train step is open, also under `@no_grad`, the release waits for
/// `nsl_tape_stop`: the tape records some tensors without a reference.
///
/// Only for a reference that was taken: releasing one that was not frees a
/// tensor something else still uses.
pub(crate) fn release_held(tensor: i64) {
    if tensor == 0 || crate::quantize::is_qtensor(tensor) || !field_may_take(tensor) {
        return;
    }
    if autodiff::is_tape_open() {
        autodiff::defer_transient_free(tensor);
    } else {
        nsl_tensor_free(tensor);
    }
}

/// Called when a list, dict or struct that takes no reference of its own is
/// about to hold `tensor`. One that a field releases is given a reference
/// that is never given up: the next store to the field would otherwise free
/// it under that holder. One that no field has held yet is only marked: a
/// field that takes its own reference to it, as to a name's, releases only
/// that one.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_lend_uncounted(tensor: i64) {
    // A value typed as a tensor that is not a handle of one is left alone.
    if (tensor as u64) < 0x10000 || !(tensor as usize).is_multiple_of(8) {
        return;
    }
    if unsafe { (tensor as *const u32).read() } != TENSOR_MAGIC {
        return;
    }
    let flags = &NslTensor::from_ptr_ref(tensor).field_flags;
    if flags.fetch_or(LENT_UNCOUNTED, Ordering::SeqCst) & FIELD_RECORDED != 0
        && flags.fetch_or(PINNED, Ordering::SeqCst) & PINNED == 0
    {
        nsl_tensor_retain(tensor);
    }
}

/// Called before `tensor` is stored in the field at `slot`. `how` is
/// [`SLOT_RETAINS`], [`SLOT_MOVED_IN`], [`SLOT_HANDED_OVER`], [`SLOT_SPARE`],
/// or 0 for a tensor that comes with a reference but may have other holders
/// that count none: that one is never released. The reference the field has
/// to what it held before is released.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_slot_hold(slot: i64, tensor: i64, how: i8) {
    let previous = {
        let mut held = FIELD_REFS.lock().unwrap_or_else(|e| e.into_inner());
        if how == SLOT_RETAINS && tensor != 0 {
            nsl_tensor_retain(tensor);
            note_field_record(tensor);
            held.insert(slot, tensor)
        } else if held.get(&slot) == Some(&tensor) {
            // The same tensor again (updated in place): keep the record's
            // reference, and give up one that came with this value.
            matches!(how, SLOT_HANDED_OVER | SLOT_SPARE).then_some(tensor)
        } else if matches!(how, SLOT_MOVED_IN | SLOT_HANDED_OVER)
            && tensor != 0
            && field_may_take(tensor)
        {
            note_field_record(tensor);
            held.insert(slot, tensor)
        } else {
            held.remove(&slot)
        }
    };
    if let Some(previous) = previous {
        nsl_tensor_free(previous);
    }
}

/// The field at `slot` now holds `new` in place of `old`, which gave up its
/// reference: the next store releases `new`, not the freed `old`.
fn slot_replaced(slot: i64, old: i64, new: i64) {
    let mut held = FIELD_REFS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(tensor) = held.get_mut(&slot).filter(|t| **t == old) {
        *tensor = new;
        note_field_record(new);
    }
}

/// Free a HOST (device==0) tensor's data buffer, routing PINNED buffers
/// (optimizer-state offload, P0.2) to `cuMemFreeHost` via the pinned
/// registry. Everything else takes the plain heap free. Pinned buffers
/// are driver allocations — `std::alloc::dealloc` on one is UB.
pub(crate) fn free_host_tensor_data(data: *mut c_void, size: usize) {
    #[cfg(feature = "cuda")]
    if crate::cuda::inner::is_pinned(data) {
        crate::cuda::inner::free_pinned(data);
        return;
    }
    unsafe { checked_free(data as *mut u8, size) };
}

/// Leak-hunt trace twin of the allocator's `NSL_DEBUG_MEM_TRACE`: prints every
/// tensor free with box ptr, data ptr and pre-decrement refcount, so a leaked
/// data block can be mapped back to its owning tensor's ref history.
pub(crate) fn tensor_trace_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("NSL_DEBUG_MEM_TRACE").ok().as_deref() == Some("1")
    });
    *ON
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_free(tensor_ptr: i64) {
    if tensor_ptr == 0 {
        return;
    }
    if crate::quantize::is_qtensor(tensor_ptr) {
        crate::quantize::nsl_qtensor_release(tensor_ptr);
        return;
    }
    let (should_free, data_ptr, data_size, shape_ptr, strides_ptr, shape_size, device, owns_data, data_owner, slab_managed) = {
        let tensor = NslTensor::from_ptr(tensor_ptr);
        if tensor_trace_on() {
            crate::nsl_log!(INFO, "tensor-trace", 
                "[tensor-trace] free t={:#x} data={:p} rc_pre={} dev={}",
                tensor_ptr,
                tensor.data,
                tensor.refcount.load(Ordering::SeqCst),
                tensor.device
            );
        }
        let prev = tensor.refcount.fetch_sub(1, Ordering::SeqCst);
        if prev > 1 {
            return; // still referenced — don't free
        }
        if tensor.device > 0 {
            debug_track_gpu_free((tensor.len as usize) * tensor.element_size());
        }
        (
            true,
            tensor.data,
            tensor.data_byte_size(),
            tensor.shape,
            tensor.strides,
            (tensor.ndim as usize) * std::mem::size_of::<i64>(),
            tensor.device,
            tensor.owns_data,
            tensor.data_owner,
            tensor.slab_managed,
        )
    };

    if should_free {
        unsafe {
            // If this is a view, decrement the data owner's refcount
            if data_owner != 0 {
                let owner = NslTensor::from_ptr(data_owner);
                let owner_prev = owner.refcount.fetch_sub(1, Ordering::SeqCst);
                if tensor_trace_on() {
                    crate::nsl_log!(INFO, "tensor-trace", 
                        "[tensor-trace] deref-owner t={data_owner:#x} data={:p} rc_pre={owner_prev}",
                        owner.data
                    );
                }
                if owner_prev == 1 {
                    // Owner's last reference gone — free the owner's data
                    if owner.owns_data != 0 {
                        if owner.device > 0 {
                            #[cfg(feature = "cuda")]
                            {
                                crate::cuda::inner::free_managed(owner.data);
                            }
                            #[cfg(not(feature = "cuda"))]
                            {
                                checked_free(owner.data as *mut u8, owner.data_byte_size());
                            }
                        } else {
                            // Routes pinned offload buffers to cuMemFreeHost.
                            free_host_tensor_data(owner.data, owner.data_byte_size());
                        }
                    }
                    // Free owner's shape, strides, box
                    let owner_shape_size = (owner.ndim as usize) * std::mem::size_of::<i64>();
                    if !owner.shape.is_null() {
                        checked_free(owner.shape as *mut u8, owner_shape_size);
                    }
                    if !owner.strides.is_null() {
                        checked_free(owner.strides as *mut u8, owner_shape_size);
                    }
                    crate::fp8::remove_fp8_scale(data_owner);
                    // A read-only alias (`new_read_only_alias`) holds a
                    // reference on the tensor whose buffer it shares.
                    let source = owner.data_owner;
                    drop(Box::from_raw(data_owner as *mut NslTensor));
                    if source != 0 {
                        nsl_tensor_free(source);
                    }
                }
            } else if owns_data != 0 && slab_managed == 0 {
                // This tensor owns its data and is NOT slab-managed — free the buffer.
                // Slab-managed tensors have data pointing into a shared slab that is
                // freed once at program exit via nsl_slab_destroy.
                if device > 0 {
                    #[cfg(feature = "cuda")]
                    {
                        crate::cuda::inner::free_managed(data_ptr);
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        checked_free(data_ptr as *mut u8, data_size);
                    }
                } else {
                    // Routes pinned offload buffers to cuMemFreeHost.
                    free_host_tensor_data(data_ptr, data_size);
                }
            }

            // Free this tensor's shape, strides, and box
            if !shape_ptr.is_null() {
                checked_free(shape_ptr as *mut u8, shape_size);
            }
            if !strides_ptr.is_null() {
                checked_free(strides_ptr as *mut u8, shape_size);
            }
            crate::fp8::remove_fp8_scale(tensor_ptr);
            // Poison the magic before the drop so a use-after-free is caught
            // by `from_ptr`'s check — and reported as a use-after-free rather
            // than as "not a tensor", for as long as the allocator leaves the
            // freed chunk's first word alone. `nsl_tensor_free_if_valid`
            // relies on it too, to leave a tensor alone that is gone. The
            // write is volatile because the optimiser removes a plain store
            // to memory that is about to be freed.
            std::ptr::write_volatile(&raw mut (*(tensor_ptr as *mut NslTensor)).magic, TENSOR_FREED);
            drop(Box::from_raw(tensor_ptr as *mut NslTensor));
        }
    }
}

/// Pages (of 4 KiB) a tensor header has been found in: the guarded free reads
/// these without asking the kernel again.
#[cfg(unix)]
static TENSOR_PAGES: [AtomicUsize; 64] = [const { AtomicUsize::new(0) }; 64];

/// The word at `ptr` (8-aligned, not null), or `None` where reading it would
/// fault: a value of unknown type may be an integer, and any large multiple
/// of 8 looks like an address.
#[cfg(unix)]
pub(crate) fn guarded_magic(ptr: i64) -> Option<u32> {
    let page = (ptr as usize) >> 12;
    let seen = &TENSOR_PAGES[(page ^ (page >> 6)) % TENSOR_PAGES.len()];
    if seen.load(Ordering::Relaxed) == page {
        // SAFETY: a tensor header was read from this page.
        return Some(unsafe { (ptr as *const u32).read() });
    }
    let magic = readable_word(ptr as usize)?;
    if magic == TENSOR_MAGIC {
        seen.store(page, Ordering::Relaxed);
    }
    Some(magic)
}

#[cfg(not(unix))]
pub(crate) fn guarded_magic(ptr: i64) -> Option<u32> {
    // SAFETY: not checked here; `ptr` is a tensor or an integer below 0x10000.
    Some(unsafe { (ptr as *const u32).read() })
}

#[cfg(unix)]
fn readable_word(addr: usize) -> Option<u32> {
    // Linux can copy the word and report a fault, reserved pages included.
    #[cfg(target_os = "linux")]
    {
        let mut word = 0u32;
        let local = libc::iovec { iov_base: (&raw mut word).cast(), iov_len: 4 };
        let remote = libc::iovec { iov_base: addr as *mut c_void, iov_len: 4 };
        // SAFETY: the kernel checks the address read; the one written is ours.
        let read = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
        if read == 4 {
            return Some(word);
        }
        if std::io::Error::last_os_error().raw_os_error() == Some(libc::EFAULT) {
            return None;
        }
        // Not allowed in this sandbox: ask whether the page is mapped.
    }
    // SAFETY: sysconf and msync only look things up.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let base = (addr & !(page - 1)) as *mut c_void;
    if unsafe { libc::msync(base, page, libc::MS_ASYNC) } != 0 {
        return None;
    }
    // SAFETY: the page is mapped.
    Some(unsafe { (addr as *const u32).read() })
}

/// Safe version of nsl_tensor_free that probes the magic field before freeing.
/// Used for Type::Unknown variables where we can't be sure the i64 is a tensor pointer.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_free_if_valid(ptr: i64) {
    if ptr == 0 { return; }
    if (ptr as u64) < 0x10000 { return; }
    if !(ptr as usize).is_multiple_of(8) { return; }
    match guarded_magic(ptr) {
        Some(TENSOR_MAGIC) => {
            nsl_tensor_free(ptr);
            NSL_DEBUG_EPILOG_FREE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Some(crate::quantize::QTENSOR_MAGIC) => {
            crate::quantize::nsl_qtensor_release(ptr);
            NSL_DEBUG_EPILOG_FREE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        _ => {}
    }
}

/// Whether a value of unknown type is a live tensor, without faulting on an
/// integer. The twin of [`nsl_tensor_free_if_valid`]'s test: what
/// [`nsl_value_retain`] takes, that releases.
fn is_live_tensor(ptr: i64) -> bool {
    ptr as u64 >= 0x10000
        && (ptr as usize).is_multiple_of(8)
        && matches!(
            guarded_magic(ptr),
            Some(TENSOR_MAGIC) | Some(crate::quantize::QTENSOR_MAGIC)
        )
}

/// Whether a value of unknown type, such as a dict's, is a tensor or quantized
/// tensor handle, without faulting on an integer or a float's bits. A freed one
/// counts, for the handle's reader to report; a str that begins with a tensor's
/// magic does not.
pub(crate) fn is_tensor_handle(value: i64) -> bool {
    if !crate::value::is_address(value) || !(value as usize).is_multiple_of(8) {
        return false;
    }
    match guarded_magic(value) {
        // SAFETY: the second half of the aligned word whose first was just read.
        Some(TENSOR_MAGIC | TENSOR_FREED) => unsafe {
            *(value as *const u32).add(1) == TENSOR_GUARD
        },
        Some(crate::quantize::QTENSOR_MAGIC | crate::quantize::QTENSOR_FREED) => true,
        _ => false,
    }
}

/// Take a reference to a value of unknown type, if it is a tensor.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_value_retain(value: i64) {
    if is_live_tensor(value) {
        nsl_tensor_retain(value);
    }
}

/// `value` if it is a tensor, else 0: what a statement's cleanup, which only
/// takes tensors, releases.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_value_handle(value: i64) -> i64 {
    if is_live_tensor(value) { value } else { 0 }
}

/// Release a compiler-emitted *transient* once the tape is done with: at once
/// when nothing records, else at `nsl_tape_stop`. The `@flash_attention` launch
/// releases its contiguous and expanded operand copies this way
/// (`nsl-codegen/src/expr/calls.rs`).
///
/// A transient that no op saves does not need this: a tape names values by id
/// and holds its own reference to whatever a backward reads, so an
/// intermediate can be released as soon as its last consumer has run, as the
/// naive attention chain does with `nsl_tensor_free`. Waiting for the tape
/// keeps it alive through the whole backward.
///
/// The free itself is the refcount-decrementing `nsl_tensor_free_if_valid`, so
/// any other holder (a tape lease, an alias) keeps the storage alive.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_free_transient(ptr: i64) {
    if crate::autodiff::is_recording() {
        // Deferred, not dropped: `nsl_tape_stop` performs the decrement once
        // the backward has consumed the tape.
        crate::autodiff::defer_transient_free(ptr);
        return;
    }
    nsl_tensor_free_if_valid(ptr);
}

/// ELTLS instrumentation: read the total number of actual frees performed by
/// `nsl_tensor_free_if_valid`. A non-zero value indicates tensors escaping
/// producer-site ownership tracking and being cleaned up by the runtime epilog
/// sweep — the value should trend to zero as ELTLS rollout completes.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_debug_epilog_free_count() -> u64 {
    NSL_DEBUG_EPILOG_FREE_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// ELTLS instrumentation: reset the epilog free counter to zero.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_debug_epilog_free_reset() {
    NSL_DEBUG_EPILOG_FREE_COUNT.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// `x.clone()` as written in NSL source: a copy the autodiff tape can see.
///
/// [`nsl_tensor_clone`] is the runtime's own copy primitive and records
/// nothing -- it is called from hundreds of places that must not grow the
/// tape. But a clone the PROGRAM asked for is a differentiable identity,
/// and its result carries a fresh tape id: left unrecorded, the graph
/// stopped at it, and `let c = w.clone()` followed by any loss on `c` gave
/// `w` a gradient of exactly zero. A same-shape `Reshape` node is the
/// established metadata-only relabel (see the identity arm of
/// `nsl_tensor_dropout`): backward passes the gradient through unchanged.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_clone_traced(tensor_ptr: i64) -> i64 {
    let out = nsl_tensor_clone(tensor_ptr);
    if autodiff::is_recording() {
        let input_shape = autodiff::tape_shape(NslTensor::from_ptr(tensor_ptr));
        autodiff::maybe_record(autodiff::TapeOp::Reshape {
            a: tensor_ptr,
            out,
            input_shape,
        });
    }
    out
}

/// The copy a read of a container's tensor makes. A `none` stored there (a
/// null handle) reads back as `none`, as from a model field, a list or a
/// tuple; there is nothing to copy.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_clone_stored(tensor_ptr: i64) -> i64 {
    if tensor_ptr == 0 {
        return 0;
    }
    nsl_tensor_clone_traced(tensor_ptr)
}

/// A read of a container's tensor for an operator that only reads it: one
/// more reference to the stored tensor, for the caller to release, where
/// [`nsl_tensor_clone_stored`] gives a copy. Compiled code asks for it only
/// where nothing can write the tensor before the operator has run, and never
/// gives it to an operator to overwrite.
///
/// The copy is still made where its identity or its layout is needed: the
/// autodiff tape and the ONNX trace name a value by its address, a device
/// tensor takes the transfer paths, and a strided view is made row-major.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_lend_stored(tensor_ptr: i64) -> i64 {
    if tensor_ptr == 0 {
        return 0;
    }
    if !crate::quantize::is_qtensor(tensor_ptr) {
        let tensor = NslTensor::from_ptr_ref(tensor_ptr);
        if autodiff::is_recording()
            || is_tracing()
            || tensor.device != 0
            || !tensor.strides_are_row_major()
        {
            return nsl_tensor_clone_traced(tensor_ptr);
        }
    }
    nsl_tensor_retain(tensor_ptr);
    tensor_ptr
}

// === In-place mutation ops (NOT taped -- used outside grad blocks) ===

/// Extract the raw `data` field (device pointer) from an `NslTensor`.
///
/// Used by the train block (`stmt.rs::compile_train_block`) to forward
/// `batch["segment_ids"]` and `batch["doc_starts"]` device pointers to
/// `nsl_packing_metadata_set` per step (CFTP §4.3 activation, spec
/// `2026-05-17-pca-rope-activation-design.md`).
///
/// Returns 0 when `tensor_ptr == 0` (matches the runtime's null-passthrough
/// convention used at other FFI entry points). Any other handle must name a
/// live tensor: handing this the `data` pointer of a tensor rather than the
/// tensor itself used to return that pointer's first 8 bytes as if they were
/// a device address, which is the mistake `fused_linear_ce.rs`'s own probe
/// was written to diagnose.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_data_ptr(tensor_ptr: i64) -> i64 {
    if tensor_ptr == 0 {
        return 0;
    }
    NslTensor::from_ptr_ref(tensor_ptr).data as i64
}

/// BF16 matmul cast cache: an in-place write that bypasses the device-write
/// transport helpers — a PTX kernel mutating its destination, or a host
/// deref of managed memory (`write_scalar_from_f64`) — must stale the
/// destination's cached image itself. Transport-mediated writes (htod/dtod/
/// memset) are covered automatically by the probes in `cuda::inner`; the
/// call sites here are the belt where routing is internal to the extern.
/// One relaxed load when the cache never armed; no-op off-device.
#[inline]
pub(crate) fn evict_bf16_cast_image(t: &NslTensor) {
    #[cfg(feature = "cuda")]
    if t.device > 0 {
        crate::cuda::bf16_cast_cache::evict(t.data as u64);
    }
    #[cfg(not(feature = "cuda"))]
    let _ = t;
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_copy_data(dst_ptr: i64, src_ptr: i64) {
    #[cfg(feature = "interop")]
    crate::trace::refuse_write(dst_ptr);
    if dst_ptr == 0 || src_ptr == 0 {
        crate::nsl_log!(WARN, "nsl", "nsl: copy_data called with null ptr (dst={}, src={})", dst_ptr, src_ptr);
        return;
    }
    let dst = NslTensor::from_ptr_ref(dst_ptr);
    let src = NslTensor::from_ptr_ref(src_ptr);
    if dst.data.is_null() || src.data.is_null() {
        crate::nsl_log!(WARN, "nsl", "nsl: copy_data null data pointer (dst.data={:?}, src.data={:?})", dst.data, src.data);
        return;
    }
    if dst.device == 0 && !dst.has_writable_storage() {
        crate::nsl_log!(ERROR, "nsl", "nsl: copy_data cannot write into borrowed CPU storage");
        std::process::abort();
    }
    assert_eq!(
        dst.len, src.len,
        "nsl_tensor_copy_data: dst len {} != src len {}",
        dst.len, src.len
    );
    assert_eq!(
        dst.dtype, src.dtype,
        "nsl_tensor_copy_data: dtype mismatch (dst={}, src={})",
        dst.dtype, src.dtype
    );
    // Self-copy is a no-op. The optimizer-state offload envelope stages
    // state with `to_device_like`, which on a same-device (CPU) run returns
    // the SAME tensor with a refcount bump — the copy-back then sees
    // dst.data == src.data, and copy_nonoverlapping would be UB.
    let row_major = dst.is_contiguous() && src.is_contiguous();
    if dst.data == src.data && row_major {
        return;
    }
    let byte_count = (dst.len as usize) * dst.element_size();
    // Before the bytes change, as for an element write.
    crate::autodiff::record_copy(dst_ptr, src_ptr);
    let dst = NslTensor::from_ptr_ref(dst_ptr);
    let src = NslTensor::from_ptr_ref(src_ptr);
    evict_bf16_cast_image(dst);
    if !row_major {
        copy_through_strides(dst, src);
        return;
    }
    // Handle device memory: use appropriate copy method
    #[cfg(feature = "cuda")]
    if dst.device > 0 && src.device > 0 {
        crate::cuda::inner::memcpy_dtod(dst.data, src.data, byte_count);
        return;
    } else if dst.device > 0 && src.device == 0 {
        crate::cuda::inner::memcpy_htod(dst.data, src.data, byte_count);
        return;
    } else if dst.device == 0 && src.device > 0 {
        crate::cuda::inner::memcpy_dtoh(dst.data, src.data, byte_count);
        return;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(src.data as *const u8, dst.data as *mut u8, byte_count);
    }
}

/// [`nsl_tensor_copy_data`] where a side is a view that is not row-major
/// (`x.T`, a `transpose`): element by element, through each side's strides.
/// The source is read whole first, as it may share storage with the
/// destination (`copy_data(x.T, x)`).
fn copy_through_strides(dst: &NslTensor, src: &NslTensor) {
    if dst.device > 0 || src.device > 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: copy_data of a transposed view is not supported on the GPU; take `.contiguous()` of the source and write into the tensor itself");
        std::process::abort();
    }
    // Byte offsets of a tensor's elements, in row-major order.
    let offsets = |t: &NslTensor| -> Vec<isize> {
        let size = t.element_size() as isize;
        let mut offsets = vec![0_isize];
        for d in 0..t.ndim as usize {
            let (len, stride) = unsafe { (*t.shape.add(d), *t.strides.add(d)) };
            offsets = offsets
                .iter()
                .flat_map(|&base| (0..len).map(move |i| base + (i * stride) as isize * size))
                .collect();
        }
        offsets
    };
    let repeats = (0..dst.ndim as usize).any(|d| unsafe { *dst.strides.add(d) == 0 && *dst.shape.add(d) > 1 });
    if repeats {
        crate::nsl_log!(ERROR, "nsl", "nsl: copy_data cannot write into an expanded view: several of its elements are one value");
        std::process::abort();
    }
    let size = dst.element_size();
    let mut values = vec![0_u8; src.len as usize * size];
    for (value, offset) in values.chunks_exact_mut(size).zip(offsets(src)) {
        unsafe { std::ptr::copy_nonoverlapping((src.data as *const u8).offset(offset), value.as_mut_ptr(), size) };
    }
    for (value, offset) in values.chunks_exact(size).zip(offsets(dst)) {
        unsafe { std::ptr::copy_nonoverlapping(value.as_ptr(), (dst.data as *mut u8).offset(offset), size) };
    }
}

// ---------------------------------------------------------------------------
// Optimizer-state offload envelope (P0.2): pinned host state, async DtoH
// copy-back on the per-thread transfer stream, and a drain point emitted
// once per optimizer step.
//
// Env kill-switches (read once, cached):
//   NSL_OFFLOAD_SYNC=1     — copy-back degrades to the synchronous path
//                            (nsl_offload_drain becomes a list-flush no-op).
//   NSL_OFFLOAD_PAGEABLE=1 — host state buffers use pageable heap memory
//                            instead of cuMemAllocHost (pinned).
// ---------------------------------------------------------------------------

/// NSL_OFFLOAD_SYNC=1 forces the offload copy-back onto the synchronous
/// path (kill-switch for the P0.2 async overlap).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))] // async path is cuda-only
pub(crate) fn offload_sync_forced() -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCED.get_or_init(|| {
        std::env::var("NSL_OFFLOAD_SYNC").map(|v| v == "1").unwrap_or(false)
    })
}

/// NSL_OFFLOAD_PAGEABLE=1 forces pageable host allocation for offloaded
/// optimizer state (kill-switch for the P0.2 pinned upgrade).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))] // pinned path is cuda-only
pub(crate) fn offload_pageable_forced() -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCED.get_or_init(|| {
        std::env::var("NSL_OFFLOAD_PAGEABLE").map(|v| v == "1").unwrap_or(false)
    })
}

thread_local! {
    /// Staged device tensors whose async DtoH copy-back is still in flight.
    /// Freed by `nsl_offload_drain` AFTER the transfer stream synchronizes —
    /// freeing them inline would hand the block back to the caching
    /// allocator while the copy still reads it. Thread-local to pair with
    /// the per-thread transfer stream.
    static OFFLOAD_DRAIN_TENSORS: std::cell::RefCell<Vec<i64>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(feature = "cuda")]
thread_local! {
    /// Raw transient DEVICE buffers (from `alloc_managed`, not full tensors)
    /// read by an in-flight async DtoH — the P0.3 quant-cast staging
    /// buffers. Freed via `free_managed` by `nsl_offload_drain` after sync.
    static OFFLOAD_DRAIN_DEVICE_BUFS: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Defer `nsl_tensor_free(ptr)` until the next `nsl_offload_drain()`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))] // enqueued by cuda-only paths
pub(crate) fn offload_defer_free_tensor(ptr: i64) {
    OFFLOAD_DRAIN_TENSORS.with(|l| l.borrow_mut().push(ptr));
}

/// Bound on in-flight drain-deferred device buffers (staged tensors +
/// quant-cast transients). Without a bound, EVERY parameter's staged
/// optimizer state stays device-resident until the single per-step drain
/// — at 1B/f32 that is the full m+v surface (~8 GB), exactly the memory
/// `--optim-state-offload` exists to evict, and a mid-loop OOM cannot
/// reclaim it (the caching allocator's recovery only drains POOLED
/// blocks). 4 buffers ≈ two params' (m, v) — enough pipeline depth for
/// the copy-back of param i to overlap the update of param i+1, with
/// residency bounded to O(2 params) instead of O(all params).
#[cfg(feature = "cuda")]
const OFFLOAD_MAX_INFLIGHT: usize = 4;

/// Inline flush point called BEFORE enqueueing a new async copy-back:
/// when the drain lists are saturated, synchronize the transfer stream
/// and free the deferred buffers. Flushing before (not after) the new
/// enqueue means the just-issued copy never loses its overlap window —
/// the sync only waits on copies that are `OFFLOAD_MAX_INFLIGHT` params
/// old and near-certainly complete.
#[cfg(feature = "cuda")]
pub(crate) fn offload_flush_if_saturated() {
    let inflight = OFFLOAD_DRAIN_TENSORS.with(|l| l.borrow().len())
        + OFFLOAD_DRAIN_DEVICE_BUFS.with(|l| l.borrow().len());
    if inflight >= OFFLOAD_MAX_INFLIGHT {
        nsl_offload_drain();
    }
}

/// Defer `free_managed(buf)` until the next `nsl_offload_drain()`.
#[cfg(feature = "cuda")]
pub(crate) fn offload_defer_free_device_buf(buf: *mut c_void) {
    OFFLOAD_DRAIN_DEVICE_BUFS.with(|l| l.borrow_mut().push(buf as usize));
}

/// Async sibling of `nsl_tensor_copy_data` that CONSUMES `src`.
///
/// Fast path (all of: cuda build, `src` device-resident, `dst` host-resident
/// with a PINNED data buffer, `NSL_OFFLOAD_SYNC` unset): issues the DtoH on
/// the per-thread transfer stream — ordered after the NULL-stream update
/// kernels that produced `src`, overlapping with the next parameter's
/// update — and defers `src`'s free to `nsl_offload_drain()`. The copy is
/// NOT observable in `dst` until the drain runs.
///
/// Fallback (anything else): exactly `nsl_tensor_copy_data(dst, src)`
/// followed by an inline `nsl_tensor_free(src)`.
///
/// Ownership contract: callers replace the emitted pair
/// `copy_data(dst, src); free(src)` with ONE call to this function, and
/// emit `nsl_offload_drain()` once per optimizer step after the per-param
/// loop exits.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_copy_data_async(dst_ptr: i64, src_ptr: i64) {
    #[cfg(feature = "cuda")]
    if dst_ptr != 0 && src_ptr != 0 && !offload_sync_forced() {
        let dst = NslTensor::from_ptr(dst_ptr);
        let src = NslTensor::from_ptr(src_ptr);
        if src.device > 0
            && dst.device == 0
            && !dst.data.is_null()
            && !src.data.is_null()
            && crate::cuda::inner::is_pinned(dst.data)
        {
            // Same guards as nsl_tensor_copy_data's sync path.
            debug_assert!(dst.is_contiguous(), "copy_data_async requires contiguous dst");
            debug_assert!(src.is_contiguous(), "copy_data_async requires contiguous src");
            assert_eq!(
                dst.len, src.len,
                "nsl_tensor_copy_data_async: dst len {} != src len {}",
                dst.len, src.len
            );
            assert_eq!(
                dst.dtype, src.dtype,
                "nsl_tensor_copy_data_async: dtype mismatch (dst={}, src={})",
                dst.dtype, src.dtype
            );
            // Bound in-flight staged buffers BEFORE enqueueing (review M1:
            // otherwise the whole m+v surface stays device-resident until
            // the per-step drain, defeating the offload).
            offload_flush_if_saturated();
            let byte_count = (dst.len as usize) * dst.element_size();
            crate::cuda::inner::memcpy_dtoh_async(dst.data, src.data, byte_count);
            offload_defer_free_tensor(src_ptr);
            return;
        }
    }
    nsl_tensor_copy_data(dst_ptr, src_ptr);
    nsl_tensor_free(src_ptr);
}

/// Drain point for the offload copy-back: synchronize the calling thread's
/// transfer stream, then free every staged tensor / transient device buffer
/// whose async DtoH was in flight. Emitted by codegen ONCE per optimizer
/// step, after the per-parameter loop exits. Cheap no-op when nothing was
/// enqueued (sync fallback path, CPU runs, non-offload builds).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_offload_drain() {
    #[cfg(feature = "cuda")]
    crate::cuda::inner::transfer_stream_synchronize();
    let tensors = OFFLOAD_DRAIN_TENSORS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    for p in tensors {
        nsl_tensor_free(p);
    }
    #[cfg(feature = "cuda")]
    {
        let bufs = OFFLOAD_DRAIN_DEVICE_BUFS.with(|l| std::mem::take(&mut *l.borrow_mut()));
        for b in bufs {
            crate::cuda::inner::free_managed(b as *mut c_void);
        }
    }
}

/// Allocate a zero-filled host data buffer for offloaded optimizer state:
/// PINNED (`cuMemAllocHost_v2`, tracked in the pinned registry so
/// `nsl_tensor_free` routes it back to `cuMemFreeHost`) when a CUDA
/// context is already live and `NSL_OFFLOAD_PAGEABLE=1` is not set;
/// pageable heap otherwise (silent fallback — a GPU-less run must behave
/// exactly like one without the pinned upgrade).
pub(crate) fn alloc_host_state_buffer(bytes: usize) -> *mut u8 {
    #[cfg(feature = "cuda")]
    if !offload_pageable_forced() && crate::cuda::inner::context_initialized() {
        match crate::cuda::inner::try_alloc_pinned(bytes) {
            Some(p) => {
                // cuMemAllocHost does not zero; offloaded moments must start at 0.
                unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes) };
                return p as *mut u8;
            }
            None => {
                // Page-lock limits / fragmented host memory: degrade to
                // pageable (copy-back falls to the sync path) instead of
                // aborting a multi-GB run. Warn once per process.
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    crate::nsl_log!(WARN, "offload", 
                        "[offload] cuMemAllocHost failed for a {} MB state buffer — \
                         falling back to PAGEABLE host memory (sync copy-back). \
                         Raise the process page-lock limit (ulimit -l) to restore \
                         the pinned/async path.",
                        bytes / (1024 * 1024)
                    );
                });
            }
        }
    }
    crate::memory::checked_alloc_zeroed(bytes)
}

/// Allocate a zero-filled HOST-resident f32 tensor with `template`'s shape,
/// regardless of the template's device (scaling campaign item 4 —
/// optimizer-state offload).
///
/// `nsl_tensor_zeros_like` inherits the template's placement, and the plain
/// CPU creation path allocates f64 (the CPU dtype convention) — neither
/// works for offloaded optimizer state, which must be CPU-resident f32 so
/// (a) `to_device_like` staging is a plain memcpy and (b) the DtoH
/// copy-back passes `nsl_tensor_copy_data`'s dtype-equality assert against
/// the staged GPU f32 working tensor.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_zeros_like_host_f32(template_ptr: i64) -> i64 {
    let t = NslTensor::from_ptr(template_ptr);
    // CPU-resident template: offload is meaningless (state would sit next
    // to the params anyway) and CPU params are f64 — an f32 state buffer
    // would trip the stdlib step's copy_data dtype assert. Delegate to the
    // plain like-placement allocation so a CPU run with the offload flag
    // behaves exactly like one without it.
    if t.device == 0 {
        return nsl_tensor_zeros_like(template_ptr);
    }
    let ndim = t.ndim;
    let len = t.len as usize;
    let shape = checked_alloc((ndim as usize).max(1) * std::mem::size_of::<i64>()) as *mut i64;
    for i in 0..ndim as usize {
        unsafe { *shape.add(i) = *t.shape.add(i) };
    }
    let strides = NslTensor::compute_strides(shape, ndim);
    // P0.2: pinned host memory when a CUDA context is live (template is
    // device-resident here, so one always is) — enables true async DMA on
    // the copy-back. NSL_OFFLOAD_PAGEABLE=1 restores the pageable buffer.
    let data = alloc_host_state_buffer(len * std::mem::size_of::<f32>());
    let out = Box::new(NslTensor::new(
        data as *mut c_void,
        shape,
        strides,
        ndim,
        len as i64,
        0, // CPU
        1, // f32
        1,
        0,
    ));
    NslTensor::publish(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_add_inplace(dst_ptr: i64, src_ptr: i64) {
    #[cfg(feature = "interop")]
    crate::trace::refuse_write(dst_ptr);
    // A dtype mismatch is refused (C5 step 4). It used to be cast into dst's
    // dtype here, for CPU-f64 gradient chains on a GPU run -- which stopped
    // existing when a download began keeping the f32 tag (step 2a).
    require_same_dtype("nsl_tensor_add_inplace", dst_ptr, src_ptr);
    let dst = NslTensor::from_ptr_ref(dst_ptr);
    evict_bf16_cast_image(dst);
    {
        // PCA Stage C hardening: reconcile a mismatched src instead of
        // aborting. Legitimate gradients can arrive as transpose VIEWS
        // (non-contiguous) or on the other device (any adjoint op that only
        // has a CPU lowering) — the non-inplace binary ops already reconcile
        // the device exactly like this. The warn-once keeps the perf smell
        // visible: a migrated src on every step means some producer op
        // should grow a device kernel.
        let src_probe = NslTensor::from_ptr_ref(src_ptr);
        if src_probe.device != dst.device || !src_probe.is_contiguous() {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            // NSL_RECONCILE_DEBUG=1 narrates EVERY reconciliation with the
            // tensor geometry — the once-warn alone cannot identify WHICH
            // producer is emitting mismatched gradients.
            static RECONCILE_DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let debug_all = *RECONCILE_DEBUG.get_or_init(|| {
                std::env::var("NSL_RECONCILE_DEBUG").ok().as_deref() == Some("1")
            });
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) || debug_all {
                let dims: Vec<i64> = (0..src_probe.ndim as usize)
                    .map(|i| unsafe { *src_probe.shape.add(i) })
                    .collect();
                crate::nsl_log!(INFO, "nsl", 
                    "[nsl] add_inplace: reconciling src (device {} -> {}, \
                     contiguous={}, shape={dims:?}) — repeated reconciliation is a perf \
                     smell (CPU-lowered producer on a GPU run?)",
                    src_probe.device, dst.device, src_probe.is_contiguous()
                );
            }
            let contig = if src_probe.is_contiguous() {
                src_ptr
            } else {
                nsl_tensor_contiguous(src_ptr)
            };
            let migrated = nsl_tensor_to_device_like(contig, dst_ptr);
            if migrated != 0 && migrated != src_ptr {
                nsl_tensor_add_inplace(dst_ptr, migrated);
                // Refcount balance (review finding): when `to_device_like`
                // is a same-placement no-op it returns `contig` itself with
                // an EXTRA refcount — so freeing `migrated` and `contig`
                // independently is correct in BOTH cases: distinct pointers
                // get one free each; an aliased pointer gets its rc dropped
                // twice (bump + original ownership).
                nsl_tensor_free(migrated);
                if contig != src_ptr {
                    nsl_tensor_free(contig);
                }
                return;
            }
            // Migration failed (returned 0 or the raw src): drop the temp
            // and fall through to the strict asserts, which will report the
            // residual mismatch loudly.
            if contig != src_ptr {
                nsl_tensor_free(contig);
            }
        }
    }
    let src = NslTensor::from_ptr_ref(src_ptr);
    debug_assert!(dst.is_contiguous(), "add_inplace requires contiguous dst");
    debug_assert!(src.is_contiguous(), "add_inplace requires contiguous src");
    if dst.device == 0 && !dst.has_writable_storage() {
        crate::nsl_log!(ERROR, "nsl", "nsl: add_inplace cannot write into borrowed CPU storage");
        std::process::abort();
    }
    assert_eq!(
        dst.len, src.len,
        "nsl_tensor_add_inplace: dst len {} != src len {}",
        dst.len, src.len
    );
    // Device memory: co-resident f32 operands take the elementwise add
    // kernel with the output aliased to dst — zero PCIe traffic, and
    // bit-identical to the old DtoH → f64 add → downcast → HtoD round-trip
    // (rounding the exact f64 sum of two f32 values to f32 equals the f32
    // sum). The FASE per-micro-batch accumulate (m_partial += scaled grad)
    // runs through here once per parameter per micro-batch, which made the
    // round-trip the dominant hidden host cost of large-model backwards.
    #[cfg(feature = "cuda")]
    if dst.device > 0 && src.device == dst.device && dst.dtype == 1 && src.dtype == 1 {
        crate::cuda::gpu_elementwise_binary_inplace(
            dst_ptr,
            src_ptr,
            crate::cuda::kernels::add_f32_ptx(),
            "nsl_add_f32\0",
        );
        return;
    }
    // Residual device cases (non-f32 device tensors): transfer to CPU,
    // compute, copy back.
    #[cfg(feature = "cuda")]
    if dst.device > 0 {
        let dst_cpu = nsl_tensor_to_device(dst_ptr, 0);
        let src_cpu = if src.device > 0 {
            nsl_tensor_to_device(src_ptr, 0)
        } else { src_ptr };
        // CPU add
        let dc = NslTensor::from_ptr_ref(dst_cpu);
        let sc = NslTensor::from_ptr_ref(src_cpu);
        if dc.dtype == 1 {
            for i in 0..dc.len as usize {
                unsafe { *dc.data_f32().add(i) += *sc.data_f32().add(i); }
            }
        } else {
            for i in 0..dc.len as usize {
                unsafe { *dc.data_f64().add(i) += *sc.data_f64().add(i); }
            }
        }
        // Copy result back to GPU. Since C5 step 2a a download keeps the tag,
        // so `dc` has dst's dtype and the f64 staging arm below is unreachable
        // (no device tensor is f64); it predates that, when the download
        // upcast f32 to f64 and an f64-sized HtoD would have overrun dst.
        let len = dc.len as usize;
        let f32_bytes = len * std::mem::size_of::<f32>();
        if dc.dtype == 1 {
            // CPU f32 → GPU f32: direct copy.
            crate::cuda::inner::memcpy_htod(dst.data, dc.data, f32_bytes);
        } else {
            // CPU f64 → GPU f32: stage the down-conversion in a heap buffer.
            let staging = checked_alloc(f32_bytes) as *mut f32;
            let src = dc.data as *const f64;
            for i in 0..len {
                unsafe { *staging.add(i) = *src.add(i) as f32; }
            }
            crate::cuda::inner::memcpy_htod(
                dst.data,
                staging as *const std::ffi::c_void,
                f32_bytes,
            );
            unsafe { checked_free(staging as *mut u8, f32_bytes); }
        }
        nsl_tensor_free(dst_cpu);
        if src_cpu != src_ptr { nsl_tensor_free(src_cpu); }
        return;
    }
    let len = dst.len as usize;
    // SAFETY: both hold `len` elements (asserted above), of one dtype
    // (refused otherwise), and this call is the one writing to `dst`.
    // Where both are NaN the source's survives.
    unsafe {
        if dst.dtype == DTYPE_F32 {
            elementwise::zip_in_place(dst.data_f32(), src.data_f32(), len, CHEAP, |d, s| s.plus(d));
        } else if dst.dtype == DTYPE_FP16 {
            let (d, s) = (dst.data as *mut u16, src.data as *const u16);
            elementwise::zip_in_place(d, s, len, CHEAP, |d, s| {
                f32_to_f16_bits(f16_bits_to_f32(s) + f16_bits_to_f32(d))
            });
        } else if dst.dtype == DTYPE_BF16 {
            let (d, s) = (dst.data as *mut u16, src.data as *const u16);
            elementwise::zip_in_place(d, s, len, CHEAP, |d, s| {
                f32_to_bf16_bits(bf16_bits_to_f32(s) + bf16_bits_to_f32(d))
            });
        } else if len > 0 {
            elementwise::zip_in_place(dst.data_f64(), src.data_f64(), len, CHEAP, |d, s| s.plus(d));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_zero_inplace(tensor_ptr: i64) {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    if tensor.device == 0 && !tensor.has_writable_storage() {
        crate::nsl_log!(ERROR, "nsl", "nsl: zero_inplace cannot write into borrowed CPU storage");
        std::process::abort();
    }
    let byte_count = (tensor.len as usize) * tensor.element_size();
    // Device memory: use memset
    #[cfg(feature = "cuda")]
    if tensor.device > 0 {
        evict_bf16_cast_image(tensor);
        crate::cuda::inner::memset_d8(tensor.data, byte_count);
        return;
    }
    unsafe {
        std::ptr::write_bytes(tensor.data as *mut u8, 0, byte_count);
    }
}

/// Elementwise in-place scale: `tensor *= scalar`.
///
/// No allocation.  CPU tensors mutate their storage directly; GPU tensors
/// round-trip through CPU for correctness (if this shows up in a profile,
/// add a dedicated GPU scale kernel — for now the path is unused by
/// FASE Deferred, which runs clipping on CPU-resident accumulator slots).
///
/// Used by FASE Deferred's two-phase gradient clip (Phase B) to apply
/// the global clip factor to each parameter's `m_partial` without
/// allocating a fresh tensor per parameter.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_mul_scalar_inplace(tensor_ptr: i64, scalar: f64) {
    if tensor_ptr == 0 {
        return;
    }
    let tensor = NslTensor::from_ptr(tensor_ptr);

    evict_bf16_cast_image(tensor);

    // Device-resident contiguous f32: in-place scale kernel, no PCIe.
    // The scalar rounds to f32 before the multiply (as every other GPU
    // scalar op already does); the old round-trip multiplied in f64 and
    // rounded after, so results can differ by ≤1 ulp when the scalar is
    // not exactly representable in f32 (e.g. a computed clip factor).
    // FASE's two-phase clip Phase B applies the factor through here once
    // per parameter per optimizer step.
    #[cfg(feature = "cuda")]
    if tensor.device > 0 && tensor.dtype == 1 && tensor.is_contiguous() {
        crate::cuda::gpu_scalar_op_inplace(
            tensor_ptr,
            scalar as f32,
            crate::cuda::kernels::mul_scalar_f32_ptx(),
            "nsl_mul_scalar_f32\0",
        );
        return;
    }

    #[cfg(feature = "cuda")]
    if tensor.device > 0 {
        // Round-trip: pull to CPU, scale, push back. The download keeps the
        // f32 tag (C5 step 2a), so the direct copy below is the path taken.
        // It used to widen to f64, and copying f64-sized bytes back into the
        // f32 device buffer reinterpreted f64 bit patterns as f32 (garbage);
        // the down-convert arm stays for any f64 that reaches here.
        let cpu_ptr = nsl_tensor_to_device(tensor_ptr, 0);
        nsl_tensor_mul_scalar_inplace(cpu_ptr, scalar);
        let cpu_tensor = NslTensor::from_ptr(cpu_ptr);
        let len = cpu_tensor.len as usize;
        let f32_bytes = len * std::mem::size_of::<f32>();
        if cpu_tensor.dtype == 1 {
            // CPU f32 → GPU f32: direct copy.
            crate::cuda::inner::memcpy_htod(tensor.data, cpu_tensor.data, f32_bytes);
        } else {
            // CPU f64 → GPU f32: stage the down-conversion in a heap buffer.
            let staging = checked_alloc(f32_bytes) as *mut f32;
            let src = cpu_tensor.data as *const f64;
            for i in 0..len {
                unsafe { *staging.add(i) = *src.add(i) as f32; }
            }
            crate::cuda::inner::memcpy_htod(
                tensor.data,
                staging as *const std::ffi::c_void,
                f32_bytes,
            );
            unsafe { checked_free(staging as *mut u8, f32_bytes); }
        }
        nsl_tensor_free(cpu_ptr);
        return;
    }

    #[cfg(not(feature = "cuda"))]
    if tensor.device > 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: mul_scalar_inplace: GPU path requires cuda feature");
        std::process::abort();
    }

    if !tensor.has_writable_storage() {
        crate::nsl_log!(ERROR, "nsl", "nsl: mul_scalar_inplace cannot write into borrowed CPU storage");
        std::process::abort();
    }

    let len = tensor.len as usize;
    // SAFETY: the buffer holds `len` elements and this call is the one writing.
    unsafe {
        if tensor.dtype == DTYPE_F32 {
            let s = scalar as f32;
            elementwise::map_in_place(tensor.data_f32(), len, CHEAP, move |v| v.times(s));
        } else if halfprec::is_half(tensor.dtype) {
            // In f32 with the number at f32 precision, rounded once.
            let s = scalar as f32;
            elementwise::map_dtype_in_place(tensor, move |v| v.times(s), move |v| v.times(scalar));
        } else if len > 0 {
            elementwise::map_in_place(tensor.data_f64(), len, CHEAP, move |v| v.times(scalar));
        }
    }
}

/// Create a zeros tensor on a specific device.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_zeros_on(shape_list: i64, device: i64) -> i64 {
    if device == 0 {
        return nsl_tensor_zeros(shape_list);
    }
    #[cfg(feature = "cuda")]
    {
        let list = NslList::from_ptr(shape_list);
        let ndim = list.len;
        let mut len: i64 = 1;
        let shape = checked_alloc((ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
        for i in 0..ndim as usize {
            let dim = list.peek(i);
            unsafe { *shape.add(i) = dim };
            len *= dim;
        }

        let data_size = (len as usize) * std::mem::size_of::<f32>();
        let data = crate::cuda::inner::alloc_managed(data_size);
        // Device memory: must use memset to zero (can't use write_bytes from CPU)
        crate::cuda::inner::memset_d8(data, data_size);

        let strides = NslTensor::compute_strides(shape, ndim);

        let tensor = Box::new(NslTensor::new(
            data,
            shape,
            strides,
            ndim,
            len,
            device as u8,
            1,
            1,
            0,
        ));
        NslTensor::publish(tensor)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = shape_list;
        crate::fatal::cuda_not_compiled();
    }
}

/// Create a zero-filled f16 (dtype=2, 2 bytes/element) tensor on the
/// requested device.
///
/// Used by the CSHA Tier C fused backward kernel's gradient-output
/// allocations (dq/dk/dv/dwq/dwk/dwv) — the PTX writes these via
/// `st.global.u16` at f16 element stride.  The classic `nsl_tensor_zeros_on`
/// hard-codes f32 (4 bytes/element), which leaves the upper bytes of each
/// element uninitialised and makes any subsequent f32 read interpret raw
/// f16 bits as f32 → garbage.  `dx` stays on the f32 helper because the
/// kernel writes it as f32; this helper exists specifically for the 6
/// f16-typed gradient outputs.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_zeros_f16_on(shape_list: i64, device: i64) -> i64 {
    if device == 0 {
        return crate::tensor::creation::tensor_from_shape_list_f16(shape_list, 0.0);
    }
    #[cfg(feature = "cuda")]
    {
        let list = NslList::from_ptr(shape_list);
        let ndim = list.len;
        let mut len: i64 = 1;
        let shape = checked_alloc((ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
        for i in 0..ndim as usize {
            let dim = list.peek(i);
            unsafe { *shape.add(i) = dim };
            len *= dim;
        }

        // 2 bytes/element for f16.
        let data_size = (len as usize) * 2;
        let data = crate::cuda::inner::alloc_managed(data_size);
        crate::cuda::inner::memset_d8(data, data_size);

        let strides = NslTensor::compute_strides(shape, ndim);

        let tensor = Box::new(NslTensor::new(
            data,
            shape,
            strides,
            ndim,
            len,
            device as u8,
            DTYPE_FP16,
            1,
            0,
        ));
        NslTensor::publish(tensor)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = shape_list;
        crate::fatal::cuda_not_compiled();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_zeros_like(tensor_ptr: i64) -> i64 {
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let shape_list = nsl_list_new();
    for i in 0..tensor.ndim as usize {
        unsafe {
            nsl_list_push(shape_list, *tensor.shape.add(i));
        }
    }
    // A host f16 or bf16 template gets zeros of its own dtype, as PyTorch's
    // zeros_like: gradient buffers and optimizer state are built from the
    // parameter, and the in-place ops refuse a mix of dtypes.
    if tensor.device == 0 && halfprec::is_half(tensor.dtype) {
        crate::list::nsl_list_free(shape_list);
        return halfprec::filled(tensor, tensor.dtype, 0.0);
    }
    // An f64 template (CPU only: no device holds f64) gets f64 zeros -- its
    // operand's dtype (C5 step 3); every other template keeps f32 zeros.
    let result = if tensor.dtype == 0 && tensor.device == 0 {
        creation::nsl_tensor_zeros_dtype(shape_list, 0)
    } else {
        nsl_tensor_zeros_on(shape_list, tensor.device as i64)
    };
    crate::list::nsl_list_free(shape_list);
    result
}

/// Create a ones tensor with the same shape and device as the input tensor
/// (and the same dtype for a host f64, f16 or bf16 template, as
/// `nsl_tensor_zeros_like`).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_ones_like(tensor_ptr: i64) -> i64 {
    let t = NslTensor::from_ptr(tensor_ptr);
    if t.device == 0 && halfprec::is_half(t.dtype) {
        return halfprec::filled(t, t.dtype, 1.0);
    }
    if t.device == 0 {
        let shape_list = nsl_list_new();
        for i in 0..t.ndim as usize {
            unsafe { nsl_list_push(shape_list, *t.shape.add(i)); }
        }
        let result = if t.dtype == 0 {
            creation::nsl_tensor_ones_dtype(shape_list, 0)
        } else {
            nsl_tensor_ones(shape_list)
        };
        crate::list::nsl_list_free(shape_list);
        return result;
    }
    #[cfg(feature = "cuda")]
    {
        let shape_list = nsl_list_new();
        for i in 0..t.ndim as usize {
            unsafe { nsl_list_push(shape_list, *t.shape.add(i)); }
        }
        let result = nsl_tensor_zeros_on(shape_list, t.device as i64);
        crate::list::nsl_list_free(shape_list);
        let result_t = NslTensor::from_ptr(result);
        let len = result_t.len as usize;
        let byte_size = len * std::mem::size_of::<f32>();
        // Fill via CPU staging buffer then memcpy to device (can't write device ptr from CPU)
        let staging = crate::memory::checked_alloc(byte_size) as *mut f32;
        for i in 0..len {
            unsafe { *staging.add(i) = 1.0f32; }
        }
        if byte_size == 12_582_912 {
            crate::nsl_log!(INFO, "nsl", 
                "[nsl] memcpy_htod@ones_like shape={:?} device={} dst_ptr={:?} src_ptr={:?}",
                get_shape_vec(result_t),
                result_t.device,
                result_t.data,
                staging
            );
        }
        crate::cuda::inner::memcpy_htod(
            result_t.data,
            staging as *const std::ffi::c_void,
            byte_size,
        );
        unsafe { crate::memory::checked_free(staging as *mut u8, byte_size); }
        result
    }
    #[cfg(not(feature = "cuda"))]
    {
        crate::fatal::cuda_not_compiled();
    }
}

// === Gradient utilities ===

/// Calls `f` with the storage offset of each element of a host tensor, in
/// row-major order of its shape, through its strides: a gradient can be a
/// transposed or sliced view, whose elements are not `data[0 .. len]`. With
/// `once_per_cell`, a broadcast (stride 0) dimension is visited only once, so
/// an in-place write touches no element twice.
fn for_each_element_offset(t: &NslTensor, once_per_cell: bool, mut f: impl FnMut(usize)) {
    let ndim = t.ndim as usize;
    let strides: Vec<i64> = (0..ndim).map(|d| unsafe { *t.strides.add(d) }).collect();
    let dims: Vec<i64> = (0..ndim)
        .map(|d| {
            let size = unsafe { *t.shape.add(d) };
            if once_per_cell && strides[d] == 0 { size.min(1) } else { size }
        })
        .collect();
    let mut at = vec![0i64; ndim];
    let mut offset = 0i64;
    // A rank-0 tensor has one element (the empty product).
    for _ in 0..dims.iter().product::<i64>() {
        f(offset as usize);
        for d in (0..ndim).rev() {
            at[d] += 1;
            offset += strides[d];
            if at[d] < dims[d] {
                break;
            }
            offset -= strides[d] * dims[d];
            at[d] = 0;
        }
    }
}

/// Adds the sum of the squares of a host tensor's elements to `acc`.
fn add_sum_sq_host(tensor_ptr: i64, acc: &mut f64) {
    let t = NslTensor::from_ptr(tensor_ptr);
    if t.dtype == DTYPE_F32 || t.dtype == DTYPE_F64 {
        *acc += reduction::sum_tensor(tensor_ptr, |v| v * v);
    } else {
        // The 16-bit float dtypes (2-byte elements).
        for_each_element_offset(t, false, |o| {
            let v = t.read_scalar_as_f64(o);
            *acc += v * v;
        });
    }
}

/// Multiplies every element of a host tensor by `scale`, in place.
fn scale_host_in_place(t: &NslTensor, scale: f64) {
    let len = t.len as usize;
    if t.strides_are_row_major() && t.dtype == DTYPE_F32 {
        let s = scale as f32;
        for i in 0..len {
            unsafe { *t.data_f32().add(i) *= s };
        }
    } else if t.strides_are_row_major() && t.dtype == DTYPE_F64 {
        for i in 0..len {
            unsafe { *t.data_f64().add(i) *= scale };
        }
    } else if t.dtype == DTYPE_F32 {
        let s = scale as f32;
        for_each_element_offset(t, true, |o| unsafe { *t.data_f32().add(o) *= s });
    } else if t.dtype == DTYPE_F64 {
        for_each_element_offset(t, true, |o| unsafe { *t.data_f64().add(o) *= scale });
    } else {
        for_each_element_offset(t, true, |o| {
            t.write_scalar_from_f64(o, t.read_scalar_as_f64(o) * scale)
        });
    }
}

/// Whether two gradient handles name exactly the same elements.
fn same_elements(a: &NslTensor, b: &NslTensor) -> bool {
    a.data == b.data
        && a.ndim == b.ndim
        && (0..a.ndim as usize).all(|d| unsafe {
            *a.shape.add(d) == *b.shape.add(d) && *a.strides.add(d) == *b.strides.add(d)
        })
}

/// Sum of squared elements: `Σ x²`, returned as f64.
///
/// GPU tensors are transferred to CPU for the reduction (mirrors
/// `nsl_clip_grad_norm`); views are read through their strides.  Used by FASE
/// Deferred's two-phase gradient clipping to compute the global L2 norm.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_sum_sq(tensor_ptr: i64) -> f64 {
    if tensor_ptr == 0 {
        return 0.0;
    }
    let tensor = NslTensor::from_ptr(tensor_ptr);

    // GPU f32 tensors: fused device-side sum-of-squares reduction (the RAW
    // Σx² accumulator from the stats kernel), 16-byte readback instead of a
    // full-tensor DtoH + host loop. Uses the dedicated `gpu_tensor_sum_sq_f32`
    // helper — NOT `gpu_tensor_stats_f32`, whose slot 3 is the population std
    // (mean/std transform applied), so reading it here silently returned std
    // and collapsed the FASE gradient-clip global norm by ~n on GPU. The
    // kernel accumulates in f32 where the CPU path accumulates in f64 (the
    // same accumulation dtype every other GPU reduction already uses).
    // NSL_SUM_SQ_CPU=1 restores the exact-f64 CPU reduction for bisections.
    #[cfg(feature = "cuda")]
    if tensor.device > 0 && tensor.dtype == 1 {
        static FORCE_CPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let force_cpu = *FORCE_CPU.get_or_init(|| {
            std::env::var("NSL_SUM_SQ_CPU").ok().as_deref() == Some("1")
        });
        if !force_cpu {
            let contig = nsl_tensor_contiguous(tensor_ptr);
            let ss = crate::cuda::gpu_tensor_sum_sq_f32(contig);
            nsl_tensor_free(contig);
            return ss;
        }
    }

    // GPU tensors: transfer to CPU for reduction.
    let (cpu_ptr, was_gpu) = if tensor.device > 0 {
        (nsl_tensor_to_device(tensor_ptr, 0), true)
    } else {
        (tensor_ptr, false)
    };

    let mut acc: f64 = 0.0;
    add_sum_sq_host(cpu_ptr, &mut acc);

    if was_gpu {
        nsl_tensor_free(cpu_ptr);
    }
    acc
}

// === Gradient clipping ===

/// May `nsl_clip_grad_norm`'s device fast path handle this gradient?
///
/// That path reads and writes `data[0 .. len]` as a dense f32 run, so it may
/// only accept gradients for which that IS the tensor. A non-contiguous or
/// aliased gradient would have its norm computed from the wrong elements and,
/// worse, would have the first `len` floats of the OWNER's buffer scaled —
/// silently corrupting sibling tensors that were never in the clip list. Two
/// shipped bugs in this repo (the fp8 device guard and the PCA flash-backward
/// FFI) were exactly this class.
///
/// `is_contiguous` returns true for `ndim <= 1` without consulting the stride,
/// so the 1-D stride is checked explicitly.
#[cfg(feature = "cuda")]
fn device_clip_admissible(t: &NslTensor) -> bool {
    t.device != 0
        && t.dtype == 1
        && t.data_owner == 0
        && t.owns_data == 1
        && t.slab_managed == 0
        && t.is_contiguous()
        && (t.ndim != 1 || unsafe { *t.strides } == 1)
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_clip_grad_norm(grad_list_ptr: i64, max_norm: f64) {
    let list = NslList::from_ptr(grad_list_ptr);
    let num_grads = list.len as usize;

    // Device-resident fast path.
    //
    // The host path below copies EVERY gradient to the host to compute the
    // global norm, scales there, and copies every one back — and because host
    // tensors are f64 while device tensors are f32, the upload is twice the
    // size of the download. For Coder-50M that is about 560 MB of PCIe traffic
    // per step across ~57 gradients, which host profiling showed to be the
    // largest remaining cost in the step once cross-entropy was moved onto the
    // device. Reducing on the device instead moves 4 bytes per gradient.
    //
    // NSL_GPU_GRAD_CLIP=0 restores the host path. The device reduction
    // accumulates in f64, matching the host, so the norm agrees to the
    // reduction order rather than to f32 precision — this matters because the
    // norm feeds a `<= max_norm` comparison, where a systematically low sum
    // does not round the answer, it declines a clip that should have happened.
    #[cfg(feature = "cuda")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ON.get_or_init(|| {
            std::env::var("NSL_GPU_GRAD_CLIP").ok().as_deref() != Some("0")
        });

        let mut admissible = num_grads > 0;
        let mut any = false;
        for g in 0..num_grads {
            let ptr = list.share(g);
            if ptr == 0 {
                continue;
            }
            let t = NslTensor::from_ptr(ptr);
            if !device_clip_admissible(t) {
                admissible = false;
                break;
            }
            any = true;
        }

        if enabled && admissible && any {
            // Batched so the whole set costs one pipeline drain rather than one
            // per parameter. Duplicates are kept here: the host path downloads
            // an independent copy per list slot and sums over all of them, so a
            // gradient listed twice contributes twice to the norm.
            let ptrs: Vec<i64> = (0..num_grads)
                .map(|g| list.share(g))
                .collect();
            let sum_sq = crate::cuda::gpu_sum_sq_many_f32(&ptrs);
            let norm = sum_sq.sqrt();
            if norm <= max_norm {
                return;
            }
            let scale = (max_norm / (norm + 1e-8)) as f32;
            // Scaling, unlike the norm, must be applied ONCE per distinct
            // buffer. The host path scales a separate copy per slot and writes
            // each back, so a repeated gradient still ends up at scale*orig;
            // scaling in place per slot would give it scale^k instead. Tied
            // embeddings under `@tie_weights` put the same gradient in the list
            // more than once, so this is reachable.
            let mut scaled: Vec<*mut c_void> = Vec::with_capacity(num_grads);
            for g in 0..num_grads {
                let ptr = list.share(g);
                if ptr == 0 {
                    continue;
                }
                let t = NslTensor::from_ptr(ptr);
                if scaled.contains(&t.data) {
                    continue;
                }
                scaled.push(t.data);
                crate::cuda::gpu_scale_raw_f32(t.data, t.len as usize, scale);
            }
            return;
        }
    }

    // Collect grad pointers, transferring GPU tensors to CPU for computation
    let mut cpu_grads: Vec<(i64, bool)> = Vec::with_capacity(num_grads); // (ptr, was_gpu)
    for g in 0..num_grads {
        let tensor_ptr = list.share(g);
        if tensor_ptr == 0 {
            cpu_grads.push((0, false));
            continue;
        }
        let tensor = NslTensor::from_ptr(tensor_ptr);
        if tensor.device > 0 {
            // Transfer to CPU for norm computation
            let cpu_ptr = nsl_tensor_to_device(tensor_ptr, 0);
            cpu_grads.push((cpu_ptr, true));
        } else {
            cpu_grads.push((tensor_ptr, false));
        }
    }

    let mut sum_sq: f64 = 0.0;
    for &(ptr, _) in &cpu_grads {
        if ptr == 0 { continue; }
        add_sum_sq_host(ptr, &mut sum_sq);
    }
    let norm = sum_sq.sqrt();

    if norm <= max_norm {
        // Free temporary CPU copies
        for &(ptr, was_gpu) in &cpu_grads {
            if was_gpu && ptr != 0 { nsl_tensor_free(ptr); }
        }
        return;
    }

    let scale = max_norm / (norm + 1e-8);

    // Scale the original tensors (GPU or CPU)
    let mut scaled_on_host: Vec<i64> = Vec::new();
    for (g, &(cpu_ptr, was_gpu)) in cpu_grads.iter().enumerate() {
        let tensor_ptr = list.share(g);
        if tensor_ptr == 0 || cpu_ptr == 0 { continue; }
        let tensor = NslTensor::from_ptr(tensor_ptr);
        if !was_gpu {
            // A host gradient is scaled where it lies, through its strides.
            // The same elements listed twice (tied weights) count twice in
            // the norm but must be scaled once.
            if scaled_on_host
                .iter()
                .any(|&done| same_elements(NslTensor::from_ptr_ref(done), tensor))
            {
                continue;
            }
            scaled_on_host.push(tensor_ptr);
            scale_host_in_place(tensor, scale);
            continue;
        }
        // PRE-EXISTING LIMITATION of device gradients, made loud rather than
        // silent.
        //
        // The write-back below scales a CPU copy and pushes it back with
        // `nsl_tensor_copy_data`, which is stride-blind. For a NON-CONTIGUOUS
        // device gradient that writes `len` dense floats over `data[0 .. len]`
        // of the shared base buffer, so it scales the wrong elements and
        // clobbers whatever else aliases that region — silent gradient
        // corruption, not an error.
        //
        // Backward hands out dense f32 and bf16 gradients, so this is latent;
        // a strided in-place scale on the device is the real fix and is
        // deliberately not attempted here. Until then, say so instead of
        // corrupting memory quietly.
        if !tensor.is_contiguous() {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::nsl_log!(WARN, "nsl", 
                    "[nsl] warning: clip_grad_norm received a NON-CONTIGUOUS device gradient \
                     (slot {g}, ndim {}); the device write-back is stride-blind and would \
                     scale the wrong elements of the shared buffer. Skipping this \
                     gradient's rescale — the clipped norm is therefore not exact. \
                     Gradients are expected to be dense allocations; please report the \
                     model that produced this.",
                    tensor.ndim
                );
            }
            // The epilogue below frees every `was_gpu` copy, so do NOT free here.
            continue;
        }
        // Scale the CPU copy, then copy back to GPU
        scale_host_in_place(NslTensor::from_ptr(cpu_ptr), scale);
        // Convert the scaled CPU copy back through the standard device transfer path
        // so GPU f32 gradients don't receive an oversized raw f64 memcpy.
        let scaled_gpu = nsl_tensor_to_device(cpu_ptr, tensor.device as i64);
        nsl_tensor_copy_data(tensor_ptr, scaled_gpu);
        nsl_tensor_free(scaled_gpu);
    }

    // Free temporary CPU copies
    for &(ptr, was_gpu) in &cpu_grads {
        if was_gpu && ptr != 0 { nsl_tensor_free(ptr); }
    }
}

// === Embedding lookup ===

/// The shape of `embedding_lookup`'s output: the indices' shape (any rank)
/// followed by the table's row width. Returns `(shape, strides, ndim, len)`,
/// shape and strides freshly allocated for the new tensor.
pub(crate) fn embedding_output_shape(
    indices: &NslTensor,
    embed_dim: usize,
) -> (*mut i64, *mut i64, i64, i64) {
    let ndim = indices.ndim as usize + 1;
    let shape = checked_alloc(ndim * std::mem::size_of::<i64>()) as *mut i64;
    for i in 0..ndim - 1 {
        unsafe { *shape.add(i) = *indices.shape.add(i) };
    }
    unsafe { *shape.add(ndim - 1) = embed_dim as i64 };
    let strides = NslTensor::compute_strides(shape, ndim as i64);
    let len = NslTensor::total_elements(shape, ndim as i64);
    (shape, strides, ndim as i64, len)
}

/// The end of the program for an id that names no row of the table.
#[cold]
fn bad_row_id(raw: i64, rows: usize) -> ! {
    crate::nsl_log!(ERROR, "nsl", "nsl: embedding_lookup index {} out of bounds for vocab_size {}", raw, rows);
    std::process::abort();
}

/// Copies row `id(i)` of `table` to row `i` of `out`, for every `i` below `n`,
/// sharing the rows among threads. The table has `rows` rows of `width` bytes;
/// an id that names none of them ends the program. `id` reads the index tensor
/// where it lies: a copy of the ids as i64 would be twice the size of f32 ids.
///
/// # Safety
/// `table` holds `rows` rows, `out` has room for `n`, the two do not overlap,
/// and any thread may call `id` with an `i` below `n`.
unsafe fn gather_rows(
    table: *const u8,
    out: *mut u8,
    width: usize,
    rows: usize,
    n: usize,
    id: impl Fn(usize) -> i64 + Sync,
) {
    /// Rows of exactly `W` bytes: a copy of a length known here is a load and
    /// a store or two, not a call.
    unsafe fn fixed<const W: usize>(table: *const u8, out: *mut u8, row: &impl Fn(usize) -> usize, share: std::ops::Range<usize>) {
        for i in share {
            // SAFETY: `gather_rows`'s contract.
            unsafe { out.add(i * W).cast::<[u8; W]>().write(table.add(row(i) * W).cast::<[u8; W]>().read()) };
        }
    }
    // The caller checked host-resident ids, which is every id reaching the CPU
    // path. Checked again for any other, because the copy below is an unchecked
    // raw pointer add.
    let row = |i: usize| {
        let raw = id(i);
        if raw < 0 || raw >= rows as i64 {
            bad_row_id(raw, rows);
        }
        raw as usize
    };
    let (table, out) = (Shared(table as *mut u8), Shared(out));
    // A row costs a cache miss or two and then its bytes.
    par::split(n, 5 + width / 16, |share| {
        // Bound whole, so that the closure takes the `Shared`, not its pointer.
        let (table, out) = (table, out);
        let (table, out) = (table.0 as *const u8, out.0);
        // SAFETY: `gather_rows`'s contract; `share` is one thread's.
        unsafe {
            match width {
                4 => fixed::<4>(table, out, &row, share),
                8 => fixed::<8>(table, out, &row, share),
                16 => fixed::<16>(table, out, &row, share),
                32 => fixed::<32>(table, out, &row, share),
                64 => fixed::<64>(table, out, &row, share),
                128 => fixed::<128>(table, out, &row, share),
                _ => {
                    for i in share {
                        std::ptr::copy_nonoverlapping(table.add(row(i) * width), out.add(i * width), width);
                    }
                }
            }
        }
    });
}

/// Rows of the 2D table `weight` picked by `indices`: for indices of shape
/// `[d0, .., dk]` the result is `[d0, .., dk, embed_dim]` (PyTorch's
/// `nn.Embedding`).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_embedding_lookup(weight_ptr: i64, indices_ptr: i64) -> i64 {
    if crate::quantize::is_qtensor(weight_ptr) {
        return crate::quantize::qtensor_embedding_lookup(weight_ptr, indices_ptr);
    }
    let weight = NslTensor::from_ptr(weight_ptr);
    let indices = NslTensor::from_ptr(indices_ptr);

    if weight.ndim != 2 {
        crate::nsl_log!(ERROR, "nsl", "nsl: embedding_lookup requires 2D weight tensor (got {}D)", weight.ndim);
        std::process::abort();
    }

    // Bounds-check host-resident indices BEFORE dispatching, so the GPU arm
    // is covered too.
    //
    // `gpu_embedding_lookup` used to carry the comment "bounds checked by CPU
    // fallback before we get here" — that was false: the GPU arm returns
    // above the CPU loop that does the checking, so an out-of-range id read
    // out of bounds on the device with no fault and no NaN, just wrong rows.
    // The common shapes both land here host-resident: `batch.input_ids` comes
    // off the CPU DataLoader, and RotaryEmbedding's cached-table gather uses
    // `arange(0, seq_len)`. For the latter this check is what turns
    // `seq_len > max_seq_len` into a loud abort instead of a silent read past
    // the rotary table.
    //
    // Device-resident indices stay unchecked — validating them would mean a
    // D2H copy plus a sync on every lookup. That gap is real; it is not new,
    // and it is not closed here.
    //
    // The same pass notes whether the indices are exactly `0, 1, ..., n-1` as
    // f32 (`arange(0, n)`, RotaryEmbedding's gather): the GPU arm then reads a
    // device-resident copy of those values instead of uploading them, which
    // is a synchronous host-to-device copy per call. Exact float equality, so
    // only the vector the device copy holds qualifies.
    let mut host_iota = false;
    if indices.device == 0 && weight.ndim == 2 {
        let rows = unsafe { *weight.shape.add(0) };
        let n = indices.len as usize;
        // `read_index(i)` reads storage linearly: check the indices in their
        // logical order, which a strided (or expanded) view's storage is not.
        host_iota = with_row_major([indices_ptr], |[idx_rm]| {
            let indices = NslTensor::from_ptr_ref(idx_rm);
            let mut iota = indices.dtype == 1;
            for i in 0..n {
                let raw_idx = indices.read_index(i);
                if raw_idx < 0 || raw_idx >= rows {
                    crate::nsl_log!(ERROR, "nsl", "nsl: embedding_lookup index {} at position {} is out of bounds \
                         for a table with {} rows",
                        raw_idx, i, rows
                    );
                    std::process::abort();
                }
                if iota && unsafe { *indices.data_f32().add(i) } != i as f32 {
                    iota = false;
                }
            }
            iota
        });
    }

    // GPU path: launch fused embedding kernel when weight is on GPU.
    if weight.device > 0 {
        #[cfg(feature = "cuda")]
        {
            // The kernel reads both operands linearly: a strided view (a
            // transposed table, or ids after `.transpose(0, 1)`) has to be
            // materialized first.
            let out_ptr = with_row_major([weight_ptr, indices_ptr], |[w_rm, idx_rm]| {
                crate::cuda::gpu_embedding_lookup(w_rm, idx_rm, host_iota)
            });
            // Tape record on the GPU arm — mirrors the CPU record site below
            // (weight and indices saved with refcount bumps for backward).
            if autodiff::is_recording() {
                NslTensor::from_ptr(weight_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                NslTensor::from_ptr(indices_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                autodiff::maybe_record(autodiff::TapeOp::EmbeddingLookup {
                    weight: weight_ptr,
                    indices: indices_ptr,
                    out: out_ptr,
                    saved_weight: weight_ptr,
                    saved_indices: indices_ptr,
                });
            }
            return out_ptr;
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = host_iota;
            crate::fatal::cuda_not_compiled();
        }
    }

    let vocab_size = unsafe { *weight.shape.add(0) } as usize;
    let embed_dim = unsafe { *weight.shape.add(1) } as usize;
    let num_ids = indices.len as usize;

    let (out_shape, out_strides, out_ndim, out_len) = embedding_output_shape(indices, embed_dim);
    let out_dtype = weight.dtype;
    // Rows are copied byte for byte, at the table's own element width (an
    // fp16 table read at 8 bytes per element returned garbage). Block-packed
    // layouts have no per-row bytes to copy.
    assert_elementwise_byte_copy(out_dtype, "embedding_lookup");
    if out_dtype == DTYPE_INT8_BLOCKWISE {
        crate::fatal::die(
            crate::fatal::Fatal::UnsupportedDtype,
            "embedding_lookup: a blockwise-int8 table is not supported",
        );
    }
    let elem_size = dtype_element_size(out_dtype);
    let out_data_raw = checked_alloc((out_len as usize) * elem_size);

    // The copy below takes row `idx` as the `embed_dim` elements at storage
    // offset `idx * embed_dim`, and reads index i linearly: both need
    // row-major operands (a transposed weight is a strided view). The tape
    // record below still names the caller's tensors.
    with_row_major([weight_ptr, indices_ptr], |[w_rm, idx_rm]| {
        let weight = NslTensor::from_ptr_ref(w_rm);
        let indices = NslTensor::from_ptr_ref(idx_rm);
        let (table, width) = (weight.data as *const u8, embed_dim * elem_size);
        // SAFETY (both arms' `gather_rows`): the table holds `vocab_size` rows
        // of this many bytes, the output has a row for each of the `num_ids`
        // ids, and the index tensor is row-major with that many elements.
        macro_rules! gather {
            ($id:expr) => {{
                let id = $id;
                unsafe { gather_rows(table, out_data_raw, width, vocab_size, num_ids, id) }
            }};
        }
        match indices.dtype {
            DTYPE_F32 => {
                let ids = Shared(indices.data as *mut f32);
                gather!(|i| unsafe { *ids.at(i) } as i64);
            }
            DTYPE_I32 => {
                let ids = Shared(indices.data as *mut i32);
                gather!(|i| i64::from(unsafe { *ids.at(i) }));
            }
            _ => gather!(|i| NslTensor::from_ptr_ref(idx_rm).read_index(i)),
        }
    });

    // Output data was allocated via checked_alloc (CPU heap), so device must be 0.
    // Even though the weight is on GPU, the embedding lookup runs on CPU
    // (reading unified memory is fine from CPU). The output will be transferred
    // to GPU by reconcile_device when the next GPU operation uses it.
    let out = Box::new(NslTensor::new(
        out_data_raw as *mut c_void,
        out_shape,
        out_strides,
        out_ndim,
        out_len,
        0,  // CPU — data is in CPU heap, not CUDA unified memory
        out_dtype,
        1,
        0,
    ));
    let out_ptr = NslTensor::publish(out);

    if autodiff::is_recording() {
        NslTensor::from_ptr(weight_ptr).refcount.fetch_add(1, Ordering::SeqCst);
        NslTensor::from_ptr(indices_ptr).refcount.fetch_add(1, Ordering::SeqCst);
        autodiff::maybe_record(autodiff::TapeOp::EmbeddingLookup {
            weight: weight_ptr,
            indices: indices_ptr,
            out: out_ptr,
            saved_weight: weight_ptr,
            saved_indices: indices_ptr,
        });
    }

    out_ptr
}

// === LayerNorm & RMSNorm (fused runtime primitives) ===

/// An f32 or f64 element: LayerNorm, forward and backward, computes in f64 and
/// narrows the result.
pub(crate) trait Real: Copy + Send + Sync {
    fn wide(self) -> f64;
    fn narrow(v: f64) -> Self;
}

impl Real for f32 {
    #[inline(always)]
    fn wide(self) -> f64 { self as f64 }
    #[inline(always)]
    fn narrow(v: f64) -> Self { v as f32 }
}

impl Real for f64 {
    #[inline(always)]
    fn wide(self) -> f64 { self }
    #[inline(always)]
    fn narrow(v: f64) -> Self { v }
}

/// Some rows of a host LayerNorm, normalised by each row's own mean and
/// variance and then scaled and shifted.
struct LayerNormRows<T> {
    x: *const T,
    w: *const T,
    b: *const T,
    out: *mut T,
    rows: std::ops::Range<usize>,
    n: usize,
    eps: f64,
    /// Where each row's mean and inverse deviation go, if they are wanted.
    stats: Option<(*mut f64, *mut f64)>,
    /// How many of the tensor's rows are in a whole group of four. Only the
    /// choice between two NaNs reads it, see [`nan_row_sum`].
    grouped: usize,
}

/// Rows whose statistics are taken together. A row's sums are chains of
/// additions, each waiting for the one before; rows side by side keep the
/// adder busy.
const LAYERNORM_LANES: usize = 8;

/// The sum of a row that holds a NaN, or that adds +inf to -inf: the same
/// additions as the loop over several rows, with the choice between two NaNs
/// written out. The output shows that NaN, and its sign and payload must not
/// depend on how the rows happen to be grouped. The choice follows from the
/// row's index alone, and is the one the loop over rows in groups of four
/// gave when compiled for AVX-512 (its AVX2 copy kept other NaNs; every CPU
/// now gets this choice): in such a group an f32 (or half) row keeps the last
/// NaN, an f64 row keeps the first, or the last element if it is a NaN and the
/// row's length is odd; a row left over keeps the first.
#[cold]
fn nan_row_sum<T: Real>(row: &[T], grouped: bool) -> f64 {
    let n = row.len();
    let single = std::mem::size_of::<T>() == 4;
    row.iter().enumerate().fold(0.0, |sum, (j, &v)| {
        let v = v.wide();
        if grouped && (single || (n % 2 == 1 && j == n - 1)) { v.plus(sum) } else { sum.plus(v) }
    })
}

impl<T: Real> LayerNormRows<T> {
    /// Normalises the `L` rows from `first`.
    ///
    /// # Safety
    /// As for `layernorm_rows`, and the rows are this thread's.
    #[inline(always)]
    unsafe fn block<const L: usize>(&self, first: usize) {
        let n = self.n;
        // SAFETY (here and below): the caller's contract.
        let mut x: [&[T]; L] = [&[]; L];
        for (l, row) in x.iter_mut().enumerate() {
            *row = unsafe { std::slice::from_raw_parts(self.x.add((first + l) * n), n) };
        }
        // Every row's sums add in element order, in f64.
        let mut mean = [0.0_f64; L];
        elementwise::fold_rows(x, &mut mean, |_, sum, v| sum + v.wide());
        for (l, m) in mean.iter_mut().enumerate() {
            if m.is_nan() {
                *m = nan_row_sum(x[l], first + l < self.grouped);
            }
            *m /= n as f64;
        }
        let mut var = [0.0_f64; L];
        elementwise::fold_rows(x, &mut var, |l, sum, v| {
            let diff = v.wide() - mean[l];
            sum + diff * diff
        });
        let (w, b) = unsafe { (std::slice::from_raw_parts(self.w, n), std::slice::from_raw_parts(self.b, n)) };
        for l in 0..L {
            let row = first + l;
            let (mean, var) = (mean[l], var[l] / n as f64);
            // A variance that is NaN although the mean is not comes from an
            // infinite element. If `eps` is a NaN too, the output shows which
            // of the two the addition kept: chosen by the row's index, as for
            // the mean.
            let var_first = row < self.grouped && (std::mem::size_of::<T>() == 4 || row % 4 < 2);
            let spread = if var_first { var.plus(self.eps) } else { self.eps.plus(var) };
            let inv_std = 1.0 / spread.sqrt();
            let out = unsafe {
                if let Some((means, inv_stds)) = self.stats {
                    *means.add(row) = mean;
                    *inv_stds.add(row) = inv_std;
                }
                std::slice::from_raw_parts_mut(self.out.add(row * n).cast::<std::mem::MaybeUninit<T>>(), n)
            };
            for (((out, &x), &w), &b) in out.iter_mut().zip(x[l]).zip(w).zip(b) {
                out.write(T::narrow((x.wide() - mean).times(inv_std).times(w.wide()).plus(b.wide())));
            }
        }
    }
}

impl<T: Real> Kernel for LayerNormRows<T> {
    #[inline(always)]
    fn run(self) {
        let mut row = self.rows.start;
        // SAFETY: `layernorm_rows`'s contract; `rows` is one thread's.
        unsafe {
            while row + LAYERNORM_LANES <= self.rows.end {
                self.block::<LAYERNORM_LANES>(row);
                row += LAYERNORM_LANES;
            }
            if row + 4 <= self.rows.end {
                self.block::<4>(row);
                row += 4;
            }
            while row < self.rows.end {
                self.block::<1>(row);
                row += 1;
            }
        }
    }
}

/// LayerNorm of `num_rows` rows of `n` elements, shared among threads by rows.
///
/// # Safety
/// `x` and `out` hold `num_rows * n` elements and do not overlap, `w` and `b`
/// hold `n`, and the statistics, if given, `num_rows` each.
#[allow(clippy::too_many_arguments)]
unsafe fn layernorm_rows<T: Real>(
    x: *const T,
    w: *const T,
    b: *const T,
    out: *mut T,
    num_rows: usize,
    n: usize,
    eps: f64,
    stats: Option<(*mut f64, *mut f64)>,
) {
    let (x, w, b, out) = (Shared(x as *mut T), Shared(w as *mut T), Shared(b as *mut T), Shared(out));
    let stats = stats.map(|(m, s)| (Shared(m), Shared(s)));
    let grouped = num_rows - num_rows % 4;
    // About 1 ns an element: two passes of f64 additions and one over the
    // output.
    par::split_often(num_rows, n, |rows| {
        let (x, w, b, out) = (x, w, b, out);
        let stats = stats.map(|(m, s)| (m.0, s.0));
        elementwise::widest(LayerNormRows { x: x.0, w: w.0, b: b.0, out: out.0, rows, n, eps, stats, grouped });
    });
}

/// Some rows of a host RMSNorm: each divided by its own root mean square and
/// scaled.
struct RmsNormRows<T> {
    x: *const T,
    w: *const T,
    out: *mut T,
    rows: std::ops::Range<usize>,
    n: usize,
    eps: f64,
    /// Where each row's root mean square goes.
    rms: *mut f64,
}

/// The sum of the squares of a row that holds a NaN: the same additions as the
/// loop over several rows, with the choice between two NaNs written out. The
/// output shows that NaN. The choice follows from the element's index, and is
/// the one the loop over a single row gave: in each whole group of four the
/// last three take over from the NaN before them, any other element does not.
#[cold]
fn nan_row_square_sum<T: Real>(row: &[T]) -> f64 {
    let whole = row.len() - row.len() % 4;
    row.iter().enumerate().fold(0.0, |sum, (j, &v)| {
        let square = v.wide() * v.wide();
        if j < whole && j % 4 != 0 { square.plus(sum) } else { sum.plus(square) }
    })
}

impl<T: Real> RmsNormRows<T> {
    /// Normalises the `L` rows from `first`.
    ///
    /// # Safety
    /// As for `rmsnorm_rows`, and the rows are this thread's.
    #[inline(always)]
    unsafe fn block<const L: usize>(&self, first: usize) {
        let n = self.n;
        // SAFETY (here and below): the caller's contract.
        let mut x: [&[T]; L] = [&[]; L];
        for (l, row) in x.iter_mut().enumerate() {
            *row = unsafe { std::slice::from_raw_parts(self.x.add((first + l) * n), n) };
        }
        let mut sums = [0.0_f64; L];
        elementwise::fold_rows(x, &mut sums, |_, sum, v| sum + v.wide() * v.wide());
        let w = unsafe { std::slice::from_raw_parts(self.w, n) };
        for l in 0..L {
            let row = first + l;
            let sum = if sums[l].is_nan() { nan_row_square_sum(x[l]) } else { sums[l] };
            let rms = (sum / n as f64).plus(self.eps).sqrt();
            let out = unsafe {
                *self.rms.add(row) = rms;
                std::slice::from_raw_parts_mut(self.out.add(row * n).cast::<std::mem::MaybeUninit<T>>(), n)
            };
            for ((out, &x), &w) in out.iter_mut().zip(x[l]).zip(w) {
                out.write(T::narrow((x.wide() / rms).times(w.wide())));
            }
        }
    }
}

impl<T: Real> Kernel for RmsNormRows<T> {
    #[inline(always)]
    fn run(self) {
        let mut row = self.rows.start;
        // SAFETY: `rmsnorm_rows`'s contract; `rows` is one thread's.
        unsafe {
            while row + LAYERNORM_LANES <= self.rows.end {
                self.block::<LAYERNORM_LANES>(row);
                row += LAYERNORM_LANES;
            }
            if row + 4 <= self.rows.end {
                self.block::<4>(row);
                row += 4;
            }
            while row < self.rows.end {
                self.block::<1>(row);
                row += 1;
            }
        }
    }
}

/// RMSNorm of `num_rows` rows of `n` elements, shared among threads by rows.
///
/// # Safety
/// `x` and `out` hold `num_rows * n` elements, `w` holds `n` and `rms` has room
/// for `num_rows`; `out` and `rms` overlap nothing.
unsafe fn rmsnorm_rows<T: Real>(x: *const T, w: *const T, out: *mut T, num_rows: usize, n: usize, eps: f64, rms: *mut f64) {
    let (x, w, out, rms) = (Shared(x as *mut T), Shared(w as *mut T), Shared(out), Shared(rms));
    // About 1 ns an element: a pass of f64 additions and a division.
    par::split_often(num_rows, n, |rows| {
        let (x, w, out, rms) = (x, w, out, rms);
        elementwise::widest(RmsNormRows { x: x.0, w: w.0, out: out.0, rows, n, eps, rms: rms.0 });
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_layernorm(
    input_ptr: i64, weight_ptr: i64, bias_ptr: i64, eps: f64,
) -> i64 {
    require_norm_operands("layernorm", "nsl_tensor_layernorm", input_ptr, [("weight", weight_ptr), ("bias", bias_ptr)]);
    // GPU path: native fused LayerNorm kernel.
    {
        let input_ref = NslTensor::from_ptr(input_ptr);
        if input_ref.device > 0 {
            #[cfg(feature = "cuda")]
            {
                let target_device = input_ref.device as i64;
                // Ensure input is contiguous on GPU
                let c_input = nsl_tensor_contiguous(input_ptr);
                // Ensure gamma/beta are on GPU
                let g_gpu = nsl_tensor_to_device(weight_ptr, target_device);
                let b_gpu = nsl_tensor_to_device(bias_ptr, target_device);
                // The kernel reads both linearly: a view is copied first.
                let result = with_row_major([g_gpu, b_gpu], |[g, b]| {
                    crate::cuda::gpu_layernorm_f32(c_input, g, b, eps as f32)
                });
                nsl_tensor_free(c_input);
                nsl_tensor_free(g_gpu);
                nsl_tensor_free(b_gpu);
                if autodiff::is_recording() {
                    NslTensor::from_ptr_ref(input_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                    NslTensor::from_ptr_ref(weight_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                    // For backward, we need mean/inv_std which are computed on CPU fallback.
                    // Record the tape op with the original pointers; backward will use CPU redirect.
                    let input = NslTensor::from_ptr(input_ptr);
                    let ndim = input.ndim as usize;
                    let n = unsafe { *input.shape.add(ndim - 1) } as usize;
                    let num_rows = (input.len as usize).checked_div(n).unwrap_or(0);
                    // Compute mean/inv_std on CPU for the backward pass
                    let cpu_input = nsl_tensor_to_device(input_ptr, 0);
                    let ci = NslTensor::from_ptr(cpu_input);
                    let mean_shape = crate::memory::checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
                    unsafe { *mean_shape = num_rows as i64 };
                    let mean_strides = NslTensor::compute_strides(mean_shape, 1);
                    let mean_data = crate::memory::checked_alloc(num_rows * std::mem::size_of::<f64>()) as *mut f64;
                    let inv_std_shape = crate::memory::checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
                    unsafe { *inv_std_shape = num_rows as i64 };
                    let inv_std_strides = NslTensor::compute_strides(inv_std_shape, 1);
                    let inv_std_data = crate::memory::checked_alloc(num_rows * std::mem::size_of::<f64>()) as *mut f64;
                    for row in 0..num_rows {
                        let base = row * n;
                        let mut sum = 0.0_f64;
                        for j in 0..n {
                            let x = if ci.dtype == 1 { unsafe { *ci.data_f32().add(base + j) as f64 } }
                                    else { unsafe { *ci.data_f64().add(base + j) } };
                            sum += x;
                        }
                        let mean_val = sum / n as f64;
                        let mut var = 0.0_f64;
                        for j in 0..n {
                            let x = if ci.dtype == 1 { unsafe { *ci.data_f32().add(base + j) as f64 } }
                                    else { unsafe { *ci.data_f64().add(base + j) } };
                            let diff = x - mean_val;
                            var += diff * diff;
                        }
                        var /= n as f64;
                        unsafe {
                            *mean_data.add(row) = mean_val;
                            *inv_std_data.add(row) = 1.0 / (var + eps).sqrt();
                        }
                    }
                    nsl_tensor_free(cpu_input);
                    let mean_tensor = Box::new(NslTensor::new(
                        mean_data as *mut c_void, mean_shape, mean_strides, 1, num_rows as i64, 0, 0, 1, 0,
                    ));
                    let mean_ptr = NslTensor::publish(mean_tensor);
                    let inv_std_tensor = Box::new(NslTensor::new(
                        inv_std_data as *mut c_void, inv_std_shape, inv_std_strides, 1, num_rows as i64, 0, 0, 1, 0,
                    ));
                    let inv_std_ptr = NslTensor::publish(inv_std_tensor);
                    autodiff::maybe_record(autodiff::TapeOp::LayerNorm {
                        input: input_ptr, weight: weight_ptr, bias: bias_ptr, out: result,
                        saved_input: input_ptr, saved_mean: mean_ptr, saved_inv_std: inv_std_ptr, saved_weight: weight_ptr,
                    });
                }
                return result;
            }
            #[cfg(not(feature = "cuda"))]
            { crate::fatal::cuda_not_compiled(); }
        }
    }

    // f16 and bf16 compute in f32; the tape record below names the caller's
    // tensors.
    let ([x_ptr, w_ptr, b_ptr], half) =
        halfprec::Widened::new([input_ptr, weight_ptr, bias_ptr]);
    let input_ref = NslTensor::from_ptr_ref(x_ptr);
    let need_contig = !input_ref.is_contiguous();
    let effective_input_ptr = if need_contig { NslTensor::make_contiguous(x_ptr) } else { x_ptr };

    let input = NslTensor::from_ptr_ref(effective_input_ptr);

    let total = input.len as usize;
    let ndim = input.ndim as usize;
    let n = unsafe { *input.shape.add(ndim - 1) } as usize;
    let num_rows = total.checked_div(n).unwrap_or(0);

    let in_dtype = input.dtype;
    let out_shape = NslTensor::copy_shape(input.shape, ndim as i64);
    let out_strides = NslTensor::compute_strides(out_shape, ndim as i64);

    // Only the tape's backward pass reads the per-row statistics.
    let recording = autodiff::is_recording();
    let stats = recording.then(|| {
        let data = || checked_alloc(num_rows * std::mem::size_of::<f64>()) as *mut f64;
        (data(), data())
    });

    let elem_size = if in_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let out_data_raw = checked_alloc(total * elem_size);

    // The row loop reads `n` consecutive values of the weight and the bias,
    // so strided ones are copied first.
    with_row_major([w_ptr, b_ptr], |[w_rm, b_rm]| {
        if num_rows == 0 {
            return;
        }
        let weight = NslTensor::from_ptr_ref(w_rm);
        let bias = NslTensor::from_ptr_ref(b_rm);
        // SAFETY: the input is row-major with `num_rows` rows of `n`, the
        // output is new and of its size, weight and bias are row-major and
        // hold `n` values of the input's dtype (`require_norm_operands`), and
        // any statistics have room for a value per row.
        unsafe {
            if in_dtype == DTYPE_F32 {
                layernorm_rows(input.data_f32(), weight.data_f32(), bias.data_f32(), out_data_raw as *mut f32, num_rows, n, eps, stats);
            } else {
                layernorm_rows(input.data_f64(), weight.data_f64(), bias.data_f64(), out_data_raw as *mut f64, num_rows, n, eps, stats);
            }
        }
    });

    // Output allocated via checked_alloc (CPU heap) — device must be 0
    let out = Box::new(NslTensor::new(
        out_data_raw as *mut c_void,
        out_shape,
        out_strides,
        ndim as i64,
        total as i64,
        0,  // CPU — data is in CPU heap, not CUDA memory
        in_dtype,
        1,
        0,
    ));
    let out_ptr = half.narrow(NslTensor::publish(out));

    if let Some((mean_data, inv_std_data)) = stats {
        let per_row = |data: *mut f64| {
            let shape = checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
            unsafe { *shape = num_rows as i64 };
            let strides = NslTensor::compute_strides(shape, 1);
            NslTensor::publish(Box::new(NslTensor::new(
                data as *mut c_void, shape, strides, 1, num_rows as i64, 0, 0, 1, 0,
            )))
        };
        let mean_ptr = per_row(mean_data);
        let inv_std_ptr = per_row(inv_std_data);
        NslTensor::from_ptr_ref(input_ptr).refcount.fetch_add(1, Ordering::SeqCst);
        NslTensor::from_ptr_ref(weight_ptr).refcount.fetch_add(1, Ordering::SeqCst);
        autodiff::maybe_record(autodiff::TapeOp::LayerNorm {
            input: input_ptr, weight: weight_ptr, bias: bias_ptr, out: out_ptr,
            saved_input: input_ptr, saved_mean: mean_ptr, saved_inv_std: inv_std_ptr, saved_weight: weight_ptr,
        });
    }

    if need_contig { nsl_tensor_free(effective_input_ptr); }
    out_ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_rmsnorm(input_ptr: i64, weight_ptr: i64, eps: f64) -> i64 {
    require_norm_operands("rmsnorm", "nsl_tensor_rmsnorm", input_ptr, [("weight", weight_ptr)]);
    // GPU path: native fused RMSNorm kernel.
    {
        let input_ref = NslTensor::from_ptr(input_ptr);
        if input_ref.device > 0 {
            #[cfg(feature = "cuda")]
            {
                let target_device = input_ref.device as i64;
                let c_input = nsl_tensor_contiguous(input_ptr);
                let g_gpu = nsl_tensor_to_device(weight_ptr, target_device);
                // The kernel reads the weight linearly: a view is copied first.
                let result = with_row_major([g_gpu], |[g]| crate::cuda::gpu_rmsnorm_f32(c_input, g, eps as f32));
                nsl_tensor_free(c_input);
                nsl_tensor_free(g_gpu);
                if autodiff::is_recording() {
                    NslTensor::from_ptr_ref(input_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                    NslTensor::from_ptr_ref(weight_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                    // Compute rms on CPU for backward pass
                    let input = NslTensor::from_ptr(input_ptr);
                    let ndim = input.ndim as usize;
                    let n = unsafe { *input.shape.add(ndim - 1) } as usize;
                    let num_rows = (input.len as usize).checked_div(n).unwrap_or(0);
                    let cpu_input = nsl_tensor_to_device(input_ptr, 0);
                    let ci = NslTensor::from_ptr(cpu_input);
                    let rms_shape = crate::memory::checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
                    unsafe { *rms_shape = num_rows as i64 };
                    let rms_strides = NslTensor::compute_strides(rms_shape, 1);
                    let rms_data = crate::memory::checked_alloc(num_rows * std::mem::size_of::<f64>()) as *mut f64;
                    for row in 0..num_rows {
                        let base = row * n;
                        let mut sum_sq = 0.0_f64;
                        for j in 0..n {
                            let x = if ci.dtype == 1 { unsafe { *ci.data_f32().add(base + j) as f64 } }
                                    else { unsafe { *ci.data_f64().add(base + j) } };
                            sum_sq += x * x;
                        }
                        unsafe { *rms_data.add(row) = (sum_sq / n as f64 + eps).sqrt() };
                    }
                    nsl_tensor_free(cpu_input);
                    let rms_tensor = Box::new(NslTensor::new(
                        rms_data as *mut c_void, rms_shape, rms_strides, 1, num_rows as i64, 0, 0, 1, 0,
                    ));
                    let rms_ptr = NslTensor::publish(rms_tensor);
                    autodiff::maybe_record(autodiff::TapeOp::RMSNorm {
                        input: input_ptr, weight: weight_ptr, out: result,
                        saved_input: input_ptr, saved_rms: rms_ptr, saved_weight: weight_ptr,
                    });
                }
                return result;
            }
            #[cfg(not(feature = "cuda"))]
            { crate::fatal::cuda_not_compiled(); }
        }
    }

    // f16 and bf16 compute in f32; the tape record below names the caller's
    // tensors.
    let ([x_ptr, w_ptr], half) = halfprec::Widened::new([input_ptr, weight_ptr]);
    let input_ref = NslTensor::from_ptr_ref(x_ptr);
    let need_contig = !input_ref.is_contiguous();
    let effective_input_ptr = if need_contig { NslTensor::make_contiguous(x_ptr) } else { x_ptr };

    let input = NslTensor::from_ptr_ref(effective_input_ptr);

    let total = input.len as usize;
    let ndim = input.ndim as usize;
    let n = unsafe { *input.shape.add(ndim - 1) } as usize;
    let num_rows = total.checked_div(n).unwrap_or(0);

    let in_dtype = input.dtype;
    let out_shape = NslTensor::copy_shape(input.shape, ndim as i64);
    let out_strides = NslTensor::compute_strides(out_shape, ndim as i64);
    let elem_size = if in_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let out_data_raw = checked_alloc(total * elem_size);

    let rms_shape = checked_alloc(std::mem::size_of::<i64>()) as *mut i64;
    unsafe { *rms_shape = num_rows as i64 };
    let rms_strides = NslTensor::compute_strides(rms_shape, 1);
    let rms_data = checked_alloc(num_rows * std::mem::size_of::<f64>()) as *mut f64;

    // The row loop reads `n` consecutive values of the weight, so a strided
    // one is copied first.
    with_row_major([w_ptr], |[w_rm]| {
        if num_rows == 0 {
            return;
        }
        let weight = NslTensor::from_ptr_ref(w_rm);
        // SAFETY: the input is row-major with `num_rows` rows of `n`, the
        // output and the root mean squares are new and of those sizes, and the
        // weight is row-major and holds `n` values of the input's dtype
        // (`require_norm_operands`).
        unsafe {
            if in_dtype == DTYPE_F32 {
                let w = weight.data_f32();
                rmsnorm_rows(input.data_f32(), w, out_data_raw as *mut f32, num_rows, n, eps, rms_data);
            } else {
                let w = weight.data_f64();
                rmsnorm_rows(input.data_f64(), w, out_data_raw as *mut f64, num_rows, n, eps, rms_data);
            }
        }
    });

    // Output allocated via checked_alloc (CPU heap) — device must be 0
    let out = Box::new(NslTensor::new(
        out_data_raw as *mut c_void,
        out_shape,
        out_strides,
        ndim as i64,
        total as i64,
        0,  // CPU — data is in CPU heap, not CUDA memory
        in_dtype,
        1,
        0,
    ));
    let out_ptr = half.narrow(NslTensor::publish(out));

    let rms_tensor = Box::new(NslTensor::new(
        rms_data as *mut c_void,
        rms_shape,
        rms_strides,
        1,
        num_rows as i64,
        0,
        0,
        1,
        0,
    ));
    let rms_ptr = NslTensor::publish(rms_tensor);

    if autodiff::is_recording() {
        NslTensor::from_ptr_ref(input_ptr).refcount.fetch_add(1, Ordering::SeqCst);
        NslTensor::from_ptr_ref(weight_ptr).refcount.fetch_add(1, Ordering::SeqCst);
        autodiff::maybe_record(autodiff::TapeOp::RMSNorm {
            input: input_ptr, weight: weight_ptr, out: out_ptr,
            saved_input: input_ptr, saved_rms: rms_ptr, saved_weight: weight_ptr,
        });
    } else {
        nsl_tensor_free(rms_ptr);
    }

    if need_contig { nsl_tensor_free(effective_input_ptr); }
    out_ptr
}

/// Fused RMSNorm INPUT-gradient (dx) — one FFI in place of the ~11-op source-AD
/// decomposition. Computes the CORRECT RMSNorm dx (NO mean-subtract):
///   dx_j = g_j·ȳ_j/rms − x_j·Σ_k(ȳ_k·g_k·x_k)/(N·rms³),  rms=√(mean(x²)+eps)
/// recomputing rms internally (no saved-rms dependency). GPU uses the native
/// `nsl_rmsnorm_dx_bwd_f32` kernel (one block per row, one fused reduction);
/// CPU is the f64 reference. Emitted by source-AD's `RmsNormInputBackward` when
/// `--fuse-rmsnorm-backward` is set; equals the decomposition to f32 tolerance.
/// P5 item 20 slice A — fused RMSNorm GAMMA gradient (`--fuse-rmsnorm-backward`):
/// dgamma_j = sum_rows(dy_ij * x_ij / rms_i),  rms_i = sqrt(mean(x_i^2) + eps).
/// GPU: three deterministic launches (see `gpu_rmsnorm_dgamma_backward_f32`).
/// CPU: f64 reference with the same summation order.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_rmsnorm_dgamma_backward(
    dy_ptr: i64,
    x_ptr: i64,
    gamma_ptr: i64,
    eps: f64,
) -> i64 {
    // The input decides: gamma may be f32 (`require_norm_dtypes`), and its
    // gradient has its dtype.
    if let Some(dtype) = halfprec::host_half(x_ptr) {
        let operands = [dy_ptr, x_ptr, gamma_ptr];
        let dg = halfprec::with_f32(operands, |[dy, x, g]| nsl_rmsnorm_dgamma_backward(dy, x, g, eps));
        return match halfprec::host_half(gamma_ptr) {
            Some(_) => halfprec::narrow(dg, dtype),
            None => dg,
        };
    }
    require_backward_operands(dy_ptr, x_ptr, gamma_ptr);
    // Read only by the cuda device-dispatch below; the CPU arm re-binds `x`
    // from its contiguous copy.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let x = NslTensor::from_ptr(x_ptr);

    #[cfg(feature = "cuda")]
    if x.device > 0 {
        // Same acquire/free discipline as nsl_rmsnorm_dx_backward: every
        // acquire returns an OWNED ref (even no-op same-device/contiguous),
        // so each gets exactly one unconditional free.
        let dy_dev = nsl_tensor_to_device(dy_ptr, x.device as i64);
        let dy_c = nsl_tensor_contiguous(dy_dev);
        let x_c = nsl_tensor_contiguous(x_ptr);
        let g_dev = nsl_tensor_to_device(gamma_ptr, x.device as i64);
        let g_c = nsl_tensor_contiguous(g_dev);
        let dg = crate::cuda::gpu_rmsnorm_dgamma_backward_f32(dy_c, x_c, g_c, eps as f32);
        nsl_tensor_free(dy_dev);
        nsl_tensor_free(dy_c);
        nsl_tensor_free(x_c);
        nsl_tensor_free(g_dev);
        nsl_tensor_free(g_c);
        return dg;
    }

    // CPU reference (f64 accumulation, row-major order). Contiguous copies
    // first — the flat indexing below is meaningless on strided views
    // (review L4); all three acquires are owned refs, freed at the end.
    let dy_c = nsl_tensor_contiguous(dy_ptr);
    let x_c = nsl_tensor_contiguous(x_ptr);
    let g_c = nsl_tensor_contiguous(gamma_ptr);
    let dy = NslTensor::from_ptr(dy_c);
    let x = NslTensor::from_ptr(x_c);
    let gamma = NslTensor::from_ptr(g_c);
    let ndim = x.ndim as usize;
    let n = unsafe { *x.shape.add(ndim - 1) } as usize;
    let total = x.len as usize;
    let num_rows = total.checked_div(n).unwrap_or(0);
    let nf = n as f64;

    let rd = |t: &NslTensor, i: usize| -> f64 {
        if t.dtype == 1 { unsafe { *t.data_f32().add(i) as f64 } } else { unsafe { *t.data_f64().add(i) } }
    };
    let g_shape: Vec<i64> = (0..gamma.ndim as usize)
        .map(|i| unsafe { *gamma.shape.add(i) })
        .collect();
    let dg_ptr = crate::cpu::create_tensor_with_shape_rs_dtype(&g_shape, gamma.dtype);
    let dg = NslTensor::from_ptr(dg_ptr);

    let mut rinv = vec![0.0_f64; num_rows];
    for (row, r) in rinv.iter_mut().enumerate() {
        let base = row * n;
        let mut sum_sq = 0.0_f64;
        for j in 0..n {
            let v = rd(x, base + j);
            sum_sq += v * v;
        }
        *r = 1.0 / (sum_sq / nf + eps).sqrt();
    }
    for j in 0..n {
        let mut acc = 0.0_f64;
        for (row, r) in rinv.iter().enumerate() {
            let i = row * n + j;
            acc += rd(dy, i) * rd(x, i) * r;
        }
        if gamma.dtype == 1 {
            unsafe { *dg.data_f32().add(j) = acc as f32 };
        } else {
            unsafe { *dg.data_f64().add(j) = acc };
        }
    }
    nsl_tensor_free(dy_c);
    nsl_tensor_free(x_c);
    nsl_tensor_free(g_c);
    dg_ptr
}

/// What the RMSNorm backward ops ask of their operands before either device
/// reads them: `dy` has an element for each of `x`'s, and `gamma` a value for
/// each column of `x`'s last dimension.
fn require_backward_operands(dy: i64, x: i64, gamma: i64) {
    const OP: &str = "rmsnorm backward";
    require_param_len(OP, "weight", gamma, last_dim(OP, x));
    let (dy, x) = (NslTensor::from_ptr_ref(dy), NslTensor::from_ptr_ref(x));
    if dy.len != x.len {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!(
                "nsl: {OP} shape mismatch -- the gradient has {} elements but the input has {}",
                dy.len, x.len
            ),
        );
    }
}

/// Round 3 — the RMSNorm backward as one pass: `[dx, dgamma]` as an `NslList`,
/// the values `nsl_rmsnorm_dx_backward` (`res == 0`) or
/// `nsl_rmsnorm_dx_backward_add` (`res` the residual gradient) and
/// `nsl_rmsnorm_dgamma_backward` return for the same operands. The caller
/// takes both and frees the list.
///
/// On a device, f32 operands take one launch that reads `dy` and `x` once
/// (`gpu_rmsnorm_backward_fused_f32`): `dx` comes out bit-identical to the dx
/// op's; `dgamma` is the dgamma op's arithmetic over a finer row chunking, so
/// it is deterministic and within the same documented bound but not
/// bit-identical to it. Anything the fused kernels do not take (the CPU, a row
/// wider than their slots, a residual of another shape, device or dtype) runs
/// the two ops.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_rmsnorm_backward_fused(
    dy_ptr: i64,
    x_ptr: i64,
    gamma_ptr: i64,
    res_ptr: i64,
    eps: f64,
) -> i64 {
    require_backward_operands(dy_ptr, x_ptr, gamma_ptr);
    let pair = |dx: i64, dg: i64| {
        let list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(list, dx);
        crate::list::nsl_list_push(list, dg);
        list
    };
    #[cfg(feature = "cuda")]
    if let x = NslTensor::from_ptr(x_ptr)
        && x.device > 0
        && x.dtype == DTYPE_F32
    {
        let res_fits = res_ptr == 0 || {
            let r = NslTensor::from_ptr(res_ptr);
            r.shape_eq(x) && r.device == x.device && r.dtype == x.dtype
        };
        // A row the kernels' slots take, and at least one row; otherwise the two
        // ops, without acquiring anything first.
        let cols = if x.ndim > 0 {
            unsafe { *x.shape.add(x.ndim as usize - 1) }
        } else {
            0
        };
        let fits = cols > 0
            && x.len >= cols
            && nsl_kir::kernels::rmsnorm_bwd::slots_for(cols as u64).is_some();
        if res_fits && fits {
            // Owned refs, one unconditional free each (see nsl_rmsnorm_dx_backward).
            let dy_dev = nsl_tensor_to_device(dy_ptr, x.device as i64);
            let dy_c = nsl_tensor_contiguous(dy_dev);
            let x_c = nsl_tensor_contiguous(x_ptr);
            let g_dev = nsl_tensor_to_device(gamma_ptr, x.device as i64);
            let g_c = nsl_tensor_contiguous(g_dev);
            let r_c = (res_ptr != 0).then(|| nsl_tensor_contiguous(res_ptr));
            let fused =
                crate::cuda::gpu_rmsnorm_backward_fused_f32(dy_c, x_c, g_c, r_c, eps as f32, None);
            for t in [dy_dev, dy_c, x_c, g_dev, g_c] {
                nsl_tensor_free(t);
            }
            if let Some(r) = r_c {
                nsl_tensor_free(r);
            }
            if let Some((dx, dg)) = fused {
                return pair(dx, dg);
            }
        }
    }

    let dx = if res_ptr == 0 {
        nsl_rmsnorm_dx_backward(dy_ptr, x_ptr, gamma_ptr, eps)
    } else {
        nsl_rmsnorm_dx_backward_add(dy_ptr, x_ptr, gamma_ptr, res_ptr, eps)
    };
    let dg = nsl_rmsnorm_dgamma_backward(dy_ptr, x_ptr, gamma_ptr, eps);
    pair(dx, dg)
}

/// P5 slice C — fused RMSNorm dx + residual-gradient fold:
///   out = dx(dy, x, gamma, eps) + res
/// Replaces the adjoint-accumulate Add that followed the fused dx op.
/// Bit-exact with (dx then Add): the epilogue performs the same single
/// rn-rounded add, and IEEE addition is commutative so either accumulate
/// operand order matches. Mismatched `res` falls back to dx-then-add.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_rmsnorm_dx_backward_add(
    dy_ptr: i64,
    x_ptr: i64,
    gamma_ptr: i64,
    res_ptr: i64,
    eps: f64,
) -> i64 {
    if let Some(dtype) = halfprec::host_half(x_ptr) {
        let operands = [dy_ptr, x_ptr, gamma_ptr, res_ptr];
        return halfprec::in_f32(dtype, operands, |[dy, x, g, res]| {
            nsl_rmsnorm_dx_backward_add(dy, x, g, res, eps)
        });
    }
    require_backward_operands(dy_ptr, x_ptr, gamma_ptr);
    let x = NslTensor::from_ptr(x_ptr);
    let r = NslTensor::from_ptr(res_ptr);
    // Fallback for any shape/device/dtype mismatch: the exact decomposed
    // pair the compiler emitted before the fold.
    if !r.shape_eq(x) || r.device != x.device || r.dtype != x.dtype {
        let dx = nsl_rmsnorm_dx_backward(dy_ptr, x_ptr, gamma_ptr, eps);
        let out = nsl_tensor_add(dx, res_ptr, 0);
        nsl_tensor_free(dx);
        return out;
    }

    #[cfg(feature = "cuda")]
    if x.device > 0 {
        let dy_dev = nsl_tensor_to_device(dy_ptr, x.device as i64);
        let dy_c = nsl_tensor_contiguous(dy_dev);
        let x_c = nsl_tensor_contiguous(x_ptr);
        let g_dev = nsl_tensor_to_device(gamma_ptr, x.device as i64);
        let g_c = nsl_tensor_contiguous(g_dev);
        let r_c = nsl_tensor_contiguous(res_ptr);
        let dx = crate::cuda::gpu_rmsnorm_dx_backward_add_f32(dy_c, x_c, g_c, r_c, eps as f32);
        nsl_tensor_free(dy_dev);
        nsl_tensor_free(dy_c);
        nsl_tensor_free(x_c);
        nsl_tensor_free(g_dev);
        nsl_tensor_free(g_c);
        nsl_tensor_free(r_c);
        return dx;
    }

    // CPU: exact dx reference then the same single f64 add.
    let dx = nsl_rmsnorm_dx_backward(dy_ptr, x_ptr, gamma_ptr, eps);
    let out = nsl_tensor_add(dx, res_ptr, 0);
    nsl_tensor_free(dx);
    out
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_rmsnorm_dx_backward(
    dy_ptr: i64,
    x_ptr: i64,
    gamma_ptr: i64,
    eps: f64,
) -> i64 {
    if let Some(dtype) = halfprec::host_half(x_ptr) {
        return halfprec::in_f32(dtype, [dy_ptr, x_ptr, gamma_ptr], |[dy, x, g]| {
            nsl_rmsnorm_dx_backward(dy, x, g, eps)
        });
    }
    require_backward_operands(dy_ptr, x_ptr, gamma_ptr);
    let x = NslTensor::from_ptr(x_ptr);

    #[cfg(feature = "cuda")]
    if x.device > 0 {
        // Native GPU kernel — contiguous f32 on the input's device.
        let dy_dev = nsl_tensor_to_device(dy_ptr, x.device as i64);
        let dy_c = nsl_tensor_contiguous(dy_dev);
        let x_c = nsl_tensor_contiguous(x_ptr);
        let g_dev = nsl_tensor_to_device(gamma_ptr, x.device as i64);
        let g_c = nsl_tensor_contiguous(g_dev);
        let dx = crate::cuda::gpu_rmsnorm_dx_backward_f32(dy_c, x_c, g_c, eps as f32);
        // Both `nsl_tensor_to_device` and `nsl_tensor_contiguous` return an
        // OWNED ref — refcount++ even on a same-device / already-contiguous
        // no-op (they return the SAME pointer). So each acquire needs exactly
        // one free, UNCONDITIONALLY: guarding the to_device free on
        // `dev != ptr` leaks the no-op's extra ref (unbounded GPU growth on the
        // per-step `dy`). Mirrors the tensor/mod.rs:~1793 refcount-balance idiom.
        nsl_tensor_free(dy_dev);
        nsl_tensor_free(dy_c);
        nsl_tensor_free(x_c);
        nsl_tensor_free(g_dev);
        nsl_tensor_free(g_c);
        return dx;
    }

    // The CPU loop reads `dy`, `x` and `gamma` linearly. A strided adjoint
    // (the Transpose adjoint returns a view), input or weight was read in
    // storage order — `sum(rmsnorm(x).transpose(0, 1) * w)` came back up to
    // 0.99 off in an element. `nsl_rmsnorm_dgamma_backward` and the GPU arm
    // above already materialize all three.
    {
        let strided = [dy_ptr, x_ptr, gamma_ptr]
            .into_iter()
            .any(|p| !NslTensor::from_ptr_ref(p).is_contiguous());
        if strided {
            return with_row_major([dy_ptr, x_ptr, gamma_ptr], |[dy, x, g]| {
                nsl_rmsnorm_dx_backward(dy, x, g, eps)
            });
        }
    }

    // CPU reference (f64 accumulation).
    let dy = NslTensor::from_ptr(dy_ptr);
    let gamma = NslTensor::from_ptr(gamma_ptr);
    let ndim = x.ndim as usize;
    let n = unsafe { *x.shape.add(ndim - 1) } as usize;
    let total = x.len as usize;
    let num_rows = total.checked_div(n).unwrap_or(0);
    let nf = n as f64;

    let rd = |t: &NslTensor, i: usize| -> f64 {
        if t.dtype == 1 { unsafe { *t.data_f32().add(i) as f64 } } else { unsafe { *t.data_f64().add(i) } }
    };
    let shape: Vec<i64> = (0..ndim).map(|i| unsafe { *x.shape.add(i) }).collect();
    let dx_ptr = crate::cpu::create_tensor_with_shape_rs_dtype(&shape, x.dtype);
    let dx = NslTensor::from_ptr(dx_ptr);
    let write_dx = |i: usize, v: f64| {
        if x.dtype == 1 { unsafe { *dx.data_f32().add(i) = v as f32 } }
        else { unsafe { *dx.data_f64().add(i) = v } }
    };

    for row in 0..num_rows {
        let base = row * n;
        let mut sum_sq = 0.0_f64;
        let mut sum_dwx = 0.0_f64;
        for j in 0..n {
            let xj = rd(x, base + j);
            sum_sq += xj * xj;
            sum_dwx += rd(dy, base + j) * rd(gamma, j) * xj;
        }
        let rms = (sum_sq / nf + eps).sqrt().max(1e-12);
        let rms_cubed = rms * rms * rms;
        for j in 0..n {
            let xj = rd(x, base + j);
            let d = rd(gamma, j) * rd(dy, base + j) / rms - xj * sum_dwx / (nf * rms_cubed);
            write_dx(base + j, d);
        }
    }
    dx_ptr
}

// === Dropout ===

/// Rough cost of one element of a CPU dropout.
const DROPOUT_NS: usize = 5;

/// Calls `element(i, keep)` for every `i < len`, on several threads when it is
/// worth it: `keep` is 1 when the `i`-th draw of the training stream is at
/// least `p` and 0 otherwise, as in one loop over the elements.
fn dropout_draws(len: usize, p: f64, element: impl Fn(usize, f64) + Sync) {
    use rand::RngExt as _;
    crate::sampling::split_draws(len, 1, DROPOUT_NS, |range, rng| {
        for i in range {
            let keep = if rng.random::<f64>() >= p { 1.0 } else { 0.0 };
            element(i, keep);
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_dropout(tensor_ptr: i64, p: f64, training: i8) -> i64 {
    if training == 0 || p == 0.0 {
        let out = nsl_tensor_clone(tensor_ptr);
        // Identity dropout must still be DIFFERENTIABLE on the tape: the
        // clone carries a fresh tape_id, so without a recorded node the
        // graph silently disconnects here and everything upstream of the
        // dropout gets NO gradient (found by the p=0 arm of
        // dropout_backward_parity_gate). A same-shape Reshape is the
        // established metadata-only relabel — backward passes the gradient
        // through unchanged.
        if autodiff::is_recording() {
            let input_shape = autodiff::tape_shape(NslTensor::from_ptr(tensor_ptr));
            autodiff::maybe_record(autodiff::TapeOp::Reshape {
                a: tensor_ptr,
                out,
                input_shape,
            });
        }
        return out;
    }

    require_float_input("dropout", tensor_ptr);

    // GPU dispatch: native dropout kernel with per-element PRNG
    {
        let t = NslTensor::from_ptr(tensor_ptr);
        if t.device > 0 {
            #[cfg(feature = "cuda")]
            {
                let c_ptr = nsl_tensor_contiguous(tensor_ptr);
                let (result_ptr, mask_ptr) = crate::cuda::gpu_dropout_f32(c_ptr, p);
                nsl_tensor_free(c_ptr);
                // Record tape op for backward
                if autodiff::is_recording() {
                    // No refcount bump on a — identity-only (tape_id)
                    autodiff::maybe_record(autodiff::TapeOp::Dropout {
                        a: tensor_ptr, out: result_ptr, saved_mask: mask_ptr,
                        scale: 1.0 / (1.0 - p),
                    });
                } else {
                    nsl_tensor_free(mask_ptr);
                }
                return result_ptr;
            }
            #[cfg(not(feature = "cuda"))]
            { crate::fatal::cuda_not_compiled(); }
        }
    }

    // f16 and bf16 compute in f32; the tape record below names the caller's
    // tensor.
    let ([x_ptr], half) = halfprec::Widened::new([tensor_ptr]);
    let a = NslTensor::from_ptr(x_ptr);
    let len = a.len as usize;
    let ndim = a.ndim;
    let in_dtype = a.dtype;
    let shape = NslTensor::copy_shape(a.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let elem_size = if in_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let out_data_raw = checked_alloc(len * elem_size);

    let mask_shape = NslTensor::copy_shape(a.shape, ndim);
    let mask_strides = NslTensor::compute_strides(mask_shape, ndim);
    let mask_data = checked_alloc(len * std::mem::size_of::<f64>()) as *mut f64;

    // p = 1 drops every element. `1 / (1 - p)` is then infinite and the
    // output was `x * 0 * inf` = NaN in every element; the survivors' scale
    // is moot when there are none, so use 0.
    let scale = if p >= 1.0 { 0.0 } else { 1.0 / (1.0 - p) };

    // The loops read the input linearly while stamping row-major strides on
    // out and mask: read a row-major view (`nsl_tensor_dropout_fwd_mask`'s
    // CPU arm does the same). The tape record below names the caller's tensor.
    with_row_major([x_ptr], |[a_rm]| {
        let a = NslTensor::from_ptr(a_rm);
        // SAFETY, in both arms: `i < len`, which the input and both new
        // buffers hold, and no two calls share an `i`.
        let mask = Shared(mask_data);
        if in_dtype == 1 {
            let (x, out) = (Shared(a.data_f32()), Shared(out_data_raw as *mut f32));
            dropout_draws(len, p, |i, keep| unsafe {
                *mask.at(i) = keep;
                *out.at(i) = (*x.at(i) as f64 * keep * scale) as f32;
            });
        } else if len > 0 {
            let (x, out) = (Shared(a.data_f64()), Shared(out_data_raw as *mut f64));
            dropout_draws(len, p, |i, keep| unsafe {
                *mask.at(i) = keep;
                *out.at(i) = *x.at(i) * keep * scale;
            });
        }
    });

    let result = Box::new(NslTensor::new(
        out_data_raw as *mut c_void,
        shape,
        strides,
        ndim,
        len as i64,
        0,
        in_dtype,
        1,
        0,
    ));
    let result_ptr = half.narrow(NslTensor::publish(result));

    let mask_tensor = Box::new(NslTensor::new(
        mask_data as *mut c_void,
        mask_shape,
        mask_strides,
        ndim,
        len as i64,
        0,
        0,
        1,
        0,
    ));
    let mask_ptr = NslTensor::publish(mask_tensor);

    if autodiff::is_recording() {
        // No refcount bump on `a` — identity-only. No bump on the mask
        // either: the mask is TAPE-ONLY (no caller ever receives it), so the
        // tape takes the publish reference itself and `release_tape_op_refs`
        // frees it exactly once — the same accounting the GPU arm above has
        // always used. The former extra bump here stranded one mask per
        // training-mode CPU dropout call (review finding on 1def2b9f; pinned
        // by `cpu_tape_mode_dropout_mask_refcount_is_exactly_the_tapes`).
        autodiff::maybe_record(autodiff::TapeOp::Dropout {
            a: tensor_ptr, out: result_ptr, saved_mask: mask_ptr, scale,
        });
    } else {
        nsl_tensor_free(mask_ptr);
    }

    result_ptr
}

/// Source-AD dropout forward: returns an `NslList [out, mask]`, handing BOTH
/// tensors to the caller. `nsl_tensor_dropout`'s mask is tape-only (freed
/// when no tape is recording — exactly the source-AD execution mode); the
/// compiled source-AD backward needs the exact forward mask as an SSA value
/// (dx = dy * mask * 1/(1-p)), so this channel exists (precedent:
/// `nsl_sdpa_fused_forward`). Records NO tape op.
///
/// The CPU mask is produced in the INPUT's dtype (f32 mask for f32 input) so
/// the generic `Mul` backward stays same-dtype; the tape path keeps its
/// historical always-f64 CPU mask. The GPU mask is f32, as `gpu_dropout_f32`
/// has always produced.
///
/// Contract: 0 < p < 1. Statically-known p=0 is elided at extraction and
/// out-of-range p is refused at compile time, so a violation here is a
/// compiler bug — abort loudly rather than train on a wrong scale.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_dropout_fwd_mask(tensor_ptr: i64, p: f64) -> i64 {
    if !(p > 0.0 && p < 1.0) {
        crate::nsl_log!(ERROR, "nsl", "nsl: nsl_tensor_dropout_fwd_mask called with p={p} outside (0, 1) — \
             the compiler must elide p==0 and refuse out-of-range p"
        );
        std::process::abort();
    }

    require_float_input("dropout", tensor_ptr);

    // GPU dispatch: same kernel as the tape path (out, mask both f32).
    {
        let t = NslTensor::from_ptr(tensor_ptr);
        if t.device > 0 {
            #[cfg(feature = "cuda")]
            {
                let c_ptr = nsl_tensor_contiguous(tensor_ptr);
                let (result_ptr, mask_ptr) = crate::cuda::gpu_dropout_f32(c_ptr, p);
                nsl_tensor_free(c_ptr);
                let list = crate::list::nsl_list_new();
                crate::list::nsl_list_push(list, result_ptr);
                crate::list::nsl_list_push(list, mask_ptr);
                return list;
            }
            #[cfg(not(feature = "cuda"))]
            {
                crate::fatal::cuda_not_compiled();
            }
        }
    }

    if let Some(dtype) = halfprec::host_half(tensor_ptr) {
        // Drawn and scaled in f32; the output and the mask are then in the
        // input's dtype, which the backward's `Mul` needs.
        let list = halfprec::with_f32([tensor_ptr], |[x]| nsl_tensor_dropout_fwd_mask(x, p));
        for i in 0..2 {
            let wide = crate::list::nsl_list_get(list, i);
            crate::list::nsl_list_set(list, i, halfprec::narrow(wide, dtype));
        }
        return list;
    }

    // Read from a contiguous view: the loops below index linearly while
    // stamping row-major strides on out/mask, which is silently wrong for a
    // strided CPU view (and reads out of bounds for an expand view). The
    // already-contiguous fast path is a refcount bump, so the common case
    // stays zero-copy. Mirrors the GPU arm above.
    let c_ptr = nsl_tensor_contiguous(tensor_ptr);
    let a = NslTensor::from_ptr(c_ptr);
    let len = a.len as usize;
    let ndim = a.ndim;
    let in_dtype = a.dtype;
    let shape = NslTensor::copy_shape(a.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let elem_size = if in_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let out_data_raw = checked_alloc(len * elem_size);

    let mask_shape = NslTensor::copy_shape(a.shape, ndim);
    let mask_strides = NslTensor::compute_strides(mask_shape, ndim);
    let mask_data_raw = checked_alloc(len * elem_size);

    let scale = 1.0 / (1.0 - p);

    // SAFETY, in both arms: `i < len`, which the input and both new buffers
    // hold, and no two calls share an `i`.
    if in_dtype == 1 {
        let x = Shared(a.data_f32());
        let out = Shared(out_data_raw as *mut f32);
        let mask = Shared(mask_data_raw as *mut f32);
        dropout_draws(len, p, |i, keep| unsafe {
            *mask.at(i) = keep as f32;
            // Same rounding as the tape-path kernel: one f64 product,
            // one cast — keeps source-vs-tape forward bit-identical.
            *out.at(i) = (*x.at(i) as f64 * keep * scale) as f32;
        });
    } else if len > 0 {
        let x = Shared(a.data_f64());
        let out = Shared(out_data_raw as *mut f64);
        let mask = Shared(mask_data_raw as *mut f64);
        dropout_draws(len, p, |i, keep| unsafe {
            *mask.at(i) = keep;
            *out.at(i) = *x.at(i) * keep * scale;
        });
    }
    nsl_tensor_free(c_ptr);

    let result = Box::new(NslTensor::new(
        out_data_raw as *mut c_void,
        shape,
        strides,
        ndim,
        len as i64,
        0,
        in_dtype,
        1,
        0,
    ));
    let result_ptr = NslTensor::publish(result);

    let mask_tensor = Box::new(NslTensor::new(
        mask_data_raw as *mut c_void,
        mask_shape,
        mask_strides,
        ndim,
        len as i64,
        0,
        in_dtype,
        1,
        0,
    ));
    let mask_ptr = NslTensor::publish(mask_tensor);

    let list = crate::list::nsl_list_new();
    crate::list::nsl_list_push(list, result_ptr);
    crate::list::nsl_list_push(list, mask_ptr);
    list
}

/// Source-AD dropout forward that keeps what its backward needs in 32 bytes:
/// returns an `NslList [out, key]`, both caller-owned. Records no tape op.
///
/// On a device, `out` is `nsl_tensor_dropout_fwd_mask`'s output bit for bit
/// (same counter claim, same kernel arithmetic) and `key` is the launch's
/// counter base, threshold, scale and length (`cuda::gpu_dropout_key_f32`), from
/// which `nsl_tensor_dropout_bwd` redraws the mask. On the CPU the draw comes
/// from the thread-local sampling stream, whose position this key does not
/// keep, so `key` IS the mask, exactly as `nsl_tensor_dropout_fwd_mask`
/// returns it.
///
/// Contract: 0 < p < 1 (as `nsl_tensor_dropout_fwd_mask`).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_dropout_fwd_key(tensor_ptr: i64, p: f64) -> i64 {
    if !(p > 0.0 && p < 1.0) {
        crate::nsl_log!(
            ERROR,
            "nsl",
            "nsl: nsl_tensor_dropout_fwd_key called with p={p} outside (0, 1) — \
             the compiler must elide p==0 and refuse out-of-range p"
        );
        std::process::abort();
    }
    if NslTensor::from_ptr(tensor_ptr).device == 0 {
        return nsl_tensor_dropout_fwd_mask(tensor_ptr, p);
    }
    #[cfg(feature = "cuda")]
    {
        let c_ptr = nsl_tensor_contiguous(tensor_ptr);
        let (result_ptr, key_ptr) = crate::cuda::gpu_dropout_key_f32(c_ptr, p);
        nsl_tensor_free(c_ptr);
        let list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(list, result_ptr);
        crate::list::nsl_list_push(list, key_ptr);
        list
    }
    #[cfg(not(feature = "cuda"))]
    {
        crate::fatal::cuda_not_compiled();
    }
}

/// Source-AD dropout replay: the output `nsl_tensor_dropout_fwd_key` returned
/// for `tensor_ptr`, recomputed from its key (a CCR recompute clone of the
/// dropout, so checkpointing need not save the output). Bit-identical to the
/// forward's output when `tensor_ptr` holds the forward's input, which a
/// recompute guarantees: on a device the forward's instructions run over the
/// counter base the key holds; on the CPU the "key" is the mask and this is
/// the CPU forward's own arithmetic (one f64 product per element, one cast).
/// Records no tape op. Contract: 0 < p < 1, the forward's.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_dropout_apply(tensor_ptr: i64, key_ptr: i64, p: f64) -> i64 {
    if !(p > 0.0 && p < 1.0) {
        crate::nsl_log!(
            ERROR,
            "nsl",
            "nsl: nsl_tensor_dropout_apply called with p={p} outside (0, 1)"
        );
        std::process::abort();
    }
    if NslTensor::from_ptr(key_ptr).device > 0 {
        #[cfg(feature = "cuda")]
        {
            let c_ptr = nsl_tensor_contiguous(tensor_ptr);
            let out = crate::cuda::gpu_dropout_apply_f32(c_ptr, key_ptr, p);
            nsl_tensor_free(c_ptr);
            return out;
        }
        #[cfg(not(feature = "cuda"))]
        {
            crate::fatal::cuda_not_compiled();
        }
    }
    if let Some(dtype) = halfprec::all_half([tensor_ptr, key_ptr]) {
        return halfprec::in_f32(dtype, [tensor_ptr, key_ptr], |[x, key]| {
            nsl_tensor_dropout_apply(x, key, p)
        });
    }
    // CPU: `key_ptr` is the mask `nsl_tensor_dropout_fwd_mask` drew, in the
    // input's dtype and row-major.
    let c_ptr = nsl_tensor_contiguous(tensor_ptr);
    let a = NslTensor::from_ptr(c_ptr);
    let mask = NslTensor::from_ptr(key_ptr);
    if mask.len != a.len || mask.dtype != a.dtype || !mask.is_contiguous() {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!(
                "nsl_tensor_dropout_apply: the CPU mask does not match the input ({} element(s) \
                 of dtype {} against {} of dtype {})",
                mask.len, mask.dtype, a.len, a.dtype
            ),
        );
    }
    let len = a.len as usize;
    let ndim = a.ndim;
    let in_dtype = a.dtype;
    let shape = NslTensor::copy_shape(a.shape, ndim);
    let strides = NslTensor::compute_strides(shape, ndim);
    let elem_size = if in_dtype == 1 {
        std::mem::size_of::<f32>()
    } else {
        std::mem::size_of::<f64>()
    };
    let out_data_raw = checked_alloc(len * elem_size);
    let scale = 1.0 / (1.0 - p);
    if in_dtype == 1 {
        let out_data = out_data_raw as *mut f32;
        for i in 0..len {
            unsafe {
                let keep = *mask.data_f32().add(i) as f64;
                *out_data.add(i) = (*a.data_f32().add(i) as f64 * keep * scale) as f32;
            }
        }
    } else {
        let out_data = out_data_raw as *mut f64;
        for i in 0..len {
            unsafe {
                let keep = *mask.data_f64().add(i);
                *out_data.add(i) = *a.data_f64().add(i) * keep * scale;
            }
        }
    }
    nsl_tensor_free(c_ptr);
    NslTensor::publish(Box::new(NslTensor::new(
        out_data_raw as *mut c_void,
        shape,
        strides,
        ndim,
        len as i64,
        0,
        in_dtype,
        1,
        0,
    )))
}

/// Source-AD dropout backward over `nsl_tensor_dropout_fwd_key`'s second
/// result: `dx = (grad * m) * f32(1/(1-p))`, a new tensor with `grad`'s shape.
///
/// A device key: `m` is redrawn from the key (`cuda::gpu_dropout_bwd_f32`),
/// bit-identical to the mask `nsl_tensor_dropout_fwd_mask` would have stored,
/// and the two multiplies are those of the stored-mask backward. A CPU "key"
/// is the mask itself; this replays the decomposed stored-mask lowering
/// (`nsl_tensor_mul` by the mask, then by `nsl_tensor_scalar(1/(1-p), f32)`),
/// so the CPU arithmetic is unchanged too.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_dropout_bwd(grad_ptr: i64, key_ptr: i64, p: f64) -> i64 {
    if !(p > 0.0 && p < 1.0) {
        crate::nsl_log!(
            ERROR,
            "nsl",
            "nsl: nsl_tensor_dropout_bwd called with p={p} outside (0, 1)"
        );
        std::process::abort();
    }
    if let Some(dtype) = halfprec::all_half([grad_ptr, key_ptr]) {
        return halfprec::in_f32(dtype, [grad_ptr, key_ptr], |[g, key]| {
            nsl_tensor_dropout_bwd(g, key, p)
        });
    }
    let scale = 1.0 / (1.0 - p);
    if NslTensor::from_ptr(key_ptr).device == 0 {
        let masked = arithmetic::nsl_tensor_mul(grad_ptr, key_ptr, 0);
        let s = ad_ops::nsl_tensor_scalar(scale, 1);
        let dx = arithmetic::nsl_tensor_mul(masked, s, 0);
        nsl_tensor_free(s);
        nsl_tensor_free(masked);
        return dx;
    }
    #[cfg(feature = "cuda")]
    {
        // Element i of the key's stream is the i-th element in row-major
        // order (the forward drew over a contiguous copy of its input).
        let c_ptr = nsl_tensor_contiguous(grad_ptr);
        let dx = crate::cuda::gpu_dropout_bwd_f32(c_ptr, key_ptr, p);
        nsl_tensor_free(c_ptr);
        dx
    }
    #[cfg(not(feature = "cuda"))]
    {
        crate::fatal::cuda_not_compiled();
    }
}

// === Conv2d ===

/// The four dimensions of an operand of `op` that has to be 4-D.
fn shape_4d(op: &str, what: &str, t: &NslTensor) -> [usize; 4] {
    if t.ndim != 4 {
        crate::nsl_log!(ERROR, "nsl", "nsl: {op} needs a 4-D {what} (got a {}-D one)", t.ndim);
        std::process::abort();
    }
    // SAFETY: the header holds four dimensions.
    std::array::from_fn(|d| unsafe { *t.shape.add(d) } as usize)
}

/// Refuses the strides and paddings no kernel has a meaning for.
fn require_window(op: &str, strides: [i64; 2], pads: [i64; 2]) {
    if strides.iter().any(|&s| s <= 0) || pads.iter().any(|&p| p < 0) {
        crate::nsl_log!(ERROR, "nsl", "nsl: {op} needs a stride of at least 1 and a padding of at least 0 \
             (got stride {strides:?}, padding {pads:?})");
        std::process::abort();
    }
}

/// The geometry of a conv2d, or the end of the program when the operands do not
/// fit it: the kernels would read past them.
fn conv_geometry(
    input: &NslTensor, weight: &NslTensor, bias_ptr: i64, stride: [i64; 2], pad: [i64; 2],
) -> crate::conv::Conv {
    let op = "conv2d";
    require_window(op, stride, pad);
    let [n, ci, h, w] = shape_4d(op, "input", input);
    let [co, weight_ci, kh, kw] = shape_4d(op, "weight", weight);
    if weight_ci != ci {
        crate::nsl_log!(ERROR, "nsl", "nsl: conv2d input has {ci} channels but the weight takes {weight_ci}");
        std::process::abort();
    }
    if bias_ptr != 0 {
        let len = NslTensor::from_ptr_ref(bias_ptr).len;
        if len != co as i64 {
            crate::nsl_log!(ERROR, "nsl", "nsl: conv2d bias has {len} elements but the weight gives {co} channels");
            std::process::abort();
        }
    }
    let [sh, sw] = stride.map(|s| s as usize);
    let [ph, pw] = pad.map(|p| p as usize);
    let (Some(ho), Some(wo)) = (crate::conv::output_size(h, kh, sh, ph), crate::conv::output_size(w, kw, sw, pw))
    else {
        crate::nsl_log!(ERROR, "nsl", "nsl: conv2d kernel larger than padded input");
        std::process::abort();
    };
    crate::conv::Conv { n, ci, h, w, co, kh, kw, sh, sw, ph, pw, ho, wo }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_conv2d(
    input_ptr: i64, weight_ptr: i64, bias_ptr: i64,
    stride_h: i64, stride_w: i64, pad_h: i64, pad_w: i64,
) -> i64 {
    require_same_dtype("nsl_tensor_conv2d", input_ptr, weight_ptr);
    if bias_ptr != 0 {
        require_same_dtype("nsl_tensor_conv2d", input_ptr, bias_ptr);
    }
    let input = NslTensor::from_ptr(input_ptr);
    let g = conv_geometry(
        input, NslTensor::from_ptr(weight_ptr), bias_ptr, [stride_h, stride_w], [pad_h, pad_w],
    );

    // GPU dispatch: native conv2d kernel
    if input.device > 0 {
        #[cfg(feature = "cuda")]
        {
            let c_input = nsl_tensor_contiguous(input_ptr);
            // The kernel reads the weight and the bias linearly: a view is
            // copied first.
            let result = with_row_major([weight_ptr, bias_ptr], |[w, b]| {
                crate::cuda::gpu_conv2d_f32(
                    c_input, w, b,
                    stride_h as u64, stride_w as u64, pad_h as u64, pad_w as u64,
                )
            });
            nsl_tensor_free(c_input);
            // Record tape op on the result (same as CPU path)
            if autodiff::is_recording() {
                NslTensor::from_ptr(input_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                NslTensor::from_ptr(weight_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                autodiff::maybe_record(autodiff::TapeOp::Conv2d {
                    input: input_ptr, weight: weight_ptr, bias: bias_ptr, out: result,
                    saved_input: input_ptr, saved_weight: weight_ptr,
                    stride_h: g.sh, stride_w: g.sw, pad_h: g.ph, pad_w: g.pw,
                });
            }
            return result;
        }
        #[cfg(not(feature = "cuda"))]
        { crate::fatal::cuda_not_compiled(); }
    }

    // f16 and bf16 compute in f32; the tape record below names the caller's
    // tensors.
    let ([x_ptr, w_ptr, b_ptr], half) =
        halfprec::Widened::new([input_ptr, weight_ptr, bias_ptr]);
    let dtype = NslTensor::from_ptr(x_ptr).dtype;
    let elem_size = match dtype {
        DTYPE_F32 => std::mem::size_of::<f32>(),
        DTYPE_F64 => std::mem::size_of::<f64>(),
        other => crate::fatal::unsupported_dtype("nsl_tensor_conv2d", other),
    };

    let out_len = g.n * g.co * g.ho * g.wo;
    let out_shape = checked_alloc(4 * std::mem::size_of::<i64>()) as *mut i64;
    unsafe {
        *out_shape.add(0) = g.n as i64;
        *out_shape.add(1) = g.co as i64;
        *out_shape.add(2) = g.ho as i64;
        *out_shape.add(3) = g.wo as i64;
    }
    let out_strides = NslTensor::compute_strides(out_shape, 4);
    // The kernel writes every element before anything reads one.
    let out_data_raw = checked_alloc(out_len * elem_size);

    // The kernel reads row-major NCHW / OIHW buffers (and the bias linearly):
    // a transposed input or weight is a strided view, so read row-major ones.
    // Both AD modes run this forward; the tape record below names the caller's
    // tensors.
    with_row_major([x_ptr, w_ptr, b_ptr], |[x_rm, w_rm, b_rm]| {
        let data = |p: i64| if p == 0 { std::ptr::null() } else { NslTensor::from_ptr_ref(p).data };
        // SAFETY: row-major host tensors of the geometry's shapes and dtype,
        // and `out_data_raw` has room for the result.
        unsafe {
            if dtype == DTYPE_F32 {
                crate::conv::conv2d::<f32>(
                    &g, data(x_rm).cast(), data(w_rm).cast(), data(b_rm).cast(), out_data_raw.cast(),
                );
            } else {
                crate::conv::conv2d::<f64>(
                    &g, data(x_rm).cast(), data(w_rm).cast(), data(b_rm).cast(), out_data_raw.cast(),
                );
            }
        }
    });

    let result = Box::new(NslTensor::new(
        out_data_raw as *mut c_void,
        out_shape,
        out_strides,
        4,
        out_len as i64,
        0,
        dtype,
        1,
        0,
    ));
    let result_ptr = half.narrow(NslTensor::publish(result));

    if autodiff::is_recording() {
        NslTensor::from_ptr(input_ptr).refcount.fetch_add(1, Ordering::SeqCst);
        NslTensor::from_ptr(weight_ptr).refcount.fetch_add(1, Ordering::SeqCst);
        autodiff::maybe_record(autodiff::TapeOp::Conv2d {
            input: input_ptr, weight: weight_ptr, bias: bias_ptr, out: result_ptr,
            saved_input: input_ptr, saved_weight: weight_ptr,
            stride_h: g.sh, stride_w: g.sw, pad_h: g.ph, pad_w: g.pw,
        });
    }

    result_ptr
}

// === MaxPool2d ===

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_maxpool2d(
    input_ptr: i64, kernel_h: i64, kernel_w: i64, stride: i64, padding: i64,
) -> i64 {
    require_window("maxpool2d", [stride, stride], [padding, padding]);
    if kernel_h <= 0 || kernel_w <= 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: maxpool2d needs a kernel of at least 1 by 1 (got {kernel_h} by {kernel_w})");
        std::process::abort();
    }
    let input = NslTensor::from_ptr(input_ptr);
    let [n, c, h, w] = shape_4d("maxpool2d", "input", input);
    let kh = kernel_h as usize;
    let kw = kernel_w as usize;
    let s = stride as usize;
    let pad = padding as usize;

    // GPU dispatch: native maxpool2d kernel
    if input.device > 0 {
        #[cfg(feature = "cuda")]
        {
            let c_input = nsl_tensor_contiguous(input_ptr);
            let (result, argmax_vec) = crate::cuda::gpu_maxpool2d_f32(
                c_input, kernel_h as u64, kernel_w as u64, stride as u64, padding as u64,
            );
            nsl_tensor_free(c_input);
            // Record tape op with argmax indices
            if autodiff::is_recording() {
                NslTensor::from_ptr(input_ptr).refcount.fetch_add(1, Ordering::SeqCst);
                let saved_argmax: Vec<usize> = argmax_vec.iter().map(|&x| x as usize).collect();
                autodiff::maybe_record(autodiff::TapeOp::MaxPool2d {
                    a: input_ptr, out: result, saved_argmax,
                    input_shape: autodiff::TapeShape::from([n as i64, c as i64, h as i64, w as i64]),
                    by_plane: false,
                });
            }
            return result;
        }
        #[cfg(not(feature = "cuda"))]
        { crate::fatal::cuda_not_compiled(); }
    }

    // f16 and bf16 compute in f32; the tape record below names the caller's
    // tensor.
    let ([x_ptr], half) = halfprec::Widened::new([input_ptr]);
    let in_dtype = NslTensor::from_ptr(x_ptr).dtype;
    let elem_size = match in_dtype {
        DTYPE_F32 => std::mem::size_of::<f32>(),
        DTYPE_F64 => std::mem::size_of::<f64>(),
        other => crate::fatal::unsupported_dtype("nsl_tensor_maxpool2d", other),
    };

    let (Some(h_out), Some(w_out)) = (crate::conv::output_size(h, kh, s, pad), crate::conv::output_size(w, kw, s, pad))
    else {
        crate::nsl_log!(ERROR, "nsl", "nsl: maxpool2d kernel larger than padded input");
        std::process::abort();
    };
    let window = crate::conv::Window {
        planes: n * c, h, w, kh, kw, sh: s, sw: s, ph: pad, pw: pad, ho: h_out, wo: w_out,
    };

    let out_len = n * c * h_out * w_out;
    let out_shape = checked_alloc(4 * std::mem::size_of::<i64>()) as *mut i64;
    unsafe {
        *out_shape.add(0) = n as i64; *out_shape.add(1) = c as i64;
        *out_shape.add(2) = h_out as i64; *out_shape.add(3) = w_out as i64;
    }
    let out_strides = NslTensor::compute_strides(out_shape, 4);
    let out_data_raw = checked_alloc_zeroed(out_len * elem_size);

    // Only a backward reads the argmax, and only a recorded call has one.
    let mut argmax_indices: Vec<usize> = vec![0; if autodiff::is_recording() { out_len } else { 0 }];
    let argmax = if argmax_indices.is_empty() { std::ptr::null_mut() } else { argmax_indices.as_mut_ptr() };

    // The kernel pools a row-major NCHW buffer and saves each window's argmax
    // as a row-major (logical) input offset, which the backward scatters into
    // a fresh row-major gradient: read a row-major view of a strided input, or
    // both the output and the argmax slots are in storage order.
    with_row_major([x_ptr], |[x_rm]| {
        let data = NslTensor::from_ptr_ref(x_rm).data;
        // SAFETY: a row-major host `[n * c, h, w]`; the output and `argmax`
        // hold one element a window.
        unsafe {
            if in_dtype == DTYPE_F32 {
                crate::conv::maxpool2d::<f32>(&window, data.cast(), out_data_raw.cast(), argmax);
            } else {
                crate::conv::maxpool2d::<f64>(&window, data.cast(), out_data_raw.cast(), argmax);
            }
        }
    });

    let result = Box::new(NslTensor::new(
        out_data_raw as *mut c_void,
        out_shape,
        out_strides,
        4,
        out_len as i64,
        0,
        in_dtype,
        1,
        0,
    ));
    let result_ptr = half.narrow(NslTensor::publish(result));

    if autodiff::is_recording() {
        // No refcount bump on the input: `a` is identity-only (a tape_id
        // after assign_ids) and the op saves no tensor, so nothing would
        // release a bump (`release_tape_op_refs` has no MaxPool2d arm) --
        // it used to strand one input ref per recorded call.
        autodiff::maybe_record(autodiff::TapeOp::MaxPool2d {
            a: input_ptr, out: result_ptr, saved_argmax: argmax_indices,
            input_shape: autodiff::TapeShape::from([n as i64, c as i64, h as i64, w as i64]),
            // `conv::maxpool2d` keeps each window's argmax in its plane.
            by_plane: true,
        });
    }

    result_ptr
}

/// Add a 1-D bias of length `C` along the last dimension of a `[..., C]`
/// tensor (every leading dimension broadcast), as `x + b` does. Only 2-D
/// input used to be accepted, so the stdlib `Linear` and `MLP` refused a
/// `[batch, seq, features]` activation.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_bias_add(tensor_ptr: i64, bias_ptr: i64) -> i64 {
    require_same_dtype("nsl_tensor_bias_add", tensor_ptr, bias_ptr);
    let tensor = NslTensor::from_ptr(tensor_ptr);
    let bias = NslTensor::from_ptr(bias_ptr);

    if tensor.ndim < 1 { crate::nsl_log!(ERROR, "nsl", "nsl: bias_add needs a tensor of at least 1 dimension (got a 0-d one)"); std::process::abort(); }
    if bias.ndim != 1 { crate::nsl_log!(ERROR, "nsl", "nsl: bias_add requires 1D bias (got {}D)", bias.ndim); std::process::abort(); }
    // Checked before either device's arm: the GPU kernel reads
    // `bias[i % cols]` and read past a short bias, returning garbage.
    let cols = unsafe { *tensor.shape.add(tensor.ndim as usize - 1) } as usize;
    let bias_len = unsafe { *bias.shape.add(0) } as usize;
    if cols != bias_len {
        crate::nsl_log!(ERROR, "nsl", "nsl: bias_add shape mismatch -- tensor's last dimension is {} but bias has {} elements", cols, bias_len);
        std::process::abort();
    }

    // GPU path: launch fused bias_add kernel when tensor is on GPU.
    if tensor.device > 0 {
        #[cfg(feature = "cuda")]
        {
            let out_ptr = crate::cuda::gpu_bias_add(tensor_ptr, bias_ptr);
            // Tape record on the GPU arm (identity-only fields, no bumps —
            // mirrors the CPU record site below).
            if autodiff::is_recording() {
                autodiff::maybe_record(autodiff::TapeOp::BiasAdd {
                    tensor: tensor_ptr,
                    bias: bias_ptr,
                    out: out_ptr,
                });
            }
            return out_ptr;
        }
        #[cfg(not(feature = "cuda"))]
        { crate::fatal::cuda_not_compiled(); }
    }

    // f16 and bf16 compute in f32; the tape and trace records below name the
    // caller's tensors.
    let ([x_ptr, c_ptr], half) = halfprec::Widened::new([tensor_ptr, bias_ptr]);
    let tensor = NslTensor::from_ptr(x_ptr);

    let rows = if cols == 0 { 0 } else { tensor.len as usize / cols };

    let in_dtype = tensor.dtype;
    let out_dtype: u16 = match in_dtype {
        0 | 1 => in_dtype,
        other => crate::fatal::unsupported_dtype("nsl_tensor_bias_add", other),
    };

    let out_ndim = tensor.ndim;
    let out_len = (rows * cols) as i64;
    let out_shape = NslTensor::copy_shape(tensor.shape, out_ndim);
    let out_strides = NslTensor::compute_strides(out_shape, out_ndim);
    let elem_size = if out_dtype == 1 { std::mem::size_of::<f32>() } else { std::mem::size_of::<f64>() };
    let out_data_raw = checked_alloc((out_len as usize) * elem_size);

    // Element (i, j) is read at `i * cols + j` and the bias linearly, which
    // is wrong for a strided view (a transposed tensor): read row-major
    // ones. The tape record below names the caller's tensors.
    with_row_major([x_ptr, c_ptr], |[t_rm, b_rm]| {
        let tensor = NslTensor::from_ptr_ref(t_rm);
        let bias = NslTensor::from_ptr_ref(b_rm);
        // `x + b` with `b` broadcast over every leading dim.
        let plan = crate::cpu::BroadcastPlan::new(tensor, bias, "");
        // SAFETY: row-major operands of the planned shapes, and the result has
        // the tensor's shape, `out_len` elements.
        unsafe {
            if out_dtype == DTYPE_F32 {
                let out = out_data_raw as *mut f32;
                plan.apply(tensor.data_f32(), bias.data_f32(), out, CHEAP, Float::plus);
            } else if out_len > 0 {
                let out = out_data_raw as *mut f64;
                plan.apply(tensor.data_f64(), bias.data_f64(), out, CHEAP, Float::plus);
            }
        }
    });

    let out = Box::new(NslTensor::new(
        out_data_raw as *mut c_void,
        out_shape,
        out_strides,
        out_ndim,
        out_len,
        0,
        out_dtype,
        1,
        0,
    ));
    let out_ptr = half.narrow(NslTensor::publish(out));

    if autodiff::is_recording() {
        // No refcount bumps — identity-only fields (tape_ids after assign_ids)
        autodiff::maybe_record(autodiff::TapeOp::BiasAdd { tensor: tensor_ptr, bias: bias_ptr, out: out_ptr });
    }
    #[cfg(feature = "interop")]
    crate::trace::record(crate::trace::OpType::Add, &[tensor_ptr, bias_ptr], out_ptr, vec![]);

    out_ptr
}

/// Transfer a tensor to a different device.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_to_device(tensor_ptr: i64, target_device: i64) -> i64 {
    if crate::quantize::is_qtensor(tensor_ptr) {
        return crate::quantize::nsl_qtensor_to_device(tensor_ptr, target_device);
    }
    let t = NslTensor::from_ptr_ref(tensor_ptr);
    let target = target_device as u8;

    if t.device == target {
        let t_mut = NslTensor::from_ptr(tensor_ptr);
        t_mut.refcount.fetch_add(1, Ordering::SeqCst);
        return tensor_ptr;
    }

    // Preserve broadcast/transpose/reshape-style CPU views on GPU when they still
    // reference the owner's base pointer. This avoids expanding large CPU views
    // just to transfer them, letting downstream GPU code materialize if needed.
    if t.device == 0 && target > 0 && !t.is_contiguous() && t.data_owner != 0 {
        #[cfg(feature = "cuda")]
        {
            let mut root_cpu_ptr = t.data_owner;
            loop {
                let owner = NslTensor::from_ptr(root_cpu_ptr);
                if owner.data_owner == 0 {
                    break;
                }
                root_cpu_ptr = owner.data_owner;
            }

            let root_cpu = NslTensor::from_ptr(root_cpu_ptr);
            if t.data == root_cpu.data {
                let root_gpu_ptr = nsl_tensor_to_device(root_cpu_ptr, target as i64);
                let root_gpu = NslTensor::from_ptr(root_gpu_ptr);
                let shape = NslTensor::copy_shape(t.shape, t.ndim);
                let strides = NslTensor::copy_shape(t.strides, t.ndim);
                let view = Box::new(NslTensor::new(
                    root_gpu.data,
                    shape,
                    strides,
                    t.ndim,
                    t.len,
                    target,
                    root_gpu.dtype,
                    0,
                    root_gpu_ptr,
                ));
                return NslTensor::publish(view);
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            crate::fatal::cuda_not_compiled();
        }
    }

    // A bf16-stored parameter (`param_dtype=`) is only the GEMMs' image of
    // its f32 master, valid inside the train step. Downloading it is a host
    // read of that image (a callback printing or reducing a weight through
    // an alias the compiler cannot see), which would show bf16 values or,
    // in a reader that treats a non-f32 buffer as f64, garbage. Refuse.
    #[cfg(feature = "cuda")]
    if t.device > 0 && target == 0 && crate::param_storage::is_stored_data(t.data as u64) {
        crate::fatal::die(
            crate::fatal::Fatal::UnsupportedDtype,
            "nsl_tensor_to_device: this tensor is a weight matrix stored bf16 by param_dtype= inside its \
             train block (the f32 value lives in optimizer state until the block ends). Read it after the \
             train block, or drop param_dtype=",
        );
    }

    // Materialize views before cross-device copies. Copying a non-contiguous
    // tensor's raw backing storage as if it were row-major corrupts transfers
    // for broadcast/transpose/reshape views produced heavily in source-AD.
    let transfer_src_ptr = if t.is_contiguous() {
        tensor_ptr
    } else {
        nsl_tensor_contiguous(tensor_ptr)
    };
    let transfer_src = NslTensor::from_ptr_ref(transfer_src_ptr);

    #[allow(unused_variables)]
    let len = transfer_src.len as usize;

    if t.device == 0 && target > 0 {
        #[cfg(feature = "cuda")]
        {
            if transfer_src.dtype == DTYPE_U16_TOKEN {
                let dst_size = len * std::mem::size_of::<i32>();
                let dst = crate::cuda::inner::alloc_managed(dst_size);
                let staging = checked_alloc(dst_size) as *mut i32;
                let src = transfer_src.data as *const u16;
                for i in 0..len {
                    unsafe { *staging.add(i) = *src.add(i) as i32; }
                }
                crate::cuda::inner::memcpy_htod(dst, staging as *const std::ffi::c_void, dst_size);
                unsafe { checked_free(staging as *mut u8, dst_size); }

                let shape = NslTensor::copy_shape(transfer_src.shape, transfer_src.ndim);
                let strides = NslTensor::compute_strides(shape, transfer_src.ndim);
                let new_t = Box::new(NslTensor::new(
                    dst,
                    shape,
                    strides,
                    transfer_src.ndim,
                    transfer_src.len,
                    target,
                    DTYPE_I32,
                    1,
                    0,
                ));
                if transfer_src_ptr != tensor_ptr {
                    nsl_tensor_free(transfer_src_ptr);
                }
                return NslTensor::publish(new_t);
            }

            if transfer_src.dtype != 0 && transfer_src.dtype != 1 {
                assert_elementwise_byte_copy(transfer_src.dtype, "nsl_tensor_to_device");
                let dst_size = len * transfer_src.element_size();
                let dst = crate::cuda::inner::alloc_managed(dst_size);
                crate::cuda::inner::memcpy_htod(dst, transfer_src.data, dst_size);
                let shape = NslTensor::copy_shape(transfer_src.shape, transfer_src.ndim);
                let strides = NslTensor::compute_strides(shape, transfer_src.ndim);
                let new_t = Box::new(NslTensor::new(
                    dst,
                    shape,
                    strides,
                    transfer_src.ndim,
                    transfer_src.len,
                    target,
                    transfer_src.dtype,
                    1,
                    0,
                ));
                if transfer_src_ptr != tensor_ptr {
                    nsl_tensor_free(transfer_src_ptr);
                }
                return NslTensor::publish(new_t);
            }

            // C5 step 2b: an upload is a byte copy of the same dtype. The GPU
            // stores and computes f32, so an f64 tensor is refused here --
            // before any device allocation -- instead of being narrowed
            // behind the program's back. The fix is an explicit `.to(f32)`.
            if transfer_src.dtype == 0 {
                crate::fatal::die(
                    crate::fatal::Fatal::UnsupportedDtype,
                    "nsl_tensor_to_device: an f64 tensor cannot be moved to the GPU, \
                     which stores and computes f32; convert it first with `.to(f32)`",
                );
            }

            let dst_size = len * std::mem::size_of::<f32>();
            let dst = crate::cuda::inner::alloc_managed(dst_size);
            if dst_size == 12_582_912 {
                let shape: Vec<i64> = unsafe {
                    std::slice::from_raw_parts(transfer_src.shape, transfer_src.ndim as usize)
                }
                .to_vec();
                crate::nsl_log!(INFO, "nsl", 
                    "[nsl] to_device HtoD 12582912 bytes: shape={:?} dtype={} source_device={} contiguous_src={} target_device={} owns_data={} data_owner={} data_ptr={:?}",
                    shape,
                    transfer_src.dtype,
                    transfer_src.device,
                    transfer_src_ptr == tensor_ptr,
                    target,
                    transfer_src.owns_data,
                    transfer_src.data_owner,
                    transfer_src.data
                );
            }
            // f32 -> f32: a direct host-to-device copy (f64 was refused above).
            crate::cuda::inner::memcpy_htod(dst, transfer_src.data, dst_size);
            let shape = NslTensor::copy_shape(transfer_src.shape, transfer_src.ndim);
            let strides = NslTensor::compute_strides(shape, transfer_src.ndim);
            let new_t = Box::new(NslTensor::new(
                dst, shape, strides, transfer_src.ndim, transfer_src.len, target, 1, 1, 0,
            ));
            if transfer_src_ptr != tensor_ptr {
                nsl_tensor_free(transfer_src_ptr);
            }
            return NslTensor::publish(new_t);
        }
        #[cfg(not(feature = "cuda"))]
        { crate::fatal::cuda_not_compiled(); }
    }

    if t.device > 0 && target == 0 {
        #[cfg(feature = "cuda")]
        {
            unsafe { cudarc::driver::sys::cuCtxSynchronize(); }

            // C5 step 2a (docs/superpowers/specs/2026-09-26-dtype-semantics-design.md):
            // download PRESERVES THE TAG -- every dtype, f32 included, is a byte
            // copy. f32 used to widen to f64 here, so an f32 tensor that went
            // CPU -> GPU -> CPU came back f64; the `l1_backward` bug in the
            // CHANGELOG came from exactly that.
            //
            // A GPU tensor tagged f64 must not exist ("no GPU f64 for now"; the
            // upload arm refuses f64, C5 step 2b). The
            // old code sent one down the f32 widening path, reading the buffer
            // as 4-byte elements; a byte copy would read it as 8-byte ones. With
            // no device producer of f64 there is no way to know which width the
            // buffer really has, so refuse rather than guess.
            if transfer_src.dtype == 0 {
                crate::fatal::die(
                    crate::fatal::Fatal::UnsupportedDtype,
                    "nsl_tensor_to_device: a GPU tensor is tagged f64, which no device \
                     path produces; its element width is unknown, so it cannot be \
                     downloaded",
                );
            }
            assert_elementwise_byte_copy(transfer_src.dtype, "nsl_tensor_to_device");
            let dst_size = len * transfer_src.element_size();
            let dst = checked_alloc(dst_size);
            crate::cuda::inner::memcpy_dtoh(
                dst as *mut std::ffi::c_void,
                transfer_src.data,
                dst_size,
            );
            let shape = NslTensor::copy_shape(transfer_src.shape, transfer_src.ndim);
            let strides = NslTensor::compute_strides(shape, transfer_src.ndim);
            let new_t = Box::new(NslTensor::new(
                dst as *mut std::ffi::c_void,
                shape,
                strides,
                transfer_src.ndim,
                transfer_src.len,
                0,
                transfer_src.dtype,
                1,
                0,
            ));
            if transfer_src_ptr != tensor_ptr {
                nsl_tensor_free(transfer_src_ptr);
            }
            return NslTensor::publish(new_t);
        }
        #[cfg(not(feature = "cuda"))]
        { crate::fatal::cuda_not_compiled(); }
    }

    crate::fatal::die(
        crate::fatal::Fatal::Unsupported,
        "nsl_tensor_to_device: GPU-to-GPU transfer not yet supported",
    );
}

/// Migrate `src` to match `ref_tensor`'s device. Returns a new refcounted tensor
/// (either `src` with incremented refcount if devices already match, or a
/// device-migrated copy). Used by FASE Deferred to reconcile CPU tape-AD
/// gradients with GPU-resident m_partial buffers before in-place accumulation.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_to_device_like(src_ptr: i64, ref_ptr: i64) -> i64 {
    let r = NslTensor::from_ptr_ref(ref_ptr);
    nsl_tensor_to_device(src_ptr, r.device as i64)
}

/// Move a gradient to its accumulator's device AND dtype: the operand of an
/// in-place accumulation into `acc_ptr`. A host gradient in another float
/// dtype (an f64 grad for an f32 device accumulator) is converted on the host
/// first, explicitly -- the accumulator's dtype is the one the sum is kept in,
/// and `nsl_tensor_add_inplace` refuses a mismatch (C5 step 4) -- and only
/// then copied, because
/// an upload is a byte copy that refuses f64 (C5 step 2b). Returns an OWNED
/// reference, like [`nsl_tensor_to_device_like`].
#[unsafe(no_mangle)]
pub extern "C" fn nsl_grad_migrate_like(grad_ptr: i64, acc_ptr: i64) -> i64 {
    let g = NslTensor::from_ptr_ref(grad_ptr);
    let acc = NslTensor::from_ptr_ref(acc_ptr);
    let convert = g.device == 0
        && g.dtype != acc.dtype
        && matches!(g.dtype, 0 | 1)
        && matches!(acc.dtype, 0 | 1);
    if !convert {
        return nsl_tensor_to_device_like(grad_ptr, acc_ptr);
    }
    let converted = precision_cast::convert_untaped(grad_ptr, acc.dtype);
    let migrated = nsl_tensor_to_device_like(converted, acc_ptr);
    nsl_tensor_free(converted);
    migrated
}

/// Give a tied parameter one accumulated gradient, in its first slot.
///
/// A tensor under two names (`m.head = m.embed`) is in `param_list` once per
/// name. `--source-ad` with a deferred accumulation window knows each
/// gradient's slot by name, so the parts land in different slots and the
/// optimizer would step the tensor once per part. The tape, which keys on the
/// tensor, puts the whole gradient in the first slot; this does the same
/// before the optimizer reads the buffers.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_fold_tied_grads(param_list_ptr: i64, accum_list_ptr: i64) {
    if param_list_ptr == 0 || accum_list_ptr == 0 {
        return;
    }
    let params = crate::list::NslList::from_ptr(param_list_ptr);
    let accum = crate::list::NslList::from_ptr(accum_list_ptr);
    let len = params.len.min(accum.len).max(0) as usize;
    // Gradients are added up in place; no handle is kept.
    let at = |list: &crate::list::NslList, i: usize| list.peek(i);
    let mut first_slot = std::collections::HashMap::with_capacity(len);
    for slot in 0..len {
        let first = *first_slot.entry(at(params, slot)).or_insert(slot);
        if first != slot {
            let part = at(accum, slot);
            nsl_tensor_scalar_mul_add_inplace(at(accum, first), part, 1.0);
            nsl_tensor_mul_scalar_inplace(part, 0.0);
        }
    }
}

/// The parameter list the optimizer steps: `param_list` itself, unless one
/// tensor is in it twice (`m.head = m.embed`).
///
/// A tensor gets its whole gradient in its first slot, so stepping a later
/// slot too would apply weight decay (and the momentum fed by it) once per
/// name. In the returned list a later slot holds a zero tensor instead, which
/// a zero gradient and zero state leave at zero. It has storage of its own:
/// the native optimizer kernels decline operands that overlap, so a view of
/// the slot's state would send every step through temporaries. Free with
/// [`nsl_train_optim_params_free`].
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_optim_params(param_list_ptr: i64) -> i64 {
    let params = crate::list::NslList::from_ptr(param_list_ptr);
    let len = params.len.max(0) as usize;
    let at = |list: &crate::list::NslList, i: usize| list.peek(i);
    let mut seen = std::collections::HashSet::with_capacity(len);
    let repeats: Vec<bool> = (0..len).map(|i| !seen.insert(at(params, i))).collect();
    if !repeats.contains(&true) {
        return param_list_ptr;
    }
    let out = crate::list::nsl_list_new();
    for (slot, &repeat) in repeats.iter().enumerate() {
        let param = crate::list::NslList::from_ptr(param_list_ptr).share(slot);
        let entry = if repeat {
            nsl_tensor_zeros_like(param)
        } else {
            param
        };
        crate::list::nsl_list_push(out, entry);
    }
    out
}

/// Release what [`nsl_train_optim_params`] made.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_optim_params_free(optim_list_ptr: i64, param_list_ptr: i64) {
    if optim_list_ptr == param_list_ptr {
        return;
    }
    let optim = crate::list::NslList::from_ptr(optim_list_ptr);
    let params = crate::list::NslList::from_ptr(param_list_ptr);
    for slot in 0..optim.len.max(0) as usize {
        let entry = optim.share(slot);
        if entry != params.share(slot) {
            nsl_tensor_free(entry);
        }
    }
    crate::list::nsl_list_free(optim_list_ptr);
}

/// The 8 bytes `offset` bytes into `object`, or null for a null object: one
/// step of the way to a field through a sub-model that may be `none`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_field_or_null(object: i64, offset: i64) -> i64 {
    if object == 0 {
        return 0;
    }
    // Safety: the compiler passes a live object and an offset inside it.
    unsafe { *((object + offset) as *const i64) }
}

/// The tensor a train block's parameter list takes for one field. A field that
/// is `none`, or whose sub-model is, gets a zero of its own, so that the other
/// parameters keep their places; nothing is learned through it.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_param_or_placeholder(param_ptr: i64, name: i64) -> i64 {
    if param_ptr != 0 {
        return param_ptr;
    }
    // Safety: a NUL-terminated string constant of the compiled program.
    let name = unsafe { std::ffi::CStr::from_ptr(name as *const std::ffi::c_char) };
    crate::nsl_log!(WARN, "nsl", "nsl: `{}` holds no tensor when training starts; it is not trained",
        name.to_string_lossy()
    );
    let shape = crate::list::nsl_list_new();
    crate::list::nsl_list_push(shape, 1);
    let zero = nsl_tensor_zeros(shape);
    crate::list::nsl_list_free(shape);
    zero
}

/// The first `param_list` slot holding `tensor_ptr`, or -1. A step input that
/// is a parameter (`let w0 = m.w` outside the step), or a `@freeze`-frozen
/// field tied to a trainable one, has its gradient added into that slot; the
/// value is only compared, so any handle may be asked about.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_param_slot(tensor_ptr: i64, param_list_ptr: i64) -> i64 {
    if tensor_ptr == 0 || param_list_ptr == 0 {
        return -1;
    }
    let params = crate::list::NslList::from_ptr(param_list_ptr);
    (0..params.len.max(0))
        .find(|&i| params.share(i as usize) == tensor_ptr)
        .unwrap_or(-1)
}

/// Stop a `--source-ad` step that reads a parameter under another name where
/// no second backward can be run for it (checkpointing, weight streaming, a
/// backward planned with the forward): the gradient through that name would
/// be lost.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_param_alias_guard(tensor_ptr: i64, param_list_ptr: i64) {
    if nsl_train_param_slot(tensor_ptr, param_list_ptr) >= 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: the train step reads a model parameter through a \
             variable bound outside the step or a frozen field, which --source-ad cannot \
             differentiate with these options: the parameter would lose that gradient. Read \
             it through the model inside the step (`model.field`), or compile without \
             --source-ad."
        );
        std::process::abort();
    }
}

/// Refuse a host-resident dense-float step input on a GPU-parameter train.
///
/// Item 2 (2026-08-25). Binary ops reconcile devices by moving the RIGHT
/// operand to the LEFT operand's device, so a host-resident `full(...)`
/// input as the left operand of the first op DOWNLOADS every GPU weight
/// on every op of every step and runs the whole graph
/// single-threaded on the host — observed as `reduce_to_shape: migrating a
/// host-resident gradient`, a silent ~1000x slowdown at wrong precision.
/// A warning that does not gate is not a guard: refuse with the fix named.
/// Scalars and int-typed index tensors (the batch-dict path hands the
/// embedding host ids by design) are exempt; CPU-parameter models no-op.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_input_device_guard(input_ptr: i64, param_list_ptr: i64) {
    if input_ptr == 0 || param_list_ptr == 0 {
        return;
    }
    let params = crate::list::NslList::from_ptr(param_list_ptr);
    if params.len == 0 {
        return;
    }
    let first_param = params.share(0);
    if first_param == 0 || NslTensor::from_ptr(first_param).device == 0 {
        return;
    }
    let input = NslTensor::from_ptr(input_ptr);
    let dense_float = matches!(input.dtype, 0 | 1) && input.len > 1;
    if input.device == 0 && dense_float {
        crate::nsl_log!(ERROR, "nsl", "nsl: a train-step input tensor ({} elements, dtype {}) is \
             host-resident while the model's parameters are on the GPU. \
             Every op would silently reconcile the WEIGHTS down to the host \
             (single-threaded). Move the input first: `x.to(cuda)`.",
            input.len, input.dtype
        );
        std::process::abort();
    }
}

/// Prefetch a unified-memory tensor to a GPU device asynchronously.
/// This starts the page migration before the GPU actually accesses the data,
/// reducing first-access latency from page faults. No-op on CPU tensors.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_prefetch(tensor_ptr: i64, device: i64) {
    if tensor_ptr == 0 {
        return;
    }
    let _t = NslTensor::from_ptr(tensor_ptr);
    #[cfg(feature = "cuda")]
    {
        if device > 0 && !_t.data.is_null() {
            let elem_size = match _t.dtype {
                1 => std::mem::size_of::<f32>(),
                DTYPE_I32 => std::mem::size_of::<i32>(),
                _ => std::mem::size_of::<f64>(),
            };
            let size_bytes = _t.len as usize * elem_size;
            if size_bytes > 0 {
                crate::cuda::inner::prefetch_to_device(
                    _t.data,
                    size_bytes,
                    (device - 1) as i32, // NSL device 1 = CUDA device 0
                );
            }
        }
    }
    let _ = device; // suppress unused warning without cuda feature
}

/// Create a tensor whose data points to static .rodata memory (compile-time constant).
/// The tensor has `owns_data = 0` — the data is never freed (it's embedded in the binary).
/// Used by M52 weight constant folding to embed folded tensors.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_from_static(
    data_ptr: i64,
    shape_list: i64,
    dtype: i64,
) -> i64 {
    let list = crate::list::NslList::from_ptr(shape_list);
    let ndim = list.len;
    let mut len: i64 = 1;
    let shape = checked_alloc((ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
    for i in 0..ndim as usize {
        let dim = list.peek(i);
        unsafe { *shape.add(i) = dim };
        len *= dim;
    }
    let strides = NslTensor::compute_strides(shape, ndim);

    // owns_data = 0: static data, never freed
    let tensor = NslTensor::new(
        data_ptr as *mut c_void, shape, strides, ndim, len, 0, dtype as u16, 0, 0,
    );
    creation::constant(NslTensor::publish(Box::new(tensor)))
}

/// Create a tensor whose data points into a pre-allocated slab.
/// The tensor is marked `slab_managed = 1` so nsl_tensor_free skips data deallocation.
/// `data_ptr` is the raw pointer (slab_base + offset), `shape_list` is a standard NslList.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_from_slab(
    data_ptr: i64,
    shape_list: i64,
    device: i64,
    dtype: i64,
) -> i64 {
    let list = crate::list::NslList::from_ptr(shape_list);
    let ndim = list.len;
    let mut len: i64 = 1;
    let shape = checked_alloc((ndim as usize) * std::mem::size_of::<i64>()) as *mut i64;
    for i in 0..ndim as usize {
        let dim = list.peek(i);
        unsafe { *shape.add(i) = dim };
        len *= dim;
    }
    let strides = NslTensor::compute_strides(shape, ndim);

    let mut tensor = NslTensor::new(
        data_ptr as *mut c_void, shape, strides, ndim, len, device as u8, dtype as u16, 1, 0,
    );
    tensor.slab_managed = 1;
    NslTensor::publish(Box::new(tensor))
}

/// Transfer all tensor fields in a model struct to a target device.
/// Walks i64 fields: if a field is a live NslTensor (magic == TENSOR_MAGIC),
/// transfers it to the requested device.
/// Non-tensor fields (sub-models, scalars) are skipped.
///
/// This function transfers EVERY tensor field, deliberately. A version that
/// kept 1-element fields host-resident was tried, to make the `.item()` reads
/// of configuration fields (`_d_model`, `_n_heads`, ...) a plain load instead
/// of a pipeline drain. It was reverted for two reasons:
///
///   * It measured no speedup. Those 72 reads per forward cost 2.4 ms of a
///     ~700 ms step; profiling had attributed a large share of host time to
///     them, but that was time spent BLOCKED waiting for GPU work that had to
///     happen anyway, not time caused by the reads.
///   * `len == 1` is the wrong test. Config-field-versus-parameter is known to
///     the compiler and invisible here, so the heuristic also stranded genuine
///     scalar parameters (a learnable temperature, a `logit_scale`, a scalar
///     gate) on the host as f64 while the rest of the model went to the device
///     — producing a mixed-device parameter list, per-use reconcile uploads,
///     and a host-resident gradient that makes `nsl_clip_grad_norm`'s device
///     fast path decline for the whole model.
///
/// If those `.item()` reads ever do matter, the fix is a cheap device-scalar
/// read or a compiler-side config marker, not a shape test in the shared
/// transfer routine.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_model_to_device(model_ptr: i64, num_fields: i64, device: i64) {
    if model_ptr == 0 || num_fields <= 0 { return; }
    for i in 0..num_fields as usize {
        let field_addr = (model_ptr as usize + i * 8) as *mut i64;
        let field_val = unsafe { *field_addr };
        if field_val == 0 { continue; }
        // Skip values that look like small integers (not heap pointers)
        if (field_val as u64) < 0x10000 { continue; }

        // Probe: read the NslTensor header fields carefully
        let ptr = field_val as *const NslTensor;
        // Safety check: ensure the pointer is reasonably aligned (8-byte)
        #[allow(clippy::manual_is_multiple_of)]
        if (field_val as usize) % 8 != 0 { continue; }

        let t = unsafe { &*ptr };

        // Definitive tensor check: every live NslTensor has magic == TENSOR_MAGIC.
        let is_tensor = t.magic == TENSOR_MAGIC;

        if is_tensor {
            if t.device as i64 == device { continue; }
            let new_ptr = nsl_tensor_to_device(field_val, device);
            if new_ptr == 0 {
                crate::nsl_log!(WARN, "nsl", "[nsl] WARNING: failed to transfer tensor field {} to device {}", i, device);
                continue;
            }
            unsafe { *field_addr = new_ptr; }
            slot_replaced(field_addr as i64, field_val, new_ptr);
            nsl_tensor_free(field_val);
        }
        // Non-tensor fields (sub-models, arrays) are skipped.
        // The codegen handles nested models by emitting recursive
        // nsl_model_to_device calls with the correct field counts.
    }

    // Sync after all transfers — surface any deferred errors from GPU copies
    #[cfg(feature = "cuda")]
    if device > 0 {
        unsafe {
            let result = cudarc::driver::sys::cuCtxSynchronize();
            if result != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                crate::nsl_log!(WARN, "nsl", "[nsl] WARNING: CUDA error after model transfer to device {}: {:?}",
                    device, result);
            }
        }
    }
}

/// Recursively collect all tensor parameter pointers from a model struct.
/// Walks the struct fields by probing the magic number on each i64 field.
/// Tensor fields (magic == TENSOR_MAGIC) are added to the result list.
/// Sub-model fields are recursed into using the same probing strategy.
/// FixedArray sub-model elements are walked contiguously.
///
/// `model_ptr`: pointer to the model struct (on CPU heap)
/// `num_fields`: number of i64-sized slots in the struct (total_size / 8)
///
/// Returns an NslList of tensor pointers (only actual Param/Tensor fields).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_collect_model_params(model_ptr: i64, num_fields: i64) -> i64 {
    let result = crate::list::nsl_list_new();
    if model_ptr == 0 || num_fields <= 0 { return result; }
    collect_params_recursive(model_ptr as usize, num_fields as usize, result, 0);
    result
}

/// Maximum recursion depth for sub-model traversal.
/// Real models rarely exceed depth 4 (Model → Block → Attention → Norm).
const MAX_COLLECT_DEPTH: usize = 16;

fn collect_params_recursive(base: usize, num_slots: usize, result: i64, depth: usize) {
    if depth >= MAX_COLLECT_DEPTH { return; }
    for i in 0..num_slots {
        let field_addr = (base + i * 8) as *const i64;
        let field_val = unsafe { *field_addr };
        if field_val == 0 { continue; }
        // Skip values that look like small integers (not heap pointers)
        if (field_val as u64) < 0x10000 { continue; }
        // Alignment check
        #[allow(clippy::manual_is_multiple_of)]
        if (field_val as usize) % 8 != 0 { continue; }

        let ptr = field_val as *const NslTensor;
        let t = unsafe { &*ptr };

        if t.magic == TENSOR_MAGIC {
            // This is a tensor — add it to the param list
            crate::list::nsl_list_push(result, field_val);
        } else {
            // This might be a sub-model struct pointer — probe its first few
            // slots to see if any contain tensors. If the first word is a valid
            // heap pointer that itself contains tensor magic at depth 1, treat
            // the whole struct as a sub-model and recurse.
            //
            // Heuristic: probe up to 128 i64 slots (1KB) from this pointer.
            // Most model structs are < 1KB. This is safe because model structs
            // are always allocated via nsl_alloc on the CPU heap.
            let probe_ptr = field_val as *const i64;
            let mut found_tensor = false;
            // Quick probe: check if first field is a tensor
            let first_val = unsafe { *probe_ptr };
            if first_val != 0 && (first_val as u64) >= 0x10000 && (first_val as usize).is_multiple_of(8) {
                let inner = first_val as *const NslTensor;
                if unsafe { (*inner).magic } == TENSOR_MAGIC {
                    found_tensor = true;
                }
            }
            if found_tensor {
                // Recurse into sub-model — estimate slot count from a reasonable upper bound.
                // We walk until we hit a null or invalid pointer.
                let mut sub_slots = 0usize;
                for j in 0..128 {
                    let sv = unsafe { *probe_ptr.add(j) };
                    if sv == 0 { sub_slots = j; break; }
                    sub_slots = j + 1;
                }
                if sub_slots > 0 {
                    collect_params_recursive(field_val as usize, sub_slots, result, depth + 1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Custom dtype pack/unpack conversion FFI
// ---------------------------------------------------------------------------

fn clone_shape(src: *mut i64, ndim: usize) -> *mut i64 {
    if ndim == 0 || src.is_null() {
        return std::ptr::null_mut();
    }
    let bytes = ndim * std::mem::size_of::<i64>();
    let dst = checked_alloc(bytes) as *mut i64;
    unsafe { std::ptr::copy_nonoverlapping(src, dst, ndim); }
    dst
}

/// `tensor_ptr` itself as a result of its own: the caller of a conversion
/// owns one reference to whatever it gets back, also when that is its input.
fn same_tensor_retained(tensor_ptr: i64) -> i64 {
    nsl_tensor_retain(tensor_ptr);
    tensor_ptr
}

/// `tensor.to(CustomDtype)`: the values packed in the dtype `target_dtype_id`.
/// The source is not consumed, and every return is one reference the caller
/// owns (the source itself, retained, when nothing is converted).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_to_custom_dtype(tensor_ptr: i64, target_dtype_id: i64) -> i64 {
    let target_dtype_id = target_dtype_id as u16;
    let src_t = NslTensor::from_ptr_ref(tensor_ptr);
    if src_t.device != 0 {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "nsl_tensor_to_custom_dtype: custom dtypes are CPU-only (source tensor is on GPU device {}); \
                 move it to CPU with .to(cpu) first",
                src_t.device
            ),
        );
    }
    let source_dtype = src_t.dtype;
    if source_dtype == target_dtype_id {
        return same_tensor_retained(tensor_ptr);
    }
    let registry = get_registry();

    let info = match registry.get(&target_dtype_id) {
        Some(info) => info,
        None => {
            crate::nsl_log!(WARN, "nsl", "nsl: unknown custom dtype id {target_dtype_id}");
            return same_tensor_retained(tensor_ptr);
        }
    };

    let pack_fn = match info.pack_fn {
        Some(f) => f,
        None => {
            crate::nsl_log!(WARN, "nsl", "nsl: custom dtype '{}' has no pack function", info.name);
            return same_tensor_retained(tensor_ptr);
        }
    };

    // `pack` reads a dense buffer: of f32 or f64 one value at a time, of f64 a
    // block at a time. Unpack another custom dtype, widen a narrower float,
    // and lay a view out in index order. `dense` is a reference of this
    // function's own.
    let dense = match source_dtype {
        DTYPE_F32 if info.block_size > 0 => precision_cast::convert_untaped(tensor_ptr, DTYPE_F64),
        DTYPE_F32 | DTYPE_F64 => {
            let _pause = autodiff::TapePause::new();
            shape_ops::nsl_tensor_contiguous(tensor_ptr)
        }
        DTYPE_FP16 | DTYPE_BF16 => precision_cast::convert_untaped(tensor_ptr, DTYPE_F64),
        d if d >= DTYPE_CUSTOM_START => nsl_tensor_from_custom_dtype(tensor_ptr),
        other => crate::fatal::unsupported_dtype("nsl_tensor_to_custom_dtype (source)", other),
    };
    let tensor = NslTensor::from_ptr_ref(dense);
    if tensor.dtype >= DTYPE_CUSTOM_START {
        // The source's dtype has no unpack function.
        crate::fatal::unsupported_dtype("nsl_tensor_to_custom_dtype (source)", tensor.dtype);
    }

    let num_elements = tensor.len as usize;

    let out = if info.block_size == 0 {
        let pack: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(pack_fn) };
        let packed_bytes = num_elements * info.element_size;
        let packed_data = checked_alloc_zeroed(packed_bytes);

        for i in 0..num_elements {
            let val: f64 = if tensor.dtype == 1 {
                unsafe { *(tensor.data as *const f32).add(i) as f64 }
            } else {
                unsafe { *(tensor.data as *const f64).add(i) }
            };
            let val_bits = val.to_bits() as i64;
            let packed_val = pack(val_bits);
            let dst = unsafe { packed_data.add(i * info.element_size) };
            unsafe {
                std::ptr::copy_nonoverlapping(&packed_val as *const i64 as *const u8, dst, info.element_size);
            }
        }

        let shape_ptr = clone_shape(tensor.shape, tensor.ndim as usize);
        let strides_ptr = clone_shape(tensor.strides, tensor.ndim as usize);

        let result = Box::new(NslTensor::new(
            packed_data as *mut c_void,
            shape_ptr,
            strides_ptr,
            tensor.ndim,
            tensor.len,
            tensor.device,
            target_dtype_id,
            1,
            0,
        ));
        NslTensor::publish(result)
    } else {
        let block_sz = info.block_size as usize;
        let innermost = unsafe { *tensor.shape.add(tensor.ndim as usize - 1) } as usize;

        if !innermost.is_multiple_of(block_sz) {
            crate::nsl_log!(WARN, "nsl", "nsl: tensor dim {} not divisible by block_size {}", innermost, block_sz);
            nsl_tensor_free(dense);
            return same_tensor_retained(tensor_ptr);
        }

        let num_blocks = num_elements / block_sz;
        let pbs = info.packed_block_size;
        let packed_bytes = num_blocks * pbs;
        let packed_data = checked_alloc_zeroed(packed_bytes);

        let pack: extern "C" fn(*const f64, i64, *mut u8) = unsafe { std::mem::transmute(pack_fn) };
        let src = tensor.data as *const f64;
        for b in 0..num_blocks {
            let block_ptr = unsafe { src.add(b * block_sz) };
            let dst = unsafe { packed_data.add(b * pbs) };
            pack(block_ptr, block_sz as i64, dst);
        }

        let shape_ptr = clone_shape(tensor.shape, tensor.ndim as usize);
        let strides_ptr = clone_shape(tensor.strides, tensor.ndim as usize);

        let result = Box::new(NslTensor::new(
            packed_data as *mut c_void,
            shape_ptr,
            strides_ptr,
            tensor.ndim,
            tensor.len,
            tensor.device,
            target_dtype_id,
            1,
            0,
        ));
        NslTensor::publish(result)
    };
    nsl_tensor_free(dense);
    out
}

/// A custom-dtype tensor unpacked to f64; any other tensor as it is. Every
/// return is one reference the caller owns.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_from_custom_dtype(tensor_ptr: i64) -> i64 {
    let tensor = NslTensor::from_ptr_ref(tensor_ptr);

    if tensor.dtype < DTYPE_CUSTOM_START {
        return same_tensor_retained(tensor_ptr);
    }

    let registry = get_registry();
    let info = match registry.get(&tensor.dtype) {
        Some(info) => info,
        None => return same_tensor_retained(tensor_ptr),
    };

    let unpack_fn = match info.unpack_fn {
        Some(f) => f,
        None => {
            crate::nsl_log!(WARN, "nsl", "nsl: custom dtype '{}' has no unpack function", info.name);
            return same_tensor_retained(tensor_ptr);
        }
    };

    let num_elements = tensor.len as usize;
    let out_data = checked_alloc_zeroed(num_elements * 8) as *mut f64;

    if info.block_size == 0 {
        let unpack: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(unpack_fn) };
        let src = tensor.data as *const u8;
        for i in 0..num_elements {
            let mut packed_val: i64 = 0;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.add(i * info.element_size),
                    &mut packed_val as *mut i64 as *mut u8,
                    info.element_size,
                );
            }
            let result_bits = unpack(packed_val);
            unsafe { *out_data.add(i) = f64::from_bits(result_bits as u64); }
        }
    } else {
        let block_sz = info.block_size as usize;
        let num_blocks = num_elements / block_sz;
        let pbs = info.packed_block_size;
        let unpack: extern "C" fn(*const u8, i64, *mut f64) = unsafe { std::mem::transmute(unpack_fn) };
        let src = tensor.data as *const u8;
        for b in 0..num_blocks {
            let packed_ptr = unsafe { src.add(b * pbs) };
            let dst = unsafe { out_data.add(b * block_sz) };
            unpack(packed_ptr, block_sz as i64, dst);
        }
    }

    let shape_ptr = clone_shape(tensor.shape, tensor.ndim as usize);
    let strides_ptr = clone_shape(tensor.strides, tensor.ndim as usize);

    let result = Box::new(NslTensor::new(
        out_data as *mut c_void,
        shape_ptr,
        strides_ptr,
        tensor.ndim,
        tensor.len,
        tensor.device,
        DTYPE_F64,
        1,
        0,
    ));
    NslTensor::publish(result)
}

// ---------------------------------------------------------------------------
// Test-only helpers — build/read tensors from f32 slices for integration
// tests in `tests/*.rs`. Gated on the `test-hooks` feature so production
// builds don't expose this surface.
// ---------------------------------------------------------------------------

#[cfg(feature = "test-hooks")]
pub fn test_build_tensor_2d_f32(rows: usize, cols: usize, data: &[f32]) -> i64 {
    assert_eq!(data.len(), rows * cols, "data length must equal rows*cols");
    let shape = crate::list::nsl_list_new();
    crate::list::nsl_list_push(shape, rows as i64);
    crate::list::nsl_list_push(shape, cols as i64);
    let ptr = nsl_tensor_zeros(shape);

    let t = NslTensor::from_ptr_ref(ptr);
    let buf = t.data as *mut f32;
    for (i, &v) in data.iter().enumerate() {
        unsafe { *buf.add(i) = v };
    }
    crate::list::nsl_list_free(shape);
    ptr
}

#[cfg(feature = "test-hooks")]
pub fn test_read_tensor_f32(ptr: i64) -> Vec<f32> {
    let t = NslTensor::from_ptr_ref(ptr);
    assert_eq!(t.dtype, 1, "expected f32 tensor (dtype=1), got dtype={}", t.dtype);
    let len = t.len as usize;
    let buf = t.data as *const f32;
    (0..len).map(|i| unsafe { *buf.add(i) }).collect()
}

#[cfg(feature = "test-hooks")]
pub fn test_read_tensor_f64(ptr: i64) -> Vec<f64> {
    let t = NslTensor::from_ptr_ref(ptr);
    assert_eq!(t.dtype, 0, "expected f64 tensor (dtype=0), got dtype={}", t.dtype);
    let len = t.len as usize;
    let buf = t.data as *const f64;
    (0..len).map(|i| unsafe { *buf.add(i) }).collect()
}

/// Read `tape_id` from an `NslTensor` pointer.
///
/// Used by `tests/desc_tape_id_roundtrip.rs` to verify that the
/// `NslTensorDesc::tape_id` field is carried verbatim across
/// `nsl_tensor_to_desc_ffi` → `nsl_desc_to_tensor`. Returns the
/// `tape_id` field as-is — `0` means "untracked".
#[cfg(feature = "test-hooks")]
pub fn test_tensor_tape_id(ptr: i64) -> i64 {
    let t = NslTensor::from_ptr_ref(ptr);
    t.tape_id
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The printed text of a new tensor of `shape` counting up from 0.
    fn counting(shape: &[i64], dtype: u16) -> String {
        let p = crate::cpu::create_tensor_with_shape_rs_dtype(shape, dtype);
        let t = NslTensor::from_ptr(p);
        for i in 0..t.len as usize {
            t.write_scalar_from_f64(i, i as f64);
        }
        let text = format_tensor(p);
        nsl_tensor_free(p);
        text
    }

    #[test]
    fn a_large_vector_prints_its_head_and_tail() {
        assert_eq!(
            counting(&[1001], DTYPE_F32),
            "tensor([0.0, 1.0, 2.0, ..., 998.0, 999.0, 1000.0])"
        );
        // NumPy's threshold: 1000 elements still print whole.
        let whole = counting(&[1000], DTYPE_F32);
        assert!(!whole.contains("..."), "{whole}");
        assert_eq!(whole.matches(", ").count(), 999);
    }

    #[test]
    fn a_large_matrix_elides_rows_and_columns_but_not_short_dimensions() {
        assert_eq!(
            counting(&[100, 20], DTYPE_F64),
            "tensor([[0.0, 1.0, 2.0, ..., 17.0, 18.0, 19.0], \
             [20.0, 21.0, 22.0, ..., 37.0, 38.0, 39.0], \
             [40.0, 41.0, 42.0, ..., 57.0, 58.0, 59.0], ..., \
             [1940.0, 1941.0, 1942.0, ..., 1957.0, 1958.0, 1959.0], \
             [1960.0, 1961.0, 1962.0, ..., 1977.0, 1978.0, 1979.0], \
             [1980.0, 1981.0, 1982.0, ..., 1997.0, 1998.0, 1999.0]])"
        );
        let narrow = counting(&[501, 2], DTYPE_F32);
        assert!(narrow.starts_with("tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], ..., "), "{narrow}");
    }

    #[test]
    fn f32_elements_print_the_digits_of_an_f32() {
        let p = crate::cpu::create_tensor_with_shape_rs_dtype(&[3], DTYPE_F32);
        let t = NslTensor::from_ptr(p);
        for (i, v) in [0.1, -2.5, 3.0].into_iter().enumerate() {
            t.write_scalar_from_f64(i, v);
        }
        assert_eq!(format_tensor(p), "tensor([0.1, -2.5, 3.0])");
        nsl_tensor_free(p);
        assert_eq!(element_text(DTYPE_F32, f64::from(0.1f32)), "0.1");
        // An f64 keeps all of its own digits.
        assert_eq!(element_text(DTYPE_F64, f64::from(0.1f32)), "0.10000000149011612");
    }

    /// bf16 and f16 tensors print their values (they printed `?` for every
    /// element), and as the f32 tensor of the same values does.
    #[test]
    fn two_byte_float_tensors_print_their_values() {
        let vals = [3.0, -4.0, 0.5, 12.0];
        let text = |dtype: u16| {
            let p = crate::cpu::create_tensor_with_shape_rs_dtype(&[2, 2], dtype);
            let t = NslTensor::from_ptr(p);
            for (i, &v) in vals.iter().enumerate() {
                t.write_scalar_from_f64(i, v);
            }
            let s = format_tensor(p);
            nsl_tensor_free(p);
            s
        };
        let want = text(DTYPE_F32);
        assert!(!want.contains('?'), "{want}");
        assert_eq!(text(DTYPE_BF16), want);
        assert_eq!(text(DTYPE_FP16), want);
    }

    /// Review finding on 1def2b9f (pre-existing defect): the CPU
    /// tape-recording arm of `nsl_tensor_dropout` published its mask (rc=1)
    /// and then bumped it AGAIN before recording — but the mask is
    /// TAPE-ONLY: no caller ever owns it, so the tape takes the publish
    /// reference itself, exactly as the GPU arm already records it (no
    /// bump). `release_tape_op_refs` frees `saved_mask` exactly once, so
    /// the extra bump stranded one mask tensor per training-mode CPU
    /// dropout call.
    ///
    /// The invariant pinned here: while recorded, the mask's refcount is
    /// exactly ONE — the tape's. Two is the strand; zero would mean the
    /// tape's reference was stolen (the use-after-free direction, since
    /// backward reads the mask).
    #[test]
    fn cpu_tape_mode_dropout_mask_refcount_is_exactly_the_tapes() {
        let a = create_tensor_with_shape_rs(&[64]);
        // Begin a fresh recording session on this thread directly — the
        // FFI `nsl_tape_start` needs an NslList of params, which this
        // in-crate test does not need to fabricate.
        crate::autodiff::TAPE.with(|t| {
            let mut tape = t.borrow_mut();
            crate::autodiff::release_tape_op_refs(&tape.ops);
            tape.ops.clear();
            tape.recording = true;
            tape.pause_depth = 0;
        });
        let out = nsl_tensor_dropout(a, 0.5, 1);
        let mask = crate::autodiff::TAPE.with(|t| {
            let tape = t.borrow();
            tape.ops.iter().rev().find_map(|op| match op {
                crate::autodiff::TapeOp::Dropout { saved_mask, .. } => Some(*saved_mask),
                _ => None,
            })
        });
        let mask = mask.expect("training-mode dropout under recording must record a Dropout op");
        let rc = NslTensor::from_ptr(mask).refcount.load(Ordering::SeqCst);
        // Tear the session down BEFORE asserting so a failure cannot poison
        // the thread-local tape for other tests in this binary.
        crate::autodiff::nsl_tape_stop();
        nsl_tensor_free(out);
        nsl_tensor_free(a);
        assert_eq!(
            rc, 1,
            "the recorded dropout mask must be owned by the tape ALONE \
             (rc=1). rc=2 restores the CPU-arm strand (one leaked mask per \
             training-mode dropout call); rc=0 means the tape's reference \
             was released early and backward would read a freed mask."
        );
    }

    /// The CPU `nsl_tensor_maxpool2d` record site bumped the input's refcount,
    /// but `TapeOp::MaxPool2d` saves no tensor (`a` is identity-only, and
    /// `release_tape_op_refs` has no arm for it), so nothing ever released
    /// the bump: one stranded input per recorded call. The input's refcount
    /// must be untouched by recording, and still be the caller's alone after
    /// the tape is torn down.
    #[test]
    fn cpu_tape_mode_maxpool2d_keeps_no_input_ref() {
        let x = create_tensor_with_shape_rs(&[1, 1, 4, 4]);
        crate::autodiff::TAPE.with(|t| {
            let mut tape = t.borrow_mut();
            crate::autodiff::release_tape_op_refs(&tape.ops);
            tape.ops.clear();
            tape.recording = true;
            tape.pause_depth = 0;
        });
        let out = nsl_tensor_maxpool2d(x, 2, 2, 2, 0);
        let recorded = crate::autodiff::TAPE.with(|t| {
            t.borrow()
                .ops
                .iter()
                .any(|op| matches!(op, crate::autodiff::TapeOp::MaxPool2d { .. }))
        });
        let rc_recorded = NslTensor::from_ptr(x).refcount.load(Ordering::SeqCst);
        crate::autodiff::nsl_tape_stop();
        let rc_stopped = NslTensor::from_ptr(x).refcount.load(Ordering::SeqCst);
        nsl_tensor_free(out);
        nsl_tensor_free(x);
        assert!(recorded, "maxpool2d under recording must record a MaxPool2d op");
        assert_eq!(rc_recorded, 1, "recording maxpool2d must not take a ref on its input");
        assert_eq!(rc_stopped, 1, "tape teardown left the input's refcount at {rc_stopped}");
    }

    /// `with_row_major` hands a row-major tensor through as itself (so a
    /// contiguous caller reads the same bytes as before), copies a strided
    /// view into logical order, passes a 0 handle through, releases every
    /// handle it acquired, and records nothing on a live tape (its copies are
    /// private scratch).
    #[test]
    fn with_row_major_identity_copy_and_release() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 2);
        crate::list::nsl_list_push(shape_list, 3);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        crate::list::nsl_list_free(shape_list);
        for i in 0..6 {
            unsafe { *NslTensor::from_ptr(t).data_f64().add(i) = i as f64 };
        }
        let tr = nsl_tensor_transpose(t, 0, 1); // [3, 2], strides [1, 3]
        let rc = |p: i64| NslTensor::from_ptr(p).refcount.load(Ordering::SeqCst);
        let (rc_t, rc_tr) = (rc(t), rc(tr));

        crate::autodiff::TAPE.with(|tape| {
            let mut tape = tape.borrow_mut();
            crate::autodiff::release_tape_op_refs(&tape.ops);
            tape.ops.clear();
            tape.recording = true;
            tape.pause_depth = 0;
        });
        let (same, copy_vals, copy_was_new, zero, rc_t_inside) =
            with_row_major([t, tr, 0], |[a, b, z]| {
                let bv = NslTensor::from_ptr(b);
                let vals: Vec<f64> = (0..6).map(|i| unsafe { *bv.data_f64().add(i) }).collect();
                (a == t, vals, b != tr && bv.strides_are_row_major(), z, rc(t))
            });
        let ops_recorded = crate::autodiff::TAPE.with(|tape| tape.borrow().ops.len());
        crate::autodiff::nsl_tape_stop();
        let (rc_t_after, rc_tr_after) = (rc(t), rc(tr));
        nsl_tensor_free(tr);
        nsl_tensor_free(t);

        assert!(same, "a row-major tensor must be handed through as itself");
        assert!(rc_t_inside > rc_t, "the row-major hand-through holds its own ref inside f");
        assert!(copy_was_new, "a strided view must be materialized into a new row-major tensor");
        assert_eq!(copy_vals, vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0], "the copy is in logical order");
        assert_eq!(zero, 0, "a 0 handle passes through");
        assert_eq!(ops_recorded, 0, "with_row_major recorded {ops_recorded} tape op(s)");
        assert_eq!((rc_t_after, rc_tr_after), (rc_t, rc_tr), "every acquired ref is released");
    }

    /// The source-AD dropout forward hands BOTH tensors to the caller as an
    /// NslList [out, mask]: caller-owned (rc=1 each), mask in the INPUT's
    /// dtype with strictly {0,1} entries, and out = x·mask·(1/(1-p))
    /// elementwise — the invariant the compiled backward (dy·mask·scale)
    /// relies on. No exact-value RNG assertions: the thread-local RNG
    /// state depends on which tests already ran on this thread.
    #[test]
    fn dropout_fwd_mask_returns_caller_owned_out_and_mask() {
        use crate::list::{nsl_list_free, nsl_list_get, nsl_list_len};

        let x = crate::cpu::create_tensor_with_shape_rs_dtype(&[64], 1);
        {
            let xt = NslTensor::from_ptr(x);
            for i in 0..64 {
                unsafe { *(xt.data as *mut f32).add(i) = (i as f32) * 0.25 + 1.0 };
            }
        }
        let p = 0.5;
        let scale = 1.0 / (1.0 - p);
        let list = nsl_tensor_dropout_fwd_mask(x, p);
        assert_eq!(nsl_list_len(list), 2, "expected NslList [out, mask]");
        let out = nsl_list_get(list, 0);
        let mask = nsl_list_get(list, 1);
        nsl_list_free(list);

        let ot = NslTensor::from_ptr(out);
        let mt = NslTensor::from_ptr(mask);
        assert_eq!(ot.dtype, 1, "out keeps the input dtype");
        assert_eq!(mt.dtype, 1, "mask is produced in the INPUT dtype (f32)");
        assert_eq!(ot.len, 64);
        assert_eq!(mt.len, 64);
        assert_eq!(ot.refcount.load(Ordering::SeqCst), 1, "out is caller-owned");
        assert_eq!(mt.refcount.load(Ordering::SeqCst), 1, "mask is caller-owned");

        let xt = NslTensor::from_ptr(x);
        let mut kept = 0usize;
        for i in 0..64 {
            let m = unsafe { *(mt.data as *const f32).add(i) };
            assert!(m == 0.0 || m == 1.0, "mask[{i}] = {m} not in {{0, 1}}");
            kept += (m == 1.0) as usize;
            let xi = unsafe { *(xt.data as *const f32).add(i) };
            let oi = unsafe { *(ot.data as *const f32).add(i) };
            let expect = (xi as f64 * m as f64 * scale) as f32;
            assert_eq!(oi, expect, "out[{i}] must equal x·mask·scale exactly");
        }
        // Loose sanity only (deterministic per-thread stream, but the state
        // depends on test order): all-kept or all-dropped would mean the
        // threshold comparison broke.
        assert!(kept > 0 && kept < 64, "degenerate mask: {kept}/64 kept");

        nsl_tensor_free(out);
        nsl_tensor_free(mask);
        nsl_tensor_free(x);
    }

    /// A gradient listed twice — which `@tie_weights` produces — must end up
    /// scaled ONCE, matching the host path.
    ///
    /// The host path downloads an independent copy per list slot, scales each
    /// from the original values, and writes each back, so repeated slots
    /// overwrite with the same `scale * orig` and the net effect is a single
    /// application. The device path scales in place, so scaling per slot gave a
    /// repeated gradient `scale^k` — a silent 10x under-scale of the tied
    /// embedding gradient at a typical scale of 0.1, with no error anywhere.
    ///
    /// The norm, by contrast, DOES count duplicates twice on both paths (the
    /// host sums over every slot), so this also pins that asymmetry.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_grad_clip_scales_a_repeated_gradient_exactly_once() {
        use crate::list::{nsl_list_new, nsl_list_push};

        // Two f32 device tensors, one of which is listed twice.
        let shape = crate::list::nsl_list_new();
        nsl_list_push(shape, 4);
        let make = |v: f64| -> i64 {
            let host = crate::tensor::creation::nsl_tensor_full(shape, v);
            let dev = nsl_tensor_to_device(host, 1);
            nsl_tensor_free(host);
            dev
        };

        let run = |gpu: bool| -> (f64, f64) {
            // SAFETY of the env poke: `nsl_clip_grad_norm` reads NSL_GPU_GRAD_CLIP
            // through a OnceLock, so it cannot be flipped mid-process. Instead of
            // fighting that, compare the device path against an analytically
            // derived expectation, and use the host path only when it is what the
            // admission gate selects anyway.
            let _ = gpu;
            let a = make(3.0);
            let b = make(4.0);
            let list = nsl_list_new();
            nsl_list_push(list, a);
            nsl_list_push(list, b);
            nsl_list_push(list, a); // the tie: same pointer again
            nsl_clip_grad_norm(list, 1.0);
            let read = |p: i64| -> f64 {
                let h = nsl_tensor_to_device(p, 0);
                let t = NslTensor::from_ptr(h);
                let v = t.read_scalar_as_f64(0);
                nsl_tensor_free(h);
                v
            };
            let out = (read(a), read(b));
            nsl_tensor_free(a);
            nsl_tensor_free(b);
            out
        };

        let (a_val, b_val) = run(true);

        // Norm counts the duplicate: sum_sq = 4*(9) + 4*(16) + 4*(9) = 136.
        let norm = 136f64.sqrt();
        let scale = 1.0 / (norm + 1e-8);
        let expect_a = 3.0 * scale;
        let expect_b = 4.0 * scale;
        assert!(
            (a_val - expect_a).abs() < 1e-5,
            "repeated gradient scaled to {a_val}, expected {expect_a} (scale applied once). \
             {} would mean the scale was applied twice.",
            3.0 * scale * scale
        );
        assert!(
            (b_val - expect_b).abs() < 1e-5,
            "single-slot gradient scaled to {b_val}, expected {expect_b}"
        );
    }

    /// A gradient that is a strided view into a LARGER buffer must not reach the
    /// raw device clip path, which addresses `data[0..len]` as the whole tensor.
    ///
    /// The discriminating case is a column slice: shape [4, 2] with strides
    /// [4, 1] over a 4x4 base, so the view's 8 logical elements are columns 0-1
    /// of every row, while `data[0..8]` is rows 0-1 entirely. Stride-blindness
    /// therefore (a) computes the norm from the wrong elements and (b) scales
    /// rows 0-1 — including columns 2-3, which are NOT in the clip list and may
    /// belong to another live tensor.
    ///
    /// A whole-buffer transpose does NOT discriminate: `len` equals the buffer
    /// size, so scaling `data[0..len]` happens to scale exactly the right
    /// elements and only the norm's summation order differs. That version of
    /// this test passed against the stride-blind code.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_grad_clip_declines_a_strided_view_into_a_larger_buffer() {
        use crate::list::{nsl_list_new, nsl_list_push};

        // Base 4x4 with distinct values so wrong-element reads are visible.
        let shape = nsl_list_new();
        nsl_list_push(shape, 4);
        nsl_list_push(shape, 4);
        let host = nsl_tensor_zeros_on(shape, 0);
        // `zeros_on` produces f32 even on the host, so write through the tag.
        let write = |p: i64, i: usize, v: f64| {
            let t = NslTensor::from_ptr(p);
            if t.dtype == 1 {
                unsafe { *t.data_f32().add(i) = v as f32 };
            } else {
                unsafe { *t.data_f64().add(i) = v };
            }
        };
        let read = |p: i64, i: usize| -> f64 {
            let t = NslTensor::from_ptr(p);
            if t.dtype == 1 {
                unsafe { *t.data_f32().add(i) as f64 }
            } else {
                unsafe { *t.data_f64().add(i) }
            }
        };
        for i in 0..16 {
            write(host, i, (i + 1) as f64);
        }
        let dev = nsl_tensor_to_device(host, 1);
        nsl_tensor_free(host);

        // Columns 0..2 of every row: 8 logical elements, base stride preserved.
        let view = NslTensor::new_view_i64(dev, &[4, 2], &[4, 1], 2, 8);
        let vt = NslTensor::from_ptr(view);
        assert!(!vt.is_contiguous(), "the view must be non-contiguous to be the case under test");
        assert_ne!(vt.data_owner, 0, "the view must share the base buffer");

        // The predicate is the change under test: this gradient must NOT reach
        // the raw device path.
        assert!(
            !device_clip_admissible(vt),
            "a strided view sharing a larger base buffer must be refused by the \
             device clip path, which addresses data[0..len] as the whole tensor"
        );

        let list = nsl_list_new();
        nsl_list_push(list, view);
        // Logical elements are 1,2,5,6,9,10,13,14, so a clip to 1.0 is required.
        // End to end, no element outside the view may change — neither the
        // device path (refused above) nor the host fallback (which detects the
        // layout and declines rather than writing a dense span over the base).
        nsl_clip_grad_norm(list, 1.0);

        // Read the WHOLE base back and check the elements outside the view.
        let h = nsl_tensor_to_device(dev, 0);
        let base: Vec<f64> = (0..16).map(|i| read(h, i)).collect();
        nsl_tensor_free(h);

        // Columns 2-3 of rows 0-1 are base indices 2, 3, 6, 7. They are not in
        // the view, so they must be untouched. The stride-blind path scales
        // base[0..8], which includes all four of them.
        for &i in &[2usize, 3, 6, 7] {
            assert!(
                (base[i] - (i + 1) as f64).abs() < 1e-9,
                "base[{i}] became {} but is outside the clipped view and must stay {}: \
                 the clip scaled a raw span instead of the view's elements",
                base[i],
                i + 1
            );
        }

        nsl_tensor_free(view);
        nsl_tensor_free(dev);
    }

    /// P0.4 dtype/ABI cleanup: GOLDEN LOCK on the canonical dtype tag table.
    /// A future fused kernel that renumbers or reuses a tag fails HERE instead
    /// of silently colliding on the wire. Also pins the byte widths and that
    /// the C API speaks the SAME canonical tag space (P4 item 16 removed the
    /// historical 0=f32/1=f64 inversion and the tag-4 i32/int8 overload —
    /// neither may be reintroduced).
    #[test]
    fn dtype_abi_lock() {
        // The canonical table — do not renumber; append at the next free slot.
        assert_eq!(DTYPE_F64, 0);
        assert_eq!(DTYPE_F32, 1);
        assert_eq!(DTYPE_FP16, 2);
        assert_eq!(DTYPE_BF16, 3);
        assert_eq!(DTYPE_INT8, 4);
        assert_eq!(DTYPE_FP8E4M3, 5);
        assert_eq!(DTYPE_FP8E5M2, 6);
        assert_eq!(DTYPE_U16_TOKEN, 7);
        assert_eq!(DTYPE_U16_SEGMENT, 8);
        assert_eq!(DTYPE_I32, 9);
        assert_eq!(DTYPE_INT8_BLOCKWISE, 10);
        assert_eq!(DTYPE_CUSTOM_START, 256);

        // Byte widths. Tag 4 (int8) is 1 byte — the historical tag-4-as-i32
        // overload is gone; i32 token tensors carry DTYPE_I32 (9).
        assert_eq!(dtype_element_size(DTYPE_F64), 8);
        assert_eq!(dtype_element_size(DTYPE_F32), 4);
        assert_eq!(dtype_element_size(DTYPE_FP16), 2);
        assert_eq!(dtype_element_size(DTYPE_BF16), 2);
        assert_eq!(dtype_element_size(DTYPE_U16_TOKEN), 2);
        assert_eq!(dtype_element_size(DTYPE_U16_SEGMENT), 2);
        assert_eq!(dtype_element_size(DTYPE_INT8), 1);
        assert_eq!(dtype_element_size(DTYPE_INT8_BLOCKWISE), 1);
        assert_eq!(dtype_element_size(DTYPE_I32), 4);

        // The C API uses the canonical tag space verbatim up to int32: the
        // conversion chokepoints are validating IDENTITY functions. Any
        // reintroduced inversion fails here. `DTYPE_INT8_BLOCKWISE` is
        // internal -- its buffer is not `len` bytes -- so a host descriptor
        // carrying it is refused (C5 step 6).
        use crate::c_api::{capi_dtype_to_nsl, nsl_dtype_to_capi};
        assert_eq!(capi_dtype_to_nsl(DTYPE_INT8_BLOCKWISE as i32), None);
        for tag in [
            DTYPE_F64, DTYPE_F32, DTYPE_FP16, DTYPE_BF16, DTYPE_INT8,
            DTYPE_FP8E4M3, DTYPE_FP8E5M2, DTYPE_U16_TOKEN, DTYPE_U16_SEGMENT,
            DTYPE_I32,
        ] {
            assert_eq!(nsl_dtype_to_capi(tag), tag as i32, "C-API tag must equal canonical tag {tag}");
            assert_eq!(
                capi_dtype_to_nsl(tag as i32),
                Some(tag),
                "canonical tag must round-trip {tag}"
            );
        }
    }

    /// Gap I.3 (A+F): `nsl_tensor_zeros_f16_on` must return a tensor whose
    /// storage is actually f16 (dtype=2, element_size=2). Regression pin:
    /// the Tier C fused backward writes dq/dk/dv/dwq/dwk/dwv via
    /// `st.global.u16`; any f32-sized allocation would over-allocate by
    /// 2× and leave half the bytes uninitialised.
    #[test]
    fn gap_i3_zeros_f16_on_cpu_reports_f16_dtype_and_elem_size() {
        let shape = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape, 4);
        crate::list::nsl_list_push(shape, 8);
        // device=0 → CPU path.  The CUDA path is gated by cfg(feature="cuda")
        // and is exercised end-to-end by the CSHA integration tests.
        let t = nsl_tensor_zeros_f16_on(shape, 0);
        let tensor = NslTensor::from_ptr(t);
        assert_eq!(tensor.dtype, DTYPE_FP16, "dtype must be DTYPE_FP16 (2)");
        assert_eq!(tensor.element_size(), 2, "f16 element size must be 2 B");
        assert_eq!(tensor.len, 32, "shape [4,8] → len=32");
        assert_eq!(tensor.ndim, 2);
        assert_eq!(unsafe { *tensor.shape }, 4);
        assert_eq!(unsafe { *tensor.shape.add(1) }, 8);
        // All-zero: reading each of the 32 u16 slots must give 0.
        for i in 0..tensor.len as usize {
            let bits = unsafe { *(tensor.data as *const u16).add(i) };
            assert_eq!(bits, 0, "slot {} not zero-initialised", i);
        }
        nsl_tensor_free(t);
    }

    #[test]
    fn test_data_owner_lifecycle() {
        // Create tensor, create a view, free view, free source — no leak, no crash
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 6);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let tensor = NslTensor::from_ptr(t);
        assert_eq!(tensor.data_owner, 0); // owned tensors have data_owner = 0
        assert_eq!(tensor.owns_data, 1);
        assert_eq!(tensor.refcount.load(Ordering::Relaxed), 1);
        nsl_tensor_free(t);
    }

    #[test]
    fn test_data_owner_default_zero() {
        // Every newly created tensor has data_owner = 0
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 2);
        crate::list::nsl_list_push(shape_list, 3);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let tensor = NslTensor::from_ptr(t);
        assert_eq!(tensor.data_owner, 0);
        nsl_tensor_free(t);
    }

    #[test]
    fn test_new_view_shares_data() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 2);
        crate::list::nsl_list_push(shape_list, 3);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);

        // Fill with known values
        let tensor = NslTensor::from_ptr(t);
        for i in 0..6 {
            unsafe { *tensor.data_f64().add(i) = (i + 1) as f64 };
        }

        let new_shape: [i64; 2] = [3, 2];
        let new_strides: [i64; 2] = [2, 1];
        let view_ptr = NslTensor::new_view_i64(t, &new_shape, &new_strides, 2, 6);
        let view = NslTensor::from_ptr(view_ptr);

        // View shares same data pointer
        // Re-derive: the op above took `t` and its own `from_ptr` invalidated the
        // earlier reference under Stacked Borrows (Miri, roadmap C2).
        let tensor = NslTensor::from_ptr_ref(t);
        assert_eq!(view.data, tensor.data);
        assert_eq!(view.owns_data, 0);
        assert_eq!(view.data_owner, t);
        assert_eq!(view.ndim, 2);
        assert_eq!(view.len, 6);
        unsafe {
            assert_eq!(*view.shape.add(0), 3);
            assert_eq!(*view.shape.add(1), 2);
            assert_eq!(*view.strides.add(0), 2);
            assert_eq!(*view.strides.add(1), 1);
        }

        // Source refcount bumped
        assert_eq!(tensor.refcount.load(Ordering::Relaxed), 2);

        // Free view first, then source — no crash
        nsl_tensor_free(view_ptr);
        // Source refcount back to 1
        assert_eq!(tensor.refcount.load(Ordering::Relaxed), 1);
        nsl_tensor_free(t);
    }

    #[test]
    fn test_free_source_before_view() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 4);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let tensor = NslTensor::from_ptr(t);
        for i in 0..4 {
            unsafe { *tensor.data_f64().add(i) = i as f64 };
        }

        let new_shape: [i64; 2] = [2, 2];
        let new_strides: [i64; 2] = [2, 1];
        let view_ptr = NslTensor::new_view_i64(t, &new_shape, &new_strides, 2, 4);

        // Free source first — view keeps data alive via data_owner refcount
        nsl_tensor_free(t);
        // Source not fully freed yet (refcount went from 2 to 1)
        let view = NslTensor::from_ptr(view_ptr);
        unsafe {
            assert_eq!(*view.data_f64().add(0), 0.0);
            assert_eq!(*view.data_f64().add(3), 3.0);
        }

        // Now free view — source data is freed too
        nsl_tensor_free(view_ptr);
    }

    #[test]
    fn test_reshape_zero_copy_when_contiguous() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 2);
        crate::list::nsl_list_push(shape_list, 3);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let tensor = NslTensor::from_ptr(t);
        for i in 0..6 {
            unsafe { *tensor.data_f64().add(i) = (i + 1) as f64 };
        }

        let new_shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(new_shape_list, 3);
        crate::list::nsl_list_push(new_shape_list, 2);
        let reshaped = nsl_tensor_reshape(t, new_shape_list);
        let r = NslTensor::from_ptr(reshaped);

        // Zero-copy: same data pointer
        // Re-derive: the op above took `t` and its own `from_ptr` invalidated the
        // earlier reference under Stacked Borrows (Miri, roadmap C2).
        let tensor = NslTensor::from_ptr_ref(t);
        assert_eq!(r.data, tensor.data);
        assert_eq!(r.owns_data, 0);
        assert_eq!(r.data_owner, t);
        assert_eq!(r.ndim, 2);
        assert_eq!(r.len, 6);
        unsafe {
            assert_eq!(*r.shape.add(0), 3);
            assert_eq!(*r.shape.add(1), 2);
            // Row-major strides for [3,2]
            assert_eq!(*r.strides.add(0), 2);
            assert_eq!(*r.strides.add(1), 1);
            // Data still accessible
            assert_eq!(*r.data_f64().add(0), 1.0);
            assert_eq!(*r.data_f64().add(5), 6.0);
        }

        nsl_tensor_free(reshaped);
        nsl_tensor_free(t);
    }

    #[test]
    fn test_reshape_materializes_non_contiguous() {
        // Create [2,3], transpose to [3,2] (non-contiguous), then reshape to [6]
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 2);
        crate::list::nsl_list_push(shape_list, 3);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let tensor = NslTensor::from_ptr(t);
        for i in 0..6 {
            unsafe { *tensor.data_f64().add(i) = (i + 1) as f64 };
        }

        let transposed = nsl_tensor_transpose(t, 0, 1);

        let new_shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(new_shape_list, 6);
        let reshaped = nsl_tensor_reshape(transposed, new_shape_list);
        let r = NslTensor::from_ptr(reshaped);

        // Non-contiguous reshape must materialize
        // Transposed [3,2]: [[1,4],[2,5],[3,6]] → flattened [1,4,2,5,3,6]
        unsafe {
            assert_eq!(*r.data_f64().add(0), 1.0);
            assert_eq!(*r.data_f64().add(1), 4.0);
            assert_eq!(*r.data_f64().add(2), 2.0);
            assert_eq!(*r.data_f64().add(3), 5.0);
            assert_eq!(*r.data_f64().add(4), 3.0);
            assert_eq!(*r.data_f64().add(5), 6.0);
        }

        nsl_tensor_free(reshaped);
        nsl_tensor_free(transposed);
        nsl_tensor_free(t);
    }

    /// `strides_are_row_major` is the in-place replacement for the
    /// allocate-compare-free check `nsl_tensor_contiguous` used to make, so
    /// it must agree with `compute_strides` exactly -- including the 1-D case
    /// `is_contiguous` USED to short-circuit: a stride-2 column view of a
    /// [4, 2] tensor is NOT row-major, and `contiguous()` must copy it. Since
    /// the rank-1 fix the two predicates agree there too.
    /// The rank-1 blind spot, pinned at the predicate rather than at a caller.
    ///
    /// Until 2026-09-02 `is_contiguous()` short-circuited `ndim <= 1` to true.
    /// Two call sites had open-coded the missing stride check; every other
    /// caller was exposed. These cases are the ones that were silently wrong.
    #[test]
    fn rank1_strided_views_are_not_contiguous() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 4);
        crate::list::nsl_list_push(shape_list, 2);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let tv = NslTensor::from_ptr(t);
        for i in 0..8 {
            unsafe { *tv.data_f64().add(i) = i as f64 };
        }

        // A stride-2 1-D view: reads the wrong elements if treated as flat.
        let col = NslTensor::new_view_i64(t, &[4], &[2], 1, 4);
        assert!(!NslTensor::from_ptr(col).is_contiguous(), "stride 2 is not contiguous");

        // A stride-0 1-D broadcast view: THE out-of-bounds case. One valid
        // element, and a flat read of len 4 walks 3 elements off the end.
        let bcast = NslTensor::new_view_i64(t, &[4], &[0], 1, 4);
        assert!(!NslTensor::from_ptr(bcast).is_contiguous(), "stride 0 is not contiguous");

        // Stride 1 is contiguous, and so is rank 0 -- the fix must not make
        // everything non-contiguous, which would be a silent perf collapse
        // that still passes every correctness test.
        let ok = NslTensor::new_view_i64(t, &[4], &[1], 1, 4);
        assert!(NslTensor::from_ptr(ok).is_contiguous(), "stride 1 IS contiguous");
        // Re-derive: the op above took `t` and its own `from_ptr` invalidated the
        // earlier reference under Stacked Borrows (Miri, roadmap C2).
        let tv = NslTensor::from_ptr_ref(t);
        assert!(tv.is_contiguous(), "a fresh row-major [4, 2] is still contiguous");

        // And the correct predicate agrees with the fixed one on all of them,
        // which is the invariant that was broken: two predicates for one
        // question, disagreeing only at rank 1.
        for (p, want) in [(col, false), (bcast, false), (ok, true)] {
            let v = NslTensor::from_ptr(p);
            assert_eq!(
                v.is_contiguous(),
                v.strides_are_row_major(),
                "the two contiguity predicates must agree (expected {want})"
            );
        }

        nsl_tensor_free(ok);
        nsl_tensor_free(bcast);
        nsl_tensor_free(col);
        nsl_tensor_free(t);
    }

    #[test]
    fn strides_are_row_major_matches_compute_strides_including_1d() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 4);
        crate::list::nsl_list_push(shape_list, 2);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let tv = NslTensor::from_ptr(t);
        for i in 0..8 {
            unsafe { *tv.data_f64().add(i) = i as f64 };
        }
        assert!(tv.strides_are_row_major(), "a fresh [4, 2] tensor is row-major");

        let tr = nsl_tensor_transpose(t, 0, 1);
        assert!(!NslTensor::from_ptr(tr).strides_are_row_major(), "transposed [2, 4] has strides [1, 2]");

        // Column 0 as a 1-D view: shape [4], stride 2. Both predicates must
        // now say NO. Until 2026-09-02 `is_contiguous` said YES here -- its
        // `ndim <= 1` shortcut -- and this line asserted that as a
        // "precondition", which is how a known-wrong predicate stayed pinned
        // by its own test suite. The two predicates agreeing is the fix.
        let col = NslTensor::new_view_i64(t, &[4], &[2], 1, 4);
        let cv = NslTensor::from_ptr(col);
        assert!(
            !cv.is_contiguous(),
            "a stride-2 1-D view is NOT contiguous (rank-1 blind spot, fixed 2026-09-02)"
        );
        assert!(!cv.strides_are_row_major(), "a stride-2 1-D view is not row-major");
        let c = shape_ops::nsl_tensor_contiguous(col);
        assert_ne!(c, col, "a non-row-major view must be copied, not handed back");
        let cvc = NslTensor::from_ptr(c);
        assert!(cvc.strides_are_row_major());
        for (i, want) in [0.0, 2.0, 4.0, 6.0].into_iter().enumerate() {
            assert_eq!(unsafe { *cvc.data_f64().add(i) }, want, "element {i}");
        }

        // A row-major tensor comes back as itself with one more reference.
        let same = shape_ops::nsl_tensor_contiguous(t);
        assert_eq!(same, t);
        nsl_tensor_free(same);

        nsl_tensor_free(c);
        nsl_tensor_free(col);
        nsl_tensor_free(tr);
        nsl_tensor_free(t);
    }

    #[test]
    fn test_transpose_zero_copy() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 2);
        crate::list::nsl_list_push(shape_list, 3);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let tensor = NslTensor::from_ptr(t);
        for i in 0..6 {
            unsafe { *tensor.data_f64().add(i) = (i + 1) as f64 };
        }
        // Original: shape=[2,3], strides=[3,1]

        let tr = nsl_tensor_transpose(t, 0, 1);
        let trv = NslTensor::from_ptr(tr);

        // Zero-copy: same data pointer
        // Re-derive: the op above took `t` and its own `from_ptr` invalidated the
        // earlier reference under Stacked Borrows (Miri, roadmap C2).
        let tensor = NslTensor::from_ptr_ref(t);
        assert_eq!(trv.data, tensor.data);
        assert_eq!(trv.owns_data, 0);
        assert_eq!(trv.data_owner, t);
        // Shape swapped: [3, 2]
        unsafe {
            assert_eq!(*trv.shape.add(0), 3);
            assert_eq!(*trv.shape.add(1), 2);
            // Strides swapped: was [3,1] → [1,3]
            assert_eq!(*trv.strides.add(0), 1);
            assert_eq!(*trv.strides.add(1), 3);
        }

        // Non-contiguous
        assert!(!trv.is_contiguous(), "transposed tensor should be non-contiguous");

        nsl_tensor_free(tr);
        nsl_tensor_free(t);
    }

    #[test]
    fn test_transpose_3d_zero_copy() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 2);
        crate::list::nsl_list_push(shape_list, 3);
        crate::list::nsl_list_push(shape_list, 4);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        // strides = [12, 4, 1]

        let tr = nsl_tensor_transpose(t, 0, 2);
        let trv = NslTensor::from_ptr(tr);
        // shape = [4, 3, 2], strides = [1, 4, 12]
        unsafe {
            assert_eq!(*trv.shape.add(0), 4);
            assert_eq!(*trv.shape.add(1), 3);
            assert_eq!(*trv.shape.add(2), 2);
            assert_eq!(*trv.strides.add(0), 1);
            assert_eq!(*trv.strides.add(1), 4);
            assert_eq!(*trv.strides.add(2), 12);
        }
        // Re-derive: the op above took `t` and its own `from_ptr` invalidated the
        // earlier reference under Stacked Borrows (Miri, roadmap C2).
        let tensor = NslTensor::from_ptr_ref(t);
        assert_eq!(trv.data, tensor.data);

        nsl_tensor_free(tr);
        nsl_tensor_free(t);
    }

    #[test]
    fn test_unsqueeze_zero_copy() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 3);
        crate::list::nsl_list_push(shape_list, 4);
        let t = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        // shape=[3,4], strides=[4,1]

        let u = nsl_tensor_unsqueeze(t, 0);
        let uv = NslTensor::from_ptr(u);

        // Re-derive: the op above took `t` and its own `from_ptr` invalidated the
        // earlier reference under Stacked Borrows (Miri, roadmap C2).
        let tensor = NslTensor::from_ptr_ref(t);
        assert_eq!(uv.data, tensor.data);
        assert_eq!(uv.owns_data, 0);
        assert_eq!(uv.ndim, 3);
        unsafe {
            assert_eq!(*uv.shape.add(0), 1);
            assert_eq!(*uv.shape.add(1), 3);
            assert_eq!(*uv.shape.add(2), 4);
        }

        nsl_tensor_free(u);
        nsl_tensor_free(t);
    }

    #[test]
    fn test_add_non_contiguous_inputs() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 2);
        crate::list::nsl_list_push(shape_list, 3);
        let a = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let shape_list2 = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list2, 2);
        crate::list::nsl_list_push(shape_list2, 3);
        let b = creation::tensor_from_shape_list_f64(shape_list2, 0.0);
        let at = NslTensor::from_ptr(a);
        let bt = NslTensor::from_ptr(b);
        for i in 0..6 {
            unsafe {
                *at.data_f64().add(i) = (i + 1) as f64;
                *bt.data_f64().add(i) = 10.0;
            }
        }

        // Transpose both to [3,2] (non-contiguous)
        let a_t = nsl_tensor_transpose(a, 0, 1);
        let b_t = nsl_tensor_transpose(b, 0, 1);

        let result = nsl_tensor_add(a_t, b_t, 0);
        let r = NslTensor::from_ptr(result);

        // Transposed [[1,4],[2,5],[3,6]] + 10 = [[11,14],[12,15],[13,16]]
        unsafe {
            assert_eq!(*r.data_f64().add(0), 11.0);
            assert_eq!(*r.data_f64().add(1), 14.0);
            assert_eq!(*r.data_f64().add(2), 12.0);
            assert_eq!(*r.data_f64().add(3), 15.0);
            assert_eq!(*r.data_f64().add(4), 13.0);
            assert_eq!(*r.data_f64().add(5), 16.0);
        }

        nsl_tensor_free(result);
        nsl_tensor_free(a_t);
        nsl_tensor_free(b_t);
        nsl_tensor_free(a);
        nsl_tensor_free(b);
    }

    #[test]
    fn test_view_chain_transformer_pattern() {
        // Simulate: input [batch=2, seq=4, hidden=6]
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 2);
        crate::list::nsl_list_push(shape_list, 4);
        crate::list::nsl_list_push(shape_list, 6);
        let x = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let xt = NslTensor::from_ptr(x);
        for i in 0..48 { unsafe { *xt.data_f64().add(i) = i as f64 } }

        // Reshape [2,4,6] -> [2,4,2,3] (zero-copy)
        let sl1 = crate::list::nsl_list_new();
        for &d in &[2i64, 4, 2, 3] { crate::list::nsl_list_push(sl1, d); }
        let split = nsl_tensor_reshape(x, sl1);
        let sv = NslTensor::from_ptr(split);
        assert_eq!(sv.data, NslTensor::from_ptr_ref(x).data); // zero-copy

        // Transpose [2,4,2,3] -> [2,2,4,3] (zero-copy)
        let perm = nsl_tensor_transpose(split, 1, 2);
        let pv = NslTensor::from_ptr(perm);
        assert_eq!(pv.data, NslTensor::from_ptr_ref(x).data); // still zero-copy!

        // Materialize for matmul
        let contig = nsl_tensor_contiguous(perm);
        let cv = NslTensor::from_ptr(contig);
        // After transpose, tensor is non-contiguous, so contiguous() allocates new data
        assert!(cv.data != NslTensor::from_ptr_ref(x).data as *mut c_void || contig == perm);

        nsl_tensor_free(contig);
        nsl_tensor_free(perm);
        nsl_tensor_free(split);
        nsl_tensor_free(x);
    }

    #[test]
    fn test_reshape_transpose_reshape_chain() {
        let sl = crate::list::nsl_list_new();
        crate::list::nsl_list_push(sl, 12);
        let t = creation::tensor_from_shape_list_f64(sl, 0.0);
        let tv = NslTensor::from_ptr(t);
        for i in 0..12 { unsafe { *tv.data_f64().add(i) = i as f64 } }

        // reshape [12] -> [3,4] (zero-copy)
        let sl1 = crate::list::nsl_list_new();
        crate::list::nsl_list_push(sl1, 3);
        crate::list::nsl_list_push(sl1, 4);
        let r1 = nsl_tensor_reshape(t, sl1);
        assert_eq!(NslTensor::from_ptr(r1).data, NslTensor::from_ptr_ref(t).data);

        // transpose [3,4] -> [4,3] (zero-copy, non-contiguous)
        let tr = nsl_tensor_transpose(r1, 0, 1);
        assert_eq!(NslTensor::from_ptr(tr).data, NslTensor::from_ptr_ref(t).data);

        // reshape [4,3] -> [12] (must materialize because input is non-contiguous)
        let sl2 = crate::list::nsl_list_new();
        crate::list::nsl_list_push(sl2, 12);
        let r2 = nsl_tensor_reshape(tr, sl2);
        let r2v = NslTensor::from_ptr(r2);
        // Transposed order: [0,4,8,1,5,9,2,6,10,3,7,11]
        unsafe {
            assert_eq!(*r2v.data_f64().add(0), 0.0);
            assert_eq!(*r2v.data_f64().add(1), 4.0);
            assert_eq!(*r2v.data_f64().add(2), 8.0);
            assert_eq!(*r2v.data_f64().add(3), 1.0);
        }

        nsl_tensor_free(r2);
        nsl_tensor_free(tr);
        nsl_tensor_free(r1);
        nsl_tensor_free(t);
    }

    // === FBIP (Functional But In-Place) tests ===

    /// Helper: create a 1D f64 tensor with given values, refcount=1, contiguous, CPU, owned.
    fn make_f64_tensor(values: &[f64]) -> i64 {
        let len = values.len();
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, len as i64);
        let ptr = creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let t = NslTensor::from_ptr(ptr);
        for i in 0..len {
            unsafe { *t.data_f64().add(i) = values[i] };
        }
        ptr
    }

    #[test]
    fn test_fbip_relu_inplace() {
        let ptr = make_f64_tensor(&[-2.0, -1.0, 0.0, 1.0, 2.0]);
        let result = activation::nsl_tensor_relu(ptr);
        assert_ne!(result, ptr, "relu must NOT reuse the input at rc==1 (unsound elision)");
        let t = NslTensor::from_ptr(result);
        let vals: Vec<f64> = (0..5).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(vals, vec![0.0, 0.0, 0.0, 1.0, 2.0]);
        // The input must be PRESERVED — the `let s = relu(x); use x` contract.
        let orig = NslTensor::from_ptr(ptr);
        assert_eq!(unsafe { *orig.data_f64().add(0) }, -2.0);
        nsl_tensor_free(result);
        nsl_tensor_free(ptr);
    }

    #[test]
    fn test_fbip_relu_alloc_when_shared() {
        let ptr = make_f64_tensor(&[-1.0, 2.0]);
        // Bump refcount to simulate shared reference
        NslTensor::from_ptr(ptr).refcount.fetch_add(1, Ordering::SeqCst);
        let result = activation::nsl_tensor_relu(ptr);
        assert_ne!(result, ptr, "relu should allocate new tensor when refcount>1");
        let t = NslTensor::from_ptr(result);
        let vals: Vec<f64> = (0..2).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(vals, vec![0.0, 2.0]);
        // Original should be untouched
        let orig = NslTensor::from_ptr(ptr);
        assert_eq!(unsafe { *orig.data_f64().add(0) }, -1.0);
        nsl_tensor_free(result);
        NslTensor::from_ptr(ptr).refcount.fetch_sub(1, Ordering::SeqCst);
        nsl_tensor_free(ptr);
    }

    #[test]
    fn test_fbip_exp_inplace() {
        let ptr = make_f64_tensor(&[0.0, 1.0]);
        let result = activation::nsl_tensor_exp(ptr);
        assert_ne!(result, ptr, "exp must NOT reuse the input at rc==1 (unsound elision)");
        let t = NslTensor::from_ptr(result);
        assert!((unsafe { *t.data_f64().add(0) } - 1.0).abs() < 1e-10);
        assert!((unsafe { *t.data_f64().add(1) } - std::f64::consts::E).abs() < 1e-10);
        // Input preserved.
        assert_eq!(unsafe { *NslTensor::from_ptr(ptr).data_f64().add(0) }, 0.0);
        nsl_tensor_free(result);
        nsl_tensor_free(ptr);
    }

    #[test]
    fn test_fbip_neg_inplace() {
        let ptr = make_f64_tensor(&[1.0, -2.0, 0.0]);
        let result = arithmetic::nsl_tensor_neg(ptr);
        assert_ne!(result, ptr, "neg must NOT reuse the input at rc==1 (unsound elision)");
        let t = NslTensor::from_ptr(result);
        let vals: Vec<f64> = (0..3).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(vals, vec![-1.0, 2.0, 0.0]);
        assert_eq!(unsafe { *NslTensor::from_ptr(ptr).data_f64().add(0) }, 1.0);
        nsl_tensor_free(result);
        nsl_tensor_free(ptr);
    }

    #[test]
    fn test_fbip_sigmoid_inplace() {
        let ptr = make_f64_tensor(&[0.0]);
        let result = activation::nsl_tensor_sigmoid(ptr);
        assert_ne!(result, ptr, "sigmoid must NOT reuse the input at rc==1 (unsound elision)");
        let t = NslTensor::from_ptr(result);
        assert!((unsafe { *t.data_f64().add(0) } - 0.5).abs() < 1e-10);
        assert_eq!(unsafe { *NslTensor::from_ptr(ptr).data_f64().add(0) }, 0.0);
        nsl_tensor_free(result);
        nsl_tensor_free(ptr);
    }

    #[test]
    fn test_fbip_tanh_inplace() {
        let ptr = make_f64_tensor(&[0.5]);
        let result = activation::nsl_tensor_tanh_act(ptr);
        assert_ne!(result, ptr, "tanh must NOT reuse the input at rc==1 (unsound elision)");
        let t = NslTensor::from_ptr(result);
        assert!((unsafe { *t.data_f64().add(0) } - 0.5f64.tanh()).abs() < 1e-10);
        assert_eq!(unsafe { *NslTensor::from_ptr(ptr).data_f64().add(0) }, 0.5);
        nsl_tensor_free(result);
        nsl_tensor_free(ptr);
    }

    #[test]
    fn test_fbip_add_inplace() {
        use crate::tensor::fbip_flags::RELINQUISH_A;
        let a = make_f64_tensor(&[1.0, 2.0, 3.0]);
        let b = make_f64_tensor(&[10.0, 20.0, 30.0]);
        // ELTLS: in-place now requires explicit RELINQUISH_A flag.
        let result = arithmetic::nsl_tensor_add(a, b, RELINQUISH_A);
        assert_eq!(result, a, "add should reuse left operand when RELINQUISH_A is set");
        let t = NslTensor::from_ptr(result);
        let vals: Vec<f64> = (0..3).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(vals, vec![11.0, 22.0, 33.0]);
        // RELINQUISH_A transferred the input ref into the result — one free total.
        assert_eq!(t.refcount.load(Ordering::SeqCst), 1, "in-place reuse must not add a ref");
        nsl_tensor_free(result);
        nsl_tensor_free(b);
    }

    #[test]
    fn test_fbip_add_alloc_when_shared() {
        let a = make_f64_tensor(&[1.0, 2.0]);
        let b = make_f64_tensor(&[10.0, 20.0]);
        NslTensor::from_ptr(a).refcount.fetch_add(1, Ordering::SeqCst);
        let result = arithmetic::nsl_tensor_add(a, b, 0);
        assert_ne!(result, a, "add should allocate new tensor when left has refcount>1");
        let t = NslTensor::from_ptr(result);
        let vals: Vec<f64> = (0..2).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(vals, vec![11.0, 22.0]);
        nsl_tensor_free(result);
        NslTensor::from_ptr(a).refcount.fetch_sub(1, Ordering::SeqCst);
        nsl_tensor_free(a);
        nsl_tensor_free(b);
    }

    #[test]
    fn test_fbip_mul_inplace() {
        use crate::tensor::fbip_flags::RELINQUISH_A;
        let a = make_f64_tensor(&[2.0, 3.0, 4.0]);
        let b = make_f64_tensor(&[10.0, 10.0, 10.0]);
        // ELTLS: in-place now requires explicit RELINQUISH_A flag.
        let result = arithmetic::nsl_tensor_mul(a, b, RELINQUISH_A);
        assert_eq!(result, a);
        let t = NslTensor::from_ptr(result);
        let vals: Vec<f64> = (0..3).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(vals, vec![20.0, 30.0, 40.0]);
        assert_eq!(t.refcount.load(Ordering::SeqCst), 1, "in-place reuse must not add a ref");
        nsl_tensor_free(result);
        nsl_tensor_free(b);
    }

    #[test]
    fn test_fbip_div_inplace() {
        use crate::tensor::fbip_flags::RELINQUISH_A;
        let a = make_f64_tensor(&[10.0, 20.0, 30.0]);
        let b = make_f64_tensor(&[2.0, 4.0, 5.0]);
        // ELTLS: in-place now requires explicit RELINQUISH_A flag.
        let result = arithmetic::nsl_tensor_div(a, b, RELINQUISH_A);
        assert_eq!(result, a);
        let t = NslTensor::from_ptr(result);
        let vals: Vec<f64> = (0..3).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(vals, vec![5.0, 5.0, 6.0]);
        assert_eq!(t.refcount.load(Ordering::SeqCst), 1, "in-place reuse must not add a ref");
        nsl_tensor_free(result);
        nsl_tensor_free(b);
    }

    #[test]
    fn test_fbip_sub_inplace() {
        use crate::tensor::fbip_flags::RELINQUISH_A;
        let a = make_f64_tensor(&[10.0, 20.0]);
        let b = make_f64_tensor(&[3.0, 7.0]);
        // ELTLS: in-place now requires explicit RELINQUISH_A flag.
        let result = arithmetic::nsl_tensor_sub(a, b, RELINQUISH_A);
        assert_eq!(result, a);
        let t = NslTensor::from_ptr(result);
        let vals: Vec<f64> = (0..2).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(vals, vec![7.0, 13.0]);
        assert_eq!(t.refcount.load(Ordering::SeqCst), 1, "in-place reuse must not add a ref");
        nsl_tensor_free(result);
        nsl_tensor_free(b);
    }

    #[test]
    fn test_clone_always_deep_copies() {
        // Clone always deep copies (FBIP clone deferred to Phase 2 — requires codegen ownership)
        let ptr = make_f64_tensor(&[1.0, 2.0, 3.0]);
        let result = nsl_tensor_clone(ptr);
        assert_ne!(result, ptr, "clone should always deep copy at runtime level");
        let t = NslTensor::from_ptr(result);
        let vals: Vec<f64> = (0..3).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(vals, vec![1.0, 2.0, 3.0]);
        nsl_tensor_free(result);
        nsl_tensor_free(ptr);
    }

    #[test]
    fn test_fbip_add_scalar_inplace() {
        use crate::tensor::fbip_flags::RELINQUISH_A;
        let ptr = make_f64_tensor(&[1.0, 2.0, 3.0]);
        // ELTLS: in-place now requires explicit RELINQUISH_A flag.
        let result = arithmetic::nsl_tensor_add_scalar(ptr, 10.0, RELINQUISH_A);
        assert_eq!(result, ptr);
        let t = NslTensor::from_ptr(result);
        let vals: Vec<f64> = (0..3).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(vals, vec![11.0, 12.0, 13.0]);
        assert_eq!(t.refcount.load(Ordering::SeqCst), 1, "in-place reuse must not add a ref");
        nsl_tensor_free(result);
    }

    #[test]
    fn test_fbip_mul_scalar_inplace() {
        use crate::tensor::fbip_flags::RELINQUISH_A;
        let ptr = make_f64_tensor(&[2.0, 3.0, 4.0]);
        // ELTLS: in-place now requires explicit RELINQUISH_A flag.
        let result = arithmetic::nsl_tensor_mul_scalar(ptr, 5.0, RELINQUISH_A);
        assert_eq!(result, ptr);
        let t = NslTensor::from_ptr(result);
        let vals: Vec<f64> = (0..3).map(|i| unsafe { *t.data_f64().add(i) }).collect();
        assert_eq!(vals, vec![10.0, 15.0, 20.0]);
        assert_eq!(t.refcount.load(Ordering::SeqCst), 1, "in-place reuse must not add a ref");
        nsl_tensor_free(result);
    }

    #[test]
    fn test_fbip_chained_ops_inplace() {
        // Chained normal-variant unary ops allocate fresh results at every
        // step (refcount elision disabled — rc==1 also describes live
        // variables and model fields); values stay correct end to end.
        let ptr = make_f64_tensor(&[-2.0, 3.0]);
        let r1 = activation::nsl_tensor_relu(ptr);
        assert_ne!(r1, ptr, "no refcount elision on the first op");
        nsl_tensor_free(ptr);
        let r2 = activation::nsl_tensor_exp(r1);
        assert_ne!(r2, r1, "no refcount elision on the second op either");
        nsl_tensor_free(r1);
        // Values: relu([-2, 3]) = [0, 3], exp([0, 3]) = [1, e^3]
        let t = NslTensor::from_ptr(r2);
        assert!((unsafe { *t.data_f64().add(0) } - 1.0).abs() < 1e-10);
        assert!((unsafe { *t.data_f64().add(1) } - (3.0_f64).exp()).abs() < 1e-10);
        nsl_tensor_free(r2);
    }

    #[test]
    fn test_fbip_autodiff_prevents_inplace() {
        // When autodiff is recording, FBIP should NOT trigger
        let ptr = make_f64_tensor(&[-1.0, 2.0]);
        let params = crate::list::nsl_list_new();
        crate::autodiff::nsl_tape_start(params);
        let result = activation::nsl_tensor_relu(ptr);
        crate::autodiff::nsl_tape_stop();
        assert_ne!(result, ptr, "FBIP should not trigger during autodiff recording");
        nsl_tensor_free(result);
        nsl_tensor_free(ptr);
    }

    fn references(ptr: i64) -> i64 {
        NslTensor::from_ptr_ref(ptr).refcount.load(Ordering::SeqCst)
    }

    #[test]
    fn lending_a_stored_tensor_adds_a_reference_to_it() {
        assert_eq!(nsl_tensor_lend_stored(0), 0);
        let stored = make_counting_f32(2, 3);
        let lent = nsl_tensor_lend_stored(stored);
        assert_eq!(lent, stored, "the tensor itself, not a copy");
        assert_eq!(references(stored), 2);
        nsl_tensor_free(lent);
        assert_eq!(references(stored), 1);
        // The owner may let go first: the lent reference keeps the tensor.
        let lent = nsl_tensor_lend_stored(stored);
        nsl_tensor_free(stored);
        assert_eq!(row_major_values(lent), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        nsl_tensor_free(lent);
    }

    #[test]
    fn a_strided_view_or_a_recorded_read_is_not_lent_but_copied() {
        let stored = make_counting_f32(2, 3);
        let view = shape_ops::nsl_tensor_transpose(stored, 0, 1);
        let copy = nsl_tensor_lend_stored(view);
        assert_ne!(copy, view);
        assert!(NslTensor::from_ptr_ref(copy).strides_are_row_major());
        assert_eq!(row_major_values(copy), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(references(view), 1);
        let params = crate::list::nsl_list_new();
        crate::autodiff::nsl_tape_start(params);
        let recorded = nsl_tensor_lend_stored(stored);
        crate::autodiff::nsl_tape_stop();
        assert_ne!(recorded, stored, "the tape names a value by its address");
        for t in [copy, view, recorded, stored] {
            nsl_tensor_free(t);
        }
        crate::list::nsl_list_free(params);
    }

    /// A `rows` x `cols` f32 tensor holding 1.0, 2.0, ... in storage order.
    fn make_counting_f32(rows: i64, cols: i64) -> i64 {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, rows);
        crate::list::nsl_list_push(shape_list, cols);
        let ptr = nsl_tensor_zeros(shape_list);
        crate::list::nsl_list_free(shape_list);
        let t = NslTensor::from_ptr(ptr);
        for i in 0..t.len as usize {
            t.write_scalar_from_f64(i, (i + 1) as f64);
        }
        ptr
    }

    fn row_major_values(ptr: i64) -> Vec<f64> {
        let dense = shape_ops::nsl_tensor_contiguous(ptr);
        let t = NslTensor::from_ptr_ref(dense);
        let values = (0..t.len as usize).map(|i| t.read_scalar_as_f64(i)).collect();
        nsl_tensor_free(dense);
        values
    }

    /// The norm and the scaling walk a transposed gradient through its
    /// strides, in every float width; the base buffer changes only there.
    #[test]
    fn clip_scales_a_transposed_gradient_in_every_float_dtype() {
        use super::precision_cast::nsl_tensor_to_dtype;
        // 0 = f64, 1 = f32, 2 = f16, 3 = bf16.
        for dtype in [0, 1, 2, 3] {
            let source = make_counting_f32(2, 3);
            let base = if dtype == 1 { source } else { nsl_tensor_to_dtype(source, dtype) };
            let view = shape_ops::nsl_tensor_transpose(base, 0, 1);
            assert!(!NslTensor::from_ptr_ref(view).is_contiguous());
            let norm = 91.0f64.sqrt();
            assert!((nsl_tensor_sum_sq(view) - 91.0).abs() < 1e-9, "dtype {dtype}");

            let list = crate::list::nsl_list_new();
            crate::list::nsl_list_push(list, view);
            nsl_clip_grad_norm(list, 1.0);

            let tolerance = if dtype >= 2 { 4e-3 } else { 1e-6 };
            for (i, got) in row_major_values(base).iter().enumerate() {
                let want = (i + 1) as f64 / norm;
                assert!((got - want).abs() < tolerance, "dtype {dtype}: [{i}] = {got}, want {want}");
            }
            crate::list::nsl_list_free(list);
            nsl_tensor_free(view);
            if base != source {
                nsl_tensor_free(base);
            }
            nsl_tensor_free(source);
        }
    }

    /// A column of a larger buffer: every second element, nothing else.
    #[test]
    fn clip_scales_only_the_elements_of_a_strided_view() {
        let base = make_counting_f32(3, 2);
        let column = NslTensor::new_view_i64(base, &[3, 1], &[2, 1], 2, 3);
        let list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(list, column);
        nsl_clip_grad_norm(list, 1.0);
        // The column is 1, 3, 5: norm sqrt(35).
        let got = row_major_values(base);
        for (i, value) in got.iter().enumerate() {
            let want = (i + 1) as f64 / if i % 2 == 0 { 35.0f64.sqrt() } else { 1.0 };
            assert!((value - want).abs() < 1e-6, "[{i}] = {value}, want {want}");
        }
        crate::list::nsl_list_free(list);
        nsl_tensor_free(column);
        nsl_tensor_free(base);
    }

    /// Tied parameters share one gradient: it counts once per slot in the
    /// norm, and is scaled once.
    #[test]
    fn clip_scales_a_repeated_gradient_once() {
        let grad = make_counting_f32(1, 2);
        let list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(list, grad);
        crate::list::nsl_list_push(list, grad);
        nsl_clip_grad_norm(list, 1.0);
        // Two slots of [1, 2]: norm sqrt(10).
        let got = row_major_values(grad);
        assert!((got[0] - 1.0 / 10.0f64.sqrt()).abs() < 1e-6, "{got:?}");
        assert!((got[1] - 2.0 / 10.0f64.sqrt()).abs() < 1e-6, "{got:?}");
        crate::list::nsl_list_free(list);
        nsl_tensor_free(grad);
    }

    /// A broadcast view shows one stored value at several positions. It counts
    /// each in the norm and is scaled once.
    #[test]
    fn clip_scales_a_broadcast_gradient_once() {
        let one = make_counting_f32(1, 1);
        let wide = NslTensor::new_view_i64(one, &[1, 4], &[1, 0], 2, 4);
        assert!((nsl_tensor_sum_sq(wide) - 4.0).abs() < 1e-9);
        let list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(list, wide);
        nsl_clip_grad_norm(list, 1.0);
        assert!((NslTensor::from_ptr_ref(one).read_scalar_as_f64(0) - 0.5).abs() < 1e-6);
        crate::list::nsl_list_free(list);
        nsl_tensor_free(wide);
        nsl_tensor_free(one);
    }

    #[test]
    fn sum_sq_of_an_empty_tensor_is_zero() {
        let empty = make_counting_f32(0, 3);
        let view = shape_ops::nsl_tensor_transpose(empty, 0, 1);
        assert_eq!(nsl_tensor_sum_sq(view), 0.0);
        nsl_tensor_free(view);
        nsl_tensor_free(empty);
    }

    #[test]
    fn sum_sq_f32_known_values() {
        // 4-element f32 tensor with [1.0, 2.0, -3.0, 0.5]: Σx² = 14.25
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 4);
        let t = nsl_tensor_zeros(shape_list);
        let tensor = NslTensor::from_ptr(t);
        unsafe {
            *tensor.data_f32().add(0) = 1.0;
            *tensor.data_f32().add(1) = 2.0;
            *tensor.data_f32().add(2) = -3.0;
            *tensor.data_f32().add(3) = 0.5;
        }
        let got = nsl_tensor_sum_sq(t);
        assert!((got - 14.25).abs() < 1e-9, "got {}", got);
        nsl_tensor_free(t);
        crate::list::nsl_list_free(shape_list);
    }

    #[test]
    fn sum_sq_of_zero_tensor_is_zero() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 8);
        let t = nsl_tensor_zeros(shape_list);
        let got = nsl_tensor_sum_sq(t);
        assert_eq!(got, 0.0);
        nsl_tensor_free(t);
        crate::list::nsl_list_free(shape_list);
    }

    #[test]
    fn sum_sq_null_pointer_returns_zero() {
        let got = nsl_tensor_sum_sq(0);
        assert_eq!(got, 0.0);
    }

    /// Regression gate for the review-found HIGH bug: the GPU fast path used
    /// to read `gpu_tensor_stats_f32()[3]`, which is the population STD (the
    /// helper post-processes the raw sum_sq into std), not Σx². That silently
    /// collapsed the FASE gradient-clip global norm by ~n on GPU. Assert the
    /// GPU sum_sq matches the exact CPU reduction on a multi-element f32
    /// tensor where std and Σx² differ substantially.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU: requires CUDA device"]
    fn sum_sq_gpu_matches_cpu_reference() {
        if crate::nsl_cuda_init() != 0 {
            return;
        }
        // [1, 2, -3, 0.5]: Σx² = 14.25; std ≈ 1.98 — off by ~7x, so a
        // std-vs-sumsq confusion cannot pass this by coincidence.
        let vals = [1.0f32, 2.0, -3.0, 0.5];
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, vals.len() as i64);
        let cpu = nsl_tensor_zeros(shape_list);
        {
            let t = NslTensor::from_ptr(cpu);
            for (i, &v) in vals.iter().enumerate() {
                unsafe { *t.data_f32().add(i) = v };
            }
        }
        let cpu_ss = nsl_tensor_sum_sq(cpu);
        assert!((cpu_ss - 14.25).abs() < 1e-4, "CPU sum_sq = {cpu_ss}, expected 14.25");

        let gpu = nsl_tensor_to_device(cpu, 1);
        let gpu_ss = nsl_tensor_sum_sq(gpu);
        assert!(
            (gpu_ss - cpu_ss).abs() < 1e-3,
            "GPU sum_sq = {gpu_ss} but CPU = {cpu_ss} (std would be ~1.98 — a std/sum_sq slot confusion)"
        );
        nsl_tensor_free(gpu);
        nsl_tensor_free(cpu);
    }

    #[test]
    fn mul_scalar_inplace_f32_scales_values() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 3);
        let t = nsl_tensor_zeros(shape_list);
        let tensor = NslTensor::from_ptr(t);
        unsafe {
            *tensor.data_f32().add(0) = 2.0;
            *tensor.data_f32().add(1) = -1.5;
            *tensor.data_f32().add(2) = 0.0;
        }
        nsl_tensor_mul_scalar_inplace(t, 0.5);
        // Re-derive: the op above took `t` and its own `from_ptr` invalidated the
        // earlier reference under Stacked Borrows (Miri, roadmap C2).
        let tensor = NslTensor::from_ptr_ref(t);
        unsafe {
            assert!(((*tensor.data_f32().add(0)) - 1.0).abs() < 1e-6);
            assert!(((*tensor.data_f32().add(1)) - (-0.75)).abs() < 1e-6);
            assert!((*tensor.data_f32().add(2)).abs() < 1e-6);
        }
        nsl_tensor_free(t);
        crate::list::nsl_list_free(shape_list);
    }

    #[test]
    fn mul_scalar_inplace_by_zero_clears_tensor() {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, 4);
        let t = nsl_tensor_zeros(shape_list);
        let tensor = NslTensor::from_ptr(t);
        unsafe {
            for i in 0..4 {
                *tensor.data_f32().add(i) = (i + 1) as f32;
            }
        }
        nsl_tensor_mul_scalar_inplace(t, 0.0);
        // Re-derive: the op above took `t` and its own `from_ptr` invalidated the
        // earlier reference under Stacked Borrows (Miri, roadmap C2).
        let tensor = NslTensor::from_ptr_ref(t);
        unsafe {
            for i in 0..4 {
                assert_eq!(*tensor.data_f32().add(i), 0.0);
            }
        }
        nsl_tensor_free(t);
        crate::list::nsl_list_free(shape_list);
    }

    #[test]
    fn mul_scalar_inplace_null_pointer_is_noop() {
        // Null pointer must not panic or abort.
        nsl_tensor_mul_scalar_inplace(0, 2.0);
    }
}

// ---------------------------------------------------------------------------
// Training diagnostics (temporary — remove after flat-loss bug is resolved)
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn nsl_tensor_l2_norm(t: i64) -> f64 {
    let tensor = NslTensor::from_ptr(t);
    tensor_l2_norm(tensor)
}

fn tensor_l2_norm(t: &NslTensor) -> f64 {
    if t.len == 0 || t.data.is_null() { return 0.0; }
    let len = t.len as usize;

    // A bf16-stored parameter (`param_dtype=`, read by `--monitor`'s weight
    // norms inside the step): its value is the exact f32 master, not the
    // bf16 image the GEMMs read.
    if let Some(f) = crate::param_storage::exact_f32(t as *const NslTensor as i64) {
        let norm = tensor_l2_norm(NslTensor::from_ptr_ref(f));
        nsl_tensor_free(f);
        return norm;
    }

    // Must read from correct device
    if t.device > 0 {
        // GPU tensor — copy to CPU for inspection
        let cpu_ptr = nsl_tensor_to_device(t as *const NslTensor as i64, 0);
        let cpu_t = NslTensor::from_ptr(cpu_ptr);
        let norm = tensor_l2_norm(cpu_t);
        nsl_tensor_free(cpu_ptr);
        return norm;
    }

    let mut sum_sq = 0.0_f64;
    match t.dtype {
        1 => { // f32
            let data = t.data as *const f32;
            for i in 0..len {
                let v = unsafe { *data.add(i) } as f64;
                sum_sq += v * v;
            }
        }
        0 => { // f64
            let data = t.data as *const f64;
            for i in 0..len {
                let v = unsafe { *data.add(i) };
                sum_sq += v * v;
            }
        }
        // Every other dtype through the element reader, which knows each
        // width (f16, bf16, i32, u16 tokens) and refuses the rest. This arm
        // used to read any non-f32 buffer as f64: a bf16 tensor was read
        // over 4x its allocation and its norm came back as garbage (NaN).
        _ => {
            for i in 0..len {
                let v = t.read_scalar_as_f64(i);
                sum_sq += v * v;
            }
        }
    }
    sum_sq.sqrt()
}

/// Set GPU allocator pool to Persistent (for model weights, optimizer states).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_gpu_set_persistent_pool() {
    #[cfg(feature = "cuda")]
    crate::cuda::caching_allocator::set_alloc_pool(
        crate::cuda::caching_allocator::AllocPool::Persistent,
    );
}

/// Set GPU allocator pool to Transient (for forward/backward intermediates).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_gpu_set_transient_pool() {
    #[cfg(feature = "cuda")]
    crate::cuda::caching_allocator::set_alloc_pool(
        crate::cuda::caching_allocator::AllocPool::Transient,
    );
}

/// Set the GPU allocator surface tag for subsequent allocations (P0.1
/// per-surface VRAM accounting). Tag values match
/// `caching_allocator::SurfaceTag`: 0=other, 1=weights, 2=optim_m,
/// 3=optim_v, 4=m_partial, 5=grads, 6=activations, 7=attn_workspace.
/// Unknown values map to `other`. Purely observational — never affects
/// allocator placement decisions (see `nsl_gpu_set_persistent_pool` for
/// those).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_gpu_set_alloc_surface(tag: u8) {
    #[cfg(feature = "cuda")]
    crate::cuda::caching_allocator::set_alloc_surface(
        crate::cuda::caching_allocator::SurfaceTag::from_u8(tag),
    );
    #[cfg(not(feature = "cuda"))]
    let _ = tag;
}

/// Get the current GPU allocator surface tag (see `nsl_gpu_set_alloc_surface`).
/// Codegen brackets use get/set to restore the caller's surface, keeping
/// nested regions safe. Always 0 in non-CUDA builds.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_gpu_get_alloc_surface() -> u8 {
    #[cfg(feature = "cuda")]
    {
        crate::cuda::caching_allocator::get_alloc_surface() as u8
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// A1: global peak allocated device bytes across every surface and every
/// allocation mechanism (pooled + async + direct). This is the first
/// in-process numeric VRAM-peak getter — regression gates and WGGO read it
/// directly instead of scraping `NSL_MEMSTATS` stderr. `0` in non-CUDA builds.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_gpu_peak_allocated_bytes() -> i64 {
    #[cfg(feature = "cuda")]
    {
        // Non-forcing: a stats row must not be what creates a context (a
        // CPU-only run of a cuda binary would abort in `cuInit`). No
        // context, nothing allocated — the fresh allocator's answer.
        crate::cuda::caching_allocator::allocator_if_initialized()
            .map_or(0, |a| a.lock().unwrap().peak_allocated_bytes() as i64)
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// A1: cumulative allocation-event count since the last
/// `nsl_gpu_reset_mem_stats` (pooled + external). An unexpected jump between
/// steps flags a per-step allocation the arena/liveness passes missed.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_gpu_cumulative_alloc_count() -> i64 {
    #[cfg(feature = "cuda")]
    {
        crate::cuda::caching_allocator::allocator_if_initialized()
            .map_or(0, |a| a.lock().unwrap().cumulative_alloc_count() as i64)
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// A1: this surface's bytes at the moment the global allocated peak was set
/// — the per-surface decomposition of peak VRAM. Tag values match
/// `SurfaceTag` (0=other … 7=attn_workspace). `0` in non-CUDA builds.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_gpu_surface_at_peak_bytes(tag: u8) -> i64 {
    #[cfg(feature = "cuda")]
    {
        let t = crate::cuda::caching_allocator::SurfaceTag::from_u8(tag);
        crate::cuda::caching_allocator::allocator_if_initialized()
            .map_or(0, |a| a.lock().unwrap().surface_at_global_peak(t) as i64)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = tag;
        0
    }
}

/// A1: this surface's own high-water mark in bytes. `0` in non-CUDA builds.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_gpu_surface_peak_bytes(tag: u8) -> i64 {
    #[cfg(feature = "cuda")]
    {
        let t = crate::cuda::caching_allocator::SurfaceTag::from_u8(tag);
        crate::cuda::caching_allocator::allocator_if_initialized()
            .map_or(0, |a| a.lock().unwrap().surface_peak(t) as i64)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = tag;
        0
    }
}

/// A1: reset the peak high-water marks and cumulative allocation counters so
/// a caller can measure a fresh region (e.g. one training step). Live bytes
/// are preserved; peaks re-seed to the current live level.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_gpu_reset_mem_stats() {
    // No context: nothing has been counted, so there is nothing to reset.
    #[cfg(feature = "cuda")]
    if let Some(a) = crate::cuda::caching_allocator::allocator_if_initialized() {
        a.lock().unwrap().reset_peak_and_counts();
    }
}

/// Step-boundary hook, emitted after every training micro-batch: reports the
/// host profile and releases idle transient GPU memory to the driver WHEN the
/// caching allocator holds markedly more than the step needed
/// (`CachingAllocator::drain_if_bloated` says why it is no longer every step).
/// An allocation that fails still drains and retries on its own
/// (`alloc_managed`'s OOM recovery).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_gpu_drain_cache() {
    // Called once per training step, so this is the natural reporting interval.
    crate::host_profile::report_and_reset("step");
    // P5 item 19: while cuda-graph capture is armed, the per-step transient
    // drain would churn every transient address (no region could ever
    // digest-stabilize) AND physically unmap memory that already-captured
    // graphs reference — skip it. OOM recovery still drains via pool_drain,
    // which taints any active region first.
    if crate::cuda::graph_capture::cuda_graphs_armed() {
        return;
    }
    // NSL_SKIP_GPU_DRAIN=1: never release at a step boundary, even a bloated
    // pool (allocation failures still drain). Read once: this runs per step.
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let skip = *SKIP.get_or_init(|| std::env::var("NSL_SKIP_GPU_DRAIN").ok().as_deref() == Some("1"));
    #[cfg(not(feature = "cuda"))]
    let _ = skip;
    #[cfg(feature = "cuda")]
    if !skip {
        // No context: nothing was ever allocated, so there is nothing to keep
        // or release (and this must not force CUDA up on a CPU run).
        let Some(a) = crate::cuda::caching_allocator::allocator_if_initialized() else {
            return;
        };
        // The decision is a few loads under the allocator lock. Only a drain
        // needs the device quiet, and `cuMemFree` synchronizes it anyway; the
        // explicit sync keeps that ordering independent of driver behaviour.
        let mut alloc = a.lock().unwrap();
        if alloc.would_drain() {
            drop(alloc);
            unsafe { cudarc::driver::sys::cuCtxSynchronize(); }
            alloc = a.lock().unwrap();
        }
        if let Some(freed) = alloc.drain_if_bloated() {
            drop(alloc);
            crate::nsl_log!(INFO, "gpu-drain",
                "[gpu-drain] the pool held more than the step needed: released {}MB to the driver",
                freed / (1024 * 1024));
        }
    }
}

/// Global counter for live GPU tensor allocations (debug only).
static GPU_TENSOR_LIVE: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
static GPU_TENSOR_BYTES: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// Track a GPU tensor creation.
pub(crate) fn debug_track_gpu_alloc(bytes: usize) {
    GPU_TENSOR_LIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    GPU_TENSOR_BYTES.fetch_add(bytes as i64, std::sync::atomic::Ordering::Relaxed);
}

/// Track a GPU tensor free.
pub(crate) fn debug_track_gpu_free(bytes: usize) {
    GPU_TENSOR_LIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    GPU_TENSOR_BYTES.fetch_sub(bytes as i64, std::sync::atomic::Ordering::Relaxed);
}

/// Debug: print GPU allocated block summary grouped by context.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_debug_gpu_alloc_summary(step: i64) {
    let all = std::env::var("NSL_DEBUG_MEM_ALL").ok().as_deref() == Some("1");
    if !all && step > 2 { return; } // default: only first 3 steps
    #[cfg(feature = "cuda")]
    {
        // Non-forcing, and the header still prints with an empty list —
        // what the old process-wide allocator printed before any
        // allocation.
        let summary = crate::cuda::caching_allocator::allocator_if_initialized()
            .map(|a| a.lock().unwrap().allocated_block_summary())
            .unwrap_or_default();
        crate::nsl_log!(INFO, "gpu-alloc-summary", "[gpu-alloc-summary] step={} live blocks:", step);
        for (ctx, count, bytes) in &summary {
            if *bytes > 1024 {
                crate::nsl_log!(INFO, "tensor", "  {} — {} blocks, {}KB", ctx, count, bytes / 1024);
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = step; }
}

/// Debug: print GPU memory usage + caching allocator stats.
///
/// Item 17: when `NSL_EVENTS` is set, every call also appends a
/// `gpu_mem_step` event — for EVERY step, not just the stderr-throttled
/// first five — with EXACT bytes (the stderr line rounds to MB, which is
/// useless for byte-level regression pins). Both renderings come from one
/// snapshot taken under one allocator-lock window, so they cannot disagree.
/// The generated step code calls this twice per step (start of step, after
/// cleanup); the event stream's `seq` field keeps the two ordered.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_debug_gpu_mem(step: i64) {
    let all = std::env::var("NSL_DEBUG_MEM_ALL").ok().as_deref() == Some("1");
    let stderr_on = all || step <= 5;
    let events_on = crate::events::enabled();
    // The events-ONLY path (step > 5, no NSL_DEBUG_MEM_ALL) is new code and
    // must not force-initialize CUDA: `state()`'s lazy init asserts on cuInit
    // failure, which would abort a pure-CPU run of a cuda-featured binary on
    // a GPU-less machine from inside an instrumentation path (the exact
    // hazard `context_initialized`'s doc comment names). The stderr path
    // keeps its historical behaviour untouched.
    #[cfg(feature = "cuda")]
    let events_only_ok = crate::cuda::inner::context_initialized();
    #[cfg(not(feature = "cuda"))]
    let events_only_ok = false;
    if !(stderr_on || (events_on && events_only_ok)) { return; }
    #[cfg(feature = "cuda")]
    {
        unsafe {
            crate::cuda::inner::ensure_context();
            let mut free: usize = 0;
            let mut total: usize = 0;
            cudarc::driver::sys::cuMemGetInfo_v2(&mut free, &mut total);
            let used_mb = (total - free) / (1024 * 1024);
            // ONE snapshot window: everything both renderings need is copied
            // out under a single lock hold, then the lock drops before any IO.
            let alloc = crate::cuda::caching_allocator::allocator().lock().unwrap();
            let stats = alloc.stats();
            let (p_b, p_s, t_b, t_s) = alloc.pool_breakdown();
            let surfaces = alloc.surface_breakdown();
            let ext = alloc.external_summary();
            drop(alloc);
            let pending = crate::cuda::inner::deferred_free_pending();

            if events_on {
                let mut surf = serde_json::Map::new();
                for (name, cur, peak) in &surfaces {
                    surf.insert(
                        name.to_string(),
                        serde_json::json!({ "current": cur, "peak": peak }),
                    );
                }
                crate::events::emit(
                    "gpu_mem_step",
                    Some(step),
                    &[
                        ("driver_used_bytes", crate::events::u((total - free) as u64)),
                        ("driver_free_bytes", crate::events::u(free as u64)),
                        ("driver_total_bytes", crate::events::u(total as u64)),
                        ("allocated_bytes", crate::events::u(stats.allocated_bytes as u64)),
                        ("reserved_bytes", crate::events::u(stats.reserved_bytes as u64)),
                        ("live_blocks", crate::events::u(stats.num_allocs as u64)),
                        ("persistent_blocks", crate::events::u(stats.num_allocs_persistent as u64)),
                        ("drv_allocs", crate::events::u(stats.num_driver_allocs as u64)),
                        ("drv_frees", crate::events::u(stats.num_driver_frees as u64)),
                        ("persistent_pool_bytes", crate::events::u(p_b as u64)),
                        ("persistent_pool_segs", crate::events::u(p_s as u64)),
                        ("transient_pool_bytes", crate::events::u(t_b as u64)),
                        ("transient_pool_segs", crate::events::u(t_s as u64)),
                        ("free_blocks", crate::events::u(stats.num_free_blocks as u64)),
                        ("cache_hits", crate::events::u(stats.num_cache_hits as u64)),
                        ("cache_misses", crate::events::u(stats.num_cache_misses as u64)),
                        ("splits", crate::events::u(stats.num_splits as u64)),
                        ("coalesces", crate::events::u(stats.num_coalesces as u64)),
                        ("surfaces", serde_json::Value::Object(surf)),
                        ("external_async_bytes", crate::events::u(ext.async_bytes as u64)),
                        ("external_direct_bytes", crate::events::u(ext.direct_bytes as u64)),
                        ("external_persistent_bytes", crate::events::u(ext.persistent_bytes as u64)),
                        ("external_count", crate::events::u(ext.total_count as u64)),
                        ("deferred_free_pending", crate::events::u(pending as u64)),
                    ],
                );
            }

            if !stderr_on {
                return;
            }
            let mb = |b: usize| b / (1024 * 1024);
            crate::nsl_log!(INFO, "gpu-mem", 
                "[gpu-mem] step={} driver={}MB alloc={}MB reserved={}MB live_blocks={} persistent_blocks={} drv_allocs={} drv_frees={}",
                step, used_mb,
                mb(stats.allocated_bytes),
                mb(stats.reserved_bytes),
                stats.num_allocs, stats.num_allocs_persistent,
                stats.num_driver_allocs, stats.num_driver_frees,
            );
            crate::nsl_log!(INFO, "gpu-mem", 
                "[gpu-mem]    persistent={}MB ({} segs)  transient={}MB ({} segs)  free_blocks={} hits={} misses={} splits={} coalesces={}",
                mb(p_b), p_s, mb(t_b), t_s,
                stats.num_free_blocks,
                stats.num_cache_hits, stats.num_cache_misses,
                stats.num_splits, stats.num_coalesces,
            );
            // P0.1: per-surface attribution (current/peak). Zero-only
            // surfaces are elided to keep the line readable.
            let mut surface_line = String::from("[gpu-mem]    surfaces:");
            for (name, cur, peak) in &surfaces {
                if *cur > 0 || *peak > 0 {
                    surface_line.push_str(&format!(
                        " {}={}MB(peak {}MB)",
                        name,
                        cur / (1024 * 1024),
                        peak / (1024 * 1024),
                    ));
                }
            }
            crate::nsl_log!(INFO, "tensor", "{}", surface_line);
            // A1: external (non-pooled) allocation breakdown — async /
            // direct-device. Only when any exist.
            if ext.total_count > 0 {
                crate::nsl_log!(INFO, "gpu-mem", 
                    "[gpu-mem]    external: async={}MB direct={}MB persistent={}MB \
                     ({} allocs)",
                    ext.async_bytes / (1024 * 1024),
                    ext.direct_bytes / (1024 * 1024),
                    ext.persistent_bytes / (1024 * 1024),
                    ext.total_count,
                );
            }
            // p3-remainder: raw `alloc_device` buffers (CSHA backward saves) freed via the stream-ordered deferred path
            // are physically resident until their completion event fires and a
            // drain runs. Surface the count so the report distinguishes this
            // transient hold-over from a genuine leak.
            if pending > 0 {
                crate::nsl_log!(INFO, "gpu-mem", "[gpu-mem]    deferred-free pending: {} buffer(s)", pending);
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = step; }
}

/// P0.1: the surface-tag FFI is a pure thread-local set/get — no driver
/// calls — so this is safe on any machine that compiles the cuda feature.
#[cfg(all(test, feature = "cuda"))]
mod alloc_surface_ffi_tests {
    #[test]
    fn surface_ffi_roundtrip_and_unknown_maps_to_other() {
        for tag in 0u8..8 {
            super::nsl_gpu_set_alloc_surface(tag);
            assert_eq!(super::nsl_gpu_get_alloc_surface(), tag);
        }
        // Unknown wire values decode to Other (0), never panic.
        super::nsl_gpu_set_alloc_surface(200);
        assert_eq!(super::nsl_gpu_get_alloc_surface(), 0);
        super::nsl_gpu_set_alloc_surface(0);
    }

    /// A1: the numeric getters return sane values without panicking (they lock
    /// the global allocator and read — safe with no GPU present).
    #[test]
    fn allocator_numeric_getters() {
        // Getters are non-negative and never panic (empty global allocator).
        assert!(super::nsl_gpu_peak_allocated_bytes() >= 0);
        assert!(super::nsl_gpu_cumulative_alloc_count() >= 0);
        assert!(super::nsl_gpu_surface_peak_bytes(1) >= 0);
        assert!(super::nsl_gpu_surface_at_peak_bytes(1) >= 0);
    }
}

#[cfg(test)]
mod offload_envelope_tests {
    use super::*;

    /// Helper: create a 1-D f64 tensor (CPU, dtype=0, contiguous, refcount=1).
    fn make_tensor_f64(data: &[f64]) -> i64 {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, data.len() as i64);
        let ptr = crate::tensor::creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in data.iter().enumerate() {
            unsafe { *t.data_f64().add(i) = *v };
        }
        ptr
    }

    /// P0.2: without an eligible async fast path (CPU tensors here), the
    /// consuming copy falls back to `copy_data` + an INLINE free of src.
    #[test]
    fn copy_data_async_cpu_fallback_copies_and_consumes() {
        let src = make_tensor_f64(&[1.0, 2.0, 3.0]);
        let dst = make_tensor_f64(&[0.0, 0.0, 0.0]);
        // rc 2 so the consuming free is observable, not destructive.
        nsl_tensor_retain(src);
        nsl_tensor_copy_data_async(dst, src);
        let rc = NslTensor::from_ptr(src).refcount.load(Ordering::SeqCst);
        assert_eq!(rc, 1, "sync fallback must free src inline (consuming contract)");
        let d = NslTensor::from_ptr(dst);
        let got: Vec<f64> = (0..3).map(|i| unsafe { *d.data_f64().add(i) }).collect();
        assert_eq!(got, vec![1.0, 2.0, 3.0], "payload must be copied");
        nsl_tensor_free(src);
        nsl_tensor_free(dst);
    }

    /// P0.2: draining with nothing enqueued must be a cheap no-op — and
    /// must NOT force-initialize CUDA (safe on GPU-less machines).
    #[test]
    fn offload_drain_is_a_noop_when_nothing_enqueued() {
        nsl_offload_drain();
        nsl_offload_drain(); // idempotent
    }
}

#[cfg(test)]
mod epilog_counter_tests {
    use super::*;

    /// A value of unknown type may be an integer: the guarded free leaves one
    /// alone where nothing is mapped, or where a page is only reserved.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_integer_is_not_read() {
        // SAFETY: a private mapping of our own, never read.
        unsafe {
            let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
            let reserved = libc::mmap(
                std::ptr::null_mut(),
                page,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            );
            assert_ne!(reserved, libc::MAP_FAILED);
            nsl_tensor_free_if_valid(reserved as i64);
            assert_eq!(libc::munmap(reserved, page), 0);
            nsl_tensor_free_if_valid(reserved as i64);
        }
        nsl_tensor_free_if_valid(100_000_000);
        nsl_tensor_free_if_valid(i64::MAX - 7);
        nsl_tensor_free_if_valid(-8);
    }

    /// Helper: create a 1-D f64 tensor (CPU, dtype=0, contiguous, refcount=1).
    fn make_tensor_f64(data: &[f64]) -> i64 {
        let shape_list = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape_list, data.len() as i64);
        let ptr = crate::tensor::creation::tensor_from_shape_list_f64(shape_list, 0.0);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in data.iter().enumerate() {
            unsafe { *t.data_f64().add(i) = *v };
        }
        ptr
    }

    #[test]
    fn counter_starts_at_zero_after_reset() {
        nsl_debug_epilog_free_reset();
        assert_eq!(nsl_debug_epilog_free_count(), 0);
    }

    #[test]
    fn counter_increments_on_valid_free() {
        nsl_debug_epilog_free_reset();
        let t = make_tensor_f64(&[1.0, 2.0, 3.0]);
        nsl_tensor_free_if_valid(t);
        assert_eq!(nsl_debug_epilog_free_count(), 1);
    }

    #[test]
    fn counter_unchanged_on_null_ptr() {
        nsl_debug_epilog_free_reset();
        nsl_tensor_free_if_valid(0);
        assert_eq!(nsl_debug_epilog_free_count(), 0);
    }
}

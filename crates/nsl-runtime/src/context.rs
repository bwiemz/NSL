//! Explicit execution contexts for runtime autodiff, training steps, and devices.
//!
//! Replaces the 6 `MIGRATE` thread-locals (`TAPE`, `ACTIVE`, `TENSOR_SCOPE`,
//! `TRAINING_MODE`, `INPLACE_SUPPRESS_DEPTH`, `PACKING_METADATA`) with explicit
//! `GradCtx`, `TrainStepCtx`, and `DeviceCtx` structures. External callers can
//! pass or enter explicit contexts directly (`GradCtx::new().enter()`), while
//! C-ABI runtime shims resolve the current OS thread's active slot without any
//! `thread_local!` globals.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::{OnceLock, RwLock};
use std::thread::ThreadId;

use crate::autodiff::Tape;
use crate::train_params::TrainParams;

/// Explicit gradient-recording and training-mode context.
pub struct GradCtx {
    pub(crate) tape: RefCell<Tape>,
    pub(crate) training_mode: Cell<bool>,
    pub(crate) inplace_suppress_depth: Cell<u32>,
}

impl GradCtx {
    pub fn new() -> Self {
        Self {
            tape: RefCell::new(Tape::new()),
            training_mode: Cell::new(false),
            inplace_suppress_depth: Cell::new(0),
        }
    }

    pub fn current() -> &'static GradCtx {
        &RuntimeSlot::current().grad
    }

    pub fn is_recording(&self) -> bool {
        let tape = self.tape.borrow();
        tape.recording && tape.pause_depth == 0
    }

    pub fn is_training(&self) -> bool {
        self.training_mode.get()
    }

    pub fn set_training(&self, mode: bool) {
        self.training_mode.set(mode);
    }

    pub fn inplace_suppressed(&self) -> bool {
        self.inplace_suppress_depth.get() > 0
    }

    pub fn set_inplace_suppressed(&self, on: bool) {
        let d = self.inplace_suppress_depth.get();
        self.inplace_suppress_depth
            .set(if on { d + 1 } else { d.saturating_sub(1) });
    }
}

impl Default for GradCtx {
    fn default() -> Self {
        Self::new()
    }
}

/// Explicit per-training-step context owning active parameter trackers and
/// sequence-packing device metadata (`segment_ids_ptr`, `doc_starts_ptr`).
pub struct TrainStepCtx {
    pub(crate) active: RefCell<Vec<*mut TrainParams>>,
    pub(crate) packing_metadata: Cell<(i64, i64)>,
}

impl TrainStepCtx {
    pub fn new() -> Self {
        Self {
            active: RefCell::new(Vec::new()),
            packing_metadata: Cell::new((0, 0)),
        }
    }

    pub fn current() -> &'static TrainStepCtx {
        &RuntimeSlot::current().train
    }

    pub fn set_packing(&self, segment_ids_ptr: i64, doc_starts_ptr: i64) {
        self.packing_metadata.set((segment_ids_ptr, doc_starts_ptr));
    }

    pub fn packing_segment_ids(&self) -> i64 {
        self.packing_metadata.get().0
    }

    pub fn packing_doc_starts(&self) -> i64 {
        self.packing_metadata.get().1
    }
}

impl Default for TrainStepCtx {
    fn default() -> Self {
        Self::new()
    }
}

/// Explicit device execution context.
pub struct DeviceCtx {
    pub device_id: Cell<i32>,
    pub stream_id: Cell<u64>,
}

impl DeviceCtx {
    pub fn new(device_id: i32) -> Self {
        Self {
            device_id: Cell::new(device_id),
            stream_id: Cell::new(0),
        }
    }

    pub fn current() -> &'static DeviceCtx {
        &RuntimeSlot::current().device
    }

    pub fn set_device(&self, device_id: i32) {
        self.device_id.set(device_id);
    }
}

impl Default for DeviceCtx {
    fn default() -> Self {
        Self::new(-1)
    }
}

/// Combined per-OS-thread runtime slot holding explicit `GradCtx`, `TrainStepCtx`,
/// and `DeviceCtx`. Allocated at most once per thread ID via a lock-free-fast
/// read-mostly registry.
pub struct RuntimeSlot {
    pub grad: GradCtx,
    pub train: TrainStepCtx,
    pub device: DeviceCtx,
    pub epoch: AtomicU64,
    pub error_tag: Cell<i64>,
    pub error_msg: Cell<i64>,
    pub error_val: Cell<i64>,
}

impl RuntimeSlot {
    fn new() -> Self {
        Self {
            grad: GradCtx::new(),
            train: TrainStepCtx::new(),
            device: DeviceCtx::default(),
            epoch: AtomicU64::new(0),
            error_tag: Cell::new(0),
            error_msg: Cell::new(0),
            error_val: Cell::new(0),
        }
    }

    pub fn current() -> &'static RuntimeSlot {
        let tid = std::thread::current().id();
        let registry = SLOT_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
        {
            let guard = registry.read().unwrap_or_else(|e| e.into_inner());
            if let Some(&addr) = guard.get(&tid) {
                // SAFETY: each entry is only accessed by the OS thread matching `tid`
                // and points to a leaked `Box::leak(Box::new(RuntimeSlot))` with `'static` lifetime.
                return unsafe { &*(addr.0 as *const RuntimeSlot) };
            }
        }
        let mut guard = registry.write().unwrap_or_else(|e| e.into_inner());
        let addr = *guard.entry(tid).or_insert_with(|| {
            let ptr = Box::into_raw(Box::new(RuntimeSlot::new()));
            SlotAddr(ptr as usize)
        });
        unsafe { &*(addr.0 as *const RuntimeSlot) }
    }
}

#[derive(Clone, Copy)]
struct SlotAddr(usize);

static SLOT_REGISTRY: OnceLock<RwLock<HashMap<ThreadId, SlotAddr>>> = OnceLock::new();

/// Borrow the current thread's `GradCtx` tape immutably.
#[inline]
pub(crate) fn with_tape<R>(f: impl FnOnce(&Tape) -> R) -> R {
    let tape = GradCtx::current().tape.borrow();
    f(&tape)
}

/// Borrow the current thread's `GradCtx` tape mutably.
#[inline]
pub(crate) fn with_tape_mut<R>(f: impl FnOnce(&mut Tape) -> R) -> R {
    let mut tape = GradCtx::current().tape.borrow_mut();
    f(&mut tape)
}

/// Borrow the current thread's active `TrainStepCtx` parameter trackers immutably.
#[inline]
pub(crate) fn with_active_train_params<R>(f: impl FnOnce(&Vec<*mut TrainParams>) -> R) -> R {
    let active = TrainStepCtx::current().active.borrow();
    f(&active)
}

/// Borrow the current thread's active `TrainStepCtx` parameter trackers mutably.
#[inline]
pub(crate) fn with_active_train_params_mut<R>(
    f: impl FnOnce(&mut Vec<*mut TrainParams>) -> R,
) -> R {
    let mut active = TrainStepCtx::current().active.borrow_mut();
    f(&mut active)
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_error_set(tag: i64, msg: i64, val: i64) {
    let slot = RuntimeSlot::current();
    slot.error_tag.set(tag);
    slot.error_msg.set(msg);
    slot.error_val.set(val);
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_error_has() -> i8 {
    let slot = RuntimeSlot::current();
    if slot.error_tag.get() != 0 || slot.error_val.get() != 0 {
        1
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_error_tag() -> i64 {
    RuntimeSlot::current().error_tag.get()
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_error_take() -> i64 {
    let slot = RuntimeSlot::current();
    let val = slot.error_val.get();
    slot.error_tag.set(0);
    slot.error_msg.set(0);
    slot.error_val.set(0);
    val
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_error_abort_if_uncaught() {
    let slot = RuntimeSlot::current();
    let tag = slot.error_tag.get();
    let msg = slot.error_msg.get();
    let val = slot.error_val.get();
    if tag != 0 || val != 0 {
        slot.error_tag.set(0);
        slot.error_msg.set(0);
        slot.error_val.set(0);
        let tag_str = if tag != 0 {
            unsafe { std::ffi::CStr::from_ptr(tag as *const std::os::raw::c_char) }
                .to_str()
                .unwrap_or("Error")
        } else {
            "Error"
        };
        let msg_str = if msg != 0 {
            unsafe { std::ffi::CStr::from_ptr(msg as *const std::os::raw::c_char) }
                .to_str()
                .unwrap_or("")
        } else {
            ""
        };
        if msg_str.is_empty() {
            eprintln!("error: uncaught `{tag_str}`");
        } else {
            eprintln!("error: uncaught `{tag_str}`: {msg_str}");
        }
        std::process::exit(1);
    }
}

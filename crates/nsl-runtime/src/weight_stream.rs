//! D2b: weight layer-streaming — pointer-identity host offload for model
//! parameters.
//!
//! The CSLA layer-major schedule (`--layerwise-accum`) touches each
//! layer-grouped parameter in exactly two bracketed regions: its layer's
//! primal segment (forward, every micro-batch) and its layer's replay range
//! + per-layer update (window backward). Between those brackets the device
//! copy is dead weight — at 1B it is 4 GiB of f32 that forced the m/v
//! streaming compromise; at 7B it is 28.7 GiB and the difference between
//! possible and impossible.
//!
//! Part 2 (forward segment streaming) closes the loop: the forward is
//! lowered per CCR block segment with an upload before each layer's
//! segment and a read-only evict after its last primal read, so a streamed
//! parameter holds device memory ONLY inside its brackets for the whole
//! training loop (registration happens idempotently at step-body top;
//! teardown restores residency for `model_save`/eval). Consequence: any
//! OTHER reader of θ during training — a user callback dereferencing
//! model fields in `on_step`/`on_epoch`, a mid-training `model_save` —
//! hits an evicted tensor and crashes loudly on the null data pointer.
//!
//! Mechanism: a runtime SIDE TABLE mapping tensor pointer → pinned host
//! mirror. The `NslTensor` ABI (13 fields, `#[repr(C)]`, documented layout)
//! does NOT change, and the tensor POINTER never changes — `param_list`,
//! struct fields, the CSLA tie-guard, and every captured SSA value stay
//! valid. Eviction frees the device buffer and nulls `t.data`; upload
//! re-allocates and copies the mirror back. A read of an evicted tensor
//! dereferences/launches on a null data pointer — loud, not silent (and
//! `nsl_tensor_free` on an evicted tensor is safe: the device-free path
//! no-ops on null).
//!
//! All transfers are SYNCHRONOUS in v1 (correctness first; the async
//! overlap belongs to a follow-up with the transfer-stream/drain protocol
//! the m/v path uses).

#[cfg(feature = "cuda")]
use std::collections::HashMap;

#[cfg(feature = "experimental-cpdt")]
use crate::zero as zero_compat;
#[cfg(not(feature = "experimental-cpdt"))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod zero_compat {
    pub fn zero3_active() -> bool { false }
    pub fn zero3_register(_: i64) {}
    pub fn zero3_gather(_: i64) {}
    pub fn zero3_release(_: i64) {}
    pub fn zero3_gather_all() {}
    pub fn zero3_release_all() {}
    pub fn zero3_is_registered(_: i64) -> bool { false }
    pub fn nsl_zero3_teardown() -> i64 { 0 }
}
#[cfg(feature = "cuda")]
use std::os::raw::c_void;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

use crate::tensor::NslTensor;

#[cfg(feature = "cuda")]
struct Mirror {
    host: *mut u8,
    bytes: usize,
    /// The device pointer this param last held (0 = currently evicted). Used
    /// to count actual pointer MOVES: an upload that hands back a different
    /// device address than the param held before is concrete evidence the
    /// storage was freed and reallocated (the exact hazard the #397 view-of-θ
    /// exclusion protects a live buffered view from). A view-rooted param is
    /// never registered, so its pointer never moves.
    last_dev: i64,
    /// Item 10 (layer arenas): when this param is resident inside a shared
    /// device arena slot rather than its own `alloc_managed` buffer, the slot
    /// index (else -1). `arena_off` is its byte offset within that slot.
    /// Evicting an arena-resident param releases a reference on the slot
    /// instead of `free_managed`-ing an interior pointer (which is not a valid
    /// allocation base).
    arena_slot: i64,
    arena_off: usize,
    /// Capacity-aware residency: this parameter was admitted to stay
    /// DEVICE-RESIDENT for the whole run, so it has no host mirror
    /// (`host` is null) and its upload/evict sites are no-ops. See
    /// [`residency_admit`] for the decision. Numerically identical to
    /// streaming — a host round trip is an exact copy — and strictly
    /// better for pointer stability (a pinned param's device address
    /// never moves, so `WS_PTR_MOVES` stays 0 for it).
    pinned: bool,
}
// Raw pointers in the table are only touched under the lock on the
// (single-threaded) training path.
#[cfg(feature = "cuda")]
unsafe impl Send for Mirror {}

#[cfg(feature = "cuda")]
static MIRRORS: Mutex<Option<HashMap<i64, Mirror>>> = Mutex::new(None);

/// Anti-vacuity counters for the gates (uploads / evictions performed).
/// WS_EVICTS_WB counts the writeback subset separately: the total evict
/// count alone cannot distinguish the post-update writeback evict from a
/// read-only one absorbed by the idempotent step-top register belt (review
/// D2b-2-5) — dropping the writeback leg would leave totals unchanged but
/// silently train on stale mirrors after the first window.
/// Capacity-aware residency (the 1B residency work): parameters admitted to
/// stay device-resident, and their total bytes. `WS_PINNED == WS_REGISTERED`
/// means NOTHING streamed and the run pays zero weight PCIe; 0 means the
/// device had no headroom and behavior is exactly the pre-existing streaming
/// stack. Both are reported on the teardown line so a run's residency
/// posture is visible without a profiler.
pub static WS_PINNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WS_PINNED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bytes of streamed (host-mirrored) parameter storage — the per-step H2D
/// bill this policy exists to remove.
pub static WS_STREAMED_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static WS_UPLOADS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WS_EVICTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WS_EVICTS_WB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Distinct parameters that entered the streaming table (were evicted at least
/// once → their original device storage was freed). A view-rooted param that
/// the #397 exclusion keeps resident is NEVER registered, so it never appears
/// here — this is the per-param pointer-STABILITY signal the view gate asserts.
pub static WS_REGISTERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Uploads that returned a device address DIFFERENT from the one the param
/// last held — concrete "the pointer moved" evidence for streamed params.
pub static WS_PTR_MOVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Item 10 (layer arenas): contiguous-layer-pack transfers. Each
/// `upload_pack` / `evict_pack` is ONE HtoD / DtoH covering a whole layer's
/// params, so these stay far below the param-granular `WS_UPLOADS`/`WS_EVICTS`
/// (which still count per-param) — the compile-time-verified batching win.
pub static WS_PACK_UPLOADS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WS_PACK_EVICTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Item 11: pack uploads issued ASYNCHRONOUSLY as prefetches (a subset of
/// `WS_PACK_UPLOADS`) — the overlap evidence the double-buffer gate asserts.
pub static WS_PREFETCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Item 11 (writeback half): pack evicts whose DtoH was issued ASYNCHRONOUSLY
/// on the transfer stream (a subset of `WS_PACK_EVICTS`) — the overlap
/// evidence the async-writeback gate asserts.
pub static WS_ASYNC_WB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Milestone B: actual PCIe TRAFFIC bytes moved by the weight-streaming
/// stack, split by direction. Distinct from `WS_STREAMED_BYTES` (which
/// counts streamed parameter STORAGE once at registration): these count
/// every HtoD/DtoH the stack issues — per-param uploads, pack staging
/// copies, prefetches, writebacks, and the registration evict. The global
/// `host_profile` H2D/D2H atomics fold ALL sources (dataloader batches,
/// logits reads) into two numbers; this pair is what lets a gate say "the
/// residual PCIe is NOT weights" — the "no unexpected weight traffic" exit
/// criterion, as a counter instead of an inference.
pub static WS_H2D_TRAFFIC_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static WS_D2H_TRAFFIC_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// The residency plan's numeric fields, snapshotted at decision time so the
/// stat surface below can report them after train-block teardown clears the
/// live plan (same hazard the `RESIDENCY_LAST` string snapshot exists for,
/// solved numerically for gates/programs instead of humans). u64::MAX in
/// `WS_PLAN_TOTAL` means "no decision has run".
pub static WS_PLAN_FREE_AT_DECISION: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static WS_PLAN_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);
pub static WS_PLAN_RESERVE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static WS_PLAN_MUST_FREE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Count PCIe bytes the streaming stack moves. Every copy site in this file
/// calls one of these next to the transfer — the cfg(test) drift gate in
/// `host_profile.rs` plays the analogous role for the global counters.
#[cfg(feature = "cuda")]
fn note_ws_h2d(bytes: usize) {
    WS_H2D_TRAFFIC_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(feature = "cuda")]
fn note_ws_d2h(bytes: usize) {
    WS_D2H_TRAFFIC_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_upload_count() -> i64 {
    WS_UPLOADS.load(std::sync::atomic::Ordering::Relaxed) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_registered_count() -> i64 {
    WS_REGISTERED.load(std::sync::atomic::Ordering::Relaxed) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_ptr_moves() -> i64 {
    WS_PTR_MOVES.load(std::sync::atomic::Ordering::Relaxed) as i64
}

/// One stat surface for gates and NSL programs (`weight_stream_stat(kind)`
/// builtin — the `fused_lce_launch_count(kind)` pattern). Kinds:
/// 0 = H2D traffic bytes moved by the streaming stack this run,
/// 1 = D2H traffic bytes,
/// 2 = pinned param count, 3 = pinned bytes, 4 = streamed storage bytes,
/// 5 = residency plan reserve bytes, 6 = plan must_free bytes,
/// 7 = plan free-at-decision bytes, 8 = total device VRAM bytes (LIVE
/// `cuMemGetInfo`, not the plan — valid even when the policy never ran,
/// e.g. under bf16-sr whose registration bypasses it),
/// 9 = registered param count.
/// Kinds 5-7 return -1 until the residency decision has run (they read the
/// decision-time snapshot, so they stay valid after teardown clears the live
/// plan). Unknown kinds return -1 rather than aborting: a probe must never
/// kill a training run.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_stat(kind: i64) -> i64 {
    use std::sync::atomic::Ordering::Relaxed;
    let decided = WS_PLAN_TOTAL.load(Relaxed) != u64::MAX;
    match kind {
        0 => WS_H2D_TRAFFIC_BYTES.load(Relaxed) as i64,
        1 => WS_D2H_TRAFFIC_BYTES.load(Relaxed) as i64,
        2 => WS_PINNED.load(Relaxed) as i64,
        3 => WS_PINNED_BYTES.load(Relaxed) as i64,
        4 => WS_STREAMED_BYTES.load(Relaxed) as i64,
        5 if decided => WS_PLAN_RESERVE.load(Relaxed) as i64,
        6 if decided => WS_PLAN_MUST_FREE.load(Relaxed) as i64,
        7 if decided => WS_PLAN_FREE_AT_DECISION.load(Relaxed) as i64,
        8 => live_total_vram(),
        9 => WS_REGISTERED.load(Relaxed) as i64,
        _ => -1,
    }
}

/// Kind 8's source: the device's total VRAM, queried live. The plan
/// snapshot was the wrong authority here — under `--param-dtype bf16-sr`
/// the registration redirect means the plan never runs, and the margin
/// arithmetic every capacity gate wants (total − peak) has nothing to do
/// with whether the residency policy decided anything.
#[cfg(feature = "cuda")]
fn live_total_vram() -> i64 {
    crate::cuda::inner::ensure_context();
    let (_free, total) = crate::cuda::inner::query_vram();
    total as i64
}
#[cfg(not(feature = "cuda"))]
fn live_total_vram() -> i64 {
    -1
}

/// Capacity-aware residency decision, computed ONCE at the first
/// registration and then consulted per parameter.
///
/// The modeling point that makes this simple: at registration time every
/// parameter is ALREADY device-resident (the train setup allocated θ and the
/// optimizer moments before the streaming belt runs). Streaming does not
/// *acquire* memory — it *frees* θ's device storage and buys it back over
/// PCIe every step. So the question is not "can I afford to keep this
/// resident" but "how many bytes must I give up so the activation working
/// set still fits".
///
/// `must_free = reserve.saturating_sub(free_at_first_registration)`. Params
/// stream (in registration order) until that debt is paid; every remaining
/// param is pinned resident. On a device with headroom the debt is zero and
/// nothing streams; on a device without it, the behavior is byte-for-byte
/// the pre-existing streaming stack.
///
/// `reserve` defaults to 50% of TOTAL VRAM — deliberately generous, because
/// the activation peak is not modeled here and being wrong costs an OOM.
/// It reproduces both known data points: on this 32 GiB card 1B@2048 pins
/// everything (measured free ≈ 19 GiB > 16 GiB reserve), and on the 16 GiB
/// card the fixture headers describe (free ≈ 3 GiB < 8 GiB reserve) the debt
/// exceeds all of θ, so everything streams exactly as before.
#[cfg(feature = "cuda")]
struct ResidencyPlan {
    /// Bytes of θ that must be surrendered to the host before pinning starts.
    must_free: usize,
    /// Bytes surrendered so far.
    freed: usize,
    reserve: usize,
    free_at_decision: usize,
    total_vram: usize,
}

#[cfg(feature = "cuda")]
static RESIDENCY: std::sync::Mutex<Option<ResidencyPlan>> = std::sync::Mutex::new(None);

/// `NSL_WS_RESIDENT=0` restores unconditional streaming (the pre-policy
/// behavior) for A/B measurement and as an escape hatch.
#[cfg(feature = "cuda")]
fn residency_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NSL_WS_RESIDENT").ok().as_deref() != Some("0"))
}

/// Decide whether this parameter stays resident. Returns true to PIN.
#[cfg(feature = "cuda")]
fn residency_admit(bytes: usize) -> bool {
    if !residency_enabled() {
        return false;
    }
    let mut guard = RESIDENCY.lock().unwrap();
    let plan = guard.get_or_insert_with(|| {
        let (free, total) = crate::cuda::inner::query_vram();
        let reserve = std::env::var("NSL_WS_RESIDENT_RESERVE_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mib| mib * 1024 * 1024)
            .unwrap_or(total / 2);
        let plan = ResidencyPlan {
            must_free: reserve.saturating_sub(free),
            freed: 0,
            reserve,
            free_at_decision: free,
            total_vram: total,
        };
        // Numeric snapshot for `nsl_weight_stream_stat` — survives the
        // per-train-block plan reset the same way RESIDENCY_LAST does.
        use std::sync::atomic::Ordering::Relaxed;
        WS_PLAN_RESERVE.store(plan.reserve as u64, Relaxed);
        WS_PLAN_MUST_FREE.store(plan.must_free as u64, Relaxed);
        WS_PLAN_FREE_AT_DECISION.store(plan.free_at_decision as u64, Relaxed);
        WS_PLAN_TOTAL.store(plan.total_vram as u64, Relaxed);
        plan
    });
    if plan.freed < plan.must_free {
        plan.freed += bytes;
        return false; // stream this one: the debt is not yet paid
    }
    true
}

/// The last decided plan's posture, SNAPSHOTTED as text before the plan is
/// cleared. The posture line is printed at `atexit`, which always runs after
/// train-block teardown clears `RESIDENCY` — reading the live plan there
/// would report an empty tail on every normal run, hiding exactly the four
/// fields that let anyone audit why the policy decided what it did.
#[cfg(feature = "cuda")]
static RESIDENCY_LAST: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Render the CURRENT plan's posture (used to take the snapshot).
#[cfg(feature = "cuda")]
fn residency_posture() -> Option<String> {
    let guard = RESIDENCY.lock().unwrap();
    let p = guard.as_ref()?;
    let mib = |b: usize| b as f64 / 1048576.0;
    Some(format!(
        "free_at_decision={:.0} MiB total={:.0} MiB reserve={:.0} MiB \
         must_free={:.0} MiB",
        mib(p.free_at_decision),
        mib(p.total_vram),
        mib(p.reserve),
        mib(p.must_free),
    ))
}

/// One-line residency posture for the teardown report. `None` when the
/// policy never ran (no registrations, or disabled). Survives the per-train-
/// block plan reset via the snapshot above.
#[cfg(feature = "cuda")]
pub fn residency_summary() -> Option<String> {
    if let Some(live) = residency_posture() {
        return Some(live);
    }
    RESIDENCY_LAST.lock().unwrap().clone()
}

/// Register a GPU-resident f32 parameter for streaming: allocate a pinned
/// host mirror, copy the current device bytes into it, free the device
/// buffer, and null `t.data` (evicted state).
///
/// Capacity-aware residency (see [`residency_admit`]): a parameter the
/// device has room for is instead PINNED — it keeps its device storage, gets
/// no host mirror, and its upload/evict sites become no-ops.
///
/// IDEMPOTENT: on an already-registered RESIDENT tensor this degenerates
/// to a writeback-free evict — the mirror is current by construction
/// (post-update evicts write back; forwards never mutate θ), so the
/// device bytes equal the mirror and a pure free suffices; on an
/// already-registered EVICTED tensor it is a no-op. Emitted at step-body
/// top every micro-batch (part 2: makes the very first forward stream)
/// and again at each window start as a belt.
///
/// Aborts loudly on CPU tensors, views, or non-owning tensors — the
/// codegen admission routes only plain owning device params here.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_register(tensor_ptr: i64) {
    if tensor_ptr == 0 {
        return;
    }
    let t = NslTensor::from_ptr(tensor_ptr);
    if t.device == 0 {
        crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: --weight-stream requires GPU placement — \
             call m.to(cuda) before the train block (param tensor {tensor_ptr} \
             is CPU-resident)"
        );
        std::process::abort();
    }
    #[cfg(feature = "cuda")]
    {
        // P3 ZeRO-3: under --zero-stage 3 the residency backend is the
        // collective broadcast, not host mirrors — the zero3 table owns all
        // bookkeeping (owner keeps data; non-owners hold nothing at rest).
        if zero_compat::zero3_active() {
            zero_compat::zero3_register(tensor_ptr);
            return;
        }
        // P4 item 17: bf16-sr authoritative mirrors own residency instead.
        if crate::sr_bf16::srbf16_active() {
            crate::sr_bf16::srbf16_register(tensor_ptr);
            return;
        }
        {
            let guard = MIRRORS.lock().unwrap();
            if guard.as_ref().is_some_and(|g| g.contains_key(&tensor_ptr)) {
                drop(guard);
                // Already registered: window-start re-evict, mirror current.
                // The admission check below runs ONLY on first registration —
                // once streaming, a param's `owns_data` legitimately flips to 0
                // while it is a non-owning view inside an arena slot (Item 10),
                // so re-checking it here would abort every step after the first.
                nsl_weight_stream_evict(tensor_ptr, 0);
                return;
            }
        }
        // First-registration admission: only plain owning non-slab GPU tensors
        // may enter the streaming table (a view/slab param would corrupt on
        // free-and-reupload — the #397 hazard).
        if t.owns_data == 0 || t.data_owner != 0 || t.slab_managed != 0 {
            crate::nsl_log!(WARN, "weight-stream", "[weight-stream] refusing to register tensor {tensor_ptr}: \
                 owns_data={} data_owner={} slab_managed={} — only plain owning \
                 non-slab GPU tensors stream",
                t.owns_data, t.data_owner, t.slab_managed
            );
            std::process::abort();
        }
        let bytes = t.data_byte_size();
        crate::cuda::inner::ensure_context();
        // Capacity-aware residency: keep this parameter on the device when
        // the card has room. No host mirror is allocated (so the run also
        // stops paying pinned HOST memory for it), the device storage is NOT
        // freed, and upload/evict below no-op on the `pinned` flag. It still
        // enters MIRRORS so `mirror_is_registered` — which the parameter-plan
        // verifier uses to confirm the declared backend actually took this
        // param — keeps answering true.
        if residency_admit(bytes) {
            let mut guard = MIRRORS.lock().unwrap();
            guard.get_or_insert_with(HashMap::new).insert(
                tensor_ptr,
                Mirror {
                    host: std::ptr::null_mut(),
                    bytes,
                    last_dev: t.data as i64,
                    arena_slot: -1,
                    arena_off: 0,
                    pinned: true,
                },
            );
            WS_REGISTERED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WS_PINNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WS_PINNED_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let host = crate::tensor::alloc_host_state_buffer(bytes);
        crate::cuda::inner::memcpy_dtoh(host as *mut c_void, t.data, bytes);
        note_ws_d2h(bytes);
        crate::cuda::inner::free_managed(t.data);
        t.data = std::ptr::null_mut();
        let mut guard = MIRRORS.lock().unwrap();
        guard.get_or_insert_with(HashMap::new).insert(
            tensor_ptr,
            Mirror {
                host,
                bytes,
                last_dev: 0,
                arena_slot: -1,
                arena_off: 0,
                pinned: false,
            },
        );
        WS_STREAMED_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        // First registration = this param's original device storage was freed
        // (its pointer is now invalid). A view-rooted param excluded by #397
        // never reaches here.
        WS_REGISTERED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(feature = "cuda"))]
    {
        crate::nsl_log!(WARN, "weight-stream", "[weight-stream] register called in a non-CUDA build");
        std::process::abort();
    }
}

/// Upload an evicted parameter's mirror back to a fresh device buffer.
/// Idempotent when already resident. Aborts on an unregistered tensor —
/// codegen must only stream registered params.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_upload(tensor_ptr: i64) {
    if tensor_ptr == 0 {
        return;
    }
    if zero_compat::zero3_active() {
        zero_compat::zero3_gather(tensor_ptr);
        return;
    }
    if crate::sr_bf16::srbf16_active() {
        crate::sr_bf16::srbf16_upload(tensor_ptr);
        return;
    }
    if tensor_ptr == 0 {
        return;
    }
    let t = NslTensor::from_ptr(tensor_ptr);
    if !t.data.is_null() {
        return; // already resident
    }
    #[cfg(feature = "cuda")]
    {
        // Item 11 (writeback half): if this param's post-update bytes are
        // still in flight to its mirror, land them before reading it.
        drain_writebacks_for_params(&[tensor_ptr]);
        let mut guard = MIRRORS.lock().unwrap();
        let Some(m) = guard.as_mut().and_then(|g| g.get_mut(&tensor_ptr)) else {
            crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: upload of unregistered tensor {tensor_ptr}"
            );
            std::process::abort();
        };
        // Reaching here with a PINNED param means its device storage was
        // freed by something other than this module — the param never left
        // the device by design and has NO host mirror, so the copy below
        // would read a null pointer and silently fill θ with garbage.
        // Refuse instead of dereferencing (deferral-must-refuse).
        if m.pinned {
            crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: pinned-resident tensor {tensor_ptr} was \
                 found evicted — its device storage was freed by something \
                 outside the residency backend, and it has no host mirror to \
                 restore from"
            );
            std::process::abort();
        }
        crate::cuda::inner::ensure_context();
        let dev = crate::cuda::inner::alloc_managed(m.bytes);
        crate::cuda::inner::memcpy_htod(dev, m.host as *const c_void, m.bytes);
        note_ws_h2d(m.bytes);
        t.data = dev;
        // This is a plain OWNED buffer (not an arena view): restore owns_data
        // so a param that was last arena-resident (owns_data=0) is a
        // well-formed owned tensor again — the mirror-buffer flag must always
        // match reality (review Item-10 finding C).
        t.owns_data = 1;
        // Pointer-move accounting: a fresh allocation at a different address
        // than the param last held is concrete evidence the storage moved.
        let dev_i = dev as i64;
        if m.last_dev != 0 && m.last_dev != dev_i {
            WS_PTR_MOVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        m.last_dev = dev_i;
        WS_UPLOADS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(feature = "cuda"))]
    {
        crate::nsl_log!(WARN, "weight-stream", "[weight-stream] upload called in a non-CUDA build");
        std::process::abort();
    }
}

/// Evict a resident parameter: optionally write the device bytes back to
/// the mirror (θ after its per-layer update; forward-side evictions are
/// read-only and skip it), free the device buffer, null `t.data`.
/// Idempotent when already evicted.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_evict(tensor_ptr: i64, writeback: i64) {
    if tensor_ptr == 0 {
        return;
    }
    if zero_compat::zero3_active() {
        // ZeRO-3 has no mirror: writeback is meaningless (the owner's
        // replica IS the source of truth); non-owners just free.
        let _ = writeback;
        zero_compat::zero3_release(tensor_ptr);
        return;
    }
    if crate::sr_bf16::srbf16_active() {
        // bf16-sr: writeback is meaningless — the fused SR step already
        // persisted the update into the bf16 mirror; just free the view.
        let _ = writeback;
        crate::sr_bf16::srbf16_evict(tensor_ptr);
        return;
    }
    if tensor_ptr == 0 {
        return;
    }
    let t = NslTensor::from_ptr(tensor_ptr);
    if t.data.is_null() {
        return; // already evicted
    }
    #[cfg(feature = "cuda")]
    {
        let mut guard = MIRRORS.lock().unwrap();
        let Some(m) = guard.as_mut().and_then(|g| g.get_mut(&tensor_ptr)) else {
            // No call site legitimately evicts an unregistered tensor —
            // a silent pass here would mask a codegen slip (review D2b-6).
            crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: evict of unregistered tensor {tensor_ptr}"
            );
            std::process::abort();
        };
        // Pinned resident: nothing to write back (there is no mirror) and
        // nothing to free — this param never left the device. Returning
        // here is what makes the emitted per-slice evict sites free.
        if m.pinned {
            return;
        }
        crate::cuda::inner::ensure_context();
        if writeback != 0 {
            // Reading the arena INTERIOR pointer for a DtoH is valid; only
            // FREEING an interior pointer would be illegal.
            crate::cuda::inner::memcpy_dtoh(m.host as *mut c_void, t.data, m.bytes);
            note_ws_d2h(m.bytes);
        }
        if m.arena_slot >= 0 {
            // Item 10: arena-resident — release a reference on the shared slot
            // rather than free_managed-ing an interior pointer. The slot's
            // device/host buffers are pooled for reuse, not freed here.
            let slot = m.arena_slot as usize;
            m.arena_slot = -1;
            arena_release_ref(slot, writeback != 0);
        } else {
            crate::cuda::inner::free_managed(t.data);
        }
        t.data = std::ptr::null_mut();
        WS_EVICTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if writeback != 0 {
            WS_EVICTS_WB.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = writeback;
        crate::nsl_log!(WARN, "weight-stream", "[weight-stream] evict called in a non-CUDA build");
        std::process::abort();
    }
}

/// Restore every registered, currently-evicted parameter to device
/// residency WITHOUT dropping the table. Part 1 emitted this after the
/// window's epilogue updates (window-scoped cycle); part 2's segment-
/// streamed forward re-uploads per layer instead, so codegen no longer
/// emits it — kept as a runtime API for tooling and as the documented
/// "make everything resident now" escape hatch.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_upload_all() {
    if zero_compat::zero3_active() {
        zero_compat::zero3_gather_all();
        return;
    }
    if crate::sr_bf16::srbf16_active() {
        crate::sr_bf16::srbf16_upload_all();
        return;
    }
    upload_all_mirrors();
}

fn upload_all_mirrors() {
    #[cfg(feature = "cuda")]
    {
        let keys: Vec<i64> = {
            let guard = MIRRORS.lock().unwrap();
            guard
                .as_ref()
                .map(|g| g.keys().copied().collect())
                .unwrap_or_default()
        };
        for ptr in keys {
            nsl_weight_stream_upload(ptr);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────
// Item 10 — layer arenas: stable device staging slots + contiguous layer-pack
// transfers. Instead of one `alloc_managed`/`memcpy` per parameter (hundreds
// per step), a whole layer's params are staged into one contiguous PINNED
// host buffer and moved with ONE HtoD into a reused device slot; each param's
// `t.data` then points at its offset inside the slot (a non-owning view). This
// cuts CUDA calls, lands one large PCIe transaction, keeps device addresses
// stable across steps (CUDA-Graph-friendly), and bounds fragmentation. The
// host mirror (from `register`) stays the source of truth, so registration and
// teardown are shared with the per-param path — only residency changes.
// ─────────────────────────────────────────────────────────────────────────

/// One reusable staging slot: a device buffer + a matching pinned host buffer.
/// A slot holds exactly one resident layer pack at a time (`live` = params in
/// it); when `live` hits 0 the buffers stay allocated for the next pack.
#[cfg(feature = "cuda")]
struct ArenaSlot {
    dev: *mut c_void,
    host_stage: *mut u8,
    cap: usize,
    live: usize,
    /// Item 11: a prefetch HtoD's completion event, recorded on the transfer
    /// stream and not yet awaited (0 = none). `await_pack` discharges it onto
    /// the compute stream before any kernel reads this slot.
    pending_event: u64,
    /// Item 11 (writeback half): true while an async DtoH out of this slot is
    /// in flight (its entry sits in `PENDING_WB`). The slot's `dev` (copy
    /// source) and `host_stage` (copy destination) are both busy until the
    /// drain, so `arena_acquire` must not hand the slot to a new pack.
    wb_pending: bool,
    /// A compute-stream event marking the last point at which compute-stream
    /// kernels may still use `dev` for something other than the fill about
    /// to come, 0 when nothing is pending. Recorded when the slot is created
    /// (the caching allocator's block may still be in use by its previous
    /// owner's queued kernels) and when it is released WITHOUT a
    /// synchronizing copy (an evict with `writeback == 0`, whose readers may
    /// still be queued). The next fill must not overwrite `dev` before it: a
    /// prefetch makes its transfer stream wait for it, a synchronous upload
    /// is ordered after it by the legacy stream (see `upload_pack_inner`).
    free_event: u64,
    /// The slot's current or last fill was an async prefetch, whose HtoD reads
    /// `host_stage` until the compute stream has consumed it.
    filled_async: bool,
}
#[cfg(feature = "cuda")]
unsafe impl Send for ArenaSlot {}

#[cfg(feature = "cuda")]
static ARENA_POOL: Mutex<Vec<ArenaSlot>> = Mutex::new(Vec::new());

/// Per-param device sub-buffer alignment inside a slot. cudaMalloc bases are
/// ≥256-byte aligned; a mid-slot offset must be too so kernels that assume a
/// vectorized/aligned base on `t.data` stay correct. 512 is a safe multiple.
#[cfg(feature = "cuda")]
const ARENA_ALIGN: usize = 512;

#[cfg(feature = "cuda")]
fn align_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

/// Reserve a slot with capacity ≥ `bytes`, marking it holding `live` params.
/// Reuses a free slot (stable address) or grows the pool by one. Returns the
/// slot index and its (device, pinned-host) buffers. Caller holds MIRRORS;
/// lock order is MIRRORS → ARENA_POOL → allocator (never reversed).
///
/// LOAD-BEARING (Item 11 review MEDIUM): reusing a slot is safe ONLY when it
/// is quiescent — no in-flight DMA into `dev`, no pending read of `dev`, no
/// pending write into or read of `host_stage`. A SYNCHRONOUS writeback
/// `evict_pack` guarantees this via `cuMemcpyDtoH_v2`'s two-way legacy-stream
/// sync. An ASYNC writeback (`evict_pack_async`) instead marks the slot
/// `wb_pending` until its drain scatters the stage into the mirrors — such a
/// slot is simply not a reuse candidate here (the pool grows by one instead;
/// steady state is bounded by the writeback-queue cap). A slot released
/// WITHOUT a writeback (a forward slice's read-only evict) synchronized
/// nothing: kernels reading it may still be queued. It is a reuse candidate
/// all the same, and carries the release's compute-stream event
/// (`ArenaSlot::free_event`) that its next fill orders itself after (see
/// `upload_pack_inner`); a NEW slot carries one too, for its block's previous
/// owner. Today only a new slot's first prefetch needs it (the backward's
/// first prefetch into a writeback-free slot re-uploads the same pack, the
/// same bytes); the release event closes the same hazard for a schedule that
/// prefetches another pack into such a slot. A free candidate must
/// additionally have NO un-awaited prefetch event; we assert it so a future
/// regression (prefetch depth > 1) fails LOUDLY instead of silently reading a
/// half-overwritten host buffer.
#[cfg(feature = "cuda")]
fn arena_acquire(bytes: usize, live: usize) -> (usize, *mut c_void, *mut u8) {
    let mut pool = ARENA_POOL.lock().unwrap();
    if let Some(idx) = pool
        .iter()
        .position(|s| s.live == 0 && !s.wb_pending && s.cap >= bytes)
    {
        if pool[idx].pending_event != 0 {
            crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: reusing arena slot {idx} with an un-awaited prefetch \
                 event — a prefetch was recycled before its await drained (async-evict / \
                 depth>1 regression). This would read a half-overwritten host_stage."
            );
            std::process::abort();
        }
        pool[idx].live = live;
        return (idx, pool[idx].dev, pool[idx].host_stage);
    }
    // Round up so slightly-different pack sizes can reuse the same slot.
    let cap = align_up(bytes.max(ARENA_ALIGN), 256 * 1024);
    crate::cuda::inner::ensure_context();
    let dev = crate::cuda::inner::alloc_managed(cap);
    let host_stage = crate::tensor::alloc_host_state_buffer(cap);
    // The caching allocator hands back a block the compute stream freed,
    // whose last kernels may still be queued: safe for compute-stream work,
    // which runs after them, but not for a prefetch on the transfer stream.
    // The new slot starts with the compute stream's current point as its
    // release event, so a first fill by prefetch waits for those kernels
    // exactly as a reused slot's does. (The backward's first prefetch into a
    // new slot is what lost the 0.13 lane's bit-exactness: the queued kernels
    // of the block's previous owner overwrote the freshly prefetched weights.)
    let free_event = crate::cuda::inner::record_compute_event();
    pool.push(ArenaSlot {
        dev,
        host_stage,
        cap,
        live,
        pending_event: 0,
        wb_pending: false,
        free_event,
        filled_async: false,
    });
    (pool.len() - 1, dev, host_stage)
}

/// Buffers of an in-use slot (device, pinned-host).
#[cfg(feature = "cuda")]
fn arena_slot_bufs(slot: usize) -> (*mut c_void, *mut u8) {
    let pool = ARENA_POOL.lock().unwrap();
    let s = &pool[slot];
    (s.dev, s.host_stage)
}

/// Drop `count` references from a slot; buffers persist for reuse. `synced`:
/// the release came with a synchronizing copy (a writeback DtoH), so no
/// kernel can still be reading the slot. Without one, the release records a
/// compute-stream event that the slot's next fill orders itself after
/// (`ArenaSlot::free_event`).
#[cfg(feature = "cuda")]
fn arena_release_pack(slot: usize, count: usize, synced: bool) {
    let ev = if synced {
        0
    } else {
        crate::cuda::inner::record_compute_event()
    };
    let mut pool = ARENA_POOL.lock().unwrap();
    match pool.get_mut(slot) {
        Some(s) => {
            s.live = s.live.saturating_sub(count);
            if ev != 0 {
                // A later event on the same stream covers the earlier one.
                let old = std::mem::replace(&mut s.free_event, ev);
                drop(pool);
                crate::cuda::inner::pool_event_retire(old);
            }
        }
        None => {
            drop(pool);
            crate::cuda::inner::pool_event_retire(ev);
        }
    }
}

/// Drop ONE reference (the defensive single-param `evict` path).
#[cfg(feature = "cuda")]
fn arena_release_ref(slot: usize, synced: bool) {
    arena_release_pack(slot, 1, synced);
}

/// Free every slot's device + pinned-host buffer and clear the pool. Called
/// from teardown after all params are restored to owned buffers.
#[cfg(feature = "cuda")]
fn arena_teardown() {
    // Item 11 (writeback half): land any queued async writeback BEFORE the
    // slots' host_stage buffers are freed — an undrained entry here would
    // lose the final updates (teardown drains earlier too; this is the belt).
    drain_all_writebacks();
    // Item 11: ensure no prefetch HtoD is still in flight into a slot before
    // its device buffer is freed (codegen awaits every pack before its
    // compute, so this is belt-and-suspenders for the async path).
    //
    // Roadmap A4 step 2: a prefetch may have gone out on a leased stream
    // instead of the shared transfer one (`NSL_WS_PREFETCH_LEASE=1`), so
    // both are drained. Unconditionally, not only in that mode — a drain
    // that depended on which stream the copy took would be a sharp edge
    // waiting for the next caller, and draining an empty lease pool costs
    // nothing.
    crate::cuda::inner::transfer_stream_synchronize();
    crate::cuda::inner::lease_streams_synchronize();
    let mut pool = ARENA_POOL.lock().unwrap();
    for s in pool.drain(..) {
        crate::cuda::inner::ensure_context();
        // A slot released without a writeback may still be read by queued
        // kernels: let them finish before its buffer goes back.
        crate::cuda::inner::pool_event_synchronize(s.free_event);
        crate::cuda::inner::free_managed(s.dev);
        if crate::cuda::inner::is_pinned(s.host_stage as *mut c_void) {
            crate::cuda::inner::free_pinned(s.host_stage as *mut c_void);
        } else {
            unsafe { crate::memory::checked_free(s.host_stage, s.cap) };
        }
    }
}

/// Upload a whole layer pack in ONE HtoD. `pw_list_ptr` is an `NslList` of the
/// pack's parameter tensor pointers (built by codegen from a CSLA layer
/// group). All must be registered and currently evicted. After this returns
/// each param's `t.data` points inside a shared, reused device slot (a
/// non-owning view) and the pack shares one slot for its whole residency.
/// P3 ZeRO-3: per-param gather/release over a pack list (the arena pack
/// batching does not apply to collective fills in v1 — each param
/// broadcasts individually, in list order, identically on every rank).
fn zero3_pack_each(pw_list_ptr: i64, gather: bool) {
    if pw_list_ptr == 0 {
        return;
    }
    let list = crate::list::NslList::from_ptr(pw_list_ptr);
    for i in 0..list.len as usize {
        let ptr = list.share(i);
        if ptr == 0 {
            continue;
        }
        if gather {
            zero_compat::zero3_gather(ptr);
        } else {
            zero_compat::zero3_release(ptr);
        }
    }
}

/// P4 item 17: per-param widen/evict over a pack list (arena batching does
/// not apply to the bf16 mirror casts in v1 — each param widens into its
/// own transient buffer, in list order).
fn srbf16_pack_each(pw_list_ptr: i64, upload: bool) {
    if pw_list_ptr == 0 {
        return;
    }
    let list = crate::list::NslList::from_ptr(pw_list_ptr);
    for i in 0..list.len as usize {
        let ptr = list.share(i);
        if ptr == 0 {
            continue;
        }
        if upload {
            crate::sr_bf16::srbf16_upload(ptr);
        } else {
            crate::sr_bf16::srbf16_evict(ptr);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_upload_pack(pw_list_ptr: i64) {
    if zero_compat::zero3_active() {
        zero3_pack_each(pw_list_ptr, true);
        return;
    }
    if crate::sr_bf16::srbf16_active() {
        srbf16_pack_each(pw_list_ptr, true);
        return;
    }
    #[cfg(feature = "cuda")]
    upload_pack_inner(pw_list_ptr, false);
    #[cfg(not(feature = "cuda"))]
    {
        let _ = pw_list_ptr;
    }
}

/// Item 11: async sibling of `upload_pack`. Issues the pack's HtoD on the
/// transfer stream (overlapping current compute) and records a completion
/// event in the slot; `t.data` is set immediately but MUST NOT be read until
/// `nsl_weight_stream_await_pack` discharges the event onto the compute
/// stream. The destination slot has no other pending writer: `arena_acquire`
/// only hands out quiescent slots — a synchronous evict two-way-synced its
/// DtoH, and an ASYNC one leaves the slot `wb_pending` (excluded from reuse)
/// until its drain.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_prefetch_pack(pw_list_ptr: i64) {
    // ZeRO-3: the "prefetch" IS the gather, issued at the overlap point the
    // schedule chose (item 14's ordering); the later upload_pack for the
    // same pack early-returns SYMMETRICALLY on every rank (both owner and
    // non-owners are GatheredTemporary after this — see zero3_gather).
    // Synchronous under the sim backends; NCCL-stream async is the
    // documented follow-up.
    if zero_compat::zero3_active() {
        zero3_pack_each(pw_list_ptr, true);
        return;
    }
    // bf16-sr v1: the prefetch IS a synchronous widen (no transfer stream).
    if crate::sr_bf16::srbf16_active() {
        srbf16_pack_each(pw_list_ptr, true);
        return;
    }
    #[cfg(feature = "cuda")]
    upload_pack_inner(pw_list_ptr, true);
    #[cfg(not(feature = "cuda"))]
    {
        let _ = pw_list_ptr;
    }
}

#[cfg(feature = "cuda")]
fn upload_pack_inner(pw_list_ptr: i64, prefetch: bool) {
    if pw_list_ptr == 0 {
        return;
    }
    let list = crate::list::NslList::from_ptr(pw_list_ptr);
    let n = list.len as usize;
    if n == 0 {
        return;
    }
    crate::cuda::inner::ensure_context();
    let mut guard = MIRRORS.lock().unwrap();
    let table = guard
        .as_mut()
        .expect("[weight-stream] upload_pack before any register");

    // Aligned offsets within the pack + total bytes.
    let mut layout: Vec<(i64, usize, usize)> = Vec::with_capacity(n); // (ptr, off, bytes)
    let mut total = 0usize;
    for i in 0..n {
        let ptr = list.share(i);
        let Some(m) = table.get(&ptr) else {
            crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: upload_pack of unregistered tensor {ptr}");
            std::process::abort();
        };
        // Pinned-resident members carry no mirror and need no transfer, so
        // they take no space in the pack's staging buffer. The pack is a
        // batched-transfer optimization over the params that actually move;
        // including a pinned one would gather from a null host pointer.
        if m.pinned {
            continue;
        }
        let off = align_up(total, ARENA_ALIGN);
        layout.push((ptr, off, m.bytes));
        total = off + m.bytes;
    }
    if layout.is_empty() {
        // Every member of this pack is resident — nothing to stage, and
        // acquiring a zero-byte arena slot would be meaningless.
        return;
    }

    // Item 11 (writeback half): the gather below reads each param's MIRROR —
    // land any in-flight async writeback of these params first. Steady-state
    // CSLA rotation never intersects (a pack's writeback drains via the queue
    // cap long before its next upload), so this preserves the overlap.
    {
        let ptrs: Vec<i64> = layout.iter().map(|&(p, ..)| p).collect();
        drain_writebacks_for_params(&ptrs);
    }

    // `layout.len()`, NOT `n`: pinned-resident members were filtered out
    // above and are skipped by evict_pack, which releases `regions.len()`.
    // Passing the full member count would leave the slot permanently at
    // `live == pinned_count > 0`, so `arena_acquire`'s `live == 0` reuse
    // predicate would never match it again — one leaked device buffer AND
    // pinned host staging buffer per upload of a partially-pinned pack.
    let (slot_idx, dev, host_stage) = arena_acquire(total, layout.len());
    let (mut free_ev, last_fill_async) = arena_take_free_event(slot_idx, prefetch);
    if free_ev != 0 && last_fill_async {
        // The slot was released without a writeback after an async prefetch
        // filled it. That HtoD reads `host_stage` and is only known complete
        // once the compute stream passed the release, so the CPU gather below
        // must wait for it. No schedule emits this today (forward slices,
        // the only writeback-free releases, upload synchronously); it is
        // closed rather than assumed.
        crate::cuda::inner::pool_event_synchronize(free_ev);
        free_ev = 0;
    }

    // Gather each mirror into the contiguous pinned host buffer, then ONE HtoD
    // for the whole pack — synchronous for `upload_pack`, async (overlapping
    // compute) for `prefetch_pack`.
    for &(ptr, off, bytes) in &layout {
        let host = table.get(&ptr).unwrap().host;
        unsafe { std::ptr::copy_nonoverlapping(host, host_stage.add(off), bytes) };
    }
    // A prefetch passes `free_ev` so its copy waits for the compute-stream
    // kernels that may still use `dev`: those of the caching-allocator
    // block's previous owner (a new slot) or of the slot's previous occupant
    // (a writeback-free release). Without it, on a new slot, the queued
    // kernels overwrote the freshly prefetched weights whenever the device
    // ran behind the host (the 0.13 lane's lost bit-exactness). A synchronous
    // upload goes through the legacy stream, which the blocking compute
    // stream orders it after: the event is covered and only needs returning.
    if prefetch {
        let ev = crate::cuda::inner::prefetch_htod_on_transfer(
            dev,
            host_stage as *const c_void,
            total,
            free_ev,
        );
        note_ws_h2d(total);
        arena_set_pending_event(slot_idx, ev);
        WS_PREFETCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        crate::cuda::inner::pool_event_retire(free_ev);
        crate::cuda::inner::memcpy_htod(dev, host_stage as *const c_void, total);
        note_ws_h2d(total);
    }

    // Point each param at its arena offset (non-owning view).
    for &(ptr, off, _bytes) in &layout {
        let t = NslTensor::from_ptr(ptr);
        let interior = unsafe { (dev as *mut u8).add(off) } as *mut c_void;
        t.data = interior;
        // A view into the arena: a stray `nsl_tensor_free` must NOT free an
        // interior pointer. Restored to owned (=1) at teardown.
        t.owns_data = 0;
        let m = table.get_mut(&ptr).unwrap();
        let dev_i = interior as i64;
        if m.last_dev != 0 && m.last_dev != dev_i {
            WS_PTR_MOVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        m.last_dev = dev_i;
        m.arena_slot = slot_idx as i64;
        m.arena_off = off;
        WS_UPLOADS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    WS_PACK_UPLOADS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Item 11: discharge a pack's pending prefetch event onto the compute stream
/// so every subsequent kernel that reads the pack is ordered after its HtoD.
/// A no-op if the pack was uploaded synchronously (no pending event) or is not
/// arena-resident. The pack's members share one slot; the event lives on it.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_await_pack(pw_list_ptr: i64) {
    if zero_compat::zero3_active() {
        return; // zero3 gathers are synchronous — nothing to await
    }
    if crate::sr_bf16::srbf16_active() {
        return; // bf16-sr widens are synchronous — nothing to await
    }
    if pw_list_ptr == 0 {
        return;
    }
    #[cfg(feature = "cuda")]
    {
        let list = crate::list::NslList::from_ptr(pw_list_ptr);
        if list.len == 0 {
            return;
        }
        // Skip pinned-resident members when picking the representative: they
        // never acquire a slot, so a pack whose FIRST member is pinned would
        // otherwise look like a prefetch/await desync. A pack that is
        // ENTIRELY pinned uploaded nothing and has no event to await.
        // (Codegen decides `was_prefetched` from compile-time info alone, so
        // it calls await for packs the runtime chose to keep resident.)
        let Some(first) = (0..list.len as usize)
            .map(|i| list.share(i))
            .find(|p| {
                let guard = MIRRORS.lock().unwrap();
                !guard
                    .as_ref()
                    .and_then(|g| g.get(p))
                    .is_some_and(|m| m.pinned)
            })
        else {
            return;
        };
        let slot = {
            let guard = MIRRORS.lock().unwrap();
            match guard.as_ref().and_then(|g| g.get(&first)) {
                Some(m) if m.arena_slot >= 0 => m.arena_slot as usize,
                // Registered but NOT arena-resident: the codegen awaited a pack
                // the runtime never made resident — a prefetch/await desync
                // (Item 11 review LOW). Fail loudly rather than leak the event
                // and leave the HtoD unordered (a silent race).
                Some(_) => {
                    crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: await_pack of a registered but non-resident \
                         pack (first param {first}) — prefetch/await grouping desync"
                    );
                    std::process::abort();
                }
                // Not registered → not a streamed pack; benign no-op.
                None => return,
            }
        };
        let ev = arena_take_pending_event(slot);
        if ev != 0 {
            crate::cuda::inner::compute_stream_wait_event(ev);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = pw_list_ptr;
    }
}

/// Take a slot's release event (0 = none) and whether its last fill was an
/// async prefetch, and record whether the fill now starting is one.
#[cfg(feature = "cuda")]
fn arena_take_free_event(slot: usize, prefetch: bool) -> (u64, bool) {
    let mut pool = ARENA_POOL.lock().unwrap();
    match pool.get_mut(slot) {
        Some(s) => {
            let last = std::mem::replace(&mut s.filled_async, prefetch);
            (std::mem::replace(&mut s.free_event, 0), last)
        }
        None => (0, false),
    }
}

/// Record a slot's pending prefetch event.
#[cfg(feature = "cuda")]
fn arena_set_pending_event(slot: usize, ev: u64) {
    let mut pool = ARENA_POOL.lock().unwrap();
    if let Some(s) = pool.get_mut(slot) {
        s.pending_event = ev;
    }
}

/// Take (and clear) a slot's pending prefetch event.
#[cfg(feature = "cuda")]
fn arena_take_pending_event(slot: usize) -> u64 {
    let mut pool = ARENA_POOL.lock().unwrap();
    match pool.get_mut(slot) {
        Some(s) => std::mem::replace(&mut s.pending_event, 0),
        None => 0,
    }
}

/// Evict a whole layer pack in ONE DtoH (when `writeback != 0`). Params not
/// currently arena-resident are skipped (keeps the belt idempotent). All
/// resident members must share one slot (codegen invariant — they were
/// uploaded together).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_evict_pack(pw_list_ptr: i64, writeback: i64) {
    if zero_compat::zero3_active() {
        let _ = writeback;
        zero3_pack_each(pw_list_ptr, false);
        return;
    }
    if crate::sr_bf16::srbf16_active() {
        let _ = writeback;
        srbf16_pack_each(pw_list_ptr, false);
        return;
    }
    if pw_list_ptr == 0 {
        return;
    }
    #[cfg(feature = "cuda")]
    {
        let list = crate::list::NslList::from_ptr(pw_list_ptr);
        let n = list.len as usize;
        if n == 0 {
            return;
        }
        crate::cuda::inner::ensure_context();
        let mut guard = MIRRORS.lock().unwrap();
        let table = guard
            .as_mut()
            .expect("[weight-stream] evict_pack before any register");

        let mut slot: i64 = -1;
        let mut regions: Vec<(i64, usize, usize)> = Vec::with_capacity(n); // (ptr, off, bytes)
        for i in 0..n {
            let ptr = list.share(i);
            let Some(m) = table.get(&ptr) else {
                crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: evict_pack of unregistered tensor {ptr}");
                std::process::abort();
            };
            // Pinned-resident: by construction arena_slot is -1 AND data is
            // non-null, which is exactly the shape the abort below treats as
            // a pack-grouping slip. Skip before that check — for this param
            // "resident via a non-arena buffer" is the intended state, not a
            // codegen mismatch, and it has no writeback to lose.
            if m.pinned {
                continue;
            }
            if m.arena_slot < 0 {
                // Legitimately evicted (idempotent belt) → skip. But a member
                // that is RESIDENT via a non-arena owned buffer (data != null
                // while arena_slot < 0) is a codegen slip that would silently
                // leak it and skip its writeback — abort loudly instead
                // (review Item-10 finding B; matters now that --stream-prefetch
                // and the callback guard mint per-param owned buffers).
                if !NslTensor::from_ptr(ptr).data.is_null() {
                    crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: evict_pack member {ptr} is resident via a \
                         non-arena buffer (arena_slot=-1, data!=null) — pack grouping mismatch"
                    );
                    std::process::abort();
                }
                continue;
            }
            if slot < 0 {
                slot = m.arena_slot;
            } else if slot != m.arena_slot {
                crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: evict_pack members span slots {slot} and {} \
                     — pack upload/evict grouping mismatch",
                    m.arena_slot
                );
                std::process::abort();
            }
            regions.push((ptr, m.arena_off, m.bytes));
        }
        if regions.is_empty() {
            return;
        }
        let (dev, host_stage) = arena_slot_bufs(slot as usize);

        if writeback != 0 {
            // ONE DtoH of the occupied span, then scatter to per-param mirrors
            // (interior gaps between aligned regions are copied but ignored).
            let span = regions.iter().map(|&(_, o, b)| o + b).max().unwrap_or(0);
            crate::cuda::inner::memcpy_dtoh(host_stage as *mut c_void, dev as *const c_void, span);
            note_ws_d2h(span);
            for &(ptr, off, bytes) in &regions {
                let host = table.get(&ptr).unwrap().host;
                unsafe { std::ptr::copy_nonoverlapping(host_stage.add(off), host, bytes) };
            }
        }
        for &(ptr, _off, _bytes) in &regions {
            let t = NslTensor::from_ptr(ptr);
            t.data = std::ptr::null_mut();
            let m = table.get_mut(&ptr).unwrap();
            m.arena_slot = -1;
            WS_EVICTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if writeback != 0 {
                WS_EVICTS_WB.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        arena_release_pack(slot as usize, regions.len(), writeback != 0);
        WS_PACK_EVICTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = writeback;
    }
}

// ─────────────────────────────────────────────────────────────────────────
// Item 11 (writeback half) — async pack writeback. The synchronous
// `evict_pack` blocks the host (and two-way-syncs the compute stream) on one
// DtoH per layer; under `--stream-async-writeback` the backward tail issues
// that DtoH on the transfer stream instead and defers the mirror scatter to a
// DRAIN, so layer L-1's writeback overlaps layer L's compute — the third leg
// of Item 11's schedule (compute L / prefetch L+1 / write back L-1).
//
// Invariant: between issue and drain, the pack's params are EVICTED
// (data=null) and their MIRRORS ARE STALE. Every mirror reader therefore
// drains first: re-upload of an affected param (intersection drain — absent
// in steady-state CSLA rotation, so the overlap survives), the queue cap
// (bounds slots tied up in flight), and teardown (before mirrors are
// restored/freed). The slot itself is guarded by `wb_pending` in
// `arena_acquire`.
// ─────────────────────────────────────────────────────────────────────────

/// One in-flight async pack writeback: the completion event of its DtoH into
/// `host_stage`, plus the scatter list (param ptr for intersection tests,
/// mirror destination, stage offset, byte count).
#[cfg(feature = "cuda")]
struct PendingWb {
    slot: usize,
    event: u64,
    host_stage: *mut u8,
    regions: Vec<(i64, *mut u8, usize, usize)>, // (param ptr, mirror host, off, bytes)
}
#[cfg(feature = "cuda")]
unsafe impl Send for PendingWb {}

#[cfg(feature = "cuda")]
static PENDING_WB: Mutex<Vec<PendingWb>> = Mutex::new(Vec::new());
/// Lock-free emptiness probe so the hot upload paths skip the queue lock
/// entirely when async writeback is off or idle. SINGLE-THREAD contract
/// (same as the whole module — see the Mirror Send comment): a concurrent
/// caller could observe 0 while another thread is mid-publish and skip a
/// required drain. The training path is single-threaded; a future
/// multi-threaded caller must replace this probe with the queue lock.
#[cfg(feature = "cuda")]
static WB_QUEUED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// At most this many async writebacks may be in flight; issuing another
/// drains the oldest first. Two matches the double-buffer depth (the slot
/// writing back + the slot computing + the slot prefetching coexist).
#[cfg(feature = "cuda")]
const WB_MAX_INFLIGHT: usize = 2;

/// Drain (host-sync + mirror-scatter + slot-release) every queued writeback
/// selected by `pred`. The event sync orders the scatter after the DtoH; the
/// scatter itself is plain CPU memcpy into the per-param mirrors captured at
/// issue time (no table lookups — the mirrors outlive the queue because
/// teardown drains everything first).
#[cfg(feature = "cuda")]
fn drain_pending_writebacks(mut pred: impl FnMut(&PendingWb) -> bool) {
    if WB_QUEUED.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let taken: Vec<PendingWb> = {
        let mut q = PENDING_WB.lock().unwrap();
        let mut taken = Vec::new();
        let mut i = 0;
        while i < q.len() {
            if pred(&q[i]) {
                taken.push(q.remove(i));
            } else {
                i += 1;
            }
        }
        WB_QUEUED.store(q.len(), std::sync::atomic::Ordering::Release);
        taken
    };
    for wb in taken {
        crate::cuda::inner::event_synchronize(wb.event);
        for &(_ptr, mirror, off, bytes) in &wb.regions {
            unsafe { std::ptr::copy_nonoverlapping(wb.host_stage.add(off), mirror, bytes) };
        }
        let mut pool = ARENA_POOL.lock().unwrap();
        if let Some(s) = pool.get_mut(wb.slot) {
            s.wb_pending = false;
        }
    }
}

/// Drain writebacks that involve ANY of the given param pointers — the
/// mirror-freshness guard on a re-upload of an affected pack.
#[cfg(feature = "cuda")]
fn drain_writebacks_for_params(ptrs: &[i64]) {
    drain_pending_writebacks(|wb| wb.regions.iter().any(|&(p, ..)| ptrs.contains(&p)));
}

/// Drain everything (teardown / oldest-first cap uses a one-shot variant).
#[cfg(feature = "cuda")]
fn drain_all_writebacks() {
    drain_pending_writebacks(|_| true);
}

/// Item 11 (writeback half): evict a whole layer pack with its writeback DtoH
/// issued ASYNCHRONOUSLY on the transfer stream (ordered after the update
/// kernels via a compute-stream event). Returns immediately; the mirror
/// scatter is deferred to the next drain point. Semantically identical to
/// `evict_pack(pw, 1)` — same bytes land in the same mirrors — only the
/// timing differs, which the bit-exact gate proves.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_evict_pack_async(pw_list_ptr: i64) {
    if zero_compat::zero3_active() {
        zero3_pack_each(pw_list_ptr, false);
        return;
    }
    if crate::sr_bf16::srbf16_active() {
        srbf16_pack_each(pw_list_ptr, false);
        return;
    }
    if pw_list_ptr == 0 {
        return;
    }
    #[cfg(feature = "cuda")]
    {
        let list = crate::list::NslList::from_ptr(pw_list_ptr);
        let n = list.len as usize;
        if n == 0 {
            return;
        }
        crate::cuda::inner::ensure_context();

        // Cap the in-flight depth before taking MIRRORS. Lock ORDER (acyclic,
        // verified by review): MIRRORS → PENDING_WB and MIRRORS → ARENA_POOL
        // are both allowed (upload_pack_inner drains while holding MIRRORS;
        // the queue push below runs under MIRRORS); the drain itself releases
        // PENDING_WB before taking ARENA_POOL; NOTHING ever takes MIRRORS
        // while holding either of the other two.
        if WB_QUEUED.load(std::sync::atomic::Ordering::Acquire) >= WB_MAX_INFLIGHT {
            let oldest_slot = {
                let q = PENDING_WB.lock().unwrap();
                q.first().map(|wb| wb.slot)
            };
            if let Some(slot) = oldest_slot {
                drain_pending_writebacks(|wb| wb.slot == slot);
            }
        }

        let mut guard = MIRRORS.lock().unwrap();
        let table = guard
            .as_mut()
            .expect("[weight-stream] evict_pack_async before any register");

        let mut slot: i64 = -1;
        let mut regions: Vec<(i64, *mut u8, usize, usize)> = Vec::with_capacity(n);
        for i in 0..n {
            let ptr = list.share(i);
            let Some(m) = table.get(&ptr) else {
                crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: evict_pack_async of unregistered tensor {ptr}");
                std::process::abort();
            };
            // Pinned-resident: same reasoning as the synchronous evict_pack —
            // arena_slot is -1 AND data is non-null by construction, which is
            // exactly the shape the abort below treats as a grouping slip.
            // (This is the SECOND copy of that check; the two must stay in
            // step, which is why both carry this skip.)
            if m.pinned {
                continue;
            }
            if m.arena_slot < 0 {
                if !NslTensor::from_ptr(ptr).data.is_null() {
                    crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: evict_pack_async member {ptr} is resident via \
                         a non-arena buffer (arena_slot=-1, data!=null) — pack grouping mismatch"
                    );
                    std::process::abort();
                }
                continue;
            }
            if slot < 0 {
                slot = m.arena_slot;
            } else if slot != m.arena_slot {
                crate::nsl_log!(ERROR, "weight-stream", "[weight-stream] FATAL: evict_pack_async members span slots {slot} and {} \
                     — pack upload/evict grouping mismatch",
                    m.arena_slot
                );
                std::process::abort();
            }
            regions.push((ptr, m.host, m.arena_off, m.bytes));
        }
        if regions.is_empty() {
            return;
        }
        let (dev, host_stage) = arena_slot_bufs(slot as usize);

        // ONE async DtoH of the occupied span; the scatter waits for the drain.
        let span = regions.iter().map(|&(_, _, o, b)| o + b).max().unwrap_or(0);
        let ev = crate::cuda::inner::writeback_dtoh_on_transfer(
            host_stage as *mut c_void,
            dev as *const c_void,
            span,
        );
        note_ws_d2h(span);

        for &(ptr, _mirror, _off, _bytes) in &regions {
            let t = NslTensor::from_ptr(ptr);
            t.data = std::ptr::null_mut();
            let m = table.get_mut(&ptr).unwrap();
            m.arena_slot = -1;
            WS_EVICTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WS_EVICTS_WB.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let count = regions.len();
        {
            let mut pool = ARENA_POOL.lock().unwrap();
            if let Some(s) = pool.get_mut(slot as usize) {
                s.live = s.live.saturating_sub(count);
                s.wb_pending = true;
            }
        }
        {
            let mut q = PENDING_WB.lock().unwrap();
            q.push(PendingWb {
                slot: slot as usize,
                event: ev,
                host_stage,
                regions,
            });
            WB_QUEUED.store(q.len(), std::sync::atomic::Ordering::Release);
        }
        WS_PACK_EVICTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        WS_ASYNC_WB.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = pw_list_ptr;
    }
}

/// Item 3 (`param_plan`): does `tensor_ptr` have a HOST MIRROR — i.e. did it
/// land in `MIRRORS` specifically?
///
/// Deliberately *not* `nsl_weight_stream_is_registered`, which answers the
/// different question "is this param registered with whichever residency
/// backend is active" by short-circuiting through zero3/sr-bf16 first. The
/// plan cross-check needs per-table membership precisely so it can catch a
/// param landing in the wrong one of the three.
pub(crate) fn mirror_is_registered(tensor_ptr: i64) -> bool {
    if tensor_ptr == 0 {
        return false;
    }
    #[cfg(feature = "cuda")]
    {
        let guard = MIRRORS.lock().unwrap();
        guard.as_ref().is_some_and(|g| g.contains_key(&tensor_ptr))
    }
    // Host mirrors are a CUDA-only backend: `register` aborts before any
    // entry can exist in a non-CUDA build.
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Is `tensor_ptr` a currently-registered streamed parameter? Used by
/// `nsl_model_save` to materialize an evicted param from its mirror for the
/// duration of the serialization read (Item 12: mid-loop model_save no
/// longer crashes on a null data pointer).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_is_registered(tensor_ptr: i64) -> i64 {
    if tensor_ptr == 0 {
        return 0;
    }
    if zero_compat::zero3_active() {
        return zero_compat::zero3_is_registered(tensor_ptr) as i64;
    }
    if crate::sr_bf16::srbf16_active() {
        return crate::sr_bf16::srbf16_is_registered(tensor_ptr) as i64;
    }
    #[cfg(feature = "cuda")]
    {
        let guard = MIRRORS.lock().unwrap();
        guard.as_ref().is_some_and(|g| g.contains_key(&tensor_ptr)) as i64
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// Re-evict every registered, currently-RESIDENT parameter, restoring the
/// streamed (evicted) invariant after a scoped `upload_all`. This is the
/// close bracket of the Item 12 callback guard: a callback that touches
/// model θ under `--weight-stream` runs between `upload_all` (open) and this
/// (close), so its field reads see resident data and its writes are captured.
///
/// `writeback`: pass 1 when the guarded callback might MUTATE θ (any assign
/// to a model field, or a method call on one) — the device bytes are copied
/// back to the mirror so the mutation survives the next window's upload; pass
/// 0 for a read-only callback (logging, `model_save`) to skip the DtoH. The
/// codegen picks this from a compile-time read-only analysis of the body.
///
/// Idempotent: an already-evicted param is skipped by `evict`. Emitted only
/// when a callback actually references the model, so the steady-state
/// transfer arithmetic the gates assert is untouched.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_reevict_all(writeback: i64) {
    if zero_compat::zero3_active() {
        let _ = writeback;
        zero_compat::zero3_release_all();
        return;
    }
    if crate::sr_bf16::srbf16_active() {
        let _ = writeback;
        crate::sr_bf16::srbf16_evict_all();
        return;
    }
    #[cfg(feature = "cuda")]
    {
        let keys: Vec<i64> = {
            let guard = MIRRORS.lock().unwrap();
            guard
                .as_ref()
                .map(|g| g.keys().copied().collect())
                .unwrap_or_default()
        };
        for ptr in keys {
            nsl_weight_stream_evict(ptr, writeback);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = writeback;
    }
}

/// Restore every registered parameter to device residency (final upload +
/// table drop). Emitted at train-block teardown so post-training code
/// (model_save, eval) sees ordinary device tensors, and the pinned mirrors
/// are released.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_weight_stream_teardown() {
    // Item 16×11: teardown is NOT first-match-wins the way register/upload
    // are. Under composed `bf16-sr x --zero-elementwise` BOTH backends are
    // armed — zero3 owns the params, SR owns the mode flag, the histogram
    // accumulator and the pending-note map. Returning after the zero3 arm
    // (as this did) left SRBF16_ACTIVE true past the train block, which
    // INVERTS the first-match-wins dispatch for every later weight-stream
    // call, and silently discarded every NSL_SR_HIST sample the composed
    // step recorded. Each armed backend gets its teardown, zero3 first so
    // full residency is restored before SR reports.
    let z3 = zero_compat::zero3_active();
    if z3 {
        // Restore full residency everywhere (model_save/eval end state),
        // then drop the zero3 mode.
        zero_compat::nsl_zero3_teardown();
    }
    if crate::sr_bf16::srbf16_active() {
        // Re-materialize plain f32 tensors, free mirrors, drop the mode.
        crate::sr_bf16::nsl_sr_bf16_teardown();
        return;
    }
    if z3 {
        return;
    }
    teardown_mirrors();
}

fn teardown_mirrors() {
    #[cfg(feature = "cuda")]
    {
        // Item 11 (writeback half): the restore loop below reads every mirror
        // — land all in-flight async writebacks first so the final per-layer
        // updates are in the mirrors before they become the source of truth.
        drain_all_writebacks();
        let mut guard = MIRRORS.lock().unwrap();
        let Some(table) = guard.take() else { return };
        for (ptr, m) in table {
            let t = NslTensor::from_ptr(ptr);
            crate::cuda::inner::ensure_context();
            if m.arena_slot >= 0 {
                // Item 10: still resident in a shared arena slot (defensive —
                // the loop evicts every pack after its update, so this is rare).
                // Copy its bytes into a fresh OWNED device buffer (DtoD) and
                // restore the ownership flag so post-training code sees an
                // ordinary tensor. NOT counted in WS_UPLOADS (post-training).
                let (dev_base, _hs) = arena_slot_bufs(m.arena_slot as usize);
                let interior =
                    unsafe { (dev_base as *const u8).add(m.arena_off) } as *const c_void;
                let owned = crate::cuda::inner::alloc_managed(m.bytes);
                crate::cuda::inner::memcpy_dtod(owned, interior, m.bytes);
                t.data = owned;
                t.owns_data = 1;
            } else if m.pinned {
                // Never left the device and has no mirror to free: the
                // tensor is already the plain owned f32 buffer post-training
                // code expects. (Its `host` is null — skipping the free
                // below is why this arm returns early.)
                continue;
            } else if t.data.is_null() {
                // NOTE: deliberately NOT counted in WS_UPLOADS — under
                // part-2 whole-loop streaming EVERY streamed param arrives
                // here evicted (this branch is the steady state, and this
                // restore is load-bearing for model_save/eval), and the
                // gates' designed transfer arithmetic (uploads =
                // fwd_microbatches × streamed + windows × streamed)
                // depends on teardown restores staying out of the count.
                // Allocations here run under the ambient surface (post-
                // training accounting only; frees reconcile by recorded
                // surface).
                let dev = crate::cuda::inner::alloc_managed(m.bytes);
                crate::cuda::inner::memcpy_htod(dev, m.host as *const c_void, m.bytes);
                note_ws_h2d(m.bytes);
                t.data = dev;
                // Arena-mode evicts leave owns_data=0 (set at upload_pack);
                // restore it so the tensor owns its fresh buffer.
                t.owns_data = 1;
            }
            // Mirror free: pinned buffers go back to the driver, pageable
            // fallbacks to the heap (same routing as free_host_tensor_data).
            if crate::cuda::inner::is_pinned(m.host as *mut c_void) {
                crate::cuda::inner::free_pinned(m.host as *mut c_void);
                continue;
            }
            unsafe { crate::memory::checked_free(m.host, m.bytes) };
        }
        // Free the arena slots now that every param owns its buffer again.
        arena_teardown();
        // Re-decide residency for the next train block against the VRAM that
        // is actually free THEN. Carrying this block's plan forward would
        // reuse a `free_at_decision` measured before this block's surfaces
        // existed — and a second block with a larger model (or a first block
        // that has not released everything) would inherit a debt computed
        // for a different footprint. Snapshot the posture FIRST so the
        // atexit report (which always runs after this) can still print it.
        if let Some(s) = residency_posture() {
            *RESIDENCY_LAST.lock().unwrap() = Some(s);
        }
        *RESIDENCY.lock().unwrap() = None;
    }
}

#[cfg(test)]
mod ws_traffic_drift_gate {
    /// Every PCIe copy the streaming stack issues must be counted by a
    /// `note_ws_h2d`/`note_ws_d2h` within LOOKAROUND lines — the textual
    /// drift gate `host_profile.rs` runs for the global counters, applied
    /// to this file's own call sites. A copy site added without its note
    /// silently under-counts the exact number the "no unexpected weight
    /// traffic" gates assert on. The `crate::cuda::inner::` prefix keeps
    /// this test's own string literals out of the scan.
    #[test]
    fn every_ws_copy_site_is_counted() {
        let src = include_str!("weight_stream.rs");
        let lines: Vec<&str> = src.lines().collect();
        const LOOKAROUND: usize = 8;
        let needles: Vec<String> = [
            "memcpy_htod(",
            "memcpy_dtoh(",
            "prefetch_htod_on_transfer(",
            "writeback_dtoh_on_transfer(",
        ]
        .iter()
        .map(|n| format!("crate::cuda::inner::{n}"))
        .collect();
        let mut sites = 0;
        let mut missing = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            if !needles.iter().any(|n| line.contains(n.as_str())) {
                continue;
            }
            sites += 1;
            let lo = i.saturating_sub(LOOKAROUND);
            let hi = (i + LOOKAROUND + 1).min(lines.len());
            let counted = lines[lo..hi]
                .iter()
                .any(|l| l.contains("note_ws_h2d(") || l.contains("note_ws_d2h("));
            if !counted {
                missing.push(i + 1);
            }
        }
        assert!(
            sites >= 8,
            "anti-vacuity: expected >= 8 streaming copy sites, found {sites} \
             — the scan needles have drifted from the code"
        );
        assert!(
            missing.is_empty(),
            "PCIe copy site(s) at line(s) {missing:?} have no note_ws_* \
             within {LOOKAROUND} lines — the weight-traffic counters would \
             silently under-count and the zero-traffic gates go vacuous"
        );
    }
}

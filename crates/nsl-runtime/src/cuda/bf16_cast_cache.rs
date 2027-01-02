//! Weight-operand cast cache for the BF16 matmul mode.
//!
//! `prepare_bf16_operands` casts BOTH GEMM operands f32 -> bf16 into fresh
//! scratch on every call. For activations that is the only correct thing —
//! the values are new each micro-batch. For parameters it is pure re-work:
//! theta changes only at the optimizer step, yet at grad_accum=8 each weight
//! is re-cast 8x per window in the forward and 8x more as `W^T` in dgrad.
//! This module keeps ONE persistent bf16 image per parameter and re-casts it
//! only when the optimizer has actually moved the weights.
//!
//! ## Identity, not inference
//!
//! The cache never guesses what is a parameter. A buffer becomes cacheable
//! ONLY because the fused AdamW step named it ([`note_param_stepped`]) — the
//! same call that makes its cached image stale — and the call sites name only
//! tensors that OWN their storage (`owns_data != 0`), are contiguous f32, and
//! live on device. That ownership gate is load-bearing twice over:
//!
//! * a weight-stream ARENA view (`upload_pack_inner` sets `owns_data = 0`)
//!   must never register — arena slots are recycled by raw DMA without
//!   passing `free_managed`, so a registered interior pointer would serve one
//!   layer's image for another layer's weights;
//! * a DLPack-imported tensor (`owns_data = 0`) must never register — its
//!   buffer dies in the FOREIGN allocator, invisible to the free hook, and
//!   the recycled address would inherit a dead parameter's image.
//!
//! Everything else (activations, gradients, Muon/ZeRO/streamed/interpreted
//! postures) misses and takes the fresh-scratch path unchanged. The FIRST
//! accumulation window of a run misses everywhere — nothing has been
//! registered yet; the cache warms at optimizer step 1.
//!
//! ## Compositions
//!
//! * **`--cuda-graphs`**: composes safely via [`EVICTION_EPOCH`]. Captured
//!   regions record the resolved bf16 / MXFP8 operand pointers (`StorageGemm`
//!   / `MxGemm`) and snapshot `EVICTION_EPOCH` at capture time. Normal
//!   optimizer steps (`note_param_stepped`) mark images stale and reuse the
//!   SAME persistent buffer pointers without bumping `EVICTION_EPOCH`. Any
//!   buffer-freeing eviction (`evict`, or a length-changing replacement) bumps
//!   `EVICTION_EPOCH`, causing captured regions to discard their stale
//!   `CUgraphExec` at the next `region_begin` and re-record cleanly.
//! * **`NSL_MATMUL_BF16_ROUND=sr`** (REFUSED): rng_state.rs documents
//!   per-LAUNCH re-dithering as SR's contract (forward and dgrad deliberately
//!   draw independent dithers). A cached image would freeze one dither per
//!   step and share it across every GEMM in the window, changing the estimator
//!   PR #540 measured. SR runs therefore bypass the cache entirely.
//!
//! ## Staleness — how theta's bytes can change, and who tells the cache
//!
//! 1. **The optimizer step**: [`note_param_stepped`] marks the entry invalid;
//!    the next GEMM re-casts into the SAME persistent buffer.
//! 2. **The buffer is freed** (model teardown, `to_device` migration):
//!    `free_managed` calls [`evict`] at its TOP, before the allocator can
//!    recycle the address into unrelated data.
//! 3. **An addressed device write through the transport helpers**
//!    (`memcpy_htod{,_immediate,_async}`, `memcpy_dtod`, `memset_d8*`):
//!    those helpers probe [`evict`] on their destination, which covers
//!    checkpoint/model restore into a live model, `copy_data`, `zero_`, and
//!    every future transport-mediated writer automatically.
//! 4. **In-place writes that bypass transport** — a PTX kernel mutating its
//!    destination (`add_inplace`, `mul_scalar_inplace`, `scalar_mul_add`) —
//!    carry explicit [`evict`] hooks at their externs. The host element
//!    writes (`nsl_tensor_set`, `_set_compound`)
//!    refuse a device tensor before writing
//!    (`refuse_host_write_to_device` in `tensor/mod.rs`), so they cannot
//!    reach a cached parameter; `element_write_gpu_gate.rs` holds that
//!    under `NSL_MATMUL_BF16=1` with the cache warm.
//!
//! The remaining load-bearing assumption is only class 4: a FUTURE in-place
//! KERNEL that writes theta must call [`evict`]/[`note_param_stepped`] or
//! not target parameters. Check 3 of `zz_probe_child` in
//! `tests/matmul_bf16_cast_cache.rs` (driven by `cast_cache_gates_gpu`) is
//! the gate that catches a forgotten optimizer-side call.
//!
//! ## VRAM accounting
//!
//! Each cached image pins `2 bytes x elems` for the life of the parameter —
//! at 500M that is ~1 GiB, at 1B ~2 GiB — where the old scratch was
//! transient and pool-reused. The memory buys the throughput; it is NOT
//! free, and a run sized to the last GiB should set
//! `NSL_MATMUL_BF16_CAST_CACHE=0`. (Letting `alloc_managed`'s OOM recovery
//! drop images is a known follow-up: eviction at any moment is already
//! correct — the next acquire re-allocs and re-casts.)
//!
//! ## Concurrency
//!
//! All GPU work is single-threaded (the process invariant documented at the
//! launch path), so the map sees no concurrent GEMMs. The mutex is for the
//! free hook, which any thread may enter. Lock ordering: this module's lock
//! is always taken WITHOUT allocator locks held (the free hook runs at the
//! TOP of `free_managed`), and this module drops its lock before calling
//! `alloc_managed`/`free_managed` (whose OOM recovery can re-enter the free
//! hook — a nested probe on our own just-freed buffer must find nothing).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

struct Entry {
    elems: usize,
    buf16: u64,
    valid: bool,
    mx: [MxImage; 2],
    fp8: [MxImage; 2],
    nvfp4: [Nvfp4Image; 2],
}

/// An MXFP8 or FP8 weight image: quantized data and its scale buffer.
#[derive(Clone, Copy, Default)]
struct MxImage {
    data: u64,
    scales: u64,
    valid: bool,
}

/// A Blackwell NVFP4 weight image: packed E2M1 data, tiled UE4M3 scales, and level-2 f32 scale.
#[derive(Clone, Copy, Default)]
struct Nvfp4Image {
    data: u64,
    scales: u64,
    global_scale: f32,
    valid: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MxOrient {
    /// Blocks along each row of the stored weight (`mx_quant::Rows`).
    Rows = 0,
    /// Blocks along each column, written transposed (`mx_quant::ColsT`).
    ColsT = 1,
}

impl Entry {
    /// Every device buffer this entry owns.
    fn buffers(&self) -> impl Iterator<Item = u64> + '_ {
        std::iter::once(self.buf16)
            .chain(self.mx.iter().flat_map(|m| [m.data, m.scales]))
            .chain(self.fp8.iter().flat_map(|m| [m.data, m.scales]))
            .chain(self.nvfp4.iter().flat_map(|m| [m.data, m.scales]))
            .filter(|&p| p != 0)
    }
}

fn free_buffers(e: &Entry) {
    for p in e.buffers() {
        super::inner::free_managed(p as *mut std::ffi::c_void);
    }
}

/// The images, held per DEVICE on [`CudaContext`](super::context::CudaContext)
/// since roadmap A4 step 3b. Every value in an [`Entry`] is a device
/// allocation of this device's, so a second device sharing this map would
/// have handed device 0's `buf16` to a GEMM running on device 1.
///
/// Reached through `with_cache`, whose contract forbids calling the allocator
/// inside the closure. That is not a new constraint here — this module
/// already dropped its own lock before every `alloc_managed`/`free_managed`,
/// because the OOM recovery re-enters the free hook — but it is now enforced
/// against every device cache rather than just this one.
#[derive(Default)]
struct Images(HashMap<u64, Entry>);

/// Run `f` against this device's image map.
fn with_images<R>(f: impl FnOnce(&mut HashMap<u64, Entry>) -> R) -> R {
    super::context::current().with_cache(|c: &mut Images| f(&mut c.0))
}

/// Fast-path gate: false until the first registration, so runs outside BF16
/// mode (and the first window inside it) pay one relaxed load per free and
/// per GEMM operand, nothing more.
///
/// Stays a PROCESS static rather than moving onto the context with the map,
/// and the reason is the cost it exists to avoid: `evict` runs at the top of
/// every `free_managed`, and this load is what makes that free. Per-device it
/// would become a registry lookup plus a mutex acquisition on a path that
/// today touches one relaxed atomic. Its meaning survives the widening — "has
/// any device ever registered a parameter" — because a false positive costs
/// only a lookup that misses, never a wrong image: the map it guards is the
/// per-device one.
static ACTIVE: AtomicBool = AtomicBool::new(false);
static TRANSIENT_ACTIVE: AtomicBool = AtomicBool::new(false);

const TRANSIENT_CAP: usize = 8;

#[derive(Default)]
struct TransientCasts {
    entries: Vec<(u64, usize, u64)>,
}

impl Drop for TransientCasts {
    fn drop(&mut self) {
        for (_, _, buf) in self.entries.drain(..) {
            if buf != 0 {
                super::inner::free_managed(buf as *mut std::ffi::c_void);
            }
        }
    }
}

#[derive(Default)]
struct TransientFp8Entry {
    src: u64,
    elems: usize,
    fmt: u8,
    d_scale: u64,
    scale_valid: bool,
    amax_ready: bool,
    q: [u64; 2],
}

pub(crate) struct TransientFp8Acquired {
    pub(crate) data: u64,
    pub(crate) scale: u64,
    pub(crate) needs_amax: bool,
    pub(crate) needs_scale: bool,
    pub(crate) needs_quant: bool,
    pub(crate) other_q: Option<u64>,
}

/// Reserve a pre-zeroed 16-byte transient `[scale, inv_scale, amax_u32, pad]`
/// slot for `(data, elems, fmt)` so a fused producer (`SwiGLU`) can write
/// `atomicMax` directly into `d_scale + 8` and let `fp8_route` skip
/// `absmax_v8`. Returns `d_amax = d_scale + 8`.
pub(crate) fn alloc_transient_fp8_amax_slot(data: u64, elems: usize, fmt: u8) -> Option<u64> {
    if data == 0 || elems == 0 {
        return None;
    }
    let existing = with_transient_fp8(|v| {
        if let Some(e) = v.iter_mut().find(|e| e.src == data && e.elems == elems && e.fmt == fmt)
            && e.d_scale != 0
        {
            e.amax_ready = true;
            e.scale_valid = false;
            Some(e.d_scale + 8)
        } else {
            None
        }
    });
    if let Some(amax_ptr) = existing {
        return Some(amax_ptr);
    }
    let s = super::inner::alloc_managed(16) as u64;
    if s == 0 {
        return None;
    }
    super::inner::memset_d8(s as *mut std::ffi::c_void, 16);
    let (amax_ptr, evicted) = with_transient_fp8(|v| {
        let mut extra = Vec::new();
        if let Some(e) = v.iter_mut().find(|e| e.src == data && e.elems == elems && e.fmt == fmt) {
            if e.d_scale != 0 {
                extra.push(s);
            } else {
                e.d_scale = s;
            }
            e.amax_ready = true;
            e.scale_valid = false;
            return (e.d_scale + 8, extra);
        }
        if v.len() >= 256 {
            let old = v.remove(0);
            extra.extend([old.d_scale, old.q[0], old.q[1]].into_iter().filter(|&p| p != 0));
        }
        v.push(TransientFp8Entry {
            src: data,
            elems,
            fmt,
            d_scale: s,
            scale_valid: false,
            amax_ready: true,
            q: [0, 0],
        });
        TRANSIENT_ACTIVE.store(true, Ordering::Release);
        (s + 8, extra)
    });
    for p in evicted {
        super::inner::free_managed(p as *mut std::ffi::c_void);
    }
    Some(amax_ptr)
}

#[derive(Default)]
struct TransientFp8Casts {
    entries: Vec<TransientFp8Entry>,
}

impl Drop for TransientFp8Casts {
    fn drop(&mut self) {
        for e in self.entries.drain(..) {
            for p in [e.d_scale, e.q[0], e.q[1]].into_iter().filter(|&p| p != 0) {
                super::inner::free_managed(p as *mut std::ffi::c_void);
            }
        }
    }
}

fn with_transient<R>(f: impl FnOnce(&mut Vec<(u64, usize, u64)>) -> R) -> R {
    super::context::current().with_cache(|c: &mut TransientCasts| f(&mut c.entries))
}

fn with_transient_fp8<R>(f: impl FnOnce(&mut Vec<TransientFp8Entry>) -> R) -> R {
    super::context::current().with_cache(|c: &mut TransientFp8Casts| f(&mut c.entries))
}

/// Acquire a transient FP8 quantized activation/grad buffer for `(data, elems, orient, fmt)`,
/// sharing one `d_scale` across both `Rows` and `ColsT` orientations!
/// When `pair_both` is true, also allocates/returns the opposite orientation (`other_q`)
/// if not yet populated so the caller can quantize both in one pass.
pub(crate) fn acquire_transient_fp8(
    data: u64,
    elems: usize,
    orient: MxOrient,
    fmt: u8,
    scale_bytes: usize,
    pair_both: bool,
) -> Option<TransientFp8Acquired> {
    if data == 0 || elems == 0 {
        return None;
    }
    let o = orient as usize;
    let oo = 1 - o;
    if TRANSIENT_ACTIVE.load(Ordering::Acquire) {
        let hit = with_transient_fp8(|v| {
            if let Some(pos) = v.iter().position(|e| e.src == data && e.elems == elems && e.fmt == fmt) {
                let mut e = v.remove(pos);
                let q = e.q[o];
                let s = e.d_scale;
                if q != 0 {
                    let ns = !e.scale_valid;
                    let na = ns && !e.amax_ready;
                    e.scale_valid = true;
                    e.amax_ready = false;
                    v.push(e);
                    Some(TransientFp8Acquired {
                        data: q,
                        scale: s,
                        needs_amax: na,
                        needs_scale: ns,
                        needs_quant: false,
                        other_q: None,
                    })
                } else {
                    v.push(e);
                    None
                }
            } else {
                None
            }
        });
        if let Some(res) = hit {
            return Some(res);
        }
    }
    let q = super::inner::alloc_managed(elems) as u64;
    if q == 0 {
        return None;
    }
    let (need_scale_alloc, need_other_alloc) = with_transient_fp8(|v| {
        if let Some(e) = v.iter().find(|e| e.src == data && e.elems == elems && e.fmt == fmt) {
            (e.d_scale == 0, pair_both && e.q[oo] == 0)
        } else {
            (true, pair_both)
        }
    });
    let s_bytes = scale_bytes.max(16);
    let s_new = if need_scale_alloc {
        let s = super::inner::alloc_managed(s_bytes) as u64;
        if s == 0 {
            super::inner::free_managed(q as *mut std::ffi::c_void);
            return None;
        }
        // Zero `amax` (at offset 8..16) only? `compute_scale` uses `amax_scratch_ptr()` and
        // `amax_to_scale` unconditionally writes `d_scale[0..2]` (scale, inv_scale) before any reader,
        // avoiding 140+ `cuMemsetD8Async(16)` stalls inside `StepGraph`.
        s
    } else {
        0
    };
    let oq_new = if need_other_alloc {
        let oq = super::inner::alloc_managed(elems) as u64;
        if oq == 0 {
            super::inner::free_managed(q as *mut std::ffi::c_void);
            if s_new != 0 {
                super::inner::free_managed(s_new as *mut std::ffi::c_void);
            }
            return None;
        }
        oq
    } else {
        0
    };
    let (res, evicted) = with_transient_fp8(|v| {
        if let Some(pos) = v.iter().position(|e| e.src == data && e.elems == elems && e.fmt == fmt) {
            let mut e = v.remove(pos);
            let mut extra = Vec::new();
            let need_q = if e.q[o] != 0 {
                extra.push(q);
                false
            } else {
                e.q[o] = q;
                true
            };
            let other_q = if oq_new != 0 {
                if e.q[oo] != 0 {
                    extra.push(oq_new);
                    None
                } else {
                    e.q[oo] = oq_new;
                    Some(oq_new)
                }
            } else {
                None
            };
            if s_new != 0 {
                if e.d_scale != 0 {
                    extra.push(s_new);
                } else {
                    e.d_scale = s_new;
                }
            }
            let ns = !e.scale_valid;
            let na = ns && !e.amax_ready;
            e.scale_valid = true;
            e.amax_ready = false;
            let ret = TransientFp8Acquired {
                data: e.q[o],
                scale: e.d_scale,
                needs_amax: na,
                needs_scale: ns,
                needs_quant: need_q,
                other_q,
            };
            v.push(e);
            return (ret, extra);
        }
        let mut extra = Vec::new();
        let active_q = v.iter().filter(|e| e.q[0] != 0 || e.q[1] != 0).count();
        if active_q >= 12 {
            if let Some(pos) = v.iter().position(|e| e.q[0] != 0 || e.q[1] != 0) {
                extra.extend([v[pos].q[0], v[pos].q[1]].into_iter().filter(|&p| p != 0));
                v[pos].q = [0, 0];
            }
        }
        if v.len() >= 256 {
            let old = v.remove(0);
            extra.extend([old.d_scale, old.q[0], old.q[1]].into_iter().filter(|&p| p != 0));
        }
        let mut entry = TransientFp8Entry {
            src: data,
            elems,
            fmt,
            d_scale: s_new,
            scale_valid: true,
            amax_ready: false,
            q: [0, 0],
        };
        entry.q[o] = q;
        let other_q = if oq_new != 0 {
            entry.q[oo] = oq_new;
            Some(oq_new)
        } else {
            None
        };
        v.push(entry);
        TRANSIENT_ACTIVE.store(true, Ordering::Release);
        (
            TransientFp8Acquired {
                data: q,
                scale: s_new,
                needs_amax: true,
                needs_scale: true,
                needs_quant: true,
                other_q,
            },
            extra,
        )
    });
    for p in evicted {
        super::inner::free_managed(p as *mut std::ffi::c_void);
    }
    Some(res)
}

/// Acquire a transient BF16 cast buffer for `data[..elems]` (LRU-8 within step).
/// Returns `Some((buf16, needs_cast))` or `None` if allocation fails.
pub(crate) fn acquire_transient(data: u64, elems: usize) -> Option<(u64, bool)> {
    if data == 0 || elems == 0 {
        return None;
    }
    if TRANSIENT_ACTIVE.load(Ordering::Acquire) {
        let hit = with_transient(|v| {
            if let Some(pos) = v.iter().position(|&(d, n, _)| d == data && n == elems) {
                let entry = v.remove(pos);
                let buf = entry.2;
                v.push(entry);
                Some(buf)
            } else {
                None
            }
        });
        if let Some(buf) = hit {
            return Some((buf, false));
        }
    }
    let buf = super::inner::alloc_managed(elems * 2) as u64;
    if buf == 0 {
        return None;
    }
    let evicted = with_transient(|v| {
        let old = if v.len() >= TRANSIENT_CAP {
            Some(v.remove(0).2)
        } else {
            None
        };
        v.push((data, elems, buf));
        TRANSIENT_ACTIVE.store(true, Ordering::Release);
        old
    });
    if let Some(old_buf) = evicted
        && old_buf != 0
    {
        super::inner::free_managed(old_buf as *mut std::ffi::c_void);
    }
    Some((buf, true))
}

/// Drop all cached transient BF16 operand casts (step end / graph boundaries).
pub(crate) fn clear_transient() {
    if !TRANSIENT_ACTIVE.load(Ordering::Acquire) || !super::context::initialized() {
        return;
    }
    let drained = with_transient(std::mem::take);
    let drained_fp8 = with_transient_fp8(std::mem::take);
    TRANSIENT_ACTIVE.store(false, Ordering::Release);
    for (_, _, buf) in drained {
        if buf != 0 {
            super::inner::free_managed(buf as *mut std::ffi::c_void);
        }
    }
    for e in drained_fp8 {
        for p in [e.d_scale, e.q[0], e.q[1]].into_iter().filter(|&p| p != 0) {
            super::inner::free_managed(p as *mut std::ffi::c_void);
        }
    }
}

/// Register/invalidate FP8/MXFP8/NVFP4 quantized weight caches for a stored
/// (`bf16-split` / `bf16`) parameter that just stepped (no `buf16` allocation).
pub(crate) fn note_stored_param_stepped(data: u64, elems: usize) {
    if data == 0
        || elems == 0
        || !enabled()
        || crate::storage_dt::declared_gemm_dtype() == nsl_abi::wire::gemm_dtype::BF16
    {
        return;
    }
    let old = with_images(|map| match map.get_mut(&data) {
        Some(e) if e.elems == elems => {
            for m in &mut e.mx {
                m.valid = false;
            }
            for m in &mut e.fp8 {
                m.valid = false;
            }
            for m in &mut e.nvfp4 {
                m.valid = false;
            }
            None
        }
        _ => map.insert(
            data,
            Entry {
                elems,
                buf16: 0,
                valid: false,
                mx: Default::default(),
                fp8: Default::default(),
                nvfp4: Default::default(),
            },
        ),
    });
    if let Some(old) = old {
        EVICTIONS.fetch_add(1, Ordering::Relaxed);
        EVICTION_EPOCH.fetch_add(1, Ordering::AcqRel);
        free_buffers(&old);
    }
    ACTIVE.store(true, Ordering::Release);
}

// Diagnostic counters (relaxed; read by the gates and the teardown line).
// Process-wide, and deliberately so: `stats()` feeds one teardown line and the
// gates that prove the fast path ran, both of which ask a process question.
// Per-device counters would silently change what those numbers mean.
// `HITS` counts operand acquisitions served without a cast launch; `RECASTS`
// counts invalid->valid transitions (one per param per optimizer step, once
// warm); `EVICTIONS` counts entries dropped for ANY reason — free hook,
// write hook, or the same-pointer/different-length replacement in
// [`note_param_stepped`].
static HITS: AtomicU64 = AtomicU64::new(0);
static RECASTS: AtomicU64 = AtomicU64::new(0);
static EVICTIONS: AtomicU64 = AtomicU64::new(0);
/// Monotonic epoch bumped ONLY when a cached persistent buffer is actually
/// evicted/freed (`evict()` or length-changing replacement), NEVER on normal
/// `note_param_stepped` invalidation (which reuses the same persistent buffer
/// pointer in place). `graph_capture` snapshots this at capture time and
/// invalidates stale `CUgraphExec`s at `region_begin` whenever it advances.
pub(crate) static EVICTION_EPOCH: AtomicU64 = AtomicU64::new(0);
/// MXFP8 weight images served without quantizing / quantized (one per
/// parameter, direction and optimizer step once warm).
static MX_HITS: AtomicU64 = AtomicU64::new(0);
static MX_REQUANTS: AtomicU64 = AtomicU64::new(0);
/// Quantizations of an image that rode along with the other direction's
/// (one read of the weight for both; counted in `MX_REQUANTS` too).
static MX_PAIRED: AtomicU64 = AtomicU64::new(0);

/// `NSL_MX_DUAL_QUANT=0`: never pair a weight's two MXFP8 images (each
/// direction quantized by its own read, the behavior before pairing), nor a
/// shared operand's two (`mx_route::shared_new`). The bytes are the same
/// either way; the switch exists to time the difference and to check that it
/// is none.
pub(crate) fn mx_pairing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NSL_MX_DUAL_QUANT").ok().as_deref() != Some("0"))
}

/// `NSL_MATMUL_BF16_CAST_CACHE=0` kills the cache (fresh scratch every GEMM,
/// the pre-cache behavior). Same read-once discipline as the mode resolvers.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::matmul_config::config().cast_cache)
}

/// The fused AdamW step just moved (or is about to move — order within the
/// step does not matter, no GEMM runs between the mark and the launch) the
/// parameter at `data`. Registers it on first sight, marks its image stale
/// always.
///
/// Call sites MUST pass only device tensors that own their storage (see the
/// module doc's ownership gate) — this function cannot check that from a
/// raw pointer. Gated internally on BF16 mode, the kill switch, and the
/// refused composition (SR), so every other configuration stays zero-cost
/// and permanently un-armed.
pub(crate) fn note_param_stepped(data: u64, elems: usize) {
    if data == 0 || elems == 0 || !enabled() {
        return;
    }
    // bf16 parameter storage (`param_dtype=`): a stored parameter IS its bf16
    // image. Registered as an f32 parameter, its buffer would claim twice its
    // bytes, and `acquire_sub` could serve whatever follows it as an image.
    // The callers gate on f32; this is the backstop.
    if crate::param_storage::is_stored_data(data) || crate::os4_storage::is_os4_data(data) {
        crate::fatal::die(
            crate::fatal::Fatal::UnsupportedDtype,
            "bf16 cast cache: a compressed parameter (param_dtype=) was noted as a stepped f32 parameter",
        );
    }
    if super::cublas_inner::resolved_math_mode() != super::cublas_inner::CublasMathMode::Bf16 {
        return;
    }
    if super::cublas_inner::bf16_rounding() != super::cublas_inner::Bf16Rounding::Rne {
        return; // SR: per-launch dither is the contract; never cache.
    }
    let old = with_images(|map| {
        match map.get_mut(&data) {
            Some(e) if e.elems == elems => {
                // Reuses the same persistent buffer pointer in place:
                // intentionally does NOT bump `EVICTION_EPOCH`.
                e.valid = false;
                for m in &mut e.mx {
                    m.valid = false;
                }
                for m in &mut e.fp8 {
                    m.valid = false;
                }
                for m in &mut e.nvfp4 {
                    m.valid = false;
                }
                None
            }
            _ => {
                map.insert(
                    data,
                    Entry {
                        elems,
                        buf16: 0,
                        valid: false,
                        mx: Default::default(),
                        fp8: Default::default(),
                        nvfp4: Default::default(),
                    },
                )
            }
        }
    });
    if let Some(old) = old {
        EVICTIONS.fetch_add(1, Ordering::Relaxed);
        EVICTION_EPOCH.fetch_add(1, Ordering::AcqRel);
        free_buffers(&old);
    }
    ACTIVE.store(true, Ordering::Release);
}

/// Operand probe for `prepare_bf16_operands`. `Some((buf16, needs_cast))`
/// means the operand is a registered parameter: use `buf16` as the GEMM's
/// bf16 operand, DO NOT free it, and issue a cast into it first iff
/// `needs_cast`. `None` means take the fresh-scratch path.
///
/// Marks the entry valid on the `needs_cast` handoff. That is coherent only
/// because the caller launches the cast unconditionally on the flag with no
/// bail-out in between, and no other GEMM can interleave (single-threaded
/// GPU work) — any future early return between `acquire` and the cast
/// launch would strand a permanently-valid stale image, so keep the launch
/// adjacent to the probe.
pub(crate) fn acquire(data: u64, elems: usize) -> Option<(u64, bool)> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    // First pass under the lock: identify, and detect a missing image.
    // `?` cannot cross the closure, so the three outcomes come back as a
    // value and the early returns happen outside it.
    enum Probe {
        Miss,
        Ready(u64, bool),
        NeedsImage,
    }
    match with_images(|map| {
        let Some(e) = map.get_mut(&data) else {
            return Probe::Miss;
        };
        if e.elems != elems {
            return Probe::Miss;
        }
        if e.buf16 != 0 {
            let needs = !e.valid;
            e.valid = true;
            if needs {
                RECASTS.fetch_add(1, Ordering::Relaxed);
            } else {
                HITS.fetch_add(1, Ordering::Relaxed);
            }
            return Probe::Ready(e.buf16, needs);
        }
        Probe::NeedsImage
    }) {
        Probe::Miss => return None,
        Probe::Ready(buf16, needs) => return Some((buf16, needs)),
        Probe::NeedsImage => {}
    }
    // Image not allocated yet. Allocate WITHOUT the lock (alloc_managed's
    // OOM recovery may re-enter the free hook), then install. If the entry
    // changed meanwhile (free hook, replacement), release the fresh buffer
    // rather than trusting a stale view of the entry.
    let fresh = {
        let _pg = super::caching_allocator::PoolGuard::new(
            super::caching_allocator::AllocPool::Persistent,
        );
        let _sg = super::caching_allocator::SurfaceGuard::new(
            super::caching_allocator::SurfaceTag::Weights,
        );
        super::inner::alloc_managed(elems * 2) as u64
    };
    if fresh == 0 {
        return None;
    }
    let install = with_images(|map| match map.get_mut(&data) {
        Some(e) if e.elems == elems && e.buf16 == 0 => {
            e.buf16 = fresh;
            e.valid = true;
            true
        }
        _ => false,
    });
    if install {
        RECASTS.fetch_add(1, Ordering::Relaxed);
        Some((fresh, true))
    } else {
        super::inner::free_managed(fresh as *mut std::ffi::c_void);
        None
    }
}

/// A bf16 image of `elems` f32 elements starting at `data`, where `data` lies
/// INSIDE a registered parameter (a sub-view: the fused LM head's vocabulary
/// chunks of the tied embedding pass `embed + chunk_start * hidden`).
/// [`acquire`] misses those (its key is the parameter's base and length) and
/// the GEMM would cast the chunk into scratch on every call.
///
/// Unlike [`acquire`] this makes the WHOLE parent image valid itself — casting
/// all of the parent when it is stale — before returning `image + offset`, so
/// an image is never marked valid with only part of it cast. Returns `None`
/// when no registered parameter contains the range.
pub(crate) fn acquire_sub(data: u64, elems: usize) -> Option<u64> {
    if !ACTIVE.load(Ordering::Acquire) || data == 0 || elems == 0 {
        return None;
    }
    let bytes = elems as u64 * 4;
    let parent = with_images(|map| {
        map.iter()
            .find(|(base, e)| {
                **base <= data && data + bytes <= **base + e.elems as u64 * 4 && (data - **base).is_multiple_of(4)
            })
            .map(|(base, e)| (*base, e.elems))
    })?;
    let (base, parent_elems) = parent;
    // The whole parent's image, through the ordinary protocol: `acquire`
    // marks it valid on the `needs_cast` hand-off and the cast follows at once.
    let (buf, needs_cast) = acquire(base, parent_elems)?;
    if needs_cast {
        super::gpu_cast_raw_f32_to_bf16(base, buf, parent_elems);
    }
    Some(buf + (data - base) / 2)
}

/// Drop the entry for `data` (if any) and free its image. Wired into
/// `free_managed`'s top, the device-write transport helpers, and the
/// in-place-write externs; self-gating (one relaxed load) when the cache
/// never armed, so hot paths pay nothing outside BF16 mode.
#[inline]
pub(crate) fn evict(data: u64) {
    if data == 0 {
        return;
    }
    if TRANSIENT_ACTIVE.load(Ordering::Acquire) {
        let mut stale = Vec::new();
        with_transient(|v| {
            let mut i = 0;
            while i < v.len() {
                if v[i].0 == data {
                    stale.push(v.remove(i).2);
                } else {
                    i += 1;
                }
            }
        });
        let mut stale_fp8 = Vec::new();
        with_transient_fp8(|v| {
            let mut i = 0;
            while i < v.len() {
                if v[i].src == data {
                    let e = v.remove(i);
                    stale_fp8.extend([e.d_scale, e.q[0], e.q[1]].into_iter().filter(|&p| p != 0));
                } else {
                    i += 1;
                }
            }
        });
        for buf in stale {
            if buf != 0 {
                super::inner::free_managed(buf as *mut std::ffi::c_void);
            }
        }
        for p in stale_fp8 {
            super::inner::free_managed(p as *mut std::ffi::c_void);
        }
    }
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let removed = with_images(|map| map.remove(&data));
    if let Some(e) = removed {
        EVICTIONS.fetch_add(1, Ordering::Relaxed);
        EVICTION_EPOCH.fetch_add(1, Ordering::AcqRel);
        // Free-after-enqueue is safe by the process stream invariant (see
        // Bf16Scratch::drop); the nested free-hook probe finds no entry for
        // an image pointer and falls straight through.
        free_buffers(&e);
    }
}

/// What [`acquire_mx`] hands out.
pub(crate) struct MxAcquired {
    /// The image for the direction asked for: E4M3 data and block scales.
    pub(crate) data: u64,
    pub(crate) scales: u64,
    /// The image was stale (or new): quantize into it at once.
    pub(crate) needs_quant: bool,
    /// With `needs_quant`, when the other direction's image exists and is
    /// stale too (after every optimizer step, once both have been used):
    /// that image's `(data, scales)`, already marked valid, to fill from the
    /// same read of the weight (`mx_quant::quant_both`).
    pub(crate) other: Option<(u64, u64)>,
}

/// The MXFP8 image of the registered parameter at `data` (`elems` f32
/// elements) for direction `orient`. `data_bytes` / `scale_bytes` size a
/// first allocation. As [`acquire`], the entry is marked valid on the
/// `needs_quant` hand-off, so the caller must launch the quantizer into the
/// image (and into `other`, when given) at once. `None`: not a registered
/// parameter (or allocation failed); quantize into scratch.
pub(crate) fn acquire_mx(
    data: u64,
    elems: usize,
    orient: MxOrient,
    data_bytes: usize,
    scale_bytes: usize,
) -> Option<MxAcquired> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let o = orient as usize;
    enum Probe {
        Miss,
        Ready(MxAcquired),
        NeedsImage,
    }
    match with_images(|map| {
        let Some(e) = map.get_mut(&data) else {
            return Probe::Miss;
        };
        if e.elems != elems {
            return Probe::Miss;
        }
        let m = &mut e.mx[o];
        if m.data != 0 {
            let needs = !m.valid;
            m.valid = true;
            let (d, s) = (m.data, m.scales);
            if !needs {
                MX_HITS.fetch_add(1, Ordering::Relaxed);
                return Probe::Ready(MxAcquired {
                    data: d,
                    scales: s,
                    needs_quant: false,
                    other: None,
                });
            }
            MX_REQUANTS.fetch_add(1, Ordering::Relaxed);
            let other = &mut e.mx[1 - o];
            let other = (mx_pairing() && other.data != 0 && !other.valid).then(|| {
                other.valid = true;
                MX_REQUANTS.fetch_add(1, Ordering::Relaxed);
                MX_PAIRED.fetch_add(1, Ordering::Relaxed);
                (other.data, other.scales)
            });
            return Probe::Ready(MxAcquired {
                data: d,
                scales: s,
                needs_quant: true,
                other,
            });
        }
        Probe::NeedsImage
    }) {
        Probe::Miss => return None,
        Probe::Ready(a) => return Some(a),
        Probe::NeedsImage => {}
    }
    // Allocate without the lock (see `acquire`), then install if the entry
    // is still this parameter's and the image still missing.
    let (d, s) = {
        let _pg = super::caching_allocator::PoolGuard::new(
            super::caching_allocator::AllocPool::Persistent,
        );
        let _sg = super::caching_allocator::SurfaceGuard::new(
            super::caching_allocator::SurfaceTag::Weights,
        );
        (
            super::inner::alloc_managed(data_bytes) as u64,
            super::inner::alloc_managed(scale_bytes) as u64,
        )
    };
    if d == 0 || s == 0 {
        for p in [d, s].into_iter().filter(|&p| p != 0) {
            super::inner::free_managed(p as *mut std::ffi::c_void);
        }
        return None;
    }
    let install = with_images(|map| match map.get_mut(&data) {
        Some(e) if e.elems == elems && e.mx[o].data == 0 => {
            e.mx[o] = MxImage {
                data: d,
                scales: s,
                valid: true,
            };
            true
        }
        _ => false,
    });
    if install {
        MX_REQUANTS.fetch_add(1, Ordering::Relaxed);
        Some(MxAcquired {
            data: d,
            scales: s,
            needs_quant: true,
            other: None,
        })
    } else {
        super::inner::free_managed(d as *mut std::ffi::c_void);
        super::inner::free_managed(s as *mut std::ffi::c_void);
        None
    }
}

/// MXFP8 image quantizations that shared a read with the other direction's.
pub(crate) fn mx_paired() -> u64 {
    MX_PAIRED.load(Ordering::Relaxed)
}

/// (MXFP8 image hits, quantizations).
pub(crate) fn mx_stats() -> (u64, u64) {
    (
        MX_HITS.load(Ordering::Relaxed),
        MX_REQUANTS.load(Ordering::Relaxed),
    )
}

/// (hits, recasts, evictions) — see the counter docs.
pub(crate) fn stats() -> (u64, u64, u64) {
    (
        HITS.load(Ordering::Relaxed),
        RECASTS.load(Ordering::Relaxed),
        EVICTIONS.load(Ordering::Relaxed),
    )
}

/// Test-only reset: drop every entry and image, clear counters, disarm the
/// fast path. Lets gates in one process not see each other's registrations.
// Gated on `test-hooks` ALONE, matching the two callers in `cuda/mod.rs`
// (`#[cfg(all(feature = "cuda", feature = "test-hooks"))]`). It used to read
// `any(test, feature = "test-hooks")`, which is a WIDER condition than its
// use: `cargo test --features cuda` (no test-hooks) compiled the function --
// `test` is on for a lib-test build -- but not the callers, so #588's
// `dead_code = deny` failed the "CUDA feature" CI job on main. The module is
// already `#[cfg(feature = "cuda")]`, so that axis needs no repeating here.
#[cfg(feature = "test-hooks")]
pub(crate) fn reset_for_test() {
    // No context, no images: the map lives on one, and reaching for it here
    // would force CUDA initialisation from a reset hook — which aborts on a
    // machine with no driver, where the old process static simply cleared.
    if !super::context::initialized() {
        ACTIVE.store(false, Ordering::Release);
        HITS.store(0, Ordering::Relaxed);
        RECASTS.store(0, Ordering::Relaxed);
        EVICTIONS.store(0, Ordering::Relaxed);
        MX_HITS.store(0, Ordering::Relaxed);
        MX_REQUANTS.store(0, Ordering::Relaxed);
        return;
    }
    let drained: Vec<Entry> =
        with_images(|map| std::mem::take(map).into_values().collect());
    ACTIVE.store(false, Ordering::Release);
    if !drained.is_empty() {
        EVICTION_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    for e in drained {
        free_buffers(&e);
    }
    HITS.store(0, Ordering::Relaxed);
    RECASTS.store(0, Ordering::Relaxed);
    EVICTIONS.store(0, Ordering::Relaxed);
    MX_HITS.store(0, Ordering::Relaxed);
    MX_REQUANTS.store(0, Ordering::Relaxed);
}

/// Acquire or allocate a cached FP8 weight image for a registered parameter.
pub(crate) fn acquire_fp8(
    data: u64,
    elems: usize,
    orient: MxOrient,
    data_bytes: usize,
    scale_bytes: usize,
) -> Option<MxAcquired> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let o = orient as usize;
    enum Probe {
        Miss,
        Ready(MxAcquired),
        NeedsImage,
    }
    match with_images(|map| {
        let Some(e) = map.get_mut(&data) else {
            return Probe::Miss;
        };
        if e.elems != elems {
            return Probe::Miss;
        }
        let m = &mut e.fp8[o];
        if m.data != 0 {
            let needs = !m.valid;
            m.valid = true;
            let (d, s) = (m.data, m.scales);
            if !needs {
                return Probe::Ready(MxAcquired {
                    data: d,
                    scales: s,
                    needs_quant: false,
                    other: None,
                });
            }
            let other = &mut e.fp8[1 - o];
            let other = (other.data != 0 && !other.valid).then(|| {
                other.valid = true;
                (other.data, other.scales)
            });
            return Probe::Ready(MxAcquired {
                data: d,
                scales: s,
                needs_quant: true,
                other,
            });
        }
        Probe::NeedsImage
    }) {
        Probe::Miss => return None,
        Probe::Ready(a) => return Some(a),
        Probe::NeedsImage => {}
    }
    let (d, s) = {
        let _pg = super::caching_allocator::PoolGuard::new(
            super::caching_allocator::AllocPool::Persistent,
        );
        let _sg = super::caching_allocator::SurfaceGuard::new(
            super::caching_allocator::SurfaceTag::Weights,
        );
        (
            super::inner::alloc_managed(data_bytes) as u64,
            super::inner::alloc_managed(scale_bytes) as u64,
        )
    };
    if d == 0 || s == 0 {
        for p in [d, s].into_iter().filter(|&p| p != 0) {
            super::inner::free_managed(p as *mut std::ffi::c_void);
        }
        return None;
    }
    let installed = with_images(|map| match map.get_mut(&data) {
        Some(e) if e.elems == elems && e.fp8[o].data == 0 => {
            e.fp8[o] = MxImage {
                data: d,
                scales: s,
                valid: true,
            };
            true
        }
        _ => false,
    });
    if installed {
        Some(MxAcquired {
            data: d,
            scales: s,
            needs_quant: true,
            other: None,
        })
    } else {
        super::inner::free_managed(d as *mut std::ffi::c_void);
        super::inner::free_managed(s as *mut std::ffi::c_void);
        None
    }
}

/// What [`acquire_nvfp4`] returns.
pub(crate) struct Nvfp4Acquired {
    pub(crate) data: u64,
    pub(crate) scales: u64,
    pub(crate) global_scale: f32,
    pub(crate) needs_quant: bool,
}

/// Acquire or allocate a cached Blackwell NVFP4 weight image for a registered parameter.
pub(crate) fn acquire_nvfp4(
    data: u64,
    elems: usize,
    orient: MxOrient,
    data_bytes: usize,
    scale_bytes: usize,
) -> Option<Nvfp4Acquired> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let o = orient as usize;
    enum Probe {
        Miss,
        Ready(Nvfp4Acquired),
        NeedsImage,
    }
    match with_images(|map| {
        let Some(e) = map.get_mut(&data) else {
            return Probe::Miss;
        };
        if e.elems != elems {
            return Probe::Miss;
        }
        let m = &mut e.nvfp4[o];
        if m.data != 0 {
            let needs = !m.valid;
            m.valid = true;
            return Probe::Ready(Nvfp4Acquired {
                data: m.data,
                scales: m.scales,
                global_scale: m.global_scale,
                needs_quant: needs,
            });
        }
        Probe::NeedsImage
    }) {
        Probe::Miss => return None,
        Probe::Ready(a) => return Some(a),
        Probe::NeedsImage => {}
    }
    let (d, s) = {
        let _pg = super::caching_allocator::PoolGuard::new(
            super::caching_allocator::AllocPool::Persistent,
        );
        let _sg = super::caching_allocator::SurfaceGuard::new(
            super::caching_allocator::SurfaceTag::Weights,
        );
        (
            super::inner::alloc_managed(data_bytes) as u64,
            super::inner::alloc_managed(scale_bytes) as u64,
        )
    };
    if d == 0 || s == 0 {
        for p in [d, s].into_iter().filter(|&p| p != 0) {
            super::inner::free_managed(p as *mut std::ffi::c_void);
        }
        return None;
    }
    let installed = with_images(|map| match map.get_mut(&data) {
        Some(e) if e.elems == elems && e.nvfp4[o].data == 0 => {
            e.nvfp4[o] = Nvfp4Image {
                data: d,
                scales: s,
                global_scale: 1.0,
                valid: true,
            };
            true
        }
        _ => false,
    });
    if installed {
        Some(Nvfp4Acquired {
            data: d,
            scales: s,
            global_scale: 1.0,
            needs_quant: true,
        })
    } else {
        super::inner::free_managed(d as *mut std::ffi::c_void);
        super::inner::free_managed(s as *mut std::ffi::c_void);
        None
    }
}

/// Record the computed level-2 global tensor scale for a cached NVFP4 weight image.
pub(crate) fn set_nvfp4_global_scale(data: u64, orient: MxOrient, global_scale: f32) {
    let o = orient as usize;
    with_images(|map| {
        if let Some(e) = map.get_mut(&data) {
            e.nvfp4[o].global_scale = global_scale;
        }
    });
}

/// Release every cached weight image buffer on the active CUDA device.
/// Called during `nsl_cuda_shutdown()` before the allocator tears down.
pub(crate) fn clear_all() {
    if !super::context::initialized() {
        return;
    }
    clear_transient();
    ACTIVE.store(false, Ordering::Release);
    let drained = with_images(std::mem::take);
    for (_, entry) in drained {
        free_buffers(&entry);
    }
}

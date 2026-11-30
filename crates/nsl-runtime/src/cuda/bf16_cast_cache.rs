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
//! ## Compositions REFUSED (registration declines, whole run stays eager)
//!
//! * **`--cuda-graphs`**: a cache hit records no cast op, so the bf16 image
//!   address appears in NO verified record — only inside the captured
//!   graph's GemmEx node. A mid-window evict could then free memory a
//!   captured graph still reads, with `mismatches=0` (the exact HookOutcome
//!   failure shape, reincarnated); and any out-of-region GEMM (an in-run
//!   val forward) relocates the recast, burning capture attempts until
//!   regions go permanently eager. Until the cache can taint affected
//!   regions on evict, the two features do not compose — same rule as SR.
//! * **`NSL_MATMUL_BF16_ROUND=sr`**: rng_state.rs documents per-LAUNCH
//!   re-dithering as SR's contract (forward and dgrad deliberately draw
//!   independent dithers). A cached image would freeze one dither per step
//!   and share it across every GEMM in the window, changing the estimator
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
//!    writes (`nsl_tensor_set`, `_set_compound`, `_set_element`,
//!    `_slice_assign`) refuse a device tensor before writing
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
    /// Element count of the parameter. A lookup with a different count (a
    /// sub-view GEMM, or a recycled pointer that slipped registration) is a
    /// MISS, not a resize — resizing on lookup would let a stale image
    /// masquerade under a new shape.
    elems: usize,
    /// Persistent bf16 image (`elems * 2` bytes), allocated on first use so
    /// parameters that never feed a bf16 GEMM (norm scales, biases) cost
    /// nothing. Null until then.
    buf16: u64,
    /// False = theta has moved since the image was last cast; the next
    /// acquire re-casts.
    valid: bool,
    /// MXFP8 images of the same parameter, one per K direction
    /// ([`MxOrient`]): allocated on first use, invalidated with `valid` by
    /// every path that stales the bf16 image, freed with it.
    mx: [MxImage; 2],
}

/// An MXFP8 image (`crate::mxfp8`): E4M3 data and its block scales.
#[derive(Clone, Copy, Default)]
struct MxImage {
    data: u64,
    scales: u64,
    valid: bool,
}

/// Which K direction an MXFP8 weight image is quantized along. A weight
/// `W [d_in, d_out]` feeds the forward with K = d_in (the image is the
/// transpose, blocks along each column of W) and the input gradient with
/// K = d_out (blocks along each row of W).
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
fn enabled() -> bool {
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
/// refused compositions (graphs, SR), so every other configuration stays
/// zero-cost and permanently un-armed.
pub(crate) fn note_param_stepped(data: u64, elems: usize) {
    if data == 0 || elems == 0 || !enabled() {
        return;
    }
    // bf16 parameter storage (`param_dtype=`): a stored parameter IS its bf16
    // image. Registered as an f32 parameter, its buffer would claim twice its
    // bytes, and `acquire_sub` could serve whatever follows it as an image.
    // The callers gate on f32; this is the backstop.
    if crate::param_storage::is_stored_data(data) {
        crate::fatal::die(
            crate::fatal::Fatal::UnsupportedDtype,
            "bf16 cast cache: a bf16-stored parameter (param_dtype=) was noted as a stepped f32 parameter",
        );
    }
    if super::cublas_inner::resolved_math_mode() != super::cublas_inner::CublasMathMode::Bf16 {
        return;
    }
    if super::cublas_inner::bf16_rounding() != super::cublas_inner::Bf16Rounding::Rne {
        return; // SR: per-launch dither is the contract; never cache.
    }
    if super::graph_capture::enabled() {
        // Hit-path GEMMs record no cast op, so a captured graph would be the
        // only holder of the image address — see the module doc. Refuse, and
        // say so once: a silent refusal would read as "the cache is broken"
        // in an A/B that composed the two.
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            crate::nsl_log!(WARN, "bf16-cast-cache", 
                "[bf16-cast-cache] disabled: --cuda-graphs is active (a cached \
                 image's address is pinned only inside captured graphs; evict \
                 would free memory a replay still reads). Use one or the other."
            );
        }
        return;
    }
    let old = with_images(|map| {
        match map.get_mut(&data) {
            Some(e) if e.elems == elems => {
                e.valid = false;
                for m in &mut e.mx {
                    m.valid = false;
                }
                None
            }
            _ => {
                // New registration, or the same pointer reincarnated with a
                // different length (freed + recycled into a differently-sized
                // param without the free hook seeing it, or a reshaped
                // model). Replace wholesale; the displaced images are an
                // eviction and are freed outside the lock.
                map.insert(
                    data,
                    Entry {
                        elems,
                        buf16: 0,
                        valid: false,
                        mx: Default::default(),
                    },
                )
            }
        }
    });
    if let Some(old) = old {
        EVICTIONS.fetch_add(1, Ordering::Relaxed);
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
    let fresh = super::inner::alloc_managed(elems * 2) as u64;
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
    if !ACTIVE.load(Ordering::Acquire) || data == 0 {
        return;
    }
    let removed = with_images(|map| map.remove(&data));
    if let Some(e) = removed {
        EVICTIONS.fetch_add(1, Ordering::Relaxed);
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
    let d = super::inner::alloc_managed(data_bytes) as u64;
    let s = super::inner::alloc_managed(scale_bytes) as u64;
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
    for e in drained {
        free_buffers(&e);
    }
    HITS.store(0, Ordering::Relaxed);
    RECASTS.store(0, Ordering::Relaxed);
    EVICTIONS.store(0, Ordering::Relaxed);
    MX_HITS.store(0, Ordering::Relaxed);
    MX_REQUANTS.store(0, Ordering::Relaxed);
}

//! GPU caching allocator — PyTorch-style block splitting/coalescing pool.
//!
//! Replaces the old power-of-2 bucketed pool with a segment-based allocator
//! that dramatically reduces `cuMemAlloc` syscalls and internal fragmentation.
//!
//! Design:
//! - Three pool-aware size classes:
//!   - Small (≤1 MiB): 512 B aligned, 2 MiB segments
//!   - Persistent (>1 MiB) and medium transient (1 MiB..=32 MiB): 64 KiB aligned, 20 MiB segments
//!   - Large transient (>32 MiB): 512 KiB aligned, 20 MiB segments
//! - Segments are large `cuMemAlloc` regions subdivided into Blocks
//! - Free blocks tracked in BTreeSet for O(log n) best-fit search
//! - Adjacent free blocks coalesce on free (O(1) linked-list merge)
//! - Fully-free segments released to driver on drain

use std::collections::{BTreeSet, HashMap};
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex};

/// Leak-hunt trace: `NSL_DEBUG_MEM_TRACE=1` prints every block handout and
/// free with its pointer and op context. Diffing A/F events isolates which
/// specific allocations strand (the per-context summary only gives counts).
pub(crate) fn mem_trace_on() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var("NSL_DEBUG_MEM_TRACE").ok().as_deref() == Some("1"));
    *ON
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Allocation pool tag — persistent allocations (model weights, optimizer states)
/// live in their own segments, preventing transient per-step intermediates from
/// fragmenting persistent memory and blocking segment release on drain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AllocPool {
    /// Model weights, optimizer moment buffers, DataLoader tensors.
    /// These segments are never released by drain_all.
    Persistent,
    /// Forward/backward intermediates, gradients, temporaries.
    /// These segments are released by drain_all when fully free.
    Transient,
}

/// Surface tag — attributes VRAM to a training-loop surface for the
/// peak-VRAM report (P0.1 pretraining memory reduction). Parallel to
/// `AllocPool`: captured from a thread-local at alloc time, purely
/// observational — it never affects placement or reuse decisions.
///
/// Discriminants are the FFI wire values of `nsl_gpu_set_alloc_surface` /
/// `nsl_gpu_get_alloc_surface` and MUST stay in sync with the codegen-side
/// constants in `nsl-codegen/src/stmt.rs` (train-block brackets).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceTag {
    // The discriminants are the wire values codegen emits for
    // `nsl_gpu_set_alloc_surface`, declared once in `nsl_abi::wire::surface`
    // (roadmap A3).
    Other = wire::SURFACE_OTHER,
    Weights = wire::SURFACE_WEIGHTS,
    OptimM = wire::SURFACE_OPTIM_M,
    OptimV = wire::SURFACE_OPTIM_V,
    MPartial = wire::SURFACE_M_PARTIAL,
    Grads = wire::SURFACE_GRADS,
    Activations = wire::SURFACE_ACTIVATIONS,
    AttnWorkspace = wire::SURFACE_ATTN_WORKSPACE,
}

/// Number of `SurfaceTag` variants (array size for per-surface counters).
pub use nsl_abi::wire::surface::NUM_SURFACES;
use nsl_abi::wire::surface as wire;

impl SurfaceTag {
    /// All variants in discriminant order (report row order).
    pub const ALL: [SurfaceTag; NUM_SURFACES] = [
        SurfaceTag::Other,
        SurfaceTag::Weights,
        SurfaceTag::OptimM,
        SurfaceTag::OptimV,
        SurfaceTag::MPartial,
        SurfaceTag::Grads,
        SurfaceTag::Activations,
        SurfaceTag::AttnWorkspace,
    ];

    /// Human-readable name used by the memory reports.
    pub fn name(self) -> &'static str {
        match self {
            SurfaceTag::Other => "other",
            SurfaceTag::Weights => "weights",
            SurfaceTag::OptimM => "optim_m",
            SurfaceTag::OptimV => "optim_v",
            SurfaceTag::MPartial => "m_partial",
            SurfaceTag::Grads => "grads",
            SurfaceTag::Activations => "activations",
            SurfaceTag::AttnWorkspace => "attn_workspace",
        }
    }

    /// Decode an FFI byte. Unknown values map to `Other` (never panics —
    /// this sits on the allocation hot path).
    pub fn from_u8(v: u8) -> SurfaceTag {
        match v {
            1 => SurfaceTag::Weights,
            2 => SurfaceTag::OptimM,
            3 => SurfaceTag::OptimV,
            4 => SurfaceTag::MPartial,
            5 => SurfaceTag::Grads,
            6 => SurfaceTag::Activations,
            7 => SurfaceTag::AttnWorkspace,
            _ => SurfaceTag::Other,
        }
    }
}

/// Per-surface byte counters, updated under the allocator lock wherever
/// `allocated_bytes` changes.
#[derive(Clone, Copy, Debug, Default)]
pub struct SurfaceCounters {
    /// Bytes currently allocated to this surface.
    pub current_bytes: usize,
    /// High-water mark of `current_bytes` (this surface's own peak).
    pub peak_bytes: usize,
    /// Bytes attributed to this surface at the moment the GLOBAL allocated
    /// peak was last set — the per-surface decomposition of peak VRAM.
    pub at_global_peak_bytes: usize,
}

// the pooled-block state the allocator does not enter yet
#[allow(dead_code)]
/// The mechanism by which a device VRAM allocation was obtained. Every
/// device allocation — pooled block, stream-ordered async, or direct
/// `cuMemAlloc_v2` region — carries one so the memory report and peak
/// decomposition cover the whole process, not just the caching pool (A1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationLifetime {
    /// A splittable/coalescible block from the caching pool (`alloc_managed`).
    Pooled,
    /// A stream-ordered `cuMemAllocAsync` allocation (`NSL_ASYNC_ALLOC=1`).
    Async,
    /// A direct `cuMemAlloc_v2` region outside the pool: the M36 slab, the
    /// paged-KV pools, and flash-attention scratch workspaces.
    DirectDevice,
}

/// Attribution for one device allocation — the single
/// accounting record every VRAM allocation flows through (A1). For pooled
/// blocks the surface/pool live on the `Block` itself; async and direct
/// allocations keep an `AllocationMetadata` in the allocator's
/// `external_allocs` side table so their bytes still reach the surface
/// counters, the global peak, and the allocation-count gates.
#[derive(Clone, Copy, Debug)]
pub struct AllocationMetadata {
    pub surface: SurfaceTag,
    pub pool: AllocPool,
    pub bytes: usize,
    pub lifetime: AllocationLifetime,
}

/// Aggregate view of the live external (non-pooled) allocations for the
/// memory report — see [`CachingAllocator::external_summary`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ExternalSummary {
    /// Bytes held by stream-ordered `cuMemAllocAsync` allocations.
    pub async_bytes: usize,
    /// Bytes held by direct `cuMemAlloc_v2` regions (slab, paged KV, attn
    /// workspaces).
    pub direct_bytes: usize,
    /// External bytes tagged to the persistent pool.
    pub persistent_bytes: usize,
    /// Total live external allocations.
    pub total_count: usize,
}

/// Small/medium pool boundary (1 MiB).
const SMALL_THRESHOLD: usize = 1 << 20;
/// Medium/large transient boundary (32 MiB).
const MEDIUM_THRESHOLD: usize = 32 << 20;
/// Alignment for small allocations (≤ 1 MiB).
const SMALL_ALIGNMENT: usize = 512;
/// Alignment for persistent allocations > 1 MiB and medium transient allocations (1 MiB..=32 MiB).
const MEDIUM_ALIGNMENT: usize = 64 << 10; // 64 KiB
/// Alignment for large transient allocations (> 32 MiB).
const LARGE_ALIGNMENT: usize = 512 << 10; // 512 KiB
/// Default segment size for small pool growth.
const SMALL_SEGMENT_SIZE: usize = 2 << 20; // 2 MiB
/// Default segment size for medium/large pool growth.
const LARGE_SEGMENT_SIZE: usize = 20 << 20; // 20 MiB
/// Minimum remainder size to justify splitting a block (small pool).
const SMALL_MIN_SPLIT: usize = 512;
/// Minimum remainder size to justify splitting a block (medium/large pool).
const MEDIUM_MIN_SPLIT: usize = 64 << 10; // 64 KiB
/// Step-boundary release policy ([`CachingAllocator::drain_if_bloated`]): the
/// pool may hold this much more than the last window's peak before its idle
/// transient segments go back to the driver...
const BLOAT_FLOOR_BYTES: usize = 1 << 30; // 1 GiB
/// ...or this fraction (1/BLOAT_DIVISOR) of that window's transient demand,
/// whichever is larger.
const BLOAT_DIVISOR: usize = 2;

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

/// A contiguous sub-region within a Segment. Blocks form a doubly-linked list
/// ordered by GPU address within their parent segment.
struct Block {
    /// Device pointer to the start of this block.
    ptr: *mut c_void,
    /// Total size of this block in bytes (may exceed requested size).
    size: usize,
    /// Size the user actually requested (for fragmentation stats).
    requested_size: usize,
    /// True if this block is currently handed out to a caller.
    allocated: bool,
    /// Previous block in the same segment (null if first).
    prev: *mut Block,
    /// Next block in the same segment (null if last).
    next: *mut Block,
    /// Index into `CachingAllocator::segments`.
    segment_idx: usize,
    /// CUDA op context captured when the block was handed out.
    context: String,
    /// Pool tag inherited from parent segment.
    pool: AllocPool,
    /// Surface tag captured from the thread-local at hand-out (P0.1
    /// per-surface VRAM accounting). Meaningful only while `allocated`.
    surface: SurfaceTag,
    /// Pool REQUESTED at hand-out, for accounting only.
    ///
    /// Distinct from `pool` above, which identifies the parent SEGMENT and must
    /// not be reassigned — the free-list search matches on it, and every block
    /// in a segment shares it. But the best-fit search falls back to any pool
    /// when the same-pool free list is exhausted, so a Transient request can be
    /// served out of a Persistent segment. Keying accounting off `pool` would
    /// then tag a transient block persistent, and `num_allocs_persistent` would
    /// subtract a real strand — under memory pressure, which is exactly when a
    /// leak matters. Refreshed on every hand-out, like `surface`.
    alloc_pool: AllocPool,
}

/// SAFETY: Block contains raw pointers to GPU memory and sibling Blocks.
/// All access is guarded by the owning device's allocator mutex
/// (`CudaContext::allocator`).
unsafe impl Send for Block {}

/// A single `cuMemAlloc_v2` region, subdivided into one or more Blocks.
struct Segment {
    /// Base device pointer returned by `cuMemAlloc_v2`.
    base_ptr: *mut c_void,
    /// Total bytes allocated from the driver.
    total_size: usize,
    /// Head of the block linked list.
    blocks_head: *mut Block,
    /// Number of currently-allocated blocks. When 0, the segment is idle.
    allocated_count: usize,
    /// Whether this is a small-pool or large-pool segment.
    is_small: bool,
    /// Pool tag — controls whether drain_all releases this segment.
    pool: AllocPool,
}

unsafe impl Send for Segment {}

/// Key for the free-list BTreeSet. Ordered by (size ASC, ptr ASC) so
/// `range(key..)` yields the smallest block that satisfies the request.
#[derive(Eq, PartialEq, Clone, Copy)]
struct FreeBlockKey {
    size: usize,
    ptr: usize,
}

impl Ord for FreeBlockKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.size.cmp(&other.size).then(self.ptr.cmp(&other.ptr))
    }
}

impl PartialOrd for FreeBlockKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Allocation statistics.
#[derive(Clone, Debug, Default)]
pub struct AllocStats {
    pub num_allocs: usize,
    /// Of `num_allocs`, how many live blocks were requested while the
    /// thread-local pool was `AllocPool::Persistent`.
    ///
    /// READ THE CAVEAT BEFORE USING THIS TO EXCUSE A LEAK. Persistent is not a
    /// synonym for "benign cache". It is a mode flip, and codegen leaves it set
    /// across far more than the caches:
    ///   - `stmt.rs` sets Persistent before the epoch loop, Transient at the top
    ///     of each step body, and Persistent again at the END of every step —
    ///     so the back-edge re-enters the batch loop with it still set, and
    ///     DataLoader batch tensors are allocated Persistent every step;
    ///   - epoch callbacks run under it;
    ///   - there is no reset after the train block, so EVERYTHING afterwards
    ///     (eval, generation, a second model) is Persistent;
    ///   - optimizer m/v moments, `m_partial` and grad-accum buffers are
    ///     Persistent by design, and their teardown walks index lists — a buffer
    ///     allocated but never pushed leaks param-sized VRAM.
    /// Genuinely-never-freed caches (`upload_meta_i64_cached`, the strided-copy
    /// planner's offset tables, CFIE's KV and weight pools) are a SUBSET.
    ///
    /// So subtracting this is sound only for a fixture that never enters a train
    /// block. `view_chain_leak_gate` qualifies (its models are constructed and
    /// called, never trained) and its absolute pin was reading three 16-byte
    /// metadata vectors as a strand. Do NOT copy that subtraction into a gate
    /// whose fixture trains: there it would drive the leak count toward zero by
    /// construction and the gate would go permanently, silently green.
    pub num_allocs_persistent: usize,
    pub num_free_blocks: usize,
    pub allocated_bytes: usize,
    pub reserved_bytes: usize,
    pub peak_allocated_bytes: usize,
    pub peak_reserved_bytes: usize,
    pub num_driver_allocs: usize,
    pub num_driver_frees: usize,
    pub num_cache_hits: usize,
    pub num_cache_misses: usize,
    pub num_splits: usize,
    pub num_coalesces: usize,
    pub internal_fragmentation_bytes: usize,
    /// Cumulative count of allocation events since the last
    /// `reset_peak_and_counts` — pooled blocks AND external (async / direct)
    /// allocations. Never decremented on free. This is the allocation-count
    /// signal the A4 regression gates watch: an unexpected jump means the
    /// train loop grew a per-step allocation the arena/liveness passes missed.
    pub cumulative_allocs: u64,
    /// Cumulative count of external (async / direct `cuMemAlloc_v2`)
    /// allocations recorded through `record_external_alloc`.
    pub num_external_allocs: u64,
}

/// Backend trait for driver-level allocation. Allows mock in tests.
pub(crate) trait DriverAlloc {
    fn alloc(&self, size: usize) -> Result<*mut c_void, ()>;
    fn free(&self, ptr: *mut c_void);
}

/// Production backend using cuMemAlloc_v2 / cuMemFree_v2.
pub(crate) struct CudaDriverAlloc;

impl DriverAlloc for CudaDriverAlloc {
    fn alloc(&self, size: usize) -> Result<*mut c_void, ()> {
        use cudarc::driver::sys::*;
        unsafe {
            let mut ptr: CUdeviceptr = 0;
            let result = cuMemAlloc_v2(&mut ptr, size);
            if result == CUresult::CUDA_SUCCESS {
                Ok(ptr as *mut c_void)
            } else {
                Err(())
            }
        }
    }

    fn free(&self, ptr: *mut c_void) {
        use cudarc::driver::sys::*;
        unsafe {
            let result = cuMemFree_v2(ptr as CUdeviceptr);
            if result != CUresult::CUDA_SUCCESS {
                crate::nsl_log!(WARN, "nsl", "nsl: cuMemFree_v2 failed in caching allocator: {:?} for {:p}", result, ptr);
            }
        }
    }

}

// ---------------------------------------------------------------------------
// CachingAllocator
// ---------------------------------------------------------------------------

pub(crate) struct CachingAllocator<D: DriverAlloc = CudaDriverAlloc> {
    /// Free blocks for small allocations (≤ 1 MB).
    small_free: BTreeSet<FreeBlockKey>,
    /// Free blocks for large allocations (> 1 MB).
    large_free: BTreeSet<FreeBlockKey>,
    /// Map from device pointer address → Block, for O(1) lookup on free.
    allocated_blocks: HashMap<usize, *mut Block>,
    /// All Block pointers (free and allocated) keyed by device ptr for lookup.
    all_blocks: HashMap<usize, *mut Block>,
    /// All segments owned by this allocator.
    segments: Vec<Segment>,
    /// Statistics.
    stats: AllocStats,
    /// Total bytes reserved from the CUDA driver.
    total_reserved: usize,
    /// Total bytes currently allocated to users.
    total_allocated: usize,
    /// Per-surface current/peak byte counters (P0.1 VRAM accounting).
    /// Indexed by `SurfaceTag as usize`; guarded by the same Mutex.
    surface_counters: [SurfaceCounters; NUM_SURFACES],
    /// Device allocations that are NOT pooled blocks — stream-ordered async
    /// (`cuMemAllocAsync`) and direct `cuMemAlloc_v2` regions (slab, paged
    /// KV, attention workspaces). Keyed by device-ptr address so the free
    /// path can decrement the surface/pool/peak counters (A1 unification).
    external_allocs: HashMap<usize, AllocationMetadata>,
    /// Live POOLED bytes grouped by allocation context (the OOM-context
    /// string each block carries), maintained incrementally on alloc/free so
    /// the at-peak snapshot below costs O(distinct contexts), not O(live
    /// blocks). Keyed by the raw context string ("" = no context; labeled at
    /// render time). External allocations carry no context string, so
    /// they are visible in the surface table but not here. Value: (bytes, block count).
    context_live: HashMap<String, (usize, usize)>,
    /// `context_live` snapshotted at the moment the GLOBAL allocated peak was
    /// last set — the per-op companion to `SurfaceCounters::
    /// at_global_peak_bytes`. Without this, every context table (OOM
    /// diagnostic, memstats "Top contexts") describes CURRENTLY-live blocks,
    /// and a run that tears down cleanly reports its residual buffers as if
    /// they were the peak. (context, bytes, blocks), unsorted.
    contexts_at_peak: Vec<(String, usize, usize)>,
    /// Bytes at the global peak NOT covered by `contexts_at_peak` — the
    /// external (async/direct `cuMemAlloc`) allocations, which carry
    /// no context string. Recorded so the peak
    /// table can say what it does NOT decompose instead of silently summing
    /// short of "Peak allocated".
    external_at_peak_bytes: usize,
    /// Configurable memory limit (0 = unlimited).
    memory_limit: usize,
    /// Bytes in POOLED blocks currently handed out (`total_allocated` minus
    /// the external allocations, which `total_reserved` does not hold).
    pooled_allocated: usize,
    /// High-water mark of `pooled_allocated` since the last step-boundary
    /// decision ([`Self::drain_if_bloated`]).
    window_peak_pooled: usize,
    /// The driver backend.
    driver: D,
}

unsafe impl<D: DriverAlloc + Send> Send for CachingAllocator<D> {}

impl CachingAllocator<CudaDriverAlloc> {
    /// A fresh allocator over the real driver. Pure — no driver call, only
    /// the `NSL_GPU_MEM_LIMIT` read — so the context can build one inside
    /// its own lazy initialisation.
    pub(crate) fn new() -> Self {
        let memory_limit = parse_mem_limit();
        CachingAllocator {
            small_free: BTreeSet::new(),
            large_free: BTreeSet::new(),
            allocated_blocks: HashMap::new(),
            all_blocks: HashMap::new(),
            segments: Vec::new(),
            stats: AllocStats::default(),
            total_reserved: 0,
            total_allocated: 0,
            surface_counters: [SurfaceCounters::default(); NUM_SURFACES],
            external_allocs: HashMap::new(),
            context_live: HashMap::new(),
            contexts_at_peak: Vec::new(),
            external_at_peak_bytes: 0,
            memory_limit,
            pooled_allocated: 0,
            window_peak_pooled: 0,
            driver: CudaDriverAlloc,
        }
    }
}

impl<D: DriverAlloc> CachingAllocator<D> {
    #[cfg(test)]
    fn with_driver(driver: D) -> Self {
        CachingAllocator {
            small_free: BTreeSet::new(),
            large_free: BTreeSet::new(),
            allocated_blocks: HashMap::new(),
            all_blocks: HashMap::new(),
            segments: Vec::new(),
            stats: AllocStats::default(),
            total_reserved: 0,
            total_allocated: 0,
            surface_counters: [SurfaceCounters::default(); NUM_SURFACES],
            external_allocs: HashMap::new(),
            context_live: HashMap::new(),
            contexts_at_peak: Vec::new(),
            external_at_peak_bytes: 0,
            memory_limit: 0,
            pooled_allocated: 0,
            window_peak_pooled: 0,
            driver,
        }
    }

    /// Round size up to the appropriate alignment (3-tier pool-aware):
    /// - Small (≤ 1 MiB): 512 B alignment.
    /// - All `AllocPool::Persistent` blocks > 1 MiB, plus medium transient
    ///   (1 MiB < size ≤ 32 MiB): 64 KiB alignment (`MEDIUM_ALIGNMENT`).
    /// - Large transient (> 32 MiB): 512 KiB alignment (`LARGE_ALIGNMENT`).
    fn round_size(size: usize, pool: AllocPool) -> usize {
        if size == 0 { return 0; }
        if size <= SMALL_THRESHOLD {
            // Round up to next multiple of SMALL_ALIGNMENT, minimum SMALL_ALIGNMENT
            let s = size.max(SMALL_ALIGNMENT);
            (s + SMALL_ALIGNMENT - 1) & !(SMALL_ALIGNMENT - 1)
        } else if pool == AllocPool::Persistent || size <= MEDIUM_THRESHOLD {
            // Round up to next multiple of MEDIUM_ALIGNMENT (64 KiB)
            (size + MEDIUM_ALIGNMENT - 1) & !(MEDIUM_ALIGNMENT - 1)
        } else {
            // Large transient (> 32 MiB): round up to next multiple of LARGE_ALIGNMENT (512 KiB)
            (size + LARGE_ALIGNMENT - 1) & !(LARGE_ALIGNMENT - 1)
        }
    }

    /// Select the free-list for a given rounded size.
    fn is_small(rounded_size: usize) -> bool {
        rounded_size <= SMALL_THRESHOLD
    }

    fn free_set(&self, small: bool) -> &BTreeSet<FreeBlockKey> {
        if small { &self.small_free } else { &self.large_free }
    }

    fn free_set_mut(&mut self, small: bool) -> &mut BTreeSet<FreeBlockKey> {
        if small { &mut self.small_free } else { &mut self.large_free }
    }

    fn min_split_size(small: bool) -> usize {
        if small { SMALL_MIN_SPLIT } else { MEDIUM_MIN_SPLIT }
    }

    fn segment_growth_size(small: bool) -> usize {
        if small { SMALL_SEGMENT_SIZE } else { LARGE_SEGMENT_SIZE }
    }

    /// Try to allocate from the free-list (cache hit). Returns None on miss.
    /// Prefers blocks from the current pool to avoid mixing persistent and
    /// transient allocations in the same segment (prevents fragmentation).
    pub(crate) fn alloc_from_cache(&mut self, size_bytes: usize) -> Option<*mut c_void> {
        if size_bytes == 0 { return None; }
        let current_pool = get_alloc_pool();
        let rounded = Self::round_size(size_bytes, current_pool);
        let small = Self::is_small(rounded);
        let search_key = FreeBlockKey { size: rounded, ptr: 0 };

        // Best-fit: prefer a free block from the same pool.
        // Fall back to any pool only as a last resort.
        let found_key = self.free_set(small).range(search_key..).find(|k| {
            self.all_blocks.get(&k.ptr)
                .map(|&bptr| unsafe { (*bptr).pool } == current_pool)
                .unwrap_or(false)
        }).copied().or_else(|| {
            // Fallback: any pool (prevents OOM when same-pool is exhausted)
            self.free_set(small).range(search_key..).next().copied()
        });
        let found_key = found_key?;

        // Remove from free-list
        self.free_set_mut(small).remove(&found_key);
        self.stats.num_free_blocks -= 1;

        let block_ptr = *self.all_blocks.get(&found_key.ptr)
            .expect("caching_allocator: free-set entry has no matching block in all_blocks");
        let block = unsafe { &mut *block_ptr };

        // Possibly split
        let remainder = block.size - rounded;
        if remainder >= Self::min_split_size(small) {
            self.split_block(block_ptr, rounded);
        }

        // Mark allocated
        let block = unsafe { &mut *block_ptr };
        block.allocated = true;
        block.requested_size = size_bytes;
        block.context = super::inner::current_oom_context();
        block.surface = get_alloc_surface();
        block.alloc_pool = current_pool;

        // Update segment
        let seg = &mut self.segments[block.segment_idx];
        seg.allocated_count += 1;

        // Bookkeeping
        self.allocated_blocks.insert(block.ptr as usize, block_ptr);
        self.total_allocated += block.size;
        self.note_pooled_alloc(block.size);
        self.stats.num_allocs += 1;
        if block.alloc_pool == AllocPool::Persistent {
            self.stats.num_allocs_persistent += 1;
        }
        self.stats.allocated_bytes = self.total_allocated;
        self.stats.num_cache_hits += 1;
        self.stats.internal_fragmentation_bytes += block.size - size_bytes;
        self.stats.cumulative_allocs += 1;
        // Context BEFORE surface: the surface call snapshots the context
        // table on a new global peak, and the block being handed out is part
        // of that peak.
        self.note_context_alloc(&block.context, block.size);
        self.note_surface_alloc(block.surface, block.size);

        if mem_trace_on() {
            crate::nsl_log!(INFO, "mem-trace", "[mem-trace] A ptr={:p} size={} ctx={}", block.ptr, block.size, block.context);
        }
        Some(block.ptr)
    }

    /// Allocate by growing the cache (new segment from driver). Returns None on driver OOM.
    pub(crate) fn alloc_with_grow(&mut self, size_bytes: usize) -> Option<*mut c_void> {
        if size_bytes == 0 { return None; }
        let pool = get_alloc_pool();
        let rounded = Self::round_size(size_bytes, pool);
        let small = Self::is_small(rounded);
        let segment_size = rounded.max(Self::segment_growth_size(small));

        // Check memory limit
        if self.memory_limit > 0 && self.total_reserved + segment_size > self.memory_limit {
            return None;
        }

        // Allocate from driver
        let base_ptr = self.driver.alloc(segment_size).ok()?;

        // Create segment
        let seg_idx = self.segments.len();
        let block = Box::into_raw(Box::new(Block {
            ptr: base_ptr,
            size: segment_size,
            requested_size: size_bytes,
            allocated: false,
            prev: std::ptr::null_mut(),
            next: std::ptr::null_mut(),
            segment_idx: seg_idx,
            context: String::new(),
            pool,
            surface: SurfaceTag::Other,
            alloc_pool: AllocPool::Transient,
        }));

        self.segments.push(Segment {
            base_ptr,
            total_size: segment_size,
            blocks_head: block,
            allocated_count: 0,
            is_small: small,
            pool,
        });

        self.all_blocks.insert(base_ptr as usize, block);
        self.total_reserved += segment_size;
        self.stats.reserved_bytes = self.total_reserved;
        self.stats.num_driver_allocs += 1;
        if self.total_reserved > self.stats.peak_reserved_bytes {
            self.stats.peak_reserved_bytes = self.total_reserved;
        }

        self.stats.num_cache_misses += 1;

        // Allocate directly from the new block (avoid alloc_from_cache to
        // prevent double-counting as both a miss and a hit).
        let remainder = segment_size - rounded;
        if remainder >= Self::min_split_size(small) {
            self.split_block(block, rounded);
        }

        let blk = unsafe { &mut *block };
        blk.allocated = true;
        blk.requested_size = size_bytes;
        blk.context = super::inner::current_oom_context();
        blk.surface = get_alloc_surface();
        blk.alloc_pool = pool;

        let seg = &mut self.segments[seg_idx];
        seg.allocated_count += 1;

        self.allocated_blocks.insert(base_ptr as usize, block);
        self.total_allocated += blk.size;
        self.note_pooled_alloc(blk.size);
        self.stats.num_allocs += 1;
        if blk.alloc_pool == AllocPool::Persistent {
            self.stats.num_allocs_persistent += 1;
        }
        self.stats.allocated_bytes = self.total_allocated;
        self.stats.internal_fragmentation_bytes += blk.size - size_bytes;
        self.stats.cumulative_allocs += 1;
        // Context BEFORE surface — see alloc_from_cache.
        self.note_context_alloc(&blk.context, blk.size);
        self.note_surface_alloc(blk.surface, blk.size);

        if mem_trace_on() {
            crate::nsl_log!(INFO, "mem-trace", "[mem-trace] A ptr={:p} size={} ctx={}", blk.ptr, blk.size, blk.context);
        }
        Some(base_ptr)
    }

    /// Split a block: shrink `block` to `new_size` and create a free remainder.
    fn split_block(&mut self, block_ptr: *mut Block, new_size: usize) {
        let block = unsafe { &mut *block_ptr };
        let remainder_size = block.size - new_size;
        let remainder_ptr = unsafe { (block.ptr as *mut u8).add(new_size) as *mut c_void };
        let segment_idx = block.segment_idx;

        let remainder = Box::into_raw(Box::new(Block {
            ptr: remainder_ptr,
            size: remainder_size,
            requested_size: 0,
            allocated: false,
            prev: block_ptr,
            next: block.next,
            segment_idx: block.segment_idx,
            context: String::new(),
            pool: block.pool,
            surface: SurfaceTag::Other,
            alloc_pool: AllocPool::Transient,
        }));

        // Update next block's prev pointer
        if !block.next.is_null() {
            unsafe { (*block.next).prev = remainder; }
        }

        block.next = remainder;
        block.size = new_size;

        // File the remainder in its owning segment's free-list. Choosing by the
        // remainder's own size would strand it: the remainder of a 2 MB small
        // segment exceeds SMALL_THRESHOLD, so it would land in `large_free`,
        // where a small request (which only searches `small_free`) never looks.
        //
        // This makes free-list placement depend on `Block::segment_idx` being
        // accurate. `drain_all` keeps it so by rewriting every block's index
        // after its `swap_remove` calls; any future segment renumbering must do
        // the same or blocks will be filed into the wrong pool.
        let remainder_small = self.segments[segment_idx].is_small;
        self.all_blocks.insert(remainder_ptr as usize, remainder);
        self.free_set_mut(remainder_small).insert(FreeBlockKey {
            size: remainder_size,
            ptr: remainder_ptr as usize,
        });

        self.stats.num_splits += 1;
        self.stats.num_free_blocks += 1;
    }

    /// Free a block and coalesce with neighbors.
    pub(crate) fn free_block(&mut self, ptr: *mut c_void) -> bool {
        if ptr.is_null() { return false; }

        let block_ptr = match self.allocated_blocks.remove(&(ptr as usize)) {
            Some(b) => b,
            None => return false,
        };

        let block = unsafe { &mut *block_ptr };
        debug_assert!(block.allocated, "double free detected");
        debug_assert_eq!(block.ptr, ptr, "block ptr mismatch");

        let old_size = block.size;
        let old_requested = block.requested_size;
        let old_surface = block.surface;
        let old_pool = block.alloc_pool;
        if mem_trace_on() {
            crate::nsl_log!(INFO, "mem-trace", "[mem-trace] F ptr={:p} size={} ctx={}", ptr, old_size, block.context);
        }
        block.allocated = false;
        block.requested_size = 0;
        let old_context = std::mem::take(&mut block.context);

        let seg = &mut self.segments[block.segment_idx];
        seg.allocated_count -= 1;
        // Every block reachable from this one via prev/next lives in the same
        // segment, so one pool flag governs all the free-list edits below.
        let small = seg.is_small;

        self.total_allocated -= old_size;
        self.pooled_allocated = self.pooled_allocated.saturating_sub(old_size);
        self.stats.num_allocs -= 1;
        if old_pool == AllocPool::Persistent {
            self.stats.num_allocs_persistent =
                self.stats.num_allocs_persistent.saturating_sub(1);
        }
        self.stats.allocated_bytes = self.total_allocated;
        self.stats.internal_fragmentation_bytes = self.stats.internal_fragmentation_bytes
            .saturating_sub(old_size - old_requested);
        self.note_surface_free(old_surface, old_size);
        self.note_context_free(&old_context, old_size);

        // Coalesce with next
        let next = block.next;
        if !next.is_null() {
            let next_block = unsafe { &*next };
            if !next_block.allocated {
                // Copy fields from next_block into locals BEFORE reborrowing
                // block mutably. This avoids UB from aliasing &*next while
                // mutating &mut *block_ptr (MIRI-clean).
                let next_size = next_block.size;
                let next_next = next_block.next;
                let next_ptr_addr = next_block.ptr as usize;

                // Remove next from its segment's free-list. Bind the result
                // before asserting: debug_assert! does not evaluate its argument
                // in release builds, which would skip the removal entirely.
                let removed = self.free_set_mut(small).remove(&FreeBlockKey {
                    size: next_size,
                    ptr: next_ptr_addr,
                });
                debug_assert!(removed, "next block absent from its segment's free-list");
                self.stats.num_free_blocks -= 1;

                let block = unsafe { &mut *block_ptr };
                block.size += next_size;
                block.next = next_next;
                if !next_next.is_null() {
                    unsafe { (*next_next).prev = block_ptr; }
                }

                // Remove next from tracking and deallocate
                self.all_blocks.remove(&next_ptr_addr);
                unsafe { drop(Box::from_raw(next)); }
                self.stats.num_coalesces += 1;
            }
        }

        // Coalesce with prev
        let block = unsafe { &*block_ptr };
        let prev = block.prev;
        if !prev.is_null() {
            let prev_block = unsafe { &*prev };
            if !prev_block.allocated {
                // Remove prev from its segment's free-list
                let removed = self.free_set_mut(small).remove(&FreeBlockKey {
                    size: prev_block.size,
                    ptr: prev_block.ptr as usize,
                });
                debug_assert!(removed, "prev block absent from its segment's free-list");
                self.stats.num_free_blocks -= 1;

                // Merge block into prev
                let block = unsafe { &*block_ptr };
                let merged_size = prev_block.size + block.size;
                let block_next = block.next;

                let prev_block = unsafe { &mut *prev };
                prev_block.size = merged_size;
                prev_block.next = block_next;
                if !block_next.is_null() {
                    unsafe { (*block_next).prev = prev; }
                }

                // Remove current block from tracking and deallocate
                self.all_blocks.remove(&(ptr as usize));
                unsafe { drop(Box::from_raw(block_ptr)); }
                self.stats.num_coalesces += 1;

                // Insert prev (the coalesced block) into its segment's free-list
                self.free_set_mut(small).insert(FreeBlockKey {
                    size: merged_size,
                    ptr: prev_block.ptr as usize,
                });
                self.stats.num_free_blocks += 1;

                return true;
            }
        }

        // No prev-coalesce: insert the (possibly next-coalesced) block into free-list
        let block = unsafe { &*block_ptr };
        self.free_set_mut(small).insert(FreeBlockKey {
            size: block.size,
            ptr: block.ptr as usize,
        });
        self.stats.num_free_blocks += 1;

        true
    }

    fn note_pooled_alloc(&mut self, size: usize) {
        self.pooled_allocated += size;
        if self.pooled_allocated > self.window_peak_pooled {
            self.window_peak_pooled = self.pooled_allocated;
        }
    }

    /// The step-boundary release decision (`nsl_gpu_drain_cache`, emitted after
    /// every training micro-batch): drain the idle transient segments only when
    /// the pool holds markedly more than the window since the last decision
    /// needed at its peak. Returns `Some(bytes released)` when it drained.
    ///
    /// # Why not every step, and why not never
    ///
    /// The drain used to run unconditionally (April 2026, when the allocator
    /// re-grew ~1,550 fresh segments a step without it: +3.1 GB of reservation
    /// per step until OOM). Measured in November on Coder-500M and Coder-1B
    /// with the drain off, the pool now reaches its working set in the first
    /// two or three micro-batches and stays flat (no driver allocation after
    /// that, 96 and 192 micro-batches), while the unconditional drain cost ~95
    /// `cuMemFree` (24 ms of idle GPU at 1B) and as many `cuMemAlloc` per
    /// micro-batch: 1.02-1.05x of throughput.
    ///
    /// "Never" would leave a pool that DID bloat (a phase whose sizes the cache
    /// cannot reuse, a pathological fragmentation pattern) holding that memory
    /// until an allocation failed — and an allocation-failure drain can only
    /// release segments the CURRENT step is not using. So the boundary still
    /// releases, but only when the reservation exceeds the window's peak by
    /// more than max(1 GiB, half that window's transient demand): the old
    /// per-step reset in exactly the case it existed for, nothing in steady
    /// state.
    pub(crate) fn drain_if_bloated(&mut self) -> Option<usize> {
        let drain = self.would_drain();
        self.window_peak_pooled = self.pooled_allocated;
        drain.then(|| self.drain_all())
    }

    /// [`Self::drain_if_bloated`]'s decision, without acting on it or opening
    /// a new window (the caller quiets the device first when it is true).
    pub(crate) fn would_drain(&self) -> bool {
        let peak = self.window_peak_pooled;
        let demand = peak.saturating_sub(self.pooled_allocated);
        let excess = self.total_reserved.saturating_sub(peak);
        excess > (demand / BLOAT_DIVISOR).max(BLOAT_FLOOR_BYTES)
    }

    /// Drain fully-free Transient segments back to the driver. Returns bytes freed.
    /// Persistent segments are never drained (they hold model weights/optimizer states).
    pub(crate) fn drain_all(&mut self) -> usize {
        let mut freed = 0usize;
        let mut to_remove: Vec<usize> = Vec::new();

        for (idx, seg) in self.segments.iter().enumerate() {
            if seg.allocated_count == 0 && seg.pool == AllocPool::Transient {
                to_remove.push(idx);
            }
        }

        // Process in reverse order so swap_remove doesn't invalidate
        // indices we haven't visited yet.
        to_remove.sort_unstable_by(|a, b| b.cmp(a));
        for idx in to_remove {
            // Copy segment fields into locals to avoid borrowing self.segments
            // while we need &mut self for free_set_mut / all_blocks / driver.
            let seg_blocks_head = self.segments[idx].blocks_head;
            let seg_base_ptr = self.segments[idx].base_ptr;
            let seg_total_size = self.segments[idx].total_size;
            let seg_is_small = self.segments[idx].is_small;

            // Walk the block list and remove all blocks from free-set + all_blocks
            let mut bptr = seg_blocks_head;
            while !bptr.is_null() {
                let block = unsafe { &*bptr };
                let next = block.next;
                let blk_size = block.size;
                let blk_ptr = block.ptr as usize;

                // Remove from free-list (all blocks in a fully-free segment must be free)
                let removed = self.free_set_mut(seg_is_small).remove(&FreeBlockKey {
                    size: blk_size,
                    ptr: blk_ptr,
                });
                debug_assert!(removed, "block in a fully-free segment absent from its free-list");
                self.stats.num_free_blocks = self.stats.num_free_blocks.saturating_sub(1);
                self.all_blocks.remove(&blk_ptr);

                // Deallocate the Block node
                unsafe { drop(Box::from_raw(bptr)); }
                bptr = next;
            }

            // Free the GPU memory
            self.driver.free(seg_base_ptr);
            freed += seg_total_size;
            self.total_reserved -= seg_total_size;
            self.stats.num_driver_frees += 1;

            // Remove segment (swap_remove to avoid O(n) shift)
            self.segments.swap_remove(idx);
        }

        // After all removals, do a single O(blocks) sweep to rewrite
        // segment_idx on every block.  Consecutive swap_removes can
        // leave stale indices that the per-removal fixup missed.
        for (idx, seg) in self.segments.iter().enumerate() {
            let mut bptr = seg.blocks_head;
            while !bptr.is_null() {
                let block = unsafe { &mut *bptr };
                block.segment_idx = idx;
                bptr = block.next;
            }
        }

        self.stats.reserved_bytes = self.total_reserved;
        freed
    }

    /// Release EVERY segment (both Transient and Persistent) back to the CUDA
    /// driver and reset allocator tables. Called only by `nsl_cuda_shutdown()`
    /// at process/runtime teardown after all GPU work has completed.
    pub(crate) fn destroy_all(&mut self) -> usize {
        let mut freed = 0usize;
        for seg in self.segments.drain(..) {
            let mut bptr = seg.blocks_head;
            while !bptr.is_null() {
                let block = unsafe { &*bptr };
                let next = block.next;
                unsafe { drop(Box::from_raw(bptr)); }
                bptr = next;
            }
            self.driver.free(seg.base_ptr);
            freed += seg.total_size;
            self.stats.num_driver_frees += 1;
        }
        self.small_free.clear();
        self.large_free.clear();
        self.allocated_blocks.clear();
        self.all_blocks.clear();
        self.external_allocs.clear();
        self.context_live.clear();
        self.total_reserved = 0;
        self.total_allocated = 0;
        self.pooled_allocated = 0;
        self.window_peak_pooled = 0;
        self.stats.allocated_bytes = 0;
        self.stats.reserved_bytes = 0;
        self.stats.num_free_blocks = 0;
        self.stats.num_allocs = 0;
        self.stats.num_allocs_persistent = 0;
        freed
    }

    /// Record `size` freshly allocated bytes against `surface`: bump the
    /// surface's current/peak, and — when the GLOBAL allocated peak moves —
    /// re-snapshot every surface's current bytes as the peak decomposition.
    /// Caller must have already added `size` to `total_allocated`.
    /// Cost: one array add + one compare (plus an 8-slot copy only on a new
    /// global peak) under the already-held lock — acceptable always-on.
    fn note_surface_alloc(&mut self, surface: SurfaceTag, size: usize) {
        let c = &mut self.surface_counters[surface as usize];
        c.current_bytes += size;
        if c.current_bytes > c.peak_bytes {
            c.peak_bytes = c.current_bytes;
        }
        if self.total_allocated > self.stats.peak_allocated_bytes {
            self.stats.peak_allocated_bytes = self.total_allocated;
            for sc in &mut self.surface_counters {
                sc.at_global_peak_bytes = sc.current_bytes;
            }
            self.snapshot_contexts_at_peak();
        }
    }

    /// Copy `context_live` into `contexts_at_peak`. Called on every new
    /// global peak: O(distinct contexts) — a few dozen entries — so the ramp
    /// phase (where the peak moves often) pays a bounded, small cost and
    /// steady state pays nothing.
    fn snapshot_contexts_at_peak(&mut self) {
        self.contexts_at_peak.clear();
        let mut pooled = 0usize;
        self.contexts_at_peak.extend(self.context_live.iter().map(|(k, &(bytes, blocks))| {
            pooled += bytes;
            (k.clone(), bytes, blocks)
        }));
        self.external_at_peak_bytes = self.total_allocated.saturating_sub(pooled);
    }

    /// Record one pooled block entering `context_live`. The `get_mut` probe
    /// first avoids a String clone on the hot path — kernels repeat, so the
    /// entry almost always exists.
    fn note_context_alloc(&mut self, ctx: &str, size: usize) {
        if let Some(e) = self.context_live.get_mut(ctx) {
            e.0 += size;
            e.1 += 1;
        } else {
            self.context_live.insert(ctx.to_string(), (size, 1));
        }
    }

    /// Reverse of [`note_context_alloc`]. Saturating like the surface
    /// counters: drift must never poison the allocator (report-only data).
    /// Emptied entries are removed so the at-peak snapshot stays small.
    fn note_context_free(&mut self, ctx: &str, size: usize) {
        let mut remove = false;
        if let Some(e) = self.context_live.get_mut(ctx) {
            e.0 = e.0.saturating_sub(size);
            e.1 = e.1.saturating_sub(1);
            remove = e.0 == 0 && e.1 == 0;
        }
        if remove {
            self.context_live.remove(ctx);
        }
    }

    /// The pooled-block context table at the moment the global allocated
    /// peak was set, sorted by bytes descending: (context, bytes, blocks).
    /// The per-op companion to [`surface_at_global_peak`]
    /// (`Self::surface_at_global_peak`) — this is what "which allocations
    /// were the peak" means, as opposed to the currently-live tables the OOM
    /// diagnostic and `allocated_block_summary` show.
    /// Bytes at the global peak the context table does not decompose —
    /// external (async/direct) allocations.
    pub fn external_at_peak(&self) -> usize {
        self.external_at_peak_bytes
    }

    pub fn contexts_at_peak_sorted(&self) -> Vec<(String, usize, usize)> {
        let mut v = self.contexts_at_peak.clone();
        v.sort_by_key(|a| std::cmp::Reverse(a.1));
        v
    }

    /// Record `size` bytes returning from `surface` on free. Saturating: a
    /// counter drift must never poison the allocator (report-only data).
    fn note_surface_free(&mut self, surface: SurfaceTag, size: usize) {
        let c = &mut self.surface_counters[surface as usize];
        c.current_bytes = c.current_bytes.saturating_sub(size);
    }

    /// A1: record a device VRAM allocation that is NOT a pooled block — a
    /// stream-ordered async allocation (`cuMemAllocAsync`) or a direct
    /// `cuMemAlloc_v2` region (slab, paged KV, attention workspace). Routes
    /// it through the SAME surface/pool/peak/count accounting as pooled
    /// blocks so the memory report and peak decomposition cover every device
    /// allocation, not just the caching pool. The caller supplies the
    /// metadata snapshot (surface/pool captured from the
    /// thread-locals at the allocation site via `current_alloc_metadata`).
    pub(crate) fn record_external_alloc(&mut self, ptr: *mut c_void, meta: AllocationMetadata) {
        if ptr.is_null() || meta.bytes == 0 {
            return;
        }
        // Idempotence guard: a re-recorded ptr (should not happen without an
        // intervening free) must not double-count — reconcile via the delta.
        if let Some(old) = self.external_allocs.insert(ptr as usize, meta) {
            self.total_allocated = self.total_allocated.saturating_sub(old.bytes);
            self.note_surface_free(old.surface, old.bytes);
        }
        self.total_allocated += meta.bytes;
        self.stats.allocated_bytes = self.total_allocated;
        self.stats.cumulative_allocs += 1;
        self.stats.num_external_allocs += 1;
        self.note_surface_alloc(meta.surface, meta.bytes);
    }

    /// A1: reverse of `record_external_alloc`. Returns true if `ptr` was a
    /// tracked external allocation. Saturating: counter drift never poisons
    /// the pool (report-only data).
    pub(crate) fn record_external_free(&mut self, ptr: *mut c_void) -> bool {
        match self.external_allocs.remove(&(ptr as usize)) {
            Some(meta) => {
                self.total_allocated = self.total_allocated.saturating_sub(meta.bytes);
                self.stats.allocated_bytes = self.total_allocated;
                self.note_surface_free(meta.surface, meta.bytes);
                true
            }
            None => false,
        }
    }

    /// Global peak allocated device bytes across every surface and every
    /// allocation mechanism (pooled + async + direct). A4 gate input.
    pub(crate) fn peak_allocated_bytes(&self) -> usize {
        self.stats.peak_allocated_bytes
    }

    /// Cumulative allocation-event count since the last
    /// `reset_peak_and_counts` (pooled + external). A4 gate input: an
    /// unexpected jump means the train loop grew a per-step allocation.
    pub(crate) fn cumulative_alloc_count(&self) -> u64 {
        self.stats.cumulative_allocs
    }

    /// This surface's own high-water mark in bytes.
    pub(crate) fn surface_peak(&self, t: SurfaceTag) -> usize {
        self.surface_counters[t as usize].peak_bytes
    }

    /// This surface's bytes at the moment the global allocated peak was set —
    /// the per-surface decomposition of peak VRAM.
    pub(crate) fn surface_at_global_peak(&self, t: SurfaceTag) -> usize {
        self.surface_counters[t as usize].at_global_peak_bytes
    }

    /// Diagnostic over the external (non-pooled) allocations currently live:
    /// async vs direct-device bytes and persistent-pool bytes.
    pub(crate) fn external_summary(&self) -> ExternalSummary {
        let mut s = ExternalSummary::default();
        for m in self.external_allocs.values() {
            s.total_count += 1;
            match m.lifetime {
                AllocationLifetime::Async => s.async_bytes += m.bytes,
                AllocationLifetime::DirectDevice => s.direct_bytes += m.bytes,
                AllocationLifetime::Pooled => {}
            }
            if m.pool == AllocPool::Persistent {
                s.persistent_bytes += m.bytes;
            }
        }
        s
    }

    /// Reset the peak high-water marks and cumulative counters so a caller can
    /// measure a fresh region (e.g. one training step). Current live bytes are
    /// preserved; peaks re-seed to the current live level.
    pub(crate) fn reset_peak_and_counts(&mut self) {
        self.stats.peak_allocated_bytes = self.total_allocated;
        self.stats.cumulative_allocs = 0;
        self.stats.num_external_allocs = 0;
        self.snapshot_contexts_at_peak();
        for sc in &mut self.surface_counters {
            sc.peak_bytes = sc.current_bytes;
            sc.at_global_peak_bytes = sc.current_bytes;
        }
    }

    /// Per-surface VRAM accounting snapshot (P0.1), one entry per
    /// `SurfaceTag` in discriminant order.
    /// Format: Vec<(surface_name, current_bytes, peak_bytes)>. u64 so
    /// benchmark consumers get a stable width regardless of platform usize.
    pub fn surface_breakdown(&self) -> Vec<(&'static str, u64, u64)> {
        SurfaceTag::ALL
            .iter()
            .map(|&t| {
                let c = self.surface_counters[t as usize];
                (t.name(), c.current_bytes as u64, c.peak_bytes as u64)
            })
            .collect()
    }

    /// Render the per-surface table for the memory reports, one line per
    /// surface: name / current / surface peak / bytes at the global
    /// allocated peak. Each line is prefixed with `indent`.
    pub fn surface_table_string(&self, indent: &str) -> String {
        let mut out = String::new();
        for t in SurfaceTag::ALL {
            let c = self.surface_counters[t as usize];
            out.push_str(&format!(
                "{indent}{:<14} current {:>10}  peak {:>10}  at-global-peak {:>10}\n",
                t.name(),
                fmt_bytes(c.current_bytes),
                fmt_bytes(c.peak_bytes),
                fmt_bytes(c.at_global_peak_bytes),
            ));
        }
        out
    }

    /// Get a snapshot of current statistics.
    pub(crate) fn stats(&self) -> AllocStats {
        self.stats.clone()
    }

    /// Return per-pool reserved-byte breakdown.
    /// Format: (persistent_bytes, persistent_segs, transient_bytes, transient_segs).
    /// Used by `nsl_debug_gpu_mem` to diagnose the ELTLS leak.
    pub(crate) fn pool_breakdown(&self) -> (usize, usize, usize, usize) {
        let mut p_bytes = 0usize;
        let mut p_segs = 0usize;
        let mut t_bytes = 0usize;
        let mut t_segs = 0usize;
        for seg in &self.segments {
            match seg.pool {
                AllocPool::Persistent => { p_bytes += seg.total_size; p_segs += 1; }
                AllocPool::Transient  => { t_bytes += seg.total_size; t_segs += 1; }
            }
        }
        (p_bytes, p_segs, t_bytes, t_segs)
    }

    /// Return a summary of all currently allocated blocks grouped by context.
    /// Format: Vec<(context, count, total_bytes)> sorted by total_bytes descending.
    pub fn allocated_block_summary(&self) -> Vec<(String, usize, usize)> {
        let mut by_context: HashMap<String, (usize, usize)> = HashMap::new();
        for &block_ptr in self.allocated_blocks.values() {
            let block = unsafe { &*block_ptr };
            let ctx = if block.context.is_empty() { "(no context)" } else { &block.context };
            let entry = by_context.entry(ctx.to_string()).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += block.size;
        }
        let mut result: Vec<_> = by_context.into_iter()
            .map(|(ctx, (count, bytes))| (ctx, count, bytes))
            .collect();
        result.sort_by_key(|a| std::cmp::Reverse(a.2));
        result
    }
}

// ---------------------------------------------------------------------------
// The per-device instance (roadmap A4 step 3d)
// ---------------------------------------------------------------------------

/// The current device's allocator, creating the device's context if there is
/// none yet.
///
/// Was `pub static CACHING_ALLOCATOR: LazyLock<Mutex<CachingAllocator>>`: one
/// allocator per process, holding device pointers — so a second device's
/// blocks would have been filed in the first device's free lists. Each
/// context now owns its own (`CudaContext::allocator`).
///
/// For the allocation and free paths, which are about to use the device
/// anyway. A path a CPU-only run can reach — a stats row, a report, a
/// teardown hook — uses [`allocator_if_initialized`] instead: the old static
/// never touched the driver, so reading it was safe on a machine with no GPU,
/// and creating a context there would turn that read into a `cuInit`
/// assertion.
pub(crate) fn allocator() -> &'static Mutex<CachingAllocator> {
    &super::context::current().allocator
}

/// The current device's allocator if a context exists, without creating one.
///
/// `None` means no device has been touched, so there is nothing to report:
/// every stats row answers what a fresh allocator would (zero), which is
/// exactly what the old process-wide static answered before any allocation.
pub(crate) fn allocator_if_initialized() -> Option<&'static Mutex<CachingAllocator>> {
    if super::context::initialized() {
        Some(allocator())
    } else {
        None
    }
}

/// Set the current allocation pool for subsequent GPU allocations on this
/// thread and device. Code that allocates persistent tensors (model weights,
/// optimizer states) brackets them with a [`PoolGuard`] rather than calling
/// this directly.
///
/// The selector lives in the calling thread's slot on the current device —
/// roadmap A4 step 4b; it was the `CURRENT_POOL` thread-local. Reaching it
/// never creates a CUDA context (see [`super::context::with_placement`]).
pub fn set_alloc_pool(pool: AllocPool) {
    super::context::with_placement(|p| p.pool.set(pool));
}

/// Get the current allocation pool.
pub fn get_alloc_pool() -> AllocPool {
    super::context::with_placement(|p| p.pool.get())
}

thread_local! {
    /// Current surface tag for P0.1 per-surface VRAM accounting. Codegen
    /// brackets set this around the train-block allocation regions
    /// (weights / optim m+v / m_partial / grads / activations);
    /// runtime-internal workspaces use `SurfaceGuard`. Parallel to the pool
    /// selector and deliberately independent of it.
    static CURRENT_SURFACE: std::cell::Cell<SurfaceTag> = const { std::cell::Cell::new(SurfaceTag::Other) };
}

/// Set the current allocation surface tag for subsequent GPU allocations.
pub fn set_alloc_surface(surface: SurfaceTag) {
    CURRENT_SURFACE.with(|s| s.set(surface));
}

/// Get the current allocation surface tag.
pub fn get_alloc_surface() -> SurfaceTag {
    CURRENT_SURFACE.with(|s| s.get())
}

/// Snapshot the current surface / pool thread-locals into an
/// [`AllocationMetadata`] for an external (non-pooled) allocation of `bytes`.
/// This is the single capture path both external-allocation sites use, so
/// async and direct allocations are attributed exactly like pooled blocks.
pub fn current_alloc_metadata(bytes: usize, lifetime: AllocationLifetime) -> AllocationMetadata {
    AllocationMetadata {
        surface: get_alloc_surface(),
        pool: get_alloc_pool(),
        bytes,
        lifetime,
    }
}

/// RAII guard: tag every allocation in the enclosing scope with `surface`,
/// restoring the previous tag on drop (panic-safe — the restore also runs
/// during unwind).
pub(crate) struct SurfaceGuard {
    prev: SurfaceTag,
}

impl SurfaceGuard {
    pub(crate) fn new(surface: SurfaceTag) -> SurfaceGuard {
        let prev = get_alloc_surface();
        set_alloc_surface(surface);
        SurfaceGuard { prev }
    }
}

impl Drop for SurfaceGuard {
    fn drop(&mut self) {
        set_alloc_surface(self.prev);
    }
}

/// RAII guard: allocate in `pool` for the enclosing scope, restoring the
/// previous pool on drop (panic-safe — the restore also runs during unwind).
///
/// The runtime-internal counterpart of the codegen-emitted
/// `nsl_gpu_set_persistent_pool` / `nsl_gpu_set_transient_pool` brackets,
/// exactly as [`SurfaceGuard`] is for `nsl_gpu_set_alloc_surface`: emitted IR
/// cannot hold a Rust guard, but every Rust-side bracket can and must. The
/// manual `let prev = get; set(P); ...; set(prev)` spelling this replaces
/// left the thread pinned to `pool` if the bracketed allocation panicked —
/// every later Transient allocation on that thread would then land in
/// Persistent-tagged segments that `drain_all` never returns to the driver
/// (VRAM held at high-water forever, growing under size churn), and the
/// per-pool accounting the two-pool design exists for would silently lie.
/// (The BYTES stay reusable — best-fit falls back cross-pool — so this is
/// held-forever reservation and lying accounting, not lost memory.)
/// `pool_guard_sites` in `tests/alloc_pool_guard.rs` pins that no manual
/// bracket comes back.
///
/// The guard remembers which device slot it armed and restores that one. A
/// restore through "whatever is current at drop" would, once the thread's
/// device can change mid-bracket (roadmap A4 step 5), put the previous pool
/// back on the wrong device and leave the armed one pinned to `pool`, which is
/// the leak described above, reached by another route.
pub(crate) struct PoolGuard {
    prev: AllocPool,
    slot: usize,
}

impl PoolGuard {
    pub(crate) fn new(pool: AllocPool) -> PoolGuard {
        Self::in_slot(super::context::placement_slot(), pool)
    }

    /// Arm on an explicit slot. `new` is this with the current slot; the
    /// unit test arms a different one to stand in for a device switch.
    pub(crate) fn in_slot(slot: usize, pool: AllocPool) -> PoolGuard {
        let prev = super::context::with_placement_in(slot, |p| p.pool.replace(pool));
        PoolGuard { prev, slot }
    }
}

impl Drop for PoolGuard {
    fn drop(&mut self) {
        super::context::with_placement_in(self.slot, |p| p.pool.set(self.prev));
    }
}

// ---------------------------------------------------------------------------
// Configuration parsing
// ---------------------------------------------------------------------------

fn parse_mem_limit() -> usize {
    let val = match std::env::var("NSL_GPU_MEM_LIMIT") {
        Ok(v) if !v.is_empty() && v != "0" => v,
        _ => return 0,
    };
    let val = val.trim();
    let (num_str, multiplier) = if let Some(n) = val.strip_suffix('G').or_else(|| val.strip_suffix('g')) {
        (n, 1024 * 1024 * 1024)
    } else if let Some(n) = val.strip_suffix('M').or_else(|| val.strip_suffix('m')) {
        (n, 1024 * 1024)
    } else if let Some(n) = val.strip_suffix('K').or_else(|| val.strip_suffix('k')) {
        (n, 1024)
    } else {
        (val, 1)
    };
    num_str.trim().parse::<usize>().unwrap_or(0) * multiplier
}

/// Human-readable byte count (shared by the surface table and the
/// NSL_MEMSTATS summary).
fn fmt_bytes(b: usize) -> String {
    if b >= 1 << 30 {
        format!("{:.2} GB", b as f64 / (1u64 << 30) as f64)
    } else if b >= 1 << 20 {
        format!("{:.1} MB", b as f64 / (1u64 << 20) as f64)
    } else if b >= 1 << 10 {
        format!("{:.1} KB", b as f64 / (1u64 << 10) as f64)
    } else {
        format!("{} B", b)
    }
}

/// Check if memory stats printing is enabled.
pub(crate) fn memstats_enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| {
        std::env::var("NSL_MEMSTATS").map(|v| v == "1").unwrap_or(false)
    });
    *ENABLED
}

/// Print a human-readable summary of GPU memory allocator statistics.
///
/// Registered with `atexit` when the first context comes up, so a context
/// exists by the time it runs; non-forcing all the same, because it is a
/// report and must never be what initialises a device.
pub(crate) fn print_memory_summary() {
    let Some(allocator) = allocator_if_initialized() else {
        return;
    };
    let alloc = allocator.lock().unwrap();
    let s = &alloc.stats;
    let fmt = fmt_bytes;
    let mut context_totals: HashMap<String, (usize, usize)> = HashMap::new();
    for &block_ptr in alloc.allocated_blocks.values() {
        let block = unsafe { &*block_ptr };
        let key = if block.context.is_empty() {
            "<unknown>".to_string()
        } else {
            block.context.clone()
        };
        let entry = context_totals.entry(key).or_insert((0, 0));
        entry.0 += block.size;
        entry.1 += 1;
    }
    let mut top_contexts: Vec<_> = context_totals.into_iter().collect();
    top_contexts.sort_by_key(|a| std::cmp::Reverse(a.1 .0));
    let mut top_context_lines = String::new();
    for (context, (bytes, count)) in top_contexts.into_iter().take(8) {
        top_context_lines.push_str(&format!(
            "         {}: {} ({} blocks)\n",
            context,
            fmt(bytes),
            count,
        ));
    }
    // P0.1 / A1: per-surface VRAM attribution + pool breakdown. Async
    // (cuMemAllocAsync) and direct cuMemAlloc_v2 regions are now routed
    // through the unified surface accounting (external_allocs side table), so
    // the surface table covers them. The pool breakdown below still reflects
    // caching-pool segments only (async/direct allocations own no segment).
    let surface_lines = alloc.surface_table_string("         ");
    // Milestone B: the context table AT the global peak — the per-op
    // decomposition of the number "Peak allocated" reports. The live table
    // below it describes whatever happens to survive at exit, which for a
    // clean teardown is residue, not the peak.
    let mut peak_context_lines = String::new();
    for (context, bytes, count) in alloc.contexts_at_peak_sorted().into_iter().take(8) {
        let label = if context.is_empty() { "<unknown>" } else { context.as_str() };
        peak_context_lines.push_str(&format!(
            "         {}: {} ({} blocks)\n",
            label,
            fmt(bytes),
            count,
        ));
    }
    if alloc.external_at_peak() > 0 {
        peak_context_lines.push_str(&format!(
            "         (external, no context): {}\n",
            fmt(alloc.external_at_peak()),
        ));
    }
    let (p_bytes, p_segs, t_bytes, t_segs) = alloc.pool_breakdown();
    let async_note = if super::inner::async_alloc_enabled() {
        "\n         NOTE: NSL_ASYNC_ALLOC=1 — surface bytes include async \
         allocations; the pool (segment) breakdown and BOTH context tables \
         cover pooled blocks only (async allocations carry no context \
         string).\n"
    } else {
        ""
    };
    crate::nsl_log!(INFO, "nsl", 
        "\n[nsl] GPU Memory Summary\n\
         ========================\n\
         Allocated:        {} ({} blocks)\n\
         Reserved:         {} ({} segments)\n\
         Free in cache:    {} ({} blocks)\n\
         Peak allocated:   {}\n\
         Peak reserved:    {}\n\
         Driver allocs:    {}\n\
         Driver frees:     {}\n\
         Cache hits:       {}\n\
         Cache misses:     {}\n\
         Block splits:     {}\n\
         Block coalesces:  {}\n\
         Fragmentation:    {}\n\
         Pools:            persistent {} ({} segs), transient {} ({} segs)\n\
         Surfaces:\n{}{}\
         Top contexts at peak:\n{}\
         Top contexts:\n{}",
        fmt(s.allocated_bytes), s.num_allocs,
        fmt(s.reserved_bytes), alloc.segments.len(),
        fmt(s.reserved_bytes.saturating_sub(s.allocated_bytes)), s.num_free_blocks,
        fmt(s.peak_allocated_bytes),
        fmt(s.peak_reserved_bytes),
        s.num_driver_allocs,
        s.num_driver_frees,
        s.num_cache_hits,
        s.num_cache_misses,
        s.num_splits,
        s.num_coalesces,
        fmt(s.internal_fragmentation_bytes),
        fmt(p_bytes), p_segs, fmt(t_bytes), t_segs,
        surface_lines,
        async_note,
        peak_context_lines,
        top_context_lines,
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Roadmap A4 step 3d: the allocator's mutex is a leaf lock — while a
    /// guard is held only the driver, thread-locals and the log are touched
    /// (the rule is written down on `CudaContext`). This holds the
    /// allocator's own methods to it: none takes a lock, reaches the device
    /// context, or re-enters an allocation entry point, so whatever a caller
    /// does under the guard, the allocator adds no lock edge of its own. A
    /// source check rather than a run because the property is about every
    /// path, and the paths that would violate it need a device.
    #[test]
    fn the_allocator_methods_take_no_lock() {
        let src = include_str!("caching_allocator.rs");
        let header = "impl<D: DriverAlloc> CachingAllocator<D> {";
        let start = src.find(header).expect("the allocator's method impl");
        // The impl ends at the first line that is a lone closing brace.
        let len = src[start..].find("\n}\n").expect("the impl's closing brace");
        let code: String = src[start..start + len]
            .lines()
            .map(|l| l.split("//").next().unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(code.contains("fn free_block"), "scanned the wrong block");
        for forbidden in [
            ".lock(",
            ".try_lock(",
            "context::",
            "with_cache",
            "ensure_context",
            "alloc_managed",
            "free_managed",
            "free_device",
            "allocator()",
        ] {
            assert!(
                !code.contains(forbidden),
                "a CachingAllocator method calls `{forbidden}`: the allocator mutex would stop \
                 being a leaf lock (see the lock-order note on CudaContext)"
            );
        }
    }

    /// Mock driver that hands out sequential addresses from a bump allocator.
    struct MockDriver {
        next_addr: AtomicUsize,
        alloc_count: AtomicUsize,
        free_count: AtomicUsize,
    }

    impl MockDriver {
        fn new() -> Self {
            MockDriver {
                // Start at a page-aligned address to mimic real GPU memory
                next_addr: AtomicUsize::new(0x1000_0000),
                alloc_count: AtomicUsize::new(0),
                free_count: AtomicUsize::new(0),
            }
        }
    }

    impl DriverAlloc for MockDriver {
        fn alloc(&self, size: usize) -> Result<*mut c_void, ()> {
            let addr = self.next_addr.fetch_add(size, Ordering::Relaxed);
            self.alloc_count.fetch_add(1, Ordering::Relaxed);
            Ok(addr as *mut c_void)
        }
        fn free(&self, _ptr: *mut c_void) {
            self.free_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn make_alloc() -> CachingAllocator<MockDriver> {
        CachingAllocator::with_driver(MockDriver::new())
    }

    #[test]
    fn test_alloc_returns_non_null() {
        let mut a = make_alloc();
        let ptr = a.alloc_with_grow(1024);
        assert!(ptr.is_some());
        assert!(!ptr.unwrap().is_null());
    }

    #[test]
    fn test_alloc_free_reuse() {
        let mut a = make_alloc();
        let p1 = a.alloc_with_grow(1024).unwrap();
        a.free_block(p1);

        // Second alloc of same size should hit cache (no new driver alloc)
        let driver_allocs_before = a.driver.alloc_count.load(Ordering::Relaxed);
        let p2 = a.alloc_from_cache(1024).unwrap();
        let driver_allocs_after = a.driver.alloc_count.load(Ordering::Relaxed);

        assert_eq!(driver_allocs_before, driver_allocs_after, "should reuse cached block");
        assert_eq!(p1, p2, "should return same pointer");
    }

    #[test]
    fn test_split_creates_remainder() {
        let mut a = make_alloc();
        // Allocate a small amount from a 2MB segment — should split
        let p1 = a.alloc_with_grow(512).unwrap();
        assert_eq!(a.stats.num_splits, 1, "should have split the segment");
        assert_eq!(a.stats.num_free_blocks, 1, "remainder should be in free-list");

        // The remainder should be usable
        let p2 = a.alloc_from_cache(1024).unwrap();
        assert!(p2 != p1);
        assert!(!p2.is_null());
    }

    #[test]
    fn test_coalesce_adjacent() {
        let mut a = make_alloc();
        let p1 = a.alloc_with_grow(512).unwrap();
        let p2 = a.alloc_from_cache(512).unwrap();

        // Free both — they should coalesce
        a.free_block(p1);
        a.free_block(p2);

        assert!(a.stats.num_coalesces > 0, "should have coalesced");
    }

    #[test]
    fn test_coalesce_three_way() {
        let mut a = make_alloc();
        let p1 = a.alloc_with_grow(512).unwrap();
        let p2 = a.alloc_from_cache(512).unwrap();
        let p3 = a.alloc_from_cache(512).unwrap();

        // Free outer two, then middle — all three should coalesce
        a.free_block(p1);
        a.free_block(p3);
        let coalesces_before = a.stats.num_coalesces;
        a.free_block(p2);
        assert!(a.stats.num_coalesces > coalesces_before, "middle free should coalesce with both neighbors");
    }

    #[test]
    fn test_best_fit() {
        let mut a = make_alloc();
        // Carve [guard][victim] pairs out of one 2 MB segment. The guards stay
        // allocated so the victims are never adjacent to each other; without
        // them all three victims coalesce back into a single 2 MB block on free
        // and best-fit selection is unobservable.
        let _g0 = a.alloc_with_grow(512).unwrap();
        let p_small = a.alloc_from_cache(512).unwrap();
        let _g1 = a.alloc_from_cache(512).unwrap();
        let p_med = a.alloc_from_cache(2048).unwrap();
        let _g2 = a.alloc_from_cache(512).unwrap();
        let p_large = a.alloc_from_cache(8192).unwrap();
        let _g3 = a.alloc_from_cache(512).unwrap();

        a.free_block(p_small);
        a.free_block(p_med);
        a.free_block(p_large);

        // Free blocks are now 512, 2048, 8192 (plus the segment's large tail).
        // A 1024 request must pick the 2048 block: 512 is too small, and 8192
        // and the tail are larger than necessary.
        let p = a.alloc_from_cache(1024).unwrap();
        assert_eq!(p, p_med, "best-fit should choose the smallest sufficient block");
    }

    /// Regression: the remainder left over from carving a small allocation out
    /// of a 2 MB small segment is itself larger than SMALL_THRESHOLD. It must be
    /// filed in the small pool (its segment's pool) rather than the large pool
    /// (its own size), or no small request can ever reuse it and every small
    /// alloc grows a fresh segment.
    #[test]
    fn test_small_segment_remainder_stays_in_small_pool() {
        let mut a = make_alloc();
        let _p = a.alloc_with_grow(1024).unwrap();

        let remainder = SMALL_SEGMENT_SIZE - 1024;
        assert!(
            !CachingAllocator::<MockDriver>::is_small(remainder),
            "precondition: the remainder is larger than SMALL_THRESHOLD",
        );
        assert_eq!(a.small_free.len(), 1, "remainder belongs to the small pool");
        assert!(a.large_free.is_empty(), "remainder must not land in the large pool");
    }

    #[test]
    fn test_drain_releases_empty_segments() {
        let mut a = make_alloc();
        let p1 = a.alloc_with_grow(512).unwrap();
        a.free_block(p1);

        assert_eq!(a.segments.len(), 1);
        let freed = a.drain_all();
        assert!(freed > 0);
        assert_eq!(a.segments.len(), 0, "empty segment should be released");
        assert_eq!(a.driver.free_count.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn test_drain_preserves_partial_segments() {
        let mut a = make_alloc();
        let _p1 = a.alloc_with_grow(512).unwrap();
        let p2 = a.alloc_from_cache(512).unwrap();
        a.free_block(p2); // p1 still allocated

        let freed = a.drain_all();
        assert_eq!(freed, 0, "should not free segment with live allocations");
        assert_eq!(a.segments.len(), 1);
    }

    #[test]
    fn test_memory_limit() {
        let mut a = make_alloc();
        a.memory_limit = 4 << 20; // 4 MB limit

        // Each alloc_with_grow reserves a fresh SMALL_SEGMENT_SIZE (2 MB) segment.
        let p1 = a.alloc_with_grow(512);
        assert!(p1.is_some());

        // Second segment: 4 MB reserved, exactly at the limit.
        let p2 = a.alloc_with_grow(512);
        assert!(p2.is_some());

        // Third would reserve 6 MB.
        let p3 = a.alloc_with_grow(512);
        assert!(p3.is_none(), "should fail when memory limit exceeded");
    }

    /// A large request grows a whole LARGE_SEGMENT_SIZE (20 MB) segment even when
    /// the request is far smaller, so a modest memory limit rejects it outright.
    #[test]
    fn test_memory_limit_large_pool_growth_is_coarse() {
        let mut a = make_alloc();
        a.memory_limit = 4 << 20; // 4 MB limit

        // 2 MB is a large request; growth reserves 20 MB, which exceeds the limit.
        assert!(a.alloc_with_grow(2 << 20).is_none());

        // Raising the limit past LARGE_SEGMENT_SIZE lets the same request through.
        a.memory_limit = LARGE_SEGMENT_SIZE;
        assert!(a.alloc_with_grow(2 << 20).is_some());
        assert_eq!(a.total_reserved, LARGE_SEGMENT_SIZE);
    }

    #[test]
    fn test_stats_tracking() {
        let mut a = make_alloc();
        let p1 = a.alloc_with_grow(1024).unwrap();
        assert_eq!(a.stats.num_allocs, 1);
        assert!(a.stats.allocated_bytes > 0);
        assert!(a.stats.reserved_bytes > 0);
        assert_eq!(a.stats.num_driver_allocs, 1);
        assert_eq!(a.stats.num_cache_misses, 1);

        a.free_block(p1);
        assert_eq!(a.stats.num_allocs, 0);

        // Re-alloc should be a cache hit
        let _p2 = a.alloc_from_cache(1024).unwrap();
        assert_eq!(a.stats.num_cache_hits, 1);
    }

    #[test]
    fn test_zero_size() {
        let mut a = make_alloc();
        assert!(a.alloc_from_cache(0).is_none());
        assert!(a.alloc_with_grow(0).is_none());
    }

    #[test]
    fn test_large_pool_boundary() {
        let mut a = make_alloc();
        // Exactly at small threshold should use small pool
        let p1 = a.alloc_with_grow(SMALL_THRESHOLD).unwrap();
        assert!(a.segments[0].is_small);
        a.free_block(p1);
        a.drain_all();

        // Just above threshold should use large pool
        let p2 = a.alloc_with_grow(SMALL_THRESHOLD + 1).unwrap();
        assert!(!a.segments[0].is_small);
        a.free_block(p2);
    }

    #[test]
    fn test_round_size() {
        for pool in [AllocPool::Transient, AllocPool::Persistent] {
            assert_eq!(CachingAllocator::<MockDriver>::round_size(0, pool), 0);
            assert_eq!(
                CachingAllocator::<MockDriver>::round_size(1, pool),
                SMALL_ALIGNMENT
            );
            assert_eq!(CachingAllocator::<MockDriver>::round_size(512, pool), 512);
            assert_eq!(CachingAllocator::<MockDriver>::round_size(513, pool), 1024);
            assert_eq!(
                CachingAllocator::<MockDriver>::round_size(SMALL_THRESHOLD, pool),
                SMALL_THRESHOLD
            );
            // Medium tier (1 MiB < size <= 32 MiB): 64 KiB alignment in both pools.
            let just_above_small = SMALL_THRESHOLD + 1;
            let rounded_med = CachingAllocator::<MockDriver>::round_size(just_above_small, pool);
            assert_eq!(rounded_med, SMALL_THRESHOLD + MEDIUM_ALIGNMENT);
            assert_eq!(rounded_med % MEDIUM_ALIGNMENT, 0);
            assert_eq!(
                CachingAllocator::<MockDriver>::round_size(MEDIUM_THRESHOLD, pool),
                MEDIUM_THRESHOLD
            );
        }

        // Above 32 MiB: Transient uses 512 KiB alignment; Persistent stays at 64 KiB.
        let above_medium = MEDIUM_THRESHOLD + 1;
        let rounded_transient =
            CachingAllocator::<MockDriver>::round_size(above_medium, AllocPool::Transient);
        assert_eq!(rounded_transient, MEDIUM_THRESHOLD + LARGE_ALIGNMENT);
        assert_eq!(rounded_transient % LARGE_ALIGNMENT, 0);

        let rounded_persistent =
            CachingAllocator::<MockDriver>::round_size(above_medium, AllocPool::Persistent);
        assert_eq!(rounded_persistent, MEDIUM_THRESHOLD + MEDIUM_ALIGNMENT);
        assert_eq!(rounded_persistent % MEDIUM_ALIGNMENT, 0);
    }

    /// Regression (D8 2 MiB rounding waste): realistic ~500M-parameter model
    /// persistent tensors (weights + AdamW m/v + bf16 cast copies) with
    /// non-power-of-two matrix shapes must suffer < 2% rounding overhead
    /// (and < 12 MiB total waste) under 64 KiB persistent alignment.
    #[test]
    fn test_persistent_500m_rounding_overhead_under_2_percent() {
        let _pool_guard = PoolGuard::new(AllocPool::Persistent);
        let mut a = make_alloc();

        // Realistic ~500M decoder geometry: 24 layers, d_model=1280, kv_dim=320,
        // d_ff=3456 (SwiGLU gate/up/down), vocab=49152.
        const LAYERS: usize = 24;
        const D_MODEL: usize = 1280;
        const KV_DIM: usize = 320;
        const D_FF: usize = 3456;
        const VOCAB: usize = 49152;

        let mut per_layer_elem_counts = Vec::new();
        per_layer_elem_counts.push(D_MODEL * D_MODEL); // wq: 1,638,400 elems (~6.25 MiB f32 / ~3.125 MiB bf16)
        per_layer_elem_counts.push(D_MODEL * KV_DIM);  // wk: 409,600 elems (~1.56 MiB f32)
        per_layer_elem_counts.push(D_MODEL * KV_DIM);  // wv: 409,600 elems (~1.56 MiB f32)
        per_layer_elem_counts.push(D_MODEL * D_MODEL); // wo: 1,638,400 elems
        per_layer_elem_counts.push(D_MODEL * D_FF);    // w_gate: 4,423,680 elems (~16.875 MiB f32 / ~8.44 MiB bf16)
        per_layer_elem_counts.push(D_MODEL * D_FF);    // w_up: 4,423,680 elems
        per_layer_elem_counts.push(D_FF * D_MODEL);    // w_down: 4,423,680 elems
        per_layer_elem_counts.push(D_MODEL);           // rmsnorm_1 gamma (small)
        per_layer_elem_counts.push(D_MODEL);           // rmsnorm_2 gamma (small)

        // Add non-power-of-two oddities (e.g. QK-norm / vocab padded to 50257 / odd FFN).
        let mut requests: Vec<usize> = Vec::new();
        // Token embedding + tied/untied LM head (f32 master + AdamW m + AdamW v + bf16 cast)
        for elems in [VOCAB * D_MODEL, 50257 * D_MODEL] {
            requests.push(elems * 4); // weight f32
            requests.push(elems * 4); // m f32
            requests.push(elems * 4); // v f32
            requests.push(elems * 2); // bf16 cast image
        }
        for _layer in 0..LAYERS {
            for &elems in &per_layer_elem_counts {
                // Non-power-of-two byte sizes: add 1024-byte-unaligned counts via
                // realistic slightly-uneven shapes on FFN/proj tensors too.
                let f32_bytes = elems * 4;
                let bf16_bytes = elems * 2;
                requests.push(f32_bytes); // f32 weight
                requests.push(f32_bytes); // AdamW m
                requests.push(f32_bytes); // AdamW v
                if elems > D_MODEL {
                    requests.push(bf16_bytes); // persistent bf16 cast image
                }
            }
        }
        // Extra non-64KiB-multiple persistent shapes (e.g. vocab=32000 * 1536, 1536 * 4096 + bias).
        for _ in 0..24 {
            requests.push(1536 * 1536 * 2 + 12_288); // ~4.51 MiB
            requests.push(1536 * 512 * 4 + 4_096);   // ~3.00 MiB + 4 KiB
        }

        let mut total_requested = 0usize;
        let mut old_2mib_waste = 0usize;
        const OLD_2MIB: usize = 2 << 20;

        let mut ptrs = Vec::with_capacity(requests.len());
        for &req in &requests {
            total_requested += req;
            if req > SMALL_THRESHOLD {
                let old_rounded = (req + OLD_2MIB - 1) & !(OLD_2MIB - 1);
                old_2mib_waste += old_rounded - req;
            }
            let ptr = a
                .alloc_from_cache(req)
                .or_else(|| a.alloc_with_grow(req))
                .expect("mock persistent alloc");
            ptrs.push(ptr);
        }

        // Anti-vacuity: the old 2 MiB tier would have wasted hundreds of MiB on these shapes.
        assert!(
            old_2mib_waste > 200 << 20,
            "test shapes must exercise non-2MiB-aligned persistent tensors (old waste was {} MiB)",
            old_2mib_waste / (1 << 20)
        );

        let actual_waste = a.stats.internal_fragmentation_bytes;
        let overhead_ratio = actual_waste as f64 / total_requested as f64;
        assert!(
            overhead_ratio < 0.02,
            "persistent rounding overhead {:.4}% ({} bytes / {} bytes) exceeds 2% budget",
            overhead_ratio * 100.0,
            actual_waste,
            total_requested,
        );
        assert!(
            actual_waste < 12 << 20,
            "persistent rounding waste {} bytes exceeds 12 MiB target",
            actual_waste,
        );

        for p in ptrs {
            a.free_block(p);
        }
    }

    /// Regression: splitting inside a 20 MiB large-pool segment uses 64 KiB
    /// (`MEDIUM_MIN_SPLIT`) instead of 2 MiB, so medium allocations reuse
    /// sub-2MiB remainders cleanly without stranding up to 2 MiB per block.
    #[test]
    fn test_medium_min_split_reuses_sub_2mib_remainder() {
        let _pool_guard = PoolGuard::new(AllocPool::Persistent);
        let mut a = make_alloc();

        // Carve 18.5 MiB out of a 20 MiB segment -> 1.5 MiB remainder.
        // With the old LARGE_MIN_SPLIT = 2 MiB, this could NOT split and wasted 1.5 MiB.
        let req1 = (18 << 20) + (512 << 10); // 18.5 MiB
        let p1 = a.alloc_with_grow(req1).unwrap();
        assert_eq!(a.stats.num_splits, 1, "1.5 MiB remainder must split at 64 KiB granularity");
        assert_eq!(a.stats.internal_fragmentation_bytes, 0);

        // Next 1.5 MiB persistent request must hit the split remainder without growing.
        let req2 = (1 << 20) + (512 << 10); // 1.5 MiB
        let p2 = a.alloc_from_cache(req2).expect("1.5 MiB remainder should satisfy cache hit");
        assert_ne!(p1, p2);
        assert_eq!(a.driver.alloc_count.load(Ordering::Relaxed), 1);

        a.free_block(p1);
        a.free_block(p2);
    }

    #[test]
    fn test_repeated_alloc_free_no_growth() {
        let mut a = make_alloc();
        // Simulate training loop: same-sized allocs repeated. Cache first, then
        // grow on a miss — the order the runtime uses in cuda::mod::alloc.
        for _ in 0..100 {
            let p = a.alloc_from_cache(4096).or_else(|| a.alloc_with_grow(4096)).unwrap();
            a.free_block(p);
        }
        // Should only have 1 driver allocation (the initial segment)
        assert_eq!(a.driver.alloc_count.load(Ordering::Relaxed), 1,
                   "repeated same-size alloc/free should reuse, not grow");
    }

    // ── step-boundary release policy (drain_if_bloated) ──────────────

    const MIB: usize = 1 << 20;

    /// One training-step-shaped window: allocate `sizes` (cache first, then
    /// grow — the runtime's order), free them all, then take the boundary
    /// decision. Returns (decision, driver allocations during the window).
    fn window(a: &mut CachingAllocator<MockDriver>, sizes: &[usize]) -> (Option<usize>, usize) {
        let before = a.driver.alloc_count.load(Ordering::Relaxed);
        let ptrs: Vec<_> = sizes
            .iter()
            .map(|&s| a.alloc_from_cache(s).or_else(|| a.alloc_with_grow(s)).unwrap())
            .collect();
        for p in ptrs {
            a.free_block(p);
        }
        let grew = a.driver.alloc_count.load(Ordering::Relaxed) - before;
        (a.drain_if_bloated(), grew)
    }

    /// Steady state: the same step twice keeps its segments. The second step
    /// is served from the cache entirely, which is the point of not draining
    /// (the old per-step drain re-allocated every segment, every step).
    #[test]
    fn steady_steps_keep_the_pool() {
        let mut a = make_alloc();
        let step = [300 * MIB, 200 * MIB, 100 * MIB, 64 * 1024, 4096];
        let (d1, g1) = window(&mut a, &step);
        assert_eq!(d1, None, "first step: the pool holds exactly what it needed");
        assert!(g1 > 0);
        let reserved = a.total_reserved;
        for i in 2..6 {
            let (d, g) = window(&mut a, &step);
            assert_eq!(d, None, "step {i}: nothing to release");
            assert_eq!(g, 0, "step {i}: served from the cache, no driver allocation");
            assert_eq!(a.total_reserved, reserved, "step {i}: reservation flat");
        }
    }

    /// A phase whose sizes the cache cannot reuse (twenty 100 MiB blocks, then
    /// one 1.5 GiB block) leaves 2 GiB idle beside a 1.5 GiB working set: more
    /// than max(1 GiB, half the demand). The boundary releases it — the per-step
    /// reset the drain existed for, in the case it existed for.
    #[test]
    fn a_pool_holding_far_more_than_the_step_needed_is_released() {
        let mut a = make_alloc();
        let (d, _) = window(&mut a, &[100 * MIB; 20]);
        assert_eq!(d, None);
        assert_eq!(a.total_reserved, 2000 * MIB);
        let (d, grew) = window(&mut a, &[1500 * MIB]);
        assert_eq!(grew, 1, "no 100 MiB segment holds 1.5 GiB: one new segment");
        let freed = d.expect("2 GiB idle beside a 1.5 GiB step must be released");
        assert_eq!(freed, 3500 * MIB, "every idle transient segment goes back");
        assert_eq!(a.total_reserved, 0);
    }

    /// Below the threshold the pool is kept: 0.9 GiB idle beside a 2 GiB step
    /// is under the 1 GiB floor.
    #[test]
    fn modest_slack_is_kept() {
        let mut a = make_alloc();
        let (d, _) = window(&mut a, &[100 * MIB; 9]);
        assert_eq!(d, None);
        let (d, _) = window(&mut a, &[2000 * MIB]);
        assert_eq!(d, None, "900 MiB idle < max(1 GiB, 1000 MiB): kept");
        assert_eq!(a.total_reserved, 2900 * MIB);
    }

    /// Live (carried) bytes are not demand. A 4 GB block stays allocated
    /// across the boundary; the step then moves from twelve 100 MiB blocks to
    /// one 1.5 GiB block. Idle beside the step's peak: 1.2 GiB. Demand: 1.5 GiB
    /// (the peak minus what is still live), so the threshold is the 1 GiB
    /// floor and the pool is released. Counting the carried 4 GB as demand
    /// would have raised the threshold to 2.75 GiB and kept it.
    #[test]
    fn carried_bytes_are_not_counted_as_demand() {
        let mut a = make_alloc();
        let carried = a.alloc_with_grow(4000 * MIB).unwrap();
        let (d, _) = window(&mut a, &[100 * MIB; 12]);
        assert_eq!(d, None, "the step used all it reserved");
        let (d, _) = window(&mut a, &[1500 * MIB]);
        assert_eq!(d, Some(2700 * MIB), "1.2 GiB idle > max(1 GiB, 0.75 GiB)");
        assert_eq!(a.total_reserved, 4000 * MIB, "the carried block's segment stays");
        a.free_block(carried);
    }

    // ── P0.1 per-surface VRAM accounting ─────────────────────────────

    /// Restore the thread-local surface on scope exit so a failing assert
    /// can't leak a non-default tag into other tests on this thread.
    fn with_default_surface() -> SurfaceGuard {
        SurfaceGuard::new(SurfaceTag::Other)
    }

    #[test]
    fn test_surface_current_and_peak_tracking() {
        let _restore = with_default_surface();
        let mut a = make_alloc();

        set_alloc_surface(SurfaceTag::Weights);
        let p1 = a.alloc_with_grow(1024).unwrap();
        set_alloc_surface(SurfaceTag::Grads);
        let p2 = a.alloc_from_cache(2048).unwrap();

        let w = a.surface_counters[SurfaceTag::Weights as usize];
        let g = a.surface_counters[SurfaceTag::Grads as usize];
        assert_eq!(w.current_bytes, 1024);
        assert_eq!(g.current_bytes, 2048);

        a.free_block(p1);
        a.free_block(p2);
        let w = a.surface_counters[SurfaceTag::Weights as usize];
        let g = a.surface_counters[SurfaceTag::Grads as usize];
        assert_eq!(w.current_bytes, 0, "weights current returns to 0 on free");
        assert_eq!(g.current_bytes, 0, "grads current returns to 0 on free");
        assert_eq!(w.peak_bytes, 1024, "weights peak survives the free");
        assert_eq!(g.peak_bytes, 2048, "grads peak survives the free");
    }

    /// Untagged allocations land on the `Other` surface (the thread-local
    /// default), and the sum over surfaces matches `allocated_bytes`.
    #[test]
    fn test_surface_default_is_other_and_sums_match() {
        let _restore = with_default_surface();
        let mut a = make_alloc();
        let _p = a.alloc_with_grow(4096).unwrap();
        let o = a.surface_counters[SurfaceTag::Other as usize];
        assert_eq!(o.current_bytes, 4096);
        let total: usize = a.surface_counters.iter().map(|c| c.current_bytes).sum();
        assert_eq!(total, a.stats.allocated_bytes);
    }

    /// The at-global-peak snapshot is the per-surface decomposition of the
    /// moment `peak_allocated_bytes` was last set — later churn below the
    /// peak must not disturb it.
    #[test]
    fn test_surface_snapshot_at_global_peak() {
        let _restore = with_default_surface();
        let mut a = make_alloc();

        set_alloc_surface(SurfaceTag::Weights);
        let _p1 = a.alloc_with_grow(1024).unwrap();
        set_alloc_surface(SurfaceTag::Grads);
        let p2 = a.alloc_from_cache(4096).unwrap();
        // Global peak: 5120 bytes = weights 1024 + grads 4096.

        a.free_block(p2);
        set_alloc_surface(SurfaceTag::Activations);
        let _p3 = a.alloc_from_cache(2048).unwrap();
        // Total now 3072 < peak — the snapshot must still show the peak mix.

        assert_eq!(a.stats.peak_allocated_bytes, 5120);
        let w = a.surface_counters[SurfaceTag::Weights as usize];
        let g = a.surface_counters[SurfaceTag::Grads as usize];
        let act = a.surface_counters[SurfaceTag::Activations as usize];
        assert_eq!(w.at_global_peak_bytes, 1024);
        assert_eq!(g.at_global_peak_bytes, 4096);
        assert_eq!(act.at_global_peak_bytes, 0, "activations were not live at the peak");
    }

    #[test]
    fn test_surface_guard_restores_on_drop_and_nests() {
        let _restore = with_default_surface();
        assert_eq!(get_alloc_surface(), SurfaceTag::Other);
        {
            let _g1 = SurfaceGuard::new(SurfaceTag::AttnWorkspace);
            assert_eq!(get_alloc_surface(), SurfaceTag::AttnWorkspace);
            {
                let _g2 = SurfaceGuard::new(SurfaceTag::Grads);
                assert_eq!(get_alloc_surface(), SurfaceTag::Grads);
            }
            assert_eq!(get_alloc_surface(), SurfaceTag::AttnWorkspace);
        }
        assert_eq!(get_alloc_surface(), SurfaceTag::Other);
    }

    #[test]
    fn test_pool_guard_restores_on_drop_and_nests() {
        // Thread-local, so no cross-test interference; establish the
        // baseline explicitly rather than assuming it.
        set_alloc_pool(AllocPool::Transient);
        {
            let _g1 = PoolGuard::new(AllocPool::Persistent);
            assert_eq!(get_alloc_pool(), AllocPool::Persistent);
            {
                let _g2 = PoolGuard::new(AllocPool::Transient);
                assert_eq!(get_alloc_pool(), AllocPool::Transient);
            }
            assert_eq!(get_alloc_pool(), AllocPool::Persistent);
        }
        assert_eq!(get_alloc_pool(), AllocPool::Transient);
    }

    /// THE case the guard exists for, and the one the manual
    /// `set(P); ...; set(prev)` brackets it replaced got wrong: a panic
    /// inside the bracket must not leave the thread pinned Persistent —
    /// every later Transient allocation on the thread would land in
    /// Persistent-tagged segments drain_all never returns to the driver,
    /// with the per-pool accounting lying about all of it.
    #[test]
    fn test_pool_guard_restores_during_unwind() {
        set_alloc_pool(AllocPool::Transient);
        let caught = std::panic::catch_unwind(|| {
            let _g = PoolGuard::new(AllocPool::Persistent);
            assert_eq!(get_alloc_pool(), AllocPool::Persistent);
            panic!("mid-bracket failure");
        });
        assert!(caught.is_err(), "the probe must actually panic");
        assert_eq!(
            get_alloc_pool(),
            AllocPool::Transient,
            "a panic mid-bracket left the thread pinned Persistent"
        );
    }

    #[test]
    fn test_surface_breakdown_names_and_order() {
        let a = make_alloc();
        let b = a.surface_breakdown();
        assert_eq!(b.len(), NUM_SURFACES);
        let names: Vec<&str> = b.iter().map(|(n, _, _)| *n).collect();
        assert_eq!(
            names,
            vec![
                "other", "weights", "optim_m", "optim_v",
                "m_partial", "grads", "activations", "attn_workspace",
            ],
        );
    }

    #[test]
    fn test_surface_tag_from_u8_roundtrip_and_unknown() {
        for t in SurfaceTag::ALL {
            assert_eq!(SurfaceTag::from_u8(t as u8), t);
        }
        assert_eq!(SurfaceTag::from_u8(200), SurfaceTag::Other);
    }

    // ── A1 unified accounting: external (async / direct-device) allocs ────

    fn ext_meta(surface: SurfaceTag, bytes: usize, lifetime: AllocationLifetime) -> AllocationMetadata {
        AllocationMetadata { surface, pool: AllocPool::Transient, bytes, lifetime }
    }

    /// External allocations reach the surface counters, allocated_bytes, the
    /// global peak, and the cumulative-count gate — and reverse cleanly.
    #[test]
    fn test_external_alloc_accounted_and_reversible() {
        let _restore = with_default_surface();
        let mut a = make_alloc();
        // A workspace (attn_workspace) allocated directly via cuMemAlloc_v2.
        let ws = 0x1000usize as *mut c_void;
        a.record_external_alloc(ws, ext_meta(SurfaceTag::AttnWorkspace, 4096, AllocationLifetime::DirectDevice));
        assert_eq!(a.stats.allocated_bytes, 4096);
        assert_eq!(a.surface_counters[SurfaceTag::AttnWorkspace as usize].current_bytes, 4096);
        assert_eq!(a.peak_allocated_bytes(), 4096);
        assert_eq!(a.cumulative_alloc_count(), 1);
        assert_eq!(a.stats.num_external_allocs, 1);

        assert!(a.record_external_free(ws), "known ptr frees");
        assert_eq!(a.stats.allocated_bytes, 0);
        assert_eq!(a.surface_counters[SurfaceTag::AttnWorkspace as usize].current_bytes, 0);
        assert_eq!(a.surface_peak(SurfaceTag::AttnWorkspace), 4096, "peak survives free");
        assert!(!a.record_external_free(ws), "double free is a no-op");
    }

    /// The surface-sum invariant holds across a MIX of pooled blocks and
    /// external allocations — the core A1 unification guarantee.
    #[test]
    fn test_external_and_pooled_sum_invariant() {
        let _restore = with_default_surface();
        let mut a = make_alloc();

        set_alloc_surface(SurfaceTag::Weights);
        let p = a.alloc_with_grow(2048).unwrap(); // pooled weights
        set_alloc_surface(SurfaceTag::Other);
        // Async allocation (e.g. NSL_ASYNC_ALLOC path) tagged Grads.
        a.record_external_alloc(0x2000usize as *mut c_void, ext_meta(SurfaceTag::Grads, 8192, AllocationLifetime::Async));

        let total: usize = a.surface_counters.iter().map(|c| c.current_bytes).sum();
        assert_eq!(total, a.stats.allocated_bytes, "surfaces sum to allocated_bytes across pooled+external");
        assert!(a.stats.allocated_bytes >= 2048 + 8192);

        a.free_block(p);
        assert!(a.record_external_free(0x2000usize as *mut c_void));
        let total: usize = a.surface_counters.iter().map(|c| c.current_bytes).sum();
        assert_eq!(total, 0);
        assert_eq!(a.stats.allocated_bytes, 0);
    }

    /// The global-peak decomposition includes external allocations that were
    /// live at the peak (previously these were invisible → under-reported peak).
    #[test]
    fn test_external_contributes_to_global_peak_decomposition() {
        let _restore = with_default_surface();
        let mut a = make_alloc();
        set_alloc_surface(SurfaceTag::Weights);
        let _p = a.alloc_with_grow(1024).unwrap();
        // Direct workspace live at the peak.
        a.record_external_alloc(0x3000usize as *mut c_void, ext_meta(SurfaceTag::AttnWorkspace, 16384, AllocationLifetime::DirectDevice));
        assert_eq!(a.peak_allocated_bytes(), 1024 + 16384);
        assert_eq!(a.surface_at_global_peak(SurfaceTag::AttnWorkspace), 16384);
        assert_eq!(a.surface_at_global_peak(SurfaceTag::Weights), 1024);
    }

    /// `reset_peak_and_counts` re-seeds peaks to current live bytes and zeroes
    /// the cumulative counters — the per-step measurement primitive.
    #[test]
    fn test_reset_peak_and_counts() {
        let _restore = with_default_surface();
        let mut a = make_alloc();
        set_alloc_surface(SurfaceTag::Weights);
        let p = a.alloc_with_grow(4096).unwrap(); // persistent-ish live bytes
        a.record_external_alloc(0x4000usize as *mut c_void, ext_meta(SurfaceTag::AttnWorkspace, 8192, AllocationLifetime::DirectDevice));
        assert!(a.record_external_free(0x4000usize as *mut c_void));
        // Peak captured 4096+8192; cumulative counted 2 allocs.
        assert_eq!(a.peak_allocated_bytes(), 12288);
        assert_eq!(a.cumulative_alloc_count(), 2);

        a.reset_peak_and_counts();
        assert_eq!(a.cumulative_alloc_count(), 0, "counts zeroed");
        assert_eq!(a.peak_allocated_bytes(), 4096, "peak re-seeds to current live bytes");
        assert_eq!(a.surface_peak(SurfaceTag::Weights), 4096);
        assert_eq!(a.surface_peak(SurfaceTag::AttnWorkspace), 0, "freed surface re-seeds to 0");
        a.free_block(p);
    }

    /// Clear the OOM-context thread-local on scope exit so a failing assert
    /// can't leak a context into other tests on this thread.
    struct ContextRestore;
    impl Drop for ContextRestore {
        fn drop(&mut self) {
            crate::cuda::inner::set_oom_context("");
        }
    }

    #[test]
    fn test_context_table_snapshot_at_global_peak() {
        let _restore = with_default_surface();
        let _ctx = ContextRestore;
        let mut a = make_alloc();

        crate::cuda::inner::set_oom_context("matmul_f32");
        let _p1 = a.alloc_with_grow(1024).unwrap();
        crate::cuda::inner::set_oom_context("nsl_silu_f32");
        let p2 = a.alloc_from_cache(4096).unwrap();
        // Global peak: matmul 1024 + silu 4096.

        a.free_block(p2);
        crate::cuda::inner::set_oom_context("nsl_add_f32");
        let _p3 = a.alloc_from_cache(2048).unwrap();

        // Current live is matmul + add — NOT the peak mix. The at-peak table
        // must still name the contexts that WERE the peak; that is the whole
        // point (the live tables already exist and cannot say this).
        let peak = a.contexts_at_peak_sorted();
        assert_eq!(peak.len(), 2, "exactly the two peak contexts: {peak:?}");
        assert_eq!(peak[0], ("nsl_silu_f32".to_string(), 4096, 1));
        assert_eq!(peak[1], ("matmul_f32".to_string(), 1024, 1));
        assert!(
            !peak.iter().any(|(c, ..)| c == "nsl_add_f32"),
            "a post-peak allocation must not appear in the at-peak table"
        );
    }

    #[test]
    fn test_context_live_aggregate_tracks_alloc_free() {
        let _restore = with_default_surface();
        let _ctx = ContextRestore;
        let mut a = make_alloc();
        crate::cuda::inner::set_oom_context("k1");
        let p1 = a.alloc_with_grow(1024).unwrap();
        let p2 = a.alloc_from_cache(1024).unwrap();
        assert_eq!(a.context_live.get("k1"), Some(&(2048, 2)));
        a.free_block(p1);
        assert_eq!(a.context_live.get("k1"), Some(&(1024, 1)));
        a.free_block(p2);
        assert!(
            a.context_live.get("k1").is_none(),
            "emptied context entries are removed so the snapshot stays small"
        );
    }

    #[test]
    fn test_reset_reseeds_context_table_to_live() {
        let _restore = with_default_surface();
        let _ctx = ContextRestore;
        let mut a = make_alloc();
        crate::cuda::inner::set_oom_context("ramp");
        let p1 = a.alloc_with_grow(8192).unwrap();
        a.free_block(p1);
        crate::cuda::inner::set_oom_context("steady");
        let _p2 = a.alloc_from_cache(1024).unwrap();
        // The run-level peak names the ramp; a region reset (per-step
        // attribution) must re-seed the table to what is live NOW.
        assert_eq!(a.contexts_at_peak_sorted()[0].0, "ramp");
        a.reset_peak_and_counts();
        let peak = a.contexts_at_peak_sorted();
        assert_eq!(peak.len(), 1);
        assert_eq!(peak[0].0, "steady");
    }
}

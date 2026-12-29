//! KvCacheManager: high-level API combining BlockAllocator + PageTables
//! for multi-layer, multi-sequence paged KV-cache management.
//!
//! This is the entry point that model codegen calls to manage KV-caches
//! during autoregressive generation.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::paged_kv::block_alloc::{BlockAllocator, KvDtype};
use crate::paged_kv::page_table::PageTable;
use crate::paged_kv::{BlockId, SeqId};

/// High-level manager for paged KV-caches across multiple sequences.
///
/// Combines a shared [`BlockAllocator`] with per-sequence [`PageTable`]s,
/// providing a simple API for allocating sequences, appending tokens,
/// and accessing KV storage pointers (F32, FP16, BF16, FP8 E4M3, or INT8).
pub struct KvCacheManager {
    allocator: BlockAllocator,
    page_tables: HashMap<SeqId, PageTable>,
    num_layers: usize,
    next_seq_id: SeqId,
}

impl KvCacheManager {
    /// Create a new CPU-backed `F32` KV-cache manager.
    pub fn new(
        num_blocks: usize,
        block_size: usize,
        num_heads: usize,
        head_dim: usize,
        num_layers: usize,
    ) -> Self {
        Self::new_with_dtype(num_blocks, block_size, num_heads, head_dim, num_layers, KvDtype::F32)
    }

    /// Create a new CPU-backed KV-cache manager with explicit [`KvDtype`].
    pub fn new_with_dtype(
        num_blocks: usize,
        block_size: usize,
        num_heads: usize,
        head_dim: usize,
        num_layers: usize,
        dtype: KvDtype,
    ) -> Self {
        KvCacheManager {
            allocator: BlockAllocator::new_cpu_with_dtype(
                num_blocks, block_size, num_heads, head_dim, dtype,
            ),
            page_tables: HashMap::new(),
            num_layers,
            next_seq_id: 0,
        }
    }

    /// Create a new GPU-backed `F32` KV-cache manager (requires the `cuda` feature).
    #[cfg(feature = "cuda")]
    pub fn new_gpu(
        num_blocks: usize,
        block_size: usize,
        num_heads: usize,
        head_dim: usize,
        num_layers: usize,
    ) -> Self {
        Self::new_gpu_with_dtype(num_blocks, block_size, num_heads, head_dim, num_layers, KvDtype::F32)
    }

    /// Create a new GPU-backed KV-cache manager with explicit [`KvDtype`].
    #[cfg(feature = "cuda")]
    pub fn new_gpu_with_dtype(
        num_blocks: usize,
        block_size: usize,
        num_heads: usize,
        head_dim: usize,
        num_layers: usize,
        dtype: KvDtype,
    ) -> Self {
        KvCacheManager {
            allocator: BlockAllocator::new_gpu_with_dtype(
                num_blocks, block_size, num_heads, head_dim, dtype,
            ),
            page_tables: HashMap::new(),
            num_layers,
            next_seq_id: 0,
        }
    }

    // ── Sequence lifecycle ────────────────────────────────────────────────────

    /// Allocate a new sequence with an empty page table.
    pub fn alloc_sequence(&mut self) -> SeqId {
        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;
        let pt = PageTable::new(self.allocator.block_size);
        self.page_tables.insert(seq_id, pt);
        seq_id
    }

    /// Free all blocks for a sequence and remove its page table.
    pub fn free_sequence(&mut self, seq_id: SeqId) {
        if let Some(mut pt) = self.page_tables.remove(&seq_id) {
            let blocks = pt.drain_blocks();
            for block_id in blocks {
                crate::profiling::profiler_record_free(block_id, seq_id);
                self.allocator.free(block_id);
            }
        }
    }

    // ── Token operations ──────────────────────────────────────────────────────

    /// Append a token to a sequence, auto-allocating a new block when needed.
    pub fn append_token(&mut self, seq_id: SeqId) -> Result<(BlockId, usize), &'static str> {
        let pt = self
            .page_tables
            .get_mut(&seq_id)
            .expect("append_token: unknown seq_id");

        if pt.needs_new_block() {
            let block_id = self.allocator.alloc().ok_or("KV-cache out of blocks")?;
            pt.push_block(block_id);
            crate::profiling::profiler_record_alloc(block_id, seq_id);
        }

        Ok(pt.append_token())
    }

    /// Write a post-RoPE token's K/V vectors into `(block_id, offset)` on CPU,
    /// quantizing into FP8 E4M3 or INT8 when configured.
    pub fn write_token_kv_cpu(
        &mut self,
        block_id: BlockId,
        offset: usize,
        k_f32: &[f32],
        v_f32: &[f32],
    ) {
        self.allocator.write_kv_token_cpu(block_id, offset, k_f32, v_f32);
    }

    /// Read and dequantize a token's K/V vectors from `(block_id, offset)` on CPU.
    pub fn read_token_kv_cpu(
        &self,
        block_id: BlockId,
        offset: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) {
        self.allocator.read_kv_token_cpu(block_id, offset, k_out, v_out);
    }

    // ── Pointer accessors ─────────────────────────────────────────────────────

    /// Returns `(k_ptr, v_ptr)` for a specific block.
    pub fn get_kv_ptrs(&self, _seq_id: SeqId, block_id: BlockId) -> (*mut f32, *mut f32) {
        unsafe {
            let k = self.allocator.k_block_ptr(block_id);
            let v = self.allocator.v_block_ptr(block_id);
            (k, v)
        }
    }

    /// Returns `(k_scale_ptr, v_scale_ptr)` for a quantized block (null when unquantized).
    pub fn get_kv_scale_ptrs(&self, block_id: BlockId) -> (*mut f32, *mut f32) {
        unsafe {
            let ks = self.allocator.k_scale_block_ptr(block_id);
            let vs = self.allocator.v_scale_block_ptr(block_id);
            (ks, vs)
        }
    }

    /// On-device post-RoPE KV write via KIR (`nsl_kv_rope_write_{fp16,fp8_e4m3,int8}`).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn write_token_kv_gpu(
        &self,
        d_k_in: u64,
        d_v_in: u64,
        d_cos_row: u64,
        d_sin_row: u64,
        block_id: BlockId,
        slot_in_block: usize,
    ) -> bool {
        let kir_dt = match self.allocator.dtype {
            KvDtype::Fp16 => nsl_kir::kernels::kv_cache::KvKernelDtype::Fp16,
            KvDtype::Fp8E4m3 => nsl_kir::kernels::kv_cache::KvKernelDtype::Fp8E4m3,
            KvDtype::Int8 => nsl_kir::kernels::kv_cache::KvKernelDtype::Int8,
            KvDtype::F32 | KvDtype::Bf16 => return false,
        };
        let (k0, v0) = unsafe { (self.allocator.k_block_ptr(0), self.allocator.v_block_ptr(0)) };
        let (ks0, vs0) = unsafe {
            (self.allocator.k_scale_block_ptr(0), self.allocator.v_scale_block_ptr(0))
        };
        crate::cuda::quant_kernels::launch_kv_rope_write(
            kir_dt,
            d_k_in,
            d_v_in,
            d_cos_row,
            d_sin_row,
            k0 as u64,
            v0 as u64,
            ks0 as u64,
            vs0 as u64,
            block_id,
            slot_in_block as u32,
            self.allocator.num_heads as u32,
            self.allocator.head_dim as u32,
            self.allocator.block_size as u32,
        )
    }

    /// On-device GQA paged decode attention via KIR (`nsl_paged_decode_attn_{fp16,fp8_e4m3,int8}`).
    #[cfg(feature = "cuda")]
    pub fn paged_decode_attn_gpu(
        &self,
        d_q: u64,
        d_block_table: u64,
        d_out: u64,
        seq_len: usize,
        n_heads: usize,
    ) -> bool {
        let kir_dt = match self.allocator.dtype {
            KvDtype::Fp16 => nsl_kir::kernels::kv_cache::KvKernelDtype::Fp16,
            KvDtype::Fp8E4m3 => nsl_kir::kernels::kv_cache::KvKernelDtype::Fp8E4m3,
            KvDtype::Int8 => nsl_kir::kernels::kv_cache::KvKernelDtype::Int8,
            KvDtype::F32 | KvDtype::Bf16 => return false,
        };
        let (k0, v0) = unsafe { (self.allocator.k_block_ptr(0), self.allocator.v_block_ptr(0)) };
        let (ks0, vs0) = unsafe {
            (self.allocator.k_scale_block_ptr(0), self.allocator.v_scale_block_ptr(0))
        };
        crate::cuda::quant_kernels::launch_paged_decode_attn(
            kir_dt,
            d_q,
            k0 as u64,
            v0 as u64,
            ks0 as u64,
            vs0 as u64,
            d_block_table,
            d_out,
            seq_len as u32,
            n_heads as u32,
            self.allocator.num_heads as u32,
            self.allocator.head_dim as u32,
            self.allocator.block_size as u32,
        )
    }

    // ── Query methods ─────────────────────────────────────────────────────────

    /// Element storage format of this cache pool.
    pub fn kv_dtype(&self) -> KvDtype {
        self.allocator.dtype
    }

    /// Total allocated KV pool memory in bytes (including scale pools).
    pub fn total_pool_bytes(&self) -> usize {
        self.allocator.total_pool_bytes()
    }

    /// Returns the total number of tokens appended to the given sequence.
    pub fn seq_token_count(&self, seq_id: SeqId) -> usize {
        self.page_tables
            .get(&seq_id)
            .expect("seq_token_count: unknown seq_id")
            .token_count()
    }

    /// Returns a slice of all physical block IDs for the given sequence.
    pub fn seq_block_ids(&self, seq_id: SeqId) -> &[BlockId] {
        self.page_tables
            .get(&seq_id)
            .expect("seq_block_ids: unknown seq_id")
            .block_ids()
    }

    /// Returns the fraction of blocks currently in use, in `[0.0, 1.0]`.
    pub fn utilization(&self) -> f64 {
        self.allocator.utilization()
    }

    /// Returns the number of transformer layers (stored for future use).
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }
}

// ── FFI exports ─────────────────────────────────────────────────────────────

/// Convert handle (i64) back to `&Mutex<KvCacheManager>`.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`nsl_kv_cache_init`] or
/// [`nsl_kv_cache_init_gpu`].
unsafe fn from_handle(handle: i64) -> &'static Mutex<KvCacheManager> {
    unsafe { &*(handle as *const Mutex<KvCacheManager>) }
}

/// Create a new CPU-backed KV-cache manager and return an opaque handle.
///
/// The cache stores K and V as written; there is no compressed storage.
/// (Three `compress_*` arguments used to be accepted here, logged as "KV
/// cache compression" and stored on the manager, where nothing read them.)
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_init(
    num_blocks: i64,
    block_size: i64,
    num_heads: i64,
    head_dim: i64,
    num_layers: i64,
) -> i64 {
    let mgr = KvCacheManager::new(
        num_blocks as usize,
        block_size as usize,
        num_heads as usize,
        head_dim as usize,
        num_layers as usize,
    );
    let boxed = Box::new(Mutex::new(mgr));
    Box::into_raw(boxed) as i64
}

/// Create a new GPU-backed KV-cache manager and return an opaque handle.
/// Falls back to CPU if the `cuda` feature is not enabled.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_init_gpu(
    num_blocks: i64,
    block_size: i64,
    num_heads: i64,
    head_dim: i64,
    num_layers: i64,
) -> i64 {
    #[cfg(feature = "cuda")]
    {
        let mgr = KvCacheManager::new_gpu(
            num_blocks as usize,
            block_size as usize,
            num_heads as usize,
            head_dim as usize,
            num_layers as usize,
        );
        let boxed = Box::new(Mutex::new(mgr));
        Box::into_raw(boxed) as i64
    }
    #[cfg(not(feature = "cuda"))]
    {
        crate::nsl_log!(WARN, "nsl", "nsl: nsl_kv_cache_init_gpu called but CUDA feature is disabled, falling back to CPU"
        );
        nsl_kv_cache_init(num_blocks, block_size, num_heads, head_dim, num_layers)
    }
}

/// Allocate a new sequence and return its [`SeqId`].
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_alloc_seq(handle: i64) -> i64 {
    let mgr = unsafe { from_handle(handle) };
    let mut guard = mgr.lock().unwrap();
    guard.alloc_sequence() as i64
}

/// Append a token to a sequence. Returns `(block_id << 32) | offset` on
/// success, or `-1` if the block pool is exhausted.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_append(handle: i64, seq_id: i64) -> i64 {
    let mgr = unsafe { from_handle(handle) };
    let mut guard = mgr.lock().unwrap();
    match guard.append_token(seq_id as u64) {
        Ok((block_id, offset)) => ((block_id as i64) << 32) | (offset as i64),
        Err(e) => {
            crate::nsl_log!(WARN, "nsl", "nsl: kv_cache_append failed: {}", e);
            -1
        }
    }
}

/// Return the K-cache pointer for a given `(seq_id, block_id)`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_k_ptr(handle: i64, seq_id: i64, block_id: i64) -> i64 {
    let mgr = unsafe { from_handle(handle) };
    let guard = mgr.lock().unwrap();
    let (k, _) = guard.get_kv_ptrs(seq_id as u64, block_id as u32);
    k as i64
}

/// Return the V-cache pointer for a given `(seq_id, block_id)`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_v_ptr(handle: i64, seq_id: i64, block_id: i64) -> i64 {
    let mgr = unsafe { from_handle(handle) };
    let guard = mgr.lock().unwrap();
    let (_, v) = guard.get_kv_ptrs(seq_id as u64, block_id as u32);
    v as i64
}

/// Free all blocks for a sequence and remove its page table.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_free_seq(handle: i64, seq_id: i64) {
    let mgr = unsafe { from_handle(handle) };
    let mut guard = mgr.lock().unwrap();
    guard.free_sequence(seq_id as u64);
}

/// Return the number of tokens appended to the given sequence.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_seq_len(handle: i64, seq_id: i64) -> i64 {
    let mgr = unsafe { from_handle(handle) };
    let guard = mgr.lock().unwrap();
    guard.seq_token_count(seq_id as u64) as i64
}

/// Return a raw pointer to the block-ID array for the given sequence.
///
/// # Safety
/// The returned pointer points into the internal `Vec<BlockId>`.  The Mutex
/// guard is released when this function returns, so the pointer is only
/// safe to dereference while no concurrent mutations (append_token,
/// free_sequence) occur.  In single-threaded NSL programs this is always
/// satisfied.  The caller must use [`nsl_kv_cache_seq_num_blocks`] to
/// determine the length, and must NOT store this pointer across calls that
/// mutate the same sequence.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_seq_blocks(handle: i64, seq_id: i64) -> i64 {
    let mgr = unsafe { from_handle(handle) };
    let guard = mgr.lock().unwrap();
    guard.seq_block_ids(seq_id as u64).as_ptr() as i64
}

/// Return the number of physical blocks allocated for the given sequence.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_seq_num_blocks(handle: i64, seq_id: i64) -> i64 {
    let mgr = unsafe { from_handle(handle) };
    let guard = mgr.lock().unwrap();
    guard.seq_block_ids(seq_id as u64).len() as i64
}

/// Return the fraction of blocks currently in use, in `[0.0, 1.0]`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_utilization(handle: i64) -> f64 {
    let mgr = unsafe { from_handle(handle) };
    let guard = mgr.lock().unwrap();
    guard.utilization()
}

/// Destroy a KV-cache manager, freeing all memory.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`nsl_kv_cache_init`] and
/// must not be used after this call.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_kv_cache_destroy(handle: i64) {
    if handle == 0 {
        return;
    }
    // Reconstruct the Box and let it drop, which runs BlockAllocator::drop
    // to free the backing memory pools.
    let _ = unsafe { Box::from_raw(handle as *mut Mutex<KvCacheManager>) };
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: create a small manager with `num_blocks` blocks of size `block_size`.
    fn small_manager(num_blocks: usize, block_size: usize) -> KvCacheManager {
        // num_heads=2, head_dim=4, num_layers=4
        KvCacheManager::new(num_blocks, block_size, 2, 4, 4)
    }

    #[test]
    fn test_alloc_append_free() {
        let mut mgr = small_manager(8, 4);
        assert_eq!(mgr.utilization(), 0.0);

        let seq = mgr.alloc_sequence();

        // Append 6 tokens (block_size=4, so this spans 2 blocks).
        for _ in 0..6 {
            mgr.append_token(seq).expect("append should succeed");
        }
        assert_eq!(mgr.seq_token_count(seq), 6);
        assert!(mgr.utilization() > 0.0, "utilization should be non-zero after appending");

        // Free the sequence.
        mgr.free_sequence(seq);
        assert_eq!(mgr.utilization(), 0.0, "utilization should return to 0 after freeing");
        assert_eq!(mgr.page_tables.len(), 0);
    }

    #[test]
    fn test_multi_sequence() {
        let mut mgr = small_manager(16, 4);

        let seq_a = mgr.alloc_sequence();
        let seq_b = mgr.alloc_sequence();
        assert_eq!(mgr.page_tables.len(), 2);

        // Append different numbers of tokens to each sequence.
        for _ in 0..3 {
            mgr.append_token(seq_a).expect("append to seq_a");
        }
        for _ in 0..7 {
            mgr.append_token(seq_b).expect("append to seq_b");
        }

        assert_eq!(mgr.seq_token_count(seq_a), 3);
        assert_eq!(mgr.seq_token_count(seq_b), 7);

        // Free one; the other should remain unaffected.
        mgr.free_sequence(seq_a);
        assert_eq!(mgr.page_tables.len(), 1);
        assert_eq!(mgr.seq_token_count(seq_b), 7);
    }

    #[test]
    fn test_pool_exhaustion() {
        // 2 blocks of size 2 => 4 tokens max.
        let mut mgr = small_manager(2, 2);
        let seq = mgr.alloc_sequence();

        // Fill all 4 slots across 2 blocks.
        for _ in 0..4 {
            mgr.append_token(seq).expect("append within capacity");
        }

        // Next append should fail — all blocks are allocated.
        let result = mgr.append_token(seq);
        assert!(result.is_err(), "expected Err when pool is exhausted");
        assert_eq!(result.unwrap_err(), "KV-cache out of blocks");
    }

    #[test]
    fn test_kv_ptrs_read_write() {
        let mut mgr = small_manager(4, 4);
        let seq = mgr.alloc_sequence();

        let (block_id, offset) = mgr.append_token(seq).expect("append");
        assert_eq!(offset, 0);

        let (k_ptr, v_ptr) = mgr.get_kv_ptrs(seq, block_id);

        // Write through the raw pointers and verify read-back.
        unsafe {
            k_ptr.write(42.0_f32);
            v_ptr.write(99.5_f32);
            assert!(
                (k_ptr.read() - 42.0).abs() < 1e-6,
                "k_ptr round-trip failed"
            );
            assert!(
                (v_ptr.read() - 99.5).abs() < 1e-6,
                "v_ptr round-trip failed"
            );
        }
    }

    #[test]
    fn test_block_ids_for_sync() {
        // block_size=2 so we need 3 blocks for 5 tokens.
        let mut mgr = small_manager(8, 2);
        let seq = mgr.alloc_sequence();

        for _ in 0..5 {
            mgr.append_token(seq).expect("append");
        }

        let ids = mgr.seq_block_ids(seq);
        assert_eq!(ids.len(), 3, "5 tokens with block_size=2 should span 3 blocks");

        // Block IDs should be distinct.
        let mut sorted = ids.to_vec();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), 3, "all block IDs should be distinct");
    }
}

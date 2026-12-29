//! Fixed-size block pool for paged KV-cache storage.
//!
//! Provides O(1) alloc/free via a free-list over a pre-allocated contiguous pool.
//! Separate K and V pools are allocated once at construction and indexed by BlockId.
//!
//! Supports full-precision (`F32`), half-precision (`Fp16`/`Bf16`), and
//! quantized (`Fp8E4m3`/`Int8`) KV storage. Quantized modes strictly obey
//! `docs/research/CKVQ-errata.md`:
//! - **Post-RoPE quantization** (avoids E1/E2 rotation-induced outlier inflation).
//! - **Per-`(token, kv_head)` immediate f32 scales** stored in parallel
//!   `k_scales`/`v_scales` pools, known the instant a token is written (avoids
//!   E9 streaming page-fill drift AND lets low-norm attention-sink tokens carry
//!   their own small scale per E6).
//! - **Symmetric K/V precision** (`K >= V`, obeying E7).

use std::ffi::c_void;

use crate::paged_kv::BlockId;
use crate::quantize::{e4m3_to_f32, f32_to_e4m3};

/// Element storage format for a paged KV-cache block pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    F32,
    Fp16,
    Bf16,
    Fp8E4m3,
    Int8,
}

impl KvDtype {
    /// Bytes per stored element in the K and V payload pools.
    pub const fn element_bytes(self) -> usize {
        match self {
            KvDtype::F32 => 4,
            KvDtype::Fp16 | KvDtype::Bf16 => 2,
            KvDtype::Fp8E4m3 | KvDtype::Int8 => 1,
        }
    }

    /// True when the pool carries parallel per-`(token, kv_head)` f32 scale pools.
    pub const fn is_quantized(self) -> bool {
        matches!(self, KvDtype::Fp8E4m3 | KvDtype::Int8)
    }

    /// Parse a user-facing KV precision string.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" => Some(KvDtype::F32),
            "fp16" | "uniform_fp16" => Some(KvDtype::Fp16),
            "bf16" | "uniform_bf16" => Some(KvDtype::Bf16),
            "fp8_e4m3" | "fp8" => Some(KvDtype::Fp8E4m3),
            "int8" | "uniform_int8" => Some(KvDtype::Int8),
            _ => None,
        }
    }
}

// ── Pool backend ─────────────────────────────────────────────────────────────

enum PoolBackend {
    Cpu,
    #[cfg(feature = "cuda")]
    Gpu,
}

// ── BlockAllocator ────────────────────────────────────────────────────────────

/// A fixed-size block pool with O(1) alloc/free via free-list.
///
/// Each block holds `num_heads * block_size * head_dim` elements in `dtype`.
/// Two payload pools are maintained (`k_pool`, `v_pool`), plus two parallel
/// per-`(token, kv_head)` `f32` scale pools (`k_scales`, `v_scales`) when
/// `dtype.is_quantized()`.
pub struct BlockAllocator {
    /// Tokens per block.
    pub block_size: usize,
    /// Total number of blocks in the pool.
    pub num_blocks: usize,
    /// Number of KV heads stored per block.
    pub num_heads: usize,
    /// Dimension of each attention head.
    pub head_dim: usize,
    /// Element storage format (`F32`, `Fp16`, `Bf16`, `Fp8E4m3`, `Int8`).
    pub dtype: KvDtype,
    /// Bytes per payload block: `num_heads * block_size * head_dim * dtype.element_bytes()`.
    pub block_stride: usize,
    /// Bytes per scale block: `num_heads * block_size * size_of::<f32>()` (0 if unquantized).
    pub scale_block_stride: usize,
    free_list: Vec<BlockId>,
    refcounts: Vec<u32>,
    k_pool: *mut c_void,
    v_pool: *mut c_void,
    k_scales: *mut c_void,
    v_scales: *mut c_void,
    backend: PoolBackend,
    allocated_count: usize,
}

// SAFETY: BlockAllocator has exclusive ownership of the raw pool pointers.
// No other code holds or shares these pointers, so cross-thread transfer is safe.
unsafe impl Send for BlockAllocator {}

impl BlockAllocator {
    /// Create a new CPU-backed `F32` block allocator (backward-compatible default).
    pub fn new_cpu(num_blocks: usize, block_size: usize, num_heads: usize, head_dim: usize) -> Self {
        Self::new_cpu_with_dtype(num_blocks, block_size, num_heads, head_dim, KvDtype::F32)
    }

    /// Create a new CPU-backed block allocator with explicit [`KvDtype`].
    pub fn new_cpu_with_dtype(
        num_blocks: usize,
        block_size: usize,
        num_heads: usize,
        head_dim: usize,
        dtype: KvDtype,
    ) -> Self {
        let block_stride = num_heads * block_size * head_dim * dtype.element_bytes();
        let scale_block_stride = if dtype.is_quantized() {
            num_heads * block_size * std::mem::size_of::<f32>()
        } else {
            0
        };
        let pool_bytes = num_blocks * block_stride;
        let scale_bytes = num_blocks * scale_block_stride;

        let alloc_cpu = |bytes: usize| -> *mut c_void {
            if bytes > 0 {
                crate::memory::checked_alloc_zeroed(bytes) as *mut c_void
            } else {
                std::ptr::NonNull::<u64>::dangling().as_ptr() as *mut c_void
            }
        };

        let k_pool = alloc_cpu(pool_bytes);
        let v_pool = alloc_cpu(pool_bytes);
        let k_scales = if scale_bytes > 0 {
            alloc_cpu(scale_bytes)
        } else {
            std::ptr::null_mut()
        };
        let v_scales = if scale_bytes > 0 {
            alloc_cpu(scale_bytes)
        } else {
            std::ptr::null_mut()
        };

        // Pre-populate free list in reverse so block 0 is at the top (pop order).
        let free_list = (0..num_blocks as BlockId).rev().collect();

        BlockAllocator {
            block_size,
            num_blocks,
            num_heads,
            head_dim,
            dtype,
            block_stride,
            scale_block_stride,
            free_list,
            refcounts: vec![0; num_blocks],
            k_pool,
            v_pool,
            k_scales,
            v_scales,
            backend: PoolBackend::Cpu,
            allocated_count: 0,
        }
    }

    /// Create a new GPU-backed `F32` block allocator (requires the `cuda` feature).
    #[cfg(feature = "cuda")]
    pub fn new_gpu(num_blocks: usize, block_size: usize, num_heads: usize, head_dim: usize) -> Self {
        Self::new_gpu_with_dtype(num_blocks, block_size, num_heads, head_dim, KvDtype::F32)
    }

    /// Create a new GPU-backed block allocator with explicit [`KvDtype`].
    #[cfg(feature = "cuda")]
    pub fn new_gpu_with_dtype(
        num_blocks: usize,
        block_size: usize,
        num_heads: usize,
        head_dim: usize,
        dtype: KvDtype,
    ) -> Self {
        let block_stride = num_heads * block_size * head_dim * dtype.element_bytes();
        let scale_block_stride = if dtype.is_quantized() {
            num_heads * block_size * std::mem::size_of::<f32>()
        } else {
            0
        };
        let pool_bytes = num_blocks * block_stride;
        let scale_bytes = num_blocks * scale_block_stride;

        let alloc_gpu = |bytes: usize| -> *mut c_void {
            if bytes > 0 {
                crate::cuda::inner::alloc_device(bytes)
            } else {
                std::ptr::null_mut()
            }
        };

        let k_pool = alloc_gpu(pool_bytes);
        let v_pool = alloc_gpu(pool_bytes);
        let k_scales = alloc_gpu(scale_bytes);
        let v_scales = alloc_gpu(scale_bytes);

        let free_list = (0..num_blocks as BlockId).rev().collect();

        BlockAllocator {
            block_size,
            num_blocks,
            num_heads,
            head_dim,
            dtype,
            block_stride,
            scale_block_stride,
            free_list,
            refcounts: vec![0; num_blocks],
            k_pool,
            v_pool,
            k_scales,
            v_scales,
            backend: PoolBackend::Gpu,
            allocated_count: 0,
        }
    }

    // ── Allocation ────────────────────────────────────────────────────────────

    /// Allocate one block from the pool.  Returns `None` when the pool is full.
    pub fn alloc(&mut self) -> Option<BlockId> {
        let id = self.free_list.pop()?;
        self.allocated_count += 1;
        self.refcounts[id as usize] = 1;
        Some(id)
    }

    /// Return a block to the free list, respecting refcounts.
    pub fn free(&mut self, id: BlockId) {
        debug_assert!((id as usize) < self.num_blocks, "BlockId out of range");
        let idx = id as usize;
        if self.refcounts[idx] == 0 {
            return;
        }
        if self.refcounts[idx] > 1 {
            self.refcounts[idx] -= 1;
            return;
        }
        debug_assert!(
            self.allocated_count > 0,
            "free() called but allocated_count is 0"
        );
        self.refcounts[idx] = 0;
        self.free_list.push(id);
        self.allocated_count -= 1;
    }

    // ── Pointer accessors ─────────────────────────────────────────────────────

    /// Raw byte pointer to the beginning of the K payload for block `id`.
    ///
    /// # Safety
    /// `id` must be a valid block id `< self.num_blocks`.
    pub unsafe fn k_block_raw_ptr(&self, id: BlockId) -> *mut u8 {
        let offset = id as usize * self.block_stride;
        unsafe { (self.k_pool as *mut u8).add(offset) }
    }

    /// Raw byte pointer to the beginning of the V payload for block `id`.
    ///
    /// # Safety
    /// `id` must be a valid block id `< self.num_blocks`.
    pub unsafe fn v_block_raw_ptr(&self, id: BlockId) -> *mut u8 {
        let offset = id as usize * self.block_stride;
        unsafe { (self.v_pool as *mut u8).add(offset) }
    }

    /// Raw `f32` pointer to the beginning of the K data for block `id`.
    ///
    /// # Safety
    /// `id` must be a currently-allocated block id from this allocator.
    pub unsafe fn k_block_ptr(&self, id: BlockId) -> *mut f32 {
        unsafe { self.k_block_raw_ptr(id) as *mut f32 }
    }

    /// Raw `f32` pointer to the beginning of the V data for block `id`.
    ///
    /// # Safety
    /// `id` must be a currently-allocated block id from this allocator.
    pub unsafe fn v_block_ptr(&self, id: BlockId) -> *mut f32 {
        unsafe { self.v_block_raw_ptr(id) as *mut f32 }
    }

    /// Raw `f32` pointer to the per-`(token, kv_head)` K scale block (null if unquantized).
    ///
    /// # Safety
    /// `id` must be `< self.num_blocks`.
    pub unsafe fn k_scale_block_ptr(&self, id: BlockId) -> *mut f32 {
        if self.k_scales.is_null() || self.scale_block_stride == 0 {
            return std::ptr::null_mut();
        }
        let offset = id as usize * self.scale_block_stride;
        unsafe { (self.k_scales as *mut u8).add(offset) as *mut f32 }
    }

    /// Raw `f32` pointer to the per-`(token, kv_head)` V scale block (null if unquantized).
    ///
    /// # Safety
    /// `id` must be `< self.num_blocks`.
    pub unsafe fn v_scale_block_ptr(&self, id: BlockId) -> *mut f32 {
        if self.v_scales.is_null() || self.scale_block_stride == 0 {
            return std::ptr::null_mut();
        }
        let offset = id as usize * self.scale_block_stride;
        unsafe { (self.v_scales as *mut u8).add(offset) as *mut f32 }
    }

    // ── Host post-RoPE KV quantize/dequantize slot I/O ───────────────────────

    /// Write one post-RoPE token's K and V vectors (`[num_heads * head_dim]` each)
    /// into `(block_id, slot_in_block)` on a CPU pool, applying per-`(token, kv_head)`
    /// quantization when `dtype` is `Fp8E4m3` or `Int8`.
    pub fn write_kv_token_cpu(
        &mut self,
        block_id: BlockId,
        slot_in_block: usize,
        k_f32: &[f32],
        v_f32: &[f32],
    ) {
        debug_assert!(matches!(self.backend, PoolBackend::Cpu));
        let expected = self.num_heads * self.head_dim;
        assert_eq!(k_f32.len(), expected, "k_f32 length mismatch");
        assert_eq!(v_f32.len(), expected, "v_f32 length mismatch");
        assert!(slot_in_block < self.block_size, "slot_in_block out of bounds");

        unsafe {
            let k_base = self.k_block_raw_ptr(block_id);
            let v_base = self.v_block_raw_ptr(block_id);
            let ks_base = self.k_scale_block_ptr(block_id);
            let vs_base = self.v_scale_block_ptr(block_id);

            for h in 0..self.num_heads {
                let head_src_off = h * self.head_dim;
                let k_slice = &k_f32[head_src_off..head_src_off + self.head_dim];
                let v_slice = &v_f32[head_src_off..head_src_off + self.head_dim];
                let slot_idx = h * self.block_size + slot_in_block;
                let elem_off = slot_idx * self.head_dim;

                match self.dtype {
                    KvDtype::F32 => {
                        let kd = (k_base as *mut f32).add(elem_off);
                        let vd = (v_base as *mut f32).add(elem_off);
                        std::ptr::copy_nonoverlapping(k_slice.as_ptr(), kd, self.head_dim);
                        std::ptr::copy_nonoverlapping(v_slice.as_ptr(), vd, self.head_dim);
                    }
                    KvDtype::Fp16 => {
                        let kd = (k_base as *mut u16).add(elem_off);
                        let vd = (v_base as *mut u16).add(elem_off);
                        for d in 0..self.head_dim {
                            *kd.add(d) = crate::tensor::f32_to_f16_bits(k_slice[d]);
                            *vd.add(d) = crate::tensor::f32_to_f16_bits(v_slice[d]);
                        }
                    }
                    KvDtype::Bf16 => {
                        let kd = (k_base as *mut u16).add(elem_off);
                        let vd = (v_base as *mut u16).add(elem_off);
                        for d in 0..self.head_dim {
                            *kd.add(d) = crate::tensor::f32_to_bf16_bits(k_slice[d]);
                            *vd.add(d) = crate::tensor::f32_to_bf16_bits(v_slice[d]);
                        }
                    }
                    KvDtype::Fp8E4m3 => {
                        let k_amax = k_slice.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                        let v_amax = v_slice.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                        let k_scale = if k_amax > 1e-12 { k_amax / 448.0 } else { 1.0 };
                        let v_scale = if v_amax > 1e-12 { v_amax / 448.0 } else { 1.0 };
                        *ks_base.add(slot_idx) = k_scale;
                        *vs_base.add(slot_idx) = v_scale;
                        let kd = k_base.add(elem_off);
                        let vd = v_base.add(elem_off);
                        let inv_k = 1.0 / k_scale;
                        let inv_v = 1.0 / v_scale;
                        for d in 0..self.head_dim {
                            *kd.add(d) = f32_to_e4m3(k_slice[d] * inv_k);
                            *vd.add(d) = f32_to_e4m3(v_slice[d] * inv_v);
                        }
                    }
                    KvDtype::Int8 => {
                        let k_amax = k_slice.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                        let v_amax = v_slice.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                        let k_scale = if k_amax > 1e-12 { k_amax / 127.0 } else { 1.0 };
                        let v_scale = if v_amax > 1e-12 { v_amax / 127.0 } else { 1.0 };
                        *ks_base.add(slot_idx) = k_scale;
                        *vs_base.add(slot_idx) = v_scale;
                        let kd = (k_base as *mut i8).add(elem_off);
                        let vd = (v_base as *mut i8).add(elem_off);
                        let inv_k = 1.0 / k_scale;
                        let inv_v = 1.0 / v_scale;
                        for d in 0..self.head_dim {
                            *kd.add(d) = (k_slice[d] * inv_k).round().clamp(-127.0, 127.0) as i8;
                            *vd.add(d) = (v_slice[d] * inv_v).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
            }
        }
    }

    /// Read and dequantize one token's K and V vectors (`[num_heads * head_dim]` each)
    /// from `(block_id, slot_in_block)` on a CPU pool into `k_out` / `v_out`.
    pub fn read_kv_token_cpu(
        &self,
        block_id: BlockId,
        slot_in_block: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) {
        debug_assert!(matches!(self.backend, PoolBackend::Cpu));
        let expected = self.num_heads * self.head_dim;
        assert_eq!(k_out.len(), expected, "k_out length mismatch");
        assert_eq!(v_out.len(), expected, "v_out length mismatch");
        assert!(slot_in_block < self.block_size, "slot_in_block out of bounds");

        unsafe {
            let k_base = self.k_block_raw_ptr(block_id);
            let v_base = self.v_block_raw_ptr(block_id);
            let ks_base = self.k_scale_block_ptr(block_id);
            let vs_base = self.v_scale_block_ptr(block_id);

            for h in 0..self.num_heads {
                let head_dst_off = h * self.head_dim;
                let k_dst = &mut k_out[head_dst_off..head_dst_off + self.head_dim];
                let v_dst = &mut v_out[head_dst_off..head_dst_off + self.head_dim];
                let slot_idx = h * self.block_size + slot_in_block;
                let elem_off = slot_idx * self.head_dim;

                match self.dtype {
                    KvDtype::F32 => {
                        let ks = (k_base as *const f32).add(elem_off);
                        let vs = (v_base as *const f32).add(elem_off);
                        std::ptr::copy_nonoverlapping(ks, k_dst.as_mut_ptr(), self.head_dim);
                        std::ptr::copy_nonoverlapping(vs, v_dst.as_mut_ptr(), self.head_dim);
                    }
                    KvDtype::Fp16 => {
                        let ks = (k_base as *const u16).add(elem_off);
                        let vs = (v_base as *const u16).add(elem_off);
                        for d in 0..self.head_dim {
                            k_dst[d] = crate::tensor::f16_bits_to_f32(*ks.add(d));
                            v_dst[d] = crate::tensor::f16_bits_to_f32(*vs.add(d));
                        }
                    }
                    KvDtype::Bf16 => {
                        let ks = (k_base as *const u16).add(elem_off);
                        let vs = (v_base as *const u16).add(elem_off);
                        for d in 0..self.head_dim {
                            k_dst[d] = crate::tensor::bf16_bits_to_f32(*ks.add(d));
                            v_dst[d] = crate::tensor::bf16_bits_to_f32(*vs.add(d));
                        }
                    }
                    KvDtype::Fp8E4m3 => {
                        let k_scale = *ks_base.add(slot_idx);
                        let v_scale = *vs_base.add(slot_idx);
                        let ks = k_base.add(elem_off);
                        let vs = v_base.add(elem_off);
                        for d in 0..self.head_dim {
                            k_dst[d] = e4m3_to_f32(*ks.add(d)) * k_scale;
                            v_dst[d] = e4m3_to_f32(*vs.add(d)) * v_scale;
                        }
                    }
                    KvDtype::Int8 => {
                        let k_scale = *ks_base.add(slot_idx);
                        let v_scale = *vs_base.add(slot_idx);
                        let ks = (k_base as *const i8).add(elem_off);
                        let vs = (v_base as *const i8).add(elem_off);
                        for d in 0..self.head_dim {
                            k_dst[d] = (*ks.add(d) as f32) * k_scale;
                            v_dst[d] = (*vs.add(d) as f32) * v_scale;
                        }
                    }
                }
            }
        }
    }

    // ── Statistics ────────────────────────────────────────────────────────────

    /// Total memory footprint (K + V payloads + scale pools) in bytes.
    pub fn total_pool_bytes(&self) -> usize {
        2 * self.num_blocks * (self.block_stride + self.scale_block_stride)
    }

    /// Number of currently-allocated blocks.
    pub fn allocated(&self) -> usize {
        self.allocated_count
    }

    /// Number of free blocks remaining in the pool.
    pub fn available(&self) -> usize {
        self.num_blocks - self.allocated_count
    }

    /// Fraction of blocks in use, in `[0.0, 1.0]`.
    pub fn utilization(&self) -> f64 {
        if self.num_blocks == 0 {
            return 0.0;
        }
        self.allocated_count as f64 / self.num_blocks as f64
    }
}

impl Drop for BlockAllocator {
    fn drop(&mut self) {
        let pool_bytes = self.num_blocks * self.block_stride;
        let scale_bytes = self.num_blocks * self.scale_block_stride;
        match self.backend {
            PoolBackend::Cpu => {
                unsafe {
                    if pool_bytes > 0 {
                        crate::memory::checked_free(self.k_pool as *mut u8, pool_bytes);
                        crate::memory::checked_free(self.v_pool as *mut u8, pool_bytes);
                    }
                    if scale_bytes > 0 {
                        if !self.k_scales.is_null() {
                            crate::memory::checked_free(self.k_scales as *mut u8, scale_bytes);
                        }
                        if !self.v_scales.is_null() {
                            crate::memory::checked_free(self.v_scales as *mut u8, scale_bytes);
                        }
                    }
                }
            }
            #[cfg(feature = "cuda")]
            PoolBackend::Gpu => {
                if pool_bytes > 0 {
                    crate::cuda::inner::free_device(self.k_pool);
                    crate::cuda::inner::free_device(self.v_pool);
                }
                if scale_bytes > 0 {
                    if !self.k_scales.is_null() {
                        crate::cuda::inner::free_device(self.k_scales);
                    }
                    if !self.v_scales.is_null() {
                        crate::cuda::inner::free_device(self.v_scales);
                    }
                }
            }
        }
    }
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn small_alloc() -> BlockAllocator {
        BlockAllocator::new_cpu(4, 2, 2, 4)
    }

    #[test]
    fn test_alloc_free_cycle() {
        let mut ba = small_alloc();
        let id0 = ba.alloc().expect("first alloc should succeed");
        let id1 = ba.alloc().expect("second alloc should succeed");
        ba.free(id0);
        let id2 = ba.alloc().expect("re-alloc should succeed");
        assert_eq!(id2, id0, "re-alloc should return the freed block");
        assert_ne!(id1, id2);
    }

    #[test]
    fn test_pool_exhaustion() {
        let mut ba = BlockAllocator::new_cpu(2, 1, 1, 1);
        assert!(ba.alloc().is_some());
        assert!(ba.alloc().is_some());
        assert!(ba.alloc().is_none(), "pool should be exhausted after 2 allocs");
    }

    #[test]
    fn test_block_pointers_distinct() {
        let ba = small_alloc();
        let k0 = unsafe { ba.k_block_ptr(0) };
        let k1 = unsafe { ba.k_block_ptr(1) };
        let v0 = unsafe { ba.v_block_ptr(0) };
        assert_ne!(k0, k1, "k[0] and k[1] must be distinct");
        assert_ne!(k0, v0, "k[0] and v[0] must be distinct (different pools)");
    }

    #[test]
    fn test_utilization_tracking() {
        let mut ba = BlockAllocator::new_cpu(4, 2, 1, 4);
        assert_eq!(ba.allocated(), 0);
        assert_eq!(ba.available(), 4);
        assert!((ba.utilization() - 0.0).abs() < 1e-9);

        let b0 = ba.alloc().unwrap();
        let b1 = ba.alloc().unwrap();
        assert_eq!(ba.allocated(), 2);
        assert_eq!(ba.available(), 2);
        assert!((ba.utilization() - 0.5).abs() < 1e-9);

        ba.free(b0);
        ba.free(b1);
        assert_eq!(ba.allocated(), 0);
        assert_eq!(ba.available(), 4);
    }

    #[test]
    fn test_quantized_kv_memory_savings_and_post_rope_roundtrip() {
        let blocks = 8;
        let block_size = 16;
        let num_heads = 4;
        let head_dim = 64;

        let fp16 = BlockAllocator::new_cpu_with_dtype(blocks, block_size, num_heads, head_dim, KvDtype::Fp16);
        let mut fp8 = BlockAllocator::new_cpu_with_dtype(blocks, block_size, num_heads, head_dim, KvDtype::Fp8E4m3);
        let mut int8 = BlockAllocator::new_cpu_with_dtype(blocks, block_size, num_heads, head_dim, KvDtype::Int8);

        // Exact payload savings: 2x smaller than FP16 (1 B/elem vs 2 B/elem).
        assert_eq!(fp8.block_stride * 2, fp16.block_stride);
        assert_eq!(int8.block_stride * 2, fp16.block_stride);
        // Including per-(token, head) f32 scale pools: 4 B / 64 B = 6.25% overhead -> ~1.88x total savings vs FP16!
        assert!(
            fp8.total_pool_bytes() * 100 < fp16.total_pool_bytes() * 55,
            "FP8 KV total ({}) should be <55% of FP16 ({})",
            fp8.total_pool_bytes(),
            fp16.total_pool_bytes()
        );

        let b_fp8 = fp8.alloc().unwrap();
        let b_int8 = int8.alloc().unwrap();

        // Slot 0 = low-norm attention-sink token (~0.005, CKVQ-errata E6)
        // Slot 1 = high-magnitude normal token (~8.0)
        // Per-(token, head) scales guarantee slot 0 is NOT crushed by slot 1 (E9)!
        let n = num_heads * head_dim;
        let k_sink: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.23).sin()) * 0.005).collect();
        let v_sink: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.17).cos()) * 0.004).collect();
        let k_big: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.19).sin()) * 8.0).collect();
        let v_big: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.11).cos()) * 6.0).collect();

        fp8.write_kv_token_cpu(b_fp8, 0, &k_sink, &v_sink);
        fp8.write_kv_token_cpu(b_fp8, 1, &k_big, &v_big);
        int8.write_kv_token_cpu(b_int8, 0, &k_sink, &v_sink);
        int8.write_kv_token_cpu(b_int8, 1, &k_big, &v_big);

        let mut k_out = vec![0.0_f32; n];
        let mut v_out = vec![0.0_f32; n];

        // Check low-norm sink token accuracy: relative error stays tiny (<8% FP8, <1% INT8)!
        fp8.read_kv_token_cpu(b_fp8, 0, &mut k_out, &mut v_out);
        for (g, w) in k_out.iter().zip(&k_sink) {
            assert!((g - w).abs() < 4e-4, "FP8 sink K drift: got={g} want={w}");
        }
        int8.read_kv_token_cpu(b_int8, 0, &mut k_out, &mut v_out);
        for (g, w) in k_out.iter().zip(&k_sink) {
            assert!((g - w).abs() < 5e-5, "INT8 sink K drift: got={g} want={w}");
        }

        // Check normal large token accuracy
        fp8.read_kv_token_cpu(b_fp8, 1, &mut k_out, &mut v_out);
        for (g, w) in v_out.iter().zip(&v_big) {
            assert!((g - w).abs() < 0.45, "FP8 big V drift: got={g} want={w}");
        }
        int8.read_kv_token_cpu(b_int8, 1, &mut k_out, &mut v_out);
        for (g, w) in v_out.iter().zip(&v_big) {
            assert!((g - w).abs() < 0.06, "INT8 big V drift: got={g} want={w}");
        }
    }
}

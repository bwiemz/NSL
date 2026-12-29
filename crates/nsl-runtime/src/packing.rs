//! Sequence packing: continuous stream chunking with block-diagonal attention masks.
//!
//! Packs a flat token stream into fixed-size batches, building causal
//! block-diagonal attention masks that respect document boundaries (EOS tokens).

use std::ffi::c_void;

use crate::cpu::{create_tensor_with_shape_rs_dtype};
use crate::dict::{nsl_dict_new, nsl_dict_set_str};
use crate::string::nsl_str_from_rust;
use crate::tensor::{DTYPE_I32, DTYPE_U16_SEGMENT, DTYPE_U16_TOKEN, NslTensor};

/// Number of document starts the `doc_starts` table records per packed row.
///
/// The `doc_starts` tensor emitted alongside `segment_ids` is padded to
/// `[MAX_NUM_DOCS + 1]` per row with sentinel `-1` for unused slots, the
/// constant-size layout the CSHA kernels' position-reset load expects.
///
/// This is the size of that table and nothing else. It is NOT a limit on
/// how many documents a row may hold: a row with more records the first
/// `MAX_NUM_DOCS + 1` starts and leaves the rest out. `segment_ids` and
/// `position_ids`, which the working packed-attention route reads, cover
/// every document. No program reads the table from a loader today (the
/// route that would hand it to a kernel is refused at compile time), and a
/// RoPE model would not need it in any case.
///
/// **Source of truth:** `crates/nsl-codegen/src/pca_rope.rs::MAX_NUM_DOCS`
/// (declared there as `u32 = 256`). `nsl-runtime` cannot depend on
/// `nsl-codegen` directly (would introduce a circular crate dependency),
/// so the bound is duplicated here as `usize`. The two declarations MUST
/// agree numerically.
pub const MAX_NUM_DOCS: usize = 256;

/// A packed batch of token sequences with attention mask.
pub struct PackedBatch {
    pub input_ids:   Vec<i64>,
    pub labels:      Vec<i64>,
    /// Dense block-diagonal causal mask, `[batch, seq, seq]` flat.
    ///
    /// OPT-IN as of the segment-metadata campaign item: EMPTY unless
    /// `pack_batch` was called with `emit_attention_mask=true` (DataLoader
    /// config key of the same name). The fused packed-attention path and
    /// the decomposed fallback both key off `segment_ids` now (the
    /// fallback derives this same mask on demand via
    /// `nsl_packed_mask_from_segment_ids`); only Stage-B `forward_masked`
    /// consumers still need the dense tensor.
    pub mask:        Vec<f32>,
    pub segment_ids: Vec<u16>,   // spec §3.5 — new, additive
    /// PCA §4.3 RoPE position-reset table, sibling to `segment_ids`.
    ///
    /// **Per-row layout** (spec v3, commit `2b8df4e6`): flat length
    /// `batch_size * (MAX_NUM_DOCS + 1)`, indexed as
    /// `doc_starts[r * 257 + k]` = start position of document `k` in batch
    /// row `r`, **relative to that row's local position 0** (not the flat
    /// batch_size * seq_len stream). Each row's 257-element subtable is
    /// independently accumulated during the EOS scan; unused slots are
    /// sentinel `-1`. A row with more than `MAX_NUM_DOCS + 1` documents
    /// records only the first `MAX_NUM_DOCS + 1` starts.
    ///
    /// The per-row shape is load-bearing for `batch_size > 1`: Tier A's
    /// `segment_ids` resets to 0 per batch row, so the kernel must index
    /// `doc_starts[batch_idx * 257 + segment_ids[idx]]` (handled in T6
    /// CTA prologue). A flat single-table layout would collapse all rows'
    /// document boundaries into row 0's positions.
    pub doc_starts:  Vec<i32>,
    /// Per-token position WITHIN its document (deferral-closure
    /// 2026-07-14): `position_ids[b*seq_len + i] = i - doc_start(i)`,
    /// resetting to 0 at every document boundary. Sibling to
    /// `segment_ids`; consumed by `RotaryEmbedding.forward_with_positions`
    /// so packed pretraining applies RoPE with per-document positions
    /// instead of positions that run continuously across the packed row.
    pub position_ids: Vec<i32>,
    pub batch_size:  usize,
    pub seq_len:     usize,
}

/// Pack one batch from a continuous token stream.
///
/// Reads `batch_size * seq_len` tokens starting at `*cursor` and builds
/// shifted labels (with -100 at EOS and final positions) plus segment /
/// position / doc-start metadata. The dense block-diagonal causal
/// attention mask (`batch_size * seq_len * seq_len` f32 — the O(s²) cost)
/// is built ONLY when `emit_attention_mask` is true; the packed-attention
/// consumers key off `segment_ids`, and the decomposed fallback derives
/// the mask on demand (`nsl_packed_mask_from_segment_ids`).
///
/// Returns `None` when not enough tokens remain (epoch end).
// Safety: caller must ensure `data` points to a valid array of at least `data_len` elements.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
fn read_flat_value(data: *const c_void, dtype: u16, index: usize) -> i64 {
    match dtype {
        DTYPE_U16_TOKEN => unsafe { *(data as *const u16).add(index) as i64 },
        1 => unsafe { *(data as *const f32).add(index) as i64 },
        0 => unsafe { *(data as *const f64).add(index) as i64 },
        _ => crate::fatal::unsupported_dtype("read_flat_value()", dtype),
    }
}

/// Pack one batch whose rows are the `seq_len`-token windows starting at
/// `row_starts` (token offsets into the stream, in batch-row order).
///
/// This does not assume that the rows of a batch are
/// adjacent in the stream: a shuffling loader gathers windows from all
/// over the corpus. Every per-row quantity (segment ids, positions, labels,
/// document starts) is computed from that row's tokens alone, so a row
/// packs the same wherever its neighbours come from.
///
/// Returns `None` when any row would run past the end of the stream.
pub fn pack_rows(
    data: *const c_void,
    data_len: usize,
    data_dtype: u16,
    row_starts: &[usize],
    seq_len: usize,
    eos_token: i64,
    emit_attention_mask: bool,
) -> Option<PackedBatch> {
    let batch_size = row_starts.len();
    let total = batch_size * seq_len;
    if row_starts.iter().any(|&start| start + seq_len > data_len) {
        return None;
    }

    // Read tokens from stream, row by row
    let mut input_ids = Vec::with_capacity(total);
    for &start in row_starts {
        for i in 0..seq_len {
            input_ids.push(read_flat_value(data, data_dtype, start + i));
        }
    }

    // Build labels (and, opt-in, the dense mask) per sequence in the batch
    let mut labels = vec![0i64; total];
    let mut mask = if emit_attention_mask {
        vec![-1e9f32; batch_size * seq_len * seq_len]
    } else {
        Vec::new()
    };
    let mut segment_ids: Vec<u16> = Vec::with_capacity(total);
    let mut position_ids: Vec<i32> = Vec::with_capacity(total);

    // PCA §4.3 RoPE position-reset accumulator (spec v3, per-row layout).
    //
    // Flat shape `batch_size * (MAX_NUM_DOCS + 1)`, indexed as
    // `doc_starts[r * (MAX_NUM_DOCS+1) + k]` = start of document k in row r,
    // *relative to row r's local position 0*. Each row's 257-element
    // subtable is accumulated independently with its own cursor; sentinel
    // `-1` for unused slots so the kernel emits a constant-size SMEM load.
    //
    // Why per-row: Tier A's `segment_ids` resets to 0 at the start of each
    // batch row, so kernel indexing `doc_starts[batch_idx * 257 +
    // segment_ids[idx]]` requires each row to carry its own boundaries
    // expressed in row-local coordinates.
    let row_stride = MAX_NUM_DOCS + 1;
    let mut doc_starts = vec![-1i32; batch_size * row_stride];

    for b in 0..batch_size {
        let offset = b * seq_len;
        let row_base = b * row_stride;

        // Each new batch row opens doc 0 at local position 0; per-row cursor
        // resets here so row r's subtable accumulates independently of row r-1.
        doc_starts[row_base] = 0;
        let mut current_row_doc_idx: usize = 1;

        // Labels: shifted by 1 within each sequence
        if seq_len > 0 {
            for i in 0..seq_len - 1 {
                labels[offset + i] = input_ids[offset + i + 1];
            }
            // Last position always gets -100
            labels[offset + seq_len - 1] = -100;
        }

        // Set -100 at EOS positions in labels
        for i in 0..seq_len {
            if input_ids[offset + i] == eos_token {
                labels[offset + i] = -100;
            }
        }

        // Assign doc_ids by scanning for EOS tokens
        let mut doc_ids = vec![0u32; seq_len];
        let mut current_doc: u32 = 0;
        let mut current_doc_start: usize = 0;
        for i in 0..seq_len {
            if i > 0 && input_ids[offset + i - 1] == eos_token {
                current_doc += 1;
                current_doc_start = i;
                // Segment ids are 16-bit. A row cannot hold more documents
                // than it has tokens, so this is reachable only for a row
                // longer than 65536 tokens made of one-token documents; the
                // narrowing below would otherwise wrap and merge documents.
                assert!(
                    current_doc <= u32::from(u16::MAX),
                    "packed row {b} holds more than 65536 documents: the separator \
                     token {eos_token} occurs that often in one row of {seq_len} tokens, \
                     and segment ids are 16-bit. Check that `pack_separator` is the \
                     tokenizer's end-of-document id and not a token that appears in \
                     ordinary text."
                );
                // Row-local start of the document that begins here, while
                // the table has slots (see `MAX_NUM_DOCS`: the table's
                // size, not a limit on documents per row).
                if current_row_doc_idx <= MAX_NUM_DOCS {
                    doc_starts[row_base + current_row_doc_idx] = i as i32;
                }
                current_row_doc_idx += 1;
            }
            doc_ids[i] = current_doc;
            // Per-document RoPE position: index within the current doc.
            position_ids.push((i - current_doc_start) as i32);
        }

        // PCA Tier A (spec §3.5): emit per-position segment IDs alongside
        // the dense mask. Reuses the doc_ids computed above to preserve
        // byte-identity with the dense-mask baseline. The 16-bit ceiling
        // is asserted where a document starts, above.
        for d in doc_ids.iter() {
            segment_ids.push(*d as u16);
        }

        // Build block-diagonal causal mask for this sequence (opt-in)
        // mask[b][i][j] = 0.0 if doc_id[i] == doc_id[j] AND j <= i (same doc, causal)
        if emit_attention_mask {
            let mask_offset = b * seq_len * seq_len;
            for i in 0..seq_len {
                for j in 0..seq_len {
                    if doc_ids[i] == doc_ids[j] && j <= i {
                        mask[mask_offset + i * seq_len + j] = 0.0;
                    }
                }
            }
        }
    }

    // NOTE: doc_starts is now [batch_size, MAX_NUM_DOCS+1] flat (spec v3).
    // Each row's 257-element subtable stores ROW-LOCAL doc start positions
    // (relative to that row's local position 0, in [0, seq_len)), so kernel
    // indexing `doc_starts[batch_idx * 257 + segment_ids[idx]]` aligns with
    // Tier A's segment_ids that reset per batch row. The offline builder
    // `build_segment_ids_and_doc_starts` still uses flat-sequence semantics
    // for the single-row case it serves (see its docstring).
    Some(PackedBatch {
        input_ids,
        labels,
        mask,
        segment_ids,
        doc_starts,
        position_ids,
        batch_size,
        seq_len,
    })
}

/// Construct segment_ids + doc_starts tensors for a packed batch with the
/// given per-document lengths.
///
/// **Single-row scope** (spec v3): this builder is the offline T2 path that
/// pre-computes per-doc lengths and emits the *flat single-row* layout
/// `doc_starts: [MAX_NUM_DOCS + 1]` with absolute positions. It is intended
/// for `batch_size == 1` callers that need to construct test fixtures or
/// drive a single-row consumer. The streaming `pack_batch` is the
/// multi-batch source of truth and emits per-row `[batch_size,
/// MAX_NUM_DOCS+1]` layout — do not mix outputs across the two paths.
///
/// Returns `(segment_ids, doc_starts)` where:
/// - `segment_ids` has length `doc_lengths.iter().sum()` (the packed length)
///   and contains the segment ID (`0..doc_lengths.len()`) for each position.
/// - `doc_starts` has fixed length `MAX_NUM_DOCS + 1 = 257` with valid
///   prefix-sum entries for slots `0..=doc_lengths.len()` and sentinel `-1`
///   for unused slots. The fixed length lets the GPU kernel emit a
///   constant-size SMEM load.
///
/// # Panics
///
/// Panics if `doc_lengths.len() > MAX_NUM_DOCS` (256). The panic message
/// starts with `"num_docs"` so callers can match it via
/// `#[should_panic(expected = "num_docs")]`.
pub fn build_segment_ids_and_doc_starts(doc_lengths: &[u32]) -> (Vec<u16>, Vec<i32>) {
    assert!(
        doc_lengths.len() <= MAX_NUM_DOCS,
        "num_docs {} > MAX_NUM_DOCS {}",
        doc_lengths.len(),
        MAX_NUM_DOCS
    );
    let total: u32 = doc_lengths.iter().sum();
    let mut segment_ids: Vec<u16> = Vec::with_capacity(total as usize);
    let mut doc_starts = vec![-1i32; MAX_NUM_DOCS + 1];
    let mut cursor: u32 = 0;
    doc_starts[0] = 0;
    for (k, &len) in doc_lengths.iter().enumerate() {
        for _ in 0..len {
            segment_ids.push(k as u16);
        }
        cursor += len;
        doc_starts[k + 1] = cursor as i32;
    }
    (segment_ids, doc_starts)
}

/// Allocate a host batch tensor (`device == 0`), using CUDA page-locked
/// (`cuMemAllocHost_v2`) memory when `pin_memory == true` and a CUDA context
/// is already initialized. Falls back cleanly to normal pageable host memory
/// when CUDA is inactive, compiled out, or `try_alloc_pinned` declines.
///
/// Pinned allocations are tracked in `PINNED_HOST_SET` and released via
/// `cuMemFreeHost` by `tensor::free_host_tensor_data` (`is_pinned` branch)
/// when `nsl_tensor_free` / `nsl_dict_free_tensor_values` tears down the batch.
pub(crate) fn create_host_batch_tensor(shape: &[i64], dtype: u16, pin_memory: bool) -> i64 {
    #[cfg(feature = "cuda")]
    if pin_memory && crate::cuda::inner::context_initialized() {
        let ndim = shape.len() as i64;
        let mut total: i64 = 1;
        for &s in shape {
            total *= s;
        }
        let elem_size = match dtype {
            1 => std::mem::size_of::<f32>(),
            DTYPE_I32 => std::mem::size_of::<i32>(),
            crate::tensor::DTYPE_FP16 | crate::tensor::DTYPE_BF16 => std::mem::size_of::<u16>(),
            _ => std::mem::size_of::<f64>(),
        };
        let byte_len = (total as usize) * elem_size;
        if byte_len > 0
            && let Some(pinned_ptr) = crate::cuda::inner::try_alloc_pinned(byte_len)
        {
            // SAFETY: `pinned_ptr` is a freshly allocated `byte_len`-byte host
            // buffer registered in `PINNED_HOST_SET`.
            unsafe { std::ptr::write_bytes(pinned_ptr as *mut u8, 0, byte_len) };
            let shape_ptr =
                crate::memory::checked_alloc(std::mem::size_of_val(shape)) as *mut i64;
            for (i, &s) in shape.iter().enumerate() {
                unsafe { *shape_ptr.add(i) = s };
            }
            let strides = NslTensor::compute_strides(shape_ptr, ndim);
            let tensor = Box::new(NslTensor::new(
                pinned_ptr, shape_ptr, strides, ndim, total, 0, dtype, 1, 0,
            ));
            return NslTensor::publish(tensor);
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = pin_memory;

    create_tensor_with_shape_rs_dtype(shape, dtype)
}

/// Convert a `PackedBatch` into an NslDict with keys:
/// - `"input_ids"`: tensor of shape `[B, S]`
/// - `"labels"`: tensor of shape `[B, S]`
/// - `"segment_ids"` / `"doc_starts"` / `"position_ids"`: packing metadata
/// - `"attention_mask"`: tensor of shape `[B, S, S]` — ONLY when the batch
///   was packed with `emit_attention_mask=true` (Stage-B `forward_masked`
///   consumers); the packed-attention path keys off `segment_ids`.
///
/// NOTE: Only packed batches (opt-in) include attention_mask. Standard
/// (non-packed) batches omit it — the model's GQA layer generates
/// causal_mask(seq_len) internally.
pub fn packed_batch_to_dict(batch: &PackedBatch) -> i64 {
    packed_batch_to_dict_pinned(batch, false)
}

/// Convert a `PackedBatch` into an `NslDict`, optionally allocating the host
/// batch tensors (`input_ids`, `labels`, `segment_ids`, `position_ids`,
/// `doc_starts`, and optional `attention_mask`) in CUDA pinned host memory
/// when `pin_memory` is true and CUDA is initialized.
pub(crate) fn packed_batch_to_dict_pinned(batch: &PackedBatch, pin_memory: bool) -> i64 {
    let b = batch.batch_size as i64;
    let s = batch.seq_len as i64;

    // input_ids [B, S] — DTYPE_I32, matching the non-packed
    // `build_simple_batch`: token ids are integers, the cast to float is
    // deferred to the embedding-lookup boundary (`read_index` has an i32
    // arm), and the fused-CE label path converts i32 directly. The packed
    // path shipped f32 ids until item 15 closed the last float token-ID
    // surface in the training path (f32 was lossless — ids < 2^24 — but a
    // float carrier for ids is exactly what that item retires).
    let ids_ptr = create_host_batch_tensor(&[b, s], DTYPE_I32, pin_memory);
    let ids_tensor = NslTensor::from_ptr(ids_ptr);
    let ids_data = ids_tensor.data as *mut i32;
    for (i, &v) in batch.input_ids.iter().enumerate() {
        unsafe { *ids_data.add(i) = v as i32 };
    }

    // labels [B, S] — DTYPE_I32 like input_ids; -100 sentinels included.
    let lbl_ptr = create_host_batch_tensor(&[b, s], DTYPE_I32, pin_memory);
    let lbl_tensor = NslTensor::from_ptr(lbl_ptr);
    let lbl_data = lbl_tensor.data as *mut i32;
    for (i, &v) in batch.labels.iter().enumerate() {
        unsafe { *lbl_data.add(i) = v as i32 };
    }

    // attention_mask [B, S, S] — opt-in (empty mask vec = not requested)
    let mask_ptr = if batch.mask.is_empty() {
        0
    } else {
        let mask_ptr = create_host_batch_tensor(&[b, s, s], 1, pin_memory);
        let mask_tensor = NslTensor::from_ptr(mask_ptr);
        let mask_data = mask_tensor.data_f32();
        for (i, &v) in batch.mask.iter().enumerate() {
            unsafe { *mask_data.add(i) = v };
        }
        mask_ptr
    };

    // segment_ids [B, S] — logical dtype is DTYPE_U16_SEGMENT (spec §3.5),
    // but the current tensor helper allocates f32 storage and data_f32()
    // asserts dtype==1. Use dtype=1 (f32) backing for now; values are
    // lossless (u16 max = 65535 < 2^24 mantissa of f32).
    // TODO(PCA Tier A, post-Task-7b): narrow-dtype (u16) storage for
    // segment_ids is a DataLoader-backend follow-up. The dict key and
    // shape contract are stable today; the physical backing promotes
    // from f32 to true u16 once the tensor helper supports
    // DTYPE_U16_SEGMENT. u16 values round-trip through f32 exactly
    // (max=65535 < 2^24), so current storage is lossless but wastes
    // 2x bytes per position.
    let _ = DTYPE_U16_SEGMENT; // imported for future use; see TODO above
    let seg_ptr = create_host_batch_tensor(&[b, s], 1, pin_memory);
    let seg_tensor = NslTensor::from_ptr(seg_ptr);
    let seg_data = seg_tensor.data_f32();
    for (i, &v) in batch.segment_ids.iter().enumerate() {
        unsafe { *seg_data.add(i) = v as f32 };
    }

    // doc_starts [batch_size, MAX_NUM_DOCS + 1] — sibling to segment_ids
    // (PCA §4.3 RoPE position-reset path, per-row layout per spec v3).
    // Logical dtype is i32 (codegen-side `pca_rope::doc_starts_enabled`
    // consumes an i32-typed device tensor), but the current tensor helper
    // allocates f32 storage and data_f32() asserts dtype==1. We use f32
    // backing matching segment_ids' existing narrow-dtype TODO above;
    // i32 values in our range [−1, seq_len) round-trip through f32 exactly
    // (per-row local positions are bounded by seq_len, well below 2^24
    // mantissa).
    // TODO(PCA Tier A, post-Task-7b): promote to true i32 storage once the
    // tensor helper supports narrow integer dtypes; sibling to the
    // segment_ids TODO above (both unblock together).
    let ds_ptr = create_host_batch_tensor(&[b, (MAX_NUM_DOCS + 1) as i64], 1, pin_memory);
    let ds_tensor = NslTensor::from_ptr(ds_ptr);
    let ds_data = ds_tensor.data_f32();
    for (i, &v) in batch.doc_starts.iter().enumerate() {
        unsafe { *ds_data.add(i) = v as f32 };
    }

    // position_ids [B, S] — per-document RoPE positions (sibling to
    // segment_ids; same f32-backing rationale: row-local positions are
    // bounded by seq_len << 2^24, so the f32 round-trip is lossless).
    let pos_ptr = create_host_batch_tensor(&[b, s], 1, pin_memory);
    let pos_tensor = NslTensor::from_ptr(pos_ptr);
    let pos_data = pos_tensor.data_f32();
    for (i, &v) in batch.position_ids.iter().enumerate() {
        unsafe { *pos_data.add(i) = v as f32 };
    }

    let dict = nsl_dict_new();
    let k_ids = nsl_str_from_rust("input_ids");
    let k_lbl = nsl_str_from_rust("labels");
    let k_seg = nsl_str_from_rust("segment_ids");
    let k_ds = nsl_str_from_rust("doc_starts");
    let k_pos = nsl_str_from_rust("position_ids");
    nsl_dict_set_str(dict, k_ids, ids_ptr);
    nsl_dict_set_str(dict, k_lbl, lbl_ptr);
    if mask_ptr != 0 {
        let k_mask = nsl_str_from_rust("attention_mask");
        nsl_dict_set_str(dict, k_mask, mask_ptr);
        crate::string::nsl_string_free(k_mask);
    }
    nsl_dict_set_str(dict, k_seg, seg_ptr);
    nsl_dict_set_str(dict, k_ds, ds_ptr);
    nsl_dict_set_str(dict, k_pos, pos_ptr);
    crate::string::nsl_string_free(k_ids);
    crate::string::nsl_string_free(k_lbl);
    crate::string::nsl_string_free(k_seg);
    crate::string::nsl_string_free(k_ds);
    crate::string::nsl_string_free(k_pos);

    dict
}

/// PCA Stage C: move packed-batch mask tensors to the training device.
///
/// `dict_ptr` — the batch dict produced by `packed_batch_to_dict`
/// (`input_ids` / `labels` host DTYPE_I32; `attention_mask` /
/// `segment_ids` / `doc_starts` / `position_ids` host f32 at creation).
/// `param_list_ptr` — the model
/// parameter `NslList`; the FIRST parameter tensor's residency decides
/// the training device.
///
/// Called by the train-block batch prep BEFORE the packing-registry
/// stash (`nsl_packing_metadata_set`), so the registry sees the
/// POST-move data pointers.
///
/// Why this exists: the packed dict tensors were never moved to GPU, so
/// on GPU runs the decomposed mask-add computed
/// `nsl_tensor_add(gpu_f32, host_f32)` — the reconciliation dragged the
/// graph back to CPU f64, and training eventually aborted with
/// "nsl_tensor_add_inplace: dtype mismatch (dst=1, src=0)" when a
/// CPU-f64 gradient hit a GPU-f32 FASE `m_partial`.
///
/// Behavior:
///   * No-op (returns 0) when either arg is 0, the param list is empty,
///     the first param is null or CPU-resident, or the build lacks CUDA.
///   * Otherwise, each of `attention_mask`, `segment_ids` and
///     `position_ids` that is present in the dict and CPU-resident is moved via
///     `nsl_tensor_to_device(ptr, 1)` — for the f32 host tensors the
///     packer emits this is a DIRECT f32->f32 HtoD copy (no f64 detour;
///     verified against the dtype==1 branch in `nsl_tensor_to_device`).
///     The dict entry is replaced in place (`nsl_dict_set_str` on an
///     existing key overwrites the value), and the old HOST tensor is
///     freed explicitly: the batch dict OWNS its values — the step
///     epilogue releases them via `nsl_dict_free_tensor_values` — but the
///     set-overwrite does NOT free the previous value, so skipping the
///     explicit free would leak one mask + one segment tensor per step.
///   * `input_ids` / `labels` / `doc_starts` are left untouched —
///     embedding / CE lowering handle host tensors today.
///   * A `TensorLoader` batch's `x` and `y` move when they hold floats
///     (features, regression targets). Integer ones (token ids, class
///     labels) stay on the host like `input_ids` / `labels`.
///
/// Returns 1 when at least one tensor moved, else 0.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_packed_batch_align_device(dict_ptr: i64, param_list_ptr: i64) -> i64 {
    #[cfg(feature = "cuda")]
    {
        if dict_ptr == 0 || param_list_ptr == 0 {
            return 0;
        }
        let params = crate::list::NslList::from_ptr(param_list_ptr);
        if params.len == 0 {
            return 0;
        }
        let first_param = unsafe { *params.data.add(0) };
        if first_param == 0 || NslTensor::from_ptr(first_param).device == 0 {
            return 0;
        }

        let mut moved = 0i64;
        if std::env::var("NSL_ALIGN_DEBUG").is_ok() {
            crate::nsl_log!(INFO, "align-debug", "[align-debug] fired: first_param_device={}", NslTensor::from_ptr(first_param).device);
        }
        for key in ["attention_mask", "segment_ids", "position_ids", "x", "y"] {
            let k = nsl_str_from_rust(key);
            // Probe with `contains` first: `nsl_dict_get_str` prints a
            // loud "key not found" diagnostic for missing keys, and a
            // maskless batch is a normal case here.
            if crate::dict::nsl_dict_contains(dict_ptr, k) != 0 {
                let old_ptr = crate::dict::nsl_dict_get_str(dict_ptr, k);
                if std::env::var("NSL_ALIGN_DEBUG").is_ok() && old_ptr != 0 {
                    let t = NslTensor::from_ptr(old_ptr);
                    crate::nsl_log!(INFO, "align-debug", "[align-debug] {key}: device={} dtype={}", t.device, t.dtype);
                }
                // An f64 `x` is refused by the upload with a message that
                // says to convert it.
                let stays_on_host = old_ptr != 0
                    && matches!(key, "x" | "y")
                    && !matches!(
                        NslTensor::from_ptr(old_ptr).dtype,
                        crate::tensor::DTYPE_F64
                            | crate::tensor::DTYPE_F32
                            | crate::tensor::DTYPE_BF16
                            | crate::tensor::DTYPE_FP16
                    );
                if old_ptr != 0 && !stays_on_host && NslTensor::from_ptr(old_ptr).device == 0 {
                    let gpu_ptr = crate::tensor::nsl_tensor_to_device(old_ptr, 1);
                    if gpu_ptr != 0 && gpu_ptr != old_ptr {
                        nsl_dict_set_str(dict_ptr, k, gpu_ptr);
                        crate::tensor::nsl_tensor_free(old_ptr);
                        moved = 1;
                    }
                }
            }
            crate::string::nsl_string_free(k);
        }
        moved
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dict_ptr, param_list_ptr);
        0
    }
}

/// FFI: derive the dense packed attention mask from segment ids.
///
/// Campaign item 5 (segment metadata over dense masks): the DataLoader no
/// longer ships the O(b·s²) `attention_mask` by default — the fused packed
/// attention keys off `segment_ids` end to end, and the DECOMPOSED fallback
/// chain (the only real dense-mask consumer) calls this at the decline site
/// instead.
///
/// Input: `[b, s]` segment-ids tensor (f32 or f64; CPU or — CUDA builds —
/// GPU-resident, read back via DtoH). Output: `[b, 1, s, s]` f32 tensor with
///
/// ```text
/// mask[b][0][i][j] = 0.0   iff seg[b,i] == seg[b,j] && j <= i
///                    -1e9  otherwise
/// ```
///
/// — bit-identical to the mask `pack_batch` builds with
/// `emit_attention_mask=true` (same `-1e9_f32` constant, same
/// causal-within-document predicate), already broadcast-shaped over heads
/// (the old NSL-side `mask.reshape([b, 1, s, s])`).
///
/// The mask is built on the host; when `seg_ptr` is GPU-resident the result
/// is moved to the GPU (`nsl_tensor_to_device`) before returning so the
/// decomposed `nsl_tensor_add` does not drag a GPU graph back to CPU-f64
/// (the FASE dtype-abort hazard `nsl_packed_batch_align_device` exists to
/// prevent — see its doc above).
///
/// Refusals are loud (panic): this FFI is compiler-emitted on the packed
/// attention decline path, so a malformed segment tensor here is a
/// producer/compiler bug, not user input.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_packed_mask_from_segment_ids(seg_ptr: i64) -> i64 {
    assert!(
        seg_ptr != 0,
        "nsl_packed_mask_from_segment_ids: null segment_ids tensor"
    );
    let t = NslTensor::from_ptr(seg_ptr);
    assert!(
        t.ndim == 2,
        "nsl_packed_mask_from_segment_ids: segment_ids must be [batch, seq], got ndim={}",
        t.ndim
    );
    assert!(
        t.is_contiguous(),
        "nsl_packed_mask_from_segment_ids: segment_ids must be contiguous (stride-blind reads were the #344 failure mode)"
    );
    let b = unsafe { *t.shape.add(0) } as usize;
    let s = unsafe { *t.shape.add(1) } as usize;
    let n = b * s;
    let on_gpu = t.device != 0;

    // Read ids back to host f64 (lossless from f32; ids are exact small
    // integers, so f64 equality below matches pack_batch's u32 equality).
    let seg_host: Vec<f64> = if on_gpu {
        #[cfg(feature = "cuda")]
        {
            match t.dtype {
                1 => {
                    let mut buf = vec![0.0f32; n];
                    if n > 0 {
                        crate::cuda::inner::memcpy_dtoh(
                            buf.as_mut_ptr() as *mut c_void,
                            t.data as *const c_void,
                            n * 4,
                        );
                    }
                    buf.iter().map(|&x| x as f64).collect()
                }
                0 => {
                    let mut buf = vec![0.0f64; n];
                    if n > 0 {
                        crate::cuda::inner::memcpy_dtoh(
                            buf.as_mut_ptr() as *mut c_void,
                            t.data as *const c_void,
                            n * 8,
                        );
                    }
                    buf
                }
                other => crate::fatal::unsupported_dtype(
                    "nsl_packed_mask_from_segment_ids: GPU segment_ids",
                    other,
                ),
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            crate::fatal::cuda_not_compiled();
        }
    } else {
        match t.dtype {
            1 => (0..n).map(|i| unsafe { *t.data_f32().add(i) as f64 }).collect(),
            0 => (0..n).map(|i| unsafe { *t.data_f64().add(i) }).collect(),
            other => crate::fatal::unsupported_dtype(
                "nsl_packed_mask_from_segment_ids: segment_ids",
                other,
            ),
        }
    };

    // Host mask [b, 1, s, s] — EXACTLY pack_batch's fill: -1e9 everywhere,
    // 0.0 iff same segment AND j <= i (causal within document).
    let mask_ptr =
        create_tensor_with_shape_rs_dtype(&[b as i64, 1, s as i64, s as i64], 1);
    let mask_tensor = NslTensor::from_ptr(mask_ptr);
    let mask_data = mask_tensor.data_f32();
    for bi in 0..b {
        let seg_row = &seg_host[bi * s..(bi + 1) * s];
        let mask_offset = bi * s * s;
        for i in 0..s {
            for j in 0..s {
                let v = if seg_row[i] == seg_row[j] && j <= i {
                    0.0f32
                } else {
                    -1e9f32
                };
                unsafe { *mask_data.add(mask_offset + i * s + j) = v };
            }
        }
    }

    if on_gpu {
        let gpu_ptr = crate::tensor::nsl_tensor_to_device(mask_ptr, 1);
        assert!(
            gpu_ptr != 0,
            "nsl_packed_mask_from_segment_ids: GPU upload of the derived mask failed"
        );
        if gpu_ptr != mask_ptr {
            crate::tensor::nsl_tensor_free(mask_ptr);
        }
        return gpu_ptr;
    }
    mask_ptr
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::nsl_dict_len;

    /// `pack_rows` over the next `batch_size` consecutive rows after `cursor`.
    #[allow(clippy::too_many_arguments)]
    fn pack_batch(
        data: *const c_void,
        data_len: usize,
        data_dtype: u16,
        cursor: &mut usize,
        batch_size: usize,
        seq_len: usize,
        eos_token: i64,
        emit_attention_mask: bool,
    ) -> Option<PackedBatch> {
        let total = batch_size * seq_len;
        if *cursor + total > data_len {
            return None;
        }
        let row_starts: Vec<usize> = (0..batch_size).map(|b| *cursor + b * seq_len).collect();
        *cursor += total;
        pack_rows(data, data_len, data_dtype, &row_starts, seq_len, eos_token, emit_attention_mask)
    }

    /// PCA Stage C: `nsl_packed_batch_align_device` no-op paths. Null
    /// args, an empty param list, and a CPU-resident first param must all
    /// return 0 and leave the dict untouched (and on non-CUDA builds the
    /// FFI is a hard 0 regardless). The GPU move path needs a live device
    /// and is exercised by the train-block e2e, not here.
    #[test]
    fn test_packed_batch_align_device_noop_paths() {
        // Null args: silent no-ops on every build.
        assert_eq!(nsl_packed_batch_align_device(0, 0), 0);
        assert_eq!(nsl_packed_batch_align_device(0, 123), 0);
        assert_eq!(nsl_packed_batch_align_device(123, 0), 0);

        // Real packed dict + CPU-resident param: no-op, entries unchanged.
        let stream: Vec<f64> = vec![10.0, 20.0, 0.0, 30.0, 40.0, 50.0, 0.0, 60.0];
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            2, // batch_size
            4, // seq_len
            0, // eos_token
            true, // emit_attention_mask — this test asserts the mask entry no-ops
        )
        .expect("should produce a batch");
        let dict = packed_batch_to_dict(&batch);

        let k_mask = nsl_str_from_rust("attention_mask");
        let k_seg = nsl_str_from_rust("segment_ids");
        let mask_before = crate::dict::nsl_dict_get_str(dict, k_mask);
        let seg_before = crate::dict::nsl_dict_get_str(dict, k_seg);
        assert_ne!(mask_before, 0);
        assert_ne!(seg_before, 0);

        let cpu_param = create_tensor_with_shape_rs_dtype(&[2, 2], 1);
        let params = crate::list::nsl_list_new();
        crate::list::nsl_list_push(params, cpu_param);

        assert_eq!(
            nsl_packed_batch_align_device(dict, params),
            0,
            "CPU-resident first param must be a no-op"
        );
        assert_eq!(
            crate::dict::nsl_dict_get_str(dict, k_mask),
            mask_before,
            "attention_mask entry must be untouched"
        );
        assert_eq!(
            crate::dict::nsl_dict_get_str(dict, k_seg),
            seg_before,
            "segment_ids entry must be untouched"
        );
        assert_eq!(NslTensor::from_ptr(mask_before).device, 0);
        assert_eq!(NslTensor::from_ptr(seg_before).device, 0);

        // Empty param list: also a no-op.
        let empty_params = crate::list::nsl_list_new();
        assert_eq!(nsl_packed_batch_align_device(dict, empty_params), 0);

        crate::string::nsl_string_free(k_mask);
        crate::string::nsl_string_free(k_seg);
    }

    #[test]
    fn test_pack_batch_basic() {
        // Stream: [10, 20, EOS=0, 30, 40, 50, EOS=0, 60]
        let stream: Vec<f64> = vec![10.0, 20.0, 0.0, 30.0, 40.0, 50.0, 0.0, 60.0];
        let mut cursor: usize = 0;

        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            2,  // batch_size
            4,  // seq_len
            0,  // eos_token
            false, // emit_attention_mask
        )
        .expect("should produce a batch");

        assert_eq!(cursor, 8);
        assert_eq!(batch.input_ids.len(), 8);
        assert_eq!(batch.labels.len(), 8);

        // Sequence 0: [10, 20, 0, 30] -> labels [20, 0, -100, ?]
        // EOS at index 2 -> labels[2] = -100
        // Last position labels[3] = -100
        assert_eq!(batch.labels[2], -100); // EOS position
        assert_eq!(batch.labels[3], -100); // last position

        // Sequence 1: [40, 50, 0, 60] -> labels [50, 0, -100, -100]
        assert_eq!(batch.labels[6], -100); // EOS position
        assert_eq!(batch.labels[7], -100); // last position
    }

    #[test]
    fn test_pack_batch_mask() {
        // Stream: [1, 2, EOS=0, 3], batch_size=1, seq_len=4.
        // The dense mask is OPT-IN now — this test requests it.
        let stream: Vec<f64> = vec![1.0, 2.0, 0.0, 3.0];
        let mut cursor: usize = 0;

        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            1,  // batch_size
            4,  // seq_len
            0,  // eos_token
            true, // emit_attention_mask
        )
        .expect("should produce a batch");

        // Doc 0: tokens at indices 0, 1, 2 (EOS at 2)
        // Doc 1: token at index 3
        // mask is [4][4], flattened row-major

        // mask[0][0] = 0.0 (same doc, causal: j<=i)
        assert_eq!(batch.mask[0], 0.0);

        // mask[1][0] = 0.0, mask[1][1] = 0.0 (same doc, causal)
        assert_eq!(batch.mask[4], 0.0);
        assert_eq!(batch.mask[4 + 1], 0.0);

        // mask[3][0] = -1e9, mask[3][1] = -1e9, mask[3][2] = -1e9 (cross-doc)
        assert_eq!(batch.mask[3 * 4], -1e9);
        assert_eq!(batch.mask[3 * 4 + 1], -1e9);
        assert_eq!(batch.mask[3 * 4 + 2], -1e9);

        // mask[3][3] = 0.0 (same doc, causal)
        assert_eq!(batch.mask[3 * 4 + 3], 0.0);
    }

    /// Campaign item 5: without `emit_attention_mask` the O(s²) mask is
    /// neither built nor emitted into the batch dict — packed consumers
    /// key off segment_ids.
    #[test]
    fn test_pack_batch_mask_absent_by_default() {
        let stream: Vec<f64> = vec![1.0, 2.0, 0.0, 3.0];
        let mut cursor: usize = 0;

        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            1,  // batch_size
            4,  // seq_len
            0,  // eos_token
            false, // emit_attention_mask — the default DataLoader config
        )
        .expect("should produce a batch");

        assert!(
            batch.mask.is_empty(),
            "dense mask must not be materialized unless requested"
        );
        // Segment metadata is unconditional.
        assert_eq!(batch.segment_ids, vec![0u16, 0, 0, 1]);

        let dict = packed_batch_to_dict(&batch);
        let k_mask = nsl_str_from_rust("attention_mask");
        assert_eq!(
            crate::dict::nsl_dict_contains(dict, k_mask),
            0,
            "attention_mask key must be absent from the default packed dict"
        );
        crate::string::nsl_string_free(k_mask);
        // input_ids / labels / segment_ids / doc_starts / position_ids
        assert_eq!(nsl_dict_len(dict), 5);
    }

    /// Campaign item 5: `nsl_packed_mask_from_segment_ids` must reproduce
    /// the exact mask `pack_batch` builds (same -1e9 constant, same
    /// j <= i causal-within-doc predicate) — bit-identical f32 compare on
    /// a 2-row multi-document pattern, shaped [b, 1, s, s].
    #[test]
    fn packed_mask_from_segment_ids_matches_pack_batch_mask() {
        // Two rows with DIFFERENT doc layouts (mirrors the per-row
        // doc_starts test): row 0 = [10, 11, EOS=2, 20], row 1 =
        // [30, 31, 32, EOS=2].
        let stream: Vec<f64> = vec![10.0, 11.0, 2.0, 20.0, 30.0, 31.0, 32.0, 2.0];
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            2, // batch_size
            4, // seq_len
            2, // eos_token
            true, // emit_attention_mask — the reference to compare against
        )
        .expect("should produce a batch");
        assert_eq!(
            batch.segment_ids,
            vec![0u16, 0, 0, 1, 0, 0, 0, 0],
            "segment precondition for the mask comparison"
        );
        assert_eq!(batch.mask.len(), 2 * 4 * 4);

        // The dict's segment_ids tensor is the same producer the compiler
        // hands to the FFI on the decline path.
        let dict = packed_batch_to_dict(&batch);
        let k_seg = nsl_str_from_rust("segment_ids");
        let seg_ptr = crate::dict::nsl_dict_get_str(dict, k_seg);
        crate::string::nsl_string_free(k_seg);
        assert_ne!(seg_ptr, 0);

        let derived_ptr = nsl_packed_mask_from_segment_ids(seg_ptr);
        assert_ne!(derived_ptr, 0);
        let derived = NslTensor::from_ptr(derived_ptr);
        assert_eq!(derived.ndim, 4, "derived mask is [b, 1, s, s]");
        unsafe {
            assert_eq!(*derived.shape.add(0), 2);
            assert_eq!(*derived.shape.add(1), 1);
            assert_eq!(*derived.shape.add(2), 4);
            assert_eq!(*derived.shape.add(3), 4);
        }
        assert_eq!(derived.dtype, 1, "derived mask is f32 like the packer's");
        let derived_data = derived.data_f32();
        for (i, &expected) in batch.mask.iter().enumerate() {
            let got = unsafe { *derived_data.add(i) };
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "derived mask diverges from pack_batch at flat index {} ({} vs {})",
                i,
                got,
                expected
            );
        }
        crate::tensor::nsl_tensor_free(derived_ptr);
    }

    #[test]
    fn test_pack_batch_epoch_end() {
        let stream: Vec<f64> = vec![1.0, 2.0, 3.0];
        let mut cursor: usize = 0;

        let result = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            1,  // batch_size
            4,  // seq_len (needs 4 tokens, only 3 available)
            0,
            false, // emit_attention_mask
        );

        assert!(result.is_none());
        assert_eq!(cursor, 0); // cursor unchanged
    }

    #[test]
    fn test_pack_batch_u16_tokens() {
        let stream: [u16; 4] = [11, 12, 0, 13];
        let mut cursor: usize = 0;

        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            DTYPE_U16_TOKEN,
            &mut cursor,
            1,
            4,
            0,
            false, // emit_attention_mask
        )
        .expect("should produce a batch");

        assert_eq!(cursor, 4);
        assert_eq!(batch.input_ids, vec![11, 12, 0, 13]);
        assert_eq!(batch.labels, vec![12, 0, -100, -100]);
    }

    #[test]
    fn pack_batch_segment_ids_increment_on_eos() {
        // Two documents in one pack: [10, 11, 12, EOS=2, 20, 21, 22, 23].
        // Expected segment_ids: [0, 0, 0, 0, 1, 1, 1, 1].
        // Semantics: a new segment starts immediately AFTER an EOS token;
        // the EOS token itself is part of the current segment.
        let stream: Vec<f64> = vec![10.0, 11.0, 12.0, 2.0, 20.0, 21.0, 22.0, 23.0];
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,           // DTYPE_F64
            &mut cursor,
            1,           // batch_size
            8,           // seq_len
            2,           // eos_token
            false,       // emit_attention_mask
        )
        .expect("pack_batch produced a batch");

        assert_eq!(batch.segment_ids, vec![0u16, 0, 0, 0, 1, 1, 1, 1]);
    }

    #[test]
    fn pack_batch_segment_ids_single_segment_no_eos() {
        // No EOS in the stream → single segment of all zeros.
        let stream: Vec<f64> = (0..8).map(|x| x as f64).collect();
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            1,
            8,
            255,         // EOS token that never appears in the stream
            false,       // emit_attention_mask
        )
        .expect("pack_batch produced a batch");

        assert_eq!(batch.segment_ids, vec![0u16; 8]);
    }

    #[test]
    fn pack_batch_segment_ids_three_unequal_segments() {
        // Three documents: [A,A,EOS,B,B,B,EOS,C].
        // Expected: [0, 0, 0, 1, 1, 1, 1, 2].
        // Segment boundaries: EOS at pos 2 → segment 1 starts at pos 3.
        // EOS at pos 6 → segment 2 starts at pos 7.
        let stream: Vec<f64> = vec![10.0, 11.0, 2.0, 20.0, 21.0, 22.0, 2.0, 30.0];
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            1,
            8,
            2,
            false, // emit_attention_mask
        )
        .expect("pack_batch produced a batch");

        assert_eq!(batch.segment_ids, vec![0u16, 0, 0, 1, 1, 1, 1, 2]);
    }

    /// A row of 600 two-token documents `[x, EOS]`. The 256-slot
    /// `doc_starts` table used to be enforced as a limit on documents per
    /// row, by a panic inside a loader worker. Every expected value below
    /// is written out from the layout: token `i` belongs to document
    /// `i / 2`, at position `i % 2` within it.
    #[test]
    fn pack_batch_row_with_more_documents_than_the_starts_table() {
        const DOCS: usize = 600;
        let stream: Vec<f64> = (0..2 * DOCS)
            .map(|i| if i % 2 == 0 { 7.0 } else { 2.0 })
            .collect();
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            1,
            2 * DOCS,
            2,
            false, // emit_attention_mask
        )
        .expect("pack_batch produced a batch");

        let want_segments: Vec<u16> = (0..2 * DOCS).map(|i| (i / 2) as u16).collect();
        let want_positions: Vec<i32> = (0..2 * DOCS).map(|i| (i % 2) as i32).collect();
        assert_eq!(batch.segment_ids, want_segments);
        assert_eq!(batch.position_ids, want_positions);
        assert_eq!(*batch.segment_ids.last().unwrap(), 599);
        // Labels: the token before a separator predicts the separator; the
        // separator predicts nothing.
        for i in 0..2 * DOCS {
            let want = if i % 2 == 0 { 2 } else { -100 };
            assert_eq!(batch.labels[i], want, "label at {i}");
        }
        // The table holds the first 257 starts (0, 2, 4, ..., 512) and is
        // not written past its end.
        assert_eq!(batch.doc_starts.len(), MAX_NUM_DOCS + 1);
        for (k, &start) in batch.doc_starts.iter().enumerate() {
            assert_eq!(start, 2 * k as i32, "doc_starts[{k}]");
        }
    }

    /// With two rows, the second row's table must not be written by the
    /// first row's overflow.
    #[test]
    fn pack_batch_starts_table_overflow_stays_inside_its_row() {
        const DOCS: usize = 300;
        // Row 0: 300 two-token documents. Row 1: one document, no separator.
        let mut stream: Vec<f64> = (0..2 * DOCS)
            .map(|i| if i % 2 == 0 { 7.0 } else { 2.0 })
            .collect();
        stream.extend(std::iter::repeat_n(9.0, 2 * DOCS));
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            2,
            2 * DOCS,
            2,
            false, // emit_attention_mask
        )
        .expect("pack_batch produced a batch");
        let stride = MAX_NUM_DOCS + 1;
        assert_eq!(batch.doc_starts[stride], 0, "row 1 opens document 0 at 0");
        assert!(
            batch.doc_starts[stride + 1..].iter().all(|&v| v == -1),
            "row 1 has one document; the rest of its table is the sentinel"
        );
        assert_eq!(&batch.segment_ids[2 * DOCS..], vec![0u16; 2 * DOCS].as_slice());
    }

    /// Per-document RoPE positions (deferral-closure 2026-07-14): the
    /// position counter resets to 0 at every document start, in lockstep
    /// with the segment-id increments; the EOS token itself is the LAST
    /// position of its document.
    #[test]
    fn pack_batch_position_ids_reset_per_document() {
        // Same stream as the segment-ids test: [A,A,EOS,B,B,B,EOS,C].
        // segment_ids:  [0, 0, 0, 1, 1, 1, 1, 2]
        // position_ids: [0, 1, 2, 0, 1, 2, 3, 0]
        let stream: Vec<f64> = vec![10.0, 11.0, 2.0, 20.0, 21.0, 22.0, 2.0, 30.0];
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            1,
            8,
            2,
            false, // emit_attention_mask
        )
        .expect("pack_batch produced a batch");

        assert_eq!(batch.position_ids, vec![0i32, 1, 2, 0, 1, 2, 3, 0]);
    }

    /// Positions restart per BATCH ROW (row 1 must not inherit row 0's
    /// counter), mirroring the per-row segment/doc_starts contract.
    #[test]
    fn pack_batch_position_ids_reset_per_row() {
        // Two rows of 4: row0 = [A,EOS,B,B], row1 = [B,EOS,C,C].
        let stream: Vec<f64> = vec![10.0, 2.0, 20.0, 21.0, 22.0, 2.0, 30.0, 31.0];
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            2,
            4,
            2,
            false, // emit_attention_mask
        )
        .expect("pack_batch produced a batch");

        assert_eq!(batch.position_ids, vec![0i32, 1, 0, 1, 0, 1, 0, 1]);
    }

    #[test]
    fn pack_batch_segment_ids_trailing_eos_does_not_overflow() {
        // Stream ends with EOS: [10, 11, 12, EOS=2] with seq_len=4.
        // The trailing EOS is part of segment 0; no phantom segment 1
        // should appear because there is no position after it.
        // Expected segment_ids: [0, 0, 0, 0].
        let stream: Vec<f64> = vec![10.0, 11.0, 12.0, 2.0];
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,               // DTYPE_F64
            &mut cursor,
            1,               // batch_size
            4,               // seq_len
            2,               // eos_token
            false,           // emit_attention_mask
        )
        .expect("pack_batch produced a batch");

        assert_eq!(batch.segment_ids, vec![0u16, 0, 0, 0]);
    }

    #[test]
    fn pack_emits_doc_starts_with_sentinel_padding() {
        // 3 documents of length [3, 2, 4] => doc_starts = [0, 3, 5, 9, -1, -1, ...]
        let doc_lengths: Vec<u32> = vec![3, 2, 4];
        let packed_len: u32 = doc_lengths.iter().sum();
        let (segment_ids, doc_starts) = build_segment_ids_and_doc_starts(&doc_lengths);

        assert_eq!(segment_ids.len(), packed_len as usize);
        // first doc spans positions 0..3 with segment_id 0
        assert_eq!(&segment_ids[0..3], &[0u16, 0, 0]);
        // second doc spans positions 3..5 with segment_id 1
        assert_eq!(&segment_ids[3..5], &[1u16, 1]);
        // third doc spans positions 5..9 with segment_id 2
        assert_eq!(&segment_ids[5..9], &[2u16, 2, 2, 2]);

        // doc_starts fixed length MAX_NUM_DOCS+1 = 257
        assert_eq!(doc_starts.len(), 257);
        // valid slots
        assert_eq!(doc_starts[0], 0);
        assert_eq!(doc_starts[1], 3);
        assert_eq!(doc_starts[2], 5);
        assert_eq!(doc_starts[3], 9);
        // sentinel slots
        assert_eq!(doc_starts[4], -1);
        assert_eq!(doc_starts[256], -1);
    }

    #[test]
    #[should_panic(expected = "num_docs")]
    fn pack_rejects_too_many_docs() {
        // 257 single-token docs exceeds MAX_NUM_DOCS=256
        let doc_lengths: Vec<u32> = vec![1; 257];
        let _ = build_segment_ids_and_doc_starts(&doc_lengths);
    }

    #[test]
    fn test_packed_batch_to_dict() {
        let stream: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let mut cursor: usize = 0;

        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            1,  // batch_size
            4,  // seq_len
            0,
            false, // emit_attention_mask — default: no dense mask entry
        )
        .expect("should produce a batch");

        let dict = packed_batch_to_dict(&batch);
        // input_ids, labels, segment_ids, doc_starts, position_ids
        // (attention_mask is opt-in and OFF here)
        assert_eq!(nsl_dict_len(dict), 5);

        // Verify input_ids tensor shape and dtype. DTYPE_I32 matches the
        // non-packed `build_simple_batch` contract (item 15: token ids never
        // ride a float carrier in the training path).
        let k = nsl_str_from_rust("input_ids");
        let tensor_ptr = crate::dict::nsl_dict_get_str(dict, k);
        let tensor = NslTensor::from_ptr(tensor_ptr);
        assert_eq!(tensor.ndim, 2);
        unsafe {
            assert_eq!(*tensor.shape.add(0), 1); // batch_size
            assert_eq!(*tensor.shape.add(1), 4); // seq_len
        }
        assert_eq!(tensor.dtype, DTYPE_I32, "packed input_ids must be i32");
        let ids = tensor.data as *const i32;
        unsafe {
            assert_eq!(*ids.add(0), 1);
            assert_eq!(*ids.add(3), 4);
        }
        crate::string::nsl_string_free(k);

        let k_lbl = nsl_str_from_rust("labels");
        let lbl_ptr = crate::dict::nsl_dict_get_str(dict, k_lbl);
        let lbl = NslTensor::from_ptr(lbl_ptr);
        assert_eq!(lbl.dtype, DTYPE_I32, "packed labels must be i32");
        let lbl_data = lbl.data as *const i32;
        unsafe {
            assert_eq!(*lbl_data.add(0), 2, "labels are shifted ids");
            assert_eq!(*lbl_data.add(3), -100, "the -100 sentinel survives i32");
        }
        crate::string::nsl_string_free(k_lbl);
    }

    #[test]
    fn pack_batch_emits_doc_starts_during_eos_scan() {
        // T2.5/T2.6 — single-row pipeline test: pack_batch accumulates doc_starts
        // as a side effect of its EOS scan, in the per-row layout spec v3
        // expects (`[batch_size, MAX_NUM_DOCS+1]` flat; single-row batch ⇒
        // total length 1 * 257 = 257, all entries live at row 0).
        //
        // Stream lays out three EOS-delimited documents of lengths 3, 2, 4:
        //   doc A: [10, 11, EOS=2]                  (local positions 0..3)
        //   doc B: [20, EOS=2]                      (local positions 3..5)
        //   doc C: [30, 31, 32, 33]                 (local positions 5..9)
        // No trailing EOS — last segment runs to the end of the pack.
        let stream: Vec<f64> = vec![
            10.0, 11.0, 2.0,       // doc A — len 3, ends with EOS at pos 2
            20.0, 2.0,             // doc B — len 2, ends with EOS at pos 4
            30.0, 31.0, 32.0, 33.0 // doc C — len 4, no trailing EOS
        ];
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,                // DTYPE_F64
            &mut cursor,
            1,                // batch_size — single-row case
            9,                // seq_len
            2,                // eos_token
            false,            // emit_attention_mask
        )
        .expect("pack_batch produced a batch");

        // Segment IDs sanity-check: doc A spans [0..3], doc B [3..5], doc C [5..9].
        // EOS at pos 2 is part of doc 0; the next position (3) opens doc 1.
        // EOS at pos 4 is part of doc 1; the next position (5) opens doc 2.
        assert_eq!(
            batch.segment_ids,
            vec![0u16, 0, 0, 1, 1, 2, 2, 2, 2],
            "segment_ids precondition for the doc_starts shape this test asserts"
        );

        // Per-row sibling table per spec v3: batch_size * (MAX_NUM_DOCS+1).
        // For batch_size=1 the total length is 1 * 257 = 257.
        assert_eq!(batch.doc_starts.len(), 1 * (MAX_NUM_DOCS + 1));
        assert_eq!(batch.doc_starts.len(), 257);

        // Row 0 subtable: cumulative starts of docs 0, 1, 2 (row-local positions).
        // For batch_size=1 row-local positions coincide with the absolute pack
        // positions, so 9 == 3 + 2 + 4 still falls out cleanly.
        assert_eq!(batch.doc_starts[0], 0,  "row 0 doc 0 begins at local position 0");
        assert_eq!(batch.doc_starts[1], 3,  "row 0 doc 1 begins after doc A (len 3) including its EOS");
        assert_eq!(batch.doc_starts[2], 5,  "row 0 doc 2 begins after doc A + doc B (len 3+2)");

        // Slots 3..=256 are unused — sentinel -1 lets the kernel emit a
        // constant-size SMEM load independent of runtime num_docs.
        assert_eq!(batch.doc_starts[3],   -1, "first unused slot");
        assert_eq!(batch.doc_starts[100], -1);
        assert_eq!(batch.doc_starts[256], -1, "last slot");

        // End-to-end: packed_batch_to_dict must insert doc_starts into the
        // batch dict (key = "doc_starts") using the same allocation primitive
        // as segment_ids, with per-row shape [batch_size, MAX_NUM_DOCS+1].
        let dict = packed_batch_to_dict(&batch);
        assert_eq!(
            nsl_dict_len(dict),
            5,
            "expected input_ids/labels/segment_ids/doc_starts/position_ids (mask opt-in OFF)"
        );

        let k_ds = nsl_str_from_rust("doc_starts");
        let ds_ptr = crate::dict::nsl_dict_get_str(dict, k_ds);
        crate::string::nsl_string_free(k_ds);
        assert!(ds_ptr != 0, "doc_starts must be present in the batch dict");

        let ds_tensor = NslTensor::from_ptr(ds_ptr);
        assert_eq!(ds_tensor.ndim, 2, "doc_starts is 2-D [batch_size, MAX_NUM_DOCS+1]");
        unsafe {
            assert_eq!(*ds_tensor.shape.add(0), 1, "single-row batch");
            assert_eq!(*ds_tensor.shape.add(1), (MAX_NUM_DOCS + 1) as i64);
        }
        let ds_data = ds_tensor.data_f32();
        unsafe {
            assert_eq!(*ds_data.add(0), 0.0);
            assert_eq!(*ds_data.add(1), 3.0);
            assert_eq!(*ds_data.add(2), 5.0);
            assert_eq!(*ds_data.add(3), -1.0);
            assert_eq!(*ds_data.add(256), -1.0);
        }
    }

    #[test]
    fn pack_batch_doc_starts_no_eos_produces_single_doc() {
        // Pack with no EOS in the stream — only doc 0 exists, so doc_starts
        // is [0, -1, -1, ..., -1].
        let stream: Vec<f64> = (0..8).map(|x| x as f64).collect();
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            1,
            8,
            255, // EOS token not present in stream
            false, // emit_attention_mask
        )
        .expect("pack_batch produced a batch");

        // Per-row layout: batch_size=1, so length is exactly 257.
        assert_eq!(batch.doc_starts.len(), 257);
        assert_eq!(batch.doc_starts[0], 0);
        assert_eq!(batch.doc_starts[1], -1);
        assert_eq!(batch.doc_starts[256], -1);
    }

    #[test]
    fn pack_batch_doc_starts_per_row_layout_batch2() {
        // T2.6 — multi-batch correctness gap from T2.5.
        //
        // batch_size=2 with rows that have *different* doc layouts:
        //   row 0: [10, 11, EOS=2, 20, 21, 22]    — two docs: lengths 3, 3
        //   row 1: [30, 31, 32, 33, EOS=2, 40]    — two docs: lengths 5, 1
        //
        // Tier A's segment_ids resets to 0 per batch row, so each row needs
        // its own doc_starts subtable indexed *relative to that row's local
        // position 0*. The kernel reads doc_starts[row * 257 + segment_ids[idx]].
        //
        // Expected per-row subtables:
        //   row 0 (offset 0):   [0, 3, -1, -1, ..., -1]
        //   row 1 (offset 257): [0, 5, -1, -1, ..., -1]
        //
        // The independence is the load-bearing assertion: row 1's doc 1 starts
        // at local position 5, NOT at flat position 6 + 5 = 11. The pre-T2.6
        // implementation would have written 9 (= flat offset 6 + local 3) into
        // doc_starts[1] from row 0 *only* and left row 1's entries unset.
        let stream: Vec<f64> = vec![
            // row 0 — two docs: [10, 11, EOS=2] then [20, 21, 22]
            10.0, 11.0, 2.0, 20.0, 21.0, 22.0,
            // row 1 — two docs: [30, 31, 32, 33, EOS=2] then [40]
            30.0, 31.0, 32.0, 33.0, 2.0, 40.0,
        ];
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,         // DTYPE_F64
            &mut cursor,
            2,         // batch_size — the point of this test
            6,         // seq_len
            2,         // eos_token
            false,     // emit_attention_mask
        )
        .expect("pack_batch produced a batch");

        // Sanity: segment_ids resets per row (Tier A invariant).
        // Row 0: EOS at local pos 2 → segment_ids = [0,0,0,1,1,1]
        // Row 1: EOS at local pos 4 → segment_ids = [0,0,0,0,0,1]
        assert_eq!(
            batch.segment_ids,
            vec![0u16, 0, 0, 1, 1, 1,  0, 0, 0, 0, 0, 1],
            "segment_ids must reset to 0 at each new batch row"
        );

        // Per-row doc_starts layout: [batch_size, MAX_NUM_DOCS+1] flat.
        assert_eq!(batch.doc_starts.len(), 2 * (MAX_NUM_DOCS + 1));
        assert_eq!(batch.doc_starts.len(), 2 * 257);

        // Row 0 subtable lives at offset 0..257.
        assert_eq!(batch.doc_starts[0 * 257 + 0], 0, "row 0 doc 0 starts at local pos 0");
        assert_eq!(batch.doc_starts[0 * 257 + 1], 3, "row 0 doc 1 starts at local pos 3 (after EOS)");
        assert_eq!(batch.doc_starts[0 * 257 + 2], -1, "row 0 has only 2 docs; slot 2 is sentinel");
        assert_eq!(batch.doc_starts[0 * 257 + 256], -1, "row 0 last sentinel");

        // Row 1 subtable lives at offset 257..514 — *independent* of row 0.
        // Note row 1 doc 1 starts at LOCAL pos 5, not flat pos 11.
        assert_eq!(batch.doc_starts[1 * 257 + 0], 0, "row 1 doc 0 starts at local pos 0 (row-local!)");
        assert_eq!(batch.doc_starts[1 * 257 + 1], 5, "row 1 doc 1 starts at local pos 5 (row-local!)");
        assert_eq!(batch.doc_starts[1 * 257 + 2], -1, "row 1 has only 2 docs; slot 2 is sentinel");
        assert_eq!(batch.doc_starts[1 * 257 + 256], -1, "row 1 last sentinel");

        // End-to-end: packed_batch_to_dict emits a [batch_size, MAX_NUM_DOCS+1]
        // tensor, not [MAX_NUM_DOCS+1].
        let dict = packed_batch_to_dict(&batch);
        let k_ds = nsl_str_from_rust("doc_starts");
        let ds_ptr = crate::dict::nsl_dict_get_str(dict, k_ds);
        crate::string::nsl_string_free(k_ds);
        let ds_tensor = NslTensor::from_ptr(ds_ptr);
        assert_eq!(ds_tensor.ndim, 2, "doc_starts is now 2-D [batch_size, MAX_NUM_DOCS+1]");
        unsafe {
            assert_eq!(*ds_tensor.shape.add(0), 2, "batch_size dim");
            assert_eq!(*ds_tensor.shape.add(1), (MAX_NUM_DOCS + 1) as i64, "per-row table dim");
        }
        let ds_data = ds_tensor.data_f32();
        unsafe {
            // Row 0
            assert_eq!(*ds_data.add(0 * 257 + 0), 0.0);
            assert_eq!(*ds_data.add(0 * 257 + 1), 3.0);
            assert_eq!(*ds_data.add(0 * 257 + 2), -1.0);
            // Row 1
            assert_eq!(*ds_data.add(1 * 257 + 0), 0.0);
            assert_eq!(*ds_data.add(1 * 257 + 1), 5.0);
            assert_eq!(*ds_data.add(1 * 257 + 2), -1.0);
        }
    }

    #[test]
    fn test_packed_batch_to_dict_pinned_host_fallback() {
        let stream: Vec<f64> = vec![10.0, 20.0, 0.0, 30.0, 40.0, 50.0, 0.0, 60.0];
        let mut cursor: usize = 0;
        let batch = pack_batch(
            stream.as_ptr() as *const c_void,
            stream.len(),
            0,
            &mut cursor,
            2,
            4,
            0,
            false,
        )
        .expect("should produce a batch");

        let dict = packed_batch_to_dict_pinned(&batch, true);
        assert_eq!(nsl_dict_len(dict), 5);

        let get = |name: &str| -> i64 {
            let k = nsl_str_from_rust(name);
            let t = crate::dict::nsl_dict_get_str(dict, k);
            crate::string::nsl_string_free(k);
            t
        };

        let ids = NslTensor::from_ptr(get("input_ids"));
        let labels = NslTensor::from_ptr(get("labels"));
        let segs = NslTensor::from_ptr(get("segment_ids"));
        let pos = NslTensor::from_ptr(get("position_ids"));
        assert_eq!(ids.device, 0);
        assert_eq!(labels.device, 0);
        assert_eq!(segs.device, 0);
        assert_eq!(pos.device, 0);
        assert_eq!(ids.dtype, DTYPE_I32);
        assert_eq!(labels.dtype, DTYPE_I32);
        assert_eq!(unsafe { *(ids.data as *const i32).add(0) }, 10);
        assert_eq!(unsafe { *(ids.data as *const i32).add(3) }, 30);
        assert_eq!(unsafe { *(labels.data as *const i32).add(2) }, -100);
        assert_eq!(unsafe { *segs.data_f32().add(3) }, 1.0);
        assert_eq!(unsafe { *pos.data_f32().add(3) }, 0.0);

        crate::dict::nsl_dict_free_tensor_values(dict);
    }
}

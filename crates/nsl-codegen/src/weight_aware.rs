//! M52: Weight-Aware Compilation & Network Constant Folding
//!
//! Loads `.safetensors` weight files at compile time, analyzes sparsity per weight matrix,
//! constant-folds tensor operations with known operands, and eliminates dead weights.
//! Produces bespoke binaries optimized for a specific checkpoint.

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

// ─────────────────────────────────────────────────────────────────────────────
// WeightAwareConfig
// ─────────────────────────────────────────────────────────────────────────────

/// Configuration for weight-aware compilation passes.
#[derive(Debug, Clone)]
pub struct WeightAwareConfig {
    /// Threshold below which weights are considered "dead" (default: 1e-6)
    pub dead_weight_threshold: f64,
    /// Near-zero fraction at or above which a 2-D weight is recorded as
    /// sparse (default: 0.5). A record only: no sparse kernel is emitted.
    pub sparse_threshold: f64,
    /// Enable constant propagation through matmul/add/relu
    pub constant_fold: bool,
    /// Enable dead weight elimination
    pub dead_weight_elim: bool,
    /// Enable the sparsity analysis and its per-matmul hints. Every matmul
    /// is the dense one either way.
    pub sparse_codegen: bool,
}

impl Default for WeightAwareConfig {
    fn default() -> Self {
        Self {
            dead_weight_threshold: 1e-6,
            sparse_threshold: 0.5,
            constant_fold: true,
            dead_weight_elim: true,
            sparse_codegen: true,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WeightDType
// ─────────────────────────────────────────────────────────────────────────────

/// The safetensors dtypes the compiler decodes: those of whole-byte elements
/// with a real value. A file may hold others (and integer or boolean buffers
/// that are no weights); that is never a reason to refuse the file, which the
/// program may only be loading with `load_safetensors`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightDType {
    F16,
    BF16,
    F32,
    F64,
    F8E4M3,
    F8E5M2,
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
}

impl WeightDType {
    /// `None` for a dtype the compiler does not decode: sub-byte (F4, F6),
    /// complex, and the other FP8 encodings.
    pub fn from_safetensors(dtype: safetensors::Dtype) -> Option<Self> {
        use safetensors::Dtype as ST;
        Some(match dtype {
            ST::F16 => WeightDType::F16,
            ST::BF16 => WeightDType::BF16,
            ST::F32 => WeightDType::F32,
            ST::F64 => WeightDType::F64,
            ST::F8_E4M3 => WeightDType::F8E4M3,
            ST::F8_E5M2 => WeightDType::F8E5M2,
            ST::BOOL => WeightDType::Bool,
            ST::I8 => WeightDType::I8,
            ST::U8 => WeightDType::U8,
            ST::I16 => WeightDType::I16,
            ST::U16 => WeightDType::U16,
            ST::I32 => WeightDType::I32,
            ST::U32 => WeightDType::U32,
            ST::I64 => WeightDType::I64,
            ST::U64 => WeightDType::U64,
            _ => return None,
        })
    }

    pub fn byte_width(&self) -> usize {
        match self {
            WeightDType::F8E4M3
            | WeightDType::F8E5M2
            | WeightDType::Bool
            | WeightDType::I8
            | WeightDType::U8 => 1,
            WeightDType::F16 | WeightDType::BF16 | WeightDType::I16 | WeightDType::U16 => 2,
            WeightDType::F32 | WeightDType::I32 | WeightDType::U32 => 4,
            WeightDType::F64 | WeightDType::I64 | WeightDType::U64 => 8,
        }
    }

    /// Convert a single element to f64 for analysis.
    pub fn to_f64(&self, bytes: &[u8]) -> f64 {
        match self {
            WeightDType::F32 => f32::from_le_bytes(bytes[..4].try_into().unwrap()) as f64,
            WeightDType::F16 => half::f16::from_le_bytes(bytes[..2].try_into().unwrap()).to_f64(),
            WeightDType::BF16 => half::bf16::from_le_bytes(bytes[..2].try_into().unwrap()).to_f64(),
            WeightDType::F64 => f64::from_le_bytes(bytes[..8].try_into().unwrap()),
            WeightDType::I8 => bytes[0] as i8 as f64,
            WeightDType::Bool | WeightDType::U8 => f64::from(bytes[0]),
            WeightDType::I16 => i16::from_le_bytes(bytes[..2].try_into().unwrap()) as f64,
            WeightDType::U16 => u16::from_le_bytes(bytes[..2].try_into().unwrap()) as f64,
            WeightDType::I32 => i32::from_le_bytes(bytes[..4].try_into().unwrap()) as f64,
            WeightDType::U32 => u32::from_le_bytes(bytes[..4].try_into().unwrap()) as f64,
            // Above 2^53 these round, which only the analysis sees.
            WeightDType::I64 => i64::from_le_bytes(bytes[..8].try_into().unwrap()) as f64,
            WeightDType::U64 => u64::from_le_bytes(bytes[..8].try_into().unwrap()) as f64,
            WeightDType::F8E4M3 => decode_fp8(bytes[0], 4, 3),
            WeightDType::F8E5M2 => decode_fp8(bytes[0], 5, 2),
        }
    }

    /// The dtype as a safetensors header spells it.
    pub fn safetensors_name(&self) -> &'static str {
        match self {
            WeightDType::F16 => "F16",
            WeightDType::BF16 => "BF16",
            WeightDType::F32 => "F32",
            WeightDType::F64 => "F64",
            WeightDType::F8E4M3 => "F8_E4M3",
            WeightDType::F8E5M2 => "F8_E5M2",
            WeightDType::Bool => "BOOL",
            WeightDType::I8 => "I8",
            WeightDType::U8 => "U8",
            WeightDType::I16 => "I16",
            WeightDType::U16 => "U16",
            WeightDType::I32 => "I32",
            WeightDType::U32 => "U32",
            WeightDType::I64 => "I64",
            WeightDType::U64 => "U64",
        }
    }
}

/// Decode one 8-bit float: a sign bit, `exp_bits` of biased exponent and
/// `mant_bits` of mantissa, with subnormals at exponent zero.
///
/// - E4M3 (`exp_bits = 4`, bias 7) has no infinities. Its top exponent is an
///   ordinary one, except that the all-ones mantissa there is NaN, so its
///   largest value is 1.75 × 2⁸ = 448.
/// - E5M2 (`exp_bits = 5`, bias 15) is IEEE-like: the top exponent holds the
///   infinities and NaNs, and its largest value is 1.75 × 2¹⁵ = 57344.
///
/// The byte used to be read as `byte / 127.0`, which is not a float decode
/// at all: 0x80, which is −0.0, came out as 1.008, and every negative value
/// as a positive one above 1.
fn decode_fp8(byte: u8, exp_bits: u32, mant_bits: u32) -> f64 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((byte >> mant_bits) & ((1 << exp_bits) - 1));
    let mant = f64::from(byte & ((1 << mant_bits) - 1)) / f64::from(1u32 << mant_bits);
    let max_exp = (1 << exp_bits) - 1;
    let bias = (1 << (exp_bits - 1)) - 1;
    let ieee_like = exp_bits == 5;
    if exp == max_exp {
        if ieee_like {
            return if mant == 0.0 { sign * f64::INFINITY } else { f64::NAN };
        }
        if byte & ((1 << mant_bits) - 1) == (1 << mant_bits) - 1 {
            return f64::NAN;
        }
    }
    if exp == 0 {
        return sign * mant * 2f64.powi(1 - bias);
    }
    sign * (1.0 + mant) * 2f64.powi(exp - bias)
}

// ─────────────────────────────────────────────────────────────────────────────
// WeightLoadError
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug)]
pub enum WeightLoadError {
    IoError(String, std::io::Error),
    InvalidFormat(String),
    InvalidHeader(String),
}

impl std::fmt::Display for WeightLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WeightLoadError::IoError(path, e) => write!(f, "cannot read '{}': {}", path, e),
            WeightLoadError::InvalidFormat(msg) => write!(f, "invalid safetensors format: {}", msg),
            WeightLoadError::InvalidHeader(msg) => write!(f, "invalid safetensors header: {}", msg),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// SparsityInfo + CsrLayout
// ─────────────────────────────────────────────────────────────────────────────

/// Sparsity analysis for a single weight matrix.
#[derive(Debug, Clone)]
pub struct SparsityInfo {
    /// Fraction of elements with |value| < dead_weight_threshold
    pub near_zero_fraction: f64,
    /// Number of near-zero elements
    pub near_zero_count: usize,
    /// Fraction of exact zeros
    pub exact_zero_fraction: f64,
    /// Whether this matrix is 2-D and at or above the sparse threshold.
    /// The name is historical: nothing emits a sparse kernel for it.
    pub use_sparse_kernel: bool,
    /// If sparse: the CSR representation for codegen
    pub csr: Option<CsrLayout>,
    /// Per-row sparsity distribution (for block-sparse analysis)
    pub row_sparsity: Vec<f64>,
    /// Max absolute value (for scaling analysis)
    pub max_abs: f64,
    /// Min non-zero absolute value (for dead weight threshold calibration)
    pub min_nonzero_abs: f64,
}

/// Compressed Sparse Row representation of a weight matrix.
#[derive(Debug, Clone)]
pub struct CsrLayout {
    /// Row pointers: row_ptrs[i] is the index in col_indices where row i starts
    pub row_ptrs: Vec<u32>,
    /// Column indices of non-zero elements
    pub col_indices: Vec<u32>,
    /// Values of non-zero elements (in native dtype bytes)
    pub values: Vec<u8>,
    /// Number of rows
    pub nrows: u32,
    /// Number of columns
    pub ncols: u32,
    /// Number of non-zero elements
    pub nnz: u32,
    /// Data type of values
    pub dtype: WeightDType,
}

// ─────────────────────────────────────────────────────────────────────────────
// WeightEntry
// ─────────────────────────────────────────────────────────────────────────────

/// A single weight tensor loaded from safetensors.
#[derive(Debug, Clone)]
pub struct WeightEntry {
    /// Parameter name as it appears in the safetensors file
    pub name: String,
    /// Raw weight data in the file's native dtype
    pub data: Vec<u8>,
    /// Shape dimensions
    pub shape: Vec<usize>,
    /// Data type of the weight tensor
    pub dtype: WeightDType,
    /// Number of elements
    pub num_elements: usize,
    /// Sparsity analysis results (computed lazily on first access)
    pub(crate) sparsity: Option<SparsityInfo>,
    /// Whether this weight has been eliminated (near-zero)
    pub eliminated: bool,
}

impl WeightEntry {
    /// Construct a `WeightEntry` from raw bytes. Computes `num_elements` from
    /// `shape`, leaves `sparsity` unanalyzed and `eliminated` false.
    pub fn new(name: String, data: Vec<u8>, shape: Vec<usize>, dtype: WeightDType) -> Self {
        let num_elements = if shape.is_empty() { 1 } else { shape.iter().product() };
        WeightEntry {
            name,
            data,
            shape,
            dtype,
            num_elements,
            sparsity: None,
            eliminated: false,
        }
    }

    /// Compute the quantization scale for this weight tensor.
    /// scale = max(|w|) / dtype_max, used for FP8/INT8 quantization.
    /// Returns None for floating-point weights that don't need scaling.
    pub fn compute_scale(&self) -> Option<f32> {
        let dtype_max = match self.dtype {
            WeightDType::F8E4M3 => 448.0_f32,   // E4M3 max representable
            WeightDType::F8E5M2 => 57344.0_f32, // E5M2 max representable
            WeightDType::I8 => 127.0_f32,
            WeightDType::I32 => return None, // integer weights, no scaling
            _ => return None,                // F16/BF16/F32/F64 don't need explicit scaling
        };
        // Compute max absolute value
        let bw = self.dtype.byte_width();
        let mut max_abs: f64 = 0.0;
        for i in 0..self.num_elements {
            let offset = i * bw;
            if offset + bw > self.data.len() {
                break;
            }
            let val = self.dtype.to_f64(&self.data[offset..offset + bw]).abs();
            if val > max_abs {
                max_abs = val;
            }
        }
        if max_abs < 1e-12 {
            return Some(1.0);
        } // avoid division by zero
        Some((max_abs / dtype_max as f64) as f32)
    }

    /// Convert this weight entry to a ConstTensor for constant folding.
    pub fn to_const_tensor(&self) -> ConstTensor {
        ConstTensor {
            data: self.data.clone(),
            shape: self.shape.clone(),
            dtype: self.dtype,
        }
    }

    /// Compute sparsity statistics for this weight tensor.
    /// Results are cached on first call.
    pub fn analyze_sparsity(&mut self, config: &WeightAwareConfig) -> &SparsityInfo {
        if let Some(ref info) = self.sparsity {
            return info;
        }

        let bw = self.dtype.byte_width();
        let mut near_zero_count: usize = 0;
        let mut exact_zero_count: usize = 0;
        let mut max_abs: f64 = 0.0;
        let mut min_nonzero_abs: f64 = f64::MAX;

        for i in 0..self.num_elements {
            let offset = i * bw;
            let val = self.dtype.to_f64(&self.data[offset..offset + bw]);
            let abs_val = val.abs();

            if abs_val < config.dead_weight_threshold {
                near_zero_count += 1;
            }
            if val == 0.0 {
                exact_zero_count += 1;
            }
            if abs_val > max_abs {
                max_abs = abs_val;
            }
            if abs_val > 0.0 && abs_val < min_nonzero_abs {
                min_nonzero_abs = abs_val;
            }
        }

        let near_zero_fraction = if self.num_elements > 0 {
            near_zero_count as f64 / self.num_elements as f64
        } else {
            0.0
        };
        let exact_zero_fraction = if self.num_elements > 0 {
            exact_zero_count as f64 / self.num_elements as f64
        } else {
            0.0
        };
        let use_sparse = near_zero_fraction >= config.sparse_threshold && self.shape.len() == 2;

        // Per-row sparsity (only for 2D weight matrices)
        let row_sparsity = if self.shape.len() == 2 {
            let nrows = self.shape[0];
            let ncols = self.shape[1];
            (0..nrows)
                .map(|row| {
                    let mut row_zeros = 0usize;
                    for col in 0..ncols {
                        let idx = row * ncols + col;
                        let offset = idx * bw;
                        let val = self.dtype.to_f64(&self.data[offset..offset + bw]);
                        if val.abs() < config.dead_weight_threshold {
                            row_zeros += 1;
                        }
                    }
                    row_zeros as f64 / ncols as f64
                })
                .collect()
        } else {
            Vec::new()
        };

        // Build CSR if sparse
        let csr = if use_sparse && self.shape.len() == 2 {
            Some(self.build_csr(config))
        } else {
            None
        };

        if min_nonzero_abs == f64::MAX {
            min_nonzero_abs = 0.0;
        }

        self.sparsity = Some(SparsityInfo {
            near_zero_fraction,
            near_zero_count,
            exact_zero_fraction,
            use_sparse_kernel: use_sparse,
            csr,
            row_sparsity,
            max_abs,
            min_nonzero_abs,
        });

        self.sparsity.as_ref().unwrap()
    }

    /// Read-only access to cached sparsity info (None if not yet analyzed).
    pub fn sparsity(&self) -> Option<&SparsityInfo> {
        self.sparsity.as_ref()
    }

    /// Build a Compressed Sparse Row representation, dropping near-zero elements.
    fn build_csr(&self, config: &WeightAwareConfig) -> CsrLayout {
        assert_eq!(self.shape.len(), 2, "CSR only for 2D weight matrices");
        let nrows = self.shape[0];
        let ncols = self.shape[1];
        let bw = self.dtype.byte_width();

        let mut row_ptrs: Vec<u32> = Vec::with_capacity(nrows + 1);
        let mut col_indices: Vec<u32> = Vec::new();
        let mut values: Vec<u8> = Vec::new();

        row_ptrs.push(0);

        for row in 0..nrows {
            for col in 0..ncols {
                let idx = row * ncols + col;
                let offset = idx * bw;
                let val = self.dtype.to_f64(&self.data[offset..offset + bw]);
                if val.abs() >= config.dead_weight_threshold {
                    col_indices.push(col as u32);
                    values.extend_from_slice(&self.data[offset..offset + bw]);
                }
            }
            row_ptrs.push(col_indices.len() as u32);
        }

        let nnz = col_indices.len() as u32;

        CsrLayout {
            row_ptrs,
            col_indices,
            values,
            nrows: nrows as u32,
            ncols: ncols as u32,
            nnz,
            dtype: self.dtype,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WeightMap
// ─────────────────────────────────────────────────────────────────────────────

/// Index of all weight tensors loaded from a safetensors file at compile time.
/// Each entry maps a parameter name to its raw tensor data and metadata.
#[derive(Debug, Clone)]
pub struct WeightMap {
    /// Parameter name -> WeightEntry
    entries: HashMap<String, WeightEntry>,
    /// SHA-256 hash of the entire safetensors file
    file_hash: [u8; 32],
    /// Original file path (for error messages)
    source_path: String,
    /// Total bytes of raw tensor data loaded
    total_bytes: u64,
    /// The file's tensors of a dtype the compiler does not decode: they are
    /// not in `entries`.
    unread: BTreeMap<String, safetensors::Dtype>,
}

/// One tensor of a weights file, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredTensor {
    pub shape: Vec<usize>,
    pub dtype: safetensors::Dtype,
    /// [`tensor_content_hash`] of the stored bytes.
    pub hash: [u8; 32],
}

/// The hash that ties a compiled program to one tensor of its weights file:
/// SHA-256 over the dtype as the file spells it, a zero byte, each dimension
/// as a little-endian u64, and the stored bytes. The runtime computes the
/// same over the file it opens (`nsl-runtime/src/weights_file.rs`).
pub fn tensor_content_hash(dtype_name: &str, shape: &[usize], data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(dtype_name.as_bytes());
    hasher.update([0u8]);
    for dim in shape {
        hasher.update((*dim as u64).to_le_bytes());
    }
    hasher.update(data);
    hasher.finalize().into()
}

/// Every tensor of a weights file as it is stored, by name: shape, dtype and
/// content hash. Read once per build (by the CLI, for [`WeightBinding`]) and
/// shared by every module's compile; it is the file itself, untouched by the
/// passes that edit a [`WeightMap`] (the Mixtral auto-pack renames and merges
/// entries, dead-weight elimination zeroes values).
pub fn read_stored_tensors(path: &Path) -> Result<BTreeMap<String, StoredTensor>, WeightLoadError> {
    let file_bytes = std::fs::read(path)
        .map_err(|e| WeightLoadError::IoError(path.display().to_string(), e))?;
    let tensors = safetensors::SafeTensors::deserialize(&file_bytes)
        .map_err(|e| WeightLoadError::InvalidFormat(e.to_string()))?;
    let mut stored = BTreeMap::new();
    for (name, view) in tensors.tensors() {
        // Every tensor, of any dtype: a parameter named like one the program
        // cannot load must be refused by it, not left at its initializer.
        let dtype = view.dtype();
        let shape: Vec<usize> = view.shape().to_vec();
        // `Display` spells the dtype as the header does.
        let hash = tensor_content_hash(&dtype.to_string(), &shape, view.data());
        stored.insert(name.clone(), StoredTensor { shape, dtype, hash });
    }
    Ok(stored)
}

impl WeightMap {
    /// Load all tensors from a safetensors file into memory.
    /// Computes the SHA-256 hash of the entire file for integrity verification.
    ///
    /// This reuses the `safetensors` crate's `SafeTensors::deserialize()` for parsing
    /// (same approach as `nsl-runtime/src/safetensors_io.rs`), but retains raw bytes
    /// in native dtype instead of converting to f32 -- preserving dtype fidelity for
    /// sparsity analysis and codegen.
    pub fn load(path: &Path) -> Result<Self, WeightLoadError> {
        let file_bytes = std::fs::read(path)
            .map_err(|e| WeightLoadError::IoError(path.display().to_string(), e))?;

        // Compute SHA-256 of entire file
        let mut hasher = Sha256::new();
        hasher.update(&file_bytes);
        let file_hash: [u8; 32] = hasher.finalize().into();

        // Parse using the safetensors crate (same approach as nsl-runtime)
        let tensors = safetensors::SafeTensors::deserialize(&file_bytes)
            .map_err(|e| WeightLoadError::InvalidFormat(e.to_string()))?;

        let mut entries = HashMap::new();
        let mut total_bytes = 0u64;
        let mut unread = BTreeMap::new();

        for (name, view) in tensors.tensors() {
            let Some(dtype) = WeightDType::from_safetensors(view.dtype()) else {
                unread.insert(name.clone(), view.dtype());
                continue;
            };

            let shape: Vec<usize> = view.shape().to_vec();
            let num_elements: usize = if shape.is_empty() {
                1
            } else {
                shape.iter().product()
            };
            let data = view.data().to_vec();
            total_bytes += data.len() as u64;

            entries.insert(
                name.clone(),
                WeightEntry {
                    name: name.clone(),
                    data,
                    shape,
                    dtype,
                    num_elements,
                    sparsity: None,
                    eliminated: false,
                },
            );
        }

        Ok(WeightMap {
            entries,
            file_hash,
            source_path: path.display().to_string(),
            total_bytes,
            unread,
        })
    }

    /// The tensors of the file [`Self::load`] left out, by name, because the
    /// compiler does not decode their dtype.
    pub fn unread(&self) -> &BTreeMap<String, safetensors::Dtype> {
        &self.unread
    }

    /// Retrieve a weight tensor by parameter name (immutable).
    pub fn get(&self, name: &str) -> Option<&WeightEntry> {
        self.entries.get(name)
    }

    /// Retrieve a mutable weight entry for annotation.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut WeightEntry> {
        self.entries.get_mut(name)
    }

    /// Insert (or replace) a weight entry, keeping `total_bytes` consistent.
    pub fn insert(&mut self, entry: WeightEntry) {
        if let Some(old) = self.entries.get(&entry.name) {
            self.total_bytes = self.total_bytes.saturating_sub(old.data.len() as u64);
        }
        self.total_bytes += entry.data.len() as u64;
        self.entries.insert(entry.name.clone(), entry);
    }

    /// Remove a weight entry by name, returning it. Keeps `total_bytes`
    /// consistent. Returns `None` if the entry was not present.
    ///
    /// Used by CPDT Part III v2.6 HF Mixtral packing to consume per-expert
    /// HF source entries after their bytes have been packed into NSL
    /// convention.
    pub fn remove(&mut self, name: &str) -> Option<WeightEntry> {
        let entry = self.entries.remove(name)?;
        self.total_bytes = self.total_bytes.saturating_sub(entry.data.len() as u64);
        Some(entry)
    }

    /// Construct an empty `WeightMap` for tests + library callers that
    /// need to compose entries programmatically (e.g., CPDT Part III v2.6
    /// HF Mixtral packing tests). The `file_hash` is zeroed and
    /// `source_path` is empty — neither field is load-bearing for the
    /// `get` / `insert` / `remove` / `entries` surface.
    pub fn new_for_test() -> Self {
        WeightMap {
            entries: HashMap::new(),
            file_hash: [0u8; 32],
            source_path: String::new(),
            total_bytes: 0,
            unread: BTreeMap::new(),
        }
    }

    /// SHA-256 hash of the original safetensors file.
    pub fn hash(&self) -> &[u8; 32] {
        &self.file_hash
    }

    /// SHA-256 hash as a hex string.
    pub fn hash_hex(&self) -> String {
        self.file_hash
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect()
    }

    /// Total number of parameters across all tensors.
    pub fn total_parameters(&self) -> usize {
        self.entries.values().map(|e| e.num_elements).sum()
    }

    /// Total bytes of raw tensor data.
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Source file path (for diagnostics).
    pub fn source_path(&self) -> &str {
        &self.source_path
    }

    /// Construct a WeightMap directly from entries (used by CEP slicing to build a
    /// derived map). file_hash is zeroed; source_path notes the synthetic origin.
    pub fn from_entries(entries: HashMap<String, WeightEntry>) -> Self {
        let total_bytes = entries.values().map(|e| e.data.len() as u64).sum();
        WeightMap {
            entries,
            file_hash: [0u8; 32],
            source_path: "<cep-sliced>".to_string(),
            total_bytes,
            unread: BTreeMap::new(),
        }
    }

    /// Iterator over all weight names.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(|s| s.as_str())
    }

    /// Number of weight tensors.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Immutable iterator over all entries.
    pub fn entries(&self) -> impl Iterator<Item = (&String, &WeightEntry)> {
        self.entries.iter()
    }
}

impl Default for WeightMap {
    /// Constructs an empty `WeightMap` (no tensors loaded).
    /// Used as a sentinel when no weights file was provided at compile time —
    /// e.g., `wggo_prune::run()` requires `&WeightMap` but the caller may not
    /// have weights available (inference-only builds, unit tests).
    fn default() -> Self {
        WeightMap {
            entries: HashMap::new(),
            file_hash: [0u8; 32],
            source_path: String::new(),
            total_bytes: 0,
            unread: BTreeMap::new(),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Constant Folding
// ─────────────────────────────────────────────────────────────────────────────

/// Result of attempting to constant-fold a tensor expression.
#[derive(Debug)]
pub enum FoldResult {
    /// Expression was fully folded to a known constant tensor
    Constant(ConstTensor),
    /// Expression depends on runtime input -- cannot fold
    Runtime,
    /// Expression was partially folded (some operands known)
    Partial {
        /// Which operands are known constants (0-indexed)
        known_operands: Vec<usize>,
        /// Whether the expression was simplified
        simplified: bool,
    },
}

/// A tensor with fully known values at compile time.
#[derive(Debug, Clone)]
pub struct ConstTensor {
    pub data: Vec<u8>,
    pub shape: Vec<usize>,
    pub dtype: WeightDType,
}

/// Statistics from the constant folding and dead weight passes.
#[derive(Debug, Default)]
pub struct FoldStats {
    /// Number of expressions evaluated at compile time
    pub folded_ops: usize,
    /// Number of expressions that remain runtime-dependent
    pub runtime_ops: usize,
    /// Number of dead weight eliminations (individual elements)
    pub dead_weights_eliminated: usize,
    /// Number of sparse kernels annotated
    pub sparse_kernels: usize,
    /// Bytes of weight data eliminated
    pub bytes_eliminated: u64,
}

/// The constant propagation pass.
pub struct ConstantFolder<'a> {
    /// Weight map providing known weight values (used by future complex folding passes)
    // Held for the folding passes that will read known weight values; the
    // folder is constructed with it today and consults only `stats`.
    #[allow(dead_code)]
    weight_map: &'a WeightMap,
    /// Statistics for reporting
    pub stats: FoldStats,
}

impl<'a> ConstantFolder<'a> {
    pub fn new(weight_map: &'a WeightMap) -> Self {
        Self {
            weight_map,
            stats: FoldStats::default(),
        }
    }

    /// Attempt to constant-fold a matmul: C = A @ B.
    /// If both A and B are known constants, compute C at compile time.
    /// If only one operand is known, return Partial.
    pub fn fold_matmul(&mut self, lhs: &FoldResult, rhs: &FoldResult) -> FoldResult {
        match (lhs, rhs) {
            (FoldResult::Constant(a), FoldResult::Constant(b)) => match self.compute_matmul(a, b) {
                Some(c) => {
                    self.stats.folded_ops += 1;
                    FoldResult::Constant(c)
                }
                None => {
                    self.stats.runtime_ops += 1;
                    FoldResult::Runtime
                }
            },
            (FoldResult::Runtime, FoldResult::Constant(_)) => {
                // Input is runtime, weight is known -- annotate for sparsity but cannot fold
                FoldResult::Partial {
                    known_operands: vec![1],
                    simplified: false,
                }
            }
            (FoldResult::Constant(_), FoldResult::Runtime) => FoldResult::Partial {
                known_operands: vec![0],
                simplified: false,
            },
            _ => FoldResult::Runtime,
        }
    }

    /// Attempt to constant-fold element-wise addition: C = A + B.
    pub fn fold_add(&mut self, lhs: &FoldResult, rhs: &FoldResult) -> FoldResult {
        match (lhs, rhs) {
            (FoldResult::Constant(a), FoldResult::Constant(b)) => {
                match self.compute_elementwise_add(a, b) {
                    Some(c) => {
                        self.stats.folded_ops += 1;
                        FoldResult::Constant(c)
                    }
                    None => {
                        self.stats.runtime_ops += 1;
                        FoldResult::Runtime
                    }
                }
            }
            _ => {
                self.stats.runtime_ops += 1;
                FoldResult::Runtime
            }
        }
    }

    /// Compute matmul of two constant tensors at compile time: 2-D
    /// `[M, K] x [K, N] -> [M, N]`, or `None` (the operation stays at run
    /// time) for anything else.
    ///
    /// The result is f64 whatever the operands' dtype: it stands for the
    /// product the program would compute from the loaded parameters, whose
    /// dtype is the model's, not the file's (a BF16 file loads into f32
    /// fields), so the program converts it to the operands' dtype and device
    /// when it runs. Rounding it to the file's dtype here would lose that
    /// precision, and labelling 2-byte data as f32 read garbage.
    fn compute_matmul(&self, a: &ConstTensor, b: &ConstTensor) -> Option<ConstTensor> {
        if a.shape.len() != 2 || b.shape.len() != 2 || a.shape[1] != b.shape[0] {
            return None;
        }
        let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
        let (bw_a, bw_b) = (a.dtype.byte_width(), b.dtype.byte_width());
        if a.data.len() < m * k * bw_a || b.data.len() < k * n * bw_b {
            return None;
        }
        let mut result = Vec::with_capacity(m * n * 8);
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for p in 0..k {
                    let a_val = a.dtype.to_f64(&a.data[(i * k + p) * bw_a..(i * k + p + 1) * bw_a]);
                    let b_val = b.dtype.to_f64(&b.data[(p * n + j) * bw_b..(p * n + j + 1) * bw_b]);
                    sum += a_val * b_val;
                }
                result.extend_from_slice(&sum.to_le_bytes());
            }
        }
        Some(ConstTensor { data: result, shape: vec![m, n], dtype: WeightDType::F64 })
    }

    /// Element-wise sum of two constant tensors of the same shape, in f64
    /// (see [`Self::compute_matmul`]), or `None` when the shapes differ: a
    /// broadcast (`[4, 4] + [4]`) is left to the runtime, which implements it.
    fn compute_elementwise_add(&self, a: &ConstTensor, b: &ConstTensor) -> Option<ConstTensor> {
        if a.shape != b.shape {
            return None;
        }
        let num_elements: usize = a.shape.iter().product();
        let (bw_a, bw_b) = (a.dtype.byte_width(), b.dtype.byte_width());
        if a.data.len() < num_elements * bw_a || b.data.len() < num_elements * bw_b {
            return None;
        }
        let mut result = Vec::with_capacity(num_elements * 8);
        for i in 0..num_elements {
            let a_val = a.dtype.to_f64(&a.data[i * bw_a..(i + 1) * bw_a]);
            let b_val = b.dtype.to_f64(&b.data[i * bw_b..(i + 1) * bw_b]);
            result.extend_from_slice(&(a_val + b_val).to_le_bytes());
        }
        Some(ConstTensor { data: result, shape: a.shape.clone(), dtype: WeightDType::F64 })
    }
}

/// Write an f64 value back to a byte buffer in the target dtype.
pub fn write_f64_as_dtype(val: f64, dtype: WeightDType, buf: &mut [u8]) {
    match dtype {
        WeightDType::F32 => {
            let bytes = (val as f32).to_le_bytes();
            buf[..4].copy_from_slice(&bytes);
        }
        WeightDType::F16 => {
            let bytes = half::f16::from_f64(val).to_le_bytes();
            buf[..2].copy_from_slice(&bytes);
        }
        WeightDType::BF16 => {
            let bytes = half::bf16::from_f64(val).to_le_bytes();
            buf[..2].copy_from_slice(&bytes);
        }
        WeightDType::F64 => {
            buf[..8].copy_from_slice(&val.to_le_bytes());
        }
        WeightDType::Bool => {
            buf[0] = u8::from(val != 0.0);
        }
        // Float-to-integer `as` saturates at the type's range.
        WeightDType::I8 => buf[0] = val.round() as i8 as u8,
        WeightDType::U8 => buf[0] = val.round() as u8,
        WeightDType::I16 => buf[..2].copy_from_slice(&(val.round() as i16).to_le_bytes()),
        WeightDType::U16 => buf[..2].copy_from_slice(&(val.round() as u16).to_le_bytes()),
        WeightDType::I32 => buf[..4].copy_from_slice(&(val.round() as i32).to_le_bytes()),
        WeightDType::U32 => buf[..4].copy_from_slice(&(val.round() as u32).to_le_bytes()),
        WeightDType::I64 => buf[..8].copy_from_slice(&(val.round() as i64).to_le_bytes()),
        WeightDType::U64 => buf[..8].copy_from_slice(&(val.round() as u64).to_le_bytes()),
        WeightDType::F8E4M3 | WeightDType::F8E5M2 => {
            // FP8: clamp and scale back
            buf[0] = (val * 127.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Dead Weight Elimination
// ─────────────────────────────────────────────────────────────────────────────

/// Dead weight elimination pass.
pub struct DeadWeightEliminator<'a> {
    config: &'a WeightAwareConfig,
}

impl<'a> DeadWeightEliminator<'a> {
    pub fn new(config: &'a WeightAwareConfig) -> Self {
        Self { config }
    }

    /// Analyze a weight entry and zero out near-dead elements.
    /// Returns the number of elements eliminated.
    pub fn eliminate(&self, entry: &mut WeightEntry) -> usize {
        let bw = entry.dtype.byte_width();
        let mut eliminated = 0usize;

        for i in 0..entry.num_elements {
            let offset = i * bw;
            let val = entry.dtype.to_f64(&entry.data[offset..offset + bw]);
            if val.abs() < self.config.dead_weight_threshold {
                // Zero out the element in the data buffer
                for byte in &mut entry.data[offset..offset + bw] {
                    *byte = 0;
                }
                eliminated += 1;
            }
        }

        if eliminated > 0 {
            // Mark as eliminated if more than half the elements were pruned
            entry.eliminated = eliminated > entry.num_elements / 2;
        }

        eliminated
    }

    /// Check if an entire layer (weight matrix) is near-identity.
    /// A square matrix W is near-identity if max(|W - I|) < identity_threshold.
    pub fn is_near_identity(&self, entry: &WeightEntry, threshold: f64) -> bool {
        if entry.shape.len() != 2 || entry.shape[0] != entry.shape[1] {
            return false;
        }
        let n = entry.shape[0];
        let bw = entry.dtype.byte_width();

        for row in 0..n {
            for col in 0..n {
                let idx = row * n + col;
                let val = entry.dtype.to_f64(&entry.data[idx * bw..(idx + 1) * bw]);
                let expected = if row == col { 1.0 } else { 0.0 };
                if (val - expected).abs() > threshold {
                    return false;
                }
            }
        }

        true
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// SparsityHint (consumed by codegen)
// ─────────────────────────────────────────────────────────────────────────────

/// Hint attached to a matmul operation: whether a weight operand is at or
/// above the sparse threshold. Recorded and read by nothing; the matmul is
/// dense in both cases.
#[derive(Debug, Clone)]
pub enum SparsityHint {
    /// Weight matrix is dense enough for standard matmul kernel.
    Dense,
    /// Weight matrix is at or above the sparse threshold. Annotation only.
    Sparse {
        /// Weight name in the WeightMap
        weight_name: String,
        /// Number of non-zero elements
        nnz: u32,
        /// Original dense dimensions
        nrows: u32,
        ncols: u32,
        /// Sparsity fraction (for logging/diagnostics)
        sparsity: f64,
    },
}

// ─────────────────────────────────────────────────────────────────────────────
// WeightIntegrity
// ─────────────────────────────────────────────────────────────────────────────

/// SHA-256 hash of the weight file, embedded in the binary for runtime verification.
#[derive(Debug, Clone)]
pub struct WeightIntegrity {
    /// SHA-256 hash of the safetensors file used during compilation
    pub compile_hash: [u8; 32],
    /// Hex-encoded hash string
    pub hash_hex: String,
}

impl WeightIntegrity {
    pub fn new(hash: [u8; 32]) -> Self {
        let hash_hex = hash.iter().map(|b| format!("{:02x}", b)).collect();
        Self {
            compile_hash: hash,
            hash_hex,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Binding a program to its weights file
// ─────────────────────────────────────────────────────────────────────────────
//
// A rewrite that depends on a weight's VALUES (folding a product of two
// weights into a constant, dropping a matmul by a near-identity weight,
// embedding a one-element weight as an immediate) is right only if the
// program runs with exactly those values. Three things make that true:
//
//   1. `-w` loads the file into the model: every constructor copies the
//      file's tensor into each field the file names.
//   2. Only a parameter that nothing writes afterwards is specialized on
//      ([`WeightWriteFacts`]). A trained, assigned or reloaded parameter is
//      loaded and left alone.
//   3. The program records the content hash of every tensor it may have
//      specialized on, and at startup refuses a file in which one differs.
//
// These passes used to key on the field name and assume the model held the
// file's values, while the model still held its initializer: a `[4, 4]`
// weight of twos compiled against an identity file printed `x` for
// `x @ self.w`.

/// What a whole program does to model parameters after they are loaded, as
/// far as the weight-aware rewrites need to know. Built by
/// [`analyze_weight_writes`] over every module of the program; everything
/// it cannot rule out counts as a write.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WeightWriteFacts {
    /// Why every parameter counts as written, when something in the program
    /// can write parameters it does not name: a train or distill block, a
    /// `quant` block, `model_load`, or an in-place tensor operation.
    pub all_written: Option<String>,
    /// Fields assigned somewhere in the program (`m.w = ...`,
    /// `self.w += ...`), by field name, with the reason to report. By name
    /// alone: an assignment to `w` of one class counts for every class.
    pub written_fields: BTreeMap<String, String>,
}

impl WeightWriteFacts {
    /// Why the parameter a weight key names (`Class.field`, `field`, or a
    /// dotted path ending in the field) may be written after loading, or
    /// `None` when nothing in the program writes it.
    pub fn written(&self, key: &str) -> Option<&str> {
        if let Some(reason) = &self.all_written {
            return Some(reason);
        }
        let field = key.rsplit('.').next().unwrap_or(key);
        self.written_fields.get(field).map(String::as_str)
    }
}

/// Whether a call by this name writes a tensor argument in place. The same
/// rule the training analysis uses (`is_inplace_mutator` in `stmt.rs`):
/// `copy_data`, `copy_` and the `*_inplace` family are NSL's only in-place
/// tensor operations.
fn writes_in_place(name: &str) -> bool {
    matches!(name, "copy_data" | "copy_") || name.ends_with("_inplace")
}

/// Find everything in `modules` that can write a model parameter after the
/// model is constructed. `resolve` turns a symbol into its name.
pub fn analyze_weight_writes(
    modules: &[&nsl_ast::Module],
    resolve: &dyn Fn(nsl_ast::Symbol) -> String,
) -> WeightWriteFacts {
    use nsl_ast::expr::{Expr, ExprKind};
    use nsl_ast::stmt::{Stmt, StmtKind};
    use nsl_ast::visitor::{walk_expr, walk_stmt, Visitor};

    struct Scan<'a> {
        resolve: &'a dyn Fn(nsl_ast::Symbol) -> String,
        facts: WeightWriteFacts,
        /// How direct the reported reason is; a more direct one replaces it.
        rank: u8,
    }
    impl Scan<'_> {
        /// Everything is written. Of several reasons the most direct is the
        /// one reported: a train block before the `copy_data` inside the
        /// optimizer it imports.
        fn all(&mut self, rank: u8, reason: &str) {
            if self.facts.all_written.is_none() || rank > self.rank {
                self.facts.all_written = Some(reason.to_string());
                self.rank = rank;
            }
        }
        /// The field an assignment target writes: `<expr>.field`, or an
        /// element of it.
        fn assigned_field(&self, target: &Expr) -> Option<String> {
            match &target.kind {
                ExprKind::MemberAccess { member, .. } => Some((self.resolve)(*member)),
                ExprKind::Subscript { object, .. } => self.assigned_field(object),
                ExprKind::Paren(inner) => self.assigned_field(inner),
                _ => None,
            }
        }
    }
    impl Visitor for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match &stmt.kind {
                StmtKind::TrainBlock(_) => self.all(3, "the program has a train block, which updates parameters"),
                StmtKind::DistillBlock(_) => {
                    self.all(3, "the program has a distill block, which updates parameters")
                }
                StmtKind::QuantBlock(_) => {
                    self.all(3, "the program has a quant block, which rewrites parameters")
                }
                // Not a write, but a rewrite on a parameter's values would
                // take the operation out of the graph `grad` differentiates
                // (a dropped `x @ W` gives W no gradient), in the block and
                // in every function it calls.
                StmtKind::GradBlock(_) => self.all(
                    3,
                    "the program has a grad block, which differentiates through the forward \
                     pass; a rewrite on a parameter's values would drop its gradient",
                ),
                StmtKind::Decorated { decorators, .. }
                    if decorators.iter().any(|d| {
                        d.name.last().is_some_and(|s| (self.resolve)(*s) == "quantize")
                    }) =>
                {
                    self.all(
                        2,
                        "a model has @quantize, which may store its parameters quantized",
                    )
                }
                StmtKind::Assign { target, .. } => {
                    if let Some(field) = self.assigned_field(target) {
                        self.facts
                            .written_fields
                            .entry(field.clone())
                            .or_insert_with(|| format!("the program assigns to a field named '{field}'"));
                    } else if matches!(target.kind, ExprKind::Subscript { .. }) {
                        // `t[i] = v` stores into `t` in place, and `t` may be
                        // a parameter under another name (`let t = m.w`).
                        self.all(
                            0,
                            "the program assigns to an element of a variable, which may be a \
                             parameter under another name",
                        );
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if let ExprKind::Call { callee, .. } = &expr.kind {
                let name = match &callee.kind {
                    ExprKind::Ident(sym) => Some((self.resolve)(*sym)),
                    ExprKind::MemberAccess { member, .. } => Some((self.resolve)(*member)),
                    _ => None,
                };
                if let Some(name) = name {
                    // `model_load(m, path)` and `from_hf(repo, m)` store a
                    // checkpoint into the model's parameter slots. (The
                    // runtime has no other entry point that writes a model's
                    // parameters outside a train/distill/quant block: the
                    // rest copy them unchanged, to a device or a server.)
                    if matches!(name.as_str(), "model_load" | "from_hf") {
                        self.all(2, &format!("the program calls {name}, which overwrites parameters"));
                    } else if writes_in_place(&name) {
                        self.all(1, &format!("the program calls {name}, which writes a tensor in place"));
                    }
                }
            }
            walk_expr(self, expr);
        }
    }

    let mut scan = Scan { resolve, facts: WeightWriteFacts::default(), rank: 0 };
    for module in modules {
        scan.visit_module(module);
    }
    scan.facts
}

/// The request that a program run with its weights file's values: `-w` on a
/// build that produces something to run. Without it the file is an input to
/// planners only: nothing is loaded and no value-dependent rewrite is made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightBinding {
    /// The file, as an absolute path: the program opens it when it starts.
    pub path: std::path::PathBuf,
    /// What the program writes after loading.
    pub writes: WeightWriteFacts,
    /// The file's tensors ([`read_stored_tensors`]).
    pub stored: std::sync::Arc<BTreeMap<String, StoredTensor>>,
}

/// The names and hashes a program checks at startup, encoded for
/// `nsl_weights_bind`: for each tensor a little-endian u32 name length, the
/// name, and the 32-byte [`tensor_content_hash`].
pub fn encode_weight_expectations(expectations: &[(String, [u8; 32])]) -> Vec<u8> {
    let mut table = Vec::new();
    for (name, hash) in expectations {
        table.extend_from_slice(&(name.len() as u32).to_le_bytes());
        table.extend_from_slice(name.as_bytes());
        table.extend_from_slice(hash);
    }
    table
}

/// A short digest of the expectations for the execution fingerprint: the
/// first 8 bytes, in hex, of the SHA-256 of the encoded table.
pub fn weight_expectations_digest(expectations: &[(String, [u8; 32])]) -> String {
    let hash: [u8; 32] = Sha256::digest(encode_weight_expectations(expectations)).into();
    hash[..8].iter().map(|b| format!("{b:02x}")).collect()
}

// ─────────────────────────────────────────────────────────────────────────────
// Weight Analysis Report
// ─────────────────────────────────────────────────────────────────────────────

/// Cloned weight entry fields used for analysis without mutating the original WeightMap.
type AnalysisEntry = (String, Vec<u8>, Vec<usize>, WeightDType, usize);

/// Run the full weight analysis pass and print a report to stderr.
/// This is invoked by `nsl check --weight-analysis`.
///
/// CRITICAL FIX: takes `&WeightMap` (immutable) and clones data internally
/// for analysis, to avoid mutating the caller's weight map.
pub fn print_weight_analysis_report(weight_map: &WeightMap, config: &WeightAwareConfig) {
    nsl_log::nsl_log!(INFO, "weight-aware", "");
    nsl_log::nsl_log!(INFO, "weight-aware", "Weight Analysis Report for {}:", weight_map.source_path());
    nsl_log::nsl_log!(INFO, "weight-aware", 
        "  Total parameters: {}",
        format_number(weight_map.total_parameters())
    );
    nsl_log::nsl_log!(INFO, "weight-aware", "  Total size: {}", format_bytes(weight_map.total_bytes()));
    nsl_log::nsl_log!(INFO, "weight-aware", "  Weight file SHA-256: {}", weight_map.hash_hex());
    nsl_log::nsl_log!(INFO, "weight-aware", "  Tensors: {}", weight_map.len());
    nsl_log::nsl_log!(INFO, "weight-aware", "");

    let mut sparse_count = 0usize;
    let mut dead_count = 0usize;
    let mut total_near_zero = 0usize;
    let mut total_elements = 0usize;

    // Clone entry data for analysis to avoid mutating the original WeightMap
    let mut analysis_entries: Vec<AnalysisEntry> = weight_map
        .entries()
        .map(|(name, entry)| {
            (
                name.clone(),
                entry.data.clone(),
                entry.shape.clone(),
                entry.dtype,
                entry.num_elements,
            )
        })
        .collect();

    nsl_log::nsl_log!(INFO, "weight-aware", "  Per-tensor sparsity:");
    for (name, data, shape, dtype, num_elements) in &mut analysis_entries {
        total_elements += *num_elements;

        // Create a temporary WeightEntry for analysis
        let mut temp_entry = WeightEntry {
            name: name.clone(),
            data: std::mem::take(data),
            shape: shape.clone(),
            dtype: *dtype,
            num_elements: *num_elements,
            sparsity: None,
            eliminated: false,
        };

        let info = temp_entry.analyze_sparsity(config);
        total_near_zero += info.near_zero_count;

        // What the tensor IS, not what is generated for it: every matmul
        // is the dense kernel. This line used to read "(SPARSE kernel)".
        let kernel_label = if info.use_sparse_kernel {
            sparse_count += 1;
            "at or above the sparse threshold"
        } else {
            "below the sparse threshold"
        };

        nsl_log::nsl_log!(INFO, "weight-aware", 
            "    {}: {:>5.1}% near-zero ({})  [shape: {:?}, dtype: {:?}]",
            name,
            info.near_zero_fraction * 100.0,
            kernel_label,
            shape,
            dtype,
        );

        // Dead weight analysis on the clone
        if config.dead_weight_elim {
            let eliminator = DeadWeightEliminator::new(config);
            let count = eliminator.eliminate(&mut temp_entry);
            dead_count += count;
        }

        // Put data back for completeness
        *data = temp_entry.data;
    }
    for (name, dtype) in weight_map.unread() {
        nsl_log::nsl_log!(INFO, "weight-aware", "    {}: not analyzed (dtype: {})", name, dtype);
    }

    nsl_log::nsl_log!(INFO, "weight-aware", "");
    nsl_log::nsl_log!(INFO, "weight-aware", "  Summary:");
    nsl_log::nsl_log!(INFO, "weight-aware", 
        "    Global near-zero fraction: {:.1}%",
        if total_elements > 0 {
            total_near_zero as f64 / total_elements as f64 * 100.0
        } else {
            0.0
        }
    );
    nsl_log::nsl_log!(INFO, "weight-aware", 
        "    Tensors at or above the sparse threshold: {}/{} (all matmuls are dense)",
        sparse_count,
        analysis_entries.len()
    );
    if config.dead_weight_elim {
        nsl_log::nsl_log!(INFO, "weight-aware", 
            "    Dead weights eliminated: {} (threshold: {:e})",
            format_number(dead_count),
            config.dead_weight_threshold
        );
    }
    nsl_log::nsl_log!(INFO, "weight-aware", "");
}

fn format_number(n: usize) -> String {
    let s = n.to_string();
    let mut result = String::new();
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            result.push(',');
        }
        result.push(ch);
    }
    result.chars().rev().collect()
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1_073_741_824 {
        format!("{:.2} GB", bytes as f64 / 1_073_741_824.0)
    } else if bytes >= 1_048_576 {
        format!("{:.2} MB", bytes as f64 / 1_048_576.0)
    } else if bytes >= 1024 {
        format!("{:.2} KB", bytes as f64 / 1024.0)
    } else {
        format!("{} bytes", bytes)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap as StdHashMap;
    use std::io::Write;

    fn writes_of(source: &str) -> WeightWriteFacts {
        let mut interner = nsl_lexer::Interner::new();
        let (tokens, _) = nsl_lexer::tokenize(source, nsl_errors::FileId(0), &mut interner);
        let parsed = nsl_parser::parse(&tokens, &mut interner);
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        let resolve = |sym: nsl_ast::Symbol| interner.resolve(sym.0).unwrap_or("").to_string();
        analyze_weight_writes(&[&parsed.module], &resolve)
    }

    const MODEL: &str = "model Toy:\n    w: Tensor = ones([4, 4])\n    v: Tensor = ones([4])\n\n    fn forward(self, x: Tensor) -> Tensor:\n        return x @ self.w + self.v\n\n";

    /// A program that only reads its parameters writes none of them.
    #[test]
    fn a_program_that_only_runs_the_model_writes_nothing() {
        let facts = writes_of(&format!("{MODEL}let m = Toy()\nlet y = m.forward(ones([2, 4]))\nprint(m.w.sum())\n"));
        assert_eq!(facts, WeightWriteFacts::default());
        assert_eq!(facts.written("Toy.w"), None);
        assert_eq!(facts.written("w"), None);
    }

    /// An assignment to a field, plain or compound, to the whole tensor or
    /// to an element, by a variable or by `self`, writes that field (of
    /// every class: the match is by field name) and no other.
    #[test]
    fn an_assignment_writes_the_field_it_names() {
        for assignment in [
            "let m = Toy()\nm.w = zeros([4, 4])\n",
            "let m = Toy()\nm.w += ones([4, 4])\n",
            "let m = Toy()\nm.w[0] = zeros([4])\n",
        ] {
            let facts = writes_of(&format!("{MODEL}{assignment}"));
            assert_eq!(facts.all_written, None, "{assignment}");
            assert!(facts.written("Toy.w").is_some_and(|r| r.contains("'w'")), "{assignment}");
            assert!(facts.written("Other.w").is_some(), "{assignment}");
            assert_eq!(facts.written("Toy.v"), None, "{assignment}");
        }
        let in_method = "model Toy:\n    w: Tensor = ones([4, 4])\n\n    fn reset(self):\n        self.w = zeros([4, 4])\n";
        assert!(writes_of(in_method).written("w").is_some());
    }

    /// Anything that can write parameters it does not name writes them all.
    #[test]
    fn training_reloading_and_in_place_operations_write_every_parameter() {
        let train = format!(
            "{MODEL}let m = Toy()\ntrain(model = m, epochs = 1):\n    optimizer: SGD(lr = 0.1)\n    step(batch):\n        let loss = mean(m.forward(ones([2, 4])))\n"
        );
        for (program, word) in [
            (train, "train block"),
            (format!("{MODEL}let m = Toy()\nmodel_load(m, \"a.nslm\")\n"), "model_load"),
            (format!("{MODEL}let m = Toy()\nlet t = m.w\ncopy_data(t, zeros([4, 4]))\n"), "copy_data"),
            (format!("{MODEL}fn bump(t: Tensor):\n    add_inplace(t, ones([4, 4]))\n"), "add_inplace"),
            (format!("{MODEL}fn clear(t: Tensor):\n    zero_inplace(t)\n"), "zero_inplace"),
            (format!("{MODEL}fn scale(t: Tensor):\n    mul_inplace(t, t)\n"), "mul_inplace"),
            (format!("{MODEL}let m = Toy()\nlet t = m.v\nt[0] = 5.0\n"), "element of a variable"),
            (format!("{MODEL}let m = Toy()\nfrom_hf(\"org/x\", m)\n"), "from_hf"),
            (
                format!("{MODEL}let m = Toy()\nlet (loss, g) = grad(m.w):\n    let l = mean(m.forward(ones([2, 4])))\n"),
                "grad block",
            ),
            (
                "@quantize(dtype=\"awq4\")\nmodel Toy:\n    w: Tensor = ones([4, 4])\n\nlet m = Toy()\n".to_string(),
                "@quantize",
            ),
            (
                format!("{MODEL}kernel bump(a, out):\n    let i = thread_id()\n    out[i] = a[i]\n"),
                "element of a variable",
            ),
        ] {
            let facts = writes_of(&program);
            assert!(
                facts.all_written.as_deref().is_some_and(|r| r.contains(word)),
                "{word}: {facts:?}"
            );
            assert!(facts.written("Toy.v").is_some(), "{word}");
        }
    }

    /// Of several reasons the most direct is reported, wherever it comes in
    /// the program: the optimizer a train block imports calls `copy_data`,
    /// and "the program calls copy_data" would send the reader looking for
    /// a call they did not write.
    #[test]
    fn a_train_block_is_the_reason_reported_over_an_in_place_call() {
        let program = format!(
            "{MODEL}fn step_like(t: Tensor):\n    copy_data(t, t)\n\nlet m = Toy()\ntrain(model = m, epochs = 1):\n    optimizer: SGD(lr = 0.1)\n    step(batch):\n        let loss = mean(m.forward(ones([2, 4])))\n\nfn later(t: Tensor):\n    zero_inplace(t)\n"
        );
        let facts = writes_of(&program);
        assert!(facts.all_written.as_deref().is_some_and(|r| r.contains("train block")), "{facts:?}");
    }

    /// The table the program checks at startup, byte for byte: per tensor a
    /// u32 name length, the name, the 32-byte hash.
    #[test]
    fn the_expectation_table_is_length_name_hash() {
        let table = encode_weight_expectations(&[("ab".to_string(), [7u8; 32])]);
        let mut want = vec![2u8, 0, 0, 0, b'a', b'b'];
        want.extend_from_slice(&[7u8; 32]);
        assert_eq!(table, want);
        assert_eq!(weight_expectations_digest(&[]).len(), 16);
    }

    /// The content hash of `[1.0f32, 2.0]` stored as F32 with shape [2],
    /// against Python's hashlib:
    ///   sha256(b"F32" + b"\0" + (2).to_bytes(8, "little")
    ///          + struct.pack("<2f", 1.0, 2.0))
    /// The runtime's test (`weights_file.rs`) holds its own hash to the same
    /// literal, so the two sides cannot drift apart.
    #[test]
    fn the_tensor_content_hash_is_the_documented_one() {
        let data: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let hex: String =
            tensor_content_hash("F32", &[2], &data).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "6774455a26a851dd86ea91ff83c714320b9746d476d63204492fb74fa11d32b3");
    }

    /// The stored table gives each tensor of the file its shape, dtype and
    /// content hash.
    #[test]
    fn the_stored_table_describes_the_file() {
        let tmp = write_temp_safetensors("w", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let table = read_stored_tensors(tmp.as_ref()).unwrap();
        assert_eq!(table.len(), 1);
        let stored = &table["w"];
        assert_eq!(
            (stored.shape.as_slice(), stored.dtype),
            (&[2usize, 2][..], safetensors::Dtype::F32)
        );
        let data: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(stored.hash, tensor_content_hash("F32", &[2, 2], &data));
    }

    /// A file is read whatever dtypes it holds: every dtype of whole-byte
    /// real values is decoded, the others are listed as not analyzed, and
    /// `-w` records all of them under the dtype as the header spells it. One
    /// int64 `position_ids` used to fail the whole build.
    #[test]
    fn no_dtype_makes_a_file_unreadable() {
        use safetensors::Dtype as ST;
        fn le<const N: usize>(values: [[u8; N]; 2]) -> Vec<u8> {
            values.concat()
        }
        // Two elements of each dtype, and their values where it is decoded.
        let cases: Vec<(ST, Vec<u8>, Option<[f64; 2]>)> = vec![
            (ST::BOOL, vec![0, 1], Some([0.0, 1.0])),
            (ST::U8, vec![0, 200], Some([0.0, 200.0])),
            (ST::I8, vec![0xFE, 5], Some([-2.0, 5.0])),
            (ST::I16, le([(-300i16).to_le_bytes(), 7i16.to_le_bytes()]), Some([-300.0, 7.0])),
            (ST::U16, le([60000u16.to_le_bytes(), 1u16.to_le_bytes()]), Some([60000.0, 1.0])),
            (ST::I32, le([(-3i32).to_le_bytes(), 70000i32.to_le_bytes()]), Some([-3.0, 70000.0])),
            (ST::U32, le([3_000_000_000u32.to_le_bytes(), 1u32.to_le_bytes()]), Some([3e9, 1.0])),
            (ST::I64, le([(-5i64).to_le_bytes(), 16_777_217i64.to_le_bytes()]), Some([-5.0, 16_777_217.0])),
            (ST::U64, le([1u64.to_le_bytes(), (1u64 << 40).to_le_bytes()]), Some([1.0, 1_099_511_627_776.0])),
            (ST::F16, le([half::f16::ONE.to_le_bytes(), half::f16::NEG_ONE.to_le_bytes()]), Some([1.0, -1.0])),
            (ST::BF16, le([half::bf16::ONE.to_le_bytes(), half::bf16::NEG_ONE.to_le_bytes()]), Some([1.0, -1.0])),
            (ST::F32, le([1.5f32.to_le_bytes(), (-2.0f32).to_le_bytes()]), Some([1.5, -2.0])),
            (ST::F64, le([0.25f64.to_le_bytes(), 4.0f64.to_le_bytes()]), Some([0.25, 4.0])),
            (ST::F8_E4M3, vec![0x38, 0xC4], Some([1.0, -3.0])),
            (ST::F8_E5M2, vec![0x3C, 0xC0], Some([1.0, -2.0])),
            (ST::F4, vec![0xE2], None),
            (ST::C64, vec![0; 16], None),
        ];
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = cases
            .iter()
            .map(|(dtype, bytes, _)| {
                let view = safetensors::tensor::TensorView::new(*dtype, vec![2], bytes).unwrap();
                (dtype.to_string(), view)
            })
            .collect();
        let file = safetensors::serialize(views, None).unwrap();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), &file).unwrap();

        let header_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&file[8..8 + header_len]).unwrap();
        let map = WeightMap::load(tmp.path()).unwrap();
        let stored = read_stored_tensors(tmp.path()).unwrap();
        assert_eq!(stored.len(), cases.len());

        for (dtype, bytes, values) in &cases {
            let name = dtype.to_string();
            // What the runtime hashes is the header's own spelling.
            let spelled = header[&name]["dtype"].as_str().unwrap();
            assert_eq!(stored[&name].dtype, *dtype, "{name}");
            assert_eq!(stored[&name].hash, tensor_content_hash(spelled, &[2], bytes), "{name}");

            let Some(values) = values else {
                assert!(map.get(&name).is_none(), "{name}");
                assert_eq!(map.unread().get(&name), Some(dtype));
                continue;
            };
            let entry = map.get(&name).unwrap_or_else(|| panic!("{name} was not read"));
            assert_eq!(entry.data, *bytes, "{name}");
            assert_eq!(entry.dtype.safetensors_name(), spelled);
            let width = entry.dtype.byte_width();
            let decoded: Vec<f64> =
                entry.data.chunks(width).map(|b| entry.dtype.to_f64(b)).collect();
            assert_eq!(decoded, values, "{name}");
            // The writer is the decoder's inverse. (Not for FP8, whose
            // writer does not encode the format.)
            if !matches!(dtype, ST::F8_E4M3 | ST::F8_E5M2) {
                let mut written = vec![0u8; bytes.len()];
                for (value, out) in values.iter().zip(written.chunks_mut(width)) {
                    write_f64_as_dtype(*value, entry.dtype, out);
                }
                assert_eq!(written, *bytes, "{name}");
            }
        }
        assert_eq!(map.unread().len(), 2);
    }

    /// 8-bit floats decode as floats. The values are worked out from the
    /// formats' definitions: sign, biased exponent (bias 7 for E4M3, 15 for
    /// E5M2), mantissa. The old decode was `byte / 127`.
    #[test]
    fn fp8_bytes_decode_as_floating_point() {
        let e4m3 = |b: u8| WeightDType::F8E4M3.to_f64(&[b]);
        assert_eq!(e4m3(0x00), 0.0);
        // 0x80 is negative zero; it used to read as 128 / 127 = 1.008.
        assert_eq!(e4m3(0x80), 0.0);
        assert!(e4m3(0x80).is_sign_negative());
        assert_eq!(e4m3(0x38), 1.0); // 0 0111 000
        assert_eq!(e4m3(0xB8), -1.0);
        assert_eq!(e4m3(0x3C), 1.5); // 0 0111 100
        assert_eq!(e4m3(0xC4), -3.0); // 1 1000 100 = -(1.5 × 2)
        assert_eq!(e4m3(0x08), 0.015625); // smallest normal, 2⁻⁶
        assert_eq!(e4m3(0x01), 0.001953125); // smallest subnormal, 2⁻⁹
        assert_eq!(e4m3(0x7E), 448.0); // largest: 1.75 × 2⁸
        assert!(e4m3(0x7F).is_nan() && e4m3(0xFF).is_nan());

        let e5m2 = |b: u8| WeightDType::F8E5M2.to_f64(&[b]);
        assert_eq!(e5m2(0x00), 0.0);
        assert!(e5m2(0x80) == 0.0 && e5m2(0x80).is_sign_negative());
        assert_eq!(e5m2(0x3C), 1.0); // 0 01111 00
        assert_eq!(e5m2(0xC0), -2.0); // 1 10000 00
        assert_eq!(e5m2(0x3E), 1.5); // 0 01111 10
        assert_eq!(e5m2(0x04), 0.00006103515625); // smallest normal, 2⁻¹⁴
        assert_eq!(e5m2(0x01), 0.0000152587890625); // smallest subnormal, 2⁻¹⁶
        assert_eq!(e5m2(0x7B), 57344.0); // largest: 1.75 × 2¹⁵
        assert_eq!(e5m2(0x7C), f64::INFINITY);
        assert_eq!(e5m2(0xFC), f64::NEG_INFINITY);
        assert!(e5m2(0x7D).is_nan());
    }

    /// Helper: write a minimal safetensors file with one f32 tensor.
    fn write_temp_safetensors(name: &str, shape: &[usize], data_f32: &[f32]) -> tempfile::TempPath {
        let bytes: Vec<u8> = data_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.to_vec(), &bytes)
                .unwrap();
        let mut map = StdHashMap::new();
        map.insert(name.to_string(), view);
        let serialized = safetensors::tensor::serialize(&map, None).unwrap();

        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&serialized).unwrap();
        tmp.into_temp_path()
    }

    /// Helper: write a safetensors file with multiple f32 tensors.
    fn write_temp_safetensors_multi(tensors: &[(&str, &[usize], &[f32])]) -> tempfile::TempPath {
        let owned_bytes: Vec<(String, Vec<u8>, Vec<usize>)> = tensors
            .iter()
            .map(|(name, shape, data)| {
                let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                (name.to_string(), bytes, shape.to_vec())
            })
            .collect();

        let views: StdHashMap<String, safetensors::tensor::TensorView<'_>> = owned_bytes
            .iter()
            .map(|(name, bytes, shape)| {
                let view = safetensors::tensor::TensorView::new(
                    safetensors::Dtype::F32,
                    shape.clone(),
                    bytes,
                )
                .unwrap();
                (name.clone(), view)
            })
            .collect();

        let serialized = safetensors::tensor::serialize(&views, None).unwrap();
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&serialized).unwrap();
        tmp.into_temp_path()
    }

    // -- WeightMap loading ---------------------------------------------------

    #[test]
    fn test_weight_map_load_single_tensor() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let path = write_temp_safetensors("weight", &[2, 2], &data);

        let wmap = WeightMap::load(path.as_ref()).unwrap();
        assert_eq!(wmap.len(), 1);
        assert_eq!(wmap.total_parameters(), 4);

        let entry = wmap.get("weight").unwrap();
        assert_eq!(entry.shape, vec![2, 2]);
        assert_eq!(entry.num_elements, 4);
        assert!(matches!(entry.dtype, WeightDType::F32));

        // Verify values
        let v0 = entry.dtype.to_f64(&entry.data[0..4]);
        let v3 = entry.dtype.to_f64(&entry.data[12..16]);
        assert!((v0 - 1.0).abs() < 1e-6);
        assert!((v3 - 4.0).abs() < 1e-6);
    }

    #[test]
    fn test_weight_map_load_multiple_tensors() {
        let path = write_temp_safetensors_multi(&[
            ("w1", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            ("b1", &[3], &[0.1, 0.2, 0.3]),
        ]);

        let wmap = WeightMap::load(path.as_ref()).unwrap();
        assert_eq!(wmap.len(), 2);
        assert_eq!(wmap.total_parameters(), 9); // 6 + 3

        assert!(wmap.get("w1").is_some());
        assert!(wmap.get("b1").is_some());
        assert!(wmap.get("nonexistent").is_none());
    }

    #[test]
    fn test_weight_map_hash_deterministic() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let path = write_temp_safetensors("w", &[4], &data);

        let wmap1 = WeightMap::load(path.as_ref()).unwrap();
        let wmap2 = WeightMap::load(path.as_ref()).unwrap();

        assert_eq!(wmap1.hash(), wmap2.hash());
        assert!(!wmap1.hash_hex().is_empty());
        assert_eq!(wmap1.hash_hex().len(), 64); // SHA-256 = 64 hex chars
    }

    #[test]
    fn test_weight_map_hash_differs_for_different_data() {
        let path1 = write_temp_safetensors("w", &[2], &[1.0, 2.0]);
        let path2 = write_temp_safetensors("w", &[2], &[3.0, 4.0]);

        let wmap1 = WeightMap::load(path1.as_ref()).unwrap();
        let wmap2 = WeightMap::load(path2.as_ref()).unwrap();

        assert_ne!(wmap1.hash(), wmap2.hash());
    }

    // -- Sparsity analysis ---------------------------------------------------

    #[test]
    fn test_sparsity_analysis_dense() {
        // 10% zeros -- should NOT qualify for sparse kernel
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0];
        let path = write_temp_safetensors("w", &[2, 5], &data);

        let mut wmap = WeightMap::load(path.as_ref()).unwrap();
        let config = WeightAwareConfig::default(); // sparse_threshold = 0.5
        let entry = wmap.get_mut("w").unwrap();
        let info = entry.analyze_sparsity(&config);

        assert!(!info.use_sparse_kernel);
        assert!((info.exact_zero_fraction - 0.1).abs() < 0.01);
        assert!(info.csr.is_none());
    }

    #[test]
    fn test_sparsity_analysis_sparse() {
        // 60% zeros -- should qualify for sparse kernel
        let data = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 3.0, 0.0];
        let path = write_temp_safetensors("w", &[2, 5], &data);

        let mut wmap = WeightMap::load(path.as_ref()).unwrap();
        let config = WeightAwareConfig::default();
        let entry = wmap.get_mut("w").unwrap();
        let info = entry.analyze_sparsity(&config);

        // Near-zero fraction should be >= 0.5 (7 out of 10 are exactly 0 or near-zero)
        assert!(info.use_sparse_kernel);
        assert!(info.csr.is_some());

        let csr = info.csr.as_ref().unwrap();
        assert_eq!(csr.nrows, 2);
        assert_eq!(csr.ncols, 5);
        assert_eq!(csr.nnz, 3); // Only 3 non-zero elements
    }

    #[test]
    fn test_csr_construction() {
        // Known 3x3 matrix:
        // [1, 0, 2]
        // [0, 0, 3]
        // [4, 0, 0]
        let data = vec![1.0, 0.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0];
        let path = write_temp_safetensors("w", &[3, 3], &data);

        let mut wmap = WeightMap::load(path.as_ref()).unwrap();
        let config = WeightAwareConfig {
            sparse_threshold: 0.3, // Lower threshold to trigger sparse
            ..Default::default()
        };
        let entry = wmap.get_mut("w").unwrap();
        let info = entry.analyze_sparsity(&config);

        assert!(info.use_sparse_kernel);
        let csr = info.csr.as_ref().unwrap();

        // row_ptrs: [0, 2, 3, 4]
        assert_eq!(csr.row_ptrs, vec![0, 2, 3, 4]);
        // col_indices: [0, 2, 2, 0]
        assert_eq!(csr.col_indices, vec![0, 2, 2, 0]);
        assert_eq!(csr.nnz, 4);
    }

    // -- Constant folding ----------------------------------------------------

    #[test]
    fn test_constant_fold_matmul() {
        // A = [[1, 2], [3, 4]] (2x2)
        // B = [[5, 6], [7, 8]] (2x2)
        // C = A @ B = [[19, 22], [43, 50]]
        let path = write_temp_safetensors_multi(&[
            ("a", &[2, 2], &[1.0, 2.0, 3.0, 4.0]),
            ("b", &[2, 2], &[5.0, 6.0, 7.0, 8.0]),
        ]);

        let wmap = WeightMap::load(path.as_ref()).unwrap();
        let mut folder = ConstantFolder::new(&wmap);

        let a_entry = wmap.get("a").unwrap();
        let b_entry = wmap.get("b").unwrap();

        let a_const = FoldResult::Constant(ConstTensor {
            data: a_entry.data.clone(),
            shape: a_entry.shape.clone(),
            dtype: a_entry.dtype,
        });
        let b_const = FoldResult::Constant(ConstTensor {
            data: b_entry.data.clone(),
            shape: b_entry.shape.clone(),
            dtype: b_entry.dtype,
        });

        let result = folder.fold_matmul(&a_const, &b_const);

        if let FoldResult::Constant(c) = result {
            assert_eq!(c.shape, vec![2, 2]);
            assert_eq!(c.dtype, WeightDType::F64);
            let at = |i: usize| c.dtype.to_f64(&c.data[i * 8..(i + 1) * 8]);
            let (v00, v01, v10, v11) = (at(0), at(1), at(2), at(3));
            assert!((v00 - 19.0).abs() < 1e-5, "expected 19.0, got {}", v00);
            assert!((v01 - 22.0).abs() < 1e-5, "expected 22.0, got {}", v01);
            assert!((v10 - 43.0).abs() < 1e-5, "expected 43.0, got {}", v10);
            assert!((v11 - 50.0).abs() < 1e-5, "expected 50.0, got {}", v11);
        } else {
            panic!("expected Constant result from fold_matmul");
        }

        assert_eq!(folder.stats.folded_ops, 1);
    }

    #[test]
    fn test_constant_fold_add() {
        let path = write_temp_safetensors_multi(&[
            ("a", &[4], &[1.0, 2.0, 3.0, 4.0]),
            ("b", &[4], &[10.0, 20.0, 30.0, 40.0]),
        ]);

        let wmap = WeightMap::load(path.as_ref()).unwrap();
        let mut folder = ConstantFolder::new(&wmap);

        let a = FoldResult::Constant(ConstTensor {
            data: wmap.get("a").unwrap().data.clone(),
            shape: vec![4],
            dtype: WeightDType::F32,
        });
        let b = FoldResult::Constant(ConstTensor {
            data: wmap.get("b").unwrap().data.clone(),
            shape: vec![4],
            dtype: WeightDType::F32,
        });

        let result = folder.fold_add(&a, &b);

        if let FoldResult::Constant(c) = result {
            assert_eq!(c.shape, vec![4]);
            let bw = c.dtype.byte_width();
            let vals: Vec<f64> = (0..4)
                .map(|i| c.dtype.to_f64(&c.data[i * bw..(i + 1) * bw]))
                .collect();
            assert!((vals[0] - 11.0).abs() < 1e-5);
            assert!((vals[1] - 22.0).abs() < 1e-5);
            assert!((vals[2] - 33.0).abs() < 1e-5);
            assert!((vals[3] - 44.0).abs() < 1e-5);
        } else {
            panic!("expected Constant result");
        }
    }

    /// A fold of BF16 operands is computed and kept in f64. BF16 stores the
    /// top half of an f32, so these small integers and halves are exact:
    /// [[1, 0.5], [2, -1]] @ [[2, 1], [4, 0]] = [[4, 1], [0, 2]] by hand.
    #[test]
    fn a_fold_of_bf16_operands_is_f64() {
        let bf16 = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| (v.to_bits() >> 16).to_le_bytes()[..2].to_vec()).collect()
        };
        let a = ConstTensor { data: bf16(&[1.0, 0.5, 2.0, -1.0]), shape: vec![2, 2], dtype: WeightDType::BF16 };
        let b = ConstTensor { data: bf16(&[2.0, 1.0, 4.0, 0.0]), shape: vec![2, 2], dtype: WeightDType::BF16 };
        let wmap = WeightMap::default();
        let mut folder = ConstantFolder::new(&wmap);
        let FoldResult::Constant(c) =
            folder.fold_matmul(&FoldResult::Constant(a.clone()), &FoldResult::Constant(b.clone()))
        else {
            panic!("the product of two BF16 constants should fold");
        };
        assert_eq!((c.dtype, c.shape.clone(), c.data.len()), (WeightDType::F64, vec![2, 2], 32));
        let got: Vec<f64> = c.data.chunks(8).map(|ch| f64::from_le_bytes(ch.try_into().unwrap())).collect();
        assert_eq!(got, vec![4.0, 1.0, 0.0, 2.0]);
        let FoldResult::Constant(sum) =
            folder.fold_add(&FoldResult::Constant(a), &FoldResult::Constant(b))
        else {
            panic!("the sum of two same-shaped BF16 constants should fold");
        };
        let got: Vec<f64> = sum.data.chunks(8).map(|ch| f64::from_le_bytes(ch.try_into().unwrap())).collect();
        assert_eq!(got, vec![3.0, 1.5, 6.0, -1.0]);
    }

    /// Shapes the fold does not implement decline instead of panicking the
    /// compiler: a broadcast add, a matmul with mismatched inner widths, and
    /// a matmul of a 3-D operand.
    #[test]
    fn unsupported_shapes_are_left_to_the_runtime() {
        let f32s = |n: usize| -> Vec<u8> { (0..n).flat_map(|i| (i as f32).to_le_bytes()).collect() };
        let t = |shape: &[usize]| ConstTensor {
            data: f32s(shape.iter().product()),
            shape: shape.to_vec(),
            dtype: WeightDType::F32,
        };
        let wmap = WeightMap::default();
        let mut folder = ConstantFolder::new(&wmap);
        let c = |x: ConstTensor| FoldResult::Constant(x);
        assert!(matches!(folder.fold_add(&c(t(&[4, 4])), &c(t(&[4]))), FoldResult::Runtime));
        assert!(matches!(folder.fold_matmul(&c(t(&[2, 3])), &c(t(&[4, 2]))), FoldResult::Runtime));
        assert!(matches!(folder.fold_matmul(&c(t(&[2, 2, 2])), &c(t(&[2, 2]))), FoldResult::Runtime));
        assert_eq!(folder.stats.folded_ops, 0);
    }

    #[test]
    fn test_fold_matmul_partial_known_rhs() {
        let path = write_temp_safetensors("w", &[3, 3], &[1.0; 9]);
        let wmap = WeightMap::load(path.as_ref()).unwrap();
        let mut folder = ConstantFolder::new(&wmap);

        let runtime = FoldResult::Runtime;
        let known = FoldResult::Constant(ConstTensor {
            data: wmap.get("w").unwrap().data.clone(),
            shape: vec![3, 3],
            dtype: WeightDType::F32,
        });

        let result = folder.fold_matmul(&runtime, &known);
        assert!(matches!(result, FoldResult::Partial { .. }));
    }

    // -- Dead weight elimination ---------------------------------------------

    #[test]
    fn test_dead_weight_elimination() {
        // Values: [0.5, 1e-7, 0.3, 1e-8]
        // With threshold 1e-6: two elements should be zeroed
        let path = write_temp_safetensors("w", &[4], &[0.5, 1e-7, 0.3, 1e-8]);

        let mut wmap = WeightMap::load(path.as_ref()).unwrap();
        let config = WeightAwareConfig::default(); // threshold = 1e-6
        let eliminator = DeadWeightEliminator::new(&config);

        let entry = wmap.get_mut("w").unwrap();
        let eliminated = eliminator.eliminate(entry);

        assert_eq!(eliminated, 2, "should eliminate 2 near-zero elements");

        // Verify non-zero values survived
        let v0 = entry.dtype.to_f64(&entry.data[0..4]);
        let v2 = entry.dtype.to_f64(&entry.data[8..12]);
        assert!((v0 - 0.5).abs() < 1e-6);
        assert!((v2 - 0.3).abs() < 1e-6);

        // Verify near-zero values were zeroed
        let v1 = entry.dtype.to_f64(&entry.data[4..8]);
        let v3 = entry.dtype.to_f64(&entry.data[12..16]);
        assert_eq!(v1, 0.0);
        assert_eq!(v3, 0.0);
    }

    #[test]
    fn test_near_identity_detection() {
        // 3x3 identity matrix with small perturbation
        let data = vec![
            1.001, 0.002, -0.001, 0.003, 0.999, 0.002, -0.001, 0.001, 1.002,
        ];
        let path = write_temp_safetensors("w", &[3, 3], &data);
        let wmap = WeightMap::load(path.as_ref()).unwrap();
        let config = WeightAwareConfig::default();
        let eliminator = DeadWeightEliminator::new(&config);

        let entry = wmap.get("w").unwrap();
        assert!(eliminator.is_near_identity(entry, 0.01));
    }

    #[test]
    fn test_near_identity_rejection() {
        // 3x3 matrix far from identity
        let data = vec![1.0, 0.05, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let path = write_temp_safetensors("w", &[3, 3], &data);
        let wmap = WeightMap::load(path.as_ref()).unwrap();
        let config = WeightAwareConfig::default();
        let eliminator = DeadWeightEliminator::new(&config);

        let entry = wmap.get("w").unwrap();
        assert!(!eliminator.is_near_identity(entry, 0.01));
    }

    #[test]
    fn test_near_identity_non_square_rejected() {
        let data = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let path = write_temp_safetensors("w", &[2, 3], &data);
        let wmap = WeightMap::load(path.as_ref()).unwrap();
        let config = WeightAwareConfig::default();
        let eliminator = DeadWeightEliminator::new(&config);

        let entry = wmap.get("w").unwrap();
        assert!(!eliminator.is_near_identity(entry, 0.01));
    }

    // -- WeightDType ---------------------------------------------------------

    #[test]
    fn test_weight_dtype_byte_width() {
        assert_eq!(WeightDType::F32.byte_width(), 4);
        assert_eq!(WeightDType::F16.byte_width(), 2);
        assert_eq!(WeightDType::BF16.byte_width(), 2);
        assert_eq!(WeightDType::F64.byte_width(), 8);
        assert_eq!(WeightDType::I8.byte_width(), 1);
        assert_eq!(WeightDType::I32.byte_width(), 4);
    }

    #[test]
    fn test_write_f64_as_f32_roundtrip() {
        let val = std::f64::consts::PI;
        let mut buf = [0u8; 4];
        write_f64_as_dtype(val, WeightDType::F32, &mut buf);
        let restored = WeightDType::F32.to_f64(&buf);
        assert!((restored - val).abs() < 1e-5);
    }

    // -- WeightIntegrity -----------------------------------------------------

    #[test]
    fn test_weight_integrity() {
        let hash = [0xABu8; 32];
        let integrity = WeightIntegrity::new(hash);
        assert_eq!(integrity.compile_hash, hash);
        assert_eq!(integrity.hash_hex.len(), 64);
        assert!(integrity.hash_hex.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn weight_entry_new_computes_num_elements() {
        let e = WeightEntry::new(
            "w".to_string(),
            vec![0u8; 4 * 3 * 4], // 12 f32 elements
            vec![4, 3],
            WeightDType::F32,
        );
        assert_eq!(e.num_elements, 12);
        assert!(!e.eliminated);
        assert_eq!(e.shape, vec![4, 3]);
    }

    #[test]
    fn weight_map_insert_adds_entry_and_bytes() {
        let mut wm = WeightMap::default();
        let before = wm.total_bytes();
        wm.insert(WeightEntry::new(
            "router".to_string(),
            vec![0u8; 16],
            vec![2, 2],
            WeightDType::F32,
        ));
        assert_eq!(wm.len(), 1);
        assert!(wm.get("router").is_some());
        assert_eq!(wm.total_bytes(), before + 16);
    }
}

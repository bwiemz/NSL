//! Standalone weight provider: embedded or memory-mapped sidecar .nslweights file.
//!
//! Initialized once per process via `nsl_standalone_init_embedded` or
//! `nsl_standalone_init_sidecar`. After init, `nsl_model_load` checks here first
//! and skips file I/O entirely when a provider is active.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::checkpoint::{
    canonical_param_name, checkpoint_dtype_name, is_non_trainable_live_name, live_param_name,
    live_shape,
};
use crate::list::NslList;
use crate::tensor::host_bytes::{check_write, write_packed};
use crate::tensor::{DTYPE_BF16, DTYPE_F32, DTYPE_F64, DTYPE_FP16, NslTensor};
use crate::weights_file::read_element;

// NSLW file format constants
const NSLW_MAGIC: &[u8; 4] = b"NSLW";
const NSLW_VERSION: u32 = 1;

// ── Data structures ──────────────────────────────────────────────────────────

/// Metadata for a single tensor stored in a .nslweights blob.
pub struct TensorMeta {
    pub name: String,
    pub shape: Vec<i64>,
    pub dtype: String,
    /// Byte offset into the raw data region (already adjusted to be absolute
    /// within the blob for mmap mode, relative to data_start for embedded mode).
    pub offset: usize,
    pub nbytes: usize,
}

/// The underlying byte source — either a static slice baked into the binary, or
/// a memory-mapped file.
enum WeightData {
    Embedded(&'static [u8]),
    Mmap(memmap2::Mmap),
}

impl WeightData {
    fn as_slice(&self) -> &[u8] {
        match self {
            WeightData::Embedded(s) => s,
            WeightData::Mmap(m) => m.as_ref(),
        }
    }
}

/// Holds the parsed header index and the byte source.
pub struct WeightProvider {
    data: WeightData,
    /// Tensor name → metadata (offsets are absolute within `data`).
    pub index: HashMap<String, TensorMeta>,
    /// Ordered tensor names (same order as the JSON header).
    pub ordered_names: Vec<String>,
}

// ── Global slot ──────────────────────────────────────────────────────────────

static WEIGHT_PROVIDER: OnceLock<WeightProvider> = OnceLock::new();

// ── Header parsing ───────────────────────────────────────────────────────────

/// Parse a .nslweights blob header.
///
/// Layout:
///   [0..4]  magic "NSLW"
///   [4..8]  version u32 LE
///   [8..16] header_size u64 LE
///   [16..]  JSON header (header_size bytes)
///   <pad to 64-byte alignment>
///   <tensor data>
///
/// Returns `(metas, data_start_offset)` where `data_start_offset` is the byte
/// index at which the raw tensor data begins inside `raw`.
fn parse_nslweights_header(raw: &[u8]) -> (Vec<TensorMeta>, usize) {
    if raw.len() < 16 {
        crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: blob too small ({} bytes, need at least 16)",
            raw.len()
        );
        std::process::abort();
    }
    if &raw[0..4] != NSLW_MAGIC {
        crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: invalid .nslweights blob (bad magic)");
        std::process::abort();
    }
    let version = u32::from_le_bytes(raw[4..8].try_into().unwrap_or_else(|_| std::process::abort()));
    if version != NSLW_VERSION {
        crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: unsupported version {} (expected {})",
            version, NSLW_VERSION
        );
        std::process::abort();
    }
    let header_size = u64::from_le_bytes(raw[8..16].try_into().unwrap_or_else(|_| std::process::abort())) as usize;

    let header_end = 16 + header_size;
    if raw.len() < header_end {
        crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: blob truncated (need {} bytes for header, have {})",
            header_end,
            raw.len()
        );
        std::process::abort();
    }

    // Parse JSON
    let json_bytes = &raw[16..header_end];
    let json_str = std::str::from_utf8(json_bytes).unwrap_or_else(|_| {
        crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: header is not valid UTF-8");
        std::process::abort();
    });
    let root: serde_json::Value = serde_json::from_str(json_str).unwrap_or_else(|e| {
        crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: header JSON parse error: {}", e);
        std::process::abort();
    });

    let params = root["params"].as_array().unwrap_or_else(|| {
        crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: header missing 'params' array");
        std::process::abort();
    });

    let metas: Vec<TensorMeta> = params
        .iter()
        .map(|p| {
            let name = p["name"].as_str().unwrap_or("?").to_string();
            let dtype = p["dtype"].as_str().unwrap_or("f64").to_string();
            let offset = p["offset"].as_u64().unwrap_or_else(|| {
                crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: tensor '{}' missing 'offset'", name);
                std::process::abort();
            }) as usize;
            let nbytes = p["nbytes"].as_u64().unwrap_or_else(|| {
                crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: tensor '{}' missing 'nbytes'", name);
                std::process::abort();
            }) as usize;
            let shape: Vec<i64> = p["shape"]
                .as_array()
                .unwrap_or(&vec![])
                .iter()
                .map(|v| v.as_i64().unwrap_or(0))
                .collect();
            TensorMeta { name, shape, dtype, offset, nbytes }
        })
        .collect();

    // data_start is right after the JSON header, padded to 64-byte alignment
    let total_header = 16 + header_size;
    let padding = (64 - (total_header % 64)) % 64;
    let data_start = total_header + padding;

    (metas, data_start)
}

// ── FFI init functions ───────────────────────────────────────────────────────

/// Initialize the weight provider from an embedded byte slice.
///
/// `data_ptr` points to `.rodata` (lives for the process lifetime).
/// `data_len` is the total byte length of the .nslweights blob.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_standalone_init_embedded(data_ptr: i64, data_len: i64) {
    if data_ptr <= 0 || data_len <= 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: invalid embedded data (ptr={}, len={})",
            data_ptr, data_len
        );
        std::process::abort();
    }
    let raw: &'static [u8] =
        unsafe { std::slice::from_raw_parts(data_ptr as *const u8, data_len as usize) };

    let (mut metas, data_start) = parse_nslweights_header(raw);

    // Adjust offsets: they are relative to the tensor-data region, so add
    // data_start so they become absolute within `raw`.
    for m in &mut metas {
        m.offset += data_start;
    }

    // The data slice is the full embedded blob (offsets are now absolute into it).
    let provider = build_provider(WeightData::Embedded(raw), metas);
    let _ = WEIGHT_PROVIDER.set(provider); // ignore if already set
}

/// Initialize the weight provider from a .nslweights sidecar file.
///
/// Search order:
///   1. Same directory as the compiled binary path given by the caller
///   2. Next to the current executable (`std::env::current_exe`)
///   3. `$NSL_WEIGHTS_PATH` environment variable
#[unsafe(no_mangle)]
pub extern "C" fn nsl_standalone_init_sidecar(compiled_path_ptr: i64, compiled_path_len: i64) {
    if compiled_path_ptr <= 0 || compiled_path_len <= 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: invalid sidecar path (ptr={}, len={})",
            compiled_path_ptr, compiled_path_len
        );
        std::process::abort();
    }
    let compiled_path_str = unsafe {
        let slice = std::slice::from_raw_parts(
            compiled_path_ptr as *const u8,
            compiled_path_len as usize,
        );
        std::str::from_utf8(slice).unwrap_or("")
    };

    // Build candidate paths
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();

    // 1. Same directory as the compiled binary
    if !compiled_path_str.is_empty() {
        let p = std::path::Path::new(compiled_path_str);
        let stem = p.file_stem().map(|s| {
            let mut pb = p.with_file_name(s);
            pb.set_extension("nslweights");
            pb
        });
        if let Some(path) = stem {
            candidates.push(path);
        }
    }

    // 2. Next to current executable
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        // Try matching the compiled binary stem first, else the exe name
        let stem = if !compiled_path_str.is_empty() {
            std::path::Path::new(compiled_path_str)
                .file_stem()
                .map(|s| s.to_owned())
        } else {
            exe.file_stem().map(|s| s.to_owned())
        };
        if let Some(stem) = stem {
            let mut pb = dir.join(&stem);
            pb.set_extension("nslweights");
            candidates.push(pb);
        }
    }

    // 3. $NSL_WEIGHTS_PATH env var
    if let Ok(env_path) = std::env::var("NSL_WEIGHTS_PATH") {
        candidates.push(std::path::PathBuf::from(env_path));
    }

    // Try each candidate
    let file = candidates.iter().find_map(|p| std::fs::File::open(p).ok());
    let file = match file {
        Some(f) => f,
        None => {
            crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: could not find .nslweights sidecar (searched: {:?})",
                candidates
            );
            std::process::abort();
        }
    };

    let mmap = unsafe {
        memmap2::Mmap::map(&file).unwrap_or_else(|e| {
            crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: mmap failed: {}", e);
            std::process::abort();
        })
    };

    let (mut metas, data_start) = parse_nslweights_header(mmap.as_ref());

    // Adjust offsets to be absolute within the mmap'd buffer.
    for m in &mut metas {
        m.offset += data_start;
    }

    let provider = build_provider(WeightData::Mmap(mmap), metas);
    // One that is not set is unmapped here, so only the one in use is recorded.
    if WEIGHT_PROVIDER.set(provider).is_ok()
        && let Some(WeightProvider { data: WeightData::Mmap(map), .. }) = WEIGHT_PROVIDER.get()
    {
        crate::mapped_files::record(&file, map);
    }
}

// ── Internal helpers ─────────────────────────────────────────────────────────

fn build_provider(data: WeightData, metas: Vec<TensorMeta>) -> WeightProvider {
    let mut index = HashMap::with_capacity(metas.len());
    let mut ordered_names = Vec::with_capacity(metas.len());
    for m in metas {
        ordered_names.push(m.name.clone());
        index.insert(m.name.clone(), m);
    }
    WeightProvider { data, index, ordered_names }
}

// ── Integration with nsl_model_load ─────────────────────────────────────────

/// Whether a standalone weight provider is armed — `nsl_train_checkpoint_load`
/// refuses to resume in that configuration (θ would come from the embedded
/// weights while moments come from the sidecar: mixed state).
pub fn provider_is_set() -> bool {
    WEIGHT_PROVIDER.get().is_some()
}

/// If a weight provider is active, load its values into the first `count`
/// tensors of `tensors` and return `true`; `false` if no provider is set.
/// (With adapters, `count` leaves out the adapter tensors, which the embedded
/// weights do not hold.)
///
/// Each parameter takes the entry of its own name in `names`, the list
/// `model_load` is given: the blob is sorted by name, which is not the order
/// of the model's fields. Without names (the positional `nsl_model_load`,
/// which compiled programs do not call) entries are taken in the blob's order.
pub(crate) fn try_load_from_provider(
    tensors: &NslList,
    names: Option<&NslList>,
    count: usize,
) -> bool {
    let Some(provider) = WEIGHT_PROVIDER.get() else {
        return false;
    };
    let count = count.min(tensors.len as usize);
    if let Err(why) = load_entries(provider, tensors, names, count) {
        crate::nsl_log!(ERROR, "nsl", "nsl: weight_provider: {why}");
        std::process::abort();
    }
    true
}

/// Every parameter's bytes are made and checked before any is written.
fn load_entries(
    provider: &WeightProvider,
    tensors: &NslList,
    names: Option<&NslList>,
    count: usize,
) -> Result<(), String> {
    let stored: Vec<&TensorMeta> = provider
        .ordered_names
        .iter()
        .filter_map(|n| provider.index.get(n))
        .collect();
    let chosen = match names {
        Some(names) => {
            if (names.len as usize) < count {
                return Err(format!("{} names for {count} tensors", names.len));
            }
            let live: Vec<String> = (0..count).map(|i| live_param_name(names, i)).collect();
            entries_by_name(&stored, &live)?
        }
        None => (0..count)
            .map(|i| match stored.get(i) {
                Some(&meta) => Ok(Some(meta)),
                None => Err(format!("no weight entry for tensor index {i}")),
            })
            .collect::<Result<_, _>>()?,
    };

    let blob = provider.data.as_slice();
    let mut writes = Vec::with_capacity(count);
    for (i, meta) in chosen.into_iter().enumerate() {
        let Some(meta) = meta else { continue };
        let ptr = tensors.peek(i);
        let named = |why: String| format!("tensor '{}' {why}", meta.name);
        if crate::quantize::is_qtensor(ptr) {
            return Err(named(
                "is quantized in the model, and embedded weights are not".into(),
            ));
        }
        let tensor = NslTensor::from_ptr_ref(ptr);
        let bytes = entry_bytes(meta, blob, &live_shape(tensor), tensor.dtype).map_err(named)?;
        check_write(tensor, &bytes).map_err(named)?;
        writes.push((tensor, bytes, meta));
    }
    for (tensor, bytes, meta) in writes {
        write_packed(tensor, &bytes).map_err(|why| format!("tensor '{}' {why}", meta.name))?;
    }
    Ok(())
}

/// The entry each parameter in `live` is loaded from; `None` for a
/// non-trainable parameter the blob does not hold.
///
/// `live` names the fields of the model `model_load` was given. That may be a
/// sub-model, whose `w` the blob calls `enc.w` while the blob's `w` is its
/// parent's. So a path of the blob that has every trainable parameter under it
/// says where this model's weights are: it is used if it is the only such path
/// and at most one segment long (`w`, `m.w`), and the load is refused
/// otherwise. Where no path has them all (`model.w` beside `head.b`), each
/// parameter takes the entry of its own name, or of its name under one segment.
fn entries_by_name<'a>(
    stored: &[&'a TensorMeta],
    live: &[String],
) -> Result<Vec<Option<&'a TensorMeta>>, String> {
    let files: Vec<(String, &'a TensorMeta)> = stored
        .iter()
        .map(|&m| (canonical_param_name(&m.name), m))
        .collect();
    let live: Vec<String> = live.iter().map(|n| canonical_param_name(n)).collect();
    // Whether `file` is `name` under `root`, which is empty or ends in '.'. A
    // prefixed entry that is itself a parameter's name is that parameter's.
    let is_under = |file: &String, root: &str, name: &str| {
        file.strip_prefix(root) == Some(name) && (root.is_empty() || !live.contains(file))
    };
    let ambiguous = |name: &str, entries: &[&str]| {
        format!(
            "parameter '{name}' matches more than one tensor in the weights ({})",
            entries[..entries.len().min(8)].join(", ")
        )
    };

    let trainable: Vec<&String> = live
        .iter()
        .filter(|n| !is_non_trainable_live_name(n))
        .collect();
    let mut root = None;
    if let Some(&first) = trainable.first() {
        let mut roots: Vec<&str> = files
            .iter()
            .filter_map(|(file, _)| file.strip_suffix(first.as_str()))
            .filter(|root| root.is_empty() || root.ends_with('.'))
            .collect();
        roots.sort_unstable();
        roots.dedup();
        roots.retain(|root| {
            trainable
                .iter()
                .all(|name| files.iter().any(|(file, _)| is_under(file, root, name)))
        });
        root = match roots[..] {
            [] => None,
            [one] if one.is_empty() || (one.matches('.').count() == 1 && !one.contains('[')) => {
                Some(one)
            }
            [deeper] => {
                return Err(format!(
                    "the weights built into this program have this model's parameters only \
                     under '{deeper}', and a load reads a name or that name under one segment"
                ));
            }
            _ => {
                let named: Vec<String> = roots.iter().map(|r| format!("{r}{first}")).collect();
                let named: Vec<&str> = named.iter().map(String::as_str).collect();
                return Err(ambiguous(first, &named));
            }
        };
    }

    live.iter()
        .map(|name| {
            let mut hits: Vec<_> = files
                .iter()
                .filter(|(file, _)| is_under(file, root.unwrap_or(""), name))
                .collect();
            if hits.is_empty() && root.is_none() {
                hits = files
                    .iter()
                    .filter(|(file, _)| {
                        file.split_once('.').is_some_and(|(prefix, rest)| {
                            rest == name && !prefix.contains('[')
                        }) && !live.contains(file)
                    })
                    .collect();
            }
            match hits[..] {
                [&(_, meta)] => Ok(Some(meta)),
                [] if is_non_trainable_live_name(name) => Ok(None),
                [] => Err(format!(
                    "the weights built into this program have no tensor named '{name}' \
                     (they have {})",
                    files
                        .iter()
                        .take(8)
                        .map(|(file, _)| file.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
                _ => Err(ambiguous(
                    name,
                    &hits.iter().map(|(file, _)| file.as_str()).collect::<Vec<_>>(),
                )),
            }
        })
        .collect()
}

/// `meta`'s values as the bytes of a tensor of `shape` and `dtype`: the stored
/// ones when the blob already has that type, converted otherwise. The build
/// writes every tensor as f64, whatever the model's field is. An `Err`
/// completes a sentence that names the tensor.
fn entry_bytes<'a>(
    meta: &TensorMeta,
    blob: &'a [u8],
    shape: &[i64],
    dtype: u16,
) -> Result<Cow<'a, [u8]>, String> {
    if meta.shape != shape {
        return Err(format!(
            "has shape {:?} in the weights but {shape:?} in the model",
            meta.shape
        ));
    }
    let (stored_as, stored_dtype, width) = match meta.dtype.as_str() {
        "f64" => ("F64", DTYPE_F64, 8),
        "f32" => ("F32", DTYPE_F32, 4),
        other => return Err(format!("is stored as '{other}', which is not read")),
    };
    let count = shape.iter().product::<i64>() as usize;
    let data = (meta.offset.checked_add(meta.nbytes))
        .filter(|_| count.checked_mul(width) == Some(meta.nbytes))
        .and_then(|end| blob.get(meta.offset..end))
        .ok_or_else(|| {
            format!(
                "records {} bytes at offset {} for {count} elements, which the {}-byte blob \
                 does not hold",
                meta.nbytes,
                meta.offset,
                blob.len()
            )
        })?;
    if dtype == stored_dtype {
        return Ok(Cow::Borrowed(data));
    }
    let encode: fn(f64, &mut Vec<u8>) = match dtype {
        DTYPE_F64 => |v, out| out.extend_from_slice(&v.to_le_bytes()),
        DTYPE_F32 => |v, out| out.extend_from_slice(&(v as f32).to_le_bytes()),
        DTYPE_FP16 => |v, out| out.extend_from_slice(&half::f16::from_f64(v).to_le_bytes()),
        DTYPE_BF16 => |v, out| out.extend_from_slice(&half::bf16::from_f64(v).to_le_bytes()),
        other => {
            return Err(format!(
                "has dtype {} in the model; embedded weights load into f64, f32, fp16 and bf16 \
                 fields only",
                checkpoint_dtype_name(other)
            ));
        }
    };
    let mut out = Vec::new();
    for i in 0..count {
        let value = read_element(stored_as, data, i)
            .ok_or_else(|| format!("has no element {i} in the weights"))?;
        encode(value, &mut out);
    }
    Ok(Cow::Owned(out))
}

// ── Standalone CLI arg parser ────────────────────────────────────────────────

/// Runtime state for parsing CLI arguments in standalone executables.
struct ArgState {
    /// All argv strings (argv[0] is program name, rest are arguments).
    args: Vec<String>,
    /// Tracks which args have been consumed (by index into `args`).
    consumed: Vec<bool>,
    /// The program name (argv[0]).
    program_name: String,
    /// Registered parameter names (for --help generation).
    param_names: Vec<String>,
    /// Registered parameter types (for --help generation).
    param_types: Vec<String>,
    /// Registered parameter default values (empty string = required).
    param_defaults: Vec<String>,
}

static ARG_STATE: OnceLock<Mutex<ArgState>> = OnceLock::new();

fn arg_state_global() -> &'static Mutex<ArgState> {
    ARG_STATE.get_or_init(|| {
        Mutex::new(ArgState {
            args: Vec::new(),
            consumed: Vec::new(),
            program_name: String::new(),
            param_names: Vec::new(),
            param_types: Vec::new(),
            param_defaults: Vec::new(),
        })
    })
}

/// Print usage summary to stderr.
fn print_usage(state: &ArgState) {
    let prog = if state.program_name.is_empty() {
        "<program>"
    } else {
        &state.program_name
    };
    let mut usage = format!("Usage: {}", prog);
    for i in 0..state.param_names.len() {
        let name = &state.param_names[i];
        let default = &state.param_defaults[i];
        if default.is_empty() {
            usage.push_str(&format!(" --{} <{}>", name, state.param_types[i]));
        } else {
            usage.push_str(&format!(" [--{} <{}>]", name, state.param_types[i]));
        }
    }
    crate::nsl_log!(INFO, "weight-provider", "{}", usage);
    if !state.param_names.is_empty() {
        crate::nsl_log!(INFO, "weight-provider", "");
        crate::nsl_log!(INFO, "weight-provider", "Options:");
        for i in 0..state.param_names.len() {
            let name = &state.param_names[i];
            let ty = &state.param_types[i];
            let default = &state.param_defaults[i];
            if default.is_empty() {
                crate::nsl_log!(INFO, "weight-provider", "  --{:<20} {} (required)", name, ty);
            } else {
                crate::nsl_log!(INFO, "weight-provider", "  --{:<20} {} (default: {})", name, ty, default);
            }
        }
    }
    crate::nsl_log!(INFO, "weight-provider", "  --{:<20} Show this help message", "help");
}

/// If --help or -h is present in the args, print usage and exit(0).
fn check_help_flag(state: &ArgState) {
    for arg in &state.args {
        if arg == "--help" || arg == "-h" {
            print_usage(state);
            std::process::exit(0);
        }
    }
}

// ── FFI: init / finish ───────────────────────────────────────────────────────

/// Initialize the standalone arg parser from C `main`'s argc/argv.
///
/// `argc` is the argument count; `argv` is a `*const *const u8` (array of
/// NUL-terminated C strings) cast to i64.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_standalone_args_init(argc: i64, argv: i64) {
    let argv_ptr = argv as *const *const u8;
    let mut args: Vec<String> = Vec::with_capacity(argc as usize);

    for i in 0..argc as usize {
        let ptr = unsafe { *argv_ptr.add(i) };
        let cstr = unsafe { std::ffi::CStr::from_ptr(ptr as *const std::os::raw::c_char) };
        let s = cstr.to_str().unwrap_or("").to_string();
        args.push(s);
    }

    let consumed = vec![false; args.len()];
    // argv[0] is always the program name
    let program_name = args.first().cloned().unwrap_or_default();

    let mutex = arg_state_global();
    let mut state = mutex.lock().unwrap();
    state.args = args;
    state.consumed = consumed;
    state.program_name = program_name;
    state.param_names.clear();
    state.param_types.clear();
    state.param_defaults.clear();
}

/// Check for --help/-h and warn about unrecognized arguments.
///
/// Call this after all `nsl_standalone_arg_*` helpers have run.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_standalone_args_finish() {
    let mutex = arg_state_global();
    let state = mutex.lock().unwrap();

    // If --help/-h is present, print usage and exit.
    check_help_flag(&state);

    // Warn about any unconsumed arguments (skip argv[0] which is the program name).
    for i in 1..state.args.len() {
        if !state.consumed[i] {
            let arg = &state.args[i];
            // Only warn about flag-looking tokens; skip values that follow unknown flags
            if arg.starts_with('-') {
                crate::nsl_log!(WARN, "nsl", "nsl: warning: unrecognized argument '{}' (use --help for usage)",
                    arg
                );
            }
        }
    }
}

// ── FFI: string args ─────────────────────────────────────────────────────────

// ── FFI: int args ─────────────────────────────────────────────────────────────

// ── FFI: float args ───────────────────────────────────────────────────────────


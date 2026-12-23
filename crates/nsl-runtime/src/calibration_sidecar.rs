//! The calibration sidecar: the JSON file a calibration subprocess leaves
//! for the compiler that started it.
//!
//! [`nsl_calib_write_sidecar`] is called by the binary the compiler's
//! calibration harness emits. It can store per-channel activation maxima
//! under `hooks.awq_activation_scales` and per-layer gradient importance for
//! WGGO. The blob format of the first is `nsl_abi::wire::awq_scales`.

use nsl_abi::wire::awq_scales::AWQ_SIDECAR_KEY;

/// JSON schema version for the combined calibration sidecar (AWQ +
/// WGGO). Bumped when the JSON top-level shape changes incompatibly.
/// Distinct from `AWQ_SIDECAR_VERSION` which versions the AWQ
/// activation-scales binary blob inside `hooks.awq_activation_scales`.
const CALIB_SIDECAR_JSON_VERSION: u32 = 2;

#[repr(C)]
pub struct AwqProjectionDescriptor {
    pub path_ptr:     *const u8,
    pub path_len:     usize,
    pub channels:     u32,
    pub _pad:         u32,
    pub running_ptr:  *const f32,
}

/// Per-layer WGGO Phase 2 gradient-importance descriptor.
///
/// Field layout is `#[repr(C)]` and pinned by spec §6.2 of the WGGO
/// Phase 2 merge-gate completion design. Future additions extend
/// additively after `batches_observed`; the receiver checks
/// `version == 1` and rejects unknown versions with code 5
/// (`UnknownVersion`).
///
/// `running_buffer_len` is the f64 element count at `running_ptr`;
/// equal to n_output_heads per the calibration spec's
/// per-output-head reduction shape, but the FFI itself is neutral
/// on attention semantics — it just reads f64s.
#[repr(C)]
pub struct WggoLayerDescriptor {
    pub version: u32,
    pub _pad0: u32,
    pub layer_key_ptr: *const u8,
    pub layer_key_len: usize,
    pub running_buffer_len: u32,
    pub _pad1: u32,
    pub running_ptr: *const f64,
    pub batches_observed: u32,
    pub _pad2: u32,
}

/// Write a combined calibration sidecar JSON file with AWQ + WGGO data.
///
/// Atomicity: builds the full JSON in memory, writes to `<path>.tmp`,
/// fsyncs, and renames to `<path>`. A subprocess crash mid-write
/// leaves a stale `.tmp` file but never a corrupted sidecar. See
/// `write_atomic` for the same-filesystem requirement.
///
/// Return codes:
///   0 = success
///   1 = sidecar_path is null or not valid UTF-8
///   2 = a name string is not valid UTF-8, or JSON serialization failed
///   3 = disk write or rename failed
///   4 = EmptyCalibration (both AWQ and WGGO descriptor counts are zero)
///   5 = UnknownVersion (a WggoLayerDescriptor.version != 1)
#[unsafe(no_mangle)]
pub extern "C" fn nsl_calib_write_sidecar(
    sidecar_path_ptr: *const u8,
    sidecar_path_len: usize,
    awq_descriptors_ptr: *const AwqProjectionDescriptor,
    awq_count: usize,
    wggo_descriptors_ptr: *const WggoLayerDescriptor,
    wggo_count: usize,
) -> i32 {
    if sidecar_path_ptr.is_null() {
        return 1;
    }
    // SAFETY: caller guarantees that `sidecar_path_ptr` is valid for reads of
    // `sidecar_path_len` bytes, properly aligned, and non-aliased for the
    // lifetime of this call. The C-ABI contract documented on
    // `nsl_calib_write_sidecar`'s docstring places this responsibility on the
    // caller (the calibration subprocess scaffolding emitter).
    let path_bytes = unsafe { std::slice::from_raw_parts(sidecar_path_ptr, sidecar_path_len) };
    let path_str = match std::str::from_utf8(path_bytes) {
        Ok(s) => s,
        Err(_) => return 1,
    };

    if awq_count == 0 && wggo_count == 0 {
        return 4; // EmptyCalibration
    }

    // ── AWQ descriptors → activation-scales blob ────────────────────────
    let awq_descs: &[AwqProjectionDescriptor] = if awq_count == 0 {
        &[]
    } else {
        // SAFETY: caller guarantees that `awq_descriptors_ptr` is valid for reads
        // of `awq_count` elements of `AwqProjectionDescriptor`, properly aligned,
        // and non-aliased for the lifetime of this call. The C-ABI contract
        // documented on `nsl_calib_write_sidecar`'s docstring places this
        // responsibility on the caller (the calibration subprocess scaffolding
        // emitter).
        unsafe { std::slice::from_raw_parts(awq_descriptors_ptr, awq_count) }
    };

    let mut awq_by_projection = std::collections::BTreeMap::<String, Vec<f32>>::new();
    for d in awq_descs {
        // SAFETY: caller guarantees that `d.path_ptr` is valid for reads of
        // `d.path_len` bytes, properly aligned, and non-aliased for the lifetime
        // of this call. The C-ABI contract on `nsl_calib_write_sidecar` places
        // this responsibility on the caller.
        let name_bytes = unsafe { std::slice::from_raw_parts(d.path_ptr, d.path_len) };
        let name = match std::str::from_utf8(name_bytes) {
            Ok(s) => s.to_string(),
            Err(_) => return 2,
        };
        // SAFETY: caller guarantees that `d.running_ptr` is valid for reads of
        // `d.channels` f32 elements, properly aligned, and non-aliased for the
        // lifetime of this call. The C-ABI contract on `nsl_calib_write_sidecar`
        // places this responsibility on the caller.
        let values = unsafe {
            std::slice::from_raw_parts(d.running_ptr, d.channels as usize).to_vec()
        };
        awq_by_projection.insert(name, values);
    }

    let mut awq_blob_b64: Option<String> = None;
    if !awq_by_projection.is_empty() {
        // One encoder for both writers (roadmap A3): `BTreeMap` order, so
        // the bytes are a function of the descriptors alone.
        let blob = nsl_abi::wire::awq_scales::encode(
            awq_by_projection.iter().map(|(name, scales)| (name.as_str(), scales.as_slice())),
        );
        use base64::{engine::general_purpose::STANDARD, Engine};
        awq_blob_b64 = Some(STANDARD.encode(blob));
    }

    // ── WGGO descriptors → wggo_head_gradients map ──────────────────────
    let wggo_descs: &[WggoLayerDescriptor] = if wggo_count == 0 {
        &[]
    } else {
        if wggo_descriptors_ptr.is_null() {
            // Defensive: count > 0 with null pointer is a caller bug. Treat
            // as a path-error (1) since "valid pointer" is part of the FFI
            // contract and the closest existing error code.
            return 1;
        }
        // SAFETY: caller guarantees that `wggo_descriptors_ptr` is valid for
        // reads of `wggo_count` elements of `WggoLayerDescriptor`, properly
        // aligned, and non-aliased for the lifetime of this call. The C-ABI
        // contract documented on `nsl_calib_write_sidecar`'s docstring places
        // this responsibility on the caller (the calibration subprocess
        // scaffolding emitter). The null check above ensures the pointer is
        // non-null before this call.
        unsafe { std::slice::from_raw_parts(wggo_descriptors_ptr, wggo_count) }
    };

    let mut wggo_by_layer = std::collections::BTreeMap::<String, serde_json::Value>::new();
    for d in wggo_descs {
        if d.version != 1 {
            return 5; // UnknownVersion
        }
        // SAFETY: caller guarantees that `d.layer_key_ptr` is valid for reads
        // of `d.layer_key_len` bytes, properly aligned, and non-aliased for the
        // lifetime of this call. The C-ABI contract on `nsl_calib_write_sidecar`
        // places this responsibility on the caller.
        let key_bytes = unsafe { std::slice::from_raw_parts(d.layer_key_ptr, d.layer_key_len) };
        let layer_key = match std::str::from_utf8(key_bytes) {
            Ok(s) => s.to_string(),
            Err(_) => return 2,
        };
        // SAFETY: caller guarantees that `d.running_ptr` is valid for reads of
        // `d.running_buffer_len` f64 elements, properly aligned, and non-aliased
        // for the lifetime of this call. The C-ABI contract on
        // `nsl_calib_write_sidecar` places this responsibility on the caller.
        let f64s = unsafe {
            std::slice::from_raw_parts(d.running_ptr, d.running_buffer_len as usize)
        };
        // Convert f64 → f32 at the boundary; sanitize NaN/Inf to 0.0.
        let per_head_score: Vec<f32> = f64s
            .iter()
            .map(|v| {
                let f = *v as f32;
                if f.is_finite() { f } else { 0.0 }
            })
            .collect();

        wggo_by_layer.insert(
            layer_key,
            serde_json::json!({
                "per_head_score": per_head_score,
                "batches_observed": d.batches_observed,
            }),
        );
    }

    // ── Compose the JSON ────────────────────────────────────────────────
    let mut hooks_obj = serde_json::Map::new();
    if let Some(b64) = awq_blob_b64 {
        hooks_obj.insert(AWQ_SIDECAR_KEY.to_string(), serde_json::Value::String(b64));
    }

    let mut top = serde_json::Map::new();
    top.insert("version".into(), serde_json::json!(CALIB_SIDECAR_JSON_VERSION));
    top.insert("checkpoint_sha256".into(), serde_json::json!(""));
    top.insert("calibration_data_sha256".into(), serde_json::json!(""));
    top.insert("hook_set_sha256".into(), serde_json::json!(""));
    top.insert("cache_key_digest".into(), serde_json::json!(""));
    top.insert("num_samples_used".into(), serde_json::json!(0));
    // #147 hop 12: always emit `hooks`, possibly as an empty object. The
    // host-side `Sidecar` struct treats `hooks` as a required (no `default`)
    // field, so omitting it for the WGGO-only flow (where `hooks_obj` is
    // empty) trips the JSON deserializer with "missing field `hooks`".
    top.insert("hooks".into(), serde_json::Value::Object(hooks_obj));
    if !wggo_by_layer.is_empty() {
        top.insert(
            "wggo_head_gradients".into(),
            serde_json::json!({ "by_layer": wggo_by_layer }),
        );
    }

    let bytes = match serde_json::to_vec(&serde_json::Value::Object(top)) {
        Ok(b) => b,
        Err(_) => return 2,
    };

    match write_atomic(&bytes, std::path::Path::new(path_str)) {
        Ok(_) => 0,
        Err(_) => 3,
    }
}

// Atomic file write — write-temp-then-rename + fsync.
// Spec §6.4 of WGGO Phase 2 merge-gate completion design.

/// Write `bytes` to `final_path` atomically using a sibling temp file
/// and `rename`. The temp file is `final_path.with_extension("tmp")` —
/// a sibling, not under `/tmp` — to ensure same-filesystem rename.
///
/// On crash between `File::create` and `rename`, the live sidecar at
/// `final_path` is unchanged; the temp file is left behind for cleanup
/// but never reaches the live path partially-written.
///
/// `sync_all()` is mandatory: without it the rename can complete
/// while the data is still in kernel page cache, producing a
/// rename'd-but-empty file on power loss between `rename` and flush.
fn write_atomic(bytes: &[u8], final_path: &std::path::Path) -> std::io::Result<()> {
    use std::io::Write;
    let tmp_path = final_path.with_extension("tmp");
    {
        let mut tmp_file = std::fs::File::create(&tmp_path)?;
        tmp_file.write_all(bytes)?;
        tmp_file.sync_all()?;
    }
    std::fs::rename(&tmp_path, final_path)
}

#[cfg(test)]
mod write_sidecar_tests {
    use super::*;
    use nsl_abi::wire::awq_scales::AwqScales;
    use tempfile::NamedTempFile;

    fn read_awq_scales(path: &std::path::Path) -> AwqScales {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let blob = STANDARD.decode(json["hooks"][AWQ_SIDECAR_KEY].as_str().unwrap()).unwrap();
        AwqScales::from_blob(&blob).unwrap()
    }

    #[test]
    fn writes_sidecar_with_two_projections() {
        let tmp = NamedTempFile::new().unwrap();
        let path_str = tmp.path().to_string_lossy().to_string();

        let up_path = "TinyMLP.up_proj";
        let down_path = "TinyMLP.down_proj";
        let up_buf: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let down_buf: Vec<f32> = (0..128).map(|i| (i as f32) * 0.5).collect();

        let descs = vec![
            AwqProjectionDescriptor {
                path_ptr: up_path.as_ptr(),
                path_len: up_path.len(),
                channels: 64,
                _pad: 0,
                running_ptr: up_buf.as_ptr(),
            },
            AwqProjectionDescriptor {
                path_ptr: down_path.as_ptr(),
                path_len: down_path.len(),
                channels: 128,
                _pad: 0,
                running_ptr: down_buf.as_ptr(),
            },
        ];

        let rc = nsl_calib_write_sidecar(
            path_str.as_ptr(), path_str.len(),
            descs.as_ptr(), descs.len(),
            std::ptr::null(), 0,
        );
        assert_eq!(rc, 0);

        let scales = read_awq_scales(tmp.path());
        assert_eq!(scales.by_projection["TinyMLP.up_proj"].len(), 64);
        assert_eq!(scales.by_projection["TinyMLP.down_proj"].len(), 128);
    }

    #[test]
    fn returns_1_on_invalid_utf8_path() {
        let bad: [u8; 4] = [0xff, 0xfe, 0xfd, 0xfc];
        let rc = nsl_calib_write_sidecar(
            bad.as_ptr(), bad.len(),
            std::ptr::null(), 0,
            std::ptr::null(), 0,
        );
        assert_eq!(rc, 1);
    }

    #[test]
    fn nsl_calib_write_sidecar_awq_only_succeeds() {
        let tmp = NamedTempFile::new().unwrap();
        let path_str = tmp.path().to_string_lossy().to_string();

        let up_path = "TinyMLP.up_proj";
        let up_buf: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let descs = vec![AwqProjectionDescriptor {
            path_ptr: up_path.as_ptr(),
            path_len: up_path.len(),
            channels: 64,
            _pad: 0,
            running_ptr: up_buf.as_ptr(),
        }];

        let rc = nsl_calib_write_sidecar(
            path_str.as_ptr(), path_str.len(),
            descs.as_ptr(), descs.len(),
            std::ptr::null(), 0,  // empty WGGO array
        );
        assert_eq!(rc, 0);

        let scales = read_awq_scales(tmp.path());
        assert_eq!(scales.by_projection["TinyMLP.up_proj"].len(), 64);
    }

    #[test]
    fn nsl_calib_write_sidecar_wggo_only_succeeds() {
        let tmp = NamedTempFile::new().unwrap();
        let path_str = tmp.path().to_string_lossy().to_string();

        let layer_key = "AttentionMLP";
        let run_buf: Vec<f64> = vec![0.001, 0.002, 0.003, 0.004];
        let wggo_descs = vec![WggoLayerDescriptor {
            version: 1,
            _pad0: 0,
            layer_key_ptr: layer_key.as_ptr(),
            layer_key_len: layer_key.len(),
            running_buffer_len: 4,
            _pad1: 0,
            running_ptr: run_buf.as_ptr(),
            batches_observed: 8,
            _pad2: 0,
        }];

        let rc = nsl_calib_write_sidecar(
            path_str.as_ptr(), path_str.len(),
            std::ptr::null(), 0,
            wggo_descs.as_ptr(), wggo_descs.len(),
        );
        assert_eq!(rc, 0);

        let raw = std::fs::read_to_string(tmp.path()).unwrap();
        let json: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let by_layer = &json["wggo_head_gradients"]["by_layer"];
        let scores = by_layer["AttentionMLP"]["per_head_score"].as_array().unwrap();
        assert_eq!(scores.len(), 4);
        let s0 = scores[0].as_f64().unwrap();
        assert!((s0 - 0.001).abs() < 1e-6, "score[0] = {s0}");
        let batches = by_layer["AttentionMLP"]["batches_observed"].as_u64().unwrap();
        assert_eq!(batches, 8);
    }

    #[test]
    fn nsl_calib_write_sidecar_mixed_writes_both_keys() {
        let tmp = NamedTempFile::new().unwrap();
        let path_str = tmp.path().to_string_lossy().to_string();

        // AWQ side
        let awq_path = "AttentionMLP.q_proj";
        let awq_buf: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let awq_descs = vec![AwqProjectionDescriptor {
            path_ptr: awq_path.as_ptr(),
            path_len: awq_path.len(),
            channels: 32,
            _pad: 0,
            running_ptr: awq_buf.as_ptr(),
        }];

        // WGGO side
        let layer_key = "AttentionMLP";
        let run_buf: Vec<f64> = vec![0.1, 0.2, 0.3, 0.4];
        let wggo_descs = vec![WggoLayerDescriptor {
            version: 1,
            _pad0: 0,
            layer_key_ptr: layer_key.as_ptr(),
            layer_key_len: layer_key.len(),
            running_buffer_len: 4,
            _pad1: 0,
            running_ptr: run_buf.as_ptr(),
            batches_observed: 16,
            _pad2: 0,
        }];

        let rc = nsl_calib_write_sidecar(
            path_str.as_ptr(), path_str.len(),
            awq_descs.as_ptr(), awq_descs.len(),
            wggo_descs.as_ptr(), wggo_descs.len(),
        );
        assert_eq!(rc, 0);

        let raw = std::fs::read_to_string(tmp.path()).unwrap();
        let json: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert!(
            json["hooks"]["awq_activation_scales"].is_string(),
            "AWQ blob missing in mixed write: {raw}"
        );
        assert!(
            json["wggo_head_gradients"]["by_layer"]["AttentionMLP"].is_object(),
            "WGGO entry missing in mixed write: {raw}"
        );
    }

    #[test]
    fn nsl_calib_write_sidecar_empty_returns_4() {
        let tmp = NamedTempFile::new().unwrap();
        let path_str = tmp.path().to_string_lossy().to_string();

        let rc = nsl_calib_write_sidecar(
            path_str.as_ptr(), path_str.len(),
            std::ptr::null(), 0,
            std::ptr::null(), 0,
        );
        assert_eq!(rc, 4, "both-empty descriptor counts must return EmptyCalibration (4)");

        // The sidecar file must NOT be written.
        let metadata = std::fs::metadata(tmp.path()).unwrap();
        assert_eq!(metadata.len(), 0, "EmptyCalibration must not write any bytes");
    }

    #[test]
    fn nsl_calib_write_sidecar_unknown_version_returns_5() {
        let tmp = NamedTempFile::new().unwrap();
        let path_str = tmp.path().to_string_lossy().to_string();

        let layer_key = "X";
        let run_buf: Vec<f64> = vec![0.0];
        let wggo_descs = vec![WggoLayerDescriptor {
            version: 99, // unknown
            _pad0: 0,
            layer_key_ptr: layer_key.as_ptr(),
            layer_key_len: layer_key.len(),
            running_buffer_len: 1,
            _pad1: 0,
            running_ptr: run_buf.as_ptr(),
            batches_observed: 1,
            _pad2: 0,
        }];

        let rc = nsl_calib_write_sidecar(
            path_str.as_ptr(), path_str.len(),
            std::ptr::null(), 0,
            wggo_descs.as_ptr(), wggo_descs.len(),
        );
        assert_eq!(rc, 5, "unknown WggoLayerDescriptor.version must return UnknownVersion (5)");
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn nsl_calib_write_sidecar_atomic_under_simulated_partial_state() {
        // We can't actually crash the process mid-write, but we can verify
        // the property: after a successful write, the live path matches the
        // intended bytes exactly, and the .tmp sibling is gone. This locks
        // in the write-temp-then-rename contract from spec §6.4.
        let tmp_dir = tempfile::tempdir().unwrap();
        let final_path = tmp_dir.path().join("sidecar.json");

        let awq_path = "X.proj";
        let awq_buf: Vec<f32> = vec![1.0, 2.0];
        let awq_descs = vec![AwqProjectionDescriptor {
            path_ptr: awq_path.as_ptr(),
            path_len: awq_path.len(),
            channels: 2,
            _pad: 0,
            running_ptr: awq_buf.as_ptr(),
        }];

        let final_path_str = final_path.to_string_lossy().to_string();
        let rc = nsl_calib_write_sidecar(
            final_path_str.as_ptr(), final_path_str.len(),
            awq_descs.as_ptr(), awq_descs.len(),
            std::ptr::null(), 0,
        );
        assert_eq!(rc, 0);

        // Live file exists and parses.
        assert!(final_path.exists(), "final sidecar must exist after rc=0");
        let raw = std::fs::read_to_string(&final_path).unwrap();
        let _json: serde_json::Value = serde_json::from_str(&raw).unwrap();

        // Tmp sibling MUST NOT remain after a successful write.
        let tmp_sibling = final_path.with_extension("tmp");
        assert!(
            !tmp_sibling.exists(),
            "tmp sibling at {} must be renamed away on success",
            tmp_sibling.display()
        );
    }
}

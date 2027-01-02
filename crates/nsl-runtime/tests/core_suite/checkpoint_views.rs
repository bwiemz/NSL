//! Checkpoint writers and readers go by a tensor's shape and strides, not by
//! the order its bytes happen to have in memory.
//!
//! Two programs corrupted data without a word. A 1-D expanded field
//! (`tensor([3.0]).expand([2])`, one element in memory) was saved as two
//! elements, the second read past the buffer. `model_load` into a transposed
//! field wrote the file's row-major values in storage order, so
//! `[[0, 1], [2, 3]]` came back as `[[0, 2], [1, 3]]`.
//!
//! Every tensor here is built over a buffer the test owns, so what a writer
//! read and what a reader wrote are visible byte for byte.

use std::ffi::CString;
use std::path::{Path, PathBuf};

use nsl_abi::wire::dtype::{
    DTYPE_BF16, DTYPE_CUSTOM_START, DTYPE_F32, DTYPE_F64, DTYPE_FP8E4M3, DTYPE_FP8E5M2,
    DTYPE_FP16, DTYPE_I32, DTYPE_INT8, DTYPE_U16_SEGMENT, DTYPE_U16_TOKEN,
};
use nsl_runtime::checkpoint::{
    nsl_model_load, nsl_model_load_named, nsl_model_save, nsl_train_checkpoint_load,
    nsl_train_checkpoint_save,
};
use nsl_runtime::list::{nsl_list_new, nsl_list_push};
use nsl_runtime::tensor::int8_blockwise::{
    nsl_tensor_dequant_int8_blockwise, nsl_tensor_quant_int8_blockwise,
};
use nsl_runtime::tensor::{
    nsl_finalize_dtype_registry, nsl_register_custom_dtype, nsl_tensor_expand,
    nsl_tensor_from_static, nsl_tensor_get, nsl_tensor_transpose,
};
use nsl_runtime::weight_provider::nsl_standalone_init_embedded;

/// Every dtype a parameter is saved as, with its element width.
const DTYPES: [(u16, usize); 10] = [
    (DTYPE_F64, 8),
    (DTYPE_F32, 4),
    (DTYPE_FP16, 2),
    (DTYPE_BF16, 2),
    (DTYPE_INT8, 1),
    (DTYPE_FP8E4M3, 1),
    (DTYPE_FP8E5M2, 1),
    (DTYPE_U16_TOKEN, 2),
    (DTYPE_U16_SEGMENT, 2),
    (DTYPE_I32, 4),
];

fn list_of(values: &[i64]) -> i64 {
    let list = nsl_list_new();
    for &v in values {
        nsl_list_push(list, v);
    }
    list
}

fn names_of(names: &[&str]) -> i64 {
    let ptrs: Vec<i64> = names
        .iter()
        .map(|n| CString::new(*n).unwrap().into_raw() as i64)
        .collect();
    list_of(&ptrs)
}

/// A CPU tensor over a leaked, 8-byte aligned copy of `bytes`, and that buffer.
fn cpu_tensor(bytes: &[u8], dims: &[i64], dtype: u16) -> (i64, *const u8) {
    let words: &'static mut [u64] =
        Box::leak(vec![0u64; bytes.len().div_ceil(8)].into_boxed_slice());
    let data = words.as_mut_ptr().cast::<u8>();
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
    (
        nsl_tensor_from_static(data as i64, list_of(dims), i64::from(dtype)),
        data,
    )
}

fn bytes_at(data: *const u8, len: usize) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(data, len) }.to_vec()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `n` elements of `size` bytes, no two bytes of a small tensor alike.
fn pattern(n: usize, size: usize, seed: u8) -> Vec<u8> {
    (0..n * size).map(|i| seed.wrapping_add(i as u8)).collect()
}

/// The row-major bytes of the transpose of the row-major `rows` x `cols` `bytes`.
fn transposed(bytes: &[u8], rows: usize, cols: usize, size: usize) -> Vec<u8> {
    let element = |r: usize, c: usize| &bytes[(r * cols + c) * size..(r * cols + c + 1) * size];
    (0..cols)
        .flat_map(|c| (0..rows).flat_map(move |r| element(r, c).to_vec()))
        .collect()
}

/// A scratch directory per test: tests run on parallel threads.
fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("nsl_ckpt_views_{}_{test}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn save(path: &Path, tensor: i64) {
    let p = path.to_str().expect("utf-8 path");
    nsl_model_save(
        p.as_ptr() as i64,
        p.len() as i64,
        names_of(&["w"]),
        list_of(&[tensor]),
    );
}

fn load(path: &Path, tensor: i64) {
    let p = path.to_str().expect("utf-8 path");
    nsl_model_load(p.as_ptr() as i64, p.len() as i64, list_of(&[tensor]));
}

/// The data section of a one-parameter file, whose header says it holds `len`
/// bytes.
fn payload(path: &Path, len: usize) -> Vec<u8> {
    let file = std::fs::read(path).expect("read checkpoint");
    let header = u64::from_le_bytes(file[8..16].try_into().unwrap()) as usize;
    let text = String::from_utf8_lossy(&file[16..16 + header]);
    assert!(text.contains(&format!("\"nbytes\":{len}}}")), "{text}");
    assert!(text.ends_with(r#","layout":"row-major"}"#), "{text}");
    let data_start = (16 + header).next_multiple_of(64);
    assert_eq!(file.len(), data_start + len, "the file ends with the data");
    file[data_start..].to_vec()
}

#[test]
fn a_transposed_field_loads_and_saves_in_the_order_of_its_shape() {
    let dir = scratch("transposed");
    for (dtype, size) in DTYPES {
        let values = pattern(6, size, 1);
        let file = dir.join(format!("{dtype}.nslm"));
        let (source, _) = cpu_tensor(&values, &[2, 3], dtype);
        save(&file, source);

        // A [2, 3] field that is the transpose of [3, 2] storage.
        let (storage, data) = cpu_tensor(&vec![0; 6 * size], &[3, 2], dtype);
        let field = nsl_tensor_transpose(storage, 0, 1);
        load(&file, field);
        assert_eq!(
            bytes_at(data, 6 * size),
            transposed(&values, 2, 3, size),
            "load, dtype {dtype}"
        );

        // Saving the view writes what was loaded, not the storage.
        let again = dir.join(format!("{dtype}_again.nslm"));
        save(&again, field);
        assert_eq!(payload(&again, 6 * size), values, "save, dtype {dtype}");
    }
}

#[test]
fn an_expanded_tensor_saves_every_element_of_its_shape() {
    let dir = scratch("expanded");
    // 1-D, long enough that reading `data[0 .. len]` leaves the allocation.
    let (one, _) = cpu_tensor(&f32_bytes(&[3.0]), &[1], DTYPE_F32);
    let wide = nsl_tensor_expand(one, list_of(&[1000]));
    let file = dir.join("wide.nslm");
    save(&file, wide);
    assert_eq!(payload(&file, 4000), f32_bytes(&[3.0; 1000]));

    let (fresh, data) = cpu_tensor(&[0; 4000], &[1000], DTYPE_F32);
    load(&file, fresh);
    assert_eq!(bytes_at(data, 4000), f32_bytes(&[3.0; 1000]));

    let (row, _) = cpu_tensor(&f32_bytes(&[1.0, 2.0, 3.0]), &[1, 3], DTYPE_F32);
    let rows = nsl_tensor_expand(row, list_of(&[2, 3]));
    let file = dir.join("rows.nslm");
    save(&file, rows);
    assert_eq!(
        payload(&file, 24),
        f32_bytes(&[1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    );

    // Values that agree across the repeated elements load into the view.
    let (storage, data) = cpu_tensor(&[0; 12], &[1, 3], DTYPE_F32);
    load(&file, nsl_tensor_expand(storage, list_of(&[2, 3])));
    assert_eq!(bytes_at(data, 12), f32_bytes(&[1.0, 2.0, 3.0]));
}

#[test]
fn blockwise_int8_keeps_its_scales() {
    let dir = scratch("blockwise");
    let values: Vec<f32> = (0..100).map(|i| (i as f32 - 50.0) * 0.25).collect();
    let (dense, _) = cpu_tensor(&f32_bytes(&values), &[100], DTYPE_F32);
    let packed = nsl_tensor_quant_int8_blockwise(dense, 0);
    let file = dir.join("blockwise.nslm");
    save(&file, packed);
    // 100 values and one f32 scale for each of the two blocks of 64.
    let saved = payload(&file, 108);

    let (zeros, _) = cpu_tensor(&[0; 400], &[100], DTYPE_F32);
    let target = nsl_tensor_quant_int8_blockwise(zeros, 0);
    load(&file, target);
    let restored = nsl_tensor_dequant_int8_blockwise(target);
    let expected = nsl_tensor_dequant_int8_blockwise(packed);
    for i in 0..100 {
        assert_eq!(
            nsl_tensor_get(restored, list_of(&[i])),
            nsl_tensor_get(expected, list_of(&[i])),
            "element {i}"
        );
    }
    let again = dir.join("again.nslm");
    save(&again, target);
    assert_eq!(payload(&again, 108), saved);
}

/// A file as builds before the layout record wrote it: no `layout` in the
/// header. `entries` are (name, shape, dtype name, bytes).
fn unmarked_file(path: &Path, entries: &[(&str, &str, &str, Vec<u8>)]) {
    let mut params = Vec::new();
    let mut data = Vec::new();
    for (name, shape, dtype, bytes) in entries {
        params.push(format!(
            r#"{{"name":"{name}","shape":{shape},"dtype":"{dtype}","offset":{},"nbytes":{}}}"#,
            data.len(),
            bytes.len()
        ));
        data.extend_from_slice(bytes);
    }
    let header = format!(r#"{{"params":[{}]}}"#, params.join(","));
    let mut file = b"NSLM".to_vec();
    file.extend_from_slice(&1u32.to_le_bytes());
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(header.as_bytes());
    file.resize(file.len().next_multiple_of(64), 0);
    file.extend_from_slice(&data);
    std::fs::write(path, file).expect("write checkpoint");
}

/// An earlier build saved a 1-D expanded field as its one element followed by
/// the memory past it. That file still loads into the field it came from.
#[test]
fn an_earlier_build_s_expanded_field_loads_its_one_value() {
    let dir = scratch("unmarked_expanded");
    let file = dir.join("old.nslm");
    let junk = f32_bytes(&[3.0, 0.0, -7.5, 1e9]);
    unmarked_file(&file, &[("w", "[4]", "f32", junk)]);

    // One element of the field's, then memory that is not.
    let (one, data) = cpu_tensor(&f32_bytes(&[0.0, 5.0, 5.0, 5.0]), &[1], DTYPE_F32);
    load(&file, nsl_tensor_expand(one, list_of(&[4])));
    assert_eq!(bytes_at(data, 16), f32_bytes(&[3.0, 5.0, 5.0, 5.0]));
}

/// An earlier build saved a block-packed custom dtype as one element size per
/// element: the blocks, then whatever lay past them.
#[test]
fn an_earlier_build_s_block_packed_field_loads_its_blocks() {
    // Two 4-bit values to a byte: 64 of them in 32 bytes.
    nsl_register_custom_dtype(
        i64::from(DTYPE_CUSTOM_START),
        "nib".as_ptr() as i64,
        3,
        4,
        2,
        1,
        0,
        0,
    );
    nsl_finalize_dtype_registry();

    let dir = scratch("unmarked_blocks");
    let file = dir.join("old.nslm");
    let blocks = pattern(32, 1, 9);
    let recorded = [blocks.clone(), pattern(32, 1, 200)].concat();
    let custom = format!("custom{DTYPE_CUSTOM_START}");
    unmarked_file(
        &file,
        &[
            ("q", "[64]", &custom, recorded),
            ("w", "[2]", "f32", f32_bytes(&[1.0, 2.0])),
        ],
    );

    let (q, q_data) = cpu_tensor(&[0xEE; 64], &[64], DTYPE_CUSTOM_START);
    let (w, w_data) = cpu_tensor(&[0; 8], &[2], DTYPE_F32);
    let p = file.to_str().expect("utf-8 path");
    nsl_model_load(p.as_ptr() as i64, p.len() as i64, list_of(&[q, w]));
    assert_eq!(bytes_at(q_data, 32), blocks);
    assert_eq!(
        bytes_at(q_data, 64)[32..],
        [0xEE; 32],
        "nothing past the blocks"
    );
    assert_eq!(bytes_at(w_data, 8), f32_bytes(&[1.0, 2.0]));

    let again = dir.join("again.nslm");
    save(&again, q);
    assert_eq!(payload(&again, 32), blocks);
}

#[test]
fn a_train_checkpoint_resumes_into_strided_parameters_and_moments() {
    let dir = scratch("train");
    let path = dir.join("train.nslm");
    let p = path.to_str().expect("utf-8 path");

    // theta: a transposed f32 parameter and an fp16 one; m: bf16 and f32;
    // v: f32. Every one a transposed view.
    let kinds: [(u16, usize); 6] = [
        (DTYPE_F32, 4),
        (DTYPE_FP16, 2),
        (DTYPE_BF16, 2),
        (DTYPE_F32, 4),
        (DTYPE_F32, 4),
        (DTYPE_F32, 4),
    ];
    let view = |bytes: &[u8], dtype: u16| {
        let (storage, data) = cpu_tensor(bytes, &[3, 2], dtype);
        (nsl_tensor_transpose(storage, 0, 1), data)
    };
    let storage: Vec<Vec<u8>> = kinds
        .iter()
        .enumerate()
        .map(|(i, &(_, size))| pattern(6, size, 1 + 24 * i as u8))
        .collect();
    let live: Vec<i64> = kinds
        .iter()
        .zip(&storage)
        .map(|(&(dtype, _), bytes)| view(bytes, dtype).0)
        .collect();
    let names = names_of(&["a", "b"]);
    nsl_train_checkpoint_save(
        p.as_ptr() as i64,
        p.len() as i64,
        names,
        list_of(&live[0..2]),
        list_of(&live[2..4]),
        list_of(&live[4..6]),
        7,
        0,
        0,
    );

    // The files hold each tensor in the row-major order of its [2, 3] shape.
    let logical: Vec<Vec<u8>> = kinds
        .iter()
        .zip(&storage)
        .map(|(&(_, size), bytes)| transposed(bytes, 3, 2, size))
        .collect();
    let model = std::fs::read(&path).expect("model file");
    assert!(model.ends_with(&[logical[0].clone(), logical[1].clone()].concat()));
    let sidecar = std::fs::read(format!("{p}.optim")).expect("sidecar");
    assert!(sidecar.ends_with(&logical[2..6].concat()));

    let fresh: Vec<(i64, *const u8)> = kinds
        .iter()
        .map(|&(dtype, size)| view(&vec![0; 6 * size], dtype))
        .collect();
    let handles: Vec<i64> = fresh.iter().map(|&(t, _)| t).collect();
    let step = nsl_train_checkpoint_load(
        p.as_ptr() as i64,
        p.len() as i64,
        names,
        list_of(&handles[0..2]),
        list_of(&handles[2..4]),
        list_of(&handles[4..6]),
        0,
        1,
    );
    assert_eq!(step, 7);
    for (i, (&(_, data), expected)) in fresh.iter().zip(&storage).enumerate() {
        assert_eq!(&bytes_at(data, expected.len()), expected, "tensor {i}");
    }
}

/// The provider is process-wide and every later `model_load` reads from it, so
/// a test that arms it runs again in a process of its own: `None` in that
/// child, which then does the work, and the child's outcome in the parent.
fn in_own_process(test: &str) -> Option<std::process::Output> {
    const CHILD: &str = "NSL_CKPT_VIEWS_EMBEDDED";
    if std::env::var_os(CHILD).is_some() {
        return None;
    }
    let child = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", &format!("checkpoint_views::{test}"), "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .output()
        .expect("spawn the child");
    Some(child)
}

/// Arm the provider the way a standalone build does: every tensor as f64,
/// `entries` (name, shape, values) in the order given.
fn embed(entries: &[(&str, &[i64], &[f64])]) {
    let mut params = Vec::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, shape, values) in entries {
        params.push(format!(
            r#"{{"name":"{name}","shape":{shape:?},"dtype":"f64","offset":{},"nbytes":{}}}"#,
            data.len(),
            values.len() * 8
        ));
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    }
    let header = format!(r#"{{"params":[{}]}}"#, params.join(","));
    let mut blob = b"NSLW".to_vec();
    blob.extend_from_slice(&1u32.to_le_bytes());
    blob.extend_from_slice(&(header.len() as u64).to_le_bytes());
    blob.extend_from_slice(header.as_bytes());
    blob.resize(blob.len().next_multiple_of(64), 0);
    blob.extend_from_slice(&data);
    let blob: &'static [u8] = Box::leak(blob.into_boxed_slice());
    nsl_standalone_init_embedded(blob.as_ptr() as i64, blob.len() as i64);
}

/// `model_load` as compiled code calls it.
fn load_named(names: &[&str], tensors: &[i64]) {
    let p = "unused.nslm";
    nsl_model_load_named(
        p.as_ptr() as i64,
        p.len() as i64,
        names_of(names),
        list_of(tensors),
    );
}

#[test]
fn embedded_weights_fill_a_transposed_field() {
    if let Some(child) = in_own_process("embedded_weights_fill_a_transposed_field") {
        assert!(
            child.status.success(),
            "{}",
            String::from_utf8_lossy(&child.stderr)
        );
        return;
    }
    embed(&[("w", &[2, 2], &[0.0, 1.0, 2.0, 3.0])]);
    let (storage, data) = cpu_tensor(&[0; 16], &[2, 2], DTYPE_F32);
    load_named(&["w"], &[nsl_tensor_transpose(storage, 0, 1)]);
    assert_eq!(bytes_at(data, 16), f32_bytes(&[0.0, 2.0, 1.0, 3.0]));
}

/// The blob is sorted by name and holds f64. Fields declared `z`, `a` got each
/// other's values, and an f32 field got the f64 bytes.
#[test]
fn embedded_weights_go_to_parameters_by_name_in_their_dtype() {
    if let Some(child) =
        in_own_process("embedded_weights_go_to_parameters_by_name_in_their_dtype")
    {
        assert!(
            child.status.success(),
            "{}",
            String::from_utf8_lossy(&child.stderr)
        );
        return;
    }
    embed(&[
        ("a", &[2], &[30.0, 40.0]),
        ("b", &[2], &[1.5, -2.0]),
        ("d", &[1], &[0.5]),
        ("m.blocks.0.w", &[2], &[5.0, 6.0]),
        ("unused", &[1], &[9.0]),
        ("z", &[2], &[1.0, 2.0]),
    ]);
    let names = ["z", "a", "b", "blocks[0].w", "d", "inv_freq"];
    let dtypes = [
        DTYPE_F32, DTYPE_F32, DTYPE_BF16, DTYPE_FP16, DTYPE_F64, DTYPE_F32,
    ];
    let shapes: [i64; 6] = [2, 2, 2, 2, 1, 1];
    let fields: Vec<(i64, *const u8)> = dtypes
        .iter()
        .zip(shapes)
        .map(|(&dtype, n)| cpu_tensor(&[0; 8], &[n], dtype))
        .collect();
    let handles: Vec<i64> = fields.iter().map(|&(t, _)| t).collect();
    load_named(&names, &handles);

    let bytes = |i: usize, len: usize| bytes_at(fields[i].1, len);
    assert_eq!(bytes(0, 8), f32_bytes(&[1.0, 2.0]), "z");
    assert_eq!(bytes(1, 8), f32_bytes(&[30.0, 40.0]), "a");
    // bf16 1.5, -2.0 and fp16 5.0, 6.0.
    assert_eq!(bytes(2, 4), [0xC0, 0x3F, 0x00, 0xC0], "b");
    assert_eq!(bytes(3, 4), [0x00, 0x45, 0x00, 0x46], "blocks[0].w");
    assert_eq!(bytes(4, 8), 0.5f64.to_le_bytes(), "d");
    assert_eq!(bytes(5, 4), f32_bytes(&[0.0]), "a buffer the blob lacks");
}

/// `model_load(m.enc, ..)` names `enc`'s own fields, and the parent has a `w`
/// too. The blob's `w` was taken for `enc.w`.
#[test]
fn embedded_weights_of_a_sub_model_are_not_taken_from_its_parent() {
    if let Some(child) =
        in_own_process("embedded_weights_of_a_sub_model_are_not_taken_from_its_parent")
    {
        assert!(
            child.status.success(),
            "{}",
            String::from_utf8_lossy(&child.stderr)
        );
        return;
    }
    embed(&[
        ("enc.v", &[2], &[3.0, 4.0]),
        ("enc.w", &[2], &[1.0, 2.0]),
        ("w", &[2], &[999.0, 999.0]),
    ]);
    let (w, w_data) = cpu_tensor(&[0; 8], &[2], DTYPE_F32);
    let (v, v_data) = cpu_tensor(&[0; 8], &[2], DTYPE_F32);
    load_named(&["w", "v"], &[w, v]);
    assert_eq!(bytes_at(w_data, 8), f32_bytes(&[1.0, 2.0]), "w");
    assert_eq!(bytes_at(v_data, 8), f32_bytes(&[3.0, 4.0]), "v");
}

/// Where more than one path of the blob has all of a model's parameters, or
/// only a path a load does not read, the names do not say which are meant.
/// Every one of these loads took the parent's `w`.
#[test]
fn embedded_weights_refuse_a_sub_model_they_cannot_place() {
    const CASE: &str = "NSL_CKPT_VIEWS_REFUSAL";
    let cases: [(&str, [&str; 4], &str); 4] = [
        (
            "child",
            ["enc.v", "enc.w", "v", "w"],
            "matches more than one tensor in the weights (w, enc.w)",
        ),
        (
            "grandchild",
            ["mid.enc.v", "mid.enc.w", "v", "w"],
            "matches more than one tensor in the weights (w, mid.enc.w)",
        ),
        (
            "element",
            ["blocks.1.v", "blocks.1.w", "v", "w"],
            "matches more than one tensor in the weights (w, blocks[1].w)",
        ),
        (
            "element only",
            ["blocks.1.v", "blocks.1.w", "head.v", "w"],
            "only under 'blocks[1].'",
        ),
    ];
    if let Ok(case) = std::env::var(CASE) {
        let (_, names, _) = cases.iter().find(|c| c.0 == case).expect("a case");
        let entries: Vec<(&str, &[i64], &[f64])> = names
            .iter()
            .map(|&name| (name, &[2i64][..], &[1.0, 2.0][..]))
            .collect();
        embed(&entries);
        let fields = [0, 1].map(|_| cpu_tensor(&[0; 16], &[2], DTYPE_F64).0);
        load_named(&["w", "v"], &fields);
        return;
    }
    for (case, _, message) in cases {
        let child = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "checkpoint_views::embedded_weights_refuse_a_sub_model_they_cannot_place",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CASE, case)
            .output()
            .expect("spawn the child");
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert!(!child.status.success(), "{case} loaded: {stderr}");
        assert!(stderr.contains(message), "{case}: {stderr}");
    }
}

#[test]
fn embedded_weights_refuse_what_does_not_fit_a_parameter() {
    const CASE: &str = "NSL_CKPT_VIEWS_REFUSAL";
    let cases = [
        ("missing", "no tensor named 'q'"),
        ("shape", "has shape [2] in the weights but [1, 2] in the model"),
        ("twice", "matches more than one tensor"),
        ("dtype", "has dtype int8 in the model"),
    ];
    if let Ok(case) = std::env::var(CASE) {
        embed(&[
            ("Dec.v", &[1], &[1.0]),
            ("Enc.v", &[1], &[2.0]),
            ("w", &[2], &[3.0, 4.0]),
        ]);
        let (name, dims, dtype): (&str, &[i64], u16) = match case.as_str() {
            "missing" => ("q", &[2], DTYPE_F32),
            "shape" => ("w", &[1, 2], DTYPE_F32),
            "twice" => ("v", &[1], DTYPE_F32),
            _ => ("w", &[2], DTYPE_INT8),
        };
        load_named(&[name], &[cpu_tensor(&[0; 8], dims, dtype).0]);
        return;
    }
    for (case, message) in cases {
        let child = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "checkpoint_views::embedded_weights_refuse_what_does_not_fit_a_parameter",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CASE, case)
            .output()
            .expect("spawn the child");
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert!(!child.status.success(), "{case} loaded: {stderr}");
        assert!(stderr.contains(message), "{case}: {stderr}");
    }
}

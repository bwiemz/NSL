//! The synthetic CPDT calibration weights, as bytes and as files.
//!
//! `calib_small` (69 MB) and `calib_medium` (~1 GB) are generated, not
//! committed: the same seed gives the same tensors. `calib_tiny` is committed,
//! and `cpdt_sensitivity_snapshot.rs` checks that this generator still
//! reproduces it, which is what notices a `rand` upgrade that changes the
//! stream.
//!
//! Shared by the tests that read the weights and by the
//! `cpdt_fixture_generate` binary, which includes this file by path.
//!
//! Init scheme: Kaiming-normal for projection weights, ones for norm scales,
//! zeros for biases (when present). Box-Muller from `StdRng` with a fixed
//! seed. Output is little-endian safetensors.

use std::collections::HashMap;

use half::f16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use safetensors::tensor::{serialize, TensorView};
use safetensors::Dtype;

const SEED: u64 = 0xC9D7DA7ACA15B;

#[derive(Clone, Copy)]
struct TransformerShape {
    layers: u32,
    d_model: u32,
    d_ffn: u32,
    vocab: u32,
    tied_embeddings: bool,
    bias_schedule: BiasSchedule,
}

#[derive(Clone, Copy)]
enum BiasSchedule {
    None,
    MixedHalf,
}

fn calib_tiny() -> TransformerShape {
    TransformerShape {
        layers: 2,
        d_model: 128,
        d_ffn: 512,
        vocab: 256,
        tied_embeddings: false,
        bias_schedule: BiasSchedule::None,
    }
}

fn calib_small() -> TransformerShape {
    TransformerShape {
        layers: 8,
        d_model: 512,
        d_ffn: 1792,
        vocab: 8192,
        tied_embeddings: true,
        bias_schedule: BiasSchedule::None,
    }
}

fn calib_medium() -> TransformerShape {
    TransformerShape {
        layers: 16,
        d_model: 1024,
        d_ffn: 4096,
        vocab: 32768,
        tied_embeddings: false,
        bias_schedule: BiasSchedule::MixedHalf,
    }
}

#[derive(Copy, Clone)]
enum DType {
    F32,
    F16,
}

fn dtype_to_st(d: DType) -> Dtype {
    match d {
        DType::F32 => Dtype::F32,
        DType::F16 => Dtype::F16,
    }
}

struct TensorPayload {
    shape: Vec<usize>,
    dtype: Dtype,
    bytes: Vec<u8>,
}

/// The safetensors bytes of the named fixture.
pub fn fixture_bytes(name: &str) -> Vec<u8> {
    let (shape, dtype) = match name {
        "calib_tiny" => (calib_tiny(), DType::F32),
        "calib_small" => (calib_small(), DType::F16),
        "calib_medium" => (calib_medium(), DType::F16),
        other => panic!("unknown CPDT calibration fixture `{other}`"),
    };
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut tensors: HashMap<String, TensorPayload> = HashMap::new();

    let d_model = shape.d_model as usize;
    let d_ffn = shape.d_ffn as usize;
    let vocab = shape.vocab as usize;

    tensors.insert(
        "tok_embeddings.weight".into(),
        TensorPayload {
            shape: vec![vocab, d_model],
            dtype: dtype_to_st(dtype),
            bytes: kaiming_normal_tensor(&mut rng, &[vocab, d_model], dtype, d_model),
        },
    );

    for l in 0..shape.layers {
        let has_bias = match shape.bias_schedule {
            BiasSchedule::None => false,
            BiasSchedule::MixedHalf => l < shape.layers / 2,
        };

        for proj in &["wq", "wk", "wv", "wo"] {
            let w = kaiming_normal_tensor(&mut rng, &[d_model, d_model], dtype, d_model);
            tensors.insert(
                format!("blocks.{l}.attn.{proj}.weight"),
                TensorPayload {
                    shape: vec![d_model, d_model],
                    dtype: dtype_to_st(dtype),
                    bytes: w,
                },
            );
            if has_bias {
                let b = zeros_tensor(&[d_model], dtype);
                tensors.insert(
                    format!("blocks.{l}.attn.{proj}.bias"),
                    TensorPayload {
                        shape: vec![d_model],
                        dtype: dtype_to_st(dtype),
                        bytes: b,
                    },
                );
            }
        }

        for nname in &["attn_norm", "ffn_norm"] {
            tensors.insert(
                format!("blocks.{l}.{nname}.weight"),
                TensorPayload {
                    shape: vec![d_model],
                    dtype: dtype_to_st(dtype),
                    bytes: ones_tensor(&[d_model], dtype),
                },
            );
        }

        for (fname, rows, cols) in &[
            ("w_gate", d_ffn, d_model),
            ("w_up", d_ffn, d_model),
            ("w_down", d_model, d_ffn),
        ] {
            let w = kaiming_normal_tensor(&mut rng, &[*rows, *cols], dtype, *cols);
            tensors.insert(
                format!("blocks.{l}.ffn.{fname}.weight"),
                TensorPayload {
                    shape: vec![*rows, *cols],
                    dtype: dtype_to_st(dtype),
                    bytes: w,
                },
            );
        }
    }

    tensors.insert(
        "norm.weight".into(),
        TensorPayload {
            shape: vec![d_model],
            dtype: dtype_to_st(dtype),
            bytes: ones_tensor(&[d_model], dtype),
        },
    );

    if !shape.tied_embeddings {
        tensors.insert(
            "output.weight".into(),
            TensorPayload {
                shape: vec![vocab, d_model],
                dtype: dtype_to_st(dtype),
                bytes: kaiming_normal_tensor(&mut rng, &[vocab, d_model], dtype, d_model),
            },
        );
    }

    let views: HashMap<String, TensorView<'_>> = tensors
        .iter()
        .map(|(k, payload)| {
            let view =
                TensorView::new(payload.dtype, payload.shape.clone(), payload.bytes.as_slice())
                    .unwrap();
            (k.clone(), view)
        })
        .collect();
    serialize(&views, None).unwrap()
}

/// Uniform in [0, 1): what `random_range(0.0..1.0)` returns, written out
/// because a debug build of the generic version takes most of a minute for
/// calib_small's 69M draws.
fn unit(rng: &mut StdRng) -> f64 {
    f64::from_bits(0x3FF0_0000_0000_0000 | (rng.next_u64() >> 12)) - 1.0
}

fn kaiming_normal_tensor(rng: &mut StdRng, shape: &[usize], dtype: DType, fan_in: usize) -> Vec<u8> {
    let numel: usize = shape.iter().product();
    let stddev = (2.0_f64 / fan_in as f64).sqrt();
    let mut f32_vals = Vec::with_capacity(numel);
    for _ in 0..numel {
        let u1 = 1e-10 + unit(rng) * (1.0 - 1e-10);
        let u2 = unit(rng);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        f32_vals.push((z * stddev) as f32);
    }
    encode(dtype, &f32_vals)
}

fn zeros_tensor(shape: &[usize], dtype: DType) -> Vec<u8> {
    let numel: usize = shape.iter().product();
    encode(dtype, &vec![0.0_f32; numel])
}

fn ones_tensor(shape: &[usize], dtype: DType) -> Vec<u8> {
    let numel: usize = shape.iter().product();
    encode(dtype, &vec![1.0_f32; numel])
}

fn encode(dtype: DType, vals: &[f32]) -> Vec<u8> {
    match dtype {
        DType::F32 => vals.iter().flat_map(|x| x.to_le_bytes()).collect(),
        DType::F16 => vals
            .iter()
            .flat_map(|x| f16::from_f32(*x).to_le_bytes())
            .collect(),
    }
}

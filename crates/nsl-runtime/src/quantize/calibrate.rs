//! Activation-aware (AWQ) and clipped-absmax MSE weight quantization calibration.
//!
//! - [`nsl_qtensor_quantize_mse`]: calibration-free optimal clipping search per
//!   tensor / channel / group, minimizing `sum_i (w_i - dequant(quant(w_i)))^2`.
//! - [`nsl_qtensor_calibrate_awq`]: activation-aware salience scaling (AWQ,
//!   Lin et al. 2023): computes per-input-channel activation mean magnitude
//!   `s_act[k] = mean_m |X[m, k]|`, grid-searches `alpha in {0.0, 0.1, ..., 1.0}`
//!   to minimize output reconstruction MSE `||X W - X (dequant(quant(W * s)) / s)||_2^2`,
//!   and stores `1 / s*` in `QuantizedTensor.channel_scales` so both
//!   `dequantize` and `matmul_mixed` unscale accurately.

use crate::quantize::{
    DTYPE_AWQ4, DTYPE_FP8_E4M3, DTYPE_INT4, DTYPE_INT8, GRAN_PER_GROUP,
    compute_fp8_scale, compute_group_params_rtn, compute_scale_zp, dequantize_fp8_val,
    dequantize_val, granularity_axis_error, logical_values_f64, quantize_fp8_val, quantize_val,
    quantize_values_with_solver, set_channel_scales,
};
use crate::tensor::NslTensor;

const MSE_CLIP_GRID: [f64; 11] = [0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.925, 0.95, 1.00];
const AWQ_ALPHA_GRID: [f64; 11] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

/// Compute optimal `(scale, zp)` for a group slice by searching clipped ranges
/// that minimize squared quantization reconstruction error.
pub(crate) fn compute_group_params_mse(dtype: i64, values: &[f64]) -> (f32, u8) {
    if values.len() <= 2 {
        return compute_group_params_rtn(dtype, values);
    }

    match dtype {
        DTYPE_FP8_E4M3 => {
            let base_scale = compute_fp8_scale(values);
            if base_scale <= 1e-12 {
                return (1.0, 0);
            }
            let mut best_scale = base_scale;
            let mut best_err = f64::INFINITY;
            for &ratio in &MSE_CLIP_GRID {
                let s = (base_scale as f64 * ratio).max(1e-12) as f32;
                let mut err = 0.0_f64;
                for &v in values {
                    let q = quantize_fp8_val(v, s);
                    let d = dequantize_fp8_val(q, s) - v;
                    err += d * d;
                }
                if err < best_err {
                    best_err = err;
                    best_scale = s;
                }
            }
            (best_scale, 0)
        }
        DTYPE_INT8 | DTYPE_INT4 | DTYPE_AWQ4 => {
            let qmax = if dtype == DTYPE_INT8 { 255.0 } else { 15.0 };
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for &v in values {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let min_v = min_v.min(0.0);
            let max_v = max_v.max(0.0);
            if max_v - min_v < 1e-7 {
                return compute_scale_zp(values, 0.0, qmax);
            }

            let mut best = compute_scale_zp(values, 0.0, qmax);
            let mut best_err = f64::INFINITY;
            for &ratio in &MSE_CLIP_GRID {
                let cmin = min_v * ratio;
                let cmax = max_v * ratio;
                let range = cmax - cmin;
                if range < 1e-7 {
                    continue;
                }
                let scale = (range / qmax) as f32;
                let zp = (-cmin / scale as f64).round().clamp(0.0, qmax) as u8;
                let mut err = 0.0_f64;
                for &v in values {
                    let q = quantize_val(v, scale, zp, 0.0, qmax);
                    let d = dequantize_val(q, scale, zp) - v;
                    err += d * d;
                }
                if err < best_err {
                    best_err = err;
                    best = (scale, zp);
                }
            }
            best
        }
        _ => compute_group_params_rtn(dtype, values),
    }
}

/// Quantize a tensor using clipped-absmax MSE optimal scale search per tensor / channel / group.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_qtensor_quantize_mse(
    tensor_ptr: i64,
    dtype: i64,
    granularity: i64,
    gran_axis: i64,
    group_size: i64,
) -> i64 {
    let tensor = NslTensor::from_ptr_ref(tensor_ptr);
    let ndim = tensor.ndim;

    if let Some(msg) = granularity_axis_error(granularity, ndim, gran_axis) {
        crate::fatal::die(crate::fatal::Fatal::ShapeMismatch, &msg);
    }
    if granularity == GRAN_PER_GROUP && group_size <= 0 {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!("quantize_mse: per-group quantization needs a positive group size (got {group_size})"),
        );
    }
    if !matches!(dtype, DTYPE_INT8 | DTYPE_INT4 | DTYPE_FP8_E4M3 | DTYPE_AWQ4) {
        crate::nsl_log!(WARN, "nsl", "nsl: unknown quantization dtype {}", dtype);
        std::process::abort();
    }

    let shape: Vec<i64> = (0..ndim as usize)
        .map(|d| unsafe { *tensor.shape.add(d) })
        .collect();
    let src = logical_values_f64(tensor_ptr);

    let qt = quantize_values_with_solver(
        &src,
        &shape,
        dtype,
        granularity,
        gran_axis,
        group_size,
        |vals| compute_group_params_mse(dtype, vals),
    );
    qt as i64
}

/// Quantize `w_scaled` (length `k * n`) and return its dequantized values in `f64`
/// using the exact same quantization geometry `(dtype, granularity, gran_axis, group_size)`.
fn quant_dequant_2d_f64(
    w_scaled: &[f64],
    k: usize,
    n: usize,
    dtype: i64,
    granularity: i64,
    gran_axis: i64,
    group_size: i64,
) -> Vec<f64> {
    let shape = [k as i64, n as i64];
    let qt = quantize_values_with_solver(
        w_scaled,
        &shape,
        dtype,
        granularity,
        gran_axis,
        group_size,
        |vals| compute_group_params_mse(dtype, vals),
    );
    let deq_ptr = crate::quantize::dequantize_as(qt as i64, crate::tensor::DTYPE_F64);
    let out = logical_values_f64(deq_ptr);
    crate::tensor::nsl_tensor_free(deq_ptr);
    crate::quantize::nsl_qtensor_release(qt as i64);
    out
}

/// Activation-aware (AWQ) salience-scaled weight quantization.
///
/// Arguments:
/// - `weight_ptr`: weight `NslTensor`
/// - `calib_data_ptr`: calibration activation `NslTensor` (or `0` to fall back to MSE clipping)
/// - `dtype`: `0 = INT8, 1 = INT4, 2 = FP8_E4M3, 3 = AWQ4`
/// - `granularity`: `0 = PerTensor, 1 = PerChannel, 2 = PerGroup`
/// - `gran_axis`, `group_size`: quantization geometry
/// - `samples`: max calibration rows to inspect (`<= 0` uses all rows)
///
/// When `calib_data_ptr != 0`, `weight` is 2-D `[K, N]`, and `calib_data` has last
/// dimension `K`, runs AWQ salience-scale grid search over `alpha in [0, 1]` minimizing
/// `||X W - X W_hat||_2^2` and attaches `channel_scales[k] = 1 / s_k*` on the returned
/// `QuantizedTensor`. Otherwise falls back cleanly to [`nsl_qtensor_quantize_mse`].
#[unsafe(no_mangle)]
pub extern "C" fn nsl_qtensor_calibrate_awq(
    weight_ptr: i64,
    calib_data_ptr: i64,
    dtype: i64,
    granularity: i64,
    gran_axis: i64,
    group_size: i64,
    samples: i64,
) -> i64 {
    if calib_data_ptr == 0 {
        return nsl_qtensor_quantize_mse(weight_ptr, dtype, granularity, gran_axis, group_size);
    }

    let w_t = NslTensor::from_ptr_ref(weight_ptr);
    let x_t = NslTensor::from_ptr_ref(calib_data_ptr);

    if let Some(msg) = granularity_axis_error(granularity, w_t.ndim, gran_axis) {
        crate::fatal::die(crate::fatal::Fatal::ShapeMismatch, &msg);
    }
    if granularity == GRAN_PER_GROUP && group_size <= 0 {
        crate::fatal::die(
            crate::fatal::Fatal::ShapeMismatch,
            &format!("calibrate_awq: per-group quantization needs a positive group size (got {group_size})"),
        );
    }

    if w_t.ndim != 2 || x_t.ndim == 0 {
        return nsl_qtensor_quantize_mse(weight_ptr, dtype, granularity, gran_axis, group_size);
    }

    let k = unsafe { *w_t.shape.add(0) as usize };
    let n = unsafe { *w_t.shape.add(1) as usize };
    let x_last = unsafe { *x_t.shape.add(x_t.ndim as usize - 1) as usize };
    if k == 0 || n == 0 || x_last != k {
        return nsl_qtensor_quantize_mse(weight_ptr, dtype, granularity, gran_axis, group_size);
    }

    let w_vals = logical_values_f64(weight_ptr);
    let x_all = logical_values_f64(calib_data_ptr);
    let total_rows = x_all.len() / k;
    if total_rows == 0 {
        return nsl_qtensor_quantize_mse(weight_ptr, dtype, granularity, gran_axis, group_size);
    }
    let used_rows = if samples > 0 {
        total_rows.min(samples as usize)
    } else {
        total_rows
    };

    // 1. Per-input-channel activation salience: mean |X[:, k]| over used_rows.
    let mut s_act = vec![0.0_f64; k];
    for r in 0..used_rows {
        let row = &x_all[r * k..(r + 1) * k];
        for j in 0..k {
            s_act[j] += row[j].abs();
        }
    }
    let inv_rows = 1.0 / (used_rows as f64);
    for v in &mut s_act {
        *v = (*v * inv_rows).max(1e-8);
    }

    // Use up to 64 rows for fast output-reconstruction MSE scoring.
    let eval_rows = used_rows.min(64);
    let mut y_ref = vec![0.0_f64; eval_rows * n];
    for r in 0..eval_rows {
        let x_row = &x_all[r * k..(r + 1) * k];
        let y_row = &mut y_ref[r * n..(r + 1) * n];
        for kk in 0..k {
            let xv = x_row[kk];
            let w_row = &w_vals[kk * n..(kk + 1) * n];
            for nn in 0..n {
                y_row[nn] += xv * w_row[nn];
            }
        }
    }

    // 2. Grid search alpha in [0, 1] minimizing ||X W - X (dequant(quant(W*s)) / s)||_2^2.
    let mut best_scales = vec![1.0_f64; k];
    let mut best_err = f64::INFINITY;
    let mut w_scaled = vec![0.0_f64; k * n];
    let mut y_hat = vec![0.0_f64; eval_rows * n];

    for &alpha in &AWQ_ALPHA_GRID {
        let mut raw_s = vec![1.0_f64; k];
        let mut s_min = f64::INFINITY;
        let mut s_max = 0.0_f64;
        for j in 0..k {
            let s = s_act[j].powf(alpha);
            raw_s[j] = s;
            if s < s_min {
                s_min = s;
            }
            if s > s_max {
                s_max = s;
            }
        }
        let geom = (s_min * s_max).sqrt().max(1e-12);
        for s in &mut raw_s {
            *s = (*s / geom).clamp(1e-3, 1e3);
        }

        // Scale weight rows: W'[kk, nn] = W[kk, nn] * s[kk]
        for kk in 0..k {
            let s = raw_s[kk];
            let src_row = &w_vals[kk * n..(kk + 1) * n];
            let dst_row = &mut w_scaled[kk * n..(kk + 1) * n];
            for nn in 0..n {
                dst_row[nn] = src_row[nn] * s;
            }
        }

        // Quantize + dequantize W'
        let w_deq = quant_dequant_2d_f64(&w_scaled, k, n, dtype, granularity, gran_axis, group_size);

        // Score output MSE with unscaled weight W_hat[kk, nn] = w_deq[kk, nn] / s[kk]
        y_hat.fill(0.0);
        for r in 0..eval_rows {
            let x_row = &x_all[r * k..(r + 1) * k];
            let y_row = &mut y_hat[r * n..(r + 1) * n];
            for kk in 0..k {
                let xv = x_row[kk] / raw_s[kk];
                let w_row = &w_deq[kk * n..(kk + 1) * n];
                for nn in 0..n {
                    y_row[nn] += xv * w_row[nn];
                }
            }
        }
        let mut err = 0.0_f64;
        for (a, b) in y_hat.iter().zip(y_ref.iter()) {
            let d = a - b;
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_scales = raw_s;
        }
    }

    // 3. Final quantization with optimal salience scales + attach inverse scales (1 / s*).
    for kk in 0..k {
        let s = best_scales[kk];
        let src_row = &w_vals[kk * n..(kk + 1) * n];
        let dst_row = &mut w_scaled[kk * n..(kk + 1) * n];
        for nn in 0..n {
            dst_row[nn] = src_row[nn] * s;
        }
    }
    let shape = [k as i64, n as i64];
    let qt_ptr = quantize_values_with_solver(
        &w_scaled,
        &shape,
        dtype,
        granularity,
        gran_axis,
        group_size,
        |vals| compute_group_params_mse(dtype, vals),
    );
    let inv_scales: Vec<f32> = best_scales.iter().map(|&s| (1.0 / s) as f32).collect();
    let qt = unsafe { &mut *qt_ptr };
    // Only attach channel_scales if scaling is non-trivial (alpha > 0 selected).
    if inv_scales.iter().any(|&s| (s - 1.0).abs() > 1e-6) {
        set_channel_scales(qt, &inv_scales);
    }
    qt_ptr as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::{
        DTYPE_AWQ4, DTYPE_INT4, GRAN_PER_TENSOR, nsl_qtensor_dequantize,
        nsl_qtensor_matmul_mixed, nsl_qtensor_quantize, nsl_qtensor_release,
    };
    use crate::tensor::DTYPE_F32;

    fn f32_tensor(shape: &[i64], vals: &[f32]) -> i64 {
        let ptr = crate::cpu::create_tensor_with_shape_rs_dtype(shape, DTYPE_F32);
        let t = NslTensor::from_ptr(ptr);
        for (i, v) in vals.iter().enumerate() {
            unsafe { *t.data_f32().add(i) = *v };
        }
        ptr
    }

    fn mse(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / (a.len() as f64)
    }

    #[test]
    fn mse_clipping_beats_rtn_on_heavy_tailed_weights() {
        // 254 bulk weights in [-0.4, 0.4] plus 2 heavy-tail outliers at ±1.5 (~3.75x bulk):
        // RTN stretches the 4-bit grid over [-1.5, 1.5] (step 0.20) for 254 bulk values;
        // optimal clipping shrinks the step dramatically while paying small clip error on 2 values.
        let mut vals: Vec<f32> = (0..256)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.40)
            .collect();
        vals[0] = 1.5;
        vals[1] = -1.5;
        let w = f32_tensor(&[16, 16], &vals);
        let orig = logical_values_f64(w);

        let q_rtn = nsl_qtensor_quantize(w, DTYPE_INT4, GRAN_PER_TENSOR, 0, 0);
        let q_mse = nsl_qtensor_quantize_mse(w, DTYPE_INT4, GRAN_PER_TENSOR, 0, 0);
        let d_rtn = nsl_qtensor_dequantize(q_rtn);
        let d_mse = nsl_qtensor_dequantize(q_mse);

        let err_rtn = mse(&orig, &logical_values_f64(d_rtn));
        let err_mse = mse(&orig, &logical_values_f64(d_mse));
        assert!(
            err_mse <= err_rtn,
            "MSE clipping ({err_mse}) must not be worse than RTN ({err_rtn})"
        );
        assert!(
            err_mse < err_rtn * 0.85,
            "MSE clipping ({err_mse}) should materially beat RTN ({err_rtn}) on heavy-tailed tensor"
        );

        crate::tensor::nsl_tensor_free(d_rtn);
        crate::tensor::nsl_tensor_free(d_mse);
        nsl_qtensor_release(q_rtn);
        nsl_qtensor_release(q_mse);
        crate::tensor::nsl_tensor_free(w);
    }

    #[test]
    fn awq_salience_calibration_beats_rtn_on_outlier_activation_channels() {
        let m = 16usize;
        let k = 8usize;
        let n = 8usize;
        // Channel 0 has 50x higher activation magnitude than channels 1..7.
        let mut x_vals = Vec::with_capacity(m * k);
        for r in 0..m {
            for c in 0..k {
                let base = ((r * 7 + c * 3) as f32 * 0.41).sin();
                let amp = if c == 0 { 50.0 } else { 0.5 };
                x_vals.push(base * amp);
            }
        }
        // Weight matrix has small values in channel 0 (critical!) and larger values in channels 1..7.
        let mut w_vals = Vec::with_capacity(k * n);
        for kk in 0..k {
            for nn in 0..n {
                let base = ((kk * 5 + nn * 11) as f32 * 0.29).cos();
                let amp = if kk == 0 { 0.25 } else { 2.0 };
                w_vals.push(base * amp);
            }
        }

        let x = f32_tensor(&[m as i64, k as i64], &x_vals);
        let w = f32_tensor(&[k as i64, n as i64], &w_vals);
        let y_ref_ptr = crate::tensor::nsl_tensor_matmul(x, w, 0);
        let y_ref = logical_values_f64(y_ref_ptr);

        let q_rtn = nsl_qtensor_quantize(w, DTYPE_INT4, GRAN_PER_TENSOR, 0, 0);
        let q_awq = nsl_qtensor_calibrate_awq(w, x, DTYPE_AWQ4, GRAN_PER_TENSOR, 0, 0, 16);

        let y_rtn_ptr = nsl_qtensor_matmul_mixed(x, q_rtn);
        let y_awq_ptr = nsl_qtensor_matmul_mixed(x, q_awq);
        let err_rtn = mse(&y_ref, &logical_values_f64(y_rtn_ptr));
        let err_awq = mse(&y_ref, &logical_values_f64(y_awq_ptr));

        assert!(
            err_awq < err_rtn * 0.5,
            "AWQ ({err_awq}) should dramatically beat RTN ({err_rtn}) under 50x channel outlier"
        );

        // Verify tiled matmul_mixed agrees with dequantize + matmul (proves channel_scales unscaling matches).
        let deq_awq = nsl_qtensor_dequantize(q_awq);
        let y_deq_ptr = crate::tensor::nsl_tensor_matmul(x, deq_awq, 0);
        let diff = mse(&logical_values_f64(y_awq_ptr), &logical_values_f64(y_deq_ptr));
        assert!(diff < 1e-8, "tiled AWQ matmul must match dequantize+matmul (diff={diff})");

        crate::tensor::nsl_tensor_free(y_ref_ptr);
        crate::tensor::nsl_tensor_free(y_rtn_ptr);
        crate::tensor::nsl_tensor_free(y_awq_ptr);
        crate::tensor::nsl_tensor_free(deq_awq);
        crate::tensor::nsl_tensor_free(y_deq_ptr);
        nsl_qtensor_release(q_rtn);
        nsl_qtensor_release(q_awq);
        crate::tensor::nsl_tensor_free(x);
        crate::tensor::nsl_tensor_free(w);
    }
}

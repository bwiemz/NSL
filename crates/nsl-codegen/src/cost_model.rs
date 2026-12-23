//! M37: Compile-time roofline cost model — FLOP/byte formulas and performance analysis.

use crate::gpu_specs::GpuSpec;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Classification of an operation relative to the GPU roofline.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BoundClassification {
    ComputeBound,
    MemoryBound,
    Balanced,
    Unknown,
}

/// Cost analysis for a single operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpCost {
    pub name: String,
    pub loc: String,
    pub input_shapes: Vec<String>,
    pub output_shape: String,
    pub flops: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub arithmetic_intensity: f64,
    pub classification: BoundClassification,
    pub fused: bool,
    pub estimated_time_us: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_node: Option<nsl_ast::NodeId>,
}

// ---------------------------------------------------------------------------
// FLOP formulas
// ---------------------------------------------------------------------------

/// Matmul [M, K] x [K, N] cost.
pub fn matmul_cost(m: u64, k: u64, n: u64, dtype_bytes: u64) -> (u64, u64, u64) {
    let flops = 2 * m * k * n;
    let bytes_read = (m * k + k * n) * dtype_bytes;
    let bytes_written = m * n * dtype_bytes;
    (flops, bytes_read, bytes_written)
}

/// Batched matmul [B, M, K] x [B, K, N] cost.
pub fn batched_matmul_cost(b: u64, m: u64, k: u64, n: u64, dtype_bytes: u64) -> (u64, u64, u64) {
    let flops = 2 * b * m * k * n;
    let bytes_read = b * (m * k + k * n) * dtype_bytes;
    let bytes_written = b * m * n * dtype_bytes;
    (flops, bytes_read, bytes_written)
}

/// Elementwise unary (relu, exp, log, sqrt, sigmoid, tanh, neg, abs, sign).
pub fn elementwise_unary_cost(num_elements: u64, dtype_bytes: u64) -> (u64, u64, u64) {
    (
        num_elements,
        num_elements * dtype_bytes,
        num_elements * dtype_bytes,
    )
}

/// Softmax [B, S] cost.
///
/// 7 FLOPs per element:
///   1. max reduction (1 comparison/element)
///   2. subtract max (1 sub)
///   3. exp (1 transcendental)
///   4. sum reduction (1 add)
///   5. divide by sum (1 div)
///
///   6-7. log-sum-exp stability: 2 extra ops for safe max tracking
pub fn softmax_cost(b: u64, s: u64, dtype_bytes: u64) -> (u64, u64, u64) {
    let flops = 7 * b * s;
    let bytes = b * s * dtype_bytes;
    (flops, bytes, bytes)
}

/// LayerNorm [B, S, D] cost (with affine: gamma + beta).
pub fn layernorm_cost(b: u64, s: u64, d: u64, dtype_bytes: u64) -> (u64, u64, u64) {
    let flops = 8 * b * s * d;
    let bytes_read = (b * s * d + 2 * d) * dtype_bytes;
    let bytes_written = b * s * d * dtype_bytes;
    (flops, bytes_read, bytes_written)
}

/// RMSNorm [B, S, D] cost.
pub fn rmsnorm_cost(b: u64, s: u64, d: u64, dtype_bytes: u64) -> (u64, u64, u64) {
    let flops = 5 * b * s * d;
    let bytes_read = (b * s * d + d) * dtype_bytes;
    let bytes_written = b * s * d * dtype_bytes;
    (flops, bytes_read, bytes_written)
}

/// Embedding lookup [B, S] with vocab [V, D] cost (0 FLOPs, pure memory).
pub fn embedding_cost(b: u64, s: u64, d: u64, dtype_bytes: u64) -> (u64, u64, u64) {
    let bytes = b * s * d * dtype_bytes;
    (0, bytes, bytes)
}

/// Sum/Mean reduction along one dim.
pub fn reduction_cost(total_elements: u64, dim_size: u64, dtype_bytes: u64) -> (u64, u64, u64) {
    (
        total_elements,
        total_elements * dtype_bytes,
        (total_elements / dim_size) * dtype_bytes,
    )
}

/// FlashAttention [B, H, S, D] cost (IO-optimal tiled attention).
/// bytes_read uses coefficient 3 for Q+K+V (each read once from HBM due to tiling).
/// NOTE: Spec uses coefficient 2, but Q+K+V = 3 tensors. We use 3 for correctness.
pub fn flash_attention_cost(b: u64, h: u64, s: u64, d: u64, dtype_bytes: u64) -> (u64, u64, u64) {
    let flops = 4 * b * h * s * s * d;
    let bytes_read = b * h * 3 * s * d * dtype_bytes;
    let bytes_written = b * h * s * d * dtype_bytes;
    (flops, bytes_read, bytes_written)
}

// ---------------------------------------------------------------------------
// Multi-level memory hierarchy
// ---------------------------------------------------------------------------

/// Memory tier in the GPU cache hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTier {
    /// L1 / shared memory (per-SM, highest bandwidth)
    L1,
    /// L2 cache (shared across SMs)
    L2,
    /// HBM / VRAM (global memory, lowest bandwidth)
    Hbm,
}

impl MemoryTier {
    /// Get the effective bandwidth in GB/s for this tier on the given GPU.
    pub fn bandwidth_gbs(&self, gpu: &GpuSpec) -> f64 {
        match self {
            MemoryTier::L1 => gpu.l1_bandwidth_gbs,
            MemoryTier::L2 => gpu.l2_bandwidth_gbs,
            MemoryTier::Hbm => gpu.peak_bandwidth_gbs,
        }
    }
}

/// Select the memory tier based on an operation's data footprint.
///
/// Heuristic: if the working set fits in a single SM's L1, use L1 bandwidth;
/// if it fits in the total L2, use L2 bandwidth; otherwise HBM.
pub fn select_memory_tier(gpu: &GpuSpec, data_bytes: u64) -> MemoryTier {
    let l1_bytes = (gpu.l1_cache_kb as u64) * 1024;
    let l2_bytes = gpu.l2_cache_bytes;

    if data_bytes <= l1_bytes {
        MemoryTier::L1
    } else if data_bytes <= l2_bytes {
        MemoryTier::L2
    } else {
        MemoryTier::Hbm
    }
}

// ---------------------------------------------------------------------------
// Roofline classification
// ---------------------------------------------------------------------------

/// Compute arithmetic intensity from FLOPs and bytes.
pub fn arithmetic_intensity(flops: u64, bytes_read: u64, bytes_written: u64) -> f64 {
    let total_bytes = bytes_read + bytes_written;
    if total_bytes == 0 {
        return 0.0;
    }
    flops as f64 / total_bytes as f64
}

/// Classify an operation as compute-bound, memory-bound, or balanced.
///
/// Uses the provided crossover point (ridge point) instead of hardcoded thresholds.
/// The ±20% band around the ridge defines the "balanced" zone.
pub fn classify_op(ai: f64, crossover: f64) -> BoundClassification {
    if crossover == 0.0 {
        return BoundClassification::Unknown;
    }
    let ratio = ai / crossover;
    if ratio > 1.2 {
        BoundClassification::ComputeBound
    } else if ratio < 0.8 {
        BoundClassification::MemoryBound
    } else {
        BoundClassification::Balanced
    }
}

// ---------------------------------------------------------------------------
// Fusion profitability analysis
// ---------------------------------------------------------------------------

/// Default threshold: fusion must improve arithmetic intensity by at least 10%.
pub const FUSION_AI_THRESHOLD: f64 = 0.10;

/// Maximum register pressure for a fused kernel before rejection (leaves headroom).
pub const MAX_FUSED_REGISTERS: u32 = 200;

/// Result of fusion profitability analysis.
#[derive(Debug, Clone)]
pub struct FusionBenefit {
    /// Total memory traffic without fusion (each op reads/writes to HBM).
    pub unfused_bytes: u64,
    /// Total memory traffic with fusion (intermediates eliminated).
    pub fused_bytes: u64,
    /// Total FLOPs (same fused or unfused).
    pub total_flops: f64,
    /// (fused_ai - unfused_ai) / unfused_ai — positive means fusion helps.
    pub ai_improvement: f64,
    /// Whether fusion meets the profitability threshold.
    pub profitable: bool,
}

/// Op descriptor for fusion profitability analysis.
#[derive(Debug, Clone)]
pub struct FusionOpDesc {
    pub flops: f64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    /// Estimated register consumption: output registers + scratch registers.
    pub output_regs: u32,
    pub temp_regs: u32,
}

/// Estimate whether fusing a chain of ops improves performance.
///
/// Computes arithmetic intensity (FLOP/byte) for unfused vs fused variants.
/// Fusion eliminates intermediate HBM traffic: only first read + last write.
pub fn estimate_fusion_benefit(ops: &[FusionOpDesc], threshold: f64) -> FusionBenefit {
    if ops.is_empty() {
        return FusionBenefit {
            unfused_bytes: 0,
            fused_bytes: 0,
            total_flops: 0.0,
            ai_improvement: 0.0,
            profitable: false,
        };
    }

    let unfused_bytes: u64 = ops.iter().map(|op| op.bytes_read + op.bytes_written).sum();
    let fused_bytes = ops[0].bytes_read + ops[ops.len() - 1].bytes_written;
    let total_flops: f64 = ops.iter().map(|op| op.flops).sum();

    let unfused_ai = if unfused_bytes > 0 {
        total_flops / unfused_bytes as f64
    } else {
        0.0
    };
    let fused_ai = if fused_bytes > 0 {
        total_flops / fused_bytes as f64
    } else {
        0.0
    };
    let ai_improvement = if unfused_ai > 0.0 {
        (fused_ai - unfused_ai) / unfused_ai
    } else {
        // Zero FLOPs (e.g., reshape chain) — allow fusion (it's free)
        0.0
    };

    // Zero-FLOP chains (reshape, transpose) are always "profitable" (free to fuse)
    let profitable = total_flops == 0.0 || ai_improvement >= threshold;

    FusionBenefit {
        unfused_bytes,
        fused_bytes,
        total_flops,
        ai_improvement,
        profitable,
    }
}

/// Register pressure estimate for a fused kernel.
#[derive(Debug, Clone)]
pub struct RegisterBudget {
    /// Peak live register count during the fused execution.
    pub peak_regs: u32,
    /// Maximum allowed registers (hardware limit with headroom).
    pub max_allowed: u32,
    /// Whether the budget is exceeded.
    pub exceeded: bool,
}

/// Estimate peak register pressure for a fused chain.
///
/// Each op's output registers stay live until consumed by the next op.
/// Temp (scratch) registers are freed after each op completes.
pub fn estimate_register_pressure(ops: &[FusionOpDesc], max_allowed: u32) -> RegisterBudget {
    let mut live_regs: u32 = 0;
    let mut peak_regs: u32 = 0;

    for op in ops {
        live_regs += op.output_regs;
        live_regs += op.temp_regs;
        peak_regs = peak_regs.max(live_regs);
        live_regs = live_regs.saturating_sub(op.temp_regs);
    }

    RegisterBudget {
        peak_regs,
        max_allowed,
        exceeded: peak_regs > max_allowed,
    }
}

/// Build a FusionOpDesc from an op name string.
/// Uses per-op register estimates and a default data size.
/// `data_bytes` is the size of the intermediate tensor in bytes.
pub fn op_to_fusion_desc(op: &str, data_bytes: u64) -> FusionOpDesc {
    let (output_regs, temp_regs) = match op {
        "add" | "sub" | "mul" | "neg" | "abs" | "sign" => (2, 0),
        "div" | "pow" => (2, 1),
        "relu" | "clamp" => (2, 0),
        "sigmoid" | "tanh" => (2, 2), // exp + temp for denominator
        "silu" | "gelu" => (2, 3),    // sigmoid + x*sig or erf approx
        "exp" | "log" | "sqrt" => (2, 1),
        "softmax" => (4, 4), // max + sum + exp + output per row
        "layernorm" | "rmsnorm" => (4, 4),
        "bias_add" | "scalar_mul" | "residual_add" => (2, 0),
        _ => (2, 2), // conservative default
    };
    FusionOpDesc {
        flops: data_bytes as f64 / 4.0, // ~1 FLOP per f32 element for elementwise
        bytes_read: data_bytes,
        bytes_written: data_bytes,
        output_regs,
        temp_regs,
    }
}

/// Combined profitability + register check: should this chain be fused?
///
/// Returns true if fusion is both profitable (AI improvement ≥ threshold)
/// and fits within the register budget.
/// `force_fuse` overrides the profitability check (for @fuse annotation).
pub fn should_fuse(ops: &[FusionOpDesc], force_fuse: bool, max_regs: u32) -> bool {
    if ops.len() < 2 {
        return false;
    }

    let regs = estimate_register_pressure(ops, max_regs);
    if regs.exceeded && !force_fuse {
        return false;
    }

    if force_fuse {
        return true;
    }

    let benefit = estimate_fusion_benefit(ops, FUSION_AI_THRESHOLD);
    benefit.profitable
}

// ---------------------------------------------------------------------------
// Confidence indicators
// ---------------------------------------------------------------------------

/// Estimate wall-clock time in microseconds for an operation on a target GPU.
///
/// Uses multi-level memory hierarchy: selects L1/L2/HBM bandwidth based on
/// the total data footprint (bytes_read + bytes_written).
pub fn estimate_time_us(
    flops: u64,
    bytes_read: u64,
    bytes_written: u64,
    gpu: &GpuSpec,
    dtype_bytes: usize,
) -> f64 {
    let total_bytes = bytes_read + bytes_written;
    let peak = gpu.peak_tflops(dtype_bytes);
    let effective_peak = if peak == 0.0 {
        gpu.peak_fp32_tflops
    } else {
        peak
    };
    if effective_peak == 0.0 {
        return 0.0;
    }

    // Select bandwidth tier based on data footprint
    let tier = select_memory_tier(gpu, total_bytes);
    let bandwidth_gbs = tier.bandwidth_gbs(gpu);

    let compute_time_us = flops as f64 / (effective_peak * 1e6);
    let memory_time_us = if bandwidth_gbs > 0.0 {
        total_bytes as f64 / (bandwidth_gbs * 1e3)
    } else {
        0.0
    };
    compute_time_us.max(memory_time_us)
}

// ---------------------------------------------------------------------------
// Report formatting
// ---------------------------------------------------------------------------

/// Format a FLOP count as human-readable (e.g., "68.7G", "327.7K").
/// Uses SI units (1e9 for G, 1e6 for M) consistent with roofline convention.
pub fn format_flops(flops: u64) -> String {
    if flops >= 1_000_000_000_000 {
        format!("{:.1}T", flops as f64 / 1e12)
    } else if flops >= 1_000_000_000 {
        format!("{:.1}G", flops as f64 / 1e9)
    } else if flops >= 1_000_000 {
        format!("{:.1}M", flops as f64 / 1e6)
    } else if flops >= 1_000 {
        format!("{:.1}K", flops as f64 / 1e3)
    } else {
        format!("{flops}")
    }
}

/// Format a byte count as human-readable (e.g., "50.3M", "2.1G").
/// Uses SI units (not binary) — consistent with bandwidth measurements (GB/s).
pub fn format_data_bytes(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1}G", bytes as f64 / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.1}M", bytes as f64 / 1e6)
    } else if bytes >= 1_000 {
        format!("{:.1}K", bytes as f64 / 1e3)
    } else {
        format!("{bytes}")
    }
}

fn classification_str(c: BoundClassification) -> &'static str {
    match c {
        BoundClassification::ComputeBound => "COMPUTE",
        BoundClassification::MemoryBound => "MEMORY",
        BoundClassification::Balanced => "BALANCED",
        BoundClassification::Unknown => "UNKNOWN",
    }
}

/// Format a performance analysis report as a human-readable table.
pub fn format_perf_table(ops: &[OpCost], gpu: &GpuSpec, dtype_name: &str) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Performance Analysis (target: {}, dtype: {})\n",
        gpu.name, dtype_name
    ));
    out.push_str(&"=".repeat(100));
    out.push('\n');
    out.push_str(&format!(
        "{:<30} {:>12} {:>10} {:>6} {:>10} {:>10}\n",
        "Op", "FLOPs", "Bytes", "AI", "Class", "Est. Time"
    ));
    out.push_str(&"-".repeat(100));
    out.push('\n');

    let mut total_flops: u64 = 0;
    let mut total_bytes: u64 = 0;
    let mut total_time: f64 = 0.0;
    let mut compute_count = 0u32;
    let mut memory_count = 0u32;

    for op in ops {
        let marker = if op.classification == BoundClassification::MemoryBound {
            " *"
        } else {
            ""
        };
        out.push_str(&format!(
            "{:<30} {:>12} {:>10} {:>6.0} {:>10} {:>8.0} us{}\n",
            op.name,
            format_flops(op.flops),
            format_data_bytes(op.bytes_read + op.bytes_written),
            op.arithmetic_intensity,
            classification_str(op.classification),
            op.estimated_time_us,
            marker,
        ));
        total_flops += op.flops;
        total_bytes += op.bytes_read + op.bytes_written;
        total_time += op.estimated_time_us;
        match op.classification {
            BoundClassification::ComputeBound => compute_count += 1,
            BoundClassification::MemoryBound => memory_count += 1,
            _ => {}
        }
    }

    out.push('\n');
    out.push_str(&format!(
        "Total: {} FLOPs, {} data movement\n",
        format_flops(total_flops),
        format_data_bytes(total_bytes),
    ));
    out.push_str(&format!("Estimated total time: {:.0} us\n", total_time));
    out.push_str(&format!(
        "Compute-bound: {} ops, Memory-bound: {} ops (marked with *)\n",
        compute_count, memory_count,
    ));

    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_specs;

    #[test]
    fn test_matmul_flops() {
        let (flops, bread, bwrite) = matmul_cost(64, 128, 256, 2);
        assert_eq!(flops, 2 * 64 * 128 * 256);
        assert_eq!(bread, (64 * 128 + 128 * 256) * 2);
        assert_eq!(bwrite, 64 * 256 * 2);
    }

    #[test]
    fn test_batched_matmul_flops() {
        let (flops, _, _) = batched_matmul_cost(4, 64, 128, 256, 2);
        assert_eq!(flops, 2 * 4 * 64 * 128 * 256);
    }

    #[test]
    fn test_elementwise_unary() {
        let (flops, bread, bwrite) = elementwise_unary_cost(1024, 2);
        assert_eq!(flops, 1024);
        assert_eq!(bread, 2048);
        assert_eq!(bwrite, 2048);
    }

    #[test]
    fn test_softmax_cost() {
        let (flops, _, _) = softmax_cost(32, 2048, 2);
        assert_eq!(flops, 7 * 32 * 2048); // 7 FLOPs/element (stable softmax)
    }

    #[test]
    fn test_layernorm_cost() {
        let (flops, bread, _) = layernorm_cost(1, 2048, 4096, 2);
        assert_eq!(flops, 8 * 2048 * 4096);
        assert_eq!(bread, (2048 * 4096 + 2 * 4096) * 2);
    }

    #[test]
    fn test_flash_attention_cost() {
        let (flops, bread, _) = flash_attention_cost(1, 32, 2048, 128, 2);
        assert_eq!(flops, 4 * 32 * 2048 * 2048 * 128);
        assert_eq!(bread, 32 * 3 * 2048 * 128 * 2);
    }

    #[test]
    fn test_embedding_zero_flops() {
        let (flops, _, _) = embedding_cost(1, 2048, 4096, 2);
        assert_eq!(flops, 0);
    }

    #[test]
    fn test_rmsnorm_cost() {
        let (flops, bread, bwrite) = rmsnorm_cost(1, 2048, 4096, 2);
        assert_eq!(flops, 5 * 2048 * 4096);
        assert_eq!(bread, (2048 * 4096 + 4096) * 2);
        assert_eq!(bwrite, 2048 * 4096 * 2);
    }

    #[test]
    fn test_reduction_cost() {
        let (flops, bread, bwrite) = reduction_cost(32, 8, 2);
        assert_eq!(flops, 32);
        assert_eq!(bread, 64);
        assert_eq!(bwrite, 4 * 2);
    }

    #[test]
    fn test_arithmetic_intensity_zero_bytes() {
        assert_eq!(arithmetic_intensity(100, 0, 0), 0.0);
    }

    #[test]
    fn test_estimate_time_fp8_fallback_to_fp32() {
        // FP8 on A100 (peak_fp8 = 0) falls back to FP32 throughput (19.5 TFLOPS)
        let gpu = gpu_specs::find_gpu("A100-SXM").unwrap();
        let time = estimate_time_us(1000, 100, 100, gpu, 1);
        assert!(time > 0.0); // not zero — uses FP32 fallback
    }

    #[test]
    fn test_arithmetic_intensity() {
        let ai = arithmetic_intensity(4_194_304, 81_920, 32_768);
        // 4194304 / (81920+32768) = 36.57 (NOTE: spec Section 9 test claims 51.2
        // but that incorrectly omits bytes_written — our formula is correct per OpCost definition)
        assert!((ai - 36.57).abs() < 0.1);
    }

    #[test]
    fn test_classify_compute_bound() {
        assert_eq!(
            classify_op(1366.0, 295.2),
            BoundClassification::ComputeBound
        );
    }

    #[test]
    fn test_classify_memory_bound() {
        assert_eq!(classify_op(3.0, 295.2), BoundClassification::MemoryBound);
    }

    #[test]
    fn test_classify_balanced() {
        assert_eq!(classify_op(295.2, 295.2), BoundClassification::Balanced);
    }

    #[test]
    fn test_classify_zero_crossover() {
        assert_eq!(classify_op(100.0, 0.0), BoundClassification::Unknown);
    }

    #[test]
    fn test_estimate_time() {
        let gpu = gpu_specs::find_gpu("H100-SXM").unwrap();
        let time = estimate_time_us(68_719_476_736, 50_331_648, 16_777_216, gpu, 2);
        assert!(time > 0.0);
        assert!(time < 1000.0);
    }

    #[test]
    fn test_format_flops() {
        assert_eq!(format_flops(0), "0");
        assert_eq!(format_flops(500), "500");
        assert_eq!(format_flops(1_500), "1.5K");
        assert_eq!(format_flops(68_719_476_736), "68.7G");
        assert_eq!(format_flops(1_000_000_000_000), "1.0T");
    }

    #[test]
    fn test_format_data_bytes() {
        assert_eq!(format_data_bytes(500), "500");
        assert_eq!(format_data_bytes(50_331_648), "50.3M");
    }

    #[test]
    fn test_format_perf_table() {
        let gpu = gpu_specs::find_gpu("A100-SXM").unwrap();
        let ops = vec![OpCost {
            name: "matmul(x, W)".into(),
            loc: "model:5".into(),
            input_shapes: vec![],
            output_shape: "".into(),
            flops: 4_194_304,
            bytes_read: 81_920,
            bytes_written: 32_768,
            arithmetic_intensity: 36.6,
            classification: BoundClassification::MemoryBound,
            fused: false,
            estimated_time_us: 50.0,
            origin_node: None,
        }];
        let table = format_perf_table(&ops, gpu, "fp16");
        assert!(table.contains("Performance Analysis"));
        assert!(table.contains("A100-SXM"));
        assert!(table.contains("matmul(x, W)"));
        assert!(table.contains("MEMORY"));
    }

    // ── Multi-level cost model tests ──────────────────────────────────

    #[test]
    fn test_memory_tier_selection() {
        let h100 = gpu_specs::find_gpu("H100-SXM").unwrap();

        // Small: fits in L1 (256 KB)
        assert_eq!(select_memory_tier(h100, 128 * 1024), MemoryTier::L1);

        // Medium: fits in L2 (50 MB) but not L1
        assert_eq!(select_memory_tier(h100, 10 * 1024 * 1024), MemoryTier::L2);

        // Large: exceeds L2
        assert_eq!(select_memory_tier(h100, 100 * 1024 * 1024), MemoryTier::Hbm);
    }

    #[test]
    fn test_memory_tier_bandwidth() {
        let h100 = gpu_specs::find_gpu("H100-SXM").unwrap();

        let l1_bw = MemoryTier::L1.bandwidth_gbs(h100);
        let l2_bw = MemoryTier::L2.bandwidth_gbs(h100);
        let hbm_bw = MemoryTier::Hbm.bandwidth_gbs(h100);

        assert!(l1_bw > l2_bw, "L1 should be faster than L2");
        assert!(l2_bw > hbm_bw, "L2 should be faster than HBM");
    }

    #[test]
    fn test_estimate_time_multilevel_uses_tier_bandwidth() {
        let h100 = gpu_specs::find_gpu("H100-SXM").unwrap();

        // Small op (L1-resident) should be faster than same-size op at HBM bandwidth
        let small_bytes: u64 = 64 * 64 * 2; // 8KB — fits in L1
        let time_actual = estimate_time_us(0, small_bytes, small_bytes, h100, 2);

        // What it WOULD be if we used HBM bandwidth
        let time_hbm_only = (2 * small_bytes) as f64 / (h100.peak_bandwidth_gbs * 1e3);

        // Multi-level should give faster (or equal) time since L1 is faster
        assert!(time_actual <= time_hbm_only + 1e-10,
            "L1-resident op should be at least as fast as HBM prediction: actual={time_actual}, hbm={time_hbm_only}");
    }

    #[test]
    fn test_cost_model_monotonicity() {
        let h100 = gpu_specs::find_gpu("H100-SXM").unwrap();
        let sizes: [u64; 5] = [64, 256, 1024, 4096, 8192];
        let mut prev_time = 0.0;

        for &n in &sizes {
            let (flops, br, bw) = matmul_cost(n, n, n, 2);
            let time = estimate_time_us(flops, br, bw, h100, 2);
            assert!(
                time > prev_time,
                "Time should increase: n={n}, time={time:.4}, prev={prev_time:.4}"
            );
            prev_time = time;
        }
    }

    // ── Fusion memory traffic tests ──────────────────────────────────

    // ── Effective bandwidth tests ────────────────────────────────────

    // ── Confidence tests ─────────────────────────────────────────────

    // ── Fusion profitability tests ───────────────────────────────────

    #[test]
    fn test_fusion_benefit_add_relu() {
        // add + relu on [1024, 1024] f32 tensor
        // add: reads 2 inputs (8MB), writes 4MB
        // relu: reads 4MB, writes 4MB
        // Unfused: 8 + 4 + 4 + 4 = 20MB
        // Fused: 8 + 4 = 12MB (40% reduction)
        let ops = vec![
            FusionOpDesc {
                flops: 1024.0 * 1024.0,
                bytes_read: 8 * 1024 * 1024,
                bytes_written: 4 * 1024 * 1024,
                output_regs: 1,
                temp_regs: 0,
            },
            FusionOpDesc {
                flops: 1024.0 * 1024.0,
                bytes_read: 4 * 1024 * 1024,
                bytes_written: 4 * 1024 * 1024,
                output_regs: 1,
                temp_regs: 0,
            },
        ];

        let benefit = estimate_fusion_benefit(&ops, FUSION_AI_THRESHOLD);
        assert!(
            benefit.profitable,
            "add+relu should be profitable (40% traffic reduction)"
        );
        assert!(
            benefit.ai_improvement > 0.3,
            "AI improvement should be >30%, got {:.2}",
            benefit.ai_improvement
        );
        assert_eq!(benefit.fused_bytes, 12 * 1024 * 1024);
        assert_eq!(benefit.unfused_bytes, 20 * 1024 * 1024);
    }

    #[test]
    fn test_fusion_benefit_zero_flops_always_profitable() {
        // Two reshapes (0 FLOPs) — fusion is free
        let ops = vec![
            FusionOpDesc {
                flops: 0.0,
                bytes_read: 4096,
                bytes_written: 4096,
                output_regs: 0,
                temp_regs: 0,
            },
            FusionOpDesc {
                flops: 0.0,
                bytes_read: 4096,
                bytes_written: 4096,
                output_regs: 0,
                temp_regs: 0,
            },
        ];

        let benefit = estimate_fusion_benefit(&ops, FUSION_AI_THRESHOLD);
        assert!(
            benefit.profitable,
            "zero-FLOP chains should always be profitable"
        );
    }

    #[test]
    fn test_register_pressure_small_chain() {
        let ops = vec![
            FusionOpDesc {
                flops: 100.0,
                bytes_read: 1000,
                bytes_written: 1000,
                output_regs: 2,
                temp_regs: 1,
            },
            FusionOpDesc {
                flops: 100.0,
                bytes_read: 1000,
                bytes_written: 1000,
                output_regs: 2,
                temp_regs: 1,
            },
        ];

        let budget = estimate_register_pressure(&ops, MAX_FUSED_REGISTERS);
        assert!(!budget.exceeded, "2-op chain should fit in register budget");
        assert!(
            budget.peak_regs <= 10,
            "peak should be small: {}",
            budget.peak_regs
        );
    }

    #[test]
    fn test_register_pressure_exceeds_budget() {
        // 50 ops each using 5 output regs
        let ops: Vec<FusionOpDesc> = (0..50)
            .map(|_| FusionOpDesc {
                flops: 100.0,
                bytes_read: 1000,
                bytes_written: 1000,
                output_regs: 5,
                temp_regs: 2,
            })
            .collect();

        let budget = estimate_register_pressure(&ops, MAX_FUSED_REGISTERS);
        assert!(
            budget.exceeded,
            "50-op chain with 5 regs each should exceed budget"
        );
    }

    #[test]
    fn test_should_fuse_combined() {
        let ops = vec![
            FusionOpDesc {
                flops: 1e6,
                bytes_read: 4 * 1024 * 1024,
                bytes_written: 4 * 1024 * 1024,
                output_regs: 1,
                temp_regs: 0,
            },
            FusionOpDesc {
                flops: 1e6,
                bytes_read: 4 * 1024 * 1024,
                bytes_written: 4 * 1024 * 1024,
                output_regs: 1,
                temp_regs: 0,
            },
        ];

        assert!(
            should_fuse(&ops, false, MAX_FUSED_REGISTERS),
            "2-op chain with good AI improvement should fuse"
        );
    }

    #[test]
    fn test_should_fuse_force_overrides() {
        // Single op — normally wouldn't fuse
        let ops = vec![FusionOpDesc {
            flops: 100.0,
            bytes_read: 1000,
            bytes_written: 1000,
            output_regs: 1,
            temp_regs: 0,
        }];

        assert!(
            !should_fuse(&ops, false, MAX_FUSED_REGISTERS),
            "single op shouldn't fuse"
        );
        // But @fuse still doesn't fuse a single op (need ≥2)
        assert!(
            !should_fuse(&ops, true, MAX_FUSED_REGISTERS),
            "even @fuse needs ≥2 ops"
        );
    }

    #[test]
    fn test_should_fuse_rejects_register_overload() {
        let ops: Vec<FusionOpDesc> = (0..100)
            .map(|_| FusionOpDesc {
                flops: 1e6,
                bytes_read: 1024,
                bytes_written: 1024,
                output_regs: 3,
                temp_regs: 1,
            })
            .collect();

        assert!(
            !should_fuse(&ops, false, MAX_FUSED_REGISTERS),
            "100-op chain should exceed register budget"
        );
    }
}

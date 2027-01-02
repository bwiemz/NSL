//! M37: GPU specification database for roofline analysis.

/// Hardware specifications for a GPU model.
#[derive(Debug, Clone)]
pub struct GpuSpec {
    pub name: &'static str,
    pub sm_version: u32,
    /// Peak FP16 Tensor Core throughput in TFLOPS.
    pub peak_fp16_tflops: f64,
    /// Peak FP8 Tensor Core throughput in TFLOPS (0 if unsupported).
    pub peak_fp8_tflops: f64,
    /// Peak FP32 throughput in TFLOPS (non-Tensor Core).
    pub peak_fp32_tflops: f64,
    /// Peak memory bandwidth in GB/s.
    pub peak_bandwidth_gbs: f64,
    /// VRAM capacity in GB.
    pub vram_gb: f64,
    /// L2 cache size in MB.
    pub l2_cache_mb: f64,
    /// Crossover: peak_fp16_tflops*1e12 / peak_bandwidth_gbs*1e9 (FLOPs/byte).
    pub crossover_fp16: f64,
    /// Crossover for FP8 (0 if unsupported).
    pub crossover_fp8: f64,
    /// Crossover for FP32.
    pub crossover_fp32: f64,
    /// Kernel launch overhead in nanoseconds (worst case).
    pub kernel_launch_overhead_ns: u64,
    /// PCIe bandwidth for host-device transfers in GB/s.
    pub pcie_bandwidth_gbps: f64,
    /// L2 cache size in bytes.
    pub l2_cache_bytes: u64,
    // --- Multi-level memory hierarchy (for cost model) ---
    /// L1 cache / shared memory size per SM in KB.
    pub l1_cache_kb: u32,
    /// Aggregate L1 bandwidth in GB/s (across all SMs).
    pub l1_bandwidth_gbs: f64,
    /// L2 cache bandwidth in GB/s.
    pub l2_bandwidth_gbs: f64,
    /// Maximum concurrent warps per SM.
    pub max_warps_per_sm: u32,
    /// Total 32-bit registers per SM.
    pub registers_per_sm: u32,
    /// Number of SMs.
    pub num_sms: u32,
}

impl GpuSpec {
    /// Crossover point for a given dtype byte width (FLOPs/byte threshold).
    pub fn crossover(&self, dtype_bytes: usize) -> f64 {
        match dtype_bytes {
            1 => self.crossover_fp8,  // FP8
            2 => self.crossover_fp16, // FP16/BF16
            _ => self.crossover_fp32, // FP32/F64
        }
    }

    /// Peak TFLOPS for a given dtype byte width.
    pub fn peak_tflops(&self, dtype_bytes: usize) -> f64 {
        match dtype_bytes {
            1 => self.peak_fp8_tflops,
            2 => self.peak_fp16_tflops,
            _ => self.peak_fp32_tflops,
        }
    }

    /// The PTX ISA version to pair with [`ptx_target`](Self::ptx_target).
    ///
    /// Every sm_100+ part is targeted as `sm_100`, which ISA 8.6 names;
    /// below that the target is the part's own, and the version is
    /// [`ptx_isa_for_sm`]'s — sm_86, sm_87 and sm_89 were given 7.0, an ISA
    /// that cannot name them.
    pub fn ptx_version(&self) -> &'static str {
        if self.sm_version >= 100 {
            "8.6"
        } else {
            ptx_isa_for_sm(self.sm_version)
        }
    }

    /// Warp group size: 128 threads on Hopper (4 warps collaborate), 32 on older.
    pub fn warp_group_size(&self) -> u32 {
        if self.sm_version >= 90 {
            128
        } else {
            32
        }
    }
}

/// The PTX ISA version a module declaring `.target sm_{sm}` should carry.
///
/// A PTX module names its ISA (`.version`) and its target (`.target`), and
/// `ptxas` — the driver's JIT included — refuses a target the ISA predates:
/// `PTX .version 7.0 does not support .target sm_89`. Each architecture in
/// [`GPU_DATABASE`] first appears in the ISA below (sm_90 and sm_100 are
/// given the ISA their async and Blackwell features need rather than the
/// oldest that names them, as the hand-written emitters always did):
///
/// | target | ISA |
/// |---|---|
/// | sm_75, sm_80 | 7.0 |
/// | sm_86 | 7.1 |
/// | sm_87 | 7.4 |
/// | sm_89 | 7.8 |
/// | sm_90 | 8.4 (wgmma, TMA, setmaxnreg, mbarrier) |
/// | sm_100 | 8.6 |
/// | sm_120 | 8.7 |
///
/// Exact for the parts in the table; an architecture between two rows gets
/// the lower row's ISA, so a new part needs its own row.
/// `tests/cfie_ptx_headers_ptxas.rs` assembles every emitter that uses this
/// at every architecture in the table.
pub fn ptx_isa_for_sm(sm: u32) -> &'static str {
    match sm {
        120.. => "8.7",
        100.. => "8.6",
        90.. => "8.4",
        89.. => "7.8",
        87.. => "7.4",
        86.. => "7.1",
        _ => "7.0",
    }
}

/// Built-in GPU specification database.
pub const GPU_DATABASE: &[GpuSpec] = &[
    GpuSpec {
        name: "A100-SXM",
        sm_version: 80,
        peak_fp16_tflops: 312.0,
        peak_fp8_tflops: 0.0,
        peak_fp32_tflops: 19.5,
        peak_bandwidth_gbs: 2039.0,
        vram_gb: 80.0,
        l2_cache_mb: 40.0,
        crossover_fp16: 153.0,
        crossover_fp8: 0.0,
        crossover_fp32: 9.6,
        kernel_launch_overhead_ns: 6000,
        pcie_bandwidth_gbps: 32.0,
        l2_cache_bytes: 40 * 1024 * 1024,
        l1_cache_kb: 192,
        l1_bandwidth_gbs: 14400.0,
        l2_bandwidth_gbs: 4800.0,
        max_warps_per_sm: 64,
        registers_per_sm: 65536,
        num_sms: 108,
    },
    GpuSpec {
        name: "A100-PCIe",
        sm_version: 80,
        peak_fp16_tflops: 312.0,
        peak_fp8_tflops: 0.0,
        peak_fp32_tflops: 19.5,
        peak_bandwidth_gbs: 1555.0,
        vram_gb: 40.0,
        l2_cache_mb: 40.0,
        crossover_fp16: 200.6,
        crossover_fp8: 0.0,
        crossover_fp32: 12.5,
        kernel_launch_overhead_ns: 6000,
        pcie_bandwidth_gbps: 32.0,
        l2_cache_bytes: 40 * 1024 * 1024,
        l1_cache_kb: 192,
        l1_bandwidth_gbs: 14400.0,
        l2_bandwidth_gbs: 4800.0,
        max_warps_per_sm: 64,
        registers_per_sm: 65536,
        num_sms: 108,
    },
    GpuSpec {
        name: "H100-SXM",
        sm_version: 90,
        peak_fp16_tflops: 989.0,
        peak_fp8_tflops: 1979.0,
        peak_fp32_tflops: 67.0,
        peak_bandwidth_gbs: 3350.0,
        vram_gb: 80.0,
        l2_cache_mb: 50.0,
        crossover_fp16: 295.2,
        crossover_fp8: 590.7,
        crossover_fp32: 20.0,
        kernel_launch_overhead_ns: 5000,
        pcie_bandwidth_gbps: 64.0,
        l2_cache_bytes: 50 * 1024 * 1024,
        l1_cache_kb: 256,
        l1_bandwidth_gbs: 19200.0,
        l2_bandwidth_gbs: 6000.0,
        max_warps_per_sm: 64,
        registers_per_sm: 65536,
        num_sms: 132,
    },
    GpuSpec {
        name: "H100-PCIe",
        sm_version: 90,
        peak_fp16_tflops: 756.0,
        peak_fp8_tflops: 1513.0,
        peak_fp32_tflops: 51.0,
        peak_bandwidth_gbs: 2039.0,
        vram_gb: 80.0,
        l2_cache_mb: 50.0,
        crossover_fp16: 370.8,
        crossover_fp8: 741.9,
        crossover_fp32: 25.0,
        kernel_launch_overhead_ns: 5000,
        pcie_bandwidth_gbps: 32.0,
        l2_cache_bytes: 50 * 1024 * 1024,
        l1_cache_kb: 256,
        l1_bandwidth_gbs: 19200.0,
        l2_bandwidth_gbs: 6000.0,
        max_warps_per_sm: 64,
        registers_per_sm: 65536,
        num_sms: 114,
    },
    GpuSpec {
        // Blackwell consumer (GB203-350). Added 2026-07-14: CSHA's smem
        // negotiation previously fell back to A100-SXM on this machine
        // (l1 192KB -> 180KB budget), silently OPTIMISTIC vs the real
        // 128KB unified L1 (-> 116KB budget; actual max dynamic SMEM per
        // CTA is ~99KB, consistent with the A100 entry's own optimism —
        // the budget model is `l1 - 12KB` across the whole database).
        name: "RTX-5070-Ti",
        sm_version: 120,
        peak_fp16_tflops: 175.8,
        peak_fp8_tflops: 351.5,
        peak_fp32_tflops: 43.9,
        peak_bandwidth_gbs: 896.0,
        vram_gb: 16.0,
        l2_cache_mb: 48.0,
        crossover_fp16: 196.2,
        crossover_fp8: 392.3,
        crossover_fp32: 49.0,
        kernel_launch_overhead_ns: 4000,
        pcie_bandwidth_gbps: 64.0,
        l2_cache_bytes: 48 * 1024 * 1024,
        l1_cache_kb: 128,
        l1_bandwidth_gbs: 7000.0,
        l2_bandwidth_gbs: 4200.0,
        max_warps_per_sm: 48,
        registers_per_sm: 65536,
        num_sms: 70,
    },
    GpuSpec {
        name: "RTX-4090",
        sm_version: 89,
        peak_fp16_tflops: 330.0,
        peak_fp8_tflops: 661.0,
        peak_fp32_tflops: 82.6,
        peak_bandwidth_gbs: 1008.0,
        vram_gb: 24.0,
        l2_cache_mb: 72.0,
        crossover_fp16: 327.4,
        crossover_fp8: 655.8,
        crossover_fp32: 81.9,
        kernel_launch_overhead_ns: 4000,
        pcie_bandwidth_gbps: 32.0,
        l2_cache_bytes: 72 * 1024 * 1024,
        l1_cache_kb: 128,
        l1_bandwidth_gbs: 12800.0,
        l2_bandwidth_gbs: 5600.0,
        max_warps_per_sm: 48,
        registers_per_sm: 65536,
        num_sms: 128,
    },
    GpuSpec {
        name: "RTX-3090",
        sm_version: 86,
        peak_fp16_tflops: 142.0,
        peak_fp8_tflops: 0.0,
        peak_fp32_tflops: 35.6,
        peak_bandwidth_gbs: 936.2,
        vram_gb: 24.0,
        l2_cache_mb: 6.0,
        crossover_fp16: 151.7,
        crossover_fp8: 0.0,
        crossover_fp32: 38.0,
        kernel_launch_overhead_ns: 5000,
        pcie_bandwidth_gbps: 32.0,
        l2_cache_bytes: 6 * 1024 * 1024,
        l1_cache_kb: 128,
        l1_bandwidth_gbs: 9600.0,
        l2_bandwidth_gbs: 2400.0,
        max_warps_per_sm: 48,
        registers_per_sm: 65536,
        num_sms: 82,
    },
    GpuSpec {
        name: "L40S",
        sm_version: 89,
        peak_fp16_tflops: 362.0,
        peak_fp8_tflops: 733.0,
        peak_fp32_tflops: 91.6,
        peak_bandwidth_gbs: 864.0,
        vram_gb: 48.0,
        l2_cache_mb: 96.0,
        crossover_fp16: 419.0,
        crossover_fp8: 848.4,
        crossover_fp32: 106.0,
        kernel_launch_overhead_ns: 5000,
        pcie_bandwidth_gbps: 32.0,
        l2_cache_bytes: 48 * 1024 * 1024,
        l1_cache_kb: 128,
        l1_bandwidth_gbs: 12800.0,
        l2_bandwidth_gbs: 5600.0,
        max_warps_per_sm: 48,
        registers_per_sm: 65536,
        num_sms: 142,
    },
    // NVIDIA Jetson AGX Orin
    GpuSpec {
        name: "Orin",
        sm_version: 87,
        peak_fp16_tflops: 170.0,
        peak_fp8_tflops: 170.0,
        peak_fp32_tflops: 5.3,
        peak_bandwidth_gbs: 204.8,
        vram_gb: 64.0,
        l2_cache_mb: 4.0,
        crossover_fp16: 830.0,
        crossover_fp8: 830.0,
        crossover_fp32: 25.9,
        kernel_launch_overhead_ns: 8000,
        pcie_bandwidth_gbps: 0.0,
        l2_cache_bytes: 4 * 1024 * 1024,
        l1_cache_kb: 128,
        l1_bandwidth_gbs: 3200.0,
        l2_bandwidth_gbs: 800.0,
        max_warps_per_sm: 48,
        registers_per_sm: 65536,
        num_sms: 16,
    },
    // NVIDIA Jetson Orin NX (smaller edge)
    GpuSpec {
        name: "Orin-NX",
        sm_version: 87,
        peak_fp16_tflops: 100.0,
        peak_fp8_tflops: 100.0,
        peak_fp32_tflops: 3.1,
        peak_bandwidth_gbs: 102.4,
        vram_gb: 16.0,
        l2_cache_mb: 2.0,
        crossover_fp16: 976.0,
        crossover_fp8: 976.0,
        crossover_fp32: 30.3,
        kernel_launch_overhead_ns: 8000,
        pcie_bandwidth_gbps: 0.0,
        l2_cache_bytes: 2 * 1024 * 1024,
        l1_cache_kb: 128,
        l1_bandwidth_gbs: 1600.0,
        l2_bandwidth_gbs: 400.0,
        max_warps_per_sm: 48,
        registers_per_sm: 65536,
        num_sms: 8,
    },
    // NVIDIA B200 (Blackwell, sm_100) — MXFP8 per-block scaling + NVFP4
    GpuSpec {
        name: "B200",
        sm_version: 100,
        peak_fp16_tflops: 2250.0,
        peak_fp8_tflops: 4500.0,
        peak_fp32_tflops: 70.0,
        peak_bandwidth_gbs: 8000.0,
        vram_gb: 192.0,
        l2_cache_mb: 128.0,
        crossover_fp16: 281.3,
        crossover_fp8: 562.5,
        crossover_fp32: 8.75,
        kernel_launch_overhead_ns: 3000,
        pcie_bandwidth_gbps: 64.0,
        l2_cache_bytes: 128 * 1024 * 1024,
        l1_cache_kb: 256,
        l1_bandwidth_gbs: 25600.0,
        l2_bandwidth_gbs: 12000.0,
        max_warps_per_sm: 64,
        registers_per_sm: 65536,
        num_sms: 160,
    },
    // NVIDIA B100 (Blackwell, sm_100) — MXFP8 + NVFP4 (PCIe variant)
    GpuSpec {
        name: "B100",
        sm_version: 100,
        peak_fp16_tflops: 1750.0,
        peak_fp8_tflops: 3500.0,
        peak_fp32_tflops: 56.0,
        peak_bandwidth_gbs: 6400.0,
        vram_gb: 192.0,
        l2_cache_mb: 96.0,
        crossover_fp16: 273.4,
        crossover_fp8: 546.9,
        crossover_fp32: 8.75,
        kernel_launch_overhead_ns: 3500,
        pcie_bandwidth_gbps: 64.0,
        l2_cache_bytes: 96 * 1024 * 1024,
        l1_cache_kb: 256,
        l1_bandwidth_gbs: 20000.0,
        l2_bandwidth_gbs: 10000.0,
        max_warps_per_sm: 64,
        registers_per_sm: 65536,
        num_sms: 128,
    },
    // NVIDIA T4 (Turing, sm_75) — tight-SMEM target used by CSHA override tests.
    // Turing's L1/SMEM is split; a CTA can claim up to 96 KB of combined
    // L1+SMEM, but typical production kernels are limited to 64 KB by the
    // driver's default carveout.  We use 96 KB here (the documented maximum
    // configurable via cudaFuncSetAttribute), giving a budget of
    // (96 - 12) KB = 84 KB after the conservative CSHA reserve — enough for
    // a Level-2 pipelined kernel but NOT for Level-3 block fusion at the
    // standard tile sizes, which is the boundary the override-downgrade tests
    // are designed to exercise.
    GpuSpec {
        name: "T4",
        sm_version: 75,
        peak_fp16_tflops: 65.0,
        peak_fp8_tflops: 0.0,
        peak_fp32_tflops: 8.1,
        peak_bandwidth_gbs: 300.0,
        vram_gb: 16.0,
        l2_cache_mb: 4.0,
        crossover_fp16: 216.7,
        crossover_fp8: 0.0,
        crossover_fp32: 27.0,
        kernel_launch_overhead_ns: 8000,
        pcie_bandwidth_gbps: 16.0,
        l2_cache_bytes: 4 * 1024 * 1024,
        l1_cache_kb: 96,
        l1_bandwidth_gbs: 4000.0,
        l2_bandwidth_gbs: 1200.0,
        max_warps_per_sm: 32,
        registers_per_sm: 65536,
        num_sms: 40,
    },
];

/// Find a GPU by name. Case-insensitive prefix match; prefers SXM variants.
pub fn find_gpu(name: &str) -> Option<&'static GpuSpec> {
    let name_upper = name.to_uppercase().replace(' ', "-");

    // Exact match first
    if let Some(gpu) = GPU_DATABASE
        .iter()
        .find(|g| g.name.to_uppercase() == name_upper)
    {
        return Some(gpu);
    }

    // Prefix match
    let matches: Vec<&GpuSpec> = GPU_DATABASE
        .iter()
        .filter(|g| g.name.to_uppercase().starts_with(&name_upper))
        .collect();

    match matches.len() {
        0 => None,
        1 => Some(matches[0]),
        _ => matches
            .iter()
            .find(|g| g.name.contains("SXM"))
            .copied()
            .or(Some(matches[0])),
    }
}

/// Default GPU when none specified and auto-detect unavailable.
///
/// This is a *fallback*, not an identity. Anything that keys a cache, a tuning
/// record, or any other artifact that must not transfer between machines has to
/// go through [`local_device_identity`] instead — see its doc comment.
pub fn default_gpu() -> &'static GpuSpec {
    find_gpu("A100-SXM").unwrap()
}

/// The local CUDA device's driver-reported identity, probed once per process.
///
/// Roadmap item 10. `None` on a GPU-less machine, a non-cuda build, or when any
/// driver call fails — callers decide what that means for them.
///
/// **Why this is not `default_gpu()`:** the `@autotune` cache key used to be
/// built from `default_gpu()`, which returns `A100-SXM` unconditionally. Every
/// machine therefore hashed the string "A100-SXM / 80 / 108" into its key, so a
/// tuning result measured on one GPU was indistinguishable from — and reused
/// verbatim as — a result for any other. The identity has to come from the
/// driver for the key to mean anything.
#[cfg(feature = "cuda")]
unsafe fn select_cuda_device_ordinal() -> i32 {
    use cudarc::driver::sys::*;
    if let Some(k) = std::env::var("NSL_CUDA_DEVICE")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
    {
        return k.max(0);
    }
    if std::env::var("NSL_TP_SHM_PATH").is_err() {
        return 0;
    }
    let Some(rank) = std::env::var("NSL_LOCAL_RANK")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
    else {
        return 0;
    };
    let mut count: i32 = 0;
    if unsafe { cuDeviceGetCount(&mut count) } != CUresult::CUDA_SUCCESS || count <= 0 {
        return 0;
    }
    rank.max(0) % count
}

#[cfg(feature = "cuda")]
unsafe fn cuda_device_marketing_name(device: cudarc::driver::sys::CUdevice) -> Option<String> {
    use cudarc::driver::sys::*;
    let mut buf = [0i8; 128];
    if unsafe { cuDeviceGetName(buf.as_mut_ptr(), buf.len() as i32, device) }
        != CUresult::CUDA_SUCCESS
    {
        return None;
    }
    let cstr = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
    let mut name = cstr.to_str().ok()?.trim().to_string();
    for prefix in ["NVIDIA ", "GeForce ", "Tesla "] {
        if let Some(rest) = name.strip_prefix(prefix) {
            name = rest.to_string();
        }
    }
    if name.is_empty() { None } else { Some(name) }
}

#[cfg(all(feature = "cuda", feature = "experimental-csha"))]
pub(crate) fn probe_cuda_device_name() -> Option<String> {
    use cudarc::driver::sys::*;
    unsafe {
        if cuInit(0) != CUresult::CUDA_SUCCESS {
            return None;
        }
        let mut count: i32 = 0;
        if cuDeviceGetCount(&mut count) != CUresult::CUDA_SUCCESS || count == 0 {
            return None;
        }
        let ordinal = select_cuda_device_ordinal();
        let mut device: CUdevice = 0;
        if cuDeviceGet(&mut device, ordinal) != CUresult::CUDA_SUCCESS {
            return None;
        }
        cuda_device_marketing_name(device)
    }
}

#[cfg(feature = "cuda")]
fn probe_cuda_device_identity() -> Option<nsl_abi::wire::device_identity::CudaDeviceIdentity> {
    use cudarc::driver::sys::*;
    unsafe {
        if cuInit(0) != CUresult::CUDA_SUCCESS {
            return None;
        }
        let ordinal = select_cuda_device_ordinal();
        let mut device: CUdevice = 0;
        if cuDeviceGet(&mut device, ordinal) != CUresult::CUDA_SUCCESS {
            return None;
        }
        let name = cuda_device_marketing_name(device)?;
        let attr = |a| -> Option<u32> {
            let mut v: i32 = 0;
            if cuDeviceGetAttribute(&mut v, a, device) != CUresult::CUDA_SUCCESS || v < 0 {
                return None;
            }
            Some(v as u32)
        };
        let major = attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let sm_count = attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let mut driver: i32 = 0;
        if cuDriverGetVersion(&mut driver) != CUresult::CUDA_SUCCESS || driver < 0 {
            return None;
        }
        Some(nsl_abi::wire::device_identity::CudaDeviceIdentity {
            name,
            sm_version: major * 10 + minor,
            sm_count,
            driver_version: driver as u32,
        })
    }
}

pub fn local_device_identity() -> Option<&'static nsl_abi::wire::device_identity::CudaDeviceIdentity> {
    static IDENTITY: std::sync::OnceLock<Option<nsl_abi::wire::device_identity::CudaDeviceIdentity>> =
        std::sync::OnceLock::new();
    #[cfg(feature = "cuda")]
    let probe = probe_cuda_device_identity;
    #[cfg(not(feature = "cuda"))]
    let probe = || None;
    IDENTITY.get_or_init(probe).as_ref()
}

/// The GPU-database entry for the local device, matched EXACTLY on the
/// driver-reported name.
///
/// EXACT match only: `find_gpu`'s prefix fallback would silently hand a plain
/// "RTX 5070" the RTX-5070-Ti's spec, because "RTX-5070-TI" starts with
/// "RTX-5070". Detected names are full marketing strings — either the database
/// has that exact card or this returns `None` and the caller falls back loudly.
pub fn resolve_local_gpu() -> Option<&'static GpuSpec> {
    let name = &local_device_identity()?.name;
    let normalized = name.to_uppercase().replace(' ', "-");
    find_gpu(name).filter(|s| s.name.to_uppercase() == normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_find_gpu_exact() {
        let gpu = find_gpu("H100-SXM").unwrap();
        assert_eq!(gpu.name, "H100-SXM");
        assert_eq!(gpu.sm_version, 90);
    }

    #[test]
    fn test_find_gpu_case_insensitive() {
        let gpu = find_gpu("h100-sxm").unwrap();
        assert_eq!(gpu.name, "H100-SXM");
    }

    #[test]
    fn test_find_gpu_prefix_prefers_sxm() {
        let gpu = find_gpu("H100").unwrap();
        assert_eq!(gpu.name, "H100-SXM");
    }

    #[test]
    fn test_find_gpu_prefix_unique() {
        let gpu = find_gpu("RTX-4090").unwrap();
        assert_eq!(gpu.name, "RTX-4090");
    }

    #[test]
    fn test_find_gpu_not_found() {
        assert!(find_gpu("NONEXISTENT").is_none());
    }

    #[test]
    fn test_default_gpu() {
        assert_eq!(default_gpu().name, "A100-SXM");
    }

    #[test]
    fn test_crossover_by_dtype() {
        let h100 = find_gpu("H100-SXM").unwrap();
        assert!((h100.crossover(2) - 295.2).abs() < 0.1);
        assert!((h100.crossover(1) - 590.7).abs() < 0.1);
        assert!((h100.crossover(4) - 20.0).abs() < 0.1);
    }

    #[test]
    fn test_peak_tflops_by_dtype() {
        let h100 = find_gpu("H100-SXM").unwrap();
        assert!((h100.peak_tflops(2) - 989.0).abs() < 0.1);
        assert!((h100.peak_tflops(1) - 1979.0).abs() < 0.1);
        assert!((h100.peak_tflops(4) - 67.0).abs() < 0.1);
    }

    #[test]
    fn test_database_has_all_gpus() {
        assert_eq!(GPU_DATABASE.len(), 13);
        let names: Vec<&str> = GPU_DATABASE.iter().map(|g| g.name).collect();
        assert!(names.contains(&"RTX-5070-Ti"));
        assert!(names.contains(&"A100-SXM"));
        assert!(names.contains(&"H100-SXM"));
        assert!(names.contains(&"RTX-4090"));
        assert!(names.contains(&"RTX-3090"));
        assert!(names.contains(&"L40S"));
        assert!(names.contains(&"Orin"));
        assert!(names.contains(&"Orin-NX"));
        assert!(names.contains(&"B200"));
        assert!(names.contains(&"B100"));
    }

    /// Launch overhead and PCIe bandwidth are read by the CFIE persistent
    /// kernel model, the CSLA window planner and the CCR cost model.
    #[test]
    fn test_launch_and_transfer_fields_present() {
        let h100 = find_gpu("H100-SXM").unwrap();
        assert_eq!(h100.kernel_launch_overhead_ns, 5000);
        assert!((h100.pcie_bandwidth_gbps - 64.0).abs() < 0.1);
        assert_eq!(h100.l2_cache_bytes, 50 * 1024 * 1024);
    }

    #[test]
    fn test_edge_gpu_orin() {
        let orin = find_gpu("Orin").unwrap();
        assert_eq!(orin.name, "Orin");
        assert_eq!(orin.sm_version, 87);
        assert!((orin.pcie_bandwidth_gbps).abs() < 0.01); // unified memory, no PCIe
    }

    #[test]
    fn test_ptx_target_selection() {
        let h100 = find_gpu("H100-SXM").unwrap();
        assert_eq!(h100.ptx_version(), "8.4");

        let a100 = find_gpu("A100-SXM").unwrap();
        assert_eq!(a100.ptx_version(), "7.0");
    }

    #[test]
    fn test_warp_group_size() {
        let h100 = find_gpu("H100-SXM").unwrap();
        assert_eq!(
            h100.warp_group_size(),
            128,
            "Hopper uses 128-thread warp groups"
        );

        let a100 = find_gpu("A100-SXM").unwrap();
        assert_eq!(a100.warp_group_size(), 32, "Ampere uses 32-thread warps");
    }

    #[test]
    fn test_hopper_ptx_target_is_sm90a() {
        let h100 = find_gpu("H100-SXM").unwrap();
        assert_eq!(
            h100.ptx_version(),
            "8.4",
            "Hopper needs PTX 8.4 for wgmma/TMA/setmaxnreg"
        );
    }
}

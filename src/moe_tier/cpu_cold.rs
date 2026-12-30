//! Discrete-Only `x86_64` AVX-512 / AVX2 Cold-Expert CPU Co-Execution (`AdaOffload`, Pillar 4.3).
//!
//! Architecture & Hardware Discipline:
//! - **HARD UMA GUARD:** Strictly disabled on integrated UMA GPUs
//!   (`crate::memwatch::is_integrated_uma() == true`, e.g. GB10 / DGX Spark), because CPU and GPU
//!   share the same physical memory bus and CPU matvecs would steal GPU LPDDR5X bandwidth.
//! - **Discrete RTX + DDR5 Co-Execution:** On discrete GPUs backed by Host DDR5 (`DiscreteFullL2`
//!   or L2 hits in `DiscreteTieredL2L3`), cold experts that miss L1 VRAM can execute directly on
//!   host CPU AVX-512 / AVX2 cores over pinned L2 DDR5 slabs in parallel with GPU L1-hot experts,
//!   avoiding PCIe Gen5/Gen4 H2D stalls on cold tail experts.
//! - **Deterministic Reduction:** Parallel CPU workers evaluate independent cold experts into
//!   per-expert FP32 scratch buffers and reduce weighted contributions in strictly ascending
//!   `expert_id` order (`< 1e-5` max abs diff vs GPU FP32 reference, 100% thread-schedule invariant).

use super::opts::{ColdExpertCpuMode, TierTopology};
use super::slab::L2HostSlab;
#[cfg(target_arch = "x86_64")]
use crate::tfq5::INV_SQRT128;
use crate::tfq5::{
    f16_to_f32, PWV5_LUT_SHIFT, PWV5_MUL_CONST, PWV5_SEED_INIT, TFQ5_BLOCK, TFQ5_TILES_PER_BLK,
};
use crate::tier_io::tfp5_stream::{ExpertExtent, Tfp5ExpertExtentTable};
use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys as cu, CudaDevice};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

/// Bit 30 of `TierDoorbell::layer_id` arming discrete-only live CPU cold-expert co-execution
/// (bit 31 is `TIER_LAYER_FLAG_SPLIT_DOWN`).
pub const TIER_LAYER_FLAG_CPU_COLD: u32 = 1u32 << 30;

/// Maximum decode / speculative-verify batch rows eligible for live CPU cold-expert co-execution
/// (`M <= 16`, covering single-token decode AND full `DWarp-v2` `block = 16` verify!).
pub const CPU_COLD_MAX_TOKENS: usize = 16;

/// Maximum `top_k` routed experts per token supported by [`CpuColdBuf`].
pub const CPU_COLD_MAX_TOPK: usize = 16;

/// Maximum `(token, k)` routing pairs (`CPU_COLD_MAX_TOKENS * CPU_COLD_MAX_TOPK`).
pub const CPU_COLD_MAX_PAIRS: usize = CPU_COLD_MAX_TOKENS * CPU_COLD_MAX_TOPK;

/// Maximum hidden dimension supported by [`CpuColdBuf`] (`Qwen4=2048`, `Inkling-2=4608`, `DSv4.1=5120`).
pub const CPU_COLD_MAX_HIDDEN: usize = 8192;

/// SwiGLU-variant activation applied between `(gate, up)` and `down` on CPU cold experts.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdActKind {
    /// Standard `SiLU(g) * u` rounded to BF16 RNE (`Qwen4`).
    Silu = 0,
    /// Soft-capped `SiTU-GLU`: `(tanh(g/beta)*beta) * sigmoid(g) * softcap(u, linear_beta)` (`Inkling-2`).
    SituSoftcap = 1,
    /// Clamped `SwiGLU`: `g = min(g, limit)`, `u = clamp(u, -limit, limit)`, `SiLU(g) * u` BF16 RNE (`DeepSeek-V4.1`).
    SwigluClamp = 2,
}

impl ColdActKind {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::SituSoftcap,
            2 => Self::SwigluClamp,
            _ => Self::Silu,
        }
    }
}

/// Cacheline-separated mapped host-device buffer (`cuMemHostAlloc(DEVICEMAP | PORTABLE)`) carrying
/// small-batch activations (`~9–36 KiB`), routing metadata, CPU-assigned skip list, and FP32
/// partial outputs for zero-CUDA-graph-recapture GPU+CPU hybrid MoE execution.
///
/// Layout MUST match `struct Tfq5CpuColdBuf` in `16_moe_tfq5.cuh`, `68_experts_tfq5.cuh`, and
/// `35_tfq5_moe.cuh` byte-for-byte!
#[repr(C, align(64))]
pub struct CpuColdBuf {
    // Cacheline 0 (bytes 0..64): GPU -> Host request metadata (written before `db.req_seq`)
    /// `0 = f32` (`Inkling-2`), `1 = bf16` packed 2 per `u32` (`Qwen4`, `DeepSeek-V4.1`).
    pub x_dtype: u32,
    pub m_tokens: u32,
    pub hidden: u32,
    pub top_k: u32,
    pub e0: i32,
    pub e1: i32,
    pub act_kind: u32,
    pub _pad0a: u32,
    pub act_p0: f32,
    pub act_p1: f32,
    pub _pad0b: [u32; 6],

    // Cacheline 1 (bytes 64..128): Host -> GPU reply & completion
    /// Released by `CpuColdWorker` after `y_f32` is written (or immediately by `DoorbellWorker`
    /// when `cpu_n_skip == 0`).
    pub cpu_done_seq: AtomicU64,
    /// Number of valid local expert IDs in `cpu_skip_eids` (written BEFORE `db.ack_seq`).
    pub cpu_n_skip: u32,
    pub cpu_abort: AtomicU32,
    pub _pad1: [u32; 12],

    // Payloads (64-byte aligned, starting at byte 128)
    pub top_ids: [i32; CPU_COLD_MAX_PAIRS],       // 1024 B (bytes 128..1152)
    pub top_wts: [f32; CPU_COLD_MAX_PAIRS],       // 1024 B (bytes 1152..2176)
    pub cpu_skip_eids: [u32; CPU_COLD_MAX_PAIRS], // 1024 B (bytes 2176..3200)
    /// Input activations: `m * hidden` `f32`s (`x_dtype == 0`) or packed `bf16` pairs (`x_dtype == 1`).
    pub x_raw: [u32; CPU_COLD_MAX_TOKENS * CPU_COLD_MAX_HIDDEN], // 512 KiB (bytes 3200..527488)
    /// Deterministic ascending-`expert_id` FP32 partial output accumulated by CPU workers.
    pub y_f32: [f32; CPU_COLD_MAX_TOKENS * CPU_COLD_MAX_HIDDEN], // 512 KiB (bytes 527488..1051776)
}

/// RAII wrapper around the pinned, device-mapped [`CpuColdBuf`] allocation (~128.5 KiB).
pub struct MappedCpuColdBuf {
    dev: Arc<CudaDevice>,
    host_ptr: *mut CpuColdBuf,
    dev_ptr: u64,
}

unsafe impl Send for MappedCpuColdBuf {}
unsafe impl Sync for MappedCpuColdBuf {}

impl MappedCpuColdBuf {
    pub fn alloc(dev: &Arc<CudaDevice>) -> Result<Self> {
        dev.bind_to_thread()?;
        let bytes = std::mem::size_of::<CpuColdBuf>();
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        let flags = cu::CU_MEMHOSTALLOC_DEVICEMAP | cu::CU_MEMHOSTALLOC_PORTABLE;
        let r = unsafe { cu::cuMemHostAlloc(&mut raw, bytes, flags) };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS && !raw.is_null(),
            "moe_tier: cuMemHostAlloc(CpuColdBuf, {bytes} B) failed: {r:?}"
        );
        unsafe {
            std::ptr::write_bytes(raw as *mut u8, 0, bytes);
        }
        let mut dev_ptr: cu::CUdeviceptr = 0;
        let r2 = unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dev_ptr, raw, 0) };
        if r2 != cu::CUresult::CUDA_SUCCESS || dev_ptr == 0 {
            unsafe {
                let _ = cu::cuMemFreeHost(raw);
            }
            bail!("moe_tier: cuMemHostGetDevicePointer(CpuColdBuf) failed: {r2:?}");
        }
        Ok(Self {
            dev: Arc::clone(dev),
            host_ptr: raw as *mut CpuColdBuf,
            dev_ptr: dev_ptr as u64,
        })
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    #[inline]
    pub fn host_ref(&self) -> &CpuColdBuf {
        unsafe { &*self.host_ptr }
    }

    #[inline]
    pub unsafe fn host_mut(&self) -> &mut CpuColdBuf {
        &mut *self.host_ptr
    }
}

impl Drop for MappedCpuColdBuf {
    fn drop(&mut self) {
        let _ = self.dev.bind_to_thread();
        unsafe {
            let _ = cu::cuMemFreeHost(self.host_ptr as *mut std::ffi::c_void);
        }
    }
}

/// Active host CPU SIMD backend detected at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuSimdIsa {
    Avx512,
    Avx2Fma,
    Scalar,
}

impl CpuSimdIsa {
    #[inline]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                return Self::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Self::Avx2Fma;
            }
        }
        Self::Scalar
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Avx512 => "AVX-512",
            Self::Avx2Fma => "AVX2+FMA",
            Self::Scalar => "scalar",
        }
    }

    /// Approximate multi-core sustained Host-RAM TFQ5 GEMV bandwidth estimate (GB/s) across
    /// `workers` threads for the online PCIe-vs-CPU dispatch cost model.
    #[inline]
    pub fn estimated_total_bw_gbs(self, workers: usize) -> f64 {
        let w = workers.max(1) as f64;
        match self {
            Self::Avx512 => (w * 3.2).clamp(12.0, 56.0),
            Self::Avx2Fma => (w * 1.6).clamp(8.0, 36.0),
            Self::Scalar => (w * 0.4).clamp(1.5, 8.0),
        }
    }

    /// Approximate nominal multi-core sustained DDR5 TFQ5 GEMV bandwidth estimate (GB/s).
    #[inline]
    pub const fn nominal_bw_gbs(self) -> f64 {
        match self {
            Self::Avx512 => 42.0,
            Self::Avx2Fma => 24.0,
            Self::Scalar => 6.0,
        }
    }
}

/// Resolved runtime policy for discrete cold-expert CPU co-execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColdExpertCpuPolicy {
    pub enabled: bool,
    pub isa: CpuSimdIsa,
    pub workers: usize,
    pub disabled_reason: &'static str,
}

impl ColdExpertCpuPolicy {
    /// Resolve `ColdExpertCpuPolicy` enforcing the hard UMA guard (`is_uma == true` ALWAYS disables!).
    pub fn resolve(mode: ColdExpertCpuMode, is_uma: bool, topo: TierTopology) -> Self {
        Self::resolve_with_hw(mode, is_uma, topo, 24.0, 0.5)
    }

    /// Hardware-calibrated policy resolver incorporating measured PCIe H2D link bandwidth and L1
    /// residency prior so `DiscreteSplitUva` auto-engages multi-core CPU co-execution on narrow
    /// PCIe links (`< 9.5 GB/s` + `>= 12` AVX2/AVX-512 workers + `< 72%` L1 residency, e.g.
    /// multi-core Xeon over PCIe Gen 3 x8) while keeping wide-PCIe hosts zero-doorbell.
    pub fn resolve_with_hw(
        mode: ColdExpertCpuMode,
        is_uma: bool,
        topo: TierTopology,
        pcie_h2d_gbs: f64,
        l1_hit_prior: f64,
    ) -> Self {
        let isa = CpuSimdIsa::detect();
        if is_uma {
            return Self {
                enabled: false,
                isa,
                workers: 0,
                disabled_reason: "uma-hard-off",
            };
        }
        if matches!(mode, ColdExpertCpuMode::Off) {
            return Self {
                enabled: false,
                isa,
                workers: 0,
                disabled_reason: "cli-off",
            };
        }
        if !topo.uses_l2_ram() {
            return Self {
                enabled: false,
                isa,
                workers: 0,
                disabled_reason: "no-l2-ram",
            };
        }
        if matches!(topo, TierTopology::DiscreteSplitUva) && matches!(mode, ColdExpertCpuMode::Auto)
        {
            // Keep `DiscreteSplitUva` 100% zero-doorbell GPU Tensor-Core (`FP16 TC m16n8k16`) by
            // default: both L1 and cold UVA run the identical GPU kernel inside 1 captured CUDA
            // graph (preserving strict 0-ULP Greedy `T=0` bit-identity when `AsyncExpertPager`
            // dynamically promotes experts between UVA and Zone-2 L1, with zero CPU sync stalls).
            // Users can still opt in explicitly via `--expert-cold-cpu on`.
            return Self {
                enabled: false,
                isa,
                workers: 0,
                disabled_reason: "split-uva-zero-doorbell",
            };
        }
        if matches!(mode, ColdExpertCpuMode::Auto) && matches!(isa, CpuSimdIsa::Scalar) {
            return Self {
                enabled: false,
                isa,
                workers: 0,
                disabled_reason: "no-avx",
            };
        }
        let avail_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        // Reserve 2 cores for the HTTP server + `moe-tier-db` doorbell thread.
        let workers = avail_cores.saturating_sub(2).clamp(1, 32);
        Self {
            enabled: true,
            isa,
            workers,
            disabled_reason: "",
        }
    }
}

/// Online cost-model split decision between PCIe H2D -> GPU L1 and Host DDR5 CPU co-execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColdDispatchSplit {
    pub gpu_h2d_count: usize,
    pub cpu_coexec_count: usize,
}

/// Partition `n_l2_misses` cold L2-RAM experts into `(gpu_h2d_count, cpu_coexec_count)` so the
/// PCIe H2D transfer time and host CPU GEMV time overlap evenly, minimizing `max(t_pcie, t_cpu)`.
///
/// Only routes experts to CPU at low token multiplicity per expert (`m_per_expert <= 2`, where
/// TFQ5 is strictly memory-bandwidth-bound on both PCIe and DDR5).
pub fn plan_cold_cpu_split(
    n_l2_misses: usize,
    m_per_expert: usize,
    pcie_h2d_gbs: f64,
    cpu_ddr_gbs: f64,
    policy: ColdExpertCpuPolicy,
) -> ColdDispatchSplit {
    plan_cold_cpu_split_ex(
        n_l2_misses,
        0,
        m_per_expert,
        pcie_h2d_gbs,
        cpu_ddr_gbs,
        policy,
        false,
    )
}

/// Extended split planner taking `(n_single_cold, n_multi_cold)` where `n_multi_cold` experts have
/// token multiplicity `>= 2` (so they stay on GPU Tensor Cores) while `n_single_cold` experts have
/// multiplicity `1..=2` (eligible for parallel multi-core CPU GEMV co-execution).
pub fn plan_cold_cpu_split_ex(
    n_single_cold: usize,
    n_multi_cold: usize,
    m_per_expert: usize,
    pcie_h2d_gbs: f64,
    cpu_ddr_gbs: f64,
    policy: ColdExpertCpuPolicy,
    is_split_uva: bool,
) -> ColdDispatchSplit {
    let n_total = n_single_cold + n_multi_cold;
    if !policy.enabled || n_total <= 1 || n_single_cold == 0 || m_per_expert > 2 || cpu_ddr_gbs <= 0.1 {
        return ColdDispatchSplit {
            gpu_h2d_count: n_total,
            cpu_coexec_count: 0,
        };
    }
    let pcie = pcie_h2d_gbs.max(1.0);
    // Balance `k_cpu / eff_cpu ~= (n_total - k_cpu) / pcie`, accounting for ~1.15x CPU dequant overhead.
    let eff_cpu = cpu_ddr_gbs / (1.15 * (m_per_expert.max(1) as f64));
    let frac_cpu = eff_cpu / (pcie + eff_cpu);
    let raw_cpu = (n_total as f64 * frac_cpu).floor() as usize;
    // On `DiscreteSplitUva` (where `AsyncExpertPager` handles background L1 promotion), allow up to
    // `3/4` of total cold misses (bounded by `n_single_cold` and keeping `>= 1` cold expert on GPU);
    // on `FullL2` / `TieredL2L3`, cap at `n_total / 2` so synchronous L1 S3-FIFO stays fed.
    let cap = if is_split_uva {
        ((n_total * 3) / 4).max(1).min(n_total - 1)
    } else {
        n_total / 2
    };
    let cpu_coexec_count = raw_cpu.min(n_single_cold).min(cap);
    ColdDispatchSplit {
        gpu_h2d_count: n_total - cpu_coexec_count,
        cpu_coexec_count,
    }
}

// =============================================================================
// Bit-Exact Vectorized FWHT-128 & TFQ5 GEMV (AVX-512, AVX2+FMA, Scalar)
// =============================================================================

#[inline(always)]
fn funnelshift_l(lo: u32, hi: u32, off: u32) -> u32 {
    let s = off & 31;
    if s == 0 {
        hi
    } else {
        (hi << s) | (lo >> (32 - s))
    }
}

#[inline(always)]
fn decode_lane_bits64(tw: &[u32], rate_x2: u32, lane: u32) -> u64 {
    let ke = rate_x2 >> 1;
    let nw = 4 * rate_x2;
    let vword = |idx: u32| -> u32 {
        if idx == 0 {
            PWV5_SEED_INIT
        } else if idx <= nw {
            unsafe { *tw.get_unchecked((idx - 1) as usize) }
        } else {
            0
        }
    };
    let b0 = 16 + 4 * lane * rate_x2 + ke;
    let widx = b0 >> 5;
    let off = b0 & 31;
    let t0 = vword(widx);
    let t1 = vword(widx + 1);
    let t2 = vword(widx + 2);
    let hi32 = funnelshift_l(t1, t0, off);
    let lo32 = funnelshift_l(t2, t1, off);
    ((hi32 as u64) << 32) | (lo32 as u64)
}

#[inline(always)]
fn tfq5_tile_pos(lane: u32, j: u32) -> (usize, usize) {
    let g = lane >> 2;
    let t = lane & 3;
    let half_n = j >> 2;
    let pair_in_half = (j >> 1) & 1;
    let eo = j & 1;
    ((8 * half_n + g) as usize, (8 * pair_in_half + 2 * t + eo) as usize)
}

/// Fast normalized 128-point FWHT (`H_128 / sqrt(128)`), runtime-dispatched to AVX-512 / AVX2 / scalar.
#[inline]
pub fn fwht128_fast(v: &mut [f32; 128]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe { fwht128_avx512(v) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { fwht128_avx2(v) };
            return;
        }
    }
    crate::tfq5::fwht128_f32(v);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn fwht128_avx512(v: &mut [f32; 128]) {
    use std::arch::x86_64::*;

    // First run the 4 intra-16-lane butterfly stages cleanly across the 8 16-wide chunks,
    // then run the 3 cross-vector butterfly stages (len = 16, 32, 64) across 8 __m512 registers.
    for base in (0..128).step_by(16) {
        let mut s = [0.0f32; 16];
        s.copy_from_slice(&v[base..base + 16]);
        let mut len = 1usize;
        while len < 16 {
            let step = len * 2;
            let mut i = 0usize;
            while i < 16 {
                for j in 0..len {
                    let a = s[i + j];
                    let b = s[i + j + len];
                    s[i + j] = a + b;
                    s[i + j + len] = a - b;
                }
                i += step;
            }
            len = step;
        }
        v[base..base + 16].copy_from_slice(&s);
    }

    let p = v.as_mut_ptr();
    let mut r = [
        _mm512_loadu_ps(p),
        _mm512_loadu_ps(p.add(16)),
        _mm512_loadu_ps(p.add(32)),
        _mm512_loadu_ps(p.add(48)),
        _mm512_loadu_ps(p.add(64)),
        _mm512_loadu_ps(p.add(80)),
        _mm512_loadu_ps(p.add(96)),
        _mm512_loadu_ps(p.add(112)),
    ];

    // Stage len = 16: pairs (0,1), (2,3), (4,5), (6,7)
    for k in (0..8).step_by(2) {
        let a = r[k];
        let b = r[k + 1];
        r[k] = _mm512_add_ps(a, b);
        r[k + 1] = _mm512_sub_ps(a, b);
    }
    // Stage len = 32: pairs (0,2), (1,3), (4,6), (5,7)
    for base in (0..8).step_by(4) {
        for j in 0..2 {
            let a = r[base + j];
            let b = r[base + j + 2];
            r[base + j] = _mm512_add_ps(a, b);
            r[base + j + 2] = _mm512_sub_ps(a, b);
        }
    }
    // Stage len = 64: pairs (0,4), (1,5), (2,6), (3,7) + scale by INV_SQRT128
    let inv = _mm512_set1_ps(INV_SQRT128);
    for j in 0..4 {
        let a = r[j];
        let b = r[j + 4];
        r[j] = _mm512_mul_ps(_mm512_add_ps(a, b), inv);
        r[j + 4] = _mm512_mul_ps(_mm512_sub_ps(a, b), inv);
    }

    for (i, reg) in r.iter().enumerate() {
        _mm512_storeu_ps(p.add(i * 16), *reg);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht128_avx2(v: &mut [f32; 128]) {
    use std::arch::x86_64::*;

    for base in (0..128).step_by(8) {
        let mut s = [0.0f32; 8];
        s.copy_from_slice(&v[base..base + 8]);
        let mut len = 1usize;
        while len < 8 {
            let step = len * 2;
            let mut i = 0usize;
            while i < 8 {
                for j in 0..len {
                    let a = s[i + j];
                    let b = s[i + j + len];
                    s[i + j] = a + b;
                    s[i + j + len] = a - b;
                }
                i += step;
            }
            len = step;
        }
        v[base..base + 8].copy_from_slice(&s);
    }

    let p = v.as_mut_ptr();
    let mut r = [_mm256_setzero_ps(); 16];
    for i in 0..16 {
        r[i] = _mm256_loadu_ps(p.add(i * 8));
    }

    // len = 8, 16, 32, 64 across the 16 __m256 registers
    for &stride in &[1usize, 2, 4, 8] {
        let step = stride * 2;
        let mut base = 0usize;
        while base < 16 {
            for j in 0..stride {
                let a = r[base + j];
                let b = r[base + j + stride];
                r[base + j] = _mm256_add_ps(a, b);
                r[base + j + stride] = _mm256_sub_ps(a, b);
            }
            base += step;
        }
    }

    let inv = _mm256_set1_ps(INV_SQRT128);
    for (i, reg) in r.iter().enumerate() {
        _mm256_storeu_ps(p.add(i * 8), _mm256_mul_ps(*reg, inv));
    }
}

/// Fast TFQ5 GEMV (`y [R] = W_tfq5 [R, C] @ x [C]`), runtime-dispatched to AVX-512 / AVX2+FMA / scalar.
/// Matches `crate::tfq5::tfq5_gemv_f32` within `< 1e-5` max abs diff across all `rate_x2 in 3..=8`.
#[allow(clippy::too_many_arguments)]
pub fn tfq5_gemv_f32_fast(
    weights: &[u32],
    scales: &[u16],
    su: &[u16],
    sv: &[u16],
    lut_f32: &[f32],
    x: &[f32],
    r: usize,
    c: usize,
    rate_x2: u32,
) -> Vec<f32> {
    let mut y = vec![0.0f32; r];
    tfq5_gemv_f32_fast_into(weights, scales, su, sv, lut_f32, x, r, c, rate_x2, &mut y);
    y
}

/// Allocation-free inner fast TFQ5 GEMV writing directly into `y_out[0..r]`.
#[allow(clippy::too_many_arguments)]
pub fn tfq5_gemv_f32_fast_into(
    weights: &[u32],
    scales: &[u16],
    su: &[u16],
    sv: &[u16],
    lut_f32: &[f32],
    x: &[f32],
    r: usize,
    c: usize,
    rate_x2: u32,
    y_out: &mut [f32],
) {
    debug_assert_eq!(r % TFQ5_BLOCK, 0);
    debug_assert_eq!(c % TFQ5_BLOCK, 0);
    debug_assert!(y_out.len() >= r);

    let nbc = c / TFQ5_BLOCK;
    let mut x_rot = vec![0.0f32; c];
    for bc in 0..nbc {
        let mut blk = [0.0f32; 128];
        let base = bc * 128;
        for i in 0..128 {
            blk[i] = f16_to_f32(su[base + i]) * x[base + i];
        }
        fwht128_fast(&mut blk);
        x_rot[base..base + 128].copy_from_slice(&blk);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
        {
            unsafe {
                tfq5_gemv_blocks_avx512(weights, scales, sv, lut_f32, &x_rot, r, c, rate_x2, y_out);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                tfq5_gemv_blocks_avx2(weights, scales, sv, lut_f32, &x_rot, r, c, rate_x2, y_out);
            }
            return;
        }
    }

    tfq5_gemv_blocks_scalar(weights, scales, sv, lut_f32, &x_rot, r, c, rate_x2, y_out);
}

#[allow(clippy::too_many_arguments)]
fn tfq5_gemv_blocks_scalar(
    weights: &[u32],
    scales: &[u16],
    sv: &[u16],
    lut_f32: &[f32],
    x_rot: &[f32],
    r: usize,
    c: usize,
    rate_x2: u32,
    y_out: &mut [f32],
) {
    let nbr = r / TFQ5_BLOCK;
    let nbc = c / TFQ5_BLOCK;
    let tw = (4 * rate_x2) as usize;
    let blk_words = TFQ5_TILES_PER_BLK * tw;
    let ko = (rate_x2 + 1) >> 1;

    let mut w_cursor = 0usize;
    for br in 0..nbr {
        let mut y_rot = [0.0f32; 128];
        for bc in 0..nbc {
            let sc = f16_to_f32(scales[br * nbc + bc]);
            let blk_w = &weights[w_cursor..w_cursor + blk_words];
            w_cursor += blk_words;
            let xr_base = bc * 128;
            let mut blk_acc = [0.0f32; 128];
            for tc8 in 0..8usize {
                let x_tile = &x_rot[xr_base + tc8 * 16..xr_base + tc8 * 16 + 16];
                for tr8 in 0..8usize {
                    let tile_idx = 8 * tc8 + tr8;
                    let tw_slice = &blk_w[tile_idx * tw..(tile_idx + 1) * tw];
                    let acc_base = tr8 * 16;
                    for lane in 0..32u32 {
                        let bits = decode_lane_bits64(tw_slice, rate_x2, lane);
                        for pair in 0..4u32 {
                            let st_e = ((bits >> (48 - pair * rate_x2)) & 0xFFFF) as u32;
                            let st_o = ((bits >> (48 - pair * rate_x2 - ko)) & 0xFFFF) as u32;
                            let idx_e = (st_e.wrapping_mul(PWV5_MUL_CONST) >> PWV5_LUT_SHIFT) as usize;
                            let idx_o = (st_o.wrapping_mul(PWV5_MUL_CONST) >> PWV5_LUT_SHIFT) as usize;
                            let (lr0, lc0) = tfq5_tile_pos(lane, 2 * pair);
                            let (lr1, lc1) = tfq5_tile_pos(lane, 2 * pair + 1);
                            blk_acc[acc_base + lr0] += lut_f32[idx_e] * x_tile[lc0];
                            blk_acc[acc_base + lr1] += lut_f32[idx_o] * x_tile[lc1];
                        }
                    }
                }
            }
            for i in 0..128 {
                y_rot[i] += sc * blk_acc[i];
            }
        }
        fwht128_fast(&mut y_rot);
        let yb = br * 128;
        for i in 0..128 {
            y_out[yb + i] = f16_to_f32(sv[yb + i]) * y_rot[i];
        }
    }
}

/// AVX-512 vectorized TFQ5 block GEMV: processes 16 trellis lanes simultaneously per iteration
/// (`lanes 0..16` -> `g = 0..4`, `lanes 16..32` -> `g = 4..8`) with `_mm512_i32gather_ps` +
/// `_mm512_fmadd_ps` and register-resident `x_tile` broadcast vectors (0 memory loads for `x`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn tfq5_gemv_blocks_avx512(
    weights: &[u32],
    scales: &[u16],
    sv: &[u16],
    lut_f32: &[f32],
    x_rot: &[f32],
    r: usize,
    c: usize,
    rate_x2: u32,
    y_out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let nbr = r / TFQ5_BLOCK;
    let nbc = c / TFQ5_BLOCK;
    let tw = (4 * rate_x2) as usize;
    let blk_words = TFQ5_TILES_PER_BLK * tw;
    let ko = (rate_x2 + 1) >> 1;
    let lut_ptr = lut_f32.as_ptr();
    let mul_v = _mm512_set1_epi32(PWV5_MUL_CONST as i32);

    // Precompute the 4 `x_tile` index-broadcast patterns for `(pair_in_half, eo)`:
    // Lane `4*g + t` (`t in 0..4`) reads `x_tile[8*pair_in_half + 2*t + eo]`.
    let perm_p0e0 = _mm512_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6);
    let perm_p0e1 = _mm512_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7, 1, 3, 5, 7, 1, 3, 5, 7);
    let perm_p1e0 = _mm512_setr_epi32(8, 10, 12, 14, 8, 10, 12, 14, 8, 10, 12, 14, 8, 10, 12, 14);
    let perm_p1e1 = _mm512_setr_epi32(9, 11, 13, 15, 9, 11, 13, 15, 9, 11, 13, 15, 9, 11, 13, 15);

    let mut w_cursor = 0usize;
    for br in 0..nbr {
        let mut y_rot = [0.0f32; 128];
        for bc in 0..nbc {
            let sc = f16_to_f32(scales[br * nbc + bc]);
            let blk_w = &weights[w_cursor..w_cursor + blk_words];
            w_cursor += blk_words;
            let xr_base = bc * 128;
            let mut blk_acc = [0.0f32; 128];

            for tc8 in 0..8usize {
                let x_full = _mm512_loadu_ps(x_rot.as_ptr().add(xr_base + tc8 * 16));
                let x_j = [
                    _mm512_permutexvar_ps(perm_p0e0, x_full),
                    _mm512_permutexvar_ps(perm_p0e1, x_full),
                    _mm512_permutexvar_ps(perm_p1e0, x_full),
                    _mm512_permutexvar_ps(perm_p1e1, x_full),
                ];

                for tr8 in 0..8usize {
                    let tile_idx = 8 * tc8 + tr8;
                    let tw_slice = &blk_w[tile_idx * tw..(tile_idx + 1) * tw];
                    let acc_base = tr8 * 16;

                    for half_lane in 0..2u32 {
                        let lane_base = half_lane * 16;
                        let mut bits16 = [0u64; 16];
                        for l in 0..16u32 {
                            bits16[l as usize] = decode_lane_bits64(tw_slice, rate_x2, lane_base + l);
                        }

                        let mut acc_lo = _mm512_setzero_ps();
                        let mut acc_hi = _mm512_setzero_ps();

                        for pair in 0..4u32 {
                            let sh_e = 48 - pair * rate_x2;
                            let sh_o = sh_e - ko;
                            let mut st_e_arr = [0i32; 16];
                            let mut st_o_arr = [0i32; 16];
                            for l in 0..16 {
                                st_e_arr[l] = ((bits16[l] >> sh_e) & 0xFFFF) as i32;
                                st_o_arr[l] = ((bits16[l] >> sh_o) & 0xFFFF) as i32;
                            }
                            let idx_e = _mm512_srli_epi32(
                                _mm512_mullo_epi32(_mm512_loadu_si512(st_e_arr.as_ptr() as *const _), mul_v),
                                PWV5_LUT_SHIFT as u32,
                            );
                            let idx_o = _mm512_srli_epi32(
                                _mm512_mullo_epi32(_mm512_loadu_si512(st_o_arr.as_ptr() as *const _), mul_v),
                                PWV5_LUT_SHIFT as u32,
                            );
                            let w_e = _mm512_i32gather_ps::<4>(idx_e, lut_ptr as *const _);
                            let w_o = _mm512_i32gather_ps::<4>(idx_o, lut_ptr as *const _);

                            let x_e = x_j[((pair & 1) * 2) as usize];
                            let x_o = x_j[((pair & 1) * 2 + 1) as usize];
                            if pair < 2 {
                                acc_lo = _mm512_fmadd_ps(w_e, x_e, acc_lo);
                                acc_lo = _mm512_fmadd_ps(w_o, x_o, acc_lo);
                            } else {
                                acc_hi = _mm512_fmadd_ps(w_e, x_e, acc_hi);
                                acc_hi = _mm512_fmadd_ps(w_o, x_o, acc_hi);
                            }
                        }

                        // Horizontally sum each 4-float quad (`t = 0..3`) into its target row `g`!
                        let mut lo_buf = [0.0f32; 16];
                        let mut hi_buf = [0.0f32; 16];
                        _mm512_storeu_ps(lo_buf.as_mut_ptr(), acc_lo);
                        _mm512_storeu_ps(hi_buf.as_mut_ptr(), acc_hi);
                        let g_base = (half_lane * 4) as usize;
                        for g in 0..4usize {
                            let q = g * 4;
                            blk_acc[acc_base + g_base + g] +=
                                (lo_buf[q] + lo_buf[q + 1]) + (lo_buf[q + 2] + lo_buf[q + 3]);
                            blk_acc[acc_base + 8 + g_base + g] +=
                                (hi_buf[q] + hi_buf[q + 1]) + (hi_buf[q + 2] + hi_buf[q + 3]);
                        }
                    }
                }
            }

            let sc_v = _mm512_set1_ps(sc);
            for i in (0..128).step_by(16) {
                let cur = _mm512_loadu_ps(y_rot.as_ptr().add(i));
                let add = _mm512_loadu_ps(blk_acc.as_ptr().add(i));
                _mm512_storeu_ps(y_rot.as_mut_ptr().add(i), _mm512_fmadd_ps(sc_v, add, cur));
            }
        }
        fwht128_avx512(&mut y_rot);
        let yb = br * 128;
        for i in 0..128 {
            y_out[yb + i] = f16_to_f32(sv[yb + i]) * y_rot[i];
        }
    }
}

/// AVX2+FMA vectorized TFQ5 block GEMV: processes 8 trellis lanes simultaneously per iteration
/// (`4` chunks of 8 lanes = 32 lanes) with `_mm256_i32gather_ps` + `_mm256_fmadd_ps`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn tfq5_gemv_blocks_avx2(
    weights: &[u32],
    scales: &[u16],
    sv: &[u16],
    lut_f32: &[f32],
    x_rot: &[f32],
    r: usize,
    c: usize,
    rate_x2: u32,
    y_out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let nbr = r / TFQ5_BLOCK;
    let nbc = c / TFQ5_BLOCK;
    let tw = (4 * rate_x2) as usize;
    let blk_words = TFQ5_TILES_PER_BLK * tw;
    let ko = (rate_x2 + 1) >> 1;
    let lut_ptr = lut_f32.as_ptr();
    let mul_v = _mm256_set1_epi32(PWV5_MUL_CONST as i32);

    let mut w_cursor = 0usize;
    for br in 0..nbr {
        let mut y_rot = [0.0f32; 128];
        for bc in 0..nbc {
            let sc = f16_to_f32(scales[br * nbc + bc]);
            let blk_w = &weights[w_cursor..w_cursor + blk_words];
            w_cursor += blk_words;
            let xr_base = bc * 128;
            let mut blk_acc = [0.0f32; 128];

            for tc8 in 0..8usize {
                let xt = &x_rot[xr_base + tc8 * 16..xr_base + tc8 * 16 + 16];
                let x_j = [
                    _mm256_setr_ps(xt[0], xt[2], xt[4], xt[6], xt[0], xt[2], xt[4], xt[6]),
                    _mm256_setr_ps(xt[1], xt[3], xt[5], xt[7], xt[1], xt[3], xt[5], xt[7]),
                    _mm256_setr_ps(xt[8], xt[10], xt[12], xt[14], xt[8], xt[10], xt[12], xt[14]),
                    _mm256_setr_ps(xt[9], xt[11], xt[13], xt[15], xt[9], xt[11], xt[13], xt[15]),
                ];

                for tr8 in 0..8usize {
                    let tile_idx = 8 * tc8 + tr8;
                    let tw_slice = &blk_w[tile_idx * tw..(tile_idx + 1) * tw];
                    let acc_base = tr8 * 16;

                    for q8 in 0..4u32 {
                        let lane_base = q8 * 8;
                        let mut bits8 = [0u64; 8];
                        for l in 0..8u32 {
                            bits8[l as usize] = decode_lane_bits64(tw_slice, rate_x2, lane_base + l);
                        }

                        let mut acc_lo = _mm256_setzero_ps();
                        let mut acc_hi = _mm256_setzero_ps();

                        for pair in 0..4u32 {
                            let sh_e = 48 - pair * rate_x2;
                            let sh_o = sh_e - ko;
                            let mut st_e_arr = [0i32; 8];
                            let mut st_o_arr = [0i32; 8];
                            for l in 0..8 {
                                st_e_arr[l] = ((bits8[l] >> sh_e) & 0xFFFF) as i32;
                                st_o_arr[l] = ((bits8[l] >> sh_o) & 0xFFFF) as i32;
                            }
                            let idx_e = _mm256_srli_epi32(
                                _mm256_mullo_epi32(_mm256_loadu_si256(st_e_arr.as_ptr() as *const _), mul_v),
                                PWV5_LUT_SHIFT as i32,
                            );
                            let idx_o = _mm256_srli_epi32(
                                _mm256_mullo_epi32(_mm256_loadu_si256(st_o_arr.as_ptr() as *const _), mul_v),
                                PWV5_LUT_SHIFT as i32,
                            );
                            let w_e = _mm256_i32gather_ps::<4>(lut_ptr, idx_e);
                            let w_o = _mm256_i32gather_ps::<4>(lut_ptr, idx_o);

                            let x_e = x_j[((pair & 1) * 2) as usize];
                            let x_o = x_j[((pair & 1) * 2 + 1) as usize];
                            if pair < 2 {
                                acc_lo = _mm256_fmadd_ps(w_e, x_e, acc_lo);
                                acc_lo = _mm256_fmadd_ps(w_o, x_o, acc_lo);
                            } else {
                                acc_hi = _mm256_fmadd_ps(w_e, x_e, acc_hi);
                                acc_hi = _mm256_fmadd_ps(w_o, x_o, acc_hi);
                            }
                        }

                        let mut lo_buf = [0.0f32; 8];
                        let mut hi_buf = [0.0f32; 8];
                        _mm256_storeu_ps(lo_buf.as_mut_ptr(), acc_lo);
                        _mm256_storeu_ps(hi_buf.as_mut_ptr(), acc_hi);
                        let g_base = (q8 * 2) as usize;
                        for g in 0..2usize {
                            let q = g * 4;
                            blk_acc[acc_base + g_base + g] +=
                                (lo_buf[q] + lo_buf[q + 1]) + (lo_buf[q + 2] + lo_buf[q + 3]);
                            blk_acc[acc_base + 8 + g_base + g] +=
                                (hi_buf[q] + hi_buf[q + 1]) + (hi_buf[q + 2] + hi_buf[q + 3]);
                        }
                    }
                }
            }

            let sc_v = _mm256_set1_ps(sc);
            for i in (0..128).step_by(8) {
                let cur = _mm256_loadu_ps(y_rot.as_ptr().add(i));
                let add = _mm256_loadu_ps(blk_acc.as_ptr().add(i));
                _mm256_storeu_ps(y_rot.as_mut_ptr().add(i), _mm256_fmadd_ps(sc_v, add, cur));
            }
        }
        fwht128_avx2(&mut y_rot);
        let yb = br * 128;
        for i in 0..128 {
            y_out[yb + i] = f16_to_f32(sv[yb + i]) * y_rot[i];
        }
    }
}

// =============================================================================
// Full Cold-Expert Evaluator & Deterministic Ascending-ID Parallel Reduction
// =============================================================================

/// Borrowed view of one `Swiglu3` TFQ5 expert residing in pinned Host DDR5 (`L2HostSlab`).
pub struct ColdSwiglu3Expert<'a> {
    pub expert_id: u32,
    pub weight: f32,
    pub gt_w: &'a [u32],
    pub gt_sc: &'a [u16],
    pub gt_su: &'a [u16],
    pub gt_sv: &'a [u16],
    pub gt_rx2: u32,
    pub up_w: &'a [u32],
    pub up_sc: &'a [u16],
    pub up_su: &'a [u16],
    pub up_sv: &'a [u16],
    pub up_rx2: u32,
    pub dn_w: &'a [u32],
    pub dn_sc: &'a [u16],
    pub dn_su: &'a [u16],
    pub dn_sv: &'a [u16],
    pub dn_rx2: u32,
}

/// Evaluate a single `Swiglu3` cold expert (`gate + up -> act -> down`) on CPU with explicit
/// family-matched activation [`ColdActKind`].
pub fn eval_cold_swiglu3_expert_with_act(
    exp: &ColdSwiglu3Expert<'_>,
    lut_f32: &[f32],
    x: &[f32],
    hidden: usize,
    moe_ni: usize,
    act_kind: ColdActKind,
    act_p0: f32,
    act_p1: f32,
) -> Vec<f32> {
    let g = tfq5_gemv_f32_fast(
        exp.gt_w, exp.gt_sc, exp.gt_su, exp.gt_sv, lut_f32, x, moe_ni, hidden, exp.gt_rx2,
    );
    let u = tfq5_gemv_f32_fast(
        exp.up_w, exp.up_sc, exp.up_su, exp.up_sv, lut_f32, x, moe_ni, hidden, exp.up_rx2,
    );
    let mut z = vec![0.0f32; moe_ni];
    match act_kind {
        ColdActKind::Silu => {
            for i in 0..moe_ni {
                let silu = (g[i] / (1.0 + (-g[i]).exp())) * u[i];
                z[i] = half::bf16::from_f32(silu).to_f32();
            }
        }
        ColdActKind::SituSoftcap => {
            let beta = act_p0;
            let linear_beta = act_p1;
            for i in 0..moe_ni {
                let sg = 1.0f32 / (1.0f32 + (-g[i]).exp());
                let gs = if beta > 0.0 {
                    ((g[i] / beta).tanh() * beta) * sg
                } else {
                    g[i] * sg
                };
                let us = if linear_beta > 0.0 {
                    (u[i] / linear_beta).tanh() * linear_beta
                } else {
                    u[i]
                };
                z[i] = gs * us;
            }
        }
        ColdActKind::SwigluClamp => {
            let lim = act_p0;
            for i in 0..moe_ni {
                let gv = if lim > 0.0 { g[i].min(lim) } else { g[i] };
                let uv = if lim > 0.0 { u[i].clamp(-lim, lim) } else { u[i] };
                let silu = (gv / (1.0 + (-gv).exp())) * uv;
                z[i] = half::bf16::from_f32(silu).to_f32();
            }
        }
    }
    tfq5_gemv_f32_fast(
        exp.dn_w, exp.dn_sc, exp.dn_su, exp.dn_sv, lut_f32, &z, hidden, moe_ni, exp.dn_rx2,
    )
}

/// Evaluate a single `Swiglu3` cold expert (`gate + up -> SiLU * up -> BF16 RNE -> down`) on CPU.
pub fn eval_cold_swiglu3_expert(
    exp: &ColdSwiglu3Expert<'_>,
    lut_f32: &[f32],
    x: &[f32],
    hidden: usize,
    moe_ni: usize,
) -> Vec<f32> {
    eval_cold_swiglu3_expert_with_act(exp, lut_f32, x, hidden, moe_ni, ColdActKind::Silu, 0.0, 0.0)
}

/// Execute a batch of cold `Swiglu3` experts in parallel across up to `max_workers` CPU threads
/// with family-matched activation [`ColdActKind`] and accumulate their weighted outputs in
/// **strictly ascending `expert_id` FP32 order** into `out_accum[0..hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_swiglu3_batch_with_act(
    experts: &[ColdSwiglu3Expert<'_>],
    lut_f32: &[f32],
    x: &[f32],
    hidden: usize,
    moe_ni: usize,
    act_kind: ColdActKind,
    act_p0: f32,
    act_p1: f32,
    max_workers: usize,
    out_accum: &mut [f32],
) -> Result<()> {
    ensure!(out_accum.len() >= hidden, "cold-cpu out_accum too short");
    if experts.is_empty() {
        return Ok(());
    }
    // Sort indices by ascending `expert_id` so reduction order is 100% deterministic regardless
    // of parallel worker completion order.
    let mut order: Vec<usize> = (0..experts.len()).collect();
    order.sort_by_key(|&i| experts[i].expert_id);

    let mut per_expert: Vec<Vec<f32>> = vec![Vec::new(); order.len()];
    let n_thr = max_workers.clamp(1, order.len());
    if n_thr == 1 {
        for (pos, &idx) in order.iter().enumerate() {
            per_expert[pos] = eval_cold_swiglu3_expert_with_act(
                &experts[idx],
                lut_f32,
                x,
                hidden,
                moe_ni,
                act_kind,
                act_p0,
                act_p1,
            );
        }
    } else {
        let chunk = order.len().div_ceil(n_thr);
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (ci, out_chunk) in per_expert.chunks_mut(chunk).enumerate() {
                let lo = ci * chunk;
                let ord_slice = &order[lo..lo + out_chunk.len()];
                handles.push(s.spawn(move || {
                    for (j, &idx) in ord_slice.iter().enumerate() {
                        out_chunk[j] = eval_cold_swiglu3_expert_with_act(
                            &experts[idx],
                            lut_f32,
                            x,
                            hidden,
                            moe_ni,
                            act_kind,
                            act_p0,
                            act_p1,
                        );
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
    }

    // Strict ascending `expert_id` FP32 reduction!
    for (pos, &idx) in order.iter().enumerate() {
        let w = experts[idx].weight;
        let y = &per_expert[pos];
        for h in 0..hidden {
            out_accum[h] += w * y[h];
        }
    }
    Ok(())
}

/// Execute a batch of cold `Swiglu3` experts in parallel across up to `max_workers` CPU threads
/// and accumulate their weighted outputs in **strictly ascending `expert_id` FP32 order** into
/// `out_accum[0..hidden]`. Guarantees 100% deterministic thread-schedule-invariant results!
pub fn eval_cold_swiglu3_batch_deterministic(
    experts: &[ColdSwiglu3Expert<'_>],
    lut_f32: &[f32],
    x: &[f32],
    hidden: usize,
    moe_ni: usize,
    max_workers: usize,
    out_accum: &mut [f32],
) -> Result<()> {
    eval_cold_swiglu3_batch_with_act(
        experts,
        lut_f32,
        x,
        hidden,
        moe_ni,
        ColdActKind::Silu,
        0.0,
        0.0,
        max_workers,
        out_accum,
    )
}

/// Descriptor for one L2-DDR5-resident cold expert dispatched to [`CpuColdWorker`].
pub struct CpuColdExpertTask {
    pub local_eid: u32,
    /// Raw pointer to the start of the aligned expert buffer inside pinned `L2HostSlab`.
    /// Lifetime invariant: either `FullLayers` (immutable for manager lifetime) or a pinned
    /// `CacheSlots` slot whose index is listed in `CpuColdJob::l2_pins` and unpinned only after
    /// `CpuColdWorker` completes the job.
    pub buf_ptr: *const u8,
    pub ext: ExpertExtent,
}

unsafe impl Send for CpuColdExpertTask {}

/// Asynchronous cold-expert evaluation job dispatched from `DoorbellWorker` to `CpuColdWorker`
/// so CPU AVX-512 GEMVs overlap concurrently with GPU L1-hot MoE + PCIe H2D transfers.
pub struct CpuColdJob {
    pub req_seq: u64,
    pub layer_id: usize,
    pub tasks: Vec<CpuColdExpertTask>,
    /// Optional `L2HostSlab::CacheSlots` slot indices pinned by `DoorbellWorker` for this job.
    pub l2_pins: Vec<usize>,
}

/// Telemetry counters updated atomically by [`CpuColdWorker`].
#[derive(Default)]
pub struct CpuColdCounters {
    pub calls: AtomicU64,
    pub experts: AtomicU64,
    pub total_ns: AtomicU64,
}

/// Persistent host worker thread executing discrete DDR5 cold experts in parallel across
/// `policy.workers` CPU threads and publishing [`CpuColdBuf::cpu_done_seq`] on completion.
pub struct CpuColdWorker {
    tx: Option<mpsc::SyncSender<CpuColdJob>>,
    thr: Option<JoinHandle<()>>,
}

impl CpuColdWorker {
    pub fn spawn(
        cpu_buf: Arc<MappedCpuColdBuf>,
        extents: Arc<Tfp5ExpertExtentTable>,
        l2_slab: Arc<Mutex<L2HostSlab>>,
        lut_f32: Arc<Vec<f32>>,
        workers: usize,
        counters: Arc<CpuColdCounters>,
    ) -> Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<CpuColdJob>(2);
        let thr = std::thread::Builder::new()
            .name("moe-tier-cpu".into())
            .spawn(move || {
                let pool = ColdThreadPool::new(workers.saturating_sub(1));
                while let Ok(job) = rx.recv() {
                    let t0 = Instant::now();
                    let n_exp = job.tasks.len() as u64;
                    let ok = run_cpu_cold_job(
                        &cpu_buf,
                        &extents,
                        &lut_f32,
                        &pool,
                        &job,
                    );
                    if !job.l2_pins.is_empty() {
                        let mut l2 = l2_slab.lock().unwrap();
                        if let L2HostSlab::CacheSlots { cache, .. } = &mut *l2 {
                            cache.unpin_batch(&job.l2_pins);
                        }
                    }
                    if let Err(e) = ok {
                        eprintln!(
                            "[moe-tier] FATAL: cpu-cold L{} seq={} failed: {e:#}",
                            job.layer_id, job.req_seq
                        );
                        cpu_buf.host_ref().cpu_abort.store(1, Ordering::Release);
                    }
                    cpu_buf
                        .host_ref()
                        .cpu_done_seq
                        .store(job.req_seq, Ordering::Release);
                    counters.calls.fetch_add(1, Ordering::Relaxed);
                    counters.experts.fetch_add(n_exp, Ordering::Relaxed);
                    counters
                        .total_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            })?;
        Ok(Self {
            tx: Some(tx),
            thr: Some(thr),
        })
    }

    #[inline]
    pub fn submit(&self, job: CpuColdJob) -> Result<()> {
        self.tx
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("CpuColdWorker channel closed"))?
            .send(job)
            .map_err(|_| anyhow::anyhow!("CpuColdWorker thread exited unexpectedly"))
    }
}

impl Drop for CpuColdWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.thr.take() {
            let _ = h.join();
        }
    }
}

struct ColdPoolState {
    fn_fat: [AtomicUsize; 2],
    n_items: AtomicUsize,
    next_idx: AtomicUsize,
    active_helpers: AtomicUsize,
    done_cnt: AtomicUsize,
    gen: AtomicU64,
    stop: std::sync::atomic::AtomicBool,
    wake_mu: Mutex<u64>,
    wake_cv: std::sync::Condvar,
}

/// Persistent pre-spawned worker pool for `CpuColdWorker` (`0` `pthread_create`/`join` syscalls per
/// MoE layer; workers spin briefly for `< 1 us` wakeup across consecutive layers and park on
/// `Condvar` when idle so idle CPU usage is `0.0%`).
struct ColdThreadPool {
    state: Arc<ColdPoolState>,
    handles: Vec<JoinHandle<()>>,
}

impl ColdThreadPool {
    fn new(n_helpers: usize) -> Self {
        let state = Arc::new(ColdPoolState {
            fn_fat: [AtomicUsize::new(0), AtomicUsize::new(0)],
            n_items: AtomicUsize::new(0),
            next_idx: AtomicUsize::new(0),
            active_helpers: AtomicUsize::new(0),
            done_cnt: AtomicUsize::new(0),
            gen: AtomicU64::new(0),
            stop: std::sync::atomic::AtomicBool::new(false),
            wake_mu: Mutex::new(0),
            wake_cv: std::sync::Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n_helpers);
        for wi in 0..n_helpers {
            let st = Arc::clone(&state);
            if let Ok(h) = std::thread::Builder::new()
                .name(format!("moe-cpu-w{wi}"))
                .spawn(move || {
                    let mut my_gen = 0u64;
                    loop {
                        let mut spun = 0u32;
                        loop {
                            if st.stop.load(Ordering::Acquire) {
                                return;
                            }
                            let g = st.gen.load(Ordering::Acquire);
                            if g > my_gen {
                                my_gen = g;
                                break;
                            }
                            if spun < 4000 {
                                spun += 1;
                                std::hint::spin_loop();
                            } else {
                                let mut guard = st.wake_mu.lock().unwrap();
                                while !st.stop.load(Ordering::Acquire)
                                    && st.gen.load(Ordering::Acquire) <= my_gen
                                {
                                    guard = st.wake_cv.wait(guard).unwrap();
                                }
                            }
                        }
                        if wi >= st.active_helpers.load(Ordering::Relaxed) {
                            continue;
                        }
                        let n = st.n_items.load(Ordering::Relaxed);
                        let raw: [usize; 2] = [
                            st.fn_fat[0].load(Ordering::Relaxed),
                            st.fn_fat[1].load(Ordering::Relaxed),
                        ];
                        let f: &(dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(raw) };
                        loop {
                            let idx = st.next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= n {
                                break;
                            }
                            f(idx);
                        }
                        st.done_cnt.fetch_add(1, Ordering::AcqRel);
                    }
                })
            {
                handles.push(h);
            }
        }
        Self { state, handles }
    }

    fn execute<F>(&self, n_items: usize, body: F)
    where
        F: Fn(usize) + Sync,
    {
        if n_items == 0 {
            return;
        }
        if n_items == 1 || self.handles.is_empty() {
            for i in 0..n_items {
                body(i);
            }
            return;
        }
        let helpers = self.handles.len().min(n_items - 1);
        let dyn_ref: &(dyn Fn(usize) + Sync) = &body;
        let raw: [usize; 2] = unsafe { std::mem::transmute(dyn_ref) };
        let st = &self.state;
        st.fn_fat[0].store(raw[0], Ordering::Relaxed);
        st.fn_fat[1].store(raw[1], Ordering::Relaxed);
        st.n_items.store(n_items, Ordering::Relaxed);
        st.next_idx.store(0, Ordering::Relaxed);
        st.done_cnt.store(0, Ordering::Relaxed);
        st.active_helpers.store(helpers, Ordering::Relaxed);
        let next_gen = st.gen.load(Ordering::Relaxed) + 1;
        {
            let mut g = st.wake_mu.lock().unwrap();
            *g = next_gen;
            st.gen.store(next_gen, Ordering::Release);
        }
        st.wake_cv.notify_all();

        loop {
            let idx = st.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= n_items {
                break;
            }
            body(idx);
        }
        while st.done_cnt.load(Ordering::Acquire) < helpers {
            std::hint::spin_loop();
        }
    }
}

impl Drop for ColdThreadPool {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::Release);
        if let Ok(mut g) = self.state.wake_mu.lock() {
            *g = g.wrapping_add(1);
        }
        self.state.wake_cv.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

struct SyncSlot<T>(std::cell::UnsafeCell<T>);
unsafe impl<T: Send> Sync for SyncSlot<T> {}

fn run_cpu_cold_job(
    cpu_buf: &MappedCpuColdBuf,
    extents: &Tfp5ExpertExtentTable,
    lut_f32: &[f32],
    pool: &ColdThreadPool,
    job: &CpuColdJob,
) -> Result<()> {
    let hdr = cpu_buf.host_ref();
    let m = (hdr.m_tokens as usize).min(CPU_COLD_MAX_TOKENS);
    let hidden = (hdr.hidden as usize).min(CPU_COLD_MAX_HIDDEN);
    let top_k = (hdr.top_k as usize).min(CPU_COLD_MAX_TOPK);
    let e0 = hdr.e0;
    let x_dtype = hdr.x_dtype;
    let act_kind = ColdActKind::from_u32(hdr.act_kind);
    let act_p0 = hdr.act_p0;
    let act_p1 = hdr.act_p1;

    ensure!(
        job.layer_id < extents.layers.len(),
        "cpu_cold layer_id {} out of range",
        job.layer_id
    );
    let layer = &extents.layers[job.layer_id];
    if m == 0 || hidden == 0 || job.tasks.is_empty() {
        return Ok(());
    }

    // Decode `x_raw` into FP32 vectors per token (`0 = f32`, `1 = packed bf16`).
    let mut xs: Vec<Vec<f32>> = Vec::with_capacity(m);
    for t in 0..m {
        let mut xv = vec![0.0f32; hidden];
        if x_dtype == 0 {
            let base = t * hidden;
            for i in 0..hidden {
                xv[i] = f32::from_bits(hdr.x_raw[base + i]);
            }
        } else {
            let base_u32 = (t * hidden) / 2;
            for i in 0..(hidden / 2) {
                let packed = hdr.x_raw[base_u32 + i];
                let lo = half::bf16::from_bits((packed & 0xFFFF) as u16).to_f32();
                let hi = half::bf16::from_bits((packed >> 16) as u16).to_f32();
                xv[2 * i] = lo;
                xv[2 * i + 1] = hi;
            }
            if (hidden & 1) != 0 {
                let packed = hdr.x_raw[base_u32 + hidden / 2];
                xv[hidden - 1] = half::bf16::from_bits((packed & 0xFFFF) as u16).to_f32();
            }
        }
        xs.push(xv);
    }

    // Flatten ALL `(token_t, ColdSwiglu3Expert)` tasks across `t in 0..m` into ONE parallel worker
    // wave sorted by `(t, expert_id)` so all `workers` threads saturate simultaneously during
    // `M = 2..16` verify while preserving 100% deterministic ascending-`expert_id` FP32 reduction!
    let mut ys: Vec<Vec<f32>> = vec![vec![0.0f32; hidden]; m];
    let mut flat: Vec<(usize, usize, ColdSwiglu3Expert<'_>)> = Vec::new();
    for t in 0..m {
        for k in 0..top_k {
            let p = t * top_k + k;
            let gid = hdr.top_ids[p];
            if gid < e0 {
                continue;
            }
            let local_e = (gid - e0) as u32;
            let Some(task) = job.tasks.iter().find(|tk| tk.local_eid == local_e) else {
                continue;
            };
            let wt = hdr.top_wts[p];
            let m0 = task.ext.mats[0];
            let m1 = task.ext.mats[1];
            let m2 = task.ext.mats[2];
            let h_m = m0.c as usize;
            let ni_m = m0.r as usize;
            if h_m != hidden || ni_m == 0 {
                continue;
            }
            let b_h = (hidden / TFQ5_BLOCK).max(1);
            let b_ni = (ni_m / TFQ5_BLOCK).max(1);
            let sc_len = b_h * b_ni;
            let gt_w = unsafe {
                std::slice::from_raw_parts(
                    task.buf_ptr.add(m0.buf_byte_off as usize) as *const u32,
                    m0.word_count as usize,
                )
            };
            let up_w = unsafe {
                std::slice::from_raw_parts(
                    task.buf_ptr.add(m1.buf_byte_off as usize) as *const u32,
                    m1.word_count as usize,
                )
            };
            let dn_w = unsafe {
                std::slice::from_raw_parts(
                    task.buf_ptr.add(m2.buf_byte_off as usize) as *const u32,
                    m2.word_count as usize,
                )
            };
            flat.push((
                t,
                ni_m,
                ColdSwiglu3Expert {
                    expert_id: local_e,
                    weight: wt,
                    gt_w,
                    gt_sc: &layer.scales[m0.sc_off as usize..m0.sc_off as usize + sc_len],
                    gt_su: &layer.su_sv[m0.su_off as usize..m0.su_off as usize + hidden],
                    gt_sv: &layer.su_sv[m0.sv_off as usize..m0.sv_off as usize + ni_m],
                    gt_rx2: m0.rate_x2 as u32,
                    up_w,
                    up_sc: &layer.scales[m1.sc_off as usize..m1.sc_off as usize + sc_len],
                    up_su: &layer.su_sv[m1.su_off as usize..m1.su_off as usize + hidden],
                    up_sv: &layer.su_sv[m1.sv_off as usize..m1.sv_off as usize + ni_m],
                    up_rx2: m1.rate_x2 as u32,
                    dn_w,
                    dn_sc: &layer.scales[m2.sc_off as usize..m2.sc_off as usize + sc_len],
                    dn_su: &layer.su_sv[m2.su_off as usize..m2.su_off as usize + ni_m],
                    dn_sv: &layer.su_sv[m2.sv_off as usize..m2.sv_off as usize + hidden],
                    dn_rx2: m2.rate_x2 as u32,
                },
            ));
        }
    }

    if !flat.is_empty() {
        flat.sort_by_key(|(t, _, exp)| (*t, exp.expert_id));
        let slots: Vec<SyncSlot<Vec<f32>>> = (0..flat.len())
            .map(|_| SyncSlot(std::cell::UnsafeCell::new(Vec::new())))
            .collect();
        let xs_ref = &xs;
        let flat_ref = &flat;
        let slots_ref = &slots;
        pool.execute(flat.len(), |idx| {
            let (t, ni_m, ref exp) = flat_ref[idx];
            let v = eval_cold_swiglu3_expert_with_act(
                exp, lut_f32, &xs_ref[t], hidden, ni_m, act_kind, act_p0, act_p1,
            );
            unsafe {
                *slots_ref[idx].0.get() = v;
            }
        });

        for ((t, _, exp), slot) in flat.iter().zip(slots.iter()) {
            let y = unsafe { &*slot.0.get() };
            let w = exp.weight;
            let dst = &mut ys[*t];
            for h in 0..hidden {
                dst[h] += w * y[h];
            }
        }
    }

    // Write FP32 partial outputs into mapped `y_f32` BEFORE releasing `cpu_done_seq`.
    unsafe {
        let out_m = cpu_buf.host_mut();
        for t in 0..m {
            let base = t * hidden;
            out_m.y_f32[base..base + hidden].copy_from_slice(&ys[t]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tfq5::tfq5_gemv_f32;

    #[inline]
    fn f32_to_f16(v: f32) -> u16 {
        half::f16::from_f32(v).to_bits()
    }

    fn make_lut() -> Vec<f32> {
        (0..2048usize)
            .map(|i| ((i as f32 / 2048.0) - 0.5) * 3.0)
            .collect()
    }

    #[test]
    fn hard_uma_guard_always_disables_cpu_cold_coexec() {
        for mode in [
            ColdExpertCpuMode::Auto,
            ColdExpertCpuMode::On,
            ColdExpertCpuMode::Off,
        ] {
            let pol = ColdExpertCpuPolicy::resolve(mode, true, TierTopology::UmaSingleCopy);
            assert!(!pol.enabled, "UMA MUST hard-disable cold CPU co-exec for {mode:?}");
            assert_eq!(pol.disabled_reason, "uma-hard-off");
            assert_eq!(pol.workers, 0);
        }
    }

    #[test]
    fn discrete_l2_policy_and_cost_model_split_work_cleanly() {
        let pol = ColdExpertCpuPolicy::resolve(
            ColdExpertCpuMode::On,
            false,
            TierTopology::DiscreteFullL2,
        );
        assert!(pol.enabled);
        assert!(pol.workers >= 1);

        // 8 cold L2 misses at m=1 on PCIe Gen4 (24 GB/s) vs AVX-512 DDR5 (48 GB/s) -> splits cleanly!
        let sp = plan_cold_cpu_split(8, 1, 24.0, 48.0, pol);
        assert!(sp.cpu_coexec_count >= 1 && sp.cpu_coexec_count <= 4);
        assert_eq!(sp.gpu_h2d_count + sp.cpu_coexec_count, 8);

        // High token multiplicity (m >= 3) stays 100% on GPU (compute-bound on CPU)!
        let sp_wide = plan_cold_cpu_split(8, 4, 24.0, 48.0, pol);
        assert_eq!(sp_wide.cpu_coexec_count, 0);
        assert_eq!(sp_wide.gpu_h2d_count, 8);
    }

    #[test]
    fn fast_tfq5_gemv_matches_reference_within_1e5_all_rates() {
        let lut = make_lut();
        let (r, c) = (256usize, 256usize);
        let nbr = r / TFQ5_BLOCK;
        let nbc = c / TFQ5_BLOCK;
        let scales: Vec<u16> = (0..nbr * nbc)
            .map(|i| f32_to_f16(0.05 + 0.02 * (i as f32)))
            .collect();
        let su: Vec<u16> = (0..c)
            .map(|i| f32_to_f16(if i % 2 == 0 { 1.0 } else { -1.0 }))
            .collect();
        let sv: Vec<u16> = (0..r)
            .map(|i| f32_to_f16(if i % 3 == 0 { -1.0 } else { 1.0 }))
            .collect();
        let x: Vec<f32> = (0..c).map(|i| ((i as f32 * 0.137).sin()) * 0.5).collect();

        for rx2 in 3u32..=8u32 {
            let n_words = nbr * nbc * TFQ5_TILES_PER_BLK * (4 * rx2 as usize);
            let weights: Vec<u32> = (0..n_words)
                .map(|i| (i as u32).wrapping_mul(0x9E37_79B1).wrapping_add(rx2 * 17))
                .collect();
            let y_ref = tfq5_gemv_f32(&weights, &scales, &su, &sv, &lut, &x, r, c, rx2);
            let y_fast = tfq5_gemv_f32_fast(&weights, &scales, &su, &sv, &lut, &x, r, c, rx2);
            let mut max_diff = 0.0f32;
            for i in 0..r {
                max_diff = max_diff.max((y_ref[i] - y_fast[i]).abs());
            }
            assert!(
                max_diff < 1e-5,
                "rx2={rx2}: fast TFQ5 GEMV max abs diff {max_diff} >= 1e-5"
            );
        }
    }

    #[test]
    fn deterministic_ascending_expert_id_reduction_matches_single_thread_bit_exact() {
        let lut = make_lut();
        let (h, ni, rx2) = (128usize, 128usize, 4u32);
        let nw = TFQ5_TILES_PER_BLK * (4 * rx2 as usize);
        let w_a: Vec<u32> = (0..nw).map(|i| (i as u32).wrapping_mul(0x45d9f3b) ^ 0x1111).collect();
        let w_b: Vec<u32> = (0..nw).map(|i| (i as u32).wrapping_mul(0x27d4eb2d) ^ 0x2222).collect();
        let w_c: Vec<u32> = (0..nw).map(|i| (i as u32).wrapping_mul(0x165667b1) ^ 0x3333).collect();
        let sc = vec![f32_to_f16(0.08)];
        let s1 = vec![f32_to_f16(1.0); h];
        let x: Vec<f32> = (0..h).map(|i| (i as f32 * 0.07).cos()).collect();

        let mk = |eid, wt, w: &'static [u32]| ColdSwiglu3Expert {
            expert_id: eid, weight: wt,
            gt_w: w, gt_sc: &[], gt_su: &[], gt_sv: &[], gt_rx2: rx2,
            up_w: w, up_sc: &[], up_su: &[], up_sv: &[], up_rx2: rx2,
            dn_w: w, dn_sc: &[], dn_su: &[], dn_sv: &[], dn_rx2: rx2,
        };
        let _ = mk;
        let e0 = ColdSwiglu3Expert {
            expert_id: 9, weight: 0.45,
            gt_w: &w_a, gt_sc: &sc, gt_su: &s1, gt_sv: &s1, gt_rx2: rx2,
            up_w: &w_b, up_sc: &sc, up_su: &s1, up_sv: &s1, up_rx2: rx2,
            dn_w: &w_c, dn_sc: &sc, dn_su: &s1, dn_sv: &s1, dn_rx2: rx2,
        };
        let e1 = ColdSwiglu3Expert {
            expert_id: 2, weight: 0.35,
            gt_w: &w_b, gt_sc: &sc, gt_su: &s1, gt_sv: &s1, gt_rx2: rx2,
            up_w: &w_c, up_sc: &sc, up_su: &s1, up_sv: &s1, up_rx2: rx2,
            dn_w: &w_a, dn_sc: &sc, dn_su: &s1, dn_sv: &s1, dn_rx2: rx2,
        };
        let e2 = ColdSwiglu3Expert {
            expert_id: 5, weight: 0.20,
            gt_w: &w_c, gt_sc: &sc, gt_su: &s1, gt_sv: &s1, gt_rx2: rx2,
            up_w: &w_a, up_sc: &sc, up_su: &s1, up_sv: &s1, up_rx2: rx2,
            dn_w: &w_b, dn_sc: &sc, dn_su: &s1, dn_sv: &s1, dn_rx2: rx2,
        };
        // Feed unsorted order [9, 2, 5] across 1 thread vs 3 threads — outputs MUST be bit-identical!
        let batch = [e0, e1, e2];
        let mut out_1 = vec![0.0f32; h];
        let mut out_3 = vec![0.0f32; h];
        eval_cold_swiglu3_batch_deterministic(&batch, &lut, &x, h, ni, 1, &mut out_1).unwrap();
        eval_cold_swiglu3_batch_deterministic(&batch, &lut, &x, h, ni, 3, &mut out_3).unwrap();
        assert_eq!(out_1, out_3, "parallel cold-expert reduction must be bit-identical to serial");

        // Also validate Inkling-2 SituSoftcap & DeepSeek-V4.1 SwigluClamp deterministic parallel parity!
        let mut out_situ_1 = vec![0.0f32; h];
        let mut out_situ_3 = vec![0.0f32; h];
        eval_cold_swiglu3_batch_with_act(&batch, &lut, &x, h, ni, ColdActKind::SituSoftcap, 8.0, 16.0, 1, &mut out_situ_1).unwrap();
        eval_cold_swiglu3_batch_with_act(&batch, &lut, &x, h, ni, ColdActKind::SituSoftcap, 8.0, 16.0, 3, &mut out_situ_3).unwrap();
        assert_eq!(out_situ_1, out_situ_3);

        let mut out_clamp_1 = vec![0.0f32; h];
        let mut out_clamp_3 = vec![0.0f32; h];
        eval_cold_swiglu3_batch_with_act(&batch, &lut, &x, h, ni, ColdActKind::SwigluClamp, 7.0, 0.0, 1, &mut out_clamp_1).unwrap();
        eval_cold_swiglu3_batch_with_act(&batch, &lut, &x, h, ni, ColdActKind::SwigluClamp, 7.0, 0.0, 3, &mut out_clamp_3).unwrap();
        assert_eq!(out_clamp_1, out_clamp_3);
    }

    #[test]
    fn cpu_cold_buf_abi_layout_matches_cuda_header() {
        assert_eq!(CPU_COLD_MAX_TOKENS, 16);
        assert_eq!(CPU_COLD_MAX_PAIRS, 256);
        assert_eq!(std::mem::align_of::<CpuColdBuf>(), 64);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, x_dtype), 0);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, m_tokens), 4);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, hidden), 8);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, top_k), 12);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, e0), 16);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, e1), 20);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, act_kind), 24);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, act_p0), 32);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, act_p1), 36);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, cpu_done_seq), 64);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, cpu_n_skip), 72);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, cpu_abort), 76);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, top_ids), 128);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, top_wts), 1152);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, cpu_skip_eids), 2176);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, x_raw), 3200);
        assert_eq!(std::mem::offset_of!(CpuColdBuf, y_f32), 527488);
    }

    #[test]
    fn split_uva_auto_policy_stays_zero_doorbell_unless_explicit_on() {
        // Explicit `On` works on `DiscreteSplitUva`:
        let pol_on = ColdExpertCpuPolicy::resolve_with_hw(
            ColdExpertCpuMode::On,
            false,
            TierTopology::DiscreteSplitUva,
            6.8,
            0.48,
        );
        assert!(pol_on.enabled);

        // `Auto` keeps `DiscreteSplitUva` 100% zero-doorbell GPU Tensor-Core (preserving 0-ULP
        // Greedy `T=0` bit-identity across dynamic Zone-2 `AsyncExpertPager` promotions):
        for pcie in [6.8, 13.8, 55.0] {
            let pol_auto = ColdExpertCpuPolicy::resolve_with_hw(
                ColdExpertCpuMode::Auto,
                false,
                TierTopology::DiscreteSplitUva,
                pcie,
                0.48,
            );
            assert!(!pol_auto.enabled);
            assert_eq!(pol_auto.disabled_reason, "split-uva-zero-doorbell");
        }

        // `Auto` engages cleanly on doorbell topologies (`DiscreteFullL2` / `DiscreteTieredL2L3`):
        let pol_l2 = ColdExpertCpuPolicy::resolve_with_hw(
            ColdExpertCpuMode::Auto,
            false,
            TierTopology::DiscreteFullL2,
            6.8,
            0.48,
        );
        if !matches!(pol_l2.isa, CpuSimdIsa::Scalar) {
            assert!(pol_l2.enabled);
        }

        // Extended split planner balances single-token + multi-token cold misses cleanly:
        let sp = plan_cold_cpu_split_ex(12, 6, 1, 6.8, 30.4, pol_on, true);
        assert!(sp.cpu_coexec_count >= 8 && sp.cpu_coexec_count <= 12);
        assert_eq!(sp.cpu_coexec_count + sp.gpu_h2d_count, 18);
    }

    #[test]
    fn mapped_cpu_cold_worker_roundtrip_matches_reference_all_activations() {
        use crate::tier_io::tfp5_stream::{
            ExpertMatrixLayout, ExpertMatrixSlice, LayerExtentTable,
        };
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        let lut = Arc::new(make_lut());
        let (h, ni, rx2) = (128usize, 128usize, 4u32);
        let nw = TFQ5_TILES_PER_BLK * (4 * rx2 as usize);
        let mat_bytes = nw * 4;
        let aligned_len = ((3 * mat_bytes) + 4095) & !4095;
        let mut raw_buf = vec![0u8; aligned_len];
        let mut fill_mat = |off: usize, salt: u32| -> Vec<u32> {
            let v: Vec<u32> = (0..nw)
                .map(|i| (i as u32).wrapping_mul(0x9E37_79B1) ^ salt)
                .collect();
            for (i, &w) in v.iter().enumerate() {
                raw_buf[off + 4 * i..off + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
            }
            v
        };
        let w_gt = fill_mat(0, 0x1111_0001);
        let w_up = fill_mat(mat_bytes, 0x2222_0002);
        let w_dn = fill_mat(2 * mat_bytes, 0x3333_0003);

        let scales = vec![f32_to_f16(0.07)];
        let su_sv = vec![f32_to_f16(1.0); h];
        let mk_slice = |off: usize| ExpertMatrixSlice {
            buf_byte_off: off as u32,
            byte_len: mat_bytes as u32,
            word_count: nw as u32,
            r: ni as u32,
            c: h as u32,
            rate_x2: rx2 as u8,
            sc_off: 0,
            su_off: 0,
            sv_off: 0,
            weight_xxh64: 0,
            skip_xxh64: false,
        };
        let ext = ExpertExtent {
            file_idx: 0,
            dev_id: 0,
            aligned_off: 0,
            aligned_len: aligned_len as u32,
            intra_pad: 0,
            payload_bytes: (3 * mat_bytes) as u32,
            n_mats: 3,
            mats: [mk_slice(0), mk_slice(mat_bytes), mk_slice(2 * mat_bytes)],
        };
        let extents = Arc::new(Tfp5ExpertExtentTable {
            layers: vec![LayerExtentTable {
                layer_idx: 0,
                path: std::path::PathBuf::new(),
                file_idx: 0,
                dev_id: 0,
                file_bytes: aligned_len as u64,
                layout: ExpertMatrixLayout::Swiglu3,
                num_experts: 4,
                ep_e0: 0,
                total_file_experts: 4,
                scales: scales.clone(),
                su_sv: su_sv.clone(),
                experts: vec![ext; 4],
                max_aligned_len: aligned_len,
            }],
            files: Vec::new(),
            max_expert_aligned_bytes: aligned_len,
            total_pinned_meta_bytes: 0,
            total_disk_bytes: aligned_len as u64,
            device_distribution: std::collections::BTreeMap::new(),
        });

        let cbuf = Arc::new(MappedCpuColdBuf::alloc(&dev).unwrap());
        let l2 = Arc::new(Mutex::new(L2HostSlab::Disabled));
        let counters = Arc::new(CpuColdCounters::default());
        let worker = CpuColdWorker::spawn(
            Arc::clone(&cbuf),
            Arc::clone(&extents),
            l2,
            Arc::clone(&lut),
            2,
            Arc::clone(&counters),
        )
        .unwrap();

        let x_f32: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();
        let x_bf16_f32: Vec<f32> = x_f32
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect();
        let ref_exp = ColdSwiglu3Expert {
            expert_id: 2,
            weight: 0.65,
            gt_w: &w_gt,
            gt_sc: &scales,
            gt_su: &su_sv,
            gt_sv: &su_sv,
            gt_rx2: rx2,
            up_w: &w_up,
            up_sc: &scales,
            up_su: &su_sv,
            up_sv: &su_sv,
            up_rx2: rx2,
            dn_w: &w_dn,
            dn_sc: &scales,
            dn_su: &su_sv,
            dn_sv: &su_sv,
            dn_rx2: rx2,
        };

        for &(seq, (x_dtype, act, p0, p1)) in [
            (1u64, (1u32, ColdActKind::Silu, 0.0f32, 0.0f32)),
            (2u64, (0u32, ColdActKind::SituSoftcap, 8.0f32, 16.0f32)),
            (3u64, (1u32, ColdActKind::SwigluClamp, 7.0f32, 0.0f32)),
        ]
        .iter()
        {
            unsafe {
                let m = cbuf.host_mut();
                m.x_dtype = x_dtype;
                m.m_tokens = 1;
                m.hidden = h as u32;
                m.top_k = 2;
                m.e0 = 0;
                m.e1 = 4;
                m.act_kind = act as u32;
                m.act_p0 = p0;
                m.act_p1 = p1;
                m.top_ids[0] = 2;
                m.top_ids[1] = 0;
                m.top_wts[0] = 0.65;
                m.top_wts[1] = 0.35;
                if x_dtype == 0 {
                    for i in 0..h {
                        m.x_raw[i] = x_f32[i].to_bits();
                    }
                } else {
                    for i in 0..(h / 2) {
                        let lo = half::bf16::from_f32(x_f32[2 * i]).to_bits() as u32;
                        let hi = half::bf16::from_f32(x_f32[2 * i + 1]).to_bits() as u32;
                        m.x_raw[i] = lo | (hi << 16);
                    }
                }
            }
            worker
                .submit(CpuColdJob {
                    req_seq: seq,
                    layer_id: 0,
                    tasks: vec![CpuColdExpertTask {
                        local_eid: 2,
                        buf_ptr: raw_buf.as_ptr(),
                        ext,
                    }],
                    l2_pins: Vec::new(),
                })
                .unwrap();
            while cbuf.host_ref().cpu_done_seq.load(Ordering::Acquire) < seq {
                std::thread::yield_now();
            }
            assert_eq!(cbuf.host_ref().cpu_abort.load(Ordering::Acquire), 0);
            let x_ref = if x_dtype == 0 { &x_f32 } else { &x_bf16_f32 };
            let mut y_ref = vec![0.0f32; h];
            eval_cold_swiglu3_batch_with_act(
                &[ColdSwiglu3Expert {
                    expert_id: ref_exp.expert_id,
                    weight: ref_exp.weight,
                    gt_w: ref_exp.gt_w,
                    gt_sc: ref_exp.gt_sc,
                    gt_su: ref_exp.gt_su,
                    gt_sv: ref_exp.gt_sv,
                    gt_rx2: ref_exp.gt_rx2,
                    up_w: ref_exp.up_w,
                    up_sc: ref_exp.up_sc,
                    up_su: ref_exp.up_su,
                    up_sv: ref_exp.up_sv,
                    up_rx2: ref_exp.up_rx2,
                    dn_w: ref_exp.dn_w,
                    dn_sc: ref_exp.dn_sc,
                    dn_su: ref_exp.dn_su,
                    dn_sv: ref_exp.dn_sv,
                    dn_rx2: ref_exp.dn_rx2,
                }],
                &lut,
                x_ref,
                h,
                ni,
                act,
                p0,
                p1,
                1,
                &mut y_ref,
            )
            .unwrap();
            let got = &cbuf.host_ref().y_f32[..h];
            assert_eq!(got, &y_ref[..], "seq={seq} act={act:?} mismatch");
        }
        assert_eq!(counters.calls.load(Ordering::Relaxed), 3);
        assert_eq!(counters.experts.load(Ordering::Relaxed), 3);
    }
}

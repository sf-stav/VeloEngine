//! Mapped Host-Device Doorbell (`TierDoorbell`) and lock-free host paging worker thread.
//!
//! Zero-rewrite CUDA graph contract:
//! - **Fire-and-Forget Lookahead Prefetch (Cacheline 2):** Before each tiered MoE layer's attention
//!   sub-layer, the GPU runs `tfq5_tier_prefetch_b` (or family equivalent) which writes predicted
//!   expert IDs into `db.prefetch_experts[0..n_prefetch]` and publishes `prefetch_seq` with
//!   `st.release.sys.global.u64` — returning immediately (~1 us, zero spin).
//! - **Exact On-Demand Doorbell (Cachelines 0 & 1):** Immediately after the tile planner, the GPU
//!   runs `tfq5_tier_doorbell_b` (1 block x 256 threads) inside the captured decode/verify CUDA
//!   graph, writing real routed experts to `req_experts[0..n_req]` and spinning on `ack_seq`.
//! - **0-ULP `gpu_synced_slot` Invariant:** Async prefetch loads weights into L1 VRAM without
//!   modifying GPU `*_word_offs[e]`. `DoorbellWorker` tracks `gpu_synced_slot[key]`; whenever a real
//!   doorbell hits `(layer, e)` in L1 slot `S` and `gpu_synced_slot[key] != S`, it emits the exact
//!   offset patch `(e, S_gt, S_up, S_dn)` and sets `gpu_synced_slot[key] = S`. On subsequent resident
//!   hits (`gpu_synced_slot[key] == S`), 0 patches are emitted (~1–2 us fast path).
//! - **Non-Blocking Prefetch Overlap & Zero-Penalty False Positives:** On L3 NVMe, prefetches stream
//!   into a dedicated `pf_bounce_pool` and only allocate an L1 slot once NVMe completes (via lock-free
//!   `try_wait()`), overlapping both NVMe and PCIe H2D with attention. If `req_seq` arrives early:
//!   - In-flight prefetches matching `req_experts` are **joined** (hiding partial latency, zero duplicate read).
//!   - False-positive in-flight prefetches occupy **0 L1 slots** and are reaped lazily after `ack_seq`!

use super::cpu_cold::{
    plan_cold_cpu_split_ex, ColdExpertCpuPolicy, CpuColdCounters, CpuColdExpertTask, CpuColdJob,
    CpuColdWorker, MappedCpuColdBuf, CPU_COLD_MAX_PAIRS, CPU_COLD_MAX_TOKENS, CPU_COLD_MAX_TOPK,
    TIER_LAYER_FLAG_CPU_COLD,
};
use super::pager::MappedPagedMissRing;
use super::s3fifo::{CacheLookup, ExpertKey, S3FifoCache, S3FifoStats};
use super::slab::{H2dStream, L1VramSlab, L2HostSlab, PinnedHostBuf};
use crate::tfq5::xxh64;
use crate::tier_io::qos::{BulkReadHandle, DualQosEngine};
use crate::tier_io::tfp5_stream::{ExpertExtent, ExpertMatrixLayout, Tfp5ExpertExtentTable};
use anyhow::{ensure, Result};
use cudarc::driver::{sys as cu, CudaDevice};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Maximum unique local experts handled per layer doorbell or prefetch call (must match
/// `TFQ5_TIER_MAX_EXPERTS` in `16_moe_tfq5.cuh`, `68_experts_tfq5.cuh`, `35_tfq5_moe.cuh`).
pub const MAX_DOORBELL_EXPERTS: usize = 1024;

/// Number of pinned host bounce buffers for real on-demand L3 NVMe -> L1 VRAM decode misses.
const REQ_BOUNCE_SLOTS: usize = 16;

/// Number of dedicated pinned host bounce buffers for async lookahead L3 NVMe prefetches
/// (disjoint from `REQ_BOUNCE_SLOTS` so false-positive in-flight prefetches NEVER stall `req_seq`!).
const PF_BOUNCE_SLOTS: usize = 16;

/// Maximum L3 NVMe prefetches submitted per layer call so false-positive prefetches never clog
/// Ring B's inflight budget ahead of real `req_seq` misses.
const MAX_L3_PF_PER_LAYER: usize = 8;

/// Sentinel in `gpu_synced_slot` meaning GPU `*_word_offs[e]` does not currently match any L1 slot.
pub const NOT_SYNCED_SLOT: u32 = u32::MAX;

/// Bit 31 of `TierDoorbell::layer_id` arming `MoEpic` 2-phase vertical expert split (Phase A
/// streams `gate+up` and releases `ack_seq`; Phase B streams `down` concurrently with GPU
/// `W13 + SwiGLU` and releases `down_ack_seq` before GPU `W2`).
pub const TIER_LAYER_FLAG_SPLIT_DOWN: u32 = 1u32 << 31;

/// Spin actively for 2 ms between consecutive layers so intra-step latency is ~1 us, then sleep
/// gently when the server is idle so idle CPU usage stays near 0%.
const SPIN_WINDOW: Duration = Duration::from_millis(2);

/// Cacheline-separated mapped host-device doorbell page (`cuMemHostAlloc(DEVICEMAP | PORTABLE)`).
/// Layout MUST match `struct Tfq5TierDoorbell` in `16_moe_tfq5.cuh`, `68_experts_tfq5.cuh`, and
/// `35_tfq5_moe.cuh` byte-for-byte!
#[repr(C, align(64))]
pub struct TierDoorbell {
    // Cacheline 0 (bytes 0..64): GPU -> Host exact doorbell request header
    pub req_seq: AtomicU64,
    pub gpu_seq: u64,
    pub layer_id: u32,
    pub n_req: u32,
    pub _pad0: [u32; 10],

    // Cacheline 1 (bytes 64..128): Host -> GPU reply header
    pub ack_seq: AtomicU64,
    pub n_patches: u32,
    pub abort_flag: AtomicU32,
    /// `MoEpic` Phase B completion sequence (offset 80): host releases after `down` (`mats[2]`)
    /// DMA completes (or immediately before `ack_seq` on all-hit / unsplit paths).
    pub down_ack_seq: AtomicU64,
    pub _pad1: [u32; 10],

    // Cacheline 2 (bytes 128..192): GPU -> Host fire-and-forget lookahead prefetch header
    pub prefetch_seq: AtomicU64,
    pub gpu_pf_seq: u64,
    pub prefetch_layer_id: u32,
    pub n_prefetch: u32,
    pub _pad2: [u32; 10],

    // Payloads (64-byte aligned, starting at byte 192)
    pub req_experts: [u32; MAX_DOORBELL_EXPERTS],
    pub patch_eid: [u32; MAX_DOORBELL_EXPERTS],
    pub patch_gt: [u64; MAX_DOORBELL_EXPERTS],
    pub patch_up: [u64; MAX_DOORBELL_EXPERTS],
    pub patch_dn: [u64; MAX_DOORBELL_EXPERTS],
    pub prefetch_experts: [u32; MAX_DOORBELL_EXPERTS],
}

/// RAII wrapper around the pinned, device-mapped [`TierDoorbell`] allocation.
pub struct MappedDoorbell {
    dev: Arc<CudaDevice>,
    host_ptr: *mut TierDoorbell,
    dev_ptr: u64,
}

unsafe impl Send for MappedDoorbell {}
unsafe impl Sync for MappedDoorbell {}

impl MappedDoorbell {
    pub fn alloc(dev: &Arc<CudaDevice>) -> Result<Self> {
        dev.bind_to_thread()?;
        let bytes = std::mem::size_of::<TierDoorbell>();
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        let flags = cu::CU_MEMHOSTALLOC_DEVICEMAP | cu::CU_MEMHOSTALLOC_PORTABLE;
        let r = unsafe { cu::cuMemHostAlloc(&mut raw, bytes, flags) };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS && !raw.is_null(),
            "moe_tier: cuMemHostAlloc(TierDoorbell, {bytes} B) failed: {r:?}"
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
            anyhow::bail!("moe_tier: cuMemHostGetDevicePointer(TierDoorbell) failed: {r2:?}");
        }
        Ok(Self {
            dev: Arc::clone(dev),
            host_ptr: raw as *mut TierDoorbell,
            dev_ptr: dev_ptr as u64,
        })
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    #[inline]
    pub fn host_ref(&self) -> &TierDoorbell {
        unsafe { &*self.host_ptr }
    }

    #[inline]
    pub unsafe fn host_mut(&self) -> &mut TierDoorbell {
        &mut *self.host_ptr
    }
}

impl Drop for MappedDoorbell {
    fn drop(&mut self) {
        let _ = self.dev.bind_to_thread();
        unsafe {
            let _ = cu::cuMemFreeHost(self.host_ptr as *mut std::ffi::c_void);
        }
    }
}

/// Live atomic telemetry updated by [`DoorbellWorker`] with zero locking on the hot path.
#[derive(Default)]
pub struct DoorbellCounters {
    pub doorbell_calls: AtomicU64,
    pub all_hit_calls: AtomicU64,
    pub l1_hits: AtomicU64,
    pub l1_misses: AtomicU64,
    pub l2_hits: AtomicU64,
    pub l3_nvme_reads: AtomicU64,
    pub l3_nvme_bytes: AtomicU64,
    pub h2d_bytes: AtomicU64,
    pub evictions: AtomicU64,
    pub ghost_promotions: AtomicU64,
    pub total_service_ns: AtomicU64,
    // Phase 3 lookahead prefetch telemetry
    pub lookahead_calls: AtomicU64,
    pub lookahead_submitted: AtomicU64,
    /// Predicted experts that matched real `req_experts` (either completed in L1 or joined in-flight).
    pub lookahead_hits: AtomicU64,
    /// Real `req_experts` that were NOT predicted when a lookahead ran for that layer.
    pub lookahead_misses: AtomicU64,
    /// Subset of `lookahead_hits` where NVMe+H2D had ALREADY completed before `req_seq` arrived.
    pub lookahead_fully_hidden: AtomicU64,
    /// Subset of `lookahead_hits` joined while NVMe was mid-flight.
    pub lookahead_inflight_joined: AtomicU64,
    // Phase 4 MoEpic vertical expert split telemetry
    pub split_down_overlaps: AtomicU64,
    pub split_down_bytes: AtomicU64,
    // Phase 4 discrete AVX-512/AVX2 live cold-expert CPU co-execution telemetry
    pub cpu_cold_calls: AtomicU64,
    pub cpu_cold_experts: AtomicU64,
    pub cpu_cold_ns: AtomicU64,
}

/// Snapshot of [`DoorbellCounters`].
#[derive(Clone, Copy, Debug, Default)]
pub struct DoorbellStats {
    pub doorbell_calls: u64,
    pub all_hit_calls: u64,
    pub l1_hits: u64,
    pub l1_misses: u64,
    pub l2_hits: u64,
    pub l3_nvme_reads: u64,
    pub l3_nvme_bytes: u64,
    pub h2d_bytes: u64,
    pub evictions: u64,
    pub ghost_promotions: u64,
    pub total_service_ns: u64,
    pub lookahead_calls: u64,
    pub lookahead_submitted: u64,
    pub lookahead_hits: u64,
    pub lookahead_misses: u64,
    pub lookahead_fully_hidden: u64,
    pub lookahead_inflight_joined: u64,
    pub split_down_overlaps: u64,
    pub split_down_bytes: u64,
    pub cpu_cold_calls: u64,
    pub cpu_cold_experts: u64,
    pub cpu_cold_ns: u64,
}

impl DoorbellCounters {
    pub fn snapshot(&self) -> DoorbellStats {
        DoorbellStats {
            doorbell_calls: self.doorbell_calls.load(Ordering::Relaxed),
            all_hit_calls: self.all_hit_calls.load(Ordering::Relaxed),
            l1_hits: self.l1_hits.load(Ordering::Relaxed),
            l1_misses: self.l1_misses.load(Ordering::Relaxed),
            l2_hits: self.l2_hits.load(Ordering::Relaxed),
            l3_nvme_reads: self.l3_nvme_reads.load(Ordering::Relaxed),
            l3_nvme_bytes: self.l3_nvme_bytes.load(Ordering::Relaxed),
            h2d_bytes: self.h2d_bytes.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            ghost_promotions: self.ghost_promotions.load(Ordering::Relaxed),
            total_service_ns: self.total_service_ns.load(Ordering::Relaxed),
            lookahead_calls: self.lookahead_calls.load(Ordering::Relaxed),
            lookahead_submitted: self.lookahead_submitted.load(Ordering::Relaxed),
            lookahead_hits: self.lookahead_hits.load(Ordering::Relaxed),
            lookahead_misses: self.lookahead_misses.load(Ordering::Relaxed),
            lookahead_fully_hidden: self.lookahead_fully_hidden.load(Ordering::Relaxed),
            lookahead_inflight_joined: self.lookahead_inflight_joined.load(Ordering::Relaxed),
            split_down_overlaps: self.split_down_overlaps.load(Ordering::Relaxed),
            split_down_bytes: self.split_down_bytes.load(Ordering::Relaxed),
            cpu_cold_calls: self.cpu_cold_calls.load(Ordering::Relaxed),
            cpu_cold_experts: self.cpu_cold_experts.load(Ordering::Relaxed),
            cpu_cold_ns: self.cpu_cold_ns.load(Ordering::Relaxed),
        }
    }
}

/// Shared runtime state owned by the background [`DoorbellWorker`] thread.
pub struct DoorbellWorker {
    doorbell: Arc<MappedDoorbell>,
    cpu_buf: Option<Arc<MappedCpuColdBuf>>,
    cpu_counters: Option<Arc<CpuColdCounters>>,
    stop: Arc<AtomicBool>,
    counters: Arc<DoorbellCounters>,
    last_error: Arc<Mutex<Option<String>>>,
    l1_stats_shadow: Arc<Mutex<S3FifoStats>>,
    thr: Option<JoinHandle<()>>,
}

impl DoorbellWorker {
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        dev: Arc<CudaDevice>,
        extents: Arc<Tfp5ExpertExtentTable>,
        qos: Option<Arc<DualQosEngine>>,
        l1_slab: Arc<L1VramSlab>,
        l1_cache: S3FifoCache,
        gpu_synced_slot: Vec<u32>,
        l2_slab: Arc<Mutex<L2HostSlab>>,
        experts_per_layer: usize,
        verify_xxh64: bool,
        lookahead_auto_gate: bool,
        pcie_h2d_gbs: f64,
        pager_host_sink: Option<(Arc<Mutex<Vec<u32>>>, Arc<MappedPagedMissRing>)>,
        cpu_cold: Option<(Arc<MappedCpuColdBuf>, ColdExpertCpuPolicy, Arc<Vec<f32>>)>,
    ) -> Result<Self> {
        let doorbell = Arc::new(MappedDoorbell::alloc(&dev)?);
        let s_h2d = H2dStream::new(&dev)?;
        let need_bounce = qos.is_some();
        let mut req_bounce_pool = Vec::new();
        let mut pf_bounce_pool = Vec::new();
        if need_bounce {
            let stride = l1_slab.slot_stride_bytes();
            let n_req = REQ_BOUNCE_SLOTS.min(l1_slab.num_slots()).max(1);
            req_bounce_pool.reserve(n_req);
            for _ in 0..n_req {
                req_bounce_pool.push(PinnedHostBuf::alloc(&dev, stride, true)?);
            }
            let n_pf = PF_BOUNCE_SLOTS.min(l1_slab.num_slots()).max(1);
            pf_bounce_pool.reserve(n_pf);
            for _ in 0..n_pf {
                pf_bounce_pool.push(PinnedHostBuf::alloc(&dev, stride, true)?);
            }
        }

        let (cpu_buf_keep, cpu_counters_keep, cpu_runtime) = match cpu_cold {
            Some((buf, pol, lut_f32)) if pol.enabled => {
                let cc = Arc::new(CpuColdCounters::default());
                let worker = CpuColdWorker::spawn(
                    Arc::clone(&buf),
                    Arc::clone(&extents),
                    Arc::clone(&l2_slab),
                    lut_f32,
                    pol.workers,
                    Arc::clone(&cc),
                )?;
                (Some(Arc::clone(&buf)), Some(cc), Some((buf, worker, pol)))
            }
            _ => (None, None, None),
        };

        let stop = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(DoorbellCounters::default());
        let last_error = Arc::new(Mutex::new(None));
        let l1_stats_shadow = Arc::new(Mutex::new(l1_cache.stats()));

        let db_w = Arc::clone(&doorbell);
        let stop_w = Arc::clone(&stop);
        let cnt_w = Arc::clone(&counters);
        let err_w = Arc::clone(&last_error);
        let st_w = Arc::clone(&l1_stats_shadow);

        let thr = std::thread::Builder::new()
            .name("moe-tier-db".into())
            .spawn(move || {
                crate::cpu_affinity::pin_worker();
                if let Err(e) = dev.bind_to_thread() {
                    let msg = format!("moe-tier-db bind_to_thread failed: {e}");
                    eprintln!("[moe-tier] FATAL: {msg}");
                    *err_w.lock().unwrap() = Some(msg);
                    db_w.host_ref().abort_flag.store(1, Ordering::Release);
                    return;
                }
                doorbell_loop(
                    &db_w,
                    &stop_w,
                    &extents,
                    qos.as_deref(),
                    &l1_slab,
                    l1_cache,
                    gpu_synced_slot,
                    &l2_slab,
                    &s_h2d,
                    &mut req_bounce_pool,
                    &mut pf_bounce_pool,
                    experts_per_layer,
                    verify_xxh64,
                    lookahead_auto_gate,
                    pcie_h2d_gbs,
                    pager_host_sink,
                    cpu_runtime,
                    &cnt_w,
                    &err_w,
                    &st_w,
                );
            })?;

        Ok(Self {
            doorbell,
            cpu_buf: cpu_buf_keep,
            cpu_counters: cpu_counters_keep,
            stop,
            counters,
            last_error,
            l1_stats_shadow,
            thr: Some(thr),
        })
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.doorbell.dev_ptr()
    }

    #[inline]
    pub fn cpu_cold_dev_ptr(&self) -> u64 {
        self.cpu_buf.as_ref().map_or(0, |b| b.dev_ptr())
    }

    #[inline]
    pub fn counters(&self) -> DoorbellStats {
        let mut s = self.counters.snapshot();
        if let Some(ref cc) = self.cpu_counters {
            s.cpu_cold_calls = cc.calls.load(Ordering::Relaxed);
            s.cpu_cold_experts = cc.experts.load(Ordering::Relaxed);
            s.cpu_cold_ns = cc.total_ns.load(Ordering::Relaxed);
        }
        s
    }

    #[inline]
    pub fn l1_stats(&self) -> S3FifoStats {
        *self.l1_stats_shadow.lock().unwrap()
    }

    #[inline]
    pub fn last_error(&self) -> Option<String> {
        self.last_error.lock().unwrap().clone()
    }
}

impl Drop for DoorbellWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.doorbell
            .host_ref()
            .abort_flag
            .store(1, Ordering::Release);
        if let Some(h) = self.thr.take() {
            let _ = h.join();
        }
    }
}

/// Map `(slot, ext)` to `(patch_gt, patch_up, patch_dn)` word offsets for BOTH `Swiglu3` (`[0]=gt,
/// [1]=up, [2]=dn`) and `UpDown2` (`[0]=up, [1]=dn`; `patch_gt = 0`).
#[inline]
fn extent_word_offs(l1_slab: &L1VramSlab, slot: usize, ext: &ExpertExtent) -> (u64, u64, u64) {
    if ext.n_mats == 2 {
        (
            0,
            l1_slab.slot_word_off(slot, ext.mats[0].buf_byte_off),
            l1_slab.slot_word_off(slot, ext.mats[1].buf_byte_off),
        )
    } else {
        (
            l1_slab.slot_word_off(slot, ext.mats[0].buf_byte_off),
            l1_slab.slot_word_off(slot, ext.mats[1].buf_byte_off),
            l1_slab.slot_word_off(slot, ext.mats[2].buf_byte_off),
        )
    }
}

/// Compute `(gu_len, dn_off, dn_len)` byte spans for `MoEpic` 2-phase vertical split on a
/// `Swiglu3` (`[gate, up, down]`) expert extent:
/// - Phase A copies `[0 .. gu_len)` (covers both `mats[0]` gate and `mats[1]` up contiguously).
/// - Phase B copies `[dn_off .. dn_off + dn_len)` (covers `mats[2]` down) while GPU computes `W13 + SwiGLU`.
#[inline]
pub(crate) fn split_gu_dn_ranges(ext: &ExpertExtent) -> Option<(usize, usize, usize)> {
    if ext.n_mats != 3 {
        return None;
    }
    let m0_end = (ext.mats[0].buf_byte_off + ext.mats[0].byte_len) as usize;
    let m1_end = (ext.mats[1].buf_byte_off + ext.mats[1].byte_len) as usize;
    let gu_len = m0_end.max(m1_end);
    let dn_off = ext.mats[2].buf_byte_off as usize;
    let dn_len = ext.mats[2].byte_len as usize;
    let total = ext.aligned_len as usize;
    if gu_len == 0 || dn_len == 0 || dn_off < gu_len || dn_off.checked_add(dn_len)? > total {
        return None;
    }
    Some((gu_len, dn_off, dn_len))
}

/// An in-flight async lookahead NVMe read sitting in `pf_bounce_pool[bounce_idx]`.
/// Does NOT hold any L1 slot until it completes (or is joined by `req_seq`)!
struct InflightPfRead {
    layer_id: usize,
    key: ExpertKey,
    ext: ExpertExtent,
    bounce_idx: usize,
    handle: BulkReadHandle,
}

#[allow(clippy::too_many_arguments)]
fn doorbell_loop(
    db: &MappedDoorbell,
    stop: &AtomicBool,
    extents: &Tfp5ExpertExtentTable,
    qos: Option<&DualQosEngine>,
    l1_slab: &L1VramSlab,
    mut l1_cache: S3FifoCache,
    mut gpu_synced_slot: Vec<u32>,
    l2_slab: &Mutex<L2HostSlab>,
    s_h2d: &H2dStream,
    req_bounce_pool: &mut [PinnedHostBuf],
    pf_bounce_pool: &mut [PinnedHostBuf],
    experts_per_layer: usize,
    verify_xxh64: bool,
    lookahead_auto_gate: bool,
    pcie_h2d_gbs: f64,
    pager_host_sink: Option<(Arc<Mutex<Vec<u32>>>, Arc<MappedPagedMissRing>)>,
    cpu_runtime: Option<(Arc<MappedCpuColdBuf>, CpuColdWorker, ColdExpertCpuPolicy)>,
    counters: &DoorbellCounters,
    last_error: &Mutex<Option<String>>,
    l1_stats_shadow: &Mutex<S3FifoStats>,
) {
    let mut last_seq: u64 = 0;
    let mut last_pf_seq: u64 = 0;
    let mut last_active = Instant::now();
    let mut prev_layer_pins: Vec<usize> = Vec::with_capacity(experts_per_layer);
    let mut prev_pinned_layer: usize = usize::MAX;
    let mut misses: Vec<(u32, ExpertKey, usize)> = Vec::with_capacity(experts_per_layer);
    let mut seen_eid: Vec<u64> = vec![0u64; experts_per_layer];
    let mut pf_seen_eid: Vec<u64> = vec![0u64; experts_per_layer];
    let mut patches: Vec<(u32, u64, u64, u64)> = Vec::with_capacity(experts_per_layer);

    // Async prefetch tracking (all single-threaded inside `doorbell_loop` -> zero locks!)
    let mut pf_bounce_busy: Vec<bool> = vec![false; pf_bounce_pool.len()];
    let mut inflight_pf: Vec<InflightPfRead> = Vec::with_capacity(PF_BOUNCE_SLOTS);
    let mut stale_pf: Vec<(usize, BulkReadHandle)> = Vec::with_capacity(PF_BOUNCE_SLOTS);
    // True when `s_h2d` has un-synchronized async prefetch H2D transfers queued for L1 slots.
    let mut pf_h2d_pending = false;
    // Track which experts were predicted on the latest lookahead for `last_pf_layer` (for hit-rate telemetry).
    let mut last_pf_layer: usize = usize::MAX;
    let mut last_pf_tag: u64 = 0;
    let mut predicted_tag: Vec<u64> = vec![0u64; experts_per_layer];
    let mut completed_pf_tag: Vec<u64> = vec![0u64; experts_per_layer];
    // Adaptive precision gate for `--expert-lookahead auto`: tracks rolling L1 hit ratio over a
    // 256-call window. When L1 is already >= 85% hot (`p_miss <= 15%`), blindly submitting speculative
    // L3 NVMe reads amplifies Ring B traffic (false-positive misses > true misses); auto-gating
    // pauses L3 prefetch while hot and instantly re-engages whenever L1 hit rate drops < 82%!
    let mut roll_hits: u64 = 0;
    let mut roll_tot: u64 = 0;
    let mut roll_calls: u64 = 0;
    let mut auto_pf_active: bool = true;

    while !stop.load(Ordering::Relaxed) {
        // 1. Highest priority: check exact on-demand `req_seq` FIRST (preempts any prefetch work).
        let req_seq = db.host_ref().req_seq.load(Ordering::Acquire);
        if req_seq != last_seq {
            let t0 = Instant::now();
            last_active = t0;
            last_seq = req_seq;

            let hdr = db.host_ref();
            let raw_layer = hdr.layer_id;
            let split_armed = (raw_layer & TIER_LAYER_FLAG_SPLIT_DOWN) != 0;
            let cpu_armed = (raw_layer & TIER_LAYER_FLAG_CPU_COLD) != 0;
            let layer_id =
                (raw_layer & !(TIER_LAYER_FLAG_SPLIT_DOWN | TIER_LAYER_FLAG_CPU_COLD)) as usize;
            let n_req = (hdr.n_req as usize).min(MAX_DOORBELL_EXPERTS);
            let mut cpu_job_submitted = false;
            let release_cpu_noop = |seq: u64, abort: bool| {
                if let Some((ref cbuf, _, _)) = cpu_runtime {
                    unsafe {
                        cbuf.host_mut().cpu_n_skip = 0;
                    }
                    if abort {
                        cbuf.host_ref().cpu_abort.store(1, Ordering::Release);
                    }
                    cbuf.host_ref().cpu_done_seq.store(seq, Ordering::Release);
                }
            };

            // Stream-order invariant: previous layer's MoE kernels finished before this doorbell
            // launched on `s_compute`, so unpinning previous layer slots is 100% race-free.
            if !prev_layer_pins.is_empty() {
                l1_cache.unpin_batch(&prev_layer_pins);
                prev_layer_pins.clear();
                prev_pinned_layer = usize::MAX;
            }

            misses.clear();
            patches.clear();

            if l2_slab.lock().unwrap().is_split_cold_layers() {
                // `DiscreteSplitUva`: every expert has a permanent `word_offs[e]` in L1 or mapped
                // UVA Host DDR (`n_patches == 0`). When `cpu_armed` triggers (`u_cold >= 2`),
                // `req_experts[0..n_req]` holds ONLY live cold UVA misses (`up_word_offs >= split_l1_words`),
                // so we split single-token (`mult == 1`) cold misses onto multi-core CPU workers!
                unsafe {
                    db.host_mut().n_patches = 0;
                }
                if cpu_armed && layer_id < extents.layers.len() {
                    let layer_ext = &extents.layers[layer_id];
                    if let Some((ref cbuf, ref cworker, cpol)) = cpu_runtime {
                        if layer_ext.layout == ExpertMatrixLayout::Swiglu3 && n_req >= 2 {
                            let hc = cbuf.host_ref();
                            let m_toks = (hc.m_tokens as usize).clamp(1, CPU_COLD_MAX_TOKENS);
                            let tk_c = (hc.top_k as usize).clamp(1, CPU_COLD_MAX_TOPK);
                            let e0_c = hc.e0;
                            let tot_p = (m_toks * tk_c).min(CPU_COLD_MAX_PAIRS);
                            let max_mult = if m_toks <= 2 { 2usize } else { 1usize };

                            let mut single_eids: Vec<u32> = Vec::with_capacity(n_req);
                            let mut n_multi = 0usize;
                            for i in 0..n_req {
                                let eid = hdr.req_experts[i];
                                let e_u = eid as usize;
                                if e_u >= layer_ext.num_experts || e_u >= seen_eid.len() {
                                    continue;
                                }
                                if seen_eid[e_u] == req_seq {
                                    continue;
                                }
                                seen_eid[e_u] = req_seq;
                                let want_gid = e0_c + (eid as i32);
                                let mult = hc.top_ids[..tot_p]
                                    .iter()
                                    .filter(|&&id| id == want_gid)
                                    .count()
                                    .max(1);
                                if mult <= max_mult {
                                    single_eids.push(eid);
                                } else {
                                    n_multi += 1;
                                }
                            }
                            let eff_m = if m_toks == 1 { 1 } else { max_mult.min(m_toks) };
                            let split = plan_cold_cpu_split_ex(
                                single_eids.len(),
                                n_multi,
                                eff_m,
                                pcie_h2d_gbs,
                                cpol.isa.estimated_total_bw_gbs(cpol.workers),
                                cpol,
                                true,
                            );
                            let n_cpu = split.cpu_coexec_count.min(CPU_COLD_MAX_PAIRS);
                            if n_cpu > 0 {
                                let mut tasks: Vec<CpuColdExpertTask> = Vec::with_capacity(n_cpu);
                                {
                                    let l2 = l2_slab.lock().unwrap();
                                    if let Some(sc) = l2.split_cold_layer(layer_id) {
                                        if let Some(ref cbuf_host) = sc.buf {
                                            let base_p = cbuf_host.as_ptr();
                                            for &eid in &single_eids[single_eids.len() - n_cpu..] {
                                                let e_u = eid as usize;
                                                if let Some(Some(c_off)) = sc.expert_cold_offs.get(e_u) {
                                                    let ext = layer_ext.experts[e_u];
                                                    if c_off + (ext.aligned_len as usize) <= cbuf_host.len() {
                                                        tasks.push(CpuColdExpertTask {
                                                            local_eid: eid,
                                                            buf_ptr: unsafe { base_p.add(*c_off) },
                                                            ext,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                if !tasks.is_empty() {
                                    if let Some((ref hm_q, ref pring)) = pager_host_sink {
                                        if let Ok(mut g) = hm_q.lock() {
                                            for tk in &tasks {
                                                g.push(((layer_id as u32) << 16) | (tk.local_eid & 0xFFFF));
                                            }
                                        }
                                        pring
                                            .host_ref()
                                            .uva_miss_count
                                            .fetch_add(tasks.len() as u64, Ordering::Relaxed);
                                    }
                                    unsafe {
                                        let cm = cbuf.host_mut();
                                        for (ci, tk) in tasks.iter().enumerate() {
                                            cm.cpu_skip_eids[ci] = tk.local_eid;
                                        }
                                        cm.cpu_n_skip = tasks.len() as u32;
                                    }
                                    if let Err(e) = cworker.submit(CpuColdJob {
                                        req_seq,
                                        layer_id,
                                        tasks,
                                        l2_pins: Vec::new(),
                                    }) {
                                        crate::reprintln!("[moe-tier] FATAL: split-uva cpu-cold submit failed: {e:#}");
                                        release_cpu_noop(req_seq, true);
                                        cpu_job_submitted = true;
                                    } else {
                                        cpu_job_submitted = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if cpu_armed && !cpu_job_submitted {
                    release_cpu_noop(req_seq, false);
                }
                hdr.down_ack_seq.store(req_seq, Ordering::Release);
                hdr.ack_seq.store(req_seq, Ordering::Release);
                counters.doorbell_calls.fetch_add(1, Ordering::Relaxed);
                if !cpu_job_submitted {
                    counters.all_hit_calls.fetch_add(1, Ordering::Relaxed);
                }
                counters
                    .total_service_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                continue;
            }

            if layer_id >= extents.layers.len() {
                let msg = format!(
                    "doorbell invalid layer_id={layer_id} (layers={})",
                    extents.layers.len()
                );
                eprintln!("[moe-tier] FATAL: {msg}");
                *last_error.lock().unwrap() = Some(msg);
                if cpu_armed {
                    release_cpu_noop(req_seq, true);
                }
                hdr.abort_flag.store(1, Ordering::Release);
                hdr.down_ack_seq.store(req_seq, Ordering::Release);
                hdr.ack_seq.store(req_seq, Ordering::Release);
                continue;
            }

            let layer_ext = &extents.layers[layer_id];
            let have_pf_for_layer = last_pf_layer == layer_id && last_pf_tag != 0;
            let mut hits_this = 0u64;
            let mut pf_hits_this = 0u64;
            let mut pf_misses_this = 0u64;
            let mut pf_hidden_this = 0u64;
            let mut pf_joined_this = 0u64;
            let mut joined_pf: Vec<(u32, ExpertKey, usize, InflightPfRead)> = Vec::new();

            // Pass 1: probe L1 (and active in-flight prefetches for this layer) for every unique requested expert.
            for i in 0..n_req {
                let eid = hdr.req_experts[i];
                let e_usize = eid as usize;
                if e_usize >= layer_ext.num_experts || e_usize >= seen_eid.len() {
                    continue;
                }
                if seen_eid[e_usize] == req_seq {
                    continue;
                }
                seen_eid[e_usize] = req_seq;

                let key = (layer_id * experts_per_layer + e_usize) as ExpertKey;
                let was_predicted = have_pf_for_layer && predicted_tag[e_usize] == last_pf_tag;

                match l1_cache.access_and_pin(key) {
                    CacheLookup::Hit { slot } => {
                        prev_layer_pins.push(slot);
                        hits_this += 1;
                        if was_predicted {
                            pf_hits_this += 1;
                            if completed_pf_tag[e_usize] == last_pf_tag {
                                pf_hidden_this += 1;
                            }
                        } else if have_pf_for_layer {
                            pf_misses_this += 1;
                        }
                        // 0-ULP INVARIANT: if this expert was asynchronously prefetched into `slot`
                        // (so GPU's `*_word_offs[eid]` still holds an old/zero offset), emit a patch!
                        if gpu_synced_slot[key as usize] != slot as u32 {
                            let ext = layer_ext.experts[e_usize];
                            let (gt_wo, up_wo, dn_wo) = extent_word_offs(l1_slab, slot, &ext);
                            patches.push((eid, gt_wo, up_wo, dn_wo));
                            gpu_synced_slot[key as usize] = slot as u32;
                        }
                    }
                    CacheLookup::Miss => {
                        // Check if an async NVMe lookahead prefetch for `key` is ALREADY in-flight!
                        if let Some(pos) = inflight_pf.iter().position(|p| p.key == key) {
                            let pf = inflight_pf.swap_remove(pos);
                            pf_hits_this += 1;
                            pf_joined_this += 1;
                            joined_pf.push((eid, key, e_usize, pf));
                        } else {
                            if have_pf_for_layer {
                                if was_predicted {
                                    // Predicted, but skipped due to pf_bounce cap or already evicted.
                                    pf_misses_this += 1;
                                } else {
                                    pf_misses_this += 1;
                                }
                            }
                            misses.push((eid, key, e_usize));
                        }
                    }
                }
            }

            // Move any remaining unrequested in-flight prefetches for this layer (false positives!)
            // into `stale_pf` — zero L1 slots occupied, zero blocking on `req_seq` critical path!
            if !inflight_pf.is_empty() {
                for pf in inflight_pf.drain(..) {
                    stale_pf.push((pf.bounce_idx, pf.handle));
                }
            }
            // Clear `last_pf_layer` once consumed by its matching `req_seq`.
            if have_pf_for_layer {
                last_pf_layer = usize::MAX;
            }

            counters.doorbell_calls.fetch_add(1, Ordering::Relaxed);
            if hits_this > 0 {
                counters.l1_hits.fetch_add(hits_this, Ordering::Relaxed);
            }
            // Update rolling L1 hit window for adaptive lookahead precision gating.
            let tot_this = hits_this + (misses.len() + joined_pf.len()) as u64;
            roll_hits += hits_this;
            roll_tot += tot_this;
            roll_calls += 1;
            if roll_calls >= 128 && roll_tot > 0 {
                let hit_ratio = (roll_hits as f64) / (roll_tot as f64);
                if auto_pf_active && hit_ratio >= 0.85 {
                    auto_pf_active = false;
                } else if !auto_pf_active && hit_ratio <= 0.80 {
                    auto_pf_active = true;
                }
                roll_hits = 0;
                roll_tot = 0;
                roll_calls = 0;
            }
            if pf_hits_this > 0 {
                counters
                    .lookahead_hits
                    .fetch_add(pf_hits_this, Ordering::Relaxed);
            }
            if pf_misses_this > 0 {
                counters
                    .lookahead_misses
                    .fetch_add(pf_misses_this, Ordering::Relaxed);
            }
            if pf_hidden_this > 0 {
                counters
                    .lookahead_fully_hidden
                    .fetch_add(pf_hidden_this, Ordering::Relaxed);
            }
            if pf_joined_this > 0 {
                counters
                    .lookahead_inflight_joined
                    .fetch_add(pf_joined_this, Ordering::Relaxed);
            }

            if misses.is_empty() && joined_pf.is_empty() {
                // Ensure any prior async prefetch H2Ds into L1 VRAM have completed BEFORE GPU
                // launches MoE GEMMs referencing those slots!
                if pf_h2d_pending {
                    if let Err(e) = s_h2d.synchronize() {
                        let msg = format!("doorbell L{layer_id} prefetch H2D sync failed: {e:#}");
                        eprintln!("[moe-tier] FATAL: {msg}");
                        *last_error.lock().unwrap() = Some(msg);
                        if cpu_armed {
                            release_cpu_noop(req_seq, true);
                        }
                        db.host_ref().abort_flag.store(1, Ordering::Release);
                        db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
                        db.host_ref().ack_seq.store(req_seq, Ordering::Release);
                        continue;
                    }
                    pf_h2d_pending = false;
                    for b in &mut pf_bounce_busy {
                        *b = false;
                    }
                    for &(bi, _) in &stale_pf {
                        pf_bounce_busy[bi] = true;
                    }
                }
                prev_pinned_layer = layer_id;
                unsafe {
                    let m = db.host_mut();
                    let np = patches.len().min(MAX_DOORBELL_EXPERTS);
                    for (idx, &(eid, gt_wo, up_wo, dn_wo)) in patches.iter().take(np).enumerate() {
                        m.patch_eid[idx] = eid;
                        m.patch_gt[idx] = gt_wo;
                        m.patch_up[idx] = up_wo;
                        m.patch_dn[idx] = dn_wo;
                    }
                    m.n_patches = np as u32;
                }
                if cpu_armed {
                    release_cpu_noop(req_seq, false);
                }
                db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
                db.host_ref().ack_seq.store(req_seq, Ordering::Release);
                counters.all_hit_calls.fetch_add(1, Ordering::Relaxed);
                counters
                    .total_service_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                continue;
            }

            // Phase 4 live discrete AVX-512/AVX2 cold-expert co-execution (`AdaOffload`):
            // Split L2-resident cold misses between PCIe H2D -> GPU L1 and Host DDR5 CPU AVX-512
            // workers BEFORE allocating L1 slots or submitting H2D, so CPU executes its slice
            // concurrently with BOTH PCIe H2D AND GPU L1-hot MoE compute!
            if cpu_armed {
                if let Some((ref cbuf, ref cworker, cpol)) = cpu_runtime {
                    let hc = cbuf.host_ref();
                    let m_toks = (hc.m_tokens as usize).clamp(1, CPU_COLD_MAX_TOKENS);
                    let tk_c = (hc.top_k as usize).clamp(1, CPU_COLD_MAX_TOPK);
                    let e0_c = hc.e0;
                    let tot_p = (m_toks * tk_c).min(CPU_COLD_MAX_PAIRS);
                    let max_mult = if m_toks <= 2 { 2usize } else { 1usize };
                    if layer_ext.layout == ExpertMatrixLayout::Swiglu3 && !misses.is_empty() {
                        // Identify which misses reside in pinned Host DDR5 `L2HostSlab`, separating
                        // single-token (`mult <= max_mult`) candidates from multi-token GPU misses.
                        let mut l2_miss_positions: Vec<usize> = Vec::new();
                        let mut n_multi_l2 = 0usize;
                        {
                            let l2 = l2_slab.lock().unwrap();
                            for (pos, &(eid, key, e_u)) in misses.iter().enumerate() {
                                let in_l2 = match &*l2 {
                                    L2HostSlab::FullLayers { .. } => {
                                        let ext = layer_ext.experts[e_u];
                                        l2.full_layer_expert_ptr(
                                            layer_id,
                                            ext.aligned_off,
                                            ext.aligned_len as usize,
                                        )
                                        .is_some()
                                    }
                                    L2HostSlab::CacheSlots { cache, .. } => cache.contains(key),
                                    L2HostSlab::Disabled | L2HostSlab::SplitColdLayers { .. } => false,
                                };
                                if in_l2 {
                                    let want_gid = e0_c + (eid as i32);
                                    let mult = hc.top_ids[..tot_p]
                                        .iter()
                                        .filter(|&&id| id == want_gid)
                                        .count()
                                        .max(1);
                                    if mult <= max_mult {
                                        l2_miss_positions.push(pos);
                                    } else {
                                        n_multi_l2 += 1;
                                    }
                                }
                            }
                        }

                        let eff_m = if m_toks == 1 { 1 } else { max_mult.min(m_toks) };
                        let split = plan_cold_cpu_split_ex(
                            l2_miss_positions.len(),
                            n_multi_l2,
                            eff_m,
                            pcie_h2d_gbs,
                            cpol.isa.estimated_total_bw_gbs(cpol.workers),
                            cpol,
                            false,
                        );
                        let n_cpu = split.cpu_coexec_count.min(CPU_COLD_MAX_PAIRS);
                        if n_cpu > 0 {
                            let mut tasks: Vec<CpuColdExpertTask> = Vec::with_capacity(n_cpu);
                            let mut l2_cpu_pins: Vec<usize> = Vec::new();
                            let take_start = l2_miss_positions.len() - n_cpu;
                            // Pop from back to front so earlier indices into `misses` stay valid.
                            let mut taken_indices: Vec<usize> =
                                l2_miss_positions[take_start..].to_vec();
                            taken_indices.sort_unstable_by(|a, b| b.cmp(a));
                            {
                                let mut l2 = l2_slab.lock().unwrap();
                                for miss_pos in taken_indices {
                                    let (eid, key, e_u) = misses[miss_pos];
                                    let ext = layer_ext.experts[e_u];
                                    let ptr_opt: Option<*const u8> = match &mut *l2 {
                                        L2HostSlab::FullLayers { .. } => l2.full_layer_expert_ptr(
                                            layer_id,
                                            ext.aligned_off,
                                            ext.aligned_len as usize,
                                        ),
                                        L2HostSlab::CacheSlots {
                                            buf,
                                            slot_stride_bytes,
                                            cache,
                                            ..
                                        } => match cache.access_and_pin(key) {
                                            CacheLookup::Hit { slot } => {
                                                l2_cpu_pins.push(slot);
                                                Some(unsafe {
                                                    buf.as_ptr().add(slot * *slot_stride_bytes)
                                                })
                                            }
                                            CacheLookup::Miss => None,
                                        },
                                        L2HostSlab::Disabled
                                        | L2HostSlab::SplitColdLayers { .. } => None,
                                    };
                                    if let Some(buf_ptr) = ptr_opt {
                                        misses.remove(miss_pos);
                                        tasks.push(CpuColdExpertTask {
                                            local_eid: eid,
                                            buf_ptr,
                                            ext,
                                        });
                                    }
                                }
                            }
                            if !tasks.is_empty() {
                                unsafe {
                                    let cm = cbuf.host_mut();
                                    for (ci, tk) in tasks.iter().enumerate() {
                                        cm.cpu_skip_eids[ci] = tk.local_eid;
                                    }
                                    cm.cpu_n_skip = tasks.len() as u32;
                                }
                                if let Err(e) = cworker.submit(CpuColdJob {
                                    req_seq,
                                    layer_id,
                                    tasks,
                                    l2_pins: l2_cpu_pins,
                                }) {
                                    eprintln!("[moe-tier] FATAL: cpu-cold submit failed: {e:#}");
                                    release_cpu_noop(req_seq, true);
                                } else {
                                    cpu_job_submitted = true;
                                }
                            }
                        }
                    }
                    if !cpu_job_submitted {
                        release_cpu_noop(req_seq, false);
                    }
                } else {
                    release_cpu_noop(req_seq, false);
                }
            }

            let total_miss_count = misses.len() + joined_pf.len();
            counters
                .l1_misses
                .fetch_add(total_miss_count as u64, Ordering::Relaxed);

            // Allocate pinned L1 slots for BOTH joined in-flight prefetches and cold misses up front
            // (guaranteed to succeed because `l1_cap >= experts_per_layer` and previous layer's slots
            // were unpinned above).
            let mut alloc_ok = true;
            let mut joined_plan: Vec<(usize, InflightPfRead)> = Vec::with_capacity(joined_pf.len());
            for (eid, key, _e_usize, pf) in joined_pf {
                let Some(ev) = l1_cache.insert_pinned(key) else {
                    let msg = format!(
                        "L1 S3-FIFO exhausted all {} slots (pinned={}) on joined L{layer_id} E{eid}",
                        l1_cache.capacity(),
                        l1_cache.stats().pinned_slots
                    );
                    eprintln!("[moe-tier] FATAL: {msg}");
                    *last_error.lock().unwrap() = Some(msg);
                    db.host_ref().abort_flag.store(1, Ordering::Release);
                    db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
                db.host_ref().ack_seq.store(req_seq, Ordering::Release);
                    // Reap handle cleanly on error path
                    stale_pf.push((pf.bounce_idx, pf.handle));
                    alloc_ok = false;
                    break;
                };
                if let Some(ev_k) = ev.evicted_key {
                    counters.evictions.fetch_add(1, Ordering::Relaxed);
                    if (ev_k as usize) < gpu_synced_slot.len() {
                        gpu_synced_slot[ev_k as usize] = NOT_SYNCED_SLOT;
                    }
                }
                if ev.ghost_promoted {
                    counters.ghost_promotions.fetch_add(1, Ordering::Relaxed);
                }
                prev_layer_pins.push(ev.slot);
                let ext = pf.ext;
                let (gt_wo, up_wo, dn_wo) = extent_word_offs(l1_slab, ev.slot, &ext);
                patches.push((eid, gt_wo, up_wo, dn_wo));
                gpu_synced_slot[key as usize] = ev.slot as u32;
                joined_plan.push((ev.slot, pf));
            }
            if !alloc_ok {
                continue;
            }

            let mut plan_items: Vec<(u32, ExpertKey, usize, ExpertExtent)> =
                Vec::with_capacity(misses.len());
            for &(eid, key, e_usize) in &misses {
                let Some(ev) = l1_cache.insert_pinned(key) else {
                    let msg = format!(
                        "L1 S3-FIFO exhausted all {} slots (pinned={}) on L{layer_id} E{eid}",
                        l1_cache.capacity(),
                        l1_cache.stats().pinned_slots
                    );
                    eprintln!("[moe-tier] FATAL: {msg}");
                    *last_error.lock().unwrap() = Some(msg);
                    db.host_ref().abort_flag.store(1, Ordering::Release);
                    db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
                db.host_ref().ack_seq.store(req_seq, Ordering::Release);
                    alloc_ok = false;
                    break;
                };
                if let Some(ev_k) = ev.evicted_key {
                    counters.evictions.fetch_add(1, Ordering::Relaxed);
                    if (ev_k as usize) < gpu_synced_slot.len() {
                        gpu_synced_slot[ev_k as usize] = NOT_SYNCED_SLOT;
                    }
                }
                if ev.ghost_promoted {
                    counters.ghost_promotions.fetch_add(1, Ordering::Relaxed);
                }
                prev_layer_pins.push(ev.slot);
                let ext = layer_ext.experts[e_usize];
                let (gt_wo, up_wo, dn_wo) = extent_word_offs(l1_slab, ev.slot, &ext);
                patches.push((eid, gt_wo, up_wo, dn_wo));
                gpu_synced_slot[key as usize] = ev.slot as u32;
                plan_items.push((eid, key, ev.slot, ext));
            }
            if !alloc_ok {
                for (_, pf) in joined_plan {
                    stale_pf.push((pf.bounce_idx, pf.handle));
                }
                continue;
            }

            // Decide whether `MoEpic` 2-phase vertical split can overlap `down` DMA with GPU
            // `W13 + SwiGLU` on this doorbell step (guaranteed 0-ULP identical to unsplit DMA!).
            let can_split_down = split_armed
                && layer_ext.layout == ExpertMatrixLayout::Swiglu3
                && joined_plan.iter().all(|(_, pf)| split_gu_dn_ranges(&pf.ext).is_some())
                && plan_items.iter().all(|(_, _, _, ext)| split_gu_dn_ranges(ext).is_some())
                && (plan_items.len() <= req_bounce_pool.len()
                    || !matches!(*l2_slab.lock().unwrap(), L2HostSlab::Disabled));

            if can_split_down {
                // MoEpic 2-Phase Vertical Split:
                //   Phase A: wait NVMe + copy ONLY `[gate, up]` (~66.7%) -> sync -> write patches -> release `ack_seq`!
                //   Phase B: concurrently while GPU computes `W13 + SwiGLU`, copy `down` (~33.3%) -> sync -> release `down_ack_seq`!
                let mut down_copies: Vec<(u64, *const u8, usize)> =
                    Vec::with_capacity(joined_plan.len() + plan_items.len());
                let mut l2_pins_split: Vec<usize> = Vec::new();
                let mut split_res: Result<()> = Ok(());

                let mut joined_l3_reads = 0u64;
                let mut joined_l3_bytes = 0u64;
                let mut joined_h2d_bytes = 0u64;
                for (l1_slot, pf) in joined_plan {
                    if split_res.is_err() {
                        stale_pf.push((pf.bounce_idx, pf.handle));
                        continue;
                    }
                    if let Err(e) = pf.handle.wait() {
                        split_res = Err(e);
                        continue;
                    }
                    let len = pf.ext.aligned_len as usize;
                    let src = pf_bounce_pool[pf.bounce_idx].as_ptr();
                    if verify_xxh64 {
                        if let Err(e) = verify_extent_xxh64(layer_id, pf.ext, src, len) {
                            split_res = Err(e);
                            continue;
                        }
                    }
                    let (gu_len, dn_off, dn_len) = split_gu_dn_ranges(&pf.ext).unwrap();
                    let dst_base = l1_slab.slot_dev_ptr(l1_slot);
                    if let Err(e) = unsafe { s_h2d.htod_async(dst_base, src, gu_len) } {
                        split_res = Err(e);
                        continue;
                    }
                    down_copies.push((dst_base + dn_off as u64, unsafe { src.add(dn_off) }, dn_len));
                    pf_bounce_busy[pf.bounce_idx] = true;
                    joined_l3_reads += 1;
                    joined_l3_bytes += len as u64;
                    joined_h2d_bytes += (gu_len + dn_len) as u64;
                }
                if joined_l3_reads > 0 {
                    counters.l3_nvme_reads.fetch_add(joined_l3_reads, Ordering::Relaxed);
                    counters.l3_nvme_bytes.fetch_add(joined_l3_bytes, Ordering::Relaxed);
                    counters.h2d_bytes.fetch_add(joined_h2d_bytes, Ordering::Relaxed);
                }

                if split_res.is_ok() && !plan_items.is_empty() {
                    split_res = service_misses_phase_a_split(
                        layer_id,
                        &plan_items,
                        qos,
                        l1_slab,
                        l2_slab,
                        s_h2d,
                        req_bounce_pool,
                        verify_xxh64,
                        counters,
                        &mut down_copies,
                        &mut l2_pins_split,
                    );
                }

                if split_res.is_ok() {
                    split_res = s_h2d.synchronize();
                }

                if let Err(e) = split_res {
                    if !l2_pins_split.is_empty() {
                        if let L2HostSlab::CacheSlots { cache, .. } = &mut *l2_slab.lock().unwrap() {
                            cache.unpin_batch(&l2_pins_split);
                        }
                    }
                    pf_h2d_pending = false;
                    for b in &mut pf_bounce_busy { *b = false; }
                    for &(bi, _) in &stale_pf { pf_bounce_busy[bi] = true; }
                    let msg = format!("doorbell L{layer_id} MoEpic Phase A failed: {e:#}");
                    eprintln!("[moe-tier] FATAL: {msg}");
                    *last_error.lock().unwrap() = Some(msg);
                    if cpu_armed && !cpu_job_submitted {
                        release_cpu_noop(req_seq, true);
                    }
                    db.host_ref().abort_flag.store(1, Ordering::Release);
                    db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
                    db.host_ref().ack_seq.store(req_seq, Ordering::Release);
                    continue;
                }

                prev_pinned_layer = layer_id;

                // Release `ack_seq` NOW — GPU launches `W13 + SwiGLU` immediately while Phase B copies `down`!
                unsafe {
                    let m = db.host_mut();
                    let np = patches.len().min(MAX_DOORBELL_EXPERTS);
                    for (idx, &(eid, gt_wo, up_wo, dn_wo)) in patches.iter().take(np).enumerate() {
                        m.patch_eid[idx] = eid;
                        m.patch_gt[idx] = gt_wo;
                        m.patch_up[idx] = up_wo;
                        m.patch_dn[idx] = dn_wo;
                    }
                    m.n_patches = np as u32;
                }
                db.host_ref().ack_seq.store(req_seq, Ordering::Release);

                // Phase B: overlap `down` H2D on `s_h2d` with GPU `W13 + SwiGLU`!
                let mut dn_bytes_this = 0u64;
                let mut phase_b_res: Result<()> = Ok(());
                for (dst, src, dn_len) in down_copies {
                    if let Err(e) = unsafe { s_h2d.htod_async(dst, src, dn_len) } {
                        phase_b_res = Err(e);
                        break;
                    }
                    dn_bytes_this += dn_len as u64;
                }
                if phase_b_res.is_ok() {
                    phase_b_res = s_h2d.synchronize();
                }
                if !l2_pins_split.is_empty() {
                    if let L2HostSlab::CacheSlots { cache, .. } = &mut *l2_slab.lock().unwrap() {
                        cache.unpin_batch(&l2_pins_split);
                    }
                }
                pf_h2d_pending = false;
                for b in &mut pf_bounce_busy { *b = false; }
                for &(bi, _) in &stale_pf { pf_bounce_busy[bi] = true; }

                if let Err(e) = phase_b_res {
                    let msg = format!("doorbell L{layer_id} MoEpic Phase B failed: {e:#}");
                    eprintln!("[moe-tier] FATAL: {msg}");
                    *last_error.lock().unwrap() = Some(msg);
                    db.host_ref().abort_flag.store(1, Ordering::Release);
                    db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
                    continue;
                }

                db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
                counters.split_down_overlaps.fetch_add(1, Ordering::Relaxed);
                counters.split_down_bytes.fetch_add(dn_bytes_this, Ordering::Relaxed);
                counters
                    .total_service_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                if (req_seq & 0x3F) == 0 {
                    *l1_stats_shadow.lock().unwrap() = l1_cache.stats();
                }
                continue;
            }

            // Finish joined in-flight prefetches + cold misses cleanly (unsplit single-phase)!
            let res: Result<()> = (|| {
                // First, if we have cold misses AND joined prefetches, wait joined prefetches
                // and enqueue their H2Ds right alongside (or before) cold misses.
                let mut joined_l3_reads = 0u64;
                let mut joined_l3_bytes = 0u64;
                let mut joined_h2d_bytes = 0u64;
                let mut need_sync = pf_h2d_pending;
                for (l1_slot, pf) in joined_plan {
                    pf.handle.wait()?;
                    let len = pf.ext.aligned_len as usize;
                    let src = pf_bounce_pool[pf.bounce_idx].as_ptr();
                    if verify_xxh64 {
                        verify_extent_xxh64(layer_id, pf.ext, src, len)?;
                    }
                    unsafe {
                        s_h2d.htod_async(l1_slab.slot_dev_ptr(l1_slot), src, len)?;
                    }
                    // Keep `pf_bounce_busy[pf.bounce_idx] = true` until `s_h2d.synchronize()` below!
                    joined_l3_reads += 1;
                    joined_l3_bytes += len as u64;
                    joined_h2d_bytes += len as u64;
                    need_sync = true;
                    // Mark bounce slot to free right after sync via a small bitmask or scan.
                    pf_bounce_busy[pf.bounce_idx] = true;
                }
                if joined_l3_reads > 0 {
                    counters
                        .l3_nvme_reads
                        .fetch_add(joined_l3_reads, Ordering::Relaxed);
                    counters
                        .l3_nvme_bytes
                        .fetch_add(joined_l3_bytes, Ordering::Relaxed);
                    counters
                        .h2d_bytes
                        .fetch_add(joined_h2d_bytes, Ordering::Relaxed);
                }

                if !plan_items.is_empty() {
                    service_misses(
                        layer_id,
                        &plan_items,
                        qos,
                        l1_slab,
                        l2_slab,
                        s_h2d,
                        req_bounce_pool,
                        verify_xxh64,
                        counters,
                    )?;
                    // `service_misses` always calls `s_h2d.synchronize()`.
                    need_sync = false;
                }
                if need_sync {
                    s_h2d.synchronize()?;
                }
                Ok(())
            })();

            // Since `s_h2d` is now synchronized, any pf_bounce slot not owned by `stale_pf` is free!
            pf_h2d_pending = false;
            for b in &mut pf_bounce_busy {
                *b = false;
            }
            for &(bi, _) in &stale_pf {
                pf_bounce_busy[bi] = true;
            }

            if let Err(e) = res {
                let msg = format!("doorbell L{layer_id} miss service failed: {e:#}");
                eprintln!("[moe-tier] FATAL: {msg}");
                *last_error.lock().unwrap() = Some(msg);
                if cpu_armed && !cpu_job_submitted {
                    release_cpu_noop(req_seq, true);
                }
                db.host_ref().abort_flag.store(1, Ordering::Release);
                db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
                db.host_ref().ack_seq.store(req_seq, Ordering::Release);
                continue;
            }

            prev_pinned_layer = layer_id;

            // Write patches into mapped doorbell page BEFORE releasing `ack_seq`.
            unsafe {
                let m = db.host_mut();
                let np = patches.len().min(MAX_DOORBELL_EXPERTS);
                for (idx, &(eid, gt_wo, up_wo, dn_wo)) in patches.iter().take(np).enumerate() {
                    m.patch_eid[idx] = eid;
                    m.patch_gt[idx] = gt_wo;
                    m.patch_up[idx] = up_wo;
                    m.patch_dn[idx] = dn_wo;
                }
                m.n_patches = np as u32;
            }
            db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
                db.host_ref().ack_seq.store(req_seq, Ordering::Release);

            counters
                .total_service_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if (req_seq & 0x3F) == 0 {
                *l1_stats_shadow.lock().unwrap() = l1_cache.stats();
            }
            if req_seq > 0 && (req_seq % 4000) == 0 {
                let s = counters.snapshot();
                let tot = s.l1_hits + s.l1_misses;
                let hit_pct = if tot > 0 { 100.0 * s.l1_hits as f64 / tot as f64 } else { 0.0 };
                let avg_us = if s.doorbell_calls > 0 {
                    s.total_service_ns as f64 / s.doorbell_calls as f64 / 1e3
                } else {
                    0.0
                };
                let pf_tot = s.lookahead_hits + s.lookahead_misses;
                let pf_pct = if pf_tot > 0 { 100.0 * s.lookahead_hits as f64 / pf_tot as f64 } else { 0.0 };
                eprintln!(
                    "  [moe-tier] live calls={} (all-hit={}) | L1 hit={:.1}% ({}/{}) | L3 reads={} ({:.2} GB) | avg_db={:.1} us | lookahead={:.1}% ({}/{}, hidden={}, joined={})",
                    s.doorbell_calls, s.all_hit_calls, hit_pct, s.l1_hits, tot,
                    s.l3_nvme_reads, s.l3_nvme_bytes as f64 / 1e9, avg_us,
                    pf_pct, s.lookahead_hits, pf_tot, s.lookahead_fully_hidden, s.lookahead_inflight_joined,
                );
            }
            continue;
        }

        // 2. Reap any completed `stale_pf` false-positive handles non-blockingly so their bounce
        //    buffers return to the pool immediately.
        if !stale_pf.is_empty() {
            let mut idx = 0usize;
            while idx < stale_pf.len() {
                if stale_pf[idx].1.try_wait().is_some() {
                    let (bi, _) = stale_pf.swap_remove(idx);
                    pf_bounce_busy[bi] = false;
                } else {
                    idx += 1;
                }
            }
        }

        // 3. Poll any completed `inflight_pf` NVMe reads non-blockingly! As soon as one finishes
        //    during attention, immediately insert into L1 (unpinned, Small/Ghost S3-FIFO) and fire
        //    async `s_h2d.htod_async` so BOTH NVMe AND H2D overlap with GPU attention!
        if !inflight_pf.is_empty() {
            let mut idx = 0usize;
            let mut made_progress = false;
            while idx < inflight_pf.len() {
                // Re-check `req_seq` before promoting each item so real doorbells are never delayed!
                if db.host_ref().req_seq.load(Ordering::Acquire) != last_seq {
                    break;
                }
                match inflight_pf[idx].handle.try_wait() {
                    None => {
                        idx += 1;
                    }
                    Some(Ok(_)) => {
                        let pf = inflight_pf.swap_remove(idx);
                        made_progress = true;
                        let len = pf.ext.aligned_len as usize;
                        let src = pf_bounce_pool[pf.bounce_idx].as_ptr();
                        let ok = if verify_xxh64 {
                            verify_extent_xxh64(pf.layer_id, pf.ext, src, len).is_ok()
                        } else {
                            true
                        };
                        if ok && l1_cache.peek(pf.key).is_none() {
                            if let Some(ev) = l1_cache.insert_pinned(pf.key) {
                                if let Some(ev_k) = ev.evicted_key {
                                    counters.evictions.fetch_add(1, Ordering::Relaxed);
                                    if (ev_k as usize) < gpu_synced_slot.len() {
                                        gpu_synced_slot[ev_k as usize] = NOT_SYNCED_SLOT;
                                    }
                                }
                                if ev.ghost_promoted {
                                    counters.ghost_promotions.fetch_add(1, Ordering::Relaxed);
                                }
                                // Keep `pf.bounce_idx` busy until H2D finishes; wait on `s_h2d`
                                // cleanly if we're running low on bounce buffers or let `req_seq`
                                // synchronize once before releasing `ack_seq`.
                                let h2d_ok = unsafe {
                                    s_h2d.htod_async(l1_slab.slot_dev_ptr(ev.slot), src, len)
                                };
                                // Immediately unpin the prefetched L1 slot — `s_h2d` transfers in
                                // stream order and we'll synchronize `s_h2d` on `req_seq`, and
                                // keeping `refs == 0` guarantees `req_seq` can never run out of
                                // unpinned slots even when `l1_slots == experts_per_layer`!
                                l1_cache.unpin(ev.slot);
                                if h2d_ok.is_ok() {
                                    pf_h2d_pending = true;
                                    counters.l3_nvme_reads.fetch_add(1, Ordering::Relaxed);
                                    counters
                                        .l3_nvme_bytes
                                        .fetch_add(len as u64, Ordering::Relaxed);
                                    counters.h2d_bytes.fetch_add(len as u64, Ordering::Relaxed);
                                    let e_usize = (pf.key as usize) % experts_per_layer;
                                    if pf.layer_id == last_pf_layer && e_usize < completed_pf_tag.len() {
                                        completed_pf_tag[e_usize] = last_pf_tag;
                                    }
                                }
                            }
                        }
                        // Note: `pf_bounce_pool[pf.bounce_idx]` may still be read by `s_h2d.htod_async`
                        // until `s_h2d.synchronize()`, so keep `pf_bounce_busy[pf.bounce_idx] = true`
                        // until `req_seq` syncs `s_h2d` (each layer has at most `PF_BOUNCE_SLOTS`
                        // prefetches anyway!).
                    }
                    Some(Err(_)) => {
                        let pf = inflight_pf.swap_remove(idx);
                        pf_bounce_busy[pf.bounce_idx] = false;
                        made_progress = true;
                    }
                }
            }
            if made_progress {
                last_active = Instant::now();
                continue;
            }
        }

        // 4. Check fire-and-forget lookahead prefetch channel (Cacheline 2).
        let pf_seq = db.host_ref().prefetch_seq.load(Ordering::Acquire);
        if pf_seq != last_pf_seq {
            last_pf_seq = pf_seq;
            last_active = Instant::now();

            let hdr = db.host_ref();
            let pf_layer = hdr.prefetch_layer_id as usize;
            let n_pf = (hdr.n_prefetch as usize).min(MAX_DOORBELL_EXPERTS);

            if pf_layer < extents.layers.len() && n_pf > 0 {
                counters.lookahead_calls.fetch_add(1, Ordering::Relaxed);

                // Stream-order invariant: `tfq5_tier_prefetch_b` launches on `s_compute` AFTER the
                // previous layer's MoE kernels retired, so if `pf_layer != prev_pinned_layer` we
                // can safely unpin `prev_layer_pins` right now!
                if !prev_layer_pins.is_empty() && pf_layer != prev_pinned_layer {
                    l1_cache.unpin_batch(&prev_layer_pins);
                    prev_layer_pins.clear();
                    prev_pinned_layer = usize::MAX;
                }

                // Move any un-joined in-flight prefetches from an older layer into `stale_pf`.
                for pf in inflight_pf.drain(..) {
                    stale_pf.push((pf.bounce_idx, pf.handle));
                }
                // If previous prefetch queued async H2Ds whose bounce buffers are still marked busy,
                // sync `s_h2d` once (takes ~2 us if already idle) so all non-stale bounce buffers are free!
                if pf_h2d_pending {
                    let _ = s_h2d.synchronize();
                    pf_h2d_pending = false;
                    for b in &mut pf_bounce_busy {
                        *b = false;
                    }
                    for &(bi, _) in &stale_pf {
                        pf_bounce_busy[bi] = true;
                    }
                }

                let layer_ext = &extents.layers[pf_layer];
                last_pf_layer = pf_layer;
                last_pf_tag = pf_seq;

                // Adaptive precision gate (`--expert-lookahead auto`): when L1 is already >= 85%
                // hot on L3 NVMe, skip speculative NVMe submissions to prevent false-positive
                // amplification & Ring B contention (still records prediction tags for telemetry).
                let allow_l3_pf = !lookahead_auto_gate || auto_pf_active;

                // Collect unique missing experts predicted for `pf_layer`.
                let mut pf_misses: Vec<(usize, ExpertKey, ExpertExtent)> = Vec::new();
                for i in 0..n_pf {
                    let eid = hdr.prefetch_experts[i];
                    let e_usize = eid as usize;
                    if e_usize >= layer_ext.num_experts || e_usize >= pf_seen_eid.len() {
                        continue;
                    }
                    if pf_seen_eid[e_usize] == pf_seq {
                        continue;
                    }
                    pf_seen_eid[e_usize] = pf_seq;
                    predicted_tag[e_usize] = pf_seq;

                    let key = (pf_layer * experts_per_layer + e_usize) as ExpertKey;
                    if l1_cache.peek(key).is_some() {
                        // Already resident in L1!
                        completed_pf_tag[e_usize] = pf_seq;
                        continue;
                    }
                    if allow_l3_pf || l2_slab.lock().unwrap().is_full_layers() {
                        pf_misses.push((e_usize, key, layer_ext.experts[e_usize]));
                    }
                }

                if !pf_misses.is_empty() {
                    let mut l2_guard = l2_slab.lock().unwrap();
                    match &mut *l2_guard {
                        L2HostSlab::FullLayers { .. } => {
                            // Zero NVMe! Fire async PCIe H2D directly from Host DDR5 into L1 slots
                            // while GPU executes `pf_layer`'s attention!
                            let cap_submit = pf_misses.len().min(PF_BOUNCE_SLOTS);
                            let mut submitted = 0u64;
                            let mut h2d_bytes = 0u64;
                            for &(e_usize, key, ext) in pf_misses.iter().take(cap_submit) {
                                // Stop immediately if a real doorbell arrived!
                                if db.host_ref().req_seq.load(Ordering::Acquire) != last_seq {
                                    break;
                                }
                                let len = ext.aligned_len as usize;
                                let Some(src) =
                                    l2_guard.full_layer_expert_ptr(pf_layer, ext.aligned_off, len)
                                else {
                                    continue;
                                };
                                let Some(ev) = l1_cache.insert_pinned(key) else {
                                    break;
                                };
                                if let Some(ev_k) = ev.evicted_key {
                                    counters.evictions.fetch_add(1, Ordering::Relaxed);
                                    if (ev_k as usize) < gpu_synced_slot.len() {
                                        gpu_synced_slot[ev_k as usize] = NOT_SYNCED_SLOT;
                                    }
                                }
                                if ev.ghost_promoted {
                                    counters.ghost_promotions.fetch_add(1, Ordering::Relaxed);
                                }
                                let ok = unsafe {
                                    s_h2d.htod_async(l1_slab.slot_dev_ptr(ev.slot), src, len)
                                };
                                l1_cache.unpin(ev.slot);
                                if ok.is_ok() {
                                    pf_h2d_pending = true;
                                    submitted += 1;
                                    h2d_bytes += len as u64;
                                    completed_pf_tag[e_usize] = pf_seq;
                                }
                            }
                            if submitted > 0 {
                                counters
                                    .lookahead_submitted
                                    .fetch_add(submitted, Ordering::Relaxed);
                                counters.l2_hits.fetch_add(submitted, Ordering::Relaxed);
                                counters.h2d_bytes.fetch_add(h2d_bytes, Ordering::Relaxed);
                            }
                        }
                        L2HostSlab::CacheSlots {
                            buf,
                            slot_stride_bytes,
                            cache,
                            ..
                        } => {
                            // First serve any L2 hits via async H2D, then submit L3 NVMe reads for L2 misses!
                            let stride = *slot_stride_bytes;
                            let base_host = buf.as_mut_ptr();
                            let mut l2_pins = Vec::new();
                            let mut l2_hits_pf = 0u64;
                            let mut h2d_bytes = 0u64;
                            let mut l3_cands = Vec::new();
                            for &(e_usize, key, ext) in pf_misses.iter().take(PF_BOUNCE_SLOTS) {
                                if db.host_ref().req_seq.load(Ordering::Acquire) != last_seq {
                                    break;
                                }
                                if let CacheLookup::Hit { slot: l2_slot } =
                                    cache.access_and_pin(key)
                                {
                                    l2_pins.push(l2_slot);
                                    if let Some(ev) = l1_cache.insert_pinned(key) {
                                        if let Some(ev_k) = ev.evicted_key {
                                            counters.evictions.fetch_add(1, Ordering::Relaxed);
                                            if (ev_k as usize) < gpu_synced_slot.len() {
                                                gpu_synced_slot[ev_k as usize] = NOT_SYNCED_SLOT;
                                            }
                                        }
                                        if ev.ghost_promoted {
                                            counters
                                                .ghost_promotions
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                        let len = ext.aligned_len as usize;
                                        let src = unsafe {
                                            base_host.add(l2_slot * stride) as *const u8
                                        };
                                        let ok = unsafe {
                                            s_h2d.htod_async(
                                                l1_slab.slot_dev_ptr(ev.slot),
                                                src,
                                                len,
                                            )
                                        };
                                        l1_cache.unpin(ev.slot);
                                        if ok.is_ok() {
                                            pf_h2d_pending = true;
                                            l2_hits_pf += 1;
                                            h2d_bytes += len as u64;
                                            completed_pf_tag[e_usize] = pf_seq;
                                        }
                                    }
                                } else {
                                    l3_cands.push((e_usize, key, ext));
                                }
                            }
                            if !l2_pins.is_empty() {
                                // Sync H2D before unpinning L2 slots so L2 cannot be evicted mid-DMA.
                                let _ = s_h2d.synchronize();
                                pf_h2d_pending = false;
                                cache.unpin_batch(&l2_pins);
                                counters
                                    .lookahead_submitted
                                    .fetch_add(l2_hits_pf, Ordering::Relaxed);
                                counters.l2_hits.fetch_add(l2_hits_pf, Ordering::Relaxed);
                                counters.h2d_bytes.fetch_add(h2d_bytes, Ordering::Relaxed);
                            }
                            drop(l2_guard);
                            if let Some(qos_eng) = qos {
                                submit_l3_prefetches(
                                    pf_layer,
                                    &l3_cands,
                                    qos_eng,
                                    pf_bounce_pool,
                                    &mut pf_bounce_busy,
                                    &mut inflight_pf,
                                    counters,
                                    db,
                                    last_seq,
                                );
                            }
                        }
                        L2HostSlab::SplitColdLayers { .. } => {}
                        L2HostSlab::Disabled => {
                            drop(l2_guard);
                            if let Some(qos_eng) = qos {
                                submit_l3_prefetches(
                                    pf_layer,
                                    &pf_misses,
                                    qos_eng,
                                    pf_bounce_pool,
                                    &mut pf_bounce_busy,
                                    &mut inflight_pf,
                                    counters,
                                    db,
                                    last_seq,
                                );
                            }
                        }
                    }
                }
            }
            continue;
        }

        // 5. Idle backoff (only sleep when no in-flight prefetches are waiting to be promoted!).
        if !inflight_pf.is_empty() {
            std::hint::spin_loop();
            continue;
        }
        let idle = last_active.elapsed();
        if idle < SPIN_WINDOW {
            std::hint::spin_loop();
        } else if idle < Duration::from_millis(50) {
            std::thread::sleep(Duration::from_micros(50));
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    // Drain any in-flight NVMe handles before dropping `pf_bounce_pool` (prevents DMA into freed RAM!).
    for pf in inflight_pf.drain(..) {
        let _ = pf.handle.wait();
    }
    for (_, h) in stale_pf.drain(..) {
        let _ = h.wait();
    }
    if pf_h2d_pending {
        let _ = s_h2d.synchronize();
    }
    l1_cache.unpin_all();
    *l1_stats_shadow.lock().unwrap() = l1_cache.stats();
}

#[allow(clippy::too_many_arguments)]
fn submit_l3_prefetches(
    pf_layer: usize,
    cands: &[(usize, ExpertKey, ExpertExtent)],
    qos_eng: &DualQosEngine,
    pf_bounce_pool: &mut [PinnedHostBuf],
    pf_bounce_busy: &mut [bool],
    inflight_pf: &mut Vec<InflightPfRead>,
    counters: &DoorbellCounters,
    db: &MappedDoorbell,
    last_seq: u64,
) {
    let mut submitted = 0u64;
    for &(_e_usize, key, ext) in cands.iter().take(MAX_L3_PF_PER_LAYER) {
        if db.host_ref().req_seq.load(Ordering::Acquire) != last_seq {
            break;
        }
        let Some(bi) = pf_bounce_busy.iter().position(|&busy| !busy) else {
            break;
        };
        let len = ext.aligned_len as usize;
        let dst = pf_bounce_pool[bi].as_mut_ptr();
        if let Ok(handle) = unsafe { qos_eng.submit_bulk_raw(ext.file_idx, ext.aligned_off, len, dst) }
        {
            pf_bounce_busy[bi] = true;
            inflight_pf.push(InflightPfRead {
                layer_id: pf_layer,
                key,
                ext,
                bounce_idx: bi,
                handle,
            });
            submitted += 1;
        }
    }
    if submitted > 0 {
        counters
            .lookahead_submitted
            .fetch_add(submitted, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
fn service_misses_phase_a_split(
    layer_id: usize,
    items: &[(u32, ExpertKey, usize, ExpertExtent)],
    qos: Option<&DualQosEngine>,
    l1_slab: &L1VramSlab,
    l2_slab: &Mutex<L2HostSlab>,
    s_h2d: &H2dStream,
    bounce_pool: &mut [PinnedHostBuf],
    verify_xxh64: bool,
    counters: &DoorbellCounters,
    down_copies: &mut Vec<(u64, *const u8, usize)>,
    l2_pins_out: &mut Vec<usize>,
) -> Result<()> {
    let mut l2_guard = l2_slab.lock().unwrap();
    match &mut *l2_guard {
        L2HostSlab::FullLayers { .. } => {
            let mut h2d_bytes = 0u64;
            for &(_eid, _key, l1_slot, ext) in items {
                let len = ext.aligned_len as usize;
                let (gu_len, dn_off, dn_len) = split_gu_dn_ranges(&ext).unwrap();
                let src = l2_guard
                    .full_layer_expert_ptr(layer_id, ext.aligned_off, len)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "L2 FullLayers missing L{layer_id} off={} len={len}",
                            ext.aligned_off
                        )
                    })?;
                let dst = l1_slab.slot_dev_ptr(l1_slot);
                unsafe {
                    s_h2d.htod_async(dst, src, gu_len)?;
                }
                down_copies.push((dst + dn_off as u64, unsafe { src.add(dn_off) }, dn_len));
                h2d_bytes += (gu_len + dn_len) as u64;
            }
            counters.l2_hits.fetch_add(items.len() as u64, Ordering::Relaxed);
            counters.h2d_bytes.fetch_add(h2d_bytes, Ordering::Relaxed);
            Ok(())
        }
        L2HostSlab::CacheSlots {
            buf,
            slot_stride_bytes,
            cache,
            ..
        } => {
            let qos_eng = qos.ok_or_else(|| {
                anyhow::anyhow!("L2 CacheSlots requires DualQosEngine for L3 NVMe misses")
            })?;
            let stride = *slot_stride_bytes;
            let base_host = buf.as_mut_ptr();
            let mut pending_l3: Vec<(usize, usize, ExpertExtent, BulkReadHandle)> = Vec::new();
            let mut l2_hits = 0u64;
            let mut h2d_bytes = 0u64;

            for &(_eid, key, l1_slot, ext) in items {
                let len = ext.aligned_len as usize;
                let (gu_len, dn_off, dn_len) = split_gu_dn_ranges(&ext).unwrap();
                match cache.access_and_pin(key) {
                    CacheLookup::Hit { slot: l2_slot } => {
                        l2_pins_out.push(l2_slot);
                        l2_hits += 1;
                        let src = unsafe { base_host.add(l2_slot * stride) as *const u8 };
                        let dst = l1_slab.slot_dev_ptr(l1_slot);
                        unsafe {
                            s_h2d.htod_async(dst, src, gu_len)?;
                        }
                        down_copies.push((dst + dn_off as u64, unsafe { src.add(dn_off) }, dn_len));
                        h2d_bytes += (gu_len + dn_len) as u64;
                    }
                    CacheLookup::Miss => {
                        let ev = cache.insert_pinned(key).ok_or_else(|| {
                            anyhow::anyhow!("L2 S3-FIFO exhausted all slots on L{layer_id}")
                        })?;
                        l2_pins_out.push(ev.slot);
                        let dst = unsafe { base_host.add(ev.slot * stride) };
                        let h = unsafe {
                            qos_eng.submit_bulk_raw(ext.file_idx, ext.aligned_off, len, dst)?
                        };
                        pending_l3.push((l1_slot, ev.slot, ext, h));
                    }
                }
            }

            let mut l3_bytes = 0u64;
            let l3_count = pending_l3.len() as u64;
            for (l1_slot, l2_slot, ext, handle) in pending_l3 {
                handle.wait()?;
                let len = ext.aligned_len as usize;
                let (gu_len, dn_off, dn_len) = split_gu_dn_ranges(&ext).unwrap();
                let src = unsafe { base_host.add(l2_slot * stride) as *const u8 };
                if verify_xxh64 {
                    verify_extent_xxh64(layer_id, ext, src, len)?;
                }
                let dst = l1_slab.slot_dev_ptr(l1_slot);
                unsafe {
                    s_h2d.htod_async(dst, src, gu_len)?;
                }
                down_copies.push((dst + dn_off as u64, unsafe { src.add(dn_off) }, dn_len));
                l3_bytes += len as u64;
                h2d_bytes += (gu_len + dn_len) as u64;
            }
            if l2_hits > 0 {
                counters.l2_hits.fetch_add(l2_hits, Ordering::Relaxed);
            }
            if l3_count > 0 {
                counters.l3_nvme_reads.fetch_add(l3_count, Ordering::Relaxed);
                counters.l3_nvme_bytes.fetch_add(l3_bytes, Ordering::Relaxed);
            }
            counters.h2d_bytes.fetch_add(h2d_bytes, Ordering::Relaxed);
            Ok(())
        }
        L2HostSlab::SplitColdLayers { .. } => Ok(()),
        L2HostSlab::Disabled => {
            drop(l2_guard);
            let qos_eng = qos.ok_or_else(|| {
                anyhow::anyhow!("L2 Disabled requires DualQosEngine for L3 NVMe misses")
            })?;
            ensure!(
                items.len() <= bounce_pool.len(),
                "MoEpic split requires items ({}) <= bounce_pool ({})",
                items.len(),
                bounce_pool.len()
            );
            let mut inflight: Vec<(usize, usize, ExpertExtent, BulkReadHandle)> =
                Vec::with_capacity(items.len());
            for (bi, &(_eid, _key, l1_slot, ext)) in items.iter().enumerate() {
                let len = ext.aligned_len as usize;
                let dst = bounce_pool[bi].as_mut_ptr();
                let h = unsafe {
                    qos_eng.submit_bulk_raw(ext.file_idx, ext.aligned_off, len, dst)?
                };
                inflight.push((bi, l1_slot, ext, h));
            }
            let mut l3_bytes = 0u64;
            let mut h2d_bytes = 0u64;
            let l3_reads = inflight.len() as u64;
            for (bi, l1_slot, ext, handle) in inflight {
                handle.wait()?;
                let len = ext.aligned_len as usize;
                let (gu_len, dn_off, dn_len) = split_gu_dn_ranges(&ext).unwrap();
                let src = bounce_pool[bi].as_ptr();
                if verify_xxh64 {
                    verify_extent_xxh64(layer_id, ext, src, len)?;
                }
                let dst = l1_slab.slot_dev_ptr(l1_slot);
                unsafe {
                    s_h2d.htod_async(dst, src, gu_len)?;
                }
                down_copies.push((dst + dn_off as u64, unsafe { src.add(dn_off) }, dn_len));
                l3_bytes += len as u64;
                h2d_bytes += (gu_len + dn_len) as u64;
            }
            counters.l3_nvme_reads.fetch_add(l3_reads, Ordering::Relaxed);
            counters.l3_nvme_bytes.fetch_add(l3_bytes, Ordering::Relaxed);
            counters.h2d_bytes.fetch_add(h2d_bytes, Ordering::Relaxed);
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn service_misses(
    layer_id: usize,
    items: &[(u32, ExpertKey, usize, ExpertExtent)],
    qos: Option<&DualQosEngine>,
    l1_slab: &L1VramSlab,
    l2_slab: &Mutex<L2HostSlab>,
    s_h2d: &H2dStream,
    bounce_pool: &mut [PinnedHostBuf],
    verify_xxh64: bool,
    counters: &DoorbellCounters,
) -> Result<()> {
    let mut l2_guard = l2_slab.lock().unwrap();
    match &mut *l2_guard {
        L2HostSlab::FullLayers { .. } => {
            let mut h2d_bytes = 0u64;
            for &(_eid, _key, l1_slot, ext) in items {
                let len = ext.aligned_len as usize;
                let src = l2_guard
                    .full_layer_expert_ptr(layer_id, ext.aligned_off, len)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "L2 FullLayers missing L{layer_id} off={} len={len}",
                            ext.aligned_off
                        )
                    })?;
                unsafe {
                    s_h2d.htod_async(l1_slab.slot_dev_ptr(l1_slot), src, len)?;
                }
                h2d_bytes += len as u64;
            }
            s_h2d.synchronize()?;
            counters
                .l2_hits
                .fetch_add(items.len() as u64, Ordering::Relaxed);
            counters.h2d_bytes.fetch_add(h2d_bytes, Ordering::Relaxed);
            Ok(())
        }
        L2HostSlab::CacheSlots {
            buf,
            slot_stride_bytes,
            cache,
            ..
        } => {
            let qos_eng = qos.ok_or_else(|| {
                anyhow::anyhow!("L2 CacheSlots requires DualQosEngine for L3 NVMe misses")
            })?;
            let stride = *slot_stride_bytes;
            let base_host = buf.as_mut_ptr();
            let mut l2_pins: Vec<usize> = Vec::with_capacity(items.len());
            let mut pending_l3: Vec<(usize, usize, ExpertExtent, BulkReadHandle)> = Vec::new();
            let mut l2_hits = 0u64;
            let mut h2d_bytes = 0u64;

            for &(_eid, key, l1_slot, ext) in items {
                let len = ext.aligned_len as usize;
                match cache.access_and_pin(key) {
                    CacheLookup::Hit { slot: l2_slot } => {
                        l2_pins.push(l2_slot);
                        l2_hits += 1;
                        let src = unsafe { base_host.add(l2_slot * stride) as *const u8 };
                        unsafe {
                            s_h2d.htod_async(l1_slab.slot_dev_ptr(l1_slot), src, len)?;
                        }
                        h2d_bytes += len as u64;
                    }
                    CacheLookup::Miss => {
                        let ev = cache.insert_pinned(key).ok_or_else(|| {
                            anyhow::anyhow!("L2 S3-FIFO exhausted all slots on L{layer_id}")
                        })?;
                        l2_pins.push(ev.slot);
                        let dst = unsafe { base_host.add(ev.slot * stride) };
                        let h = unsafe {
                            qos_eng.submit_bulk_raw(ext.file_idx, ext.aligned_off, len, dst)?
                        };
                        pending_l3.push((l1_slot, ev.slot, ext, h));
                    }
                }
            }

            let mut l3_bytes = 0u64;
            let l3_count = pending_l3.len() as u64;
            for (l1_slot, l2_slot, ext, handle) in pending_l3 {
                handle.wait()?;
                let len = ext.aligned_len as usize;
                let src = unsafe { base_host.add(l2_slot * stride) as *const u8 };
                if verify_xxh64 {
                    verify_extent_xxh64(layer_id, ext, src, len)?;
                }
                unsafe {
                    s_h2d.htod_async(l1_slab.slot_dev_ptr(l1_slot), src, len)?;
                }
                l3_bytes += len as u64;
                h2d_bytes += len as u64;
            }

            s_h2d.synchronize()?;
            cache.unpin_batch(&l2_pins);
            if l2_hits > 0 {
                counters.l2_hits.fetch_add(l2_hits, Ordering::Relaxed);
            }
            if l3_count > 0 {
                counters
                    .l3_nvme_reads
                    .fetch_add(l3_count, Ordering::Relaxed);
                counters
                    .l3_nvme_bytes
                    .fetch_add(l3_bytes, Ordering::Relaxed);
            }
            counters.h2d_bytes.fetch_add(h2d_bytes, Ordering::Relaxed);
            Ok(())
        }
        L2HostSlab::SplitColdLayers { .. } => Ok(()),
        L2HostSlab::Disabled => {
            drop(l2_guard);
            let qos_eng = qos.ok_or_else(|| {
                anyhow::anyhow!("L2 Disabled requires DualQosEngine for L3 NVMe misses")
            })?;
            ensure!(
                !bounce_pool.is_empty(),
                "moe_tier: bounce_pool empty on L3 NVMe path"
            );
            let wave_cap = bounce_pool.len();
            let mut l3_reads = 0u64;
            let mut l3_bytes = 0u64;
            let mut h2d_bytes = 0u64;

            for wave in items.chunks(wave_cap) {
                let mut inflight: Vec<(usize, usize, ExpertExtent, BulkReadHandle)> =
                    Vec::with_capacity(wave.len());
                for (bi, &(_eid, _key, l1_slot, ext)) in wave.iter().enumerate() {
                    let len = ext.aligned_len as usize;
                    let dst = bounce_pool[bi].as_mut_ptr();
                    let h = unsafe {
                        qos_eng.submit_bulk_raw(ext.file_idx, ext.aligned_off, len, dst)?
                    };
                    inflight.push((bi, l1_slot, ext, h));
                }
                for (bi, l1_slot, ext, handle) in inflight {
                    handle.wait()?;
                    let len = ext.aligned_len as usize;
                    let src = bounce_pool[bi].as_ptr();
                    if verify_xxh64 {
                        verify_extent_xxh64(layer_id, ext, src, len)?;
                    }
                    unsafe {
                        s_h2d.htod_async(l1_slab.slot_dev_ptr(l1_slot), src, len)?;
                    }
                    l3_reads += 1;
                    l3_bytes += len as u64;
                    h2d_bytes += len as u64;
                }
                // Must sync `s_h2d` before the next wave overwrites `bounce_pool` (and on the final
                // wave before releasing `ack_seq`).
                s_h2d.synchronize()?;
            }

            counters
                .l3_nvme_reads
                .fetch_add(l3_reads, Ordering::Relaxed);
            counters
                .l3_nvme_bytes
                .fetch_add(l3_bytes, Ordering::Relaxed);
            counters.h2d_bytes.fetch_add(h2d_bytes, Ordering::Relaxed);
            Ok(())
        }
    }
}

fn verify_extent_xxh64(layer_id: usize, ext: ExpertExtent, ptr: *const u8, len: usize) -> Result<()> {
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    for mi in 0..ext.n_mats as usize {
        let m = ext.mats[mi];
        if m.skip_xxh64 {
            continue;
        }
        let b0 = m.buf_byte_off as usize;
        let b1 = b0 + m.byte_len as usize;
        ensure!(
            b1 <= slice.len(),
            "moe_tier L{layer_id} mat {mi}: slice out of bounds ({b1} > {})",
            slice.len()
        );
        let got = xxh64(&slice[b0..b1], 0);
        ensure!(
            got == m.weight_xxh64,
            "moe_tier L{layer_id} mat {mi}: streamed XXH64 mismatch ({got:#018x} != {:#018x})",
            m.weight_xxh64
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn doorbell_abi_layout_matches_cuda_header() {
        assert_eq!(MAX_DOORBELL_EXPERTS, 1024);
        assert_eq!(offset_of!(TierDoorbell, req_seq), 0);
        assert_eq!(offset_of!(TierDoorbell, gpu_seq), 8);
        assert_eq!(offset_of!(TierDoorbell, layer_id), 16);
        assert_eq!(offset_of!(TierDoorbell, n_req), 20);
        assert_eq!(offset_of!(TierDoorbell, ack_seq), 64);
        assert_eq!(offset_of!(TierDoorbell, n_patches), 72);
        assert_eq!(offset_of!(TierDoorbell, abort_flag), 76);
        assert_eq!(offset_of!(TierDoorbell, down_ack_seq), 80);
        assert_eq!(offset_of!(TierDoorbell, prefetch_seq), 128);
        assert_eq!(offset_of!(TierDoorbell, gpu_pf_seq), 136);
        assert_eq!(offset_of!(TierDoorbell, prefetch_layer_id), 144);
        assert_eq!(offset_of!(TierDoorbell, n_prefetch), 148);
        assert_eq!(offset_of!(TierDoorbell, req_experts), 192);
        assert_eq!(offset_of!(TierDoorbell, patch_eid), 192 + 4096);
        assert_eq!(offset_of!(TierDoorbell, patch_gt), 192 + 8192);
        assert_eq!(offset_of!(TierDoorbell, patch_up), 192 + 8192 + 8192);
        assert_eq!(offset_of!(TierDoorbell, patch_dn), 192 + 8192 + 16384);
        assert_eq!(offset_of!(TierDoorbell, prefetch_experts), 192 + 8192 + 24576);
        assert_eq!(size_of::<TierDoorbell>(), 192 + 8192 + 24576 + 4096);
    }

    #[test]
    fn split_gu_dn_ranges_partitions_swiglu3_and_rejects_updown2() {
        use crate::tier_io::tfp5_stream::ExpertMatrixSlice;
        let mk = |off: u32, len: u32| ExpertMatrixSlice {
            buf_byte_off: off,
            byte_len: len,
            word_count: len / 4,
            r: 512,
            c: 2048,
            rate_x2: 4,
            sc_off: 0,
            su_off: 0,
            sv_off: 0,
            weight_xxh64: 0,
            skip_xxh64: false,
        };
        let ext3 = ExpertExtent {
            file_idx: 0,
            dev_id: 0,
            aligned_off: 0,
            aligned_len: 1_507_328,
            intra_pad: 4096,
            payload_bytes: 1_500_000,
            n_mats: 3,
            mats: [mk(4096, 500_000), mk(504_096, 500_000), mk(1_004_096, 500_000)],
        };
        assert_eq!(split_gu_dn_ranges(&ext3), Some((1_004_096, 1_004_096, 500_000)));
        let ext2 = ExpertExtent { n_mats: 2, ..ext3 };
        assert_eq!(split_gu_dn_ranges(&ext2), None);
    }
}

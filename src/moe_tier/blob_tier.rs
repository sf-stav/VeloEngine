//! Format-agnostic 3-Tier MoE Expert Streaming Runtime (`BlobTierManager`) for non-TFQ5
//! formats (`EXL3` trellis, `NVFP4` OMMA / F128, etc.).
//!
//! Reuses every core primitive from `src/moe_tier/`:
//! - [`L1VramSlab`] (unified cross-layer 2 MiB-page CUDA VMM hot cache)
//! - [`S3FifoCache`] (scan-resistant pin-refcounted cache)
//! - [`L2HostSlab`] (`DiscreteFullL2` / `DiscreteTieredL2L3` on discrete GPUs; **hard-off on UMA**)
//! - [`MappedDoorbell`] / [`TierDoorbell`] (zero-rewrite CUDA graph doorbell ABI)
//! - [`check_tier_fit`] (upfront pre-flight memory fit checks; 0% resident overhead)
//! - [`OffloadSpecGovernor`] (lossless `T > 0` / `T == 0` speculation governor)
//!
//! Each non-TFQ5 family implements [`BlobExpertReader`] to stream (and optionally repack on the fly)
//! fixed-stride per-expert byte blobs directly from its existing `.safetensors` shards — zero
//! duplicate disk files and instant boot!

use super::doorbell::{
    DoorbellCounters, DoorbellStats, MappedDoorbell, MAX_DOORBELL_EXPERTS, NOT_SYNCED_SLOT,
};
use super::opts::{
    check_tier_fit, default_host_ram_reserve_bytes, default_vram_reserve_bytes, ExpertTierMode,
    MoeTierOpts, TierBudgetInputs, TierPlan, TierTopology,
};
use super::prefill_pipe::PrefillPipeStats;
use super::s3fifo::{CacheLookup, ExpertKey, S3FifoCache, S3FifoStats};
use super::slab::{align_up_usize, H2dStream, L1VramSlab, L2HostSlab, PinnedHostBuf};
use super::spec_gov::{OffloadSpecGovernor, SpecGovSnapshot};
use crate::tier_io::DIRECT_ALIGN;
use crate::vmm_arena::{VmmArena, WeightBuf};
use anyhow::{ensure, Result};
use cudarc::driver::{sys as cu, CudaDevice, CudaSlice, DevicePtr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Number of pinned host bounce buffers for parallel on-demand decode/verify L3 misses.
const BLOB_REQ_BOUNCE_SLOTS: usize = 16;

/// Max worker threads for parallel expert reads/repacks during decode misses and layer loads.
const BLOB_IO_THREADS: usize = 8;

/// Maximum NVMe bytes read during boot L1 pre-warming so cold boot stays snappy (~1–3s).
const BLOB_PREWARM_MAX_BYTES: u64 = 1536u64 << 20;

/// Spin actively for 2 ms between consecutive layers for ~1 us intra-step doorbell latency.
const BLOB_SPIN_WINDOW: Duration = Duration::from_millis(2);

/// Format-specific backing reader plugged into [`BlobTierManager`].
///
/// Every expert `(layer_pos, local_e)` occupies a fixed-size `slot_payload_bytes()` region inside
/// an aligned `slot_stride_bytes` L1/L2 slot. Up to 3 sub-offsets (`slot_sub_offs_bytes()`) are
/// emitted into `TierDoorbell::patch_{gt,up,dn}` after dividing by `offset_elem_bytes()`.
pub trait BlobExpertReader: Send + Sync + 'static {
    /// Human-readable format tag for startup/summary logs (e.g., `"exl3"`, `"nvfp4-omma"`).
    fn format_label(&self) -> &'static str;

    /// Total number of tiered MoE layers (`0..num_layers`).
    fn num_layers(&self) -> usize;

    /// Number of local experts per MoE layer (`e_local`).
    fn experts_per_layer(&self) -> usize;

    /// Exact byte size of one expert's packed payload inside a slot (<= 4 KiB-aligned slot stride).
    fn slot_payload_bytes(&self) -> usize;

    /// Byte offsets of up to 3 sub-tensors inside an expert slot, mapped to
    /// `TierDoorbell::patch_{gt,up,dn}` divided by [`Self::offset_elem_bytes`].
    ///
    /// - `EXL3` (`Naive`): `[0, off_u_tr, off_d_tr]` with `offset_elem_bytes() == 2` (`u16` words).
    /// - `NVFP4` (`Gemma-4`, `Ling-3.2`): `[0, 0, 0]` with `offset_elem_bytes() == 1` (single byte offset).
    fn slot_sub_offs_bytes(&self) -> [u64; 3];

    /// Granularity (in bytes) of the 64-bit offsets written into `patch_{gt,up,dn}` (`1`, `2`, or `4`).
    fn offset_elem_bytes(&self) -> u64 {
        1
    }

    /// Read (and optionally repack on the fly) expert `(layer_pos, local_e)` into
    /// `dst[0..self.slot_payload_bytes()]`. Must be safe to invoke concurrently from multiple
    /// threads for distinct `(layer_pos, local_e)` pairs.
    fn read_expert_into(&self, layer_pos: usize, local_e: usize, dst: &mut [u8]) -> Result<()>;

    /// Populate all `experts_per_layer()` experts of `layer_pos` into `dst` at stride `slot_stride`
    /// (`dst.len() >= experts_per_layer() * slot_stride`). Default implementation parallelizes
    /// across up to 8 scoped threads calling [`Self::read_expert_into`].
    fn read_layer_into(&self, layer_pos: usize, dst: &mut [u8], slot_stride: usize) -> Result<()> {
        let e_n = self.experts_per_layer();
        let payload = self.slot_payload_bytes();
        ensure!(
            slot_stride >= payload && dst.len() >= e_n * slot_stride,
            "BlobExpertReader::read_layer_into buffer too small ({} < {} * {})",
            dst.len(),
            e_n,
            slot_stride
        );
        let n_thr = BLOB_IO_THREADS.min(e_n).max(1);
        if n_thr == 1 {
            for e in 0..e_n {
                let off = e * slot_stride;
                self.read_expert_into(layer_pos, e, &mut dst[off..off + payload])?;
            }
            return Ok(());
        }

        let per_thr = (e_n + n_thr - 1) / n_thr;
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        std::thread::scope(|s| {
            let mut rest = &mut dst[..e_n * slot_stride];
            for tid in 0..n_thr {
                let e0 = tid * per_thr;
                if e0 >= e_n {
                    break;
                }
                let count = (e_n - e0).min(per_thr);
                let (chunk, tail) = rest.split_at_mut(count * slot_stride);
                rest = tail;
                let err_ref = &first_err;
                s.spawn(move || {
                    for i in 0..count {
                        if err_ref.lock().unwrap().is_some() {
                            return;
                        }
                        let off = i * slot_stride;
                        if let Err(err) =
                            self.read_expert_into(layer_pos, e0 + i, &mut chunk[off..off + payload])
                        {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(err);
                            }
                            return;
                        }
                    }
                });
            }
        });
        if let Some(err) = first_err.into_inner().unwrap() {
            return Err(err);
        }
        Ok(())
    }
}

/// Initial boot-prewarmed offset tables returned for each tiered MoE layer.
pub struct BlobLayerInitOffs {
    pub gt_offs: Vec<u64>,
    pub up_offs: Vec<u64>,
    pub dn_offs: Vec<u64>,
}

/// Active VRAM weight pointers granted for one layer's wide prefill forward (`BlobTidewayPipe`).
#[derive(Clone, Copy, Debug)]
pub struct BlobPrefillGrant {
    pub vram_buf_slot: usize,
    pub weights_base_ptr: u64,
    pub gt_offs_ptr: u64,
    pub up_offs_ptr: u64,
    pub dn_offs_ptr: u64,
}

/// Aggregated telemetry snapshot for [`BlobTierManager`].
#[derive(Clone, Copy, Debug)]
pub struct BlobTierStatsSnapshot {
    pub topology: TierTopology,
    pub l1_slots: usize,
    pub l1_bytes: u64,
    pub l2_bytes: u64,
    pub prefill_vram_bytes: u64,
    pub doorbell: DoorbellStats,
    pub l1_cache: S3FifoStats,
    pub prefill: PrefillPipeStats,
    pub spec_gov: SpecGovSnapshot,
}

#[inline]
pub fn compute_blob_slot_offs(
    slot: usize,
    slot_stride_bytes: usize,
    sub_offs_bytes: [u64; 3],
    offset_elem_bytes: u64,
) -> (u64, u64, u64) {
    let base = (slot as u64) * (slot_stride_bytes as u64);
    (
        (base + sub_offs_bytes[0]) / offset_elem_bytes,
        (base + sub_offs_bytes[1]) / offset_elem_bytes,
        (base + sub_offs_bytes[2]) / offset_elem_bytes,
    )
}

struct EventWrap(cu::CUevent);
unsafe impl Send for EventWrap {}
unsafe impl Sync for EventWrap {}
impl EventWrap {
    fn new() -> Result<Self> {
        let mut ev: cu::CUevent = std::ptr::null_mut();
        let r = unsafe {
            cu::cuEventCreate(&mut ev, cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
        };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS && !ev.is_null(),
            "BlobTidewayPipe: cuEventCreate failed: {r:?}"
        );
        Ok(Self(ev))
    }
    #[inline]
    fn raw(&self) -> cu::CUevent {
        self.0
    }
}
impl Drop for EventWrap {
    fn drop(&mut self) {
        unsafe {
            let _ = cu::cuEventDestroy_v2(self.0);
        }
    }
}

/// Send wrapper for a host staging slice whose exclusive access is enforced by `BlobPipeMutable`.
struct RawHostBuf(*mut u8, usize);
unsafe impl Send for RawHostBuf {}

struct IoPrefetchReq {
    layer_pos: usize,
    hslot: usize,
    dst: RawHostBuf,
}

struct IoPrefetchResp {
    layer_pos: usize,
    hslot: usize,
    res: Result<()>,
}

struct BlobPipeMutable {
    slot_layer: Vec<Option<usize>>,
    done_armed: Vec<bool>,
    host_h2d_slot: Vec<Option<usize>>,
    /// In-flight background `read_layer_into` job `(layer_pos, hslot)`.
    pending_io: Option<(usize, usize)>,
}

#[derive(Default)]
struct BlobPipeCounters {
    layers_streamed: AtomicU64,
    lookahead_hits: AtomicU64,
    bytes_h2d: AtomicU64,
    bytes_disk: AtomicU64,
}

/// Format-agnostic double-buffered whole-layer sequential prefill streamer (`BlobTidewayPipe`).
///
/// Completely bypasses L1 (and L2 S3-FIFO) during wide prefill (`M > MAX_VERIFY`):
/// - On `DiscreteFullL2`: GPU-async `H2D(L+1) || Compute(L)` via `CUevent` (zero disk reads).
/// - On L3 (`UmaSingleCopy` / `DiscreteTieredL2L3` / `DiscreteL1Ssd`): dedicated background I/O
///   thread overlaps `read_layer_into(L+1)` into the second pinned host buffer with `H2D(L)` and
///   `Compute(L)`!
struct BlobTidewayPipe {
    dev: Arc<CudaDevice>,
    reader: Arc<dyn BlobExpertReader>,
    num_layers: usize,
    slot_stride_bytes: usize,
    layer_bytes: usize,
    s_h2d: H2dStream,
    vram_bufs: Vec<WeightBuf<u32>>,
    host_bufs: Vec<PinnedHostBuf>,
    ready_ev: Vec<EventWrap>,
    done_ev: Vec<EventWrap>,
    /// Shared static offset tables for every layer (since all layers share uniform `slot_stride`).
    gt_offs: CudaSlice<u64>,
    up_offs: CudaSlice<u64>,
    dn_offs: CudaSlice<u64>,
    l2_slab: Arc<Mutex<L2HostSlab>>,
    io_tx: Option<mpsc::Sender<IoPrefetchReq>>,
    io_rx: Option<Mutex<mpsc::Receiver<IoPrefetchResp>>>,
    io_thr: Option<JoinHandle<()>>,
    state: Mutex<BlobPipeMutable>,
    counters: BlobPipeCounters,
}

unsafe impl Send for BlobTidewayPipe {}
unsafe impl Sync for BlobTidewayPipe {}

impl BlobTidewayPipe {
    fn new(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        reader: Arc<dyn BlobExpertReader>,
        slot_stride_bytes: usize,
        l2_slab: Arc<Mutex<L2HostSlab>>,
        num_vram_bufs: usize,
    ) -> Result<Self> {
        ensure!(num_vram_bufs >= 1 && num_vram_bufs <= 2);
        dev.bind_to_thread()?;

        let num_layers = reader.num_layers();
        let e_n = reader.experts_per_layer();
        let sub_offs = reader.slot_sub_offs_bytes();
        let elem_b = reader.offset_elem_bytes();
        let layer_bytes = align_up_usize(e_n * slot_stride_bytes, DIRECT_ALIGN);

        let mut gt_h = Vec::with_capacity(e_n);
        let mut up_h = Vec::with_capacity(e_n);
        let mut dn_h = Vec::with_capacity(e_n);
        for e in 0..e_n {
            let (g, u, d) = compute_blob_slot_offs(e, slot_stride_bytes, sub_offs, elem_b);
            gt_h.push(g);
            up_h.push(u);
            dn_h.push(d);
        }
        let gt_offs = dev.htod_sync_copy(&gt_h)?;
        let up_offs = dev.htod_sync_copy(&up_h)?;
        let dn_offs = dev.htod_sync_copy(&dn_h)?;

        let buf_words = layer_bytes / 4;
        let mut vram_bufs = Vec::with_capacity(num_vram_bufs);
        let mut ready_ev = Vec::with_capacity(num_vram_bufs);
        let mut done_ev = Vec::with_capacity(num_vram_bufs);
        for _ in 0..num_vram_bufs {
            vram_bufs.push(WeightBuf::<u32>::alloc_uninit(dev, arena, buf_words)?);
            ready_ev.push(EventWrap::new()?);
            done_ev.push(EventWrap::new()?);
        }

        let is_full_l2 = l2_slab.lock().unwrap().is_full_layers();
        let mut host_bufs = Vec::new();
        let mut io_tx = None;
        let mut io_rx = None;
        let mut io_thr = None;
        if !is_full_l2 {
            let n_host = if num_vram_bufs >= 2 { 2 } else { 1 };
            for _ in 0..n_host {
                host_bufs.push(PinnedHostBuf::alloc(dev, layer_bytes, true)?);
            }
            if n_host >= 2 {
                let (req_tx, req_rx) = mpsc::channel::<IoPrefetchReq>();
                let (resp_tx, resp_rx) = mpsc::channel::<IoPrefetchResp>();
                let rdr_bg = Arc::clone(&reader);
                let stride_bg = slot_stride_bytes;
                let thr = std::thread::Builder::new()
                    .name("blob-tideway-io".into())
                    .spawn(move || {
                        while let Ok(req) = req_rx.recv() {
                            let slice =
                                unsafe { std::slice::from_raw_parts_mut(req.dst.0, req.dst.1) };
                            let res = rdr_bg.read_layer_into(req.layer_pos, slice, stride_bg);
                            if resp_tx
                                .send(IoPrefetchResp {
                                    layer_pos: req.layer_pos,
                                    hslot: req.hslot,
                                    res,
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                    })?;
                io_tx = Some(req_tx);
                io_rx = Some(Mutex::new(resp_rx));
                io_thr = Some(thr);
            }
        }

        let s_h2d = H2dStream::new(dev)?;
        let n_h = host_bufs.len();
        Ok(Self {
            dev: Arc::clone(dev),
            reader,
            num_layers,
            slot_stride_bytes,
            layer_bytes,
            s_h2d,
            vram_bufs,
            host_bufs,
            ready_ev,
            done_ev,
            gt_offs,
            up_offs,
            dn_offs,
            l2_slab,
            io_tx,
            io_rx,
            io_thr,
            state: Mutex::new(BlobPipeMutable {
                slot_layer: vec![None; num_vram_bufs],
                done_armed: vec![false; num_vram_bufs],
                host_h2d_slot: vec![None; n_h],
                pending_io: None,
            }),
            counters: BlobPipeCounters::default(),
        })
    }

    fn vram_bytes(&self) -> u64 {
        self.vram_bufs.iter().map(|b| (b.len() * 4) as u64).sum()
    }

    fn num_vram_bufs(&self) -> usize {
        self.vram_bufs.len()
    }

    fn stats(&self) -> PrefillPipeStats {
        PrefillPipeStats {
            layers_streamed: self.counters.layers_streamed.load(Ordering::Relaxed),
            lookahead_hits: self.counters.lookahead_hits.load(Ordering::Relaxed),
            bytes_h2d: self.counters.bytes_h2d.load(Ordering::Relaxed),
            bytes_nvme: self.counters.bytes_disk.load(Ordering::Relaxed),
        }
    }

    fn acquire_layer(
        &self,
        layer_pos: usize,
        compute_stream: cu::CUstream,
    ) -> Result<BlobPrefillGrant> {
        self.dev.bind_to_thread()?;
        ensure!(
            layer_pos < self.num_layers,
            "BlobTidewayPipe: layer_pos {layer_pos} out of range ({})",
            self.num_layers
        );
        let n_v = self.vram_bufs.len();
        let slot = layer_pos % n_v;
        let mut st = self.state.lock().unwrap();

        let l2_full_src = {
            let g = self.l2_slab.lock().unwrap();
            g.full_layer_ptr(layer_pos)
        };

        if let Some((src_ptr, src_len)) = l2_full_src {
            if st.slot_layer[slot] == Some(layer_pos) {
                self.counters.lookahead_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                if st.done_armed[slot] {
                    unsafe {
                        let r = cu::cuStreamWaitEvent(self.s_h2d.raw(), self.done_ev[slot].raw(), 0);
                        ensure!(r == cu::CUresult::CUDA_SUCCESS, "s_h2d wait done_ev: {r:?}");
                    }
                    st.done_armed[slot] = false;
                }
                let copy_len = self.layer_bytes.min(src_len);
                unsafe {
                    self.s_h2d
                        .htod_async(self.vram_bufs[slot].device_ptr_u64(), src_ptr, copy_len)?;
                    let r = cu::cuEventRecord(self.ready_ev[slot].raw(), self.s_h2d.raw());
                    ensure!(r == cu::CUresult::CUDA_SUCCESS, "record ready_ev: {r:?}");
                }
                st.slot_layer[slot] = Some(layer_pos);
                self.counters
                    .bytes_h2d
                    .fetch_add(copy_len as u64, Ordering::Relaxed);
            }
            unsafe {
                let r = cu::cuStreamWaitEvent(compute_stream, self.ready_ev[slot].raw(), 0);
                ensure!(r == cu::CUresult::CUDA_SUCCESS, "compute wait ready_ev: {r:?}");
            }

            // Lookahead H2D `layer_pos + 1` into `other_slot`.
            let next = layer_pos + 1;
            if n_v >= 2 && next < self.num_layers {
                let next_slot = next % n_v;
                if st.slot_layer[next_slot] != Some(next) {
                    if let Some((n_ptr, n_len)) = self.l2_slab.lock().unwrap().full_layer_ptr(next)
                    {
                        if st.done_armed[next_slot] {
                            unsafe {
                                let r = cu::cuStreamWaitEvent(
                                    self.s_h2d.raw(),
                                    self.done_ev[next_slot].raw(),
                                    0,
                                );
                                ensure!(
                                    r == cu::CUresult::CUDA_SUCCESS,
                                    "s_h2d wait next done_ev: {r:?}"
                                );
                            }
                            st.done_armed[next_slot] = false;
                        }
                        let copy_len = self.layer_bytes.min(n_len);
                        unsafe {
                            self.s_h2d.htod_async(
                                self.vram_bufs[next_slot].device_ptr_u64(),
                                n_ptr,
                                copy_len,
                            )?;
                            let r =
                                cu::cuEventRecord(self.ready_ev[next_slot].raw(), self.s_h2d.raw());
                            ensure!(r == cu::CUresult::CUDA_SUCCESS, "record next ready_ev: {r:?}");
                        }
                        st.slot_layer[next_slot] = Some(next);
                        self.counters
                            .bytes_h2d
                            .fetch_add(copy_len as u64, Ordering::Relaxed);
                    }
                }
            }
        } else {
            let n_h = self.host_bufs.len();
            ensure!(n_h >= 1, "BlobTidewayPipe: no host staging buffers");
            let hslot = layer_pos % n_h;

            let mut matched_prefetch = false;
            if let Some((p_li, p_hs)) = st.pending_io.take() {
                let resp = self
                    .io_rx
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .recv()
                    .map_err(|_| anyhow::anyhow!("BlobTidewayPipe background I/O thread exited"))?;
                debug_assert_eq!(resp.layer_pos, p_li);
                debug_assert_eq!(resp.hslot, p_hs);
                resp.res?;
                if p_li == layer_pos && p_hs == hslot {
                    matched_prefetch = true;
                    self.counters.lookahead_hits.fetch_add(1, Ordering::Relaxed);
                }
            }

            if !matched_prefetch {
                if let Some(prev_vslot) = st.host_h2d_slot[hslot].take() {
                    unsafe {
                        let r = cu::cuEventSynchronize(self.ready_ev[prev_vslot].raw());
                        ensure!(r == cu::CUresult::CUDA_SUCCESS, "sync ready_ev: {r:?}");
                    }
                }
                let dst_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.host_bufs[hslot].as_ptr() as *mut u8,
                        self.host_bufs[hslot].len(),
                    )
                };
                self.reader
                    .read_layer_into(layer_pos, dst_slice, self.slot_stride_bytes)?;
                self.counters
                    .bytes_disk
                    .fetch_add(self.layer_bytes as u64, Ordering::Relaxed);
            }

            if st.done_armed[slot] {
                unsafe {
                    let r = cu::cuStreamWaitEvent(self.s_h2d.raw(), self.done_ev[slot].raw(), 0);
                    ensure!(r == cu::CUresult::CUDA_SUCCESS, "s_h2d wait done_ev: {r:?}");
                }
                st.done_armed[slot] = false;
            }
            unsafe {
                self.s_h2d.htod_async(
                    self.vram_bufs[slot].device_ptr_u64(),
                    self.host_bufs[hslot].as_ptr(),
                    self.layer_bytes,
                )?;
                let r = cu::cuEventRecord(self.ready_ev[slot].raw(), self.s_h2d.raw());
                ensure!(r == cu::CUresult::CUDA_SUCCESS, "record ready_ev: {r:?}");
                let r2 = cu::cuStreamWaitEvent(compute_stream, self.ready_ev[slot].raw(), 0);
                ensure!(r2 == cu::CUresult::CUDA_SUCCESS, "compute wait ready_ev: {r2:?}");
            }
            st.slot_layer[slot] = Some(layer_pos);
            st.host_h2d_slot[hslot] = Some(slot);
            self.counters
                .bytes_h2d
                .fetch_add(self.layer_bytes as u64, Ordering::Relaxed);

            // Launch overlapped background read+repack of `layer_pos + 1` into the OTHER host buffer!
            let next = layer_pos + 1;
            if n_h >= 2 && next < self.num_layers {
                let next_hslot = next % n_h;
                if next_hslot != hslot {
                    if let Some(tx) = self.io_tx.as_ref() {
                        if let Some(prev_vslot) = st.host_h2d_slot[next_hslot].take() {
                            unsafe {
                                let r = cu::cuEventSynchronize(self.ready_ev[prev_vslot].raw());
                                ensure!(
                                    r == cu::CUresult::CUDA_SUCCESS,
                                    "sync next_hslot ready_ev: {r:?}"
                                );
                            }
                        }
                        let dst = RawHostBuf(
                            self.host_bufs[next_hslot].as_ptr() as *mut u8,
                            self.host_bufs[next_hslot].len(),
                        );
                        tx.send(IoPrefetchReq {
                            layer_pos: next,
                            hslot: next_hslot,
                            dst,
                        })
                        .map_err(|_| anyhow::anyhow!("BlobTidewayPipe send prefetch failed"))?;
                        st.pending_io = Some((next, next_hslot));
                        self.counters
                            .bytes_disk
                            .fetch_add(self.layer_bytes as u64, Ordering::Relaxed);
                    }
                }
            }
        }

        self.counters
            .layers_streamed
            .fetch_add(1, Ordering::Relaxed);

        Ok(BlobPrefillGrant {
            vram_buf_slot: slot,
            weights_base_ptr: self.vram_bufs[slot].device_ptr_u64(),
            gt_offs_ptr: *self.gt_offs.device_ptr() as u64,
            up_offs_ptr: *self.up_offs.device_ptr() as u64,
            dn_offs_ptr: *self.dn_offs.device_ptr() as u64,
        })
    }

    fn release_layer(&self, slot: usize, compute_stream: cu::CUstream) -> Result<()> {
        let mut st = self.state.lock().unwrap();
        unsafe {
            let r = cu::cuEventRecord(self.done_ev[slot].raw(), compute_stream);
            ensure!(r == cu::CUresult::CUDA_SUCCESS, "record done_ev: {r:?}");
        }
        st.done_armed[slot] = true;
        Ok(())
    }
}

impl Drop for BlobTidewayPipe {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            if st.pending_io.take().is_some() {
                if let Some(rx) = self.io_rx.as_ref() {
                    let _ = rx.lock().unwrap().recv();
                }
            }
        }
        // Close channel first so background thread exits cleanly before host_bufs drop.
        self.io_tx.take();
        if let Some(h) = self.io_thr.take() {
            let _ = h.join();
        }
        let _ = self.s_h2d.synchronize();
    }
}

struct BlobDoorbellWorker {
    doorbell: Arc<MappedDoorbell>,
    stop: Arc<AtomicBool>,
    counters: Arc<DoorbellCounters>,
    last_error: Arc<Mutex<Option<String>>>,
    l1_stats_shadow: Arc<Mutex<S3FifoStats>>,
    thr: Option<JoinHandle<()>>,
}

impl BlobDoorbellWorker {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        dev: Arc<CudaDevice>,
        reader: Arc<dyn BlobExpertReader>,
        l1_slab: Arc<L1VramSlab>,
        l1_cache: S3FifoCache,
        gpu_synced_slot: Vec<u32>,
        l2_slab: Arc<Mutex<L2HostSlab>>,
        need_bounce: bool,
    ) -> Result<Self> {
        let doorbell = Arc::new(MappedDoorbell::alloc(&dev)?);
        let s_h2d = H2dStream::new(&dev)?;
        let mut req_bounce_pool = Vec::new();
        if need_bounce {
            let stride = l1_slab.slot_stride_bytes();
            let n_req = BLOB_REQ_BOUNCE_SLOTS.min(l1_slab.num_slots()).max(1);
            req_bounce_pool.reserve(n_req);
            for _ in 0..n_req {
                req_bounce_pool.push(PinnedHostBuf::alloc(&dev, stride, true)?);
            }
        }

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
            .name("blob-tier-db".into())
            .spawn(move || {
                crate::cpu_affinity::pin_worker();
                if let Err(e) = dev.bind_to_thread() {
                    let msg = format!("blob-tier-db bind_to_thread failed: {e}");
                    eprintln!("[moe-tier] FATAL: {msg}");
                    *err_w.lock().unwrap() = Some(msg);
                    db_w.host_ref().abort_flag.store(1, Ordering::Release);
                    return;
                }
                blob_doorbell_loop(
                    &db_w,
                    &stop_w,
                    reader.as_ref(),
                    &l1_slab,
                    l1_cache,
                    gpu_synced_slot,
                    &l2_slab,
                    &s_h2d,
                    &mut req_bounce_pool,
                    &cnt_w,
                    &err_w,
                    &st_w,
                );
            })?;

        Ok(Self {
            doorbell,
            stop,
            counters,
            last_error,
            l1_stats_shadow,
            thr: Some(thr),
        })
    }

    #[inline]
    fn dev_ptr(&self) -> u64 {
        self.doorbell.dev_ptr()
    }

    #[inline]
    fn counters(&self) -> DoorbellStats {
        self.counters.snapshot()
    }

    #[inline]
    fn l1_stats(&self) -> S3FifoStats {
        *self.l1_stats_shadow.lock().unwrap()
    }

    #[inline]
    fn last_error(&self) -> Option<String> {
        self.last_error.lock().unwrap().clone()
    }
}

impl Drop for BlobDoorbellWorker {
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

#[allow(clippy::too_many_arguments)]
fn blob_doorbell_loop(
    db: &MappedDoorbell,
    stop: &AtomicBool,
    reader: &dyn BlobExpertReader,
    l1_slab: &L1VramSlab,
    mut l1_cache: S3FifoCache,
    mut gpu_synced_slot: Vec<u32>,
    l2_slab: &Mutex<L2HostSlab>,
    s_h2d: &H2dStream,
    req_bounce_pool: &mut [PinnedHostBuf],
    counters: &DoorbellCounters,
    last_error: &Mutex<Option<String>>,
    l1_stats_shadow: &Mutex<S3FifoStats>,
) {
    let num_layers = reader.num_layers();
    let experts_per_layer = reader.experts_per_layer();
    let payload_bytes = reader.slot_payload_bytes();
    let slot_stride = l1_slab.slot_stride_bytes();
    let sub_offs = reader.slot_sub_offs_bytes();
    let elem_bytes = reader.offset_elem_bytes();

    let mut last_seq: u64 = 0;
    let mut last_pf_seq: u64 = 0;
    let mut last_active = Instant::now();
    let mut prev_layer_pins: Vec<usize> = Vec::with_capacity(experts_per_layer);
    let mut seen_eid: Vec<u64> = vec![0u64; experts_per_layer];
    let mut pf_seen_eid: Vec<u64> = vec![0u64; experts_per_layer];
    let mut misses: Vec<(u32, ExpertKey, usize)> = Vec::with_capacity(experts_per_layer);
    let mut patches: Vec<(u32, u64, u64, u64)> = Vec::with_capacity(experts_per_layer);
    let mut disk_misses: Vec<(ExpertKey, usize, usize)> = Vec::with_capacity(experts_per_layer);
    let mut l2_pins: Vec<usize> = Vec::with_capacity(experts_per_layer);

    // Pre-attention lookahead (Cacheline 2) state — 0-ULP guaranteed via `gpu_synced_slot`.
    let mut pf_h2d_pending = false;
    let mut pf_l2_pins: Vec<usize> = Vec::with_capacity(16);
    let mut last_pf_layer: usize = usize::MAX;
    let mut last_pf_tag: u64 = 0;
    let mut predicted_tag: Vec<u64> = vec![0u64; experts_per_layer];
    let mut completed_pf_tag: Vec<u64> = vec![0u64; experts_per_layer];

    while !stop.load(Ordering::Relaxed) {
        let req_seq = db.host_ref().req_seq.load(Ordering::Acquire);
        if req_seq == last_seq {
            // Check Cacheline 2 fire-and-forget pre-attention lookahead prefetch!
            let pf_seq = db.host_ref().prefetch_seq.load(Ordering::Acquire);
            if pf_seq != last_pf_seq {
                last_pf_seq = pf_seq;
                last_active = Instant::now();
                let hdr = db.host_ref();
                let pf_layer = (hdr.prefetch_layer_id & !(1u32 << 31)) as usize;
                let n_pf = (hdr.n_prefetch as usize).min(MAX_DOORBELL_EXPERTS);
                if pf_layer < num_layers && n_pf > 0 {
                    counters.lookahead_calls.fetch_add(1, Ordering::Relaxed);
                    last_pf_tag = last_pf_tag.wrapping_add(1).max(1);
                    last_pf_layer = pf_layer;
                    let mut pf_eids: Vec<(u32, ExpertKey, usize)> = Vec::new();
                    for i in 0..n_pf {
                        let eid = hdr.prefetch_experts[i];
                        let e_u = eid as usize;
                        if e_u >= experts_per_layer || pf_seen_eid[e_u] == pf_seq {
                            continue;
                        }
                        pf_seen_eid[e_u] = pf_seq;
                        predicted_tag[e_u] = last_pf_tag;
                        let key = (pf_layer * experts_per_layer + e_u) as ExpertKey;
                        if l1_cache.peek(key).is_none() {
                            pf_eids.push((eid, key, e_u));
                        }
                    }
                    // Prefetch cold experts into unpinned L1 slots (L2 async H2D or bounded L3 read).
                    let mut l3_pf: Vec<(u32, ExpertKey, usize)> = Vec::new();
                    for (eid, key, e_u) in pf_eids {
                        // Preempt immediately if real `req_seq` arrived!
                        if db.host_ref().req_seq.load(Ordering::Acquire) != last_seq {
                            break;
                        }
                        let mut l2 = l2_slab.lock().unwrap();
                        let l2_src: Option<*const u8> = match &mut *l2 {
                            L2HostSlab::FullLayers { .. } => l2.full_layer_expert_ptr(
                                pf_layer,
                                (e_u * slot_stride) as u64,
                                payload_bytes,
                            ),
                            L2HostSlab::CacheSlots {
                                buf,
                                slot_stride_bytes: l2_stride,
                                cache,
                                ..
                            } => match cache.access_and_pin(key) {
                                CacheLookup::Hit { slot } => {
                                    pf_l2_pins.push(slot);
                                    Some(unsafe { buf.as_ptr().add(slot * *l2_stride) })
                                }
                                CacheLookup::Miss => None,
                            },
                            L2HostSlab::Disabled | L2HostSlab::SplitColdLayers { .. } => None,
                        };
                        drop(l2);
                        if let Some(src_ptr) = l2_src {
                            if let Some(ev) = l1_cache.insert_pinned(key) {
                                l1_cache.unpin(ev.slot);
                                if let Some(ev_k) = ev.evicted_key {
                                    counters.evictions.fetch_add(1, Ordering::Relaxed);
                                    if (ev_k as usize) < gpu_synced_slot.len() {
                                        gpu_synced_slot[ev_k as usize] = NOT_SYNCED_SLOT;
                                    }
                                }
                                let dst_dev = l1_slab.slot_dev_ptr(ev.slot);
                                if unsafe { s_h2d.htod_async(dst_dev, src_ptr, payload_bytes) }.is_ok() {
                                    pf_h2d_pending = true;
                                    completed_pf_tag[e_u] = last_pf_tag;
                                    counters.lookahead_submitted.fetch_add(1, Ordering::Relaxed);
                                    counters.l2_hits.fetch_add(1, Ordering::Relaxed);
                                    counters.h2d_bytes.fetch_add(payload_bytes as u64, Ordering::Relaxed);
                                }
                            }
                        } else if l3_pf.len() < req_bounce_pool.len().min(8) {
                            l3_pf.push((eid, key, e_u));
                        }
                    }
                    // Bounded L3 lookahead reads (overlapped with GPU attention; aborts between experts on `req_seq`).
                    if !l3_pf.is_empty() && !req_bounce_pool.is_empty() {
                        if pf_h2d_pending {
                            let _ = s_h2d.synchronize();
                            pf_h2d_pending = false;
                        }
                        for (bi, &(_eid, key, e_u)) in l3_pf.iter().enumerate() {
                            if db.host_ref().req_seq.load(Ordering::Acquire) != last_seq {
                                break;
                            }
                            let dst = &mut req_bounce_pool[bi].as_mut_slice()[..payload_bytes];
                            if reader.read_expert_into(pf_layer, e_u, dst).is_ok() {
                                if let Some(ev) = l1_cache.insert_pinned(key) {
                                    l1_cache.unpin(ev.slot);
                                    if let Some(ev_k) = ev.evicted_key {
                                        counters.evictions.fetch_add(1, Ordering::Relaxed);
                                        if (ev_k as usize) < gpu_synced_slot.len() {
                                            gpu_synced_slot[ev_k as usize] = NOT_SYNCED_SLOT;
                                        }
                                    }
                                    let dst_dev = l1_slab.slot_dev_ptr(ev.slot);
                                    if unsafe {
                                        s_h2d.htod_async(
                                            dst_dev,
                                            req_bounce_pool[bi].as_ptr(),
                                            payload_bytes,
                                        )
                                    }
                                    .is_ok()
                                    {
                                        pf_h2d_pending = true;
                                        completed_pf_tag[e_u] = last_pf_tag;
                                        counters.lookahead_submitted.fetch_add(1, Ordering::Relaxed);
                                        counters.l3_nvme_reads.fetch_add(1, Ordering::Relaxed);
                                        counters.l3_nvme_bytes.fetch_add(payload_bytes as u64, Ordering::Relaxed);
                                        counters.h2d_bytes.fetch_add(payload_bytes as u64, Ordering::Relaxed);
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if last_active.elapsed() < BLOB_SPIN_WINDOW {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
            continue;
        }

        let t0 = Instant::now();
        last_active = t0;
        last_seq = req_seq;

        let hdr = db.host_ref();
        let layer_id = (hdr.layer_id & !(1u32 << 31)) as usize;
        let n_req = (hdr.n_req as usize).min(MAX_DOORBELL_EXPERTS);

        // Stream-order invariant: previous layer's MoE GEMMs completed before this doorbell ran.
        if !prev_layer_pins.is_empty() {
            l1_cache.unpin_batch(&prev_layer_pins);
            prev_layer_pins.clear();
        }

        misses.clear();
        patches.clear();
        disk_misses.clear();
        l2_pins.clear();

        if layer_id >= num_layers {
            let msg = format!("blob doorbell invalid layer_id={layer_id} (layers={num_layers})");
            eprintln!("[moe-tier] FATAL: {msg}");
            *last_error.lock().unwrap() = Some(msg);
            hdr.abort_flag.store(1, Ordering::Release);
            hdr.down_ack_seq.store(req_seq, Ordering::Release);
            hdr.ack_seq.store(req_seq, Ordering::Release);
            continue;
        }

        let have_pf_for_layer = last_pf_layer == layer_id && last_pf_tag != 0;
        let mut hits_this = 0u64;
        let mut pf_hits_this = 0u64;
        let mut pf_misses_this = 0u64;
        let mut pf_hidden_this = 0u64;
        for i in 0..n_req {
            let eid = hdr.req_experts[i];
            let e_usize = eid as usize;
            if e_usize >= experts_per_layer {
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
                    if gpu_synced_slot[key as usize] != slot as u32 {
                        let (g, u, d) =
                            compute_blob_slot_offs(slot, slot_stride, sub_offs, elem_bytes);
                        patches.push((eid, g, u, d));
                        gpu_synced_slot[key as usize] = slot as u32;
                    }
                }
                CacheLookup::Miss => {
                    if have_pf_for_layer {
                        pf_misses_this += 1;
                    }
                    misses.push((eid, key, e_usize));
                }
            }
        }
        if have_pf_for_layer {
            last_pf_layer = usize::MAX;
        }

        counters.doorbell_calls.fetch_add(1, Ordering::Relaxed);
        if hits_this > 0 {
            counters.l1_hits.fetch_add(hits_this, Ordering::Relaxed);
        }
        if pf_hits_this > 0 {
            counters.lookahead_hits.fetch_add(pf_hits_this, Ordering::Relaxed);
        }
        if pf_misses_this > 0 {
            counters.lookahead_misses.fetch_add(pf_misses_this, Ordering::Relaxed);
        }
        if pf_hidden_this > 0 {
            counters.lookahead_fully_hidden.fetch_add(pf_hidden_this, Ordering::Relaxed);
        }

        if misses.is_empty() {
            if pf_h2d_pending {
                if let Err(e) = s_h2d.synchronize() {
                    let msg = format!("blob prefetch H2D sync L{layer_id}: {e:#}");
                    eprintln!("[moe-tier] FATAL: {msg}");
                    *last_error.lock().unwrap() = Some(msg);
                    db.host_ref().abort_flag.store(1, Ordering::Release);
                    db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
                    db.host_ref().ack_seq.store(req_seq, Ordering::Release);
                    pf_h2d_pending = false;
                    continue;
                }
                pf_h2d_pending = false;
                if !pf_l2_pins.is_empty() {
                    if let L2HostSlab::CacheSlots { cache, .. } = &mut *l2_slab.lock().unwrap() {
                        cache.unpin_batch(&pf_l2_pins);
                    }
                    pf_l2_pins.clear();
                }
            }
            unsafe {
                let m = db.host_mut();
                let np = patches.len().min(MAX_DOORBELL_EXPERTS);
                for (idx, &(eid, g, u, d)) in patches.iter().take(np).enumerate() {
                    m.patch_eid[idx] = eid;
                    m.patch_gt[idx] = g;
                    m.patch_up[idx] = u;
                    m.patch_dn[idx] = d;
                }
                m.n_patches = np as u32;
            }
            db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
            db.host_ref().ack_seq.store(req_seq, Ordering::Release);
            counters.all_hit_calls.fetch_add(1, Ordering::Relaxed);
            counters
                .total_service_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            continue;
        }
        // Drain any async lookahead H2D before reusing `req_bounce_pool` for real cold misses.
        if pf_h2d_pending {
            let _ = s_h2d.synchronize();
            pf_h2d_pending = false;
            if !pf_l2_pins.is_empty() {
                if let L2HostSlab::CacheSlots { cache, .. } = &mut *l2_slab.lock().unwrap() {
                    cache.unpin_batch(&pf_l2_pins);
                }
                pf_l2_pins.clear();
            }
        }

        counters
            .l1_misses
            .fetch_add(misses.len() as u64, Ordering::Relaxed);

        // Allocate pinned L1 slots up front for every miss.
        let mut alloc_items: Vec<(ExpertKey, usize, usize)> = Vec::with_capacity(misses.len());
        let mut alloc_ok = true;
        for &(eid, key, e_usize) in &misses {
            let Some(ev) = l1_cache.insert_pinned(key) else {
                let msg = format!(
                    "blob L1 S3-FIFO exhausted all {} slots (pinned={}) on L{layer_id} E{eid}",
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
            let (g, u, d) = compute_blob_slot_offs(ev.slot, slot_stride, sub_offs, elem_bytes);
            patches.push((eid, g, u, d));
            gpu_synced_slot[key as usize] = ev.slot as u32;
            alloc_items.push((key, e_usize, ev.slot));
        }
        if !alloc_ok {
            continue;
        }

        // Phase 1: service any L2 Host RAM hits immediately via async PCIe H2D.
        let mut h2d_queued = false;
        let mut io_err: Option<String> = None;
        {
            let mut l2 = l2_slab.lock().unwrap();
            for &(key, e_usize, l1_slot) in &alloc_items {
                match &mut *l2 {
                    L2HostSlab::FullLayers { .. } => {
                        let off = (e_usize * slot_stride) as u64;
                        if let Some(src_ptr) = l2.full_layer_expert_ptr(layer_id, off, payload_bytes)
                        {
                            let dst_dev = l1_slab.slot_dev_ptr(l1_slot);
                            if let Err(e) = unsafe { s_h2d.htod_async(dst_dev, src_ptr, payload_bytes) }
                            {
                                io_err = Some(format!("L2 full H2D L{layer_id} E{e_usize}: {e:#}"));
                                break;
                            }
                            h2d_queued = true;
                            counters.l2_hits.fetch_add(1, Ordering::Relaxed);
                            counters
                                .h2d_bytes
                                .fetch_add(payload_bytes as u64, Ordering::Relaxed);
                        } else {
                            disk_misses.push((key, e_usize, l1_slot));
                        }
                    }
                    L2HostSlab::CacheSlots {
                        buf,
                        slot_stride_bytes: l2_stride,
                        cache,
                        ..
                    } => match cache.access_and_pin(key) {
                        CacheLookup::Hit { slot: l2_slot } => {
                            l2_pins.push(l2_slot);
                            let src_ptr = unsafe { buf.as_ptr().add(l2_slot * *l2_stride) };
                            let dst_dev = l1_slab.slot_dev_ptr(l1_slot);
                            if let Err(e) = unsafe { s_h2d.htod_async(dst_dev, src_ptr, payload_bytes) }
                            {
                                io_err = Some(format!("L2 cache H2D L{layer_id} E{e_usize}: {e:#}"));
                                break;
                            }
                            h2d_queued = true;
                            counters.l2_hits.fetch_add(1, Ordering::Relaxed);
                            counters
                                .h2d_bytes
                                .fetch_add(payload_bytes as u64, Ordering::Relaxed);
                        }
                        CacheLookup::Miss => {
                            disk_misses.push((key, e_usize, l1_slot));
                        }
                    },
                    L2HostSlab::Disabled | L2HostSlab::SplitColdLayers { .. } => {
                        disk_misses.push((key, e_usize, l1_slot));
                    }
                }
            }
        }

        // Phase 2: service remaining disk misses in parallel waves into `req_bounce_pool`.
        if io_err.is_none() && !disk_misses.is_empty() {
            if req_bounce_pool.is_empty() {
                io_err = Some("blob doorbell missing req_bounce_pool for L3 read".into());
            } else {
                let wave_cap = req_bounce_pool.len();
                for chunk in disk_misses.chunks(wave_cap) {
                    // Parallel read+repack of up to `BLOB_IO_THREADS` experts into disjoint bounce buffers.
                    let n_items = chunk.len();
                    if n_items == 1 {
                        let (_, e_usize, _) = chunk[0];
                        let dst = &mut req_bounce_pool[0].as_mut_slice()[..payload_bytes];
                        if let Err(e) = reader.read_expert_into(layer_id, e_usize, dst) {
                            io_err = Some(format!("L3 read L{layer_id} E{e_usize}: {e:#}"));
                            break;
                        }
                    } else {
                        let first_err: Mutex<Option<String>> = Mutex::new(None);
                        let n_thr = BLOB_IO_THREADS.min(n_items);
                        let per_thr = (n_items + n_thr - 1) / n_thr;
                        std::thread::scope(|s| {
                            let mut bounce_rest = &mut req_bounce_pool[..n_items];
                            for tid in 0..n_thr {
                                let i0 = tid * per_thr;
                                if i0 >= n_items {
                                    break;
                                }
                                let cnt = (n_items - i0).min(per_thr);
                                let (b_slice, b_tail) = bounce_rest.split_at_mut(cnt);
                                bounce_rest = b_tail;
                                let c_slice = &chunk[i0..i0 + cnt];
                                let err_ref = &first_err;
                                s.spawn(move || {
                                    for (bi, &(_, e_usize, _)) in c_slice.iter().enumerate() {
                                        if err_ref.lock().unwrap().is_some() {
                                            return;
                                        }
                                        let dst = &mut b_slice[bi].as_mut_slice()[..payload_bytes];
                                        if let Err(e) =
                                            reader.read_expert_into(layer_id, e_usize, dst)
                                        {
                                            let mut g = err_ref.lock().unwrap();
                                            if g.is_none() {
                                                *g = Some(format!(
                                                    "L3 read L{layer_id} E{e_usize}: {e:#}"
                                                ));
                                            }
                                            return;
                                        }
                                    }
                                });
                            }
                        });
                        if let Some(msg) = first_err.into_inner().unwrap() {
                            io_err = Some(msg);
                            break;
                        }
                    }

                    counters
                        .l3_nvme_reads
                        .fetch_add(n_items as u64, Ordering::Relaxed);
                    counters
                        .l3_nvme_bytes
                        .fetch_add((n_items * payload_bytes) as u64, Ordering::Relaxed);

                    // Populate L2 warm cache if active, and queue H2D into L1 VRAM.
                    {
                        let mut l2 = l2_slab.lock().unwrap();
                        if let L2HostSlab::CacheSlots {
                            buf,
                            slot_stride_bytes: l2_stride,
                            cache,
                            ..
                        } = &mut *l2
                        {
                            for (bi, &(key, _, _)) in chunk.iter().enumerate() {
                                if let Some(ev) = cache.insert_pinned(key) {
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            buf.as_mut_ptr().add(ev.slot * *l2_stride),
                                            payload_bytes,
                                        )
                                    };
                                    dst.copy_from_slice(
                                        &req_bounce_pool[bi].as_slice()[..payload_bytes],
                                    );
                                    cache.unpin(ev.slot);
                                }
                            }
                        }
                    }

                    for (bi, &(_, e_usize, l1_slot)) in chunk.iter().enumerate() {
                        let dst_dev = l1_slab.slot_dev_ptr(l1_slot);
                        if let Err(e) = unsafe {
                            s_h2d.htod_async(dst_dev, req_bounce_pool[bi].as_ptr(), payload_bytes)
                        } {
                            io_err = Some(format!("L3 H2D L{layer_id} E{e_usize}: {e:#}"));
                            break;
                        }
                        h2d_queued = true;
                        counters
                            .h2d_bytes
                            .fetch_add(payload_bytes as u64, Ordering::Relaxed);
                    }
                    if io_err.is_some() {
                        break;
                    }

                    // Synchronize `s_h2d` before reusing `req_bounce_pool` on the next wave (or releasing ack).
                    if let Err(e) = s_h2d.synchronize() {
                        io_err = Some(format!("L3 s_h2d sync L{layer_id}: {e:#}"));
                        break;
                    }
                    h2d_queued = false;
                }
            }
        }

        // Wait for any remaining L2 H2D transfers before releasing `ack_seq` and unpinning L2 slots.
        if io_err.is_none() && h2d_queued {
            if let Err(e) = s_h2d.synchronize() {
                io_err = Some(format!("L2 s_h2d sync L{layer_id}: {e:#}"));
            }
        }
        if !l2_pins.is_empty() {
            let mut l2 = l2_slab.lock().unwrap();
            if let L2HostSlab::CacheSlots { cache, .. } = &mut *l2 {
                cache.unpin_batch(&l2_pins);
            }
            l2_pins.clear();
        }

        if let Some(msg) = io_err {
            eprintln!("[moe-tier] FATAL: {msg}");
            *last_error.lock().unwrap() = Some(msg);
            db.host_ref().abort_flag.store(1, Ordering::Release);
            db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
            db.host_ref().ack_seq.store(req_seq, Ordering::Release);
            continue;
        }

        unsafe {
            let m = db.host_mut();
            let np = patches.len().min(MAX_DOORBELL_EXPERTS);
            for (idx, &(eid, g, u, d)) in patches.iter().take(np).enumerate() {
                m.patch_eid[idx] = eid;
                m.patch_gt[idx] = g;
                m.patch_up[idx] = u;
                m.patch_dn[idx] = d;
            }
            m.n_patches = np as u32;
        }
        db.host_ref().down_ack_seq.store(req_seq, Ordering::Release);
        db.host_ref().ack_seq.store(req_seq, Ordering::Release);

        counters
            .total_service_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        *l1_stats_shadow.lock().unwrap() = l1_cache.stats();
    }
}

/// Top-level neutral 3-tier MoE streaming runtime for non-TFQ5 families (`EXL3`, `NVFP4`, ...).
pub struct BlobTierManager {
    format_label: &'static str,
    plan: TierPlan,
    lookahead_enabled: bool,
    l1_slab: Arc<L1VramSlab>,
    l2_slab: Arc<Mutex<L2HostSlab>>,
    doorbell: BlobDoorbellWorker,
    prefill: BlobTidewayPipe,
    spec_gov: OffloadSpecGovernor,
}

impl BlobTierManager {
    /// Run hardware-aware [`check_tier_fit`] for `reader`, returning `Ok(None)` when the model
    /// stays 100% VRAM-resident (`TierTopology::ResidentVram` — zero overhead) OR
    /// `Ok(Some((manager, init_offs)))` when tiered streaming is active.
    pub fn try_init(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        reader: Arc<dyn BlobExpertReader>,
        top_k: usize,
        vram_reserve_override: Option<u64>,
        opts: &MoeTierOpts,
    ) -> Result<Option<(Arc<Self>, Vec<BlobLayerInitOffs>)>> {
        let num_layers = reader.num_layers();
        let experts_per_layer = reader.experts_per_layer();
        if opts.mode == ExpertTierMode::Vram || num_layers == 0 || experts_per_layer == 0 {
            return Ok(None);
        }

        let t0 = Instant::now();
        let payload_bytes = reader.slot_payload_bytes();
        let slot_stride_bytes = align_up_usize(payload_bytes, DIRECT_ALIGN);
        let max_layer_bytes = align_up_usize(experts_per_layer * slot_stride_bytes, DIRECT_ALIGN);
        let total_moe_bytes = (num_layers as u64) * (max_layer_bytes as u64);

        dev.bind_to_thread()?;
        let is_uma = crate::memwatch::is_integrated_uma();
        let (free_vram, total_vram) = if is_uma {
            let avail = crate::memwatch::mem_available_bytes().unwrap_or(64u64 << 30);
            (avail, avail)
        } else {
            crate::memwatch::device_mem_info().unwrap_or((16u64 << 30, 16u64 << 30))
        };
        let free_host_ram = crate::memwatch::mem_available_bytes().unwrap_or(free_vram);

        let inp = TierBudgetInputs {
            is_uma,
            free_vram_bytes: free_vram,
            total_vram_bytes: total_vram,
            free_host_ram_bytes: free_host_ram,
            total_moe_bytes,
            num_layers,
            experts_per_layer,
            slot_stride_bytes,
            max_layer_bytes,
            vram_reserve_bytes: vram_reserve_override
                .unwrap_or_else(|| default_vram_reserve_bytes(is_uma, total_vram)),
            host_ram_reserve_bytes: default_host_ram_reserve_bytes(),
        };

        let plan = check_tier_fit(opts, &inp)?;
        if !plan.is_tiered() {
            return Ok(None);
        }

        // 1. Allocate L1 VRAM VMM slab.
        let l1_slab = Arc::new(L1VramSlab::alloc(
            dev,
            arena,
            plan.l1_slots,
            slot_stride_bytes,
        )?);
        let total_keys = num_layers * experts_per_layer;
        let mut l1_cache = S3FifoCache::new(plan.l1_slots, total_keys);

        // 2. Allocate L2 Host DDR5 slab (discrete GPUs ONLY; strictly Disabled on UMA!).
        // Pipelined boot: overlap `PinnedHostBuf::alloc` (`mmap + cuMemHostRegister`) for layer
        // `li + 1` with parallel 8-thread `read_layer_into` of layer `li`, cutting 141 GiB EXL3
        // / NVFP4 L2 boot time ~40-50%!
        let l2_slab_val = match plan.topology {
            TierTopology::DiscreteFullL2 => {
                let mut layer_bufs = Vec::with_capacity(num_layers);
                let mut layer_offs = Vec::with_capacity(num_layers);
                if num_layers > 0 {
                    let mut cur_buf = Some(PinnedHostBuf::alloc(dev, max_layer_bytes, true)?);
                    for li in 0..num_layers {
                        let mut buf = cur_buf.take().unwrap();
                        let next_buf_res: Result<Option<PinnedHostBuf>> = std::thread::scope(|s| {
                            let cur_slice = buf.as_mut_slice();
                            let rdr_ref = reader.as_ref();
                            let io_h = s.spawn(move || {
                                rdr_ref.read_layer_into(li, cur_slice, slot_stride_bytes)
                            });
                            let nb = if li + 1 < num_layers {
                                Some(PinnedHostBuf::alloc(dev, max_layer_bytes, true)?)
                            } else {
                                None
                            };
                            io_h.join()
                                .map_err(|_| anyhow::anyhow!("blob L2 boot reader thread panicked"))??;
                            Ok(nb)
                        });
                        let next_buf = next_buf_res?;
                        layer_bufs.push(buf);
                        layer_offs.push(0u64);
                        cur_buf = next_buf;
                    }
                }
                L2HostSlab::FullLayers {
                    layers: layer_bufs,
                    layer_aligned_offs: layer_offs,
                }
            }
            TierTopology::DiscreteTieredL2L3 | TierTopology::DiscreteSplitUva => {
                L2HostSlab::alloc_cache_slots(dev, plan.l2_slots, slot_stride_bytes, total_keys)?
            }
            TierTopology::UmaSingleCopy | TierTopology::DiscreteL1Ssd => L2HostSlab::Disabled,
            TierTopology::ResidentVram => unreachable!(),
        };
        let is_full_l2 = l2_slab_val.is_full_layers();
        let l2_slab = Arc::new(Mutex::new(l2_slab_val));

        // 3. Boot L1 pre-warming (round-robin across layers; capped on L3 for snappy boot).
        let sub_offs = reader.slot_sub_offs_bytes();
        let elem_bytes = reader.offset_elem_bytes();
        let mut gpu_synced_slot = vec![NOT_SYNCED_SLOT; total_keys];
        let mut init_offs: Vec<BlobLayerInitOffs> = (0..num_layers)
            .map(|_| BlobLayerInitOffs {
                gt_offs: vec![0u64; experts_per_layer],
                up_offs: vec![0u64; experts_per_layer],
                dn_offs: vec![0u64; experts_per_layer],
            })
            .collect();

        let prewarm_target = if is_full_l2 {
            plan.l1_slots.min(total_keys)
        } else {
            let max_by_bytes = (BLOB_PREWARM_MAX_BYTES / (slot_stride_bytes.max(1) as u64)) as usize;
            plan.l1_slots.min(total_keys).min(512).min(max_by_bytes.max(1))
        };

        let mut prewarm_list: Vec<(usize, usize)> = Vec::with_capacity(prewarm_target);
        'rr: for e in 0..experts_per_layer {
            for li in 0..num_layers {
                if prewarm_list.len() >= prewarm_target {
                    break 'rr;
                }
                prewarm_list.push((li, e));
            }
        }

        let boot_h2d = H2dStream::new(dev)?;
        if is_full_l2 {
            let l2 = l2_slab.lock().unwrap();
            for &(li, e) in &prewarm_list {
                let key = (li * experts_per_layer + e) as ExpertKey;
                let Some(ev) = l1_cache.insert_pinned(key) else {
                    break;
                };
                let off = (e * slot_stride_bytes) as u64;
                if let Some(src_ptr) = l2.full_layer_expert_ptr(li, off, payload_bytes) {
                    unsafe {
                        boot_h2d.htod_async(
                            l1_slab.slot_dev_ptr(ev.slot),
                            src_ptr,
                            payload_bytes,
                        )?;
                    }
                    let (g, u, d) =
                        compute_blob_slot_offs(ev.slot, slot_stride_bytes, sub_offs, elem_bytes);
                    init_offs[li].gt_offs[e] = g;
                    init_offs[li].up_offs[e] = u;
                    init_offs[li].dn_offs[e] = d;
                    gpu_synced_slot[key as usize] = ev.slot as u32;
                }
                l1_cache.unpin(ev.slot);
            }
            boot_h2d.synchronize()?;
        } else if !prewarm_list.is_empty() {
            let wave_cap = BLOB_REQ_BOUNCE_SLOTS.min(prewarm_list.len()).max(1);
            let mut bounce: Vec<PinnedHostBuf> = Vec::with_capacity(wave_cap);
            for _ in 0..wave_cap {
                bounce.push(PinnedHostBuf::alloc(dev, slot_stride_bytes, true)?);
            }
            for chunk in prewarm_list.chunks(wave_cap) {
                let n = chunk.len();
                let n_thr = BLOB_IO_THREADS.min(n).max(1);
                let per_thr = (n + n_thr - 1) / n_thr;
                let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
                std::thread::scope(|s| {
                    let mut b_rest = &mut bounce[..n];
                    for tid in 0..n_thr {
                        let i0 = tid * per_thr;
                        if i0 >= n {
                            break;
                        }
                        let cnt = (n - i0).min(per_thr);
                        let (b_slice, b_tail) = b_rest.split_at_mut(cnt);
                        b_rest = b_tail;
                        let c_slice = &chunk[i0..i0 + cnt];
                        let rdr = reader.as_ref();
                        let err_ref = &first_err;
                        s.spawn(move || {
                            for (bi, &(li, e)) in c_slice.iter().enumerate() {
                                if err_ref.lock().unwrap().is_some() {
                                    return;
                                }
                                let dst = &mut b_slice[bi].as_mut_slice()[..payload_bytes];
                                if let Err(err) = rdr.read_expert_into(li, e, dst) {
                                    let mut g = err_ref.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(err);
                                    }
                                    return;
                                }
                            }
                        });
                    }
                });
                if let Some(err) = first_err.into_inner().unwrap() {
                    return Err(err);
                }
                for (bi, &(li, e)) in chunk.iter().enumerate() {
                    let key = (li * experts_per_layer + e) as ExpertKey;
                    let Some(ev) = l1_cache.insert_pinned(key) else {
                        break;
                    };
                    unsafe {
                        boot_h2d.htod_async(
                            l1_slab.slot_dev_ptr(ev.slot),
                            bounce[bi].as_ptr(),
                            payload_bytes,
                        )?;
                    }
                    let (g, u, d) =
                        compute_blob_slot_offs(ev.slot, slot_stride_bytes, sub_offs, elem_bytes);
                    init_offs[li].gt_offs[e] = g;
                    init_offs[li].up_offs[e] = u;
                    init_offs[li].dn_offs[e] = d;
                    gpu_synced_slot[key as usize] = ev.slot as u32;
                    l1_cache.unpin(ev.slot);
                }
                boot_h2d.synchronize()?;
            }
        }
        drop(boot_h2d);

        // 4. Allocate Tideway prefill streamer + spawn background doorbell worker.
        let prefill = BlobTidewayPipe::new(
            dev,
            arena,
            Arc::clone(&reader),
            slot_stride_bytes,
            Arc::clone(&l2_slab),
            plan.prefill_vram_bufs,
        )?;
        let doorbell = BlobDoorbellWorker::spawn(
            Arc::clone(dev),
            Arc::clone(&reader),
            Arc::clone(&l1_slab),
            l1_cache,
            gpu_synced_slot,
            Arc::clone(&l2_slab),
            !is_full_l2,
        )?;

        let init_l1_ratio = (plan.l1_slots as f64) / (total_keys.max(1) as f64);
        let spec_gov = OffloadSpecGovernor::new(
            opts.spec_gov,
            plan.topology,
            None,
            num_layers,
            experts_per_layer,
            top_k,
            slot_stride_bytes,
            init_l1_ratio,
        );

        let gib = |b: u64| b as f64 / ((1u64 << 30) as f64);
        let l2_bytes = l2_slab.lock().unwrap().total_bytes();
        eprintln!(
            "  [moe-tier] active ({}, {}) | L1={:.2} GiB ({}/{} experts, {}, prewarmed {}) | \
             L2={:.2} GiB | Tideway={}x ({:.2} GiB) | spec-gov={} | boot {:.2}s",
            plan.topology.label(),
            reader.format_label(),
            gib(l1_slab.total_bytes()),
            plan.l1_slots,
            total_keys,
            if l1_slab.is_vmm() { "VMM-2MiB" } else { "cudaMalloc" },
            prewarm_list.len(),
            gib(l2_bytes),
            prefill.num_vram_bufs(),
            gib(prefill.vram_bytes()),
            if opts.spec_gov.is_enabled() { "on" } else { "off" },
            t0.elapsed().as_secs_f64(),
        );

        let lookahead_enabled = opts.lookahead.is_enabled();
        Ok(Some((
            Arc::new(Self {
                format_label: reader.format_label(),
                plan,
                lookahead_enabled,
                l1_slab,
                l2_slab,
                doorbell,
                prefill,
                spec_gov,
            }),
            init_offs,
        )))
    }

    #[inline]
    pub fn lookahead_enabled(&self) -> bool {
        self.lookahead_enabled
    }

    #[inline]
    pub fn plan(&self) -> TierPlan {
        self.plan
    }

    #[inline]
    pub fn topology(&self) -> TierTopology {
        self.plan.topology
    }

    #[inline]
    pub fn l1_base_ptr(&self) -> u64 {
        self.l1_slab.base_ptr()
    }

    #[inline]
    pub fn doorbell_dev_ptr(&self) -> u64 {
        self.doorbell.dev_ptr()
    }

    /// Eager-mode doorbell drain invariant (identical to [`super::MoeTierManager::drain_if_eager`]).
    #[inline]
    pub fn drain_if_eager(&self, compute_stream: cu::CUstream) -> Result<()> {
        let mut cap_status = cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let is_cap = unsafe { cu::cuStreamIsCapturing(compute_stream, &mut cap_status) }
            == cu::CUresult::CUDA_SUCCESS
            && cap_status != cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        if !is_cap {
            let r = unsafe { cu::cuStreamSynchronize(compute_stream) };
            ensure!(
                r == cu::CUresult::CUDA_SUCCESS,
                "blob_tier doorbell eager sync failed: {r:?}"
            );
        }
        Ok(())
    }

    #[inline]
    pub fn acquire_prefill_layer(
        &self,
        tier_pos: usize,
        compute_stream: cu::CUstream,
    ) -> Result<BlobPrefillGrant> {
        self.prefill.acquire_layer(tier_pos, compute_stream)
    }

    #[inline]
    pub fn release_prefill_layer(
        &self,
        vram_buf_slot: usize,
        compute_stream: cu::CUstream,
    ) -> Result<()> {
        self.prefill.release_layer(vram_buf_slot, compute_stream)
    }

    #[inline]
    pub fn observe_spec_round(&self, accepted: usize, drafted: usize) {
        self.spec_gov
            .observe_round(accepted, drafted, self.doorbell.counters());
    }

    #[inline]
    pub fn extra_ms_per_active_expert(&self) -> f32 {
        self.spec_gov
            .extra_ms_per_active_expert(self.doorbell.counters())
    }

    #[inline]
    pub fn recommend_spec_depth(
        &self,
        active_lanes: usize,
        max_k: usize,
        fixed_step_ms: f64,
        draft_per_tok_ms: f64,
        resident_ms_per_exp_all_layers: f64,
    ) -> usize {
        self.spec_gov.recommend_depth(
            active_lanes,
            max_k,
            fixed_step_ms,
            draft_per_tok_ms,
            resident_ms_per_exp_all_layers,
        )
    }

    #[inline]
    pub fn check_health(&self) -> Result<()> {
        if let Some(err) = self.doorbell.last_error() {
            anyhow::bail!("blob_tier doorbell worker error: {err}");
        }
        Ok(())
    }

    pub fn stats(&self) -> BlobTierStatsSnapshot {
        let db = self.doorbell.counters();
        BlobTierStatsSnapshot {
            topology: self.plan.topology,
            l1_slots: self.plan.l1_slots,
            l1_bytes: self.l1_slab.total_bytes(),
            l2_bytes: self.l2_slab.lock().unwrap().total_bytes(),
            prefill_vram_bytes: self.prefill.vram_bytes(),
            doorbell: db,
            l1_cache: self.doorbell.l1_stats(),
            prefill: self.prefill.stats(),
            spec_gov: self.spec_gov.snapshot(db),
        }
    }
}

impl Drop for BlobTierManager {
    fn drop(&mut self) {
        let s = self.stats();
        let tot = s.doorbell.l1_hits + s.doorbell.l1_misses;
        if tot > 0 || s.prefill.layers_streamed > 0 {
            let hit_pct = if tot > 0 {
                100.0 * (s.doorbell.l1_hits as f64) / (tot as f64)
            } else {
                0.0
            };
            let avg_us = if s.doorbell.doorbell_calls > 0 {
                (s.doorbell.total_service_ns as f64) / (s.doorbell.doorbell_calls as f64) / 1e3
            } else {
                0.0
            };
            let pf_tot = s.doorbell.lookahead_hits + s.doorbell.lookahead_misses;
            let pf_desc = if pf_tot > 0 {
                let pf_pct = 100.0 * (s.doorbell.lookahead_hits as f64) / (pf_tot as f64);
                format!(
                    " | lookahead={:.1}% ({}/{}, hidden={}, sub={})",
                    pf_pct,
                    s.doorbell.lookahead_hits,
                    pf_tot,
                    s.doorbell.lookahead_fully_hidden,
                    s.doorbell.lookahead_submitted,
                )
            } else {
                String::new()
            };
            eprintln!(
                "  [moe-tier] summary ({}, {}) | calls={} (all-hit={}) | L1 hit={:.1}% ({}/{}) | \
                 L2 hits={} | L3 reads={} ({:.2} GB) | evict={} ghost={} | avg_db={:.1} us{} | \
                 Tideway={} layers ({} lookahead hits, {:.2} GB read)",
                s.topology.label(),
                self.format_label,
                s.doorbell.doorbell_calls,
                s.doorbell.all_hit_calls,
                hit_pct,
                s.doorbell.l1_hits,
                tot,
                s.doorbell.l2_hits,
                s.doorbell.l3_nvme_reads,
                s.doorbell.l3_nvme_bytes as f64 / 1e9,
                s.doorbell.evictions,
                s.doorbell.ghost_promotions,
                avg_us,
                pf_desc,
                s.prefill.layers_streamed,
                s.prefill.lookahead_hits,
                s.prefill.bytes_nvme as f64 / 1e9,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBlobReader {
        layers: usize,
        experts: usize,
        payload: usize,
        sub_offs: [u64; 3],
        elem_b: u64,
    }

    impl MockBlobReader {
        fn pattern(layer: usize, expert: usize, idx: usize) -> u8 {
            ((layer as u32 * 37 + expert as u32 * 13 + idx as u32 * 7) & 0xFF) as u8
        }
    }

    impl BlobExpertReader for MockBlobReader {
        fn format_label(&self) -> &'static str {
            "mock-blob"
        }
        fn num_layers(&self) -> usize {
            self.layers
        }
        fn experts_per_layer(&self) -> usize {
            self.experts
        }
        fn slot_payload_bytes(&self) -> usize {
            self.payload
        }
        fn slot_sub_offs_bytes(&self) -> [u64; 3] {
            self.sub_offs
        }
        fn offset_elem_bytes(&self) -> u64 {
            self.elem_b
        }
        fn read_expert_into(&self, layer_pos: usize, local_e: usize, dst: &mut [u8]) -> Result<()> {
            for (i, b) in dst[..self.payload].iter_mut().enumerate() {
                *b = Self::pattern(layer_pos, local_e, i);
            }
            Ok(())
        }
    }

    #[test]
    fn blob_slot_offs_byte_and_u16_granularity() {
        // NVFP4 byte offsets (elem = 1)
        assert_eq!(
            compute_blob_slot_offs(3, 8192, [0, 0, 0], 1),
            (24576, 24576, 24576)
        );
        // EXL3 u16 word offsets (elem = 2)
        assert_eq!(
            compute_blob_slot_offs(2, 12288, [0, 4096, 8192], 2),
            (12288, 14336, 16384)
        );
    }

    #[test]
    fn blob_reader_parallel_layer_fill_exact() {
        let rdr = MockBlobReader {
            layers: 4,
            experts: 16,
            payload: 1024,
            sub_offs: [0, 256, 512],
            elem_b: 2,
        };
        let stride = 4096;
        let mut buf = vec![0u8; 16 * stride];
        rdr.read_layer_into(2, &mut buf, stride).unwrap();
        for e in 0..16 {
            for i in 0..1024 {
                assert_eq!(buf[e * stride + i], MockBlobReader::pattern(2, e, i));
            }
        }
    }

    #[test]
    fn blob_tier_gpu_doorbell_eviction_and_tideway_roundtrip() {
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        // 6 layers x 8 experts x 4096 B = 192 KiB; set L1 cap so eviction is forced!
        let rdr = Arc::new(MockBlobReader {
            layers: 6,
            experts: 8,
            payload: 2048,
            sub_offs: [0, 512, 1024],
            elem_b: 2,
        });
        let opts = MoeTierOpts {
            mode: ExpertTierMode::Ssd,
            // 16 slots L1 (64 KiB) + 2x 32 KiB Tideway = 128 KiB -> forces eviction across 48 experts!
            vram_budget_bytes: Some(128 * 1024),
            ram_budget_bytes: Some(0),
            ..Default::default()
        };
        let Some((mgr, init_offs)) =
            BlobTierManager::try_init(&dev, None, rdr.clone(), 2, Some(0), &opts).unwrap()
        else {
            panic!("expected BlobTierManager to activate under ExpertTierMode::Ssd");
        };
        assert_eq!(init_offs.len(), 6);
        assert_eq!(mgr.plan().l1_slots, 16);

        // 1. Test BlobDoorbellWorker across all 6 layers (forcing eviction & re-fetch!)
        let mut host_gt = vec![vec![0u64; 8]; 6];
        let mut host_up = vec![vec![0u64; 8]; 6];
        let mut host_dn = vec![vec![0u64; 8]; 6];
        for li in 0..6 {
            host_gt[li] = init_offs[li].gt_offs.clone();
            host_up[li] = init_offs[li].up_offs.clone();
            host_dn[li] = init_offs[li].dn_offs.clone();
        }
        let db = mgr.doorbell.doorbell.as_ref();
        let mut seq = 0u64;
        let mut pf_seq = 0u64;
        let mut verify_buf = vec![0u8; 2048];
        for round in 0..2 {
            for li in 0..6 {
                // Exercise Cacheline 2 pre-attention lookahead prefetch ahead of `req_seq`!
                pf_seq += 1;
                unsafe {
                    let m = db.host_mut();
                    m.prefetch_layer_id = li as u32;
                    m.n_prefetch = 4;
                    for j in 0..4 {
                        m.prefetch_experts[j] = ((round * 4 + j) % 8) as u32;
                    }
                }
                db.host_ref().prefetch_seq.store(pf_seq, Ordering::Release);
                std::thread::sleep(std::time::Duration::from_millis(2));

                seq += 1;
                unsafe {
                    let m = db.host_mut();
                    m.layer_id = li as u32;
                    m.n_req = 4;
                    for j in 0..4 {
                        m.req_experts[j] = ((round * 4 + j) % 8) as u32;
                    }
                }
                db.host_ref().req_seq.store(seq, Ordering::Release);
                while db.host_ref().ack_seq.load(Ordering::Acquire) < seq {
                    std::hint::spin_loop();
                }
                assert_eq!(db.host_ref().abort_flag.load(Ordering::Acquire), 0);
                let np = db.host_ref().n_patches as usize;
                for p in 0..np {
                    let eid = db.host_ref().patch_eid[p] as usize;
                    host_gt[li][eid] = db.host_ref().patch_gt[p];
                    host_up[li][eid] = db.host_ref().patch_up[p];
                    host_dn[li][eid] = db.host_ref().patch_dn[p];
                }
                // Verify every requested expert's bytes in L1 VRAM match MockBlobReader!
                for j in 0..4 {
                    let e = (round * 4 + j) % 8;
                    let byte_off = host_gt[li][e] * 2;
                    assert_eq!(host_up[li][e] * 2, byte_off + 512);
                    assert_eq!(host_dn[li][e] * 2, byte_off + 1024);
                    let dev_ptr = mgr.l1_base_ptr() + byte_off;
                    let r = unsafe {
                        cu::cuMemcpyDtoH_v2(
                            verify_buf.as_mut_ptr() as *mut std::ffi::c_void,
                            dev_ptr as cu::CUdeviceptr,
                            2048,
                        )
                    };
                    assert_eq!(r, cu::CUresult::CUDA_SUCCESS);
                    for i in 0..2048 {
                        assert_eq!(verify_buf[i], MockBlobReader::pattern(li, e, i));
                    }
                }
            }
        }
        assert!(mgr.stats().doorbell.evictions > 0, "expected L1 evictions");
        assert!(
            mgr.stats().doorbell.lookahead_hits > 0,
            "expected Cacheline 2 blob lookahead hits, got {:?}",
            mgr.stats().doorbell
        );

        // 2. Test BlobTidewayPipe across all 6 layers (verifying overlapped lookahead + exact bytes!)
        let mut raw_stream: cu::CUstream = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                cu::cuStreamCreate(&mut raw_stream, 0),
                cu::CUresult::CUDA_SUCCESS
            );
        }
        let mut layer_buf = vec![0u8; 8 * 4096];
        for li in 0..6 {
            let g = mgr.acquire_prefill_layer(li, raw_stream).unwrap();
            unsafe {
                assert_eq!(cu::cuStreamSynchronize(raw_stream), cu::CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cu::cuMemcpyDtoH_v2(
                        layer_buf.as_mut_ptr() as *mut std::ffi::c_void,
                        g.weights_base_ptr as cu::CUdeviceptr,
                        layer_buf.len(),
                    ),
                    cu::CUresult::CUDA_SUCCESS
                );
            }
            for e in 0..8 {
                for i in 0..2048 {
                    assert_eq!(layer_buf[e * 4096 + i], MockBlobReader::pattern(li, e, i));
                }
            }
            mgr.release_prefill_layer(g.vram_buf_slot, raw_stream).unwrap();
        }
        unsafe {
            let _ = cu::cuStreamSynchronize(raw_stream);
            let _ = cu::cuStreamDestroy_v2(raw_stream);
        }
        let pf = mgr.stats().prefill;
        assert_eq!(pf.layers_streamed, 6);
        assert!(pf.lookahead_hits >= 4, "expected overlapped Tideway lookahead hits, got {}", pf.lookahead_hits);
        mgr.check_health().unwrap();
    }
}

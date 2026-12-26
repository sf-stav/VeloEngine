//! Phase-Aware `Tideway` Sequential Prefill Pipeline (`M > MAX_VERIFY`).
//!
//! During wide prefill (`batch > MAX_VERIFY`), tokens touch virtually every expert of a layer.
//! Routing prefill through the L1 decode hot cache would thrash hot decode experts and serialize
//! 256 small random reads. Instead, `TidewayPrefillPipe`:
//! 1. **Completely bypasses L1 (and L2 S3-FIFO)** — never evicts or touches decode slots or
//!    per-layer decode `gt/up/dn_word_offs`.
//! 2. Streams each layer's entire contiguous weight payload in **ONE bulk transfer** into a
//!    double-buffered (`2 × max_layer_bytes`, or `1 ×` tight fallback) VRAM staging ring.
//! 3. Uses non-timing `CUevent` stream synchronization (`cuStreamWaitEvent(s_compute, ready_ev)`
//!    and `cuStreamWaitEvent(s_h2d, done_ev)`) to overlap layer `L+1` NVMe/L2 H2D streaming
//!    with layer `L`'s wide FP8/FP4 Tensor-Core compute!
//! 4. Provides static, boot-precomputed per-layer `prefill_{gt,up,dn}_word_offs` device arrays
//!    pointing into the active staging buffer, so all existing wide FP8/FP4/FP16 MoE kernels run
//!    unmodified at peak Tensor-Core speed!

use super::slab::{align_up_usize, uva_word_off, H2dStream, L1VramSlab, L2HostSlab, PinnedHostBuf};
use crate::tier_io::qos::{BulkReadHandle, DualQosEngine};
use crate::tier_io::tfp5_stream::Tfp5ExpertExtentTable;
use crate::tier_io::{align_down_u64, align_up_u64, DIRECT_ALIGN};
use crate::vmm_arena::{VmmArena, WeightBuf};
use anyhow::{ensure, Result};
use cudarc::driver::{sys as cu, CudaDevice, CudaSlice, DevicePtr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Contiguous on-disk weight range + static prefill word-offset device tables for one MoE layer.
pub struct PrefillLayerPlan {
    pub file_idx: usize,
    pub aligned_off: u64,
    pub aligned_len: usize,
    /// Per-VRAM-staging-slot `[slot]` `gt_word_offs` (length 1 when slot-invariant, or `num_vram_bufs`
    /// under `DiscreteSplitUva` where hot experts reference `L1VramSlab` relative to `vram_bufs[slot]`).
    pub gt_word_offs: Vec<CudaSlice<u64>>,
    pub up_word_offs: Vec<CudaSlice<u64>>,
    pub dn_word_offs: Vec<CudaSlice<u64>>,
}

/// Active VRAM weight pointers granted for one layer's wide prefill forward.
#[derive(Clone, Copy, Debug)]
pub struct PrefillLayerGrant {
    pub vram_buf_slot: usize,
    pub weights_base_ptr: u64,
    pub gt_word_offs_ptr: u64,
    pub up_word_offs_ptr: u64,
    pub dn_word_offs_ptr: u64,
}

/// Live atomic telemetry for [`TidewayPrefillPipe`].
#[derive(Default)]
pub struct PrefillPipeCounters {
    pub layers_streamed: AtomicU64,
    pub lookahead_hits: AtomicU64,
    pub bytes_h2d: AtomicU64,
    pub bytes_nvme: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PrefillPipeStats {
    pub layers_streamed: u64,
    pub lookahead_hits: u64,
    pub bytes_h2d: u64,
    pub bytes_nvme: u64,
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
            "TidewayPrefillPipe: cuEventCreate failed: {r:?}"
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

struct PipeMutable {
    /// Which `layer_pos` is currently queued/resident in each `vram_bufs[slot]` (FullL2 lookahead).
    slot_layer: Vec<Option<usize>>,
    /// True once `done_ev[slot]` has been recorded on `s_compute` and must be awaited before reuse.
    done_armed: Vec<bool>,
    /// For L3 NVMe staging: tracks which `vram_buf` slot is still reading from `host_bufs[hslot]`.
    host_h2d_slot: Vec<Option<usize>>,
    /// In-flight Ring B `O_DIRECT` lookahead read `(layer_pos, hslot, handle)`.
    pending_nvme: Option<(usize, usize, BulkReadHandle)>,
}

/// Double-buffered (or single-buffered tight fallback) sequential layer streamer for wide prefill.
pub struct TidewayPrefillPipe {
    dev: Arc<CudaDevice>,
    s_h2d: H2dStream,
    vram_bufs: Vec<WeightBuf<u32>>,
    host_bufs: Vec<PinnedHostBuf>,
    ready_ev: Vec<EventWrap>,
    done_ev: Vec<EventWrap>,
    layers: Vec<PrefillLayerPlan>,
    qos: Option<Arc<DualQosEngine>>,
    l2_slab: Arc<Mutex<L2HostSlab>>,
    state: Mutex<PipeMutable>,
    counters: PrefillPipeCounters,
}

unsafe impl Send for TidewayPrefillPipe {}
unsafe impl Sync for TidewayPrefillPipe {}

/// Compute `(layer_aligned_off, layer_aligned_len)` spanning every expert of a layer.
pub fn compute_layer_span(extents: &Tfp5ExpertExtentTable, layer_pos: usize) -> Result<(u64, usize)> {
    let layer = &extents.layers[layer_pos];
    ensure!(!layer.experts.is_empty(), "layer {layer_pos} has 0 experts");
    let mut min_b = u64::MAX;
    let mut max_b = 0u64;
    for ext in &layer.experts {
        for mi in 0..ext.n_mats as usize {
            let m = ext.mats[mi];
            let b0 = ext.aligned_off + m.buf_byte_off as u64;
            let b1 = b0 + m.byte_len as u64;
            min_b = min_b.min(b0);
            max_b = max_b.max(b1);
        }
    }
    let aligned_off = align_down_u64(min_b, DIRECT_ALIGN as u64);
    let aligned_end = align_up_u64(max_b, DIRECT_ALIGN as u64);
    let aligned_len = (aligned_end - aligned_off) as usize;
    Ok((aligned_off, aligned_len))
}

impl TidewayPrefillPipe {
    pub fn new(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        extents: &Tfp5ExpertExtentTable,
        qos: Option<Arc<DualQosEngine>>,
        l2_slab: Arc<Mutex<L2HostSlab>>,
        num_vram_bufs: usize,
    ) -> Result<Self> {
        Self::new_with_l1(dev, arena, extents, qos, l2_slab, None, num_vram_bufs)
    }

    pub fn new_with_l1(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        extents: &Tfp5ExpertExtentTable,
        qos: Option<Arc<DualQosEngine>>,
        l2_slab: Arc<Mutex<L2HostSlab>>,
        l1_slab: Option<&L1VramSlab>,
        num_vram_bufs: usize,
    ) -> Result<Self> {
        ensure!(num_vram_bufs >= 1 && num_vram_bufs <= 2);
        dev.bind_to_thread()?;

        let is_split_cold = l2_slab.lock().unwrap().is_split_cold_layers();
        if is_split_cold {
            let l1 = l1_slab.ok_or_else(|| {
                anyhow::anyhow!("TidewayPrefillPipe: SplitColdLayers requires L1VramSlab")
            })?;
            let max_cold_bytes = {
                let g = l2_slab.lock().unwrap();
                (0..extents.layers.len())
                    .map(|li| g.split_cold_layer(li).map_or(0, |c| c.cold_bytes()))
                    .max()
                    .unwrap_or(0)
            };
            let buf_bytes = align_up_usize(max_cold_bytes.max(DIRECT_ALIGN), DIRECT_ALIGN);
            let buf_words = buf_bytes / 4;
            let mut vram_bufs = Vec::with_capacity(num_vram_bufs);
            let mut ready_ev = Vec::with_capacity(num_vram_bufs);
            let mut done_ev = Vec::with_capacity(num_vram_bufs);
            for _ in 0..num_vram_bufs {
                vram_bufs.push(WeightBuf::<u32>::alloc_uninit(dev, arena, buf_words)?);
                ready_ev.push(EventWrap::new()?);
                done_ev.push(EventWrap::new()?);
            }

            let mut layers = Vec::with_capacity(extents.layers.len());
            {
                let g = l2_slab.lock().unwrap();
                for (li, layer) in extents.layers.iter().enumerate() {
                    let sc = g.split_cold_layer(li).ok_or_else(|| {
                        anyhow::anyhow!("TidewayPrefillPipe: missing SplitColdLayer {li}")
                    })?;
                    let e_n = layer.num_experts;
                    let mut gt_slots = Vec::with_capacity(num_vram_bufs);
                    let mut up_slots = Vec::with_capacity(num_vram_bufs);
                    let mut dn_slots = Vec::with_capacity(num_vram_bufs);
                    for vbuf in &vram_bufs {
                        let base_ptr = vbuf.device_ptr_u64();
                        let mut gt_wo = Vec::with_capacity(e_n);
                        let mut up_wo = Vec::with_capacity(e_n);
                        let mut dn_wo = Vec::with_capacity(e_n);
                        for (e, ext) in layer.experts.iter().enumerate() {
                            let wo_for = |mi: usize| -> Result<u64> {
                                let mat_b = ext.mats[mi].buf_byte_off as u64;
                                ensure!(mat_b % 4 == 0, "unaligned matrix word offset {mat_b}");
                                if let Some(l1_byte_off) = sc.expert_l1_byte_offs[e] {
                                    let target = l1.byte_off_dev_ptr(l1_byte_off) + mat_b;
                                    Ok(uva_word_off(base_ptr, target))
                                } else if let Some(cold_off) = sc.expert_cold_offs[e] {
                                    Ok((cold_off as u64 + mat_b) / 4)
                                } else {
                                    anyhow::bail!("SplitColdLayer L{li} E{e} neither in L1 nor cold")
                                }
                            };
                            if ext.n_mats == 2 {
                                gt_wo.push(0);
                                up_wo.push(wo_for(0)?);
                                dn_wo.push(wo_for(1)?);
                            } else {
                                gt_wo.push(wo_for(0)?);
                                up_wo.push(wo_for(1)?);
                                dn_wo.push(wo_for(2)?);
                            }
                        }
                        gt_slots.push(dev.htod_sync_copy(&gt_wo)?);
                        up_slots.push(dev.htod_sync_copy(&up_wo)?);
                        dn_slots.push(dev.htod_sync_copy(&dn_wo)?);
                    }
                    layers.push(PrefillLayerPlan {
                        file_idx: layer.file_idx,
                        aligned_off: 0,
                        aligned_len: sc.cold_bytes(),
                        gt_word_offs: gt_slots,
                        up_word_offs: up_slots,
                        dn_word_offs: dn_slots,
                    });
                }
            }

            let s_h2d = H2dStream::new(dev)?;
            return Ok(Self {
                dev: Arc::clone(dev),
                s_h2d,
                vram_bufs,
                host_bufs: Vec::new(),
                ready_ev,
                done_ev,
                layers,
                qos,
                l2_slab,
                state: Mutex::new(PipeMutable {
                    slot_layer: vec![None; num_vram_bufs],
                    done_armed: vec![false; num_vram_bufs],
                    host_h2d_slot: Vec::new(),
                    pending_nvme: None,
                }),
                counters: PrefillPipeCounters::default(),
            });
        }

        let mut layers = Vec::with_capacity(extents.layers.len());
        let mut max_layer_bytes = 0usize;

        for (li, layer) in extents.layers.iter().enumerate() {
            let (aligned_off, aligned_len) = compute_layer_span(extents, li)?;
            max_layer_bytes = max_layer_bytes.max(aligned_len);

            let e_n = layer.num_experts;
            let mut gt_wo = Vec::with_capacity(e_n);
            let mut up_wo = Vec::with_capacity(e_n);
            let mut dn_wo = Vec::with_capacity(e_n);
            for ext in &layer.experts {
                let rel_word = |mi: usize| -> Result<u64> {
                    let abs_b = ext.aligned_off + ext.mats[mi].buf_byte_off as u64;
                    let rel_b = abs_b - aligned_off;
                    ensure!(rel_b % 4 == 0, "unaligned matrix word offset {rel_b}");
                    Ok(rel_b / 4)
                };
                if ext.n_mats == 2 {
                    gt_wo.push(0);
                    up_wo.push(rel_word(0)?);
                    dn_wo.push(rel_word(1)?);
                } else {
                    gt_wo.push(rel_word(0)?);
                    up_wo.push(rel_word(1)?);
                    dn_wo.push(rel_word(2)?);
                }
            }
            layers.push(PrefillLayerPlan {
                file_idx: layer.file_idx,
                aligned_off,
                aligned_len,
                gt_word_offs: vec![dev.htod_sync_copy(&gt_wo)?],
                up_word_offs: vec![dev.htod_sync_copy(&up_wo)?],
                dn_word_offs: vec![dev.htod_sync_copy(&dn_wo)?],
            });
        }

        let buf_bytes = align_up_usize(max_layer_bytes, DIRECT_ALIGN);
        let buf_words = buf_bytes / 4;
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
        if !is_full_l2 {
            // Allocate 2 host staging buffers (when double-buffered) so Ring B NVMe lookahead for
            // layer `L+1` overlaps cleanly with `H2D(L) + Compute(L)`.
            let n_host = if num_vram_bufs >= 2 { 2 } else { 1 };
            for _ in 0..n_host {
                host_bufs.push(PinnedHostBuf::alloc(dev, buf_bytes, true)?);
            }
        }

        let s_h2d = H2dStream::new(dev)?;
        let n_h = host_bufs.len();
        Ok(Self {
            dev: Arc::clone(dev),
            s_h2d,
            vram_bufs,
            host_bufs,
            ready_ev,
            done_ev,
            layers,
            qos,
            l2_slab,
            state: Mutex::new(PipeMutable {
                slot_layer: vec![None; num_vram_bufs],
                done_armed: vec![false; num_vram_bufs],
                host_h2d_slot: vec![None; n_h],
                pending_nvme: None,
            }),
            counters: PrefillPipeCounters::default(),
        })
    }

    pub fn vram_bytes(&self) -> u64 {
        self.vram_bufs.iter().map(|b| (b.len() * 4) as u64).sum()
    }

    pub fn num_vram_bufs(&self) -> usize {
        self.vram_bufs.len()
    }

    pub fn stats(&self) -> PrefillPipeStats {
        PrefillPipeStats {
            layers_streamed: self.counters.layers_streamed.load(Ordering::Relaxed),
            lookahead_hits: self.counters.lookahead_hits.load(Ordering::Relaxed),
            bytes_h2d: self.counters.bytes_h2d.load(Ordering::Relaxed),
            bytes_nvme: self.counters.bytes_nvme.load(Ordering::Relaxed),
        }
    }

    /// Stage layer `layer_pos` into a VRAM staging buffer, make `compute_stream` wait on its
    /// H2D completion event, and kick off overlapped lookahead staging for `layer_pos + 1`.
    pub fn acquire_layer(
        &self,
        layer_pos: usize,
        compute_stream: cu::CUstream,
    ) -> Result<PrefillLayerGrant> {
        self.dev.bind_to_thread()?;
        ensure!(
            layer_pos < self.layers.len(),
            "TidewayPrefillPipe: layer_pos {layer_pos} out of range ({})",
            self.layers.len()
        );
        let plan = &self.layers[layer_pos];
        let n_v = self.vram_bufs.len();
        let slot = layer_pos % n_v;
        let mut st = self.state.lock().unwrap();

        let (l2_full_src, is_split_cold) = {
            let g = self.l2_slab.lock().unwrap();
            if g.is_split_cold_layers() {
                let ptr_len = g
                    .split_cold_layer(layer_pos)
                    .and_then(|c| c.buf.as_ref().map(|b| (b.as_ptr(), b.len())))
                    .unwrap_or((std::ptr::null(), 0));
                (Some(ptr_len), true)
            } else {
                (g.full_layer_ptr(layer_pos), false)
            }
        };

        if let Some((src_ptr, src_len)) = l2_full_src {
            // Topology DiscreteFullL2 or DiscreteSplitUva: direct GPU-async H2D from L2 contiguous buffer!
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
                let copy_len = plan.aligned_len.min(src_len);
                unsafe {
                    if copy_len > 0 && !src_ptr.is_null() {
                        self.s_h2d
                            .htod_async(self.vram_bufs[slot].device_ptr_u64(), src_ptr, copy_len)?;
                    }
                    let r = cu::cuEventRecord(self.ready_ev[slot].raw(), self.s_h2d.raw());
                    ensure!(r == cu::CUresult::CUDA_SUCCESS, "record ready_ev: {r:?}");
                }
                st.slot_layer[slot] = Some(layer_pos);
                self.counters
                    .bytes_h2d
                    .fetch_add(copy_len as u64, Ordering::Relaxed);
            }

            // Compute stream waits on GPU event `ready_ev[slot]` (0 host stall!).
            unsafe {
                let r = cu::cuStreamWaitEvent(compute_stream, self.ready_ev[slot].raw(), 0);
                ensure!(r == cu::CUresult::CUDA_SUCCESS, "compute wait ready_ev: {r:?}");
            }

            // Lookahead prefetch `layer_pos + 1` into `other_slot` on `s_h2d`!
            let next = layer_pos + 1;
            if n_v >= 2 && next < self.layers.len() {
                let next_slot = next % n_v;
                if st.slot_layer[next_slot] != Some(next) {
                    let next_src = {
                        let g = self.l2_slab.lock().unwrap();
                        if is_split_cold {
                            g.split_cold_layer(next)
                                .and_then(|c| c.buf.as_ref().map(|b| (b.as_ptr(), b.len())))
                        } else {
                            g.full_layer_ptr(next)
                        }
                    };
                    if let Some((n_ptr, n_len)) = next_src {
                        if st.done_armed[next_slot] {
                            unsafe {
                                let r = cu::cuStreamWaitEvent(
                                    self.s_h2d.raw(),
                                    self.done_ev[next_slot].raw(),
                                    0,
                                );
                                ensure!(r == cu::CUresult::CUDA_SUCCESS, "s_h2d wait next done_ev: {r:?}");
                            }
                            st.done_armed[next_slot] = false;
                        }
                        let copy_len = self.layers[next].aligned_len.min(n_len);
                        unsafe {
                            if copy_len > 0 && !n_ptr.is_null() {
                                self.s_h2d.htod_async(
                                    self.vram_bufs[next_slot].device_ptr_u64(),
                                    n_ptr,
                                    copy_len,
                                )?;
                            }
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
            // Topology L3 NVMe (UmaSingleCopy / DiscreteTieredL2L3 / DiscreteL1Ssd):
            // Stream whole layer via Ring B `O_DIRECT` into double-buffered pinned host staging,
            // then H2D into `vram_bufs[slot]` while overlapping Ring B NVMe of `layer_pos + 1`!
            let qos_eng = self.qos.as_ref().ok_or_else(|| {
                anyhow::anyhow!("TidewayPrefillPipe: missing DualQosEngine for NVMe prefill")
            })?;
            let n_h = self.host_bufs.len();
            ensure!(n_h >= 1, "TidewayPrefillPipe: no host staging buffers");
            let hslot = layer_pos % n_h;

            // Check if our lookahead NVMe read already fetched `layer_pos` into `hslot`.
            let mut matched_prefetch = false;
            if let Some((p_li, p_hs, handle)) = st.pending_nvme.take() {
                if p_li == layer_pos && p_hs == hslot {
                    handle.wait()?;
                    matched_prefetch = true;
                    self.counters.lookahead_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    // Drain mismatched in-flight read cleanly so the host buffer isn't raced.
                    let _ = handle.wait();
                }
            }

            if !matched_prefetch {
                // Ensure any previous H2D out of `host_bufs[hslot]` has finished before overwriting it.
                if let Some(prev_vslot) = st.host_h2d_slot[hslot].take() {
                    unsafe {
                        let r = cu::cuEventSynchronize(self.ready_ev[prev_vslot].raw());
                        ensure!(r == cu::CUresult::CUDA_SUCCESS, "sync ready_ev: {r:?}");
                    }
                }
                let dst_ptr = self.host_bufs[hslot].as_ptr() as *mut u8;
                unsafe {
                    qos_eng.submit_bulk_raw(
                        plan.file_idx,
                        plan.aligned_off,
                        plan.aligned_len,
                        dst_ptr,
                    )?
                }
                .wait()?;
                self.counters
                    .bytes_nvme
                    .fetch_add(plan.aligned_len as u64, Ordering::Relaxed);
            }

            // Enqueue GPU-ordered H2D (`s_h2d` waits for `done_ev[slot]`, copies, records `ready_ev[slot]`).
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
                    plan.aligned_len,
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
                .fetch_add(plan.aligned_len as u64, Ordering::Relaxed);

            // Launch non-blocking Ring B NVMe lookahead for `layer_pos + 1` into the OTHER host buffer!
            let next = layer_pos + 1;
            if n_h >= 2 && next < self.layers.len() {
                let next_hslot = next % n_h;
                if next_hslot != hslot {
                    if let Some(prev_vslot) = st.host_h2d_slot[next_hslot].take() {
                        unsafe {
                            let r = cu::cuEventSynchronize(self.ready_ev[prev_vslot].raw());
                            ensure!(r == cu::CUresult::CUDA_SUCCESS, "sync next_hslot ready_ev: {r:?}");
                        }
                    }
                    let next_plan = &self.layers[next];
                    let dst_ptr = self.host_bufs[next_hslot].as_ptr() as *mut u8;
                    let h = unsafe {
                        qos_eng.submit_bulk_raw(
                            next_plan.file_idx,
                            next_plan.aligned_off,
                            next_plan.aligned_len,
                            dst_ptr,
                        )?
                    };
                    st.pending_nvme = Some((next, next_hslot, h));
                    self.counters
                        .bytes_nvme
                        .fetch_add(next_plan.aligned_len as u64, Ordering::Relaxed);
                }
            }
        }

        self.counters
            .layers_streamed
            .fetch_add(1, Ordering::Relaxed);

        let wo_idx = slot.min(plan.gt_word_offs.len().saturating_sub(1));
        Ok(PrefillLayerGrant {
            vram_buf_slot: slot,
            weights_base_ptr: self.vram_bufs[slot].device_ptr_u64(),
            gt_word_offs_ptr: *plan.gt_word_offs[wo_idx].device_ptr() as u64,
            up_word_offs_ptr: *plan.up_word_offs[wo_idx].device_ptr() as u64,
            dn_word_offs_ptr: *plan.dn_word_offs[wo_idx].device_ptr() as u64,
        })
    }

    /// Record `done_ev[slot]` on `compute_stream` right after layer compute kernels are enqueued
    /// so `s_h2d` never overwrites `vram_bufs[slot]` while `compute_stream` is still reading it.
    pub fn release_layer(&self, slot: usize, compute_stream: cu::CUstream) -> Result<()> {
        let mut st = self.state.lock().unwrap();
        unsafe {
            let r = cu::cuEventRecord(self.done_ev[slot].raw(), compute_stream);
            ensure!(r == cu::CUresult::CUDA_SUCCESS, "record done_ev: {r:?}");
        }
        st.done_armed[slot] = true;
        Ok(())
    }
}

impl Drop for TidewayPrefillPipe {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            if let Some((_, _, h)) = st.pending_nvme.take() {
                let _ = h.wait();
            }
        }
        let _ = self.s_h2d.synchronize();
    }
}

//! `nemochonk::tp::xport` — Velo-Fabric multi-rail RDMA collective transport for NemoChonk
//! (`TP ∈ {1, 2, 3, 4, 6, 8}`), wrapping `crate::fabric::RdmaXport` with `TpBranch::NemoChonk`.

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub const SINGLE_CAP_BYTES: usize = crate::dsv41::tp::rdma::SINGLE_CAP_BYTES_XCHG4;
pub use crate::dsv41::tp::rdma::FoldedXchgPlan as NcStagePlan;

/// `--tp-seq-parallel` toggle (default `on`; pass `off` to benchmark without Sequence-Parallel Prefill).
#[inline]
pub fn tp_sp_enabled() -> bool {
    !matches!(
        crate::opts::lookup("tp-seq-parallel")
            .and_then(crate::opts::get)
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    )
}

struct NcEvent(sys::CUevent);
unsafe impl Send for NcEvent {}
impl NcEvent {
    fn new() -> Result<Self> {
        let mut ev: sys::CUevent = std::ptr::null_mut();
        let r = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS && !ev.is_null(), "nemochonk cuEventCreate: {r:?}");
        Ok(Self(ev))
    }
}
impl Drop for NcEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = sys::cuEventDestroy_v2(self.0);
            }
        }
    }
}

#[inline]
fn stream_order(src: sys::CUstream, dst: sys::CUstream, ev: &NcEvent) -> Result<()> {
    if src == dst {
        return Ok(());
    }
    let r0 = unsafe { sys::cuEventRecord(ev.0, src) };
    ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "nemochonk cuEventRecord: {r0:?}");
    let r1 = unsafe { sys::cuStreamWaitEvent(dst, ev.0, 0) };
    ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "nemochonk cuStreamWaitEvent: {r1:?}");
    Ok(())
}

enum Kind {
    Solo,
    Rdma {
        rdma: crate::fabric::RdmaXport,
        stream: cudarc::driver::CudaStream,
        ev_in: NcEvent,
        ev_out: NcEvent,
    },
}

pub struct NemoChonkXport {
    pub rank: usize,
    pub world: usize,
    pub hidden: usize,
    kind: Kind,
    pub describe: String,
}
unsafe impl Send for NemoChonkXport {}

static NC_REDUCES: AtomicU64 = AtomicU64::new(0);
static NC_BYTES: AtomicU64 = AtomicU64::new(0);

pub fn counts() -> (u64, u64) {
    (
        NC_REDUCES.load(Ordering::Relaxed),
        NC_BYTES.load(Ordering::Relaxed),
    )
}

impl NemoChonkXport {
    pub fn solo(hidden: usize) -> Self {
        Self {
            rank: 0,
            world: 1,
            hidden,
            kind: Kind::Solo,
            describe: "TP1 (solo)".into(),
        }
    }

    pub fn attach(dev: &Arc<CudaDevice>, ctx: crate::tp::TpContext, hidden: usize) -> Result<Self> {
        let rdma = crate::fabric::RdmaXport::attach_with_branch(
            dev,
            ctx,
            hidden * 4,
            &crate::tp::TpBranch::NemoChonk,
        )?;
        let stream = crate::gpu::fork_blocking_stream(dev);
        // ST-PTX-016: Isolate RDMA transport stream to REMOTE memory sync domain on Blackwell!
        let _ = crate::l2_pin::set_stream_mem_sync_domain(stream.stream, true);
        let ev_in = NcEvent::new()?;
        let ev_out = NcEvent::new()?;
        let (rank, world) = (rdma.rank, rdma.world);
        let describe = format!("velo-fabric {}", rdma.describe);
        Ok(Self {
            rank,
            world,
            hidden,
            kind: Kind::Rdma {
                rdma,
                stream,
                ev_in,
                ev_out,
            },
            describe,
        })
    }

    pub fn abort_code(&self) -> u64 {
        match &self.kind {
            Kind::Rdma { rdma, .. } => rdma.abort_code(),
            Kind::Solo => 0,
        }
    }

    pub fn check(&self, what: &str) -> Result<()> {
        let c = self.abort_code();
        ensure!(
            c == 0,
            "nemochonk TP rank {}: Velo-Fabric ABORTED (code {c:#x}) at {what}",
            self.rank
        );
        Ok(())
    }

    /// True when dense/DFlash2 all-reduce is safe to capture inside a CUDA Graph.
    pub fn is_graph_safe(&self) -> bool {
        match &self.kind {
            Kind::Solo => true,
            Kind::Rdma { rdma, .. } => {
                self.world <= 2 || rdma.can_graph_all_reduce(self.hidden.max(256), false)
            }
        }
    }

    /// True when device-side `all_gather_bytes` is CUDA-Graph capturable on caller's stream.
    pub fn is_ag_graph_safe(&self) -> bool {
        match &self.kind {
            Kind::Solo => true,
            Kind::Rdma { rdma, .. } => rdma.can_graph_all_gather(),
        }
    }

    /// True when native 1-RTT BF16-wire RDMA AllReduce (`ST-TP-002`/`ST-TP-030`) is available.
    pub fn supports_bf16_native(&self) -> bool {
        match &self.kind {
            Kind::Solo => false,
            Kind::Rdma { rdma, .. } => rdma.can_graph_all_reduce(256, true),
        }
    }

    /// Native 1-RTT BF16-in / BF16-out dual-rail PDL AllReduce directly on `compute_stream`
    /// (`ST-TP-002` + `ST-TP-030`): `2x` smaller RDMA wire, 0 `bf16<->f32` launches, CUDA-Graph capturable!
    /// Returns `Ok(true)` when handled natively in-place; `Ok(false)` when caller should fall back to FP32.
    pub fn all_reduce_bf16_native(
        &self,
        dev: &Arc<CudaDevice>,
        compute_stream: sys::CUstream,
        base_ptr: u64,
        n: usize,
    ) -> Result<bool> {
        if n == 0 || self.world <= 1 {
            return Ok(true);
        }
        if n % 8 != 0 {
            return Ok(false);
        }
        match &self.kind {
            Kind::Solo => Ok(true),
            Kind::Rdma { rdma, stream, .. } => {
                NC_REDUCES.fetch_add(1, Ordering::Relaxed);
                NC_BYTES.fetch_add((n * 2) as u64, Ordering::Relaxed);
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("nemochonk ctx bind: {e}"))?;

                if self.world == 2
                    && rdma.all_reduce_bf16_io_pipe_w2_raw(compute_stream, stream, base_ptr, n)?
                {
                    return Ok(true);
                }
                // ST-TP-018: Pipelined multi-chunk `Q8_128` Direct RS+AG (`world >= 3`, up to 4 chunks overlapped)
                if self.world >= 3 {
                    if let Some(q8_chunk) = rdma.wide_bf16_direct_rsag_q8_chunk(n) {
                        let align = 256 * self.world;
                        let min_b = rdma.direct_rsag_min_bytes();
                        let mut off = 0usize;
                        let mut batch: Vec<(u64, usize)> = Vec::with_capacity(8);
                        while off < n {
                            let rem = n - off;
                            if rem >= align && rem * 2 >= min_b {
                                let c = if rem > q8_chunk {
                                    q8_chunk
                                } else {
                                    (rem / align) * align
                                };
                                batch.push((base_ptr + (off * 2) as u64, c));
                                off += c;
                            } else {
                                break;
                            }
                        }
                        if !batch.is_empty()
                            && rdma.all_reduce_bf16_rsag_q8_batch_raw(compute_stream, stream, &batch, 0)?
                        {
                            if off == n {
                                return Ok(true);
                            }
                            let rem = n - off;
                            if rem % 8 == 0
                                && rdma.all_reduce_bf16_io_raw(
                                    compute_stream,
                                    stream,
                                    base_ptr + (off * 2) as u64,
                                    rem,
                                )?
                            {
                                return Ok(true);
                            }
                            anyhow::bail!(
                                "nemochonk bf16 rsag_q8 batch tail failed at off={off} n={n}"
                            );
                        }
                    }
                }
                if self.world >= 3
                    && rdma.all_reduce_bf16_io_pipe_wn_raw(compute_stream, stream, base_ptr, n)?
                {
                    return Ok(true);
                }
                let cap_bytes = if self.world == 2 {
                    crate::tp::TP_SLOT_BYTES
                } else {
                    rdma.single_cap_bytes()
                };
                let max_elems = (cap_bytes.saturating_sub(64) / 2) & !7usize;
                if max_elems == 0 {
                    return Ok(false);
                }
                if n <= max_elems {
                    return rdma.all_reduce_bf16_io_raw(compute_stream, stream, base_ptr, n);
                }
                let mut off = 0usize;
                while off < n {
                    let chunk = (n - off).min(max_elems);
                    let ok = rdma.all_reduce_bf16_io_raw(
                        compute_stream,
                        stream,
                        base_ptr + (off * 2) as u64,
                        chunk,
                    )?;
                    if !ok {
                        if off == 0 {
                            return Ok(false);
                        }
                        anyhow::bail!("nemochonk bf16 chunk AR failed mid-transfer at off={off} n={n}");
                    }
                    off += chunk;
                }
                Ok(true)
            }
        }
    }

    /// Stage-only K1 for consumer-fused BF16-IO RDMA collect + wide_write + wide_read_{dual_,}norm.
    /// Returns `Ok(Some(plan))` when staged directly on `compute_stream`; `Ok(None)` when
    /// callers should fall back to standard `all_reduce_bf16_native` + `wide_write`.
    pub fn stage_only_bf16(
        &self,
        dev: &Arc<CudaDevice>,
        compute_stream: sys::CUstream,
        local_ptr: u64,
        n: usize,
    ) -> Result<Option<NcStagePlan>> {
        if n == 0 || self.world <= 1 || n % 8 != 0 {
            return Ok(None);
        }
        match &self.kind {
            Kind::Solo => Ok(None),
            Kind::Rdma { rdma, .. } => {
                let Some(plan) = rdma.folded_xchg_plan(n, false) else {
                    return Ok(None);
                };
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("nemochonk ctx bind: {e}"))?;
                NC_REDUCES.fetch_add(1, Ordering::Relaxed);
                NC_BYTES.fetch_add((n * 2) as u64, Ordering::Relaxed);
                let ok = rdma.stage_only_raw(compute_stream, local_ptr, n, false)?;
                Ok(if ok { Some(plan) } else { None })
            }
        }
    }

    /// Decoupled PDL (`ST-TP-032`) stage-only eligibility for BF16 `stage_only_raw_dpdl` + `collect_wide_write_norm`.
    pub fn stage_only_bf16_dpdl_plan(&self, n: usize, n_slices: usize) -> Option<(u64, NcStagePlan)> {
        if n == 0 || self.world <= 1 || n % 8 != 0 || n_slices < 2 {
            return None;
        }
        match &self.kind {
            Kind::Solo => None,
            Kind::Rdma { rdma, .. } => {
                let plan = rdma.folded_xchg_plan(n, false)?;
                let rdy = rdma.dpdl_rdy_for(n, 2, n_slices)?;
                Some((rdy, plan))
            }
        }
    }

    /// Decoupled PDL (`ST-TP-032`) stage-only K1 overlapping producer writes (`dpdl_rdy[0..n_slices)`).
    pub fn stage_only_bf16_dpdl(
        &self,
        dev: &Arc<CudaDevice>,
        compute_stream: sys::CUstream,
        local_ptr: u64,
        n: usize,
        n_slices: usize,
    ) -> Result<bool> {
        if n == 0 || self.world <= 1 || n % 8 != 0 {
            return Ok(false);
        }
        match &self.kind {
            Kind::Solo => Ok(false),
            Kind::Rdma { rdma, .. } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("nemochonk ctx bind: {e}"))?;
                let ok = rdma.stage_only_raw_dpdl(compute_stream, local_ptr, n, n_slices, false)?;
                if ok {
                    NC_REDUCES.fetch_add(1, Ordering::Relaxed);
                    NC_BYTES.fetch_add((n * 2) as u64, Ordering::Relaxed);
                }
                Ok(ok)
            }
        }
    }

    /// Decoupled PDL (`ST-TP-032`) per-slice ready flag pointer for native BF16-IO 1-RTT AllReduce.
    pub fn dpdl_rdy_for_bf16(&self, n: usize, n_slices: usize) -> Option<u64> {
        if n == 0 || self.world <= 1 || n % 8 != 0 || (n * 2) % n_slices != 0 {
            return None;
        }
        match &self.kind {
            Kind::Solo => None,
            Kind::Rdma { rdma, .. } => rdma.dpdl_rdy_for(n, 2, n_slices),
        }
    }

    /// Decoupled PDL (`ST-TP-032`) native BF16-IO 1-RTT AllReduce overlapping producer epilogue.
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_bf16_io_dpdl(
        &self,
        dev: &Arc<CudaDevice>,
        compute_stream: sys::CUstream,
        bf16_ptr: u64,
        n: usize,
        n_slices: usize,
        rows: usize,
        row_bytes: usize,
    ) -> Result<bool> {
        if n == 0 || self.world <= 1 {
            return Ok(true);
        }
        match &self.kind {
            Kind::Solo => Ok(true),
            Kind::Rdma { rdma, stream, .. } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("nemochonk ctx bind: {e}"))?;
                let ok = rdma.all_reduce_bf16_io_dpdl_raw(
                    compute_stream,
                    stream,
                    bf16_ptr,
                    n,
                    n_slices,
                    rows,
                    row_bytes,
                )?;
                if ok {
                    NC_REDUCES.fetch_add(1, Ordering::Relaxed);
                    NC_BYTES.fetch_add((n * 2) as u64, Ordering::Relaxed);
                }
                Ok(ok)
            }
        }
    }

    /// Canonical FP32 in-place all-reduce on GPU device pointer `base` (`n` floats).
    /// Graph-capturable when `raw_stream` is actively capturing!
    pub fn all_reduce(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        base: u64,
        n: usize,
    ) -> Result<()> {
        self.all_reduce_mode(dev, raw_stream, base, n, false)
    }

    /// `ST-TP-002`/`ST-TP-030` BF16-wire activation AllReduce on FP32 `base` (`n` floats):
    /// halves RDMA wire traffic across `TP=2,3,4,6,8` and keeps larger frames in 1-RTT PDL.
    pub fn all_reduce_act(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        base: u64,
        n: usize,
    ) -> Result<()> {
        self.all_reduce_mode(dev, raw_stream, base, n, n % 4 == 0)
    }

    fn all_reduce_mode(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        base: u64,
        n: usize,
        act_b16: bool,
    ) -> Result<()> {
        if n == 0 || self.world <= 1 {
            return Ok(());
        }
        let elem_bytes = if act_b16 { 2 } else { 4 };
        NC_REDUCES.fetch_add(1, Ordering::Relaxed);
        NC_BYTES.fetch_add((n * elem_bytes) as u64, Ordering::Relaxed);
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma {
                rdma,
                stream,
                ev_in,
                ev_out,
            } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("nemochonk ctx bind: {e}"))?;
                let wide_row = if self.hidden > 0 && n % self.hidden == 0 {
                    Some(self.hidden)
                } else {
                    None
                };
                let slot_cap = if self.world == 2 {
                    crate::tp_xport::EPOCH_FLOATS * 4
                } else {
                    SINGLE_CAP_BYTES
                };
                let capturing = if raw_stream.is_null() {
                    false
                } else {
                    let mut st = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
                    unsafe {
                        sys::cuStreamIsCapturing(raw_stream, &mut st) == sys::CUresult::CUDA_SUCCESS
                            && st == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
                    }
                };
                let run_one = |s: sys::CUstream, ptr: u64, len: usize, wr: Option<usize>| -> Result<()> {
                    if act_b16 {
                        rdma.all_reduce_raw_b16(s, stream, ptr, len, wr)
                    } else {
                        rdma.all_reduce_raw(s, stream, ptr, len, wr)
                    }
                };
                if !raw_stream.is_null() && n * elem_bytes > slot_cap {
                    if capturing {
                        let align = if wide_row.is_some()
                            && self.hidden > 0
                            && self.hidden * elem_bytes <= slot_cap
                        {
                            self.hidden
                        } else {
                            4
                        };
                        let max_chunk = ((slot_cap / elem_bytes) / align).max(1) * align;
                        let mut off = 0usize;
                        while off < n {
                            let len = (n - off).min(max_chunk);
                            let sub_wide = if self.hidden > 0 && len % self.hidden == 0 {
                                Some(self.hidden)
                            } else {
                                None
                            };
                            run_one(raw_stream, base + (off * 4) as u64, len, sub_wide)?;
                            off += len;
                        }
                        Ok(())
                    } else {
                        stream_order(raw_stream, stream.stream, ev_in)?;
                        run_one(std::ptr::null_mut(), base, n, wide_row)?;
                        stream_order(stream.stream, raw_stream, ev_out)?;
                        Ok(())
                    }
                } else {
                    run_one(raw_stream, base, n, wide_row)
                }
            }
        }
    }

    /// True when Sequence-Parallel (`ST-TP-031`) row collectives are ready across all ranks.
    pub fn sp_ready(&self) -> bool {
        if self.world <= 1 {
            return false;
        }
        match &self.kind {
            Kind::Solo => false,
            Kind::Rdma { rdma, .. } => rdma.sp_ready(),
        }
    }

    /// `ST-TP-031` Sequence-Parallel BF16-wire in-place row-block reduce-scatter (`TP=2..8`).
    pub fn sp_reduce_scatter_bf16(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        base: u64,
        row_len: usize,
        blocks: &[(usize, usize)],
    ) -> Result<usize> {
        let wire_b = self.sp_reduce_scatter_bf16_begin(dev, caller_stream, base, row_len, blocks)?;
        self.sp_reduce_scatter_bf16_finish(caller_stream)?;
        Ok(wire_b)
    }

    /// `ST-TP-007`/`ST-TP-008`: Enqueue sequence-parallel BF16 reduce-scatter on `xport`'s async RDMA
    /// stream without blocking `caller_stream` so compute kernels can overlap until `sp_reduce_scatter_bf16_finish`.
    pub fn sp_reduce_scatter_bf16_begin(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        base: u64,
        row_len: usize,
        blocks: &[(usize, usize)],
    ) -> Result<usize> {
        if self.world <= 1 || blocks.is_empty() {
            return Ok(0);
        }
        match &self.kind {
            Kind::Solo => Ok(0),
            Kind::Rdma { rdma, stream, ev_in, .. } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("nemochonk ctx bind: {e}"))?;
                stream_order(caller_stream, stream.stream, ev_in)?;
                let wire_b = rdma.sp_reduce_scatter_bf16(stream, base, row_len, blocks)?;
                NC_REDUCES.fetch_add(1, Ordering::Relaxed);
                NC_BYTES.fetch_add(wire_b as u64, Ordering::Relaxed);
                Ok(wire_b)
            }
        }
    }

    /// Synchronize `caller_stream` with the asynchronous SP reduce-scatter launched by `sp_reduce_scatter_bf16_begin`.
    pub fn sp_reduce_scatter_bf16_finish(&self, caller_stream: sys::CUstream) -> Result<()> {
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { stream, ev_out, .. } => stream_order(stream.stream, caller_stream, ev_out),
        }
    }

    /// `ST-TP-019`/`ST-TP-031` Sequence-Parallel multi-buffer byte-exact row all-gather (`TP=2..8`).
    pub fn sp_all_gather_multi(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        bufs: &[(u64, usize)],
        blocks: &[(usize, usize)],
    ) -> Result<usize> {
        if self.world <= 1 || bufs.is_empty() || blocks.is_empty() {
            return Ok(0);
        }
        match &self.kind {
            Kind::Solo => Ok(0),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("nemochonk ctx bind: {e}"))?;
                stream_order(caller_stream, stream.stream, ev_in)?;
                let wire_b = rdma.sp_all_gather_multi(stream, bufs, blocks)?;
                stream_order(stream.stream, caller_stream, ev_out)?;
                NC_REDUCES.fetch_add(1, Ordering::Relaxed);
                NC_BYTES.fetch_add(wire_b as u64, Ordering::Relaxed);
                Ok(wire_b)
            }
        }
    }

    /// True when 1-RTT All-to-All (`Helix` DSA KV merge) is ready across all ranks.
    pub fn a2a_ready(&self) -> bool {
        if self.world <= 1 {
            return false;
        }
        match &self.kind {
            Kind::Solo => false,
            Kind::Rdma { rdma, .. } => rdma.a2a_ready(),
        }
    }

    /// 1-RTT chunked All-to-All (`Helix` DSA KV merge): `src` holds `world` contiguous slices
    /// of `slice_bytes` (16 B aligned); `dst` receives one slice per peer rank. Graph-capturable!
    pub fn all_to_all(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        src: u64,
        dst: u64,
        slice_bytes: usize,
    ) -> Result<()> {
        if self.world <= 1 || slice_bytes == 0 {
            return Ok(());
        }
        NC_REDUCES.fetch_add(1, Ordering::Relaxed);
        NC_BYTES.fetch_add((slice_bytes * (self.world - 1)) as u64, Ordering::Relaxed);
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma {
                rdma,
                stream,
                ev_in,
                ev_out,
            } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("nemochonk ctx bind: {e}"))?;
                let capturing = if caller_stream.is_null() {
                    false
                } else {
                    let mut st = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
                    unsafe {
                        sys::cuStreamIsCapturing(caller_stream, &mut st)
                            == sys::CUresult::CUDA_SUCCESS
                            && st == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
                    }
                };
                if capturing || caller_stream.is_null() {
                    rdma.all_to_all_raw(caller_stream, stream, src, dst, slice_bytes)
                } else {
                    stream_order(caller_stream, stream.stream, ev_in)?;
                    rdma.all_to_all_raw(std::ptr::null_mut(), stream, src, dst, slice_bytes)?;
                    stream_order(stream.stream, caller_stream, ev_out)?;
                    Ok(())
                }
            }
        }
    }

    /// Device-side 1-RTT AllGather over `byte_spans: &[(byte_off, byte_len)]` in-place at `base`.
    pub fn all_gather_bytes(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        base: u64,
        byte_spans: &[(usize, usize)],
    ) -> Result<()> {
        if self.world <= 1 || byte_spans.is_empty() {
            return Ok(());
        }
        let total: usize = byte_spans.iter().map(|s| s.1).sum();
        NC_REDUCES.fetch_add(1, Ordering::Relaxed);
        NC_BYTES.fetch_add(total as u64, Ordering::Relaxed);
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma {
                rdma,
                stream,
                ev_in,
                ev_out,
            } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("nemochonk ctx bind: {e}"))?;
                let capturing = if caller_stream.is_null() {
                    false
                } else {
                    let mut st = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
                    unsafe {
                        sys::cuStreamIsCapturing(caller_stream, &mut st)
                            == sys::CUresult::CUDA_SUCCESS
                            && st == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
                    }
                };
                if capturing && rdma.can_graph_all_gather() {
                    let _ = rdma.all_gather_bytes_raw(caller_stream, stream, base, byte_spans)?;
                } else {
                    stream_order(caller_stream, stream.stream, ev_in)?;
                    let _ = rdma.all_gather_bytes_raw(
                        std::ptr::null_mut(),
                        stream,
                        base,
                        byte_spans,
                    )?;
                    stream_order(stream.stream, caller_stream, ev_out)?;
                }
                Ok(())
            }
        }
    }
}

//! `glm53::tp::xport` — Velo-Fabric multi-rail RDMA collective transport (`RdmaXport`) for
//! GLM-5.3 (`H = 6144`) and GLM-5.3-Flash (`H = 4096`) across `TP1 / TP2 / TP4 / TP8`,
//! plus deterministic single-device loopback simulation.

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub const SINGLE_CAP_BYTES: usize = crate::dsv41::tp::rdma::SINGLE_CAP_BYTES_XCHG4;

struct Glm53Event(sys::CUevent);
unsafe impl Send for Glm53Event {}

impl Glm53Event {
    fn new() -> Result<Self> {
        let mut ev: sys::CUevent = std::ptr::null_mut();
        let r = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS && !ev.is_null(), "glm53 cuEventCreate: {r:?}");
        Ok(Self(ev))
    }
}

impl Drop for Glm53Event {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = sys::cuEventDestroy_v2(self.0);
            }
        }
    }
}

#[inline]
fn stream_order(src: sys::CUstream, dst: sys::CUstream, ev: &Glm53Event) -> Result<()> {
    if src == dst {
        return Ok(());
    }
    let r0 = unsafe { sys::cuEventRecord(ev.0, src) };
    ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "glm53 cuEventRecord: {r0:?}");
    let r1 = unsafe { sys::cuStreamWaitEvent(dst, ev.0, 0) };
    ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "glm53 cuStreamWaitEvent: {r1:?}");
    Ok(())
}

enum Kind {
    Solo,
    Rdma {
        rdma: crate::dsv41::tp::rdma::RdmaXport,
        stream: cudarc::driver::CudaStream,
        ev_in: Glm53Event,
        ev_out: Glm53Event,
    },
    Loop {
        txs: Vec<std::sync::mpsc::Sender<Vec<f32>>>,
        rx: std::sync::Mutex<std::sync::mpsc::Receiver<Vec<f32>>>,
        btxs: Vec<std::sync::mpsc::Sender<(usize, Vec<u8>)>>,
        brx: std::sync::Mutex<std::sync::mpsc::Receiver<(usize, Vec<u8>)>>,
        barrier: Arc<std::sync::Barrier>,
    },
}

pub struct Glm53Xport {
    pub rank: usize,
    pub world: usize,
    pub hidden: usize,
    kind: Kind,
    pub describe: String,
}
unsafe impl Send for Glm53Xport {}
unsafe impl Sync for Glm53Xport {}

static REDUCES: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

pub fn counts() -> (u64, u64) {
    (REDUCES.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed))
}

impl Glm53Xport {
    pub fn solo(hidden: usize) -> Self {
        Self {
            rank: 0,
            world: 1,
            hidden,
            kind: Kind::Solo,
            describe: "TP1 (no transport)".into(),
        }
    }

    #[inline]
    pub fn is_graph_safe(&self) -> bool {
        !matches!(self.kind, Kind::Loop { .. })
    }

    pub fn loopback_group(world: usize, hidden: usize) -> Vec<Self> {
        let mut txs = Vec::new();
        let mut rxs = Vec::new();
        let mut btxs = Vec::new();
        let mut brxs = Vec::new();
        for _ in 0..world {
            let (t, r) = std::sync::mpsc::channel::<Vec<f32>>();
            txs.push(t);
            rxs.push(r);
            let (bt, br) = std::sync::mpsc::channel::<(usize, Vec<u8>)>();
            btxs.push(bt);
            brxs.push(br);
        }
        let barrier = Arc::new(std::sync::Barrier::new(world));
        rxs.into_iter()
            .zip(brxs)
            .enumerate()
            .map(|(rank, (rx, brx))| Self {
                rank,
                world,
                hidden,
                kind: Kind::Loop {
                    txs: txs.clone(),
                    rx: std::sync::Mutex::new(rx),
                    btxs: btxs.clone(),
                    brx: std::sync::Mutex::new(brx),
                    barrier: barrier.clone(),
                },
                describe: format!("glm53 loopback rank {rank}/{world} (canonical FP32)"),
            })
            .collect()
    }

    pub fn attach(
        dev: &Arc<CudaDevice>,
        ctx: crate::tp::TpContext,
        hidden: usize,
        n_layers: usize,
    ) -> Result<Self> {
        let rdma = crate::dsv41::tp::rdma::RdmaXport::attach_with_branch(
            dev,
            ctx,
            hidden * 4,
            &crate::tp::TpBranch::Glm53,
        )?;
        let stream = crate::gpu::fork_blocking_stream(dev);
        let ev_in = Glm53Event::new()?;
        let ev_out = Glm53Event::new()?;
        let (rank, world) = (rdma.rank, rdma.world);
        let describe = format!("velo-fabric {}", rdma.describe);
        let mut x = Self {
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
        };

        for &n in &[world * 2, hidden, 8 * hidden, 16 * hidden, 64 * hidden] {
            let bad = x.self_test(dev, n)?;
            ensure!(
                bad == 0,
                "glm53 TP: transport self-test ({n} floats): {bad} wrong (rank {rank}/{world})"
            );
        }
        x.describe = format!("{}; verified {}L collectives", x.describe, n_layers * 2);
        Ok(x)
    }

    pub fn dual_on(&self) -> bool {
        match &self.kind {
            Kind::Rdma { rdma, .. } => rdma.dual_on(),
            _ => false,
        }
    }

    pub fn abort_code(&self) -> u64 {
        match &self.kind {
            Kind::Rdma { rdma, .. } => rdma.abort_code(),
            _ => 0,
        }
    }

    pub fn supports_sp(&self) -> bool {
        if self.world <= 1 {
            return false;
        }
        match &self.kind {
            Kind::Solo => false,
            Kind::Rdma { rdma, .. } => rdma.can_graph_all_gather(),
            Kind::Loop { .. } => true,
        }
    }

    /// `ST-TP-031` Sequence-Parallel in-place BF16 row-block reduce-scatter (`TP=2,4,8`).
    pub fn sp_reduce_scatter_bf16(
        &self,
        dev: &Arc<CudaDevice>,
        compute_stream: sys::CUstream,
        base_ptr: u64,
        row_len: usize,
        blocks: &[(usize, usize)],
    ) -> Result<bool> {
        if self.world <= 1 || blocks.len() != self.world || row_len == 0 || row_len % 8 != 0 {
            return Ok(false);
        }
        let tot_rows: usize = blocks.iter().map(|b| b.1 - b.0).sum();
        let own = blocks[self.rank];
        let own_rows = own.1 - own.0;
        match &self.kind {
            Kind::Solo => Ok(true),
            Kind::Rdma { rdma, stream, .. } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("ctx bind: {e}"))?;
                if self.world == 2 {
                    let peer = blocks[1 - self.rank];
                    let peer_rows = peer.1 - peer.0;
                    if own_rows == peer_rows && (own_rows * row_len) % 8 == 0 {
                        let peer_ptr = base_ptr + (peer.0 * row_len * 2) as u64;
                        let own_ptr = base_ptr + (own.0 * row_len * 2) as u64;
                        if rdma.reduce_scatter_bf16_w2_raw(
                            compute_stream,
                            stream,
                            peer_ptr,
                            own_ptr,
                            own_rows * row_len,
                        )? {
                            REDUCES.fetch_add(1, Ordering::Relaxed);
                            BYTES.fetch_add((own_rows * row_len * 2) as u64, Ordering::Relaxed);
                            return Ok(true);
                        }
                    }
                    return Ok(false);
                }
                if rdma.reduce_scatter_bf16_rows_wn_raw(
                    compute_stream,
                    stream,
                    base_ptr,
                    row_len,
                    blocks,
                )? {
                    REDUCES.fetch_add(1, Ordering::Relaxed);
                    BYTES.fetch_add(((tot_rows - own_rows) * row_len * 2) as u64, Ordering::Relaxed);
                    return Ok(true);
                }
                Ok(false)
            }
            Kind::Loop { btxs, brx, barrier, .. } => {
                crate::host_wait::stream_wait(compute_stream)
                    .map_err(|e| anyhow!("glm53 loop sp_rs wait: {e:?}"))?;
                let n_elems = tot_rows * row_len;
                let mut mine = vec![0u8; n_elems * 2];
                unsafe { result::memcpy_dtoh_sync(&mut mine, base_ptr) }
                    .map_err(|e| anyhow!("loop sp_rs dtoh: {e}"))?;
                REDUCES.fetch_add(1, Ordering::Relaxed);
                BYTES.fetch_add(((tot_rows - own_rows) * row_len * 2) as u64, Ordering::Relaxed);
                for tx in btxs {
                    tx.send((self.rank, mine.clone())).map_err(|e| anyhow!("loop sp_rs send: {e}"))?;
                }
                let mut by_rank = vec![Vec::<u8>::new(); self.world];
                {
                    let g = brx.lock().unwrap();
                    for _ in 0..self.world {
                        let (r, v) = g.recv().map_err(|e| anyhow!("loop sp_rs recv: {e}"))?;
                        by_rank[r] = v;
                    }
                }
                let own_elems = own_rows * row_len;
                let mut own_sum = vec![0u16; own_elems];
                let off0 = own.0 * row_len;
                for i in 0..own_elems {
                    let g_idx = off0 + i;
                    let mut acc = 0.0f32;
                    for r in 0..self.world {
                        let b0 = by_rank[r][g_idx * 2];
                        let b1 = by_rank[r][g_idx * 2 + 1];
                        acc += half::bf16::from_le_bytes([b0, b1]).to_f32();
                    }
                    own_sum[i] = half::bf16::from_f32(acc).to_bits();
                }
                unsafe { result::memcpy_htod_sync(base_ptr + (off0 * 2) as u64, &own_sum) }
                    .map_err(|e| anyhow!("loop sp_rs htod: {e}"))?;
                barrier.wait();
                Ok(true)
            }
        }
    }

    /// `ST-TP-031` Sequence-Parallel multi-buffer byte-exact row all-gather (`TP=2,4,8`).
    pub fn sp_all_gather_multi(
        &self,
        dev: &Arc<CudaDevice>,
        compute_stream: sys::CUstream,
        bufs: &[(u64, usize)],
        blocks: &[(usize, usize)],
    ) -> Result<bool> {
        if self.world <= 1 || bufs.is_empty() || blocks.len() != self.world {
            return Ok(true);
        }
        let own = blocks[self.rank];
        let own_rows = own.1 - own.0;
        let rb_sum: usize = bufs.iter().map(|b| b.1).sum();
        match &self.kind {
            Kind::Solo => Ok(true),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("ctx bind: {e}"))?;
                if self.world == 2 && rdma.can_graph_all_gather() {
                    let peer = blocks[1 - self.rank];
                    let peer_rows = peer.1 - peer.0;
                    if own_rows == peer_rows {
                        let mut ok_all = true;
                        for &(base, row_bytes) in bufs {
                            if row_bytes % 2 != 0 || (own_rows * (row_bytes / 2)) % 8 != 0 {
                                ok_all = false;
                                break;
                            }
                            let n_half = own_rows * (row_bytes / 2);
                            let own_ptr = base + (own.0 * row_bytes) as u64;
                            let peer_ptr = base + (peer.0 * row_bytes) as u64;
                            if !rdma.all_gather_bf16_w2_raw(
                                compute_stream,
                                stream,
                                own_ptr,
                                peer_ptr,
                                n_half,
                            )? {
                                ok_all = false;
                                break;
                            }
                        }
                        if ok_all {
                            REDUCES.fetch_add(1, Ordering::Relaxed);
                            BYTES.fetch_add((own_rows * rb_sum) as u64, Ordering::Relaxed);
                            return Ok(true);
                        }
                    }
                }
                stream_order(compute_stream, stream.stream, ev_in)?;
                let wire_b = rdma.sp_all_gather_multi(stream, bufs, blocks)?;
                stream_order(stream.stream, compute_stream, ev_out)?;
                REDUCES.fetch_add(1, Ordering::Relaxed);
                BYTES.fetch_add(wire_b as u64, Ordering::Relaxed);
                Ok(true)
            }
            Kind::Loop { btxs, brx, barrier, .. } => {
                crate::host_wait::stream_wait(compute_stream)
                    .map_err(|e| anyhow!("glm53 loop sp_ag wait: {e:?}"))?;
                for &(base, row_bytes) in bufs {
                    let own_bytes = own_rows * row_bytes;
                    let mut mine = vec![0u8; own_bytes];
                    unsafe {
                        result::memcpy_dtoh_sync(&mut mine, base + (own.0 * row_bytes) as u64)
                    }
                    .map_err(|e| anyhow!("loop sp_ag dtoh: {e}"))?;
                    for tx in btxs {
                        tx.send((self.rank, mine.clone())).map_err(|e| anyhow!("loop sp_ag send: {e}"))?;
                    }
                    let mut by_rank = vec![Vec::<u8>::new(); self.world];
                    {
                        let g = brx.lock().unwrap();
                        for _ in 0..self.world {
                            let (r, v) = g.recv().map_err(|e| anyhow!("loop sp_ag recv: {e}"))?;
                            by_rank[r] = v;
                        }
                    }
                    for r in 0..self.world {
                        if r != self.rank {
                            unsafe {
                                result::memcpy_htod_sync(
                                    base + (blocks[r].0 * row_bytes) as u64,
                                    &by_rank[r],
                                )
                            }
                            .map_err(|e| anyhow!("loop sp_ag htod: {e}"))?;
                        }
                    }
                }
                REDUCES.fetch_add(1, Ordering::Relaxed);
                BYTES.fetch_add((own_rows * rb_sum) as u64, Ordering::Relaxed);
                barrier.wait();
                Ok(true)
            }
        }
    }

    pub fn check(&self, what: &str) -> Result<()> {
        let c = self.abort_code();
        ensure!(
            c == 0,
            "glm53 TP rank {}: Velo-Fabric ABORTED (code {c:#x}) noticed {what}",
            self.rank
        );
        Ok(())
    }

    /// Native 1-RTT BF16-in / BF16-out dual-rail PDL AllReduce directly on `compute_stream` (`ST-TP-002`)!
    /// Decoupled PDL (`arXiv:2612.16928` §3.3): returns GPU `dpdl_rdy` pointer iff a 1-RTT native
    /// BF16-IO exchange of `n` elements with `n_slices` contiguous slices will execute via DPDL stage.
    pub fn dpdl_rdy_for_bf16(&self, n: usize, n_slices: usize) -> Option<u64> {
        if self.world <= 1 || n == 0 || n % 8 != 0 {
            return None;
        }
        match &self.kind {
            Kind::Rdma { rdma, .. } => rdma.dpdl_rdy_for(n, 2, n_slices),
            _ => None,
        }
    }

    /// Decoupled PDL (`arXiv:2612.16928` §3.3): 1-RTT native BF16-IO all-reduce paired with a
    /// producer that published `dpdl_rdy[0..n_slices) = 1`.
    pub fn all_reduce_bf16_native_dpdl(
        &self,
        dev: &Arc<CudaDevice>,
        compute_stream: sys::CUstream,
        base_ptr: u64,
        n: usize,
        n_slices: usize,
    ) -> Result<bool> {
        if n == 0 {
            return Ok(true);
        }
        match &self.kind {
            Kind::Solo => Ok(true),
            Kind::Rdma { rdma, stream, .. } => {
                if n % 8 != 0 {
                    return Ok(false);
                }
                REDUCES.fetch_add(1, Ordering::Relaxed);
                BYTES.fetch_add((n * 2) as u64, Ordering::Relaxed);
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("ctx bind: {e}"))?;
                rdma.all_reduce_bf16_io_dpdl_raw(compute_stream, stream, base_ptr, n, n_slices, 1, n * 2)
            }
            Kind::Loop { .. } => Ok(false),
        }
    }

    /// Automatically chooses 2-RTT `Q8_128` Direct RS+AG for wide prefill (`world >= 3` -> 4x less RDMA wire!)
    /// and 1-RTT native BF16 PDL (chunked if `n > single_cap`) for decode/verify (`2x` less wire, 0 `bf16<->f32`
    /// launches, 0 cross-stream event hops, 100% CUDA-Graph capturable!).
    /// Returns `Ok(true)` when handled natively in-place; returns `Ok(false)` when caller should fall back to
    /// FP32 scratch (`Loop` loopback transport or `n % 8 != 0`).
    pub fn all_reduce_bf16_native(
        &self,
        dev: &Arc<CudaDevice>,
        compute_stream: sys::CUstream,
        base_ptr: u64,
        n: usize,
    ) -> Result<bool> {
        if n == 0 {
            return Ok(true);
        }
        match &self.kind {
            Kind::Solo => Ok(true),
            Kind::Rdma { rdma, stream, .. } => {
                if n % 8 != 0 {
                    return Ok(false);
                }
                REDUCES.fetch_add(1, Ordering::Relaxed);
                BYTES.fetch_add((n * 2) as u64, Ordering::Relaxed);
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("ctx bind: {e}"))?;

                // Wave 5B (`ST-TP-030`): Pipelined G=4 World-2 dual-rail native BF16-IO All-Reduce (`36.7 GB/s`)!
                if self.world == 2 && rdma.all_reduce_bf16_io_pipe_w2_raw(compute_stream, stream, base_ptr, n)? {
                    return Ok(true);
                }

                // Wide prefill fast path (`world >= 3`): 2-RTT native BF16 Q8_128 Direct RS+AG (4x less wire)
                // over the maximal `128 * world`-aligned prefix, finishing any `< 128 * world` tail (e.g.
                // `TP=3`/`TP=6` where `H = 4096` is not divisible by 3) cleanly via native BF16-IO!
                let finish_bf16_range = |start_off: usize| -> Result<bool> {
                    let rem = n - start_off;
                    if rem == 0 {
                        return Ok(true);
                    }
                    let rem_ptr = base_ptr + (start_off * 2) as u64;
                    if self.world >= 3
                        && rdma.all_reduce_bf16_io_pipe_wn_raw(compute_stream, stream, rem_ptr, rem)?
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
                    if rem <= max_elems {
                        return rdma.all_reduce_bf16_io_raw(compute_stream, stream, rem_ptr, rem);
                    }
                    let mut roff = 0usize;
                    while roff < rem {
                        let chunk = (rem - roff).min(max_elems);
                        let ok = rdma.all_reduce_bf16_io_raw(
                            compute_stream,
                            stream,
                            rem_ptr + (roff * 2) as u64,
                            chunk,
                        )?;
                        if !ok {
                            if start_off == 0 && roff == 0 {
                                return Ok(false);
                            }
                            anyhow::bail!(
                                "glm53 all_reduce_bf16 chunk failed mid-transfer at off={} chunk={chunk} n={n}",
                                start_off + roff
                            );
                        }
                        roff += chunk;
                    }
                    Ok(true)
                };

                if let Some(q8_chunk) = rdma.wide_bf16_direct_rsag_q8_chunk(n) {
                    let g_q8 = 128 * self.world;
                    let q8_end = (n / g_q8) * g_q8;
                    if q8_end > 0 {
                        let mut off = 0usize;
                        let mut q8_ran = false;
                        while off < q8_end {
                            let chunk = (q8_end - off).min(q8_chunk);
                            let ok = rdma.all_reduce_bf16_rsag_q8_raw(
                                compute_stream,
                                stream,
                                base_ptr + (off * 2) as u64,
                                chunk,
                            )?;
                            if !ok {
                                break;
                            }
                            q8_ran = true;
                            off += chunk;
                        }
                        if q8_ran {
                            if off == n {
                                return Ok(true);
                            }
                            ensure!(
                                finish_bf16_range(off)?,
                                "glm53 all_reduce_bf16_rsag_q8 tail failed at off={off} rem={} n={n}",
                                n - off
                            );
                            return Ok(true);
                        }
                    }
                }
                finish_bf16_range(0)
            }
            Kind::Loop { .. } => Ok(false),
        }
    }

    /// In-place canonical FP32 all-reduce of `n` floats at `base` on `raw_stream` (CUDA-Graph-capturable
    /// for decode & verify `m <= 16`!).
    pub fn all_reduce(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        base: u64,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        REDUCES.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add((n * 4) as u64, Ordering::Relaxed);
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma {
                rdma,
                stream,
                ev_in,
                ev_out,
            } => {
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
                if !raw_stream.is_null() && n * 4 > slot_cap {
                    stream_order(raw_stream, stream.stream, ev_in)?;
                    rdma.all_reduce_raw(std::ptr::null_mut(), stream, base, n, wide_row)?;
                    stream_order(stream.stream, raw_stream, ev_out)?;
                    Ok(())
                } else {
                    rdma.all_reduce_raw(raw_stream, stream, base, n, wide_row)
                }
            }
            Kind::Loop { txs, rx, barrier, .. } => {
                crate::host_wait::stream_wait(raw_stream)
                    .map_err(|e| anyhow!("glm53 loop stream_wait: {e:?}"))?;
                let mut mine = vec![0.0f32; n];
                unsafe { result::memcpy_dtoh_sync(&mut mine, base) }.map_err(|e| anyhow!("loop dtoh: {e}"))?;
                let mut tagged = mine;
                tagged.push(self.rank as f32);
                for tx in txs {
                    tx.send(tagged.clone()).map_err(|e| anyhow!("loop send: {e}"))?;
                }
                let mut by_rank = vec![Vec::<f32>::new(); self.world];
                {
                    let g = rx.lock().unwrap();
                    for _ in 0..self.world {
                        let mut v = g.recv().map_err(|e| anyhow!("loop recv: {e}"))?;
                        let r = v.pop().unwrap_or(0.0) as usize;
                        by_rank[r] = v;
                    }
                }
                let mut sum = vec![0.0f32; n];
                for r in 0..self.world {
                    for i in 0..n {
                        sum[i] += by_rank[r][i];
                    }
                }
                unsafe { result::memcpy_htod_sync(base, &sum) }.map_err(|e| anyhow!("loop htod: {e}"))?;
                barrier.wait();
                Ok(())
            }
        }
    }

    fn self_test(&mut self, dev: &Arc<CudaDevice>, n: usize) -> Result<usize> {
        use cudarc::driver::DevicePtr;
        let host: Vec<f32> = (0..n).map(|i| ((self.rank + 1) as f32) * 0.25 + (i % 17) as f32).collect();
        let buf = dev.htod_sync_copy(&host)?;
        self.all_reduce(dev, std::ptr::null_mut(), *buf.device_ptr(), n)?;
        dev.synchronize()?;
        let got = dev.dtoh_sync_copy(&buf)?;
        let rank_sum: f32 = (1..=self.world).map(|r| r as f32 * 0.25).sum();
        let mut bad = 0usize;
        for (i, &g) in got.iter().enumerate() {
            let want = rank_sum + (self.world as f32) * ((i % 17) as f32);
            if (g - want).abs() > 1e-3 {
                bad += 1;
            }
        }
        Ok(bad)
    }
}

//! `hy4::model::kv` — Hybrid Sparse+SWA KV cache manager (`PlanePool` 2 MiB lazy VMM paging on
//! the 12 Indexed-Sparse layers + compact rolling `SWA-512` rings on the 30 SWA layers),
//! indexer staging buffers (`tok_k_buf`, `tok_pos3`, `group_k`), `PFXPOOL2` prefix snapshots,
//! and `/btw` zero-copy `alias_fork` / `privatize_past` support.

use crate::hy4::config::{Hy4Config, Hy4KvDtype, LayerAttnKind};
use crate::hy4::gpu::dp;
use crate::hy4::tp::shard::Hy4Shard;
use crate::kv_vmm::planes::{KvBuf, PlanePool};
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use std::sync::Arc;

pub const SWA_RING_CAP: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMode {
    Bf12,
    Fp8,
    Nvfp4,
    Bf16,
}

impl KvMode {
    pub fn from_opts() -> Self {
        Self::from_opts_checked().unwrap_or(Self::Bf12)
    }

    pub fn from_opts_checked() -> Result<Self> {
        let Some(raw) = crate::opts::lookup("kv-cache").and_then(crate::opts::get) else {
            return Ok(Self::Bf12);
        };
        Ok(match Hy4KvDtype::parse(&raw)? {
            Hy4KvDtype::Bf12 => Self::Bf12,
            Hy4KvDtype::Fp8 => Self::Fp8,
            Hy4KvDtype::Nvfp4 => Self::Nvfp4,
            Hy4KvDtype::Bf16 => Self::Bf16,
        })
    }

    pub const fn to_hy4(self) -> Hy4KvDtype {
        match self {
            Self::Bf12 => Hy4KvDtype::Bf12,
            Self::Fp8 => Hy4KvDtype::Fp8,
            Self::Nvfp4 => Hy4KvDtype::Nvfp4,
            Self::Bf16 => Hy4KvDtype::Bf16,
        }
    }

    pub const fn kv_fmt_id(self) -> i32 {
        match self {
            Self::Bf12 => 0,
            Self::Fp8 => 1,
            Self::Nvfp4 => 2,
            Self::Bf16 => 3,
        }
    }

    pub const fn row_bytes(self) -> usize {
        self.to_hy4().slot_bytes()
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf12 => "bf12",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
            Self::Bf16 => "bf16",
        }
    }
}

pub struct LayerKvState {
    pub is_sparse: bool,
    pub ring_cap: usize, // 0 => sparse full sequence [0..max_seq), >0 => SWA rolling ring
    pub row_bytes: usize,
    pub cap_rows: usize,
    pub kv_buf: KvBuf<u8>,
    pub tok_k_buf: Option<KvBuf<f32>>, // [max_seq, 128]
    pub tok_pos3: Option<KvBuf<i32>>,  // [max_seq, 3]
    pub group_k: Option<KvBuf<u16>>,   // [max_seq / kpool + 2, 128]
}

impl LayerKvState {
    pub fn kv_ptr(&self) -> u64 {
        dp(&self.kv_buf)
    }

    pub fn allocated_bytes(&self) -> (u64, u64) {
        let kv = self.kv_buf.len() as u64;
        let idx = self.tok_k_buf.as_ref().map_or(0, |b| (b.len() * 4) as u64)
            + self.tok_pos3.as_ref().map_or(0, |b| (b.len() * 4) as u64)
            + self.group_k.as_ref().map_or(0, |b| (b.len() * 2) as u64);
        (kv, idx)
    }
}

pub struct Hy4SequenceState {
    pub slot_idx: usize,
    pub hidden_size: usize,
    pub index_topk: usize,
    pub seq_len: usize,
    /// Highest positional index ever written into rolling `SWA_RING_CAP` layers on this slot.
    pub swa_peak_pos: usize,
    /// Earliest positional index guaranteed un-overwritten inside this slot's rolling `SWA_RING_CAP` rings.
    pub swa_valid_from: usize,
    pub max_seq_len: usize,
    pub kv_mode: KvMode,
    pub kpool: usize,
    pub layers: Vec<LayerKvState>,
    pub tok_history: Vec<u32>,
    pub last_x_norm: Option<CudaSlice<u16>>,
    pub last_q_lat: Option<CudaSlice<u16>>,
    pub dfly_h_prev_ring: CudaSlice<u16>, // [MAX_VERIFY_HY4 * hidden_size] BF16
    pub dfly_h_prev_row: usize,
    pub dfly_verify_base: usize,
    pub dfly_verify_len: usize,
    pub dfly_tgt_sel: CudaSlice<i32>,     // [8 * index_topk] per-slot cached DFly2 target top-K indices
    pub dfly_tgt_sel_len: CudaSlice<i32>, // [8]
}

pub struct Hy4PrefixSnapshot {
    pub row_start: usize,
    pub seq_len: usize,
    pub kv_mode: KvMode,
    /// Per sparse layer delta rows `[row_start..seq_len) * row_bytes`, and SWA ring tail window bytes.
    pub sparse_kv: Vec<CudaSlice<u8>>,
    pub sparse_tok_k: Vec<CudaSlice<f32>>,
    pub sparse_tok_pos3: Vec<CudaSlice<i32>>,
    pub sparse_group_k: Vec<CudaSlice<u16>>,
    pub sparse_g0: usize,
    pub swa_tail_start: usize,
    pub swa_kv: Vec<CudaSlice<u8>>,
    pub history_tail: Vec<u32>,
    pub byte_cost: usize,
}

#[inline]
pub(crate) fn swa_ring_lost_before(swa_peak_pos: usize, swa_valid_from: usize) -> usize {
    swa_valid_from.max(swa_peak_pos.saturating_sub(SWA_RING_CAP))
}

#[inline]
pub(crate) fn swa_window_intact(
    seq_len: usize,
    swa_peak_pos: usize,
    swa_valid_from: usize,
    reuse: usize,
    swa_window: usize,
) -> bool {
    let needed_start = reuse.saturating_sub(swa_window);
    let lost_before = swa_ring_lost_before(swa_peak_pos, swa_valid_from);
    reuse <= seq_len && lost_before <= needed_start
}

impl Hy4SequenceState {
    pub fn estimate_slot_bytes(cfg: &Hy4Config, max_seq_len: usize, kv_mode: KvMode) -> u64 {
        let row_b = kv_mode.row_bytes() as u64;
        let n_sparse = cfg.layer_attn.iter().filter(|k| matches!(k, LayerAttnKind::IndexedSparse)).count() as u64;
        let n_swa = (cfg.num_hidden_layers as u64).saturating_sub(n_sparse);
        let kpool = cfg.index_kpool.max(1);
        let max_g = (max_seq_len / kpool + 4) as u64;
        let sparse_kv = n_sparse * (max_seq_len as u64) * row_b;
        let sparse_idx = n_sparse * ((max_seq_len as u64) * (128 * 4 + 3 * 4) + max_g * 128 * 2);
        let swa_bytes = n_swa * (SWA_RING_CAP.min(max_seq_len.max(SWA_RING_CAP)) as u64) * row_b;
        sparse_kv + sparse_idx + swa_bytes
    }

    pub fn kv_allocated_bytes(&self) -> (u64, u64) {
        let mut kv = 0u64;
        let mut idx = 0u64;
        for l in &self.layers {
            let (a, b) = l.allocated_bytes();
            kv = kv.saturating_add(a);
            idx = idx.saturating_add(b);
        }
        (kv, idx)
    }

    pub fn alloc_serve_slots(
        dev: &Arc<CudaDevice>,
        cfg: &Hy4Config,
        shard: &Hy4Shard,
        max_batch: usize,
        max_seq_len: usize,
        kv_mode: KvMode,
        allow_vmm: bool,
    ) -> Result<(Vec<Self>, Option<PlanePool>)> {
        let slots_n = max_batch.max(1);
        let vmm_mode = if allow_vmm { crate::kv_vmm::mode_from_opts() } else { None };
        let per_slot = Self::estimate_slot_bytes(cfg, max_seq_len, kv_mode);
        let est_boot = if vmm_mode == Some(crate::kv_vmm::Mode::Lazy) {
            let floor_rows = 4096usize.min(max_seq_len);
            let floor_b = ((per_slot * (slots_n as u64)) * (floor_rows as u64)) / (max_seq_len.max(1) as u64);
            crate::kv_vmm::pool_bytes_from_opts().map_or(floor_b, |pb| (pb as u64).max(floor_b))
        } else if vmm_mode == Some(crate::kv_vmm::Mode::Full) {
            per_slot * (slots_n as u64)
        } else {
            per_slot
        };
        crate::memwatch::check_boot_kv_fit(
            "hy4",
            if vmm_mode.is_some() { slots_n } else { 1 },
            max_seq_len,
            est_boot,
            crate::memwatch::default_boot_headroom_bytes(shard.world <= 1),
        )?;

        if vmm_mode.is_some() {
            let floor_rows = 4096usize.min(max_seq_len);
            if let Some(mut pool) = PlanePool::from_opts(dev.clone(), slots_n, max_seq_len, floor_rows)? {
                let mut out = Vec::with_capacity(slots_n);
                for slot in 0..slots_n {
                    out.push(Self::alloc_inner(dev, cfg, max_seq_len, kv_mode, Some(&mut pool), slot)?);
                }
                pool.seal_and_map_floor()?;
                let (tk, ik) = out.iter().fold((0u64, 0u64), |(a, b), s| {
                    let (sa, sb) = s.kv_allocated_bytes();
                    (a + sa, b + sb)
                });
                crate::metrics::kv_pool_init(slots_n, max_seq_len);
                crate::metrics::kv_pool_add_bytes(0, tk);
                crate::metrics::kv_pool_add_bytes(1, ik);
                crate::metrics::kv_pool_add_bytes(2, 0);
                crate::metrics::kv_publish(std::iter::empty());
                return Ok((out, Some(pool)));
            }
        }

        let s0 = Self::alloc_inner(dev, cfg, max_seq_len, kv_mode, None, 0)?;
        let (tk, ik) = s0.kv_allocated_bytes();
        crate::metrics::kv_pool_init(slots_n, max_seq_len);
        crate::metrics::kv_pool_add_bytes(0, tk);
        crate::metrics::kv_pool_add_bytes(1, ik);
        crate::metrics::kv_pool_add_bytes(2, 0);
        crate::metrics::kv_publish(std::iter::empty());
        Ok((vec![s0], None))
    }

    pub fn alloc_standalone(dev: &Arc<CudaDevice>, cfg: &Hy4Config, max_seq_len: usize, kv_mode: KvMode) -> Result<Self> {
        Self::alloc_inner(dev, cfg, max_seq_len, kv_mode, None, 0)
    }

    pub(crate) fn alloc_inner(
        dev: &Arc<CudaDevice>,
        cfg: &Hy4Config,
        max_seq_len: usize,
        kv_mode: KvMode,
        mut pool: Option<&mut PlanePool>,
        slot_idx: usize,
    ) -> Result<Self> {
        let row_bytes = kv_mode.row_bytes();
        let kpool = cfg.index_kpool.max(1);
        let max_g = max_seq_len / kpool + 4;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);

        for l in 0..cfg.num_hidden_layers {
            let is_sparse = cfg.layer_attn[l] == LayerAttnKind::IndexedSparse;
            if is_sparse {
                if let Some(ref mut p) = pool {
                    let kv_a = p.reserve_slot_linear(slot_idx, 1, max_seq_len, row_bytes, 1, true)?;
                    let tk_a = p.reserve_slot_linear(slot_idx, 1, max_seq_len, 128 * 4, 1, true)?;
                    let tp_a = p.reserve_slot_linear(slot_idx, 1, max_seq_len, 3 * 4, 1, true)?;
                    let gk_a = p.reserve_slot_linear(slot_idx, 1, max_g, 128 * 2, kpool, true)?;
                    layers.push(LayerKvState {
                        is_sparse: true,
                        ring_cap: 0,
                        row_bytes,
                        cap_rows: max_seq_len,
                        kv_buf: unsafe { KvBuf::from_vmm(dev, kv_a, max_seq_len * row_bytes) },
                        tok_k_buf: Some(unsafe { KvBuf::from_vmm(dev, tk_a, max_seq_len * 128) }),
                        tok_pos3: Some(unsafe { KvBuf::from_vmm(dev, tp_a, max_seq_len * 3) }),
                        group_k: Some(unsafe { KvBuf::from_vmm(dev, gk_a, max_g * 128) }),
                    });
                } else {
                    layers.push(LayerKvState {
                        is_sparse: true,
                        ring_cap: 0,
                        row_bytes,
                        cap_rows: max_seq_len,
                        kv_buf: KvBuf::owned(dev.alloc_zeros::<u8>(max_seq_len * row_bytes)?),
                        tok_k_buf: Some(KvBuf::owned(dev.alloc_zeros::<f32>(max_seq_len * 128)?)),
                        tok_pos3: Some(KvBuf::owned(dev.alloc_zeros::<i32>(max_seq_len * 3)?)),
                        group_k: Some(KvBuf::owned(dev.alloc_zeros::<u16>(max_g * 128)?)),
                    });
                }
            } else {
                // Bounded rolling SWA ring (2048 rows covers 512-window + 1024 chunk + verify headroom!)
                let rcap = SWA_RING_CAP;
                layers.push(LayerKvState {
                    is_sparse: false,
                    ring_cap: rcap,
                    row_bytes,
                    cap_rows: rcap,
                    kv_buf: KvBuf::owned(dev.alloc_zeros::<u8>(rcap * row_bytes)?),
                    tok_k_buf: None,
                    tok_pos3: None,
                    group_k: None,
                });
            }
        }
        let dfly_h_prev_ring = dev.alloc_zeros::<u16>(crate::hy4::gpu::MAX_VERIFY_HY4 * cfg.hidden_size)?;
        let dfly_tgt_sel = dev.alloc_zeros::<i32>(8 * cfg.index_topk)?;
        let dfly_tgt_sel_len = dev.alloc_zeros::<i32>(8)?;
        // Drain legacy stream-0 zero-init memsets before non-blocking compute stream reads these buffers.
        dev.synchronize()?;
        Ok(Self {
            slot_idx,
            hidden_size: cfg.hidden_size,
            index_topk: cfg.index_topk,
            seq_len: 0,
            swa_peak_pos: 0,
            swa_valid_from: 0,
            max_seq_len,
            kv_mode,
            kpool,
            layers,
            tok_history: Vec::new(),
            last_x_norm: None,
            last_q_lat: None,
            dfly_h_prev_ring,
            dfly_h_prev_row: 0,
            dfly_verify_base: 0,
            dfly_verify_len: 0,
            dfly_tgt_sel,
            dfly_tgt_sel_len,
        })
    }

    #[inline]
    pub fn dfly_h_prev_ptr(&self) -> u64 {
        dp(&self.dfly_h_prev_ring) + (self.dfly_h_prev_row * self.hidden_size * 2) as u64
    }

    #[inline]
    pub fn dfly_tgt_sel_ptr(&self, idx: usize) -> u64 {
        dp(&self.dfly_tgt_sel) + (idx * self.index_topk * 4) as u64
    }

    #[inline]
    pub fn dfly_tgt_sel_len_ptr(&self, idx: usize) -> u64 {
        dp(&self.dfly_tgt_sel_len) + (idx * 4) as u64
    }

    /// Record that positions up to `pos_end` were written into the rolling `SWA_RING_CAP` ring.
    #[inline]
    pub fn note_swa_write(&mut self, pos_end: usize) {
        self.swa_peak_pos = self.swa_peak_pos.max(pos_end);
        self.swa_valid_from = self.swa_valid_from.max(pos_end.saturating_sub(SWA_RING_CAP));
    }

    /// True iff all SWA KV rows `[reuse.saturating_sub(swa_window)..reuse)` remain intact in this
    /// slot's rolling SWA ring (have not been overwritten by later ring writes `>= SWA_RING_CAP`).
    #[inline]
    pub fn is_swa_fork_safe(&self, reuse: usize, swa_window: usize) -> bool {
        swa_window_intact(
            self.seq_len,
            self.swa_peak_pos,
            self.swa_valid_from,
            reuse,
            swa_window,
        )
    }

    pub fn ensure_rows(&self, pool: Option<&PlanePool>, pos_end: usize) -> Result<()> {
        ensure!(pos_end <= self.max_seq_len, "hy4 KV overflow: {pos_end} > {}", self.max_seq_len);
        if let Some(p) = pool {
            p.ensure(self.slot_idx, pos_end)?;
        }
        Ok(())
    }

    pub fn privatize_past(&self, pool: Option<&PlanePool>, keep_rows: usize, stream: sys::CUstream) -> Result<()> {
        if let Some(p) = pool {
            let _ = p.privatize_past(self.slot_idx, keep_rows, stream)?;
        }
        Ok(())
    }

    pub fn rollback(&mut self, pool: Option<&PlanePool>, keep_len: usize, stream: sys::CUstream) -> Result<()> {
        if keep_len < self.seq_len {
            self.seq_len = keep_len;
            if self.tok_history.len() > keep_len {
                self.tok_history.truncate(keep_len);
            }
            if self.dfly_verify_len > 0
                && keep_len > self.dfly_verify_base
                && keep_len <= self.dfly_verify_base + self.dfly_verify_len
            {
                self.dfly_h_prev_row = keep_len - self.dfly_verify_base - 1;
                self.dfly_verify_len = keep_len - self.dfly_verify_base;
            } else {
                self.dfly_verify_len = 0;
                self.dfly_h_prev_row = 0;
            }
            if let Some(p) = pool {
                let _ = p.truncate(self.slot_idx, keep_len, stream)?;
            }
        }
        Ok(())
    }

    /// Zero-copy prefix fork from `src` up to `keep_len` tokens: uses hardware read-only VMM page
    /// aliasing + CoW `copy_fork_tail` on Sparse layers when `PlanePool` is active, and direct
    /// async D2D slice copy for remaining non-VMM/SWA buffers.
    pub fn alias_fork_from(
        &mut self,
        src: &Self,
        pool: Option<&PlanePool>,
        keep_len: usize,
        swa_window: usize,
        stream: sys::CUstream,
    ) -> Result<()> {
        ensure!(keep_len <= src.seq_len && keep_len <= self.max_seq_len);
        ensure!(
            src.is_swa_fork_safe(keep_len, swa_window),
            "hy4 alias_fork_from: src slot {} SWA ring wrapped past reuse window (keep_len={keep_len}, swa_window={swa_window}, swa_peak={}, swa_valid_from={})",
            src.slot_idx,
            src.swa_peak_pos,
            src.swa_valid_from
        );
        self.reset(pool, stream)?;
        let swa_start = keep_len.saturating_sub(swa_window.min(SWA_RING_CAP)).max(src.swa_valid_from);
        if let Some(p) = pool {
            let plan = p.alias_fork(src.slot_idx, self.slot_idx, keep_len, stream)?;
            if let Err(e) = p.ensure(self.slot_idx, keep_len) {
                p.alias_rollback(self.slot_idx, &plan, stream);
                return Err(e);
            }
            p.copy_fork_tail(&plan, stream)?;
            p.note_fork();
            let row_b = self.kv_mode.row_bytes();
            for (sl, dl) in src.layers.iter().zip(self.layers.iter_mut()) {
                if !dl.is_sparse && keep_len > swa_start {
                    let start = keep_len.saturating_sub(dl.ring_cap).max(swa_start);
                    for r in start..keep_len {
                        let ss = r % sl.ring_cap;
                        let ds = r % dl.ring_cap;
                        d2d(stream, dl.kv_ptr() + (ds * row_b) as u64, sl.kv_ptr() + (ss * row_b) as u64, row_b)?;
                    }
                }
            }
        } else {
            self.ensure_rows(None, keep_len)?;
            let row_b = self.kv_mode.row_bytes();
            let ng = keep_len / self.kpool;
            for (sl, dl) in src.layers.iter().zip(self.layers.iter_mut()) {
                if dl.is_sparse {
                    if keep_len > 0 {
                        d2d(stream, dl.kv_ptr(), sl.kv_ptr(), keep_len * row_b)?;
                        d2d(stream, dp(dl.tok_k_buf.as_ref().unwrap()), dp(sl.tok_k_buf.as_ref().unwrap()), keep_len * 128 * 4)?;
                        d2d(stream, dp(dl.tok_pos3.as_ref().unwrap()), dp(sl.tok_pos3.as_ref().unwrap()), keep_len * 3 * 4)?;
                    }
                    if ng > 0 {
                        d2d(stream, dp(dl.group_k.as_ref().unwrap()), dp(sl.group_k.as_ref().unwrap()), ng * 128 * 2)?;
                    }
                } else if keep_len > swa_start {
                    let start = keep_len.saturating_sub(dl.ring_cap).max(swa_start);
                    for r in start..keep_len {
                        let ss = r % sl.ring_cap;
                        let ds = r % dl.ring_cap;
                        d2d(stream, dl.kv_ptr() + (ds * row_b) as u64, sl.kv_ptr() + (ss * row_b) as u64, row_b)?;
                    }
                }
            }
        }
        self.seq_len = keep_len;
        self.swa_peak_pos = keep_len;
        self.swa_valid_from = swa_start;
        self.tok_history = src.tok_history[..keep_len.min(src.tok_history.len())].to_vec();
        if keep_len > 0
            && src.dfly_verify_len > 0
            && keep_len > src.dfly_verify_base
            && keep_len <= src.dfly_verify_base + src.dfly_verify_len
        {
            let src_row = keep_len - src.dfly_verify_base - 1;
            let row_bytes = self.hidden_size * 2;
            d2d(
                stream,
                dp(&self.dfly_h_prev_ring),
                dp(&src.dfly_h_prev_ring) + (src_row * row_bytes) as u64,
                row_bytes,
            )?;
            self.dfly_verify_base = keep_len - 1;
            self.dfly_verify_len = 1;
            self.dfly_h_prev_row = 0;
        }
        Ok(())
    }

    pub fn reset(&mut self, pool: Option<&PlanePool>, stream: sys::CUstream) -> Result<()> {
        self.seq_len = 0;
        self.swa_peak_pos = 0;
        self.swa_valid_from = 0;
        self.tok_history.clear();
        self.dfly_verify_base = 0;
        self.dfly_verify_len = 0;
        self.dfly_h_prev_row = 0;
        unsafe {
            let r = sys::cuMemsetD8Async(dp(&self.dfly_tgt_sel_len), 0, 32, stream);
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "hy4 reset dfly_tgt_sel_len: {r:?}");
        }
        if let Some(p) = pool {
            let _ = p.truncate(self.slot_idx, 0, stream)?;
        }
        Ok(())
    }

    pub fn capture_snapshot(
        &self,
        dev: &Arc<CudaDevice>,
        stream: sys::CUstream,
        row_start: usize,
        swa_window: usize,
    ) -> Result<Hy4PrefixSnapshot> {
        ensure!(row_start <= self.seq_len);
        ensure!(
            self.is_swa_fork_safe(self.seq_len, swa_window),
            "hy4 capture_snapshot: SWA ring wrapped past swa_window (seq_len={}, swa_window={swa_window}, swa_peak={}, swa_valid_from={})",
            self.seq_len,
            self.swa_peak_pos,
            self.swa_valid_from
        );
        let row_b = self.kv_mode.row_bytes();
        let rows = self.seq_len - row_start;
        let g0 = row_start / self.kpool;
        let g1 = self.seq_len / self.kpool;
        let ng = g1.saturating_sub(g0);
        let swa_start = self.seq_len.saturating_sub(swa_window);
        let mut sparse_kv = Vec::new();
        let mut sparse_tok_k = Vec::new();
        let mut sparse_tok_pos3 = Vec::new();
        let mut sparse_group_k = Vec::new();
        let mut swa_kv = Vec::new();
        let mut byte_cost = 0usize;

        for l in &self.layers {
            if l.is_sparse {
                sparse_kv.push(dev.alloc_zeros::<u8>(rows.max(1) * row_b)?);
                sparse_tok_k.push(dev.alloc_zeros::<f32>(rows.max(1) * 128)?);
                sparse_tok_pos3.push(dev.alloc_zeros::<i32>(rows.max(1) * 3)?);
                sparse_group_k.push(dev.alloc_zeros::<u16>(ng.max(1) * 128)?);
            } else {
                let cnt = self.seq_len - swa_start;
                swa_kv.push(dev.alloc_zeros::<u8>(cnt.max(1) * row_b)?);
            }
        }
        // Drain legacy stream-0 zero-init memsets before enqueueing async D2D copies on non-blocking `stream`.
        dev.synchronize()?;
        let mut si = 0usize;
        let mut wi = 0usize;
        for l in &self.layers {
            if l.is_sparse {
                if rows > 0 {
                    d2d(stream, dp(&sparse_kv[si]), l.kv_ptr() + (row_start * row_b) as u64, rows * row_b)?;
                    d2d(stream, dp(&sparse_tok_k[si]), dp(l.tok_k_buf.as_ref().unwrap()) + (row_start * 128 * 4) as u64, rows * 128 * 4)?;
                    d2d(stream, dp(&sparse_tok_pos3[si]), dp(l.tok_pos3.as_ref().unwrap()) + (row_start * 3 * 4) as u64, rows * 3 * 4)?;
                }
                if ng > 0 {
                    d2d(stream, dp(&sparse_group_k[si]), dp(l.group_k.as_ref().unwrap()) + (g0 * 128 * 2) as u64, ng * 128 * 2)?;
                }
                byte_cost += rows * (row_b + 128 * 4 + 3 * 4) + ng * 128 * 2;
                si += 1;
            } else {
                let cnt = self.seq_len - swa_start;
                if cnt > 0 {
                    let s0 = swa_start % l.ring_cap;
                    let first = (l.ring_cap - s0).min(cnt);
                    d2d(stream, dp(&swa_kv[wi]), l.kv_ptr() + (s0 * row_b) as u64, first * row_b)?;
                    if cnt > first {
                        d2d(stream, dp(&swa_kv[wi]) + (first * row_b) as u64, l.kv_ptr(), (cnt - first) * row_b)?;
                    }
                    byte_cost += cnt * row_b;
                }
                wi += 1;
            }
        }
        Ok(Hy4PrefixSnapshot {
            row_start,
            seq_len: self.seq_len,
            kv_mode: self.kv_mode,
            sparse_kv,
            sparse_tok_k,
            sparse_tok_pos3,
            sparse_group_k,
            sparse_g0: g0,
            swa_tail_start: swa_start,
            swa_kv,
            history_tail: self.tok_history.clone(),
            byte_cost,
        })
    }

    pub fn restore_snapshot_slice(
        &mut self,
        stream: sys::CUstream,
        snap: &Hy4PrefixSnapshot,
        pool: Option<&PlanePool>,
        limit_len: Option<usize>,
    ) -> Result<()> {
        let target = limit_len.unwrap_or(snap.seq_len).min(snap.seq_len);
        self.ensure_rows(pool, target)?;
        self.privatize_past(pool, snap.row_start, stream)?;
        let row_b = self.kv_mode.row_bytes();
        let rows = target.saturating_sub(snap.row_start);
        let ng = (target / self.kpool).saturating_sub(snap.sparse_g0);
        let mut si = 0usize;
        let mut wi = 0usize;
        for l in &mut self.layers {
            if l.is_sparse {
                if rows > 0 {
                    d2d(stream, l.kv_ptr() + (snap.row_start * row_b) as u64, dp(&snap.sparse_kv[si]), rows * row_b)?;
                    d2d(stream, dp(l.tok_k_buf.as_ref().unwrap()) + (snap.row_start * 128 * 4) as u64, dp(&snap.sparse_tok_k[si]), rows * 128 * 4)?;
                    d2d(stream, dp(l.tok_pos3.as_ref().unwrap()) + (snap.row_start * 3 * 4) as u64, dp(&snap.sparse_tok_pos3[si]), rows * 3 * 4)?;
                }
                if ng > 0 {
                    d2d(stream, dp(l.group_k.as_ref().unwrap()) + (snap.sparse_g0 * 128 * 2) as u64, dp(&snap.sparse_group_k[si]), ng * 128 * 2)?;
                }
                si += 1;
            } else if target >= snap.swa_tail_start {
                let cnt = target - snap.swa_tail_start;
                if cnt > 0 {
                    let s0 = snap.swa_tail_start % l.ring_cap;
                    let first = (l.ring_cap - s0).min(cnt);
                    d2d(stream, l.kv_ptr() + (s0 * row_b) as u64, dp(&snap.swa_kv[wi]), first * row_b)?;
                    if cnt > first {
                        d2d(stream, l.kv_ptr(), dp(&snap.swa_kv[wi]) + (first * row_b) as u64, (cnt - first) * row_b)?;
                    }
                }
                wi += 1;
            } else {
                anyhow::bail!(
                    "hy4 restore_snapshot_slice: target={target} < swa_tail_start={}",
                    snap.swa_tail_start
                );
            }
        }
        self.seq_len = target;
        self.swa_peak_pos = target;
        self.swa_valid_from = snap.swa_tail_start;
        self.tok_history = snap.history_tail[..target.min(snap.history_tail.len())].to_vec();
        Ok(())
    }
}

#[inline]
fn d2d(stream: sys::CUstream, dst: u64, src: u64, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, stream) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "hy4 kv d2d({bytes} B): {r:?}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swa_wrap_guard_blocks_overwritten_prompt_forks() {
        let swa_win = 512usize;
        // Scenario 1: Prompt 155 + 1893 generated tokens (total 2048 == SWA_RING_CAP):
        // Ring has not wrapped yet -> rows [0..154) are still intact.
        assert!(swa_window_intact(2048, 2048, 0, 154, swa_win));

        // Scenario 2 (Bug #6 conc_8/16/32 exact reproduction): Prompt 155 + 2048 generated tokens
        // -> seq_len = 2203 -> ring positions [0..155) were overwritten by [2048..2203).
        // Forking reuse=154 requires SWA rows [0..154), so it MUST be rejected.
        assert!(!swa_window_intact(2203, 2203, 155, 154, swa_win));

        // Scenario 3: Long shared prefix reuse=2100 on slot at 2203 requires [1588..2100),
        // which IS still intact inside [155..2203).
        assert!(swa_window_intact(2203, 2203, 155, 2100, swa_win));

        // Scenario 4: Rollback after wrap (from peak 2203 back to keep_len 500) must remember
        // peak=2203/valid_from=155 so later reuse=154 is still rejected.
        assert!(!swa_window_intact(500, 2203, 155, 154, swa_win));

        // Scenario 5: Transitive fork preserving swa_valid_from=1988 after fork at keep_len=2500
        // allows re-forking at 2500 (`needed_start=1988`) but blocks shorter reuse=2400 (`1888 < 1988`).
        assert!(swa_window_intact(2500, 2500, 1988, 2500, swa_win));
        assert!(!swa_window_intact(2500, 2500, 1988, 2400, swa_win));
    }
}

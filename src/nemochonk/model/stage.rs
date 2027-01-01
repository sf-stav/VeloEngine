//! `nemochonk::model::stage` — Host Tier-2 KV Staging (`ST-KV-029` / `HostKvStager`),
//! NVMe Spill Serialization (`ST-KV-018`), `FrontierReplay` Cyclic GDP Ring (`ST-PF-016`),
//! and Exact `first_tok` / `slot_h_final` Verbatim Replay Snapshot Helpers (`ST-PF-025`).

use super::state::{
    DsaLayerCache, NemoChonkKvSnapshot, NemoChonkState, NC_IDX_K_STRIDE, NC_MTP_KV_STRIDE,
};
use super::{dp, NemoChonkModelDev, NemoChonkScratch};
use crate::host_kv_stage::{
    build_stage_tiles, CopySpan, HostKvStager, StageChunkOp, MAX_TILES_PER_CHUNK, STAGE_BUF_BYTES,
    STAGE_TILE_BYTES,
};
use crate::moe_tier::slab::PinnedHostBuf;
use crate::nemochonk::config::{NemoChonkConfig, NemoChonkKvDtype};
use crate::nemochonk::dflash2::Df2Snap;
use crate::nemochonk::gpu::NemoChonkKernels;
use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, CudaStream, DeviceSlice};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

/// Circular pre-conv GDP recording capacity (tokens per slot, power of 2).
pub const FRONTIER_CAP: usize = 512;
/// u16 columns one GDP head records per token: 704 of q/k/v/z, its decay and its 3 Householder betas.
pub const FRONTIER_COLS: usize = 708;
/// Rolling grid checkpoint interval inside `FrontierReplaySlot` (every 256 tokens -> `<= 256` tokens catch-up!).
pub const FRONTIER_CKPT_STRIDE: usize = 256;

/// Device-side GDP state snapshot saved at `pos % 256 == 0` inside `FrontierReplaySlot` (`~3 MiB`).
pub struct FrontierGdpCkpt {
    pub pos: usize,
    pub gdp_states: CudaSlice<u8>,
    pub gdp_conv_q: CudaSlice<u16>,
    pub gdp_conv_k: CudaSlice<u16>,
    pub gdp_conv_v: CudaSlice<u16>,
}

/// Per-slot circular pre-conv GDP recording ring (`ST-PF-016`) + rolling 256-grid GDP checkpoints.
pub struct FrontierReplaySlot {
    pub cap: usize,
    pub num_gdp: usize,
    pub gdp_hn: usize,
    /// `[num_gdp]` cyclic rings of `[cap, gdp_hn * FRONTIER_COLS] u16`.
    pub rings: Vec<CudaSlice<u16>>,
    pub valid_start: usize,
    pub valid_end: usize,
    pub ckpts: [Option<FrontierGdpCkpt>; 2],
    next_ckpt: usize,
}

impl FrontierReplaySlot {
    pub fn mode_str() -> &'static str {
        static MODE: OnceLock<String> = OnceLock::new();
        MODE.get_or_init(|| {
            crate::opts::var(crate::opt!("frontier-replay"))
                .unwrap_or_else(|_| "auto".to_string())
                .to_ascii_lowercase()
        })
        .as_str()
    }

    /// Approximate device byte footprint of one lazily allocated `FrontierReplaySlot`.
    #[inline]
    pub fn approx_bytes(num_gdp: usize, gdp_hn: usize) -> u64 {
        let ring_bytes = (FRONTIER_CAP as u64)
            .saturating_mul(num_gdp as u64)
            .saturating_mul(gdp_hn as u64)
            .saturating_mul(FRONTIER_COLS as u64)
            .saturating_mul(2);
        ring_bytes.saturating_add(12u64 << 20)
    }

    pub fn resolve_slots(cfg: &NemoChonkConfig, tp_world: usize, max_slots: usize, gdp_hn: usize) -> usize {
        if cfg.num_gdp_layers == 0 || gdp_hn == 0 || max_slots == 0 {
            return 0;
        }
        let mode = Self::mode_str();
        if matches!(mode, "off" | "0" | "false") {
            return 0;
        }
        if matches!(mode, "on" | "1" | "true") {
            return max_slots.min(16);
        }
        let avail_b = crate::memwatch::device_available_bytes();
        let avail_gb = avail_b
            .map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0))
            .unwrap_or(16.0);
        if avail_gb < 10.0 {
            crate::drprintln!(
                "[nemochonk-fr] auto-off: only {avail_gb:.1} GiB available (< 10 GiB); use --frontier-replay on to force"
            );
            return 0;
        }
        if tp_world > 1 {
            return max_slots.min(8);
        }
        if !crate::memwatch::is_integrated_uma() {
            // Reserve 14 GiB of discrete VRAM for 32-lane decode slots, speculative drafters,
            // and CUDA graph allocations before sizing auto FrontierReplay slots.
            let Some(free) = avail_b else {
                return max_slots.min(4);
            };
            let excess = free.saturating_sub(14u64 << 30);
            let per_slot = Self::approx_bytes(cfg.num_gdp_layers, gdp_hn).max(1);
            let fit = (excess / (per_slot.saturating_mul(2))) as usize;
            let cap = if avail_gb >= 40.0 { 8 } else { 4 };
            return max_slots.min(cap).min(fit);
        }
        if avail_gb >= 24.0 {
            max_slots.min(8)
        } else {
            max_slots.min(4)
        }
    }

    pub fn alloc(dev: &Arc<CudaDevice>, num_gdp: usize, gdp_hn: usize) -> Result<Self> {
        let mut rings = Vec::with_capacity(num_gdp);
        let elems = FRONTIER_CAP * gdp_hn * FRONTIER_COLS;
        for _ in 0..num_gdp {
            rings.push(dev.alloc_zeros::<u16>(elems)?);
        }
        Ok(Self {
            cap: FRONTIER_CAP,
            num_gdp,
            gdp_hn,
            rings,
            valid_start: 0,
            valid_end: 0,
            ckpts: [None, None],
            next_ckpt: 0,
        })
    }

    #[inline]
    pub fn ring_ptr(&self, gdp_idx: usize) -> u64 {
        self.rings.get(gdp_idx).map_or(0, dp)
    }

    pub fn reset(&mut self) {
        self.valid_start = 0;
        self.valid_end = 0;
        self.ckpts = [None, None];
        self.next_ckpt = 0;
    }

    pub fn clamp(&mut self, seq_len: usize) {
        self.valid_end = self.valid_end.min(seq_len);
        self.valid_start = self.valid_start.min(self.valid_end);
        for c in &mut self.ckpts {
            if c.as_ref().is_some_and(|ck| ck.pos > seq_len) {
                *c = None;
            }
        }
    }

    pub fn advance(&mut self, pos0: usize, m: usize) {
        let end = pos0 + m;
        if pos0 > self.valid_end || end < self.valid_start {
            self.valid_start = pos0;
        }
        self.valid_end = end;
        let min_start = self.valid_end.saturating_sub(self.cap);
        if self.valid_start < min_start {
            self.valid_start = min_start;
        }
    }

    pub fn maybe_save_ckpt(
        &mut self,
        dev: &Arc<CudaDevice>,
        k: &NemoChonkKernels,
        gdp_states: &CudaSlice<u8>,
        gdp_conv_q: &CudaSlice<u16>,
        gdp_conv_k: &CudaSlice<u16>,
        gdp_conv_v: &CudaSlice<u16>,
        pos: usize,
    ) -> Result<()> {
        if pos == 0 || pos < self.valid_start || pos > self.valid_end {
            return Ok(());
        }
        let latest = self.ckpts.iter().flatten().map(|c| c.pos).max();
        if let Some(lp) = latest {
            if pos <= lp || pos - lp < FRONTIER_CKPT_STRIDE {
                return Ok(());
            }
        } else if pos < FRONTIER_CKPT_STRIDE {
            return Ok(());
        }
        let idx = self.next_ckpt & 1;
        self.next_ckpt = self.next_ckpt.wrapping_add(1);
        let ck = match self.ckpts[idx].as_mut() {
            Some(existing) => {
                existing.pos = pos;
                existing
            }
            None => {
                self.ckpts[idx] = Some(FrontierGdpCkpt {
                    pos,
                    gdp_states: dev.alloc_zeros::<u8>(gdp_states.len())?,
                    gdp_conv_q: dev.alloc_zeros::<u16>(gdp_conv_q.len())?,
                    gdp_conv_k: dev.alloc_zeros::<u16>(gdp_conv_k.len())?,
                    gdp_conv_v: dev.alloc_zeros::<u16>(gdp_conv_v.len())?,
                });
                self.ckpts[idx].as_mut().unwrap()
            }
        };
        k.ptx.dtod_async(dp(&ck.gdp_states), dp(gdp_states), gdp_states.len())?;
        k.ptx.dtod_async(dp(&ck.gdp_conv_q), dp(gdp_conv_q), gdp_conv_q.len() * 2)?;
        k.ptx.dtod_async(dp(&ck.gdp_conv_k), dp(gdp_conv_k), gdp_conv_k.len() * 2)?;
        k.ptx.dtod_async(dp(&ck.gdp_conv_v), dp(gdp_conv_v), gdp_conv_v.len() * 2)?;
        Ok(())
    }

    /// Deepest rolling 256-grid checkpoint in `[valid_start ..= target_pos]`.
    pub fn best_ckpt_for(&self, target_pos: usize) -> Option<usize> {
        if target_pos < self.valid_start || target_pos > self.valid_end {
            return None;
        }
        self.ckpts
            .iter()
            .flatten()
            .filter(|c| c.pos >= self.valid_start && c.pos <= target_pos && target_pos - c.pos <= self.cap)
            .map(|c| c.pos)
            .max()
    }
}

/// Replay ONLY GDP layers from a rolling checkpoint `ckpt_pos` (or externally restored GDP state
/// at `base_pos`) up to `target_pos` (`0 < target_pos - base_pos <= FRONTIER_CAP`), keeping all
/// DSA KV rows intact and running zero MoE/DSA layers (`0-ULP` bit-identical)!
pub fn frontier_replay_gdp(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    slot: &mut NemoChonkState,
    sc: &NemoChonkScratch,
    target_pos: usize,
    external_base_pos: Option<usize>,
) -> Result<Option<(usize, usize)>> {
    let Some(fr) = slot.frontier.as_ref() else {
        return Ok(None);
    };
    if target_pos > fr.valid_end || target_pos < fr.valid_start {
        return Ok(None);
    }
    let internal_pos = fr.best_ckpt_for(target_pos);
    let base_pos = match (internal_pos, external_base_pos) {
        (Some(ip), Some(ep)) if ep >= fr.valid_start && ep <= target_pos && target_pos - ep <= fr.cap => {
            if ip >= ep {
                Some((ip, true))
            } else {
                Some((ep, false))
            }
        }
        (Some(ip), _) => Some((ip, true)),
        (None, Some(ep)) if ep >= fr.valid_start && ep <= target_pos && target_pos - ep <= fr.cap => {
            Some((ep, false))
        }
        _ => None,
    };
    let Some((bpos, use_internal_ckpt)) = base_pos else {
        return Ok(None);
    };
    if use_internal_ckpt {
        let ck = fr
            .ckpts
            .iter()
            .flatten()
            .find(|c| c.pos == bpos)
            .expect("frontier ckpt present");
        k.ptx.dtod_async(dp(&slot.gdp_states), dp(&ck.gdp_states), ck.gdp_states.len())?;
        k.ptx.dtod_async(dp(&slot.gdp_conv_q), dp(&ck.gdp_conv_q), ck.gdp_conv_q.len() * 2)?;
        k.ptx.dtod_async(dp(&slot.gdp_conv_k), dp(&ck.gdp_conv_k), ck.gdp_conv_k.len() * 2)?;
        k.ptx.dtod_async(dp(&slot.gdp_conv_v), dp(&ck.gdp_conv_v), ck.gdp_conv_v.len() * 2)?;
    }

    let n = target_pos - bpos;
    ensure!(n <= sc.max_m, "frontier replay span {n} > sc.max_m={}", sc.max_m);
    if n > 0 {
        let hn = model.shard.gdp_hn;
        let ab_stride = hn * 4;
        let raw_a_ptr = dp(&sc.gdp_ab);
        let raw_b_ptr = dp(&sc.gdp_ab) + (hn * 2) as u64;
        let mut gdp_idx = 0usize;
        for blk in &model.blocks {
            if let crate::nemochonk::gpu::weights::MixerDev::Gdp(gdp) = &blk.mixer {
                let ring_ptr = fr.ring_ptr(gdp_idx);
                k.frontier_unpack_gdp(
                    ring_ptr,
                    dp(&sc.gdp_qkvz),
                    dp(&sc.gdp_ab),
                    fr.cap,
                    bpos,
                    n,
                    hn,
                )?;
                k.gdp_conv1d_silu_fused(
                    dp(&sc.gdp_qkvz),
                    dp(&gdp.q_conv1d),
                    dp(&gdp.k_conv1d),
                    dp(&gdp.v_conv1d),
                    slot.gdp_conv_q_ptr(gdp_idx),
                    slot.gdp_conv_k_ptr(gdp_idx),
                    slot.gdp_conv_v_ptr(gdp_idx),
                    dp(&sc.gdp_q),
                    dp(&sc.gdp_k),
                    dp(&sc.gdp_v),
                    0,
                    0,
                    0,
                    n,
                    hn,
                )?;
                if n >= 2 {
                    k.gdp_simt16(
                        dp(&sc.gdp_q),
                        dp(&sc.gdp_k),
                        dp(&sc.gdp_v),
                        raw_a_ptr,
                        raw_b_ptr,
                        dp(&gdp.a_log),
                        dp(&gdp.dt_bias),
                        slot.gdp_state_ptr(gdp_idx),
                        dp(&sc.gdp_o),
                        0,
                        0,
                        0,
                        n,
                        hn,
                        model.cfg.gdp.decay_lower_bound,
                        ab_stride,
                        ab_stride,
                    )?;
                } else {
                    k.gdp_recurrent(
                        dp(&sc.gdp_q),
                        dp(&sc.gdp_k),
                        dp(&sc.gdp_v),
                        raw_a_ptr,
                        raw_b_ptr,
                        dp(&gdp.a_log),
                        dp(&gdp.dt_bias),
                        slot.gdp_state_ptr(gdp_idx),
                        dp(&sc.gdp_o),
                        0,
                        0,
                        0,
                        1,
                        hn,
                        model.cfg.gdp.decay_lower_bound,
                        ab_stride,
                        ab_stride,
                    )?;
                }
                gdp_idx += 1;
            }
        }
    }
    slot.seq_len = target_pos;
    slot.page_sigs.truncate(target_pos / crate::nemochonk::model::scratch::DSA_PAGE_SIZE);
    if let Some(fr_m) = slot.frontier.as_mut() {
        fr_m.clamp(target_pos);
    }
    Ok(Some((bpos, n)))
}

// =============================================================================
// Snapshot Exact H-State & Unified `HostKvStager` / `--kv-spill` Pack Codec
// =============================================================================

/// Attach optional prompt-end `slot_h_final` (`[D]` BF16) + deterministic `first_tok` to a snapshot (`ST-PF-025`).
pub fn attach_snapshot_first_tok_h(
    dev: &Arc<CudaDevice>,
    k: &NemoChonkKernels,
    slot: &NemoChonkState,
    snap: &mut NemoChonkKvSnapshot,
    first_tok: Option<u32>,
) -> Result<()> {
    let mut sh = dev.alloc_zeros::<u16>(slot.slot_h_final.len())?;
    k.ptx.dtod_async(dp(&sh), dp(&slot.slot_h_final), sh.len() * 2)?;
    snap.byte_cost += sh.len() * 2;
    snap.slot_h_final = Some(sh);
    let mut sm = dev.alloc_zeros::<u16>(slot.slot_h_mtp.len())?;
    k.ptx.dtod_async(dp(&sm), dp(&slot.slot_h_mtp), sm.len() * 2)?;
    snap.byte_cost += sm.len() * 2;
    snap.slot_h_mtp = Some(sm);
    snap.first_tok = first_tok;
    Ok(())
}

/// Restore prompt-end `slot_h_final` from a snapshot into `slot` (`ST-PF-025`).
pub fn restore_snapshot_h_final(
    k: &NemoChonkKernels,
    slot: &NemoChonkState,
    snap: &NemoChonkKvSnapshot,
) -> Result<()> {
    if let Some(ref sh) = snap.slot_h_final {
        k.ptx.dtod_async(dp(&slot.slot_h_final), dp(sh), sh.len() * 2)?;
    }
    if let Some(ref sm) = snap.slot_h_mtp {
        k.ptx.dtod_async(dp(&slot.slot_h_mtp), dp(sm), sm.len() * 2)?;
    } else if let Some(ref sh) = snap.slot_h_final {
        k.ptx.dtod_async(dp(&slot.slot_h_mtp), dp(sh), sh.len() * 2)?;
    }
    Ok(())
}

/// Compact metadata describing a serialized `NemoChonkKvSnapshot` payload inside a `PinnedHostBuf`
/// (shared between Tier-2 `HostKvStager` `prefix_pool` AND `--kv-spill` disk blobs).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HostSnapMeta {
    pub row_start: usize,
    pub seq_len: usize,
    pub mtp_row_start: usize,
    pub mtp_seq_len: usize,
    pub kv_dtype_code: u8,
    pub dsa_kv_bytes: Vec<usize>,
    pub dsa_idx_bytes: Vec<Option<usize>>,
    pub mtp_bytes: Option<(usize, Option<usize>)>,
    pub gdp_state_f32_len: usize,
    pub gdp_cq_u16_len: usize,
    pub gdp_ck_u16_len: usize,
    pub gdp_cv_u16_len: usize,
    pub h_u16_len: Option<usize>,
    #[serde(default)]
    pub h_mtp_u16_len: Option<usize>,
    pub page_sigs: Vec<u64>,
    pub df2_nkv: usize,
    pub df2_head_dim: usize,
    pub df2_layer_is_full: Vec<bool>,
    pub df2_layer_row_starts: Vec<usize>,
    pub df2_kc_lens: Vec<usize>,
    pub df2_vc_lens: Vec<usize>,
    pub first_tok: Option<u32>,
    pub byte_cost: usize,
    pub vl_digest: u64,
    pub snap_key: u64,
    pub total_payload_bytes: usize,
}

fn kv_dtype_to_u8(d: NemoChonkKvDtype) -> u8 {
    match d {
        NemoChonkKvDtype::Bf16 => 0,
        NemoChonkKvDtype::Fp8 => 1,
        NemoChonkKvDtype::Bf12 => 2,
        NemoChonkKvDtype::Nvfp4 => 3,
    }
}

fn u8_to_kv_dtype(v: u8) -> NemoChonkKvDtype {
    match v {
        0 => NemoChonkKvDtype::Bf16,
        1 => NemoChonkKvDtype::Fp8,
        2 => NemoChonkKvDtype::Bf12,
        _ => NemoChonkKvDtype::Nvfp4,
    }
}

fn build_stage_chunks_from_ptrs(ptrs_bytes: &[(u64, usize)]) -> Result<(usize, Vec<StageChunkOp>)> {
    let mut ops = Vec::new();
    let mut cur_spans: Vec<CopySpan> = Vec::new();
    let mut cur_chunk_bytes = 0usize;
    let mut cur_tiles = 0usize;
    let mut cur_slab_off = 0usize;
    let mut total = 0usize;

    let flush = |ops: &mut Vec<StageChunkOp>,
                 spans: &mut Vec<CopySpan>,
                 slab_off: &mut usize,
                 chunk_bytes: &mut usize,
                 tiles: &mut usize| {
        if !spans.is_empty() && *chunk_bytes > 0 {
            ops.push(StageChunkOp {
                slab_off: *slab_off,
                slab_bytes: *chunk_bytes,
                spans: std::mem::take(spans),
            });
            *slab_off += *chunk_bytes;
        }
        *chunk_bytes = 0;
        *tiles = 0;
    };

    for &(base_ptr, len) in ptrs_bytes {
        let mut off = 0usize;
        while off < len {
            let max_by_bytes = STAGE_BUF_BYTES.saturating_sub(cur_chunk_bytes);
            let max_by_tiles = MAX_TILES_PER_CHUNK.saturating_sub(cur_tiles) * STAGE_TILE_BYTES;
            let room = max_by_bytes.min(max_by_tiles);
            if room == 0 {
                flush(&mut ops, &mut cur_spans, &mut cur_slab_off, &mut cur_chunk_bytes, &mut cur_tiles);
                continue;
            }
            let step = (len - off).min(room);
            let nt = step.div_ceil(STAGE_TILE_BYTES);
            cur_spans.push(CopySpan {
                gpu_ptr: base_ptr + off as u64,
                stage_off: cur_chunk_bytes,
                n_bytes: step,
            });
            cur_chunk_bytes += step;
            cur_tiles += nt;
            off += step;
            total += step;
            if cur_chunk_bytes >= STAGE_BUF_BYTES || cur_tiles >= MAX_TILES_PER_CHUNK {
                flush(&mut ops, &mut cur_spans, &mut cur_slab_off, &mut cur_chunk_bytes, &mut cur_tiles);
            }
        }
    }
    flush(&mut ops, &mut cur_spans, &mut cur_slab_off, &mut cur_chunk_bytes, &mut cur_tiles);
    Ok((total, ops))
}

fn collect_snap_device_segments(snap: &NemoChonkKvSnapshot) -> Vec<(u64, usize)> {
    let mut segs = Vec::new();
    for kv in &snap.dsa_kv {
        if !kv.is_empty() {
            segs.push((dp(kv), kv.len()));
        }
    }
    for ix in snap.dsa_idx.iter().flatten() {
        if !ix.is_empty() {
            segs.push((dp(ix), ix.len()));
        }
    }
    if let Some((ref mkv, ref mix)) = snap.mtp_snap {
        if !mkv.is_empty() {
            segs.push((dp(mkv), mkv.len()));
        }
        if let Some(mi) = mix.as_ref() {
            if !mi.is_empty() {
                segs.push((dp(mi), mi.len()));
            }
        }
    }
    segs.push((dp(&snap.gdp_states), snap.gdp_states.len()));
    segs.push((dp(&snap.gdp_conv_q), snap.gdp_conv_q.len() * 2));
    segs.push((dp(&snap.gdp_conv_k), snap.gdp_conv_k.len() * 2));
    segs.push((dp(&snap.gdp_conv_v), snap.gdp_conv_v.len() * 2));
    if let Some(ref sh) = snap.slot_h_final {
        if !sh.is_empty() {
            segs.push((dp(sh), sh.len() * 2));
        }
    }
    if let Some(ref sm) = snap.slot_h_mtp {
        if !sm.is_empty() {
            segs.push((dp(sm), sm.len() * 2));
        }
    }
    if let Some(ref ds) = snap.df2 {
        for kslice in &ds.kc {
            if !kslice.is_empty() {
                segs.push((dp(kslice), kslice.len() * 2));
            }
        }
        for vslice in &ds.vc {
            if !vslice.is_empty() {
                segs.push((dp(vslice), vslice.len() * 2));
            }
        }
    }
    segs
}

/// Bundled `HostKvStager` + dedicated non-blocking `CudaStream` for host-GPU DMA transfers.
pub struct NcStageCtx {
    pub stager: HostKvStager,
    pub stream: CudaStream,
}

/// Create an `NcStageCtx` for Tier-2 host offload/restore using shared PTX stage kernels.
pub fn new_nc_stage_ctx(dev: &Arc<CudaDevice>) -> Result<NcStageCtx> {
    dev.bind_to_thread()?;
    let module_name = "nc_host_kv_stage_ptx";
    if dev.get_func(module_name, "stage_gather_tiles_b").is_none() {
        let ptx = cudarc::nvrtc::Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        dev.load_ptx(
            ptx,
            module_name,
            &["stage_gather_tiles_b", "stage_scatter_tiles_b"],
        )?;
    }
    let gfn = dev
        .get_func(module_name, "stage_gather_tiles_b")
        .ok_or_else(|| anyhow::anyhow!("missing stage_gather_tiles_b"))?;
    let sfn = dev
        .get_func(module_name, "stage_scatter_tiles_b")
        .ok_or_else(|| anyhow::anyhow!("missing stage_scatter_tiles_b"))?;
    let stager = HostKvStager::new(dev, gfn, sfn)?;
    let stream = dev
        .fork_default_stream()
        .map_err(|e| anyhow::anyhow!("nc stage fork_default_stream: {e:?}"))?;
    Ok(NcStageCtx { stager, stream })
}

/// Offload a GPU `NemoChonkKvSnapshot` into a pinned host buffer via `HostKvStager` (`ST-KV-029`).
pub fn offload_snapshot_to_host(
    dev: &Arc<CudaDevice>,
    k: &NemoChonkKernels,
    stager_ctx: &mut NcStageCtx,
    snap: &NemoChonkKvSnapshot,
    vl_digest: u64,
    snap_key: u64,
) -> Result<(HostSnapMeta, Arc<PinnedHostBuf>)> {
    k.sync()?;
    let segs = collect_snap_device_segments(snap);
    let (total_bytes, ops) = build_stage_chunks_from_ptrs(&segs)?;
    let mut slab = PinnedHostBuf::alloc(dev, total_bytes.max(1), true)?;
    if total_bytes > 0 {
        stager_ctx.stager.gather_to_host(&stager_ctx.stream, &mut slab, &ops)?;
    }
    let (df2_nkv, df2_head_dim, df2_layer_is_full, df2_layer_row_starts, df2_kc_lens, df2_vc_lens) =
        if let Some(ref ds) = snap.df2 {
            (
                ds.nkv,
                ds.head_dim,
                ds.layer_is_full.clone(),
                ds.layer_row_starts.clone(),
                ds.kc.iter().map(|b| b.len()).collect(),
                ds.vc.iter().map(|b| b.len()).collect(),
            )
        } else {
            (0, 0, Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
    let meta = HostSnapMeta {
        row_start: snap.row_start,
        seq_len: snap.seq_len,
        mtp_row_start: snap.mtp_row_start,
        mtp_seq_len: snap.mtp_seq_len,
        kv_dtype_code: kv_dtype_to_u8(snap.kv_dtype),
        dsa_kv_bytes: snap.dsa_kv.iter().map(|b| b.len()).collect(),
        dsa_idx_bytes: snap.dsa_idx.iter().map(|o| o.as_ref().map(|b| b.len())).collect(),
        mtp_bytes: snap.mtp_snap.as_ref().map(|(a, b)| (a.len(), b.as_ref().map(|x| x.len()))),
        gdp_state_f32_len: snap.gdp_states.len(),
        gdp_cq_u16_len: snap.gdp_conv_q.len(),
        gdp_ck_u16_len: snap.gdp_conv_k.len(),
        gdp_cv_u16_len: snap.gdp_conv_v.len(),
        h_u16_len: snap.slot_h_final.as_ref().map(|h| h.len()),
        h_mtp_u16_len: snap.slot_h_mtp.as_ref().map(|h| h.len()),
        page_sigs: snap.page_sigs.clone(),
        df2_nkv,
        df2_head_dim,
        df2_layer_is_full,
        df2_layer_row_starts,
        df2_kc_lens,
        df2_vc_lens,
        first_tok: snap.first_tok,
        byte_cost: snap.byte_cost,
        vl_digest,
        snap_key,
        total_payload_bytes: total_bytes,
    };
    Ok((meta, Arc::new(slab)))
}

/// Scatter a pinned-host `HostSnapMeta` + `PinnedHostBuf` back into a device `NemoChonkKvSnapshot`.
pub fn restore_snapshot_from_host(
    dev: &Arc<CudaDevice>,
    k: &NemoChonkKernels,
    stager_ctx: &mut NcStageCtx,
    meta: &HostSnapMeta,
    slab: &Arc<PinnedHostBuf>,
) -> Result<NemoChonkKvSnapshot> {
    let _ = k;
    let mut dsa_kv = Vec::with_capacity(meta.dsa_kv_bytes.len());
    for &b in &meta.dsa_kv_bytes {
        dsa_kv.push(dev.alloc_zeros::<u8>(b.max(1))?);
    }
    let mut dsa_idx = Vec::with_capacity(meta.dsa_idx_bytes.len());
    for &o in &meta.dsa_idx_bytes {
        dsa_idx.push(match o {
            Some(b) => Some(dev.alloc_zeros::<u8>(b.max(1))?),
            None => None,
        });
    }
    let mtp_snap = match meta.mtp_bytes {
        Some((a, b)) => {
            let ma = dev.alloc_zeros::<u8>(a.max(1))?;
            let mb = match b {
                Some(x) => Some(dev.alloc_zeros::<u8>(x.max(1))?),
                None => None,
            };
            Some((ma, mb))
        }
        None => None,
    };
    let gdp_states = dev.alloc_zeros::<u8>(meta.gdp_state_f32_len.max(1))?;
    let gdp_conv_q = dev.alloc_zeros::<u16>(meta.gdp_cq_u16_len.max(1))?;
    let gdp_conv_k = dev.alloc_zeros::<u16>(meta.gdp_ck_u16_len.max(1))?;
    let gdp_conv_v = dev.alloc_zeros::<u16>(meta.gdp_cv_u16_len.max(1))?;
    let slot_h_final = match meta.h_u16_len {
        Some(n) => Some(dev.alloc_zeros::<u16>(n.max(1))?),
        None => None,
    };
    let slot_h_mtp = match meta.h_mtp_u16_len {
        Some(n) => Some(dev.alloc_zeros::<u16>(n.max(1))?),
        None => None,
    };
    let df2 = if !meta.df2_kc_lens.is_empty() {
        let mut kc = Vec::with_capacity(meta.df2_kc_lens.len());
        let mut vc = Vec::with_capacity(meta.df2_vc_lens.len());
        for &n in &meta.df2_kc_lens {
            kc.push(dev.alloc_zeros::<u16>(n.max(1))?);
        }
        for &n in &meta.df2_vc_lens {
            vc.push(dev.alloc_zeros::<u16>(n.max(1))?);
        }
        let byte_cost = meta.df2_kc_lens.iter().chain(&meta.df2_vc_lens).map(|&n| n * 2).sum();
        Some(Df2Snap {
            row_start: meta.row_start,
            seq_len: meta.seq_len,
            nkv: meta.df2_nkv,
            head_dim: meta.df2_head_dim,
            layer_is_full: meta.df2_layer_is_full.clone(),
            layer_row_starts: meta.df2_layer_row_starts.clone(),
            kc,
            vc,
            byte_cost,
        })
    } else {
        None
    };

    let snap = NemoChonkKvSnapshot {
        row_start: meta.row_start,
        seq_len: meta.seq_len,
        mtp_row_start: meta.mtp_row_start,
        mtp_seq_len: meta.mtp_seq_len,
        kv_dtype: u8_to_kv_dtype(meta.kv_dtype_code),
        dsa_kv,
        dsa_idx,
        mtp_snap,
        gdp_states,
        gdp_conv_q,
        gdp_conv_k,
        gdp_conv_v,
        page_sigs: meta.page_sigs.clone(),
        df2,
        first_tok: meta.first_tok,
        slot_h_final,
        slot_h_mtp,
        byte_cost: meta.byte_cost,
    };
    let segs = collect_snap_device_segments(&snap);
    let (total_bytes, ops) = build_stage_chunks_from_ptrs(&segs)?;
    ensure!(
        total_bytes == meta.total_payload_bytes,
        "host KV restore size mismatch: {} != {}",
        total_bytes,
        meta.total_payload_bytes
    );
    if total_bytes > 0 {
        stager_ctx.stager.scatter_from_host(&stager_ctx.stream, slab, &ops, false)?;
        let r = unsafe { cudarc::driver::sys::cuStreamSynchronize(stager_ctx.stream.stream) };
        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuStreamSynchronize: {r:?}");
    }
    Ok(snap)
}

/// Encode `(HostSnapMeta, PinnedHostBuf)` into an NVMe `--kv-spill` byte blob (`ST-KV-018`).
pub fn encode_host_spill_blob(meta: &HostSnapMeta, slab: &PinnedHostBuf) -> Result<Vec<u8>> {
    let hdr = serde_json::to_vec(meta)?;
    let mut out = Vec::with_capacity(8 + hdr.len() + meta.total_payload_bytes);
    out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr);
    let slice = unsafe { std::slice::from_raw_parts(slab.as_ptr(), meta.total_payload_bytes) };
    out.extend_from_slice(slice);
    Ok(out)
}

/// Decode an NVMe `--kv-spill` byte blob back into `(HostSnapMeta, PinnedHostBuf)`.
pub fn decode_host_spill_blob(
    dev: &Arc<CudaDevice>,
    bytes: &[u8],
) -> Result<(HostSnapMeta, Arc<PinnedHostBuf>)> {
    ensure!(bytes.len() >= 8, "truncated spill blob");
    let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    ensure!(bytes.len() >= 8 + hlen, "truncated spill header");
    let meta: HostSnapMeta = serde_json::from_slice(&bytes[8..8 + hlen])?;
    ensure!(
        bytes.len() == 8 + hlen + meta.total_payload_bytes,
        "spill payload length mismatch"
    );
    let mut slab = PinnedHostBuf::alloc(dev, meta.total_payload_bytes.max(1), true)?;
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes[8 + hlen..].as_ptr(),
            slab.as_mut_ptr(),
            meta.total_payload_bytes,
        );
    }
    Ok((meta, Arc::new(slab)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_stage_chunks_respects_buf_and_tile_limits() {
        let segs = vec![
            (0x1000_0000u64, 17 * 1024 * 1024),
            (0x2000_0000u64, 512),
            (0x3000_0000u64, 8 * 1024 * 1024),
        ];
        let (tot, ops) = build_stage_chunks_from_ptrs(&segs).unwrap();
        assert_eq!(tot, 25 * 1024 * 1024 + 512);
        assert!(ops.len() >= 2);
        let mut expected_off = 0usize;
        for op in &ops {
            assert_eq!(op.slab_off, expected_off);
            assert!(op.slab_bytes <= STAGE_BUF_BYTES);
            let tiles = build_stage_tiles(&op.spans).unwrap();
            assert!(tiles.len() <= MAX_TILES_PER_CHUNK);
            expected_off += op.slab_bytes;
        }
        assert_eq!(expected_off, tot);
    }
}

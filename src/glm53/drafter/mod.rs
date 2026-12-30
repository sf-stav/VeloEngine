//! `glm53::drafter` — Unified CUDA-Graph-safe Speculative Drafter runtime for **both**
//! `RedHatAI/GLM-5.3-{Flash-,}speculator.dspark` (`DSparkDraftModel`) and
//! `incoai/GLM-5.3-{Flash-,}DFlash2` (`DFlash2DraftModel`), supporting BOTH greedy (`T == 0`)
//! AND full OpenAI sampled decoding (`T > 0`, `top_p`, `min_p`, `top_k`, `repetition_penalty`,
//! `frequency_penalty`, `presence_penalty`) with exact Leviathan draft distributions `(q_ids, q_probs)`!

pub mod config;
pub mod litetree;
pub mod weights;

use self::config::{DrafterConfig, DrafterKind};
use self::litetree::{
    LiteTreeBuildResult, LiteTreeHead, LiteTreeMode, LiteTreeStepCapture, LiteTreeWorkspace,
    LITETREE_MAX_K,
};
use self::weights::DrafterWeights;
use crate::glm53::gpu::weights::{Glm53Weights, LinearWeight};
use crate::glm53::gpu::{dp, Glm53Kernels, KArgs, MappedBuf};
use crate::glm53::model::graph::run_or_capture_key;
use crate::glm53::model::scratch::MAX_M;
use crate::glm53::tp::xport::Glm53Xport;
use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{fence, Ordering};
use std::sync::{Arc, OnceLock};

pub const DRAFTER_RING_CAP: usize = 2048 + 64; // sliding_window=2048 + headroom
pub const DRAFTER_MAX_INJECT: usize = 512;
const DRAFTER_MAX_SWA_SPLITS: usize = 16;

#[inline]
fn drafter_graphs_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        crate::opts::lookup("glm53-drafter-graphs")
            .and_then(crate::opts::get)
            .map(|v| crate::opts::is_on_value(&v))
            .unwrap_or(true)
    })
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct DrafterBatchInjectItem {
    pub slot_idx: usize,
    pub pos_start: usize,
    pub tap_row_off: usize,
    pub m: usize,
}

#[derive(Clone, Debug)]
pub struct DrafterSampleCfg {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub conf_threshold: f32,
}

impl Default for DrafterSampleCfg {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            conf_threshold: 0.35,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DrafterProposal {
    /// Drafted tokens `[k_verify]` (up to `8` for DSpark, `7` for DFlash2).
    pub tokens: Vec<u32>,
    /// Per-step sparse proposal distribution `q(x)` over candidate support (exact for Leviathan `T > 0`!).
    pub q_dists: Vec<Vec<(u32, f32)>>,
    /// Milestone 1: Optional dynamic branching `LiteTree` candidate + prefix cumulative ALs for roofline `M*` pruning.
    pub tree_build: Option<LiteTreeBuildResult>,
    /// Optional draft-side capture for `--glm53-log-litetree` (`None` in normal serving!).
    pub litetree_capture: Option<LiteTreeStepCapture>,
}

pub struct DrafterKvSlot {
    pub k_ring: Vec<CudaSlice<u16>>, // [n_layers][DRAFTER_RING_CAP * kvh_local * hd]
    pub v_ring: Vec<CudaSlice<u16>>, // [n_layers][DRAFTER_RING_CAP * kvh_local * hd]
    pub inj_pos_dev: MappedBuf<i32>, // [1] per-slot inject_ctx pos_start (race-free across B slots!)
    pub ctx_len: usize,
    // UMA-HiDraft `cudaMalloc` OCP FP8 E4M3 pre-RoPE archive (233 GB/s, NEVER cudaHostRegister!)
    pub arch_k_fp8: Vec<CudaSlice<u8>>,  // [n_layers][arch_cap * kvh_local * hd]
    pub arch_k_sc: Vec<CudaSlice<u16>>,  // [n_layers][arch_cap * kvh_local] (FP16 scale)
    pub arch_v_fp8: Vec<CudaSlice<u8>>,  // [n_layers][arch_cap * kvh_local * hd]
    pub arch_v_sc: Vec<CudaSlice<u16>>,  // [n_layers][arch_cap * kvh_local] (FP16 scale)
    pub arch_cap: usize,
    pub hd_score_ring: Option<CudaSlice<f32>>, // [8 * hd_page_stride] rolling Q=8 page-score ring
    pub hd_page_stride: usize,
    pub hd_q_total: usize,
    pub hd_committed_pos: usize,
    pub hd_arch_complete: bool,
}

impl DrafterKvSlot {
    pub fn alloc(dev: &Arc<CudaDevice>, w: &DrafterWeights) -> Result<Self> {
        Self::alloc_with_hidraft(dev, w, 0)
    }

    pub fn alloc_with_hidraft_slot(
        dev: &Arc<CudaDevice>,
        w: &DrafterWeights,
        max_seq_len: usize,
        slot_idx: usize,
    ) -> Result<Self> {
        let bytes_per_tok = w.cfg.num_hidden_layers * w.kvh_local * w.cfg.head_dim * 2;
        let arch_cap = crate::hidraft::archive_cap_for_slot(max_seq_len, slot_idx, bytes_per_tok);
        Self::alloc_with_arch_cap(dev, w, arch_cap)
    }

    pub fn estimate_slot_bytes(w: &DrafterWeights, max_seq_len: usize, slot_idx: usize) -> u64 {
        Self::estimate_bytes_for_dims(
            w.cfg.num_hidden_layers,
            w.kvh_local,
            w.cfg.head_dim,
            max_seq_len,
            slot_idx,
        )
    }

    pub fn estimate_bytes_for_dims(
        num_layers: usize,
        kvh_local: usize,
        head_dim: usize,
        max_seq_len: usize,
        slot_idx: usize,
    ) -> u64 {
        let nl = num_layers as u64;
        let kv_dim = (kvh_local * head_dim) as u64;
        let ring_b = nl
            .saturating_mul(DRAFTER_RING_CAP as u64)
            .saturating_mul(kv_dim)
            .saturating_mul(4);
        let bytes_per_tok = num_layers * kvh_local * head_dim * 2;
        let arch_cap = crate::hidraft::archive_cap_for_slot(max_seq_len, slot_idx, bytes_per_tok);
        let arch_b = if arch_cap > 0 {
            let hd_ring = (crate::hidraft::HIDRAFT_QUERY_WINDOW
                * crate::hidraft::pages_for(arch_cap)
                * 4) as u64;
            nl.saturating_mul(arch_cap as u64)
                .saturating_mul(kv_dim * 2 + (kvh_local as u64) * 4)
                .saturating_add(hd_ring)
        } else {
            0
        };
        ring_b.saturating_add(arch_b)
    }

    /// Estimate total post-MoE device/UMA footprint of loading a drafter + its KV slots + workspace
    /// before `Glm53Drafter::load` runs (used to size `moe-tier` L1 reserve accurately).
    pub fn estimate_boot_overhead_bytes(
        draft_dir: &Path,
        world: usize,
        vocab_local: usize,
        init_slots: usize,
        max_seq_len: usize,
    ) -> u64 {
        fn sum_dir_safetensors(dir: &Path) -> u64 {
            let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
            rd.filter_map(|e| e.ok())
                .filter_map(|e| {
                    let p = e.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                        e.metadata().ok().map(|m| m.len())
                    } else {
                        None
                    }
                })
                .sum()
        }
        let disk_bytes = sum_dir_safetensors(draft_dir)
            .saturating_add(sum_dir_safetensors(&draft_dir.join("litetree")));
        // Account for drafter weights (or ~2.25 GiB conservative fallback) + temporary BF16 load/quant staging.
        let weights_est = disk_bytes.max(2400 << 20).saturating_add(512 << 20);
        let ws_est = ((vocab_local as u64).saturating_mul(4 * 16 * 4 + 16 * 2)).saturating_add(512 << 20);
        let (nl, kvh, hd) = DrafterConfig::load(draft_dir)
            .map(|c| (c.num_hidden_layers, c.num_key_value_heads, c.head_dim))
            .unwrap_or((5, 8, 128));
        let kvh_local = kvh.div_ceil(world.max(1)).max(1);
        let kv_slots: u64 = (0..init_slots.max(1))
            .map(|si| Self::estimate_bytes_for_dims(nl, kvh_local, hd, max_seq_len, si))
            .sum();
        weights_est.saturating_add(ws_est).saturating_add(kv_slots)
    }

    pub fn alloc_with_hidraft(dev: &Arc<CudaDevice>, w: &DrafterWeights, max_seq_len: usize) -> Result<Self> {
        let arch_cap = crate::hidraft::archive_cap_for(max_seq_len);
        Self::alloc_with_arch_cap(dev, w, arch_cap)
    }

    fn alloc_with_arch_cap(dev: &Arc<CudaDevice>, w: &DrafterWeights, arch_cap: usize) -> Result<Self> {
        let kv_dim = w.kvh_local * w.cfg.head_dim;
        let cap = DRAFTER_RING_CAP * kv_dim;
        let mut k_ring = Vec::with_capacity(w.cfg.num_hidden_layers);
        let mut v_ring = Vec::with_capacity(w.cfg.num_hidden_layers);
        for _ in 0..w.cfg.num_hidden_layers {
            k_ring.push(dev.alloc_zeros::<u16>(cap)?);
            v_ring.push(dev.alloc_zeros::<u16>(cap)?);
        }
        let mut arch_k_fp8 = Vec::new();
        let mut arch_k_sc = Vec::new();
        let mut arch_v_fp8 = Vec::new();
        let mut arch_v_sc = Vec::new();
        let (hd_score_ring, hd_page_stride) = if arch_cap > 0 {
            let nl = w.cfg.num_hidden_layers;
            arch_k_fp8.reserve(nl);
            arch_k_sc.reserve(nl);
            arch_v_fp8.reserve(nl);
            arch_v_sc.reserve(nl);
            for _ in 0..nl {
                arch_k_fp8.push(dev.alloc_zeros::<u8>(arch_cap * kv_dim)?);
                arch_k_sc.push(dev.alloc_zeros::<u16>(arch_cap * w.kvh_local)?);
                arch_v_fp8.push(dev.alloc_zeros::<u8>(arch_cap * kv_dim)?);
                arch_v_sc.push(dev.alloc_zeros::<u16>(arch_cap * w.kvh_local)?);
            }
            let ps = crate::hidraft::pages_for(arch_cap);
            (Some(dev.alloc_zeros::<f32>(crate::hidraft::HIDRAFT_QUERY_WINDOW * ps)?), ps)
        } else {
            (None, 0)
        };
        Ok(Self {
            k_ring,
            v_ring,
            inj_pos_dev: MappedBuf::alloc_zeros(dev, 1)?,
            ctx_len: 0,
            arch_k_fp8,
            arch_k_sc,
            arch_v_fp8,
            arch_v_sc,
            arch_cap,
            hd_score_ring,
            hd_page_stride,
            hd_q_total: 0,
            hd_committed_pos: 0,
            hd_arch_complete: arch_cap > 0,
        })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.hd_q_total = 0;
        self.hd_committed_pos = 0;
        self.hd_arch_complete = self.arch_cap > 0;
    }

    /// Wave 7A-1: save active drafter KV ring slice (`<= DRAFTER_RING_CAP` rows) into on-device
    /// `CudaSlice` snapshots via `cuMemcpyDtoDAsync_v2` at full unified memory bandwidth!
    pub fn save_snapshot(&self, dev: &Arc<CudaDevice>, kernels: &Glm53Kernels) -> Result<DrafterKvSnapshot> {
        dev.bind_to_thread()?;
        let n_layers = self.k_ring.len();
        let cap_elems = self.k_ring.first().map_or(0, |s| s.len());
        let kv_dim = cap_elems / DRAFTER_RING_CAP.max(1);
        let save_rows = self.ctx_len.min(DRAFTER_RING_CAP);
        let elems = save_rows * kv_dim;
        let mut k_rings = Vec::with_capacity(n_layers);
        let mut v_rings = Vec::with_capacity(n_layers);
        let mut byte_cost = 0usize;
        for li in 0..n_layers {
            if elems > 0 {
                let kr = unsafe { dev.alloc::<u16>(elems)? };
                let vr = unsafe { dev.alloc::<u16>(elems)? };
                kernels.dtod_async(dp(&kr), dp(&self.k_ring[li]), elems * 2)?;
                kernels.dtod_async(dp(&vr), dp(&self.v_ring[li]), elems * 2)?;
                byte_cost += elems * 4;
                k_rings.push(Some(kr));
                v_rings.push(Some(vr));
            } else {
                k_rings.push(None);
                v_rings.push(None);
            }
        }
        kernels.sync()?;
        Ok(DrafterKvSnapshot {
            k_rings,
            v_rings,
            ctx_len: self.ctx_len,
            byte_cost,
        })
    }

    pub fn restore_snapshot(&mut self, dev: &Arc<CudaDevice>, kernels: &Glm53Kernels, snap: &DrafterKvSnapshot) -> Result<()> {
        dev.bind_to_thread()?;
        for (li, (kr, vr)) in snap.k_rings.iter().zip(snap.v_rings.iter()).enumerate() {
            if li < self.k_ring.len() {
                if let (Some(ks), Some(vs)) = (kr, vr) {
                    kernels.dtod_async(dp(&self.k_ring[li]), dp(ks), ks.len() * 2)?;
                    kernels.dtod_async(dp(&self.v_ring[li]), dp(vs), vs.len() * 2)?;
                }
            }
        }
        // Zero sync needed: subsequent drafter kernels run on the same `kernels.stream`!
        self.ctx_len = snap.ctx_len;
        self.hd_q_total = 0;
        self.hd_committed_pos = snap.ctx_len;
        // Restored prefix snapshot only carries the SWA ring, not full far-context archive rows.
        self.hd_arch_complete = self.arch_cap > 0 && snap.ctx_len == 0;
        Ok(())
    }
}

pub struct DrafterKvSnapshot {
    pub k_rings: Vec<Option<CudaSlice<u16>>>,
    pub v_rings: Vec<Option<CudaSlice<u16>>>,
    pub ctx_len: usize,
    pub byte_cost: usize,
}

pub struct DrafterWorkspace {
    pub taps_bf16: CudaSlice<u16>,      // [DRAFTER_MAX_INJECT, tap_concat_dim]
    pub taps_slice: CudaSlice<u16>,     // [DRAFTER_MAX_INJECT, fc_cols_local]
    pub th_bf16: CudaSlice<u16>,        // [DRAFTER_MAX_INJECT, H]
    pub ar_f32: CudaSlice<f32>,         // [DRAFTER_MAX_INJECT * H]
    pub a_h128: CudaSlice<u16>,         // [16 * vocab_or_tap] EXL3 scratch when borrowing EXL3 lm_head
    pub c_raw: CudaSlice<f32>,          // [4 * 16 * vocab_local] EXL3 scratch
    pub inj_pos_dev: MappedBuf<i32>,     // [1] dedicated inject_ctx pos_start (no race with propose!)
    pub pos_start_dev: MappedBuf<i32>,   // [1] propose pos_start
    pub ctx_len_dev: MappedBuf<i32>,     // [1] propose ctx_len
    pub block_ids_dev: MappedBuf<i32>,   // [16] zero-copy mapped
    pub h_blk: CudaSlice<u16>,           // [16 * H]
    pub h_norm: CudaSlice<u16>,          // [16 * H]
    pub x_conv: CudaSlice<u16>,          // [16 * H]
    pub dyn_proj: CudaSlice<u16>,        // [16 * 4 * (H/16)]
    pub q_raw: CudaSlice<u16>,           // [DRAFTER_MAX_INJECT * qh_local * hd]
    pub k_raw: CudaSlice<u16>,           // [DRAFTER_MAX_INJECT * kvh_local * hd]
    pub v_raw: CudaSlice<u16>,           // [DRAFTER_MAX_INJECT * kvh_local * hd]
    pub q_rope: CudaSlice<u16>,          // [16 * qh_local * hd]
    pub k_blk: CudaSlice<u16>,           // [16 * kvh_local * hd]
    pub swa_split_o: CudaSlice<f32>,     // [16 * DRAFTER_MAX_SWA_SPLITS * qh_local * hd]
    pub swa_split_ml: CudaSlice<f32>,    // [16 * DRAFTER_MAX_SWA_SPLITS * qh_local * 2]
    pub attn_out: CudaSlice<u16>,        // [16 * qh_local * hd]
    pub proj_out: CudaSlice<u16>,        // [DRAFTER_MAX_INJECT * H]
    pub fin_out: CudaSlice<u16>,         // [16 * H]
    pub gate_buf: CudaSlice<u16>,        // [16 * inter_local]
    pub up_buf: CudaSlice<u16>,          // [16 * inter_local]
    pub swiglu_buf: CudaSlice<u16>,      // [16 * inter_local]
    pub logits_local: CudaSlice<u16>,    // [16 * vocab_local]
    pub shortlist_ids: CudaSlice<i32>,   // [16 * 512] Wave 7A-3 2-bit shortlist candidates
    pub shortlist_vals: CudaSlice<f32>,  // [16 * 512] exact rescored logits
    pub oov_rows_dev: MappedBuf<i32>,    // [64] DynOOV-64 local vocab row IDs (-1 padded)
    pub tap_row_map_dev: MappedBuf<i32>, // [DRAFTER_MAX_INJECT] batched tap row gather indices
    pub topk_vals: MappedBuf<f32>,       // [16 * 64] zero-copy mapped
    pub topk_ids: MappedBuf<i32>,        // [16 * 64] zero-copy mapped
    pub gather_f32: CudaSlice<f32>,      // [world * 2 * 16 * 64] (RDMA device memory)
    // Rank-0 chain buffers (zero-copy mapped!)
    pub hidden_proj_buf: CudaSlice<u16>, // [16 * R]
    pub cand_ids_dev: MappedBuf<i32>,    // [16 * 256]
    pub base_vals_dev: MappedBuf<f32>,   // [16 * 256]
    pub base_cnts_dev: MappedBuf<i32>,   // [16 * 256]
    pub k_lens_dev: MappedBuf<i32>,      // [16]
    pub u_rand_dev: MappedBuf<f32>,      // [16]
    pub out_tokens_dev: MappedBuf<i32>,  // [16]
    pub out_prev_dev: MappedBuf<i32>,    // [16]
    pub out_q_ids_dev: MappedBuf<i32>,   // [16 * 64]
    pub out_q_probs_dev: MappedBuf<f32>, // [16 * 64]
    pub out_q_len_dev: MappedBuf<i32>,   // [16]
    pub conf_probs_dev: MappedBuf<f32>,  // [16]
    /// Key: `(kind: 0=inject 1=propose, m_or_bsz, k_fetch, slot_k_ring0_ptr)`
    pub graphs: crate::cuda_graph::GraphCache<(usize, usize, usize, u64)>,
    /// Milestone 1: Rank-0 `LiteTree` scoring/hedging/heap workspace (`None` until enabled).
    pub lt_ws: Option<LiteTreeWorkspace>,
    /// UMA-HiDraft selected source positions `[2048]` and accepted column indices `[16]`.
    pub hd_pos: CudaSlice<i32>,
    pub hd_acc_cols: MappedBuf<i32>,
}

impl DrafterWorkspace {
    pub fn alloc(dev: &Arc<CudaDevice>, w: &DrafterWeights, vocab_local: usize) -> Result<Self> {
        let h = w.cfg.hidden_size;
        let hd = w.cfg.head_dim;
        let ng = (h / w.cfg.conv_group_size.max(1)).max(1);
        Ok(Self {
            taps_bf16: dev.alloc_zeros::<u16>(MAX_M * w.cfg.tap_concat_dim())?,
            taps_slice: dev.alloc_zeros::<u16>(DRAFTER_MAX_INJECT * w.fc_cols_local)?,
            th_bf16: dev.alloc_zeros::<u16>(DRAFTER_MAX_INJECT * h)?,
            ar_f32: dev.alloc_zeros::<f32>(DRAFTER_MAX_INJECT * h.max(512))?,
            a_h128: dev.alloc_zeros::<u16>(16 * h.max(8192))?,
            c_raw: dev.alloc_zeros::<f32>(4 * 16 * vocab_local.max(h))?,
            inj_pos_dev: MappedBuf::alloc_zeros(dev, 1)?,
            pos_start_dev: MappedBuf::alloc_zeros(dev, 1)?,
            ctx_len_dev: MappedBuf::alloc_zeros(dev, 1)?,
            block_ids_dev: MappedBuf::alloc_zeros(dev, 16)?,
            h_blk: dev.alloc_zeros::<u16>(16 * h)?,
            h_norm: dev.alloc_zeros::<u16>(16 * h)?,
            x_conv: dev.alloc_zeros::<u16>(16 * h)?,
            dyn_proj: dev.alloc_zeros::<u16>(16 * 4 * ng)?,
            q_raw: dev.alloc_zeros::<u16>(DRAFTER_MAX_INJECT * w.qh_local * hd)?,
            k_raw: dev.alloc_zeros::<u16>(DRAFTER_MAX_INJECT * w.kvh_local * hd)?,
            v_raw: dev.alloc_zeros::<u16>(DRAFTER_MAX_INJECT * w.kvh_local * hd)?,
            q_rope: dev.alloc_zeros::<u16>(16 * w.qh_local * hd)?,
            k_blk: dev.alloc_zeros::<u16>(16 * w.kvh_local * hd)?,
            swa_split_o: dev.alloc_zeros::<f32>(16 * DRAFTER_MAX_SWA_SPLITS * w.qh_local * hd)?,
            swa_split_ml: dev.alloc_zeros::<f32>(16 * DRAFTER_MAX_SWA_SPLITS * w.qh_local * 2)?,
            attn_out: dev.alloc_zeros::<u16>(16 * w.qh_local * hd)?,
            proj_out: dev.alloc_zeros::<u16>(DRAFTER_MAX_INJECT * h)?,
            fin_out: dev.alloc_zeros::<u16>(16 * h)?,
            gate_buf: dev.alloc_zeros::<u16>(16 * w.inter_local)?,
            up_buf: dev.alloc_zeros::<u16>(16 * w.inter_local)?,
            swiglu_buf: dev.alloc_zeros::<u16>(16 * w.inter_local)?,
            logits_local: dev.alloc_zeros::<u16>(16 * vocab_local)?,
            shortlist_ids: dev.alloc_zeros::<i32>(16 * 512)?,
            shortlist_vals: dev.alloc_zeros::<f32>(16 * 512)?,
            oov_rows_dev: MappedBuf::alloc_zeros(dev, 64)?,
            tap_row_map_dev: MappedBuf::alloc_zeros(dev, DRAFTER_MAX_INJECT)?,
            topk_vals: MappedBuf::alloc_zeros(dev, 16 * 64)?,
            topk_ids: MappedBuf::alloc_zeros(dev, 16 * 64)?,
            gather_f32: dev.alloc_zeros::<f32>(w.world * 2 * 16 * 64)?,
            hidden_proj_buf: dev.alloc_zeros::<u16>(16 * w.cfg.rank.max(256))?,
            cand_ids_dev: MappedBuf::alloc_zeros(dev, 16 * 256)?,
            base_vals_dev: MappedBuf::alloc_zeros(dev, 16 * 256)?,
            base_cnts_dev: MappedBuf::alloc_zeros(dev, 16 * 256)?,
            k_lens_dev: MappedBuf::alloc_zeros(dev, 16)?,
            u_rand_dev: MappedBuf::alloc_zeros(dev, 16)?,
            out_tokens_dev: MappedBuf::alloc_zeros(dev, 16)?,
            out_prev_dev: MappedBuf::alloc_zeros(dev, 16)?,
            out_q_ids_dev: MappedBuf::alloc_zeros(dev, 16 * 64)?,
            out_q_probs_dev: MappedBuf::alloc_zeros(dev, 16 * 64)?,
            out_q_len_dev: MappedBuf::alloc_zeros(dev, 16)?,
            conf_probs_dev: MappedBuf::alloc_zeros(dev, 16)?,
            graphs: crate::cuda_graph::GraphCache::new(64),
            lt_ws: None,
            hd_pos: dev.alloc_zeros::<i32>(crate::hidraft::HIDRAFT_EFFECTIVE_CTX)?,
            hd_acc_cols: MappedBuf::alloc_zeros(dev, crate::glm53::gpu::MAX_VERIFY_GLM53)?,
        })
    }

    pub fn ensure_litetree_ws(&mut self, dev: &Arc<CudaDevice>, rank: usize) -> Result<()> {
        if self.lt_ws.is_none() {
            self.lt_ws = Some(LiteTreeWorkspace::alloc(dev, rank)?);
        }
        Ok(())
    }
}

pub struct Glm53Drafter {
    pub dev: Arc<CudaDevice>,
    pub kernels: &'static Glm53Kernels,
    pub weights: DrafterWeights,
    pub litetree: Option<LiteTreeHead>,
}

impl Glm53Drafter {
    pub fn load(
        dev: &Arc<CudaDevice>,
        dir: &Path,
        target: &Glm53Weights,
        nvfp4_calibrate: bool,
    ) -> Result<Self> {
        let kernels = Glm53Kernels::global(dev)?;
        Self::load_with_kernels(dev, kernels, dir, target, nvfp4_calibrate)
    }

    pub fn load_with_kernels(
        dev: &Arc<CudaDevice>,
        kernels: &'static Glm53Kernels,
        dir: &Path,
        target: &Glm53Weights,
        nvfp4_calibrate: bool,
    ) -> Result<Self> {
        let mut weights = DrafterWeights::load(dev, kernels, dir, target, nvfp4_calibrate)?;
        if let Some(b_ov) = crate::opts::lookup("df2-block")
            .and_then(crate::opts::get)
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            weights.cfg.apply_runtime_block_size(b_ov)?;
        }
        ensure!(
            weights.cfg.hidden_size == target.cfg.hidden_size,
            "drafter hidden_size {} != target hidden_size {}",
            weights.cfg.hidden_size,
            target.cfg.hidden_size
        );
        Ok(Self {
            dev: dev.clone(),
            kernels,
            weights,
            litetree: None,
        })
    }

    /// Milestone 1: Load trained `litetree/{config.json, head.safetensors}` if present, or fall back to
    /// zero-init identity head when `--glm53-litetree on` is explicitly forced (e.g., exploratory tree logging).
    /// Must be called in lockstep across all TP ranks when `xport.world > 1`.
    pub fn init_litetree(
        &mut self,
        draft_dir: &Path,
        explicit_dir: Option<&Path>,
        mode: LiteTreeMode,
        target: &Glm53Weights,
        xport: &Glm53Xport,
    ) -> Result<Option<String>> {
        if mode == LiteTreeMode::Off {
            self.litetree = None;
            return Ok(None);
        }
        let cand_dir = explicit_dir
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| draft_dir.join("litetree"));
        if cand_dir.join("head.safetensors").is_file() && cand_dir.join("config.json").is_file() {
            let head = LiteTreeHead::load(&self.dev, self.kernels, &cand_dir, target, xport)?;
            let desc = format!(
                "LiteTree trained ({}, D={}, K={}, M<={}, preproj={})",
                cand_dir.display(),
                head.cfg.num_depths,
                head.cfg.top_k,
                head.cfg.max_nodes,
                head.pre_u_emb.is_some()
            );
            self.litetree = Some(head);
            return Ok(Some(desc));
        }
        if mode == LiteTreeMode::On {
            let head = LiteTreeHead::zero_init_identity(
                &self.dev,
                self.weights.cfg.num_draft_tokens(),
                self.weights.cfg.hidden_size,
                target.cfg.vocab_size,
            )?;
            let desc = format!(
                "LiteTree zero-init identity (D={}, K={}, M<={})",
                head.cfg.num_depths, head.cfg.top_k, head.cfg.max_nodes
            );
            self.litetree = Some(head);
            return Ok(Some(desc));
        }
        Ok(None)
    }

    pub fn cfg(&self) -> &DrafterConfig {
        &self.weights.cfg
    }

    fn all_reduce_bf16(&self, xport: &Glm53Xport, buf_ptr: u64, ws: &DrafterWorkspace, n: usize) -> Result<()> {
        if xport.world <= 1 || n == 0 {
            return Ok(());
        }
        let k = self.kernels;
        if xport.all_reduce_bf16_native(&self.dev, k.stream, buf_ptr, n)? {
            return Ok(());
        }
        k.launch(
            "glm53_bf16_to_f32",
            (((n + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(buf_ptr).v(dp(&ws.ar_f32)).v(n as i32),
        )?;
        xport.all_reduce(&self.dev, k.stream, dp(&ws.ar_f32), n)?;
        k.launch(
            "glm53_f32_to_bf16",
            (((n + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&ws.ar_f32)).v(buf_ptr).v(n as i32),
        )
    }

    /// Inject `m` newly committed context rows (`1 <= m <= MAX_M`) from `ws.taps_bf16`
    /// starting at sequence position `pos_start` into `slot.{k_ring, v_ring}` (automatically
    /// sub-sliced into `DRAFTER_MAX_INJECT = 512` chunks to stay RAM-lean at `MAX_M = 2048`!).
    pub fn inject_ctx(
        &self,
        ws: &mut DrafterWorkspace,
        slot: &mut DrafterKvSlot,
        xport: &Glm53Xport,
        pos_start: usize,
        m: usize,
    ) -> Result<()> {
        self.inject_ctx_slice(ws, slot, xport, pos_start, 0, m)
    }

    /// Inject `m` newly committed context rows from `ws.taps_bf16[tap_row_off .. tap_row_off + m]`
    /// starting at sequence position `pos_start` (allows skipping overwritten prefill prefix rows!).
    pub fn inject_ctx_slice(
        &self,
        ws: &mut DrafterWorkspace,
        slot: &mut DrafterKvSlot,
        xport: &Glm53Xport,
        pos_start: usize,
        tap_row_off: usize,
        m: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        ensure!(tap_row_off + m <= MAX_M, "drafter inject_ctx off={tap_row_off}+m={m} > {MAX_M}");
        let tap_dim = self.weights.cfg.tap_concat_dim();
        let mut off = 0usize;
        while off < m {
            let sub = (m - off).min(DRAFTER_MAX_INJECT);
            let taps_ptr = dp(&ws.taps_bf16) + ((tap_row_off + off) * tap_dim * 2) as u64;
            self.inject_ctx_sub(ws, slot, xport, taps_ptr, pos_start + off, sub)?;
            off += sub;
        }
        Ok(())
    }

    fn inject_ctx_sub(
        &self,
        ws: &mut DrafterWorkspace,
        slot: &mut DrafterKvSlot,
        xport: &Glm53Xport,
        taps_ptr: u64,
        pos_start: usize,
        m: usize,
    ) -> Result<()> {
        let k = self.kernels;
        let w = &self.weights;
        let h = w.cfg.hidden_size;
        let hd = w.cfg.head_dim;
        let kv_dim = w.kvh_local * hd;

        // Per-slot `slot.inj_pos_dev` avoids racing with `propose` AND across concurrent batch slots!
        let can_graph = drafter_graphs_enabled()
            && xport.is_graph_safe()
            && m <= 16
            && taps_ptr == dp(&ws.taps_bf16)
            && !slot.k_ring.is_empty();
        k.sync_if_dirty()?;
        slot.inj_pos_dev.as_mut_slice()[0] = pos_start as i32;
        fence(Ordering::Release);

        let gkey = (0usize, m, slot.arch_cap, slot.k_ring.first().map(dp).unwrap_or(0));

        // Capture/replay `inject_ctx` (`m <= 16`) as ONE CUDA graph (`slot.inj_pos_dev` is read dynamically!).
        let taps_slice_ptr = dp(&ws.taps_slice);
        let proj_out_ptr = dp(&ws.proj_out);
        let th_bf16_ptr = dp(&ws.th_bf16);
        let k_raw_ptr = dp(&ws.k_raw);
        let v_raw_ptr = dp(&ws.v_raw);
        let a_h128_ptr = dp(&ws.a_h128);
        let c_raw_ptr = dp(&ws.c_raw);
        let pos_start_ptr = dp(&slot.inj_pos_dev);
        let ws_ptr: *const DrafterWorkspace = ws;
        let slot_ptr: *const DrafterKvSlot = slot;

        run_or_capture_key(&mut ws.graphs, can_graph, k.stream, gkey, || {
            let ws_r = unsafe { &*ws_ptr };
            let slot_r = unsafe { &*slot_ptr };
            let fc_in_ptr = if w.world > 1 {
                let tot = m * w.fc_cols_local;
                k.launch(
                    "glm53_drafter_slice_cols_bf16",
                    (((tot + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(taps_ptr)
                        .v(taps_slice_ptr)
                        .v(m as i32)
                        .v(w.cfg.tap_concat_dim() as i32)
                        .v(w.fc_col0 as i32)
                        .v(w.fc_cols_local as i32),
                )?;
                taps_slice_ptr
            } else {
                taps_ptr
            };

            k.linear_forward(
                &w.fc,
                fc_in_ptr,
                proj_out_ptr,
                a_h128_ptr,
                c_raw_ptr,
                m,
                "glm53_drafter_fc",
            )?;
            self.all_reduce_bf16(xport, proj_out_ptr, ws_r, m * h)?;

            k.launch(
                "glm53_drafter_rmsnorm_bf16",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(proj_out_ptr)
                    .v(dp(&w.hidden_norm))
                    .v(th_bf16_ptr)
                    .v(m as i32)
                    .v(h as i32)
                    .v(w.cfg.rms_norm_eps),
            )?;

            for (li, lw) in w.layers.iter().enumerate() {
                k.linear_forward(
                    &lw.k_proj,
                    th_bf16_ptr,
                    k_raw_ptr,
                    a_h128_ptr,
                    c_raw_ptr,
                    m,
                    "glm53_drafter_ctx_k",
                )?;
                k.linear_forward(
                    &lw.v_proj,
                    th_bf16_ptr,
                    v_raw_ptr,
                    a_h128_ptr,
                    c_raw_ptr,
                    m,
                    "glm53_drafter_ctx_v",
                )?;
                let (ak_fp8, ak_sc, av_fp8, av_sc, arch_cap) = if slot_r.arch_cap > 0 && li < slot_r.arch_k_fp8.len() {
                    (
                        dp(&slot_r.arch_k_fp8[li]),
                        dp(&slot_r.arch_k_sc[li]),
                        dp(&slot_r.arch_v_fp8[li]),
                        dp(&slot_r.arch_v_sc[li]),
                        slot_r.arch_cap as i32,
                    )
                } else {
                    (0u64, 0u64, 0u64, 0u64, 0i32)
                };
                k.launch(
                    "glm53_drafter_k_ingest_archive_ptr_bf16",
                    ((m * w.kvh_local) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(k_raw_ptr)
                        .v(dp(&lw.k_norm))
                        .v(dp(&slot_r.k_ring[li]))
                        .v(ak_fp8)
                        .v(ak_sc)
                        .v(m as i32)
                        .v(w.kvh_local as i32)
                        .v(hd as i32)
                        .v(pos_start_ptr)
                        .v(DRAFTER_RING_CAP as i32)
                        .v(arch_cap)
                        .v(w.cfg.rope_theta)
                        .v(w.cfg.rms_norm_eps),
                )?;
                k.launch(
                    "glm53_drafter_v_ingest_archive_ptr_bf16",
                    ((m * w.kvh_local) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(v_raw_ptr)
                        .v(dp(&slot_r.v_ring[li]))
                        .v(av_fp8)
                        .v(av_sc)
                        .v(m as i32)
                        .v(w.kvh_local as i32)
                        .v(hd as i32)
                        .v(pos_start_ptr)
                        .v(DRAFTER_RING_CAP as i32)
                        .v(arch_cap),
                )?;
            }
            Ok(())
        })?;
        k.mark_dirty();
        slot.ctx_len = pos_start + m;
        Ok(())
    }

    /// Wave-B2 Batched context injection across concurrent decode slots: executes ONE tap gather +
    /// ONE `fc` + ONE `all_reduce_bf16` + ONE `rmsnorm` + ONE `k_proj`/`v_proj` sweep per layer before
    /// scattering each slot's slice into its SWA ring & HiDraft archive (`0-ULP` bit-exact).
    pub fn inject_ctx_batch(
        &self,
        ws: &mut DrafterWorkspace,
        slots: &mut [DrafterKvSlot],
        xport: &Glm53Xport,
        items: &[DrafterBatchInjectItem],
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            let it = items[0];
            return self.inject_ctx_slice(ws, &mut slots[it.slot_idx], xport, it.pos_start, it.tap_row_off, it.m);
        }
        let total_m: usize = items.iter().map(|it| it.m).sum();
        if total_m == 0 {
            return Ok(());
        }
        if total_m > DRAFTER_MAX_INJECT {
            for &it in items {
                self.inject_ctx_slice(ws, &mut slots[it.slot_idx], xport, it.pos_start, it.tap_row_off, it.m)?;
            }
            return Ok(());
        }

        let k = self.kernels;
        let w = &self.weights;
        let h = w.cfg.hidden_size;
        let hd = w.cfg.head_dim;
        let kv_dim = w.kvh_local * hd;
        let tap_full = w.cfg.tap_concat_dim();
        let (fc_col0, fc_cols) = if w.world > 1 {
            (w.fc_col0, w.fc_cols_local)
        } else {
            (0usize, tap_full)
        };

        k.sync_if_dirty()?;
        {
            let rm = ws.tap_row_map_dev.as_mut_slice();
            let mut off = 0usize;
            for &it in items {
                slots[it.slot_idx].inj_pos_dev.as_mut_slice()[0] = it.pos_start as i32;
                for j in 0..it.m {
                    rm[off + j] = (it.tap_row_off + j) as i32;
                }
                off += it.m;
            }
        }
        fence(Ordering::Release);

        let tot_gather = total_m * fc_cols;
        k.launch(
            "glm53_drafter_tap_gather_rows_bf16",
            (((tot_gather + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&ws.taps_bf16))
                .v(dp(&ws.taps_slice))
                .v(dp(&ws.tap_row_map_dev))
                .v(total_m as i32)
                .v(tap_full as i32)
                .v(fc_col0 as i32)
                .v(fc_cols as i32),
        )?;
        k.linear_forward(
            &w.fc,
            dp(&ws.taps_slice),
            dp(&ws.proj_out),
            dp(&ws.a_h128),
            dp(&ws.c_raw),
            total_m,
            "glm53_drafter_fc_batch",
        )?;
        self.all_reduce_bf16(xport, dp(&ws.proj_out), ws, total_m * h)?;
        k.launch(
            "glm53_drafter_rmsnorm_bf16",
            (total_m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&ws.proj_out))
                .v(dp(&w.hidden_norm))
                .v(dp(&ws.th_bf16))
                .v(total_m as i32)
                .v(h as i32)
                .v(w.cfg.rms_norm_eps),
        )?;

        for (li, lw) in w.layers.iter().enumerate() {
            k.linear_forward(
                &lw.k_proj,
                dp(&ws.th_bf16),
                dp(&ws.k_raw),
                dp(&ws.a_h128),
                dp(&ws.c_raw),
                total_m,
                "glm53_drafter_ctx_k_batch",
            )?;
            k.linear_forward(
                &lw.v_proj,
                dp(&ws.th_bf16),
                dp(&ws.v_raw),
                dp(&ws.a_h128),
                dp(&ws.c_raw),
                total_m,
                "glm53_drafter_ctx_v_batch",
            )?;
            let mut off = 0usize;
            for &it in items {
                if it.m == 0 {
                    continue;
                }
                let slot = &slots[it.slot_idx];
                let (ak_fp8, ak_sc, av_fp8, av_sc, arch_cap) =
                    if slot.arch_cap > 0 && li < slot.arch_k_fp8.len() {
                        (
                            dp(&slot.arch_k_fp8[li]),
                            dp(&slot.arch_k_sc[li]),
                            dp(&slot.arch_v_fp8[li]),
                            dp(&slot.arch_v_sc[li]),
                            slot.arch_cap as i32,
                        )
                    } else {
                        (0u64, 0u64, 0u64, 0u64, 0i32)
                    };
                let k_sub = dp(&ws.k_raw) + (off * kv_dim * 2) as u64;
                let v_sub = dp(&ws.v_raw) + (off * kv_dim * 2) as u64;
                k.launch(
                    "glm53_drafter_k_ingest_archive_ptr_bf16",
                    ((it.m * w.kvh_local) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(k_sub)
                        .v(dp(&lw.k_norm))
                        .v(dp(&slot.k_ring[li]))
                        .v(ak_fp8)
                        .v(ak_sc)
                        .v(it.m as i32)
                        .v(w.kvh_local as i32)
                        .v(hd as i32)
                        .v(dp(&slot.inj_pos_dev))
                        .v(DRAFTER_RING_CAP as i32)
                        .v(arch_cap)
                        .v(w.cfg.rope_theta)
                        .v(w.cfg.rms_norm_eps),
                )?;
                k.launch(
                    "glm53_drafter_v_ingest_archive_ptr_bf16",
                    ((it.m * w.kvh_local) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(v_sub)
                        .v(dp(&slot.v_ring[li]))
                        .v(av_fp8)
                        .v(av_sc)
                        .v(it.m as i32)
                        .v(w.kvh_local as i32)
                        .v(hd as i32)
                        .v(dp(&slot.inj_pos_dev))
                        .v(DRAFTER_RING_CAP as i32)
                        .v(arch_cap),
                )?;
                off += it.m;
            }
        }
        for &it in items {
            if it.m > 0 {
                slots[it.slot_idx].ctx_len = it.pos_start + it.m;
            }
        }
        Ok(())
    }

    /// UMA-HiDraft: copy committed verify/decode columns' middle-MLA page scores into the slot's
    /// rolling `Q = 8` score ring (`strictly F_{t-1}-measurable -> 100% lossless at T > 0!`).
    pub fn commit_hidraft_page_scores(
        &self,
        ws: &mut DrafterWorkspace,
        slot: &mut DrafterKvSlot,
        sc: &crate::glm53::model::scratch::Glm53Scratch,
        acc_cols: &[usize],
        new_pos_end: usize,
    ) -> Result<()> {
        if acc_cols.is_empty() || slot.arch_cap == 0 {
            return Ok(());
        }
        let Some(score_ring) = slot.hd_score_ring.as_ref() else {
            return Ok(());
        };
        let n_acc = acc_cols.len().min(ws.hd_acc_cols.len());
        let n_pages = sc.hd_page_stride.min(slot.hd_page_stride);
        if n_acc == 0 || n_pages == 0 {
            return Ok(());
        }
        let dst = ws.hd_acc_cols.as_mut_slice();
        for (i, &c) in acc_cols.iter().take(n_acc).enumerate() {
            dst[i] = c as i32;
        }
        fence(Ordering::Release);
        let q_head = slot.hd_q_total & 7;
        self.kernels.launch(
            "glm53_hidraft_commit_page_scores",
            (n_acc as u32, n_pages.div_ceil(256).max(1) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.hd_stage_scores))
                .v(dp(&ws.hd_acc_cols))
                .v(dp(score_ring))
                .v(n_acc as i32)
                .v(q_head as i32)
                .v(n_pages as i32)
                .v(sc.hd_page_stride as i32)
                .v(slot.hd_page_stride as i32),
        )?;
        slot.hd_q_total = slot.hd_q_total.saturating_add(n_acc);
        slot.hd_committed_pos = new_pos_end;
        Ok(())
    }

    /// UMA-HiDraft: select top-24 chronological `P = 64` far pages + `R = 512` local window and
    /// pack pre-RoPE FP8 archive into the SWA-2048 ring with contiguous RoPE `[0..2047]`!
    fn hidraft_refresh_ring(&self, ws: &DrafterWorkspace, slot: &DrafterKvSlot) -> Result<bool> {
        if !slot.hd_arch_complete
            || !crate::hidraft::should_repack(slot.ctx_len, slot.arch_cap, slot.hd_q_total)
        {
            return Ok(false);
        }
        let Some(score_ring) = slot.hd_score_ring.as_ref() else {
            return Ok(false);
        };
        let k = self.kernels;
        let w = &self.weights;
        let eff_len = crate::hidraft::HIDRAFT_EFFECTIVE_CTX;
        k.launch(
            "glm53_hidraft_select_pages",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(score_ring))
                .v(dp(&ws.hd_pos))
                .v(slot.ctx_len as i32)
                .v(slot.hd_q_total.min(crate::hidraft::HIDRAFT_QUERY_WINDOW) as i32)
                .v(slot.hd_page_stride as i32),
        )?;
        for li in 0..w.layers.len() {
            k.launch(
                "glm53_hidraft_pack_ring",
                ((eff_len * w.kvh_local) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&slot.arch_k_fp8[li]))
                    .v(dp(&slot.arch_k_sc[li]))
                    .v(dp(&slot.arch_v_fp8[li]))
                    .v(dp(&slot.arch_v_sc[li]))
                    .v(dp(&ws.hd_pos))
                    .v(dp(&slot.k_ring[li]))
                    .v(dp(&slot.v_ring[li]))
                    .v(eff_len as i32)
                    .v(w.kvh_local as i32)
                    .v(w.cfg.head_dim as i32)
                    .v(w.cfg.rope_theta),
            )?;
        }
        Ok(true)
    }

    /// Run one full block-diffusion / Markov draft round from `anchor_token` at `slot.ctx_len`,
    /// supporting BOTH `T == 0` greedy AND `T > 0` lossless Leviathan sampling!
    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &self,
        ws: &mut DrafterWorkspace,
        slot: &DrafterKvSlot,
        target: &Glm53Weights,
        xport: &Glm53Xport,
        anchor_token: u32,
        sample_cfg: &DrafterSampleCfg,
        token_counts: Option<&HashMap<u32, usize>>,
        u_rand: &[f32],
    ) -> Result<DrafterProposal> {
        self.propose_ex(
            ws,
            slot,
            target,
            xport,
            anchor_token,
            sample_cfg,
            token_counts,
            u_rand,
            LiteTreeMode::Off,
            0,
            0,
            0,
            false,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_ex(
        &self,
        ws: &mut DrafterWorkspace,
        slot: &DrafterKvSlot,
        target: &Glm53Weights,
        xport: &Glm53Xport,
        anchor_token: u32,
        sample_cfg: &DrafterSampleCfg,
        token_counts: Option<&HashMap<u32, usize>>,
        u_rand: &[f32],
        litetree_mode: LiteTreeMode,
        root_pos: u64,
        gumbel_seed: u64,
        tree_budget: usize,
        capture_log: bool,
        oov_tokens: &[u32],
    ) -> Result<DrafterProposal> {
        let k = self.kernels;
        let w = &self.weights;
        let b_sz = w.cfg.block_size;
        let h = w.cfg.hidden_size;
        let hd = w.cfg.head_dim;
        let v_loc = target.shard.vocab_local();
        let r0 = w.cfg.first_output_row();
        let n_draft = w.cfg.num_draft_tokens();
        let lt_active = self.litetree.is_some()
            && litetree_mode != LiteTreeMode::Off
            && tree_budget >= 3;
        let need_top20 = lt_active || capture_log;
        let k_cands = if need_top20 {
            64usize
        } else {
            w.cfg.top_k_cands.min(64)
        };
        let per_rank = n_draft * k_cands;
        let swa_splits = if w.qh_local >= 32 {
            4usize
        } else if w.qh_local >= 8 {
            8usize
        } else {
            DRAFTER_MAX_SWA_SPLITS
        };

        k.sync_if_dirty()?;
        let hidraft_packed = self.hidraft_refresh_ring(ws, slot)?;
        let eff_ctx = if hidraft_packed {
            crate::hidraft::HIDRAFT_EFFECTIVE_CTX
        } else {
            slot.ctx_len
        };
        {
            let b_ids = ws.block_ids_dev.as_mut_slice();
            b_ids[0] = anchor_token as i32;
            for item in b_ids.iter_mut().take(b_sz).skip(1) {
                *item = w.cfg.mask_token_id as i32;
            }
            ws.pos_start_dev.as_mut_slice()[0] = eff_ctx as i32;
            ws.ctx_len_dev.as_mut_slice()[0] = eff_ctx as i32;
            let oov_arr = crate::nemochonk::gpu::weights::extract_oov_local_rows(
                oov_tokens,
                target.shard.v0,
                v_loc,
            );
            ws.oov_rows_dev.as_mut_slice().copy_from_slice(&oov_arr);
        }
        fence(Ordering::Release);

        // Capture/replay Steps 1..4 (embed + 5 backbone layers with Split-K SWA + compact final RMSNorm
        // + 2-bit shortlist/exact rescore lm_head + topk + rank-0 hidden_proj) as ONE single CUDA graph!
        let can_graph = drafter_graphs_enabled() && xport.is_graph_safe() && !slot.k_ring.is_empty();
        let gkey = (1usize, b_sz, k_cands, slot.k_ring.first().map(dp).unwrap_or(0));
        let ws_ptr: *const DrafterWorkspace = ws;
        let h_draft_ptr = dp(&ws.h_norm);

        run_or_capture_key(&mut ws.graphs, can_graph, k.stream, gkey, || {
            let ws_r = unsafe { &*ws_ptr };
            // 1. Embed `[anchor, MASK, ..., MASK]` (own or borrowed `embed_tokens` + TP all-reduce)
            let emb_ptr = w.own_embed.as_ref().map(|s| dp(s)).unwrap_or_else(|| dp(&target.embed_tokens));
            k.launch(
                "glm53_embed_gather_bf16",
                (b_sz as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(emb_ptr)
                    .v(dp(&ws_r.block_ids_dev))
                    .v(dp(&ws_r.h_blk))
                    .v(b_sz as i32)
                    .v(h as i32)
                    .v(target.shard.v0 as i32)
                    .v(target.shard.v1 as i32),
            )?;
            self.all_reduce_bf16(xport, dp(&ws_r.h_blk), ws_r, b_sz * h)?;

            // 2. Run `num_hidden_layers` backbone layers with Split-K 4-unrolled SWA!
            for (li, lw) in w.layers.iter().enumerate() {
                k.launch(
                    "glm53_drafter_rmsnorm_bf16",
                    (b_sz as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws_r.h_blk))
                        .v(dp(&lw.input_norm))
                        .v(dp(&ws_r.h_norm))
                        .v(b_sz as i32)
                        .v(h as i32)
                        .v(w.cfg.rms_norm_eps),
                )?;
                let attn_in_ptr = if let Some(ac) = &lw.attn_conv {
                    k.linear_forward(
                        &ac.kernel_proj,
                        dp(&ws_r.h_norm),
                        dp(&ws_r.dyn_proj),
                        dp(&ws_r.a_h128),
                        dp(&ws_r.c_raw),
                        b_sz,
                        "glm53_df2_attn_conv_proj",
                    )?;
                    let tot = b_sz * h;
                    k.launch(
                        "glm53_dflash2_grouped_conv_bf16",
                        (((tot + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws_r.h_norm))
                            .v(dp(&ws_r.dyn_proj))
                            .v(dp(&ac.base_kernel))
                            .v(dp(&ws_r.x_conv))
                            .v(b_sz as i32)
                            .v(h as i32)
                            .v(w.cfg.conv_group_size as i32)
                            .v(0i32),
                    )?;
                    dp(&ws_r.x_conv)
                } else {
                    dp(&ws_r.h_norm)
                };

                k.linear_forward(&lw.q_proj, attn_in_ptr, dp(&ws_r.q_raw), dp(&ws_r.a_h128), dp(&ws_r.c_raw), b_sz, "glm53_drafter_q")?;
                k.linear_forward(&lw.k_proj, attn_in_ptr, dp(&ws_r.k_raw), dp(&ws_r.a_h128), dp(&ws_r.c_raw), b_sz, "glm53_drafter_k")?;
                k.linear_forward(&lw.v_proj, attn_in_ptr, dp(&ws_r.v_raw), dp(&ws_r.a_h128), dp(&ws_r.c_raw), b_sz, "glm53_drafter_v")?;

                k.launch(
                    "glm53_drafter_qknorm_rope_ptr_bf16",
                    ((b_sz * w.qh_local) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws_r.q_raw))
                        .v(dp(&lw.q_norm))
                        .v(dp(&ws_r.q_rope))
                        .v(b_sz as i32)
                        .v(w.qh_local as i32)
                        .v(hd as i32)
                        .v(dp(&ws_r.pos_start_dev))
                        .v(0i32)
                        .v(w.cfg.rope_theta)
                        .v(w.cfg.rms_norm_eps),
                )?;
                k.launch(
                    "glm53_drafter_qknorm_rope_ptr_bf16",
                    ((b_sz * w.kvh_local) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws_r.k_raw))
                        .v(dp(&lw.k_norm))
                        .v(dp(&ws_r.k_blk))
                        .v(b_sz as i32)
                        .v(w.kvh_local as i32)
                        .v(hd as i32)
                        .v(dp(&ws_r.pos_start_dev))
                        .v(0i32)
                        .v(w.cfg.rope_theta)
                        .v(w.cfg.rms_norm_eps),
                )?;

                // Wave 7A-3: Split-K 4-unrolled high-occupancy SWA attention (64-128 CTAs across 48 SMs!)
                k.launch(
                    "glm53_drafter_swa_attn_split_bf16",
                    (w.qh_local as u32, ((b_sz + 7) / 8) as u32, swa_splits as u32),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws_r.q_rope))
                        .v(dp(&slot.k_ring[li]))
                        .v(dp(&slot.v_ring[li]))
                        .v(dp(&ws_r.k_blk))
                        .v(dp(&ws_r.v_raw))
                        .v(dp(&ws_r.swa_split_o))
                        .v(dp(&ws_r.swa_split_ml))
                        .v(b_sz as i32)
                        .v(w.qh_local as i32)
                        .v(w.kvh_local as i32)
                        .v(hd as i32)
                        .v(swa_splits as i32)
                        .v(dp(&ws_r.ctx_len_dev))
                        .v(DRAFTER_RING_CAP as i32)
                        .v(w.cfg.sliding_window as i32)
                        .v(if w.cfg.is_causal { 1i32 } else { 0i32 }),
                )?;
                k.launch(
                    "glm53_drafter_swa_attn_reduce_bf16",
                    (w.qh_local as u32, b_sz as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws_r.swa_split_o))
                        .v(dp(&ws_r.swa_split_ml))
                        .v(dp(&ws_r.attn_out))
                        .v(b_sz as i32)
                        .v(w.qh_local as i32)
                        .v(hd as i32)
                        .v(swa_splits as i32),
                )?;

                k.linear_forward(&lw.o_proj, dp(&ws_r.attn_out), dp(&ws_r.proj_out), dp(&ws_r.a_h128), dp(&ws_r.c_raw), b_sz, "glm53_drafter_o")?;
                self.all_reduce_bf16(xport, dp(&ws_r.proj_out), ws_r, b_sz * h)?;

                let attn_res_ptr = if let Some(ac) = &lw.attn_conv {
                    let tot = b_sz * h;
                    k.launch(
                        "glm53_dflash2_grouped_conv_bf16",
                        (((tot + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws_r.proj_out))
                            .v(dp(&ws_r.dyn_proj))
                            .v(dp(&ac.base_kernel))
                            .v(dp(&ws_r.fin_out))
                            .v(b_sz as i32)
                            .v(h as i32)
                            .v(w.cfg.conv_group_size as i32)
                            .v(1i32),
                    )?;
                    dp(&ws_r.fin_out)
                } else {
                    dp(&ws_r.proj_out)
                };
                k.launch(
                    "glm53_bf16_add_inplace",
                    (((b_sz * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&ws_r.h_blk)).v(attn_res_ptr).v((b_sz * h) as i32),
                )?;

                // MLP sublayer
                k.launch(
                    "glm53_drafter_rmsnorm_bf16",
                    (b_sz as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws_r.h_blk))
                        .v(dp(&lw.post_attn_norm))
                        .v(dp(&ws_r.h_norm))
                        .v(b_sz as i32)
                        .v(h as i32)
                        .v(w.cfg.rms_norm_eps),
                )?;
                let mlp_in_ptr = if let Some(mc) = &lw.mlp_conv {
                    k.linear_forward(
                        &mc.kernel_proj,
                        dp(&ws_r.h_norm),
                        dp(&ws_r.dyn_proj),
                        dp(&ws_r.a_h128),
                        dp(&ws_r.c_raw),
                        b_sz,
                        "glm53_df2_mlp_conv_proj",
                    )?;
                    let tot = b_sz * h;
                    k.launch(
                        "glm53_dflash2_grouped_conv_bf16",
                        (((tot + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws_r.h_norm))
                            .v(dp(&ws_r.dyn_proj))
                            .v(dp(&mc.base_kernel))
                            .v(dp(&ws_r.x_conv))
                            .v(b_sz as i32)
                            .v(h as i32)
                            .v(w.cfg.conv_group_size as i32)
                            .v(0i32),
                    )?;
                    dp(&ws_r.x_conv)
                } else {
                    dp(&ws_r.h_norm)
                };

                k.linear_forward(&lw.gate_proj, mlp_in_ptr, dp(&ws_r.gate_buf), dp(&ws_r.a_h128), dp(&ws_r.c_raw), b_sz, "glm53_drafter_gate")?;
                k.linear_forward(&lw.up_proj, mlp_in_ptr, dp(&ws_r.up_buf), dp(&ws_r.a_h128), dp(&ws_r.c_raw), b_sz, "glm53_drafter_up")?;
                let n_inter = b_sz * w.inter_local;
                k.launch(
                    "glm53_swiglu_bf16",
                    (((n_inter + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&ws_r.gate_buf))
                        .v(dp(&ws_r.up_buf))
                        .v(dp(&ws_r.swiglu_buf))
                        .v(n_inter as i32)
                        .v(0.0f32),
                )?;
                k.linear_forward(&lw.down_proj, dp(&ws_r.swiglu_buf), dp(&ws_r.proj_out), dp(&ws_r.a_h128), dp(&ws_r.c_raw), b_sz, "glm53_drafter_down")?;
                self.all_reduce_bf16(xport, dp(&ws_r.proj_out), ws_r, b_sz * h)?;

                let mlp_res_ptr = if let Some(mc) = &lw.mlp_conv {
                    let tot = b_sz * h;
                    k.launch(
                        "glm53_dflash2_grouped_conv_bf16",
                        (((tot + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws_r.proj_out))
                            .v(dp(&ws_r.dyn_proj))
                            .v(dp(&mc.base_kernel))
                            .v(dp(&ws_r.fin_out))
                            .v(b_sz as i32)
                            .v(h as i32)
                            .v(w.cfg.conv_group_size as i32)
                            .v(1i32),
                    )?;
                    dp(&ws_r.fin_out)
                } else {
                    dp(&ws_r.proj_out)
                };
                k.launch(
                    "glm53_bf16_add_inplace",
                    (((b_sz * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&ws_r.h_blk)).v(mlp_res_ptr).v((b_sz * h) as i32),
                )?;
            }

            // 3. Compact final RMSNorm ONLY on draft rows `[r0 .. b_sz)` (`n_draft = 7` for DFlash2, `8` for DSpark)!
            let h_blk_draft_ptr = dp(&ws_r.h_blk) + (r0 * h * 2) as u64;
            k.launch(
                "glm53_drafter_rmsnorm_bf16",
                (n_draft as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(h_blk_draft_ptr)
                    .v(dp(&w.final_norm))
                    .v(h_draft_ptr)
                    .v(n_draft as i32)
                    .v(h as i32)
                    .v(w.cfg.rms_norm_eps),
            )?;

            // 4. Unary LM head + local descending top-K (`K <= 64`):
            //    Wave 7A-3: 2-bit Lloyd-Max shortlist screen (2.0x faster than NVFP4!) + top-512 exact rescore!
            let lm_head = w.own_lm_head.as_ref().unwrap_or(&target.lm_head);
            let used_2bit = if let Some(h2) = &w.lm_head_2bit {
                let rescore_ok = matches!(
                    lm_head,
                    LinearWeight::Nvfp4 { .. }
                        | LinearWeight::Bf12 { .. }
                        | LinearWeight::Fp8B32 { .. }
                        | LinearWeight::Bf16 { .. }
                );
                if rescore_ok && h2.n_out == v_loc && h2.k_in == h {
                    k.launch(
                        "glm53_drafter_lm_head_2bit_screen",
                        (((h2.ntiles + 3) / 4) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&h2.w2))
                            .v(dp(&h2.s2))
                            .v(h_draft_ptr)
                            .v(dp(&ws_r.logits_local))
                            .v(n_draft as i32)
                            .v(h as i32)
                            .v(v_loc as i32),
                    )?;
                    k.launch(
                        "glm53_drafter_shortlist_512_oov",
                        (n_draft as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws_r.logits_local))
                            .v(dp(&ws_r.shortlist_ids))
                            .v(dp(&ws_r.oov_rows_dev))
                            .v(n_draft as i32)
                            .v(v_loc as i32),
                    )?;
                    match lm_head {
                        LinearWeight::Nvfp4 { w: nw, s: ns, gs, k_in, n_out } => {
                            k.launch(
                                "glm53_drafter_rescore_nv4",
                                (n_draft as u32, 64, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(nw))
                                    .v(dp(ns))
                                    .v(*gs)
                                    .v(h_draft_ptr)
                                    .v(dp(&ws_r.shortlist_ids))
                                    .v(dp(&ws_r.shortlist_vals))
                                    .v(n_draft as i32)
                                    .v(*k_in as i32)
                                    .v(*n_out as i32),
                            )?;
                        }
                        LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, k_in, n_out } => {
                            k.launch(
                                "glm53_drafter_rescore_bf12",
                                (n_draft as u32, 64, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(w12))
                                    .v(dp(esc_off))
                                    .v(dp(esc_kv))
                                    .v(*eb)
                                    .v(h_draft_ptr)
                                    .v(dp(&ws_r.shortlist_ids))
                                    .v(dp(&ws_r.shortlist_vals))
                                    .v(n_draft as i32)
                                    .v(*k_in as i32)
                                    .v(*n_out as i32),
                            )?;
                        }
                        LinearWeight::Fp8B32 { w8, sc, k_in, n_out, .. } => {
                            k.launch(
                                "glm53_drafter_rescore_fp8",
                                (n_draft as u32, 64, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(w8))
                                    .v(dp(sc))
                                    .v(h_draft_ptr)
                                    .v(dp(&ws_r.shortlist_ids))
                                    .v(dp(&ws_r.shortlist_vals))
                                    .v(n_draft as i32)
                                    .v(*k_in as i32)
                                    .v(*n_out as i32),
                            )?;
                        }
                        LinearWeight::Bf16 { w: bw, k_in, n_out } => {
                            k.launch(
                                "glm53_drafter_rescore_bf16",
                                (n_draft as u32, 64, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(bw))
                                    .v(h_draft_ptr)
                                    .v(dp(&ws_r.shortlist_ids))
                                    .v(dp(&ws_r.shortlist_vals))
                                    .v(n_draft as i32)
                                    .v(*k_in as i32)
                                    .v(*n_out as i32),
                            )?;
                        }
                        _ => unreachable!(),
                    }
                    if w.world == 1 {
                        k.launch(
                            "glm53_drafter_topk_shortlist",
                            (n_draft as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&ws_r.shortlist_ids))
                                .v(dp(&ws_r.shortlist_vals))
                                .v(dp(&ws_r.topk_vals))
                                .v(dp(&ws_r.topk_ids))
                                .v(0u64)
                                .v(n_draft as i32)
                                .v(target.shard.v0 as i32)
                                .v(k_cands as i32)
                                .v(0i32),
                        )?;
                    } else {
                        let total_f32 = w.world * 2 * per_rank;
                        k.memset_zero(dp(&ws_r.gather_f32), total_f32 * 4)?;
                        k.launch(
                            "glm53_drafter_topk_shortlist",
                            (n_draft as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&ws_r.shortlist_ids))
                                .v(dp(&ws_r.shortlist_vals))
                                .v(0u64)
                                .v(0u64)
                                .v(dp(&ws_r.gather_f32))
                                .v(n_draft as i32)
                                .v(target.shard.v0 as i32)
                                .v(k_cands as i32)
                                .v(w.rank as i32),
                        )?;
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if !used_2bit {
                k.linear_forward(
                    lm_head,
                    h_draft_ptr,
                    dp(&ws_r.logits_local),
                    dp(&ws_r.a_h128),
                    dp(&ws_r.c_raw),
                    n_draft,
                    "glm53_drafter_lm_head",
                )?;
                if w.world == 1 {
                    k.launch(
                        "glm53_topk64_bf16",
                        (n_draft as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws_r.logits_local))
                            .v(dp(&ws_r.topk_vals))
                            .v(dp(&ws_r.topk_ids))
                            .v(v_loc as i32)
                            .v(target.shard.v0 as i32)
                            .v(k_cands as i32),
                    )?;
                } else {
                    let total_f32 = w.world * 2 * per_rank;
                    k.memset_zero(dp(&ws_r.gather_f32), total_f32 * 4)?;
                    k.launch(
                        "glm53_topk64_bf16_packed",
                        (n_draft as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&ws_r.logits_local))
                            .v(dp(&ws_r.gather_f32))
                            .v(n_draft as i32)
                            .v(v_loc as i32)
                            .v(target.shard.v0 as i32)
                            .v(k_cands as i32)
                            .v(w.rank as i32),
                    )?;
                }
            }

            // Rank-0 DFlash2 `hidden_proj` runs inside the same captured graph!
            if let Some(hp) = &w.hidden_proj {
                k.linear_forward(
                    hp,
                    h_draft_ptr,
                    dp(&ws_r.hidden_proj_buf),
                    dp(&ws_r.a_h128),
                    dp(&ws_r.c_raw),
                    n_draft,
                    "glm53_df2_hidden_proj",
                )?;
            }
            if w.world > 1 {
                let total_f32 = w.world * 2 * per_rank;
                xport.all_reduce(&self.dev, k.stream, dp(&ws_r.gather_f32), total_f32)?;
            }
            Ok(())
        })?;
        k.mark_dirty();

        let all_pairs: Vec<(f32, i32)> = if w.world == 1 {
            k.sync()?;
            fence(Ordering::Acquire);
            let my_vals = &ws.topk_vals.as_slice()[..per_rank];
            let my_ids = &ws.topk_ids.as_slice()[..per_rank];
            my_vals.iter().copied().zip(my_ids.iter().copied()).collect()
        } else {
            let total_f32 = w.world * 2 * per_rank;
            k.sync()?;
            if w.rank != 0 {
                return Ok(DrafterProposal {
                    tokens: Vec::new(),
                    q_dists: Vec::new(),
                    tree_build: None,
                    litetree_capture: None,
                });
            }
            let red = crate::glm53::gpu::dtoh_subslice(&self.dev, &ws.gather_f32, total_f32)?;
            let mut out = Vec::with_capacity(w.world * per_rank);
            for r in 0..w.world {
                let rb = r * 2 * per_rank;
                for i in 0..per_rank {
                    out.push((red[rb + 2 * i], red[rb + 2 * i + 1].to_bits() as i32));
                }
            }
            out
        };

        if w.rank != 0 {
            return Ok(DrafterProposal {
                tokens: Vec::new(),
                q_dists: Vec::new(),
                tree_build: None,
                litetree_capture: None,
            });
        }

        // 5. Rank-0 candidate merge -> zero-copy mapped buffers -> `glm53_drafter_chain_rank0_bf16`
        //    (+ optional Top-20 `(cand_ids, cand_lp, none_lp)` extraction for `LiteTree` / logger!)
        let mut lt_cand_ids: Vec<i32> = if need_top20 { vec![-1i32; n_draft * LITETREE_MAX_K] } else { Vec::new() };
        let mut lt_cand_lp_raw: Vec<f32> = if need_top20 { vec![-1e30f32; n_draft * LITETREE_MAX_K] } else { Vec::new() };
        let mut lt_none_lp_raw: Vec<f32> = if need_top20 { vec![-14.0f32; n_draft] } else { Vec::new() };
        let mut lt_cand_lp_scaled: Vec<f32> = if lt_active { vec![-1e30f32; n_draft * LITETREE_MAX_K] } else { Vec::new() };
        let mut lt_none_lp_scaled: Vec<f32> = if lt_active { vec![-14.0f32; n_draft] } else { Vec::new() };
        let inv_t_lt = if sample_cfg.temperature > 0.0 {
            1.0f32 / sample_cfg.temperature.max(0.05)
        } else {
            1.0f32
        };

        {
            let h_ids = ws.cand_ids_dev.as_mut_slice();
            let h_vals = ws.base_vals_dev.as_mut_slice();
            let h_cnts = ws.base_cnts_dev.as_mut_slice();
            let h_klens = ws.k_lens_dev.as_mut_slice();
            let u_buf = ws.u_rand_dev.as_mut_slice();

            for s in 0..n_draft {
                let mut cands = Vec::with_capacity(w.world * k_cands);
                for r in 0..w.world {
                    let off = r * per_rank + s * k_cands;
                    for j in 0..k_cands {
                        let (val, id) = all_pairs[off + j];
                        if id >= 0 && val.is_finite() && val > -1e29 {
                            cands.push((val, id));
                        }
                    }
                }
                cands.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.1.cmp(&b.1))
                });
                if need_top20 && !cands.is_empty() {
                    let max_v = cands[0].0;
                    // Raw T=1.0 log-probs over top-64 shortlist (for logger & identity/trained LiteTree)
                    let mut z_raw = 0.0f64;
                    let mut z_tail_raw = 0.0f64;
                    for (idx, &(v, _)) in cands.iter().take(64).enumerate() {
                        let e = ((v - max_v) as f64).exp();
                        z_raw += e;
                        if idx >= LITETREE_MAX_K {
                            z_tail_raw += e;
                        }
                    }
                    let log_z_raw = z_raw.max(1e-30).ln();
                    lt_none_lp_raw[s] = (z_tail_raw / z_raw.max(1e-30)).max(1e-6).ln() as f32;
                    for j in 0..LITETREE_MAX_K {
                        if let Some(&(v, id)) = cands.get(j) {
                            lt_cand_ids[s * LITETREE_MAX_K + j] = id;
                            lt_cand_lp_raw[s * LITETREE_MAX_K + j] = ((v - max_v) as f64 - log_z_raw) as f32;
                        }
                    }
                    if lt_active {
                        let mut z_sc = 0.0f64;
                        let mut z_tail_sc = 0.0f64;
                        for (idx, &(v, _)) in cands.iter().take(64).enumerate() {
                            let e = (((v - max_v) * inv_t_lt) as f64).exp();
                            z_sc += e;
                            if idx >= LITETREE_MAX_K {
                                z_tail_sc += e;
                            }
                        }
                        let log_z_sc = z_sc.max(1e-30).ln();
                        lt_none_lp_scaled[s] = (z_tail_sc / z_sc.max(1e-30)).max(1e-6).ln() as f32;
                        for j in 0..LITETREE_MAX_K {
                            if let Some(&(v, _)) = cands.get(j) {
                                lt_cand_lp_scaled[s * LITETREE_MAX_K + j] =
                                    (((v - max_v) * inv_t_lt) as f64 - log_z_sc) as f32;
                            }
                        }
                    }
                }
                let keep = if w.cfg.kind == DrafterKind::DFlash2 {
                    cands.len().min(w.cfg.top_k_cands)
                } else {
                    cands.len().min(256)
                };
                h_klens[s] = keep as i32;
                for j in 0..keep {
                    let (val, id) = cands[j];
                    h_vals[s * 256 + j] = val;
                    h_ids[s * 256 + j] = id;
                    h_cnts[s * 256 + j] = token_counts
                        .and_then(|m| m.get(&(id as u32)).copied())
                        .unwrap_or(0) as i32;
                }
                for j in keep..256 {
                    h_vals[s * 256 + j] = -1e30f32;
                    h_ids[s * 256 + j] = 0x7fff_ffffi32;
                    h_cnts[s * 256 + j] = 0;
                }
                u_buf[s] = u_rand.get(s).copied().unwrap_or(0.5f32);
            }
        }
        fence(Ordering::Release);

        let hp_ptr = if w.hidden_proj.is_some() {
            dp(&ws.hidden_proj_buf)
        } else {
            0u64
        };

        let w1_ptr = dp(w.w1_table.as_ref().expect("rank 0 w1_table"));
        let w2_ptr = dp(w.w2_table.as_ref().expect("rank 0 w2_table"));
        let is_sampled = if sample_cfg.temperature > 0.0 { 1i32 } else { 0i32 };

        k.launch(
            "glm53_drafter_chain_rank0_bf16",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(w2_ptr)
                .v(w1_ptr)
                .v(hp_ptr)
                .v(dp(&ws.cand_ids_dev))
                .v(dp(&ws.base_vals_dev))
                .v(dp(&ws.base_cnts_dev))
                .v(dp(&ws.k_lens_dev))
                .v(dp(&ws.u_rand_dev))
                .v(dp(&ws.out_tokens_dev))
                .v(dp(&ws.out_prev_dev))
                .v(dp(&ws.out_q_ids_dev))
                .v(dp(&ws.out_q_probs_dev))
                .v(dp(&ws.out_q_len_dev))
                .v(n_draft as i32)
                .v(w.cfg.rank as i32)
                .v(anchor_token as i32)
                .v(is_sampled)
                .v(sample_cfg.temperature)
                .v(sample_cfg.top_p)
                .v(sample_cfg.top_k as i32)
                .v(sample_cfg.min_p)
                .v(sample_cfg.repetition_penalty)
                .v(sample_cfg.frequency_penalty)
                .v(sample_cfg.presence_penalty),
        )?;

        if let Some(cw) = &w.conf_w {
            k.launch(
                "glm53_dspark_confidence_bf16",
                (n_draft as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(h_draft_ptr)
                    .v(w1_ptr)
                    .v(dp(&ws.out_prev_dev))
                    .v(dp(cw))
                    .v(w.conf_b)
                    .v(dp(&ws.conf_probs_dev))
                    .v(n_draft as i32)
                    .v(h as i32)
                    .v(w.cfg.rank as i32)
                    .v(if w.cfg.confidence_with_markov { 1i32 } else { 0i32 }),
            )?;
        }
        // Enqueue optional Milestone 1 `LiteTree` kernels BEFORE the single `k.sync()` so `chain_rank0`
        // and `LiteTree` share one host-GPU round-trip (~0.06 ms pre-projected!)
        let mut lt_cap_launched: Option<usize> = None;
        if lt_active {
            if let Some(lt) = self.litetree.as_ref() {
                ws.ensure_litetree_ws(&self.dev, lt.cfg.rank)?;
                if let Some(lt_ws) = ws.lt_ws.as_mut() {
                    let c_dst = lt_ws.cand_ids_dev.as_mut_slice();
                    let lp_dst = lt_ws.cand_lp_dev.as_mut_slice();
                    let nl_dst = lt_ws.none_lp_dev.as_mut_slice();
                    let n_ck = n_draft * LITETREE_MAX_K;
                    c_dst[..n_ck].copy_from_slice(&lt_cand_ids[..n_ck]);
                    lp_dst[..n_ck].copy_from_slice(&lt_cand_lp_scaled[..n_ck]);
                    nl_dst[..n_draft].copy_from_slice(&lt_none_lp_scaled[..n_draft]);
                    fence(Ordering::Release);
                    let cap = lt.launch_build_tree_gpu(
                        k,
                        lt_ws,
                        target,
                        h_draft_ptr,
                        anchor_token,
                        root_pos,
                        n_draft,
                        tree_budget,
                        sample_cfg.temperature > 0.0,
                        inv_t_lt,
                        sample_cfg.top_p,
                        gumbel_seed,
                        w1_ptr,
                        w2_ptr,
                        hp_ptr,
                        w.cfg.rank,
                    )?;
                    lt_cap_launched = Some(cap);
                }
            }
        }
        k.sync()?;
        fence(Ordering::Acquire);

        let raw_toks = &ws.out_tokens_dev.as_slice()[..n_draft];
        let raw_qlens = &ws.out_q_len_dev.as_slice()[..n_draft];
        let raw_qids = &ws.out_q_ids_dev.as_slice()[..n_draft * 64];
        let raw_qprobs = &ws.out_q_probs_dev.as_slice()[..n_draft * 64];

        let mut keep_n = n_draft;
        if w.conf_w.is_some() && sample_cfg.conf_threshold > 0.0 {
            let confs = &ws.conf_probs_dev.as_slice()[..n_draft];
            let mut surv = 1.0f32;
            keep_n = 1; // always keep at least d0
            for i in 1..n_draft {
                surv *= confs[i];
                if surv >= sample_cfg.conf_threshold {
                    keep_n = i + 1;
                } else {
                    break;
                }
            }
        }

        let mut tokens = Vec::with_capacity(keep_n);
        let mut q_dists = Vec::with_capacity(keep_n);
        for s in 0..keep_n {
            tokens.push(raw_toks[s] as u32);
            let ql = (raw_qlens[s] as usize).clamp(1, 64);
            let mut dist = Vec::with_capacity(ql);
            for j in 0..ql {
                dist.push((raw_qids[s * 64 + j] as u32, raw_qprobs[s * 64 + j]));
            }
            q_dists.push(dist);
        }

        let tree_build = if let (Some(cap), Some(lt), Some(lt_ws)) =
            (lt_cap_launched, self.litetree.as_ref(), ws.lt_ws.as_ref())
        {
            Some(lt.read_build_tree_result(lt_ws, anchor_token, cap))
        } else {
            None
        };

        let litetree_capture = if capture_log {
            let dh_host = crate::glm53::gpu::dtoh_subslice(&self.dev, &ws.h_norm, n_draft * h)?;
            Some(LiteTreeStepCapture {
                root_id: anchor_token,
                num_depths: n_draft,
                hidden_size: h,
                cand_ids: lt_cand_ids,
                cand_lp: lt_cand_lp_raw,
                none_lp: lt_none_lp_raw,
                draft_hidden_bf16: dh_host,
            })
        } else {
            None
        };

        Ok(DrafterProposal {
            tokens,
            q_dists,
            tree_build,
            litetree_capture,
        })
    }
}

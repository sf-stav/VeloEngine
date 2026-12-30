//! `glm53::model` — Unified GPU forward, chunked prefill, decode (`M = 1`), speculative verify
//! (`M = 2..=16`), 0-ULP 34-layer KDA rollback, bundled MTP (`L78` / `L45`), JSON schema masking,
//! and lossless `T == 0` / `T > 0` Leviathan sampling engine for **both**
//! `zai-org/GLM-5.3` (`MoeDsa`) and `zai-org/GLM-5.3-Flash` (`NextFlash`).

pub mod graph;
pub mod scratch;
pub mod state;

use self::graph::Glm53Graphs;
use self::scratch::{
    Glm53Scratch, IDX_SUB_MAX, KDA_JOURNAL_CAP, KDA_JOURNAL_FLUSH, MAX_M, MAX_SPLIT_K, SEL_STRIDE,
    WY_MAX_SUB,
};
use self::state::{Glm53SequenceState, KdaLayerState, KvMode, LayerState, MlaCache};
use crate::glm53::gpu::weights::{
    DenseMlpWeights, Glm53Weights, KdaWeights, LayerAttnWeights, LayerMlpWeights, LayerWeights,
    LinearWeight, MlaWeights, MoeExperts, MoeMlpWeights,
};
use crate::glm53::gpu::{
    dp, Glm53KdaBatchSlot, Glm53Kernels, Glm53L2PacedArgs, KArgs, MAX_TREE_GLM53, MAX_VERIFY_GLM53,
};
use crate::glm53::tp::xport::Glm53Xport;
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use std::collections::HashMap;
use std::sync::atomic::{fence, Ordering};
use std::sync::{Arc, OnceLock};

const L2_PACED_BUDGET_BYTES: usize = 6 * 1024 * 1024;

#[inline]
fn l2_paced_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        crate::opts::lookup("glm53-l2-paced")
            .and_then(crate::opts::get)
            .map(|v| crate::opts::is_on_value(&v))
            .unwrap_or(true)
    })
}

#[inline]
fn shared_first_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    // Live GB10 A/B showed `aux_stream` shared-expert overlap beats serialized Shared-First on TP=1 (+0.7..+12 tok/s);
    // keep opt-in via `--glm53-shared-first on` for diagnostics.
    *EN.get_or_init(|| {
        crate::opts::lookup("glm53-shared-first")
            .and_then(crate::opts::get)
            .map(|v| crate::opts::is_on_value(&v))
            .unwrap_or(false)
    })
}

#[inline]
fn kda_jflush_threshold() -> usize {
    static THR: OnceLock<usize> = OnceLock::new();
    *THR.get_or_init(|| {
        crate::opts::lookup("glm53-kda-jflush")
            .and_then(crate::opts::get)
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(KDA_JOURNAL_FLUSH)
            .min(KDA_JOURNAL_CAP.saturating_sub(MAX_VERIFY_GLM53))
    })
}

#[derive(Clone, Copy)]
pub struct TapRequest<'a> {
    pub layer_ids: &'a [usize],
    pub dst_ptr: u64,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BatchSlotStep {
    pub slot_idx: usize,
    pub tok_ids: Vec<u32>,
    pub record_snap: bool,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BatchRollbackItem {
    pub slot_idx: usize,
    pub row_off: usize,
    pub verify_start: usize,
    pub verify_m: usize,
    pub accepted_drafts: usize,
    pub had_snap: bool,
}

#[derive(Clone, Debug)]
pub struct RowSampleCfg {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
}

impl Default for RowSampleCfg {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        }
    }
}

pub struct Glm53Engine {
    pub dev: Arc<CudaDevice>,
    pub kernels: &'static Glm53Kernels,
    pub weights: Glm53Weights,
    pub xport: Glm53Xport,
    pub graphs: Glm53Graphs,
    /// Per-MLA-layer device pointers to `kpool_ape [4, 128]` (for single-launch `glm53_dsa_idx_build_kpool_all`).
    pub mla_kpool_ape_ptrs: CudaSlice<u64>,
}

impl Glm53Engine {
    pub fn new(
        dev: &Arc<CudaDevice>,
        weights: Glm53Weights,
        xport: Glm53Xport,
        enable_graphs: bool,
    ) -> Result<Self> {
        let kernels = Glm53Kernels::global(dev)?;
        Self::new_with_kernels(dev, kernels, weights, xport, enable_graphs)
    }

    pub(crate) fn new_with_kernels(
        dev: &Arc<CudaDevice>,
        kernels: &'static Glm53Kernels,
        weights: Glm53Weights,
        xport: Glm53Xport,
        enable_graphs: bool,
    ) -> Result<Self> {
        let mut ape_ptrs_h = Vec::new();
        for lw in &weights.layers {
            if let LayerAttnWeights::Mla(mw) = &lw.attn {
                let p = mw
                    .indexer
                    .as_ref()
                    .and_then(|ix| ix.kpool_ape.as_ref())
                    .map(dp)
                    .unwrap_or(0u64);
                ape_ptrs_h.push(p);
            }
        }
        if ape_ptrs_h.is_empty() {
            ape_ptrs_h.push(0u64);
        }
        let mla_kpool_ape_ptrs = dev.htod_sync_copy(&ape_ptrs_h)?;
        Ok(Self {
            dev: dev.clone(),
            kernels,
            weights,
            xport,
            graphs: Glm53Graphs::new(enable_graphs),
            mla_kpool_ape_ptrs,
        })
    }

    fn all_reduce_bf16(&self, buf_ptr: u64, sc: &Glm53Scratch, n: usize) -> Result<()> {
        if self.xport.world <= 1 || n == 0 {
            return Ok(());
        }
        let k = self.kernels;
        // ST-TP-002: Native BF16-in / BF16-out 1-RTT PDL AllReduce (+ 2-RTT Q8_128 RS+AG for wide prefill)!
        if self.xport.all_reduce_bf16_native(&self.dev, k.stream, buf_ptr, n)? {
            return Ok(());
        }
        k.launch(
            "glm53_bf16_to_f32",
            (((n + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(buf_ptr).v(dp(&sc.ar_f32)).v(n as i32),
        )?;
        self.xport.all_reduce(&self.dev, k.stream, dp(&sc.ar_f32), n)?;
        k.launch(
            "glm53_f32_to_bf16",
            (((n + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.ar_f32)).v(buf_ptr).v(n as i32),
        )
    }

    fn all_reduce_bf16_paced(
        &self,
        buf_ptr: u64,
        sc: &Glm53Scratch,
        n: usize,
        l2_pf: Option<&Glm53L2PacedArgs>,
    ) -> Result<()> {
        self.all_reduce_bf16_paced_dpdl(buf_ptr, sc, n, 0, l2_pf)
    }

    fn all_reduce_bf16_paced_dpdl(
        &self,
        buf_ptr: u64,
        sc: &Glm53Scratch,
        n: usize,
        dpdl_slices: usize,
        l2_pf: Option<&Glm53L2PacedArgs>,
    ) -> Result<()> {
        if self.xport.world <= 1 || n == 0 {
            return Ok(());
        }
        let run_ar = || -> Result<()> {
            if dpdl_slices > 0 && self.xport.all_reduce_bf16_native_dpdl(&self.dev, self.kernels.stream, buf_ptr, n, dpdl_slices)? {
                return Ok(());
            }
            self.all_reduce_bf16(buf_ptr, sc, n)
        };
        if let Some(pf) = l2_pf {
            if pf.n > 0 {
                let k = self.kernels;
                k.fork_aux()?;
                k.launch_l2_paced(pf, k.aux_stream)?;
                run_ar()?;
                return k.join_aux();
            }
        }
        run_ar()
    }

    fn reduce_bf16_maybe_sp(
        &self,
        buf_ptr: u64,
        sc: &Glm53Scratch,
        m_rows: usize,
        row_len: usize,
        dpdl_slices: usize,
        l2_pf: Option<&Glm53L2PacedArgs>,
        sp_blocks: Option<&[(usize, usize)]>,
    ) -> Result<()> {
        if let Some(blocks) = sp_blocks {
            if let Some(pf) = l2_pf {
                if pf.n > 0 {
                    let k = self.kernels;
                    k.fork_aux()?;
                    k.launch_l2_paced(pf, k.aux_stream)?;
                    let ok = self.xport.sp_reduce_scatter_bf16(
                        &self.dev, k.stream, buf_ptr, row_len, blocks,
                    )?;
                    k.join_aux()?;
                    if ok {
                        return Ok(());
                    }
                    anyhow::bail!("glm53 sp_reduce_scatter_bf16 failed for m={m_rows} row_len={row_len}");
                }
            }
            if self.xport.sp_reduce_scatter_bf16(
                &self.dev,
                self.kernels.stream,
                buf_ptr,
                row_len,
                blocks,
            )? {
                return Ok(());
            }
            anyhow::bail!("glm53 sp_reduce_scatter_bf16 failed for m={m_rows} row_len={row_len}");
        }
        self.all_reduce_bf16_paced_dpdl(buf_ptr, sc, m_rows * row_len, dpdl_slices, l2_pf)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mhc_l2_post_and_pre(
        &self,
        sc: &Glm53Scratch,
        range: std::ops::Range<usize>,
        block_out_ptr: u64,
        add_base: u64,
        tap_match: Option<(u64, i32, i32)>,
        next_mhc: &crate::glm53::gpu::weights::MhcWeights,
        next_norm: &CudaSlice<u16>,
        sp_blocks: Option<&[(usize, usize)]>,
    ) -> Result<()> {
        const MHC_STRIP_M: usize = 256;
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let h = cfg.hidden_size;
        let (tap_base, tap_idx, n_taps) = tap_match.unwrap_or((0u64, -1i32, 0i32));
        let mut off = range.start;
        while off < range.end {
            let sub = (range.end - off).min(MHC_STRIP_M);
            let h_off = (off * h * 2) as u64;
            let s_off = (off * 4 * h * 2) as u64;
            let add_ptr = if add_base != 0 { add_base + h_off } else { 0u64 };
            let tap_ptr = if tap_base != 0 {
                tap_base + (off * (n_taps as usize) * h * 2) as u64
            } else {
                0u64
            };
            k.launch(
                "glm53_mhc_post_mix_sq",
                (sub as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.streams) + s_off)
                    .v(block_out_ptr + h_off)
                    .v(add_ptr)
                    .v(dp(&sc.mhc_post) + (off * 4 * 4) as u64)
                    .v(dp(&sc.mhc_comb) + (off * 16 * 4) as u64)
                    .v(dp(&sc.mhc_row_sq) + (off * 4) as u64)
                    .v(tap_ptr)
                    .v(sub as i32)
                    .v(h as i32)
                    .v(tap_idx)
                    .v(n_taps),
            )?;
            k.cublas_bf16_gemm_f32_out_on(
                k.stream,
                dp(&sc.streams) + s_off,
                dp(&next_mhc.fn_w),
                dp(&sc.mhc_lin_f32) + (off * 24 * 4) as u64,
                sub,
                24,
                4 * h,
                24,
            )?;
            k.launch(
                "glm53_mhc_pre_sinkhorn_from_lin_sq",
                (sub as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.streams) + s_off)
                    .v(dp(&sc.mhc_lin_f32) + (off * 24 * 4) as u64)
                    .v(dp(&sc.mhc_row_sq) + (off * 4) as u64)
                    .v(dp(&next_mhc.base_b))
                    .v(dp(&next_mhc.scale_s))
                    .v(dp(next_norm))
                    .v(dp(&sc.mhc_post) + (off * 4 * 4) as u64)
                    .v(dp(&sc.mhc_comb) + (off * 16 * 4) as u64)
                    .v(dp(&sc.h_norm) + h_off)
                    .v(sub as i32)
                    .v(h as i32)
                    .v(cfg.hc_sinkhorn_iters as i32)
                    .v(cfg.rms_norm_eps)
                    .v(cfg.hc_eps),
            )?;
            off += sub;
        }
        if let Some(blocks) = sp_blocks {
            let ok = self.xport.sp_all_gather_multi(
                &self.dev,
                k.stream,
                &[(dp(&sc.h_norm), h * 2)],
                blocks,
            )?;
            ensure!(ok, "glm53 sp_all_gather_multi(h_norm) failed");
        }
        Ok(())
    }

    /// Materialize KDA rank-1 journal entries `[j_start .. j_start + n_steps)` into `state`'s `rec_s`
    /// across all `n_kda` layers in a single 0-ULP FP32 kernel launch.
    pub fn commit_kda_journal_range(
        &self,
        state: &Glm53SequenceState,
        sc: &Glm53Scratch,
        j_start: usize,
        n_steps: usize,
    ) -> Result<()> {
        if n_steps == 0 || state.n_kda == 0 {
            return Ok(());
        }
        let nkda_loc = self.weights.shard.n_kda_heads_local();
        self.kernels.launch(
            "glm53_kda_commit_journal_all",
            (state.n_kda as u32, (nkda_loc * 4) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&state.kda_rec_ptrs))
                .v(dp(&sc.j_sk_slab))
                .v(dp(&sc.j_sg_slab))
                .v(dp(&sc.j_delta_slab))
                .v(state.n_kda as i32)
                .v(nkda_loc as i32)
                .v(KDA_JOURNAL_CAP as i32)
                .v(j_start as i32)
                .v(n_steps as i32),
        )
    }

    /// Materialize all pending KDA deferred journal entries into `rec_s` across all `n_kda` layers
    /// in a single 0-ULP FP32 kernel launch, resetting `state.kda_j_len = 0`.
    pub fn flush_kda_journal(&self, state: &mut Glm53SequenceState, sc: &Glm53Scratch) -> Result<()> {
        let n = state.kda_j_len;
        state.kda_j_len = 0;
        self.commit_kda_journal_range(state, sc, 0, n)
    }

    #[inline]
    fn uses_mcta_for_rows(&self, max_kv_len: usize, rows: usize) -> bool {
        if rows == 0 || rows > 4 {
            return false;
        }
        let has_kpool = self
            .weights
            .layers
            .iter()
            .any(|l| matches!(&l.attn, LayerAttnWeights::Mla(mw) if mw.kpool == 4));
        max_kv_len >= if has_kpool { 32_768 } else { 8_192 }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dsa_select_topk(
        &self,
        sc: &Glm53Scratch,
        kvl_ptr: u64,
        dst_idx: u64,
        dst_cnt: u64,
        rows: usize,
        cand_upper: usize,
        kpool_div: usize,
        topk: usize,
    ) -> Result<()> {
        let k = self.kernels;
        if rows <= 4 && cand_upper >= 8192 {
            let select_k = if kpool_div == 4 { topk >> 2 } else { topk };
            k.launch(
                "glm53_dsa_select_mcta_stage1",
                (16, rows as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.idx_scores))
                    .v(kvl_ptr)
                    .v(dp(&sc.idx_mcta_vals))
                    .v(dp(&sc.idx_mcta_ids))
                    .v(rows as i32)
                    .v(sc.score_stride as i32)
                    .v(kpool_div as i32)
                    .v(select_k as i32),
            )?;
            k.launch(
                "glm53_dsa_select_mcta_merge",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.idx_mcta_vals))
                    .v(dp(&sc.idx_mcta_ids))
                    .v(kvl_ptr)
                    .v(dst_idx)
                    .v(dst_cnt)
                    .v(rows as i32)
                    .v(SEL_STRIDE as i32)
                    .v(kpool_div as i32)
                    .v(select_k as i32)
                    .v(topk as i32),
            )
        } else {
            let kname = if kpool_div == 4 {
                "glm53_dsa_select_topk_kpool"
            } else {
                "glm53_dsa_select_topk_tokens"
            };
            k.launch(
                kname,
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.idx_scores))
                    .v(kvl_ptr)
                    .v(dst_idx)
                    .v(dst_cnt)
                    .v(rows as i32)
                    .v(sc.score_stride as i32)
                    .v(SEL_STRIDE as i32)
                    .v(topk as i32),
            )
        }
    }

    #[inline]
    fn choose_split_k(max_kv_len: usize, m: usize) -> usize {
        if m > MAX_VERIFY_GLM53 || max_kv_len < 256 {
            1
        } else if max_kv_len < 1024 {
            2
        } else if max_kv_len < 4096 {
            4
        } else {
            MAX_SPLIT_K
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn run_kda_attn(
        &self,
        kw: &KdaWeights,
        st: &KdaLayerState,
        kda_ord: usize,
        x_in_ptr: u64,
        y_out_ptr: u64,
        sc: &Glm53Scratch,
        m: usize,
        record_snap: bool,
        tree_mode: bool,
        l2_pf: Option<&Glm53L2PacedArgs>,
        sp_blocks: Option<&[(usize, usize)]>,
    ) -> Result<()> {
        let h = self.weights.cfg.hidden_size;
        // Wave 5A/6A: KDA dense buffers are sized to `MAX_M = 4096` (chunked inside `run_kda_attn_sub`
        // via single-launch Chunk-16 WY TC or legacy Chunk-64 WY TC), so prefill (`!record_snap && m >= 64`)
        // runs all KDA dense projections ONCE per full chunk.
        if !record_snap && !tree_mode && m >= 64 {
            self.run_kda_attn_sub(kw, st, kda_ord, x_in_ptr, y_out_ptr, sc, m, false, false)?;
        } else if m > 64 {
            let mut off = 0usize;
            while off < m {
                let sub = (m - off).min(64);
                self.run_kda_attn_sub(
                    kw,
                    st,
                    kda_ord,
                    x_in_ptr + (off * h * 2) as u64,
                    y_out_ptr + (off * h * 2) as u64,
                    sc,
                    sub,
                    record_snap,
                    false,
                )?;
                off += sub;
            }
        } else {
            self.run_kda_attn_sub(kw, st, kda_ord, x_in_ptr, y_out_ptr, sc, m, record_snap, tree_mode)?;
        }
        self.reduce_bf16_maybe_sp(y_out_ptr, sc, m, h, 0, l2_pf, sp_blocks)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_kda_front_projs(
        &self,
        kw: &KdaWeights,
        x_in_ptr: u64,
        sc: &Glm53Scratch,
        m: usize,
    ) -> Result<()> {
        let k = self.kernels;
        let h = self.weights.cfg.hidden_size;
        let c_loc = self.weights.shard.kda_channels_local();

        if m <= MAX_VERIFY_GLM53
            && kw.q_proj.is_nvfp4()
            && kw.k_proj.is_nvfp4()
            && kw.v_proj.is_nvfp4()
        {
            if let (
                LinearWeight::Nvfp4 { w: wq, s: sq, gs: gq, .. },
                LinearWeight::Nvfp4 { w: wk, s: sk, gs: gk, .. },
                LinearWeight::Nvfp4 { w: wv, s: sv, gs: gv, .. },
            ) = (&kw.q_proj, &kw.k_proj, &kw.v_proj)
            {
                crate::dispatch_assert::record(
                    crate::dispatch_assert::FMT_NVFP4,
                    m,
                    crate::dispatch_assert::ARM_MMA,
                    MAX_VERIFY_GLM53,
                    "glm53_kda_qkv3_nv4",
                );
                k.launch(
                    "glm53_nv4_kda_qkv3",
                    (((c_loc + 63) / 64) as u32, ((m + 15) / 16) as u32, 3),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(wq)).v(dp(sq)).v(*gq).v(dp(&sc.kda_xq))
                        .v(dp(wk)).v(dp(sk)).v(*gk).v(dp(&sc.kda_xk))
                        .v(dp(wv)).v(dp(sv)).v(*gv).v(dp(&sc.kda_xv))
                        .v(x_in_ptr)
                        .v(m as i32)
                        .v(h as i32)
                        .v(c_loc as i32),
                )?;
            }
        } else if m <= 16
            && c_loc % 128 == 0
            && kw.q_proj.is_exl3_k6()
            && kw.k_proj.is_exl3_k6()
            && kw.v_proj.is_exl3_k6()
        {
            if let (
                LinearWeight::Exl3 {
                    trellis: tr_q,
                    suh: suh_q,
                    svh: svh_q,
                    codebook,
                    ..
                },
                LinearWeight::Exl3 {
                    trellis: tr_k,
                    suh: suh_k,
                    svh: svh_k,
                    ..
                },
                LinearWeight::Exl3 {
                    trellis: tr_v,
                    suh: suh_v,
                    svh: svh_v,
                    ..
                },
            ) = (&kw.q_proj, &kw.k_proj, &kw.v_proj)
            {
                crate::dispatch_assert::record(
                    crate::dispatch_assert::FMT_MXFP4,
                    m,
                    crate::dispatch_assert::ARM_MMA,
                    MAX_VERIFY_GLM53,
                    "glm53_kda_qkv3",
                );
                k.launch(
                    "glm53_exl3_prep_h128_qkv3",
                    ((h / 128) as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(x_in_ptr)
                        .v(dp(suh_q))
                        .v(dp(suh_k))
                        .v(dp(suh_v))
                        .v(dp(&sc.a_qkv3))
                        .v(m as i32)
                        .v(h as i32),
                )?;
                k.launch(
                    "glm53_exl3_dense_k6_fast_qkv3",
                    ((c_loc / 128) as u32, 3, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(tr_q))
                        .v(dp(tr_k))
                        .v(dp(tr_v))
                        .v(dp(&sc.a_qkv3))
                        .v(dp(svh_q))
                        .v(dp(svh_k))
                        .v(dp(svh_v))
                        .v(dp(&sc.kda_xq))
                        .v(dp(&sc.kda_xk))
                        .v(dp(&sc.kda_xv))
                        .v(m as i32)
                        .v(c_loc as i32)
                        .v(h as i32)
                        .v(codebook.kernel_id()),
                )?;
            }
        } else if m <= MAX_VERIFY_GLM53 && h >= 256 && matches!(
            (&kw.q_proj, &kw.k_proj, &kw.v_proj),
            (
                LinearWeight::Bf12 { .. },
                LinearWeight::Bf12 { .. },
                LinearWeight::Bf12 { .. }
            )
        ) {
            if let (
                LinearWeight::Bf12 { w12: wq, esc_off: eoq, esc_kv: ekq, eb: ebq, .. },
                LinearWeight::Bf12 { w12: wk, esc_off: eok, esc_kv: ekk, eb: ebk, .. },
                LinearWeight::Bf12 { w12: wv, esc_off: eov, esc_kv: ekv, eb: ebv, .. },
            ) = (&kw.q_proj, &kw.k_proj, &kw.v_proj)
            {
                crate::dispatch_assert::record(
                    crate::dispatch_assert::FMT_BF16,
                    m,
                    crate::dispatch_assert::ARM_BF16_BINV,
                    MAX_VERIFY_GLM53,
                    "glm53_bf12_kda_qkv3",
                );
                k.launch(
                    "glm53_bf12_kda_qkv3",
                    (((c_loc + 15) / 16) as u32, ((m + 15) / 16) as u32, 3),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(wq)).v(dp(eoq)).v(dp(ekq)).v(*ebq).v(dp(&sc.kda_xq))
                        .v(dp(wk)).v(dp(eok)).v(dp(ekk)).v(*ebk).v(dp(&sc.kda_xk))
                        .v(dp(wv)).v(dp(eov)).v(dp(ekv)).v(*ebv).v(dp(&sc.kda_xv))
                        .v(x_in_ptr)
                        .v(m as i32)
                        .v(h as i32)
                        .v(c_loc as i32),
                )?;
            }
        } else if m <= MAX_VERIFY_GLM53 && h >= 256 && matches!(
            (&kw.q_proj, &kw.k_proj, &kw.v_proj),
            (
                LinearWeight::Fp8B32 { .. },
                LinearWeight::Fp8B32 { .. },
                LinearWeight::Fp8B32 { .. }
            )
        ) {
            if let (
                LinearWeight::Fp8B32 { w8: wq, sc: sq, ntiles: nt, .. },
                LinearWeight::Fp8B32 { w8: wk, sc: sk, .. },
                LinearWeight::Fp8B32 { w8: wv, sc: sv, .. },
            ) = (&kw.q_proj, &kw.k_proj, &kw.v_proj)
            {
                crate::dispatch_assert::record(
                    crate::dispatch_assert::FMT_BF16,
                    m,
                    crate::dispatch_assert::ARM_BF16_BINV,
                    MAX_VERIFY_GLM53,
                    "glm53_fp8_b32_kda_qkv3",
                );
                k.launch(
                    "glm53_fp8_b32_kda_qkv3",
                    (*nt as u32, ((m + 15) / 16) as u32, 3),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(wq)).v(dp(sq)).v(dp(&sc.kda_xq))
                        .v(dp(wk)).v(dp(sk)).v(dp(&sc.kda_xk))
                        .v(dp(wv)).v(dp(sv)).v(dp(&sc.kda_xv))
                        .v(x_in_ptr)
                        .v(m as i32)
                        .v(h as i32)
                        .v(*nt as i32)
                        .v(c_loc as i32),
                )?;
            }
        } else {
            k.linear_triple3_on(
                k.stream,
                &kw.q_proj,
                dp(&sc.kda_xq),
                &kw.k_proj,
                dp(&sc.kda_xk),
                &kw.v_proj,
                dp(&sc.kda_xv),
                x_in_ptr,
                dp(&sc.a_h128),
                dp(&sc.c_raw),
                m,
                "glm53_kda_q",
                "glm53_kda_k",
                "glm53_kda_v",
            )?;
        }

        k.linear_triple3_on(
            k.stream,
            &kw.f_a_proj,
            dp(&sc.kda_fa),
            &kw.g_a_proj,
            dp(&sc.kda_ga),
            &kw.b_proj,
            dp(&sc.kda_beta),
            x_in_ptr,
            dp(&sc.a_h128),
            dp(&sc.c_raw),
            m,
            "glm53_kda_fa",
            "glm53_kda_ga",
            "glm53_kda_b",
        )?;
        k.linear_forward(&kw.f_b_proj, dp(&sc.kda_fa), dp(&sc.kda_fb), dp(&sc.a_h128), dp(&sc.c_raw), m, "glm53_kda_fb")?;
        k.linear_forward(&kw.g_b_proj, dp(&sc.kda_ga), dp(&sc.kda_gb), dp(&sc.a_h128), dp(&sc.c_raw), m, "glm53_kda_gb")
    }

    #[allow(clippy::too_many_arguments)]
    fn run_kda_attn_sub(
        &self,
        kw: &KdaWeights,
        st: &KdaLayerState,
        kda_ord: usize,
        x_in_ptr: u64,
        y_out_ptr: u64,
        sc: &Glm53Scratch,
        m: usize,
        record_snap: bool,
        tree_mode: bool,
    ) -> Result<()> {
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let shard = &self.weights.shard;
        let nkda_loc = shard.n_kda_heads_local();
        let c_loc = shard.kda_channels_local();

        self.run_kda_front_projs(kw, x_in_ptr, sc, m)?;

        if tree_mode {
            // Milestone 1: Zero-recomputation 2-slot SMEM DFS Tree-KDA composing cleanly with Wave 7A
            // deferred journal (`st.rec_s` and `conv_{q,k,v}` stay strictly READ-ONLY!).
            let snap_off = (kda_ord * MAX_VERIFY_GLM53 * 3 * c_loc * 2) as u64;
            let j_off = (kda_ord * KDA_JOURNAL_CAP * c_loc * 4) as u64;
            k.launch(
                "glm53_kda_tree_dfs_decode",
                (4u32, nkda_loc as u32, 1),
                (128, 1, 1),
                32_768,
                KArgs::new()
                    .v(dp(&sc.kda_xq))
                    .v(dp(&sc.kda_xk))
                    .v(dp(&sc.kda_xv))
                    .v(dp(&sc.kda_fb))
                    .v(dp(&sc.kda_beta))
                    .v(dp(&kw.q_conv1d))
                    .v(dp(&kw.k_conv1d))
                    .v(dp(&kw.v_conv1d))
                    .v(dp(&kw.a_log))
                    .v(dp(&kw.dt_bias))
                    .v(dp(&st.q_conv))
                    .v(dp(&st.k_conv))
                    .v(dp(&st.v_conv))
                    .v(dp(&st.rec_s))
                    .v(dp(&sc.snap_q_slab) + snap_off)
                    .v(dp(&sc.snap_k_slab) + snap_off)
                    .v(dp(&sc.snap_v_slab) + snap_off)
                    .v(dp(&sc.j_sk_slab) + j_off)
                    .v(dp(&sc.j_sg_slab) + j_off)
                    .v(dp(&sc.j_delta_slab) + j_off)
                    .v(dp(&sc.kda_j_len_dev))
                    .v(dp(&sc.kda_out))
                    .v(dp(&sc.tree_parents_dev))
                    .v(m as i32)
                    .v(nkda_loc as i32)
                    .v(cfg.linear_gate_lower_bound)
                    .v(2i32),
            )?;
            k.launch(
                "glm53_kda_o_norm_sigmoid",
                (nkda_loc as u32, m as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.kda_out))
                    .v(dp(&sc.kda_gb))
                    .v(dp(&kw.o_norm))
                    .v(m as i32)
                    .v(nkda_loc as i32)
                    .v(cfg.rms_norm_eps),
            )?;
            return k.linear_forward(&kw.o_proj, dp(&sc.kda_out), y_out_ptr, dp(&sc.a_h128), dp(&sc.c_raw), m, "glm53_kda_o");
        }

        if !record_snap && m >= 64 && cfg.linear_gate_lower_bound < 0.0 && cfg.linear_gate_lower_bound >= -5.5 {
            // Wave 6A + Wave C: Single-Launch Fused Chunk-16 BF16 Tensor-Core WY KDA Prefill (`nkda_loc >= 16`
            // covers TP1=64, TP2=32, AND TP4=16 -> removes 2 extra DRAM launches on TP2/TP4 too!).
            if nkda_loc >= 16 {
                k.launch(
                    "glm53_kda_prep_wy16_out",
                    (nkda_loc as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.kda_xq))
                        .v(dp(&sc.kda_xk))
                        .v(dp(&sc.kda_xv))
                        .v(dp(&sc.kda_fb))
                        .v(dp(&sc.kda_gb))
                        .v(dp(&sc.kda_beta))
                        .v(dp(&kw.q_conv1d))
                        .v(dp(&kw.k_conv1d))
                        .v(dp(&kw.v_conv1d))
                        .v(dp(&kw.dt_bias))
                        .v(dp(&kw.a_log))
                        .v(dp(&kw.o_norm))
                        .v(dp(&st.q_conv))
                        .v(dp(&st.k_conv))
                        .v(dp(&st.v_conv))
                        .v(dp(&st.rec_s))
                        .v(dp(&sc.kda_out))
                        .v(m as u32)
                        .v(nkda_loc as u32)
                        .v(cfg.linear_gate_lower_bound)
                        .v(cfg.rms_norm_eps),
                )?;
            } else {
                k.launch(
                    "glm53_kda_prep_wy16_gv2",
                    (nkda_loc as u32, 2, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.kda_xq))
                        .v(dp(&sc.kda_xk))
                        .v(dp(&sc.kda_xv))
                        .v(dp(&sc.kda_fb))
                        .v(dp(&sc.kda_beta))
                        .v(dp(&kw.q_conv1d))
                        .v(dp(&kw.k_conv1d))
                        .v(dp(&kw.v_conv1d))
                        .v(dp(&kw.dt_bias))
                        .v(dp(&kw.a_log))
                        .v(dp(&st.q_conv))
                        .v(dp(&st.k_conv))
                        .v(dp(&st.v_conv))
                        .v(dp(&st.rec_s))
                        .v(dp(&sc.kda_out))
                        .v(m as u32)
                        .v(nkda_loc as u32)
                        .v(cfg.linear_gate_lower_bound),
                )?;
                k.launch(
                    "glm53_kda_wy_update_conv_hist",
                    (((c_loc + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.kda_xq))
                        .v(dp(&sc.kda_xk))
                        .v(dp(&sc.kda_xv))
                        .v(dp(&st.q_conv))
                        .v(dp(&st.k_conv))
                        .v(dp(&st.v_conv))
                        .v(m as u32)
                        .v(c_loc as u32),
                )?;
                k.launch(
                    "glm53_kda_o_norm_sigmoid",
                    (nkda_loc as u32, m as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.kda_out))
                        .v(dp(&sc.kda_gb))
                        .v(dp(&kw.o_norm))
                        .v(m as i32)
                        .v(nkda_loc as i32)
                        .v(cfg.rms_norm_eps),
                )?;
            }
        } else if !record_snap && m >= 64 {
            // Wave 2: Chunk-64 Split-FP16 WY Tensor-Core KDA Prefill (fuses conv1d+SiLU+L2+decay in prep
            // and RMSNorm*sigmoid(g) in final; replaces sequential `glm53_kda_recurrent` for 5-20x speedup!)
            let mut off = 0usize;
            while off < m {
                let m_sub = (m - off).min(WY_MAX_SUB);
                let n_chk = (m_sub + 63) / 64;
                let row_bf16_off = (off * c_loc * 2) as u64;
                let beta_bf16_off = (off * nkda_loc * 2) as u64;
                k.launch(
                    "glm53_kda_wy_prep",
                    (nkda_loc as u32, ((m_sub + 7) / 8) as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.kda_xq))
                        .v(dp(&sc.kda_xk))
                        .v(dp(&sc.kda_xv))
                        .v(dp(&sc.kda_fb) + row_bf16_off)
                        .v(dp(&sc.kda_beta) + beta_bf16_off)
                        .v(dp(&kw.q_conv1d))
                        .v(dp(&kw.k_conv1d))
                        .v(dp(&kw.v_conv1d))
                        .v(dp(&kw.dt_bias))
                        .v(dp(&kw.a_log))
                        .v(dp(&st.q_conv))
                        .v(dp(&st.k_conv))
                        .v(dp(&st.v_conv))
                        .v(dp(&sc.wy_q))
                        .v(dp(&sc.wy_k))
                        .v(dp(&sc.wy_v))
                        .v(dp(&sc.wy_g))
                        .v(dp(&sc.wy_r))
                        .v(off as u32)
                        .v(m_sub as u32)
                        .v(nkda_loc as u32)
                        .v(cfg.linear_gate_lower_bound),
                )?;
                k.launch(
                    "glm53_kda_wy_intra",
                    (n_chk as u32, nkda_loc as u32, 1),
                    (256, 1, 1),
                    93_440,
                    KArgs::new()
                        .v(dp(&sc.wy_q))
                        .v(dp(&sc.wy_k))
                        .v(dp(&sc.wy_v))
                        .v(dp(&sc.wy_g))
                        .v(dp(&sc.wy_r))
                        .v(dp(&sc.wy_w))
                        .v(dp(&sc.wy_u))
                        .v(dp(&sc.wy_p))
                        .v(dp(&sc.wy_kd))
                        .v(dp(&sc.wy_qd))
                        .v(dp(&sc.wy_e63))
                        .v(m_sub as u32)
                        .v(n_chk as u32)
                        .v(nkda_loc as u32),
                )?;
                k.launch(
                    "glm53_kda_wy_inter",
                    (4, nkda_loc as u32, 1),
                    (128, 1, 1),
                    49_664,
                    KArgs::new()
                        .v(dp(&sc.wy_w))
                        .v(dp(&sc.wy_u))
                        .v(dp(&sc.wy_kd))
                        .v(dp(&sc.wy_qd))
                        .v(dp(&sc.wy_e63))
                        .v(dp(&st.rec_s))
                        .v(dp(&sc.wy_yt))
                        .v(m_sub as u32)
                        .v(n_chk as u32)
                        .v(nkda_loc as u32),
                )?;
                k.launch(
                    "glm53_kda_wy_final",
                    (n_chk as u32, nkda_loc as u32, 1),
                    (256, 1, 1),
                    49_152,
                    KArgs::new()
                        .v(dp(&sc.wy_p))
                        .v(dp(&sc.wy_u))
                        .v(dp(&sc.wy_yt))
                        .v(dp(&sc.kda_gb) + row_bf16_off)
                        .v(dp(&kw.o_norm))
                        .v(dp(&sc.kda_out) + row_bf16_off)
                        .v(m_sub as u32)
                        .v(n_chk as u32)
                        .v(nkda_loc as u32)
                        .v(cfg.rms_norm_eps),
                )?;
                off += m_sub;
            }
            k.launch(
                "glm53_kda_wy_update_conv_hist",
                (((c_loc + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.kda_xq))
                    .v(dp(&sc.kda_xk))
                    .v(dp(&sc.kda_xv))
                    .v(dp(&st.q_conv))
                    .v(dp(&st.k_conv))
                    .v(dp(&st.v_conv))
                    .v(m as u32)
                    .v(c_loc as u32),
            )?;
        } else if nkda_loc >= 24 {
            // Wave B2: 3-in-1 single-launch fused `conv1d_silu_qkv` + `recurrent[_journal]` + `o_norm_sigmoid`
            let use_j = record_snap && m > 1;
            let (snap_q_ptr, snap_k_ptr, snap_v_ptr, j_sk_ptr, j_sg_ptr, j_d_ptr) = if use_j {
                let s_off = (kda_ord * MAX_VERIFY_GLM53 * 3 * c_loc * 2) as u64;
                let j_off = (kda_ord * KDA_JOURNAL_CAP * c_loc * 4) as u64;
                (
                    dp(&sc.snap_q_slab) + s_off,
                    dp(&sc.snap_k_slab) + s_off,
                    dp(&sc.snap_v_slab) + s_off,
                    dp(&sc.j_sk_slab) + j_off,
                    dp(&sc.j_sg_slab) + j_off,
                    dp(&sc.j_delta_slab) + j_off,
                )
            } else {
                (0u64, 0u64, 0u64, 0u64, 0u64, 0u64)
            };
            k.launch(
                "glm53_kda_conv_rec_fused",
                (nkda_loc as u32, 1, 1),
                (512, 1, 1),
                65_536,
                KArgs::new()
                    .v(dp(&sc.kda_xq))
                    .v(dp(&sc.kda_xk))
                    .v(dp(&sc.kda_xv))
                    .v(dp(&sc.kda_fb))
                    .v(dp(&sc.kda_gb))
                    .v(dp(&sc.kda_beta))
                    .v(dp(&kw.q_conv1d))
                    .v(dp(&kw.k_conv1d))
                    .v(dp(&kw.v_conv1d))
                    .v(dp(&kw.a_log))
                    .v(dp(&kw.dt_bias))
                    .v(dp(&kw.o_norm))
                    .v(dp(&st.q_conv))
                    .v(dp(&st.k_conv))
                    .v(dp(&st.v_conv))
                    .v(dp(&st.rec_s))
                    .v(dp(&sc.kda_out))
                    .v(snap_q_ptr)
                    .v(snap_k_ptr)
                    .v(snap_v_ptr)
                    .v(j_sk_ptr)
                    .v(j_sg_ptr)
                    .v(j_d_ptr)
                    .v(dp(&sc.kda_j_len_dev))
                    .v(m as i32)
                    .v(nkda_loc as i32)
                    .v(cfg.linear_gate_lower_bound)
                    .v(cfg.rms_norm_eps)
                    .v(i32::from(use_j)),
            )?;
        } else {
            let (snap_q_ptr, snap_k_ptr, snap_v_ptr) = if record_snap && m > 1 {
                let off_bytes = (kda_ord * MAX_VERIFY_GLM53 * 3 * c_loc * 2) as u64;
                (
                    dp(&sc.snap_q_slab) + off_bytes,
                    dp(&sc.snap_k_slab) + off_bytes,
                    dp(&sc.snap_v_slab) + off_bytes,
                )
            } else {
                (0u64, 0u64, 0u64)
            };

            k.launch(
                "glm53_kda_conv1d_silu_qkv",
                (((c_loc + 255) / 256) as u32, 3, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.kda_xq))
                    .v(dp(&sc.kda_xk))
                    .v(dp(&sc.kda_xv))
                    .v(dp(&kw.q_conv1d))
                    .v(dp(&kw.k_conv1d))
                    .v(dp(&kw.v_conv1d))
                    .v(dp(&st.q_conv))
                    .v(dp(&st.k_conv))
                    .v(dp(&st.v_conv))
                    .v(dp(&sc.kda_oq))
                    .v(dp(&sc.kda_ok))
                    .v(dp(&sc.kda_ov))
                    .v(snap_q_ptr)
                    .v(snap_k_ptr)
                    .v(snap_v_ptr)
                    .v(m as i32)
                    .v(c_loc as i32),
            )?;

            if record_snap && m > 1 {
                // Wave 7A-2 Records-Mode + Deferred Journal: READ-ONLY on `st.rec_s`, appends rank-1
                // vectors to `j_{sk,sg,delta}_slab[kda_ord, j_len..j_len+m]` (ZERO S write during verify!).
                let j_bytes = (kda_ord * KDA_JOURNAL_CAP * c_loc * 4) as u64;
                k.launch(
                    "glm53_kda_recurrent_journal",
                    ((nkda_loc * 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.kda_oq))
                        .v(dp(&sc.kda_ok))
                        .v(dp(&sc.kda_ov))
                        .v(dp(&sc.kda_fb))
                        .v(dp(&sc.kda_beta))
                        .v(dp(&kw.a_log))
                        .v(dp(&kw.dt_bias))
                        .v(dp(&st.rec_s))
                        .v(dp(&sc.kda_out))
                        .v(dp(&sc.j_sk_slab) + j_bytes)
                        .v(dp(&sc.j_sg_slab) + j_bytes)
                        .v(dp(&sc.j_delta_slab) + j_bytes)
                        .v(dp(&sc.kda_j_len_dev))
                        .v(m as i32)
                        .v(nkda_loc as i32)
                        .v(cfg.linear_gate_lower_bound),
                )?;
            } else {
                k.launch(
                    "glm53_kda_recurrent",
                    ((nkda_loc * 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.kda_oq))
                        .v(dp(&sc.kda_ok))
                        .v(dp(&sc.kda_ov))
                        .v(dp(&sc.kda_fb))
                        .v(dp(&sc.kda_beta))
                        .v(dp(&kw.a_log))
                        .v(dp(&kw.dt_bias))
                        .v(dp(&st.rec_s))
                        .v(dp(&sc.kda_out))
                        .v(0u64)
                        .v(0u64)
                        .v(0u64)
                        .v(0u64)
                        .v(m as i32)
                        .v(nkda_loc as i32)
                        .v(cfg.linear_gate_lower_bound),
                )?;
            }

            k.launch(
                "glm53_kda_o_norm_sigmoid",
                (nkda_loc as u32, m as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.kda_out))
                    .v(dp(&sc.kda_gb))
                    .v(dp(&kw.o_norm))
                    .v(m as i32)
                    .v(nkda_loc as i32)
                    .v(cfg.rms_norm_eps),
            )?;
        }

        k.linear_forward(&kw.o_proj, dp(&sc.kda_out), y_out_ptr, dp(&sc.a_h128), dp(&sc.c_raw), m, "glm53_kda_o")
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mla_attn(
        &self,
        mw: &MlaWeights,
        mc: &MlaCache,
        x_in_ptr: u64,
        y_out_ptr: u64,
        sc: &Glm53Scratch,
        m: usize,
        max_kv_len: usize,
        split_k: usize,
        save_for_mtp: bool,
        use_mtp_shared_sel: bool,
        record_hidraft: bool,
        capturing: bool,
        tree_mode: bool,
        l2_pf: Option<&Glm53L2PacedArgs>,
        sp_blocks: Option<&[(usize, usize)]>,
        row_meta_off: usize,
    ) -> Result<()> {
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let shard = &self.weights.shard;
        let h = cfg.hidden_size;
        let nh_loc = shard.n_heads_local();
        let q_lora = cfg.q_lora_rank;
        let kv_a_stride = mw.kv_a_proj.n_out();
        let cpos_ptr = dp(&sc.cache_pos_dev) + (row_meta_off * 4) as u64;
        let rpos_ptr = if tree_mode { dp(&sc.rope_pos_dev) + (row_meta_off * 4) as u64 } else { cpos_ptr };
        let kvl_ptr = dp(&sc.kv_lens_dev) + (row_meta_off * 4) as u64;

        // 1. Wave 6B Hoisted Front Projections (run ONCE across all `m` rows -> 4x fewer BF12 sweeps on TP=1!)
        k.linear_pair2_on(
            k.stream,
            &mw.q_a_proj,
            dp(&sc.q_lora_buf),
            &mw.kv_a_proj,
            dp(&sc.kv_a_raw),
            x_in_ptr,
            dp(&sc.a_h128),
            dp(&sc.c_raw),
            m,
            "glm53_mla_qa",
            "glm53_mla_kva",
        )?;
        k.launch(
            "glm53_rmsnorm_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.q_lora_buf))
                .v(dp(&mw.q_a_norm))
                .v(dp(&sc.q_lora_norm))
                .v(m as i32)
                .v(q_lora as i32)
                .v(cfg.rms_norm_eps),
        )?;
        k.linear_forward(&mw.q_b_proj, dp(&sc.q_lora_norm), dp(&sc.q_full), dp(&sc.a_h128), dp(&sc.c_raw), m, "glm53_mla_qb")?;
        if mw.has_rope {
            k.launch(
                "glm53_mla_rope_q_interleave",
                (nh_loc as u32, m as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.q_full))
                    .v(rpos_ptr)
                    .v(m as i32)
                    .v(nh_loc as i32)
                    .v(cfg.rope_theta),
            )?;
        }

        // 2. Compressed MLA KV store (BF16, lossless 864B BF12, opt-in 516B E4M3 FP8, or 288B inline NVFP4!)
        if mc.is_nvfp4() {
            k.launch(
                "glm53_mla_prep_kv_nvfp4",
                (m as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.kv_a_raw))
                    .v(dp(&mw.kv_a_norm))
                    .v(mc.kv_nvfp4_ptr())
                    .v(mc.kv_rope_bf16_ptr())
                    .v(cpos_ptr)
                    .v(rpos_ptr)
                    .v(m as i32)
                    .v(kv_a_stride as i32)
                    .v(if mw.has_rope { 64i32 } else { 0i32 })
                    .v(cfg.rope_theta)
                    .v(cfg.rms_norm_eps),
            )?;
        } else if mc.is_fp8() {
            k.launch(
                "glm53_mla_prep_kv_fp8",
                (m as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.kv_a_raw))
                    .v(dp(&mw.kv_a_norm))
                    .v(mc.kv_fp8_u32_ptr())
                    .v(mc.kv_fp8_sc_ptr())
                    .v(mc.kv_rope_bf16_ptr())
                    .v(cpos_ptr)
                    .v(rpos_ptr)
                    .v(m as i32)
                    .v(kv_a_stride as i32)
                    .v(if mw.has_rope { 64i32 } else { 0i32 })
                    .v(cfg.rope_theta)
                    .v(cfg.rms_norm_eps),
            )?;
        } else {
            k.launch(
                "glm53_mla_prep_kv",
                (m as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.kv_a_raw))
                    .v(dp(&mw.kv_a_norm))
                    .v(mc.kv_bf16_ptr())
                    .v(mc.kv_bf12_ptr())
                    .v(cpos_ptr)
                    .v(rpos_ptr)
                    .v(m as i32)
                    .v(kv_a_stride as i32)
                    .v(if mw.has_rope { 64i32 } else { 0i32 })
                    .v(cfg.rope_theta)
                    .v(cfg.rms_norm_eps),
            )?;
        }

        // 3. Hoisted DSA Indexer Front Projections & Cache Build (ONCE across all `m` rows!)
        if !use_mtp_shared_sel {
            if let Some(ix) = &mw.indexer {
                k.linear_forward(&ix.wq_b, dp(&sc.q_lora_norm), dp(&sc.idx_q), dp(&sc.a_h128), dp(&sc.c_raw), m, "glm53_dsa_wqb")?;
                let idx_k_ptr = dp(mc.idx_k_cache.as_ref().expect("full_indexer idx_k_cache"));
                if mw.kpool == 4 {
                    let gate_w = ix.kpool_gate.as_ref().expect("kpool_gate");
                    let ape = ix.kpool_ape.as_ref().expect("kpool_ape");
                    let gate_cache_ptr = dp(mc.idx_gate_cache.as_ref().expect("idx_gate_cache"));
                    let pool_cache_ptr = dp(mc.idx_pool_cache.as_ref().expect("idx_pool_cache"));
                    k.linear_triple3_on(
                        k.stream,
                        &ix.wk,
                        dp(&sc.idx_wk),
                        &ix.weights_proj,
                        dp(&sc.idx_hw_bf16),
                        gate_w,
                        dp(&sc.idx_gate),
                        x_in_ptr,
                        dp(&sc.a_h128),
                        dp(&sc.c_raw),
                        m,
                        "glm53_dsa_wk",
                        "glm53_dsa_wproj",
                        "glm53_dsa_kpool_gate",
                    )?;
                    let ring_mask = mc
                        .idx_k_cache
                        .as_ref()
                        .map(|b| (b.len() / 128).saturating_sub(1) as i32)
                        .unwrap_or(i32::MAX);
                    k.launch(
                        "glm53_dsa_idx_prep_kpool_tok",
                        (m as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.idx_wk))
                            .v(dp(&sc.idx_gate))
                            .v(dp(&ix.k_norm_w))
                            .v(dp(&ix.k_norm_b))
                            .v(dp(&sc.idx_hw_bf16))
                            .v(dp(&sc.idx_hw_f32))
                            .v(idx_k_ptr)
                            .v(gate_cache_ptr)
                            .v(cpos_ptr)
                            .v(m as i32)
                            .v(1e-6f32)
                            .v(ring_mask),
                    )?;
                    if !tree_mode {
                        let max_touched_pools = (m + 7) / 4 + 1;
                        k.launch(
                            "glm53_dsa_idx_build_kpool",
                            (max_touched_pools as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(idx_k_ptr)
                                .v(gate_cache_ptr)
                                .v(dp(ape))
                                .v(pool_cache_ptr)
                                .v(cpos_ptr)
                                .v(m as i32)
                                .v(ring_mask),
                        )?;
                    }
                } else {
                    k.linear_pair2_on(
                        k.stream,
                        &ix.wk,
                        dp(&sc.idx_wk),
                        &ix.weights_proj,
                        dp(&sc.idx_hw_bf16),
                        x_in_ptr,
                        dp(&sc.a_h128),
                        dp(&sc.c_raw),
                        m,
                        "glm53_dsa_wk",
                        "glm53_dsa_wproj",
                    )?;
                    k.launch(
                        "glm53_dsa_idx_prep_moe",
                        (m as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.idx_wk))
                            .v(dp(&ix.k_norm_w))
                            .v(dp(&ix.k_norm_b))
                            .v(dp(&sc.idx_q))
                            .v(dp(&sc.idx_hw_bf16))
                            .v(dp(&sc.idx_hw_f32))
                            .v(idx_k_ptr)
                            .v(cpos_ptr)
                            .v(rpos_ptr)
                            .v(m as i32)
                            .v(cfg.rope_theta)
                            .v(1e-6f32),
                    )?;
                }
            }
        }

        // 4. Sub-chunked Attention Core (`idx_score/select -> W_uk -> Sparse MLA -> W_uv`)
        //    Only `sel_indices`, `q_abs`, and `o_lat` are bounded by `mla_sub_m`; all dense projections stay hoisted!
        //    Wave 6C + 7B-1b + Sieve Union-Only:
        //      - `--kv-cache fp8`: stream persistent E4M3 KV directly at ALL context lengths (zero conversion).
        //      - `--kv-cache bf12/bf16`:
        //          * Dense cold prefill <= 64K (`max_kv_len <= mla_kv_cap` and multiple sub-chunks covering
        //            most of the KV cache): pre-quantize `0..max_kv_len` ONCE/layer.
        //          * Sparse appends <= 64K (`m <= sub_cap` and `max_kv_len > 2 * index_topk`, or high sparsity):
        //            Sieve union-only direct conversion (only unique selected KV rows, 3-20x fewer conversions!).
        //          * Long context > 64K (up to 262K+): Sieve union-only compact conversion + index remap with
        //            `sub_cap = mla_union_compact_sub` (mathematically guarantees `n_union <= mla_kv_cap`),
        //            unlocking double-buffered FP8 FlashMLA up to 262K on lossless `bf12`!
        let fp8_tc_prefill = m > MAX_VERIFY_GLM53 && !mw.has_rope && !mc.is_nvfp4() && max_kv_len > 0;
        let union_cap = sc.mla_kv_sc.len();
        let can_sieve_union = fp8_tc_prefill
            && !capturing
            && !mc.is_fp8()
            && mw.indexer.is_some()
            && max_kv_len <= sc.mla_union_gen.len()
            && union_cap >= SEL_STRIDE;
        let sieve_compact = can_sieve_union && max_kv_len > union_cap;
        let sieve_direct = can_sieve_union
            && max_kv_len <= union_cap
            && max_kv_len > cfg.index_topk.saturating_mul(2)
            && (m <= sc.mla_sub_m
                || m.div_ceil(sc.mla_sub_m.max(1)).saturating_mul(cfg.index_topk).saturating_mul(2) < max_kv_len);
        let use_sieve_union = sieve_compact || sieve_direct;
        // Allocate one shared generation tag per layer for `sieve_direct` so a slot converted
        // by an earlier sub-chunk in this layer is skipped in later sub-chunks (converted <= 1x).
        let direct_layer_epoch = if sieve_direct {
            let mut ep = sc.mla_union_epoch.fetch_add(1, std::sync::atomic::Ordering::Relaxed).wrapping_add(1);
            if ep == 0 {
                k.memset_zero(dp(&sc.mla_union_gen), sc.mla_union_gen.len() * 4)?;
                ep = sc.mla_union_epoch.fetch_add(1, std::sync::atomic::Ordering::Relaxed).wrapping_add(1);
            }
            ep
        } else {
            0
        };

        let (kv_e4_ptr, kv_sc_ptr) = if fp8_tc_prefill {
            if mc.is_fp8() {
                (mc.kv_fp8_u32_ptr(), mc.kv_fp8_sc_ptr())
            } else if use_sieve_union {
                (dp(&sc.mla_kv_e4m3), dp(&sc.mla_kv_sc))
            } else if max_kv_len <= union_cap {
                k.launch(
                    "glm53_mla_kv_to_e4m3",
                    (((max_kv_len + 7) / 8) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(mc.kv_bf16_ptr())
                        .v(mc.kv_bf12_ptr())
                        .v(dp(&sc.mla_kv_e4m3))
                        .v(dp(&sc.mla_kv_sc))
                        .v(max_kv_len as i32),
                )?;
                (dp(&sc.mla_kv_e4m3), dp(&sc.mla_kv_sc))
            } else {
                (0u64, 0u64)
            }
        } else {
            (0u64, 0u64)
        };
        let sub_cap = if sieve_compact {
            sc.mla_union_compact_sub.max(1)
        } else {
            sc.mla_sub_m.max(1)
        };
        let scale = 1.0f32 / (cfg.qk_head_dim as f32).sqrt(); // 256^-0.5 = 0.0625
        let mut row_off = 0usize;
        while row_off < m {
            let sub = (m - row_off).min(sub_cap);
            let sub_max_kv = max_kv_len.saturating_sub(m - (row_off + sub)).max(1);
            let sub_kvl_ptr = kvl_ptr + (row_off * 4) as u64;

            let (sel_idx_ptr, sel_cnt_ptr) = if use_mtp_shared_sel {
                (dp(&sc.mtp_sel_indices), dp(&sc.mtp_sel_counts))
            } else if mw.indexer.is_some() {
                let dst_idx = if save_for_mtp { dp(&sc.mtp_sel_indices) } else { dp(&sc.sel_indices) };
                let dst_cnt = if save_for_mtp { dp(&sc.mtp_sel_counts) } else { dp(&sc.sel_counts) };
                if mw.kpool == 4 {
                    let pool_cache_ptr = dp(mc.idx_pool_cache.as_ref().expect("idx_pool_cache"));
                    let n_pools_upper = (sub_max_kv / 4).max(1);
                    if m > MAX_VERIFY_GLM53 {
                        let mut off = 0usize;
                        while off < sub {
                            let isub = (sub - off).min(IDX_SUB_MAX);
                            let grow = row_off + off;
                            k.launch(
                                "glm53_dsa_idx_score_tc",
                                (((n_pools_upper + 31) / 32) as u32, ((isub + 15) / 16) as u32, 1),
                                (128, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&sc.idx_q) + (grow * 32 * 128 * 2) as u64)
                                    .v(dp(&sc.idx_hw_f32) + (grow * 32 * 4) as u64)
                                    .v(pool_cache_ptr)
                                    .v(sub_kvl_ptr + (off * 4) as u64)
                                    .v(dp(&sc.idx_scores))
                                    .v(isub as i32)
                                    .v(sc.score_stride as i32)
                                    .v(4i32),
                            )?;
                            k.launch(
                                "glm53_dsa_select_topk_kpool",
                                (isub as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&sc.idx_scores))
                                    .v(sub_kvl_ptr + (off * 4) as u64)
                                    .v(dst_idx + (off * SEL_STRIDE * 4) as u64)
                                    .v(dst_cnt + (off * 4) as u64)
                                    .v(isub as i32)
                                    .v(sc.score_stride as i32)
                                    .v(SEL_STRIDE as i32)
                                    .v(cfg.index_topk as i32),
                            )?;
                            off += isub;
                        }
                    } else if tree_mode {
                        let ix = mw.indexer.as_ref().expect("kpool tree indexer");
                        let ape = ix.kpool_ape.as_ref().expect("kpool_ape");
                        let idx_k_ptr = dp(mc.idx_k_cache.as_ref().expect("idx_k_cache"));
                        let gate_cache_ptr = dp(mc.idx_gate_cache.as_ref().expect("idx_gate_cache"));
                        let score_gx = if capturing { 128u32 } else { ((n_pools_upper + 31) / 32).clamp(1, 128) as u32 };
                        k.launch(
                            "glm53_dsa_idx_score_tc",
                            (score_gx, ((sub + 15) / 16) as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&sc.idx_q) + (row_off * 32 * 128 * 2) as u64)
                                .v(dp(&sc.idx_hw_f32) + (row_off * 32 * 4) as u64)
                                .v(pool_cache_ptr)
                                .v(sub_kvl_ptr)
                                .v(dp(&sc.idx_scores))
                                .v(sub as i32)
                                .v(sc.score_stride as i32)
                                .v(4i32),
                        )?;
                        let ring_mask = mc
                            .idx_k_cache
                            .as_ref()
                            .map(|b| (b.len() / 128).saturating_sub(1) as i32)
                            .unwrap_or(i32::MAX);
                        k.launch(
                            "glm53_dsa_select_topk_kpool_tree",
                            (sub as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&sc.idx_scores))
                                .v(dp(&sc.idx_q) + (row_off * 32 * 128 * 2) as u64)
                                .v(dp(&sc.idx_hw_f32) + (row_off * 32 * 4) as u64)
                                .v(idx_k_ptr)
                                .v(gate_cache_ptr)
                                .v(dp(ape))
                                .v(dp(&sc.tree_parents_dev))
                                .v(dp(&sc.tree_depths_dev))
                                .v(cpos_ptr)
                                .v(dst_idx)
                                .v(dst_cnt)
                                .v(sub as i32)
                                .v(sc.score_stride as i32)
                                .v(SEL_STRIDE as i32)
                                .v(cfg.index_topk as i32)
                                .v(ring_mask),
                        )?;
                        if record_hidraft && row_off == 0 && sub <= MAX_VERIFY_GLM53 {
                            k.launch(
                                "glm53_hidraft_record_page_scores",
                                (sub as u32, sc.hd_page_stride.div_ceil(8).max(1) as u32, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&sc.idx_scores))
                                    .v(sub_kvl_ptr)
                                    .v(dp(&sc.hd_stage_scores))
                                    .v(sub as i32)
                                    .v(sc.score_stride as i32)
                                    .v(sc.hd_page_stride as i32)
                                    .v(4i32),
                            )?;
                        }
                    } else {
                        let score_gx = if capturing { 128u32 } else { ((n_pools_upper + 31) / 32).clamp(1, 128) as u32 };
                        k.launch(
                            "glm53_dsa_idx_score_tc",
                            (score_gx, ((sub + 15) / 16) as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&sc.idx_q) + (row_off * 32 * 128 * 2) as u64)
                                .v(dp(&sc.idx_hw_f32) + (row_off * 32 * 4) as u64)
                                .v(pool_cache_ptr)
                                .v(sub_kvl_ptr)
                                .v(dp(&sc.idx_scores))
                                .v(sub as i32)
                                .v(sc.score_stride as i32)
                                .v(4i32),
                        )?;
                        self.launch_dsa_select_topk(
                            sc,
                            sub_kvl_ptr,
                            dst_idx,
                            dst_cnt,
                            sub,
                            n_pools_upper,
                            4,
                            cfg.index_topk,
                        )?;
                        if record_hidraft && row_off == 0 && sub <= MAX_VERIFY_GLM53 {
                            k.launch(
                                "glm53_hidraft_record_page_scores",
                                (sub as u32, sc.hd_page_stride.div_ceil(8).max(1) as u32, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&sc.idx_scores))
                                    .v(sub_kvl_ptr)
                                    .v(dp(&sc.hd_stage_scores))
                                    .v(sub as i32)
                                    .v(sc.score_stride as i32)
                                    .v(sc.hd_page_stride as i32)
                                    .v(4i32),
                            )?;
                        }
                    }
                    (dst_idx, dst_cnt)
                } else {
                    let idx_k_ptr = dp(mc.idx_k_cache.as_ref().expect("full_indexer idx_k_cache"));
                    let cand_upper = sub_max_kv.max(1);
                    if m > MAX_VERIFY_GLM53 {
                        let mut off = 0usize;
                        while off < sub {
                            let isub = (sub - off).min(IDX_SUB_MAX);
                            let grow = row_off + off;
                            k.launch(
                                "glm53_dsa_idx_score_tc",
                                (((cand_upper + 31) / 32) as u32, ((isub + 15) / 16) as u32, 1),
                                (128, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&sc.idx_q) + (grow * 32 * 128 * 2) as u64)
                                    .v(dp(&sc.idx_hw_f32) + (grow * 32 * 4) as u64)
                                    .v(idx_k_ptr)
                                    .v(sub_kvl_ptr + (off * 4) as u64)
                                    .v(dp(&sc.idx_scores))
                                    .v(isub as i32)
                                    .v(sc.score_stride as i32)
                                    .v(1i32),
                            )?;
                            k.launch(
                                "glm53_dsa_select_topk_tokens",
                                (isub as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&sc.idx_scores))
                                    .v(sub_kvl_ptr + (off * 4) as u64)
                                    .v(dp(&sc.sel_indices) + (off * SEL_STRIDE * 4) as u64)
                                    .v(dp(&sc.sel_counts) + (off * 4) as u64)
                                    .v(isub as i32)
                                    .v(sc.score_stride as i32)
                                    .v(SEL_STRIDE as i32)
                                    .v(cfg.index_topk as i32),
                            )?;
                            off += isub;
                        }
                    } else {
                        let score_gx = if capturing { 128u32 } else { ((cand_upper + 31) / 32).clamp(1, 128) as u32 };
                        k.launch(
                            "glm53_dsa_idx_score_tc",
                            (score_gx, ((sub + 15) / 16) as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&sc.idx_q) + (row_off * 32 * 128 * 2) as u64)
                                .v(dp(&sc.idx_hw_f32) + (row_off * 32 * 4) as u64)
                                .v(idx_k_ptr)
                                .v(sub_kvl_ptr)
                                .v(dp(&sc.idx_scores))
                                .v(sub as i32)
                                .v(sc.score_stride as i32)
                                .v(1i32),
                        )?;
                        if tree_mode {
                            k.launch(
                                "glm53_dsa_select_topk_tokens_tree",
                                (sub as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&sc.idx_scores))
                                    .v(dp(&sc.tree_anc_masks_dev))
                                    .v(cpos_ptr)
                                    .v(dp(&sc.sel_indices))
                                    .v(dp(&sc.sel_counts))
                                    .v(sub as i32)
                                    .v(sc.score_stride as i32)
                                    .v(SEL_STRIDE as i32)
                                    .v(cfg.index_topk as i32),
                            )?;
                        } else {
                            self.launch_dsa_select_topk(
                                sc,
                                sub_kvl_ptr,
                                dp(&sc.sel_indices),
                                dp(&sc.sel_counts),
                                sub,
                                cand_upper,
                                1,
                                cfg.index_topk,
                            )?;
                        }
                        if record_hidraft && row_off == 0 && sub <= MAX_VERIFY_GLM53 {
                            k.launch(
                                "glm53_hidraft_record_page_scores",
                                (sub as u32, sc.hd_page_stride.div_ceil(8).max(1) as u32, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&sc.idx_scores))
                                    .v(sub_kvl_ptr)
                                    .v(dp(&sc.hd_stage_scores))
                                    .v(sub as i32)
                                    .v(sc.score_stride as i32)
                                    .v(sc.hd_page_stride as i32)
                                    .v(1i32),
                            )?;
                        }
                    }
                    (dp(&sc.sel_indices), dp(&sc.sel_counts))
                }
            } else {
                (dp(&sc.sel_indices), dp(&sc.sel_counts))
            };

            let q_full_sub = dp(&sc.q_full) + (row_off * nh_loc * 256 * 2) as u64;
            let v_out_sub = dp(&sc.mla_v_out) + (row_off * nh_loc * 256 * 2) as u64;

            if m > MAX_VERIFY_GLM53 && !mw.has_rope && !mc.is_nvfp4() {
                // Sieve union-only BF12/BF16 -> E4M3 materialization for this sub-chunk (0-ULP identical).
                let attn_sel_idx_ptr = if use_sieve_union {
                    let epoch = if sieve_direct {
                        direct_layer_epoch
                    } else {
                        let mut ep = sc.mla_union_epoch.fetch_add(1, std::sync::atomic::Ordering::Relaxed).wrapping_add(1);
                        if ep == 0 {
                            k.memset_zero(dp(&sc.mla_union_gen), sc.mla_union_gen.len() * 4)?;
                            ep = sc.mla_union_epoch.fetch_add(1, std::sync::atomic::Ordering::Relaxed).wrapping_add(1);
                        }
                        ep
                    };
                    k.memset_zero(dp(&sc.mla_union_cnt), 4)?;
                    k.launch(
                        "glm53_mla_union_collect",
                        (sub as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(sel_idx_ptr)
                            .v(sel_cnt_ptr)
                            .v(dp(&sc.mla_union_gen))
                            .v(dp(&sc.mla_union_cid))
                            .v(dp(&sc.mla_union_slots))
                            .v(dp(&sc.mla_union_cnt))
                            .v(sub as i32)
                            .v(SEL_STRIDE as i32)
                            .v(max_kv_len as i32)
                            .v(union_cap as i32)
                            .v(epoch),
                    )?;
                    let union_upper = max_kv_len.min(sub.saturating_mul(SEL_STRIDE)).min(union_cap);
                    let conv_gx = ((union_upper + 7) / 8).clamp(1, 192) as u32;
                    k.launch(
                        "glm53_mla_kv_to_e4m3_union",
                        (conv_gx, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(mc.kv_bf16_ptr())
                            .v(mc.kv_bf12_ptr())
                            .v(dp(&sc.mla_union_slots))
                            .v(dp(&sc.mla_union_cnt))
                            .v(dp(&sc.mla_kv_e4m3))
                            .v(dp(&sc.mla_kv_sc))
                            .v(union_cap as i32)
                            .v(if sieve_compact { 1i32 } else { 0i32 }),
                    )?;
                    if sieve_compact {
                        k.launch(
                            "glm53_mla_union_remap",
                            (sub as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(sel_idx_ptr)
                                .v(sel_cnt_ptr)
                                .v(dp(&sc.mla_union_cid))
                                .v(dp(&sc.mla_sel_remapped))
                                .v(sub as i32)
                                .v(SEL_STRIDE as i32)
                                .v(max_kv_len as i32),
                        )?;
                        dp(&sc.mla_sel_remapped)
                    } else {
                        sel_idx_ptr
                    }
                } else {
                    sel_idx_ptr
                };

                // Wave 6B: Strided-Batched cuBLAS W_uk -> Single-Pass QMMA.16832 FP8 TC Direct FlashMLA ->
                // Strided-Batched cuBLAS W_uv! Eliminates 88 GB/4K of w_uk/w_uv reloads + runs 202.5 TF/s attn!
                // (`sc.q_abs` and `sc.o_lat` hold compact BF16 [sub, H_local, 512] with >2x spare capacity.)
                k.cublas_bf16_strided_batched_gemm_on(
                    k.stream,
                    q_full_sub,
                    dp(&mw.w_uk),
                    dp(&sc.q_abs),
                    sub,
                    nh_loc,
                    512,
                    256,
                    false,
                    256,
                    512,
                )?;
                k.launch(
                    "glm53_mla_sparse_attn_fp8_tc",
                    (((nh_loc + 15) / 16) as u32, sub as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.q_abs))
                        .v(mc.kv_bf16_ptr())
                        .v(mc.kv_bf12_ptr())
                        .v(kv_e4_ptr)
                        .v(kv_sc_ptr)
                        .v(attn_sel_idx_ptr)
                        .v(sel_cnt_ptr)
                        .v(dp(&sc.o_lat))
                        .v(sub as i32)
                        .v(nh_loc as i32)
                        .v(SEL_STRIDE as i32)
                        .v(scale),
                )?;
                k.cublas_bf16_strided_batched_gemm_on(
                    k.stream,
                    dp(&sc.o_lat),
                    dp(&mw.w_uv),
                    v_out_sub,
                    sub,
                    nh_loc,
                    256,
                    512,
                    true,
                    512,
                    256,
                )?;
            } else if m > MAX_VERIFY_GLM53 {
                k.launch(
                    "glm53_mla_absorb_q_tc",
                    ((nh_loc * 8) as u32, ((sub + 15) / 16) as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(q_full_sub)
                        .v(dp(&mw.w_uk))
                        .v(dp(&sc.q_abs))
                        .v(sub as i32)
                        .v(nh_loc as i32)
                        .v(cfg.qk_nope_head_dim as i32),
                )?;
                if mc.is_nvfp4() {
                    k.launch(
                        "glm53_mla_sparse_attn_tc_nvfp4",
                        (((nh_loc + 15) / 16) as u32, sub as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.q_abs))
                            .v(mc.kv_nvfp4_ptr())
                            .v(mc.kv_rope_bf16_ptr())
                            .v(sel_idx_ptr)
                            .v(sel_cnt_ptr)
                            .v(dp(&sc.o_lat))
                            .v(sub as i32)
                            .v(nh_loc as i32)
                            .v(SEL_STRIDE as i32)
                            .v(if mw.has_rope { 1i32 } else { 0i32 })
                            .v(scale),
                    )?;
                } else if mc.is_fp8() {
                    k.launch(
                        "glm53_mla_sparse_attn_tc_fp8",
                        (((nh_loc + 15) / 16) as u32, sub as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.q_abs))
                            .v(mc.kv_fp8_u32_ptr())
                            .v(mc.kv_fp8_sc_ptr())
                            .v(mc.kv_rope_bf16_ptr())
                            .v(sel_idx_ptr)
                            .v(sel_cnt_ptr)
                            .v(dp(&sc.o_lat))
                            .v(sub as i32)
                            .v(nh_loc as i32)
                            .v(SEL_STRIDE as i32)
                            .v(if mw.has_rope { 1i32 } else { 0i32 })
                            .v(scale),
                    )?;
                } else {
                    k.launch(
                        "glm53_mla_sparse_attn_tc",
                        (((nh_loc + 15) / 16) as u32, sub as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.q_abs))
                            .v(mc.kv_bf16_ptr())
                            .v(mc.kv_bf12_ptr())
                            .v(sel_idx_ptr)
                            .v(sel_cnt_ptr)
                            .v(dp(&sc.o_lat))
                            .v(sub as i32)
                            .v(nh_loc as i32)
                            .v(SEL_STRIDE as i32)
                            .v(if mw.has_rope { 1i32 } else { 0i32 })
                            .v(scale),
                    )?;
                }
                k.launch(
                    "glm53_mla_project_v_tc",
                    ((nh_loc * 4) as u32, ((sub + 15) / 16) as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.o_lat))
                        .v(dp(&mw.w_uv))
                        .v(v_out_sub)
                        .v(sub as i32)
                        .v(nh_loc as i32),
                )?;
            } else {
                // Wave 5D: Blackwell BF16 MMA Tensor-Core Split-KV FlashMLA + TC absorb_q/project_v on verify (`m >= 2`)!
                if sub >= 2 {
                    k.launch(
                        "glm53_mla_absorb_q_tc",
                        ((nh_loc * 8) as u32, ((sub + 15) / 16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(q_full_sub)
                            .v(dp(&mw.w_uk))
                            .v(dp(&sc.q_abs))
                            .v(sub as i32)
                            .v(nh_loc as i32)
                            .v(cfg.qk_nope_head_dim as i32),
                    )?;
                } else {
                    k.launch(
                        "glm53_mla_absorb_q",
                        ((nh_loc * 4) as u32, ((sub + 15) / 16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(q_full_sub)
                            .v(dp(&mw.w_uk))
                            .v(dp(&sc.q_abs))
                            .v(sub as i32)
                            .v(nh_loc as i32)
                            .v(cfg.qk_nope_head_dim as i32),
                    )?;
                }
                if mc.is_nvfp4() {
                    k.launch(
                        "glm53_mla_sparse_attn_tc_nvfp4_split",
                        (((nh_loc + 15) / 16) as u32, sub as u32, split_k as u32),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.q_abs))
                            .v(mc.kv_nvfp4_ptr())
                            .v(mc.kv_rope_bf16_ptr())
                            .v(sel_idx_ptr)
                            .v(sel_cnt_ptr)
                            .v(dp(&sc.split_o))
                            .v(dp(&sc.split_ml))
                            .v(sub as i32)
                            .v(nh_loc as i32)
                            .v(SEL_STRIDE as i32)
                            .v(split_k as i32)
                            .v(if mw.has_rope { 1i32 } else { 0i32 })
                            .v(scale),
                    )?;
                } else if mc.is_fp8() {
                    k.launch(
                        "glm53_mla_sparse_attn_tc_fp8_split",
                        (((nh_loc + 15) / 16) as u32, sub as u32, split_k as u32),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.q_abs))
                            .v(mc.kv_fp8_u32_ptr())
                            .v(mc.kv_fp8_sc_ptr())
                            .v(mc.kv_rope_bf16_ptr())
                            .v(sel_idx_ptr)
                            .v(sel_cnt_ptr)
                            .v(dp(&sc.split_o))
                            .v(dp(&sc.split_ml))
                            .v(sub as i32)
                            .v(nh_loc as i32)
                            .v(SEL_STRIDE as i32)
                            .v(split_k as i32)
                            .v(if mw.has_rope { 1i32 } else { 0i32 })
                            .v(scale),
                    )?;
                } else {
                    k.launch(
                        "glm53_mla_sparse_attn_tc_split",
                        (((nh_loc + 15) / 16) as u32, sub as u32, split_k as u32),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.q_abs))
                            .v(mc.kv_bf16_ptr())
                            .v(mc.kv_bf12_ptr())
                            .v(sel_idx_ptr)
                            .v(sel_cnt_ptr)
                            .v(dp(&sc.split_o))
                            .v(dp(&sc.split_ml))
                            .v(sub as i32)
                            .v(nh_loc as i32)
                            .v(SEL_STRIDE as i32)
                            .v(split_k as i32)
                            .v(if mw.has_rope { 1i32 } else { 0i32 })
                            .v(scale),
                    )?;
                }
                k.launch(
                    "glm53_mla_sparse_attn_reduce",
                    (nh_loc as u32, sub as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.split_o))
                        .v(dp(&sc.split_ml))
                        .v(dp(&sc.o_lat))
                        .v(sub as i32)
                        .v(nh_loc as i32)
                        .v(split_k as i32),
                )?;
                if sub >= 2 {
                    k.launch(
                        "glm53_mla_project_v_tc",
                        ((nh_loc * 4) as u32, ((sub + 15) / 16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.o_lat))
                            .v(dp(&mw.w_uv))
                            .v(v_out_sub)
                            .v(sub as i32)
                            .v(nh_loc as i32),
                    )?;
                } else {
                    k.launch(
                        "glm53_mla_project_v",
                        ((nh_loc * 64) as u32, ((sub + 7) / 8) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.o_lat))
                            .v(dp(&mw.w_uv))
                            .v(v_out_sub)
                            .v(sub as i32)
                            .v(nh_loc as i32),
                    )?;
                }
            }
            row_off += sub;
        }

        // 5. Hoisted O_proj (ONCE across all `m` rows -> 4x fewer BF12 sweeps on TP=1!)
        k.linear_forward(&mw.o_proj, dp(&sc.mla_v_out), y_out_ptr, dp(&sc.a_h128), dp(&sc.c_raw), m, "glm53_mla_o")?;
        self.reduce_bf16_maybe_sp(y_out_ptr, sc, m, h, 0, l2_pf, sp_blocks)
    }

    fn run_dense_mlp(
        &self,
        dw: &DenseMlpWeights,
        x_in_ptr: u64,
        y_out_ptr: u64,
        sc: &Glm53Scratch,
        m: usize,
        on_stream: sys::CUstream,
    ) -> Result<()> {
        let inter = dw.gate_proj.n_out();
        let sub_cap = (sc.dense_gate.len() / inter.max(1)).max(1);
        if m > sub_cap {
            let h_in = dw.gate_proj.k_in();
            let h_out = dw.down_proj.n_out();
            let mut off = 0usize;
            while off < m {
                let sub = (m - off).min(sub_cap);
                self.run_dense_mlp(
                    dw,
                    x_in_ptr + (off * h_in * 2) as u64,
                    y_out_ptr + (off * h_out * 2) as u64,
                    sc,
                    sub,
                    on_stream,
                )?;
                off += sub;
            }
            return Ok(());
        }
        let k = self.kernels;
        let (a_ptr, c_ptr) = if on_stream == k.aux_stream {
            (dp(&sc.aux_a_h128), dp(&sc.aux_c_raw))
        } else {
            (dp(&sc.a_h128), dp(&sc.c_raw))
        };
        k.linear_pair2_on(
            on_stream,
            &dw.gate_proj,
            dp(&sc.dense_gate),
            &dw.up_proj,
            dp(&sc.dense_up),
            x_in_ptr,
            a_ptr,
            c_ptr,
            m,
            "glm53_mlp_gate",
            "glm53_mlp_up",
        )?;
        let tot = m * inter;
        k.launch_on(
            on_stream,
            "glm53_swiglu_bf16",
            (((tot + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.dense_gate))
                .v(dp(&sc.dense_up))
                .v(dp(&sc.dense_swi))
                .v(tot as i32)
                .v(self.weights.cfg.swiglu_limit),
        )?;
        k.linear_forward_on(on_stream, &dw.down_proj, dp(&sc.dense_swi), y_out_ptr, a_ptr, c_ptr, m, "glm53_mlp_down")
    }

    /// Pre-attention async lookahead prefetch for tiered MoE (`moe_tier.lookahead_enabled()`):
    /// predicts layer `l`'s active experts from the pre-attention residual (`post_attn_norm` +
    /// `router_gate` + `glm53_moe_router_topk`) into `sc.block_out` (dead until attention writes
    /// it), letting host/NVMe prefetch overlap cleanly with KDA/MLA attention inside CUDA graphs!
    fn maybe_launch_tier_lookahead(
        &self,
        lw: &LayerWeights,
        sc: &Glm53Scratch,
        x_resid_ptr: u64,
        m: usize,
    ) -> Result<()> {
        if m == 0 || m > MAX_VERIFY_GLM53 {
            return Ok(());
        }
        let LayerMlpWeights::Moe(mw) = &lw.mlp else {
            return Ok(());
        };
        let MoeExperts::Tfq5 {
            tier_layer: Some(tier_pos),
            e0,
            e1,
            ..
        } = &mw.bank
        else {
            return Ok(());
        };
        let Some(mgr) = self.weights.moe_tier.as_ref() else {
            return Ok(());
        };
        if !mgr.uses_doorbell() || !mgr.lookahead_enabled() {
            return Ok(());
        }
        let e_local = (*e1 - *e0).max(0) as u32;
        if e_local == 0 {
            return Ok(());
        }
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let h = cfg.hidden_size;
        let topk = cfg.num_experts_per_tok;
        k.launch(
            "glm53_rmsnorm_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(x_resid_ptr)
                .v(dp(&lw.post_attn_norm))
                .v(dp(&sc.block_out))
                .v(m as i32)
                .v(h as i32)
                .v(cfg.rms_norm_eps),
        )?;
        k.linear_forward(
            &mw.router_gate,
            dp(&sc.block_out),
            dp(&sc.router_logits),
            dp(&sc.a_h128),
            dp(&sc.c_raw),
            m,
            "glm53_lookahead_router",
        )?;
        k.launch(
            "glm53_moe_router_topk",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.router_logits))
                .v(dp(&mw.router_bias))
                .v(0u64)
                .v(dp(&sc.topk_ids))
                .v(dp(&sc.topk_w))
                .v(m as i32)
                .v(cfg.n_routed_experts as i32)
                .v(topk as i32)
                .v(cfg.routed_scaling_factor),
        )?;
        k.launch(
            "glm53_tfq5_tier_prefetch",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(mgr.doorbell_dev_ptr())
                .v(dp(&sc.topk_ids))
                .v((m * topk) as i32)
                .v(*tier_pos as u32)
                .v(*e0 as i32)
                .v(e_local),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_mlp(
        &self,
        mw: &MoeMlpWeights,
        x_in_ptr: u64,
        y_out_ptr: u64,
        sc: &Glm53Scratch,
        m: usize,
        defer_shared_add: bool,
        l2_pf: Option<&Glm53L2PacedArgs>,
        sp_blocks: Option<&[(usize, usize)]>,
    ) -> Result<()> {
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let shard = &self.weights.shard;
        let h = cfg.hidden_size;
        let i_moe = cfg.moe_intermediate_size;
        let topk = cfg.num_experts_per_tok;
        let total_pairs = m * topk;

        // Wave 7A-2: On TP<=2 TFQ5 decode/verify (`m <= MAX_VERIFY_GLM53`), run router FIRST while
        // `x_in` is L2-hot, then run `shared_experts` cleanly on `k.stream` before streaming routed
        // experts (`Shared-First`), eliminating aux_stream DRAM/L2 contention!
        let use_shared_first = shard.world <= 2
            && m <= MAX_VERIFY_GLM53
            && matches!(&mw.bank, MoeExperts::Tfq5 { .. })
            && shared_first_enabled();

        if !use_shared_first {
            // Overlap shared_experts on `aux_stream` with router + routed experts on `stream`!
            k.fork_aux()?;
            self.run_dense_mlp(&mw.shared, x_in_ptr, dp(&sc.shared_out), sc, m, k.aux_stream)?;
        }

        k.linear_forward(
            &mw.router_gate,
            x_in_ptr,
            dp(&sc.router_logits),
            dp(&sc.a_h128),
            dp(&sc.c_raw),
            m,
            "glm53_moe_router",
        )?;
        k.launch(
            "glm53_moe_router_topk",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.router_logits))
                .v(dp(&mw.router_bias))
                .v(0u64)
                .v(dp(&sc.topk_ids))
                .v(dp(&sc.topk_w))
                .v(m as i32)
                .v(cfg.n_routed_experts as i32)
                .v(topk as i32)
                .v(cfg.routed_scaling_factor),
        )?;

        let mut moe_dpdl_slices = 0usize;
        match &mw.bank {
            MoeExperts::Tfq5 {
                i_local,
                e0,
                e1,
                w1_w_slab,
                w1_word_offs,
                w1_rx2,
                w1_scales,
                w1_su,
                w1_sv,
                w3_w_slab,
                w3_word_offs,
                w3_rx2,
                w3_scales,
                w3_su,
                w3_sv,
                w2_w_slab,
                w2_word_offs,
                w2_rx2,
                w2_scales,
                w2_su,
                w2_sv,
                tier_layer,
            } => {
                let i_eff = *i_local;
                let e0_eff = *e0 as i32;
                let e1_eff = *e1 as i32;
                let tier_ctx = tier_layer.and_then(|tp| self.weights.moe_tier.as_ref().map(|mgr| (tp, mgr)));

                if m <= MAX_VERIFY_GLM53
                    || crate::numerics::numerics_bitwise()
                    || crate::tfq5::tfq5_prefill_mode() == crate::tfq5::Tfq5PrefillMode::Fp16
                {
                    let (w1_ptr, w3_ptr, w2_ptr) = if let Some((_, mgr)) = tier_ctx {
                        let base = mgr.l1_base_ptr();
                        (base, base, base)
                    } else {
                        (dp(w1_w_slab), dp(w3_w_slab), dp(w2_w_slab))
                    };
                    let lut16 = self.weights.tfq5_lut_fp16.as_ref().expect("tfq5_lut_fp16");
                    let strip_step = MAX_VERIFY_GLM53;
                    let mut r0 = 0usize;
                    while r0 < m {
                        let cm = (m - r0).min(strip_step);
                        let tp_c = cm * topk;
                        let max_t_c = tp_c;
                        let x_c = x_in_ptr + (r0 * h * 2) as u64;
                        let ids_c = dp(&sc.topk_ids) + (r0 * topk * 4) as u64;
                        let w_c = dp(&sc.topk_w) + (r0 * topk * 4) as u64;
                        let y_c = y_out_ptr + (r0 * h * 2) as u64;
                        let sh_c = if defer_shared_add {
                            0u64
                        } else {
                            dp(&sc.shared_out) + (r0 * h * 2) as u64
                        };
                        let sm = k.sm_count;
                        let grid_tiles_prep = max_t_c.min(if cm <= 2 { 16.min(sm) } else { sm });
                        let grid_tiles_w13 = max_t_c.min(if cm <= 2 {
                            16.min(sm)
                        } else if cm <= 8 {
                            sm
                        } else {
                            sm * 2
                        });
                        let grid_tiles_swi = max_t_c.min(if cm <= 2 { 16.min(sm) } else { sm * 2 });
                        let grid_tiles_w2 = max_t_c.min(if cm <= 2 {
                            8.min(sm)
                        } else if cm <= 8 {
                            16.min(sm)
                        } else {
                            sm
                        });

                        k.launch(
                            "glm53_tfq5_moe_plan_dec",
                            (1, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(ids_c)
                                .v(dp(&sc.moe_sorted_pairs))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(tp_c as i32)
                                .v(e0_eff)
                                .v(e1_eff)
                                .v(max_t_c as i32),
                        )?;
                        if let Some((tier_pos, mgr)) = tier_ctx {
                            if mgr.uses_doorbell() {
                                k.launch(
                                    "glm53_tfq5_tier_doorbell",
                                    (1, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    KArgs::new()
                                        .v(mgr.doorbell_dev_ptr())
                                        .v(dp(&sc.moe_tile_loc))
                                        .v(dp(&sc.moe_ntiles))
                                        .v(dp(w1_word_offs))
                                        .v(dp(w3_word_offs))
                                        .v(dp(w2_word_offs))
                                        .v(tier_pos as u32)
                                        .v((*e1 - *e0) as u32),
                                )?;
                                mgr.drain_if_eager(k.stream)?;
                            }
                            mgr.launch_paged_observe_on_stream(
                                k.stream,
                                tier_pos,
                                *e1 - *e0,
                                dp(&sc.moe_tile_loc),
                                dp(&sc.moe_ntiles),
                                dp(w3_word_offs),
                            )?;
                        }
                        if use_shared_first && r0 == 0 {
                            self.run_dense_mlp(&mw.shared, x_in_ptr, dp(&sc.shared_out), sc, m, k.stream)?;
                        }
                        k.launch(
                            "glm53_tfq5_moe_prep_w13",
                            ((h / 128) as u32, grid_tiles_prep as u32, 2),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(x_c)
                                .v(dp(w1_su))
                                .v(dp(w3_su))
                                .v(dp(&sc.moe_sorted_pairs))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(dp(&sc.moe_a1))
                                .v(dp(&sc.moe_a3))
                                .v(dp(&sc.moe_in_sc1))
                                .v(dp(&sc.moe_in_sc3))
                                .v(topk as i32)
                                .v(h as i32),
                        )?;
                        k.launch(
                            "glm53_tfq5_moe_w13_grouped",
                            ((i_eff / 128) as u32, grid_tiles_w13 as u32, 2),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(w1_ptr)
                                .v(dp(w1_word_offs))
                                .v(dp(w1_rx2))
                                .v(dp(w1_scales))
                                .v(w3_ptr)
                                .v(dp(w3_word_offs))
                                .v(dp(w3_rx2))
                                .v(dp(w3_scales))
                                .v(dp(lut16))
                                .v(dp(&sc.moe_sorted_pairs))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(dp(&sc.moe_a1))
                                .v(dp(&sc.moe_in_sc1))
                                .v(dp(&sc.moe_a3))
                                .v(dp(&sc.moe_in_sc3))
                                .v(dp(&sc.moe_g_raw))
                                .v(dp(&sc.moe_u_raw))
                                .v(i_eff as i32)
                                .v(h as i32),
                        )?;
                        k.launch(
                            "glm53_tfq5_moe_swiglu_prep_w2",
                            ((i_eff / 128) as u32, grid_tiles_swi as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&sc.moe_g_raw))
                                .v(dp(&sc.moe_u_raw))
                                .v(dp(w1_sv))
                                .v(dp(w3_sv))
                                .v(dp(w2_su))
                                .v(dp(&sc.moe_sorted_pairs))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(dp(&sc.moe_mid_h128))
                                .v(dp(&sc.moe_mid_sc))
                                .v(i_eff as i32)
                                .v(cfg.swiglu_limit),
                        )?;
                        k.launch(
                            "glm53_tfq5_moe_w2_grouped",
                            ((h / 128) as u32, grid_tiles_w2 as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(w2_ptr)
                                .v(dp(w2_word_offs))
                                .v(dp(w2_rx2))
                                .v(dp(w2_scales))
                                .v(dp(lut16))
                                .v(dp(&sc.moe_sorted_pairs))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(dp(&sc.moe_mid_h128))
                                .v(dp(&sc.moe_mid_sc))
                                .v(dp(&sc.moe_w2_raw))
                                .v(h as i32)
                                .v(i_eff as i32),
                        )?;
                        if !use_shared_first && r0 == 0 {
                            k.join_aux()?;
                        }
                        let cand_slices = cm * (h / 128);
                        if let Some(dpdl_rdy) = if r0 + cm == m && m <= MAX_VERIFY_GLM53 && !defer_shared_add {
                            self.xport.dpdl_rdy_for_bf16(m * h, cand_slices)
                        } else {
                            None
                        } {
                            k.launch(
                                "glm53_tfq5_moe_post_reduce_bf16_dpdl",
                                ((h / 128) as u32, cm as u32, 1),
                                (32, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&sc.moe_w2_raw))
                                    .v(ids_c)
                                    .v(w_c)
                                    .v(dp(w2_sv))
                                    .v(sh_c)
                                    .v(y_c)
                                    .v(dpdl_rdy)
                                    .v(cm as i32)
                                    .v(topk as i32)
                                    .v(h as i32)
                                    .v(e0_eff)
                                    .v(e1_eff),
                            )?;
                            moe_dpdl_slices = cand_slices;
                        } else {
                            k.launch(
                                "glm53_tfq5_moe_post_reduce_bf16",
                                ((h / 128) as u32, cm as u32, 1),
                                (32, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&sc.moe_w2_raw))
                                    .v(ids_c)
                                    .v(w_c)
                                    .v(dp(w2_sv))
                                    .v(sh_c)
                                    .v(y_c)
                                    .v(cm as i32)
                                    .v(topk as i32)
                                    .v(h as i32)
                                    .v(e0_eff)
                                    .v(e1_eff),
                            )?;
                        }
                        r0 += cm;
                    }
                } else {
                    let prefill_grant = match tier_ctx {
                        Some((tier_pos, mgr)) => Some((mgr, mgr.acquire_prefill_layer(tier_pos, k.stream)?)),
                        None => None,
                    };
                    let (pf_w1, pf_w1_offs, pf_w3, pf_w3_offs, pf_w2, pf_w2_offs) = match &prefill_grant {
                        Some((_, g)) => (
                            g.weights_base_ptr,
                            g.gt_word_offs_ptr,
                            g.weights_base_ptr,
                            g.up_word_offs_ptr,
                            g.weights_base_ptr,
                            g.dn_word_offs_ptr,
                        ),
                        None => (
                            dp(w1_w_slab),
                            dp(w1_word_offs),
                            dp(w3_w_slab),
                            dp(w3_word_offs),
                            dp(w2_w_slab),
                            dp(w2_word_offs),
                        ),
                    };
                if crate::tfq5::tfq5_prefill_mode() == crate::tfq5::Tfq5PrefillMode::Fp4
                    && self.weights.tfq5_lut_e2m1.is_some()
                {
                    // TFQ6-E2M1 native SM121a `mxf4nvf4` (`m16n8k64`) wide MoE prefill (`--tfq5-prefill fp4`):
                    // 2x TC rate vs FP8, 45.5% lower activation DRAM traffic, zero extra scratch VRAM
                    // (`sf4` packed in the unused upper half of `moe_a1`/`moe_a3`/`moe_mid_h128`, 64-B aligned).
                    let lut4 = self.weights.tfq5_lut_e2m1.as_ref().expect("tfq5_lut_e2m1");
                    let inv_gain = self.weights.tfq5_lut_e2m1_inv_gain;
                    let n_loc = (*e1 - *e0).max(1);
                    let max_t64 = total_pairs.min(n_loc + total_pairs / 64 + 1);
                    let a1_ptr = dp(&sc.moe_a1);
                    let a3_ptr = dp(&sc.moe_a3);
                    let mid_ptr = dp(&sc.moe_mid_h128);
                    let sf1_ptr = a1_ptr + (total_pairs * (h / 2)) as u64;
                    let sf3_ptr = a3_ptr + (total_pairs * (h / 2)) as u64;
                    let mid_sf_ptr = mid_ptr + (total_pairs * (i_eff / 2)) as u64;
                    k.launch(
                        "glm53_tfq5_moe_plan_w64_wt",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.topk_ids))
                            .v(dp(&sc.topk_w))
                            .v(dp(&sc.moe_sorted_tok))
                            .v(dp(&sc.moe_sorted_wt))
                            .v(dp(&sc.moe_tile_loc))
                            .v(dp(&sc.moe_tile_start))
                            .v(dp(&sc.moe_tile_len))
                            .v(dp(&sc.moe_ntiles))
                            .v(total_pairs as i32)
                            .v(topk as i32)
                            .v(e0_eff)
                            .v(e1_eff)
                            .v(max_t64 as i32),
                    )?;
                    k.launch(
                        "glm53_tfq5_moe_prep_w13_fp4_wt",
                        (max_t64 as u32, (h / 128) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(x_in_ptr)
                            .v(dp(w1_su))
                            .v(dp(w3_su))
                            .v(dp(&sc.moe_sorted_tok))
                            .v(dp(&sc.moe_tile_loc))
                            .v(dp(&sc.moe_tile_start))
                            .v(dp(&sc.moe_tile_len))
                            .v(dp(&sc.moe_ntiles))
                            .v(a1_ptr)
                            .v(a3_ptr)
                            .v(dp(&sc.moe_in_sc1))
                            .v(dp(&sc.moe_in_sc3))
                            .v(sf1_ptr)
                            .v(sf3_ptr)
                            .v(h as i32),
                    )?;
                    k.launch(
                        "glm53_tfq5_moe_gu_swiglu_wide_fp4",
                        ((i_eff / 128) as u32, max_t64 as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(pf_w1)
                            .v(pf_w1_offs)
                            .v(dp(w1_rx2))
                            .v(dp(w1_scales))
                            .v(dp(w1_sv))
                            .v(pf_w3)
                            .v(pf_w3_offs)
                            .v(dp(w3_rx2))
                            .v(dp(w3_scales))
                            .v(dp(w3_sv))
                            .v(dp(w2_su))
                            .v(dp(lut4))
                            .v(a1_ptr)
                            .v(dp(&sc.moe_in_sc1))
                            .v(sf1_ptr)
                            .v(a3_ptr)
                            .v(dp(&sc.moe_in_sc3))
                            .v(sf3_ptr)
                            .v(dp(&sc.moe_tile_loc))
                            .v(dp(&sc.moe_tile_start))
                            .v(dp(&sc.moe_tile_len))
                            .v(dp(&sc.moe_ntiles))
                            .v(mid_ptr)
                            .v(dp(&sc.moe_mid_sc))
                            .v(mid_sf_ptr)
                            .v(i_eff as i32)
                            .v(h as i32)
                            .v(cfg.swiglu_limit)
                            .v(inv_gain),
                    )?;
                    k.memset_zero(y_out_ptr, m * h * 2)?;
                    let nbc_dn = i_eff / 128;
                    if nbc_dn <= 6 {
                        let br_step = 4usize;
                        let nbr_dn = h / 128;
                        let smem_dn = (10_752 + nbc_dn * 5_632) as u32;
                        k.launch(
                            "glm53_tfq5_moe_down_wide_fp4_bf16_m",
                            (nbr_dn.div_ceil(br_step) as u32, max_t64 as u32, 1),
                            (256, 1, 1),
                            smem_dn,
                            KArgs::new()
                                .v(pf_w2)
                                .v(pf_w2_offs)
                                .v(dp(w2_rx2))
                                .v(dp(w2_scales))
                                .v(dp(w2_sv))
                                .v(dp(lut4))
                                .v(mid_ptr)
                                .v(dp(&sc.moe_mid_sc))
                                .v(mid_sf_ptr)
                                .v(dp(&sc.moe_sorted_tok))
                                .v(dp(&sc.moe_sorted_wt))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(y_out_ptr)
                                .v(h as i32)
                                .v(i_eff as i32)
                                .v(br_step as i32)
                                .v(inv_gain),
                        )?;
                    } else {
                        k.launch(
                            "glm53_tfq5_moe_down_wide_fp4_bf16",
                            ((h / 128) as u32, max_t64 as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(pf_w2)
                                .v(pf_w2_offs)
                                .v(dp(w2_rx2))
                                .v(dp(w2_scales))
                                .v(dp(w2_sv))
                                .v(dp(lut4))
                                .v(mid_ptr)
                                .v(dp(&sc.moe_mid_sc))
                                .v(mid_sf_ptr)
                                .v(dp(&sc.moe_sorted_tok))
                                .v(dp(&sc.moe_sorted_wt))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(y_out_ptr)
                                .v(h as i32)
                                .v(i_eff as i32)
                                .v(inv_gain),
                        )?;
                    }
                    k.join_aux()?;
                    if !defer_shared_add {
                        k.launch(
                            "glm53_bf16_add_inplace",
                            (((m * h + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(y_out_ptr)
                                .v(dp(&sc.shared_out))
                                .v((m * h) as i32),
                        )?;
                    }
                } else if m >= 1024
                    && (i_eff / 128) > 4
                    && crate::opts::lookup("glm53-moe-w128")
                        .and_then(crate::opts::get)
                        .map_or(false, |v| crate::opts::is_on_value(&v))
                {
                    // Wave 6C: 512-thread (full 512t/SM occupancy, <= 128 regs, 0 spills!) BM=128 Cooperative-Decode
                    // MoE prefill -> 2x fewer weight DRAM reads AND 2x fewer trellis LUT decodes at 4K chunks!
                    let lut8 = self.weights.tfq5_lut_e4m3.as_ref().expect("tfq5_lut_e4m3");
                    let n_loc = (*e1 - *e0).max(1);
                    let max_t128 = total_pairs.min(n_loc + total_pairs / 128 + 1);
                    k.launch(
                        "glm53_tfq5_moe_plan_w128_wt",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.topk_ids))
                            .v(dp(&sc.topk_w))
                            .v(dp(&sc.moe_sorted_tok))
                            .v(dp(&sc.moe_sorted_wt))
                            .v(dp(&sc.moe_tile_loc))
                            .v(dp(&sc.moe_tile_start))
                            .v(dp(&sc.moe_tile_len))
                            .v(dp(&sc.moe_ntiles))
                            .v(total_pairs as i32)
                            .v(topk as i32)
                            .v(e0_eff)
                            .v(e1_eff)
                            .v(max_t128 as i32),
                    )?;
                    k.launch(
                        "glm53_tfq5_moe_prep_w13_fp8_wt128",
                        (max_t128 as u32, (h / 128) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(x_in_ptr)
                            .v(dp(w1_su))
                            .v(dp(w3_su))
                            .v(dp(&sc.moe_sorted_tok))
                            .v(dp(&sc.moe_tile_loc))
                            .v(dp(&sc.moe_tile_start))
                            .v(dp(&sc.moe_tile_len))
                            .v(dp(&sc.moe_ntiles))
                            .v(dp(&sc.moe_a1))
                            .v(dp(&sc.moe_a3))
                            .v(dp(&sc.moe_in_sc1))
                            .v(dp(&sc.moe_in_sc3))
                            .v(h as i32),
                    )?;
                    k.launch(
                        "glm53_tfq5_moe_gu_swiglu_wide128_fp8",
                        ((i_eff / 128) as u32, max_t128 as u32, 1),
                        (512, 1, 1),
                        89_600,
                        KArgs::new()
                            .v(pf_w1)
                            .v(pf_w1_offs)
                            .v(dp(w1_rx2))
                            .v(dp(w1_scales))
                            .v(dp(w1_sv))
                            .v(pf_w3)
                            .v(pf_w3_offs)
                            .v(dp(w3_rx2))
                            .v(dp(w3_scales))
                            .v(dp(w3_sv))
                            .v(dp(w2_su))
                            .v(dp(lut8))
                            .v(dp(&sc.moe_a1))
                            .v(dp(&sc.moe_in_sc1))
                            .v(dp(&sc.moe_a3))
                            .v(dp(&sc.moe_in_sc3))
                            .v(dp(&sc.moe_tile_loc))
                            .v(dp(&sc.moe_tile_start))
                            .v(dp(&sc.moe_tile_len))
                            .v(dp(&sc.moe_ntiles))
                            .v(dp(&sc.moe_mid_h128))
                            .v(dp(&sc.moe_mid_sc))
                            .v(i_eff as i32)
                            .v(h as i32)
                            .v(cfg.swiglu_limit),
                    )?;
                    k.memset_zero(y_out_ptr, m * h * 2)?;
                    k.launch(
                        "glm53_tfq5_moe_down_wide128_fp8_bf16",
                        ((h / 128) as u32, max_t128 as u32, 1),
                        (512, 1, 1),
                        56_320,
                        KArgs::new()
                            .v(pf_w2)
                            .v(pf_w2_offs)
                            .v(dp(w2_rx2))
                            .v(dp(w2_scales))
                            .v(dp(w2_sv))
                            .v(dp(lut8))
                            .v(dp(&sc.moe_mid_h128))
                            .v(dp(&sc.moe_mid_sc))
                            .v(dp(&sc.moe_sorted_tok))
                            .v(dp(&sc.moe_sorted_wt))
                            .v(dp(&sc.moe_tile_loc))
                            .v(dp(&sc.moe_tile_start))
                            .v(dp(&sc.moe_tile_len))
                            .v(dp(&sc.moe_ntiles))
                            .v(y_out_ptr)
                            .v(h as i32)
                            .v(i_eff as i32),
                    )?;
                    k.join_aux()?;
                    if !defer_shared_add {
                        k.launch(
                            "glm53_bf16_add_inplace",
                            (((m * h + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(y_out_ptr)
                                .v(dp(&sc.shared_out))
                                .v((m * h) as i32),
                        )?;
                    }
                } else {
                    // Wave 5A + 6C: 2-CTA/SM (`128` regs) Zipf-specialized (`NMS in {2,4}`) + L2-reusing
                    // trellis loads, double-buffered `cp.async`, zero intermediate `g_raw/u_raw/w2_raw`!
                    let lut8 = self.weights.tfq5_lut_e4m3.as_ref().expect("tfq5_lut_e4m3");
                    let n_loc = (*e1 - *e0).max(1);
                    let max_t64 = total_pairs.min(n_loc + total_pairs / 64 + 1);
                    k.launch(
                        "glm53_tfq5_moe_plan_w64_wt",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.topk_ids))
                            .v(dp(&sc.topk_w))
                            .v(dp(&sc.moe_sorted_tok))
                            .v(dp(&sc.moe_sorted_wt))
                            .v(dp(&sc.moe_tile_loc))
                            .v(dp(&sc.moe_tile_start))
                            .v(dp(&sc.moe_tile_len))
                            .v(dp(&sc.moe_ntiles))
                            .v(total_pairs as i32)
                            .v(topk as i32)
                            .v(e0_eff)
                            .v(e1_eff)
                            .v(max_t64 as i32),
                    )?;
                    k.launch(
                        "glm53_tfq5_moe_prep_w13_fp8_wt",
                        (max_t64 as u32, (h / 128) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(x_in_ptr)
                            .v(dp(w1_su))
                            .v(dp(w3_su))
                            .v(dp(&sc.moe_sorted_tok))
                            .v(dp(&sc.moe_tile_loc))
                            .v(dp(&sc.moe_tile_start))
                            .v(dp(&sc.moe_tile_len))
                            .v(dp(&sc.moe_ntiles))
                            .v(dp(&sc.moe_a1))
                            .v(dp(&sc.moe_a3))
                            .v(dp(&sc.moe_in_sc1))
                            .v(dp(&sc.moe_in_sc3))
                            .v(h as i32),
                    )?;
                    k.launch(
                        "glm53_tfq5_moe_gu_swiglu_wide_fp8",
                        ((i_eff / 128) as u32, max_t64 as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(pf_w1)
                            .v(pf_w1_offs)
                            .v(dp(w1_rx2))
                            .v(dp(w1_scales))
                            .v(dp(w1_sv))
                            .v(pf_w3)
                            .v(pf_w3_offs)
                            .v(dp(w3_rx2))
                            .v(dp(w3_scales))
                            .v(dp(w3_sv))
                            .v(dp(w2_su))
                            .v(dp(lut8))
                            .v(dp(&sc.moe_a1))
                            .v(dp(&sc.moe_in_sc1))
                            .v(dp(&sc.moe_a3))
                            .v(dp(&sc.moe_in_sc3))
                            .v(dp(&sc.moe_tile_loc))
                            .v(dp(&sc.moe_tile_start))
                            .v(dp(&sc.moe_tile_len))
                            .v(dp(&sc.moe_ntiles))
                            .v(dp(&sc.moe_mid_h128))
                            .v(dp(&sc.moe_mid_sc))
                            .v(i_eff as i32)
                            .v(h as i32)
                            .v(cfg.swiglu_limit),
                    )?;
                    k.memset_zero(y_out_ptr, m * h * 2)?;
                    let nbc_dn = i_eff / 128;
                    if nbc_dn <= 4 {
                        let br_step = 4usize;
                        let nbr_dn = h / 128;
                        let smem_dn = (10_752 + nbc_dn * 9_472) as u32;
                        k.launch(
                            "glm53_tfq5_moe_down_wide_fp8_bf16_m",
                            (nbr_dn.div_ceil(br_step) as u32, max_t64 as u32, 1),
                            (256, 1, 1),
                            smem_dn,
                            KArgs::new()
                                .v(pf_w2)
                                .v(pf_w2_offs)
                                .v(dp(w2_rx2))
                                .v(dp(w2_scales))
                                .v(dp(w2_sv))
                                .v(dp(lut8))
                                .v(dp(&sc.moe_mid_h128))
                                .v(dp(&sc.moe_mid_sc))
                                .v(dp(&sc.moe_sorted_tok))
                                .v(dp(&sc.moe_sorted_wt))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(y_out_ptr)
                                .v(h as i32)
                                .v(i_eff as i32)
                                .v(br_step as i32),
                        )?;
                    } else {
                        k.launch(
                            "glm53_tfq5_moe_down_wide_fp8_bf16",
                            ((h / 128) as u32, max_t64 as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(pf_w2)
                                .v(pf_w2_offs)
                                .v(dp(w2_rx2))
                                .v(dp(w2_scales))
                                .v(dp(w2_sv))
                                .v(dp(lut8))
                                .v(dp(&sc.moe_mid_h128))
                                .v(dp(&sc.moe_mid_sc))
                                .v(dp(&sc.moe_sorted_tok))
                                .v(dp(&sc.moe_sorted_wt))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(y_out_ptr)
                                .v(h as i32)
                                .v(i_eff as i32),
                        )?;
                    }
                    k.join_aux()?;
                    if !defer_shared_add {
                        k.launch(
                            "glm53_bf16_add_inplace",
                            (((m * h + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(y_out_ptr)
                                .v(dp(&sc.shared_out))
                                .v((m * h) as i32),
                        )?;
                    }
                }
                    if let Some((mgr, g)) = prefill_grant {
                        mgr.release_prefill_layer(g.vram_buf_slot, k.stream)?;
                    }
                }
            }
            MoeExperts::Exl3 {
                i_local,
                e0,
                e1,
                expert_bits,
                expert_cb,
                w1_tr_ptrs,
                w3_tr_ptrs,
                w2_tr_ptrs,
                suh1_ptrs,
                suh3_ptrs,
                svh1_ptrs,
                svh3_ptrs,
                suh2_ptrs,
                svh2_ptrs,
                ..
            } => {
                let i_loc = *i_local;
                let e_lo = *e0;
                let e_hi = *e1;
                let cb = expert_cb.kernel_id();
                k.launch(
                    "glm53_exl3_moe_prep_w13",
                    ((h / 128) as u32, total_pairs as u32, 2),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(x_in_ptr)
                        .v(dp(&sc.topk_ids))
                        .v(dp(suh1_ptrs))
                        .v(dp(suh3_ptrs))
                        .v(dp(&sc.moe_a1))
                        .v(dp(&sc.moe_a3))
                        .v(m as i32)
                        .v(topk as i32)
                        .v(h as i32)
                        .v(e_lo as i32)
                        .v(e_hi as i32),
                )?;

                if m == 1 {
                    k.launch(
                        "glm53_exl3_moe_w13_proj",
                        ((i_loc / 16) as u32, total_pairs as u32, 2),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w1_tr_ptrs))
                            .v(dp(w3_tr_ptrs))
                            .v(dp(&sc.topk_ids))
                            .v(dp(&sc.moe_a1))
                            .v(dp(&sc.moe_a3))
                            .v(dp(&sc.moe_g_raw))
                            .v(dp(&sc.moe_u_raw))
                            .v(total_pairs as i32)
                            .v(i_loc as i32)
                            .v(h as i32)
                            .v(e_lo as i32)
                            .v(e_hi as i32)
                            .v(*expert_bits as i32)
                            .v(cb),
                    )?;
                    k.launch(
                        "glm53_exl3_moe_swiglu_prep_w2",
                        ((i_loc / 128) as u32, total_pairs as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.moe_g_raw))
                            .v(dp(&sc.moe_u_raw))
                            .v(dp(&sc.topk_ids))
                            .v(dp(svh1_ptrs))
                            .v(dp(svh3_ptrs))
                            .v(dp(suh2_ptrs))
                            .v(dp(&sc.moe_mid_h128))
                            .v(total_pairs as i32)
                            .v(i_loc as i32)
                            .v(e_lo as i32)
                            .v(e_hi as i32)
                            .v(cfg.swiglu_limit),
                    )?;
                    k.launch(
                        "glm53_exl3_moe_proj",
                        ((h / 16) as u32, total_pairs as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w2_tr_ptrs))
                            .v(dp(&sc.topk_ids))
                            .v(dp(&sc.moe_mid_h128))
                            .v(dp(&sc.moe_w2_raw))
                            .v(total_pairs as i32)
                            .v(h as i32)
                            .v(i_loc as i32)
                            .v(e_lo as i32)
                            .v(e_hi as i32)
                            .v(*expert_bits as i32)
                            .v(cb),
                    )?;
                } else {
                    let max_tiles = total_pairs;
                    k.launch(
                        "glm53_exl3_moe_plan",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.topk_ids))
                            .v(dp(&sc.moe_sorted_pairs))
                            .v(dp(&sc.moe_tile_loc))
                            .v(dp(&sc.moe_tile_start))
                            .v(dp(&sc.moe_tile_len))
                            .v(dp(&sc.moe_ntiles))
                            .v(total_pairs as i32)
                            .v(e_lo as i32)
                            .v(e_hi as i32)
                            .v(max_tiles as i32),
                    )?;
                    if matches!(*expert_bits, 2 | 3 | 4 | 6) && i_loc % 128 == 0 && h % 128 == 0 {
                        k.launch(
                            "glm53_exl3_moe_w13_grouped_fast",
                            ((i_loc / 128) as u32, max_tiles as u32, 2),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w1_tr_ptrs))
                                .v(dp(w3_tr_ptrs))
                                .v(dp(&sc.moe_sorted_pairs))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(dp(&sc.moe_a1))
                                .v(dp(&sc.moe_a3))
                                .v(dp(&sc.moe_g_raw))
                                .v(dp(&sc.moe_u_raw))
                                .v(i_loc as i32)
                                .v(h as i32)
                                .v(*expert_bits as i32)
                                .v(cb),
                        )?;
                    } else {
                        k.launch(
                            "glm53_exl3_moe_w13_grouped",
                            ((i_loc / 16) as u32, max_tiles as u32, 2),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w1_tr_ptrs))
                                .v(dp(w3_tr_ptrs))
                                .v(dp(&sc.moe_sorted_pairs))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(dp(&sc.moe_a1))
                                .v(dp(&sc.moe_a3))
                                .v(dp(&sc.moe_g_raw))
                                .v(dp(&sc.moe_u_raw))
                                .v(i_loc as i32)
                                .v(h as i32)
                                .v(*expert_bits as i32)
                                .v(cb),
                        )?;
                    }
                    k.launch(
                        "glm53_exl3_moe_swiglu_prep_w2",
                        ((i_loc / 128) as u32, total_pairs as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.moe_g_raw))
                            .v(dp(&sc.moe_u_raw))
                            .v(dp(&sc.topk_ids))
                            .v(dp(svh1_ptrs))
                            .v(dp(svh3_ptrs))
                            .v(dp(suh2_ptrs))
                            .v(dp(&sc.moe_mid_h128))
                            .v(total_pairs as i32)
                            .v(i_loc as i32)
                            .v(e_lo as i32)
                            .v(e_hi as i32)
                            .v(cfg.swiglu_limit),
                    )?;
                    if matches!(*expert_bits, 2 | 3 | 4 | 6) && i_loc % 128 == 0 && h % 128 == 0 {
                        k.launch(
                            "glm53_exl3_moe_w2_grouped_fast",
                            ((h / 128) as u32, max_tiles as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w2_tr_ptrs))
                                .v(dp(&sc.moe_sorted_pairs))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(dp(&sc.moe_mid_h128))
                                .v(dp(&sc.moe_w2_raw))
                                .v(h as i32)
                                .v(i_loc as i32)
                                .v(*expert_bits as i32)
                                .v(cb),
                        )?;
                    } else {
                        k.launch(
                            "glm53_exl3_moe_w2_grouped",
                            ((h / 16) as u32, max_tiles as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w2_tr_ptrs))
                                .v(dp(&sc.moe_sorted_pairs))
                                .v(dp(&sc.moe_tile_loc))
                                .v(dp(&sc.moe_tile_start))
                                .v(dp(&sc.moe_tile_len))
                                .v(dp(&sc.moe_ntiles))
                                .v(dp(&sc.moe_mid_h128))
                                .v(dp(&sc.moe_w2_raw))
                                .v(h as i32)
                                .v(i_loc as i32)
                                .v(*expert_bits as i32)
                                .v(cb),
                        )?;
                    }
                }

                k.join_aux()?;
                k.launch(
                    "glm53_exl3_moe_post_reduce_bf16",
                    ((h / 128) as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.moe_w2_raw))
                        .v(dp(&sc.topk_ids))
                        .v(dp(&sc.topk_w))
                        .v(dp(svh2_ptrs))
                        .v(dp(&sc.shared_out))
                        .v(y_out_ptr)
                        .v(m as i32)
                        .v(topk as i32)
                        .v(h as i32)
                        .v(e_lo as i32)
                        .v(e_hi as i32),
                )?;
            }
            MoeExperts::Fp8B32 {
                i_local,
                e0,
                e1,
                w1_ptrs,
                sc1_ptrs,
                w3_ptrs,
                sc3_ptrs,
                w2_ptrs,
                sc2_ptrs,
                ..
            } => {
                let i_loc = *i_local;
                let e_lo = *e0;
                let e_hi = *e1;
                let max_tiles = total_pairs;
                k.launch(
                    "glm53_exl3_moe_plan",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.topk_ids))
                        .v(dp(&sc.moe_sorted_pairs))
                        .v(dp(&sc.moe_tile_loc))
                        .v(dp(&sc.moe_tile_start))
                        .v(dp(&sc.moe_tile_len))
                        .v(dp(&sc.moe_ntiles))
                        .v(total_pairs as i32)
                        .v(e_lo as i32)
                        .v(e_hi as i32)
                        .v(max_tiles as i32),
                )?;
                let nt_w13 = (i_loc + 15) / 16;
                k.launch(
                    "glm53_fp8_b32_moe_w13_grouped",
                    (nt_w13 as u32, max_tiles as u32, 2),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w1_ptrs))
                        .v(dp(sc1_ptrs))
                        .v(dp(w3_ptrs))
                        .v(dp(sc3_ptrs))
                        .v(dp(&sc.moe_sorted_pairs))
                        .v(dp(&sc.moe_tile_loc))
                        .v(dp(&sc.moe_tile_start))
                        .v(dp(&sc.moe_tile_len))
                        .v(dp(&sc.moe_ntiles))
                        .v(x_in_ptr)
                        .v(dp(&sc.moe_g_raw))
                        .v(dp(&sc.moe_u_raw))
                        .v(topk as i32)
                        .v(i_loc as i32)
                        .v(h as i32)
                        .v(nt_w13 as i32),
                )?;
                k.launch(
                    "glm53_fp8_b32_moe_swiglu",
                    (((i_loc + 255) / 256) as u32, total_pairs as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.moe_g_raw))
                        .v(dp(&sc.moe_u_raw))
                        .v(dp(&sc.moe_mid_h128))
                        .v(total_pairs as i32)
                        .v(i_loc as i32)
                        .v(cfg.swiglu_limit),
                )?;
                let nt_w2 = (h + 15) / 16;
                k.launch(
                    "glm53_fp8_b32_moe_w2_grouped",
                    (nt_w2 as u32, max_tiles as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w2_ptrs))
                        .v(dp(sc2_ptrs))
                        .v(dp(&sc.moe_sorted_pairs))
                        .v(dp(&sc.moe_tile_loc))
                        .v(dp(&sc.moe_tile_start))
                        .v(dp(&sc.moe_tile_len))
                        .v(dp(&sc.moe_ntiles))
                        .v(dp(&sc.moe_mid_h128))
                        .v(dp(&sc.moe_w2_raw))
                        .v(h as i32)
                        .v(i_loc as i32)
                        .v(nt_w2 as i32),
                )?;
                k.join_aux()?;
                k.launch(
                    "glm53_fp8_b32_moe_post_reduce_bf16",
                    (((h + 255) / 256) as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.moe_w2_raw))
                        .v(dp(&sc.topk_ids))
                        .v(dp(&sc.topk_w))
                        .v(dp(&sc.shared_out))
                        .v(y_out_ptr)
                        .v(m as i32)
                        .v(topk as i32)
                        .v(h as i32)
                        .v(e_lo as i32)
                        .v(e_hi as i32),
                )?;
            }
        }
        // One single combined reduction across BOTH TP-sharded shared_experts AND routed experts!
        if sp_blocks.is_some() {
            self.reduce_bf16_maybe_sp(y_out_ptr, sc, m, h, 0, l2_pf, sp_blocks)
        } else {
            self.all_reduce_bf16_paced_dpdl(y_out_ptr, sc, m * h, moe_dpdl_slices, l2_pf)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_backbone(
        &self,
        state: &Glm53SequenceState,
        sc: &Glm53Scratch,
        m: usize,
        max_kv_len: usize,
        split_k: usize,
        record_snap: bool,
        tree_mode: bool,
        capturing: bool,
        taps: Option<TapRequest<'_>>,
        compute_final_norm: bool,
        final_norm_last_row_only: bool,
    ) -> Result<()> {
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let h = cfg.hidden_size;
        let use_mhc_l2_strips = cfg.mhc && m > MAX_VERIFY_GLM53 && (h & 7) == 0 && h <= 4096;
        const MHC_STRIP_M: usize = 256; // 256 rows x 32 KiB streams = 8 MiB << 24 MiB GB10 L2!
        let world = self.weights.shard.world;
        let sp_enabled = !matches!(
            crate::opts::lookup("tp-seq-parallel")
                .and_then(crate::opts::get)
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("off" | "0" | "false" | "no")
        );
        let sp_blocks_vec: Vec<(usize, usize)> = if sp_enabled
            && use_mhc_l2_strips
            && !capturing
            && world >= 2
            && m >= 64 * world
            && (world >= 3 || m % world == 0)
            && self.xport.supports_sp()
        {
            (0..world)
                .map(|r| crate::glm53::tp::shard::balanced_range(m, world, r))
                .collect()
        } else {
            Vec::new()
        };
        let sp_blocks = (!sp_blocks_vec.is_empty()).then_some(sp_blocks_vec.as_slice());
        let sp_range = if let Some(b) = sp_blocks {
            let r = self.weights.shard.rank;
            b[r].0..b[r].1
        } else {
            0..m
        };

        let last_mla_layer = cfg
            .attn_kinds
            .iter()
            .rposition(|ak| matches!(ak, crate::glm53::config::LayerAttnKind::Mla { full_indexer: true, .. }));
        let mla_layers: Vec<usize> = cfg
            .attn_kinds
            .iter()
            .enumerate()
            .filter_map(|(i, ak)| matches!(ak, crate::glm53::config::LayerAttnKind::Mla { .. }).then_some(i))
            .collect();
        let mid_mla_layer = mla_layers.get(mla_layers.len() / 2).copied();

        let pf_prof = !capturing
            && m >= 64
            && crate::opts::lookup("glm53-pf-profile")
                .and_then(crate::opts::get)
                .map_or(false, |v| crate::opts::is_on_value(&v));
        let mut t_mhc = 0.0f64;
        let mut t_kda = 0.0f64;
        let mut t_mla = 0.0f64;
        let mut t_dmlp = 0.0f64;
        let mut t_moe = 0.0f64;
        let sync_ms = |k: &Glm53Kernels, t0: std::time::Instant| -> Result<f64> {
            k.sync()?;
            Ok(t0.elapsed().as_secs_f64() * 1e3)
        };

        // Wave 6B: L2-hot 256-row strip mHC Layer-0 entry (fuses expand + row_sq + L2-hot cuBLAS + SMEM collapse!)
        if use_mhc_l2_strips {
            let t_init = if pf_prof { k.sync()?; Some(std::time::Instant::now()) } else { None };
            let l0 = &self.weights.layers[0];
            let ma = l0.mhc_attn.as_ref().expect("mhc_attn");
            let mut off = 0usize;
            while off < m {
                let sub = (m - off).min(MHC_STRIP_M);
                let h_off = (off * h * 2) as u64;
                let s_off = (off * 4 * h * 2) as u64;
                k.launch(
                    "glm53_mhc_expand_sq_bf16",
                    (sub as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.h_cur) + h_off)
                        .v(dp(&sc.streams) + s_off)
                        .v(dp(&sc.mhc_row_sq) + (off * 4) as u64)
                        .v(sub as i32)
                        .v(h as i32),
                )?;
                k.cublas_bf16_gemm_f32_out_on(
                    k.stream,
                    dp(&sc.streams) + s_off,
                    dp(&ma.fn_w),
                    dp(&sc.mhc_lin_f32) + (off * 24 * 4) as u64,
                    sub,
                    24,
                    4 * h,
                    24,
                )?;
                k.launch(
                    "glm53_mhc_pre_sinkhorn_from_lin_sq",
                    (sub as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams) + s_off)
                        .v(dp(&sc.mhc_lin_f32) + (off * 24 * 4) as u64)
                        .v(dp(&sc.mhc_row_sq) + (off * 4) as u64)
                        .v(dp(&ma.base_b))
                        .v(dp(&ma.scale_s))
                        .v(dp(&l0.input_norm))
                        .v(dp(&sc.mhc_post) + (off * 4 * 4) as u64)
                        .v(dp(&sc.mhc_comb) + (off * 16 * 4) as u64)
                        .v(dp(&sc.h_norm) + h_off)
                        .v(sub as i32)
                        .v(h as i32)
                        .v(cfg.hc_sinkhorn_iters as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps),
                )?;
                off += sub;
            }
            if let Some(t0) = t_init { t_mhc += sync_ms(k, t0)?; }
        } else if cfg.mhc {
            let tot = m * h;
            k.launch(
                "glm53_mhc_expand_bf16",
                (((tot + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.h_cur))
                    .v(dp(&sc.streams))
                    .v(m as i32)
                    .v(h as i32),
            )?;
        }

        let n_layers = self.weights.layers.len();
        for (l, lw) in self.weights.layers.iter().enumerate() {
            if l > 0 && l % crate::thermal::PASS_EVERY_LAYERS == 0 {
                crate::thermal::pace_pass(capturing, || k.sync())?;
            }
            let t_s0 = if pf_prof { k.sync()?; Some(std::time::Instant::now()) } else { None };
            if use_mhc_l2_strips {
                // Already fused into the end of layer `l - 1` (or Layer-0 init above)!
            } else if cfg.mhc {
                let ma = lw.mhc_attn.as_ref().expect("mhc_attn");
                if m > MAX_VERIFY_GLM53 {
                    k.cublas_bf16_gemm_f32_out_on(
                        k.stream,
                        dp(&sc.streams),
                        dp(&ma.fn_w),
                        dp(&sc.mhc_lin_f32),
                        m,
                        24,
                        4 * h,
                        24,
                    )?;
                } else {
                    k.launch(
                        "glm53_mhc_pre_lin_bf16",
                        (24, m.div_ceil(16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.streams))
                            .v(dp(&ma.fn_w))
                            .v(dp(&sc.mhc_lin_f32))
                            .v(m as i32)
                            .v((4 * h) as i32),
                    )?;
                }
                k.launch(
                    "glm53_mhc_pre_sinkhorn_from_lin",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&sc.mhc_lin_f32))
                        .v(dp(&ma.base_b))
                        .v(dp(&ma.scale_s))
                        .v(dp(&lw.input_norm))
                        .v(dp(&sc.mhc_post))
                        .v(dp(&sc.mhc_comb))
                        .v(dp(&sc.mhc_collapsed))
                        .v(dp(&sc.h_norm))
                        .v(m as i32)
                        .v(h as i32)
                        .v(cfg.hc_sinkhorn_iters as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps),
                )?;
            } else {
                k.launch(
                    "glm53_rmsnorm_bf16",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.h_cur))
                        .v(dp(&lw.input_norm))
                        .v(dp(&sc.h_norm))
                        .v(m as i32)
                        .v(h as i32)
                        .v(cfg.rms_norm_eps),
                )?;
            }

            let do_l2_pf = self.xport.world >= 2 && m <= MAX_VERIFY_GLM53 && l2_paced_enabled();
            let attn_pf = if do_l2_pf {
                let mut ranges = [(0u64, 0usize); 6];
                let mut nr = 0usize;
                match &lw.mlp {
                    LayerMlpWeights::Dense(dw) => {
                        ranges[nr] = dw.gate_proj.raw_weight_range(); nr += 1;
                        ranges[nr] = dw.up_proj.raw_weight_range(); nr += 1;
                        ranges[nr] = dw.down_proj.raw_weight_range(); nr += 1;
                    }
                    LayerMlpWeights::Moe(mw) => {
                        ranges[nr] = mw.router_gate.raw_weight_range(); nr += 1;
                        ranges[nr] = mw.shared.gate_proj.raw_weight_range(); nr += 1;
                        ranges[nr] = mw.shared.up_proj.raw_weight_range(); nr += 1;
                        ranges[nr] = mw.shared.down_proj.raw_weight_range(); nr += 1;
                    }
                }
                Some(Glm53L2PacedArgs::from_ranges(&ranges[..nr], L2_PACED_BUDGET_BYTES))
            } else {
                None
            };
            let mlp_pf = if do_l2_pf {
                let mut ranges = [(0u64, 0usize); 6];
                let mut nr = 0usize;
                if l + 1 < n_layers {
                    match &self.weights.layers[l + 1].attn {
                        LayerAttnWeights::Kda(kw) => {
                            ranges[nr] = kw.q_proj.raw_weight_range(); nr += 1;
                            ranges[nr] = kw.k_proj.raw_weight_range(); nr += 1;
                            ranges[nr] = kw.v_proj.raw_weight_range(); nr += 1;
                            ranges[nr] = kw.f_a_proj.raw_weight_range(); nr += 1;
                            ranges[nr] = kw.f_b_proj.raw_weight_range(); nr += 1;
                        }
                        LayerAttnWeights::Mla(mw) => {
                            ranges[nr] = mw.q_a_proj.raw_weight_range(); nr += 1;
                            ranges[nr] = mw.kv_a_proj.raw_weight_range(); nr += 1;
                            ranges[nr] = mw.q_b_proj.raw_weight_range(); nr += 1;
                        }
                    }
                } else if compute_final_norm {
                    ranges[nr] = self.weights.lm_head.raw_weight_range(); nr += 1;
                }
                Some(Glm53L2PacedArgs::from_ranges(&ranges[..nr], L2_PACED_BUDGET_BYTES))
            } else {
                None
            };

            if let Some(t0) = t_s0 { t_mhc += sync_ms(k, t0)?; }
            let t_s1 = if pf_prof { Some(std::time::Instant::now()) } else { None };
            let x_resid_ptr = if cfg.mhc { dp(&sc.mhc_collapsed) } else { dp(&sc.h_cur) };
            self.maybe_launch_tier_lookahead(lw, sc, x_resid_ptr, m)?;
            let save_for_mtp = !tree_mode && cfg.index_share_for_mtp_iteration && Some(l) == last_mla_layer;
            let record_hidraft = crate::hidraft::enabled() && Some(l) == mid_mla_layer && m <= MAX_VERIFY_GLM53;
            match (&lw.attn, &state.layers[l]) {
                (LayerAttnWeights::Kda(kw), LayerState::Kda { kda_ord, st }) => {
                    self.run_kda_attn(kw, st, *kda_ord, dp(&sc.h_norm), dp(&sc.block_out), sc, m, record_snap, tree_mode, attn_pf.as_ref(), sp_blocks)?;
                    if let Some(t0) = t_s1 { t_kda += sync_ms(k, t0)?; }
                }
                (LayerAttnWeights::Mla(mw), LayerState::Mla(mc)) => {
                    self.run_mla_attn(
                        mw,
                        mc,
                        dp(&sc.h_norm),
                        dp(&sc.block_out),
                        sc,
                        m,
                        max_kv_len,
                        split_k,
                        save_for_mtp,
                        false,
                        record_hidraft,
                        capturing,
                        tree_mode,
                        attn_pf.as_ref(),
                        sp_blocks,
                        0,
                    )?;
                    if let Some(t0) = t_s1 { t_mla += sync_ms(k, t0)?; }
                }
                _ => unreachable!("mismatched attn weights/state at layer {l}"),
            }

            let t_s2 = if pf_prof { Some(std::time::Instant::now()) } else { None };
            if use_mhc_l2_strips {
                let mf = lw.mhc_ffn.as_ref().expect("mhc_ffn");
                self.run_mhc_l2_post_and_pre(
                    sc,
                    sp_range.clone(),
                    dp(&sc.block_out),
                    0,
                    None,
                    mf,
                    &lw.post_attn_norm,
                    sp_blocks,
                )?;
            } else if cfg.mhc {
                let pm_tot = if (h & 7) == 0 { m * (h >> 3) } else { m * h };
                k.launch(
                    "glm53_mhc_post_mix",
                    (((pm_tot + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&sc.block_out))
                        .v(dp(&sc.mhc_post))
                        .v(dp(&sc.mhc_comb))
                        .v(m as i32)
                        .v(h as i32),
                )?;
                let mf = lw.mhc_ffn.as_ref().expect("mhc_ffn");
                if m > MAX_VERIFY_GLM53 {
                    k.cublas_bf16_gemm_f32_out_on(
                        k.stream,
                        dp(&sc.streams),
                        dp(&mf.fn_w),
                        dp(&sc.mhc_lin_f32),
                        m,
                        24,
                        4 * h,
                        24,
                    )?;
                } else {
                    k.launch(
                        "glm53_mhc_pre_lin_bf16",
                        (24, m.div_ceil(16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.streams))
                            .v(dp(&mf.fn_w))
                            .v(dp(&sc.mhc_lin_f32))
                            .v(m as i32)
                            .v((4 * h) as i32),
                    )?;
                }
                k.launch(
                    "glm53_mhc_pre_sinkhorn_from_lin",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&sc.mhc_lin_f32))
                        .v(dp(&mf.base_b))
                        .v(dp(&mf.scale_s))
                        .v(dp(&lw.post_attn_norm))
                        .v(dp(&sc.mhc_post))
                        .v(dp(&sc.mhc_comb))
                        .v(dp(&sc.mhc_collapsed))
                        .v(dp(&sc.h_norm))
                        .v(m as i32)
                        .v(h as i32)
                        .v(cfg.hc_sinkhorn_iters as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps),
                )?;
            } else {
                k.launch(
                    "glm53_bf16_add_inplace",
                    (((m * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.h_cur)).v(dp(&sc.block_out)).v((m * h) as i32),
                )?;
                k.launch(
                    "glm53_rmsnorm_bf16",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.h_cur))
                        .v(dp(&lw.post_attn_norm))
                        .v(dp(&sc.h_norm))
                        .v(m as i32)
                        .v(h as i32)
                        .v(cfg.rms_norm_eps),
                )?;
            }

            if let Some(t0) = t_s2 { t_mhc += sync_ms(k, t0)?; }
            let t_s3 = if pf_prof { Some(std::time::Instant::now()) } else { None };
            // On TP=1 TFQ5 prefill with mHC L2 strips, fuse `+ shared_out` right into `glm53_mhc_post_mix_sq`!
            let defer_shared_add = use_mhc_l2_strips
                && self.weights.shard.world == 1
                && matches!(&lw.mlp, LayerMlpWeights::Moe(mw) if matches!(&mw.bank, MoeExperts::Tfq5 { .. }));
            match &lw.mlp {
                LayerMlpWeights::Dense(dw) => {
                    self.run_dense_mlp(dw, dp(&sc.h_norm), dp(&sc.block_out), sc, m, k.stream)?;
                    self.reduce_bf16_maybe_sp(dp(&sc.block_out), sc, m, h, 0, mlp_pf.as_ref(), sp_blocks)?;
                    if let Some(t0) = t_s3 { t_dmlp += sync_ms(k, t0)?; }
                }
                LayerMlpWeights::Moe(mw) => {
                    self.run_moe_mlp(mw, dp(&sc.h_norm), dp(&sc.block_out), sc, m, defer_shared_add, mlp_pf.as_ref(), sp_blocks)?;
                    if let Some(t0) = t_s3 { t_moe += sync_ms(k, t0)?; }
                }
            }

            let t_s4 = if pf_prof { Some(std::time::Instant::now()) } else { None };
            let tap_match = taps.and_then(|tr| {
                tr.layer_ids
                    .iter()
                    .position(|&id| id == l)
                    .map(|idx| (tr.dst_ptr, idx as i32, tr.layer_ids.len() as i32))
            });
            if use_mhc_l2_strips {
                let add_base = if defer_shared_add { dp(&sc.shared_out) } else { 0u64 };
                if l + 1 < n_layers {
                    let nl = &self.weights.layers[l + 1];
                    let ma_next = nl.mhc_attn.as_ref().expect("mhc_attn");
                    self.run_mhc_l2_post_and_pre(
                        sc,
                        sp_range.clone(),
                        dp(&sc.block_out),
                        add_base,
                        tap_match,
                        ma_next,
                        &nl.input_norm,
                        sp_blocks,
                    )?;
                } else {
                    let (tap_base, tap_idx, n_taps) = tap_match.unwrap_or((0u64, -1i32, 0i32));
                    let sp_m = sp_range.end - sp_range.start;
                    let r0 = sp_range.start;
                    let s_off = (r0 * 4 * h * 2) as u64;
                    let h_off = (r0 * h * 2) as u64;
                    let add_ptr = if add_base != 0 { add_base + h_off } else { 0u64 };
                    let tap_ptr = if tap_base != 0 {
                        tap_base + (r0 * (n_taps as usize) * h * 2) as u64
                    } else {
                        0u64
                    };
                    k.launch(
                        "glm53_mhc_post_mix_sq",
                        (sp_m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.streams) + s_off)
                            .v(dp(&sc.block_out) + h_off)
                            .v(add_ptr)
                            .v(dp(&sc.mhc_post) + (r0 * 4 * 4) as u64)
                            .v(dp(&sc.mhc_comb) + (r0 * 16 * 4) as u64)
                            .v(0u64)
                            .v(tap_ptr)
                            .v(sp_m as i32)
                            .v(h as i32)
                            .v(tap_idx)
                            .v(n_taps),
                    )?;
                }
            } else if cfg.mhc {
                let pm_tot = if (h & 7) == 0 { m * (h >> 3) } else { m * h };
                k.launch(
                    "glm53_mhc_post_mix",
                    (((pm_tot + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&sc.block_out))
                        .v(dp(&sc.mhc_post))
                        .v(dp(&sc.mhc_comb))
                        .v(m as i32)
                        .v(h as i32),
                )?;
                if let Some((tap_ptr, tap_idx, n_taps)) = tap_match {
                    let tot = m * h;
                    k.launch(
                        "glm53_mhc_collapse_mean_bf16",
                        (((tot + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.streams))
                            .v(tap_ptr)
                            .v(m as i32)
                            .v(h as i32)
                            .v(tap_idx)
                            .v(n_taps),
                    )?;
                }
            } else {
                k.launch(
                    "glm53_bf16_add_inplace",
                    (((m * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.h_cur)).v(dp(&sc.block_out)).v((m * h) as i32),
                )?;
                if let Some((tap_ptr, tap_idx, n_taps)) = tap_match {
                    let tot = m * h;
                    k.launch(
                        "glm53_drafter_tap_copy_bf16",
                        (((tot + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.h_cur))
                            .v(tap_ptr)
                            .v(m as i32)
                            .v(h as i32)
                            .v(tap_idx)
                            .v(n_taps),
                    )?;
                }
            }
            if let Some(t0) = t_s4 { t_mhc += sync_ms(k, t0)?; }
        }

        if pf_prof {
            let tot = t_mhc + t_kda + t_mla + t_dmlp + t_moe;
            crate::reprintln!(
                "[glm53-pf-profile] m={m:4} max_kv={max_kv_len:6} total={tot:7.1}ms ({:6.1} tok/s) | kda={t_kda:6.1}ms mla={t_mla:6.1}ms dmlp={t_dmlp:5.1}ms moe={t_moe:6.1}ms mhc+norm={t_mhc:5.1}ms",
                (m as f64) / (tot * 1e-3).max(1e-9)
            );
        }
        // Wave 6B (`fill_nologits`): skip final collapse + RMSNorm on non-final prefill chunks,
        // and collapse/norm ONLY the final row (`m - 1`) on final prefill chunks!
        if !compute_final_norm {
            if let Some(blocks) = sp_blocks {
                if let Some(tr) = taps {
                    let ok = self.xport.sp_all_gather_multi(
                        &self.dev,
                        k.stream,
                        &[(tr.dst_ptr, tr.layer_ids.len() * h * 2)],
                        blocks,
                    )?;
                    ensure!(ok, "glm53 sp_all_gather_multi(taps) failed");
                }
            }
            return Ok(());
        }
        let (fn_off, fn_m) = if let Some(_) = sp_blocks {
            (sp_range.start, sp_range.end - sp_range.start)
        } else if final_norm_last_row_only && m > 1 {
            (m - 1, 1usize)
        } else {
            (0usize, m)
        };
        if cfg.mhc {
            let tot = fn_m * h;
            k.launch(
                "glm53_mhc_collapse_mean_bf16",
                (((tot + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.streams) + (fn_off * 4 * h * 2) as u64)
                    .v(dp(&sc.h_cur) + (fn_off * h * 2) as u64)
                    .v(fn_m as i32)
                    .v(h as i32)
                    .v(-1i32)
                    .v(0i32),
            )?;
        }
        k.launch(
            "glm53_rmsnorm_bf16",
            (fn_m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.h_cur) + (fn_off * h * 2) as u64)
                .v(dp(&self.weights.final_norm))
                .v(dp(&sc.h_prev) + (fn_off * h * 2) as u64)
                .v(fn_m as i32)
                .v(h as i32)
                .v(cfg.rms_norm_eps),
        )?;
        if let Some(blocks) = sp_blocks {
            let mut gbufs = vec![(dp(&sc.h_prev), h * 2)];
            if let Some(tr) = taps {
                gbufs.push((tr.dst_ptr, tr.layer_ids.len() * h * 2));
            }
            let ok = self.xport.sp_all_gather_multi(&self.dev, k.stream, &gbufs, blocks)?;
            ensure!(ok, "glm53 sp_all_gather_multi(final) failed");
        }
        Ok(())
    }

    /// Run one prefill chunk (`1 <= m <= MAX_M`, up to 64 rows), optionally splicing rank-0 vision
    /// embeddings (`vis_emb` + `vis_pos_map`) and/or capturing drafter taps (`taps`)!
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunk(
        &mut self,
        state: &mut Glm53SequenceState,
        sc: &mut Glm53Scratch,
        tok_ids: &[u32],
        vis_emb: Option<&CudaSlice<u16>>,
        vis_pos_map: Option<&[i32]>,
        compute_last_logits: bool,
        taps: Option<TapRequest<'_>>,
        prime_mtp: bool,
    ) -> Result<()> {
        let m = tok_ids.len();
        ensure!(m > 0 && m <= MAX_M, "prefill_chunk m={m} out of 1..={MAX_M}");
        ensure!(state.seq_len + m <= state.max_seq_len, "prefill exceeds max_seq_len {}", state.max_seq_len);
        self.xport.check("prefill_chunk:pre")?;
        crate::l2_pin::set_persisting_l2_phase(&self.dev, false);
        self.flush_kda_journal(state, sc)?;
        // Sync before mutating mapped `tok_ids/cache_pos/kv_lens` across back-to-back prefill chunks!
        self.kernels.sync()?;
        self.xport.check("prefill_chunk:post_sync")?;

        let p0 = state.seq_len;
        {
            let tid_s = sc.tok_ids_dev.as_mut_slice();
            let cpos_s = sc.cache_pos_dev.as_mut_slice();
            let kvl_s = sc.kv_lens_dev.as_mut_slice();
            for i in 0..m {
                tid_s[i] = tok_ids[i] as i32;
                cpos_s[i] = (p0 + i) as i32;
                kvl_s[i] = (p0 + i + 1) as i32;
            }
        }
        fence(Ordering::Release);

        let k = self.kernels;
        let h = self.weights.cfg.hidden_size;
        let shard = &self.weights.shard;
        k.launch(
            "glm53_embed_gather_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.weights.embed_tokens))
                .v(dp(&sc.tok_ids_dev))
                .v(dp(&sc.h_cur))
                .v(m as i32)
                .v(h as i32)
                .v(shard.v0 as i32)
                .v(shard.v1 as i32),
        )?;

        if let Some(pm) = vis_pos_map {
            // TP-safe single-collective vision splice:
            //   - Rank 0 overwrites image placeholder rows (`pm[t] >= 0`) with `vis_emb[pm[t]]`
            //     while keeping its vocab-sharded text embeddings (`pm[t] < 0`).
            //   - Ranks 1..world-1 zero image placeholder rows (`pm[t] >= 0`) while keeping their
            //     vocab-sharded text embeddings (`pm[t] < 0`).
            //   - ONE single `all_reduce_bf16` below sums text shards (1x) AND broadcasts rank-0
            //     vision embeddings (1x) in lockstep across all ranks!
            self.dev.htod_sync_copy_into(pm, &mut sc.vis_pos_map_dev.slice_mut(0..m))?;
            if shard.rank == 0 {
                if let Some(ve) = vis_emb {
                    k.launch(
                        "glm53_vision_splice_bf16",
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.h_cur))
                            .v(dp(ve))
                            .v(dp(&sc.vis_pos_map_dev))
                            .v(m as i32)
                            .v(h as i32),
                    )?;
                }
            } else {
                k.launch(
                    "glm53_vision_zero_slots_bf16",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.h_cur))
                        .v(dp(&sc.vis_pos_map_dev))
                        .v(m as i32)
                        .v(h as i32),
                )?;
            }
        }
        self.all_reduce_bf16(dp(&sc.h_cur), sc, m * h)?;

        let do_prime_mtp = prime_mtp && self.weights.mtp.is_some() && state.mtp_mla.is_some();
        let need_final_norm = compute_last_logits || do_prime_mtp;
        self.run_backbone(
            state,
            sc,
            m,
            p0 + m,
            1,
            false,
            false,
            false,
            taps,
            need_final_norm,
            !do_prime_mtp,
        )?;
        if compute_last_logits {
            let last_h_ptr = dp(&sc.h_prev) + ((m - 1) * h * 2) as u64;
            k.linear_forward(
                &self.weights.lm_head,
                last_h_ptr,
                dp(&sc.logits_local),
                dp(&sc.a_h128),
                dp(&sc.c_raw),
                1,
                "glm53_lm_head",
            )?;
            if !do_prime_mtp && m > 1 {
                // Place the last prompt row's post-norm hidden state into row 0 of `sc.h_prev` so
                // head and all TP workers read the exact same `dp(&sc.h_prev)` pointer for MTP warmup!
                k.dtod_async(dp(&sc.h_prev), last_h_ptr, h * 2)?;
            }
        }
        if do_prime_mtp {
            self.prime_mtp_from_prefill(state, sc, p0, tok_ids)?;
        }
        self.xport.check("prefill_chunk:post")?;
        state.seq_len += m;
        Ok(())
    }

    /// Packed multi-prompt prefill (`ST-PF-018`/`026`, `TP=1`, text-only, `sum_m <= MAX_M`, `k <= MAX_VERIFY_GLM53`):
    /// shares embedding gather, mHC linear/Sinkhorn transforms, Dense/MoE TFQ5 weight sweeps, and final
    /// `lm_head` projection across multiple prompts while keeping each segment's KDA state and MLA KV isolated.
    pub fn prefill_packed_segs(
        &mut self,
        segs: &mut [(&mut Glm53SequenceState, &[u32])],
        sc: &mut Glm53Scratch,
    ) -> Result<()> {
        let k_segs = segs.len();
        ensure!(self.xport.world == 1, "prefill_packed_segs requires TP=1");
        ensure!(k_segs > 0 && k_segs <= MAX_VERIFY_GLM53, "prefill_packed_segs k={k_segs}");
        let mut offsets = Vec::with_capacity(k_segs);
        let mut m_tot = 0usize;
        for (st, toks) in segs.iter() {
            ensure!(!toks.is_empty(), "empty packed segment");
            ensure!(st.seq_len + toks.len() <= st.max_seq_len, "packed prefill exceeds max_seq_len");
            offsets.push(m_tot);
            m_tot += toks.len();
        }
        ensure!(m_tot <= MAX_M, "prefill_packed_segs m_tot={m_tot} > {MAX_M}");
        crate::l2_pin::set_persisting_l2_phase(&self.dev, false);
        for (st, _) in segs.iter_mut() {
            self.flush_kda_journal(st, sc)?;
        }
        self.kernels.sync()?;

        {
            let tid_s = sc.tok_ids_dev.as_mut_slice();
            let cpos_s = sc.cache_pos_dev.as_mut_slice();
            let kvl_s = sc.kv_lens_dev.as_mut_slice();
            let mut row = 0usize;
            for (st, toks) in segs.iter() {
                let p0 = st.seq_len;
                for (i, &t) in toks.iter().enumerate() {
                    tid_s[row] = t as i32;
                    cpos_s[row] = (p0 + i) as i32;
                    kvl_s[row] = (p0 + i + 1) as i32;
                    row += 1;
                }
            }
        }
        fence(Ordering::Release);

        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let h = cfg.hidden_size;
        let shard = &self.weights.shard;
        k.launch(
            "glm53_embed_gather_bf16",
            (m_tot as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.weights.embed_tokens))
                .v(dp(&sc.tok_ids_dev))
                .v(dp(&sc.h_cur))
                .v(m_tot as i32)
                .v(h as i32)
                .v(shard.v0 as i32)
                .v(shard.v1 as i32),
        )?;

        const MHC_STRIP_M: usize = 256;
        let use_mhc_l2_strips = cfg.mhc && m_tot > MAX_VERIFY_GLM53 && (h & 7) == 0 && h <= 4096;
        if use_mhc_l2_strips {
            let l0 = &self.weights.layers[0];
            let ma = l0.mhc_attn.as_ref().expect("mhc_attn");
            let mut off = 0usize;
            while off < m_tot {
                let sub = (m_tot - off).min(MHC_STRIP_M);
                let h_off = (off * h * 2) as u64;
                let s_off = (off * 4 * h * 2) as u64;
                k.launch(
                    "glm53_mhc_expand_sq_bf16",
                    (sub as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.h_cur) + h_off)
                        .v(dp(&sc.streams) + s_off)
                        .v(dp(&sc.mhc_row_sq) + (off * 4) as u64)
                        .v(sub as i32)
                        .v(h as i32),
                )?;
                k.cublas_bf16_gemm_f32_out_on(
                    k.stream,
                    dp(&sc.streams) + s_off,
                    dp(&ma.fn_w),
                    dp(&sc.mhc_lin_f32) + (off * 24 * 4) as u64,
                    sub,
                    24,
                    4 * h,
                    24,
                )?;
                k.launch(
                    "glm53_mhc_pre_sinkhorn_from_lin_sq",
                    (sub as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams) + s_off)
                        .v(dp(&sc.mhc_lin_f32) + (off * 24 * 4) as u64)
                        .v(dp(&sc.mhc_row_sq) + (off * 4) as u64)
                        .v(dp(&ma.base_b))
                        .v(dp(&ma.scale_s))
                        .v(dp(&l0.input_norm))
                        .v(dp(&sc.mhc_post) + (off * 4 * 4) as u64)
                        .v(dp(&sc.mhc_comb) + (off * 16 * 4) as u64)
                        .v(dp(&sc.h_norm) + h_off)
                        .v(sub as i32)
                        .v(h as i32)
                        .v(cfg.hc_sinkhorn_iters as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps),
                )?;
                off += sub;
            }
        } else if cfg.mhc {
            let tot = m_tot * h;
            k.launch(
                "glm53_mhc_expand_bf16",
                (((tot + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.h_cur))
                    .v(dp(&sc.streams))
                    .v(m_tot as i32)
                    .v(h as i32),
            )?;
        }

        let n_layers = self.weights.layers.len();
        for (l, lw) in self.weights.layers.iter().enumerate() {
            if l > 0 && l % crate::thermal::PASS_EVERY_LAYERS == 0 {
                crate::thermal::pace_pass(false, || k.sync())?;
            }
            if !use_mhc_l2_strips && cfg.mhc {
                let ma = lw.mhc_attn.as_ref().expect("mhc_attn");
                if m_tot > MAX_VERIFY_GLM53 {
                    k.cublas_bf16_gemm_f32_out_on(
                        k.stream,
                        dp(&sc.streams),
                        dp(&ma.fn_w),
                        dp(&sc.mhc_lin_f32),
                        m_tot,
                        24,
                        4 * h,
                        24,
                    )?;
                } else {
                    k.launch(
                        "glm53_mhc_pre_lin_bf16",
                        (24, m_tot.div_ceil(16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.streams))
                            .v(dp(&ma.fn_w))
                            .v(dp(&sc.mhc_lin_f32))
                            .v(m_tot as i32)
                            .v((4 * h) as i32),
                    )?;
                }
                k.launch(
                    "glm53_mhc_pre_sinkhorn_from_lin",
                    (m_tot as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&sc.mhc_lin_f32))
                        .v(dp(&ma.base_b))
                        .v(dp(&ma.scale_s))
                        .v(dp(&lw.input_norm))
                        .v(dp(&sc.mhc_post))
                        .v(dp(&sc.mhc_comb))
                        .v(dp(&sc.mhc_collapsed))
                        .v(dp(&sc.h_norm))
                        .v(m_tot as i32)
                        .v(h as i32)
                        .v(cfg.hc_sinkhorn_iters as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps),
                )?;
            } else if !use_mhc_l2_strips {
                k.launch(
                    "glm53_rmsnorm_bf16",
                    (m_tot as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.h_cur))
                        .v(dp(&lw.input_norm))
                        .v(dp(&sc.h_norm))
                        .v(m_tot as i32)
                        .v(h as i32)
                        .v(cfg.rms_norm_eps),
                )?;
            }

            // Per-segment attention keeps KDA state and MLA KV isolated per sequence
            for (si, (st, toks)) in segs.iter().enumerate() {
                let off = offsets[si];
                let sm = toks.len();
                let x_seg = dp(&sc.h_norm) + (off * h * 2) as u64;
                let y_seg = dp(&sc.block_out) + (off * h * 2) as u64;
                match (&lw.attn, &st.layers[l]) {
                    (LayerAttnWeights::Kda(kw), LayerState::Kda { kda_ord, st: kst }) => {
                        self.run_kda_attn(kw, kst, *kda_ord, x_seg, y_seg, sc, sm, false, false, None, None)?;
                    }
                    (LayerAttnWeights::Mla(mw), LayerState::Mla(mc)) => {
                        self.run_mla_attn(
                            mw,
                            mc,
                            x_seg,
                            y_seg,
                            sc,
                            sm,
                            st.seq_len + sm,
                            1,
                            false,
                            false,
                            false,
                            false,
                            false,
                            None,
                            None,
                            off,
                        )?;
                    }
                    _ => unreachable!("mismatched attn weights/state at layer {l}"),
                }
            }

            if use_mhc_l2_strips {
                let mf = lw.mhc_ffn.as_ref().expect("mhc_ffn");
                self.run_mhc_l2_post_and_pre(
                    sc,
                    0..m_tot,
                    dp(&sc.block_out),
                    0,
                    None,
                    mf,
                    &lw.post_attn_norm,
                    None,
                )?;
            } else if cfg.mhc {
                let pm_tot = if (h & 7) == 0 { m_tot * (h >> 3) } else { m_tot * h };
                k.launch(
                    "glm53_mhc_post_mix",
                    (((pm_tot + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&sc.block_out))
                        .v(dp(&sc.mhc_post))
                        .v(dp(&sc.mhc_comb))
                        .v(m_tot as i32)
                        .v(h as i32),
                )?;
                let mf = lw.mhc_ffn.as_ref().expect("mhc_ffn");
                if m_tot > MAX_VERIFY_GLM53 {
                    k.cublas_bf16_gemm_f32_out_on(
                        k.stream,
                        dp(&sc.streams),
                        dp(&mf.fn_w),
                        dp(&sc.mhc_lin_f32),
                        m_tot,
                        24,
                        4 * h,
                        24,
                    )?;
                } else {
                    k.launch(
                        "glm53_mhc_pre_lin_bf16",
                        (24, m_tot.div_ceil(16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.streams))
                            .v(dp(&mf.fn_w))
                            .v(dp(&sc.mhc_lin_f32))
                            .v(m_tot as i32)
                            .v((4 * h) as i32),
                    )?;
                }
                k.launch(
                    "glm53_mhc_pre_sinkhorn_from_lin",
                    (m_tot as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&sc.mhc_lin_f32))
                        .v(dp(&mf.base_b))
                        .v(dp(&mf.scale_s))
                        .v(dp(&lw.post_attn_norm))
                        .v(dp(&sc.mhc_post))
                        .v(dp(&sc.mhc_comb))
                        .v(dp(&sc.mhc_collapsed))
                        .v(dp(&sc.h_norm))
                        .v(m_tot as i32)
                        .v(h as i32)
                        .v(cfg.hc_sinkhorn_iters as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps),
                )?;
            } else {
                k.launch(
                    "glm53_bf16_add_inplace",
                    (((m_tot * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.h_cur)).v(dp(&sc.block_out)).v((m_tot * h) as i32),
                )?;
                k.launch(
                    "glm53_rmsnorm_bf16",
                    (m_tot as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.h_cur))
                        .v(dp(&lw.post_attn_norm))
                        .v(dp(&sc.h_norm))
                        .v(m_tot as i32)
                        .v(h as i32)
                        .v(cfg.rms_norm_eps),
                )?;
            }

            let defer_shared_add = use_mhc_l2_strips
                && matches!(&lw.mlp, LayerMlpWeights::Moe(mw) if matches!(&mw.bank, MoeExperts::Tfq5 { .. }));
            match &lw.mlp {
                LayerMlpWeights::Dense(dw) => {
                    self.run_dense_mlp(dw, dp(&sc.h_norm), dp(&sc.block_out), sc, m_tot, k.stream)?;
                }
                LayerMlpWeights::Moe(mw) => {
                    self.run_moe_mlp(mw, dp(&sc.h_norm), dp(&sc.block_out), sc, m_tot, defer_shared_add, None, None)?;
                }
            }

            let add_base = if defer_shared_add { dp(&sc.shared_out) } else { 0u64 };
            if use_mhc_l2_strips {
                if l + 1 < n_layers {
                    let nl = &self.weights.layers[l + 1];
                    let ma_next = nl.mhc_attn.as_ref().expect("mhc_attn");
                    self.run_mhc_l2_post_and_pre(
                        sc,
                        0..m_tot,
                        dp(&sc.block_out),
                        add_base,
                        None,
                        ma_next,
                        &nl.input_norm,
                        None,
                    )?;
                } else {
                    k.launch(
                        "glm53_mhc_post_mix_sq",
                        (m_tot as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.streams))
                            .v(dp(&sc.block_out))
                            .v(add_base)
                            .v(dp(&sc.mhc_post))
                            .v(dp(&sc.mhc_comb))
                            .v(0u64)
                            .v(0u64)
                            .v(m_tot as i32)
                            .v(h as i32)
                            .v(-1i32)
                            .v(0i32),
                    )?;
                }
            } else if cfg.mhc {
                let pm_tot = if (h & 7) == 0 { m_tot * (h >> 3) } else { m_tot * h };
                k.launch(
                    "glm53_mhc_post_mix",
                    (((pm_tot + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&sc.block_out))
                        .v(dp(&sc.mhc_post))
                        .v(dp(&sc.mhc_comb))
                        .v(m_tot as i32)
                        .v(h as i32),
                )?;
            } else {
                k.launch(
                    "glm53_bf16_add_inplace",
                    (((m_tot * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.h_cur)).v(dp(&sc.block_out)).v((m_tot * h) as i32),
                )?;
            }
        }

        // Collapse & RMSNorm only the last row of each segment into `sc.h_prev[0..k_segs]`
        for (si, (_, toks)) in segs.iter().enumerate() {
            let last_r = offsets[si] + toks.len() - 1;
            let dst_h = dp(&sc.h_cur) + (last_r * h * 2) as u64;
            if cfg.mhc {
                k.launch(
                    "glm53_mhc_collapse_mean_bf16",
                    (((h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams) + (last_r * 4 * h * 2) as u64)
                        .v(dst_h)
                        .v(1i32)
                        .v(h as i32)
                        .v(-1i32)
                        .v(0i32),
                )?;
            }
            k.launch(
                "glm53_rmsnorm_bf16",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dst_h)
                    .v(dp(&self.weights.final_norm))
                    .v(dp(&sc.h_prev) + (si * h * 2) as u64)
                    .v(1i32)
                    .v(h as i32)
                    .v(cfg.rms_norm_eps),
            )?;
        }
        k.linear_forward(
            &self.weights.lm_head,
            dp(&sc.h_prev),
            dp(&sc.logits_local),
            dp(&sc.a_h128),
            dp(&sc.c_raw),
            k_segs,
            "glm53_lm_head_packed",
        )?;
        for (st, toks) in segs.iter_mut() {
            st.seq_len += toks.len();
        }
        Ok(())
    }

    /// Populate bundled MTP KV cache (KV-store + DSA indexer K-cache only; skips Q/MLA/O/MoE/LM-head)
    /// across prefilled rows `[0..m-1)` + cross-chunk boundary `(p0 - 1)`, preserving `sc.h_prev[0..h]`
    /// as the last token's post-norm hidden state (`ST-SPEC-025`).
    fn prime_mtp_from_prefill(
        &mut self,
        state: &mut Glm53SequenceState,
        sc: &mut Glm53Scratch,
        p0: usize,
        tok_ids: &[u32],
    ) -> Result<()> {
        let m = tok_ids.len();
        if m == 0 || self.weights.mtp.is_none() || state.mtp_mla.is_none() {
            return Ok(());
        }
        let k = self.kernels;
        let h = self.weights.cfg.hidden_size;
        let lh_ptr = match &state.mtp_last_h {
            Some(lh) => dp(lh),
            None => return Ok(()),
        };
        let bridge = p0 > 0 && state.mtp_seq_len + 1 == p0;
        if bridge {
            if m > 1 {
                k.dtod_async(dp(&sc.block_out) + (h * 2) as u64, dp(&sc.h_prev), (m - 1) * h * 2)?;
            }
            k.dtod_async(dp(&sc.block_out), lh_ptr, h * 2)?;
            k.dtod_async(lh_ptr, dp(&sc.h_prev) + ((m - 1) * h * 2) as u64, h * 2)?;
            self.run_mtp_kv_prime(state, sc, p0 - 1, tok_ids, dp(&sc.block_out))?;
        } else {
            k.dtod_async(lh_ptr, dp(&sc.h_prev) + ((m - 1) * h * 2) as u64, h * 2)?;
            if m > 1 {
                self.run_mtp_kv_prime(state, sc, p0, &tok_ids[1..], dp(&sc.h_prev))?;
            }
        }
        k.dtod_async(dp(&sc.h_prev), lh_ptr, h * 2)?;
        Ok(())
    }

    /// Prime the single boundary MTP KV entry `(state.seq_len - 2, tok_id)` after `split_last_tok`
    /// executes via CUDA-graphed `forward_decode_or_verify`, keeping `sc.h_prev[0..h]` untouched.
    pub fn prime_mtp_bridge_tok(
        &mut self,
        state: &mut Glm53SequenceState,
        sc: &mut Glm53Scratch,
        tok_id: u32,
    ) -> Result<()> {
        if self.weights.mtp.is_none() || state.mtp_mla.is_none() {
            return Ok(());
        }
        let h = self.weights.cfg.hidden_size;
        let lh_ptr = match &state.mtp_last_h {
            Some(lh) => dp(lh),
            None => return Ok(()),
        };
        if state.seq_len >= 2 && state.mtp_seq_len + 2 == state.seq_len {
            let pos_start = state.seq_len - 2;
            self.run_mtp_kv_prime(state, sc, pos_start, &[tok_id], lh_ptr)?;
            self.kernels.dtod_async(lh_ptr, dp(&sc.h_prev), h * 2)?;
        } else if state.seq_len > 0 {
            self.kernels.dtod_async(lh_ptr, dp(&sc.h_prev), h * 2)?;
        }
        Ok(())
    }

    fn run_mtp_kv_prime(
        &self,
        state: &mut Glm53SequenceState,
        sc: &mut Glm53Scratch,
        pos_start: usize,
        prime_tokens: &[u32],
        prime_h_ptr: u64,
    ) -> Result<()> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(());
        };
        let Some(mtp_mc) = &state.mtp_mla else {
            return Ok(());
        };
        let n = prime_tokens.len();
        if n == 0 {
            return Ok(());
        }
        ensure!(n <= MAX_M, "run_mtp_kv_prime n={n} > MAX_M");
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let shard = &self.weights.shard;
        let h = cfg.hidden_size;

        k.sync()?;
        {
            let tid_s = sc.tok_ids_dev.as_mut_slice();
            let cpos_s = sc.cache_pos_dev.as_mut_slice();
            let kvl_s = sc.kv_lens_dev.as_mut_slice();
            for i in 0..n {
                tid_s[i] = prime_tokens[i] as i32;
                cpos_s[i] = (pos_start + i) as i32;
                kvl_s[i] = (pos_start + i + 1) as i32;
            }
        }
        fence(Ordering::Release);

        k.launch(
            "glm53_embed_gather_bf16",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.weights.embed_tokens))
                .v(dp(&sc.tok_ids_dev))
                .v(dp(&sc.h_cur))
                .v(n as i32)
                .v(h as i32)
                .v(shard.v0 as i32)
                .v(shard.v1 as i32),
        )?;
        self.all_reduce_bf16(dp(&sc.h_cur), sc, n * h)?;

        k.launch(
            "glm53_mtp_concat_norm_bf16",
            (n as u32, 2, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.h_cur))
                .v(prime_h_ptr)
                .v(dp(&mtp.enorm))
                .v(dp(&mtp.hnorm))
                .v(dp(&sc.mtp_concat))
                .v(n as i32)
                .v(h as i32)
                .v(cfg.rms_norm_eps),
        )?;
        k.linear_forward(
            &mtp.eh_proj,
            dp(&sc.mtp_concat),
            dp(&sc.h_cur),
            dp(&sc.a_h128),
            dp(&sc.c_raw),
            n,
            "glm53_mtp_eh_prime",
        )?;
        k.launch(
            "glm53_rmsnorm_bf16",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.h_cur))
                .v(dp(&mtp.input_norm))
                .v(dp(&sc.h_norm))
                .v(n as i32)
                .v(h as i32)
                .v(cfg.rms_norm_eps),
        )?;

        let mw = &mtp.attn;
        let kv_a_stride = mw.kv_a_proj.n_out();
        let cpos_ptr = dp(&sc.cache_pos_dev);
        k.linear_forward(
            &mw.kv_a_proj,
            dp(&sc.h_norm),
            dp(&sc.kv_a_raw),
            dp(&sc.a_h128),
            dp(&sc.c_raw),
            n,
            "glm53_mtp_kva_prime",
        )?;
        if mtp_mc.is_nvfp4() {
            k.launch(
                "glm53_mla_prep_kv_nvfp4",
                (n as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.kv_a_raw))
                    .v(dp(&mw.kv_a_norm))
                    .v(mtp_mc.kv_nvfp4_ptr())
                    .v(mtp_mc.kv_rope_bf16_ptr())
                    .v(cpos_ptr)
                    .v(cpos_ptr)
                    .v(n as i32)
                    .v(kv_a_stride as i32)
                    .v(if mw.has_rope { 64i32 } else { 0i32 })
                    .v(cfg.rope_theta)
                    .v(cfg.rms_norm_eps),
            )?;
        } else if mtp_mc.is_fp8() {
            k.launch(
                "glm53_mla_prep_kv_fp8",
                (n as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.kv_a_raw))
                    .v(dp(&mw.kv_a_norm))
                    .v(mtp_mc.kv_fp8_u32_ptr())
                    .v(mtp_mc.kv_fp8_sc_ptr())
                    .v(mtp_mc.kv_rope_bf16_ptr())
                    .v(cpos_ptr)
                    .v(cpos_ptr)
                    .v(n as i32)
                    .v(kv_a_stride as i32)
                    .v(if mw.has_rope { 64i32 } else { 0i32 })
                    .v(cfg.rope_theta)
                    .v(cfg.rms_norm_eps),
            )?;
        } else {
            k.launch(
                "glm53_mla_prep_kv",
                (n as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.kv_a_raw))
                    .v(dp(&mw.kv_a_norm))
                    .v(mtp_mc.kv_bf16_ptr())
                    .v(mtp_mc.kv_bf12_ptr())
                    .v(cpos_ptr)
                    .v(cpos_ptr)
                    .v(n as i32)
                    .v(kv_a_stride as i32)
                    .v(if mw.has_rope { 64i32 } else { 0i32 })
                    .v(cfg.rope_theta)
                    .v(cfg.rms_norm_eps),
            )?;
        }
        if let Some(ix) = &mw.indexer {
            let idx_k_ptr = dp(mtp_mc.idx_k_cache.as_ref().expect("mtp full_indexer idx_k_cache"));
            if mw.kpool == 4 {
                let gate_w = ix.kpool_gate.as_ref().expect("mtp kpool_gate");
                let ape = ix.kpool_ape.as_ref().expect("mtp kpool_ape");
                let gate_cache_ptr = dp(mtp_mc.idx_gate_cache.as_ref().expect("mtp idx_gate_cache"));
                let pool_cache_ptr = dp(mtp_mc.idx_pool_cache.as_ref().expect("mtp idx_pool_cache"));
                k.linear_triple3_on(
                    k.stream,
                    &ix.wk,
                    dp(&sc.idx_wk),
                    &ix.weights_proj,
                    dp(&sc.idx_hw_bf16),
                    gate_w,
                    dp(&sc.idx_gate),
                    dp(&sc.h_norm),
                    dp(&sc.a_h128),
                    dp(&sc.c_raw),
                    n,
                    "glm53_mtp_dsa_wk",
                    "glm53_mtp_dsa_wproj",
                    "glm53_mtp_dsa_kpool_gate",
                )?;
                let ring_mask = mtp_mc
                    .idx_k_cache
                    .as_ref()
                    .map(|b| (b.len() / 128).saturating_sub(1) as i32)
                    .unwrap_or(i32::MAX);
                k.launch(
                    "glm53_dsa_idx_prep_kpool_tok",
                    (n as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.idx_wk))
                        .v(dp(&sc.idx_gate))
                        .v(dp(&ix.k_norm_w))
                        .v(dp(&ix.k_norm_b))
                        .v(dp(&sc.idx_hw_bf16))
                        .v(dp(&sc.idx_hw_f32))
                        .v(idx_k_ptr)
                        .v(gate_cache_ptr)
                        .v(cpos_ptr)
                        .v(n as i32)
                        .v(1e-6f32)
                        .v(ring_mask),
                )?;
                let max_touched_pools = (n + 7) / 4 + 1;
                k.launch(
                    "glm53_dsa_idx_build_kpool",
                    (max_touched_pools as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(idx_k_ptr)
                        .v(gate_cache_ptr)
                        .v(dp(ape))
                        .v(pool_cache_ptr)
                        .v(cpos_ptr)
                        .v(n as i32)
                        .v(ring_mask),
                )?;
            } else {
                k.linear_pair2_on(
                    k.stream,
                    &ix.wk,
                    dp(&sc.idx_wk),
                    &ix.weights_proj,
                    dp(&sc.idx_hw_bf16),
                    dp(&sc.h_norm),
                    dp(&sc.a_h128),
                    dp(&sc.c_raw),
                    n,
                    "glm53_mtp_dsa_wk",
                    "glm53_mtp_dsa_wproj",
                )?;
                k.launch(
                    "glm53_dsa_idx_prep_moe",
                    (n as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.idx_wk))
                        .v(dp(&ix.k_norm_w))
                        .v(dp(&ix.k_norm_b))
                        .v(dp(&sc.idx_q))
                        .v(dp(&sc.idx_hw_bf16))
                        .v(dp(&sc.idx_hw_f32))
                        .v(idx_k_ptr)
                        .v(cpos_ptr)
                        .v(cpos_ptr)
                        .v(n as i32)
                        .v(cfg.rope_theta)
                        .v(1e-6f32),
                )?;
            }
        }
        state.mtp_seq_len = pos_start + n;
        Ok(())
    }

    /// Run decode (`m = 1`) or speculative verify (`m = 2..=16`), using `Glm53Graphs` (`GraphCache`)
    /// when `use_graph` is enabled! Computes `sc.logits_local [m, vocab_local]` for all `m` positions.
    pub fn forward_decode_or_verify(
        &mut self,
        state: &mut Glm53SequenceState,
        sc: &mut Glm53Scratch,
        tok_ids: &[u32],
        record_snap: bool,
        use_graph: bool,
        taps: Option<TapRequest<'_>>,
    ) -> Result<bool> {
        self.xport.check("forward_decode_or_verify")?;
        crate::l2_pin::set_persisting_l2_phase(&self.dev, true);
        let m = tok_ids.len();
        ensure!(m > 0 && m <= MAX_VERIFY_GLM53, "decode_or_verify m={m} out of 1..={MAX_VERIFY_GLM53}");
        ensure!(state.seq_len + m <= state.max_seq_len, "decode exceeds max_seq_len {}", state.max_seq_len);

        let use_journal = record_snap && m > 1;
        if !use_journal || state.kda_j_len + m > KDA_JOURNAL_CAP {
            self.flush_kda_journal(state, sc)?;
        }

        let p0 = state.seq_len;
        let max_kv_len = p0 + m;
        let split_k = Self::choose_split_k(max_kv_len, m);
        {
            let tid_s = sc.tok_ids_dev.as_mut_slice();
            let cpos_s = sc.cache_pos_dev.as_mut_slice();
            let kvl_s = sc.kv_lens_dev.as_mut_slice();
            for i in 0..m {
                tid_s[i] = tok_ids[i] as i32;
                cpos_s[i] = (p0 + i) as i32;
                kvl_s[i] = (p0 + i + 1) as i32;
            }
            sc.kda_j_len_dev.as_mut_slice()[0] = state.kda_j_len as i32;
        }
        fence(Ordering::Release);

        let stream = self.kernels.stream;
        let saved_en = self.graphs.enabled;
        // Persistent grid-stride `glm53_dsa_idx_score` keeps CUDA graphs active across ALL context lengths (1..262144+)!
        self.graphs.enabled = saved_en && use_graph && self.xport.is_graph_safe();
        let use_mcta = self.uses_mcta_for_rows(max_kv_len, m);
        let gkey = (m, split_k, record_snap && m > 1, false, taps.is_some(), use_mcta, state.state_tag());

        let eng_ptr: *const Self = self;
        let replayed = self.graphs.run_or_capture(stream, gkey, || {
            // SAFETY: `self.graphs` is disjoint from `self.kernels`, `self.weights`, and `self.xport`.
            let me = unsafe { &*eng_ptr };
            let k = me.kernels;
            let h = me.weights.cfg.hidden_size;
            let shard = &me.weights.shard;
            k.launch(
                "glm53_embed_gather_bf16",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&me.weights.embed_tokens))
                    .v(dp(&sc.tok_ids_dev))
                    .v(dp(&sc.h_cur))
                    .v(m as i32)
                    .v(h as i32)
                    .v(shard.v0 as i32)
                    .v(shard.v1 as i32),
            )?;
            me.all_reduce_bf16(dp(&sc.h_cur), sc, m * h)?;
            me.run_backbone(
                state,
                sc,
                m,
                max_kv_len,
                split_k,
                record_snap && m > 1,
                false,
                me.graphs.enabled,
                taps,
                true,
                false,
            )?;
            k.linear_forward(
                &me.weights.lm_head,
                dp(&sc.h_prev),
                dp(&sc.logits_local),
                dp(&sc.a_h128),
                dp(&sc.c_raw),
                m,
                "glm53_lm_head",
            )
        })?;
        self.kernels.mark_dirty();
        self.graphs.enabled = saved_en;
        state.seq_len += m;
        Ok(replayed)
    }

    /// Milestone 1: CUDA-graphed SpecTree multi-branch verification (`1 <= tree.len() <= MAX_VERIFY_GLM53`).
    /// Leaves KDA state (`rec_s` + `conv_{q,k,v}`) and `idx_pool_cache` untouched; caller follows with
    /// `commit_tree_path(state, sc, verify_start, &accepted_path, taps_compact)`.
    pub fn forward_tree_verify(
        &mut self,
        state: &mut Glm53SequenceState,
        sc: &mut Glm53Scratch,
        tree: &crate::glm53::drafter::litetree::Glm53SpecTree,
        use_graph: bool,
        taps: Option<TapRequest<'_>>,
    ) -> Result<bool> {
        self.xport.check("forward_tree_verify")?;
        crate::l2_pin::set_persisting_l2_phase(&self.dev, true);
        let m = tree.len();
        ensure!(tree.validate(), "forward_tree_verify: invalid Glm53SpecTree");
        ensure!(m > 0 && m <= MAX_TREE_GLM53, "forward_tree_verify m={m} out of 1..={MAX_TREE_GLM53}");
        ensure!(state.seq_len + m <= state.max_seq_len, "tree verify exceeds max_seq_len {}", state.max_seq_len);

        if state.kda_j_len + m > KDA_JOURNAL_CAP {
            self.flush_kda_journal(state, sc)?;
        }

        let p0 = state.seq_len;
        let max_kv_len = p0 + m;
        let split_k = Self::choose_split_k(max_kv_len, m);
        let kpool4_any = state.mla_has_kpool4;
        {
            let tid_s = sc.tok_ids_dev.as_mut_slice();
            let cpos_s = sc.cache_pos_dev.as_mut_slice();
            let rpos_s = sc.rope_pos_dev.as_mut_slice();
            let kvl_s = sc.kv_lens_dev.as_mut_slice();
            let tp_s = sc.tree_parents_dev.as_mut_slice();
            let td_s = sc.tree_depths_dev.as_mut_slice();
            let tam_s = sc.tree_anc_masks_dev.as_mut_slice();
            for i in 0..m {
                tid_s[i] = tree.tokens[i] as i32;
                cpos_s[i] = (p0 + i) as i32;
                rpos_s[i] = (p0 as i32) + tree.depths[i];
                kvl_s[i] = if kpool4_any { p0 as i32 } else { (p0 + m) as i32 };
                tp_s[i] = tree.parents[i];
                td_s[i] = tree.depths[i];
                tam_s[i] = tree.anc_masks[i];
            }
            sc.kda_j_len_dev.as_mut_slice()[0] = state.kda_j_len as i32;
        }
        fence(Ordering::Release);

        let stream = self.kernels.stream;
        let saved_en = self.graphs.enabled;
        self.graphs.enabled = saved_en && use_graph && self.xport.is_graph_safe();
        let use_mcta = self.uses_mcta_for_rows(max_kv_len, m);
        let gkey = (m, split_k, true, true, taps.is_some(), use_mcta, state.state_tag());

        let eng_ptr: *const Self = self;
        let replayed = self.graphs.run_or_capture(stream, gkey, || {
            let me = unsafe { &*eng_ptr };
            let k = me.kernels;
            let h = me.weights.cfg.hidden_size;
            let shard = &me.weights.shard;
            k.launch(
                "glm53_embed_gather_bf16",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&me.weights.embed_tokens))
                    .v(dp(&sc.tok_ids_dev))
                    .v(dp(&sc.h_cur))
                    .v(m as i32)
                    .v(h as i32)
                    .v(shard.v0 as i32)
                    .v(shard.v1 as i32),
            )?;
            me.all_reduce_bf16(dp(&sc.h_cur), sc, m * h)?;
            me.run_backbone(
                state,
                sc,
                m,
                max_kv_len,
                split_k,
                true,
                true,
                me.graphs.enabled,
                taps,
                true,
                false,
            )?;
            k.linear_forward(
                &me.weights.lm_head,
                dp(&sc.h_prev),
                dp(&sc.logits_local),
                dp(&sc.a_h128),
                dp(&sc.c_raw),
                m,
                "glm53_lm_head",
            )
        })?;
        self.kernels.mark_dirty();
        self.graphs.enabled = saved_en;
        state.seq_len += m;
        Ok(replayed)
    }

    /// Milestone 1: Commit an arbitrary strictly-increasing accepted topological SpecTree path
    /// `accepted_path[0..path_len]` (`accepted_path[0] == 0`):
    ///   1. Single-launch KDA deferred-journal compaction + `conv_{q,k,v}` restore across all `n_kda` layers.
    ///   2. Overwrite-safe multi-layer MLA KV + DSA indexer compaction (skipped when path is `0..path_len`).
    ///   3. Single-launch `kpool = 4` pool rebuild for newly completed 4-token pools.
    ///   4. Optional in-place compaction of drafter `taps_bf16` rows so `inject_ctx` stays contiguous.
    pub fn commit_tree_path(
        &self,
        state: &mut Glm53SequenceState,
        sc: &mut Glm53Scratch,
        verify_start: usize,
        accepted_path: &[usize],
        taps_compact: Option<(u64, usize)>,
    ) -> Result<()> {
        let plen = accepted_path.len();
        ensure!(
            plen >= 1 && plen <= MAX_TREE_GLM53 && accepted_path[0] == 0,
            "commit_tree_path: invalid accepted_path {accepted_path:?}"
        );
        for k in 1..plen {
            ensure!(
                accepted_path[k] > accepted_path[k - 1] && accepted_path[k] < MAX_TREE_GLM53,
                "commit_tree_path: path must be strictly increasing topological indices: {accepted_path:?}"
            );
        }
        let non_identity = accepted_path.iter().enumerate().any(|(k, &n)| n != k);
        {
            let pbuf = sc.tree_commit_path_dev.as_mut_slice();
            for (k, &n) in accepted_path.iter().enumerate() {
                pbuf[k] = n as i32;
            }
        }
        fence(Ordering::Release);

        // 1. KDA deferred-journal compaction + conv1d state commit across all `n_kda` layers
        if state.n_kda > 0 {
            let c_loc = self.weights.shard.kda_channels_local();
            self.kernels.launch(
                "glm53_kda_commit_tree_path_all",
                (state.n_kda as u32, ((c_loc + 255) / 256) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.j_sk_slab))
                    .v(dp(&sc.j_sg_slab))
                    .v(dp(&sc.j_delta_slab))
                    .v(dp(&state.kda_q_conv_ptrs))
                    .v(dp(&state.kda_k_conv_ptrs))
                    .v(dp(&state.kda_v_conv_ptrs))
                    .v(dp(&sc.snap_q_slab))
                    .v(dp(&sc.snap_k_slab))
                    .v(dp(&sc.snap_v_slab))
                    .v(dp(&sc.tree_commit_path_dev))
                    .v(state.kda_j_len as i32)
                    .v(plen as i32)
                    .v(state.n_kda as i32)
                    .v(c_loc as i32)
                    .v(KDA_JOURNAL_CAP as i32)
                    .v(MAX_VERIFY_GLM53 as i32),
            )?;
            state.kda_j_len += plen;
            let flush_thr = kda_jflush_threshold();
            if state.kda_j_len >= flush_thr || state.kda_j_len + MAX_VERIFY_GLM53 > KDA_JOURNAL_CAP {
                self.flush_kda_journal(state, sc)?;
            }
        }

        // 2. MLA KV + DSA indexer cache compaction across all `n_mla` layers
        if state.n_mla > 0 {
            let idx_ring_mask = if state.mla_has_kpool4 {
                state::idx_kpool_ring_mask(state.max_seq_len)
            } else {
                i32::MAX
            };
            if non_identity {
                let kv_row_bytes: usize = match state.kv_mode {
                    KvMode::Bf16 => 576 * 2,
                    KvMode::Bf12 => 864,
                    KvMode::Fp8 => 128 * 4,
                    KvMode::Nvfp4 => 288,
                };
                self.kernels.launch(
                    "glm53_dsa_compact_tree_rows",
                    (state.n_mla as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&state.mla_kv_ptrs))
                        .v(dp(&sc.tree_commit_path_dev))
                        .v(plen as i32)
                        .v(verify_start as i32)
                        .v(kv_row_bytes as i32)
                        .v(state.n_mla as i32)
                        .v(i32::MAX),
                )?;
                if state.kv_mode == KvMode::Fp8 {
                    self.kernels.launch(
                        "glm53_dsa_compact_tree_rows",
                        (state.n_mla as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&state.mla_kv_sc_ptrs))
                            .v(dp(&sc.tree_commit_path_dev))
                            .v(plen as i32)
                            .v(verify_start as i32)
                            .v(4i32)
                            .v(state.n_mla as i32)
                            .v(i32::MAX),
                    )?;
                }
                if matches!(state.kv_mode, KvMode::Fp8 | KvMode::Nvfp4) && state.mla_has_rope {
                    self.kernels.launch(
                        "glm53_dsa_compact_tree_rows",
                        (state.n_mla as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&state.mla_kv_rope_ptrs))
                            .v(dp(&sc.tree_commit_path_dev))
                            .v(plen as i32)
                            .v(verify_start as i32)
                            .v((64 * 2) as i32)
                            .v(state.n_mla as i32)
                            .v(i32::MAX),
                    )?;
                }
                self.kernels.launch(
                    "glm53_dsa_compact_tree_rows",
                    (state.n_mla as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&state.mla_idx_k_ptrs))
                        .v(dp(&sc.tree_commit_path_dev))
                        .v(plen as i32)
                        .v(verify_start as i32)
                        .v((128 * 2) as i32)
                        .v(state.n_mla as i32)
                        .v(idx_ring_mask),
                )?;
                if state.mla_has_kpool4 {
                    self.kernels.launch(
                        "glm53_dsa_compact_tree_rows",
                        (state.n_mla as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&state.mla_idx_gate_ptrs))
                            .v(dp(&sc.tree_commit_path_dev))
                            .v(plen as i32)
                            .v(verify_start as i32)
                            .v((128 * 2) as i32)
                            .v(state.n_mla as i32)
                            .v(idx_ring_mask),
                    )?;
                }
            }
            if state.mla_has_kpool4 {
                let p0 = verify_start >> 2;
                let p_end = (verify_start + plen) >> 2;
                if p_end > p0 {
                    let n_pools_rebuild = (p_end - p0) as u32;
                    self.kernels.launch(
                        "glm53_dsa_idx_build_kpool_all",
                        (state.n_mla as u32, n_pools_rebuild, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&state.mla_idx_k_ptrs))
                            .v(dp(&state.mla_idx_gate_ptrs))
                            .v(dp(&self.mla_kpool_ape_ptrs))
                            .v(dp(&state.mla_idx_pool_ptrs))
                            .v(verify_start as i32)
                            .v(plen as i32)
                            .v(state.n_mla as i32)
                            .v(idx_ring_mask),
                    )?;
                }
            }
        }

        // 3. Compact drafter `taps_bf16` rows in-place when accepted branch diverges from spine
        if non_identity {
            if let Some((taps_ptr, row_elems)) = taps_compact {
                if taps_ptr != 0 && row_elems > 0 {
                    self.kernels.launch(
                        "glm53_compact_rows_inplace_bf16",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(taps_ptr)
                            .v(dp(&sc.tree_commit_path_dev))
                            .v(plen as i32)
                            .v(row_elems as i32),
                    )?;
                }
            }
        }

        state.seq_len = verify_start + plen;
        Ok(())
    }

    /// 0-ULP bit-exact rollback after speculative verification of `verify_m` tokens (`[anchor, d_0..d_{K-1}]`)
    /// where `accepted_drafts` (`0..=verify_m - 1`) drafts were accepted!
    /// Leaves `state.seq_len == verify_start + accepted_drafts + 1` (the exact state after `anchor` +
    /// `accepted_drafts`, ready for the next round seeded by the bonus/resample token!).
    pub fn rollback_after_verify(
        &self,
        state: &mut Glm53SequenceState,
        sc: &Glm53Scratch,
        verify_start: usize,
        verify_m: usize,
        accepted_drafts: usize,
    ) -> Result<()> {
        let kept = accepted_drafts + 1; // anchor + accepted_drafts
        ensure!(kept <= verify_m, "kept {kept} > verify_m {verify_m}");
        state.seq_len = verify_start + kept;
        state.mtp_seq_len = state.mtp_seq_len.min(state.seq_len);
        if state.n_kda > 0 {
            if kept < verify_m {
                // Wave 7A-2: Only restore tiny conv1d state (~1.6 MB = ~15 us); `rec_s` stays untouched!
                let c_loc = self.weights.shard.kda_channels_local();
                self.kernels.launch(
                    "glm53_kda_conv_restore_all",
                    (state.n_kda as u32, ((c_loc + 255) / 256) as u32, 3),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&state.kda_q_conv_ptrs))
                        .v(dp(&state.kda_k_conv_ptrs))
                        .v(dp(&state.kda_v_conv_ptrs))
                        .v(dp(&sc.snap_q_slab))
                        .v(dp(&sc.snap_k_slab))
                        .v(dp(&sc.snap_v_slab))
                        .v(state.n_kda as i32)
                        .v(c_loc as i32)
                        .v(MAX_VERIFY_GLM53 as i32)
                        .v(accepted_drafts as i32),
                )?;
            }
            state.kda_j_len += kept;
            let flush_thr = kda_jflush_threshold();
            if state.kda_j_len >= flush_thr || state.kda_j_len + MAX_VERIFY_GLM53 > KDA_JOURNAL_CAP {
                self.flush_kda_journal(state, sc)?;
            }
        }
        Ok(())
    }

    /// Wave 7B-2: Packed Multi-Slot KDA Attention (`B` active slots, `M_tot <= MAX_VERIFY_GLM53`).
    /// Runs ALL dense projections (`q/k/v`, `f_a/g_a/b`, `f_b`, `g_b`, `o_proj`) and `o_norm_sigmoid` ONCE
    /// across all `M_tot` rows while isolating each slot's `conv1d` and `rec_s` state cleanly!
    #[allow(clippy::too_many_arguments)]
    fn run_kda_attn_batch(
        &self,
        kw: &KdaWeights,
        layer_idx: usize,
        slots: &[Glm53SequenceState],
        spans: &[(usize, usize, usize, usize, bool)], // (slot_idx, row_off, r_s, p0_s, use_snap)
        x_in_ptr: u64,
        y_out_ptr: u64,
        sc: &Glm53Scratch,
        m_tot: usize,
        l2_pf: Option<&Glm53L2PacedArgs>,
    ) -> Result<()> {
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let shard = &self.weights.shard;
        let h = cfg.hidden_size;
        let nkda_loc = shard.n_kda_heads_local();

        self.run_kda_front_projs(kw, x_in_ptr, sc, m_tot)?;

        let kda_ord0 = match &slots[spans[0].0].layers[layer_idx] {
            LayerState::Kda { kda_ord, .. } => *kda_ord,
            _ => unreachable!("mismatched kda state at layer {layer_idx}"),
        };
        let slot_table_ptr = dp(&sc.kda_batch_slots)
            + (kda_ord0 * MAX_VERIFY_GLM53 * std::mem::size_of::<Glm53KdaBatchSlot>()) as u64;
        k.launch(
            "glm53_kda_batch_fused",
            (nkda_loc as u32, spans.len() as u32, 1),
            (512, 1, 1),
            65_536,
            KArgs::new()
                .v(slot_table_ptr)
                .v(dp(&kw.q_conv1d))
                .v(dp(&kw.k_conv1d))
                .v(dp(&kw.v_conv1d))
                .v(dp(&kw.a_log))
                .v(dp(&kw.dt_bias))
                .v(dp(&kw.o_norm))
                .v(dp(&sc.kda_j_len_dev))
                .v(spans.len() as i32)
                .v(nkda_loc as i32)
                .v(cfg.linear_gate_lower_bound)
                .v(cfg.rms_norm_eps),
        )?;
        k.linear_forward(&kw.o_proj, dp(&sc.kda_out), y_out_ptr, dp(&sc.a_h128), dp(&sc.c_raw), m_tot, "glm53_kda_o")?;
        self.all_reduce_bf16_paced(y_out_ptr, sc, m_tot * h, l2_pf)
    }

    /// Wave 7B-2: Packed Multi-Slot MLA Attention (`B` active slots, `M_tot <= MAX_VERIFY_GLM53`).
    /// Runs ALL dense projections (`q_a`, `kv_a`, `q_b`, `indexer.*`, `W_uk`, `W_uv`, `o_proj`) ONCE across
    /// all `M_tot` rows while keeping every slot's MLA KV & indexer caches strictly isolated!
    #[allow(clippy::too_many_arguments)]
    fn run_mla_attn_batch(
        &self,
        mw: &MlaWeights,
        layer_idx: usize,
        slots: &[Glm53SequenceState],
        spans: &[(usize, usize, usize, usize, bool)],
        x_in_ptr: u64,
        y_out_ptr: u64,
        sc: &Glm53Scratch,
        m_tot: usize,
        capturing: bool,
        l2_pf: Option<&Glm53L2PacedArgs>,
    ) -> Result<()> {
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let shard = &self.weights.shard;
        let h = cfg.hidden_size;
        let nh_loc = shard.n_heads_local();
        let q_lora = cfg.q_lora_rank;
        let kv_a_stride = mw.kv_a_proj.n_out();
        let cpos_ptr = dp(&sc.cache_pos_dev);
        let kvl_ptr = dp(&sc.kv_lens_dev);
        let scale = 1.0f32 / (cfg.qk_head_dim as f32).sqrt();

        // 1. Batched front dense projections across all `m_tot` rows
        k.linear_pair2_on(
            k.stream,
            &mw.q_a_proj,
            dp(&sc.q_lora_buf),
            &mw.kv_a_proj,
            dp(&sc.kv_a_raw),
            x_in_ptr,
            dp(&sc.a_h128),
            dp(&sc.c_raw),
            m_tot,
            "glm53_mla_qa",
            "glm53_mla_kva",
        )?;
        k.launch(
            "glm53_rmsnorm_bf16",
            (m_tot as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.q_lora_buf))
                .v(dp(&mw.q_a_norm))
                .v(dp(&sc.q_lora_norm))
                .v(m_tot as i32)
                .v(q_lora as i32)
                .v(cfg.rms_norm_eps),
        )?;
        k.linear_forward(&mw.q_b_proj, dp(&sc.q_lora_norm), dp(&sc.q_full), dp(&sc.a_h128), dp(&sc.c_raw), m_tot, "glm53_mla_qb")?;
        if mw.has_rope {
            k.launch(
                "glm53_mla_rope_q_interleave",
                (nh_loc as u32, m_tot as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.q_full))
                    .v(cpos_ptr)
                    .v(m_tot as i32)
                    .v(nh_loc as i32)
                    .v(cfg.rope_theta),
            )?;
        }

        if let Some(ix) = &mw.indexer {
            k.linear_forward(&ix.wq_b, dp(&sc.q_lora_norm), dp(&sc.idx_q), dp(&sc.a_h128), dp(&sc.c_raw), m_tot, "glm53_dsa_wqb")?;
            if mw.kpool == 4 {
                let gate_w = ix.kpool_gate.as_ref().expect("kpool_gate");
                k.linear_triple3_on(
                    k.stream,
                    &ix.wk,
                    dp(&sc.idx_wk),
                    &ix.weights_proj,
                    dp(&sc.idx_hw_bf16),
                    gate_w,
                    dp(&sc.idx_gate),
                    x_in_ptr,
                    dp(&sc.a_h128),
                    dp(&sc.c_raw),
                    m_tot,
                    "glm53_dsa_wk",
                    "glm53_dsa_wproj",
                    "glm53_dsa_kpool_gate",
                )?;
            } else {
                k.linear_pair2_on(
                    k.stream,
                    &ix.wk,
                    dp(&sc.idx_wk),
                    &ix.weights_proj,
                    dp(&sc.idx_hw_bf16),
                    x_in_ptr,
                    dp(&sc.a_h128),
                    dp(&sc.c_raw),
                    m_tot,
                    "glm53_dsa_wk",
                    "glm53_dsa_wproj",
                )?;
            }
        }

        // 2. Batched W_uk Q absorption across all `m_tot` rows
        if m_tot >= 2 {
            k.launch(
                "glm53_mla_absorb_q_tc",
                ((nh_loc * 8) as u32, ((m_tot + 15) / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.q_full))
                    .v(dp(&mw.w_uk))
                    .v(dp(&sc.q_abs))
                    .v(m_tot as i32)
                    .v(nh_loc as i32)
                    .v(cfg.qk_nope_head_dim as i32),
            )?;
        } else {
            k.launch(
                "glm53_mla_absorb_q",
                ((nh_loc * 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.q_full))
                    .v(dp(&mw.w_uk))
                    .v(dp(&sc.q_abs))
                    .v(m_tot as i32)
                    .v(nh_loc as i32)
                    .v(cfg.qk_nope_head_dim as i32),
            )?;
        }

        // 3. Per-slot KV store, DSA indexer selection, and Split-KV FlashMLA attention
        for &(slot_idx, row_off, r_s, p0_s, _) in spans {
            let mc = match &slots[slot_idx].layers[layer_idx] {
                LayerState::Mla(mc) => mc,
                _ => unreachable!("mismatched mla state at layer {layer_idx}"),
            };
            let cpos_sub = cpos_ptr + (row_off * 4) as u64;
            let kvl_sub = kvl_ptr + (row_off * 4) as u64;
            let kv_raw_sub = dp(&sc.kv_a_raw) + (row_off * kv_a_stride * 2) as u64;

            if mc.is_nvfp4() {
                k.launch(
                    "glm53_mla_prep_kv_nvfp4",
                    (r_s as u32, 1, 1),
                    (512, 1, 1),
                    0,
                    KArgs::new()
                        .v(kv_raw_sub)
                        .v(dp(&mw.kv_a_norm))
                        .v(mc.kv_nvfp4_ptr())
                        .v(mc.kv_rope_bf16_ptr())
                        .v(cpos_sub)
                        .v(cpos_sub)
                        .v(r_s as i32)
                        .v(kv_a_stride as i32)
                        .v(if mw.has_rope { 64i32 } else { 0i32 })
                        .v(cfg.rope_theta)
                        .v(cfg.rms_norm_eps),
                )?;
            } else if mc.is_fp8() {
                k.launch(
                    "glm53_mla_prep_kv_fp8",
                    (r_s as u32, 1, 1),
                    (512, 1, 1),
                    0,
                    KArgs::new()
                        .v(kv_raw_sub)
                        .v(dp(&mw.kv_a_norm))
                        .v(mc.kv_fp8_u32_ptr())
                        .v(mc.kv_fp8_sc_ptr())
                        .v(mc.kv_rope_bf16_ptr())
                        .v(cpos_sub)
                        .v(cpos_sub)
                        .v(r_s as i32)
                        .v(kv_a_stride as i32)
                        .v(if mw.has_rope { 64i32 } else { 0i32 })
                        .v(cfg.rope_theta)
                        .v(cfg.rms_norm_eps),
                )?;
            } else {
                k.launch(
                    "glm53_mla_prep_kv",
                    (r_s as u32, 1, 1),
                    (512, 1, 1),
                    0,
                    KArgs::new()
                        .v(kv_raw_sub)
                        .v(dp(&mw.kv_a_norm))
                        .v(mc.kv_bf16_ptr())
                        .v(mc.kv_bf12_ptr())
                        .v(cpos_sub)
                        .v(cpos_sub)
                        .v(r_s as i32)
                        .v(kv_a_stride as i32)
                        .v(if mw.has_rope { 64i32 } else { 0i32 })
                        .v(cfg.rope_theta)
                        .v(cfg.rms_norm_eps),
                )?;
            }

            let max_kv_s = p0_s + r_s;
            let sel_idx_sub = dp(&sc.sel_indices) + (row_off * SEL_STRIDE * 4) as u64;
            let sel_cnt_sub = dp(&sc.sel_counts) + (row_off * 4) as u64;
            if let Some(ix) = &mw.indexer {
                let idx_k_ptr = dp(mc.idx_k_cache.as_ref().expect("full_indexer idx_k_cache"));
                if mw.kpool == 4 {
                    let ape = ix.kpool_ape.as_ref().expect("kpool_ape");
                    let gate_cache_ptr = dp(mc.idx_gate_cache.as_ref().expect("idx_gate_cache"));
                    let pool_cache_ptr = dp(mc.idx_pool_cache.as_ref().expect("idx_pool_cache"));
                    let ring_mask = mc
                        .idx_k_cache
                        .as_ref()
                        .map(|b| (b.len() / 128).saturating_sub(1) as i32)
                        .unwrap_or(i32::MAX);
                    k.launch(
                        "glm53_dsa_idx_prep_kpool_tok",
                        (r_s as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.idx_wk) + (row_off * 128 * 2) as u64)
                            .v(dp(&sc.idx_gate) + (row_off * 128 * 2) as u64)
                            .v(dp(&ix.k_norm_w))
                            .v(dp(&ix.k_norm_b))
                            .v(dp(&sc.idx_hw_bf16) + (row_off * 32 * 2) as u64)
                            .v(dp(&sc.idx_hw_f32) + (row_off * 32 * 4) as u64)
                            .v(idx_k_ptr)
                            .v(gate_cache_ptr)
                            .v(cpos_sub)
                            .v(r_s as i32)
                            .v(1e-6f32)
                            .v(ring_mask),
                    )?;
                    let max_touched_pools = (r_s + 7) / 4 + 1;
                    k.launch(
                        "glm53_dsa_idx_build_kpool",
                        (max_touched_pools as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(idx_k_ptr)
                            .v(gate_cache_ptr)
                            .v(dp(ape))
                            .v(pool_cache_ptr)
                            .v(cpos_sub)
                            .v(r_s as i32)
                            .v(ring_mask),
                    )?;
                    let n_pools_upper = (max_kv_s / 4).max(1);
                    let score_gx = if capturing { 128u32 } else { ((n_pools_upper + 31) / 32).clamp(1, 128) as u32 };
                    k.launch(
                        "glm53_dsa_idx_score_tc",
                        (score_gx, ((r_s + 15) / 16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.idx_q) + (row_off * 32 * 128 * 2) as u64)
                            .v(dp(&sc.idx_hw_f32) + (row_off * 32 * 4) as u64)
                            .v(pool_cache_ptr)
                            .v(kvl_sub)
                            .v(dp(&sc.idx_scores))
                            .v(r_s as i32)
                            .v(sc.score_stride as i32)
                            .v(4i32),
                    )?;
                    self.launch_dsa_select_topk(
                        sc,
                        kvl_sub,
                        sel_idx_sub,
                        sel_cnt_sub,
                        r_s,
                        n_pools_upper,
                        4,
                        cfg.index_topk,
                    )?;
                } else {
                    k.launch(
                        "glm53_dsa_idx_prep_moe",
                        (r_s as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.idx_wk) + (row_off * 128 * 2) as u64)
                            .v(dp(&ix.k_norm_w))
                            .v(dp(&ix.k_norm_b))
                            .v(dp(&sc.idx_q) + (row_off * 32 * 128 * 2) as u64)
                            .v(dp(&sc.idx_hw_bf16) + (row_off * 32 * 2) as u64)
                            .v(dp(&sc.idx_hw_f32) + (row_off * 32 * 4) as u64)
                            .v(idx_k_ptr)
                            .v(cpos_sub)
                            .v(cpos_sub)
                            .v(r_s as i32)
                            .v(cfg.rope_theta)
                            .v(1e-6f32),
                    )?;
                    let score_gx = if capturing { 128u32 } else { ((max_kv_s + 31) / 32).clamp(1, 128) as u32 };
                    k.launch(
                        "glm53_dsa_idx_score_tc",
                        (score_gx, ((r_s + 15) / 16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.idx_q) + (row_off * 32 * 128 * 2) as u64)
                            .v(dp(&sc.idx_hw_f32) + (row_off * 32 * 4) as u64)
                            .v(idx_k_ptr)
                            .v(kvl_sub)
                            .v(dp(&sc.idx_scores))
                            .v(r_s as i32)
                            .v(sc.score_stride as i32)
                            .v(1i32),
                    )?;
                    self.launch_dsa_select_topk(
                        sc,
                        kvl_sub,
                        sel_idx_sub,
                        sel_cnt_sub,
                        r_s,
                        max_kv_s,
                        1,
                        cfg.index_topk,
                    )?;
                }
            }

            let split_k_s = Self::choose_split_k(max_kv_s, r_s);
            let q_abs_sub = dp(&sc.q_abs) + (row_off * nh_loc * 576 * 4) as u64;
            let o_lat_sub = dp(&sc.o_lat) + (row_off * nh_loc * 512 * 4) as u64;
            if mc.is_nvfp4() {
                k.launch(
                    "glm53_mla_sparse_attn_tc_nvfp4_split",
                    (((nh_loc + 15) / 16) as u32, r_s as u32, split_k_s as u32),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(q_abs_sub)
                        .v(mc.kv_nvfp4_ptr())
                        .v(mc.kv_rope_bf16_ptr())
                        .v(sel_idx_sub)
                        .v(sel_cnt_sub)
                        .v(dp(&sc.split_o))
                        .v(dp(&sc.split_ml))
                        .v(r_s as i32)
                        .v(nh_loc as i32)
                        .v(SEL_STRIDE as i32)
                        .v(split_k_s as i32)
                        .v(if mw.has_rope { 1i32 } else { 0i32 })
                        .v(scale),
                )?;
            } else if mc.is_fp8() {
                k.launch(
                    "glm53_mla_sparse_attn_tc_fp8_split",
                    (((nh_loc + 15) / 16) as u32, r_s as u32, split_k_s as u32),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(q_abs_sub)
                        .v(mc.kv_fp8_u32_ptr())
                        .v(mc.kv_fp8_sc_ptr())
                        .v(mc.kv_rope_bf16_ptr())
                        .v(sel_idx_sub)
                        .v(sel_cnt_sub)
                        .v(dp(&sc.split_o))
                        .v(dp(&sc.split_ml))
                        .v(r_s as i32)
                        .v(nh_loc as i32)
                        .v(SEL_STRIDE as i32)
                        .v(split_k_s as i32)
                        .v(if mw.has_rope { 1i32 } else { 0i32 })
                        .v(scale),
                )?;
            } else {
                k.launch(
                    "glm53_mla_sparse_attn_tc_split",
                    (((nh_loc + 15) / 16) as u32, r_s as u32, split_k_s as u32),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(q_abs_sub)
                        .v(mc.kv_bf16_ptr())
                        .v(mc.kv_bf12_ptr())
                        .v(sel_idx_sub)
                        .v(sel_cnt_sub)
                        .v(dp(&sc.split_o))
                        .v(dp(&sc.split_ml))
                        .v(r_s as i32)
                        .v(nh_loc as i32)
                        .v(SEL_STRIDE as i32)
                        .v(split_k_s as i32)
                        .v(if mw.has_rope { 1i32 } else { 0i32 })
                        .v(scale),
                )?;
            }
            k.launch(
                "glm53_mla_sparse_attn_reduce",
                (nh_loc as u32, r_s as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.split_o))
                    .v(dp(&sc.split_ml))
                    .v(o_lat_sub)
                    .v(r_s as i32)
                    .v(nh_loc as i32)
                    .v(split_k_s as i32),
            )?;
        }

        // 4. Batched W_uv + O_proj across all `m_tot` rows
        if m_tot >= 2 {
            k.launch(
                "glm53_mla_project_v_tc",
                ((nh_loc * 4) as u32, ((m_tot + 15) / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.o_lat))
                    .v(dp(&mw.w_uv))
                    .v(dp(&sc.mla_v_out))
                    .v(m_tot as i32)
                    .v(nh_loc as i32),
            )?;
        } else {
            k.launch(
                "glm53_mla_project_v",
                ((nh_loc * 64) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.o_lat))
                    .v(dp(&mw.w_uv))
                    .v(dp(&sc.mla_v_out))
                    .v(m_tot as i32)
                    .v(nh_loc as i32),
            )?;
        }
        k.linear_forward(&mw.o_proj, dp(&sc.mla_v_out), y_out_ptr, dp(&sc.a_h128), dp(&sc.c_raw), m_tot, "glm53_mla_o")?;
        self.all_reduce_bf16_paced(y_out_ptr, sc, m_tot * h, l2_pf)
    }

    /// Wave 7B-2: Packed Multi-Slot Decode / Speculative Verify (`B` active slots, `sum(r_s) <= MAX_VERIFY_GLM53`).
    /// Amortizes ALL dense weights, MoE weights, mHC, and `lm_head` across all active slots in ONE forward pass,
    /// producing bit-exact per-slot logits in `sc.logits_local [m_tot, vocab_local]`!
    /// Returns `(Vec<(row_off, len)>, graph_replayed)` for each entry in `steps`.
    pub fn forward_decode_batch(
        &mut self,
        slots: &mut [Glm53SequenceState],
        sc: &mut Glm53Scratch,
        steps: &[BatchSlotStep],
        taps: Option<TapRequest<'_>>,
    ) -> Result<(Vec<(usize, usize)>, bool)> {
        ensure!(!steps.is_empty(), "forward_decode_batch: empty steps");
        self.xport.check("forward_decode_batch")?;
        crate::l2_pin::set_persisting_l2_phase(&self.dev, true);
        let mut m_tot = 0usize;
        for (i, s) in steps.iter().enumerate() {
            ensure!(s.slot_idx < slots.len(), "batch slot_idx {} >= {}", s.slot_idx, slots.len());
            ensure!(!s.tok_ids.is_empty(), "batch step {i} empty tok_ids");
            for j in 0..i {
                ensure!(steps[j].slot_idx != s.slot_idx, "duplicate slot_idx {} in batch", s.slot_idx);
            }
            ensure!(
                slots[s.slot_idx].seq_len + s.tok_ids.len() <= slots[s.slot_idx].max_seq_len,
                "batch slot {} exceeds max_seq_len {}",
                s.slot_idx,
                slots[s.slot_idx].max_seq_len
            );
            m_tot += s.tok_ids.len();
        }
        ensure!(
            m_tot <= MAX_VERIFY_GLM53,
            "forward_decode_batch m_tot={m_tot} > MAX_VERIFY_GLM53 ({MAX_VERIFY_GLM53})"
        );

        // Flush any pending single-slot deferred KDA journal before sharing `sc.j_*_slab` across slots
        for s in steps {
            if slots[s.slot_idx].kda_j_len > 0 {
                self.flush_kda_journal(&mut slots[s.slot_idx], sc)?;
            }
        }
        // Sync before mutating zero-copy `MappedBuf` inputs (skipped when already synced by logits readback!)
        self.kernels.sync_if_dirty()?;

        let mut spans: Vec<(usize, usize, usize, usize, bool)> = Vec::with_capacity(steps.len());
        let mut row_ranges: Vec<(usize, usize)> = Vec::with_capacity(steps.len());
        {
            let tid_s = sc.tok_ids_dev.as_mut_slice();
            let cpos_s = sc.cache_pos_dev.as_mut_slice();
            let kvl_s = sc.kv_lens_dev.as_mut_slice();
            let mut off = 0usize;
            for s in steps {
                let p0 = slots[s.slot_idx].seq_len;
                let r_s = s.tok_ids.len();
                for j in 0..r_s {
                    tid_s[off + j] = s.tok_ids[j] as i32;
                    cpos_s[off + j] = (p0 + j) as i32;
                    kvl_s[off + j] = (p0 + j + 1) as i32;
                }
                spans.push((s.slot_idx, off, r_s, p0, s.record_snap && r_s > 1));
                row_ranges.push((off, r_s));
                off += r_s;
            }
            sc.kda_j_len_dev.as_mut_slice()[0] = 0;
        }
        // Populate CUDA-graph-safe per-layer KDA batch descriptor table while stream is idle.
        if sc.n_kda > 0 {
            let c_loc = self.weights.shard.kda_channels_local();
            let nkda_loc = self.weights.shard.n_kda_heads_local();
            let xq_base = dp(&sc.kda_xq);
            let xk_base = dp(&sc.kda_xk);
            let xv_base = dp(&sc.kda_xv);
            let fb_base = dp(&sc.kda_fb);
            let gb_base = dp(&sc.kda_gb);
            let beta_base = dp(&sc.kda_beta);
            let out_base = dp(&sc.kda_out);
            let sq_slab = dp(&sc.snap_q_slab);
            let sk_slab = dp(&sc.snap_k_slab);
            let sv_slab = dp(&sc.snap_v_slab);
            let jsk_slab = dp(&sc.j_sk_slab);
            let jsg_slab = dp(&sc.j_sg_slab);
            let jdel_slab = dp(&sc.j_delta_slab);
            let batch_tbl = sc.kda_batch_slots.as_mut_slice();
            for (l, lw) in self.weights.layers.iter().enumerate() {
                if !matches!(lw.attn, LayerAttnWeights::Kda(_)) {
                    continue;
                }
                for (bi, &(slot_idx, row_off, r_s, _, use_snap)) in spans.iter().enumerate() {
                    let (kda_ord, st) = match &slots[slot_idx].layers[l] {
                        LayerState::Kda { kda_ord, st } => (*kda_ord, st),
                        _ => unreachable!("mismatched kda state at layer {l}"),
                    };
                    let rc_b = (row_off * c_loc * 2) as u64;
                    let rb_b = (row_off * nkda_loc * 2) as u64;
                    let (snap_q, snap_k, snap_v, j_sk, j_sg, j_delta) = if use_snap {
                        let s_off = ((kda_ord * MAX_VERIFY_GLM53 + row_off) * 3 * c_loc * 2) as u64;
                        let j_off = ((kda_ord * KDA_JOURNAL_CAP + row_off) * c_loc * 4) as u64;
                        (
                            sq_slab + s_off,
                            sk_slab + s_off,
                            sv_slab + s_off,
                            jsk_slab + j_off,
                            jsg_slab + j_off,
                            jdel_slab + j_off,
                        )
                    } else {
                        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64)
                    };
                    batch_tbl[kda_ord * MAX_VERIFY_GLM53 + bi] = Glm53KdaBatchSlot {
                        xq: xq_base + rc_b,
                        xk: xk_base + rc_b,
                        xv: xv_base + rc_b,
                        fb: fb_base + rc_b,
                        gb: gb_base + rc_b,
                        beta: beta_base + rb_b,
                        sq_st: dp(&st.q_conv),
                        sk_st: dp(&st.k_conv),
                        sv_st: dp(&st.v_conv),
                        rec_s: dp(&st.rec_s),
                        out: out_base + rc_b,
                        snap_q,
                        snap_k,
                        snap_v,
                        j_sk,
                        j_sg,
                        j_delta,
                        m_rows: r_s as i32,
                        use_journal: i32::from(use_snap),
                    };
                }
            }
        }
        fence(Ordering::Release);

        let stream = self.kernels.stream;
        let can_graph = self.graphs.enabled && self.xport.is_graph_safe();
        let bg_key = (
            spans
                .iter()
                .map(|&(slot_idx, _, r_s, p0_s, use_snap)| {
                    (
                        slots[slot_idx].state_tag(),
                        r_s,
                        Self::choose_split_k(p0_s + r_s, r_s),
                        use_snap,
                        self.uses_mcta_for_rows(p0_s + r_s, r_s),
                    )
                })
                .collect::<Vec<_>>(),
            taps.is_some(),
        );
        let eng_ptr: *const Self = self;
        let slots_ref: &[Glm53SequenceState] = slots;
        let sc_ref: &Glm53Scratch = sc;
        let replayed = self.graphs.run_or_capture_batch(stream, can_graph, bg_key, || {
            // SAFETY: `self.graphs` is disjoint from `self.kernels`, `self.weights`, and `self.xport`.
            let me = unsafe { &*eng_ptr };
            let k = me.kernels;
            let cfg = &me.weights.cfg;
            let shard = &me.weights.shard;
            let h = cfg.hidden_size;

            k.launch(
                "glm53_embed_gather_bf16",
                (m_tot as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&me.weights.embed_tokens))
                    .v(dp(&sc_ref.tok_ids_dev))
                    .v(dp(&sc_ref.h_cur))
                    .v(m_tot as i32)
                    .v(h as i32)
                    .v(shard.v0 as i32)
                    .v(shard.v1 as i32),
            )?;
            me.all_reduce_bf16(dp(&sc_ref.h_cur), sc_ref, m_tot * h)?;

            if cfg.mhc {
                let tot = m_tot * h;
                k.launch(
                    "glm53_mhc_expand_bf16",
                    (((tot + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc_ref.h_cur))
                        .v(dp(&sc_ref.streams))
                        .v(m_tot as i32)
                        .v(h as i32),
                )?;
            }

            let n_layers = me.weights.layers.len();
            let do_l2_pf = me.xport.world >= 2 && l2_paced_enabled();
            for (l, lw) in me.weights.layers.iter().enumerate() {
                if l > 0 && l % crate::thermal::PASS_EVERY_LAYERS == 0 {
                    crate::thermal::pace_pass(can_graph, || k.sync())?;
                }
                if cfg.mhc {
                    let ma = lw.mhc_attn.as_ref().expect("mhc_attn");
                    k.launch(
                        "glm53_mhc_pre_lin_bf16",
                        (24, m_tot.div_ceil(16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc_ref.streams))
                            .v(dp(&ma.fn_w))
                            .v(dp(&sc_ref.mhc_lin_f32))
                            .v(m_tot as i32)
                            .v((4 * h) as i32),
                    )?;
                    k.launch(
                        "glm53_mhc_pre_sinkhorn_from_lin",
                        (m_tot as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc_ref.streams))
                            .v(dp(&sc_ref.mhc_lin_f32))
                            .v(dp(&ma.base_b))
                            .v(dp(&ma.scale_s))
                            .v(dp(&lw.input_norm))
                            .v(dp(&sc_ref.mhc_post))
                            .v(dp(&sc_ref.mhc_comb))
                            .v(dp(&sc_ref.mhc_collapsed))
                            .v(dp(&sc_ref.h_norm))
                            .v(m_tot as i32)
                            .v(h as i32)
                            .v(cfg.hc_sinkhorn_iters as i32)
                            .v(cfg.rms_norm_eps)
                            .v(cfg.hc_eps),
                    )?;
                } else {
                    k.launch(
                        "glm53_rmsnorm_bf16",
                        (m_tot as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc_ref.h_cur))
                            .v(dp(&lw.input_norm))
                            .v(dp(&sc_ref.h_norm))
                            .v(m_tot as i32)
                            .v(h as i32)
                            .v(cfg.rms_norm_eps),
                    )?;
                }

                let attn_pf = if do_l2_pf {
                    let mut ranges = [(0u64, 0usize); 6];
                    let mut nr = 0usize;
                    match &lw.mlp {
                        LayerMlpWeights::Dense(dw) => {
                            ranges[nr] = dw.gate_proj.raw_weight_range(); nr += 1;
                            ranges[nr] = dw.up_proj.raw_weight_range(); nr += 1;
                            ranges[nr] = dw.down_proj.raw_weight_range(); nr += 1;
                        }
                        LayerMlpWeights::Moe(mw) => {
                            ranges[nr] = mw.router_gate.raw_weight_range(); nr += 1;
                            ranges[nr] = mw.shared.gate_proj.raw_weight_range(); nr += 1;
                            ranges[nr] = mw.shared.up_proj.raw_weight_range(); nr += 1;
                            ranges[nr] = mw.shared.down_proj.raw_weight_range(); nr += 1;
                        }
                    }
                    Some(Glm53L2PacedArgs::from_ranges(&ranges[..nr], L2_PACED_BUDGET_BYTES))
                } else {
                    None
                };
                let mlp_pf = if do_l2_pf {
                    let mut ranges = [(0u64, 0usize); 6];
                    let mut nr = 0usize;
                    if l + 1 < n_layers {
                        match &me.weights.layers[l + 1].attn {
                            LayerAttnWeights::Kda(kw) => {
                                ranges[nr] = kw.q_proj.raw_weight_range(); nr += 1;
                                ranges[nr] = kw.k_proj.raw_weight_range(); nr += 1;
                                ranges[nr] = kw.v_proj.raw_weight_range(); nr += 1;
                                ranges[nr] = kw.f_a_proj.raw_weight_range(); nr += 1;
                                ranges[nr] = kw.f_b_proj.raw_weight_range(); nr += 1;
                            }
                            LayerAttnWeights::Mla(mw) => {
                                ranges[nr] = mw.q_a_proj.raw_weight_range(); nr += 1;
                                ranges[nr] = mw.kv_a_proj.raw_weight_range(); nr += 1;
                                ranges[nr] = mw.q_b_proj.raw_weight_range(); nr += 1;
                            }
                        }
                    } else {
                        ranges[nr] = me.weights.lm_head.raw_weight_range(); nr += 1;
                    }
                    Some(Glm53L2PacedArgs::from_ranges(&ranges[..nr], L2_PACED_BUDGET_BYTES))
                } else {
                    None
                };

                let x_resid_ptr = if cfg.mhc {
                    dp(&sc_ref.mhc_collapsed)
                } else {
                    dp(&sc_ref.h_cur)
                };
                me.maybe_launch_tier_lookahead(lw, sc_ref, x_resid_ptr, m_tot)?;

                match &lw.attn {
                    LayerAttnWeights::Kda(kw) => {
                        me.run_kda_attn_batch(
                            kw,
                            l,
                            slots_ref,
                            &spans,
                            dp(&sc_ref.h_norm),
                            dp(&sc_ref.block_out),
                            sc_ref,
                            m_tot,
                            attn_pf.as_ref(),
                        )?;
                    }
                    LayerAttnWeights::Mla(mw) => {
                        me.run_mla_attn_batch(
                            mw,
                            l,
                            slots_ref,
                            &spans,
                            dp(&sc_ref.h_norm),
                            dp(&sc_ref.block_out),
                            sc_ref,
                            m_tot,
                            can_graph,
                            attn_pf.as_ref(),
                        )?;
                    }
                }

                if cfg.mhc {
                    let pm_tot = if (h & 7) == 0 { m_tot * (h >> 3) } else { m_tot * h };
                    k.launch(
                        "glm53_mhc_post_mix",
                        (((pm_tot + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc_ref.streams))
                            .v(dp(&sc_ref.block_out))
                            .v(dp(&sc_ref.mhc_post))
                            .v(dp(&sc_ref.mhc_comb))
                            .v(m_tot as i32)
                            .v(h as i32),
                    )?;
                    let mf = lw.mhc_ffn.as_ref().expect("mhc_ffn");
                    k.launch(
                        "glm53_mhc_pre_lin_bf16",
                        (24, m_tot.div_ceil(16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc_ref.streams))
                            .v(dp(&mf.fn_w))
                            .v(dp(&sc_ref.mhc_lin_f32))
                            .v(m_tot as i32)
                            .v((4 * h) as i32),
                    )?;
                    k.launch(
                        "glm53_mhc_pre_sinkhorn_from_lin",
                        (m_tot as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc_ref.streams))
                            .v(dp(&sc_ref.mhc_lin_f32))
                            .v(dp(&mf.base_b))
                            .v(dp(&mf.scale_s))
                            .v(dp(&lw.post_attn_norm))
                            .v(dp(&sc_ref.mhc_post))
                            .v(dp(&sc_ref.mhc_comb))
                            .v(dp(&sc_ref.mhc_collapsed))
                            .v(dp(&sc_ref.h_norm))
                            .v(m_tot as i32)
                            .v(h as i32)
                            .v(cfg.hc_sinkhorn_iters as i32)
                            .v(cfg.rms_norm_eps)
                            .v(cfg.hc_eps),
                    )?;
                } else {
                    k.launch(
                        "glm53_bf16_add_inplace",
                        (((m_tot * h + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(dp(&sc_ref.h_cur)).v(dp(&sc_ref.block_out)).v((m_tot * h) as i32),
                    )?;
                    k.launch(
                        "glm53_rmsnorm_bf16",
                        (m_tot as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc_ref.h_cur))
                            .v(dp(&lw.post_attn_norm))
                            .v(dp(&sc_ref.h_norm))
                            .v(m_tot as i32)
                            .v(h as i32)
                            .v(cfg.rms_norm_eps),
                    )?;
                }

                match &lw.mlp {
                    LayerMlpWeights::Dense(dw) => {
                        me.run_dense_mlp(dw, dp(&sc_ref.h_norm), dp(&sc_ref.block_out), sc_ref, m_tot, k.stream)?;
                        me.all_reduce_bf16_paced(dp(&sc_ref.block_out), sc_ref, m_tot * h, mlp_pf.as_ref())?;
                    }
                    LayerMlpWeights::Moe(mw) => {
                        me.run_moe_mlp(mw, dp(&sc_ref.h_norm), dp(&sc_ref.block_out), sc_ref, m_tot, false, mlp_pf.as_ref(), None)?;
                    }
                }

                let tap_match = taps.and_then(|tr| {
                    tr.layer_ids
                        .iter()
                        .position(|&id| id == l)
                        .map(|idx| (tr.dst_ptr, idx as i32, tr.layer_ids.len() as i32))
                });
                if cfg.mhc {
                    let pm_tot = if (h & 7) == 0 { m_tot * (h >> 3) } else { m_tot * h };
                    k.launch(
                        "glm53_mhc_post_mix",
                        (((pm_tot + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc_ref.streams))
                            .v(dp(&sc_ref.block_out))
                            .v(dp(&sc_ref.mhc_post))
                            .v(dp(&sc_ref.mhc_comb))
                            .v(m_tot as i32)
                            .v(h as i32),
                    )?;
                    if let Some((tap_ptr, tap_idx, n_taps)) = tap_match {
                        let tot = m_tot * h;
                        k.launch(
                            "glm53_mhc_collapse_mean_bf16",
                            (((tot + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&sc_ref.streams))
                                .v(tap_ptr)
                                .v(m_tot as i32)
                                .v(h as i32)
                                .v(tap_idx)
                                .v(n_taps),
                        )?;
                    }
                } else {
                    k.launch(
                        "glm53_bf16_add_inplace",
                        (((m_tot * h + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(dp(&sc_ref.h_cur)).v(dp(&sc_ref.block_out)).v((m_tot * h) as i32),
                    )?;
                    if let Some((tap_ptr, tap_idx, n_taps)) = tap_match {
                        let tot = m_tot * h;
                        k.launch(
                            "glm53_drafter_tap_copy_bf16",
                            (((tot + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&sc_ref.h_cur))
                                .v(tap_ptr)
                                .v(m_tot as i32)
                                .v(h as i32)
                                .v(tap_idx)
                                .v(n_taps),
                        )?;
                    }
                }
            }

            if cfg.mhc {
                let tot = m_tot * h;
                k.launch(
                    "glm53_mhc_collapse_mean_bf16",
                    (((tot + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc_ref.streams))
                        .v(dp(&sc_ref.h_cur))
                        .v(m_tot as i32)
                        .v(h as i32)
                        .v(-1i32)
                        .v(0i32),
                )?;
            }
            k.launch(
                "glm53_rmsnorm_bf16",
                (m_tot as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc_ref.h_cur))
                    .v(dp(&me.weights.final_norm))
                    .v(dp(&sc_ref.h_prev))
                    .v(m_tot as i32)
                    .v(h as i32)
                    .v(cfg.rms_norm_eps),
            )?;
            k.linear_forward(
                &me.weights.lm_head,
                dp(&sc_ref.h_prev),
                dp(&sc_ref.logits_local),
                dp(&sc_ref.a_h128),
                dp(&sc_ref.c_raw),
                m_tot,
                "glm53_lm_head",
            )
        })?;
        self.kernels.mark_dirty();

        for &(slot_idx, _, r_s, _, _) in &spans {
            slots[slot_idx].seq_len += r_s;
        }
        Ok((row_ranges, replayed))
    }

    /// Wave 7B-2: 0-ULP bit-exact per-slot rollback & KDA journal commit after `forward_decode_batch`!
    pub fn rollback_batch(
        &self,
        slots: &mut [Glm53SequenceState],
        sc: &Glm53Scratch,
        items: &[BatchRollbackItem],
    ) -> Result<()> {
        let c_loc = self.weights.shard.kda_channels_local();
        for item in items {
            ensure!(item.slot_idx < slots.len(), "rollback_batch slot {} out of bounds", item.slot_idx);
            let kept = item.accepted_drafts + 1;
            ensure!(kept <= item.verify_m, "rollback_batch kept {kept} > verify_m {}", item.verify_m);
            let st = &mut slots[item.slot_idx];
            st.seq_len = item.verify_start + kept;
            if item.had_snap && st.n_kda > 0 {
                if kept < item.verify_m {
                    self.kernels.launch(
                        "glm53_kda_conv_restore_all",
                        (st.n_kda as u32, ((c_loc + 255) / 256) as u32, 3),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&st.kda_q_conv_ptrs))
                            .v(dp(&st.kda_k_conv_ptrs))
                            .v(dp(&st.kda_v_conv_ptrs))
                            .v(dp(&sc.snap_q_slab))
                            .v(dp(&sc.snap_k_slab))
                            .v(dp(&sc.snap_v_slab))
                            .v(st.n_kda as i32)
                            .v(c_loc as i32)
                            .v(MAX_VERIFY_GLM53 as i32)
                            .v((item.row_off + item.accepted_drafts) as i32),
                    )?;
                }
                self.commit_kda_journal_range(st, sc, item.row_off, kept)?;
                st.kda_j_len = 0;
            }
        }
        Ok(())
    }

    /// Run bundled NextN MTP layer (`L78` on `MoeDsa`, `L45` single-stream on `NextFlash`) for `m`
    /// positions starting at `pos_start`, taking `prev_h_ptr [m, H]` (post-`final_norm`) and `next_tokens [m]`,
    /// writing MTP logits into `sc.mtp_logits_local [m, vocab_local]` and updated hidden into `sc.h_prev`!
    pub fn forward_mtp(
        &self,
        state: &mut Glm53SequenceState,
        sc: &mut Glm53Scratch,
        pos_start: usize,
        next_tokens: &[u32],
        prev_h_ptr: u64,
        reuse_last_dsa_sel: bool,
    ) -> Result<()> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(());
        };
        let Some(mtp_mc) = &state.mtp_mla else {
            return Ok(());
        };
        let m = next_tokens.len();
        ensure!(m > 0 && m <= MAX_VERIFY_GLM53, "forward_mtp m={m}");
        crate::l2_pin::set_persisting_l2_phase(&self.dev, true);
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let shard = &self.weights.shard;
        let h = cfg.hidden_size;

        {
            let tid_s = sc.tok_ids_dev.as_mut_slice();
            let cpos_s = sc.cache_pos_dev.as_mut_slice();
            let kvl_s = sc.kv_lens_dev.as_mut_slice();
            for i in 0..m {
                tid_s[i] = next_tokens[i] as i32;
                cpos_s[i] = (pos_start + i) as i32;
                kvl_s[i] = (pos_start + i + 1) as i32;
            }
        }
        fence(Ordering::Release);

        k.launch(
            "glm53_embed_gather_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.weights.embed_tokens))
                .v(dp(&sc.tok_ids_dev))
                .v(dp(&sc.h_cur))
                .v(m as i32)
                .v(h as i32)
                .v(shard.v0 as i32)
                .v(shard.v1 as i32),
        )?;
        self.all_reduce_bf16(dp(&sc.h_cur), sc, m * h)?;

        k.launch(
            "glm53_mtp_concat_norm_bf16",
            (m as u32, 2, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.h_cur))
                .v(prev_h_ptr)
                .v(dp(&mtp.enorm))
                .v(dp(&mtp.hnorm))
                .v(dp(&sc.mtp_concat))
                .v(m as i32)
                .v(h as i32)
                .v(cfg.rms_norm_eps),
        )?;
        k.linear_forward(&mtp.eh_proj, dp(&sc.mtp_concat), dp(&sc.h_cur), dp(&sc.a_h128), dp(&sc.c_raw), m, "glm53_mtp_eh")?;

        k.launch(
            "glm53_rmsnorm_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.h_cur))
                .v(dp(&mtp.input_norm))
                .v(dp(&sc.h_norm))
                .v(m as i32)
                .v(h as i32)
                .v(cfg.rms_norm_eps),
        )?;

        let max_kv_len = pos_start + m;
        let split_k = Self::choose_split_k(max_kv_len, m);
        self.run_mla_attn(
            &mtp.attn,
            mtp_mc,
            dp(&sc.h_norm),
            dp(&sc.block_out),
            sc,
            m,
            max_kv_len,
            split_k,
            false,
            reuse_last_dsa_sel && cfg.index_share_for_mtp_iteration,
            false,
            false,
            false,
            None,
            None,
            0,
        )?;
        k.launch(
            "glm53_bf16_add_inplace",
            (((m * h + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.h_cur)).v(dp(&sc.block_out)).v((m * h) as i32),
        )?;

        k.launch(
            "glm53_rmsnorm_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.h_cur))
                .v(dp(&mtp.post_attn_norm))
                .v(dp(&sc.h_norm))
                .v(m as i32)
                .v(h as i32)
                .v(cfg.rms_norm_eps),
        )?;
        self.run_moe_mlp(&mtp.mlp, dp(&sc.h_norm), dp(&sc.block_out), sc, m, false, None, None)?;
        k.launch(
            "glm53_bf16_add_inplace",
            (((m * h + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.h_cur)).v(dp(&sc.block_out)).v((m * h) as i32),
        )?;

        k.launch(
            "glm53_rmsnorm_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.h_cur))
                .v(dp(&mtp.shared_head_norm))
                .v(dp(&sc.h_prev))
                .v(m as i32)
                .v(h as i32)
                .v(cfg.rms_norm_eps),
        )?;
        // Compute MTP next-token logits ONLY for the final committed row (`m - 1`) into row 0 of
        // `sc.mtp_logits_local`, and stage row `m - 1` of `sc.h_prev` into row 0 so multi-step MTP
        // chaining (`mtp_depth > 1`) and worker `TpOp::GatherTopk { is_mtp: true, rows: 1 }` match 100%!
        let last_h_ptr = dp(&sc.h_prev) + ((m - 1) * h * 2) as u64;
        k.linear_forward(
            &self.weights.lm_head,
            last_h_ptr,
            dp(&sc.mtp_logits_local),
            dp(&sc.a_h128),
            dp(&sc.c_raw),
            1,
            "glm53_mtp_lm_head",
        )?;
        if m > 1 {
            k.dtod_async(dp(&sc.h_prev), last_h_ptr, h * 2)?;
        }
        state.mtp_seq_len = pos_start + m;
        Ok(())
    }

    /// Boot-time CUDA Graph precapture (`ST-GRAPH-001`) on `state`: captures common single-stream
    /// decode/verify shapes (`m = 1..=6` plain & speculative, with optional drafter taps) and warms
    /// MTP + cuBLAS plans before pinning cache entries and resetting `state` to empty.
    pub fn precapture_decode_graphs(
        &mut self,
        state: &mut Glm53SequenceState,
        sc: &mut Glm53Scratch,
        mtp_on: bool,
        taps: Option<TapRequest<'_>>,
    ) -> Result<()> {
        state.reset(self.kernels, &self.weights.shard)?;
        if !self.graphs.enabled || !self.xport.is_graph_safe() {
            crate::l2_pin::set_persisting_l2_phase(&self.dev, false);
            return Ok(());
        }
        let dummy = [1u32, 2, 3, 4, 5, 6];
        state.seq_len = 0;
        let _ = self.forward_decode_or_verify(state, sc, &dummy[..1], false, true, None)?;
        for m in 2usize..=6usize {
            state.seq_len = 0;
            let _ = self.forward_decode_or_verify(state, sc, &dummy[..m], true, true, None)?;
        }
        if let Some(ts) = taps {
            state.seq_len = 0;
            let _ = self.forward_decode_or_verify(state, sc, &dummy[..1], false, true, Some(ts))?;
            for m in 2usize..=6usize {
                state.seq_len = 0;
                let _ = self.forward_decode_or_verify(state, sc, &dummy[..m], true, true, Some(ts))?;
            }
        }
        if mtp_on && self.weights.mtp.is_some() && state.mtp_mla.is_some() {
            state.mtp_seq_len = 0;
            let _ = self.forward_mtp(state, sc, 0, &dummy[..1], dp(&sc.h_prev), false)?;
        }
        self.graphs.pin_all();
        crate::l2_pin::set_persisting_l2_phase(&self.dev, false);
        state.reset(self.kernels, &self.weights.shard)?;
        self.kernels.sync()?;
        Ok(())
    }

    /// Apply JSON Schema FSM bitmasks (`glm53_apply_schema_mask`) on `logits_ptr` (`[rows, vocab_local]`).
    pub fn apply_schema_mask_rows(
        &self,
        sc: &mut Glm53Scratch,
        logits_ptr: u64,
        rows: usize,
        row_masks: &[Option<Vec<u32>>],
    ) -> Result<()> {
        let nw = (self.weights.cfg.vocab_size + 31) / 32;
        let mut any = false;
        let mut words = vec![0u32; rows * nw];
        let mut flags = vec![0i32; rows];
        for (r, m_opt) in row_masks.iter().take(rows).enumerate() {
            if let Some(m) = m_opt {
                any = true;
                flags[r] = 1;
                let cp = m.len().min(nw);
                words[r * nw..r * nw + cp].copy_from_slice(&m[..cp]);
            }
        }
        if !any {
            return Ok(());
        }
        self.dev.htod_sync_copy_into(&words, &mut sc.schema_words_dev.slice_mut(0..rows * nw))?;
        self.dev.htod_sync_copy_into(&flags, &mut sc.schema_flags_dev.slice_mut(0..rows))?;
        let vn = self.weights.shard.vocab_local();
        self.kernels.launch(
            "glm53_apply_schema_mask",
            (((vn + 255) / 256) as u32, rows as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits_ptr)
                .v(dp(&sc.schema_words_dev))
                .v(dp(&sc.schema_flags_dev))
                .v(nw as i32)
                .v(vn as i32)
                .v(self.weights.shard.v0 as i32),
        )
    }

    /// Gather top-64 `(logit, global_id)` pairs per row (`1 <= rows <= MAX_VERIFY_GLM53`) across all TP ranks!
    /// Used by BOTH single-step `T == 0` / `T > 0` sampling AND multi-row lossless Leviathan verification!
    pub fn gather_topk64_rows(
        &self,
        sc: &mut Glm53Scratch,
        logits_ptr: u64,
        rows: usize,
    ) -> Result<Vec<Vec<(f32, u32)>>> {
        let k = self.kernels;
        let shard = &self.weights.shard;
        let vn = shard.vocab_local();
        let k_cands = 64usize;
        let per_rank = rows * k_cands;

        let raw_all: Vec<(f32, i32)> = if shard.world == 1 {
            k.launch(
                "glm53_topk64_bf16",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(logits_ptr)
                    .v(dp(&sc.topk64_val))
                    .v(dp(&sc.topk64_idx))
                    .v(vn as i32)
                    .v(shard.v0 as i32)
                    .v(k_cands as i32),
            )?;
            k.sync()?;
            fence(Ordering::Acquire);
            let my_v = &sc.topk64_val.as_slice()[..per_rank];
            let my_i = &sc.topk64_idx.as_slice()[..per_rank];
            my_v.iter().copied().zip(my_i.iter().copied()).collect()
        } else {
            // Wave 5B (`ST-SAMP-016`): 1-RTT GPU-packed top-64 AllReduce (eliminates dtoh -> CPU pack -> htod!)
            let total_f32 = shard.world * 2 * per_rank;
            k.memset_zero(dp(&sc.sample_gather), total_f32 * 4)?;
            k.launch(
                "glm53_topk64_bf16_packed",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(logits_ptr)
                    .v(dp(&sc.sample_gather))
                    .v(rows as i32)
                    .v(vn as i32)
                    .v(shard.v0 as i32)
                    .v(k_cands as i32)
                    .v(shard.rank as i32),
            )?;
            self.xport.all_reduce(&self.dev, k.stream, dp(&sc.sample_gather), total_f32)?;
            k.sync()?;
            self.xport.check("gather_topk64_rows")?;
            if shard.rank != 0 {
                return Ok(vec![Vec::new(); rows]);
            }
            let red = crate::glm53::gpu::dtoh_subslice(&self.dev, &sc.sample_gather, total_f32)?;
            let mut v = Vec::with_capacity(shard.world * per_rank);
            for r in 0..shard.world {
                let rb = r * 2 * per_rank;
                for j in 0..per_rank {
                    v.push((red[rb + 2 * j], red[rb + 2 * j + 1].to_bits() as i32));
                }
            }
            v
        };

        let mut by_row = vec![Vec::new(); rows];
        for r_idx in 0..rows {
            let mut cands = Vec::with_capacity(shard.world * k_cands);
            for rk in 0..shard.world {
                let off = rk * per_rank + r_idx * k_cands;
                for j in 0..k_cands {
                    let (val, id) = raw_all[off + j];
                    if id >= 0 && (id as usize) < self.weights.cfg.vocab_size && val.is_finite() && val > -1e29 {
                        cands.push((val, id as u32));
                    }
                }
            }
            cands.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            });
            cands.truncate(64);
            by_row[r_idx] = cands;
        }
        Ok(by_row)
    }

    /// Apply OpenAI repetition / frequency / presence penalties to sparse `(logit, id)` candidates
    /// (`family_caps::sampling_penalties_and_min_p` anchor `apply_penalties_sparse`).
    pub fn apply_penalties_sparse(
        cands: &mut [(f32, u32)],
        counts: Option<&HashMap<u32, usize>>,
        extra_seen: &[u32],
        cfg: &RowSampleCfg,
    ) {
        let has_rep = (cfg.repetition_penalty - 1.0).abs() >= 1e-6 && cfg.repetition_penalty > 0.0;
        let has_freq = cfg.frequency_penalty.abs() >= 1e-6;
        let has_pres = cfg.presence_penalty.abs() >= 1e-6;
        if !(has_rep || has_freq || has_pres) {
            return;
        }
        for (val, id) in cands.iter_mut() {
            let mut c = counts.and_then(|m| m.get(id).copied()).unwrap_or(0);
            for &ex in extra_seen {
                if ex == *id {
                    c += 1;
                }
            }
            if c > 0 {
                if has_rep {
                    *val = if *val > 0.0 {
                        *val / cfg.repetition_penalty
                    } else {
                        *val * cfg.repetition_penalty
                    };
                }
                if has_freq {
                    *val -= cfg.frequency_penalty * (c as f32);
                }
                if has_pres {
                    *val -= cfg.presence_penalty;
                }
            }
        }
        cands.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
    }

    /// Gather exact full-vocab FP64 `logsumexp` (at `T = 1.0`, excluding schema-masked `-inf`) and
    /// optional `probe_ids[row]` logit across all TP ranks in a single 16 B/row exchange.
    pub fn gather_log_softmax_stats(
        &self,
        sc: &mut Glm53Scratch,
        logits_ptr: u64,
        rows: usize,
        probe_ids: &[i32],
    ) -> Result<Vec<(f64, Option<f32>)>> {
        let k = self.kernels;
        let shard = &self.weights.shard;
        let vn = shard.vocab_local();
        ensure!(rows >= 1 && rows <= crate::glm53::gpu::MAX_VERIFY_GLM53 && probe_ids.len() == rows);
        sc.topk64_idx.as_mut_slice()[..rows].copy_from_slice(probe_ids);
        fence(Ordering::Release);

        let raw: Vec<f32> = if shard.world == 1 {
            k.launch(
                "glm53_log_softmax_stats_bf16",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(logits_ptr)
                    .v(dp(&sc.topk64_idx))
                    .v(dp(&sc.topk64_val))
                    .v(rows as i32)
                    .v(vn as i32)
                    .v(shard.v0 as i32)
                    .v(0i32),
            )?;
            k.sync()?;
            fence(Ordering::Acquire);
            sc.topk64_val.as_slice()[..rows * 4].to_vec()
        } else {
            let total_f32 = shard.world * rows * 4;
            k.memset_zero(dp(&sc.sample_gather), total_f32 * 4)?;
            k.launch(
                "glm53_log_softmax_stats_bf16",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(logits_ptr)
                    .v(dp(&sc.topk64_idx))
                    .v(dp(&sc.sample_gather))
                    .v(rows as i32)
                    .v(vn as i32)
                    .v(shard.v0 as i32)
                    .v(shard.rank as i32),
            )?;
            self.xport.all_reduce(&self.dev, k.stream, dp(&sc.sample_gather), total_f32)?;
            k.sync()?;
            self.xport.check("gather_log_softmax_stats")?;
            if shard.rank != 0 {
                return Ok(vec![(f64::NAN, None); rows]);
            }
            crate::glm53::gpu::dtoh_subslice(&self.dev, &sc.sample_gather, total_f32)?
        };

        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut shards = Vec::with_capacity(shard.world);
            let mut probe_logit = None;
            for rk in 0..shard.world {
                let base = (rk * rows + r) * 4;
                shards.push((raw[base], raw[base + 1]));
                if raw[base + 3] > 0.5 && raw[base + 2].is_finite() && raw[base + 2] > -1.0e29 {
                    probe_logit = Some(raw[base + 2]);
                }
            }
            let lse = crate::request_opts::merge_lse_shards(&shards);
            out.push((lse, probe_logit));
        }
        Ok(out)
    }

    /// Compute exact full-vocab `TokenLogprob` from GPU `log_softmax` stats + sparse post-penalty top-64,
    /// applying exact FP64 partition-function adjustment when repetition/frequency/presence penalties shifted logits.
    pub fn build_exact_logprob(
        base_lse: f64,
        probe_raw_logit: Option<f32>,
        pre_pen_cands: &[(f32, u32)],
        post_pen_cands: &[(f32, u32)],
        counts: Option<&HashMap<u32, usize>>,
        cfg: &RowSampleCfg,
        chosen_id: u32,
        top_n: usize,
    ) -> crate::request_opts::TokenLogprob {
        let has_rep = (cfg.repetition_penalty - 1.0).abs() >= 1e-6 && cfg.repetition_penalty > 0.0;
        let has_freq = cfg.frequency_penalty.abs() >= 1e-6;
        let has_pres = cfg.presence_penalty.abs() >= 1e-6;
        let any_pen = has_rep || has_freq || has_pres;

        let adj_single = |mut v: f32, id: u32| -> f32 {
            if !any_pen || !v.is_finite() || v <= -1.0e29 {
                return v;
            }
            let c = counts.and_then(|m| m.get(&id).copied()).unwrap_or(0);
            if c > 0 {
                if has_rep {
                    v = if v > 0.0 { v / cfg.repetition_penalty } else { v * cfg.repetition_penalty };
                }
                if has_freq {
                    v -= cfg.frequency_penalty * (c as f32);
                }
                if has_pres {
                    v -= cfg.presence_penalty;
                }
            }
            v
        };

        let mut lse = base_lse;
        if any_pen && base_lse.is_finite() {
            let mut ref_m = base_lse;
            let mut changed: Vec<(f64, f64)> = Vec::new();
            for &(old_v, id) in pre_pen_cands {
                if !old_v.is_finite() || old_v <= -1.0e29 {
                    continue;
                }
                let new_v = adj_single(old_v, id);
                if (new_v - old_v).abs() > 1e-7 {
                    let nf = new_v as f64;
                    if nf > ref_m {
                        ref_m = nf;
                    }
                    changed.push((old_v as f64, nf));
                }
            }
            if !changed.is_empty() {
                let mut z = (base_lse - ref_m).exp();
                for (ov, nv) in changed {
                    z += (nv - ref_m).exp() - (ov - ref_m).exp();
                }
                if z > 0.0 && z.is_finite() {
                    lse = ref_m + z.ln();
                }
            }
        }

        let chosen_logit = post_pen_cands
            .iter()
            .find(|&&(_, id)| id == chosen_id)
            .map(|&(v, _)| v)
            .or_else(|| probe_raw_logit.map(|v| adj_single(v, chosen_id)))
            .unwrap_or(f32::NEG_INFINITY);

        crate::request_opts::build_token_logprob_from_lse(
            chosen_id,
            chosen_logit,
            post_pen_cands,
            lse,
            top_n,
        )
    }

    /// Mask specific `(row, global_tok_id)` pairs to `-inf` on GPU (`P7.2` in-kernel EOS / token ban).
    pub fn ban_tokens_rows(
        &self,
        sc: &mut Glm53Scratch,
        logits_ptr: u64,
        rows: &[i32],
        tok_ids: &[u32],
    ) -> Result<()> {
        ensure!(rows.len() == tok_ids.len());
        let shard = &self.weights.shard;
        let v0 = shard.v0;
        let v1 = v0 + shard.vocab_local();
        let cap = sc.ban_rows_dev.as_slice().len();
        let br = sc.ban_rows_dev.as_mut_slice();
        let bt = sc.ban_tok_dev.as_mut_slice();
        let mut n_bans = 0usize;
        for (&r, &tid) in rows.iter().zip(tok_ids.iter()) {
            let t = tid as usize;
            if t >= v0 && t < v1 && n_bans < cap {
                br[n_bans] = r;
                bt[n_bans] = (t - v0) as i32;
                n_bans += 1;
            }
        }
        if n_bans == 0 {
            return Ok(());
        }
        fence(Ordering::Release);
        self.kernels.launch(
            "glm53_ban_tokens_rows",
            (((n_bans + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits_ptr)
                .v(dp(&sc.ban_rows_dev))
                .v(dp(&sc.ban_tok_dev))
                .v(shard.vocab_local() as i32)
                .v(n_bans as i32),
        )
    }

    /// Gather temperature-scaled exact FP64 partition `(gmax_raw, sum_exp_at_T, probe_logit_raw)` per
    /// selected row across all TP ranks (`ST-SAMP-020`).
    pub fn gather_log_softmax_stats_temp(
        &self,
        sc: &mut Glm53Scratch,
        logits_ptr: u64,
        row_ids: &[i32],
        probe_ids: &[i32],
        inv_temps: &[f32],
    ) -> Result<Vec<(f32, f64, Option<f32>)>> {
        let m_sel = row_ids.len();
        ensure!(m_sel >= 1 && m_sel <= MAX_VERIFY_GLM53);
        ensure!(probe_ids.len() == m_sel && inv_temps.len() == m_sel);
        let k = self.kernels;
        let shard = &self.weights.shard;
        let vn = shard.vocab_local();

        sc.nuc_rows_dev.as_mut_slice()[..m_sel].copy_from_slice(row_ids);
        sc.nuc_probe_dev.as_mut_slice()[..m_sel].copy_from_slice(probe_ids);
        sc.nuc_invt_dev.as_mut_slice()[..m_sel].copy_from_slice(inv_temps);
        fence(Ordering::Release);

        let raw: Vec<f32> = if shard.world == 1 {
            k.launch(
                "glm53_log_softmax_stats_temp_bf16",
                (m_sel as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(logits_ptr)
                    .v(dp(&sc.nuc_rows_dev))
                    .v(dp(&sc.nuc_probe_dev))
                    .v(dp(&sc.nuc_invt_dev))
                    .v(dp(&sc.topk64_val))
                    .v(m_sel as i32)
                    .v(vn as i32)
                    .v(shard.v0 as i32)
                    .v(0i32),
            )?;
            k.sync()?;
            fence(Ordering::Acquire);
            sc.topk64_val.as_slice()[..m_sel * 4].to_vec()
        } else {
            let total_f32 = shard.world * m_sel * 4;
            k.memset_zero(dp(&sc.sample_gather), total_f32 * 4)?;
            k.launch(
                "glm53_log_softmax_stats_temp_bf16",
                (m_sel as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(logits_ptr)
                    .v(dp(&sc.nuc_rows_dev))
                    .v(dp(&sc.nuc_probe_dev))
                    .v(dp(&sc.nuc_invt_dev))
                    .v(dp(&sc.sample_gather))
                    .v(m_sel as i32)
                    .v(vn as i32)
                    .v(shard.v0 as i32)
                    .v(shard.rank as i32),
            )?;
            self.xport.all_reduce(&self.dev, k.stream, dp(&sc.sample_gather), total_f32)?;
            k.sync()?;
            self.xport.check("gather_log_softmax_stats_temp")?;
            if shard.rank != 0 {
                return Ok(vec![(f32::NEG_INFINITY, 0.0, None); m_sel]);
            }
            crate::glm53::gpu::dtoh_subslice(&self.dev, &sc.sample_gather, total_f32)?
        };

        let mut out = Vec::with_capacity(m_sel);
        for r in 0..m_sel {
            let mut gmax = f64::NEG_INFINITY;
            let mut probe_logit = None;
            for rk in 0..shard.world {
                let b = (rk * m_sel + r) * 4;
                let m = raw[b];
                let s = raw[b + 1];
                if m.is_finite() && m > -1.0e29 && s.is_finite() && s > 0.0 && (m as f64) > gmax {
                    gmax = m as f64;
                }
                if raw[b + 3] > 0.5 && raw[b + 2].is_finite() && raw[b + 2] > -1.0e29 {
                    probe_logit = Some(raw[b + 2]);
                }
            }
            let mut gsum = 0.0f64;
            if gmax.is_finite() {
                let inv_t = inv_temps[r] as f64;
                for rk in 0..shard.world {
                    let b = (rk * m_sel + r) * 4;
                    let m = raw[b];
                    let s = raw[b + 1];
                    if m.is_finite() && m > -1.0e29 && s.is_finite() && s > 0.0 {
                        gsum += (s as f64) * (((m as f64) - gmax) * inv_t).exp();
                    }
                }
            }
            out.push((
                if gmax.is_finite() { gmax as f32 } else { f32::NEG_INFINITY },
                gsum,
                probe_logit,
            ));
        }
        Ok(out)
    }

    /// Compute global 256-bin log-histogram across `[0, 16)` in `(gmax - logit) * inv_temp` (`ST-SAMP-020`).
    pub fn compute_nucleus_bins_rows(
        &self,
        sc: &mut Glm53Scratch,
        logits_ptr: u64,
        row_ids: &[i32],
        gmax: &[f32],
        inv_temps: &[f32],
    ) -> Result<Vec<f32>> {
        let m_sel = row_ids.len();
        ensure!(m_sel >= 1 && m_sel <= MAX_VERIFY_GLM53);
        ensure!(gmax.len() == m_sel && inv_temps.len() == m_sel);
        let k = self.kernels;
        let shard = &self.weights.shard;
        let total_bins = m_sel * 256;

        sc.nuc_rows_dev.as_mut_slice()[..m_sel].copy_from_slice(row_ids);
        sc.nuc_gmax_dev.as_mut_slice()[..m_sel].copy_from_slice(gmax);
        sc.nuc_invt_dev.as_mut_slice()[..m_sel].copy_from_slice(inv_temps);
        fence(Ordering::Release);

        k.memset_zero(dp(&sc.nuc_bins_dev), total_bins * 4)?;
        k.launch(
            "glm53_nucleus_bins_bf16",
            (m_sel as u32, 8, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits_ptr)
                .v(dp(&sc.nuc_rows_dev))
                .v(dp(&sc.nuc_gmax_dev))
                .v(dp(&sc.nuc_invt_dev))
                .v(dp(&sc.nuc_bins_dev))
                .v(m_sel as i32)
                .v(shard.vocab_local() as i32),
        )?;
        if shard.world > 1 {
            self.xport.all_reduce(&self.dev, k.stream, dp(&sc.nuc_bins_dev), total_bins)?;
        }
        k.sync()?;
        if shard.world > 1 {
            self.xport.check("compute_nucleus_bins_rows")?;
            if shard.rank != 0 {
                return Ok(Vec::new());
            }
        }
        crate::glm53::gpu::dtoh_subslice(&self.dev, &sc.nuc_bins_dev, total_bins)
    }

    /// Collect all local `(logit, global_id)` candidates with `logit >= thresh[r]` (up to `2048`/row).
    pub fn collect_nucleus_above_thresh_local(
        &self,
        sc: &mut Glm53Scratch,
        logits_ptr: u64,
        row_ids: &[i32],
        thresh: &[f32],
    ) -> Result<Vec<Vec<(f32, u32)>>> {
        let m_sel = row_ids.len();
        ensure!(m_sel >= 1 && m_sel <= MAX_VERIFY_GLM53 && thresh.len() == m_sel);
        const CAP: usize = 2048;
        let k = self.kernels;
        let shard = &self.weights.shard;

        sc.nuc_rows_dev.as_mut_slice()[..m_sel].copy_from_slice(row_ids);
        sc.nuc_thresh_dev.as_mut_slice()[..m_sel].copy_from_slice(thresh);
        sc.nuc_cnt_dev.as_mut_slice()[..m_sel].fill(0);
        fence(Ordering::Release);

        k.launch(
            "glm53_collect_above_thresh_bf16",
            (m_sel as u32, 8, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits_ptr)
                .v(dp(&sc.nuc_rows_dev))
                .v(dp(&sc.nuc_thresh_dev))
                .v(dp(&sc.nuc_cnt_dev))
                .v(dp(&sc.nuc_vals_dev))
                .v(dp(&sc.nuc_ids_dev))
                .v(m_sel as i32)
                .v(shard.vocab_local() as i32)
                .v(shard.v0 as i32)
                .v(CAP as i32),
        )?;
        k.sync()?;
        fence(Ordering::Acquire);

        let counts = sc.nuc_cnt_dev.as_slice()[..m_sel].to_vec();
        let max_kept = counts.iter().map(|&c| (c.max(0) as usize).min(CAP)).max().unwrap_or(0);
        if max_kept == 0 {
            return Ok(vec![Vec::new(); m_sel]);
        }
        let all_v = crate::glm53::gpu::dtoh_subslice(&self.dev, &sc.nuc_vals_dev, m_sel * CAP)?;
        let all_i = crate::glm53::gpu::dtoh_subslice(&self.dev, &sc.nuc_ids_dev, m_sel * CAP)?;
        let mut out = vec![Vec::new(); m_sel];
        for r in 0..m_sel {
            let n_kept = (counts[r].max(0) as usize).min(CAP);
            let mut row = Vec::with_capacity(n_kept);
            for j in 0..n_kept {
                let idx = r * CAP + j;
                let id = all_i[idx];
                let v = all_v[idx];
                if id >= 0 && v.is_finite() && v > -1.0e29 {
                    row.push((v, id as u32));
                }
            }
            if shard.world == 1 {
                row.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.1.cmp(&b.1))
                });
            }
            out[r] = row;
        }
        Ok(out)
    }

    /// Derive a conservative logit threshold from global 256-bin log-histogram covering `top_p`/`min_p`.
    pub fn nucleus_thresh_from_bins(
        bins: &[f32],
        gmax: f32,
        inv_temp: f32,
        top_p: f32,
        min_p: f32,
        has_penalties: bool,
    ) -> f32 {
        if !gmax.is_finite() || gmax <= -1.0e29 || inv_temp <= 0.0 {
            return f32::NEG_INFINITY;
        }
        let mut th = f32::NEG_INFINITY;
        if top_p > 0.0 && top_p < 1.0 && bins.len() >= 256 {
            let tot: f64 = bins[..256].iter().map(|&b| b.max(0.0) as f64).sum();
            let target = (top_p as f64) * tot;
            let mut acc = 0.0f64;
            let mut cut_b = 255usize;
            for (b, &bv) in bins[..256].iter().enumerate() {
                acc += bv.max(0.0) as f64;
                if acc >= target {
                    cut_b = b;
                    break;
                }
            }
            let max_d = ((cut_b + 1) as f32) * 0.0625 + if has_penalties { 0.25 } else { 0.0 };
            th = gmax - max_d / inv_temp - 1e-4;
        }
        if min_p > 0.0 && min_p < 1.0 && !has_penalties {
            let th_minp = gmax + min_p.ln() / inv_temp - 1e-4;
            th = if th.is_finite() { th.max(th_minp) } else { th_minp };
        }
        if th.is_finite() {
            th
        } else {
            gmax - 16.0 / inv_temp - 1e-4
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Glm53Engine;
    use crate::glm53::gpu::{dp, Glm53Kernels, KArgs, MappedBuf};
    use crate::glm53::model::SEL_STRIDE;
    use anyhow::Result;
    use cudarc::driver::CudaDevice;
    use std::sync::atomic::{fence, Ordering};

    #[test]
    fn glm53_nucleus_thresh_from_bins_sanity() {
        let mut bins = [0.0f32; 256];
        // Mass 0.50 in bin 0, 0.30 in bin 4, 0.15 in bin 10, 0.05 in bin 40 -> top_p=0.95 stops at bin 10
        bins[0] = 0.50;
        bins[4] = 0.30;
        bins[10] = 0.15;
        bins[40] = 0.05;
        let th = Glm53Engine::nucleus_thresh_from_bins(&bins, 12.0, 1.0, 0.95, 0.0, false);
        let expect = 12.0 - 11.0 * 0.0625 - 1e-4;
        assert!((th - expect).abs() < 1e-5, "th={th} expect={expect}");
        // min_p = 0.60 -> ln(0.60) = -0.5108, overrides looser top_p threshold (-0.6875)
        let th_mp = Glm53Engine::nucleus_thresh_from_bins(&bins, 12.0, 1.0, 0.95, 0.60, false);
        let expect_mp = 12.0 + 0.60f32.ln() - 1e-4;
        assert!((th_mp - expect_mp).abs() < 1e-5);
    }

    #[test]
    fn glm53_ban_temp_softmax_and_nucleus_collect_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;
        let m = 2usize;
        let v_loc = 4096usize;
        let v_offset = 1000usize;

        // Build BF16 logits for 2 rows:
        //   Row 0: 400 tokens at ~[9.5..10.0], rest at -5.0 -> top_p=0.95 overflows top-64!
        //   Row 1: sharp peak 12.0 at tok=42 + EOS=100 at 15.0 (which we ban with glm53_ban_tokens_rows!).
        let mut h_bf16 = vec![half::bf16::from_f32(-5.0).to_bits(); m * v_loc];
        for i in 0..400 {
            let val = 10.0 - (i as f32) * 0.0012;
            h_bf16[i] = half::bf16::from_f32(val).to_bits();
        }
        h_bf16[v_loc + 42] = half::bf16::from_f32(12.0).to_bits();
        h_bf16[v_loc + 100] = half::bf16::from_f32(15.0).to_bits();

        let logits_dev = dev.htod_sync_copy(&h_bf16)?;

        // 1. Test glm53_ban_tokens_rows: ban row=1, local_tok=100 (originally max 15.0)
        let mut ban_rows: MappedBuf<i32> = MappedBuf::alloc_zeros(&dev, 4)?;
        let mut ban_toks: MappedBuf<i32> = MappedBuf::alloc_zeros(&dev, 4)?;
        ban_rows.as_mut_slice()[0] = 1;
        ban_toks.as_mut_slice()[0] = 100;
        fence(Ordering::Release);
        k.launch(
            "glm53_ban_tokens_rows",
            (1u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&logits_dev))
                .v(dp(&ban_rows))
                .v(dp(&ban_toks))
                .v(v_loc as i32)
                .v(1i32),
        )?;

        // 2. Test glm53_log_softmax_stats_temp_bf16 on [row 0 @ T=1.0, row 1 @ T=0.5]
        let mut row_ids: MappedBuf<i32> = MappedBuf::alloc_zeros(&dev, 2)?;
        let mut probe_ids: MappedBuf<i32> = MappedBuf::alloc_zeros(&dev, 2)?;
        let mut inv_temps: MappedBuf<f32> = MappedBuf::alloc_zeros(&dev, 2)?;
        let out_stats: MappedBuf<f32> = MappedBuf::alloc_zeros(&dev, 8)?;
        row_ids.as_mut_slice()[..2].copy_from_slice(&[0, 1]);
        probe_ids.as_mut_slice()[..2].copy_from_slice(&[(v_offset + 5) as i32, (v_offset + 42) as i32]);
        inv_temps.as_mut_slice()[..2].copy_from_slice(&[1.0f32, 2.0f32]);
        fence(Ordering::Release);
        k.launch(
            "glm53_log_softmax_stats_temp_bf16",
            (2u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&logits_dev))
                .v(dp(&row_ids))
                .v(dp(&probe_ids))
                .v(dp(&inv_temps))
                .v(dp(&out_stats))
                .v(2i32)
                .v(v_loc as i32)
                .v(v_offset as i32)
                .v(0i32),
        )?;
        k.sync()?;
        fence(Ordering::Acquire);
        let st = out_stats.as_slice();
        // Verify row 0 gmax == 10.0 and row 1 gmax == 12.0 (15.0 banned!) + exact FP64 sum_exp
        assert!((st[0] - 10.0).abs() < 1e-3, "row0 max={}", st[0]);
        assert!((st[4] - 12.0).abs() < 1e-3, "row1 max={} (ban failed!)", st[4]);
        let mut ref_sum0 = 0.0f64;
        for i in 0..v_loc {
            let v = half::bf16::from_bits(h_bf16[i]).to_f32() as f64;
            ref_sum0 += (v - st[0] as f64).exp();
        }
        assert!(
            ((st[1] as f64) - ref_sum0).abs() / ref_sum0 < 1e-5,
            "row0 sum_exp={} ref={ref_sum0}",
            st[1]
        );
        assert!(st[7] > 0.5 && (st[6] - 12.0).abs() < 1e-3);

        // 3. Test glm53_nucleus_bins_bf16 + glm53_collect_above_thresh_bf16 on row 0
        let mut nuc_rows: MappedBuf<i32> = MappedBuf::alloc_zeros(&dev, 1)?;
        let mut nuc_gmax: MappedBuf<f32> = MappedBuf::alloc_zeros(&dev, 1)?;
        let mut nuc_invt: MappedBuf<f32> = MappedBuf::alloc_zeros(&dev, 1)?;
        let mut nuc_thresh: MappedBuf<f32> = MappedBuf::alloc_zeros(&dev, 1)?;
        let nuc_bins = dev.alloc_zeros::<f32>(256)?;
        let nuc_cnt: MappedBuf<i32> = MappedBuf::alloc_zeros(&dev, 1)?;
        let nuc_vals = dev.alloc_zeros::<f32>(2048)?;
        let nuc_ids = dev.alloc_zeros::<i32>(2048)?;
        nuc_rows.as_mut_slice()[0] = 0;
        nuc_gmax.as_mut_slice()[0] = st[0];
        nuc_invt.as_mut_slice()[0] = 1.0;
        fence(Ordering::Release);
        k.launch(
            "glm53_nucleus_bins_bf16",
            (1u32, 8, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&logits_dev))
                .v(dp(&nuc_rows))
                .v(dp(&nuc_gmax))
                .v(dp(&nuc_invt))
                .v(dp(&nuc_bins))
                .v(1i32)
                .v(v_loc as i32),
        )?;
        k.sync()?;
        let bins = dev.dtoh_sync_copy(&nuc_bins)?;
        let th = Glm53Engine::nucleus_thresh_from_bins(&bins, st[0], 1.0, 0.95, 0.0, false);
        nuc_thresh.as_mut_slice()[0] = th;
        fence(Ordering::Release);
        k.launch(
            "glm53_collect_above_thresh_bf16",
            (1u32, 8, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&logits_dev))
                .v(dp(&nuc_rows))
                .v(dp(&nuc_thresh))
                .v(dp(&nuc_cnt))
                .v(dp(&nuc_vals))
                .v(dp(&nuc_ids))
                .v(1i32)
                .v(v_loc as i32)
                .v(v_offset as i32)
                .v(2048i32),
        )?;
        k.sync()?;
        fence(Ordering::Acquire);
        let cnt = nuc_cnt.as_slice()[0] as usize;
        assert!(cnt >= 380 && cnt <= 400, "expected full 380..400 tail collected, got {cnt} (th={th})");
        Ok(())
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn glm53_kda_conv_rec_fused_and_batch_0ulp_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;
        let h_loc = 8usize;
        let c = h_loc * 128;
        let m_tot = 13usize; // 4 slots: m=[1, 4, 3, 5], mixed journal & non-journal
        let j_cap = 32usize;

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_f = |scale: f32| -> f32 {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            let u = ((seed.wrapping_mul(0x2545_f491_4f6c_dd1d)) >> 40) as f32 / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0 * scale
        };
        let to_bf16 = |xs: &[f32]| -> Vec<u16> {
            xs.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect()
        };

        let xq_h = to_bf16(&(0..m_tot * c).map(|_| next_f(0.8)).collect::<Vec<_>>());
        let xk_h = to_bf16(&(0..m_tot * c).map(|_| next_f(0.8)).collect::<Vec<_>>());
        let xv_h = to_bf16(&(0..m_tot * c).map(|_| next_f(0.8)).collect::<Vec<_>>());
        let fb_h = to_bf16(&(0..m_tot * c).map(|_| next_f(1.2)).collect::<Vec<_>>());
        let gb_h = to_bf16(&(0..m_tot * c).map(|_| next_f(1.2)).collect::<Vec<_>>());
        let beta_h = to_bf16(&(0..m_tot * h_loc).map(|_| next_f(1.0)).collect::<Vec<_>>());
        let wq_h: Vec<f32> = (0..c * 4).map(|_| next_f(0.4)).collect();
        let wk_h: Vec<f32> = (0..c * 4).map(|_| next_f(0.4)).collect();
        let wv_h: Vec<f32> = (0..c * 4).map(|_| next_f(0.4)).collect();
        let a_log_h: Vec<f32> = (0..h_loc).map(|_| next_f(0.3)).collect();
        let dt_b_h: Vec<f32> = (0..c).map(|_| next_f(0.2)).collect();
        let onw_h: Vec<f32> = (0..128).map(|_| 0.8 + next_f(0.2)).collect();

        let d_xq = dev.htod_sync_copy(&xq_h)?;
        let d_xk = dev.htod_sync_copy(&xk_h)?;
        let d_xv = dev.htod_sync_copy(&xv_h)?;
        let d_fb = dev.htod_sync_copy(&fb_h)?;
        let d_gb = dev.htod_sync_copy(&gb_h)?;
        let d_beta = dev.htod_sync_copy(&beta_h)?;
        let d_wq = dev.htod_sync_copy(&wq_h)?;
        let d_wk = dev.htod_sync_copy(&wk_h)?;
        let d_wv = dev.htod_sync_copy(&wv_h)?;
        let d_alog = dev.htod_sync_copy(&a_log_h)?;
        let d_dtb = dev.htod_sync_copy(&dt_b_h)?;
        let d_onw = dev.htod_sync_copy(&onw_h)?;

        let spans = [(0usize, 1usize, false), (1, 4, true), (5, 3, false), (8, 5, true)];
        let init_q = (0..4)
            .map(|_| to_bf16(&(0..3 * c).map(|_| next_f(0.5)).collect::<Vec<_>>()))
            .collect::<Vec<_>>();
        let init_k = (0..4)
            .map(|_| to_bf16(&(0..3 * c).map(|_| next_f(0.5)).collect::<Vec<_>>()))
            .collect::<Vec<_>>();
        let init_v = (0..4)
            .map(|_| to_bf16(&(0..3 * c).map(|_| next_f(0.5)).collect::<Vec<_>>()))
            .collect::<Vec<_>>();
        let init_s = (0..4)
            .map(|_| (0..h_loc * 16384).map(|_| next_f(0.2)).collect::<Vec<_>>())
            .collect::<Vec<_>>();

        // Reference path per slot using separate conv1d_silu_qkv + recurrent[_journal] + o_norm_sigmoid
        let d_oq = dev.alloc_zeros::<u16>(m_tot * c)?;
        let d_ok = dev.alloc_zeros::<u16>(m_tot * c)?;
        let d_ov = dev.alloc_zeros::<u16>(m_tot * c)?;
        let ref_out = dev.alloc_zeros::<u16>(m_tot * c)?;
        let ref_snap_q = dev.alloc_zeros::<u16>(m_tot * 3 * c)?;
        let ref_snap_k = dev.alloc_zeros::<u16>(m_tot * 3 * c)?;
        let ref_snap_v = dev.alloc_zeros::<u16>(m_tot * 3 * c)?;
        let ref_j_sk = dev.alloc_zeros::<f32>(j_cap * c)?;
        let ref_j_sg = dev.alloc_zeros::<f32>(j_cap * c)?;
        let ref_j_dl = dev.alloc_zeros::<f32>(j_cap * c)?;
        let mut j_len_zero: MappedBuf<i32> = MappedBuf::alloc_zeros(&dev, 1)?;
        j_len_zero.as_mut_slice()[0] = 0;

        let mut ref_sq = Vec::new();
        let mut ref_sk = Vec::new();
        let mut ref_sv = Vec::new();
        let mut ref_rs = Vec::new();
        for s in 0..4 {
            let sq = dev.htod_sync_copy(&init_q[s])?;
            let sk = dev.htod_sync_copy(&init_k[s])?;
            let sv = dev.htod_sync_copy(&init_v[s])?;
            let rs = dev.htod_sync_copy(&init_s[s])?;
            let (row_off, r_s, use_j) = spans[s];
            let rc_b = (row_off * c * 2) as u64;
            let rb_b = (row_off * h_loc * 2) as u64;
            let (spq, spk, spv) = if use_j {
                let off = (row_off * 3 * c * 2) as u64;
                (dp(&ref_snap_q) + off, dp(&ref_snap_k) + off, dp(&ref_snap_v) + off)
            } else {
                (0, 0, 0)
            };
            k.launch(
                "glm53_kda_conv1d_silu_qkv",
                (((c + 255) / 256) as u32, 3, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_xq) + rc_b).v(dp(&d_xk) + rc_b).v(dp(&d_xv) + rc_b)
                    .v(dp(&d_wq)).v(dp(&d_wk)).v(dp(&d_wv))
                    .v(dp(&sq)).v(dp(&sk)).v(dp(&sv))
                    .v(dp(&d_oq) + rc_b).v(dp(&d_ok) + rc_b).v(dp(&d_ov) + rc_b)
                    .v(spq).v(spk).v(spv)
                    .v(r_s as i32).v(c as i32),
            )?;
            if use_j {
                let j_b = (row_off * c * 4) as u64;
                k.launch(
                    "glm53_kda_recurrent_journal",
                    ((h_loc * 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_oq) + rc_b).v(dp(&d_ok) + rc_b).v(dp(&d_ov) + rc_b)
                        .v(dp(&d_fb) + rc_b).v(dp(&d_beta) + rb_b)
                        .v(dp(&d_alog)).v(dp(&d_dtb)).v(dp(&rs))
                        .v(dp(&ref_out) + rc_b)
                        .v(dp(&ref_j_sk) + j_b).v(dp(&ref_j_sg) + j_b).v(dp(&ref_j_dl) + j_b)
                        .v(dp(&j_len_zero)).v(r_s as i32).v(h_loc as i32).v(-5.0f32),
                )?;
            } else {
                k.launch(
                    "glm53_kda_recurrent",
                    ((h_loc * 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_oq) + rc_b).v(dp(&d_ok) + rc_b).v(dp(&d_ov) + rc_b)
                        .v(dp(&d_fb) + rc_b).v(dp(&d_beta) + rb_b)
                        .v(dp(&d_alog)).v(dp(&d_dtb)).v(dp(&rs))
                        .v(dp(&ref_out) + rc_b)
                        .v(0u64).v(0u64).v(0u64).v(0u64)
                        .v(r_s as i32).v(h_loc as i32).v(-5.0f32),
                )?;
            }
            ref_sq.push(sq);
            ref_sk.push(sk);
            ref_sv.push(sv);
            ref_rs.push(rs);
        }
        k.launch(
            "glm53_kda_o_norm_sigmoid",
            (h_loc as u32, m_tot as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&ref_out)).v(dp(&d_gb)).v(dp(&d_onw))
                .v(m_tot as i32).v(h_loc as i32).v(1e-6f32),
        )?;
        k.sync()?;

        // Solo fused test on slot 1 (journal m=4 with pre-populated j_len=2 replay!)
        let solo_sq = dev.htod_sync_copy(&init_q[1])?;
        let solo_sk = dev.htod_sync_copy(&init_k[1])?;
        let solo_sv = dev.htod_sync_copy(&init_v[1])?;
        let solo_rs = dev.htod_sync_copy(&init_s[1])?;
        let solo_out = dev.alloc_zeros::<u16>(4 * c)?;
        let solo_spq = dev.alloc_zeros::<u16>(4 * 3 * c)?;
        let solo_spk = dev.alloc_zeros::<u16>(4 * 3 * c)?;
        let solo_spv = dev.alloc_zeros::<u16>(4 * 3 * c)?;
        let solo_jsk = dev.alloc_zeros::<f32>(4 * c)?;
        let solo_jsg = dev.alloc_zeros::<f32>(4 * c)?;
        let solo_jdl = dev.alloc_zeros::<f32>(4 * c)?;
        k.launch(
            "glm53_kda_conv_rec_fused",
            (h_loc as u32, 1, 1),
            (512, 1, 1),
            65_536,
            KArgs::new()
                .v(dp(&d_xq) + (c * 2) as u64)
                .v(dp(&d_xk) + (c * 2) as u64)
                .v(dp(&d_xv) + (c * 2) as u64)
                .v(dp(&d_fb) + (c * 2) as u64)
                .v(dp(&d_gb) + (c * 2) as u64)
                .v(dp(&d_beta) + (h_loc * 2) as u64)
                .v(dp(&d_wq)).v(dp(&d_wk)).v(dp(&d_wv))
                .v(dp(&d_alog)).v(dp(&d_dtb)).v(dp(&d_onw))
                .v(dp(&solo_sq)).v(dp(&solo_sk)).v(dp(&solo_sv)).v(dp(&solo_rs))
                .v(dp(&solo_out))
                .v(dp(&solo_spq)).v(dp(&solo_spk)).v(dp(&solo_spv))
                .v(dp(&solo_jsk)).v(dp(&solo_jsg)).v(dp(&solo_jdl))
                .v(dp(&j_len_zero)).v(4i32).v(h_loc as i32).v(-5.0f32).v(1e-6f32).v(1i32),
        )?;

        // Batch fused path (`glm53_kda_batch_fused`)
        let bf_out = dev.alloc_zeros::<u16>(m_tot * c)?;
        let bf_snap_q = dev.alloc_zeros::<u16>(m_tot * 3 * c)?;
        let bf_snap_k = dev.alloc_zeros::<u16>(m_tot * 3 * c)?;
        let bf_snap_v = dev.alloc_zeros::<u16>(m_tot * 3 * c)?;
        let bf_j_sk = dev.alloc_zeros::<f32>(j_cap * c)?;
        let bf_j_sg = dev.alloc_zeros::<f32>(j_cap * c)?;
        let bf_j_dl = dev.alloc_zeros::<f32>(j_cap * c)?;
        let mut bf_sq = Vec::new();
        let mut bf_sk = Vec::new();
        let mut bf_sv = Vec::new();
        let mut bf_rs = Vec::new();
        let mut batch_slots: MappedBuf<crate::glm53::gpu::Glm53KdaBatchSlot> = MappedBuf::alloc_zeros(&dev, 4)?;
        for s in 0..4 {
            bf_sq.push(dev.htod_sync_copy(&init_q[s])?);
            bf_sk.push(dev.htod_sync_copy(&init_k[s])?);
            bf_sv.push(dev.htod_sync_copy(&init_v[s])?);
            bf_rs.push(dev.htod_sync_copy(&init_s[s])?);
            let (row_off, r_s, use_j) = spans[s];
            let rc_b = (row_off * c * 2) as u64;
            let rb_b = (row_off * h_loc * 2) as u64;
            let s_off = (row_off * 3 * c * 2) as u64;
            let j_off = (row_off * c * 4) as u64;
            batch_slots.as_mut_slice()[s] = crate::glm53::gpu::Glm53KdaBatchSlot {
                xq: dp(&d_xq) + rc_b,
                xk: dp(&d_xk) + rc_b,
                xv: dp(&d_xv) + rc_b,
                fb: dp(&d_fb) + rc_b,
                gb: dp(&d_gb) + rc_b,
                beta: dp(&d_beta) + rb_b,
                sq_st: dp(&bf_sq[s]),
                sk_st: dp(&bf_sk[s]),
                sv_st: dp(&bf_sv[s]),
                rec_s: dp(&bf_rs[s]),
                out: dp(&bf_out) + rc_b,
                snap_q: if use_j { dp(&bf_snap_q) + s_off } else { 0 },
                snap_k: if use_j { dp(&bf_snap_k) + s_off } else { 0 },
                snap_v: if use_j { dp(&bf_snap_v) + s_off } else { 0 },
                j_sk: if use_j { dp(&bf_j_sk) + j_off } else { 0 },
                j_sg: if use_j { dp(&bf_j_sg) + j_off } else { 0 },
                j_delta: if use_j { dp(&bf_j_dl) + j_off } else { 0 },
                m_rows: r_s as i32,
                use_journal: i32::from(use_j),
            };
        }
        fence(Ordering::Release);
        k.launch(
            "glm53_kda_batch_fused",
            (h_loc as u32, 4u32, 1),
            (512, 1, 1),
            65_536,
            KArgs::new()
                .v(dp(&batch_slots))
                .v(dp(&d_wq)).v(dp(&d_wk)).v(dp(&d_wv))
                .v(dp(&d_alog)).v(dp(&d_dtb)).v(dp(&d_onw))
                .v(dp(&j_len_zero)).v(4i32).v(h_loc as i32).v(-5.0f32).v(1e-6f32),
        )?;
        k.sync()?;

        let ref_o_h = dev.dtoh_sync_copy(&ref_out)?;
        assert_eq!(ref_o_h, dev.dtoh_sync_copy(&bf_out)?, "batch fused out mismatch");
        assert_eq!(ref_o_h[c..5 * c], dev.dtoh_sync_copy(&solo_out)?[..], "solo fused out mismatch");
        assert_eq!(dev.dtoh_sync_copy(&ref_snap_q)?, dev.dtoh_sync_copy(&bf_snap_q)?, "snap_q mismatch");
        assert_eq!(dev.dtoh_sync_copy(&ref_j_sk)?, dev.dtoh_sync_copy(&bf_j_sk)?, "j_sk mismatch");
        assert_eq!(dev.dtoh_sync_copy(&ref_j_dl)?, dev.dtoh_sync_copy(&bf_j_dl)?, "j_delta mismatch");
        assert_eq!(dev.dtoh_sync_copy(&solo_sq)?, dev.dtoh_sync_copy(&ref_sq[1])?, "solo sq mismatch");
        for s in 0..4 {
            assert_eq!(dev.dtoh_sync_copy(&ref_rs[s])?, dev.dtoh_sync_copy(&bf_rs[s])?, "rec_s[{s}] mismatch");
            assert_eq!(dev.dtoh_sync_copy(&ref_sq[s])?, dev.dtoh_sync_copy(&bf_sq[s])?, "sq[{s}] mismatch");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn glm53_m32_gemm_kernels_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;
        let m = 25usize;
        let n = 64usize;
        let kk = 256usize;
        let x_h: Vec<u16> = (0..m * kk)
            .map(|i| half::bf16::from_f32(((i % 19) as f32 - 9.0) * 0.1).to_bits())
            .collect();
        let d_x = dev.htod_sync_copy(&x_h)?;

        // 1. BF16 m32
        let w_bf16_h: Vec<u16> = (0..n * kk)
            .map(|i| half::bf16::from_f32(((i % 23) as f32 - 11.0) * 0.08).to_bits())
            .collect();
        let d_w_bf16 = dev.htod_sync_copy(&w_bf16_h)?;
        let y_ref = dev.alloc_zeros::<u16>(m * n)?;
        let y_m32 = dev.alloc_zeros::<u16>(m * n)?;
        k.launch(
            "glm53_bf16_gemm",
            (((n + 3) / 4) as u32, m as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new().v(dp(&d_x)).v(dp(&d_w_bf16)).v(dp(&y_ref)).v(m as i32).v(n as i32).v(kk as i32),
        )?;
        k.launch(
            "glm53_bf16_gemm_m32",
            (((n + 3) / 4) as u32, ((m + 31) / 32) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new().v(dp(&d_x)).v(dp(&d_w_bf16)).v(dp(&y_m32)).v(m as i32).v(n as i32).v(kk as i32),
        )?;

        // 2. FP8 B32 ks8_m32
        let nt = (n + 15) / 16;
        let g_cnt = kk / 32;
        let w8_h: Vec<u8> = (0..nt * g_cnt * 512).map(|i| ((i * 37 + 11) % 60) as u8).collect();
        let sc8_h: Vec<f32> = (0..n).map(|i| 0.05 + (i % 7) as f32 * 0.02).collect();
        let d_w8 = dev.htod_sync_copy(&w8_h)?;
        let d_sc8 = dev.htod_sync_copy(&sc8_h)?;
        let y_fp8_ref = dev.alloc_zeros::<u16>(m * n)?;
        let y_fp8_m32 = dev.alloc_zeros::<u16>(m * n)?;
        k.launch(
            "glm53_fp8_b32_dec_ks8",
            (nt as u32, ((m + 15) / 16) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&d_w8)).v(dp(&d_sc8)).v(dp(&d_x)).v(dp(&y_fp8_ref)).v(m as i32).v(kk as i32).v(nt as i32).v(n as i32),
        )?;
        k.launch(
            "glm53_fp8_b32_dec_ks8_m32",
            (nt as u32, ((m + 31) / 32) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&d_w8)).v(dp(&d_sc8)).v(dp(&d_x)).v(dp(&y_fp8_m32)).v(m as i32).v(kk as i32).v(nt as i32).v(n as i32),
        )?;

        // 3. BF12 ks8_m32 (zero escapes)
        let w12_h: Vec<u8> = (0..nt * g_cnt * 768).map(|i| ((i * 19 + 3) % 100) as u8).collect();
        let esc_off_h = vec![0i32; nt + 1];
        let esc_kv_h = vec![0u64; 1];
        let d_w12 = dev.htod_sync_copy(&w12_h)?;
        let d_eo = dev.htod_sync_copy(&esc_off_h)?;
        let d_ek = dev.htod_sync_copy(&esc_kv_h)?;
        let y_bf12_ref = dev.alloc_zeros::<u16>(m * n)?;
        let y_bf12_m32 = dev.alloc_zeros::<u16>(m * n)?;
        k.launch(
            "glm53_bf12_gemm_ks8",
            (nt as u32, ((m + 15) / 16) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&d_w12)).v(dp(&d_eo)).v(dp(&d_ek)).v(4u32).v(dp(&d_x)).v(dp(&y_bf12_ref)).v(m as i32).v(kk as i32).v(n as i32).v(kk as i32),
        )?;
        k.launch(
            "glm53_bf12_gemm_ks8_m32",
            (nt as u32, ((m + 31) / 32) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&d_w12)).v(dp(&d_eo)).v(dp(&d_ek)).v(4u32).v(dp(&d_x)).v(dp(&y_bf12_m32)).v(m as i32).v(kk as i32).v(n as i32).v(kk as i32),
        )?;

        // 4. NVFP4 ks8_m32
        let kb = kk / 128;
        let wn_h: Vec<u8> = (0..nt * kb * 1024).map(|i| ((i * 17 + 5) & 0x77) as u8).collect();
        let sn_h: Vec<u8> = vec![0x38u8; nt * kb * 128];
        let d_wn = dev.htod_sync_copy(&wn_h)?;
        let d_sn = dev.htod_sync_copy(&sn_h)?;
        let y_nv4_ref = dev.alloc_zeros::<u16>(m * n)?;
        let y_nv4_m32 = dev.alloc_zeros::<u16>(m * n)?;
        k.launch(
            "glm53_nv4_gemm_ks8",
            (nt as u32, ((m + 15) / 16) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&d_wn)).v(dp(&d_sn)).v(1.0f32).v(dp(&d_x)).v(dp(&y_nv4_ref)).v(m as i32).v(kk as i32).v(n as i32),
        )?;
        k.launch(
            "glm53_nv4_gemm_ks8_m32",
            (nt as u32, ((m + 31) / 32) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&d_wn)).v(dp(&d_sn)).v(1.0f32).v(dp(&d_x)).v(dp(&y_nv4_m32)).v(m as i32).v(kk as i32).v(n as i32),
        )?;

        k.sync()?;
        assert_eq!(dev.dtoh_sync_copy(&y_ref)?, dev.dtoh_sync_copy(&y_m32)?, "m32 bf16 mismatch");
        assert_eq!(dev.dtoh_sync_copy(&y_fp8_ref)?, dev.dtoh_sync_copy(&y_fp8_m32)?, "m32 fp8 mismatch");
        assert_eq!(dev.dtoh_sync_copy(&y_bf12_ref)?, dev.dtoh_sync_copy(&y_bf12_m32)?, "m32 bf12 mismatch");
        assert_eq!(dev.dtoh_sync_copy(&y_nv4_ref)?, dev.dtoh_sync_copy(&y_nv4_m32)?, "m32 nv4 mismatch");
        Ok(())
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn glm53_mcta_topk_vector_mla_and_oov_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;

        // 1. Multi-CTA Radix Top-K parity against 1-CTA reference (kv_len=36003, both kpool=4 & tokens=1)
        let m = 2usize;
        let kv_len = 36003usize;
        let topk = 2048usize;
        let stride = kv_len;
        let mut sc_h = vec![0.0f32; m * stride];
        for r in 0..m {
            for j in 0..kv_len {
                let x = ((j.wrapping_mul(2654435761) ^ (r * 999983)) % 1000003) as f32;
                sc_h[r * stride + j] = x * 1e-6;
            }
        }
        let d_sc = dev.htod_sync_copy(&sc_h)?;
        let mut d_kvl: MappedBuf<i32> = MappedBuf::alloc_zeros(&dev, m)?;
        d_kvl.as_mut_slice().copy_from_slice(&[kv_len as i32, kv_len as i32]);
        fence(Ordering::Release);
        let tmp_vals = dev.alloc_zeros::<f32>(4 * 16 * 2048)?;
        let tmp_ids = dev.alloc_zeros::<i32>(4 * 16 * 2048)?;
        let ref_idx = dev.alloc_zeros::<i32>(m * SEL_STRIDE)?;
        let ref_cnt = dev.alloc_zeros::<i32>(m)?;
        let mcta_idx = dev.alloc_zeros::<i32>(m * SEL_STRIDE)?;
        let mcta_cnt = dev.alloc_zeros::<i32>(m)?;

        for &(kdiv, ref_name) in &[(4usize, "glm53_dsa_select_topk_kpool"), (1usize, "glm53_dsa_select_topk_tokens")] {
            let select_k = if kdiv == 4 { topk >> 2 } else { topk };
            k.launch(
                ref_name,
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_sc)).v(dp(&d_kvl)).v(dp(&ref_idx)).v(dp(&ref_cnt))
                    .v(m as i32).v(stride as i32).v(SEL_STRIDE as i32).v(topk as i32),
            )?;
            k.launch(
                "glm53_dsa_select_mcta_stage1",
                (16, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_sc)).v(dp(&d_kvl)).v(dp(&tmp_vals)).v(dp(&tmp_ids))
                    .v(m as i32).v(stride as i32).v(kdiv as i32).v(select_k as i32),
            )?;
            k.launch(
                "glm53_dsa_select_mcta_merge",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&tmp_vals)).v(dp(&tmp_ids)).v(dp(&d_kvl)).v(dp(&mcta_idx)).v(dp(&mcta_cnt))
                    .v(m as i32).v(SEL_STRIDE as i32).v(kdiv as i32).v(select_k as i32).v(topk as i32),
            )?;
            k.sync()?;
            let rc = dev.dtoh_sync_copy(&ref_cnt)?;
            let mc = dev.dtoh_sync_copy(&mcta_cnt)?;
            assert_eq!(rc, mc, "mcta count mismatch kdiv={kdiv}");
            let ri = dev.dtoh_sync_copy(&ref_idx)?;
            let mi = dev.dtoh_sync_copy(&mcta_idx)?;
            for r in 0..m {
                let c = rc[r] as usize;
                let mut a = ri[r * SEL_STRIDE..r * SEL_STRIDE + c].to_vec();
                let mut b = mi[r * SEL_STRIDE..r * SEL_STRIDE + c].to_vec();
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b, "mcta selected index set mismatch row={r} kdiv={kdiv}");
            }
        }

        // 2. Vectorized BF12/BF16 Sparse MLA (`tc_split` with has_rope in {0, 1}) vs `mh8_split`
        let nh_loc = 16usize;
        let max_kv = 16384usize;
        let split_k = 4usize;
        let sel_k = 2048usize;
        let scale = 1.0f32 / 16.0f32;
        let q_h: Vec<f32> = (0..m * nh_loc * 576)
            .map(|i| (((i * 13 + 5) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let kv_raw_h: Vec<u16> = (0..max_kv * 576)
            .map(|i| half::bf16::from_f32((((i * 29 + 7) % 89) as f32 - 44.0) * 0.025).to_bits())
            .collect();
        let mut bf12_h = vec![0u8; max_kv * 864];
        for r in 0..max_kv {
            let dst = &mut bf12_h[r * 864..(r + 1) * 864];
            for j in 0..576 {
                let b = kv_raw_h[r * 576 + j];
                let q12 = (b >> 4) & 0x0FFF;
                dst[j] = ((q12 >> 4) & 0xFF) as u8;
                let nib = (q12 & 0xF) as u8;
                dst[576 + (j >> 1)] |= nib << ((j & 1) * 4);
            }
        }
        let d_q = dev.htod_sync_copy(&q_h)?;
        let d_kv16 = dev.htod_sync_copy(&kv_raw_h)?;
        let d_kv12 = dev.htod_sync_copy(&bf12_h)?;
        let sel_h: Vec<i32> = (0..m * SEL_STRIDE).map(|i| ((i % SEL_STRIDE) * 7) as i32 % max_kv as i32).collect();
        let d_sel = dev.htod_sync_copy(&sel_h)?;
        let d_selc = dev.htod_sync_copy(&vec![sel_k as i32; m])?;
        let d_so = dev.alloc_zeros::<f32>(m * split_k * nh_loc * 512)?;
        let d_sm = dev.alloc_zeros::<f32>(m * split_k * nh_loc * 2)?;
        let o_mh8 = dev.alloc_zeros::<f32>(m * nh_loc * 512)?;
        let o_tc = dev.alloc_zeros::<f32>(m * nh_loc * 512)?;

        for &(use_bf12, has_rope) in &[(false, 0i32), (true, 0i32), (false, 1i32), (true, 1i32)] {
            let p16 = if use_bf12 { 0 } else { dp(&d_kv16) };
            let p12 = if use_bf12 { dp(&d_kv12) } else { 0 };
            k.launch(
                "glm53_mla_sparse_attn_mh8_split",
                ((nh_loc / 8) as u32, m as u32, split_k as u32),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_q)).v(p16).v(p12).v(dp(&d_sel)).v(dp(&d_selc))
                    .v(dp(&d_so)).v(dp(&d_sm))
                    .v(m as i32).v(nh_loc as i32).v(SEL_STRIDE as i32).v(split_k as i32).v(has_rope).v(scale),
            )?;
            k.launch(
                "glm53_mla_sparse_attn_reduce",
                (nh_loc as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&d_so)).v(dp(&d_sm)).v(dp(&o_mh8)).v(m as i32).v(nh_loc as i32).v(split_k as i32),
            )?;
            k.launch(
                "glm53_mla_sparse_attn_tc_split",
                (((nh_loc + 15) / 16) as u32, m as u32, split_k as u32),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_q)).v(p16).v(p12).v(dp(&d_sel)).v(dp(&d_selc))
                    .v(dp(&d_so)).v(dp(&d_sm))
                    .v(m as i32).v(nh_loc as i32).v(SEL_STRIDE as i32).v(split_k as i32).v(has_rope).v(scale),
            )?;
            k.launch(
                "glm53_mla_sparse_attn_reduce",
                (nh_loc as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&d_so)).v(dp(&d_sm)).v(dp(&o_tc)).v(m as i32).v(nh_loc as i32).v(split_k as i32),
            )?;
            k.sync()?;
            let a = dev.dtoh_sync_copy(&o_mh8)?;
            let b = dev.dtoh_sync_copy(&o_tc)?;
            let mut maxd = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                maxd = maxd.max((x - y).abs());
            }
            assert!(maxd < 2e-2, "vector MLA mismatch bf12={use_bf12} rope={has_rope}: maxd={maxd}");
        }

        // 3. DynOOV-64 shortlist splice parity
        let n_voc = 4096usize;
        let mut lg_h = vec![half::bf16::from_f32(-5.0).to_bits(); n_voc];
        for i in 0..512 {
            lg_h[i] = half::bf16::from_f32(2.0).to_bits();
        }
        // Plant an OOV token outside top-512 with low 2-bit score (-5.0) and verify it enters shortlist_ids[448..]
        let oov_id = 3999i32;
        let d_lg = dev.htod_sync_copy(&lg_h)?;
        let d_sl_id = dev.alloc_zeros::<i32>(512)?;
        let mut oov_dev: MappedBuf<i32> = MappedBuf::alloc_zeros(&dev, 64)?;
        for x in oov_dev.as_mut_slice() {
            *x = -1;
        }
        oov_dev.as_mut_slice()[0] = oov_id;
        fence(Ordering::Release);
        k.launch(
            "glm53_drafter_shortlist_512_oov",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&d_lg)).v(dp(&d_sl_id)).v(dp(&oov_dev)).v(1i32).v(n_voc as i32),
        )?;
        k.sync()?;
        let got_sl = dev.dtoh_sync_copy(&d_sl_id)?;
        assert_eq!(got_sl[448], oov_id, "DynOOV-64 failed to splice OOV token");
        Ok(())
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn glm53_wy16_tp2_tp4_and_sp_loopback_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;

        // 1. Single-launch `glm53_kda_prep_wy16_out` parity at nkda_loc = 16 (TP4) and 32 (TP2)
        //    vs 0-ULP sequential `glm53_kda_conv1d_silu_qkv + glm53_kda_recurrent + glm53_kda_o_norm_sigmoid`.
        let m = 96usize;
        let d_conv = 4usize;
        for &nkda_loc in &[16usize, 32usize] {
            let c_loc = nkda_loc * 128;
            let rand_bf16 = |len: usize, seed: usize| -> Vec<u16> {
                (0..len)
                    .map(|i| {
                        let v = ((((i + seed) * 37 + 13) % 97) as f32 - 48.0) * 0.015;
                        half::bf16::from_f32(v).to_bits()
                    })
                    .collect()
            };
            let d_xq = dev.htod_sync_copy(&rand_bf16(m * c_loc, 1))?;
            let d_xk = dev.htod_sync_copy(&rand_bf16(m * c_loc, 2))?;
            let d_xv = dev.htod_sync_copy(&rand_bf16(m * c_loc, 3))?;
            let d_fb = dev.htod_sync_copy(&rand_bf16(m * c_loc, 4))?;
            let d_gb = dev.htod_sync_copy(&rand_bf16(m * c_loc, 5))?;
            let d_beta = dev.htod_sync_copy(&rand_bf16(m * nkda_loc, 6))?;
            let cq_h: Vec<f32> = (0..c_loc * d_conv).map(|i| ((i % 7) as f32 - 3.0) * 0.08).collect();
            let d_cq = dev.htod_sync_copy(&cq_h)?;
            let d_ck = dev.htod_sync_copy(&cq_h)?;
            let d_cv = dev.htod_sync_copy(&cq_h)?;
            let d_dtb = dev.htod_sync_copy(&vec![-0.2f32; c_loc])?;
            let d_al = dev.htod_sync_copy(&vec![0.1f32; nkda_loc])?;
            let d_on = dev.htod_sync_copy(&vec![1.0f32; 128])?;

            let sq0 = dev.alloc_zeros::<u16>(3 * c_loc)?;
            let sk0 = dev.alloc_zeros::<u16>(3 * c_loc)?;
            let sv0 = dev.alloc_zeros::<u16>(3 * c_loc)?;
            let s0 = dev.alloc_zeros::<f32>(nkda_loc * 16384)?;
            let oq0 = dev.alloc_zeros::<u16>(m * c_loc)?;
            let ok0 = dev.alloc_zeros::<u16>(m * c_loc)?;
            let ov0 = dev.alloc_zeros::<u16>(m * c_loc)?;
            let y0 = dev.alloc_zeros::<u16>(m * c_loc)?;

            k.launch(
                "glm53_kda_conv1d_silu_qkv",
                (((c_loc + 255) / 256) as u32, 3, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_xq)).v(dp(&d_xk)).v(dp(&d_xv))
                    .v(dp(&d_cq)).v(dp(&d_ck)).v(dp(&d_cv))
                    .v(dp(&sq0)).v(dp(&sk0)).v(dp(&sv0))
                    .v(dp(&oq0)).v(dp(&ok0)).v(dp(&ov0))
                    .v(0u64).v(0u64).v(0u64).v(m as i32).v(c_loc as i32),
            )?;
            k.launch(
                "glm53_kda_recurrent",
                ((nkda_loc * 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&oq0)).v(dp(&ok0)).v(dp(&ov0))
                    .v(dp(&d_fb)).v(dp(&d_beta)).v(dp(&d_al)).v(dp(&d_dtb))
                    .v(dp(&s0)).v(dp(&y0))
                    .v(0u64).v(0u64).v(0u64).v(0u64)
                    .v(m as i32).v(nkda_loc as i32).v(-5.0f32),
            )?;
            k.launch(
                "glm53_kda_o_norm_sigmoid",
                (nkda_loc as u32, m as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new().v(dp(&y0)).v(dp(&d_gb)).v(dp(&d_on)).v(m as i32).v(nkda_loc as i32).v(1e-6f32),
            )?;

            let sq1 = dev.alloc_zeros::<u16>(3 * c_loc)?;
            let sk1 = dev.alloc_zeros::<u16>(3 * c_loc)?;
            let sv1 = dev.alloc_zeros::<u16>(3 * c_loc)?;
            let s1 = dev.alloc_zeros::<f32>(nkda_loc * 16384)?;
            let y1 = dev.alloc_zeros::<u16>(m * c_loc)?;
            k.launch(
                "glm53_kda_prep_wy16_out",
                (nkda_loc as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_xq)).v(dp(&d_xk)).v(dp(&d_xv))
                    .v(dp(&d_fb)).v(dp(&d_gb)).v(dp(&d_beta))
                    .v(dp(&d_cq)).v(dp(&d_ck)).v(dp(&d_cv))
                    .v(dp(&d_dtb)).v(dp(&d_al)).v(dp(&d_on))
                    .v(dp(&sq1)).v(dp(&sk1)).v(dp(&sv1)).v(dp(&s1)).v(dp(&y1))
                    .v(m as u32).v(nkda_loc as u32).v(-5.0f32).v(1e-6f32),
            )?;
            k.sync()?;
            let a = dev.dtoh_sync_copy(&y0)?;
            let b = dev.dtoh_sync_copy(&y1)?;
            let mut maxd = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let fx = half::bf16::from_bits(x).to_f32();
                let fy = half::bf16::from_bits(y).to_f32();
                maxd = maxd.max((fx - fy).abs());
            }
            assert!(maxd < 2e-2, "wy16_out nkda_loc={nkda_loc} mismatch maxd={maxd}");
        }

        // 2. SP RS + AG loopback parity across W=2
        let h = 128usize;
        let rows = 64usize;
        let blocks = vec![(0, 32), (32, 64)];
        let r0_data: Vec<u16> = (0..rows * h).map(|i| half::bf16::from_f32(((i % 31) as f32) * 0.05).to_bits()).collect();
        let r1_data: Vec<u16> = (0..rows * h).map(|i| half::bf16::from_f32(((i % 19) as f32) * 0.03).to_bits()).collect();
        let xps = crate::glm53::tp::xport::Glm53Xport::loopback_group(2, h);
        let handles: Vec<_> = xps
            .into_iter()
            .zip([r0_data.clone(), r1_data.clone()])
            .map(|(xp, data)| {
                let blocks = blocks.clone();
                std::thread::spawn(move || -> Result<Vec<u16>> {
                    let d = CudaDevice::new(0)?;
                    let buf = d.htod_sync_copy(&data)?;
                    assert!(xp.sp_reduce_scatter_bf16(&d, std::ptr::null_mut(), dp(&buf), h, &blocks)?);
                    assert!(xp.sp_all_gather_multi(&d, std::ptr::null_mut(), &[(dp(&buf), h * 2)], &blocks)?);
                    Ok(d.dtoh_sync_copy(&buf)?)
                })
            })
            .collect();
        let outs: Vec<Vec<u16>> = handles.into_iter().map(|jh| jh.join().unwrap().unwrap()).collect();
        assert_eq!(outs[0], outs[1], "SP RS+AG ranks disagree");
        for i in 0..rows * h {
            let want = half::bf16::from_f32(
                half::bf16::from_bits(r0_data[i]).to_f32() + half::bf16::from_bits(r1_data[i]).to_f32(),
            )
            .to_bits();
            assert_eq!(outs[0][i], want, "SP RS+AG value mismatch at {i}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn glm53_tp3_and_tp6_gpu_end_to_end_loopback_parity() -> Result<()> {
        use crate::glm53::drafter::{DrafterKvSlot, DrafterSampleCfg, DrafterWorkspace, Glm53Drafter};
        use crate::glm53::gpu::weights::{DenseDtype, Glm53Weights};
        use crate::glm53::model::scratch::Glm53Scratch;
        use crate::glm53::model::state::{Glm53SequenceState, KvMode};
        use crate::glm53::pack::Glm53Pack;
        use crate::glm53::tp::shard::Glm53Shard;
        use crate::glm53::tp::xport::Glm53Xport;
        use safetensors::tensor::{Dtype, TensorView};
        use std::collections::BTreeMap;

        struct CleanDir(std::path::PathBuf);
        impl Drop for CleanDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let base_dir = std::env::temp_dir().join(format!("glm53_tp36_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        let model_dir = base_dir.join("model");
        let draft_dir = base_dir.join("draft");
        std::fs::create_dir_all(&model_dir)?;
        std::fs::create_dir_all(&draft_dir)?;
        let _guard = CleanDir(base_dir);

        // Exact GLM-5.3-Flash head counts (64 MLA / 64 KDA -> TP3 [22,21,21], TP6 [11,11,11,11,10,10]),
        // uneven MoE intermediate (2048 -> TP3 [768,640,640], TP6 [384x4,256x2]),
        // uneven vocab (6272 = 49*128 -> TP3 [2176,2048,2048], TP6 [1152,1024x5] so 2-bit shortlist
        // `n_out >= 1024` runs on EVERY rank of TP1, TP3, and TP6!), mHC=true, kpool=4, NoPE MLA!
        let (v, h, di, mi, nh, nkda, nexp) = (6272usize, 512usize, 1536usize, 2048usize, 64usize, 64usize, 6usize);
        let q_lora = 256usize;
        let kv_lora = 512usize;

        let seed = std::cell::Cell::new(0x53F1_3636_C0DE_0001u64);
        let next_u64 = || -> u64 {
            let s = seed.get().wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed.set(s);
            s
        };
        let bf16_bytes = |elems: usize, scale: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(elems * 2);
            for _ in 0..elems {
                let u = ((next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
                let val = (u * 2.0 - 1.0) * scale;
                out.extend_from_slice(&half::bf16::from_f32(val).to_le_bytes());
            }
            out
        };
        let bf16_ones = |elems: usize| -> Vec<u8> {
            let one = half::bf16::from_f32(1.0).to_le_bytes();
            let mut out = Vec::with_capacity(elems * 2);
            for _ in 0..elems {
                out.extend_from_slice(&one);
            }
            out
        };
        let f32_bytes = |elems: usize, lo: f32, hi: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(elems * 4);
            for _ in 0..elems {
                let u = ((next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
                let val = lo + u * (hi - lo);
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        };

        // 1. Write synthetic GLM-5.3-Flash 2-layer target pack
        let cfg_json = serde_json::json!({
            "architectures": ["Glm5NextForConditionalGeneration"],
            "model_type": "glm5_next",
            "text_config": {
                "model_type": "glm5_next_text",
                "vocab_size": v,
                "hidden_size": h,
                "intermediate_size": di,
                "moe_intermediate_size": mi,
                "num_hidden_layers": 2,
                "first_k_dense_replace": 1,
                "num_attention_heads": nh,
                "num_key_value_heads": nh,
                "q_lora_rank": q_lora,
                "kv_lora_rank": kv_lora,
                "qk_nope_head_dim": 256,
                "qk_rope_head_dim": 0,
                "qk_head_dim": 256,
                "v_head_dim": 256,
                "mla_use_nope": true,
                "mhc": true,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 4,
                "hc_eps": 1e-6,
                "rms_norm_eps": 1e-5,
                "swiglu_limit": 10.0,
                "routed_scaling_factor": 2.5,
                "n_routed_experts": nexp,
                "num_experts_per_tok": 2,
                "index_kpool": 4,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 2048,
                "indexer_types": ["full", "full"],
                "layer_types": ["linear_attention", "deepseek_sparse_attention"],
                "mlp_layer_types": ["dense", "sparse"],
                "linear_attn_config": {
                    "num_heads": nkda,
                    "head_dim": 128,
                    "short_conv_kernel_size": 4,
                    "gate_lower_bound": -5.0
                }
            }
        });
        std::fs::write(model_dir.join("config.json"), cfg_json.to_string())?;

        let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let pfx = "model.language_model";
        owned.push((format!("{pfx}.embed_tokens.weight"), Dtype::BF16, vec![v, h], bf16_bytes(v * h, 0.08)));
        owned.push((format!("{pfx}.norm.weight"), Dtype::BF16, vec![h], bf16_ones(h)));
        owned.push(("lm_head.weight".into(), Dtype::BF16, vec![v, h], bf16_bytes(v * h, 0.08)));

        for l in 0..2 {
            let lp = format!("{pfx}.layers.{l}");
            owned.push((format!("{lp}.input_layernorm.weight"), Dtype::BF16, vec![h], bf16_ones(h)));
            owned.push((format!("{lp}.post_attention_layernorm.weight"), Dtype::BF16, vec![h], bf16_ones(h)));
            for kind in ["attn", "ffn"] {
                owned.push((format!("{lp}.hc_{kind}_fn"), Dtype::BF16, vec![24, 4 * h], bf16_bytes(24 * 4 * h, 0.02)));
                owned.push((format!("{lp}.hc_{kind}_base"), Dtype::F32, vec![24], f32_bytes(24, -0.1, 0.1)));
                owned.push((format!("{lp}.hc_{kind}_scale"), Dtype::F32, vec![3], f32_bytes(3, 0.05, 0.15)));
            }
        }

        // Layer 0: KDA (64 heads -> uneven TP3/TP6 + odd b_proj!) + Dense MLP
        let l0 = format!("{pfx}.layers.0");
        let c_tot = nkda * 128;
        for p in ["q_proj", "k_proj", "v_proj"] {
            owned.push((format!("{l0}.self_attn.{p}.weight"), Dtype::BF16, vec![c_tot, h], bf16_bytes(c_tot * h, 0.04)));
        }
        for p in ["q_conv1d", "k_conv1d", "v_conv1d"] {
            owned.push((format!("{l0}.self_attn.{p}.weight"), Dtype::F32, vec![c_tot, 1, 4], f32_bytes(c_tot * 4, -0.2, 0.2)));
        }
        owned.push((format!("{l0}.self_attn.f_a_proj.weight"), Dtype::BF16, vec![128, h], bf16_bytes(128 * h, 0.04)));
        owned.push((format!("{l0}.self_attn.f_b_proj.weight"), Dtype::BF16, vec![c_tot, 128], bf16_bytes(c_tot * 128, 0.04)));
        owned.push((format!("{l0}.self_attn.g_a_proj.weight"), Dtype::BF16, vec![128, h], bf16_bytes(128 * h, 0.04)));
        owned.push((format!("{l0}.self_attn.g_b_proj.weight"), Dtype::BF16, vec![c_tot, 128], bf16_bytes(c_tot * 128, 0.04)));
        owned.push((format!("{l0}.self_attn.b_proj.weight"), Dtype::BF16, vec![nkda, h], bf16_bytes(nkda * h, 0.05)));
        owned.push((format!("{l0}.self_attn.A_log"), Dtype::F32, vec![nkda], f32_bytes(nkda, -1.0, 0.2)));
        owned.push((format!("{l0}.self_attn.dt_bias"), Dtype::F32, vec![c_tot], f32_bytes(c_tot, -0.5, 0.5)));
        owned.push((format!("{l0}.self_attn.o_norm.weight"), Dtype::F32, vec![128], f32_bytes(128, 0.8, 1.2)));
        owned.push((format!("{l0}.self_attn.o_proj.weight"), Dtype::BF16, vec![h, c_tot], bf16_bytes(h * c_tot, 0.02)));
        owned.push((format!("{l0}.mlp.gate_proj.weight"), Dtype::BF16, vec![di, h], bf16_bytes(di * h, 0.04)));
        owned.push((format!("{l0}.mlp.up_proj.weight"), Dtype::BF16, vec![di, h], bf16_bytes(di * h, 0.04)));
        owned.push((format!("{l0}.mlp.down_proj.weight"), Dtype::BF16, vec![h, di], bf16_bytes(h * di, 0.04)));

        // Layer 1: MLA (64 heads, NoPE, kpool=4) + MoE (6 experts + shared_experts, mi=2048 -> uneven TP3/TP6!)
        let l1 = format!("{pfx}.layers.1");
        owned.push((format!("{l1}.self_attn.q_a_proj.weight"), Dtype::BF16, vec![q_lora, h], bf16_bytes(q_lora * h, 0.04)));
        owned.push((format!("{l1}.self_attn.q_a_layernorm.weight"), Dtype::BF16, vec![q_lora], bf16_ones(q_lora)));
        owned.push((format!("{l1}.self_attn.q_b_proj.weight"), Dtype::BF16, vec![nh * 256, q_lora], bf16_bytes(nh * 256 * q_lora, 0.03)));
        owned.push((format!("{l1}.self_attn.kv_a_proj_with_mqa.weight"), Dtype::BF16, vec![kv_lora, h], bf16_bytes(kv_lora * h, 0.04)));
        owned.push((format!("{l1}.self_attn.kv_a_layernorm.weight"), Dtype::BF16, vec![kv_lora], bf16_ones(kv_lora)));
        owned.push((format!("{l1}.self_attn.kv_b_proj.weight"), Dtype::BF16, vec![nh * 512, kv_lora], bf16_bytes(nh * 512 * kv_lora, 0.02)));
        owned.push((format!("{l1}.self_attn.o_proj.weight"), Dtype::BF16, vec![h, nh * 256], bf16_bytes(h * nh * 256, 0.02)));
        owned.push((format!("{l1}.self_attn.indexer.wq_b.weight"), Dtype::BF16, vec![32 * 128, q_lora], bf16_bytes(32 * 128 * q_lora, 0.04)));
        owned.push((format!("{l1}.self_attn.indexer.wk.weight"), Dtype::BF16, vec![128, h], bf16_bytes(128 * h, 0.04)));
        owned.push((format!("{l1}.self_attn.indexer.k_norm.weight"), Dtype::BF16, vec![128], bf16_ones(128)));
        owned.push((format!("{l1}.self_attn.indexer.k_norm.bias"), Dtype::BF16, vec![128], bf16_bytes(128, 0.01)));
        owned.push((format!("{l1}.self_attn.indexer.weights_proj.weight"), Dtype::BF16, vec![32, h], bf16_bytes(32 * h, 0.04)));
        owned.push((format!("{l1}.self_attn.indexer.index_kpool_compress_gate"), Dtype::BF16, vec![128, h], bf16_bytes(128 * h, 0.04)));
        owned.push((format!("{l1}.self_attn.indexer.index_kpool_compress_ape"), Dtype::BF16, vec![4, 128], bf16_bytes(4 * 128, 0.04)));

        owned.push((format!("{l1}.mlp.gate.weight"), Dtype::BF16, vec![nexp, h], bf16_bytes(nexp * h, 0.06)));
        // Well-separated expert bias avoids artificial discrete top-2 tie-break flips across TP reduction orders
        // while `gate.weight` still produces distinct continuous routing weights `topk_w` per token.
        let router_bias: Vec<u8> = [2.0f32, -2.0, -2.0, 2.0, -2.0, -2.0]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        owned.push((format!("{l1}.mlp.gate.e_score_correction_bias"), Dtype::F32, vec![nexp], router_bias));
        owned.push((format!("{l1}.mlp.shared_experts.gate_proj.weight"), Dtype::BF16, vec![mi, h], bf16_bytes(mi * h, 0.03)));
        owned.push((format!("{l1}.mlp.shared_experts.up_proj.weight"), Dtype::BF16, vec![mi, h], bf16_bytes(mi * h, 0.03)));
        owned.push((format!("{l1}.mlp.shared_experts.down_proj.weight"), Dtype::BF16, vec![h, mi], bf16_bytes(h * mi, 0.03)));
        for e in 0..nexp {
            owned.push((format!("{l1}.mlp.experts.{e}.gate_proj.weight"), Dtype::BF16, vec![mi, h], bf16_bytes(mi * h, 0.03)));
            owned.push((format!("{l1}.mlp.experts.{e}.up_proj.weight"), Dtype::BF16, vec![mi, h], bf16_bytes(mi * h, 0.03)));
            owned.push((format!("{l1}.mlp.experts.{e}.down_proj.weight"), Dtype::BF16, vec![h, mi], bf16_bytes(h * mi, 0.03)));
        }

        let mut views = BTreeMap::new();
        for (nm, dt, sh, buf) in &owned {
            views.insert(nm.as_str(), TensorView::new(*dt, sh.clone(), buf)?);
        }
        safetensors::serialize_to_file(views, None, &model_dir.join("model.safetensors"))?;
        drop(owned);

        // 2. Write synthetic 1-layer DFlash2 drafter (32Q / 8KV -> TP3 [12Q/3KV, 12Q/3KV, 8Q/2KV], TP6 [8Q/2KV x2, 4Q/1KV x4])
        let d_cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": h,
            "intermediate_size": di,
            "num_hidden_layers": 1,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": v,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "sliding_window": 2048,
            "is_causal": false,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 6271,
                "selector_rank": 64,
                "selector_top_k": 16,
                "target_layer_ids": [0, 1]
            }
        });
        std::fs::write(draft_dir.join("config.json"), d_cfg.to_string())?;
        let mut down: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        down.push(("fc.weight".into(), Dtype::BF16, vec![h, 2 * h], bf16_bytes(h * 2 * h, 0.04)));
        down.push(("hidden_norm.weight".into(), Dtype::BF16, vec![h], bf16_ones(h)));
        down.push(("norm.weight".into(), Dtype::BF16, vec![h], bf16_ones(h)));
        down.push(("layers.0.input_layernorm.weight".into(), Dtype::BF16, vec![h], bf16_ones(h)));
        down.push(("layers.0.post_attention_layernorm.weight".into(), Dtype::BF16, vec![h], bf16_ones(h)));
        down.push(("layers.0.self_attn.q_norm.weight".into(), Dtype::BF16, vec![128], bf16_ones(128)));
        down.push(("layers.0.self_attn.k_norm.weight".into(), Dtype::BF16, vec![128], bf16_ones(128)));
        down.push(("layers.0.self_attn.q_proj.weight".into(), Dtype::BF16, vec![32 * 128, h], bf16_bytes(32 * 128 * h, 0.04)));
        down.push(("layers.0.self_attn.k_proj.weight".into(), Dtype::BF16, vec![8 * 128, h], bf16_bytes(8 * 128 * h, 0.04)));
        down.push(("layers.0.self_attn.v_proj.weight".into(), Dtype::BF16, vec![8 * 128, h], bf16_bytes(8 * 128 * h, 0.04)));
        down.push(("layers.0.self_attn.o_proj.weight".into(), Dtype::BF16, vec![h, 32 * 128], bf16_bytes(h * 32 * 128, 0.03)));
        down.push(("layers.0.mlp.gate_proj.weight".into(), Dtype::BF16, vec![di, h], bf16_bytes(di * h, 0.04)));
        down.push(("layers.0.mlp.up_proj.weight".into(), Dtype::BF16, vec![di, h], bf16_bytes(di * h, 0.04)));
        down.push(("layers.0.mlp.down_proj.weight".into(), Dtype::BF16, vec![h, di], bf16_bytes(h * di, 0.04)));
        let ng = h / 16;
        for cnm in ["attention_conv", "mlp_conv"] {
            down.push((format!("layers.0.{cnm}.base_kernel"), Dtype::BF16, vec![2, 2, h], bf16_bytes(4 * h, 0.05)));
            down.push((format!("layers.0.{cnm}.kernel_projection.weight"), Dtype::BF16, vec![4 * ng, h], bf16_bytes(4 * ng * h, 0.04)));
        }
        down.push(("candidate_selector.predecessor_codebook".into(), Dtype::BF16, vec![v, 64], bf16_bytes(v * 64, 0.05)));
        down.push(("candidate_selector.successor_codebook".into(), Dtype::BF16, vec![v, 64], bf16_bytes(v * 64, 0.05)));
        down.push(("candidate_selector.hidden_projection.weight".into(), Dtype::BF16, vec![64, h], bf16_bytes(64 * h, 0.04)));
        let mut dviews = BTreeMap::new();
        for (nm, dt, sh, buf) in &down {
            dviews.insert(nm.as_str(), TensorView::new(*dt, sh.clone(), buf)?);
        }
        safetensors::serialize_to_file(dviews, None, &draft_dir.join("model.safetensors"))?;
        drop(down);

        // Prompt length 385: non-multiple of 3 AND non-multiple of 6 AND >= 64 * 6 -> exercises uneven SP prefill on TP3 & TP6!
        let prompt: Vec<u32> = (0..385usize).map(|i| ((i * 73 + 17) % (v - 1)) as u32).collect();
        let verify_toks: Vec<u32> = vec![11, 29, 103, 517];

        struct StageCacheOffGuard;
        impl Drop for StageCacheOffGuard {
            fn drop(&mut self) {
                crate::opts::test_set(crate::opt!("stage-cache"), None);
            }
        }
        crate::opts::test_set(crate::opt!("stage-cache"), Some("off"));
        let _sc_guard = StageCacheOffGuard;

        #[derive(Debug)]
        struct RunOut {
            pf_top: Vec<(f32, u32)>,
            pf_lse: f64,
            pf_t_stats: (f32, f64),
            dec_top: Vec<(f32, u32)>,
            ver_tops: Vec<Vec<(f32, u32)>>,
            taps_v: Vec<f32>,
            th_v: Vec<f32>,
            dft_h_norm: Vec<f32>,
            iso_th_v: Vec<f32>,
            iso_dft_h_norm: Vec<f32>,
            dft_greedy: Vec<u32>,
            dft_sampled_q_dists: Vec<Vec<(u32, f32)>>,
        }

        // Fixed deterministic taps [385, 2*H] for zero-noise isolated DFlash2 TP=1 vs TP=3/6 parity!
        let iso_taps_u16: Vec<u16> = {
            let raw = bf16_bytes(prompt.len() * 2 * h, 0.5);
            crate::podread::pod_vec::<u16>(&raw)
        };

        let run_world = |world: usize| -> Result<RunOut> {
            let xps: Vec<Glm53Xport> = if world == 1 {
                vec![Glm53Xport::solo(h)]
            } else {
                Glm53Xport::loopback_group(world, h)
            };
            let handles: Vec<_> = xps
                .into_iter()
                .enumerate()
                .map(|(rank, xport)| {
                    let md = model_dir.clone();
                    let dd = draft_dir.clone();
                    let prompt = prompt.clone();
                    let verify_toks = verify_toks.clone();
                    let iso_taps_u16 = iso_taps_u16.clone();
                    std::thread::spawn(move || -> Result<Option<RunOut>> {
                        let dev = CudaDevice::new(0)?;
                        let kernels: &'static Glm53Kernels = Box::leak(Box::new(Glm53Kernels::load(&dev)?));
                        let pack = Glm53Pack::open(&md, None)?;
                        let shard = Glm53Shard::new(&pack.cfg, world, rank)?;
                        let weights = Glm53Weights::load_with_dense_dtype(&dev, &pack, &shard, false, DenseDtype::Bf12)?;
                        let mut eng = Glm53Engine::new_with_kernels(&dev, kernels, weights, xport, false)?;
                        let mut sc = Glm53Scratch::alloc(&dev, &eng.weights.cfg, &eng.weights.shard, 1024)?;
                        let mut state = Glm53SequenceState::alloc(&dev, &eng.weights.cfg, &eng.weights.shard, 1024, KvMode::Bf12, false)?;
                        let drafter = Glm53Drafter::load_with_kernels(&dev, kernels, &dd, &eng.weights, false)?;
                        let mut dw = DrafterWorkspace::alloc(&dev, &drafter.weights, eng.weights.shard.vocab_local())?;
                        let mut dslot = DrafterKvSlot::alloc(&dev, &drafter.weights)?;

                        // A. Prefill 385 tokens (uneven SP prefill + taps!)
                        let logits_ptr = dp(&sc.logits_local);
                        eng.prefill_chunk(
                            &mut state,
                            &mut sc,
                            &prompt,
                            None,
                            None,
                            true,
                            Some(super::TapRequest {
                                layer_ids: &drafter.weights.cfg.tap_layer_ids,
                                dst_ptr: dp(&dw.taps_bf16),
                            }),
                            false,
                        )?;
                        let pf_cands = eng.gather_topk64_rows(&mut sc, logits_ptr, 1)?;
                        let pf_lse = eng.gather_log_softmax_stats(&mut sc, logits_ptr, 1, &[-1])?;
                        let pf_t = eng.gather_log_softmax_stats_temp(&mut sc, logits_ptr, &[0], &[-1], &[1.25])?;
                        let _bins = eng.compute_nucleus_bins_rows(&mut sc, logits_ptr, &[0], &[pf_t[0].0], &[1.25])?;

                        // B. Drafter inject_ctx (385 rows) + propose greedy & sampled T=0.8
                        let taps_v: Vec<f32> = crate::glm53::gpu::dtoh_subslice(
                            &dev,
                            &dw.taps_bf16,
                            prompt.len() * drafter.weights.cfg.tap_concat_dim(),
                        )?
                        .into_iter()
                        .map(|b| half::bf16::from_bits(b).to_f32())
                        .collect();
                        drafter.inject_ctx(&mut dw, &mut dslot, &eng.xport, 0, prompt.len())?;
                        kernels.sync()?;
                        let th_v: Vec<f32> = crate::glm53::gpu::dtoh_subslice(
                            &dev,
                            &dw.th_bf16,
                            prompt.len() * h,
                        )?
                        .into_iter()
                        .map(|b| half::bf16::from_bits(b).to_f32())
                        .collect();
                        let g_prop = drafter.propose(
                            &mut dw,
                            &dslot,
                            &eng.weights,
                            &eng.xport,
                            42,
                            &DrafterSampleCfg::default(),
                            None,
                            &[0.5; 8],
                        )?;
                        let s_cfg = DrafterSampleCfg {
                            temperature: 0.8,
                            top_p: 0.9,
                            ..DrafterSampleCfg::default()
                        };
                        let s_prop = drafter.propose(
                            &mut dw,
                            &dslot,
                            &eng.weights,
                            &eng.xport,
                            42,
                            &s_cfg,
                            None,
                            &[0.25; 8],
                        )?;

                        let dft_h_u16 = crate::glm53::gpu::dtoh_subslice(
                            &dev,
                            &dw.h_norm,
                            drafter.weights.cfg.num_draft_tokens() * h,
                        )?;
                        let dft_h_norm: Vec<f32> = dft_h_u16
                            .into_iter()
                            .map(|b| half::bf16::from_bits(b).to_f32())
                            .collect();

                        // B2. Zero-noise isolated DFlash2 parity (exact identical taps across TP=1/3/6)
                        dslot.reset();
                        dev.htod_sync_copy_into(&iso_taps_u16, &mut dw.taps_bf16.slice_mut(0..iso_taps_u16.len()))?;
                        drafter.inject_ctx(&mut dw, &mut dslot, &eng.xport, 0, prompt.len())?;
                        kernels.sync()?;
                        let iso_th_v: Vec<f32> = crate::glm53::gpu::dtoh_subslice(
                            &dev,
                            &dw.th_bf16,
                            prompt.len() * h,
                        )?
                        .into_iter()
                        .map(|b| half::bf16::from_bits(b).to_f32())
                        .collect();
                        let _ = drafter.propose(
                            &mut dw,
                            &dslot,
                            &eng.weights,
                            &eng.xport,
                            42,
                            &DrafterSampleCfg::default(),
                            None,
                            &[0.5; 8],
                        )?;
                        let iso_dft_h_norm: Vec<f32> = crate::glm53::gpu::dtoh_subslice(
                            &dev,
                            &dw.h_norm,
                            drafter.weights.cfg.num_draft_tokens() * h,
                        )?
                        .into_iter()
                        .map(|b| half::bf16::from_bits(b).to_f32())
                        .collect();

                        // C. Decode M=1
                        eng.forward_decode_or_verify(&mut state, &mut sc, &[42], false, false, None)?;
                        let dec_cands = eng.gather_topk64_rows(&mut sc, logits_ptr, 1)?;

                        // D. Verify M=4 (record_snap=true -> KDA journal + MLA split-K!)
                        eng.forward_decode_or_verify(&mut state, &mut sc, &verify_toks, true, false, None)?;
                        let ver_cands = eng.gather_topk64_rows(&mut sc, logits_ptr, verify_toks.len())?;

                        if rank == 0 {
                            Ok(Some(RunOut {
                                pf_top: pf_cands[0].clone(),
                                pf_lse: pf_lse[0].0,
                                pf_t_stats: (pf_t[0].0, pf_t[0].1),
                                dec_top: dec_cands[0].clone(),
                                ver_tops: ver_cands,
                                taps_v,
                                th_v,
                                dft_h_norm,
                                iso_th_v,
                                iso_dft_h_norm,
                                dft_greedy: g_prop.tokens,
                                dft_sampled_q_dists: s_prop.q_dists,
                            }))
                        } else {
                            Ok(None)
                        }
                    })
                })
                .collect();
            let mut rank0 = None;
            for jh in handles {
                let r = jh.join().map_err(|_| anyhow::anyhow!("loopback worker panicked"))??;
                if r.is_some() {
                    rank0 = r;
                }
            }
            rank0.ok_or_else(|| anyhow::anyhow!("missing rank 0 result"))
        };

        let ref1 = run_world(1)?;
        for world in [3usize, 6usize] {
            let got = run_world(world)?;
            assert_eq!(got.pf_top[0].1, ref1.pf_top[0].1, "TP={world} prefill top-1 token mismatch");
            assert!(
                (got.pf_top[0].0 - ref1.pf_top[0].0).abs() < 0.08,
                "TP={world} prefill top-1 logit {} vs {}",
                got.pf_top[0].0,
                ref1.pf_top[0].0
            );
            assert!(
                (got.pf_lse - ref1.pf_lse).abs() < 0.08,
                "TP={world} prefill lse {} vs {}",
                got.pf_lse,
                ref1.pf_lse
            );
            assert!(
                (got.pf_t_stats.0 - ref1.pf_t_stats.0).abs() < 0.08,
                "TP={world} sampled T=0.8 gmax {} vs {}",
                got.pf_t_stats.0,
                ref1.pf_t_stats.0
            );
            assert_eq!(got.dec_top[0].1, ref1.dec_top[0].1, "TP={world} decode M=1 top-1 mismatch");
            for r in 0..verify_toks.len() {
                assert_eq!(
                    got.ver_tops[r][0].1, ref1.ver_tops[r][0].1,
                    "TP={world} verify row {r} top-1 mismatch"
                );
                assert!(
                    (got.ver_tops[r][0].0 - ref1.ver_tops[r][0].0).abs() < 0.08,
                    "TP={world} verify row {r} logit {} vs {}",
                    got.ver_tops[r][0].0,
                    ref1.ver_tops[r][0].0
                );
            }
            // Drafter backbone hidden-state parity (`fc` + uneven GQA `[3,3,2]`/`[2,2,1,1,1,1]` + MLP + final_norm)
            let max_abs = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b.iter()).fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
            };
            let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&x, &y) in a.iter().zip(b.iter()) {
                    let (xf, yf) = (x as f64, y as f64);
                    dot += xf * yf;
                    na += xf * xf;
                    nb += yf * yf;
                }
                dot / (na.sqrt() * nb.sqrt()).max(1e-30)
            };
            let taps_diff = max_abs(&got.taps_v, &ref1.taps_v);
            let taps_cos = cos_sim(&got.taps_v, &ref1.taps_v);
            let th_diff = max_abs(&got.th_v, &ref1.th_v);
            let th_cos = cos_sim(&got.th_v, &ref1.th_v);
            let max_h_diff = max_abs(&got.dft_h_norm, &ref1.dft_h_norm);
            let dft_h_cos = cos_sim(&got.dft_h_norm, &ref1.dft_h_norm);
            let iso_th_diff = max_abs(&got.iso_th_v, &ref1.iso_th_v);
            let iso_th_cos = cos_sim(&got.iso_th_v, &ref1.iso_th_v);
            let iso_h_diff = max_abs(&got.iso_dft_h_norm, &ref1.iso_dft_h_norm);
            let iso_h_cos = cos_sim(&got.iso_dft_h_norm, &ref1.iso_dft_h_norm);
            assert!(
                taps_diff < 0.05 && taps_cos > 0.9999,
                "TP={world} target taps max_diff={taps_diff:.5} cos={taps_cos:.6}"
            );
            assert!(
                th_diff < 0.15 && th_cos > 0.9998,
                "TP={world} DFlash2 target_hidden max_diff={th_diff:.5} cos={th_cos:.6}"
            );
            assert!(
                max_h_diff < 0.20 && dft_h_cos > 0.9995,
                "TP={world} DFlash2 end-to-end hidden max_diff={max_h_diff:.5} cos={dft_h_cos:.6} (taps_diff={taps_diff:.5}, th_diff={th_diff:.5})"
            );
            // Zero-noise isolated DFlash2 parity (1-2 BF16 ULPs at |x|~=4 -> 0.03125..0.0625, cos > 0.99995)
            assert!(
                iso_th_diff < 0.065 && iso_th_cos > 0.99995,
                "TP={world} isolated DFlash2 th max_diff={iso_th_diff:.5} cos={iso_th_cos:.6}"
            );
            assert!(
                iso_h_diff < 0.065 && iso_h_cos > 0.99995,
                "TP={world} isolated DFlash2 final hidden max_diff={iso_h_diff:.5} cos={iso_h_cos:.6}"
            );
            // Every draft step must also produce valid normalized T=0.8 Leviathan proposal distributions
            // (note: on uniform random weights, per-rank 512/V_local 2-bit shortlist admits more candidates
            // at higher TP than 512/V at TP=1, so hidden-state parity above is the exact transformer invariant!)
            assert_eq!(got.dft_greedy.len(), ref1.dft_greedy.len());
            assert_eq!(got.dft_sampled_q_dists.len(), ref1.dft_sampled_q_dists.len());
            for (step, gd) in got.dft_sampled_q_dists.iter().enumerate() {
                assert!(!gd.is_empty(), "TP={world} DFlash2 step {step} empty q_dist");
                let sum_p: f32 = gd.iter().map(|&(_, p)| p).sum();
                assert!((sum_p - 1.0).abs() < 1e-3, "TP={world} DFlash2 step {step} q_dist sum={sum_p}");
            }
            eprintln!(
                "TP={world} PASS: pf_logit={:.4}/{:.4} lse={:.4}/{:.4} dec_tok={} ver_toks={:?} taps={:.5}(cos={:.6}) dft_h={:.5}(cos={:.6}) iso_dft=(th={:.5}, h={:.5}, cos={:.6})",
                got.pf_top[0].0,
                ref1.pf_top[0].0,
                got.pf_lse,
                ref1.pf_lse,
                got.dec_top[0].1,
                got.ver_tops.iter().map(|v| v[0].1).collect::<Vec<_>>(),
                taps_diff,
                taps_cos,
                max_h_diff,
                dft_h_cos,
                iso_th_diff,
                iso_h_diff,
                iso_h_cos
            );
        }
        Ok(())
    }
}

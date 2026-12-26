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
    DenseMlpWeights, Glm53Weights, KdaWeights, LayerAttnWeights, LayerMlpWeights, LinearWeight,
    MlaWeights, MoeExperts, MoeMlpWeights,
};
use crate::glm53::gpu::{dp, Glm53Kernels, Glm53L2PacedArgs, KArgs, MAX_TREE_GLM53, MAX_VERIFY_GLM53};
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
        self.all_reduce_bf16_paced(y_out_ptr, sc, m * h, l2_pf)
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
            // Wave 6A: Single-Launch Fused Chunk-16 BF16 Tensor-Core WY KDA Prefill!
            // Eliminates 18.2 GB/4K intermediate WY DRAM traffic across 34 KDA layers by keeping
            // FP32 S^T[128,128] 100% in registers across all chunks and fusing Conv1d+SiLU+L2+WY16+RMSNorm.
            if nkda_loc >= 48 {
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
    ) -> Result<()> {
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let shard = &self.weights.shard;
        let h = cfg.hidden_size;
        let nh_loc = shard.n_heads_local();
        let q_lora = cfg.q_lora_rank;
        let kv_a_stride = mw.kv_a_proj.n_out();
        let cpos_ptr = dp(&sc.cache_pos_dev);
        let rpos_ptr = if tree_mode { dp(&sc.rope_pos_dev) } else { cpos_ptr };
        let kvl_ptr = dp(&sc.kv_lens_dev);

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
                            .v(1e-6f32),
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
                                .v(m as i32),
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
                                .v(cfg.index_topk as i32),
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
                        k.launch(
                            "glm53_dsa_select_topk_kpool",
                            (sub as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&sc.idx_scores))
                                .v(sub_kvl_ptr)
                                .v(dst_idx)
                                .v(dst_cnt)
                                .v(sub as i32)
                                .v(sc.score_stride as i32)
                                .v(SEL_STRIDE as i32)
                                .v(cfg.index_topk as i32),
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
                            k.launch(
                                "glm53_dsa_select_topk_tokens",
                                (sub as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&sc.idx_scores))
                                    .v(sub_kvl_ptr)
                                    .v(dp(&sc.sel_indices))
                                    .v(dp(&sc.sel_counts))
                                    .v(sub as i32)
                                    .v(sc.score_stride as i32)
                                    .v(SEL_STRIDE as i32)
                                    .v(cfg.index_topk as i32),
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
        self.all_reduce_bf16_paced(y_out_ptr, sc, m * h, l2_pf)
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

                if m <= MAX_VERIFY_GLM53 || crate::numerics::numerics_bitwise() {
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
                        let grid_tiles_prep = max_t_c.min(if cm <= 2 { 16 } else { 48 });
                        let grid_tiles_w13 = max_t_c.min(if cm <= 2 {
                            16
                        } else if cm <= 8 {
                            48
                        } else {
                            64
                        });
                        let grid_tiles_swi = max_t_c.min(if cm <= 2 { 16 } else { 64 });
                        let grid_tiles_w2 = max_t_c.min(if cm <= 2 { 8 } else { 16 });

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
                        .v(shard.e0 as i32)
                        .v(shard.e1 as i32),
                )?;

                if m == 1 {
                    k.launch(
                        "glm53_exl3_moe_w13_proj",
                        ((i_moe / 16) as u32, total_pairs as u32, 2),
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
                            .v(i_moe as i32)
                            .v(h as i32)
                            .v(shard.e0 as i32)
                            .v(shard.e1 as i32)
                            .v(*expert_bits as i32)
                            .v(cb),
                    )?;
                    k.launch(
                        "glm53_exl3_moe_swiglu_prep_w2",
                        ((i_moe / 128) as u32, total_pairs as u32, 1),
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
                            .v(i_moe as i32)
                            .v(shard.e0 as i32)
                            .v(shard.e1 as i32)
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
                            .v(i_moe as i32)
                            .v(shard.e0 as i32)
                            .v(shard.e1 as i32)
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
                            .v(shard.e0 as i32)
                            .v(shard.e1 as i32)
                            .v(max_tiles as i32),
                    )?;
                    if *expert_bits == 4 && i_moe % 128 == 0 && h % 128 == 0 {
                        k.launch(
                            "glm53_exl3_moe_w13_grouped_k4",
                            ((i_moe / 128) as u32, max_tiles as u32, 2),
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
                                .v(i_moe as i32)
                                .v(h as i32)
                                .v(cb),
                        )?;
                    } else {
                        k.launch(
                            "glm53_exl3_moe_w13_grouped",
                            ((i_moe / 16) as u32, max_tiles as u32, 2),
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
                                .v(i_moe as i32)
                                .v(h as i32)
                                .v(*expert_bits as i32)
                                .v(cb),
                        )?;
                    }
                    k.launch(
                        "glm53_exl3_moe_swiglu_prep_w2",
                        ((i_moe / 128) as u32, total_pairs as u32, 1),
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
                            .v(i_moe as i32)
                            .v(shard.e0 as i32)
                            .v(shard.e1 as i32)
                            .v(cfg.swiglu_limit),
                    )?;
                    if *expert_bits == 4 && i_moe % 128 == 0 && h % 128 == 0 {
                        k.launch(
                            "glm53_exl3_moe_w2_grouped_k4",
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
                                .v(i_moe as i32)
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
                                .v(i_moe as i32)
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
                        .v(shard.e0 as i32)
                        .v(shard.e1 as i32),
                )?;
            }
        }
        // One single combined all-reduce across BOTH TP-sharded shared_experts AND routed experts!
        self.all_reduce_bf16_paced_dpdl(y_out_ptr, sc, m * h, moe_dpdl_slices, l2_pf)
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
            let save_for_mtp = !tree_mode && cfg.index_share_for_mtp_iteration && Some(l) == last_mla_layer;
            let record_hidraft = crate::hidraft::enabled() && Some(l) == mid_mla_layer && m <= MAX_VERIFY_GLM53;
            match (&lw.attn, &state.layers[l]) {
                (LayerAttnWeights::Kda(kw), LayerState::Kda { kda_ord, st }) => {
                    self.run_kda_attn(kw, st, *kda_ord, dp(&sc.h_norm), dp(&sc.block_out), sc, m, record_snap, tree_mode, attn_pf.as_ref())?;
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
                    )?;
                    if let Some(t0) = t_s1 { t_mla += sync_ms(k, t0)?; }
                }
                _ => unreachable!("mismatched attn weights/state at layer {l}"),
            }

            let t_s2 = if pf_prof { Some(std::time::Instant::now()) } else { None };
            if use_mhc_l2_strips {
                let mf = lw.mhc_ffn.as_ref().expect("mhc_ffn");
                let mut off = 0usize;
                while off < m {
                    let sub = (m - off).min(MHC_STRIP_M);
                    let h_off = (off * h * 2) as u64;
                    let s_off = (off * 4 * h * 2) as u64;
                    k.launch(
                        "glm53_mhc_post_mix_sq",
                        (sub as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.streams) + s_off)
                            .v(dp(&sc.block_out) + h_off)
                            .v(0u64)
                            .v(dp(&sc.mhc_post) + (off * 4 * 4) as u64)
                            .v(dp(&sc.mhc_comb) + (off * 16 * 4) as u64)
                            .v(dp(&sc.mhc_row_sq) + (off * 4) as u64)
                            .v(0u64)
                            .v(sub as i32)
                            .v(h as i32)
                            .v(-1i32)
                            .v(0i32),
                    )?;
                    k.cublas_bf16_gemm_f32_out_on(
                        k.stream,
                        dp(&sc.streams) + s_off,
                        dp(&mf.fn_w),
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
                            .v(dp(&mf.base_b))
                            .v(dp(&mf.scale_s))
                            .v(dp(&lw.post_attn_norm))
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
                    self.all_reduce_bf16_paced(dp(&sc.block_out), sc, m * h, mlp_pf.as_ref())?;
                    if let Some(t0) = t_s3 { t_dmlp += sync_ms(k, t0)?; }
                }
                LayerMlpWeights::Moe(mw) => {
                    self.run_moe_mlp(mw, dp(&sc.h_norm), dp(&sc.block_out), sc, m, defer_shared_add, mlp_pf.as_ref())?;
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
                let (tap_base, tap_idx, n_taps) = tap_match.unwrap_or((0u64, -1i32, 0i32));
                if l + 1 < n_layers {
                    let nl = &self.weights.layers[l + 1];
                    let ma_next = nl.mhc_attn.as_ref().expect("mhc_attn");
                    let mut off = 0usize;
                    while off < m {
                        let sub = (m - off).min(MHC_STRIP_M);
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
                                .v(dp(&sc.block_out) + h_off)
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
                            dp(&ma_next.fn_w),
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
                                .v(dp(&ma_next.base_b))
                                .v(dp(&ma_next.scale_s))
                                .v(dp(&nl.input_norm))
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
                } else {
                    k.launch(
                        "glm53_mhc_post_mix_sq",
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.streams))
                            .v(dp(&sc.block_out))
                            .v(add_base)
                            .v(dp(&sc.mhc_post))
                            .v(dp(&sc.mhc_comb))
                            .v(0u64)
                            .v(tap_base)
                            .v(m as i32)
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
            return Ok(());
        }
        let (fn_off, fn_m) = if final_norm_last_row_only && m > 1 { (m - 1, 1usize) } else { (0usize, m) };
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
        )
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
    ) -> Result<()> {
        let m = tok_ids.len();
        ensure!(m > 0 && m <= MAX_M, "prefill_chunk m={m} out of 1..={MAX_M}");
        ensure!(state.seq_len + m <= state.max_seq_len, "prefill exceeds max_seq_len {}", state.max_seq_len);
        self.xport.check("prefill_chunk:pre")?;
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

        self.run_backbone(state, sc, m, p0 + m, 1, false, false, false, taps, compute_last_logits, true)?;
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
            // Place the last prompt row's post-norm hidden state into row 0 of `sc.h_prev` so
            // head and all TP workers read the exact same `dp(&sc.h_prev)` pointer for MTP warmup!
            if m > 1 {
                k.dtod_async(dp(&sc.h_prev), last_h_ptr, h * 2)?;
            }
        }
        self.xport.check("prefill_chunk:post")?;
        state.seq_len += m;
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
        self.graphs.enabled = saved_en && use_graph;
        let gkey = (m, split_k, record_snap && m > 1, false, taps.is_some(), state.state_tag());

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
        self.graphs.enabled = saved_en && use_graph;
        let gkey = (m, split_k, true, true, taps.is_some(), state.state_tag());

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
                        .v(state.n_mla as i32),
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
                            .v(state.n_mla as i32),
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
                            .v(state.n_mla as i32),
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
                        .v(state.n_mla as i32),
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
                            .v(state.n_mla as i32),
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
                            .v(state.n_mla as i32),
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
        let c_loc = shard.kda_channels_local();

        self.run_kda_front_projs(kw, x_in_ptr, sc, m_tot)?;

        for &(slot_idx, row_off, r_s, _, use_snap) in spans {
            let (kda_ord, st) = match &slots[slot_idx].layers[layer_idx] {
                LayerState::Kda { kda_ord, st } => (*kda_ord, st),
                _ => unreachable!("mismatched kda state at layer {layer_idx}"),
            };
            let rc_b = (row_off * c_loc * 2) as u64;
            let rb_b = (row_off * nkda_loc * 2) as u64;
            let (snap_q_ptr, snap_k_ptr, snap_v_ptr) = if use_snap {
                let off_b = ((kda_ord * MAX_VERIFY_GLM53 + row_off) * 3 * c_loc * 2) as u64;
                (
                    dp(&sc.snap_q_slab) + off_b,
                    dp(&sc.snap_k_slab) + off_b,
                    dp(&sc.snap_v_slab) + off_b,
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
                    .v(dp(&sc.kda_xq) + rc_b)
                    .v(dp(&sc.kda_xk) + rc_b)
                    .v(dp(&sc.kda_xv) + rc_b)
                    .v(dp(&kw.q_conv1d))
                    .v(dp(&kw.k_conv1d))
                    .v(dp(&kw.v_conv1d))
                    .v(dp(&st.q_conv))
                    .v(dp(&st.k_conv))
                    .v(dp(&st.v_conv))
                    .v(dp(&sc.kda_oq) + rc_b)
                    .v(dp(&sc.kda_ok) + rc_b)
                    .v(dp(&sc.kda_ov) + rc_b)
                    .v(snap_q_ptr)
                    .v(snap_k_ptr)
                    .v(snap_v_ptr)
                    .v(r_s as i32)
                    .v(c_loc as i32),
            )?;
            if use_snap {
                let j_b = ((kda_ord * KDA_JOURNAL_CAP + row_off) * c_loc * 4) as u64;
                k.launch(
                    "glm53_kda_recurrent_journal",
                    ((nkda_loc * 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.kda_oq) + rc_b)
                        .v(dp(&sc.kda_ok) + rc_b)
                        .v(dp(&sc.kda_ov) + rc_b)
                        .v(dp(&sc.kda_fb) + rc_b)
                        .v(dp(&sc.kda_beta) + rb_b)
                        .v(dp(&kw.a_log))
                        .v(dp(&kw.dt_bias))
                        .v(dp(&st.rec_s))
                        .v(dp(&sc.kda_out) + rc_b)
                        .v(dp(&sc.j_sk_slab) + j_b)
                        .v(dp(&sc.j_sg_slab) + j_b)
                        .v(dp(&sc.j_delta_slab) + j_b)
                        .v(dp(&sc.kda_j_len_dev))
                        .v(r_s as i32)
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
                        .v(dp(&sc.kda_oq) + rc_b)
                        .v(dp(&sc.kda_ok) + rc_b)
                        .v(dp(&sc.kda_ov) + rc_b)
                        .v(dp(&sc.kda_fb) + rc_b)
                        .v(dp(&sc.kda_beta) + rb_b)
                        .v(dp(&kw.a_log))
                        .v(dp(&kw.dt_bias))
                        .v(dp(&st.rec_s))
                        .v(dp(&sc.kda_out) + rc_b)
                        .v(0u64)
                        .v(0u64)
                        .v(0u64)
                        .v(0u64)
                        .v(r_s as i32)
                        .v(nkda_loc as i32)
                        .v(cfg.linear_gate_lower_bound),
                )?;
            }
        }

        k.launch(
            "glm53_kda_o_norm_sigmoid",
            (nkda_loc as u32, m_tot as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.kda_out))
                .v(dp(&sc.kda_gb))
                .v(dp(&kw.o_norm))
                .v(m_tot as i32)
                .v(nkda_loc as i32)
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
                            .v(1e-6f32),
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
                            .v(r_s as i32),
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
                    k.launch(
                        "glm53_dsa_select_topk_kpool",
                        (r_s as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.idx_scores))
                            .v(kvl_sub)
                            .v(sel_idx_sub)
                            .v(sel_cnt_sub)
                            .v(r_s as i32)
                            .v(sc.score_stride as i32)
                            .v(SEL_STRIDE as i32)
                            .v(cfg.index_topk as i32),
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
                    k.launch(
                        "glm53_dsa_select_topk_tokens",
                        (r_s as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&sc.idx_scores))
                            .v(kvl_sub)
                            .v(sel_idx_sub)
                            .v(sel_cnt_sub)
                            .v(r_s as i32)
                            .v(sc.score_stride as i32)
                            .v(SEL_STRIDE as i32)
                            .v(cfg.index_topk as i32),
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
        // Sync before mutating zero-copy `MappedBuf` inputs (0-overhead after gather_topk64, protects Sarathi chunks!)
        self.kernels.sync()?;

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
                        me.run_moe_mlp(mw, dp(&sc_ref.h_norm), dp(&sc_ref.block_out), sc_ref, m_tot, false, mlp_pf.as_ref())?;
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
        self.run_moe_mlp(&mtp.mlp, dp(&sc.h_norm), dp(&sc.block_out), sc, m, false, None)?;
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
}

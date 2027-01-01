//! `nemochonk::model` — Core GPU forward pass for NemoChonk (`Nano-95B` & `Flash-422B`):
//!   - 40 / 52 hybrid blocks (`wide_residual` + `GDP-J3` + `DSA MQA` + `Dense` + `ShortcutMoe`)
//!   - Fused `[D + D_lat]` single-AllReduce for `ShortcutMoe` blocks on `TP > 1`
//!   - Bundled 1-layer MoE `MTP` (`depth = 3`, BF16 KV, `shortcut_moe` switch for Nano vs Flash)
//!   - 0-ULP speculative GDP + KV rollback for partial MTP acceptance
//!   - Single-graph-capturable decode/verify via `crate::cuda_graph::GraphCache`!

pub mod scratch;
pub mod stage;
pub mod state;

use crate::cuda_graph::GraphCache;
use crate::nemochonk::config::RouterBiasSpace;
use crate::nemochonk::gpu::weights::{
    DenseW2ColDev, DsaIndexerDev, DsaMixerDev, FfnDev, GdpMixerDev, MixerDev, NemoChonkDenseDev,
    NemoChonkModelDev, NemoChonkMoeWeightsDev, ShortcutMoeDev,
};
use crate::nemochonk::gpu::{
    dp, dsa_dynamic_splits, NcMxDownArgs, NcMxDownColArgs, NcMxPlanWArgs, NcMxUpArgs,
    NcMxUpBf16Args, NcMxUpBpArgs, NcMxWideArgs, NcMxWideColArgs, NcTfq5DownArgs, NcTfq5PrepUpXArgs,
    NcTfq5UpArgs, NcTfq5WideArgs, NemoChonkKernels, NC_MAX_VERIFY, NC_MX_TT,
};
use crate::nemochonk::model::scratch::{
    NemoChonkScratch, DSA_PAGE_SIZE, DSA_SPLITS_MAX, NC_MAX_SPEC_LANES,
};
use crate::nemochonk::model::state::{kv_mode_id, DsaLayerCache, NemoChonkState};
use crate::nemochonk::tp::xport::NemoChonkXport;
use anyhow::{ensure, Result};

const DSA_IDX_PRUNE_MIN_SEQ: usize = 6144;

/// How DFlash2 conditioning hidden states are extracted from the NemoChonk trunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Df2TapKind {
    /// Post-block weighted wide residual readout (`readout_logit` -> raw weighted sum), matching `blk.block_idx`.
    BlockReadout = 1,
    /// Post-block normalized weighted wide residual readout (`readout_logit` + `model.norm`), matching `blk.block_idx`.
    BlockReadoutNorm = 2,
    /// Pre-mixer normalized consumer readout (`sc.x_attn`, matching `blk.mixer_ckpt_idx`) plus final norm readout (`sc.h_final` at `cfg.n_layers_pattern`).
    MixerReadout = 3,
    /// Post-block 3-stream arithmetic mean `(s0 + s1 + s2) / 3`, matching `blk.block_idx`.
    StreamMean = 4,
}

impl Df2TapKind {
    pub fn parse_override(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "block_readout" | "block" => Some(Self::BlockReadout),
            "block_readout_norm" | "block_norm" | "norm" => Some(Self::BlockReadoutNorm),
            "readout" | "mixer_readout" | "next_layer_mix" => Some(Self::MixerReadout),
            "stream_mean" | "mean" => Some(Self::StreamMean),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::BlockReadout => "block_readout",
            Self::BlockReadoutNorm => "block_readout_norm",
            Self::MixerReadout => "readout",
            Self::StreamMean => "stream_mean",
        }
    }
}

/// Optional GPU-resident DFlash2 tap capture request (0 host syncs, CUDA-Graph safe).
#[derive(Clone, Copy, Debug)]
pub struct Df2TapSpec<'a> {
    pub want_blocks: &'a [usize],
    pub dst_ptr: u64,
    pub kind: Df2TapKind,
}

#[inline]
fn emit_df2_pre_mixer_tap(
    k: &NemoChonkKernels,
    sc: &NemoChonkScratch,
    mixer_ckpt_idx: usize,
    m: usize,
    dim: usize,
    df2_taps: Option<Df2TapSpec<'_>>,
) -> Result<()> {
    let Some(ts) = df2_taps else { return Ok(()); };
    if ts.kind == Df2TapKind::MixerReadout {
        if let Some(tap_idx) = ts.want_blocks.iter().position(|&b| b == mixer_ckpt_idx) {
            k.df2_copy_tap_bf16(dp(&sc.x_attn), ts.dst_ptr, m, dim, tap_idx, ts.want_blocks.len())?;
        }
    }
    Ok(())
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_df2_post_block_tap_rows(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    sc: &NemoChonkScratch,
    block_idx: usize,
    row_off: usize,
    row_cnt: usize,
    dim: usize,
    eps: f32,
    df2_taps: Option<Df2TapSpec<'_>>,
) -> Result<()> {
    let Some(ts) = df2_taps else { return Ok(()); };
    let Some(tap_idx) = ts.want_blocks.iter().position(|&b| b == block_idx) else {
        return Ok(());
    };
    let n_taps = ts.want_blocks.len();
    let r_ptr = dp(&sc.r_wide) + (row_off * 3 * dim * 2) as u64;
    let dst_ptr = ts.dst_ptr + (row_off * n_taps * dim * 2) as u64;
    match ts.kind {
        Df2TapKind::BlockReadout | Df2TapKind::BlockReadoutNorm => {
            let norm_w = if ts.kind == Df2TapKind::BlockReadoutNorm {
                dp(&model.norm)
            } else {
                0u64
            };
            k.df2_wide_read_tap_bf16(
                r_ptr,
                dp(&model.readout_logit),
                norm_w,
                dst_ptr,
                row_cnt,
                dim,
                tap_idx,
                n_taps,
                eps,
            )?;
        }
        Df2TapKind::StreamMean => {
            k.df2_mean_stream_tap_bf16(
                r_ptr,
                dst_ptr,
                row_cnt,
                dim,
                tap_idx,
                n_taps,
            )?;
        }
        Df2TapKind::MixerReadout => {}
    }
    Ok(())
}

#[inline]
fn emit_df2_final_tap(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    sc: &NemoChonkScratch,
    m: usize,
    dim: usize,
    df2_taps: Option<Df2TapSpec<'_>>,
) -> Result<()> {
    let Some(ts) = df2_taps else { return Ok(()); };
    if ts.kind == Df2TapKind::MixerReadout {
        if let Some(tap_idx) = ts
            .want_blocks
            .iter()
            .position(|&b| b == model.cfg.n_layers_pattern)
        {
            k.df2_copy_tap_bf16(dp(&sc.h_final), ts.dst_ptr, m, dim, tap_idx, ts.want_blocks.len())?;
        }
    }
    Ok(())
}

/// Canonical 3-tap residual MTP tap capture at pre-mixer `tap0` (slot 0) and `tap1` (slot 1)
/// from `model.cfg.mtp3t_tap_blocks()` (`(3, 21)` on Nano-95B, `(3, 27)` on Flash-422B).
#[inline]
fn emit_mtp3t_pre_mixer_tap(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    sc: &NemoChonkScratch,
    block_idx: usize,
    m: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    if !model.has_mtp_3tap() && sc.mtp3t_taps.is_none() {
        return Ok(());
    }
    let (t0_blk, t1_blk) = model.cfg.mtp3t_tap_blocks();
    let tap_slot = if block_idx == t0_blk {
        0usize
    } else if block_idx == t1_blk {
        1usize
    } else {
        return Ok(());
    };
    if let Some(ref taps) = sc.mtp3t_taps {
        k.mtp3t_pack_unit_rmsnorm(dp(&sc.x_attn), dp(taps), m, dim, tap_slot, eps)?;
    }
    Ok(())
}

/// Complete 3-tap residual MTP fusion for `[row_off .. row_off + row_cnt)`:
/// `mtp_h_fused = h_final + fc_3tap(concat(t0, t1, unit_rmsnorm(h_final)))`.
#[inline]
fn emit_mtp3t_final_and_fuse(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    sc: &NemoChonkScratch,
    row_off: usize,
    row_cnt: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    let Some(ref mtp) = model.mtp else { return Ok(()); };
    let Some(ref fc3) = mtp.fc_3tap else { return Ok(()); };
    let (Some(ref taps), Some(ref hf)) = (&sc.mtp3t_taps, &sc.mtp_h_fused) else {
        return Ok(());
    };
    if row_cnt == 0 {
        return Ok(());
    }
    let h_src = dp(&sc.h_final) + (row_off * dim * 2) as u64;
    let tap_ptr = dp(taps) + (row_off * 3 * dim * 2) as u64;
    let hf_dst = dp(hf) + (row_off * dim * 2) as u64;
    k.mtp3t_pack_unit_rmsnorm(h_src, tap_ptr, row_cnt, dim, 2, eps)?;
    k.dense_gemm(fc3, tap_ptr, hf_dst, row_cnt, 3 * dim)?;
    k.bf16_add_inplace(hf_dst, h_src, row_cnt * dim)?;
    Ok(())
}

/// Key for single-slot and multi-lane CUDA graphs (`GraphCache`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NcGraphKey {
    Single {
        m: usize,
        slot_tag: usize,
        record_journal: bool,
        logits_rows: usize,
        use_sparse_idx: bool,
        idx_prune: bool,
        /// `0` = trunk, `1` = MTP reading `sc.mtp_h`, `2` = MTP reading `state.slot_h_final`.
        mtp_mode: u8,
        /// `0` = no DF2 taps, `1..=4` = `Df2TapKind as u8`.
        df2_taps: u8,
    },
    SingleTree {
        m: usize,
        slot_tag: usize,
        use_sparse_idx: bool,
        logits_rows: usize,
        df2_taps: u8,
        w4_cert: u8,
    },
    BatchedTrunk {
        m_tot: usize,
        batch_b: usize,
        any_sparse: bool,
        all_sparse: bool,
        record_journal: bool,
        idx_prune: bool,
        shared_prefix: usize,
        df2_taps: u8,
        cs_argmax: bool,
        w4_cert: u8,
    },
    BatchedMtp {
        batch_b: usize,
        any_sparse: bool,
        compute_logits: bool,
    },
}

fn capture_and_launch_graph_impl<F: FnMut() -> Result<()>>(
    k: &NemoChonkKernels,
    gc: &mut GraphCache<NcGraphKey, ()>,
    key: NcGraphKey,
    pinned: bool,
    mut body: F,
) -> Result<()> {
    use cudarc::driver::sys;
    k.sync()?;
    k.ptx.bind_ctx()?;
    let rb = unsafe {
        sys::cuStreamBeginCapture_v2(
            k.stream(),
            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
    };
    if rb != sys::CUresult::CUDA_SUCCESS {
        let _ = crate::metrics::graph_capture_lost(
            "nemochonk",
            &format!("{key:?}"),
            &format!("begin:{rb:?}"),
        );
        return body();
    }
    let cap_res = body();
    let mut graph: sys::CUgraph = std::ptr::null_mut();
    let re = unsafe { sys::cuStreamEndCapture(k.stream(), &mut graph) };
    if let Err(e) = cap_res {
        if !graph.is_null() {
            unsafe {
                let _ = sys::cuGraphDestroy(graph);
            }
        }
        return Err(e);
    }
    if re != sys::CUresult::CUDA_SUCCESS || graph.is_null() {
        if !graph.is_null() {
            unsafe {
                let _ = sys::cuGraphDestroy(graph);
            }
        }
        let _ = crate::metrics::graph_capture_lost(
            "nemochonk",
            &format!("{key:?}"),
            &format!("end:{re:?}"),
        );
        return body();
    }
    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
    let mut ri = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
    if (ri == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY || exec.is_null()) && gc.len() > 0 {
        let evict_n = (gc.len() / 4).max(4).min(gc.len());
        let keep = gc.len().saturating_sub(evict_n);
        gc.make_room(gc.cap().saturating_sub(keep));
        ri = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
    }
    unsafe {
        let _ = sys::cuGraphDestroy(graph);
    }
    if ri != sys::CUresult::CUDA_SUCCESS || exec.is_null() {
        // Fall back to eager execution rather than failing the request when driver graph
        // executable allocations hit VRAM limits under high concurrency.
        let _ = crate::metrics::graph_capture_lost(
            "nemochonk",
            &format!("{key:?}"),
            &format!("instantiate:{ri:?}"),
        );
        return body();
    }
    if pinned {
        unsafe {
            let _ = sys::cuGraphUpload(exec, k.stream());
        }
        gc.insert_pinned(key, exec, (), 0);
    } else {
        gc.insert(key, exec, (), 0);
    }
    let rl = unsafe { sys::cuGraphLaunch(exec, k.stream()) };
    ensure!(rl == sys::CUresult::CUDA_SUCCESS, "nemochonk cuGraphLaunch(first): {rl:?}");
    Ok(())
}

fn capture_and_launch_graph<F: FnMut() -> Result<()>>(
    k: &NemoChonkKernels,
    gc: &mut GraphCache<NcGraphKey, ()>,
    key: NcGraphKey,
    body: F,
) -> Result<()> {
    capture_and_launch_graph_impl(k, gc, key, false, body)
}

fn run_batched_graphed<F: FnMut() -> Result<()>>(
    k: &NemoChonkKernels,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    key: NcGraphKey,
    mut body: F,
) -> Result<()> {
    if let Some(gc) = graphs {
        if let Some((exec, _)) = gc.get_for_replay(&key) {
            let r = unsafe { cudarc::driver::sys::cuGraphLaunch(exec, k.stream()) };
            ensure!(
                r == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                "nemochonk batched cuGraphLaunch: {r:?}"
            );
            return Ok(());
        }
        if gc.seen_before_or_mark(&key) {
            return capture_and_launch_graph(k, gc, key, body);
        }
    }
    body()
}

/// Optional per-block checkpoint hook for live parity verification against PyTorch oracle.
pub struct ParityHook<'a> {
    pub want_blocks: &'a [usize],
    pub captures: Vec<(usize, Vec<f32>)>,
}

/// Execute one GDP mixer (`M`) on `x_attn [m, D]` -> `u_attn [m, D]` (local partial on TP > 1).
/// Uses `ST-GEMM-031` load-time fused `w_qkvz` + `w_ab` + single-launch fused `conv1d_silu_fused`
/// (3 launches instead of 9, 0-ULP exact!).
#[allow(clippy::too_many_arguments)]
fn run_gdp_mixer(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    gdp: &GdpMixerDev,
    gdp_idx: usize,
    x_attn: u64,
    u_attn: u64,
    u_attn_f32: bool,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    m: usize,
    start_pos: usize,
    pos_ptr: u64,
    record_journal: bool,
) -> Result<()> {
    run_gdp_mixer_opt_tree(
        k, model, gdp, gdp_idx, x_attn, u_attn, u_attn_f32, state, sc, m, start_pos, pos_ptr,
        record_journal, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_gdp_mixer_opt_tree(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    gdp: &GdpMixerDev,
    gdp_idx: usize,
    x_attn: u64,
    u_attn: u64,
    u_attn_f32: bool,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    m: usize,
    start_pos: usize,
    pos_ptr: u64,
    record_journal: bool,
    tree_mode: bool,
) -> Result<()> {
    let dim = model.cfg.dim;
    let hn = model.shard.gdp_hn;
    let qkvz_stride = hn * 768;
    let ab_stride = hn * 4;

    k.dense_gemm(&gdp.w_qkvz, x_attn, dp(&sc.gdp_qkvz), m, dim)?;
    k.dense_gemm(&gdp.w_ab, x_attn, dp(&sc.gdp_ab), m, dim)?;
    if !tree_mode {
        if let Some(fr_ptr) = state
            .frontier
            .as_ref()
            .map(|fr| fr.ring_ptr(gdp_idx))
            .filter(|&p| p != 0)
        {
            k.frontier_record_gdp(
                dp(&sc.gdp_qkvz),
                dp(&sc.gdp_ab),
                fr_ptr,
                pos_ptr,
                start_pos,
                crate::nemochonk::model::stage::FRONTIER_CAP,
                m,
                hn,
            )?;
        }
    }

    let (sq, sk, sv) = if (record_journal || tree_mode) && m <= NC_MAX_VERIFY {
        (
            sc.gdp_snap_conv_q_ptr(gdp_idx),
            sc.gdp_snap_conv_k_ptr(gdp_idx),
            sc.gdp_snap_conv_v_ptr(gdp_idx),
        )
    } else {
        (0u64, 0u64, 0u64)
    };
    if tree_mode {
        k.gdp_conv1d_silu_tree(
            dp(&sc.gdp_qkvz),
            dp(&gdp.q_conv1d),
            dp(&gdp.k_conv1d),
            dp(&gdp.v_conv1d),
            state.gdp_conv_q_ptr(gdp_idx),
            state.gdp_conv_k_ptr(gdp_idx),
            state.gdp_conv_v_ptr(gdp_idx),
            dp(&sc.gdp_q),
            dp(&sc.gdp_k),
            dp(&sc.gdp_v),
            sq,
            sk,
            sv,
            dp(&sc.tree_parents),
            m,
            hn,
        )?;
    } else {
        k.gdp_conv1d_silu_fused(
            dp(&sc.gdp_qkvz),
            dp(&gdp.q_conv1d),
            dp(&gdp.k_conv1d),
            dp(&gdp.v_conv1d),
            state.gdp_conv_q_ptr(gdp_idx),
            state.gdp_conv_k_ptr(gdp_idx),
            state.gdp_conv_v_ptr(gdp_idx),
            dp(&sc.gdp_q),
            dp(&sc.gdp_k),
            dp(&sc.gdp_v),
            sq,
            sk,
            sv,
            m,
            hn,
        )?;
    }

    let (la, lsk, ld) = if (record_journal || tree_mode) && m <= NC_MAX_VERIFY {
        (
            sc.gdp_log_alpha_ptr(gdp_idx),
            sc.gdp_log_sk_ptr(gdp_idx),
            sc.gdp_log_delta_ptr(gdp_idx),
        )
    } else {
        (0u64, 0u64, 0u64)
    };
    let raw_a_ptr = dp(&sc.gdp_ab);
    let raw_b_ptr = dp(&sc.gdp_ab) + (hn * 2) as u64;
    let z_ptr = dp(&sc.gdp_qkvz) + (hn * 704 * 2) as u64;
    let mut fused_gate_norm_done = false;
    if tree_mode {
        k.gdp_recurrent_tree(
            dp(&sc.gdp_q),
            dp(&sc.gdp_k),
            dp(&sc.gdp_v),
            raw_a_ptr,
            raw_b_ptr,
            dp(&gdp.a_log),
            dp(&gdp.dt_bias),
            state.gdp_state_ptr(gdp_idx),
            dp(&sc.gdp_o),
            la,
            lsk,
            ld,
            m,
            hn,
            model.cfg.gdp.decay_lower_bound,
            ab_stride,
            ab_stride,
            dp(&sc.tree_parents),
            dp(&sc.tree_save_mask),
            dp(&sc.tree_s_buf),
        )?;
    } else if !record_journal && m >= 256 && NemoChonkKernels::global_prefill_quant() {
        // L2-resident 3-Stage All-48-SM Parallel UT/WY GDP Prefill + Fused Mamba-2 Gate+Norm!
        // `n_ch_sub = 16` for `hn <= 24` (`11.5 MiB` live Stage 1->2, `10.6 MiB` live Stage 2->3 — 100% L2-resident on 24 MiB L2!),
        // `8` for `hn > 24` (e.g., Flash-422B TP=1).
        let n_ch_sub = if hn > 24 { 8 } else { crate::nemochonk::model::scratch::NC_UT_CHUNKS };
        let sub_max = n_ch_sub * 16;
        let mut t_sub0 = 0usize;
        while t_sub0 < m {
            let m_sub = (m - t_sub0).min(sub_max);
            k.gdp_ut_prep(
                dp(&sc.gdp_q),
                dp(&sc.gdp_k),
                dp(&sc.gdp_v),
                raw_a_ptr,
                raw_b_ptr,
                dp(&gdp.a_log),
                dp(&gdp.dt_bias),
                dp(&sc.gdp_ut_w),
                dp(&sc.gdp_ut_u),
                dp(&sc.gdp_ut_kt),
                dp(&sc.gdp_ut_p),
                dp(&sc.gdp_ut_qd),
                dp(&sc.gdp_ut_exp_end),
                t_sub0,
                m_sub,
                hn,
                n_ch_sub,
                model.cfg.gdp.decay_lower_bound,
                ab_stride,
                ab_stride,
            )?;
            k.gdp_ut_scan(
                dp(&sc.gdp_ut_w),
                dp(&sc.gdp_ut_u),
                dp(&sc.gdp_ut_kt),
                dp(&sc.gdp_ut_exp_end),
                dp(&sc.gdp_ut_s_hist),
                dp(&sc.gdp_ut_delta),
                state.gdp_state_ptr(gdp_idx),
                t_sub0,
                m_sub,
                hn,
                n_ch_sub,
                0,
                0,
            )?;
            k.gdp_ut_out_gate_norm(
                dp(&sc.gdp_ut_qd),
                dp(&sc.gdp_ut_p),
                dp(&sc.gdp_ut_s_hist),
                dp(&sc.gdp_ut_delta),
                z_ptr,
                dp(&gdp.o_norm),
                dp(&sc.gdp_o_norm),
                t_sub0,
                m_sub,
                hn,
                n_ch_sub,
                model.cfg.norm_eps,
                qkvz_stride,
            )?;
            t_sub0 += m_sub;
        }
        fused_gate_norm_done = true;
    } else if !record_journal && m >= 16 {
        // ST-ATTN-043 / ST-ATTN-065 Tensor-Core Chunked WY/UT Rank-3 Householder Prefill (`M >= 16`)!
        k.gdp_prefill_wy_tc(
            dp(&sc.gdp_q),
            dp(&sc.gdp_k),
            dp(&sc.gdp_v),
            raw_a_ptr,
            raw_b_ptr,
            dp(&gdp.a_log),
            dp(&gdp.dt_bias),
            state.gdp_state_ptr(gdp_idx),
            dp(&sc.gdp_o),
            m,
            hn,
            model.cfg.gdp.decay_lower_bound,
            ab_stride,
            ab_stride,
        )?;
    } else if m >= 2 {
        // ST-ATTN-063 / ST-ATTN-068 Pure-SIMT 16-Token Register+SMEM Householder (2..=15 or RO verify)!
        k.gdp_simt16(
            dp(&sc.gdp_q),
            dp(&sc.gdp_k),
            dp(&sc.gdp_v),
            raw_a_ptr,
            raw_b_ptr,
            dp(&gdp.a_log),
            dp(&gdp.dt_bias),
            state.gdp_state_ptr(gdp_idx),
            dp(&sc.gdp_o),
            la,
            lsk,
            ld,
            m,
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
            state.gdp_state_ptr(gdp_idx),
            dp(&sc.gdp_o),
            la,
            lsk,
            ld,
            m,
            hn,
            model.cfg.gdp.decay_lower_bound,
            ab_stride,
            ab_stride,
        )?;
    }

    if !fused_gate_norm_done {
        k.gdp_mamba2_gate_norm(
            dp(&sc.gdp_o),
            z_ptr,
            dp(&gdp.o_norm),
            dp(&sc.gdp_o_norm),
            m,
            hn,
            model.cfg.norm_eps,
            qkvz_stride,
        )?;
    }
    if u_attn_f32 {
        k.dense_gemm_f32(&gdp.wo, dp(&sc.gdp_o_norm), u_attn, m, hn * 64, false)?;
    } else {
        k.dense_gemm(&gdp.wo, dp(&sc.gdp_o_norm), u_attn, m, hn * 64)?;
    }
    Ok(())
}

/// Lossless Box + Ball Certified Indexer Page Pruning (`ST-ATTN-034`, `m <= NC_MAX_VERIFY`).
#[allow(clippy::too_many_arguments)]
fn run_dsa_idx_pruned(
    k: &NemoChonkKernels,
    q_fp8: u64,
    w_eff: u64,
    idx_k_single: u64,
    idx_k_ptrs: u64,
    idx_pb_single: u64,
    idx_pb_ptrs: u64,
    row_lane: u64,
    pos_ptr: u64,
    row_pos: u64,
    scores: u64,
    topk_idx: u64,
    sc: &NemoChonkScratch,
    m: usize,
    n_i: usize,
    start_pos: usize,
    topk: usize,
    s_stride: usize,
) -> Result<()> {
    let max_p = sc.idx_max_pages;
    k.dsa_page_ub(
        q_fp8,
        w_eff,
        idx_pb_single,
        idx_pb_ptrs,
        row_lane,
        pos_ptr,
        row_pos,
        dp(&sc.idx_page_ub),
        m,
        n_i,
        start_pos,
        topk,
        max_p,
    )?;
    k.dsa_page_pick_seeds(
        dp(&sc.idx_page_ub),
        pos_ptr,
        row_pos,
        dp(&sc.idx_seed_pages),
        dp(&sc.idx_seed_mask),
        m,
        start_pos,
        topk,
        max_p,
    )?;
    k.dsa_idx_score_tc_seeds(
        q_fp8,
        w_eff,
        idx_k_single,
        idx_k_ptrs,
        row_lane,
        pos_ptr,
        row_pos,
        dp(&sc.idx_seed_pages),
        scores,
        dp(&sc.idx_seed_scores),
        m,
        n_i,
        start_pos,
        topk,
        s_stride,
    )?;
    k.dsa_page_certify_prune(
        dp(&sc.idx_seed_scores),
        dp(&sc.idx_page_ub),
        dp(&sc.idx_seed_mask),
        pos_ptr,
        row_pos,
        dp(&sc.idx_page_state),
        m,
        start_pos,
        max_p,
        topk,
    )?;
    k.dsa_idx_score_tc_pruned(
        q_fp8,
        w_eff,
        idx_k_single,
        idx_k_ptrs,
        row_lane,
        pos_ptr,
        row_pos,
        dp(&sc.idx_page_state),
        scores,
        m,
        n_i,
        start_pos,
        topk,
        s_stride,
        max_p,
    )?;
    k.dsa_select_topk_radix_pruned(
        scores,
        pos_ptr,
        row_pos,
        dp(&sc.idx_page_state),
        topk_idx,
        m,
        start_pos,
        s_stride,
        max_p,
        topk,
    )
}

/// Execute one DSA NoPE MQA mixer (`*` or `mtp_layers.0`) on `x_attn [m, D]` -> `u_attn [m, D]`.
/// Uses `ST-GEMM-031` load-time fused `w_qkv` (1 launch instead of 3, 0-ULP exact!).
#[allow(clippy::too_many_arguments)]
fn run_dsa_mixer(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    dsa: &DsaMixerDev,
    cache: &DsaLayerCache,
    kv_mode: i32,
    n_idx_heads: usize,
    idx_topk: usize,
    idx_norm_eps: f32,
    x_attn: u64,
    u_attn: u64,
    u_attn_f32: bool,
    sc: &mut NemoChonkScratch,
    m: usize,
    start_pos: usize,
    pos_ptr: u64,
    use_sparse_idx: bool,
    idx_prune: bool,
) -> Result<()> {
    run_dsa_mixer_opt_tree(
        k, model, dsa, cache, 0, None, kv_mode, n_idx_heads, idx_topk, idx_norm_eps, x_attn, u_attn,
        u_attn_f32, sc, m, start_pos, pos_ptr, use_sparse_idx, idx_prune, 0, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_dsa_idx_prep_q_proj(
    k: &NemoChonkKernels,
    idx_w: &DsaIndexerDev,
    x_attn: u64,
    sc: &NemoChonkScratch,
    m: usize,
    dim: usize,
    n_idx_heads: usize,
    idx_norm_eps: f32,
    side_busy: bool,
) -> Result<()> {
    if m <= 32 && !side_busy && !k.on_side_stream() {
        k.run_on_side(|| {
            k.dense_gemm(&idx_w.weights_proj, x_attn, dp(&sc.dsa_idx_w_bf16), m, dim)
        })?;
        k.layernorm_bf16(
            x_attn,
            dp(&idx_w.q_input_norm_w),
            dp(&idx_w.q_input_norm_b),
            dp(&sc.dsa_idx_q_in),
            m,
            dim,
            idx_norm_eps,
        )?;
        k.dense_gemm(&idx_w.wq_b, dp(&sc.dsa_idx_q_in), dp(&sc.dsa_idx_q_bf16), m, dim)?;
        k.join_side()?;
    } else {
        k.layernorm_bf16(
            x_attn,
            dp(&idx_w.q_input_norm_w),
            dp(&idx_w.q_input_norm_b),
            dp(&sc.dsa_idx_q_in),
            m,
            dim,
            idx_norm_eps,
        )?;
        k.dense_gemm(&idx_w.wq_b, dp(&sc.dsa_idx_q_in), dp(&sc.dsa_idx_q_bf16), m, dim)?;
        k.dense_gemm(&idx_w.weights_proj, x_attn, dp(&sc.dsa_idx_w_bf16), m, dim)?;
    }
    let inv_s = ((128 * n_idx_heads) as f32).sqrt().recip();
    k.dsa_idx_prep_q(
        dp(&sc.dsa_idx_q_bf16),
        dp(&sc.dsa_idx_w_bf16),
        dp(&sc.dsa_idx_q_fp8),
        dp(&sc.dsa_idx_w_eff),
        m,
        n_idx_heads,
        inv_s,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_dsa_helix_single_or_tree(
    k: &NemoChonkKernels,
    xp: &NemoChonkXport,
    cache: &DsaLayerCache,
    has_indexer: bool,
    kv_mode: i32,
    n_idx_heads: usize,
    idx_topk: usize,
    q_ptr: u64,
    sc: &mut NemoChonkScratch,
    m: usize,
    start_pos: usize,
    pos_ptr: u64,
    need_sparse: bool,
    tree_anc_mask: u64,
    qkv_stride: usize,
) -> Result<()> {
    let hw = sc.helix_world;
    let rank = xp.rank;
    let h_all = sc.helix_h_all;
    let h_max = sc.helix_h_max;
    let (my_h0, my_hn) = sc.helix_h_spans[rank];
    let q_hm = dp(sc.helix_q_bf16.as_ref().unwrap());
    let gather_ptr = dp(sc.helix_topk_gather.as_ref().unwrap());
    let ncand_ptr = dp(sc.helix_ncand.as_ref().unwrap());
    let a2a_src = dp(sc.helix_a2a_src.as_ref().unwrap());
    let a2a_dst = dp(sc.helix_a2a_dst.as_ref().unwrap());
    let h_dst = dp(sc.helix_h_dst.as_ref().unwrap());
    let dsa_o_base = dp(&sc.dsa_o);
    let loc_cap = crate::nemochonk::model::state::helix_local_cap(sc.max_seq, hw);

    let (s_stride, rm_cap) = if pos_ptr == 0 {
        if need_sparse && has_indexer {
            let loc_end = crate::nemochonk::model::state::helix_local_rows(start_pos + m, 0, hw).max(1);
            let st = loc_end.next_multiple_of(32).min(loc_cap);
            let rc = ((sc.idx_score_rows * sc.max_seq) / st.max(1)).clamp(1, m);
            (st, rc.min(sc.helix_m_cap))
        } else {
            (loc_cap, sc.helix_m_cap)
        }
    } else {
        (loc_cap, sc.idx_score_rows.min(sc.helix_m_cap))
    };

    let mut r0 = 0usize;
    while r0 < m {
        let rm = (m - r0).min(rm_cap);
        let sub_start = start_pos + r0;
        let sub_pos_ptr = if pos_ptr != 0 && r0 == 0 && rm == m { pos_ptr } else { 0u64 };
        let sub_anc = if tree_anc_mask != 0 {
            tree_anc_mask + (r0 * 4) as u64
        } else {
            0u64
        };
        let (topk_ptr, nc_ptr) = if need_sparse && has_indexer {
            let q_fp8 = dp(&sc.dsa_idx_q_fp8) + (r0 * n_idx_heads * 128) as u64;
            let w_eff = dp(&sc.dsa_idx_w_eff) + (r0 * n_idx_heads * 4) as u64;
            let hist_ptr = dp(&sc.dsa_idx_hist);
            k.dsa_idx_score_helix_tc(
                q_fp8,
                w_eff,
                cache.idx_k_ptr(),
                dp(&sc.dsa_idx_scores),
                hist_ptr,
                sub_pos_ptr,
                rm,
                n_idx_heads,
                sub_start,
                (sub_start + rm).max(idx_topk + 1),
                s_stride,
                rank,
                hw,
                sub_anc,
            )?;
            k.dsa_select_topk_helix(
                dp(&sc.dsa_idx_scores),
                hist_ptr,
                dp(&sc.dsa_topk_idx),
                sub_pos_ptr,
                0,
                rm,
                sub_start,
                s_stride,
                idx_topk,
                rank,
                hw,
            )?;
            let my_gather = gather_ptr + (rank * rm * idx_topk * 8) as u64;
            k.dsa_helix_pack_topk(
                dp(&sc.dsa_idx_scores),
                dp(&sc.dsa_topk_idx),
                my_gather,
                sub_pos_ptr,
                0,
                rm,
                sub_start,
                s_stride,
                idx_topk,
                rank,
                hw,
            )?;
            let g_spans: Vec<(usize, usize)> = (0..hw)
                .map(|r| (r * rm * idx_topk * 8, rm * idx_topk * 8))
                .collect();
            xp.all_gather_bytes(&k.dev, k.stream(), gather_ptr, &g_spans)?;
            k.dsa_helix_topk_merge(
                gather_ptr,
                dp(&sc.dsa_topk_idx),
                ncand_ptr,
                sub_pos_ptr,
                0,
                rm,
                sub_start,
                idx_topk,
                rank,
                hw,
            )?;
            (dp(&sc.dsa_topk_idx), ncand_ptr)
        } else {
            (0u64, 0u64)
        };

        let q_chunk = q_ptr + (r0 * qkv_stride * 2) as u64;
        k.dsa_pack_q_hm(q_chunk, q_hm, rm, my_hn, my_h0, qkv_stride)?;
        let q_spans: Vec<(usize, usize)> = sc
            .helix_h_spans
            .iter()
            .map(|&(h0, hn)| (h0 * rm * 256 * 2, hn * rm * 256 * 2))
            .collect();
        xp.all_gather_bytes(&k.dev, k.stream(), q_hm, &q_spans)?;

        let max_g = if pos_ptr != 0 || need_sparse {
            idx_topk
        } else {
            (sub_start + rm).max(1)
        };
        let loc_cand = crate::nemochonk::model::state::helix_local_rows(max_g, 0, hw).max(1);
        let max_sp_fit = (cudarc::driver::DeviceSlice::len(&sc.dsa_partial_m) / (rm * h_all).max(1))
            .max(1)
            .min(DSA_SPLITS_MAX);
        let n_splits = dsa_dynamic_splits(rm, h_all, loc_cand, max_sp_fit);
        k.dsa_mqa_helix_split(
            q_hm,
            cache.kv_ptr(),
            topk_ptr,
            nc_ptr,
            dp(&sc.dsa_partial_out),
            dp(&sc.dsa_partial_m),
            dp(&sc.dsa_partial_l),
            sub_pos_ptr,
            rm,
            h_all,
            sub_start,
            idx_topk,
            n_splits,
            kv_mode,
            rank,
            hw,
            sub_anc,
        )?;
        k.dsa_helix_pack_oml(
            dp(&sc.dsa_partial_out),
            dp(&sc.dsa_partial_m),
            dp(&sc.dsa_partial_l),
            a2a_src,
            h_dst,
            rm,
            h_all,
            n_splits,
            h_max,
        )?;
        xp.all_to_all(&k.dev, k.stream(), a2a_src, a2a_dst, rm * h_max * 260 * 4)?;
        let dsa_o_chunk = dsa_o_base + (r0 * my_hn * 256 * 2) as u64;
        k.dsa_helix_merge(a2a_dst, dsa_o_chunk, rm, my_hn, hw, h_max)?;
        r0 += rm;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dsa_mixer_opt_tree(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    dsa: &DsaMixerDev,
    cache: &DsaLayerCache,
    dsa_layer_slot: usize,
    helix_xport: Option<&NemoChonkXport>,
    kv_mode: i32,
    n_idx_heads: usize,
    idx_topk: usize,
    idx_norm_eps: f32,
    x_attn: u64,
    u_attn: u64,
    u_attn_f32: bool,
    sc: &mut NemoChonkScratch,
    m: usize,
    start_pos: usize,
    pos_ptr: u64,
    use_sparse_idx: bool,
    idx_prune: bool,
    tree_anc_mask: u64,
    side_busy: bool,
) -> Result<()> {
    let dim = model.cfg.dim;
    let dsa_hn = model.shard.dsa_hn;
    let qkv_stride = (dsa_hn + 2) * 256;
    let use_helix = sc.helix_world > 1 && helix_xport.is_some();

    k.dense_gemm(&dsa.w_qkv, x_attn, dp(&sc.dsa_qkv), m, dim)?;
    let q_ptr = dp(&sc.dsa_qkv);
    let k_ptr = q_ptr + (dsa_hn * 256 * 2) as u64;
    let v_ptr = k_ptr + (256 * 2) as u64;

    // Always compute & archive FP8 indexer K so KV remains valid if sequence grows past `topk`!
    let k_idx_ptr = if let Some(ref idx_w) = dsa.indexer {
        k.dense_gemm(&idx_w.wk, x_attn, dp(&sc.dsa_idx_k_raw), m, dim)?;
        k.layernorm_bf16(
            dp(&sc.dsa_idx_k_raw),
            dp(&idx_w.k_norm_w),
            dp(&idx_w.k_norm_b),
            dp(&sc.dsa_idx_k_norm),
            m,
            128,
            idx_norm_eps,
        )?;
        dp(&sc.dsa_idx_k_norm)
    } else {
        0u64
    };

    if use_helix {
        let xp = helix_xport.unwrap();
        let tree_stage_ptr = if tree_anc_mask != 0 {
            sc.helix_tree_kv
                .as_ref()
                .map_or(0, |b| dp(b) + (dsa_layer_slot * sc.helix_tree_layer_stride) as u64)
        } else {
            0u64
        };
        k.dsa_kv_write_helix(
            k_ptr,
            v_ptr,
            k_idx_ptr,
            cache.kv_ptr(),
            cache.idx_k_ptr(),
            tree_stage_ptr,
            pos_ptr,
            m,
            start_pos,
            kv_mode,
            qkv_stride,
            qkv_stride,
            xp.rank,
            sc.helix_world,
        )?;
        let need_sparse = use_sparse_idx || (start_pos + m > idx_topk);
        if need_sparse {
            if let Some(ref idx_w) = dsa.indexer {
                run_dsa_idx_prep_q_proj(
                    k,
                    idx_w,
                    x_attn,
                    sc,
                    m,
                    dim,
                    n_idx_heads,
                    idx_norm_eps,
                    side_busy,
                )?;
            }
        }
        run_dsa_helix_single_or_tree(
            k,
            xp,
            cache,
            dsa.indexer.is_some(),
            kv_mode,
            n_idx_heads,
            idx_topk,
            q_ptr,
            sc,
            m,
            start_pos,
            pos_ptr,
            need_sparse,
            tree_anc_mask,
            qkv_stride,
        )?;
        if u_attn_f32 {
            k.dense_gemm_f32(&dsa.wo, dp(&sc.dsa_o), u_attn, m, dsa_hn * 256, false)?;
        } else {
            k.dense_gemm(&dsa.wo, dp(&sc.dsa_o), u_attn, m, dsa_hn * 256)?;
        }
        return Ok(());
    }

    k.dsa_kv_write(
        k_ptr,
        v_ptr,
        k_idx_ptr,
        cache.kv_ptr(),
        cache.idx_k_ptr(),
        pos_ptr,
        m,
        start_pos,
        kv_mode,
        qkv_stride,
        qkv_stride,
    )?;

    let pb_ptr = cache.idx_pb_ptr();
    if dsa.indexer.is_some() && pb_ptr != 0 {
        if pos_ptr != 0 {
            k.dsa_page_bounds_build_dyn(cache.idx_k_ptr(), pb_ptr, pos_ptr, m, sc.idx_max_pages)?;
        } else {
            let first_p = start_pos / DSA_PAGE_SIZE;
            let end_p = (start_pos + m) / DSA_PAGE_SIZE;
            if end_p > first_p {
                k.dsa_page_bounds_build_range(
                    cache.idx_k_ptr(),
                    pb_ptr,
                    first_p,
                    end_p - first_p,
                    sc.idx_max_pages,
                )?;
            }
        }
    }

    let need_sparse = use_sparse_idx || (start_pos + m > idx_topk);
    let topk_ptr = if need_sparse {
        if let Some(ref idx_w) = dsa.indexer {
            run_dsa_idx_prep_q_proj(
                k,
                idx_w,
                x_attn,
                sc,
                m,
                dim,
                n_idx_heads,
                idx_norm_eps,
                side_busy,
            )?;
            let use_graph_prune = pos_ptr != 0
                && tree_anc_mask == 0
                && idx_prune
                && pb_ptr != 0
                && m <= NC_MAX_VERIFY
                && (n_idx_heads == 4 || n_idx_heads == 8 || n_idx_heads == 16);
            if use_graph_prune {
                run_dsa_idx_pruned(
                    k,
                    dp(&sc.dsa_idx_q_fp8),
                    dp(&sc.dsa_idx_w_eff),
                    cache.idx_k_ptr(),
                    0,
                    pb_ptr,
                    0,
                    0,
                    pos_ptr,
                    0,
                    dp(&sc.dsa_idx_scores),
                    dp(&sc.dsa_topk_idx),
                    sc,
                    m,
                    n_idx_heads,
                    start_pos,
                    idx_topk,
                    sc.max_seq,
                )?;
            } else if pos_ptr == 0
                && tree_anc_mask == 0
                && m >= 16
                && (start_pos + m) > 16_384
                && idx_topk <= 2048
                && (n_idx_heads == 4 || n_idx_heads == 8 || n_idx_heads == 16)
                && cudarc::driver::DeviceSlice::len(&sc.dsa_idx_scores)
                    >= 16 * (16_384 + 2 * idx_topk)
            {
                // ST-ATTN-027 2-Split / Bounded-L2 Streaming Top-2048 Indexer: eliminates O(M * S) DRAM!
                let win_s = 16_384usize;
                let per_row = win_s + 2 * idx_topk;
                let total_floats = cudarc::driver::DeviceSlice::len(&sc.dsa_idx_scores);
                let row_cap = (total_floats / per_row).clamp(16, m).min(256);
                let win_scores_ptr = dp(&sc.dsa_idx_scores);
                let hist_ptr = dp(&sc.dsa_idx_hist);
                let mut r0 = 0usize;
                while r0 < m {
                    let rm = (m - r0).min(row_cap);
                    let sub_start = start_pos + r0;
                    let sub_slen = sub_start + rm;
                    let q_fp8 = dp(&sc.dsa_idx_q_fp8) + (r0 * n_idx_heads * 128) as u64;
                    let w_eff = dp(&sc.dsa_idx_w_eff) + (r0 * n_idx_heads * 4) as u64;
                    let out_topk = dp(&sc.dsa_topk_idx) + (r0 * idx_topk * 4) as u64;
                    let acc_vals_ptr = win_scores_ptr + (rm * win_s * 4) as u64;
                    let acc_idx_ptr = acc_vals_ptr + (rm * idx_topk * 4) as u64;
                    let mut wk0 = 0usize;
                    while wk0 < sub_slen {
                        let wk1 = (wk0 + win_s).min(sub_slen);
                        let is_first = wk0 == 0;
                        let is_last = wk1 >= sub_slen;
                        k.dsa_idx_score_tc_wide_win(
                            q_fp8,
                            w_eff,
                            cache.idx_k_ptr(),
                            win_scores_ptr,
                            hist_ptr,
                            rm,
                            n_idx_heads,
                            sub_start,
                            wk0,
                            wk1,
                            win_s,
                        )?;
                        k.dsa_idx_stream_select_merge(
                            win_scores_ptr,
                            hist_ptr,
                            acc_vals_ptr,
                            acc_idx_ptr,
                            out_topk,
                            rm,
                            sub_start,
                            wk0,
                            wk1,
                            win_s,
                            idx_topk,
                            is_first,
                            is_last,
                        )?;
                        wk0 = wk1;
                    }
                    r0 += rm;
                }
            } else {
                // Dynamic stride when non-graphed (`pos_ptr == 0`) packs many more query rows into
                // `sc.dsa_idx_scores` for wide `BQ=16` FP8 TC scoring (e.g., ~280 rows at S=32K)!
                let (s_stride, row_cap) = if pos_ptr == 0 {
                    let st = (start_pos + m)
                        .max(idx_topk + 1)
                        .next_multiple_of(32)
                        .min(sc.max_seq);
                    let rc = ((sc.idx_score_rows * sc.max_seq) / st.max(1)).clamp(1, m);
                    (st, rc)
                } else {
                    (sc.max_seq, sc.idx_score_rows)
                };
                let mut r0 = 0usize;
                while r0 < m {
                    let rm = (m - r0).min(row_cap);
                    let sub_start = start_pos + r0;
                    let sub_slen = sub_start + rm;
                    let sub_pos_ptr = if pos_ptr != 0 && r0 == 0 && rm == m { pos_ptr } else { 0u64 };
                    if pos_ptr == 0
                        && tree_anc_mask == 0
                        && m < 16
                        && rm <= NC_MAX_VERIFY
                        && sub_slen >= DSA_IDX_PRUNE_MIN_SEQ
                        && pb_ptr != 0
                        && (n_idx_heads == 4 || n_idx_heads == 8 || n_idx_heads == 16)
                    {
                        run_dsa_idx_pruned(
                            k,
                            dp(&sc.dsa_idx_q_fp8) + (r0 * n_idx_heads * 128) as u64,
                            dp(&sc.dsa_idx_w_eff) + (r0 * n_idx_heads * 4) as u64,
                            cache.idx_k_ptr(),
                            0,
                            pb_ptr,
                            0,
                            0,
                            0,
                            0,
                            dp(&sc.dsa_idx_scores),
                            dp(&sc.dsa_topk_idx) + (r0 * idx_topk * 4) as u64,
                            sc,
                            rm,
                            n_idx_heads,
                            sub_start,
                            idx_topk,
                            s_stride,
                        )?;
                    } else {
                        let hist_ptr = dp(&sc.dsa_idx_hist);
                        if tree_anc_mask != 0 {
                            k.dsa_idx_score_opt_tree(
                                dp(&sc.dsa_idx_q_fp8) + (r0 * n_idx_heads * 128) as u64,
                                dp(&sc.dsa_idx_w_eff) + (r0 * n_idx_heads * 4) as u64,
                                cache.idx_k_ptr(),
                                dp(&sc.dsa_idx_scores),
                                hist_ptr,
                                sub_pos_ptr,
                                rm,
                                n_idx_heads,
                                sub_start,
                                sub_slen.max(idx_topk + 1),
                                s_stride,
                                tree_anc_mask + (r0 * 4) as u64,
                            )?;
                        } else {
                            k.dsa_idx_score(
                                dp(&sc.dsa_idx_q_fp8) + (r0 * n_idx_heads * 128) as u64,
                                dp(&sc.dsa_idx_w_eff) + (r0 * n_idx_heads * 4) as u64,
                                cache.idx_k_ptr(),
                                dp(&sc.dsa_idx_scores),
                                hist_ptr,
                                sub_pos_ptr,
                                rm,
                                n_idx_heads,
                                sub_start,
                                sub_slen.max(idx_topk + 1),
                                s_stride,
                            )?;
                        }
                        k.dsa_select_topk(
                            dp(&sc.dsa_idx_scores),
                            hist_ptr,
                            dp(&sc.dsa_topk_idx) + (r0 * idx_topk * 4) as u64,
                            sub_pos_ptr,
                            rm,
                            sub_start,
                            s_stride,
                            idx_topk,
                        )?;
                    }
                    r0 += rm;
                }
            }
        }
        dp(&sc.dsa_topk_idx)
    } else {
        0u64
    };

    let sms = crate::gpu::device_sm_count().max(1);
    let h_groups = dsa_hn.div_ceil(16).max(1);
    if m * h_groups >= sms && pos_ptr == 0 {
        // ST-ATTN-019 / ST-ATTN-064 Head-as-M BF16 TC FlashAttention-2 (dense & sparse!)
        k.dsa_sparse_mqa_tc_opt_tree(
            q_ptr,
            cache.kv_ptr(),
            topk_ptr,
            dp(&sc.dsa_o),
            pos_ptr,
            m,
            dsa_hn,
            start_pos,
            idx_topk,
            kv_mode,
            qkv_stride,
            tree_anc_mask,
        )?;
    } else {
        let max_cand = if pos_ptr != 0 || need_sparse {
            idx_topk
        } else {
            (start_pos + m).max(1)
        };
        let n_splits = dsa_dynamic_splits(m, dsa_hn, max_cand, DSA_SPLITS_MAX);
        if tree_anc_mask == 0
            && need_sparse
            && start_pos + 1 > idx_topk
            && dsa_hn <= 8
            && m >= 2
        {
            k.dsa_mqa_tc_split_union_g2(
                q_ptr,
                cache.kv_ptr(),
                0,
                topk_ptr,
                dp(&sc.dsa_partial_out),
                dp(&sc.dsa_partial_m),
                dp(&sc.dsa_partial_l),
                dp(&sc.dsa_o),
                pos_ptr,
                0,
                0,
                m,
                dsa_hn,
                start_pos,
                idx_topk,
                0,
                n_splits,
                kv_mode,
                qkv_stride,
            )?;
        } else {
            k.dsa_mqa_tc_split_opt_tree(
                q_ptr,
                cache.kv_ptr(),
                topk_ptr,
                dp(&sc.dsa_partial_out),
                dp(&sc.dsa_partial_m),
                dp(&sc.dsa_partial_l),
                dp(&sc.dsa_o),
                pos_ptr,
                m,
                dsa_hn,
                start_pos,
                idx_topk,
                n_splits,
                kv_mode,
                qkv_stride,
                tree_anc_mask,
            )?;
        }
    }
    if u_attn_f32 {
        k.dense_gemm_f32(&dsa.wo, dp(&sc.dsa_o), u_attn, m, dsa_hn * 256, false)?;
    } else {
        k.dense_gemm(&dsa.wo, dp(&sc.dsa_o), u_attn, m, dsa_hn * 256)?;
    }
    Ok(())
}

/// Run `w1` (with `clamped_relu2`) -> `w2` pair, fusing `clamped_relu2` directly into the
/// `W8A8 MXFP8` `cuBLASLt` input quantizer on wide prefill (`m >= 33`) so `ffn_h` avoids an extra
/// read+write BF16 round-trip (`0-ULP` identical to `clamped_relu2_bf16` + `bf16_to_mxfp8_lt`!).
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_dense_relu2_pair(
    k: &NemoChonkKernels,
    w1: &NemoChonkDenseDev,
    w2: &NemoChonkDenseDev,
    w2_col: Option<&DenseW2ColDev>,
    x_bf16: u64,
    ffn_h: u64,
    y_ptr: u64,
    m: usize,
    k_in: usize,
    k_mid: usize,
    dim: usize,
    clamp_c: f32,
    out_f32: bool,
    add_inplace: bool,
) -> Result<()> {
    if m >= 33
        && NemoChonkKernels::global_prefill_quant()
        && !crate::numerics::numerics_bitwise()
        && crate::cublaslt_quant::is_available()
        && (k_mid & 31) == 0
        && (dim & 15) == 0
        && (ffn_h & 15) == 0
        && matches!(
            w1,
            NemoChonkDenseDev::Mxfp8 { .. }
                | NemoChonkDenseDev::Nvfp4 { wht16: true, .. }
        )
        && matches!(w2, NemoChonkDenseDev::Mxfp8 { .. })
    {
        k.dense_gemm(w1, x_bf16, ffn_h, m, k_in)?;
        if k.dense_mxfp8_cublaslt_after_relu2(
            w2,
            ffn_h,
            y_ptr,
            m,
            k_mid,
            clamp_c,
            out_f32,
            add_inplace,
        )
        .is_ok()
        {
            return Ok(());
        }
        k.clamped_relu2_bf16(ffn_h, ffn_h, m * k_mid, clamp_c)?;
        return run_dense_w2(k, w2, w2_col, ffn_h, y_ptr, m, k_mid, dim, out_f32, add_inplace);
    }
    k.dense_gemm_relu2(w1, x_bf16, ffn_h, m, k_in, clamp_c)?;
    run_dense_w2(k, w2, w2_col, ffn_h, y_ptr, m, k_mid, dim, out_f32, add_inplace)
}

/// Dispatch ReLU^2 down-projection (`Dense.w2`, `ShortcutMoe.shared_w2`, `Mtp.moe.shared_w2`)
/// to zero-skipping column-sparse BF16 (`M <= 8`) when available, otherwise lossless BF12/BF16 TC GEMM.
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_dense_w2(
    k: &NemoChonkKernels,
    w2: &NemoChonkDenseDev,
    w2_col: Option<&DenseW2ColDev>,
    x_bf16: u64,
    y_ptr: u64,
    m: usize,
    k_in: usize,
    dim: usize,
    out_f32: bool,
    add_inplace: bool,
) -> Result<()> {
    if m <= 6 && k_in >= 32 && !crate::numerics::numerics_bitwise() {
        if let Some(col) = w2_col {
            return k.dense_w2_col_sparse(
                col.buf.device_ptr_u64(),
                dp(&col.alive_mask),
                x_bf16,
                y_ptr,
                m,
                k_in,
                dim,
                out_f32,
                add_inplace,
            );
        }
    }
    if out_f32 {
        k.dense_gemm_f32(w2, x_bf16, y_ptr, m, k_in, add_inplace)
    } else {
        k.dense_gemm(w2, x_bf16, y_ptr, m, k_in)
    }
}

/// Resolve edge-protected adaptive `k_min` for MoE layer `moe_layer_idx`:
/// - `None` (MTP layer) -> `0` (full `top_k`, never prune drafter!)
/// - Edge layers `{0..4, n_moe-4..n_moe-1}` -> protected at `(top_k - 1).max(cfg_k_min)` (`9` for Nano/Flash)
/// - Interior layers `{5..n_moe-5}` -> `cfg_k_min` (`6` in `--speed-profile max`, `0` in `exact`/`balanced`)
#[inline]
fn resolve_moe_layer_k_min(
    model: &NemoChonkModelDev,
    moe_layer_idx: Option<usize>,
    top_k: usize,
) -> usize {
    let cfg_k_min = NemoChonkKernels::global_moe_k_min();
    if cfg_k_min == 0 || cfg_k_min >= top_k || crate::numerics::numerics_bitwise() {
        return 0;
    }
    let Some(mi) = moe_layer_idx else {
        return 0;
    };
    let n_moe = model.cfg.num_moe_layers;
    if mi < 5 || mi + 4 >= n_moe {
        (top_k - 1).max(cfg_k_min)
    } else {
        cfg_k_min
    }
}

/// Wide prefill (`m > 32`) Stage 1: router + top-k + latent `down_proj` on `main_stream`
/// (isolated from `side_stream` so `strip_bf16` is never shared across streams!).
#[allow(clippy::too_many_arguments)]
fn run_routed_experts_wide_prep(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    moe: &ShortcutMoeDev,
    x_routed: u64,
    sc: &mut NemoChonkScratch,
    m: usize,
    moe_layer_idx: Option<usize>,
) -> Result<()> {
    let dim = model.cfg.dim;
    let e_total = model.cfg.moe.num_experts;
    let top_k = model.cfg.moe.topk;
    let routed_scale = model.cfg.moe.routed_scale;
    let bias_mode = match model.cfg.moe.router_bias_space {
        RouterBiasSpace::Score => 0i32,
        RouterBiasSpace::Logit => 1i32,
    };
    let eff_k_min = resolve_moe_layer_k_min(model, moe_layer_idx, top_k);
    k.dense_gemm_f32(&moe.gate_w, x_routed, dp(&sc.moe_logits), m, dim, false)?;
    k.dense_gemm(&moe.down_proj, x_routed, dp(&sc.moe_z_in), m, dim)?;
    k.router_sigmoid_topk_kmin(
        dp(&sc.moe_logits),
        dp(&moe.router_biases),
        dp(&sc.moe_ids),
        dp(&sc.moe_rw),
        m,
        e_total,
        top_k,
        routed_scale,
        bias_mode,
        eff_k_min,
    )?;
    if k.ep_rankcast_prefill && m >= 64 && !model.shard.ep_mirror {
        let (ep_groups, e_per_group) = match model.shard.moe_layout {
            crate::nemochonk::tp::shard::NemoChonkMoeLayout::Ep if model.shard.world > 1 => {
                (model.shard.world, e_total.div_ceil(model.shard.world))
            }
            crate::nemochonk::tp::shard::NemoChonkMoeLayout::Ep2d if model.shard.world >= 4 => {
                let g = model.shard.world / 2;
                (g, e_total.div_ceil(g))
            }
            _ => (1, e_total),
        };
        k.router_rankcast_prefill(
            dp(&sc.moe_logits),
            dp(&moe.router_biases),
            dp(&sc.moe_ids),
            dp(&sc.moe_rw),
            m,
            e_total,
            top_k,
            routed_scale,
            bias_mode,
            ep_groups,
            e_per_group,
        )?;
    }
    Ok(())
}

/// Wide prefill (`m > 32`) Stage 2: MXFP4 `mx_plan_w` + `mx_act_quant` + `mx_up_w` + `mx_down_w_col`
/// + `moe_combine_rmsnorm_bf16` (uses strictly private `sc.moe_*`/`sc.wide_*`/`sc.mx_*` buffers —
/// safe to overlap on `side_stream` concurrently with DSA + WideRes + Shared FFN!).
#[allow(clippy::too_many_arguments)]
fn run_routed_experts_wide_experts_mxfp4_tp1(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    moe: &ShortcutMoeDev,
    sc: &mut NemoChonkScratch,
    m: usize,
) -> Result<()> {
    let d_lat = model.cfg.moe.expert_latent_dim;
    let top_k = model.cfg.moe.topk;
    let clamp_c = model.cfg.clamped_relu2_scale;
    let e_first = model.shard.e_first;
    let n_local = model.shard.n_local_experts;
    let slot_of_e_ptr = model.ep_slot_of_e.as_ref().map_or(0u64, dp);
    let owner_of_e_ptr = model.ep_owner_of_e.as_ref().map_or(0u64, dp);
    let mirror_of_e_ptr = model.ep_mirror_of_e.as_ref().map_or(0u64, dp);
    let plan_tt = NC_MX_TT;
    let max_tiles = n_local + (m * top_k) / plan_tt + 8;
    k.mx_plan_w(NcMxPlanWArgs {
        ids: dp(&sc.moe_ids),
        cnt: dp(&sc.wide_cnt),
        off: dp(&sc.wide_off),
        list: dp(&sc.wide_list),
        tile_e: dp(&sc.wide_tile_e),
        tile_s: dp(&sc.wide_tile_s),
        n_tiles: dp(&sc.wide_n_tiles),
        slot_of_e: slot_of_e_ptr,
        owner_of_e: owner_of_e_ptr,
        mirror_of_e: mirror_of_e_ptr,
        route_local_slot: dp(&sc.moe_local_slot),
        rows: m as i32,
        top_k: top_k as i32,
        e_first: e_first as i32,
        n_local: n_local as i32,
        max_tiles: max_tiles as i32,
        tt: plan_tt as i32,
        my_rank: model.shard.rank as i32,
        world: model.shard.world as i32,
    })?;
    if let NemoChonkMoeWeightsDev::Mxfp4 {
        w1_mx1,
        w2_mx1,
        geom,
        w2_col,
        ..
    } = &moe.experts
    {
        k.mx_act_quant(
            true,
            dp(&sc.moe_z_in),
            d_lat,
            m,
            d_lat,
            dp(&sc.mx_xq),
            d_lat,
            dp(&sc.mx_xs),
            d_lat / 32,
        )?;
        let mt1 = crate::ergo::pack::mx_mtile_bytes(d_lat / 32) as u64;
        let mt2 = crate::ergo::pack::mx_mtile_bytes(geom.ns / 32) as u64;
        let ldhs = (geom.ns / 32).next_multiple_of(4) as i32;
        let up_args = NcMxWideArgs {
            w: w1_mx1.device_ptr_u64(),
            e_stride: geom.w1_bytes() as u64,
            mt_stride: mt1,
            aq: dp(&sc.mx_xq),
            as_: dp(&sc.mx_xs),
            list: dp(&sc.wide_list),
            off: dp(&sc.wide_off),
            tile_e: dp(&sc.wide_tile_e),
            tile_s: dp(&sc.wide_tile_s),
            n_tiles: dp(&sc.wide_n_tiles),
            hq: dp(&sc.mx_hq),
            hs: dp(&sc.mx_hs),
            route_out: 0,
            e_offs: 0,
            top_k: top_k as i32,
            nkb: (d_lat / 32) as i32,
            slice: geom.ns as i32,
            dim: d_lat as i32,
            lda: d_lat as i32,
            ldas: (d_lat / 32) as i32,
            ldh: geom.ns as i32,
            ldhs,
            clamp_c,
            pad0: 0,
        };
        k.mx_up_w(up_args, max_tiles)?;
        if let Some(c_w2) = w2_col.as_ref().filter(|_| w2_mx1.len() <= 1) {
            k.mx_down_w_col(
                NcMxWideColArgs {
                    w2_col: c_w2.w2_col.device_ptr_u64(),
                    s2_raw: dp(&c_w2.s2_raw),
                    aq: dp(&sc.mx_hq),
                    as_: dp(&sc.mx_hs),
                    list: dp(&sc.wide_list),
                    off: dp(&sc.wide_off),
                    tile_e: dp(&sc.wide_tile_e),
                    tile_s: dp(&sc.wide_tile_s),
                    n_tiles: dp(&sc.wide_n_tiles),
                    route_out: dp(&sc.moe_route_out),
                    nkb: (geom.ns / 32) as i32,
                    slice: geom.ns as i32,
                    dim: d_lat as i32,
                    lda: geom.ns as i32,
                    ldas: ldhs,
                    pad0: 0,
                },
                max_tiles,
            )?;
        } else {
            let dn_args = NcMxWideArgs {
                w: w2_mx1.device_ptr_u64(),
                e_stride: geom.w2_bytes() as u64,
                mt_stride: mt2,
                aq: dp(&sc.mx_hq),
                as_: dp(&sc.mx_hs),
                list: dp(&sc.wide_list),
                off: dp(&sc.wide_off),
                tile_e: dp(&sc.wide_tile_e),
                tile_s: dp(&sc.wide_tile_s),
                n_tiles: dp(&sc.wide_n_tiles),
                hq: 0,
                hs: 0,
                route_out: dp(&sc.moe_route_out),
                e_offs: 0,
                top_k: top_k as i32,
                nkb: (geom.ns / 32) as i32,
                slice: geom.ns as i32,
                dim: d_lat as i32,
                lda: geom.ns as i32,
                ldas: ldhs,
                ldh: 0,
                ldhs: 0,
                clamp_c,
                pad0: 0,
            };
            k.mx_down_w(dn_args, max_tiles)?;
        }
        k.moe_combine_rmsnorm_bf16(
            dp(&sc.moe_route_out),
            dp(&sc.moe_rw),
            dp(&moe.routed_norm),
            dp(&sc.moe_z_norm),
            m,
            top_k,
            d_lat,
            model.cfg.norm_eps,
        )?;
    }
    Ok(())
}

/// Compute local routed LatentMoE partial sum into `z_f32_dst [m, D_lat]` on `TP > 1` (writing
/// directly into the planar `sc.ar_f32 + m*D` tail for zero-pack single-AllReduce!), or directly
/// into `sc.moe_z_norm [m, D_lat]` via fused `moe_combine_rmsnorm_bf16` when `world == 1`.
#[allow(clippy::too_many_arguments)]
fn run_routed_experts_local(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    moe: &ShortcutMoeDev,
    x_routed: u64,
    z_f32_dst: u64,
    sc: &mut NemoChonkScratch,
    m: usize,
    record_journal: bool,
    moe_layer_idx: Option<usize>,
) -> Result<()> {
    let dim = model.cfg.dim;
    let d_lat = model.cfg.moe.expert_latent_dim;
    let e_total = model.cfg.moe.num_experts;
    let top_k = model.cfg.moe.topk;
    let routed_scale = model.cfg.moe.routed_scale;
    let clamp_c = model.cfg.clamped_relu2_scale;
    let bias_mode = match model.cfg.moe.router_bias_space {
        RouterBiasSpace::Score => 0i32,
        RouterBiasSpace::Logit => 1i32,
    };
    let e_first = model.shard.e_first;
    let n_local = model.shard.n_local_experts;
    let wide = m > 32;

    // 1. Lossless BF12/BF16-B32 TC router logits (FP32) + Latent down-proj (`x_routed [m, D] -> z_in [m, D_lat]`)
    if !wide && !k.on_side_stream() {
        k.run_on_side(|| k.dense_gemm(&moe.down_proj, x_routed, dp(&sc.moe_z_in), m, dim))?;
        k.dense_gemm_f32(&moe.gate_w, x_routed, dp(&sc.moe_logits), m, dim, false)?;
        k.join_side()?;
    } else {
        k.dense_gemm_f32(&moe.gate_w, x_routed, dp(&sc.moe_logits), m, dim, false)?;
        k.dense_gemm(&moe.down_proj, x_routed, dp(&sc.moe_z_in), m, dim)?;
    }

    let slot_of_e_ptr = model.ep_slot_of_e.as_ref().map_or(0u64, dp);
    let owner_of_e_ptr = model.ep_owner_of_e.as_ref().map_or(0u64, dp);
    let mirror_of_e_ptr = model.ep_mirror_of_e.as_ref().map_or(0u64, dp);
    let prof = crate::gpu::spec_profile_cfg(false);
    let (moe_budget, moe_keep) = if !wide && record_journal && m > 1 && prof.moe_budget_active() {
        (prof.budget_for_lanes(m.div_ceil(4)), prof.moe_keep)
    } else {
        (0usize, 0usize)
    };

    let eff_k_min = resolve_moe_layer_k_min(model, moe_layer_idx, top_k);

    if !wide {
        // Grouped decode/verify path (`m <= 32`)
        k.router_topk_and_plan_global(
            dp(&sc.moe_logits),
            dp(&moe.router_biases),
            dp(&sc.moe_ids),
            dp(&sc.moe_rw),
            m,
            e_total,
            top_k,
            routed_scale,
            bias_mode,
            dp(&sc.mx_plan),
            e_first,
            n_local,
            slot_of_e_ptr,
            owner_of_e_ptr,
            mirror_of_e_ptr,
            dp(&sc.moe_local_slot),
            model.shard.rank,
            model.shard.world,
            moe_budget,
            moe_keep,
            eff_k_min,
        )?;
        match &moe.experts {
            NemoChonkMoeWeightsDev::Mxfp4 {
                w1_mx1,
                w2_mx1,
                geom,
                w1_alive_mask,
                w2_col,
                w1_bp,
                tier_layer,
                up_offs,
                dn_offs,
            } => {
                let mt1 = crate::ergo::pack::mx_mtile_bytes(d_lat / 32) as u64;
                let mt2 = crate::ergo::pack::mx_mtile_bytes(geom.ns / 32) as u64;
                // 4-byte aligned scale stride so 4-wide UE8M0 loads stay aligned when `geom.ns % 128 != 0`
                // (e.g. TP=3/6 stock Flash or TP=8 pruned L12/L16 with ns=224).
                let ldhs = (geom.ns / 32).next_multiple_of(4) as i32;
                let has_w2_mx1 = w2_mx1.len() > 1;
                let use_col = tier_layer.is_none()
                    && m <= NC_MAX_VERIFY
                    && !crate::numerics::numerics_bitwise()
                    && w2_col.is_some()
                    && sc.mx_h_bf16.is_some()
                    && sc.mx_active_mask.is_some();
                let use_wide_col_tc = !use_col && !has_w2_mx1 && tier_layer.is_none() && w2_col.is_some();
                if use_wide_col_tc {
                    // M = 9..32 with in-place w2_col (no w2_mx1): use 100% Tensor-Core `mx_up_w + mx_down_w_col`!
                    let c_w2 = w2_col.as_ref().expect("w2_col checked");
                    let max_tiles = n_local + (m * top_k) / NC_MX_TT + 8;
                    k.mx_plan_w(NcMxPlanWArgs {
                        ids: dp(&sc.moe_ids),
                        cnt: dp(&sc.wide_cnt),
                        off: dp(&sc.wide_off),
                        list: dp(&sc.wide_list),
                        tile_e: dp(&sc.wide_tile_e),
                        tile_s: dp(&sc.wide_tile_s),
                        n_tiles: dp(&sc.wide_n_tiles),
                        slot_of_e: slot_of_e_ptr,
                        owner_of_e: owner_of_e_ptr,
                        mirror_of_e: mirror_of_e_ptr,
                        route_local_slot: dp(&sc.moe_local_slot),
                        rows: m as i32,
                        top_k: top_k as i32,
                        e_first: e_first as i32,
                        n_local: n_local as i32,
                        max_tiles: max_tiles as i32,
                        tt: NC_MX_TT as i32,
                        my_rank: model.shard.rank as i32,
                        world: model.shard.world as i32,
                    })?;
                    k.mx_act_quant(
                        true,
                        dp(&sc.moe_z_in),
                        d_lat,
                        m,
                        d_lat,
                        dp(&sc.mx_xq),
                        d_lat,
                        dp(&sc.mx_xs),
                        d_lat / 32,
                    )?;
                    k.mx_up_w(
                        NcMxWideArgs {
                            w: w1_mx1.device_ptr_u64(),
                            e_stride: geom.w1_bytes() as u64,
                            mt_stride: mt1,
                            aq: dp(&sc.mx_xq),
                            as_: dp(&sc.mx_xs),
                            list: dp(&sc.wide_list),
                            off: dp(&sc.wide_off),
                            tile_e: dp(&sc.wide_tile_e),
                            tile_s: dp(&sc.wide_tile_s),
                            n_tiles: dp(&sc.wide_n_tiles),
                            hq: dp(&sc.mx_hq),
                            hs: dp(&sc.mx_hs),
                            route_out: 0,
                            e_offs: 0,
                            top_k: top_k as i32,
                            nkb: (d_lat / 32) as i32,
                            slice: geom.ns as i32,
                            dim: d_lat as i32,
                            lda: d_lat as i32,
                            ldas: (d_lat / 32) as i32,
                            ldh: geom.ns as i32,
                            ldhs,
                            clamp_c,
                            pad0: 0,
                        },
                        max_tiles,
                    )?;
                    k.mx_down_w_col(
                        NcMxWideColArgs {
                            w2_col: c_w2.w2_col.device_ptr_u64(),
                            s2_raw: dp(&c_w2.s2_raw),
                            aq: dp(&sc.mx_hq),
                            as_: dp(&sc.mx_hs),
                            list: dp(&sc.wide_list),
                            off: dp(&sc.wide_off),
                            tile_e: dp(&sc.wide_tile_e),
                            tile_s: dp(&sc.wide_tile_s),
                            n_tiles: dp(&sc.wide_n_tiles),
                            route_out: dp(&sc.moe_route_out),
                            nkb: (geom.ns / 32) as i32,
                            slice: geom.ns as i32,
                            dim: d_lat as i32,
                            lda: geom.ns as i32,
                            ldas: ldhs,
                            pad0: 0,
                        },
                        max_tiles,
                    )?;
                } else if use_col {
                    let c_w2 = w2_col.as_ref().expect("w2_col checked");
                    let h_bf16_ptr = dp(sc.mx_h_bf16.as_ref().expect("mx_h_bf16 checked"));
                    let active_mask_ptr = dp(sc.mx_active_mask.as_ref().expect("mx_active_mask checked"));
                    let alive_ptr = w1_alive_mask.as_ref().map_or(0u64, dp);
                    if let Some(bp) = w1_bp.as_ref().filter(|_| m <= 8 && d_lat <= 1536) {
                        let default_conf = match crate::opts::lookup("moe-w1-bp").and_then(crate::opts::get).as_deref() {
                            Some("inplace") => 0.45f32,
                            _ => 1.008f32,
                        };
                        let conf_c = crate::opts::lookup("moe-w1-conf")
                            .and_then(crate::opts::get)
                            .and_then(|s| s.parse::<f32>().ok())
                            .unwrap_or(default_conf);
                        k.mx_up_bp_bf16(NcMxUpBpArgs {
                            p32: bp.p32.device_ptr_u64(),
                            p1: bp.p1.device_ptr_u64(),
                            p0: bp.p0.device_ptr_u64(),
                            s1: dp(&bp.s1),
                            rem2: dp(&bp.rem2),
                            rem3: dp(&bp.rem3),
                            x_bf16: dp(&sc.moe_z_in),
                            plan: dp(&sc.mx_plan),
                            h_bf16: h_bf16_ptr,
                            active_mask: active_mask_ptr,
                            alive_mask: alive_ptr,
                            rows: m as i32,
                            top_k: top_k as i32,
                            nkb: (d_lat / 32) as i32,
                            slice: geom.ns as i32,
                            ldx: d_lat as i32,
                            ldh: geom.ns as i32,
                            clamp_c,
                            conf_c,
                            relu2_tau: NemoChonkKernels::global_relu2_tau(),
                            pad_tau: 0,
                        })?;
                    } else {
                        k.mx_act_quant(
                            false,
                            dp(&sc.moe_z_in),
                            d_lat,
                            m,
                            d_lat,
                            dp(&sc.mx_xq),
                            d_lat,
                            dp(&sc.mx_xs),
                            d_lat / 32,
                        )?;
                        k.mx_up_g_bf16(NcMxUpBf16Args {
                            w: w1_mx1.device_ptr_u64(),
                            e_stride: geom.w1_bytes() as u64,
                            mt_stride: mt1,
                            xq: dp(&sc.mx_xq),
                            xs: dp(&sc.mx_xs),
                            plan: dp(&sc.mx_plan),
                            h_bf16: h_bf16_ptr,
                            active_mask: active_mask_ptr,
                            alive_mask: alive_ptr,
                            e_offs: 0,
                            rows: m as i32,
                            top_k: top_k as i32,
                            e_first: e_first as i32,
                            n_local: n_local as i32,
                            nkb: (d_lat / 32) as i32,
                            slice: geom.ns as i32,
                            ldx: d_lat as i32,
                            ldxs: (d_lat / 32) as i32,
                            ldh: geom.ns as i32,
                            clamp_c,
                            relu2_tau: NemoChonkKernels::global_relu2_tau(),
                            pad_tau: 0,
                        })?;
                    }
                    k.mx_down_col_det(
                        NcMxDownColArgs {
                            w2_col: c_w2.w2_col.device_ptr_u64(),
                            s2_raw: dp(&c_w2.s2_raw),
                            h_bf16: h_bf16_ptr,
                            active_mask: active_mask_ptr,
                            plan: dp(&sc.mx_plan),
                            route_out: dp(&sc.moe_route_out),
                            n_local: n_local as i32,
                            nkb: (geom.ns / 32) as i32,
                            slice: geom.ns as i32,
                            dim: d_lat as i32,
                            ldh: geom.ns as i32,
                            pad0: 0,
                        },
                        (m * top_k).min(n_local),
                    )?;
                } else {
                    k.mx_act_quant(
                        false,
                        dp(&sc.moe_z_in),
                        d_lat,
                        m,
                        d_lat,
                        dp(&sc.mx_xq),
                        d_lat,
                        dp(&sc.mx_xs),
                        d_lat / 32,
                    )?;
                    let (w1_p, w2_p, uo_p, do_p) = if let (Some(mgr), Some(tl)) =
                        (model.blob_tier.as_ref(), *tier_layer)
                    {
                        let uo = dp(up_offs.as_ref().expect("tiered nemochonk mxfp4 up_offs"));
                        let doff = dp(dn_offs.as_ref().expect("tiered nemochonk mxfp4 dn_offs"));
                        k.tfq5_tier_doorbell(
                            mgr.doorbell_dev_ptr(),
                            dp(&sc.mx_plan),
                            uo,
                            doff,
                            tl as u32,
                            n_local as u32,
                        )?;
                        mgr.drain_if_eager(k.cur_stream())?;
                        let base = mgr.l1_base_ptr();
                        (base, base, uo, doff)
                    } else {
                        (w1_mx1.device_ptr_u64(), w2_mx1.device_ptr_u64(), 0u64, 0u64)
                    };
                    k.mx_up_g(NcMxUpArgs {
                        w: w1_p,
                        e_stride: geom.w1_bytes() as u64,
                        mt_stride: mt1,
                        xq: dp(&sc.mx_xq),
                        xs: dp(&sc.mx_xs),
                        plan: dp(&sc.mx_plan),
                        hq: dp(&sc.mx_hq),
                        hs: dp(&sc.mx_hs),
                        e_offs: uo_p,
                        rows: m as i32,
                        top_k: top_k as i32,
                        e_first: e_first as i32,
                        n_local: n_local as i32,
                        nkb: (d_lat / 32) as i32,
                        slice: geom.ns as i32,
                        ldx: d_lat as i32,
                        ldxs: (d_lat / 32) as i32,
                        ldh: geom.ns as i32,
                        ldhs,
                        clamp_c,
                        pad0: 0,
                    })?;
                    k.mx_down_g(NcMxDownArgs {
                        w: w2_p,
                        e_stride: geom.w2_bytes() as u64,
                        mt_stride: mt2,
                        hq: dp(&sc.mx_hq),
                        hs: dp(&sc.mx_hs),
                        plan: dp(&sc.mx_plan),
                        route_out: dp(&sc.moe_route_out),
                        e_offs: do_p,
                        rows: m as i32,
                        top_k: top_k as i32,
                        e_first: e_first as i32,
                        n_local: n_local as i32,
                        nkb: (geom.ns / 32) as i32,
                        dim: d_lat as i32,
                        ldh: geom.ns as i32,
                        ldhs,
                    })?;
                }
            }
            NemoChonkMoeWeightsDev::Tfq5 {
                up_w,
                down_w,
                up_scales,
                down_scales,
                up_su,
                up_sv,
                down_su,
                down_sv,
                up_w_stride,
                dn_w_stride,
                up_rate_x2,
                down_rate_x2,
                moe_ns,
                tier_layer,
                up_word_offs,
                dn_word_offs,
            } => {
                let tbl = model.tfq5_tables.as_ref().expect("tfq5 tables loaded");
                let x_rot = sc.tfq5_x_rot.as_ref().expect("tfq5 x_rot");
                let x_sc = sc.tfq5_x_scale.as_ref().expect("tfq5 x_scale");
                let act_rot = sc.tfq5_act_rot.as_ref().expect("tfq5 act_rot");
                let act_sc = sc.tfq5_act_scale.as_ref().expect("tfq5 act_scale");
                let max_dist = (m * top_k).min(n_local);
                let (up_w_ptr, dn_w_ptr, up_wo_ptr, dn_wo_ptr) =
                    if let (Some(mgr), Some(tl)) = (model.moe_tier.as_ref(), *tier_layer) {
                        let uo = dp(up_word_offs.as_ref().expect("tiered nemochonk up_word_offs"));
                        let doff = dp(dn_word_offs.as_ref().expect("tiered nemochonk dn_word_offs"));
                        if mgr.uses_doorbell() {
                            k.tfq5_tier_doorbell(
                                mgr.doorbell_dev_ptr(),
                                dp(&sc.mx_plan),
                                uo,
                                doff,
                                tl as u32,
                                n_local as u32,
                            )?;
                            mgr.drain_if_eager(k.cur_stream())?;
                        }
                        let base = mgr.l1_base_ptr();
                        (base, base, uo, doff)
                    } else {
                        (up_w.device_ptr_u64(), down_w.device_ptr_u64(), 0u64, 0u64)
                    };
                let fold_up = m <= 6;
                if !fold_up {
                    k.tfq5_prep_up_x(
                        NcTfq5PrepUpXArgs {
                            up_su: dp(up_su),
                            x_bf16: dp(&sc.moe_z_in),
                            plan: dp(&sc.mx_plan),
                            x_rot: dp(x_rot),
                            x_scale: dp(x_sc),
                            top_k: top_k as i32,
                            hidden: d_lat as i32,
                        },
                        max_dist,
                    )?;
                }
                let (up_x_ptr, up_x_sc_ptr) = if fold_up {
                    (dp(&sc.moe_z_in), dp(up_su))
                } else {
                    (dp(x_rot), dp(x_sc))
                };
                k.tfq5_up_g(
                    NcTfq5UpArgs {
                        up_w: up_w_ptr,
                        up_scales: dp(up_scales),
                        up_sv: dp(up_sv),
                        down_su: dp(down_su),
                        lut_fp16: dp(&tbl.lut_fp16),
                        x_rot: up_x_ptr,
                        x_scale: up_x_sc_ptr,
                        plan: dp(&sc.mx_plan),
                        act_rot: dp(act_rot),
                        act_scale: dp(act_sc),
                        up_w_stride: *up_w_stride,
                        up_word_offs: up_wo_ptr,
                        top_k: top_k as i32,
                        hidden: d_lat as i32,
                        moe_ns: *moe_ns as i32,
                        rate_x2: *up_rate_x2 as i32,
                        clamp_c,
                        pad0: 0,
                    },
                    max_dist,
                    m,
                    fold_up,
                    sc.tfq5_sk2_part.as_ref().map(dp),
                )?;
                k.tfq5_down_g(
                    NcTfq5DownArgs {
                        down_w: dn_w_ptr,
                        down_scales: dp(down_scales),
                        down_sv: dp(down_sv),
                        lut_fp16: dp(&tbl.lut_fp16),
                        act_rot: dp(act_rot),
                        act_scale: dp(act_sc),
                        plan: dp(&sc.mx_plan),
                        route_out: dp(&sc.moe_route_out),
                        dn_w_stride: *dn_w_stride,
                        dn_word_offs: dn_wo_ptr,
                        top_k: top_k as i32,
                        hidden: d_lat as i32,
                        moe_ns: *moe_ns as i32,
                        rate_x2: *down_rate_x2 as i32,
                    },
                    max_dist,
                    m,
                    sc.tfq5_sk2_part.as_ref().map(dp),
                )?;
            }
        }
    } else {
        // Wide prefill path (`m > 32`)
        k.router_sigmoid_topk_kmin(
            dp(&sc.moe_logits),
            dp(&moe.router_biases),
            dp(&sc.moe_ids),
            dp(&sc.moe_rw),
            m,
            e_total,
            top_k,
            routed_scale,
            bias_mode,
            eff_k_min,
        )?;
        if k.ep_rankcast_prefill && m >= 64 && !model.shard.ep_mirror {
            let (ep_groups, e_per_group) = match model.shard.moe_layout {
                crate::nemochonk::tp::shard::NemoChonkMoeLayout::Ep if model.shard.world > 1 => {
                    (model.shard.world, e_total.div_ceil(model.shard.world))
                }
                crate::nemochonk::tp::shard::NemoChonkMoeLayout::Ep2d if model.shard.world >= 4 => {
                    let g = model.shard.world / 2;
                    (g, e_total.div_ceil(g))
                }
                _ => (1, e_total),
            };
            k.router_rankcast_prefill(
                dp(&sc.moe_logits),
                dp(&moe.router_biases),
                dp(&sc.moe_ids),
                dp(&sc.moe_rw),
                m,
                e_total,
                top_k,
                routed_scale,
                bias_mode,
                ep_groups,
                e_per_group,
            )?;
        }
        let plan_tt = NC_MX_TT;
        let max_tiles = n_local + (m * top_k) / plan_tt + 8;
        k.mx_plan_w(NcMxPlanWArgs {
            ids: dp(&sc.moe_ids),
            cnt: dp(&sc.wide_cnt),
            off: dp(&sc.wide_off),
            list: dp(&sc.wide_list),
            tile_e: dp(&sc.wide_tile_e),
            tile_s: dp(&sc.wide_tile_s),
            n_tiles: dp(&sc.wide_n_tiles),
            slot_of_e: slot_of_e_ptr,
            owner_of_e: owner_of_e_ptr,
            mirror_of_e: mirror_of_e_ptr,
            route_local_slot: dp(&sc.moe_local_slot),
            rows: m as i32,
            top_k: top_k as i32,
            e_first: e_first as i32,
            n_local: n_local as i32,
            max_tiles: max_tiles as i32,
            tt: plan_tt as i32,
            my_rank: model.shard.rank as i32,
            world: model.shard.world as i32,
        })?;
        match &moe.experts {
            NemoChonkMoeWeightsDev::Mxfp4 {
                w1_mx1,
                w2_mx1,
                geom,
                w2_col,
                tier_layer,
                ..
            } => {
                k.mx_act_quant(
                    true,
                    dp(&sc.moe_z_in),
                    d_lat,
                    m,
                    d_lat,
                    dp(&sc.mx_xq),
                    d_lat,
                    dp(&sc.mx_xs),
                    d_lat / 32,
                )?;
                let mt1 = crate::ergo::pack::mx_mtile_bytes(d_lat / 32) as u64;
                let mt2 = crate::ergo::pack::mx_mtile_bytes(geom.ns / 32) as u64;
                let ldhs = (geom.ns / 32).next_multiple_of(4) as i32;
                let run_wide = |w1_p: u64, w2_p: u64, uo_p: u64, do_p: u64, use_col_w2: Option<&crate::nemochonk::gpu::weights::Mxfp4W2ColDev>| -> Result<()> {
                    let up_args = NcMxWideArgs {
                        w: w1_p,
                        e_stride: geom.w1_bytes() as u64,
                        mt_stride: mt1,
                        aq: dp(&sc.mx_xq),
                        as_: dp(&sc.mx_xs),
                        list: dp(&sc.wide_list),
                        off: dp(&sc.wide_off),
                        tile_e: dp(&sc.wide_tile_e),
                        tile_s: dp(&sc.wide_tile_s),
                        n_tiles: dp(&sc.wide_n_tiles),
                        hq: dp(&sc.mx_hq),
                        hs: dp(&sc.mx_hs),
                        route_out: 0,
                        e_offs: uo_p,
                        top_k: top_k as i32,
                        nkb: (d_lat / 32) as i32,
                        slice: geom.ns as i32,
                        dim: d_lat as i32,
                        lda: d_lat as i32,
                        ldas: (d_lat / 32) as i32,
                        ldh: geom.ns as i32,
                        ldhs,
                        clamp_c,
                        pad0: 0,
                    };
                    k.mx_up_w(up_args, max_tiles)?;
                    if let Some(c_w2) = use_col_w2 {
                        k.mx_down_w_col(
                            NcMxWideColArgs {
                                w2_col: c_w2.w2_col.device_ptr_u64(),
                                s2_raw: dp(&c_w2.s2_raw),
                                aq: dp(&sc.mx_hq),
                                as_: dp(&sc.mx_hs),
                                list: dp(&sc.wide_list),
                                off: dp(&sc.wide_off),
                                tile_e: dp(&sc.wide_tile_e),
                                tile_s: dp(&sc.wide_tile_s),
                                n_tiles: dp(&sc.wide_n_tiles),
                                route_out: dp(&sc.moe_route_out),
                                nkb: (geom.ns / 32) as i32,
                                slice: geom.ns as i32,
                                dim: d_lat as i32,
                                lda: geom.ns as i32,
                                ldas: ldhs,
                                pad0: 0,
                            },
                            max_tiles,
                        )
                    } else {
                        let dn_args = NcMxWideArgs {
                            w: w2_p,
                            e_stride: geom.w2_bytes() as u64,
                            mt_stride: mt2,
                            aq: dp(&sc.mx_hq),
                            as_: dp(&sc.mx_hs),
                            list: dp(&sc.wide_list),
                            off: dp(&sc.wide_off),
                            tile_e: dp(&sc.wide_tile_e),
                            tile_s: dp(&sc.wide_tile_s),
                            n_tiles: dp(&sc.wide_n_tiles),
                            hq: 0,
                            hs: 0,
                            route_out: dp(&sc.moe_route_out),
                            e_offs: do_p,
                            top_k: top_k as i32,
                            nkb: (geom.ns / 32) as i32,
                            slice: geom.ns as i32,
                            dim: d_lat as i32,
                            lda: geom.ns as i32,
                            ldas: ldhs,
                            ldh: 0,
                            ldhs: 0,
                            clamp_c,
                            pad0: 0,
                        };
                        k.mx_down_w(dn_args, max_tiles)
                    }
                };
                if let (Some(mgr), Some(tl)) = (model.blob_tier.as_ref(), *tier_layer) {
                    let grant = mgr.acquire_prefill_layer(tl, k.cur_stream())?;
                    let res = run_wide(
                        grant.weights_base_ptr,
                        grant.weights_base_ptr,
                        grant.up_offs_ptr,
                        grant.dn_offs_ptr,
                        None,
                    );
                    let rel = mgr.release_prefill_layer(grant.vram_buf_slot, k.cur_stream());
                    res?;
                    rel?;
                } else {
                    run_wide(
                        w1_mx1.device_ptr_u64(),
                        w2_mx1.device_ptr_u64(),
                        0,
                        0,
                        w2_col.as_ref().filter(|_| w2_mx1.len() <= 1),
                    )?;
                }
            }
            NemoChonkMoeWeightsDev::Tfq5 {
                up_w,
                down_w,
                up_scales,
                down_scales,
                up_su,
                up_sv,
                down_su,
                down_sv,
                up_w_stride,
                dn_w_stride,
                up_rate_x2,
                down_rate_x2,
                moe_ns,
                tier_layer,
                ..
            } => {
                let tbl = model.tfq5_tables.as_ref().expect("tfq5 tables loaded");
                let act_rot = sc.tfq5_act_rot.as_ref().expect("tfq5 act_rot");
                let act_sc = sc.tfq5_act_scale.as_ref().expect("tfq5 act_scale");
                if let (Some(mgr), Some(tl)) = (model.moe_tier.as_ref(), *tier_layer) {
                    let grant = mgr.acquire_prefill_layer(tl, k.cur_stream())?;
                    let res = (|| -> Result<()> {
                        k.tfq5_up_w(
                            NcTfq5WideArgs {
                                w: grant.weights_base_ptr,
                                scales: dp(up_scales),
                                su: dp(up_su),
                                sv: dp(up_sv),
                                next_su: dp(down_su),
                                lut: dp(&tbl.lut_e4m3),
                                inp: dp(&sc.moe_z_in),
                                inp_scale: 0,
                                list: dp(&sc.wide_list),
                                off: dp(&sc.wide_off),
                                tile_e: dp(&sc.wide_tile_e),
                                tile_s: dp(&sc.wide_tile_s),
                                n_tiles: dp(&sc.wide_n_tiles),
                                out: dp(act_rot),
                                out_scale: dp(act_sc),
                                w_stride: *up_w_stride,
                                word_offs: grant.up_word_offs_ptr,
                                top_k: top_k as i32,
                                n_out: *moe_ns as i32,
                                k_in: d_lat as i32,
                                rate_x2: *up_rate_x2 as i32,
                                clamp_c,
                                pad0: 0,
                            },
                            max_tiles,
                            true,
                        )?;
                        k.tfq5_down_w(
                            NcTfq5WideArgs {
                                w: grant.weights_base_ptr,
                                scales: dp(down_scales),
                                su: 0,
                                sv: dp(down_sv),
                                next_su: 0,
                                lut: dp(&tbl.lut_e4m3),
                                inp: dp(act_rot),
                                inp_scale: dp(act_sc),
                                list: dp(&sc.wide_list),
                                off: dp(&sc.wide_off),
                                tile_e: dp(&sc.wide_tile_e),
                                tile_s: dp(&sc.wide_tile_s),
                                n_tiles: dp(&sc.wide_n_tiles),
                                out: dp(&sc.moe_route_out),
                                out_scale: 0,
                                w_stride: *dn_w_stride,
                                word_offs: grant.dn_word_offs_ptr,
                                top_k: top_k as i32,
                                n_out: d_lat as i32,
                                k_in: *moe_ns as i32,
                                rate_x2: *down_rate_x2 as i32,
                                clamp_c,
                                pad0: 0,
                            },
                            max_tiles,
                            true,
                        )
                    })();
                    let rel = mgr.release_prefill_layer(grant.vram_buf_slot, k.cur_stream());
                    res?;
                    rel?;
                } else {
                    k.tfq5_up_w(
                        NcTfq5WideArgs {
                            w: up_w.device_ptr_u64(),
                            scales: dp(up_scales),
                            su: dp(up_su),
                            sv: dp(up_sv),
                            next_su: dp(down_su),
                            lut: dp(&tbl.lut_e4m3),
                            inp: dp(&sc.moe_z_in),
                            inp_scale: 0,
                            list: dp(&sc.wide_list),
                            off: dp(&sc.wide_off),
                            tile_e: dp(&sc.wide_tile_e),
                            tile_s: dp(&sc.wide_tile_s),
                            n_tiles: dp(&sc.wide_n_tiles),
                            out: dp(act_rot),
                            out_scale: dp(act_sc),
                            w_stride: *up_w_stride,
                            word_offs: 0,
                            top_k: top_k as i32,
                            n_out: *moe_ns as i32,
                            k_in: d_lat as i32,
                            rate_x2: *up_rate_x2 as i32,
                            clamp_c,
                            pad0: 0,
                        },
                        max_tiles,
                        true,
                    )?;
                    k.tfq5_down_w(
                        NcTfq5WideArgs {
                            w: down_w.device_ptr_u64(),
                            scales: dp(down_scales),
                            su: 0,
                            sv: dp(down_sv),
                            next_su: 0,
                            lut: dp(&tbl.lut_e4m3),
                            inp: dp(act_rot),
                            inp_scale: dp(act_sc),
                            list: dp(&sc.wide_list),
                            off: dp(&sc.wide_off),
                            tile_e: dp(&sc.wide_tile_e),
                            tile_s: dp(&sc.wide_tile_s),
                            n_tiles: dp(&sc.wide_n_tiles),
                            out: dp(&sc.moe_route_out),
                            out_scale: 0,
                            w_stride: *dn_w_stride,
                            word_offs: 0,
                            top_k: top_k as i32,
                            n_out: d_lat as i32,
                            k_in: *moe_ns as i32,
                            rate_x2: *down_rate_x2 as i32,
                            clamp_c,
                            pad0: 0,
                        },
                        max_tiles,
                        true,
                    )?;
                }
            }
        }
    }

    if model.shard.is_distributed() {
        k.moe_weighted_combine_f32(
            dp(&sc.moe_route_out),
            dp(&sc.moe_ids),
            dp(&sc.moe_local_slot),
            dp(&sc.moe_rw),
            z_f32_dst,
            m,
            top_k,
            d_lat,
            e_first,
            n_local,
        )?;
    } else {
        // Single-launch fused weighted combine + routed_expert_norm -> BF16 [m, D_lat]!
        k.moe_combine_rmsnorm_bf16(
            dp(&sc.moe_route_out),
            dp(&sc.moe_rw),
            dp(&moe.routed_norm),
            dp(&sc.moe_z_norm),
            m,
            top_k,
            d_lat,
            model.cfg.norm_eps,
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct WideConsumerSpec {
    rl_a: u64,
    nw_a: u64,
    out_a: u64,
    rl_b: u64,
    nw_b: u64,
    out_b: u64,
}

#[inline]
fn block_attn_consumer_only(
    blk: &crate::nemochonk::gpu::weights::BlockDev,
    sc: &NemoChonkScratch,
) -> WideConsumerSpec {
    WideConsumerSpec {
        rl_a: dp(&blk.attn_conn.read_logit),
        nw_a: dp(&blk.attention_norm),
        out_a: dp(&sc.x_attn),
        rl_b: 0,
        nw_b: 0,
        out_b: 0,
    }
}

#[inline]
fn block_attn_consumer(
    blk: &crate::nemochonk::gpu::weights::BlockDev,
    sc: &NemoChonkScratch,
) -> WideConsumerSpec {
    match &blk.ffn {
        FfnDev::ShortcutMoe {
            shortcut_read_logit,
            shortcut_pre_norm,
            ..
        } => WideConsumerSpec {
            rl_a: dp(&blk.attn_conn.read_logit),
            nw_a: dp(&blk.attention_norm),
            out_a: dp(&sc.x_attn),
            rl_b: dp(shortcut_read_logit),
            nw_b: dp(shortcut_pre_norm),
            out_b: dp(&sc.x_sc),
        },
        _ => WideConsumerSpec {
            rl_a: dp(&blk.attn_conn.read_logit),
            nw_a: dp(&blk.attention_norm),
            out_a: dp(&sc.x_attn),
            rl_b: 0,
            nw_b: 0,
            out_b: 0,
        },
    }
}

#[inline]
fn next_trunk_consumer_at(
    model: &NemoChonkModelDev,
    sc: &NemoChonkScratch,
    block_idx: usize,
    tail_h_row: Option<usize>,
) -> WideConsumerSpec {
    if block_idx + 1 < model.blocks.len() {
        block_attn_consumer(&model.blocks[block_idx + 1], sc)
    } else {
        let row_off = tail_h_row.unwrap_or(0);
        WideConsumerSpec {
            rl_a: dp(&model.readout_logit),
            nw_a: dp(&model.norm),
            out_a: dp(&sc.h_final) + (row_off * sc.dim * 2) as u64,
            rl_b: 0,
            nw_b: 0,
            out_b: 0,
        }
    }
}

fn next_trunk_consumer(
    model: &NemoChonkModelDev,
    sc: &NemoChonkScratch,
    block_idx: usize,
) -> WideConsumerSpec {
    next_trunk_consumer_at(model, sc, block_idx, None)
}

#[inline]
fn apply_wide_consumer_rows(
    k: &NemoChonkKernels,
    sc: &NemoChonkScratch,
    cons: WideConsumerSpec,
    row_off: usize,
    row_cnt: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    let r_ptr = dp(&sc.r_wide) + (row_off * 3 * dim * 2) as u64;
    let oa_ptr = cons.out_a + (row_off * dim * 2) as u64;
    if cons.out_b != 0 {
        let ob_ptr = cons.out_b + (row_off * dim * 2) as u64;
        k.wide_read_dual_norm(
            r_ptr,
            cons.rl_a,
            cons.nw_a,
            cons.rl_b,
            cons.nw_b,
            oa_ptr,
            ob_ptr,
            row_cnt,
            dim,
            eps,
        )
    } else {
        k.wide_read_norm(r_ptr, cons.rl_a, cons.nw_a, oa_ptr, row_cnt, dim, eps)
    }
}

fn apply_wide_consumer(
    k: &NemoChonkKernels,
    sc: &NemoChonkScratch,
    cons: WideConsumerSpec,
    m: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    apply_wide_consumer_rows(k, sc, cons, 0, m, dim, eps)
}

/// Complete a BF16 wide-residual update (plus TP AllReduce when `xport.world > 1`)
/// fused with the immediately following consumer's `wide_read_{dual_,}norm_bf16`.
fn next_trunk_prefetch_weight<'a>(
    model: &'a NemoChonkModelDev,
    blk_idx: usize,
) -> Option<&'a crate::nemochonk::gpu::weights::NemoChonkDenseDev> {
    match model.blocks.get(blk_idx + 1) {
        Some(nb) => Some(match &nb.mixer {
            MixerDev::Gdp(g) => &g.w_qkvz,
            MixerDev::Dsa(d) => &d.w_qkv,
        }),
        None => Some(&model.output),
    }
}

/// Returns `Ok(true)` when `cons` outputs are already populated; `Ok(false)` when
/// callers must still invoke `apply_wide_consumer`.
#[allow(clippy::too_many_arguments)]
fn finish_bf16_write_and_next_consumer(
    k: &NemoChonkKernels,
    xport: &NemoChonkXport,
    r_wide: u64,
    u1: u64,
    u2: u64,
    conn: &crate::nemochonk::gpu::weights::WideConnDev,
    cons: WideConsumerSpec,
    prefetch_w: Option<&crate::nemochonk::gpu::weights::NemoChonkDenseDev>,
    m: usize,
    dim: usize,
    max_forget: f32,
    eps: f32,
) -> Result<bool> {
    let can_fuse = dim % 8 == 0 && dim <= 8192;
    if xport.world > 1 {
        let pf_opt = (m <= NC_MAX_VERIFY).then_some(prefetch_w).flatten();
        let n_elems = m * dim;
        let dpdl_slices = if u2 != 0 && n_elems % 128 == 0 {
            n_elems / 128
        } else {
            0
        };
        if u2 != 0 {
            if can_fuse && dpdl_slices >= 2 {
                if let Some((dpdl_rdy, plan)) = xport.stage_only_bf16_dpdl_plan(n_elems, dpdl_slices)
                {
                    k.bf16_add_inplace_dpdl(u1, u2, dpdl_rdy, dpdl_slices)?;
                    if xport.stage_only_bf16_dpdl(
                        &k.dev,
                        k.stream(),
                        u1,
                        n_elems,
                        dpdl_slices,
                    )? {
                        k.collect_wide_write_norm(
                            &plan,
                            r_wide,
                            u1,
                            m,
                            dim,
                            dp(&conn.write_logit),
                            dp(&conn.retention_logit),
                            max_forget,
                            cons.rl_a,
                            cons.nw_a,
                            cons.out_a,
                            cons.rl_b,
                            cons.nw_b,
                            cons.out_b,
                            eps,
                            pf_opt,
                        )?;
                        return Ok(true);
                    }
                }
            }
            if !can_fuse && dpdl_slices >= 2 {
                if let Some(dpdl_rdy) = xport.dpdl_rdy_for_bf16(n_elems, dpdl_slices) {
                    if let Some(pw) = pf_opt {
                        let _ = k.l2_prefetch_dense(pw, 8 * 1024 * 1024);
                    }
                    k.bf16_add_inplace_dpdl(u1, u2, dpdl_rdy, dpdl_slices)?;
                    if xport.all_reduce_bf16_io_dpdl(
                        &k.dev,
                        k.stream(),
                        u1,
                        n_elems,
                        dpdl_slices,
                        1,
                        n_elems * 2,
                    )? {
                        k.wide_write(
                            r_wide,
                            u1,
                            0,
                            dp(&conn.write_logit),
                            dp(&conn.retention_logit),
                            m,
                            dim,
                            max_forget,
                        )?;
                        return Ok(false);
                    }
                }
            }
            k.bf16_add_inplace(u1, u2, n_elems)?;
        }
        if can_fuse {
            if let Some(plan) = xport.stage_only_bf16(&k.dev, k.stream(), u1, n_elems)? {
                k.collect_wide_write_norm(
                    &plan,
                    r_wide,
                    u1,
                    m,
                    dim,
                    dp(&conn.write_logit),
                    dp(&conn.retention_logit),
                    max_forget,
                    cons.rl_a,
                    cons.nw_a,
                    cons.out_a,
                    cons.rl_b,
                    cons.nw_b,
                    cons.out_b,
                    eps,
                    pf_opt,
                )?;
                return Ok(true);
            }
        }
        if let Some(pw) = pf_opt {
            let _ = k.l2_prefetch_dense(pw, 8 * 1024 * 1024);
        }
        let ok = xport.all_reduce_bf16_native(&k.dev, k.stream(), u1, n_elems)?;
        ensure!(ok, "nemochonk native bf16 AR unexpectedly returned false");
        k.wide_write(
            r_wide,
            u1,
            0,
            dp(&conn.write_logit),
            dp(&conn.retention_logit),
            m,
            dim,
            max_forget,
        )?;
        Ok(false)
    } else if can_fuse {
        k.wide_write_read_norm(
            r_wide,
            u1,
            u2,
            dp(&conn.write_logit),
            dp(&conn.retention_logit),
            max_forget,
            cons.rl_a,
            cons.nw_a,
            cons.out_a,
            cons.rl_b,
            cons.nw_b,
            cons.out_b,
            m,
            dim,
            eps,
        )?;
        Ok(true)
    } else {
        k.wide_write(
            r_wide,
            u1,
            u2,
            dp(&conn.write_logit),
            dp(&conn.retention_logit),
            m,
            dim,
            max_forget,
        )?;
        Ok(false)
    }
}

/// Core trunk forward over `m` tokens (`m <= PREFILL_CHUNK`) whose embeddings are ALREADY
/// expanded into `sc.r_wide [m, 3, D]`. Writes post-readout normalized `sc.h_final [m, D]`,
/// and if `compute_logits`, projects `logits_rows` rows starting at `logits_row_off` into
/// `sc.logits_f32 [logits_rows, vn]`.
#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_core(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    m: usize,
    start_pos: usize,
    pos_ptr: u64,
    record_journal: bool,
    use_sparse_idx: bool,
    idx_prune: bool,
    logits_row_off: usize,
    logits_rows: usize,
    hook: Option<&mut ParityHook<'_>>,
    df2_taps: Option<Df2TapSpec<'_>>,
) -> Result<()> {
    forward_trunk_core_opt_tree(
        k, model, xport, state, sc, m, start_pos, pos_ptr, record_journal, use_sparse_idx,
        idx_prune, logits_row_off, logits_rows, hook, df2_taps, false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_core_opt_tree(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    m: usize,
    start_pos: usize,
    pos_ptr: u64,
    record_journal: bool,
    use_sparse_idx: bool,
    idx_prune: bool,
    logits_row_off: usize,
    logits_rows: usize,
    hook: Option<&mut ParityHook<'_>>,
    df2_taps: Option<Df2TapSpec<'_>>,
    tree_mode: bool,
) -> Result<()> {
    forward_trunk_core_range(
        k,
        model,
        xport,
        state,
        sc,
        m,
        start_pos,
        pos_ptr,
        record_journal,
        use_sparse_idx,
        idx_prune,
        logits_row_off,
        logits_rows,
        hook,
        df2_taps,
        tree_mode,
        0,
        model.blocks.len(),
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_block_range(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    m: usize,
    start_pos: usize,
    block_lo: usize,
    block_hi: usize,
    run_final_readout: bool,
    run_last_logits: bool,
) -> Result<()> {
    let lrows = if run_last_logits { 1 } else { 0 };
    let loff = m.saturating_sub(lrows);
    forward_trunk_core_range(
        k,
        model,
        xport,
        state,
        sc,
        m,
        start_pos,
        0,
        false,
        false,
        false,
        loff,
        lrows,
        None,
        None,
        false,
        block_lo,
        block_hi,
        run_final_readout,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_trunk_core_range(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    m: usize,
    start_pos: usize,
    pos_ptr: u64,
    record_journal: bool,
    use_sparse_idx: bool,
    idx_prune: bool,
    logits_row_off: usize,
    logits_rows: usize,
    mut hook: Option<&mut ParityHook<'_>>,
    df2_taps: Option<Df2TapSpec<'_>>,
    tree_mode: bool,
    block_lo: usize,
    block_hi: usize,
    run_final_readout: bool,
) -> Result<()> {
    ensure!(m > 0 && m <= sc.max_m, "invalid chunk m={m}");
    let dim = model.cfg.dim;
    let d_lat = model.cfg.moe.expert_latent_dim;
    let eps = model.cfg.norm_eps;
    let max_forget = model.cfg.wide_residual.max_forget;
    let clamp_c = model.cfg.clamped_relu2_scale;
    let kv_mode = kv_mode_id(state.kv_dtype);
    let tp_dist = xport.world > 1;
    let use_sp = tp_dist
        && !record_journal
        && pos_ptr == 0
        && m >= 128
        && hook.is_none()
        && xport.sp_ready()
        && crate::nemochonk::tp::xport::tp_sp_enabled();
    let sp_blocks: Vec<(usize, usize)> = if use_sp {
        (0..xport.world)
            .map(|r| crate::tp_xport::row_block(m, r, xport.world))
            .collect()
    } else {
        Vec::new()
    };
    let (sp_r0, sp_r1) = if use_sp { sp_blocks[xport.rank] } else { (0, m) };
    let sp_m = sp_r1 - sp_r0;
    let sp_rw_ptr = dp(&sc.r_wide) + (sp_r0 * 3 * dim * 2) as u64;

    let end_blk = block_hi.min(model.blocks.len());
    let skip_tail_ffn = end_blk == model.blocks.len()
        && logits_rows == 0
        && hook.is_none()
        && df2_taps.is_none()
        && model.mtp.is_none();
    let tail_row_only = end_blk == model.blocks.len()
        && run_final_readout
        && !use_sp
        && logits_rows == 1
        && logits_row_off == m - 1
        && m > 1
        && hook.is_none()
        && df2_taps.is_none()
        && model.mtp.is_none()
        && !tree_mode;
    let mut consumer_primed = false;
    for li in block_lo..end_blk {
        let blk = &model.blocks[li];
        let is_last_skip = skip_tail_ffn && li + 1 == end_blk;
        let is_tail_row = tail_row_only && li + 1 == end_blk;
        let tail_h_row = is_tail_row.then_some(logits_row_off);
        // 1. Read wide_residual (`dual` on ShortcutMoe to read R once for both mixer & routed MoE!)
        if !consumer_primed {
            let cons = if is_last_skip || is_tail_row {
                block_attn_consumer_only(blk, sc)
            } else {
                block_attn_consumer(blk, sc)
            };
            apply_wide_consumer(k, sc, cons, m, dim, eps)?;
        }
        let prev_primed = consumer_primed;
        consumer_primed = false;
        emit_df2_pre_mixer_tap(k, sc, blk.mixer_ckpt_idx, m, dim, df2_taps)?;
        emit_mtp3t_pre_mixer_tap(k, model, sc, blk.block_idx, m, dim, eps)?;

        // 2. Run Mixer (`GDP` or `DSA`) + (on `ShortcutMoe` blocks) sibling Routed MoE!
        //    - When `use_sp`: sequence-parallel prefill uses FP32 mixer outputs + 1-RTT BF16 reduce-scatter
        //      and `1/W` sequence-sharded wide_write / wide_read / rmsnorm!
        //    - When `ShortcutMoe`: planar `[m*D | m*D_lat]` FP32 on `TP > 1` (single fused AllReduce!),
        //      and for `m <= 16` (`ST-GRAPH-006`) overlap Routed MoE on `side_stream` ∥ Mixer on `main_stream`!
        //    - When standalone `M`/`M-` (`Dense`/`None`): native BF16-wire RDMA AllReduce (`ST-TP-002`/`ST-TP-030`)!
        let bf16_wire = tp_dist && xport.supports_bf16_native();
        let is_shortcut_moe = matches!(blk.ffn, FfnDev::ShortcutMoe { .. });
        let use_bf16_attn_ar = !use_sp && bf16_wire && !is_shortcut_moe;
        let (u_attn_ptr, u_attn_f32) = if tp_dist && !use_bf16_attn_ar {
            (dp(&sc.ar_f32), true)
        } else {
            (dp(&sc.u_attn), false)
        };
        let can_fork = match &blk.ffn {
            FfnDev::ShortcutMoe { moe, .. } => {
                m <= 32
                    && !is_last_skip
                    && !is_tail_row
                    && !matches!(
                        moe.down_proj,
                        crate::nemochonk::gpu::weights::NemoChonkDenseDev::Bf16 { .. }
                    )
            }
            _ => false,
        };
        // Deadlock-free wide prefill dual-stream (`m > 32`, `TP=1`, non-tiered MXFP4):
        // - DSA + ShortcutMoe: prep router+down on `main_stream`, fork MXFP4 experts onto `side_stream`
        //   concurrently with `DSA -> wide_write -> wide_read_norm -> shared_w1 -> shared_w2`!
        // - GDP + ShortcutMoe: run `GDP` first (never co-schedule WY with `side_stream`), then prep
        //   router+down and fork MXFP4 experts concurrently with `wide_write -> wide_read_norm -> shared_w1 -> shared_w2`!
        let wide_dual_moe = match &blk.ffn {
            FfnDev::ShortcutMoe { moe, .. } => {
                !tp_dist
                    && m > 32
                    && !is_last_skip
                    && !is_tail_row
                    && !use_sp
                    && !crate::numerics::numerics_bitwise()
                    && matches!(
                        moe.experts,
                        NemoChonkMoeWeightsDev::Mxfp4 { tier_layer: None, .. }
                    )
            }
            _ => false,
        };
        let wide_fork_before_mixer = wide_dual_moe && matches!(blk.mixer, MixerDev::Dsa(_));

        // Fork 1 (`ST-GRAPH-006`): launch Routed MoE on `side_stream` in parallel with Mixer on `main_stream`!
        let moe_li = model.cfg.blocks[li].moe_idx;
        if can_fork {
            if let FfnDev::ShortcutMoe { moe, .. } = &blk.ffn {
                let z_dst = if tp_dist {
                    dp(&sc.ar_f32) + (m * dim * 4) as u64
                } else {
                    dp(&sc.moe_z_f32)
                };
                k.run_on_side(|| {
                    run_routed_experts_local(k, model, moe, dp(&sc.x_sc), z_dst, sc, m, record_journal, moe_li)
                })?;
            }
        } else if wide_fork_before_mixer {
            if let FfnDev::ShortcutMoe { moe, .. } = &blk.ffn {
                run_routed_experts_wide_prep(k, model, moe, dp(&sc.x_sc), sc, m, moe_li)?;
                k.run_on_side(|| run_routed_experts_wide_experts_mxfp4_tp1(k, model, moe, sc, m))?;
            }
        }

        let tree_anc_mask = if tree_mode { dp(&sc.tree_anc_masks) } else { 0u64 };
        match &blk.mixer {
            MixerDev::Gdp(gdp) => {
                run_gdp_mixer_opt_tree(
                    k,
                    model,
                    gdp,
                    blk.gdp_idx.expect("gdp_idx"),
                    dp(&sc.x_attn),
                    u_attn_ptr,
                    u_attn_f32,
                    state,
                    sc,
                    m,
                    start_pos,
                    pos_ptr,
                    record_journal,
                    tree_mode,
                )?;
            }
            MixerDev::Dsa(dsa) => {
                let di = blk.dsa_idx.expect("dsa_idx");
                run_dsa_mixer_opt_tree(
                    k,
                    model,
                    dsa,
                    &state.dsa_layers[di],
                    di,
                    Some(xport),
                    kv_mode,
                    model.cfg.dsa.n_heads,
                    model.cfg.dsa.topk,
                    model.cfg.dsa.norm_eps,
                    dp(&sc.x_attn),
                    u_attn_ptr,
                    u_attn_f32,
                    sc,
                    m,
                    start_pos,
                    pos_ptr,
                    use_sparse_idx,
                    idx_prune,
                    tree_anc_mask,
                    can_fork || wide_fork_before_mixer,
                )?;
            }
        }

        if is_last_skip {
            break;
        }
        let m_ffn = if is_tail_row {
            let tail_row = m - 1;
            k.ptx.dtod_async(
                dp(&sc.r_wide),
                dp(&sc.r_wide) + (tail_row * 3 * dim * 2) as u64,
                3 * dim * 2,
            )?;
            if u_attn_f32 {
                k.ptx.dtod_async(
                    dp(&sc.ar_f32),
                    dp(&sc.ar_f32) + (tail_row * dim * 4) as u64,
                    dim * 4,
                )?;
            } else {
                k.ptx.dtod_async(
                    dp(&sc.u_attn),
                    dp(&sc.u_attn) + (tail_row * dim * 2) as u64,
                    dim * 2,
                )?;
            }
            if let FfnDev::ShortcutMoe {
                shortcut_read_logit,
                shortcut_pre_norm,
                ..
            } = &blk.ffn
            {
                if prev_primed {
                    k.ptx.dtod_async(
                        dp(&sc.x_sc),
                        dp(&sc.x_sc) + (tail_row * dim * 2) as u64,
                        dim * 2,
                    )?;
                } else {
                    k.wide_read_norm(
                        dp(&sc.r_wide),
                        dp(shortcut_read_logit),
                        dp(shortcut_pre_norm),
                        dp(&sc.x_sc),
                        1,
                        dim,
                        eps,
                    )?;
                }
            }
            1
        } else {
            m
        };

        // 3. Fused planar `[m*D | m*D_lat]` direct-FP32 AllReduce #1 + overlapped `up_proj` ∥ `shared_w1+w2` + native BF16 AllReduce #2!
        if let FfnDev::ShortcutMoe {
            conn,
            ffn_norm,
            moe,
            ..
        } = &blk.ffn
        {
            if wide_dual_moe {
                // Wide prefill dual-stream TP=1:
                // - If GDP mixer ran first, prep router+down on `main_stream` and fork MXFP4 experts now.
                // - Overlap `wide_write -> wide_read_norm -> shared_w1 -> shared_w2` on `main_stream`
                //   while `side_stream` completes MXFP4 experts + `moe_combine_rmsnorm` -> `sc.moe_z_norm`!
                if !wide_fork_before_mixer {
                    run_routed_experts_wide_prep(k, model, moe, dp(&sc.x_sc), sc, m_ffn, moe_li)?;
                    k.run_on_side(|| run_routed_experts_wide_experts_mxfp4_tp1(k, model, moe, sc, m_ffn))?;
                }
                k.wide_write(
                    dp(&sc.r_wide),
                    dp(&sc.u_attn),
                    0,
                    dp(&blk.attn_conn.write_logit),
                    dp(&blk.attn_conn.retention_logit),
                    m_ffn,
                    dim,
                    max_forget,
                )?;
                k.wide_read_norm(
                    dp(&sc.r_wide),
                    dp(&conn.read_logit),
                    dp(ffn_norm),
                    dp(&sc.x_attn),
                    m_ffn,
                    dim,
                    eps,
                )?;
                run_dense_relu2_pair(
                    k,
                    &moe.shared_w1,
                    &moe.shared_w2,
                    moe.shared_w2_col.as_ref(),
                    dp(&sc.x_attn),
                    dp(&sc.ffn_h),
                    dp(&sc.u_shared),
                    m_ffn,
                    dim,
                    model.shard.sh_ns,
                    dim,
                    clamp_c,
                    false,
                    false,
                )?;
                k.join_side()?;
                k.dense_gemm(&moe.up_proj, dp(&sc.moe_z_norm), dp(&sc.u_routed), m_ffn, d_lat)?;
                consumer_primed = finish_bf16_write_and_next_consumer(
                    k,
                    xport,
                    dp(&sc.r_wide),
                    dp(&sc.u_routed),
                    dp(&sc.u_shared),
                    conn,
                    next_trunk_consumer_at(model, sc, li, tail_h_row),
                    next_trunk_prefetch_weight(model, li),
                    m_ffn,
                    dim,
                    max_forget,
                    eps,
                )?;
            } else {
            if can_fork {
                k.join_side()?;
            } else {
                // `ST-TP-007`/`008`: overlap mixer SP reduce-scatter (`ar_f32[0..m*dim)`) on async RDMA stream
                // concurrently with local routed experts writing disjoint `ar_f32[m*dim..)`.
                if use_sp {
                    xport.sp_reduce_scatter_bf16_begin(&k.dev, k.stream(), dp(&sc.ar_f32), dim, &sp_blocks)?;
                }
                let z_dst = if tp_dist {
                    dp(&sc.ar_f32) + (m_ffn * dim * 4) as u64
                } else {
                    dp(&sc.moe_z_f32)
                };
                run_routed_experts_local(k, model, moe, dp(&sc.x_sc), z_dst, sc, m_ffn, record_journal, moe_li)?;
            }
            if use_sp {
                xport.sp_reduce_scatter_bf16_finish(k.stream())?;
                xport.sp_reduce_scatter_bf16_begin(
                    &k.dev,
                    k.stream(),
                    dp(&sc.ar_f32) + (m * dim * 4) as u64,
                    d_lat,
                    &sp_blocks,
                )?;
                k.wide_write_f32(
                    sp_rw_ptr,
                    dp(&sc.ar_f32) + (sp_r0 * dim * 4) as u64,
                    0,
                    dp(&blk.attn_conn.write_logit),
                    dp(&blk.attn_conn.retention_logit),
                    sp_m,
                    dim,
                    max_forget,
                )?;
                k.wide_read_norm(
                    sp_rw_ptr,
                    dp(&conn.read_logit),
                    dp(ffn_norm),
                    dp(&sc.x_attn) + (sp_r0 * dim * 2) as u64,
                    sp_m,
                    dim,
                    eps,
                )?;
                xport.sp_reduce_scatter_bf16_finish(k.stream())?;
                k.rmsnorm_f32_to_bf16(
                    dp(&sc.ar_f32) + ((m * dim + sp_r0 * d_lat) * 4) as u64,
                    dp(&moe.routed_norm),
                    dp(&sc.moe_z_norm) + (sp_r0 * d_lat * 2) as u64,
                    sp_m,
                    d_lat,
                    eps,
                )?;
                xport.sp_all_gather_multi(
                    &k.dev,
                    k.stream(),
                    &[(dp(&sc.x_attn), dim * 2), (dp(&sc.moe_z_norm), d_lat * 2)],
                    &sp_blocks,
                )?;
                let z_shard_ptr = dp(&sc.moe_z_norm) + (model.shard.lat_i0 * 2) as u64;
                k.dense_gemm_f32(&moe.up_proj, z_shard_ptr, dp(&sc.ar_f32), m, d_lat, false)?;
                run_dense_relu2_pair(
                    k,
                    &moe.shared_w1,
                    &moe.shared_w2,
                    None,
                    dp(&sc.x_attn),
                    dp(&sc.ffn_h),
                    dp(&sc.ar_f32),
                    m,
                    dim,
                    model.shard.sh_ns,
                    dim,
                    clamp_c,
                    true,
                    true,
                )?;
                xport.sp_reduce_scatter_bf16(&k.dev, k.stream(), dp(&sc.ar_f32), dim, &sp_blocks)?;
                k.wide_write_f32(
                    sp_rw_ptr,
                    dp(&sc.ar_f32) + (sp_r0 * dim * 4) as u64,
                    0,
                    dp(&conn.write_logit),
                    dp(&conn.retention_logit),
                    sp_m,
                    dim,
                    max_forget,
                )?;
            } else if tp_dist {
                if m_ffn <= 32 {
                    let _ = k.l2_prefetch_dense(&moe.up_proj, 4 * 1024 * 1024);
                    let _ = k.l2_prefetch_dense(&moe.shared_w1, 4 * 1024 * 1024);
                }
                xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m_ffn * (dim + d_lat))?;
                // Direct-FP32 wide_write consumer from `sc.ar_f32[0 .. m*D)` -> R'
                k.wide_write_f32(
                    dp(&sc.r_wide),
                    dp(&sc.ar_f32),
                    0,
                    dp(&blk.attn_conn.write_logit),
                    dp(&blk.attn_conn.retention_logit),
                    m_ffn,
                    dim,
                    max_forget,
                )?;
                let z_shard_ptr = dp(&sc.moe_z_norm) + (model.shard.lat_i0 * 2) as u64;
                if bf16_wire {
                    // Native BF16 AllReduce #2 (`ST-TP-002`/`ST-TP-030`): `up_proj -> u_routed` overlaps
                    // completely with `wide_read_norm + shared_w1_relu2 + shared_w2 -> u_shared`!
                    if can_fork {
                        k.run_on_side(|| {
                            k.rmsnorm_f32_to_bf16(
                                dp(&sc.ar_f32) + (m_ffn * dim * 4) as u64,
                                dp(&moe.routed_norm),
                                dp(&sc.moe_z_norm),
                                m_ffn,
                                d_lat,
                                eps,
                            )?;
                            k.dense_gemm(&moe.up_proj, z_shard_ptr, dp(&sc.u_routed), m_ffn, d_lat)
                        })?;
                    } else {
                        k.rmsnorm_f32_to_bf16(
                            dp(&sc.ar_f32) + (m_ffn * dim * 4) as u64,
                            dp(&moe.routed_norm),
                            dp(&sc.moe_z_norm),
                            m_ffn,
                            d_lat,
                            eps,
                        )?;
                        k.dense_gemm(&moe.up_proj, z_shard_ptr, dp(&sc.u_routed), m_ffn, d_lat)?;
                    }
                    k.wide_read_norm(
                        dp(&sc.r_wide),
                        dp(&conn.read_logit),
                        dp(ffn_norm),
                        dp(&sc.x_attn),
                        m_ffn,
                        dim,
                        eps,
                    )?;
                    run_dense_relu2_pair(
                        k,
                        &moe.shared_w1,
                        &moe.shared_w2,
                        moe.shared_w2_col.as_ref(),
                        dp(&sc.x_attn),
                        dp(&sc.ffn_h),
                        dp(&sc.u_shared),
                        m_ffn,
                        dim,
                        model.shard.sh_ns,
                        dim,
                        clamp_c,
                        false,
                        false,
                    )?;
                    if can_fork {
                        k.join_side()?;
                    }
                    consumer_primed = finish_bf16_write_and_next_consumer(
                        k,
                        xport,
                        dp(&sc.r_wide),
                        dp(&sc.u_routed),
                        dp(&sc.u_shared),
                        conn,
                        next_trunk_consumer_at(model, sc, li, tail_h_row),
                        next_trunk_prefetch_weight(model, li),
                        m_ffn,
                        dim,
                        max_forget,
                        eps,
                    )?;
                } else {
                    if can_fork {
                        k.run_on_side(|| {
                            k.rmsnorm_f32_to_bf16(
                                dp(&sc.ar_f32) + (m_ffn * dim * 4) as u64,
                                dp(&moe.routed_norm),
                                dp(&sc.moe_z_norm),
                                m_ffn,
                                d_lat,
                                eps,
                            )?;
                            k.dense_gemm_f32(&moe.up_proj, z_shard_ptr, dp(&sc.ar_f32), m_ffn, d_lat, false)
                        })?;
                    } else {
                        k.rmsnorm_f32_to_bf16(
                            dp(&sc.ar_f32) + (m_ffn * dim * 4) as u64,
                            dp(&moe.routed_norm),
                            dp(&sc.moe_z_norm),
                            m_ffn,
                            d_lat,
                            eps,
                        )?;
                        k.dense_gemm_f32(&moe.up_proj, z_shard_ptr, dp(&sc.ar_f32), m_ffn, d_lat, false)?;
                    }
                    k.wide_read_norm(
                        dp(&sc.r_wide),
                        dp(&conn.read_logit),
                        dp(ffn_norm),
                        dp(&sc.x_attn),
                        m_ffn,
                        dim,
                        eps,
                    )?;
                    k.dense_gemm_relu2(&moe.shared_w1, dp(&sc.x_attn), dp(&sc.ffn_h), m_ffn, dim, clamp_c)?;
                    if can_fork {
                        k.join_side()?;
                    }
                    run_dense_w2(
                        k,
                        &moe.shared_w2,
                        moe.shared_w2_col.as_ref(),
                        dp(&sc.ffn_h),
                        dp(&sc.ar_f32),
                        m_ffn,
                        model.shard.sh_ns,
                        dim,
                        true,
                        true,
                    )?;
                    xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m_ffn * dim)?;
                    k.wide_write_f32(
                        dp(&sc.r_wide),
                        dp(&sc.ar_f32),
                        0,
                        dp(&conn.write_logit),
                        dp(&conn.retention_logit),
                        m_ffn,
                        dim,
                        max_forget,
                    )?;
                }
            } else {
                // TP=1: write mixer update into R -> R'
                k.wide_write(
                    dp(&sc.r_wide),
                    dp(&sc.u_attn),
                    0,
                    dp(&blk.attn_conn.write_logit),
                    dp(&blk.attn_conn.retention_logit),
                    m_ffn,
                    dim,
                    max_forget,
                )?;
                // Fork 2 (`ST-GRAPH-006`): `up_proj -> u_routed` on `side_stream` ∥ `shared_w1 + shared_w2 -> u_shared` on `main_stream`!
                if can_fork {
                    k.run_on_side(|| {
                        k.dense_gemm(&moe.up_proj, dp(&sc.moe_z_norm), dp(&sc.u_routed), m_ffn, d_lat)
                    })?;
                } else {
                    k.dense_gemm(&moe.up_proj, dp(&sc.moe_z_norm), dp(&sc.u_routed), m_ffn, d_lat)?;
                }

                // Shared expert reads POST-mixer R' with fused `clamped_relu2`
                k.wide_read_norm(
                    dp(&sc.r_wide),
                    dp(&conn.read_logit),
                    dp(ffn_norm),
                    dp(&sc.x_attn),
                    m_ffn,
                    dim,
                    eps,
                )?;
                run_dense_relu2_pair(
                    k,
                    &moe.shared_w1,
                    &moe.shared_w2,
                    moe.shared_w2_col.as_ref(),
                    dp(&sc.x_attn),
                    dp(&sc.ffn_h),
                    dp(&sc.u_shared),
                    m_ffn,
                    dim,
                    model.shard.sh_ns,
                    dim,
                    clamp_c,
                    false,
                    false,
                )?;
                if can_fork {
                    k.join_side()?;
                }

                // Fused wide_write(R', u_routed + u_shared) + next consumer read_norm
                consumer_primed = finish_bf16_write_and_next_consumer(
                    k,
                    xport,
                    dp(&sc.r_wide),
                    dp(&sc.u_routed),
                    dp(&sc.u_shared),
                    conn,
                    next_trunk_consumer_at(model, sc, li, tail_h_row),
                    next_trunk_prefetch_weight(model, li),
                    m_ffn,
                    dim,
                    max_forget,
                    eps,
                )?;
            }
            }
        } else if use_sp {
            xport.sp_reduce_scatter_bf16(&k.dev, k.stream(), dp(&sc.ar_f32), dim, &sp_blocks)?;
            k.wide_write_f32(
                sp_rw_ptr,
                dp(&sc.ar_f32) + (sp_r0 * dim * 4) as u64,
                0,
                dp(&blk.attn_conn.write_logit),
                dp(&blk.attn_conn.retention_logit),
                sp_m,
                dim,
                max_forget,
            )?;
            if let FfnDev::Dense { conn, ffn_norm, w1, w2, .. } = &blk.ffn {
                k.wide_read_norm(
                    sp_rw_ptr,
                    dp(&conn.read_logit),
                    dp(ffn_norm),
                    dp(&sc.x_attn) + (sp_r0 * dim * 2) as u64,
                    sp_m,
                    dim,
                    eps,
                )?;
                xport.sp_all_gather_multi(&k.dev, k.stream(), &[(dp(&sc.x_attn), dim * 2)], &sp_blocks)?;
                run_dense_relu2_pair(
                    k,
                    w1,
                    w2,
                    None,
                    dp(&sc.x_attn),
                    dp(&sc.ffn_h),
                    dp(&sc.ar_f32),
                    m,
                    dim,
                    model.shard.ff_ns,
                    dim,
                    clamp_c,
                    true,
                    false,
                )?;
                xport.sp_reduce_scatter_bf16(&k.dev, k.stream(), dp(&sc.ar_f32), dim, &sp_blocks)?;
                k.wide_write_f32(
                    sp_rw_ptr,
                    dp(&sc.ar_f32) + (sp_r0 * dim * 4) as u64,
                    0,
                    dp(&conn.write_logit),
                    dp(&conn.retention_logit),
                    sp_m,
                    dim,
                    max_forget,
                )?;
            }
        } else {
            // Standalone `M` or `M-` (Dense FFN / None): fused RDMA/TP=1 Write + Next Consumer!
            if tp_dist && !use_bf16_attn_ar {
                xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m_ffn * dim)?;
                k.wide_write_f32(
                    dp(&sc.r_wide),
                    dp(&sc.ar_f32),
                    0,
                    dp(&blk.attn_conn.write_logit),
                    dp(&blk.attn_conn.retention_logit),
                    m_ffn,
                    dim,
                    max_forget,
                )?;
                if let FfnDev::Dense { conn, ffn_norm, .. } = &blk.ffn {
                    k.wide_read_norm(
                        dp(&sc.r_wide),
                        dp(&conn.read_logit),
                        dp(ffn_norm),
                        dp(&sc.x_attn),
                        m_ffn,
                        dim,
                        eps,
                    )?;
                }
            } else {
                let attn_cons = match &blk.ffn {
                    FfnDev::Dense { conn, ffn_norm, .. } => WideConsumerSpec {
                        rl_a: dp(&conn.read_logit),
                        nw_a: dp(ffn_norm),
                        out_a: dp(&sc.x_attn),
                        rl_b: 0,
                        nw_b: 0,
                        out_b: 0,
                    },
                    _ => next_trunk_consumer_at(model, sc, li, tail_h_row),
                };
                let attn_pf = match &blk.ffn {
                    FfnDev::Dense { w1, .. } => Some(w1),
                    _ => next_trunk_prefetch_weight(model, li),
                };
                let primed = finish_bf16_write_and_next_consumer(
                    k,
                    xport,
                    dp(&sc.r_wide),
                    dp(&sc.u_attn),
                    0,
                    &blk.attn_conn,
                    attn_cons,
                    attn_pf,
                    m_ffn,
                    dim,
                    max_forget,
                    eps,
                )?;
                if matches!(blk.ffn, FfnDev::Dense { .. }) {
                    if !primed {
                        apply_wide_consumer(k, sc, attn_cons, m_ffn, dim, eps)?;
                    }
                } else {
                    consumer_primed = primed;
                }
            }
            if let FfnDev::Dense {
                conn,
                w1,
                w2,
                w2_col,
                ..
            } = &blk.ffn
            {
                if bf16_wire || !tp_dist {
                    run_dense_relu2_pair(
                        k,
                        w1,
                        w2,
                        w2_col.as_ref(),
                        dp(&sc.x_attn),
                        dp(&sc.ffn_h),
                        dp(&sc.u_shared),
                        m_ffn,
                        dim,
                        model.shard.ff_ns,
                        dim,
                        clamp_c,
                        false,
                        false,
                    )?;
                    consumer_primed = finish_bf16_write_and_next_consumer(
                        k,
                        xport,
                        dp(&sc.r_wide),
                        dp(&sc.u_shared),
                        0,
                        conn,
                        next_trunk_consumer_at(model, sc, li, tail_h_row),
                        next_trunk_prefetch_weight(model, li),
                        m_ffn,
                        dim,
                        max_forget,
                        eps,
                    )?;
                } else {
                    run_dense_relu2_pair(
                        k,
                        w1,
                        w2,
                        w2_col.as_ref(),
                        dp(&sc.x_attn),
                        dp(&sc.ffn_h),
                        dp(&sc.ar_f32),
                        m_ffn,
                        dim,
                        model.shard.ff_ns,
                        dim,
                        clamp_c,
                        true,
                        false,
                    )?;
                    xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m_ffn * dim)?;
                    k.wide_write_f32(
                        dp(&sc.r_wide),
                        dp(&sc.ar_f32),
                        0,
                        dp(&conn.write_logit),
                        dp(&conn.retention_logit),
                        m_ffn,
                        dim,
                        max_forget,
                    )?;
                }
            }
        }

        if use_sp {
            emit_df2_post_block_tap_rows(k, model, sc, blk.block_idx, sp_r0, sp_m, dim, eps, df2_taps)?;
            let next_cons = next_trunk_consumer(model, sc, li);
            apply_wide_consumer_rows(k, sc, next_cons, sp_r0, sp_m, dim, eps)?;
            if li + 1 < end_blk {
                if next_cons.out_b != 0 {
                    xport.sp_all_gather_multi(
                        &k.dev,
                        k.stream(),
                        &[(next_cons.out_a, dim * 2), (next_cons.out_b, dim * 2)],
                        &sp_blocks,
                    )?;
                } else {
                    xport.sp_all_gather_multi(
                        &k.dev,
                        k.stream(),
                        &[(next_cons.out_a, dim * 2)],
                        &sp_blocks,
                    )?;
                }
            }
            consumer_primed = true;
        } else {
            emit_df2_post_block_tap_rows(k, model, sc, blk.block_idx, 0, m, dim, eps, df2_taps)?;
        }

        if let Some(ref mut hk) = hook {
            if hk.want_blocks.contains(&blk.block_idx) {
                k.sync()?;
                let raw = k.dev.dtoh_sync_copy(&sc.r_wide)?;
                let n_el = m * 3 * dim;
                let vals: Vec<f32> = raw[..n_el]
                    .iter()
                    .map(|&u| crate::nemochonk::config::bf16_to_f32(u))
                    .collect();
                hk.captures.push((blk.block_idx, vals));
            }
        }
    }

    // Final wide_residual readout + norm -> `sc.h_final [m, D]`
    if !run_final_readout || skip_tail_ffn {
        return Ok(());
    }
    if !consumer_primed {
        if tail_row_only {
            k.wide_read_norm(
                dp(&sc.r_wide),
                dp(&model.readout_logit),
                dp(&model.norm),
                dp(&sc.h_final) + (logits_row_off * dim * 2) as u64,
                1,
                dim,
                eps,
            )?;
        } else {
            k.wide_read_norm(
                dp(&sc.r_wide),
                dp(&model.readout_logit),
                dp(&model.norm),
                dp(&sc.h_final),
                m,
                dim,
                eps,
            )?;
        }
    }
    if use_sp {
        if let Some(ts) = df2_taps {
            if ts.kind != Df2TapKind::MixerReadout {
                let n_taps = ts.want_blocks.len();
                xport.sp_all_gather_multi(
                    &k.dev,
                    k.stream(),
                    &[(ts.dst_ptr, n_taps * dim * 2), (dp(&sc.h_final), dim * 2)],
                    &sp_blocks,
                )?;
            } else {
                xport.sp_all_gather_multi(&k.dev, k.stream(), &[(dp(&sc.h_final), dim * 2)], &sp_blocks)?;
            }
        } else if logits_rows > 0 || model.mtp.is_some() {
            xport.sp_all_gather_multi(&k.dev, k.stream(), &[(dp(&sc.h_final), dim * 2)], &sp_blocks)?;
        }
    }
    emit_df2_final_tap(k, model, sc, m, dim, df2_taps)?;
    if tail_row_only {
        emit_mtp3t_final_and_fuse(k, model, sc, logits_row_off, 1, dim, eps)?;
    } else {
        emit_mtp3t_final_and_fuse(k, model, sc, 0, m, dim, eps)?;
    }

    if logits_rows > 0 {
        ensure!(logits_rows <= NC_MAX_VERIFY && logits_row_off + logits_rows <= m);
        let h_ptr = dp(&sc.h_final) + (logits_row_off * dim * 2) as u64;
        k.lm_head_f32(&model.output, h_ptr, dp(&sc.logits_f32), logits_rows)?;
    }
    Ok(())
}

/// Run trunk forward over `tokens` (automatically chunking `> PREFILL_CHUNK` into 512-token chunks),
/// updating `state.seq_len`. Computes FP32 logits for the last `logits_rows` tokens (`1` for prefill,
/// `m` for verify). Optionally uses a cached CUDA Graph for `m <= NC_MAX_VERIFY`!
#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_tokens(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tokens: &[i32],
    record_journal: bool,
    all_row_logits: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    slot_tag: usize,
    hook: Option<&mut ParityHook<'_>>,
) -> Result<()> {
    forward_trunk_tokens_with_taps(
        k,
        model,
        xport,
        state,
        sc,
        tokens,
        record_journal,
        all_row_logits,
        graphs,
        slot_tag,
        hook,
        None,
    )
}

/// Per-step plan for Preconditioned `0-ULP` Certified NVFP4 LM-Head (`W4Cert`),
/// supporting BOTH `T == 0` AND `T > 0` (`M = 1..=32`, `TP = 1..=8`, with or without penalties).
#[derive(Clone, Debug)]
pub struct W4CertPlan {
    pub row_deltas: Vec<f32>,
    pub row_topks: Vec<i32>,
    pub has_pen: bool,
    pub lane_hist_ptrs: Vec<u64>,
    pub lane_rep_pen: Vec<f32>,
    pub lane_freq_pen: Vec<f32>,
    pub lane_pres_pen: Vec<f32>,
}

/// Compute exact `0-ULP` certified cutoff `(delta, top_k)` for one lane's sampling config.
/// Returns `None` if the sampling parameters require exact full-vocab partition function `Z`
/// (e.g., `top_p < 1.0` without `top_k` in strict `exact` mode, or non-monotone penalties).
#[inline]
fn w4cert_lane_cut(
    temp: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    rep_pen: f32,
    freq_pen: f32,
    pres_pen: f32,
) -> Option<(f32, i32)> {
    // Non-monotone penalties could increase logits of seen tokens beyond `z_hat + rad`
    if (rep_pen > 0.0 && rep_pen < 1.0 - 1e-6) || freq_pen < -1e-6 || pres_pen < -1e-6 {
        return None;
    }
    if temp <= 0.0 {
        return Some((0.0, 0));
    }
    if top_k > 0 && top_k <= 64 {
        return Some((0.0, top_k as i32));
    }
    if min_p > 0.0 && min_p < 1.0 {
        let exact_strict = matches!(
            crate::nemochonk::config::NemoChonkSpeedProfile::from_opts(),
            crate::nemochonk::config::NemoChonkSpeedProfile::Exact
        );
        if !exact_strict || top_p <= 0.0 || top_p >= 1.0 - 1e-6 {
            let delta = (-temp * min_p.ln()).max(0.0) + 1e-4;
            return Some((delta, 0));
        }
    }
    None
}

/// Build `W4CertPlan` for pure greedy decode/verify (`m in 1..=32`, no masks, no logprobs).
pub fn build_w4cert_plan_greedy(
    sc: &NemoChonkScratch,
    m: usize,
    no_masks: bool,
    want_lp: bool,
) -> Option<W4CertPlan> {
    if !(1..=NC_MAX_VERIFY).contains(&m)
        || !no_masks
        || want_lp
        || sc.w4_cert.is_none()
        || crate::numerics::numerics_bitwise()
    {
        return None;
    }
    Some(W4CertPlan {
        row_deltas: vec![0.0; m],
        row_topks: vec![0; m],
        has_pen: false,
        lane_hist_ptrs: Vec::new(),
        lane_rep_pen: Vec::new(),
        lane_freq_pen: Vec::new(),
        lane_pres_pen: Vec::new(),
    })
}

/// Build `W4CertPlan` for `T >= 0` VP lanes (`M = 1..=32`, with or without standard penalties).
pub fn build_w4cert_plan_vp(
    sc: &NemoChonkScratch,
    lanes: &[crate::nemochonk::tp::TpVpLaneIn],
    m_tot: usize,
    no_masks: bool,
    want_lp: bool,
) -> Option<W4CertPlan> {
    if !(1..=NC_MAX_VERIFY).contains(&m_tot)
        || lanes.is_empty()
        || !no_masks
        || want_lp
        || sc.w4_cert.is_none()
        || crate::numerics::numerics_bitwise()
    {
        return None;
    }
    let mut row_deltas = vec![0.0f32; m_tot];
    let mut row_topks = vec![0i32; m_tot];
    let mut lane_hist_ptrs = Vec::with_capacity(lanes.len());
    let mut lane_rep_pen = Vec::with_capacity(lanes.len());
    let mut lane_freq_pen = Vec::with_capacity(lanes.len());
    let mut lane_pres_pen = Vec::with_capacity(lanes.len());
    let mut has_pen = false;
    for ln in lanes {
        let (delta, tk) = w4cert_lane_cut(
            ln.temp,
            ln.top_p,
            ln.min_p,
            ln.top_k,
            ln.rep_pen,
            ln.freq_pen,
            ln.pres_pen,
        )?;
        let r1 = (ln.r0 + ln.rlen).min(m_tot);
        for r in ln.r0..r1 {
            row_deltas[r] = delta;
            row_topks[r] = tk;
        }
        let hp = sc.pen_hist_ptr_opt(ln.slot_idx);
        let pen_on = hp != 0
            && ((ln.rep_pen > 0.0 && (ln.rep_pen - 1.0).abs() > 1e-6)
                || ln.freq_pen.abs() > 1e-6
                || ln.pres_pen.abs() > 1e-6);
        if pen_on {
            has_pen = true;
        }
        lane_hist_ptrs.push(hp);
        lane_rep_pen.push(if ln.rep_pen > 0.0 { ln.rep_pen } else { 1.0 });
        lane_freq_pen.push(ln.freq_pen);
        lane_pres_pen.push(ln.pres_pen);
    }
    Some(W4CertPlan {
        row_deltas,
        row_topks,
        has_pen,
        lane_hist_ptrs,
        lane_rep_pen,
        lane_freq_pen,
        lane_pres_pen,
    })
}

/// Build `W4CertPlan` for single-lane Tree-DFlash2 verify (`m in 1..=32`).
#[allow(clippy::too_many_arguments)]
pub fn build_w4cert_plan_tree(
    sc: &NemoChonkScratch,
    slot_idx: usize,
    m: usize,
    pure_greedy: bool,
    temp: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    rep_pen: f32,
    freq_pen: f32,
    pres_pen: f32,
    no_masks: bool,
    want_lp: bool,
) -> Option<W4CertPlan> {
    if pure_greedy {
        return build_w4cert_plan_greedy(sc, m, no_masks, want_lp);
    }
    if !(1..=NC_MAX_VERIFY).contains(&m)
        || !no_masks
        || want_lp
        || sc.w4_cert.is_none()
        || crate::numerics::numerics_bitwise()
    {
        return None;
    }
    let (delta, tk) = w4cert_lane_cut(temp, top_p, min_p, top_k, rep_pen, freq_pen, pres_pen)?;
    let hp = sc.pen_hist_ptr_opt(slot_idx);
    let has_pen = hp != 0
        && ((rep_pen > 0.0 && (rep_pen - 1.0).abs() > 1e-6)
            || freq_pen.abs() > 1e-6
            || pres_pen.abs() > 1e-6);
    Some(W4CertPlan {
        row_deltas: vec![delta; m],
        row_topks: vec![tk; m],
        has_pen,
        lane_hist_ptrs: vec![hp],
        lane_rep_pen: vec![if rep_pen > 0.0 { rep_pen } else { 1.0 }],
        lane_freq_pen: vec![freq_pen],
        lane_pres_pen: vec![pres_pen],
    })
}

/// Launch GPU `W4Cert` certified LM-head inside CUDA Graph or eager stream (`M = 1..=32`).
pub fn run_w4cert_lm_head(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    sc: &NemoChonkScratch,
    m_tot: usize,
    has_pen: bool,
    tree_anc_mask_ptr: u64,
) -> Result<()> {
    let w4c = sc
        .w4_cert
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("run_w4cert_lm_head called without sc.w4_cert"))?;
    let (hp, rt, rl, rp, fp, pp) = if has_pen {
        (
            dp(&sc.vp_hist_ptrs),
            dp(&sc.tok_ids),
            dp(&sc.batch_row_lane),
            dp(&sc.vp_rep_pens),
            dp(&sc.vp_freq_pens),
            dp(&sc.vp_pres_pens),
        )
    } else {
        (0, 0, 0, 0, 0, 0)
    };
    // W6Cert (`INT6-b32`) runs strict `rad_scale = 1.0` (0-ULP; median CS rad = 2.23 on Nano
    // dim=3072 and 2.12 on Flash dim=5632 -> 0% overflow). W4Cert (`NVFP4`) uses calibrated
    // `rad_scale = 0.18` (10.0σ / 1.70 logits on Nano; 13.5σ / 1.63 logits on Flash dim=5632
    // because Flash norm.weight RMS=1.447 < Nano 1.944 -> 0% overflow, 0.00000 KL vs MXFP8).
    let rad_scale = if w4c.is_w6 { 1.0f32 } else { 0.18f32 };
    k.w4cert_lm_head_f32(
        &model.output,
        dp(&w4c.w4_buf),
        dp(&w4c.gs_row),
        dp(&w4c.rho_seg),
        dp(&w4c.inv_d),
        w4c.is_w6,
        rad_scale,
        dp(&sc.h_final),
        dp(&sc.logits_f32),
        dp(&sc.w4c_x_seg),
        dp(&sc.topk_chunk_cands),
        dp(&sc.topk_ids),
        dp(&sc.topk_vals),
        dp(&sc.w4c_row_delta),
        dp(&sc.w4c_row_topk),
        dp(&sc.w4c_cut),
        dp(&sc.w4c_surv_ids),
        dp(&sc.w4c_surv_cnt),
        dp(&sc.w4c_surv_ovf),
        m_tot,
        model.shard.v0,
        crate::nemochonk::model::scratch::NC_W4C_CAP,
        hp,
        rt,
        rl,
        rp,
        fp,
        pp,
        if has_pen { tree_anc_mask_ptr } else { 0 },
    )
}

/// Whether `Bf12` Cauchy-Schwarz `0-ULP` greedy LM-head pruning (`ST-SAMP-002`) is eligible.
/// Must only trigger when `m <= 4`, `pure_greedy`, zero logit masks (schema/EOS), `!numerics_bitwise()`,
/// and `sc.cs_norms.is_some()` (built identically across Rank 0 and all workers).
#[inline]
pub fn cs_greedy_eligible(
    sc: &NemoChonkScratch,
    model: &NemoChonkModelDev,
    m: usize,
    pure_greedy: bool,
    no_masks: bool,
) -> bool {
    (1..=4).contains(&m)
        && pure_greedy
        && no_masks
        && sc.cs_norms.is_some()
        && !crate::numerics::numerics_bitwise()
        && matches!(model.output, crate::nemochonk::gpu::weights::NemoChonkDenseDev::Bf12 { .. })
}

#[allow(clippy::too_many_arguments)]
pub fn run_cs_greedy_argmax(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    sc: &NemoChonkScratch,
    m_tot: usize,
) -> Result<()> {
    let cs_norms = sc
        .cs_norms
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("run_cs_greedy_argmax called without cs_norms"))?;
    let crate::nemochonk::gpu::weights::NemoChonkDenseDev::Bf12 {
        buf,
        esc_off,
        esc_kv,
        e_base,
        ntiles,
        k: k_dim,
        n_valid,
    } = &model.output
    else {
        anyhow::bail!("run_cs_greedy_argmax requires Bf12 model.output");
    };
    let (out_ids, out_vals, ar_pack_dst) = if xport.world <= 1 {
        (dp(&sc.argmax_ids), dp(&sc.argmax_vals), 0u64)
    } else {
        let stride_f32 = (2 * m_tot).next_multiple_of(4);
        let ar_dst = dp(&sc.ar_f32) + (xport.rank * stride_f32 * 4) as u64;
        (0u64, 0u64, ar_dst)
    };
    k.bf12_cs_greedy_argmax(
        buf.device_ptr_u64(),
        dp(esc_off),
        dp(esc_kv),
        *e_base,
        dp(cs_norms),
        dp(&sc.h_final),
        dp(&sc.cs_seed_part),
        dp(&sc.cs_x_seg),
        dp(&sc.cs_best_u64),
        out_ids,
        out_vals,
        ar_pack_dst,
        m_tot,
        *k_dim,
        *n_valid,
        *ntiles,
        model.shard.v0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_tokens_with_taps(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tokens: &[i32],
    record_journal: bool,
    all_row_logits: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    slot_tag: usize,
    hook: Option<&mut ParityHook<'_>>,
    df2_taps: Option<Df2TapSpec<'_>>,
) -> Result<()> {
    forward_trunk_tokens_with_taps_ex(
        k,
        model,
        xport,
        state,
        sc,
        tokens,
        record_journal,
        all_row_logits,
        graphs,
        slot_tag,
        hook,
        df2_taps,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_tokens_with_taps_ex(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tokens: &[i32],
    record_journal: bool,
    all_row_logits: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    slot_tag: usize,
    hook: Option<&mut ParityHook<'_>>,
    df2_taps: Option<Df2TapSpec<'_>>,
    cs_argmax: bool,
) -> Result<()> {
    forward_trunk_tokens_with_taps_w4c(
        k,
        model,
        xport,
        state,
        sc,
        tokens,
        record_journal,
        all_row_logits,
        graphs,
        slot_tag,
        hook,
        df2_taps,
        cs_argmax,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_tokens_with_taps_w4c(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tokens: &[i32],
    record_journal: bool,
    all_row_logits: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    slot_tag: usize,
    hook: Option<&mut ParityHook<'_>>,
    df2_taps: Option<Df2TapSpec<'_>>,
    cs_argmax: bool,
    w4_cert: Option<&W4CertPlan>,
) -> Result<()> {
    forward_trunk_tokens_with_taps_inner_ex(
        k,
        model,
        xport,
        state,
        sc,
        tokens,
        record_journal,
        all_row_logits,
        graphs,
        slot_tag,
        hook,
        df2_taps,
        false,
        cs_argmax,
        w4_cert,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_trunk_tokens_with_taps_inner(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tokens: &[i32],
    record_journal: bool,
    all_row_logits: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    slot_tag: usize,
    hook: Option<&mut ParityHook<'_>>,
    df2_taps: Option<Df2TapSpec<'_>>,
    immediate_capture: bool,
) -> Result<()> {
    forward_trunk_tokens_with_taps_inner_ex(
        k,
        model,
        xport,
        state,
        sc,
        tokens,
        record_journal,
        all_row_logits,
        graphs,
        slot_tag,
        hook,
        df2_taps,
        immediate_capture,
        false,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_trunk_tokens_with_taps_inner_ex(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tokens: &[i32],
    record_journal: bool,
    all_row_logits: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    slot_tag: usize,
    mut hook: Option<&mut ParityHook<'_>>,
    df2_taps: Option<Df2TapSpec<'_>>,
    immediate_capture: bool,
    cs_argmax: bool,
    w4_cert: Option<&W4CertPlan>,
) -> Result<()> {
    ensure!(!tokens.is_empty(), "empty tokens in forward_trunk_tokens");
    let dim = model.cfg.dim;
    let tap_mode_id: u8 = df2_taps.map_or(0, |ts| ts.kind as u8);

    if hook.is_none()
        && tokens.len() <= NC_MAX_VERIFY
        && (graphs.is_some() || cs_argmax || w4_cert.is_some())
        && (tokens.len() == 1 || all_row_logits)
    {
        let m = tokens.len();
        let lane = BatchedLaneDesc {
            slot_idx: 0,
            row_start: 0,
            row_len: m,
        };
        return forward_trunk_batched_lanes_with_taps_w4c(
            k,
            model,
            xport,
            std::slice::from_mut(state),
            sc,
            &[lane],
            tokens,
            record_journal,
            graphs,
            df2_taps,
            cs_argmax,
            w4_cert,
        );
    }

    // Fast CUDA-Graph path for decode/verify (`m <= NC_MAX_VERIFY`, no parity hook)
    if hook.is_none() && tokens.len() <= NC_MAX_VERIFY {
        let m = tokens.len();
        let start_pos = state.seq_len;
        let logits_rows = if all_row_logits { m } else { 1 };
        let logits_off = m - logits_rows;
        {
            let mut ring = k.dma_ring().lock();
            let mut up = ring.begin_upload_raw(k.stream());
            up.push_slice(dp(&sc.tok_ids), tokens)?;
            up.push_slice(dp(&sc.d_pos), &[start_pos as i32])?;
            up.commit()?;
        }

        if let Some(gc) = graphs {
            use cudarc::driver::sys;
            let use_sparse = start_pos + m > model.cfg.dsa.topk;
            let idx_prune = use_sparse && start_pos + m >= DSA_IDX_PRUNE_MIN_SEQ;
            let key = NcGraphKey::Single {
                m,
                slot_tag,
                record_journal,
                logits_rows,
                use_sparse_idx: use_sparse,
                idx_prune,
                mtp_mode: 0,
                df2_taps: tap_mode_id,
            };
            let pos_ptr = sc.d_pos_ptr();
            if let Some((exec, _)) = gc.get_for_replay(&key) {
                let r = unsafe { sys::cuGraphLaunch(exec, k.stream()) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "nemochonk cuGraphLaunch: {r:?}");
                state.seq_len += m;
                if let Some(fr) = state.frontier.as_mut() {
                    fr.advance(start_pos, m);
                }
                if !record_journal {
                    state.frontier_after_commit(&k.dev, k)?;
                }
                return Ok(());
            }
            let _ = immediate_capture;
            capture_and_launch_graph(k, gc, key, || {
                k.embed_gather_bf16(
                    model.tok_embeddings.device_ptr_u64(),
                    dp(&sc.tok_ids),
                    dp(&sc.r_wide),
                    m,
                    dim,
                    model.cfg.vocab_size,
                    3,
                )?;
                forward_trunk_core(
                    k,
                    model,
                    xport,
                    state,
                    sc,
                    m,
                    start_pos,
                    pos_ptr,
                    record_journal,
                    use_sparse,
                    idx_prune,
                    logits_off,
                    logits_rows,
                    None,
                    df2_taps,
                )
            })?;
            state.seq_len += m;
            if let Some(fr) = state.frontier.as_mut() {
                fr.advance(start_pos, m);
            }
            if !record_journal {
                state.frontier_after_commit(&k.dev, k)?;
            }
            return Ok(());
        }

        k.embed_gather_bf16(
            model.tok_embeddings.device_ptr_u64(),
            dp(&sc.tok_ids),
            dp(&sc.r_wide),
            m,
            dim,
            model.cfg.vocab_size,
            3,
        )?;
        forward_trunk_core(
            k,
            model,
            xport,
            state,
            sc,
            m,
            start_pos,
            0,
            record_journal,
            false,
            false,
            logits_off,
            logits_rows,
            None,
            df2_taps,
        )?;
        state.seq_len += m;
        if let Some(fr) = state.frontier.as_mut() {
            fr.advance(start_pos, m);
        }
        if !record_journal {
            state.frontier_after_commit(&k.dev, k)?;
        }
        return Ok(());
    }

    // Chunked prefill (or parity-hooked forward)
    let mut off = 0usize;
    while off < tokens.len() {
        let m = (tokens.len() - off).min(sc.max_m);
        let is_last = off + m == tokens.len();
        let logits_rows = if is_last {
            if all_row_logits && m <= NC_MAX_VERIFY {
                m
            } else {
                1
            }
        } else {
            0
        };
        let logits_off = m.saturating_sub(logits_rows);
        let chunk_toks = &tokens[off..off + m];
        k.ptx.htod_async(chunk_toks, dp(&sc.tok_ids))?;
        k.embed_gather_bf16(
            model.tok_embeddings.device_ptr_u64(),
            dp(&sc.tok_ids),
            dp(&sc.r_wide),
            m,
            dim,
            model.cfg.vocab_size,
            3,
        )?;
        let c_start = state.seq_len;
        forward_trunk_core(
            k,
            model,
            xport,
            state,
            sc,
            m,
            c_start,
            0,
            record_journal && is_last,
            false,
            false,
            logits_off,
            logits_rows,
            hook.as_deref_mut(),
            df2_taps,
        )?;
        state.record_page_sigs(c_start, chunk_toks);
        state.seq_len += m;
        if let Some(fr) = state.frontier.as_mut() {
            fr.advance(c_start, m);
        }
        if !(record_journal && is_last) {
            state.frontier_after_commit(&k.dev, k)?;
        }
        off += m;
    }
    Ok(())
}

/// Async GPU-to-GPU copy of trunk `sc.h_final[row_idx]` (`[D]` BF16, 6 KB) into
/// `state.slot_h_final` so MTP depth-0 stays 100% on GPU with zero host sync!
pub fn save_h_final_row_to_slot(
    k: &NemoChonkKernels,
    state: &NemoChonkState,
    sc: &NemoChonkScratch,
    row_idx: usize,
) -> Result<()> {
    let dim = sc.dim;
    let src = dp(&sc.h_final) + (row_idx * dim * 2) as u64;
    k.ptx.dtod_async(dp(&state.slot_h_final), src, dim * 2)?;
    if let Some(ref hf) = sc.mtp_h_fused {
        let msrc = dp(hf) + (row_idx * dim * 2) as u64;
        k.ptx.dtod_async(dp(&state.slot_h_mtp), msrc, dim * 2)?;
    }
    Ok(())
}

/// Copy only the 3-tap fused MTP hidden row into `state.slot_h_mtp` when `slot_h_final` was
/// already copied inside a fused GPU verify kernel (`save_h_done == true`). Zero-op without 3-tap.
#[inline]
pub fn save_h_mtp_row_to_slot(
    k: &NemoChonkKernels,
    state: &NemoChonkState,
    sc: &NemoChonkScratch,
    row_idx: usize,
) -> Result<()> {
    if let Some(ref hf) = sc.mtp_h_fused {
        let dim = sc.dim;
        let msrc = dp(hf) + (row_idx * dim * 2) as u64;
        k.ptx.dtod_async(dp(&state.slot_h_mtp), msrc, dim * 2)?;
    }
    Ok(())
}

/// Core 1-layer MoE `MTP` forward over `m` tokens already uploaded to `sc.tok_ids`.
#[allow(clippy::too_many_arguments)]
fn forward_mtp_core(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &NemoChonkState,
    sc: &mut NemoChonkScratch,
    m: usize,
    start_pos: usize,
    pos_ptr: u64,
    use_sparse_idx: bool,
    h_in_ptr: u64,
    compute_last_logits: bool,
    use_two_stage_head: bool,
) -> Result<()> {
    let mtp = model
        .mtp
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("MTP weights not loaded"))?;
    let mtp_cfg = model
        .cfg
        .mtp
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("MTP config absent"))?;
    let mtp_cache = state
        .mtp_cache
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("MTP KV cache not allocated"))?;

    ensure!(m > 0 && m <= sc.max_m, "invalid MTP m={m}");
    let dim = model.cfg.dim;
    let d_lat = model.cfg.moe.expert_latent_dim;
    let eps = model.cfg.norm_eps;
    let clamp_c = model.cfg.clamped_relu2_scale;
    let tp_dist = xport.world > 1;

    // 1. Gather shifted token embeddings -> `sc.u_attn [m, D]` (single stream)
    k.embed_gather_bf16(
        model.tok_embeddings.device_ptr_u64(),
        dp(&sc.tok_ids),
        dp(&sc.u_attn),
        m,
        dim,
        model.cfg.vocab_size,
        1,
    )?;

    // 2. Concat `[RMSNorm(e; mtp_norm_e), RMSNorm(h; mtp_norm_h)]` -> `mtp_linear` -> `sc.mtp_x [m, D]`
    k.mtp_concat_norm_bf16(
        dp(&sc.u_attn),
        h_in_ptr,
        dp(&mtp.norm_e),
        dp(&mtp.norm_h),
        dp(&sc.mtp_concat),
        m,
        dim,
        eps,
    )?;
    k.dense_gemm(&mtp.linear, dp(&sc.mtp_concat), dp(&sc.mtp_x), m, 2 * dim)?;

    // 3. Attention norm + DSA (exact BF16 KV `kv_mode = 1`!)
    //    Bit-exact KV-only refresh when `!compute_last_logits`: write K/V (+ optional indexer K/bounds)
    //    into `mtp_cache` and skip MQA attention, `wo`, TP AllReduce, and MoE FFN!
    k.rmsnorm_bf16(dp(&sc.mtp_x), dp(&mtp.attention_norm), dp(&sc.x_attn), m, dim, eps)?;
    if !compute_last_logits {
        let dsa_hn = model.shard.dsa_hn;
        let qkv_stride = (dsa_hn + 2) * 256;
        k.dense_gemm(&mtp.dsa.w_qkv, dp(&sc.x_attn), dp(&sc.dsa_qkv), m, dim)?;
        let q_ptr = dp(&sc.dsa_qkv);
        let k_ptr = q_ptr + (dsa_hn * 256 * 2) as u64;
        let v_ptr = k_ptr + (256 * 2) as u64;
        let k_idx_ptr = if let Some(ref idx_w) = mtp.dsa.indexer {
            k.dense_gemm(&idx_w.wk, dp(&sc.x_attn), dp(&sc.dsa_idx_k_raw), m, dim)?;
            k.layernorm_bf16(
                dp(&sc.dsa_idx_k_raw),
                dp(&idx_w.k_norm_w),
                dp(&idx_w.k_norm_b),
                dp(&sc.dsa_idx_k_norm),
                m,
                128,
                mtp_cfg.dsa.norm_eps,
            )?;
            dp(&sc.dsa_idx_k_norm)
        } else {
            0u64
        };
        k.dsa_kv_write(
            k_ptr,
            v_ptr,
            k_idx_ptr,
            mtp_cache.kv_ptr(),
            mtp_cache.idx_k_ptr(),
            pos_ptr,
            m,
            start_pos,
            1, // exact BF16 KV for MTP
            qkv_stride,
            qkv_stride,
        )?;
        let pb_ptr = mtp_cache.idx_pb_ptr();
        if mtp.dsa.indexer.is_some() && pb_ptr != 0 {
            if pos_ptr != 0 {
                k.dsa_page_bounds_build_dyn(mtp_cache.idx_k_ptr(), pb_ptr, pos_ptr, m, sc.idx_max_pages)?;
            } else {
                let first_p = start_pos / DSA_PAGE_SIZE;
                let end_p = (start_pos + m) / DSA_PAGE_SIZE;
                if end_p > first_p {
                    k.dsa_page_bounds_build_range(
                        mtp_cache.idx_k_ptr(),
                        pb_ptr,
                        first_p,
                        end_p - first_p,
                        sc.idx_max_pages,
                    )?;
                }
            }
        }
        return Ok(());
    }

    let bf16_wire = tp_dist && xport.supports_bf16_native();
    let (u_attn_ptr, u_attn_f32) = if tp_dist && !bf16_wire {
        (dp(&sc.ar_f32), true)
    } else {
        (dp(&sc.u_attn), false)
    };
    run_dsa_mixer(
        k,
        model,
        &mtp.dsa,
        mtp_cache,
        1, // exact BF16 KV for MTP
        mtp_cfg.dsa.n_heads,
        mtp_cfg.dsa.topk,
        mtp_cfg.dsa.norm_eps,
        dp(&sc.x_attn),
        u_attn_ptr,
        u_attn_f32,
        sc,
        m,
        start_pos,
        pos_ptr,
        use_sparse_idx,
        pos_ptr != 0 && use_sparse_idx && start_pos + m >= DSA_IDX_PRUNE_MIN_SEQ,
    )?;

    run_mtp_ffn_tail(
        k,
        model,
        xport,
        mtp,
        mtp_cfg,
        sc,
        m,
        false,
        dp(&sc.u_attn),
        dp(&sc.mtp_h),
        None,
    )?;

    if compute_last_logits {
        let last_h = dp(&sc.mtp_h) + ((m - 1) * dim * 2) as u64;
        if use_two_stage_head {
            if let Some(ref dh) = model.draft_head {
                k.draft_head_f32(dh, last_h, dp(&sc.logits_f32), 1)?;
                let _ = launch_mtp_draft_shortlist_and_rerank(
                    k,
                    model,
                    dh,
                    last_h,
                    dp(&sc.logits_f32),
                    dp(&sc.draft_cand_ids),
                    dp(&sc.draft_cand_vals),
                    dp(&sc.oov_rows),
                    1,
                )?;
                return Ok(());
            }
        }
        k.lm_head_f32(&model.output, last_h, dp(&sc.logits_f32), 1)?;
    }
    Ok(())
}

#[inline]
pub(crate) fn mtp_rerank_count(model: &NemoChonkModelDev) -> usize {
    match model.draft_head {
        Some(ref dh) => {
            let n_base = (if dh.is_lloyd2 { 512usize } else { 256usize }).min(dh.n_valid);
            if dh.local_out_rows.is_some() || dh.fr_global_mask.is_some() {
                n_base + 64
            } else {
                n_base
            }
        }
        None => model.shard.vn,
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_mtp_draft_shortlist_and_rerank(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    dh: &crate::nemochonk::gpu::weights::NemoChonkDraftHeadDev,
    h_ptr: u64,
    logits_ptr: u64,
    cand_ids_ptr: u64,
    cand_vals_ptr: u64,
    oov_rows_ptr: u64,
    m: usize,
) -> Result<usize> {
    let has_fr = dh.local_out_rows.is_some() || dh.fr_global_mask.is_some();
    let n_base = (if dh.is_lloyd2 { 512usize } else { 256usize }).min(dh.n_valid);
    let n_rerank = if has_fr { n_base + 64 } else { n_base };
    let vn = model.shard.vn;

    if dh.ntiles > 0 && dh.n_valid > 0 {
        if has_fr {
            k.topk256_shortlist_strided_batch_f32(logits_ptr, cand_ids_ptr, dh.n_valid, n_base, n_rerank, m)?;
        } else {
            k.topk256_shortlist_batch_f32(logits_ptr, cand_ids_ptr, dh.n_valid, n_base, m)?;
        }
    }
    if has_fr {
        k.fr_map_inject_oov(
            cand_ids_ptr,
            dh.local_out_rows.as_ref().map_or(0, dp),
            oov_rows_ptr,
            m,
            n_base,
            n_rerank,
            dh.n_valid,
            1,
            vn,
        )?;
    }
    crate::metrics::draft_vocab_step();
    if m == 1 {
        k.rerank_shortlist_f32(&model.output, h_ptr, cand_ids_ptr, cand_vals_ptr, n_rerank)?;
    } else {
        k.rerank_shortlist_batch_f32(&model.output, h_ptr, cand_ids_ptr, cand_vals_ptr, n_rerank, m)?;
    }
    Ok(n_rerank)
}

/// Execute 1 step (or prefill chunk) of bundled 1-layer MoE `MTP` (`mtp_layers.0`), consuming:
///   - `tok_ids_shifted`: `[m]` shifted next-token IDs
///   - `h_in_ptr`: `[m, D]` BF16 post-`norm` trunk (or previous MTP depth) hidden states
/// Writes output normalized hidden states to `sc.mtp_h [m, D]`, updates `state.mtp_seq_len`,
/// and projects full exact FP32 logits into `sc.logits_f32 [1, vn]` when `compute_last_logits`.
#[allow(clippy::too_many_arguments)]
pub fn forward_mtp_step(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tok_ids_shifted: &[i32],
    h_in_ptr: u64,
    compute_last_logits: bool,
) -> Result<()> {
    let m = tok_ids_shifted.len();
    let start_pos = state.mtp_seq_len;
    let eff_h_ptr = if let Some(ref hf) = sc.mtp_h_fused {
        let h_base = dp(&sc.h_final);
        let h_end = h_base + (cudarc::driver::DeviceSlice::len(&sc.h_final) * 2) as u64;
        if h_in_ptr >= h_base && h_in_ptr < h_end {
            dp(hf) + (h_in_ptr - h_base)
        } else if h_in_ptr == dp(&state.slot_h_final) {
            dp(&state.slot_h_mtp)
        } else {
            h_in_ptr
        }
    } else {
        h_in_ptr
    };
    k.ptx.htod_async(tok_ids_shifted, dp(&sc.tok_ids))?;
    forward_mtp_core(k, model, xport, state, sc, m, start_pos, 0, false, eff_h_ptr, compute_last_logits, false)?;
    state.mtp_seq_len += m;
    Ok(())
}

/// CUDA-Graphed single-token MTP step (`m == 1`, zero recapture via `sc.d_mtp_pos`).
/// Uses `ST-SAMP-014` Two-Stage NVFP4 Draft Head + exact `bf12` Top-256 re-rank inside the graph
/// when `compute_last_logits && model.draft_head.is_some()` (call `draft_sample_from_rerank` after!).
/// `mtp_mode`: `1` = read `sc.mtp_h`, `2` = read `state.slot_h_final` (or `slot_h_mtp` when 3-tap is active).
#[allow(clippy::too_many_arguments)]
pub fn forward_mtp_step_graphed(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tok_id_shifted: i32,
    mtp_mode: u8,
    compute_last_logits: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    slot_tag: usize,
) -> Result<()> {
    let h_in_ptr = if mtp_mode == 2 {
        if model.has_mtp_3tap() {
            dp(&state.slot_h_mtp)
        } else {
            dp(&state.slot_h_final)
        }
    } else {
        dp(&sc.mtp_h)
    };
    let start_pos = state.mtp_seq_len;
    let use_two_stage = compute_last_logits && model.draft_head.is_some();
    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.tok_ids), &[tok_id_shifted])?;
        up.push_slice(dp(&sc.d_mtp_pos), &[start_pos as i32])?;
        up.commit()?;
    }

    if let Some(gc) = graphs {
        use cudarc::driver::sys;
        let mtp_topk = model.cfg.mtp.as_ref().map_or(model.cfg.dsa.topk, |mc| mc.dsa.topk);
        let use_sparse = start_pos + 1 > mtp_topk;
        let idx_prune = use_sparse && start_pos + 1 >= DSA_IDX_PRUNE_MIN_SEQ;
        let key = NcGraphKey::Single {
            m: 1,
            slot_tag,
            record_journal: false,
            logits_rows: if compute_last_logits { 1 } else { 0 },
            use_sparse_idx: use_sparse,
            idx_prune,
            mtp_mode,
            df2_taps: 0,
        };
        if let Some((exec, _)) = gc.get_for_replay(&key) {
            let r = unsafe { sys::cuGraphLaunch(exec, k.stream()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "nemochonk mtp cuGraphLaunch: {r:?}");
            state.mtp_seq_len += 1;
            return Ok(());
        }
        let pos_ptr = dp(&sc.d_mtp_pos);
        capture_and_launch_graph(k, gc, key, || {
            forward_mtp_core(
                k,
                model,
                xport,
                state,
                sc,
                1,
                start_pos,
                pos_ptr,
                use_sparse,
                h_in_ptr,
                compute_last_logits,
                use_two_stage,
            )
        })?;
        state.mtp_seq_len += 1;
        return Ok(());
    }

    forward_mtp_core(
        k,
        model,
        xport,
        state,
        sc,
        1,
        start_pos,
        0,
        false,
        h_in_ptr,
        compute_last_logits,
        use_two_stage,
    )?;
    state.mtp_seq_len += 1;
    Ok(())
}

/// Single-launch 0-ULP commit/rollback of ALL GDP recurrent & conv1d states + KV seq_len for one lane
/// (`log_row_start` in `0..NC_MAX_VERIFY`) from Read-Only speculative verify.
pub fn rollback_after_verify_slice(
    k: &NemoChonkKernels,
    state: &mut NemoChonkState,
    sc: &NemoChonkScratch,
    _base_lane: usize,
    log_row_start: usize,
    pre_pos: usize,
    n_accept: usize,
) -> Result<()> {
    ensure!(
        n_accept >= 1 && log_row_start + n_accept <= NC_MAX_VERIFY,
        "invalid rollback slice start={log_row_start} n_accept={n_accept}"
    );
    let ng = state.num_gdp;
    let hn = state.gdp_hn;
    if ng > 0 {
        k.gdp_rollback_state_all(
            dp(&state.gdp_states),
            dp(&sc.gdp_log_alpha),
            dp(&sc.gdp_log_sk),
            dp(&sc.gdp_log_delta),
            ng,
            hn,
            n_accept,
            log_row_start,
        )?;
        let snap_step = log_row_start + n_accept - 1;
        k.gdp_rollback_conv_all(
            dp(&state.gdp_conv_q),
            dp(&state.gdp_conv_k),
            dp(&state.gdp_conv_v),
            dp(&sc.gdp_snap_conv_q),
            dp(&sc.gdp_snap_conv_k),
            dp(&sc.gdp_snap_conv_v),
            ng,
            hn,
            snap_step,
        )?;
    }
    state.seq_len = pre_pos + n_accept;
    state.page_sigs.truncate(state.seq_len / DSA_PAGE_SIZE);
    state.frontier_clamp(state.seq_len);
    Ok(())
}

/// Batched single-step (`1 + 1` launches) commit across up to `32` speculative verify lanes:
/// replays accepted `[0..n_keep)` rank-3 journal transitions onto live GDP states + commits conv1d
/// snapshots, and sets `slots[sidx].seq_len = pre_pos + n_keep`.
pub fn commit_after_verify_batched(
    k: &NemoChonkKernels,
    slots: &mut [NemoChonkState],
    sc: &NemoChonkScratch,
    items: &[(usize, usize, usize, usize)], // (slot_idx, log_row_start, pre_pos, n_keep)
) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let batch_b = items.len();
    ensure!(
        batch_b <= NC_MAX_SPEC_LANES,
        "batched commit B={batch_b} > {NC_MAX_SPEC_LANES}"
    );
    let ng = sc.num_gdp;
    let hn = sc.gdp_hn;
    let mut row_starts = Vec::with_capacity(batch_b);
    let mut row_accepts = Vec::with_capacity(batch_b);
    for &(sidx, r0, pre_pos, n_keep) in items {
        ensure!(
            n_keep >= 1 && r0 + n_keep <= NC_MAX_VERIFY,
            "invalid batched commit slot={sidx} r0={r0} n_keep={n_keep}"
        );
        row_starts.push(r0 as i32);
        row_accepts.push(n_keep as i32);
        slots[sidx].seq_len = pre_pos + n_keep;
        slots[sidx].page_sigs.truncate(slots[sidx].seq_len / DSA_PAGE_SIZE);
        slots[sidx].frontier_clamp(slots[sidx].seq_len);
    }
    if ng > 0 {
        let mut gdp_s = Vec::with_capacity(ng * NC_MAX_VERIFY);
        let mut gdp_cq = Vec::with_capacity(ng * NC_MAX_VERIFY);
        let mut gdp_ck = Vec::with_capacity(ng * NC_MAX_VERIFY);
        let mut gdp_cv = Vec::with_capacity(ng * NC_MAX_VERIFY);
        for gi in 0..ng {
            for b in 0..NC_MAX_VERIFY {
                if b < batch_b {
                    let st = &slots[items[b].0];
                    gdp_s.push(st.gdp_state_ptr(gi));
                    gdp_cq.push(st.gdp_conv_q_ptr(gi));
                    gdp_ck.push(st.gdp_conv_k_ptr(gi));
                    gdp_cv.push(st.gdp_conv_v_ptr(gi));
                } else {
                    gdp_s.push(0);
                    gdp_cq.push(0);
                    gdp_ck.push(0);
                    gdp_cv.push(0);
                }
            }
        }
        {
            let mut ring = k.dma_ring().lock();
            let mut up = ring.begin_upload_raw(k.stream());
            up.push_slice(dp(&sc.batch_row_starts), &row_starts)?;
            up.push_slice(dp(&sc.batch_row_accept), &row_accepts)?;
            up.push_slice(dp(&sc.batch_gdp_state_ptrs), &gdp_s)?;
            up.push_slice(dp(&sc.batch_gdp_cq_ptrs), &gdp_cq)?;
            up.push_slice(dp(&sc.batch_gdp_ck_ptrs), &gdp_ck)?;
            up.push_slice(dp(&sc.batch_gdp_cv_ptrs), &gdp_cv)?;
            up.commit()?;
        }
        k.gdp_commit_journal_batched(
            dp(&sc.batch_gdp_state_ptrs),
            dp(&sc.gdp_log_alpha),
            dp(&sc.gdp_log_sk),
            dp(&sc.gdp_log_delta),
            dp(&sc.batch_row_starts),
            dp(&sc.batch_row_accept),
            batch_b,
            ng,
            hn,
        )?;
        k.gdp_commit_conv_batched(
            dp(&sc.batch_gdp_cq_ptrs),
            dp(&sc.batch_gdp_ck_ptrs),
            dp(&sc.batch_gdp_cv_ptrs),
            dp(&sc.gdp_snap_conv_q),
            dp(&sc.gdp_snap_conv_k),
            dp(&sc.gdp_snap_conv_v),
            dp(&sc.batch_row_starts),
            dp(&sc.batch_row_accept),
            batch_b,
            ng,
            hn,
        )?;
    }
    Ok(())
}

/// Single-launch 0-ULP rollback of ALL GDP recurrent & conv1d states + KV seq_len after
/// speculative verify accepts `n_accept` out of `m` tokens (`1 <= n_accept < m`).
pub fn rollback_after_verify(
    k: &NemoChonkKernels,
    state: &mut NemoChonkState,
    sc: &NemoChonkScratch,
    pre_pos: usize,
    n_accept: usize,
) -> Result<()> {
    rollback_after_verify_slice(k, state, sc, 0, 0, pre_pos, n_accept)
}

/// Commit/rollback GDP recurrent+conv states AND compact non-primary DSA KV + Indexer-K slots
/// along an accepted `Tree-DFlash2` path (`path_nodes[0] == 0`, strictly ascending).
pub fn rollback_tree_after_verify(
    k: &NemoChonkKernels,
    state: &mut NemoChonkState,
    sc: &NemoChonkScratch,
    pre_pos: usize,
    path_nodes: &[usize],
) -> Result<()> {
    let n_accept = path_nodes.len();
    ensure!(n_accept >= 1 && n_accept <= NC_MAX_SPEC_LANES && path_nodes[0] == 0, "invalid tree path {path_nodes:?}");
    let ng = state.num_gdp;
    let hn = state.gdp_hn;
    let nd = state.dsa_layers.len();
    let need_dsa_compact = n_accept > 1 && path_nodes.iter().enumerate().any(|(i, &p)| p != i);
    if ng > 0 || need_dsa_compact {
        let path_i32: Vec<i32> = path_nodes.iter().map(|&p| p as i32).collect();
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.tree_path_nodes), &path_i32)?;
        let kv_ptrs_opt = if need_dsa_compact && nd > 0 {
            let kv_ptrs: Vec<u64> = state.dsa_layers.iter().map(|l| l.kv_ptr()).collect();
            let idx_ptrs: Vec<u64> = state.dsa_layers.iter().map(|l| l.idx_k_ptr()).collect();
            up.push_slice(dp(&sc.tree_dsa_kv_ptrs), &kv_ptrs)?;
            up.push_slice(dp(&sc.tree_dsa_idx_ptrs), &idx_ptrs)?;
            Some(state.dsa_layers[0].kv_stride)
        } else {
            None
        };
        up.commit()?;
        drop(ring);

        if ng > 0 {
            k.gdp_rollback_tree_all(
                dp(&state.gdp_states),
                dp(&sc.gdp_log_alpha),
                dp(&sc.gdp_log_sk),
                dp(&sc.gdp_log_delta),
                dp(&sc.tree_path_nodes),
                ng,
                hn,
                n_accept,
            )?;
            let snap_step = path_nodes[n_accept - 1];
            k.gdp_rollback_conv_all(
                dp(&state.gdp_conv_q),
                dp(&state.gdp_conv_k),
                dp(&state.gdp_conv_v),
                dp(&sc.gdp_snap_conv_q),
                dp(&sc.gdp_snap_conv_k),
                dp(&sc.gdp_snap_conv_v),
                ng,
                hn,
                snap_step,
            )?;
        }
        if let Some(kv_stride) = kv_ptrs_opt {
            if state.helix_on() {
                let tree_stage = dp(sc.helix_tree_kv.as_ref().expect("helix_tree_kv missing"));
                k.dsa_compact_tree_helix(
                    dp(&sc.tree_dsa_kv_ptrs),
                    dp(&sc.tree_dsa_idx_ptrs),
                    tree_stage,
                    sc.helix_tree_layer_stride,
                    dp(&sc.tree_path_nodes),
                    pre_pos,
                    n_accept,
                    kv_stride,
                    nd,
                    state.rank,
                    state.helix_world,
                )?;
            } else {
                k.dsa_compact_tree_all(
                    dp(&sc.tree_dsa_kv_ptrs),
                    dp(&sc.tree_dsa_idx_ptrs),
                    dp(&sc.tree_path_nodes),
                    pre_pos,
                    n_accept,
                    kv_stride,
                    nd,
                )?;
                let old_p = pre_pos / DSA_PAGE_SIZE;
                let new_p = (pre_pos + n_accept) / DSA_PAGE_SIZE;
                if new_p > old_p {
                    for lc in &state.dsa_layers {
                        let pb_ptr = lc.idx_pb_ptr();
                        if pb_ptr != 0 {
                            k.dsa_page_bounds_build_range(
                                lc.idx_k_ptr(),
                                pb_ptr,
                                old_p,
                                new_p - old_p,
                                sc.idx_max_pages,
                            )?;
                        }
                    }
                }
            }
        }
    }
    state.seq_len = pre_pos + n_accept;
    state.page_sigs.truncate(state.seq_len / DSA_PAGE_SIZE);
    state.frontier_clamp(state.seq_len);
    Ok(())
}

/// Speculative Tree-DFlash2 trunk verification over `m <= NC_MAX_VERIFY` nodes in topological
/// BFS order (`parents[0] = -1`, `0 <= parents[t] < t`). Uses persistent slot-agnostic CUDA Graphs
/// (`NcGraphKey::SingleTree`) keyed by `(m, slot_tag, use_sparse_idx, logits_rows, df2_taps)`.
#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_tree_with_taps(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tokens: &[i32],
    parents: &[i32],
    anc_masks: &[u32],
    save_mask: u32,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    slot_tag: usize,
    df2_taps: Option<Df2TapSpec<'_>>,
) -> Result<()> {
    forward_trunk_tree_with_taps_w4c(
        k, model, xport, state, sc, tokens, parents, anc_masks, save_mask, graphs, slot_tag,
        df2_taps, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_tree_with_taps_w4c(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tokens: &[i32],
    parents: &[i32],
    anc_masks: &[u32],
    save_mask: u32,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    slot_tag: usize,
    df2_taps: Option<Df2TapSpec<'_>>,
    w4_cert: Option<&W4CertPlan>,
) -> Result<()> {
    let m = tokens.len();
    ensure!(
        m >= 1 && m <= NC_MAX_SPEC_LANES && parents.len() == m && anc_masks.len() == m,
        "invalid forward_trunk_tree_with_taps m={m}"
    );
    let dim = model.cfg.dim;
    let tap_mode_id: u8 = df2_taps.map_or(0, |ts| ts.kind as u8);
    let w4c_mode: u8 = w4_cert.map_or(0, |p| if p.has_pen { 2 } else { 1 });
    let start_pos = state.seq_len;
    let use_sparse = start_pos + m > model.cfg.dsa.topk;
    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.tok_ids), tokens)?;
        up.push_slice(dp(&sc.d_pos), &[start_pos as i32])?;
        up.push_slice(dp(&sc.tree_parents), parents)?;
        up.push_slice(dp(&sc.tree_anc_masks), anc_masks)?;
        up.push_slice(dp(&sc.tree_save_mask), &[save_mask])?;
        if let Some(w4c) = w4_cert {
            up.push_slice(dp(&sc.w4c_row_delta), &w4c.row_deltas[..m])?;
            up.push_slice(dp(&sc.w4c_row_topk), &w4c.row_topks[..m])?;
            if w4c.has_pen {
                let zeros = [0i32; NC_MAX_SPEC_LANES];
                up.push_slice(dp(&sc.batch_row_lane), &zeros[..m])?;
                up.push_slice(dp(&sc.vp_hist_ptrs), &w4c.lane_hist_ptrs[..1])?;
                up.push_slice(dp(&sc.vp_rep_pens), &w4c.lane_rep_pen[..1])?;
                up.push_slice(dp(&sc.vp_freq_pens), &w4c.lane_freq_pen[..1])?;
                up.push_slice(dp(&sc.vp_pres_pens), &w4c.lane_pres_pen[..1])?;
            }
        }
        up.commit()?;
    }

    let core_logits_rows = if w4_cert.is_some() { 0 } else { m };
    if let Some(gc) = graphs {
        use cudarc::driver::sys;
        let key = NcGraphKey::SingleTree {
            m,
            slot_tag,
            use_sparse_idx: use_sparse,
            logits_rows: m,
            df2_taps: tap_mode_id,
            w4_cert: w4c_mode,
        };
        let pos_ptr = sc.d_pos_ptr();
        if let Some((exec, _)) = gc.get_for_replay(&key) {
            let r = unsafe { sys::cuGraphLaunch(exec, k.stream()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "nemochonk tree cuGraphLaunch: {r:?}");
            state.seq_len += m;
            return Ok(());
        }
        capture_and_launch_graph(k, gc, key, || {
            k.embed_gather_bf16(
                model.tok_embeddings.device_ptr_u64(),
                dp(&sc.tok_ids),
                dp(&sc.r_wide),
                m,
                dim,
                model.cfg.vocab_size,
                3,
            )?;
            forward_trunk_core_opt_tree(
                k,
                model,
                xport,
                state,
                sc,
                m,
                start_pos,
                pos_ptr,
                true,
                use_sparse,
                false,
                0,
                core_logits_rows,
                None,
                df2_taps,
                true,
            )?;
            if let Some(w4c) = w4_cert {
                run_w4cert_lm_head(k, model, sc, m, w4c.has_pen, dp(&sc.tree_anc_masks))?;
            }
            Ok(())
        })?;
        state.seq_len += m;
        return Ok(());
    }

    k.embed_gather_bf16(
        model.tok_embeddings.device_ptr_u64(),
        dp(&sc.tok_ids),
        dp(&sc.r_wide),
        m,
        dim,
        model.cfg.vocab_size,
        3,
    )?;
    forward_trunk_core_opt_tree(
        k,
        model,
        xport,
        state,
        sc,
        m,
        start_pos,
        0,
        true,
        use_sparse,
        false,
        0,
        core_logits_rows,
        None,
        df2_taps,
        true,
    )?;
    if let Some(w4c) = w4_cert {
        run_w4cert_lm_head(k, model, sc, m, w4c.has_pen, dp(&sc.tree_anc_masks))?;
    }
    state.seq_len += m;
    Ok(())
}

/// Distributed greedy argmax across vocab-parallel `output.weight` ranks (`[m, vn]` F32 logits).
/// Uses zero-bounce GPU-side `ar_pack_dst` on `TP > 1` (single `k.sync()`, 1-RTT AllGather!).
pub fn argmax_vocab_parallel(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    sc: &NemoChonkScratch,
    m: usize,
) -> Result<Vec<(u32, f32)>> {
    let vn = model.shard.vn;
    let use_mb = m >= 1 && m <= 16 && vn >= 32768;
    let mb_nb = if use_mb {
        (crate::gpu::device_sm_count().max(1) / m).clamp(1, 32)
    } else {
        1
    };
    if xport.world <= 1 {
        if use_mb && mb_nb > 1 {
            k.argmax_mb_f32(
                dp(&sc.logits_f32),
                dp(&sc.argmax_ids),
                dp(&sc.argmax_vals),
                m,
                vn,
                mb_nb,
                model.shard.v0,
                0,
                dp(&sc.argmax_mb_key),
                dp(&sc.argmax_mb_val),
                dp(&sc.argmax_mb_cnt),
            )?;
        } else {
            k.argmax_f32(
                dp(&sc.logits_f32),
                dp(&sc.argmax_ids),
                dp(&sc.argmax_vals),
                m,
                vn,
                model.shard.v0,
                0,
            )?;
        }
        let mut ids = vec![0i32; m];
        let mut vals = vec![0f32; m];
        k.ptx.dtoh_async(dp(&sc.argmax_ids), &mut ids)?;
        k.ptx.dtoh_async(dp(&sc.argmax_vals), &mut vals)?;
        k.sync()?;
        let v0 = model.shard.v0 as u32;
        return Ok((0..m).map(|r| (ids[r] as u32 + v0, vals[r])).collect());
    }
    // Zero-bounce 1-RTT device-side RDMA AllGather of `(id, val)` pairs (`16 B`-aligned per rank)!
    let world = xport.world;
    let rank = xport.rank;
    let stride_f32 = (2 * m).next_multiple_of(4);
    let ar_dst = dp(&sc.ar_f32) + (rank * stride_f32 * 4) as u64;
    if use_mb && mb_nb > 1 {
        k.argmax_mb_f32(
            dp(&sc.logits_f32),
            0,
            0,
            m,
            vn,
            mb_nb,
            model.shard.v0,
            ar_dst,
            dp(&sc.argmax_mb_key),
            dp(&sc.argmax_mb_val),
            dp(&sc.argmax_mb_cnt),
        )?;
    } else {
        k.argmax_f32(dp(&sc.logits_f32), 0, 0, m, vn, model.shard.v0, ar_dst)?;
    }
    let spans: Vec<(usize, usize)> = (0..world)
        .map(|rk| (rk * stride_f32 * 4, stride_f32 * 4))
        .collect();
    xport.all_gather_bytes(&k.dev, k.stream(), dp(&sc.ar_f32), &spans)?;
    let mut all = vec![0f32; world * stride_f32];
    k.ptx.dtoh_async(dp(&sc.ar_f32), &mut all)?;
    k.sync()?;
    let mut out = Vec::with_capacity(m);
    for r in 0..m {
        let mut best = (u32::MAX, f32::NEG_INFINITY);
        for rk in 0..world {
            let off = rk * stride_f32 + 2 * r;
            let id = all[off].to_bits();
            let val = all[off + 1];
            if val > best.1 || (val == best.1 && id < best.0) {
                best = (id, val);
            }
        }
        out.push(best);
    }
    Ok(out)
}

/// Distributed top-64 FP32 candidate gather across vocab-parallel ranks (for lossless `T > 0`
/// sampling, MTP-3 Leviathan/Optimal Block Verification, and exact OpenAI `top_logprobs`!).
/// Uses zero-bounce GPU-side `ar_pack_dst` on `TP > 1` (single `k.sync()`, 1-RTT AllGather!).
pub fn topk64_vocab_parallel(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    sc: &NemoChonkScratch,
    m: usize,
    k_top: usize,
) -> Result<Vec<Vec<(f32, u32)>>> {
    let kk = k_top.clamp(1, 64);
    let vn = model.shard.vn;
    let use_chunks = m >= 1 && m <= 16 && vn >= 32768;
    let n_chunks = if vn >= 65536 { 8 } else { 4 };
    if xport.world <= 1 {
        if use_chunks {
            k.topk64_chunk_f32(
                dp(&sc.logits_f32),
                dp(&sc.topk_chunk_cands),
                m,
                vn,
                kk,
                n_chunks,
                model.shard.v0,
            )?;
            k.topk64_chunk_merge_f32(
                dp(&sc.topk_chunk_cands),
                dp(&sc.topk_ids),
                dp(&sc.topk_vals),
                m,
                kk,
                n_chunks,
                0,
            )?;
        } else {
            k.topk64_f32(
                dp(&sc.logits_f32),
                dp(&sc.topk_ids),
                dp(&sc.topk_vals),
                m,
                vn,
                kk,
                model.shard.v0,
                0,
            )?;
        }
        let mut ids = vec![0i32; m * kk];
        let mut vals = vec![0f32; m * kk];
        k.ptx.dtoh_async(dp(&sc.topk_ids), &mut ids)?;
        k.ptx.dtoh_async(dp(&sc.topk_vals), &mut vals)?;
        k.sync()?;
        let mut out = Vec::with_capacity(m);
        for r in 0..m {
            let mut row = Vec::with_capacity(kk);
            for j in 0..kk {
                let id = ids[r * kk + j];
                if id >= 0 {
                    row.push((vals[r * kk + j], id as u32));
                }
            }
            out.push(row);
        }
        return Ok(out);
    }
    let world = xport.world;
    let rank = xport.rank;
    let stride_f32 = (2 * m * kk).next_multiple_of(4);
    let ar_dst = dp(&sc.ar_f32) + (rank * stride_f32 * 4) as u64;
    if use_chunks {
        k.topk64_chunk_f32(
            dp(&sc.logits_f32),
            dp(&sc.topk_chunk_cands),
            m,
            vn,
            kk,
            n_chunks,
            model.shard.v0,
        )?;
        k.topk64_chunk_merge_f32(
            dp(&sc.topk_chunk_cands),
            0,
            0,
            m,
            kk,
            n_chunks,
            ar_dst,
        )?;
    } else {
        k.topk64_f32(
            dp(&sc.logits_f32),
            0,
            0,
            m,
            vn,
            kk,
            model.shard.v0,
            ar_dst,
        )?;
    }
    let spans: Vec<(usize, usize)> = (0..world)
        .map(|rk| (rk * stride_f32 * 4, stride_f32 * 4))
        .collect();
    xport.all_gather_bytes(&k.dev, k.stream(), dp(&sc.ar_f32), &spans)?;
    let mut all = vec![0f32; world * stride_f32];
    k.ptx.dtoh_async(dp(&sc.ar_f32), &mut all)?;
    k.sync()?;
    let mut out = Vec::with_capacity(m);
    for r in 0..m {
        let mut row = Vec::with_capacity(world * kk);
        for rk in 0..world {
            for j in 0..kk {
                let off = rk * stride_f32 + 2 * (r * kk + j);
                let id = all[off].to_bits() as i32;
                let val = all[off + 1];
                if id >= 0 && val.is_finite() {
                    row.push((val, id as u32));
                }
            }
        }
        row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        row.truncate(kk);
        out.push(row);
    }
    Ok(out)
}

/// Gather top-`k_top` (`1` for greedy, `64` for `T > 0`) exact re-ranked MTP draft candidates from
/// `ST-SAMP-014` Two-Stage NVFP4 Draft Head (`sc.draft_cand_ids` + `sc.draft_cand_vals`),
/// automatically falling back to `argmax_vocab_parallel` / `topk64_vocab_parallel` if no `draft_head`.
/// Uses zero-bounce GPU-side `ar_pack_dst` on `TP > 1` (single `k.sync()`, 1-RTT AllGather!).
pub fn draft_sample_from_rerank(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    sc: &NemoChonkScratch,
    k_top: usize,
) -> Result<Vec<(f32, u32)>> {
    let kk = k_top.clamp(1, 64);
    let Some(ref _dh) = model.draft_head else {
        if kk == 1 {
            let res = argmax_vocab_parallel(k, model, xport, sc, 1)?;
            return Ok(vec![(res[0].1, res[0].0)]);
        }
        let mut rows = topk64_vocab_parallel(k, model, xport, sc, 1, kk)?;
        return Ok(rows.pop().unwrap_or_default());
    };
    let n_cand = mtp_rerank_count(model);
    if xport.world <= 1 {
        k.sort_rerank_top64_f32(
            dp(&sc.draft_cand_ids),
            dp(&sc.draft_cand_vals),
            dp(&sc.topk_ids),
            dp(&sc.topk_vals),
            n_cand,
            kk,
            model.shard.v0,
            0,
        )?;
        let mut ids = vec![0i32; kk];
        let mut vals = vec![0f32; kk];
        k.ptx.dtoh_async(dp(&sc.topk_ids), &mut ids)?;
        k.ptx.dtoh_async(dp(&sc.topk_vals), &mut vals)?;
        k.sync()?;
        let mut row = Vec::with_capacity(kk);
        for j in 0..kk {
            if ids[j] >= 0 && vals[j].is_finite() {
                row.push((vals[j], ids[j] as u32));
            }
        }
        return Ok(row);
    }
    let world = xport.world;
    let rank = xport.rank;
    let stride_f32 = (2 * kk).next_multiple_of(4);
    let ar_dst = dp(&sc.ar_f32) + (rank * stride_f32 * 4) as u64;
    k.sort_rerank_top64_f32(
        dp(&sc.draft_cand_ids),
        dp(&sc.draft_cand_vals),
        0,
        0,
        n_cand,
        kk,
        model.shard.v0,
        ar_dst,
    )?;
    let spans: Vec<(usize, usize)> = (0..world)
        .map(|rk| (rk * stride_f32 * 4, stride_f32 * 4))
        .collect();
    xport.all_gather_bytes(&k.dev, k.stream(), dp(&sc.ar_f32), &spans)?;
    let mut all = vec![0f32; world * stride_f32];
    k.ptx.dtoh_async(dp(&sc.ar_f32), &mut all)?;
    k.sync()?;
    let mut row = Vec::with_capacity(world * kk);
    for rk in 0..world {
        for j in 0..kk {
            let off = rk * stride_f32 + 2 * j;
            let id = all[off].to_bits() as i32;
            let val = all[off + 1];
            if id >= 0 && val.is_finite() {
                row.push((val, id as u32));
            }
        }
    }
    row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    row.truncate(kk);
    Ok(row)
}

/// Apply JSON Schema FSM bitmasks to FP32 vocab-shard logits `[rows, vn]` in `sc.logits_f32`.
/// Each entry `row_masks[r]` is a global vocab bitmask (`(vocab + 31) / 32` words); this function
/// slices the local rank's `[v0 .. v0 + vn)` bits cleanly (bit-aligned even when `v0 % 32 != 0`).
pub fn apply_schema_mask_rows(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    sc: &mut NemoChonkScratch,
    row_masks: &[Option<Vec<u32>>],
) -> Result<()> {
    let rows = row_masks.len().min(NC_MAX_VERIFY);
    if rows == 0 || !row_masks[..rows].iter().any(Option::is_some) {
        return Ok(());
    }
    let v0 = model.shard.v0;
    let vn = model.shard.vn;
    let n_words = vn.div_ceil(32);
    let mut row_mask_idx = vec![-1i32; rows];
    let mut packed_words: Vec<u32> = Vec::new();
    let mut n_masks = 0i32;
    for (row_idx, maybe_mask) in row_masks[..rows].iter().enumerate() {
        let Some(ref global_mask) = maybe_mask else {
            continue;
        };
        row_mask_idx[row_idx] = n_masks;
        n_masks += 1;
        let base = packed_words.len();
        packed_words.resize(base + n_words, 0);
        if v0 % 32 == 0 {
            let w0 = v0 / 32;
            let copy_n = n_words.min(global_mask.len().saturating_sub(w0));
            packed_words[base..base + copy_n].copy_from_slice(&global_mask[w0..w0 + copy_n]);
        } else {
            for i in 0..vn {
                let g = v0 + i;
                let gw = g >> 5;
                if gw < global_mask.len() && ((global_mask[gw] >> (g & 31)) & 1) != 0 {
                    packed_words[base + (i >> 5)] |= 1u32 << (i & 31);
                }
            }
        }
    }
    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.schema_words_batched), &packed_words)?;
        up.push_slice(dp(&sc.schema_row_idx), &row_mask_idx)?;
        up.commit()?;
    }
    k.apply_schema_mask_batch_f32(
        dp(&sc.logits_f32),
        dp(&sc.schema_words_batched),
        dp(&sc.schema_row_idx),
        rows,
        vn,
        vn,
        n_words,
    )
}

/// Mask `eos_ids` to `-INFINITY` across the local vocab shard `[v0 .. v0 + vn)` on `rows`
/// (`ST-SAMP-004`: keeps speculation enabled when `generated < min_tokens`).
pub fn mask_eos_rows(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    sc: &mut NemoChonkScratch,
    eos_ids: &[u32],
    rows: &[usize],
) -> Result<()> {
    if rows.is_empty() || eos_ids.is_empty() {
        return Ok(());
    }
    let v0 = model.shard.v0 as i64;
    let vn = model.shard.vn as i64;
    let mut local_ids: Vec<i32> = Vec::with_capacity(eos_ids.len().min(32));
    for &g in eos_ids.iter().take(32) {
        let rel = (g as i64) - v0;
        if rel >= 0 && rel < vn {
            local_ids.push(rel as i32);
        }
    }
    if local_ids.is_empty() {
        return Ok(());
    }
    let max_row = rows.iter().copied().max().unwrap_or(0).min(NC_MAX_VERIFY - 1);
    let nrows = max_row + 1;
    let mut flags = vec![0i32; nrows];
    for &r in rows {
        if r < nrows {
            flags[r] = 1;
        }
    }
    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.eos_mask_ids), &local_ids)?;
        up.push_slice(dp(&sc.eos_row_flags), &flags)?;
        up.commit()?;
    }
    k.mask_token_ids_batch_f32(
        dp(&sc.logits_f32),
        dp(&sc.eos_mask_ids),
        dp(&sc.eos_row_flags),
        local_ids.len(),
        model.shard.vn,
        nrows,
    )
}

/// Compute exact full-vocab `log_sum_exp` across TP ranks (`[m]` rows) for OpenAI `logprobs`!
/// Returns `(global_lse[r], probe_logits[r])` where `probe_logits[r]` is the exact logit of `probe_ids[r]`.
pub fn log_softmax_stats_vocab_parallel(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    sc: &NemoChonkScratch,
    m: usize,
    probe_ids: &[u32],
) -> Result<Vec<(f32, f32)>> {
    ensure!(probe_ids.len() == m && m <= NC_MAX_VERIFY);
    let vn = model.shard.vn;
    let v0 = model.shard.v0;
    if m >= 1 && m <= 8 && vn >= 32768 {
        let nb = (crate::gpu::device_sm_count().max(1) / m).clamp(1, 8);
        k.log_softmax_stats_mb_f32(
            dp(&sc.logits_f32),
            dp(&sc.lse_max),
            dp(&sc.lse_val),
            m,
            vn,
            nb,
            dp(&sc.lse_mb_max),
            dp(&sc.lse_mb_se),
            dp(&sc.lse_mb_cnt),
        )?;
    } else {
        k.log_softmax_stats_f32(dp(&sc.logits_f32), dp(&sc.lse_max), dp(&sc.lse_val), m, vn)?;
    }
    k.sync()?;
    let l_max = k.dev.dtoh_sync_copy(&sc.lse_max)?;
    let l_lse = k.dev.dtoh_sync_copy(&sc.lse_val)?;

    // Fetch exact FP32 probe logits on whichever rank owns `probe_ids[r]`
    let mut local_probe = vec![f32::NEG_INFINITY; m];
    for r in 0..m {
        let tid = probe_ids[r] as usize;
        if tid >= v0 && tid < v0 + vn {
            let mut val = [0f32; 1];
            let ptr = dp(&sc.logits_f32) + ((r * vn + (tid - v0)) * 4) as u64;
            let rc = unsafe {
                cudarc::driver::sys::cuMemcpyDtoH_v2(val.as_mut_ptr() as *mut std::ffi::c_void, ptr, 4)
            };
            ensure!(rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "probe logit dtoh: {rc:?}");
            local_probe[r] = val[0];
        }
    }

    if xport.world <= 1 {
        return Ok((0..m).map(|r| (l_lse[r], local_probe[r])).collect());
    }

    // 1-RTT RDMA AllGather of `(lse, probe)` pairs per row (`16 B`-aligned per rank)
    let world = xport.world;
    let rank = xport.rank;
    let stride_f32 = (2 * m).next_multiple_of(4);
    let mut mine = vec![0f32; stride_f32];
    for r in 0..m {
        mine[2 * r] = l_lse[r];
        mine[2 * r + 1] = local_probe[r];
    }
    k.ptx.htod_async(&mine, dp(&sc.ar_f32) + (rank * stride_f32 * 4) as u64)?;
    let spans: Vec<(usize, usize)> = (0..world)
        .map(|rk| (rk * stride_f32 * 4, stride_f32 * 4))
        .collect();
    xport.all_gather_bytes(&k.dev, k.stream(), dp(&sc.ar_f32), &spans)?;
    let mut all = vec![0f32; world * stride_f32];
    k.ptx.dtoh_async(dp(&sc.ar_f32), &mut all)?;
    k.sync()?;
    let _ = l_max;
    let mut out = Vec::with_capacity(m);
    for r in 0..m {
        let mut max_lse = f32::NEG_INFINITY;
        let mut best_probe = f32::NEG_INFINITY;
        for rk in 0..world {
            let off = rk * stride_f32 + 2 * r;
            let lse_rk = all[off];
            let pr_rk = all[off + 1];
            if lse_rk.is_finite() {
                max_lse = max_lse.max(lse_rk);
            }
            if pr_rk > best_probe {
                best_probe = pr_rk;
            }
        }
        let mut sum_e = 0.0f64;
        for rk in 0..world {
            let lse_rk = all[rk * stride_f32 + 2 * r];
            if lse_rk.is_finite() {
                sum_e += ((lse_rk - max_lse) as f64).exp();
            }
        }
        let glob_lse = if sum_e > 0.0 {
            max_lse + (sum_e.ln() as f32)
        } else {
            max_lse
        };
        out.push((glob_lse, best_probe));
    }
    Ok(out)
}

/// Chunked trunk prefill supporting optional Pixtral Vision `[IMG]` embedding splicing!
/// `vis_splices`: slice of `(token_pos_in_chunk, flat_img_emb_row)` for each `[IMG]` token inside `tokens`,
/// referencing `vis_emb_dev` (`[total_img_toks, D]` BF16 on GPU).
#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_prefill_chunk(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tokens: &[i32],
    vis_emb_dev: Option<u64>,
    vis_chunk_pos: Option<&[i32]>,
    vis_row_off: usize,
    compute_last_logits: bool,
) -> Result<()> {
    forward_trunk_prefill_chunk_with_taps(
        k,
        model,
        xport,
        state,
        sc,
        tokens,
        vis_emb_dev,
        vis_chunk_pos,
        vis_row_off,
        compute_last_logits,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_prefill_chunk_with_taps(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    tokens: &[i32],
    vis_emb_dev: Option<u64>,
    vis_chunk_pos: Option<&[i32]>,
    vis_row_off: usize,
    compute_last_logits: bool,
    df2_taps: Option<Df2TapSpec<'_>>,
) -> Result<()> {
    let m = tokens.len();
    ensure!(m > 0 && m <= sc.max_m, "chunk m={m} exceeds sc.max_m={}", sc.max_m);
    let dim = model.cfg.dim;
    k.ptx.htod_async(tokens, dp(&sc.tok_ids))?;

    if let Some(dst_pos) = vis_chunk_pos.filter(|p| !p.is_empty()) {
        // Gather single-stream `[m, D]` -> splice `[IMG]` rows -> expand to `[m, 3, D]`!
        // `ST-VIS-010`: On TP > 1, Rank 0 holds the vision slice locally and distributes it over
        // the RoCEv2 fabric (`xport.all_reduce` FP32 sum with zero peer contributions) instead of TCP.
        k.embed_gather_bf16(
            model.tok_embeddings.device_ptr_u64(),
            dp(&sc.tok_ids),
            dp(&sc.x_attn),
            m,
            dim,
            model.cfg.vocab_size,
            1,
        )?;
        k.ptx.htod_async(dst_pos, dp(&sc.d_vis_pos))?;
        let n_vis = dst_pos.len();
        let img_ptr = if xport.world > 1 {
            let n_elems = n_vis * dim;
            if xport.rank == 0 {
                let v_ptr = vis_emb_dev
                    .ok_or_else(|| anyhow::anyhow!("rank 0 missing vis_emb_dev for {n_vis} vision tokens"))?;
                let src = v_ptr + (vis_row_off * dim * 2) as u64;
                k.bf16_to_f32(src, dp(&sc.ar_f32), n_elems)?;
            } else {
                k.ptx.memset_zero_async(dp(&sc.ar_f32), n_elems * 4)?;
            }
            xport.all_reduce(&k.dev, k.stream(), dp(&sc.ar_f32), n_elems)?;
            k.f32_to_bf16(dp(&sc.ar_f32), dp(&sc.u_attn), n_elems)?;
            dp(&sc.u_attn)
        } else {
            let v_ptr = vis_emb_dev
                .ok_or_else(|| anyhow::anyhow!("missing vis_emb_dev for {n_vis} vision tokens"))?;
            v_ptr + (vis_row_off * dim * 2) as u64
        };
        k.embed_splice_vision(dp(&sc.x_attn), img_ptr, dp(&sc.d_vis_pos), n_vis, dim)?;
        k.expand_wide3_bf16(dp(&sc.x_attn), dp(&sc.r_wide), m, dim)?;
    } else {
        k.embed_gather_bf16(
            model.tok_embeddings.device_ptr_u64(),
            dp(&sc.tok_ids),
            dp(&sc.r_wide),
            m,
            dim,
            model.cfg.vocab_size,
            3,
        )?;
    }

    let has_vis = vis_chunk_pos.map_or(false, |p| !p.is_empty());
    let c_start = state.seq_len;
    let logits_rows = if compute_last_logits { 1 } else { 0 };
    let logits_off = m.saturating_sub(logits_rows);
    forward_trunk_core(
        k,
        model,
        xport,
        state,
        sc,
        m,
        c_start,
        0,
        false,
        false,
        false,
        logits_off,
        logits_rows,
        None,
        df2_taps,
    )?;
    if !has_vis {
        state.record_page_sigs(c_start, tokens);
    }
    state.seq_len += m;
    if let Some(fr) = state.frontier.as_mut() {
        fr.advance(c_start, m);
    }
    state.frontier_after_commit(&k.dev, k)?;
    Ok(())
}

/// Copy one row `row_idx` of `sc.h_final` (`[m, D]`) into `sc.mtp_h[0]` (`[1, D]`) so bundled MTP
/// can seed depth-0 from ANY accepted row of a speculative verify pass!
pub fn copy_h_final_row_to_mtp(
    k: &NemoChonkKernels,
    sc: &NemoChonkScratch,
    row_idx: usize,
) -> Result<()> {
    let bytes = sc.dim * 2;
    let src = dp(&sc.h_final) + (row_idx * bytes) as u64;
    k.ptx.dtod_async(dp(&sc.mtp_h), src, bytes)
}

/// Descriptor for one lane in a true continuous-batching pass (`ST-SERV-001` / `ST-SPEC-013`).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct BatchedLaneDesc {
    pub slot_idx: usize,
    pub row_start: usize,
    pub row_len: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_gdp_mixer_batched(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    gdp: &GdpMixerDev,
    gdp_idx: usize,
    x_attn: u64,
    u_attn: u64,
    u_attn_f32: bool,
    sc: &NemoChonkScratch,
    m_tot: usize,
    batch_b: usize,
    record_journal: bool,
) -> Result<()> {
    let dim = model.cfg.dim;
    let hn = model.shard.gdp_hn;
    let qkvz_stride = hn * 768;
    let ab_stride = hn * 4;

    k.dense_gemm(&gdp.w_qkvz, x_attn, dp(&sc.gdp_qkvz), m_tot, dim)?;
    k.dense_gemm(&gdp.w_ab, x_attn, dp(&sc.gdp_ab), m_tot, dim)?;
    k.frontier_record_gdp_batched(
        dp(&sc.gdp_qkvz),
        dp(&sc.gdp_ab),
        sc.batch_gdp_fr_ptrs_layer(gdp_idx),
        dp(&sc.batch_row_lane),
        dp(&sc.batch_row_pos),
        crate::nemochonk::model::stage::FRONTIER_CAP,
        m_tot,
        hn,
    )?;

    let (sq, sk, sv) = if record_journal && m_tot <= NC_MAX_VERIFY {
        (
            sc.gdp_snap_conv_q_ptr(gdp_idx),
            sc.gdp_snap_conv_k_ptr(gdp_idx),
            sc.gdp_snap_conv_v_ptr(gdp_idx),
        )
    } else {
        (0u64, 0u64, 0u64)
    };
    k.gdp_conv1d_silu_fused_batched(
        dp(&sc.gdp_qkvz),
        dp(&gdp.q_conv1d),
        dp(&gdp.k_conv1d),
        dp(&gdp.v_conv1d),
        sc.batch_gdp_cq_ptrs_layer(gdp_idx),
        sc.batch_gdp_ck_ptrs_layer(gdp_idx),
        sc.batch_gdp_cv_ptrs_layer(gdp_idx),
        dp(&sc.gdp_q),
        dp(&sc.gdp_k),
        dp(&sc.gdp_v),
        sq,
        sk,
        sv,
        dp(&sc.batch_row_starts),
        dp(&sc.batch_row_lens),
        batch_b,
        hn,
    )?;

    let (la, lsk, ld) = if record_journal && m_tot <= NC_MAX_VERIFY {
        (
            sc.gdp_log_alpha_ptr(gdp_idx),
            sc.gdp_log_sk_ptr(gdp_idx),
            sc.gdp_log_delta_ptr(gdp_idx),
        )
    } else {
        (0u64, 0u64, 0u64)
    };
    let raw_a_ptr = dp(&sc.gdp_ab);
    let raw_b_ptr = dp(&sc.gdp_ab) + (hn * 2) as u64;
    if m_tot > batch_b {
        k.gdp_simt16_batched(
            dp(&sc.gdp_q),
            dp(&sc.gdp_k),
            dp(&sc.gdp_v),
            raw_a_ptr,
            raw_b_ptr,
            dp(&gdp.a_log),
            dp(&gdp.dt_bias),
            sc.batch_gdp_state_ptrs_layer(gdp_idx),
            dp(&sc.gdp_o),
            la,
            lsk,
            ld,
            dp(&sc.batch_row_starts),
            dp(&sc.batch_row_lens),
            batch_b,
            hn,
            model.cfg.gdp.decay_lower_bound,
            ab_stride,
            ab_stride,
        )?;
    } else {
        k.gdp_recurrent_batched(
            dp(&sc.gdp_q),
            dp(&sc.gdp_k),
            dp(&sc.gdp_v),
            raw_a_ptr,
            raw_b_ptr,
            dp(&gdp.a_log),
            dp(&gdp.dt_bias),
            sc.batch_gdp_state_ptrs_layer(gdp_idx),
            dp(&sc.gdp_o),
            la,
            lsk,
            ld,
            dp(&sc.batch_row_starts),
            dp(&sc.batch_row_lens),
            batch_b,
            hn,
            model.cfg.gdp.decay_lower_bound,
            ab_stride,
            ab_stride,
        )?;
    }

    let z_ptr = dp(&sc.gdp_qkvz) + (hn * 704 * 2) as u64;
    k.gdp_mamba2_gate_norm(
        dp(&sc.gdp_o),
        z_ptr,
        dp(&gdp.o_norm),
        dp(&sc.gdp_o_norm),
        m_tot,
        hn,
        model.cfg.norm_eps,
        qkvz_stride,
    )?;
    if u_attn_f32 {
        k.dense_gemm_f32(&gdp.wo, dp(&sc.gdp_o_norm), u_attn, m_tot, hn * 64, false)?;
    } else {
        k.dense_gemm(&gdp.wo, dp(&sc.gdp_o_norm), u_attn, m_tot, hn * 64)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dsa_mixer_batched(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    dsa: &DsaMixerDev,
    helix_xport: Option<&NemoChonkXport>,
    dsa_layer_slot: usize,
    kv_mode: i32,
    n_idx_heads: usize,
    idx_topk: usize,
    idx_norm_eps: f32,
    x_attn: u64,
    u_attn: u64,
    u_attn_f32: bool,
    sc: &NemoChonkScratch,
    batch_b: usize,
    m_tot: usize,
    any_sparse: bool,
    all_sparse: bool,
    idx_prune: bool,
    shared_prefix: usize,
    side_busy: bool,
) -> Result<()> {
    let dim = model.cfg.dim;
    let dsa_hn = model.shard.dsa_hn;
    let qkv_stride = (dsa_hn + 2) * 256;
    let use_helix = sc.helix_world > 1 && helix_xport.is_some();

    k.dense_gemm(&dsa.w_qkv, x_attn, dp(&sc.dsa_qkv), m_tot, dim)?;
    let q_ptr = dp(&sc.dsa_qkv);
    let k_ptr = q_ptr + (dsa_hn * 256 * 2) as u64;
    let v_ptr = k_ptr + (256 * 2) as u64;

    let k_idx_ptr = if let Some(ref idx_w) = dsa.indexer {
        k.dense_gemm(&idx_w.wk, x_attn, dp(&sc.dsa_idx_k_raw), m_tot, dim)?;
        k.layernorm_bf16(
            dp(&sc.dsa_idx_k_raw),
            dp(&idx_w.k_norm_w),
            dp(&idx_w.k_norm_b),
            dp(&sc.dsa_idx_k_norm),
            m_tot,
            128,
            idx_norm_eps,
        )?;
        dp(&sc.dsa_idx_k_norm)
    } else {
        0u64
    };

    let kv_ptrs = sc.batch_dsa_kv_ptrs_layer(dsa_layer_slot);
    let idx_ptrs = sc.batch_dsa_idx_ptrs_layer(dsa_layer_slot);
    if use_helix {
        let xp = helix_xport.unwrap();
        let hw = sc.helix_world;
        let rank = xp.rank;
        k.dsa_kv_write_batched_helix(
            k_ptr,
            v_ptr,
            k_idx_ptr,
            kv_ptrs,
            idx_ptrs,
            dp(&sc.batch_row_lane),
            dp(&sc.batch_row_pos),
            m_tot,
            kv_mode,
            qkv_stride,
            qkv_stride,
            rank,
            hw,
        )?;
        let loc_cap = crate::nemochonk::model::state::helix_local_cap(sc.max_seq, hw);
        let ncand_ptr = dp(sc.helix_ncand.as_ref().unwrap());
        let (topk_ptr, nc_ptr) = if any_sparse {
            if let Some(ref idx_w) = dsa.indexer {
                run_dsa_idx_prep_q_proj(
                    k,
                    idx_w,
                    x_attn,
                    sc,
                    m_tot,
                    dim,
                    n_idx_heads,
                    idx_norm_eps,
                    side_busy,
                )?;
                let hist_ptr = dp(&sc.dsa_idx_hist);
                k.dsa_idx_score_helix_tc_batched(
                    dp(&sc.dsa_idx_q_fp8),
                    dp(&sc.dsa_idx_w_eff),
                    idx_ptrs,
                    dp(&sc.dsa_idx_scores),
                    hist_ptr,
                    dp(&sc.batch_row_lane),
                    dp(&sc.batch_row_pos),
                    m_tot,
                    n_idx_heads,
                    idx_topk,
                    loc_cap,
                    rank,
                    hw,
                )?;
                k.dsa_select_topk_helix(
                    dp(&sc.dsa_idx_scores),
                    hist_ptr,
                    dp(&sc.dsa_topk_idx),
                    0,
                    dp(&sc.batch_row_pos),
                    m_tot,
                    0,
                    loc_cap,
                    idx_topk,
                    rank,
                    hw,
                )?;
                let gather_ptr = dp(sc.helix_topk_gather.as_ref().unwrap());
                let my_gather = gather_ptr + (rank * m_tot * idx_topk * 8) as u64;
                k.dsa_helix_pack_topk(
                    dp(&sc.dsa_idx_scores),
                    dp(&sc.dsa_topk_idx),
                    my_gather,
                    0,
                    dp(&sc.batch_row_pos),
                    m_tot,
                    0,
                    loc_cap,
                    idx_topk,
                    rank,
                    hw,
                )?;
                let g_spans: Vec<(usize, usize)> = (0..hw)
                    .map(|r| (r * m_tot * idx_topk * 8, m_tot * idx_topk * 8))
                    .collect();
                xp.all_gather_bytes(&k.dev, k.stream(), gather_ptr, &g_spans)?;
                k.dsa_helix_topk_merge(
                    gather_ptr,
                    dp(&sc.dsa_topk_idx),
                    ncand_ptr,
                    0,
                    dp(&sc.batch_row_pos),
                    m_tot,
                    0,
                    idx_topk,
                    rank,
                    hw,
                )?;
            }
            (dp(&sc.dsa_topk_idx), ncand_ptr)
        } else {
            (0u64, 0u64)
        };
        let h_all = sc.helix_h_all;
        let h_max = sc.helix_h_max;
        let (my_h0, my_hn) = sc.helix_h_spans[rank];
        let q_hm = dp(sc.helix_q_bf16.as_ref().unwrap());
        let a2a_src = dp(sc.helix_a2a_src.as_ref().unwrap());
        let a2a_dst = dp(sc.helix_a2a_dst.as_ref().unwrap());
        let h_dst = dp(sc.helix_h_dst.as_ref().unwrap());
        k.dsa_pack_q_hm(q_ptr, q_hm, m_tot, my_hn, my_h0, qkv_stride)?;
        let q_spans: Vec<(usize, usize)> = sc
            .helix_h_spans
            .iter()
            .map(|&(h0, hn)| (h0 * m_tot * 256 * 2, hn * m_tot * 256 * 2))
            .collect();
        xp.all_gather_bytes(&k.dev, k.stream(), q_hm, &q_spans)?;
        let loc_cand = crate::nemochonk::model::state::helix_local_rows(idx_topk, 0, hw).max(1);
        let max_sp_fit = (cudarc::driver::DeviceSlice::len(&sc.dsa_partial_m) / (m_tot * h_all).max(1))
            .max(1)
            .min(DSA_SPLITS_MAX);
        let n_splits = dsa_dynamic_splits(m_tot, h_all, loc_cand, max_sp_fit);
        k.dsa_mqa_helix_split_batched(
            q_hm,
            kv_ptrs,
            topk_ptr,
            nc_ptr,
            dp(&sc.dsa_partial_out),
            dp(&sc.dsa_partial_m),
            dp(&sc.dsa_partial_l),
            dp(&sc.batch_row_lane),
            dp(&sc.batch_row_pos),
            m_tot,
            h_all,
            idx_topk,
            n_splits,
            kv_mode,
            rank,
            hw,
        )?;
        k.dsa_helix_pack_oml(
            dp(&sc.dsa_partial_out),
            dp(&sc.dsa_partial_m),
            dp(&sc.dsa_partial_l),
            a2a_src,
            h_dst,
            m_tot,
            h_all,
            n_splits,
            h_max,
        )?;
        xp.all_to_all(&k.dev, k.stream(), a2a_src, a2a_dst, m_tot * h_max * 260 * 4)?;
        k.dsa_helix_merge(a2a_dst, dp(&sc.dsa_o), m_tot, my_hn, hw, h_max)?;
        if u_attn_f32 {
            k.dense_gemm_f32(&dsa.wo, dp(&sc.dsa_o), u_attn, m_tot, dsa_hn * 256, false)?;
        } else {
            k.dense_gemm(&dsa.wo, dp(&sc.dsa_o), u_attn, m_tot, dsa_hn * 256)?;
        }
        return Ok(());
    }

    let pb_ptrs = sc.batch_dsa_pb_ptrs_layer(dsa_layer_slot);
    k.dsa_kv_write_batched(
        k_ptr,
        v_ptr,
        k_idx_ptr,
        kv_ptrs,
        idx_ptrs,
        dp(&sc.batch_row_lane),
        dp(&sc.batch_row_pos),
        m_tot,
        kv_mode,
        qkv_stride,
        qkv_stride,
    )?;

    if dsa.indexer.is_some() {
        k.dsa_page_bounds_build_batched(
            idx_ptrs,
            pb_ptrs,
            dp(&sc.batch_row_starts),
            dp(&sc.batch_row_pos),
            m_tot,
            batch_b,
            sc.idx_max_pages,
        )?;
    }

    let topk_ptr = if any_sparse {
        if let Some(ref idx_w) = dsa.indexer {
            run_dsa_idx_prep_q_proj(
                k,
                idx_w,
                x_attn,
                sc,
                m_tot,
                dim,
                n_idx_heads,
                idx_norm_eps,
                side_busy,
            )?;
            let tc_heads = n_idx_heads == 4 || n_idx_heads == 8 || n_idx_heads == 16;
            if shared_prefix >= 256 && batch_b >= 2 && m_tot >= 2 && tc_heads {
                let hist_ptr = dp(&sc.dsa_idx_hist);
                k.dsa_idx_score_tc_wide_shared(
                    dp(&sc.dsa_idx_q_fp8),
                    dp(&sc.dsa_idx_w_eff),
                    0,
                    idx_ptrs,
                    dp(&sc.dsa_idx_scores),
                    hist_ptr,
                    dp(&sc.batch_row_pos),
                    m_tot,
                    n_idx_heads,
                    idx_topk,
                    shared_prefix,
                    sc.max_seq,
                )?;
                k.dsa_idx_score_tc_batched_lane(
                    dp(&sc.dsa_idx_q_fp8),
                    dp(&sc.dsa_idx_w_eff),
                    idx_ptrs,
                    dp(&sc.dsa_idx_scores),
                    hist_ptr,
                    dp(&sc.batch_row_starts),
                    dp(&sc.batch_row_lens),
                    dp(&sc.batch_row_pos),
                    batch_b,
                    n_idx_heads,
                    idx_topk,
                    shared_prefix,
                    sc.max_seq,
                    sc.max_seq,
                )?;
                k.dsa_select_topk_batched(
                    dp(&sc.dsa_idx_scores),
                    hist_ptr,
                    dp(&sc.dsa_topk_idx),
                    dp(&sc.batch_row_pos),
                    m_tot,
                    sc.max_seq,
                    idx_topk,
                )?;
            } else if idx_prune && tc_heads {
                run_dsa_idx_pruned(
                    k,
                    dp(&sc.dsa_idx_q_fp8),
                    dp(&sc.dsa_idx_w_eff),
                    0,
                    idx_ptrs,
                    0,
                    pb_ptrs,
                    dp(&sc.batch_row_lane),
                    0,
                    dp(&sc.batch_row_pos),
                    dp(&sc.dsa_idx_scores),
                    dp(&sc.dsa_topk_idx),
                    sc,
                    m_tot,
                    n_idx_heads,
                    0,
                    idx_topk,
                    sc.max_seq,
                )?;
            } else if tc_heads {
                let hist_ptr = dp(&sc.dsa_idx_hist);
                k.dsa_idx_score_tc_batched_lane(
                    dp(&sc.dsa_idx_q_fp8),
                    dp(&sc.dsa_idx_w_eff),
                    idx_ptrs,
                    dp(&sc.dsa_idx_scores),
                    hist_ptr,
                    dp(&sc.batch_row_starts),
                    dp(&sc.batch_row_lens),
                    dp(&sc.batch_row_pos),
                    batch_b,
                    n_idx_heads,
                    idx_topk,
                    0,
                    sc.max_seq,
                    sc.max_seq,
                )?;
                k.dsa_select_topk_batched(
                    dp(&sc.dsa_idx_scores),
                    hist_ptr,
                    dp(&sc.dsa_topk_idx),
                    dp(&sc.batch_row_pos),
                    m_tot,
                    sc.max_seq,
                    idx_topk,
                )?;
            } else {
                let hist_ptr = dp(&sc.dsa_idx_hist);
                k.dsa_idx_score_batched(
                    dp(&sc.dsa_idx_q_fp8),
                    dp(&sc.dsa_idx_w_eff),
                    idx_ptrs,
                    dp(&sc.dsa_idx_scores),
                    hist_ptr,
                    dp(&sc.batch_row_lane),
                    dp(&sc.batch_row_pos),
                    m_tot,
                    n_idx_heads,
                    idx_topk,
                    sc.max_seq,
                    sc.max_seq,
                )?;
                k.dsa_select_topk_batched(
                    dp(&sc.dsa_idx_scores),
                    hist_ptr,
                    dp(&sc.dsa_topk_idx),
                    dp(&sc.batch_row_pos),
                    m_tot,
                    sc.max_seq,
                    idx_topk,
                )?;
            }
        }
        dp(&sc.dsa_topk_idx)
    } else {
        0u64
    };

    let max_sp_fit = (cudarc::driver::DeviceSlice::len(&sc.dsa_partial_m) / (m_tot * dsa_hn).max(1))
        .min(DSA_SPLITS_MAX);
    ensure!(max_sp_fit >= 1, "batched pass of {m_tot} rows exceeds the DSA partial buffers");
    if !any_sparse && shared_prefix >= 256 && batch_b >= 2 && m_tot >= 2 && max_sp_fit >= 2 {
        let n_pref = dsa_dynamic_splits(m_tot, dsa_hn, shared_prefix, (max_sp_fit / 2).max(1));
        let n_suf = (max_sp_fit - n_pref).clamp(1, n_pref.max(1));
        k.dsa_mqa_hydragen_prefix_and_suf(
            q_ptr,
            kv_ptrs,
            dp(&sc.dsa_partial_out),
            dp(&sc.dsa_partial_m),
            dp(&sc.dsa_partial_l),
            dp(&sc.dsa_o),
            dp(&sc.batch_row_lane),
            dp(&sc.batch_row_pos),
            m_tot,
            dsa_hn,
            shared_prefix,
            n_pref,
            n_suf,
            kv_mode,
            qkv_stride,
        )?;
    } else if all_sparse && topk_ptr != 0 && dsa_hn <= 8 && m_tot >= 2 && (shared_prefix >= 256 || m_tot > batch_b) {
        let n_splits = dsa_dynamic_splits(m_tot, dsa_hn, idx_topk, max_sp_fit);
        k.dsa_mqa_tc_split_union_g2(
            q_ptr,
            0,
            kv_ptrs,
            topk_ptr,
            dp(&sc.dsa_partial_out),
            dp(&sc.dsa_partial_m),
            dp(&sc.dsa_partial_l),
            dp(&sc.dsa_o),
            0,
            dp(&sc.batch_row_lane),
            dp(&sc.batch_row_pos),
            m_tot,
            dsa_hn,
            0,
            idx_topk,
            shared_prefix,
            n_splits,
            kv_mode,
            qkv_stride,
        )?;
    } else {
        let n_splits = dsa_dynamic_splits(m_tot, dsa_hn, idx_topk, max_sp_fit);
        k.dsa_mqa_tc_split_batched(
            q_ptr,
            kv_ptrs,
            topk_ptr,
            dp(&sc.dsa_partial_out),
            dp(&sc.dsa_partial_m),
            dp(&sc.dsa_partial_l),
            dp(&sc.dsa_o),
            dp(&sc.batch_row_lane),
            dp(&sc.batch_row_pos),
            m_tot,
            dsa_hn,
            idx_topk,
            n_splits,
            kv_mode,
            qkv_stride,
        )?;
    }
    if u_attn_f32 {
        k.dense_gemm_f32(&dsa.wo, dp(&sc.dsa_o), u_attn, m_tot, dsa_hn * 256, false)?;
    } else {
        k.dense_gemm(&dsa.wo, dp(&sc.dsa_o), u_attn, m_tot, dsa_hn * 256)?;
    }
    Ok(())
}

fn common_shared_prefix_pages(slots: &[NemoChonkState], lanes: &[BatchedLaneDesc]) -> usize {
    if lanes.len() < 2 {
        return 0;
    }
    let p0 = &slots[lanes[0].slot_idx].page_sigs;
    let mut common = p0.len().min(slots[lanes[0].slot_idx].seq_len / DSA_PAGE_SIZE);
    for ln in &lanes[1..] {
        let st = &slots[ln.slot_idx];
        common = common.min(st.page_sigs.len()).min(st.seq_len / DSA_PAGE_SIZE);
    }
    let mut shared = 0usize;
    while shared < common {
        let sig = p0[shared];
        if sig == 0 || lanes[1..].iter().any(|ln| slots[ln.slot_idx].page_sigs[shared] != sig) {
            break;
        }
        shared += 1;
    }
    let toks = shared * DSA_PAGE_SIZE;
    if toks >= 256 { toks } else { 0 }
}

/// True Continuous Multi-Lane Batched Trunk Forward (`ST-SERV-001` / `ST-SPEC-013`):
/// runs ONE 40/52-block weight sweep over `m_tot <= 32` concatenated tokens from up to `32` active slots
/// (plain 1-tok/lane OR packed multi-lane speculative verify up to `32` lanes / `32` total tokens!).
/// Writes all `m_tot` post-norm hidden states to `sc.h_final [m_tot, D]` and exact FP32 logits to
/// `sc.logits_f32 [m_tot, vn]`, and advances `slots[lane.slot_idx].seq_len += lane.row_len`.
/// Captures a CUDA graph on 2nd observation of each `(m_tot, batch_b, any_sparse, record_journal, idx_prune, shared_prefix)`.
#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_batched_lanes(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &mut [NemoChonkState],
    sc: &mut NemoChonkScratch,
    lanes: &[BatchedLaneDesc],
    tokens: &[i32],
    record_journal: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
) -> Result<()> {
    forward_trunk_batched_lanes_with_taps(
        k,
        model,
        xport,
        slots,
        sc,
        lanes,
        tokens,
        record_journal,
        graphs,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_batched_lanes_with_taps(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &mut [NemoChonkState],
    sc: &mut NemoChonkScratch,
    lanes: &[BatchedLaneDesc],
    tokens: &[i32],
    record_journal: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    df2_taps: Option<Df2TapSpec<'_>>,
) -> Result<()> {
    forward_trunk_batched_lanes_with_taps_ex(
        k,
        model,
        xport,
        slots,
        sc,
        lanes,
        tokens,
        record_journal,
        graphs,
        df2_taps,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_batched_lanes_with_taps_ex(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &mut [NemoChonkState],
    sc: &mut NemoChonkScratch,
    lanes: &[BatchedLaneDesc],
    tokens: &[i32],
    record_journal: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    df2_taps: Option<Df2TapSpec<'_>>,
    cs_argmax: bool,
) -> Result<()> {
    forward_trunk_batched_lanes_with_taps_w4c(
        k, model, xport, slots, sc, lanes, tokens, record_journal, graphs, df2_taps, cs_argmax,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_batched_lanes_with_taps_w4c(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &mut [NemoChonkState],
    sc: &mut NemoChonkScratch,
    lanes: &[BatchedLaneDesc],
    tokens: &[i32],
    record_journal: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
    df2_taps: Option<Df2TapSpec<'_>>,
    cs_argmax: bool,
    w4_cert: Option<&W4CertPlan>,
) -> Result<()> {
    let batch_b = lanes.len();
    let m_tot = tokens.len();
    ensure!(
        batch_b >= 1 && batch_b <= NC_MAX_VERIFY && m_tot >= 1 && m_tot <= NC_MAX_VERIFY,
        "invalid batched lanes B={batch_b} m_tot={m_tot}"
    );

    let dim = model.cfg.dim;
    let d_lat = model.cfg.moe.expert_latent_dim;
    let eps = model.cfg.norm_eps;
    let max_forget = model.cfg.wide_residual.max_forget;
    let clamp_c = model.cfg.clamped_relu2_scale;
    let kv_mode = kv_mode_id(slots[lanes[0].slot_idx].kv_dtype);
    let ng = sc.num_gdp;
    let nd = sc.num_dsa;

    // Build compact pointer & index tables for all layers in one shot!
    let mut row_starts = [0i32; NC_MAX_VERIFY];
    let mut row_lens = [0i32; NC_MAX_VERIFY];
    let mut row_lane = [0i32; NC_MAX_VERIFY];
    let mut row_pos = [0i32; NC_MAX_VERIFY];
    let mut max_slen = 0usize;
    let mut min_slen = usize::MAX;
    let mut any_sparse = false;
    for (b, ln) in lanes.iter().enumerate() {
        row_starts[b] = ln.row_start as i32;
        row_lens[b] = ln.row_len as i32;
        let base_pos = slots[ln.slot_idx].seq_len;
        for lt in 0..ln.row_len {
            let t = ln.row_start + lt;
            row_lane[t] = b as i32;
            let pos = base_pos + lt;
            row_pos[t] = pos as i32;
            max_slen = max_slen.max(pos + 1);
            min_slen = min_slen.min(pos + 1);
            if pos + 1 > model.cfg.dsa.topk {
                any_sparse = true;
            }
        }
    }
    let all_sparse = any_sparse && min_slen > model.cfg.dsa.topk;

    let mut gdp_s = vec![0u64; ng.max(1) * NC_MAX_VERIFY];
    let mut gdp_cq = vec![0u64; ng.max(1) * NC_MAX_VERIFY];
    let mut gdp_ck = vec![0u64; ng.max(1) * NC_MAX_VERIFY];
    let mut gdp_cv = vec![0u64; ng.max(1) * NC_MAX_VERIFY];
    let mut gdp_fr = vec![0u64; ng.max(1) * NC_MAX_VERIFY];
    for gi in 0..ng {
        for (b, ln) in lanes.iter().enumerate() {
            let st = &slots[ln.slot_idx];
            gdp_s[gi * NC_MAX_VERIFY + b] = st.gdp_state_ptr(gi);
            gdp_cq[gi * NC_MAX_VERIFY + b] = st.gdp_conv_q_ptr(gi);
            gdp_ck[gi * NC_MAX_VERIFY + b] = st.gdp_conv_k_ptr(gi);
            gdp_cv[gi * NC_MAX_VERIFY + b] = st.gdp_conv_v_ptr(gi);
            gdp_fr[gi * NC_MAX_VERIFY + b] = st.frontier.as_ref().map_or(0, |fr| fr.ring_ptr(gi));
        }
    }
    let mut dsa_kv = vec![0u64; nd.max(1) * NC_MAX_VERIFY];
    let mut dsa_ix = vec![0u64; nd.max(1) * NC_MAX_VERIFY];
    let mut dsa_pb = vec![0u64; nd.max(1) * NC_MAX_VERIFY];
    for di in 0..nd {
        for (b, ln) in lanes.iter().enumerate() {
            let lc = &slots[ln.slot_idx].dsa_layers[di];
            dsa_kv[di * NC_MAX_VERIFY + b] = lc.kv_ptr();
            dsa_ix[di * NC_MAX_VERIFY + b] = lc.idx_k_ptr();
            dsa_pb[di * NC_MAX_VERIFY + b] = lc.idx_pb_ptr();
        }
    }

    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.tok_ids), tokens)?;
        up.push_slice(dp(&sc.batch_row_starts), &row_starts[..batch_b])?;
        up.push_slice(dp(&sc.batch_row_lens), &row_lens[..batch_b])?;
        up.push_slice(dp(&sc.batch_row_lane), &row_lane[..m_tot])?;
        up.push_slice(dp(&sc.batch_row_pos), &row_pos[..m_tot])?;
        if ng > 0 {
            up.push_slice(dp(&sc.batch_gdp_state_ptrs), &gdp_s)?;
            up.push_slice(dp(&sc.batch_gdp_cq_ptrs), &gdp_cq)?;
            up.push_slice(dp(&sc.batch_gdp_ck_ptrs), &gdp_ck)?;
            up.push_slice(dp(&sc.batch_gdp_cv_ptrs), &gdp_cv)?;
            up.push_slice(dp(&sc.batch_gdp_fr_ptrs), &gdp_fr)?;
        }
        if nd > 0 {
            up.push_slice(dp(&sc.batch_dsa_kv_ptrs), &dsa_kv)?;
            up.push_slice(dp(&sc.batch_dsa_idx_ptrs), &dsa_ix)?;
            up.push_slice(dp(&sc.batch_dsa_pb_ptrs), &dsa_pb)?;
        }
        if let Some(w4c) = w4_cert {
            up.push_slice(dp(&sc.w4c_row_delta), &w4c.row_deltas[..m_tot])?;
            up.push_slice(dp(&sc.w4c_row_topk), &w4c.row_topks[..m_tot])?;
            if w4c.has_pen {
                up.push_slice(dp(&sc.vp_hist_ptrs), &w4c.lane_hist_ptrs[..batch_b])?;
                up.push_slice(dp(&sc.vp_rep_pens), &w4c.lane_rep_pen[..batch_b])?;
                up.push_slice(dp(&sc.vp_freq_pens), &w4c.lane_freq_pen[..batch_b])?;
                up.push_slice(dp(&sc.vp_pres_pens), &w4c.lane_pres_pen[..batch_b])?;
            }
        }
        up.commit()?;
    }

    let raw_shared = common_shared_prefix_pages(slots, lanes);
    let idx_prune = any_sparse
        && max_slen >= DSA_IDX_PRUNE_MIN_SEQ
        && (raw_shared == 0 || batch_b <= 8 || max_slen >= 2 * raw_shared);
    let shared_prefix = if idx_prune && batch_b <= 2 { 0 } else { raw_shared };
    let tap_mode_id: u8 = df2_taps.map_or(0, |ts| ts.kind as u8);
    let w4c_mode: u8 = w4_cert.map_or(0, |p| if p.has_pen { 2 } else { 1 });
    let key = NcGraphKey::BatchedTrunk {
        m_tot,
        batch_b,
        any_sparse,
        all_sparse,
        record_journal,
        idx_prune,
        shared_prefix,
        df2_taps: tap_mode_id,
        cs_argmax,
        w4_cert: w4c_mode,
    };
    let run_full_lm = !cs_argmax && w4_cert.is_none();
    run_batched_graphed(k, graphs, key, || {
        forward_trunk_batched_lanes_body_ex(
            k,
            model,
            xport,
            sc,
            batch_b,
            m_tot,
            kv_mode,
            any_sparse,
            all_sparse,
            idx_prune,
            shared_prefix,
            record_journal,
            df2_taps,
            run_full_lm,
            false,
        )?;
        if let Some(w4c) = w4_cert {
            run_w4cert_lm_head(k, model, sc, m_tot, w4c.has_pen, 0)?;
        } else if cs_argmax {
            run_cs_greedy_argmax(k, model, xport, sc, m_tot)?;
        }
        Ok(())
    })?;
    for ln in lanes {
        let pos0 = slots[ln.slot_idx].seq_len;
        slots[ln.slot_idx].seq_len += ln.row_len;
        if let Some(fr) = slots[ln.slot_idx].frontier.as_mut() {
            fr.advance(pos0, ln.row_len);
        }
        if !record_journal {
            slots[ln.slot_idx].frontier_after_commit(&k.dev, k)?;
        }
    }
    Ok(())
}

/// Packed Multi-Prompt Batched Prefill Pass (`ST-PF-026` / `ST-PF-018`):
/// runs ONE 40/52-block weight sweep over `m_tot` concatenated uncached prefill tokens across
/// `1..=32` lanes (`m_tot <= min(sc.max_m, sc.dsa_partial_rows)` when dense & non-Helix, `sc.helix_m_cap` on Helix, `32`
/// when any lane is in the sparse regime), optionally gathering finished lanes' tail `h_final` rows
/// into `[0..done_lanes.len())` and running ONE batched `lm_head_f32`!
#[allow(clippy::too_many_arguments)]
pub fn forward_trunk_batched_lanes_prefill(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &mut [NemoChonkState],
    sc: &mut NemoChonkScratch,
    lanes: &[BatchedLaneDesc],
    tokens: &[i32],
    done_lane_indices: &[usize],
    df2_taps: Option<Df2TapSpec<'_>>,
) -> Result<()> {
    let batch_b = lanes.len();
    let m_tot = tokens.len();
    ensure!(batch_b >= 1 && batch_b <= NC_MAX_VERIFY, "invalid packed prefill B={batch_b}");
    ensure!(done_lane_indices.len() <= batch_b, "done_lane_indices OOB");

    let dim = model.cfg.dim;
    let kv_mode = kv_mode_id(slots[lanes[0].slot_idx].kv_dtype);
    let ng = sc.num_gdp;
    let nd = sc.num_dsa;

    let mut row_starts = [0i32; NC_MAX_VERIFY];
    let mut row_lens = [0i32; NC_MAX_VERIFY];
    let mut row_lane = vec![0i32; m_tot];
    let mut row_pos = vec![0i32; m_tot];
    let mut max_slen = 0usize;
    let mut min_slen = usize::MAX;
    let mut any_sparse = false;
    for (b, ln) in lanes.iter().enumerate() {
        row_starts[b] = ln.row_start as i32;
        row_lens[b] = ln.row_len as i32;
        let base_pos = slots[ln.slot_idx].seq_len;
        for lt in 0..ln.row_len {
            let t = ln.row_start + lt;
            row_lane[t] = b as i32;
            let pos = base_pos + lt;
            row_pos[t] = pos as i32;
            max_slen = max_slen.max(pos + 1);
            min_slen = min_slen.min(pos + 1);
            if pos + 1 > model.cfg.dsa.topk {
                any_sparse = true;
            }
        }
    }
    let all_sparse = any_sparse && min_slen > model.cfg.dsa.topk;
    let m_cap = if any_sparse {
        NC_MAX_VERIFY
    } else if sc.helix_world > 1 {
        sc.helix_m_cap
    } else {
        sc.max_m.min(sc.dsa_partial_rows)
    };
    ensure!(
        m_tot >= 1 && m_tot <= m_cap,
        "packed prefill m_tot={m_tot} > cap={m_cap} (any_sparse={any_sparse})"
    );

    let mut gdp_s = vec![0u64; ng.max(1) * NC_MAX_VERIFY];
    let mut gdp_cq = vec![0u64; ng.max(1) * NC_MAX_VERIFY];
    let mut gdp_ck = vec![0u64; ng.max(1) * NC_MAX_VERIFY];
    let mut gdp_cv = vec![0u64; ng.max(1) * NC_MAX_VERIFY];
    let mut gdp_fr = vec![0u64; ng.max(1) * NC_MAX_VERIFY];
    for gi in 0..ng {
        for (b, ln) in lanes.iter().enumerate() {
            let st = &slots[ln.slot_idx];
            gdp_s[gi * NC_MAX_VERIFY + b] = st.gdp_state_ptr(gi);
            gdp_cq[gi * NC_MAX_VERIFY + b] = st.gdp_conv_q_ptr(gi);
            gdp_ck[gi * NC_MAX_VERIFY + b] = st.gdp_conv_k_ptr(gi);
            gdp_cv[gi * NC_MAX_VERIFY + b] = st.gdp_conv_v_ptr(gi);
            gdp_fr[gi * NC_MAX_VERIFY + b] = st.frontier.as_ref().map_or(0, |fr| fr.ring_ptr(gi));
        }
    }
    let mut dsa_kv = vec![0u64; nd.max(1) * NC_MAX_VERIFY];
    let mut dsa_ix = vec![0u64; nd.max(1) * NC_MAX_VERIFY];
    let mut dsa_pb = vec![0u64; nd.max(1) * NC_MAX_VERIFY];
    for di in 0..nd {
        for (b, ln) in lanes.iter().enumerate() {
            let lc = &slots[ln.slot_idx].dsa_layers[di];
            dsa_kv[di * NC_MAX_VERIFY + b] = lc.kv_ptr();
            dsa_ix[di * NC_MAX_VERIFY + b] = lc.idx_k_ptr();
            dsa_pb[di * NC_MAX_VERIFY + b] = lc.idx_pb_ptr();
        }
    }

    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.tok_ids), tokens)?;
        up.push_slice(dp(&sc.batch_row_starts), &row_starts[..batch_b])?;
        up.push_slice(dp(&sc.batch_row_lens), &row_lens[..batch_b])?;
        up.push_slice(dp(&sc.batch_row_lane), &row_lane[..m_tot])?;
        up.push_slice(dp(&sc.batch_row_pos), &row_pos[..m_tot])?;
        if ng > 0 {
            up.push_slice(dp(&sc.batch_gdp_state_ptrs), &gdp_s)?;
            up.push_slice(dp(&sc.batch_gdp_cq_ptrs), &gdp_cq)?;
            up.push_slice(dp(&sc.batch_gdp_ck_ptrs), &gdp_ck)?;
            up.push_slice(dp(&sc.batch_gdp_cv_ptrs), &gdp_cv)?;
            up.push_slice(dp(&sc.batch_gdp_fr_ptrs), &gdp_fr)?;
        }
        if nd > 0 {
            up.push_slice(dp(&sc.batch_dsa_kv_ptrs), &dsa_kv)?;
            up.push_slice(dp(&sc.batch_dsa_idx_ptrs), &dsa_ix)?;
            up.push_slice(dp(&sc.batch_dsa_pb_ptrs), &dsa_pb)?;
        }
        up.commit()?;
    }

    let raw_shared = common_shared_prefix_pages(slots, lanes);
    let idx_prune = any_sparse
        && max_slen >= DSA_IDX_PRUNE_MIN_SEQ
        && (raw_shared == 0 || batch_b <= 8 || max_slen >= 2 * raw_shared);
    let shared_prefix = if idx_prune && batch_b <= 2 { 0 } else { raw_shared };
    forward_trunk_batched_lanes_body_ex(
        k,
        model,
        xport,
        sc,
        batch_b,
        m_tot,
        kv_mode,
        any_sparse,
        all_sparse,
        idx_prune,
        shared_prefix,
        false,
        df2_taps,
        false,
        done_lane_indices.is_empty() && df2_taps.is_none() && model.mtp.is_none(),
    )?;

    if !done_lane_indices.is_empty() {
        let mut src_rows = Vec::with_capacity(done_lane_indices.len());
        for &bi in done_lane_indices {
            let ln = &lanes[bi];
            let tail_row = ln.row_start + ln.row_len - 1;
            save_h_final_row_to_slot(k, &slots[ln.slot_idx], sc, tail_row)?;
            src_rows.push(tail_row);
        }
        // Gather finished lanes' tail rows into `sc.x_attn` rather than compacting `sc.h_final`
        // in place so full `[0..m_tot)` `sc.h_final` (and `sc.mtp_h_fused`) stays intact for MTP KV priming.
        for (dst_i, &src_row) in src_rows.iter().enumerate() {
            let dst = dp(&sc.x_attn) + (dst_i * dim * 2) as u64;
            let src = dp(&sc.h_final) + (src_row * dim * 2) as u64;
            k.ptx.dtod_async(dst, src, dim * 2)?;
        }
        k.lm_head_f32(&model.output, dp(&sc.x_attn), dp(&sc.logits_f32), src_rows.len())?;
    }

    for ln in lanes {
        let pos0 = slots[ln.slot_idx].seq_len;
        let ltoks = &tokens[ln.row_start..ln.row_start + ln.row_len];
        slots[ln.slot_idx].record_page_sigs(pos0, ltoks);
        slots[ln.slot_idx].seq_len += ln.row_len;
        if let Some(fr) = slots[ln.slot_idx].frontier.as_mut() {
            fr.advance(pos0, ln.row_len);
        }
        slots[ln.slot_idx].frontier_after_commit(&k.dev, k)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn forward_trunk_batched_lanes_body(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    sc: &mut NemoChonkScratch,
    batch_b: usize,
    m_tot: usize,
    kv_mode: i32,
    any_sparse: bool,
    all_sparse: bool,
    idx_prune: bool,
    shared_prefix: usize,
    record_journal: bool,
    df2_taps: Option<Df2TapSpec<'_>>,
) -> Result<()> {
    forward_trunk_batched_lanes_body_ex(
        k,
        model,
        xport,
        sc,
        batch_b,
        m_tot,
        kv_mode,
        any_sparse,
        all_sparse,
        idx_prune,
        shared_prefix,
        record_journal,
        df2_taps,
        true,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_trunk_batched_lanes_body_ex(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    sc: &mut NemoChonkScratch,
    batch_b: usize,
    m_tot: usize,
    kv_mode: i32,
    any_sparse: bool,
    all_sparse: bool,
    idx_prune: bool,
    shared_prefix: usize,
    record_journal: bool,
    df2_taps: Option<Df2TapSpec<'_>>,
    run_lm_head: bool,
    skip_tail_ffn: bool,
) -> Result<()> {
    let dim = model.cfg.dim;
    let d_lat = model.cfg.moe.expert_latent_dim;
    let eps = model.cfg.norm_eps;
    let max_forget = model.cfg.wide_residual.max_forget;
    let clamp_c = model.cfg.clamped_relu2_scale;

    k.embed_gather_bf16(
        model.tok_embeddings.device_ptr_u64(),
        dp(&sc.tok_ids),
        dp(&sc.r_wide),
        m_tot,
        dim,
        model.cfg.vocab_size,
        3,
    )?;

    let tp_dist = xport.world > 1;
    let bf16_wire = tp_dist && xport.supports_bf16_native();

    let n_blocks = model.blocks.len();
    let mut consumer_primed = false;
    for (li, blk) in model.blocks.iter().enumerate() {
        let is_last_skip = skip_tail_ffn && li + 1 == n_blocks;
        if !consumer_primed {
            let cons = if is_last_skip {
                block_attn_consumer_only(blk, sc)
            } else {
                block_attn_consumer(blk, sc)
            };
            apply_wide_consumer(k, sc, cons, m_tot, dim, eps)?;
        }
        consumer_primed = false;
        emit_df2_pre_mixer_tap(k, sc, blk.mixer_ckpt_idx, m_tot, dim, df2_taps)?;
        emit_mtp3t_pre_mixer_tap(k, model, sc, blk.block_idx, m_tot, dim, eps)?;

        let is_shortcut_moe = matches!(blk.ffn, FfnDev::ShortcutMoe { .. });
        let use_bf16_attn_ar = bf16_wire && !is_shortcut_moe;
        let (u_attn_ptr, u_attn_f32) = if tp_dist && !use_bf16_attn_ar {
            (dp(&sc.ar_f32), true)
        } else {
            (dp(&sc.u_attn), false)
        };
        let can_fork = match &blk.ffn {
            FfnDev::ShortcutMoe { moe, .. } => {
                m_tot <= 32
                    && !is_last_skip
                    && !matches!(
                        moe.down_proj,
                        crate::nemochonk::gpu::weights::NemoChonkDenseDev::Bf16 { .. }
                    )
            }
            _ => false,
        };

        let moe_li = model.cfg.blocks[li].moe_idx;
        if can_fork {
            if let FfnDev::ShortcutMoe { moe, .. } = &blk.ffn {
                let z_dst = if tp_dist {
                    dp(&sc.ar_f32) + (m_tot * dim * 4) as u64
                } else {
                    dp(&sc.moe_z_f32)
                };
                k.run_on_side(|| {
                    run_routed_experts_local(k, model, moe, dp(&sc.x_sc), z_dst, sc, m_tot, record_journal, moe_li)
                })?;
            }
        }

        match &blk.mixer {
            MixerDev::Gdp(gdp) => {
                run_gdp_mixer_batched(
                    k,
                    model,
                    gdp,
                    blk.gdp_idx.expect("gdp_idx"),
                    dp(&sc.x_attn),
                    u_attn_ptr,
                    u_attn_f32,
                    sc,
                    m_tot,
                    batch_b,
                    record_journal,
                )?;
            }
            MixerDev::Dsa(dsa) => {
                run_dsa_mixer_batched(
                    k,
                    model,
                    dsa,
                    Some(xport),
                    blk.dsa_idx.expect("dsa_idx"),
                    kv_mode,
                    model.cfg.dsa.n_heads,
                    model.cfg.dsa.topk,
                    model.cfg.dsa.norm_eps,
                    dp(&sc.x_attn),
                    u_attn_ptr,
                    u_attn_f32,
                    sc,
                    batch_b,
                    m_tot,
                    any_sparse,
                    all_sparse,
                    idx_prune,
                    shared_prefix,
                    can_fork,
                )?;
            }
        }

        if skip_tail_ffn && li + 1 == n_blocks {
            break;
        }

        if let FfnDev::ShortcutMoe {
            conn,
            ffn_norm,
            moe,
            ..
        } = &blk.ffn
        {
            if can_fork {
                k.join_side()?;
            } else {
                let z_dst = if tp_dist {
                    dp(&sc.ar_f32) + (m_tot * dim * 4) as u64
                } else {
                    dp(&sc.moe_z_f32)
                };
                run_routed_experts_local(k, model, moe, dp(&sc.x_sc), z_dst, sc, m_tot, record_journal, moe_li)?;
            }
            if tp_dist {
                if m_tot <= 32 {
                    let _ = k.l2_prefetch_dense(&moe.up_proj, 4 * 1024 * 1024);
                    let _ = k.l2_prefetch_dense(&moe.shared_w1, 4 * 1024 * 1024);
                }
                xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m_tot * (dim + d_lat))?;
                k.wide_write_f32(
                    dp(&sc.r_wide),
                    dp(&sc.ar_f32),
                    0,
                    dp(&blk.attn_conn.write_logit),
                    dp(&blk.attn_conn.retention_logit),
                    m_tot,
                    dim,
                    max_forget,
                )?;
                let z_shard_ptr = dp(&sc.moe_z_norm) + (model.shard.lat_i0 * 2) as u64;
                if bf16_wire {
                    if can_fork {
                        k.run_on_side(|| {
                            k.rmsnorm_f32_to_bf16(
                                dp(&sc.ar_f32) + (m_tot * dim * 4) as u64,
                                dp(&moe.routed_norm),
                                dp(&sc.moe_z_norm),
                                m_tot,
                                d_lat,
                                eps,
                            )?;
                            k.dense_gemm(&moe.up_proj, z_shard_ptr, dp(&sc.u_routed), m_tot, d_lat)
                        })?;
                    } else {
                        k.rmsnorm_f32_to_bf16(
                            dp(&sc.ar_f32) + (m_tot * dim * 4) as u64,
                            dp(&moe.routed_norm),
                            dp(&sc.moe_z_norm),
                            m_tot,
                            d_lat,
                            eps,
                        )?;
                        k.dense_gemm(&moe.up_proj, z_shard_ptr, dp(&sc.u_routed), m_tot, d_lat)?;
                    }
                    k.wide_read_norm(
                        dp(&sc.r_wide),
                        dp(&conn.read_logit),
                        dp(ffn_norm),
                        dp(&sc.x_attn),
                        m_tot,
                        dim,
                        eps,
                    )?;
                    k.dense_gemm_relu2(&moe.shared_w1, dp(&sc.x_attn), dp(&sc.ffn_h), m_tot, dim, clamp_c)?;
                    run_dense_w2(
                        k,
                        &moe.shared_w2,
                        moe.shared_w2_col.as_ref(),
                        dp(&sc.ffn_h),
                        dp(&sc.u_shared),
                        m_tot,
                        model.shard.sh_ns,
                        dim,
                        false,
                        false,
                    )?;
                    if can_fork {
                        k.join_side()?;
                    }
                    consumer_primed = finish_bf16_write_and_next_consumer(
                        k,
                        xport,
                        dp(&sc.r_wide),
                        dp(&sc.u_routed),
                        dp(&sc.u_shared),
                        conn,
                        next_trunk_consumer(model, sc, li),
                        next_trunk_prefetch_weight(model, li),
                        m_tot,
                        dim,
                        max_forget,
                        eps,
                    )?;
                } else {
                    k.rmsnorm_f32_to_bf16(
                        dp(&sc.ar_f32) + (m_tot * dim * 4) as u64,
                        dp(&moe.routed_norm),
                        dp(&sc.moe_z_norm),
                        m_tot,
                        d_lat,
                        eps,
                    )?;
                    k.dense_gemm_f32(&moe.up_proj, z_shard_ptr, dp(&sc.ar_f32), m_tot, d_lat, false)?;
                    k.wide_read_norm(
                        dp(&sc.r_wide),
                        dp(&conn.read_logit),
                        dp(ffn_norm),
                        dp(&sc.x_attn),
                        m_tot,
                        dim,
                        eps,
                    )?;
                    k.dense_gemm_relu2(&moe.shared_w1, dp(&sc.x_attn), dp(&sc.ffn_h), m_tot, dim, clamp_c)?;
                    run_dense_w2(
                        k,
                        &moe.shared_w2,
                        moe.shared_w2_col.as_ref(),
                        dp(&sc.ffn_h),
                        dp(&sc.ar_f32),
                        m_tot,
                        model.shard.sh_ns,
                        dim,
                        true,
                        true,
                    )?;
                    xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m_tot * dim)?;
                    k.wide_write_f32(
                        dp(&sc.r_wide),
                        dp(&sc.ar_f32),
                        0,
                        dp(&conn.write_logit),
                        dp(&conn.retention_logit),
                        m_tot,
                        dim,
                        max_forget,
                    )?;
                }
            } else {
                k.wide_write(
                    dp(&sc.r_wide),
                    dp(&sc.u_attn),
                    0,
                    dp(&blk.attn_conn.write_logit),
                    dp(&blk.attn_conn.retention_logit),
                    m_tot,
                    dim,
                    max_forget,
                )?;
                if can_fork {
                    k.run_on_side(|| {
                        k.dense_gemm(&moe.up_proj, dp(&sc.moe_z_norm), dp(&sc.u_routed), m_tot, d_lat)
                    })?;
                } else {
                    k.dense_gemm(&moe.up_proj, dp(&sc.moe_z_norm), dp(&sc.u_routed), m_tot, d_lat)?;
                }
                k.wide_read_norm(
                    dp(&sc.r_wide),
                    dp(&conn.read_logit),
                    dp(ffn_norm),
                    dp(&sc.x_attn),
                    m_tot,
                    dim,
                    eps,
                )?;
                k.dense_gemm_relu2(&moe.shared_w1, dp(&sc.x_attn), dp(&sc.ffn_h), m_tot, dim, clamp_c)?;
                run_dense_w2(
                    k,
                    &moe.shared_w2,
                    moe.shared_w2_col.as_ref(),
                    dp(&sc.ffn_h),
                    dp(&sc.u_shared),
                    m_tot,
                    model.shard.sh_ns,
                    dim,
                    false,
                    false,
                )?;
                if can_fork {
                    k.join_side()?;
                }
                consumer_primed = finish_bf16_write_and_next_consumer(
                    k,
                    xport,
                    dp(&sc.r_wide),
                    dp(&sc.u_routed),
                    dp(&sc.u_shared),
                    conn,
                    next_trunk_consumer(model, sc, li),
                    next_trunk_prefetch_weight(model, li),
                    m_tot,
                    dim,
                    max_forget,
                    eps,
                )?;
            }
        } else {
            if tp_dist && !use_bf16_attn_ar {
                xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m_tot * dim)?;
                k.wide_write_f32(
                    dp(&sc.r_wide),
                    dp(&sc.ar_f32),
                    0,
                    dp(&blk.attn_conn.write_logit),
                    dp(&blk.attn_conn.retention_logit),
                    m_tot,
                    dim,
                    max_forget,
                )?;
                if let FfnDev::Dense { conn, ffn_norm, .. } = &blk.ffn {
                    k.wide_read_norm(
                        dp(&sc.r_wide),
                        dp(&conn.read_logit),
                        dp(ffn_norm),
                        dp(&sc.x_attn),
                        m_tot,
                        dim,
                        eps,
                    )?;
                }
            } else {
                let attn_cons = match &blk.ffn {
                    FfnDev::Dense { conn, ffn_norm, .. } => WideConsumerSpec {
                        rl_a: dp(&conn.read_logit),
                        nw_a: dp(ffn_norm),
                        out_a: dp(&sc.x_attn),
                        rl_b: 0,
                        nw_b: 0,
                        out_b: 0,
                    },
                    _ => next_trunk_consumer(model, sc, li),
                };
                let attn_pf = match &blk.ffn {
                    FfnDev::Dense { w1, .. } => Some(w1),
                    _ => next_trunk_prefetch_weight(model, li),
                };
                let primed = finish_bf16_write_and_next_consumer(
                    k,
                    xport,
                    dp(&sc.r_wide),
                    dp(&sc.u_attn),
                    0,
                    &blk.attn_conn,
                    attn_cons,
                    attn_pf,
                    m_tot,
                    dim,
                    max_forget,
                    eps,
                )?;
                if matches!(blk.ffn, FfnDev::Dense { .. }) {
                    if !primed {
                        apply_wide_consumer(k, sc, attn_cons, m_tot, dim, eps)?;
                    }
                } else {
                    consumer_primed = primed;
                }
            }
            if let FfnDev::Dense {
                conn,
                w1,
                w2,
                w2_col,
                ..
            } = &blk.ffn
            {
                k.dense_gemm_relu2(w1, dp(&sc.x_attn), dp(&sc.ffn_h), m_tot, dim, clamp_c)?;
                if bf16_wire || !tp_dist {
                    run_dense_w2(
                        k,
                        w2,
                        w2_col.as_ref(),
                        dp(&sc.ffn_h),
                        dp(&sc.u_shared),
                        m_tot,
                        model.shard.ff_ns,
                        dim,
                        false,
                        false,
                    )?;
                    consumer_primed = finish_bf16_write_and_next_consumer(
                        k,
                        xport,
                        dp(&sc.r_wide),
                        dp(&sc.u_shared),
                        0,
                        conn,
                        next_trunk_consumer(model, sc, li),
                        next_trunk_prefetch_weight(model, li),
                        m_tot,
                        dim,
                        max_forget,
                        eps,
                    )?;
                } else {
                    run_dense_w2(
                        k,
                        w2,
                        w2_col.as_ref(),
                        dp(&sc.ffn_h),
                        dp(&sc.ar_f32),
                        m_tot,
                        model.shard.ff_ns,
                        dim,
                        true,
                        false,
                    )?;
                    xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m_tot * dim)?;
                    k.wide_write_f32(
                        dp(&sc.r_wide),
                        dp(&sc.ar_f32),
                        0,
                        dp(&conn.write_logit),
                        dp(&conn.retention_logit),
                        m_tot,
                        dim,
                        max_forget,
                    )?;
                }
            }
        }

        emit_df2_post_block_tap_rows(k, model, sc, blk.block_idx, 0, m_tot, dim, eps, df2_taps)?;
    }

    if skip_tail_ffn {
        return Ok(());
    }
    if !consumer_primed {
        k.wide_read_norm(
            dp(&sc.r_wide),
            dp(&model.readout_logit),
            dp(&model.norm),
            dp(&sc.h_final),
            m_tot,
            dim,
            eps,
        )?;
    }
    emit_df2_final_tap(k, model, sc, m_tot, dim, df2_taps)?;
    emit_mtp3t_final_and_fuse(k, model, sc, 0, m_tot, dim, eps)?;
    if run_lm_head {
        k.lm_head_f32(&model.output, dp(&sc.h_final), dp(&sc.logits_f32), m_tot)?;
    }
    Ok(())
}

/// Check whether sampling options specify any active repetition, frequency, or presence penalty.
#[inline]
pub fn has_penalties(s: &crate::nemochonk::serve::sample::RowSampleCfg) -> bool {
    (s.repetition_penalty > 0.0 && (s.repetition_penalty - 1.0).abs() > 1e-6)
        || s.frequency_penalty.abs() > 1e-6
        || s.presence_penalty.abs() > 1e-6
}

/// Clear lazy GPU token-frequency histogram for `slot_idx` when allocated (called on slot reset/init).
pub fn sync_pen_hist_clear(k: &NemoChonkKernels, sc: &NemoChonkScratch, slot_idx: usize) -> Result<()> {
    let ptr = sc.pen_hist_ptr_opt(slot_idx);
    if ptr != 0 {
        k.hist_clear(ptr, sc.pen_hist_vn)?;
    }
    Ok(())
}

/// Increment per-slot shard GPU token-frequency histograms across active lanes in one `dma_ring` upload (`ST-SAMP-019`).
pub fn pen_hist_bump_batch(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    sc: &mut NemoChonkScratch,
    updates: &[(usize, Vec<u32>)],
) -> Result<()> {
    if updates.is_empty() {
        return Ok(());
    }
    let mut flat: Vec<i32> = Vec::new();
    let mut runs: Vec<(u64, usize, usize)> = Vec::with_capacity(updates.len());
    for (sidx, toks) in updates {
        if toks.is_empty() {
            continue;
        }
        let h_ptr = sc.ensure_pen_hist(&k.dev, *sidx)?;
        let off = flat.len();
        for &t in toks {
            flat.push(t as i32);
        }
        runs.push((h_ptr, off, toks.len()));
    }
    if flat.is_empty() {
        return Ok(());
    }
    ensure!(
        flat.len() <= sc.max_m,
        "pen_hist_bump_batch overflow len={}",
        flat.len()
    );
    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.tok_ids), &flat)?;
        up.commit()?;
    }
    let base_ptr = dp(&sc.tok_ids);
    for (h_ptr, off, cnt) in runs {
        k.hist_bump(h_ptr, base_ptr + (off * 4) as u64, cnt, model.shard.v0, model.shard.vn)?;
    }
    Ok(())
}

/// Source selection for batched MTP input hidden states (`sc.mtp_h`).
#[derive(Clone, Copy)]
enum MtpBatchedHSrc<'a> {
    /// Gather `slots[sidx].slot_h_final` per lane.
    SlotH,
    /// Reuse existing `sc.mtp_h[0..B]` from previous draft depth.
    ScratchMtpH,
    /// Gather `sc.h_final[row_idx]` per lane (`ST-SPEC-025` batched catch-up / reprime).
    GatherHFinal(&'a [i32]),
}

/// Batched 1-step bundled MoE MTP across `B <= NC_MAX_VERIFY` lanes (`ST-SPEC-013`):
/// `from_slot_h == true` gathers each lane's `slot_h_final` into `sc.mtp_h[0..B]`;
/// `from_slot_h == false` continues from previous depth's `sc.mtp_h[0..B]`.
/// When `compute_logits`, projects all `B` rows via ONE 2-bit Lloyd-Max `draft_head_f32(m=B)`
/// (or full `lm_head_f32(m=B)` if absent) into `sc.logits_f32 [B, vn]`!
#[allow(clippy::too_many_arguments)]
pub fn forward_mtp_batched_lanes(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &mut [NemoChonkState],
    sc: &mut NemoChonkScratch,
    slot_idxs: &[usize],
    tok_ids: &[i32],
    from_slot_h: bool,
    compute_logits: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
) -> Result<()> {
    let h_src = if from_slot_h {
        MtpBatchedHSrc::SlotH
    } else {
        MtpBatchedHSrc::ScratchMtpH
    };
    forward_mtp_batched_lanes_inner(
        k,
        model,
        xport,
        slots,
        sc,
        slot_idxs,
        Some(tok_ids),
        h_src,
        compute_logits,
        graphs,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_mtp_batched_lanes_inner(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &mut [NemoChonkState],
    sc: &mut NemoChonkScratch,
    slot_idxs: &[usize],
    tok_ids_opt: Option<&[i32]>,
    h_src: MtpBatchedHSrc<'_>,
    compute_logits: bool,
    graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
) -> Result<()> {
    let _mtp = model
        .mtp
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("MTP weights not loaded"))?;
    let mtp_cfg = model
        .cfg
        .mtp
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("MTP config absent"))?;
    let batch_b = slot_idxs.len();
    ensure!(
        batch_b >= 1 && batch_b <= NC_MAX_VERIFY,
        "invalid batched MTP B={batch_b}"
    );
    if let Some(toks) = tok_ids_opt {
        ensure!(toks.len() == batch_b, "batched MTP tok_ids mismatch");
    }

    let dim = model.cfg.dim;
    let nd = sc.num_dsa;

    let mut row_lane = [0i32; NC_MAX_VERIFY];
    let mut row_pos = [0i32; NC_MAX_VERIFY];
    let mut row_starts = [0i32; NC_MAX_VERIFY];
    let mut kv_ptrs = [0u64; NC_MAX_VERIFY];
    let mut ix_ptrs = [0u64; NC_MAX_VERIFY];
    let mut pb_ptrs = [0u64; NC_MAX_VERIFY];
    let mut any_sparse = false;
    for (b, &sidx) in slot_idxs.iter().enumerate() {
        let pos = slots[sidx].mtp_seq_len;
        let mc = slots[sidx]
            .mtp_cache
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("slot {sidx} MTP cache absent"))?;
        row_lane[b] = b as i32;
        row_pos[b] = pos as i32;
        row_starts[b] = b as i32;
        kv_ptrs[b] = mc.kv_ptr();
        ix_ptrs[b] = mc.idx_k_ptr();
        pb_ptrs[b] = mc.idx_pb_ptr();
        if pos + 1 > mtp_cfg.dsa.topk {
            any_sparse = true;
        }
    }
    let need_reprime = !matches!(h_src, MtpBatchedHSrc::ScratchMtpH);
    let mut h_ptrs = [0u64; NC_MAX_VERIFY];
    let mut src_rows = [0i32; NC_MAX_VERIFY];
    let use_3tap = model.has_mtp_3tap();
    match h_src {
        MtpBatchedHSrc::SlotH => {
            for (b, &sidx) in slot_idxs.iter().enumerate() {
                h_ptrs[b] = if use_3tap {
                    dp(&slots[sidx].slot_h_mtp)
                } else {
                    dp(&slots[sidx].slot_h_final)
                };
                src_rows[b] = -((b as i32) + 1);
            }
        }
        MtpBatchedHSrc::GatherHFinal(rows) => {
            ensure!(rows.len() == batch_b, "GatherHFinal len mismatch");
            src_rows[..batch_b].copy_from_slice(rows);
        }
        MtpBatchedHSrc::ScratchMtpH => {}
    }

    {
        let row_lens = [1i32; NC_MAX_VERIFY];
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        if let Some(toks) = tok_ids_opt {
            up.push_slice(dp(&sc.tok_ids), toks)?;
        }
        if need_reprime {
            if matches!(h_src, MtpBatchedHSrc::SlotH) {
                up.push_slice(dp(&sc.vp_slot_h_ptrs), &h_ptrs[..batch_b])?;
            }
            up.push_slice(dp(&sc.reprime_src_rows), &src_rows[..batch_b])?;
        }
        up.push_slice(dp(&sc.batch_row_lane), &row_lane[..batch_b])?;
        up.push_slice(dp(&sc.batch_row_pos), &row_pos[..batch_b])?;
        up.push_slice(dp(&sc.batch_row_lens), &row_lens[..batch_b])?;
        up.push_slice(dp(&sc.batch_row_starts), &row_starts[..batch_b])?;
        up.push_slice(sc.batch_dsa_kv_ptrs_layer(nd), &kv_ptrs[..batch_b])?;
        up.push_slice(sc.batch_dsa_idx_ptrs_layer(nd), &ix_ptrs[..batch_b])?;
        up.push_slice(sc.batch_dsa_pb_ptrs_layer(nd), &pb_ptrs[..batch_b])?;
        up.commit()?;
    }

    if need_reprime {
        let h_gather_base = if use_3tap {
            sc.mtp_h_fused.as_ref().map_or(dp(&sc.h_final), dp)
        } else {
            dp(&sc.h_final)
        };
        k.gather_reprime_h_bf16(
            h_gather_base,
            dp(&sc.vp_slot_h_ptrs),
            dp(&sc.reprime_src_rows),
            dp(&sc.mtp_h),
            batch_b,
            dim,
        )?;
    }

    let key = NcGraphKey::BatchedMtp {
        batch_b,
        any_sparse,
        compute_logits,
    };
    run_batched_graphed(k, graphs, key, || {
        forward_mtp_batched_lanes_body(
            k,
            model,
            xport,
            sc,
            batch_b,
            any_sparse,
            compute_logits,
        )
    })?;
    for &sidx in slot_idxs {
        slots[sidx].mtp_seq_len += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn forward_mtp_batched_lanes_body(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    sc: &mut NemoChonkScratch,
    batch_b: usize,
    any_sparse: bool,
    compute_logits: bool,
) -> Result<()> {
    let mtp = model
        .mtp
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("MTP weights not loaded"))?;
    let mtp_cfg = model
        .cfg
        .mtp
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("MTP config absent"))?;
    let dim = model.cfg.dim;
    let d_lat = model.cfg.moe.expert_latent_dim;
    let eps = model.cfg.norm_eps;
    let clamp_c = model.cfg.clamped_relu2_scale;
    let tp_dist = xport.world > 1;
    let nd = sc.num_dsa;

    k.embed_gather_bf16(
        model.tok_embeddings.device_ptr_u64(),
        dp(&sc.tok_ids),
        dp(&sc.u_attn),
        batch_b,
        dim,
        model.cfg.vocab_size,
        1,
    )?;
    k.mtp_concat_norm_bf16(
        dp(&sc.u_attn),
        dp(&sc.mtp_h),
        dp(&mtp.norm_e),
        dp(&mtp.norm_h),
        dp(&sc.mtp_concat),
        batch_b,
        dim,
        eps,
    )?;
    k.dense_gemm(&mtp.linear, dp(&sc.mtp_concat), dp(&sc.mtp_x), batch_b, 2 * dim)?;

    k.rmsnorm_bf16(dp(&sc.mtp_x), dp(&mtp.attention_norm), dp(&sc.x_attn), batch_b, dim, eps)?;
    if !compute_logits {
        let dsa_hn = model.shard.dsa_hn;
        let qkv_stride = (dsa_hn + 2) * 256;
        k.dense_gemm(&mtp.dsa.w_qkv, dp(&sc.x_attn), dp(&sc.dsa_qkv), batch_b, dim)?;
        let q_ptr = dp(&sc.dsa_qkv);
        let k_ptr = q_ptr + (dsa_hn * 256 * 2) as u64;
        let v_ptr = k_ptr + (256 * 2) as u64;
        let k_idx_ptr = if let Some(ref idx_w) = mtp.dsa.indexer {
            k.dense_gemm(&idx_w.wk, dp(&sc.x_attn), dp(&sc.dsa_idx_k_raw), batch_b, dim)?;
            k.layernorm_bf16(
                dp(&sc.dsa_idx_k_raw),
                dp(&idx_w.k_norm_w),
                dp(&idx_w.k_norm_b),
                dp(&sc.dsa_idx_k_norm),
                batch_b,
                128,
                mtp_cfg.dsa.norm_eps,
            )?;
            dp(&sc.dsa_idx_k_norm)
        } else {
            0u64
        };
        let kv_ptrs = sc.batch_dsa_kv_ptrs_layer(nd);
        let idx_ptrs = sc.batch_dsa_idx_ptrs_layer(nd);
        let pb_ptrs = sc.batch_dsa_pb_ptrs_layer(nd);
        k.dsa_kv_write_batched(
            k_ptr,
            v_ptr,
            k_idx_ptr,
            kv_ptrs,
            idx_ptrs,
            dp(&sc.batch_row_lane),
            dp(&sc.batch_row_pos),
            batch_b,
            1, // exact BF16 KV for MTP
            qkv_stride,
            qkv_stride,
        )?;
        if mtp.dsa.indexer.is_some() {
            k.dsa_page_bounds_build_batched(
                idx_ptrs,
                pb_ptrs,
                dp(&sc.batch_row_starts),
                dp(&sc.batch_row_pos),
                batch_b, // one row per lane
                batch_b,
                sc.idx_max_pages,
            )?;
        }
        return Ok(());
    }

    let bf16_wire = tp_dist && xport.supports_bf16_native();
    let (u_attn_ptr, u_attn_f32) = if tp_dist && !bf16_wire {
        (dp(&sc.ar_f32), true)
    } else {
        (dp(&sc.u_attn), false)
    };
    run_dsa_mixer_batched(
        k,
        model,
        &mtp.dsa,
        None,
        nd,
        1, // exact BF16 KV for MTP
        mtp_cfg.dsa.n_heads,
        mtp_cfg.dsa.topk,
        mtp_cfg.dsa.norm_eps,
        dp(&sc.x_attn),
        u_attn_ptr,
        u_attn_f32,
        sc,
        batch_b,
        batch_b,
        any_sparse,
        false,
        false,
        0,
        false,
    )?;

    run_mtp_ffn_tail(
        k,
        model,
        xport,
        mtp,
        mtp_cfg,
        sc,
        batch_b,
        true,
        dp(&sc.u_attn),
        dp(&sc.mtp_h),
        None,
    )?;
    if compute_logits {
        if let Some(ref dh) = model.draft_head {
            k.draft_head_f32(dh, dp(&sc.mtp_h), dp(&sc.logits_f32), batch_b)?;
        } else {
            k.lm_head_f32(&model.output, dp(&sc.mtp_h), dp(&sc.logits_f32), batch_b)?;
        }
    }
    Ok(())
}

/// Shared MTP FFN / ShortcutMoE + `out_norm` tail using native BF16 RDMA AllReduce when
/// supported (`ST-TP-002`/`030`: `2x` smaller wire vs FP32), avoiding code duplication across
/// solo and batched MTP execution.
#[allow(clippy::too_many_arguments)]
fn run_mtp_ffn_tail(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    mtp: &crate::nemochonk::gpu::weights::MtpDev,
    mtp_cfg: &crate::nemochonk::config::MtpConfig,
    sc: &mut NemoChonkScratch,
    m: usize,
    _is_batched: bool,
    u_attn_bf16_ptr: u64,
    out_h_ptr: u64,
    _unused: Option<u64>,
) -> Result<()> {
    let dim = model.cfg.dim;
    let d_lat = model.cfg.moe.expert_latent_dim;
    let eps = model.cfg.norm_eps;
    let clamp_c = model.cfg.clamped_relu2_scale;
    let tp_dist = xport.world > 1;
    let bf16_wire = tp_dist && xport.supports_bf16_native();

    if mtp_cfg.shortcut_moe {
        let sc_norm = mtp
            .shortcut_pre_norm
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing mtp shortcut_moe_pre_norm"))?;
        k.rmsnorm_bf16(dp(&sc.mtp_x), dp(sc_norm), dp(&sc.x_sc), m, dim, eps)?;
        let z_dst = if tp_dist {
            dp(&sc.ar_f32) + (m * dim * 4) as u64
        } else {
            dp(&sc.moe_z_f32)
        };
        run_routed_experts_local(k, model, &mtp.moe, dp(&sc.x_sc), z_dst, sc, m, false, None)?;
        if tp_dist {
            if bf16_wire {
                let ok_attn = xport.all_reduce_bf16_native(&k.dev, k.stream(), u_attn_bf16_ptr, m * dim)?;
                ensure!(ok_attn, "mtp attn native bf16 AR unexpectedly failed");
                k.bf16_add_inplace(dp(&sc.mtp_x), u_attn_bf16_ptr, m * dim)?;
                xport.all_reduce_act(
                    &k.dev,
                    k.stream(),
                    dp(&sc.ar_f32) + (m * dim * 4) as u64,
                    m * d_lat,
                )?;
            } else {
                xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m * (dim + d_lat))?;
                k.bf16_add_f32_inplace(dp(&sc.mtp_x), dp(&sc.ar_f32), m * dim)?;
            }
            k.rmsnorm_f32_to_bf16(
                dp(&sc.ar_f32) + (m * dim * 4) as u64,
                dp(&mtp.moe.routed_norm),
                dp(&sc.moe_z_norm),
                m,
                d_lat,
                eps,
            )?;
            let z_shard_ptr = dp(&sc.moe_z_norm) + (model.shard.lat_i0 * 2) as u64;
            k.rmsnorm_bf16(dp(&sc.mtp_x), dp(&mtp.ffn_norm), dp(&sc.x_attn), m, dim, eps)?;
            k.dense_gemm_relu2(&mtp.moe.shared_w1, dp(&sc.x_attn), dp(&sc.ffn_h), m, dim, clamp_c)?;
            if bf16_wire {
                k.dense_gemm(&mtp.moe.up_proj, z_shard_ptr, dp(&sc.u_routed), m, d_lat)?;
                run_dense_w2(
                    k,
                    &mtp.moe.shared_w2,
                    mtp.moe.shared_w2_col.as_ref(),
                    dp(&sc.ffn_h),
                    dp(&sc.u_shared),
                    m,
                    model.shard.sh_ns,
                    dim,
                    false,
                    false,
                )?;
                k.bf16_add_inplace(dp(&sc.u_routed), dp(&sc.u_shared), m * dim)?;
                let ok_ffn = xport.all_reduce_bf16_native(&k.dev, k.stream(), dp(&sc.u_routed), m * dim)?;
                ensure!(ok_ffn, "mtp ffn native bf16 AR unexpectedly failed");
                k.bf16_add_inplace(dp(&sc.mtp_x), dp(&sc.u_routed), m * dim)?;
            } else {
                k.dense_gemm_f32(&mtp.moe.up_proj, z_shard_ptr, dp(&sc.ar_f32), m, d_lat, false)?;
                run_dense_w2(
                    k,
                    &mtp.moe.shared_w2,
                    mtp.moe.shared_w2_col.as_ref(),
                    dp(&sc.ffn_h),
                    dp(&sc.ar_f32),
                    m,
                    model.shard.sh_ns,
                    dim,
                    true,
                    true,
                )?;
                xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m * dim)?;
                k.bf16_add_f32_inplace(dp(&sc.mtp_x), dp(&sc.ar_f32), m * dim)?;
            }
        } else {
            k.bf16_add_inplace(dp(&sc.mtp_x), u_attn_bf16_ptr, m * dim)?;
            k.dense_gemm(&mtp.moe.up_proj, dp(&sc.moe_z_norm), dp(&sc.u_routed), m, d_lat)?;
            k.rmsnorm_bf16(dp(&sc.mtp_x), dp(&mtp.ffn_norm), dp(&sc.x_attn), m, dim, eps)?;
            k.dense_gemm_relu2(&mtp.moe.shared_w1, dp(&sc.x_attn), dp(&sc.ffn_h), m, dim, clamp_c)?;
            run_dense_w2(
                k,
                &mtp.moe.shared_w2,
                mtp.moe.shared_w2_col.as_ref(),
                dp(&sc.ffn_h),
                dp(&sc.u_shared),
                m,
                model.shard.sh_ns,
                dim,
                false,
                false,
            )?;
            k.bf16_add_inplace(dp(&sc.mtp_x), dp(&sc.u_routed), m * dim)?;
            k.bf16_add_inplace(dp(&sc.mtp_x), dp(&sc.u_shared), m * dim)?;
        }
    } else if tp_dist {
        if bf16_wire {
            let ok_attn = xport.all_reduce_bf16_native(&k.dev, k.stream(), u_attn_bf16_ptr, m * dim)?;
            ensure!(ok_attn, "mtp attn native bf16 AR unexpectedly failed");
            k.bf16_add_inplace(dp(&sc.mtp_x), u_attn_bf16_ptr, m * dim)?;
        } else {
            xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m * dim)?;
            k.bf16_add_f32_inplace(dp(&sc.mtp_x), dp(&sc.ar_f32), m * dim)?;
        }
        k.rmsnorm_bf16(dp(&sc.mtp_x), dp(&mtp.ffn_norm), dp(&sc.x_attn), m, dim, eps)?;
        run_routed_experts_local(k, model, &mtp.moe, dp(&sc.x_attn), dp(&sc.moe_z_f32), sc, m, false, None)?;
        xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.moe_z_f32), m * d_lat)?;
        k.rmsnorm_f32_to_bf16(dp(&sc.moe_z_f32), dp(&mtp.moe.routed_norm), dp(&sc.moe_z_norm), m, d_lat, eps)?;
        let z_shard_ptr = dp(&sc.moe_z_norm) + (model.shard.lat_i0 * 2) as u64;
        k.dense_gemm_relu2(&mtp.moe.shared_w1, dp(&sc.x_attn), dp(&sc.ffn_h), m, dim, clamp_c)?;
        if bf16_wire {
            k.dense_gemm(&mtp.moe.up_proj, z_shard_ptr, dp(&sc.u_routed), m, d_lat)?;
            run_dense_w2(
                k,
                &mtp.moe.shared_w2,
                mtp.moe.shared_w2_col.as_ref(),
                dp(&sc.ffn_h),
                dp(&sc.u_shared),
                m,
                model.shard.sh_ns,
                dim,
                false,
                false,
            )?;
            k.bf16_add_inplace(dp(&sc.u_routed), dp(&sc.u_shared), m * dim)?;
            let ok_ffn = xport.all_reduce_bf16_native(&k.dev, k.stream(), dp(&sc.u_routed), m * dim)?;
            ensure!(ok_ffn, "mtp ffn native bf16 AR unexpectedly failed");
            k.bf16_add_inplace(dp(&sc.mtp_x), dp(&sc.u_routed), m * dim)?;
        } else {
            k.dense_gemm_f32(&mtp.moe.up_proj, z_shard_ptr, dp(&sc.ar_f32), m, d_lat, false)?;
            run_dense_w2(
                k,
                &mtp.moe.shared_w2,
                mtp.moe.shared_w2_col.as_ref(),
                dp(&sc.ffn_h),
                dp(&sc.ar_f32),
                m,
                model.shard.sh_ns,
                dim,
                true,
                true,
            )?;
            xport.all_reduce_act(&k.dev, k.stream(), dp(&sc.ar_f32), m * dim)?;
            k.bf16_add_f32_inplace(dp(&sc.mtp_x), dp(&sc.ar_f32), m * dim)?;
        }
    } else {
        k.bf16_add_inplace(dp(&sc.mtp_x), u_attn_bf16_ptr, m * dim)?;
        k.rmsnorm_bf16(dp(&sc.mtp_x), dp(&mtp.ffn_norm), dp(&sc.x_attn), m, dim, eps)?;
        run_routed_experts_local(k, model, &mtp.moe, dp(&sc.x_attn), dp(&sc.moe_z_f32), sc, m, false, None)?;
        k.dense_gemm(&mtp.moe.up_proj, dp(&sc.moe_z_norm), dp(&sc.u_routed), m, d_lat)?;
        k.dense_gemm_relu2(&mtp.moe.shared_w1, dp(&sc.x_attn), dp(&sc.ffn_h), m, dim, clamp_c)?;
        run_dense_w2(
            k,
            &mtp.moe.shared_w2,
            mtp.moe.shared_w2_col.as_ref(),
            dp(&sc.ffn_h),
            dp(&sc.u_shared),
            m,
            model.shard.sh_ns,
            dim,
            false,
            false,
        )?;
        k.bf16_add_inplace(dp(&sc.mtp_x), dp(&sc.u_routed), m * dim)?;
        k.bf16_add_inplace(dp(&sc.mtp_x), dp(&sc.u_shared), m * dim)?;
    }
    k.rmsnorm_bf16(dp(&sc.mtp_x), dp(&mtp.out_norm), out_h_ptr, m, dim, eps)?;
    Ok(())
}

/// Batched Stage-2 exact re-rank + single 1-RTT AllGather for `batch_b` lanes after
/// `forward_mtp_batched_lanes(..., compute_logits = true)`!
pub fn draft_sample_from_rerank_batched(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    sc: &NemoChonkScratch,
    batch_b: usize,
    k_top: usize,
) -> Result<Vec<Vec<(f32, u32)>>> {
    let kk = k_top.clamp(1, 64);
    let Some(ref dh) = model.draft_head else {
        return topk64_vocab_parallel(k, model, xport, sc, batch_b, kk);
    };
    let n_cand = mtp_rerank_count(model);
    let dim = model.cfg.dim;
    let v0 = model.shard.v0;

    let use_batched_rerank =
        !matches!(model.output, crate::nemochonk::gpu::weights::NemoChonkDenseDev::Nvfp4 { .. });

    if xport.world <= 1 {
        if use_batched_rerank {
            launch_mtp_draft_shortlist_and_rerank(
                k,
                model,
                dh,
                dp(&sc.mtp_h),
                dp(&sc.logits_f32),
                dp(&sc.draft_cand_ids),
                dp(&sc.draft_cand_vals),
                dp(&sc.oov_rows),
                batch_b,
            )?;
            k.sort_rerank_top64_batch_f32(
                dp(&sc.draft_cand_ids),
                dp(&sc.draft_cand_vals),
                dp(&sc.topk_ids),
                dp(&sc.topk_vals),
                n_cand,
                kk,
                v0,
                0,
                batch_b,
            )?;
        } else {
            for b in 0..batch_b {
                let lg_b = dp(&sc.logits_f32) + (b * dh.n_valid * 4) as u64;
                let h_b = dp(&sc.mtp_h) + (b * dim * 2) as u64;
                let oov_b = dp(&sc.oov_rows) + (b * 64 * 4) as u64;
                launch_mtp_draft_shortlist_and_rerank(
                    k,
                    model,
                    dh,
                    h_b,
                    lg_b,
                    dp(&sc.draft_cand_ids),
                    dp(&sc.draft_cand_vals),
                    oov_b,
                    1,
                )?;
                k.sort_rerank_top64_f32(
                    dp(&sc.draft_cand_ids),
                    dp(&sc.draft_cand_vals),
                    dp(&sc.topk_ids) + (b * kk * 4) as u64,
                    dp(&sc.topk_vals) + (b * kk * 4) as u64,
                    n_cand,
                    kk,
                    v0,
                    0,
                )?;
            }
        }
        let mut ids = vec![0i32; batch_b * kk];
        let mut vals = vec![0f32; batch_b * kk];
        k.ptx.dtoh_async(dp(&sc.topk_ids), &mut ids)?;
        k.ptx.dtoh_async(dp(&sc.topk_vals), &mut vals)?;
        k.sync()?;
        let mut out = Vec::with_capacity(batch_b);
        for b in 0..batch_b {
            let mut row = Vec::with_capacity(kk);
            for j in 0..kk {
                let id = ids[b * kk + j];
                let val = vals[b * kk + j];
                if id >= 0 && val.is_finite() {
                    row.push((val, id as u32));
                }
            }
            out.push(row);
        }
        return Ok(out);
    }

    let world = xport.world;
    let rank = xport.rank;
    let stride_f32 = (2 * batch_b * kk).next_multiple_of(4);
    let ar_base = dp(&sc.ar_f32) + (rank * stride_f32 * 4) as u64;
    if use_batched_rerank {
        launch_mtp_draft_shortlist_and_rerank(
            k,
            model,
            dh,
            dp(&sc.mtp_h),
            dp(&sc.logits_f32),
            dp(&sc.draft_cand_ids),
            dp(&sc.draft_cand_vals),
            dp(&sc.oov_rows),
            batch_b,
        )?;
        k.sort_rerank_top64_batch_f32(
            dp(&sc.draft_cand_ids),
            dp(&sc.draft_cand_vals),
            0,
            0,
            n_cand,
            kk,
            v0,
            ar_base,
            batch_b,
        )?;
    } else {
        for b in 0..batch_b {
            let lg_b = dp(&sc.logits_f32) + (b * dh.n_valid * 4) as u64;
            let h_b = dp(&sc.mtp_h) + (b * dim * 2) as u64;
            let oov_b = dp(&sc.oov_rows) + (b * 64 * 4) as u64;
            launch_mtp_draft_shortlist_and_rerank(
                k,
                model,
                dh,
                h_b,
                lg_b,
                dp(&sc.draft_cand_ids),
                dp(&sc.draft_cand_vals),
                oov_b,
                1,
            )?;
            k.sort_rerank_top64_f32(
                dp(&sc.draft_cand_ids),
                dp(&sc.draft_cand_vals),
                0,
                0,
                n_cand,
                kk,
                v0,
                ar_base + (b * 2 * kk * 4) as u64,
            )?;
        }
    }
    let spans: Vec<(usize, usize)> = (0..world)
        .map(|rk| (rk * stride_f32 * 4, stride_f32 * 4))
        .collect();
    xport.all_gather_bytes(&k.dev, k.stream(), dp(&sc.ar_f32), &spans)?;
    let mut all = vec![0f32; world * stride_f32];
    k.ptx.dtoh_async(dp(&sc.ar_f32), &mut all)?;
    k.sync()?;
    let mut out = Vec::with_capacity(batch_b);
    for b in 0..batch_b {
        let mut row = Vec::with_capacity(world * kk);
        for rk in 0..world {
            for j in 0..kk {
                let off = rk * stride_f32 + 2 * (b * kk + j);
                let id = all[off].to_bits() as i32;
                let val = all[off + 1];
                if id >= 0 && val.is_finite() {
                    row.push((val, id as u32));
                }
            }
        }
        row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        row.truncate(kk);
        out.push(row);
    }
    Ok(out)
}

/// Output per lane returned by `gpu_verify_lanes_greedy` / `gpu_verify_lanes_vp`.
#[derive(Clone, Debug)]
pub struct GpuVerifyLaneOut {
    pub n_keep: usize,
    pub emitted: Vec<u32>,
    pub overflow: bool,
}

/// Input parameters per lane for exact on-GPU VP-TopS + SplitMix64 verify (`ST-SAMP-016`/`020`/`011`).
#[derive(Clone)]
pub struct VpLaneVerifyIn<'a> {
    pub slot_idx: usize,
    pub r0: usize,
    pub rlen: usize,
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub rep_pen: f32,
    pub freq_pen: f32,
    pub pres_pen: f32,
    pub rng_state: u64,
    pub q_dists: &'a [Vec<(u32, f32)>],
}

/// Aggregate result returned by `gpu_verify_lanes_vp`.
#[derive(Clone, Debug)]
pub struct GpuVpVerifyResult {
    pub lanes: Vec<GpuVerifyLaneOut>,
    pub rng_states: Vec<u64>,
    pub any_overflow: bool,
}

/// On-GPU exact greedy verification (`T == 0`, no penalties) across `B <= NC_MAX_VERIFY` lanes
/// with fused `slot_h_final` copy inside `nemochonk_gpu_greedy_verify_f32` (`ST-SAMP-011`).
/// Zero CPU-GPU `argmax` bounce; worker ranks `> 0` perform zero `dtoh` / `sync`!
#[allow(clippy::too_many_arguments)]
pub fn gpu_verify_lanes_greedy(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &[NemoChonkState],
    sc: &NemoChonkScratch,
    slot_indices: &[usize],
    lane_starts: &[i32],
    lane_lens: &[i32],
    verify_toks: &[i32],
) -> Result<Vec<GpuVerifyLaneOut>> {
    gpu_verify_lanes_greedy_ex(
        k,
        model,
        xport,
        slots,
        sc,
        slot_indices,
        lane_starts,
        lane_lens,
        verify_toks,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_verify_lanes_greedy_ex(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &[NemoChonkState],
    sc: &NemoChonkScratch,
    slot_indices: &[usize],
    lane_starts: &[i32],
    lane_lens: &[i32],
    verify_toks: &[i32],
    cs_precomputed: bool,
) -> Result<Vec<GpuVerifyLaneOut>> {
    let batch_b = slot_indices.len();
    let m_tot = verify_toks.len();
    ensure!(
        batch_b >= 1 && batch_b <= NC_MAX_VERIFY && m_tot >= batch_b && m_tot <= NC_MAX_VERIFY,
        "invalid gpu_verify_lanes_greedy B={batch_b} m={m_tot}"
    );
    ensure!(lane_starts.len() == batch_b && lane_lens.len() == batch_b);

    let mut slot_h_ptrs = [0u64; NC_MAX_VERIFY];
    for (b, &sidx) in slot_indices.iter().enumerate() {
        slot_h_ptrs[b] = dp(&slots[sidx].slot_h_final);
    }
    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.batch_row_starts), lane_starts)?;
        up.push_slice(dp(&sc.batch_row_lens), lane_lens)?;
        up.push_slice(dp(&sc.tok_ids), verify_toks)?;
        up.push_slice(dp(&sc.vp_slot_h_ptrs), &slot_h_ptrs[..batch_b])?;
        up.commit()?;
    }

    let vn = model.shard.vn;
    let use_mb = !cs_precomputed && m_tot >= 1 && m_tot <= 16 && vn >= 32768;
    let mb_nb = if use_mb {
        (crate::gpu::device_sm_count().max(1) / m_tot).clamp(1, 32)
    } else {
        1
    };

    if xport.world <= 1 {
        if !cs_precomputed {
            if use_mb && mb_nb > 1 {
                k.argmax_mb_f32(
                    dp(&sc.logits_f32),
                    dp(&sc.argmax_ids),
                    dp(&sc.argmax_vals),
                    m_tot,
                    vn,
                    mb_nb,
                    model.shard.v0,
                    0,
                    dp(&sc.argmax_mb_key),
                    dp(&sc.argmax_mb_val),
                    dp(&sc.argmax_mb_cnt),
                )?;
            } else {
                k.argmax_f32(
                    dp(&sc.logits_f32),
                    dp(&sc.argmax_ids),
                    dp(&sc.argmax_vals),
                    m_tot,
                    vn,
                    model.shard.v0,
                    0,
                )?;
            }
        }
        k.gpu_greedy_verify_f32(
            0,
            dp(&sc.argmax_ids),
            model.shard.v0,
            1,
            m_tot,
            0,
            dp(&sc.batch_row_starts),
            dp(&sc.batch_row_lens),
            dp(&sc.tok_ids),
            batch_b,
            dp(&sc.h_final),
            dp(&sc.vp_slot_h_ptrs),
            model.cfg.dim,
            dp(&sc.vp_out_nkeep),
            dp(&sc.vp_out_emitted),
        )?;
    } else {
        let world = xport.world;
        let rank = xport.rank;
        let stride_f32 = (2 * m_tot).next_multiple_of(4);
        let ar_dst = dp(&sc.ar_f32) + (rank * stride_f32 * 4) as u64;
        if !cs_precomputed {
            if use_mb && mb_nb > 1 {
                k.argmax_mb_f32(
                    dp(&sc.logits_f32),
                    0,
                    0,
                    m_tot,
                    vn,
                    mb_nb,
                    model.shard.v0,
                    ar_dst,
                    dp(&sc.argmax_mb_key),
                    dp(&sc.argmax_mb_val),
                    dp(&sc.argmax_mb_cnt),
                )?;
            } else {
                k.argmax_f32(
                    dp(&sc.logits_f32),
                    0,
                    0,
                    m_tot,
                    vn,
                    model.shard.v0,
                    ar_dst,
                )?;
            }
        }
        let spans: Vec<(usize, usize)> = (0..world)
            .map(|rk| (rk * stride_f32 * 4, stride_f32 * 4))
            .collect();
        xport.all_gather_bytes(&k.dev, k.stream(), dp(&sc.ar_f32), &spans)?;
        k.gpu_greedy_verify_f32(
            dp(&sc.ar_f32),
            0,
            0,
            world,
            m_tot,
            stride_f32,
            dp(&sc.batch_row_starts),
            dp(&sc.batch_row_lens),
            dp(&sc.tok_ids),
            batch_b,
            dp(&sc.h_final),
            dp(&sc.vp_slot_h_ptrs),
            model.cfg.dim,
            dp(&sc.vp_out_nkeep),
            dp(&sc.vp_out_emitted),
        )?;
    }

    if xport.rank != 0 {
        return Ok(Vec::new());
    }

    let mut h_nkeep = vec![0i32; batch_b];
    let mut h_emitted = vec![0i32; batch_b * NC_MAX_VERIFY];
    {
        let mut ring = k.dma_ring().lock();
        let mut rb = ring.begin_readback_raw(k.stream());
        rb.push_dev(dp(&sc.vp_out_nkeep), std::mem::size_of_val(&h_nkeep[..]))?;
        rb.push_dev(dp(&sc.vp_out_emitted), std::mem::size_of_val(&h_emitted[..]))?;
        let ticket = rb.commit()?;
        k.sync()?;
        ring.readback_copy_slice(&ticket, 0, &mut h_nkeep);
        ring.readback_copy_slice(&ticket, 1, &mut h_emitted);
    }

    let mut out = Vec::with_capacity(batch_b);
    for b in 0..batch_b {
        let nk = (h_nkeep[b] as usize).clamp(1, lane_lens[b].max(1) as usize);
        let base = b * NC_MAX_VERIFY;
        let emitted = h_emitted[base..base + nk].iter().map(|&t| t as u32).collect();
        out.push(GpuVerifyLaneOut {
            n_keep: nk,
            emitted,
            overflow: false,
        });
    }
    Ok(out)
}

/// On-GPU exact VP-TopS extraction (`ST-SAMP-016` / `020`), sparse penalty application (`ST-SAMP-019`),
/// exact Leviathan / Sun Alg.2 Block Verification (`gpu_vp_verify_lanes_f32`), and fused `slot_h_final` copy!
/// Enforces exact overflow detection (`any_overflow`) so any flat-tail lane falls back cleanly on CPU
/// without double-applying penalties.
fn upload_and_run_vp_tops(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &[NemoChonkState],
    sc: &NemoChonkScratch,
    lanes: &[VpLaneVerifyIn<'_>],
    verify_toks: &[i32],
    upload_q: bool,
    tree_anc_mask: u64,
    relax_top_k: usize,
) -> Result<(
    u64,
    usize,
    [f32; NC_MAX_VERIFY],
    [f32; NC_MAX_VERIFY],
    [f32; NC_MAX_VERIFY],
    [i32; NC_MAX_VERIFY],
)> {
    use crate::nemochonk::model::scratch::{
        NC_TOP_CHUNKS, NC_VP_TOPS_CHUNK_K, NC_VP_TOPS_CHUNK_STRIDE, NC_VP_TOPS_K_LOC,
        NC_VP_TOPS_STRIDE,
    };
    let batch_b = lanes.len();
    let m_tot = verify_toks.len();
    ensure!(
        batch_b >= 1 && batch_b <= NC_MAX_SPEC_LANES && m_tot >= batch_b && m_tot <= NC_MAX_VERIFY,
        "invalid VP verify B={batch_b} m={m_tot}"
    );

    let mut lane_starts = [0i32; NC_MAX_VERIFY];
    let mut lane_lens = [0i32; NC_MAX_VERIFY];
    let mut lane_temps = [0.0f32; NC_MAX_VERIFY];
    let mut lane_rep = [1.0f32; NC_MAX_VERIFY];
    let mut lane_freq = [0.0f32; NC_MAX_VERIFY];
    let mut lane_pres = [0.0f32; NC_MAX_VERIFY];
    let mut rng_states = [0u64; NC_MAX_VERIFY];
    let mut slot_h_ptrs = [0u64; NC_MAX_VERIFY];
    let mut hist_ptrs = [0u64; NC_MAX_VERIFY];

    let mut row_lanes = [0i32; NC_MAX_VERIFY];
    let mut row_inv_temps = [1.0f32; NC_MAX_VERIFY];
    let mut row_temps = [0.0f32; NC_MAX_VERIFY];
    let mut row_top_ps = [1.0f32; NC_MAX_VERIFY];
    let mut row_min_ps = [0.0f32; NC_MAX_VERIFY];
    let mut row_top_ks = [0i32; NC_MAX_VERIFY];

    let mut q_cnt = if upload_q { vec![0i32; m_tot] } else { Vec::new() };
    let mut q_ids = if upload_q { vec![0u32; m_tot * 64] } else { Vec::new() };
    let mut q_probs = if upload_q { vec![0.0f32; m_tot * 64] } else { Vec::new() };

    for (b, ln) in lanes.iter().enumerate() {
        ensure!(ln.r0 + ln.rlen <= m_tot && ln.rlen >= 1, "VP lane OOB");
        lane_starts[b] = ln.r0 as i32;
        lane_lens[b] = ln.rlen as i32;
        lane_temps[b] = ln.temp;
        lane_rep[b] = ln.rep_pen;
        lane_freq[b] = ln.freq_pen;
        lane_pres[b] = ln.pres_pen;
        rng_states[b] = ln.rng_state;
        slot_h_ptrs[b] = dp(&slots[ln.slot_idx].slot_h_final);
        hist_ptrs[b] = sc.pen_hist_ptr_opt(ln.slot_idx);

        let inv_t = if ln.temp > 0.0 {
            1.0 / ln.temp.max(1e-5)
        } else {
            1.0
        };
        let kd = ln.rlen - 1;
        for j in 0..ln.rlen {
            let r = ln.r0 + j;
            row_lanes[r] = b as i32;
            row_inv_temps[r] = inv_t;
            row_temps[r] = ln.temp;
            row_top_ps[r] = ln.top_p;
            row_min_ps[r] = ln.min_p;
            row_top_ks[r] = ln.top_k as i32;
            if upload_q && j < kd && j < ln.q_dists.len() && !ln.q_dists[j].is_empty() {
                let q = &ln.q_dists[j];
                let qc = q.len().min(64);
                q_cnt[r] = qc as i32;
                let base = r * 64;
                for (qi, &(id, pr)) in q.iter().take(qc).enumerate() {
                    q_ids[base + qi] = id;
                    q_probs[base + qi] = pr;
                }
            }
        }
    }

    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.batch_row_starts), &lane_starts[..batch_b])?;
        up.push_slice(dp(&sc.batch_row_lens), &lane_lens[..batch_b])?;
        up.push_slice(dp(&sc.tok_ids), verify_toks)?;
        up.push_slice(dp(&sc.vp_temps), &lane_temps[..batch_b])?;
        up.push_slice(dp(&sc.vp_rep_pens), &lane_rep[..batch_b])?;
        up.push_slice(dp(&sc.vp_freq_pens), &lane_freq[..batch_b])?;
        up.push_slice(dp(&sc.vp_pres_pens), &lane_pres[..batch_b])?;
        up.push_slice(dp(&sc.vp_rng_states), &rng_states[..batch_b])?;
        up.push_slice(dp(&sc.vp_slot_h_ptrs), &slot_h_ptrs[..batch_b])?;
        up.push_slice(dp(&sc.vp_hist_ptrs), &hist_ptrs[..batch_b])?;
        up.push_slice(dp(&sc.batch_row_lane), &row_lanes[..m_tot])?;
        up.push_slice(dp(&sc.vp_row_inv_temps), &row_inv_temps[..m_tot])?;
        up.push_slice(dp(&sc.vp_row_temps), &row_temps[..m_tot])?;
        up.push_slice(dp(&sc.vp_row_top_ps), &row_top_ps[..m_tot])?;
        up.push_slice(dp(&sc.vp_row_min_ps), &row_min_ps[..m_tot])?;
        up.push_slice(dp(&sc.vp_row_top_ks), &row_top_ks[..m_tot])?;
        if upload_q {
            up.push_slice(dp(&sc.vp_q_cnt), &q_cnt)?;
            up.push_slice(dp(&sc.vp_q_ids), &q_ids)?;
            up.push_slice(dp(&sc.vp_q_probs), &q_probs)?;
        }
        up.commit()?;
    }

    let vn = model.shard.vn;
    let v0 = model.shard.v0;
    let use_chunks = m_tot <= 16 && vn >= 16384;
    if use_chunks {
        k.vp_tops_chunk_extract_f32(
            dp(&sc.logits_f32),
            dp(&sc.tops_chunk_packs),
            m_tot,
            vn,
            v0,
            NC_TOP_CHUNKS,
            NC_VP_TOPS_CHUNK_K,
            NC_VP_TOPS_CHUNK_STRIDE,
            dp(&sc.vp_row_inv_temps),
            1.0,
            dp(&sc.vp_hist_ptrs),
            dp(&sc.tok_ids),
            dp(&sc.batch_row_lane),
            dp(&sc.vp_rep_pens),
            dp(&sc.vp_freq_pens),
            dp(&sc.vp_pres_pens),
            tree_anc_mask,
        )?;
        k.vp_tops_chunk_merge_f32(
            dp(&sc.tops_chunk_packs),
            dp(&sc.tops_solo_pack),
            m_tot,
            NC_TOP_CHUNKS,
            NC_VP_TOPS_CHUNK_K,
            NC_VP_TOPS_CHUNK_STRIDE,
            NC_VP_TOPS_K_LOC,
            NC_VP_TOPS_STRIDE,
            dp(&sc.vp_row_inv_temps),
            1.0,
        )?;
    } else {
        k.vp_tops_extract_f32(
            dp(&sc.logits_f32),
            dp(&sc.tops_solo_pack),
            m_tot,
            vn,
            v0,
            NC_VP_TOPS_K_LOC,
            NC_VP_TOPS_STRIDE,
            dp(&sc.vp_row_inv_temps),
            1.0,
            dp(&sc.vp_hist_ptrs),
            dp(&sc.tok_ids),
            dp(&sc.batch_row_lane),
            dp(&sc.vp_rep_pens),
            dp(&sc.vp_freq_pens),
            dp(&sc.vp_pres_pens),
            tree_anc_mask,
        )?;
    }

    let (rank_packs, rank_stride_f32) = if xport.world <= 1 {
        (dp(&sc.tops_solo_pack), 0usize)
    } else {
        let pack_f32 = m_tot * NC_VP_TOPS_STRIDE;
        let my_dst = dp(&sc.ar_f32) + (xport.rank * pack_f32 * 4) as u64;
        k.ptx.dtod_async(my_dst, dp(&sc.tops_solo_pack), pack_f32 * 4)?;
        let spans: Vec<(usize, usize)> = (0..xport.world)
            .map(|rk| (rk * pack_f32 * 4, pack_f32 * 4))
            .collect();
        xport.all_gather_bytes(&k.dev, k.stream(), dp(&sc.ar_f32), &spans)?;
        (dp(&sc.ar_f32), pack_f32)
    };

    k.vp_tops_norm_rows_f32(
        rank_packs,
        xport.world,
        m_tot,
        NC_VP_TOPS_K_LOC,
        NC_VP_TOPS_STRIDE,
        rank_stride_f32,
        dp(&sc.vp_row_temps),
        dp(&sc.vp_row_top_ps),
        dp(&sc.vp_row_min_ps),
        dp(&sc.vp_row_top_ks),
        dp(&sc.tops_norm_ids),
        dp(&sc.tops_norm_vals),
        dp(&sc.tops_norm_cnt),
        dp(&sc.tops_row_overflow),
        relax_top_k,
    )?;
    Ok((
        rank_packs,
        rank_stride_f32,
        row_temps,
        row_top_ps,
        row_min_ps,
        row_top_ks,
    ))
}

/// Exact GPU 256-bin Log-Histogram Nucleus filter (`ST-SAMP-020`) rescuing `top_k == 0` / flat-tail
/// overflow rows without pulling `[nm, V]` logits to CPU (`TP = 1..8` lockstep).
#[allow(clippy::too_many_arguments)]
fn resolve_vp_tops_overflow_with_nucleus(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    sc: &NemoChonkScratch,
    rank_packs: u64,
    rank_stride_f32: usize,
    m_tot: usize,
    row_temps: &[f32],
    row_top_ps: &[f32],
    row_min_ps: &[f32],
    row_top_ks: &[i32],
) -> Result<bool> {
    use crate::nemochonk::model::scratch::{
        NC_NUC_PACK_STRIDE, NC_VP_TOPS_K_LOC, NC_VP_TOPS_STRIDE,
    };
    let mut h_row_ovf = vec![0i32; m_tot];
    {
        let mut ring = k.dma_ring().lock();
        let mut rb = ring.begin_readback_raw(k.stream());
        rb.push_dev(dp(&sc.tops_row_overflow), std::mem::size_of_val(&h_row_ovf[..]))?;
        let ticket = rb.commit()?;
        k.sync()?;
        ring.readback_copy_slice(&ticket, 0, &mut h_row_ovf);
    }

    let mut miss_rows = Vec::new();
    for r in 0..m_tot {
        if h_row_ovf[r] != 0
            && row_temps[r] > 1e-6
            && (row_top_ks[r] <= 0 || (row_top_ks[r] as usize) > NC_VP_TOPS_K_LOC)
        {
            miss_rows.push(r as i32);
        }
    }
    if miss_rows.is_empty() {
        return Ok(false);
    }

    let nm = miss_rows.len();
    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.nuc_rows), &miss_rows)?;
        up.commit()?;
    }

    let vn = model.shard.vn;
    let v0 = model.shard.v0;
    if vn > 0 {
        k.vp_nucleus_bins_f32(
            dp(&sc.logits_f32),
            dp(&sc.nuc_rows),
            rank_packs,
            xport.world,
            NC_VP_TOPS_STRIDE,
            rank_stride_f32,
            dp(&sc.vp_row_temps),
            dp(&sc.nuc_bins),
            dp(&sc.nuc_gmax),
            dp(&sc.nuc_gse),
            nm,
            vn,
        )?;
    }
    if xport.world > 1 {
        xport.all_reduce(&k.dev, k.stream(), dp(&sc.nuc_bins), nm * 256)?;
    }

    let mut h_bins = vec![0.0f32; nm * 256];
    let mut h_gmax = vec![0.0f32; nm];
    let mut h_gse = vec![0.0f64; nm];
    {
        let mut ring = k.dma_ring().lock();
        let mut rb = ring.begin_readback_raw(k.stream());
        rb.push_dev(dp(&sc.nuc_bins), std::mem::size_of_val(&h_bins[..]))?;
        rb.push_dev(dp(&sc.nuc_gmax), std::mem::size_of_val(&h_gmax[..]))?;
        rb.push_dev(dp(&sc.nuc_gse), std::mem::size_of_val(&h_gse[..]))?;
        let ticket = rb.commit()?;
        k.sync()?;
        ring.readback_copy_slice(&ticket, 0, &mut h_bins);
        ring.readback_copy_slice(&ticket, 1, &mut h_gmax);
        ring.readback_copy_slice(&ticket, 2, &mut h_gse);
    }

    let mut h_thresh = Vec::with_capacity(nm);
    let mut any_within = false;
    for (bi, &row_i) in miss_rows.iter().enumerate() {
        let r = row_i as usize;
        let gmax = h_gmax[bi];
        let gse = h_gse[bi];
        let temp = row_temps[r].max(1e-5);
        let tp = if row_top_ps[r] > 0.0 && row_top_ps[r] < 1.0 {
            row_top_ps[r] as f64
        } else {
            1.0
        };
        let need = (tp * gse * 1.0002).min(gse);
        let mut acc = 0.0f64;
        let mut b_cut = 255usize;
        for b in 0..255usize {
            acc += h_bins[bi * 256 + b] as f64;
            if acc >= need {
                b_cut = b;
                break;
            }
        }
        if b_cut >= 255 || !gmax.is_finite() || gse <= 0.0 {
            let mp = row_min_ps[r];
            if mp > 0.0 && mp < 1.0 && gmax.is_finite() {
                any_within = true;
                h_thresh.push(gmax + mp.ln() * temp - 1e-4);
            } else {
                h_thresh.push(f32::MAX);
            }
        } else {
            any_within = true;
            let mut th = gmax - ((b_cut + 1) as f32) * 0.0625 * temp - 1e-4;
            let mp = row_min_ps[r];
            if mp > 0.0 && mp < 1.0 {
                th = th.max(gmax + mp.ln() * temp - 1e-4);
            }
            h_thresh.push(th);
        }
    }
    if !any_within {
        return Ok(false);
    }

    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.nuc_thresh), &h_thresh)?;
        up.commit()?;
    }

    let nuc_stride = (nm * NC_NUC_PACK_STRIDE).next_multiple_of(4);
    let my_nuc_dst = if xport.world <= 1 { 0u64 } else { dp(&sc.nuc_pack) };
    if vn > 0 {
        k.vp_nucleus_collect_f32(
            dp(&sc.logits_f32),
            dp(&sc.nuc_rows),
            dp(&sc.nuc_thresh),
            dp(&sc.nuc_gmax),
            dp(&sc.nuc_gse),
            xport.world,
            nm,
            v0,
            vn,
            dp(&sc.vp_row_temps),
            dp(&sc.vp_row_top_ps),
            dp(&sc.vp_row_min_ps),
            dp(&sc.vp_row_top_ks),
            my_nuc_dst,
            dp(&sc.tops_norm_ids),
            dp(&sc.tops_norm_vals),
            dp(&sc.tops_norm_cnt),
            dp(&sc.tops_row_overflow),
        )?;
    }
    if xport.world > 1 {
        let rank_dst = dp(&sc.ar_f32) + (xport.rank * nuc_stride * 4) as u64;
        k.ptx.dtod_async(rank_dst, dp(&sc.nuc_pack), nm * NC_NUC_PACK_STRIDE * 4)?;
        let spans: Vec<(usize, usize)> = (0..xport.world)
            .map(|rk| (rk * nuc_stride * 4, nuc_stride * 4))
            .collect();
        xport.all_gather_bytes(&k.dev, k.stream(), dp(&sc.ar_f32), &spans)?;
        k.vp_nucleus_merge_f32(
            dp(&sc.ar_f32),
            dp(&sc.nuc_rows),
            dp(&sc.nuc_gmax),
            dp(&sc.nuc_gse),
            xport.world,
            nm,
            nuc_stride,
            dp(&sc.vp_row_temps),
            dp(&sc.vp_row_top_ps),
            dp(&sc.vp_row_min_ps),
            dp(&sc.vp_row_top_ks),
            dp(&sc.tops_norm_ids),
            dp(&sc.tops_norm_vals),
            dp(&sc.tops_norm_cnt),
            dp(&sc.tops_row_overflow),
        )?;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_verify_lanes_vp(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &[NemoChonkState],
    sc: &NemoChonkScratch,
    lanes: &[VpLaneVerifyIn<'_>],
    verify_toks: &[i32],
    block_verify: bool,
) -> Result<GpuVpVerifyResult> {
    let batch_b = lanes.len();
    let m_tot = verify_toks.len();
    let (relax_packed, relax_top_k) = crate::gpu::spec_profile_cfg(false).pack_relax();
    let (rank_packs, rank_stride_f32, row_temps, row_top_ps, row_min_ps, row_top_ks) =
        upload_and_run_vp_tops(
            k, model, xport, slots, sc, lanes, verify_toks, true, 0, relax_top_k,
        )?;

    let run_vp_verify_kernel = || -> Result<()> {
        k.gpu_vp_verify_lanes_f32(
            dp(&sc.tops_norm_ids),
            dp(&sc.tops_norm_vals),
            dp(&sc.tops_norm_cnt),
            dp(&sc.tops_row_overflow),
            dp(&sc.vp_q_ids),
            dp(&sc.vp_q_probs),
            dp(&sc.vp_q_cnt),
            dp(&sc.batch_row_starts),
            dp(&sc.batch_row_lens),
            dp(&sc.tok_ids),
            dp(&sc.vp_temps),
            block_verify,
            dp(&sc.vp_rng_states),
            dp(&sc.h_final),
            dp(&sc.vp_slot_h_ptrs),
            batch_b,
            model.cfg.dim,
            dp(&sc.vp_out_nkeep),
            dp(&sc.vp_out_emitted),
            dp(&sc.vp_out_overflow),
            relax_packed,
        )
    };
    run_vp_verify_kernel()?;

    let mut h_ovf = vec![0i32; batch_b];
    if xport.rank != 0 {
        {
            let mut ring = k.dma_ring().lock();
            let mut rb = ring.begin_readback_raw(k.stream());
            rb.push_dev(dp(&sc.vp_out_overflow), std::mem::size_of_val(&h_ovf[..]))?;
            let ticket = rb.commit()?;
            k.sync()?;
            ring.readback_copy_slice(&ticket, 0, &mut h_ovf);
        }
        if h_ovf.iter().any(|&v| v != 0)
            && resolve_vp_tops_overflow_with_nucleus(
                k,
                model,
                xport,
                sc,
                rank_packs,
                rank_stride_f32,
                m_tot,
                &row_temps[..m_tot],
                &row_top_ps[..m_tot],
                &row_min_ps[..m_tot],
                &row_top_ks[..m_tot],
            )?
        {
            run_vp_verify_kernel()?;
            let mut ring = k.dma_ring().lock();
            let mut rb = ring.begin_readback_raw(k.stream());
            rb.push_dev(dp(&sc.vp_out_overflow), std::mem::size_of_val(&h_ovf[..]))?;
            let ticket = rb.commit()?;
            k.sync()?;
            ring.readback_copy_slice(&ticket, 0, &mut h_ovf);
        }
        return Ok(GpuVpVerifyResult {
            lanes: Vec::new(),
            rng_states: Vec::new(),
            any_overflow: h_ovf.iter().any(|&v| v != 0),
        });
    }

    let mut h_nkeep = vec![0i32; batch_b];
    let mut h_emitted = vec![0i32; batch_b * NC_MAX_VERIFY];
    let mut h_rng = vec![0u64; batch_b];
    let read_rank0 = |h_ovf: &mut Vec<i32>,
                      h_nkeep: &mut Vec<i32>,
                      h_emitted: &mut Vec<i32>,
                      h_rng: &mut Vec<u64>|
     -> Result<()> {
        let mut ring = k.dma_ring().lock();
        let mut rb = ring.begin_readback_raw(k.stream());
        rb.push_dev(dp(&sc.vp_out_overflow), std::mem::size_of_val(&h_ovf[..]))?;
        rb.push_dev(dp(&sc.vp_out_nkeep), std::mem::size_of_val(&h_nkeep[..]))?;
        rb.push_dev(dp(&sc.vp_out_emitted), std::mem::size_of_val(&h_emitted[..]))?;
        rb.push_dev(dp(&sc.vp_rng_states), std::mem::size_of_val(&h_rng[..]))?;
        let ticket = rb.commit()?;
        k.sync()?;
        ring.readback_copy_slice(&ticket, 0, h_ovf);
        ring.readback_copy_slice(&ticket, 1, h_nkeep);
        ring.readback_copy_slice(&ticket, 2, h_emitted);
        ring.readback_copy_slice(&ticket, 3, h_rng);
        Ok(())
    };
    read_rank0(&mut h_ovf, &mut h_nkeep, &mut h_emitted, &mut h_rng)?;
    if h_ovf.iter().any(|&v| v != 0)
        && resolve_vp_tops_overflow_with_nucleus(
            k,
            model,
            xport,
            sc,
            rank_packs,
            rank_stride_f32,
            m_tot,
            &row_temps[..m_tot],
            &row_top_ps[..m_tot],
            &row_min_ps[..m_tot],
            &row_top_ks[..m_tot],
        )?
    {
        run_vp_verify_kernel()?;
        read_rank0(&mut h_ovf, &mut h_nkeep, &mut h_emitted, &mut h_rng)?;
    }

    let mut out_lanes = Vec::with_capacity(batch_b);
    let mut any_overflow = false;
    for b in 0..batch_b {
        let ovf = h_ovf[b] != 0;
        if ovf {
            any_overflow = true;
            out_lanes.push(GpuVerifyLaneOut {
                n_keep: 0,
                emitted: Vec::new(),
                overflow: true,
            });
        } else {
            let nk = (h_nkeep[b] as usize).clamp(1, lanes[b].rlen);
            let base = b * NC_MAX_VERIFY;
            let emitted = h_emitted[base..base + nk].iter().map(|&t| t as u32).collect();
            out_lanes.push(GpuVerifyLaneOut {
                n_keep: nk,
                emitted,
                overflow: false,
            });
        }
    }
    Ok(GpuVpVerifyResult {
        lanes: out_lanes,
        rng_states: h_rng,
        any_overflow,
    })
}

/// Extract exact normalized target distributions `(dist_packed [m * 64], dist_n [m])` on rank 0
/// for `Tree-DFlash2` verification (`tree_anc_mask` already staged in `sc.tree_anc_masks`).
/// Returns `Ok((None, true))` if `VP-TopS` overflowed (caller must run lockstep fallback).
#[allow(clippy::too_many_arguments)]
pub fn gpu_verify_tree_dists(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &[NemoChonkState],
    sc: &NemoChonkScratch,
    slot_idx: usize,
    verify_toks: &[i32],
    temp: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    rep_pen: f32,
    freq_pen: f32,
    pres_pen: f32,
    has_pen: bool,
) -> Result<(Option<(Vec<u64>, Vec<i32>)>, bool)> {
    let m = verify_toks.len();
    ensure!(m >= 1 && m <= NC_MAX_SPEC_LANES, "gpu_verify_tree_dists m={m}");
    if temp < 1e-6 && !has_pen {
        let top = argmax_vocab_parallel(k, model, xport, sc, m)?;
        if xport.rank != 0 {
            return Ok((None, false));
        }
        let mut dist_packed = vec![0u64; m * 64];
        let dist_n = vec![1i32; m];
        let one_bits = 1.0f32.to_bits() as u64;
        for (r, &(tok, _)) in top.iter().enumerate() {
            dist_packed[r * 64] = (tok as u64) | (one_bits << 32);
        }
        return Ok((Some((dist_packed, dist_n)), false));
    }

    let vp_in = [VpLaneVerifyIn {
        slot_idx,
        r0: 0,
        rlen: m,
        temp,
        top_p,
        min_p,
        top_k,
        rep_pen,
        freq_pen,
        pres_pen,
        rng_state: 0,
        q_dists: &[],
    }];
    let (rank_packs, rank_stride_f32, row_temps, row_top_ps, row_min_ps, row_top_ks) =
        upload_and_run_vp_tops(
            k,
            model,
            xport,
            slots,
            sc,
            &vp_in,
            verify_toks,
            false,
            dp(&sc.tree_anc_masks),
            1,
        )?;
    let mut h_ovf = vec![0i32; m];
    {
        let mut ring = k.dma_ring().lock();
        let mut rb = ring.begin_readback_raw(k.stream());
        rb.push_dev(dp(&sc.tops_row_overflow), std::mem::size_of_val(&h_ovf[..]))?;
        let ticket = rb.commit()?;
        k.sync()?;
        ring.readback_copy_slice(&ticket, 0, &mut h_ovf);
    }
    if h_ovf.iter().any(|&v| v != 0)
        && resolve_vp_tops_overflow_with_nucleus(
            k,
            model,
            xport,
            sc,
            rank_packs,
            rank_stride_f32,
            m,
            &row_temps[..m],
            &row_top_ps[..m],
            &row_min_ps[..m],
            &row_top_ks[..m],
        )?
    {
        let mut ring = k.dma_ring().lock();
        let mut rb = ring.begin_readback_raw(k.stream());
        rb.push_dev(dp(&sc.tops_row_overflow), std::mem::size_of_val(&h_ovf[..]))?;
        let ticket = rb.commit()?;
        k.sync()?;
        ring.readback_copy_slice(&ticket, 0, &mut h_ovf);
    }
    if xport.rank != 0 {
        return Ok((None, h_ovf.iter().any(|&v| v != 0)));
    }
    if h_ovf.iter().any(|&v| v != 0) {
        return Ok((None, true));
    }
    use crate::nemochonk::model::scratch::NC_VP_P_OUT_CAP;
    let mut h_cnt = vec![0i32; m];
    let mut h_ids = vec![0u32; m * NC_VP_P_OUT_CAP];
    let mut h_vals = vec![0.0f32; m * NC_VP_P_OUT_CAP];
    {
        let mut ring = k.dma_ring().lock();
        let mut rb = ring.begin_readback_raw(k.stream());
        rb.push_dev(dp(&sc.tops_norm_cnt), std::mem::size_of_val(&h_cnt[..]))?;
        rb.push_dev(dp(&sc.tops_norm_ids), std::mem::size_of_val(&h_ids[..]))?;
        rb.push_dev(dp(&sc.tops_norm_vals), std::mem::size_of_val(&h_vals[..]))?;
        let ticket = rb.commit()?;
        k.sync()?;
        ring.readback_copy_slice(&ticket, 0, &mut h_cnt);
        ring.readback_copy_slice(&ticket, 1, &mut h_ids);
        ring.readback_copy_slice(&ticket, 2, &mut h_vals);
    }
    let mut dist_packed = vec![0u64; m * 64];
    let mut dist_n = vec![0i32; m];
    for r in 0..m {
        let raw_cnt = h_cnt[r].max(1) as usize;
        let cnt = raw_cnt.min(64);
        dist_n[r] = cnt as i32;
        let in_base = r * NC_VP_P_OUT_CAP;
        let out_base = r * 64;
        if raw_cnt > 64 {
            let sum: f32 = h_vals[in_base..in_base + cnt].iter().sum();
            let inv = if sum > 0.0 && sum.is_finite() { 1.0 / sum } else { 0.0 };
            for j in 0..cnt {
                let p = if inv > 0.0 { h_vals[in_base + j] * inv } else if j == 0 { 1.0 } else { 0.0 };
                dist_packed[out_base + j] = (h_ids[in_base + j] as u64) | ((p.to_bits() as u64) << 32);
            }
        } else {
            for j in 0..cnt {
                dist_packed[out_base + j] =
                    (h_ids[in_base + j] as u64) | ((h_vals[in_base + j].to_bits() as u64) << 32);
            }
        }
    }
    Ok((Some((dist_packed, dist_n)), false))
}

/// Batched MTP KV-only catch-up / trunk-backed refresh across `<= 32` lanes using
/// `gather_reprime_h_bf16` (`sc.h_final`/`sc.mtp_h_fused[h_row]` -> `sc.mtp_h`).
/// - When `max_steps == 1`: replays cached `compute_logits = false` CUDA Graphs (`ST-SPEC-025`).
/// - When `max_steps >= 2`: flattens all `(lane, h_row, tok, pos)` rows across lanes into ONE
///   single KV-only `m_tot` GEMM sweep (`mtp.linear` + `w_qkv` read ONCE instead of `max_steps`x!).
pub fn commit_mtp_extra_batched(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &mut [NemoChonkState],
    sc: &mut NemoChonkScratch,
    extra_items: &[(usize, usize, &[i32])],
    mut graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
) -> Result<()> {
    let max_steps = extra_items.iter().map(|e| e.2.len()).max().unwrap_or(0);
    if max_steps == 0 {
        return Ok(());
    }
    if max_steps == 1 {
        let mut sidxs = Vec::with_capacity(extra_items.len());
        let mut h_rows = Vec::with_capacity(extra_items.len());
        let mut toks = Vec::with_capacity(extra_items.len());
        for &(slot_idx, h_off0, seq) in extra_items {
            if !seq.is_empty() {
                sidxs.push(slot_idx);
                h_rows.push(h_off0 as i32);
                toks.push(seq[0]);
            }
        }
        for ((cs, ch), ct) in sidxs
            .chunks(NC_MAX_SPEC_LANES)
            .zip(h_rows.chunks(NC_MAX_SPEC_LANES))
            .zip(toks.chunks(NC_MAX_SPEC_LANES))
        {
            forward_mtp_batched_lanes_inner(
                k,
                model,
                xport,
                slots,
                sc,
                cs,
                Some(ct),
                MtpBatchedHSrc::GatherHFinal(ch),
                false,
                graphs.as_deref_mut(),
            )?;
        }
        return Ok(());
    }

    let mtp = model
        .mtp
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("MTP weights not loaded"))?;
    let mtp_cfg = model
        .cfg
        .mtp
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("MTP config absent"))?;
    let dim = model.cfg.dim;
    let eps = model.cfg.norm_eps;
    let nd = sc.num_dsa;
    let dsa_hn = model.shard.dsa_hn;
    let qkv_stride = (dsa_hn + 2) * 256;
    let h_gather_base = if model.has_mtp_3tap() {
        sc.mtp_h_fused.as_ref().map_or(dp(&sc.h_final), dp)
    } else {
        dp(&sc.h_final)
    };

    // Group non-empty items into chunks of <= NC_MAX_SPEC_LANES lanes and <= sc.max_m total rows.
    let mut item_i = 0usize;
    while item_i < extra_items.len() {
        let mut batch_b = 0usize;
        let mut m_tot = 0usize;
        let mut kv_ptrs = [0u64; NC_MAX_SPEC_LANES];
        let mut ix_ptrs = [0u64; NC_MAX_SPEC_LANES];
        let mut toks_flat: Vec<i32> = Vec::new();
        let mut src_rows_flat: Vec<i32> = Vec::new();
        let mut row_lane_flat: Vec<i32> = Vec::new();
        let mut row_pos_flat: Vec<i32> = Vec::new();
        let mut advance: Vec<(usize, usize, usize)> = Vec::new();

        while item_i < extra_items.len() && batch_b < NC_MAX_SPEC_LANES {
            let (slot_idx, h_off0, seq) = extra_items[item_i];
            if seq.is_empty() {
                item_i += 1;
                continue;
            }
            if m_tot > 0 && m_tot + seq.len() > sc.max_m {
                break;
            }
            let take = seq.len().min(sc.max_m);
            let pos0 = slots[slot_idx].mtp_seq_len;
            let mc = slots[slot_idx]
                .mtp_cache
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("MTP KV cache missing for slot {slot_idx}"))?;
            kv_ptrs[batch_b] = mc.kv_ptr();
            ix_ptrs[batch_b] = mc.idx_k_ptr();
            for j in 0..take {
                toks_flat.push(seq[j]);
                src_rows_flat.push((h_off0 + j) as i32);
                row_lane_flat.push(batch_b as i32);
                row_pos_flat.push((pos0 + j) as i32);
            }
            advance.push((slot_idx, pos0, take));
            m_tot += take;
            batch_b += 1;
            item_i += 1;
        }
        if m_tot == 0 {
            break;
        }

        {
            let mut ring = k.dma_ring().lock();
            let mut up = ring.begin_upload_raw(k.stream());
            up.push_slice(dp(&sc.tok_ids), &toks_flat)?;
            up.push_slice(dp(&sc.reprime_src_rows), &src_rows_flat)?;
            up.push_slice(dp(&sc.batch_row_lane), &row_lane_flat)?;
            up.push_slice(dp(&sc.batch_row_pos), &row_pos_flat)?;
            up.push_slice(sc.batch_dsa_kv_ptrs_layer(nd), &kv_ptrs[..batch_b])?;
            up.push_slice(sc.batch_dsa_idx_ptrs_layer(nd), &ix_ptrs[..batch_b])?;
            up.commit()?;
        }

        k.gather_reprime_h_bf16(
            h_gather_base,
            0,
            dp(&sc.reprime_src_rows),
            dp(&sc.mtp_h),
            m_tot,
            dim,
        )?;
        k.embed_gather_bf16(
            model.tok_embeddings.device_ptr_u64(),
            dp(&sc.tok_ids),
            dp(&sc.u_attn),
            m_tot,
            dim,
            model.cfg.vocab_size,
            1,
        )?;
        k.mtp_concat_norm_bf16(
            dp(&sc.u_attn),
            dp(&sc.mtp_h),
            dp(&mtp.norm_e),
            dp(&mtp.norm_h),
            dp(&sc.mtp_concat),
            m_tot,
            dim,
            eps,
        )?;
        k.dense_gemm(&mtp.linear, dp(&sc.mtp_concat), dp(&sc.mtp_x), m_tot, 2 * dim)?;
        k.rmsnorm_bf16(dp(&sc.mtp_x), dp(&mtp.attention_norm), dp(&sc.x_attn), m_tot, dim, eps)?;
        k.dense_gemm(&mtp.dsa.w_qkv, dp(&sc.x_attn), dp(&sc.dsa_qkv), m_tot, dim)?;
        let q_ptr = dp(&sc.dsa_qkv);
        let k_ptr = q_ptr + (dsa_hn * 256 * 2) as u64;
        let v_ptr = k_ptr + (256 * 2) as u64;
        let k_idx_ptr = if let Some(ref idx_w) = mtp.dsa.indexer {
            k.dense_gemm(&idx_w.wk, dp(&sc.x_attn), dp(&sc.dsa_idx_k_raw), m_tot, dim)?;
            k.layernorm_bf16(
                dp(&sc.dsa_idx_k_raw),
                dp(&idx_w.k_norm_w),
                dp(&idx_w.k_norm_b),
                dp(&sc.dsa_idx_k_norm),
                m_tot,
                128,
                mtp_cfg.dsa.norm_eps,
            )?;
            dp(&sc.dsa_idx_k_norm)
        } else {
            0u64
        };
        k.dsa_kv_write_batched(
            k_ptr,
            v_ptr,
            k_idx_ptr,
            sc.batch_dsa_kv_ptrs_layer(nd),
            sc.batch_dsa_idx_ptrs_layer(nd),
            dp(&sc.batch_row_lane),
            dp(&sc.batch_row_pos),
            m_tot,
            1, // exact BF16 KV for MTP
            qkv_stride,
            qkv_stride,
        )?;
        for &(slot_idx, pos0, take) in &advance {
            if mtp.dsa.indexer.is_some() {
                if let Some(ref mc) = slots[slot_idx].mtp_cache {
                    let pb_ptr = mc.idx_pb_ptr();
                    if pb_ptr != 0 {
                        let first_p = pos0 / DSA_PAGE_SIZE;
                        let end_p = (pos0 + take) / DSA_PAGE_SIZE;
                        if end_p > first_p {
                            k.dsa_page_bounds_build_range(
                                mc.idx_k_ptr(),
                                pb_ptr,
                                first_p,
                                end_p - first_p,
                                sc.idx_max_pages,
                            )?;
                        }
                    }
                }
            }
            slots[slot_idx].mtp_seq_len += take;
        }
    }
    Ok(())
}

/// Multi-depth single-sync batched GPU MTP drafting across `B <= NC_MAX_VERIFY` lanes (`ST-SAMP-013`/`ST-SPEC-055`).
/// Runs all `d = 0..max_d` steps asynchronously on GPU (Stage-1/2 draft head + TP `topk64_chunk_merge_f32`
/// + `draft_pick_batch_f32` feeding `next_tok_ids` directly into `sc.tok_ids`) with ONE final readback/sync.
/// Caller ensures `max_d == 1 || !any_pen` (multi-depth round penalties use per-depth sync path) and `max_d <= 8`.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn forward_mtp_batched_draft_gpu(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    slots: &mut [NemoChonkState],
    sc: &mut NemoChonkScratch,
    slot_idxs: &[usize],
    anchors: &[i32],
    max_d_per_lane: &[usize],
    temps: &[f32],
    top_ps: &[f32],
    min_ps: &[f32],
    top_ks: &[usize],
    rep_pens: &[f32],
    freq_pens: &[f32],
    pres_pens: &[f32],
    rng_states: &mut [u64],
    conf_stop: f32,
    mut graphs: Option<&mut GraphCache<NcGraphKey, ()>>,
) -> Result<(Vec<Vec<u32>>, Vec<Vec<Vec<(u32, f32)>>>, Vec<Vec<f32>>, Vec<usize>)> {
    let batch_b = slot_idxs.len();
    let max_d = max_d_per_lane.iter().copied().max().unwrap_or(0).min(8);
    if batch_b == 0 || max_d == 0 {
        return Ok((
            vec![Vec::new(); batch_b],
            vec![Vec::new(); batch_b],
            vec![Vec::new(); batch_b],
            vec![0usize; batch_b],
        ));
    }
    ensure!(
        batch_b <= NC_MAX_SPEC_LANES && anchors.len() == batch_b && rng_states.len() == batch_b,
        "invalid forward_mtp_batched_draft_gpu B={batch_b}"
    );
    let dh = model
        .draft_head
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("MTP draft_head missing for batched GPU draft"))?;
    ensure!(
        !matches!(model.output, crate::nemochonk::gpu::weights::NemoChonkDenseDev::Nvfp4 { .. }),
        "forward_mtp_batched_draft_gpu requires Bf12/Bf16B32/Mxfp8 output head"
    );

    let top_ks_i32: Vec<i32> = top_ks.iter().map(|&tk| tk as i32).collect();
    let zero_round_cnts = [0i32; NC_MAX_SPEC_LANES];
    let mut hist_ptrs = [0u64; NC_MAX_SPEC_LANES];
    if xport.world <= 1 {
        for (b, &sidx) in slot_idxs.iter().enumerate() {
            hist_ptrs[b] = sc.pen_hist_ptr_opt(sidx);
        }
    }
    {
        let mut ring = k.dma_ring().lock();
        let mut up = ring.begin_upload_raw(k.stream());
        up.push_slice(dp(&sc.tok_ids), anchors)?;
        up.push_slice(dp(&sc.vp_temps), temps)?;
        up.push_slice(dp(&sc.vp_top_ps), top_ps)?;
        up.push_slice(dp(&sc.vp_min_ps), min_ps)?;
        up.push_slice(dp(&sc.vp_top_ks), &top_ks_i32)?;
        up.push_slice(dp(&sc.vp_rep_pens), rep_pens)?;
        up.push_slice(dp(&sc.vp_freq_pens), freq_pens)?;
        up.push_slice(dp(&sc.vp_pres_pens), pres_pens)?;
        up.push_slice(dp(&sc.vp_rng_states), rng_states)?;
        up.push_slice(dp(&sc.vp_hist_ptrs), &hist_ptrs[..batch_b])?;
        up.push_slice(dp(&sc.vp_round_tok_cnts), &zero_round_cnts[..batch_b])?;
        up.commit()?;
    }

    let n_cand = mtp_rerank_count(model);
    let v0 = model.shard.v0;
    let kk = 64usize;
    let vocab_sz = model.cfg.vocab_size;

    for d in 0..max_d {
        let h_src = if d == 0 {
            MtpBatchedHSrc::SlotH
        } else {
            MtpBatchedHSrc::ScratchMtpH
        };
        forward_mtp_batched_lanes_inner(
            k,
            model,
            xport,
            slots,
            sc,
            slot_idxs,
            None,
            h_src,
            true,
            graphs.as_deref_mut(),
        )?;

        launch_mtp_draft_shortlist_and_rerank(
            k,
            model,
            dh,
            dp(&sc.mtp_h),
            dp(&sc.logits_f32),
            dp(&sc.draft_cand_ids),
            dp(&sc.draft_cand_vals),
            dp(&sc.oov_rows),
            batch_b,
        )?;
        if xport.world <= 1 {
            k.sort_rerank_top64_batch_f32(
                dp(&sc.draft_cand_ids),
                dp(&sc.draft_cand_vals),
                dp(&sc.topk_ids),
                dp(&sc.topk_vals),
                n_cand,
                kk,
                v0,
                0,
                batch_b,
            )?;
        } else {
            let world = xport.world;
            let rank = xport.rank;
            // `2 * batch_b * 64` is already a multiple of 4 floats (`[world, batch_b, 64] uint2` layout).
            let stride_f32 = 2 * batch_b * kk;
            let ar_base = dp(&sc.ar_f32) + (rank * stride_f32 * 4) as u64;
            k.sort_rerank_top64_batch_f32(
                dp(&sc.draft_cand_ids),
                dp(&sc.draft_cand_vals),
                0,
                0,
                n_cand,
                kk,
                v0,
                ar_base,
                batch_b,
            )?;
            let spans: Vec<(usize, usize)> = (0..world)
                .map(|rk| (rk * stride_f32 * 4, stride_f32 * 4))
                .collect();
            xport.all_gather_bytes(&k.dev, k.stream(), dp(&sc.ar_f32), &spans)?;
            k.topk64_chunk_merge_f32(
                dp(&sc.ar_f32),
                dp(&sc.topk_ids),
                dp(&sc.topk_vals),
                batch_b,
                kk,
                world,
                0,
            )?;
        }

        let off_tok = d * batch_b;
        let next_tok_ptr = if d + 1 < max_d {
            dp(&sc.tok_ids)
        } else {
            0
        };
        k.draft_pick_batch_f32(
            dp(&sc.topk_ids),
            dp(&sc.topk_vals),
            batch_b,
            kk,
            vocab_sz,
            dp(&sc.vp_temps),
            dp(&sc.vp_top_ps),
            dp(&sc.vp_min_ps),
            dp(&sc.vp_top_ks),
            dp(&sc.vp_rep_pens),
            dp(&sc.vp_freq_pens),
            dp(&sc.vp_pres_pens),
            dp(&sc.vp_hist_ptrs),
            dp(&sc.vp_round_toks),
            dp(&sc.vp_round_tok_cnts),
            8,
            dp(&sc.vp_rng_states),
            dp(&sc.vp_out_emitted) + (off_tok * 4) as u64,
            dp(&sc.vp_draft_confs) + (off_tok * 4) as u64,
            dp(&sc.vp_q_ids) + (off_tok * 64 * 4) as u64,
            dp(&sc.vp_q_probs) + (off_tok * 64 * 4) as u64,
            dp(&sc.vp_q_cnt) + (off_tok * 4) as u64,
            next_tok_ptr,
        )?;
    }

    if xport.rank != 0 {
        return Ok((
            vec![Vec::new(); batch_b],
            vec![Vec::new(); batch_b],
            vec![Vec::new(); batch_b],
            vec![max_d; batch_b],
        ));
    }

    let tot_rows = max_d * batch_b;
    let mut h_toks = vec![0i32; tot_rows];
    let mut h_confs = vec![0.0f32; tot_rows];
    let mut h_qcnt = vec![0i32; tot_rows];
    let mut h_qids = vec![0u32; tot_rows * 64];
    let mut h_qprobs = vec![0.0f32; tot_rows * 64];
    {
        let mut ring = k.dma_ring().lock();
        let mut rb = ring.begin_readback_raw(k.stream());
        rb.push_dev(dp(&sc.vp_out_emitted), std::mem::size_of_val(&h_toks[..]))?;
        rb.push_dev(dp(&sc.vp_draft_confs), std::mem::size_of_val(&h_confs[..]))?;
        rb.push_dev(dp(&sc.vp_q_cnt), std::mem::size_of_val(&h_qcnt[..]))?;
        rb.push_dev(dp(&sc.vp_q_ids), std::mem::size_of_val(&h_qids[..]))?;
        rb.push_dev(dp(&sc.vp_q_probs), std::mem::size_of_val(&h_qprobs[..]))?;
        rb.push_dev(dp(&sc.vp_rng_states), std::mem::size_of_val(rng_states))?;
        let ticket = rb.commit()?;
        k.sync()?;
        ring.readback_copy_slice(&ticket, 0, &mut h_toks);
        ring.readback_copy_slice(&ticket, 1, &mut h_confs);
        ring.readback_copy_slice(&ticket, 2, &mut h_qcnt);
        ring.readback_copy_slice(&ticket, 3, &mut h_qids);
        ring.readback_copy_slice(&ticket, 4, &mut h_qprobs);
        ring.readback_copy_slice(&ticket, 5, rng_states);
    }

    let mut drafts_out = vec![Vec::new(); batch_b];
    let mut qdists_out = vec![Vec::new(); batch_b];
    let mut confs_out = vec![Vec::new(); batch_b];
    let mtp_written = vec![max_d; batch_b];

    for b in 0..batch_b {
        let lim = max_d_per_lane[b].min(max_d);
        let mut cum_p = 1.0f32;
        for d in 0..lim {
            let r = d * batch_b + b;
            let raw = h_toks[r];
            if raw < 0 || (raw as usize) >= vocab_sz {
                break;
            }
            let tid = raw as u32;
            let pd = h_confs[r].clamp(0.0, 1.0);
            let qc = (h_qcnt[r] as usize).min(64);
            let qbase = r * 64;
            let mut qd = Vec::with_capacity(qc.max(1));
            if qc > 0 {
                for j in 0..qc {
                    qd.push((h_qids[qbase + j], h_qprobs[qbase + j]));
                }
            } else {
                qd.push((tid, 1.0));
            }
            drafts_out[b].push(tid);
            qdists_out[b].push(qd);
            confs_out[b].push(pd);
            cum_p *= pd;
            // GPU already computed all `lim` draft steps; inside the `BM=8` verify tile (`1 + lim <= 8`)
            // extra verify rows share the exact same weight bandwidth, so only prune truly dead tails (`< 0.05`).
            let eff_stop = if 1 + lim <= 8 {
                conf_stop.min(0.05)
            } else {
                conf_stop
            };
            if conf_stop > 0.0 && d + 1 < lim && cum_p < eff_stop {
                break;
            }
        }
    }

    Ok((drafts_out, qdists_out, confs_out, mtp_written))
}

/// Boot-time CUDA Graph precapture (`ST-GRAPH-001`) on `slot_tag`: captures dense-context trunk
/// graphs (`m = 1` plain, `m = 2..=8` speculative verify) + MTP single-step graphs (`h_src = 2, 1`,
/// with and without draft-head logits) so the VERY FIRST request hits zero graph-capture jitter!
/// Caller must ensure VMM pages cover at least `8` tokens on `state`; restores `state.reset(k)` on exit.
#[allow(clippy::too_many_arguments)]
pub fn precapture_decode_graphs(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    graphs: &mut GraphCache<NcGraphKey, ()>,
    slot_tag: usize,
    mtp_on: bool,
) -> Result<()> {
    let _ = precapture_decode_graphs_with_taps(
        k, model, xport, state, sc, graphs, slot_tag, mtp_on, None,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn precapture_decode_graphs_with_taps(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    graphs: &mut GraphCache<NcGraphKey, ()>,
    slot_tag: usize,
    mtp_on: bool,
    df2_taps: Option<Df2TapSpec<'_>>,
) -> Result<f64> {
    state.reset(k)?;
    let dummy = [1i32, 2, 3, 4, 5, 6, 7, 8];
    // 1. Trunk m=1 plain (all_row_logits=false, record_journal=false)
    state.seq_len = 0;
    forward_trunk_tokens_with_taps_inner(
        k, model, xport, state, sc, &dummy[..1], false, false, Some(graphs), slot_tag, None, None, true,
    )?;
    // 2. Trunk m=2..=8 speculative verify (record_journal=true, all_row_logits=true; all fit 1 ks8_m8 tile!)
    for m in 2usize..=8usize {
        state.seq_len = 0;
        forward_trunk_tokens_with_taps_inner(
            k, model, xport, state, sc, &dummy[..m], true, true, Some(graphs), slot_tag, None, None, true,
        )?;
    }
    // 2a. Pre-warm `T >= 0` `W6Cert`/`W4Cert` certified LM-head graphs (`w4c_mode = 1`) for `m = 1..=8`!
    if sc.w4_cert.is_some() {
        for m in 1usize..=8usize {
            if let Some(plan) = build_w4cert_plan_greedy(sc, m, true, false) {
                state.seq_len = 0;
                forward_trunk_tokens_with_taps_inner_ex(
                    k, model, xport, state, sc, &dummy[..m], m > 1, m > 1, Some(graphs), slot_tag,
                    None, None, true, false, Some(&plan),
                )?;
            }
        }
    }
    // 2b. DFlash2-tap variants (`m=1` plain fallback + `m=2..=8` speculative verify, + `W6Cert`/`W4Cert`!)
    if let Some(ts) = df2_taps {
        state.seq_len = 0;
        forward_trunk_tokens_with_taps_inner(
            k, model, xport, state, sc, &dummy[..1], false, false, Some(graphs), slot_tag, None, Some(ts), true,
        )?;
        for m in 2usize..=8usize {
            state.seq_len = 0;
            forward_trunk_tokens_with_taps_inner(
                k, model, xport, state, sc, &dummy[..m], true, true, Some(graphs), slot_tag, None, Some(ts), true,
            )?;
        }
        if sc.w4_cert.is_some() {
            for m in 1usize..=8usize {
                if let Some(plan) = build_w4cert_plan_greedy(sc, m, true, false) {
                    state.seq_len = 0;
                    forward_trunk_tokens_with_taps_inner_ex(
                        k, model, xport, state, sc, &dummy[..m], m > 1, m > 1, Some(graphs), slot_tag,
                        None, Some(ts), true, false, Some(&plan),
                    )?;
                }
            }
        }
    }
    // 3. Bundled MTP single-step graphs (h_src=2 & 1 with logits, h_src=2 without logits)
    if mtp_on && model.mtp.is_some() && state.mtp_cache.is_some() {
        for &(h_src, with_lg) in &[(2u8, true), (1u8, true), (2u8, false)] {
            state.mtp_seq_len = 0;
            forward_mtp_step_graphed(k, model, xport, state, sc, 1, h_src, with_lg, Some(graphs), slot_tag)?;
        }
    }
    graphs.pin_all();
    // Seed warm `m=1` baseline latency at boot so Request 1 never injects an unrequested `seed_plain_probe` step.
    k.sync()?;
    let t_plain = std::time::Instant::now();
    state.seq_len = 0;
    forward_trunk_tokens_with_taps_inner(
        k, model, xport, state, sc, &dummy[..1], false, false, Some(graphs), slot_tag, None, None, false,
    )?;
    k.sync()?;
    let plain_ms = t_plain.elapsed().as_secs_f64() * 1e3;
    state.reset(k)?;
    k.sync()?;
    Ok(plain_ms)
}

/// Boot-time cuBLASLt heuristic & wide prefill warmup (`ST-GRAPH-011` / `ST-IO-008`) on `state`:
/// populates cuBLASLt GEMM plans across chunk widths and exercises 1 wide (`m=64`) prefill chunk +
/// MTP step so the very first prompt pays zero cold cuBLASLt/kernel JIT stalls.
#[allow(clippy::too_many_arguments)]
pub fn warm_prefill_plans(
    k: &NemoChonkKernels,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    state: &mut NemoChonkState,
    sc: &mut NemoChonkScratch,
    mtp_on: bool,
) -> Result<()> {
    if crate::opts::on(crate::opt!("exl3-no-prefill-warmup")) {
        return Ok(());
    }
    let dim = model.cfg.dim;
    let d_lat = model.cfg.moe.expert_latent_dim;
    let tp_dist = xport.world > 1;
    let solo = crate::nemochonk::model::scratch::resolve_prefill_solo_chunk(model.shard.world)
        .min(sc.max_m);
    let inter = crate::nemochonk::model::scratch::NC_INTERLEAVE_CHUNK.min(solo);
    let mut widths = vec![64usize, 512usize, inter, solo];
    widths.sort_unstable();
    widths.dedup();

    let mut warmed_gdp = false;
    let mut warmed_dsa = false;
    let mut warmed_dense = false;
    let mut warmed_moe = false;
    for blk in &model.blocks {
        match &blk.mixer {
            MixerDev::Gdp(gdp) if !warmed_gdp => {
                warmed_gdp = true;
                for &w in &widths {
                    k.dense_gemm(&gdp.w_qkvz, dp(&sc.x_attn), dp(&sc.gdp_qkvz), w, dim)?;
                    k.dense_gemm(&gdp.w_ab, dp(&sc.x_attn), dp(&sc.gdp_ab), w, dim)?;
                    k.dense_gemm_f32(&gdp.wo, dp(&sc.gdp_o_norm), dp(&sc.ar_f32), w, model.shard.gdp_hn * 64, false)?;
                }
            }
            MixerDev::Dsa(dsa) if !warmed_dsa => {
                warmed_dsa = true;
                for &w in &widths {
                    k.dense_gemm(&dsa.w_qkv, dp(&sc.x_attn), dp(&sc.dsa_qkv), w, dim)?;
                    k.dense_gemm_f32(&dsa.wo, dp(&sc.dsa_o), dp(&sc.ar_f32), w, model.shard.dsa_hn * 256, false)?;
                    if let Some(ref idx_w) = dsa.indexer {
                        k.dense_gemm(&idx_w.wk, dp(&sc.x_attn), dp(&sc.dsa_idx_k_raw), w, dim)?;
                        k.dense_gemm(&idx_w.wq_b, dp(&sc.dsa_idx_q_in), dp(&sc.dsa_idx_q_bf16), w, dim)?;
                        k.dense_gemm(&idx_w.weights_proj, dp(&sc.x_attn), dp(&sc.dsa_idx_w_bf16), w, dim)?;
                    }
                }
            }
            _ => {}
        }
        match &blk.ffn {
            FfnDev::Dense { w1, w2, .. } if !warmed_dense => {
                warmed_dense = true;
                for &w in &widths {
                    k.dense_gemm(w1, dp(&sc.x_attn), dp(&sc.ffn_h), w, dim)?;
                    k.dense_gemm(w2, dp(&sc.ffn_h), dp(&sc.u_shared), w, model.shard.ff_ns)?;
                }
            }
            FfnDev::ShortcutMoe { moe, .. } if !warmed_moe => {
                warmed_moe = true;
                for &w in &widths {
                    k.dense_gemm_f32(&moe.gate_w, dp(&sc.x_sc), dp(&sc.moe_logits), w, dim, false)?;
                    k.dense_gemm(&moe.down_proj, dp(&sc.x_sc), dp(&sc.moe_z_in), w, dim)?;
                    k.dense_gemm(&moe.shared_w1, dp(&sc.x_attn), dp(&sc.ffn_h), w, dim)?;
                    k.dense_gemm(&moe.shared_w2, dp(&sc.ffn_h), dp(&sc.u_shared), w, model.shard.sh_ns)?;
                    if tp_dist {
                        let zp = dp(&sc.moe_z_norm) + (model.shard.lat_i0 * 2) as u64;
                        k.dense_gemm_f32(&moe.up_proj, zp, dp(&sc.ar_f32), w, d_lat, false)?;
                    } else {
                        k.dense_gemm(&moe.up_proj, dp(&sc.moe_z_norm), dp(&sc.u_routed), w, d_lat)?;
                    }
                }
            }
            _ => {}
        }
        if warmed_gdp && warmed_dsa && warmed_dense && warmed_moe {
            break;
        }
    }

    // Exercise one 128-token (`>= use_sp`) wide prefill chunk so wide DSA TC, SP collectives & MoE kernels are warm.
    state.reset(k)?;
    let dummy = vec![1i32; 128.min(state.max_seq)];
    if !dummy.is_empty() {
        forward_trunk_prefill_chunk(k, model, xport, state, sc, &dummy, None, None, 0, true)?;
        if mtp_on && model.mtp.is_some() && state.mtp_cache.is_some() {
            forward_mtp_step(k, model, xport, state, sc, &dummy, dp(&sc.h_final), false)?;
        }
    }
    state.reset(k)?;
    k.sync()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::config::{NemoChonkConfig, NemoChonkDenseDtype, NemoChonkKvDtype};
    use crate::nemochonk::tp::shard::NemoChonkShard;
    use cudarc::driver::CudaDevice;
    use std::path::Path;

    fn read_f32_bin(path: &Path) -> Vec<f32> {
        let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn read_i32_bin(path: &Path) -> Vec<i32> {
        let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        b.chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn cos_sim(a: &[f32], b: &[f32]) -> (f64, f32) {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_diff = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
            max_diff = max_diff.max((x - y).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        (cos, max_diff)
    }

    fn top5(logits: &[f32]) -> Vec<(usize, f32)> {
        let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(5);
        pairs
    }

    #[test]
    #[ignore = "loads live 59 GiB NemoChonk-Nano-95B weights on GPU"]
    fn live_nano_gpu_parity() {
        let model_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        let oracle_dir = Path::new("/tmp/nano_oracle_raw");
        assert!(model_dir.join("params.json").is_file(), "missing Nano model");
        assert!(oracle_dir.join("logits_last.f32").is_file(), "missing oracle tensors");

        let dev = CudaDevice::new(0).expect("cuda device 0");
        let k = NemoChonkKernels::load(&dev).expect("load gpu_nemochonk.ptx");
        let cfg = NemoChonkConfig::from_dir(model_dir).expect("parse params.json");
        let shard = NemoChonkShard::solo(&cfg).expect("solo shard");
        let xport = NemoChonkXport::solo(cfg.dim);

        let model = NemoChonkModelDev::load_staged(
            &dev,
            model_dir,
            &cfg,
            &shard,
            NemoChonkDenseDtype::Bf12,
            true,
        )
        .expect("load Nano-95B");

        let mut state = NemoChonkState::alloc(&dev, &cfg, &shard, 4096, NemoChonkKvDtype::Bf16, true)
            .expect("alloc state");
        let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, 4096).expect("alloc scratch");

        let tokens = read_i32_bin(&oracle_dir.join("tokens.i32"));
        let want_blocks = [0usize, 1, 2, 3, 4, 39];
        let mut hook = ParityHook {
            want_blocks: &want_blocks,
            captures: Vec::new(),
        };

        forward_trunk_tokens(
            k,
            &model,
            &xport,
            &mut state,
            &mut sc,
            &tokens,
            false,
            false,
            None,
            0,
            Some(&mut hook),
        )
        .expect("trunk forward");
        k.sync().expect("sync");

        for (blk_id, got) in &hook.captures {
            let want = read_f32_bin(&oracle_dir.join(format!("b{blk_id:02}_R.f32")));
            let (cos, md) = cos_sim(got, &want);
            eprintln!("[parity] block {blk_id:02}: cos={cos:.6} max_abs_diff={md:.4}");
            assert!(cos > 0.995, "block {blk_id:02} cos={cos:.6} too low!");
        }

        let h_raw = dev.dtoh_sync_copy(&sc.h_final).unwrap();
        let h_got: Vec<f32> = h_raw[..tokens.len() * cfg.dim]
            .iter()
            .map(|&u| crate::nemochonk::config::bf16_to_f32(u))
            .collect();
        let h_want = read_f32_bin(&oracle_dir.join("h_final.f32"));
        let (h_cos, h_md) = cos_sim(&h_got, &h_want);
        eprintln!("[parity] h_final: cos={h_cos:.6} max_abs_diff={h_md:.4}");
        assert!(h_cos > 0.995, "h_final cos={h_cos:.6}");

        let lg_raw = dev.dtoh_sync_copy(&sc.logits_f32).unwrap();
        let lg_got = &lg_raw[..cfg.vocab_size];
        let lg_want = read_f32_bin(&oracle_dir.join("logits_last.f32"));
        let (lg_cos, lg_md) = cos_sim(lg_got, &lg_want);
        let got_t5 = top5(lg_got);
        let want_t5 = top5(&lg_want);
        eprintln!("[parity] trunk logits: cos={lg_cos:.6} max_abs_diff={lg_md:.4}");
        eprintln!("  got  top5: {got_t5:?}");
        eprintln!("  want top5: {want_t5:?}");
        // Also compare 19x m=1 sequential decode vs PyTorch FP32 oracle for exact baseline check
        {
            let mut st_seq = NemoChonkState::alloc(&dev, &cfg, &shard, 4096, NemoChonkKvDtype::Bf16, false).unwrap();
            let mut sc_seq = NemoChonkScratch::alloc(&dev, &cfg, &shard, 4096).unwrap();
            for (ti, &tok) in tokens.iter().enumerate() {
                forward_trunk_tokens(k, &model, &xport, &mut st_seq, &mut sc_seq, &[tok], false, ti + 1 == tokens.len(), None, 99, None).unwrap();
            }
            k.sync().unwrap();
            let lg_sq = dev.dtoh_sync_copy(&sc_seq.logits_f32).unwrap();
            let (sq_cos, sq_md) = cos_sim(&lg_sq[..cfg.vocab_size], &lg_want);
            let (pf_vs_sq, pf_sq_md) = cos_sim(lg_got, &lg_sq[..cfg.vocab_size]);
            eprintln!("[parity] 19x m=1 seq vs PyTorch: cos={sq_cos:.6} md={sq_md:.4} | m=19 prefill vs seq: cos={pf_vs_sq:.6} md={pf_sq_md:.4}");
            assert!(sq_cos > 0.996, "19x m=1 seq vs PyTorch cos={sq_cos:.6}");
            // Vectorized warp-split sequential decode sits closer to PyTorch FP32 (0.9981+)
            // than BF16-TC prefill (~0.9948), giving a tight ~0.9943 pairwise cosine floor.
            assert!(pf_vs_sq > 0.994, "m=19 prefill vs seq cos={pf_vs_sq:.6}");
        }
        assert!(lg_cos > 0.994, "trunk logits cos={lg_cos:.6}");
        assert_eq!(got_t5[0].0, want_t5[0].0, "trunk top-1 mismatch!");

        // Verify radix GPU `topk64_f32` is 100% bit-exact against CPU full sort across 262,144 logits!
        let gpu_tk = topk64_vocab_parallel(k, &model, &xport, &sc, 1, 64).expect("topk64_f32");
        let mut cpu_all: Vec<(f32, u32)> = lg_got
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as u32))
            .collect();
        cpu_all.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        cpu_all.truncate(64);
        assert_eq!(gpu_tk[0].len(), 64);
        for i in 0..64 {
            assert_eq!(
                gpu_tk[0][i].1, cpu_all[i].1,
                "topk64 rank {i} id mismatch: gpu={:?} cpu={:?}",
                gpu_tk[0][i], cpu_all[i]
            );
            assert_eq!(
                gpu_tk[0][i].0.to_bits(),
                cpu_all[i].0.to_bits(),
                "topk64 rank {i} val bit mismatch: gpu={:?} cpu={:?}",
                gpu_tk[0][i], cpu_all[i]
            );
        }
        eprintln!("[parity] radix topk64_f32: 64/64 exact bit-identical match on V=262144!");

        // Verify ST-SPEC-047 / ST-SAMP-014 Two-Stage 2-bit Lloyd-Max Draft Head + Exact BF12 Re-Rank on trunk hidden state!
        if let Some(ref dh) = model.draft_head {
            let n_cand = (if dh.is_lloyd2 { 512usize } else { 256usize }).min(cfg.vocab_size);
            let last_h = dp(&sc.h_final) + ((tokens.len() - 1) * cfg.dim * 2) as u64;
            k.draft_head_f32(dh, last_h, dp(&sc.logits_f32), 1).expect("draft_head");
            k.topk256_shortlist_f32(dp(&sc.logits_f32), dp(&sc.draft_cand_ids), cfg.vocab_size, n_cand)
                .expect("topk_shortlist");
            k.rerank_shortlist_f32(&model.output, last_h, dp(&sc.draft_cand_ids), dp(&sc.draft_cand_vals), n_cand)
                .expect("rerank_shortlist");
            let ts_top64 = draft_sample_from_rerank(k, &model, &xport, &sc, 64).expect("draft_sample_from_rerank");
            assert_eq!(ts_top64[0].1, cpu_all[0].1, "TwoStage top-1 != exact full LM-Head top-1!");
            let exact_top16: std::collections::HashSet<u32> = cpu_all[..16].iter().map(|x| x.1).collect();
            let hit16 = ts_top64.iter().filter(|x| exact_top16.contains(&x.1)).count();
            let max_top1_err = (ts_top64[0].0 - cpu_all[0].0).abs();
            eprintln!(
                "[parity] ST-SPEC-047 TwoStage Draft Head (lloyd2={} n_cand={n_cand}): top-1 exact match (id={}, err={max_top1_err:.6}), top-16 recall={hit16}/16!",
                dh.is_lloyd2, ts_top64[0].1
            );
            assert!(max_top1_err < 1e-3, "TwoStage re-rank logit err {max_top1_err} too high!");
            assert!(hit16 >= 14, "TwoStage top-16 recall {hit16}/16 too low!");
        }

        // ---- MTP depth 0, 1, 2 parity! ----
        let trunk_top1 = got_t5[0].0 as i32;
        let mut shifted = tokens[1..].to_vec();
        shifted.push(trunk_top1);
        let h_final_ptr = dp(&sc.h_final);
        forward_mtp_step(k, &model, &xport, &mut state, &mut sc, &shifted, h_final_ptr, true)
            .expect("mtp d0");
        k.sync().unwrap();

        let mut last_draft = 0i32;
        for d in 0..3 {
            let lg_m_raw = dev.dtoh_sync_copy(&sc.logits_f32).unwrap();
            let lg_m = &lg_m_raw[..cfg.vocab_size];
            let lg_w = read_f32_bin(&oracle_dir.join(format!("mtp_d{d}_logits.f32")));
            let (mc, mm) = cos_sim(lg_m, &lg_w);
            let gt5 = top5(lg_m);
            let wt5 = top5(&lg_w);
            eprintln!("[parity] MTP depth {d}: cos={mc:.6} max_abs_diff={mm:.4}");
            eprintln!("  got  top5: {gt5:?}");
            eprintln!("  want top5: {wt5:?}");
            assert!(mc > 0.99, "MTP d{d} cos={mc:.6}");
            assert_eq!(gt5[0].0, wt5[0].0, "MTP d{d} top-1 mismatch!");
            last_draft = gt5[0].0 as i32;
            if d < 2 {
                let h_row_ptr = if d == 0 {
                    dp(&sc.mtp_h) + ((tokens.len() - 1) * cfg.dim * 2) as u64
                } else {
                    dp(&sc.mtp_h)
                };
                forward_mtp_step(k, &model, &xport, &mut state, &mut sc, &[last_draft], h_row_ptr, true)
                    .expect("mtp next depth");
                k.sync().unwrap();
            }
        }

        // ---- Test CUDA Graph + GDP Speculative Rollback bit-exactness! ----
        let mut graphs: GraphCache<NcGraphKey, ()> = GraphCache::new(8);
        let snap_pre = state.snapshot_gdp(&dev).unwrap();
        let pre_pos = state.seq_len;
        let draft_seq = [trunk_top1, last_draft, 1073, 2731];

        // Path A: 4 sequential m=1 steps through CUDA Graph
        let mut seq_ids = Vec::new();
        let mut seq_rows = Vec::new();
        for &tok in &draft_seq {
            forward_trunk_tokens(k, &model, &xport, &mut state, &mut sc, &[tok], false, true, Some(&mut graphs), 0, None)
                .expect("graph m=1");
            k.sync().unwrap();
            let row = dev.dtoh_sync_copy(&sc.logits_f32).unwrap()[..cfg.vocab_size].to_vec();
            seq_rows.push(row);
            let am = argmax_vocab_parallel(k, &model, &xport, &sc, 1).unwrap();
            seq_ids.push(am[0].0);
        }

        // Path B: restore to pre_pos, run m=4 verify with journal (RO, 0 mutation of live GDP state), rollback to n_accept=2, then 2x m=1!
        state.restore_gdp(k, &snap_pre).unwrap();
        state.seq_len = pre_pos;
        forward_trunk_tokens(k, &model, &xport, &mut state, &mut sc, &draft_seq, true, true, Some(&mut graphs), 0, None)
            .expect("graph m=4 verify");
        k.sync().unwrap();
        let ro_chk = state.snapshot_gdp(&dev).unwrap();
        assert_eq!(ro_chk.gdp_states, snap_pre.gdp_states, "RO m=4 verify mutated live GDP state!");
        assert_eq!(ro_chk.gdp_conv_q, snap_pre.gdp_conv_q, "RO m=4 verify mutated live GDP conv_q!");
        let ver_rows: Vec<Vec<f32>> = {
            let vn = cfg.vocab_size;
            let all = dev.dtoh_sync_copy(&sc.logits_f32).unwrap();
            (0..4).map(|r| all[r * vn..(r + 1) * vn].to_vec()).collect()
        };
        let ver_ids = argmax_vocab_parallel(k, &model, &xport, &sc, 4).unwrap();
        let ver_u32: Vec<u32> = ver_ids.iter().map(|x| x.0).collect();
        eprintln!("[parity] CUDA-Graph m=1 seq: {seq_ids:?} vs m=4 verify: {ver_u32:?}");
        assert_eq!(seq_ids, ver_u32, "m=4 verify != 4x m=1 sequential!");

        rollback_after_verify(k, &mut state, &sc, pre_pos, 2).expect("rollback to 2");
        let mut post_rb = Vec::new();
        for (ri, &tok) in draft_seq[2..].iter().enumerate() {
            forward_trunk_tokens(k, &model, &xport, &mut state, &mut sc, &[tok], false, true, Some(&mut graphs), 0, None)
                .expect("post-rollback m=1");
            k.sync().unwrap();
            let row = dev.dtoh_sync_copy(&sc.logits_f32).unwrap()[..cfg.vocab_size].to_vec();
            let (cos_seq, _) = cos_sim(&seq_rows[2 + ri], &row);
            let (cos_ver, _) = cos_sim(&ver_rows[2 + ri], &row);
            let am = argmax_vocab_parallel(k, &model, &xport, &sc, 1).unwrap();
            let got = am[0].0;
            let rb_t5 = top5(&row);
            eprintln!("[parity] post-rollback[{ri}]: got={got} vs ver={} seq={} cos_ver={cos_ver:.6} cos_seq={cos_seq:.6}", ver_u32[2 + ri], seq_ids[2 + ri]);
            assert!(cos_seq >= 0.993 && cos_ver >= 0.993, "post-rollback[{ri}] cos too low (ver={cos_ver:.6}, seq={cos_seq:.6})");
            assert!(
                rb_t5.iter().any(|&(id, _)| id == ver_u32[2 + ri] as usize || id == seq_ids[2 + ri] as usize),
                "post-rollback[{ri}] top5={rb_t5:?} missed expected ver={} / seq={}",
                ver_u32[2 + ri],
                seq_ids[2 + ri]
            );
            post_rb.push(got);
        }
        eprintln!("[parity] post-rollback [2..4]: {post_rb:?} vs seq [2..4]: {:?}", &seq_ids[2..]);

        // ---- Wave-3B: Verify Multi-Lane Batched Trunk (B=2, M_tot=8 packed verify + per-lane rollback + plain B=2) ----
        let mut state1 = NemoChonkState::alloc(&dev, &cfg, &shard, 4096, NemoChonkKvDtype::Bf16, true)
            .expect("alloc state1");
        let tokens_b: Vec<i32> = tokens.iter().rev().copied().collect();
        forward_trunk_tokens(k, &model, &xport, &mut state1, &mut sc, &tokens_b, false, false, None, 1, None)
            .expect("prefill state1");
        let snap1_pre = state1.snapshot_gdp(&dev).unwrap();
        let pre_pos1 = state1.seq_len;
        let draft_seq_b = [1073i32, 2731, 34, 9];
        let mut seq_ids_b = Vec::new();
        let mut solo_rows_b = Vec::new();
        for &tok in &draft_seq_b {
            forward_trunk_tokens(k, &model, &xport, &mut state1, &mut sc, &[tok], false, true, None, 1, None)
                .expect("solo state1 m=1");
            k.sync().unwrap();
            solo_rows_b.push(dev.dtoh_sync_copy(&sc.logits_f32).unwrap()[..cfg.vocab_size].to_vec());
            let am = argmax_vocab_parallel(k, &model, &xport, &sc, 1).unwrap();
            seq_ids_b.push(am[0].0);
        }
        state1.restore_gdp(k, &snap1_pre).unwrap();
        state1.seq_len = pre_pos1;
        forward_trunk_tokens(k, &model, &xport, &mut state1, &mut sc, &draft_seq_b, true, true, None, 1, None)
            .expect("solo state1 m=4 verify");
        k.sync().unwrap();
        let ver_rows_b: Vec<Vec<f32>> = {
            let vn = cfg.vocab_size;
            let all = dev.dtoh_sync_copy(&sc.logits_f32).unwrap();
            (0..4).map(|r| all[r * vn..(r + 1) * vn].to_vec()).collect()
        };

        // Restore both slots and run ONE packed batched verify (B=2, M_tot=8, record_journal=true)
        state.restore_gdp(k, &snap_pre).unwrap();
        state.seq_len = pre_pos;
        state1.restore_gdp(k, &snap1_pre).unwrap();
        state1.seq_len = pre_pos1;
        let mut slots = [state, state1];
        let packed_toks: Vec<i32> = draft_seq.iter().chain(draft_seq_b.iter()).copied().collect();
        let lanes_ver = [
            BatchedLaneDesc { slot_idx: 0, row_start: 0, row_len: 4 },
            BatchedLaneDesc { slot_idx: 1, row_start: 4, row_len: 4 },
        ];
        forward_trunk_batched_lanes(k, &model, &xport, &mut slots, &mut sc, &lanes_ver, &packed_toks, true, None)
            .expect("batched packed verify B=2 M=8");
        k.sync().unwrap();
        let bat_ver_rows: Vec<Vec<f32>> = {
            let vn = cfg.vocab_size;
            let all = dev.dtoh_sync_copy(&sc.logits_f32).unwrap();
            (0..8).map(|r| all[r * vn..(r + 1) * vn].to_vec()).collect()
        };
        let bat_ver_ids: Vec<u32> = argmax_vocab_parallel(k, &model, &xport, &sc, 8)
            .unwrap()
            .into_iter()
            .map(|x| x.0)
            .collect();
        eprintln!("[parity] Wave-3B batched verify lane0: {:?} vs solo: {:?}", &bat_ver_ids[0..4], &seq_ids);
        eprintln!("[parity] Wave-3B batched verify lane1: {:?} vs solo: {:?}", &bat_ver_ids[4..8], &seq_ids_b);
        for (ri, (got, want)) in bat_ver_rows[0..4].iter().zip(ver_rows.iter()).enumerate() {
            let (c, _) = cos_sim(got, want);
            let wt5 = top5(want);
            assert!(c >= 0.993, "batched verify lane0[{ri}] cos={c:.6} < 0.993");
            if wt5[0].1 - wt5[1].1 > 0.25 {
                assert_eq!(bat_ver_ids[ri], ver_u32[ri], "batched verify lane0[{ri}] top-1 mismatch!");
            }
        }
        for (ri, ((got, want_m1), want_m4)) in bat_ver_rows[4..8]
            .iter()
            .zip(solo_rows_b.iter())
            .zip(ver_rows_b.iter())
            .enumerate()
        {
            let (cm1, _) = cos_sim(got, want_m1);
            let (cm4, _) = cos_sim(got, want_m4);
            let (c14, _) = cos_sim(want_m4, want_m1);
            eprintln!("[parity] Wave-3B lane1[{ri}]: bat_vs_m4={cm4:.6} bat_vs_m1={cm1:.6} m4_vs_m1={c14:.6}");
            // Batched verify runs batched GDP SIMT16 just like solo m=4 (`ver_rows_b`), while solo m=1
            // uses recurrent GDP (different FP32 reduction order on reversed prompt near-ties).
            assert!(cm4 >= 0.975, "batched verify lane1[{ri}] vs solo m=4 cos={cm4:.6} < 0.975");
            let wt5 = top5(want_m1);
            let gt5 = top5(got);
            if wt5[0].1 - wt5[1].1 > 0.50 {
                assert_eq!(bat_ver_ids[4 + ri], seq_ids_b[ri], "batched verify lane1[{ri}] top-1 mismatch!");
            } else {
                assert!(
                    gt5[..5].iter().any(|&(id, _)| id == seq_ids_b[ri] as usize),
                    "batched verify lane1[{ri}] near-tie top5={gt5:?} missed solo {}",
                    seq_ids_b[ri]
                );
            }
        }

        // Per-lane slice rollback (lane0 -> n_accept=2, lane1 -> n_accept=3), then batched plain B=2 step
        rollback_after_verify_slice(k, &mut slots[0], &sc, 0, 0, pre_pos, 2).expect("rollback slice lane0");
        rollback_after_verify_slice(k, &mut slots[1], &sc, 1, 4, pre_pos1, 3).expect("rollback slice lane1");
        let lanes_plain = [
            BatchedLaneDesc { slot_idx: 0, row_start: 0, row_len: 1 },
            BatchedLaneDesc { slot_idx: 1, row_start: 1, row_len: 1 },
        ];
        forward_trunk_batched_lanes(
            k,
            &model,
            &xport,
            &mut slots,
            &mut sc,
            &lanes_plain,
            &[draft_seq[2], draft_seq_b[3]],
            false,
            None,
        )
        .expect("batched post-rollback plain B=2");
        k.sync().unwrap();
        let (bat_rb0_row, bat_rb1_row) = {
            let vn = cfg.vocab_size;
            let all = dev.dtoh_sync_copy(&sc.logits_f32).unwrap();
            (all[..vn].to_vec(), all[vn..2 * vn].to_vec())
        };
        let bat_rb_ids: Vec<u32> = argmax_vocab_parallel(k, &model, &xport, &sc, 2)
            .unwrap()
            .into_iter()
            .map(|x| x.0)
            .collect();
        let (c_rb0, _) = cos_sim(&bat_rb0_row, &seq_rows[2]);
        let (c_rb1_m1, _) = cos_sim(&bat_rb1_row, &solo_rows_b[3]);
        let (c_rb1_ver, _) = cos_sim(&bat_rb1_row, &bat_ver_rows[7]);
        let c_rb1 = c_rb1_m1.max(c_rb1_ver);
        eprintln!(
            "[parity] Wave-3B post-rollback batched B=2: {bat_rb_ids:?} (cos=[{c_rb0:.6}, vs_ver={c_rb1_ver:.6} vs_m1={c_rb1_m1:.6}]) vs solo: [{}, {}]",
            seq_ids[2], seq_ids_b[3]
        );
        assert!(c_rb0 >= 0.993 && c_rb1 >= 0.975, "batched post-rollback cos too low ({c_rb0:.6}, ver={c_rb1_ver:.6}, m1={c_rb1_m1:.6})");
        assert!(top5(&bat_rb0_row).iter().any(|&(id, _)| id == seq_ids[2] as usize || id == ver_u32[2] as usize), "batched post-rollback lane0 top5 missed expected!");
        assert_eq!(bat_rb_ids[1], seq_ids_b[3], "batched post-rollback lane1 mismatch!");

        // ---- Wave-3C: Verify WY TC GDP + TC DSA MQA + FP8 TC Indexer Prefill (m=64) vs 64x m=1 sequential ----
        let prefill64: Vec<i32> = (0..64).map(|i| tokens[i % tokens.len()]).collect();
        slots[0].reset(k).unwrap();
        forward_trunk_prefill_chunk(k, &model, &xport, &mut slots[0], &mut sc, &prefill64, None, None, 0, true)
            .expect("prefill m=64 WY TC");
        k.sync().unwrap();
        let lg_tc = dev.dtoh_sync_copy(&sc.logits_f32).unwrap()[..cfg.vocab_size].to_vec();

        slots[1].reset(k).unwrap();
        for &tok in &prefill64 {
            forward_trunk_tokens(k, &model, &xport, &mut slots[1], &mut sc, &[tok], false, true, None, 1, None)
                .expect("seq m=1 for m=64 ref");
        }
        k.sync().unwrap();
        let lg_seq = dev.dtoh_sync_copy(&sc.logits_f32).unwrap()[..cfg.vocab_size].to_vec();
        let (pf_cos, pf_md) = cos_sim(&lg_tc, &lg_seq);
        let tc_t5 = top5(&lg_tc);
        let sq_t5 = top5(&lg_seq);
        eprintln!("[parity] Wave-3C m=64 WY-TC+DSA-TC prefill vs 64x m=1: cos={pf_cos:.6} max_abs_diff={pf_md:.4}");
        eprintln!("  tc  top5: {tc_t5:?}");
        eprintln!("  seq top5: {sq_t5:?}");
        assert!(pf_cos > 0.995, "Wave-3C WY-TC prefill cos={pf_cos:.6} too low!");
        let seq_margin = sq_t5[0].1 - sq_t5[1].1;
        if seq_margin > 0.25 {
            assert_eq!(tc_t5[0].0, sq_t5[0].0, "Wave-3C WY-TC prefill top-1 mismatch!");
        } else {
            // Near-tie (< 0.25 logit margin on synthetic repeating prompt): top-1 must match seq top-2 within 0.25!
            assert!(
                tc_t5[0].0 == sq_t5[0].0 || tc_t5[0].0 == sq_t5[1].0,
                "Wave-3C WY-TC prefill top-1 {:?} not in seq top-2 {:?}",
                tc_t5[0],
                &sq_t5[..2]
            );
            assert!((lg_tc[sq_t5[0].0 as usize] - sq_t5[0].1).abs() < 0.25);
        }

        // ---- Wave-3A: Boot-time CUDA Graph Precapture ----
        let mut precap_graphs: GraphCache<NcGraphKey, ()> = GraphCache::new(16);
        precapture_decode_graphs(k, &model, &xport, &mut slots[0], &mut sc, &mut precap_graphs, 0, true)
            .expect("precapture_decode_graphs");
        eprintln!("[parity] Wave-3A precapture_decode_graphs: clean!");
    }

    #[test]
    #[ignore = "profiles live NemoChonk-Nano-95B decode/MTP/verify kernel timings against roofline"]
    fn live_nano_roofline_profile() {
        let model_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        let dev = CudaDevice::new(0).expect("cuda device 0");
        let k = NemoChonkKernels::load(&dev).expect("load gpu_nemochonk.ptx");
        let cfg = NemoChonkConfig::from_dir(model_dir).expect("parse params.json");
        let shard = NemoChonkShard::solo(&cfg).expect("solo shard");
        let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);

        let model = NemoChonkModelDev::load_staged(
            &dev,
            model_dir,
            &cfg,
            &shard,
            NemoChonkDenseDtype::Bf12,
            true,
        )
        .expect("load staged Nano-95B");

        let mut state = NemoChonkState::alloc(&dev, &cfg, &shard, 4096, NemoChonkKvDtype::Fp8, true)
            .expect("alloc state");
        let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, 4096).expect("alloc scratch");
        let mut graphs: GraphCache<NcGraphKey, ()> = GraphCache::new(16);

        // Seed 64 tokens so KV/GDP are active
        let seed: Vec<i32> = (100..164).collect();
        forward_trunk_tokens(k, &model, &xport, &mut state, &mut sc, &seed, false, false, None, 0, None).unwrap();
        k.sync().unwrap();

        let n_iters = 20usize;

        // 1. Graphed trunk m=1 (with logits)
        for _ in 0..3 {
            state.seq_len = 64;
            forward_trunk_tokens(k, &model, &xport, &mut state, &mut sc, &[1073], false, true, Some(&mut graphs), 0, None).unwrap();
        }
        k.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..n_iters {
            state.seq_len = 64;
            forward_trunk_tokens(k, &model, &xport, &mut state, &mut sc, &[1073], false, true, Some(&mut graphs), 0, None).unwrap();
        }
        k.sync().unwrap();
        let ms_m1 = t0.elapsed().as_secs_f64() * 1e3 / (n_iters as f64);

        // 2. Graphed trunk m=4 verify (with journal + all 4 row logits)
        for _ in 0..3 {
            state.seq_len = 64;
            forward_trunk_tokens(k, &model, &xport, &mut state, &mut sc, &[1073, 1376, 2731, 14852], true, true, Some(&mut graphs), 0, None).unwrap();
        }
        k.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..n_iters {
            state.seq_len = 64;
            forward_trunk_tokens(k, &model, &xport, &mut state, &mut sc, &[1073, 1376, 2731, 14852], true, true, Some(&mut graphs), 0, None).unwrap();
        }
        k.sync().unwrap();
        let ms_m4 = t0.elapsed().as_secs_f64() * 1e3 / (n_iters as f64);

        // 3. LM-head standalone m=1 and m=4
        k.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..n_iters {
            k.lm_head_f32(&model.output, dp(&sc.h_final), dp(&sc.logits_f32), 1).unwrap();
        }
        k.sync().unwrap();
        let ms_lm1 = t0.elapsed().as_secs_f64() * 1e3 / (n_iters as f64);

        let t0 = std::time::Instant::now();
        for _ in 0..n_iters {
            k.lm_head_f32(&model.output, dp(&sc.h_final), dp(&sc.logits_f32), 4).unwrap();
        }
        k.sync().unwrap();
        let ms_lm4 = t0.elapsed().as_secs_f64() * 1e3 / (n_iters as f64);

        // 4. Graphed MTP single step (m=1, with logits)
        save_h_final_row_to_slot(k, &state, &sc, 0).unwrap();
        for _ in 0..3 {
            state.mtp_seq_len = 64;
            forward_mtp_step_graphed(k, &model, &xport, &mut state, &mut sc, 1073, 2, true, Some(&mut graphs), 0).unwrap();
        }
        k.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..n_iters {
            state.mtp_seq_len = 64;
            forward_mtp_step_graphed(k, &model, &xport, &mut state, &mut sc, 1073, 2, true, Some(&mut graphs), 0).unwrap();
        }
        k.sync().unwrap();
        let ms_mtp1 = t0.elapsed().as_secs_f64() * 1e3 / (n_iters as f64);

        // 5. Argmax vs Radix Topk64 (m=1 and m=4) + ST-SAMP-014 Two-Stage Draft Head standalone
        let t0 = std::time::Instant::now();
        for _ in 0..n_iters {
            k.argmax_f32(dp(&sc.logits_f32), dp(&sc.argmax_ids), dp(&sc.argmax_vals), 4, shard.vn, 0, 0).unwrap();
        }
        k.sync().unwrap();
        let ms_am4 = t0.elapsed().as_secs_f64() * 1e3 / (n_iters as f64);

        let t0 = std::time::Instant::now();
        for _ in 0..n_iters {
            k.topk64_f32(dp(&sc.logits_f32), dp(&sc.topk_ids), dp(&sc.topk_vals), 1, shard.vn, 64, 0, 0).unwrap();
        }
        k.sync().unwrap();
        let ms_tk1 = t0.elapsed().as_secs_f64() * 1e3 / (n_iters as f64);

        let t0 = std::time::Instant::now();
        for _ in 0..n_iters {
            k.topk64_f32(dp(&sc.logits_f32), dp(&sc.topk_ids), dp(&sc.topk_vals), 4, shard.vn, 64, 0, 0).unwrap();
        }
        k.sync().unwrap();
        let ms_tk4 = t0.elapsed().as_secs_f64() * 1e3 / (n_iters as f64);

        let ms_dh1 = if let Some(ref dh) = model.draft_head {
            let n_cand = (if dh.is_lloyd2 { 512usize } else { 256usize }).min(shard.vn);
            k.sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..n_iters {
                k.draft_head_f32(dh, dp(&sc.h_final), dp(&sc.logits_f32), 1).unwrap();
                k.topk256_shortlist_f32(dp(&sc.logits_f32), dp(&sc.draft_cand_ids), shard.vn, n_cand).unwrap();
                k.rerank_shortlist_f32(&model.output, dp(&sc.h_final), dp(&sc.draft_cand_ids), dp(&sc.draft_cand_vals), n_cand).unwrap();
                k.sort_rerank_top64_f32(dp(&sc.draft_cand_ids), dp(&sc.draft_cand_vals), dp(&sc.topk_ids), dp(&sc.topk_vals), n_cand, 64, 0, 0).unwrap();
            }
            k.sync().unwrap();
            t0.elapsed().as_secs_f64() * 1e3 / (n_iters as f64)
        } else {
            ms_lm1
        };

        // 6. FULL 40-BLOCK SUB-STAGE BREAKDOWN at m=1 AND m=4 (every single kernel accounted!)
        use cudarc::driver::DeviceSlice;
        let mut total_esc_bytes = 0usize;
        let mut n_bf12 = 0usize;
        let mut n_bf16_b32 = 0usize;
        let mut max_esc_mat = (0usize, String::new());
        let mut note_esc = |label: &str, m_dev: &crate::nemochonk::gpu::weights::NemoChonkDenseDev| {
            match m_dev {
                crate::nemochonk::gpu::weights::NemoChonkDenseDev::Bf12 { esc_kv, .. } => {
                    n_bf12 += 1;
                    let b = esc_kv.len() * 8;
                    total_esc_bytes += b;
                    if b > max_esc_mat.0 {
                        max_esc_mat = (b, label.to_string());
                    }
                }
                crate::nemochonk::gpu::weights::NemoChonkDenseDev::Bf16B32 { .. } => {
                    n_bf16_b32 += 1;
                }
                _ => {}
            }
        };
        for blk in &model.blocks {
            match &blk.mixer {
                MixerDev::Gdp(g) => {
                    note_esc(&format!("b{} gdp.qkvz", blk.block_idx), &g.w_qkvz);
                    note_esc(&format!("b{} gdp.wo", blk.block_idx), &g.wo);
                }
                MixerDev::Dsa(d) => {
                    note_esc(&format!("b{} dsa.qkv", blk.block_idx), &d.w_qkv);
                    note_esc(&format!("b{} dsa.wo", blk.block_idx), &d.wo);
                }
            }
            match &blk.ffn {
                FfnDev::Dense { w1, w2, .. } => {
                    note_esc(&format!("b{} dffn.w1", blk.block_idx), w1);
                    note_esc(&format!("b{} dffn.w2", blk.block_idx), w2);
                }
                FfnDev::ShortcutMoe { moe, .. } => {
                    note_esc(&format!("b{} moe.gate", blk.block_idx), &moe.gate_w);
                    note_esc(&format!("b{} moe.down", blk.block_idx), &moe.down_proj);
                    note_esc(&format!("b{} moe.up", blk.block_idx), &moe.up_proj);
                    note_esc(&format!("b{} moe.sh_w1", blk.block_idx), &moe.shared_w1);
                    note_esc(&format!("b{} moe.sh_w2", blk.block_idx), &moe.shared_w2);
                }
                FfnDev::None => {}
            }
        }
        note_esc("output.weight", &model.output);
        eprintln!(
            "[ESC] bf12={n_bf12} bf16_b32={n_bf16_b32} | total esc_kv={:.2} MiB | worst={} ({:.2} MiB)",
            total_esc_bytes as f64 / (1024.0 * 1024.0),
            max_esc_mat.1,
            max_esc_mat.0 as f64 / (1024.0 * 1024.0)
        );

        let bias_mode = match cfg.moe.router_bias_space {
            RouterBiasSpace::Score => 0i32,
            RouterBiasSpace::Logit => 1i32,
        };
        for &mm in &[1usize, 4usize] {
            let mut t_wide = 0.0;
            let mut t_gdp_qkvz = 0.0;
            let mut t_gdp_ab = 0.0;
            let mut t_gdp_core = 0.0;
            let mut t_gdp_wo = 0.0;
            let mut t_dsa = 0.0;
            let mut t_dffn_w1 = 0.0;
            let mut t_dffn_w2 = 0.0;
            let mut t_moe_router = 0.0;
            let mut t_moe_down = 0.0;
            let mut t_moe_aq = 0.0;
            let mut t_moe_mx_up = 0.0;
            let mut t_moe_mx_dn = 0.0;
            let mut t_moe_comb = 0.0;
            let mut t_moe_up = 0.0;
            let mut t_moe_sh1 = 0.0;
            let mut t_moe_sh2 = 0.0;
            let t_moe_act = 0.0;
            let reps = 5usize;
            let dim = cfg.dim;
            let d_lat = cfg.moe.expert_latent_dim;
            let eps = cfg.norm_eps;
            let max_forget = cfg.wide_residual.max_forget;
            let clamp_c = cfg.clamped_relu2_scale;
            let top_k = cfg.moe.topk;

            let time_it = |f: &mut dyn FnMut()| -> f64 {
                k.sync().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    f();
                }
                k.sync().unwrap();
                t0.elapsed().as_secs_f64() * 1e3 / (reps as f64)
            };

            for blk in &model.blocks {
                t_wide += time_it(&mut || {
                    k.wide_read_norm(dp(&sc.r_wide), dp(&blk.attn_conn.read_logit), dp(&blk.attention_norm), dp(&sc.x_attn), mm, dim, eps).unwrap();
                    k.wide_write(dp(&sc.r_wide), dp(&sc.u_attn), 0, dp(&blk.attn_conn.write_logit), dp(&blk.attn_conn.retention_logit), mm, dim, max_forget).unwrap();
                });
                match &blk.mixer {
                    MixerDev::Gdp(g) => {
                        let gi = blk.gdp_idx.unwrap();
                        let hn = shard.gdp_hn;
                        let qkvz_stride = hn * 768;
                        let ab_stride = hn * 4;
                        t_gdp_qkvz += time_it(&mut || {
                            k.dense_gemm(&g.w_qkvz, dp(&sc.x_attn), dp(&sc.gdp_qkvz), mm, dim).unwrap();
                        });
                        t_gdp_ab += time_it(&mut || {
                            k.dense_gemm(&g.w_ab, dp(&sc.x_attn), dp(&sc.gdp_ab), mm, dim).unwrap();
                        });
                        t_gdp_core += time_it(&mut || {
                            k.gdp_conv1d_silu_fused(
                                dp(&sc.gdp_qkvz),
                                dp(&g.q_conv1d), dp(&g.k_conv1d), dp(&g.v_conv1d),
                                state.gdp_conv_q_ptr(gi), state.gdp_conv_k_ptr(gi), state.gdp_conv_v_ptr(gi),
                                dp(&sc.gdp_q), dp(&sc.gdp_k), dp(&sc.gdp_v),
                                0, 0, 0,
                                mm, hn,
                            ).unwrap();
                            k.gdp_recurrent(
                                dp(&sc.gdp_q), dp(&sc.gdp_k), dp(&sc.gdp_v),
                                dp(&sc.gdp_ab), dp(&sc.gdp_ab) + (hn * 2) as u64,
                                dp(&g.a_log), dp(&g.dt_bias),
                                state.gdp_state_ptr(gi), dp(&sc.gdp_o),
                                0, 0, 0,
                                mm, hn, cfg.gdp.decay_lower_bound, ab_stride, ab_stride,
                            ).unwrap();
                            k.gdp_mamba2_gate_norm(
                                dp(&sc.gdp_o), dp(&sc.gdp_qkvz) + (hn * 704 * 2) as u64,
                                dp(&g.o_norm), dp(&sc.gdp_o_norm), mm, hn, eps, qkvz_stride,
                            ).unwrap();
                        });
                        t_gdp_wo += time_it(&mut || {
                            k.dense_gemm(&g.wo, dp(&sc.gdp_o_norm), dp(&sc.u_attn), mm, hn * 64).unwrap();
                        });
                    }
                    MixerDev::Dsa(d) => {
                        let lc = &state.dsa_layers[blk.dsa_idx.unwrap()];
                        t_dsa += time_it(&mut || {
                            run_dsa_mixer(k, &model, d, lc, kv_mode_id(state.kv_dtype), cfg.dsa.n_heads, cfg.dsa.topk, cfg.dsa.norm_eps, dp(&sc.x_attn), dp(&sc.u_attn), false, &mut sc, mm, 64, 0, false, false).unwrap();
                        });
                    }
                }
                match &blk.ffn {
                    FfnDev::Dense { w1, w2, .. } => {
                        t_dffn_w1 += time_it(&mut || {
                            k.dense_gemm_relu2(w1, dp(&sc.x_attn), dp(&sc.ffn_h), mm, dim, clamp_c).unwrap();
                        });
                        t_dffn_w2 += time_it(&mut || {
                            k.dense_gemm(w2, dp(&sc.ffn_h), dp(&sc.u_shared), mm, shard.ff_ns).unwrap();
                        });
                    }
                    FfnDev::ShortcutMoe { moe, .. } => {
                        t_moe_router += time_it(&mut || {
                            k.dense_gemm_f32(&moe.gate_w, dp(&sc.x_sc), dp(&sc.moe_logits), mm, dim, false).unwrap();
                            k.router_topk_and_plan_global(
                                dp(&sc.moe_logits), dp(&moe.router_biases), dp(&sc.moe_ids), dp(&sc.moe_rw),
                                mm, cfg.moe.num_experts, top_k, cfg.moe.routed_scale, bias_mode,
                                dp(&sc.mx_plan), shard.e_first, shard.n_local_experts, 0, 0, 0, dp(&sc.moe_local_slot), shard.rank, shard.world, 0, 0, 0,
                            ).unwrap();
                        });
                        t_moe_down += time_it(&mut || {
                            k.dense_gemm(&moe.down_proj, dp(&sc.x_sc), dp(&sc.moe_z_in), mm, dim).unwrap();
                        });
                        if let crate::nemochonk::gpu::weights::NemoChonkMoeWeightsDev::Mxfp4 { w1_mx1, w2_mx1, geom, w1_alive_mask, w2_col, .. } = &moe.experts {
                            t_moe_aq += time_it(&mut || {
                                k.mx_act_quant(false, dp(&sc.moe_z_in), d_lat, mm, d_lat, dp(&sc.mx_xq), d_lat, dp(&sc.mx_xs), d_lat / 32).unwrap();
                            });
                            let mt1 = crate::ergo::pack::mx_mtile_bytes(d_lat / 32) as u64;
                            let mt2 = crate::ergo::pack::mx_mtile_bytes(geom.ns / 32) as u64;
                            if let (Some(c_w2), Some(h_bf16), Some(amask)) = (w2_col.as_ref(), sc.mx_h_bf16.as_ref(), sc.mx_active_mask.as_ref()) {
                                let alive_ptr = w1_alive_mask.as_ref().map_or(0u64, dp);
                                t_moe_mx_up += time_it(&mut || {
                                    k.mx_up_g_bf16(NcMxUpBf16Args {
                                        w: w1_mx1.device_ptr_u64(), e_stride: geom.w1_bytes() as u64, mt_stride: mt1,
                                        xq: dp(&sc.mx_xq), xs: dp(&sc.mx_xs), plan: dp(&sc.mx_plan),
                                        h_bf16: dp(h_bf16), active_mask: dp(amask), alive_mask: alive_ptr, e_offs: 0,
                                        rows: mm as i32, top_k: top_k as i32, e_first: shard.e_first as i32, n_local: shard.n_local_experts as i32,
                                        nkb: (d_lat / 32) as i32, slice: geom.ns as i32,
                                        ldx: d_lat as i32, ldxs: (d_lat / 32) as i32, ldh: geom.ns as i32, clamp_c,
                                        relu2_tau: 0.0, pad_tau: 0,
                                    }).unwrap();
                                });
                                t_moe_mx_dn += time_it(&mut || {
                                    k.mx_down_col_det(NcMxDownColArgs {
                                        w2_col: c_w2.w2_col.device_ptr_u64(), s2_raw: dp(&c_w2.s2_raw),
                                        h_bf16: dp(h_bf16), active_mask: dp(amask), plan: dp(&sc.mx_plan),
                                        route_out: dp(&sc.moe_route_out), n_local: shard.n_local_experts as i32,
                                        nkb: (geom.ns / 32) as i32, slice: geom.ns as i32, dim: d_lat as i32, ldh: geom.ns as i32, pad0: 0,
                                    }, (mm * top_k).min(shard.n_local_experts)).unwrap();
                                });
                            } else {
                                t_moe_mx_up += time_it(&mut || {
                                    k.mx_up_g(NcMxUpArgs {
                                        w: w1_mx1.device_ptr_u64(), e_stride: geom.w1_bytes() as u64, mt_stride: mt1,
                                        xq: dp(&sc.mx_xq), xs: dp(&sc.mx_xs), plan: dp(&sc.mx_plan),
                                        hq: dp(&sc.mx_hq), hs: dp(&sc.mx_hs), e_offs: 0,
                                        rows: mm as i32, top_k: top_k as i32, e_first: shard.e_first as i32, n_local: shard.n_local_experts as i32,
                                        nkb: (d_lat / 32) as i32, slice: geom.ns as i32,
                                        ldx: d_lat as i32, ldxs: (d_lat / 32) as i32, ldh: geom.ns as i32, ldhs: (geom.ns / 32) as i32,
                                        clamp_c, pad0: 0,
                                    }).unwrap();
                                });
                                t_moe_mx_dn += time_it(&mut || {
                                    k.mx_down_g(NcMxDownArgs {
                                        w: w2_mx1.device_ptr_u64(), e_stride: geom.w2_bytes() as u64, mt_stride: mt2,
                                        hq: dp(&sc.mx_hq), hs: dp(&sc.mx_hs), plan: dp(&sc.mx_plan),
                                        route_out: dp(&sc.moe_route_out), e_offs: 0,
                                        rows: mm as i32, top_k: top_k as i32, e_first: shard.e_first as i32, n_local: shard.n_local_experts as i32,
                                        nkb: (geom.ns / 32) as i32, dim: d_lat as i32, ldh: geom.ns as i32, ldhs: (geom.ns / 32) as i32,
                                    }).unwrap();
                                });
                            }
                        }
                        t_moe_comb += time_it(&mut || {
                            k.moe_combine_rmsnorm_bf16(dp(&sc.moe_route_out), dp(&sc.moe_rw), dp(&moe.routed_norm), dp(&sc.moe_z_norm), mm, top_k, d_lat, eps).unwrap();
                        });
                        t_moe_up += time_it(&mut || {
                            k.dense_gemm(&moe.up_proj, dp(&sc.moe_z_norm), dp(&sc.u_routed), mm, d_lat).unwrap();
                        });
                        t_moe_sh1 += time_it(&mut || {
                            k.dense_gemm_relu2(&moe.shared_w1, dp(&sc.x_attn), dp(&sc.ffn_h), mm, dim, clamp_c).unwrap();
                        });
                        t_moe_sh2 += time_it(&mut || {
                            k.dense_gemm(&moe.shared_w2, dp(&sc.ffn_h), dp(&sc.u_shared), mm, shard.sh_ns).unwrap();
                        });
                    }
                    FfnDev::None => {}
                }
            }
            let sum_all = t_wide + t_gdp_qkvz + t_gdp_ab + t_gdp_core + t_gdp_wo + t_dsa
                + t_dffn_w1 + t_dffn_w2
                + t_moe_router + t_moe_down + t_moe_aq + t_moe_mx_up + t_moe_mx_dn
                + t_moe_comb + t_moe_up + t_moe_sh1 + t_moe_act + t_moe_sh2
                + if mm == 1 { ms_lm1 } else { ms_lm4 };
            eprintln!("-------------------------------------------------------------");
            eprintln!("[FULL 40-BLOCK BREAKDOWN m={mm}] accounted={sum_all:.2} ms");
            eprintln!("  wide_rw (x40):        {t_wide:.2} ms");
            eprintln!("  GDP (x32):            {:.2} ms  [qkvz={t_gdp_qkvz:.2} ab={t_gdp_ab:.2} core={t_gdp_core:.2} wo={t_gdp_wo:.2}]", t_gdp_qkvz + t_gdp_ab + t_gdp_core + t_gdp_wo);
            eprintln!("  DSA (x8):             {t_dsa:.2} ms");
            eprintln!("  DFFN (x4):            {:.2} ms  [w1+act={t_dffn_w1:.2} w2={t_dffn_w2:.2}]", t_dffn_w1 + t_dffn_w2);
            eprintln!("  MoE (x28):            {:.2} ms", t_moe_router + t_moe_down + t_moe_aq + t_moe_mx_up + t_moe_mx_dn + t_moe_comb + t_moe_up + t_moe_sh1 + t_moe_act + t_moe_sh2);
            eprintln!("    router+plan:        {t_moe_router:.2} ms");
            eprintln!("    down_proj:          {t_moe_down:.2} ms");
            eprintln!("    mx_act_quant:       {t_moe_aq:.2} ms");
            eprintln!("    mx_up_g:            {t_moe_mx_up:.2} ms");
            eprintln!("    mx_down_g:          {t_moe_mx_dn:.2} ms");
            eprintln!("    combine_rmsnorm:    {t_moe_comb:.2} ms");
            eprintln!("    up_proj:            {t_moe_up:.2} ms");
            eprintln!("    shared_w1:          {t_moe_sh1:.2} ms");
            eprintln!("    shared_relu2:       {t_moe_act:.2} ms");
            eprintln!("    shared_w2:          {t_moe_sh2:.2} ms");
            eprintln!("  LM-Head:              {:.2} ms", if mm == 1 { ms_lm1 } else { ms_lm4 });
        }

        // 7. Wave-3C Long-context TC Prefill (m=512, m=2048) + Wave-3B Batched B=4 Verify (m_tot=16)
        let pf512: Vec<i32> = (100..612).collect();
        state.reset(k).unwrap();
        forward_trunk_prefill_chunk(k, &model, &xport, &mut state, &mut sc, &pf512, None, None, 0, false).unwrap();
        k.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..3 {
            state.reset(k).unwrap();
            forward_trunk_prefill_chunk(k, &model, &xport, &mut state, &mut sc, &pf512, None, None, 0, false).unwrap();
        }
        k.sync().unwrap();
        let ms_pf512 = t0.elapsed().as_secs_f64() * 1e3 / 3.0;

        let pf2048: Vec<i32> = (100..2148).collect();
        state.reset(k).unwrap();
        forward_trunk_prefill_chunk(k, &model, &xport, &mut state, &mut sc, &pf2048, None, None, 0, false).unwrap();
        k.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..3 {
            state.reset(k).unwrap();
            forward_trunk_prefill_chunk(k, &model, &xport, &mut state, &mut sc, &pf2048, None, None, 0, false).unwrap();
        }
        k.sync().unwrap();
        let ms_pf2048 = t0.elapsed().as_secs_f64() * 1e3 / 3.0;

        eprintln!("=============================================================");
        eprintln!("[PROFILE Nano-95B TP=1 Wave-3 BF12/BF16-B32+MXFP4]");
        eprintln!("  Trunk m=1 (graph):  {ms_m1:.2} ms ({:.2} tok/s plain)", 1000.0 / ms_m1);
        eprintln!("  Trunk m=4 (graph):  {ms_m4:.2} ms");
        eprintln!("  LM-head m=1 / m=4:  {ms_lm1:.2} ms / {ms_lm4:.2} ms");
        eprintln!("  TwoStage Head m=1:  {ms_dh1:.2} ms (Lloyd2 + top512 + exact bf12 rerank + sort)");
        eprintln!("  MTP step m=1:       {ms_mtp1:.2} ms (x3 = {:.2} ms)", ms_mtp1 * 3.0);
        eprintln!("  argmax(m=4):        {ms_am4:.3} ms");
        eprintln!("  topk64(m=1 / m=4):  {ms_tk1:.2} ms / {ms_tk4:.2} ms");
        eprintln!("  Prefill m=512 (TC): {ms_pf512:.2} ms ({:.0} tok/s)", 512_000.0 / ms_pf512);
        eprintln!("  Prefill m=2048(TC): {ms_pf2048:.2} ms ({:.0} tok/s)", 2048_000.0 / ms_pf2048);
        eprintln!("=============================================================");
    }

    #[test]
    #[ignore = "runs all NemoChonk trunk/MTP/rollback/radix-topk64 kernels under compute-sanitizer memcheck"]
    fn live_nano_memcheck_smoke() {
        let model_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        let dev = CudaDevice::new(0).expect("cuda device 0");
        let k = NemoChonkKernels::load(&dev).expect("load gpu_nemochonk.ptx");
        let cfg = NemoChonkConfig::from_dir(model_dir).expect("parse params.json");
        let shard = NemoChonkShard::solo(&cfg).expect("solo shard");
        let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);

        let model = NemoChonkModelDev::load_staged(
            &dev,
            model_dir,
            &cfg,
            &shard,
            NemoChonkDenseDtype::Bf12,
            true,
        )
        .expect("load staged Nano-95B");

        let state0 = NemoChonkState::alloc(&dev, &cfg, &shard, 4096, NemoChonkKvDtype::Fp8, true)
            .expect("alloc state0");
        let state1 = NemoChonkState::alloc(&dev, &cfg, &shard, 4096, NemoChonkKvDtype::Fp8, true)
            .expect("alloc state1");
        let mut slots = [state0, state1];
        let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, 4096).expect("alloc scratch");
        let mut graphs: GraphCache<NcGraphKey, ()> = GraphCache::new(16);

        // 0. Boot-time CUDA Graph precapture
        precapture_decode_graphs(k, &model, &xport, &mut slots[0], &mut sc, &mut graphs, 0, true).unwrap();

        // 1. Wave-3C Prefill chunk (m=64 -> exercises WY TC GDP + TC DSA MQA + FP8 TC Indexer) + MTP seeding
        let prompt: Vec<i32> = (100..164).collect();
        forward_trunk_prefill_chunk(k, &model, &xport, &mut slots[0], &mut sc, &prompt, None, None, 0, true).unwrap();
        save_h_final_row_to_slot(k, &slots[0], &sc, 63).unwrap();
        let h_ptr = dp(&sc.h_final);
        forward_mtp_step(k, &model, &xport, &mut slots[0], &mut sc, &prompt[1..], h_ptr, false).unwrap();

        // Seed slot 1 as well for Wave-3B batched checks
        forward_trunk_prefill_chunk(k, &model, &xport, &mut slots[1], &mut sc, &prompt[..16], None, None, 1, true).unwrap();
        save_h_final_row_to_slot(k, &slots[1], &sc, 15).unwrap();
        let h_ptr1 = dp(&sc.h_final);
        forward_mtp_step(k, &model, &xport, &mut slots[1], &mut sc, &prompt[1..16], h_ptr1, false).unwrap();

        // 2. CUDA-Graphed MTP step (m=1, both h_src=2 and h_src=1) + Lloyd2 Two-Stage rerank sample
        forward_mtp_step_graphed(k, &model, &xport, &mut slots[0], &mut sc, 1073, 2, true, Some(&mut graphs), 0).unwrap();
        let _ = draft_sample_from_rerank(k, &model, &xport, &sc, 64).unwrap();
        forward_mtp_step_graphed(k, &model, &xport, &mut slots[0], &mut sc, 2731, 1, true, Some(&mut graphs), 0).unwrap();
        let _ = draft_sample_from_rerank(k, &model, &xport, &sc, 1).unwrap();

        // 3. CUDA-Graphed m=8 verify (full dynamic MTP-7 depth!) + radix topk64 + 0-ULP rollback + m=1 decode + logprobs
        let pre_pos = slots[0].seq_len;
        forward_trunk_tokens(k, &model, &xport, &mut slots[0], &mut sc, &[1073, 2731, 14852, 500, 12, 34, 56, 78], true, true, Some(&mut graphs), 0, None).unwrap();
        let _ = topk64_vocab_parallel(k, &model, &xport, &sc, 8, 64).unwrap();
        rollback_after_verify(k, &mut slots[0], &sc, pre_pos, 3).unwrap();
        forward_trunk_tokens(k, &model, &xport, &mut slots[0], &mut sc, &[999], false, true, Some(&mut graphs), 0, None).unwrap();
        let _ = log_softmax_stats_vocab_parallel(k, &model, &xport, &sc, 1, &[999]).unwrap();

        // 3b. Wave-4 Sparse Long-Context Prefill (`start_pos = 2048, m = 32` -> exercises `dsa_idx_score_tc_wide_h4` + sparse `dsa_sparse_mqa_tc`!)
        let sparse_toks: Vec<i32> = (200..232).collect();
        slots[0].seq_len = 2048;
        forward_trunk_prefill_chunk(k, &model, &xport, &mut slots[0], &mut sc, &sparse_toks, None, None, 0, false).unwrap();

        // 4. Wave-3B Batched multi-lane MTP + Batched packed verify (B=2, M_tot=4) + per-lane slice rollback + batched plain (with batched CUDA graph capture & replay!)
        forward_mtp_batched_lanes(k, &model, &xport, &mut slots, &mut sc, &[0, 1], &[1073, 2731], true, true, Some(&mut graphs)).unwrap();
        forward_mtp_batched_lanes(k, &model, &xport, &mut slots, &mut sc, &[0, 1], &[1073, 2731], false, true, Some(&mut graphs)).unwrap();
        forward_mtp_batched_lanes(k, &model, &xport, &mut slots, &mut sc, &[0, 1], &[1073, 2731], false, true, Some(&mut graphs)).unwrap();
        let _ = draft_sample_from_rerank_batched(k, &model, &xport, &sc, 2, 16).unwrap();
        let p0 = slots[0].seq_len;
        let p1 = slots[1].seq_len;
        let lanes_ver = [
            BatchedLaneDesc { slot_idx: 0, row_start: 0, row_len: 2 },
            BatchedLaneDesc { slot_idx: 1, row_start: 2, row_len: 2 },
        ];
        forward_trunk_batched_lanes(k, &model, &xport, &mut slots, &mut sc, &lanes_ver, &[1073, 2731, 500, 999], true, Some(&mut graphs)).unwrap();
        rollback_after_verify_slice(k, &mut slots[0], &sc, 0, 0, p0, 1).unwrap();
        rollback_after_verify_slice(k, &mut slots[1], &sc, 1, 2, p1, 1).unwrap();
        let lanes_pl = [
            BatchedLaneDesc { slot_idx: 0, row_start: 0, row_len: 1 },
            BatchedLaneDesc { slot_idx: 1, row_start: 1, row_len: 1 },
        ];
        forward_trunk_batched_lanes(k, &model, &xport, &mut slots, &mut sc, &lanes_pl, &[34, 9], false, Some(&mut graphs)).unwrap();
        forward_trunk_batched_lanes(k, &model, &xport, &mut slots, &mut sc, &lanes_pl, &[35, 10], false, Some(&mut graphs)).unwrap();
        forward_trunk_batched_lanes(k, &model, &xport, &mut slots, &mut sc, &lanes_pl, &[36, 11], false, Some(&mut graphs)).unwrap();

        k.sync().unwrap();
        eprintln!("[memcheck] all Wave-3 trunk + WY-TC prefill + batched B=2 + MTP Lloyd2 + rollback + radix topk64 + logprobs clean!");
    }

    #[test]
    #[ignore = "profiles live NemoChonk-Nano-95B prefill kernel breakdown at m=2048 (S=0 and S=32768)"]
    fn live_nano_prefill_profile() {
        let model_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        let dev = CudaDevice::new(0).expect("cuda device 0");
        let k = NemoChonkKernels::load(&dev).expect("load gpu_nemochonk.ptx");
        let cfg = NemoChonkConfig::from_dir(model_dir).expect("parse params.json");
        let shard = NemoChonkShard::solo(&cfg).expect("solo shard");
        let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);

        let model = NemoChonkModelDev::load_staged(
            &dev,
            model_dir,
            &cfg,
            &shard,
            NemoChonkDenseDtype::Bf12,
            true,
        )
        .expect("load staged Nano-95B");

        let max_seq = 40960usize;
        let mut state = NemoChonkState::alloc(&dev, &cfg, &shard, max_seq, NemoChonkKvDtype::Fp8, true)
            .expect("alloc state");
        let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, max_seq).expect("alloc scratch");

        let dim = cfg.dim;
        let d_lat = cfg.moe.expert_latent_dim;
        let eps = cfg.norm_eps;
        let max_forget = cfg.wide_residual.max_forget;
        let clamp_c = cfg.clamped_relu2_scale;
        let top_k = cfg.moe.topk;
        let bias_mode = match cfg.moe.router_bias_space {
            RouterBiasSpace::Score => 0i32,
            RouterBiasSpace::Logit => 1i32,
        };

        // Warm up once
        let toks: Vec<i32> = (100..100 + 2048i32).collect();
        forward_trunk_prefill_chunk(k, &model, &xport, &mut state, &mut sc, &toks, None, None, 0, false).unwrap();
        k.sync().unwrap();

        let time_once = |f: &mut dyn FnMut()| -> f64 {
            k.sync().unwrap();
            let t0 = std::time::Instant::now();
            f();
            k.sync().unwrap();
            t0.elapsed().as_secs_f64() * 1e3
        };

        for &(mm, start_pos) in &[(2048usize, 0usize), (2048, 32768), (4096, 0), (4096, 32768)] {
            let mut t_wide = 0.0;
            let mut t_gdp_qkvz = 0.0;
            let mut t_gdp_ab = 0.0;
            let mut t_gdp_conv = 0.0;
            let mut t_gdp_wy = 0.0;
            let mut t_gdp_gn = 0.0;
            let mut t_gdp_wo = 0.0;
            let mut t_dsa_qkv = 0.0;
            let mut t_dsa_idx_prep = 0.0;
            let mut t_dsa_idx_score = 0.0;
            let mut t_dsa_idx_topk = 0.0;
            let mut t_dsa_attn = 0.0;
            let mut t_dsa_wo = 0.0;
            let mut t_dffn = 0.0;
            let mut t_moe_router = 0.0;
            let mut t_moe_down = 0.0;
            let mut t_moe_plan = 0.0;
            let mut t_moe_aq = 0.0;
            let mut t_moe_up_w = 0.0;
            let mut t_moe_dn_w = 0.0;
            let mut t_moe_comb = 0.0;
            let mut t_moe_up = 0.0;
            let mut t_moe_sh1 = 0.0;
            let mut t_moe_sh2 = 0.0;

            for blk in &model.blocks {
                t_wide += time_once(&mut || {
                    k.wide_read_norm(dp(&sc.r_wide), dp(&blk.attn_conn.read_logit), dp(&blk.attention_norm), dp(&sc.x_attn), mm, dim, eps).unwrap();
                    k.wide_write(dp(&sc.r_wide), dp(&sc.u_attn), 0, dp(&blk.attn_conn.write_logit), dp(&blk.attn_conn.retention_logit), mm, dim, max_forget).unwrap();
                });
                match &blk.mixer {
                    MixerDev::Gdp(g) => {
                        let gi = blk.gdp_idx.unwrap();
                        let hn = shard.gdp_hn;
                        let qkvz_stride = hn * 768;
                        let ab_stride = hn * 4;
                        t_gdp_qkvz += time_once(&mut || { k.dense_gemm(&g.w_qkvz, dp(&sc.x_attn), dp(&sc.gdp_qkvz), mm, dim).unwrap(); });
                        t_gdp_ab += time_once(&mut || { k.dense_gemm(&g.w_ab, dp(&sc.x_attn), dp(&sc.gdp_ab), mm, dim).unwrap(); });
                        t_gdp_conv += time_once(&mut || {
                            k.gdp_conv1d_silu_fused(dp(&sc.gdp_qkvz), dp(&g.q_conv1d), dp(&g.k_conv1d), dp(&g.v_conv1d), state.gdp_conv_q_ptr(gi), state.gdp_conv_k_ptr(gi), state.gdp_conv_v_ptr(gi), dp(&sc.gdp_q), dp(&sc.gdp_k), dp(&sc.gdp_v), 0, 0, 0, mm, hn).unwrap();
                        });
                        t_gdp_wy += time_once(&mut || {
                            k.gdp_prefill_wy_tc(dp(&sc.gdp_q), dp(&sc.gdp_k), dp(&sc.gdp_v), dp(&sc.gdp_ab), dp(&sc.gdp_ab) + (hn * 2) as u64, dp(&g.a_log), dp(&g.dt_bias), state.gdp_state_ptr(gi), dp(&sc.gdp_o), mm, hn, cfg.gdp.decay_lower_bound, ab_stride, ab_stride).unwrap();
                        });
                        t_gdp_gn += time_once(&mut || {
                            k.gdp_mamba2_gate_norm(dp(&sc.gdp_o), dp(&sc.gdp_qkvz) + (hn * 704 * 2) as u64, dp(&g.o_norm), dp(&sc.gdp_o_norm), mm, hn, eps, qkvz_stride).unwrap();
                        });
                        t_gdp_wo += time_once(&mut || { k.dense_gemm(&g.wo, dp(&sc.gdp_o_norm), dp(&sc.u_attn), mm, hn * 64).unwrap(); });
                    }
                    MixerDev::Dsa(d) => {
                        let lc = &state.dsa_layers[blk.dsa_idx.unwrap()];
                        let dsa_hn = shard.dsa_hn;
                        let qkv_stride = (dsa_hn + 2) * 256;
                        let q_ptr = dp(&sc.dsa_qkv);
                        let k_ptr = q_ptr + (dsa_hn * 256 * 2) as u64;
                        let v_ptr = k_ptr + (256 * 2) as u64;
                        t_dsa_qkv += time_once(&mut || {
                            k.dense_gemm(&d.w_qkv, dp(&sc.x_attn), dp(&sc.dsa_qkv), mm, dim).unwrap();
                            if let Some(ref idx_w) = d.indexer {
                                k.dense_gemm(&idx_w.wk, dp(&sc.x_attn), dp(&sc.dsa_idx_k_raw), mm, dim).unwrap();
                                k.layernorm_bf16(dp(&sc.dsa_idx_k_raw), dp(&idx_w.k_norm_w), dp(&idx_w.k_norm_b), dp(&sc.dsa_idx_k_norm), mm, 128, cfg.dsa.norm_eps).unwrap();
                            }
                            k.dsa_kv_write(k_ptr, v_ptr, dp(&sc.dsa_idx_k_norm), lc.kv_ptr(), lc.idx_k_ptr(), 0, mm, start_pos, kv_mode_id(state.kv_dtype), qkv_stride, qkv_stride).unwrap();
                        });
                        let topk_ptr = if start_pos + mm > cfg.dsa.topk {
                            if let Some(ref idx_w) = d.indexer {
                                t_dsa_idx_prep += time_once(&mut || {
                                    k.layernorm_bf16(dp(&sc.x_attn), dp(&idx_w.q_input_norm_w), dp(&idx_w.q_input_norm_b), dp(&sc.dsa_idx_q_in), mm, dim, cfg.dsa.norm_eps).unwrap();
                                    k.dense_gemm(&idx_w.wq_b, dp(&sc.dsa_idx_q_in), dp(&sc.dsa_idx_q_bf16), mm, dim).unwrap();
                                    k.dense_gemm(&idx_w.weights_proj, dp(&sc.x_attn), dp(&sc.dsa_idx_w_bf16), mm, dim).unwrap();
                                    k.dsa_idx_prep_q(dp(&sc.dsa_idx_q_bf16), dp(&sc.dsa_idx_w_bf16), dp(&sc.dsa_idx_q_fp8), dp(&sc.dsa_idx_w_eff), mm, cfg.dsa.n_heads, ((128 * cfg.dsa.n_heads) as f32).sqrt().recip()).unwrap();
                                });
                                let s_stride = (start_pos + mm)
                                    .max(cfg.dsa.topk + 1)
                                    .next_multiple_of(32)
                                    .min(sc.max_seq);
                                let row_cap = ((sc.idx_score_rows * sc.max_seq) / s_stride.max(1)).clamp(1, mm);
                                let mut r0 = 0usize;
                                while r0 < mm {
                                    let rm = (mm - r0).min(row_cap);
                                    let sub_start = start_pos + r0;
                                    let sub_slen = sub_start + rm;
                                    let hist_ptr = dp(&sc.dsa_idx_hist);
                                    t_dsa_idx_score += time_once(&mut || {
                                        k.dsa_idx_score(dp(&sc.dsa_idx_q_fp8) + (r0 * cfg.dsa.n_heads * 128) as u64, dp(&sc.dsa_idx_w_eff) + (r0 * cfg.dsa.n_heads * 4) as u64, lc.idx_k_ptr(), dp(&sc.dsa_idx_scores), hist_ptr, 0, rm, cfg.dsa.n_heads, sub_start, sub_slen.max(cfg.dsa.topk + 1), s_stride).unwrap();
                                    });
                                    t_dsa_idx_topk += time_once(&mut || {
                                        k.dsa_select_topk(dp(&sc.dsa_idx_scores), hist_ptr, dp(&sc.dsa_topk_idx) + (r0 * cfg.dsa.topk * 4) as u64, 0, rm, sub_start, s_stride, cfg.dsa.topk).unwrap();
                                    });
                                    r0 += rm;
                                }
                            }
                            dp(&sc.dsa_topk_idx)
                        } else {
                            0u64
                        };
                        t_dsa_attn += time_once(&mut || {
                            k.dsa_sparse_mqa_tc(q_ptr, lc.kv_ptr(), topk_ptr, dp(&sc.dsa_o), 0, mm, dsa_hn, start_pos, cfg.dsa.topk, kv_mode_id(state.kv_dtype), qkv_stride).unwrap();
                        });
                        t_dsa_wo += time_once(&mut || { k.dense_gemm(&d.wo, dp(&sc.dsa_o), dp(&sc.u_attn), mm, dsa_hn * 256).unwrap(); });
                    }
                }
                match &blk.ffn {
                    FfnDev::Dense { w1, w2, .. } => {
                        t_dffn += time_once(&mut || {
                            k.dense_gemm_relu2(w1, dp(&sc.x_attn), dp(&sc.ffn_h), mm, dim, clamp_c).unwrap();
                            k.dense_gemm(w2, dp(&sc.ffn_h), dp(&sc.u_shared), mm, shard.ff_ns).unwrap();
                        });
                    }
                    FfnDev::ShortcutMoe { moe, .. } => {
                        t_moe_router += time_once(&mut || {
                            k.dense_gemm_f32(&moe.gate_w, dp(&sc.x_sc), dp(&sc.moe_logits), mm, dim, false).unwrap();
                            k.router_sigmoid_topk(dp(&sc.moe_logits), dp(&moe.router_biases), dp(&sc.moe_ids), dp(&sc.moe_rw), mm, cfg.moe.num_experts, top_k, cfg.moe.routed_scale, bias_mode).unwrap();
                        });
                        t_moe_down += time_once(&mut || { k.dense_gemm(&moe.down_proj, dp(&sc.x_sc), dp(&sc.moe_z_in), mm, dim).unwrap(); });
                        if let crate::nemochonk::gpu::weights::NemoChonkMoeWeightsDev::Mxfp4 { w1_mx1, w2_mx1, geom, w2_col, .. } = &moe.experts {
                            let max_tiles = shard.n_local_experts + (mm * top_k) / NC_MX_TT + 8;
                            t_moe_plan += time_once(&mut || {
                                k.mx_plan_w(NcMxPlanWArgs {
                                    ids: dp(&sc.moe_ids), cnt: dp(&sc.wide_cnt), off: dp(&sc.wide_off), list: dp(&sc.wide_list),
                                    tile_e: dp(&sc.wide_tile_e), tile_s: dp(&sc.wide_tile_s), n_tiles: dp(&sc.wide_n_tiles),
                                    slot_of_e: 0, owner_of_e: 0, mirror_of_e: 0, route_local_slot: dp(&sc.moe_local_slot),
                                    rows: mm as i32, top_k: top_k as i32, e_first: shard.e_first as i32, n_local: shard.n_local_experts as i32,
                                    max_tiles: max_tiles as i32, tt: NC_MX_TT as i32, my_rank: 0, world: 1,
                                }).unwrap();
                            });
                            t_moe_aq += time_once(&mut || {
                                k.mx_act_quant(true, dp(&sc.moe_z_in), d_lat, mm, d_lat, dp(&sc.mx_xq), d_lat, dp(&sc.mx_xs), d_lat / 32).unwrap();
                            });
                            let mt1 = crate::ergo::pack::mx_mtile_bytes(d_lat / 32) as u64;
                            let mt2 = crate::ergo::pack::mx_mtile_bytes(geom.ns / 32) as u64;
                            t_moe_up_w += time_once(&mut || {
                                k.mx_up_w(NcMxWideArgs {
                                    w: w1_mx1.device_ptr_u64(), e_stride: geom.w1_bytes() as u64, mt_stride: mt1,
                                    aq: dp(&sc.mx_xq), as_: dp(&sc.mx_xs),
                                    list: dp(&sc.wide_list), off: dp(&sc.wide_off), tile_e: dp(&sc.wide_tile_e), tile_s: dp(&sc.wide_tile_s), n_tiles: dp(&sc.wide_n_tiles),
                                    hq: dp(&sc.mx_hq), hs: dp(&sc.mx_hs), route_out: 0, e_offs: 0,
                                    top_k: top_k as i32, nkb: (d_lat / 32) as i32, slice: geom.ns as i32, dim: d_lat as i32,
                                    lda: d_lat as i32, ldas: (d_lat / 32) as i32, ldh: geom.ns as i32, ldhs: (geom.ns / 32) as i32,
                                    clamp_c, pad0: 0,
                                }, max_tiles).unwrap();
                            });
                            t_moe_dn_w += time_once(&mut || {
                                if let Some(c_w2) = w2_col.as_ref().filter(|_| w2_mx1.len() <= 1) {
                                    k.mx_down_w_col(NcMxWideColArgs {
                                        w2_col: c_w2.w2_col.device_ptr_u64(), s2_raw: dp(&c_w2.s2_raw),
                                        aq: dp(&sc.mx_hq), as_: dp(&sc.mx_hs),
                                        list: dp(&sc.wide_list), off: dp(&sc.wide_off), tile_e: dp(&sc.wide_tile_e), tile_s: dp(&sc.wide_tile_s), n_tiles: dp(&sc.wide_n_tiles),
                                        route_out: dp(&sc.moe_route_out),
                                        nkb: (geom.ns / 32) as i32, slice: geom.ns as i32, dim: d_lat as i32,
                                        lda: geom.ns as i32, ldas: (geom.ns / 32) as i32, pad0: 0,
                                    }, max_tiles).unwrap();
                                } else {
                                    k.mx_down_w(NcMxWideArgs {
                                        w: w2_mx1.device_ptr_u64(), e_stride: geom.w2_bytes() as u64, mt_stride: mt2,
                                        aq: dp(&sc.mx_hq), as_: dp(&sc.mx_hs),
                                        list: dp(&sc.wide_list), off: dp(&sc.wide_off), tile_e: dp(&sc.wide_tile_e), tile_s: dp(&sc.wide_tile_s), n_tiles: dp(&sc.wide_n_tiles),
                                        hq: 0, hs: 0, route_out: dp(&sc.moe_route_out), e_offs: 0,
                                        top_k: top_k as i32, nkb: (geom.ns / 32) as i32, slice: geom.ns as i32, dim: d_lat as i32,
                                        lda: geom.ns as i32, ldas: (geom.ns / 32) as i32, ldh: geom.ns as i32, ldhs: (geom.ns / 32) as i32,
                                        clamp_c: 0.0, pad0: 0,
                                    }, max_tiles).unwrap();
                                }
                            });
                        }
                        t_moe_comb += time_once(&mut || { k.moe_combine_rmsnorm_bf16(dp(&sc.moe_route_out), dp(&sc.moe_rw), dp(&moe.routed_norm), dp(&sc.moe_z_norm), mm, top_k, d_lat, eps).unwrap(); });
                        t_moe_up += time_once(&mut || { k.dense_gemm(&moe.up_proj, dp(&sc.moe_z_norm), dp(&sc.u_routed), mm, d_lat).unwrap(); });
                        t_moe_sh1 += time_once(&mut || { k.dense_gemm_relu2(&moe.shared_w1, dp(&sc.x_attn), dp(&sc.ffn_h), mm, dim, clamp_c).unwrap(); });
                        t_moe_sh2 += time_once(&mut || { k.dense_gemm(&moe.shared_w2, dp(&sc.ffn_h), dp(&sc.u_shared), mm, shard.sh_ns).unwrap(); });
                    }
                    FfnDev::None => {}
                }
            }
            let tot_gdp = t_gdp_qkvz + t_gdp_ab + t_gdp_conv + t_gdp_wy + t_gdp_gn + t_gdp_wo;
            let tot_dsa = t_dsa_qkv + t_dsa_idx_prep + t_dsa_idx_score + t_dsa_idx_topk + t_dsa_attn + t_dsa_wo;
            let tot_moe = t_moe_router + t_moe_down + t_moe_plan + t_moe_aq + t_moe_up_w + t_moe_dn_w + t_moe_comb + t_moe_up + t_moe_sh1 + t_moe_sh2;
            let tot = t_wide + tot_gdp + tot_dsa + t_dffn + tot_moe;
            eprintln!("=============================================================");
            eprintln!("[PREFILL BREAKDOWN m={mm} start_pos={start_pos}] total={tot:.1} ms ({:.0} tok/s)", (mm as f64) * 1000.0 / tot);
            eprintln!("  wide_rw (x40):   {t_wide:6.1} ms");
            eprintln!("  GDP (x32):       {tot_gdp:6.1} ms  [qkvz={t_gdp_qkvz:.1} ab={t_gdp_ab:.1} conv={t_gdp_conv:.1} wy_tc={t_gdp_wy:.1} gn={t_gdp_gn:.1} wo={t_gdp_wo:.1}]");
            eprintln!("  DSA (x8):        {tot_dsa:6.1} ms  [qkv={t_dsa_qkv:.1} idx_prep={t_dsa_idx_prep:.1} idx_score={t_dsa_idx_score:.1} idx_topk={t_dsa_idx_topk:.1} attn_tc={t_dsa_attn:.1} wo={t_dsa_wo:.1}]");
            eprintln!("  DFFN (x4):       {t_dffn:6.1} ms");
            eprintln!("  MoE (x28):       {tot_moe:6.1} ms  [rtr={t_moe_router:.1} dn={t_moe_down:.1} plan={t_moe_plan:.1} aq={t_moe_aq:.1} up_w={t_moe_up_w:.1} dn_w={t_moe_dn_w:.1} comb={t_moe_comb:.1} up={t_moe_up:.1} sh1={t_moe_sh1:.1} sh2={t_moe_sh2:.1}]");
            eprintln!("=============================================================");
        }
    }

    #[test]
    fn cs_16seg_argmax_matches_bruteforce_including_negatives_and_ties() {
        let f2ord = |f: f32| -> u32 {
            let u = f.to_bits();
            if (u & 0x8000_0000) != 0 { !u } else { u | 0x8000_0000 }
        };
        let pack = |v: f32, gid: u32| -> u64 { ((f2ord(v) as u64) << 32) | ((!gid) as u64) };
        let k_dim = 512usize;
        let n = 357usize;
        let ntiles = n.div_ceil(16);
        let segs = 16usize;
        let seg_w = k_dim / segs;

        // Deterministic weights + negative-heavy logits
        let mut w = vec![0.0f32; n * k_dim];
        for r in 0..n {
            for c in 0..k_dim {
                let z = (((r * 131 + c * 17) % 97) as f32) - 48.0;
                w[r * k_dim + c] = z * 0.01;
            }
        }
        // Case A: correlated seed row 3 inside tile 0 prunes >0 tiles cleanly with exact match.
        // Case B: exact equal negative-dominated winners on rows 150 and 200 across tiles tie-break to 150.
        let mut x = vec![0.0f32; k_dim];
        for c in 0..k_dim {
            x[c] = ((((c * 29) % 53) as f32) - 26.0) * 0.02;
        }
        let mut x_seg = vec![0.0f32; segs];
        for s in 0..segs {
            let sq: f32 = x[s * seg_w..(s + 1) * seg_w].iter().map(|v| v * v).sum();
            x_seg[s] = sq.sqrt() * 1.001 + 1e-4;
        }

        for (case_idx, correlate_seed) in [true, false].into_iter().enumerate() {
            let mut w_case = w.clone();
            if correlate_seed {
                for c in 0..k_dim {
                    w_case[3 * k_dim + c] = x[c] * 2.5;
                }
            } else {
                for r in 0..n {
                    for c in 0..k_dim {
                        w_case[r * k_dim + c] = -5.0 * x[c];
                    }
                }
                for c in 0..k_dim {
                    w_case[150 * k_dim + c] = -x[c];
                    w_case[200 * k_dim + c] = -x[c];
                }
            }
            let mut cs_table = vec![0.0f32; n * segs];
            for r in 0..n {
                for s in 0..segs {
                    let sq: f32 = w_case[r * k_dim + s * seg_w..r * k_dim + (s + 1) * seg_w].iter().map(|v| v * v).sum();
                    cs_table[r * segs + s] = sq.sqrt() * 1.0005;
                }
            }

            let mut bf_pack = 0u64;
            let mut bf_init = false;
            for r in 0..n {
                let dot: f32 = w_case[r * k_dim..(r + 1) * k_dim].iter().zip(&x).map(|(a, b)| a * b).sum();
                let cand = pack(dot, r as u32);
                if !bf_init || cand > bf_pack {
                    bf_pack = cand;
                    bf_init = true;
                }
            }
            if !correlate_seed {
                assert_eq!((!bf_pack) as u32, 150, "case {case_idx}: exact negative tie must pick smaller id");
            }

            let mut best_pack = 0u64;
            let mut best_init = false;
            for r in 0..16.min(n) {
                let dot: f32 = w_case[r * k_dim..(r + 1) * k_dim].iter().zip(&x).map(|(a, b)| a * b).sum();
                let cand = pack(dot, r as u32);
                if !best_init || cand > best_pack {
                    best_pack = cand;
                    best_init = true;
                }
            }
            let mut evaluated_tiles = 1usize;
            for tile in 1..ntiles {
                let best_v = {
                    let ord = (best_pack >> 32) as u32;
                    let u = if (ord & 0x8000_0000) != 0 { ord & 0x7FFF_FFFF } else { !ord };
                    f32::from_bits(u)
                };
                let r0 = tile * 16;
                let r1 = (r0 + 16).min(n);
                let live = (r0..r1).any(|r| {
                    let ub: f32 = (0..segs).map(|s| cs_table[r * segs + s] * x_seg[s]).sum();
                    ub * 1.0002 + 1e-3 >= best_v
                });
                if live {
                    evaluated_tiles += 1;
                    for r in r0..r1 {
                        let dot: f32 = w_case[r * k_dim..(r + 1) * k_dim].iter().zip(&x).map(|(a, b)| a * b).sum();
                        let cand = pack(dot, r as u32);
                        if cand > best_pack {
                            best_pack = cand;
                        }
                    }
                }
            }
            if correlate_seed {
                assert!(evaluated_tiles < ntiles, "CS expected to skip >0 tiles");
            }
            assert_eq!(best_pack, bf_pack, "case {case_idx}");
        }
    }

    #[test]
    #[ignore = "reproduces Flash-422B 55K MTP depth-2 VMM + batch_row_lens OOB under compute-sanitizer (.17)"]
    fn mtp_55k_vmm_memcheck_repro() {
        use cudarc::driver::DeviceSlice;
        let model_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        let dev = CudaDevice::new(0).expect("cuda device 0");
        let k = NemoChonkKernels::load(&dev).expect("load gpu_nemochonk.ptx");
        let cfg = NemoChonkConfig::from_dir(model_dir).expect("parse params.json");
        let shard = NemoChonkShard::solo(&cfg).expect("solo shard");
        let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);

        let mut model = NemoChonkModelDev::load_staged(
            &dev,
            model_dir,
            &cfg,
            &shard,
            NemoChonkDenseDtype::Bf12,
            true,
        )
        .expect("load staged Nano-95B");
        model.ensure_draft_head(&dev, model_dir).expect("load draft_head");

        let max_seq = 65536usize;
        let mut pool = crate::kv_vmm::planes::PlanePool::new(
            dev.clone(),
            crate::kv_vmm::Mode::Lazy,
            Some(24usize << 30),
            1,
            max_seq,
            0,
        )
        .expect("PlanePool lazy");
        let mut slots = vec![
            NemoChonkState::alloc_inner(
                &dev,
                &cfg,
                &shard,
                max_seq,
                NemoChonkKvDtype::Bf12,
                true,
                1,
                Some(&mut pool),
                0,
            )
            .expect("slot 0 VMM"),
        ];
        pool.seal_and_map_floor().expect("seal VMM");
        let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, max_seq).expect("alloc scratch");
        let mut graphs: GraphCache<NcGraphKey, ()> = GraphCache::new(64);

        let pre_pos = 55_473usize;
        pool.ensure(0, pre_pos + 16).expect("ensure 55489 rows");
        slots[0].seq_len = pre_pos;
        slots[0].mtp_seq_len = pre_pos - 1;

        // Fill sc.dsa_idx_scores with -INFINITY (simulates causal/wide-window leftovers)
        let neg_inf = vec![f32::NEG_INFINITY; sc.dsa_idx_scores.len()];
        dev.htod_sync_copy_into(&neg_inf, &mut sc.dsa_idx_scores).unwrap();

        // Populate a few valid E4M3 indexer keys + page bounds for mtp_cache
        let np_mtp = (pre_pos - 1) / crate::nemochonk::model::scratch::DSA_PAGE_SIZE;
        if let Some(ref mc) = slots[0].mtp_cache {
            let pb = mc.idx_pb_ptr();
            if pb != 0 && np_mtp > 0 {
                k.dsa_page_bounds_build_range(mc.idx_k_ptr(), pb, 0, np_mtp, sc.idx_max_pages).unwrap();
            }
        }
        k.sync().unwrap();

        // 1. Run sampled verify (4 tokens) so sc.batch_row_lens[0] == 4 (just like solo step_decode_req)
        let qd = vec![vec![(100u32, 1.0f32)]; 3];
        let vp_in = VpLaneVerifyIn {
            slot_idx: 0,
            r0: 0,
            rlen: 4,
            temp: 1.0,
            top_p: 1.0,
            min_p: 0.005,
            top_k: 0,
            rep_pen: 1.0,
            freq_pen: 0.0,
            pres_pen: 0.0,
            rng_state: 0x12345678,
            q_dists: &qd,
        };
        let _ = gpu_verify_lanes_vp(
            k,
            &model,
            &xport,
            &slots,
            &sc,
            &[vp_in],
            &[100, 101, 102, 103],
            true,
        )
        .unwrap();

        // 2. Run BatchedMtpDraftGpu (depth=3, T=1.0) twice (capture + replay)
        let mut rngs = [0x9abcdef0u64];
        for step in 0..2 {
            slots[0].mtp_seq_len = pre_pos - 1;
            let _ = forward_mtp_batched_draft_gpu(
                k,
                &model,
                &xport,
                &mut slots,
                &mut sc,
                &[0],
                &[100],
                &[3],
                &[1.0],
                &[1.0],
                &[0.005],
                &[0],
                &[1.0],
                &[0.0],
                &[0.0],
                &mut rngs,
                0.0,
                Some(&mut graphs),
            )
            .unwrap_or_else(|e| panic!("BatchedMtp step {step} failed: {e:#}"));
            k.sync().unwrap();
        }

        // 3. Also test forward_mtp_step_graphed (idx_prune=true at 55K, capture + replay)
        for step in 0..2 {
            forward_mtp_step_graphed(
                k,
                &model,
                &xport,
                &mut slots[0],
                &mut sc,
                100 + step,
                2,
                true,
                Some(&mut graphs),
                0,
            )
            .unwrap_or_else(|e| panic!("forward_mtp_step_graphed step {step} failed: {e:#}"));
            k.sync().unwrap();
        }
        eprintln!("[mtp_55k_vmm_memcheck_repro] PASS");
    }
}

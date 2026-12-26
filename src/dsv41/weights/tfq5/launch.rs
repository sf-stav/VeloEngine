//! `dsv41::weights::tfq5::launch` — Host launcher & scratch planner for `kernels/gpu_dsv41/35_tfq5_moe.cuh`.
//!
//! - Decode / Verify (`rows <= 32`): 100% CUDA-graph safe FP16 TC `m16n8k16` grouped path
//!   (`0-ULP` batch-invariant across `M = 1..=32`, works identically at `temperature == 0` and
//!   `temperature > 0` with full OpenAI sampling).
//! - Wide Prefill (`rows > 32`): chunked (`MAX_CHUNK = 1024`) dual narrow BM=16 + wide BM=64
//!   2x-rate Blackwell `kind::mxf8f6f4` FP8 TC path with optional `--dsv41-prefill-bf16-partials`.

use super::io::D41Tfq5Layer;
use crate::dsv41::gpu::launch_raw;
use crate::dsv41::weights::{Act, ActDtype, Launch, MoeWeight, Route, RowClass, Scratch};
use anyhow::{ensure, Context, Result};
use std::ffi::c_void;

/// All 13 `gpu_dsv41` entry kernels owned by `35_tfq5_moe.cuh`.
pub const FNS: &[&str] = &[
    "d41_tfq5_moe_plan_dec",
    "d41_tfq5_moe_plan_w64",
    "d41_tfq5_moe_prep_w13",
    "d41_tfq5_moe_w13_grouped",
    "d41_tfq5_moe_swiglu_prep_w2",
    "d41_tfq5_moe_w2_grouped",
    "d41_tfq5_moe_prep_w13_fp8",
    "d41_tfq5_moe_w13_narrow_fp8",
    "d41_tfq5_moe_w13_wide_fp8",
    "d41_tfq5_moe_swiglu_prep_w2_fp8",
    "d41_tfq5_moe_w2_narrow_fp8",
    "d41_tfq5_moe_w2_wide_fp8",
    "d41_tfq5_moe_post_combine_f32",
    "d41_tfq5_tier_doorbell",
    "d41_tfq5_tier_down_wait",
    "d41_tfq5_tier_prefetch",
    "d41_tfq5_tier_doorbell_cpu",
    "d41_tfq5_tier_cpu_add",
];

/// Max rows served by the batch-invariant decode/verify FP16 TC family.
pub const DECODE_MAX_ROWS: usize = 32;
/// Prefill chunk size (bounds TFQ5 MoE scratch to ~192 MiB regardless of prompt length).
pub const MAX_CHUNK: usize = 1024;
const WIDE_MIN_LEN: i32 = 17;

#[inline]
fn a256(n: usize) -> usize {
    (n + 255) & !255
}

#[derive(Clone, Copy, Debug)]
struct ScratchPlan {
    sorted_pairs: usize,
    tile_loc: usize,
    tile_start: usize,
    tile_len: usize,
    ntiles: usize,
    // Region A (disjoint from Region B at every kernel boundary):
    //   Stage 1 (prep_w13 -> w13): a1, a3, a1_sc, a3_sc
    //   Stage 2 (swiglu_prep_w2 -> w2): mid, mid_sc (aliased onto Region A)
    a1: usize,
    a3: usize,
    a1_sc: usize,
    a3_sc: usize,
    mid: usize,
    mid_sc: usize,
    // Region B (disjoint from Region A at every kernel boundary):
    //   Stage 1/2 (w13 -> swiglu_prep_w2): g_raw, u_raw
    //   Stage 3 (w2 -> post_combine): w2_raw (aliased onto Region B)
    g_raw: usize,
    u_raw: usize,
    w2_raw: usize,
    max_tiles: usize,
    total_bytes: usize,
}

impl ScratchPlan {
    fn of(rows: usize, topk: usize, n_local: usize, h: usize, i_ld: usize, is_wide: bool) -> Self {
        let mc = rows.max(1).min(if is_wide { MAX_CHUNK } else { DECODE_MAX_ROWS });
        let pairs = mc * topk.max(1);
        let tile_m = if is_wide { 64 } else { 16 };
        let max_tiles = pairs.min(n_local + pairs / tile_m + 1).max(1);
        let nbc_h = h / 128;
        let nbr_max = i_ld / 128;

        let mut off = 0usize;
        let sorted_pairs = off;
        off += a256(pairs * 4);
        let tile_loc = off;
        off += a256(max_tiles * 4);
        let tile_start = off;
        off += a256(max_tiles * 4);
        let tile_len = off;
        off += a256(max_tiles * 4);
        let ntiles = off;
        off += 256;

        // Region A
        let reg_a = off;
        let act_elt = if is_wide { 1 } else { 2 }; // FP8 (1B) vs FP16 (2B)
        let a1 = reg_a;
        let a3 = a1 + a256(pairs * h * act_elt);
        let a1_sc = a3 + a256(pairs * h * act_elt);
        let a3_sc = a1_sc + a256(pairs * nbc_h * 4);
        let reg_a_s1_end = a3_sc + a256(pairs * nbc_h * 4);

        let mid = reg_a;
        let mid_sc = mid + a256(pairs * i_ld * act_elt);
        let reg_a_s2_end = mid_sc + a256(pairs * nbr_max * 4);

        // Region B
        let reg_b = reg_a_s1_end.max(reg_a_s2_end);
        let g_raw = reg_b;
        let u_raw = g_raw + a256(pairs * i_ld * 4);
        let reg_b_s1_end = u_raw + a256(pairs * i_ld * 4);

        let w2_raw = reg_b;
        let reg_b_s3_end = w2_raw + a256(pairs * h * 4);

        let total_bytes = reg_b_s1_end.max(reg_b_s3_end);
        Self {
            sorted_pairs,
            tile_loc,
            tile_start,
            tile_len,
            ntiles,
            a1,
            a3,
            a1_sc,
            a3_sc,
            mid,
            mid_sc,
            g_raw,
            u_raw,
            w2_raw,
            max_tiles,
            total_bytes,
        }
    }
}

/// Minimum row count before tiered DSv4.1 layers switch from L1+doorbell micro-chunks (`<= 32` rows)
/// to full-layer sequential `Tideway` streaming (`~4.0 GiB/layer`). For short interactive prompts
/// (`33..=128` rows), chunking through L1 avoids streaming `162 GiB` per turn (~10-16x faster TTFT,
/// 0-ULP identical because MoE tokens are strictly independent).
const TIER_TIDEWAY_MIN_ROWS: usize = 129;

/// Device scratch required by `tfq5::launch::moe` for `mw` at `rows` rows.
pub fn scratch_bytes(mw: &MoeWeight, rows: usize) -> usize {
    let Some(tfq) = mw.tfq5.as_ref() else {
        return 0;
    };
    if tfq.tier_layer.is_some() && rows > DECODE_MAX_ROWS && rows < TIER_TIDEWAY_MIN_ROWS {
        return ScratchPlan::of(DECODE_MAX_ROWS, mw.top_k, tfq.n_local, tfq.dim, tfq.i_ld, false)
            .total_bytes;
    }
    let is_wide = rows > DECODE_MAX_ROWS;
    ScratchPlan::of(rows, mw.top_k, tfq.n_local, tfq.dim, tfq.i_ld, is_wide).total_bytes
}

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T).cast::<c_void>()
}

/// Launch `dsv41` variable-rate `Asym-TFQ5` grouped MoE (`y` is FP32 `[rows, y.ld]`).
/// `accumulate == false` overwrites `y` (TP `ffn_core`); `accumulate == true` adds into `y`
/// (`Dsv41Weights::moe`).
#[allow(clippy::too_many_arguments)]
pub fn moe(
    l: &Launch,
    mw: &MoeWeight,
    x: &Act,
    route: &Route,
    y: &Act,
    accumulate: bool,
    s: Scratch,
) -> Result<RowClass> {
    let tfq: &D41Tfq5Layer = mw
        .tfq5
        .as_ref()
        .with_context(|| format!("dsv41 tfq5 layer {}: missing D41Tfq5Layer payload", mw.layer))?;
    ensure!(x.dtype == ActDtype::Bf16, "tfq5 moe: x must be BF16 (got {:?})", x.dtype);
    ensure!(y.dtype == ActDtype::F32, "tfq5 moe: y must be F32 (got {:?})", y.dtype);
    ensure!(x.rows == y.rows, "tfq5 moe: x.rows {} != y.rows {}", x.rows, y.rows);
    ensure!(
        x.cols == tfq.dim && y.cols == tfq.dim,
        "tfq5 moe: dim mismatch x.cols={} y.cols={} layer.dim={}",
        x.cols,
        y.cols,
        tfq.dim
    );
    ensure!(
        route.top_k == mw.top_k && route.top_k >= 1 && route.top_k <= 8,
        "tfq5 moe: top_k {} (expected {} in 1..=8)",
        route.top_k,
        mw.top_k
    );
    ensure!(
        mw.local.len() == tfq.n_local && tfq.n_local <= 512,
        "tfq5 moe: local experts {} != tfq.n_local {} (max 512)",
        mw.local.len(),
        tfq.n_local
    );

    let rows = x.rows;
    if rows == 0 {
        return Ok(RowClass::Gemv);
    }

    // Tiered short-prompt fast path (`33..=128` rows): chunk into `<= 32`-row doorbell slices to hit
    // resident L1 instead of streaming full 4 GiB layers through Tideway (100% 0-ULP row-independent).
    if tfq.tier_layer.is_some() && rows > DECODE_MAX_ROWS && rows < TIER_TIDEWAY_MIN_ROWS {
        let mut r0 = 0usize;
        while r0 < rows {
            let rc = (rows - r0).min(DECODE_MAX_ROWS);
            let x_sub = Act {
                ptr: crate::dsv41::weights::DevPtr(x.ptr.0 + (r0 * x.ld * 2) as u64),
                rows: rc,
                cols: x.cols,
                ld: x.ld,
                dtype: x.dtype,
            };
            let y_sub = Act {
                ptr: crate::dsv41::weights::DevPtr(y.ptr.0 + (r0 * y.ld * 4) as u64),
                rows: rc,
                cols: y.cols,
                ld: y.ld,
                dtype: y.dtype,
            };
            let r_sub = Route {
                ids: crate::dsv41::weights::DevPtr(route.ids.0 + (r0 * route.top_k * 4) as u64),
                weights: crate::dsv41::weights::DevPtr(
                    route.weights.0 + (r0 * route.top_k * 4) as u64,
                ),
                top_k: route.top_k,
            };
            moe(l, mw, &x_sub, &r_sub, &y_sub, accumulate, s)?;
            r0 += rc;
        }
        return Ok(RowClass::Gemv);
    }

    let is_wide = rows > DECODE_MAX_ROWS;
    let sp = ScratchPlan::of(rows, route.top_k, tfq.n_local, tfq.dim, tfq.i_ld, is_wide);
    ensure!(
        s.bytes >= sp.total_bytes,
        "tfq5 moe layer {}: scratch {} B < need {} B (rows={rows})",
        mw.layer,
        s.bytes,
        sp.total_bytes
    );

    let base = s.ptr.0;
    let mut p_sorted = base + sp.sorted_pairs as u64;
    let mut p_tloc = base + sp.tile_loc as u64;
    let mut p_tstart = base + sp.tile_start as u64;
    let mut p_tlen = base + sp.tile_len as u64;
    let mut p_ntiles = base + sp.ntiles as u64;
    let mut p_a1 = base + sp.a1 as u64;
    let mut p_a3 = base + sp.a3 as u64;
    let mut p_a1_sc = base + sp.a1_sc as u64;
    let mut p_a3_sc = base + sp.a3_sc as u64;
    let mut p_mid = base + sp.mid as u64;
    let mut p_mid_sc = base + sp.mid_sc as u64;
    let mut p_g = base + sp.g_raw as u64;
    let mut p_u = base + sp.u_raw as u64;
    let mut p_w2 = base + sp.w2_raw as u64;

    let mut w1_slab = tfq.w1_slab;
    let mut w1_offs = tfq.w1_offs;
    let mut w1_rx2 = tfq.w1_rx2;
    let mut w1_scales = tfq.w1_scales;
    let mut w3_slab = tfq.w3_slab;
    let mut w3_offs = tfq.w3_offs;
    let mut w3_rx2 = tfq.w3_rx2;
    let mut w3_scales = tfq.w3_scales;
    let mut w2_slab = tfq.w2_slab;
    let mut w2_offs = tfq.w2_offs;
    let mut w2_rx2 = tfq.w2_rx2;
    let mut w2_scales = tfq.w2_scales;
    let mut w1_su = tfq.w1_su;
    let mut w3_su = tfq.w3_su;
    let mut w1_sv = tfq.w1_sv;
    let mut w3_sv = tfq.w3_sv;
    let mut w2_su = tfq.w2_su;
    let mut w2_sv = tfq.w2_sv;
    let mut e_nblk = tfq.e_nblk;
    let mut lut_fp16 = tfq.pw.lut_fp16.ptr();
    let mut lut_e4m3 = tfq.pw.lut_e4m3.ptr();

    let mut topk_i = route.top_k as i32;
    let mut h_i = tfq.dim as i32;
    let mut i_ld_i = tfq.i_ld as i32;
    let mut ldx_i = x.ld as i32;
    let mut ldy_i = y.ld as i32;
    let mut e0_i = mw.local.start as i32;
    let mut e1_i = mw.local.end as i32;
    let mut limit_f = mw.swiglu_limit;
    let mut acc_i = i32::from(accumulate);
    let nbc_h = (tfq.dim / 128) as u32;
    let nbr_max = tfq.nbr_max as u32;

    if !is_wide {
        let mut x_ptr = x.ptr.0;
        let mut ids_ptr = route.ids.0;
        let mut wts_ptr = route.weights.0;
        let mut y_ptr = y.ptr.0;
        let mut m_i = rows as i32;
        let mut total_pairs = (rows * route.top_k) as i32;
        let mut max_tiles_i = sp.max_tiles as i32;
        let mut out2_bf16 = 0i32;

        let cpu_cold_ctx = if rows <= crate::moe_tier::CPU_COLD_MAX_TOKENS
            && tfq.dim <= crate::moe_tier::CPU_COLD_MAX_HIDDEN
            && route.top_k <= 16
        {
            match (tfq.tier_layer, tfq.moe_tier.as_ref()) {
                (Some(tp), Some(mgr)) if mgr.cpu_cold_dev_ptr() != 0 => Some((tp, mgr, mgr.cpu_cold_dev_ptr())),
                _ => None,
            }
        } else {
            None
        };

        if let Some((tp, mgr, mut cbuf_ptr)) = cpu_cold_ctx {
            let mut db_ptr = mgr.doorbell_dev_ptr();
            let mut layer_cpu_u32 = mgr.doorbell_layer_arg_cpu(tp);
            let mut e_local_u32 = tfq.n_local as u32;
            let mut split_l1_words = mgr.split_uva_l1_words();
            launch_raw(
                "d41_tfq5_tier_doorbell_cpu",
                (1, 1, 1),
                (256, 1, 1),
                0,
                l.stream,
                l.pdl,
                &mut [
                    arg(&mut db_ptr),
                    arg(&mut cbuf_ptr),
                    arg(&mut x_ptr),
                    arg(&mut ldx_i),
                    arg(&mut ids_ptr),
                    arg(&mut wts_ptr),
                    arg(&mut w1_offs),
                    arg(&mut w3_offs),
                    arg(&mut w2_offs),
                    arg(&mut layer_cpu_u32),
                    arg(&mut m_i),
                    arg(&mut topk_i),
                    arg(&mut h_i),
                    arg(&mut e0_i),
                    arg(&mut e_local_u32),
                    arg(&mut limit_f),
                    arg(&mut split_l1_words),
                ],
            )?;
            mgr.drain_if_eager(l.stream as cudarc::driver::sys::CUstream)?;
        }

        // 1. Tile planner (TILE_M = 16)
        launch_raw(
            "d41_tfq5_moe_plan_dec",
            (1, 1, 1),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut ids_ptr),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut total_pairs),
                arg(&mut e0_i),
                arg(&mut e1_i),
                arg(&mut max_tiles_i),
            ],
        )?;

        // Phase 3 tiered expert streaming: ring mapped doorbell & patch `w1/w3/w2_offs` in-place
        // inside captured CUDA graphs (`0` recaptures, `0-ULP` exact, `0.00%` overhead when resident).
        if let (Some(tp), Some(mgr)) = (tfq.tier_layer, tfq.moe_tier.as_ref()) {
            let cu_st = l.stream as cudarc::driver::sys::CUstream;
            if cpu_cold_ctx.is_none() && mgr.uses_doorbell() {
                let mut db_ptr = mgr.doorbell_dev_ptr();
                let mut layer_u32 = mgr.doorbell_layer_arg(tp);
                let mut e_local_u32 = tfq.n_local as u32;
                launch_raw(
                    "d41_tfq5_tier_doorbell",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    l.stream,
                    l.pdl,
                    &mut [
                        arg(&mut db_ptr),
                        arg(&mut p_tloc),
                        arg(&mut p_ntiles),
                        arg(&mut w1_offs),
                        arg(&mut w3_offs),
                        arg(&mut w2_offs),
                        arg(&mut layer_u32),
                        arg(&mut e_local_u32),
                    ],
                )?;
                mgr.drain_if_eager(cu_st)?;
            }
            mgr.launch_paged_observe_on_stream(
                cu_st,
                tp,
                tfq.n_local,
                p_tloc,
                p_ntiles,
                w3_offs,
            )?;
            let slab = mgr.l1_base_ptr();
            w1_slab = slab;
            w3_slab = slab;
            w2_slab = slab;
        }

        let gy_prep = (sp.max_tiles as u32).min(32).max(1);
        let gy_gemm = (sp.max_tiles as u32).min(64).max(1);

        // 2. Pre-rotate x * su -> FWHT-128 -> FP16 x_rot
        launch_raw(
            "d41_tfq5_moe_prep_w13",
            (nbc_h, gy_prep, 2),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut x_ptr),
                arg(&mut w1_su),
                arg(&mut w3_su),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut p_a1),
                arg(&mut p_a3),
                arg(&mut p_a1_sc),
                arg(&mut p_a3_sc),
                arg(&mut topk_i),
                arg(&mut h_i),
                arg(&mut ldx_i),
            ],
        )?;

        // 3. Grouped variable-rate w1 + w3 (FP16 TC m16n8k16)
        launch_raw(
            "d41_tfq5_moe_w13_grouped",
            (nbr_max, gy_gemm, 2),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut w1_slab),
                arg(&mut w1_offs),
                arg(&mut w1_rx2),
                arg(&mut w1_scales),
                arg(&mut w3_slab),
                arg(&mut w3_offs),
                arg(&mut w3_rx2),
                arg(&mut w3_scales),
                arg(&mut e_nblk),
                arg(&mut lut_fp16),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut p_a1),
                arg(&mut p_a1_sc),
                arg(&mut p_a3),
                arg(&mut p_a3_sc),
                arg(&mut p_g),
                arg(&mut p_u),
                arg(&mut i_ld_i),
                arg(&mut h_i),
            ],
        )?;

        // 4. Fused post-FWHT + clamped SwiGLU + BF16 round + w2 pre-FWHT
        launch_raw(
            "d41_tfq5_moe_swiglu_prep_w2",
            (nbr_max, gy_prep, 1),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut p_g),
                arg(&mut p_u),
                arg(&mut w1_sv),
                arg(&mut w3_sv),
                arg(&mut w2_su),
                arg(&mut e_nblk),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut p_mid),
                arg(&mut p_mid_sc),
                arg(&mut i_ld_i),
                arg(&mut limit_f),
            ],
        )?;

        if let (Some(_), Some(mgr)) = (tfq.tier_layer, tfq.moe_tier.as_ref()) {
            if mgr.uses_doorbell() && mgr.split_enabled() {
                let mut db_ptr = mgr.doorbell_dev_ptr();
                launch_raw(
                    "d41_tfq5_tier_down_wait",
                    (1, 1, 1),
                    (32, 1, 1),
                    0,
                    l.stream,
                    l.pdl,
                    &mut [arg(&mut db_ptr)],
                )?;
                mgr.drain_if_eager(l.stream as cudarc::driver::sys::CUstream)?;
            }
        }

        // 5. Grouped variable-rate w2 (FP16 TC m16n8k16)
        launch_raw(
            "d41_tfq5_moe_w2_grouped",
            (nbc_h, gy_gemm, 1),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut w2_slab),
                arg(&mut w2_offs),
                arg(&mut w2_rx2),
                arg(&mut w2_scales),
                arg(&mut e_nblk),
                arg(&mut lut_fp16),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut p_mid),
                arg(&mut p_mid_sc),
                arg(&mut p_w2),
                arg(&mut h_i),
                arg(&mut i_ld_i),
            ],
        )?;

        // 6. Deterministic ascending-expert-ID post-FWHT + FP32 combine
        launch_raw(
            "d41_tfq5_moe_post_combine_f32",
            (nbc_h, rows as u32, 1),
            (32, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut p_w2),
                arg(&mut ids_ptr),
                arg(&mut wts_ptr),
                arg(&mut w2_sv),
                arg(&mut y_ptr),
                arg(&mut ldy_i),
                arg(&mut m_i),
                arg(&mut topk_i),
                arg(&mut h_i),
                arg(&mut e0_i),
                arg(&mut e1_i),
                arg(&mut acc_i),
                arg(&mut out2_bf16),
            ],
        )?;

        if let Some((_, mgr, mut cbuf_ptr)) = cpu_cold_ctx {
            let mut db_ptr = mgr.doorbell_dev_ptr();
            launch_raw(
                "d41_tfq5_tier_cpu_add",
                (1, 1, 1),
                (256, 1, 1),
                0,
                l.stream,
                l.pdl,
                &mut [
                    arg(&mut db_ptr),
                    arg(&mut cbuf_ptr),
                    arg(&mut y_ptr),
                    arg(&mut ldy_i),
                    arg(&mut m_i),
                    arg(&mut h_i),
                ],
            )?;
        }

        return Ok(if rows <= 2 { RowClass::Gemv } else { RowClass::Coop });
    }

    // Wide prefill path (`rows > 32`): chunked 2x-rate Blackwell `kind::mxf8f6f4` FP8 TC
    let bf16_partials = crate::dsv41::weights::partials::on();
    if bf16_partials {
        crate::dsv41::weights::partials::note_call("tfq5", rows);
    }
    let mut out2_bf16 = i32::from(bf16_partials);
    let mut min_len_i = WIDE_MIN_LEN;

    // Phase 3 Tideway sequential prefill streaming: bypasses L1 decode cache completely!
    let cur_stream = l.stream as cudarc::driver::sys::CUstream;
    let tier_grant = if let (Some(tp), Some(mgr)) = (tfq.tier_layer, tfq.moe_tier.as_ref()) {
        let g = mgr.acquire_prefill_layer(tp, cur_stream)?;
        w1_slab = g.weights_base_ptr;
        w3_slab = g.weights_base_ptr;
        w2_slab = g.weights_base_ptr;
        w1_offs = g.gt_word_offs_ptr;
        w3_offs = g.up_word_offs_ptr;
        w2_offs = g.dn_word_offs_ptr;
        Some((mgr, g))
    } else {
        None
    };

    let mut row0 = 0usize;
    while row0 < rows {
        let mc = (rows - row0).min(MAX_CHUNK);
        let pairs_c = mc * route.top_k;
        let mt_c = pairs_c.min(tfq.n_local + pairs_c / 64 + 1).max(1);
        let mut x_ptr = x.ptr.0 + (row0 * x.ld * 2) as u64;
        let mut ids_ptr = route.ids.0 + (row0 * route.top_k * 4) as u64;
        let mut wts_ptr = route.weights.0 + (row0 * route.top_k * 4) as u64;
        let mut y_ptr = y.ptr.0 + (row0 * y.ld * 4) as u64;
        let mut m_i = mc as i32;
        let mut total_pairs = pairs_c as i32;
        let mut max_tiles_i = mt_c as i32;
        let gy = mt_c as u32;

        // 1. Tile planner (TILE_M = 64)
        launch_raw(
            "d41_tfq5_moe_plan_w64",
            (1, 1, 1),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut ids_ptr),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut total_pairs),
                arg(&mut e0_i),
                arg(&mut e1_i),
                arg(&mut max_tiles_i),
            ],
        )?;

        // 2. Pre-rotate x * su -> FWHT-128 -> FP8 E4M3 packed u32
        launch_raw(
            "d41_tfq5_moe_prep_w13_fp8",
            (nbc_h, gy, 2),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut x_ptr),
                arg(&mut w1_su),
                arg(&mut w3_su),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut p_a1),
                arg(&mut p_a3),
                arg(&mut p_a1_sc),
                arg(&mut p_a3_sc),
                arg(&mut topk_i),
                arg(&mut h_i),
                arg(&mut ldx_i),
            ],
        )?;

        // 3a. Narrow tiles (len <= 16, 3 CTA/SM)
        launch_raw(
            "d41_tfq5_moe_w13_narrow_fp8",
            (nbr_max, gy, 2),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut w1_slab),
                arg(&mut w1_offs),
                arg(&mut w1_rx2),
                arg(&mut w1_scales),
                arg(&mut w3_slab),
                arg(&mut w3_offs),
                arg(&mut w3_rx2),
                arg(&mut w3_scales),
                arg(&mut e_nblk),
                arg(&mut lut_e4m3),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut p_a1),
                arg(&mut p_a1_sc),
                arg(&mut p_a3),
                arg(&mut p_a3_sc),
                arg(&mut p_g),
                arg(&mut p_u),
                arg(&mut i_ld_i),
                arg(&mut h_i),
            ],
        )?;

        // 3b. Wide tiles (len >= 17, BM=64, 2 CTA/SM)
        launch_raw(
            "d41_tfq5_moe_w13_wide_fp8",
            (nbr_max, gy, 2),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut w1_slab),
                arg(&mut w1_offs),
                arg(&mut w1_rx2),
                arg(&mut w1_scales),
                arg(&mut w3_slab),
                arg(&mut w3_offs),
                arg(&mut w3_rx2),
                arg(&mut w3_scales),
                arg(&mut e_nblk),
                arg(&mut lut_e4m3),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut p_a1),
                arg(&mut p_a1_sc),
                arg(&mut p_a3),
                arg(&mut p_a3_sc),
                arg(&mut p_g),
                arg(&mut p_u),
                arg(&mut i_ld_i),
                arg(&mut h_i),
                arg(&mut min_len_i),
            ],
        )?;

        // 4. Fused post-FWHT + clamped SwiGLU + BF16 round + w2 pre-FWHT -> FP8 E4M3
        launch_raw(
            "d41_tfq5_moe_swiglu_prep_w2_fp8",
            (nbr_max, gy, 1),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut p_g),
                arg(&mut p_u),
                arg(&mut w1_sv),
                arg(&mut w3_sv),
                arg(&mut w2_su),
                arg(&mut e_nblk),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut p_mid),
                arg(&mut p_mid_sc),
                arg(&mut i_ld_i),
                arg(&mut limit_f),
            ],
        )?;

        // 5a. Narrow w2 tiles (len <= 16)
        launch_raw(
            "d41_tfq5_moe_w2_narrow_fp8",
            (nbc_h, gy, 1),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut w2_slab),
                arg(&mut w2_offs),
                arg(&mut w2_rx2),
                arg(&mut w2_scales),
                arg(&mut e_nblk),
                arg(&mut lut_e4m3),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut p_mid),
                arg(&mut p_mid_sc),
                arg(&mut p_w2),
                arg(&mut h_i),
                arg(&mut i_ld_i),
                arg(&mut out2_bf16),
            ],
        )?;

        // 5b. Wide w2 tiles (len >= 17)
        launch_raw(
            "d41_tfq5_moe_w2_wide_fp8",
            (nbc_h, gy, 1),
            (256, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut w2_slab),
                arg(&mut w2_offs),
                arg(&mut w2_rx2),
                arg(&mut w2_scales),
                arg(&mut e_nblk),
                arg(&mut lut_e4m3),
                arg(&mut p_sorted),
                arg(&mut p_tloc),
                arg(&mut p_tstart),
                arg(&mut p_tlen),
                arg(&mut p_ntiles),
                arg(&mut p_mid),
                arg(&mut p_mid_sc),
                arg(&mut p_w2),
                arg(&mut h_i),
                arg(&mut i_ld_i),
                arg(&mut min_len_i),
                arg(&mut out2_bf16),
            ],
        )?;

        // 6. Deterministic ascending-expert-ID post-FWHT + FP32 combine
        launch_raw(
            "d41_tfq5_moe_post_combine_f32",
            (nbc_h, mc as u32, 1),
            (32, 1, 1),
            0,
            l.stream,
            l.pdl,
            &mut [
                arg(&mut p_w2),
                arg(&mut ids_ptr),
                arg(&mut wts_ptr),
                arg(&mut w2_sv),
                arg(&mut y_ptr),
                arg(&mut ldy_i),
                arg(&mut m_i),
                arg(&mut topk_i),
                arg(&mut h_i),
                arg(&mut e0_i),
                arg(&mut e1_i),
                arg(&mut acc_i),
                arg(&mut out2_bf16),
            ],
        )?;

        row0 += mc;
    }

    if let Some((mgr, g)) = tier_grant {
        mgr.release_prefill_layer(g.vram_buf_slot, cur_stream)?;
    }

    Ok(RowClass::Wide)
}

/// Phase 3: fire-and-forget pre-attention lookahead prefetch for tiered DSv4.1 TFQ5 layers.
pub fn prefetch_tier(
    l: &Launch,
    mw: &MoeWeight,
    ids_ptr: u64,
    rows: usize,
) -> Result<()> {
    if rows == 0 || rows > DECODE_MAX_ROWS {
        return Ok(());
    }
    let Some(tfq) = mw.tfq5.as_ref() else {
        return Ok(());
    };
    let (Some(tp), Some(mgr)) = (tfq.tier_layer, tfq.moe_tier.as_ref()) else {
        return Ok(());
    };
    if !mgr.lookahead_enabled() {
        return Ok(());
    }
    let mut db_ptr = mgr.doorbell_dev_ptr();
    let mut ids_p = ids_ptr;
    let mut total_pairs = (rows * mw.top_k) as i32;
    let mut layer_u32 = tp as u32;
    let mut e0_i = mw.local.start as i32;
    let mut e_local_u32 = tfq.n_local as u32;
    launch_raw(
        "d41_tfq5_tier_prefetch",
        (1, 1, 1),
        (256, 1, 1),
        0,
        l.stream,
        l.pdl,
        &mut [
            arg(&mut db_ptr),
            arg(&mut ids_p),
            arg(&mut total_pairs),
            arg(&mut layer_u32),
            arg(&mut e0_i),
            arg(&mut e_local_u32),
        ],
    )
}

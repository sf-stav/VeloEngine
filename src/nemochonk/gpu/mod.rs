//! `nemochonk::gpu` — `gpu_nemochonk` PTX loader (`sm_121a`, 0 spills, 100% PDL),
//! `KERNEL_BUILD_ID` handshake via `crate::gpu_kit::PtxModule`, cuBLAS BF16 TC prefill,
//! and typed kernel launchers for Wide Residual, GDP-J3, DSA MQA, OCP MXFP4 / VeloQ1 TFP5
//! LatentMoE, MTP, and 30-layer Pixtral Vision.

pub mod stage;
pub mod weights;

use crate::dispatch_assert;
use crate::gpu_kit::{KArgs, PtxModule};
use crate::nemochonk::gpu::weights::{NemoChonkDenseDev, NemoChonkDraftHeadDev};
use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, CudaSlice, DevicePtr};
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

pub use crate::gpu_kit::dp;

pub const NC_MAX_VERIFY: usize = 64;
pub const NC_MAX_GROUPED: usize = 32;
pub const NC_MX_MAXR: usize = 320;
pub const NC_MX_TT: usize = 64;
pub const NC_MX_TT_WS: usize = 512;
const STRIP_BF16_ELEMS: usize = 64 * 1024 * 1024;
const CUBLAS_WS_BYTES: usize = 16 * 1024 * 1024;
const SPLITK_PART_FLOATS: usize = 2 * 1024 * 1024;

/// Exact byte size of device-side `NcMxPlan` (`int n_dist + 5*short[320] + u8[320]`, padded to 4B).
pub const NC_MX_PLAN_BYTES: usize = 4 + 5 * 2 * NC_MX_MAXR + NC_MX_MAXR;

/// Dynamic L2-coherent Split-K count scaled by actual GPU SM count (`device_sm_count()`).
#[inline]
pub fn dsa_dynamic_splits(m_rows: usize, n_heads_local: usize, max_cand: usize, cap: usize) -> usize {
    let sms = crate::gpu::device_sm_count().max(1);
    let h_groups = n_heads_local.div_ceil(16).max(1);
    let base_ctas = m_rows.max(1) * h_groups;
    let want = (sms * 2).div_ceil(base_ctas);
    let by_cand = max_cand.div_ceil(64).max(1);
    want.min(by_cand).min(cap.max(1)).max(1)
}

struct SendCublas(cudarc::cublas::sys::cublasHandle_t);
unsafe impl Send for SendCublas {}
unsafe impl Sync for SendCublas {}

static GLOBAL: OnceLock<NemoChonkKernels> = OnceLock::new();
static NC_GDP_STATE_FP16: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static NC_PREFILL_QUANT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static NC_MOE_K_MIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static NC_RELU2_TAU_BITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static NC_DSA_IDX_U8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub const FNS: &[&str] = &[
    "nemochonk_kernel_build_id",
    // 00_common
    "nemochonk_rmsnorm_bf16",
    "nemochonk_layernorm_bf16",
    "nemochonk_clamped_relu2_bf16",
    "nemochonk_embed_gather_bf16",
    "nemochonk_expand_wide3_bf16",
    "nemochonk_mtp_concat_norm_bf16",
    "nemochonk_l2_prefetch_weights",
    "nemochonk_bf16_add_inplace_dpdl",
    "nemochonk_bf16_add_inplace",
    "nemochonk_mtp3t_pack_unit_rmsnorm",
    "nemochonk_bf16_add_f32_inplace",
    "nemochonk_bf16_to_f32",
    "nemochonk_f32_to_bf16",
    "nemochonk_pack_ar_concat_f32",
    "nemochonk_unpack_ar_concat",
    "nemochonk_compact_rows_inplace_bf16",
    "nemochonk_dma_bypass_scatter",
    "nemochonk_dma_bypass_gather",
    "nemochonk_apply_schema_mask_f32",
    "nemochonk_apply_schema_mask_batch_f32",
    "nemochonk_mask_token_ids_f32",
    "nemochonk_mask_token_ids_batch_f32",
    "nemochonk_argmax_f32",
    "nemochonk_argmax_mb_f32",
    "nemochonk_topk64_f32",
    "nemochonk_topk64_chunk_f32",
    "nemochonk_topk64_chunk_merge_f32",
    "nemochonk_topk256_shortlist_f32",
    "nemochonk_topk256_shortlist_strided_f32",
    "nemochonk_fr_map_inject_oov",
    "nemochonk_sort_rerank_top64_f32",
    "nemochonk_log_softmax_stats_f32",
    "nemochonk_log_softmax_stats_mb_f32",
    "nemochonk_hist_clear",
    "nemochonk_hist_bump",
    "nemochonk_save_slot_h_batched",
    "nemochonk_gather_reprime_h_bf16",
    "nemochonk_draft_pick_batch_f32",
    "nemochonk_vp_tops_extract_f32",
    "nemochonk_vp_tops_chunk_extract_f32",
    "nemochonk_vp_tops_chunk_merge_f32",
    "nemochonk_vp_tops_norm_rows_f32",
    "nemochonk_vp_nucleus_bins_f32",
    "nemochonk_vp_nucleus_collect_f32",
    "nemochonk_vp_nucleus_merge_f32",
    "nemochonk_gpu_greedy_verify_f32",
    "nemochonk_gpu_vp_verify_lanes_f32",
    // 10_dense_bf12_bf16
    "nemochonk_bf12_gemm_ks1",
    "nemochonk_bf12_gemm_ks4",
    "nemochonk_bf12_gemm_ks8",
    "nemochonk_bf12_gemm_ks8_m8",
    "nemochonk_bf12_gemm_relu2_ks8_m8",
    "nemochonk_bf12_gemm_relu2_ks4",
    "nemochonk_bf12_lm_head_f32",
    "nemochonk_bf12_lm_head_f32_m8",
    "nemochonk_bf12_gemm_f32_add_m8",
    "nemochonk_bf12_gemm_f32_add_m16",
    "nemochonk_bf12_dequant_rows",
    "nemochonk_bf16_b32_gemm_ks1",
    "nemochonk_bf16_b32_gemm_ks4",
    "nemochonk_bf16_b32_gemm_ks8",
    "nemochonk_bf16_b32_gemm_ks8_m8",
    "nemochonk_bf16_b32_gemm_relu2_ks8_m8",
    "nemochonk_bf16_b32_gemm_relu2_ks4",
    "nemochonk_bf16_b32_gemm_f32_m8",
    "nemochonk_bf16_b32_gemm_f32_m16",
    "nemochonk_bf16_b32_gemm_f32_add_m8",
    "nemochonk_bf16_b32_gemm_f32_add_m16",
    "nemochonk_bf16_b32_unpack_rows",
    "nemochonk_nvfp4_draft_head_f32",
    "nemochonk_lloyd2_draft_head_f32",
    "nemochonk_bf12_rerank_f32",
    "nemochonk_bf16_b32_rerank_f32",
    "nemochonk_w4cert_build_bf12",
    "nemochonk_w4cert_build_bf16",
    "nemochonk_w4cert_build_mxfp8",
    "nemochonk_w6cert_build_bf12",
    "nemochonk_w6cert_build_bf16",
    "nemochonk_w6cert_build_mxfp8",
    "nemochonk_w4cert_x_norm",
    "nemochonk_w4cert_coarse_m8",
    "nemochonk_w4cert_coarse_m16",
    "nemochonk_w4cert_coarse_m32",
    "nemochonk_w6cert_coarse_m8",
    "nemochonk_w6cert_coarse_m16",
    "nemochonk_w6cert_coarse_m32",
    "nemochonk_w4cert_seed_cut",
    "nemochonk_w4cert_filter_f32",
    "nemochonk_w4cert_rescore_bf12",
    "nemochonk_w4cert_rescore_bf16",
    "nemochonk_w4cert_rescore_mxfp8",
    "nemochonk_w4cert_fallback_bf12",
    "nemochonk_w4cert_fallback_bf16",
    "nemochonk_w4cert_fallback_mxfp8",
    "nemochonk_bf16_gemm",
    "nemochonk_mxfp8_b32_gemm_ks8_m8",
    "nemochonk_mxfp8_b32_gemm_ks4",
    "nemochonk_mxfp8_b32_gemm_relu2_ks8_m8",
    "nemochonk_mxfp8_b32_gemm_relu2_ks4",
    "nemochonk_mxfp8_b32_gemm_f32_m8",
    "nemochonk_mxfp8_b32_gemm_f32_m16",
    "nemochonk_mxfp8_b32_gemm_f32_add_m8",
    "nemochonk_mxfp8_b32_gemm_f32_add_m16",
    "nemochonk_mxfp8_b32_unpack_rows",
    "nemochonk_mxfp8_b32_rerank_f32",
    "nemochonk_nvfp4_b32_gemm_ks8_m8",
    "nemochonk_nvfp4_b32_gemm_ks4",
    "nemochonk_nvfp4_b32_gemm_relu2_ks8_m8",
    "nemochonk_nvfp4_b32_gemm_relu2_ks4",
    "nemochonk_nvfp4_b32_gemm_f32_m8",
    "nemochonk_nvfp4_b32_gemm_f32_m16",
    "nemochonk_nvfp4_b32_gemm_f32_add_m8",
    "nemochonk_nvfp4_b32_gemm_f32_add_m16",
    "nemochonk_nvfp4_b32_unpack_rows",
    "nemochonk_wht16_nvfp4_b32_gemm_ks8_m8",
    "nemochonk_wht16_nvfp4_b32_gemm_ks4",
    "nemochonk_wht16_nvfp4_b32_gemm_relu2_ks8_m8",
    "nemochonk_wht16_nvfp4_b32_gemm_relu2_ks4",
    "nemochonk_wht16_nvfp4_b32_gemm_f32_m8",
    "nemochonk_wht16_nvfp4_b32_gemm_f32_m16",
    "nemochonk_wht16_nvfp4_b32_gemm_f32_add_m8",
    "nemochonk_wht16_nvfp4_b32_gemm_f32_add_m16",
    "nemochonk_wht16_nvfp4_b32_unpack_rows",
    "nemochonk_mxfp8_b32_to_lt_strip",
    "nemochonk_bf16_to_mxfp8_lt",
    "nemochonk_clamped_relu2_to_mxfp8_lt",
    "nemochonk_nvfp4_b32_to_lt_strip",
    "nemochonk_bf16_to_nvfp4_lt_amax",
    "nemochonk_bf16_to_nvfp4_lt_quant",
    "nemochonk_dense_splitk_combine_bf16",
    "nemochonk_dense_splitk_combine_f32",
    "nemochonk_dense_splitk_combine_relu2",
    "nemochonk_dense_splitk_combine_f32_add",
    "nemochonk_bf12_gemm_bf16_m32",
    "nemochonk_bf12_gemm_f32_m32",
    "nemochonk_bf12_gemm_relu2_m32",
    "nemochonk_bf12_gemm_f32_add_m32",
    "nemochonk_bf12_splitk_m8",
    "nemochonk_bf12_splitk_m16",
    "nemochonk_bf12_splitk_m32",
    "nemochonk_bf12_prefill_tc_bf16",
    "nemochonk_bf12_prefill_tc_f32",
    "nemochonk_bf12_prefill_tc_relu2",
    "nemochonk_bf12_prefill_tc_f32_add",
    "nemochonk_bf16_b32_gemm_bf16_m32",
    "nemochonk_bf16_b32_gemm_f32_m32",
    "nemochonk_bf16_b32_gemm_relu2_m32",
    "nemochonk_bf16_b32_gemm_f32_add_m32",
    "nemochonk_bf16_b32_splitk_m8",
    "nemochonk_bf16_b32_splitk_m16",
    "nemochonk_bf16_b32_splitk_m32",
    "nemochonk_mxfp8_b32_gemm_bf16_m32",
    "nemochonk_mxfp8_b32_gemm_f32_m32",
    "nemochonk_mxfp8_b32_gemm_relu2_m32",
    "nemochonk_mxfp8_b32_gemm_f32_add_m32",
    "nemochonk_mxfp8_b32_splitk_m8",
    "nemochonk_mxfp8_b32_splitk_m16",
    "nemochonk_mxfp8_b32_splitk_m32",
    "nemochonk_nvfp4_b32_gemm_bf16_m32",
    "nemochonk_nvfp4_b32_gemm_f32_m32",
    "nemochonk_nvfp4_b32_gemm_relu2_m32",
    "nemochonk_nvfp4_b32_gemm_f32_add_m32",
    "nemochonk_nvfp4_b32_splitk_m8",
    "nemochonk_nvfp4_b32_splitk_m16",
    "nemochonk_nvfp4_b32_splitk_m32",
    "nemochonk_wht16_nvfp4_b32_gemm_bf16_m32",
    "nemochonk_wht16_nvfp4_b32_gemm_f32_m32",
    "nemochonk_wht16_nvfp4_b32_gemm_relu2_m32",
    "nemochonk_wht16_nvfp4_b32_gemm_f32_add_m32",
    "nemochonk_wht16_nvfp4_b32_splitk_m8",
    "nemochonk_wht16_nvfp4_b32_splitk_m16",
    "nemochonk_wht16_nvfp4_b32_splitk_m32",
    "nemochonk_bf16_gemv_splitk",
    "nemochonk_bf16_gemv_splitk_f13",
    "nemochonk_bf16_splitk_combine",
    "nemochonk_dense_w2_col_sparse_m1_bf16",
    "nemochonk_dense_w2_col_sparse_m1_f32",
    "nemochonk_dense_w2_col_sparse_m1_f32_add",
    "nemochonk_dense_w2_col_sparse_m4_bf16",
    "nemochonk_dense_w2_col_sparse_m4_f32",
    "nemochonk_dense_w2_col_sparse_m4_f32_add",
    "nemochonk_dense_w2_col_sparse_m8_bf16",
    "nemochonk_dense_w2_col_sparse_m8_f32",
    "nemochonk_dense_w2_col_sparse_m8_f32_add",
    "nemochonk_bf12_splitk_f13_m8",
    "nemochonk_bf12_splitk_f13_m16",
    "nemochonk_bf12_splitk_f13_m32",
    "nemochonk_bf16_b32_splitk_f13_m8",
    "nemochonk_bf16_b32_splitk_f13_m16",
    "nemochonk_bf16_b32_splitk_f13_m32",
    "nemochonk_mxfp8_b32_splitk_f13_m8",
    "nemochonk_mxfp8_b32_splitk_f13_m16",
    "nemochonk_mxfp8_b32_splitk_f13_m32",
    "nemochonk_nvfp4_b32_splitk_f13_m8",
    "nemochonk_nvfp4_b32_splitk_f13_m16",
    "nemochonk_nvfp4_b32_splitk_f13_m32",
    "nemochonk_wht16_nvfp4_b32_splitk_f13_m8",
    "nemochonk_wht16_nvfp4_b32_splitk_f13_m16",
    "nemochonk_wht16_nvfp4_b32_splitk_f13_m32",
    "nemochonk_bf16_gemm_m16_tc",
    "nemochonk_bf12_prefill_tc_m64_bf16",
    "nemochonk_bf12_prefill_tc_m64_f32",
    "nemochonk_bf12_prefill_tc_m64_relu2",
    "nemochonk_bf12_prefill_tc_m64_f32_add",
    "nemochonk_bf12_build_cs_table",
    "nemochonk_bf12_cs_seed",
    "nemochonk_bf12_cs_seed_reduce",
    "nemochonk_bf12_cs_prune_argmax",
    "nemochonk_bf12_cs_unpack_argmax",
    // 20_wide_res
    "nemochonk_wide_read_norm_bf16",
    "nemochonk_wide_read_norm_bf16_384",
    "nemochonk_wide_read_dual_norm_bf16",
    "nemochonk_wide_read_dual_norm_bf16_384",
    "nemochonk_wide_write_bf16",
    "nemochonk_wide_write_f32",
    "nemochonk_wide_write_read_norm_bf16",
    "nemochonk_wide_write_read_norm_bf16_384",
    "nemochonk_collect_wide_write_norm_bf16",
    "nemochonk_collect_wide_write_norm_bf16_384",
    // 30_gdp_householder
    "nemochonk_gdp_conv1d_silu",
    "nemochonk_gdp_conv1d_silu_fused",
    "nemochonk_gdp_conv1d_silu_fused_vec8",
    "nemochonk_gdp_conv1d_silu_fused_batched",
    "nemochonk_gdp_conv1d_silu_tree",
    "nemochonk_gdp_recurrent",
    "nemochonk_gdp_recurrent_tree",
    "nemochonk_gdp_recurrent_batched",
    "nemochonk_gdp_simt16",
    "nemochonk_gdp_simt16_batched",
    "nemochonk_gdp_prefill_wy_tc",
    "nemochonk_gdp_prefill_wy_tc_dv16",
    "nemochonk_gdp_ut_prep",
    "nemochonk_gdp_ut_scan_dv32",
    "nemochonk_gdp_ut_scan_dv16",
    "nemochonk_gdp_ut_out_gate_norm",
    "nemochonk_gdp_mamba2_gate_norm",
    "nemochonk_gdp_rollback_state_all",
    "nemochonk_gdp_rollback_tree_all",
    "nemochonk_gdp_commit_journal_batched",
    "nemochonk_gdp_rollback_conv_all",
    "nemochonk_gdp_commit_conv_batched",
    "nemochonk_frontier_record_gdp",
    "nemochonk_frontier_record_gdp_batched",
    "nemochonk_frontier_unpack_gdp",
    // 40_dsa_mqa
    "nemochonk_dsa_kv_write",
    "nemochonk_dsa_kv_write_batched",
    "nemochonk_dsa_idx_prep_q",
    "nemochonk_dsa_idx_score",
    "nemochonk_dsa_idx_score_tree",
    "nemochonk_dsa_idx_score_tc",
    "nemochonk_dsa_idx_score_tc_tree",
    "nemochonk_dsa_idx_score_tc_wide_h4",
    "nemochonk_dsa_idx_score_tc_wide_h8",
    "nemochonk_dsa_idx_score_tc_wide_h16",
    "nemochonk_dsa_idx_score_tc_wide_win_h4",
    "nemochonk_dsa_idx_score_tc_wide_win_h8",
    "nemochonk_dsa_idx_score_tc_wide_win_h16",
    "nemochonk_dsa_idx_stream_select_merge",
    "nemochonk_dsa_idx_score_tc_wide_tree_h4",
    "nemochonk_dsa_idx_score_tc_wide_tree_h8",
    "nemochonk_dsa_idx_score_tc_wide_tree_h16",
    "nemochonk_dsa_idx_score_batched",
    "nemochonk_dsa_idx_score_tc_batched",
    "nemochonk_dsa_idx_score_tc_batched_lane_h4",
    "nemochonk_dsa_idx_score_tc_batched_lane_h8",
    "nemochonk_dsa_idx_score_tc_batched_lane_h16",
    "nemochonk_dsa_idx_score_tc_wide_shared_h4",
    "nemochonk_dsa_idx_score_tc_wide_shared_h8",
    "nemochonk_dsa_idx_score_tc_wide_shared_h16",
    "nemochonk_dsa_page_bounds_build",
    "nemochonk_dsa_page_ub",
    "nemochonk_dsa_page_pick_seeds",
    "nemochonk_dsa_idx_score_tc_seeds",
    "nemochonk_dsa_page_certify_prune",
    "nemochonk_dsa_idx_score_tc_pruned",
    "nemochonk_dsa_select_topk_radix_pruned",
    "nemochonk_dsa_select_topk_hist",
    "nemochonk_dsa_mqa_attn_split",
    "nemochonk_dsa_mqa_attn_split_batched",
    "nemochonk_dsa_mqa_attn_reduce",
    "nemochonk_dsa_sparse_mqa_tc",
    "nemochonk_dsa_sparse_mqa_tc_bk32",
    "nemochonk_dsa_sparse_mqa_tc_tree",
    "nemochonk_dsa_mqa_tc_split",
    "nemochonk_dsa_mqa_tc_split_tree",
    "nemochonk_dsa_mqa_tc_split_batched",
    "nemochonk_dsa_mqa_hydragen_prefix",
    "nemochonk_dsa_mqa_tc_split_batched_suf",
    "nemochonk_dsa_mqa_tc_split_union_g2",
    "nemochonk_dsa_compact_tree_all",
    "nemochonk_dsa_kv_write_helix",
    "nemochonk_dsa_kv_write_batched_helix",
    "nemochonk_dsa_compact_tree_helix",
    "nemochonk_dsa_pack_q_hm",
    "nemochonk_dsa_idx_score_helix_tc",
    "nemochonk_dsa_idx_score_helix_tc_batched",
    "nemochonk_dsa_select_topk_helix",
    "nemochonk_dsa_helix_pack_topk",
    "nemochonk_dsa_helix_topk_merge",
    "nemochonk_dsa_mqa_helix_split",
    "nemochonk_dsa_mqa_helix_split_batched",
    "nemochonk_dsa_helix_pack_oml",
    "nemochonk_dsa_helix_merge",
    // 50_moe_mxfp4
    "nemochonk_router_proj_f32",
    "nemochonk_router_proj_tf32_tc",
    "nemochonk_router_sigmoid_topk",
    "nemochonk_moe_router_rankcast_prefill",
    "nemochonk_mx_act_quant",
    "nemochonk_mx_act_quant_p",
    "nemochonk_mx_build_plan_global",
    "nemochonk_router_topk_and_plan_global",
    "nemochonk_mx_up_g1",
    "nemochonk_mx_up_g2",
    "nemochonk_mx_up_g3",
    "nemochonk_mx_up_g4",
    "nemochonk_mx_down_g1",
    "nemochonk_mx_down_g2",
    "nemochonk_mx_down_g3",
    "nemochonk_mx_down_g4",
    "nemochonk_mx_plan_w",
    "nemochonk_mx_up_w",
    "nemochonk_mx_down_w",
    "nemochonk_mx_down_w_col",
    "nemochonk_mx_up_g_bf16_1",
    "nemochonk_mx_up_g_bf16_2",
    "nemochonk_mx_up_g_bf16_3",
    "nemochonk_mx_up_g_bf16_4",
    "nemochonk_mx_up_bp_bf16_c1",
    "nemochonk_mx_up_bp_bf16_c4",
    "nemochonk_mx_up_bp_bf16_c8",
    "nemochonk_mx_down_col_det",
    "nemochonk_moe_weighted_combine_f32",
    "nemochonk_rmsnorm_f32_to_bf16",
    "nemochonk_moe_combine_rmsnorm_bf16",
    // 55_moe_tfq5
    "nemochonk_tfq5_prep_up_x",
    "nemochonk_tfq5_up_g1",
    "nemochonk_tfq5_up_g2",
    "nemochonk_tfq5_up_g1_sk2",
    "nemochonk_tfq5_up_g1_fold",
    "nemochonk_tfq5_up_g1_fold_sk2",
    "nemochonk_tfq5_up_sk2_epilogue",
    "nemochonk_tfq5_up_skn_epilogue",
    "nemochonk_tfq5_down_g1",
    "nemochonk_tfq5_down_g2",
    "nemochonk_tfq5_down_g1_sk2",
    "nemochonk_tfq5_down_sk2_epilogue",
    "nemochonk_tfq5_down_skn_epilogue",
    "nemochonk_tfq5_up_w_fp8",
    "nemochonk_tfq5_down_w_fp8",
    "nemochonk_tfq5_down_w_fp8_nb2",
    "nemochonk_tfq5_up_w_fp16",
    "nemochonk_tfq5_down_w_fp16",
    "nemochonk_tfq5_tier_doorbell",
    "nemochonk_tfq5_tier_prefetch",
    // 60_pixtral_vit
    "nemochonk_vit_patch_conv",
    "nemochonk_vit_qkv_rope_split",
    "nemochonk_vit_2d_rope_interleaved",
    "nemochonk_vit_bidir_attn",
    "nemochonk_vit_swiglu",
    "nemochonk_vit_swiglu_strided",
    "nemochonk_vit_patch_merge",
    "nemochonk_vit_gelu_tanh",
    "nemochonk_embed_splice_vision",
    "nemochonk_vit_add_rmsnorm",
    // 70_dflash2
    "nc_df2_wide_read_tap_bf16",
    "nc_df2_copy_tap_bf16",
    "nc_df2_mean_stream_tap_bf16",
    "nc_df2_fill_mask_embed",
    "nc_df2_convk_prepare_vec4",
    "nc_df2_convk_res_norm_bf16",
    "nc_df2_convk_res_norm_f32",
    "nc_df2_swiglu_bf16",
    "nc_df2_ctx_kv_write",
    "nc_df2_ctx_kv_write_batched",
    "nc_df2_qk_rope_batch",
    "nc_df2_attn_ring_tc",
    "nc_df2_attn_combine",
    "nc_df2_gather_x_mask",
    "nc_df2_gather_tap_rows_bf16",
    "nc_df2_lloyd2_draft_head_multi_f32",
    "nc_df2_nvfp4_draft_head_multi_f32",
    "nc_df2_bucket_shortlist_multi_f32",
    "nc_df2_bucket_shortlist_strided_multi_f32",
    "nc_df2_bf12_rerank_multi_f32",
    "nc_df2_bf16_b32_rerank_multi_f32",
    "nc_df2_mxfp8_b32_rerank_multi_f32",
    "nc_df2_sort_rerank_multi_f32",
    "nc_df2_merge_top_ranks",
    "nc_df2_sel_walk",
    "nemochonk_df2_ctree_build",
    "nemochonk_df2_compact_taps",
    "nc_df2_extract_nonlocal_dsa",
    "nc_df2_v25_samp_mlp",
    "nc_df2_v25_gather_carry_emb",
    "nc_df2_v25_slot_cond",
    "nc_df2_v25_dsa_global",
    "nc_df2_v25_scaled_add",
    "nc_df2_v25_silu_bf16",
    "nc_df2_v25_add_bf16",
    "nc_df2_v25_conf_eval",
    "nc_df2_v25_lt_prep",
    "nc_df2_cond_set_if_any_u32",
    "nc_df2_cond_set_while_lt_u32",
    "nc_df2_rec_gi_proj",
];

// ---- Exact `#[repr(C)]` ABI structs mirrored in `50_moe_mxfp4.cuh` & `55_moe_tfq5.cuh` ----
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcMxUpArgs {
    pub w: u64,
    pub e_stride: u64,
    pub mt_stride: u64,
    pub xq: u64,
    pub xs: u64,
    pub plan: u64,
    pub hq: u64,
    pub hs: u64,
    pub e_offs: u64,
    pub rows: i32,
    pub top_k: i32,
    pub e_first: i32,
    pub n_local: i32,
    pub nkb: i32,
    pub slice: i32,
    pub ldx: i32,
    pub ldxs: i32,
    pub ldh: i32,
    pub ldhs: i32,
    pub clamp_c: f32,
    pub pad0: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcMxDownArgs {
    pub w: u64,
    pub e_stride: u64,
    pub mt_stride: u64,
    pub hq: u64,
    pub hs: u64,
    pub plan: u64,
    pub route_out: u64,
    pub e_offs: u64,
    pub rows: i32,
    pub top_k: i32,
    pub e_first: i32,
    pub n_local: i32,
    pub nkb: i32,
    pub dim: i32,
    pub ldh: i32,
    pub ldhs: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcMxPlanWArgs {
    pub ids: u64,
    pub cnt: u64,
    pub off: u64,
    pub list: u64,
    pub tile_e: u64,
    pub tile_s: u64,
    pub n_tiles: u64,
    pub slot_of_e: u64,
    pub owner_of_e: u64,
    pub mirror_of_e: u64,
    pub route_local_slot: u64,
    pub rows: i32,
    pub top_k: i32,
    pub e_first: i32,
    pub n_local: i32,
    pub max_tiles: i32,
    pub tt: i32,
    pub my_rank: i32,
    pub world: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcMxWideArgs {
    pub w: u64,
    pub e_stride: u64,
    pub mt_stride: u64,
    pub aq: u64,
    pub as_: u64,
    pub list: u64,
    pub off: u64,
    pub tile_e: u64,
    pub tile_s: u64,
    pub n_tiles: u64,
    pub hq: u64,
    pub hs: u64,
    pub route_out: u64,
    pub e_offs: u64,
    pub top_k: i32,
    pub nkb: i32,
    pub slice: i32,
    pub dim: i32,
    pub lda: i32,
    pub ldas: i32,
    pub ldh: i32,
    pub ldhs: i32,
    pub clamp_c: f32,
    pub pad0: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcTfq5PrepUpXArgs {
    pub up_su: u64,
    pub x_bf16: u64,
    pub plan: u64,
    pub x_rot: u64,
    pub x_scale: u64,
    pub top_k: i32,
    pub hidden: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcTfq5UpArgs {
    pub up_w: u64,
    pub up_scales: u64,
    pub up_sv: u64,
    pub down_su: u64,
    pub lut_fp16: u64,
    pub x_rot: u64,
    pub x_scale: u64,
    pub plan: u64,
    pub act_rot: u64,
    pub act_scale: u64,
    pub up_w_stride: u64,
    pub up_word_offs: u64,
    pub top_k: i32,
    pub hidden: i32,
    pub moe_ns: i32,
    pub rate_x2: i32,
    pub clamp_c: f32,
    pub pad0: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcTfq5DownArgs {
    pub down_w: u64,
    pub down_scales: u64,
    pub down_sv: u64,
    pub lut_fp16: u64,
    pub act_rot: u64,
    pub act_scale: u64,
    pub plan: u64,
    pub route_out: u64,
    pub dn_w_stride: u64,
    pub dn_word_offs: u64,
    pub top_k: i32,
    pub hidden: i32,
    pub moe_ns: i32,
    pub rate_x2: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcTfq5WideArgs {
    pub w: u64,
    pub scales: u64,
    pub su: u64,
    pub sv: u64,
    pub next_su: u64,
    pub lut: u64,
    pub inp: u64,
    pub inp_scale: u64,
    pub list: u64,
    pub off: u64,
    pub tile_e: u64,
    pub tile_s: u64,
    pub n_tiles: u64,
    pub out: u64,
    pub out_scale: u64,
    pub w_stride: u64,
    pub word_offs: u64,
    pub top_k: i32,
    pub n_out: i32,
    pub k_in: i32,
    pub rate_x2: i32,
    pub clamp_c: f32,
    pub pad0: i32,
}

const _: () = assert!(std::mem::size_of::<NcTfq5UpArgs>() == 120);
const _: () = assert!(std::mem::size_of::<NcTfq5DownArgs>() == 96);
const _: () = assert!(std::mem::size_of::<NcTfq5WideArgs>() == 160);

const _: () = assert!(std::mem::size_of::<NcMxUpArgs>() == 120);
const _: () = assert!(std::mem::size_of::<NcMxDownArgs>() == 96);
const _: () = assert!(std::mem::size_of::<NcMxWideArgs>() == 152);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcMxWideColArgs {
    pub w2_col: u64,
    pub s2_raw: u64,
    pub aq: u64,
    pub as_: u64,
    pub list: u64,
    pub off: u64,
    pub tile_e: u64,
    pub tile_s: u64,
    pub n_tiles: u64,
    pub route_out: u64,
    pub nkb: i32,
    pub slice: i32,
    pub dim: i32,
    pub lda: i32,
    pub ldas: i32,
    pub pad0: i32,
}
const _: () = assert!(std::mem::size_of::<NcMxWideColArgs>() == 104);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcMxUpBf16Args {
    pub w: u64,
    pub e_stride: u64,
    pub mt_stride: u64,
    pub xq: u64,
    pub xs: u64,
    pub plan: u64,
    pub h_bf16: u64,
    pub active_mask: u64,
    pub alive_mask: u64,
    pub e_offs: u64,
    pub rows: i32,
    pub top_k: i32,
    pub e_first: i32,
    pub n_local: i32,
    pub nkb: i32,
    pub slice: i32,
    pub ldx: i32,
    pub ldxs: i32,
    pub ldh: i32,
    pub clamp_c: f32,
    pub relu2_tau: f32,
    pub pad_tau: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcMxUpBpArgs {
    pub p32: u64,
    pub p1: u64,
    pub p0: u64,
    pub s1: u64,
    pub rem2: u64,
    pub rem3: u64,
    pub x_bf16: u64,
    pub plan: u64,
    pub h_bf16: u64,
    pub active_mask: u64,
    pub alive_mask: u64,
    pub rows: i32,
    pub top_k: i32,
    pub nkb: i32,
    pub slice: i32,
    pub ldx: i32,
    pub ldh: i32,
    pub clamp_c: f32,
    pub conf_c: f32,
    pub relu2_tau: f32,
    pub pad_tau: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcMxDownColArgs {
    pub w2_col: u64,
    pub s2_raw: u64,
    pub h_bf16: u64,
    pub active_mask: u64,
    pub plan: u64,
    pub route_out: u64,
    pub n_local: i32,
    pub nkb: i32,
    pub slice: i32,
    pub dim: i32,
    pub ldh: i32,
    pub pad0: i32,
}

const _: () = assert!(std::mem::size_of::<NcMxUpBf16Args>() == 128);
const _: () = assert!(std::mem::size_of::<NcMxUpBpArgs>() == 128);
const _: () = assert!(std::mem::size_of::<NcMxDownColArgs>() == 72);

/// Output epilogue mode for unified dense GEMM dispatch.
#[derive(Clone, Copy, Debug)]
enum DenseOutMode {
    Bf16,
    F32,
    Relu2(f32),
    F32Add,
}

impl DenseOutMode {
    #[inline]
    fn clamp_c(self) -> f32 {
        match self {
            Self::Relu2(c) => c,
            _ => 0.0,
        }
    }

    #[inline]
    fn out_f32(self) -> bool {
        matches!(self, Self::F32 | Self::F32Add)
    }

    #[inline]
    fn beta(self) -> f32 {
        match self {
            Self::F32Add => 1.0,
            _ => 0.0,
        }
    }
}

/// Uniform descriptor across blocked-32 dense weight formats (`Bf12`, `Bf16B32`, `Mxfp8`, `Nvfp4`/`WHT16-Nvfp4`).
#[derive(Clone, Copy)]
enum B32Spec {
    Bf12 { buf: u64, esc_off: u64, esc_kv: u64, e_base: u32 },
    Bf16B32 { buf: u64 },
    Mxfp8 { buf: u64, lt_w: Option<(u64, u64)> },
    Nvfp4 { buf: u64, gs_row: u64, wht16: bool, tensor_gs: f32, lt_w: Option<(u64, u64)> },
}

impl B32Spec {
    fn gs_ptr(self) -> u64 {
        match self {
            Self::Nvfp4 { gs_row, .. } => gs_row,
            _ => 0,
        }
    }

    fn splitk_name(self, bm_rows: usize) -> &'static str {
        match (self, bm_rows) {
            (Self::Bf12 { .. }, 8) => "nemochonk_bf12_splitk_m8",
            (Self::Bf12 { .. }, 16) => "nemochonk_bf12_splitk_m16",
            (Self::Bf12 { .. }, _) => "nemochonk_bf12_splitk_m32",
            (Self::Bf16B32 { .. }, 8) => "nemochonk_bf16_b32_splitk_m8",
            (Self::Bf16B32 { .. }, 16) => "nemochonk_bf16_b32_splitk_m16",
            (Self::Bf16B32 { .. }, _) => "nemochonk_bf16_b32_splitk_m32",
            (Self::Mxfp8 { .. }, 8) => "nemochonk_mxfp8_b32_splitk_m8",
            (Self::Mxfp8 { .. }, 16) => "nemochonk_mxfp8_b32_splitk_m16",
            (Self::Mxfp8 { .. }, _) => "nemochonk_mxfp8_b32_splitk_m32",
            (Self::Nvfp4 { wht16: false, .. }, 8) => "nemochonk_nvfp4_b32_splitk_m8",
            (Self::Nvfp4 { wht16: false, .. }, 16) => "nemochonk_nvfp4_b32_splitk_m16",
            (Self::Nvfp4 { wht16: false, .. }, _) => "nemochonk_nvfp4_b32_splitk_m32",
            (Self::Nvfp4 { wht16: true, .. }, 8) => "nemochonk_wht16_nvfp4_b32_splitk_m8",
            (Self::Nvfp4 { wht16: true, .. }, 16) => "nemochonk_wht16_nvfp4_b32_splitk_m16",
            (Self::Nvfp4 { wht16: true, .. }, _) => "nemochonk_wht16_nvfp4_b32_splitk_m32",
        }
    }

    fn f13_splitk_name(self, bm_rows: usize) -> &'static str {
        match (self, bm_rows) {
            (Self::Bf12 { .. }, 8) => "nemochonk_bf12_splitk_f13_m8",
            (Self::Bf12 { .. }, 16) => "nemochonk_bf12_splitk_f13_m16",
            (Self::Bf12 { .. }, _) => "nemochonk_bf12_splitk_f13_m32",
            (Self::Bf16B32 { .. }, 8) => "nemochonk_bf16_b32_splitk_f13_m8",
            (Self::Bf16B32 { .. }, 16) => "nemochonk_bf16_b32_splitk_f13_m16",
            (Self::Bf16B32 { .. }, _) => "nemochonk_bf16_b32_splitk_f13_m32",
            (Self::Mxfp8 { .. }, 8) => "nemochonk_mxfp8_b32_splitk_f13_m8",
            (Self::Mxfp8 { .. }, 16) => "nemochonk_mxfp8_b32_splitk_f13_m16",
            (Self::Mxfp8 { .. }, _) => "nemochonk_mxfp8_b32_splitk_f13_m32",
            (Self::Nvfp4 { wht16: false, .. }, 8) => "nemochonk_nvfp4_b32_splitk_f13_m8",
            (Self::Nvfp4 { wht16: false, .. }, 16) => "nemochonk_nvfp4_b32_splitk_f13_m16",
            (Self::Nvfp4 { wht16: false, .. }, _) => "nemochonk_nvfp4_b32_splitk_f13_m32",
            (Self::Nvfp4 { wht16: true, .. }, 8) => "nemochonk_wht16_nvfp4_b32_splitk_f13_m8",
            (Self::Nvfp4 { wht16: true, .. }, 16) => "nemochonk_wht16_nvfp4_b32_splitk_f13_m16",
            (Self::Nvfp4 { wht16: true, .. }, _) => "nemochonk_wht16_nvfp4_b32_splitk_f13_m32",
        }
    }

    fn m32_name(self, mode: DenseOutMode) -> &'static str {
        match (self, mode) {
            (Self::Bf12 { .. }, DenseOutMode::Bf16) => "nemochonk_bf12_gemm_bf16_m32",
            (Self::Bf12 { .. }, DenseOutMode::F32) => "nemochonk_bf12_gemm_f32_m32",
            (Self::Bf12 { .. }, DenseOutMode::Relu2(_)) => "nemochonk_bf12_gemm_relu2_m32",
            (Self::Bf12 { .. }, DenseOutMode::F32Add) => "nemochonk_bf12_gemm_f32_add_m32",
            (Self::Bf16B32 { .. }, DenseOutMode::Bf16) => "nemochonk_bf16_b32_gemm_bf16_m32",
            (Self::Bf16B32 { .. }, DenseOutMode::F32) => "nemochonk_bf16_b32_gemm_f32_m32",
            (Self::Bf16B32 { .. }, DenseOutMode::Relu2(_)) => "nemochonk_bf16_b32_gemm_relu2_m32",
            (Self::Bf16B32 { .. }, DenseOutMode::F32Add) => "nemochonk_bf16_b32_gemm_f32_add_m32",
            (Self::Mxfp8 { .. }, DenseOutMode::Bf16) => "nemochonk_mxfp8_b32_gemm_bf16_m32",
            (Self::Mxfp8 { .. }, DenseOutMode::F32) => "nemochonk_mxfp8_b32_gemm_f32_m32",
            (Self::Mxfp8 { .. }, DenseOutMode::Relu2(_)) => "nemochonk_mxfp8_b32_gemm_relu2_m32",
            (Self::Mxfp8 { .. }, DenseOutMode::F32Add) => "nemochonk_mxfp8_b32_gemm_f32_add_m32",
            (Self::Nvfp4 { wht16: false, .. }, DenseOutMode::Bf16) => "nemochonk_nvfp4_b32_gemm_bf16_m32",
            (Self::Nvfp4 { wht16: false, .. }, DenseOutMode::F32) => "nemochonk_nvfp4_b32_gemm_f32_m32",
            (Self::Nvfp4 { wht16: false, .. }, DenseOutMode::Relu2(_)) => "nemochonk_nvfp4_b32_gemm_relu2_m32",
            (Self::Nvfp4 { wht16: false, .. }, DenseOutMode::F32Add) => "nemochonk_nvfp4_b32_gemm_f32_add_m32",
            (Self::Nvfp4 { wht16: true, .. }, DenseOutMode::Bf16) => "nemochonk_wht16_nvfp4_b32_gemm_bf16_m32",
            (Self::Nvfp4 { wht16: true, .. }, DenseOutMode::F32) => "nemochonk_wht16_nvfp4_b32_gemm_f32_m32",
            (Self::Nvfp4 { wht16: true, .. }, DenseOutMode::Relu2(_)) => "nemochonk_wht16_nvfp4_b32_gemm_relu2_m32",
            (Self::Nvfp4 { wht16: true, .. }, DenseOutMode::F32Add) => "nemochonk_wht16_nvfp4_b32_gemm_f32_add_m32",
        }
    }

    fn m16_name_ks(self, m: usize, ntiles: usize, mode: DenseOutMode) -> (&'static str, usize) {
        match (self, mode) {
            (Self::Bf12 { .. }, DenseOutMode::Bf16) => {
                if m <= 8 { ("nemochonk_bf12_gemm_ks8_m8", 8) }
                else if ntiles <= 64 { ("nemochonk_bf12_gemm_ks8", 8) }
                else if ntiles <= 256 { ("nemochonk_bf12_gemm_ks4", 4) }
                else { ("nemochonk_bf12_gemm_ks1", 1) }
            }
            (Self::Bf12 { .. }, DenseOutMode::Relu2(_)) => {
                if m <= 8 { ("nemochonk_bf12_gemm_relu2_ks8_m8", 8) }
                else { ("nemochonk_bf12_gemm_relu2_ks4", 4) }
            }
            (Self::Bf12 { .. }, DenseOutMode::F32) => {
                if m <= 8 { ("nemochonk_bf12_lm_head_f32_m8", 8) }
                else { ("nemochonk_bf12_lm_head_f32", 8) }
            }
            (Self::Bf12 { .. }, DenseOutMode::F32Add) => {
                if m <= 8 { ("nemochonk_bf12_gemm_f32_add_m8", 8) }
                else { ("nemochonk_bf12_gemm_f32_add_m16", 8) }
            }
            (Self::Bf16B32 { .. }, DenseOutMode::Bf16) => {
                if m <= 8 { ("nemochonk_bf16_b32_gemm_ks8_m8", 8) }
                else if ntiles <= 64 { ("nemochonk_bf16_b32_gemm_ks8", 8) }
                else if ntiles <= 256 { ("nemochonk_bf16_b32_gemm_ks4", 4) }
                else { ("nemochonk_bf16_b32_gemm_ks1", 1) }
            }
            (Self::Bf16B32 { .. }, DenseOutMode::Relu2(_)) => {
                if m <= 8 { ("nemochonk_bf16_b32_gemm_relu2_ks8_m8", 8) }
                else { ("nemochonk_bf16_b32_gemm_relu2_ks4", 4) }
            }
            (Self::Bf16B32 { .. }, DenseOutMode::F32) => {
                if m <= 8 { ("nemochonk_bf16_b32_gemm_f32_m8", 8) }
                else { ("nemochonk_bf16_b32_gemm_f32_m16", 8) }
            }
            (Self::Bf16B32 { .. }, DenseOutMode::F32Add) => {
                if m <= 8 { ("nemochonk_bf16_b32_gemm_f32_add_m8", 8) }
                else { ("nemochonk_bf16_b32_gemm_f32_add_m16", 8) }
            }
            (Self::Mxfp8 { .. }, DenseOutMode::Bf16) => {
                if m <= 8 { ("nemochonk_mxfp8_b32_gemm_ks8_m8", 8) }
                else { ("nemochonk_mxfp8_b32_gemm_ks4", 4) }
            }
            (Self::Mxfp8 { .. }, DenseOutMode::Relu2(_)) => {
                if m <= 8 { ("nemochonk_mxfp8_b32_gemm_relu2_ks8_m8", 8) }
                else { ("nemochonk_mxfp8_b32_gemm_relu2_ks4", 4) }
            }
            (Self::Mxfp8 { .. }, DenseOutMode::F32) => {
                if m <= 8 { ("nemochonk_mxfp8_b32_gemm_f32_m8", 8) }
                else { ("nemochonk_mxfp8_b32_gemm_f32_m16", 4) }
            }
            (Self::Mxfp8 { .. }, DenseOutMode::F32Add) => {
                if m <= 8 { ("nemochonk_mxfp8_b32_gemm_f32_add_m8", 8) }
                else { ("nemochonk_mxfp8_b32_gemm_f32_add_m16", 4) }
            }
            (Self::Nvfp4 { wht16: false, .. }, DenseOutMode::Bf16) => {
                if m <= 8 { ("nemochonk_nvfp4_b32_gemm_ks8_m8", 8) }
                else { ("nemochonk_nvfp4_b32_gemm_ks4", 4) }
            }
            (Self::Nvfp4 { wht16: false, .. }, DenseOutMode::Relu2(_)) => {
                if m <= 8 { ("nemochonk_nvfp4_b32_gemm_relu2_ks8_m8", 8) }
                else { ("nemochonk_nvfp4_b32_gemm_relu2_ks4", 4) }
            }
            (Self::Nvfp4 { wht16: false, .. }, DenseOutMode::F32) => {
                if m <= 8 { ("nemochonk_nvfp4_b32_gemm_f32_m8", 8) }
                else { ("nemochonk_nvfp4_b32_gemm_f32_m16", 4) }
            }
            (Self::Nvfp4 { wht16: false, .. }, DenseOutMode::F32Add) => {
                if m <= 8 { ("nemochonk_nvfp4_b32_gemm_f32_add_m8", 8) }
                else { ("nemochonk_nvfp4_b32_gemm_f32_add_m16", 4) }
            }
            (Self::Nvfp4 { wht16: true, .. }, DenseOutMode::Bf16) => {
                if m <= 8 { ("nemochonk_wht16_nvfp4_b32_gemm_ks8_m8", 8) }
                else { ("nemochonk_wht16_nvfp4_b32_gemm_ks4", 4) }
            }
            (Self::Nvfp4 { wht16: true, .. }, DenseOutMode::Relu2(_)) => {
                if m <= 8 { ("nemochonk_wht16_nvfp4_b32_gemm_relu2_ks8_m8", 8) }
                else { ("nemochonk_wht16_nvfp4_b32_gemm_relu2_ks4", 4) }
            }
            (Self::Nvfp4 { wht16: true, .. }, DenseOutMode::F32) => {
                if m <= 8 { ("nemochonk_wht16_nvfp4_b32_gemm_f32_m8", 8) }
                else { ("nemochonk_wht16_nvfp4_b32_gemm_f32_m16", 4) }
            }
            (Self::Nvfp4 { wht16: true, .. }, DenseOutMode::F32Add) => {
                if m <= 8 { ("nemochonk_wht16_nvfp4_b32_gemm_f32_add_m8", 8) }
                else { ("nemochonk_wht16_nvfp4_b32_gemm_f32_add_m16", 4) }
            }
        }
    }

    fn unpack_name(self) -> &'static str {
        match self {
            Self::Bf12 { .. } => "nemochonk_bf12_dequant_rows",
            Self::Bf16B32 { .. } => "nemochonk_bf16_b32_unpack_rows",
            Self::Mxfp8 { .. } => "nemochonk_mxfp8_b32_unpack_rows",
            Self::Nvfp4 { wht16: false, .. } => "nemochonk_nvfp4_b32_unpack_rows",
            Self::Nvfp4 { wht16: true, .. } => "nemochonk_wht16_nvfp4_b32_unpack_rows",
        }
    }

    fn push_weight_args(self, ka: &mut KArgs, with_gs: bool) {
        match self {
            Self::Bf12 { buf, esc_off, esc_kv, e_base } => {
                ka.v(buf).v(esc_off).v(esc_kv).v(e_base);
            }
            Self::Bf16B32 { buf } | Self::Mxfp8 { buf, .. } => {
                ka.v(buf);
            }
            Self::Nvfp4 { buf, gs_row, .. } => {
                ka.v(buf);
                if with_gs {
                    ka.v(gs_row);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_gemm_args(
        self,
        ka: &mut KArgs,
        with_gs: bool,
        x: u64,
        y: u64,
        m: usize,
        k: usize,
        n: usize,
        k_stride: usize,
    ) {
        self.push_weight_args(ka, with_gs);
        ka.v(x).v(y).v(m as i32).v(k as i32).v(n as i32).v(k_stride as i32);
    }

    fn push_unpack_args(self, ka: &mut KArgs, strip_ptr: u64, r0_tile: i32, rn: i32, k: i32) {
        match self {
            Self::Bf12 { buf, esc_off, esc_kv, e_base } => {
                ka.v(buf).v(esc_off).v(esc_kv).v(e_base);
            }
            Self::Bf16B32 { buf } | Self::Mxfp8 { buf, .. } => {
                ka.v(buf);
            }
            Self::Nvfp4 { buf, gs_row, .. } => {
                ka.v(buf).v(gs_row);
            }
        }
        ka.v(strip_ptr).v(r0_tile).v(rn).v(k);
    }
}

pub struct NemoChonkKernels {
    /// Holds embedded `gpu_nemochonk.ptx` module AND retains `Arc<CudaDevice>` (Guard 13!).
    pub ptx: PtxModule,
    pub dev: Arc<CudaDevice>,
    blas: SendCublas,
    _blas_ws: CudaSlice<u8>,
    strip_bf16: CudaSlice<u16>,
    /// 4-float device scratch (`[alpha, beta, amax_u32, pad]`) for zero-host-sync `cuBLASLt` `W4A4`.
    lt_ab_dev: CudaSlice<f32>,
    /// Dual Split-K scratch buffers (`[0]` main stream, `[1]` `side_stream`) preventing fork races.
    splitk_part: [CudaSlice<f32>; 2],
    splitk_done: [CudaSlice<i32>; 2],
    /// Secondary stream + CUDA events for intra-graph sibling-branch overlap (`ST-GRAPH-006`).
    side_stream: sys::CUstream,
    ev_graph_fork: sys::CUevent,
    ev_graph_join: sys::CUevent,
    active_stream: std::sync::atomic::AtomicPtr<sys::CUstream_st>,
    dma_ring: std::sync::OnceLock<parking_lot::Mutex<crate::dma_bypass::StepUploadRing>>,
    pub tp_k2_prefetch: bool,
    pub ep_rankcast_prefill: bool,
}

unsafe impl Send for NemoChonkKernels {}
unsafe impl Sync for NemoChonkKernels {}

impl NemoChonkKernels {
    pub fn load(dev: &Arc<CudaDevice>) -> Result<&'static Self> {
        if let Some(k) = GLOBAL.get() {
            return Ok(k);
        }
        let ptx = PtxModule::load_embedded(
            dev,
            "gpu_nemochonk",
            crate::ptx_embed::GPU_NEMOCHONK,
            FNS,
            Some("nemochonk_kernel_build_id"),
        )?;

        let mut bh: cudarc::cublas::sys::cublasHandle_t = std::ptr::null_mut();
        let rc = unsafe { cudarc::cublas::sys::cublasCreate_v2(&mut bh) };
        ensure!(
            rc == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && !bh.is_null(),
            "gpu_nemochonk cublasCreate_v2 failed: {rc:?}"
        );
        let rs = unsafe {
            cudarc::cublas::sys::cublasSetStream_v2(
                bh,
                ptx.stream.get() as cudarc::cublas::sys::cudaStream_t,
            )
        };
        ensure!(
            rs == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "gpu_nemochonk cublasSetStream_v2 failed: {rs:?}"
        );
        let blas_ws = dev.alloc_zeros::<u8>(CUBLAS_WS_BYTES)?;
        let rw = unsafe {
            cudarc::cublas::sys::cublasSetWorkspace_v2(
                bh,
                (*blas_ws.device_ptr()) as *mut c_void,
                CUBLAS_WS_BYTES,
            )
        };
        ensure!(
            rw == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "gpu_nemochonk cublasSetWorkspace_v2 failed: {rw:?}"
        );
        let strip_bf16 = dev.alloc_zeros::<u16>(STRIP_BF16_ELEMS)?;
        let lt_ab_dev = dev.alloc_zeros::<f32>(4)?;
        let splitk_part = [
            dev.alloc_zeros::<f32>(SPLITK_PART_FLOATS)?,
            dev.alloc_zeros::<f32>(SPLITK_PART_FLOATS)?,
        ];
        let splitk_done = [
            dev.alloc_zeros::<i32>(65536)?,
            dev.alloc_zeros::<i32>(65536)?,
        ];
        let mut side_stream: sys::CUstream = std::ptr::null_mut();
        let rs_side = unsafe {
            sys::cuStreamCreate(&mut side_stream, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32)
        };
        ensure!(
            rs_side == sys::CUresult::CUDA_SUCCESS && !side_stream.is_null(),
            "gpu_nemochonk cuStreamCreate side_stream: {rs_side:?}"
        );
        let mut ev_graph_fork: sys::CUevent = std::ptr::null_mut();
        let mut ev_graph_join: sys::CUevent = std::ptr::null_mut();
        let re0 = unsafe {
            sys::cuEventCreate(&mut ev_graph_fork, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
        };
        let re1 = unsafe {
            sys::cuEventCreate(&mut ev_graph_join, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
        };
        ensure!(
            re0 == sys::CUresult::CUDA_SUCCESS && re1 == sys::CUresult::CUDA_SUCCESS,
            "gpu_nemochonk cuEventCreate fork/join: {re0:?} {re1:?}"
        );
        let main_st = ptx.stream.get();
        // ST-PTX-016: Keep compute streams in local sync domain (`false`) to avoid remote RDMA L2 coherence stalls.
        let _ = crate::l2_pin::set_stream_mem_sync_domain(main_st, false);
        let _ = crate::l2_pin::set_stream_mem_sync_domain(side_stream, false);
        let tp_k2_prefetch = !matches!(
            crate::opts::var(crate::opt!("tp-k2-prefetch"))
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("off") | Ok("0") | Ok("false")
        );
        let ep_rankcast_prefill = matches!(
            crate::opts::get(crate::opt!("ep-rankcast"))
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("prefill")
        );

        let inst = Self {
            ptx,
            dev: Arc::clone(dev),
            blas: SendCublas(bh),
            _blas_ws: blas_ws,
            strip_bf16,
            lt_ab_dev,
            splitk_part,
            splitk_done,
            side_stream,
            ev_graph_fork,
            ev_graph_join,
            active_stream: std::sync::atomic::AtomicPtr::new(main_st),
            dma_ring: std::sync::OnceLock::new(),
            tp_k2_prefetch,
            ep_rankcast_prefill,
        };
        let _ = GLOBAL.set(inst);
        Ok(GLOBAL.get().unwrap())
    }

    #[inline]
    pub fn set_global_runtime_profile(gdp_state_fp16: bool, prefill_quant: bool) {
        NC_GDP_STATE_FP16.store(gdp_state_fp16, std::sync::atomic::Ordering::Relaxed);
        NC_PREFILL_QUANT.store(prefill_quant, std::sync::atomic::Ordering::Relaxed);
    }

    #[inline]
    pub fn set_global_max_profile_knobs(moe_k_min: usize, relu2_tau: f32, dsa_idx_u8: bool) {
        NC_MOE_K_MIN.store(moe_k_min, std::sync::atomic::Ordering::Relaxed);
        NC_RELU2_TAU_BITS.store(relu2_tau.max(0.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
        NC_DSA_IDX_U8.store(dsa_idx_u8, std::sync::atomic::Ordering::Relaxed);
    }

    #[inline]
    pub fn global_gdp_state_fp16() -> bool {
        NC_GDP_STATE_FP16.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub fn global_prefill_quant() -> bool {
        NC_PREFILL_QUANT.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub fn global_moe_k_min() -> usize {
        NC_MOE_K_MIN.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub fn global_relu2_tau() -> f32 {
        f32::from_bits(NC_RELU2_TAU_BITS.load(std::sync::atomic::Ordering::Relaxed))
    }

    #[inline]
    pub fn global_dsa_idx_u8() -> bool {
        NC_DSA_IDX_U8.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub fn stream(&self) -> sys::CUstream {
        self.ptx.stream.get()
    }

    #[inline]
    pub fn cur_stream(&self) -> sys::CUstream {
        self.active_stream.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Lazily initialized 1-CTA `DEVICEMAP` staging ring for zero-PCIe metadata uploads & small readbacks.
    pub fn dma_ring(&self) -> &parking_lot::Mutex<crate::dma_bypass::StepUploadRing> {
        self.dma_ring.get_or_init(|| {
            let sf = self
                .ptx
                .func("nemochonk_dma_bypass_scatter")
                .expect("nemochonk_dma_bypass_scatter");
            let gf = self
                .ptx
                .func("nemochonk_dma_bypass_gather")
                .expect("nemochonk_dma_bypass_gather");
            parking_lot::Mutex::new(crate::dma_bypass::StepUploadRing::new_raw(
                &self.dev,
                256 * 1024,
                sf,
                gf,
            ))
        })
    }

    #[inline]
    fn splitk_part_ptr(&self) -> u64 {
        let idx = usize::from(self.cur_stream() == self.side_stream);
        dp(&self.splitk_part[idx])
    }

    #[inline]
    fn splitk_done_ptr(&self) -> u64 {
        let idx = usize::from(self.cur_stream() == self.side_stream);
        dp(&self.splitk_done[idx])
    }

    pub fn run_on_stream<F: FnOnce() -> Result<()>>(&self, stream: sys::CUstream, f: F) -> Result<()> {
        let prev = self.active_stream.swap(stream, std::sync::atomic::Ordering::Relaxed);
        if prev != stream {
            let _ = unsafe { cudarc::cublas::sys::cublasSetStream_v2(self.blas.0, stream as _) };
        }
        let res = f();
        self.active_stream.store(prev, std::sync::atomic::Ordering::Relaxed);
        if prev != stream {
            let _ = unsafe { cudarc::cublas::sys::cublasSetStream_v2(self.blas.0, prev as _) };
        }
        res
    }

    /// CUDA-Graph-capturable fork: run `f` on `side_stream` starting after current main-stream work,
    /// then restore `active_stream` back to `main_stream` (caller must later call `join_side()`!).
    pub fn run_on_side<F: FnOnce() -> Result<()>>(&self, f: F) -> Result<()> {
        let main_st = self.stream();
        let r0 = unsafe { sys::cuEventRecord(self.ev_graph_fork, main_st) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "nemochonk cuEventRecord fork: {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(self.side_stream, self.ev_graph_fork, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "nemochonk cuStreamWaitEvent fork: {r1:?}");
        self.active_stream.store(self.side_stream, std::sync::atomic::Ordering::Relaxed);
        let res = f();
        self.active_stream.store(main_st, std::sync::atomic::Ordering::Relaxed);
        res
    }

    /// CUDA-Graph-capturable join: make `main_stream` wait for `side_stream`'s sibling branch.
    pub fn join_side(&self) -> Result<()> {
        let main_st = self.stream();
        self.active_stream.store(main_st, std::sync::atomic::Ordering::Relaxed);
        let r0 = unsafe { sys::cuEventRecord(self.ev_graph_join, self.side_stream) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "nemochonk cuEventRecord join: {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(main_st, self.ev_graph_join, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "nemochonk cuStreamWaitEvent join: {r1:?}");
        Ok(())
    }

    #[inline]
    pub fn on_side_stream(&self) -> bool {
        self.cur_stream() == self.side_stream
    }

    #[inline]
    pub fn sync(&self) -> Result<()> {
        crate::host_wait::stream_wait(self.stream())
            .map_err(|e| anyhow!("gpu_nemochonk stream_wait: {e:?}"))
    }

    #[inline]
    pub fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        self.ptx.launch_on(self.cur_stream(), name, grid, block, smem, args)
    }

    pub fn launch_struct<T>(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        val: &mut T,
    ) -> Result<()> {
        let f = self.ptx.func(name)?;
        self.ptx.bind_ctx()?;
        let st = self.cur_stream();
        let mut ptrs: [*mut c_void; 1] = [val as *mut T as *mut c_void];
        if self.ptx.pdl_enabled() {
            let mut attr = sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue {
                    programmaticStreamSerializationAllowed: 1,
                },
            };
            let mut cfg = sys::CUlaunchConfig {
                gridDimX: grid.0,
                gridDimY: grid.1,
                gridDimZ: grid.2,
                blockDimX: block.0,
                blockDimY: block.1,
                blockDimZ: block.2,
                sharedMemBytes: smem,
                hStream: st,
                attrs: &mut attr,
                numAttrs: 1,
            };
            let r = unsafe {
                sys::cuLaunchKernelEx(&mut cfg, f, ptrs.as_mut_ptr(), std::ptr::null_mut())
            };
            ensure!(
                r == sys::CUresult::CUDA_SUCCESS,
                "gpu_nemochonk: launch_struct (PDL) {name} grid={grid:?} block={block:?}: {r:?}"
            );
            return Ok(());
        }
        unsafe { result::launch_kernel(f, grid, block, smem, st, &mut ptrs) }
            .map_err(|e| anyhow!("gpu_nemochonk: launch_struct {name}: {e}"))
    }

    pub fn launch_ptr_and_struct<T>(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        mut ptr0: u64,
        val: &mut T,
    ) -> Result<()> {
        let f = self.ptx.func(name)?;
        self.ptx.bind_ctx()?;
        let st = self.cur_stream();
        let mut ptrs: [*mut c_void; 2] = [
            &mut ptr0 as *mut u64 as *mut c_void,
            val as *mut T as *mut c_void,
        ];
        if self.ptx.pdl_enabled() {
            let mut attr = sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue {
                    programmaticStreamSerializationAllowed: 1,
                },
            };
            let mut cfg = sys::CUlaunchConfig {
                gridDimX: grid.0,
                gridDimY: grid.1,
                gridDimZ: grid.2,
                blockDimX: block.0,
                blockDimY: block.1,
                blockDimZ: block.2,
                sharedMemBytes: smem,
                hStream: st,
                attrs: &mut attr,
                numAttrs: 1,
            };
            let r = unsafe {
                sys::cuLaunchKernelEx(&mut cfg, f, ptrs.as_mut_ptr(), std::ptr::null_mut())
            };
            ensure!(
                r == sys::CUresult::CUDA_SUCCESS,
                "gpu_nemochonk: launch_ptr_and_struct (PDL) {name}: {r:?}"
            );
            return Ok(());
        }
        unsafe { result::launch_kernel(f, grid, block, smem, st, &mut ptrs) }
            .map_err(|e| anyhow!("gpu_nemochonk: launch_ptr_and_struct {name}: {e}"))
    }

    /// BF16 Tensor Core GEMM via cuBLAS (`Y[rows, n_out] = X[rows, k] @ W[n_out, k]^T`).
    #[allow(clippy::too_many_arguments)]
    pub fn cublas_bf16_gemm(
        &self,
        x_bf16: u64,
        w_bf16: u64,
        y_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
        lda_x: usize,
        ldc: usize,
        out_f32: bool,
    ) -> Result<()> {
        self.cublas_bf16_gemm_on(
            self.blas.0,
            self.ptx.stream.get(),
            x_bf16,
            w_bf16,
            y_ptr,
            rows,
            n_out,
            k_dim,
            lda_x,
            ldc,
            out_f32,
        )
    }

    /// BF16 Tensor Core GEMM on an explicit `(cublasHandle_t, CUstream)` pair (`ST-VIS-009` isolated stream).
    #[allow(clippy::too_many_arguments)]
    pub fn cublas_bf16_gemm_on(
        &self,
        blas_h: cudarc::cublas::sys::cublasHandle_t,
        stream: sys::CUstream,
        x_bf16: u64,
        w_bf16: u64,
        y_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
        lda_x: usize,
        ldc: usize,
        out_f32: bool,
    ) -> Result<()> {
        use cudarc::cublas::sys::{
            cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cublasStatus_t,
            cudaDataType_t,
        };
        self.ptx.bind_ctx()?;
        let (alpha, beta) = (1.0f32, 0.0f32);
        let c_ty = if out_f32 {
            cudaDataType_t::CUDA_R_32F
        } else {
            cudaDataType_t::CUDA_R_16BF
        };
        if crate::numerics::numerics_bitwise() {
            use cudarc::cublaslt::sys as ltsys;
            let c_lt = if out_f32 { ltsys::cudaDataType_t::CUDA_R_32F } else { ltsys::cudaDataType_t::CUDA_R_16BF };
            return crate::numerics::cublaslt_gemm_canonical(
                stream,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                1.0,
                w_bf16,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                k_dim as i64,
                0,
                x_bf16,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                lda_x as i64,
                0,
                beta,
                y_ptr,
                c_lt,
                ldc as i64,
                0,
                1,
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            );
        }
        let r = unsafe {
            cudarc::cublas::sys::cublasGemmEx(
                blas_h,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                &alpha as *const f32 as *const _,
                w_bf16 as *const _,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                x_bf16 as *const _,
                cudaDataType_t::CUDA_R_16BF,
                lda_x as i32,
                &beta as *const f32 as *const _,
                y_ptr as *mut _,
                c_ty,
                ldc as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(
            r == cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "gpu_nemochonk cublasGemmEx ({rows}x{n_out}x{k_dim}, out_f32={out_f32}): {r:?}"
        );
        Ok(())
    }

    /// Unified dense linear projection (`Y[m, n] = X[m, k] @ W[n, k]^T`), automatically
    /// selecting `BM=8/16/32` + dynamic cross-CTA Split-K (`m <= 32`), inline `bf12` TC, or
    /// strip-mined unpack + cuBLAS BF16 TC (`m > 32`).
    #[allow(clippy::too_many_arguments)]
    pub fn dense_gemm(
        &self,
        w: &NemoChonkDenseDev,
        x_bf16: u64,
        y_bf16: u64,
        m: usize,
        k_stride: usize,
    ) -> Result<()> {
        if m == 0 || w.n_out() == 0 {
            return Ok(());
        }
        let arm = if m <= 32 {
            dispatch_assert::ARM_MMA
        } else {
            dispatch_assert::ARM_PREFILL
        };
        dispatch_assert::record(dispatch_assert::FMT_BF16, m, arm, NC_MAX_VERIFY, "nemochonk::dense_gemm");
        self.dense_gemm_impl(w, x_bf16, y_bf16, m, k_stride, DenseOutMode::Bf16)
    }

    /// Dense projection with fused `clamped_relu2` epilogue (`m <= 32` single-launch or Split-K fused,
    /// `m > 32` uses inline `bf12` TC fused or cuBLAS TC + `clamped_relu2_bf16`).
    #[allow(clippy::too_many_arguments)]
    pub fn dense_gemm_relu2(
        &self,
        w: &NemoChonkDenseDev,
        x_bf16: u64,
        y_bf16: u64,
        m: usize,
        k_stride: usize,
        clamp_c: f32,
    ) -> Result<()> {
        if m == 0 || w.n_out() == 0 {
            return Ok(());
        }
        let arm = if m <= 32 {
            dispatch_assert::ARM_MMA
        } else {
            dispatch_assert::ARM_PREFILL
        };
        dispatch_assert::record(dispatch_assert::FMT_BF16, m, arm, NC_MAX_VERIFY, "nemochonk::dense_gemm");
        self.dense_gemm_impl(w, x_bf16, y_bf16, m, k_stride, DenseOutMode::Relu2(clamp_c))
    }

    /// Direct FP32-output dense GEMM (`Y_f32[m, N] = X[m, K] @ W[N, K]^T`, arbitrary `k_stride`),
    /// supporting `add_inplace` (`Y_f32 += ...`, used to fold `up_proj + shared_w2` on `TP > 1`!).
    #[allow(clippy::too_many_arguments)]
    pub fn dense_gemm_f32(
        &self,
        w: &NemoChonkDenseDev,
        x_bf16: u64,
        y_f32: u64,
        m: usize,
        k_stride: usize,
        add_inplace: bool,
    ) -> Result<()> {
        if m == 0 || w.n_out() == 0 {
            return Ok(());
        }
        let arm = if m <= 32 {
            dispatch_assert::ARM_MMA
        } else {
            dispatch_assert::ARM_PREFILL
        };
        dispatch_assert::record(dispatch_assert::FMT_BF16, m, arm, NC_MAX_VERIFY, "nemochonk::dense_gemm");
        let mode = if add_inplace {
            DenseOutMode::F32Add
        } else {
            DenseOutMode::F32
        };
        self.dense_gemm_impl(w, x_bf16, y_f32, m, k_stride, mode)
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_gemm_impl(
        &self,
        w: &NemoChonkDenseDev,
        x_bf16: u64,
        y_ptr: u64,
        m: usize,
        k_stride: usize,
        mode: DenseOutMode,
    ) -> Result<()> {
        match w {
            NemoChonkDenseDev::Bf12 { buf, esc_off, esc_kv, e_base, ntiles, k, n_valid } => {
                self.dense_b32_impl(
                    B32Spec::Bf12 { buf: buf.device_ptr_u64(), esc_off: dp(esc_off), esc_kv: dp(esc_kv), e_base: *e_base },
                    *ntiles, *k, *n_valid, x_bf16, y_ptr, m, k_stride, mode,
                )
            }
            NemoChonkDenseDev::Bf16B32 { buf, ntiles, k, n_valid } => {
                self.dense_b32_impl(
                    B32Spec::Bf16B32 { buf: buf.device_ptr_u64() },
                    *ntiles, *k, *n_valid, x_bf16, y_ptr, m, k_stride, mode,
                )
            }
            NemoChonkDenseDev::Mxfp8 { buf, ntiles, k, n_valid, lt_cache } => {
                self.dense_b32_impl(
                    B32Spec::Mxfp8 {
                        buf: buf.device_ptr_u64(),
                        lt_w: lt_cache.as_ref().map(|c| (dp(&c.q), dp(&c.sf))),
                    },
                    *ntiles, *k, *n_valid, x_bf16, y_ptr, m, k_stride, mode,
                )
            }
            NemoChonkDenseDev::Nvfp4 { buf, gs_row, ntiles, k, n_valid, wht16, tensor_gs, lt_cache } => {
                self.dense_b32_impl(
                    B32Spec::Nvfp4 {
                        buf: buf.device_ptr_u64(),
                        gs_row: dp(gs_row),
                        wht16: *wht16,
                        tensor_gs: *tensor_gs,
                        lt_w: lt_cache.as_ref().map(|c| (dp(&c.q), dp(&c.sf))),
                    },
                    *ntiles, *k, *n_valid, x_bf16, y_ptr, m, k_stride, mode,
                )
            }
            NemoChonkDenseDev::Bf16 { buf, k, n_valid } => {
                let n = *n_valid;
                let k = *k;
                if let DenseOutMode::Relu2(clamp_c) = mode {
                    self.dense_bf16_impl(buf.device_ptr_u64(), k, n, x_bf16, y_ptr, m, k_stride, DenseOutMode::Bf16)?;
                    return self.clamped_relu2_bf16(y_ptr, y_ptr, m * n, clamp_c);
                }
                self.dense_bf16_impl(buf.device_ptr_u64(), k, n, x_bf16, y_ptr, m, k_stride, mode)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_bf16_impl(
        &self,
        w_ptr: u64,
        k: usize,
        n: usize,
        x_bf16: u64,
        y_ptr: u64,
        m: usize,
        k_stride: usize,
        mode: DenseOutMode,
    ) -> Result<()> {
        let out_f32 = mode.out_f32();
        let add_i32 = i32::from(matches!(mode, DenseOutMode::F32Add));
        let sms = crate::gpu::device_sm_count().max(1);
        if k_stride == k && m <= 16 && n < (sms * 2) {
            let max_k_sp = (k / 256).max(1);
            let max_p_sp = (SPLITK_PART_FLOATS / (m * n).max(1)).max(1);
            // Keep Split-K count invariant across batch width `m` (`src/gpu/gemm_policy.rs`) so
            // m=1 draft, m=2..8 verify, and batched lanes share identical FP32 reduction order.
            let splits = (sms * 2).div_ceil(n.max(1)).min(max_k_sp).min(max_p_sp).min(16).max(1);
            let (y_bf16_arg, y_f32_arg) = if out_f32 { (0u64, y_ptr) } else { (y_ptr, 0u64) };
            let part_ptr = self.splitk_part_ptr();
            if splits > 1 && m * n <= 65536 && !crate::numerics::numerics_bitwise() {
                let done_ptr = self.splitk_done_ptr();
                return self.launch(
                    "nemochonk_bf16_gemv_splitk_f13",
                    (n as u32, m as u32, splits as u32),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(x_bf16)
                        .v(w_ptr)
                        .v(y_bf16_arg)
                        .v(y_f32_arg)
                        .v(part_ptr)
                        .v(done_ptr)
                        .v(m as i32)
                        .v(k as i32)
                        .v(n as i32)
                        .v(add_i32),
                );
            }
            self.launch(
                "nemochonk_bf16_gemv_splitk",
                (n as u32, m as u32, splits as u32),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(x_bf16)
                    .v(w_ptr)
                    .v(y_bf16_arg)
                    .v(y_f32_arg)
                    .v(part_ptr)
                    .v(m as i32)
                    .v(k as i32)
                    .v(n as i32)
                    .v(add_i32),
            )?;
            if splits > 1 {
                self.launch(
                    "nemochonk_bf16_splitk_combine",
                    (n.div_ceil(128) as u32, m as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(part_ptr)
                        .v(y_bf16_arg)
                        .v(y_f32_arg)
                        .v(m as i32)
                        .v(n as i32)
                        .v(splits as i32)
                        .v(add_i32),
                )?;
            }
            return Ok(());
        }
        if !out_f32 && m <= 4 && k_stride == k {
            return self.launch(
                "nemochonk_bf16_gemm",
                (n.div_ceil(8) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(x_bf16)
                    .v(w_ptr)
                    .v(y_ptr)
                    .v(0u64)
                    .v(m as i32)
                    .v(k as i32)
                    .v(n as i32),
            );
        }
        if (5..=16).contains(&m) && (k & 15) == 0 && (k_stride & 7) == 0 && n >= sms * 2 {
            return self.launch(
                "nemochonk_bf16_gemm_m16_tc",
                (n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(x_bf16)
                    .v(w_ptr)
                    .v(y_ptr)
                    .v(m as i32)
                    .v(k as i32)
                    .v(n as i32)
                    .v(k_stride as i32)
                    .v(i32::from(out_f32))
                    .v(add_i32),
            );
        }
        self.cublas_bf16_gemm_beta(x_bf16, w_ptr, y_ptr, m, n, k, k_stride, n, out_f32, mode.beta())
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_b32_impl(
        &self,
        spec: B32Spec,
        ntiles: usize,
        k: usize,
        n: usize,
        x_bf16: u64,
        y_ptr: u64,
        m: usize,
        k_stride: usize,
        mode: DenseOutMode,
    ) -> Result<()> {
        if m <= 32 {
            let bm_rows = if m <= 8 { 8 } else if m <= 16 { 16 } else { 32 };
            let single_ctas = if bm_rows == 32 {
                ntiles.div_ceil(2)
            } else if m <= 8 {
                ntiles
            } else {
                let (_, ks) = spec.m16_name_ks(m, ntiles, mode);
                ntiles.div_ceil(8 / ks)
            };
            let sms = crate::gpu::device_sm_count().max(1);
            let g_cnt = k / 32;
            let splits = if g_cnt >= 16 && single_ctas < sms * 2 {
                let max_by_g = (g_cnt / 8).max(1);
                let max_by_part = (SPLITK_PART_FLOATS / (ntiles * bm_rows * 16).max(1)).max(1);
                (sms * 3).div_ceil(ntiles.max(1)).min(max_by_g).min(max_by_part).min(16).max(1)
            } else {
                1
            };

            if splits > 1 {
                let part_ptr = self.splitk_part_ptr();
                if ntiles <= 65536 && !crate::numerics::numerics_bitwise() {
                    let done_ptr = self.splitk_done_ptr();
                    let out_mode_i32 = match mode {
                        DenseOutMode::Bf16 => 0i32,
                        DenseOutMode::F32 => 1i32,
                        DenseOutMode::Relu2(_) => 2i32,
                        DenseOutMode::F32Add => 3i32,
                    };
                    let mut ka_f13 = KArgs::new();
                    spec.push_weight_args(&mut ka_f13, false);
                    ka_f13
                        .v(x_bf16)
                        .v(part_ptr)
                        .v(y_ptr)
                        .v(spec.gs_ptr())
                        .v(done_ptr)
                        .v(m as i32)
                        .v(k as i32)
                        .v(n as i32)
                        .v(k_stride as i32)
                        .v(out_mode_i32)
                        .v(mode.clamp_c());
                    return self.launch(
                        spec.f13_splitk_name(bm_rows),
                        (ntiles as u32, 1, splits as u32),
                        (256, 1, 1),
                        0,
                        &mut ka_f13,
                    );
                }
                let sk_name = spec.splitk_name(bm_rows);
                let mut ka_sk = KArgs::new();
                spec.push_gemm_args(&mut ka_sk, false, x_bf16, part_ptr, m, k, n, k_stride);
                self.launch(
                    sk_name,
                    (ntiles as u32, 1, splits as u32),
                    (256, 1, 1),
                    0,
                    &mut ka_sk,
                )?;
                let comb_name = match mode {
                    DenseOutMode::Bf16 => "nemochonk_dense_splitk_combine_bf16",
                    DenseOutMode::F32 => "nemochonk_dense_splitk_combine_f32",
                    DenseOutMode::Relu2(_) => "nemochonk_dense_splitk_combine_relu2",
                    DenseOutMode::F32Add => "nemochonk_dense_splitk_combine_f32_add",
                };
                let mut ka = KArgs::new();
                ka.v(part_ptr)
                    .v(y_ptr)
                    .v(spec.gs_ptr())
                    .v(m as i32)
                    .v(n as i32)
                    .v(ntiles as i32)
                    .v(splits as i32)
                    .v(bm_rows as i32);
                if let DenseOutMode::Relu2(c) = mode {
                    ka.v(c);
                }
                return self.launch(comb_name, (ntiles as u32, 1, 1), (256, 1, 1), 0, &mut ka);
            }

            if bm_rows == 32 {
                let kname = spec.m32_name(mode);
                let mut ka = KArgs::new();
                spec.push_gemm_args(&mut ka, true, x_bf16, y_ptr, m, k, n, k_stride);
                ka.v(mode.clamp_c());
                return self.launch(
                    kname,
                    (ntiles.div_ceil(2) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut ka,
                );
            }

            let (kname, ks) = spec.m16_name_ks(m, ntiles, mode);
            let gx = ntiles.div_ceil(8 / ks) as u32;
            let gy = m.div_ceil(16) as u32;
            let mut ka = KArgs::new();
            spec.push_gemm_args(&mut ka, true, x_bf16, y_ptr, m, k, n, k_stride);
            if let DenseOutMode::Relu2(c) = mode {
                ka.v(c);
            }
            return self.launch(kname, (gx, gy, 1), (256, 1, 1), 0, &mut ka);
        }

        // Wide prefill (`m > 32`): inline `bf12` TC across `33..=64` (`BM=64`, `ST-GEMM-026`)
        // and `65..=512` (`BM=128`), else strip + cuBLAS.
        if let B32Spec::Bf12 { buf, esc_off, esc_kv, e_base } = spec {
            if (x_bf16 & 15) == 0
                && (y_ptr & 3) == 0
                && (k_stride & 7) == 0
                && (k & 31) == 0
                && !crate::numerics::numerics_bitwise()
            {
                if (33..=64).contains(&m) {
                    return self.launch_bf12_prefill_tc_m64(
                        buf, esc_off, esc_kv, e_base, ntiles, x_bf16, y_ptr, m, k, n, k_stride, mode,
                    );
                }
                if (65..=512).contains(&m) {
                    return self.launch_bf12_prefill_tc(
                        buf, esc_off, esc_kv, e_base, ntiles, x_bf16, y_ptr, m, k, n, k_stride, mode,
                    );
                }
            }
        }

        // Native Blackwell CUDA 13 `cuBLASLt` quantized prefill (`W8A8 MXFP8` 178 TF/s &
        // `W4A4 WHT16-NVFP4` 322 TF/s) for `m >= 33` when `--prefill-dtype quant` / `balanced`!
        if m >= 33
            && Self::global_prefill_quant()
            && !crate::numerics::numerics_bitwise()
            && crate::cublaslt_quant::is_available()
            && (k & 31) == 0
            && (n & 15) == 0
            && (x_bf16 & 15) == 0
            && (k_stride & 7) == 0
        {
            static LT_ERR_LOGGED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            match spec {
                B32Spec::Mxfp8 { buf, lt_w } => {
                    match self.dense_mxfp8_cublaslt_prefill(
                        buf, lt_w, k, n, x_bf16, y_ptr, m, k_stride, mode, None,
                    ) {
                        Ok(()) => return Ok(()),
                        Err(e) => {
                            if !LT_ERR_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                                crate::boot_report::warn(&format!(
                                    "nemochonk cublaslt MXFP8 fallback (m={m}, n={n}, k={k}, mode={mode:?}): {e:#}"
                                ));
                            }
                        }
                    }
                }
                B32Spec::Nvfp4 {
                    buf,
                    wht16: true,
                    tensor_gs,
                    lt_w,
                    ..
                } if tensor_gs > 0.0 => {
                    match self.dense_nvfp4_cublaslt_prefill(
                        buf, lt_w, tensor_gs, true, k, n, x_bf16, y_ptr, m, k_stride, mode,
                    ) {
                        Ok(()) => return Ok(()),
                        Err(e) => {
                            if !LT_ERR_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                                crate::boot_report::warn(&format!(
                                    "nemochonk cublaslt NVFP4 fallback (m={m}, n={n}, k={k}, mode={mode:?}): {e:#}"
                                ));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let max_strip_rows = ((STRIP_BF16_ELEMS / k) & !15usize).max(16);
        let g_cnt = k / 32;
        let out_f32 = mode.out_f32();
        let elem_bytes = if out_f32 { 4 } else { 2 };
        let mut r0 = 0usize;
        while r0 < n {
            let rn = (n - r0).min(max_strip_rows);
            let rt = rn.div_ceil(16);
            let mut ka_u = KArgs::new();
            spec.push_unpack_args(&mut ka_u, dp(&self.strip_bf16), (r0 / 16) as i32, rn as i32, k as i32);
            self.launch(
                spec.unpack_name(),
                (rt as u32, g_cnt.div_ceil(8) as u32, 1),
                (256, 1, 1),
                0,
                &mut ka_u,
            )?;
            self.cublas_bf16_gemm_beta(
                x_bf16,
                dp(&self.strip_bf16),
                y_ptr + (r0 * elem_bytes) as u64,
                m,
                rn,
                k,
                k_stride,
                n,
                out_f32,
                mode.beta(),
            )?;
            r0 += rn;
        }
        if let DenseOutMode::Relu2(clamp_c) = mode {
            self.clamped_relu2_bf16(y_ptr, y_ptr, m * n, clamp_c)?;
        }
        Ok(())
    }

    /// One-time boot GPU pre-pack of an MXFP8 B32 matrix into row-major E4M3 + `128x4` UE8M0 scales.
    pub fn prepack_mxfp8_lt(
        &self,
        w_buf: u64,
        k: usize,
        n: usize,
    ) -> Result<(CudaSlice<u8>, CudaSlice<u8>)> {
        use crate::cublaslt_quant::{swizzled_sf_bytes, QuantGemmMode};
        let sf_bytes = swizzled_sf_bytes(n, k, QuantGemmMode::Mxfp8);
        let q = unsafe { self.dev.alloc::<u8>(n * k)? };
        let sf = self.dev.alloc_zeros::<u8>(sf_bytes)?;
        let g_cnt = k / 32;
        let rt = n.div_ceil(16);
        self.launch(
            "nemochonk_mxfp8_b32_to_lt_strip",
            (rt as u32, g_cnt.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(w_buf)
                .v(dp(&q))
                .v(dp(&sf))
                .v(0i32)
                .v(n as i32)
                .v(k as i32),
        )?;
        Ok((q, sf))
    }

    /// One-time boot GPU pre-pack of a WHT16-NVFP4 B32 matrix into E2M1 + `128x4` UE4M3 scales.
    pub fn prepack_nvfp4_lt(
        &self,
        w_buf: u64,
        k: usize,
        n: usize,
    ) -> Result<(CudaSlice<u8>, CudaSlice<u8>)> {
        use crate::cublaslt_quant::{swizzled_sf_bytes, QuantGemmMode};
        let sf_bytes = swizzled_sf_bytes(n, k, QuantGemmMode::Nvfp4);
        let q = unsafe { self.dev.alloc::<u8>(n * (k / 2))? };
        let sf = self.dev.alloc_zeros::<u8>(sf_bytes)?;
        let g_cnt = k / 32;
        let rt = n.div_ceil(16);
        self.launch(
            "nemochonk_nvfp4_b32_to_lt_strip",
            (rt as u32, g_cnt.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(w_buf)
                .v(dp(&q))
                .v(dp(&sf))
                .v(0i32)
                .v(n as i32)
                .v(k as i32),
        )?;
        Ok((q, sf))
    }

    /// Fused `clamped_relu2` + `W8A8 MXFP8` `cuBLASLt` prefill (`w2` directly after linear `w1`),
    /// skipping the separate `clamped_relu2_bf16` read+write pass on `ffn_h` (`0-ULP` exact!).
    #[allow(clippy::too_many_arguments)]
    pub fn dense_mxfp8_cublaslt_after_relu2(
        &self,
        w: &NemoChonkDenseDev,
        x_linear_bf16: u64,
        y_ptr: u64,
        m: usize,
        k_stride: usize,
        clamp_c: f32,
        out_f32: bool,
        add_inplace: bool,
    ) -> Result<()> {
        let NemoChonkDenseDev::Mxfp8 { buf, k, n_valid, lt_cache, .. } = w else {
            anyhow::bail!("dense_mxfp8_cublaslt_after_relu2 requires Mxfp8 weight");
        };
        let mode = if out_f32 {
            if add_inplace { DenseOutMode::F32Add } else { DenseOutMode::F32 }
        } else {
            DenseOutMode::Bf16
        };
        let lt_w = lt_cache.as_ref().map(|c| (dp(&c.q), dp(&c.sf)));
        self.dense_mxfp8_cublaslt_prefill(
            buf.device_ptr_u64(),
            lt_w,
            *k,
            *n_valid,
            x_linear_bf16,
            y_ptr,
            m,
            k_stride,
            mode,
            Some(clamp_c),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_mxfp8_cublaslt_prefill(
        &self,
        w_buf: u64,
        lt_w: Option<(u64, u64)>,
        k: usize,
        n: usize,
        x_bf16: u64,
        y_ptr: u64,
        m: usize,
        k_stride: usize,
        mode: DenseOutMode,
        relu2_clamp: Option<f32>,
    ) -> Result<()> {
        use crate::cublaslt_quant::{quant_matmul_ex, swizzled_sf_bytes, QuantGemmMode};
        let scratch_base = dp(&self.strip_bf16);
        let scratch_bytes = STRIP_BF16_ELEMS * 2;
        let align256 = |x: usize| (x + 255) & !255usize;

        let x_q_bytes = align256(m * k);
        let x_sf_raw = swizzled_sf_bytes(m, k, QuantGemmMode::Mxfp8);
        let x_sf_bytes = align256(x_sf_raw);
        let x_tot = x_q_bytes + x_sf_bytes;
        ensure!(
            if lt_w.is_some() { x_tot <= scratch_bytes } else { x_tot + 4096 < scratch_bytes },
            "mxfp8 lt x exceeds scratch"
        );

        let x_q_ptr = scratch_base;
        let x_sf_ptr = scratch_base + x_q_bytes as u64;
        if (m & 127) != 0 || ((k / 32) & 3) != 0 {
            self.ptx.memset_zero_async(x_sf_ptr, x_sf_raw)?;
        }
        let g_cnt = k / 32;
        if let Some(clamp_c) = relu2_clamp {
            self.launch(
                "nemochonk_clamped_relu2_to_mxfp8_lt",
                (g_cnt.div_ceil(64) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(x_bf16)
                    .v(x_q_ptr)
                    .v(x_sf_ptr)
                    .v(m as i32)
                    .v(k as i32)
                    .v(k_stride as i32)
                    .v(clamp_c),
            )?;
        } else {
            self.launch(
                "nemochonk_bf16_to_mxfp8_lt",
                (g_cnt.div_ceil(64) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(x_bf16)
                    .v(x_q_ptr)
                    .v(x_sf_ptr)
                    .v(m as i32)
                    .v(k as i32)
                    .v(k_stride as i32),
            )?;
        }

        let out_f32 = mode.out_f32();
        if let Some((wq_ptr, wsf_ptr)) = lt_w {
            quant_matmul_ex(
                &self.dev,
                self.cur_stream(),
                QuantGemmMode::Mxfp8,
                m,
                n,
                k,
                n,
                wq_ptr,
                wsf_ptr,
                x_q_ptr,
                x_sf_ptr,
                y_ptr,
                out_f32,
                None,
                1.0,
                mode.beta(),
            )?;
            if let DenseOutMode::Relu2(clamp_c) = mode {
                self.clamped_relu2_bf16(y_ptr, y_ptr, m * n, clamp_c)?;
            }
            return Ok(());
        }

        let rem_bytes = scratch_bytes - x_tot;
        let bytes_per_row_est = k + (k / 32).div_ceil(4) * 4 + 4;
        let max_strip = ((rem_bytes / bytes_per_row_est.max(1)) & !127usize).max(128);
        let elem_bytes = if out_f32 { 4 } else { 2 };
        let w_q_base = scratch_base + x_tot as u64;

        let mut r0 = 0usize;
        while r0 < n {
            let rn = (n - r0).min(max_strip);
            let w_q_bytes = align256(rn * k);
            let w_sf_raw = swizzled_sf_bytes(rn, k, QuantGemmMode::Mxfp8);
            ensure!(x_tot + w_q_bytes + w_sf_raw <= scratch_bytes, "mxfp8 lt w strip overflow");
            let w_sf_ptr = w_q_base + w_q_bytes as u64;
            if (rn & 127) != 0 || (g_cnt & 3) != 0 {
                self.ptx.memset_zero_async(w_sf_ptr, w_sf_raw)?;
            }
            let rt = rn.div_ceil(16);
            self.launch(
                "nemochonk_mxfp8_b32_to_lt_strip",
                (rt as u32, g_cnt.div_ceil(8) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(w_buf)
                    .v(w_q_base)
                    .v(w_sf_ptr)
                    .v((r0 / 16) as i32)
                    .v(rn as i32)
                    .v(k as i32),
            )?;
            quant_matmul_ex(
                &self.dev,
                self.cur_stream(),
                QuantGemmMode::Mxfp8,
                m,
                rn,
                k,
                n,
                w_q_base,
                w_sf_ptr,
                x_q_ptr,
                x_sf_ptr,
                y_ptr + (r0 * elem_bytes) as u64,
                out_f32,
                None,
                1.0,
                mode.beta(),
            )?;
            r0 += rn;
        }
        if let DenseOutMode::Relu2(clamp_c) = mode {
            self.clamped_relu2_bf16(y_ptr, y_ptr, m * n, clamp_c)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_nvfp4_cublaslt_prefill(
        &self,
        w_buf: u64,
        lt_w: Option<(u64, u64)>,
        tensor_gs_w: f32,
        wht16: bool,
        k: usize,
        n: usize,
        x_bf16: u64,
        y_ptr: u64,
        m: usize,
        k_stride: usize,
        mode: DenseOutMode,
    ) -> Result<()> {
        use crate::cublaslt_quant::{quant_matmul_ex, swizzled_sf_bytes, QuantGemmMode};
        let scratch_base = dp(&self.strip_bf16);
        let scratch_bytes = STRIP_BF16_ELEMS * 2;
        let align256 = |x: usize| (x + 255) & !255usize;

        let x_q_bytes = align256(m * (k / 2));
        let x_sf_raw = swizzled_sf_bytes(m, k, QuantGemmMode::Nvfp4);
        let x_sf_bytes = align256(x_sf_raw);
        let x_tot = x_q_bytes + x_sf_bytes;
        ensure!(
            if lt_w.is_some() { x_tot <= scratch_bytes } else { x_tot + 4096 < scratch_bytes },
            "nvfp4 lt x exceeds scratch"
        );

        let x_q_ptr = scratch_base;
        let x_sf_ptr = scratch_base + x_q_bytes as u64;
        if (m & 127) != 0 || ((k / 16) & 3) != 0 {
            self.ptx.memset_zero_async(x_sf_ptr, x_sf_raw)?;
        }
        let ab_ptr = dp(&self.lt_ab_dev);
        self.ptx.memset_zero_async(ab_ptr + 8, 4)?;
        let nkb = k / 16;
        let amax_ctas = (m * nkb).div_ceil(128).clamp(1, 48) as u32;
        self.launch(
            "nemochonk_bf16_to_nvfp4_lt_amax",
            (amax_ctas, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(x_bf16)
                .v(ab_ptr)
                .v(m as i32)
                .v(k as i32)
                .v(k_stride as i32)
                .v(i32::from(wht16)),
        )?;
        self.launch(
            "nemochonk_bf16_to_nvfp4_lt_quant",
            (nkb.div_ceil(128) as u32, m as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(x_bf16)
                .v(x_q_ptr)
                .v(x_sf_ptr)
                .v(ab_ptr)
                .v(tensor_gs_w)
                .v(mode.beta())
                .v(m as i32)
                .v(k as i32)
                .v(k_stride as i32)
                .v(i32::from(wht16)),
        )?;

        let out_f32 = mode.out_f32();
        if let Some((wq_ptr, wsf_ptr)) = lt_w {
            quant_matmul_ex(
                &self.dev,
                self.cur_stream(),
                QuantGemmMode::Nvfp4,
                m,
                n,
                k,
                n,
                wq_ptr,
                wsf_ptr,
                x_q_ptr,
                x_sf_ptr,
                y_ptr,
                out_f32,
                Some(ab_ptr),
                1.0,
                mode.beta(),
            )?;
            if let DenseOutMode::Relu2(clamp_c) = mode {
                self.clamped_relu2_bf16(y_ptr, y_ptr, m * n, clamp_c)?;
            }
            return Ok(());
        }

        let rem_bytes = scratch_bytes - x_tot;
        let bytes_per_row_est = (k / 2) + nkb.div_ceil(4) * 4 + 8;
        let max_strip = ((rem_bytes / bytes_per_row_est.max(1)) & !127usize).max(128);
        let elem_bytes = if out_f32 { 4 } else { 2 };
        let w_q_base = scratch_base + x_tot as u64;
        let g_cnt = k / 32;

        let mut r0 = 0usize;
        while r0 < n {
            let rn = (n - r0).min(max_strip);
            let w_q_bytes = align256(rn * (k / 2));
            let w_sf_raw = swizzled_sf_bytes(rn, k, QuantGemmMode::Nvfp4);
            ensure!(x_tot + w_q_bytes + w_sf_raw <= scratch_bytes, "nvfp4 lt w strip overflow");
            let w_sf_ptr = w_q_base + w_q_bytes as u64;
            if (rn & 127) != 0 || (nkb & 3) != 0 {
                self.ptx.memset_zero_async(w_sf_ptr, w_sf_raw)?;
            }
            let rt = rn.div_ceil(16);
            self.launch(
                "nemochonk_nvfp4_b32_to_lt_strip",
                (rt as u32, g_cnt.div_ceil(8) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(w_buf)
                    .v(w_q_base)
                    .v(w_sf_ptr)
                    .v((r0 / 16) as i32)
                    .v(rn as i32)
                    .v(k as i32),
            )?;
            quant_matmul_ex(
                &self.dev,
                self.cur_stream(),
                QuantGemmMode::Nvfp4,
                m,
                rn,
                k,
                n,
                w_q_base,
                w_sf_ptr,
                x_q_ptr,
                x_sf_ptr,
                y_ptr + (r0 * elem_bytes) as u64,
                out_f32,
                Some(ab_ptr),
                1.0,
                mode.beta(),
            )?;
            r0 += rn;
        }
        if let DenseOutMode::Relu2(clamp_c) = mode {
            self.clamped_relu2_bf16(y_ptr, y_ptr, m * n, clamp_c)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bf12_prefill_tc_m64(
        &self,
        buf: u64,
        esc_off: u64,
        esc_kv: u64,
        e_base: u32,
        ntiles: usize,
        x_bf16: u64,
        y_ptr: u64,
        m: usize,
        k: usize,
        n: usize,
        k_stride: usize,
        mode: DenseOutMode,
    ) -> Result<()> {
        let kname = match mode {
            DenseOutMode::Bf16 => "nemochonk_bf12_prefill_tc_m64_bf16",
            DenseOutMode::F32 => "nemochonk_bf12_prefill_tc_m64_f32",
            DenseOutMode::Relu2(_) => "nemochonk_bf12_prefill_tc_m64_relu2",
            DenseOutMode::F32Add => "nemochonk_bf12_prefill_tc_m64_f32_add",
        };
        self.launch(
            kname,
            (ntiles.div_ceil(4) as u32, m.div_ceil(64) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(buf)
                .v(esc_off)
                .v(esc_kv)
                .v(e_base)
                .v(x_bf16)
                .v(y_ptr)
                .v(m as i32)
                .v(k as i32)
                .v(n as i32)
                .v(k_stride as i32)
                .v(mode.clamp_c()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bf12_prefill_tc(
        &self,
        buf: u64,
        esc_off: u64,
        esc_kv: u64,
        e_base: u32,
        ntiles: usize,
        x_bf16: u64,
        y_ptr: u64,
        m: usize,
        k: usize,
        n: usize,
        k_stride: usize,
        mode: DenseOutMode,
    ) -> Result<()> {
        let kname = match mode {
            DenseOutMode::Bf16 => "nemochonk_bf12_prefill_tc_bf16",
            DenseOutMode::F32 => "nemochonk_bf12_prefill_tc_f32",
            DenseOutMode::Relu2(_) => "nemochonk_bf12_prefill_tc_relu2",
            DenseOutMode::F32Add => "nemochonk_bf12_prefill_tc_f32_add",
        };
        self.launch(
            kname,
            (ntiles.div_ceil(4) as u32, m.div_ceil(128) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(buf)
                .v(esc_off)
                .v(esc_kv)
                .v(e_base)
                .v(x_bf16)
                .v(y_ptr)
                .v(m as i32)
                .v(k as i32)
                .v(n as i32)
                .v(k_stride as i32)
                .v(mode.clamp_c()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn cublas_bf16_gemm_beta(
        &self,
        x_bf16: u64,
        w_bf16: u64,
        y_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
        lda_x: usize,
        ldc: usize,
        out_f32: bool,
        beta: f32,
    ) -> Result<()> {
        use cudarc::cublas::sys::{
            cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cublasStatus_t,
            cudaDataType_t,
        };
        self.ptx.bind_ctx()?;
        let alpha = 1.0f32;
        let c_ty = if out_f32 {
            cudaDataType_t::CUDA_R_32F
        } else {
            cudaDataType_t::CUDA_R_16BF
        };
        if crate::numerics::numerics_bitwise() {
            use cudarc::cublaslt::sys as ltsys;
            let c_lt = if out_f32 { ltsys::cudaDataType_t::CUDA_R_32F } else { ltsys::cudaDataType_t::CUDA_R_16BF };
            return crate::numerics::cublaslt_gemm_canonical(
                self.cur_stream(),
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                1.0,
                w_bf16,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                k_dim as i64,
                0,
                x_bf16,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                lda_x as i64,
                0,
                beta,
                y_ptr,
                c_lt,
                ldc as i64,
                0,
                1,
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            );
        }
        let r = unsafe {
            cudarc::cublas::sys::cublasGemmEx(
                self.blas.0,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                &alpha as *const f32 as *const _,
                w_bf16 as *const _,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                x_bf16 as *const _,
                cudaDataType_t::CUDA_R_16BF,
                lda_x as i32,
                &beta as *const f32 as *const _,
                y_ptr as *mut _,
                c_ty,
                ldc as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(
            r == cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "gpu_nemochonk cublasGemmEx ({rows}x{n_out}x{k_dim}, out_f32={out_f32}, beta={beta}): {r:?}"
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bf12_build_cs_table(
        &self,
        buf: u64,
        esc_off: u64,
        esc_kv: u64,
        e_base: u32,
        cs_norms: u64,
        k: usize,
        n: usize,
        ntiles: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_bf12_build_cs_table",
            (ntiles.max(1) as u32, 16, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(buf)
                .v(esc_off)
                .v(esc_kv)
                .v(e_base)
                .v(cs_norms)
                .v(k as i32)
                .v(n as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bf12_cs_greedy_argmax(
        &self,
        buf: u64,
        esc_off: u64,
        esc_kv: u64,
        e_base: u32,
        cs_norms: u64,
        x_bf16: u64,
        seed_part: u64,
        g_x_seg: u64,
        g_best_u64: u64,
        out_ids: u64,
        out_vals: u64,
        ar_pack_dst: u64,
        m: usize,
        k: usize,
        n: usize,
        ntiles: usize,
        v0_solo: usize,
    ) -> Result<()> {
        let seed_tiles = ntiles.min(128).max(1);
        self.launch(
            "nemochonk_bf12_cs_seed",
            (seed_tiles as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(buf)
                .v(esc_off)
                .v(esc_kv)
                .v(e_base)
                .v(x_bf16)
                .v(seed_part)
                .v(g_x_seg)
                .v(seed_tiles as i32)
                .v(m as i32)
                .v(k as i32)
                .v(n as i32),
        )?;
        self.launch(
            "nemochonk_bf12_cs_seed_reduce",
            (1, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(seed_part)
                .v(g_best_u64)
                .v(seed_tiles as i32)
                .v(m as i32),
        )?;
        if ntiles > seed_tiles {
            self.launch(
                "nemochonk_bf12_cs_prune_argmax",
                ((ntiles - seed_tiles) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(buf)
                    .v(esc_off)
                    .v(esc_kv)
                    .v(e_base)
                    .v(cs_norms)
                    .v(x_bf16)
                    .v(g_x_seg)
                    .v(g_best_u64)
                    .v(seed_tiles as i32)
                    .v(m as i32)
                    .v(k as i32)
                    .v(n as i32),
            )?;
        }
        self.launch(
            "nemochonk_bf12_cs_unpack_argmax",
            (1, 1, 1),
            (32, 1, 1),
            0,
            KArgs::new()
                .v(g_best_u64)
                .v(out_ids)
                .v(out_vals)
                .v(ar_pack_dst)
                .v(m as i32)
                .v(v0_solo as i32),
        )
    }

    /// FP32-output LM head (`unemb_logits_in_fp32: true`): `logits_f32[m, vn] = h[m, D] @ W[vn, D]^T`.
    pub fn lm_head_f32(
        &self,
        w: &NemoChonkDenseDev,
        x_bf16: u64,
        y_f32: u64,
        m: usize,
    ) -> Result<()> {
        self.dense_gemm_f32(w, x_bf16, y_f32, m, w.k_in(), false)
    }

    /// Build GPU-resident `W4Cert` preconditioned NVFP4 shadow + 4-segment residual bounds
    /// directly from active `model.output` (`Bf12`, `Bf16B32`, or `Mxfp8`) + `model.norm` (~7 ms).
    #[allow(clippy::too_many_arguments)]
    pub fn w4cert_build(
        &self,
        w: &NemoChonkDenseDev,
        norm_w: u64,
        w4_out: u64,
        gs_out: u64,
        rho_seg_out: u64,
        inv_d_out: u64,
    ) -> Result<()> {
        match w {
            NemoChonkDenseDev::Bf12 {
                buf, esc_off, esc_kv, e_base, ntiles, k, n_valid,
            } => {
                if *ntiles == 0 {
                    return Ok(());
                }
                self.launch(
                    "nemochonk_w4cert_build_bf12",
                    (*ntiles as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(dp(esc_off))
                        .v(dp(esc_kv))
                        .v(*e_base)
                        .v(norm_w)
                        .v(w4_out)
                        .v(gs_out)
                        .v(rho_seg_out)
                        .v(inv_d_out)
                        .v(*k as i32)
                        .v(*n_valid as i32),
                )
            }
            NemoChonkDenseDev::Bf16B32 { buf, ntiles, k, n_valid } => {
                if *ntiles == 0 {
                    return Ok(());
                }
                self.launch(
                    "nemochonk_w4cert_build_bf16",
                    (*ntiles as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(norm_w)
                        .v(w4_out)
                        .v(gs_out)
                        .v(rho_seg_out)
                        .v(inv_d_out)
                        .v(*k as i32)
                        .v(*n_valid as i32),
                )
            }
            NemoChonkDenseDev::Mxfp8 { buf, ntiles, k, n_valid, .. } => {
                if *ntiles == 0 {
                    return Ok(());
                }
                self.launch(
                    "nemochonk_w4cert_build_mxfp8",
                    (*ntiles as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(norm_w)
                        .v(w4_out)
                        .v(gs_out)
                        .v(rho_seg_out)
                        .v(inv_d_out)
                        .v(*k as i32)
                        .v(*n_valid as i32),
                )
            }
            _ => anyhow::bail!("w4cert_build requires Bf12, Bf16B32, or Mxfp8 output head"),
        }
    }

    /// Build GPU-resident `W6Cert` (`INT6-b32`, 416 B/group, `4.2x` tighter 0-ULP Cauchy-Schwarz bound)
    /// directly from active `model.output` (`Bf12`, `Bf16B32`, or `Mxfp8`) + `model.norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn w6cert_build(
        &self,
        w: &NemoChonkDenseDev,
        norm_w: u64,
        w6_out: u64,
        rho_seg_out: u64,
        inv_d_out: u64,
    ) -> Result<()> {
        match w {
            NemoChonkDenseDev::Bf12 {
                buf, esc_off, esc_kv, e_base, ntiles, k, n_valid,
            } => {
                if *ntiles == 0 {
                    return Ok(());
                }
                self.launch(
                    "nemochonk_w6cert_build_bf12",
                    (*ntiles as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(dp(esc_off))
                        .v(dp(esc_kv))
                        .v(*e_base)
                        .v(norm_w)
                        .v(w6_out)
                        .v(rho_seg_out)
                        .v(inv_d_out)
                        .v(*k as i32)
                        .v(*n_valid as i32),
                )
            }
            NemoChonkDenseDev::Bf16B32 { buf, ntiles, k, n_valid } => {
                if *ntiles == 0 {
                    return Ok(());
                }
                self.launch(
                    "nemochonk_w6cert_build_bf16",
                    (*ntiles as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(norm_w)
                        .v(w6_out)
                        .v(rho_seg_out)
                        .v(inv_d_out)
                        .v(*k as i32)
                        .v(*n_valid as i32),
                )
            }
            NemoChonkDenseDev::Mxfp8 { buf, ntiles, k, n_valid, .. } => {
                if *ntiles == 0 {
                    return Ok(());
                }
                self.launch(
                    "nemochonk_w6cert_build_mxfp8",
                    (*ntiles as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(norm_w)
                        .v(w6_out)
                        .v(rho_seg_out)
                        .v(inv_d_out)
                        .v(*k as i32)
                        .v(*n_valid as i32),
                )
            }
            _ => anyhow::bail!("w6cert_build requires Bf12, Bf16B32, or Mxfp8 output head"),
        }
    }

    /// Preconditioned Certified LM Head (`W6Cert` `0-ULP` in `exact`, `W4Cert` in `balanced`/`max`)
    /// for BOTH `T == 0` AND `T > 0` (`M = 1..=32`, `TP = 1..=8`, zero host sync, CUDA-Graph capturable).
    /// Writes exact raw logits for all surviving tokens and `-1e20f` for provably pruned entries
    /// directly into `logits_f32 [m, vn]`.
    #[allow(clippy::too_many_arguments)]
    pub fn w4cert_lm_head_f32(
        &self,
        w: &NemoChonkDenseDev,
        w4_buf: u64,
        gs_row: u64,
        rho_seg: u64,
        inv_d: u64,
        is_w6: bool,
        rad_scale: f32,
        x_bf16: u64,
        logits_f32: u64,
        x_seg_buf: u64,
        topk_chunk_cands: u64,
        seed_ids: u64,
        seed_vals: u64,
        row_delta: u64,
        row_topk: u64,
        cut_buf: u64,
        surv_ids: u64,
        surv_cnt: u64,
        surv_ovf: u64,
        m: usize,
        v0: usize,
        cap: usize,
        lane_hist_ptrs: u64,
        row_toks: u64,
        row_lanes: u64,
        lane_rep_pen: u64,
        lane_freq_pen: u64,
        lane_pres_pen: u64,
        tree_anc_mask: u64,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let (ntiles, k_dim, vn) = match w {
            NemoChonkDenseDev::Bf12 { ntiles, k, n_valid, .. }
            | NemoChonkDenseDev::Bf16B32 { ntiles, k, n_valid, .. }
            | NemoChonkDenseDev::Mxfp8 { ntiles, k, n_valid, .. } => (*ntiles, *k, *n_valid),
            _ => anyhow::bail!("w4cert_lm_head_f32 requires Bf12, Bf16B32, or Mxfp8 output head"),
        };
        if ntiles == 0 || vn == 0 {
            return Ok(());
        }
        // 1. Preconditioned 4-segment input norms + reset survivor counters
        self.launch(
            "nemochonk_w4cert_x_norm",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(x_bf16)
                .v(inv_d)
                .v(x_seg_buf)
                .v(surv_cnt)
                .v(surv_ovf)
                .v(m as i32)
                .v(k_dim as i32),
        )?;
        // 2. Coarse W6Cert (INT6-b32) or W4Cert (NVFP4) GEMM -> logits_f32 [m, vn] (single weight read up to M=32!)
        if is_w6 {
            let (kname, gx, gy) = if m <= 8 {
                ("nemochonk_w6cert_coarse_m8", ntiles as u32, 1u32)
            } else if m <= 16 {
                ("nemochonk_w6cert_coarse_m16", ntiles.div_ceil(2) as u32, 1u32)
            } else if m <= 32 {
                ("nemochonk_w6cert_coarse_m32", ntiles.div_ceil(2) as u32, 1u32)
            } else {
                ("nemochonk_w6cert_coarse_m16", ntiles.div_ceil(2) as u32, m.div_ceil(16) as u32)
            };
            self.launch(
                kname,
                (gx, gy, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(w4_buf)
                    .v(x_bf16)
                    .v(logits_f32)
                    .v(m as i32)
                    .v(k_dim as i32)
                    .v(vn as i32),
            )?;
        } else {
            let (kname, gx, gy) = if m <= 8 {
                ("nemochonk_w4cert_coarse_m8", ntiles as u32, 1u32)
            } else if m <= 16 {
                ("nemochonk_w4cert_coarse_m16", ntiles.div_ceil(2) as u32, 1u32)
            } else if m <= 32 {
                ("nemochonk_w4cert_coarse_m32", ntiles.div_ceil(2) as u32, 1u32)
            } else {
                ("nemochonk_w4cert_coarse_m16", ntiles.div_ceil(2) as u32, m.div_ceil(16) as u32)
            };
            self.launch(
                kname,
                (gx, gy, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(w4_buf)
                    .v(gs_row)
                    .v(x_bf16)
                    .v(logits_f32)
                    .v(m as i32)
                    .v(k_dim as i32)
                    .v(vn as i32),
            )?;
        }
        // 3. Seed top-64 local candidate IDs (v0 = 0 -> local [0..vn)) + exact rerank + certified cutoff
        let k_seed = 64usize.min(vn);
        if m <= 16 && vn >= 32768 {
            let n_chunks = if vn >= 65536 { 8 } else { 4 };
            self.topk64_chunk_f32(logits_f32, topk_chunk_cands, m, vn, k_seed, n_chunks, 0)?;
            self.topk64_chunk_merge_f32(topk_chunk_cands, seed_ids, seed_vals, m, k_seed, n_chunks, 0)?;
        } else {
            self.topk64_f32(logits_f32, seed_ids, seed_vals, m, vn, k_seed, 0, 0)?;
        }
        self.rerank_shortlist_batch_f32(w, x_bf16, seed_ids, seed_vals, k_seed, m)?;
        self.launch(
            "nemochonk_w4cert_seed_cut",
            (m as u32, 1, 1),
            (64, 1, 1),
            0,
            KArgs::new()
                .v(seed_ids)
                .v(seed_vals)
                .v(row_delta)
                .v(row_topk)
                .v(cut_buf)
                .v(m as i32)
                .v(vn as i32)
                .v(v0 as i32)
                .v(lane_hist_ptrs)
                .v(row_toks)
                .v(row_lanes)
                .v(lane_rep_pen)
                .v(lane_freq_pen)
                .v(lane_pres_pen)
                .v(tree_anc_mask),
        )?;
        // 4. In-place L2 filter -> prune provably dead rows to -1e20f, collect survivors
        self.launch(
            "nemochonk_w4cert_filter_f32",
            (vn.div_ceil(1024) as u32, m as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits_f32)
                .v(rho_seg)
                .v(x_seg_buf)
                .v(cut_buf)
                .v(surv_ids)
                .v(surv_cnt)
                .v(surv_ovf)
                .v(rad_scale)
                .v(m as i32)
                .v(vn as i32)
                .v(cap as i32),
        )?;
        // 5. Exact rescore on survivors + 2 us single-read batched persistent overflow fallback!
        match w {
            NemoChonkDenseDev::Bf12 { buf, esc_off, esc_kv, e_base, .. } => {
                self.launch(
                    "nemochonk_w4cert_rescore_bf12",
                    (256, m as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(dp(esc_off))
                        .v(dp(esc_kv))
                        .v(*e_base)
                        .v(x_bf16)
                        .v(surv_ids)
                        .v(surv_cnt)
                        .v(surv_ovf)
                        .v(logits_f32)
                        .v(m as i32)
                        .v(k_dim as i32)
                        .v(vn as i32)
                        .v(cap as i32),
                )?;
                self.launch(
                    "nemochonk_w4cert_fallback_bf12",
                    (96, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(dp(esc_off))
                        .v(dp(esc_kv))
                        .v(*e_base)
                        .v(x_bf16)
                        .v(surv_ovf)
                        .v(logits_f32)
                        .v(m as i32)
                        .v(k_dim as i32)
                        .v(vn as i32),
                )
            }
            NemoChonkDenseDev::Bf16B32 { buf, .. } => {
                self.launch(
                    "nemochonk_w4cert_rescore_bf16",
                    (256, m as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(x_bf16)
                        .v(surv_ids)
                        .v(surv_cnt)
                        .v(surv_ovf)
                        .v(logits_f32)
                        .v(m as i32)
                        .v(k_dim as i32)
                        .v(vn as i32)
                        .v(cap as i32),
                )?;
                self.launch(
                    "nemochonk_w4cert_fallback_bf16",
                    (96, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(x_bf16)
                        .v(surv_ovf)
                        .v(logits_f32)
                        .v(m as i32)
                        .v(k_dim as i32)
                        .v(vn as i32),
                )
            }
            NemoChonkDenseDev::Mxfp8 { buf, .. } => {
                self.launch(
                    "nemochonk_w4cert_rescore_mxfp8",
                    (256, m as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(x_bf16)
                        .v(surv_ids)
                        .v(surv_cnt)
                        .v(surv_ovf)
                        .v(logits_f32)
                        .v(m as i32)
                        .v(k_dim as i32)
                        .v(vn as i32)
                        .v(cap as i32),
                )?;
                self.launch(
                    "nemochonk_w4cert_fallback_mxfp8",
                    (96, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(buf.device_ptr_u64())
                        .v(x_bf16)
                        .v(surv_ovf)
                        .v(logits_f32)
                        .v(m as i32)
                        .v(k_dim as i32)
                        .v(vn as i32),
                )
            }
            _ => unreachable!(),
        }
    }

    /// ST-SAMP-014 / ST-SPEC-047 Stage-1 coarse Draft LM-Head (`Lloyd2` 2.5 bpw or `NVFP4` 4.5 bpw, steps `<= 8` rows/launch).
    pub fn draft_head_f32(
        &self,
        dh: &NemoChonkDraftHeadDev,
        x_bf16: u64,
        y_f32: u64,
        m: usize,
    ) -> Result<()> {
        if m == 0 || dh.ntiles == 0 || dh.n_valid == 0 {
            return Ok(());
        }
        let kname = if dh.is_lloyd2 {
            "nemochonk_lloyd2_draft_head_f32"
        } else {
            "nemochonk_nvfp4_draft_head_f32"
        };
        let mut row0 = 0usize;
        while row0 < m {
            let chunk_m = (m - row0).min(8);
            self.launch(
                kname,
                (dh.ntiles as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dh.w4_buf.device_ptr_u64())
                    .v(dp(&dh.gs_row))
                    .v(x_bf16 + (row0 * dh.k * 2) as u64)
                    .v(y_f32 + (row0 * dh.n_valid * 4) as u64)
                    .v(chunk_m as i32)
                    .v(dh.k as i32)
                    .v(dh.n_valid as i32),
            )?;
            row0 += chunk_m;
        }
        Ok(())
    }

    /// ST-SAMP-014 Stage-1 unordered Top-K (`K <= 256`) local shortlist extractor (~60 us).
    pub fn topk256_shortlist_f32(
        &self,
        logits: u64,
        out_local_ids: u64,
        v: usize,
        k: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_topk256_shortlist_f32",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(out_local_ids)
                .v(v as i32)
                .v(k as i32),
        )
    }

    /// ST-SAMP-014 Stage-2 exact re-rank on shortlisted local candidate rows (`n_cand <= 256`, ~30 us).
    pub fn rerank_shortlist_f32(
        &self,
        w: &NemoChonkDenseDev,
        x_bf16: u64,
        cand_ids: u64,
        out_vals: u64,
        n_cand: usize,
    ) -> Result<()> {
        match w {
            NemoChonkDenseDev::Bf12 {
                buf, esc_off, esc_kv, e_base, k, n_valid, ..
            } => self.launch(
                "nemochonk_bf12_rerank_f32",
                (n_cand as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(buf.device_ptr_u64())
                    .v(dp(esc_off))
                    .v(dp(esc_kv))
                    .v(*e_base)
                    .v(x_bf16)
                    .v(cand_ids)
                    .v(out_vals)
                    .v(n_cand as i32)
                    .v(*k as i32)
                    .v(*n_valid as i32),
            ),
            NemoChonkDenseDev::Bf16B32 { buf, k, n_valid, .. } => self.launch(
                "nemochonk_bf16_b32_rerank_f32",
                (n_cand as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(buf.device_ptr_u64())
                    .v(x_bf16)
                    .v(cand_ids)
                    .v(out_vals)
                    .v(n_cand as i32)
                    .v(*k as i32)
                    .v(*n_valid as i32),
            ),
            NemoChonkDenseDev::Mxfp8 { buf, k, n_valid, .. } => self.launch(
                "nemochonk_mxfp8_b32_rerank_f32",
                (n_cand as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(buf.device_ptr_u64())
                    .v(x_bf16)
                    .v(cand_ids)
                    .v(out_vals)
                    .v(n_cand as i32)
                    .v(*k as i32)
                    .v(*n_valid as i32),
            ),
            NemoChonkDenseDev::Bf16 { .. } | NemoChonkDenseDev::Nvfp4 { .. } => {
                anyhow::bail!("rerank_shortlist_f32 requires Bf12, Bf16B32, or Mxfp8 output head")
            }
        }
    }

    /// Sort Stage-2 exact re-ranked candidates (`<= 256`) into top `K <= 64`, optionally packing
    /// directly into `ar_pack_dst` on GPU for zero-bounce 1-RTT RDMA AllGather!
    #[allow(clippy::too_many_arguments)]
    pub fn rerank_shortlist_batch_f32(
        &self,
        w: &crate::nemochonk::gpu::weights::NemoChonkDenseDev,
        x_bf16: u64,
        cand_ids: u64,
        out_vals: u64,
        n_cand: usize,
        batch_b: usize,
    ) -> Result<()> {
        use crate::nemochonk::gpu::weights::NemoChonkDenseDev;
        if n_cand == 0 || batch_b == 0 {
            return Ok(());
        }
        match w {
            NemoChonkDenseDev::Bf12 { buf, esc_off, esc_kv, e_base, k, n_valid, .. } => self.launch(
                "nemochonk_bf12_rerank_f32",
                (n_cand as u32, batch_b as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(buf.device_ptr_u64())
                    .v(dp(esc_off))
                    .v(dp(esc_kv))
                    .v(*e_base)
                    .v(x_bf16)
                    .v(cand_ids)
                    .v(out_vals)
                    .v(n_cand as i32)
                    .v(*k as i32)
                    .v(*n_valid as i32),
            ),
            NemoChonkDenseDev::Bf16B32 { buf, k, n_valid, .. } => self.launch(
                "nemochonk_bf16_b32_rerank_f32",
                (n_cand as u32, batch_b as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(buf.device_ptr_u64())
                    .v(x_bf16)
                    .v(cand_ids)
                    .v(out_vals)
                    .v(n_cand as i32)
                    .v(*k as i32)
                    .v(*n_valid as i32),
            ),
            NemoChonkDenseDev::Mxfp8 { buf, k, n_valid, .. } => self.launch(
                "nemochonk_mxfp8_b32_rerank_f32",
                (n_cand as u32, batch_b as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(buf.device_ptr_u64())
                    .v(x_bf16)
                    .v(cand_ids)
                    .v(out_vals)
                    .v(n_cand as i32)
                    .v(*k as i32)
                    .v(*n_valid as i32),
            ),
            NemoChonkDenseDev::Bf16 { .. } | NemoChonkDenseDev::Nvfp4 { .. } => {
                anyhow::bail!("rerank_shortlist_batch_f32 requires Bf12, Bf16B32, or Mxfp8 output head")
            }
        }
    }

    pub fn topk256_shortlist_batch_f32(
        &self,
        logits: u64,
        out_local_ids: u64,
        v: usize,
        k: usize,
        batch_b: usize,
    ) -> Result<()> {
        if batch_b == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_topk256_shortlist_f32",
            (batch_b as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(out_local_ids)
                .v(v as i32)
                .v(k as i32),
        )
    }

    pub fn topk256_shortlist_strided_batch_f32(
        &self,
        logits: u64,
        out_local_ids: u64,
        v: usize,
        k: usize,
        out_stride: usize,
        batch_b: usize,
    ) -> Result<()> {
        if batch_b == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_topk256_shortlist_strided_f32",
            (batch_b as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(out_local_ids)
                .v(v as i32)
                .v(k as i32)
                .v(out_stride as i32),
        )
    }

    /// Translate FR-Spec local candidate indices `[0..n_base)` into `model.output` row IDs and
    /// append up to `64` per-lane unique `DynOOV` rows in `[n_base..out_stride)`.
    #[allow(clippy::too_many_arguments)]
    pub fn fr_map_inject_oov(
        &self,
        cand_ids: u64,
        local_out_rows: u64,
        oov_rows: u64,
        m: usize,
        n_base: usize,
        out_stride: usize,
        n_dh_valid: usize,
        rows_per_slot: usize,
        vn: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_fr_map_inject_oov",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(cand_ids)
                .v(local_out_rows)
                .v(oov_rows)
                .v(m as i32)
                .v(n_base as i32)
                .v(out_stride as i32)
                .v(n_dh_valid as i32)
                .v(rows_per_slot.max(1) as i32)
                .v(vn as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sort_rerank_top64_batch_f32(
        &self,
        cand_local_ids: u64,
        cand_vals: u64,
        out_ids: u64,
        out_vals: u64,
        n_cand: usize,
        k: usize,
        id_offset: usize,
        ar_pack_dst: u64,
        batch_b: usize,
    ) -> Result<()> {
        if batch_b == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_sort_rerank_top64_f32",
            (batch_b as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(cand_local_ids)
                .v(cand_vals)
                .v(out_ids)
                .v(out_vals)
                .v(n_cand as i32)
                .v(k as i32)
                .v(id_offset as i32)
                .v(ar_pack_dst),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sort_rerank_top64_f32(
        &self,
        cand_local_ids: u64,
        cand_vals: u64,
        out_ids: u64,
        out_vals: u64,
        n_cand: usize,
        k: usize,
        id_offset: usize,
        ar_pack_dst: u64,
    ) -> Result<()> {
        self.sort_rerank_top64_batch_f32(
            cand_local_ids,
            cand_vals,
            out_ids,
            out_vals,
            n_cand,
            k,
            id_offset,
            ar_pack_dst,
            1,
        )
    }

    // ---- Common norms, activations, embed, wide-residual --------------------
    pub fn rmsnorm_bf16(&self, src: u64, w: u64, out: u64, m: usize, d: usize, eps: f32) -> Result<()> {
        self.launch(
            "nemochonk_rmsnorm_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(src).v(w).v(out).v(m as i32).v(d as i32).v(eps),
        )
    }

    pub fn layernorm_bf16(
        &self,
        src: u64,
        w: u64,
        b: u64,
        out: u64,
        m: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        self.launch(
            "nemochonk_layernorm_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(src).v(w).v(b).v(out).v(m as i32).v(d as i32).v(eps),
        )
    }

    pub fn clamped_relu2_bf16(&self, src: u64, dst: u64, n: usize, clamp_c: f32) -> Result<()> {
        self.launch(
            "nemochonk_clamped_relu2_bf16",
            (n.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(src).v(dst).v(n as i32).v(clamp_c),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_gather_bf16(
        &self,
        table: u64,
        tok_ids: u64,
        out: u64,
        m: usize,
        d: usize,
        vocab: usize,
        wide_streams: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_embed_gather_bf16",
            (m as u32, d.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(table)
                .v(tok_ids)
                .v(out)
                .v(m as i32)
                .v(d as i32)
                .v(vocab as i32)
                .v(wide_streams as i32),
        )
    }

    pub fn expand_wide3_bf16(&self, src: u64, dst: u64, m: usize, d: usize) -> Result<()> {
        self.launch(
            "nemochonk_expand_wide3_bf16",
            (m as u32, d.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(src).v(dst).v(m as i32).v(d as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mtp_concat_norm_bf16(
        &self,
        embed: u64,
        hidden: u64,
        enorm: u64,
        hnorm: u64,
        out: u64,
        m: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        self.launch(
            "nemochonk_mtp_concat_norm_bf16",
            (m as u32, 2, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(embed)
                .v(hidden)
                .v(enorm)
                .v(hnorm)
                .v(out)
                .v(m as i32)
                .v(d as i32)
                .v(eps),
        )
    }

    pub fn l2_prefetch_dense(&self, w: &NemoChonkDenseDev, max_bytes: usize) -> Result<()> {
        if !self.tp_k2_prefetch {
            return Ok(());
        }
        let (ptr, full_bytes) = w.vram_ptr_and_bytes();
        let bytes = full_bytes.min(max_bytes) & !15usize;
        if ptr == 0 || bytes < 16 {
            return Ok(());
        }
        let ctas = bytes.div_ceil(256 * 4096).clamp(1, 32) as u32;
        self.launch(
            "nemochonk_l2_prefetch_weights",
            (ctas, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(ptr).v(bytes as i64),
        )
    }

    pub fn bf16_add_inplace_dpdl(
        &self,
        dst: u64,
        src: u64,
        dpdl_rdy: u64,
        n_slices: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_bf16_add_inplace_dpdl",
            (n_slices as u32, 1, 1),
            (32, 1, 1),
            0,
            KArgs::new()
                .v(dst)
                .v(src)
                .v(dpdl_rdy)
                .v(n_slices as i32),
        )
    }

    pub fn bf16_add_inplace(&self, dst: u64, src: u64, n: usize) -> Result<()> {
        self.launch(
            "nemochonk_bf16_add_inplace",
            (n.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dst).v(src).v(n as i32),
        )
    }

    pub fn mtp3t_pack_unit_rmsnorm(
        &self,
        src: u64,
        dst: u64,
        m: usize,
        dim: usize,
        tap_slot: usize,
        eps: f32,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_mtp3t_pack_unit_rmsnorm",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(src)
                .v(dst)
                .v(m as i32)
                .v(dim as i32)
                .v(tap_slot as i32)
                .v(eps),
        )
    }

    pub fn bf16_add_f32_inplace(&self, dst: u64, src_f32: u64, n: usize) -> Result<()> {
        self.launch(
            "nemochonk_bf16_add_f32_inplace",
            (n.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dst).v(src_f32).v(n as i32),
        )
    }

    pub fn bf16_to_f32(&self, src: u64, dst: u64, n: usize) -> Result<()> {
        self.launch(
            "nemochonk_bf16_to_f32",
            (n.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(src).v(dst).v(n as i32),
        )
    }

    pub fn f32_to_bf16(&self, src: u64, dst: u64, n: usize) -> Result<()> {
        self.launch(
            "nemochonk_f32_to_bf16",
            (n.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(src).v(dst).v(n as i32),
        )
    }

    pub fn pack_ar_concat_f32(
        &self,
        a_bf16: u64,
        b_f32: u64,
        dst_f32: u64,
        m: usize,
        d: usize,
        d_lat: usize,
    ) -> Result<()> {
        let tot = d + d_lat;
        self.launch(
            "nemochonk_pack_ar_concat_f32",
            (m as u32, tot.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(a_bf16)
                .v(b_f32)
                .v(dst_f32)
                .v(m as i32)
                .v(d as i32)
                .v(d_lat as i32),
        )
    }

    pub fn unpack_ar_concat(
        &self,
        src_f32: u64,
        a_bf16: u64,
        b_f32: u64,
        m: usize,
        d: usize,
        d_lat: usize,
    ) -> Result<()> {
        let tot = d + d_lat;
        self.launch(
            "nemochonk_unpack_ar_concat",
            (m as u32, tot.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(src_f32)
                .v(a_bf16)
                .v(b_f32)
                .v(m as i32)
                .v(d as i32)
                .v(d_lat as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_read_norm(
        &self,
        r_wide: u64,
        read_logit: u64,
        norm_w: u64,
        out: u64,
        m: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let (kname, bx) = if d == 3072 {
            ("nemochonk_wide_read_norm_bf16_384", 384u32)
        } else {
            ("nemochonk_wide_read_norm_bf16", 256u32)
        };
        self.launch(
            kname,
            (m as u32, 1, 1),
            (bx, 1, 1),
            0,
            KArgs::new()
                .v(r_wide)
                .v(read_logit)
                .v(norm_w)
                .v(out)
                .v(m as i32)
                .v(d as i32)
                .v(eps),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_read_dual_norm(
        &self,
        r_wide: u64,
        attn_read_logit: u64,
        attn_norm: u64,
        sc_read_logit: u64,
        sc_norm: u64,
        out_attn: u64,
        out_sc: u64,
        m: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let (kname, bx) = if d == 3072 {
            ("nemochonk_wide_read_dual_norm_bf16_384", 384u32)
        } else {
            ("nemochonk_wide_read_dual_norm_bf16", 256u32)
        };
        self.launch(
            kname,
            (m as u32, 1, 1),
            (bx, 1, 1),
            0,
            KArgs::new()
                .v(r_wide)
                .v(attn_read_logit)
                .v(attn_norm)
                .v(sc_read_logit)
                .v(sc_norm)
                .v(out_attn)
                .v(out_sc)
                .v(m as i32)
                .v(d as i32)
                .v(eps),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_write(
        &self,
        r_wide: u64,
        u1: u64,
        u2: u64,
        write_logit: u64,
        retention_logit: u64,
        m: usize,
        d: usize,
        max_forget: f32,
    ) -> Result<()> {
        let gy = if d % 8 == 0 {
            (d / 8).div_ceil(256)
        } else {
            d.div_ceil(256)
        };
        self.launch(
            "nemochonk_wide_write_bf16",
            (m as u32, gy.max(1) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(r_wide)
                .v(u1)
                .v(u2)
                .v(write_logit)
                .v(retention_logit)
                .v(m as i32)
                .v(d as i32)
                .v(max_forget),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_write_f32(
        &self,
        r_wide: u64,
        u1_f32: u64,
        u2_f32: u64,
        write_logit: u64,
        retention_logit: u64,
        m: usize,
        d: usize,
        max_forget: f32,
    ) -> Result<()> {
        let gy = if d % 8 == 0 {
            (d / 8).div_ceil(256)
        } else {
            d.div_ceil(256)
        };
        self.launch(
            "nemochonk_wide_write_f32",
            (m as u32, gy.max(1) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(r_wide)
                .v(u1_f32)
                .v(u2_f32)
                .v(write_logit)
                .v(retention_logit)
                .v(m as i32)
                .v(d as i32)
                .v(max_forget),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wide_write_read_norm(
        &self,
        r_wide: u64,
        u1: u64,
        u2: u64,
        write_logit: u64,
        retention_logit: u64,
        max_forget: f32,
        read_logit_a: u64,
        norm_w_a: u64,
        out_a: u64,
        read_logit_b: u64,
        norm_w_b: u64,
        out_b: u64,
        m: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        anyhow::ensure!(d % 8 == 0 && d <= 8192, "wide_write_read_norm requires d%8==0 && d<=8192, got {d}");
        let (kname, bx) = if d == 3072 {
            ("nemochonk_wide_write_read_norm_bf16_384", 384u32)
        } else {
            ("nemochonk_wide_write_read_norm_bf16", 256u32)
        };
        self.launch(
            kname,
            (m as u32, 1, 1),
            (bx, 1, 1),
            0,
            KArgs::new()
                .v(r_wide)
                .v(u1)
                .v(u2)
                .v(write_logit)
                .v(retention_logit)
                .v(max_forget)
                .v(read_logit_a)
                .v(norm_w_a)
                .v(out_a)
                .v(read_logit_b)
                .v(norm_w_b)
                .v(out_b)
                .v(m as i32)
                .v(d as i32)
                .v(eps),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn collect_wide_write_norm(
        &self,
        plan: &crate::nemochonk::tp::xport::NcStagePlan,
        r_wide: u64,
        local_bf16: u64,
        m: usize,
        d: usize,
        write_logit: u64,
        retention_logit: u64,
        max_forget: f32,
        read_logit_a: u64,
        norm_w_a: u64,
        out_a: u64,
        read_logit_b: u64,
        norm_w_b: u64,
        out_b: u64,
        eps: f32,
        prefetch_w: Option<&NemoChonkDenseDev>,
    ) -> Result<()> {
        anyhow::ensure!(d % 8 == 0 && d <= 8192, "collect_wide_write_norm requires d%8==0 && d<=8192, got {d}");
        let (kname, bx) = if d == 3072 {
            ("nemochonk_collect_wide_write_norm_bf16_384", 384u32)
        } else {
            ("nemochonk_collect_wide_write_norm_bf16", 256u32)
        };
        let (pf_ptr, pf_bytes) = if self.tp_k2_prefetch {
            prefetch_w.map_or((0u64, 0i32), |w| {
                let (p, b) = w.vram_ptr_and_bytes();
                let clamped = (b.min(8 * 1024 * 1024) & !127usize) as i32;
                if p != 0 && clamped >= 128 { (p, clamped) } else { (0, 0) }
            })
        } else {
            (0, 0)
        };
        self.launch(
            kname,
            (m as u32, 1, 1),
            (bx, 1, 1),
            0,
            KArgs::new()
                .v(plan.ctx1)
                .v(plan.ctx2)
                .v(plan.ha as i32)
                .v(plan.hb as i32)
                .v(r_wide)
                .v(local_bf16)
                .v(m as i32)
                .v(d as i32)
                .v(write_logit)
                .v(retention_logit)
                .v(max_forget)
                .v(read_logit_a)
                .v(norm_w_a)
                .v(out_a)
                .v(read_logit_b)
                .v(norm_w_b)
                .v(out_b)
                .v(eps)
                .v(i32::from(plan.gpu_recv))
                .v(plan.rel_ptr)
                .v(pf_ptr)
                .v(pf_bytes),
        )
    }

    // ---- DFlash2 Speculative Block-Diffusion Draft Kernels ------------------
    #[allow(clippy::too_many_arguments)]
    pub fn df2_wide_read_tap_bf16(
        &self,
        r_wide: u64,
        read_logit: u64,
        norm_w: u64,
        taps_out: u64,
        m: usize,
        d: usize,
        tap_idx: usize,
        n_taps: usize,
        eps: f32,
    ) -> Result<()> {
        self.launch(
            "nc_df2_wide_read_tap_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(r_wide)
                .v(read_logit)
                .v(norm_w)
                .v(taps_out)
                .v(m as i32)
                .v(d as i32)
                .v(tap_idx as i32)
                .v(n_taps as i32)
                .v(eps),
        )
    }

    pub fn df2_copy_tap_bf16(
        &self,
        src: u64,
        taps_out: u64,
        m: usize,
        d: usize,
        tap_idx: usize,
        n_taps: usize,
    ) -> Result<()> {
        self.launch(
            "nc_df2_copy_tap_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(src)
                .v(taps_out)
                .v(m as i32)
                .v(d as i32)
                .v(tap_idx as i32)
                .v(n_taps as i32),
        )
    }

    pub fn df2_mean_stream_tap_bf16(
        &self,
        r_wide: u64,
        taps_out: u64,
        m: usize,
        d: usize,
        tap_idx: usize,
        n_taps: usize,
    ) -> Result<()> {
        self.launch(
            "nc_df2_mean_stream_tap_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(r_wide)
                .v(taps_out)
                .v(m as i32)
                .v(d as i32)
                .v(tap_idx as i32)
                .v(n_taps as i32),
        )
    }

    pub fn df2_fill_mask_embed(
        &self,
        x_bf16: u64,
        mask_emb: u64,
        n_lanes: usize,
        blk_len: usize,
        d: usize,
    ) -> Result<()> {
        self.launch(
            "nc_df2_fill_mask_embed",
            ((n_lanes * blk_len) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(x_bf16)
                .v(mask_emb)
                .v(n_lanes as i32)
                .v(blk_len as i32)
                .v(d as i32),
        )
    }

    pub fn df2_gather_tap_rows_bf16(
        &self,
        src: u64,
        dst: u64,
        src_row0: usize,
        n_keep: usize,
        row_elems: usize,
    ) -> Result<()> {
        let tot = n_keep * row_elems;
        if tot == 0 {
            return Ok(());
        }
        self.launch(
            "nc_df2_gather_tap_rows_bf16",
            (tot.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(src)
                .v(dst)
                .v(src_row0 as i32)
                .v(n_keep as i32)
                .v(row_elems as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn df2_draft_head_multi_f32(
        &self,
        dh: &crate::nemochonk::gpu::weights::NemoChonkDraftHeadDev,
        x_bf16: u64,
        y_f32: u64,
        m: usize,
    ) -> Result<()> {
        if m == 0 || dh.ntiles == 0 || dh.n_valid == 0 {
            return Ok(());
        }
        let kname = if dh.is_lloyd2 {
            "nc_df2_lloyd2_draft_head_multi_f32"
        } else {
            "nc_df2_nvfp4_draft_head_multi_f32"
        };
        self.launch(
            kname,
            (dh.ntiles as u32, m.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dh.w4_buf.device_ptr_u64())
                .v(dp(&dh.gs_row))
                .v(x_bf16)
                .v(y_f32)
                .v(m as i32)
                .v(dh.k as i32)
                .v(dh.n_valid as i32),
        )
    }

    pub fn df2_rerank_multi_f32(
        &self,
        w: &crate::nemochonk::gpu::weights::NemoChonkDenseDev,
        x_bf16: u64,
        cand_ids: u64,
        out_vals: u64,
        n_cand: usize,
        m: usize,
    ) -> Result<()> {
        use crate::nemochonk::gpu::weights::NemoChonkDenseDev;
        match w {
            NemoChonkDenseDev::Bf12 {
                buf, esc_off, esc_kv, e_base, k, n_valid, ..
            } => self.launch(
                "nc_df2_bf12_rerank_multi_f32",
                (n_cand as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(buf.device_ptr_u64())
                    .v(dp(esc_off))
                    .v(dp(esc_kv))
                    .v(*e_base)
                    .v(x_bf16)
                    .v(cand_ids)
                    .v(out_vals)
                    .v(n_cand as i32)
                    .v(*k as i32)
                    .v(*n_valid as i32)
                    .v(m as i32),
            ),
            NemoChonkDenseDev::Bf16B32 { buf, k, n_valid, .. } => self.launch(
                "nc_df2_bf16_b32_rerank_multi_f32",
                (n_cand as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(buf.device_ptr_u64())
                    .v(x_bf16)
                    .v(cand_ids)
                    .v(out_vals)
                    .v(n_cand as i32)
                    .v(*k as i32)
                    .v(*n_valid as i32)
                    .v(m as i32),
            ),
            NemoChonkDenseDev::Mxfp8 { buf, k, n_valid, .. } => self.launch(
                "nc_df2_mxfp8_b32_rerank_multi_f32",
                (n_cand as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(buf.device_ptr_u64())
                    .v(x_bf16)
                    .v(cand_ids)
                    .v(out_vals)
                    .v(n_cand as i32)
                    .v(*k as i32)
                    .v(*n_valid as i32)
                    .v(m as i32),
            ),
            _ => anyhow::bail!("df2_rerank_multi_f32 requires Bf12, Bf16B32, or Mxfp8 output head"),
        }
    }

    // ---- GDP-J3 Householder -------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_conv1d_silu(
        &self,
        x: u64,
        w: u64,
        conv_state: u64,
        out: u64,
        snap_conv: u64,
        m: usize,
        c: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_gdp_conv1d_silu",
            (c.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(x)
                .v(w)
                .v(conv_state)
                .v(out)
                .v(snap_conv)
                .v(m as i32)
                .v(c as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_conv1d_silu_fused(
        &self,
        qkvz: u64,
        qw: u64,
        kw: u64,
        vw: u64,
        q_state: u64,
        k_state: u64,
        v_state: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        q_snap: u64,
        k_snap: u64,
        v_snap: u64,
        m: usize,
        hn: usize,
    ) -> Result<()> {
        if q_snap == 0 && m >= 64 {
            let g_vecs = (hn * 704) / 8;
            let gy = m.div_ceil(128).clamp(1, 64) as u32;
            return self.launch(
                "nemochonk_gdp_conv1d_silu_fused_vec8",
                (g_vecs.div_ceil(256) as u32, gy, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(qkvz)
                    .v(qw)
                    .v(kw)
                    .v(vw)
                    .v(q_state)
                    .v(k_state)
                    .v(v_state)
                    .v(q_out)
                    .v(k_out)
                    .v(v_out)
                    .v(m as i32)
                    .v(hn as i32),
            );
        }
        let g_vecs = (hn * 704) / 4;
        let gy = if q_snap == 0 && m >= 512 {
            m.div_ceil(256).clamp(1, 32) as u32
        } else {
            1
        };
        self.launch(
            "nemochonk_gdp_conv1d_silu_fused",
            (g_vecs.div_ceil(256) as u32, gy, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(qkvz)
                .v(qw)
                .v(kw)
                .v(vw)
                .v(q_state)
                .v(k_state)
                .v(v_state)
                .v(q_out)
                .v(k_out)
                .v(v_out)
                .v(q_snap)
                .v(k_snap)
                .v(v_snap)
                .v(m as i32)
                .v(hn as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_conv1d_silu_tree(
        &self,
        qkvz: u64,
        qw: u64,
        kw: u64,
        vw: u64,
        q_state: u64,
        k_state: u64,
        v_state: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        q_snap: u64,
        k_snap: u64,
        v_snap: u64,
        tree_parents: u64,
        m: usize,
        hn: usize,
    ) -> Result<()> {
        let g_vecs = (hn * 704) / 4;
        self.launch(
            "nemochonk_gdp_conv1d_silu_tree",
            (g_vecs.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(qkvz)
                .v(qw)
                .v(kw)
                .v(vw)
                .v(q_state)
                .v(k_state)
                .v(v_state)
                .v(q_out)
                .v(k_out)
                .v(v_out)
                .v(q_snap)
                .v(k_snap)
                .v(v_snap)
                .v(tree_parents)
                .v(m as i32)
                .v(hn as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent(
        &self,
        q: u64,
        k: u64,
        v: u64,
        raw_a: u64,
        raw_b: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        log_alpha: u64,
        log_sk: u64,
        log_delta: u64,
        m: usize,
        h_local: usize,
        lower_bound: Option<f32>,
        a_stride: usize,
        b_stride: usize,
    ) -> Result<()> {
        let (has_lb, lb) = match lower_bound {
            Some(v) => (1i32, v),
            None => (0i32, 0.0f32),
        };
        self.launch(
            "nemochonk_gdp_recurrent",
            ((h_local * 4) as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(k)
                .v(v)
                .v(raw_a)
                .v(raw_b)
                .v(a_log)
                .v(dt_bias)
                .v(state)
                .v(out)
                .v(log_alpha)
                .v(log_sk)
                .v(log_delta)
                .v(m as i32)
                .v(h_local as i32)
                .v(has_lb)
                .v(lb)
                .v(a_stride as i32)
                .v(b_stride as i32)
                .v(i32::from(Self::global_gdp_state_fp16())),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_tree(
        &self,
        q: u64,
        k: u64,
        v: u64,
        raw_a: u64,
        raw_b: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        log_alpha: u64,
        log_sk: u64,
        log_delta: u64,
        m: usize,
        h_local: usize,
        lower_bound: Option<f32>,
        a_stride: usize,
        b_stride: usize,
        tree_parents: u64,
        tree_save_mask_ptr: u64,
        tree_s_buf: u64,
    ) -> Result<()> {
        let (has_lb, lb) = match lower_bound {
            Some(v) => (1i32, v),
            None => (0i32, 0.0f32),
        };
        self.launch(
            "nemochonk_gdp_recurrent_tree",
            ((h_local * 4) as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(k)
                .v(v)
                .v(raw_a)
                .v(raw_b)
                .v(a_log)
                .v(dt_bias)
                .v(state)
                .v(out)
                .v(log_alpha)
                .v(log_sk)
                .v(log_delta)
                .v(m as i32)
                .v(h_local as i32)
                .v(has_lb)
                .v(lb)
                .v(a_stride as i32)
                .v(b_stride as i32)
                .v(tree_parents)
                .v(tree_save_mask_ptr)
                .v(tree_s_buf)
                .v(i32::from(Self::global_gdp_state_fp16())),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_simt16(
        &self,
        q: u64,
        k: u64,
        v: u64,
        raw_a: u64,
        raw_b: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        log_alpha: u64,
        log_sk: u64,
        log_delta: u64,
        m: usize,
        h_local: usize,
        lower_bound: Option<f32>,
        a_stride: usize,
        b_stride: usize,
    ) -> Result<()> {
        let (has_lb, lb) = match lower_bound {
            Some(v) => (1i32, v),
            None => (0i32, 0.0f32),
        };
        self.launch(
            "nemochonk_gdp_simt16",
            ((h_local * 4) as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(k)
                .v(v)
                .v(raw_a)
                .v(raw_b)
                .v(a_log)
                .v(dt_bias)
                .v(state)
                .v(out)
                .v(log_alpha)
                .v(log_sk)
                .v(log_delta)
                .v(m as i32)
                .v(h_local as i32)
                .v(has_lb)
                .v(lb)
                .v(a_stride as i32)
                .v(b_stride as i32)
                .v(i32::from(Self::global_gdp_state_fp16())),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_mamba2_gate_norm(
        &self,
        o: u64,
        z: u64,
        o_norm: u64,
        out: u64,
        m: usize,
        h_local: usize,
        eps: f32,
        z_stride: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_gdp_mamba2_gate_norm",
            ((m * h_local).div_ceil(8) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(o)
                .v(z)
                .v(o_norm)
                .v(out)
                .v(m as i32)
                .v(h_local as i32)
                .v(eps)
                .v(z_stride as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_conv1d_silu_fused_batched(
        &self,
        qkvz: u64,
        qw: u64,
        kw: u64,
        vw: u64,
        q_state_ptrs: u64,
        k_state_ptrs: u64,
        v_state_ptrs: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        q_snap: u64,
        k_snap: u64,
        v_snap: u64,
        row_starts: u64,
        row_lens: u64,
        batch_b: usize,
        hn: usize,
    ) -> Result<()> {
        let g_vecs = (hn * 704) / 4;
        self.launch(
            "nemochonk_gdp_conv1d_silu_fused_batched",
            (g_vecs.div_ceil(256) as u32, batch_b as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(qkvz)
                .v(qw)
                .v(kw)
                .v(vw)
                .v(q_state_ptrs)
                .v(k_state_ptrs)
                .v(v_state_ptrs)
                .v(q_out)
                .v(k_out)
                .v(v_out)
                .v(q_snap)
                .v(k_snap)
                .v(v_snap)
                .v(row_starts)
                .v(row_lens)
                .v(batch_b as i32)
                .v(hn as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_recurrent_batched(
        &self,
        q: u64,
        k: u64,
        v: u64,
        raw_a: u64,
        raw_b: u64,
        a_log: u64,
        dt_bias: u64,
        state_ptrs: u64,
        out: u64,
        log_alpha: u64,
        log_sk: u64,
        log_delta: u64,
        row_starts: u64,
        row_lens: u64,
        batch_b: usize,
        h_local: usize,
        lower_bound: Option<f32>,
        a_stride: usize,
        b_stride: usize,
    ) -> Result<()> {
        let (has_lb, lb) = match lower_bound {
            Some(v) => (1i32, v),
            None => (0i32, 0.0f32),
        };
        self.launch(
            "nemochonk_gdp_recurrent_batched",
            ((h_local * 4) as u32, batch_b as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(k)
                .v(v)
                .v(raw_a)
                .v(raw_b)
                .v(a_log)
                .v(dt_bias)
                .v(state_ptrs)
                .v(out)
                .v(log_alpha)
                .v(log_sk)
                .v(log_delta)
                .v(row_starts)
                .v(row_lens)
                .v(batch_b as i32)
                .v(h_local as i32)
                .v(has_lb)
                .v(lb)
                .v(a_stride as i32)
                .v(b_stride as i32)
                .v(i32::from(Self::global_gdp_state_fp16())),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_simt16_batched(
        &self,
        q: u64,
        k: u64,
        v: u64,
        raw_a: u64,
        raw_b: u64,
        a_log: u64,
        dt_bias: u64,
        state_ptrs: u64,
        out: u64,
        log_alpha: u64,
        log_sk: u64,
        log_delta: u64,
        row_starts: u64,
        row_lens: u64,
        batch_b: usize,
        h_local: usize,
        lower_bound: Option<f32>,
        a_stride: usize,
        b_stride: usize,
    ) -> Result<()> {
        let (has_lb, lb) = match lower_bound {
            Some(v) => (1i32, v),
            None => (0i32, 0.0f32),
        };
        self.launch(
            "nemochonk_gdp_simt16_batched",
            ((h_local * 4) as u32, batch_b as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(k)
                .v(v)
                .v(raw_a)
                .v(raw_b)
                .v(a_log)
                .v(dt_bias)
                .v(state_ptrs)
                .v(out)
                .v(log_alpha)
                .v(log_sk)
                .v(log_delta)
                .v(row_starts)
                .v(row_lens)
                .v(batch_b as i32)
                .v(h_local as i32)
                .v(has_lb)
                .v(lb)
                .v(a_stride as i32)
                .v(b_stride as i32)
                .v(i32::from(Self::global_gdp_state_fp16())),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_prefill_wy_tc(
        &self,
        q: u64,
        k: u64,
        v: u64,
        raw_a: u64,
        raw_b: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        m: usize,
        h_local: usize,
        lower_bound: Option<f32>,
        a_stride: usize,
        b_stride: usize,
    ) -> Result<()> {
        self.gdp_prefill_wy_tc_with_snap(
            q, k, v, raw_a, raw_b, a_log, dt_bias, state, out, m, h_local, lower_bound, a_stride,
            b_stride, 0, 0,
        )
    }

    /// Chunkwise WY TC GDP prefill with optional `0 ms` in-flight mid-chunk state snapshot
    /// (`snap_state_out != 0 && snap_t_end > 0`, `snap_t_end` a multiple of 16 in `(0, m]`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_prefill_wy_tc_with_snap(
        &self,
        q: u64,
        k: u64,
        v: u64,
        raw_a: u64,
        raw_b: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        out: u64,
        m: usize,
        h_local: usize,
        lower_bound: Option<f32>,
        a_stride: usize,
        b_stride: usize,
        snap_state_out: u64,
        snap_t_end: usize,
    ) -> Result<()> {
        let (has_lb, lb) = match lower_bound {
            Some(v) => (1i32, v),
            None => (0i32, 0.0f32),
        };
        let (name, gx, bx) = if h_local <= 12 {
            ("nemochonk_gdp_prefill_wy_tc_dv16", (h_local * 4) as u32, 128u32)
        } else {
            ("nemochonk_gdp_prefill_wy_tc", (h_local * 2) as u32, 256u32)
        };
        self.launch(
            name,
            (gx, 1, 1),
            (bx, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(k)
                .v(v)
                .v(raw_a)
                .v(raw_b)
                .v(a_log)
                .v(dt_bias)
                .v(state)
                .v(out)
                .v(m as i32)
                .v(h_local as i32)
                .v(has_lb)
                .v(lb)
                .v(a_stride as i32)
                .v(b_stride as i32)
                .v(i32::from(Self::global_gdp_state_fp16()))
                .v(snap_state_out)
                .v(snap_t_end as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_ut_prep(
        &self,
        q: u64,
        k: u64,
        v: u64,
        raw_a: u64,
        raw_b: u64,
        a_log: u64,
        dt_bias: u64,
        ut_w: u64,
        ut_u: u64,
        ut_kt: u64,
        ut_p: u64,
        ut_qd: u64,
        ut_exp_end: u64,
        t_sub0: usize,
        m_sub: usize,
        h_local: usize,
        n_ch_stride: usize,
        lower_bound: Option<f32>,
        a_stride: usize,
        b_stride: usize,
    ) -> Result<()> {
        let (has_lb, lb) = match lower_bound {
            Some(v) => (1i32, v),
            None => (0i32, 0.0f32),
        };
        let n_ch = m_sub.div_ceil(16) as u32;
        self.launch(
            "nemochonk_gdp_ut_prep",
            (n_ch, h_local as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(k)
                .v(v)
                .v(raw_a)
                .v(raw_b)
                .v(a_log)
                .v(dt_bias)
                .v(ut_w)
                .v(ut_u)
                .v(ut_kt)
                .v(ut_p)
                .v(ut_qd)
                .v(ut_exp_end)
                .v(t_sub0 as i32)
                .v(m_sub as i32)
                .v(h_local as i32)
                .v(n_ch_stride as i32)
                .v(has_lb)
                .v(lb)
                .v(a_stride as i32)
                .v(b_stride as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_ut_scan(
        &self,
        ut_w: u64,
        ut_u: u64,
        ut_kt: u64,
        ut_exp_end: u64,
        ut_s_hist: u64,
        ut_delta: u64,
        state: u64,
        t_sub0: usize,
        m_sub: usize,
        h_local: usize,
        n_ch_stride: usize,
        snap_state_out: u64,
        snap_t_end: usize,
    ) -> Result<()> {
        let (name, gx, bx) = if h_local <= 12 {
            ("nemochonk_gdp_ut_scan_dv16", (h_local * 4) as u32, 128u32)
        } else {
            ("nemochonk_gdp_ut_scan_dv32", (h_local * 2) as u32, 256u32)
        };
        self.launch(
            name,
            (gx, 1, 1),
            (bx, 1, 1),
            0,
            KArgs::new()
                .v(ut_w)
                .v(ut_u)
                .v(ut_kt)
                .v(ut_exp_end)
                .v(ut_s_hist)
                .v(ut_delta)
                .v(state)
                .v(t_sub0 as i32)
                .v(m_sub as i32)
                .v(h_local as i32)
                .v(n_ch_stride as i32)
                .v(i32::from(Self::global_gdp_state_fp16()))
                .v(snap_state_out)
                .v(snap_t_end as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_ut_out_gate_norm(
        &self,
        ut_qd: u64,
        ut_p: u64,
        ut_s_hist: u64,
        ut_delta: u64,
        z: u64,
        o_norm: u64,
        out_norm: u64,
        t_sub0: usize,
        m_sub: usize,
        h_local: usize,
        n_ch_stride: usize,
        eps: f32,
        z_stride: usize,
    ) -> Result<()> {
        let n_ch = m_sub.div_ceil(16) as u32;
        self.launch(
            "nemochonk_gdp_ut_out_gate_norm",
            (n_ch, h_local as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(ut_qd)
                .v(ut_p)
                .v(ut_s_hist)
                .v(ut_delta)
                .v(z)
                .v(o_norm)
                .v(out_norm)
                .v(t_sub0 as i32)
                .v(m_sub as i32)
                .v(h_local as i32)
                .v(n_ch_stride as i32)
                .v(eps)
                .v(z_stride as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_rollback_state_all(
        &self,
        states_all: u64,
        log_alpha_all: u64,
        log_sk_all: u64,
        log_delta_all: u64,
        num_gdp: usize,
        h_local: usize,
        n_accept: usize,
        log_row_start: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_gdp_rollback_state_all",
            ((h_local * 4) as u32, num_gdp as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(states_all)
                .v(log_alpha_all)
                .v(log_sk_all)
                .v(log_delta_all)
                .v(num_gdp as i32)
                .v(h_local as i32)
                .v(n_accept as i32)
                .v(log_row_start as i32)
                .v(i32::from(Self::global_gdp_state_fp16())),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_rollback_tree_all(
        &self,
        states_all: u64,
        log_alpha_all: u64,
        log_sk_all: u64,
        log_delta_all: u64,
        path_nodes: u64,
        num_gdp: usize,
        h_local: usize,
        n_accept: usize,
    ) -> Result<()> {
        if n_accept == 0 || num_gdp == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_gdp_rollback_tree_all",
            ((h_local * 4) as u32, num_gdp as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(states_all)
                .v(log_alpha_all)
                .v(log_sk_all)
                .v(log_delta_all)
                .v(path_nodes)
                .v(num_gdp as i32)
                .v(h_local as i32)
                .v(n_accept as i32)
                .v(i32::from(Self::global_gdp_state_fp16())),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_commit_journal_batched(
        &self,
        state_ptrs: u64,
        log_alpha_all: u64,
        log_sk_all: u64,
        log_delta_all: u64,
        row_starts: u64,
        row_accepts: u64,
        batch_b: usize,
        num_gdp: usize,
        h_local: usize,
    ) -> Result<()> {
        if batch_b == 0 || num_gdp == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_gdp_commit_journal_batched",
            ((h_local * 4) as u32, num_gdp as u32, batch_b as u32),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(state_ptrs)
                .v(log_alpha_all)
                .v(log_sk_all)
                .v(log_delta_all)
                .v(row_starts)
                .v(row_accepts)
                .v(batch_b as i32)
                .v(num_gdp as i32)
                .v(h_local as i32)
                .v(i32::from(Self::global_gdp_state_fp16())),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_rollback_conv_all(
        &self,
        q_dst: u64,
        k_dst: u64,
        v_dst: u64,
        q_snap: u64,
        k_snap: u64,
        v_snap: u64,
        num_gdp: usize,
        hn: usize,
        snap_step: usize,
    ) -> Result<()> {
        let g_vecs = (hn * 704) / 4;
        self.launch(
            "nemochonk_gdp_rollback_conv_all",
            (g_vecs.div_ceil(256) as u32, num_gdp as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(q_dst)
                .v(k_dst)
                .v(v_dst)
                .v(q_snap)
                .v(k_snap)
                .v(v_snap)
                .v(num_gdp as i32)
                .v(hn as i32)
                .v(snap_step as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_commit_conv_batched(
        &self,
        q_ptrs: u64,
        k_ptrs: u64,
        v_ptrs: u64,
        q_snap: u64,
        k_snap: u64,
        v_snap: u64,
        row_starts: u64,
        row_accepts: u64,
        batch_b: usize,
        num_gdp: usize,
        hn: usize,
    ) -> Result<()> {
        if batch_b == 0 || num_gdp == 0 {
            return Ok(());
        }
        let g_vecs = (hn * 704) / 4;
        self.launch(
            "nemochonk_gdp_commit_conv_batched",
            (g_vecs.div_ceil(256) as u32, num_gdp as u32, batch_b as u32),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(q_ptrs)
                .v(k_ptrs)
                .v(v_ptrs)
                .v(q_snap)
                .v(k_snap)
                .v(v_snap)
                .v(row_starts)
                .v(row_accepts)
                .v(batch_b as i32)
                .v(num_gdp as i32)
                .v(hn as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn frontier_record_gdp(
        &self,
        qkvz: u64,
        ab: u64,
        ring: u64,
        pos_ptr: u64,
        pos_imm: usize,
        ring_cap: usize,
        m: usize,
        hn: usize,
    ) -> Result<()> {
        if m == 0 || ring == 0 || hn == 0 {
            return Ok(());
        }
        let blocks = m.min(ring_cap).min(1024).max(1) as u32;
        self.launch(
            "nemochonk_frontier_record_gdp",
            (blocks, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(qkvz)
                .v(ab)
                .v(ring)
                .v(pos_ptr)
                .v(pos_imm as i32)
                .v(ring_cap as i32)
                .v(m as i32)
                .v(hn as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn frontier_record_gdp_batched(
        &self,
        qkvz: u64,
        ab: u64,
        ring_ptrs: u64,
        row_lane: u64,
        row_pos: u64,
        ring_cap: usize,
        m_tot: usize,
        hn: usize,
    ) -> Result<()> {
        if m_tot == 0 || ring_ptrs == 0 || hn == 0 {
            return Ok(());
        }
        let blocks = m_tot.min(1024).max(1) as u32;
        self.launch(
            "nemochonk_frontier_record_gdp_batched",
            (blocks, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(qkvz)
                .v(ab)
                .v(ring_ptrs)
                .v(row_lane)
                .v(row_pos)
                .v(ring_cap as i32)
                .v(m_tot as i32)
                .v(hn as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn frontier_unpack_gdp(
        &self,
        ring: u64,
        qkvz_out: u64,
        ab_out: u64,
        ring_cap: usize,
        pos0: usize,
        m: usize,
        hn: usize,
    ) -> Result<()> {
        if m == 0 || ring == 0 || hn == 0 {
            return Ok(());
        }
        let blocks = m.min(1024).max(1) as u32;
        self.launch(
            "nemochonk_frontier_unpack_gdp",
            (blocks, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(ring)
                .v(qkvz_out)
                .v(ab_out)
                .v(ring_cap as i32)
                .v(pos0 as i32)
                .v(m as i32)
                .v(hn as i32),
        )
    }

    // ---- DSA MQA Attention --------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_kv_write(
        &self,
        k_in: u64,
        v_in: u64,
        k_idx_in: u64,
        kv_cache: u64,
        idx_k_cache: u64,
        pos_ptr: u64,
        m: usize,
        start_pos: usize,
        kv_mode: i32,
        k_stride: usize,
        v_stride: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_kv_write",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(k_in)
                .v(v_in)
                .v(k_idx_in)
                .v(kv_cache)
                .v(idx_k_cache)
                .v(pos_ptr)
                .v(m as i32)
                .v(start_pos as i32)
                .v(kv_mode)
                .v(k_stride as i32)
                .v(v_stride as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_prep_q(
        &self,
        q_in: u64,
        w_proj: u64,
        q_fp8: u64,
        w_eff: u64,
        m: usize,
        n_i: usize,
        inv_sqrt_dim_heads: f32,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_idx_prep_q",
            ((m * n_i) as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_in)
                .v(w_proj)
                .v(q_fp8)
                .v(w_eff)
                .v(m as i32)
                .v(n_i as i32)
                .v(inv_sqrt_dim_heads),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_cache: u64,
        scores: u64,
        hist_g: u64,
        pos_ptr: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        s_len: usize,
        s_stride: usize,
    ) -> Result<()> {
        self.dsa_idx_score_opt_tree(
            q_fp8, w_eff, idx_k_cache, scores, hist_g, pos_ptr, m, n_i, start_pos, s_len, s_stride, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_opt_tree(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_cache: u64,
        scores: u64,
        hist_g: u64,
        pos_ptr: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        s_len: usize,
        s_stride: usize,
        tree_anc_mask: u64,
    ) -> Result<()> {
        let tc_heads = n_i == 4 || n_i == 8 || n_i == 16;
        let can_tc = tc_heads && (pos_ptr != 0 || s_len >= 64);
        if can_tc && m >= 2 {
            if pos_ptr == 0 && tree_anc_mask == 0 {
                return self.dsa_idx_score_tc_wide(
                    q_fp8, w_eff, idx_k_cache, scores, hist_g, m, n_i, start_pos, s_len, s_stride,
                );
            }
            return self.dsa_idx_score_tc_wide_tree(
                q_fp8, w_eff, idx_k_cache, scores, hist_g, pos_ptr, m, n_i, start_pos, s_len,
                s_stride, tree_anc_mask,
            );
        }
        if can_tc {
            return self.dsa_idx_score_tc_opt_tree(
                q_fp8, w_eff, idx_k_cache, scores, hist_g, pos_ptr, m, n_i, start_pos, s_len,
                s_stride, tree_anc_mask,
            );
        }
        self.dsa_idx_score_scalar_opt_tree(
            q_fp8, w_eff, idx_k_cache, scores, hist_g, pos_ptr, m, n_i, start_pos, s_len, s_stride,
            tree_anc_mask,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_scalar_opt_tree(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_cache: u64,
        scores: u64,
        hist_g: u64,
        pos_ptr: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        s_len: usize,
        s_stride: usize,
        tree_anc_mask: u64,
    ) -> Result<()> {
        let kname = if tree_anc_mask != 0 {
            "nemochonk_dsa_idx_score_tree"
        } else {
            "nemochonk_dsa_idx_score"
        };
        let sms = crate::gpu::device_sm_count().max(1);
        let gx = if pos_ptr != 0 {
            (sms * 4).clamp(1, 256) as u32
        } else {
            s_len.saturating_sub(start_pos).div_ceil(256).max(1) as u32
        };
        let mut args = KArgs::new();
        args.v(q_fp8)
            .v(w_eff)
            .v(idx_k_cache)
            .v(scores)
            .v(hist_g)
            .v(pos_ptr)
            .v(m as i32)
            .v(n_i as i32)
            .v(start_pos as i32)
            .v(s_len as i32)
            .v(s_stride as i32);
        if tree_anc_mask != 0 {
            args.v(tree_anc_mask);
        }
        self.launch(kname, (gx, m as u32, 1), (256, 1, 1), 0, &mut args)
    }

    pub fn dsa_idx_score_scalar(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_cache: u64,
        scores: u64,
        hist_g: u64,
        pos_ptr: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        s_len: usize,
        s_stride: usize,
    ) -> Result<()> {
        self.dsa_idx_score_scalar_opt_tree(
            q_fp8, w_eff, idx_k_cache, scores, hist_g, pos_ptr, m, n_i, start_pos, s_len, s_stride, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_tc_opt_tree(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_cache: u64,
        scores: u64,
        hist_g: u64,
        pos_ptr: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        s_len: usize,
        s_stride: usize,
        tree_anc_mask: u64,
    ) -> Result<()> {
        let q_per_cta = match n_i {
            4 => 4usize,
            8 => 2usize,
            _ => 1usize,
        };
        let sms = crate::gpu::device_sm_count().max(1);
        let gy = m.div_ceil(q_per_cta) as u32;
        let gx = if pos_ptr != 0 {
            (sms * 6).div_ceil(gy as usize).clamp(1, 256) as u32
        } else {
            s_len.div_ceil(64).clamp(1, 256) as u32
        };
        let kname = if tree_anc_mask != 0 {
            "nemochonk_dsa_idx_score_tc_tree"
        } else {
            "nemochonk_dsa_idx_score_tc"
        };
        let mut args = KArgs::new();
        args.v(q_fp8)
            .v(w_eff)
            .v(idx_k_cache)
            .v(scores)
            .v(hist_g)
            .v(pos_ptr)
            .v(m as i32)
            .v(n_i as i32)
            .v(start_pos as i32)
            .v(s_len as i32)
            .v(s_stride as i32);
        if tree_anc_mask != 0 {
            args.v(tree_anc_mask);
        }
        self.launch(kname, (gx, gy, 1), (128, 1, 1), 0, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_tc(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_cache: u64,
        scores: u64,
        hist_g: u64,
        pos_ptr: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        s_len: usize,
        s_stride: usize,
    ) -> Result<()> {
        self.dsa_idx_score_tc_opt_tree(
            q_fp8, w_eff, idx_k_cache, scores, hist_g, pos_ptr, m, n_i, start_pos, s_len, s_stride, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_tc_wide(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_cache: u64,
        scores: u64,
        hist_g: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        s_len: usize,
        s_stride: usize,
    ) -> Result<()> {
        let hg = hist_g;
        let name = match n_i {
            4 => "nemochonk_dsa_idx_score_tc_wide_h4",
            8 => "nemochonk_dsa_idx_score_tc_wide_h8",
            _ => "nemochonk_dsa_idx_score_tc_wide_h16",
        };
        let sms = crate::gpu::device_sm_count().max(1);
        let gy = m.div_ceil(16) as u32;
        let k_tiles = s_len.div_ceil(64).max(1);
        let gx = k_tiles.min((sms * 10).div_ceil(gy as usize).max(1)).max(1) as u32;
        self.launch(
            name,
            (gx, gy, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(idx_k_cache)
                .v(scores)
                .v(hg)
                .v(m as i32)
                .v(start_pos as i32)
                .v(s_len as i32)
                .v(s_stride as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_tc_wide_tree(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_cache: u64,
        scores: u64,
        hist_g: u64,
        pos_ptr: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        s_len: usize,
        s_stride: usize,
        tree_anc_mask: u64,
    ) -> Result<()> {
        let name = match n_i {
            4 => "nemochonk_dsa_idx_score_tc_wide_tree_h4",
            8 => "nemochonk_dsa_idx_score_tc_wide_tree_h8",
            _ => "nemochonk_dsa_idx_score_tc_wide_tree_h16",
        };
        let sms = crate::gpu::device_sm_count().max(1);
        let gy = m.div_ceil(16) as u32;
        let k_tiles = s_len.div_ceil(64).max(1);
        let gx = if pos_ptr != 0 {
            (sms * 6).div_ceil(gy as usize).clamp(1, 256) as u32
        } else {
            k_tiles.min((sms * 10).div_ceil(gy as usize).max(1)).max(1) as u32
        };
        self.launch(
            name,
            (gx, gy, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(idx_k_cache)
                .v(scores)
                .v(hist_g)
                .v(pos_ptr)
                .v(m as i32)
                .v(start_pos as i32)
                .v(s_len as i32)
                .v(s_stride as i32)
                .v(tree_anc_mask),
        )
    }

    /// ST-ATTN-027 windowed FP8 TC Indexer scoring over `[win_k0 .. win_k1)` into bounded L2 scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_tc_wide_win(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_cache: u64,
        win_scores: u64,
        hist_g: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        win_k0: usize,
        win_k1: usize,
        win_stride: usize,
    ) -> Result<()> {
        let name = match n_i {
            4 => "nemochonk_dsa_idx_score_tc_wide_win_h4",
            8 => "nemochonk_dsa_idx_score_tc_wide_win_h8",
            _ => "nemochonk_dsa_idx_score_tc_wide_win_h16",
        };
        let sms = crate::gpu::device_sm_count().max(1);
        let gy = m.div_ceil(16).max(1) as u32;
        let k_tiles = win_k1.saturating_sub(win_k0).div_ceil(64).max(1);
        let gx = k_tiles.min((sms * 10).div_ceil(gy as usize).max(1)).max(1) as u32;
        self.launch(
            name,
            (gx, gy, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(idx_k_cache)
                .v(win_scores)
                .v(hist_g)
                .v(m as i32)
                .v(start_pos as i32)
                .v(win_k0 as i32)
                .v(win_k1 as i32)
                .v(win_stride as i32),
        )
    }

    /// ST-ATTN-027 bounded-SMEM window radix select + exact global-index associative Top-K merge.
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_stream_select_merge(
        &self,
        win_scores: u64,
        hist_g: u64,
        acc_vals: u64,
        acc_idx: u64,
        out_topk: u64,
        m: usize,
        start_pos: usize,
        win_k0: usize,
        win_k1: usize,
        win_stride: usize,
        topk: usize,
        is_first: bool,
        is_last: bool,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_idx_stream_select_merge",
            (m as u32, 1, 1),
            (1024, 1, 1),
            0,
            KArgs::new()
                .v(win_scores)
                .v(hist_g)
                .v(acc_vals)
                .v(acc_idx)
                .v(out_topk)
                .v(m as i32)
                .v(start_pos as i32)
                .v(win_k0 as i32)
                .v(win_k1 as i32)
                .v(win_stride as i32)
                .v(topk as i32)
                .v(i32::from(is_first))
                .v(i32::from(is_last)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_tc_batched_lane(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_ptrs: u64,
        scores: u64,
        hist_g: u64,
        lane_starts: u64,
        lane_lens: u64,
        row_pos: u64,
        batch_b: usize,
        n_i: usize,
        topk: usize,
        s0_start: usize,
        max_slen: usize,
        s_stride: usize,
    ) -> Result<()> {
        let name = match n_i {
            4 => "nemochonk_dsa_idx_score_tc_batched_lane_h4",
            8 => "nemochonk_dsa_idx_score_tc_batched_lane_h8",
            _ => "nemochonk_dsa_idx_score_tc_batched_lane_h16",
        };
        let sms = crate::gpu::device_sm_count().max(1);
        let k_tiles = max_slen.div_ceil(64).max(1);
        let gx = k_tiles.min((sms * 6).div_ceil(batch_b.max(1)).max(1)).clamp(1, 256) as u32;
        self.launch(
            name,
            (gx, batch_b.max(1) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(idx_k_ptrs)
                .v(scores)
                .v(hist_g)
                .v(lane_starts)
                .v(lane_lens)
                .v(row_pos)
                .v(batch_b as i32)
                .v(topk as i32)
                .v(s0_start as i32)
                .v(s_stride as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_sparse_mqa_tc_opt_tree(
        &self,
        q: u64,
        kv_cache: u64,
        topk_idx: u64,
        out: u64,
        pos_ptr: u64,
        m: usize,
        n_heads_local: usize,
        start_pos: usize,
        topk: usize,
        kv_mode: i32,
        q_stride: usize,
        tree_anc_mask: u64,
    ) -> Result<()> {
        let gy = n_heads_local.div_ceil(16) as u32;
        let kname = if tree_anc_mask != 0 {
            "nemochonk_dsa_sparse_mqa_tc_tree"
        } else {
            "nemochonk_dsa_sparse_mqa_tc"
        };
        let mut args = KArgs::new();
        args.v(q)
            .v(kv_cache)
            .v(topk_idx)
            .v(out)
            .v(pos_ptr)
            .v(m as i32)
            .v(n_heads_local as i32)
            .v(start_pos as i32)
            .v(topk as i32)
            .v(kv_mode)
            .v(q_stride as i32);
        if tree_anc_mask != 0 {
            args.v(tree_anc_mask);
            self.launch(kname, (m as u32, gy, 1), (128, 1, 1), 0, &mut args)
        } else if Self::global_prefill_quant() && m >= 48 {
            self.launch("nemochonk_dsa_sparse_mqa_tc_bk32", (m as u32, gy, 1), (256, 1, 1), 0, &mut args)
        } else {
            self.launch(kname, (m as u32, gy, 1), (128, 1, 1), 0, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_sparse_mqa_tc(
        &self,
        q: u64,
        kv_cache: u64,
        topk_idx: u64,
        out: u64,
        pos_ptr: u64,
        m: usize,
        n_heads_local: usize,
        start_pos: usize,
        topk: usize,
        kv_mode: i32,
        q_stride: usize,
    ) -> Result<()> {
        self.dsa_sparse_mqa_tc_opt_tree(
            q, kv_cache, topk_idx, out, pos_ptr, m, n_heads_local, start_pos, topk, kv_mode, q_stride, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_tc_split_opt_tree(
        &self,
        q: u64,
        kv_cache: u64,
        topk_idx: u64,
        partial_out: u64,
        partial_m: u64,
        partial_l: u64,
        out: u64,
        pos_ptr: u64,
        m: usize,
        n_heads_local: usize,
        start_pos: usize,
        topk: usize,
        n_splits: usize,
        kv_mode: i32,
        q_stride: usize,
        tree_anc_mask: u64,
    ) -> Result<()> {
        let gz = n_heads_local.div_ceil(16) as u32;
        let kname = if tree_anc_mask != 0 {
            "nemochonk_dsa_mqa_tc_split_tree"
        } else {
            "nemochonk_dsa_mqa_tc_split"
        };
        let mut args = KArgs::new();
        args.v(q)
            .v(kv_cache)
            .v(topk_idx)
            .v(partial_out)
            .v(partial_m)
            .v(partial_l)
            .v(pos_ptr)
            .v(m as i32)
            .v(n_heads_local as i32)
            .v(start_pos as i32)
            .v(topk as i32)
            .v(n_splits as i32)
            .v(kv_mode)
            .v(q_stride as i32);
        if tree_anc_mask != 0 {
            args.v(tree_anc_mask);
        }
        self.launch(kname, (m as u32, n_splits as u32, gz), (128, 1, 1), 0, &mut args)?;
        self.launch(
            "nemochonk_dsa_mqa_attn_reduce",
            (n_heads_local as u32, m as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(out)
                .v(m as i32)
                .v(n_heads_local as i32)
                .v(n_splits as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_tc_split(
        &self,
        q: u64,
        kv_cache: u64,
        topk_idx: u64,
        partial_out: u64,
        partial_m: u64,
        partial_l: u64,
        out: u64,
        pos_ptr: u64,
        m: usize,
        n_heads_local: usize,
        start_pos: usize,
        topk: usize,
        n_splits: usize,
        kv_mode: i32,
        q_stride: usize,
    ) -> Result<()> {
        self.dsa_mqa_tc_split_opt_tree(
            q, kv_cache, topk_idx, partial_out, partial_m, partial_l, out, pos_ptr, m, n_heads_local,
            start_pos, topk, n_splits, kv_mode, q_stride, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_compact_tree_all(
        &self,
        kv_ptrs: u64,
        idx_k_ptrs: u64,
        path_nodes: u64,
        pre_pos: usize,
        n_accept: usize,
        kv_stride: usize,
        num_dsa: usize,
    ) -> Result<()> {
        if n_accept <= 1 || num_dsa == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_dsa_compact_tree_all",
            (1, num_dsa as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(kv_ptrs)
                .v(idx_k_ptrs)
                .v(path_nodes)
                .v(pre_pos as i32)
                .v(n_accept as i32)
                .v(kv_stride as i32)
                .v(num_dsa as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_kv_write_helix(
        &self,
        k_in: u64,
        v_in: u64,
        k_idx_in: u64,
        kv_cache: u64,
        idx_k_cache: u64,
        tree_stage: u64,
        pos_ptr: u64,
        m: usize,
        start_pos: usize,
        kv_mode: i32,
        k_stride: usize,
        v_stride: usize,
        kv_rank: usize,
        kv_world: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_kv_write_helix",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(k_in)
                .v(v_in)
                .v(k_idx_in)
                .v(kv_cache)
                .v(idx_k_cache)
                .v(tree_stage)
                .v(pos_ptr)
                .v(m as i32)
                .v(start_pos as i32)
                .v(kv_mode)
                .v(k_stride as i32)
                .v(v_stride as i32)
                .v(kv_rank as i32)
                .v(kv_world as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_kv_write_batched_helix(
        &self,
        k_in: u64,
        v_in: u64,
        k_idx_in: u64,
        kv_ptrs: u64,
        idx_k_ptrs: u64,
        row_lane: u64,
        row_pos: u64,
        m_tot: usize,
        kv_mode: i32,
        k_stride: usize,
        v_stride: usize,
        kv_rank: usize,
        kv_world: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_kv_write_batched_helix",
            (m_tot as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(k_in)
                .v(v_in)
                .v(k_idx_in)
                .v(kv_ptrs)
                .v(idx_k_ptrs)
                .v(row_lane)
                .v(row_pos)
                .v(m_tot as i32)
                .v(kv_mode)
                .v(k_stride as i32)
                .v(v_stride as i32)
                .v(kv_rank as i32)
                .v(kv_world as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_compact_tree_helix(
        &self,
        kv_ptrs: u64,
        idx_k_ptrs: u64,
        tree_stage_base: u64,
        stage_layer_stride: usize,
        path_nodes: u64,
        pre_pos: usize,
        n_accept: usize,
        kv_stride: usize,
        num_dsa: usize,
        kv_rank: usize,
        kv_world: usize,
    ) -> Result<()> {
        if n_accept <= 1 || num_dsa == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_dsa_compact_tree_helix",
            (1, num_dsa as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(kv_ptrs)
                .v(idx_k_ptrs)
                .v(tree_stage_base)
                .v(stage_layer_stride as i32)
                .v(path_nodes)
                .v(pre_pos as i32)
                .v(n_accept as i32)
                .v(kv_stride as i32)
                .v(num_dsa as i32)
                .v(kv_rank as i32)
                .v(kv_world as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_pack_q_hm(
        &self,
        q: u64,
        q_hm: u64,
        m: usize,
        nh_local: usize,
        h0: usize,
        q_stride: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_pack_q_hm",
            ((m * nh_local).div_ceil(8).max(1) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(q_hm)
                .v(m as i32)
                .v(nh_local as i32)
                .v(h0 as i32)
                .v(q_stride as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_helix_tc(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_cache: u64,
        scores: u64,
        hist_g: u64,
        pos_ptr: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        s_len: usize,
        s_stride: usize,
        kv_rank: usize,
        kv_world: usize,
        tree_anc_mask: u64,
    ) -> Result<()> {
        let q_per_cta = if n_i == 4 { 4 } else if n_i == 8 { 2 } else { 1 };
        let gy = m.div_ceil(q_per_cta) as u32;
        let sms = crate::gpu::device_sm_count().max(1);
        let gx = (sms * 6).div_ceil(gy.max(1) as usize).clamp(1, 256) as u32;
        self.launch(
            "nemochonk_dsa_idx_score_helix_tc",
            (gx, gy, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(idx_k_cache)
                .v(scores)
                .v(hist_g)
                .v(pos_ptr)
                .v(m as i32)
                .v(n_i as i32)
                .v(start_pos as i32)
                .v(s_len as i32)
                .v(s_stride as i32)
                .v(kv_rank as i32)
                .v(kv_world as i32)
                .v(tree_anc_mask),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_helix_tc_batched(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_ptrs: u64,
        scores: u64,
        hist_g: u64,
        row_lane: u64,
        row_pos: u64,
        m_tot: usize,
        n_i: usize,
        topk: usize,
        s_stride: usize,
        kv_rank: usize,
        kv_world: usize,
    ) -> Result<()> {
        let sms = crate::gpu::device_sm_count().max(1);
        let gx = (sms * 6).div_ceil(m_tot.max(1)).clamp(1, 256) as u32;
        self.launch(
            "nemochonk_dsa_idx_score_helix_tc_batched",
            (gx, m_tot as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(idx_k_ptrs)
                .v(scores)
                .v(hist_g)
                .v(row_lane)
                .v(row_pos)
                .v(m_tot as i32)
                .v(n_i as i32)
                .v(topk as i32)
                .v(s_stride as i32)
                .v(kv_rank as i32)
                .v(kv_world as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_select_topk_helix(
        &self,
        scores: u64,
        hist_g: u64,
        topk_idx: u64,
        pos_ptr: u64,
        row_pos: u64,
        m: usize,
        start_pos: usize,
        s_stride: usize,
        topk: usize,
        kv_rank: usize,
        kv_world: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_select_topk_helix",
            (m as u32, 1, 1),
            (1024, 1, 1),
            0,
            KArgs::new()
                .v(scores)
                .v(hist_g)
                .v(topk_idx)
                .v(pos_ptr)
                .v(row_pos)
                .v(m as i32)
                .v(start_pos as i32)
                .v(s_stride as i32)
                .v(topk as i32)
                .v(kv_rank as i32)
                .v(kv_world as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_helix_pack_topk(
        &self,
        scores: u64,
        local_topk_idx: u64,
        out_packed: u64,
        pos_ptr: u64,
        row_pos: u64,
        m: usize,
        start_pos: usize,
        s_stride: usize,
        topk: usize,
        kv_rank: usize,
        kv_world: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_helix_pack_topk",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(scores)
                .v(local_topk_idx)
                .v(out_packed)
                .v(pos_ptr)
                .v(row_pos)
                .v(m as i32)
                .v(start_pos as i32)
                .v(s_stride as i32)
                .v(topk as i32)
                .v(kv_rank as i32)
                .v(kv_world as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_helix_topk_merge(
        &self,
        gathered: u64,
        out_topk_idx: u64,
        out_ncand: u64,
        pos_ptr: u64,
        row_pos: u64,
        m: usize,
        start_pos: usize,
        topk: usize,
        kv_rank: usize,
        kv_world: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_helix_topk_merge",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(gathered)
                .v(out_topk_idx)
                .v(out_ncand)
                .v(pos_ptr)
                .v(row_pos)
                .v(m as i32)
                .v(start_pos as i32)
                .v(topk as i32)
                .v(kv_rank as i32)
                .v(kv_world as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_helix_split(
        &self,
        q_hm: u64,
        kv_cache: u64,
        topk_idx: u64,
        helix_ncand: u64,
        partial_out: u64,
        partial_m: u64,
        partial_l: u64,
        pos_ptr: u64,
        m: usize,
        n_heads_all: usize,
        start_pos: usize,
        topk: usize,
        n_splits: usize,
        kv_mode: i32,
        kv_rank: usize,
        kv_world: usize,
        tree_anc_mask: u64,
    ) -> Result<()> {
        let gz = n_heads_all.div_ceil(16) as u32;
        self.launch(
            "nemochonk_dsa_mqa_helix_split",
            (m as u32, n_splits as u32, gz),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_hm)
                .v(kv_cache)
                .v(topk_idx)
                .v(helix_ncand)
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(pos_ptr)
                .v(m as i32)
                .v(n_heads_all as i32)
                .v(start_pos as i32)
                .v(topk as i32)
                .v(n_splits as i32)
                .v(kv_mode)
                .v(kv_rank as i32)
                .v(kv_world as i32)
                .v(tree_anc_mask),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_helix_split_batched(
        &self,
        q_hm: u64,
        kv_ptrs: u64,
        topk_idx: u64,
        helix_ncand: u64,
        partial_out: u64,
        partial_m: u64,
        partial_l: u64,
        row_lane: u64,
        row_pos: u64,
        m_tot: usize,
        n_heads_all: usize,
        topk: usize,
        n_splits: usize,
        kv_mode: i32,
        kv_rank: usize,
        kv_world: usize,
    ) -> Result<()> {
        let gz = n_heads_all.div_ceil(16) as u32;
        self.launch(
            "nemochonk_dsa_mqa_helix_split_batched",
            (m_tot as u32, n_splits as u32, gz),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_hm)
                .v(kv_ptrs)
                .v(topk_idx)
                .v(helix_ncand)
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(row_lane)
                .v(row_pos)
                .v(m_tot as i32)
                .v(n_heads_all as i32)
                .v(topk as i32)
                .v(n_splits as i32)
                .v(kv_mode)
                .v(kv_rank as i32)
                .v(kv_world as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_helix_pack_oml(
        &self,
        partial_out: u64,
        partial_m: u64,
        partial_l: u64,
        a2a_src: u64,
        h_dst: u64,
        m: usize,
        h_all: usize,
        n_splits: usize,
        h_max: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_helix_pack_oml",
            (h_all as u32, m as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(a2a_src)
                .v(h_dst)
                .v(m as i32)
                .v(h_all as i32)
                .v(n_splits as i32)
                .v(h_max as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_helix_merge(
        &self,
        a2a_dst: u64,
        out: u64,
        m: usize,
        nh_local: usize,
        kv_world: usize,
        h_max: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_helix_merge",
            (nh_local as u32, m as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(a2a_dst)
                .v(out)
                .v(m as i32)
                .v(nh_local as i32)
                .v(kv_world as i32)
                .v(h_max as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_select_topk(
        &self,
        scores: u64,
        hist_g: u64,
        topk_idx: u64,
        pos_ptr: u64,
        m: usize,
        start_pos: usize,
        s_stride: usize,
        topk: usize,
    ) -> Result<()> {
        let approx_u8 = i32::from(
            m >= 64
                && pos_ptr == 0
                && Self::global_dsa_idx_u8()
                && !crate::numerics::numerics_bitwise(),
        );
        self.launch(
            "nemochonk_dsa_select_topk_hist",
            (m as u32, 1, 1),
            (1024, 1, 1),
            0,
            KArgs::new()
                .v(scores)
                .v(hist_g)
                .v(topk_idx)
                .v(pos_ptr)
                .v(0u64)
                .v(m as i32)
                .v(start_pos as i32)
                .v(s_stride as i32)
                .v(topk as i32)
                .v(approx_u8),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_attn(
        &self,
        q: u64,
        kv_cache: u64,
        topk_idx: u64,
        partial_out: u64,
        partial_m: u64,
        partial_l: u64,
        out: u64,
        pos_ptr: u64,
        m: usize,
        n_heads_local: usize,
        start_pos: usize,
        topk: usize,
        n_splits: usize,
        kv_mode: i32,
        q_stride: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_mqa_attn_split",
            (n_heads_local as u32, n_splits as u32, m as u32),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(kv_cache)
                .v(topk_idx)
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(pos_ptr)
                .v(m as i32)
                .v(n_heads_local as i32)
                .v(start_pos as i32)
                .v(topk as i32)
                .v(n_splits as i32)
                .v(kv_mode)
                .v(q_stride as i32),
        )?;
        self.launch(
            "nemochonk_dsa_mqa_attn_reduce",
            (n_heads_local as u32, m as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(out)
                .v(m as i32)
                .v(n_heads_local as i32)
                .v(n_splits as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_kv_write_batched(
        &self,
        k_in: u64,
        v_in: u64,
        k_idx_in: u64,
        kv_ptrs: u64,
        idx_k_ptrs: u64,
        row_lane: u64,
        row_pos: u64,
        m_tot: usize,
        kv_mode: i32,
        k_stride: usize,
        v_stride: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_kv_write_batched",
            (m_tot as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(k_in)
                .v(v_in)
                .v(k_idx_in)
                .v(kv_ptrs)
                .v(idx_k_ptrs)
                .v(row_lane)
                .v(row_pos)
                .v(m_tot as i32)
                .v(kv_mode)
                .v(k_stride as i32)
                .v(v_stride as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_tc_batched(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_ptrs: u64,
        scores: u64,
        hist_g: u64,
        row_lane: u64,
        row_pos: u64,
        m_tot: usize,
        n_i: usize,
        topk: usize,
        s0_start: usize,
        s_stride: usize,
        _zero_hist: bool,
    ) -> Result<()> {
        let sms = crate::gpu::device_sm_count().max(1);
        let gx = (sms * 6).div_ceil(m_tot.max(1)).clamp(1, 256) as u32;
        self.launch(
            "nemochonk_dsa_idx_score_tc_batched",
            (gx, m_tot as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(idx_k_ptrs)
                .v(scores)
                .v(hist_g)
                .v(row_lane)
                .v(row_pos)
                .v(m_tot as i32)
                .v(n_i as i32)
                .v(topk as i32)
                .v(s0_start as i32)
                .v(s_stride as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_tc_wide_shared(
        &self,
        q_fp8: u64,
        w_eff: u64,
        shared_single: u64,
        idx_k_ptrs: u64,
        scores: u64,
        hist_g: u64,
        row_pos: u64,
        m_tot: usize,
        n_i: usize,
        topk: usize,
        shared_len: usize,
        s_stride: usize,
    ) -> Result<()> {
        let name = match n_i {
            4 => "nemochonk_dsa_idx_score_tc_wide_shared_h4",
            8 => "nemochonk_dsa_idx_score_tc_wide_shared_h8",
            _ => "nemochonk_dsa_idx_score_tc_wide_shared_h16",
        };
        let sms = crate::gpu::device_sm_count().max(1);
        let gy = m_tot.div_ceil(16) as u32;
        let k_tiles = shared_len.div_ceil(64).max(1);
        let gx = k_tiles.min((sms * 10).div_ceil(gy as usize).max(1)).max(1) as u32;
        self.launch(
            name,
            (gx, gy, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(shared_single)
                .v(idx_k_ptrs)
                .v(scores)
                .v(hist_g)
                .v(row_pos)
                .v(m_tot as i32)
                .v(topk as i32)
                .v(shared_len as i32)
                .v(s_stride as i32),
        )
    }

    pub fn dsa_page_bounds_build_range(
        &self,
        idx_k_cache: u64,
        page_bounds: u64,
        first_page: usize,
        num_pages: usize,
        max_pages: usize,
    ) -> Result<()> {
        if num_pages == 0 || page_bounds == 0 || idx_k_cache == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_dsa_page_bounds_build",
            (num_pages as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(idx_k_cache)
                .v(page_bounds)
                .v(0u64)
                .v(0u64)
                .v(0u64)
                .v(0u64)
                .v(0u64)
                .v(first_page as i32)
                .v(max_pages as i32)
                .v(0i32)
                .v(0i32),
        )
    }

    pub fn dsa_page_bounds_build_dyn(
        &self,
        idx_k_cache: u64,
        page_bounds: u64,
        pos_ptr: u64,
        m: usize,
        max_pages: usize,
    ) -> Result<()> {
        if page_bounds == 0 || idx_k_cache == 0 || pos_ptr == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_dsa_page_bounds_build",
            (1, m.div_ceil(256) as u32 + 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(idx_k_cache)
                .v(page_bounds)
                .v(pos_ptr)
                .v(0u64)
                .v(0u64)
                .v(0u64)
                .v(0u64)
                .v(-1i32)
                .v(max_pages as i32)
                .v(m as i32)
                .v(1i32),
        )
    }

    pub fn dsa_page_bounds_build_batched(
        &self,
        idx_k_ptrs: u64,
        pb_ptrs: u64,
        row_starts: u64,
        row_pos: u64,
        m_tot: usize,
        batch_b: usize,
        max_pages: usize,
    ) -> Result<()> {
        if batch_b == 0 || idx_k_ptrs == 0 || pb_ptrs == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_dsa_page_bounds_build",
            (batch_b as u32, m_tot.div_ceil(256) as u32 + 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(0u64)
                .v(0u64)
                .v(0u64)
                .v(idx_k_ptrs)
                .v(pb_ptrs)
                .v(row_starts)
                .v(row_pos)
                .v(-1i32)
                .v(max_pages as i32)
                .v(m_tot as i32)
                .v(batch_b as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_page_ub(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_pb_single: u64,
        idx_pb_ptrs: u64,
        row_lane: u64,
        pos_ptr: u64,
        row_pos: u64,
        page_ub: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        topk: usize,
        max_pages: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_page_ub",
            (max_pages.div_ceil(4).max(1) as u32, m as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(idx_pb_single)
                .v(idx_pb_ptrs)
                .v(row_lane)
                .v(pos_ptr)
                .v(row_pos)
                .v(page_ub)
                .v(m as i32)
                .v(n_i as i32)
                .v(start_pos as i32)
                .v(topk as i32)
                .v(max_pages as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_page_pick_seeds(
        &self,
        page_ub: u64,
        pos_ptr: u64,
        row_pos: u64,
        seed_pages: u64,
        seed_mask: u64,
        m: usize,
        start_pos: usize,
        topk: usize,
        max_pages: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_page_pick_seeds",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(page_ub)
                .v(pos_ptr)
                .v(row_pos)
                .v(seed_pages)
                .v(seed_mask)
                .v(m as i32)
                .v(start_pos as i32)
                .v(topk as i32)
                .v(max_pages as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_tc_seeds(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_single: u64,
        idx_k_ptrs: u64,
        row_lane: u64,
        pos_ptr: u64,
        row_pos: u64,
        seed_pages: u64,
        scores: u64,
        seed_scores: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        topk: usize,
        s_stride: usize,
    ) -> Result<()> {
        let gx = (crate::nemochonk::model::scratch::DSA_N_SEED * 4) as u32;
        self.launch(
            "nemochonk_dsa_idx_score_tc_seeds",
            (gx, m as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(idx_k_single)
                .v(idx_k_ptrs)
                .v(row_lane)
                .v(pos_ptr)
                .v(row_pos)
                .v(seed_pages)
                .v(scores)
                .v(seed_scores)
                .v(m as i32)
                .v(n_i as i32)
                .v(start_pos as i32)
                .v(topk as i32)
                .v(s_stride as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_page_certify_prune(
        &self,
        seed_scores: u64,
        page_ub: u64,
        seed_mask: u64,
        pos_ptr: u64,
        row_pos: u64,
        page_state: u64,
        m: usize,
        start_pos: usize,
        max_pages: usize,
        topk: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_page_certify_prune",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(seed_scores)
                .v(page_ub)
                .v(seed_mask)
                .v(pos_ptr)
                .v(row_pos)
                .v(page_state)
                .v(m as i32)
                .v(start_pos as i32)
                .v(max_pages as i32)
                .v(topk as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_tc_pruned(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_single: u64,
        idx_k_ptrs: u64,
        row_lane: u64,
        pos_ptr: u64,
        row_pos: u64,
        page_state: u64,
        scores: u64,
        m: usize,
        n_i: usize,
        start_pos: usize,
        topk: usize,
        s_stride: usize,
        max_pages: usize,
    ) -> Result<()> {
        let sms = crate::gpu::device_sm_count().max(1);
        let gx = (sms * 6).div_ceil(m.max(1)).clamp(1, 256) as u32;
        self.launch(
            "nemochonk_dsa_idx_score_tc_pruned",
            (gx, m as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(idx_k_single)
                .v(idx_k_ptrs)
                .v(row_lane)
                .v(pos_ptr)
                .v(row_pos)
                .v(page_state)
                .v(scores)
                .v(m as i32)
                .v(n_i as i32)
                .v(start_pos as i32)
                .v(topk as i32)
                .v(s_stride as i32)
                .v(max_pages as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_select_topk_radix_pruned(
        &self,
        scores: u64,
        pos_ptr: u64,
        row_pos: u64,
        page_state: u64,
        out_indices: u64,
        m: usize,
        start_pos: usize,
        s_stride: usize,
        max_pages: usize,
        topk: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_select_topk_radix_pruned",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(scores)
                .v(pos_ptr)
                .v(row_pos)
                .v(page_state)
                .v(out_indices)
                .v(m as i32)
                .v(start_pos as i32)
                .v(s_stride as i32)
                .v(max_pages as i32)
                .v(topk as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_score_batched(
        &self,
        q_fp8: u64,
        w_eff: u64,
        idx_k_ptrs: u64,
        scores: u64,
        hist_g: u64,
        row_lane: u64,
        row_pos: u64,
        m_tot: usize,
        n_i: usize,
        topk: usize,
        max_slen: usize,
        s_stride: usize,
    ) -> Result<()> {
        let gx = max_slen.div_ceil(8).clamp(1, 256) as u32;
        self.launch(
            "nemochonk_dsa_idx_score_batched",
            (gx, m_tot as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(q_fp8)
                .v(w_eff)
                .v(idx_k_ptrs)
                .v(scores)
                .v(hist_g)
                .v(row_lane)
                .v(row_pos)
                .v(m_tot as i32)
                .v(n_i as i32)
                .v(topk as i32)
                .v(s_stride as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_select_topk_batched(
        &self,
        scores: u64,
        hist_g: u64,
        topk_idx: u64,
        row_pos: u64,
        m_tot: usize,
        s_stride: usize,
        topk: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_select_topk_hist",
            (m_tot as u32, 1, 1),
            (1024, 1, 1),
            0,
            KArgs::new()
                .v(scores)
                .v(hist_g)
                .v(topk_idx)
                .v(0u64)
                .v(row_pos)
                .v(m_tot as i32)
                .v(0i32)
                .v(s_stride as i32)
                .v(topk as i32)
                .v(0i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_tc_split_batched(
        &self,
        q: u64,
        kv_ptrs: u64,
        topk_idx: u64,
        partial_out: u64,
        partial_m: u64,
        partial_l: u64,
        out: u64,
        row_lane: u64,
        row_pos: u64,
        m_tot: usize,
        n_heads_local: usize,
        topk: usize,
        n_splits: usize,
        kv_mode: i32,
        q_stride: usize,
    ) -> Result<()> {
        let gz = n_heads_local.div_ceil(16) as u32;
        self.launch(
            "nemochonk_dsa_mqa_tc_split_batched",
            (m_tot as u32, n_splits as u32, gz),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(kv_ptrs)
                .v(topk_idx)
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(row_lane)
                .v(row_pos)
                .v(m_tot as i32)
                .v(n_heads_local as i32)
                .v(topk as i32)
                .v(n_splits as i32)
                .v(kv_mode)
                .v(q_stride as i32),
        )?;
        self.launch(
            "nemochonk_dsa_mqa_attn_reduce",
            (n_heads_local as u32, m_tot as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(out)
                .v(m_tot as i32)
                .v(n_heads_local as i32)
                .v(n_splits as i32),
        )
    }

    /// ST-ATTN-041 Hydragen dense shared-prefix `[0..shared_prefix)` + unique-suffix MQA.
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_hydragen_prefix_and_suf(
        &self,
        q: u64,
        kv_ptrs: u64,
        partial_out: u64,
        partial_m: u64,
        partial_l: u64,
        out: u64,
        row_lane: u64,
        row_pos: u64,
        m_tot: usize,
        n_heads_local: usize,
        shared_prefix: usize,
        n_pref_splits: usize,
        n_suf_splits: usize,
        kv_mode: i32,
        q_stride: usize,
    ) -> Result<()> {
        let n_tot_splits = n_pref_splits + n_suf_splits;
        let gx_pref = m_tot.div_ceil(16).max(1) as u32;
        self.launch(
            "nemochonk_dsa_mqa_hydragen_prefix",
            (gx_pref, n_pref_splits as u32, n_heads_local as u32),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(kv_ptrs)
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(m_tot as i32)
                .v(n_heads_local as i32)
                .v(shared_prefix as i32)
                .v(n_pref_splits as i32)
                .v(n_tot_splits as i32)
                .v(kv_mode)
                .v(q_stride as i32),
        )?;
        let gz = n_heads_local.div_ceil(16) as u32;
        self.launch(
            "nemochonk_dsa_mqa_tc_split_batched_suf",
            (m_tot as u32, n_suf_splits as u32, gz),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(kv_ptrs)
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(row_lane)
                .v(row_pos)
                .v(m_tot as i32)
                .v(n_heads_local as i32)
                .v(shared_prefix as i32)
                .v(n_pref_splits as i32)
                .v(n_suf_splits as i32)
                .v(kv_mode)
                .v(q_stride as i32),
        )?;
        self.launch(
            "nemochonk_dsa_mqa_attn_reduce",
            (n_heads_local as u32, m_tot as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(out)
                .v(m_tot as i32)
                .v(n_heads_local as i32)
                .v(n_tot_splits as i32),
        )
    }

    /// G=2 Union Sparse MQA + Cascade-DSA shared-prefix pair dedup (`n_heads_local <= 8`).
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_tc_split_union_g2(
        &self,
        q: u64,
        kv_single: u64,
        kv_ptrs: u64,
        topk_idx: u64,
        partial_out: u64,
        partial_m: u64,
        partial_l: u64,
        out: u64,
        pos_ptr: u64,
        row_lane: u64,
        row_pos: u64,
        m: usize,
        n_heads_local: usize,
        start_pos: usize,
        topk: usize,
        shared_prefix: usize,
        n_splits: usize,
        kv_mode: i32,
        q_stride: usize,
    ) -> Result<()> {
        let gx = m.div_ceil(2).max(1) as u32;
        self.launch(
            "nemochonk_dsa_mqa_tc_split_union_g2",
            (gx, n_splits as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(kv_single)
                .v(kv_ptrs)
                .v(topk_idx)
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(pos_ptr)
                .v(row_lane)
                .v(row_pos)
                .v(m as i32)
                .v(n_heads_local as i32)
                .v(start_pos as i32)
                .v(topk as i32)
                .v(shared_prefix as i32)
                .v(n_splits as i32)
                .v(kv_mode)
                .v(q_stride as i32),
        )?;
        self.launch(
            "nemochonk_dsa_mqa_attn_reduce",
            (n_heads_local as u32, m as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(out)
                .v(m as i32)
                .v(n_heads_local as i32)
                .v(n_splits as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_mqa_attn_batched(
        &self,
        q: u64,
        kv_ptrs: u64,
        topk_idx: u64,
        partial_out: u64,
        partial_m: u64,
        partial_l: u64,
        out: u64,
        row_lane: u64,
        row_pos: u64,
        m_tot: usize,
        n_heads_local: usize,
        topk: usize,
        n_splits: usize,
        kv_mode: i32,
        q_stride: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_dsa_mqa_attn_split_batched",
            (n_heads_local as u32, n_splits as u32, m_tot as u32),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(q)
                .v(kv_ptrs)
                .v(topk_idx)
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(row_lane)
                .v(row_pos)
                .v(m_tot as i32)
                .v(n_heads_local as i32)
                .v(topk as i32)
                .v(n_splits as i32)
                .v(kv_mode)
                .v(q_stride as i32),
        )?;
        self.launch(
            "nemochonk_dsa_mqa_attn_reduce",
            (n_heads_local as u32, m_tot as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(partial_out)
                .v(partial_m)
                .v(partial_l)
                .v(out)
                .v(m_tot as i32)
                .v(n_heads_local as i32)
                .v(n_splits as i32),
        )
    }

    // ---- LatentMoE Router, MXFP4, TFQ5, Combine + routed_expert_norm --------
    #[allow(clippy::too_many_arguments)]
    pub fn router_proj_f32(
        &self,
        x: u64,
        gate_w_t: u64,
        logits: u64,
        rows: usize,
        e: usize,
        h: usize,
    ) -> Result<()> {
        if (6..=32).contains(&rows) && !crate::numerics::numerics_bitwise() {
            return self.launch(
                "nemochonk_router_proj_tf32_tc",
                (e.div_ceil(64) as u32, rows.div_ceil(16) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(x)
                    .v(gate_w_t)
                    .v(logits)
                    .v(rows as i32)
                    .v(e as i32)
                    .v(h as i32),
            );
        }
        self.launch(
            "nemochonk_router_proj_f32",
            (e.div_ceil(8) as u32, rows.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(x)
                .v(gate_w_t)
                .v(logits)
                .v(rows as i32)
                .v(e as i32)
                .v(h as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_sigmoid_topk(
        &self,
        logits: u64,
        router_bias: u64,
        out_ids: u64,
        out_w: u64,
        rows: usize,
        e: usize,
        top_k: usize,
        routed_scale: f32,
        bias_mode: i32,
    ) -> Result<()> {
        self.router_sigmoid_topk_kmin(
            logits, router_bias, out_ids, out_w, rows, e, top_k, routed_scale, bias_mode, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_sigmoid_topk_kmin(
        &self,
        logits: u64,
        router_bias: u64,
        out_ids: u64,
        out_w: u64,
        rows: usize,
        e: usize,
        top_k: usize,
        routed_scale: f32,
        bias_mode: i32,
        k_min: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_router_sigmoid_topk",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(router_bias)
                .v(out_ids)
                .v(out_w)
                .v(rows as i32)
                .v(e as i32)
                .v(top_k as i32)
                .v(routed_scale)
                .v(bias_mode)
                .v(k_min as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_rankcast_prefill(
        &self,
        logits: u64,
        router_bias: u64,
        out_ids: u64,
        out_w: u64,
        rows: usize,
        e: usize,
        top_k: usize,
        routed_scale: f32,
        bias_mode: i32,
        ep_groups: usize,
        e_per_group: usize,
    ) -> Result<()> {
        if !self.ep_rankcast_prefill || ep_groups <= 1 || rows < 64 {
            return Ok(());
        }
        self.launch(
            "nemochonk_moe_router_rankcast_prefill",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(router_bias)
                .v(out_ids)
                .v(out_w)
                .v(rows as i32)
                .v(e as i32)
                .v(top_k as i32)
                .v(routed_scale)
                .v(bias_mode)
                .v(ep_groups as i32)
                .v(e_per_group as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_topk_and_plan_global(
        &self,
        logits: u64,
        router_bias: u64,
        out_ids: u64,
        out_w: u64,
        rows: usize,
        e: usize,
        top_k: usize,
        routed_scale: f32,
        bias_mode: i32,
        out_plan: u64,
        e_first: usize,
        n_local: usize,
        slot_of_e: u64,
        owner_of_e: u64,
        mirror_of_e: u64,
        route_local_slot: u64,
        my_rank: usize,
        world: usize,
        moe_budget: usize,
        moe_keep: usize,
        k_min: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_router_topk_and_plan_global",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(router_bias)
                .v(out_ids)
                .v(out_w)
                .v(rows as i32)
                .v(e as i32)
                .v(top_k as i32)
                .v(routed_scale)
                .v(bias_mode)
                .v(out_plan)
                .v(e_first as i32)
                .v(n_local as i32)
                .v(slot_of_e)
                .v(owner_of_e)
                .v(mirror_of_e)
                .v(route_local_slot)
                .v(my_rank as i32)
                .v(world as i32)
                .v(moe_budget as i32)
                .v(moe_keep as i32)
                .v(k_min as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mx_act_quant(
        &self,
        permuted: bool,
        x: u64,
        ldx: usize,
        rows: usize,
        k: usize,
        q: u64,
        ldq: usize,
        s: u64,
        lds: usize,
    ) -> Result<()> {
        let total_warps = rows * (k / 32);
        let name = if permuted {
            "nemochonk_mx_act_quant_p"
        } else {
            "nemochonk_mx_act_quant"
        };
        self.launch(
            name,
            (total_warps.div_ceil(8) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(x)
                .v(ldx as i32)
                .v(rows as i32)
                .v(k as i32)
                .v(q)
                .v(ldq as i32)
                .v(s)
                .v(lds as i32),
        )
    }

    pub fn mx_up_g(&self, mut args: NcMxUpArgs) -> Result<()> {
        let rows = args.rows as usize;
        let name = if rows <= 8 {
            "nemochonk_mx_up_g1"
        } else if rows <= 16 {
            "nemochonk_mx_up_g2"
        } else if rows <= 24 {
            "nemochonk_mx_up_g3"
        } else {
            "nemochonk_mx_up_g4"
        };
        let nitems = (rows * args.top_k as usize).min(args.n_local as usize) * (args.slice as usize / 32);
        let gx = nitems.clamp(1, 2048) as u32;
        self.launch_struct(name, (gx, 1, 1), (64, 1, 1), 0, &mut args)
    }

    pub fn mx_down_g(&self, mut args: NcMxDownArgs) -> Result<()> {
        let rows = args.rows as usize;
        let name = if rows <= 8 {
            "nemochonk_mx_down_g1"
        } else if rows <= 16 {
            "nemochonk_mx_down_g2"
        } else if rows <= 24 {
            "nemochonk_mx_down_g3"
        } else {
            "nemochonk_mx_down_g4"
        };
        let n_jblocks = (args.dim as usize).div_ceil(32);
        let nitems = (rows * args.top_k as usize).min(args.n_local as usize) * n_jblocks;
        let gx = nitems.clamp(1, 2048) as u32;
        self.launch_struct(name, (gx, 1, 1), (64, 1, 1), 0, &mut args)
    }

    pub fn mx_plan_w(&self, mut args: NcMxPlanWArgs) -> Result<()> {
        self.launch_struct("nemochonk_mx_plan_w", (1, 1, 1), (256, 1, 1), 0, &mut args)
    }

    pub fn mx_up_w(&self, mut args: NcMxWideArgs, max_tiles: usize) -> Result<()> {
        let gx = (args.slice as usize).div_ceil(256) as u32 * 4;
        self.launch_struct(
            "nemochonk_mx_up_w",
            (gx, max_tiles.max(1).div_ceil(4) as u32, 1),
            (512, 1, 1),
            0,
            &mut args,
        )
    }

    pub fn mx_down_w(&self, mut args: NcMxWideArgs, max_tiles: usize) -> Result<()> {
        let gx = (args.dim as usize).div_ceil(256) as u32 * 4;
        self.launch_struct(
            "nemochonk_mx_down_w",
            (gx, max_tiles.max(1).div_ceil(4) as u32, 1),
            (512, 1, 1),
            0,
            &mut args,
        )
    }

    pub fn mx_down_w_col(&self, mut args: NcMxWideColArgs, max_tiles: usize) -> Result<()> {
        let gx = (args.dim as usize).div_ceil(256) as u32 * 4;
        self.launch_struct(
            "nemochonk_mx_down_w_col",
            (gx, max_tiles.max(1).div_ceil(4) as u32, 1),
            (512, 1, 1),
            0,
            &mut args,
        )
    }

    pub fn mx_up_g_bf16(&self, mut args: NcMxUpBf16Args) -> Result<()> {
        let rows = args.rows as usize;
        let name = if rows <= 8 {
            "nemochonk_mx_up_g_bf16_1"
        } else if rows <= 16 {
            "nemochonk_mx_up_g_bf16_2"
        } else if rows <= 24 {
            "nemochonk_mx_up_g_bf16_3"
        } else {
            "nemochonk_mx_up_g_bf16_4"
        };
        let nitems = (rows * args.top_k as usize).min(args.n_local as usize) * (args.slice as usize / 32);
        let gx = nitems.clamp(1, 2048) as u32;
        self.launch_struct(name, (gx, 1, 1), (64, 1, 1), 0, &mut args)
    }

    pub fn mx_up_bp_bf16(&self, mut args: NcMxUpBpArgs) -> Result<()> {
        let rows = args.rows as usize;
        let name = if rows <= 1 {
            "nemochonk_mx_up_bp_bf16_c1"
        } else if rows <= 4 {
            "nemochonk_mx_up_bp_bf16_c4"
        } else {
            "nemochonk_mx_up_bp_bf16_c8"
        };
        let max_dist = (rows * args.top_k as usize).min(512).max(1);
        let gx = (max_dist * (args.slice as usize / 32).max(1)) as u32;
        self.launch_struct(name, (gx, 1, 1), (256, 1, 1), 0, &mut args)
    }

    pub fn mx_down_col_det(&self, mut args: NcMxDownColArgs, max_dist: usize) -> Result<()> {
        let gy = (args.dim as usize).div_ceil(256).max(1) as u32;
        self.launch_struct(
            "nemochonk_mx_down_col_det",
            (max_dist.max(1) as u32, gy, 1),
            (256, 1, 1),
            0,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_w2_col_sparse(
        &self,
        w2_col: u64,
        alive_mask: u64,
        x_bf16: u64,
        y_ptr: u64,
        m: usize,
        k: usize,
        n: usize,
        out_f32: bool,
        add_inplace: bool,
    ) -> Result<()> {
        let (max_m, m_tag) = if m <= 1 {
            (1usize, "m1")
        } else if m <= 4 {
            (4usize, "m4")
        } else {
            (8usize, "m8")
        };
        let out_tag = if out_f32 && add_inplace {
            "f32_add"
        } else if out_f32 {
            "f32"
        } else {
            "bf16"
        };
        let kname = format!("nemochonk_dense_w2_col_sparse_{m_tag}_{out_tag}");
        let ntiles = n.div_ceil(128).max(1);
        let sms = crate::gpu::device_sm_count().max(1);
        let max_k_sp = (k / 256).max(1);
        let max_p_sp = (SPLITK_PART_FLOATS / (ntiles * max_m * 128).max(1)).max(1);
        let splits = (sms * 2)
            .div_ceil(ntiles)
            .min(max_k_sp)
            .min(max_p_sp)
            .clamp(1, 8);
        let splits = if splits > 1 && ntiles <= 65536 { splits } else { 1 };
        let part_ptr = self.splitk_part_ptr();
        let done_ptr = self.splitk_done_ptr();
        self.launch(
            &kname,
            (ntiles as u32, 1, splits as u32),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(w2_col)
                .v(alive_mask)
                .v(x_bf16)
                .v(y_ptr)
                .v(part_ptr)
                .v(done_ptr)
                .v(m as i32)
                .v(k as i32)
                .v(n as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_weighted_combine_f32(
        &self,
        route_out: u64,
        ids: u64,
        route_local_slot: u64,
        rw: u64,
        out_f32: u64,
        rows: usize,
        top_k: usize,
        d_lat: usize,
        e_first: usize,
        n_local: usize,
    ) -> Result<()> {
        let gx = if d_lat % 4 == 0 {
            (d_lat / 4).div_ceil(256) as u32
        } else {
            d_lat.div_ceil(256) as u32
        };
        self.launch(
            "nemochonk_moe_weighted_combine_f32",
            (gx, rows as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(route_out)
                .v(ids)
                .v(route_local_slot)
                .v(rw)
                .v(out_f32)
                .v(rows as i32)
                .v(top_k as i32)
                .v(d_lat as i32)
                .v(e_first as i32)
                .v(n_local as i32),
        )
    }

    pub fn rmsnorm_f32_to_bf16(
        &self,
        src: u64,
        weight: u64,
        dst: u64,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        self.launch(
            "nemochonk_rmsnorm_f32_to_bf16",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(src).v(weight).v(dst).v(rows as i32).v(d as i32).v(eps),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_rmsnorm_bf16(
        &self,
        route_out: u64,
        rw: u64,
        weight: u64,
        dst_bf16: u64,
        rows: usize,
        top_k: usize,
        d_lat: usize,
        eps: f32,
    ) -> Result<()> {
        self.launch(
            "nemochonk_moe_combine_rmsnorm_bf16",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(route_out)
                .v(rw)
                .v(weight)
                .v(dst_bf16)
                .v(rows as i32)
                .v(top_k as i32)
                .v(d_lat as i32)
                .v(eps),
        )
    }

    // ---- TFQ5 v5 MoE --------------------------------------------------------
    pub fn tfq5_prep_up_x(&self, mut args: NcTfq5PrepUpXArgs, max_dist: usize) -> Result<()> {
        let nbc = (args.hidden as usize / 128) as u32;
        self.launch_struct(
            "nemochonk_tfq5_prep_up_x",
            (max_dist.max(1) as u32, nbc, 1),
            (256, 1, 1),
            0,
            &mut args,
        )
    }

    fn launch_tfq5_sk2_epilogue<T>(
        &self,
        name: &str,
        mut part_arg: u64,
        args: &mut T,
        max_dist: usize,
        nbr: usize,
    ) -> Result<()> {
        let mut ep_ptrs: [*mut c_void; 2] = [
            &mut part_arg as *mut u64 as *mut c_void,
            args as *mut T as *mut c_void,
        ];
        let f_ep = self.ptx.func(name)?;
        self.ptx.bind_ctx()?;
        unsafe {
            result::launch_kernel(
                f_ep,
                (max_dist.max(1) as u32, nbr as u32, 1),
                (32, 1, 1),
                0,
                self.cur_stream(),
                &mut ep_ptrs,
            )
            .map_err(|e| anyhow!("launch {name} failed: {e:?}"))
        }
    }

    pub fn tfq5_up_g(
        &self,
        mut args: NcTfq5UpArgs,
        max_dist: usize,
        m: usize,
        fold_x: bool,
        sk2_part: Option<u64>,
    ) -> Result<()> {
        let nbr = args.moe_ns as usize / 128;
        let nbc = args.hidden as usize / 128;
        let allow_sk2 = match crate::opts::var(crate::opt!("tfq5-sk")).as_deref() {
            Ok("1") => false,
            Ok("2") => true,
            _ => m <= 8 && nbr <= 4,
        };
        let sms = crate::gpu::device_sm_count().max(1);
        let z_splits = if sms > 64 && allow_sk2 && m <= 8 && nbc >= 4 {
            (sms / (max_dist.max(1) * nbr).max(1)).clamp(2, 4).min(nbc / 2).max(2)
        } else {
            2
        };
        if allow_sk2 && m <= 8 && nbc >= 2 {
            if let Some(part_ptr) = sk2_part {
                let kname = if fold_x {
                    "nemochonk_tfq5_up_g1_fold_sk2"
                } else {
                    "nemochonk_tfq5_up_g1_sk2"
                };
                let mut a_sk = args;
                a_sk.act_rot = part_ptr;
                self.launch_struct(
                    kname,
                    (max_dist.max(1) as u32, nbr as u32, z_splits as u32),
                    (256, 1, 1),
                    0,
                    &mut a_sk,
                )?;
                if z_splits == 2 {
                    return self.launch_tfq5_sk2_epilogue(
                        "nemochonk_tfq5_up_sk2_epilogue",
                        part_ptr,
                        &mut args,
                        max_dist,
                        nbr,
                    );
                }
                let mut pa = part_ptr;
                let mut zs_i32 = z_splits as i32;
                let mut ep_ptrs: [*mut c_void; 3] = [
                    &mut pa as *mut u64 as *mut c_void,
                    &mut args as *mut NcTfq5UpArgs as *mut c_void,
                    &mut zs_i32 as *mut i32 as *mut c_void,
                ];
                let f_ep = self.ptx.func("nemochonk_tfq5_up_skn_epilogue")?;
                self.ptx.bind_ctx()?;
                return unsafe {
                    result::launch_kernel(
                        f_ep,
                        (max_dist.max(1) as u32, nbr as u32, 1),
                        (32, 1, 1),
                        0,
                        self.cur_stream(),
                        &mut ep_ptrs,
                    )
                    .map_err(|e| anyhow!("launch nemochonk_tfq5_up_skn_epilogue failed: {e:?}"))
                };
            }
        }
        if fold_x {
            return self.launch_struct(
                "nemochonk_tfq5_up_g1_fold",
                (max_dist.max(1) as u32, nbr as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            );
        }
        let (name, gy) = if nbr >= 8 {
            ("nemochonk_tfq5_up_g2", nbr.div_ceil(2) as u32)
        } else {
            ("nemochonk_tfq5_up_g1", nbr as u32)
        };
        self.launch_struct(name, (max_dist.max(1) as u32, gy, 1), (256, 1, 1), 0, &mut args)
    }

    pub fn tfq5_down_g(
        &self,
        mut args: NcTfq5DownArgs,
        max_dist: usize,
        m: usize,
        sk2_part: Option<u64>,
    ) -> Result<()> {
        let nbr = args.hidden as usize / 128;
        let nbc = args.moe_ns as usize / 128;
        let allow_sk2 = match crate::opts::var(crate::opt!("tfq5-sk")).as_deref() {
            Ok("1") => false,
            Ok("2") => true,
            _ => m <= 8 && nbr <= 8,
        };
        let sms = crate::gpu::device_sm_count().max(1);
        let z_splits = if sms > 64 && allow_sk2 && m <= 8 && nbc >= 4 {
            (sms / (max_dist.max(1) * nbr).max(1)).clamp(2, 4).min(nbc / 2).max(2)
        } else {
            2
        };
        if allow_sk2 && m <= 8 && nbc >= 2 {
            if let Some(part_ptr) = sk2_part {
                let mut a_sk = args;
                a_sk.route_out = part_ptr;
                self.launch_struct(
                    "nemochonk_tfq5_down_g1_sk2",
                    (max_dist.max(1) as u32, nbr as u32, z_splits as u32),
                    (256, 1, 1),
                    0,
                    &mut a_sk,
                )?;
                if z_splits == 2 {
                    return self.launch_tfq5_sk2_epilogue(
                        "nemochonk_tfq5_down_sk2_epilogue",
                        part_ptr,
                        &mut args,
                        max_dist,
                        nbr,
                    );
                }
                let mut pa = part_ptr;
                let mut zs_i32 = z_splits as i32;
                let mut ep_ptrs: [*mut c_void; 3] = [
                    &mut pa as *mut u64 as *mut c_void,
                    &mut args as *mut NcTfq5DownArgs as *mut c_void,
                    &mut zs_i32 as *mut i32 as *mut c_void,
                ];
                let f_ep = self.ptx.func("nemochonk_tfq5_down_skn_epilogue")?;
                self.ptx.bind_ctx()?;
                return unsafe {
                    result::launch_kernel(
                        f_ep,
                        (max_dist.max(1) as u32, nbr as u32, 1),
                        (32, 1, 1),
                        0,
                        self.cur_stream(),
                        &mut ep_ptrs,
                    )
                    .map_err(|e| anyhow!("launch nemochonk_tfq5_down_skn_epilogue failed: {e:?}"))
                };
            }
        }
        let (name, gy) = if nbr >= 8 {
            ("nemochonk_tfq5_down_g2", nbr.div_ceil(2) as u32)
        } else {
            ("nemochonk_tfq5_down_g1", nbr as u32)
        };
        self.launch_struct(name, (max_dist.max(1) as u32, gy, 1), (256, 1, 1), 0, &mut args)
    }

    pub fn tfq5_up_w(&self, mut args: NcTfq5WideArgs, max_tiles: usize, use_fp8: bool) -> Result<()> {
        let name = if use_fp8 {
            "nemochonk_tfq5_up_w_fp8"
        } else {
            "nemochonk_tfq5_up_w_fp16"
        };
        let gx = (args.n_out as usize / 128) as u32;
        self.launch_struct(
            name,
            (gx, max_tiles.max(1) as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )
    }

    pub fn tfq5_down_w(&self, mut args: NcTfq5WideArgs, max_tiles: usize, use_fp8: bool) -> Result<()> {
        let nbr = args.n_out as usize / 128;
        let (name, gx) = if use_fp8 && nbr >= 2 && (nbr % 2 == 0) {
            ("nemochonk_tfq5_down_w_fp8_nb2", (nbr / 2) as u32)
        } else if use_fp8 {
            ("nemochonk_tfq5_down_w_fp8", nbr as u32)
        } else {
            ("nemochonk_tfq5_down_w_fp16", nbr as u32)
        };
        self.launch_struct(
            name,
            (gx, max_tiles.max(1) as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )
    }

    pub fn tfq5_tier_doorbell(
        &self,
        doorbell_dev: u64,
        plan: u64,
        up_word_offs: u64,
        dn_word_offs: u64,
        layer_id: u32,
        e_local: u32,
    ) -> Result<()> {
        self.launch(
            "nemochonk_tfq5_tier_doorbell",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(doorbell_dev)
                .v(plan)
                .v(up_word_offs)
                .v(dn_word_offs)
                .v(layer_id)
                .v(e_local),
        )
    }

    pub fn tfq5_tier_prefetch(
        &self,
        doorbell_dev: u64,
        ids: u64,
        total_pairs: i32,
        layer_id: u32,
        e_base: i32,
        e_local: u32,
    ) -> Result<()> {
        self.launch(
            "nemochonk_tfq5_tier_prefetch",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(doorbell_dev)
                .v(ids)
                .v(total_pairs)
                .v(layer_id)
                .v(e_base)
                .v(e_local),
        )
    }

    // ---- FP32 Logits sampling / schema / top-64 / log-softmax ---------------
    pub fn apply_schema_mask_f32(
        &self,
        logits: u64,
        bitmask: u64,
        row_stride: usize,
        v: usize,
        row_idx: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_apply_schema_mask_f32",
            (v.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(bitmask)
                .v(row_stride as i32)
                .v(v as i32)
                .v(row_idx as i32),
        )
    }

    pub fn mask_token_ids_f32(
        &self,
        logits: u64,
        ids_dev: u64,
        n_ids: usize,
        row_stride: usize,
        row_idx: usize,
    ) -> Result<()> {
        if n_ids == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_mask_token_ids_f32",
            (n_ids.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(ids_dev)
                .v(n_ids as i32)
                .v(row_stride as i32)
                .v(row_idx as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn argmax_f32(
        &self,
        logits: u64,
        out_ids: u64,
        out_vals: u64,
        m: usize,
        v: usize,
        id_offset: usize,
        ar_pack_dst: u64,
    ) -> Result<()> {
        self.launch(
            "nemochonk_argmax_f32",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(out_ids)
                .v(out_vals)
                .v(m as i32)
                .v(v as i32)
                .v(id_offset as i32)
                .v(ar_pack_dst),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn topk64_f32(
        &self,
        logits: u64,
        out_ids: u64,
        out_vals: u64,
        m: usize,
        v: usize,
        k: usize,
        id_offset: usize,
        ar_pack_dst: u64,
    ) -> Result<()> {
        self.launch(
            "nemochonk_topk64_f32",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(out_ids)
                .v(out_vals)
                .v(m as i32)
                .v(v as i32)
                .v(k as i32)
                .v(id_offset as i32)
                .v(ar_pack_dst),
        )
    }

    pub fn log_softmax_stats_f32(
        &self,
        logits: u64,
        out_max: u64,
        out_lse: u64,
        m: usize,
        v: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_log_softmax_stats_f32",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(out_max)
                .v(out_lse)
                .v(m as i32)
                .v(v as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn log_softmax_stats_mb_f32(
        &self,
        logits: u64,
        out_max: u64,
        out_lse: u64,
        m: usize,
        v: usize,
        nb: usize,
        part_max: u64,
        part_se: u64,
        cnt: u64,
    ) -> Result<()> {
        let n_blk = nb.clamp(1, 8);
        self.launch(
            "nemochonk_log_softmax_stats_mb_f32",
            (n_blk as u32, m as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(out_max)
                .v(out_lse)
                .v(m as i32)
                .v(v as i32)
                .v(part_max)
                .v(part_se)
                .v(cnt),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_schema_mask_batch_f32(
        &self,
        logits: u64,
        words: u64,
        row_mask_idx: u64,
        rows: usize,
        row_stride: usize,
        v: usize,
        nw: usize,
    ) -> Result<()> {
        if rows == 0 || v == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_apply_schema_mask_batch_f32",
            (v.div_ceil(256) as u32, rows as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(words)
                .v(row_mask_idx)
                .v(rows as i32)
                .v(row_stride as i32)
                .v(v as i32)
                .v(nw as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mask_token_ids_batch_f32(
        &self,
        logits: u64,
        ids_dev: u64,
        row_flags: u64,
        n_ids: usize,
        row_stride: usize,
        rows: usize,
    ) -> Result<()> {
        if rows == 0 || n_ids == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_mask_token_ids_batch_f32",
            (n_ids.div_ceil(256) as u32, rows as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(ids_dev)
                .v(row_flags)
                .v(n_ids as i32)
                .v(row_stride as i32)
                .v(rows as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn argmax_mb_f32(
        &self,
        logits: u64,
        out_ids: u64,
        out_vals: u64,
        m: usize,
        v: usize,
        nb: usize,
        id_offset: usize,
        ar_pack_dst: u64,
        part_key: u64,
        part_val: u64,
        cnt: u64,
    ) -> Result<()> {
        let n_blk = nb.clamp(1, 32);
        self.launch(
            "nemochonk_argmax_mb_f32",
            (n_blk as u32, m as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(out_ids)
                .v(out_vals)
                .v(m as i32)
                .v(v as i32)
                .v(id_offset as i32)
                .v(ar_pack_dst)
                .v(part_key)
                .v(part_val)
                .v(cnt),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn topk64_chunk_f32(
        &self,
        logits: u64,
        chunk_cands: u64,
        m: usize,
        v: usize,
        k: usize,
        n_chunks: usize,
        id_offset: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_topk64_chunk_f32",
            (m as u32, n_chunks as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(chunk_cands)
                .v(m as i32)
                .v(v as i32)
                .v(k as i32)
                .v(n_chunks as i32)
                .v(id_offset as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn topk64_chunk_merge_f32(
        &self,
        chunk_cands: u64,
        out_ids: u64,
        out_vals: u64,
        m: usize,
        k: usize,
        n_chunks: usize,
        ar_pack_dst: u64,
    ) -> Result<()> {
        self.launch(
            "nemochonk_topk64_chunk_merge_f32",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(chunk_cands)
                .v(out_ids)
                .v(out_vals)
                .v(m as i32)
                .v(k as i32)
                .v(n_chunks as i32)
                .v(ar_pack_dst),
        )
    }

    pub fn hist_clear(&self, counts: u64, vn: usize) -> Result<()> {
        if counts == 0 || vn == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_hist_clear",
            (vn.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(counts).v(vn as i32),
        )
    }

    pub fn hist_bump(&self, counts: u64, toks_dev: u64, n_toks: usize, v0: usize, vn: usize) -> Result<()> {
        if counts == 0 || n_toks == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_hist_bump",
            (n_toks.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(counts)
                .v(toks_dev)
                .v(n_toks as i32)
                .v(v0 as i32)
                .v(vn as i32),
        )
    }

    pub fn save_slot_h_batched(
        &self,
        h_final: u64,
        slot_h_ptrs: u64,
        src_rows: u64,
        batch_b: usize,
        dim: usize,
    ) -> Result<()> {
        if batch_b == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_save_slot_h_batched",
            (batch_b as u32, dim.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(h_final)
                .v(slot_h_ptrs)
                .v(src_rows)
                .v(batch_b as i32)
                .v(dim as i32),
        )
    }

    pub fn gather_reprime_h_bf16(
        &self,
        h_final: u64,
        slot_h_ptrs: u64,
        src_row_or_neg: u64,
        out: u64,
        m: usize,
        dim: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_gather_reprime_h_bf16",
            (m as u32, dim.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(h_final)
                .v(slot_h_ptrs)
                .v(src_row_or_neg)
                .v(out)
                .v(m as i32)
                .v(dim as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_pick_batch_f32(
        &self,
        cand_ids: u64,
        cand_vals: u64,
        batch_b: usize,
        k: usize,
        vocab_sz: usize,
        temps: u64,
        top_ps: u64,
        min_ps: u64,
        top_ks: u64,
        rep_pens: u64,
        freq_pens: u64,
        pres_pens: u64,
        hist_ptrs: u64,
        round_toks: u64,
        round_tok_cnts: u64,
        depth_stride: usize,
        rng_states: u64,
        out_toks: u64,
        out_confs: u64,
        out_q_ids: u64,
        out_q_probs: u64,
        out_q_cnt: u64,
        next_tok_ids: u64,
    ) -> Result<()> {
        if batch_b == 0 {
            return Ok(());
        }
        self.launch(
            "nemochonk_draft_pick_batch_f32",
            (batch_b as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(cand_ids)
                .v(cand_vals)
                .v(batch_b as i32)
                .v(k as i32)
                .v(vocab_sz as i32)
                .v(temps)
                .v(top_ps)
                .v(min_ps)
                .v(top_ks)
                .v(rep_pens)
                .v(freq_pens)
                .v(pres_pens)
                .v(hist_ptrs)
                .v(round_toks)
                .v(round_tok_cnts)
                .v(depth_stride as i32)
                .v(rng_states)
                .v(out_toks)
                .v(out_confs)
                .v(out_q_ids)
                .v(out_q_probs)
                .v(out_q_cnt)
                .v(next_tok_ids),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vp_tops_extract_f32(
        &self,
        logits: u64,
        out_pack: u64,
        m: usize,
        vn: usize,
        v0: usize,
        k_loc: usize,
        tops_stride: usize,
        row_inv_temp: u64,
        scalar_inv_temp: f32,
        lane_hist_ptrs: u64,
        row_toks: u64,
        row_lanes: u64,
        lane_rep_pen: u64,
        lane_freq_pen: u64,
        lane_pres_pen: u64,
        tree_anc_mask: u64,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vp_tops_extract_f32",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(out_pack)
                .v(m as i32)
                .v(vn as i32)
                .v(v0 as i32)
                .v(k_loc as i32)
                .v(tops_stride as i32)
                .v(row_inv_temp)
                .v(scalar_inv_temp)
                .v(lane_hist_ptrs)
                .v(row_toks)
                .v(row_lanes)
                .v(lane_rep_pen)
                .v(lane_freq_pen)
                .v(lane_pres_pen)
                .v(tree_anc_mask),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vp_tops_chunk_extract_f32(
        &self,
        logits: u64,
        chunk_packs: u64,
        m: usize,
        vn: usize,
        v0: usize,
        n_chunks: usize,
        k_chunk: usize,
        chunk_stride: usize,
        row_inv_temp: u64,
        scalar_inv_temp: f32,
        lane_hist_ptrs: u64,
        row_toks: u64,
        row_lanes: u64,
        lane_rep_pen: u64,
        lane_freq_pen: u64,
        lane_pres_pen: u64,
        tree_anc_mask: u64,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vp_tops_chunk_extract_f32",
            (m as u32, n_chunks as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(chunk_packs)
                .v(m as i32)
                .v(vn as i32)
                .v(v0 as i32)
                .v(n_chunks as i32)
                .v(k_chunk as i32)
                .v(chunk_stride as i32)
                .v(row_inv_temp)
                .v(scalar_inv_temp)
                .v(lane_hist_ptrs)
                .v(row_toks)
                .v(row_lanes)
                .v(lane_rep_pen)
                .v(lane_freq_pen)
                .v(lane_pres_pen)
                .v(tree_anc_mask),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vp_tops_chunk_merge_f32(
        &self,
        chunk_packs: u64,
        out_pack: u64,
        m: usize,
        n_chunks: usize,
        k_chunk: usize,
        chunk_stride: usize,
        k_loc: usize,
        tops_stride: usize,
        row_inv_temp: u64,
        scalar_inv_temp: f32,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vp_tops_chunk_merge_f32",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(chunk_packs)
                .v(out_pack)
                .v(m as i32)
                .v(n_chunks as i32)
                .v(k_chunk as i32)
                .v(chunk_stride as i32)
                .v(k_loc as i32)
                .v(tops_stride as i32)
                .v(row_inv_temp)
                .v(scalar_inv_temp),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vp_tops_norm_rows_f32(
        &self,
        rank_packs: u64,
        world: usize,
        m_tot: usize,
        k_loc: usize,
        tops_stride: usize,
        rank_stride_f32: usize,
        row_temps: u64,
        row_top_ps: u64,
        row_min_ps: u64,
        row_top_ks: u64,
        out_p_ids: u64,
        out_p_vals: u64,
        out_p_cnt: u64,
        out_row_overflow: u64,
        relax_top_k: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vp_tops_norm_rows_f32",
            (m_tot as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(rank_packs)
                .v(world as i32)
                .v(m_tot as i32)
                .v(k_loc as i32)
                .v(tops_stride as i32)
                .v(rank_stride_f32 as i32)
                .v(row_temps)
                .v(row_top_ps)
                .v(row_min_ps)
                .v(row_top_ks)
                .v(out_p_ids)
                .v(out_p_vals)
                .v(out_p_cnt)
                .v(out_row_overflow)
                .v(relax_top_k as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vp_nucleus_bins_f32(
        &self,
        logits: u64,
        miss_rows: u64,
        rank_packs: u64,
        world: usize,
        tops_stride: usize,
        rank_stride_f32: usize,
        row_temps: u64,
        out_bins: u64,
        out_gmax: u64,
        out_gse: u64,
        n_miss: usize,
        vn: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vp_nucleus_bins_f32",
            (n_miss as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(miss_rows)
                .v(rank_packs)
                .v(world as i32)
                .v(tops_stride as i32)
                .v(rank_stride_f32 as i32)
                .v(row_temps)
                .v(out_bins)
                .v(out_gmax)
                .v(out_gse)
                .v(n_miss as i32)
                .v(vn as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vp_nucleus_collect_f32(
        &self,
        logits: u64,
        miss_rows: u64,
        miss_thresh: u64,
        miss_gmax: u64,
        miss_gse: u64,
        world: usize,
        n_miss: usize,
        v0: usize,
        vn: usize,
        row_temps: u64,
        row_top_ps: u64,
        row_min_ps: u64,
        row_top_ks: u64,
        out_nuc_pack: u64,
        out_p_ids: u64,
        out_p_vals: u64,
        out_p_cnt: u64,
        out_row_overflow: u64,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vp_nucleus_collect_f32",
            (n_miss as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits)
                .v(miss_rows)
                .v(miss_thresh)
                .v(miss_gmax)
                .v(miss_gse)
                .v(world as i32)
                .v(n_miss as i32)
                .v(v0 as i32)
                .v(vn as i32)
                .v(row_temps)
                .v(row_top_ps)
                .v(row_min_ps)
                .v(row_top_ks)
                .v(out_nuc_pack)
                .v(out_p_ids)
                .v(out_p_vals)
                .v(out_p_cnt)
                .v(out_row_overflow),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vp_nucleus_merge_f32(
        &self,
        rank_nuc_packs: u64,
        miss_rows: u64,
        miss_gmax: u64,
        miss_gse: u64,
        world: usize,
        n_miss: usize,
        nuc_rank_stride_f32: usize,
        row_temps: u64,
        row_top_ps: u64,
        row_min_ps: u64,
        row_top_ks: u64,
        out_p_ids: u64,
        out_p_vals: u64,
        out_p_cnt: u64,
        out_row_overflow: u64,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vp_nucleus_merge_f32",
            (n_miss as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(rank_nuc_packs)
                .v(miss_rows)
                .v(miss_gmax)
                .v(miss_gse)
                .v(world as i32)
                .v(n_miss as i32)
                .v(nuc_rank_stride_f32 as i32)
                .v(row_temps)
                .v(row_top_ps)
                .v(row_min_ps)
                .v(row_top_ks)
                .v(out_p_ids)
                .v(out_p_vals)
                .v(out_p_cnt)
                .v(out_row_overflow),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gpu_greedy_verify_f32(
        &self,
        ar_pack_or_null: u64,
        local_argmax_ids: u64,
        v0_solo: usize,
        world: usize,
        m_tot: usize,
        ar_stride_f32: usize,
        lane_starts: u64,
        lane_lens: u64,
        verify_toks: u64,
        batch_b: usize,
        h_final: u64,
        slot_h_ptrs: u64,
        dim: usize,
        out_nkeep: u64,
        out_emitted: u64,
    ) -> Result<()> {
        self.launch(
            "nemochonk_gpu_greedy_verify_f32",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(ar_pack_or_null)
                .v(local_argmax_ids)
                .v(v0_solo as i32)
                .v(world as i32)
                .v(m_tot as i32)
                .v(ar_stride_f32 as i32)
                .v(lane_starts)
                .v(lane_lens)
                .v(verify_toks)
                .v(batch_b as i32)
                .v(h_final)
                .v(slot_h_ptrs)
                .v(dim as i32)
                .v(out_nkeep)
                .v(out_emitted),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gpu_vp_verify_lanes_f32(
        &self,
        p_ids: u64,
        p_vals: u64,
        p_cnt: u64,
        row_overflow: u64,
        q_ids: u64,
        q_probs: u64,
        q_cnt: u64,
        lane_starts: u64,
        lane_lens: u64,
        verify_toks: u64,
        lane_temps: u64,
        block_verify: bool,
        rng_states: u64,
        h_final: u64,
        slot_h_ptrs: u64,
        batch_b: usize,
        dim: usize,
        out_nkeep: u64,
        out_emitted: u64,
        out_overflow: u64,
        relax_packed: i64,
    ) -> Result<()> {
        self.launch(
            "nemochonk_gpu_vp_verify_lanes_f32",
            (batch_b as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(p_ids)
                .v(p_vals)
                .v(p_cnt)
                .v(row_overflow)
                .v(q_ids)
                .v(q_probs)
                .v(q_cnt)
                .v(lane_starts)
                .v(lane_lens)
                .v(verify_toks)
                .v(lane_temps)
                .v(i32::from(block_verify))
                .v(rng_states)
                .v(h_final)
                .v(slot_h_ptrs)
                .v(batch_b as i32)
                .v(dim as i32)
                .v(out_nkeep)
                .v(out_emitted)
                .v(out_overflow)
                .v(relax_packed),
        )
    }

    // ---- 30-layer Pixtral Vision --------------------------------------------
    #[allow(clippy::too_many_arguments)]
    pub fn vit_patch_conv(
        &self,
        img_chw: u64,
        weight: u64,
        out: u64,
        h_px: usize,
        w_px: usize,
        w_p: usize,
        n_patches: usize,
        d_v: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vit_patch_conv",
            (n_patches as u32, d_v.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(img_chw)
                .v(weight)
                .v(out)
                .v(h_px as i32)
                .v(w_px as i32)
                .v(w_p as i32)
                .v(d_v as i32),
        )
    }

    pub fn vit_2d_rope_interleaved(
        &self,
        q: u64,
        k: u64,
        pos_rc: u64,
        n: usize,
        h_v: usize,
        theta: f32,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vit_2d_rope_interleaved",
            (n as u32, h_v as u32, 1),
            (64, 1, 1),
            0,
            KArgs::new().v(q).v(k).v(pos_rc).v(n as i32).v(h_v as i32).v(theta),
        )
    }

    pub fn vit_qkv_rope_split(
        &self,
        qkv: u64,
        q: u64,
        k: u64,
        v: u64,
        n: usize,
        h_v: usize,
        w_p: usize,
        theta: f32,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vit_qkv_rope_split",
            (n as u32, h_v as u32, 1),
            (64, 1, 1),
            0,
            KArgs::new()
                .v(qkv)
                .v(q)
                .v(k)
                .v(v)
                .v(n as i32)
                .v(h_v as i32)
                .v(w_p as i32)
                .v(theta),
        )
    }

    pub fn vit_bidir_attn(&self, q: u64, k: u64, v: u64, out: u64, n: usize, h_v: usize) -> Result<()> {
        self.launch(
            "nemochonk_vit_bidir_attn",
            (n.div_ceil(64) as u32, h_v as u32, 2),
            (128, 1, 1),
            0,
            KArgs::new().v(q).v(k).v(v).v(out).v(n as i32).v(h_v as i32),
        )
    }

    pub fn vit_swiglu(&self, a: u64, b: u64, out: u64, n: usize) -> Result<()> {
        self.launch(
            "nemochonk_vit_swiglu",
            (n.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(a).v(b).v(out).v(n as i32),
        )
    }

    pub fn vit_swiglu_strided(&self, gate_up: u64, out: u64, n: usize, ff: usize) -> Result<()> {
        self.launch(
            "nemochonk_vit_swiglu_strided",
            (n as u32, ff.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(gate_up).v(out).v(n as i32).v(ff as i32),
        )
    }

    pub fn vit_patch_merge(
        &self,
        src: u64,
        dst: u64,
        n_rows: usize,
        n_cols: usize,
        d_v: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vit_patch_merge",
            ((n_rows * n_cols) as u32, d_v.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(src)
                .v(dst)
                .v(n_rows as i32)
                .v(n_cols as i32)
                .v(d_v as i32),
        )
    }

    pub fn vit_gelu_tanh(&self, x: u64, n: usize) -> Result<()> {
        self.launch(
            "nemochonk_vit_gelu_tanh",
            (n.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(x).v(n as i32),
        )
    }

    pub fn vit_add_rmsnorm(
        &self,
        x: u64,
        tmp: u64,
        w: u64,
        out: u64,
        n: usize,
        d_v: usize,
        eps: f32,
    ) -> Result<()> {
        self.launch(
            "nemochonk_vit_add_rmsnorm",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(x)
                .v(tmp)
                .v(w)
                .v(out)
                .v(n as i32)
                .v(d_v as i32)
                .v(eps),
        )
    }

    pub fn embed_splice_vision(
        &self,
        tok_emb: u64,
        img_emb: u64,
        dst_positions: u64,
        n_img_tokens: usize,
        d: usize,
    ) -> Result<()> {
        self.launch(
            "nemochonk_embed_splice_vision",
            (n_img_tokens as u32, d.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(tok_emb)
                .v(img_emb)
                .v(dst_positions)
                .v(n_img_tokens as i32)
                .v(d as i32),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::config::bf16_to_f32;
    fn f32_to_bf16(v: f32) -> u16 {
        half::bf16::from_f32(v).to_bits()
    }

    fn det_f32(seed: &mut u64, scale: f32) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*seed >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        (u * 2.0 - 1.0) * scale
    }

    fn cos_and_max(a: &[f32], b: &[f32]) -> (f64, f32) {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb, mut md) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
            md = md.max((x - y).abs());
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-30), md)
    }

    #[test]
    fn wave3_tc_kernels_synthetic_gpu_parity() {
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        let k = NemoChonkKernels::load(&dev).expect("load gpu_nemochonk.ptx");
        let mut seed = 0x51A7_BEEF_1234_5678u64;

        // 1. WY TC GDP Prefill vs exact sequential `gdp_recurrent` (`M=40 = 16+16+8`, `H=4`)
        {
            let (m, h) = (40usize, 4usize);
            let q: Vec<u16> = (0..m * h * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 1.0))).collect();
            let kk: Vec<u16> = (0..m * h * 3 * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 1.0))).collect();
            let v: Vec<u16> = (0..m * h * 3 * 64).map(|_| f32_to_bf16(det_f32(&mut seed, 1.0))).collect();
            let ab: Vec<u16> = (0..m * h * 4).map(|_| f32_to_bf16(det_f32(&mut seed, 0.5))).collect();
            let a_log: Vec<f32> = (0..h).map(|_| det_f32(&mut seed, 0.3) - 1.5).collect();
            let dt_b: Vec<f32> = (0..h).map(|_| det_f32(&mut seed, 0.3) - 1.0).collect();
            let s_init: Vec<f32> = (0..h * 128 * 64).map(|_| det_f32(&mut seed, 0.2)).collect();

            let dq = dev.htod_sync_copy(&q).unwrap();
            let dk = dev.htod_sync_copy(&kk).unwrap();
            let dv = dev.htod_sync_copy(&v).unwrap();
            let dab = dev.htod_sync_copy(&ab).unwrap();
            let dal = dev.htod_sync_copy(&a_log).unwrap();
            let ddt = dev.htod_sync_copy(&dt_b).unwrap();

            let ds_ref = dev.htod_sync_copy(&s_init).unwrap();
            let do_ref = dev.alloc_zeros::<u16>(m * h * 64).unwrap();
            k.gdp_recurrent(
                dp(&dq), dp(&dk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64,
                dp(&dal), dp(&ddt), dp(&ds_ref), dp(&do_ref),
                0, 0, 0, m, h, Some(-2.0), h * 4, h * 4,
            ).unwrap();

            let ds_tc = dev.htod_sync_copy(&s_init).unwrap();
            let do_tc = dev.alloc_zeros::<u16>(m * h * 64).unwrap();
            k.gdp_prefill_wy_tc(
                dp(&dq), dp(&dk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64,
                dp(&dal), dp(&ddt), dp(&ds_tc), dp(&do_tc),
                m, h, Some(-2.0), h * 4, h * 4,
            ).unwrap();
            k.sync().unwrap();

            let o_ref: Vec<f32> = dev.dtoh_sync_copy(&do_ref).unwrap().into_iter().map(bf16_to_f32).collect();
            let o_tc: Vec<f32> = dev.dtoh_sync_copy(&do_tc).unwrap().into_iter().map(bf16_to_f32).collect();
            let s_ref = dev.dtoh_sync_copy(&ds_ref).unwrap();
            let s_tc = dev.dtoh_sync_copy(&ds_tc).unwrap();
            let (oc, omd) = cos_and_max(&o_ref, &o_tc);
            let (sc, smd) = cos_and_max(&s_ref, &s_tc);
            eprintln!("[gpu_test] WY TC GDP (M=40, H=4): out cos={oc:.6} md={omd:.4} | state cos={sc:.6} md={smd:.4}");
            assert!(oc > 0.999, "WY TC GDP out cos={oc:.6}");
            assert!(sc > 0.999, "WY TC GDP state cos={sc:.6}");
        }

        // 2. Head-as-M BF16 TC DSA MQA (`dsa_sparse_mqa_tc`) vs Split-K (`dsa_mqa_attn`) — dense & sparse!
        {
            let (m, h, cap) = (24usize, 16usize, 128usize);
            let qkv_stride = (h + 2) * 256;
            let qkv: Vec<u16> = (0..cap * qkv_stride).map(|_| f32_to_bf16(det_f32(&mut seed, 0.8))).collect();
            let dqkv = dev.htod_sync_copy(&qkv).unwrap();
            let dkv = dev.alloc_zeros::<u8>(cap * 528).unwrap(); // FP8 KV mode 0!
            // Populate `cap` KV slots
            k.dsa_kv_write(
                dp(&dqkv) + (h * 256 * 2) as u64,
                dp(&dqkv) + ((h + 1) * 256 * 2) as u64,
                0, dp(&dkv), 0, 0, cap, 0, 0, qkv_stride, qkv_stride,
            ).unwrap();
            let po = dev.alloc_zeros::<f32>(m * h * 4 * 256).unwrap();
            let pm = dev.alloc_zeros::<f32>(m * h * 4).unwrap();
            let pl = dev.alloc_zeros::<f32>(m * h * 4).unwrap();
            let o_ref = dev.alloc_zeros::<u16>(m * h * 256).unwrap();
            let o_tc = dev.alloc_zeros::<u16>(m * h * 256).unwrap();

            // 2a. Dense causal at start_pos = 104 (q_pos 104..127)
            let q_off = dp(&dqkv) + (104 * qkv_stride * 2) as u64;
            k.dsa_mqa_attn(q_off, dp(&dkv), 0, dp(&po), dp(&pm), dp(&pl), dp(&o_ref), 0, m, h, 104, 2048, 4, 0, qkv_stride).unwrap();
            k.dsa_sparse_mqa_tc(q_off, dp(&dkv), 0, dp(&o_tc), 0, m, h, 104, 2048, 0, qkv_stride).unwrap();
            k.sync().unwrap();
            let r_f: Vec<f32> = dev.dtoh_sync_copy(&o_ref).unwrap().into_iter().map(bf16_to_f32).collect();
            let t_f: Vec<f32> = dev.dtoh_sync_copy(&o_tc).unwrap().into_iter().map(bf16_to_f32).collect();
            let (c1, m1) = cos_and_max(&r_f, &t_f);
            eprintln!("[gpu_test] DSA TC MQA dense FP8-KV: cos={c1:.6} md={m1:.4}");
            assert!(c1 > 0.999, "DSA TC dense cos={c1:.6}");

            // 2b. Sparse topk=48 with out-of-order + padded -1 indices!
            let tk = 48usize;
            let mut topk_h = vec![-1i32; m * tk];
            for r in 0..m {
                for j in 0..40 {
                    topk_h[r * tk + j] = ((j * 3 + r) % (104 + r + 1)) as i32;
                }
            }
            let dtk = dev.htod_sync_copy(&topk_h).unwrap();
            k.dsa_mqa_attn(q_off, dp(&dkv), dp(&dtk), dp(&po), dp(&pm), dp(&pl), dp(&o_ref), 0, m, h, 104, tk, 4, 0, qkv_stride).unwrap();
            k.dsa_sparse_mqa_tc(q_off, dp(&dkv), dp(&dtk), dp(&o_tc), 0, m, h, 104, tk, 0, qkv_stride).unwrap();
            k.sync().unwrap();
            let r_s: Vec<f32> = dev.dtoh_sync_copy(&o_ref).unwrap().into_iter().map(bf16_to_f32).collect();
            let t_s: Vec<f32> = dev.dtoh_sync_copy(&o_tc).unwrap().into_iter().map(bf16_to_f32).collect();
            let (c2, m2) = cos_and_max(&r_s, &t_s);
            eprintln!("[gpu_test] DSA TC MQA sparse FP8-KV: cos={c2:.6} md={m2:.4}");
            assert!(c2 > 0.999, "DSA TC sparse cos={c2:.6}");

            // 2c. Exact BF16-KV (`kv_mode = 1`) dense & sparse parity!
            let dkv_bf = dev.alloc_zeros::<u8>(cap * 1024).unwrap();
            k.dsa_kv_write(
                dp(&dqkv) + (h * 256 * 2) as u64,
                dp(&dqkv) + ((h + 1) * 256 * 2) as u64,
                0, dp(&dkv_bf), 0, 0, cap, 0, 1, qkv_stride, qkv_stride,
            ).unwrap();
            k.dsa_mqa_attn(q_off, dp(&dkv_bf), 0, dp(&po), dp(&pm), dp(&pl), dp(&o_ref), 0, m, h, 104, 2048, 4, 1, qkv_stride).unwrap();
            k.dsa_sparse_mqa_tc(q_off, dp(&dkv_bf), 0, dp(&o_tc), 0, m, h, 104, 2048, 1, qkv_stride).unwrap();
            k.sync().unwrap();
            let rb: Vec<f32> = dev.dtoh_sync_copy(&o_ref).unwrap().into_iter().map(bf16_to_f32).collect();
            let tb: Vec<f32> = dev.dtoh_sync_copy(&o_tc).unwrap().into_iter().map(bf16_to_f32).collect();
            let (cb, mb) = cos_and_max(&rb, &tb);
            eprintln!("[gpu_test] DSA TC MQA dense BF16-KV: cos={cb:.6} md={mb:.4}");
            assert!(cb > 0.9999, "DSA TC dense BF16-KV cos={cb:.6}");
        }

        // 3. Blackwell FP8 `m16n8k32` TC Indexer (`dsa_idx_score_tc` + Wave-4 wide `dsa_idx_score_tc_wide`) vs scalar (`n_I=4` Nano, `n_I=8` Flash, `n_I=16`)
        for &(m, n_i, slen) in &[
            (11usize, 4usize, 193usize),
            (11usize, 8usize, 193usize),
            (7usize, 16usize, 193usize),
            (40usize, 4usize, 263usize),
            (40usize, 8usize, 263usize),
            (40usize, 16usize, 263usize),
        ] {
            let start_pos = slen - m;
            let q_bf: Vec<u16> = (0..m * n_i * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 1.0))).collect();
            let w_bf: Vec<u16> = (0..m * n_i).map(|_| f32_to_bf16(det_f32(&mut seed, 0.5) + 0.5)).collect();
            let k_bf: Vec<u16> = (0..slen * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 1.0))).collect();
            let dq_bf = dev.htod_sync_copy(&q_bf).unwrap();
            let dw_bf = dev.htod_sync_copy(&w_bf).unwrap();
            let dk_bf = dev.htod_sync_copy(&k_bf).unwrap();
            let dq_fp8 = dev.alloc_zeros::<u8>(m * n_i * 128).unwrap();
            let dw_eff = dev.alloc_zeros::<f32>(m * n_i).unwrap();
            let dk_dummy = dev.alloc_zeros::<u16>(slen * 256).unwrap();
            let dkv_dummy = dev.alloc_zeros::<u8>(slen * 528).unwrap();
            let didx_k = dev.alloc_zeros::<u8>(slen * 132).unwrap();
            k.dsa_idx_prep_q(dp(&dq_bf), dp(&dw_bf), dp(&dq_fp8), dp(&dw_eff), m, n_i, ((128 * n_i) as f32).sqrt().recip()).unwrap();
            k.dsa_kv_write(dp(&dk_dummy), dp(&dk_dummy), dp(&dk_bf), dp(&dkv_dummy), dp(&didx_k), 0, slen, 0, 0, 256, 256).unwrap();

            let s_ref = dev.alloc_zeros::<f32>(m * slen).unwrap();
            let s_tc = dev.alloc_zeros::<f32>(m * slen).unwrap();
            k.dsa_idx_score_scalar(dp(&dq_fp8), dp(&dw_eff), dp(&didx_k), dp(&s_ref), 0, 0, m, n_i, start_pos, slen, slen).unwrap();
            k.dsa_idx_score(dp(&dq_fp8), dp(&dw_eff), dp(&didx_k), dp(&s_tc), 0, 0, m, n_i, start_pos, slen, slen).unwrap();
            k.sync().unwrap();

            let hr = dev.dtoh_sync_copy(&s_ref).unwrap();
            let ht = dev.dtoh_sync_copy(&s_tc).unwrap();
            let mut max_err = 0.0f32;
            for r in 0..m {
                for s in 0..slen {
                    let a = hr[r * slen + s];
                    let b = ht[r * slen + s];
                    if s > start_pos + r {
                        assert!(a.is_infinite() && a.is_sign_negative() && b.is_infinite() && b.is_sign_negative());
                    } else {
                        max_err = max_err.max((a - b).abs());
                    }
                }
            }
            eprintln!("[gpu_test] FP8 TC Indexer (M={m}, n_I={n_i}, S={slen}): max_abs_err={max_err:.6}");
            assert!(max_err < 1e-3, "FP8 TC Indexer max_err={max_err}");
        }

        // 4. BF16 TC Pixtral Vision FA2 (`vit_bidir_attn`) vs exact CPU reference (`N=80, H_v=16, HD=128`)
        {
            let (n, h_v, hd) = (80usize, 16usize, 128usize);
            let scale = (hd as f32).sqrt().recip();
            let q: Vec<u16> = (0..n * h_v * hd).map(|_| f32_to_bf16(det_f32(&mut seed, 0.8))).collect();
            let kk: Vec<u16> = (0..n * h_v * hd).map(|_| f32_to_bf16(det_f32(&mut seed, 0.8))).collect();
            let v: Vec<u16> = (0..n * h_v * hd).map(|_| f32_to_bf16(det_f32(&mut seed, 0.8))).collect();
            let dq = dev.htod_sync_copy(&q).unwrap();
            let dk = dev.htod_sync_copy(&kk).unwrap();
            let dv = dev.htod_sync_copy(&v).unwrap();
            let dout = dev.alloc_zeros::<u16>(n * h_v * hd).unwrap();
            k.vit_bidir_attn(dp(&dq), dp(&dk), dp(&dv), dp(&dout), n, h_v).unwrap();
            k.sync().unwrap();
            let gpu_o: Vec<f32> = dev.dtoh_sync_copy(&dout).unwrap().into_iter().map(bf16_to_f32).collect();

            let mut cpu_o = vec![0.0f32; n * h_v * hd];
            for h in 0..h_v {
                for qi in 0..n {
                    let mut sc = vec![0.0f32; n];
                    let mut mx = f32::NEG_INFINITY;
                    for ki in 0..n {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += bf16_to_f32(q[(qi * h_v + h) * hd + d])
                                * bf16_to_f32(kk[(ki * h_v + h) * hd + d]);
                        }
                        sc[ki] = dot * scale;
                        mx = mx.max(sc[ki]);
                    }
                    let mut l = 0.0f32;
                    for ki in 0..n {
                        sc[ki] = (sc[ki] - mx).exp();
                        l += sc[ki];
                    }
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for ki in 0..n {
                            acc += sc[ki] * bf16_to_f32(v[(ki * h_v + h) * hd + d]);
                        }
                        cpu_o[(qi * h_v + h) * hd + d] = acc / l;
                    }
                }
            }
            let (cv, mv) = cos_and_max(&cpu_o, &gpu_o);
            eprintln!("[gpu_test] Pixtral Vision TC FA2 (N=80, H=16, HD=128): cos={cv:.6} md={mv:.4}");
            assert!(cv > 0.999, "Pixtral Vision TC FA2 cos={cv:.6}");
        }

        // 5. Wave 3D Opt-In MXFP8 B32 & NVFP4 B32 Dense GEMMs (`m=1`, `m=12`, `m=48` unpack+cuBLAS, relu2, f32_add)
        {
            use crate::nemochonk::config::NemoChonkDenseDtype;
            let (n, k_dim) = (96usize, 256usize);
            let w_bf16: Vec<u16> = (0..n * k_dim).map(|_| f32_to_bf16(det_f32(&mut seed, 0.5))).collect();
            let (w_ref, _) = NemoChonkDenseDev::pack_and_upload(&dev, None, &w_bf16, n, k_dim, NemoChonkDenseDtype::Bf12).unwrap();
            let (w_fp8, _) = NemoChonkDenseDev::pack_and_upload(&dev, None, &w_bf16, n, k_dim, NemoChonkDenseDtype::Mxfp8).unwrap();
            let (w_fp4, _) = NemoChonkDenseDev::pack_and_upload(&dev, None, &w_bf16, n, k_dim, NemoChonkDenseDtype::Nvfp4Safe).unwrap();

            for &mm in &[1usize, 12usize, 24usize, 48usize] {
                let x_bf16: Vec<u16> = (0..mm * k_dim).map(|_| f32_to_bf16(det_f32(&mut seed, 1.0))).collect();
                let dx = dev.htod_sync_copy(&x_bf16).unwrap();
                let dy_ref = dev.alloc_zeros::<u16>(mm * n).unwrap();
                let dy_fp8 = dev.alloc_zeros::<u16>(mm * n).unwrap();
                let dy_fp4 = dev.alloc_zeros::<u16>(mm * n).unwrap();
                k.dense_gemm(&w_ref, dp(&dx), dp(&dy_ref), mm, k_dim).unwrap();
                k.dense_gemm(&w_fp8, dp(&dx), dp(&dy_fp8), mm, k_dim).unwrap();
                k.dense_gemm(&w_fp4, dp(&dx), dp(&dy_fp4), mm, k_dim).unwrap();
                k.sync().unwrap();
                let hr: Vec<f32> = dev.dtoh_sync_copy(&dy_ref).unwrap().into_iter().map(bf16_to_f32).collect();
                let h8: Vec<f32> = dev.dtoh_sync_copy(&dy_fp8).unwrap().into_iter().map(bf16_to_f32).collect();
                let h4: Vec<f32> = dev.dtoh_sync_copy(&dy_fp4).unwrap().into_iter().map(bf16_to_f32).collect();
                let (c8, _) = cos_and_max(&hr, &h8);
                let (c4, _) = cos_and_max(&hr, &h4);
                eprintln!("[gpu_test] Dense Quant m={mm:2}: MXFP8 cos={c8:.6} | NVFP4 cos={c4:.6}");
                assert!(c8 > 0.998, "MXFP8 m={mm} cos={c8:.6}");
                assert!(c4 > 0.990, "NVFP4 m={mm} cos={c4:.6}");
            }
            let x4: Vec<u16> = (0..4 * k_dim).map(|_| f32_to_bf16(det_f32(&mut seed, 1.0))).collect();
            let dx4 = dev.htod_sync_copy(&x4).unwrap();
            let dr_ref = dev.alloc_zeros::<u16>(4 * n).unwrap();
            let dr_fp8 = dev.alloc_zeros::<u16>(4 * n).unwrap();
            let dr_fp4 = dev.alloc_zeros::<u16>(4 * n).unwrap();
            k.dense_gemm_relu2(&w_ref, dp(&dx4), dp(&dr_ref), 4, k_dim, 16.0).unwrap();
            k.dense_gemm_relu2(&w_fp8, dp(&dx4), dp(&dr_fp8), 4, k_dim, 16.0).unwrap();
            k.dense_gemm_relu2(&w_fp4, dp(&dx4), dp(&dr_fp4), 4, k_dim, 16.0).unwrap();
            k.sync().unwrap();
            let rr: Vec<f32> = dev.dtoh_sync_copy(&dr_ref).unwrap().into_iter().map(bf16_to_f32).collect();
            let r8: Vec<f32> = dev.dtoh_sync_copy(&dr_fp8).unwrap().into_iter().map(bf16_to_f32).collect();
            let r4: Vec<f32> = dev.dtoh_sync_copy(&dr_fp4).unwrap().into_iter().map(bf16_to_f32).collect();
            let (cr8, _) = cos_and_max(&rr, &r8);
            let (cr4, _) = cos_and_max(&rr, &r4);
            eprintln!("[gpu_test] Dense Quant relu2 m=4: MXFP8 cos={cr8:.6} | NVFP4 cos={cr4:.6}");
            assert!(cr8 > 0.996 && cr4 > 0.985, "relu2 quant cos cr8={cr8} cr4={cr4}");
        }
    }

    #[test]
    fn pruned_mxfp4_inner_tp_and_wide_gpu_parity() {
        use crate::nemochonk::pack::{pack_nemochonk_mxfp4_w1, pack_nemochonk_mxfp4_w2, NemoChonkExpertGeom};
        use crate::nemochonk::tp::shard::split_aligned;

        let dev = CudaDevice::new(0).expect("CUDA device 0");
        let k = NemoChonkKernels::load(&dev).expect("load NemoChonkKernels");
        let mut seed = 0x5052_554E_4544_0001u64;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *s >> 16
        };

        let d_lat = 256usize;
        let n_exp = 4usize;
        let top_k = 2usize;
        let clamp_c = 16.0f32;

        // Test both symmetric (`1792 -> 8 x 224`) and asymmetric (`1920 -> 4 x 256 + 4 x 224`) pruned Flash widths!
        for &d_exp in &[1792usize, 1920usize] {
            let mut w1_raws = Vec::with_capacity(n_exp);
            let mut s1_raws = Vec::with_capacity(n_exp);
            let mut w2_raws = Vec::with_capacity(n_exp);
            let mut s2_raws = Vec::with_capacity(n_exp);
            for _ in 0..n_exp {
                let w1: Vec<u8> = (0..d_exp * (d_lat / 2)).map(|_| (next_u64(&mut seed) & 0xFF) as u8).collect();
                let s1: Vec<u8> = (0..d_exp * (d_lat / 32)).map(|_| 118 + ((next_u64(&mut seed) % 6) as u8)).collect();
                let w2: Vec<u8> = (0..d_lat * (d_exp / 2)).map(|_| (next_u64(&mut seed) & 0xFF) as u8).collect();
                let s2: Vec<u8> = (0..d_lat * (d_exp / 32)).map(|_| 118 + ((next_u64(&mut seed) % 6) as u8)).collect();
                w1_raws.push(w1);
                s1_raws.push(s1);
                w2_raws.push(w2);
                s2_raws.push(s2);
            }

            // Helper: run either grouped decode (`m=4`) or wide prefill (`m=40`) for one InnerTp slice `geom`.
            let run_slice = |geom: NemoChonkExpertGeom, x_bf16: &[u16], ids: &[i32], m: usize, wide: bool| -> Vec<f32> {
                let w1_eb = geom.w1_bytes();
                let w2_eb = geom.w2_bytes();
                let mut w1_host = vec![0u8; n_exp * w1_eb];
                let mut w2_host = vec![0u8; n_exp * w2_eb];
                for e in 0..n_exp {
                    pack_nemochonk_mxfp4_w1(&mut w1_host[e * w1_eb..(e + 1) * w1_eb], &w1_raws[e], &s1_raws[e], &geom).unwrap();
                    pack_nemochonk_mxfp4_w2(&mut w2_host[e * w2_eb..(e + 1) * w2_eb], &w2_raws[e], &s2_raws[e], &geom).unwrap();
                }
                let dw1 = dev.htod_sync_copy(&w1_host).unwrap();
                let dw2 = dev.htod_sync_copy(&w2_host).unwrap();
                let dx = dev.htod_sync_copy(x_bf16).unwrap();
                let dids = dev.htod_sync_copy(ids).unwrap();
                let dxq = dev.alloc_zeros::<u8>(m * d_lat).unwrap();
                let dxs = dev.alloc_zeros::<u8>(m * (d_lat / 32)).unwrap();
                let ldhs = (geom.ns / 32).next_multiple_of(4);
                let dhq = dev.alloc_zeros::<u8>(m * top_k * geom.ns).unwrap();
                let dhs = dev.alloc_zeros::<u8>(m * top_k * ldhs).unwrap();
                let droute = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
                let dslot = dev.alloc_zeros::<i32>(m * top_k).unwrap();
                let mt1 = crate::ergo::pack::mx_mtile_bytes(d_lat / 32) as u64;
                let mt2 = crate::ergo::pack::mx_mtile_bytes(geom.ns / 32) as u64;

                k.mx_act_quant(wide, dp(&dx), d_lat, m, d_lat, dp(&dxq), d_lat, dp(&dxs), d_lat / 32).unwrap();
                if !wide {
                    let dplan = dev.alloc_zeros::<u8>(8192).unwrap();
                    k.launch(
                        "nemochonk_mx_build_plan_global",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&dplan))
                            .v(dp(&dids))
                            .v((m * top_k) as i32)
                            .v(0i32)
                            .v(n_exp as i32)
                            .v(0u64)
                            .v(0u64)
                            .v(0u64)
                            .v(dp(&dslot))
                            .v(0i32)
                            .v(1i32),
                    )
                    .unwrap();
                    k.mx_up_g(NcMxUpArgs {
                        w: dp(&dw1), e_stride: w1_eb as u64, mt_stride: mt1,
                        xq: dp(&dxq), xs: dp(&dxs), plan: dp(&dplan),
                        hq: dp(&dhq), hs: dp(&dhs), e_offs: 0,
                        rows: m as i32, top_k: top_k as i32, e_first: 0, n_local: n_exp as i32,
                        nkb: (d_lat / 32) as i32, slice: geom.ns as i32,
                        ldx: d_lat as i32, ldxs: (d_lat / 32) as i32,
                        ldh: geom.ns as i32, ldhs: ldhs as i32,
                        clamp_c, pad0: 0,
                    }).unwrap();
                    k.mx_down_g(NcMxDownArgs {
                        w: dp(&dw2), e_stride: w2_eb as u64, mt_stride: mt2,
                        hq: dp(&dhq), hs: dp(&dhs), plan: dp(&dplan), route_out: dp(&droute), e_offs: 0,
                        rows: m as i32, top_k: top_k as i32, e_first: 0, n_local: n_exp as i32,
                        nkb: (geom.ns / 32) as i32, dim: d_lat as i32,
                        ldh: geom.ns as i32, ldhs: ldhs as i32,
                    }).unwrap();
                } else {
                    let max_tiles = n_exp + (m * top_k) / 64 + 8;
                    let dcnt = dev.alloc_zeros::<i32>(n_exp).unwrap();
                    let doff = dev.alloc_zeros::<i32>(n_exp + 1).unwrap();
                    let dlist = dev.alloc_zeros::<i32>(m * top_k).unwrap();
                    let dte = dev.alloc_zeros::<i32>(max_tiles).unwrap();
                    let dts = dev.alloc_zeros::<i32>(max_tiles).unwrap();
                    let dnt = dev.alloc_zeros::<i32>(1).unwrap();
                    k.mx_plan_w(NcMxPlanWArgs {
                        ids: dp(&dids), cnt: dp(&dcnt), off: dp(&doff), list: dp(&dlist),
                        tile_e: dp(&dte), tile_s: dp(&dts), n_tiles: dp(&dnt),
                        slot_of_e: 0, owner_of_e: 0, mirror_of_e: 0, route_local_slot: dp(&dslot),
                        rows: m as i32, top_k: top_k as i32, e_first: 0, n_local: n_exp as i32,
                        max_tiles: max_tiles as i32, tt: 64, my_rank: 0, world: 1,
                    }).unwrap();
                    k.mx_up_w(NcMxWideArgs {
                        w: dp(&dw1), e_stride: w1_eb as u64, mt_stride: mt1,
                        aq: dp(&dxq), as_: dp(&dxs), list: dp(&dlist), off: dp(&doff),
                        tile_e: dp(&dte), tile_s: dp(&dts), n_tiles: dp(&dnt),
                        hq: dp(&dhq), hs: dp(&dhs), route_out: 0, e_offs: 0,
                        top_k: top_k as i32, nkb: (d_lat / 32) as i32, slice: geom.ns as i32, dim: d_lat as i32,
                        lda: d_lat as i32, ldas: (d_lat / 32) as i32,
                        ldh: geom.ns as i32, ldhs: ldhs as i32, clamp_c, pad0: 0,
                    }, max_tiles).unwrap();
                    k.mx_down_w(NcMxWideArgs {
                        w: dp(&dw2), e_stride: w2_eb as u64, mt_stride: mt2,
                        aq: dp(&dhq), as_: dp(&dhs), list: dp(&dlist), off: dp(&doff),
                        tile_e: dp(&dte), tile_s: dp(&dts), n_tiles: dp(&dnt),
                        hq: 0, hs: 0, route_out: dp(&droute), e_offs: 0,
                        top_k: top_k as i32, nkb: (geom.ns / 32) as i32, slice: geom.ns as i32, dim: d_lat as i32,
                        lda: geom.ns as i32, ldas: ldhs as i32,
                        ldh: 0, ldhs: 0, clamp_c, pad0: 0,
                    }, max_tiles).unwrap();
                }
                k.sync().unwrap();
                dev.dtoh_sync_copy(&droute).unwrap()
            };

            for &(m, wide) in &[(4usize, false), (40usize, true)] {
                let x_bf16: Vec<u16> = (0..m * d_lat).map(|_| f32_to_bf16(det_f32(&mut seed, 0.5))).collect();
                let ids: Vec<i32> = (0..m)
                    .flat_map(|r| [(r % n_exp) as i32, ((r + 1) % n_exp) as i32])
                    .collect();
                let ref_full = run_slice(NemoChonkExpertGeom::full(d_lat, d_exp), &x_bf16, &ids, m, wide);
                let mut sum_tp8 = vec![0.0f32; ref_full.len()];
                for rank in 0..8usize {
                    let (i0, ns) = split_aligned(d_exp, 8, rank, 32).unwrap();
                    let g = NemoChonkExpertGeom { d_lat, d_exp, i0, ns };
                    let part = run_slice(g, &x_bf16, &ids, m, wide);
                    for (acc, v) in sum_tp8.iter_mut().zip(part.iter()) {
                        *acc += *v;
                    }
                }
                let (c, md) = cos_and_max(&ref_full, &sum_tp8);
                eprintln!("[gpu_test] Pruned MXFP4 d_exp={d_exp} m={m:2} wide={wide}: TP1 vs sum(TP8) cos={c:.7} md={md:.5}");
                assert!(c > 0.9999, "pruned MXFP4 d_exp={d_exp} m={m} wide={wide} TP8 cos={c}");
            }
        }
    }

    #[test]
    fn nemochonk_tfq5_decode_g1_g2_sk2_gpu_parity() {
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        let k = NemoChonkKernels::load(&dev).expect("load gpu_nemochonk.ptx");
        let mut seed = 0x56A0_1234_ABCD_EF01u64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };

        let mut lut_fp16 = Vec::with_capacity(2048);
        for i in 0..2048usize {
            let v = ((i as f32 - 1024.0) / 1024.0) * 2.2;
            lut_fp16.push(half::f16::from_f32(v).to_bits());
        }
        let dlut = dev.htod_sync_copy(&lut_fp16).unwrap();

        let (d_lat, d_exp, n_exp, top_k, m) = (256usize, 256usize, 4usize, 2usize, 4usize);
        let nbr_up = d_exp / 128;
        let nbc_up = d_lat / 128;
        let nbr_dn = d_lat / 128;
        let nbc_dn = d_exp / 128;
        let clamp_c = 16.0f32;

        let x_bf16: Vec<u16> = (0..m * d_lat).map(|_| f32_to_bf16(det_f32(&mut seed, 0.6))).collect();
        let ids: Vec<i32> = (0..m).flat_map(|r| [(r % n_exp) as i32, ((r + 1) % n_exp) as i32]).collect();
        let dx = dev.htod_sync_copy(&x_bf16).unwrap();
        let dids = dev.htod_sync_copy(&ids).unwrap();
        let dslot = dev.alloc_zeros::<i32>(m * top_k).unwrap();
        let dplan = dev.alloc_zeros::<u8>(8192).unwrap();
        k.launch(
            "nemochonk_mx_build_plan_global",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&dplan)).v(dp(&dids)).v((m * top_k) as i32)
                .v(0i32).v(n_exp as i32).v(0u64).v(0u64).v(0u64)
                .v(dp(&dslot)).v(0i32).v(1i32),
        ).unwrap();

        let max_tiles = n_exp + 4;
        let dcnt = dev.alloc_zeros::<i32>(n_exp).unwrap();
        let doff = dev.alloc_zeros::<i32>(n_exp + 1).unwrap();
        let dlist = dev.alloc_zeros::<i32>(m * top_k).unwrap();
        let dte = dev.alloc_zeros::<i32>(max_tiles).unwrap();
        let dts = dev.alloc_zeros::<i32>(max_tiles).unwrap();
        let dnt = dev.alloc_zeros::<i32>(1).unwrap();
        k.mx_plan_w(NcMxPlanWArgs {
            ids: dp(&dids), cnt: dp(&dcnt), off: dp(&doff), list: dp(&dlist),
            tile_e: dp(&dte), tile_s: dp(&dts), n_tiles: dp(&dnt),
            slot_of_e: 0, owner_of_e: 0, mirror_of_e: 0, route_local_slot: dp(&dslot),
            rows: m as i32, top_k: top_k as i32, e_first: 0, n_local: n_exp as i32,
            max_tiles: max_tiles as i32, tt: 64, my_rank: 0, world: 1,
        }).unwrap();

        let up_su: Vec<u16> = (0..n_exp * d_lat).map(|_| half::f16::from_f32(det_f32(&mut seed, 0.8) + 0.5).to_bits()).collect();
        let up_sv: Vec<u16> = (0..n_exp * d_exp).map(|_| half::f16::from_f32(det_f32(&mut seed, 0.8) + 0.5).to_bits()).collect();
        let dn_su: Vec<u16> = (0..n_exp * d_exp).map(|_| half::f16::from_f32(det_f32(&mut seed, 0.8) + 0.5).to_bits()).collect();
        let dn_sv: Vec<u16> = (0..n_exp * d_lat).map(|_| half::f16::from_f32(det_f32(&mut seed, 0.8) + 0.5).to_bits()).collect();
        let up_sc: Vec<u16> = (0..n_exp * nbr_up * nbc_up).map(|_| half::f16::from_f32(0.08 + 0.02 * det_f32(&mut seed, 1.0).abs()).to_bits()).collect();
        let dn_sc: Vec<u16> = (0..n_exp * nbr_dn * nbc_dn).map(|_| half::f16::from_f32(0.08 + 0.02 * det_f32(&mut seed, 1.0).abs()).to_bits()).collect();
        let dup_su = dev.htod_sync_copy(&up_su).unwrap();
        let dup_sv = dev.htod_sync_copy(&up_sv).unwrap();
        let ddn_su = dev.htod_sync_copy(&dn_su).unwrap();
        let ddn_sv = dev.htod_sync_copy(&dn_sv).unwrap();
        let dup_sc = dev.htod_sync_copy(&up_sc).unwrap();
        let ddn_sc = dev.htod_sync_copy(&dn_sc).unwrap();

        let dx_rot = dev.alloc_zeros::<u16>(m * top_k * d_lat).unwrap();
        let dx_sc = dev.alloc_zeros::<f32>(m * top_k * nbc_up).unwrap();
        k.tfq5_prep_up_x(NcTfq5PrepUpXArgs {
            up_su: dp(&dup_su), x_bf16: dp(&dx), plan: dp(&dplan),
            x_rot: dp(&dx_rot), x_scale: dp(&dx_sc), top_k: top_k as i32, hidden: d_lat as i32,
        }, n_exp).unwrap();

        for rate_x2 in 3..=10i32 {
            let tw = 4usize * rate_x2 as usize;
            let up_stride = nbr_up * nbc_up * 64 * tw;
            let dn_stride = nbr_dn * nbc_dn * 64 * tw;
            let up_w: Vec<u32> = (0..n_exp * up_stride).map(|_| next_u32(&mut seed)).collect();
            let dn_w: Vec<u32> = (0..n_exp * dn_stride).map(|_| next_u32(&mut seed)).collect();
            let dup_w = dev.htod_sync_copy(&up_w).unwrap();
            let ddn_w = dev.htod_sync_copy(&dn_w).unwrap();

            let dact1 = dev.alloc_zeros::<u16>(m * top_k * d_exp).unwrap();
            let dasc1 = dev.alloc_zeros::<f32>(m * top_k * nbr_up).unwrap();
            let dact2 = dev.alloc_zeros::<u16>(m * top_k * d_exp).unwrap();
            let dasc2 = dev.alloc_zeros::<f32>(m * top_k * nbr_up).unwrap();
            let dpart = dev.alloc_zeros::<f32>(m * top_k * 2 * d_exp).unwrap();
            let dact_sk = dev.alloc_zeros::<u16>(m * top_k * d_exp).unwrap();
            let dasc_sk = dev.alloc_zeros::<f32>(m * top_k * nbr_up).unwrap();
            let dact_w = dev.alloc_zeros::<u16>(m * top_k * d_exp).unwrap();
            let dasc_w = dev.alloc_zeros::<f32>(m * top_k * nbr_up).unwrap();
            let droute1 = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
            let droute2 = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
            let droute_sk = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
            let droute_w = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();

            let mk_up = |act: u64, asc: u64| NcTfq5UpArgs {
                up_w: dp(&dup_w), up_scales: dp(&dup_sc), up_sv: dp(&dup_sv), down_su: dp(&ddn_su),
                lut_fp16: dp(&dlut), x_rot: dp(&dx_rot), x_scale: dp(&dx_sc), plan: dp(&dplan),
                act_rot: act, act_scale: asc, up_w_stride: up_stride as u64, up_word_offs: 0,
                top_k: top_k as i32, hidden: d_lat as i32, moe_ns: d_exp as i32, rate_x2, clamp_c, pad0: 0,
            };
            let mk_dn = |act: u64, asc: u64, out: u64| NcTfq5DownArgs {
                down_w: dp(&ddn_w), down_scales: dp(&ddn_sc), down_sv: dp(&ddn_sv),
                lut_fp16: dp(&dlut), act_rot: act, act_scale: asc, plan: dp(&dplan), route_out: out,
                dn_w_stride: dn_stride as u64, dn_word_offs: 0,
                top_k: top_k as i32, hidden: d_lat as i32, moe_ns: d_exp as i32, rate_x2,
            };

            // 1. g1
            let mut a1 = mk_up(dp(&dact1), dp(&dasc1));
            k.launch_struct("nemochonk_tfq5_up_g1", (n_exp as u32, nbr_up as u32, 1), (256, 1, 1), 0, &mut a1).unwrap();
            let mut d1 = mk_dn(dp(&dact1), dp(&dasc1), dp(&droute1));
            k.launch_struct("nemochonk_tfq5_down_g1", (n_exp as u32, nbr_dn as u32, 1), (256, 1, 1), 0, &mut d1).unwrap();

            // 2. g2
            let mut a2 = mk_up(dp(&dact2), dp(&dasc2));
            k.launch_struct("nemochonk_tfq5_up_g2", (n_exp as u32, nbr_up.div_ceil(2) as u32, 1), (256, 1, 1), 0, &mut a2).unwrap();
            let mut d2 = mk_dn(dp(&dact2), dp(&dasc2), dp(&droute2));
            k.launch_struct("nemochonk_tfq5_down_g2", (n_exp as u32, nbr_dn.div_ceil(2) as u32, 1), (256, 1, 1), 0, &mut d2).unwrap();

            // 3. up_g1_sk2 + epilogue + down_g1
            let mut ask = mk_up(dp(&dpart), dp(&dasc_sk));
            k.launch_struct("nemochonk_tfq5_up_g1_sk2", (n_exp as u32, nbr_up as u32, 2), (256, 1, 1), 0, &mut ask).unwrap();
            let mut aep = mk_up(dp(&dact_sk), dp(&dasc_sk));
            let mut part_ptr = dp(&dpart);
            let mut ep_ptrs: [*mut c_void; 2] = [
                &mut part_ptr as *mut u64 as *mut c_void,
                &mut aep as *mut NcTfq5UpArgs as *mut c_void,
            ];
            let f_ep = k.ptx.func("nemochonk_tfq5_up_sk2_epilogue").unwrap();
            k.ptx.bind_ctx().unwrap();
            unsafe {
                result::launch_kernel(
                    f_ep,
                    (n_exp as u32, nbr_up as u32, 1),
                    (32, 1, 1),
                    0,
                    k.cur_stream(),
                    &mut ep_ptrs,
                )
                .unwrap();
            }
            let mut dsk = mk_dn(dp(&dact_sk), dp(&dasc_sk), dp(&droute_sk));
            k.launch_struct("nemochonk_tfq5_down_g1", (n_exp as u32, nbr_dn as u32, 1), (256, 1, 1), 0, &mut dsk).unwrap();

            // 3b. Folded prologue + Split-K=2 (`m <= 6` eliminates `prep_up_x`) + `down_g1_sk2` + `down_sk2_epilogue`
            let dpart_dn = dev.alloc_zeros::<f32>(m * top_k * 2 * d_lat).unwrap();
            let dact_f = dev.alloc_zeros::<u16>(m * top_k * d_exp).unwrap();
            let dasc_f = dev.alloc_zeros::<f32>(m * top_k * nbr_up).unwrap();
            let dact_fsk = dev.alloc_zeros::<u16>(m * top_k * d_exp).unwrap();
            let dasc_fsk = dev.alloc_zeros::<f32>(m * top_k * nbr_up).unwrap();
            let droute_f = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
            let droute_dsk = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
            let mk_up_fold = |act: u64, asc: u64| NcTfq5UpArgs {
                up_w: dp(&dup_w), up_scales: dp(&dup_sc), up_sv: dp(&dup_sv), down_su: dp(&ddn_su),
                lut_fp16: dp(&dlut), x_rot: dp(&dx), x_scale: dp(&dup_su), plan: dp(&dplan),
                act_rot: act, act_scale: asc, up_w_stride: up_stride as u64, up_word_offs: 0,
                top_k: top_k as i32, hidden: d_lat as i32, moe_ns: d_exp as i32, rate_x2, clamp_c, pad0: 0,
            };
            let mut af = mk_up_fold(dp(&dact_f), dp(&dasc_f));
            k.launch_struct("nemochonk_tfq5_up_g1_fold", (n_exp as u32, nbr_up as u32, 1), (256, 1, 1), 0, &mut af).unwrap();
            let mut df = mk_dn(dp(&dact_f), dp(&dasc_f), dp(&droute_f));
            k.launch_struct("nemochonk_tfq5_down_g1", (n_exp as u32, nbr_dn as u32, 1), (256, 1, 1), 0, &mut df).unwrap();

            let mut afsk = mk_up_fold(dp(&dpart), dp(&dasc_fsk));
            k.launch_struct("nemochonk_tfq5_up_g1_fold_sk2", (n_exp as u32, nbr_up as u32, 2), (256, 1, 1), 0, &mut afsk).unwrap();
            let mut afep = mk_up_fold(dp(&dact_fsk), dp(&dasc_fsk));
            k.launch_tfq5_sk2_epilogue("nemochonk_tfq5_up_sk2_epilogue", dp(&dpart), &mut afep, n_exp, nbr_up).unwrap();
            k.tfq5_down_g(mk_dn(dp(&dact_fsk), dp(&dasc_fsk), dp(&droute_dsk)), n_exp, m, Some(dp(&dpart_dn))).unwrap();

            // 4. Untouched wide FP16 reference
            k.tfq5_up_w(NcTfq5WideArgs {
                w: dp(&dup_w), scales: dp(&dup_sc), su: dp(&dup_su), sv: dp(&dup_sv), next_su: dp(&ddn_su),
                lut: dp(&dlut), inp: dp(&dx), inp_scale: 0,
                list: dp(&dlist), off: dp(&doff), tile_e: dp(&dte), tile_s: dp(&dts), n_tiles: dp(&dnt),
                out: dp(&dact_w), out_scale: dp(&dasc_w), w_stride: up_stride as u64, word_offs: 0,
                top_k: top_k as i32, n_out: d_exp as i32, k_in: d_lat as i32, rate_x2, clamp_c, pad0: 0,
            }, max_tiles, false).unwrap();
            k.tfq5_down_w(NcTfq5WideArgs {
                w: dp(&ddn_w), scales: dp(&ddn_sc), su: 0, sv: dp(&ddn_sv), next_su: 0,
                lut: dp(&dlut), inp: dp(&dact_w), inp_scale: dp(&dasc_w),
                list: dp(&dlist), off: dp(&doff), tile_e: dp(&dte), tile_s: dp(&dts), n_tiles: dp(&dnt),
                out: dp(&droute_w), out_scale: 0, w_stride: dn_stride as u64, word_offs: 0,
                top_k: top_k as i32, n_out: d_lat as i32, k_in: d_exp as i32, rate_x2, clamp_c, pad0: 0,
            }, max_tiles, false).unwrap();
            k.sync().unwrap();

            let r1 = dev.dtoh_sync_copy(&droute1).unwrap();
            let r2 = dev.dtoh_sync_copy(&droute2).unwrap();
            let rsk = dev.dtoh_sync_copy(&droute_sk).unwrap();
            let rf = dev.dtoh_sync_copy(&droute_f).unwrap();
            let rdsk = dev.dtoh_sync_copy(&droute_dsk).unwrap();
            let rw = dev.dtoh_sync_copy(&droute_w).unwrap();
            for i in 0..r1.len() {
                assert_eq!(r1[i].to_bits(), r2[i].to_bits(), "rx2={rate_x2} g1 != g2 at {i}: {} vs {}", r1[i], r2[i]);
            }
            let (c_sk, md_sk) = cos_and_max(&r1, &rsk);
            let (c_f, md_f) = cos_and_max(&r1, &rf);
            let (c_dsk, md_dsk) = cos_and_max(&r1, &rdsk);
            let (c_w, md_w) = cos_and_max(&r1, &rw);
            eprintln!("[gpu_test] NemoChonk TFQ5 rx2={rate_x2:2}: g1==g2 | sk2 cos={c_sk:.7} | fold cos={c_f:.7} | fold+dsk2 cos={c_dsk:.7} | wide_fp16 cos={c_w:.7}");
            assert!(c_sk > 0.999999 && md_sk < 1e-4, "rx2={rate_x2} g1 vs sk2 mismatch: cos={c_sk} md={md_sk}");
            assert!(c_f > 0.999999 && md_f < 1e-4, "rx2={rate_x2} g1 vs fold mismatch: cos={c_f} md={md_f}");
            assert!(c_dsk > 0.999999 && md_dsk < 1e-4, "rx2={rate_x2} g1 vs fold+dsk2 mismatch: cos={c_dsk} md={md_dsk}");
            assert!(c_w > 0.999999 && md_w < 1e-4, "rx2={rate_x2} g1 vs wide_fp16 mismatch: cos={c_w} md={md_w}");
        }
    }

    #[test]
    fn wide_res_fused_vectorized_gpu_parity() {
        let dev = CudaDevice::new(0).expect("CUDA dev 0");
        let k = NemoChonkKernels::load(&dev).expect("NemoChonk kernels");
        let dp = |s: &cudarc::driver::CudaSlice<u16>| *s.device_ptr();
        let dpf = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr();

        for &dim in &[3072usize, 5120usize] {
            for &m in &[1usize, 5usize, 16usize] {
                let n_r = m * 3 * dim;
                let n_x = m * dim;
                let mut r_host = vec![0u16; n_r];
                let mut u1_host = vec![0u16; n_x];
                let mut u2_host = vec![0u16; n_x];
                let mut nw_a_host = vec![0u16; dim];
                let mut nw_b_host = vec![0u16; dim];
                for i in 0..n_r {
                    r_host[i] = f32_to_bf16((((i * 37 + 11) % 251) as f32 - 125.0) * 0.013);
                }
                for i in 0..n_x {
                    u1_host[i] = f32_to_bf16((((i * 53 + 7) % 199) as f32 - 99.0) * 0.017);
                    u2_host[i] = f32_to_bf16((((i * 29 + 3) % 173) as f32 - 86.0) * 0.011);
                }
                for i in 0..dim {
                    nw_a_host[i] = f32_to_bf16(0.8 + ((i % 41) as f32) * 0.01);
                    nw_b_host[i] = f32_to_bf16(1.1 - ((i % 37) as f32) * 0.01);
                }
                let wr_log = vec![0.4f32, -0.3, 0.9];
                let ret_log = vec![1.2f32, 0.2, -0.5];
                let rl_a = vec![-0.2f32, 0.5, 0.1];
                let rl_b = vec![0.7f32, -0.4, 0.3];
                let max_forget = 0.5f32;
                let eps = 1e-5f32;

                let dr_ref = dev.htod_sync_copy(&r_host).unwrap();
                let dr_fus = dev.htod_sync_copy(&r_host).unwrap();
                let du1 = dev.htod_sync_copy(&u1_host).unwrap();
                let du2 = dev.htod_sync_copy(&u2_host).unwrap();
                let dnw_a = dev.htod_sync_copy(&nw_a_host).unwrap();
                let dnw_b = dev.htod_sync_copy(&nw_b_host).unwrap();
                let dwr = dev.htod_sync_copy(&wr_log).unwrap();
                let dret = dev.htod_sync_copy(&ret_log).unwrap();
                let drla = dev.htod_sync_copy(&rl_a).unwrap();
                let drlb = dev.htod_sync_copy(&rl_b).unwrap();
                let do_a_ref = dev.alloc_zeros::<u16>(n_x).unwrap();
                let do_b_ref = dev.alloc_zeros::<u16>(n_x).unwrap();
                let do_a_fus = dev.alloc_zeros::<u16>(n_x).unwrap();
                let do_b_fus = dev.alloc_zeros::<u16>(n_x).unwrap();

                k.wide_write(dp(&dr_ref), dp(&du1), dp(&du2), dpf(&dwr), dpf(&dret), m, dim, max_forget).unwrap();
                k.wide_read_dual_norm(dp(&dr_ref), dpf(&drla), dp(&dnw_a), dpf(&drlb), dp(&dnw_b), dp(&do_a_ref), dp(&do_b_ref), m, dim, eps).unwrap();
                k.wide_write_read_norm(
                    dp(&dr_fus), dp(&du1), dp(&du2), dpf(&dwr), dpf(&dret), max_forget,
                    dpf(&drla), dp(&dnw_a), dp(&do_a_fus),
                    dpf(&drlb), dp(&dnw_b), dp(&do_b_fus),
                    m, dim, eps,
                ).unwrap();
                k.sync().unwrap();

                let rr = dev.dtoh_sync_copy(&dr_ref).unwrap();
                let rf = dev.dtoh_sync_copy(&dr_fus).unwrap();
                assert_eq!(rr, rf, "R mismatch for dim={dim} m={m}");

                let oa_r = dev.dtoh_sync_copy(&do_a_ref).unwrap();
                let oa_f = dev.dtoh_sync_copy(&do_a_fus).unwrap();
                assert_eq!(oa_r, oa_f, "out_a mismatch for dim={dim} m={m}");

                let ob_r = dev.dtoh_sync_copy(&do_b_ref).unwrap();
                let ob_f = dev.dtoh_sync_copy(&do_b_fus).unwrap();
                assert_eq!(ob_r, ob_f, "out_b mismatch for dim={dim} m={m}");

                // CPU reference check on out_a
                let sig = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
                let g: Vec<f32> = wr_log.iter().map(|&w| 2.0 * sig(w)).collect();
                let a: Vec<f32> = ret_log.iter().map(|&r| 1.0 - max_forget * sig(-r)).collect();
                let fa: Vec<f32> = rl_a.iter().map(|&r| crate::nemochonk::config::bf16_to_f32(f32_to_bf16(sig(r)))).collect();
                let mut cpu_a = vec![0.0f32; n_x];
                let mut gpu_a = vec![0.0f32; n_x];
                for row in 0..m {
                    let mut mixed = vec![0.0f32; dim];
                    let mut sq = 0.0f32;
                    for col in 0..dim {
                        let u = crate::nemochonk::config::bf16_to_f32(u1_host[row * dim + col])
                              + crate::nemochonk::config::bf16_to_f32(u2_host[row * dim + col]);
                        let mut mx = 0.0f32;
                        for s in 0..3 {
                            let r0 = crate::nemochonk::config::bf16_to_f32(r_host[(row * 3 + s) * dim + col]);
                            let rn = crate::nemochonk::config::bf16_to_f32(f32_to_bf16(a[s] * r0 + g[s] * u));
                            mx += fa[s] * rn;
                        }
                        let mxb = crate::nemochonk::config::bf16_to_f32(f32_to_bf16(mx));
                        mixed[col] = mxb;
                        sq += mxb * mxb;
                    }
                    let inv = 1.0 / (sq / (dim as f32) + eps).sqrt();
                    for col in 0..dim {
                        let nw = crate::nemochonk::config::bf16_to_f32(nw_a_host[col]);
                        cpu_a[row * dim + col] = crate::nemochonk::config::bf16_to_f32(f32_to_bf16(mixed[col] * inv * nw));
                        gpu_a[row * dim + col] = crate::nemochonk::config::bf16_to_f32(oa_f[row * dim + col]);
                    }
                }
                let (c_a, md_a) = cos_and_max(&cpu_a, &gpu_a);
                assert!(c_a > 0.99999 && md_a < 2e-2, "dim={dim} m={m} CPU vs GPU mismatch: cos={c_a} md={md_a}");
            }
        }
    }

    #[test]
    fn dsa_warp_splitk_and_hist_topk_gpu_parity() {
        let dev = CudaDevice::new(0).expect("CUDA dev 0");
        let k = NemoChonkKernels::load(&dev).expect("NemoChonk kernels");
        let dp = |s: &cudarc::driver::CudaSlice<u16>| *s.device_ptr();
        let dpf = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr();
        let dpi = |s: &cudarc::driver::CudaSlice<i32>| *s.device_ptr();
        let dpu = |s: &cudarc::driver::CudaSlice<u32>| *s.device_ptr();
        let dpb = |s: &cudarc::driver::CudaSlice<u8>| *s.device_ptr();
        let dpq = |s: &cudarc::driver::CudaSlice<u64>| *s.device_ptr();

        // 1. Histogram Top-K parity (`ST-ATTN-076` + `ST-ATTN-023`: n_I=4 SMEM & n_I=16 global hist, tc_wide, tie-break)
        let topk = 2048usize;
        let slen = 4096usize;
        let m = 16usize;
        let start_pos = slen - m;
        let dk_dummy = dev.alloc_zeros::<u16>(slen * 256).unwrap();
        let dkv_dummy = dev.alloc_zeros::<u8>(slen * 528).unwrap();
        let didx_k = dev.alloc_zeros::<u8>(slen * 132).unwrap();
        let mut k_bf = vec![0u16; slen * 128];
        for i in 0..k_bf.len() {
            k_bf[i] = f32_to_bf16((((i * 17 + 9) % 113) as f32 - 56.0) * 0.025);
        }
        let dk_bf = dev.htod_sync_copy(&k_bf).unwrap();
        k.dsa_kv_write(dp(&dk_dummy), dp(&dk_dummy), dp(&dk_bf), dpb(&dkv_dummy), dpb(&didx_k), 0, slen, 0, 0, 256, 256).unwrap();
        for &n_i in &[4usize, 16usize] {
            let mut q_bf = vec![0u16; m * n_i * 128];
            let mut w_bf = vec![0u16; m * n_i];
            for i in 0..q_bf.len() {
                q_bf[i] = f32_to_bf16((((i * 31 + 5) % 127) as f32 - 63.0) * 0.02);
            }
            for i in 0..w_bf.len() {
                w_bf[i] = f32_to_bf16((((i * 19 + 3) % 53) as f32 - 20.0) * 0.03);
            }
            let dq_bf = dev.htod_sync_copy(&q_bf).unwrap();
            let dw_bf = dev.htod_sync_copy(&w_bf).unwrap();
            let dq_fp8 = dev.alloc_zeros::<u8>(m * n_i * 128).unwrap();
            let dw_eff = dev.alloc_zeros::<f32>(m * n_i).unwrap();
            let scores = dev.alloc_zeros::<f32>(m * slen).unwrap();
            let hist = dev.alloc_zeros::<u32>(m * 256).unwrap();
            let tk_hist = dev.alloc_zeros::<i32>(m * topk).unwrap();
            let tk_ref = dev.alloc_zeros::<i32>(m * topk).unwrap();
            k.dsa_idx_prep_q(dp(&dq_bf), dp(&dw_bf), dpb(&dq_fp8), dpf(&dw_eff), m, n_i, ((128 * n_i) as f32).sqrt().recip()).unwrap();
            k.dsa_idx_score(dpb(&dq_fp8), dpf(&dw_eff), dpb(&didx_k), dpf(&scores), dpu(&hist), 0, m, n_i, start_pos, slen, slen).unwrap();
            k.dsa_select_topk(dpf(&scores), dpu(&hist), dpi(&tk_hist), 0, m, start_pos, slen, topk).unwrap();
            k.dsa_select_topk(dpf(&scores), 0, dpi(&tk_ref), 0, m, start_pos, slen, topk).unwrap();
            k.sync().unwrap();

            let h_scores = dev.dtoh_sync_copy(&scores).unwrap();
            let h_tk_h = dev.dtoh_sync_copy(&tk_hist).unwrap();
            let h_tk_r = dev.dtoh_sync_copy(&tk_ref).unwrap();
            for r in 0..m {
                let a = &h_tk_h[r * topk..(r + 1) * topk];
                let b = &h_tk_r[r * topk..(r + 1) * topk];
                assert_eq!(a, b, "n_i={n_i} histogram vs radix topk mismatch on row {r}");
                assert!(a.windows(2).all(|w| w[0] < w[1]), "n_i={n_i} topk not strictly sorted ascending on row {r}");
                let q_len = start_pos + r + 1;
                let row_sc = &h_scores[r * slen..r * slen + q_len];
                let mut order: Vec<(f32, usize)> = row_sc.iter().enumerate().map(|(idx, &v)| (v, idx)).collect();
                order.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
                let mut exp_ids: Vec<i32> = order[..topk].iter().map(|&(_, id)| id as i32).collect();
                exp_ids.sort_unstable();
                assert_eq!(a, exp_ids.as_slice(), "n_i={n_i} GPU topk != CPU ground-truth topk on row {r}");
            }
        }

        // 2. Vectorized Warp Split-K across ALL 4 KV modes (0=FP8, 1=BF16, 2=BF12, 3=NVFP4) + Batched Split-K!
        let m_q = 2usize;
        let h = 16usize;
        let seq_kv = 260usize;
        let sp0 = seq_kv - m_q;
        let qkv_stride = (h + 2) * 256;
        let mut qkv_host = vec![0u16; seq_kv * qkv_stride];
        for i in 0..qkv_host.len() {
            qkv_host[i] = f32_to_bf16((((i * 41 + 13) % 211) as f32 - 105.0) * 0.015);
        }
        let dqkv = dev.htod_sync_copy(&qkv_host).unwrap();
        let dq_off = dp(&dqkv) + (sp0 * qkv_stride * 2) as u64;
        let k_ptr0 = dp(&dqkv) + (h * 256 * 2) as u64;
        let v_ptr0 = k_ptr0 + (256 * 2) as u64;

        let po = dev.alloc_zeros::<f32>(m_q * h * 8 * 256).unwrap();
        let pm = dev.alloc_zeros::<f32>(m_q * h * 8).unwrap();
        let pl = dev.alloc_zeros::<f32>(m_q * h * 8).unwrap();
        let out_sp = dev.alloc_zeros::<u16>(m_q * h * 256).unwrap();
        let out_tc = dev.alloc_zeros::<u16>(m_q * h * 256).unwrap();
        let out_bat = dev.alloc_zeros::<u16>(m_q * h * 256).unwrap();
        let row_lane = dev.htod_sync_copy(&vec![0i32, 1i32]).unwrap();
        let row_pos = dev.htod_sync_copy(&vec![sp0 as i32, (sp0 + 1) as i32]).unwrap();

        for &kv_mode in &[0i32, 1, 2, 3] {
            let stride = match kv_mode { 0 => 528usize, 1 => 1024, 2 => 800, _ => 296 };
            let dkv = dev.alloc_zeros::<u8>(seq_kv * stride).unwrap();
            k.dsa_kv_write(k_ptr0, v_ptr0, 0, dpb(&dkv), 0, 0, seq_kv, 0, kv_mode, qkv_stride, qkv_stride).unwrap();
            k.dsa_mqa_attn(dq_off, dpb(&dkv), 0, dpf(&po), dpf(&pm), dpf(&pl), dp(&out_sp), 0, m_q, h, sp0, 2048, 8, kv_mode, qkv_stride).unwrap();
            let kv_ptrs = dev.htod_sync_copy(&[dpb(&dkv), dpb(&dkv)]).unwrap();
            k.dsa_mqa_attn_batched(dq_off, dpq(&kv_ptrs), 0, dpf(&po), dpf(&pm), dpf(&pl), dp(&out_bat), dpi(&row_lane), dpi(&row_pos), m_q, h, 2048, 8, kv_mode, qkv_stride).unwrap();
            k.dsa_sparse_mqa_tc(dq_off, dpb(&dkv), 0, dp(&out_tc), 0, m_q, h, sp0, 2048, kv_mode, qkv_stride).unwrap();
            k.sync().unwrap();

            let h_sp: Vec<f32> = dev.dtoh_sync_copy(&out_sp).unwrap().into_iter().map(crate::nemochonk::config::bf16_to_f32).collect();
            let h_bat: Vec<f32> = dev.dtoh_sync_copy(&out_bat).unwrap().into_iter().map(crate::nemochonk::config::bf16_to_f32).collect();
            let h_tc: Vec<f32> = dev.dtoh_sync_copy(&out_tc).unwrap().into_iter().map(crate::nemochonk::config::bf16_to_f32).collect();
            assert_eq!(h_sp, h_bat, "kv_mode={kv_mode} split vs batched mismatch");
            let (cos, md) = cos_and_max(&h_sp, &h_tc);
            assert!(cos > 0.9999 && md < 1.5e-2, "kv_mode={kv_mode} splitk vs TC mismatch: cos={cos} md={md}");
        }
    }

    #[test]
    fn nemochonk_tfq5_wide_fp8_e2e_gpu_parity() {
        use crate::nemochonk::tfq5::f32_to_e4m3_fn;
        let dev = CudaDevice::new(0).expect("CUDA dev 0");
        let k = NemoChonkKernels::load(&dev).expect("NemoChonk kernels");
        let dp = |s: &cudarc::driver::CudaSlice<u16>| *s.device_ptr();
        let dpf = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr();
        let dpi = |s: &cudarc::driver::CudaSlice<i32>| *s.device_ptr();
        let dpu = |s: &cudarc::driver::CudaSlice<u32>| *s.device_ptr();
        let dpb = |s: &cudarc::driver::CudaSlice<u8>| *s.device_ptr();

        let mut seed = 0x5EED_CAFE_1234u64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };
        let det_f32 = |s: &mut u64, amp: f32| -> f32 {
            let u = (next_u32(s) & 0xFFFF) as f32 / 65535.0;
            (u * 2.0 - 1.0) * amp
        };
        let cos_and_max = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut md = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                md = md.max((x - y).abs());
            }
            (dot / (na.sqrt() * nb.sqrt()).max(1e-30), md)
        };

        let n_exp = 3usize;
        let top_k = 2usize;
        let d_lat = 256usize;
        let d_exp = 256usize;
        let clamp_c = 16.0f32;
        let nbr_up = d_exp / 128;
        let nbc_up = d_lat / 128;
        let nbr_dn = d_lat / 128;
        let nbc_dn = d_exp / 128;

        let mut lut_fp16 = vec![0u16; 2048];
        let mut lut_e4m3 = vec![0u8; 2048];
        for i in 0..2048usize {
            let v = det_f32(&mut seed, 1.5);
            let h = half::f16::from_f32(v);
            lut_fp16[i] = h.to_bits();
            lut_e4m3[i] = f32_to_e4m3_fn(h.to_f32());
        }
        let dlut16 = dev.htod_sync_copy(&lut_fp16).unwrap();
        let dlut8 = dev.htod_sync_copy(&lut_e4m3).unwrap();

        let up_su: Vec<u16> = (0..n_exp * d_lat).map(|_| half::f16::from_f32(det_f32(&mut seed, 0.8) + 0.5).to_bits()).collect();
        let up_sv: Vec<u16> = (0..n_exp * d_exp).map(|_| half::f16::from_f32(det_f32(&mut seed, 0.8) + 0.5).to_bits()).collect();
        let dn_su: Vec<u16> = (0..n_exp * d_exp).map(|_| half::f16::from_f32(det_f32(&mut seed, 0.8) + 0.5).to_bits()).collect();
        let dn_sv: Vec<u16> = (0..n_exp * d_lat).map(|_| half::f16::from_f32(det_f32(&mut seed, 0.8) + 0.5).to_bits()).collect();
        let up_sc: Vec<u16> = (0..n_exp * nbr_up * nbc_up).map(|_| half::f16::from_f32(0.08 + 0.02 * det_f32(&mut seed, 1.0).abs()).to_bits()).collect();
        let dn_sc: Vec<u16> = (0..n_exp * nbr_dn * nbc_dn).map(|_| half::f16::from_f32(0.08 + 0.02 * det_f32(&mut seed, 1.0).abs()).to_bits()).collect();
        let dup_su = dev.htod_sync_copy(&up_su).unwrap();
        let dup_sv = dev.htod_sync_copy(&up_sv).unwrap();
        let ddn_su = dev.htod_sync_copy(&dn_su).unwrap();
        let ddn_sv = dev.htod_sync_copy(&dn_sv).unwrap();
        let dup_sc = dev.htod_sync_copy(&up_sc).unwrap();
        let ddn_sc = dev.htod_sync_copy(&dn_sc).unwrap();

        let m = 65usize; // forces 2 wide tiles (64 + 1) on an expert!
        let x_bf16: Vec<u16> = (0..m * d_lat).map(|_| f32_to_bf16(det_f32(&mut seed, 0.9))).collect();
        let mut ids = Vec::with_capacity(m * top_k);
        for t in 0..m {
            // Route every token through expert 0 so expert 0 gets 65 rows (> 64 tile boundary), plus e1/e2.
            ids.push(0);
            ids.push(if t < 1 { 2 } else { 1 });
        }
        let dx = dev.htod_sync_copy(&x_bf16).unwrap();
        let dids = dev.htod_sync_copy(&ids).unwrap();
        let dslot = dev.alloc_zeros::<i32>(m * top_k).unwrap();
        let max_tiles = n_exp + (m * top_k) / 64 + 4;
        let dcnt = dev.alloc_zeros::<i32>(n_exp).unwrap();
        let doff = dev.alloc_zeros::<i32>(n_exp + 1).unwrap();
        let dlist = dev.alloc_zeros::<i32>(m * top_k).unwrap();
        let dte = dev.alloc_zeros::<i32>(max_tiles).unwrap();
        let dts = dev.alloc_zeros::<i32>(max_tiles).unwrap();
        let dnt = dev.alloc_zeros::<i32>(1).unwrap();
        k.mx_plan_w(NcMxPlanWArgs {
            ids: dpi(&dids), cnt: dpi(&dcnt), off: dpi(&doff), list: dpi(&dlist),
            tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
            slot_of_e: 0, owner_of_e: 0, mirror_of_e: 0, route_local_slot: dpi(&dslot),
            rows: m as i32, top_k: top_k as i32, e_first: 0, n_local: n_exp as i32,
            max_tiles: max_tiles as i32, tt: 64, my_rank: 0, world: 1,
        }).unwrap();

        for rate_x2 in 3..=10i32 {
            let tw = 4usize * rate_x2 as usize;
            let up_stride = nbr_up * nbc_up * 64 * tw;
            let dn_stride = nbr_dn * nbc_dn * 64 * tw;
            let up_w: Vec<u32> = (0..n_exp * up_stride).map(|_| next_u32(&mut seed)).collect();
            let dn_w: Vec<u32> = (0..n_exp * dn_stride).map(|_| next_u32(&mut seed)).collect();
            let dup_w = dev.htod_sync_copy(&up_w).unwrap();
            let ddn_w = dev.htod_sync_copy(&dn_w).unwrap();

            let dact8 = dev.alloc_zeros::<u16>(m * top_k * d_exp).unwrap();
            let dasc8 = dev.alloc_zeros::<f32>(m * top_k * nbr_up).unwrap();
            let droute8 = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();

            let dact16 = dev.alloc_zeros::<u16>(m * top_k * d_exp).unwrap();
            let dasc16 = dev.alloc_zeros::<f32>(m * top_k * nbr_up).unwrap();
            let droute16 = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
            let droute8_nb1 = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();

            // ST-GEMM-053 + ST-MOE-055 + ST-PTX-008 + ST-MOE-050 FP8 wide path (`nb2` + `nb1` check)
            k.tfq5_up_w(NcTfq5WideArgs {
                w: dpu(&dup_w), scales: dp(&dup_sc), su: dp(&dup_su), sv: dp(&dup_sv), next_su: dp(&ddn_su),
                lut: dpb(&dlut8), inp: dp(&dx), inp_scale: 0,
                list: dpi(&dlist), off: dpi(&doff), tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                out: dp(&dact8), out_scale: dpf(&dasc8), w_stride: up_stride as u64, word_offs: 0,
                top_k: top_k as i32, n_out: d_exp as i32, k_in: d_lat as i32, rate_x2, clamp_c, pad0: 0,
            }, max_tiles, true).unwrap();
            k.tfq5_down_w(NcTfq5WideArgs {
                w: dpu(&ddn_w), scales: dp(&ddn_sc), su: 0, sv: dp(&ddn_sv), next_su: 0,
                lut: dpb(&dlut8), inp: dp(&dact8), inp_scale: dpf(&dasc8),
                list: dpi(&dlist), off: dpi(&doff), tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                out: dpf(&droute8), out_scale: 0, w_stride: dn_stride as u64, word_offs: 0,
                top_k: top_k as i32, n_out: d_lat as i32, k_in: d_exp as i32, rate_x2, clamp_c, pad0: 0,
            }, max_tiles, true).unwrap();
            let mut dnb1 = NcTfq5WideArgs {
                w: dpu(&ddn_w), scales: dp(&ddn_sc), su: 0, sv: dp(&ddn_sv), next_su: 0,
                lut: dpb(&dlut8), inp: dp(&dact8), inp_scale: dpf(&dasc8),
                list: dpi(&dlist), off: dpi(&doff), tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                out: dpf(&droute8_nb1), out_scale: 0, w_stride: dn_stride as u64, word_offs: 0,
                top_k: top_k as i32, n_out: d_lat as i32, k_in: d_exp as i32, rate_x2, clamp_c, pad0: 0,
            };
            k.launch_struct("nemochonk_tfq5_down_w_fp8", ((d_lat / 128) as u32, max_tiles.max(1) as u32, 1), (256, 1, 1), 0, &mut dnb1).unwrap();

            // FP16 wide reference
            k.tfq5_up_w(NcTfq5WideArgs {
                w: dpu(&dup_w), scales: dp(&dup_sc), su: dp(&dup_su), sv: dp(&dup_sv), next_su: dp(&ddn_su),
                lut: dp(&dlut16), inp: dp(&dx), inp_scale: 0,
                list: dpi(&dlist), off: dpi(&doff), tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                out: dp(&dact16), out_scale: dpf(&dasc16), w_stride: up_stride as u64, word_offs: 0,
                top_k: top_k as i32, n_out: d_exp as i32, k_in: d_lat as i32, rate_x2, clamp_c, pad0: 0,
            }, max_tiles, false).unwrap();
            k.tfq5_down_w(NcTfq5WideArgs {
                w: dpu(&ddn_w), scales: dp(&ddn_sc), su: 0, sv: dp(&ddn_sv), next_su: 0,
                lut: dp(&dlut16), inp: dp(&dact16), inp_scale: dpf(&dasc16),
                list: dpi(&dlist), off: dpi(&doff), tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                out: dpf(&droute16), out_scale: 0, w_stride: dn_stride as u64, word_offs: 0,
                top_k: top_k as i32, n_out: d_lat as i32, k_in: d_exp as i32, rate_x2, clamp_c, pad0: 0,
            }, max_tiles, false).unwrap();
            k.sync().unwrap();

            let r8 = dev.dtoh_sync_copy(&droute8).unwrap();
            let r8_nb1 = dev.dtoh_sync_copy(&droute8_nb1).unwrap();
            let r16 = dev.dtoh_sync_copy(&droute16).unwrap();
            assert!(r8.iter().all(|v| v.is_finite()), "rx2={rate_x2} non-finite in wide fp8");
            let (c_nb, md_nb) = cos_and_max(&r8, &r8_nb1);
            let (cos, md) = cos_and_max(&r8, &r16);
            eprintln!("[gpu_test] wide FP8 rx2={rate_x2:2}: nb2 vs nb1 cos={c_nb:.7} md={md_nb:.2e} | fp8 vs fp16 cos={cos:.6} md={md:.3e}");
            assert!(c_nb > 0.999999 && md_nb < 1e-5, "rx2={rate_x2} nb2 vs nb1 mismatch: cos={c_nb} md={md_nb}");
            assert!(cos > 0.992, "rx2={rate_x2} wide fp8 vs fp16 mismatch: cos={cos} md={md}");
        }
    }

    #[test]
    fn nemochonk_moe_tile_boundary_gpu_parity() {
        use crate::nemochonk::pack::{
            pack_nemochonk_mxfp4_w1, pack_nemochonk_mxfp4_w2, NemoChonkExpertGeom,
        };
        use crate::nemochonk::tfq5::f32_to_e4m3_fn;
        // ST-MOE-052 boundary tile invariants (`m = 63, 64, 65, 127, 128, 129`, empty + 1-row last expert, EP sub-shard)
        let dev = CudaDevice::new(0).expect("CUDA dev 0");
        let k = NemoChonkKernels::load(&dev).expect("NemoChonk kernels");
        let dp = |s: &cudarc::driver::CudaSlice<u16>| *s.device_ptr();
        let dpf = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr();
        let dpi = |s: &cudarc::driver::CudaSlice<i32>| *s.device_ptr();
        let dpu = |s: &cudarc::driver::CudaSlice<u32>| *s.device_ptr();
        let dpb = |s: &cudarc::driver::CudaSlice<u8>| *s.device_ptr();

        let mut seed = 0xB0AD_A242_9001u64;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *s
        };
        let det_f32 = |s: &mut u64, amp: f32| -> f32 {
            let u = ((next_u64(s) >> 32) & 0xFFFF) as f32 / 65535.0;
            (u * 2.0 - 1.0) * amp
        };
        let cos_and_max = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut md = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                md = md.max((x - y).abs());
            }
            (dot / (na.sqrt() * nb.sqrt()).max(1e-30), md)
        };

        let n_local = 4usize;
        let e_first = 2usize; // EP sub-shard covering experts [2, 3, 4, 5]
        let top_k = 2usize;
        let d_lat = 256usize;
        let d_exp = 256usize;
        let clamp_c = 16.0f32;
        let geom = NemoChonkExpertGeom::full(d_lat, d_exp);
        let w1_eb = geom.w1_bytes();
        let w2_eb = geom.w2_bytes();
        let mut w1_host = vec![0u8; n_local * w1_eb];
        let mut w2_host = vec![0u8; n_local * w2_eb];
        for e in 0..n_local {
            let w1: Vec<u8> = (0..d_exp * (d_lat / 2)).map(|_| (next_u64(&mut seed) >> 24) as u8).collect();
            let s1: Vec<u8> = (0..d_exp * (d_lat / 32)).map(|_| 118 + (next_u64(&mut seed) % 5) as u8).collect();
            let w2: Vec<u8> = (0..d_lat * (d_exp / 2)).map(|_| (next_u64(&mut seed) >> 24) as u8).collect();
            let s2: Vec<u8> = (0..d_lat * (d_exp / 32)).map(|_| 118 + (next_u64(&mut seed) % 5) as u8).collect();
            pack_nemochonk_mxfp4_w1(&mut w1_host[e * w1_eb..(e + 1) * w1_eb], &w1, &s1, &geom).unwrap();
            pack_nemochonk_mxfp4_w2(&mut w2_host[e * w2_eb..(e + 1) * w2_eb], &w2, &s2, &geom).unwrap();
        }
        let dw1 = dev.htod_sync_copy(&w1_host).unwrap();
        let dw2 = dev.htod_sync_copy(&w2_host).unwrap();

        let rate_x2 = 6i32;
        let tw = 4usize * rate_x2 as usize;
        let nbr_up = d_exp / 128;
        let nbc_up = d_lat / 128;
        let nbr_dn = d_lat / 128;
        let nbc_dn = d_exp / 128;
        let up_stride = nbr_up * nbc_up * 64 * tw;
        let dn_stride = nbr_dn * nbc_dn * 64 * tw;
        let mut lut_fp16 = vec![0u16; 2048];
        let mut lut_e4m3 = vec![0u8; 2048];
        for i in 0..2048usize {
            let v = det_f32(&mut seed, 1.4);
            let h = half::f16::from_f32(v);
            lut_fp16[i] = h.to_bits();
            lut_e4m3[i] = f32_to_e4m3_fn(h.to_f32());
        }
        let dlut16 = dev.htod_sync_copy(&lut_fp16).unwrap();
        let dlut8 = dev.htod_sync_copy(&lut_e4m3).unwrap();
        let tup_w = dev.htod_sync_copy(&(0..n_local * up_stride).map(|_| (next_u64(&mut seed) >> 32) as u32).collect::<Vec<_>>()).unwrap();
        let tdn_w = dev.htod_sync_copy(&(0..n_local * dn_stride).map(|_| (next_u64(&mut seed) >> 32) as u32).collect::<Vec<_>>()).unwrap();
        let tup_su = dev.htod_sync_copy(&(0..n_local * d_lat).map(|_| half::f16::from_f32(0.8).to_bits()).collect::<Vec<_>>()).unwrap();
        let tup_sv = dev.htod_sync_copy(&(0..n_local * d_exp).map(|_| half::f16::from_f32(0.8).to_bits()).collect::<Vec<_>>()).unwrap();
        let tdn_su = dev.htod_sync_copy(&(0..n_local * d_exp).map(|_| half::f16::from_f32(0.8).to_bits()).collect::<Vec<_>>()).unwrap();
        let tdn_sv = dev.htod_sync_copy(&(0..n_local * d_lat).map(|_| half::f16::from_f32(0.8).to_bits()).collect::<Vec<_>>()).unwrap();
        let tup_sc = dev.htod_sync_copy(&(0..n_local * nbr_up * nbc_up).map(|_| half::f16::from_f32(0.08).to_bits()).collect::<Vec<_>>()).unwrap();
        let tdn_sc = dev.htod_sync_copy(&(0..n_local * nbr_dn * nbc_dn).map(|_| half::f16::from_f32(0.08).to_bits()).collect::<Vec<_>>()).unwrap();

        for &m in &[63usize, 64, 65, 127, 128, 129] {
            let x_bf16: Vec<u16> = (0..m * d_lat).map(|_| f32_to_bf16(det_f32(&mut seed, 0.9))).collect();
            let mut ids = Vec::with_capacity(m * top_k);
            for t in 0..m {
                // slot 0 hits local expert 0 (gid 2) for ALL m rows (exact 63/64/65/127/128/129 boundary!)
                // slot 1 hits local expert 3 (gid 5, LAST expert) ONLY on t=0 (1-row last expert!),
                // local expert 1 left EMPTY (0 rows), other rows go out-of-shard (gid 0)!
                ids.push(e_first as i32);
                ids.push(if t == 0 { (e_first + 3) as i32 } else { 0 });
            }
            let dx = dev.htod_sync_copy(&x_bf16).unwrap();
            let dids = dev.htod_sync_copy(&ids).unwrap();
            let dslot = dev.alloc_zeros::<i32>(m * top_k).unwrap();
            let max_tiles = n_local + (m * top_k) / 64 + 8;
            let dcnt = dev.alloc_zeros::<i32>(n_local).unwrap();
            let doff = dev.alloc_zeros::<i32>(n_local + 1).unwrap();
            let dlist = dev.alloc_zeros::<i32>(m * top_k).unwrap();
            let dte = dev.alloc_zeros::<i32>(max_tiles).unwrap();
            let dts = dev.alloc_zeros::<i32>(max_tiles).unwrap();
            let dnt = dev.alloc_zeros::<i32>(1).unwrap();

            k.mx_plan_w(NcMxPlanWArgs {
                ids: dpi(&dids), cnt: dpi(&dcnt), off: dpi(&doff), list: dpi(&dlist),
                tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                slot_of_e: 0, owner_of_e: 0, mirror_of_e: 0, route_local_slot: dpi(&dslot),
                rows: m as i32, top_k: top_k as i32, e_first: e_first as i32, n_local: n_local as i32,
                max_tiles: max_tiles as i32, tt: 64, my_rank: 0, world: 1,
            }).unwrap();

            let ldhs = (geom.ns / 32).next_multiple_of(4);
            let dxq = dev.alloc_zeros::<u8>(m * d_lat).unwrap();
            let dxs = dev.alloc_zeros::<u8>(m * (d_lat / 32)).unwrap();
            let dhq = dev.alloc_zeros::<u8>(m * top_k * geom.ns).unwrap();
            let dhs = dev.alloc_zeros::<u8>(m * top_k * ldhs).unwrap();
            let dmx_out = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
            let mt1 = crate::ergo::pack::mx_mtile_bytes(d_lat / 32) as u64;
            let mt2 = crate::ergo::pack::mx_mtile_bytes(geom.ns / 32) as u64;
            k.mx_act_quant(true, dp(&dx), d_lat, m, d_lat, dpb(&dxq), d_lat, dpb(&dxs), d_lat / 32).unwrap();
            k.mx_up_w(NcMxWideArgs {
                w: dpb(&dw1), e_stride: w1_eb as u64, mt_stride: mt1,
                aq: dpb(&dxq), as_: dpb(&dxs), list: dpi(&dlist), off: dpi(&doff),
                tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                hq: dpb(&dhq), hs: dpb(&dhs), route_out: 0, e_offs: 0,
                top_k: top_k as i32, nkb: (d_lat / 32) as i32, slice: geom.ns as i32, dim: d_lat as i32,
                lda: d_lat as i32, ldas: (d_lat / 32) as i32,
                ldh: geom.ns as i32, ldhs: ldhs as i32, clamp_c, pad0: 0,
            }, max_tiles).unwrap();
            k.mx_down_w(NcMxWideArgs {
                w: dpb(&dw2), e_stride: w2_eb as u64, mt_stride: mt2,
                aq: dpb(&dhq), as_: dpb(&dhs), list: dpi(&dlist), off: dpi(&doff),
                tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                hq: 0, hs: 0, route_out: dpf(&dmx_out), e_offs: 0,
                top_k: top_k as i32, nkb: (geom.ns / 32) as i32, slice: geom.ns as i32, dim: d_lat as i32,
                lda: geom.ns as i32, ldas: ldhs as i32,
                ldh: 0, ldhs: 0, clamp_c, pad0: 0,
            }, max_tiles).unwrap();

            let dact8 = dev.alloc_zeros::<u16>(m * top_k * d_exp).unwrap();
            let dasc8 = dev.alloc_zeros::<f32>(m * top_k * nbr_up).unwrap();
            let droute8 = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
            let dact16 = dev.alloc_zeros::<u16>(m * top_k * d_exp).unwrap();
            let dasc16 = dev.alloc_zeros::<f32>(m * top_k * nbr_up).unwrap();
            let droute16 = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
            k.tfq5_up_w(NcTfq5WideArgs {
                w: dpu(&tup_w), scales: dp(&tup_sc), su: dp(&tup_su), sv: dp(&tup_sv), next_su: dp(&tdn_su),
                lut: dpb(&dlut8), inp: dp(&dx), inp_scale: 0,
                list: dpi(&dlist), off: dpi(&doff), tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                out: dp(&dact8), out_scale: dpf(&dasc8), w_stride: up_stride as u64, word_offs: 0,
                top_k: top_k as i32, n_out: d_exp as i32, k_in: d_lat as i32, rate_x2, clamp_c, pad0: 0,
            }, max_tiles, true).unwrap();
            k.tfq5_down_w(NcTfq5WideArgs {
                w: dpu(&tdn_w), scales: dp(&tdn_sc), su: 0, sv: dp(&tdn_sv), next_su: 0,
                lut: dpb(&dlut8), inp: dp(&dact8), inp_scale: dpf(&dasc8),
                list: dpi(&dlist), off: dpi(&doff), tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                out: dpf(&droute8), out_scale: 0, w_stride: dn_stride as u64, word_offs: 0,
                top_k: top_k as i32, n_out: d_lat as i32, k_in: d_exp as i32, rate_x2, clamp_c, pad0: 0,
            }, max_tiles, true).unwrap();
            k.tfq5_up_w(NcTfq5WideArgs {
                w: dpu(&tup_w), scales: dp(&tup_sc), su: dp(&tup_su), sv: dp(&tup_sv), next_su: dp(&tdn_su),
                lut: dp(&dlut16), inp: dp(&dx), inp_scale: 0,
                list: dpi(&dlist), off: dpi(&doff), tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                out: dp(&dact16), out_scale: dpf(&dasc16), w_stride: up_stride as u64, word_offs: 0,
                top_k: top_k as i32, n_out: d_exp as i32, k_in: d_lat as i32, rate_x2, clamp_c, pad0: 0,
            }, max_tiles, false).unwrap();
            k.tfq5_down_w(NcTfq5WideArgs {
                w: dpu(&tdn_w), scales: dp(&tdn_sc), su: 0, sv: dp(&tdn_sv), next_su: 0,
                lut: dp(&dlut16), inp: dp(&dact16), inp_scale: dpf(&dasc16),
                list: dpi(&dlist), off: dpi(&doff), tile_e: dpi(&dte), tile_s: dpi(&dts), n_tiles: dpi(&dnt),
                out: dpf(&droute16), out_scale: 0, w_stride: dn_stride as u64, word_offs: 0,
                top_k: top_k as i32, n_out: d_lat as i32, k_in: d_exp as i32, rate_x2, clamp_c, pad0: 0,
            }, max_tiles, false).unwrap();
            k.sync().unwrap();

            let off = dev.dtoh_sync_copy(&doff).unwrap();
            let nt = dev.dtoh_sync_copy(&dnt).unwrap()[0] as usize;
            let expected_tiles = m.div_ceil(64) + 1;
            assert_eq!(off, vec![0, m as i32, m as i32, m as i32, (m + 1) as i32], "m={m} bad off={off:?}");
            assert_eq!(nt, expected_tiles, "m={m} bad n_tiles={nt} != {expected_tiles}");

            let mx_out = dev.dtoh_sync_copy(&dmx_out).unwrap();
            assert!(mx_out.iter().all(|v| v.is_finite()), "m={m} non-finite mxfp4 output");
            // Unrouted slot (tok=1, k=1 -> route_idx=3) must stay exact 0.0f!
            assert!(mx_out[3 * d_lat..4 * d_lat].iter().all(|&v| v == 0.0), "m={m} unrouted slot polluted!");

            let r8 = dev.dtoh_sync_copy(&droute8).unwrap();
            let r16 = dev.dtoh_sync_copy(&droute16).unwrap();
            assert!(r8.iter().all(|v| v.is_finite()), "m={m} non-finite tfq5 fp8 output");
            let (cos, md) = cos_and_max(&r8, &r16);
            eprintln!("[gpu_test] boundary m={m:3} tiles={nt}: tfq5 fp8 vs fp16 cos={cos:.6} md={md:.3e}");
            assert!(cos > 0.992, "boundary m={m} tfq5 mismatch: cos={cos} md={md}");
        }
    }

    #[test]
    fn nemochonk_dsa_tc_split_and_softmax_gpu_parity() {
        let dev = CudaDevice::new(0).expect("CUDA dev 0");
        let k = NemoChonkKernels::load(&dev).expect("NemoChonk kernels");
        let mut seed = 0xD5A7_C517_1234_ABCDu64;
        let dpf = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr();
        let dpi = |s: &cudarc::driver::CudaSlice<i32>| *s.device_ptr();
        let dpb = |s: &cudarc::driver::CudaSlice<u8>| *s.device_ptr();
        let dpq = |s: &cudarc::driver::CudaSlice<u64>| *s.device_ptr();

        // 1. Single-slot TC Split-K (`dsa_mqa_tc_split`) across M={1,4,8,16,32}, H={4,8,16},
        //    all 4 KV modes {FP8, BF16, BF12, NVFP4}, dense & sparse, static & pos_ptr!
        let seq_kv = 320usize;
        let topk = 64usize;
        let po = dev.alloc_zeros::<f32>(32 * 16 * 64 * 256).unwrap();
        let pm = dev.alloc_zeros::<f32>(32 * 16 * 64).unwrap();
        let pl = dev.alloc_zeros::<f32>(32 * 16 * 64).unwrap();

        for &h in &[4usize, 8, 16] {
            let qkv_stride = (h + 2) * 256;
            let qkv: Vec<u16> = (0..seq_kv * qkv_stride)
                .map(|_| f32_to_bf16(det_f32(&mut seed, 0.75)))
                .collect();
            let dqkv = dev.htod_sync_copy(&qkv).unwrap();
            let k_ptr0 = dp(&dqkv) + (h * 256 * 2) as u64;
            let v_ptr0 = k_ptr0 + (256 * 2) as u64;

            for &kv_mode in &[0i32, 1, 2, 3] {
                let stride = match kv_mode { 0 => 528usize, 1 => 1024, 2 => 800, _ => 296 };
                let dkv = dev.alloc_zeros::<u8>(seq_kv * stride).unwrap();
                k.dsa_kv_write(k_ptr0, v_ptr0, 0, dpb(&dkv), 0, 0, seq_kv, 0, kv_mode, qkv_stride, qkv_stride).unwrap();

                for &m in &[1usize, 4, 8, 16, 32] {
                    let sp0 = seq_kv - m;
                    let dq_off = dp(&dqkv) + (sp0 * qkv_stride * 2) as u64;
                    let dpos = dev.htod_sync_copy(&[sp0 as i32]).unwrap();
                    let o_ref = dev.alloc_zeros::<u16>(m * h * 256).unwrap();
                    let o_tc = dev.alloc_zeros::<u16>(m * h * 256).unwrap();
                    let n_sp = dsa_dynamic_splits(m, h, seq_kv, 64);

                    // Dense
                    k.dsa_mqa_attn(dq_off, dpb(&dkv), 0, dpf(&po), dpf(&pm), dpf(&pl), dp(&o_ref), 0, m, h, sp0, 2048, 8, kv_mode, qkv_stride).unwrap();
                    k.dsa_mqa_tc_split(dq_off, dpb(&dkv), 0, dpf(&po), dpf(&pm), dpf(&pl), dp(&o_tc), dpi(&dpos), m, h, 0, 2048, n_sp, kv_mode, qkv_stride).unwrap();
                    k.sync().unwrap();
                    let a: Vec<f32> = dev.dtoh_sync_copy(&o_ref).unwrap().into_iter().map(bf16_to_f32).collect();
                    let b: Vec<f32> = dev.dtoh_sync_copy(&o_tc).unwrap().into_iter().map(bf16_to_f32).collect();
                    let (cos, md) = cos_and_max(&a, &b);
                    let floor = if kv_mode == 1 { 0.9995 } else { 0.999 };
                    assert!(cos > floor, "dense TC split mode={kv_mode} H={h} M={m}: cos={cos:.6} md={md:.4}");

                    // Sparse (unsorted valid + -1 tail)
                    let mut tk_h = vec![-1i32; m * topk];
                    for r in 0..m {
                        for j in 0..55 {
                            tk_h[r * topk + j] = ((j * 5 + r * 3) % (sp0 + r + 1)) as i32;
                        }
                    }
                    let dtk = dev.htod_sync_copy(&tk_h).unwrap();
                    k.dsa_mqa_attn(dq_off, dpb(&dkv), dpi(&dtk), dpf(&po), dpf(&pm), dpf(&pl), dp(&o_ref), 0, m, h, sp0, topk, 8, kv_mode, qkv_stride).unwrap();
                    k.dsa_mqa_tc_split(dq_off, dpb(&dkv), dpi(&dtk), dpf(&po), dpf(&pm), dpf(&pl), dp(&o_tc), dpi(&dpos), m, h, 0, topk, n_sp, kv_mode, qkv_stride).unwrap();
                    k.sync().unwrap();
                    let sa: Vec<f32> = dev.dtoh_sync_copy(&o_ref).unwrap().into_iter().map(bf16_to_f32).collect();
                    let sb: Vec<f32> = dev.dtoh_sync_copy(&o_tc).unwrap().into_iter().map(bf16_to_f32).collect();
                    let (scos, smd) = cos_and_max(&sa, &sb);
                    assert!(scos > floor, "sparse TC split mode={kv_mode} H={h} M={m}: cos={scos:.6} md={smd:.4}");
                }
            }
        }

        // 2. Batched heterogeneous TC Split-K (`B=4, M_tot=12`, mixed dense/sparse cutoff) vs scalar batched!
        let (h, m_tot) = (16usize, 12usize);
        let qkv_stride = (h + 2) * 256;
        let kv_cap = 320usize;
        let dkv0 = dev.alloc_zeros::<u8>(kv_cap * 528).unwrap();
        let dkv1 = dev.alloc_zeros::<u8>(kv_cap * 528).unwrap();
        let dkv2 = dev.alloc_zeros::<u8>(kv_cap * 528).unwrap();
        let dkv3 = dev.alloc_zeros::<u8>(kv_cap * 528).unwrap();
        for dkv in [&dkv0, &dkv1, &dkv2, &dkv3] {
            let tmp: Vec<u16> = (0..kv_cap * qkv_stride).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
            let dt = dev.htod_sync_copy(&tmp).unwrap();
            let kp = dp(&dt) + (h * 256 * 2) as u64;
            let vp = kp + (256 * 2) as u64;
            k.dsa_kv_write(kp, vp, 0, dpb(dkv), 0, 0, kv_cap, 0, 0, qkv_stride, qkv_stride).unwrap();
        }
        let q_bat: Vec<u16> = (0..m_tot * qkv_stride).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
        let dq_bat = dev.htod_sync_copy(&q_bat).unwrap();
        let row_lane_h = [0i32, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3];
        let row_pos_h = [40i32, 41, 120, 121, 122, 250, 251, 252, 253, 300, 301, 302];
        let mut tk_bat = vec![-1i32; m_tot * topk];
        for r in 0..m_tot {
            let ql = row_pos_h[r] as usize + 1;
            if ql > topk {
                for j in 0..topk {
                    tk_bat[r * topk + j] = ((j * 3 + r) % ql) as i32;
                }
            }
        }
        let kv_ptrs = dev.htod_sync_copy(&[dpb(&dkv0), dpb(&dkv1), dpb(&dkv2), dpb(&dkv3)]).unwrap();
        let d_rl = dev.htod_sync_copy(&row_lane_h).unwrap();
        let d_rp = dev.htod_sync_copy(&row_pos_h).unwrap();
        let d_tk = dev.htod_sync_copy(&tk_bat).unwrap();
        let ob_ref = dev.alloc_zeros::<u16>(m_tot * h * 256).unwrap();
        let ob_tc = dev.alloc_zeros::<u16>(m_tot * h * 256).unwrap();
        k.dsa_mqa_attn_batched(dp(&dq_bat), dpq(&kv_ptrs), dpi(&d_tk), dpf(&po), dpf(&pm), dpf(&pl), dp(&ob_ref), dpi(&d_rl), dpi(&d_rp), m_tot, h, topk, 8, 0, qkv_stride).unwrap();
        k.dsa_mqa_tc_split_batched(dp(&dq_bat), dpq(&kv_ptrs), dpi(&d_tk), dpf(&po), dpf(&pm), dpf(&pl), dp(&ob_tc), dpi(&d_rl), dpi(&d_rp), m_tot, h, topk, dsa_dynamic_splits(m_tot, h, topk, 64), 0, qkv_stride).unwrap();
        k.sync().unwrap();
        let br: Vec<f32> = dev.dtoh_sync_copy(&ob_ref).unwrap().into_iter().map(bf16_to_f32).collect();
        let bt: Vec<f32> = dev.dtoh_sync_copy(&ob_tc).unwrap().into_iter().map(bf16_to_f32).collect();
        let (bcos, bmd) = cos_and_max(&br, &bt);
        eprintln!("[gpu_test] DSA TC split batched B=4 M=12: cos={bcos:.6} md={bmd:.4}");
        assert!(bcos > 0.999, "batched TC split cos={bcos:.6}");
    }

    /// The windowed Top-K (prompts past 16,384 rows) keeps exactly the rows the one-pass Top-K keeps.
    #[test]
    fn nemochonk_dsa_stream_topk_matches_one_pass_gpu() {
        let dev = CudaDevice::new(0).expect("CUDA dev 0");
        let k = NemoChonkKernels::load(&dev).expect("NemoChonk kernels");
        let mut seed = 0x57AE_A3ED_70CC_0027u64;
        let dpf = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr();
        let dpi = |s: &cudarc::driver::CudaSlice<i32>| *s.device_ptr();
        let dpu = |s: &cudarc::driver::CudaSlice<u32>| *s.device_ptr();
        let dpb = |s: &cudarc::driver::CudaSlice<u8>| *s.device_ptr();

        let (win, topk, rows) = (16_384usize, 2048usize, 40_000usize);
        // Most scores land within one octave, as on real prompts, so the cut bin is crowded.
        let k_bf: Vec<u16> = (0..rows * 128)
            .map(|i| {
                let (s, d) = (i / 128, i % 128);
                f32_to_bf16(0.30 + ((s * 7919 + d * 31) % 97) as f32 * 0.002 + det_f32(&mut seed, 0.10))
            })
            .collect();
        let dk_dummy = dev.alloc_zeros::<u16>(rows * 256).unwrap();
        let dkv_dummy = dev.alloc_zeros::<u8>(rows * 528).unwrap();
        let didx_k = dev.alloc_zeros::<u8>(rows * 132).unwrap();
        let dk_bf = dev.htod_sync_copy(&k_bf).unwrap();
        k.dsa_kv_write(dp(&dk_dummy), dp(&dk_dummy), dp(&dk_bf), dpb(&dkv_dummy), dpb(&didx_k), 0, rows, 0, 0, 256, 256).unwrap();

        // (start, rows): ends inside a window, starts just before a window edge, one window and a bit.
        for &(start, m) in &[(rows - 37, 37usize), (2 * win - 10, 32), (win - 5, 21)] {
            let slen = start + m;
            for &n_i in &[4usize, 8, 16] {
                let q_bf: Vec<u16> = (0..m * n_i * 128).map(|i| f32_to_bf16(0.35 + ((i % 23) as f32 - 11.0) * 0.02)).collect();
                let w_bf: Vec<u16> = (0..m * n_i).map(|i| f32_to_bf16(0.15 + (i % 5) as f32 * 0.05)).collect();
                let dq_bf = dev.htod_sync_copy(&q_bf).unwrap();
                let dw_bf = dev.htod_sync_copy(&w_bf).unwrap();
                let dq = dev.alloc_zeros::<u8>(m * n_i * 128).unwrap();
                let dw = dev.alloc_zeros::<f32>(m * n_i).unwrap();
                k.dsa_idx_prep_q(dp(&dq_bf), dp(&dw_bf), dpb(&dq), dpf(&dw), m, n_i, ((128 * n_i) as f32).sqrt().recip()).unwrap();

                let hist = dev.alloc_zeros::<u32>(m * 256).unwrap();
                let sc_ref = dev.alloc_zeros::<f32>(m * slen).unwrap();
                let tk_ref = dev.alloc_zeros::<i32>(m * topk).unwrap();
                k.dsa_idx_score(dpb(&dq), dpf(&dw), dpb(&didx_k), dpf(&sc_ref), dpu(&hist), 0, m, n_i, start, slen, slen).unwrap();
                k.dsa_select_topk(dpf(&sc_ref), dpu(&hist), dpi(&tk_ref), 0, m, start, slen, topk).unwrap();

                let sc_win = dev.alloc_zeros::<f32>(m * win).unwrap();
                let acc_v = dev.alloc_zeros::<f32>(m * topk).unwrap();
                let acc_i = dev.alloc_zeros::<i32>(m * topk).unwrap();
                let tk_win = dev.alloc_zeros::<i32>(m * topk).unwrap();
                let mut k0 = 0usize;
                while k0 < slen {
                    let k1 = (k0 + win).min(slen);
                    k.dsa_idx_score_tc_wide_win(dpb(&dq), dpf(&dw), dpb(&didx_k), dpf(&sc_win), dpu(&hist), m, n_i, start, k0, k1, win).unwrap();
                    k.dsa_idx_stream_select_merge(dpf(&sc_win), dpu(&hist), dpf(&acc_v), dpi(&acc_i), dpi(&tk_win), m, start, k0, k1, win, topk, k0 == 0, k1 >= slen).unwrap();
                    k0 = k1;
                }
                k.sync().unwrap();

                let a = dev.dtoh_sync_copy(&tk_ref).unwrap();
                let b = dev.dtoh_sync_copy(&tk_win).unwrap();
                for r in 0..m {
                    let (a, b) = (&a[r * topk..(r + 1) * topk], &b[r * topk..(r + 1) * topk]);
                    let missed = a.iter().filter(|&&i| b.binary_search(&i).is_err()).count();
                    assert_eq!(missed, 0, "start={start} m={m} n_I={n_i} row {r}: windowed Top-K misses {missed} of {topk} rows");
                    assert_eq!(a, b, "start={start} m={m} n_I={n_i} row {r}");
                }
            }
        }
    }

    /// A pass builds the bounds of every page it completes, per lane, also where the slot still holds
    /// the bounds of an earlier conversation.
    #[test]
    fn nemochonk_dsa_page_bounds_replace_an_earlier_conversation_gpu() {
        let dev = CudaDevice::new(0).expect("CUDA dev 0");
        let k = NemoChonkKernels::load(&dev).expect("NemoChonk kernels");
        let mut seed = 0x0B0D_5EED_0000_0034u64;
        let dpf = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr();
        let dpi = |s: &cudarc::driver::CudaSlice<i32>| *s.device_ptr();
        let dpb = |s: &cudarc::driver::CudaSlice<u8>| *s.device_ptr();
        let dpq = |s: &cudarc::driver::CudaSlice<u64>| *s.device_ptr();
        let (rows, pages) = (2048usize, 8usize);
        let dummy = dev.alloc_zeros::<u16>(rows * 256).unwrap();
        let kv = dev.alloc_zeros::<u8>(rows * 528).unwrap();
        let mut keys = |amp: f32| {
            let bf: Vec<u16> = (0..rows * 128).map(|_| f32_to_bf16(amp + det_f32(&mut seed, 0.1))).collect();
            let src = dev.htod_sync_copy(&bf).unwrap();
            let idx = dev.alloc_zeros::<u8>(rows * 132).unwrap();
            k.dsa_kv_write(dp(&dummy), dp(&dummy), dp(&src), dpb(&kv), dpb(&idx), 0, rows, 0, 0, 256, 256).unwrap();
            idx
        };
        let (old, new) = (keys(-0.5), keys(0.5));
        let want = dev.alloc_zeros::<f32>(pages * 512).unwrap();
        k.dsa_page_bounds_build_range(dpb(&new), dpf(&want), 0, pages, pages).unwrap();
        let stale = || {
            let b = dev.alloc_zeros::<f32>(pages * 512).unwrap();
            k.dsa_page_bounds_build_range(dpb(&old), dpf(&b), 0, pages, pages).unwrap();
            b
        };
        let check = |b: &cudarc::driver::CudaSlice<f32>, done: std::ops::Range<usize>, what: &str| {
            k.sync().unwrap();
            let (w, b) = (dev.dtoh_sync_copy(&want).unwrap(), dev.dtoh_sync_copy(b).unwrap());
            for p in done {
                let r = p * 512..p * 512 + 387;
                assert!(w[r.clone()].iter().zip(&b[r]).all(|(x, y)| x.to_bits() == y.to_bits()), "{what}: page {p} is stale");
            }
        };

        // Two lanes in one pass: rows 0..1500 and 250..1030.
        let (a, b) = (stale(), stale());
        let idx_ptrs = dev.htod_sync_copy(&[dpb(&new), dpb(&new)]).unwrap();
        let pb_ptrs = dev.htod_sync_copy(&[dpf(&a), dpf(&b)]).unwrap();
        let pos: Vec<i32> = (0..1500).chain(250..1030).collect();
        let (d_pos, d_start) = (dev.htod_sync_copy(&pos).unwrap(), dev.htod_sync_copy(&[0i32, 1500]).unwrap());
        k.dsa_page_bounds_build_batched(dpq(&idx_ptrs), dpq(&pb_ptrs), dpi(&d_start), dpi(&d_pos), pos.len(), 2, pages).unwrap();
        check(&a, 0..5, "lane 0");
        check(&b, 0..4, "lane 1");

        // Graph mode: the row that completes the page, and a draft block that crosses a page edge.
        for (sp0, m, done) in [(255i32, 1usize, 0..1usize), (510, 6, 1..2)] {
            let c = stale();
            let d_sp = dev.htod_sync_copy(&[sp0]).unwrap();
            k.dsa_page_bounds_build_dyn(dpb(&new), dpf(&c), dpi(&d_sp), m, pages).unwrap();
            check(&c, done, "graph mode");
        }
    }

    /// What the replay ring gives back is what the pass recorded, for all heads.
    #[test]
    fn nemochonk_frontier_ring_round_trip_gpu() {
        let dev = CudaDevice::new(0).expect("CUDA dev 0");
        let k = NemoChonkKernels::load(&dev).expect("NemoChonk kernels");
        let cap = crate::nemochonk::model::stage::FRONTIER_CAP;
        let cols = crate::nemochonk::model::stage::FRONTIER_COLS;
        for &(hn, m) in &[(12usize, 20usize), (24, 9)] {
            let pos0 = 3 * cap - 7; // wraps around the ring
            let qkvz: Vec<u16> = (0..m * hn * 768).map(|i| (i % 65_521) as u16).collect();
            let ab: Vec<u16> = (0..m * hn * 4).map(|i| (i + 1) as u16).collect();
            let (d_q, d_ab) = (dev.htod_sync_copy(&qkvz).unwrap(), dev.htod_sync_copy(&ab).unwrap());
            let ring = dev.alloc_zeros::<u16>(cap * hn * cols).unwrap();
            k.frontier_record_gdp(dp(&d_q), dp(&d_ab), dp(&ring), 0, pos0, cap, m, hn).unwrap();
            let (o_q, o_ab) = (dev.alloc_zeros::<u16>(qkvz.len()).unwrap(), dev.alloc_zeros::<u16>(ab.len()).unwrap());
            k.frontier_unpack_gdp(dp(&ring), dp(&o_q), dp(&o_ab), cap, pos0, m, hn).unwrap();
            k.sync().unwrap();
            assert_eq!(dev.dtoh_sync_copy(&o_ab).unwrap(), ab, "hn={hn}: decay and beta columns");
            let back = dev.dtoh_sync_copy(&o_q).unwrap();
            for t in 0..m {
                let r = t * hn * 768..t * hn * 768 + hn * 704;
                assert_eq!(back[r.clone()], qkvz[r], "hn={hn} row {t}: q/k/v/z columns");
            }
        }
    }

    #[test]
    fn nemochonk_dsa_pruned_indexer_gpu_parity() {
        let dev = CudaDevice::new(0).expect("CUDA dev 0");
        let k = NemoChonkKernels::load(&dev).expect("NemoChonk kernels");
        let mut seed = 0xB0AB_BA11_CAFE_0034u64;
        let dpf = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr();
        let dpi = |s: &cudarc::driver::CudaSlice<i32>| *s.device_ptr();
        let dpu = |s: &cudarc::driver::CudaSlice<u32>| *s.device_ptr();
        let dpb = |s: &cudarc::driver::CudaSlice<u8>| *s.device_ptr();
        let dpq = |s: &cudarc::driver::CudaSlice<u64>| *s.device_ptr();

        let slen = 8448usize; // 33 pages + tail test
        let topk = 2048usize;
        let m = 4usize;
        let start_pos = slen - m;
        let max_pages = slen.div_ceil(256);

        // Structured clustered keys so pages separate cleanly and Box+Ball prunes >50%!
        let mut k_bf = vec![0u16; slen * 128];
        for s in 0..slen {
            let pg = s / 256;
            let amp = if pg == 3 || pg == 12 || pg == 27 { 0.8f32 } else { 0.08f32 };
            let uniq = (s as f32) * (0.04f32 / slen as f32);
            for d in 0..128 {
                let sign = if pg % 2 == 0 { 1.0f32 } else { -1.0f32 };
                k_bf[s * 128 + d] = f32_to_bf16(sign * amp * (0.2 + uniq + ((s * 7 + d) % 19) as f32 * 0.04 + det_f32(&mut seed, 0.01)));
            }
        }
        let dk_dummy = dev.alloc_zeros::<u16>(slen * 256).unwrap();
        let dkv_dummy = dev.alloc_zeros::<u8>(slen * 528).unwrap();
        let didx_k = dev.alloc_zeros::<u8>(slen * 132).unwrap();
        let didx_pb = dev.alloc_zeros::<f32>(max_pages * 512).unwrap();
        let dk_bf = dev.htod_sync_copy(&k_bf).unwrap();
        k.dsa_kv_write(dp(&dk_dummy), dp(&dk_dummy), dp(&dk_bf), dpb(&dkv_dummy), dpb(&didx_k), 0, slen, 0, 0, 256, 256).unwrap();
        k.dsa_page_bounds_build_range(dpb(&didx_k), dpf(&didx_pb), 0, slen / 256, max_pages).unwrap();

        for &n_i in &[4usize, 8, 16] {
            let q_bf: Vec<u16> = (0..m * n_i * 128).map(|i| f32_to_bf16(0.35 + ((i % 23) as f32 - 11.0) * 0.02)).collect();
            let w_bf: Vec<u16> = (0..m * n_i).map(|i| f32_to_bf16(0.15 + (i % 5) as f32 * 0.05)).collect();
            let dq_bf = dev.htod_sync_copy(&q_bf).unwrap();
            let dw_bf = dev.htod_sync_copy(&w_bf).unwrap();
            let dq_fp8 = dev.alloc_zeros::<u8>(m * n_i * 128).unwrap();
            let dw_eff = dev.alloc_zeros::<f32>(m * n_i).unwrap();
            let dpos = dev.htod_sync_copy(&[start_pos as i32]).unwrap();
            let sc_ref = dev.alloc_zeros::<f32>(m * slen).unwrap();
            let sc_pr = dev.alloc_zeros::<f32>(m * slen).unwrap();
            let hist = dev.alloc_zeros::<u32>(m * 256).unwrap();
            let tk_ref = dev.alloc_zeros::<i32>(m * topk).unwrap();
            let tk_pr = dev.alloc_zeros::<i32>(m * topk).unwrap();
            let d_ub = dev.alloc_zeros::<f32>(m * max_pages).unwrap();
            let d_sp = dev.alloc_zeros::<i32>(m * 16).unwrap();
            let d_sm = dev.alloc_zeros::<u8>(m * max_pages).unwrap();
            let d_ss = dev.alloc_zeros::<f32>(m * 16 * 256).unwrap();
            let d_ps = dev.alloc_zeros::<u8>(m * max_pages).unwrap();

            k.dsa_idx_prep_q(dp(&dq_bf), dp(&dw_bf), dpb(&dq_fp8), dpf(&dw_eff), m, n_i, ((128 * n_i) as f32).sqrt().recip()).unwrap();
            // Unpruned TC reference + hist topk
            k.dsa_idx_score_tc(dpb(&dq_fp8), dpf(&dw_eff), dpb(&didx_k), dpf(&sc_ref), dpu(&hist), dpi(&dpos), m, n_i, 0, slen, slen).unwrap();
            k.dsa_select_topk(dpf(&sc_ref), dpu(&hist), dpi(&tk_ref), dpi(&dpos), m, 0, slen, topk).unwrap();
            // Box+Ball pruned pipeline (via dynamic pos_ptr!)
            k.dsa_page_ub(dpb(&dq_fp8), dpf(&dw_eff), dpf(&didx_pb), 0, 0, dpi(&dpos), 0, dpf(&d_ub), m, n_i, 0, topk, max_pages).unwrap();
            k.dsa_page_pick_seeds(dpf(&d_ub), dpi(&dpos), 0, dpi(&d_sp), dpb(&d_sm), m, 0, topk, max_pages).unwrap();
            k.dsa_idx_score_tc_seeds(dpb(&dq_fp8), dpf(&dw_eff), dpb(&didx_k), 0, 0, dpi(&dpos), 0, dpi(&d_sp), dpf(&sc_pr), dpf(&d_ss), m, n_i, 0, topk, slen).unwrap();
            k.dsa_page_certify_prune(dpf(&d_ss), dpf(&d_ub), dpb(&d_sm), dpi(&dpos), 0, dpb(&d_ps), m, 0, max_pages, topk).unwrap();
            k.dsa_idx_score_tc_pruned(dpb(&dq_fp8), dpf(&dw_eff), dpb(&didx_k), 0, 0, dpi(&dpos), 0, dpb(&d_ps), dpf(&sc_pr), m, n_i, 0, topk, slen, max_pages).unwrap();
            k.dsa_select_topk_radix_pruned(dpf(&sc_pr), dpi(&dpos), 0, dpb(&d_ps), dpi(&tk_pr), m, 0, slen, max_pages, topk).unwrap();
            k.sync().unwrap();

            let h_ref = dev.dtoh_sync_copy(&tk_ref).unwrap();
            let h_pr = dev.dtoh_sync_copy(&tk_pr).unwrap();
            let h_sc = dev.dtoh_sync_copy(&sc_ref).unwrap();
            let h_ps = dev.dtoh_sync_copy(&d_ps).unwrap();
            let pruned_pages = h_ps[..max_pages].iter().filter(|&&v| v == 0).count();
            eprintln!("[gpu_test] Box+Ball S={slen} n_I={n_i}: pruned {pruned_pages}/{max_pages} pages!");
            for r in 0..m {
                let a = &h_ref[r * topk..(r + 1) * topk];
                let b = &h_pr[r * topk..(r + 1) * topk];
                assert!(b.windows(2).all(|w| w[0] < w[1]), "n_I={n_i} pruned topk not sorted row {r}");
                let sum_a: f64 = a.iter().map(|&idx| h_sc[r * slen + idx as usize] as f64).sum();
                let sum_b: f64 = b.iter().map(|&idx| h_sc[r * slen + idx as usize] as f64).sum();
                assert!((sum_a - sum_b).abs() <= 1e-4 * sum_a.abs().max(1.0), "n_I={n_i} row {r} topk sum mismatch: {sum_a} vs {sum_b}");
                assert_eq!(a, b, "n_I={n_i} row {r} false prune vs unpruned!");
            }

            // Hydragen shared prefix `[0..6144)` + batched suffix `[6144..slen)` vs full unpruned!
            let shared_len = 6144usize;
            let row_lane_h = [0i32, 1, 0, 1];
            let row_pos_h = [8444i32, 8445, 8446, 8447];
            let rl = dev.htod_sync_copy(&row_lane_h).unwrap();
            let rp = dev.htod_sync_copy(&row_pos_h).unwrap();
            let ix_ptrs = dev.htod_sync_copy(&[dpb(&didx_k), dpb(&didx_k)]).unwrap();
            let sc_hyd = dev.alloc_zeros::<f32>(m * slen).unwrap();
            let tk_hyd = dev.alloc_zeros::<i32>(m * topk).unwrap();
            k.dsa_idx_score_tc_wide_shared(dpb(&dq_fp8), dpf(&dw_eff), 0, dpq(&ix_ptrs), dpf(&sc_hyd), dpu(&hist), dpi(&rp), m, n_i, topk, shared_len, slen).unwrap();
            k.dsa_idx_score_tc_batched(dpb(&dq_fp8), dpf(&dw_eff), dpq(&ix_ptrs), dpf(&sc_hyd), dpu(&hist), dpi(&rl), dpi(&rp), m, n_i, topk, shared_len, slen, false).unwrap();
            k.dsa_select_topk_batched(dpf(&sc_hyd), dpu(&hist), dpi(&tk_hyd), dpi(&rp), m, slen, topk).unwrap();
            k.sync().unwrap();
            let h_hyd = dev.dtoh_sync_copy(&tk_hyd).unwrap();
            let h_sc_hyd = dev.dtoh_sync_copy(&sc_hyd).unwrap();
            for r in 0..m {
                let q_len = row_pos_h[r] as usize + 1;
                let (ccos, cmd) = cos_and_max(&h_sc[r * slen..r * slen + q_len], &h_sc_hyd[r * slen..r * slen + q_len]);
                assert!(ccos > 0.9999999 && cmd < 1e-5, "Hydragen causal score n_I={n_i} row={r}: cos={ccos} md={cmd}");
                let a = &h_ref[r * topk..(r + 1) * topk];
                let b = &h_hyd[r * topk..(r + 1) * topk];
                assert!(b.windows(2).all(|w| w[0] < w[1]), "Hydragen n_I={n_i} not sorted row {r}");
                let sum_a: f64 = a.iter().map(|&idx| h_sc[r * slen + idx as usize] as f64).sum();
                let sum_b: f64 = b.iter().map(|&idx| h_sc[r * slen + idx as usize] as f64).sum();
                assert!((sum_a - sum_b).abs() <= 1e-6 * sum_a.abs().max(1.0), "Hydragen n_I={n_i} row {r} topk sum mismatch: {sum_a} vs {sum_b}");
            }
            eprintln!("[gpu_test] Hydragen S={slen} shared={shared_len} n_I={n_i}: exact parity!");
        }
        let _ = &mut seed;
    }

    #[test]
    fn nemochonk_dsa_topk_tie_overflow_and_nan_safety_gpu() {
        let dev = CudaDevice::new(0).expect("CUDA dev 0");
        let k = NemoChonkKernels::load(&dev).expect("NemoChonk kernels");
        let dpf = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr();
        let dpi = |s: &cudarc::driver::CudaSlice<i32>| *s.device_ptr();
        let dpu = |s: &cudarc::driver::CudaSlice<u32>| *s.device_ptr();
        let dpb = |s: &cudarc::driver::CudaSlice<u8>| *s.device_ptr();
        let topk = 2048usize;
        let slen = 55_473usize;
        let max_pages = slen.div_ceil(256);
        let dpos = dev.htod_sync_copy(&[(slen - 1) as i32]).unwrap();
        let d_ps = dev.htod_sync_copy(&vec![1u8; max_pages]).unwrap();
        let dst = dev.alloc_zeros::<i32>(topk).unwrap();
        let hist = dev.alloc_zeros::<u32>(256).unwrap();

        // Case 1: `1000` top keys (score 10.0) + `1048` > 512 ties (score 5.0) so `s_tie_cnt == rem_ties > 512`.
        // Note indices are spread across pages so both OOB `s_ties[>=512]` and page-scan fallback are exercised.
        let mut sc = vec![1.0f32; slen];
        let mut expected = Vec::with_capacity(topk);
        for i in 0..1000 {
            let idx = i * 23 + 3;
            sc[idx] = 10.0f32;
            expected.push(idx as i32);
        }
        let mut tie_cnt = 0usize;
        let mut cur = 17usize;
        while tie_cnt < 1048 {
            if sc[cur] < 2.0f32 {
                sc[cur] = 5.0f32;
                expected.push(cur as i32);
                tie_cnt += 1;
            }
            cur += 19;
        }
        expected.sort_unstable();
        let d_sc = dev.htod_sync_copy(&sc).unwrap();
        k.dsa_select_topk_radix_pruned(dpf(&d_sc), dpi(&dpos), 0, dpb(&d_ps), dpi(&dst), 1, 0, slen, max_pages, topk).unwrap();
        k.sync().unwrap();
        let out1 = dev.dtoh_sync_copy(&dst).unwrap();
        assert_eq!(out1, expected, "radix_pruned >512 ties (1000+1048=2048) mismatch");

        // Case 2: All 2048 winners tie on exact 22-bit prefix (`0 + 2048 == rem_ties > 512`).
        let mut sc2 = vec![-1.0f32; slen];
        let mut expected2 = Vec::with_capacity(topk);
        for i in 0..2048 {
            let idx = i * 13 + 5;
            sc2[idx] = 3.5f32;
            expected2.push(idx as i32);
        }
        let d_sc2 = dev.htod_sync_copy(&sc2).unwrap();
        k.dsa_select_topk_radix_pruned(dpf(&d_sc2), dpi(&dpos), 0, dpb(&d_ps), dpi(&dst), 1, 0, slen, max_pages, topk).unwrap();
        k.sync().unwrap();
        let out2 = dev.dtoh_sync_copy(&dst).unwrap();
        assert_eq!(out2, expected2, "radix_pruned 2048-way tie mismatch");

        // Case 3: Sparse NaN / unpruned deficit (< topk finite elements) in both radix_pruned and hist selectors.
        let mut sc3 = vec![f32::NAN; slen];
        for i in 0..100 {
            sc3[i * 31 + 1] = 2.0f32;
        }
        let d_sc3 = dev.htod_sync_copy(&sc3).unwrap();
        k.dsa_select_topk_radix_pruned(dpf(&d_sc3), dpi(&dpos), 0, dpb(&d_ps), dpi(&dst), 1, 0, slen, max_pages, topk).unwrap();
        k.sync().unwrap();
        let out3 = dev.dtoh_sync_copy(&dst).unwrap();
        assert!(out3.iter().all(|&x| x >= 0 && (x as usize) < slen), "radix_pruned NaN deficit produced OOB index");

        k.dsa_select_topk(dpf(&d_sc3), dpu(&hist), dpi(&dst), dpi(&dpos), 1, 0, slen, topk).unwrap();
        k.sync().unwrap();
        let out4 = dev.dtoh_sync_copy(&dst).unwrap();
        assert!(out4.iter().all(|&x| x >= 0 && (x as usize) < slen), "hist NaN deficit produced OOB index");
    }

    #[test]
    fn nemochonk_gdp_ro_verify_and_simt16_gpu_parity() {
        let dev = CudaDevice::new(0).expect("CUDA dev 0");
        let k = NemoChonkKernels::load(&dev).expect("NemoChonk kernels");
        let mut seed = 0x9D9_5147_16_BEEFu64;
        let dpf = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr();
        let dpi = |s: &cudarc::driver::CudaSlice<i32>| *s.device_ptr();
        let dpq = |s: &cudarc::driver::CudaSlice<u64>| *s.device_ptr();

        // 1. SIMT16 in-place vs seq M=1 across M={2, 7, 15, 16, 21} (`H=4`),
        //    plus Read-Only verify (state UNMODIFIED) + partial rollback commit (`n_accept=5`)!
        let h = 4usize;
        for &m in &[2usize, 7, 15, 16, 21] {
            let q: Vec<u16> = (0..m * h * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 0.9))).collect();
            let kk: Vec<u16> = (0..m * h * 3 * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 0.9))).collect();
            let v: Vec<u16> = (0..m * h * 3 * 64).map(|_| f32_to_bf16(det_f32(&mut seed, 0.9))).collect();
            let ab: Vec<u16> = (0..m * h * 4).map(|_| f32_to_bf16(det_f32(&mut seed, 0.4))).collect();
            let al: Vec<f32> = (0..h).map(|_| det_f32(&mut seed, 0.3) - 1.5).collect();
            let dt: Vec<f32> = (0..h).map(|_| det_f32(&mut seed, 0.3) - 1.0).collect();
            let s_init: Vec<f32> = (0..h * 128 * 64).map(|_| det_f32(&mut seed, 0.2)).collect();
            let dq = dev.htod_sync_copy(&q).unwrap();
            let dk = dev.htod_sync_copy(&kk).unwrap();
            let dv = dev.htod_sync_copy(&v).unwrap();
            let dab = dev.htod_sync_copy(&ab).unwrap();
            let dal = dev.htod_sync_copy(&al).unwrap();
            let ddt = dev.htod_sync_copy(&dt).unwrap();

            // Sequential 1-token reference
            let ds_seq = dev.htod_sync_copy(&s_init).unwrap();
            let do_seq = dev.alloc_zeros::<u16>(m * h * 64).unwrap();
            let mut s5_ref = Vec::new();
            for t in 0..m {
                k.gdp_recurrent(
                    dp(&dq) + (t * h * 128 * 2) as u64,
                    dp(&dk) + (t * h * 3 * 128 * 2) as u64,
                    dp(&dv) + (t * h * 3 * 64 * 2) as u64,
                    dp(&dab) + (t * h * 4 * 2) as u64,
                    dp(&dab) + ((t * h * 4 + h) * 2) as u64,
                    dpf(&dal), dpf(&ddt), dpf(&ds_seq), dp(&do_seq) + (t * h * 64 * 2) as u64,
                    0, 0, 0, 1, h, Some(-2.0), h * 4, h * 4,
                ).unwrap();
                if t + 1 == 5.min(m) {
                    k.sync().unwrap();
                    s5_ref = dev.dtoh_sync_copy(&ds_seq).unwrap();
                }
            }
            // In-place SIMT16
            let ds_sim = dev.htod_sync_copy(&s_init).unwrap();
            let do_sim = dev.alloc_zeros::<u16>(m * h * 64).unwrap();
            k.gdp_simt16(dp(&dq), dp(&dk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64, dpf(&dal), dpf(&ddt), dpf(&ds_sim), dp(&do_sim), 0, 0, 0, m, h, Some(-2.0), h * 4, h * 4).unwrap();
            k.sync().unwrap();
            let oa: Vec<f32> = dev.dtoh_sync_copy(&do_seq).unwrap().into_iter().map(bf16_to_f32).collect();
            let ob: Vec<f32> = dev.dtoh_sync_copy(&do_sim).unwrap().into_iter().map(bf16_to_f32).collect();
            let sa = dev.dtoh_sync_copy(&ds_seq).unwrap();
            let sb = dev.dtoh_sync_copy(&ds_sim).unwrap();
            let (oc, _) = cos_and_max(&oa, &ob);
            let (scos, _) = cos_and_max(&sa, &sb);
            assert!(oc > 0.99999 && scos > 0.99999, "SIMT16 m={m} mismatch out={oc:.6} st={scos:.6}");

            // Read-Only Verify + partial commit
            let ds_ro = dev.htod_sync_copy(&s_init).unwrap();
            let do_ro = dev.alloc_zeros::<u16>(m * h * 64).unwrap();
            let d_la = dev.alloc_zeros::<f32>(32 * h).unwrap();
            let d_lsk = dev.alloc_zeros::<f32>(32 * h * 3 * 128).unwrap();
            let d_ld = dev.alloc_zeros::<f32>(32 * h * 3 * 64).unwrap();
            k.gdp_simt16(dp(&dq), dp(&dk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64, dpf(&dal), dpf(&ddt), dpf(&ds_ro), dp(&do_ro), dpf(&d_la), dpf(&d_lsk), dpf(&d_ld), m, h, Some(-2.0), h * 4, h * 4).unwrap();
            k.sync().unwrap();
            let s_unchanged = dev.dtoh_sync_copy(&ds_ro).unwrap();
            assert_eq!(s_unchanged, s_init, "RO verify mutated live GDP state at m={m}!");
            k.gdp_rollback_state_all(dpf(&ds_ro), dpf(&d_la), dpf(&d_lsk), dpf(&d_ld), 1, h, 5.min(m), 0).unwrap();
            k.sync().unwrap();
            let s_commit = dev.dtoh_sync_copy(&ds_ro).unwrap();
            let (cc, cmd) = cos_and_max(&s5_ref, &s_commit);
            assert!(cc > 0.99999 && cmd < 1e-4, "RO commit m={m} mismatch cos={cc:.6} md={cmd:.2e}");
        }

        // 2. Multi-lane batched RO conv4 + SIMT16 verify + single-launch commit across B=3 lanes x 2 layers
        let (b_cnt, ng, hn) = (3usize, 2usize, 4usize);
        let lens = [3i32, 5i32, 2i32];
        let acc = [2i32, 4i32, 1i32];
        let starts = [0i32, 3i32, 8i32];
        let m_tot = 10usize;
        let qkvz: Vec<u16> = (0..m_tot * hn * 768).map(|_| f32_to_bf16(det_f32(&mut seed, 0.5))).collect();
        let qw: Vec<u16> = (0..hn * 128 * 4).map(|_| f32_to_bf16(det_f32(&mut seed, 0.4))).collect();
        let kw: Vec<u16> = (0..hn * 384 * 4).map(|_| f32_to_bf16(det_f32(&mut seed, 0.4))).collect();
        let vw: Vec<u16> = (0..hn * 192 * 4).map(|_| f32_to_bf16(det_f32(&mut seed, 0.4))).collect();
        let ab: Vec<u16> = (0..m_tot * hn * 4).map(|_| f32_to_bf16(det_f32(&mut seed, 0.4))).collect();
        let al = dev.htod_sync_copy(&vec![-1.2f32; hn]).unwrap();
        let dt = dev.htod_sync_copy(&vec![-0.8f32; hn]).unwrap();
        let d_qkvz = dev.htod_sync_copy(&qkvz).unwrap();
        let d_qw = dev.htod_sync_copy(&qw).unwrap();
        let d_kw = dev.htod_sync_copy(&kw).unwrap();
        let d_vw = dev.htod_sync_copy(&vw).unwrap();
        let d_ab = dev.htod_sync_copy(&ab).unwrap();
        let d_starts = dev.htod_sync_copy(&starts).unwrap();
        let d_lens = dev.htod_sync_copy(&lens).unwrap();
        let d_acc = dev.htod_sync_copy(&acc).unwrap();

        let slot_cq: Vec<_> = (0..b_cnt).map(|_| dev.alloc_zeros::<u16>(ng * 3 * hn * 128).unwrap()).collect();
        let slot_ck: Vec<_> = (0..b_cnt).map(|_| dev.alloc_zeros::<u16>(ng * 3 * hn * 384).unwrap()).collect();
        let slot_cv: Vec<_> = (0..b_cnt).map(|_| dev.alloc_zeros::<u16>(ng * 3 * hn * 192).unwrap()).collect();
        let slot_st: Vec<_> = (0..b_cnt).map(|_| dev.alloc_zeros::<f32>(ng * hn * 128 * 64).unwrap()).collect();
        let mut ref_st: Vec<_> = (0..b_cnt).map(|_| dev.alloc_zeros::<f32>(ng * hn * 128 * 64).unwrap()).collect();
        let _ = &mut ref_st;

        let mut pq = vec![0u64; ng * NC_MAX_VERIFY];
        let mut pk = vec![0u64; ng * NC_MAX_VERIFY];
        let mut pv = vec![0u64; ng * NC_MAX_VERIFY];
        let mut ps = vec![0u64; ng * NC_MAX_VERIFY];
        for g in 0..ng {
            for b in 0..b_cnt {
                pq[g * NC_MAX_VERIFY + b] = dp(&slot_cq[b]) + (g * 3 * hn * 128 * 2) as u64;
                pk[g * NC_MAX_VERIFY + b] = dp(&slot_ck[b]) + (g * 3 * hn * 384 * 2) as u64;
                pv[g * NC_MAX_VERIFY + b] = dp(&slot_cv[b]) + (g * 3 * hn * 192 * 2) as u64;
                ps[g * NC_MAX_VERIFY + b] = dpf(&slot_st[b]) + (g * hn * 128 * 64 * 4) as u64;
            }
        }
        let dp_q = dev.htod_sync_copy(&pq).unwrap();
        let dp_k = dev.htod_sync_copy(&pk).unwrap();
        let dp_v = dev.htod_sync_copy(&pv).unwrap();
        let dp_s = dev.htod_sync_copy(&ps).unwrap();
        let gq = dev.alloc_zeros::<u16>(m_tot * hn * 128).unwrap();
        let gk = dev.alloc_zeros::<u16>(m_tot * hn * 384).unwrap();
        let gv = dev.alloc_zeros::<u16>(m_tot * hn * 192).unwrap();
        let go = dev.alloc_zeros::<u16>(m_tot * hn * 64).unwrap();
        let la = dev.alloc_zeros::<f32>(ng * NC_MAX_VERIFY * hn).unwrap();
        let lsk = dev.alloc_zeros::<f32>(ng * NC_MAX_VERIFY * hn * 3 * 128).unwrap();
        let ld = dev.alloc_zeros::<f32>(ng * NC_MAX_VERIFY * hn * 3 * 64).unwrap();
        let sq = dev.alloc_zeros::<u16>(ng * NC_MAX_VERIFY * 3 * hn * 128).unwrap();
        let sk = dev.alloc_zeros::<u16>(ng * NC_MAX_VERIFY * 3 * hn * 384).unwrap();
        let sv = dev.alloc_zeros::<u16>(ng * NC_MAX_VERIFY * 3 * hn * 192).unwrap();

        for g in 0..ng {
            let off = (g * NC_MAX_VERIFY * 8) as u64;
            k.gdp_conv1d_silu_fused_batched(
                dp(&d_qkvz), dp(&d_qw), dp(&d_kw), dp(&d_vw),
                dpq(&dp_q) + off, dpq(&dp_k) + off, dpq(&dp_v) + off,
                dp(&gq), dp(&gk), dp(&gv),
                dp(&sq) + (g * NC_MAX_VERIFY * 3 * hn * 128 * 2) as u64,
                dp(&sk) + (g * NC_MAX_VERIFY * 3 * hn * 384 * 2) as u64,
                dp(&sv) + (g * NC_MAX_VERIFY * 3 * hn * 192 * 2) as u64,
                dpi(&d_starts), dpi(&d_lens), b_cnt, hn,
            ).unwrap();
            k.gdp_simt16_batched(
                dp(&gq), dp(&gk), dp(&gv), dp(&d_ab), dp(&d_ab) + (hn * 2) as u64,
                dpf(&al), dpf(&dt), dpq(&dp_s) + off, dp(&go),
                dpf(&la) + (g * NC_MAX_VERIFY * hn * 4) as u64,
                dpf(&lsk) + (g * NC_MAX_VERIFY * hn * 3 * 128 * 4) as u64,
                dpf(&ld) + (g * NC_MAX_VERIFY * hn * 3 * 64 * 4) as u64,
                dpi(&d_starts), dpi(&d_lens), b_cnt, hn, Some(-2.0), hn * 4, hn * 4,
            ).unwrap();
        }
        k.gdp_commit_journal_batched(dpq(&dp_s), dpf(&la), dpf(&lsk), dpf(&ld), dpi(&d_starts), dpi(&d_acc), b_cnt, ng, hn).unwrap();
        k.gdp_commit_conv_batched(dpq(&dp_q), dpq(&dp_k), dpq(&dp_v), dp(&sq), dp(&sk), dp(&sv), dpi(&d_starts), dpi(&d_acc), b_cnt, ng, hn).unwrap();
        k.sync().unwrap();

        // Compare against per-lane sequential conv4 + recurrent for `acc[b]` steps on layer 0 & layer 1!
        for b in 0..b_cnt {
            let r0 = starts[b] as usize;
            let ac = acc[b] as usize;
            let r_st = dev.alloc_zeros::<f32>(hn * 128 * 64).unwrap();
            let r_cq = dev.alloc_zeros::<u16>(3 * hn * 128).unwrap();
            let r_ck = dev.alloc_zeros::<u16>(3 * hn * 384).unwrap();
            let r_cv = dev.alloc_zeros::<u16>(3 * hn * 192).unwrap();
            let r_qo = dev.alloc_zeros::<u16>(ac * hn * 128).unwrap();
            let r_ko = dev.alloc_zeros::<u16>(ac * hn * 384).unwrap();
            let r_vo = dev.alloc_zeros::<u16>(ac * hn * 192).unwrap();
            let r_oo = dev.alloc_zeros::<u16>(ac * hn * 64).unwrap();
            k.gdp_conv1d_silu_fused(dp(&d_qkvz) + (r0 * hn * 768 * 2) as u64, dp(&d_qw), dp(&d_kw), dp(&d_vw), dp(&r_cq), dp(&r_ck), dp(&r_cv), dp(&r_qo), dp(&r_ko), dp(&r_vo), 0, 0, 0, ac, hn).unwrap();
            k.gdp_recurrent(dp(&r_qo), dp(&r_ko), dp(&r_vo), dp(&d_ab) + (r0 * hn * 4 * 2) as u64, dp(&d_ab) + ((r0 * hn * 4 + hn) * 2) as u64, dpf(&al), dpf(&dt), dpf(&r_st), dp(&r_oo), 0, 0, 0, ac, hn, Some(-2.0), hn * 4, hn * 4).unwrap();
            k.sync().unwrap();

            let want_st = dev.dtoh_sync_copy(&r_st).unwrap();
            let got_all = dev.dtoh_sync_copy(&slot_st[b]).unwrap();
            let layer_e = hn * 128 * 64;
            for g in 0..ng {
                let (scos, smd) = cos_and_max(&want_st, &got_all[g * layer_e..(g + 1) * layer_e]);
                assert!(scos > 0.99999 && smd < 1e-4, "batched commit lane={b} layer={g}: cos={scos:.6} md={smd:.2e}");
            }
            let want_cq = dev.dtoh_sync_copy(&r_cq).unwrap();
            let got_cq_all = dev.dtoh_sync_copy(&slot_cq[b]).unwrap();
            let cq_e = 3 * hn * 128;
            for g in 0..ng {
                assert_eq!(want_cq, got_cq_all[g * cq_e..(g + 1) * cq_e], "batched commit conv_q lane={b} layer={g}");
            }
        }
    }

    #[test]
    fn nemochonk_phase2_dense_and_moe_gpu_parity() {
        use crate::nemochonk::config::NemoChonkDenseDtype;
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        let k = NemoChonkKernels::load(&dev).expect("load NemoChonkKernels");

        let mut seed = 0x5A2E_2026_1224u64;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *s
        };
        let det_f32 = |s: &mut u64, amp: f32| -> f32 {
            let u = ((next_u64(s) >> 32) & 0xFFFF) as f32 / 65535.0;
            (u * 2.0 - 1.0) * amp
        };
        let bf16_to_f32 = |b: u16| f32::from_bits((b as u32) << 16);
        let f32_to_bf16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let r = 0x7FFFu32.wrapping_add((bits >> 16) & 1);
            ((bits.wrapping_add(r)) >> 16) as u16
        };
        let cos_and_max = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let (mut dot, mut na, mut nb, mut md) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (x, y) in a.iter().zip(b.iter()) {
                dot += (*x as f64) * (*y as f64);
                na += (*x as f64) * (*x as f64);
                nb += (*y as f64) * (*y as f64);
                md = md.max((x - y).abs());
            }
            (dot / (na.sqrt() * nb.sqrt() + 1e-30), md)
        };

        // 1. Cross-CTA Split-K (`N=64, K=1024`) + BM=32 (`M=17..32, N=512, K=512`) across all 4 B32 dtypes & all 4 epilogues
        for &(n, k_dim) in &[(64usize, 1024usize), (512usize, 512usize)] {
            let w_bf16: Vec<u16> = (0..n * k_dim).map(|_| f32_to_bf16(det_f32(&mut seed, 0.4))).collect();
            let (w_bf12, _) = NemoChonkDenseDev::pack_and_upload(&dev, None, &w_bf16, n, k_dim, NemoChonkDenseDtype::Bf12).unwrap();
            let (w_b32, _) = NemoChonkDenseDev::pack_and_upload(&dev, None, &w_bf16, n, k_dim, NemoChonkDenseDtype::Bf16).unwrap();
            let (w_fp8, _) = NemoChonkDenseDev::pack_and_upload(&dev, None, &w_bf16, n, k_dim, NemoChonkDenseDtype::Mxfp8).unwrap();
            let (w_fp4, _) = NemoChonkDenseDev::pack_and_upload(&dev, None, &w_bf16, n, k_dim, NemoChonkDenseDtype::Nvfp4Safe).unwrap();

            for &mm in &[1usize, 12usize, 24usize, 32usize] {
                let x_bf16: Vec<u16> = (0..mm * k_dim).map(|_| f32_to_bf16(det_f32(&mut seed, 0.8))).collect();
                let mut cpu = vec![0.0f32; mm * n];
                for r in 0..mm {
                    for c in 0..n {
                        let mut acc = 0.0f32;
                        for kk in 0..k_dim {
                            acc += bf16_to_f32(x_bf16[r * k_dim + kk]) * bf16_to_f32(w_bf16[c * k_dim + kk]);
                        }
                        cpu[r * n + c] = acc;
                    }
                }
                let cpu_relu2: Vec<f32> = cpu
                    .iter()
                    .map(|&v| {
                        if v <= 0.0 {
                            0.0
                        } else {
                            let cl = 16.0f32 * (v / 16.0f32).tanh();
                            cl * cl
                        }
                    })
                    .collect();
                let bias_f32: Vec<f32> = (0..mm * n).map(|_| det_f32(&mut seed, 0.5)).collect();
                let cpu_add: Vec<f32> = cpu.iter().zip(bias_f32.iter()).map(|(a, b)| a + b).collect();

                let dx = dev.htod_sync_copy(&x_bf16).unwrap();
                for (tag, wd, cos_min) in [
                    ("bf12", &w_bf12, 0.9999f64),
                    ("bf16_b32", &w_b32, 0.99995f64),
                    ("mxfp8", &w_fp8, 0.998f64),
                    ("nvfp4", &w_fp4, 0.990f64),
                ] {
                    let dy_b = dev.alloc_zeros::<u16>(mm * n).unwrap();
                    let dy_r = dev.alloc_zeros::<u16>(mm * n).unwrap();
                    let dy_f = dev.alloc_zeros::<f32>(mm * n).unwrap();
                    let dy_a = dev.htod_sync_copy(&bias_f32).unwrap();
                    k.dense_gemm(wd, dp(&dx), dp(&dy_b), mm, k_dim).unwrap();
                    k.dense_gemm_relu2(wd, dp(&dx), dp(&dy_r), mm, k_dim, 16.0).unwrap();
                    k.dense_gemm_f32(wd, dp(&dx), dp(&dy_f), mm, k_dim, false).unwrap();
                    k.dense_gemm_f32(wd, dp(&dx), dp(&dy_a), mm, k_dim, true).unwrap();
                    k.sync().unwrap();

                    let hb: Vec<f32> = dev.dtoh_sync_copy(&dy_b).unwrap().into_iter().map(bf16_to_f32).collect();
                    let hr: Vec<f32> = dev.dtoh_sync_copy(&dy_r).unwrap().into_iter().map(bf16_to_f32).collect();
                    let hf = dev.dtoh_sync_copy(&dy_f).unwrap();
                    let ha = dev.dtoh_sync_copy(&dy_a).unwrap();
                    let (cb, _) = cos_and_max(&cpu, &hb);
                    let (cr, _) = cos_and_max(&cpu_relu2, &hr);
                    let (cf, _) = cos_and_max(&cpu, &hf);
                    let (ca, _) = cos_and_max(&cpu_add, &ha);
                    assert!(cb > cos_min && cr > cos_min - 0.002 && cf > cos_min && ca > cos_min,
                        "{tag} n={n} k={k_dim} m={mm}: cb={cb:.5} cr={cr:.5} cf={cf:.5} ca={ca:.5}");
                }
            }
        }
        eprintln!("[gpu_test] Phase2 Dense BM=32 + Cross-CTA Split-K (`bf12/bf16_b32/mxfp8/nvfp4` x 4 modes): PASS");

        // 2. Skinny BF16 Split-K vector GEMV (`w_ab` N=4, `weights_proj` N=2, `K=4096`)
        for &(n, k_dim, mm) in &[(2usize, 4096usize, 1usize), (4usize, 4096usize, 1usize), (4usize, 4096usize, 8usize)] {
            let w_bf16: Vec<u16> = (0..n * k_dim).map(|_| f32_to_bf16(det_f32(&mut seed, 0.5))).collect();
            let db = dev.htod_sync_copy(&w_bf16).unwrap();
            let w_raw = NemoChonkDenseDev::Bf16 {
                buf: crate::vmm_arena::WeightBuf::Cuda(db),
                k: k_dim,
                n_valid: n,
            };
            let x_bf16: Vec<u16> = (0..mm * k_dim).map(|_| f32_to_bf16(det_f32(&mut seed, 1.0))).collect();
            let dx = dev.htod_sync_copy(&x_bf16).unwrap();
            let dy_b = dev.alloc_zeros::<u16>(mm * n).unwrap();
            let dy_f = dev.alloc_zeros::<f32>(mm * n).unwrap();
            let dy_a = dev.htod_sync_copy(&vec![1.25f32; mm * n]).unwrap();
            k.dense_gemm(&w_raw, dp(&dx), dp(&dy_b), mm, k_dim).unwrap();
            k.dense_gemm_f32(&w_raw, dp(&dx), dp(&dy_f), mm, k_dim, false).unwrap();
            k.dense_gemm_f32(&w_raw, dp(&dx), dp(&dy_a), mm, k_dim, true).unwrap();
            k.sync().unwrap();
            let mut cpu = vec![0.0f32; mm * n];
            for r in 0..mm {
                for c in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k_dim {
                        acc += bf16_to_f32(x_bf16[r * k_dim + kk]) * bf16_to_f32(w_bf16[c * k_dim + kk]);
                    }
                    cpu[r * n + c] = acc;
                }
            }
            let cpu_add: Vec<f32> = cpu.iter().map(|v| v + 1.25).collect();
            let hb: Vec<f32> = dev.dtoh_sync_copy(&dy_b).unwrap().into_iter().map(bf16_to_f32).collect();
            let hf = dev.dtoh_sync_copy(&dy_f).unwrap();
            let ha = dev.dtoh_sync_copy(&dy_a).unwrap();
            let (cb, _) = cos_and_max(&cpu, &hb);
            let (cf, _) = cos_and_max(&cpu, &hf);
            let (ca, _) = cos_and_max(&cpu_add, &ha);
            assert!(cb > 0.9999 && cf > 0.99999 && ca > 0.99999, "skinny bf16 m={mm} n={n}: cb={cb} cf={cf} ca={ca}");
        }
        eprintln!("[gpu_test] Phase2 Skinny BF16 Split-K vec (w_ab/weights_proj): PASS");

        // 3. Inline `bf12_prefill_tc` parity + crossover timing (`N=4096, K=1024`) vs `strip_bf16 + cuBLAS`
        {
            let (n, k_dim) = (4096usize, 1024usize);
            let w_bf16: Vec<u16> = (0..n * k_dim).map(|_| f32_to_bf16(det_f32(&mut seed, 0.3))).collect();
            let (w_bf12, _) = NemoChonkDenseDev::pack_and_upload(&dev, None, &w_bf16, n, k_dim, NemoChonkDenseDtype::Bf12).unwrap();
            let NemoChonkDenseDev::Bf12 { ref buf, ref esc_off, ref esc_kv, e_base, ntiles, .. } = w_bf12 else { unreachable!() };
            let my_strip = dev.alloc_zeros::<u16>(n * k_dim).unwrap();
            let x_warm = dev.alloc_zeros::<u16>(128 * k_dim).unwrap();
            let y_warm = dev.alloc_zeros::<u16>(128 * n).unwrap();
            for _ in 0..8 {
                k.launch_bf12_prefill_tc(buf.device_ptr_u64(), dp(esc_off), dp(esc_kv), e_base, ntiles, dp(&x_warm), dp(&y_warm), 128, k_dim, n, k_dim, DenseOutMode::Bf16).unwrap();
            }
            k.sync().unwrap();

            for &mm in &[48usize, 64usize, 128usize, 256usize, 512usize, 1024usize, 4096usize] {
                let x_bf16: Vec<u16> = (0..mm * k_dim).map(|_| f32_to_bf16(det_f32(&mut seed, 0.6))).collect();
                let dx = dev.htod_sync_copy(&x_bf16).unwrap();
                let dy_tc = dev.alloc_zeros::<u16>(mm * n).unwrap();
                let dy_cb = dev.alloc_zeros::<u16>(mm * n).unwrap();
                let dr_tc = dev.alloc_zeros::<u16>(mm * n).unwrap();
                let df_tc = dev.alloc_zeros::<f32>(mm * n).unwrap();

                if mm <= 512 {
                    k.launch_bf12_prefill_tc(buf.device_ptr_u64(), dp(esc_off), dp(esc_kv), e_base, ntiles, dp(&dx), dp(&dy_tc), mm, k_dim, n, k_dim, DenseOutMode::Bf16).unwrap();
                    k.launch_bf12_prefill_tc(buf.device_ptr_u64(), dp(esc_off), dp(esc_kv), e_base, ntiles, dp(&dx), dp(&dr_tc), mm, k_dim, n, k_dim, DenseOutMode::Relu2(16.0)).unwrap();
                    k.launch_bf12_prefill_tc(buf.device_ptr_u64(), dp(esc_off), dp(esc_kv), e_base, ntiles, dp(&dx), dp(&df_tc), mm, k_dim, n, k_dim, DenseOutMode::F32).unwrap();
                    k.launch("nemochonk_bf12_dequant_rows", (ntiles as u32, (k_dim / 32).div_ceil(8) as u32, 1), (256, 1, 1), 0,
                        KArgs::new().v(buf.device_ptr_u64()).v(dp(esc_off)).v(dp(esc_kv)).v(e_base).v(dp(&my_strip)).v(0i32).v(n as i32).v(k_dim as i32)).unwrap();
                    k.cublas_bf16_gemm(dp(&dx), dp(&my_strip), dp(&dy_cb), mm, n, k_dim, k_dim, n, false).unwrap();
                    k.sync().unwrap();
                    let htc: Vec<f32> = dev.dtoh_sync_copy(&dy_tc).unwrap().into_iter().map(bf16_to_f32).collect();
                    let hcb: Vec<f32> = dev.dtoh_sync_copy(&dy_cb).unwrap().into_iter().map(bf16_to_f32).collect();
                    let hrc: Vec<f32> = dev.dtoh_sync_copy(&dr_tc).unwrap().into_iter().map(bf16_to_f32).collect();
                    let hfc = dev.dtoh_sync_copy(&df_tc).unwrap();
                    let r_cb: Vec<f32> = hcb
                        .iter()
                        .map(|&v| {
                            if v <= 0.0 {
                                0.0
                            } else {
                                let cl = 16.0f32 * (v / 16.0f32).tanh();
                                cl * cl
                            }
                        })
                        .collect();
                    let (cb, _) = cos_and_max(&hcb, &htc);
                    let (cr, _) = cos_and_max(&r_cb, &hrc);
                    let (cf, _) = cos_and_max(&hcb, &hfc);
                    assert!(cb > 0.99995 && cr > 0.9999 && cf > 0.99995, "bf12_prefill_tc m={mm}: cb={cb} cr={cr} cf={cf}");
                }

                // Timing crossover probe (warmup 3 + median/avg 10)
                let mut time_ms = |f: &mut dyn FnMut() -> Result<()>| -> f64 {
                    for _ in 0..3 { f().unwrap(); }
                    k.sync().unwrap();
                    let t0 = std::time::Instant::now();
                    for _ in 0..10 { f().unwrap(); }
                    k.sync().unwrap();
                    t0.elapsed().as_secs_f64() * 100.0
                };
                let ms_tc = time_ms(&mut || {
                    k.launch_bf12_prefill_tc(buf.device_ptr_u64(), dp(esc_off), dp(esc_kv), e_base, ntiles, dp(&dx), dp(&dy_tc), mm, k_dim, n, k_dim, DenseOutMode::Bf16)
                });
                let ms_cb = time_ms(&mut || {
                    k.launch("nemochonk_bf12_dequant_rows", (ntiles as u32, (k_dim / 32).div_ceil(8) as u32, 1), (256, 1, 1), 0,
                        KArgs::new().v(buf.device_ptr_u64()).v(dp(esc_off)).v(dp(esc_kv)).v(e_base).v(dp(&my_strip)).v(0i32).v(n as i32).v(k_dim as i32))?;
                    k.cublas_bf16_gemm(dp(&dx), dp(&my_strip), dp(&dy_cb), mm, n, k_dim, k_dim, n, false)
                });
                eprintln!("[gpu_test] bf12 prefill N=4096 K=1024 M={mm:4}: inline_tc={ms_tc:.3}ms | strip+cuBLAS={ms_cb:.3}ms");
            }
        }

        // 4. `vec4` MoE weighted combine (`D_lat=1024` aligned & `D_lat=258` scalar fallback) + `moe_combine_rmsnorm_bf16`
        for &d_lat in &[1024usize, 258usize] {
            let (rows, top_k, n_exp) = (12usize, 4usize, 8usize);
            let route_out: Vec<f32> = (0..rows * top_k * d_lat).map(|_| det_f32(&mut seed, 1.0)).collect();
            let ids: Vec<i32> = (0..rows * top_k).map(|i| (i % n_exp) as i32).collect();
            let rw: Vec<f32> = (0..rows * top_k).map(|_| det_f32(&mut seed, 0.5).abs() + 0.05).collect();
            let norm_w: Vec<u16> = (0..d_lat).map(|_| f32_to_bf16(0.5 + det_f32(&mut seed, 0.4).abs())).collect();
            let d_ro = dev.htod_sync_copy(&route_out).unwrap();
            let d_ids = dev.htod_sync_copy(&ids).unwrap();
            let d_rw = dev.htod_sync_copy(&rw).unwrap();
            let d_nw = dev.htod_sync_copy(&norm_w).unwrap();
            let d_out = dev.alloc_zeros::<f32>(rows * d_lat).unwrap();
            let d_bf = dev.alloc_zeros::<u16>(rows * d_lat).unwrap();

            k.moe_weighted_combine_f32(dp(&d_ro), *d_ids.device_ptr(), 0, dp(&d_rw), dp(&d_out), rows, top_k, d_lat, 0, n_exp).unwrap();
            k.moe_combine_rmsnorm_bf16(dp(&d_ro), dp(&d_rw), dp(&d_nw), dp(&d_bf), rows, top_k, d_lat, 1e-6).unwrap();
            k.sync().unwrap();

            let mut cpu_out = vec![0.0f32; rows * d_lat];
            let mut cpu_bf = vec![0.0f32; rows * d_lat];
            for r in 0..rows {
                let mut ss = 0.0f32;
                for c in 0..d_lat {
                    let mut acc = 0.0f32;
                    for kk in 0..top_k {
                        acc += rw[r * top_k + kk] * route_out[(r * top_k + kk) * d_lat + c];
                    }
                    cpu_out[r * d_lat + c] = acc;
                    ss += acc * acc;
                }
                let inv = 1.0f32 / (ss / d_lat as f32 + 1e-6).sqrt();
                for c in 0..d_lat {
                    cpu_bf[r * d_lat + c] = cpu_out[r * d_lat + c] * inv * bf16_to_f32(norm_w[c]);
                }
            }
            let gpu_out = dev.dtoh_sync_copy(&d_out).unwrap();
            let gpu_bf: Vec<f32> = dev.dtoh_sync_copy(&d_bf).unwrap().into_iter().map(bf16_to_f32).collect();
            let (co, _) = cos_and_max(&cpu_out, &gpu_out);
            let (cb, _) = cos_and_max(&cpu_bf, &gpu_bf);
            assert!(co > 0.999999 && cb > 0.99995, "moe combine d_lat={d_lat}: co={co} cb={cb}");
        }
        eprintln!("[gpu_test] Phase2 MoE vec4 combine + combine_rmsnorm (d_lat=1024 & 258): PASS");
    }

    #[test]
    fn nemochonk_vit_attn_and_add_rmsnorm_gpu_parity() {
        let Ok(dev) = CudaDevice::new(0) else { return };
        let k = NemoChonkKernels::load(&dev).expect("load gpu_nemochonk.ptx");
        let mut seed = 0x51a7_7e57_1234_5678u64;

        // Test non-multiple-of-16 N=37 (checks cp.async tail mask) & N=64, H_v=4, head_dim=128
        for &n in &[37usize, 64usize] {
            let hv = 4usize;
            let q: Vec<u16> = (0..n * hv * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 0.8))).collect();
            let kk: Vec<u16> = (0..n * hv * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 0.8))).collect();
            let v: Vec<u16> = (0..n * hv * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 0.8))).collect();
            let dq = dev.htod_sync_copy(&q).unwrap();
            let dkk = dev.htod_sync_copy(&kk).unwrap();
            let dv = dev.htod_sync_copy(&v).unwrap();
            let dout = dev.alloc_zeros::<u16>(n * hv * 128).unwrap();
            k.vit_bidir_attn(dp(&dq), dp(&dkk), dp(&dv), dp(&dout), n, hv).unwrap();
            k.sync().unwrap();
            let gpu_o: Vec<f32> = dev.dtoh_sync_copy(&dout).unwrap().into_iter().map(bf16_to_f32).collect();

            let scale = (128.0f32).sqrt().recip();
            let mut cpu_o = vec![0.0f32; n * hv * 128];
            for h in 0..hv {
                for qi in 0..n {
                    let mut sc = vec![0.0f32; n];
                    let mut mx = f32::NEG_INFINITY;
                    for kj in 0..n {
                        let mut dot = 0.0f32;
                        for d in 0..128 {
                            dot += bf16_to_f32(q[(qi * hv + h) * 128 + d])
                                * bf16_to_f32(kk[(kj * hv + h) * 128 + d]);
                        }
                        let s = dot * scale;
                        sc[kj] = s;
                        if s > mx { mx = s; }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut sc {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    for kj in 0..n {
                        let p = sc[kj] / sum;
                        for d in 0..128 {
                            cpu_o[(qi * hv + h) * 128 + d] += p * bf16_to_f32(v[(kj * hv + h) * 128 + d]);
                        }
                    }
                }
            }
            let (co, md) = cos_and_max(&cpu_o, &gpu_o);
            assert!(co > 0.9999 && md < 0.02, "vit_bidir_attn n={n}: co={co} md={md}");
        }

        // Test fused `nemochonk_vit_add_rmsnorm` at D_v = 2048
        let (n, d_v) = (19usize, 2048usize);
        let x: Vec<u16> = (0..n * d_v).map(|_| f32_to_bf16(det_f32(&mut seed, 1.0))).collect();
        let tmp: Vec<u16> = (0..n * d_v).map(|_| f32_to_bf16(det_f32(&mut seed, 0.5))).collect();
        let w: Vec<u16> = (0..d_v).map(|_| f32_to_bf16(0.5 + det_f32(&mut seed, 0.5).abs())).collect();
        let dx = dev.htod_sync_copy(&x).unwrap();
        let dtmp = dev.htod_sync_copy(&tmp).unwrap();
        let dw = dev.htod_sync_copy(&w).unwrap();
        let dout = dev.alloc_zeros::<u16>(n * d_v).unwrap();
        k.vit_add_rmsnorm(dp(&dx), dp(&dtmp), dp(&dw), dp(&dout), n, d_v, 1e-5).unwrap();
        k.sync().unwrap();
        let gx_out: Vec<f32> = dev.dtoh_sync_copy(&dx).unwrap().into_iter().map(bf16_to_f32).collect();
        let gn_out: Vec<f32> = dev.dtoh_sync_copy(&dout).unwrap().into_iter().map(bf16_to_f32).collect();
        let mut cx_out = vec![0.0f32; n * d_v];
        let mut cn_out = vec![0.0f32; n * d_v];
        for r in 0..n {
            let mut ss = 0.0f32;
            for c in 0..d_v {
                let s = bf16_to_f32(x[r * d_v + c]) + bf16_to_f32(tmp[r * d_v + c]);
                cx_out[r * d_v + c] = s;
                ss += s * s;
            }
            let inv = 1.0f32 / (ss / d_v as f32 + 1e-5).sqrt();
            for c in 0..d_v {
                cn_out[r * d_v + c] = cx_out[r * d_v + c] * inv * bf16_to_f32(w[c]);
            }
        }
        let (cx, _) = cos_and_max(&cx_out, &gx_out);
        let (cn, _) = cos_and_max(&cn_out, &gn_out);
        assert!(cx > 0.99995 && cn > 0.99995, "vit_add_rmsnorm: cx={cx} cn={cn}");
        eprintln!("[gpu_test] Phase5 ViT ldmatrix.x4 + add_rmsnorm: PASS");
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_mx_down_w_col_matches_mx_down_w_zero_ulp() {
        use crate::nemochonk::pack::{
            pack_nemochonk_mxfp4_w1, pack_nemochonk_mxfp4_w2, pack_nemochonk_mxfp4_w2_col,
            NemoChonkExpertGeom,
        };
        let dev = CudaDevice::new(0).expect("cuda dev 0");
        let k = NemoChonkKernels::load(&dev).expect("nemochonk kernels");
        let (n_exp, d_lat, d_exp, top_k, m) = (6usize, 128usize, 256usize, 2usize, 73usize);
        let geom = NemoChonkExpertGeom::inner_tp(d_lat, d_exp, 0, 1).unwrap();
        let mut seed = 0x51a7_9903_u64;
        let mut w1_all = vec![0u8; n_exp * geom.w1_bytes()];
        let mut w2_all = vec![0u8; n_exp * geom.w2_bytes()];
        let w2_col_eb = geom.ns * (d_lat / 2);
        let nkb2 = geom.ns / 32;
        let s2_raw_eb = nkb2 * d_lat;
        let mut w2_col_all = vec![0u8; n_exp * w2_col_eb];
        let mut s2_raw_all = vec![0u8; n_exp * s2_raw_eb];
        for e in 0..n_exp {
            let w1_raw: Vec<u8> = (0..d_exp * (d_lat / 2))
                .map(|i| ((seed.wrapping_add(i as u64).wrapping_mul(6364136223846793005)) >> 56) as u8)
                .collect();
            let s1_raw: Vec<u8> = (0..d_exp * (d_lat / 32))
                .map(|i| (120 + ((e * 7 + i) % 9)) as u8)
                .collect();
            let w2_raw: Vec<u8> = (0..d_lat * (d_exp / 2))
                .map(|i| ((seed.wrapping_add((i + 17) as u64).wrapping_mul(2862933555777941757)) >> 56) as u8)
                .collect();
            let mut s2_raw: Vec<u8> = (0..d_lat * (d_exp / 32))
                .map(|i| (124 + ((e * 3 + i) % 3)) as u8)
                .collect();
            for b in 0..nkb2 {
                s2_raw[5 * nkb2 + b] = 115;
                s2_raw[71 * nkb2 + b] = 118;
            }
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            pack_nemochonk_mxfp4_w1(&mut w1_all[e * geom.w1_bytes()..(e + 1) * geom.w1_bytes()], &w1_raw, &s1_raw, &geom).unwrap();
            pack_nemochonk_mxfp4_w2(&mut w2_all[e * geom.w2_bytes()..(e + 1) * geom.w2_bytes()], &w2_raw, &s2_raw, &geom).unwrap();
            let col = pack_nemochonk_mxfp4_w2_col(&w2_raw, &s2_raw, &geom).unwrap();
            w2_col_all[e * w2_col_eb..(e + 1) * w2_col_eb].copy_from_slice(&col.w2_col);
            s2_raw_all[e * s2_raw_eb..(e + 1) * s2_raw_eb].copy_from_slice(&col.s2_raw);
        }

        let x_bf16: Vec<u16> = (0..m * d_lat).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
        let ids: Vec<i32> = (0..m * top_k).map(|i| ((i * 5 + 1) % n_exp) as i32).collect();
        let dx = dev.htod_sync_copy(&x_bf16).unwrap();
        let dids = dev.htod_sync_copy(&ids).unwrap();
        let dw1 = dev.htod_sync_copy(&w1_all).unwrap();
        let dw2 = dev.htod_sync_copy(&w2_all).unwrap();
        let dw2c = dev.htod_sync_copy(&w2_col_all).unwrap();
        let ds2r = dev.htod_sync_copy(&s2_raw_all).unwrap();

        let max_tiles = n_exp + (m * top_k) / 64 + 8;
        let dcnt = dev.alloc_zeros::<i32>(n_exp).unwrap();
        let doff = dev.alloc_zeros::<i32>(n_exp + 1).unwrap();
        let dlist = dev.alloc_zeros::<i32>(m * top_k).unwrap();
        let dte = dev.alloc_zeros::<i32>(max_tiles).unwrap();
        let dts = dev.alloc_zeros::<i32>(max_tiles).unwrap();
        let dnt = dev.alloc_zeros::<i32>(1).unwrap();
        let dslot = dev.alloc_zeros::<i32>(m * top_k).unwrap();
        let ldhs = nkb2.next_multiple_of(4);
        let dxq = dev.alloc_zeros::<u8>(m * d_lat).unwrap();
        let dxs = dev.alloc_zeros::<u8>(m * (d_lat / 32)).unwrap();
        let dhq = dev.alloc_zeros::<u8>(m * top_k * geom.ns).unwrap();
        let dhs = dev.alloc_zeros::<u8>(m * top_k * ldhs).unwrap();
        let dout_ref = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
        let dout_col = dev.alloc_zeros::<f32>(m * top_k * d_lat).unwrap();
        let mt1 = crate::ergo::pack::mx_mtile_bytes(d_lat / 32) as u64;
        let mt2 = crate::ergo::pack::mx_mtile_bytes(nkb2) as u64;

        let dp8 = |s: &CudaSlice<u8>| *s.device_ptr();
        let dp32 = |s: &CudaSlice<i32>| *s.device_ptr();
        let dpf = |s: &CudaSlice<f32>| *s.device_ptr();

        k.mx_plan_w(NcMxPlanWArgs {
            ids: dp32(&dids), cnt: dp32(&dcnt), off: dp32(&doff), list: dp32(&dlist),
            tile_e: dp32(&dte), tile_s: dp32(&dts), n_tiles: dp32(&dnt),
            slot_of_e: 0, owner_of_e: 0, mirror_of_e: 0, route_local_slot: dp32(&dslot),
            rows: m as i32, top_k: top_k as i32, e_first: 0, n_local: n_exp as i32,
            max_tiles: max_tiles as i32, tt: 64, my_rank: 0, world: 1,
        }).unwrap();
        k.mx_act_quant(true, *dx.device_ptr(), d_lat, m, d_lat, dp8(&dxq), d_lat, dp8(&dxs), d_lat / 32).unwrap();
        k.mx_up_w(NcMxWideArgs {
            w: dp8(&dw1), e_stride: geom.w1_bytes() as u64, mt_stride: mt1,
            aq: dp8(&dxq), as_: dp8(&dxs), list: dp32(&dlist), off: dp32(&doff),
            tile_e: dp32(&dte), tile_s: dp32(&dts), n_tiles: dp32(&dnt),
            hq: dp8(&dhq), hs: dp8(&dhs), route_out: 0, e_offs: 0,
            top_k: top_k as i32, nkb: (d_lat / 32) as i32, slice: geom.ns as i32, dim: d_lat as i32,
            lda: d_lat as i32, ldas: (d_lat / 32) as i32, ldh: geom.ns as i32, ldhs: ldhs as i32,
            clamp_c: 16.0, pad0: 0,
        }, max_tiles).unwrap();
        k.mx_down_w(NcMxWideArgs {
            w: dp8(&dw2), e_stride: geom.w2_bytes() as u64, mt_stride: mt2,
            aq: dp8(&dhq), as_: dp8(&dhs), list: dp32(&dlist), off: dp32(&doff),
            tile_e: dp32(&dte), tile_s: dp32(&dts), n_tiles: dp32(&dnt),
            hq: 0, hs: 0, route_out: dpf(&dout_ref), e_offs: 0,
            top_k: top_k as i32, nkb: nkb2 as i32, slice: geom.ns as i32, dim: d_lat as i32,
            lda: geom.ns as i32, ldas: ldhs as i32, ldh: 0, ldhs: 0,
            clamp_c: 16.0, pad0: 0,
        }, max_tiles).unwrap();
        k.mx_down_w_col(NcMxWideColArgs {
            w2_col: dp8(&dw2c), s2_raw: dp8(&ds2r),
            aq: dp8(&dhq), as_: dp8(&dhs), list: dp32(&dlist), off: dp32(&doff),
            tile_e: dp32(&dte), tile_s: dp32(&dts), n_tiles: dp32(&dnt),
            route_out: dpf(&dout_col),
            nkb: nkb2 as i32, slice: geom.ns as i32, dim: d_lat as i32,
            lda: geom.ns as i32, ldas: ldhs as i32, pad0: 0,
        }, max_tiles).unwrap();
        k.sync().unwrap();
        let h_ref = dev.dtoh_sync_copy(&dout_ref).unwrap();
        let h_col = dev.dtoh_sync_copy(&dout_col).unwrap();
        let mut max_diff = 0.0f32;
        for (i, (&a, &b)) in h_ref.iter().zip(h_col.iter()).enumerate() {
            let d = (a - b).abs();
            if d > max_diff { max_diff = d; }
            assert_eq!(a.to_bits(), b.to_bits(), "bit mismatch at idx {i}: ref={a} col={b}");
        }
        eprintln!("[gpu_test] nemochonk_mx_down_w_col vs mx_down_w: 0-ULP BIT-EXACT (max_diff={max_diff})!");
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn nemochonk_w4cert_matches_exact_lm_head_t0_and_t1_zero_ulp() {
        use crate::nemochonk::gpu::weights::NemoChonkDenseDev;
        let dev = CudaDevice::new(0).expect("cuda device");
        let k = NemoChonkKernels::load(&dev).expect("load nemochonk kernels");

        let v = 16_384usize;
        let d = 4096usize;
        let mut seed = 0x517cc1b727220a95u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            u
        };
        let f32_to_bf16 = |x: f32| -> u16 { half::bf16::from_f32(x).to_bits() };

        // Realistic RMSNorm weights with outlier channels (0.2..8.0) + realistic output.weight (~0.02 std)
        let norm_f32: Vec<f32> = (0..d)
            .map(|c| if c % 64 == 0 { 6.0 } else { 0.3 + next_f32().abs() * 1.2 })
            .collect();
        let norm_u16: Vec<u16> = norm_f32.iter().map(|&x| f32_to_bf16(x)).collect();
        let d_norm = dev.htod_sync_copy(&norm_u16).unwrap();

        let mut w_bf16 = vec![0u16; v * d];
        for r in 0..v {
            // Make a few rows strongly aligned to unit patterns so logits have realistic ~18-24 peak!
            let boost = if r < 8 { 0.14 } else if r < 64 { 0.06 } else { 0.022 };
            for c in 0..d {
                w_bf16[r * d + c] = f32_to_bf16(next_f32() * boost);
            }
        }
        let (w_bf12, _) = NemoChonkDenseDev::pack_and_upload(
            &dev, None, &w_bf16, v, d, crate::nemochonk::config::NemoChonkDenseDtype::Bf12,
        ).unwrap();
        let (w_mxfp8, _) = NemoChonkDenseDev::pack_and_upload(
            &dev, None, &w_bf16, v, d, crate::nemochonk::config::NemoChonkDenseDtype::Mxfp8,
        ).unwrap();

        for (label, w_dev, use_w6, rad_scale) in [
            ("W6Cert-Bf12", &w_bf12, true, 1.0f32),
            ("W4Cert-Mxfp8-exact", &w_mxfp8, false, 1.0f32),
            ("W4Cert-Mxfp8-bal", &w_mxfp8, false, 0.18f32),
        ] {
            let ntiles = v.div_ceil(16);
            let g_cnt = d / 32;
            let rho_seg = dev.alloc_zeros::<u16>(ntiles * 16 * 4).unwrap();
            let inv_d = dev.alloc_zeros::<f32>(d).unwrap();
            let (w4_buf, gs_row) = if use_w6 {
                let w6 = dev.alloc_zeros::<u8>(ntiles * g_cnt * 416).unwrap();
                let gs = dev.alloc_zeros::<f32>(1).unwrap();
                k.w6cert_build(w_dev, dp(&d_norm), dp(&w6), dp(&rho_seg), dp(&inv_d)).unwrap();
                (w6, gs)
            } else {
                let w4 = dev.alloc_zeros::<u8>(ntiles * g_cnt * 288).unwrap();
                let gs = dev.alloc_zeros::<f32>(ntiles * 16).unwrap();
                k.w4cert_build(w_dev, dp(&d_norm), dp(&w4), dp(&gs), dp(&rho_seg), dp(&inv_d)).unwrap();
                (w4, gs)
            };
            k.sync().unwrap();

            for &m in &[1usize, 4, 8, 16, 32] {
                // Realistic RMSNorm(h) = norm_w * unit_rms_h, aligned with row (row % 8) so peak logit ~ 20!
                let mut x_bf16 = vec![0u16; m * d];
                for r in 0..m {
                    let tgt = r % 8;
                    for c in 0..d {
                        let w_tgt = half::bf16::from_bits(w_bf16[tgt * d + c]).to_f32();
                        let h_tilde = 0.7 * next_f32() + 0.7 * w_tgt;
                        x_bf16[r * d + c] = f32_to_bf16(h_tilde * norm_f32[c]);
                    }
                }
                let dx = dev.htod_sync_copy(&x_bf16).unwrap();
                let d_ref = dev.alloc_zeros::<f32>(m * v).unwrap();
                let d_w4c = dev.alloc_zeros::<f32>(m * v).unwrap();
                k.lm_head_f32(w_dev, dp(&dx), dp(&d_ref), m).unwrap();
                k.sync().unwrap();
                let h_ref = dev.dtoh_sync_copy(&d_ref).unwrap();

                let cap = 2048usize;
                let x_seg = dev.alloc_zeros::<f32>(m * 4).unwrap();
                let chunk_cands = dev.alloc_zeros::<u64>(8 * m * 64).unwrap();
                let seed_ids = dev.alloc_zeros::<i32>(m * 64).unwrap();
                let seed_vals = dev.alloc_zeros::<f32>(m * 64).unwrap();
                let cut_buf = dev.alloc_zeros::<f32>(m).unwrap();
                let surv_ids = dev.alloc_zeros::<i32>(m * cap).unwrap();
                let surv_cnt = dev.alloc_zeros::<i32>(m).unwrap();
                let surv_ovf = dev.alloc_zeros::<i32>(m).unwrap();

                // Test 4 modes: greedy (delta=0), min_p=0.005 (delta=5.30), top_k=40, and forced overflow!
                let cases: &[(&str, f32, i32)] = &[
                    ("T0_greedy", 0.0, 0),
                    ("T1_minp005", 5.30, 0),
                    ("T1_topk40", 0.0, 40),
                    ("forced_ovf", 1000.0, 0),
                ];
                for &(cname, delta, tk) in cases {
                    let d_delta = dev.htod_sync_copy(&vec![delta; m]).unwrap();
                    let d_tk = dev.htod_sync_copy(&vec![tk; m]).unwrap();
                    k.w4cert_lm_head_f32(
                        w_dev, dp(&w4_buf), dp(&gs_row), dp(&rho_seg), dp(&inv_d),
                        use_w6, rad_scale,
                        dp(&dx), dp(&d_w4c), dp(&x_seg), dp(&chunk_cands),
                        dp(&seed_ids), dp(&seed_vals), dp(&d_delta), dp(&d_tk),
                        dp(&cut_buf), dp(&surv_ids), dp(&surv_cnt), dp(&surv_ovf),
                        m, 0, cap, 0, 0, 0, 0, 0, 0, 0,
                    ).unwrap();
                    k.sync().unwrap();
                    let h_w4c = dev.dtoh_sync_copy(&d_w4c).unwrap();
                    let h_cnt = dev.dtoh_sync_copy(&surv_cnt).unwrap();
                    let h_ovf = dev.dtoh_sync_copy(&surv_ovf).unwrap();
                    for r in 0..m {
                        let ref_row = &h_ref[r * v..(r + 1) * v];
                        let w4c_row = &h_w4c[r * v..(r + 1) * v];
                        let mut sorted_ref: Vec<(f32, usize)> = ref_row.iter().enumerate().map(|(i, &val)| (val, i)).collect();
                        sorted_ref.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        let max_v = sorted_ref[0].0;
                        // Verify argmax is IDENTICAL
                        let w4c_best = w4c_row.iter().enumerate()
                            .max_by(|(i, a), (j, b)| a.total_cmp(b).then_with(|| j.cmp(i)))
                            .unwrap();
                        assert_eq!(w4c_best.0, sorted_ref[0].1, "{label} {cname} m={m} r={r} argmax mismatch!");
                        // Verify EVERY token inside certified region matches exact logit (< 1e-4)
                        let check_thresh = if tk > 0 {
                            sorted_ref[(tk as usize - 1).min(v - 1)].0 - 1e-3
                        } else if delta >= 50.0 {
                            f32::NEG_INFINITY
                        } else {
                            max_v - delta
                        };
                        for &(rv, idx) in &sorted_ref {
                            if rv >= check_thresh {
                                let diff = (w4c_row[idx] - rv).abs();
                                assert!(
                                    diff < 5e-4,
                                    "{label} {cname} m={m} r={r} idx={idx} FALSE PRUNE or drift: ref={rv} got={} ovf={}",
                                    w4c_row[idx], h_ovf[r]
                                );
                            }
                        }
                    }
                    if r_log_ok(m, cname) {
                        let avg_surv = h_cnt.iter().map(|&c| c as f64).sum::<f64>() / m as f64;
                        eprintln!(
                            "[gpu_test] W4Cert {label} {cname:10} m={m:2}: avg_surv={avg_surv:6.1}/{v} ({:.2}% pruned) ovf={:?}",
                            (1.0 - avg_surv / v as f64) * 100.0, h_ovf
                        );
                    }
                }
            }
        }
        fn r_log_ok(m: usize, cname: &str) -> bool {
            m == 1 || m == 8 || m == 16 || cname == "forced_ovf"
        }
    }

    #[test]
    #[ignore = "requires Blackwell CUDA 13 GPU"]
    fn nemochonk_phase2_wht16_cublaslt_and_gdp_fp16_gpu_parity() {
        let dev = CudaDevice::new(0).expect("cuda dev 0");
        let k = NemoChonkKernels::load(&dev).expect("load gpu_nemochonk.ptx");
        let mut seed = 0x90a5_e272_beef_cafeu64;

        // 1. WHT16-NVFP4 (decode M=1,4,8,16,32 + native cuBLASLt W4A4 prefill M=64,137,256)
        //    and MXFP8 (native cuBLASLt W8A8 prefill M=64,137,256 + F32Add)
        NemoChonkKernels::set_global_runtime_profile(false, true);
        let n = 1024usize;
        let kk = 1024usize;
        let w_f32: Vec<f32> = (0..n * kk).map(|_| det_f32(&mut seed, 0.5)).collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let (w_wht, _) = NemoChonkDenseDev::pack_and_upload(
            &dev, None, &w_bf16, n, kk, crate::nemochonk::config::NemoChonkDenseDtype::Balanced,
        ).unwrap();
        let (w_mx8, _) = NemoChonkDenseDev::pack_and_upload(
            &dev, None, &w_bf16, n, kk, crate::nemochonk::config::NemoChonkDenseDtype::Mxfp8,
        ).unwrap();
        let (w_ref, _) = NemoChonkDenseDev::pack_and_upload(
            &dev, None, &w_bf16, n, kk, crate::nemochonk::config::NemoChonkDenseDtype::Bf12,
        ).unwrap();

        for &m in &[1usize, 4, 8, 16, 32, 37, 41, 63, 64, 137, 256] {
            let x_bf16: Vec<u16> = (0..m * kk).map(|_| f32_to_bf16(det_f32(&mut seed, 0.8))).collect();
            let dx = dev.htod_sync_copy(&x_bf16).unwrap();
            let dy_ref = dev.alloc_zeros::<f32>(m * n).unwrap();
            let dy_wht = dev.alloc_zeros::<f32>(m * n).unwrap();
            let dy_mx8 = dev.alloc_zeros::<f32>(m * n).unwrap();
            let dy_add = dev.htod_sync_copy(&vec![1.5f32; m * n]).unwrap();
            let dy_wht_bf = dev.alloc_zeros::<u16>(m * n).unwrap();
            let dy_mx8_bf = dev.alloc_zeros::<u16>(m * n).unwrap();

            k.dense_gemm_f32(&w_ref, dp(&dx), dp(&dy_ref), m, kk, false).unwrap();
            k.dense_gemm_f32(&w_wht, dp(&dx), dp(&dy_wht), m, kk, false).unwrap();
            k.dense_gemm_f32(&w_mx8, dp(&dx), dp(&dy_mx8), m, kk, false).unwrap();
            k.dense_gemm_f32(&w_wht, dp(&dx), dp(&dy_add), m, kk, true).unwrap();
            k.dense_gemm(&w_wht, dp(&dx), dp(&dy_wht_bf), m, kk).unwrap();
            k.dense_gemm(&w_mx8, dp(&dx), dp(&dy_mx8_bf), m, kk).unwrap();
            k.sync().unwrap();

            let h_ref = dev.dtoh_sync_copy(&dy_ref).unwrap();
            let h_wht = dev.dtoh_sync_copy(&dy_wht).unwrap();
            let h_mx8 = dev.dtoh_sync_copy(&dy_mx8).unwrap();
            let h_add = dev.dtoh_sync_copy(&dy_add).unwrap();
            let h_wht_bf: Vec<f32> = dev.dtoh_sync_copy(&dy_wht_bf).unwrap().into_iter().map(bf16_to_f32).collect();
            let h_mx8_bf: Vec<f32> = dev.dtoh_sync_copy(&dy_mx8_bf).unwrap().into_iter().map(bf16_to_f32).collect();

            let (c_wht, _) = cos_and_max(&h_ref, &h_wht);
            let (c_mx8, _) = cos_and_max(&h_ref, &h_mx8);
            let (c_wht_bf, _) = cos_and_max(&h_ref, &h_wht_bf);
            let (c_mx8_bf, _) = cos_and_max(&h_ref, &h_mx8_bf);
            let max_add_diff = h_wht.iter().zip(&h_add)
                .map(|(&a, &b)| ((a + 1.5) - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[gpu_test] Phase2 GEMM m={m:3}: WHT16 f32={c_wht:.5}/bf16={c_wht_bf:.5}, MXFP8 f32={c_mx8:.5}/bf16={c_mx8_bf:.5}, F32Add={max_add_diff:.2e}"
            );
            assert!(c_wht > 0.985 && c_wht_bf > 0.985, "WHT16-NVFP4 m={m} cos={c_wht}/{c_wht_bf}");
            assert!(c_mx8 > 0.998 && c_mx8_bf > 0.998, "MXFP8 m={m} cos={c_mx8}/{c_mx8_bf}");
            assert!(max_add_diff < 1e-3, "WHT16 F32Add m={m} diff={max_add_diff}");
        }

        // 2. FP16 RNE GDP state (`recurrent`, `simt16`, `prefill_wy_tc`, `rollback_state_all`) vs FP32!
        let h = 4usize;
        let m = 40usize;
        let q: Vec<u16> = (0..m * h * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
        let kk_v: Vec<u16> = (0..m * h * 3 * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
        let vv: Vec<u16> = (0..m * h * 3 * 64).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
        let ab: Vec<u16> = (0..m * h * 4).map(|_| f32_to_bf16(det_f32(&mut seed, 0.5))).collect();
        let a_log: Vec<f32> = (0..h).map(|_| -1.0 + det_f32(&mut seed, 0.3)).collect();
        let dt_b: Vec<f32> = (0..h).map(|_| -0.5 + det_f32(&mut seed, 0.2)).collect();
        let dq = dev.htod_sync_copy(&q).unwrap();
        let dkk = dev.htod_sync_copy(&kk_v).unwrap();
        let dv = dev.htod_sync_copy(&vv).unwrap();
        let dab = dev.htod_sync_copy(&ab).unwrap();
        let dal = dev.htod_sync_copy(&a_log).unwrap();
        let ddt = dev.htod_sync_copy(&dt_b).unwrap();

        // FP32 WY prefill + 6-token simt16 verify/rollback
        NemoChonkKernels::set_global_runtime_profile(false, false);
        let ds32 = dev.alloc_zeros::<u8>(h * 8192 * 4).unwrap();
        let do32 = dev.alloc_zeros::<u16>(m * h * 64).unwrap();
        k.gdp_prefill_wy_tc(
            dp(&dq), dp(&dkk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64,
            dp(&dal), dp(&ddt), dp(&ds32), dp(&do32), m, h, Some(-2.0), h * 4, h * 4,
        ).unwrap();
        let d_la = dev.alloc_zeros::<f32>(NC_MAX_VERIFY * h).unwrap();
        let d_lsk = dev.alloc_zeros::<f32>(NC_MAX_VERIFY * h * 3 * 128).unwrap();
        let d_ld = dev.alloc_zeros::<f32>(NC_MAX_VERIFY * h * 3 * 64).unwrap();
        let dv32 = dev.alloc_zeros::<u16>(6 * h * 64).unwrap();
        k.gdp_simt16(
            dp(&dq), dp(&dkk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64,
            dp(&dal), dp(&ddt), dp(&ds32), dp(&dv32),
            dp(&d_la), dp(&d_lsk), dp(&d_ld), 6, h, Some(-2.0), h * 4, h * 4,
        ).unwrap();
        k.gdp_rollback_state_all(dp(&ds32), dp(&d_la), dp(&d_lsk), dp(&d_ld), 1, h, 4, 0).unwrap();
        let do32_post = dev.alloc_zeros::<u16>(h * 64).unwrap();
        k.gdp_recurrent(
            dp(&dq), dp(&dkk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64,
            dp(&dal), dp(&ddt), dp(&ds32), dp(&do32_post), 0, 0, 0, 1, h, Some(-2.0), h * 4, h * 4,
        ).unwrap();
        k.sync().unwrap();

        // FP16 RNE WY prefill + 6-token simt16 verify/rollback + 1-token recurrent
        NemoChonkKernels::set_global_runtime_profile(true, false);
        let ds16 = dev.alloc_zeros::<u8>(h * 8192 * 2).unwrap();
        let do16 = dev.alloc_zeros::<u16>(m * h * 64).unwrap();
        k.gdp_prefill_wy_tc(
            dp(&dq), dp(&dkk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64,
            dp(&dal), dp(&ddt), dp(&ds16), dp(&do16), m, h, Some(-2.0), h * 4, h * 4,
        ).unwrap();
        let dv16 = dev.alloc_zeros::<u16>(6 * h * 64).unwrap();
        k.gdp_simt16(
            dp(&dq), dp(&dkk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64,
            dp(&dal), dp(&ddt), dp(&ds16), dp(&dv16),
            dp(&d_la), dp(&d_lsk), dp(&d_ld), 6, h, Some(-2.0), h * 4, h * 4,
        ).unwrap();
        k.gdp_rollback_state_all(dp(&ds16), dp(&d_la), dp(&d_lsk), dp(&d_ld), 1, h, 4, 0).unwrap();
        let do16_post = dev.alloc_zeros::<u16>(h * 64).unwrap();
        k.gdp_recurrent(
            dp(&dq), dp(&dkk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64,
            dp(&dal), dp(&ddt), dp(&ds16), dp(&do16_post), 0, 0, 0, 1, h, Some(-2.0), h * 4, h * 4,
        ).unwrap();
        k.sync().unwrap();
        NemoChonkKernels::set_global_runtime_profile(false, false);

        let f32_pre: Vec<f32> = dev.dtoh_sync_copy(&do32).unwrap().into_iter().map(bf16_to_f32).collect();
        let f16_pre: Vec<f32> = dev.dtoh_sync_copy(&do16).unwrap().into_iter().map(bf16_to_f32).collect();
        let f32_ver: Vec<f32> = dev.dtoh_sync_copy(&dv32).unwrap().into_iter().map(bf16_to_f32).collect();
        let f16_ver: Vec<f32> = dev.dtoh_sync_copy(&dv16).unwrap().into_iter().map(bf16_to_f32).collect();
        let f32_pst: Vec<f32> = dev.dtoh_sync_copy(&do32_post).unwrap().into_iter().map(bf16_to_f32).collect();
        let f16_pst: Vec<f32> = dev.dtoh_sync_copy(&do16_post).unwrap().into_iter().map(bf16_to_f32).collect();

        let (c_pre, d_pre) = cos_and_max(&f32_pre, &f16_pre);
        let (c_ver, d_ver) = cos_and_max(&f32_ver, &f16_ver);
        let (c_pst, d_pst) = cos_and_max(&f32_pst, &f16_pst);
        eprintln!(
            "[gpu_test] Phase2 GDP FP16 vs FP32: prefill cos={c_pre:.6} max={d_pre:.2e}, verify cos={c_ver:.6} max={d_ver:.2e}, post-commit cos={c_pst:.6} max={d_pst:.2e}"
        );
        assert!(c_pre > 0.9999 && c_ver > 0.9999 && c_pst > 0.9999);
    }

    #[test]
    #[ignore = "requires Blackwell CUDA 13 GPU"]
    fn nemochonk_v3_ut_gdp_and_dsa_bk32_gpu_parity() {
        let dev = CudaDevice::new(0).expect("cuda dev 0");
        let k = NemoChonkKernels::load(&dev).expect("load gpu_nemochonk.ptx");
        let mut seed = 0x51a7_3c9d_44b2_e109u64;

        // 1. 3-Stage Parallel UT GDP (`ut_prep` + `ut_scan_dv32/_dv16` + `ut_out_gate_norm`)
        //    vs 0-ULP `gdp_prefill_wy_tc` + `gdp_mamba2_gate_norm` across `dv32` (H=24) & `dv16` (H=8)!
        for &(h, m) in &[(24usize, 42usize), (24, 160), (8, 160)] {
            let n_ch = m.div_ceil(16);
            let q: Vec<u16> = (0..m * h * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
            let kk_v: Vec<u16> = (0..m * h * 3 * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
            let vv: Vec<u16> = (0..m * h * 3 * 64).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
            let zz: Vec<u16> = (0..m * h * 64).map(|_| f32_to_bf16(det_f32(&mut seed, 0.8))).collect();
            let ab: Vec<u16> = (0..m * h * 4).map(|_| f32_to_bf16(det_f32(&mut seed, 0.5))).collect();
            let a_log: Vec<f32> = (0..h).map(|_| -1.0 + det_f32(&mut seed, 0.3)).collect();
            let dt_b: Vec<f32> = (0..h).map(|_| -0.5 + det_f32(&mut seed, 0.2)).collect();
            let o_norm: Vec<u16> = (0..h * 64).map(|_| f32_to_bf16(1.0 + det_f32(&mut seed, 0.2))).collect();

            let dq = dev.htod_sync_copy(&q).unwrap();
            let dkk = dev.htod_sync_copy(&kk_v).unwrap();
            let dv = dev.htod_sync_copy(&vv).unwrap();
            let dz = dev.htod_sync_copy(&zz).unwrap();
            let dab = dev.htod_sync_copy(&ab).unwrap();
            let dal = dev.htod_sync_copy(&a_log).unwrap();
            let ddt = dev.htod_sync_copy(&dt_b).unwrap();
            let don = dev.htod_sync_copy(&o_norm).unwrap();

            NemoChonkKernels::set_global_runtime_profile(false, false);
            let ds_ref = dev.alloc_zeros::<u8>(h * 8192 * 4).unwrap();
            let do_raw = dev.alloc_zeros::<u16>(m * h * 64).unwrap();
            let do_ref = dev.alloc_zeros::<u16>(m * h * 64).unwrap();
            k.gdp_prefill_wy_tc(
                dp(&dq), dp(&dkk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64,
                dp(&dal), dp(&ddt), dp(&ds_ref), dp(&do_raw), m, h, Some(-2.0), h * 4, h * 4,
            ).unwrap();
            k.gdp_mamba2_gate_norm(
                dp(&do_raw), dp(&dz), dp(&don), dp(&do_ref), m, h, 1e-6, h * 64,
            ).unwrap();

            let ds_ut = dev.alloc_zeros::<u8>(h * 8192 * 4).unwrap();
            let do_ut = dev.alloc_zeros::<u16>(m * h * 64).unwrap();
            let ut_w = dev.alloc_zeros::<u16>(h * n_ch * 48 * 128).unwrap();
            let ut_u = dev.alloc_zeros::<u16>(h * n_ch * 48 * 64).unwrap();
            let ut_kt = dev.alloc_zeros::<u16>(h * n_ch * 128 * 48).unwrap();
            let ut_p = dev.alloc_zeros::<u16>(h * n_ch * 16 * 48).unwrap();
            let ut_qd = dev.alloc_zeros::<u16>(h * n_ch * 16 * 128).unwrap();
            let ut_exp = dev.alloc_zeros::<f32>(h * n_ch).unwrap();
            let ut_sh = dev.alloc_zeros::<u16>(h * n_ch * 64 * 128).unwrap();
            let ut_dl = dev.alloc_zeros::<u16>(h * n_ch * 64 * 48).unwrap();
            k.gdp_ut_prep(
                dp(&dq), dp(&dkk), dp(&dv), dp(&dab), dp(&dab) + (h * 2) as u64,
                dp(&dal), dp(&ddt), dp(&ut_w), dp(&ut_u), dp(&ut_kt), dp(&ut_p), dp(&ut_qd), dp(&ut_exp),
                0, m, h, n_ch, Some(-2.0), h * 4, h * 4,
            ).unwrap();
            k.gdp_ut_scan(
                dp(&ut_w), dp(&ut_u), dp(&ut_kt), dp(&ut_exp), dp(&ut_sh), dp(&ut_dl), dp(&ds_ut),
                0, m, h, n_ch, 0, 0,
            ).unwrap();
            k.gdp_ut_out_gate_norm(
                dp(&ut_qd), dp(&ut_p), dp(&ut_sh), dp(&ut_dl), dp(&dz), dp(&don), dp(&do_ut),
                0, m, h, n_ch, 1e-6, h * 64,
            ).unwrap();
            k.sync().unwrap();

            let o_ref: Vec<f32> = dev.dtoh_sync_copy(&do_ref).unwrap().into_iter().map(bf16_to_f32).collect();
            let o_ut: Vec<f32> = dev.dtoh_sync_copy(&do_ut).unwrap().into_iter().map(bf16_to_f32).collect();
            let s_ref_b = dev.dtoh_sync_copy(&ds_ref).unwrap();
            let s_ut_b = dev.dtoh_sync_copy(&ds_ut).unwrap();
            let s_ref: Vec<f32> = s_ref_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let s_ut: Vec<f32> = s_ut_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let (co, mo) = cos_and_max(&o_ref, &o_ut);
            let (cs, ms) = cos_and_max(&s_ref, &s_ut);
            eprintln!("[gpu_test] v3 UT GDP H={h:2} M={m:3}: out cos={co:.6} max={mo:.2e}, state cos={cs:.6} max={ms:.2e}");
            assert!(co > 0.9999 && cs > 0.9999, "UT GDP parity H={h} M={m}: co={co} cs={cs}");
        }

        // 2. 2-WG BK=32 DSA MQA (`nemochonk_dsa_sparse_mqa_tc_bk32`) vs `BK=16` (`nemochonk_dsa_sparse_mqa_tc`)
        let m = 64usize;
        let nh = 16usize;
        let q_h: Vec<u16> = (0..m * nh * 256).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
        let k_h: Vec<u16> = (0..m * 256).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
        let v_h: Vec<u16> = (0..m * 256).map(|_| f32_to_bf16(det_f32(&mut seed, 0.7))).collect();
        let ki_h: Vec<u16> = (0..m * 128).map(|_| f32_to_bf16(det_f32(&mut seed, 0.5))).collect();
        let dq = dev.htod_sync_copy(&q_h).unwrap();
        let dk = dev.htod_sync_copy(&k_h).unwrap();
        let dv = dev.htod_sync_copy(&v_h).unwrap();
        let dki = dev.htod_sync_copy(&ki_h).unwrap();
        for &(kv_mode, stride, label) in &[
            (0i32, 528usize, "fp8"),
            (1i32, 1024usize, "bf16"),
            (2i32, 800usize, "bf12"),
            (3i32, 296usize, "nvfp4"),
        ] {
            let d_kv = dev.alloc_zeros::<u8>(m * stride).unwrap();
            let d_ikv = dev.alloc_zeros::<u8>(m * 132).unwrap();
            k.dsa_kv_write(dp(&dk), dp(&dv), dp(&dki), dp(&d_kv), dp(&d_ikv), 0, m, 0, kv_mode, 256, 256).unwrap();
            let do_bk16 = dev.alloc_zeros::<u16>(m * nh * 256).unwrap();
            let do_bk32 = dev.alloc_zeros::<u16>(m * nh * 256).unwrap();
            NemoChonkKernels::set_global_runtime_profile(false, false);
            k.dsa_sparse_mqa_tc(dp(&dq), dp(&d_kv), 0, dp(&do_bk16), 0, m, nh, 0, 2048, kv_mode, nh * 256).unwrap();
            NemoChonkKernels::set_global_runtime_profile(false, true);
            k.dsa_sparse_mqa_tc(dp(&dq), dp(&d_kv), 0, dp(&do_bk32), 0, m, nh, 0, 2048, kv_mode, nh * 256).unwrap();
            k.sync().unwrap();
            NemoChonkKernels::set_global_runtime_profile(false, false);
            let o16: Vec<f32> = dev.dtoh_sync_copy(&do_bk16).unwrap().into_iter().map(bf16_to_f32).collect();
            let o32: Vec<f32> = dev.dtoh_sync_copy(&do_bk32).unwrap().into_iter().map(bf16_to_f32).collect();
            let (co, mo) = cos_and_max(&o16, &o32);
            eprintln!("[gpu_test] v3 DSA BK=32 vs BK=16 ({label}): cos={co:.7} max={mo:.2e}");
            assert!(co > 0.99999 && mo < 1e-2, "DSA BK32 parity {label}: co={co} mo={mo}");
        }
    }
}

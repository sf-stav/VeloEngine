//! `nemochonk::model::scratch` — Shared bounded workspace buffers for chunked prefill (`<= 512`),
//! decode (`M=1..32`), MTP-3 verify (`M=4`), GDP rollback journals, DSA split-K attention,
//! MXFP4 / TFQ5 LatentMoE routing/planning, and FP32 sampling/logprobs.

use crate::nemochonk::config::{NemoChonkConfig, NemoChonkPackKind};
use crate::nemochonk::gpu::{dp, NC_MAX_VERIFY, NC_MX_PLAN_BYTES, NC_MX_TT};
use crate::nemochonk::tp::shard::NemoChonkShard;
use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DevicePtr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub const PREFILL_CHUNK: usize = 4096;
pub const NC_SOLO_CHUNK_DEFAULT: usize = 4095;
pub const NC_SOLO_CHUNK_TP4: usize = 8192;
pub const NC_INTERLEAVE_CHUNK: usize = 2048;
pub const NC_TAIL_MERGE: usize = 512;

static NC_SOLO_CHUNK_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Propagate head `--prefill-chunk <N>` onto TP worker nodes (whose `std::env::args()` only hold
/// `--node` flags) before allocating `NemoChonkScratch`.
pub fn set_prefill_solo_chunk_override(chunk: Option<usize>) {
    NC_SOLO_CHUNK_OVERRIDE.store(chunk.unwrap_or(0), Ordering::Relaxed);
}

/// Parse `--prefill-chunk` from an explicit argv slice (used by TP head/node sync).
pub fn parse_prefill_chunk_from_argv(argv: &[String]) -> Option<usize> {
    let mut out = None;
    let mut i = 0usize;
    while i < argv.len() {
        if argv[i] == "--prefill-chunk" && i + 1 < argv.len() {
            out = argv[i + 1].parse::<usize>().ok();
            i += 2;
        } else if let Some(v) = argv[i].strip_prefix("--prefill-chunk=") {
            out = v.parse::<usize>().ok();
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

/// Resolve solo prefill chunk size (`ST-PF-004` / `ST-PF-009`): `8192` on `TP >= 4`, `4095` on
/// `TP <= 3`, or explicit `--prefill-chunk <64..=16384>`.
pub fn resolve_prefill_solo_chunk(world: usize) -> usize {
    let ov = NC_SOLO_CHUNK_OVERRIDE.load(Ordering::Relaxed);
    if ov > 0 {
        return ov.clamp(64, 16384);
    }
    let def = if world >= 4 {
        NC_SOLO_CHUNK_TP4
    } else {
        NC_SOLO_CHUNK_DEFAULT
    };
    let mut cli_chunk: Option<usize> = None;
    let mut args = std::env::args();
    while let Some(a) = args.next() {
        if a == "--prefill-chunk" {
            if let Some(v) = args.next() {
                cli_chunk = v.parse::<usize>().ok();
            }
        } else if let Some(v) = a.strip_prefix("--prefill-chunk=") {
            cli_chunk = v.parse::<usize>().ok();
        }
    }
    cli_chunk.unwrap_or(def).clamp(64, 16384)
}

/// Scratch capacity covering `solo_chunk + NC_TAIL_MERGE` (`ST-PF-004` ragged tail absorption).
pub fn prefill_scratch_cap(world: usize) -> usize {
    resolve_prefill_solo_chunk(world)
        .saturating_add(NC_TAIL_MERGE)
        .max(PREFILL_CHUNK)
}
pub const DSA_SPLITS_DEC: usize = 16;
pub const DSA_SPLITS_PF: usize = 4;
pub const DSA_SPLITS_MAX: usize = 64;
pub const DSA_PAGE_SIZE: usize = 256;
pub const DSA_BND_STRIDE: usize = 512;
pub const DSA_N_SEED: usize = 16;
pub const NC_MAX_SPEC_LANES: usize = 32;
pub const NC_TOP_CHUNKS: usize = 8;
pub const NC_VP_TOPS_K_LOC: usize = 128;
pub const NC_VP_TOPS_STRIDE: usize = (6 + 2 * NC_VP_TOPS_K_LOC + 3) & !3;
pub const NC_VP_TOPS_CHUNK_K: usize = 64;
pub const NC_VP_TOPS_CHUNK_STRIDE: usize = (6 + 2 * NC_VP_TOPS_CHUNK_K + 3) & !3;
pub const NC_VP_P_OUT_CAP: usize = 512;
pub const NC_NUC_LOCAL_CAP: usize = 128;
pub const NC_NUC_PACK_STRIDE: usize = 2 + 2 * NC_NUC_LOCAL_CAP;
pub const NC_W4C_CAP: usize = 8192;
pub const NC_UT_CHUNKS: usize = 16; // 16 chunks x 16 tok = 256 tok sub-chunk (14.4 MiB L2-resident!)

/// GPU-resident Preconditioned Certified LM-Head table (`W6Cert` INT6-b32 for `exact` 0-ULP,
/// `W4Cert` NVFP4 for opt-in `balanced`/`max`), built directly from active `model.output` + `model.norm`.
pub struct NemoChonkW4CertDev {
    pub w4_buf: CudaSlice<u8>,
    pub gs_row: CudaSlice<f32>,
    pub rho_seg: CudaSlice<u16>,
    pub inv_d: CudaSlice<f32>,
    pub ntiles: usize,
    pub k: usize,
    pub n_valid: usize,
    pub is_w6: bool,
}

pub struct NemoChonkScratch {
    pub max_m: usize,
    pub max_seq: usize,
    pub dim: usize,
    pub d_lat: usize,
    pub moe_ns: usize,
    pub top_k: usize,
    pub num_experts: usize,
    pub num_gdp: usize,
    pub num_dsa: usize,
    pub gdp_hn: usize,
    pub dsa_hn: usize,
    pub dsa_idx_n_heads: usize,
    pub dsa_topk: usize,
    pub max_wide_tiles: usize,

    // Token IDs & CUDA-graph dynamic start_pos
    pub tok_ids: CudaSlice<i32>,       // [max_m]
    pub d_pos: CudaSlice<i32>,         // [1] device-side start_pos for zero-recapture CUDA graphs
    pub d_mtp_pos: CudaSlice<i32>,     // [1]

    // Wide residual [max_m, 3, D] & activations
    pub r_wide: CudaSlice<u16>,        // [max_m, 3, D] BF16
    pub x_attn: CudaSlice<u16>,        // [max_m, D] BF16
    pub x_sc: CudaSlice<u16>,          // [max_m, D] BF16
    pub u_attn: CudaSlice<u16>,        // [max_m, D] BF16
    pub u_routed: CudaSlice<u16>,      // [max_m, D] BF16
    pub u_shared: CudaSlice<u16>,      // [max_m, D] BF16
    pub h_final: CudaSlice<u16>,       // [max_m, D] BF16
    pub mtp_concat: CudaSlice<u16>,    // [max_m, 2 * D] BF16
    pub mtp_x: CudaSlice<u16>,         // [max_m, D] BF16
    pub mtp_h: CudaSlice<u16>,         // [max_m, D] BF16

    // Packed TP AllReduce buffer `[max_m, D + D_lat]` F32
    pub ar_f32: CudaSlice<f32>,

    // Dense FFN / Shared Expert intermediate `[max_m, max(ff_ns, sh_ns)]` BF16
    pub ffn_h: CudaSlice<u16>,

    // GDP projections & conv outputs (`ST-GEMM-031` fused `[q; k; v; z]` & `[a; b]`)
    pub gdp_qkvz: CudaSlice<u16>,      // [max_m, gdp_hn * 768]
    pub gdp_ab: CudaSlice<u16>,        // [max_m, gdp_hn * 4]
    pub gdp_q: CudaSlice<u16>,         // [max_m, gdp_hn * 128]
    pub gdp_k: CudaSlice<u16>,         // [max_m, gdp_hn * 3 * 128]
    pub gdp_v: CudaSlice<u16>,         // [max_m, gdp_hn * 3 * 64]
    pub gdp_o: CudaSlice<u16>,         // [max_m, gdp_hn * 64]
    pub gdp_o_norm: CudaSlice<u16>,    // [max_m, gdp_hn * 64]
    // L2-resident 3-stage parallel UT/WY GDP prefill scratch (`14.4 MiB` on TP=1, fits 100% in 24 MiB L2!)
    pub gdp_ut_w: CudaSlice<u16>,      // [gdp_hn, NC_UT_CHUNKS, 48, 128]
    pub gdp_ut_u: CudaSlice<u16>,      // [gdp_hn, NC_UT_CHUNKS, 48, 64]
    pub gdp_ut_kt: CudaSlice<u16>,     // [gdp_hn, NC_UT_CHUNKS, 128, 48]
    pub gdp_ut_p: CudaSlice<u16>,      // [gdp_hn, NC_UT_CHUNKS, 16, 48]
    pub gdp_ut_qd: CudaSlice<u16>,     // [gdp_hn, NC_UT_CHUNKS, 16, 128]
    pub gdp_ut_s_hist: CudaSlice<u16>, // [gdp_hn, NC_UT_CHUNKS, 64, 128]
    pub gdp_ut_delta: CudaSlice<u16>,  // [gdp_hn, NC_UT_CHUNKS, 64, 48]
    pub gdp_ut_exp_end: CudaSlice<f32>,// [gdp_hn, NC_UT_CHUNKS]

    // GDP speculative rollback journals (`32-row` rank-3 journal; verify is RO so no `gdp_base_states` copy needed!)
    pub gdp_log_alpha: CudaSlice<f32>,    // [num_gdp, NC_MAX_VERIFY, gdp_hn]
    pub gdp_log_sk: CudaSlice<f32>,       // [num_gdp, NC_MAX_VERIFY, gdp_hn, 3, 128]
    pub gdp_log_delta: CudaSlice<f32>,    // [num_gdp, NC_MAX_VERIFY, gdp_hn, 3, 64]
    pub gdp_snap_conv_q: CudaSlice<u16>,  // [num_gdp, NC_MAX_VERIFY, 3, gdp_hn * 128]
    pub gdp_snap_conv_k: CudaSlice<u16>,  // [num_gdp, NC_MAX_VERIFY, 3, gdp_hn * 3 * 128]
    pub gdp_snap_conv_v: CudaSlice<u16>,  // [num_gdp, NC_MAX_VERIFY, 3, gdp_hn * 3 * 64]

    // DSA MQA & Indexer scratch (`ST-GEMM-031` fused `[q; k; v]`)
    pub dsa_qkv: CudaSlice<u16>,          // [max_m, (dsa_hn + 2) * 256]
    pub dsa_o: CudaSlice<u16>,            // [max_m, dsa_hn * 256]
    pub dsa_idx_q_in: CudaSlice<u16>,     // [max_m, D]
    pub dsa_idx_q_bf16: CudaSlice<u16>,   // [max_m, n_I * 128]
    pub dsa_idx_k_raw: CudaSlice<u16>,    // [max_m, 128]
    pub dsa_idx_k_norm: CudaSlice<u16>,   // [max_m, 128]
    pub dsa_idx_w_bf16: CudaSlice<u16>,   // [max_m, n_I]
    pub dsa_idx_q_fp8: CudaSlice<u8>,     // [max_m, n_I * 128]
    pub dsa_idx_w_eff: CudaSlice<f32>,    // [max_m, n_I]
    pub dsa_idx_scores: CudaSlice<f32>,   // [idx_score_rows, max_seq]
    pub dsa_idx_hist: CudaSlice<u32>,     // [max(max_m, NC_MAX_VERIFY), 256]
    pub idx_score_rows: usize,
    pub idx_max_pages: usize,
    pub idx_page_ub: CudaSlice<f32>,      // [NC_MAX_VERIFY, idx_max_pages]
    pub idx_seed_pages: CudaSlice<i32>,   // [NC_MAX_VERIFY, DSA_N_SEED]
    pub idx_seed_mask: CudaSlice<u8>,     // [NC_MAX_VERIFY, idx_max_pages]
    pub idx_seed_scores: CudaSlice<f32>,  // [NC_MAX_VERIFY, DSA_N_SEED * DSA_PAGE_SIZE]
    pub idx_page_state: CudaSlice<u8>,    // [NC_MAX_VERIFY, idx_max_pages]
    pub dsa_topk_idx: CudaSlice<i32>,     // [max_m, topk]
    pub dsa_partial_out: CudaSlice<f32>,  // [NC_MAX_VERIFY, dsa_hn, DSA_SPLITS_MAX, 256]
    pub dsa_partial_m: CudaSlice<f32>,
    pub dsa_partial_l: CudaSlice<f32>,
    /// Rows one batched pass may have: the partial buffers hold at least one split of each.
    pub dsa_partial_rows: usize,

    // ST-TP-026 Helix KV Parallelism scratch (`helix_world > 1` only)
    pub helix_world: usize,
    pub helix_m_cap: usize,
    pub helix_h_all: usize,
    pub helix_h_max: usize,
    pub helix_h_spans: Vec<(usize, usize)>,
    pub helix_tree_layer_stride: usize,
    pub helix_q_bf16: Option<CudaSlice<u16>>,      // [H_ALL, helix_m_cap, 256]
    pub helix_topk_gather: Option<CudaSlice<u64>>, // [helix_world, helix_m_cap, dsa_topk]
    pub helix_ncand: Option<CudaSlice<i32>>,       // [helix_m_cap]
    pub helix_a2a_src: Option<CudaSlice<f32>>,     // [helix_world, helix_m_cap, h_max, 260]
    pub helix_a2a_dst: Option<CudaSlice<f32>>,     // [helix_world, helix_m_cap, h_max, 260]
    pub helix_h_dst: Option<CudaSlice<u32>>,       // [H_ALL] ((dst_r << 16) | dst_hl)
    pub helix_tree_kv: Option<CudaSlice<u8>>,      // [num_dsa, 32, 1024 + 132]

    // LatentMoE router, plans, MXFP4 / TFQ5 activations, combine
    pub moe_logits: CudaSlice<f32>,       // [max_m, E]
    pub moe_ids: CudaSlice<i32>,          // [max_m * top_k]
    pub moe_rw: CudaSlice<f32>,           // [max_m * top_k]
    pub moe_local_slot: CudaSlice<i32>,   // [max_m * top_k]
    pub moe_z_in: CudaSlice<u16>,         // [max_m, D_lat] BF16
    pub moe_z_norm: CudaSlice<u16>,       // [max_m, D_lat] BF16
    pub moe_z_f32: CudaSlice<f32>,        // [max_m, D_lat] F32
    pub moe_route_out: CudaSlice<f32>,    // [max_m * top_k, D_lat] F32
    pub mx_plan: CudaSlice<u8>,           // [NC_MX_PLAN_BYTES]
    pub mx_xq: CudaSlice<u8>,             // [max_m, D_lat]
    pub mx_xs: CudaSlice<u8>,             // [max_m, D_lat / 32]
    pub mx_hq: CudaSlice<u8>,             // [max_m * top_k, moe_ns]
    pub mx_hs: CudaSlice<u8>,             // [max_m * top_k, moe_ns / 32]
    pub mx_h_bf16: Option<CudaSlice<u16>>,    // [NC_MAX_VERIFY * top_k, moe_ns] lossless ReLU^2 BF16 for col-sparse W2
    pub mx_active_mask: Option<CudaSlice<u32>>, // [NC_MAX_VERIFY * top_k, moe_ns / 32] 1-bit W1->W2 active bits
    pub wide_cnt: CudaSlice<i32>,         // [E]
    pub wide_off: CudaSlice<i32>,         // [E + 1]
    pub wide_list: CudaSlice<i32>,        // [max_m * top_k]
    pub wide_tile_e: CudaSlice<i32>,      // [max_wide_tiles]
    pub wide_tile_s: CudaSlice<i32>,      // [max_wide_tiles]
    pub wide_n_tiles: CudaSlice<i32>,     // [1]

    // Optional TFQ5 activation rotation buffers (allocated only for `PackKind::Tfq5`)
    pub tfq5_x_rot: Option<CudaSlice<u16>>,    // [max_m * top_k, D_lat] FP16
    pub tfq5_x_scale: Option<CudaSlice<f32>>,  // [max_m * top_k, D_lat / 128]
    pub tfq5_act_rot: Option<CudaSlice<u16>>,  // [max_m * top_k, moe_ns] FP16 (or E4M3 packed)
    pub tfq5_act_scale: Option<CudaSlice<f32>>,// [max_m * top_k, moe_ns / 128]
    pub tfq5_sk2_part: Option<CudaSlice<f32>>, // [8 * top_k * 2 * max(moe_ns, D_lat)] split-K=2 partial buffer

    // FP32 Logits & sampling outputs (sized for `NC_MAX_VERIFY` rows: only last row on prefill!)
    pub logits_f32: CudaSlice<f32>,       // [NC_MAX_VERIFY, vn]
    pub topk_ids: CudaSlice<i32>,         // [NC_MAX_VERIFY, 64]
    pub topk_vals: CudaSlice<f32>,        // [NC_MAX_VERIFY, 64]
    pub argmax_ids: CudaSlice<i32>,       // [NC_MAX_VERIFY]
    pub argmax_vals: CudaSlice<f32>,      // [NC_MAX_VERIFY]
    // Cauchy-Schwarz lossless Bf12 greedy LM-head workspace (`ST-SAMP-002`)
    pub cs_norms: Option<CudaSlice<u16>>, // [ntiles, 16, 16] FP16 segment norms
    pub cs_seed_part: CudaSlice<u64>,     // [128, 4] partial seed bests
    pub cs_x_seg: CudaSlice<f32>,         // [4, 16] input segment norms
    pub cs_best_u64: CudaSlice<u64>,      // [NC_MAX_VERIFY] packed (score_ord, ~id)
    // Preconditioned `0-ULP` Certified NVFP4 LM-Head workspace (`W4Cert`, BOTH T==0 and T>0!)
    pub w4_cert: Option<NemoChonkW4CertDev>,
    pub w4c_x_seg: CudaSlice<f32>,        // [NC_MAX_VERIFY, 4]
    pub w4c_row_delta: CudaSlice<f32>,    // [NC_MAX_VERIFY]
    pub w4c_row_topk: CudaSlice<i32>,     // [NC_MAX_VERIFY]
    pub w4c_cut: CudaSlice<f32>,          // [NC_MAX_VERIFY]
    pub w4c_surv_ids: CudaSlice<i32>,     // [NC_MAX_VERIFY, NC_W4C_CAP]
    pub w4c_surv_cnt: CudaSlice<i32>,     // [NC_MAX_VERIFY]
    pub w4c_surv_ovf: CudaSlice<i32>,     // [NC_MAX_VERIFY]
    pub lse_max: CudaSlice<f32>,          // [NC_MAX_VERIFY]
    pub lse_val: CudaSlice<f32>,          // [NC_MAX_VERIFY]
    pub schema_bitmask: CudaSlice<u32>,   // [(vn + 31) / 32]
    pub d_vis_pos: CudaSlice<i32>,        // [max_m]
    // ST-SPEC-047 / ST-SAMP-014 Two-Stage Draft LM-Head shortlist scratch (`<= 512 + 64` OOV candidates x 32 batched lanes)
    pub draft_cand_ids: CudaSlice<i32>,   // [NC_MAX_VERIFY * 576]
    pub draft_cand_vals: CudaSlice<f32>,  // [NC_MAX_VERIFY * 576]
    pub oov_rows: CudaSlice<i32>,         // [NC_MAX_SPEC_LANES * 64] DynOOV local row IDs

    // ST-SAMP-017 / ST-SAMP-006 / ST-SPEC-059 / ST-SAMP-019 / ST-SAMP-020 / ST-SAMP-016 / ST-SAMP-011
    pub argmax_mb_key: CudaSlice<u64>,        // [NC_MAX_VERIFY * 32]
    pub argmax_mb_val: CudaSlice<f32>,        // [NC_MAX_VERIFY * 32]
    pub argmax_mb_cnt: CudaSlice<u32>,        // [NC_MAX_VERIFY]
    pub lse_mb_max: CudaSlice<f32>,           // [NC_MAX_VERIFY * 8]
    pub lse_mb_se: CudaSlice<f64>,            // [NC_MAX_VERIFY * 8]
    pub lse_mb_cnt: CudaSlice<u32>,           // [NC_MAX_VERIFY]
    pub topk_chunk_cands: CudaSlice<u64>,     // [NC_TOP_CHUNKS * NC_MAX_VERIFY * 64]
    pub schema_words_batched: CudaSlice<u32>, // [NC_MAX_VERIFY * ceil(vn/32)]
    pub schema_row_idx: CudaSlice<i32>,       // [NC_MAX_VERIFY]
    pub eos_row_flags: CudaSlice<i32>,        // [NC_MAX_VERIFY]
    pub tops_chunk_packs: CudaSlice<f32>,     // [NC_TOP_CHUNKS * NC_MAX_VERIFY * NC_VP_TOPS_CHUNK_STRIDE]
    pub tops_solo_pack: CudaSlice<f32>,       // [NC_MAX_VERIFY * NC_VP_TOPS_STRIDE]
    pub tops_norm_ids: CudaSlice<u32>,        // [NC_MAX_VERIFY * NC_VP_P_OUT_CAP]
    pub tops_norm_vals: CudaSlice<f32>,       // [NC_MAX_VERIFY * NC_VP_P_OUT_CAP]
    pub tops_norm_cnt: CudaSlice<i32>,        // [NC_MAX_VERIFY]
    pub tops_row_overflow: CudaSlice<i32>,    // [NC_MAX_VERIFY]
    pub nuc_bins: CudaSlice<f32>,             // [NC_MAX_VERIFY * 256] ST-SAMP-020 log-histogram
    pub nuc_rows: CudaSlice<i32>,             // [NC_MAX_VERIFY]
    pub nuc_gmax: CudaSlice<f32>,             // [NC_MAX_VERIFY]
    pub nuc_gse: CudaSlice<f64>,              // [NC_MAX_VERIFY]
    pub nuc_thresh: CudaSlice<f32>,           // [NC_MAX_VERIFY]
    pub nuc_pack: CudaSlice<f32>,             // [NC_MAX_VERIFY * NC_NUC_PACK_STRIDE]
    pub vp_temps: CudaSlice<f32>,             // [NC_MAX_VERIFY]
    pub vp_top_ps: CudaSlice<f32>,            // [NC_MAX_VERIFY]
    pub vp_min_ps: CudaSlice<f32>,            // [NC_MAX_VERIFY]
    pub vp_top_ks: CudaSlice<i32>,            // [NC_MAX_VERIFY]
    pub vp_row_inv_temps: CudaSlice<f32>,     // [NC_MAX_VERIFY]
    pub vp_row_temps: CudaSlice<f32>,         // [NC_MAX_VERIFY]
    pub vp_row_top_ps: CudaSlice<f32>,        // [NC_MAX_VERIFY]
    pub vp_row_min_ps: CudaSlice<f32>,        // [NC_MAX_VERIFY]
    pub vp_row_top_ks: CudaSlice<i32>,        // [NC_MAX_VERIFY]
    pub vp_rng_states: CudaSlice<u64>,        // [NC_MAX_VERIFY]
    pub vp_rep_pens: CudaSlice<f32>,          // [NC_MAX_VERIFY]
    pub vp_freq_pens: CudaSlice<f32>,         // [NC_MAX_VERIFY]
    pub vp_pres_pens: CudaSlice<f32>,         // [NC_MAX_VERIFY]
    pub vp_slot_h_ptrs: CudaSlice<u64>,       // [NC_MAX_VERIFY]
    pub vp_hist_ptrs: CudaSlice<u64>,         // [NC_MAX_VERIFY]
    pub vp_q_ids: CudaSlice<u32>,             // [NC_MAX_VERIFY * 8 * 64]
    pub vp_q_probs: CudaSlice<f32>,           // [NC_MAX_VERIFY * 8 * 64]
    pub vp_q_cnt: CudaSlice<i32>,             // [NC_MAX_VERIFY * 8]
    pub vp_out_nkeep: CudaSlice<i32>,         // [NC_MAX_VERIFY]
    pub vp_out_emitted: CudaSlice<i32>,       // [NC_MAX_VERIFY * NC_MAX_VERIFY]
    pub vp_out_overflow: CudaSlice<i32>,      // [NC_MAX_VERIFY]
    pub vp_draft_confs: CudaSlice<f32>,       // [NC_MAX_VERIFY * 8]
    pub vp_draft_next_toks: CudaSlice<i32>,   // [NC_MAX_VERIFY]
    pub vp_round_toks: CudaSlice<i32>,        // [NC_MAX_VERIFY * 8]
    pub vp_round_tok_cnts: CudaSlice<i32>,    // [NC_MAX_VERIFY]
    pub reprime_src_rows: CudaSlice<i32>,     // [max_m]
    pub pen_hist_slots: Vec<Option<CudaSlice<i32>>>,
    pub pen_hist_vn: usize,

    // ST-SERV-001 Multi-Lane Continuous Batching pointer & index tables (`B <= 32`, `M_tot <= 32`)
    pub batch_gdp_state_ptrs: CudaSlice<u64>,    // [num_gdp, NC_MAX_VERIFY]
    pub batch_gdp_cq_ptrs: CudaSlice<u64>,       // [num_gdp, NC_MAX_VERIFY]
    pub batch_gdp_ck_ptrs: CudaSlice<u64>,       // [num_gdp, NC_MAX_VERIFY]
    pub batch_gdp_cv_ptrs: CudaSlice<u64>,       // [num_gdp, NC_MAX_VERIFY]
    pub batch_gdp_fr_ptrs: CudaSlice<u64>,       // [num_gdp, NC_MAX_VERIFY] FrontierReplay rings
    pub batch_dsa_kv_ptrs: CudaSlice<u64>,       // [num_dsa + 1, NC_MAX_VERIFY] (+1 for MTP!)
    pub batch_dsa_idx_ptrs: CudaSlice<u64>,      // [num_dsa + 1, NC_MAX_VERIFY]
    pub batch_dsa_pb_ptrs: CudaSlice<u64>,       // [num_dsa + 1, NC_MAX_VERIFY]
    pub batch_row_lane: CudaSlice<i32>,          // [max_m] (supports packed multi-prompt prefill!)
    pub batch_row_pos: CudaSlice<i32>,           // [max_m]
    pub batch_row_starts: CudaSlice<i32>,     // [NC_MAX_VERIFY]
    pub batch_row_lens: CudaSlice<i32>,       // [NC_MAX_VERIFY]
    pub batch_row_accept: CudaSlice<i32>,     // [NC_MAX_VERIFY]
    pub eos_mask_ids: CudaSlice<i32>,         // [32] ST-SAMP-004 min_tokens EOS mask IDs
    // Tree-DFlash2 fixed device buffers (`M <= NC_MAX_VERIFY`, CUDA-Graph safe!)
    pub tree_parents: CudaSlice<i32>,         // [NC_MAX_VERIFY]
    pub tree_anc_masks: CudaSlice<u32>,       // [NC_MAX_VERIFY]
    pub tree_save_mask: CudaSlice<u32>,       // [1]
    pub tree_path_nodes: CudaSlice<i32>,      // [NC_MAX_VERIFY]
    pub tree_s_buf: CudaSlice<f32>,           // [NC_MAX_TREE_S * gdp_hn * 8192] shared across GDP layers
    pub tree_dsa_kv_ptrs: CudaSlice<u64>,     // [num_dsa + 1]
    pub tree_dsa_idx_ptrs: CudaSlice<u64>,    // [num_dsa + 1]
    // Optional 3-tap residual MTP fusion scratch (`0 B` unless `--mtp-patch` loads `mtp_fc_3tap`)
    pub mtp3t_taps: Option<CudaSlice<u16>>,   // [max_m * 3 * D] BF16 (unit-RMSNormed taps 0,1,2)
    pub mtp_h_fused: Option<CudaSlice<u16>>,  // [max_m * D] BF16 (`h_final + fc_3tap(taps)`)
}

impl NemoChonkScratch {
    pub const HELIX_PREFILL_CHUNK: usize = 256;

    pub fn alloc(
        dev: &Arc<CudaDevice>,
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        max_seq: usize,
    ) -> Result<Self> {
        Self::alloc_with_helix(dev, cfg, shard, max_seq, 1)
    }

    pub fn alloc_with_helix(
        dev: &Arc<CudaDevice>,
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        max_seq: usize,
        helix_world: usize,
    ) -> Result<Self> {
        let hw = helix_world.max(1);
        let max_m = prefill_scratch_cap(shard.world);
        let dim = cfg.dim;
        let d_lat = cfg.moe.expert_latent_dim;
        let moe_ns = shard.moe_ns;
        let top_k = cfg.moe.topk;
        let num_experts = cfg.moe.num_experts;
        let ng = cfg.num_gdp_layers;
        let nd = cfg.num_dsa_layers;
        let gdp_hn = shard.gdp_hn;
        let dsa_hn = shard.dsa_hn;
        let n_i = cfg
            .mtp
            .as_ref()
            .map(|m| m.dsa.n_heads.max(cfg.dsa.n_heads))
            .unwrap_or(cfg.dsa.n_heads);
        let dsa_topk = cfg.dsa.topk;
        let max_routes = max_m * top_k;
        let max_wide_tiles = num_experts + max_routes / NC_MX_TT + 16;

        // `m >= 48` (or `>= sms / h_groups`) prefill uses zero-scratch `nemochonk_dsa_sparse_mqa_tc`,
        // while decode / verify / mid-`T` uses Head-as-M TC Split-K (`<= DSA_SPLITS_MAX`).
        let idx_score_rows = NC_MAX_VERIFY;
        let idx_max_pages = max_seq.div_ceil(DSA_PAGE_SIZE).max(1);
        let helix_m_cap = Self::HELIX_PREFILL_CHUNK.min(max_m).max(NC_MAX_VERIFY);
        let helix_h_all = cfg.n_heads;
        let helix_h_spans: Vec<(usize, usize)> = if hw > 1 {
            if shard.dsa_h_spans.len() == shard.world {
                shard.dsa_h_spans.clone()
            } else {
                vec![(shard.dsa_h0, shard.dsa_hn)]
            }
        } else {
            vec![(shard.dsa_h0, shard.dsa_hn)]
        };
        let helix_h_max = helix_h_spans.iter().map(|s| s.1).max().unwrap_or(dsa_hn).max(1);
        let partial_heads = if hw > 1 { helix_h_all } else { dsa_hn };
        let partial_cap = (NC_MAX_VERIFY * partial_heads * DSA_SPLITS_MAX).max(if hw > 1 {
            helix_m_cap * partial_heads
        } else {
            0
        });
        let helix_tree_layer_stride = 32 * (1024 + crate::nemochonk::model::state::NC_IDX_K_STRIDE);
        let (
            helix_q_bf16,
            helix_topk_gather,
            helix_ncand,
            helix_a2a_src,
            helix_a2a_dst,
            helix_h_dst,
            helix_tree_kv,
        ) = if hw > 1 {
            let mut h_dst_host = vec![0u32; helix_h_all];
            for (r, &(h0, hn)) in helix_h_spans.iter().enumerate() {
                for hl in 0..hn {
                    if h0 + hl < helix_h_all {
                        h_dst_host[h0 + hl] = ((r as u32) << 16) | (hl as u32);
                    }
                }
            }
            (
                Some(dev.alloc_zeros::<u16>(helix_h_all * helix_m_cap * 256)?),
                Some(dev.alloc_zeros::<u64>(hw * helix_m_cap * dsa_topk)?),
                Some(dev.alloc_zeros::<i32>(helix_m_cap)?),
                Some(dev.alloc_zeros::<f32>(hw * helix_m_cap * helix_h_max * 260)?),
                Some(dev.alloc_zeros::<f32>(hw * helix_m_cap * helix_h_max * 260)?),
                Some(dev.htod_sync_copy(&h_dst_host)?),
                Some(dev.alloc_zeros::<u8>(nd.max(1) * helix_tree_layer_stride)?),
            )
        } else {
            (None, None, None, None, None, None, None)
        };

        let is_tfq5 = cfg.pack_kind == NemoChonkPackKind::Tfq5;
        let (tfq5_x_rot, tfq5_x_scale, tfq5_act_rot, tfq5_act_scale, tfq5_sk2_part) = if is_tfq5 {
            (
                Some(dev.alloc_zeros::<u16>(max_routes * d_lat)?),
                Some(dev.alloc_zeros::<f32>(max_routes * (d_lat / 128))?),
                Some(dev.alloc_zeros::<u16>(max_routes * moe_ns)?),
                Some(dev.alloc_zeros::<f32>(max_routes * (moe_ns / 128))?),
                Some(dev.alloc_zeros::<f32>(8 * top_k * 4 * moe_ns.max(d_lat))?),
            )
        } else {
            (None, None, None, None, None)
        };
        let is_mxfp4 = cfg.pack_kind == NemoChonkPackKind::Mxfp4Native;
        let col_routes = NC_MAX_VERIFY * top_k;
        let (mx_h_bf16, mx_active_mask) = if is_mxfp4 && moe_ns >= 32 {
            (
                Some(dev.alloc_zeros::<u16>(col_routes * moe_ns)?),
                Some(dev.alloc_zeros::<u32>(col_routes * (moe_ns / 32))?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            max_m,
            max_seq,
            dim,
            d_lat,
            moe_ns,
            top_k,
            num_experts,
            num_gdp: ng,
            num_dsa: nd,
            gdp_hn,
            dsa_hn,
            dsa_idx_n_heads: n_i,
            dsa_topk,
            max_wide_tiles,

            tok_ids: dev.alloc_zeros::<i32>(max_m)?,
            d_pos: dev.alloc_zeros::<i32>(1)?,
            d_mtp_pos: dev.alloc_zeros::<i32>(1)?,

            r_wide: dev.alloc_zeros::<u16>(max_m * 3 * dim)?,
            x_attn: dev.alloc_zeros::<u16>(max_m * dim)?,
            x_sc: dev.alloc_zeros::<u16>(max_m * dim)?,
            u_attn: dev.alloc_zeros::<u16>(max_m * dim)?,
            u_routed: dev.alloc_zeros::<u16>(max_m * dim)?,
            u_shared: dev.alloc_zeros::<u16>(max_m * dim)?,
            h_final: dev.alloc_zeros::<u16>(max_m * dim)?,
            mtp_concat: dev.alloc_zeros::<u16>(max_m * 2 * dim)?,
            mtp_x: dev.alloc_zeros::<u16>(max_m * dim)?,
            mtp_h: dev.alloc_zeros::<u16>(max_m * dim)?,

            ar_f32: dev.alloc_zeros::<f32>(max_m * (dim + d_lat))?,
            ffn_h: dev.alloc_zeros::<u16>(max_m * shard.ff_ns.max(shard.sh_ns))?,

            gdp_qkvz: dev.alloc_zeros::<u16>(max_m * gdp_hn * 768)?,
            gdp_ab: dev.alloc_zeros::<u16>(max_m * gdp_hn * 4)?,
            gdp_q: dev.alloc_zeros::<u16>(max_m * gdp_hn * 128)?,
            gdp_k: dev.alloc_zeros::<u16>(max_m * gdp_hn * 3 * 128)?,
            gdp_v: dev.alloc_zeros::<u16>(max_m * gdp_hn * 3 * 64)?,
            gdp_o: dev.alloc_zeros::<u16>(max_m * gdp_hn * 64)?,
            gdp_o_norm: dev.alloc_zeros::<u16>(max_m * gdp_hn * 64)?,
            gdp_ut_w: dev.alloc_zeros::<u16>(gdp_hn * NC_UT_CHUNKS * 48 * 128)?,
            gdp_ut_u: dev.alloc_zeros::<u16>(gdp_hn * NC_UT_CHUNKS * 48 * 64)?,
            gdp_ut_kt: dev.alloc_zeros::<u16>(gdp_hn * NC_UT_CHUNKS * 128 * 48)?,
            gdp_ut_p: dev.alloc_zeros::<u16>(gdp_hn * NC_UT_CHUNKS * 16 * 48)?,
            gdp_ut_qd: dev.alloc_zeros::<u16>(gdp_hn * NC_UT_CHUNKS * 16 * 128)?,
            gdp_ut_s_hist: dev.alloc_zeros::<u16>(gdp_hn * NC_UT_CHUNKS * 64 * 128)?,
            gdp_ut_delta: dev.alloc_zeros::<u16>(gdp_hn * NC_UT_CHUNKS * 64 * 48)?,
            gdp_ut_exp_end: dev.alloc_zeros::<f32>(gdp_hn * NC_UT_CHUNKS)?,

            gdp_log_alpha: dev.alloc_zeros::<f32>(ng * NC_MAX_VERIFY * gdp_hn)?,
            gdp_log_sk: dev.alloc_zeros::<f32>(ng * NC_MAX_VERIFY * gdp_hn * 3 * 128)?,
            gdp_log_delta: dev.alloc_zeros::<f32>(ng * NC_MAX_VERIFY * gdp_hn * 3 * 64)?,
            gdp_snap_conv_q: dev.alloc_zeros::<u16>(ng * NC_MAX_VERIFY * 3 * gdp_hn * 128)?,
            gdp_snap_conv_k: dev.alloc_zeros::<u16>(ng * NC_MAX_VERIFY * 3 * gdp_hn * 3 * 128)?,
            gdp_snap_conv_v: dev.alloc_zeros::<u16>(ng * NC_MAX_VERIFY * 3 * gdp_hn * 3 * 64)?,

            dsa_qkv: dev.alloc_zeros::<u16>(max_m * (dsa_hn + 2) * 256)?,
            dsa_o: dev.alloc_zeros::<u16>(max_m * dsa_hn * 256)?,
            dsa_idx_q_in: dev.alloc_zeros::<u16>(max_m * dim)?,
            dsa_idx_q_bf16: dev.alloc_zeros::<u16>(max_m * n_i * 128)?,
            dsa_idx_k_raw: dev.alloc_zeros::<u16>(max_m * 128)?,
            dsa_idx_k_norm: dev.alloc_zeros::<u16>(max_m * 128)?,
            dsa_idx_w_bf16: dev.alloc_zeros::<u16>(max_m * n_i)?,
            dsa_idx_q_fp8: dev.alloc_zeros::<u8>(max_m * n_i * 128)?,
            dsa_idx_w_eff: dev.alloc_zeros::<f32>(max_m * n_i)?,
            dsa_idx_scores: dev.alloc_zeros::<f32>(idx_score_rows * max_seq)?,
            dsa_idx_hist: dev.alloc_zeros::<u32>(max_m.max(NC_MAX_VERIFY) * 256)?,
            idx_score_rows,
            idx_max_pages,
            idx_page_ub: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * idx_max_pages)?,
            idx_seed_pages: dev.alloc_zeros::<i32>(NC_MAX_VERIFY * DSA_N_SEED)?,
            idx_seed_mask: dev.alloc_zeros::<u8>(NC_MAX_VERIFY * idx_max_pages)?,
            idx_seed_scores: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * DSA_N_SEED * DSA_PAGE_SIZE)?,
            idx_page_state: dev.alloc_zeros::<u8>(NC_MAX_VERIFY * idx_max_pages)?,
            dsa_topk_idx: dev.alloc_zeros::<i32>(max_m * dsa_topk)?,
            dsa_partial_out: dev.alloc_zeros::<f32>(partial_cap * 256)?,
            dsa_partial_m: dev.alloc_zeros::<f32>(partial_cap)?,
            dsa_partial_l: dev.alloc_zeros::<f32>(partial_cap)?,
            dsa_partial_rows: partial_cap / partial_heads.max(1),

            helix_world: hw,
            helix_m_cap,
            helix_h_all,
            helix_h_max,
            helix_h_spans,
            helix_tree_layer_stride,
            helix_q_bf16,
            helix_topk_gather,
            helix_ncand,
            helix_a2a_src,
            helix_a2a_dst,
            helix_h_dst,
            helix_tree_kv,

            moe_logits: dev.alloc_zeros::<f32>(max_m * num_experts)?,
            moe_ids: dev.alloc_zeros::<i32>(max_routes)?,
            moe_rw: dev.alloc_zeros::<f32>(max_routes)?,
            moe_local_slot: dev.alloc_zeros::<i32>(max_routes)?,
            moe_z_in: dev.alloc_zeros::<u16>(max_m * d_lat)?,
            moe_z_norm: dev.alloc_zeros::<u16>(max_m * d_lat)?,
            moe_z_f32: dev.alloc_zeros::<f32>(max_m * d_lat)?,
            moe_route_out: dev.alloc_zeros::<f32>(max_routes * d_lat)?,
            mx_plan: dev.alloc_zeros::<u8>(NC_MX_PLAN_BYTES)?,
            mx_xq: dev.alloc_zeros::<u8>(max_m * d_lat)?,
            mx_xs: dev.alloc_zeros::<u8>(max_m * (d_lat / 32))?,
            mx_hq: dev.alloc_zeros::<u8>(max_routes * moe_ns)?,
            mx_hs: dev.alloc_zeros::<u8>(max_routes * (moe_ns / 32).next_multiple_of(4))?,
            mx_h_bf16,
            mx_active_mask,
            wide_cnt: dev.alloc_zeros::<i32>(num_experts)?,
            wide_off: dev.alloc_zeros::<i32>(num_experts + 1)?,
            wide_list: dev.alloc_zeros::<i32>(max_routes)?,
            wide_tile_e: dev.alloc_zeros::<i32>(max_wide_tiles)?,
            wide_tile_s: dev.alloc_zeros::<i32>(max_wide_tiles)?,
            wide_n_tiles: dev.alloc_zeros::<i32>(1)?,

            tfq5_x_rot,
            tfq5_x_scale,
            tfq5_act_rot,
            tfq5_act_scale,
            tfq5_sk2_part,

            logits_f32: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * shard.vn)?,
            topk_ids: dev.alloc_zeros::<i32>(NC_MAX_VERIFY * 64)?,
            topk_vals: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * 64)?,
            argmax_ids: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            argmax_vals: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            cs_norms: None,
            cs_seed_part: dev.alloc_zeros::<u64>(128 * 4)?,
            cs_x_seg: dev.alloc_zeros::<f32>(4 * 16)?,
            cs_best_u64: dev.alloc_zeros::<u64>(NC_MAX_VERIFY)?,
            w4_cert: None,
            w4c_x_seg: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * 4)?,
            w4c_row_delta: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            w4c_row_topk: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            w4c_cut: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            w4c_surv_ids: dev.alloc_zeros::<i32>(NC_MAX_VERIFY * NC_W4C_CAP)?,
            w4c_surv_cnt: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            w4c_surv_ovf: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            lse_max: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            lse_val: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            schema_bitmask: dev.alloc_zeros::<u32>(shard.vn.div_ceil(32))?,
            d_vis_pos: dev.alloc_zeros::<i32>(max_m)?,
            draft_cand_ids: dev.alloc_zeros::<i32>(NC_MAX_VERIFY * 576)?,
            draft_cand_vals: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * 576)?,
            oov_rows: dev.htod_sync_copy(&[-1i32; NC_MAX_SPEC_LANES * 64])?,

            argmax_mb_key: dev.alloc_zeros::<u64>(NC_MAX_VERIFY * 32)?,
            argmax_mb_val: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * 32)?,
            argmax_mb_cnt: dev.alloc_zeros::<u32>(NC_MAX_VERIFY)?,
            lse_mb_max: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * 8)?,
            lse_mb_se: dev.alloc_zeros::<f64>(NC_MAX_VERIFY * 8)?,
            lse_mb_cnt: dev.alloc_zeros::<u32>(NC_MAX_VERIFY)?,
            topk_chunk_cands: dev.alloc_zeros::<u64>(NC_TOP_CHUNKS * NC_MAX_VERIFY * 64)?,
            schema_words_batched: dev.alloc_zeros::<u32>(NC_MAX_VERIFY * shard.vn.div_ceil(32))?,
            schema_row_idx: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            eos_row_flags: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            tops_chunk_packs: dev.alloc_zeros::<f32>(NC_TOP_CHUNKS * NC_MAX_VERIFY * NC_VP_TOPS_CHUNK_STRIDE)?,
            tops_solo_pack: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * NC_VP_TOPS_STRIDE)?,
            tops_norm_ids: dev.alloc_zeros::<u32>(NC_MAX_VERIFY * NC_VP_P_OUT_CAP)?,
            tops_norm_vals: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * NC_VP_P_OUT_CAP)?,
            tops_norm_cnt: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            tops_row_overflow: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            nuc_bins: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * 256)?,
            nuc_rows: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            nuc_gmax: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            nuc_gse: dev.alloc_zeros::<f64>(NC_MAX_VERIFY)?,
            nuc_thresh: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            nuc_pack: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * (2 + 2 * 128))?,
            vp_temps: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            vp_top_ps: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            vp_min_ps: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            vp_top_ks: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            vp_row_inv_temps: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            vp_row_temps: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            vp_row_top_ps: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            vp_row_min_ps: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            vp_row_top_ks: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            vp_rng_states: dev.alloc_zeros::<u64>(NC_MAX_VERIFY)?,
            vp_rep_pens: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            vp_freq_pens: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            vp_pres_pens: dev.alloc_zeros::<f32>(NC_MAX_VERIFY)?,
            vp_slot_h_ptrs: dev.alloc_zeros::<u64>(NC_MAX_VERIFY)?,
            vp_hist_ptrs: dev.alloc_zeros::<u64>(NC_MAX_VERIFY)?,
            vp_q_ids: dev.alloc_zeros::<u32>(NC_MAX_VERIFY * 8 * 64)?,
            vp_q_probs: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * 8 * 64)?,
            vp_q_cnt: dev.alloc_zeros::<i32>(NC_MAX_VERIFY * 8)?,
            vp_out_nkeep: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            vp_out_emitted: dev.alloc_zeros::<i32>(NC_MAX_VERIFY * NC_MAX_VERIFY)?,
            vp_out_overflow: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            vp_draft_confs: dev.alloc_zeros::<f32>(NC_MAX_VERIFY * 8)?,
            vp_draft_next_toks: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            vp_round_toks: dev.alloc_zeros::<i32>(NC_MAX_VERIFY * 8)?,
            vp_round_tok_cnts: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            reprime_src_rows: dev.alloc_zeros::<i32>(max_m)?,
            pen_hist_slots: (0..NC_MAX_SPEC_LANES).map(|_| None).collect(),
            pen_hist_vn: shard.vn,

            batch_gdp_state_ptrs: dev.alloc_zeros::<u64>(ng.max(1) * NC_MAX_VERIFY)?,
            batch_gdp_cq_ptrs: dev.alloc_zeros::<u64>(ng.max(1) * NC_MAX_VERIFY)?,
            batch_gdp_ck_ptrs: dev.alloc_zeros::<u64>(ng.max(1) * NC_MAX_VERIFY)?,
            batch_gdp_cv_ptrs: dev.alloc_zeros::<u64>(ng.max(1) * NC_MAX_VERIFY)?,
            batch_gdp_fr_ptrs: dev.alloc_zeros::<u64>(ng.max(1) * NC_MAX_VERIFY)?,
            batch_dsa_kv_ptrs: dev.alloc_zeros::<u64>((nd + 1) * NC_MAX_VERIFY)?,
            batch_dsa_idx_ptrs: dev.alloc_zeros::<u64>((nd + 1) * NC_MAX_VERIFY)?,
            batch_dsa_pb_ptrs: dev.alloc_zeros::<u64>((nd + 1) * NC_MAX_VERIFY)?,
            batch_row_lane: dev.alloc_zeros::<i32>(max_m)?,
            batch_row_pos: dev.alloc_zeros::<i32>(max_m)?,
            batch_row_starts: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            batch_row_lens: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            batch_row_accept: dev.alloc_zeros::<i32>(NC_MAX_VERIFY)?,
            eos_mask_ids: dev.alloc_zeros::<i32>(32)?,
            tree_parents: dev.alloc_zeros::<i32>(NC_MAX_SPEC_LANES)?,
            tree_anc_masks: dev.alloc_zeros::<u32>(NC_MAX_SPEC_LANES)?,
            tree_save_mask: dev.alloc_zeros::<u32>(1)?,
            tree_path_nodes: dev.alloc_zeros::<i32>(NC_MAX_SPEC_LANES)?,
            tree_s_buf: dev.alloc_zeros::<f32>((16 * gdp_hn * 8192).max(1))?,
            tree_dsa_kv_ptrs: dev.alloc_zeros::<u64>(nd + 1)?,
            tree_dsa_idx_ptrs: dev.alloc_zeros::<u64>(nd + 1)?,
            mtp3t_taps: None,
            mtp_h_fused: None,
        })
    }

    /// Lazily allocate 3-tap residual MTP scratch (`mtp3t_taps`, `mtp_h_fused`) when `model.has_mtp_3tap()`.
    pub fn ensure_mtp_3tap(
        &mut self,
        dev: &Arc<CudaDevice>,
        model: &crate::nemochonk::gpu::weights::NemoChonkModelDev,
    ) -> Result<()> {
        if !model.has_mtp_3tap() {
            return Ok(());
        }
        if self.mtp3t_taps.is_none() {
            self.mtp3t_taps = Some(dev.alloc_zeros::<u16>(self.max_m * 3 * self.dim)?);
        }
        if self.mtp_h_fused.is_none() {
            self.mtp_h_fused = Some(dev.alloc_zeros::<u16>(self.max_m * self.dim)?);
        }
        Ok(())
    }

    #[inline]
    pub fn batch_dsa_pb_ptrs_layer(&self, dsa_idx: usize) -> u64 {
        (*self.batch_dsa_pb_ptrs.device_ptr()) + (dsa_idx * NC_MAX_VERIFY * 8) as u64
    }

    #[inline]
    pub fn batch_gdp_state_ptrs_layer(&self, gdp_idx: usize) -> u64 {
        (*self.batch_gdp_state_ptrs.device_ptr()) + (gdp_idx * NC_MAX_VERIFY * 8) as u64
    }
    #[inline]
    pub fn batch_gdp_cq_ptrs_layer(&self, gdp_idx: usize) -> u64 {
        (*self.batch_gdp_cq_ptrs.device_ptr()) + (gdp_idx * NC_MAX_VERIFY * 8) as u64
    }
    #[inline]
    pub fn batch_gdp_ck_ptrs_layer(&self, gdp_idx: usize) -> u64 {
        (*self.batch_gdp_ck_ptrs.device_ptr()) + (gdp_idx * NC_MAX_VERIFY * 8) as u64
    }
    #[inline]
    pub fn batch_gdp_cv_ptrs_layer(&self, gdp_idx: usize) -> u64 {
        (*self.batch_gdp_cv_ptrs.device_ptr()) + (gdp_idx * NC_MAX_VERIFY * 8) as u64
    }
    #[inline]
    pub fn batch_gdp_fr_ptrs_layer(&self, gdp_idx: usize) -> u64 {
        (*self.batch_gdp_fr_ptrs.device_ptr()) + (gdp_idx * NC_MAX_VERIFY * 8) as u64
    }
    #[inline]
    pub fn batch_dsa_kv_ptrs_layer(&self, dsa_idx: usize) -> u64 {
        (*self.batch_dsa_kv_ptrs.device_ptr()) + (dsa_idx * NC_MAX_VERIFY * 8) as u64
    }
    #[inline]
    pub fn batch_dsa_idx_ptrs_layer(&self, dsa_idx: usize) -> u64 {
        (*self.batch_dsa_idx_ptrs.device_ptr()) + (dsa_idx * NC_MAX_VERIFY * 8) as u64
    }

    #[inline]
    pub fn gdp_log_alpha_ptr(&self, gdp_idx: usize) -> u64 {
        (*self.gdp_log_alpha.device_ptr()) + (gdp_idx * NC_MAX_VERIFY * self.gdp_hn * 4) as u64
    }

    #[inline]
    pub fn gdp_log_sk_ptr(&self, gdp_idx: usize) -> u64 {
        (*self.gdp_log_sk.device_ptr()) + (gdp_idx * NC_MAX_VERIFY * self.gdp_hn * 3 * 128 * 4) as u64
    }

    #[inline]
    pub fn gdp_log_delta_ptr(&self, gdp_idx: usize) -> u64 {
        (*self.gdp_log_delta.device_ptr()) + (gdp_idx * NC_MAX_VERIFY * self.gdp_hn * 3 * 64 * 4) as u64
    }

    #[inline]
    pub fn gdp_snap_conv_q_ptr(&self, gdp_idx: usize) -> u64 {
        (*self.gdp_snap_conv_q.device_ptr()) + (gdp_idx * NC_MAX_VERIFY * 3 * self.gdp_hn * 128 * 2) as u64
    }

    #[inline]
    pub fn gdp_snap_conv_k_ptr(&self, gdp_idx: usize) -> u64 {
        (*self.gdp_snap_conv_k.device_ptr()) + (gdp_idx * NC_MAX_VERIFY * 3 * self.gdp_hn * 3 * 128 * 2) as u64
    }

    #[inline]
    pub fn gdp_snap_conv_v_ptr(&self, gdp_idx: usize) -> u64 {
        (*self.gdp_snap_conv_v.device_ptr()) + (gdp_idx * NC_MAX_VERIFY * 3 * self.gdp_hn * 3 * 64 * 2) as u64
    }

    #[inline]
    pub fn d_pos_ptr(&self) -> u64 {
        dp(&self.d_pos)
    }

    #[inline]
    pub fn d_mtp_pos_ptr(&self) -> u64 {
        dp(&self.d_mtp_pos)
    }

    /// Ensure slot `slot_idx` has a lazily allocated `[vn] i32` GPU token-frequency histogram.
    pub fn ensure_pen_hist(&mut self, dev: &Arc<cudarc::driver::CudaDevice>, slot_idx: usize) -> Result<u64> {
        ensure!(slot_idx < self.pen_hist_slots.len(), "pen_hist slot OOB");
        if self.pen_hist_slots[slot_idx].is_none() {
            self.pen_hist_slots[slot_idx] = Some(dev.alloc_zeros::<i32>(self.pen_hist_vn)?);
        }
        Ok(dp(self.pen_hist_slots[slot_idx].as_ref().unwrap()))
    }

    #[inline]
    pub fn pen_hist_ptr_opt(&self, slot_idx: usize) -> u64 {
        self.pen_hist_slots
            .get(slot_idx)
            .and_then(|o| o.as_ref())
            .map_or(0, dp)
    }

    /// Upload `[rings.len(), 64]` local `DynOOV` row IDs (`-1` padded) to `sc.oov_rows`.
    pub fn upload_oov_rows(
        &self,
        k: &crate::nemochonk::gpu::NemoChonkKernels,
        model: &crate::nemochonk::gpu::weights::NemoChonkModelDev,
        rings: &[&[u32]],
    ) -> Result<()> {
        if rings.is_empty()
            || model
                .draft_head
                .as_ref()
                .and_then(|d| d.fr_global_mask.as_ref())
                .is_none()
        {
            return Ok(());
        }
        let n = rings.len().min(NC_MAX_SPEC_LANES);
        let mut flat = vec![-1i32; n * 64];
        for (i, ring) in rings.iter().take(n).enumerate() {
            let arr = crate::nemochonk::gpu::weights::extract_oov_local_rows(
                ring,
                model.shard.v0,
                model.shard.vn,
            );
            flat[i * 64..(i + 1) * 64].copy_from_slice(&arr);
        }
        let mut dma = k.dma_ring().lock();
        let mut up = dma.begin_upload_raw(k.stream());
        up.push_slice(dp(&self.oov_rows), &flat)?;
        up.commit()
    }

    /// Build `[ntiles, 16, 16]` FP16 Cauchy-Schwarz segment norms and GPU-resident `W4Cert`
    /// preconditioned NVFP4 certified LM-head table once at boot (`ST-SAMP-002` + `W4Cert`).
    pub fn init_output_cs(
        &mut self,
        k: &crate::nemochonk::gpu::NemoChonkKernels,
        model: &crate::nemochonk::gpu::weights::NemoChonkModelDev,
    ) -> Result<()> {
        if crate::numerics::numerics_bitwise() {
            return Ok(());
        }
        if let Some(v) = crate::opts::lookup("cs-lm-head").and_then(crate::opts::get) {
            if matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false") {
                return Ok(());
            }
        }
        // 1. Build preconditioned certified LM-head table (`W6Cert` INT6-b32 for `exact` 0-ULP,
        //    `W4Cert` NVFP4 for opt-in `balanced`/`max`) directly from active `model.output` (~8 ms).
        if let Some((ntiles, k_dim, n_valid)) = match &model.output {
            crate::nemochonk::gpu::weights::NemoChonkDenseDev::Bf12 { ntiles, k, n_valid, .. }
            | crate::nemochonk::gpu::weights::NemoChonkDenseDev::Bf16B32 { ntiles, k, n_valid, .. }
            | crate::nemochonk::gpu::weights::NemoChonkDenseDev::Mxfp8 { ntiles, k, n_valid, .. }
                if *ntiles > 0 && *k >= 32 && (*k % 32 == 0) =>
            {
                Some((*ntiles, *k, *n_valid))
            }
            _ => None,
        } {
            let g_cnt = k_dim / 32;
            let use_w6 = matches!(
                crate::nemochonk::config::NemoChonkSpeedProfile::from_opts(),
                crate::nemochonk::config::NemoChonkSpeedProfile::Exact
            );
            let rho_seg = k.dev.alloc_zeros::<u16>(ntiles * 16 * 4)?;
            let inv_d = k.dev.alloc_zeros::<f32>(k_dim)?;
            let (w4_buf, gs_row) = if use_w6 {
                let w6_buf = k.dev.alloc_zeros::<u8>(ntiles * g_cnt * 416)?;
                let gs_dummy = k.dev.alloc_zeros::<f32>(1)?;
                k.w6cert_build(
                    &model.output,
                    dp(&model.norm),
                    dp(&w6_buf),
                    dp(&rho_seg),
                    dp(&inv_d),
                )?;
                (w6_buf, gs_dummy)
            } else {
                let w4_buf = k.dev.alloc_zeros::<u8>(ntiles * g_cnt * 288)?;
                let gs_row = k.dev.alloc_zeros::<f32>(ntiles * 16)?;
                k.w4cert_build(
                    &model.output,
                    dp(&model.norm),
                    dp(&w4_buf),
                    dp(&gs_row),
                    dp(&rho_seg),
                    dp(&inv_d),
                )?;
                (w4_buf, gs_row)
            };
            k.sync()?;
            self.w4_cert = Some(NemoChonkW4CertDev {
                w4_buf,
                gs_row,
                rho_seg,
                inv_d,
                ntiles,
                k: k_dim,
                n_valid,
                is_w6: use_w6,
            });
        }
        // 2. Keep legacy `Bf12` segment-norm table for standalone greedy fallback / parity tests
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
            return Ok(());
        };
        if *ntiles == 0 {
            return Ok(());
        }
        let norms = k.dev.alloc_zeros::<u16>(ntiles * 256)?;
        k.bf12_build_cs_table(
            buf.device_ptr_u64(),
            dp(esc_off),
            dp(esc_kv),
            *e_base,
            dp(&norms),
            *k_dim,
            *n_valid,
            *ntiles,
        )?;
        k.sync()?;
        self.cs_norms = Some(norms);
        Ok(())
    }
}

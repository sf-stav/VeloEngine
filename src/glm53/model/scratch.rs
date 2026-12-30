//! `glm53::model::scratch` — Pre-allocated GPU scratch workspace (`MAX_M = 512`) for GLM-5.3 and
//! GLM-5.3-Flash wide prefill (`WY` TC KDA + `FlashMLA` TC + wide `TFQ5` FP8 MoE), decode (`M = 1`),
//! speculative verify (`M <= 16`), bundled MTP, 0-ULP KDA rollback, and JSON schema masking.

use crate::glm53::config::{Glm53Config, LayerAttnKind};
use crate::glm53::gpu::{Glm53KdaBatchSlot, MappedBuf, MAX_VERIFY_GLM53};
use crate::glm53::tp::shard::Glm53Shard;
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice};
use std::sync::Arc;

pub const MAX_M: usize = 4096;
pub const ATTN_SUB_M: usize = 512;    // Attention & dense-MLP sub-batch cap (bounds attention scratch while MoE amortizes 2048 tokens!)
pub const MAX_SPLIT_K: usize = 8;
pub const SEL_STRIDE: usize = 2080; // >= index_topk(2048) + kpool_tail(3) + max_tree(16) + pad
pub const IDX_SUB_MAX: usize = 128; // DSA indexer sub-batch cap (bounds `idx_scores` to ~33 MB @ 262K!)
pub const WY_MAX_SUB: usize = 256;  // Chunk-64 WY KDA sub-batch cap (4 chunks = ~80 MB @ TP=1!)
pub const KDA_JOURNAL_CAP: usize = 64;   // Max rank-1 KDA steps buffered before materializing S
pub const KDA_JOURNAL_FLUSH: usize = 24; // Default flush threshold (~4-6 speculative rounds per S write!)

pub struct Glm53Scratch {
    pub max_seq_len: usize,
    pub score_stride: usize,
    pub mla_sub_m: usize,
    pub tok_ids_dev: MappedBuf<i32>,       // [MAX_M] zero-copy mapped host+device
    pub cache_pos_dev: MappedBuf<i32>,     // [MAX_M] zero-copy mapped host+device
    pub rope_pos_dev: MappedBuf<i32>,      // [MAX_M] logical RoPE position (equals cache_pos in linear, base+depth in tree)
    pub kv_lens_dev: MappedBuf<i32>,       // [MAX_M] zero-copy mapped host+device
    pub kda_j_len_dev: MappedBuf<i32>,     // [1] dynamic committed KDA journal length (CUDA-graph safe)
    pub row_live_mask: MappedBuf<i32>,     // [MAX_VERIFY_GLM53] Wave 7B-1c dead-row MoE mask (0=skip, 1=live)
    pub tree_parents_dev: MappedBuf<i32>,  // [MAX_VERIFY_GLM53] Milestone 1 SpecTree parents (-1 for root)
    pub tree_depths_dev: MappedBuf<i32>,   // [MAX_VERIFY_GLM53] Milestone 1 SpecTree depth offsets from base_pos
    pub tree_anc_masks_dev: MappedBuf<u32>,// [MAX_VERIFY_GLM53] Milestone 1 SpecTree ancestor bitmasks
    pub tree_commit_path_dev: MappedBuf<i32>, // [MAX_VERIFY_GLM53] accepted topological path for commit
    pub vis_pos_map_dev: CudaSlice<i32>,   // [MAX_M]
    // Stream & hidden buffers
    pub h_cur: CudaSlice<u16>,             // [MAX_M * H] BF16
    pub h_prev: CudaSlice<u16>,            // [MAX_M * H] BF16 (last-layer hidden for MTP)
    pub h_norm: CudaSlice<u16>,            // [MAX_M * H] BF16
    pub streams: CudaSlice<u16>,           // [MAX_M * 4 * H] BF16 (mHC 4-stream state on Flash)
    pub mhc_collapsed: CudaSlice<u16>,     // [MAX_M * H] BF16
    pub mhc_post: CudaSlice<f32>,          // [MAX_M * 4] F32
    pub mhc_comb: CudaSlice<f32>,          // [MAX_M * 16] F32
    pub mhc_lin_f32: CudaSlice<f32>,       // [MAX_M * 24] F32 (Wave 5C streams @ fn_w^T)
    pub mhc_row_sq: CudaSlice<f32>,        // [MAX_M] F32 (Wave 6B precomputed sum(streams^2) per row)
    pub block_out: CudaSlice<u16>,         // [MAX_M * H] BF16
    pub ar_f32: CudaSlice<f32>,            // [MAX_M * H.max(vocab_gather)] F32
    // EXL3 dense scratch
    pub a_h128: CudaSlice<u16>,            // [MAX_M * max_k_in]
    pub a_qkv3: CudaSlice<u16>,            // [3 * MAX_VERIFY_GLM53 * H]
    pub c_raw: CudaSlice<f32>,             // [4 * MAX_M * max_n_out]
    pub aux_a_h128: CudaSlice<u16>,        // [MAX_M * H] (shared expert stream)
    pub aux_c_raw: CudaSlice<f32>,         // [4 * MAX_M * H]
    // KDA scratch (NextFlash)
    pub kda_xq: CudaSlice<u16>,            // [MAX_M * C_local]
    pub kda_xk: CudaSlice<u16>,            // [MAX_M * C_local]
    pub kda_xv: CudaSlice<u16>,            // [MAX_M * C_local]
    pub kda_oq: CudaSlice<u16>,            // [MAX_M * C_local]
    pub kda_ok: CudaSlice<u16>,            // [MAX_M * C_local]
    pub kda_ov: CudaSlice<u16>,            // [MAX_M * C_local]
    pub kda_fa: CudaSlice<u16>,            // [MAX_M * 128]
    pub kda_fb: CudaSlice<u16>,            // [MAX_M * C_local]
    pub kda_ga: CudaSlice<u16>,            // [MAX_M * 128]
    pub kda_gb: CudaSlice<u16>,            // [MAX_M * C_local]
    pub kda_beta: CudaSlice<u16>,          // [MAX_M * H_kda_local]
    pub kda_out: CudaSlice<u16>,           // [MAX_M * C_local]
    // Wave 2 Chunk-64 Split-FP16 WY Tensor-Core KDA Prefill scratch (`WY_MAX_SUB = 256`)
    pub wy_q: CudaSlice<f32>,              // [WY_MAX_SUB * C_local]
    pub wy_k: CudaSlice<f32>,              // [WY_MAX_SUB * C_local]
    pub wy_v: CudaSlice<f32>,              // [WY_MAX_SUB * C_local]
    pub wy_g: CudaSlice<f32>,              // [WY_MAX_SUB * C_local]
    pub wy_r: CudaSlice<f32>,              // [WY_MAX_SUB * H_kda_local]
    pub wy_w: CudaSlice<f32>,              // [WY_MAX_SUB * C_local]
    pub wy_u: CudaSlice<f32>,              // [WY_MAX_SUB * C_local]
    pub wy_p: CudaSlice<f32>,              // [(WY_MAX_SUB/64) * H_kda_local * 4096]
    pub wy_kd: CudaSlice<f32>,             // [WY_MAX_SUB * C_local]
    pub wy_qd: CudaSlice<f32>,             // [WY_MAX_SUB * C_local]
    pub wy_e63: CudaSlice<f32>,            // [(WY_MAX_SUB/64) * H_kda_local * 128]
    pub wy_yt: CudaSlice<f32>,             // [WY_MAX_SUB * C_local]
    // 0-ULP KDA verify conv snapshots + Wave 7A-2 Deferred Journal slabs across all `n_kda` layers
    pub n_kda: usize,
    pub snap_q_slab: CudaSlice<u16>,       // [n_kda * MAX_VERIFY_GLM53 * 3 * C_local]
    pub snap_k_slab: CudaSlice<u16>,
    pub snap_v_slab: CudaSlice<u16>,
    pub j_sk_slab: CudaSlice<f32>,         // [n_kda * KDA_JOURNAL_CAP * C_local]
    pub j_sg_slab: CudaSlice<f32>,
    pub j_delta_slab: CudaSlice<f32>,
    pub kda_batch_slots: MappedBuf<Glm53KdaBatchSlot>, // [n_kda * MAX_VERIFY_GLM53]
    // MLA + DSA scratch
    pub q_lora_buf: CudaSlice<u16>,        // [MAX_M * q_lora_rank]
    pub q_lora_norm: CudaSlice<u16>,       // [MAX_M * q_lora_rank]
    pub q_full: CudaSlice<u16>,            // [MAX_M * H_local * 256]
    pub kv_a_raw: CudaSlice<u16>,          // [MAX_M * 640]
    pub idx_q: CudaSlice<u16>,             // [MAX_M * 32 * 128]
    pub idx_wk: CudaSlice<u16>,            // [MAX_M * 128]
    pub idx_gate: CudaSlice<u16>,          // [MAX_M * 128]
    pub idx_hw_bf16: CudaSlice<u16>,       // [MAX_M * 32]
    pub idx_hw_f32: CudaSlice<f32>,        // [MAX_M * 32]
    pub idx_scores: CudaSlice<f32>,        // [MAX_M * score_stride]
    pub idx_mcta_vals: CudaSlice<f32>,     // [4 * 16 * 2048] Multi-CTA top-K stage-1 values
    pub idx_mcta_ids: CudaSlice<i32>,      // [4 * 16 * 2048] Multi-CTA top-K stage-1 IDs
    pub sel_indices: CudaSlice<i32>,       // [MAX_M * SEL_STRIDE]
    pub sel_counts: CudaSlice<i32>,        // [MAX_M]
    pub mtp_sel_indices: CudaSlice<i32>,   // [MAX_M * SEL_STRIDE] (saved when index_share_for_mtp_iteration)
    pub mtp_sel_counts: CudaSlice<i32>,    // [MAX_M]
    pub q_abs: CudaSlice<f32>,             // [MAX_M * H_local * 576]
    pub split_o: CudaSlice<f32>,           // [MAX_M * MAX_SPLIT_K * H_local * 512]
    pub split_ml: CudaSlice<f32>,          // [MAX_M * MAX_SPLIT_K * H_local * 2]
    pub o_lat: CudaSlice<f32>,             // [MAX_M * H_local * 512]
    pub mla_v_out: CudaSlice<u16>,         // [MAX_M * H_local * 256]
    pub mla_kv_e4m3: CudaSlice<u32>,       // [min(max_seq, 65536) * 128] E4M3x4 pre-quantized KV for FlashMLA prefill
    pub mla_kv_sc: CudaSlice<f32>,         // [min(max_seq, 65536)] F32 per-row KV scale
    // Sieve union-only BF12/BF16 -> E4M3 scratch (~2.5 MiB at 262K, unlocks 256K FP8 FlashMLA on lossless bf12)
    pub mla_union_gen: CudaSlice<u32>,     // [max_seq] generation tag per KV slot (zero-memset reuse)
    pub mla_union_cid: CudaSlice<i32>,     // [max_seq] compact union index per KV slot
    pub mla_union_slots: CudaSlice<i32>,   // [mla_kv_cap] unique original KV slots
    pub mla_union_cnt: CudaSlice<u32>,     // [1] unique slot count
    pub mla_sel_remapped: CudaSlice<i32>,  // [compact_sub_cap * SEL_STRIDE] remapped compact indices (>64K)
    pub mla_union_compact_sub: usize,      // max queries per compact sub-chunk (mla_kv_cap / SEL_STRIDE, >= 1)
    pub mla_union_epoch: std::sync::atomic::AtomicU32,
    // UMA-HiDraft middle-MLA page-score staging (`[MAX_VERIFY_GLM53, hd_page_stride]`, <= 256 KiB at 262K)
    pub hd_stage_scores: CudaSlice<f32>,
    pub hd_page_stride: usize,
    // Dense & MoE MLP scratch
    pub dense_gate: CudaSlice<u16>,        // [MAX_M * max_inter]
    pub dense_up: CudaSlice<u16>,          // [MAX_M * max_inter]
    pub dense_swi: CudaSlice<u16>,         // [MAX_M * max_inter]
    pub shared_out: CudaSlice<u16>,        // [MAX_M * H]
    pub router_logits: CudaSlice<u16>,     // [MAX_M * 512]
    pub topk_ids: CudaSlice<i32>,          // [MAX_M * 8]
    pub topk_w: CudaSlice<f32>,            // [MAX_M * 8]
    pub moe_a1: CudaSlice<u16>,            // [MAX_M * 8 * H] (also reused as FP8 prefill out1_fp8)
    pub moe_a3: CudaSlice<u16>,            // [MAX_M * 8 * H] (also reused as FP8 prefill out3_fp8)
    pub moe_in_sc1: CudaSlice<f32>,        // [MAX_M * 8 * (H / 128)] TFQ5 block scales
    pub moe_in_sc3: CudaSlice<f32>,        // [MAX_M * 8 * (H / 128)] TFQ5 block scales
    pub moe_g_raw: CudaSlice<f32>,         // [MAX_M * 8 * moe_inter]
    pub moe_u_raw: CudaSlice<f32>,         // [MAX_M * 8 * moe_inter]
    pub moe_mid_h128: CudaSlice<u16>,      // [MAX_M * 8 * moe_inter] (also reused as FP8 mid_fp8)
    pub moe_mid_sc: CudaSlice<f32>,        // [MAX_M * 8 * (moe_inter / 128)] TFQ5 block scales
    pub moe_w2_raw: CudaSlice<f32>,        // [MAX_M * 8 * H]
    pub moe_sorted_pairs: CudaSlice<i32>,  // [MAX_M * 8]
    pub moe_sorted_tok: CudaSlice<i32>,    // [MAX_M * 8]
    pub moe_sorted_wt: CudaSlice<f32>,     // [MAX_M * 8]
    pub moe_tile_loc: CudaSlice<i32>,      // [MAX_M * 8]
    pub moe_tile_start: CudaSlice<i32>,    // [MAX_M * 8]
    pub moe_tile_len: CudaSlice<i32>,      // [MAX_M * 8]
    pub moe_ntiles: CudaSlice<i32>,        // [1]
    // MTP concat scratch
    pub mtp_concat: CudaSlice<u16>,        // [MAX_M * 2 * H]
    // Logits, schema mask & top-K sampling buffers
    pub logits_local: CudaSlice<u16>,      // [MAX_VERIFY_GLM53 * vocab_local]
    pub mtp_logits_local: CudaSlice<u16>,  // [MAX_VERIFY_GLM53 * vocab_local]
    pub schema_words_dev: CudaSlice<u32>,  // [MAX_VERIFY_GLM53 * ((V + 31) / 32)]
    pub schema_flags_dev: CudaSlice<i32>,  // [MAX_VERIFY_GLM53]
    pub argmax_val: CudaSlice<f32>,        // [MAX_VERIFY_GLM53]
    pub argmax_idx: CudaSlice<i32>,        // [MAX_VERIFY_GLM53]
    pub topk64_val: MappedBuf<f32>,        // [MAX_VERIFY_GLM53 * 64] zero-copy mapped
    pub topk64_idx: MappedBuf<i32>,        // [MAX_VERIFY_GLM53 * 64] zero-copy mapped
    pub sample_gather: CudaSlice<f32>,     // [world * 2 * MAX_VERIFY_GLM53 * 64] (RDMA device memory)
    // P7.2 In-kernel EOS / token ban + ST-SAMP-020 GPU log-histogram nucleus buffers
    pub ban_rows_dev: MappedBuf<i32>,      // [MAX_VERIFY_GLM53 * 8]
    pub ban_tok_dev: MappedBuf<i32>,       // [MAX_VERIFY_GLM53 * 8]
    pub nuc_rows_dev: MappedBuf<i32>,      // [MAX_VERIFY_GLM53]
    pub nuc_probe_dev: MappedBuf<i32>,     // [MAX_VERIFY_GLM53]
    pub nuc_invt_dev: MappedBuf<f32>,      // [MAX_VERIFY_GLM53]
    pub nuc_gmax_dev: MappedBuf<f32>,      // [MAX_VERIFY_GLM53]
    pub nuc_thresh_dev: MappedBuf<f32>,    // [MAX_VERIFY_GLM53]
    pub nuc_bins_dev: CudaSlice<f32>,      // [MAX_VERIFY_GLM53 * 256] (RDMA AllReduce target)
    pub nuc_cnt_dev: MappedBuf<i32>,       // [MAX_VERIFY_GLM53]
    pub nuc_vals_dev: CudaSlice<f32>,      // [MAX_VERIFY_GLM53 * 2048]
    pub nuc_ids_dev: CudaSlice<i32>,       // [MAX_VERIFY_GLM53 * 2048]
}

impl Glm53Scratch {
    /// Estimate total bytes allocated by [`Self::alloc_with_i_moe`] without touching CUDA.
    pub fn estimate_bytes(
        cfg: &Glm53Config,
        shard: &Glm53Shard,
        max_seq_len: usize,
        moe_i: usize,
    ) -> u64 {
        let h = cfg.hidden_size;
        let nh_loc = shard.n_heads_local();
        let nkda_loc = shard.n_kda_heads_local().max(1);
        let c_loc = shard.kda_channels_local().max(128);
        let v_loc = shard.vocab_local();
        let n_kda = cfg
            .attn_kinds
            .iter()
            .filter(|&&k| k == LayerAttnKind::Kda)
            .count();
        let score_stride = if cfg.index_kpool == 4 {
            (max_seq_len / 4 + 16).max(512)
        } else {
            (max_seq_len + 16).max(2048)
        };
        let max_k_in = (2 * h).max(nh_loc * 256).max(shard.dense_inter_local());
        let max_n_out_prefill = (nh_loc * 256)
            .max(shard.dense_inter_local())
            .max(c_loc)
            .max(32 * 128);
        let c_raw_elems = (4 * MAX_VERIFY_GLM53 * v_loc).max(4 * 64 * max_n_out_prefill);
        let max_inter = shard.dense_inter_local().max(shard.shared_inter_local());
        let dense_buf_elems = (ATTN_SUB_M * max_inter).max(MAX_M * shard.shared_inter_local());
        let mla_sub_m = if nh_loc <= 32 { 2048 } else { 1024 };
        let nw_schema = (cfg.vocab_size + 31) / 32;
        let mla_kv_cap = max_seq_len.min(65536).max(1);
        let mla_union_compact_sub = (mla_kv_cap / SEL_STRIDE).max(1).min(mla_sub_m);
        let hd_page_stride = crate::hidraft::pages_for(max_seq_len.min(crate::hidraft::HIDRAFT_MAX_CTX));

        let mut b: u64 = 0;
        let mut add = |elems: usize, elem_bytes: usize| {
            b = b.saturating_add((elems as u64).saturating_mul(elem_bytes as u64));
        };
        // Core stream & EXL3 scratch
        add(MAX_M * h * 4, 2);
        if cfg.mhc {
            add(MAX_M * 4 * h + MAX_M * h, 2);
            add(MAX_M * (4 + 16 + 24 + 1), 4);
        }
        add((MAX_M * h).max(shard.world * 2 * MAX_VERIFY_GLM53 * 64), 4);
        add(2 * 64 * max_k_in + 3 * MAX_VERIFY_GLM53 * h, 2);
        add(c_raw_elems + 4 * 64 * h.max(max_inter), 4);
        // KDA / WY / snapshot / journal scratch
        if n_kda > 0 {
            add(MAX_M * (c_loc * 6 + 256 + nkda_loc) + 3 * 64 * c_loc, 2);
            let wy_nchk = WY_MAX_SUB / 64;
            add(
                7 * WY_MAX_SUB * c_loc
                    + WY_MAX_SUB * nkda_loc
                    + wy_nchk * nkda_loc * 4096
                    + wy_nchk * nkda_loc * 128,
                4,
            );
            add(3 * n_kda * MAX_VERIFY_GLM53 * 3 * c_loc, 2);
            add(3 * n_kda * KDA_JOURNAL_CAP * c_loc, 4);
        }
        // MLA + DSA indexer scratch
        add(MAX_M * (2 * cfg.q_lora_rank + nh_loc * 256 + 640 + 32 * 128 + 256 + 32), 2);
        add(MAX_M * 32 + IDX_SUB_MAX * score_stride + mla_sub_m * nh_loc * (576 + 512), 4);
        add(MAX_VERIFY_GLM53 * MAX_SPLIT_K * nh_loc * (512 + 2), 4);
        add(2 * (mla_sub_m * SEL_STRIDE + mla_sub_m) + mla_union_compact_sub * SEL_STRIDE, 4);
        add(MAX_M * nh_loc * 256, 2);
        add(mla_kv_cap * 128 + mla_kv_cap + 2 * max_seq_len.max(1) + mla_kv_cap, 4);
        add(MAX_VERIFY_GLM53 * hd_page_stride, 4);
        // Dense & MoE scratch
        add(3 * dense_buf_elems + MAX_M * (h + 512), 2);
        add(2 * ((MAX_M * 8 * h / 2).max(MAX_VERIFY_GLM53 * 8 * h)), 2);
        add((MAX_M * 8 * moe_i / 2).max(MAX_VERIFY_GLM53 * 8 * moe_i), 2);
        let moe_raw_m = if cfg.pack_format.is_tfq5 { MAX_VERIFY_GLM53 } else { MAX_M };
        add(moe_raw_m * 8 * (2 * moe_i + h), 4);
        add(MAX_M * 8 * (2 * (h / 128) + (moe_i / 128).max(1) + 7), 4);
        // Logits, schema, sampling & MTP concat
        add(2 * MAX_VERIFY_GLM53 * v_loc + MAX_M * 2 * h, 2);
        add(
            MAX_VERIFY_GLM53 * nw_schema
                + shard.world * 2 * MAX_VERIFY_GLM53 * 64
                + MAX_VERIFY_GLM53 * (256 + 4096 + 16 + 5),
            4,
        );
        b
    }

    pub fn alloc(
        dev: &Arc<CudaDevice>,
        cfg: &Glm53Config,
        shard: &Glm53Shard,
        max_seq_len: usize,
    ) -> Result<Self> {
        let moe_i = if cfg.pack_format.is_tfq5 {
            shard.shared_inter_local()
        } else {
            cfg.moe_intermediate_size
        };
        Self::alloc_with_i_moe(dev, cfg, shard, max_seq_len, moe_i)
    }

    pub fn alloc_with_i_moe(
        dev: &Arc<CudaDevice>,
        cfg: &Glm53Config,
        shard: &Glm53Shard,
        max_seq_len: usize,
        moe_i: usize,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let nh_loc = shard.n_heads_local();
        let nkda_loc = shard.n_kda_heads_local().max(1);
        let c_loc = shard.kda_channels_local().max(128);
        let v_loc = shard.vocab_local();
        let n_kda = cfg
            .attn_kinds
            .iter()
            .filter(|&&k| k == LayerAttnKind::Kda)
            .count();

        let score_stride = if cfg.index_kpool == 4 {
            (max_seq_len / 4 + 16).max(512)
        } else {
            (max_seq_len + 16).max(2048)
        };

        let max_k_in = (2 * h).max(nh_loc * 256).max(shard.dense_inter_local());
        let max_n_out_prefill = (nh_loc * 256)
            .max(shard.dense_inter_local())
            .max(c_loc)
            .max(32 * 128);
        let c_raw_elems = (4 * MAX_VERIFY_GLM53 * v_loc).max(4 * 64 * max_n_out_prefill);
        let max_inter = shard.dense_inter_local().max(shard.shared_inter_local());
        let dense_buf_elems = (ATTN_SUB_M * max_inter).max(MAX_M * shard.shared_inter_local());
        let mla_sub_m = if nh_loc <= 32 { 2048 } else { 1024 };
        let nw_schema = (cfg.vocab_size + 31) / 32;

        let wy_c = if n_kda > 0 { WY_MAX_SUB * c_loc } else { 1 };
        let wy_nchk = WY_MAX_SUB / 64;
        let wy_r_len = if n_kda > 0 { WY_MAX_SUB * nkda_loc } else { 1 };
        let wy_p_len = if n_kda > 0 { wy_nchk * nkda_loc * 4096 } else { 1 };
        let wy_e_len = if n_kda > 0 { wy_nchk * nkda_loc * 128 } else { 1 };

        let rb_layers = n_kda.max(1);
        let snap_len = if n_kda > 0 {
            rb_layers * MAX_VERIFY_GLM53 * 3 * c_loc
        } else {
            1
        };
        let journal_len = if n_kda > 0 {
            rb_layers * KDA_JOURNAL_CAP * c_loc
        } else {
            1
        };

        let mla_kv_cap = max_seq_len.min(65536).max(1);
        let mla_union_compact_sub = (mla_kv_cap / SEL_STRIDE).max(1).min(mla_sub_m);
        let hd_page_stride = crate::hidraft::pages_for(max_seq_len.min(crate::hidraft::HIDRAFT_MAX_CTX));
        Ok(Self {
            max_seq_len,
            score_stride,
            mla_sub_m,
            tok_ids_dev: MappedBuf::alloc_zeros(dev, MAX_M)?,
            cache_pos_dev: MappedBuf::alloc_zeros(dev, MAX_M)?,
            rope_pos_dev: MappedBuf::alloc_zeros(dev, MAX_M)?,
            kv_lens_dev: MappedBuf::alloc_zeros(dev, MAX_M)?,
            kda_j_len_dev: MappedBuf::alloc_zeros(dev, 1)?,
            row_live_mask: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            tree_parents_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            tree_depths_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            tree_anc_masks_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            tree_commit_path_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            vis_pos_map_dev: dev.alloc_zeros::<i32>(MAX_M)?,
            h_cur: dev.alloc_zeros::<u16>(MAX_M * h)?,
            h_prev: dev.alloc_zeros::<u16>(MAX_M * h)?,
            h_norm: dev.alloc_zeros::<u16>(MAX_M * h)?,
            streams: dev.alloc_zeros::<u16>(if cfg.mhc { MAX_M * 4 * h } else { 1 })?,
            mhc_collapsed: dev.alloc_zeros::<u16>(if cfg.mhc { MAX_M * h } else { 1 })?,
            mhc_post: dev.alloc_zeros::<f32>(if cfg.mhc { MAX_M * 4 } else { 1 })?,
            mhc_comb: dev.alloc_zeros::<f32>(if cfg.mhc { MAX_M * 16 } else { 1 })?,
            mhc_lin_f32: dev.alloc_zeros::<f32>(if cfg.mhc { MAX_M * 24 } else { 1 })?,
            mhc_row_sq: dev.alloc_zeros::<f32>(if cfg.mhc { MAX_M } else { 1 })?,
            block_out: dev.alloc_zeros::<u16>(MAX_M * h)?,
            ar_f32: dev.alloc_zeros::<f32>((MAX_M * h).max(shard.world * 2 * MAX_VERIFY_GLM53 * 64))?,
            a_h128: dev.alloc_zeros::<u16>(64 * max_k_in)?,
            a_qkv3: dev.alloc_zeros::<u16>(3 * MAX_VERIFY_GLM53 * h)?,
            c_raw: dev.alloc_zeros::<f32>(c_raw_elems)?,
            aux_a_h128: dev.alloc_zeros::<u16>(64 * max_k_in)?,
            aux_c_raw: dev.alloc_zeros::<f32>(4 * 64 * h.max(max_inter))?,
            kda_xq: dev.alloc_zeros::<u16>(if n_kda > 0 { MAX_M * c_loc } else { 1 })?,
            kda_xk: dev.alloc_zeros::<u16>(if n_kda > 0 { MAX_M * c_loc } else { 1 })?,
            kda_xv: dev.alloc_zeros::<u16>(if n_kda > 0 { MAX_M * c_loc } else { 1 })?,
            kda_oq: dev.alloc_zeros::<u16>(if n_kda > 0 { 64 * c_loc } else { 1 })?,
            kda_ok: dev.alloc_zeros::<u16>(if n_kda > 0 { 64 * c_loc } else { 1 })?,
            kda_ov: dev.alloc_zeros::<u16>(if n_kda > 0 { 64 * c_loc } else { 1 })?,
            kda_fa: dev.alloc_zeros::<u16>(if n_kda > 0 { MAX_M * 128 } else { 1 })?,
            kda_fb: dev.alloc_zeros::<u16>(if n_kda > 0 { MAX_M * c_loc } else { 1 })?,
            kda_ga: dev.alloc_zeros::<u16>(if n_kda > 0 { MAX_M * 128 } else { 1 })?,
            kda_gb: dev.alloc_zeros::<u16>(if n_kda > 0 { MAX_M * c_loc } else { 1 })?,
            kda_beta: dev.alloc_zeros::<u16>(if n_kda > 0 { MAX_M * nkda_loc } else { 1 })?,
            kda_out: dev.alloc_zeros::<u16>(if n_kda > 0 { MAX_M * c_loc } else { 1 })?,
            wy_q: dev.alloc_zeros::<f32>(wy_c)?,
            wy_k: dev.alloc_zeros::<f32>(wy_c)?,
            wy_v: dev.alloc_zeros::<f32>(wy_c)?,
            wy_g: dev.alloc_zeros::<f32>(wy_c)?,
            wy_r: dev.alloc_zeros::<f32>(wy_r_len)?,
            wy_w: dev.alloc_zeros::<f32>(wy_c)?,
            wy_u: dev.alloc_zeros::<f32>(wy_c)?,
            wy_p: dev.alloc_zeros::<f32>(wy_p_len)?,
            wy_kd: dev.alloc_zeros::<f32>(wy_c)?,
            wy_qd: dev.alloc_zeros::<f32>(wy_c)?,
            wy_e63: dev.alloc_zeros::<f32>(wy_e_len)?,
            wy_yt: dev.alloc_zeros::<f32>(wy_c)?,
            n_kda,
            snap_q_slab: dev.alloc_zeros::<u16>(snap_len)?,
            snap_k_slab: dev.alloc_zeros::<u16>(snap_len)?,
            snap_v_slab: dev.alloc_zeros::<u16>(snap_len)?,
            j_sk_slab: dev.alloc_zeros::<f32>(journal_len)?,
            j_sg_slab: dev.alloc_zeros::<f32>(journal_len)?,
            j_delta_slab: dev.alloc_zeros::<f32>(journal_len)?,
            kda_batch_slots: MappedBuf::alloc_zeros(
                dev,
                if n_kda > 0 { n_kda * MAX_VERIFY_GLM53 } else { 1 },
            )?,
            // Wave 6B: Size MLA/indexer front+back dense projection buffers to `MAX_M = 4096` so
            // `q_a/kv_a/q_b/idx.*/o_proj` run ONCE per 4K chunk (4x fewer BF12 weight sweeps on TP=1!).
            q_lora_buf: dev.alloc_zeros::<u16>(MAX_M * cfg.q_lora_rank)?,
            q_lora_norm: dev.alloc_zeros::<u16>(MAX_M * cfg.q_lora_rank)?,
            q_full: dev.alloc_zeros::<u16>(MAX_M * nh_loc * 256)?,
            kv_a_raw: dev.alloc_zeros::<u16>(MAX_M * 640)?,
            idx_q: dev.alloc_zeros::<u16>(MAX_M * 32 * 128)?,
            idx_wk: dev.alloc_zeros::<u16>(MAX_M * 128)?,
            idx_gate: dev.alloc_zeros::<u16>(MAX_M * 128)?,
            idx_hw_bf16: dev.alloc_zeros::<u16>(MAX_M * 32)?,
            idx_hw_f32: dev.alloc_zeros::<f32>(MAX_M * 32)?,
            idx_scores: dev.alloc_zeros::<f32>(IDX_SUB_MAX * score_stride)?,
            idx_mcta_vals: dev.alloc_zeros::<f32>(4 * 16 * 2048)?,
            idx_mcta_ids: dev.alloc_zeros::<i32>(4 * 16 * 2048)?,
            sel_indices: dev.alloc_zeros::<i32>(mla_sub_m * SEL_STRIDE)?,
            sel_counts: dev.alloc_zeros::<i32>(mla_sub_m)?,
            mtp_sel_indices: dev.alloc_zeros::<i32>(mla_sub_m * SEL_STRIDE)?,
            mtp_sel_counts: dev.alloc_zeros::<i32>(mla_sub_m)?,
            q_abs: dev.alloc_zeros::<f32>(mla_sub_m * nh_loc * 576)?,
            split_o: dev.alloc_zeros::<f32>(MAX_VERIFY_GLM53 * MAX_SPLIT_K * nh_loc * 512)?,
            split_ml: dev.alloc_zeros::<f32>(MAX_VERIFY_GLM53 * MAX_SPLIT_K * nh_loc * 2)?,
            o_lat: dev.alloc_zeros::<f32>(mla_sub_m * nh_loc * 512)?,
            mla_v_out: dev.alloc_zeros::<u16>(MAX_M * nh_loc * 256)?,
            mla_kv_e4m3: dev.alloc_zeros::<u32>(mla_kv_cap * 128)?,
            mla_kv_sc: dev.alloc_zeros::<f32>(mla_kv_cap)?,
            mla_union_gen: dev.alloc_zeros::<u32>(max_seq_len.max(1))?,
            mla_union_cid: dev.alloc_zeros::<i32>(max_seq_len.max(1))?,
            mla_union_slots: dev.alloc_zeros::<i32>(mla_kv_cap)?,
            mla_union_cnt: dev.alloc_zeros::<u32>(1)?,
            mla_sel_remapped: dev.alloc_zeros::<i32>(mla_union_compact_sub * SEL_STRIDE)?,
            mla_union_compact_sub,
            mla_union_epoch: std::sync::atomic::AtomicU32::new(0),
            hd_stage_scores: dev.alloc_zeros::<f32>(MAX_VERIFY_GLM53 * hd_page_stride)?,
            hd_page_stride,
            dense_gate: dev.alloc_zeros::<u16>(dense_buf_elems)?,
            dense_up: dev.alloc_zeros::<u16>(dense_buf_elems)?,
            dense_swi: dev.alloc_zeros::<u16>(dense_buf_elems)?,
            shared_out: dev.alloc_zeros::<u16>(MAX_M * h)?,
            router_logits: dev.alloc_zeros::<u16>(MAX_M * 512)?,
            topk_ids: dev.alloc_zeros::<i32>(MAX_M * 8)?,
            topk_w: dev.alloc_zeros::<f32>(MAX_M * 8)?,
            moe_a1: dev.alloc_zeros::<u16>((MAX_M * 8 * h / 2).max(MAX_VERIFY_GLM53 * 8 * h))?,
            moe_a3: dev.alloc_zeros::<u16>((MAX_M * 8 * h / 2).max(MAX_VERIFY_GLM53 * 8 * h))?,
            moe_in_sc1: dev.alloc_zeros::<f32>(MAX_M * 8 * (h / 128))?,
            moe_in_sc3: dev.alloc_zeros::<f32>(MAX_M * 8 * (h / 128))?,
            moe_g_raw: dev.alloc_zeros::<f32>((if cfg.pack_format.is_tfq5 { MAX_VERIFY_GLM53 } else { MAX_M }) * 8 * moe_i)?,
            moe_u_raw: dev.alloc_zeros::<f32>((if cfg.pack_format.is_tfq5 { MAX_VERIFY_GLM53 } else { MAX_M }) * 8 * moe_i)?,
            moe_mid_h128: dev.alloc_zeros::<u16>(
                (if !cfg.pack_format.is_tfq5 && !cfg.pack_format.is_exl3 {
                    MAX_M * 8 * moe_i
                } else {
                    MAX_M * 8 * moe_i / 2
                })
                .max(MAX_VERIFY_GLM53 * 8 * moe_i),
            )?,
            moe_mid_sc: dev.alloc_zeros::<f32>(MAX_M * 8 * (moe_i / 128).max(1))?,
            moe_w2_raw: dev.alloc_zeros::<f32>((if cfg.pack_format.is_tfq5 { MAX_VERIFY_GLM53 } else { MAX_M }) * 8 * h)?,
            moe_sorted_pairs: dev.alloc_zeros::<i32>(MAX_M * 8)?,
            moe_sorted_tok: dev.alloc_zeros::<i32>(MAX_M * 8)?,
            moe_sorted_wt: dev.alloc_zeros::<f32>(MAX_M * 8)?,
            moe_tile_loc: dev.alloc_zeros::<i32>(MAX_M * 8)?,
            moe_tile_start: dev.alloc_zeros::<i32>(MAX_M * 8)?,
            moe_tile_len: dev.alloc_zeros::<i32>(MAX_M * 8)?,
            moe_ntiles: dev.alloc_zeros::<i32>(1)?,
            mtp_concat: dev.alloc_zeros::<u16>(MAX_M * 2 * h)?,
            logits_local: dev.alloc_zeros::<u16>(MAX_VERIFY_GLM53 * v_loc)?,
            mtp_logits_local: dev.alloc_zeros::<u16>(MAX_VERIFY_GLM53 * v_loc)?,
            schema_words_dev: dev.alloc_zeros::<u32>(MAX_VERIFY_GLM53 * nw_schema)?,
            schema_flags_dev: dev.alloc_zeros::<i32>(MAX_VERIFY_GLM53)?,
            argmax_val: dev.alloc_zeros::<f32>(MAX_VERIFY_GLM53)?,
            argmax_idx: dev.alloc_zeros::<i32>(MAX_VERIFY_GLM53)?,
            topk64_val: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53 * 64)?,
            topk64_idx: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53 * 64)?,
            sample_gather: dev.alloc_zeros::<f32>(shard.world * 2 * MAX_VERIFY_GLM53 * 64)?,
            ban_rows_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53 * 8)?,
            ban_tok_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53 * 8)?,
            nuc_rows_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            nuc_probe_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            nuc_invt_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            nuc_gmax_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            nuc_thresh_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            nuc_bins_dev: dev.alloc_zeros::<f32>(MAX_VERIFY_GLM53 * 256)?,
            nuc_cnt_dev: MappedBuf::alloc_zeros(dev, MAX_VERIFY_GLM53)?,
            nuc_vals_dev: dev.alloc_zeros::<f32>(MAX_VERIFY_GLM53 * 2048)?,
            nuc_ids_dev: dev.alloc_zeros::<i32>(MAX_VERIFY_GLM53 * 2048)?,
        })
    }
}
